"""Single-pass BF16 sparse top-K teacher logit cacher for train splits."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import torch

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

from modal_infra.eval_harness import (
    _apply_qwen_chat_template,
    extract_gsm8k_number,
    numbers_equal,
)

VOL_PATH = "/vol"
MODEL_DIR = f"{VOL_PATH}/qwen3.8-27b"
HF_CACHE_DIR = f"{VOL_PATH}/hf_cache"
SPEND_LOG_PATH = f"{VOL_PATH}/spend_log.jsonl"
TEACHER_CACHE_DIR = f"{VOL_PATH}/teacher_cache"
TEACHER_CACHE_APP_NAME = "entrolut-distill-teacher-cache"

# Exact prompt convention matching `modal_infra/eval_harness.py` (`enable_thinking=False`)
GSM8K_SYSTEM_PROMPT = (
    "You are a concise math solver. Solve the problem step by step and end your response "
    "with a final line of the exact form: #### <number>"
)

_CALC_TAG_RE = re.compile(r"<<[^<>]*>>")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


# 1. Train-only split Guards & GSM8K Rationale Cleaning


def assert_train_split_only(split: str, dataset_name: str) -> None:
    """Hard zero-leakage guard: reject any non-train split for distillation data."""
    s = split.strip().lower()
    if not (s == "train" or s.startswith("train[")):
        raise ValueError(
            f"ZERO-LEAKAGE GUARD VIOLATION: dataset '{dataset_name}' requested split={split!r}. "
            f"Only 'train' split is allowed for teacher cache / distillation!"
        )
    if "test" in s or "val" in s:
        raise ValueError(
            f"ZERO-LEAKAGE GUARD VIOLATION: split={split!r} references forbidden test/val split!"
        )


def assert_no_question_overlap(
    train_questions: Sequence[str],
    heldout_questions: Sequence[str],
) -> None:
    """Assert strict empty intersection between normalized train and held-out questions."""
    norm = lambda q: " ".join(q.strip().lower().split())
    train_set = {norm(q) for q in train_questions}
    heldout_set = {norm(q) for q in heldout_questions}
    overlap = train_set.intersection(heldout_set)
    if overlap:
        sample = next(iter(overlap))[:120]
        raise AssertionError(
            f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping questions! Sample: {sample!r}"
        )


def clean_gsm8k_answer(raw_answer: str) -> tuple[str, str]:
    """Clean a GSM8K train ground-truth answer into concise step-by-step prose + `#### <num>`.

    Strips GSM8K calculator markup (`<<48/2=24>>`), cleans spacing, and enforces a canonical
    final line `#### <normalized_number>`.
    """
    gold_num = extract_gsm8k_number(raw_answer)
    if gold_num is None:
        raise ValueError(f"Could not extract gold numeric answer from GSM8K row: {raw_answer[-120:]!r}")

    if "####" in raw_answer:
        rationale_raw, _ = raw_answer.rsplit("####", 1)
    else:
        rationale_raw = raw_answer

    cleaned_raw = _CALC_TAG_RE.sub("", rationale_raw)
    lines = []
    for line in cleaned_raw.splitlines():
        s = _MULTI_SPACE_RE.sub(" ", line).strip()
        if s:
            lines.append(s)

    body = "\n".join(lines)
    formatted = f"{body}\n#### {gold_num}" if body else f"#### {gold_num}"
    return formatted, gold_num


def format_gsm8k_prompt(
    tokenizer: Any,
    question: str,
    *,
    enable_thinking: bool = False,
) -> str:
    """Format a GSM8K question using the exact chat template used at evaluation time."""
    user_msg = f"Question: {question.strip()}\nSolve concisely and end with `#### <number>`."
    return _apply_qwen_chat_template(
        tokenizer,
        user_msg,
        system_prompt=GSM8K_SYSTEM_PROMPT,
        enable_thinking=enable_thinking,
    )


def extract_clean_teacher_solution(raw_generation: str, gold_answer: str) -> str | None:
    """Extract a verified concise solution from a BF16 teacher `enable_thinking=True` completion.

    Strips `<think>...</think>`, verifies exact numerical equality against `gold_answer`,
    and ensures canonical `#### <gold>` termination. Returns `None` if verification fails.
    """
    text = raw_generation.strip()
    if "</think>" in text:
        text = text.split("</think>")[-1].strip()
    if not text:
        return None
    pred = extract_gsm8k_number(text)
    if not numbers_equal(pred, gold_answer):
        return None
    if "####" not in text:
        text = f"{text}\n#### {gold_answer}"
    return text


# 2. Strict-Train Dataset Builders (WikiText-2 Train + GSM8K Train)


@dataclass
class TokenizedDistillSplit:
    """Tokenized training sequences + exact KL/CE position masks (prior to teacher caching)."""

    name: str
    input_ids: torch.Tensor       # int32[N, S]
    attention_mask: torch.Tensor  # uint8[N, S]
    kl_mask: torch.Tensor         # uint8[N, S - 1]
    ce_mask: torch.Tensor         # uint8[N, S - 1]
    meta: dict[str, Any]


def build_wikitext2_train_split(
    tokenizer: Any,
    *,
    num_seqs: int = 384,
    seq_len: int = 512,
    split: str = "train",
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    skip_tokens: int = 0,
    allow_fewer: bool = False,
) -> TokenizedDistillSplit:
    """Build contiguous non-overlapping WikiText-2 **train** sequences for KL distillation."""
    assert_train_split_only(split, "Salesforce/wikitext")
    import torch
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split=split,
        cache_dir=dataset_cache_dir,
    )

    needed = skip_tokens + num_seqs * seq_len
    ids_list: list[int] = []
    buf_lines: list[str] = []
    buf_chars = 0

    for line in ds["text"]:
        if not line or not line.strip():
            continue
        buf_lines.append(line.strip())
        buf_chars += len(line)
        if buf_chars >= 64_000:
            toks = tokenizer("\n\n".join(buf_lines), add_special_tokens=False)["input_ids"]
            ids_list.extend(toks)
            buf_lines.clear()
            buf_chars = 0
            if len(ids_list) >= needed:
                break

    if len(ids_list) < needed and buf_lines:
        ids_list.extend(tokenizer("\n\n".join(buf_lines), add_special_tokens=False)["input_ids"])

    if len(ids_list) < needed:
        avail = max(0, (len(ids_list) - skip_tokens) // seq_len)
        if allow_fewer and avail > 0:
            print(
                f"[TEACHER-CACHE:wt2_train] Clamping num_seqs {num_seqs} -> {avail} "
                f"(available tokens={len(ids_list) - skip_tokens})",
                flush=True,
            )
            num_seqs = avail
        else:
            raise RuntimeError(
                f"WikiText-2 train produced only {len(ids_list)} tokens (avail {avail} seqs), need {needed}"
            )

    selected = ids_list[skip_tokens : skip_tokens + num_seqs * seq_len]
    input_ids = torch.tensor(selected, dtype=torch.int32).reshape(num_seqs, seq_len).contiguous()
    attention_mask = torch.ones((num_seqs, seq_len), dtype=torch.uint8)
    # Supervise ALL next-token positions with teacher KL; keep CE mask 0 (pure soft teacher KL on WT2)
    kl_mask = torch.ones((num_seqs, seq_len - 1), dtype=torch.uint8)
    ce_mask = torch.zeros((num_seqs, seq_len - 1), dtype=torch.uint8)

    meta = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "split": split,
        "num_seqs": num_seqs,
        "seq_len": seq_len,
        "skip_tokens": skip_tokens,
        "total_tokens": int(input_ids.numel()),
        "kl_tokens": int(kl_mask.sum().item()),
        "ce_tokens": int(ce_mask.sum().item()),
        "prep_seconds": round(time.perf_counter() - t0, 2),
    }
    return TokenizedDistillSplit(
        name="wt2_train",
        input_ids=input_ids,
        attention_mask=attention_mask,
        kl_mask=kl_mask,
        ce_mask=ce_mask,
        meta=meta,
    )


def build_gsm8k_train_split_from_rows(
    tokenizer: Any,
    rows: Sequence[dict[str, str]],
    *,
    num_examples: int = 640,
    seq_len: int = 384,
    kl_on_prompt: bool = True,
    source_split: str = "train",
    clean_answers: bool = True,
) -> TokenizedDistillSplit:
    """Tokenize verified GSM8K **train** rows into padded sequences with exact assistant CE masks.

    Every sequence starts at token 0 with a single math problem (matching `eval_harness.py`'s
    clean initial Gated DeltaNet recurrent state and `enable_thinking=False` chat template).
    """
    assert_train_split_only(source_split, "openai/gsm8k")
    import torch

    t0 = time.perf_counter()

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    eos_id = tokenizer.eos_token_id

    seqs_ids: list[list[int]] = []
    seqs_attn: list[list[int]] = []
    seqs_kl: list[list[int]] = []
    seqs_ce: list[list[int]] = []
    used_questions: list[str] = []
    skipped_too_long = 0
    skipped_invalid = 0
    assistant_lens: list[int] = []

    for row in rows:
        if len(seqs_ids) >= num_examples:
            break
        q = row["question"]
        raw_ans = row["answer"]
        try:
            if clean_answers:
                asst_text, _ = clean_gsm8k_answer(raw_ans)
            else:
                asst_text = raw_ans.strip()
        except ValueError:
            skipped_invalid += 1
            continue

        prompt_text = format_gsm8k_prompt(tokenizer, q, enable_thinking=False)
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        asst_ids = tokenizer(asst_text, add_special_tokens=False)["input_ids"]
        if eos_id is not None and (not asst_ids or asst_ids[-1] != int(eos_id)):
            asst_ids = asst_ids + [int(eos_id)]
        if not prompt_ids or not asst_ids:
            skipped_invalid += 1
            continue

        full_ids = prompt_ids + asst_ids
        if len(full_ids) > seq_len:
            skipped_too_long += 1
            continue

        L_p = len(prompt_ids)
        L = len(full_ids)
        pad_len = seq_len - L

        # Pad on the RIGHT for training (standard causal masking with attention_mask)
        padded_ids = full_ids + [int(pad_id)] * pad_len
        attn = [1] * L + [0] * pad_len

        # Next-token shift: logit at position `t` predicts token `t + 1` (t in 0..seq_len-2).
        # Assistant tokens occupy indices [L_p.. L-1], so predicting positions are [L_p-1.. L-2].
        ce = [0] * (seq_len - 1)
        for t in range(max(0, L_p - 1), L - 1):
            ce[t] = 1

        kl = [0] * (seq_len - 1)
        kl_start = 0 if kl_on_prompt else max(0, L_p - 1)
        for t in range(kl_start, L - 1):
            kl[t] = 1

        seqs_ids.append(padded_ids)
        seqs_attn.append(attn)
        seqs_kl.append(kl)
        seqs_ce.append(ce)
        used_questions.append(q)
        assistant_lens.append(len(asst_ids))

    if not seqs_ids:
        raise RuntimeError("No valid GSM8K train examples fit within seq_len!")

    q_hash = hashlib.sha256("\n".join(used_questions).encode("utf-8")).hexdigest()[:16]
    input_ids = torch.tensor(seqs_ids, dtype=torch.int32).contiguous()
    attention_mask = torch.tensor(seqs_attn, dtype=torch.uint8).contiguous()
    kl_mask = torch.tensor(seqs_kl, dtype=torch.uint8).contiguous()
    ce_mask = torch.tensor(seqs_ce, dtype=torch.uint8).contiguous()

    meta = {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": source_split,
        "num_seqs": len(seqs_ids),
        "requested_examples": num_examples,
        "seq_len": seq_len,
        "skipped_too_long": skipped_too_long,
        "skipped_invalid": skipped_invalid,
        "kl_on_prompt": kl_on_prompt,
        "mean_assistant_tokens": round(sum(assistant_lens) / max(1, len(assistant_lens)), 1),
        "active_tokens": int(attention_mask.sum().item()),
        "kl_tokens": int(kl_mask.sum().item()),
        "ce_tokens": int(ce_mask.sum().item()),
        "questions_sha256_16": q_hash,
        "prep_seconds": round(time.perf_counter() - t0, 2),
    }
    return TokenizedDistillSplit(
        name="gsm8k_train",
        input_ids=input_ids,
        attention_mask=attention_mask,
        kl_mask=kl_mask,
        ce_mask=ce_mask,
        meta=meta,
    )


def build_gsm8k_train_split(
    tokenizer: Any,
    *,
    num_examples: int = 640,
    seq_len: int = 384,
    split: str = "train",
    kl_on_prompt: bool = True,
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    seed: int = 42,
) -> TokenizedDistillSplit:
    """Load `openai/gsm8k` **train** split ONLY (deterministically shuffled) and tokenize."""
    assert_train_split_only(split, "openai/gsm8k")
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split, cache_dir=dataset_cache_dir)
    if seed is not None:
        ds = ds.shuffle(seed=seed)

    rows = [{"question": r["question"], "answer": r["answer"]} for r in ds]
    return build_gsm8k_train_split_from_rows(
        tokenizer,
        rows,
        num_examples=num_examples,
        seq_len=seq_len,
        kl_on_prompt=kl_on_prompt,
        source_split=split,
        clean_answers=True,
    )


def generate_verified_teacher_gsm8k_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, str]],
    *,
    max_examples: int = 256,
    batch_size: int = 16,
    max_new_tokens: int = 512,
    enable_thinking: bool = True,
    device: str = "cuda",
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Optional super-teacher rationale generator on GSM8K **train** split.

    Generates teacher `enable_thinking=True` answers on GSM8K train problems, strips `<think>`,
    and retains ONLY solutions whose extracted final answer matches GSM8K train ground truth
    (falling back to cleaned ground truth for any unverified example if desired by caller).
    """
    import torch

    t0 = time.perf_counter()
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    verified_rows: list[dict[str, str]] = []
    attempted = 0
    passed = 0

    try:
        with torch.inference_mode():
            target_rows = list(rows[:max_examples])
            for start in range(0, len(target_rows), batch_size):
                batch = target_rows[start : start + batch_size]
                prompts = [
                    format_gsm8k_prompt(tokenizer, r["question"], enable_thinking=enable_thinking)
                    for r in batch
                ]
                enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=False).to(device)
                in_len = enc["input_ids"].shape[1]
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
                decoded = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
                for r, gen in zip(batch, decoded):
                    attempted += 1
                    gold = extract_gsm8k_number(r["answer"])
                    if gold is None:
                        continue
                    clean_sol = extract_clean_teacher_solution(gen, gold)
                    if clean_sol is not None:
                        passed += 1
                        verified_rows.append({"question": r["question"], "answer": clean_sol})
                del enc, out_ids
    finally:
        tokenizer.padding_side = orig_padding_side

    stats = {
        "attempted": attempted,
        "verified": passed,
        "verify_rate": round(passed / max(1, attempted), 4),
        "enable_thinking": enable_thinking,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return verified_rows, stats


# 3. Single-Pass Sparse Top-K Teacher Logit Caching & Shard I/O


def cache_teacher_topk_logits(
    model: Any,
    split_data: TokenizedDistillSplit,
    *,
    topk: int = 64,
    batch_size: int = 4,
    logit_chunk_tokens: int = 64,
    device: str | torch.device = "cuda",
    log_every: int = 16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Run ONE no-grad BF16 teacher pass and extract exact top-K full-vocab log-probs.

    Stores:
    - `topk_ids`: `int32[N, S - 1, K]`
    - `topk_logprobs`: `float16[N, S - 1, K]` (exact `log_softmax(z)[topk_ids]` at tau=1.0)
    """
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    N, S = int(split_data.input_ids.shape[0]), int(split_data.input_ids.shape[1])
    if S < 2:
        raise ValueError(f"Sequence length S={S} must be >= 2 for next-token caching")

    dev = torch.device(device)
    model.eval()

    # Lazily infer vocab size on first forward batch so small-vocab mock models work seamlessly
    topk_ids_cpu: torch.Tensor | None = None
    topk_lp_cpu: torch.Tensor | None = None
    eff_k = int(topk)
    vocab_size = 0

    prob_mass_sum = 0.0
    nll_sum = 0.0
    active_kl_tokens = 0
    active_ce_tokens = 0
    n_batches = (N + batch_size - 1) // batch_size

    with torch.inference_mode():
        for b_idx, start in enumerate(range(0, N, batch_size)):
            end = min(N, start + batch_size)
            ids_b = split_data.input_ids[start:end].to(device=dev, dtype=torch.long, non_blocking=True)
            attn_b = split_data.attention_mask[start:end].to(device=dev, dtype=torch.long, non_blocking=True)

            outputs = model(input_ids=ids_b, attention_mask=attn_b, use_cache=False)
            logits = outputs.logits[:, :-1, :]  # [B, S - 1, V]
            B_cur, T_cur, V = int(logits.shape[0]), int(logits.shape[1]), int(logits.shape[2])

            if topk_ids_cpu is None:
                vocab_size = V
                eff_k = min(int(topk), V)
                topk_ids_cpu = torch.empty((N, S - 1, eff_k), dtype=torch.int32, device="cpu")
                topk_lp_cpu = torch.empty((N, S - 1, eff_k), dtype=torch.float16, device="cpu")

            targets_b = ids_b[:, 1:]  # [B, S - 1]
            kl_m = split_data.kl_mask[start:end].to(device=dev, dtype=torch.bool, non_blocking=True)
            ce_m = split_data.ce_mask[start:end].to(device=dev, dtype=torch.bool, non_blocking=True)

            # Chunked full-vocab log_softmax keeps peak FP32 VRAM < 130 MB even for V=248,320
            for t0_c in range(0, T_cur, logit_chunk_tokens):
                t1_c = min(T_cur, t0_c + logit_chunk_tokens)
                lp_chunk = F.log_softmax(logits[:, t0_c:t1_c, :].float(), dim=-1)  # [B, C, V]
                vals, idxs = torch.topk(lp_chunk, k=eff_k, dim=-1, largest=True, sorted=True)

                topk_ids_cpu[start:end, t0_c:t1_c, :] = idxs.to(torch.int32).cpu()
                topk_lp_cpu[start:end, t0_c:t1_c, :] = vals.clamp_min(-50.0).to(torch.float16).cpu()

                kl_c = kl_m[:, t0_c:t1_c]
                if bool(kl_c.any().item()):
                    mass = torch.exp(vals).sum(dim=-1)
                    prob_mass_sum += float(mass[kl_c].sum().item())
                    active_kl_tokens += int(kl_c.sum().item())

                ce_c = ce_m[:, t0_c:t1_c]
                if bool(ce_c.any().item()):
                    tgt_c = targets_b[:, t0_c:t1_c].unsqueeze(-1)
                    nll_c = -lp_chunk.gather(dim=-1, index=tgt_c).squeeze(-1)
                    nll_sum += float(nll_c[ce_c].sum().item())
                    active_ce_tokens += int(ce_c.sum().item())

                del lp_chunk, vals, idxs

            del outputs, logits, ids_b, attn_b, targets_b, kl_m, ce_m

            if (b_idx + 1) % log_every == 0 or (b_idx + 1) == n_batches:
                elapsed = time.perf_counter() - t0
                done_tok = end * S
                print(
                    f"[TEACHER-CACHE:{split_data.name}] {end}/{N} seqs "
                    f"({done_tok / max(1e-6, elapsed):.0f} tok/s, {elapsed:.1f}s)",
                    flush=True,
                )

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    assert topk_ids_cpu is not None and topk_lp_cpu is not None
    tensors: dict[str, torch.Tensor] = {
        "input_ids": split_data.input_ids.contiguous(),
        "attention_mask": split_data.attention_mask.contiguous(),
        "kl_mask": split_data.kl_mask.contiguous(),
        "ce_mask": split_data.ce_mask.contiguous(),
        "topk_ids": topk_ids_cpu.contiguous(),
        "topk_logprobs": topk_lp_cpu.contiguous(),
    }

    total_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    stats: dict[str, Any] = {
        "name": split_data.name,
        "num_seqs": N,
        "seq_len": S,
        "vocab_size": vocab_size,
        "topk": eff_k,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024**2), 3),
        "mean_topk_prob_mass": round(prob_mass_sum / max(1, active_kl_tokens), 6),
        "mean_teacher_ce_nll": round(nll_sum / max(1, active_ce_tokens), 5) if active_ce_tokens > 0 else None,
        "active_kl_tokens": active_kl_tokens,
        "active_ce_tokens": active_ce_tokens,
        "forward_seconds": round(elapsed_s, 2),
        "forward_tok_per_s": round((N * S) / max(1e-6, elapsed_s), 1),
        "source": split_data.meta,
    }
    return tensors, stats


def save_teacher_shard(
    tensors: dict[str, Any],
    path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically save a cached teacher shard to `.safetensors`."""
    from safetensors.torch import save_file

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp"
    str_meta = {k: json.dumps(v) if not isinstance(v, str) else v for k, v in (metadata or {}).items()}
    save_file({k: v.detach().cpu().contiguous() for k, v in tensors.items()}, str(tmp_path), metadata=str_meta)
    os.replace(tmp_path, out_path)
    return out_path


def load_teacher_shard(path: str | Path) -> dict[str, Any]:
    """Load a cached teacher shard from `.safetensors` onto CPU."""
    from safetensors.torch import load_file

    return load_file(str(path), device="cpu")


def build_and_save_teacher_cache(
    model: Any,
    tokenizer: Any,
    *,
    output_dir: str | Path = TEACHER_CACHE_DIR,
    num_wt2_seqs: int = 384,
    wt2_seq_len: int = 512,
    num_gsm8k_examples: int = 640,
    gsm8k_seq_len: int = 384,
    topk: int = 64,
    batch_size: int = 4,
    logit_chunk_tokens: int = 64,
    kl_on_prompt: bool = True,
    device: str = "cuda",
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    seed: int = 42,
    allow_fewer_wt2: bool = True,
) -> dict[str, Any]:
    """End-to-end teacher cache builder: strict-train WT2 + GSM8K -> `/vol/teacher_cache/`.

    Setting `num_wt2_seqs=0` or `num_gsm8k_examples=0` skips rebuilding that shard and
    preserves any existing shard + metadata already present in `output_dir`
    """
    if num_wt2_seqs <= 0 and num_gsm8k_examples <= 0:
        raise ValueError("At least one of num_wt2_seqs or num_gsm8k_examples must be > 0")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    # Load prior meta.json if present so single-shard refreshes preserve untouched shards
    existing_shards: dict[str, Any] = {}
    meta_path = out_dir / "meta.json"
    if meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(prev_meta.get("shards"), dict):
                existing_shards = dict(prev_meta["shards"])
        except Exception:
            existing_shards = {}

    shards_meta: dict[str, Any] = {}

    if num_wt2_seqs > 0:
        wt2_split = build_wikitext2_train_split(
            tokenizer,
            num_seqs=num_wt2_seqs,
            seq_len=wt2_seq_len,
            split="train",
            dataset_cache_dir=dataset_cache_dir,
            allow_fewer=allow_fewer_wt2,
        )
        print(f"[TEACHER-CACHE] WT2 train prepared: {wt2_split.meta}", flush=True)
        wt2_tensors, wt2_stats = cache_teacher_topk_logits(
            model,
            wt2_split,
            topk=topk,
            batch_size=batch_size,
            logit_chunk_tokens=logit_chunk_tokens,
            device=device,
        )
        wt2_path = save_teacher_shard(wt2_tensors, out_dir / "wt2_train.safetensors", metadata={"split": "train"})
        del wt2_tensors
        shards_meta["wt2_train"] = {"file": wt2_path.name, **wt2_stats}
    elif (out_dir / "wt2_train.safetensors").exists() and "wt2_train" in existing_shards:
        shards_meta["wt2_train"] = existing_shards["wt2_train"]
        print("[TEACHER-CACHE] Keeping existing wt2_train.safetensors untouched.", flush=True)

    if num_gsm8k_examples > 0:
        gsm_split = build_gsm8k_train_split(
            tokenizer,
            num_examples=num_gsm8k_examples,
            seq_len=gsm8k_seq_len,
            split="train",
            kl_on_prompt=kl_on_prompt,
            dataset_cache_dir=dataset_cache_dir,
            seed=seed,
        )
        print(f"[TEACHER-CACHE] GSM8K train prepared: {gsm_split.meta}", flush=True)
        gsm_tensors, gsm_stats = cache_teacher_topk_logits(
            model,
            gsm_split,
            topk=topk,
            batch_size=batch_size,
            logit_chunk_tokens=logit_chunk_tokens,
            device=device,
        )
        gsm_path = save_teacher_shard(gsm_tensors, out_dir / "gsm8k_train.safetensors", metadata={"split": "train"})
        del gsm_tensors
        shards_meta["gsm8k_train"] = {"file": gsm_path.name, **gsm_stats}
    elif (out_dir / "gsm8k_train.safetensors").exists() and "gsm8k_train" in existing_shards:
        shards_meta["gsm8k_train"] = existing_shards["gsm8k_train"]
        print("[TEACHER-CACHE] Keeping existing gsm8k_train.safetensors untouched.", flush=True)

    total_mib = round(sum(float(v.get("total_mib", 0.0)) for v in shards_meta.values()), 3)
    summary: dict[str, Any] = {
        "format_version": "teacher_cache_v1",
        "strict_train_only": True,
        "topk": topk,
        "seed": seed,
        "output_dir": str(out_dir),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "total_mib": total_mib,
        "shards": shards_meta,
    }
    tmp_meta = out_dir / ".meta.json.tmp"
    tmp_meta.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(tmp_meta, meta_path)
    return summary


# 4. Modal A100-80GB Single-Pass Teacher Cache Builder (~2.5 min, ~$0.16)

if modal is not None:
    from modal_infra.modal_app import VOLUME, SpendTracker, cuda_image, read_spend_log

    app = modal.App(TEACHER_CACHE_APP_NAME)

    def _run_teacher_cache_on_gpu(
        *,
        gpu_label: str,
        task_name: str,
        num_wt2_seqs: int,
        wt2_seq_len: int,
        num_gsm8k_examples: int,
        gsm8k_seq_len: int,
        topk: int,
        batch_size: int,
        logit_chunk_tokens: int,
        output_dir: str,
        seed: int,
    ) -> dict[str, Any]:
        import torch
        from modal_infra.model_loader import load_hf_model_and_tokenizer

        with SpendTracker(
            task=task_name,
            gpu=gpu_label,
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            print(f"=== LOADING BF16 TEACHER Qwen/Qwen3.8-27B ({gpu_label}) ===", flush=True)
            model, tokenizer, load_meta = load_hf_model_and_tokenizer(
                MODEL_DIR,
                dtype=torch.bfloat16,
                device_map="cuda:0",
            )
            print(json.dumps(load_meta, indent=2), flush=True)

            summary = build_and_save_teacher_cache(
                model,
                tokenizer,
                output_dir=output_dir,
                num_wt2_seqs=num_wt2_seqs,
                wt2_seq_len=wt2_seq_len,
                num_gsm8k_examples=num_gsm8k_examples,
                gsm8k_seq_len=gsm8k_seq_len,
                topk=topk,
                batch_size=batch_size,
                logit_chunk_tokens=logit_chunk_tokens,
                device="cuda",
                dataset_cache_dir=HF_CACHE_DIR,
                seed=seed,
            )
            VOLUME.commit()

        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        summary["load_meta"] = load_meta
        summary["spend"] = tracker.record
        summary["cumulative_usd"] = total_usd
        (Path(output_dir) / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        VOLUME.commit()
        print("=== TEACHER CACHE SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return summary

    @app.function(
        image=cuda_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def build_teacher_cache_remote(
        num_wt2_seqs: int = 384,
        wt2_seq_len: int = 512,
        num_gsm8k_examples: int = 640,
        gsm8k_seq_len: int = 384,
        topk: int = 64,
        batch_size: int = 4,
        logit_chunk_tokens: int = 64,
        output_dir: str = TEACHER_CACHE_DIR,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run ONE BF16 teacher pass on A100-80GB to cache sparse top-K log-probs."""
        return _run_teacher_cache_on_gpu(
            gpu_label="A100-80GB",
            task_name="distill_build_teacher_cache_a100_80gb",
            num_wt2_seqs=num_wt2_seqs,
            wt2_seq_len=wt2_seq_len,
            num_gsm8k_examples=num_gsm8k_examples,
            gsm8k_seq_len=gsm8k_seq_len,
            topk=topk,
            batch_size=batch_size,
            logit_chunk_tokens=logit_chunk_tokens,
            output_dir=output_dir,
            seed=seed,
        )

    @app.function(
        image=cuda_image,
        gpu="H100",
        cpu=8.0,
        memory=65536,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def build_teacher_cache_remote_h100(
        num_wt2_seqs: int = 512,
        wt2_seq_len: int = 512,
        num_gsm8k_examples: int = 1024,
        gsm8k_seq_len: int = 320,
        topk: int = 64,
        batch_size: int = 8,
        logit_chunk_tokens: int = 64,
        output_dir: str = TEACHER_CACHE_DIR,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run ONE BF16 teacher pass on H100-80GB to cache sparse top-K log-probs."""
        return _run_teacher_cache_on_gpu(
            gpu_label="H100",
            task_name="distill_build_teacher_cache_h100",
            num_wt2_seqs=num_wt2_seqs,
            wt2_seq_len=wt2_seq_len,
            num_gsm8k_examples=num_gsm8k_examples,
            gsm8k_seq_len=gsm8k_seq_len,
            topk=topk,
            batch_size=batch_size,
            logit_chunk_tokens=logit_chunk_tokens,
            output_dir=output_dir,
            seed=seed,
        )

    @app.local_entrypoint()
    def main(
        gpu: str = "a100",
        num_wt2: int = 512,
        wt2_seq_len: int = 512,
        num_gsm8k: int = 1024,
        gsm8k_seq_len: int = 320,
        topk: int = 64,
        batch_size: int = 8,
        logit_chunk_tokens: int = 128,
        output_dir: str = TEACHER_CACHE_DIR,
        seed: int = 42,
    ) -> None:
        fn = build_teacher_cache_remote_h100 if gpu.lower() == "h100" else build_teacher_cache_remote
        res = fn.remote(
            num_wt2_seqs=num_wt2,
            wt2_seq_len=wt2_seq_len,
            num_gsm8k_examples=num_gsm8k,
            gsm8k_seq_len=gsm8k_seq_len,
            topk=topk,
            batch_size=batch_size,
            logit_chunk_tokens=logit_chunk_tokens,
            output_dir=output_dir,
            seed=seed,
        )
        print(json.dumps(res, indent=2))
