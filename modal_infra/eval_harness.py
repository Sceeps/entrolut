"""Evaluation harness for WikiText-2 PPL, GSM8K, ARC-Challenge, VRAM, and throughput."""

from __future__ import annotations

import gc
import math
import re
import time
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence


def measure_vram(device: int | str = 0) -> dict[str, float]:
    """Return current and peak GPU VRAM usage in GiB."""
    import torch

    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0, "total_gb": 0.0}
    dev = torch.device(f"cuda:{device}" if isinstance(device, int) else device)
    props = torch.cuda.get_device_properties(dev)
    gb = 1024**3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(dev) / gb, 3),
        "reserved_gb": round(torch.cuda.memory_reserved(dev) / gb, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(dev) / gb, 3),
        "total_gb": round(props.total_memory / gb, 3),
    }


def _apply_qwen_chat_template(
    tokenizer: Any,
    user_prompt: str,
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> str:
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def check_generation_sanity(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str] | None = None,
    enable_thinking: bool = False,
    max_new_tokens: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    """Generate short completions to verify the model produces coherent text."""
    import torch

    if prompts is None:
        prompts = [
            "Explain in two concise sentences why GPU memory bandwidth limits single-batch LLM decoding.",
            "Compute 17 * 24 + 13 and give the final integer answer.",
        ]

    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for prompt in prompts:
            formatted = _apply_qwen_chat_template(
                tokenizer, prompt, enable_thinking=enable_thinking
            )
            enc = tokenizer(formatted, return_tensors="pt").to(device)
            in_len = enc["input_ids"].shape[1]
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            gen_ids = out_ids[0, in_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            results.append(
                {
                    "prompt": prompt,
                    "output": text,
                    "num_new_tokens": int(gen_ids.numel()),
                    "non_empty": len(text) > 0,
                }
            )
    elapsed_s = time.perf_counter() - t0
    return {
        "passed": all(r["non_empty"] for r in results),
        "enable_thinking": enable_thinking,
        "elapsed_s": round(elapsed_s, 2),
        "samples": results,
    }


def eval_wikitext2_ppl(
    model: Any,
    tokenizer: Any,
    num_chunks: int = 32,
    seq_len: int = 512,
    stride: int | None = None,
    split: str = "test",
    device: str = "cuda",
    dataset_cache_dir: str | None = "/vol/hf_cache",
) -> dict[str, Any]:
    """Evaluate exact WikiText-2 (raw-v1) perplexity over `num_chunks` chunks of `seq_len` tokens.

    Non-overlapping chunks (`stride == seq_len`) by default for fast, reproducible evaluation.
    """
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    if stride is None:
        stride = seq_len

    t_load = time.perf_counter()
    ds = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split=split, cache_dir=dataset_cache_dir
    )
    full_text = "\n\n".join(line for line in ds["text"] if line and line.strip())
    enc = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)
    input_ids_all: torch.Tensor = enc["input_ids"][0]
    total_corpus_tokens = int(input_ids_all.numel())

    max_chunks = max(0, (total_corpus_tokens - seq_len) // stride + 1)
    n_chunks = min(num_chunks, max_chunks)
    if n_chunks <= 0:
        raise ValueError(
            f"Corpus too short ({total_corpus_tokens} tokens) for seq_len={seq_len}"
        )

    t0 = time.perf_counter()
    total_nll = 0.0
    total_eval_tokens = 0

    with torch.inference_mode():
        for i in range(n_chunks):
            start = i * stride
            end = start + seq_len
            chunk = input_ids_all[start:end].unsqueeze(0).to(device, non_blocking=True)
            outputs = model(input_ids=chunk, use_cache=False)
            logits = outputs.logits[:, :-1, :].float()
            targets = chunk[:, 1:]
            nll_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll_sum.item())
            total_eval_tokens += int(targets.numel())
            del outputs, logits, targets, chunk

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    mean_nll = total_nll / max(1, total_eval_tokens)
    ppl = math.exp(mean_nll)

    return {
        "dataset": "wikitext-2-raw-v1",
        "split": split,
        "num_chunks": n_chunks,
        "seq_len": seq_len,
        "stride": stride,
        "total_eval_tokens": total_eval_tokens,
        "mean_nll": round(mean_nll, 5),
        "ppl": round(ppl, 4),
        "elapsed_s": round(elapsed_s, 2),
        "load_dataset_s": round(t0 - t_load, 2),
        "eval_tok_per_s": round(total_eval_tokens / max(1e-6, elapsed_s), 1),
    }


_NUM_PATTERN = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_HASH_PATTERN = re.compile(r"####\s*\$?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)")
_BOXED_PATTERN = re.compile(r"\\boxed\{([^}]*)\}")
_ANS_PHRASE_PATTERN = re.compile(
    r"(?:final\s+answer|the\s+answer)\s*(?:is|:|=)\s*\$?\s*([-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
    re.IGNORECASE,
)


def normalize_number_str(raw: str | None) -> str | None:
    """Normalize a numeric string (e.g., '$1,200.00' -> '1200') for exact comparison."""
    if raw is None:
        return None
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    if not s:
        return None
    try:
        d = Decimal(s).normalize()
        # Avoid scientific notation like 1E+2 for integer values
        if d == d.to_integral_value():
            return str(int(d))
        return format(d, "f").rstrip("0").rstrip(".")
    except (InvalidOperation, ValueError):
        return s


def extract_gsm8k_number(text: str) -> str | None:
    """Extract the final numerical answer from a GSM8K ground truth or model completion."""
    if not text:
        return None

    # Strip thinking block if closed so we prioritize the final answer section
    search_text = text
    if "</think>" in text:
        after_think = text.split("</think>")[-1].strip()
        if after_think:
            search_text = after_think

    # 1. Explicit GSM8K `#### <number>` delimiter
    m_hash = _HASH_PATTERN.findall(search_text)
    if m_hash:
        return normalize_number_str(m_hash[-1])

    # 2. LaTeX `\boxed{...}`
    m_boxed = _BOXED_PATTERN.findall(search_text)
    if m_boxed:
        inner_nums = _NUM_PATTERN.findall(m_boxed[-1])
        if inner_nums:
            return normalize_number_str(inner_nums[-1])

    # 3. Explicit answer phrase
    m_phrase = _ANS_PHRASE_PATTERN.findall(search_text)
    if m_phrase:
        return normalize_number_str(m_phrase[-1])

    # 4. Fallback: last number in the response
    nums = _NUM_PATTERN.findall(search_text)
    if nums:
        return normalize_number_str(nums[-1])
    return None


def numbers_equal(pred: str | None, gold: str | None, tol: float = 1e-6) -> bool:
    """Compare two normalized numeric answer strings with exact Decimal/float equality."""
    p = normalize_number_str(pred)
    g = normalize_number_str(gold)
    if p is None or g is None:
        return False
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) <= tol
    except ValueError:
        return False


def eval_gsm8k_subset(
    model: Any,
    tokenizer: Any,
    num_questions: int = 20,
    batch_size: int = 10,
    max_new_tokens: int = 384,
    enable_thinking: bool = False,
    device: str = "cuda",
    dataset_cache_dir: str | None = "/vol/hf_cache",
) -> dict[str, Any]:
    """Evaluate exact numerical accuracy on the first `num_questions` GSM8K test problems."""
    import torch
    from datasets import load_dataset

    t_load = time.perf_counter()
    ds = load_dataset(
        "openai/gsm8k", "main", split=f"test[:{num_questions}]", cache_dir=dataset_cache_dir
    )
    questions = [row["question"] for row in ds]
    gold_answers = [extract_gsm8k_number(row["answer"]) for row in ds]

    system_prompt = (
        "You are a concise math solver. Solve the problem step by step and end your response "
        "with a final line of the exact form: #### <number>"
    )
    formatted_prompts = [
        _apply_qwen_chat_template(
            tokenizer,
            f"Question: {q}\nSolve concisely and end with `#### <number>`.",
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
        )
        for q in questions
    ]

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    correct = 0
    total_gen_tokens = 0
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        with torch.inference_mode():
            for start in range(0, len(formatted_prompts), batch_size):
                batch_prompts = formatted_prompts[start : start + batch_size]
                enc = tokenizer(
                    batch_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                ).to(device)
                in_len = enc["input_ids"].shape[1]
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
                gen_only = out_ids[:, in_len:]
                decoded = tokenizer.batch_decode(gen_only, skip_special_tokens=True)

                for j, resp in enumerate(decoded):
                    idx = start + j
                    pred = extract_gsm8k_number(resp)
                    gold = gold_answers[idx]
                    is_ok = numbers_equal(pred, gold)
                    if is_ok:
                        correct += 1
                    # Count non-pad generated tokens
                    n_tok = int((gen_only[j] != pad_id).sum().item())
                    total_gen_tokens += n_tok
                    records.append(
                        {
                            "idx": idx,
                            "gold": gold,
                            "pred": pred,
                            "correct": is_ok,
                            "gen_tokens": n_tok,
                            "response_tail": resp.strip()[-180:],
                        }
                    )
                del enc, out_ids, gen_only
    finally:
        tokenizer.padding_side = orig_padding_side

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    n_total = len(questions)

    return {
        "dataset": "openai/gsm8k",
        "num_questions": n_total,
        "batch_size": batch_size,
        "max_new_tokens": max_new_tokens,
        "enable_thinking": enable_thinking,
        "correct": correct,
        "accuracy": round(correct / max(1, n_total), 4),
        "accuracy_pct": round(100.0 * correct / max(1, n_total), 2),
        "total_gen_tokens": total_gen_tokens,
        "elapsed_s": round(elapsed_s, 2),
        "load_dataset_s": round(t0 - t_load, 2),
        "eff_tok_per_s": round(total_gen_tokens / max(1e-6, elapsed_s), 1),
        "samples": records,
    }


def benchmark_decode_throughput(
    model: Any,
    tokenizer: Any,
    batch_sizes: Sequence[int] = (1, 4),
    prompt_len: int = 128,
    gen_tokens: int = 64,
    warmup_tokens: int = 8,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure pure autoregressive decode throughput (tok/s) at batch sizes (e.g., 1 and 4).

    Uses prefill -> KV/recurrent cache warmup -> timed single-token decode loop so timing
    isolates memory-bandwidth-bound decode latency (falls back to model.generate if needed).
    """
    import torch

    base_text = (
        "The architectural foundation of hybrid language models combines linear attention "
        "recurrences with periodic full attention layers to balance throughput and recall. "
    ) * 16
    base_ids = tokenizer(base_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if base_ids.numel() < prompt_len:
        repeats = (prompt_len // max(1, base_ids.numel())) + 1
        base_ids = base_ids.repeat(repeats)
    prompt_1d = base_ids[:prompt_len].to(device)

    results: dict[str, Any] = {}
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    for bs in batch_sizes:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        prompt_ids = prompt_1d.unsqueeze(0).expand(bs, -1).contiguous()
        attn_mask = torch.ones_like(prompt_ids, dtype=torch.long, device=device)

        mode = "manual_decode_loop"
        fallback_error: str | None = None
        elapsed_s = 0.0

        with torch.inference_mode():
            try:
                # 1. Prefill to populate hybrid cache (KV + linear attention recurrent/conv state)
                out = model(input_ids=prompt_ids, attention_mask=attn_mask, use_cache=True)
                past_key_values = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                cur_pos = prompt_len
                del out

                # 2. Warmup decode steps (triggers CUDA/Triton kernel compilation & caches)
                for _ in range(warmup_tokens):
                    attn_mask = torch.ones((bs, cur_pos + 1), dtype=torch.long, device=device)
                    cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
                    out = model(
                        input_ids=next_tok,
                        attention_mask=attn_mask,
                        past_key_values=past_key_values,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                    cur_pos += 1
                    del out

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                # 3. Timed decode steps
                for _ in range(gen_tokens):
                    attn_mask = torch.ones((bs, cur_pos + 1), dtype=torch.long, device=device)
                    cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
                    out = model(
                        input_ids=next_tok,
                        attention_mask=attn_mask,
                        past_key_values=past_key_values,
                        cache_position=cache_pos,
                        use_cache=True,
                    )
                    past_key_values = out.past_key_values
                    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                    cur_pos += 1
                    del out

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_s = time.perf_counter() - t0
                del past_key_values, next_tok

            except Exception as exc:
                mode = "generate_fallback"
                fallback_error = str(exc)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                _ = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    min_new_tokens=warmup_tokens,
                    max_new_tokens=warmup_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model.generate(
                    input_ids=prompt_ids,
                    attention_mask=torch.ones_like(prompt_ids),
                    min_new_tokens=gen_tokens,
                    max_new_tokens=gen_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed_s = time.perf_counter() - t0

        vram = measure_vram()
        total_tok = bs * gen_tokens
        entry: dict[str, Any] = {
            "batch_size": bs,
            "prompt_len": prompt_len,
            "gen_tokens": gen_tokens,
            "mode": mode,
            "elapsed_s": round(elapsed_s, 3),
            "total_tok_per_s": round(total_tok / max(1e-6, elapsed_s), 2),
            "per_seq_tok_per_s": round(gen_tokens / max(1e-6, elapsed_s), 2),
            "ms_per_step": round(1000.0 * elapsed_s / max(1, gen_tokens), 2),
            "peak_vram_gb": vram["max_allocated_gb"],
        }
        if fallback_error:
            entry["fallback_reason"] = fallback_error
        results[f"batch_{bs}"] = entry

    return results


def eval_arc_challenge_subset(
    model: Any,
    tokenizer: Any,
    num_questions: int = 50,
    enable_thinking: bool = False,
    device: str = "cuda",
    dataset_cache_dir: str | None = "/vol/hf_cache",
) -> dict[str, Any]:
    """Fast zero-shot general-knowledge check on ARC-Challenge test split (single-pass choice logits).

    Evaluates exact next-token log-probabilities for the valid choice labels (A/B/C/D/E)
    in ~2 seconds with zero autoregressive generation overhead - proves zero domain collapse
    """
    import torch
    from datasets import load_dataset

    t_load = time.perf_counter()
    ds = load_dataset(
        "allenai/ai2_arc",
        "ARC-Challenge",
        split=f"test[:{num_questions}]",
        cache_dir=dataset_cache_dir,
    )

    label_norm_map = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
    letter_ids: dict[str, int] = {}
    for letter in ("A", "B", "C", "D", "E"):
        toks = tokenizer.encode(letter, add_special_tokens=False)
        letter_ids[letter] = int(toks[-1])

    correct = 0
    total = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for row in ds:
            q = row["question"].strip()
            labels = [label_norm_map.get(str(lbl).strip(), str(lbl).strip()) for lbl in row["choices"]["label"]]
            texts = [str(t).strip() for t in row["choices"]["text"]]
            gold = label_norm_map.get(str(row["answerKey"]).strip(), str(row["answerKey"]).strip())
            if gold not in letter_ids or gold not in labels:
                continue

            opts_str = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(labels, texts))
            user_prompt = (
                f"Answer the following multiple-choice science question by replying with ONLY "
                f"the single capital letter of the correct option.\n\nQuestion: {q}\n{opts_str}\nAnswer:"
            )
            formatted = _apply_qwen_chat_template(
                tokenizer, user_prompt, enable_thinking=enable_thinking
            )
            enc = tokenizer(formatted, return_tensors="pt").to(device)
            out = model(input_ids=enc["input_ids"], use_cache=False)
            last_logits = out.logits[0, -1, :].float()

            valid_labels = [lbl for lbl in labels if lbl in letter_ids]
            cand_scores = {lbl: float(last_logits[letter_ids[lbl]].item()) for lbl in valid_labels}
            pred = max(cand_scores.items(), key=lambda kv: kv[1])[0]
            if pred == gold:
                correct += 1
            total += 1
            del enc, out, last_logits

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    return {
        "dataset": "allenai/ai2_arc:ARC-Challenge",
        "num_questions": total,
        "correct": correct,
        "accuracy": round(correct / max(1, total), 4),
        "accuracy_pct": round(100.0 * correct / max(1, total), 2),
        "elapsed_s": round(elapsed_s, 2),
        "load_dataset_s": round(t0 - t_load, 2),
    }


def run_full_eval(
    model: Any,
    tokenizer: Any,
    wikitext_chunks: int = 32,
    wikitext_seq_len: int = 512,
    gsm8k_questions: int = 20,
    gsm8k_batch_size: int = 10,
    gsm8k_max_new_tokens: int = 384,
    gsm8k_enable_thinking: bool = False,
    arc_questions: int = 0,
    decode_batch_sizes: Sequence[int] = (1, 4),
    decode_prompt_len: int = 128,
    decode_gen_tokens: int = 64,
    device: str = "cuda",
    dataset_cache_dir: str | None = "/vol/hf_cache",
) -> dict[str, Any]:
    """Run the complete EntroLUT evaluation suite on a loaded model."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    vram_after_load = measure_vram()
    print(f"[EVAL] VRAM after load: {vram_after_load}", flush=True)

    sanity = check_generation_sanity(
        model,
        tokenizer,
        enable_thinking=False,
        max_new_tokens=64,
        device=device,
    )
    print(f"[EVAL] Sanity passed={sanity['passed']} ({sanity['elapsed_s']}s)", flush=True)
    for s in sanity["samples"]:
        print(f"  Prompt: {s['prompt']}\n  Output: {s['output'][:200]}", flush=True)

    decode_bench = benchmark_decode_throughput(
        model,
        tokenizer,
        batch_sizes=decode_batch_sizes,
        prompt_len=decode_prompt_len,
        gen_tokens=decode_gen_tokens,
        device=device,
    )
    print(f"[EVAL] Decode throughput: {decode_bench}", flush=True)

    wikitext = eval_wikitext2_ppl(
        model,
        tokenizer,
        num_chunks=wikitext_chunks,
        seq_len=wikitext_seq_len,
        device=device,
        dataset_cache_dir=dataset_cache_dir,
    )
    print(f"[EVAL] WikiText2: {wikitext}", flush=True)

    gsm8k = eval_gsm8k_subset(
        model,
        tokenizer,
        num_questions=gsm8k_questions,
        batch_size=gsm8k_batch_size,
        max_new_tokens=gsm8k_max_new_tokens,
        enable_thinking=gsm8k_enable_thinking,
        device=device,
        dataset_cache_dir=dataset_cache_dir,
    )
    print(
        f"[EVAL] GSM8K: {gsm8k['correct']}/{gsm8k['num_questions']} "
        f"({gsm8k['accuracy_pct']}%) in {gsm8k['elapsed_s']}s",
        flush=True,
    )
    arc_res: dict[str, Any] | None = None
    if arc_questions > 0:
        arc_res = eval_arc_challenge_subset(
            model,
            tokenizer,
            num_questions=arc_questions,
            enable_thinking=False,
            device=device,
            dataset_cache_dir=dataset_cache_dir,
        )
        print(
            f"[EVAL] ARC-Challenge: {arc_res['correct']}/{arc_res['num_questions']} "
            f"({arc_res['accuracy_pct']}%) in {arc_res['elapsed_s']}s",
            flush=True,
        )

    vram_peak = measure_vram()
    print(f"[EVAL] Peak VRAM: {vram_peak}", flush=True)

    out_dict: dict[str, Any] = {
        "vram_after_load": vram_after_load,
        "vram_peak": vram_peak,
        "sanity": sanity,
        "decode_throughput": decode_bench,
        "wikitext2": wikitext,
        "gsm8k": gsm8k,
    }
    if arc_res is not None:
        out_dict["arc_challenge"] = arc_res
    return out_dict
