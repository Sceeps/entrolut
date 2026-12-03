"""Rotated diagonal Hessian collector across all transformer linear layers."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

LAYER_LINEAR_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

ELIGIBLE_ROLES: frozenset[str] = frozenset(
    {
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    }
)


def format_gsm8k_cot_example(question: str, answer: str) -> str:
    """Format a GSM8K train (question, rationale + #### answer) pair into Qwen3.8 CoT chat text."""
    if "####" in answer:
        rationale, final_ans = answer.rsplit("####", 1)
        rationale = rationale.strip()
        final_ans = final_ans.strip()
    else:
        rationale = answer.strip()
        final_ans = ""

    assistant_body = f"<think>\n{rationale}\n</think>\n\n#### {final_ans}" if final_ans else rationale
    return (
        f"<|im_start|>user\nQuestion: {question.strip()}\n"
        f"Solve step by step and end with `#### <number>`.<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant_body}<|im_end|>\n"
    )


def build_calibration_sequences(
    tokenizer: Any,
    num_wikitext: int = 32,
    num_gsm8k: int = 32,
    seq_len: int = 512,
    dataset_cache_dir: str | None = "/vol/hf_cache",
) -> tuple[Any, dict[str, Any]]:
    """Build [num_wikitext + num_gsm8k, seq_len] calibration token IDs (WikiText2 + GSM8K CoT)."""
    import torch
    from datasets import load_dataset

    t0 = time.perf_counter()

    # 1. WikiText-2 train sequences (strictly separate from test split)
    wt_ds = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="train",
        cache_dir=dataset_cache_dir,
    )
    wt_needed = num_wikitext * seq_len
    wt_ids_list: list[int] = []
    buf_lines: list[str] = []
    buf_chars = 0
    for line in wt_ds["text"]:
        if not line or not line.strip():
            continue
        buf_lines.append(line.strip())
        buf_chars += len(line)
        # Tokenize in batches of ~64k chars until we have enough tokens
        if buf_chars >= 64_000:
            toks = tokenizer("\n\n".join(buf_lines), add_special_tokens=False)["input_ids"]
            wt_ids_list.extend(toks)
            buf_lines.clear()
            buf_chars = 0
            if len(wt_ids_list) >= wt_needed:
                break
    if len(wt_ids_list) < wt_needed and buf_lines:
        wt_ids_list.extend(tokenizer("\n\n".join(buf_lines), add_special_tokens=False)["input_ids"])

    if len(wt_ids_list) < wt_needed:
        raise RuntimeError(
            f"WikiText-2 train produced only {len(wt_ids_list)} tokens, need {wt_needed}"
        )
    wt_chunks = torch.tensor(wt_ids_list[:wt_needed], dtype=torch.long).reshape(
        num_wikitext, seq_len
    )

    # 2. GSM8K train question + CoT rationale sequences packed into contiguous seq_len chunks
    gsm_ds = load_dataset(
        "openai/gsm8k",
        "main",
        split="train",
        cache_dir=dataset_cache_dir,
    )
    gsm_needed = num_gsm8k * seq_len
    gsm_ids_list: list[int] = []
    gsm_examples_used = 0
    for row in gsm_ds:
        formatted = format_gsm8k_cot_example(row["question"], row["answer"])
        toks = tokenizer(formatted, add_special_tokens=False)["input_ids"]
        gsm_ids_list.extend(toks)
        gsm_examples_used += 1
        if len(gsm_ids_list) >= gsm_needed:
            break

    if len(gsm_ids_list) < gsm_needed:
        raise RuntimeError(
            f"GSM8K train produced only {len(gsm_ids_list)} tokens, need {gsm_needed}"
        )
    gsm_chunks = torch.tensor(gsm_ids_list[:gsm_needed], dtype=torch.long).reshape(
        num_gsm8k, seq_len
    )

    all_chunks = torch.cat([wt_chunks, gsm_chunks], dim=0).contiguous()
    meta = {
        "num_wikitext_seqs": num_wikitext,
        "num_gsm8k_seqs": num_gsm8k,
        "gsm8k_train_examples_packed": gsm_examples_used,
        "total_seqs": int(all_chunks.shape[0]),
        "seq_len": seq_len,
        "total_tokens": int(all_chunks.numel()),
        "prep_seconds": round(time.perf_counter() - t0, 2),
    }
    return all_chunks, meta


def collect_rotated_hessians(
    model: Any,
    tokenizer: Any,
    num_wikitext: int = 32,
    num_gsm8k: int = 32,
    seq_len: int = 512,
    batch_size: int = 2,
    device: str = "cuda",
    dataset_cache_dir: str | None = "/vol/hf_cache",
    save_path: str | Path | None = None,
    meta_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Collect exact rotated diagonal Hessians `E[(H_256 x)^2]` for all 400 target linear layers.

    Returns:
        (hessians_dict, summary_meta) where `hessians_dict` maps
        `module_name -> torch.Tensor(shape=[K], dtype=torch.float32)` on CPU.
    """
    import torch
    import torch.nn as nn
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform

    cal_chunks, cal_meta = build_calibration_sequences(
        tokenizer=tokenizer,
        num_wikitext=num_wikitext,
        num_gsm8k=num_gsm8k,
        seq_len=seq_len,
        dataset_cache_dir=dataset_cache_dir,
    )
    print(f"[HESSIAN] Prepared calibration set: {cal_meta}", flush=True)

    h_sum: dict[str, torch.Tensor] = {}
    h_count: dict[str, int] = {}
    module_shapes: dict[str, list[int]] = {}
    skipped: list[dict[str, Any]] = []
    hooks: list[Any] = []

    def _make_hook(mod_name: str):
        def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            x_2d = x.reshape(-1, x.shape[-1])
            x_rot = block_hadamard_transform(x_2d.to(torch.float32), block_size=H_BLOCK)
            sq_sum = (x_rot * x_rot).sum(dim=0, dtype=torch.float64)
            if mod_name not in h_sum:
                h_sum[mod_name] = sq_sum
                h_count[mod_name] = int(x_rot.shape[0])
            else:
                h_sum[mod_name] += sq_sum
                h_count[mod_name] += int(x_rot.shape[0])

        return _pre_hook

    for mod_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        m = LAYER_LINEAR_RE.match(mod_name)
        if not m:
            continue
        role = m.group(2)
        M, K = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        if role not in ELIGIBLE_ROLES or M % 32 != 0 or K % 512 != 0:
            skipped.append({"name": mod_name, "shape": [M, K]})
            continue
        module_shapes[mod_name] = [M, K]
        hooks.append(mod.register_forward_pre_hook(_make_hook(mod_name)))

    print(
        f"[HESSIAN] Registered {len(hooks)} forward pre-hooks across 64 layers "
        f"(skipped {len(skipped)} small layer linears).",
        flush=True,
    )

    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            n_seqs = int(cal_chunks.shape[0])
            for start in range(0, n_seqs, batch_size):
                batch_ids = cal_chunks[start : start + batch_size].to(device, non_blocking=True)
                _ = model(input_ids=batch_ids, use_cache=False)
                del batch_ids
                if (start // batch_size + 1) % 8 == 0 or start + batch_size >= n_seqs:
                    done = min(start + batch_size, n_seqs)
                    print(
                        f"[HESSIAN] Forward progress: {done}/{n_seqs} seqs "
                        f"({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        for hk in hooks:
            hk.remove()

    fwd_s = time.perf_counter() - t0

    hessians: dict[str, torch.Tensor] = {}
    nan_or_inf: list[str] = []
    max_over_mean_ratios: list[float] = []
    total_floats = 0

    for mod_name in sorted(module_shapes.keys()):
        if mod_name not in h_sum or h_count.get(mod_name, 0) == 0:
            raise RuntimeError(f"Hook never fired for module '{mod_name}'!")
        h_diag = (h_sum[mod_name] / float(h_count[mod_name])).to(torch.float32).cpu().contiguous()
        if not torch.isfinite(h_diag).all():
            nan_or_inf.append(mod_name)
        mean_val = float(h_diag.mean().item())
        max_val = float(h_diag.max().item())
        if mean_val > 0:
            max_over_mean_ratios.append(max_val / mean_val)
        hessians[mod_name] = h_diag
        total_floats += int(h_diag.numel())

    if nan_or_inf:
        raise RuntimeError(f"Non-finite Hessian values detected in: {nan_or_inf[:10]}")

    file_size_mb: float | None = None
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(hessians, str(save_path))
        file_size_mb = round(save_path.stat().st_size / (1024**2), 3)
        print(f"[HESSIAN] Saved {len(hessians)} tensors to {save_path} ({file_size_mb} MiB)", flush=True)

    max_over_mean_ratios.sort()
    summary: dict[str, Any] = {
        "num_modules": len(hessians),
        "num_skipped_layer_linears": len(skipped),
        "total_floats": total_floats,
        "expected_tokens_per_module": cal_meta["total_tokens"],
        "min_tokens_seen": min(h_count.values()),
        "max_tokens_seen": max(h_count.values()),
        "forward_seconds": round(fwd_s, 2),
        "forward_tok_per_s": round(cal_meta["total_tokens"] / max(1e-6, fwd_s), 1),
        "h_block": H_BLOCK,
        "dtype": "float32",
        "save_path": str(save_path) if save_path is not None else None,
        "file_size_mb": file_size_mb,
        "anisotropy_max_over_mean": {
            "min": round(max_over_mean_ratios[0], 2) if max_over_mean_ratios else 0.0,
            "median": (
                round(max_over_mean_ratios[len(max_over_mean_ratios) // 2], 2)
                if max_over_mean_ratios
                else 0.0
            ),
            "p95": (
                round(max_over_mean_ratios[int(0.95 * (len(max_over_mean_ratios) - 1))], 2)
                if max_over_mean_ratios
                else 0.0
            ),
            "max": round(max_over_mean_ratios[-1], 2) if max_over_mean_ratios else 0.0,
        },
        "sample_keys": list(hessians.keys())[:8],
        "calibration": cal_meta,
    }

    if meta_path is not None:
        meta_path = Path(meta_path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return hessians, summary
