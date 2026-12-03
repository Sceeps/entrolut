"""End-to-end inference and speculative decoding benchmark on Qwen3.8-27B."""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Literal

_HERE = Path(__file__).resolve()
if (_HERE.parent / "entrolut").exists():
    _REPO_ROOT = str(_HERE.parent)
elif Path("/root/entrolut").exists():
    _REPO_ROOT = "/root"
else:
    _REPO_ROOT = str(_HERE.parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

from modal_infra.modal_app import (
    HF_CACHE_DIR,
    MODEL_DIR,
    SPEND_LOG_PATH,
    VOL_PATH,
    VOLUME,
    SpendTracker,
    cuda_image_base,
    read_spend_log,
)

BENCH_APP_NAME = "entrolut-turbo-runtime"
DEFAULT_ELUT_DIR = f"{VOL_PATH}/qwen38_elut"

if modal is not None:
    app = modal.App(BENCH_APP_NAME)
    runtime_image = (
        cuda_image_base.env({"PYTHONPATH": "/root"})
        .add_local_dir(
            str(Path(_REPO_ROOT) / "entrolut"),
            remote_path="/root/entrolut",
            ignore=["distill", "distill/**", "**/__pycache__", "**/*.pyc"],
        )
        .add_local_dir(
            str(Path(_REPO_ROOT) / "modal_infra"),
            remote_path="/root/modal_infra",
            ignore=["**/__pycache__", "**/*.pyc"],
        )
    )
else:
    app = None  # type: ignore[assignment]
    runtime_image = None  # type: ignore[assignment]


BENCH_PROMPTS: dict[str, str] = {
    "gsm8k_math": (
        "Solve step by step and end with `#### <number>`.\n"
        "Question: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning "
        "and bakes muffins for her friends every day with four. She sells the remainder at the "
        "farmers' market daily for $2 per fresh duck egg. How much in dollars does she make "
        "every day at the farmers' market?\nSolution:"
    ),
    "wikitext_prose": (
        "The architectural foundation of modern hybrid language models combines gated linear "
        "attention recurrences with periodic full self-attention layers. By maintaining a fixed-size "
        "recurrent state matrix across three out of every four transformer blocks, the model achieves "
        "constant-memory decoding while preserving long-range retrieval. In detail,"
    ),
    "python_code": (
        "Write a clean, well-documented Python implementation of a ring buffer and a binary search "
        "tree with insert, search, and in-order traversal methods:\n```python\n"
    ),
}


def _vram_stats() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "max_allocated_gb": 0.0, "reserved_gb": 0.0}
    gb = 1024**3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated() / gb, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated() / gb, 3),
        "reserved_gb": round(torch.cuda.memory_reserved() / gb, 3),
    }


def _bench_lm_head_micro(
    bf16_lm_head: Any,
    sample_hidden: Any,
    *,
    modes: tuple[str, ...] = ("bf16", "fp8", "w4a16_g128", "w4a16_g64"),
    batch_sizes: tuple[int, ...] = (1, 4, 5),
    iters: int = 30,
    warmup: int = 10,
) -> dict[str, Any]:
    """Benchmark `lm_head` latency (ms), achieved GB/s, and quality vs BF16 reference."""
    import torch
    from entrolut.runtime.fast_lm_head import FastLMHead, measure_lm_head_quality

    device = sample_hidden.device
    dtype = sample_hidden.dtype
    H = int(sample_hidden.shape[-1])
    results: dict[str, Any] = {}

    for mode in modes:
        try:
            if mode == "w4a16_g64":
                head = FastLMHead.from_lm_head(bf16_lm_head, mode="w4a16", group_size=64)
            elif mode == "w4a16_g128":
                head = FastLMHead.from_lm_head(bf16_lm_head, mode="w4a16", group_size=128)
            else:
                head = FastLMHead.from_lm_head(bf16_lm_head, mode=mode)  # type: ignore[arg-type]
        except Exception as exc:
            results[mode] = {"error": str(exc)}
            continue

        nbytes = head.memory_bytes()
        qual = measure_lm_head_quality(bf16_lm_head, head, sample_hidden)
        timings: dict[str, Any] = {}

        with torch.inference_mode():
            for B in batch_sizes:
                x = torch.randn((B, H), device=device, dtype=dtype)
                for _ in range(warmup):
                    _ = head(x)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    _ = head(x)
                torch.cuda.synchronize(device)
                ms = 1000.0 * (time.perf_counter() - t0) / iters
                gbps = (nbytes / 1e9) / (ms / 1e3) if ms > 0 else 0.0
                timings[f"B{B}_ms"] = round(ms, 3)
                timings[f"B{B}_gbps"] = round(gbps, 1)

            # Also benchmark zero-copy draft shortlists (65536 & 32768) for W4A16
            if mode.startswith("w4a16"):
                x1 = torch.randn((1, H), device=device, dtype=dtype)
                for vlim in (65536, 32768):
                    for _ in range(warmup):
                        _ = head(x1, vocab_limit=vlim)
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = head(x1, vocab_limit=vlim)
                    torch.cuda.synchronize(device)
                    ms = 1000.0 * (time.perf_counter() - t0) / iters
                    timings[f"B1_vocab{vlim}_ms"] = round(ms, 3)

        results[mode] = {
            "size_mb": round(nbytes / (1024**2), 2),
            "effective_bpw": round(head.effective_bpw(), 3),
            "quality": qual,
            "timings": timings,
        }
        if mode != "bf16":
            del head
            torch.cuda.empty_cache()

    return results


def _measure_wikitext_lm_head_ppl_delta(
    model: Any,
    tokenizer: Any,
    fast_lm_head: Any,
    *,
    num_chunks: int = 8,
    seq_len: int = 512,
    device: str = "cuda",
) -> dict[str, Any]:
    """Measure exact WikiText-2 PPL delta of `fast_lm_head` vs BF16 `model.lm_head` on identical hidden states."""
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset

    ds = load_dataset(
        "Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=HF_CACHE_DIR
    )
    full_text = "\n\n".join(line for line in ds["text"] if line and line.strip())
    ids_all = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]

    text_model = getattr(model, "model", model)
    if hasattr(text_model, "language_model"):
        text_model = text_model.language_model

    nll_bf16 = 0.0
    nll_fast = 0.0
    total_tok = 0
    top1_agree = 0

    with torch.inference_mode():
        for i in range(num_chunks):
            chunk = ids_all[i * seq_len : (i + 1) * seq_len].unsqueeze(0).to(device)
            out = text_model(input_ids=chunk, use_cache=False)
            h = out.last_hidden_state[:, :-1, :]  # [1, S-1, H]
            targets = chunk[:, 1:].reshape(-1)

            logits_ref = model.lm_head(h).float().reshape(-1, model.lm_head.out_features)
            logits_fast = fast_lm_head(h).float().reshape(-1, fast_lm_head.out_features)

            nll_bf16 += float(F.cross_entropy(logits_ref, targets, reduction="sum").item())
            nll_fast += float(F.cross_entropy(logits_fast, targets, reduction="sum").item())
            top1_agree += int((logits_ref.argmax(dim=-1) == logits_fast.argmax(dim=-1)).sum().item())
            total_tok += int(targets.numel())
            del out, h, logits_ref, logits_fast

    ppl_bf16 = math.exp(nll_bf16 / max(1, total_tok))
    ppl_fast = math.exp(nll_fast / max(1, total_tok))
    return {
        "num_chunks": num_chunks,
        "seq_len": seq_len,
        "total_tokens": total_tok,
        "bf16_lm_head_ppl": round(ppl_bf16, 5),
        "fast_lm_head_ppl": round(ppl_fast, 5),
        "ppl_delta": round(ppl_fast - ppl_bf16, 5),
        "top1_agreement": round(top1_agree / max(1, total_tok), 5),
    }


def _probe_mtp_alignment(
    runner: Any,
    model_dir: str | Path,
    prompt_ids: Any,
    *,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Quickly verify concat_order & chain_post_norm on real `Qwen/Qwen3.8-27B` `mtp.*` weights."""
    from entrolut.runtime.mtp_spec import NativeMTPDecoder, NativeMTPModule

    probe_results: dict[str, Any] = {}
    for concat_order in ("emb_first", "hidden_first"):
        mtp = NativeMTPModule.from_safetensors(
            model_dir,
            runner.cfg,
            embed_tokens=runner.embed_tokens,
            lm_head=runner.lm_head,
            quant="w4a16",
            max_seq_len=runner.max_seq_len,
            concat_order=concat_order,  # type: ignore[arg-type]
            chain_post_norm=True,
            device=runner.device,
            dtype=runner.dtype,
        )
        dec = NativeMTPDecoder(runner, mtp)
        res = dec.generate(prompt_ids, max_new_tokens=max_new_tokens, num_draft_tokens=1)
        probe_results[concat_order] = {
            "k1_accept_rate": round(res.draft_acceptance_rate, 4),
            "k1_mean_acc": round(res.mean_accepted_per_step, 4),
        }
        del mtp, dec

    best_concat = max(probe_results.keys(), key=lambda c: probe_results[c]["k1_accept_rate"])

    # Also test chain_post_norm True vs False at k=3
    chain_results: dict[str, Any] = {}
    for cpn in (True, False):
        mtp = NativeMTPModule.from_safetensors(
            model_dir,
            runner.cfg,
            embed_tokens=runner.embed_tokens,
            lm_head=runner.lm_head,
            quant="w4a16",
            max_seq_len=runner.max_seq_len,
            concat_order=best_concat,  # type: ignore[arg-type]
            chain_post_norm=cpn,
            device=runner.device,
            dtype=runner.dtype,
        )
        dec = NativeMTPDecoder(runner, mtp)
        res = dec.generate(prompt_ids, max_new_tokens=max_new_tokens, num_draft_tokens=3)
        chain_results[f"post_norm_{cpn}"] = {
            "k3_accept_rate": round(res.draft_acceptance_rate, 4),
            "k3_mean_acc": round(res.mean_accepted_per_step, 4),
            "hist": res.accept_histogram,
        }
        del mtp, dec

    best_cpn = chain_results["post_norm_True"]["k3_mean_acc"] >= chain_results["post_norm_False"]["k3_mean_acc"]
    return {
        "concat_probe": probe_results,
        "best_concat_order": best_concat,
        "chain_probe": chain_results,
        "best_chain_post_norm": best_cpn,
    }


def _maybe_load_distilled_norms(model: Any, elut_dir: str | Path, device: str) -> int:
    """Load optional co-adapted 1D RMSNorm weights saved alongside a distilled `.elut` dir."""
    import torch
    from safetensors.torch import load_file

    d = Path(elut_dir)
    loaded = 0
    for fname in ("norms.safetensors", "norm_weights.safetensors", "extra_params.safetensors", "norms.pt"):
        p = d / fname
        if not p.exists():
            continue
        sd = load_file(str(p), device=device) if p.suffix == ".safetensors" else torch.load(str(p), map_location=device, weights_only=True)
        model_params = dict(model.named_parameters())
        for k, v in sd.items():
            # Handle optional `model.language_model.` -> `model.` prefix normalization
            cand_keys = [k]
            if k.startswith("model.language_model."):
                cand_keys.append("model." + k[len("model.language_model.") :])
            for ck in cand_keys:
                if ck in model_params and model_params[ck].shape == v.shape:
                    with torch.no_grad():
                        model_params[ck].copy_(v.to(dtype=model_params[ck].dtype, device=model_params[ck].device))
                    loaded += 1
                    break
        print(f"[DISTILL NORMS] Loaded {loaded} co-adapted norm tensors from {p.name}", flush=True)
        break
    return loaded


def _run_benchmark_suite(
    *,
    gpu_label: str,
    elut_dir: str = DEFAULT_ELUT_DIR,
    aux_bundle: str = "",
    variant: str = "auto",
    mode: str = "auto",
    lm_head_mode: Literal["w4a16", "fp8", "bf16"] = "w4a16",
    lm_head_group_size: int = 64,
    mtp_quant: Literal["w4a16", "fp8", "bf16"] = "w4a16",
    max_k: int = 3,
    gen_tokens: int = 128,
    max_seq_len: int = 1024,
    check_lm_head_ppl: bool = True,
    probe_mtp: bool = False,
    verify_eager_parity: bool = True,
    skip_breakdown: bool = False,
    use_chat_template: bool = False,
) -> dict[str, Any]:
    """Run the complete EntroLUT runtime benchmark & verification suite on GPU."""
    import os
    import torch
    cap = torch.cuda.get_device_capability()
    os.environ["ENTROLUT_BUILD_DIR"] = f"{VOL_PATH}/cuda_build_cache"
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
    from modal_infra.pipeline import load_elut_text_model
    from entrolut.runtime.fast_lm_head import FastLMHead
    from entrolut.runtime.fast_qwen35 import FastQwen35Runner, _HAS_FLA, _HAS_TRITON, apply_distilled_norms
    from entrolut.runtime.mtp_spec import NativeMTPDecoder, NativeMTPModule

    props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "label": gpu_label,
        "name": props.name,
        "sm": f"{props.major}.{props.minor}",
        "total_vram_gb": round(props.total_memory / (1024**3), 2),
        "has_fla": _HAS_FLA,
        "has_triton": _HAS_TRITON,
    }
    print(f"=== GPU INFO ===\n{json.dumps(gpu_info, indent=2)}", flush=True)

    # 1. Load compressed EntroLUT text-only model
    print(f"=== LOADING ELUT MODEL FROM {elut_dir} (variant={variant}, mode={mode}) ===", flush=True)
    model, tokenizer, load_meta = load_elut_text_model(
        model_dir=MODEL_DIR,
        elut_dir=elut_dir,
        device="cuda:0",
        variant=variant,  # type: ignore[arg-type]
        mode=mode,  # type: ignore[arg-type]
    )
    already_loaded_norms = int(load_meta.get("loaded_norm_overrides", 0) or 0)
    if already_loaded_norms > 0:
        distilled_norms_loaded = already_loaded_norms
    else:
        distilled_norms_loaded = apply_distilled_norms(model, elut_dir, device="cuda:0")
        if distilled_norms_loaded == 0:
            distilled_norms_loaded = _maybe_load_distilled_norms(model, elut_dir, "cuda:0")
    load_meta["distilled_norms_loaded"] = distilled_norms_loaded
    print(f"[LOAD] {json.dumps(load_meta, indent=2)}", flush=True)
    vram_loaded_bf16_head = _vram_stats()

    # Tokenize benchmark prompts (optionally applying Qwen3.8 chat template to instruct prompts)
    prompt_tensors: dict[str, torch.Tensor] = {}
    for pname, ptext in BENCH_PROMPTS.items():
        if use_chat_template and pname != "wikitext_prose" and hasattr(tokenizer, "apply_chat_template"):
            try:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": ptext}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                formatted = tokenizer.apply_chat_template(
                    [{"role": "user", "content": ptext}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            ids = tokenizer(formatted, return_tensors="pt")["input_ids"].to("cuda:0")
        else:
            ids = tokenizer(ptext, return_tensors="pt")["input_ids"].to("cuda:0")
        prompt_tensors[pname] = ids

    main_prompt = prompt_tensors["gsm8k_math"]

    # 2. Optional eager HF parity & baseline speed check (16 tokens)
    eager_baseline: dict[str, Any] = {}
    if verify_eager_parity:
        print("=== STAGE 0: EAGER HF DECODE BASELINE & PARITY CHECK ===", flush=True)
        with torch.inference_mode():
            # Warmup 2 steps
            out = model(input_ids=main_prompt, use_cache=True)
            cache_hf = out.past_key_values
            tok = out.logits[:, -1:, :].argmax(dim=-1)
            eager_tokens = [int(tok.item())]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for step in range(15):
                out = model(input_ids=tok, past_key_values=cache_hf, use_cache=True)
                cache_hf = out.past_key_values
                tok = out.logits[:, -1:, :].argmax(dim=-1)
                eager_tokens.append(int(tok.item()))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            eager_baseline = {
                "decode_tokens": 15,
                "ms_per_step": round(1000.0 * dt / 15, 2),
                "tok_per_s": round(15 / dt, 2),
                "tokens_16": eager_tokens,
            }
            del out, cache_hf
            torch.cuda.empty_cache()
        print(f"[STAGE 0 EAGER] {eager_baseline['tok_per_s']} tok/s ({eager_baseline['ms_per_step']} ms/step)", flush=True)

    # 3. Microbenchmark lm_head (BF16 vs FP8 vs W4A16 + draft shortlists) & WikiText-2 PPL delta
    print("=== BENCHMARKING FAST LM_HEAD (BF16 vs FP8 vs W4A16) ===", flush=True)
    with torch.inference_mode():
        out_h = model.model(input_ids=main_prompt, use_cache=False)
        sample_hidden = out_h.last_hidden_state[:, -8:, :].contiguous()
        del out_h
    micro_modes = ("bf16", "fp8", "w4a16_g64") if skip_breakdown else ("bf16", "fp8", "w4a16_g128", "w4a16_g64")
    lm_head_micro = _bench_lm_head_micro(model.lm_head, sample_hidden, modes=micro_modes)
    print(f"[LM_HEAD MICRO]\n{json.dumps(lm_head_micro, indent=2)}", flush=True)

    fast_lm_head = FastLMHead.from_lm_head(
        model.lm_head, mode=lm_head_mode, group_size=lm_head_group_size
    )
    # Optional fast W4A16 draft head when target uses FP8 (<0.008 PPL impact + 0.15 ms draft)
    draft_lm_head: Any = fast_lm_head
    if lm_head_mode == "fp8":
        draft_lm_head = FastLMHead.from_lm_head(
            model.lm_head, mode="w4a16", group_size=lm_head_group_size
        )
    # 3b. Apples-to-apples parity check BEFORE replacing BF16 lm_head
    parity_check: dict[str, Any] = {}
    if verify_eager_parity and "tokens_16" in eager_baseline:
        runner_bf16_check = FastQwen35Runner(
            model,
            lm_head=model.lm_head,
            max_seq_len=max_seq_len,
            max_verify_tokens=5,
            use_fla=True,
            use_triton_ops=True,
            device="cuda:0",
        )
        fast_bf16_tokens = runner_bf16_check.generate_greedy(main_prompt, max_new_tokens=16)
        hf_toks = eager_baseline["tokens_16"]
        matches = sum(int(a == b) for a, b in zip(fast_bf16_tokens, hf_toks))
        first_diff = next((i for i, (a, b) in enumerate(zip(fast_bf16_tokens, hf_toks)) if a != b), None)
        parity_check = {
            "match_16_vs_hf_eager_bf16_head": f"{matches}/16",
            "first_diff_idx": first_diff,
            "fast_tokens_8": fast_bf16_tokens[:8],
            "hf_tokens_8": hf_toks[:8],
        }
        print(f"[PARITY vs HF EAGER (SAME BF16 HEAD)] {parity_check}", flush=True)
        del runner_bf16_check
        torch.cuda.empty_cache()

    lm_head_ppl: dict[str, Any] = {}
    if check_lm_head_ppl and lm_head_mode != "bf16":
        print(f"=== VERIFYING {lm_head_mode.upper()} & FP8 LM_HEAD WIKITEXT-2 PPL DELTA ===", flush=True)
        lm_head_ppl[lm_head_mode] = _measure_wikitext_lm_head_ppl_delta(
            model, tokenizer, fast_lm_head, num_chunks=8, seq_len=512, device="cuda:0"
        )
        if lm_head_mode != "fp8":
            fp8_tmp = FastLMHead.from_lm_head(model.lm_head, mode="fp8")
            lm_head_ppl["fp8"] = _measure_wikitext_lm_head_ppl_delta(
                model, tokenizer, fp8_tmp, num_chunks=8, seq_len=512, device="cuda:0"
            )
            del fp8_tmp
            torch.cuda.empty_cache()
        print(f"[LM_HEAD PPL] {json.dumps(lm_head_ppl, indent=2)}", flush=True)

    # Free BF16 lm_head VRAM after PPL verification (saves ~2.54 GiB on L40S)
    if lm_head_mode != "bf16":
        model.lm_head = fast_lm_head
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Build FastQwen35Runner (Static Cache + fla DeltaNet + Triton Micro-Ops)
    print("=== STAGE 1: BUILDING FAST QWEN3.5 RUNNER (FLA + TRITON) ===", flush=True)
    runner = FastQwen35Runner(
        model,
        lm_head=fast_lm_head,
        max_seq_len=max_seq_len,
        max_verify_tokens=5,
        use_fla=True,
        use_triton_ops=True,
        device="cuda:0",
    )

    # Time Fast runner without CUDAGraph (decode only)
    stage1_stats: dict[str, Any] = {}
    if not skip_breakdown:
        _ = runner.generate_greedy(main_prompt, max_new_tokens=8)  # warmup
        toks_s1, pre_s1, dec_s1 = runner.generate_greedy_timed(main_prompt, max_new_tokens=64)
        n_s1 = max(1, len(toks_s1) - 1)
        stage1_stats = {
            "prefill_ms": round(1000.0 * pre_s1, 2),
            "tok_per_s": round(n_s1 / dec_s1, 2),
            "ms_per_tok": round(1000.0 * dec_s1 / n_s1, 2),
        }
        print(f"[STAGE 1 FAST EAGER (FLA+TRITON)] {stage1_stats}", flush=True)

    # Per-component breakdown at B=1 and B=4 (optional to keep H100/B200 flex runs <90s)
    breakdown_b1: dict[str, Any] = {}
    breakdown_b4: dict[str, Any] = {}
    if not skip_breakdown:
        print("=== COMPONENT BREAKDOWN (B=1 and B=4) ===", flush=True)
        runner.prefill(main_prompt)
        breakdown_b1 = runner.profile_step_breakdown(T=1, iters=5)
        breakdown_b4 = runner.profile_step_breakdown(T=4, iters=5)
        print(f"[BREAKDOWN B=1] {json.dumps(breakdown_b1, indent=2)}", flush=True)
        print(f"[BREAKDOWN B=4] {json.dumps(breakdown_b4, indent=2)}", flush=True)

    # 5. Probe MTP alignment (concat_order & chain_post_norm) BEFORE capturing graphs
    mtp_alignment: dict[str, Any] = {
        "best_concat_order": "emb_first",
        "best_chain_post_norm": True,
    }
    if probe_mtp:
        print("=== PROBING NATIVE MTP ALIGNMENT ON REAL QWEN3.8-27B WEIGHTS ===", flush=True)
        mtp_alignment = _probe_mtp_alignment(runner, MODEL_DIR, main_prompt, max_new_tokens=32)
        print(f"[MTP ALIGNMENT]\n{json.dumps(mtp_alignment, indent=2)}", flush=True)

    best_concat = mtp_alignment["best_concat_order"]
    best_cpn = mtp_alignment["best_chain_post_norm"]

    # 6. Capture CUDAGraphs for B=1 (decode) and B=2..(max_k+1) (verify + ping-pong + rollback)
    verify_bs = tuple(range(2, int(max_k) + 2))
    print(f"=== STAGE 2: CAPTURING SHARED-POOL CUDA GRAPHS (B=1 & verify={verify_bs}) ===", flush=True)
    t_cap0 = time.perf_counter()
    cap_info = runner.capture_cuda_graphs(
        decode_batch_sizes=(1,),
        verify_batch_sizes=verify_bs,
        warmup_iters=2,
    )
    cap_s = round(time.perf_counter() - t_cap0, 2)
    print(f"[CUDAGRAPH CAPTURE] {cap_info['num_graphs']} graphs in {cap_s}s", flush=True)

    # Benchmark CUDAGraph B=1 decode (excluding prefill)
    greedy_refs: dict[str, list[int]] = {}
    stage2_by_prompt: dict[str, Any] = {}
    decoded_previews: dict[str, str] = {}
    for pname, pids in prompt_tensors.items():
        _ = runner.generate_greedy(pids, max_new_tokens=8)  # warmup
        toks, pre_s, dec_s = runner.generate_greedy_timed(pids, max_new_tokens=gen_tokens)
        greedy_refs[pname] = toks
        preview = tokenizer.decode(toks[:48], skip_special_tokens=False).replace("\n", "\\n")[:200]
        decoded_previews[pname] = preview
        n_dec = max(1, len(toks) - 1)
        stage2_by_prompt[pname] = {
            "tokens_generated": len(toks),
            "prefill_ms": round(1000.0 * pre_s, 2),
            "decode_tok_per_s": round(n_dec / dec_s, 2),
            "ms_per_tok": round(1000.0 * dec_s / n_dec, 2),
            "text_preview": preview,
        }
    print(f"[STAGE 2 CUDAGRAPH B=1 (PURE DECODE)]\n{json.dumps(stage2_by_prompt, indent=2)}", flush=True)

    # 7. Native MTP speculative decoding sweep (k=1..max_k x draft_vocab_limit x ngram)
    print(f"=== STAGE 3: NATIVE MTP SPECULATIVE DECODING (mtp_quant={mtp_quant}, aux_bundle={aux_bundle or 'None'}) ===", flush=True)
    # Group configs by draft_vocab_limit so MTP CUDAGraphs are captured at most once per vlim
    mtp_configs: list[dict[str, Any]] = [
        {"name": "mtp_k1_fullvocab", "k": 1, "vlim": None, "ngram": False},
        {"name": "mtp_k2_fullvocab", "k": 2, "vlim": None, "ngram": False},
        {"name": "mtp_k3_fullvocab", "k": 3, "vlim": None, "ngram": False},
    ]
    if int(max_k) >= 4:
        mtp_configs.append({"name": "mtp_k4_fullvocab", "k": 4, "vlim": None, "ngram": False})
    if not skip_breakdown:
        mtp_configs.append({"name": "mtp_k3_vocab65k", "k": 3, "vlim": 65536, "ngram": False})
    mtp_configs += [
        {"name": "mtp_k3_vocab32k", "k": 3, "vlim": 32768, "ngram": False},
        {"name": "mtp_k3_vocab32k_ngram", "k": 3, "vlim": 32768, "ngram": True},
    ]
    if int(max_k) >= 4:
        mtp_configs += [
            {"name": "mtp_k4_vocab32k", "k": 4, "vlim": 32768, "ngram": False},
            {"name": "mtp_k4_vocab32k_ngram", "k": 4, "vlim": 32768, "ngram": True},
        ]

    # Build MTP module ONCE (from .elut aux bundle if provided, else directly from shard 18)
    if aux_bundle and Path(aux_bundle).exists():
        mtp, _ = NativeMTPModule.from_elut_bundle(
            aux_bundle,
            runner.cfg,
            embed_tokens=runner.embed_tokens,
            lm_head=draft_lm_head,
            elut_variant=variant,
            max_seq_len=max_seq_len,
            concat_order=best_concat,  # type: ignore[arg-type]
            chain_post_norm=best_cpn,
            draft_vocab_limit=None,
            use_triton_ops=True,
            device="cuda:0",
            dtype=runner.dtype,
        )
    else:
        mtp = NativeMTPModule.from_safetensors(
            MODEL_DIR,
            runner.cfg,
            embed_tokens=runner.embed_tokens,
            lm_head=draft_lm_head,
            quant=mtp_quant,
            group_size=lm_head_group_size,
            max_seq_len=max_seq_len,
            concat_order=best_concat,  # type: ignore[arg-type]
            chain_post_norm=best_cpn,
            draft_vocab_limit=None,
            use_triton_ops=True,
            device="cuda:0",
            dtype=runner.dtype,
        )
    mtp_size_mb = round(mtp.memory_bytes() / (1024**2), 2)
    print(f"[MTP LOADED] quant={mtp_quant}, aux_bundle={aux_bundle or 'None'}, size={mtp_size_mb} MB", flush=True)

    mtp_step_sizes = tuple(range(1, int(max_k) + 2))
    stage3_results: dict[str, Any] = {}
    prev_vlim: Any = "UNSET"

    for cfg_item in mtp_configs:
        cname = cfg_item["name"]
        k = cfg_item["k"]
        vlim = cfg_item["vlim"]
        use_ng = cfg_item["ngram"]

        if vlim != prev_vlim:
            mtp.draft_vocab_limit = vlim
            mtp.capture_cuda_graphs(step_sizes=mtp_step_sizes, graph_pool=runner._graph_pool, warmup_iters=2)
            prev_vlim = vlim

        decoder = NativeMTPDecoder(runner, mtp, enable_ngram_fallback=use_ng)
        per_prompt: dict[str, Any] = {}
        all_exact = True
        tok_rates: list[float] = []
        acc_rates: list[float] = []

        for pname, pids in prompt_tensors.items():
            _ = decoder.generate(pids, max_new_tokens=16, num_draft_tokens=k, profile_phases=False)
            # Timed run (no phase sync overhead)
            res = decoder.generate(pids, max_new_tokens=gen_tokens, num_draft_tokens=k, profile_phases=False)
            exact_match = res.tokens == greedy_refs[pname]
            if not exact_match:
                all_exact = False
                fdiff = next((i for i, (a, b) in enumerate(zip(res.tokens, greedy_refs[pname])) if a != b), len(res.tokens))
                print(f"    [DIFF {cname}/{pname}] first_diff={fdiff}/{len(res.tokens)} spec={res.tokens[fdiff:fdiff+4]} ref={greedy_refs[pname][fdiff:fdiff+4]}", flush=True)
            # Quick phase profile on main prompt only
            phase_info: dict[str, float] = {}
            if pname == "gsm8k_math":
                res_p = decoder.generate(pids, max_new_tokens=64, num_draft_tokens=k, profile_phases=True)
                phase_info = {
                    "draft_ms": round(res_p.draft_ms_per_step, 3),
                    "verify_ms": round(res_p.verify_ms_per_step, 3),
                    "commit_ms": round(res_p.commit_ms_per_step, 3),
                }

            entry = res.to_dict()
            entry["exact_token_match_vs_greedy"] = exact_match
            if phase_info:
                entry["phase_profile"] = phase_info
            per_prompt[pname] = entry
            tok_rates.append(res.decode_tok_per_s)
            acc_rates.append(res.mean_accepted_per_step)

        stage3_results[cname] = {
            "k": k,
            "draft_vocab_limit": vlim,
            "ngram_fallback": use_ng,
            "all_exact_match": all_exact,
            "mean_decode_tok_per_s": round(sum(tok_rates) / len(tok_rates), 2),
            "peak_decode_tok_per_s": round(max(tok_rates), 2),
            "mean_accepted_per_step": round(sum(acc_rates) / len(acc_rates), 3),
            "by_prompt": per_prompt,
        }
        print(
            f"[STAGE 3 {cname}] mean={stage3_results[cname]['mean_decode_tok_per_s']} tok/s | "
            f"peak={stage3_results[cname]['peak_decode_tok_per_s']} tok/s | "
            f"mean_acc={stage3_results[cname]['mean_accepted_per_step']} | "
            f"exact_match={all_exact}",
            flush=True,
        )

    vram_peak = _vram_stats()
    return {
        "gpu": gpu_info,
        "elut_dir": elut_dir,
        "variant": variant,
        "mode": mode,
        "lm_head_mode": lm_head_mode,
        "mtp_quant": mtp_quant,
        "mtp_size_mb": mtp_size_mb,
        "static_cache_mb": round(runner.cache.memory_bytes() / (1024**2), 2),
        "vram_after_load_bf16_head": vram_loaded_bf16_head,
        "vram_peak": vram_peak,
        "load_meta": load_meta,
        "stage0_eager_hf": eager_baseline,
        "parity_check": parity_check,
        "lm_head_micro": lm_head_micro,
        "lm_head_wikitext2_ppl": lm_head_ppl,
        "stage1_fast_eager": stage1_stats,
        "component_breakdown_b1": breakdown_b1,
        "component_breakdown_b4": breakdown_b4,
        "mtp_alignment": mtp_alignment,
        "cudagraph_capture_s": cap_s,
        "stage2_cudagraph_b1": stage2_by_prompt,
        "stage3_mtp_spec": stage3_results,
    }


def _save_report(report: dict[str, Any], gpu_tag: str, elut_dir: str) -> str:
    elut_tag = Path(elut_dir).name
    out_path = Path(VOL_PATH) / f"turbo_runtime_{gpu_tag}_{elut_tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()
    return str(out_path)


if app is not None:

    @app.function(
        image=runtime_image,
        gpu="L40S",
        cpu=8.0,
        memory=49152,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def bench_l40s(
        elut_dir: str = DEFAULT_ELUT_DIR,
        aux_bundle: str = "",
        variant: str = "auto",
        mode: str = "auto",
        lm_head_mode: str = "w4a16",
        lm_head_group_size: int = 64,
        mtp_quant: str = "w4a16",
        max_k: int = 3,
        gen_tokens: int = 128,
        check_lm_head_ppl: bool = True,
        probe_mtp: bool = False,
    ) -> dict[str, Any]:
        with SpendTracker(
            task=f"turbo_runtime_bench_l40s_{Path(elut_dir).name}",
            gpu="L40S",
            cpu=8.0,
            memory_gb=48.0,
            commit_volume=VOLUME,
        ) as tracker:
            rep = _run_benchmark_suite(
                gpu_label="L40S",
                elut_dir=elut_dir,
                aux_bundle=aux_bundle,
                variant=variant,
                mode=mode,
                lm_head_mode=lm_head_mode,  # type: ignore[arg-type]
                lm_head_group_size=lm_head_group_size,
                mtp_quant=mtp_quant,  # type: ignore[arg-type]
                max_k=max_k,
                gen_tokens=gen_tokens,
                check_lm_head_ppl=check_lm_head_ppl,
                probe_mtp=probe_mtp,
            )
            rep["report_path"] = _save_report(rep, "l40s", elut_dir)
        rep["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        rep["cumulative_usd"] = total_usd
        _save_report(rep, "l40s", elut_dir)
        return rep

    @app.function(
        image=runtime_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def bench_a100(
        elut_dir: str = DEFAULT_ELUT_DIR,
        aux_bundle: str = "",
        variant: str = "auto",
        mode: str = "auto",
        lm_head_mode: str = "w4a16",
        lm_head_group_size: int = 64,
        mtp_quant: str = "w4a16",
        max_k: int = 3,
        gen_tokens: int = 128,
        check_lm_head_ppl: bool = True,
        probe_mtp: bool = False,
    ) -> dict[str, Any]:
        with SpendTracker(
            task=f"turbo_runtime_bench_a100_{Path(elut_dir).name}",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            rep = _run_benchmark_suite(
                gpu_label="A100-80GB",
                elut_dir=elut_dir,
                aux_bundle=aux_bundle,
                variant=variant,
                mode=mode,
                lm_head_mode=lm_head_mode,  # type: ignore[arg-type]
                lm_head_group_size=lm_head_group_size,
                mtp_quant=mtp_quant,  # type: ignore[arg-type]
                max_k=max_k,
                gen_tokens=gen_tokens,
                check_lm_head_ppl=check_lm_head_ppl,
                probe_mtp=probe_mtp,
            )
            rep["report_path"] = _save_report(rep, "a100", elut_dir)
        rep["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        rep["cumulative_usd"] = total_usd
        _save_report(rep, "a100", elut_dir)
        return rep

    @app.function(
        image=runtime_image,
        gpu="H100",
        cpu=8.0,
        memory=65536,
        timeout=600,
        volumes={VOL_PATH: VOLUME},
    )
    def bench_h100(
        elut_dir: str = DEFAULT_ELUT_DIR,
        aux_bundle: str = "",
        variant: str = "auto",
        mode: str = "auto",
        lm_head_mode: str = "w4a16",
        lm_head_group_size: int = 64,
        mtp_quant: str = "w4a16",
        max_k: int = 3,
        gen_tokens: int = 128,
        check_lm_head_ppl: bool = False,
        probe_mtp: bool = False,
        use_chat_template: bool = True,
    ) -> dict[str, Any]:
        with SpendTracker(
            task=f"turbo_runtime_bench_h100_{Path(elut_dir).name}",
            gpu="H100",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            rep = _run_benchmark_suite(
                gpu_label="H100",
                elut_dir=elut_dir,
                aux_bundle=aux_bundle,
                variant=variant,
                mode=mode,
                lm_head_mode=lm_head_mode,  # type: ignore[arg-type]
                lm_head_group_size=lm_head_group_size,
                mtp_quant=mtp_quant,  # type: ignore[arg-type]
                max_k=max_k,
                gen_tokens=gen_tokens,
                check_lm_head_ppl=check_lm_head_ppl,
                probe_mtp=probe_mtp,
                verify_eager_parity=False,
                skip_breakdown=True,
                use_chat_template=use_chat_template,
            )
            rep["report_path"] = _save_report(rep, "h100", elut_dir)
        rep["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        rep["cumulative_usd"] = total_usd
        _save_report(rep, "h100", elut_dir)
        return rep

    @app.function(
        image=runtime_image,
        gpu="B200",
        cpu=8.0,
        memory=65536,
        timeout=600,
        volumes={VOL_PATH: VOLUME},
    )
    def bench_b200(
        elut_dir: str = DEFAULT_ELUT_DIR,
        aux_bundle: str = "",
        variant: str = "auto",
        mode: str = "auto",
        lm_head_mode: str = "w4a16",
        lm_head_group_size: int = 64,
        mtp_quant: str = "w4a16",
        max_k: int = 3,
        gen_tokens: int = 128,
        check_lm_head_ppl: bool = False,
        probe_mtp: bool = False,
    ) -> dict[str, Any]:
        with SpendTracker(
            task=f"turbo_runtime_bench_b200_{Path(elut_dir).name}",
            gpu="B200",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            rep = _run_benchmark_suite(
                gpu_label="B200",
                elut_dir=elut_dir,
                aux_bundle=aux_bundle,
                variant=variant,
                mode=mode,
                lm_head_mode=lm_head_mode,  # type: ignore[arg-type]
                lm_head_group_size=lm_head_group_size,
                mtp_quant=mtp_quant,  # type: ignore[arg-type]
                max_k=max_k,
                gen_tokens=gen_tokens,
                check_lm_head_ppl=check_lm_head_ppl,
                probe_mtp=probe_mtp,
                verify_eager_parity=False,
                skip_breakdown=True,
            )
            rep["report_path"] = _save_report(rep, "b200", elut_dir)
        rep["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        rep["cumulative_usd"] = total_usd
        _save_report(rep, "b200", elut_dir)
        return rep

    @app.local_entrypoint()
    def main(
        gpu: str = "l40s",
        elut_dir: str = DEFAULT_ELUT_DIR,
        aux_bundle: str = "",
        variant: str = "auto",
        mode: str = "auto",
        lm_head_mode: str = "w4a16",
        lm_head_group_size: int = 64,
        mtp_quant: str = "w4a16",
        max_k: int = 3,
        gen_tokens: int = 128,
        check_lm_head_ppl: bool = True,
        probe_mtp: bool = False,
        use_chat_template: bool = False,
    ) -> None:
        fn_map = {
            "l40s": bench_l40s,
            "a100": bench_a100,
            "h100": bench_h100,
            "b200": bench_b200,
        }
        key = gpu.lower().strip()
        if key not in fn_map:
            raise ValueError(f"Unknown gpu={gpu!r}. Choose from: {list(fn_map.keys())}")
        kwargs: dict[str, Any] = dict(
            elut_dir=elut_dir,
            aux_bundle=aux_bundle,
            variant=variant,
            mode=mode,
            lm_head_mode=lm_head_mode,
            lm_head_group_size=lm_head_group_size,
            mtp_quant=mtp_quant,
            max_k=max_k,
            gen_tokens=gen_tokens,
            check_lm_head_ppl=check_lm_head_ppl,
            probe_mtp=probe_mtp,
        )
        if key == "h100":
            kwargs["use_chat_template"] = use_chat_template
        res = fn_map[key].remote(**kwargs)
        print("\n=== TURBO RUNTIME BENCHMARK SUMMARY ===")
        summary = {
            "gpu": res["gpu"],
            "elut_dir": res["elut_dir"],
            "vram_peak": res["vram_peak"],
            "stage0_eager_hf": {k: v for k, v in res["stage0_eager_hf"].items() if k != "tokens_16"},
            "stage1_fast_eager": res["stage1_fast_eager"],
            "stage2_cudagraph_b1": res["stage2_cudagraph_b1"],
            "lm_head_wikitext2_ppl": res["lm_head_wikitext2_ppl"],
            "component_breakdown_b1": res["component_breakdown_b1"],
            "component_breakdown_b4": res["component_breakdown_b4"],
            "stage3_mtp_spec": {
                k: {kk: vv for kk, vv in v.items() if kk != "by_prompt"}
                for k, v in res["stage3_mtp_spec"].items()
            },
            "spend": res.get("spend"),
            "cumulative_usd": res.get("cumulative_usd"),
            "report_path": res.get("report_path"),
        }
        print(json.dumps(summary, indent=2))
