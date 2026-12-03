"""Quantization hyperparameter sweep and calibration ablations on Qwen3.8-27B."""

from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import modal

from modal_infra.modal_app import (
    HF_CACHE_DIR,
    MODEL_DIR,
    SPEND_LOG_PATH,
    VOL_PATH,
    VOLUME,
    SpendTracker,
    cuda_image,
    read_spend_log,
)

SWEEP_APP_NAME = "entrolut-gate1-sweep"
GATE1_REPORT_PATH = f"{VOL_PATH}/gate1_sweep_report.json"
GATE1_FULLH_REPORT_PATH = f"{VOL_PATH}/gate1_full_hessian_report.json"
GATE1_V2_REPORT_PATH = f"{VOL_PATH}/gate1_v2_report.json"
GATE1_AUX_REPORT_PATH = f"{VOL_PATH}/gate1_v2_aux_report.json"
GATE1_AUX_BUNDLE_PATH = f"{VOL_PATH}/qwen38_elut_v2_aux.elut"
HESSIANS_DIAG_PATH = f"{VOL_PATH}/qwen38_hessians.pt"
TARGET_LAYERS = (0, 3, 31, 63)

app = modal.App(SWEEP_APP_NAME)


@dataclass(frozen=True)
class SweepConfig:
    name: str
    target_p0: float
    group_k_mode: Literal["512", "K"]
    rank: int
    use_hessian: bool = True
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian"
    init_svd: bool = True
    n_iters: int = 3


DEFAULT_SWEEP_CONFIGS: list[SweepConfig] = [
    # Core Pareto curve: Rank=16, group_k=512, Hessian-calibrated, Lagrangian
    SweepConfig("p0=0.72_gk512_R16_H", 0.72, "512", 16, True, "lagrangian", True, 3),
    SweepConfig("p0=0.75_gk512_R16_H", 0.75, "512", 16, True, "lagrangian", True, 3),
    SweepConfig("p0=0.78_gk512_R16_H", 0.78, "512", 16, True, "lagrangian", True, 3),
    SweepConfig("p0=0.80_gk512_R16_H", 0.80, "512", 16, True, "lagrangian", True, 3),
    SweepConfig("p0=0.82_gk512_R16_H", 0.82, "512", 16, True, "lagrangian", True, 3),
    # Core Pareto curve: Rank=32, group_k=512, Hessian-calibrated, Lagrangian
    SweepConfig("p0=0.75_gk512_R32_H", 0.75, "512", 32, True, "lagrangian", True, 3),
    SweepConfig("p0=0.78_gk512_R32_H", 0.78, "512", 32, True, "lagrangian", True, 3),
    SweepConfig("p0=0.80_gk512_R32_H", 0.80, "512", 32, True, "lagrangian", True, 3),
    SweepConfig("p0=0.82_gk512_R32_H", 0.82, "512", 32, True, "lagrangian", True, 3),
    # Targeted ablations anchored at p0=0.78, R=16
    SweepConfig("p0=0.78_gkK_R16_H", 0.78, "K", 16, True, "lagrangian", True, 3),
    SweepConfig("p0=0.78_gk512_R0_H", 0.78, "512", 0, True, "lagrangian", True, 3),
    SweepConfig("p0=0.78_gk512_R16_noH", 0.78, "512", 16, False, "lagrangian", True, 3),
    SweepConfig("p0=0.78_gk512_R16_H_pergrp", 0.78, "512", 16, True, "per_group", True, 3),
    SweepConfig("p0=0.78_gk512_R16_H_tfirst", 0.78, "512", 16, True, "lagrangian", False, 3),
]


def _collect_calibration_data(
    target_layers: tuple[int, ...],
    cal_chunks: int = 16,
    cal_seq_len: int = 512,
    sample_tokens: int = 256,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run a brief forward pass on WikiText2 to collect real weights, h_diag=E[x_rot^2], and X_cal."""
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import SLAB_K, WARP_M
    from modal_infra.model_loader import load_hf_model_and_tokenizer

    t0 = time.perf_counter()
    model, tokenizer, load_meta = load_hf_model_and_tokenizer(
        MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0"
    )

    # Load WikiText2 train split for calibration (strictly separate from test split used for PPL)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=HF_CACHE_DIR)
    text = "\n\n".join(x for x in ds["text"] if x and x.strip())
    enc = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    total_needed = cal_chunks * cal_seq_len
    if enc.numel() < total_needed:
        cal_chunks = max(1, enc.numel() // cal_seq_len)
    chunks = enc[: cal_chunks * cal_seq_len].reshape(cal_chunks, cal_seq_len)

    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
    target_set = set(target_layers)

    proj_info: dict[str, dict[str, Any]] = {}
    skipped_projs: list[dict[str, Any]] = []
    h_sum: dict[str, torch.Tensor] = {}
    h_count: dict[str, int] = {}
    x_samples: dict[str, list[torch.Tensor]] = {}
    hooks = []

    def _make_hook(proj_name: str):
        def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                return
            x = inputs[0].detach()
            x_2d = x.reshape(-1, x.shape[-1])
            x_rot = block_hadamard_transform(x_2d.to(torch.float32), block_size=H_BLOCK)
            sq_sum = (x_rot * x_rot).sum(dim=0).to(torch.float64)
            if proj_name not in h_sum:
                h_sum[proj_name] = sq_sum
                h_count[proj_name] = int(x_rot.shape[0])
            else:
                h_sum[proj_name] += sq_sum
                h_count[proj_name] += int(x_rot.shape[0])

            # Keep up to `sample_tokens` real rotated inputs on CPU for activation-space SQNR
            kept = sum(t.shape[0] for t in x_samples[proj_name])
            if kept < sample_tokens:
                take = min(sample_tokens - kept, x_rot.shape[0])
                x_samples[proj_name].append(x_rot[:take].to(torch.float16).cpu())

        return _hook

    for mod_name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        m = layer_re.search(mod_name)
        if not m:
            continue
        l_idx = int(m.group(1))
        if l_idx not in target_set:
            continue
        short_name = f"L{l_idx}.{m.group(2)}"
        M, K = int(mod.weight.shape[0]), int(mod.weight.shape[1])
        if M % WARP_M != 0 or K % SLAB_K != 0:
            skipped_projs.append({"name": short_name, "shape": [M, K], "params": M * K})
            continue
        proj_info[short_name] = {
            "layer_idx": l_idx,
            "role": m.group(2),
            "shape": [M, K],
            "weight_cpu": mod.weight.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        x_samples[short_name] = []
        hooks.append(mod.register_forward_pre_hook(_make_hook(short_name)))

    t_cal = time.perf_counter()
    with torch.inference_mode():
        for ci in range(cal_chunks):
            input_ids = chunks[ci : ci + 1].to("cuda:0", non_blocking=True)
            model(input_ids=input_ids, use_cache=False)
    torch.cuda.synchronize()
    cal_s = time.perf_counter() - t_cal

    for hk in hooks:
        hk.remove()

    # Finalize h_diag and X_cal, then drop full 27B model from VRAM immediately
    for name, info in proj_info.items():
        cnt = max(1, h_count.get(name, 1))
        info["h_diag"] = (h_sum[name] / float(cnt)).to(torch.float32).cpu() if name in h_sum else None
        info["x_rot_cal"] = torch.cat(x_samples[name], dim=0).contiguous() if x_samples[name] else None

    del model, tokenizer, h_sum, x_samples
    gc.collect()
    torch.cuda.empty_cache()

    meta = {
        "load_meta": load_meta,
        "cal_chunks": cal_chunks,
        "cal_seq_len": cal_seq_len,
        "cal_tokens": cal_chunks * cal_seq_len,
        "cal_forward_s": round(cal_s, 2),
        "total_prep_s": round(time.perf_counter() - t0, 2),
        "num_eligible_projs": len(proj_info),
        "eligible_params": sum(p["shape"][0] * p["shape"][1] for p in proj_info.values()),
        "skipped_projs": skipped_projs,
    }
    return proj_info, meta


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_gate1_sweep(
    cal_chunks: int = 16,
    cal_seq_len: int = 512,
    sample_tokens: int = 256,
) -> dict[str, Any]:
    """Execute the full Real-weight sweep across Layers 0, 3, 31, 63 of Qwen3.8-27B."""
    import torch
    from entrolut.quant.format import EntroLUTLayer
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import L_MAX, SLAB_ALIGN_BYTES, SLAB_GUARD_BYTES, SLAB_K, WARP_M, pack_slabs
    from entrolut.quant.reference import decode_trits_from_elut, entrolut_matvec_ref
    from entrolut.quant.ternarize import alternating_sparse_ternarize, reconstruct_rotated_weight

    with SpendTracker(
        task="gate1_real_weight_sweep_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        print(f"=== GATE 1: Collecting real weights + WikiText2 calibration for layers {TARGET_LAYERS} ===", flush=True)
        proj_info, cal_meta = _collect_calibration_data(
            TARGET_LAYERS,
            cal_chunks=cal_chunks,
            cal_seq_len=cal_seq_len,
            sample_tokens=sample_tokens,
        )
        print(json.dumps(cal_meta, indent=2), flush=True)

        # Pre-rotate all 4 layers' weights once in float32 on CPU (fast reuse across all 14 configs)
        proj_names = sorted(proj_info.keys())
        rotated_weights: dict[str, torch.Tensor] = {}
        for name in proj_names:
            w_gpu = proj_info[name]["weight_cpu"].to(device="cuda:0", dtype=torch.float32)
            rotated_weights[name] = block_hadamard_transform(w_gpu, block_size=H_BLOCK).cpu()
            del w_gpu
        torch.cuda.empty_cache()

        sweep_results: list[dict[str, Any]] = []
        bit_exact_checked = False
        executor = ThreadPoolExecutor(max_workers=4)

        try:
            for cfg in DEFAULT_SWEEP_CONFIGS:
                t_cfg = time.perf_counter()

                # Pipeline GPU ternarization+SVD with multi-threaded CPU slab packing
                pending_packs = []
                proj_metrics: dict[str, dict[str, Any]] = {}

                for name in proj_names:
                    info = proj_info[name]
                    M, K = info["shape"]
                    group_k = SLAB_K if cfg.group_k_mode == "512" else K
                    w_rot_gpu = rotated_weights[name].to("cuda:0", non_blocking=True)
                    h_gpu = (
                        info["h_diag"].to("cuda:0", non_blocking=True)
                        if (cfg.use_hessian and info["h_diag"] is not None)
                        else None
                    )

                    tres = alternating_sparse_ternarize(
                        w_rot_gpu,
                        target_p0=cfg.target_p0,
                        group_k=group_k,
                        rank=cfg.rank,
                        h_diag=h_gpu,
                        n_iters=cfg.n_iters,
                        sparsity_mode=cfg.sparsity_mode,
                        init_svd=cfg.init_svd,
                    )

                    # Activation-space output SQNR on real WikiText2 rotated inputs
                    act_sqnr_db = float("nan")
                    act_rel_err = float("nan")
                    x_cal = info["x_rot_cal"]
                    if x_cal is not None:
                        x_gpu = x_cal.to(device="cuda:0", dtype=torch.float32)
                        w_hat_gpu = reconstruct_rotated_weight(
                            tres.T, tres.scales, tres.U, tres.V, group_k=group_k
                        )
                        y_true = x_gpu @ w_rot_gpu.t()
                        y_hat = x_gpu @ w_hat_gpu.t()
                        diff = y_true - y_hat
                        sig_y = float((y_true * y_true).mean().item())
                        err_y = float((diff * diff).mean().item())
                        act_sqnr_db = 10.0 * math.log10(max(sig_y, 1e-30) / max(err_y, 1e-30))
                        act_rel_err = math.sqrt(max(err_y, 0.0) / max(sig_y, 1e-30))
                        del x_gpu, w_hat_gpu, y_true, y_hat, diff

                    T_cpu = tres.T.cpu()
                    scales_cpu = tres.scales.cpu()
                    U_cpu = tres.U.cpu()
                    V_cpu = tres.V.cpu()
                    del w_rot_gpu, h_gpu, tres.T

                    fut = executor.submit(
                        pack_slabs,
                        T_cpu,
                        l_max=L_MAX,
                        thread_align_bytes=1,
                        slab_align_bytes=SLAB_ALIGN_BYTES,
                        slab_guard_bytes=SLAB_GUARD_BYTES,
                    )
                    pending_packs.append((name, M, K, group_k, T_cpu, scales_cpu, U_cpu, V_cpu, tres, act_sqnr_db, act_rel_err, fut))

                # Collect packed slabs and audit effective BPW
                tot_weights = 0
                tot_bytes = 0
                tot_stream = 0
                tot_scales = 0
                tot_toff = 0
                tot_soff = 0
                tot_lut = 0
                tot_svd = 0
                sum_w_sq = 0.0
                sum_err_sq = 0.0
                act_sqnr_list: list[float] = []
                w_sqnr_list: list[float] = []
                p0_weighted = 0.0
                ent_weighted = 0.0
                huff_weighted = 0.0
                max_slab_seen = 0

                for (name, M, K, group_k, T_cpu, scales_cpu, U_cpu, V_cpu, tres, act_sqnr_db, act_rel_err, fut) in pending_packs:
                    packed = fut.result()
                    layer = EntroLUTLayer(
                        bitstream_data=packed.bitstream_data,
                        slab_offsets=packed.slab_offsets,
                        thread_byte_offsets=packed.thread_byte_offsets,
                        dec_lut=packed.dec_lut,
                        scales=scales_cpu,
                        U=U_cpu,
                        V=V_cpu,
                        M=M,
                        K=K,
                        group_k=group_k,
                        rank=cfg.rank,
                        max_slab_bytes=packed.max_slab_bytes,
                    )
                    layer.validate()

                    # Spot-check 0-bit-error real-weight roundtrip & ActLUT matvec once
                    if not bit_exact_checked and M * K <= 40_000_000:
                        T_dec = decode_trits_from_elut(layer, use_pair_lut=False)
                        T_dec_pair = decode_trits_from_elut(layer, use_pair_lut=True)
                        assert torch.equal(T_dec, T_cpu), f"Bit mismatch on real layer {name}!"
                        assert torch.equal(T_dec_pair, T_cpu), f"Pair LUT bit mismatch on real layer {name}!"
                        # Also verify ActLUT matvec on 1 real token matches dense W_hat @ x
                        x_one = torch.randn((1, K), dtype=torch.float32)
                        y_lut = entrolut_matvec_ref(layer, x_one)
                        w_hat_rot = reconstruct_rotated_weight(T_cpu, scales_cpu, U_cpu, V_cpu, group_k=group_k)
                        x_one_rot = block_hadamard_transform(x_one, block_size=H_BLOCK)
                        y_ref = x_one_rot @ w_hat_rot.t()
                        max_err = float((y_lut - y_ref).abs().max().item())
                        assert max_err < 5e-4, f"Real-weight matvec mismatch {max_err}"
                        print(f"[SPOT CHECK OK] {name} ({M}x{K}): 0-bit-error decode (81 & 9+9) + matvec err={max_err:.2e}", flush=True)
                        bit_exact_checked = True

                    bpw = layer.audit_bpw()
                    n_w = M * K
                    tot_weights += n_w
                    tot_bytes += bpw.total_bytes
                    tot_stream += bpw.bitstream_bytes
                    tot_scales += bpw.scales_bytes
                    tot_toff += bpw.thread_byte_offsets_bytes
                    tot_soff += bpw.slab_offsets_bytes
                    tot_lut += bpw.dec_lut_bytes
                    tot_svd += bpw.u_bytes + bpw.v_bytes
                    max_slab_seen = max(max_slab_seen, packed.max_slab_bytes)

                    p0_weighted += tres.actual_p0 * n_w
                    ent_weighted += (packed.codebook.entropy_bits_per_sym / 4.0) * n_w
                    huff_weighted += (packed.codebook.avg_bits_per_sym / 4.0) * n_w

                    w_pow = float((rotated_weights[name] ** 2).mean().item())
                    sum_w_sq += w_pow * n_w
                    sum_err_sq += tres.mse * n_w
                    w_sqnr_list.append(tres.sqnr_db)
                    if not math.isnan(act_sqnr_db):
                        act_sqnr_list.append(act_sqnr_db)

                    proj_metrics[name] = {
                        "shape": [M, K],
                        "actual_p0": round(tres.actual_p0, 4),
                        "effective_bpw": round(bpw.effective_bpw, 4),
                        "bitstream_bpw": round(bpw.bitstream_bpw, 4),
                        "svd_bpw": round(bpw.svd_bpw, 4),
                        "w_sqnr_db": round(tres.sqnr_db, 3),
                        "act_sqnr_db": round(act_sqnr_db, 3) if not math.isnan(act_sqnr_db) else None,
                        "act_rel_err": round(act_rel_err, 4) if not math.isnan(act_rel_err) else None,
                        "mse": tres.mse,
                    }

                inv_w = 8.0 / float(tot_weights)
                eff_bpw = tot_bytes * inv_w

                # Exact 64-layer-projected Effective BPW (48 linear_attn layers vs 16 full_attn layers):
                # Layer 0 represents 48 linear_attn layers; Layers 3, 31, 63 represent 16 full_attn layers.
                lin_bytes = sum(
                    proj_metrics[n]["effective_bpw"] * (proj_metrics[n]["shape"][0] * proj_metrics[n]["shape"][1]) / 8.0
                    for n in proj_names if proj_info[n]["layer_idx"] == 0
                )
                lin_weights = sum(
                    proj_metrics[n]["shape"][0] * proj_metrics[n]["shape"][1]
                    for n in proj_names if proj_info[n]["layer_idx"] == 0
                )
                full_bytes = sum(
                    proj_metrics[n]["effective_bpw"] * (proj_metrics[n]["shape"][0] * proj_metrics[n]["shape"][1]) / 8.0
                    for n in proj_names if proj_info[n]["layer_idx"] != 0
                )
                full_weights = sum(
                    proj_metrics[n]["shape"][0] * proj_metrics[n]["shape"][1]
                    for n in proj_names if proj_info[n]["layer_idx"] != 0
                )
                proj_64_bytes = 48.0 * lin_bytes + (16.0 / 3.0) * full_bytes
                proj_64_weights = 48.0 * lin_weights + (16.0 / 3.0) * full_weights
                proj_64_bpw = (proj_64_bytes * 8.0) / max(proj_64_weights, 1.0)

                agg_w_sqnr = 10.0 * math.log10(max(sum_w_sq, 1e-30) / max(sum_err_sq, 1e-30))
                mean_w_sqnr = sum(w_sqnr_list) / max(1, len(w_sqnr_list))
                mean_act_sqnr = sum(act_sqnr_list) / max(1, len(act_sqnr_list))
                min_act_sqnr = min(act_sqnr_list) if act_sqnr_list else float("nan")
                dt_cfg = time.perf_counter() - t_cfg

                row = {
                    "config": cfg.name,
                    "target_p0": cfg.target_p0,
                    "actual_p0": round(p0_weighted / tot_weights, 4),
                    "group_k": cfg.group_k_mode,
                    "rank": cfg.rank,
                    "use_hessian": cfg.use_hessian,
                    "sparsity_mode": cfg.sparsity_mode,
                    "init_svd": cfg.init_svd,
                    "effective_bpw": round(eff_bpw, 4),
                    "proj_64layer_bpw": round(proj_64_bpw, 4),
                    "compression_vs_fp16": round(16.0 / proj_64_bpw, 2),
                    "bpw_breakdown": {
                        "bitstream": round(tot_stream * inv_w, 4),
                        "scales": round(tot_scales * inv_w, 4),
                        "thread_off": round(tot_toff * inv_w, 4),
                        "slab_off": round(tot_soff * inv_w, 5),
                        "dec_lut": round(tot_lut * inv_w, 5),
                        "svd": round(tot_svd * inv_w, 4),
                    },
                    "entropy_bpw": round(ent_weighted / tot_weights, 4),
                    "huffman_bpw": round(huff_weighted / tot_weights, 4),
                    "agg_w_sqnr_db": round(agg_w_sqnr, 3),
                    "mean_w_sqnr_db": round(mean_w_sqnr, 3),
                    "mean_act_sqnr_db": round(mean_act_sqnr, 3),
                    "min_act_sqnr_db": round(min_act_sqnr, 3),
                    "max_slab_bytes": max_slab_seen,
                    "elapsed_s": round(dt_cfg, 2),
                    "per_proj": proj_metrics,
                }
                sweep_results.append(row)
                print(
                    f"[SWEEP] {cfg.name:<28s} | BPW={eff_bpw:.4f} (64L={proj_64_bpw:.4f}, stream={tot_stream*inv_w:.3f}, svd={tot_svd*inv_w:.3f}) "
                    f"| W-SQNR={mean_w_sqnr:5.2f} dB | Act-SQNR={mean_act_sqnr:5.2f} dB (min={min_act_sqnr:5.2f}) "
                    f"| p0={row['actual_p0']:.3f} | {dt_cfg:.1f}s",
                    flush=True,
                )
        finally:
            executor.shutdown(wait=True)

        report = {
            "target_layers": list(TARGET_LAYERS),
            "calibration": cal_meta,
            "results": sweep_results,
        }
        Path(GATE1_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()

    report["spend"] = tracker.record
    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    report["cumulative_usd"] = total_usd
    Path(GATE1_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()
    return report


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_full_hessian_ablation(
    cal_chunks: int = 32,
    val_chunks: int = 8,
    seq_len: int = 512,
    damp_frac: float = 0.05,
) -> dict[str, Any]:
    """Compare CoT+WT2 diagH vs Full-H Cholesky SVD vs Full-H SVD+GPTQ on HELD-OUT WikiText2 val."""
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from entrolut.quant.format import EntroLUTLayer
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import L_MAX, SLAB_ALIGN_BYTES, SLAB_GUARD_BYTES, SLAB_K, WARP_M, pack_slabs
    from entrolut.quant.ternarize import (
        HessianFactors,
        alternating_sparse_ternarize,
        prepare_full_hessian_factors,
        reconstruct_rotated_weight,
    )
    from modal_infra.model_loader import load_hf_model_and_tokenizer

    def _bus_for_role(l_idx: int, role: str) -> str:
        if role in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
        ):
            return f"L{l_idx}.attn_in"
        if role in ("self_attn.o_proj", "linear_attn.out_proj"):
            return f"L{l_idx}.attn_out"
        if role in ("mlp.gate_proj", "mlp.up_proj"):
            return f"L{l_idx}.mlp_in"
        if role == "mlp.down_proj":
            return f"L{l_idx}.mlp_down"
        return f"L{l_idx}.{role}"

    with SpendTracker(
        task="gate1_full_hessian_ablation_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        t0 = time.perf_counter()
        print("=== FULL-HESSIAN ABLATION: Loading Qwen3.8-27B & collecting 32 cal + 8 held-out val chunks ===", flush=True)
        model, tokenizer, load_meta = load_hf_model_and_tokenizer(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0"
        )

        # Load precomputed 64-seq CoT+WT2 diagonal Hessians from Modal volume if present
        diag_h_cot: dict[str, torch.Tensor] = {}
        if Path(HESSIANS_DIAG_PATH).exists():
            diag_h_cot = torch.load(HESSIANS_DIAG_PATH, map_location="cpu", weights_only=True)
            print(f"[LOADED] {HESSIANS_DIAG_PATH} ({len(diag_h_cot)} modules)", flush=True)

        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=HF_CACHE_DIR)
        tr_text = "\n\n".join(x for x in ds_tr["text"] if x and x.strip())
        tr_ids = tokenizer(tr_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        cal_tokens = tr_ids[: cal_chunks * seq_len].reshape(cal_chunks, seq_len)

        ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", cache_dir=HF_CACHE_DIR)
        va_text = "\n\n".join(x for x in ds_va["text"] if x and x.strip())
        va_ids = tokenizer(va_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        val_tokens = va_ids[: val_chunks * seq_len].reshape(val_chunks, seq_len)

        layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
        target_set = set(TARGET_LAYERS)

        proj_info: dict[str, dict[str, Any]] = {}
        bus_to_projs: dict[str, list[str]] = {}
        bus_dim: dict[str, int] = {}
        bus_hook_attached: set[str] = set()
        H_accum: dict[str, torch.Tensor] = {}
        H_count: dict[str, int] = {}
        X_val_bus: dict[str, list[torch.Tensor]] = {}
        mode_flag = {"phase": "cal"}
        hooks = []

        def _make_bus_hook(bus: str, K: int):
            keep_on_gpu = K <= 6144

            def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                x = inputs[0].detach()
                x_2d = x.reshape(-1, x.shape[-1])
                x_rot = block_hadamard_transform(x_2d.to(torch.float32), block_size=H_BLOCK)
                if mode_flag["phase"] == "cal":
                    gram = x_rot.t() @ x_rot  # [K, K] float32 on GPU
                    if bus not in H_accum:
                        H_accum[bus] = gram if keep_on_gpu else gram.cpu()
                        H_count[bus] = int(x_rot.shape[0])
                    else:
                        if keep_on_gpu:
                            H_accum[bus].add_(gram)
                        else:
                            H_accum[bus].add_(gram.cpu())
                        H_count[bus] += int(x_rot.shape[0])
                    del gram
                else:
                    # Save 64 evenly-spaced tokens per val chunk -> 512 held-out tokens across 8 passages
                    step = max(1, x_rot.shape[0] // 64)
                    X_val_bus[bus].append(x_rot[::step][:64].to(torch.float16).cpu())

            return _hook

        for mod_name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            m = layer_re.search(mod_name)
            if not m:
                continue
            l_idx = int(m.group(1))
            if l_idx not in target_set:
                continue
            role = m.group(2)
            M, K = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if M % WARP_M != 0 or K % SLAB_K != 0:
                continue
            short_name = f"L{l_idx}.{role}"
            bus = _bus_for_role(l_idx, role)
            proj_info[short_name] = {
                "layer_idx": l_idx,
                "role": role,
                "full_mod_name": mod_name,
                "bus": bus,
                "shape": [M, K],
                "weight_cpu": mod.weight.detach().to(torch.bfloat16).cpu().contiguous(),
                "h_diag_cot": diag_h_cot.get(mod_name),
            }
            bus_to_projs.setdefault(bus, []).append(short_name)
            bus_dim[bus] = K
            if bus not in bus_hook_attached:
                X_val_bus[bus] = []
                hooks.append(mod.register_forward_pre_hook(_make_bus_hook(bus, K)))
                bus_hook_attached.add(bus)

        t_fwd = time.perf_counter()
        with torch.inference_mode():
            mode_flag["phase"] = "cal"
            for ci in range(cal_chunks):
                model(input_ids=cal_tokens[ci : ci + 1].to("cuda:0", non_blocking=True), use_cache=False)
            mode_flag["phase"] = "val"
            for vi in range(val_chunks):
                model(input_ids=val_tokens[vi : vi + 1].to("cuda:0", non_blocking=True), use_cache=False)
        torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t_fwd

        for hk in hooks:
            hk.remove()

        H_cpu: dict[str, torch.Tensor] = {}
        X_val_cat: dict[str, torch.Tensor] = {}
        for bus in sorted(bus_to_projs.keys()):
            H_cpu[bus] = (H_accum[bus].cpu() / float(max(1, H_count[bus]))).contiguous()
            X_val_cat[bus] = torch.cat(X_val_bus[bus], dim=0).contiguous()
        del model, tokenizer, H_accum, X_val_bus
        gc.collect()
        torch.cuda.empty_cache()

        # Precompute rotated weights and Cholesky factors (once per bus)
        t_chol = time.perf_counter()
        rotated_weights: dict[str, torch.Tensor] = {}
        for name in sorted(proj_info.keys()):
            w_gpu = proj_info[name]["weight_cpu"].to(device="cuda:0", dtype=torch.float32)
            rotated_weights[name] = block_hadamard_transform(w_gpu, block_size=H_BLOCK).cpu()
            del w_gpu

        bus_factors_cpu: dict[str, HessianFactors] = {}
        for bus in sorted(bus_to_projs.keys()):
            h_g = H_cpu[bus].to("cuda:0")
            fac = prepare_full_hessian_factors(h_g, damp_frac=damp_frac, need_gptq=True)
            bus_factors_cpu[bus] = HessianFactors(
                L_chol=fac.L_chol.cpu(),
                U_gptq=fac.U_gptq.cpu(),
                h_diag=fac.h_diag.cpu(),
                damp_frac=fac.damp_frac,
            )
            del h_g, fac
        del H_cpu
        torch.cuda.empty_cache()
        chol_s = time.perf_counter() - t_chol
        print(
            f"[PREP OK] fwd({cal_chunks}cal+{val_chunks}val)={fwd_s:.1f}s | "
            f"cholesky({len(bus_factors_cpu)} buses)={chol_s:.1f}s | total_prep={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

        # Configs: (name, mode, p0, rank, n_iters)
        # mode in {"diagH_cot", "FullH_SVD", "FullH_GPTQ"}
        ablation_configs = [
            ("diagH_cot_p0.75_R16", "diagH_cot", 0.75, 16, 3),
            ("diagH_cot_p0.78_R16", "diagH_cot", 0.78, 16, 3),
            ("diagH_cot_p0.78_R32", "diagH_cot", 0.78, 32, 3),
            ("FullH_SVD_p0.75_R16", "FullH_SVD", 0.75, 16, 2),
            ("FullH_SVD_p0.78_R16", "FullH_SVD", 0.78, 16, 2),
            ("FullH_SVD_p0.78_R32", "FullH_SVD", 0.78, 32, 2),
            ("FullH_SVD_p0.80_R32", "FullH_SVD", 0.80, 32, 2),
            ("FullH_GPTQ_p0.75_R16", "FullH_GPTQ", 0.75, 16, 2),
            ("FullH_GPTQ_p0.78_R16", "FullH_GPTQ", 0.78, 16, 2),
            ("FullH_GPTQ_p0.78_R32", "FullH_GPTQ", 0.78, 32, 2),
            ("FullH_GPTQ_p0.80_R32", "FullH_GPTQ", 0.80, 32, 2),
        ]

        results: list[dict[str, Any]] = []
        executor = ThreadPoolExecutor(max_workers=4)
        try:
            for cname, mode, p0, rank, n_iters in ablation_configs:
                t_c = time.perf_counter()
                pending = []
                for bus in sorted(bus_to_projs.keys()):
                    fac_c = bus_factors_cpu[bus]
                    x_val_gpu = X_val_cat[bus].to(device="cuda:0", dtype=torch.float32)

                    fac_gpu: HessianFactors | None = None
                    if mode in ("FullH_SVD", "FullH_GPTQ"):
                        fac_gpu = HessianFactors(
                            L_chol=fac_c.L_chol.to("cuda:0"),
                            U_gptq=fac_c.U_gptq.to("cuda:0") if mode == "FullH_GPTQ" else torch.empty((0, 0), device="cuda:0"),
                            h_diag=fac_c.h_diag.to("cuda:0"),
                            damp_frac=fac_c.damp_frac,
                        )

                    for name in sorted(bus_to_projs[bus]):
                        info = proj_info[name]
                        M, K = info["shape"]
                        w_rot_gpu = rotated_weights[name].to("cuda:0")
                        if mode == "diagH_cot":
                            hd = info["h_diag_cot"] if info["h_diag_cot"] is not None else fac_c.h_diag
                            tres = alternating_sparse_ternarize(
                                w_rot_gpu,
                                target_p0=p0,
                                group_k=SLAB_K,
                                rank=rank,
                                h_diag=hd.to("cuda:0"),
                                n_iters=n_iters,
                                init_svd=True,
                            )
                        else:
                            tres = alternating_sparse_ternarize(
                                w_rot_gpu,
                                target_p0=p0,
                                group_k=SLAB_K,
                                rank=rank,
                                hessian_factors=fac_gpu,
                                use_gptq=(mode == "FullH_GPTQ"),
                                n_iters=n_iters,
                                init_svd=True,
                            )

                        # Strictly HELD-OUT WikiText2 validation activation-space SQNR
                        w_hat_gpu = reconstruct_rotated_weight(tres.T, tres.scales, tres.U, tres.V, group_k=SLAB_K)
                        y_true = x_val_gpu @ w_rot_gpu.t()
                        y_hat = x_val_gpu @ w_hat_gpu.t()
                        diff = y_true - y_hat
                        sig_y = float((y_true * y_true).mean().item())
                        err_y = float((diff * diff).mean().item())
                        val_sqnr = 10.0 * math.log10(max(sig_y, 1e-30) / max(err_y, 1e-30))
                        val_rel = math.sqrt(max(err_y, 0.0) / max(sig_y, 1e-30))
                        del w_hat_gpu, y_true, y_hat, diff, w_rot_gpu

                        T_cpu = tres.T.cpu()
                        scales_cpu = tres.scales.cpu()
                        U_cpu = tres.U.cpu()
                        V_cpu = tres.V.cpu()
                        del tres.T
                        fut = executor.submit(
                            pack_slabs,
                            T_cpu,
                            l_max=L_MAX,
                            thread_align_bytes=1,
                            slab_align_bytes=SLAB_ALIGN_BYTES,
                            slab_guard_bytes=SLAB_GUARD_BYTES,
                        )
                        pending.append((name, M, K, scales_cpu, U_cpu, V_cpu, tres, val_sqnr, val_rel, fut))

                    del x_val_gpu, fac_gpu

                tot_w = 0
                tot_b = 0
                tot_st = 0
                tot_sv = 0
                p0_w = 0.0
                val_sqnrs = []
                w_sqnrs = []
                per_proj = {}
                for (name, M, K, scales_cpu, U_cpu, V_cpu, tres, val_sqnr, val_rel, fut) in pending:
                    packed = fut.result()
                    layer = EntroLUTLayer(
                        bitstream_data=packed.bitstream_data,
                        slab_offsets=packed.slab_offsets,
                        thread_byte_offsets=packed.thread_byte_offsets,
                        dec_lut=packed.dec_lut,
                        scales=scales_cpu,
                        U=U_cpu,
                        V=V_cpu,
                        M=M,
                        K=K,
                        group_k=SLAB_K,
                        rank=rank,
                        max_slab_bytes=packed.max_slab_bytes,
                    )
                    bpw = layer.audit_bpw()
                    nw = M * K
                    tot_w += nw
                    tot_b += bpw.total_bytes
                    tot_st += bpw.bitstream_bytes
                    tot_sv += bpw.u_bytes + bpw.v_bytes
                    p0_w += tres.actual_p0 * nw
                    val_sqnrs.append(val_sqnr)
                    w_sqnrs.append(tres.sqnr_db)
                    per_proj[name] = {
                        "shape": [M, K],
                        "actual_p0": round(tres.actual_p0, 4),
                        "effective_bpw": round(bpw.effective_bpw, 4),
                        "w_sqnr_db": round(tres.sqnr_db, 3),
                        "val_act_sqnr_db": round(val_sqnr, 3),
                        "val_act_rel_err": round(val_rel, 4),
                    }

                inv_w = 8.0 / float(tot_w)
                eff_bpw = tot_b * inv_w
                # 64-layer-ratio projection (48 linear_attn + 16 full_attn)
                lin_b = sum(per_proj[n]["effective_bpw"] * (per_proj[n]["shape"][0] * per_proj[n]["shape"][1]) / 8.0 for n in per_proj if proj_info[n]["layer_idx"] == 0)
                lin_w = sum(per_proj[n]["shape"][0] * per_proj[n]["shape"][1] for n in per_proj if proj_info[n]["layer_idx"] == 0)
                ful_b = sum(per_proj[n]["effective_bpw"] * (per_proj[n]["shape"][0] * per_proj[n]["shape"][1]) / 8.0 for n in per_proj if proj_info[n]["layer_idx"] != 0)
                ful_w = sum(per_proj[n]["shape"][0] * per_proj[n]["shape"][1] for n in per_proj if proj_info[n]["layer_idx"] != 0)
                bpw_64 = ((48.0 * lin_b + (16.0 / 3.0) * ful_b) * 8.0) / (48.0 * lin_w + (16.0 / 3.0) * ful_w)

                mean_val = sum(val_sqnrs) / len(val_sqnrs)
                min_val = min(val_sqnrs)
                min_name = min(per_proj.items(), key=lambda kv: kv[1]["val_act_sqnr_db"])[0]
                v3_sqnr = per_proj.get("L3.self_attn.v_proj", {}).get("val_act_sqnr_db", float("nan"))
                dt_c = time.perf_counter() - t_c
                row = {
                    "config": cname,
                    "mode": mode,
                    "target_p0": p0,
                    "actual_p0": round(p0_w / tot_w, 4),
                    "rank": rank,
                    "effective_bpw": round(eff_bpw, 4),
                    "proj_64layer_bpw": round(bpw_64, 4),
                    "stream_bpw": round(tot_st * inv_w, 4),
                    "svd_bpw": round(tot_sv * inv_w, 4),
                    "mean_w_sqnr_db": round(sum(w_sqnrs) / len(w_sqnrs), 3),
                    "mean_val_act_sqnr_db": round(mean_val, 3),
                    "min_val_act_sqnr_db": round(min_val, 3),
                    "worst_proj": min_name,
                    "L3_v_proj_val_sqnr_db": round(v3_sqnr, 3),
                    "elapsed_s": round(dt_c, 2),
                    "per_proj": per_proj,
                }
                results.append(row)
                print(
                    f"[FULL-H] {cname:<22s} | 64L-BPW={bpw_64:.4f} (p0={row['actual_p0']:.3f}) "
                    f"| W-SQNR={row['mean_w_sqnr_db']:5.2f}dB | ValAct={mean_val:5.2f}dB "
                    f"| MinVal={min_val:5.2f}dB ({min_name}) | L3.v={v3_sqnr:5.2f}dB | {dt_c:.1f}s",
                    flush=True,
                )
        finally:
            executor.shutdown(wait=True)

        report = {
            "target_layers": list(TARGET_LAYERS),
            "cal_chunks": cal_chunks,
            "val_chunks": val_chunks,
            "seq_len": seq_len,
            "damp_frac": damp_frac,
            "prep_seconds": {"fwd": round(fwd_s, 2), "cholesky": round(chol_s, 2)},
            "results": results,
        }
        Path(GATE1_FULLH_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()

    report["spend"] = tracker.record
    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    report["cumulative_usd"] = total_usd
    Path(GATE1_FULLH_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()
    return report


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_v2_verification(
    cal_chunks: int = 24,
    val_chunks: int = 8,
    seq_len: int = 512,
    damp_frac: float = 0.05,
) -> dict[str, Any]:
    """Real-weight EntroLUT (<= 0.85 BPW) verification on Qwen/Qwen3.8-27B Layers 0, 3, 31, 63.

    Measures on strictly HELD-OUT WikiText-2 validation activations:
    1. Exact `ctz` (81-sym + 1..10x implicit zero-skip) vs `rle85` (85-sym explicit RLE)
    at p0 in {0.82, 0.85, 0.87, 0.88} (SLAB_K=1024, gk=1024, R=32 INT8, FullH-SVD).
    2. FullH-GPTQ (n_iters=1, optimized zero-alloc inner loop) on sensitivity-aware
    64-layer schedules (`high_rank_084` R=32 INT8/FP8, `balanced_084` R=24/32 INT8, `ultra_080`).
    3. Bit-exact roundtrip (ctz & rle85) + matvec oracle + exact % CUDA loop skip + max_slab_bytes.
    """
    import torch
    import torch.nn as nn
    from datasets import load_dataset
    from entrolut.quant import get_v2_role_layer_schedule
    from entrolut.quant.format import ELUT_V2_FORMAT_VERSION, EntroLUTLayer
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import (
        L_MAX,
        SLAB_ALIGN_BYTES,
        SLAB_GUARD_BYTES_V2,
        SLAB_K_V2,
        WARP_M,
        pack_slabs,
    )
    from entrolut.quant.reference import decode_symbols_from_elut, entrolut_matvec_ref
    from entrolut.quant.ternarize import (
        HessianFactors,
        alternating_sparse_ternarize,
        prepare_full_hessian_factors,
        quantize_uv,
        reconstruct_rotated_weight,
    )
    from modal_infra.model_loader import load_hf_model_and_tokenizer

    def _bus_for_role(l_idx: int, role: str) -> str:
        if role in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
        ):
            return f"L{l_idx}.attn_in"
        if role in ("self_attn.o_proj", "linear_attn.out_proj"):
            return f"L{l_idx}.attn_out"
        if role in ("mlp.gate_proj", "mlp.up_proj"):
            return f"L{l_idx}.mlp_in"
        if role == "mlp.down_proj":
            return f"L{l_idx}.mlp_down"
        return f"L{l_idx}.{role}"

    with SpendTracker(
        task="gate1_v2_sub085_verify_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        t0 = time.perf_counter()
        print("=== ENTROLUT v2 (<=0.85 BPW): Loading Qwen3.8-27B & collecting 24 cal + 8 held-out val chunks ===", flush=True)
        model, tokenizer, _ = load_hf_model_and_tokenizer(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0"
        )

        ds_tr = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train", cache_dir=HF_CACHE_DIR)
        tr_ids = tokenizer("\n\n".join(x for x in ds_tr["text"] if x and x.strip()), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        cal_tokens = tr_ids[: cal_chunks * seq_len].reshape(cal_chunks, seq_len)

        ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", cache_dir=HF_CACHE_DIR)
        va_ids = tokenizer("\n\n".join(x for x in ds_va["text"] if x and x.strip()), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        val_tokens = va_ids[: val_chunks * seq_len].reshape(val_chunks, seq_len)

        layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
        target_set = set(TARGET_LAYERS)

        proj_info: dict[str, dict[str, Any]] = {}
        bus_to_projs: dict[str, list[str]] = {}
        bus_hook_attached: set[str] = set()
        H_accum: dict[str, torch.Tensor] = {}
        H_count: dict[str, int] = {}
        X_val_bus: dict[str, list[torch.Tensor]] = {}
        mode_flag = {"phase": "cal"}
        hooks = []

        def _make_bus_hook(bus: str, K: int):
            keep_on_gpu = K <= 6144

            def _hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                if not inputs or not isinstance(inputs[0], torch.Tensor):
                    return
                x = inputs[0].detach()
                x_2d = x.reshape(-1, x.shape[-1])
                x_rot = block_hadamard_transform(x_2d.to(torch.float32), block_size=H_BLOCK)
                if mode_flag["phase"] == "cal":
                    gram = x_rot.t() @ x_rot
                    if bus not in H_accum:
                        H_accum[bus] = gram if keep_on_gpu else gram.cpu()
                        H_count[bus] = int(x_rot.shape[0])
                    else:
                        if keep_on_gpu:
                            H_accum[bus].add_(gram)
                        else:
                            H_accum[bus].add_(gram.cpu())
                        H_count[bus] += int(x_rot.shape[0])
                    del gram
                else:
                    step = max(1, x_rot.shape[0] // 64)
                    X_val_bus[bus].append(x_rot[::step][:64].to(torch.float16).cpu())

            return _hook

        for mod_name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            m = layer_re.search(mod_name)
            if not m:
                continue
            l_idx = int(m.group(1))
            if l_idx not in target_set:
                continue
            role = m.group(2)
            M, K = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            if M % WARP_M != 0 or K % SLAB_K_V2 != 0:
                continue
            short_name = f"L{l_idx}.{role}"
            bus = _bus_for_role(l_idx, role)
            proj_info[short_name] = {
                "layer_idx": l_idx,
                "role": role,
                "bus": bus,
                "shape": [M, K],
                "weight_cpu": mod.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            }
            bus_to_projs.setdefault(bus, []).append(short_name)
            if bus not in bus_hook_attached:
                X_val_bus[bus] = []
                hooks.append(mod.register_forward_pre_hook(_make_bus_hook(bus, K)))
                bus_hook_attached.add(bus)

        t_fwd = time.perf_counter()
        with torch.inference_mode():
            mode_flag["phase"] = "cal"
            for ci in range(cal_chunks):
                model(input_ids=cal_tokens[ci : ci + 1].to("cuda:0", non_blocking=True), use_cache=False)
            mode_flag["phase"] = "val"
            for vi in range(val_chunks):
                model(input_ids=val_tokens[vi : vi + 1].to("cuda:0", non_blocking=True), use_cache=False)
        torch.cuda.synchronize()
        fwd_s = time.perf_counter() - t_fwd
        for hk in hooks:
            hk.remove()

        H_cpu = {b: (H_accum[b].cpu() / float(max(1, H_count[b]))).contiguous() for b in bus_to_projs}
        X_val_cat = {b: torch.cat(X_val_bus[b], dim=0).contiguous() for b in bus_to_projs}
        del model, tokenizer, H_accum, X_val_bus
        gc.collect()
        torch.cuda.empty_cache()

        t_chol = time.perf_counter()
        rotated_weights: dict[str, torch.Tensor] = {}
        for name in sorted(proj_info.keys()):
            w_g = proj_info[name]["weight_cpu"].to(device="cuda:0", dtype=torch.float32)
            rotated_weights[name] = block_hadamard_transform(w_g, block_size=H_BLOCK).cpu()
            del w_g
        bus_factors_cpu: dict[str, HessianFactors] = {}
        for bus in sorted(bus_to_projs.keys()):
            fac = prepare_full_hessian_factors(H_cpu[bus].to("cuda:0"), damp_frac=damp_frac, need_gptq=True)
            bus_factors_cpu[bus] = HessianFactors(
                L_chol=fac.L_chol.cpu(),
                U_gptq=fac.U_gptq.cpu(),
                h_diag=fac.h_diag.cpu(),
                damp_frac=fac.damp_frac,
            )
            del fac
        del H_cpu
        torch.cuda.empty_cache()
        chol_s = time.perf_counter() - t_chol
        print(f"[V2 PREP OK] fwd={fwd_s:.1f}s | chol={chol_s:.1f}s | total={time.perf_counter()-t0:.1f}s", flush=True)

        executor = ThreadPoolExecutor(max_workers=6)
        v2_spot_checked = False

        def _eval_v2_run(
            run_name: str,
            cfg_fn,
            *,
            use_gptq: bool,
            n_iters: int,
            compare_rle85: bool = False,
            compare_uv_dtypes: bool = False,
        ) -> dict[str, Any]:
            nonlocal v2_spot_checked
            t_r = time.perf_counter()
            pending = []
            uv_fp8_val_sqnrs = []
            uv_fp16_val_sqnrs = []

            for bus in sorted(bus_to_projs.keys()):
                fac_c = bus_factors_cpu[bus]
                x_val_gpu = X_val_cat[bus].to(device="cuda:0", dtype=torch.float32)
                fac_gpu = HessianFactors(
                    L_chol=fac_c.L_chol.to("cuda:0"),
                    U_gptq=fac_c.U_gptq.to("cuda:0") if use_gptq else torch.empty((0, 0), device="cuda:0"),
                    h_diag=fac_c.h_diag.to("cuda:0"),
                    damp_frac=fac_c.damp_frac,
                )

                for name in sorted(bus_to_projs[bus]):
                    info = proj_info[name]
                    M, K = info["shape"]
                    p0, rank, uv_dt = cfg_fn(info["layer_idx"], info["role"])
                    w_rot_gpu = rotated_weights[name].to("cuda:0")

                    tres = alternating_sparse_ternarize(
                        w_rot_gpu,
                        target_p0=p0,
                        group_k=SLAB_K_V2,
                        slab_k=SLAB_K_V2,
                        rank=rank,
                        uv_dtype=uv_dt,
                        hessian_factors=fac_gpu,
                        use_gptq=use_gptq,
                        n_iters=n_iters,
                        sparsity_mode="lagrangian",
                        init_svd=True,
                    )

                    w_hat_gpu = reconstruct_rotated_weight(
                        tres.T, tres.scales, tres.U, tres.V,
                        group_k=SLAB_K_V2, u_scale=tres.u_scale, v_scale=tres.v_scale,
                    )
                    y_true = x_val_gpu @ w_rot_gpu.t()
                    diff = y_true - (x_val_gpu @ w_hat_gpu.t())
                    sig_y = float((y_true * y_true).mean().item())
                    val_sqnr = 10.0 * math.log10(max(sig_y, 1e-30) / max(float((diff * diff).mean().item()), 1e-30))

                    # Optional instant FP8 vs INT8 vs FP16 U/V comparison on exact same T
                    if compare_uv_dtypes and rank > 0:
                        from entrolut.quant.ternarize import compute_full_hessian_svd
                        t_only = reconstruct_rotated_weight(tres.T, tres.scales, group_k=SLAB_K_V2)
                        U16, V16 = compute_full_hessian_svd(w_rot_gpu - t_only, fac_gpu.L_chol, rank=rank)
                        w_fp16 = t_only + U16.float() @ V16.float()
                        d16 = y_true - (x_val_gpu @ w_fp16.t())
                        uv_fp16_val_sqnrs.append(10.0 * math.log10(max(sig_y, 1e-30) / max(float((d16 * d16).mean().item()), 1e-30)))
                        U8, V8, us8, vs8 = quantize_uv(U16, V16, uv_dtype="fp8")
                        w_fp8 = reconstruct_rotated_weight(tres.T, tres.scales, U8, V8, group_k=SLAB_K_V2, u_scale=us8, v_scale=vs8)
                        d8 = y_true - (x_val_gpu @ w_fp8.t())
                        uv_fp8_val_sqnrs.append(10.0 * math.log10(max(sig_y, 1e-30) / max(float((d8 * d8).mean().item()), 1e-30)))
                        del t_only, U16, V16, w_fp16, d16, U8, V8, us8, vs8, w_fp8, d8

                    del w_hat_gpu, y_true, diff, w_rot_gpu
                    T_cpu = tres.T.cpu()
                    sc_cpu = tres.scales.cpu()
                    U_cpu = tres.U.cpu()
                    V_cpu = tres.V.cpu()
                    us_cpu = tres.u_scale.cpu() if tres.u_scale is not None else None
                    vs_cpu = tres.v_scale.cpu() if tres.v_scale is not None else None
                    del tres.T

                    fut_ctz = executor.submit(
                        pack_slabs, T_cpu, l_max=L_MAX, slab_k=SLAB_K_V2, rle_mode="ctz",
                        slab_guard_bytes=SLAB_GUARD_BYTES_V2,
                    )
                    fut_rle = (
                        executor.submit(
                            pack_slabs, T_cpu, l_max=L_MAX, slab_k=SLAB_K_V2, rle_mode="rle85",
                            slab_guard_bytes=SLAB_GUARD_BYTES_V2,
                        )
                        if compare_rle85
                        else None
                    )
                    pending.append((name, M, K, rank, uv_dt, T_cpu, sc_cpu, U_cpu, V_cpu, us_cpu, vs_cpu, tres, val_sqnr, fut_ctz, fut_rle))

                del x_val_gpu, fac_gpu

            # Aggregate effective BPW
            tot_w = 0
            tot_b_ctz = 0
            tot_b_rle = 0
            tot_st_ctz = 0
            tot_st_rle = 0
            tot_svd = 0
            tot_meta = 0
            p0_w = 0.0
            max_slab_ctz = 0
            max_slab_rle = 0
            val_sqnrs = []
            w_sqnrs = []
            skip_pcts_ctz = []
            skip_pcts_rle = []
            per_proj = {}

            for (name, M, K, rank, uv_dt, T_cpu, sc_cpu, U_cpu, V_cpu, us_cpu, vs_cpu, tres, val_sqnr, fut_ctz, fut_rle) in pending:
                p_ctz = fut_ctz.result()
                layer_ctz = EntroLUTLayer(
                    bitstream_data=p_ctz.bitstream_data,
                    slab_offsets=p_ctz.slab_offsets,
                    thread_byte_offsets=p_ctz.thread_byte_offsets,
                    dec_lut=p_ctz.dec_lut,
                    scales=sc_cpu,
                    U=U_cpu,
                    V=V_cpu,
                    u_scale=us_cpu,
                    v_scale=vs_cpu,
                    M=M,
                    K=K,
                    group_k=SLAB_K_V2,
                    slab_k=SLAB_K_V2,
                    rank=rank,
                    max_slab_bytes=p_ctz.max_slab_bytes,
                    slab_guard_bytes=p_ctz.slab_guard_bytes,
                    format_version=ELUT_V2_FORMAT_VERSION,
                    uv_dtype=uv_dt,
                    rle_mode="ctz",
                )
                layer_ctz.validate()
                bpw_c = layer_ctz.audit_bpw()

                # Measure exact % loop iterations skipped + 0-bit-error spot check on L0.in_proj_z (6144x5120)
                if name == "L0.linear_attn.in_proj_z":
                    syms_c, sk_c = decode_symbols_from_elut(layer_ctz, use_pair_lut=True, return_skip_stats=True)
                    skip_pcts_ctz.append(sk_c["iters_saved_pct"])
                    if not v2_spot_checked:
                        from entrolut.quant.huffman import symbols_to_trits
                        assert torch.equal(symbols_to_trits(syms_c), T_cpu), "v2 ctz bit error!"
                        x1 = torch.randn((1, K), dtype=torch.float32)
                        y_lut = entrolut_matvec_ref(layer_ctz, x1, use_pair_lut=True)
                        w_hr = reconstruct_rotated_weight(T_cpu, sc_cpu, U_cpu, V_cpu, group_k=SLAB_K_V2, u_scale=us_cpu, v_scale=vs_cpu)
                        y_ref = block_hadamard_transform(x1, block_size=H_BLOCK) @ w_hr.t()
                        err = float((y_lut - y_ref).abs().max().item())
                        assert err < 5e-4, f"v2 matvec err {err}"
                        print(f"[V2 SPOT CHECK OK] {name} ctz: 0-bit-error + matvec err={err:.2e} + iters_skipped={sk_c['iters_saved_pct']:.1f}%", flush=True)
                        if fut_rle is not None:
                            p_r_chk = fut_rle.result()
                            l_r_chk = EntroLUTLayer(
                                bitstream_data=p_r_chk.bitstream_data, slab_offsets=p_r_chk.slab_offsets,
                                thread_byte_offsets=p_r_chk.thread_byte_offsets, dec_lut=p_r_chk.dec_lut,
                                scales=sc_cpu, U=U_cpu, V=V_cpu, u_scale=us_cpu, v_scale=vs_cpu,
                                M=M, K=K, group_k=SLAB_K_V2, slab_k=SLAB_K_V2, rank=rank,
                                max_slab_bytes=p_r_chk.max_slab_bytes, slab_guard_bytes=p_r_chk.slab_guard_bytes,
                                format_version=ELUT_V2_FORMAT_VERSION, uv_dtype=uv_dt, rle_mode="rle85",
                            )
                            syms_r, sk_r = decode_symbols_from_elut(l_r_chk, use_pair_lut=True, return_skip_stats=True)
                            assert torch.equal(symbols_to_trits(syms_r), T_cpu), "v2 rle85 bit error!"
                            print(f"[V2 SPOT CHECK OK] {name} rle85: 0-bit-error + iters_skipped={sk_r['iters_saved_pct']:.1f}%", flush=True)
                        v2_spot_checked = True

                nw = M * K
                tot_w += nw
                tot_b_ctz += bpw_c.total_bytes
                tot_st_ctz += bpw_c.bitstream_bytes
                tot_svd += bpw_c.u_bytes + bpw_c.v_bytes + bpw_c.uv_scale_bytes
                tot_meta += bpw_c.scales_bytes + bpw_c.thread_byte_offsets_bytes + bpw_c.slab_offsets_bytes + bpw_c.dec_lut_bytes
                max_slab_ctz = max(max_slab_ctz, p_ctz.max_slab_bytes)
                p0_w += tres.actual_p0 * nw
                val_sqnrs.append(val_sqnr)
                w_sqnrs.append(tres.sqnr_db)

                rle_bpw_val = None
                if fut_rle is not None:
                    p_rle = fut_rle.result()
                    b_rle = (
                        p_rle.bitstream_data.numel()
                        + p_rle.slab_offsets.numel() * 4
                        + p_rle.thread_byte_offsets.numel() * 2
                        + p_rle.dec_lut.numel() * 2
                        + bpw_c.scales_bytes
                        + bpw_c.u_bytes + bpw_c.v_bytes + bpw_c.uv_scale_bytes
                    )
                    tot_b_rle += b_rle
                    tot_st_rle += p_rle.bitstream_data.numel()
                    max_slab_rle = max(max_slab_rle, p_rle.max_slab_bytes)
                    rle_bpw_val = round(b_rle * 8.0 / nw, 4)
                    if name == "L0.linear_attn.in_proj_z":
                        skip_pcts_rle.append(round((1.0 - p_rle.total_tokens_encoded / float(nw // 4)) * 100.0, 2))

                per_proj[name] = {
                    "layer_idx": proj_info[name]["layer_idx"],
                    "role": proj_info[name]["role"],
                    "shape": [M, K],
                    "actual_p0": round(tres.actual_p0, 4),
                    "ctz_bpw": round(bpw_c.effective_bpw, 4),
                    "ctz_stream_bpw": round(bpw_c.bitstream_bpw, 4),
                    "rle85_bpw": rle_bpw_val,
                    "svd_bpw": round(bpw_c.svd_bpw, 4),
                    "w_sqnr_db": round(tres.sqnr_db, 3),
                    "val_act_sqnr_db": round(val_sqnr, 3),
                }

            inv_w = 8.0 / float(tot_w)
            # Exact 64-layer-ratio BPW (48 linear_attn from L0 + 16 full_attn from L3, L31, L63)
            lin_b = sum(per_proj[n]["ctz_bpw"] * (per_proj[n]["shape"][0] * per_proj[n]["shape"][1]) / 8.0 for n in per_proj if per_proj[n]["layer_idx"] == 0)
            lin_w = sum(per_proj[n]["shape"][0] * per_proj[n]["shape"][1] for n in per_proj if per_proj[n]["layer_idx"] == 0)
            ful_b = sum(per_proj[n]["ctz_bpw"] * (per_proj[n]["shape"][0] * per_proj[n]["shape"][1]) / 8.0 for n in per_proj if per_proj[n]["layer_idx"] != 0)
            ful_w = sum(per_proj[n]["shape"][0] * per_proj[n]["shape"][1] for n in per_proj if per_proj[n]["layer_idx"] != 0)
            bpw64_ctz = ((48.0 * lin_b + (16.0 / 3.0) * ful_b) * 8.0) / (48.0 * lin_w + (16.0 / 3.0) * ful_w)

            bpw64_rle = None
            if compare_rle85:
                lin_br = sum(per_proj[n]["rle85_bpw"] * (per_proj[n]["shape"][0] * per_proj[n]["shape"][1]) / 8.0 for n in per_proj if per_proj[n]["layer_idx"] == 0)
                ful_br = sum(per_proj[n]["rle85_bpw"] * (per_proj[n]["shape"][0] * per_proj[n]["shape"][1]) / 8.0 for n in per_proj if per_proj[n]["layer_idx"] != 0)
                bpw64_rle = round(((48.0 * lin_br + (16.0 / 3.0) * ful_br) * 8.0) / (48.0 * lin_w + (16.0 / 3.0) * ful_w), 4)

            min_item = min(per_proj.items(), key=lambda kv: kv[1]["val_act_sqnr_db"])
            dt_r = time.perf_counter() - t_r
            row = {
                "run": run_name,
                "use_gptq": use_gptq,
                "actual_p0": round(p0_w / tot_w, 4),
                "4L_ctz_bpw": round(tot_b_ctz * inv_w, 4),
                "64L_ctz_bpw": round(bpw64_ctz, 4),
                "64L_rle85_bpw": bpw64_rle,
                "ctz_stream_bpw": round(tot_st_ctz * inv_w, 4),
                "rle85_stream_bpw": round(tot_st_rle * inv_w, 4) if compare_rle85 else None,
                "meta_bpw": round(tot_meta * inv_w, 4),
                "svd_bpw": round(tot_svd * inv_w, 4),
                "max_slab_bytes_ctz": max_slab_ctz,
                "max_slab_bytes_rle85": max_slab_rle if compare_rle85 else None,
                "ctz_iters_saved_pct": skip_pcts_ctz[0] if skip_pcts_ctz else None,
                "rle85_iters_saved_pct": skip_pcts_rle[0] if skip_pcts_rle else None,
                "mean_w_sqnr_db": round(sum(w_sqnrs) / len(w_sqnrs), 3),
                "mean_val_act_sqnr_db": round(sum(val_sqnrs) / len(val_sqnrs), 3),
                "min_val_act_sqnr_db": round(min_item[1]["val_act_sqnr_db"], 3),
                "worst_proj": min_item[0],
                "L3_v_proj_val_sqnr_db": per_proj.get("L3.self_attn.v_proj", {}).get("val_act_sqnr_db"),
                "uv_fp16_val_sqnr_db": round(sum(uv_fp16_val_sqnrs) / len(uv_fp16_val_sqnrs), 3) if uv_fp16_val_sqnrs else None,
                "uv_fp8_val_sqnr_db": round(sum(uv_fp8_val_sqnrs) / len(uv_fp8_val_sqnrs), 3) if uv_fp8_val_sqnrs else None,
                "elapsed_s": round(dt_r, 2),
                "per_proj": per_proj,
            }
            rle_str = f" | rle85={bpw64_rle:.4f} (skip={row['rle85_iters_saved_pct']}%)" if compare_rle85 else ""
            uv_str = f" | UV(fp16={row['uv_fp16_val_sqnr_db']}, int8={row['mean_val_act_sqnr_db']}, fp8={row['uv_fp8_val_sqnr_db']})" if compare_uv_dtypes else ""
            print(
                f"[V2] {run_name:<26s} | 64L-BPW={row['64L_ctz_bpw']:.4f} (st={row['ctz_stream_bpw']:.3f}, m={row['meta_bpw']:.3f}, svd={row['svd_bpw']:.3f}, slab<={max_slab_ctz}B, skip={row['ctz_iters_saved_pct']}%)"
                f"{rle_str} | ValAct={row['mean_val_act_sqnr_db']:5.2f}dB (min={row['min_val_act_sqnr_db']:4.2f}, L3.v={row['L3_v_proj_val_sqnr_db']:4.2f}){uv_str} | {dt_r:.1f}s",
                flush=True,
            )
            return row

        results: list[dict[str, Any]] = []
        try:
            # Part 1: Direct real-weight ctz vs rle85 sweep at p0 in {0.82, 0.85, 0.87, 0.88} (R=32 INT8, FullH-SVD)
            for p0 in (0.82, 0.85, 0.87, 0.88):
                results.append(
                    _eval_v2_run(
                        f"SVD_p0={p0:.2f}_R32_INT8",
                        lambda _l, _r, p=p0: (p, 32, "int8"),
                        use_gptq=False,
                        n_iters=2,
                        compare_rle85=True,
                        compare_uv_dtypes=(p0 == 0.87),
                    )
                )

            # Part 2: FullH-GPTQ (n_iters=1, optimized) on sensitivity-aware <= 0.85 BPW schedules
            # Evaluate BOTH middle-layer settings (applied uniformly to L0,L3,L31,L63 as middle-proxy)
            # AND edge-aware schedule so we compute the EXACT 64-layer (56 middle + 8 edge) effective BPW
            for prof in ("high_rank_084", "balanced_084"):
                # Middle-layer evaluation (represents 56/64 = 87.5% of Qwen3.8-27B)
                r_mid = _eval_v2_run(
                    f"GPTQ_{prof}_mid",
                    lambda _l, role, pr=prof: (
                        float(get_v2_role_layer_schedule(16, role, profile=pr)["target_p0"]),
                        int(get_v2_role_layer_schedule(16, role, profile=pr)["rank"]),
                        "int8",
                    ),
                    use_gptq=True,
                    n_iters=1,
                    compare_rle85=(prof == "high_rank_084"),
                    compare_uv_dtypes=(prof == "high_rank_084"),
                )
                results.append(r_mid)
                # Edge-layer evaluation (represents 8/64 = 12.5% of Qwen3.8-27B: layers 0..3 & 60..63)
                r_edge = _eval_v2_run(
                    f"GPTQ_{prof}_edge",
                    lambda _l, role, pr=prof: (
                        float(get_v2_role_layer_schedule(0, role, profile=pr)["target_p0"]),
                        int(get_v2_role_layer_schedule(0, role, profile=pr)["rank"]),
                        "int8",
                    ),
                    use_gptq=True,
                    n_iters=1,
                    compare_rle85=False,
                    compare_uv_dtypes=False,
                )
                results.append(r_edge)
                # Exact blended 64-layer effective BPW (56/64 middle + 8/64 edge)
                bpw_64_exact = (56.0 / 64.0) * r_mid["64L_ctz_bpw"] + (8.0 / 64.0) * r_edge["64L_ctz_bpw"]
                val_64_exact = (56.0 / 64.0) * r_mid["mean_val_act_sqnr_db"] + (8.0 / 64.0) * r_edge["mean_val_act_sqnr_db"]
                gib_64 = (bpw_64_exact * 24_326_963_200) / 8.0 / (1024**3)
                print(
                    f"[V2 64L EXACT BLEND] {prof:<16s} | Exact 64L Honest BPW = {bpw_64_exact:.4f} ({gib_64:.3f} GiB) "
                    f"| Blended ValAct SQNR = {val_64_exact:.2f} dB (mid={r_mid['mean_val_act_sqnr_db']:.2f}, edge={r_edge['mean_val_act_sqnr_db']:.2f})",
                    flush=True,
                )
                r_mid["exact_64L_blended_bpw"] = round(bpw_64_exact, 4)
                r_mid["exact_64L_blended_gib"] = round(gib_64, 3)
                r_mid["exact_64L_blended_val_sqnr_db"] = round(val_64_exact, 3)
        finally:
            executor.shutdown(wait=True)

        report = {
            "target_layers": list(TARGET_LAYERS),
            "cal_chunks": cal_chunks,
            "val_chunks": val_chunks,
            "seq_len": seq_len,
            "damp_frac": damp_frac,
            "prep_seconds": {"fwd": round(fwd_s, 2), "cholesky": round(chol_s, 2)},
            "results": results,
        }
        Path(GATE1_V2_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()

    report["spend"] = tracker.record
    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    report["cumulative_usd"] = total_usd
    Path(GATE1_V2_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()
    return report


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=300,
    volumes={VOL_PATH: VOLUME},
)
def run_aux_verification(
    val_chunks: int = 4,
    seq_len: int = 512,
) -> dict[str, Any]:
    """Verify real shard-18 `lm_head [248320, 5120]` & `mtp.*` (15 tensors) in unified `.elut` bundle.

    Collects 2,048 real BF16 WikiText-2 validation final hidden states & token embeddings, then
    benchmarks W4A16 (g=128, g=64) & W8A16 (g=128) on `lm_head` (cosine sim, top-1 match, KL)
    and EntroLUT vs W4A16 on `mtp.layers.0` + `mtp.fc`, saving `/vol/qwen38_elut_v2_aux .elut`.
    """
    import torch
    from datasets import load_dataset
    from safetensors import safe_open
    from entrolut.quant.auxiliary import (
        ElutBundle,
        MTP_LINEAR_KEYS,
        MTP_NORM_KEYS,
        compress_lm_head,
        compress_mtp_weights,
        evaluate_logit_fidelity,
        load_elut_bundle,
        save_elut_bundle,
    )
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.ternarize import prepare_full_hessian_factors
    from modal_infra.model_loader import load_hf_model_and_tokenizer, load_model_index

    with SpendTracker(
        task="gate1_v2_aux_lmhead_mtp_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        t0 = time.perf_counter()
        print("=== AUX VERIFY: Collecting 2,048 real BF16 final hidden states & embeddings ===", flush=True)
        model, tokenizer, _ = load_hf_model_and_tokenizer(
            MODEL_DIR, dtype=torch.bfloat16, device_map="cuda:0"
        )

        ds_va = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", cache_dir=HF_CACHE_DIR)
        va_ids = tokenizer("\n\n".join(x for x in ds_va["text"] if x and x.strip()), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        val_tokens = va_ids[: val_chunks * seq_len].reshape(val_chunks, seq_len)

        h_final_list: list[torch.Tensor] = []
        emb_next_list: list[torch.Tensor] = []

        # Hook lm_head input to capture exact post-final-norm hidden states
        lm_head_mod = model.lm_head
        embed_mod = model.get_input_embeddings()

        def _lm_hook(_mod, inputs):
            h_final_list.append(inputs[0].detach().to(torch.bfloat16).cpu())

        hk = lm_head_mod.register_forward_pre_hook(_lm_hook)
        with torch.inference_mode():
            for vi in range(val_chunks):
                ids_gpu = val_tokens[vi : vi + 1].to("cuda:0")
                model(input_ids=ids_gpu, use_cache=False)
                # Next-token embeddings for MTP input (shifted by 1)
                emb = embed_mod(ids_gpu).detach().to(torch.bfloat16).cpu()
                emb_next_list.append(emb)
        torch.cuda.synchronize()
        hk.remove()

        w_lm_cpu = lm_head_mod.weight.detach().to(torch.bfloat16).cpu().contiguous()
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

        H_final = torch.cat(h_final_list, dim=0).reshape(-1, w_lm_cpu.shape[1])  # [2048, 5120] bf16
        E_tok = torch.cat(emb_next_list, dim=0).reshape(-1, w_lm_cpu.shape[1])   # [2048, 5120] bf16
        print(f"[AUX PREP OK] Collected {H_final.shape[0]} real hidden states in {time.perf_counter()-t0:.1f}s", flush=True)

        # 1. Benchmark REAL lm_head [248320, 5120] across W4A16 (g=128, g=64) & W8A16 (g=128)
        w_lm_gpu = w_lm_cpu.to("cuda:0")
        h_gpu = H_final.to(device="cuda:0", dtype=torch.float32)

        # Reference BF16 logits in 256-token batches so 256*248320*4 = 254 MB peak
        def _eval_lm_head_mode(mode: str, gs: int, clip: bool = True):
            t_q = time.perf_counter()
            packed = compress_lm_head(w_lm_gpu, mode=mode, group_size=gs, clip_search=clip)  # type: ignore[arg-type]
            q_s = time.perf_counter() - t_q

            # Evaluate cosine sim, top-1, top-5, KL, SQNR across ALL 2,048 real tokens
            cos_sum, t1_sum, t5_sum, kl_sum, sig_sum, err_sum, max_e = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            n_tot = h_gpu.shape[0]
            bs = 256
            w_ref_f32_chunks = None
            for b0 in range(0, n_tot, bs):
                b1 = min(n_tot, b0 + bs)
                xb = h_gpu[b0:b1]
                lr = xb @ w_lm_gpu.float().t()
                lq = packed.matvec_ref(xb, chunk_rows=65536)
                f_b = evaluate_logit_fidelity(lr, lq)
                cnt = b1 - b0
                cos_sum += f_b["cosine_sim"] * cnt
                t1_sum += f_b["top1_match"] * cnt
                t5_sum += f_b["top1_in_top5"] * cnt
                kl_sum += f_b["kl_div"] * cnt
                diff = lr - lq
                sig_sum += float((lr * lr).sum().item())
                err_sum += float((diff * diff).sum().item())
                max_e = max(max_e, float(diff.abs().max().item()))
                del lr, lq, diff

            metrics = {
                "mode": mode,
                "group_size": gs,
                "effective_bpw": round(packed.effective_bpw(), 4),
                "size_mb": round(packed.total_bytes() / (1024 * 1024), 2),
                "size_gib": round(packed.total_bytes() / (1024**3), 4),
                "cosine_sim": round(cos_sum / n_tot, 6),
                "top1_match": round(t1_sum / n_tot, 5),
                "top1_in_top5": round(t5_sum / n_tot, 5),
                "kl_div": round(kl_sum / n_tot, 6),
                "logit_sqnr_db": round(10.0 * math.log10(max(sig_sum, 1e-30) / max(err_sum, 1e-30)), 3),
                "max_abs_err": round(max_e, 5),
                "pack_s": round(q_s, 2),
            }
            print(
                f"[LM_HEAD] {mode} g={gs:<3d} | {metrics['size_gib']:.3f} GiB ({metrics['effective_bpw']:.3f} BPW) "
                f"| cos={metrics['cosine_sim']:.6f} | top1={metrics['top1_match']*100:.2f}% | top5={metrics['top1_in_top5']*100:.2f}% "
                f"| KL={metrics['kl_div']:.5f} | SQNR={metrics['logit_sqnr_db']:.2f}dB | {q_s:.1f}s",
                flush=True,
            )
            return packed, metrics

        lm_w4_128, m_w4_128 = _eval_lm_head_mode("w4a16", 128, True)
        lm_w4_64, m_w4_64 = _eval_lm_head_mode("w4a16", 64, True)
        lm_w8_128, m_w8_128 = _eval_lm_head_mode("w8a16", 128, False)
        del w_lm_gpu
        torch.cuda.empty_cache()

        # 2. Load ALL 15 real `mtp.*` tensors directly from shard 18
        _, index = load_model_index(MODEL_DIR)
        weight_map = index["weight_map"]
        mtp_tensors: dict[str, torch.Tensor] = {}
        shard_to_mtp: dict[str, list[str]] = {}
        for k, s in weight_map.items():
            if k.startswith("mtp."):
                shard_to_mtp.setdefault(s, []).append(k)
        for s, keys in sorted(shard_to_mtp.items()):
            with safe_open(str(Path(MODEL_DIR) / s), framework="pt", device="cuda:0") as f:
                for k in sorted(keys):
                    mtp_tensors[k] = f.get_tensor(k)
        print(f"[MTP LOADED] {len(mtp_tensors)} tensors from {list(shard_to_mtp.keys())}", flush=True)

        # Build real MTP input Hessian for mtp.fc ([10240, 10240]) using real (pre_fc_norm_emb(E), pre_fc_norm_hid(H))
        def _rmsnorm_zc(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
            xf = x.float()
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            return xf * rms * (1.0 + w.float())

        e_norm = _rmsnorm_zc(E_tok[1:].to("cuda:0"), mtp_tensors["mtp.pre_fc_norm_embedding.weight"])
        h_norm = _rmsnorm_zc(H_final[:-1].to("cuda:0"), mtp_tensors["mtp.pre_fc_norm_hidden.weight"])
        fc_in = torch.cat([e_norm, h_norm], dim=-1)  # [2047, 10240]
        fc_in_rot = block_hadamard_transform(fc_in, block_size=H_BLOCK)
        H_fc = (fc_in_rot.t() @ fc_in_rot) / float(fc_in_rot.shape[0])
        fac_fc = prepare_full_hessian_factors(H_fc, damp_frac=0.05, need_gptq=True)

        # Also get real post-fc hidden state to build input Hessian for mtp.layers.0.self_attn.{q,k,v}
        fc_out = fc_in @ mtp_tensors["mtp.fc.weight"].float().t()
        l0_in = _rmsnorm_zc(fc_out, mtp_tensors["mtp.layers.0.input_layernorm.weight"])
        l0_in_rot = block_hadamard_transform(l0_in, block_size=H_BLOCK)
        H_l0_attn = (l0_in_rot.t() @ l0_in_rot) / float(l0_in_rot.shape[0])
        fac_l0_attn = prepare_full_hessian_factors(H_l0_attn, damp_frac=0.05, need_gptq=True)

        mtp_hmap = {
            "mtp.fc.weight": fac_fc,
            "mtp.layers.0.self_attn.q_proj.weight": fac_l0_attn,
            "mtp.layers.0.self_attn.k_proj.weight": fac_l0_attn,
            "mtp.layers.0.self_attn.v_proj.weight": fac_l0_attn,
        }

        t_m1 = time.perf_counter()
        mtp_elut, _, mtp_raw, mtp_v2_stats = compress_mtp_weights(
            mtp_tensors, mode="elut_v2", target_p0=0.78, rank=32, uv_dtype="int8",
            hessian_factors_map=mtp_hmap, use_gptq=True, n_iters=1,
        )
        mtp_v2_stats["elapsed_s"] = round(time.perf_counter() - t_m1, 2)

        t_m2 = time.perf_counter()
        _, mtp_w4, _, mtp_w4_stats = compress_mtp_weights(
            mtp_tensors, mode="w4a16", group_size=128,
        )
        mtp_w4_stats["elapsed_s"] = round(time.perf_counter() - t_m2, 2)

        # Verify mtp.fc output cosine sim & SQNR on real (emb, hid) inputs
        from entrolut.quant.reference import dequantize_elut_weight
        w_fc_v2 = dequantize_elut_weight(mtp_elut["mtp.fc"].to("cuda:0"), unrotate=True)
        y_fc_ref = fc_in[:512] @ mtp_tensors["mtp.fc.weight"].float().t()
        y_fc_v2 = fc_in[:512] @ w_fc_v2.t()
        y_fc_w4 = mtp_w4["mtp.fc"].to("cuda:0").matvec_ref(fc_in[:512])
        fc_cos_v2 = float(torch.nn.functional.cosine_similarity(y_fc_ref, y_fc_v2, dim=-1).mean().item())
        fc_sqnr_v2 = 10.0 * math.log10(float((y_fc_ref**2).mean()) / max(float(((y_fc_ref - y_fc_v2)**2).mean()), 1e-30))
        fc_cos_w4 = float(torch.nn.functional.cosine_similarity(y_fc_ref, y_fc_w4, dim=-1).mean().item())
        fc_sqnr_w4 = 10.0 * math.log10(float((y_fc_ref**2).mean()) / max(float(((y_fc_ref - y_fc_w4)**2).mean()), 1e-30))
        print(
            f"[MTP] elut_v2: {mtp_v2_stats['total_compressed_mb']:.2f} MiB ({mtp_v2_stats['effective_linear_bpw']:.3f} BPW, "
            f"mtp.fc cos={fc_cos_v2:.5f}, SQNR={fc_sqnr_v2:.2f}dB) | "
            f"w4a16: {mtp_w4_stats['total_compressed_mb']:.2f} MiB ({mtp_w4_stats['effective_linear_bpw']:.3f} BPW, "
            f"mtp.fc cos={fc_cos_w4:.5f}, SQNR={fc_sqnr_w4:.2f}dB)",
            flush=True,
        )

        # 3. Save verified unified `.elut` auxiliary bundle to `/vol/qwen38_elut_v2_aux .elut`
        # Store canonical W4A16 g=128 lm_head (0.61 GiB) + elut_v2 MTP (62 MiB) + all 7 BF16 norms
        bundle = ElutBundle(
            elut_layers=mtp_elut,
            w4a16_layers={"lm_head": lm_w4_128.to("cpu")},
            raw_tensors=mtp_raw,
            extra_metadata={
                "model_id": "Qwen/Qwen3.8-27B",
                "lm_head_metrics": {"w4a16_g128": m_w4_128, "w4a16_g64": m_w4_64, "w8a16_g128": m_w8_128},
                "mtp_elut_v2_fc_cos": round(fc_cos_v2, 5),
                "mtp_elut_v2_fc_sqnr_db": round(fc_sqnr_v2, 3),
            },
        )
        save_elut_bundle(bundle, GATE1_AUX_BUNDLE_PATH)
        reloaded = load_elut_bundle(GATE1_AUX_BUNDLE_PATH, device="cpu")
        bundle_audit = reloaded.audit()
        print(f"[BUNDLE SAVED & VERIFIED] {GATE1_AUX_BUNDLE_PATH}: {json.dumps(bundle_audit)}", flush=True)

        report = {
            "val_tokens": int(H_final.shape[0]),
            "lm_head": {"w4a16_g128": m_w4_128, "w4a16_g64": m_w4_64, "w8a16_g128": m_w8_128},
            "mtp": {
                "elut_v2": {**mtp_v2_stats, "fc_cos": round(fc_cos_v2, 5), "fc_sqnr_db": round(fc_sqnr_v2, 3)},
                "w4a16": {**mtp_w4_stats, "fc_cos": round(fc_cos_w4, 5), "fc_sqnr_db": round(fc_sqnr_w4, 3)},
            },
            "bundle_path": GATE1_AUX_BUNDLE_PATH,
            "bundle_audit": bundle_audit,
        }
        Path(GATE1_AUX_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()

    report["spend"] = tracker.record
    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    report["cumulative_usd"] = total_usd
    Path(GATE1_AUX_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()
    return report


@app.local_entrypoint()
def main(mode: str = "diag", cal_chunks: int = 16, cal_seq_len: int = 512) -> None:
    if mode == "aux":
        report = run_aux_verification.remote()
        print("\n=== SHARD-18 `lm_head` + `mtp.*` UNIFIED `.elut` v2 VERIFICATION ===")
        for k, m in report["lm_head"].items():
            print(
                f"  lm_head {k:<12s}: {m['size_gib']:.3f} GiB ({m['effective_bpw']:.3f} BPW) | "
                f"cos={m['cosine_sim']:.6f} | top1={m['top1_match']*100:.2f}% | top5={m['top1_in_top5']*100:.2f}% | KL={m['kl_div']:.5f}"
            )
        mv2 = report["mtp"]["elut_v2"]
        mw4 = report["mtp"]["w4a16"]
        print(f"  mtp     elut_v2     : {mv2['total_compressed_mb']:.2f} MiB ({mv2['effective_linear_bpw']:.3f} BPW) | fc_cos={mv2['fc_cos']} | fc_SQNR={mv2['fc_sqnr_db']} dB")
        print(f"  mtp     w4a16_g128  : {mw4['total_compressed_mb']:.2f} MiB ({mw4['effective_linear_bpw']:.3f} BPW) | fc_cos={mw4['fc_cos']} | fc_SQNR={mw4['fc_sqnr_db']} dB")
        print(f"  Bundle saved & verified: {report['bundle_path']} ({report['bundle_audit']['total_gib']:.3f} GiB)")
        print(f"\nSpend: {json.dumps(report['spend'])} | Cumulative: ${report['cumulative_usd']:.4f}")
        return

    if mode == "v2":
        report = run_v2_verification.remote(cal_chunks=max(cal_chunks, 24), seq_len=cal_seq_len)
        print("\n=== ENTROLUT v2 (<=0.85 BPW) REAL-WEIGHT VERIFICATION (Qwen/Qwen3.8-27B Layers 0,3,31,63) ===")
        print(f"{'Run':<26s} {'64L-ctz':>8s} {'64L-rle':>8s} {'Stream':>7s} {'SVD':>6s} {'ValAct':>7s} {'MinVal':>7s} {'MaxSlab':>7s} {'Time':>6s}")
        print("-" * 96)
        for r in report["results"]:
            rle_s = f"{r['64L_rle85_bpw']:8.4f}" if r["64L_rle85_bpw"] is not None else "       -"
            print(
                f"{r['run']:<26s} {r['64L_ctz_bpw']:8.4f} {rle_s} {r['ctz_stream_bpw']:7.4f} {r['svd_bpw']:6.4f} "
                f"{r['mean_val_act_sqnr_db']:6.2f}dB {r['min_val_act_sqnr_db']:6.2f}dB {r['max_slab_bytes_ctz']:6d}B {r['elapsed_s']:5.1f}s"
            )
        print(f"\nSpend: {json.dumps(report['spend'])} | Cumulative: ${report['cumulative_usd']:.4f}")
        return

    if mode == "full_h":
        report = run_full_hessian_ablation.remote(cal_chunks=max(cal_chunks, 32), seq_len=cal_seq_len)
        print("\n=== GATE 1 FULL-HESSIAN HELD-OUT VAL ABLATION (Qwen/Qwen3.8-27B Layers 0,3,31,63) ===")
        print(f"{'Config':<22s} {'64L-BPW':>7s} {'p0':>6s} {'W-SQNR':>7s} {'ValAct':>8s} {'MinVal':>7s} {'L3.v':>7s} {'Time':>6s}")
        print("-" * 82)
        for r in report["results"]:
            print(
                f"{r['config']:<22s} {r['proj_64layer_bpw']:7.4f} {r['actual_p0']:6.3f} "
                f"{r['mean_w_sqnr_db']:6.2f}dB {r['mean_val_act_sqnr_db']:7.2f}dB "
                f"{r['min_val_act_sqnr_db']:6.2f}dB {r['L3_v_proj_val_sqnr_db']:6.2f}dB {r['elapsed_s']:5.1f}s"
            )
        print(f"\nSpend: {json.dumps(report['spend'])} | Cumulative: ${report['cumulative_usd']:.4f}")
        return

    report = run_gate1_sweep.remote(cal_chunks=cal_chunks, cal_seq_len=cal_seq_len)
    print("\n=== GATE 1 REAL-WEIGHT SWEEP SUMMARY (Qwen/Qwen3.8-27B Layers 0,3,31,63) ===")
    print(f"{'Config':<28s} {'4L-BPW':>7s} {'64L-BPW':>7s} {'Stream':>7s} {'SVD':>6s} {'W-SQNR':>8s} {'Act-SQNR':>9s} {'MinAct':>7s} {'Time':>6s}")
    print("-" * 95)
    for r in report["results"]:
        b = r["bpw_breakdown"]
        print(
            f"{r['config']:<28s} {r['effective_bpw']:7.4f} {r['proj_64layer_bpw']:7.4f} {b['bitstream']:7.4f} {b['svd']:6.4f} "
            f"{r['mean_w_sqnr_db']:7.2f}dB {r['mean_act_sqnr_db']:8.2f}dB {r['min_act_sqnr_db']:6.2f}dB {r['elapsed_s']:5.1f}s"
        )
    print(f"\nSpend: {json.dumps(report['spend'])} | Cumulative: ${report['cumulative_usd']:.4f}")
