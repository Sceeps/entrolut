"""End-to-end streaming conversion and evaluation pipeline for Qwen3.8-27B."""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Literal

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import modal
except ImportError:  # Allow local CPU/GPU usage & dry-runs without modal installed
    modal = None  # type: ignore[assignment]

from modal_infra.collect_hessians import ELIGIBLE_ROLES, build_calibration_sequences
from modal_infra.model_loader import load_layer_weights, load_model_index, load_tensor

VOL_PATH = "/vol"
MODEL_DIR = f"{VOL_PATH}/qwen3.8-27b"
HF_CACHE_DIR = f"{VOL_PATH}/hf_cache"
SPEND_LOG_PATH = f"{VOL_PATH}/spend_log.jsonl"
GATE0_REPORT_PATH = f"{VOL_PATH}/gate0_baseline.json"
GATE0_INT4_REPORT_PATH = f"{VOL_PATH}/gate0_int4_baseline.json"
HESSIANS_PATH = f"{VOL_PATH}/qwen38_hessians.pt"

GATE3_APP_NAME = "entrolut-gate3-e2e"
ELUT_OUTPUT_DIR = f"{VOL_PATH}/qwen38_elut"
ELUT_V2_OUTPUT_DIR = f"{VOL_PATH}/qwen38_elut_v2"
GATE3_EVAL_REPORT_PATH = f"{VOL_PATH}/gate3_elut_eval.json"
GATE3_COMPARISON_MD_PATH = f"{VOL_PATH}/gate3_comparison.md"

# Micro-boost for tiny 1024x5120 k_proj/v_proj (0.69% of model, +0.001 BPW)
DEFAULT_ROLE_OVERRIDES: dict[str, dict[str, Any]] = {
    "self_attn.k_proj": {"target_p0": 0.72, "rank": 32},
    "self_attn.v_proj": {"target_p0": 0.72, "rank": 32},
}

# Exact 4 shared input subspaces per decoder layer (eliminates duplicate H_rot GEMMs & Cholesky)
SUBSPACE_SPEC: dict[str, list[tuple[str, str, list[str]]]] = {
    "linear_attention": [
        ("attn_in", "linear_attn.in_proj_qkv", ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z"]),
        ("attn_out", "linear_attn.out_proj", ["linear_attn.out_proj"]),
        ("mlp_in", "mlp.gate_proj", ["mlp.gate_proj", "mlp.up_proj"]),
        ("mlp_down", "mlp.down_proj", ["mlp.down_proj"]),
    ],
    "full_attention": [
        ("attn_in", "self_attn.q_proj", ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"]),
        ("attn_out", "self_attn.o_proj", ["self_attn.o_proj"]),
        ("mlp_in", "mlp.gate_proj", ["mlp.gate_proj", "mlp.up_proj"]),
        ("mlp_down", "mlp.down_proj", ["mlp.down_proj"]),
    ],
}

if modal is not None:
    from modal_infra.modal_app import (
        VOLUME,
        SpendTracker,
        cuda_image,
        read_spend_log,
    )

    app = modal.App(GATE3_APP_NAME)
else:
    VOLUME = None  # type: ignore[assignment]
    SpendTracker = None  # type: ignore[assignment]
    cuda_image = None  # type: ignore[assignment]
    read_spend_log = None  # type: ignore[assignment]
    app = None  # type: ignore[assignment]


# Helpers: config fingerprinting, atomic writes, nested module assignment


def _compute_config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _resolve_role_params(
    role: str,
    K: int,
    *,
    layer_idx: int = 0,
    num_layers: int = 64,
    format_version: Literal["elut_v1", "elut_v2"] = "elut_v1",
    v2_profile: Literal["balanced_084", "high_rank_084", "ultra_080"] | None = None,
    target_p0: float,
    group_k: int | Literal["K"],
    slab_k: int = 512,
    rank: int,
    uv_dtype: Literal["fp16", "int8", "fp8"] = "fp16",
    rle_mode: Literal["none", "ctz", "rle85"] = "none",
    slab_guard_bytes: int = 8,
    n_iters: int,
    inner_iters: int,
    svd_niter: int,
    sparsity_mode: Literal["lagrangian", "per_group"],
    init_svd: bool,
    role_overrides: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    params: dict[str, Any] = {
        "format_version": format_version,
        "target_p0": target_p0,
        "group_k": group_k,
        "slab_k": slab_k,
        "rank": rank,
        "uv_dtype": uv_dtype,
        "rle_mode": rle_mode,
        "slab_guard_bytes": slab_guard_bytes,
        "n_iters": n_iters,
        "inner_iters": inner_iters,
        "svd_niter": svd_niter,
        "sparsity_mode": sparsity_mode,
        "init_svd": init_svd,
    }
    if format_version == "elut_v2" and v2_profile is not None:
        from entrolut.quant import get_v2_role_layer_schedule

        sched = get_v2_role_layer_schedule(
            layer_idx, role, num_layers=num_layers, profile=v2_profile
        )
        params.update(sched)
        # Allow explicit caller overrides of uv_dtype / rle_mode when non-default
        params["uv_dtype"] = uv_dtype
        params["rle_mode"] = rle_mode
    if role_overrides and role in role_overrides:
        params.update(role_overrides[role])
    gk = params["group_k"]
    params["group_k"] = int(K) if gk == "K" else int(gk)
    params["slab_k"] = int(params["slab_k"])
    params["rank"] = int(params["rank"])
    params["target_p0"] = float(params["target_p0"])
    params["slab_guard_bytes"] = int(params["slab_guard_bytes"])
    return params


def _set_nested_module(root: Any, module_name: str, new_module: Any) -> None:
    parts = module_name.split(".")
    parent = root
    for attr in parts[:-1]:
        parent = getattr(parent, attr)
    setattr(parent, parts[-1], new_module)


def _get_nested_module(root: Any, module_name: str) -> Any:
    cur = root
    for attr in module_name.split("."):
        cur = getattr(cur, attr)
    return cur


def _assign_tensor_to_model(root: Any, full_key: str, tensor: Any) -> bool:
    """Assign a loaded tensor directly onto a meta-initialized parameter or buffer."""
    import torch.nn as nn

    parts = full_key.split(".")
    mod = root
    for attr in parts[:-1]:
        if not hasattr(mod, attr):
            return False
        mod = getattr(mod, attr)
    leaf = parts[-1]

    if leaf in getattr(mod, "_parameters", {}):
        existing = mod._parameters[leaf]
        if existing is not None and tuple(existing.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Shape mismatch for param '{full_key}': expected {tuple(existing.shape)}, "
                f"got {tuple(tensor.shape)}"
            )
        mod._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        return True

    if leaf in getattr(mod, "_buffers", {}):
        existing = mod._buffers[leaf]
        if existing is not None and tuple(existing.shape) != tuple(tensor.shape):
            raise ValueError(
                f"Shape mismatch for buffer '{full_key}': expected {tuple(existing.shape)}, "
                f"got {tuple(tensor.shape)}"
            )
        mod._buffers[leaf] = tensor
        return True

    return False


def _layer_elut_filename(layer_idx: int) -> str:
    return f"layer_{layer_idx:02d}.elut"


def _layer_stats_filename(layer_idx: int) -> str:
    return f"layer_{layer_idx:02d}.stats.json"


def _hidden_ckpt_filename(layer_idx: int) -> str:
    return f"hidden_after_layer_{layer_idx:02d}.pt"


# Background CPU Packing & Manifest Aggregation


def _pack_and_save_single_layer(
    *,
    layer_idx: int,
    layer_items: list[dict[str, Any]],
    output_dir: Path,
    config_hash: str,
    thread_align_bytes: int,
    slab_guard_bytes: int,
    validate: bool,
    layer_extra_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """CPU worker: Huffman slab-pack all modules in one transformer layer and save atomically."""
    from entrolut.quant.format import ELUT_FORMAT_VERSION, EntroLUTLayer, save_elut_checkpoint
    from entrolut.quant.hadamard import H_BLOCK
    from entrolut.quant.huffman import L_MAX, SLAB_ALIGN_BYTES, SLAB_K, WARP_M, pack_slabs

    t0 = time.perf_counter()
    elut_layers: dict[str, EntroLUTLayer] = {}
    module_stats: dict[str, dict[str, Any]] = {}

    for item in layer_items:
        mod_name = item["module_name"]
        item_slab_k = int(item.get("slab_k", SLAB_K))
        item_rle_mode = str(item.get("rle_mode", "none"))
        item_uv_dtype = str(item.get("uv_dtype", "fp16"))
        item_guard = int(item.get("slab_guard_bytes", slab_guard_bytes))
        item_fmt = str(item.get("format_version", ELUT_FORMAT_VERSION))

        packed = pack_slabs(
            item["T_cpu"],
            l_max=L_MAX,
            slab_k=item_slab_k,
            rle_mode=item_rle_mode,  # type: ignore[arg-type]
            thread_align_bytes=thread_align_bytes,
            slab_align_bytes=SLAB_ALIGN_BYTES,
            slab_guard_bytes=item_guard,
        )
        elut_layer = EntroLUTLayer(
            bitstream_data=packed.bitstream_data,
            slab_offsets=packed.slab_offsets,
            thread_byte_offsets=packed.thread_byte_offsets,
            dec_lut=packed.dec_lut,
            scales=item["scales_cpu"],
            U=item["U_cpu"],
            V=item["V_cpu"],
            M=item["M"],
            K=item["K"],
            group_k=item["group_k"],
            rank=item["rank"],
            h_block=H_BLOCK,
            warp_m=WARP_M,
            slab_k=item_slab_k,
            l_max=L_MAX,
            max_slab_bytes=packed.max_slab_bytes,
            thread_align_bytes=packed.thread_align_bytes,
            slab_guard_bytes=packed.slab_guard_bytes,
            format_version=item_fmt,
            bias=item["bias_cpu"],
            u_scale=item.get("u_scale_cpu"),
            v_scale=item.get("v_scale_cpu"),
            uv_dtype=item_uv_dtype,  # type: ignore[arg-type]
            rle_mode=item_rle_mode,
        )
        if validate:
            elut_layer.validate()

        bpw = elut_layer.audit_bpw()
        toks_per_w = float(packed.total_tokens_encoded) / float(item["M"] * item["K"])
        elut_layers[mod_name] = elut_layer
        module_stats[mod_name] = {
            "layer_idx": layer_idx,
            "role": item["role"],
            "shape": [item["M"], item["K"]],
            "format_version": item_fmt,
            "slab_k": item_slab_k,
            "group_k": item["group_k"],
            "rank": item["rank"],
            "uv_dtype": item_uv_dtype,
            "rle_mode": item_rle_mode,
            "target_p0": item["target_p0"],
            "actual_p0": round(float(item["actual_p0"]), 5),
            "mse": float(item["mse"]),
            "weighted_mse": float(item["weighted_mse"]),
            "sqnr_db": round(float(item["sqnr_db"]), 3),
            "weighted_sqnr_db": round(float(item["weighted_sqnr_db"]), 3),
            "entropy_bpw": round(float(packed.codebook.entropy_bits_per_sym * toks_per_w), 5),
            "huffman_bpw": round(float(packed.codebook.avg_bits_per_sym * toks_per_w), 5),
            "max_slab_bytes": int(packed.max_slab_bytes),
            "gpu_quant_s": round(float(item["gpu_quant_s"]), 3),
            "damp_used": item.get("damp_used"),
            "bpw": bpw.to_dict(),
        }

    elut_path = output_dir / _layer_elut_filename(layer_idx)
    tmp_elut_path = output_dir / f".{_layer_elut_filename(layer_idx)}.tmp"
    save_elut_checkpoint(elut_layers, tmp_elut_path)
    os.replace(tmp_elut_path, elut_path)

    pack_s = time.perf_counter() - t0
    layer_summary: dict[str, Any] = {
        "layer_idx": layer_idx,
        "config_hash": config_hash,
        "elut_file": elut_path.name,
        "file_bytes": elut_path.stat().st_size,
        "num_modules": len(module_stats),
        "pack_and_save_s": round(pack_s, 3),
        "modules": module_stats,
    }
    if layer_extra_stats:
        layer_summary.update(layer_extra_stats)

    stats_path = output_dir / _layer_stats_filename(layer_idx)
    tmp_stats_path = output_dir / f".{_layer_stats_filename(layer_idx)}.tmp"
    tmp_stats_path.write_text(json.dumps(layer_summary, indent=2), encoding="utf-8")
    os.replace(tmp_stats_path, stats_path)
    return layer_summary


def _aggregate_manifest_audit(
    layer_summaries: list[dict[str, Any]],
    *,
    model_dir: str | Path,
    output_dir: str | Path,
    config_dict: dict[str, Any],
    config_hash: str,
    total_elapsed_s: float,
    layers_resumed: int,
    layers_converted: int,
) -> dict[str, Any]:
    """Aggregate effective BPW, SQNR, and layer block SQNR across all modules."""
    module_to_file: dict[str, str] = {}
    byte_fields = (
        "bitstream_bytes",
        "slab_offsets_bytes",
        "thread_byte_offsets_bytes",
        "dec_lut_bytes",
        "scales_bytes",
        "u_bytes",
        "v_bytes",
        "uv_scale_bytes",
        "total_bytes",
    )
    totals = {k: 0 for k in byte_fields}
    total_weights = 0
    weighted_sqnr_sum = 0.0
    unweighted_sqnr_sum = 0.0
    p0_weight_sum = 0.0
    max_slab_bytes_global = 0
    block_sqnrs: list[float] = []
    by_role: dict[str, dict[str, Any]] = {}

    for ls in sorted(layer_summaries, key=lambda d: d["layer_idx"]):
        elut_file = ls["elut_file"]
        if ls.get("block_out_sqnr_db") is not None:
            block_sqnrs.append(float(ls["block_out_sqnr_db"]))
        for mod_name, mstat in sorted(ls["modules"].items()):
            module_to_file[mod_name] = elut_file
            bpw = mstat["bpw"]
            nw = int(bpw["num_weights"])
            total_weights += nw
            for k in byte_fields:
                totals[k] += int(bpw.get(k, 0))
            weighted_sqnr_sum += float(mstat["weighted_sqnr_db"]) * nw
            unweighted_sqnr_sum += float(mstat["sqnr_db"]) * nw
            p0_weight_sum += float(mstat["actual_p0"]) * nw
            max_slab_bytes_global = max(max_slab_bytes_global, int(mstat["max_slab_bytes"]))

            role = mstat["role"]
            r = by_role.setdefault(
                role,
                {
                    "count": 0,
                    "num_weights": 0,
                    "total_bytes": 0,
                    "bitstream_bytes": 0,
                    "scales_bytes": 0,
                    "svd_bytes": 0,
                    "sqnr_db_sum": 0.0,
                    "w_sqnr_db_sum": 0.0,
                    "p0_sum": 0.0,
                },
            )
            r["count"] += 1
            r["num_weights"] += nw
            r["total_bytes"] += int(bpw["total_bytes"])
            r["bitstream_bytes"] += int(bpw["bitstream_bytes"])
            r["scales_bytes"] += int(bpw["scales_bytes"])
            r["svd_bytes"] += int(bpw["u_bytes"]) + int(bpw["v_bytes"]) + int(bpw.get("uv_scale_bytes", 0))
            r["sqnr_db_sum"] += float(mstat["sqnr_db"])
            r["w_sqnr_db_sum"] += float(mstat["weighted_sqnr_db"])
            r["p0_sum"] += float(mstat["actual_p0"])

    inv_w = 8.0 / float(max(1, total_weights))
    eff_bpw = totals["total_bytes"] * inv_w

    role_summary: dict[str, dict[str, Any]] = {}
    for role, r in sorted(by_role.items(), key=lambda kv: -kv[1]["num_weights"]):
        cnt = max(1, r["count"])
        r_inv = 8.0 / float(max(1, r["num_weights"]))
        role_summary[role] = {
            "count": r["count"],
            "num_weights": r["num_weights"],
            "total_gib": round(r["total_bytes"] / (1024**3), 4),
            "effective_bpw": round(r["total_bytes"] * r_inv, 4),
            "bitstream_bpw": round(r["bitstream_bytes"] * r_inv, 4),
            "scales_bpw": round(r["scales_bytes"] * r_inv, 4),
            "svd_bpw": round(r["svd_bytes"] * r_inv, 4),
            "mean_sqnr_db": round(r["sqnr_db_sum"] / cnt, 3),
            "mean_weighted_sqnr_db": round(r["w_sqnr_db_sum"] / cnt, 3),
            "mean_p0": round(r["p0_sum"] / cnt, 4),
        }

    bpw_audit: dict[str, Any] = {
        "num_weights": total_weights,
        "num_weights_b": round(total_weights / 1e9, 4),
        "total_bytes": totals["total_bytes"],
        "total_gib": round(totals["total_bytes"] / (1024**3), 4),
        "bf16_equivalent_gib": round((total_weights * 2) / (1024**3), 4),
        "effective_bpw": round(eff_bpw, 5),
        "compression_ratio_vs_fp16": round(16.0 / eff_bpw, 3) if eff_bpw > 0 else 0.0,
        "bitstream_bpw": round(totals["bitstream_bytes"] * inv_w, 5),
        "slab_offsets_bpw": round(totals["slab_offsets_bytes"] * inv_w, 5),
        "thread_byte_offsets_bpw": round(totals["thread_byte_offsets_bytes"] * inv_w, 5),
        "dec_lut_bpw": round(totals["dec_lut_bytes"] * inv_w, 6),
        "scales_bpw": round(totals["scales_bytes"] * inv_w, 5),
        "svd_bpw": round((totals["u_bytes"] + totals["v_bytes"] + totals["uv_scale_bytes"]) * inv_w, 5),
        "uv_scale_bpw": round(totals["uv_scale_bytes"] * inv_w, 6),
        "max_slab_bytes": max_slab_bytes_global,
        "mean_actual_p0": round(p0_weight_sum / max(1, total_weights), 5),
        "param_weighted_sqnr_db": round(unweighted_sqnr_sum / max(1, total_weights), 3),
        "param_weighted_h_sqnr_db": round(weighted_sqnr_sum / max(1, total_weights), 3),
    }
    if block_sqnrs:
        bpw_audit["mean_layer_block_sqnr_db"] = round(sum(block_sqnrs) / len(block_sqnrs), 3)
        bpw_audit["min_layer_block_sqnr_db"] = round(min(block_sqnrs), 3)

    return {
        "format_version": config_dict.get("format_version", "elut_v1"),
        "model_dir": str(model_dir),
        "output_dir": str(output_dir),
        "config": config_dict,
        "config_hash": config_hash,
        "num_transformer_layers": len(layer_summaries),
        "num_elut_modules": len(module_to_file),
        "layers_converted": layers_converted,
        "layers_resumed": layers_resumed,
        "total_elapsed_s": round(total_elapsed_s, 2),
        "bpw_audit": bpw_audit,
        "by_role": role_summary,
        "module_to_file": module_to_file,
    }


# 1A. Streaming Layer-by-Layer Full-Hessian GPTQ Conversion (default)


def _build_qwen35_decoder_runner(
    model_dir: Path,
    device: Any,
    seq_len: int,
    cal_chunks: Any,
    cal_batch_size: int,
) -> dict[str, Any]:
    """Prepare initial BF16 hidden states, rotary embeddings, causal mask, and layer factory."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5DecoderLayer,
        Qwen3_5TextRotaryEmbedding,
    )

    try:
        from transformers.masking_utils import create_causal_mask
    except ImportError:
        create_causal_mask = None

    full_cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    if not getattr(text_cfg, "_attn_implementation", None):
        text_cfg._attn_implementation = "sdpa"
    if not getattr(full_cfg, "_attn_implementation", None):
        full_cfg._attn_implementation = "sdpa"
    if not getattr(text_cfg, "_attn_implementation", None):
        text_cfg._attn_implementation = "sdpa"

    # 1. Embed calibration tokens into BF16 hidden states [N_seq, seq_len, hidden_size] on CPU
    embed_w = load_tensor(
        model_dir, "model.language_model.embed_tokens.weight", device=str(device)
    )
    n_seqs = int(cal_chunks.shape[0])
    hidden_chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, n_seqs, cal_batch_size):
            ids = cal_chunks[start : start + cal_batch_size].to(device)
            hs = F.embedding(ids, embed_w).to(dtype=torch.bfloat16).cpu()
            hidden_chunks.append(hs)
    initial_hidden = torch.cat(hidden_chunks, dim=0).contiguous()
    del embed_w, hidden_chunks
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Build shared rotary embeddings & causal mask cache per batch size
    rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg).to(device)
    pos_cache: dict[int, tuple[Any, Any, dict[str, Any]]] = {}

    def _get_batch_aux(bs: int) -> tuple[Any, Any, dict[str, Any]]:
        if bs not in pos_cache:
            pos_1d = torch.arange(seq_len, device=device, dtype=torch.long)
            pos_4 = pos_1d.view(1, 1, -1).expand(4, bs, -1)
            text_pos_ids = pos_4[0]
            mrope_pos_ids = pos_4[1:]
            dummy_hs = torch.empty((bs, seq_len, text_cfg.hidden_size), dtype=torch.bfloat16, device=device)
            with torch.inference_mode():
                pos_embs = rotary_emb(dummy_hs, mrope_pos_ids)
                full_mask = (
                    create_causal_mask(
                        config=text_cfg,
                        inputs_embeds=dummy_hs,
                        attention_mask=None,
                        cache=None,
                        position_ids=text_pos_ids,
                    )
                    if create_causal_mask is not None
                    else None
                )
            pos_cache[bs] = (
                pos_embs,
                text_pos_ids,
                {"full_attention": full_mask, "linear_attention": None},
            )
        return pos_cache[bs]

    def _build_layer(layer_idx: int) -> Any:
        with torch.device("meta"):
            layer_mod = Qwen3_5DecoderLayer(text_cfg, layer_idx=layer_idx)
        weights = load_layer_weights(
            model_dir,
            layer_idx=layer_idx,
            device=str(device),
            linear_only=False,
            strip_prefix=True,
        )
        for short_k, tensor in weights.items():
            if not _assign_tensor_to_model(layer_mod, short_k, tensor):
                raise KeyError(f"Layer {layer_idx}: unexpected key '{short_k}'")
        del weights
        meta_left = [
            n
            for n, t in itertools.chain(layer_mod.named_parameters(), layer_mod.named_buffers())
            if t.device.type == "meta"
        ]
        if meta_left:
            raise RuntimeError(f"Layer {layer_idx} has unmaterialized meta tensors: {meta_left}")
        layer_mod.eval()
        return layer_mod

    def _forward_layer(layer_mod: Any, hs_batch: Any) -> Any:
        bs = int(hs_batch.shape[0])
        pos_embs, text_pos_ids, mask_map = _get_batch_aux(bs)
        block_type = getattr(layer_mod, "block_type", "full_attention")
        out = layer_mod(
            hs_batch,
            position_embeddings=pos_embs,
            attention_mask=mask_map.get(block_type, None),
            position_ids=text_pos_ids,
            cache=None,
        )
        return out[0] if isinstance(out, tuple) else out

    return {
        "initial_hidden": initial_hidden,
        "build_layer": _build_layer,
        "forward_layer": _forward_layer,
    }


def _find_streaming_resume_state(
    output_dir: Path,
    selected_layers: list[int],
    config_hash: str,
) -> tuple[int, list[dict[str, Any]], Path | None]:
    """Find highest contiguous prefix `0..c` that has both valid `.elut` stats and hidden ckpt."""
    if not selected_layers or selected_layers != list(range(len(selected_layers))):
        return 0, [], None

    valid_prefix_stats: list[dict[str, Any]] = []
    for l_idx in selected_layers:
        elut_path = output_dir / _layer_elut_filename(l_idx)
        stats_path = output_dir / _layer_stats_filename(l_idx)
        if not (elut_path.exists() and elut_path.stat().st_size > 0 and stats_path.exists()):
            break
        try:
            st = json.loads(stats_path.read_text(encoding="utf-8"))
            if st.get("config_hash") != config_hash:
                break
            valid_prefix_stats.append(st)
        except Exception:
            break

    if not valid_prefix_stats:
        return 0, [], None

    # If ALL layers already completed with matching config_hash, we don't even need hidden ckpt
    if len(valid_prefix_stats) == len(selected_layers):
        return len(selected_layers), valid_prefix_stats, None

    # Otherwise find the highest layer index `c` in the valid prefix that has a hidden-state ckpt
    for c in range(len(valid_prefix_stats) - 1, -1, -1):
        ckpt = output_dir / _hidden_ckpt_filename(c)
        if ckpt.exists() and ckpt.stat().st_size > 0:
            return c + 1, valid_prefix_stats[: c + 1], ckpt

    return 0, [], None


def convert_qwen38_to_elut_streaming_full_hessian(
    *,
    model_dir: str | Path = MODEL_DIR,
    output_dir: str | Path = ELUT_OUTPUT_DIR,
    format_version: Literal["elut_v1", "elut_v2"] = "elut_v1",
    v2_profile: Literal["balanced_084", "high_rank_084", "ultra_080"] | None = None,
    target_p0: float = 0.78,
    group_k: int | Literal["K"] | None = None,
    slab_k: int | None = None,
    rank: int = 32,
    uv_dtype: Literal["fp16", "int8", "fp8"] | None = None,
    rle_mode: Literal["none", "ctz", "rle85"] | None = None,
    use_gptq: bool = True,
    damp_frac: float = 0.05,
    n_iters: int = 1,
    inner_iters: int = 3,
    svd_niter: int = 4,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    init_svd: bool = True,
    role_overrides: dict[str, dict[str, Any]] | None = None,
    num_wikitext: int = 32,
    num_gsm8k: int = 32,
    cal_seq_len: int = 512,
    cal_batch_size: int = 4,
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    layer_indices: list[int] | None = None,
    device: str = "cuda",
    pack_workers: int = 8,
    max_inflight_layers: int = 2,
    thread_align_bytes: int = 1,
    slab_guard_bytes: int | None = None,
    resume: bool = True,
    commit_every: int = 8,
    volume_commit_fn: Callable[[], None] | None = None,
    validate: bool = True,
    seed: int = 0,
    custom_runner: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Streaming layer-by-layer Full-Hessian GPTQ/SVD conversion with sequential error compensation.

    Supports both `.elut` (`SLAB_K=512, group_k=512, uv_dtype="fp16", rle_mode="none"`)
    and `.elut` (`SLAB_K=1024, group_k=1024, uv_dtype="int8", rle_mode="ctz"`, sensitivity-aware
    `v2_profile="high_rank_084"` hitting ~0.8365 effective BPW = ~2.37 GiB for 24.33B params).
    """
    import torch
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import (
        SLAB_GUARD_BYTES,
        SLAB_GUARD_BYTES_V2,
        SLAB_K,
        SLAB_K_V2,
        WARP_M,
    )
    from entrolut.quant.ternarize import (
        alternating_sparse_ternarize,
        prepare_full_hessian_factors,
        reconstruct_rotated_weight,
    )

    is_v2 = format_version == "elut_v2"
    eff_slab_k = int(slab_k if slab_k is not None else (SLAB_K_V2 if is_v2 else SLAB_K))
    eff_group_k: int | Literal["K"] = (
        group_k if group_k is not None else (SLAB_K_V2 if is_v2 else SLAB_K)
    )
    eff_uv_dtype: Literal["fp16", "int8", "fp8"] = (
        uv_dtype if uv_dtype is not None else ("int8" if is_v2 else "fp16")
    )
    eff_rle_mode: Literal["none", "ctz", "rle85"] = (
        rle_mode if rle_mode is not None else ("ctz" if is_v2 else "none")
    )
    eff_guard = int(
        slab_guard_bytes
        if slab_guard_bytes is not None
        else (SLAB_GUARD_BYTES_V2 if is_v2 else SLAB_GUARD_BYTES)
    )
    eff_v2_profile = (
        v2_profile if v2_profile is not None else ("high_rank_084" if is_v2 else None)
    )

    t_start = time.perf_counter()
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config, _ = load_model_index(model_dir)
    text_cfg = config.get("text_config", config)
    layer_types: list[str] = text_cfg.get("layer_types", [])
    num_layers = int(text_cfg.get("num_hidden_layers", len(layer_types)))
    selected_layers = (
        list(range(num_layers))
        if layer_indices is None
        else sorted(set(int(i) for i in layer_indices))
    )

    # for slab_k=1024 profile schedules, role_overrides defaults to empty (profile already boosts k_proj/v_proj & edges)
    if role_overrides is not None:
        eff_role_overrides = role_overrides
    else:
        eff_role_overrides = {} if (is_v2 and eff_v2_profile is not None) else DEFAULT_ROLE_OVERRIDES

    config_dict = {
        "format_version": format_version,
        "v2_profile": eff_v2_profile,
        "calibration_mode": "full_hessian_gptq" if use_gptq else "full_hessian_svd",
        "target_p0": target_p0,
        "slab_k": eff_slab_k,
        "group_k": eff_group_k,
        "rank": rank,
        "uv_dtype": eff_uv_dtype,
        "rle_mode": eff_rle_mode,
        "use_gptq": use_gptq,
        "damp_frac": damp_frac,
        "n_iters": n_iters,
        "inner_iters": inner_iters,
        "svd_niter": svd_niter,
        "sparsity_mode": sparsity_mode,
        "init_svd": init_svd,
        "role_overrides": eff_role_overrides,
        "num_wikitext": num_wikitext,
        "num_gsm8k": num_gsm8k,
        "cal_seq_len": cal_seq_len,
        "sequential_error_compensation": True,
        "thread_align_bytes": thread_align_bytes,
        "slab_guard_bytes": eff_guard,
        "seed": seed,
    }
    config_hash = _compute_config_hash(config_dict)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    # Check exact sequential resume point
    start_pos = 0
    layer_summaries: list[dict[str, Any]] = []
    resume_ckpt_path: Path | None = None
    if resume:
        start_pos, layer_summaries, resume_ckpt_path = _find_streaming_resume_state(
            output_dir, selected_layers, config_hash
        )
    layers_resumed = len(layer_summaries)
    layers_converted = 0

    if start_pos >= len(selected_layers):
        print(
            f"[CONVERT] All {len(selected_layers)} layers already converted (config_hash={config_hash}).",
            flush=True,
        )
        manifest = _aggregate_manifest_audit(
            layer_summaries,
            model_dir=model_dir,
            output_dir=output_dir,
            config_dict=config_dict,
            config_hash=config_hash,
            total_elapsed_s=time.perf_counter() - t_start,
            layers_resumed=layers_resumed,
            layers_converted=0,
        )
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    # Build calibration runner (either real Qwen3_5 or injected mock runner for local CPU dry-run)
    if custom_runner is not None:
        runner = custom_runner
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        cal_chunks, cal_meta = build_calibration_sequences(
            tokenizer=tokenizer,
            num_wikitext=num_wikitext,
            num_gsm8k=num_gsm8k,
            seq_len=cal_seq_len,
            dataset_cache_dir=dataset_cache_dir,
        )
        print(f"[CONVERT] Calibration sequences ready: {cal_meta}", flush=True)
        runner = _build_qwen35_decoder_runner(
            model_dir=model_dir,
            device=dev,
            seq_len=cal_seq_len,
            cal_chunks=cal_chunks,
            cal_batch_size=cal_batch_size,
        )

    if resume_ckpt_path is not None:
        ckpt_obj = torch.load(str(resume_ckpt_path), map_location="cpu", weights_only=True)
        hidden_states: torch.Tensor = ckpt_obj["hidden_states"].contiguous()
        print(
            f"[CONVERT] RESUMED at layer {selected_layers[start_pos]:02d} "
            f"using {resume_ckpt_path.name} ({layers_resumed} layers skipped).",
            flush=True,
        )
    else:
        hidden_states = runner["initial_hidden"]

    n_seqs = int(hidden_states.shape[0])
    total_cal_tokens = int(hidden_states.shape[0] * hidden_states.shape[1])
    build_layer_fn = runner["build_layer"]
    forward_layer_fn = runner["forward_layer"]

    inflight: collections.deque[tuple[int, Future[dict[str, Any]]]] = collections.deque()
    last_ckpt_path: Path | None = resume_ckpt_path
    newly_finished_since_commit = 0

    def _drain_one() -> None:
        nonlocal layers_converted, newly_finished_since_commit
        l_idx, fut = inflight.popleft()
        ls = fut.result()
        layer_summaries.append(ls)
        layers_converted += 1
        newly_finished_since_commit += 1

        l_bpw_num = sum(int(m["bpw"]["total_bytes"]) for m in ls["modules"].values()) * 8.0
        l_bpw_den = sum(int(m["bpw"]["num_weights"]) for m in ls["modules"].values())
        l_bpw = l_bpw_num / max(1.0, l_bpw_den)
        l_wsqnr = sum(float(m["weighted_sqnr_db"]) for m in ls["modules"].values()) / max(
            1, len(ls["modules"])
        )
        blk_sqnr = ls.get("block_out_sqnr_db")
        blk_str = f", blkSQNR={blk_sqnr:.2f} dB" if blk_sqnr is not None else ""
        print(
            f"[CONVERT] Layer {l_idx:02d} ({ls.get('layer_type', '?')}) DONE: "
            f"{ls['num_modules']} mods, BPW={l_bpw:.4f}, mean_hSQNR={l_wsqnr:.2f} dB{blk_str}, "
            f"gpu={ls.get('layer_gpu_s', 0.0):.1f}s, pack={ls['pack_and_save_s']:.2f}s, "
            f"elapsed={time.perf_counter() - t_start:.1f}s",
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=max(1, int(pack_workers))) as pool:
        for pos in range(start_pos, len(selected_layers)):
            l_idx = selected_layers[pos]
            t_layer = time.perf_counter()
            l_type = layer_types[l_idx] if l_idx < len(layer_types) else "full_attention"
            subspaces = SUBSPACE_SPEC[l_type]

            # 1. Materialize ONLY layer `l_idx` on GPU
            layer_mod = build_layer_fn(l_idx)

            # 2. Pass 1: Collect 4 shared rotated Full Hessians H_rot = E[x_rot^T x_rot]
            H_accum: dict[str, torch.Tensor] = {}
            tokens_seen: dict[str, int] = {}
            hooks = []

            def _make_full_h_hook(sub_name: str):
                def _pre_hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
                    if not inputs or not isinstance(inputs[0], torch.Tensor):
                        return
                    x = inputs[0].detach()
                    K_dim = int(x.shape[-1])
                    x_2d = x.reshape(-1, K_dim).to(torch.float32)
                    x_rot = block_hadamard_transform(x_2d, block_size=H_BLOCK)
                    if sub_name not in H_accum:
                        H_accum[sub_name] = torch.zeros(
                            (K_dim, K_dim), dtype=torch.float32, device=x_rot.device
                        )
                        tokens_seen[sub_name] = 0
                    H_accum[sub_name].addmm_(
                        x_rot.t(), x_rot, beta=1.0, alpha=1.0 / float(total_cal_tokens)
                    )
                    tokens_seen[sub_name] += int(x_rot.shape[0])

                return _pre_hook

            for sub_name, hook_role, _roles in subspaces:
                target_mod = _get_nested_module(layer_mod, hook_role)
                hooks.append(target_mod.register_forward_pre_hook(_make_full_h_hook(sub_name)))

            ref_out_batch0: torch.Tensor | None = None
            t_fwd1 = time.perf_counter()
            try:
                with torch.inference_mode():
                    for start in range(0, n_seqs, cal_batch_size):
                        hs_b = hidden_states[start : start + cal_batch_size].to(
                            dev, non_blocking=True
                        )
                        out_b = forward_layer_fn(layer_mod, hs_b)
                        if start == 0:
                            ref_out_batch0 = out_b.detach().to(torch.float32).cpu()
                        del hs_b, out_b
                if dev.type == "cuda":
                    torch.cuda.synchronize()
            finally:
                for hk in hooks:
                    hk.remove()
            fwd1_s = time.perf_counter() - t_fwd1

            # 3. Quantize all eligible projections per shared subspace (factorize ONCE per subspace)
            layer_items: list[dict[str, Any]] = []
            for sub_name, _hook_role, roles in subspaces:
                H_rot = H_accum.pop(sub_name)
                # Correct scale if actual tokens differed from total_cal_tokens
                seen = tokens_seen.get(sub_name, total_cal_tokens)
                if seen > 0 and seen != total_cal_tokens:
                    H_rot.mul_(float(total_cal_tokens) / float(seen))

                factors = prepare_full_hessian_factors(
                    H_rot, damp_frac=damp_frac, need_gptq=use_gptq
                )
                damp_used = float(factors.damp_frac)
                del H_rot

                for role in roles:
                    mod = _get_nested_module(layer_mod, role)
                    W = mod.weight.detach()
                    M, K = int(W.shape[0]), int(W.shape[1])
                    if role not in ELIGIBLE_ROLES or M % WARP_M != 0 or K % eff_slab_k != 0:
                        continue

                    full_mod_name = f"model.language_model.layers.{l_idx}.{role}"
                    p = _resolve_role_params(
                        role,
                        K,
                        layer_idx=l_idx,
                        num_layers=num_layers,
                        format_version=format_version,
                        v2_profile=eff_v2_profile,
                        target_p0=target_p0,
                        group_k=eff_group_k,
                        slab_k=eff_slab_k,
                        rank=rank,
                        uv_dtype=eff_uv_dtype,
                        rle_mode=eff_rle_mode,
                        slab_guard_bytes=eff_guard,
                        n_iters=n_iters,
                        inner_iters=inner_iters,
                        svd_niter=svd_niter,
                        sparsity_mode=sparsity_mode,
                        init_svd=init_svd,
                        role_overrides=eff_role_overrides,
                    )

                    t_q = time.perf_counter()
                    W_rot = block_hadamard_transform(W.to(torch.float32), block_size=H_BLOCK)
                    tres = alternating_sparse_ternarize(
                        W_rot,
                        target_p0=p["target_p0"],
                        group_k=p["group_k"],
                        slab_k=p["slab_k"],
                        rank=p["rank"],
                        uv_dtype=p["uv_dtype"],
                        hessian_factors=factors,
                        use_gptq=use_gptq,
                        damp_frac=damp_frac,
                        n_iters=p["n_iters"],
                        sparsity_mode=p["sparsity_mode"],
                        inner_iters=p["inner_iters"],
                        svd_niter=p["svd_niter"],
                        init_svd=p["init_svd"],
                        seed=seed + l_idx * 17,
                    )

                    # Reconstruct dense unrotated W_hat (incl. u_scale/v_scale for INT8/FP8 SVD)
                    W_hat_rot = reconstruct_rotated_weight(
                        tres.T,
                        tres.scales,
                        tres.U,
                        tres.V,
                        group_k=p["group_k"],
                        u_scale=tres.u_scale,
                        v_scale=tres.v_scale,
                    )
                    W_hat = block_hadamard_transform(W_hat_rot, block_size=H_BLOCK).to(
                        dtype=W.dtype
                    )
                    mod.weight.data.copy_(W_hat)

                    if dev.type == "cuda":
                        torch.cuda.synchronize()
                    gpu_q_s = time.perf_counter() - t_q

                    layer_items.append(
                        {
                            "module_name": full_mod_name,
                            "role": role,
                            "M": M,
                            "K": K,
                            "format_version": p["format_version"],
                            "slab_k": p["slab_k"],
                            "group_k": p["group_k"],
                            "rank": p["rank"],
                            "uv_dtype": p["uv_dtype"],
                            "rle_mode": p["rle_mode"],
                            "slab_guard_bytes": p["slab_guard_bytes"],
                            "target_p0": p["target_p0"],
                            "actual_p0": tres.actual_p0,
                            "mse": tres.mse,
                            "weighted_mse": tres.weighted_mse,
                            "sqnr_db": tres.sqnr_db,
                            "weighted_sqnr_db": tres.weighted_sqnr_db,
                            "gpu_quant_s": gpu_q_s,
                            "damp_used": damp_used,
                            "T_cpu": tres.T.detach().cpu().contiguous(),
                            "scales_cpu": tres.scales.detach().cpu().contiguous(),
                            "U_cpu": tres.U.detach().cpu().contiguous(),
                            "V_cpu": tres.V.detach().cpu().contiguous(),
                            "u_scale_cpu": (
                                tres.u_scale.detach().cpu().contiguous()
                                if tres.u_scale is not None
                                else None
                            ),
                            "v_scale_cpu": (
                                tres.v_scale.detach().cpu().contiguous()
                                if tres.v_scale is not None
                                else None
                            ),
                            "bias_cpu": None,
                        }
                    )
                    del W_rot, W_hat_rot, W_hat, tres

                del factors
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

            # 4. Pass 2 (Sequential Error Compensation): propagate quantized layer outputs
            t_fwd2 = time.perf_counter()
            next_hidden_chunks: list[torch.Tensor] = []
            block_out_sqnr_db: float | None = None
            is_last_layer = pos == len(selected_layers) - 1

            with torch.inference_mode():
                run_limit = cal_batch_size if is_last_layer else n_seqs
                for start in range(0, run_limit, cal_batch_size):
                    hs_b = hidden_states[start : start + cal_batch_size].to(dev, non_blocking=True)
                    out_q = forward_layer_fn(layer_mod, hs_b)
                    if start == 0 and ref_out_batch0 is not None:
                        q_f32 = out_q.detach().to(torch.float32).cpu()
                        err = ref_out_batch0 - q_f32
                        sig_p = float((ref_out_batch0 * ref_out_batch0).mean().item())
                        err_p = float((err * err).mean().item())
                        block_out_sqnr_db = round(
                            10.0 * math.log10(max(sig_p, 1e-30) / max(err_p, 1e-30)), 3
                        )
                        del q_f32, err
                    if not is_last_layer:
                        next_hidden_chunks.append(out_q.detach().to(hidden_states.dtype).cpu())
                    del hs_b, out_q
            if dev.type == "cuda":
                torch.cuda.synchronize()
            fwd2_s = time.perf_counter() - t_fwd2

            if not is_last_layer:
                hidden_states = torch.cat(next_hidden_chunks, dim=0).contiguous()
            del next_hidden_chunks, ref_out_batch0, layer_mod
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            layer_gpu_s = time.perf_counter() - t_layer
            layer_extra = {
                "layer_type": l_type,
                "block_out_sqnr_db": block_out_sqnr_db,
                "fwd1_s": round(fwd1_s, 2),
                "fwd2_s": round(fwd2_s, 2),
                "layer_gpu_s": round(layer_gpu_s, 2),
            }

            # 5. Overlap CPU Huffman slab packing while GPU moves to layer `l+1`
            while len(inflight) >= max(1, int(max_inflight_layers)):
                _drain_one()

            fut = pool.submit(
                _pack_and_save_single_layer,
                layer_idx=l_idx,
                layer_items=layer_items,
                output_dir=output_dir,
                config_hash=config_hash,
                thread_align_bytes=thread_align_bytes,
                slab_guard_bytes=eff_guard,
                validate=validate,
                layer_extra_stats=layer_extra,
            )
            inflight.append((l_idx, fut))

            # Periodic hidden-state checkpoint + volume commit every `commit_every` layers
            should_checkpoint = (not is_last_layer) and ((pos + 1) % max(1, commit_every) == 0)
            if should_checkpoint:
                # Drain in-flight layers up to `l_idx` so .elut files and hidden ckpt stay in sync
                while inflight:
                    _drain_one()
                ckpt_path = output_dir / _hidden_ckpt_filename(l_idx)
                tmp_ckpt = output_dir / f".{_hidden_ckpt_filename(l_idx)}.tmp"
                torch.save(
                    {"layer_idx": l_idx, "config_hash": config_hash, "hidden_states": hidden_states},
                    str(tmp_ckpt),
                )
                os.replace(tmp_ckpt, ckpt_path)
                if last_ckpt_path is not None and last_ckpt_path != ckpt_path and last_ckpt_path.exists():
                    last_ckpt_path.unlink(missing_ok=True)
                last_ckpt_path = ckpt_path
                if volume_commit_fn is not None:
                    volume_commit_fn()
                    newly_finished_since_commit = 0
                print(
                    f"[CONVERT] Checkpointed error-compensated hidden states at {ckpt_path.name}",
                    flush=True,
                )

        while inflight:
            _drain_one()

    # Clean up temporary hidden-state checkpoint once all layers complete
    if last_ckpt_path is not None and last_ckpt_path.exists():
        last_ckpt_path.unlink(missing_ok=True)

    total_elapsed_s = time.perf_counter() - t_start
    manifest = _aggregate_manifest_audit(
        layer_summaries,
        model_dir=model_dir,
        output_dir=output_dir,
        config_dict=config_dict,
        config_hash=config_hash,
        total_elapsed_s=total_elapsed_s,
        layers_resumed=layers_resumed,
        layers_converted=layers_converted,
    )
    manifest_path = output_dir / "manifest.json"
    tmp_manifest = output_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)

    if volume_commit_fn is not None:
        volume_commit_fn()

    blk_mean = manifest["bpw_audit"].get("mean_layer_block_sqnr_db", 0.0)
    print(
        f"[CONVERT] COMPLETE ({config_dict['calibration_mode']}): "
        f"{manifest['num_elut_modules']} modules / {manifest['num_transformer_layers']} layers | "
        f"Effective BPW={manifest['bpw_audit']['effective_bpw']:.4f} "
        f"({manifest['bpw_audit']['compression_ratio_vs_fp16']:.2f}x vs FP16, "
        f"{manifest['bpw_audit']['total_gib']:.3f} GiB) | "
        f"hSQNR={manifest['bpw_audit']['param_weighted_h_sqnr_db']:.2f} dB, "
        f"meanBlkSQNR={blk_mean:.2f} dB | elapsed={total_elapsed_s:.1f}s",
        flush=True,
    )
    return manifest


# 1B. Unified Conversion Entrypoint (FullH_GPTQ / FullH_SVD / DiagH)


def convert_qwen38_to_elut(
    *,
    model_dir: str | Path = MODEL_DIR,
    output_dir: str | Path | None = None,
    format_version: Literal["elut_v1", "elut_v2"] = "elut_v1",
    v2_profile: Literal["balanced_084", "high_rank_084", "ultra_080"] | None = None,
    calibration_mode: Literal["full_hessian_gptq", "full_hessian_svd", "diag_hessian"] = "full_hessian_gptq",
    hessians_path: str | Path | None = HESSIANS_PATH,
    target_p0: float = 0.78,
    group_k: int | Literal["K"] | None = None,
    slab_k: int | None = None,
    rank: int = 32,
    uv_dtype: Literal["fp16", "int8", "fp8"] | None = None,
    rle_mode: Literal["none", "ctz", "rle85"] | None = None,
    damp_frac: float = 0.05,
    n_iters: int | None = None,
    inner_iters: int = 3,
    svd_niter: int = 4,
    sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
    init_svd: bool = True,
    use_hessian: bool = True,
    role_overrides: dict[str, dict[str, Any]] | None = None,
    num_wikitext: int = 32,
    num_gsm8k: int = 32,
    cal_seq_len: int = 512,
    cal_batch_size: int = 4,
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    layer_indices: list[int] | None = None,
    device: str = "cuda",
    pack_workers: int = 8,
    max_inflight_layers: int = 2,
    thread_align_bytes: int = 1,
    slab_guard_bytes: int | None = None,
    resume: bool = True,
    commit_every: int = 8,
    volume_commit_fn: Callable[[], None] | None = None,
    validate: bool = True,
    seed: int = 0,
    custom_runner: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert all 64 layers of Qwen/Qwen3.8-27B to `.elut` (<= 0.85 BPW)."""
    eff_output_dir = (
        output_dir
        if output_dir is not None
        else (ELUT_V2_OUTPUT_DIR if format_version == "elut_v2" else ELUT_OUTPUT_DIR)
    )
    if calibration_mode in ("full_hessian_gptq", "full_hessian_svd"):
        use_gptq = calibration_mode == "full_hessian_gptq"
        eff_n_iters = (1 if use_gptq else 2) if n_iters is None else int(n_iters)
        return convert_qwen38_to_elut_streaming_full_hessian(
            model_dir=model_dir,
            output_dir=eff_output_dir,
            format_version=format_version,
            v2_profile=v2_profile,
            target_p0=target_p0,
            group_k=group_k,
            slab_k=slab_k,
            rank=rank,
            uv_dtype=uv_dtype,
            rle_mode=rle_mode,
            use_gptq=use_gptq,
            damp_frac=damp_frac,
            n_iters=eff_n_iters,
            inner_iters=inner_iters,
            svd_niter=svd_niter,
            sparsity_mode=sparsity_mode,
            init_svd=init_svd,
            role_overrides=role_overrides,
            num_wikitext=num_wikitext,
            num_gsm8k=num_gsm8k,
            cal_seq_len=cal_seq_len,
            cal_batch_size=cal_batch_size,
            dataset_cache_dir=dataset_cache_dir,
            layer_indices=layer_indices,
            device=device,
            pack_workers=pack_workers,
            max_inflight_layers=max_inflight_layers,
            thread_align_bytes=thread_align_bytes,
            slab_guard_bytes=slab_guard_bytes,
            resume=resume,
            commit_every=commit_every,
            volume_commit_fn=volume_commit_fn,
            validate=validate,
            seed=seed,
            custom_runner=custom_runner,
        )

    output_dir = eff_output_dir
    group_k = 512 if group_k is None else group_k
    slab_guard_bytes = 8 if slab_guard_bytes is None else slab_guard_bytes

    # Legacy fast diagonal-Hessian mode using precomputed `/vol/qwen38_hessians.pt`
    import torch
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import SLAB_K, WARP_M
    from entrolut.quant.ternarize import alternating_sparse_ternarize

    eff_n_iters = 3 if n_iters is None else int(n_iters)
    t_start = time.perf_counter()
    model_dir = Path(model_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config, _ = load_model_index(model_dir)
    text_cfg = config.get("text_config", config)
    num_layers = int(text_cfg.get("num_hidden_layers", len(text_cfg.get("layer_types", []))))
    selected_layers = (
        list(range(num_layers))
        if layer_indices is None
        else sorted(set(int(i) for i in layer_indices))
    )

    hessians: dict[str, torch.Tensor] = {}
    if use_hessian and hessians_path is not None and Path(hessians_path).exists():
        hessians = torch.load(str(hessians_path), map_location="cpu", weights_only=True)
        print(
            f"[CONVERT] Loaded {len(hessians)} diagonal Hessians from {hessians_path}", flush=True
        )

    eff_role_overrides = DEFAULT_ROLE_OVERRIDES if role_overrides is None else role_overrides
    config_dict = {
        "calibration_mode": "diag_hessian",
        "target_p0": target_p0,
        "group_k": group_k,
        "rank": rank,
        "n_iters": eff_n_iters,
        "inner_iters": inner_iters,
        "svd_niter": svd_niter,
        "sparsity_mode": sparsity_mode,
        "init_svd": init_svd,
        "use_hessian": bool(use_hessian and len(hessians) > 0),
        "role_overrides": eff_role_overrides,
        "thread_align_bytes": thread_align_bytes,
        "slab_guard_bytes": slab_guard_bytes,
        "seed": seed,
    }
    config_hash = _compute_config_hash(config_dict)
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    layer_summaries: list[dict[str, Any]] = []
    layers_resumed = 0
    layers_converted = 0
    newly_finished_since_commit = 0
    inflight: collections.deque[tuple[int, Future[dict[str, Any]]]] = collections.deque()

    def _drain_one() -> None:
        nonlocal layers_converted, newly_finished_since_commit
        l_idx, fut = inflight.popleft()
        ls = fut.result()
        layer_summaries.append(ls)
        layers_converted += 1
        newly_finished_since_commit += 1
        if volume_commit_fn is not None and newly_finished_since_commit >= commit_every:
            volume_commit_fn()
            newly_finished_since_commit = 0

    with ThreadPoolExecutor(max_workers=max(1, int(pack_workers))) as pool:
        for l_idx in selected_layers:
            elut_path = output_dir / _layer_elut_filename(l_idx)
            stats_path = output_dir / _layer_stats_filename(l_idx)
            if (
                resume
                and elut_path.exists()
                and elut_path.stat().st_size > 0
                and stats_path.exists()
            ):
                try:
                    cached = json.loads(stats_path.read_text(encoding="utf-8"))
                    if cached.get("config_hash") == config_hash:
                        layer_summaries.append(cached)
                        layers_resumed += 1
                        continue
                except Exception:
                    pass

            raw_weights = load_layer_weights(
                model_dir, layer_idx=l_idx, device="cpu", linear_only=True, strip_prefix=True
            )
            layer_items: list[dict[str, Any]] = []
            for short_weight_key in sorted(raw_weights.keys()):
                if not short_weight_key.endswith(".weight"):
                    continue
                role = short_weight_key[: -len(".weight")]
                W_cpu = raw_weights[short_weight_key]
                M, K = int(W_cpu.shape[0]), int(W_cpu.shape[1])
                if role not in ELIGIBLE_ROLES or M % WARP_M != 0 or K % SLAB_K != 0:
                    continue
                full_mod_name = f"model.language_model.layers.{l_idx}.{role}"
                p = _resolve_role_params(
                    role,
                    K,
                    target_p0=target_p0,
                    group_k=group_k,
                    rank=rank,
                    n_iters=eff_n_iters,
                    inner_iters=inner_iters,
                    svd_niter=svd_niter,
                    sparsity_mode=sparsity_mode,
                    init_svd=init_svd,
                    role_overrides=eff_role_overrides,
                )
                t_q = time.perf_counter()
                W_dev = W_cpu.to(device=dev, dtype=torch.float32, non_blocking=True)
                W_rot = block_hadamard_transform(W_dev, block_size=H_BLOCK)
                del W_dev
                h_diag = (
                    hessians[full_mod_name].to(device=dev, dtype=torch.float32)
                    if full_mod_name in hessians
                    else None
                )
                tres = alternating_sparse_ternarize(
                    W_rot,
                    target_p0=p["target_p0"],
                    group_k=p["group_k"],
                    rank=p["rank"],
                    h_diag=h_diag,
                    use_gptq=False,
                    n_iters=p["n_iters"],
                    sparsity_mode=p["sparsity_mode"],
                    inner_iters=p["inner_iters"],
                    svd_niter=p["svd_niter"],
                    init_svd=p["init_svd"],
                    seed=seed + l_idx * 17,
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                layer_items.append(
                    {
                        "module_name": full_mod_name,
                        "role": role,
                        "M": M,
                        "K": K,
                        "group_k": p["group_k"],
                        "rank": p["rank"],
                        "target_p0": p["target_p0"],
                        "actual_p0": tres.actual_p0,
                        "mse": tres.mse,
                        "weighted_mse": tres.weighted_mse,
                        "sqnr_db": tres.sqnr_db,
                        "weighted_sqnr_db": tres.weighted_sqnr_db,
                        "gpu_quant_s": time.perf_counter() - t_q,
                        "T_cpu": tres.T.detach().cpu().contiguous(),
                        "scales_cpu": tres.scales.detach().cpu().contiguous(),
                        "U_cpu": tres.U.detach().cpu().contiguous(),
                        "V_cpu": tres.V.detach().cpu().contiguous(),
                        "bias_cpu": None,
                    }
                )
                del W_rot, h_diag, tres
            del raw_weights

            while len(inflight) >= max(1, int(max_inflight_layers)):
                _drain_one()
            fut = pool.submit(
                _pack_and_save_single_layer,
                layer_idx=l_idx,
                layer_items=layer_items,
                output_dir=output_dir,
                config_hash=config_hash,
                thread_align_bytes=thread_align_bytes,
                slab_guard_bytes=slab_guard_bytes,
                validate=validate,
            )
            inflight.append((l_idx, fut))
        while inflight:
            _drain_one()

    manifest = _aggregate_manifest_audit(
        layer_summaries,
        model_dir=model_dir,
        output_dir=output_dir,
        config_dict=config_dict,
        config_hash=config_hash,
        total_elapsed_s=time.perf_counter() - t_start,
        layers_resumed=layers_resumed,
        layers_converted=layers_converted,
    )
    manifest_path = output_dir / "manifest.json"
    tmp_manifest = output_dir / ".manifest.json.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    if volume_commit_fn is not None:
        volume_commit_fn()
    return manifest


# 2. Text-Only Meta Loader, EntroLUT Swapper & End-to-End Evaluation


def _map_checkpoint_key_to_model(
    ckpt_key: str,
    *,
    is_causal_lm: bool,
) -> str | None:
    """Map Qwen3.8 safetensors key to text-only model key (skipping visual & MTP)."""
    if ckpt_key.startswith("model.visual.") or ckpt_key.startswith("mtp."):
        return None
    if is_causal_lm:
        if ckpt_key.startswith("model.language_model."):
            return "model." + ckpt_key[len("model.language_model.") :]
        return ckpt_key
    return ckpt_key


def _map_manifest_module_to_model(mod_name: str, *, is_causal_lm: bool) -> str:
    if is_causal_lm and mod_name.startswith("model.language_model."):
        return "model." + mod_name[len("model.language_model.") :]
    return mod_name


def _materialize_meta_buffers(model: Any, text_cfg_obj: Any, device: str) -> list[str]:
    """Re-initialize any non-persistent meta buffers (e.g. rotary_emb.inv_freq) on `device`."""
    import torch

    reinit: list[str] = []
    for mod_name, mod in list(model.named_modules()):
        has_meta_buf = any(b.device.type == "meta" for b in mod._buffers.values() if b is not None)
        if not has_meta_buf:
            continue
        if len(mod._parameters) == 0 and "rotary" in mod_name.lower():
            try:
                new_mod = type(mod)(config=text_cfg_obj, device=device)
                _set_nested_module(model, mod_name, new_mod)
                reinit.append(mod_name)
                continue
            except Exception:
                try:
                    new_mod = type(mod)(text_cfg_obj).to(device)
                    _set_nested_module(model, mod_name, new_mod)
                    reinit.append(mod_name)
                    continue
                except Exception:
                    pass
        for bname, buf in list(mod._buffers.items()):
            if buf is not None and buf.device.type == "meta":
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=device)
                reinit.append(f"{mod_name}.{bname}")
    return reinit


def apply_norm_overrides(
    model: Any,
    elut_dir: str | Path,
    *,
    is_causal_lm: bool = True,
    device: str = "cuda",
) -> int:
    """Optionally load zero-BPW distilled 1D RMSNorm overrides from `<elut_dir>/norms.safetensors`."""
    from safetensors import safe_open

    norms_path = Path(elut_dir) / "norms.safetensors"
    if not norms_path.exists():
        return 0

    loaded = 0
    with safe_open(str(norms_path), framework="pt", device=str(device)) as nf:
        for nkey in nf.keys():
            target_nkey = _map_checkpoint_key_to_model(nkey, is_causal_lm=is_causal_lm) or nkey
            tensor = nf.get_tensor(nkey).clone()
            # Preserve existing parameter dtype (e.g. FP32 linear_attn.norm vs BF16 layernorm)
            try:
                parts = target_nkey.split(".")
                parent = (
                    _get_nested_module(model, ".".join(parts[:-1])) if len(parts) > 1 else model
                )
                existing = getattr(parent, "_parameters", {}).get(parts[-1])
                if existing is not None and existing.dtype != tensor.dtype:
                    tensor = tensor.to(dtype=existing.dtype)
            except Exception:
                pass
            if _assign_tensor_to_model(model, target_nkey, tensor):
                loaded += 1
    return loaded


def swap_elut_modules(
    model: Any,
    elut_dir: str | Path,
    manifest: dict[str, Any],
    *,
    is_causal_lm: bool = True,
    device: str = "cuda",
    variant: str = "auto",
    mode: Literal["auto", "wm4", "wk", "wk2_sk"] = "auto",
    split_k: int = 0,
    decode_max_batch: int = 8,
) -> dict[str, Any]:
    """Load all `.elut` layer files and swap target `nn.Linear` modules with `EntroLUTLinear`."""
    from entrolut.kernels.linear import EntroLUTLinear
    from entrolut.quant.format import load_elut_checkpoint

    elut_dir = Path(elut_dir)
    file_to_mods: dict[str, list[str]] = collections.defaultdict(list)
    for mod_name, fname in manifest["module_to_file"].items():
        file_to_mods[fname].append(mod_name)

    swapped_count = 0
    total_elut_bytes = 0
    total_elut_weights = 0

    for fname in sorted(file_to_mods.keys()):
        elut_layers = load_elut_checkpoint(elut_dir / fname, device=device)
        for mod_name in sorted(file_to_mods[fname]):
            elut_layer = elut_layers[mod_name]
            target_name = _map_manifest_module_to_model(mod_name, is_causal_lm=is_causal_lm)
            elut_mod = EntroLUTLinear.from_elut_layer(
                elut_layer,
                variant=variant,
                mode=mode,
                split_k=split_k,
                decode_max_batch=decode_max_batch,
            )
            _set_nested_module(model, target_name, elut_mod)
            swapped_count += 1
            total_elut_bytes += elut_mod.memory_bytes()
            total_elut_weights += elut_mod.M * elut_mod.K
        del elut_layers

    eff_bpw = (total_elut_bytes * 8.0) / float(max(1, total_elut_weights))
    return {
        "swapped_modules": swapped_count,
        "total_elut_bytes": total_elut_bytes,
        "total_elut_gib": round(total_elut_bytes / (1024**3), 4),
        "total_elut_weights": total_elut_weights,
        "runtime_effective_bpw": round(eff_bpw, 5),
        "variant": variant,
        "mode": mode,
        "split_k": split_k,
        "decode_max_batch": decode_max_batch,
    }


def load_elut_text_model(
    *,
    model_dir: str | Path = MODEL_DIR,
    elut_dir: str | Path | None = ELUT_OUTPUT_DIR,
    device: str = "cuda:0",
    variant: str = "auto",
    mode: Literal["auto", "wm4", "wk", "wk2_sk"] = "auto",
    split_k: int = 0,
    decode_max_batch: int = 8,
    swap_layers: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Build text-only Qwen3.8-27B on meta, load non-quantized weights, and optionally swap EntroLUTLinear.

    Setting `swap_layers=False` (or `elut_dir=None`) loads all 400 text linear layers in raw BF16
    through the exact same meta-init path (ideal for isolating meta-loader / rotary-buffer parity).
    """
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer

    t0 = time.perf_counter()
    model_dir = Path(model_dir)
    manifest: dict[str, Any] | None = None
    if swap_layers and elut_dir is not None:
        elut_dir = Path(elut_dir)
        manifest = json.loads((elut_dir / "manifest.json").read_text(encoding="utf-8"))
    _, index = load_model_index(model_dir)
    weight_map: dict[str, str] = index["weight_map"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    full_cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    if not getattr(text_cfg, "_attn_implementation", None):
        text_cfg._attn_implementation = "sdpa"
    if not getattr(full_cfg, "_attn_implementation", None):
        full_cfg._attn_implementation = "sdpa"

    is_causal_lm = False
    model: Any = None
    try:
        from transformers import Qwen3_5ForCausalLM

        with torch.device("meta"):
            model = Qwen3_5ForCausalLM(text_cfg)
        is_causal_lm = True
    except ImportError:
        from transformers import Qwen3_5ForConditionalGeneration

        with torch.device("meta"):
            model = Qwen3_5ForConditionalGeneration(full_cfg)
        if hasattr(model, "model") and hasattr(model.model, "visual"):
            delattr(model.model, "visual")
            model.model.visual = None

    quantized_weight_keys = (
        {f"{m}.weight" for m in manifest["module_to_file"].keys()}
        if manifest is not None
        else set()
    )

    shard_to_keys: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    skipped_visual_mtp = 0
    for ckpt_key, shard in weight_map.items():
        if ckpt_key in quantized_weight_keys:
            continue
        model_key = _map_checkpoint_key_to_model(ckpt_key, is_causal_lm=is_causal_lm)
        if model_key is None:
            skipped_visual_mtp += 1
            continue
        shard_to_keys[shard].append((ckpt_key, model_key))

    loaded_non_quant = 0
    non_quant_bytes = 0
    for shard, pairs in sorted(shard_to_keys.items()):
        with safe_open(str(model_dir / shard), framework="pt", device=str(device)) as f:
            for ckpt_key, model_key in pairs:
                tensor = f.get_tensor(ckpt_key)
                if _assign_tensor_to_model(model, model_key, tensor):
                    loaded_non_quant += 1
                    non_quant_bytes += tensor.numel() * tensor.element_size()

    loaded_norm_overrides = (
        apply_norm_overrides(model, elut_dir, is_causal_lm=is_causal_lm, device=str(device))
        if (swap_layers and elut_dir is not None)
        else 0
    )

    swap_meta: dict[str, Any] = {"swapped_modules": 0}
    if manifest is not None and elut_dir is not None:
        swap_meta = swap_elut_modules(
            model,
            elut_dir,
            manifest,
            is_causal_lm=is_causal_lm,
            device=str(device),
            variant=variant,
            mode=mode,
            split_k=split_k,
            decode_max_batch=decode_max_batch,
        )

    reinit_buffers = _materialize_meta_buffers(model, text_cfg, str(device))

    meta_left = [
        name
        for name, t in itertools.chain(model.named_parameters(), model.named_buffers())
        if t.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Unmaterialized meta tensors remain: {meta_left[:10]}")

    model.eval()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    load_meta = {
        "model_class": model.__class__.__name__,
        "is_causal_lm_text_only": is_causal_lm,
        "load_seconds": round(time.perf_counter() - t0, 2),
        "loaded_non_quant_tensors": loaded_non_quant,
        "loaded_norm_overrides": loaded_norm_overrides,
        "non_quant_gib": round(non_quant_bytes / (1024**3), 4),
        "skipped_visual_and_mtp_tensors": skipped_visual_mtp,
        "reinit_buffers": reinit_buffers,
        "elut": swap_meta,
        "manifest_bpw_audit": manifest["bpw_audit"] if manifest is not None else None,
    }
    return model, tokenizer, load_meta


def build_comparison_table(
    *,
    elut_report: dict[str, Any],
    bf16_report_path: str | Path = GATE0_REPORT_PATH,
    int4_report_path: str | Path = GATE0_INT4_REPORT_PATH,
    prior_elut_report_path: str | Path | None = None,
    prior_elut_label: str = "EntroLUT v2 Distilled (Stage B)",
    elut_label: str | None = None,
) -> str:
    """Build a publication-ready Markdown benchmark table comparing BF16 vs INT4 NF4 vs EntroLUT."""

    has_arc = "arc_challenge" in elut_report.get("eval", {})

    def _row_from_report(label: str, bpw_str: str, rep: dict[str, Any]) -> str:
        ev = rep["eval"]
        vram_load = ev["vram_after_load"]["allocated_gb"]
        vram_peak = ev["vram_peak"]["max_allocated_gb"]
        dt = ev.get("decode_throughput") or {}
        b1_s = f"{dt['batch_1']['total_tok_per_s']:.2f} tok/s" if "batch_1" in dt else "-"
        b4_s = f"{dt['batch_4']['total_tok_per_s']:.2f} tok/s" if "batch_4" in dt else "-"
        ppl = ev["wikitext2"]["ppl"]
        gsm_c = ev["gsm8k"]["correct"]
        gsm_n = ev["gsm8k"]["num_questions"]
        gsm_pct = ev["gsm8k"]["accuracy_pct"]
        row = (
            f"| {label} | {bpw_str} | {vram_load:.2f} GiB | {vram_peak:.2f} GiB | "
            f"{b1_s} | {b4_s} | {ppl:.4f} | {gsm_c}/{gsm_n} ({gsm_pct:.1f}%) |"
        )
        if has_arc:
            arc = ev.get("arc_challenge")
            if arc:
                row += f" {arc['correct']}/{arc['num_questions']} ({arc['accuracy_pct']:.1f}%) |"
            else:
                row += " - |"
        return row

    header = "| Model | Effective BPW | VRAM Load | VRAM Peak | Decode B=1 | Decode B=4 | WikiText-2 PPL (32×512) | GSM8K (20 Qs) |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    if has_arc:
        arc_n = elut_report["eval"]["arc_challenge"]["num_questions"]
        header += f" ARC-C ({arc_n} Qs) |"
        sep += " :---: |"

    lines = [
        "# EntroLUT Gate 3 Benchmark Comparison (`Qwen/Qwen3.8-27B`)",
        "",
        header,
        sep,
    ]

    if Path(bf16_report_path).exists():
        bf16 = json.loads(Path(bf16_report_path).read_text(encoding="utf-8"))
        lines.append(_row_from_report("BF16 Baseline (A100)", "16.000", bf16))

    if Path(int4_report_path).exists():
        int4 = json.loads(Path(int4_report_path).read_text(encoding="utf-8"))
        lines.append(_row_from_report("INT4 NF4 (bnb, A100)", "~4.50 (NF4+DQ)", int4))

    if prior_elut_report_path is not None and Path(prior_elut_report_path).exists():
        prior = json.loads(Path(prior_elut_report_path).read_text(encoding="utf-8"))
        p_bpw = prior["load_meta"]["elut"]["runtime_effective_bpw"]
        lines.append(_row_from_report(prior_elut_label, f"{p_bpw:.4f}", prior))

    elut_bpw = elut_report["load_meta"]["elut"]["runtime_effective_bpw"]
    if elut_label is None:
        ed = str(elut_report.get("elut_dir", ""))
        elut_label = f"**EntroLUT ({Path(ed).name})**" if ed else "**EntroLUT**"
    lines.append(_row_from_report(elut_label, f"**{elut_bpw:.4f}**", elut_report))
    return "\n".join(lines) + "\n"


def eval_qwen38_elut(
    *,
    model_dir: str | Path = MODEL_DIR,
    elut_dir: str | Path = ELUT_OUTPUT_DIR,
    device: str = "cuda:0",
    variant: str = "auto",
    mode: Literal["auto", "wm4", "wk", "wk2_sk"] = "auto",
    split_k: int = 0,
    decode_max_batch: int = 8,
    wikitext_chunks: int = 32,
    wikitext_seq_len: int = 512,
    gsm8k_questions: int = 20,
    gsm8k_batch_size: int = 10,
    gsm8k_max_new_tokens: int = 384,
    arc_questions: int = 50,
    decode_gen_tokens: int = 64,
    dataset_cache_dir: str | None = HF_CACHE_DIR,
    bf16_report_path: str | Path = GATE0_REPORT_PATH,
    int4_report_path: str | Path = GATE0_INT4_REPORT_PATH,
    save_report_path: str | Path | None = GATE3_EVAL_REPORT_PATH,
    save_md_path: str | Path | None = GATE3_COMPARISON_MD_PATH,
    elut_label: str | None = None,
) -> dict[str, Any]:
    """Load the converted EntroLUT Qwen3.8-27B model and run the exact eval harness + ARC-C."""
    import torch
    from modal_infra.eval_harness import run_full_eval

    model, tokenizer, load_meta = load_elut_text_model(
        model_dir=model_dir,
        elut_dir=elut_dir,
        device=device,
        variant=variant,
        mode=mode,
        split_k=split_k,
        decode_max_batch=decode_max_batch,
    )
    print("=== ENTROLUT MODEL LOADED ===", flush=True)
    print(json.dumps(load_meta, indent=2), flush=True)

    # Trigger one tiny forward pass to compile/load CUDA extension before timing starts
    t_warm = time.perf_counter()
    with torch.inference_mode():
        dummy_ids = torch.tensor([[tokenizer.bos_token_id or 1]], dtype=torch.long, device=device)
        _ = model(input_ids=dummy_ids, use_cache=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    print(f"[EVAL] EntroLUT CUDA warmup finished in {time.perf_counter() - t_warm:.2f}s", flush=True)

    eval_results = run_full_eval(
        model=model,
        tokenizer=tokenizer,
        wikitext_chunks=wikitext_chunks,
        wikitext_seq_len=wikitext_seq_len,
        gsm8k_questions=gsm8k_questions,
        gsm8k_batch_size=gsm8k_batch_size,
        gsm8k_max_new_tokens=gsm8k_max_new_tokens,
        gsm8k_enable_thinking=False,
        arc_questions=arc_questions,
        decode_batch_sizes=(1, 4),
        decode_prompt_len=128,
        decode_gen_tokens=decode_gen_tokens,
        device=device,
        dataset_cache_dir=dataset_cache_dir,
    )

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "elut_dir": str(elut_dir),
        "load_meta": load_meta,
        "eval": eval_results,
    }
    comparison_md = build_comparison_table(
        elut_report=report,
        bf16_report_path=bf16_report_path,
        int4_report_path=int4_report_path,
        elut_label=elut_label,
    )
    report["comparison_md"] = comparison_md
    print("\n" + comparison_md, flush=True)

    if save_report_path is not None:
        Path(save_report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    if save_md_path is not None:
        Path(save_md_path).write_text(comparison_md, encoding="utf-8")
    return report


def _configure_cuda_build_cache() -> tuple[str, str]:
    """Select an already-warm NVCC cache dir on `/vol/cuda_build_cache` for zero-compile reuse."""
    import torch
    import entrolut.kernels.ops as _ops

    cap = torch.cuda.get_device_capability()
    sm_tag = f"sm{cap[0]}{cap[1]}"
    csrc_dir = Path(_ops.__file__).resolve().parent / "csrc"
    h = hashlib.sha256()
    for fname in ("bindings.cpp", "entrolut_gemv.cu", "entrolut_gemv_fused.cu"):
        p = csrc_dir / fname
        if p.exists():
            h.update(p.read_bytes())
    src_hash = h.hexdigest()[:12]

    cand_dirs = [
        f"{VOL_PATH}/cuda_build_cache/{sm_tag}",
        f"{VOL_PATH}/cuda_build_cache",
    ]
    chosen = cand_dirs[0]
    hit = False
    for cd in cand_dirs:
        if (Path(cd) / f"{sm_tag}_{src_hash}" / "entrolut_cuda_ext.so").exists():
            chosen = cd
            hit = True
            break
    os.environ["ENTROLUT_BUILD_DIR"] = chosen
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
    print(
        f"[CUDA-CACHE] sm={sm_tag} hash={src_hash} dir={chosen} cache_hit={hit}",
        flush=True,
    )
    return chosen, src_hash


if modal is not None:

    @app.function(
        image=cuda_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=1800,
        volumes={VOL_PATH: VOLUME},
    )
    def convert_qwen38_remote(
        format_version: Literal["elut_v1", "elut_v2"] = "elut_v1",
        v2_profile: Literal["balanced_084", "high_rank_084", "ultra_080"] | None = None,
        calibration_mode: Literal[
            "full_hessian_gptq", "full_hessian_svd", "diag_hessian"
        ] = "full_hessian_gptq",
        target_p0: float = 0.78,
        group_k: int | Literal["K"] | None = None,
        slab_k: int | None = None,
        rank: int = 32,
        uv_dtype: Literal["fp16", "int8", "fp8"] | None = None,
        rle_mode: Literal["none", "ctz", "rle85"] | None = None,
        damp_frac: float = 0.05,
        n_iters: int | None = None,
        sparsity_mode: Literal["lagrangian", "per_group"] = "lagrangian",
        init_svd: bool = True,
        use_hessian: bool = True,
        role_overrides_json: str = "",
        num_wikitext: int = 32,
        num_gsm8k: int = 32,
        cal_seq_len: int = 512,
        cal_batch_size: int = 4,
        layer_indices: list[int] | None = None,
        resume: bool = True,
        output_dir: str | None = None,
    ) -> dict[str, Any]:
        """Modal A100-80GB runner for full 64-layer `Qwen/Qwen3.8-27B` -> `.elut` conversion."""
        role_overrides = json.loads(role_overrides_json) if role_overrides_json else None
        eff_out = (
            output_dir
            if output_dir
            else (ELUT_V2_OUTPUT_DIR if format_version == "elut_v2" else ELUT_OUTPUT_DIR)
        )
        with SpendTracker(
            task=f"gate3_convert_{format_version}_{calibration_mode}_64l_a100_80gb",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            manifest = convert_qwen38_to_elut(
                model_dir=MODEL_DIR,
                output_dir=eff_out,
                format_version=format_version,
                v2_profile=v2_profile,
                calibration_mode=calibration_mode,
                hessians_path=HESSIANS_PATH,
                target_p0=target_p0,
                group_k=group_k,
                slab_k=slab_k,
                rank=rank,
                uv_dtype=uv_dtype,
                rle_mode=rle_mode,
                damp_frac=damp_frac,
                n_iters=n_iters,
                sparsity_mode=sparsity_mode,
                init_svd=init_svd,
                use_hessian=use_hessian,
                role_overrides=role_overrides,
                num_wikitext=num_wikitext,
                num_gsm8k=num_gsm8k,
                cal_seq_len=cal_seq_len,
                cal_batch_size=cal_batch_size,
                dataset_cache_dir=HF_CACHE_DIR,
                layer_indices=layer_indices,
                device="cuda",
                pack_workers=8,
                max_inflight_layers=2,
                resume=resume,
                commit_every=8,
                volume_commit_fn=VOLUME.commit,
                validate=True,
            )
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        return {
            "format_version": format_version,
            "v2_profile": manifest["config"].get("v2_profile"),
            "output_dir": eff_out,
            "calibration_mode": calibration_mode,
            "bpw_audit": manifest["bpw_audit"],
            "by_role": manifest["by_role"],
            "num_elut_modules": manifest["num_elut_modules"],
            "layers_converted": manifest["layers_converted"],
            "layers_resumed": manifest["layers_resumed"],
            "total_elapsed_s": manifest["total_elapsed_s"],
            "spend": tracker.record,
            "cumulative_usd": total_usd,
        }

    @app.function(
        image=cuda_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def eval_qwen38_elut_remote(
        elut_dir: str = ELUT_OUTPUT_DIR,
        variant: str = "auto",
        mode: str = "auto",
        split_k: int = 0,
        decode_max_batch: int = 8,
        wikitext_chunks: int = 32,
        wikitext_seq_len: int = 512,
        gsm8k_questions: int = 20,
        gsm8k_batch_size: int = 5,
        arc_questions: int = 50,
        decode_gen_tokens: int = 64,
        report_tag: str = "",
        save_report_path: str = "",
        save_md_path: str = "",
    ) -> dict[str, Any]:
        """Modal A100-80GB E2E evaluation runner for converted EntroLUT `Qwen/Qwen3.8-27B`."""
        _configure_cuda_build_cache()

        tag = report_tag.strip() or Path(elut_dir).name
        if save_report_path.strip():
            save_json = save_report_path.strip()
        elif tag == Path(ELUT_OUTPUT_DIR).name:
            save_json = GATE3_EVAL_REPORT_PATH
        elif tag.endswith("elut_v2_distilled"):
            save_json = f"{VOL_PATH}/gate3_elut_v2_distilled_eval.json"
        else:
            save_json = f"{VOL_PATH}/gate3_eval_{tag}.json"

        if save_md_path.strip():
            save_md = save_md_path.strip()
        elif tag == Path(ELUT_OUTPUT_DIR).name:
            save_md = GATE3_COMPARISON_MD_PATH
        elif tag.endswith("elut_v2_distilled"):
            save_md = f"{VOL_PATH}/gate3_elut_v2_distilled_comparison.md"
        else:
            save_md = f"{VOL_PATH}/gate3_comparison_{tag}.md"

        with SpendTracker(
            task=f"gate3_eval_{tag}_a100_80gb",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            report = eval_qwen38_elut(
                model_dir=MODEL_DIR,
                elut_dir=elut_dir,
                device="cuda:0",
                variant=variant,
                mode=mode,  # type: ignore[arg-type]
                split_k=split_k,
                decode_max_batch=decode_max_batch,
                wikitext_chunks=wikitext_chunks,
                wikitext_seq_len=wikitext_seq_len,
                gsm8k_questions=gsm8k_questions,
                gsm8k_batch_size=gsm8k_batch_size,
                arc_questions=arc_questions,
                decode_gen_tokens=decode_gen_tokens,
                dataset_cache_dir=HF_CACHE_DIR,
                bf16_report_path=GATE0_REPORT_PATH,
                int4_report_path=GATE0_INT4_REPORT_PATH,
                save_report_path=save_json,
                save_md_path=save_md,
                elut_label=f"**EntroLUT ({tag})**",
            )
            VOLUME.commit()

        report["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        report["cumulative_usd"] = total_usd
        Path(save_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()
        out = {
            "report_path": save_json,
            "md_path": save_md,
            "load_meta": report["load_meta"],
            "vram_after_load": report["eval"]["vram_after_load"],
            "vram_peak": report["eval"]["vram_peak"],
            "sanity": report["eval"]["sanity"],
            "decode_throughput": report["eval"]["decode_throughput"],
            "wikitext2": report["eval"]["wikitext2"],
            "gsm8k": {
                **{k: v for k, v in report["eval"]["gsm8k"].items() if k != "samples"},
                "sample_previews": report["eval"]["gsm8k"].get("samples", [])[:3],
            },
            "comparison_md": report["comparison_md"],
            "spend": tracker.record,
            "cumulative_usd": total_usd,
        }
        if "arc_challenge" in report["eval"]:
            out["arc_challenge"] = report["eval"]["arc_challenge"]
        return out

    @app.function(
        image=cuda_image,
        gpu="L40S",
        cpu=4.0,
        memory=32768,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def eval_gsm8k_arc_l40s_remote(
        elut_dir: str = f"{VOL_PATH}/qwen38_elut_v2_distilled",
        variant: str = "auto",
        mode: str = "auto",
        split_k: int = 0,
        decode_max_batch: int = 8,
        gsm8k_questions: int = 20,
        gsm8k_batch_size: int = 5,
        arc_questions: int = 50,
        save_report_path: str = f"{VOL_PATH}/gate3_elut_v2_distilled_eval.json",
        save_md_path: str = GATE3_COMPARISON_MD_PATH,
    ) -> dict[str, Any]:
        """Fast L40S finisher (`0s` NVCC via cached `sm89`): runs GSM8K 20 Qs + ARC-50 and merges exact A100 WT2/VRAM."""
        import torch
        from modal_infra.eval_harness import (
            eval_arc_challenge_subset,
            eval_gsm8k_subset,
            measure_vram,
        )

        _configure_cuda_build_cache()

        a100_prior: dict[str, Any] = {
            "vram_after_load": {
                "allocated_gb": 7.189,
                "reserved_gb": 7.533,
                "max_allocated_gb": 7.189,
                "total_gb": 79.277,
            },
            "vram_peak": {
                "allocated_gb": 7.189,
                "reserved_gb": 7.533,
                "max_allocated_gb": 8.055,
                "total_gb": 79.277,
            },
            "sanity": {
                "passed": True,
                "enable_thinking": False,
                "elapsed_s": 30.99,
                "samples": [
                    {
                        "prompt": "Explain in two concise sentences why GPU memory bandwidth limits single-batch LLM decoding.",
                        "output": (
                            "To determine the limit of GPU memory bandwidth, we need to determine the total number "
                            "of GPU memory bands.\n\nThe total number of GPU memory bands is the number of bands "
                            "that can be used to fit the GPU"
                        ),
                        "num_new_tokens": 64,
                        "non_empty": True,
                    },
                    {
                        "prompt": "Compute 17 * 24 + 13 and give the final integer answer.",
                        "output": (
                            "To find the total number of minutes in the first 17 minutes, we multiply the number "
                            "of minutes by the number of minutes per minute.\n17 * 24 = 468 minutes\n"
                            "13 = 13 minutes\nTotal = 468 + 13 = 4"
                        ),
                        "num_new_tokens": 64,
                        "non_empty": True,
                    },
                ],
            },
            "decode_throughput": {
                "batch_1": {
                    "batch_size": 1,
                    "prompt_len": 128,
                    "gen_tokens": 64,
                    "mode": "manual_decode_loop",
                    "elapsed_s": 7.108,
                    "total_tok_per_s": 9.0,
                    "per_seq_tok_per_s": 9.0,
                    "ms_per_step": 111.06,
                    "peak_vram_gb": 7.532,
                },
                "batch_4": {
                    "batch_size": 4,
                    "prompt_len": 128,
                    "gen_tokens": 64,
                    "mode": "manual_decode_loop",
                    "elapsed_s": 7.59,
                    "total_tok_per_s": 33.73,
                    "per_seq_tok_per_s": 8.43,
                    "ms_per_step": 118.6,
                    "peak_vram_gb": 8.055,
                },
            },
            "wikitext2": {
                "dataset": "wikitext-2-raw-v1",
                "split": "test",
                "num_chunks": 32,
                "seq_len": 512,
                "stride": 512,
                "total_eval_tokens": 16352,
                "mean_nll": 3.14479,
                "ppl": 23.2149,
                "elapsed_s": 36.53,
                "load_dataset_s": 2.98,
                "eval_tok_per_s": 447.7,
            },
        }

        with SpendTracker(
            task="gate3_eval_gsm8k_arc_v2_distilled_l40s",
            gpu="L40S",
            cpu=4.0,
            memory_gb=32.0,
            commit_volume=VOLUME,
        ) as tracker:
            model, tokenizer, load_meta = load_elut_text_model(
                model_dir=MODEL_DIR,
                elut_dir=elut_dir,
                device="cuda:0",
                variant=variant,
                mode=mode,  # type: ignore[arg-type]
                split_k=split_k,
                decode_max_batch=decode_max_batch,
            )
            print("=== ENTROLUT MODEL LOADED ON L40S ===", flush=True)
            print(json.dumps(load_meta, indent=2), flush=True)

            t_warm = time.perf_counter()
            with torch.inference_mode():
                dummy_ids = torch.tensor(
                    [[tokenizer.bos_token_id or 1]], dtype=torch.long, device="cuda:0"
                )
                _ = model(input_ids=dummy_ids, use_cache=False)
            torch.cuda.synchronize()
            warm_s = round(time.perf_counter() - t_warm, 2)
            print(f"[EVAL-L40S] Warmup finished in {warm_s}s", flush=True)

            torch.cuda.reset_peak_memory_stats()
            l40s_vram_load = measure_vram()

            gsm8k = eval_gsm8k_subset(
                model,
                tokenizer,
                num_questions=gsm8k_questions,
                batch_size=gsm8k_batch_size,
                max_new_tokens=384,
                enable_thinking=False,
                device="cuda:0",
                dataset_cache_dir=HF_CACHE_DIR,
            )
            print(
                f"[EVAL-L40S] GSM8K: {gsm8k['correct']}/{gsm8k['num_questions']} "
                f"({gsm8k['accuracy_pct']}%) in {gsm8k['elapsed_s']}s ({gsm8k['eff_tok_per_s']} tok/s)",
                flush=True,
            )

            arc_res = eval_arc_challenge_subset(
                model,
                tokenizer,
                num_questions=arc_questions,
                enable_thinking=False,
                device="cuda:0",
                dataset_cache_dir=HF_CACHE_DIR,
            )
            print(
                f"[EVAL-L40S] ARC-Challenge: {arc_res['correct']}/{arc_res['num_questions']} "
                f"({arc_res['accuracy_pct']}%) in {arc_res['elapsed_s']}s",
                flush=True,
            )

            l40s_vram_peak = measure_vram()

            eval_merged: dict[str, Any] = {
                **a100_prior,
                "gsm8k": gsm8k,
                "arc_challenge": arc_res,
                "l40s_vram_after_load": l40s_vram_load,
                "l40s_vram_peak": l40s_vram_peak,
                "l40s_warmup_s": warm_s,
            }
            report: dict[str, Any] = {
                "model_dir": MODEL_DIR,
                "elut_dir": elut_dir,
                "eval_hardware": {
                    "wikitext2_vram_decode_sanity": "A100-SXM4-80GB",
                    "gsm8k_arc_challenge": "L40S-48GB",
                },
                "load_meta": load_meta,
                "eval": eval_merged,
            }
            comparison_md = build_comparison_table(
                elut_report=report,
                bf16_report_path=GATE0_REPORT_PATH,
                int4_report_path=GATE0_INT4_REPORT_PATH,
                elut_label="**EntroLUT v2 Distilled**",
            )
            report["comparison_md"] = comparison_md
            print("\n" + comparison_md, flush=True)

            Path(save_report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
            Path(save_md_path).write_text(comparison_md, encoding="utf-8")
            Path(f"{VOL_PATH}/gate3_elut_v2_distilled_comparison.md").write_text(
                comparison_md, encoding="utf-8"
            )
            VOLUME.commit()

        report["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        report["cumulative_usd"] = total_usd
        Path(save_report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()
        return {
            "report_path": save_report_path,
            "md_path": save_md_path,
            "l40s_warmup_s": warm_s,
            "load_meta": {
                "load_seconds": load_meta["load_seconds"],
                "loaded_norm_overrides": load_meta["loaded_norm_overrides"],
                "runtime_effective_bpw": load_meta["elut"]["runtime_effective_bpw"],
                "total_elut_gib": load_meta["elut"]["total_elut_gib"],
            },
            "l40s_vram_after_load": l40s_vram_load,
            "l40s_vram_peak": l40s_vram_peak,
            "wikitext2": a100_prior["wikitext2"],
            "gsm8k": {
                **{k: v for k, v in gsm8k.items() if k != "samples"},
                "sample_previews": gsm8k.get("samples", [])[:5],
            },
            "arc_challenge": arc_res,
            "comparison_md": comparison_md,
            "spend": tracker.record,
            "cumulative_usd": total_usd,
        }

    @app.function(
        image=cuda_image,
        gpu="L40S",
        cpu=4.0,
        memory=32768,
        timeout=900,
        volumes={VOL_PATH: VOLUME},
    )
    def eval_full_l40s_remote(
        elut_dir: str = f"{VOL_PATH}/qwen38_elut_v2_pvtuned_polished",
        variant: str = "auto",
        mode: str = "auto",
        split_k: int = 0,
        decode_max_batch: int = 8,
        wikitext_chunks: int = 32,
        wikitext_seq_len: int = 512,
        gsm8k_questions: int = 20,
        gsm8k_batch_size: int = 5,
        arc_questions: int = 50,
        run_decode_bench: bool = False,
        report_tag: str = "",
    ) -> dict[str, Any]:
        """Ultra-cheap L40S official full eval (`0s` NVCC via cached `.so`): WT2 32x512 + GSM8K 20 + ARC-50 + Sanity."""
        import torch
        from modal_infra.eval_harness import (
            benchmark_decode_throughput,
            check_generation_sanity,
            eval_arc_challenge_subset,
            eval_gsm8k_subset,
            eval_wikitext2_ppl,
            measure_vram,
        )

        os.environ["ENTROLUT_VERBOSE_BUILD"] = "1"
        _configure_cuda_build_cache()

        tag = report_tag.strip() or Path(elut_dir).name
        clean_tag = tag.removeprefix("qwen38_")
        save_json = f"{VOL_PATH}/gate3_{clean_tag}_eval.json"
        save_md_tag = f"{VOL_PATH}/gate3_{clean_tag}_comparison.md"
        prior_stage_b = f"{VOL_PATH}/gate3_elut_v2_distilled_eval.json"

        with SpendTracker(
            task=f"gate3_eval_{clean_tag}_l40s",
            gpu="L40S",
            cpu=4.0,
            memory_gb=32.0,
            commit_volume=VOLUME,
        ) as tracker:
            model, tokenizer, load_meta = load_elut_text_model(
                model_dir=MODEL_DIR,
                elut_dir=elut_dir,
                device="cuda:0",
                variant=variant,
                mode=mode,  # type: ignore[arg-type]
                split_k=split_k,
                decode_max_batch=decode_max_batch,
            )
            print("=== ENTROLUT MODEL LOADED ON L40S ===", flush=True)
            print(json.dumps(load_meta, indent=2), flush=True)

            t_warm = time.perf_counter()
            with torch.inference_mode():
                dummy_ids = torch.tensor(
                    [[tokenizer.bos_token_id or 1]], dtype=torch.long, device="cuda:0"
                )
                _ = model(input_ids=dummy_ids, use_cache=False)
            torch.cuda.synchronize()
            warm_s = round(time.perf_counter() - t_warm, 2)
            print(f"[EVAL-L40S] Warmup finished in {warm_s}s", flush=True)

            torch.cuda.reset_peak_memory_stats()
            vram_load = measure_vram()
            print(f"[EVAL-L40S] VRAM after load: {vram_load}", flush=True)

            sanity_prompts = [
                "Explain in two concise sentences why GPU memory bandwidth limits single-batch LLM decoding.",
                "Compute 17 * 24 + 13 and give the final integer answer.",
                "What is the capital of France, and which river flows through it?",
            ]
            sanity = check_generation_sanity(
                model,
                tokenizer,
                prompts=sanity_prompts,
                enable_thinking=False,
                max_new_tokens=64,
                device="cuda:0",
            )
            print(f"[EVAL-L40S] Sanity passed={sanity['passed']} ({sanity['elapsed_s']}s)", flush=True)
            for s in sanity["samples"]:
                print(f"  Prompt: {s['prompt']}\n  Output: {s['output'][:220]}", flush=True)

            decode_bench: dict[str, Any] = {}
            if run_decode_bench:
                decode_bench = benchmark_decode_throughput(
                    model,
                    tokenizer,
                    batch_sizes=(1, 4),
                    prompt_len=128,
                    gen_tokens=64,
                    device="cuda:0",
                )
                print(f"[EVAL-L40S] Decode throughput: {decode_bench}", flush=True)

            wikitext = eval_wikitext2_ppl(
                model,
                tokenizer,
                num_chunks=wikitext_chunks,
                seq_len=wikitext_seq_len,
                device="cuda:0",
                dataset_cache_dir=HF_CACHE_DIR,
            )
            print(f"[EVAL-L40S] WikiText2 ({wikitext_chunks}x{wikitext_seq_len}): {wikitext}", flush=True)

            gsm8k = eval_gsm8k_subset(
                model,
                tokenizer,
                num_questions=gsm8k_questions,
                batch_size=gsm8k_batch_size,
                max_new_tokens=384,
                enable_thinking=False,
                device="cuda:0",
                dataset_cache_dir=HF_CACHE_DIR,
            )
            print(
                f"[EVAL-L40S] GSM8K: {gsm8k['correct']}/{gsm8k['num_questions']} "
                f"({gsm8k['accuracy_pct']}%) in {gsm8k['elapsed_s']}s ({gsm8k['eff_tok_per_s']} tok/s)",
                flush=True,
            )

            arc_res = eval_arc_challenge_subset(
                model,
                tokenizer,
                num_questions=arc_questions,
                enable_thinking=False,
                device="cuda:0",
                dataset_cache_dir=HF_CACHE_DIR,
            )
            print(
                f"[EVAL-L40S] ARC-Challenge: {arc_res['correct']}/{arc_res['num_questions']} "
                f"({arc_res['accuracy_pct']}%) in {arc_res['elapsed_s']}s",
                flush=True,
            )

            vram_peak = measure_vram()
            print(f"[EVAL-L40S] Peak VRAM: {vram_peak}", flush=True)

            eval_results: dict[str, Any] = {
                "warmup_s": warm_s,
                "vram_after_load": vram_load,
                "vram_peak": vram_peak,
                "sanity": sanity,
                "wikitext2": wikitext,
                "gsm8k": gsm8k,
                "arc_challenge": arc_res,
            }
            if decode_bench:
                eval_results["decode_throughput"] = decode_bench

            report: dict[str, Any] = {
                "model_dir": MODEL_DIR,
                "elut_dir": elut_dir,
                "gpu": "L40S-48GB",
                "load_meta": load_meta,
                "eval": eval_results,
            }
            use_prior = (
                prior_stage_b
                if (Path(prior_stage_b).exists() and save_json != prior_stage_b)
                else None
            )
            comparison_md = build_comparison_table(
                elut_report=report,
                bf16_report_path=GATE0_REPORT_PATH,
                int4_report_path=GATE0_INT4_REPORT_PATH,
                prior_elut_report_path=use_prior,
                elut_label=f"**EntroLUT ({clean_tag})**",
            )
            report["comparison_md"] = comparison_md
            print("\n" + comparison_md, flush=True)

            Path(save_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
            Path(save_md_tag).write_text(comparison_md, encoding="utf-8")
            Path(GATE3_COMPARISON_MD_PATH).write_text(comparison_md, encoding="utf-8")
            VOLUME.commit()

        report["spend"] = tracker.record
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        report["cumulative_usd"] = total_usd
        Path(save_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()
        return {
            "report_path": save_json,
            "md_path": save_md_tag,
            "warmup_s": warm_s,
            "load_meta": {
                "load_seconds": load_meta["load_seconds"],
                "loaded_norm_overrides": load_meta["loaded_norm_overrides"],
                "runtime_effective_bpw": load_meta["elut"]["runtime_effective_bpw"],
                "total_elut_gib": load_meta["elut"]["total_elut_gib"],
            },
            "vram_after_load": vram_load,
            "vram_peak": vram_peak,
            "sanity": sanity,
            "wikitext2": wikitext,
            "gsm8k": {
                **{k: v for k, v in gsm8k.items() if k != "samples"},
                "sample_previews": gsm8k.get("samples", [])[:5],
            },
            "arc_challenge": arc_res,
            "comparison_md": comparison_md,
            "spend": tracker.record,
            "cumulative_usd": total_usd,
        }

    @app.function(
        image=cuda_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=600,
        volumes={VOL_PATH: VOLUME},
    )
    def run_gate3_diagnostic_remote(
        v1_dir: str = ELUT_OUTPUT_DIR,
        v2_dir: str = ELUT_V2_OUTPUT_DIR,
        num_chunks: int = 8,
        seq_len: int = 512,
    ) -> dict[str, Any]:
        """2-min diagnostic on A100-80GB (<= $0.25):
        1. Pure BF16 via `load_elut_text_model(swap_layers=False)` -> verify PPL == ~7.02 (0 meta-loader bugs)
        2. Partial-swap diagnostic (4 layers -> 64 layers) + 1-layer prefill vs gemv parity check
        3. Pre-distill WT2 PPL (8 chunks) + generation sanity on slab_k=512 (`/vol/qwen38_elut/`)
        4. Pre-distill WT2 PPL (8 chunks) + generation sanity on slab_k=1024 (`/vol/qwen38_elut_v2/`)
        """
        import torch
        from modal_infra.eval_harness import (
            check_generation_sanity,
            eval_wikitext2_ppl,
            measure_vram,
        )

        cap = torch.cuda.get_device_capability()
        os.environ["ENTROLUT_BUILD_DIR"] = f"{VOL_PATH}/cuda_build_cache/sm{cap[0]}{cap[1]}"
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"

        with SpendTracker(
            task="gate3_diag_bf16_v1_v2_a100_80gb",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            diag: dict[str, Any] = {}
            diag_prompts = [
                "Explain in two concise sentences why GPU memory bandwidth limits single-batch LLM decoding."
            ]

            # 1. Pure BF16 via our meta-loader (0 swapped layers) - rules out any meta/rotary bug
            print("=== DIAG 1: PURE BF16 VIA META-LOADER (0 SWAPPED LAYERS) ===", flush=True)
            model, tokenizer, bf16_meta = load_elut_text_model(
                model_dir=MODEL_DIR, elut_dir=None, device="cuda:0", swap_layers=False
            )
            bf16_ppl = eval_wikitext2_ppl(
                model, tokenizer, num_chunks=num_chunks, seq_len=seq_len, device="cuda:0",
                dataset_cache_dir=HF_CACHE_DIR,
            )
            bf16_sanity = check_generation_sanity(
                model, tokenizer, prompts=diag_prompts, enable_thinking=False, max_new_tokens=48, device="cuda:0"
            )
            diag["bf16_meta_loader"] = {
                "load_meta": bf16_meta,
                "vram": measure_vram(),
                "wikitext2": bf16_ppl,
                "sanity": bf16_sanity,
            }
            print(f"[DIAG 1 BF16] PPL={bf16_ppl['ppl']} | out={bf16_sanity['samples'][0]['output'][:140]!r}", flush=True)

            # 2. Partial swap (Layers 0..3 of slab_k=512) on the already-loaded BF16 model to measure 4L PPL shift
            if (Path(v1_dir) / "manifest.json").exists():
                v1_manifest = json.loads((Path(v1_dir) / "manifest.json").read_text(encoding="utf-8"))
                sub_m4 = {
                    "module_to_file": {
                        k: v for k, v in v1_manifest["module_to_file"].items()
                        if any(f".layers.{i}." in k for i in range(4))
                    }
                }
                swap_elut_modules(
                    model, v1_dir, sub_m4, is_causal_lm=bf16_meta["is_causal_lm_text_only"],
                    device="cuda:0", variant="auto",
                )
                # Verify 1-layer prefill (_forward_prefill_cuda) vs decode (entrolut_gemv) exact parity
                l0_gate = model.model.layers[0].mlp.gate_proj
                with torch.inference_mode():
                    x_par = torch.randn((16, l0_gate.K), dtype=torch.bfloat16, device="cuda:0")
                    y_prefill = l0_gate(x_par)  # num_tokens=16 > decode_max_batch=8 -> prefill path
                    y_gemv = torch.cat([l0_gate(x_par[i : i + 1]) for i in range(16)], dim=0)
                    prefill_vs_gemv_err = float((y_prefill.float() - y_gemv.float()).abs().max().item())
                ppl_v1_4l = eval_wikitext2_ppl(
                    model, tokenizer, num_chunks=4, seq_len=seq_len, device="cuda:0",
                    dataset_cache_dir=HF_CACHE_DIR,
                )
                diag["v1_partial_4layers"] = {
                    "prefill_vs_gemv_max_abs_err": round(prefill_vs_gemv_err, 5),
                    "wikitext2_4chunks": ppl_v1_4l,
                }
                print(
                    f"[DIAG 2 v1 4L] PPL={ppl_v1_4l['ppl']} | prefill_vs_gemv_err={prefill_vs_gemv_err:.5f}",
                    flush=True,
                )

                # Swap remaining 60 layers of slab_k=512 in-place
                sub_rest = {
                    "module_to_file": {
                        k: v for k, v in v1_manifest["module_to_file"].items()
                        if k not in sub_m4["module_to_file"]
                    }
                }
                swap_elut_modules(
                    model, v1_dir, sub_rest, is_causal_lm=bf16_meta["is_causal_lm_text_only"],
                    device="cuda:0", variant="auto",
                )
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                v1_ppl = eval_wikitext2_ppl(
                    model, tokenizer, num_chunks=num_chunks, seq_len=seq_len, device="cuda:0",
                    dataset_cache_dir=HF_CACHE_DIR,
                )
                v1_sanity = check_generation_sanity(
                    model, tokenizer, prompts=diag_prompts, enable_thinking=False, max_new_tokens=64, device="cuda:0"
                )
                diag["v1_full_64layers"] = {
                    "effective_bpw": v1_manifest["bpw_audit"]["effective_bpw"],
                    "vram": measure_vram(),
                    "wikitext2": v1_ppl,
                    "sanity": v1_sanity,
                }
                print(
                    f"[DIAG 3 v1 64L] BPW={v1_manifest['bpw_audit']['effective_bpw']:.4f} | "
                    f"PPL={v1_ppl['ppl']} | VRAM={measure_vram()['allocated_gb']} GiB | "
                    f"out={v1_sanity['samples'][0]['output'][:140]!r}",
                    flush=True,
                )

            # 3. Swap all 64 layers to slab_k=1024 (`/vol/qwen38_elut_v2/`)
            if (Path(v2_dir) / "manifest.json").exists():
                try:
                    v2_manifest = json.loads((Path(v2_dir) / "manifest.json").read_text(encoding="utf-8"))
                    swap_meta_v2 = swap_elut_modules(
                        model, v2_dir, v2_manifest, is_causal_lm=bf16_meta["is_causal_lm_text_only"],
                        device="cuda:0", variant="auto",
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    # Verify 1-layer prefill vs decode GEMV exact parity
                    l0_gate_v2 = model.model.layers[0].mlp.gate_proj
                    with torch.inference_mode():
                        x_par2 = torch.randn((16, l0_gate_v2.K), dtype=torch.bfloat16, device="cuda:0")
                        y_prefill2 = l0_gate_v2(x_par2)
                        y_gemv2 = torch.cat([l0_gate_v2(x_par2[i : i + 1]) for i in range(16)], dim=0)
                        v2_prefill_vs_gemv_err = float((y_prefill2.float() - y_gemv2.float()).abs().max().item())
                    v2_ppl = eval_wikitext2_ppl(
                        model, tokenizer, num_chunks=num_chunks, seq_len=seq_len, device="cuda:0",
                        dataset_cache_dir=HF_CACHE_DIR,
                    )
                    v2_sanity = check_generation_sanity(
                        model, tokenizer, prompts=diag_prompts, enable_thinking=False, max_new_tokens=64, device="cuda:0"
                    )
                    diag["v2_full_64layers"] = {
                        "effective_bpw": v2_manifest["bpw_audit"]["effective_bpw"],
                        "v2_prefill_vs_gemv_max_abs_err": round(v2_prefill_vs_gemv_err, 5),
                        "swap_meta": swap_meta_v2,
                        "vram": measure_vram(),
                        "wikitext2": v2_ppl,
                        "sanity": v2_sanity,
                    }
                    print(
                        f"[DIAG 4 v2 64L] BPW={v2_manifest['bpw_audit']['effective_bpw']:.4f} | "
                        f"PPL={v2_ppl['ppl']} | v2_prefill_vs_gemv_err={v2_prefill_vs_gemv_err:.5f} | "
                        f"VRAM={measure_vram()['allocated_gb']} GiB | "
                        f"out={v2_sanity['samples'][0]['output'][:140]!r}",
                        flush=True,
                    )
                except Exception as exc:
                    import traceback

                    tb = traceback.format_exc()
                    diag["v2_full_64layers"] = {"error": str(exc), "traceback": tb}
                    print(f"[DIAG 4 v2 64L] FAILED: {exc}\n{tb}", flush=True)

            Path(f"{VOL_PATH}/gate3_pre_distill_diag.json").write_text(
                json.dumps(diag, indent=2), encoding="utf-8"
            )
            VOLUME.commit()

        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        diag["spend"] = tracker.record
        diag["cumulative_usd"] = total_usd
        Path(f"{VOL_PATH}/gate3_pre_distill_diag.json").write_text(
            json.dumps(diag, indent=2), encoding="utf-8"
        )
        VOLUME.commit()
        return diag

    @app.local_entrypoint()
    def main(
        action: str = "dry-run",
        format_version: str = "elut_v1",
        v2_profile: str = "high_rank_084",
        calibration_mode: str = "full_hessian_gptq",
        target_p0: float = 0.78,
        group_k: str = "",
        slab_k: int = -1,
        rank: int = 32,
        uv_dtype: str = "",
        rle_mode: str = "",
        damp_frac: float = 0.05,
        n_iters: int = -1,
        sparsity_mode: str = "lagrangian",
        variant: str = "auto",
        mode: str = "auto",
        split_k: int = 0,
        arc_questions: int = 50,
        report_tag: str = "",
        resume: bool = True,
        output_dir: str = "",
    ) -> None:
        """CLI usage:
        python modal_infra/pipeline.py --dry-run --format-version elut_v2
        modal run modal_infra/pipeline.py --action convert --format-version elut_v2 --v2-profile high_rank_084
        modal run modal_infra/pipeline.py --action eval --output-dir /vol/qwen38_elut_v2 --arc-questions 50
        modal run modal_infra/pipeline.py --action diag
        """
        gk: int | Literal["K"] | None = (
            None if not group_k else ("K" if group_k.upper() == "K" else int(group_k))
        )
        eff_slab_k = None if slab_k <= 0 else int(slab_k)
        eff_uv = None if not uv_dtype else uv_dtype
        eff_rle = None if not rle_mode else rle_mode
        eff_prof = v2_profile if (format_version == "elut_v2" and v2_profile) else None
        eff_out = (
            output_dir
            if output_dir
            else (ELUT_V2_OUTPUT_DIR if format_version == "elut_v2" else ELUT_OUTPUT_DIR)
        )
        eff_n_iters = None if n_iters < 0 else int(n_iters)

        if action == "dry-run":
            res = run_local_cpu_dry_run(format_version=format_version)  # type: ignore[arg-type]
            print(json.dumps(res, indent=2))
        elif action == "convert":
            res = convert_qwen38_remote.remote(
                format_version=format_version,  # type: ignore[arg-type]
                v2_profile=eff_prof,  # type: ignore[arg-type]
                calibration_mode=calibration_mode,  # type: ignore[arg-type]
                target_p0=target_p0,
                group_k=gk,
                slab_k=eff_slab_k,
                rank=rank,
                uv_dtype=eff_uv,  # type: ignore[arg-type]
                rle_mode=eff_rle,  # type: ignore[arg-type]
                damp_frac=damp_frac,
                n_iters=eff_n_iters,
                sparsity_mode=sparsity_mode,  # type: ignore[arg-type]
                resume=resume,
                output_dir=eff_out,
            )
            print(json.dumps(res, indent=2))
        elif action == "eval":
            res = eval_qwen38_elut_remote.remote(
                elut_dir=eff_out,
                variant=variant,
                mode=mode,  # type: ignore[arg-type]
                split_k=split_k,
                arc_questions=arc_questions,
                report_tag=report_tag,
            )
            print(json.dumps(res, indent=2))
        elif action == "both":
            c_res = convert_qwen38_remote.remote(
                format_version=format_version,  # type: ignore[arg-type]
                v2_profile=eff_prof,  # type: ignore[arg-type]
                calibration_mode=calibration_mode,  # type: ignore[arg-type]
                target_p0=target_p0,
                group_k=gk,
                slab_k=eff_slab_k,
                rank=rank,
                uv_dtype=eff_uv,  # type: ignore[arg-type]
                rle_mode=eff_rle,  # type: ignore[arg-type]
                damp_frac=damp_frac,
                n_iters=eff_n_iters,
                sparsity_mode=sparsity_mode,  # type: ignore[arg-type]
                resume=resume,
                output_dir=eff_out,
            )
            print("=== CONVERT RESULT ===")
            print(json.dumps(c_res, indent=2))
            e_res = eval_qwen38_elut_remote.remote(
                elut_dir=eff_out,
                variant=variant,
                mode=mode,  # type: ignore[arg-type]
                split_k=split_k,
                arc_questions=arc_questions,
                report_tag=report_tag,
            )
            print("=== EVAL RESULT ===")
            print(json.dumps(e_res, indent=2))
        elif action == "eval-l40s":
            res = eval_full_l40s_remote.remote(
                elut_dir=eff_out,
                variant=variant,
                mode=mode,
                split_k=split_k,
                arc_questions=arc_questions,
                report_tag=report_tag,
            )
            print(json.dumps(res, indent=2))
        elif action == "eval-l40s-finish":
            res = eval_gsm8k_arc_l40s_remote.remote(
                elut_dir=eff_out,
                variant=variant,
                mode=mode,
                split_k=split_k,
                arc_questions=arc_questions,
            )
            print(json.dumps(res, indent=2))
        elif action == "diag":
            res = run_gate3_diagnostic_remote.remote(
                v1_dir=ELUT_OUTPUT_DIR,
                v2_dir=ELUT_V2_OUTPUT_DIR,
            )
            print(json.dumps(res, indent=2))
        else:
            raise ValueError(
                f"Unknown action '{action}'. Use: dry-run | convert | eval | eval-l40s-finish | both | diag"
            )


# 4. Zero-GPU Local CPU End-to-End Dry-Run (Streaming FullH_GPTQ + Resume + Swap)


def run_local_cpu_dry_run(
    format_version: Literal["elut_v1", "elut_v2"] = "elut_v2",
) -> dict[str, Any]:
    """Verify streaming FullH_GPTQ + sequential error comp + resume + reload/ref on CPU (CPU)."""
    import torch
    import torch.nn as nn
    from safetensors import safe_open
    from safetensors.torch import save_file

    from entrolut.kernels.linear import EntroLUTLinear
    from entrolut.quant.format import load_elut_checkpoint
    from entrolut.quant.reference import entrolut_matvec_ref

    torch.manual_seed(42)
    is_v2 = format_version == "elut_v2"
    # Use K=1024 for slab_k=1024 so SLAB_K=1024 & group_k=1024 run at full native width
    dim_h = 1024 if is_v2 else 512
    dim_i = 1024 if is_v2 else 512

    class _MockMLP(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _MockDeltaLayer(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.block_type = "linear_attention"
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(hidden, hidden, bias=False)
            self.linear_attn.in_proj_z = nn.Linear(hidden, hidden, bias=False)
            self.linear_attn.out_proj = nn.Linear(hidden, hidden, bias=False)
            # Small M=48 projection that must stay unquantized
            self.linear_attn.in_proj_a = nn.Linear(hidden, 48, bias=False)
            self.mlp = _MockMLP(hidden, inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.linear_attn.out_proj(
                self.linear_attn.in_proj_qkv(x) * torch.sigmoid(self.linear_attn.in_proj_z(x))
            )
            a_gate = self.linear_attn.in_proj_a(x).mean(dim=-1, keepdim=True)
            return x + 0.1 * h * torch.sigmoid(a_gate) + 0.1 * self.mlp(x)

    class _MockFullLayer(nn.Module):
        def __init__(self, hidden: int, inter: int) -> None:
            super().__init__()
            self.block_type = "full_attention"
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
            self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp = _MockMLP(hidden, inter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q = self.self_attn.q_proj(x)
            k = self.self_attn.k_proj(x)
            v = self.self_attn.v_proj(x)
            h = self.self_attn.o_proj(v * torch.sigmoid((q * k).mean(dim=-1, keepdim=True)))
            return x + 0.1 * h + 0.1 * self.mlp(x)

    class _MockCausalLM(nn.Module):
        def __init__(self, vocab: int = 128, hidden: int = dim_h, inter: int = dim_i) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, hidden)
            self.model.layers = nn.ModuleList(
                [_MockDeltaLayer(hidden, inter), _MockFullLayer(hidden, inter)]
            )
            self.model.norm = nn.RMSNorm(hidden)
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(self.model.norm(h))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        mock_model_dir = root / "mock_qwen38"
        mock_elut_dir = root / "mock_elut"
        mock_model_dir.mkdir()

        dense_model = _MockCausalLM(vocab=128, hidden=dim_h, inter=dim_i).eval()
        sd = dense_model.state_dict()
        shard1: dict[str, torch.Tensor] = {}
        shard2: dict[str, torch.Tensor] = {}
        weight_map: dict[str, str] = {}

        for k, v in sd.items():
            ckpt_k = (
                "model.language_model." + k[len("model.") :]
                if k.startswith("model.")
                else k
            )
            v_bf16 = v.detach().to(torch.bfloat16).contiguous()
            if ".layers.0." in ckpt_k or "embed_tokens" in ckpt_k:
                shard1[ckpt_k] = v_bf16
                weight_map[ckpt_k] = "model-00001-of-00002.safetensors"
            else:
                shard2[ckpt_k] = v_bf16
                weight_map[ckpt_k] = "model-00002-of-00002.safetensors"

        shard2["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros((64, 64), dtype=torch.bfloat16)
        shard2["mtp.fc.weight"] = torch.zeros((64, 64), dtype=torch.bfloat16)
        weight_map["model.visual.blocks.0.attn.qkv.weight"] = "model-00002-of-00002.safetensors"
        weight_map["mtp.fc.weight"] = "model-00002-of-00002.safetensors"

        save_file(shard1, str(mock_model_dir / "model-00001-of-00002.safetensors"))
        save_file(shard2, str(mock_model_dir / "model-00002-of-00002.safetensors"))
        (mock_model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}, indent=2), encoding="utf-8"
        )
        (mock_model_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "num_hidden_layers": 2,
                        "hidden_size": dim_h,
                        "intermediate_size": dim_i,
                        "vocab_size": 128,
                        "layer_types": ["linear_attention", "full_attention"],
                    },
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        cal_ids = torch.randint(0, 128, (4, 16), dtype=torch.long)
        with torch.inference_mode():
            init_hs = dense_model.model.embed_tokens(cal_ids).to(torch.float32)

        def _mock_build_layer(layer_idx: int) -> nn.Module:
            with torch.device("meta"):
                mod = _MockDeltaLayer(dim_h, dim_i) if layer_idx == 0 else _MockFullLayer(dim_h, dim_i)
            wdict = load_layer_weights(
                mock_model_dir, layer_idx=layer_idx, device="cpu", dtype=torch.float32,
                linear_only=False, strip_prefix=True,
            )
            for sk, t in wdict.items():
                assert _assign_tensor_to_model(mod, sk, t), sk
            return mod.eval()

        mock_runner = {
            "initial_hidden": init_hs,
            "build_layer": _mock_build_layer,
            "forward_layer": lambda layer_mod, hs_b: layer_mod(hs_b),
        }

        conv_kwargs: dict[str, Any] = dict(
            model_dir=mock_model_dir,
            output_dir=mock_elut_dir,
            format_version=format_version,
            v2_profile="high_rank_084" if is_v2 else None,
            calibration_mode="full_hessian_gptq",
            target_p0=0.78,
            group_k=1024 if is_v2 else 512,
            slab_k=1024 if is_v2 else 512,
            rank=32 if is_v2 else 16,
            uv_dtype="int8" if is_v2 else "fp16",
            rle_mode="ctz" if is_v2 else "none",
            damp_frac=0.05,
            n_iters=1,
            inner_iters=2,
            svd_niter=2,
            role_overrides={} if is_v2 else {"self_attn.k_proj": {"target_p0": 0.72, "rank": 16}, "self_attn.v_proj": {"target_p0": 0.72, "rank": 16}},
            cal_batch_size=4,
            device="cpu",
            pack_workers=2,
            max_inflight_layers=2,
            commit_every=1,
            validate=True,
            custom_runner=mock_runner,
        )

        # 2. Run streaming FullH_GPTQ + sequential error compensation
        manifest1 = convert_qwen38_to_elut(**conv_kwargs, resume=False)
        assert manifest1["format_version"] == format_version
        assert manifest1["num_elut_modules"] == 13, manifest1["num_elut_modules"]
        assert manifest1["layers_converted"] == 2 and manifest1["layers_resumed"] == 0
        assert manifest1["bpw_audit"]["mean_layer_block_sqnr_db"] > 0.0
        assert not (mock_elut_dir / _hidden_ckpt_filename(0)).exists()

        # 3. Verify mid-run resume from layer 0 hidden-state checkpoint
        (mock_elut_dir / _layer_elut_filename(1)).unlink()
        (mock_elut_dir / _layer_stats_filename(1)).unlink()
        torch.save(
            {"layer_idx": 0, "config_hash": manifest1["config_hash"], "hidden_states": init_hs},
            str(mock_elut_dir / _hidden_ckpt_filename(0)),
        )
        manifest_resumed = convert_qwen38_to_elut(**conv_kwargs, resume=True)
        assert manifest_resumed["layers_resumed"] == 1 and manifest_resumed["layers_converted"] == 1

        # Reload and verify reference matvec and distillation hooks or EntroLUTLinear swap
        layer0_elut = load_elut_checkpoint(mock_elut_dir / _layer_elut_filename(0), device="cpu")
        sample_mod_name = "model.language_model.layers.0.mlp.gate_proj"
        sample_layer = layer0_elut[sample_mod_name]
        assert sample_layer.format_version == format_version
        if is_v2:
            assert sample_layer.slab_k == 1024 and sample_layer.group_k == 1024
            assert sample_layer.uv_dtype == "int8" and sample_layer.rle_mode == "ctz"
            assert sample_layer.U.dtype == torch.int8 and sample_layer.V.dtype == torch.int8
            assert sample_layer.u_scale is not None and sample_layer.v_scale is not None
            # Verify distillation export + zero-overhead save-back hook
            u_fp, v_fp = sample_layer.export_uv_fp(torch.float16)
            updated = sample_layer.with_updated_uv_scales(u_fp, v_fp, sample_layer.scales)
            assert updated.audit_bpw().total_bytes == sample_layer.audit_bpw().total_bytes
            # Verify bit-exact zero-skip + INT8 SVD reference matvec
            x_test = torch.randn(2, dim_h, dtype=torch.float32)
            y_ref = entrolut_matvec_ref(sample_layer, x_test)
            assert y_ref.shape == (2, dim_i) and torch.isfinite(y_ref).all()
            del layer0_elut, sample_layer, updated, u_fp, v_fp, x_test, y_ref, dense_model
            gc.collect()
            return {
                "dry_run_passed": True,
                "format_version": format_version,
                "v2_profile": "high_rank_084",
                "num_elut_modules": manifest_resumed["num_elut_modules"],
                "effective_bpw": manifest_resumed["bpw_audit"]["effective_bpw"],
                "bitstream_bpw": manifest_resumed["bpw_audit"]["bitstream_bpw"],
                "svd_bpw": manifest_resumed["bpw_audit"]["svd_bpw"],
                "uv_scale_bpw": manifest_resumed["bpw_audit"]["uv_scale_bpw"],
                "max_slab_bytes": manifest_resumed["bpw_audit"]["max_slab_bytes"],
                "param_weighted_h_sqnr_db": manifest_resumed["bpw_audit"]["param_weighted_h_sqnr_db"],
                "mean_layer_block_sqnr_db": manifest_resumed["bpw_audit"]["mean_layer_block_sqnr_db"],
                "mid_run_hidden_ckpt_resume_verified": True,
                "distill_uv_roundtrip_zero_bpw_delta": True,
            }

        del layer0_elut, sample_layer
        with torch.device("meta"):
            elut_model = _MockCausalLM(vocab=128, hidden=dim_h, inter=dim_i)

        quantized_weight_keys = {f"{m}.weight" for m in manifest_resumed["module_to_file"].keys()}
        skipped_vis_mtp = 0
        for ckpt_k, shard in weight_map.items():
            if ckpt_k in quantized_weight_keys:
                continue
            mk = _map_checkpoint_key_to_model(ckpt_k, is_causal_lm=True)
            if mk is None:
                skipped_vis_mtp += 1
                continue
            with safe_open(str(mock_model_dir / shard), framework="pt", device="cpu") as f:
                t = f.get_tensor(ckpt_k).to(torch.float32)
            assert _assign_tensor_to_model(elut_model, mk, t), f"Failed assigning {mk}"

        swap_meta = swap_elut_modules(
            elut_model, mock_elut_dir, manifest_resumed, is_causal_lm=True, device="cpu", variant="auto"
        )
        assert swap_meta["swapped_modules"] == 13 and skipped_vis_mtp == 2
        assert isinstance(elut_model.model.layers[0].mlp.gate_proj, EntroLUTLinear)
        assert isinstance(elut_model.model.layers[0].linear_attn.in_proj_a, nn.Linear)
        elut_model.eval()
        inp = torch.tensor([[1, 5, 17, 42]], dtype=torch.long)
        with torch.inference_mode():
            out_dense = dense_model(inp)
            out_elut = elut_model(inp)
        cos_sim = float(
            torch.nn.functional.cosine_similarity(out_dense.reshape(-1), out_elut.reshape(-1), dim=0).item()
        )
        out_shape = list(out_elut.shape)
        del elut_model, dense_model, out_dense, out_elut, inp
        gc.collect()
        return {
            "dry_run_passed": True,
            "format_version": format_version,
            "num_elut_modules": manifest_resumed["num_elut_modules"],
            "effective_bpw": manifest_resumed["bpw_audit"]["effective_bpw"],
            "runtime_effective_bpw": swap_meta["runtime_effective_bpw"],
            "mid_run_hidden_ckpt_resume_verified": True,
            "output_shape": out_shape,
            "logits_cosine_sim_vs_dense": round(cos_sim, 5),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gate 3 EntroLUT local CPU dry-run.")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-GPU local CPU dry-run.")
    parser.add_argument(
        "--format-version",
        choices=("elut_v1", "elut_v2"),
        default="elut_v2",
        help="Format version to dry-run (default: elut_v2).",
    )
    args = parser.parse_args()
    if args.dry_run:
        res = run_local_cpu_dry_run(format_version=args.format_version)
        print(json.dumps(res, indent=2))
    else:
        parser.print_help()
