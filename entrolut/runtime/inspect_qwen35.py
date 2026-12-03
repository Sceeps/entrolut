"""Checkpoint and backend inspection helper for Qwen3.8-27B."""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import modal
from modal_infra.modal_app import MODEL_DIR, VOL_PATH, VOLUME, SpendTracker, cuda_image

app = modal.App("entrolut-runtime-inspect")


@app.function(
    image=cuda_image,
    cpu=2.0,
    memory=4096,
    timeout=120,
    volumes={VOL_PATH: VOLUME},
)
def inspect_qwen35_and_mtp() -> dict[str, Any]:
    from modal_infra.model_loader import load_model_index, read_safetensors_header

    with SpendTracker(
        task="runtime_cpu_inspect_qwen35_mtp",
        gpu="CPU",
        cpu=2.0,
        memory_gb=4.0,
        commit_volume=VOLUME,
    ):
        model_dir = Path(MODEL_DIR)
        config, index = load_model_index(model_dir)
        weight_map: dict[str, str] = index["weight_map"]

        # 1. Exact MTP tensors (keys, shapes, dtypes, shards)
        mtp_shards = sorted({shard for k, shard in weight_map.items() if k.startswith("mtp.")})
        mtp_headers = {s: read_safetensors_header(model_dir / s) for s in mtp_shards}
        mtp_tensors: dict[str, Any] = {}
        for k in sorted(k for k in weight_map if k.startswith("mtp.")):
            s = weight_map[k]
            meta = mtp_headers[s][k]
            mtp_tensors[k] = {
                "shard": s,
                "shape": meta["shape"],
                "dtype": meta["dtype"],
                "nbytes": meta["data_offsets"][1] - meta["data_offsets"][0],
            }

        # 2. Sample layer 0 (linear_attn) & layer 3 (full_attn) tensor shapes
        sample_layers: dict[str, Any] = {}
        for lidx in (0, 3):
            prefix = f"model.language_model.layers.{lidx}."
            l_shards = sorted({shard for k, shard in weight_map.items() if k.startswith(prefix)})
            l_hdrs = {s: read_safetensors_header(model_dir / s) for s in l_shards}
            sample_layers[str(lidx)] = {
                k[len(prefix):]: {
                    "shape": l_hdrs[weight_map[k]][k]["shape"],
                    "dtype": l_hdrs[weight_map[k]][k]["dtype"],
                }
                for k in sorted(k for k in weight_map if k.startswith(prefix))
            }

        # 3. Inspect transformers modeling_qwen3_5.py
        from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

        src_path = Path(inspect.getfile(mq))
        src_text = src_path.read_text(encoding="utf-8")

        class_sources: dict[str, str] = {}
        for name in (
            "Qwen3_5RMSNorm",
            "Qwen3_5RMSNormGated",
            "Qwen3_5TextRotaryEmbedding",
            "Qwen3_5DynamicCache",
            "Qwen3_5GatedDeltaNet",
            "Qwen3_5Attention",
            "Qwen3_5MLP",
            "Qwen3_5DecoderLayer",
            "Qwen3_5TextModel",
            "Qwen3_5ForCausalLM",
            "torch_recurrent_gated_delta_rule",
            "torch_causal_conv1d_update",
            "apply_rotary_pos_emb",
        ):
            obj = getattr(mq, name, None)
            if obj is not None:
                try:
                    class_sources[name] = inspect.getsource(obj)
                except Exception as exc:
                    class_sources[name] = f"ERR: {exc}"
            else:
                class_sources[name] = "NOT_FOUND"

        # Check all symbols containing 'mtp' or 'MTP' in modeling_qwen3_5
        mtp_symbols = [s for s in dir(mq) if "mtp" in s.lower()]

        # 4. Inspect fla 0.6.0 APIs
        fla_info: dict[str, Any] = {}
        try:
            import fla
            import fla.ops.gated_delta_rule as gdr

            fla_info["fla_version"] = getattr(fla, "__version__", "unknown")
            fla_info["gdr_exports"] = [s for s in dir(gdr) if not s.startswith("_")]
            for fn_name in ("fused_recurrent_gated_delta_rule", "chunk_gated_delta_rule"):
                fn = getattr(gdr, fn_name, None)
                if fn is not None:
                    fla_info[f"{fn_name}_sig"] = str(inspect.signature(fn))
                    fla_info[f"{fn_name}_doc"] = (fn.__doc__ or "")[:2000]
            try:
                import fla.modules.convolution as fconv

                fla_info["fla_conv_exports"] = [s for s in dir(fconv) if not s.startswith("_")]
                for cname in ("causal_conv1d", "causal_conv1d_update", "ShortConvolution"):
                    cobj = getattr(fconv, cname, None)
                    if cobj is not None:
                        fla_info[f"fla_conv_{cname}_sig"] = str(inspect.signature(cobj))
            except Exception as exc:
                fla_info["fla_conv_err"] = str(exc)
        except Exception as exc:
            fla_info["error"] = str(exc)

        # 5. Check transformers Hub kernel flags
        tf_flags = {
            "is_fast_path_available": getattr(mq, "is_fast_path_available", None),
            "causal_conv1d_fn": str(getattr(mq, "causal_conv1d_fn", None)),
            "causal_conv1d_update": str(getattr(mq, "causal_conv1d_update", None)),
            "chunk_gated_delta_rule": str(getattr(mq, "chunk_gated_delta_rule", None)),
            "fused_recurrent_gated_delta_rule": str(getattr(mq, "fused_recurrent_gated_delta_rule", None)),
            "src_path": str(src_path),
            "src_lines": len(src_text.splitlines()),
            "mtp_symbols": mtp_symbols,
        }

        # 6. Check existing /vol artifacts
        vol_files = sorted(p.name for p in Path(VOL_PATH).iterdir())

        return {
            "config": config,
            "mtp_tensors": mtp_tensors,
            "sample_layers": sample_layers,
            "tf_flags": tf_flags,
            "fla_info": fla_info,
            "class_sources": class_sources,
            "vol_files": vol_files,
        }


@app.local_entrypoint()
def main(out_json: str = "") -> None:
    res = inspect_qwen35_and_mtp.remote()
    if out_json:
        Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved inspection JSON to {out_json}")
    else:
        print("=== VOL FILES ===", res["vol_files"])
        print("=== TF FLAGS ===", json.dumps(res["tf_flags"], indent=2))
        print("=== CONFIG (text_config) ===", json.dumps(res["config"].get("text_config", res["config"]), indent=2))
        print("=== MTP TENSORS ===", json.dumps(res["mtp_tensors"], indent=2))
        print("=== SAMPLE LAYERS ===", json.dumps(res["sample_layers"], indent=2))
        print("=== FLA INFO ===", json.dumps(res["fla_info"], indent=2))
