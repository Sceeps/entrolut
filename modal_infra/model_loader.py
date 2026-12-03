"""Sharded safetensors weight loader and parameter inventory for Qwen3.8-27B."""

from __future__ import annotations

import json
import math
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator

LAYER_KEY_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")

DTYPE_NBYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E5M2": 1,
    "F8_E4M3": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def read_safetensors_header(shard_path: str | Path) -> dict[str, Any]:
    """Read the JSON metadata header of a.safetensors file without loading tensor data."""
    shard_path = Path(shard_path)
    with shard_path.open("rb") as f:
        header_len_bytes = f.read(8)
        if len(header_len_bytes) != 8:
            raise ValueError(f"Truncated safetensors file (cannot read header length): {shard_path}")
        (header_len,) = struct.unpack("<Q", header_len_bytes)
        if header_len <= 0 or header_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {header_len} in {shard_path}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors header in {shard_path}")
    return json.loads(header_bytes.decode("utf-8"))


def load_model_index(model_dir: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load config.json and model.safetensors.index.json from a local model directory."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    index_path = model_dir / "model.safetensors.index.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing config.json at {config_path}")
    if not index_path.exists():
        raise FileNotFoundError(f"Missing model.safetensors.index.json at {index_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    index = json.loads(index_path.read_text(encoding="utf-8"))
    return config, index


def verify_shards(
    model_dir: str | Path,
    expected_num_shards: int = 18,
    check_headers: bool = True,
) -> dict[str, Any]:
    """Verify all safetensors shards exist, are non-empty, and contain every mapped key."""
    model_dir = Path(model_dir)
    config, index = load_model_index(model_dir)
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    missing_shards: list[str] = []
    empty_shards: list[str] = []
    header_errors: list[str] = []
    missing_keys: list[str] = []
    shard_sizes: dict[str, int] = {}

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, s in weight_map.items():
        shard_to_keys[s].append(k)

    for shard in shards:
        shard_path = model_dir / shard
        if not shard_path.exists():
            missing_shards.append(shard)
            continue
        size = shard_path.stat().st_size
        shard_sizes[shard] = size
        if size <= 8:
            empty_shards.append(shard)
            continue
        if check_headers:
            try:
                header = read_safetensors_header(shard_path)
                header_len = struct.unpack("<Q", shard_path.open("rb").read(8))[0]
                data_section_size = size - 8 - header_len
                for k in shard_to_keys[shard]:
                    if k not in header:
                        missing_keys.append(f"{shard}:{k}")
                    else:
                        end_offset = header[k]["data_offsets"][1]
                        if end_offset > data_section_size:
                            header_errors.append(
                                f"{shard}:{k} offset {end_offset} > data_size {data_section_size}"
                            )
            except Exception as exc:
                header_errors.append(f"{shard}: {exc}")

    ok = (
        len(shards) == expected_num_shards
        and not missing_shards
        and not empty_shards
        and not header_errors
        and not missing_keys
    )
    return {
        "ok": ok,
        "model_dir": str(model_dir),
        "architectures": config.get("architectures", []),
        "model_type": config.get("model_type"),
        "num_shards_found": len(shards),
        "expected_num_shards": expected_num_shards,
        "num_mapped_keys": len(weight_map),
        "total_shard_bytes": sum(shard_sizes.values()),
        "total_shard_gb": round(sum(shard_sizes.values()) / (1024**3), 3),
        "missing_shards": missing_shards,
        "empty_shards": empty_shards,
        "missing_keys_count": len(missing_keys),
        "header_errors": header_errors[:10],
    }


def _classify_non_layer_key(key: str) -> str:
    if key.startswith("model.language_model.embed_tokens"):
        return "embed_tokens"
    if key.startswith("lm_head"):
        return "lm_head"
    if key.startswith("model.language_model.norm"):
        return "final_norm"
    if key.startswith("model.visual"):
        return "visual"
    if key.startswith("mtp."):
        return "mtp"
    return "other"


def inventory_model(model_dir: str | Path) -> dict[str, Any]:
    """Build a complete shape, dtype, shard, and parameter count inventory across all 64 layers.

    Uses zero-copy safetensors header reads (runs in <1s with negligible RAM).
    """
    model_dir = Path(model_dir)
    config, index = load_model_index(model_dir)
    text_cfg = config.get("text_config", config)
    layer_types: list[str] = text_cfg.get("layer_types", [])
    num_layers: int = int(text_cfg.get("num_hidden_layers", len(layer_types)))
    weight_map: dict[str, str] = index["weight_map"]
    shards = sorted(set(weight_map.values()))

    headers: dict[str, dict[str, Any]] = {}
    shard_file_bytes: dict[str, int] = {}
    for shard in shards:
        p = model_dir / shard
        shard_file_bytes[shard] = p.stat().st_size
        headers[shard] = read_safetensors_header(p)

    layers: list[dict[str, Any]] = [
        {
            "layer_idx": i,
            "layer_type": layer_types[i] if i < len(layer_types) else "unknown",
            "shards": [],
            "tensors": {},
            "total_params": 0,
            "linear_2d_params": 0,
            "entrolut_eligible_params": 0,
            "total_bytes": 0,
        }
        for i in range(num_layers)
    ]

    non_layer_groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"num_tensors": 0, "total_params": 0, "total_bytes": 0, "sample_shapes": {}}
    )
    shape_by_role: dict[tuple[str, str, tuple[int, ...], str], int] = defaultdict(int)
    shape_totals: dict[tuple[int, ...], dict[str, Any]] = {}

    total_params = 0
    total_tensor_bytes = 0
    all_layer_linear_2d_params = 0
    all_layer_entrolut_eligible_params = 0

    for key in sorted(weight_map.keys()):
        shard = weight_map[key]
        meta = headers[shard][key]
        shape = tuple(int(d) for d in meta["shape"])
        dtype = str(meta["dtype"])
        numel = math.prod(shape) if shape else 1
        nbytes = int(meta["data_offsets"][1] - meta["data_offsets"][0])

        total_params += numel
        total_tensor_bytes += nbytes

        m = LAYER_KEY_RE.match(key)
        if m:
            layer_idx = int(m.group(1))
            short_name = m.group(2)
            layer = layers[layer_idx]
            if shard not in layer["shards"]:
                layer["shards"].append(shard)

            is_linear_2d = len(shape) == 2 and short_name.endswith(".weight")
            div_32_256 = is_linear_2d and (shape[0] % 32 == 0) and (shape[1] % 256 == 0)
            div_1024 = is_linear_2d and (shape[0] % 1024 == 0) and (shape[1] % 1024 == 0)

            layer["tensors"][short_name] = {
                "full_key": key,
                "shape": list(shape),
                "dtype": dtype,
                "numel": numel,
                "nbytes": nbytes,
                "shard": shard,
                "is_linear_2d": is_linear_2d,
                "entrolut_eligible": div_32_256,
                "div_1024": div_1024,
            }
            layer["total_params"] += numel
            layer["total_bytes"] += nbytes
            if is_linear_2d:
                layer["linear_2d_params"] += numel
                all_layer_linear_2d_params += numel
                if div_32_256:
                    layer["entrolut_eligible_params"] += numel
                    all_layer_entrolut_eligible_params += numel
                shape_by_role[(layer["layer_type"], short_name, shape, dtype)] += 1
                if shape not in shape_totals:
                    shape_totals[shape] = {
                        "shape": list(shape),
                        "M": shape[0],
                        "K": shape[1],
                        "count": 0,
                        "total_params": 0,
                        "entrolut_eligible": div_32_256,
                        "div_1024": div_1024,
                        "roles": set(),
                    }
                shape_totals[shape]["count"] += 1
                shape_totals[shape]["total_params"] += numel
                shape_totals[shape]["roles"].add(short_name)
        else:
            grp = _classify_non_layer_key(key)
            g = non_layer_groups[grp]
            g["num_tensors"] += 1
            g["total_params"] += numel
            g["total_bytes"] += nbytes
            if len(g["sample_shapes"]) < 8:
                g["sample_shapes"][key] = {"shape": list(shape), "dtype": dtype, "numel": numel}

    linear_by_role = [
        {
            "layer_type": lt,
            "name": name,
            "shape": list(shape),
            "dtype": dtype,
            "count": count,
            "params_each": math.prod(shape),
            "total_params": math.prod(shape) * count,
            "entrolut_eligible": (shape[0] % 32 == 0) and (shape[1] % 256 == 0),
            "div_1024": (shape[0] % 1024 == 0) and (shape[1] % 1024 == 0),
        }
        for (lt, name, shape, dtype), count in sorted(
            shape_by_role.items(), key=lambda kv: (-math.prod(kv[0][2]) * kv[1], kv[0])
        )
    ]

    unique_linear_shapes = [
        {
            "shape": info["shape"],
            "M": info["M"],
            "K": info["K"],
            "count": info["count"],
            "total_params": info["total_params"],
            "pct_of_eligible": round(
                100.0 * info["total_params"] / max(1, all_layer_entrolut_eligible_params), 2
            ),
            "entrolut_eligible": info["entrolut_eligible"],
            "div_1024": info["div_1024"],
            "roles": sorted(info["roles"]),
        }
        for info in sorted(shape_totals.values(), key=lambda x: -x["total_params"])
    ]

    return {
        "model_dir": str(model_dir),
        "architectures": config.get("architectures", []),
        "model_type": config.get("model_type"),
        "text_model_type": text_cfg.get("model_type"),
        "num_layers": num_layers,
        "num_linear_attn_layers": layer_types.count("linear_attention"),
        "num_full_attn_layers": layer_types.count("full_attention"),
        "hidden_size": text_cfg.get("hidden_size"),
        "intermediate_size": text_cfg.get("intermediate_size"),
        "vocab_size": text_cfg.get("vocab_size"),
        "num_shards": len(shards),
        "num_total_tensors": len(weight_map),
        "total_file_bytes": sum(shard_file_bytes.values()),
        "total_file_gb": round(sum(shard_file_bytes.values()) / (1024**3), 3),
        "total_tensor_bytes": total_tensor_bytes,
        "total_params": total_params,
        "total_params_b": round(total_params / 1e9, 4),
        "layer_linear_2d_params": all_layer_linear_2d_params,
        "layer_linear_2d_params_b": round(all_layer_linear_2d_params / 1e9, 4),
        "entrolut_eligible_linear_params": all_layer_entrolut_eligible_params,
        "entrolut_eligible_linear_params_b": round(all_layer_entrolut_eligible_params / 1e9, 4),
        "linear_by_role": linear_by_role,
        "unique_linear_shapes": unique_linear_shapes,
        "non_layer_groups": dict(non_layer_groups),
        "layers": layers,
    }


def iter_layer_linear_specs(
    model_dir: str | Path,
    eligible_only: bool = True,
    layer_indices: list[int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield metadata specs for 2D linear weights across the 64 transformer layers."""
    inv = inventory_model(model_dir)
    selected = set(layer_indices) if layer_indices is not None else None
    for layer in inv["layers"]:
        idx = layer["layer_idx"]
        if selected is not None and idx not in selected:
            continue
        for short_name, meta in layer["tensors"].items():
            if not meta["is_linear_2d"]:
                continue
            if eligible_only and not meta["entrolut_eligible"]:
                continue
            yield {
                "layer_idx": idx,
                "layer_type": layer["layer_type"],
                "short_name": short_name,
                **meta,
            }


def load_layer_weights(
    model_dir: str | Path,
    layer_idx: int,
    device: str = "cpu",
    dtype: Any = None,
    linear_only: bool = False,
    strip_prefix: bool = True,
) -> dict[str, Any]:
    """Load all weights for transformer layer `layer_idx` directly from the minimal shard set.

    Args:
        model_dir: Path to cached Qwen3.8-27B directory (e.g., `/vol/qwen3.8-27b`).
        layer_idx: Transformer layer index in `[0, 63]`.
        device: Target PyTorch device string (e.g., `"cpu"`, `"cuda:0"`).
        dtype: Optional `torch.dtype` cast (e.g., `torch.float32`, `torch.bfloat16`).
        linear_only: If True, load only 2D `*.weight` linear projection matrices.
        strip_prefix: If True, keys are relative (`mlp.gate_proj.weight`), else full keys.

    Returns:
        Dictionary mapping weight name -> `torch.Tensor`.
    """
    import torch
    from safetensors import safe_open

    model_dir = Path(model_dir)
    _, index = load_model_index(model_dir)
    weight_map: dict[str, str] = index["weight_map"]
    prefix = f"model.language_model.layers.{layer_idx}."

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for full_key, shard in weight_map.items():
        if full_key.startswith(prefix):
            shard_to_keys[shard].append(full_key)

    if not shard_to_keys:
        raise KeyError(f"No weights found for layer_idx={layer_idx} (prefix '{prefix}') in {model_dir}")

    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    weights: dict[str, torch.Tensor] = {}
    for shard, keys in sorted(shard_to_keys.items()):
        shard_path = model_dir / shard
        with safe_open(str(shard_path), framework="pt", device=device) as f:
            for full_key in sorted(keys):
                short_key = full_key[len(prefix) :]
                if linear_only and not short_key.endswith(".weight"):
                    continue
                tensor = f.get_tensor(full_key)
                if linear_only and tensor.ndim != 2:
                    continue
                if dtype is not None and tensor.dtype != dtype:
                    tensor = tensor.to(dtype=dtype)
                out_key = short_key if strip_prefix else full_key
                weights[out_key] = tensor

    return weights


def load_tensor(
    model_dir: str | Path,
    full_key: str,
    device: str = "cpu",
    dtype: Any = None,
) -> Any:
    """Load a single tensor by exact full key from its safetensors shard."""
    import torch
    from safetensors import safe_open

    model_dir = Path(model_dir)
    _, index = load_model_index(model_dir)
    weight_map: dict[str, str] = index["weight_map"]
    if full_key not in weight_map:
        raise KeyError(f"Tensor key '{full_key}' not found in {model_dir}")
    shard_path = model_dir / weight_map[full_key]
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    with safe_open(str(shard_path), framework="pt", device=device) as f:
        tensor = f.get_tensor(full_key)
    if dtype is not None and tensor.dtype != dtype:
        tensor = tensor.to(dtype=dtype)
    return tensor


def detect_linear_attn_backends(model: Any = None) -> dict[str, Any]:
    """Inspect whether flash-linear-attention (fla) and causal-conv1d fast paths are active."""
    import importlib.util

    info: dict[str, Any] = {
        "fla_installed": importlib.util.find_spec("fla") is not None,
        "causal_conv1d_installed": importlib.util.find_spec("causal_conv1d") is not None,
        "transformers_fast_path": {},
    }
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m

        info["transformers_fast_path"] = {
            "is_fast_path_available": bool(getattr(m, "is_fast_path_available", False)),
            "has_causal_conv1d_fn": getattr(m, "causal_conv1d_fn", None) is not None,
            "has_causal_conv1d_update": getattr(m, "causal_conv1d_update", None) is not None,
            "has_chunk_gated_delta_rule": getattr(m, "chunk_gated_delta_rule", None) is not None,
            "has_fused_recurrent_gated_delta_rule": (
                getattr(m, "fused_recurrent_gated_delta_rule", None) is not None
            ),
        }
    except Exception as exc:
        info["transformers_fast_path_error"] = str(exc)

    if model is not None:
        try:
            la = model.model.language_model.layers[0].linear_attn
            runtime_ops: dict[str, str] = {}
            for attr in (
                "causal_conv1d_fn",
                "causal_conv1d_update",
                "chunk_gated_delta_rule",
                "recurrent_gated_delta_rule",
            ):
                fn = getattr(la, attr, None)
                if fn is None:
                    runtime_ops[attr] = "None"
                else:
                    runtime_ops[attr] = f"{getattr(fn, '__module__', '')}.{getattr(fn, '__name__', type(fn).__name__)}"
            info["layer0_runtime_ops"] = runtime_ops
        except Exception as exc:
            info["layer0_runtime_ops_error"] = str(exc)
    return info


def load_hf_model_and_tokenizer(
    model_dir: str | Path,
    dtype: Any = "bfloat16",
    device_map: str | dict[str, Any] = "cuda:0",
    attn_implementation: str | None = None,
    trust_remote_code: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen/Qwen3.8-27B in transformers via Qwen3_5ForConditionalGeneration + AutoTokenizer."""
    import time
    import torch
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_cls: Any
    try:
        from transformers import Qwen3_5ForConditionalGeneration

        model_cls = Qwen3_5ForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText

    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
    }
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation

    try:
        model = model_cls.from_pretrained(str(model_dir), **load_kwargs)
    except TypeError:
        # Backward compatibility with transformers versions using torch_dtype
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = model_cls.from_pretrained(str(model_dir), **load_kwargs)

    model.eval()
    load_s = time.perf_counter() - t0
    meta = {
        "model_class": model.__class__.__name__,
        "load_seconds": round(load_s, 2),
        "dtype": str(dtype),
        "backends": detect_linear_attn_backends(model),
    }
    return model, tokenizer, meta


def load_hf_model_4bit(
    model_dir: str | Path,
    quant_type: str = "nf4",
    compute_dtype: Any = "bfloat16",
    use_double_quant: bool = True,
    skip_modules: list[str] | None = None,
    device_map: str | dict[str, Any] = "cuda:0",
    trust_remote_code: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen/Qwen3.8-27B in 4-bit bitsandbytes (NF4/FP4) skipping vision/small/lm_head layers."""
    import time
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    if isinstance(compute_dtype, str):
        compute_dtype = getattr(torch, compute_dtype)

    if skip_modules is None:
        # Match EntroLUT's exact target layers: skip vision tower, lm_head, MTP, and 48x5120 in_proj_{a,b}
        skip_modules = ["visual", "lm_head", "in_proj_a", "in_proj_b", "mtp"]

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=use_double_quant,
        llm_int8_skip_modules=skip_modules,
    )

    model_cls: Any
    try:
        from transformers import Qwen3_5ForConditionalGeneration

        model_cls = Qwen3_5ForConditionalGeneration
    except ImportError:
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText

    load_kwargs: dict[str, Any] = {
        "quantization_config": bnb_config,
        "dtype": compute_dtype,
        "device_map": device_map,
        "low_cpu_mem_usage": True,
        "trust_remote_code": trust_remote_code,
    }
    try:
        model = model_cls.from_pretrained(str(model_dir), **load_kwargs)
    except TypeError:
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = model_cls.from_pretrained(str(model_dir), **load_kwargs)

    model.eval()
    load_s = time.perf_counter() - t0

    # Audit exactly how many Linear4bit vs unquantized Linear modules exist
    import bitsandbytes as bnb

    num_linear_4bit = 0
    num_linear_fp = 0
    num_layer_4bit = 0
    num_layer_fp = 0
    layer_fp_names: list[str] = []
    for name, mod in model.named_modules():
        if isinstance(mod, bnb.nn.Linear4bit):
            num_linear_4bit += 1
            if name.startswith("model.language_model.layers."):
                num_layer_4bit += 1
        elif isinstance(mod, nn.Linear):
            num_linear_fp += 1
            if name.startswith("model.language_model.layers."):
                num_layer_fp += 1
                if len(layer_fp_names) < 8:
                    layer_fp_names.append(name)

    meta = {
        "model_class": model.__class__.__name__,
        "load_seconds": round(load_s, 2),
        "quant_type": quant_type,
        "compute_dtype": str(compute_dtype),
        "use_double_quant": use_double_quant,
        "skip_modules": skip_modules,
        "num_linear_4bit_total": num_linear_4bit,
        "num_linear_4bit_in_64_layers": num_layer_4bit,
        "num_linear_fp_total": num_linear_fp,
        "num_linear_fp_in_64_layers": num_layer_fp,
        "sample_layer_fp_modules": layer_fp_names,
        "backends": detect_linear_attn_backends(model),
    }
    return model, tokenizer, meta


def format_inventory_summary(inv: dict[str, Any]) -> str:
    """Render a compact human-readable summary of the Qwen3.8-27B inventory."""
    lines = [
        f"Model: {inv['architectures']} ({inv['model_type']} / {inv['text_model_type']})",
        (
            f"Layers: {inv['num_layers']} "
            f"({inv['num_linear_attn_layers']} linear_attention + {inv['num_full_attn_layers']} full_attention) | "
            f"hidden={inv['hidden_size']}, intermediate={inv['intermediate_size']}, vocab={inv['vocab_size']}"
        ),
        (
            f"Shards: {inv['num_shards']} ({inv['total_file_gb']:.3f} GiB) | "
            f"Total params: {inv['total_params_b']:.4f}B | "
            f"64-layer 2D linear: {inv['layer_linear_2d_params_b']:.4f}B | "
            f"EntroLUT-eligible (M%32==0,K%256==0): {inv['entrolut_eligible_linear_params_b']:.4f}B"
        ),
        "Unique 2D Linear Shapes across 64 layers:",
    ]
    for s in inv["unique_linear_shapes"]:
        flags = []
        if s["div_1024"]:
            flags.append("div1024")
        elif s["entrolut_eligible"]:
            flags.append("div32x256")
        else:
            flags.append("SMALL/SKIP")
        lines.append(
            f"  {s['M']}x{s['K']:<6d} x{s['count']:<3d} "
            f"({s['total_params']/1e9:.3f}B, {s['pct_of_eligible']:5.2f}%) "
            f"[{','.join(flags)}] roles={s['roles']}"
        )
    lines.append("Non-layer groups:")
    for grp, g in sorted(inv["non_layer_groups"].items()):
        lines.append(
            f"  {grp:<14s}: {g['num_tensors']:3d} tensors, "
            f"{g['total_params']/1e9:.4f}B params ({g['total_bytes']/(1024**3):.3f} GiB)"
        )
    return "\n".join(lines)
