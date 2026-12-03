"""CUDAGraph decode runner, native MTP speculative decoding, and fast lm_head."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FP8Linear": ("entrolut.runtime.fast_lm_head", "FP8Linear"),
    "FastLMHead": ("entrolut.runtime.fast_lm_head", "FastLMHead"),
    "W4A16Linear": ("entrolut.runtime.fast_lm_head", "W4A16Linear"),
    "dequantize_weight_w4a16": ("entrolut.runtime.fast_lm_head", "dequantize_weight_w4a16"),
    "measure_lm_head_quality": ("entrolut.runtime.fast_lm_head", "measure_lm_head_quality"),
    "quantize_module_linears_w4a16": ("entrolut.runtime.fast_lm_head", "quantize_module_linears_w4a16"),
    "quantize_weight_w4a16": ("entrolut.runtime.fast_lm_head", "quantize_weight_w4a16"),
    "FastQwen35Runner": ("entrolut.runtime.fast_qwen35", "FastQwen35Runner"),
    "Qwen35RuntimeConfig": ("entrolut.runtime.fast_qwen35", "Qwen35RuntimeConfig"),
    "StaticQwen35Cache": ("entrolut.runtime.fast_qwen35", "StaticQwen35Cache"),
    "add_rmsnorm_zero_centered": ("entrolut.runtime.fast_qwen35", "add_rmsnorm_zero_centered"),
    "apply_distilled_norms": ("entrolut.runtime.fast_qwen35", "apply_distilled_norms"),
    "apply_partial_rope": ("entrolut.runtime.fast_qwen35", "apply_partial_rope"),
    "causal_conv1d_prefill_k4": ("entrolut.runtime.fast_qwen35", "causal_conv1d_prefill_k4"),
    "causal_conv1d_step_k4": ("entrolut.runtime.fast_qwen35", "causal_conv1d_step_k4"),
    "fused_attn_transpose_sigmoid_gate": ("entrolut.runtime.fast_qwen35", "fused_attn_transpose_sigmoid_gate"),
    "fused_qk_norm_partial_rope": ("entrolut.runtime.fast_qwen35", "fused_qk_norm_partial_rope"),
    "fused_swiglu": ("entrolut.runtime.fast_qwen35", "fused_swiglu"),
    "gated_delta_rule_step": ("entrolut.runtime.fast_qwen35", "gated_delta_rule_step"),
    "precompute_rope_tables": ("entrolut.runtime.fast_qwen35", "precompute_rope_tables"),
    "rmsnorm_gated_silu": ("entrolut.runtime.fast_qwen35", "rmsnorm_gated_silu"),
    "rmsnorm_zero_centered": ("entrolut.runtime.fast_qwen35", "rmsnorm_zero_centered"),
    "torch_gated_delta_rule_ref": ("entrolut.runtime.fast_qwen35", "torch_gated_delta_rule_ref"),
    "NativeMTPDecoder": ("entrolut.runtime.mtp_spec", "NativeMTPDecoder"),
    "NativeMTPModule": ("entrolut.runtime.mtp_spec", "NativeMTPModule"),
    "NgramProposer": ("entrolut.runtime.mtp_spec", "NgramProposer"),
    "SpecDecodeResult": ("entrolut.runtime.mtp_spec", "SpecDecodeResult"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
