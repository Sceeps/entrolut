"""In-format distillation and block PV-tuning for .elut checkpoints."""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FWHT256Function": ("entrolut.distill.trainable_elut", "FWHT256Function"),
    "TernaryScaledLinearFunction": ("entrolut.distill.trainable_elut", "TernaryScaledLinearFunction"),
    "TrainableEntroLUTLinear": ("entrolut.distill.trainable_elut", "TrainableEntroLUTLinear"),
    "UVQuantConfig": ("entrolut.distill.trainable_elut", "UVQuantConfig"),
    "apply_uv_qat": ("entrolut.distill.trainable_elut", "apply_uv_qat"),
    "collect_distill_param_groups": ("entrolut.distill.trainable_elut", "collect_distill_param_groups"),
    "export_quantized_uv": ("entrolut.distill.trainable_elut", "export_quantized_uv"),
    "freeze_non_elut_parameters": ("entrolut.distill.trainable_elut", "freeze_non_elut_parameters"),
    "load_trainable_elut_model": ("entrolut.distill.trainable_elut", "load_trainable_elut_model"),
    "pack_ternary_2bit": ("entrolut.distill.trainable_elut", "pack_ternary_2bit"),
    "save_distilled_elut_checkpoint": ("entrolut.distill.trainable_elut", "save_distilled_elut_checkpoint"),
    "swap_trainable_elut_modules": ("entrolut.distill.trainable_elut", "swap_trainable_elut_modules"),
    "unpack_ternary_2bit": ("entrolut.distill.trainable_elut", "unpack_ternary_2bit"),
    "verify_zero_bitstream_mutation": ("entrolut.distill.trainable_elut", "verify_zero_bitstream_mutation"),
    "TokenizedDistillSplit": ("entrolut.distill.teacher_cache", "TokenizedDistillSplit"),
    "assert_no_question_overlap": ("entrolut.distill.teacher_cache", "assert_no_question_overlap"),
    "assert_train_split_only": ("entrolut.distill.teacher_cache", "assert_train_split_only"),
    "build_and_save_teacher_cache": ("entrolut.distill.teacher_cache", "build_and_save_teacher_cache"),
    "build_gsm8k_train_split": ("entrolut.distill.teacher_cache", "build_gsm8k_train_split"),
    "build_gsm8k_train_split_from_rows": ("entrolut.distill.teacher_cache", "build_gsm8k_train_split_from_rows"),
    "build_wikitext2_train_split": ("entrolut.distill.teacher_cache", "build_wikitext2_train_split"),
    "cache_teacher_topk_logits": ("entrolut.distill.teacher_cache", "cache_teacher_topk_logits"),
    "clean_gsm8k_answer": ("entrolut.distill.teacher_cache", "clean_gsm8k_answer"),
    "extract_clean_teacher_solution": ("entrolut.distill.teacher_cache", "extract_clean_teacher_solution"),
    "load_teacher_shard": ("entrolut.distill.teacher_cache", "load_teacher_shard"),
    "save_teacher_shard": ("entrolut.distill.teacher_cache", "save_teacher_shard"),
    "DistillConfig": ("entrolut.distill.train_distill", "DistillConfig"),
    "chunked_lm_head_distill_loss": ("entrolut.distill.train_distill", "chunked_lm_head_distill_loss"),
    "compute_distill_loss_from_logits": ("entrolut.distill.train_distill", "compute_distill_loss_from_logits"),
    "cosine_lr_factor": ("entrolut.distill.train_distill", "cosine_lr_factor"),
    "forward_student_and_loss": ("entrolut.distill.train_distill", "forward_student_and_loss"),
    "run_distillation": ("entrolut.distill.train_distill", "run_distillation"),
    "PVBlockConfig": ("entrolut.distill.pv_block_tune", "PVBlockConfig"),
    "PVEntroLUTLinear": ("entrolut.distill.pv_block_tune", "PVEntroLUTLinear"),
    "PVTernaryLinearFunction": ("entrolut.distill.pv_block_tune", "PVTernaryLinearFunction"),
    "compute_hidden_alignment_loss": ("entrolut.distill.pv_block_tune", "compute_hidden_alignment_loss"),
    "compute_midpoint_quantile": ("entrolut.distill.pv_block_tune", "compute_midpoint_quantile"),
    "evaluate_block_sqnr": ("entrolut.distill.pv_block_tune", "evaluate_block_sqnr"),
    "init_gptq_preserving_w_shadow": ("entrolut.distill.pv_block_tune", "init_gptq_preserving_w_shadow"),
    "pack_pv_layer_to_elut_file": ("entrolut.distill.pv_block_tune", "pack_pv_layer_to_elut_file"),
    "train_pv_block": ("entrolut.distill.pv_block_tune", "train_pv_block"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
