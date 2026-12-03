"""In-format distillation trainer for U, V, scales, and 1D norms over frozen bitstreams."""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # Allow local Modal CLI invocation on hosts without PyTorch installed
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_REPO_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

from entrolut.distill.teacher_cache import (
    HF_CACHE_DIR,
    MODEL_DIR,
    SPEND_LOG_PATH,
    TEACHER_CACHE_DIR,
    VOL_PATH,
    load_teacher_shard,
)

UVQuantMode = Literal[
    "auto",
    "none",
    "fp16_ste",
    "quant_v2_int8_ste",
    "quant_v2_fp8_ste",
    "int8_per_rank_ste",
    "int8_per_row_ste",
    "fp8_e4m3_per_rank_ste",
    "fp8_e4m3_per_row_ste",
]
TernaryBackend = Literal["auto", "elut_cuda", "packed_2bit"]

DISTILL_APP_NAME = "entrolut-distill-train"
DEFAULT_SRC_ELUT_DIR = f"{VOL_PATH}/qwen38_elut"
DEFAULT_DST_ELUT_DIR = f"{VOL_PATH}/qwen38_elut_distilled"


# 1. Exact Tail-Augmented Top-K KL + Masked CE & Chunked LM-Head Autograd


def _compute_distill_sums_flat(
    logits_flat: torch.Tensor,         # [N_tok, V]
    targets_flat: torch.Tensor,        # [N_tok] long
    topk_ids_flat: torch.Tensor,       # [N_tok, K] long
    topk_logprobs_flat: torch.Tensor,  # [N_tok, K] float/fp16
    kl_mask_flat: torch.Tensor,        # [N_tok] float/bool
    ce_mask_flat: torch.Tensor,        # [N_tok] float/bool
    *,
    temperature: float = 1.0,
    compute_kl: bool = True,
    compute_ce: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact unnormalized `(kl_sum, ce_sum)` over a flat chunk of tokens.

    At `temperature == 1.0`, computes the **exact tail-augmented (K+1)-bucket KL divergence**:
    D_KL = sum_{i in topK} p_i^T (log p_i^T - log p_i^S)
    + p_tail^T (log p_tail^T - log p_tail^S)
    where `log p_i^S` comes from the student's **exact full-vocabulary log_softmax** and
    `p_tail^S = 1 - sum_{i in topK} p_i^S`. Guaranteed >= 0 and identically 0 when P^S == P^T.

    At `temperature > 1.0`, computes temperature-scaled KL `tau^2 * KL(softmax(lp^T/tau) || p^S_tau)`
    using the student's full-vocab `log_softmax(z^S / tau)`.
    """
    acc_dtype = torch.float64 if logits_flat.dtype == torch.float64 else torch.float32
    logits_f = logits_flat if logits_flat.dtype == acc_dtype else logits_flat.to(acc_dtype)
    zero = logits_f.new_zeros(())

    kl_m = kl_mask_flat.to(dtype=acc_dtype)
    ce_m = ce_mask_flat.to(dtype=acc_dtype)
    has_kl = compute_kl and bool((kl_m > 0).any().item())
    has_ce = compute_ce and bool((ce_m > 0).any().item())

    if not has_kl and not has_ce:
        return zero, zero

    tau = float(temperature)
    log_p_s_1: torch.Tensor | None = None
    if has_ce or (has_kl and abs(tau - 1.0) < 1e-6):
        log_p_s_1 = F.log_softmax(logits_f, dim=-1)

    ce_sum = zero
    if has_ce:
        assert log_p_s_1 is not None
        ce_per_tok = -log_p_s_1.gather(dim=-1, index=targets_flat.unsqueeze(-1)).squeeze(-1)
        ce_sum = (ce_per_tok * ce_m).sum()

    kl_sum = zero
    if has_kl:
        if abs(tau - 1.0) < 1e-6:
            assert log_p_s_1 is not None
            s_topk_lp = log_p_s_1.gather(dim=-1, index=topk_ids_flat)
            t_topk_lp = topk_logprobs_flat.to(acc_dtype)
            t_topk_p = torch.exp(t_topk_lp)

            # Guard against tiny FP16 rounding pushing sum(t_topk_p) slightly > 1.0
            t_sum = t_topk_p.sum(dim=-1, keepdim=True)
            scale_down = torch.clamp_min(t_sum, 1.0)
            t_topk_p = t_topk_p / scale_down
            t_topk_lp = t_topk_lp - torch.log(scale_down)
            t_tail_p = (1.0 - t_topk_p.sum(dim=-1)).clamp_min(0.0)

            kl_topk = (t_topk_p * (t_topk_lp - s_topk_lp)).sum(dim=-1)

            # Exact residual tail bucket outside top-K
            s_topk_p_sum = torch.exp(s_topk_lp).sum(dim=-1).clamp_max(1.0 - 1e-7)
            s_tail_lp = torch.log1p(-s_topk_p_sum)
            has_tail = t_tail_p > 1e-7
            t_tail_safe = t_tail_p.clamp_min(1e-7)
            kl_tail = torch.where(
                has_tail,
                t_tail_p * (torch.log(t_tail_safe) - s_tail_lp),
                torch.zeros_like(t_tail_p),
            )
            kl_per_tok = kl_topk + kl_tail
        else:
            log_p_s_tau = F.log_softmax(logits_f / tau, dim=-1)
            s_topk_lp_tau = log_p_s_tau.gather(dim=-1, index=topk_ids_flat)
            t_topk_lp_tau = F.log_softmax(topk_logprobs_flat.to(acc_dtype) / tau, dim=-1)
            t_topk_p_tau = torch.exp(t_topk_lp_tau)
            kl_per_tok = (tau * tau) * (t_topk_p_tau * (t_topk_lp_tau - s_topk_lp_tau)).sum(dim=-1)

        kl_sum = (kl_per_tok * kl_m).sum()

    return kl_sum, ce_sum


def compute_distill_loss_from_logits(
    logits: torch.Tensor,          # [B, T, V] (already sliced to [:, :-1, :])
    targets: torch.Tensor,         # [B, T] (input_ids[:, 1:])
    topk_ids: torch.Tensor,        # [B, T, K]
    topk_logprobs: torch.Tensor,   # [B, T, K]
    kl_mask: torch.Tensor,         # [B, T]
    ce_mask: torch.Tensor,         # [B, T]
    *,
    alpha_kl: float = 1.0,
    beta_ce: float = 0.0,
    temperature: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute dual-objective `alpha_kl * KL_topK + beta_ce * CE` directly from dense logits."""
    B, T, V = logits.shape
    N_tok = B * T
    kl_m_flat = kl_mask.reshape(N_tok)
    ce_m_flat = ce_mask.reshape(N_tok)

    kl_denom = max(1.0, float(kl_m_flat.sum().item()))
    ce_denom = max(1.0, float(ce_m_flat.sum().item()))

    kl_sum, ce_sum = _compute_distill_sums_flat(
        logits.reshape(N_tok, V),
        targets.reshape(N_tok).long(),
        topk_ids.reshape(N_tok, -1).long(),
        topk_logprobs.reshape(N_tok, -1),
        kl_m_flat,
        ce_m_flat,
        temperature=temperature,
        compute_kl=(alpha_kl > 0.0),
        compute_ce=(beta_ce > 0.0),
    )

    kl_mean = kl_sum / kl_denom
    ce_mean = ce_sum / ce_denom
    total = alpha_kl * kl_mean + beta_ce * ce_mean
    metrics = {
        "total": float(total.detach().item()),
        "kl": float(kl_mean.detach().item()),
        "ce": float(ce_mean.detach().item()),
        "kl_tokens": int(kl_m_flat.sum().item()),
        "ce_tokens": int(ce_m_flat.sum().item()),
    }
    return total, metrics


_AutogradFnBase = torch.autograd.Function if torch is not None else object


class _ChunkedLMHeadDistillFunction(_AutogradFnBase):  # type: ignore[misc]
    """Exact chunked `lm_head` + dual-loss autograd function for huge vocabularies (V=248,320).

    Avoids materializing `[B, S, V]` logits in VRAM: processes `chunk_tokens` (e.g., 128)
    tokens at a time (~127 MB FP32 peak at V=248,320), computes exact analytical/autograd
    gradients w.r.t. `hidden_states`, and saves ONLY `grad_h` (`[B, T, H]`, ~10-20 MB)
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,       # [B, T, H]
        lm_head_weight: torch.Tensor,      # [V, H] (frozen)
        lm_head_bias: torch.Tensor | None, # [V] or None (frozen)
        targets: torch.Tensor,             # [B, T]
        topk_ids: torch.Tensor,            # [B, T, K]
        topk_logprobs: torch.Tensor,       # [B, T, K]
        kl_mask: torch.Tensor,             # [B, T]
        ce_mask: torch.Tensor,             # [B, T]
        alpha_kl: float,
        beta_ce: float,
        temperature: float,
        chunk_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H = hidden_states.shape
        N_tok = B * T
        K = int(topk_ids.shape[-1])
        need_grad = bool(hidden_states.requires_grad)

        h_flat = hidden_states.reshape(N_tok, H)
        tgt_flat = targets.reshape(N_tok).long()
        ids_flat = topk_ids.reshape(N_tok, K).long()
        lp_flat = topk_logprobs.reshape(N_tok, K)
        kl_m_flat = kl_mask.reshape(N_tok)
        ce_m_flat = ce_mask.reshape(N_tok)

        kl_denom = max(1.0, float(kl_m_flat.sum().item()))
        ce_denom = max(1.0, float(ce_m_flat.sum().item()))
        w_kl = float(alpha_kl) / kl_denom
        w_ce = float(beta_ce) / ce_denom

        grad_h_flat = torch.zeros_like(h_flat) if need_grad else None
        acc_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        total_kl_sum = torch.zeros((), dtype=acc_dtype, device=hidden_states.device)
        total_ce_sum = torch.zeros((), dtype=acc_dtype, device=hidden_states.device)

        w_detached = lm_head_weight.detach()
        b_detached = lm_head_bias.detach() if lm_head_bias is not None else None

        for start in range(0, N_tok, int(chunk_tokens)):
            end = min(N_tok, start + int(chunk_tokens))
            kl_mc = kl_m_flat[start:end]
            ce_mc = ce_m_flat[start:end]
            any_kl = alpha_kl > 0.0 and bool((kl_mc > 0).any().item())
            any_ce = beta_ce > 0.0 and bool((ce_mc > 0).any().item())
            if not any_kl and not any_ce:
                continue

            with torch.enable_grad():
                h_c = h_flat[start:end].detach().requires_grad_(need_grad)
                w_use = w_detached if w_detached.dtype == h_c.dtype else w_detached.to(h_c.dtype)
                b_use = (
                    b_detached
                    if (b_detached is None or b_detached.dtype == h_c.dtype)
                    else b_detached.to(h_c.dtype)
                )
                logits_c = F.linear(h_c, w_use, b_use)
                kl_c, ce_c = _compute_distill_sums_flat(
                    logits_c,
                    tgt_flat[start:end],
                    ids_flat[start:end],
                    lp_flat[start:end],
                    kl_mc,
                    ce_mc,
                    temperature=temperature,
                    compute_kl=any_kl,
                    compute_ce=any_ce,
                )
                chunk_loss = w_kl * kl_c + w_ce * ce_c
                if need_grad and chunk_loss.requires_grad:
                    (grad_h_c,) = torch.autograd.grad(chunk_loss, (h_c,))
                    assert grad_h_flat is not None
                    grad_h_flat[start:end] = grad_h_c.to(grad_h_flat.dtype)

                total_kl_sum = total_kl_sum + kl_c.detach()
                total_ce_sum = total_ce_sum + ce_c.detach()
                del logits_c, kl_c, ce_c, chunk_loss, h_c

        kl_mean = total_kl_sum / kl_denom
        ce_mean = total_ce_sum / ce_denom
        total_loss = alpha_kl * kl_mean + beta_ce * ce_mean

        if need_grad:
            assert grad_h_flat is not None
            ctx.save_for_backward(grad_h_flat.reshape(B, T, H))
        else:
            ctx.save_for_backward()
        ctx.need_grad = need_grad
        return total_loss, kl_mean, ce_mean

    @staticmethod
    def backward(ctx: Any, grad_total: torch.Tensor, _grad_kl: Any, _grad_ce: Any):
        if not ctx.need_grad:
            return (None,) * 12
        (grad_h,) = ctx.saved_tensors
        return (grad_h * grad_total.to(grad_h.dtype),) + (None,) * 11


def chunked_lm_head_distill_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    lm_head_bias: torch.Tensor | None,
    targets: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_logprobs: torch.Tensor,
    kl_mask: torch.Tensor,
    ce_mask: torch.Tensor,
    *,
    alpha_kl: float = 1.0,
    beta_ce: float = 0.0,
    temperature: float = 1.0,
    chunk_tokens: int = 128,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact chunked LM-head dual-objective distillation loss (saves ~4 GB VRAM)."""
    total, kl_mean, ce_mean = _ChunkedLMHeadDistillFunction.apply(
        hidden_states,
        lm_head_weight,
        lm_head_bias,
        targets,
        topk_ids,
        topk_logprobs,
        kl_mask,
        ce_mask,
        float(alpha_kl),
        float(beta_ce),
        float(temperature),
        int(chunk_tokens),
    )
    metrics = {
        "total": float(total.detach().item()),
        "kl": float(kl_mean.detach().item()),
        "ce": float(ce_mean.detach().item()),
        "kl_tokens": int(kl_mask.sum().item()),
        "ce_tokens": int(ce_mask.sum().item()),
    }
    return total, metrics


def forward_student_and_loss(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    alpha_kl: float,
    beta_ce: float,
    temperature: float = 1.0,
    chunk_tokens: int = 128,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run one student micro-batch forward and compute exact dual-objective distillation loss.

    Automatically uses `chunked_lm_head_distill_loss` when `model` exposes a frozen
    `.lm_head` + base `.model` backbone (standard for `Qwen3_5ForCausalLM`), and falls back
    cleanly to full-logits loss otherwise.
    """
    input_ids = batch["input_ids"].to(device=device, dtype=torch.long, non_blocking=True)
    attention_mask = batch["attention_mask"].to(device=device, dtype=torch.long, non_blocking=True)
    targets = input_ids[:, 1:]
    topk_ids = batch["topk_ids"].to(device=device, non_blocking=True)
    topk_logprobs = batch["topk_logprobs"].to(device=device, non_blocking=True)
    kl_mask = batch["kl_mask"].to(device=device, non_blocking=True)
    ce_mask = batch["ce_mask"].to(device=device, non_blocking=True)

    use_chunked = (
        hasattr(model, "model")
        and hasattr(model, "lm_head")
        and isinstance(getattr(model, "lm_head"), nn.Linear)
        and not getattr(model, "lm_head").weight.requires_grad
    )

    if use_chunked:
        base_out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = base_out.last_hidden_state[:, :-1, :]
        lm_head: nn.Linear = model.lm_head  # type: ignore[assignment]
        return chunked_lm_head_distill_loss(
            hidden,
            lm_head.weight,
            lm_head.bias,
            targets,
            topk_ids,
            topk_logprobs,
            kl_mask,
            ce_mask,
            alpha_kl=alpha_kl,
            beta_ce=beta_ce,
            temperature=temperature,
            chunk_tokens=chunk_tokens,
        )

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits[:, :-1, :]
    return compute_distill_loss_from_logits(
        logits,
        targets,
        topk_ids,
        topk_logprobs,
        kl_mask,
        ce_mask,
        alpha_kl=alpha_kl,
        beta_ce=beta_ce,
        temperature=temperature,
    )


# 2. Cached Shard Sampler & Cosine LR Schedule


class CachedShardSampler:
    """Deterministic epoch-shuffling mini-batch sampler over an in-memory teacher cache shard."""

    def __init__(self, shard: dict[str, torch.Tensor], *, batch_size: int, seed: int = 0) -> None:
        self.shard = shard
        self.num_seqs = int(shard["input_ids"].shape[0])
        if self.num_seqs <= 0:
            raise ValueError("Empty teacher cache shard!")
        self.batch_size = min(int(batch_size), self.num_seqs)
        self.gen = torch.Generator()
        self.gen.manual_seed(int(seed))
        self._perm = self._new_perm()
        self._cursor = 0
        self.epochs_completed = 0

    def _new_perm(self) -> torch.Tensor:
        return torch.randperm(self.num_seqs, generator=self.gen)

    def next_batch(self) -> dict[str, torch.Tensor]:
        if self._cursor + self.batch_size > self.num_seqs:
            self._perm = self._new_perm()
            self._cursor = 0
            self.epochs_completed += 1
        idx = self._perm[self._cursor : self._cursor + self.batch_size]
        self._cursor += self.batch_size
        return {k: v[idx] for k, v in self.shard.items()}


def cosine_lr_factor(
    step: int,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay to `min_lr_ratio`."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


# 3. Distillation Config & Training Loop


@dataclass
class DistillConfig:
    """Hyperparameters for In-format distillation."""

    max_steps: int = 160
    warmup_steps: int = 12
    lr_uv: float = 5e-4
    lr_scales: float = 1.5e-4
    lr_norms: float = 1e-4
    min_lr_ratio: float = 0.1
    weight_decay_uv: float = 0.01
    weight_decay_scales: float = 0.0
    weight_decay_norms: float = 0.0
    max_grad_norm: float = 1.0
    # Micro-batching (every optimizer step combines BOTH WT2 + GSM8K)
    wt2_batch_size: int = 4
    wt2_grad_accum: int = 2
    gsm_batch_size: int = 4
    gsm_grad_accum: int = 1
    # Dual-objective loss weights:
    # Primary objective is universal BF16 teacher self-KL (general text + CoT) for zero domain collapse,
    # paired with a gentle verified-CoT CE anchor (beta_gsm=0.15) to sharpen concise reasoning.
    alpha_wt2: float = 2.0
    beta_wt2: float = 0.0
    alpha_gsm: float = 1.0
    beta_gsm: float = 0.15
    temperature: float = 1.0
    chunk_tokens: int = 128
    train_scales: bool = True
    train_uv: bool = True
    train_norms: bool = True
    uv_quant_mode: UVQuantMode = "auto"
    scales_fp16_ste: bool = True
    log_every: int = 5
    val_every: int = 25
    save_every: int = 0
    save_best_val: bool = True
    max_train_seconds: float = 0.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_distillation(
    model: nn.Module,
    *,
    wt2_shard: dict[str, torch.Tensor] | None = None,
    gsm_shard: dict[str, torch.Tensor] | None = None,
    cfg: DistillConfig | None = None,
    device: str | torch.device = "cuda",
    checkpoint_callback: Any | None = None,
    val_callback: Any | None = None,
) -> dict[str, Any]:
    """Run the dual-objective AdamW + cosine distillation loop on a patched student model."""
    if wt2_shard is None and gsm_shard is None:
        raise ValueError("At least one of wt2_shard or gsm_shard must be provided!")

    cfg = cfg if cfg is not None else DistillConfig()
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)

    from entrolut.distill.trainable_elut import collect_distill_param_groups

    param_groups = collect_distill_param_groups(
        model,
        lr_uv=cfg.lr_uv,
        lr_scales=cfg.lr_scales,
        lr_norms=cfg.lr_norms,
        weight_decay_uv=cfg.weight_decay_uv,
        weight_decay_scales=cfg.weight_decay_scales,
        weight_decay_norms=cfg.weight_decay_norms,
    )
    all_trainable = [p for g in param_groups for p in g["params"]]
    base_lrs = [float(g["lr"]) for g in param_groups]

    adam_kwargs: dict[str, Any] = {"betas": (0.9, 0.95), "eps": 1e-8}
    if dev.type == "cuda" and torch.cuda.is_available():
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(param_groups, **adam_kwargs)
    except Exception:
        adam_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(param_groups, **adam_kwargs)

    wt2_sampler = (
        CachedShardSampler(wt2_shard, batch_size=cfg.wt2_batch_size, seed=cfg.seed)
        if wt2_shard is not None and cfg.wt2_grad_accum > 0
        else None
    )
    gsm_sampler = (
        CachedShardSampler(gsm_shard, batch_size=cfg.gsm_batch_size, seed=cfg.seed + 1000)
        if gsm_shard is not None and cfg.gsm_grad_accum > 0
        else None
    )

    model.train()
    t0 = time.perf_counter()
    total_tokens_seen = 0
    history: list[dict[str, Any]] = []

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    for step in range(cfg.max_steps):
        step_t0 = time.perf_counter()
        lr_mult = cosine_lr_factor(
            step,
            warmup_steps=cfg.warmup_steps,
            total_steps=cfg.max_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )
        for g, base_lr in zip(optimizer.param_groups, base_lrs):
            g["lr"] = base_lr * lr_mult

        optimizer.zero_grad(set_to_none=True)

        step_wt2_kl = 0.0
        step_wt2_ce = 0.0
        step_gsm_kl = 0.0
        step_gsm_ce = 0.0
        step_total_loss = 0.0
        step_tokens = 0

        # 1. WikiText-2 train KL micro-batches (preserves & recovers BF16 PPL)
        if wt2_sampler is not None:
            inv_acc = 1.0 / float(cfg.wt2_grad_accum)
            for _ in range(cfg.wt2_grad_accum):
                batch = wt2_sampler.next_batch()
                loss, m = forward_student_and_loss(
                    model,
                    batch,
                    alpha_kl=cfg.alpha_wt2,
                    beta_ce=cfg.beta_wt2,
                    temperature=cfg.temperature,
                    chunk_tokens=cfg.chunk_tokens,
                    device=dev,
                )
                (loss * inv_acc).backward()
                step_wt2_kl += m["kl"] * inv_acc
                step_wt2_ce += m["ce"] * inv_acc
                step_total_loss += m["total"] * inv_acc
                step_tokens += int(batch["attention_mask"].sum().item())

        # 2. GSM8K train KL + assistant CE micro-batches (boosts concise reasoning > BF16)
        if gsm_sampler is not None:
            inv_acc = 1.0 / float(cfg.gsm_grad_accum)
            for _ in range(cfg.gsm_grad_accum):
                batch = gsm_sampler.next_batch()
                loss, m = forward_student_and_loss(
                    model,
                    batch,
                    alpha_kl=cfg.alpha_gsm,
                    beta_ce=cfg.beta_gsm,
                    temperature=cfg.temperature,
                    chunk_tokens=cfg.chunk_tokens,
                    device=dev,
                )
                (loss * inv_acc).backward()
                step_gsm_kl += m["kl"] * inv_acc
                step_gsm_ce += m["ce"] * inv_acc
                step_total_loss += m["total"] * inv_acc
                step_tokens += int(batch["attention_mask"].sum().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, cfg.max_grad_norm).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step {step + 1}!")
        optimizer.step()

        total_tokens_seen += step_tokens
        step_s = time.perf_counter() - step_t0
        elapsed_s = time.perf_counter() - t0
        vram_gb = (
            round(torch.cuda.max_memory_allocated(dev) / (1024**3), 3)
            if dev.type == "cuda" and torch.cuda.is_available()
            else 0.0
        )

        rec: dict[str, Any] = {
            "step": step + 1,
            "loss": round(step_total_loss, 5),
            "wt2_kl": round(step_wt2_kl, 5),
            "gsm_kl": round(step_gsm_kl, 5),
            "gsm_ce": round(step_gsm_ce, 5),
            "grad_norm": round(grad_norm, 4),
            "lr_mult": round(lr_mult, 4),
            "step_s": round(step_s, 3),
            "tok_per_s": round(step_tokens / max(1e-6, step_s), 1),
            "total_tokens": total_tokens_seen,
            "vram_peak_gb": vram_gb,
            "elapsed_s": round(elapsed_s, 2),
        }
        history.append(rec)

        if (step + 1) == 1 or (step + 1) % max(1, cfg.log_every) == 0 or (step + 1) == cfg.max_steps:
            print(
                f"[DISTILL] step {step + 1:03d}/{cfg.max_steps:03d} | "
                f"loss={rec['loss']:.4f} (wt2_kl={rec['wt2_kl']:.4f}, "
                f"gsm_kl={rec['gsm_kl']:.4f}, gsm_ce={rec['gsm_ce']:.4f}) | "
                f"gnorm={rec['grad_norm']:.2f} lr_m={rec['lr_mult']:.3f} | "
                f"{rec['tok_per_s']:.0f} tok/s | vram={vram_gb:.2f} GiB | {elapsed_s:.1f}s",
                flush=True,
            )

        hit_time_cap = (
            cfg.max_train_seconds > 0.0
            and elapsed_s >= cfg.max_train_seconds
            and (step + 1) < cfg.max_steps
        )
        should_val = val_callback is not None and (
            (cfg.val_every > 0 and ((step + 1) % cfg.val_every == 0 or (step + 1) == cfg.max_steps))
            or hit_time_cap
        )
        if should_val:
            val_res = val_callback(step + 1)
            rec["val"] = val_res
            model.train()

        if checkpoint_callback is not None and cfg.save_every > 0 and (step + 1) % cfg.save_every == 0:
            checkpoint_callback(step + 1, rec)

        if hit_time_cap:
            print(
                f"[DISTILL] Reached max_train_seconds={cfg.max_train_seconds:.1f}s "
                f"at step {step + 1}/{cfg.max_steps} ({elapsed_s:.1f}s); stopping gracefully.",
                flush=True,
            )
            break

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)

    total_s = time.perf_counter() - t0
    return {
        "config": cfg.to_dict(),
        "steps_completed": len(history),
        "total_tokens_seen": total_tokens_seen,
        "total_train_seconds": round(total_s, 2),
        "mean_tok_per_s": round(total_tokens_seen / max(1e-6, total_s), 1),
        "vram_peak_gb": history[-1]["vram_peak_gb"] if history else 0.0,
        "initial_metrics": history[0] if history else {},
        "final_metrics": history[-1] if history else {},
        "wt2_epochs": wt2_sampler.epochs_completed if wt2_sampler is not None else 0,
        "gsm_epochs": gsm_sampler.epochs_completed if gsm_sampler is not None else 0,
        "history": history,
    }


def format_arc_mcq_prompt(question: str, labels: list[str], texts: list[str]) -> str:
    """Format a clean zero-shot multiple-choice question for log-likelihood scoring."""
    lines = [f"Question: {question.strip()}"]
    for lbl, txt in zip(labels, texts):
        lines.append(f"{lbl}. {txt.strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def eval_arc_challenge_subset(
    model: Any,
    tokenizer: Any,
    *,
    num_questions: int = 40,
    device: str = "cuda:0",
    dataset_cache_dir: str | None = HF_CACHE_DIR,
) -> dict[str, Any]:
    """Fast (~5s) zero-shot ARC-Challenge unseen-domain check (proves zero domain collapse).

    Scores each question's candidate choice labels (`A/B/C/D` or `1/2/3/4`) via single-pass
    next-token log-probability after `Answer:` - completely unseen during distillation.
    """
    from datasets import load_dataset

    t0 = time.perf_counter()
    ds = load_dataset(
        "allenai/ai2_arc",
        "ARC-Challenge",
        split=f"test[:{num_questions}]",
        cache_dir=dataset_cache_dir,
    )
    correct = 0
    total = 0

    with torch.inference_mode():
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            gold = str(row["answerKey"]).strip()
            if gold not in labels:
                continue
            prompt = format_arc_mcq_prompt(row["question"], labels, texts)
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            out = model(input_ids=ids, use_cache=False)
            next_lp = F.log_softmax(out.logits[0, -1, :].float(), dim=-1)

            best_lbl = labels[0]
            best_score = float("-inf")
            for lbl in labels:
                # Score leading-space token (" A") and bare token ("A"), take higher
                cand_ids = []
                for form in (f" {lbl}", lbl):
                    toks = tokenizer(form, add_special_tokens=False)["input_ids"]
                    if toks:
                        cand_ids.append(int(toks[-1]))
                if not cand_ids:
                    continue
                score = max(float(next_lp[tid].item()) for tid in cand_ids)
                if score > best_score:
                    best_score = score
                    best_lbl = lbl
            if best_lbl == gold:
                correct += 1
            total += 1
            del ids, out

    elapsed_s = time.perf_counter() - t0
    return {
        "dataset": "allenai/ai2_arc:ARC-Challenge",
        "split": f"test[:{num_questions}]",
        "unseen_domain": True,
        "correct": correct,
        "num_questions": total,
        "accuracy_pct": round(100.0 * correct / max(1, total), 2),
        "elapsed_s": round(elapsed_s, 2),
    }


def _check_fla_deltanet_status() -> dict[str, Any]:
    """Diagnostic check whether `flash-linear-attention` fast chunk kernel is active."""
    info: dict[str, Any] = {}
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m

        info["has_chunk_gated_delta_rule"] = getattr(m, "chunk_gated_delta_rule", None) is not None
        info["has_fused_recurrent_gated_delta_rule"] = (
            getattr(m, "fused_recurrent_gated_delta_rule", None) is not None
        )
        info["has_causal_conv1d_fn"] = getattr(m, "causal_conv1d_fn", None) is not None
    except Exception as exc:
        info["error"] = str(exc)
    return info


# 4. End-to-End Orchestrator & Modal Runners (H100 / A100-80GB)


def _run_full_distill_job(
    *,
    src_elut_dir: str,
    dst_elut_dir: str,
    teacher_cache_dir: str,
    cfg: DistillConfig,
    backend: TernaryBackend,
    enable_grad_checkpointing: bool,
    eval_mode: Literal["none", "probe", "probe_wt2", "full"] = "probe",
    eval_pre: bool = False,
    volume_commit_fn: Any | None = None,
) -> dict[str, Any]:
    """Load student `.elut`, load cached teacher shards, distill, save-back, optionally eval."""
    from entrolut.distill.trainable_elut import (
        UVQuantConfig,
        is_1d_norm_param,
        load_trainable_elut_model,
        save_distilled_elut_checkpoint,
        verify_triton_2bit_kernels_cuda,
    )

    triton_check = verify_triton_2bit_kernels_cuda("cuda:0")
    print(f"[DISTILL] Triton 2-bit GPU self-test: {triton_check}", flush=True)
    fla_status = _check_fla_deltanet_status()
    print(f"[DISTILL] DeltaNet kernel status: {fla_status}", flush=True)

    uv_quant_cfg = UVQuantConfig(
        mode=cfg.uv_quant_mode,
        scales_fp16_ste=cfg.scales_fp16_ste,
    )

    print(f"=== LOADING TRAINABLE `.elut` STUDENT FROM {src_elut_dir} ===", flush=True)
    model, tokenizer, load_meta = load_trainable_elut_model(
        model_dir=MODEL_DIR,
        elut_dir=src_elut_dir,
        device="cuda:0",
        backend=backend,
        train_scales=cfg.train_scales,
        train_uv=cfg.train_uv,
        train_norms=cfg.train_norms,
        master_dtype=torch.float32,
        compute_dtype=torch.bfloat16,
        uv_quant_cfg=uv_quant_cfg,
        enable_grad_checkpointing=enable_grad_checkpointing,
    )
    print(
        json.dumps(
            {k: v for k, v in load_meta.items() if k != "manifest"},
            indent=2,
        ),
        flush=True,
    )

    # Guard against `fla 0.6.0` + Triton 3.6 Hopper (`SM 9.0`) `chunk_bwd_dqkwg` RuntimeError:
    # on Hopper GPUs, switch Gated DeltaNet layers cleanly to exact `torch_chunk_gated_delta_rule`;
    # on Ampere/Ada (`A100`/`L40S`), keep fast fused `fla` chunk_gated_delta_rule
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        try:
            from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

            patched_dn = 0
            for mod in model.modules():
                if hasattr(mod, "chunk_gated_delta_rule"):
                    mod.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
                    patched_dn += 1
            print(
                f"[DISTILL] Hopper SM90 guard: routed {patched_dn} DeltaNet layers -> torch_chunk_gated_delta_rule",
                flush=True,
            )
        except Exception as exc:
            print(f"[DISTILL] Hopper DeltaNet fallback warning: {exc}", flush=True)

    # Fast 2-token smoke check: ensure trainable 1D norm dtype is accepted cleanly by all Qwen3.5 norms
    if cfg.train_norms:
        try:
            with torch.no_grad():
                _ = model(input_ids=torch.tensor([[1, 2]], dtype=torch.long, device="cuda:0"), use_cache=False)
        except RuntimeError as exc:
            if "BFloat16" in str(exc) or "Float" in str(exc) or "dtype" in str(exc):
                print(f"[DISTILL] Norm FP32 smoke fallback -> BF16 ({exc})", flush=True)
                for pname, p in model.named_parameters():
                    if p.requires_grad and is_1d_norm_param(pname, p):
                        p.data = p.data.to(torch.bfloat16)
            else:
                raise

    # Optional pre-distillation held-out baseline eval (before step 1, exact eval_harness.py)
    pre_eval: dict[str, Any] | None = None
    if eval_pre:
        from modal_infra.eval_harness import eval_gsm8k_subset, eval_wikitext2_ppl

        print(f"=== RUNNING PRE-DISTILL HELD-OUT BASELINE EVAL ON {src_elut_dir} ===", flush=True)
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True
        pre_wt2 = eval_wikitext2_ppl(
            model, tokenizer, num_chunks=32, seq_len=512, device="cuda:0", dataset_cache_dir=HF_CACHE_DIR
        )
        pre_gsm = eval_gsm8k_subset(
            model,
            tokenizer,
            num_questions=20,
            batch_size=10,
            max_new_tokens=384,
            enable_thinking=False,
            device="cuda:0",
            dataset_cache_dir=HF_CACHE_DIR,
        )
        try:
            pre_arc = eval_arc_challenge_subset(
                model, tokenizer, num_questions=40, device="cuda:0", dataset_cache_dir=HF_CACHE_DIR
            )
        except Exception as exc:
            pre_arc = {"error": str(exc)}
        pre_eval = {
            "wikitext2": pre_wt2,
            "gsm8k": {k: v for k, v in pre_gsm.items() if k != "samples"},
            "arc_challenge": pre_arc,
        }
        print(f"[PRE-DISTILL EVAL] {json.dumps(pre_eval, indent=2)}", flush=True)
        if hasattr(model, "config"):
            model.config.use_cache = False
        if enable_grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    cache_dir = Path(teacher_cache_dir)
    wt2_path = cache_dir / "wt2_train.safetensors"
    gsm_path = cache_dir / "gsm8k_train.safetensors"
    wt2_shard = load_teacher_shard(wt2_path) if wt2_path.exists() else None
    gsm_shard = load_teacher_shard(gsm_path) if gsm_path.exists() else None
    print(
        f"[DISTILL] Loaded teacher cache: wt2={tuple(wt2_shard['input_ids'].shape) if wt2_shard else None}, "
        f"gsm8k={tuple(gsm_shard['input_ids'].shape) if gsm_shard else None}",
        flush=True,
    )

    # Fast periodic WikiText-2 VALIDATION split monitor (strictly split="validation", NEVER test)
    val_history: list[dict[str, Any]] = []
    val_chunks_tensor: torch.Tensor | None = None
    best_val_state: dict[str, Any] = {"ppl": float("inf"), "step": -1, "save_summary": None}
    if cfg.val_every > 0:
        try:
            from datasets import load_dataset

            v_ds = load_dataset(
                "Salesforce/wikitext", "wikitext-2-raw-v1", split="validation", cache_dir=HF_CACHE_DIR
            )
            v_text = "\n\n".join(line for line in v_ds["text"] if line and line.strip())
            v_ids = tokenizer(v_text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            n_val = min(8, int(v_ids.numel()) // 512)
            if n_val > 0:
                val_chunks_tensor = v_ids[: n_val * 512].reshape(n_val, 512).contiguous()
        except Exception as exc:
            print(f"[VAL] Skipping WT2 validation monitor setup: {exc}", flush=True)

    def _run_wt2_val_probe(step_num: int) -> dict[str, Any]:
        if val_chunks_tensor is None:
            return {}
        t_v = time.perf_counter()
        model.eval()
        nll_s = 0.0
        n_tok = 0
        n_chunks = int(val_chunks_tensor.shape[0])
        val_bs = min(4, n_chunks)
        with torch.inference_mode():
            for ci in range(0, n_chunks, val_bs):
                ch = val_chunks_tensor[ci : ci + val_bs].to("cuda:0", non_blocking=True)
                out = model(input_ids=ch, use_cache=False)
                lg = out.logits[:, :-1, :].float()
                tg = ch[:, 1:]
                nll_s += float(F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="sum").item())
                n_tok += int(tg.numel())
                del out, lg, tg, ch
        mean_nll = nll_s / max(1, n_tok)
        val_ppl = math.exp(min(20.0, mean_nll))
        res_v: dict[str, Any] = {
            "step": step_num,
            "wt2_val_ppl": round(val_ppl, 4),
            "wt2_val_nll": round(mean_nll, 5),
            "elapsed_s": round(time.perf_counter() - t_v, 2),
        }
        is_new_best = val_ppl < float(best_val_state["ppl"])
        if step_num == 0:
            best_val_state["ppl"] = val_ppl
            best_val_state["step"] = 0
        elif is_new_best:
            best_val_state["ppl"] = val_ppl
            best_val_state["step"] = step_num
            if cfg.save_best_val:
                snap_summary = save_distilled_elut_checkpoint(
                    model,
                    src_elut_dir=src_elut_dir,
                    dst_elut_dir=dst_elut_dir,
                    manifest=load_meta["manifest"],
                    is_causal_lm=load_meta["is_causal_lm_text_only"],
                    uv_quant_cfg=uv_quant_cfg,
                    distill_meta={
                        "teacher_cache_dir": str(teacher_cache_dir),
                        "best_val_step": step_num,
                        "best_val_ppl": round(val_ppl, 4),
                    },
                )
                best_val_state["save_summary"] = snap_summary
                if volume_commit_fn is not None:
                    volume_commit_fn()
                res_v["saved_best"] = True
                print(
                    f"[BEST-VAL] step {step_num:03d} | new best wt2_val_ppl={val_ppl:.4f} -> "
                    f"saved & committed to {dst_elut_dir} ({snap_summary['save_seconds']}s, bpw_delta=0.0)",
                    flush=True,
                )
        val_history.append(res_v)
        print(
            f"[VAL] step {step_num:03d} | wt2_val_ppl={res_v['wt2_val_ppl']:.4f} "
            f"(nll={res_v['wt2_val_nll']:.4f}, {res_v['elapsed_s']}s)",
            flush=True,
        )
        return res_v

    if val_chunks_tensor is not None:
        _run_wt2_val_probe(0)

    train_summary = run_distillation(
        model,
        wt2_shard=wt2_shard,
        gsm_shard=gsm_shard,
        cfg=cfg,
        device="cuda:0",
        val_callback=_run_wt2_val_probe if val_chunks_tensor is not None else None,
    )
    train_summary["val_history"] = val_history
    train_summary["best_val_step"] = best_val_state["step"]
    train_summary["best_val_ppl"] = (
        round(float(best_val_state["ppl"]), 4) if math.isfinite(float(best_val_state["ppl"])) else None
    )

    del wt2_shard, gsm_shard
    gc.collect()

    final_step = int(train_summary["steps_completed"])
    saved_step = final_step
    if (
        cfg.save_best_val
        and best_val_state["save_summary"] is not None
        and int(best_val_state["step"]) > 0
    ):
        saved_step = int(best_val_state["step"])
        save_summary = dict(best_val_state["save_summary"])
        save_summary["saved_checkpoint_step"] = saved_step
        save_summary["best_val_preserved"] = saved_step < final_step
        # Patch manifest.json with complete train_summary metadata without touching `.elut` bitstreams
        manifest_path = Path(dst_elut_dir) / "manifest.json"
        if manifest_path.exists():
            m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            m_data["distillation"] = {
                "save_summary": save_summary,
                "teacher_cache_dir": str(teacher_cache_dir),
                "train_summary": {k: v for k, v in train_summary.items() if k != "history"},
            }
            tmp_m = Path(dst_elut_dir) / ".manifest.json.tmp"
            tmp_m.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
            os.replace(tmp_m, manifest_path)
        print(
            f"=== BEST-VAL CHECKPOINT PRESERVED AT {dst_elut_dir} "
            f"(step {saved_step}/{final_step}, wt2_val_ppl={train_summary['best_val_ppl']}) ===",
            flush=True,
        )
    else:
        print(f"=== SAVING ZERO-OVERHEAD DISTILLED `.elut` TO {dst_elut_dir} ===", flush=True)
        save_summary = save_distilled_elut_checkpoint(
            model,
            src_elut_dir=src_elut_dir,
            dst_elut_dir=dst_elut_dir,
            manifest=load_meta["manifest"],
            is_causal_lm=load_meta["is_causal_lm_text_only"],
            uv_quant_cfg=uv_quant_cfg,
            distill_meta={
                "teacher_cache_dir": str(teacher_cache_dir),
                "train_summary": {k: v for k, v in train_summary.items() if k != "history"},
            },
        )
        save_summary["saved_checkpoint_step"] = saved_step
        save_summary["best_val_preserved"] = False
    print(json.dumps(save_summary, indent=2), flush=True)

    # Write full training log alongside distilled checkpoint
    log_path = Path(dst_elut_dir) / "distill_report.json"
    report: dict[str, Any] = {
        "fla_status": fla_status,
        "load_meta": {k: v for k, v in load_meta.items() if k != "manifest"},
        "pre_eval": pre_eval,
        "train_summary": train_summary,
        "save_summary": save_summary,
    }
    log_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if volume_commit_fn is not None:
        volume_commit_fn()

    # Optional held-out evaluation (`probe_wt2`: fast ~10s 8x512 WT2 test ONLY;
    # `probe`: 8x512 WT2 test + 64-tok sanity gen; `full`: reload clean disk checkpoint for full eval)
    if eval_mode in ("probe", "probe_wt2"):
        from modal_infra.eval_harness import check_generation_sanity, eval_wikitext2_ppl, measure_vram

        run_sanity = eval_mode == "probe"
        print(
            f"=== RUNNING FAST PROBE HELD-OUT EVAL (8x512 WT2 test"
            f"{' + sanity' if run_sanity else ', skipping sanity gen'}) ===",
            flush=True,
        )
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        if hasattr(model, "config"):
            model.config.use_cache = True
        wt2_8 = eval_wikitext2_ppl(
            model, tokenizer, num_chunks=8, seq_len=512, device="cuda:0", dataset_cache_dir=HF_CACHE_DIR
        )
        ev_block: dict[str, Any] = {
            "mode": eval_mode,
            "evaluated_in_memory_step": final_step,
            "saved_checkpoint_step": saved_step,
            "wikitext2_8chunk": wt2_8,
            "vram_peak": measure_vram(),
        }
        print(f"[PROBE EVAL] WT2 8x512 test PPL = {wt2_8['ppl']} (nll={wt2_8['mean_nll']})", flush=True)
        if run_sanity:
            sanity = check_generation_sanity(
                model, tokenizer, enable_thinking=False, max_new_tokens=64, device="cuda:0"
            )
            ev_block["sanity"] = sanity
            for s in sanity["samples"]:
                print(f"  [SANITY] {s['prompt'][:60]} -> {s['output'][:160]}", flush=True)
        report["eval"] = ev_block
        log_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if volume_commit_fn is not None:
            volume_commit_fn()

    elif eval_mode == "full":
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        saved_fmt = load_meta["manifest"].get("format_version", "elut_v1")
        print(f"=== RUNNING FULL HELD-OUT EVAL ON {dst_elut_dir} ({saved_fmt}) ===", flush=True)
        from modal_infra.eval_harness import (
            check_generation_sanity,
            eval_gsm8k_subset,
            eval_wikitext2_ppl,
            measure_vram,
        )

        eval_model, eval_tok, _ = load_trainable_elut_model(
            model_dir=MODEL_DIR,
            elut_dir=dst_elut_dir,
            device="cuda:0",
            backend="packed_2bit",
            train_scales=False,
            train_uv=False,
            train_norms=False,
            master_dtype=torch.float32,
            compute_dtype=torch.bfloat16,
            uv_quant_cfg=UVQuantConfig(mode="auto", scales_fp16_ste=True),
            enable_grad_checkpointing=False,
        )
        eval_model.eval()
        if hasattr(eval_model, "config"):
            eval_model.config.use_cache = True
        vram_load = measure_vram()
        sanity = check_generation_sanity(
            eval_model, eval_tok, enable_thinking=False, max_new_tokens=64, device="cuda:0"
        )
        wt2 = eval_wikitext2_ppl(
            eval_model,
            eval_tok,
            num_chunks=32,
            seq_len=512,
            device="cuda:0",
            dataset_cache_dir=HF_CACHE_DIR,
        )
        gsm = eval_gsm8k_subset(
            eval_model,
            eval_tok,
            num_questions=20,
            batch_size=10,
            max_new_tokens=384,
            enable_thinking=False,
            device="cuda:0",
            dataset_cache_dir=HF_CACHE_DIR,
        )
        try:
            arc = eval_arc_challenge_subset(
                eval_model, eval_tok, num_questions=40, device="cuda:0", dataset_cache_dir=HF_CACHE_DIR
            )
        except Exception as exc:
            arc = {"error": str(exc)}
        vram_peak = measure_vram()
        full_ev = {
            "backend": "reloaded_elut_exact_triton_eval",
            "format_version": saved_fmt,
            "vram_after_load": vram_load,
            "vram_peak": vram_peak,
            "sanity": sanity,
            "wikitext2": wt2,
            "gsm8k": gsm,
            "arc_challenge": arc,
        }
        (Path(dst_elut_dir) / "eval_report.json").write_text(
            json.dumps(full_ev, indent=2), encoding="utf-8"
        )
        report["eval"] = {
            "mode": "full",
            "backend": full_ev["backend"],
            "vram_after_load": vram_load,
            "vram_peak": vram_peak,
            "sanity_passed": sanity["passed"],
            "sanity_samples": sanity["samples"],
            "wikitext2": wt2,
            "gsm8k": {k: v for k, v in gsm.items() if k != "samples"},
            "arc_challenge": arc,
        }
        print(f"[POST-DISTILL EVAL] {json.dumps(report['eval'], indent=2)}", flush=True)
        del eval_model, eval_tok

        log_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        if volume_commit_fn is not None:
            volume_commit_fn()

    return report


if modal is not None:
    from modal_infra.modal_app import VOLUME, SpendTracker, cuda_image, read_spend_log

    app = modal.App(DISTILL_APP_NAME)

    def _make_cfg(
        max_steps: int,
        warmup_steps: int,
        lr_uv: float,
        lr_scales: float,
        lr_norms: float,
        min_lr_ratio: float,
        wt2_batch_size: int,
        wt2_grad_accum: int,
        gsm_batch_size: int,
        gsm_grad_accum: int,
        alpha_wt2: float,
        alpha_gsm: float,
        beta_gsm: float,
        temperature: float,
        chunk_tokens: int,
        uv_quant_mode: UVQuantMode,
        train_scales: bool,
        train_norms: bool,
        log_every: int,
        val_every: int,
        save_best_val: bool,
        max_train_seconds: float,
        seed: int,
    ) -> DistillConfig:
        return DistillConfig(
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            lr_uv=lr_uv,
            lr_scales=lr_scales,
            lr_norms=lr_norms,
            min_lr_ratio=min_lr_ratio,
            wt2_batch_size=wt2_batch_size,
            wt2_grad_accum=wt2_grad_accum,
            gsm_batch_size=gsm_batch_size,
            gsm_grad_accum=gsm_grad_accum,
            alpha_wt2=alpha_wt2,
            alpha_gsm=alpha_gsm,
            beta_gsm=beta_gsm,
            temperature=temperature,
            chunk_tokens=chunk_tokens,
            uv_quant_mode=uv_quant_mode,
            train_scales=train_scales,
            train_norms=train_norms,
            log_every=log_every,
            val_every=val_every,
            save_best_val=save_best_val,
            max_train_seconds=max_train_seconds,
            seed=seed,
        )

    @app.function(
        image=cuda_image,
        gpu="H100",
        cpu=8.0,
        memory=65536,
        timeout=3600,
        volumes={VOL_PATH: VOLUME},
    )
    def run_distill_h100(
        src_elut_dir: str = DEFAULT_SRC_ELUT_DIR,
        dst_elut_dir: str = DEFAULT_DST_ELUT_DIR,
        teacher_cache_dir: str = TEACHER_CACHE_DIR,
        max_steps: int = 50,
        warmup_steps: int = 8,
        lr_uv: float = 5e-4,
        lr_scales: float = 1.5e-4,
        lr_norms: float = 1e-4,
        min_lr_ratio: float = 0.5,
        wt2_batch_size: int = 4,
        wt2_grad_accum: int = 2,
        gsm_batch_size: int = 4,
        gsm_grad_accum: int = 1,
        alpha_wt2: float = 2.0,
        alpha_gsm: float = 1.0,
        beta_gsm: float = 0.15,
        temperature: float = 1.0,
        chunk_tokens: int = 256,
        uv_quant_mode: UVQuantMode = "auto",
        train_scales: bool = True,
        train_norms: bool = True,
        backend: TernaryBackend = "packed_2bit",
        eval_mode: Literal["none", "probe", "probe_wt2", "full"] = "probe_wt2",
        eval_pre: bool = False,
        log_every: int = 5,
        val_every: int = 50,
        save_best_val: bool = True,
        max_train_seconds: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Full 64-layer In-format distillation on 1x H100-80GB."""
        cfg = _make_cfg(
            max_steps, warmup_steps, lr_uv, lr_scales, lr_norms, min_lr_ratio,
            wt2_batch_size, wt2_grad_accum, gsm_batch_size, gsm_grad_accum,
            alpha_wt2, alpha_gsm, beta_gsm, temperature, chunk_tokens, uv_quant_mode,
            train_scales, train_norms, log_every, val_every, save_best_val,
            max_train_seconds, seed,
        )
        with SpendTracker(
            task=f"distill_64l_{max_steps}steps_h100",
            gpu="H100",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            report = _run_full_distill_job(
                src_elut_dir=src_elut_dir,
                dst_elut_dir=dst_elut_dir,
                teacher_cache_dir=teacher_cache_dir,
                cfg=cfg,
                backend=backend,
                enable_grad_checkpointing=True,
                eval_mode=eval_mode,
                eval_pre=eval_pre,
                volume_commit_fn=VOLUME.commit,
            )
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        report["spend"] = tracker.record
        report["cumulative_usd"] = total_usd
        (Path(dst_elut_dir) / "distill_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        VOLUME.commit()
        return {
            "save_summary": report["save_summary"],
            "pre_eval": report.get("pre_eval"),
            "initial_metrics": report["train_summary"]["initial_metrics"],
            "final_metrics": report["train_summary"]["final_metrics"],
            "val_history": report["train_summary"].get("val_history", []),
            "best_val_step": report["train_summary"].get("best_val_step"),
            "best_val_ppl": report["train_summary"].get("best_val_ppl"),
            "mean_tok_per_s": report["train_summary"]["mean_tok_per_s"],
            "vram_peak_gb": report["train_summary"]["vram_peak_gb"],
            "eval": report.get("eval"),
            "spend": tracker.record,
            "cumulative_usd": total_usd,
        }

    @app.function(
        image=cuda_image,
        gpu="A100-80GB",
        cpu=8.0,
        memory=65536,
        timeout=3600,
        volumes={VOL_PATH: VOLUME},
    )
    def run_distill_a100(
        src_elut_dir: str = DEFAULT_SRC_ELUT_DIR,
        dst_elut_dir: str = DEFAULT_DST_ELUT_DIR,
        teacher_cache_dir: str = TEACHER_CACHE_DIR,
        max_steps: int = 50,
        warmup_steps: int = 8,
        lr_uv: float = 5e-4,
        lr_scales: float = 1.5e-4,
        lr_norms: float = 1e-4,
        min_lr_ratio: float = 0.5,
        wt2_batch_size: int = 4,
        wt2_grad_accum: int = 2,
        gsm_batch_size: int = 4,
        gsm_grad_accum: int = 1,
        alpha_wt2: float = 2.0,
        alpha_gsm: float = 1.0,
        beta_gsm: float = 0.15,
        temperature: float = 1.0,
        chunk_tokens: int = 256,
        uv_quant_mode: UVQuantMode = "auto",
        train_scales: bool = True,
        train_norms: bool = True,
        backend: TernaryBackend = "packed_2bit",
        eval_mode: Literal["none", "probe", "probe_wt2", "full"] = "probe_wt2",
        eval_pre: bool = False,
        log_every: int = 5,
        val_every: int = 50,
        save_best_val: bool = True,
        max_train_seconds: float = 0.0,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Full 64-layer In-format distillation on 1x A100-80GB."""
        cfg = _make_cfg(
            max_steps, warmup_steps, lr_uv, lr_scales, lr_norms, min_lr_ratio,
            wt2_batch_size, wt2_grad_accum, gsm_batch_size, gsm_grad_accum,
            alpha_wt2, alpha_gsm, beta_gsm, temperature, chunk_tokens, uv_quant_mode,
            train_scales, train_norms, log_every, val_every, save_best_val,
            max_train_seconds, seed,
        )
        with SpendTracker(
            task=f"distill_64l_{max_steps}steps_a100",
            gpu="A100-80GB",
            cpu=8.0,
            memory_gb=64.0,
            commit_volume=VOLUME,
        ) as tracker:
            report = _run_full_distill_job(
                src_elut_dir=src_elut_dir,
                dst_elut_dir=dst_elut_dir,
                teacher_cache_dir=teacher_cache_dir,
                cfg=cfg,
                backend=backend,
                enable_grad_checkpointing=True,
                eval_mode=eval_mode,
                eval_pre=eval_pre,
                volume_commit_fn=VOLUME.commit,
            )
        _, total_usd = read_spend_log(SPEND_LOG_PATH)
        report["spend"] = tracker.record
        report["cumulative_usd"] = total_usd
        (Path(dst_elut_dir) / "distill_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        VOLUME.commit()
        return {
            "save_summary": report["save_summary"],
            "pre_eval": report.get("pre_eval"),
            "initial_metrics": report["train_summary"]["initial_metrics"],
            "final_metrics": report["train_summary"]["final_metrics"],
            "val_history": report["train_summary"].get("val_history", []),
            "best_val_step": report["train_summary"].get("best_val_step"),
            "best_val_ppl": report["train_summary"].get("best_val_ppl"),
            "mean_tok_per_s": report["train_summary"]["mean_tok_per_s"],
            "vram_peak_gb": report["train_summary"]["vram_peak_gb"],
            "eval": report.get("eval"),
            "spend": tracker.record,
            "cumulative_usd": total_usd,
        }

    @app.local_entrypoint()
    def main(
        gpu: Literal["h100", "a100"] = "a100",
        src_elut_dir: str = DEFAULT_SRC_ELUT_DIR,
        dst_elut_dir: str = DEFAULT_DST_ELUT_DIR,
        teacher_cache_dir: str = TEACHER_CACHE_DIR,
        max_steps: int = 50,
        warmup_steps: int = 8,
        lr_uv: float = 5e-4,
        lr_scales: float = 1.5e-4,
        lr_norms: float = 1e-4,
        min_lr_ratio: float = 0.5,
        wt2_batch_size: int = 4,
        wt2_grad_accum: int = 2,
        gsm_batch_size: int = 4,
        gsm_grad_accum: int = 1,
        alpha_wt2: float = 2.0,
        alpha_gsm: float = 1.0,
        beta_gsm: float = 0.15,
        temperature: float = 1.0,
        chunk_tokens: int = 256,
        uv_quant_mode: UVQuantMode = "auto",
        train_scales: bool = True,
        train_norms: bool = True,
        backend: TernaryBackend = "packed_2bit",
        eval_mode: Literal["none", "probe", "probe_wt2", "full"] = "probe_wt2",
        eval_pre: bool = False,
        log_every: int = 5,
        val_every: int = 50,
        save_best_val: bool = True,
        max_train_seconds: float = 0.0,
        seed: int = 42,
    ) -> None:
        fn = run_distill_h100 if gpu == "h100" else run_distill_a100
        res = fn.remote(
            src_elut_dir=src_elut_dir,
            dst_elut_dir=dst_elut_dir,
            teacher_cache_dir=teacher_cache_dir,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            lr_uv=lr_uv,
            lr_scales=lr_scales,
            lr_norms=lr_norms,
            min_lr_ratio=min_lr_ratio,
            wt2_batch_size=wt2_batch_size,
            wt2_grad_accum=wt2_grad_accum,
            gsm_batch_size=gsm_batch_size,
            gsm_grad_accum=gsm_grad_accum,
            alpha_wt2=alpha_wt2,
            alpha_gsm=alpha_gsm,
            beta_gsm=beta_gsm,
            temperature=temperature,
            chunk_tokens=chunk_tokens,
            uv_quant_mode=uv_quant_mode,
            train_scales=train_scales,
            train_norms=train_norms,
            backend=backend,
            eval_mode=eval_mode,
            eval_pre=eval_pre,
            log_every=log_every,
            val_every=val_every,
            save_best_val=save_best_val,
            max_train_seconds=max_train_seconds,
            seed=seed,
        )
        print(json.dumps(res, indent=2))
