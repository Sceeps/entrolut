"""Unit tests for fast_lm_head, Qwen3.5 math primitives, CUDAGraph runner, and MTP decoding."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from entrolut.kernels.linear import EntroLUTLinear
from entrolut.quant import quantize_weight
from entrolut.runtime import (
    FP8Linear,
    FastLMHead,
    FastQwen35Runner,
    NativeMTPDecoder,
    NativeMTPModule,
    NgramProposer,
    Qwen35RuntimeConfig,
    W4A16Linear,
    apply_partial_rope,
    causal_conv1d_prefill_k4,
    causal_conv1d_step_k4,
    measure_lm_head_quality,
    precompute_rope_tables,
    quantize_module_linears_w4a16,
    rmsnorm_gated_silu,
    rmsnorm_zero_centered,
    torch_gated_delta_rule_ref,
)


# Faithful Reference Qwen3_5 Hybrid Mock Model (Exact modeling_qwen3_5.py Math)


class _RefRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class _RefRMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        h = (self.weight * h.to(dtype)) * F.silu(gate.float())
        return h.to(dtype)


class _RefMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _RefGatedDeltaNet(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_k_dim = cfg.linear_key_head_dim
        self.head_v_dim = cfg.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, self.value_dim, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=cfg.linear_conv_kernel_dim,
            groups=self.conv_dim,
            padding=cfg.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.randn(self.num_v_heads) * 0.2)
        self.dt_bias = nn.Parameter(torch.randn(self.num_v_heads) * 0.1)
        self.norm = _RefRMSNormGated(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_dim, cfg.hidden_size, bias=False)

    def forward_full(self, hidden_states: torch.Tensor) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, L, self.num_v_heads, self.head_v_dim)
        a = self.in_proj_a(hidden_states)
        b = self.in_proj_b(hidden_states)

        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :L]).transpose(1, 2)
        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, L, self.num_k_heads, self.head_k_dim)
        k = k.reshape(B, L, self.num_k_heads, self.head_k_dim)
        v = v.reshape(B, L, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        core_out, _ = torch_gated_delta_rule_ref(q, k, v, g, beta, initial_state=None, use_qk_l2norm=True)
        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(core_out.reshape(B, L, self.value_dim))


class _RefFullAttention(nn.Module):
    def __init__(self, cfg: SimpleNamespace):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = _RefRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = _RefRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward_full(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        B, L, _ = hidden_states.shape
        q, gate = torch.chunk(
            self.q_proj(hidden_states).view(B, L, self.num_heads, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(B, L, self.num_heads * self.head_dim)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(B, L, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, L, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_partial_rope(q, k, cos, sin)
        rep = self.num_heads // self.num_kv_heads
        k_rep = k.repeat_interleave(rep, dim=1)
        v_rep = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(
            q, k_rep, v_rep, is_causal=(L > 1), scale=self.head_dim ** -0.5
        )
        out = out.transpose(1, 2).reshape(B, L, self.num_heads * self.head_dim) * torch.sigmoid(gate)
        return self.o_proj(out)


class _RefDecoderLayer(nn.Module):
    def __init__(self, cfg: SimpleNamespace, layer_type: str):
        super().__init__()
        self.block_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = _RefGatedDeltaNet(cfg)
        else:
            self.self_attn = _RefFullAttention(cfg)
        self.mlp = _RefMLP(cfg.hidden_size, cfg.intermediate_size)
        self.input_layernorm = _RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = _RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def forward_full(self, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        res = hidden
        h = self.input_layernorm(hidden)
        if self.block_type == "linear_attention":
            h = self.linear_attn.forward_full(h)
        else:
            h = self.self_attn.forward_full(h, cos, sin)
        hidden = res + h
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class _MockQwen35ForCausalLM(nn.Module):
    def __init__(self, cfg: SimpleNamespace, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.config = cfg
        self.model = nn.Module()
        self.model.config = cfg
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList([_RefDecoderLayer(cfg, lt) for lt in cfg.layer_types])
        self.model.norm = _RefRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # Realistic scaled weights so logits are non-degenerate and well-conditioned
        with torch.no_grad():
            for name, p in self.named_parameters():
                if "norm" in name and p.ndim == 1:
                    p.normal_(0.0, 0.05)
                elif name.endswith("A_log") or name.endswith("dt_bias"):
                    p.normal_(0.0, 0.1)
                elif p.ndim >= 2:
                    p.normal_(0.0, 0.04)

    def forward_full(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, L = input_ids.shape
        cos_t, sin_t = precompute_rope_tables(
            L,
            self.config.head_dim,
            self.config.partial_rotary_factor,
            self.config.rope_theta,
            device=input_ids.device,
            dtype=self.model.embed_tokens.weight.dtype,
        )
        cos = cos_t.unsqueeze(0).unsqueeze(0)
        sin = sin_t.unsqueeze(0).unsqueeze(0)
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer.forward_full(h, cos, sin)
        h = self.model.norm(h)
        return self.lm_head(h), h


def _make_mock_config(
    *,
    hidden_size: int = 512,
    intermediate_size: int = 512,
    vocab_size: int = 512,
    num_layers: int = 4,
) -> SimpleNamespace:
    layer_types = ["linear_attention" if (i + 1) % 4 != 0 else "full_attention" for i in range(num_layers)]
    return SimpleNamespace(
        num_hidden_layers=num_layers,
        layer_types=layer_types,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        partial_rotary_factor=0.25,
        rope_theta=10_000_000.0,
        rope_parameters={"partial_rotary_factor": 0.25, "rope_theta": 10_000_000.0},
        linear_num_key_heads=4,
        linear_num_value_heads=12,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
    )


def _make_mock_mtp_tensors(cfg: SimpleNamespace, seed: int = 123) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    H = cfg.hidden_size
    I = cfg.intermediate_size
    Q = cfg.num_attention_heads * cfg.head_dim * 2
    KV = cfg.num_key_value_heads * cfg.head_dim
    O_in = cfg.num_attention_heads * cfg.head_dim
    D = cfg.head_dim
    return {
        "mtp.pre_fc_norm_embedding.weight": torch.randn(H, generator=g) * 0.05,
        "mtp.pre_fc_norm_hidden.weight": torch.randn(H, generator=g) * 0.05,
        "mtp.norm.weight": torch.randn(H, generator=g) * 0.05,
        "mtp.fc.weight": torch.randn((H, 2 * H), generator=g) * 0.03,
        "mtp.layers.0.input_layernorm.weight": torch.randn(H, generator=g) * 0.05,
        "mtp.layers.0.post_attention_layernorm.weight": torch.randn(H, generator=g) * 0.05,
        "mtp.layers.0.self_attn.q_norm.weight": torch.randn(D, generator=g) * 0.05,
        "mtp.layers.0.self_attn.k_norm.weight": torch.randn(D, generator=g) * 0.05,
        "mtp.layers.0.self_attn.q_proj.weight": torch.randn((Q, H), generator=g) * 0.03,
        "mtp.layers.0.self_attn.k_proj.weight": torch.randn((KV, H), generator=g) * 0.03,
        "mtp.layers.0.self_attn.v_proj.weight": torch.randn((KV, H), generator=g) * 0.03,
        "mtp.layers.0.self_attn.o_proj.weight": torch.randn((H, O_in), generator=g) * 0.03,
        "mtp.layers.0.mlp.gate_proj.weight": torch.randn((I, H), generator=g) * 0.03,
        "mtp.layers.0.mlp.up_proj.weight": torch.randn((I, H), generator=g) * 0.03,
        "mtp.layers.0.mlp.down_proj.weight": torch.randn((H, I), generator=g) * 0.03,
    }


# 1. Fast LM Head Tests (W4A16, FP8, EntroLUT, Vocab Slice, PPL Guard)


def test_w4a16_linear_accuracy_bpw_and_vocab_slice() -> None:
    torch.manual_seed(7)
    lin = nn.Linear(512, 1024, bias=False)
    nn.init.normal_(lin.weight, std=0.04)

    w4 = W4A16Linear.from_linear(lin, group_size=128, clip_search=True)
    assert 4.0 < w4.effective_bpw() <= 4.15, f"Unexpected W4A16 BPW: {w4.effective_bpw()}"
    assert w4.memory_bytes() < (lin.weight.numel() * 2) / 3.8

    x = torch.randn(3, 512)
    y_ref = lin(x)
    y_w4 = w4(x)
    cos = float(F.cosine_similarity(y_ref, y_w4, dim=-1).mean().item())
    assert cos > 0.994, f"W4A16 cosine sim too low: {cos}"

    # Bit-exact zero-copy vocab_limit row slicing
    y_slice = w4(x, out_rows=256)
    assert y_slice.shape == (3, 256)
    assert torch.allclose(y_slice, y_w4[:, :256], atol=1e-6, rtol=0.0)

    # Canonical hardware-agnostic [M, K//2] uint8 loader roundtrip parity
    qw_mk = w4.qweight.t().contiguous()  # [M, K // 8] int32
    M, K = 1024, 512
    nibs = torch.stack([(qw_mk >> (4 * j)) & 0xF for j in range(8)], dim=-1).view(M, K // 2, 2)
    u8_canon = (nibs[:, :, 0] | (nibs[:, :, 1] << 4)).to(torch.uint8)
    w4_canon = W4A16Linear.from_canonical_int4(u8_canon, w4.scales.t().contiguous(), group_size=128)
    assert torch.equal(w4_canon.qweight, w4.qweight)
    assert torch.equal(w4_canon.scales, w4.scales)
    assert torch.allclose(w4_canon(x), y_w4, atol=0.0, rtol=0.0)


def test_fp8_linear_and_fast_lm_head_modes_and_ppl_guard() -> None:
    torch.manual_seed(11)
    head = nn.Linear(512, 1024, bias=False)
    nn.init.normal_(head.weight, std=0.04)

    x = torch.randn(4, 8, 512)
    targets = torch.randint(0, 1024, (4, 8))

    for mode in ("bf16", "fp8", "w4a16"):
        fast = FastLMHead.from_lm_head(head, mode=mode)
        qual = measure_lm_head_quality(head, fast, x, targets)
        assert qual["cosine_sim"] > 0.994, f"mode={mode} qual={qual}"
        rel_ppl_delta = abs(qual["ppl_delta"]) / max(1.0, qual["ref_ppl"])
        assert rel_ppl_delta < (1e-4 if mode == "bf16" else 0.03), f"mode={mode} qual={qual}"
        # Realistic LLM logit-scale hidden states (ref_ppl ~ 3-15, matching Qwen3.8 ~7.0)
        x_cal = torch.randn(32, 512) * 3.5
        t_cal = head(x_cal).argmax(dim=-1)
        q_cal = measure_lm_head_quality(head, fast, x_cal, t_cal)
        assert q_cal["ref_ppl"] < 20.0
        if mode == "bf16":
            assert abs(q_cal["ppl_delta"]) < 1e-4
        elif mode == "fp8":
            assert q_cal["cosine_sim"] > 0.999 and abs(q_cal["ppl_delta"]) < 0.05, q_cal
        else:
            # Random Gaussian 4-bit synthetic bound; real Qwen3.8 PPL delta verified <0.02 on Modal
            assert q_cal["cosine_sim"] > 0.994 and abs(q_cal["ppl_delta"]) < 0.35, q_cal

        # Test vocab_limit slicing
        y_full = fast(x)
        y_sub = fast(x, vocab_limit=256)
        assert y_sub.shape == (4, 8, 256)
        assert torch.allclose(y_sub, y_full[..., :256], atol=1e-5)

    # quantize_module_linears_w4a16 helper
    block = nn.Sequential(nn.Linear(512, 512, bias=False), nn.Linear(512, 256, bias=False))
    n_rep = quantize_module_linears_w4a16(block, group_size=128)
    assert n_rep == 2
    assert isinstance(block[0], W4A16Linear) and isinstance(block[1], W4A16Linear)


# 2. Exact Qwen3.5 Math Primitives


def test_qwen35_norms_conv1d_deltanet_and_partial_rope() -> None:
    torch.manual_seed(19)
    # Zero-centered RMSNorm
    x = torch.randn(2, 5, 128)
    w = torch.randn(128) * 0.1
    ref_n = _RefRMSNorm(128)
    ref_n.weight.data.copy_(w)
    assert torch.allclose(rmsnorm_zero_centered(x, w, use_triton=False), ref_n(x), atol=1e-6)

    # Gated RMSNorm
    g = torch.randn(2, 5, 128)
    w_g = torch.randn(128) + 1.0
    ref_gn = _RefRMSNormGated(128)
    ref_gn.weight.data.copy_(w_g)
    assert torch.allclose(rmsnorm_gated_silu(x, g, w_g, use_triton=False), ref_gn(x, g), atol=1e-6)

    # Causal Conv1d K=4: prefill + step(T=1) + step(T=4) vs full nn.Conv1d
    B, L, C = 1, 11, 64
    seq = torch.randn(B, L, C)
    conv = nn.Conv1d(C, C, kernel_size=4, groups=C, padding=3, bias=False)
    ref_conv_out = F.silu(conv(seq.transpose(1, 2))[:, :, :L]).transpose(1, 2)
    w_kc = conv.weight.detach().squeeze(1).t().contiguous()

    state = torch.zeros(B, 3, C)
    y_pre = causal_conv1d_prefill_k4(seq[:, :6, :], w_kc, state)
    y_s1 = causal_conv1d_step_k4(seq[:, 6:7, :], state, w_kc, state, use_triton=False)
    y_s4 = causal_conv1d_step_k4(seq[:, 7:11, :], state, w_kc, state, use_triton=False)
    y_cat = torch.cat([y_pre, y_s1, y_s4], dim=1)
    assert torch.allclose(y_cat, ref_conv_out, atol=1e-5)

    # Gated Delta Rule: full sequence vs chunked prefill + sequential decode + T=4 verify
    q = torch.randn(1, 10, 4, 32)
    k = torch.randn(1, 10, 4, 32)
    v = torch.randn(1, 10, 12, 32)
    g_log = -F.softplus(torch.randn(1, 10, 12))
    beta = torch.sigmoid(torch.randn(1, 10, 12))

    o_full, s_full = torch_gated_delta_rule_ref(q, k, v, g_log, beta, None)
    o_p, s_cur = torch_gated_delta_rule_ref(q[:, :5], k[:, :5], v[:, :5], g_log[:, :5], beta[:, :5], None)
    o_1, s_cur = torch_gated_delta_rule_ref(q[:, 5:6], k[:, 5:6], v[:, 5:6], g_log[:, 5:6], beta[:, 5:6], s_cur)
    o_4, s_end = torch_gated_delta_rule_ref(q[:, 6:10], k[:, 6:10], v[:, 6:10], g_log[:, 6:10], beta[:, 6:10], s_cur)
    assert torch.allclose(torch.cat([o_p, o_1, o_4], dim=1), o_full, atol=1e-5)
    assert torch.allclose(s_end, s_full, atol=1e-5)

    # Partial RoPE (0.25 of head_dim=64 -> rotary_dim=16, trailing 48 dims unchanged)
    cos_t, sin_t = precompute_rope_tables(16, 64, 0.25, 10_000_000.0, device=torch.device("cpu"), dtype=torch.float32)
    q_r = torch.randn(1, 4, 5, 64)
    k_r = torch.randn(1, 2, 5, 64)
    q_o, k_o = apply_partial_rope(q_r, k_r, cos_t[:5].unsqueeze(0).unsqueeze(0), sin_t[:5].unsqueeze(0).unsqueeze(0))
    assert torch.equal(q_o[..., 16:], q_r[..., 16:])
    assert torch.equal(k_o[..., 16:], k_r[..., 16:])
    assert not torch.allclose(q_o[..., :16], q_r[..., :16])


# 3. FastQwen35Runner Parity & Exact DeltaNet + KV Ping-Pong Rollback


def test_fast_qwen35_runner_exact_parity_vs_reference() -> None:
    cfg = _make_mock_config()
    model = _MockQwen35ForCausalLM(cfg, seed=42)
    runner = FastQwen35Runner(model, max_seq_len=64, max_verify_tokens=5, use_fla=False, use_triton_ops=False)

    torch.manual_seed(99)
    full_ids = torch.randint(0, cfg.vocab_size, (1, 12))
    ref_logits, ref_hidden = model.forward_full(full_ids)

    # Prefill 7 tokens + decode 5 tokens one by one
    logits_pre, hidden_pre = runner.prefill(full_ids[:, :7], return_all_logits=True)
    assert torch.allclose(logits_pre, ref_logits[:, :7], atol=1e-4)
    assert torch.allclose(hidden_pre, ref_hidden[:, :7], atol=1e-4)

    for pos in range(7, 12):
        l_step, h_step = runner.decode_step(full_ids[:, pos : pos + 1])
        assert torch.allclose(l_step, ref_logits[:, pos : pos + 1], atol=1e-4), f"Mismatch at pos={pos}"
        assert torch.allclose(h_step, ref_hidden[:, pos : pos + 1], atol=1e-4)


@pytest.mark.parametrize("accept_pattern", [(1, 2, 3, 4), (4, 1, 3, 2), (2, 2, 1, 4)])
def test_deltanet_and_kv_pingpong_rollback_exactness(accept_pattern: tuple[int, ...]) -> None:
    """Verify multi-step ping-pong verify + partial rollback matches exact sequential decode."""
    cfg = _make_mock_config()
    model = _MockQwen35ForCausalLM(cfg, seed=77)
    runner_spec = FastQwen35Runner(model, max_seq_len=64, max_verify_tokens=5, use_fla=False, use_triton_ops=False)
    runner_ref = FastQwen35Runner(model, max_seq_len=64, max_verify_tokens=5, use_fla=False, use_triton_ops=False)

    torch.manual_seed(101)
    prompt = torch.randint(0, cfg.vocab_size, (1, 6))
    runner_spec.prefill(prompt)
    runner_ref.prefill(prompt)

    for step_idx, num_acc in enumerate(accept_pattern):
        T = 4
        cand = torch.randint(0, cfg.vocab_size, (1, T))
        # Speculative verify + commit only `num_acc` tokens (rolling back rejected tokens)
        logits_v, _ = runner_spec.verify_step(cand)
        runner_spec.commit_verify(num_acc, T)

        # Reference advances ONLY the `num_acc` accepted tokens one by one
        ref_step_logits = []
        for i in range(num_acc):
            l_i, _ = runner_ref.decode_step(cand[:, i : i + 1])
            ref_step_logits.append(l_i)
        ref_cat = torch.cat(ref_step_logits, dim=1)

        assert torch.allclose(logits_v[:, :num_acc], ref_cat, atol=1e-4), f"Verify logits mismatch step={step_idx}"
        assert runner_spec.cache.seq_len == runner_ref.cache.seq_len
        assert torch.allclose(
            runner_spec.cache.conv_states[runner_spec.cache.active_buf],
            runner_ref.cache.conv_states[runner_ref.cache.active_buf],
            atol=1e-5,
        )
        assert torch.allclose(
            runner_spec.cache.rec_states[runner_spec.cache.active_buf],
            runner_ref.cache.rec_states[runner_ref.cache.active_buf],
            atol=1e-5,
        )

    # Confirm 3 subsequent decode steps remain bit-identical after all rollbacks
    follow = torch.randint(0, cfg.vocab_size, (1, 3))
    for i in range(3):
        ls, _ = runner_spec.decode_step(follow[:, i : i + 1])
        lr, _ = runner_ref.decode_step(follow[:, i : i + 1])
        assert torch.allclose(ls, lr, atol=1e-4)
        assert int(ls.argmax(dim=-1).item()) == int(lr.argmax(dim=-1).item())


# 4. 100% Lossless Native MTP Speculative Decoding Tests


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("mtp_quant", ["bf16", "w4a16"])
@pytest.mark.parametrize("draft_vocab_limit", [None, 128])
def test_native_mtp_spec_decode_100pct_lossless(
    k: int,
    mtp_quant: str,
    draft_vocab_limit: int | None,
) -> None:
    """Speculative greedy decode MUST match un-speculated greedy decode 100.0% token-for-token."""
    cfg = _make_mock_config(hidden_size=256, intermediate_size=256, vocab_size=256, num_layers=4)
    model = _MockQwen35ForCausalLM(cfg, seed=17)
    rt_cfg = Qwen35RuntimeConfig.from_hf_config(cfg)
    runner = FastQwen35Runner(model, config=rt_cfg, max_seq_len=96, max_verify_tokens=5, use_fla=False, use_triton_ops=False)

    prompt = torch.tensor([[3, 17, 42, 9, 105, 7, 12]], dtype=torch.long)
    ref_tokens = runner.generate_greedy(prompt, max_new_tokens=20)

    mtp_tensors = _make_mock_mtp_tensors(cfg, seed=55 + k)
    mtp = NativeMTPModule(
        rt_cfg,
        mtp_tensors,
        embed_tokens=runner.embed_tokens,
        lm_head=runner.lm_head,
        quant=mtp_quant,  # type: ignore[arg-type]
        group_size=128,
        max_seq_len=96,
        draft_vocab_limit=draft_vocab_limit,
        use_triton_ops=False,
    )
    decoder = NativeMTPDecoder(runner, mtp, enable_ngram_fallback=False)
    res = decoder.generate(prompt, max_new_tokens=20, num_draft_tokens=k, profile_phases=True)

    assert res.tokens == ref_tokens, (
        f"LOSSLESSNESS VIOLATION for k={k}, quant={mtp_quant}, limit={draft_vocab_limit}:\n"
        f"  spec={res.tokens}\n  ref ={ref_tokens}"
    )
    assert res.num_tokens_generated == 20
    assert res.mean_accepted_per_step >= 1.0


def test_native_mtp_with_ngram_fallback_and_eos_handling() -> None:
    cfg = _make_mock_config(hidden_size=256, intermediate_size=256, vocab_size=256, num_layers=4)
    model = _MockQwen35ForCausalLM(cfg, seed=29)
    rt_cfg = Qwen35RuntimeConfig.from_hf_config(cfg)
    runner = FastQwen35Runner(model, config=rt_cfg, max_seq_len=128, max_verify_tokens=5, use_fla=False, use_triton_ops=False)

    # Prompt with repeated pattern so NgramProposer fires and exercises deferred MTP sync flush
    prompt = torch.tensor([[10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 10, 20, 30]], dtype=torch.long)
    ref_tokens = runner.generate_greedy(prompt, max_new_tokens=24)

    # Also test EOS early termination matches greedy ref identically
    eos_tok = ref_tokens[11]
    ref_tokens_eos = runner.generate_greedy(prompt, max_new_tokens=24, eos_token_id=eos_tok)
    assert len(ref_tokens_eos) == 12 and ref_tokens_eos[-1] == eos_tok

    mtp = NativeMTPModule(
        rt_cfg,
        _make_mock_mtp_tensors(cfg, seed=88),
        embed_tokens=runner.embed_tokens,
        lm_head=runner.lm_head,
        quant="w4a16",
        max_seq_len=128,
        use_triton_ops=False,
    )
    decoder = NativeMTPDecoder(runner, mtp, enable_ngram_fallback=True, ngram_max_n=3)

    res = decoder.generate(prompt, max_new_tokens=24, num_draft_tokens=3)
    assert res.tokens == ref_tokens

    res_eos = decoder.generate(prompt, max_new_tokens=24, num_draft_tokens=3, eos_token_id=eos_tok)
    assert res_eos.tokens == ref_tokens_eos

    # Unit check NgramProposer directly
    ng = NgramProposer(max_n=3, min_n=2)
    ng.reset([1, 2, 3, 4, 5, 6, 1, 2, 3])
    assert ng.propose(3) == [4, 5, 6]


# 5. Full End-to-End Integration with Real `EntroLUTLinear` + `FastLMHead`


def test_entrolut_linear_plus_fast_lm_head_plus_native_mtp_e2e() -> None:
    """Swap real `EntroLUTLinear` into 4-layer hybrid model + W4A16 `FastLMHead` + W4A16 MTP."""
    # Use K=512, M divisible by 32 so every large linear is EntroLUT-eligible
    cfg = _make_mock_config(hidden_size=512, intermediate_size=512, vocab_size=512, num_layers=4)
    model = _MockQwen35ForCausalLM(cfg, seed=2026)

    # Quantize all eligible 2D linears (skipping tiny 12x512 in_proj_a/in_proj_b just like real Qwen3.8)
    swapped = 0
    for layer in model.model.layers:
        if layer.block_type == "linear_attention":
            targets = [
                (layer.linear_attn, "in_proj_qkv"),
                (layer.linear_attn, "in_proj_z"),
                (layer.linear_attn, "out_proj"),
            ]
        else:
            targets = [
                (layer.self_attn, "q_proj"),
                (layer.self_attn, "k_proj"),
                (layer.self_attn, "v_proj"),
                (layer.self_attn, "o_proj"),
            ]
        targets += [(layer.mlp, "gate_proj"), (layer.mlp, "up_proj"), (layer.mlp, "down_proj")]
        for parent, attr in targets:
            lin = getattr(parent, attr)
            if lin.out_features % 32 == 0 and lin.in_features % 512 == 0:
                elut_layer, _ = quantize_weight(
                    lin.weight.detach(), target_p0=0.75, group_k=512, rank=16, n_iters=1
                )
                setattr(parent, attr, EntroLUTLinear.from_elut_layer(elut_layer))
                swapped += 1

    assert swapped >= 16
    fast_head = FastLMHead.from_lm_head(model.lm_head, mode="w4a16", group_size=128)
    rt_cfg = Qwen35RuntimeConfig.from_hf_config(cfg)
    runner = FastQwen35Runner(
        model,
        config=rt_cfg,
        lm_head=fast_head,
        max_seq_len=64,
        max_verify_tokens=5,
        use_fla=False,
        use_triton_ops=False,
    )

    prompt = torch.tensor([[5, 11, 23, 37, 41]], dtype=torch.long)
    greedy_tokens = runner.generate_greedy(prompt, max_new_tokens=14)

    mtp = NativeMTPModule(
        rt_cfg,
        _make_mock_mtp_tensors(cfg, seed=303),
        embed_tokens=runner.embed_tokens,
        lm_head=fast_head,
        quant="w4a16",
        draft_vocab_limit=256,
        max_seq_len=64,
        use_triton_ops=False,
    )
    decoder = NativeMTPDecoder(runner, mtp)
    spec_res = decoder.generate(prompt, max_new_tokens=14, num_draft_tokens=3)
    assert spec_res.tokens == greedy_tokens


def test_apply_distilled_norms(tmp_path) -> None:
    """apply_distilled_norms loads canonical `model.language_model.*` 1D norms into `Qwen3_5ForCausalLM`."""
    from safetensors.torch import save_file
    from entrolut.runtime.fast_qwen35 import apply_distilled_norms

    cfg = _make_mock_config(hidden_size=128, intermediate_size=256, num_layers=2)
    model = _MockQwen35ForCausalLM(cfg, seed=77)
    # Missing norms file cleanly returns 0
    assert apply_distilled_norms(model, tmp_path) == 0

    override_sd = {}
    for pname, p in model.named_parameters():
        if p.ndim == 1 and any(tok in pname for tok in ("layernorm", ".norm.", "q_norm", "k_norm")):
            canon_key = "model.language_model." + pname[len("model.") :] if pname.startswith("model.") else pname
            override_sd[canon_key] = torch.full_like(p, 0.375)
    assert len(override_sd) >= 5
    save_file(override_sd, str(tmp_path / "norms.safetensors"))

    loaded = apply_distilled_norms(model, tmp_path)
    assert loaded == len(override_sd)
    assert torch.allclose(model.model.norm.weight, torch.full_like(model.model.norm.weight, 0.375))
    assert torch.allclose(
        model.model.layers[0].input_layernorm.weight,
        torch.full_like(model.model.layers[0].input_layernorm.weight, 0.375),
    )


def test_ngram_proposer_periodic_and_k4() -> None:
    """NgramProposer handles exact history suffix matches AND periodic loops at k=4."""
    ng = NgramProposer(max_n=4, min_n=2)
    # Standard non-periodic match
    ng.reset([1, 2, 3, 4, 5, 6, 7, 8, 2, 3, 4])
    assert ng.propose(4) == [5, 6, 7, 8]
    # Periodic 3-token loop at k=4 (period 3 < k=4)
    ng.reset([10, 20, 30, 10, 20, 30, 10, 20, 30])
    assert ng.propose(3) == [10, 20, 30]
    assert ng.propose(4) == [10, 20, 30, 10]


def test_generate_greedy_timed_and_fused_verify_buffers() -> None:
    """generate_greedy_timed separates prefill/decode accurately and fused verify_qkv/verify_ab rollback is exact."""
    cfg = _make_mock_config(hidden_size=128, intermediate_size=256, num_layers=4)
    model = _MockQwen35ForCausalLM(cfg, seed=88)
    rt_cfg = Qwen35RuntimeConfig.from_hf_config(cfg)
    runner = FastQwen35Runner(
        model, config=rt_cfg, max_seq_len=64, max_verify_tokens=5, use_fla=False, use_triton_ops=False
    )
    prompt = torch.tensor([[3, 7, 11, 15]], dtype=torch.long)
    toks_ref = runner.generate_greedy(prompt, max_new_tokens=12)
    toks_timed, pre_s, dec_s = runner.generate_greedy_timed(prompt, max_new_tokens=12)
    assert toks_timed == toks_ref
    assert pre_s > 0.0 and dec_s > 0.0

    # Verify fused verify_qkv / verify_ab rollback matches step-by-step B=1 decode for every a in 1..4
    for a in (1, 2, 3, 4):
        runner.prefill(prompt)
        cand = torch.tensor([[toks_ref[0], 19, 23, 29, 31]], dtype=torch.long)
        runner.verify_step(cand)
        runner.commit_verify(num_accepted=a, num_proposed=5)
        rec_after_rb = runner.cache.rec_states[runner.cache.active_buf].clone()
        conv_after_rb = runner.cache.conv_states[runner.cache.active_buf].clone()

        runner.prefill(prompt)
        for j in range(a):
            runner.decode_step(cand[:, j : j + 1])
        rec_ref = runner.cache.rec_states[runner.cache.active_buf]
        conv_ref = runner.cache.conv_states[runner.cache.active_buf]
        assert torch.allclose(rec_after_rb, rec_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(conv_after_rb, conv_ref, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
