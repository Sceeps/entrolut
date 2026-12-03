"""CPU unit and integration tests for in-format distillation and PV-tuning."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from entrolut.distill import (
    DistillConfig,
    FWHT256Function,
    TokenizedDistillSplit,
    TrainableEntroLUTLinear,
    UVQuantConfig,
    apply_uv_qat,
    assert_no_question_overlap,
    assert_train_split_only,
    build_gsm8k_train_split_from_rows,
    cache_teacher_topk_logits,
    chunked_lm_head_distill_loss,
    clean_gsm8k_answer,
    compute_distill_loss_from_logits,
    cosine_lr_factor,
    export_quantized_uv,
    extract_clean_teacher_solution,
    forward_student_and_loss,
    load_teacher_shard,
    pack_ternary_2bit,
    run_distillation,
    save_distilled_elut_checkpoint,
    save_teacher_shard,
    swap_trainable_elut_modules,
    unpack_ternary_2bit,
)
from entrolut.kernels.linear import EntroLUTLinear
from entrolut.quant import (
    EntroLUTLayer,
    block_hadamard_transform,
    decode_trits_from_elut,
    entrolut_matvec_ref,
    load_elut_checkpoint,
    quantize_weight,
    save_elut_checkpoint,
)
from modal_infra.eval_harness import extract_gsm8k_number


# Helpers: Mock Tokenizer & 2-Layer Mock CausalLM (valid .elut shapes)


class _MockTokenizer:
    """Deterministic word/char hash tokenizer supporting Qwen chat template signature."""

    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.eos_token = "<eos>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages]
        if add_generation_prompt:
            parts.append(f"<assistant think={int(enable_thinking)}>")
        return "\n".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        toks = text.split()
        ids = []
        for t in toks:
            if t == self.eos_token:
                ids.append(self.eos_token_id)
            else:
                # Map into [2, vocab_size - 1]
                h = sum((i + 1) * ord(ch) for i, ch in enumerate(t))
                ids.append(2 + (h % (self.vocab_size - 2)))
        return {"input_ids": ids}


class _MockBlock(nn.Module):
    """Single mock transformer block with valid `.elut` dimensions (`M % 32 == 0, K % 512 == 0`)."""

    def __init__(self, hidden: int = 512, inter: int = 512) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden)
        self.mlp_up = nn.Linear(hidden, inter, bias=False)
        self.mlp_down = nn.Linear(inter, hidden, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Simple causal local mixing + residual MLP (fully differentiable, fast on CPU)
        h_n = self.norm1(h)
        h_shift = torch.roll(h_n, shifts=1, dims=1)
        h_shift[:, 0, :] = 0.0
        h = h + 0.5 * self.attn_proj(0.7 * h_n + 0.3 * h_shift)
        h = h + 0.5 * self.mlp_down(F.silu(self.mlp_up(self.norm2(h))))
        return h


class _MockBaseModel(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden: int = 512, inter: int = 512, num_layers: int = 2) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList([_MockBlock(hidden, inter) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        h = self.embed_tokens(input_ids)
        if attention_mask is not None:
            h = h * attention_mask.unsqueeze(-1).to(h.dtype)
        for layer in self.layers:
            h = layer(h)
        h = self.norm(h)
        return SimpleNamespace(last_hidden_state=h)


class _MockCausalLM(nn.Module):
    """2-layer mock CausalLM mirroring `Qwen3_5ForCausalLM` (`.model` + `.lm_head`)."""

    def __init__(self, vocab_size: int = 64, hidden: int = 512, inter: int = 512, num_layers: int = 2) -> None:
        super().__init__()
        self.model = _MockBaseModel(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=num_layers)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        logits = self.lm_head(out.last_hidden_state)
        return SimpleNamespace(logits=logits)


def _quantize_mock_model_to_elut(
    teacher: _MockCausalLM,
    out_dir: Path,
    *,
    target_p0: float = 0.78,
    rank: int = 16,
) -> dict:
    """Quantize all 2 layers of `_MockCausalLM` into real `.elut` files + `manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    module_to_file: dict[str, str] = {}
    total_bytes = 0
    total_weights = 0

    for l_idx, block in enumerate(teacher.model.layers):
        layer_dict: dict[str, EntroLUTLayer] = {}
        fname = f"layer_{l_idx:02d}.elut"
        for sub_name in ("attn_proj", "mlp_up", "mlp_down"):
            lin: nn.Linear = getattr(block, sub_name)
            mod_name = f"model.language_model.layers.{l_idx}.{sub_name}"
            elut_layer, _ = quantize_weight(
                lin.weight.detach().float(),
                target_p0=target_p0,
                group_k=512,
                rank=rank,
                n_iters=1,
                inner_iters=2,
            )
            layer_dict[mod_name] = elut_layer
            module_to_file[mod_name] = fname
            bpw = elut_layer.audit_bpw()
            total_bytes += bpw.total_bytes
            total_weights += bpw.num_weights
        save_elut_checkpoint(layer_dict, out_dir / fname)

    manifest = {
        "format_version": "elut_v1",
        "output_dir": str(out_dir),
        "num_transformer_layers": len(teacher.model.layers),
        "num_elut_modules": len(module_to_file),
        "bpw_audit": {
            "num_weights": total_weights,
            "total_bytes": total_bytes,
            "effective_bpw": round((total_bytes * 8.0) / float(total_weights), 5),
        },
        "module_to_file": module_to_file,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _clone_mock_model(src: _MockCausalLM) -> _MockCausalLM:
    vocab_size, hidden = src.model.embed_tokens.weight.shape
    num_layers = len(src.model.layers)
    inter = src.model.layers[0].mlp_up.weight.shape[0]
    dst = _MockCausalLM(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=num_layers)
    dst.load_state_dict(src.state_dict())
    return dst


# 1. Compact 2-bit Ternary Packing Tests


def test_pack_unpack_ternary_2bit_exact():
    torch.manual_seed(0)
    T = torch.randint(-1, 2, (64, 512), dtype=torch.int8)
    packed = pack_ternary_2bit(T, validate=True)

    assert packed.dtype == torch.uint8
    assert packed.shape == (64, 128)
    assert packed.numel() * packed.element_size() == T.numel() // 4

    for dt in (torch.float32, torch.bfloat16, torch.float64):
        unpacked = unpack_ternary_2bit(packed, dtype=dt)
        assert unpacked.dtype == dt
        assert unpacked.shape == T.shape
        assert torch.equal(unpacked, T.to(dt))

    bad = T.clone()
    bad[0, 0] = 2
    with pytest.raises(ValueError, match="outside"):
        pack_ternary_2bit(bad, validate=True)


# 2. Forward Equivalence vs Golden Reference Oracle


@pytest.mark.parametrize("shape", [(64, 512, 512, 16), (64, 1024, 512, 8)])
def test_trainable_elut_forward_matches_reference_oracle(shape):
    M, K, group_k, rank = shape
    torch.manual_seed(123)
    W = torch.randn((M, K), dtype=torch.float32) * 0.05
    elut_layer, _ = quantize_weight(W, target_p0=0.76, group_k=group_k, rank=rank, n_iters=1)

    trainable = TrainableEntroLUTLinear.from_elut_layer(
        elut_layer,
        device="cpu",
        backend="packed_2bit",
        master_dtype=torch.float32,
        compute_dtype=torch.float32,
        uv_quant_cfg=UVQuantConfig(mode="fp16_ste", scales_fp16_ste=True),
    )

    x = torch.randn((2, 3, K), dtype=torch.float32)
    y_train = trainable(x)
    y_ref = entrolut_matvec_ref(elut_layer, x)

    assert y_train.shape == (2, 3, M)
    max_err = (y_train - y_ref).abs().max().item()
    assert max_err < 1e-4, f"TrainableEntroLUTLinear forward mismatch vs oracle: {max_err}"


# 3. Exact Analytical Backward (`torch.autograd.gradcheck` in FP64)


def test_custom_autograd_gradcheck_exact_fp64():
    torch.manual_seed(7)
    # 3a. FWHT256Function gradcheck
    x_fwht = torch.randn((2, 256), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: FWHT256Function.apply(t, 256), (x_fwht,), eps=1e-6, atol=1e-5)

    # 3b. Full TrainableEntroLUTLinear gradcheck across (x, scales, U, V) + dense oracle comparison
    M, K, group_k, rank = 32, 512, 512, 4
    W = torch.randn((M, K), dtype=torch.float32) * 0.1
    elut_layer, _ = quantize_weight(W, target_p0=0.75, group_k=group_k, rank=rank, n_iters=1)
    T_dense = decode_trits_from_elut(elut_layer).to(torch.float64)

    mod = TrainableEntroLUTLinear.from_elut_layer(
        elut_layer,
        device="cpu",
        backend="packed_2bit",
        master_dtype=torch.float64,
        compute_dtype=torch.float64,
        uv_quant_cfg=UVQuantConfig(mode="none", scales_fp16_ste=False),
    )

    # Compare exact analytical gradients against naive dense autograd on [3, K]
    x = torch.randn((3, K), dtype=torch.float64, requires_grad=True)
    y = mod(x)
    grad_out = torch.randn_like(y)
    y.backward(grad_out)

    # Naive dense reference
    x_ref = x.detach().clone().requires_grad_(True)
    s_ref = mod.scales.detach().clone().requires_grad_(True)
    u_ref = mod.U.detach().clone().requires_grad_(True)
    v_ref = mod.V.detach().clone().requires_grad_(True)
    x_rot_ref = block_hadamard_transform(x_ref, block_size=256)
    W_rot_ref = s_ref.repeat_interleave(group_k, dim=1) * T_dense + u_ref @ v_ref
    y_ref = x_rot_ref @ W_rot_ref.t()
    y_ref.backward(grad_out)

    assert (y.detach() - y_ref.detach()).abs().max().item() < 1e-10
    assert (x.grad - x_ref.grad).abs().max().item() < 1e-10
    assert (mod.scales.grad - s_ref.grad).abs().max().item() < 1e-10
    assert (mod.U.grad - u_ref.grad).abs().max().item() < 1e-10
    assert (mod.V.grad - v_ref.grad).abs().max().item() < 1e-10

    # Also test multi-group (K=1024, group_k=512 -> 2 scale groups)
    W2 = torch.randn((32, 1024), dtype=torch.float32) * 0.1
    layer2, _ = quantize_weight(W2, target_p0=0.75, group_k=512, rank=4, n_iters=1)
    T2 = decode_trits_from_elut(layer2).to(torch.float64)
    mod2 = TrainableEntroLUTLinear.from_elut_layer(
        layer2,
        device="cpu",
        backend="packed_2bit",
        master_dtype=torch.float64,
        compute_dtype=torch.float64,
        uv_quant_cfg=UVQuantConfig(mode="none", scales_fp16_ste=False),
    )
    x2 = torch.randn((2, 1024), dtype=torch.float64, requires_grad=True)
    y2 = mod2(x2)
    g2 = torch.randn_like(y2)
    y2.backward(g2)

    x2_r = x2.detach().clone().requires_grad_(True)
    s2_r = mod2.scales.detach().clone().requires_grad_(True)
    W2_rot = s2_r.repeat_interleave(512, dim=1) * T2 + mod2.U.detach() @ mod2.V.detach()
    y2_r = block_hadamard_transform(x2_r, block_size=256) @ W2_rot.t()
    y2_r.backward(g2)
    assert (mod2.scales.grad - s2_r.grad).abs().max().item() < 1e-10
    assert (x2.grad - x2_r.grad).abs().max().item() < 1e-10

    # Frozen scales mode: grad_x still exact, scales.grad is None
    mod_frozen_s = TrainableEntroLUTLinear.from_elut_layer(
        elut_layer,
        device="cpu",
        backend="packed_2bit",
        train_scales=False,
        train_uv=True,
        master_dtype=torch.float64,
        compute_dtype=torch.float64,
        uv_quant_cfg=UVQuantConfig(mode="none", scales_fp16_ste=False),
    )
    x3 = x.detach().clone().requires_grad_(True)
    mod_frozen_s(x3).backward(grad_out)
    assert mod_frozen_s.scales.grad is None
    assert (x3.grad - x_ref.grad).abs().max().item() < 1e-10
    assert (mod_frozen_s.U.grad - u_ref.grad).abs().max().item() < 1e-10


# 4. QAT STE Modes & Export Consistency (FP16 & INT8 / FP8)


@pytest.mark.parametrize(
    "mode",
    [
        "none",
        "fp16_ste",
        "int8_per_rank_ste",
        "int8_per_row_ste",
        "fp8_e4m3_per_rank_ste",
        "fp8_e4m3_per_row_ste",
    ],
)
def test_uv_qat_ste_modes_and_export(mode):
    torch.manual_seed(99)
    cfg = UVQuantConfig(mode=mode, scales_fp16_ste=True)
    U = (torch.randn((64, 16), dtype=torch.float32) * 0.2).requires_grad_(True)
    V = (torch.randn((16, 512), dtype=torch.float32) * 0.2).requires_grad_(True)

    U_q = apply_uv_qat(U, cfg, is_u=True)
    V_q = apply_uv_qat(V, cfg, is_u=False)
    assert torch.isfinite(U_q).all() and torch.isfinite(V_q).all()

    loss = (U_q @ V_q).pow(2).mean()
    loss.backward()
    assert U.grad is not None and torch.isfinite(U.grad).all() and U.grad.abs().sum().item() > 0
    assert V.grad is not None and torch.isfinite(V.grad).all() and V.grad.abs().sum().item() > 0

    exported = export_quantized_uv(U, V, cfg)
    assert exported["U_fp16"].dtype == torch.float16
    assert exported["V_fp16"].dtype == torch.float16
    if "int8" in mode:
        assert exported["U_q"].dtype == torch.int8
        assert exported["V_q"].dtype == torch.int8
        assert (exported["U_fp16"].float() - U_q.detach()).abs().max().item() < 1e-3
    elif "fp8" in mode:
        assert "U_q" in exported and "U_scale" in exported
        assert (exported["U_fp16"].float() - U_q.detach()).abs().max().item() < 1e-3


# 5. Train-only split Guards & GSM8K Cleaning Tests


def test_strict_zero_leakage_guards_and_gsm8k_cleaning():
    assert_train_split_only("train", "openai/gsm8k")
    assert_train_split_only("train[:500]", "Salesforce/wikitext")

    for forbidden in ("test", "test[:20]", "validation", "train+test", "val"):
        with pytest.raises(ValueError, match="ZERO-LEAKAGE"):
            assert_train_split_only(forbidden, "openai/gsm8k")

    assert_no_question_overlap(["What is 2+2?"], ["What is 3+3?"])
    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        assert_no_question_overlap(["  What is   2+2? "], ["what is 2+2?"])

    raw = (
        "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n"
        "Natalia sold 48+24 = <<48+24=72>>72 clips altogether.\n"
        "#### 72"
    )
    cleaned, gold = clean_gsm8k_answer(raw)
    assert "<<" not in cleaned and ">>" not in cleaned
    assert gold == "72"
    assert cleaned.endswith("\n#### 72")
    assert extract_gsm8k_number(cleaned) == "72"

    # Teacher verified rationale extraction
    good_gen = "<think>\nLet's compute 48/2 = 24, 48+24 = 72.\n</think>\nStep 1: 48/2 = 24.\nStep 2: 48+24 = 72.\n#### 72"
    bad_gen = "<think>\nMaybe 70?\n</think>\n#### 70"
    sol = extract_clean_teacher_solution(good_gen, "72")
    assert sol is not None and "<think>" not in sol and sol.endswith("#### 72")
    assert extract_clean_teacher_solution(bad_gen, "72") is None


# 6. Sparse Top-K KL Properties & Chunked LM-Head Exact Match


def test_sparse_topk_kl_and_chunked_lm_head_exact_match():
    torch.manual_seed(2026)
    B, T, H, V, K = 2, 11, 32, 50, 12
    lm_head = nn.Linear(H, V, bias=True).double()
    lm_head.weight.requires_grad_(False)
    lm_head.bias.requires_grad_(False)

    h_teacher = torch.randn((B, T, H), dtype=torch.float64)
    z_teacher = lm_head(h_teacher)
    lp_teacher = F.log_softmax(z_teacher, dim=-1)
    topk_lp, topk_ids = torch.topk(lp_teacher, k=K, dim=-1)

    targets = torch.randint(0, V, (B, T))
    kl_mask = torch.ones((B, T), dtype=torch.uint8)
    kl_mask[1, 7:] = 0  # simulate right-padded sequence
    ce_mask = torch.zeros((B, T), dtype=torch.uint8)
    ce_mask[:, 4:7] = 1

    # 6a. Exact match: when student == teacher, tail-augmented KL == 0 and grad == 0
    z_match = z_teacher.detach().clone().requires_grad_(True)
    kl_zero, m_zero = compute_distill_loss_from_logits(
        z_match, targets, topk_ids, topk_lp, kl_mask, ce_mask, alpha_kl=1.0, beta_ce=0.0, temperature=1.0
    )
    assert abs(kl_zero.item()) < 1e-10
    kl_zero.backward()
    assert z_match.grad.abs().max().item() < 1e-10

    # 6b. Off-match: chunked LM-head loss matches dense autograd on values AND gradients
    for temp in (1.0, 2.0):
        h_dense = torch.randn((B, T, H), dtype=torch.float64, requires_grad=True)
        z_dense = lm_head(h_dense)
        loss_dense, m_dense = compute_distill_loss_from_logits(
            z_dense, targets, topk_ids, topk_lp, kl_mask, ce_mask,
            alpha_kl=0.8, beta_ce=0.5, temperature=temp,
        )
        loss_dense.backward()

        h_chunk = h_dense.detach().clone().requires_grad_(True)
        loss_chunk, m_chunk = chunked_lm_head_distill_loss(
            h_chunk,
            lm_head.weight,
            lm_head.bias,
            targets,
            topk_ids,
            topk_lp,
            kl_mask,
            ce_mask,
            alpha_kl=0.8,
            beta_ce=0.5,
            temperature=temp,
            chunk_tokens=5,  # uneven chunk size (22 tokens -> 5+5+5+5+2) + padded tail
        )
        loss_chunk.backward()

        assert loss_dense.item() > 0.0
        assert abs(loss_dense.item() - loss_chunk.item()) < 1e-10
        assert abs(m_dense["kl"] - m_chunk["kl"]) < 1e-10
        assert abs(m_dense["ce"] - m_chunk["ce"]) < 1e-10
        assert (h_dense.grad - h_chunk.grad).abs().max().item() < 1e-10


def test_cosine_lr_schedule_bounds():
    assert math.isclose(cosine_lr_factor(0, warmup_steps=4, total_steps=20, min_lr_ratio=0.1), 0.25)
    assert math.isclose(cosine_lr_factor(3, warmup_steps=4, total_steps=20, min_lr_ratio=0.1), 1.0)
    assert math.isclose(cosine_lr_factor(20, warmup_steps=4, total_steps=20, min_lr_ratio=0.1), 0.1)


# 7. Full 2-Layer Mock `.elut` E2E Distillation & In-format Save-Back Test


def test_end_to_end_mock_2layer_elut_distillation_cpu(tmp_path: Path):
    torch.manual_seed(42)
    vocab_size = 64
    hidden = 512
    inter = 512

    # 1. Build 2-layer unquantized teacher & quantize into real `.elut` files
    teacher = _MockCausalLM(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=2)
    teacher.eval()

    src_elut_dir = tmp_path / "src_elut"
    dst_elut_dir = tmp_path / "dst_elut"
    cache_dir = tmp_path / "teacher_cache"

    manifest = _quantize_mock_model_to_elut(teacher, src_elut_dir, target_p0=0.80, rank=16)
    assert manifest["num_elut_modules"] == 6

    # 2. Build mock WT2 train + GSM8K train splits & cache sparse top-K teacher logits
    tok = _MockTokenizer(vocab_size=vocab_size)
    wt2_ids = torch.randint(2, vocab_size, (8, 16), dtype=torch.int32)
    wt2_split = TokenizedDistillSplit(
        name="wt2_train",
        input_ids=wt2_ids,
        attention_mask=torch.ones((8, 16), dtype=torch.uint8),
        kl_mask=torch.ones((8, 15), dtype=torch.uint8),
        ce_mask=torch.zeros((8, 15), dtype=torch.uint8),
        meta={"split": "train"},
    )
    gsm_rows = [
        {
            "question": f"Alice has {i + 3} apples and buys {i + 2} more. How many total?",
            "answer": f"She starts with {i + 3} and adds {i + 2} = <<{i+3}+{i+2}={2*i+5}>>{2*i+5}.\n#### {2*i+5}",
        }
        for i in range(8)
    ]
    gsm_split = build_gsm8k_train_split_from_rows(
        tok, gsm_rows, num_examples=8, seq_len=80, kl_on_prompt=True, source_split="train"
    )
    assert gsm_split.input_ids.shape == (8, 80)
    assert gsm_split.attention_mask[:, -1].sum().item() == 0  # confirms right-padding active
    assert gsm_split.ce_mask.sum().item() > 0
    assert gsm_split.kl_mask.sum().item() >= gsm_split.ce_mask.sum().item()

    wt2_tensors, wt2_stats = cache_teacher_topk_logits(
        teacher, wt2_split, topk=16, batch_size=4, logit_chunk_tokens=8, device="cpu", log_every=10
    )
    gsm_tensors, gsm_stats = cache_teacher_topk_logits(
        teacher, gsm_split, topk=16, batch_size=4, logit_chunk_tokens=8, device="cpu", log_every=10
    )
    assert wt2_stats["topk"] == 16 and 0.0 < wt2_stats["mean_topk_prob_mass"] <= 1.01
    assert gsm_stats["topk"] == 16 and gsm_stats["active_ce_tokens"] > 0

    save_teacher_shard(wt2_tensors, cache_dir / "wt2_train.safetensors")
    save_teacher_shard(gsm_tensors, cache_dir / "gsm8k_train.safetensors")
    wt2_shard = load_teacher_shard(cache_dir / "wt2_train.safetensors")
    gsm_shard = load_teacher_shard(cache_dir / "gsm8k_train.safetensors")

    # 3. Helper to evaluate an `.elut` directory using pure inference `EntroLUTLinear`
    def _eval_inference_elut(elut_path: Path) -> tuple[float, float]:
        m_inf = _clone_mock_model(teacher)
        man = json.loads((elut_path / "manifest.json").read_text(encoding="utf-8"))
        for l_idx in range(2):
            layers_map = load_elut_checkpoint(elut_path / f"layer_{l_idx:02d}.elut", device="cpu")
            for sub_name in ("attn_proj", "mlp_up", "mlp_down"):
                mod_key = f"model.language_model.layers.{l_idx}.{sub_name}"
                setattr(m_inf.model.layers[l_idx], sub_name, EntroLUTLinear.from_elut_layer(layers_map[mod_key]))
        m_inf.eval()
        with torch.inference_mode():
            _, m_wt2 = forward_student_and_loss(
                m_inf, wt2_shard, alpha_kl=1.0, beta_ce=0.0, device=torch.device("cpu")
            )
            _, m_gsm = forward_student_and_loss(
                m_inf, gsm_shard, alpha_kl=0.5, beta_ce=0.5, device=torch.device("cpu")
            )
        return m_wt2["kl"], m_gsm["total"]

    pre_wt2_kl, pre_gsm_loss = _eval_inference_elut(src_elut_dir)

    # 4. Build trainable student, snapshot frozen non-elut weights, run distillation
    student = _clone_mock_model(teacher)
    embed_before = student.model.embed_tokens.weight.detach().clone()
    lm_head_before = student.lm_head.weight.detach().clone()

    uv_cfg = UVQuantConfig(mode="fp16_ste", scales_fp16_ste=True)
    swap_meta = swap_trainable_elut_modules(
        student,
        src_elut_dir,
        manifest,
        is_causal_lm=True,
        device="cpu",
        backend="packed_2bit",
        train_scales=True,
        train_uv=True,
        master_dtype=torch.float32,
        compute_dtype=torch.float32,
        uv_quant_cfg=uv_cfg,
    )
    assert swap_meta["swapped_modules"] == 6
    assert swap_meta["trainable_uv_params"] == 6 * (512 * 16 + 16 * 512)
    assert swap_meta["trainable_scale_params"] == 6 * (512 * 1)
    assert not student.model.embed_tokens.weight.requires_grad
    assert not student.lm_head.weight.requires_grad

    cfg = DistillConfig(
        max_steps=18,
        warmup_steps=3,
        lr_uv=3e-3,
        lr_scales=1e-3,
        wt2_batch_size=4,
        wt2_grad_accum=1,
        gsm_batch_size=4,
        gsm_grad_accum=1,
        alpha_wt2=1.0,
        alpha_gsm=0.5,
        beta_gsm=0.5,
        chunk_tokens=16,
        uv_quant_mode="fp16_ste",
        log_every=6,
        seed=7,
    )
    train_res = run_distillation(
        student,
        wt2_shard=wt2_shard,
        gsm_shard=gsm_shard,
        cfg=cfg,
        device="cpu",
    )

    assert train_res["steps_completed"] == 18
    assert train_res["final_metrics"]["loss"] < train_res["initial_metrics"]["loss"] * 0.6
    # Verify non-`.elut` weights were NEVER modified
    assert torch.equal(student.model.embed_tokens.weight.detach(), embed_before)
    assert torch.equal(student.lm_head.weight.detach(), lm_head_before)

    # 5. Zero-bitstream-mutation save-back to `dst_elut_dir`
    save_summary = save_distilled_elut_checkpoint(
        student,
        src_elut_dir=src_elut_dir,
        dst_elut_dir=dst_elut_dir,
        manifest=manifest,
        is_causal_lm=True,
        uv_quant_cfg=uv_cfg,
        distill_meta={"test": True},
    )
    assert save_summary["updated_modules"] == 6
    assert save_summary["bpw_delta"] == 0.0
    assert save_summary["bitstream_mutation_verified_zero"] is True
    assert save_summary["mean_uv_rel_delta"] > 0.0
    assert save_summary["norms_file"] is None
    assert save_summary["mean_scale_rel_delta"] > 0.0

    # Byte-level verification of every frozen buffer on disk
    for l_idx in range(2):
        orig_map = load_elut_checkpoint(src_elut_dir / f"layer_{l_idx:02d}.elut", device="cpu")
        dist_map = load_elut_checkpoint(dst_elut_dir / f"layer_{l_idx:02d}.elut", device="cpu")
        for mod_key in orig_map:
            for buf_name in ("bitstream_data", "slab_offsets", "thread_byte_offsets", "dec_lut"):
                assert torch.equal(getattr(orig_map[mod_key], buf_name), getattr(dist_map[mod_key], buf_name))
            assert orig_map[mod_key].audit_bpw().total_bytes == dist_map[mod_key].audit_bpw().total_bytes

    # 6. Reload into clean inference `EntroLUTLinear` and verify exact match & strong loss drop
    post_wt2_kl, post_gsm_loss = _eval_inference_elut(dst_elut_dir)
    assert post_gsm_loss < pre_gsm_loss * 0.6, f"Expected GSM8K loss drop: {pre_gsm_loss:.4f} -> {post_gsm_loss:.4f}"
    # Combined dual objective strictly improved on reloaded inference EntroLUTLinear
    pre_joint = 1.0 * pre_wt2_kl + pre_gsm_loss
    post_joint = 1.0 * post_wt2_kl + post_gsm_loss
    assert post_joint < pre_joint * 0.6, f"Expected joint dual loss drop: {pre_joint:.4f} -> {post_joint:.4f}"


def test_pure_kl_recovery_and_fp8_qat_e2e_cpu(tmp_path: Path):
    """Verify pure teacher KL recovery (with FP8 E4M3 STE) drives WT2 KL down > 70%."""
    torch.manual_seed(1337)
    vocab_size, hidden, inter = 64, 512, 512

    teacher = _MockCausalLM(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=2)
    # Increase weight scale slightly so quantization error produces substantial initial KL
    with torch.no_grad():
        for block in teacher.model.layers:
            block.attn_proj.weight.mul_(2.5)
            block.mlp_up.weight.mul_(2.5)
            block.mlp_down.weight.mul_(2.5)
        teacher.lm_head.weight.mul_(3.0)
    teacher.eval()

    src_elut_dir = tmp_path / "src_elut_kl"
    dst_elut_dir = tmp_path / "dst_elut_kl"
    manifest = _quantize_mock_model_to_elut(teacher, src_elut_dir, target_p0=0.86, rank=16)

    wt2_split = TokenizedDistillSplit(
        name="wt2_train",
        input_ids=torch.randint(2, vocab_size, (6, 16), dtype=torch.int32),
        attention_mask=torch.ones((6, 16), dtype=torch.uint8),
        kl_mask=torch.ones((6, 15), dtype=torch.uint8),
        ce_mask=torch.zeros((6, 15), dtype=torch.uint8),
        meta={"split": "train"},
    )
    wt2_shard, _ = cache_teacher_topk_logits(
        teacher, wt2_split, topk=16, batch_size=6, logit_chunk_tokens=16, device="cpu", log_every=10
    )

    student = _clone_mock_model(teacher)
    uv_cfg = UVQuantConfig(mode="fp8_e4m3_per_rank_ste", scales_fp16_ste=True)
    swap_trainable_elut_modules(
        student,
        src_elut_dir,
        manifest,
        is_causal_lm=True,
        device="cpu",
        backend="packed_2bit",
        master_dtype=torch.float32,
        compute_dtype=torch.float32,
        uv_quant_cfg=uv_cfg,
    )

    with torch.inference_mode():
        _, pre_m = forward_student_and_loss(
            student, wt2_shard, alpha_kl=1.0, beta_ce=0.0, device=torch.device("cpu")
        )

    cfg = DistillConfig(
        max_steps=20,
        warmup_steps=2,
        lr_uv=4e-3,
        lr_scales=1.5e-3,
        wt2_batch_size=6,
        wt2_grad_accum=1,
        gsm_grad_accum=0,
        alpha_wt2=1.0,
        beta_wt2=0.0,
        chunk_tokens=16,
        uv_quant_mode="fp8_e4m3_per_rank_ste",
        log_every=10,
        seed=11,
    )
    res = run_distillation(student, wt2_shard=wt2_shard, gsm_shard=None, cfg=cfg, device="cpu")
    assert res["final_metrics"]["wt2_kl"] < pre_m["kl"] * 0.3, (
        f"Expected >70% WT2 KL reduction under FP8 STE QAT: {pre_m['kl']:.4f} -> {res['final_metrics']['wt2_kl']:.4f}"
    )

    save_summary = save_distilled_elut_checkpoint(
        student,
        src_elut_dir=src_elut_dir,
        dst_elut_dir=dst_elut_dir,
        manifest=manifest,
        is_causal_lm=True,
        uv_quant_cfg=uv_cfg,
    )
    assert save_summary["bpw_delta"] == 0.0
    assert save_summary["bitstream_mutation_verified_zero"] is True

    # Reload into inference EntroLUTLinear and confirm recovered KL holds after FP8/FP16 export
    m_inf = _clone_mock_model(teacher)
    for l_idx in range(2):
        layers_map = load_elut_checkpoint(dst_elut_dir / f"layer_{l_idx:02d}.elut", device="cpu")
        for sub_name in ("attn_proj", "mlp_up", "mlp_down"):
            mod_key = f"model.language_model.layers.{l_idx}.{sub_name}"
            setattr(m_inf.model.layers[l_idx], sub_name, EntroLUTLinear.from_elut_layer(layers_map[mod_key]))
    m_inf.eval()
    with torch.inference_mode():
        _, post_m = forward_student_and_loss(
            m_inf, wt2_shard, alpha_kl=1.0, beta_ce=0.0, device=torch.device("cpu")
        )
    assert post_m["kl"] < pre_m["kl"] * 0.35, f"Reloaded KL {post_m['kl']:.4f} vs pre {pre_m['kl']:.4f}"


def test_elut_v2_int8_ctz_sub085_e2e_distillation_cpu(tmp_path: Path):
    """End-to-end CPU test on REAL `.elut` (`SLAB_K=1024, group_k=1024, rle_mode='ctz', uv_dtype='int8'`).

    Verifies:
    - `UVQuantConfig(mode='auto')` auto-selects `quant_v2_int8_ste` (matching `entrolut.quant.fake_quantize_uv_ste`).
    - Forward matches `entrolut_matvec_ref(v2_layer, x)` to `< 1e-4`.
    - Distillation cuts KL by >75% under INT8 STE QAT.
    - Save-back writes real `elut_v2` checkpoints (`U: int8, V: int8, u_scale: fp16[M], v_scale: fp16[R]`),
    with `0.000000` BPW delta, byte-identical frozen bitstreams, and recovered ref-oracle KL
    """
    torch.manual_seed(2027)
    vocab_size, hidden, inter = 64, 1024, 1024  # valid SLAB_K=1024 v2 dims

    teacher = _MockCausalLM(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=1)
    with torch.no_grad():
        for block in teacher.model.layers:
            block.attn_proj.weight.mul_(2.5)
            block.mlp_up.weight.mul_(2.5)
            block.mlp_down.weight.mul_(2.5)
        teacher.lm_head.weight.mul_(3.0)
    teacher.eval()

    src_dir = tmp_path / "src_elut_v2"
    dst_dir = tmp_path / "dst_elut_v2"
    src_dir.mkdir(parents=True, exist_ok=True)

    v2_layers: dict[str, EntroLUTLayer] = {}
    module_to_file: dict[str, str] = {}
    for sub_name in ("attn_proj", "mlp_up", "mlp_down"):
        lin: nn.Linear = getattr(teacher.model.layers[0], sub_name)
        mod_name = f"model.language_model.layers.0.{sub_name}"
        layer_v2, _ = quantize_weight(
            lin.weight.detach().float(),
            target_p0=0.87,
            group_k=1024,
            slab_k=1024,
            rank=16,
            uv_dtype="int8",
            rle_mode="ctz",
            n_iters=1,
            inner_iters=2,
        )
        assert layer_v2.format_version == "elut_v2"
        assert layer_v2.U.dtype == torch.int8 and layer_v2.V.dtype == torch.int8
        assert layer_v2.u_scale is not None and layer_v2.v_scale is not None
        assert layer_v2.audit_bpw().effective_bpw < 1.05
        v2_layers[mod_name] = layer_v2
        module_to_file[mod_name] = "layer_00.elut"

    save_elut_checkpoint(v2_layers, src_dir / "layer_00.elut")
    manifest = {
        "format_version": "elut_v2",
        "output_dir": str(src_dir),
        "num_transformer_layers": 1,
        "num_elut_modules": len(module_to_file),
        "module_to_file": module_to_file,
    }
    (src_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify single-layer forward match vs golden reference oracle
    sample_v2 = v2_layers["model.language_model.layers.0.attn_proj"]
    tmod_check = TrainableEntroLUTLinear.from_elut_layer(
        sample_v2,
        device="cpu",
        backend="packed_2bit",
        compute_dtype=torch.float32,
        uv_quant_cfg=UVQuantConfig(mode="auto", scales_fp16_ste=True),
    )
    assert tmod_check.uv_quant_cfg.mode == "quant_v2_int8_ste"
    x_probe = torch.randn((2, 1024), dtype=torch.float32)
    err_v2 = (tmod_check(x_probe) - entrolut_matvec_ref(sample_v2, x_probe)).abs().max().item()
    assert err_v2 < 1e-4, f"v2 forward mismatch vs oracle: {err_v2}"

    # Cache teacher top-K logits
    wt2_split = TokenizedDistillSplit(
        name="wt2_train",
        input_ids=torch.randint(2, vocab_size, (4, 12), dtype=torch.int32),
        attention_mask=torch.ones((4, 12), dtype=torch.uint8),
        kl_mask=torch.ones((4, 11), dtype=torch.uint8),
        ce_mask=torch.zeros((4, 11), dtype=torch.uint8),
        meta={"split": "train"},
    )
    wt2_shard, _ = cache_teacher_topk_logits(
        teacher, wt2_split, topk=16, batch_size=4, logit_chunk_tokens=16, device="cpu", log_every=10
    )

    # Swap into trainable student with mode="auto" -> auto INT8 QAT + 1D norm co-adaptation
    student = _clone_mock_model(teacher)
    uv_cfg = UVQuantConfig(mode="auto", scales_fp16_ste=True)
    swap_meta = swap_trainable_elut_modules(
        student,
        src_dir,
        manifest,
        is_causal_lm=True,
        device="cpu",
        backend="packed_2bit",
        train_norms=True,
        master_dtype=torch.float32,
        compute_dtype=torch.float32,
        uv_quant_cfg=uv_cfg,
    )
    assert swap_meta["uv_qat_counts"] == {"quant_v2_int8_ste": 3}
    assert swap_meta["trainable_norm_tensors"] > 0

    with torch.inference_mode():
        _, pre_m = forward_student_and_loss(
            student, wt2_shard, alpha_kl=1.0, beta_ce=0.0, device=torch.device("cpu")
        )

    cfg = DistillConfig(
        max_steps=16,
        warmup_steps=2,
        lr_uv=4e-3,
        lr_scales=1.5e-3,
        wt2_batch_size=4,
        wt2_grad_accum=1,
        gsm_grad_accum=0,
        alpha_wt2=1.0,
        beta_wt2=0.0,
        chunk_tokens=16,
        uv_quant_mode="auto",
        log_every=8,
        seed=9,
    )
    res = run_distillation(student, wt2_shard=wt2_shard, gsm_shard=None, cfg=cfg, device="cpu")
    assert res["final_metrics"]["wt2_kl"] < pre_m["kl"] * 0.25

    # Zero-bitstream-mutation save-back
    save_summary = save_distilled_elut_checkpoint(
        student,
        src_elut_dir=src_dir,
        dst_elut_dir=dst_dir,
        manifest=manifest,
        is_causal_lm=True,
        uv_quant_cfg=uv_cfg,
    )
    assert save_summary["bpw_delta"] == 0.0
    assert save_summary["bitstream_mutation_verified_zero"] is True
    assert save_summary["mean_uv_rel_delta"] > 0.0
    assert save_summary["norms_file"] == "norms.safetensors"
    assert (dst_dir / "norms.safetensors").exists()
    assert save_summary["updated_norm_tensors"] == swap_meta["trainable_norm_tensors"]

    # Reload checkpoint from disk and verify intact INT8 format + exact recovered forward
    reloaded = load_elut_checkpoint(dst_dir / "layer_00.elut", device="cpu")
    for k, orig_l in v2_layers.items():
        new_l = reloaded[k]
        assert new_l.format_version == "elut_v2"
        assert new_l.rle_mode == "ctz" and new_l.slab_k == 1024
        assert new_l.U.dtype == torch.int8 and new_l.V.dtype == torch.int8
        assert new_l.u_scale is not None and new_l.v_scale is not None
        assert torch.equal(orig_l.bitstream_data, new_l.bitstream_data)
        assert orig_l.audit_bpw().total_bytes == new_l.audit_bpw().total_bytes

    # Verify reloaded layer matvec matches trained student module closely
    reloaded_mod = TrainableEntroLUTLinear.from_elut_layer(
        reloaded["model.language_model.layers.0.attn_proj"],
        device="cpu",
        backend="packed_2bit",
        compute_dtype=torch.float32,
        uv_quant_cfg=UVQuantConfig(mode="auto", scales_fp16_ste=True),
    )
    y_after_save = entrolut_matvec_ref(reloaded["model.language_model.layers.0.attn_proj"], x_probe)
    y_student = student.model.layers[0].attn_proj(x_probe).detach()
    assert (y_after_save - y_student).abs().max().item() < 1e-3
    assert (reloaded_mod(x_probe) - y_after_save).abs().max().item() < 1e-4


def test_teacher_cache_wt2_only_preserves_existing_gsm8k(tmp_path: Path, monkeypatch):
    """Verify `num_gsm8k_examples=0` refreshes only WT2 and preserves existing GSM8K shard & meta."""
    from entrolut.distill import teacher_cache as tc

    torch.manual_seed(77)
    vocab_size, hidden, inter = 64, 512, 512
    teacher = _MockCausalLM(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=1)
    teacher.eval()
    tok = _MockTokenizer(vocab_size=vocab_size)

    # Pre-seed an existing gsm8k_train shard + meta.json
    existing_gsm = {
        "input_ids": torch.randint(2, vocab_size, (2, 16), dtype=torch.int32),
        "attention_mask": torch.ones((2, 16), dtype=torch.uint8),
        "kl_mask": torch.ones((2, 15), dtype=torch.uint8),
        "ce_mask": torch.ones((2, 15), dtype=torch.uint8),
        "topk_ids": torch.zeros((2, 15, 8), dtype=torch.int32),
        "topk_logprobs": torch.full((2, 15, 8), -1.0, dtype=torch.float16),
    }
    tc.save_teacher_shard(existing_gsm, tmp_path / "gsm8k_train.safetensors", metadata={"split": "train"})
    (tmp_path / "meta.json").write_text(
        json.dumps(
            {
                "shards": {
                    "gsm8k_train": {
                        "file": "gsm8k_train.safetensors",
                        "num_seqs": 2,
                        "total_mib": 0.123,
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    def _fake_wt2_split(*args, **kwargs):
        return TokenizedDistillSplit(
            name="wt2_train",
            input_ids=torch.randint(2, vocab_size, (4, 12), dtype=torch.int32),
            attention_mask=torch.ones((4, 12), dtype=torch.uint8),
            kl_mask=torch.ones((4, 11), dtype=torch.uint8),
            ce_mask=torch.zeros((4, 11), dtype=torch.uint8),
            meta={"split": "train", "num_seqs": 4},
        )

    monkeypatch.setattr(tc, "build_wikitext2_train_split", _fake_wt2_split)

    summary = tc.build_and_save_teacher_cache(
        teacher,
        tok,
        output_dir=tmp_path,
        num_wt2_seqs=4,
        wt2_seq_len=12,
        num_gsm8k_examples=0,
        topk=8,
        batch_size=4,
        logit_chunk_tokens=16,
        device="cpu",
    )
    assert "wt2_train" in summary["shards"]
    assert "gsm8k_train" in summary["shards"]
    assert summary["shards"]["wt2_train"]["num_seqs"] == 4
    assert summary["shards"]["gsm8k_train"]["num_seqs"] == 2
    assert (tmp_path / "wt2_train.safetensors").exists()
    assert (tmp_path / "gsm8k_train.safetensors").exists()


def test_distillation_max_train_seconds_graceful_stop(tmp_path: Path):
    """Verify `max_train_seconds` triggers graceful early stop & invokes val_callback."""
    torch.manual_seed(99)
    vocab_size, hidden, inter = 64, 512, 512
    teacher = _MockCausalLM(vocab_size=vocab_size, hidden=hidden, inter=inter, num_layers=1)
    teacher.eval()
    src_dir = tmp_path / "src_timecap"
    manifest = _quantize_mock_model_to_elut(teacher, src_dir, target_p0=0.80, rank=8)

    wt2_split = TokenizedDistillSplit(
        name="wt2_train",
        input_ids=torch.randint(2, vocab_size, (4, 12), dtype=torch.int32),
        attention_mask=torch.ones((4, 12), dtype=torch.uint8),
        kl_mask=torch.ones((4, 11), dtype=torch.uint8),
        ce_mask=torch.zeros((4, 11), dtype=torch.uint8),
        meta={"split": "train"},
    )
    wt2_shard, _ = cache_teacher_topk_logits(
        teacher, wt2_split, topk=8, batch_size=4, logit_chunk_tokens=16, device="cpu", log_every=10
    )

    student = _clone_mock_model(teacher)
    swap_trainable_elut_modules(
        student,
        src_dir,
        manifest,
        is_causal_lm=True,
        device="cpu",
        backend="packed_2bit",
        master_dtype=torch.float32,
        compute_dtype=torch.float32,
    )

    val_steps: list[int] = []
    cfg = DistillConfig(
        max_steps=20,
        warmup_steps=2,
        wt2_batch_size=4,
        wt2_grad_accum=1,
        gsm_grad_accum=0,
        val_every=10,
        max_train_seconds=1e-6,  # Force graceful early stop right after step 1
        log_every=10,
    )
    res = run_distillation(
        student,
        wt2_shard=wt2_shard,
        gsm_shard=None,
        cfg=cfg,
        device="cpu",
        val_callback=lambda s: (val_steps.append(s) or {"step": s}),
    )
    assert res["steps_completed"] == 1
    assert val_steps == [1]


def test_pv_gptq_preserving_init_and_autograd_cpu():
    """Verify GPTQ-preserving W_shadow init reproduces T_init 100% and exact STE/scale gradients."""
    from entrolut.distill import PVEntroLUTLinear

    torch.manual_seed(2028)
    M, K = 64, 1024
    W_orig = torch.randn((M, K), dtype=torch.float32) * 0.04
    layer_v2, _ = quantize_weight(
        W_orig,
        target_p0=0.87,
        group_k=1024,
        slab_k=1024,
        rank=16,
        uv_dtype="int8",
        rle_mode="ctz",
        n_iters=1,
        inner_iters=2,
    )

    pv = PVEntroLUTLinear.from_elut_and_bf16(
        layer_v2,
        W_orig,
        device="cpu",
        compute_dtype=torch.float32,
        source_module_name="model.language_model.layers.0.attn_proj",
    )

    # 1. Step-0 bit-exact T_init reproduction (0.0% flipped) & forward oracle parity
    st0 = pv.flip_stats()
    assert st0["flip_pct"] == 0.0, f"Expected 0.0% step-0 flips, got {st0['flip_pct']}%"
    x = torch.randn((3, K), dtype=torch.float32, requires_grad=True)
    y_pv = pv(x)
    y_ref = entrolut_matvec_ref(layer_v2, x.detach())
    assert (y_pv.detach() - y_ref).abs().max().item() < 1e-4

    # 2. Midpoint quantile tau update at step 0 preserves T_init 100% (no spurious flips)
    pv.update_tau()
    assert pv.flip_stats()["flip_pct"] == 0.0, "Midpoint tau_u update caused spurious step-0 flips!"

    # 3. Exact analytical gradients for W_u (STE = s_norm * G_w) and scales (= sum_g(G_w * T))
    g_out = torch.randn_like(y_pv)
    (y_pv * g_out).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert pv.W_u.grad is not None and torch.isfinite(pv.W_u.grad).all()
    assert pv.scales.grad is not None and torch.isfinite(pv.scales.grad).all()
    assert pv.U is not None and pv.U.grad is not None and pv.U.grad.abs().max().item() > 0
    assert pv.V is not None and pv.V.grad is not None and pv.V.grad.abs().max().item() > 0

    x_rot = block_hadamard_transform(x.detach(), block_size=256)
    G_w_ref = g_out.t() @ x_rot
    T_cur = pv.current_ternary_int8().float()
    gs_ref = (G_w_ref * T_cur).view(M, K // 1024, 1024).sum(dim=-1)
    gwu_ref = G_w_ref * pv.s_norm
    assert (pv.scales.grad - gs_ref).abs().max().item() < 1e-4
    assert (pv.W_u.grad - gwu_ref).abs().max().item() < 1e-4


def test_pv_block_tuning_2layer_e2e_cpu(tmp_path: Path):
    """End-to-end CPU test of 2-layer Block PV-Tuning (grad_ckpt=True, held-out val SQNR, repack)."""
    from entrolut.distill import (
        PVBlockConfig,
        PVEntroLUTLinear,
        evaluate_block_sqnr,
        pack_pv_layer_to_elut_file,
        train_pv_block,
    )

    torch.manual_seed(2029)
    hidden, inter = 1024, 1024  # valid SLAB_K=1024 v2 dims
    tea_layers = [_MockBlock(hidden=hidden, inter=inter) for _ in range(2)]
    with torch.no_grad():
        for blk in tea_layers:
            blk.attn_proj.weight.mul_(2.0)
            blk.mlp_up.weight.mul_(2.0)
            blk.mlp_down.weight.mul_(2.0)
            blk.eval()

    # Structured activation manifold (like real Transformer hidden states: shared 32-dim semantic basis + noise)
    basis = torch.randn((32, hidden), dtype=torch.float32) / (32.0**0.5)
    H_in_train = torch.randn((8, 6, 32), dtype=torch.float32) @ basis + 0.05 * torch.randn((8, 6, hidden))
    H_in_val = torch.randn((4, 6, 32), dtype=torch.float32) @ basis + 0.05 * torch.randn((4, 6, hidden))

    def _fwd(lyr: nn.Module, h: torch.Tensor) -> torch.Tensor:
        return lyr(h)

    with torch.no_grad():
        H_tea_mid_tr = _fwd(tea_layers[0], H_in_train)
        H_tea_end_tr = _fwd(tea_layers[1], H_tea_mid_tr)
        H_tea_mid_va = _fwd(tea_layers[0], H_in_val)
        H_tea_end_va = _fwd(tea_layers[1], H_tea_mid_va)

    # Build student layers by quantizing teacher weights to real `.elut` (p0=0.87, ctz, int8 U/V)
    stu_layers = [_MockBlock(hidden=hidden, inter=inter) for _ in range(2)]
    orig_bpws: list[float] = []
    for li in range(2):
        stu_layers[li].load_state_dict(tea_layers[li].state_dict())
        for sub in ("attn_proj", "mlp_up", "mlp_down"):
            w_orig = getattr(tea_layers[li], sub).weight.detach().float()
            elut_v2, _ = quantize_weight(
                w_orig,
                target_p0=0.87,
                group_k=1024,
                slab_k=1024,
                rank=16,
                uv_dtype="int8",
                rle_mode="ctz",
                n_iters=1,
                inner_iters=2,
            )
            orig_bpws.append(elut_v2.audit_bpw().effective_bpw)
            pv_mod = PVEntroLUTLinear.from_elut_and_bf16(
                elut_v2,
                w_orig,
                device="cpu",
                compute_dtype=torch.float32,
                source_module_name=f"model.language_model.layers.{li}.{sub}",
            )
            setattr(stu_layers[li], sub, pv_mod)

    cfg = PVBlockConfig(
        block_size=2,
        pv_steps=20,
        warmup_steps=2,
        batch_size=4,
        lr_w=2e-2,
        lr_uv=4e-3,
        lr_scales=1.5e-3,
        lr_norms=1e-3,
        tau_update_every=4,
        val_every=10,
        log_every=10,
        use_grad_checkpointing=True,
        seed=7,
    )
    from entrolut.distill.pv_block_tune import _ZeroCenteredRMSNorm

    final_norm = _ZeroCenteredRMSNorm(torch.zeros(hidden, dtype=torch.float32), eps=1e-6)
    lm_head = nn.Linear(hidden, 64, bias=False)
    lm_head.weight.requires_grad_(False)

    res = train_pv_block(
        stu_layers,
        _fwd,
        H_stu_in_train=H_in_train,
        H_tea_mid_train=H_tea_mid_tr,
        H_tea_end_train=H_tea_end_tr,
        H_stu_in_val=H_in_val,
        H_tea_mid_val=H_tea_mid_va,
        H_tea_end_val=H_tea_end_va,
        cfg=cfg,
        device="cpu",
        block_label="mock_B0",
        final_norm=final_norm,
        lm_head=lm_head,
    )

    assert res["step0_flip_pct"] == 0.0
    assert res["history"][-1]["final_kl"] < res["history"][0]["final_kl"]
    assert res["mean_flip_pct"] > 0.1, f"Expected real ternary weight flips, got {res['mean_flip_pct']}%"
    assert res["val_end_sqnr_gain_db"] > 1.5, (
        f"Expected >1.5 dB held-out val SQNR gain, got {res['val_end_sqnr_gain_db']} dB"
    )

    # Repack both layers into real `.elut` files and verify BPW + exact reloaded SQNR
    dst_dir = tmp_path / "pv_repacked"
    reloaded_layers = [_MockBlock(hidden=hidden, inter=inter) for _ in range(2)]
    for li in range(2):
        payloads = [getattr(stu_layers[li], sub).export_pack_payload_cpu() for sub in ("attn_proj", "mlp_up", "mlp_down")]
        audit = pack_pv_layer_to_elut_file(li, payloads, dst_dir, validate=True)
        assert audit["effective_bpw"] <= (sum(orig_bpws) / len(orig_bpws)) + 0.05

        reloaded_layers[li].norm1.load_state_dict(stu_layers[li].norm1.state_dict())
        reloaded_layers[li].norm2.load_state_dict(stu_layers[li].norm2.state_dict())
        elut_map = load_elut_checkpoint(dst_dir / f"layer_{li:02d}.elut", device="cpu")
        for sub in ("attn_proj", "mlp_up", "mlp_down"):
            l_re = elut_map[f"model.language_model.layers.{li}.{sub}"]
            assert l_re.format_version == "elut_v2"
            assert l_re.rle_mode == "ctz" and l_re.U.dtype == torch.int8 and l_re.V.dtype == torch.int8

            class _RefOracleLinear(nn.Module):
                def __init__(self, layer: EntroLUTLayer) -> None:
                    super().__init__()
                    self.layer = layer

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    orig = x.shape[:-1]
                    return entrolut_matvec_ref(self.layer, x.reshape(-1, x.shape[-1])).reshape(*orig, self.layer.M)

            setattr(reloaded_layers[li], sub, _RefOracleLinear(l_re))

    val_reloaded, _ = evaluate_block_sqnr(
        reloaded_layers,
        _fwd,
        H_in_val,
        H_tea_mid_va,
        H_tea_end_va,
        mid_idx=0,
        batch_size=4,
        device="cpu",
    )
    assert abs(val_reloaded["end_sqnr_db"] - res["val_post"]["end_sqnr_db"]) < 0.05, (
        f"Repacked `.elut` v2 SQNR {val_reloaded['end_sqnr_db']} diverged from post-PV {res['val_post']['end_sqnr_db']}"
    )
