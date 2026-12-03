"""Native Multi-Token Prediction (MTP) lossless greedy speculative decoding."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn

from entrolut.runtime.fast_lm_head import (
    FP8Linear,
    FastLMHead,
    W4A16Linear,
)
from entrolut.runtime.fast_qwen35 import (
    FastQwen35Runner,
    Qwen35RuntimeConfig,
    add_rmsnorm_zero_centered,
    apply_partial_rope,
    fused_attn_transpose_sigmoid_gate,
    fused_qk_norm_partial_rope,
    fused_swiglu,
    precompute_rope_tables,
    rmsnorm_zero_centered,
    sdpa_gqa,
)


# Helpers: Quantize Individual Linear Weights for MTP


def _make_linear_module(
    weight: torch.Tensor,
    *,
    quant: Literal["bf16", "w4a16", "fp8"] = "w4a16",
    group_size: int = 128,
    clip_search: bool = True,
) -> nn.Module:
    M, K = int(weight.shape[0]), int(weight.shape[1])
    if quant == "w4a16" and K >= group_size and K % group_size == 0:
        return W4A16Linear.from_weight(
            weight,
            group_size=group_size,
            clip_search=clip_search,
        )
    if quant == "fp8" and M % 16 == 0 and K % 16 == 0:
        return FP8Linear.from_weight(weight)
    lin = nn.Linear(K, M, bias=False, device=weight.device, dtype=weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(weight)
    return lin


# NativeMTPModule (1-Layer Gated Full-Attn Predictor + Static KV + CUDAGraph)


class NativeMTPModule(nn.Module):
    """Native `Qwen/Qwen3.8-27B` Multi-Token Prediction module (`mtp.fc` + `mtp.layers.0`)."""

    def __init__(
        self,
        cfg: Qwen35RuntimeConfig,
        tensors: dict[str, torch.Tensor],
        *,
        embed_tokens: nn.Embedding,
        lm_head: nn.Module,
        quant: Literal["bf16", "w4a16", "fp8"] = "w4a16",
        group_size: int = 64,
        clip_search: bool = True,
        max_seq_len: int = 2048,
        concat_order: Literal["emb_first", "hidden_first"] = "emb_first",
        chain_post_norm: bool = True,
        draft_vocab_limit: int | None = None,
        use_triton_ops: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.quant = quant
        self.max_seq_len = int(max_seq_len)
        self.concat_order = concat_order
        self.chain_post_norm = bool(chain_post_norm)
        self.draft_vocab_limit = draft_vocab_limit

        self.device = torch.device(device) if device is not None else embed_tokens.weight.device
        self.dtype = dtype if dtype is not None else embed_tokens.weight.dtype
        self.use_triton_ops = bool(use_triton_ops and self.device.type == "cuda")

        # Keep non-owning references to shared embed_tokens & lm_head (zero duplicate VRAM)
        self._shared_embed: list[nn.Embedding] = [embed_tokens]
        self._shared_lm_head: list[nn.Module] = [lm_head]

        def _get(k: str) -> torch.Tensor:
            if k not in tensors:
                raise KeyError(f"Missing required MTP tensor '{k}'. Available: {sorted(tensors.keys())}")
            return tensors[k].detach().to(device=self.device, dtype=self.dtype).contiguous()

        # Pre-FC & output zero-centered RMSNorms
        self.register_buffer("pre_fc_norm_embedding_w", _get("mtp.pre_fc_norm_embedding.weight"))
        self.register_buffer("pre_fc_norm_hidden_w", _get("mtp.pre_fc_norm_hidden.weight"))
        self.register_buffer("norm_w", _get("mtp.norm.weight"))

        # Layer 0 norms
        self.register_buffer("input_layernorm_w", _get("mtp.layers.0.input_layernorm.weight"))
        self.register_buffer("post_attention_layernorm_w", _get("mtp.layers.0.post_attention_layernorm.weight"))
        self.register_buffer("q_norm_w", _get("mtp.layers.0.self_attn.q_norm.weight"))
        self.register_buffer("k_norm_w", _get("mtp.layers.0.self_attn.k_norm.weight"))

        # 8 Linear projections (optionally W4A16/FP8 quantized for low-latency draft speed)
        def _resolve_lin(key: str) -> nn.Module:
            val = tensors[key]
            if isinstance(val, nn.Module):
                return val
            return _make_linear_module(
                val.detach().to(device=self.device, dtype=self.dtype).contiguous(),
                quant=quant,
                group_size=group_size,
                clip_search=clip_search,
            )

        self.fc = _resolve_lin("mtp.fc.weight")
        self.q_proj = _resolve_lin("mtp.layers.0.self_attn.q_proj.weight")
        self.k_proj = _resolve_lin("mtp.layers.0.self_attn.k_proj.weight")
        self.v_proj = _resolve_lin("mtp.layers.0.self_attn.v_proj.weight")
        self.o_proj = _resolve_lin("mtp.layers.0.self_attn.o_proj.weight")
        self.gate_proj = _resolve_lin("mtp.layers.0.mlp.gate_proj.weight")
        self.up_proj = _resolve_lin("mtp.layers.0.mlp.up_proj.weight")
        self.down_proj = _resolve_lin("mtp.layers.0.mlp.down_proj.weight")

        # Static KV cache for the single full-attention MTP layer (~4.2 MB at max_seq_len=2048)
        self.register_buffer(
            "k_cache",
            torch.zeros(
                (1, cfg.num_key_value_heads, self.max_seq_len, cfg.head_dim),
                dtype=self.dtype,
                device=self.device,
            ),
            persistent=False,
        )
        self.register_buffer(
            "v_cache",
            torch.zeros(
                (1, cfg.num_key_value_heads, self.max_seq_len, cfg.head_dim),
                dtype=self.dtype,
                device=self.device,
            ),
            persistent=False,
        )
        cos_t, sin_t = precompute_rope_tables(
            max_seq_len=self.max_seq_len,
            head_dim=cfg.head_dim,
            partial_rotary_factor=cfg.partial_rotary_factor,
            rope_theta=cfg.rope_theta,
            device=self.device,
            dtype=self.dtype,
        )
        self.register_buffer("cos_table", cos_t, persistent=False)
        self.register_buffer("sin_table", sin_t, persistent=False)
        self.register_buffer(
            "kv_positions", torch.arange(self.max_seq_len, dtype=torch.long, device=self.device), persistent=False
        )

        self.cache_len: int = 0
        self._step_graphs: dict[int, dict[str, Any]] = {}
        self.graphs_captured: bool = False

    @classmethod
    def from_safetensors(
        cls,
        model_dir: str | Path,
        cfg: Qwen35RuntimeConfig,
        *,
        embed_tokens: nn.Embedding,
        lm_head: nn.Module,
        quant: Literal["bf16", "w4a16", "fp8"] = "w4a16",
        group_size: int = 64,
        clip_search: bool = True,
        max_seq_len: int = 2048,
        concat_order: Literal["emb_first", "hidden_first"] = "emb_first",
        chain_post_norm: bool = True,
        draft_vocab_limit: int | None = None,
        use_triton_ops: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> "NativeMTPModule":
        """Load the 15 `mtp.*` tensors directly from `model-00018-of-00018.safetensors`."""
        from safetensors import safe_open
        from modal_infra.model_loader import load_model_index

        model_dir = Path(model_dir)
        _, index = load_model_index(model_dir)
        weight_map: dict[str, str] = index["weight_map"]
        dev_str = str(device if device is not None else embed_tokens.weight.device)

        shard_to_keys: dict[str, list[str]] = defaultdict(list)
        for k, shard in weight_map.items():
            if k.startswith("mtp."):
                shard_to_keys[shard].append(k)
        if not shard_to_keys:
            raise KeyError(f"No `mtp.*` tensors found in {model_dir}")

        tensors: dict[str, torch.Tensor] = {}
        for shard, keys in sorted(shard_to_keys.items()):
            with safe_open(str(model_dir / shard), framework="pt", device=dev_str) as f:
                for k in sorted(keys):
                    tensors[k] = f.get_tensor(k)

        return cls(
            cfg=cfg,
            tensors=tensors,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            quant=quant,
            group_size=group_size,
            clip_search=clip_search,
            max_seq_len=max_seq_len,
            concat_order=concat_order,
            chain_post_norm=chain_post_norm,
            draft_vocab_limit=draft_vocab_limit,
            use_triton_ops=use_triton_ops,
            device=device,
            dtype=dtype,
        )

    @classmethod
    def from_elut_bundle(
        cls,
        bundle_path: str | Path,
        cfg: Qwen35RuntimeConfig,
        *,
        embed_tokens: nn.Embedding,
        lm_head: nn.Module | None = None,
        elut_variant: str = "auto",
        max_seq_len: int = 2048,
        concat_order: Literal["emb_first", "hidden_first"] = "emb_first",
        chain_post_norm: bool = True,
        draft_vocab_limit: int | None = None,
        use_triton_ops: bool = True,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple["NativeMTPModule", nn.Module | None]:
        """Load compressed `mtp.*` (and optional canonical `w4a16` `lm_head`) from an `.elut` bundle."""
        from entrolut.kernels.linear import EntroLUTLinear
        from entrolut.quant.auxiliary import load_elut_bundle

        dev = torch.device(device) if device is not None else embed_tokens.weight.device
        bundle = load_elut_bundle(bundle_path, device=str(dev))

        loaded_lm_head: nn.Module | None = lm_head
        if loaded_lm_head is None:
            if "lm_head" in bundle.w4a16_layers:
                w4 = bundle.w4a16_layers["lm_head"]
                loaded_lm_head = FastLMHead(
                    W4A16Linear.from_canonical_int4(
                        w4.qweight_u8,
                        w4.scales,
                        bias=w4.bias,
                        group_size=w4.group_size,
                        zero_bias=w4.zero_bias,
                    ),
                    mode="w4a16",
                )
            elif "lm_head" in bundle.elut_layers:
                loaded_lm_head = FastLMHead(
                    EntroLUTLinear.from_elut_layer(
                        bundle.elut_layers["lm_head"], variant=elut_variant  # type: ignore[arg-type]
                    ),
                    mode="entrolut",
                )

        if loaded_lm_head is None:
            raise ValueError("No `lm_head` provided or found inside elut bundle.")

        tensors: dict[str, Any] = {}
        for k, t in bundle.raw_tensors.items():
            if k.startswith("mtp."):
                tensors[k] = t
        for k, elayer in bundle.elut_layers.items():
            if k.startswith("mtp."):
                wkey = k if k.endswith(".weight") else f"{k}.weight"
                tensors[wkey] = EntroLUTLinear.from_elut_layer(
                    elayer, variant=elut_variant  # type: ignore[arg-type]
                )
        for k, w4 in bundle.w4a16_layers.items():
            if k.startswith("mtp."):
                wkey = k if k.endswith(".weight") else f"{k}.weight"
                tensors[wkey] = W4A16Linear.from_canonical_int4(
                    w4.qweight_u8,
                    w4.scales,
                    bias=w4.bias,
                    group_size=w4.group_size,
                    zero_bias=w4.zero_bias,
                )

        mtp = cls(
            cfg=cfg,
            tensors=tensors,
            embed_tokens=embed_tokens,
            lm_head=loaded_lm_head,
            quant="bf16",
            max_seq_len=max_seq_len,
            concat_order=concat_order,
            chain_post_norm=chain_post_norm,
            draft_vocab_limit=draft_vocab_limit,
            use_triton_ops=use_triton_ops,
            device=dev,
            dtype=dtype,
        )
        return mtp, loaded_lm_head

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self._shared_embed[0]

    @property
    def lm_head(self) -> nn.Module:
        return self._shared_lm_head[0]

    def memory_bytes(self) -> int:
        total = 0
        for mod in (
            self.fc,
            self.q_proj,
            self.k_proj,
            self.v_proj,
            self.o_proj,
            self.gate_proj,
            self.up_proj,
            self.down_proj,
        ):
            if hasattr(mod, "memory_bytes"):
                total += int(mod.memory_bytes())
            else:
                for p in mod.parameters():
                    total += p.numel() * p.element_size()
        for b_name in (
            "pre_fc_norm_embedding_w",
            "pre_fc_norm_hidden_w",
            "norm_w",
            "input_layernorm_w",
            "post_attention_layernorm_w",
            "q_norm_w",
            "k_norm_w",
            "k_cache",
            "v_cache",
        ):
            t = getattr(self, b_name)
            total += t.numel() * t.element_size()
        return int(total)

    def reset_cache(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.cache_len = 0

    def rewind_cache(self, new_len: int) -> None:
        self.cache_len = int(new_len)

    def _run_draft_lm_head(self, hidden_last: torch.Tensor) -> torch.Tensor:
        head = self.lm_head
        if self.draft_vocab_limit is not None:
            if isinstance(head, FastLMHead):
                return head(hidden_last, vocab_limit=self.draft_vocab_limit)
            if isinstance(head, (W4A16Linear, FP8Linear)):
                return head(hidden_last, out_rows=self.draft_vocab_limit)
            if isinstance(head, nn.Linear):
                b = head.bias[: self.draft_vocab_limit] if head.bias is not None else None
                return nn.functional.linear(hidden_last, head.weight[: self.draft_vocab_limit], b)
            return head(hidden_last)[..., : self.draft_vocab_limit]
        return head(hidden_last)

    def _forward_body(
        self,
        token_ids: torch.Tensor,    # [1, T]
        prev_hidden: torch.Tensor,  # [1, T, H]
        pos_ids: torch.Tensor,      # [T]
        *,
        is_prefill: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run MTP fusion + `mtp.layers.0` + `mtp.norm` + last-token draft argmax (CUDAGraph-safe)."""
        B, T = int(token_ids.shape[0]), int(token_ids.shape[1])
        cfg = self.cfg
        eps = cfg.rms_norm_eps

        emb = self.embed_tokens(token_ids)
        emb_n = rmsnorm_zero_centered(emb, self.pre_fc_norm_embedding_w, eps, use_triton=self.use_triton_ops)
        hid_n = rmsnorm_zero_centered(prev_hidden, self.pre_fc_norm_hidden_w, eps, use_triton=self.use_triton_ops)

        if self.concat_order == "emb_first":
            fused = torch.cat([emb_n, hid_n], dim=-1)
        else:
            fused = torch.cat([hid_n, emb_n], dim=-1)
        hidden = self.fc(fused)

        # Single full-attention Qwen3_5DecoderLayer (`mtp.layers.0`)
        residual = hidden
        h_norm = rmsnorm_zero_centered(hidden, self.input_layernorm_w, eps, use_triton=self.use_triton_ops)

        q_gate = self.q_proj(h_norm).reshape(B, T, cfg.num_attention_heads, cfg.head_dim * 2)
        q_raw, gate = torch.chunk(q_gate, 2, dim=-1)
        k_raw = self.k_proj(h_norm).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim)
        v = self.v_proj(h_norm).reshape(B, T, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)

        q = fused_qk_norm_partial_rope(
            q_raw,
            self.q_norm_w,
            self.cos_table,
            self.sin_table,
            pos_ids,
            eps=eps,
            out_cache=None,
            use_triton=self.use_triton_ops,
        )

        if is_prefill:
            k = fused_qk_norm_partial_rope(
                k_raw,
                self.k_norm_w,
                self.cos_table,
                self.sin_table,
                pos_ids,
                eps=eps,
                out_cache=None,
                use_triton=self.use_triton_ops,
            )
            self.k_cache[:, :, :T, :].copy_(k)
            self.v_cache[:, :, :T, :].copy_(v)
            attn_out = sdpa_gqa(q, k, v, attn_mask=None, scale=cfg.head_dim ** -0.5, is_causal=(T > 1))
        else:
            fused_qk_norm_partial_rope(
                k_raw,
                self.k_norm_w,
                self.cos_table,
                self.sin_table,
                pos_ids,
                eps=eps,
                out_cache=self.k_cache,
                use_triton=self.use_triton_ops,
            )
            self.v_cache.index_copy_(2, pos_ids, v)
            attn_mask = (self.kv_positions.unsqueeze(0) <= pos_ids.unsqueeze(1)).unsqueeze(0).unsqueeze(0)
            attn_out = sdpa_gqa(
                q, self.k_cache, self.v_cache, attn_mask=attn_mask, scale=cfg.head_dim ** -0.5, is_causal=False
            )

        attn_out = fused_attn_transpose_sigmoid_gate(attn_out, gate, use_triton=self.use_triton_ops)
        hidden, h_mlp = add_rmsnorm_zero_centered(
            residual,
            self.o_proj(attn_out),
            self.post_attention_layernorm_w,
            eps,
            use_triton=self.use_triton_ops,
        )
        mlp_act = fused_swiglu(self.gate_proj(h_mlp), self.up_proj(h_mlp), use_triton=self.use_triton_ops)
        pre_norm_out = hidden + self.down_proj(mlp_act)

        normed_last = rmsnorm_zero_centered(
            pre_norm_out[:, -1:, :], self.norm_w, eps, use_triton=self.use_triton_ops
        )
        logits_last = self._run_draft_lm_head(normed_last)
        next_tok = logits_last.argmax(dim=-1)  # [1, 1] long
        next_chain_hidden = normed_last if self.chain_post_norm else pre_norm_out[:, -1:, :]
        return next_tok, next_chain_hidden, logits_last

    def capture_cuda_graphs(
        self,
        step_sizes: Sequence[int] = (1, 2, 3, 4),
        *,
        graph_pool: Any = None,
        warmup_iters: int = 2,
    ) -> dict[str, Any]:
        """Capture CUDAGraphs for MTP sync (`T=1..k+1`) and chained draft (`T=1`) steps."""
        if self.device.type != "cuda":
            return {"captured": False, "reason": "non-cuda device"}

        self._step_graphs.clear()
        pool = graph_pool if graph_pool is not None else torch.cuda.graph_pool_handle()
        self.reset_cache()
        torch.cuda.synchronize(self.device)

        cap_stream = torch.cuda.Stream(device=self.device)
        with torch.inference_mode():
            for T in step_sizes:
                static_ids = torch.zeros((1, T), dtype=torch.long, device=self.device)
                static_hid = torch.zeros((1, T, self.cfg.hidden_size), dtype=self.dtype, device=self.device)
                static_pos = torch.arange(T, dtype=torch.long, device=self.device)

                cap_stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(cap_stream):
                    for _ in range(warmup_iters):
                        _ = self._forward_body(static_ids, static_hid, static_pos, is_prefill=False)
                torch.cuda.current_stream(self.device).wait_stream(cap_stream)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=cap_stream):
                    out_tok, out_hid, out_logits = self._forward_body(
                        static_ids, static_hid, static_pos, is_prefill=False
                    )
                self._step_graphs[T] = {
                    "graph": g,
                    "token_ids": static_ids,
                    "prev_hidden": static_hid,
                    "pos_ids": static_pos,
                    "next_tok": out_tok,
                    "next_hidden": out_hid,
                    "logits": out_logits,
                }

        self.reset_cache()
        torch.cuda.synchronize(self.device)
        self.graphs_captured = True
        return {"captured": True, "step_sizes": list(step_sizes)}

    @torch.inference_mode()
    def prefill(
        self,
        shifted_token_ids: torch.Tensor,  # [1, L] = [p_1,..., p_{L-1}, t_L]
        target_hidden: torch.Tensor,      # [1, L, H] = [h_0,..., h_{L-1}]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Populate MTP KV cache across the prompt and produce the first draft `(d_{L+1}, h_mtp)`."""
        L = int(shifted_token_ids.shape[1])
        if L > self.max_seq_len:
            raise ValueError(f"MTP prefill length {L} > max_seq_len={self.max_seq_len}")
        self.reset_cache()
        pos_ids = self.kv_positions[:L]
        next_tok, next_hid, _ = self._forward_body(
            shifted_token_ids.to(device=self.device, dtype=torch.long),
            target_hidden.to(device=self.device, dtype=self.dtype),
            pos_ids,
            is_prefill=True,
        )
        self.cache_len = L
        return next_tok, next_hid

    @torch.inference_mode()
    def step(
        self,
        token_ids: torch.Tensor,    # [1, T]
        prev_hidden: torch.Tensor,  # [1, T, H]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance MTP KV cache by `T` tokens and return `(next_draft_tok [1,1], next_hidden [1,1,H])`.

        If `T` exceeds captured CUDAGraph sizes (e.g. flushing deferred n-gram tokens),
        automatically chunks into captured graph sizes so execution NEVER drops to eager mode
        """
        T = int(token_ids.shape[1])
        pos = self.cache_len
        if pos + T > self.max_seq_len:
            raise RuntimeError(f"MTP cache overflow: {pos + T} > {self.max_seq_len}")

        if T in self._step_graphs:
            pos_slice = self.kv_positions[pos : pos + T]
            entry = self._step_graphs[T]
            entry["token_ids"].copy_(token_ids)
            entry["prev_hidden"].copy_(prev_hidden)
            entry["pos_ids"].copy_(pos_slice)
            entry["graph"].replay()
            self.cache_len = pos + T
            return entry["next_tok"], entry["next_hidden"]

        if self._step_graphs and T > max(self._step_graphs.keys()):
            max_chunk = max(self._step_graphs.keys())
            out_tok: torch.Tensor | None = None
            out_hid: torch.Tensor | None = None
            off = 0
            while off < T:
                rem = T - off
                c = max_chunk if rem >= max_chunk else rem
                if c not in self._step_graphs:
                    c = max(s for s in self._step_graphs.keys() if s <= rem)
                out_tok, out_hid = self.step(
                    token_ids[:, off : off + c],
                    prev_hidden[:, off : off + c, :],
                )
                off += c
            assert out_tok is not None and out_hid is not None
            return out_tok, out_hid

        pos_slice = self.kv_positions[pos : pos + T]
        next_tok, next_hid, _ = self._forward_body(
            token_ids.to(device=self.device, dtype=torch.long),
            prev_hidden.to(device=self.device, dtype=self.dtype),
            pos_slice,
            is_prefill=False,
        )
        self.cache_len = pos + T
        return next_tok, next_hid


# Optional Zero-Latency Exact Prompt / History N-gram Proposer


class NgramProposer:
    """Fast exact suffix n-gram lookup over prompt + generated history (0.005 ms/step)."""

    def __init__(self, max_n: int = 4, min_n: int = 2) -> None:
        self.max_n = int(max_n)
        self.min_n = int(min_n)
        self.history: list[int] = []
        # Map n-gram tuple -> most recent starting index of the token FOLLOWING that n-gram
        self._index: dict[tuple[int, ...], int] = {}

    def reset(self, prompt_tokens: Sequence[int]) -> None:
        self.history = [int(t) for t in prompt_tokens]
        self._index.clear()
        self._index_range(0, len(self.history))

    def extend(self, new_tokens: Sequence[int]) -> None:
        old_len = len(self.history)
        self.history.extend(int(t) for t in new_tokens)
        start = max(0, old_len - self.max_n)
        self._index_range(start, len(self.history))

    def _index_range(self, start: int, end: int) -> None:
        h = self.history
        for i in range(start, end):
            for n in range(self.min_n, self.max_n + 1):
                if i + n < end:
                    self._index[tuple(h[i : i + n])] = i + n

    def propose(self, k: int) -> list[int] | None:
        h = self.history
        L = len(h)
        for n in range(self.max_n, self.min_n - 1, -1):
            if L < n:
                continue
            key = tuple(h[L - n : L])
            pos = self._index.get(key)
            if pos is None or pos >= L:
                continue
            if pos + k <= L:
                return h[pos : pos + k]
            # Periodic suffix continuation (handles period p = L - pos < k cleanly for k=4)
            period = L - pos
            if 1 <= period <= n:
                return [h[pos + (j % period)] for j in range(k)]
        return None


# Speculative Decode Telemetry & Lossless NativeMTPDecoder


@dataclass
class SpecDecodeResult:
    tokens: list[int]
    num_tokens_generated: int
    num_draft_tokens: int
    num_verify_steps: int
    total_drafts_proposed: int
    total_drafts_accepted: int
    mean_accepted_per_step: float
    draft_acceptance_rate: float
    accept_histogram: dict[int, int] = field(default_factory=dict)
    prefill_s: float = 0.0
    decode_s: float = 0.0
    decode_tok_per_s: float = 0.0
    ms_per_verify_step: float = 0.0
    ms_per_token: float = 0.0
    draft_ms_per_step: float = 0.0
    verify_ms_per_step: float = 0.0
    commit_ms_per_step: float = 0.0
    ngram_hits: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_tokens_generated": self.num_tokens_generated,
            "num_draft_tokens": self.num_draft_tokens,
            "num_verify_steps": self.num_verify_steps,
            "total_drafts_proposed": self.total_drafts_proposed,
            "total_drafts_accepted": self.total_drafts_accepted,
            "mean_accepted_per_step": round(self.mean_accepted_per_step, 4),
            "draft_acceptance_rate": round(self.draft_acceptance_rate, 4),
            "accept_histogram": self.accept_histogram,
            "prefill_ms": round(self.prefill_s * 1000.0, 2),
            "decode_s": round(self.decode_s, 4),
            "decode_tok_per_s": round(self.decode_tok_per_s, 2),
            "ms_per_verify_step": round(self.ms_per_verify_step, 3),
            "ms_per_token": round(self.ms_per_token, 3),
            "draft_ms_per_step": round(self.draft_ms_per_step, 3),
            "verify_ms_per_step": round(self.verify_ms_per_step, 3),
            "commit_ms_per_step": round(self.commit_ms_per_step, 3),
            "ngram_hits": self.ngram_hits,
        }


class NativeMTPDecoder:
    """Zero-training, lossless greedy speculative decoder pairing `FastQwen35Runner` + `NativeMTPModule`."""

    def __init__(
        self,
        runner: FastQwen35Runner,
        mtp: NativeMTPModule,
        *,
        enable_ngram_fallback: bool = False,
        ngram_max_n: int = 4,
    ) -> None:
        self.runner = runner
        self.mtp = mtp
        self.enable_ngram_fallback = bool(enable_ngram_fallback)
        self.ngram = NgramProposer(max_n=ngram_max_n) if self.enable_ngram_fallback else None

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,  # [1, L] or [L]
        *,
        max_new_tokens: int = 64,
        num_draft_tokens: int = 3,
        eos_token_id: int | None = None,
        profile_phases: bool = False,
    ) -> SpecDecodeResult:
        """Run exact lossless speculative greedy generation with `k = num_draft_tokens` (`1..4`)."""
        if prompt_ids.ndim == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        k = int(num_draft_tokens)
        T = k + 1
        if k < 1 or T > self.runner.max_verify_tokens:
            raise ValueError(
                f"num_draft_tokens={k} requires T={T} <= runner.max_verify_tokens={self.runner.max_verify_tokens}"
            )
        device = self.runner.device
        is_cuda = device.type == "cuda"
        prompt_ids = prompt_ids.to(device=device, dtype=torch.long)

        # ---- 1. Prefill Target + MTP ----
        if is_cuda:
            torch.cuda.synchronize(device)
        t_pre0 = time.perf_counter()

        logits_pre, all_hidden_pre = self.runner.prefill(prompt_ids)
        first_tok_t = logits_pre[:, -1, :].argmax(dim=-1, keepdim=True)  # [1, 1]
        first_tok = int(first_tok_t.item())

        generated: list[int] = [first_tok]
        if max_new_tokens <= 1 or (eos_token_id is not None and first_tok == eos_token_id):
            if is_cuda:
                torch.cuda.synchronize(device)
            prefill_s = time.perf_counter() - t_pre0
            return SpecDecodeResult(
                tokens=generated,
                num_tokens_generated=len(generated),
                num_draft_tokens=k,
                num_verify_steps=0,
                total_drafts_proposed=0,
                total_drafts_accepted=0,
                mean_accepted_per_step=1.0,
                draft_acceptance_rate=0.0,
                accept_histogram={},
                prefill_s=prefill_s,
            )

        # MTP prefill pairs: shifted tokens [p_1,..., p_{L-1}, t_L] with hidden [h_0,..., h_{L-1}]
        if prompt_ids.shape[1] > 1:
            shifted_pre = torch.cat([prompt_ids[:, 1:], first_tok_t], dim=1)
        else:
            shifted_pre = first_tok_t
        d1_t, mtp_h_cur = self.mtp.prefill(shifted_pre, all_hidden_pre)
        mtp_base_len = self.mtp.cache_len

        if self.ngram is not None:
            self.ngram.reset(prompt_ids[0].tolist() + [first_tok])

        if is_cuda:
            torch.cuda.synchronize(device)
        prefill_s = time.perf_counter() - t_pre0

        # Preallocated tiny GPU buffers (zero per-step allocations)
        verify_buf = torch.empty((1, T), dtype=torch.long, device=device)
        anchor_t = first_tok_t.clone()  # [1, 1]
        have_d1_ready = True

        num_steps = 0
        total_drafts_proposed = 0
        total_drafts_accepted = 0
        accept_hist: dict[int, int] = {i: 0 for i in range(k + 1)}
        ngram_hits = 0
        draft_s_total = 0.0
        verify_s_total = 0.0
        commit_s_total = 0.0

        # Pending MTP sync buffer (only needed if an n-gram step skipped MTP sync)
        pending_mtp_tokens: list[torch.Tensor] = []
        pending_mtp_hiddens: list[torch.Tensor] = []

        # ---- 2. Speculative Draft -> Verify -> Commit Loop ----
        t_dec0 = time.perf_counter()
        while len(generated) < max_new_tokens:
            # Ensure cache room for T tokens
            if self.runner.cache.seq_len + T > self.runner.max_seq_len:
                break
            if mtp_base_len + T + k > self.mtp.max_seq_len:
                break

            # Draft k candidate tokens
            if profile_phases and is_cuda:
                torch.cuda.synchronize(device)
            t_d0 = time.perf_counter() if profile_phases else 0.0

            verify_buf[:, 0:1].copy_(anchor_t)
            used_ngram = False
            if self.ngram is not None:
                ng = self.ngram.propose(k)
                if ng is not None:
                    verify_buf[0, 1:].copy_(torch.tensor(ng, dtype=torch.long, device=device))
                    used_ngram = True
                    ngram_hits += 1

            if not used_ngram:
                # Flush any pending MTP syncs from prior n-gram hits
                if pending_mtp_tokens:
                    self.mtp.rewind_cache(mtp_base_len)
                    cat_toks = torch.cat(pending_mtp_tokens, dim=1)
                    cat_hids = torch.cat(pending_mtp_hiddens, dim=1)
                    d1_t, mtp_h_cur = self.mtp.step(cat_toks, cat_hids)
                    mtp_base_len = self.mtp.cache_len
                    pending_mtp_tokens.clear()
                    pending_mtp_hiddens.clear()
                    have_d1_ready = True

                assert have_d1_ready
                verify_buf[:, 1:2].copy_(d1_t)
                cur_draft_t = d1_t
                cur_h = mtp_h_cur

                # Chained MTP drafting for draft positions 2..k (zero CPU-GPU syncs)
                for j in range(1, k):
                    cur_draft_t, cur_h = self.mtp.step(cur_draft_t, cur_h)
                    verify_buf[:, j + 1 : j + 2].copy_(cur_draft_t)

            if profile_phases:
                if is_cuda:
                    torch.cuda.synchronize(device)
                draft_s_total += time.perf_counter() - t_d0

            # Single CUDAGraphed B=k+1 target verification pass
            t_v0 = time.perf_counter() if profile_phases else 0.0
            logits_v, hidden_v = self.runner.verify_step(verify_buf)
            preds_gpu = logits_v[0].argmax(dim=-1)  # [T]

            # SINGLE tiny D2H sync (32 bytes) per full verify cycle
            preds_list = preds_gpu.tolist()
            drafts_list = verify_buf[0, 1:].tolist()

            if profile_phases:
                if is_cuda:
                    torch.cuda.synchronize(device)
                verify_s_total += time.perf_counter() - t_v0

            # Greedy acceptance check and state commit/rollback
            t_c0 = time.perf_counter() if profile_phases else 0.0

            n_draft_acc = 0
            for j in range(k):
                if preds_list[j] == drafts_list[j]:
                    n_draft_acc += 1
                else:
                    break

            num_commit = n_draft_acc + 1  # Always in [1, k + 1]
            self.runner.commit_verify(num_commit, T)

            # Emitted tokens: accepted drafts + target's next token (correction or bonus)
            emitted = drafts_list[:n_draft_acc] + [preds_list[n_draft_acc]]
            num_steps += 1
            total_drafts_proposed += k
            total_drafts_accepted += n_draft_acc
            accept_hist[n_draft_acc] = accept_hist.get(n_draft_acc, 0) + 1

            # Check EOS / max_new_tokens termination
            hit_eos = False
            remaining = max_new_tokens - len(generated)
            for tok in emitted:
                if len(generated) >= max_new_tokens:
                    break
                generated.append(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    hit_eos = True
                    break

            if hit_eos or len(generated) >= max_new_tokens:
                if profile_phases:
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    commit_s_total += time.perf_counter() - t_c0
                break

            if self.ngram is not None:
                self.ngram.extend(emitted)

            # Prepare next anchor token & sync MTP KV cache with TRUE target hidden states
            next_anchor = emitted[-1]
            anchor_t.fill_(next_anchor)
            emitted_gpu = torch.tensor([emitted], dtype=torch.long, device=device)  # [1, num_commit]
            true_h_slice = hidden_v[:, :num_commit, :].clone()  # [1, num_commit, H]

            if self.ngram is not None and self.ngram.propose(k) is not None:
                # Defer MTP KV sync while n-gram hits keep firing (0.00 ms)
                pending_mtp_tokens.append(emitted_gpu)
                pending_mtp_hiddens.append(true_h_slice)
                have_d1_ready = False
            else:
                self.mtp.rewind_cache(mtp_base_len)
                if pending_mtp_tokens:
                    pending_mtp_tokens.append(emitted_gpu)
                    pending_mtp_hiddens.append(true_h_slice)
                    sync_toks = torch.cat(pending_mtp_tokens, dim=1)
                    sync_hids = torch.cat(pending_mtp_hiddens, dim=1)
                    pending_mtp_tokens.clear()
                    pending_mtp_hiddens.clear()
                else:
                    sync_toks = emitted_gpu
                    sync_hids = true_h_slice

                # Batched MTP sync updates KV cache AND yields next step's first draft d1
                d1_t, mtp_h_cur = self.mtp.step(sync_toks, sync_hids)
                mtp_base_len = self.mtp.cache_len
                have_d1_ready = True

            if profile_phases:
                if is_cuda:
                    torch.cuda.synchronize(device)
                commit_s_total += time.perf_counter() - t_c0

        if is_cuda:
            torch.cuda.synchronize(device)
        decode_s = time.perf_counter() - t_dec0

        # Decode tokens excludes the very first token emitted during prefill
        decode_tokens = max(0, len(generated) - 1)
        mean_acc = (decode_tokens / num_steps) if num_steps > 0 else 1.0
        acc_rate = (total_drafts_accepted / total_drafts_proposed) if total_drafts_proposed > 0 else 0.0
        tok_per_s = (decode_tokens / decode_s) if decode_s > 0 else 0.0
        ms_per_step = (1000.0 * decode_s / num_steps) if num_steps > 0 else 0.0
        ms_per_tok = (1000.0 * decode_s / decode_tokens) if decode_tokens > 0 else 0.0

        return SpecDecodeResult(
            tokens=generated,
            num_tokens_generated=len(generated),
            num_draft_tokens=k,
            num_verify_steps=num_steps,
            total_drafts_proposed=total_drafts_proposed,
            total_drafts_accepted=total_drafts_accepted,
            mean_accepted_per_step=mean_acc,
            draft_acceptance_rate=acc_rate,
            accept_histogram=accept_hist,
            prefill_s=prefill_s,
            decode_s=decode_s,
            decode_tok_per_s=tok_per_s,
            ms_per_verify_step=ms_per_step,
            ms_per_token=ms_per_tok,
            draft_ms_per_step=(1000.0 * draft_s_total / num_steps) if (profile_phases and num_steps > 0) else 0.0,
            verify_ms_per_step=(1000.0 * verify_s_total / num_steps) if (profile_phases and num_steps > 0) else 0.0,
            commit_ms_per_step=(1000.0 * commit_s_total / num_steps) if (profile_phases and num_steps > 0) else 0.0,
            ngram_hits=ngram_hits,
        )
