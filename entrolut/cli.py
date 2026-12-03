"""Command-line interface for EntroLUT: convert, inspect, and benchmark .elut models."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _cmd_info(args: argparse.Namespace) -> int:
    from entrolut.quant.format import EntroLUTLayer, load_elut_checkpoint

    target = Path(args.path)
    if not target.exists():
        print(f"Error: path not found: {target}", file=sys.stderr)
        return 1

    if target.is_dir():
        manifest_path = target / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            audit = manifest.get("bpw_audit", {})
            print(f"Checkpoint: {target}")
            print(f"Modules   : {audit.get('num_modules', len(manifest.get('module_to_file', {})))}")
            print(f"Weights   : {audit.get('total_weights', 0):,}")
            print(f"Size      : {audit.get('total_gib', 0.0):.4f} GiB ({audit.get('total_bytes', 0):,} B)")
            print(f"BPW       : {audit.get('effective_bpw', 0.0):.5f} bits/weight (all buffers)")
            breakdown = audit.get("bpw_breakdown", {})
            if breakdown:
                print("Breakdown :")
                for k, v in breakdown.items():
                    print(f"  {k:22s}: {v:.5f} BPW")
            norms_file = target / "norms.safetensors"
            if norms_file.exists():
                print(f"Norms     : {norms_file.name} ({norms_file.stat().st_size / 1e6:.2f} MB)")
            return 0
        elut_files = sorted(target.glob("*.elut"))
        if not elut_files:
            print(f"Error: no manifest.json or *.elut files in {target}", file=sys.stderr)
            return 1
        total_b, total_w, total_m = 0, 0, 0
        for f in elut_files:
            layers = load_elut_checkpoint(f, device="cpu")
            for layer in layers.values():
                a = layer.audit_bpw()
                total_b += a.total_bytes
                total_w += a.num_weights
                total_m += 1
        bpw = (total_b * 8.0) / max(1, total_w)
        print(
            f"{target}: files={len(elut_files)} modules={total_m} weights={total_w:,} "
            f"size={total_b / (1024**3):.4f} GiB effective_bpw={bpw:.5f}"
        )
        return 0

    try:
        layers = load_elut_checkpoint(target, device="cpu")
    except Exception:
        layer = EntroLUTLayer.load(target, device="cpu")
        layers = {target.stem: layer}

    total_b, total_w = 0, 0
    print(f"File: {target} ({len(layers)} module(s))")
    for name, layer in layers.items():
        a = layer.audit_bpw()
        total_b += a.total_bytes
        total_w += a.num_weights
        print(
            f"  {name:52s} | {layer.M:5d}x{layer.K:<5d} | slab={layer.slab_k:4d} | "
            f"R={layer.rank:2d}({layer.uv_dtype}) | BPW={a.effective_bpw:.4f} | "
            f"max_slab={layer.max_slab_bytes:4d}B"
        )
    if len(layers) > 1:
        print(
            f"Total: weights={total_w:,} size={total_b / (1024**2):.2f} MiB "
            f"effective_bpw={(total_b * 8.0) / max(1, total_w):.5f}"
        )
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    import torch
    from safetensors import safe_open

    from entrolut.quant.format import EntroLUTLayer, save_elut_checkpoint
    from entrolut.quant.hadamard import H_BLOCK, block_hadamard_transform
    from entrolut.quant.huffman import L_MAX, SLAB_ALIGN_BYTES, WARP_M, pack_slabs
    from entrolut.quant.ternarize import alternating_sparse_ternarize

    model_dir = Path(args.model)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not model_dir.exists():
        print(f"Error: model directory not found: {model_dir}", file=sys.stderr)
        print("Download a checkpoint first with: huggingface-cli download <repo> --local-dir <dir>", file=sys.stderr)
        return 1

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    slab_k = int(args.slab_k)
    group_k = int(args.group_k) or slab_k
    rle_mode = "ctz" if slab_k == 1024 else "none"
    uv_dtype = args.uv_dtype if slab_k == 1024 else "fp16"
    guard_bytes = 16 if slab_k == 1024 else 8
    fmt_ver = "elut_v2" if slab_k == 1024 else "elut_v1"

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        print(f"Error: no *.safetensors files found in {model_dir}", file=sys.stderr)
        return 1

    t0 = time.perf_counter()
    converted: dict[str, EntroLUTLayer] = {}
    skipped: list[str] = []
    total_b, total_w = 0, 0

    for shard in shards:
        with safe_open(str(shard), framework="pt", device=device) as f:
            for key in f.keys():
                if not key.endswith(".weight"):
                    continue
                if any(ex in key for ex in ("embed_tokens", "lm_head", "norm", "visual", "conv1d")):
                    continue
                w = f.get_tensor(key)
                if w.ndim != 2:
                    continue
                M, K = int(w.shape[0]), int(w.shape[1])
                if M % WARP_M != 0 or K % slab_k != 0:
                    skipped.append(f"{key} ({M}x{K})")
                    continue
                mod_name = key[: -len(".weight")]
                w_rot = block_hadamard_transform(w.to(torch.float32), block_size=H_BLOCK)
                tres = alternating_sparse_ternarize(
                    w_rot,
                    target_p0=args.p0,
                    group_k=group_k,
                    slab_k=slab_k,
                    rank=args.rank,
                    uv_dtype=uv_dtype,
                    n_iters=args.iters,
                    sparsity_mode="lagrangian",
                    init_svd=True,
                )
                packed = pack_slabs(
                    tres.T.detach().cpu().contiguous(),
                    l_max=L_MAX,
                    slab_k=slab_k,
                    rle_mode=rle_mode,
                    thread_align_bytes=1,
                    slab_align_bytes=SLAB_ALIGN_BYTES,
                    slab_guard_bytes=guard_bytes,
                )
                layer = EntroLUTLayer(
                    bitstream_data=packed.bitstream_data,
                    slab_offsets=packed.slab_offsets,
                    thread_byte_offsets=packed.thread_byte_offsets,
                    dec_lut=packed.dec_lut,
                    scales=tres.scales.detach().cpu().contiguous(),
                    U=tres.U.detach().cpu().contiguous(),
                    V=tres.V.detach().cpu().contiguous(),
                    M=M,
                    K=K,
                    group_k=group_k,
                    rank=args.rank,
                    h_block=H_BLOCK,
                    warp_m=WARP_M,
                    slab_k=slab_k,
                    l_max=L_MAX,
                    max_slab_bytes=packed.max_slab_bytes,
                    thread_align_bytes=packed.thread_align_bytes,
                    slab_guard_bytes=packed.slab_guard_bytes,
                    format_version=fmt_ver,
                    u_scale=tres.u_scale.detach().cpu().contiguous() if tres.u_scale is not None else None,
                    v_scale=tres.v_scale.detach().cpu().contiguous() if tres.v_scale is not None else None,
                    uv_dtype=uv_dtype,
                    rle_mode=rle_mode,
                )
                a = layer.audit_bpw()
                total_b += a.total_bytes
                total_w += a.num_weights
                converted[mod_name] = layer
                print(
                    f"[entrolut] {mod_name:50s} {M}x{K} -> {a.effective_bpw:.4f} BPW "
                    f"(p0={tres.actual_p0:.3f}, SQNR={tres.sqnr_db:.2f} dB)",
                    flush=True,
                )
                if args.max_layers and len(converted) >= args.max_layers:
                    break
        if args.max_layers and len(converted) >= args.max_layers:
            break

    out_file = out_dir / "model.elut"
    save_elut_checkpoint(converted, out_file)
    eff_bpw = (total_b * 8.0) / max(1, total_w)
    elapsed = time.perf_counter() - t0
    print(
        f"\nDone in {elapsed:.1f}s -> {out_file} | modules={len(converted)} skipped={len(skipped)} "
        f"weights={total_w:,} size={total_b / (1024**3):.4f} GiB effective_bpw={eff_bpw:.5f}"
    )
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import torch

    if not torch.cuda.is_available():
        print("Error: CUDA GPU required for `entrolut bench`.", file=sys.stderr)
        return 1

    from entrolut.kernels.linear import EntroLUTLinear
    from entrolut.quant.format import EntroLUTLayer
    from entrolut.quant.huffman import L_MAX, SLAB_ALIGN_BYTES, pack_slabs

    M, K, B = int(args.m), int(args.k), int(args.batch)
    slab_k = int(args.slab_k)
    group_k = slab_k
    rank = int(args.rank)
    p0 = float(args.p0)

    gen = torch.Generator(device="cpu").manual_seed(42)
    u = torch.rand((M, K), generator=gen)
    T = torch.zeros((M, K), dtype=torch.int8)
    T[u > p0 + (1.0 - p0) / 2.0] = 1
    T[(u > p0) & (u <= p0 + (1.0 - p0) / 2.0)] = -1

    use_wide = slab_k == 1024
    packed = pack_slabs(
        T,
        l_max=L_MAX,
        slab_k=slab_k,
        rle_mode="ctz" if use_wide else "none",
        thread_align_bytes=1,
        slab_align_bytes=SLAB_ALIGN_BYTES,
        slab_guard_bytes=16 if use_wide else 8,
    )
    scales = torch.full((M, K // group_k), 0.02, dtype=torch.float16)
    if use_wide:
        U = torch.randint(-64, 64, (M, rank), dtype=torch.int8, generator=gen)
        V = torch.randint(-64, 64, (rank, K), dtype=torch.int8, generator=gen)
        u_scale = torch.full((M,), 1e-3, dtype=torch.float16)
        v_scale = torch.full((rank,), 1e-3, dtype=torch.float16)
        uv_dtype = "int8"
    else:
        U = torch.randn((M, rank), dtype=torch.float16, generator=gen) * 0.01
        V = torch.randn((rank, K), dtype=torch.float16, generator=gen) * 0.01
        u_scale = v_scale = None
        uv_dtype = "fp16"

    layer = EntroLUTLayer(
        bitstream_data=packed.bitstream_data,
        slab_offsets=packed.slab_offsets,
        thread_byte_offsets=packed.thread_byte_offsets,
        dec_lut=packed.dec_lut,
        scales=scales,
        U=U,
        V=V,
        M=M,
        K=K,
        group_k=group_k,
        rank=rank,
        slab_k=slab_k,
        max_slab_bytes=packed.max_slab_bytes,
        slab_guard_bytes=packed.slab_guard_bytes,
        format_version="elut_v2" if use_wide else "elut_v1",
        u_scale=u_scale,
        v_scale=v_scale,
        uv_dtype=uv_dtype,
        rle_mode="ctz" if use_wide else "none",
    )
    mod = EntroLUTLinear.from_elut_layer(layer.to("cuda"), variant=args.variant).eval()
    w_bf16 = torch.randn((M, K), device="cuda", dtype=torch.bfloat16)
    x = torch.randn((B, K), device="cuda", dtype=torch.bfloat16)
    flush_buf = torch.empty((128 * 1024 * 1024 // 4,), device="cuda", dtype=torch.int32)

    def _time_fn(fn, iters: int = 50) -> float:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            flush_buf.zero_()
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e) * 1000.0)
        times.sort()
        return times[len(times) // 2]

    us_bf16 = _time_fn(lambda: torch.nn.functional.linear(x, w_bf16))
    us_elut = _time_fn(lambda: mod(x))
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | Shape: {M}x{K} B={B} | "
        f"BPW: {mod.effective_bpw():.4f} | BF16: {us_bf16:.1f} us | "
        f"EntroLUT ({mod._resolved_variant_name}): {us_elut:.1f} us | "
        f"Speedup: {us_bf16 / us_elut:.2f}x"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="entrolut",
        description="EntroLUT: sub-1-bit entropy-coded LLM weight codec and CUDA GEMV engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Inspect effective BPW of an .elut file or directory")
    p_info.add_argument("path", help="Path to .elut file or checkpoint directory")
    p_info.set_defaults(func=_cmd_info)

    p_conv = sub.add_parser("convert", help="Convert local safetensors weights to .elut")
    p_conv.add_argument("model", help="Local directory with *.safetensors files")
    p_conv.add_argument("-o", "--output", required=True, help="Output directory for .elut checkpoint")
    p_conv.add_argument("--slab-k", type=int, choices=[512, 1024], default=1024)
    p_conv.add_argument("--p0", type=float, default=0.86, help="Target zero sparsity (default: 0.86)")
    p_conv.add_argument("--rank", type=int, default=32, help="Low-rank SVD residual rank (default: 32)")
    p_conv.add_argument("--group-k", type=int, default=0, help="Scale group size (default: matches slab-k)")
    p_conv.add_argument("--uv-dtype", choices=["int8", "fp16", "fp8"], default="int8")
    p_conv.add_argument("--iters", type=int, default=2)
    p_conv.add_argument("--device", default=None)
    p_conv.add_argument("--max-layers", type=int, default=0, help="Optional cap on converted layers")
    p_conv.set_defaults(func=_cmd_convert)

    p_bench = sub.add_parser("bench", help="Cold-L2 CUDA GEMV benchmark against cuBLAS BF16")
    p_bench.add_argument("-m", type=int, default=17408)
    p_bench.add_argument("-k", type=int, default=5120)
    p_bench.add_argument("-b", "--batch", type=int, default=1)
    p_bench.add_argument("--slab-k", type=int, choices=[512, 1024], default=1024)
    p_bench.add_argument("--p0", type=float, default=0.87)
    p_bench.add_argument("--rank", type=int, default=32)
    p_bench.add_argument("--variant", default="auto")
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
