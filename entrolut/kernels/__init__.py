"""Fused CUDA GEMV kernels, PyTorch ops, and drop-in EntroLUTLinear module."""

from entrolut.kernels.linear import EntroLUTLinear
from entrolut.kernels.ops import (
    MODE_MAP,
    VARIANT_MAP,
    VARIANT_NAMES,
    build_direct_hfma2_dec_lut,
    build_dp4a_dec_lut,
    build_fold_dec_lut,
    build_pair_dec_lut,
    build_v2_dp4a_dec_lut,
    build_variant_dec_lut,
    compute_max_slab_bytes,
    entrolut_decompress,
    entrolut_gemv,
    fwht_256,
    load_entrolut_cuda_ext,
    select_kernel_config,
)

__all__ = [
    "EntroLUTLinear",
    "MODE_MAP",
    "VARIANT_MAP",
    "VARIANT_NAMES",
    "build_direct_hfma2_dec_lut",
    "build_dp4a_dec_lut",
    "build_fold_dec_lut",
    "build_pair_dec_lut",
    "build_v2_dp4a_dec_lut",
    "build_variant_dec_lut",
    "compute_max_slab_bytes",
    "entrolut_decompress",
    "entrolut_gemv",
    "fwht_256",
    "load_entrolut_cuda_ext",
    "select_kernel_config",
]
