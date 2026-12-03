"""CPU-only Modal utility to upload an .elut checkpoint directory to HuggingFace Hub."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import modal

from modal_infra.modal_app import VOL_PATH, VOLUME, cpu_image

app = modal.App("entrolut-hf-upload")

MODEL_CARD_TEMPLATE = """---
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
tags:
  - entrolut
  - quantization
  - sub-1-bit
  - cuda
  - qwen
---

# Qwen3.8-27B-EntroLUT (0.8355 BPW)

Compressed `Qwen/Qwen3.8-27B` checkpoint in the `.elut` format (`0.8355` effective bits per weight across all 400 transformer linear layers, counting bitstream, offsets, lookup tables, scales, and INT8 rank-32 SVD residuals).

## Summary

- **Transformer linear weights:** `2.366 GiB` (19.15x smaller than `45.31 GiB` BF16)
- **Active serving VRAM (L40S):** `6.12 GiB` (`5.96 GiB` with `.elut` MTP weights)
- **Decode speed (NVIDIA L40S):** `69.73 tok/s` unspeculated `B=1`, `212.62 tok/s` peak with native MTP `k=4` + n-gram
- **WikiText-2 PPL (`32x512`):** `23.2149` (after 1.1M-token in-format distillation on `U`, `V`, `scales`, and 1D RMSNorms; BF16 baseline is `7.0243`)

## Caveat

This is an early sub-1-bit release trained on 1.1M tokens with frozen ternary weights. Syntax and simple arithmetic work, while multi-step reasoning (`GSM8K 5%`, `ARC-C 18%`) is still far behind BF16.

## Code and Usage

Source code, CUDA kernels, CLI, and evaluation scripts: https://github.com/Sceeps/entrolut

```bash
pip install -e .
entrolut info ./Qwen3.8-27B-EntroLUT
```
"""


@app.function(
    image=cpu_image,
    volumes={VOL_PATH: VOLUME},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
    cpu=4.0,
    memory=8192,
)
def upload_checkpoint_cpu(
    repo_id: str,
    elut_dir: str = f"{VOL_PATH}/qwen38_elut_v2_distilled",
    aux_file: str = f"{VOL_PATH}/qwen38_elut_v2_aux.elut",
    private: bool = False,
) -> dict[str, str]:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing in Modal secret 'huggingface-secret'.")

    src = Path(elut_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {src}")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    api.upload_file(
        path_or_fileobj=MODEL_CARD_TEMPLATE.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message="Add model card",
    )

    api.upload_folder(
        folder_path=str(src),
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=["layer_*.elut", "manifest.json", "norms.safetensors"],
        commit_message="Upload EntroLUT 0.8355 BPW checkpoint",
    )

    aux_path = Path(aux_file)
    if aux_path.is_file():
        api.upload_file(
            path_or_fileobj=str(aux_path),
            path_in_repo="aux_lm_head_mtp.elut",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Upload compressed lm_head and MTP auxiliary bundle",
        )

    url = f"https://huggingface.co/{repo_id}"
    print(f"Uploaded checkpoint to {url}", flush=True)
    return {"url": url, "repo_id": repo_id}


@app.local_entrypoint()
def main(
    repo_id: str,
    elut_dir: str = f"{VOL_PATH}/qwen38_elut_v2_distilled",
    aux_file: str = f"{VOL_PATH}/qwen38_elut_v2_aux.elut",
    private: bool = False,
) -> None:
    res = upload_checkpoint_cpu.remote(
        repo_id=repo_id,
        elut_dir=elut_dir,
        aux_file=aux_file,
        private=private,
    )
    print(res)
