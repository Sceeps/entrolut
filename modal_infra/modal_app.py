"""Modal app definitions, volumes, images, and baseline benchmark entrypoints."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked via `modal run modal_infra/modal_app.py`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import modal

APP_NAME = "entrolut-qwen38"
VOLUME_NAME = "entrolut-qwen38"
VOL_PATH = "/vol"
MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_DIR = f"{VOL_PATH}/qwen3.8-27b"
HF_CACHE_DIR = f"{VOL_PATH}/hf_cache"
SPEND_LOG_PATH = f"{VOL_PATH}/spend_log.jsonl"
GATE0_REPORT_PATH = f"{VOL_PATH}/gate0_baseline.json"
GATE0_INT4_REPORT_PATH = f"{VOL_PATH}/gate0_int4_baseline.json"
HESSIANS_PATH = f"{VOL_PATH}/qwen38_hessians.pt"
HESSIANS_META_PATH = f"{VOL_PATH}/qwen38_hessians_meta.json"
EXPECTED_NUM_SHARDS = 18

# Modal per-second compute rates (USD / sec), conservative estimates for budget tracking.
GPU_USD_PER_SEC: dict[str, float] = {
    "CPU": 0.0,
    "T4": 0.000164,
    "L4": 0.000222,
    "A10G": 0.000306,
    "L40S": 0.000542,
    "A100-40GB": 0.000583,
    "A100": 0.000583,
    "A100-80GB": 0.000694,
    "H100": 0.001097,
    "H200": 0.001261,
    "B200": 0.001736,
}
CPU_CORE_USD_PER_SEC = 0.0000131
MEM_GIB_USD_PER_SEC = 0.00000222


def estimate_cost(
    gpu: str,
    seconds: float,
    cpu: float = 0.0,
    memory_gb: float = 0.0,
) -> float:
    """Estimate Modal run cost in USD from GPU type, duration, and optional CPU/RAM."""
    gpu_key = (gpu or "CPU").strip()
    gpu_rate = GPU_USD_PER_SEC.get(gpu_key, GPU_USD_PER_SEC.get(gpu_key.upper(), 0.0))
    cpu_ram_rate = cpu * CPU_CORE_USD_PER_SEC + memory_gb * MEM_GIB_USD_PER_SEC
    return round(max(0.0, seconds) * (gpu_rate + cpu_ram_rate), 6)


def read_spend_log(log_path: str | Path = SPEND_LOG_PATH) -> tuple[list[dict[str, Any]], float]:
    """Read all JSONL records from the spend log and compute cumulative USD."""
    p = Path(log_path)
    if not p.exists():
        return [], 0.0
    records: list[dict[str, Any]] = []
    total = 0.0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            records.append(rec)
            total += float(rec.get("est_usd", 0.0))
        except json.JSONDecodeError:
            continue
    return records, round(total, 6)


def log_spend(
    task: str,
    gpu: str,
    seconds: float,
    log_path: str | Path = SPEND_LOG_PATH,
    cpu: float = 0.0,
    memory_gb: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a JSONL spend record (`ts, gpu, seconds, est_usd, task`) to `/vol/spend_log.jsonl`."""
    est_usd = estimate_cost(gpu=gpu, seconds=seconds, cpu=cpu, memory_gb=memory_gb)
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu": gpu,
        "seconds": round(float(seconds), 2),
        "est_usd": est_usd,
        "task": task,
    }
    if extra:
        record["meta"] = extra

    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    _, total_usd = read_spend_log(p)
    print(
        f"[SPEND] task={task} gpu={gpu} seconds={record['seconds']:.2f}s "
        f"est_usd=${est_usd:.4f} cumulative_usd=${total_usd:.4f}",
        flush=True,
    )
    return record


class SpendTracker:
    """Context manager to time a Modal run and log exact spend on exit (even on errors)."""

    def __init__(
        self,
        task: str,
        gpu: str,
        cpu: float = 0.0,
        memory_gb: float = 0.0,
        log_path: str | Path = SPEND_LOG_PATH,
        commit_volume: modal.Volume | None = None,
    ) -> None:
        self.task = task
        self.gpu = gpu
        self.cpu = cpu
        self.memory_gb = memory_gb
        self.log_path = log_path
        self.commit_volume = commit_volume
        self.t0 = 0.0
        self.record: dict[str, Any] | None = None

    def __enter__(self) -> "SpendTracker":
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        elapsed = time.perf_counter() - self.t0
        extra = {"error": str(exc)} if exc is not None else None
        self.record = log_spend(
            task=self.task,
            gpu=self.gpu,
            seconds=elapsed,
            log_path=self.log_path,
            cpu=self.cpu,
            memory_gb=self.memory_gb,
            extra=extra,
        )
        if self.commit_volume is not None:
            try:
                self.commit_volume.commit()
            except Exception as commit_exc:
                print(f"[WARN] Volume commit after spend log failed: {commit_exc}", flush=True)


# Modal App, Volume, and Images (shared across EntroLUT jobs)

app = modal.App(APP_NAME)
VOLUME = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Lightweight CPU-only image for fast zero-GPU model downloading and shard verification
cpu_image_base = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "huggingface_hub[hf-xet]>=2.4.0",
        "hf-transfer>=0.1.9",
        "safetensors>=0.4.5",
        "tqdm>=4.66.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
        }
    )
)
cpu_image = cpu_image_base.add_local_python_source("modal_infra")

# Full CUDA 12.6 devel image matching PyTorch cu126 + nvcc 12.6 + ninja + transformers 5.x + fla
cuda_image_base = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("git", "ninja-build", "build-essential", "libnuma1")
    .pip_install(
        "torch==2.10.0",
        index_url="https://download.pytorch.org/whl/cu126",
    )
    .pip_install(
        "transformers>=5.10.0",
        "accelerate>=1.10.0",
        "safetensors>=0.4.5",
        "datasets>=3.3.0",
        "huggingface_hub[hf-xet]>=2.4.0",
        "hf-transfer>=0.1.9",
        "flash-linear-attention>=0.6.0",
        "einops>=0.8.0",
        "bitsandbytes>=0.45.0",
        "ninja>=1.11.1",
        "packaging>=24.0",
        "pytest>=8.0.0",
        "numpy>=1.26.0",
        "scipy>=1.13.0",
        "pillow>=10.0.0",
        "tqdm>=4.66.0",
    )
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_HOME": HF_CACHE_DIR,
            "HF_DATASETS_CACHE": HF_CACHE_DIR,
            "CUDA_HOME": "/usr/local/cuda",
            "TORCH_CUDA_ARCH_LIST": "8.0;8.9;9.0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
)
cuda_image = cuda_image_base.add_local_python_source("modal_infra", "entrolut")
_CSRC_DIR = Path(_REPO_ROOT) / "entrolut" / "kernels" / "csrc"
if _CSRC_DIR.is_dir():
    cuda_image = cuda_image.add_local_dir(str(_CSRC_DIR), remote_path="/root/entrolut/kernels/csrc")


def _collect_env_versions() -> dict[str, Any]:
    """Collect confirmed CUDA, nvcc, GPU, and Python package versions inside the GPU container."""
    import importlib.metadata
    import torch

    pkgs = [
        "torch",
        "triton",
        "transformers",
        "accelerate",
        "safetensors",
        "datasets",
        "huggingface-hub",
        "hf-transfer",
        "flash-linear-attention",
        "fla-core",
        "causal-conv1d",
        "bitsandbytes",
        "ninja",
        "pytest",
        "numpy",
    ]
    versions: dict[str, str | None] = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None

    nvcc_out = ""
    try:
        nvcc_out = subprocess.check_output(["nvcc", "--version"], text=True).strip()
    except Exception as exc:
        nvcc_out = f"ERR: {exc}"

    gpu_info: dict[str, Any] = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "sm": f"{props.major}.{props.minor}",
            "total_vram_gb": round(props.total_memory / (1024**3), 2),
            "torch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        }

    return {
        "python": sys.version.split()[0],
        "nvcc": nvcc_out.splitlines()[-1] if nvcc_out else "",
        "gpu": gpu_info,
        "packages": versions,
    }


# Baseline and download tasks


@app.function(
    image=cpu_image,
    cpu=8.0,
    memory=32768,
    timeout=1800,
    volumes={VOL_PATH: VOLUME},
    env={"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": HF_CACHE_DIR},
)
def download_qwen38(force: bool = False) -> dict[str, Any]:
    """CPU-ONLY download of Qwen/Qwen3.8-27B into `/vol/qwen3.8-27b` + 18-shard verification."""
    from huggingface_hub import snapshot_download
    from modal_infra.model_loader import format_inventory_summary, inventory_model, verify_shards

    with SpendTracker(
        task="gate0_download_qwen38_cpu",
        gpu="CPU",
        cpu=8.0,
        memory_gb=32.0,
        commit_volume=VOLUME,
    ) as tracker:
        os.makedirs(MODEL_DIR, exist_ok=True)
        os.makedirs(HF_CACHE_DIR, exist_ok=True)

        # Fast-path check if already fully downloaded and verified
        if not force and (Path(MODEL_DIR) / "model.safetensors.index.json").exists():
            pre_check = verify_shards(MODEL_DIR, expected_num_shards=EXPECTED_NUM_SHARDS)
            if pre_check["ok"]:
                print(
                    f"[CACHE HIT] {MODEL_DIR} already has all {EXPECTED_NUM_SHARDS} verified shards "
                    f"({pre_check['total_shard_gb']:.3f} GiB).",
                    flush=True,
                )
                inv = inventory_model(MODEL_DIR)
                print(format_inventory_summary(inv), flush=True)
                return {"cached": True, "verification": pre_check, "inventory": inv}

        print(f"[DOWNLOAD] Downloading {MODEL_ID} -> {MODEL_DIR} (CPU-only, 8 vCPU, 32GB RAM)...", flush=True)
        t0 = time.perf_counter()
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=MODEL_DIR,
            max_workers=8,
        )
        dl_s = time.perf_counter() - t0
        print(f"[DOWNLOAD] Finished in {dl_s:.1f}s. Verifying all {EXPECTED_NUM_SHARDS} shards...", flush=True)

        verification = verify_shards(
            MODEL_DIR,
            expected_num_shards=EXPECTED_NUM_SHARDS,
            check_headers=True,
        )
        if not verification["ok"]:
            raise RuntimeError(f"Shard verification FAILED: {json.dumps(verification, indent=2)}")

        inv = inventory_model(MODEL_DIR)
        print(format_inventory_summary(inv), flush=True)

        # Save inventory summary JSON to volume for quick inspection
        inv_path = Path(VOL_PATH) / "qwen38_inventory.json"
        inv_path.write_text(json.dumps(inv, indent=2), encoding="utf-8")
        VOLUME.commit()
        print(f"[COMMIT] Saved verified model & inventory to {VOL_PATH}", flush=True)

    return {
        "cached": False,
        "download_seconds": round(dl_s, 2),
        "verification": verification,
        "inventory": {k: v for k, v in inv.items() if k != "layers"},
        "spend": tracker.record,
    }


@app.function(
    image=cpu_image,
    cpu=2.0,
    memory=4096,
    timeout=120,
    volumes={VOL_PATH: VOLUME},
)
def inspect_volume() -> dict[str, Any]:
    """CPU-only helper to inspect cached shards, inventory, and cumulative spend log."""
    from modal_infra.model_loader import format_inventory_summary, inventory_model, verify_shards

    records, total_usd = read_spend_log(SPEND_LOG_PATH)
    result: dict[str, Any] = {
        "spend_records": records,
        "cumulative_usd": total_usd,
        "model_cached": (Path(MODEL_DIR) / "model.safetensors.index.json").exists(),
    }
    if result["model_cached"]:
        result["verification"] = verify_shards(MODEL_DIR, expected_num_shards=EXPECTED_NUM_SHARDS)
        inv = inventory_model(MODEL_DIR)
        print(format_inventory_summary(inv), flush=True)
        result["inventory_summary"] = {k: v for k, v in inv.items() if k != "layers"}
    if Path(GATE0_REPORT_PATH).exists():
        result["gate0_report_exists"] = True
    return result


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_gate0_baseline(
    wikitext_chunks: int = 32,
    wikitext_seq_len: int = 512,
    gsm8k_questions: int = 20,
    gsm8k_batch_size: int = 10,
    gsm8k_max_new_tokens: int = 384,
    decode_gen_tokens: int = 64,
) -> dict[str, Any]:
    """A100-80GB sanity & BF16 baseline benchmark (target <3 min, <=$0.30)."""
    import torch
    from modal_infra.eval_harness import run_full_eval
    from modal_infra.model_loader import (
        format_inventory_summary,
        inventory_model,
        load_hf_model_and_tokenizer,
        load_layer_weights,
        verify_shards,
    )

    with SpendTracker(
        task="gate0_bf16_baseline_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        env_info = _collect_env_versions()
        print("=== ENVIRONMENT ===", flush=True)
        print(json.dumps(env_info, indent=2), flush=True)

        # 1. Verify cached shards & run header inventory + test sharded layer loader
        ver = verify_shards(MODEL_DIR, expected_num_shards=EXPECTED_NUM_SHARDS, check_headers=False)
        if not ver["ok"]:
            raise RuntimeError(f"Model not properly cached at {MODEL_DIR}: {ver}")

        inv = inventory_model(MODEL_DIR)
        print("=== MODEL INVENTORY ===", flush=True)
        print(format_inventory_summary(inv), flush=True)

        # Smoke-test sharded per-layer loader on Layer 0 (DeltaNet) and Layer 3 (Full Attn)
        t_l0 = time.perf_counter()
        w_l0 = load_layer_weights(MODEL_DIR, layer_idx=0, device="cpu", linear_only=True)
        w_l3 = load_layer_weights(MODEL_DIR, layer_idx=3, device="cpu", linear_only=True)
        loader_smoke = {
            "layer_0_linear_shapes": {k: list(v.shape) for k, v in w_l0.items()},
            "layer_3_linear_shapes": {k: list(v.shape) for k, v in w_l3.items()},
            "load_2_layers_cpu_s": round(time.perf_counter() - t_l0, 3),
        }
        del w_l0, w_l3
        print("=== SHARDED LAYER LOADER SMOKE ===", flush=True)
        print(json.dumps(loader_smoke, indent=2), flush=True)

        # 2. Load full BF16 model on A100-80GB
        print(f"=== LOADING {MODEL_ID} BF16 ON A100-80GB ===", flush=True)
        model, tokenizer, load_meta = load_hf_model_and_tokenizer(
            MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        print(json.dumps(load_meta, indent=2), flush=True)

        # 3. Run BF16 baseline suite
        print("=== RUNNING BF16 BASELINE EVAL ===", flush=True)
        eval_results = run_full_eval(
            model=model,
            tokenizer=tokenizer,
            wikitext_chunks=wikitext_chunks,
            wikitext_seq_len=wikitext_seq_len,
            gsm8k_questions=gsm8k_questions,
            gsm8k_batch_size=gsm8k_batch_size,
            gsm8k_max_new_tokens=gsm8k_max_new_tokens,
            gsm8k_enable_thinking=False,
            decode_batch_sizes=(1, 4),
            decode_prompt_len=128,
            decode_gen_tokens=decode_gen_tokens,
            device="cuda",
            dataset_cache_dir=HF_CACHE_DIR,
        )

        report: dict[str, Any] = {
            "model_id": MODEL_ID,
            "env": env_info,
            "load_meta": load_meta,
            "loader_smoke": loader_smoke,
            "inventory_summary": {k: v for k, v in inv.items() if k != "layers"},
            "eval": eval_results,
        }

        Path(GATE0_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()

    # Attach spend record after tracker exits (also save updated report)
    report["spend"] = tracker.record
    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    report["cumulative_usd"] = total_usd
    Path(GATE0_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()

    print("=== GATE 0 BASELINE SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "vram_after_load": eval_results["vram_after_load"],
                "vram_peak": eval_results["vram_peak"],
                "sanity_passed": eval_results["sanity"]["passed"],
                "decode_throughput": eval_results["decode_throughput"],
                "wikitext2": eval_results["wikitext2"],
                "gsm8k": {k: v for k, v in eval_results["gsm8k"].items() if k != "samples"},
                "spend": tracker.record,
                "cumulative_usd": total_usd,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def collect_hessians_remote(
    num_wikitext: int = 32,
    num_gsm8k: int = 32,
    seq_len: int = 512,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Collect 64-layer rotated diagonal Hessians E[(H_256 x)^2] into /vol/qwen38_hessians.pt."""
    import torch
    from modal_infra.collect_hessians import collect_rotated_hessians
    from modal_infra.model_loader import load_hf_model_and_tokenizer

    with SpendTracker(
        task="gate0_collect_hessians_64l_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        print(f"=== LOADING {MODEL_ID} BF16 FOR 64-LAYER HESSIAN COLLECTION ===", flush=True)
        model, tokenizer, load_meta = load_hf_model_and_tokenizer(
            MODEL_DIR,
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )
        print(json.dumps(load_meta, indent=2), flush=True)

        _, summary = collect_rotated_hessians(
            model=model,
            tokenizer=tokenizer,
            num_wikitext=num_wikitext,
            num_gsm8k=num_gsm8k,
            seq_len=seq_len,
            batch_size=batch_size,
            device="cuda",
            dataset_cache_dir=HF_CACHE_DIR,
            save_path=HESSIANS_PATH,
            meta_path=HESSIANS_META_PATH,
        )

        # Round-trip load verification
        reloaded = torch.load(HESSIANS_PATH, map_location="cpu", weights_only=True)
        assert isinstance(reloaded, dict) and len(reloaded) == summary["num_modules"]
        for k, v in reloaded.items():
            assert v.dtype == torch.float32 and v.ndim == 1 and torch.isfinite(v).all(), k
        del reloaded

        VOLUME.commit()

    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    result = {
        "model_id": MODEL_ID,
        "load_meta": load_meta,
        "summary": summary,
        "spend": tracker.record,
        "cumulative_usd": total_usd,
    }
    Path(HESSIANS_META_PATH).write_text(json.dumps(result, indent=2), encoding="utf-8")
    VOLUME.commit()
    print("=== HESSIAN COLLECTION SUMMARY ===", flush=True)
    print(json.dumps(result, indent=2), flush=True)
    return result


@app.function(
    image=cuda_image,
    gpu="A100-80GB",
    cpu=8.0,
    memory=65536,
    timeout=600,
    volumes={VOL_PATH: VOLUME},
)
def run_int4_baseline(
    quant_type: str = "nf4",
    use_double_quant: bool = True,
    wikitext_chunks: int = 32,
    wikitext_seq_len: int = 512,
    gsm8k_questions: int = 20,
    gsm8k_batch_size: int = 10,
    gsm8k_max_new_tokens: int = 384,
    decode_gen_tokens: int = 64,
) -> dict[str, Any]:
    """Apples-to-apples 4-bit bitsandbytes NF4/FP4 baseline on A100-80GB via eval_harness.py."""
    import torch
    from modal_infra.eval_harness import run_full_eval
    from modal_infra.model_loader import load_hf_model_4bit

    with SpendTracker(
        task=f"gate0_int4_{quant_type}_baseline_a100_80gb",
        gpu="A100-80GB",
        cpu=8.0,
        memory_gb=64.0,
        commit_volume=VOLUME,
    ) as tracker:
        env_info = _collect_env_versions()
        print(f"=== LOADING {MODEL_ID} INT4 ({quant_type}) ON A100-80GB ===", flush=True)
        model, tokenizer, load_meta = load_hf_model_4bit(
            MODEL_DIR,
            quant_type=quant_type,
            compute_dtype=torch.bfloat16,
            use_double_quant=use_double_quant,
            device_map="cuda:0",
        )
        print(json.dumps(load_meta, indent=2), flush=True)

        print(f"=== RUNNING INT4 ({quant_type}) BASELINE EVAL ===", flush=True)
        eval_results = run_full_eval(
            model=model,
            tokenizer=tokenizer,
            wikitext_chunks=wikitext_chunks,
            wikitext_seq_len=wikitext_seq_len,
            gsm8k_questions=gsm8k_questions,
            gsm8k_batch_size=gsm8k_batch_size,
            gsm8k_max_new_tokens=gsm8k_max_new_tokens,
            gsm8k_enable_thinking=False,
            decode_batch_sizes=(1, 4),
            decode_prompt_len=128,
            decode_gen_tokens=decode_gen_tokens,
            device="cuda",
            dataset_cache_dir=HF_CACHE_DIR,
        )

        report: dict[str, Any] = {
            "model_id": MODEL_ID,
            "quantization": {
                "method": "bitsandbytes_4bit",
                "quant_type": quant_type,
                "compute_dtype": "bfloat16",
                "use_double_quant": use_double_quant,
            },
            "env": env_info,
            "load_meta": load_meta,
            "eval": eval_results,
        }
        Path(GATE0_INT4_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
        VOLUME.commit()

    report["spend"] = tracker.record
    _, total_usd = read_spend_log(SPEND_LOG_PATH)
    report["cumulative_usd"] = total_usd
    Path(GATE0_INT4_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")
    VOLUME.commit()

    print("=== GATE 0 INT4 BASELINE SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "quantization": report["quantization"],
                "load_meta": {
                    k: v for k, v in load_meta.items() if k != "backends"
                },
                "vram_after_load": eval_results["vram_after_load"],
                "vram_peak": eval_results["vram_peak"],
                "sanity_passed": eval_results["sanity"]["passed"],
                "decode_throughput": eval_results["decode_throughput"],
                "wikitext2": eval_results["wikitext2"],
                "gsm8k": {k: v for k, v in eval_results["gsm8k"].items() if k != "samples"},
                "spend": tracker.record,
                "cumulative_usd": total_usd,
            },
            indent=2,
        ),
        flush=True,
    )
    return report


@app.local_entrypoint()
def main(
    action: str = "inspect",
    force: bool = False,
    wikitext_chunks: int = 32,
    wikitext_seq_len: int = 512,
    gsm8k_questions: int = 20,
    gsm8k_batch_size: int = 10,
    quant_type: str = "nf4",
    hessian_wikitext: int = 32,
    hessian_gsm8k: int = 32,
    hessian_batch_size: int = 2,
) -> None:
    """CLI entrypoint for Modal infra operations:
    modal run modal_infra/modal_app.py --action download
    modal run modal_infra/modal_app.py --action gate0
    modal run modal_infra/modal_app.py --action hessians
    modal run modal_infra/modal_app.py --action int4
    modal run modal_infra/modal_app.py --action inspect
    """
    if action == "download":
        res = download_qwen38.remote(force=force)
        print(json.dumps(res, indent=2))
    elif action == "gate0":
        res = run_gate0_baseline.remote(
            wikitext_chunks=wikitext_chunks,
            wikitext_seq_len=wikitext_seq_len,
            gsm8k_questions=gsm8k_questions,
            gsm8k_batch_size=gsm8k_batch_size,
        )
        summary = {
            "env": res["env"],
            "load_meta": res["load_meta"],
            "loader_smoke": res["loader_smoke"],
            "vram_after_load": res["eval"]["vram_after_load"],
            "vram_peak": res["eval"]["vram_peak"],
            "sanity": res["eval"]["sanity"],
            "decode_throughput": res["eval"]["decode_throughput"],
            "wikitext2": res["eval"]["wikitext2"],
            "gsm8k": {k: v for k, v in res["eval"]["gsm8k"].items() if k != "samples"},
            "spend": res["spend"],
            "cumulative_usd": res["cumulative_usd"],
        }
        print(json.dumps(summary, indent=2))
    elif action == "hessians":
        res = collect_hessians_remote.remote(
            num_wikitext=hessian_wikitext,
            num_gsm8k=hessian_gsm8k,
            seq_len=wikitext_seq_len,
            batch_size=hessian_batch_size,
        )
        print(json.dumps(res, indent=2))
    elif action == "int4":
        res = run_int4_baseline.remote(
            quant_type=quant_type,
            wikitext_chunks=wikitext_chunks,
            wikitext_seq_len=wikitext_seq_len,
            gsm8k_questions=gsm8k_questions,
            gsm8k_batch_size=gsm8k_batch_size,
        )
        summary = {
            "quantization": res["quantization"],
            "load_meta": res["load_meta"],
            "vram_after_load": res["eval"]["vram_after_load"],
            "vram_peak": res["eval"]["vram_peak"],
            "sanity": res["eval"]["sanity"],
            "decode_throughput": res["eval"]["decode_throughput"],
            "wikitext2": res["eval"]["wikitext2"],
            "gsm8k": {k: v for k, v in res["eval"]["gsm8k"].items() if k != "samples"},
            "spend": res["spend"],
            "cumulative_usd": res["cumulative_usd"],
        }
        print(json.dumps(summary, indent=2))
    elif action == "inspect":
        res = inspect_volume.remote()
        print(json.dumps(res, indent=2))
    else:
        raise ValueError(
            f"Unknown action '{action}'. Use: download | gate0 | hessians | int4 | inspect"
        )
