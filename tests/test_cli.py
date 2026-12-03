"""CPU tests for the entrolut CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from entrolut.cli import main


def test_cli_convert_and_info_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "hf_model"
    out = tmp_path / "elut_out"
    src.mkdir()

    gen = torch.Generator(device="cpu").manual_seed(0)
    w = torch.randn((64, 1024), generator=gen, dtype=torch.bfloat16) * 0.02
    save_file(
        {
            "model.layers.0.mlp.gate_proj.weight": w,
            "model.embed_tokens.weight": torch.randn((16, 64), generator=gen, dtype=torch.bfloat16),
            "model.layers.0.input_layernorm.weight": torch.ones((64,), dtype=torch.bfloat16),
        },
        str(src / "model.safetensors"),
    )

    rc_conv = main([
        "convert",
        str(src),
        "-o",
        str(out),
        "--p0",
        "0.86",
        "--rank",
        "8",
        "--iters",
        "1",
        "--device",
        "cpu",
    ])
    assert rc_conv == 0
    elut_file = out / "model.elut"
    assert elut_file.exists()

    rc_info_file = main(["info", str(elut_file)])
    assert rc_info_file == 0
    captured = capsys.readouterr()
    assert "model.layers.0.mlp.gate_proj" in captured.out
    assert "slab=1024" in captured.out

    rc_info_dir = main(["info", str(out)])
    assert rc_info_dir == 0
    captured_dir = capsys.readouterr()
    assert "effective_bpw=" in captured_dir.out


def test_cli_info_missing_path(tmp_path: Path) -> None:
    rc = main(["info", str(tmp_path / "does_not_exist.elut")])
    assert rc == 1
