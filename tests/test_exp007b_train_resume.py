"""exp_007B unit tests: subprocess resume bit-exactness & explicit CUDA failure."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from opengen_lab.train_007b import compare_continuous_vs_subprocess_resume


def test_007b_cpu_subprocess_resume_exact_equivalence(tmp_path: Path) -> None:
    report = compare_continuous_vs_subprocess_resume(
        device_str="cpu",
        scale="tiny",
        horizon=4,
        seed=501,
        batch_size=2,
        total_steps=4,
        out_dir=tmp_path / "run_007b_cpu",
        run_eval=False,
        tol=1e-6,
    )
    assert report["passed"] is True
    assert report["sample_order_exact"] is True
    assert report["gripper_order_exact"] is True
    assert report["max_lr_abs_diff"] == 0.0
    assert report["max_loss_abs_diff"] == 0.0
    assert report["max_final_param_abs_diff"] == 0.0


def test_007b_cuda_flag_fails_explicitly_without_fallback() -> None:
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_007b_multitask.py"
    if not torch.cuda.is_available():
        proc = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(script), "--device", "cuda", "--steps", "2"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0
        assert "Refusing silent fallback" in (proc.stdout + proc.stderr)
    else:
        from opengen_lab.train_007b import resolve_device

        with patch.object(torch.cuda, "is_available", return_value=False):
            with pytest.raises(SystemExit):
                resolve_device("cuda")
