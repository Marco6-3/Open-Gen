"""Unit tests for Exp011 Part 2 (MVE-3, MVE-4, MVE-5, MVE-1B, H7 Hybrid-S5-Attn)."""

from __future__ import annotations

import torch

from exp011_mve.models import count_parameters
from exp011_mve.part2_datasets import MVE3Dataset, MVE4Dataset, MVE5Dataset
from exp011_mve.part2_models import build_part2_model


def test_part2_models_parameter_alignment() -> None:
    for name in ["Hybrid-S5-Attn", "Hybrid-T2V-MW-CTAttn", "S5-VarDt-Stream", "Mamba-Dt-Stream", "Trans-CTRoPE-DualTime", "MW-CTAttn-DualTime"]:
        mod = build_part2_model(name, d_in=4, d_out=4, num_sources=8)
        n = count_parameters(mod)
        assert 1_900_000 <= n <= 2_100_000, f"{name} has {n:,} params (outside 2.0M +/- 5%)"


def test_part2_datasets_and_forward() -> None:
    ds3 = MVE3Dataset(4, seed=1, p_ooo=0.3, dual_time=True)
    assert len(ds3) == 4 and ds3[0]["vals"].shape[-1] == 5
    for lvl in ["L1", "L2", "L3", "L4"]:
        ds4 = MVE4Dataset(3, seed=2, level=lvl, horizon_ratio=1.0)
        assert len(ds4) == 3
    ds5 = MVE5Dataset(4, seed=3, ood=True, k_context=16)
    assert len(ds5) == 4 and ds5.thetas.shape == (4, 4)

    times = torch.sort(torch.rand(2, 16) * 10.0, dim=1).values
    vals = torch.randn(2, 16, 4)
    src = torch.zeros(2, 16, dtype=torch.long)
    w = torch.full((2, 16), 0.6)
    mask = torch.ones(2, 16, dtype=torch.bool)
    qt = torch.tensor([[3.0, 8.0], [4.0, 9.0]])
    for name in ["Hybrid-S5-Attn", "Hybrid-T2V-MW-CTAttn", "S5-VarDt-Stream", "Mamba-Dt-Stream"]:
        mod = build_part2_model(name, d_in=4, d_out=4, num_sources=4)
        pred, hq, _ = mod(times, vals, src, w, mask, qt)
        assert pred.shape == (2, 2, 4) and torch.isfinite(pred).all()
        pred.pow(2).mean().backward()
