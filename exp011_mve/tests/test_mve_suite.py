"""Unit tests for Exp011 MVE-1, MVE-2, MVE-6 suite (CPU fast verification)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp011_mve.datasets import (
    MVE1Dataset,
    MVE2Dataset,
    MVE6Dataset,
    collate_async_batch,
    compute_local_measure_dt,
    sample_hawkes_times,
)
from exp011_mve.metrics import linear_cka, nrmse, two_way_anova
from exp011_mve.models import ALL_MODELS, build_model, count_parameters
from exp011_mve.runner import train_model


def test_all_models_parameter_alignment() -> None:
    """Every registered model must sit within 2.0M +/- 5% (1.90M - 2.10M)."""
    for name in ALL_MODELS:
        mod = build_model(name, d_in=4, d_out=4, num_sources=16)
        n = count_parameters(mod)
        assert 1_900_000 <= n <= 2_100_000, f"{name} has {n:,} params (outside 2.0M +/- 5%)"


def test_ctrope_and_mw_time_translation_invariance() -> None:
    """CT-RoPE and MW-CTAttn must be invariant under global clock shift t -> t + 1000s."""
    torch.manual_seed(0)
    for name in ["Trans-CTRoPE", "MW-CTAttn"]:
        mod = build_model(name, d_in=4, d_out=4, num_sources=4).eval()
        times = torch.linspace(0.0, 10.0, 24).unsqueeze(0)
        vals = torch.randn(1, 24, 4)
        src = torch.zeros(1, 24, dtype=torch.long)
        w = torch.full((1, 24), 10.0 / 24.0)
        mask = torch.ones(1, 24, dtype=torch.bool)
        qt = torch.tensor([[2.5, 7.5, 10.5]])

        with torch.no_grad():
            p1, _, _ = mod(times, vals, src, w, mask, qt)
            p2, _, _ = mod(times + 1000.0, vals, src, w, mask, qt + 1000.0)
        max_diff = (p1 - p2).abs().max().item()
        assert max_diff < 1e-3, f"{name} broke translation invariance: max_diff={max_diff}"


def test_all_models_forward_backward_finite() -> None:
    """All 10 models must run forward + backward cleanly with finite gradients."""
    torch.manual_seed(1)
    times = torch.sort(torch.rand(2, 20) * 10.0, dim=1).values
    vals = torch.randn(2, 20, 4)
    src = torch.randint(0, 4, (2, 20))
    w = torch.full((2, 20), 0.5)
    mask = torch.ones(2, 20, dtype=torch.bool)
    mask[0, -3:] = False
    qt = torch.tensor([[3.0, 6.0, 10.5], [2.0, 8.0, 10.8]])

    for name in ALL_MODELS:
        mod = build_model(name, d_in=4, d_out=4, num_sources=8)
        pred, hq, _ = mod(times, vals, src, w, mask, qt, return_attn=True)
        assert pred.shape == (2, 3, 4), f"{name} bad pred shape {pred.shape}"
        assert torch.isfinite(pred).all(), f"{name} non-finite pred"
        assert torch.isfinite(hq).all(), f"{name} non-finite hq"
        loss = pred.pow(2).mean()
        loss.backward()
        grad_ok = any(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters())
        assert grad_ok, f"{name} had no finite gradients"


def test_hawkes_and_measure_weights() -> None:
    rng = np.random.default_rng(7)
    counts = [len(sample_hawkes_times(rng, 10.0, mean_rate_hz=10.0, eta=0.5, max_len=512)) for _ in range(80)]
    mean_c = float(np.mean(counts))
    assert 60.0 < mean_c < 140.0, f"Hawkes mean count unexpected: {mean_c}"

    ts = np.array([0.0, 2.0, 5.0, 10.0])
    src = np.zeros(4, dtype=np.int64)
    w = compute_local_measure_dt(ts, src, t_end=10.0)
    assert np.isclose(w.sum(), 10.0, atol=1e-6)


def test_datasets_and_checkpoint_resume(tmp_path) -> None:
    ds1 = MVE1Dataset(8, seed=1, mode="train_nominal", max_len=64, paired_view=True)
    ldr = DataLoader(ds1, batch_size=4, collate_fn=collate_async_batch)
    batch = next(iter(ldr))
    assert batch["times"].dtype == torch.float32
    assert "pair_times" in batch

    mod = build_model("MW-CTAttn", d_in=4, d_out=4, num_sources=4)
    ckpt_dir = tmp_path / "ckpt"
    r1 = train_model(mod, ldr, ldr, torch.device("cpu"), ckpt_dir, epochs=1, lr=1e-3, resume=True)
    r2 = train_model(mod, ldr, ldr, torch.device("cpu"), ckpt_dir, epochs=2, lr=1e-3, resume=True)
    assert r2["total_steps"] > r1["total_steps"]
    assert (ckpt_dir / "ckpt_latest.pt").exists()

    ds2 = MVE2Dataset(4, seed=2, num_sources=4, redundancy_rho=0.80, max_len=128)
    assert len(ds2) == 4
    ds6 = MVE6Dataset(4, seed=3, regime="ood_test", max_len=128)
    assert len(ds6) == 4


def test_metrics_and_anova() -> None:
    x = np.random.default_rng(0).standard_normal((32, 16))
    assert linear_cka(x, x) > 0.999
    assert nrmse(x, x) < 1e-6
    recs = [
        {"arch": a, "train_strategy": b, "ood_nrmse": (0.1 if b == "T3" else 0.5) + (0.01 if a == "A" else 0.02) + 0.001 * s}
        for a in ["A", "B"]
        for b in ["T0", "T3"]
        for s in range(3)
    ]
    res = two_way_anova(recs)
    assert res["eta2_train"] > 0.9
