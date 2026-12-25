"""Unit tests for Exp013 (~2M parameter parity, Sync-ZOH causal resampling, dysts 10-family splits, and MuJoCo arm)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from exp013.dysts_bench import (
    SEEN_DYSTS_FAMILIES,
    UNSEEN_DYSTS_FAMILIES,
    DystsAsyncDataset,
    collate_dysts_batch,
    simulate_dysts_group,
)
from exp013.models import EXP013_MODELS, build_exp013_model, count_parameters


def test_exp013_models_parameter_alignment() -> None:
    """All 4 Exp013 models must lie inside 2.00M +/- 5% for dysts (3D) and MuJoCo arm (30D->16D & 17D)."""
    from exp013.mujoco_arm_env import (
        ARM_GRID_STEPS,
        ARM_SOURCE_SLICES,
        ARM_WINDOW_S,
        SENSOR_DIM,
    )

    for d_in, d_out, slices, win_s, g_steps in [
        (3, 3, None, 6.0, 120),
        (SENSOR_DIM, 16, ARM_SOURCE_SLICES, ARM_WINDOW_S, ARM_GRID_STEPS),
        (SENSOR_DIM, 17, ARM_SOURCE_SLICES, ARM_WINDOW_S, ARM_GRID_STEPS),
    ]:
        for name in EXP013_MODELS:
            mod = build_exp013_model(
                name,
                d_in=d_in,
                d_out=d_out,
                n_active_sources=3,
                source_slices=slices,
                window_s=win_s,
                grid_steps=g_steps,
            )
            n = count_parameters(mod)
            assert 1_900_000 <= n <= 2_100_000, f"{name} ({d_in}->{d_out}) has {n:,} params (outside 2.0M +/- 5%)"


def test_sync_zoh_causal_resampling_and_clock_shift_invariance() -> None:
    """Sync-ZOH must hold latest causal observation per source and be invariant to +1000s clock shift."""
    torch.manual_seed(0)
    mod = build_exp013_model("Sync-ZOH-Grid", d_in=3, d_out=3, n_active_sources=3, window_s=2.0, grid_steps=20).eval()

    times = torch.tensor([[4.2, 4.8, 5.5, 5.9]], dtype=torch.float32)
    vals = torch.randn(1, 4, 3)
    src = torch.tensor([[0, 1, 0, 2]], dtype=torch.long)
    w = torch.full((1, 4), 0.5)
    mask = torch.ones(1, 4, dtype=torch.bool)
    qt = torch.tensor([[6.0, 6.5]])

    with torch.no_grad():
        p1, _, _ = mod(times, vals, src, w, mask, qt)
        p2, _, _ = mod(times + 1000.0, vals, src, w, mask, qt + 1000.0)
    assert torch.isfinite(p1).all()
    assert (p1 - p2).abs().max().item() < 1e-4, "Sync-ZOH broke +1000s clock-shift invariance!"


def test_dysts_10_families_simulation_and_disjoint_sets() -> None:
    assert set(SEEN_DYSTS_FAMILIES).isdisjoint(set(UNSEEN_DYSTS_FAMILIES))
    t_grid, st_seen, lbl_seen = simulate_dysts_group(SEEN_DYSTS_FAMILIES, n_per_family=2, seed=10, ood_params=False)
    _, st_oodp, _ = simulate_dysts_group(SEEN_DYSTS_FAMILIES, n_per_family=2, seed=11, ood_params=True)
    _, st_unseen, lbl_unseen = simulate_dysts_group(UNSEEN_DYSTS_FAMILIES, n_per_family=2, seed=12, ood_params=False)

    assert st_seen.shape == (12, len(t_grid), 3) and np.isfinite(st_seen).all()
    assert st_oodp.shape == (12, len(t_grid), 3) and np.isfinite(st_oodp).all()
    assert st_unseen.shape == (8, len(t_grid), 3) and np.isfinite(st_unseen).all()
    assert set(lbl_seen).isdisjoint(set(lbl_unseen))

    for cond in ("S0_sync_20hz", "S1_multirate_async", "S2_async_ooo_delay", "S3_dup_burst_8x"):
        ds = DystsAsyncDataset(t_grid, st_unseen[:3], seed=99, condition=cond)
        batch = collate_dysts_batch([ds[0], ds[1]])
        assert batch["times"].dtype == torch.float32


def test_mujoco_arm_reach_push_and_grasp_expert_physics() -> None:
    pytest.importorskip("mujoco")
    from exp013.mujoco_arm_env import (
        ARM_GRID_STEPS,
        ARM_SOURCE_SLICES,
        ARM_WINDOW_S,
        EVAL_SENSOR_CONDITIONS,
        SENSOR_DIM,
        collect_expert_demonstrations,
        evaluate_closed_loop_condition,
    )

    eps_reach = collect_expert_demonstrations("reach", n_episodes=10, base_seed=501)
    reach_sr = float(np.mean([e["expert_success"] for e in eps_reach]))
    assert reach_sr >= 0.80, f"Reach expert success rate too low: {reach_sr}"

    eps_push = collect_expert_demonstrations("push", n_episodes=10, base_seed=701)
    push_sr = float(np.mean([e["expert_success"] for e in eps_push]))
    assert push_sr >= 0.70, f"Push expert success rate too low: {push_sr}"

    eps_grasp = collect_expert_demonstrations("grasp", n_episodes=10, base_seed=901)
    grasp_sr = float(np.mean([e["expert_success"] for e in eps_grasp]))
    assert grasp_sr >= 0.80, f"Grasp expert success rate too low: {grasp_sr}"

    mod = build_exp013_model(
        "MW-CTAttn",
        d_in=SENSOR_DIM,
        d_out=17,
        n_active_sources=3,
        source_slices=ARM_SOURCE_SLICES,
        window_s=ARM_WINDOW_S,
        grid_steps=ARM_GRID_STEPS,
    )
    res = evaluate_closed_loop_condition(
        mod, task="grasp", cond=EVAL_SENSOR_CONDITIONS[1], n_eval_episodes=3, eval_base_seed=1234, device=torch.device("cpu")
    )
    assert np.isfinite(res["online_state_est_nrmse"]) and 0.0 <= res["success_rate"] <= 1.0
