"""Exp014 comprehensive causality, numerical hygiene, scorer scale, isolation, and checkpoint resume tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from exp014.models import (
    EXP014_ALL_MODELS,
    build_exp014_model,
    causal_float64_sync_resample,
    count_parameters,
    forward_exp014_model,
)
from exp014.scorers_and_env import (
    IsolatedKinematicModel,
    MuJoCoArmWorkcell,
    build_initial_state_manifest,
    extract_full_state_25d,
    score_episode_detailed,
)
from exp014.sensor_sim import (
    ARM_SOURCE_SLICES,
    SENSOR_DIM,
    CausalAsyncSensorQueue,
    Exp014SensorCondition,
)
from exp014.train_utils import collate_exp014_batch, train_resumable_unit


def test_all_exp014_models_parameter_matched_2m_budget() -> None:
    """Every Exp014 neural architecture must stay within 2.00M +/- 5% (1.90M - 2.10M)."""
    for arch in EXP014_ALL_MODELS:
        for d_out in (4, 16, 25, 30):
            m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=d_out, source_slices=ARM_SOURCE_SLICES)
            n_p = count_parameters(m)
            assert 1_900_000 <= n_p <= 2_100_000, f"{arch} (d_out={d_out}) has {n_p} params outside 2.00M +/- 5%"


def test_future_unarrived_and_future_captured_events_cannot_leak() -> None:
    """Unarrived events (`t_arrival > t_now`) or future captures must have strictly 0.0 effect on output."""
    torch.manual_seed(42)
    t_now = 0.50
    base_item = {
        "times": torch.tensor([0.10, 0.25, 0.40, 0.48], dtype=torch.float32),
        "arrival_times": torch.tensor([0.11, 0.26, 0.41, 0.65], dtype=torch.float32),  # index 3 arrives AFTER t_now!
        "vals": torch.randn(4, SENSOR_DIM, dtype=torch.float32),
        "source_ids": torch.tensor([0, 1, 2, 1], dtype=torch.long),
        "weights": torch.tensor([0.15, 0.25, 0.20, 0.10], dtype=torch.float32),
        "q_times": torch.tensor([t_now], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    mutated_item = {k: v.clone() for k, v in base_item.items()}
    mutated_item["vals"][3] = torch.full((SENSOR_DIM,), 999.0, dtype=torch.float32)

    b1 = collate_exp014_batch([base_item])
    b2 = collate_exp014_batch([mutated_item])

    for arch in EXP014_ALL_MODELS:
        m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).eval()
        with torch.no_grad():
            p1, _, _ = forward_exp014_model(m, b1)
            p2, _, _ = forward_exp014_model(m, b2)
        diff = float((p1 - p2).abs().max().item())
        assert diff == 0.0, f"Future arrival leakage in {arch}: max diff={diff}"


def _synthetic_arm_snapshot() -> dict[str, np.ndarray]:
    return {
        "q": np.array([0.1, -0.9, 1.4, -0.5], dtype=np.float64),
        "qvel": np.array([0.05, -0.02, 0.03, 0.01], dtype=np.float64),
        "ctrl_arm": np.array([0.1, -0.9, 1.4, -0.5], dtype=np.float64),
        "ee_pos": np.array([0.28, 0.04, 0.12], dtype=np.float64),
        "ee_vel": np.array([0.02, -0.01, 0.01], dtype=np.float64),
        "obj_pos": np.array([0.28, 0.04, 0.02], dtype=np.float64),
        "obj_vel": np.zeros(3, dtype=np.float64),
        "goal_pos": np.array([0.32, 0.08, 0.14], dtype=np.float64),
        "contact_force": np.zeros(3, dtype=np.float64),
        "grip_w": np.array([0.024], dtype=np.float64),
        "grip_vel": np.array([0.0], dtype=np.float64),
        "touch_force": np.array([0.0], dtype=np.float64),
    }


def test_queue_strictly_blocks_future_data_and_mutation() -> None:
    """Modifying future physical snapshots after `t_query` must not alter `query_window(t_query)`."""
    cond = Exp014SensorCondition("test_delay", (50.0, 20.0, 50.0), delays_mean_s=(0.01, 0.15, 0.01))
    snap0 = _synthetic_arm_snapshot()

    q_a = CausalAsyncSensorQueue(cond, seed=77)
    q_b = CausalAsyncSensorQueue(cond, seed=77)

    for k in range(40):
        t = k * 0.02
        snap_a = {key: val.copy() for key, val in snap0.items()}
        snap_b = {key: val.copy() for key, val in snap0.items()}
        if t > 0.40:
            snap_b["ee_pos"] = snap_b["ee_pos"] + 50.0
            snap_b["q"] = snap_b["q"] - 25.0
        q_a.ingest_snapshot(t, snap_a)
        q_b.ingest_snapshot(t, snap_b)

    w_a = q_a.query_window(0.40)
    w_b = q_b.query_window(0.40)
    assert np.array_equal(w_a["times"], w_b["times"])
    assert np.array_equal(w_a["vals"], w_b["vals"])
    assert np.all(w_a["arrival_times"] <= 0.40 + 1e-12)


def test_same_timestamp_permutation_and_float64_submillisecond_precision() -> None:
    """Float64 sync resampling resolves 10-microsecond order cleanly and is invariant to same-timestamp permutation."""
    # Two vision events separated by 20 microseconds (0.00002s) around t=2.0s:
    # float32 `t + 1e4` rounds both to 10002.0000000 (swallowing 20us!), whereas float64 resolves them exactly.
    times = torch.tensor([[2.00000, 2.00002]], dtype=torch.float64)
    vals = torch.zeros((1, 2, SENSOR_DIM), dtype=torch.float32)
    vals[0, 0, 14] = -5.0
    vals[0, 1, 14] = +7.0
    srcs = torch.tensor([[1, 1]], dtype=torch.long)
    mask = torch.tensor([[True, True]], dtype=torch.bool)
    t_now = torch.tensor([2.01], dtype=torch.float64)

    f_fwd = causal_float64_sync_resample(times, vals, srcs, mask, t_now, ARM_SOURCE_SLICES, grid_steps=5, window_s=0.1)
    # Reverse arrival order in buffer: float64 max(t_capture) must STILL select +7.0!
    f_rev = causal_float64_sync_resample(
        times.flip(1), vals.flip(1), srcs.flip(1), mask, t_now, ARM_SOURCE_SLICES, grid_steps=5, window_s=0.1
    )
    assert torch.allclose(f_fwd, f_rev, atol=1e-6)
    assert abs(float(f_fwd[0, -1, 15].item()) - 7.0) < 1e-5  # slot 14 payload + 1 has_m flag for source 0 = index 15

    # Exact simultaneous events across different modalities: permuting them must leave all 7 models invariant
    sim_item_1 = {
        "times": torch.tensor([0.20, 0.20, 0.20], dtype=torch.float32),
        "arrival_times": torch.tensor([0.21, 0.21, 0.21], dtype=torch.float32),
        "vals": torch.randn(3, SENSOR_DIM, dtype=torch.float32),
        "source_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        "weights": torch.tensor([0.20, 0.20, 0.20], dtype=torch.float32),
        "q_times": torch.tensor([0.25], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    perm = [2, 0, 1]
    sim_item_2 = {
        "times": sim_item_1["times"][perm],
        "arrival_times": sim_item_1["arrival_times"][perm],
        "vals": sim_item_1["vals"][perm],
        "source_ids": sim_item_1["source_ids"][perm],
        "weights": sim_item_1["weights"][perm],
        "q_times": sim_item_1["q_times"],
        "q_targets": sim_item_1["q_targets"],
    }
    b1 = collate_exp014_batch([sim_item_1])
    b2 = collate_exp014_batch([sim_item_2])
    for arch in EXP014_ALL_MODELS:
        m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).eval()
        with torch.no_grad():
            p1, _, _ = forward_exp014_model(m, b1)
            p2, _, _ = forward_exp014_model(m, b2)
        assert float((p1 - p2).abs().max().item()) < 1e-5, f"Same-timestamp permutation drift in {arch}"


def test_missing_all_vision_no_nan_and_zero_obs_at_t0_consistency() -> None:
    """Missing 100% of VISION packets produces 0 NaNs; N=0 empty stream at t=0 returns deterministic zeros."""
    no_vis_item = {
        "times": torch.tensor([0.05, 0.10, 0.15], dtype=torch.float32),
        "arrival_times": torch.tensor([0.06, 0.11, 0.16], dtype=torch.float32),
        "vals": torch.randn(3, SENSOR_DIM, dtype=torch.float32),
        "source_ids": torch.tensor([0, 2, 0], dtype=torch.long),  # zero source_id==1 packets!
        "weights": torch.tensor([0.05, 0.10, 0.05], dtype=torch.float32),
        "q_times": torch.tensor([0.20], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    empty_t0_item = {
        "times": torch.zeros(0, dtype=torch.float32),
        "arrival_times": torch.zeros(0, dtype=torch.float32),
        "vals": torch.zeros((0, SENSOR_DIM), dtype=torch.float32),
        "source_ids": torch.zeros(0, dtype=torch.long),
        "weights": torch.zeros(0, dtype=torch.float32),
        "q_times": torch.tensor([0.0], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    b_novis = collate_exp014_batch([no_vis_item])
    b_empty = collate_exp014_batch([empty_t0_item])
    b_mixed = collate_exp014_batch([no_vis_item, empty_t0_item])

    for arch in EXP014_ALL_MODELS:
        m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).eval()
        with torch.no_grad():
            p_nv, _, _ = forward_exp014_model(m, b_novis)
            p_em, _, _ = forward_exp014_model(m, b_empty)
            p_mx, _, _ = forward_exp014_model(m, b_mixed)
        assert torch.isfinite(p_nv).all(), f"{arch} produced NaN when VISION missing"
        assert torch.all(p_em == 0.0), f"{arch} failed deterministic zero fallback at N=0"
        assert torch.all(p_mx[1] == 0.0), f"{arch} failed deterministic zero fallback in mixed batch"
        # Batch-size invariance check: sample 0 in B=1 vs B=2 with padding must match
        assert float((p_nv[0] - p_mx[0]).abs().max().item()) < 1e-5, f"Batch-size variance in {arch}"


def test_window_truncation_rare_modality_protection() -> None:
    """When high-rate Proprio/Wrist flood >108 events, `protect_rare_sources=True` preserves rare Vision events."""
    flood_cond = Exp014SensorCondition("flood", rates_hz=(250.0, 4.0, 250.0), sampling_mode="periodic_exact")
    snap = _synthetic_arm_snapshot()

    q_unprotected = CausalAsyncSensorQueue(flood_cond, seed=11, max_events=108, protect_rare_sources=False)
    q_protected = CausalAsyncSensorQueue(flood_cond, seed=11, max_events=108, protect_rare_sources=True)
    for step in range(320):  # 0.64s at 500Hz -> ~300 fast events vs ~2 vision events
        t = step * 0.002
        q_unprotected.ingest_snapshot(t, snap)
        q_protected.ingest_snapshot(t, snap)

    # Hold out new vision after t=0.10s while fast streams continue flooding 120+ events
    for step in range(320, 500):
        t = step * 0.002
        # Only fast streams fire if vision interval hasn't elapsed
        q_unprotected.next_sample_t[1] = 99.0
        q_protected.next_sample_t[1] = 99.0
        q_unprotected.ingest_snapshot(t, snap)
        q_protected.ingest_snapshot(t, snap)

    w_unp = q_unprotected.query_window(0.85)
    w_pro = q_protected.query_window(0.85)
    assert int(np.sum(w_unp["source_ids"] == 1)) == 0  # Unprotected tail-108 wipes out older vision packet!
    assert int(np.sum(w_pro["source_ids"] == 1)) >= 1  # Protected truncation retains latest vision packet!


def test_isolated_kinematic_controller_cannot_read_live_mujoco_state() -> None:
    """Mutating live `env.data` to garbage values must have strictly 0.0 effect on `IsolatedKinematicModel`."""
    pytest.importorskip("mujoco")
    env = MuJoCoArmWorkcell("grasp")
    snap = env.reset_episode(98000)
    s25 = extract_full_state_25d(snap)
    iso = IsolatedKinematicModel("grasp")
    act_before = iso.control_from_estimated_state(s25)

    # Corrupt every state array in live `env.data`
    env.data.qpos[:] = -99.0
    env.data.qvel[:] = 777.0
    env.mujoco.mj_forward(env.model, env.data)

    act_after = iso.control_from_estimated_state(s25)
    assert np.array_equal(act_before, act_after)
    assert act_before.shape == (5,)
    assert np.all(np.isfinite(act_before))


def test_dual_reach_scorer_catches_late_transient_pass_through() -> None:
    """A trajectory that enters goal only in the final 30ms passes `sr_legacy` but fails `sr_corrected` (300ms)."""
    snaps = []
    goal = np.array([0.30, 0.0, 0.15], dtype=np.float64)
    for i in range(300):
        # Far away (10cm error) for first 280 substeps, enters goal (1cm error) only in final 20 substeps (40ms)
        dist = 0.10 if i < 280 else 0.01
        snaps.append(
            {
                "ee_pos": goal + np.array([dist, 0.0, 0.0]),
                "ee_vel": np.array([0.02, 0.0, 0.0]),
                "goal_pos": goal,
            }
        )
    sc = score_episode_detailed("reach", snaps, dt_sim=0.002)
    assert sc["sr_legacy"] is True
    assert sc["sr_corrected"] is False


def test_resumable_trainer_exact_mid_run_checkpoint_recovery(tmp_path: Path) -> None:
    """Interrupting after epoch 1 and resuming to epoch 2 recovers optimizer/scheduler/step state cleanly."""
    items = []
    for i in range(12):
        items.append(
            {
                "times": torch.linspace(0.0, 0.4, 8, dtype=torch.float32),
                "arrival_times": torch.linspace(0.01, 0.41, 8, dtype=torch.float32),
                "vals": torch.randn(8, SENSOR_DIM, dtype=torch.float32),
                "source_ids": torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long),
                "weights": torch.full((8,), 0.05, dtype=torch.float32),
                "q_times": torch.tensor([0.42], dtype=torch.float32),
                "q_targets": torch.randn(1, 4, dtype=torch.float32),
            }
        )

    class _MiniDS(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(items)

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return items[idx]

    ds = _MiniDS()
    cfg = {"test": "resume_v1", "arch": "Concat-MLP"}

    # Stage 1: train 2 epochs (writes ckpt_latest_a.pt at ep=1)
    torch.manual_seed(101)
    m1 = build_exp014_model("Concat-MLP", d_in=SENSOR_DIM, d_out=4)
    res1 = train_resumable_unit(
        model=m1,
        train_ds=ds,
        val_ds=ds,
        ckpt_dir=tmp_path / "run_resume",
        device=torch.device("cpu"),
        seed=101,
        epochs=2,
        batch_size=4,
        lr=1e-3,
        weight_decay=1e-4,
        loss_fn=F.mse_loss,
        config_meta=cfg,
        git_commit="test_sha",
        val_every_epochs=1,
        resume=True,
    )
    assert res1["total_steps"] == 6

    # Simulate interruption before completion marker by deleting train_complete.json and extending to 4 epochs
    (tmp_path / "run_resume" / "train_complete.json").unlink()
    m2 = build_exp014_model("Concat-MLP", d_in=SENSOR_DIM, d_out=4)
    res2 = train_resumable_unit(
        model=m2,
        train_ds=ds,
        val_ds=ds,
        ckpt_dir=tmp_path / "run_resume",
        device=torch.device("cpu"),
        seed=101,
        epochs=4,
        batch_size=4,
        lr=1e-3,
        weight_decay=1e-4,
        loss_fn=F.mse_loss,
        config_meta=cfg,
        git_commit="test_sha",
        val_every_epochs=1,
        resume=True,
    )
    assert res2["resumed_mid_run"] is True
    assert res2["total_steps"] == 12


def test_initial_state_manifests_strictly_disjoint() -> None:
    for task in ("reach", "push", "grasp"):
        tr = set(build_initial_state_manifest(task, "train"))
        va = set(build_initial_state_manifest(task, "val"))
        te = set(build_initial_state_manifest(task, "test_paired"))
        lg = set(build_initial_state_manifest(task, "legacy_exp013_eval"))
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
        assert te.isdisjoint(lg)
