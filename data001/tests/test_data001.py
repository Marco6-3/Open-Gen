"""Unit tests for Data001 v1 minimal asynchronous event & evaluation platform."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from data001.demo_replay import run_data001_v1_acceptance
from data001.event_queue import AsyncEventQueue, generate_async_event_stream
from data001.schema import SamplingProfileConfig, SourceChannelConfig
from data001.splits import build_hierarchical_split_manifest, verify_no_split_leakage
from data001.trajectories import TrajectoryDiskCache, simulate_system_trajectory


def test_same_seed_replay_and_separate_device_clock() -> None:
    truth = simulate_system_trajectory(
        trajectory_id="t_demo_01",
        system_family="coupled_osc_4d",
        param_group_id="pg_01",
        params={"omega_scale": 1.0, "coupling": 0.35, "damping": 0.12},
        seed=42,
        t_end=6.0,
    )
    prof = SamplingProfileConfig(
        profile_id="test_clock_skew",
        t_horizon_s=5.5,
        channels=(
            SourceChannelConfig(
                source_id=0,
                modality="proprio",
                obs_indices=(0, 1),
                rate_hz=20.0,
                delay_dist="lognormal",
                delay_mean_s=0.015,
                delay_std_s=0.005,
                drop_prob=0.10,
                clock_offset_s=0.250,
                clock_drift_ppm=100.0,
                device_ts_jitter_s=0.002,
            ),
            SourceChannelConfig(
                source_id=1,
                modality="vision",
                obs_indices=(2, 3),
                rate_hz=5.0,
                sampling_mode="poisson",
                delay_dist="lognormal",
                delay_mean_s=0.220,
                delay_std_s=0.080,
                drop_prob=0.05,
                clock_offset_s=-0.120,
                clock_drift_ppm=-50.0,
                device_ts_jitter_s=0.004,
            ),
        ),
    )

    s1 = generate_async_event_stream(truth, prof, view_id="v1", seed=777)
    s2 = generate_async_event_stream(truth, prof, view_id="v1", seed=777)

    # Exact deterministic replay
    assert np.array_equal(s1.event_id, s2.event_id)
    assert np.array_equal(s1.t_capture, s2.t_capture)
    assert np.array_equal(s1.t_arrival, s2.t_arrival)
    assert np.array_equal(s1.t_device, s2.t_device)
    assert np.array_equal(s1.value, s2.value)
    assert np.all(s1.t_arrival >= s1.t_capture)

    # Unified t_capture is distinct from perturbed t_device (offset 250ms on source 0)
    src0 = s1.source_id == 0
    assert np.mean(np.abs(s1.t_device[src0] - s1.t_capture[src0])) > 0.20
    # Ground-truth states are NOT exposed on AsyncEventStream
    assert not hasattr(s1, "states") and not hasattr(s1, "t_grid")


def test_strict_causal_query_and_pure_reorder_set_identity() -> None:
    truth = simulate_system_trajectory(
        trajectory_id="t_demo_02",
        system_family="forced_duffing_4d",
        param_group_id="pg_02",
        params={"omega0": 1.3, "zeta": 0.15, "beta": 0.35, "amp": 0.9},
        seed=99,
        t_end=6.0,
    )
    prof = SamplingProfileConfig(
        profile_id="test_ooo",
        t_horizon_s=5.5,
        channels=(
            SourceChannelConfig(0, "fast", (0, 1), rate_hz=30.0, delay_dist="constant", delay_mean_s=0.01),
            SourceChannelConfig(1, "slow", (2, 3), rate_hz=6.0, delay_dist="lognormal", delay_mean_s=0.35, delay_std_s=0.12),
        ),
    )
    stream = generate_async_event_stream(truth, prof, view_id="v_ooo", seed=1234)
    q = AsyncEventQueue(stream)

    for t_q in (0.005, 1.5, 4.0):
        v_arr = q.query(t_q, order="arrival")
        v_cap = q.query(t_q, order="capture")

        # 1. Zero future observations (`t_arrival <= t_q`, and since `t_arrival >= t_capture`, `t_capture <= t_q`)
        if v_arr.num_events > 0:
            assert float(np.max(v_arr.t_arrival)) <= t_q + 1e-12
            assert float(np.max(v_arr.t_capture)) <= t_q + 1e-12
            # Arrival order is non-decreasing in t_arrival; capture order is non-decreasing in t_capture
            assert np.all(np.diff(v_arr.t_arrival) >= -1e-12)
            assert np.all(np.diff(v_cap.t_capture) >= -1e-12)

        # 2. Pure reordering preserves the EXACT same visible event set & payloads
        assert v_arr.num_events == v_cap.num_events
        assert np.array_equal(np.sort(v_arr.event_id), np.sort(v_cap.event_id))
        ord_a = np.argsort(v_arr.event_id)
        ord_c = np.argsort(v_cap.event_id)
        assert np.array_equal(v_arr.t_capture[ord_a], v_cap.t_capture[ord_c])
        assert np.array_equal(v_arr.value[ord_a], v_cap.value[ord_c])

    # At t_q = 0.005 (before 10ms minimum delay), stream must be strictly empty!
    assert q.query(0.005, order="arrival").num_events == 0
    stats = q.measure_stream_statistics(t_query=4.0)
    assert stats["adj_capture_inversion_rate"] > 0.05


def test_split_leakage_detector_catches_violations() -> None:
    manifest = build_hierarchical_split_manifest(master_seed=11)
    res = verify_no_split_leakage(manifest)
    assert res["leak_check_passed"] is True

    # Inject intentional cross-split trajectory leakage and verify detector rejects it
    bad_traj = dict(manifest["trajectories"][0])
    bad_traj["split"] = "val_id"
    bad_manifest = dict(manifest)
    bad_manifest["trajectories"] = list(manifest["trajectories"]) + [bad_traj]
    with pytest.raises(AssertionError, match="Cross-split trajectory_id leakage"):
        verify_no_split_leakage(bad_manifest)


def test_disk_cache_and_end_to_end_acceptance(tmp_path: Path) -> None:
    cache = TrajectoryDiskCache(tmp_path / "traj_cache")
    t1 = cache.get_or_create("tid_1", "rossler_4d", "pg_r1", {"a": 0.2, "b": 0.2, "c": 5.7}, seed=5, t_end=3.0)
    t2 = cache.get_or_create("tid_1", "rossler_4d", "pg_r1", {"a": 0.2, "b": 0.2, "c": 5.7}, seed=5, t_end=3.0)
    assert cache.misses == 1 and cache.hits == 1
    assert np.array_equal(t1.states, t2.states)

    rep = run_data001_v1_acceptance(evidence_dir=tmp_path / "ev", cache_dir=tmp_path / "acc_cache")
    assert rep["checks"]["same_seed_replay_exact"] is True
    assert rep["checks"]["no_cross_split_leakage"] is True
    assert rep["checks"]["pure_reorder_event_set_identical"] is True
    assert (tmp_path / "ev" / "data001_v1_acceptance_report.json").exists()
