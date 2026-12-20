"""exp_007_timing causality, multi-rate sampling, and physics refinement unit tests."""

from __future__ import annotations

import math
import random

import torch

from opengen_lab.async_contact_sim import (
    ALL_REPRESENTATIONS,
    SUBSTEP_DT_100HZ,
    CausalArrivalBuffer,
    ContactPulse,
    MOD_FORCE,
    MOD_POS,
    MOD_PROPRIO,
    AsyncWipeScene,
    SensorConfig,
    build_decision_context,
    delay_ms_to_steps,
    make_learned_async_decision_fn,
    run_async_episode,
    sample_sensors_at_tick,
)
from opengen_lab.gen_core import build_lab_gen_model, make_lab_gen_config
from opengen_lab.task04_contact import force_profile_demo_a


def test_delay_ms_maps_to_exact_10ms_steps() -> None:
    expected = {0: 0, 40: 4, 80: 8, 160: 16, 240: 24}
    for d_ms, steps in expected.items():
        assert delay_ms_to_steps(d_ms, dt_s=0.010) == steps
    assert delay_ms_to_steps(40, dt_s=0.010) == 4  # never rounded to 0!
    assert delay_ms_to_steps(40, dt_s=0.005) == 8


def test_strict_causal_invariance_under_future_mutation() -> None:
    """Mutating any packet with t_arrive > t_decide must yield EXACT 0.0 diff across A/B/C/D."""
    torch.manual_seed(1234)
    cfg = make_lab_gen_config("tiny", horizon=5, context_seconds=28.0)
    model = build_lab_gen_model(cfg)
    model.eval()

    scene = AsyncWipeScene(
        stiffness_k=600.0,
        z_nominal=0.0,
        curve_y_amp=0.02,
        has_recess=True,
        recess_s_start=0.40,
        recess_s_end=0.52,
        recess_depth_m=0.010,
        pulses=(ContactPulse(t_start_s=0.25, s_center=0.22, s_half_width=0.015, height_bump_m=0.008),),
    )

    for delay_ms in (40, 80, 160, 240):
        delay_s = delay_ms / 1000.0
        scfg = SensorConfig(delay_s=delay_s, force_noise_n=0.0, pos_noise_m=0.0, proprio_z_noise_m=0.0)
        buf1 = CausalArrivalBuffer()
        buf2 = CausalArrivalBuffer()
        rng1 = random.Random(77)
        rng2 = random.Random(77)
        for k in range(60):
            t_now = k * SUBSTEP_DT_100HZ
            f = 5.0 + 3.0 * math.sin(k * 0.4)
            sample_sensors_at_tick(buf1, t_now, SUBSTEP_DT_100HZ, -0.1 + 0.002 * k, 0.3, -0.01, 0.2, 0.0, f, 0.02, scfg, rng1)
            sample_sensors_at_tick(buf2, t_now, SUBSTEP_DT_100HZ, -0.1 + 0.002 * k, 0.3, -0.01, 0.2, 0.0, f, 0.02, scfg, rng2)

        t_decide = 0.35
        t_prev = 0.30
        n_mut = buf2.mutate_unarrived_after(t_decide, offset=1234.5)
        assert n_mut > 0

        demo_toks = [[0.0] * 32 for _ in range(3)]
        demo_times = [-2.0, -1.0, -0.5]
        for rep in ALL_REPRESENTATIONS:
            fn1 = make_learned_async_decision_fn(model, rep, torch.device("cpu"), flow_steps=2)
            fn2 = make_learned_async_decision_fn(model, rep, torch.device("cpu"), flow_steps=2)
            info1 = {"delay_s": delay_s, "substeps_per_dec": 5, "dt_s": SUBSTEP_DT_100HZ}
            info2 = {"delay_s": delay_s, "substeps_per_dec": 5, "dt_s": SUBSTEP_DT_100HZ}
            a1 = fn1(buf1, t_decide, t_prev, demo_toks, demo_times, info1)
            a2 = fn2(buf2, t_decide, t_prev, demo_toks, demo_times, info2)
            for s1, s2 in zip(a1, a2, strict=True):
                for v1, v2 in zip(s1, s2, strict=True):
                    assert v1 == v2, (rep, delay_ms, v1, v2)


def test_independent_rates_and_no_sample_duplication() -> None:
    """Over 1.00 s at 10 ms physics: force=100, proprio=50, pos=20, zero cross-modality copying."""
    scfg = SensorConfig(force_period_s=0.010, proprio_period_s=0.020, pos_period_s=0.050, delay_s=0.0)
    buf = CausalArrivalBuffer()
    rng = random.Random(101)
    for k in range(100):
        sample_sensors_at_tick(buf, k * 0.010, 0.010, 0.0, 0.3, -0.005, 0.2, 0.0, 4.0, 0.0, scfg, rng)
    pkts = buf.all_packets_internal()
    counts = {MOD_FORCE: 0, MOD_PROPRIO: 0, MOD_POS: 0}
    for p in pkts:
        counts[p.modality] += 1
    assert counts[MOD_FORCE] == 100
    assert counts[MOD_PROPRIO] == 50
    assert counts[MOD_POS] == 20

    # Verify C encodes strictly one modality per packet with non-present channels == 0
    toks, times, _pnow, _ages = build_decision_context(
        "C_native_async_timestamps", [], [], buf, 0.50, 0.45, 0.0
    )
    toks_d, times_d, _pnow_d, _ages_d = build_decision_context(
        "D_order_only_erased_intervals", [], [], buf, 0.50, 0.45, 0.0
    )
    assert toks == toks_d  # exact same tokens, padding, and order!
    assert times != times_d  # D erases real uneven spacing!
    active_c = [r for r in toks if r[30] == 1.0 and r[31] == 0.0]
    assert len(active_c) > 0
    for row in active_c:
        # Exactly one of force(20), proprio(21), pos(22) flag is 1.0
        assert (row[20] + row[21] + row[22]) == 1.0
        if row[20] == 1.0:
            assert row[24] == 0.0 and row[6] == 0.0
        elif row[21] == 1.0:
            assert row[26] == 0.0 and row[6] == 0.0
        elif row[22] == 1.0:
            assert row[26] == 0.0 and row[24] == 0.0
    # Verify age scalars (cols 12..14) are purged in A/B/C/D so D cannot leak true age via proprio_now
    assert _pnow[12] == 0.0 and _pnow[13] == 0.0 and _pnow[14] == 0.0
    assert _pnow == _pnow_d


def test_short_20ms_pulse_captured_by_b_and_c_missed_by_a() -> None:
    """An off-phase 20 ms force spike inside (0.10, 0.15] is missed by latest-value A
    but preserved by causal window max in B and exact-timestamp packet in C.
    """
    scfg = SensorConfig(delay_s=0.0, force_noise_n=0.0, pos_noise_m=0.0, proprio_z_noise_m=0.0)
    buf = CausalArrivalBuffer()
    rng = random.Random(7)
    for k in range(16):
        t_now = k * 0.010
        f = 12.0 if k in (11, 12) else 4.0  # 20 ms spike at t=0.11, 0.12 (decided at t=0.15!)
        sample_sensors_at_tick(buf, t_now, 0.010, -0.1, 0.3, -0.005, 0.2, 0.0, f, 0.0, scfg, rng)

    toks_a, _, _, _ = build_decision_context("A_uniform_20hz_latest", [], [], buf, 0.15, 0.10, 0.0)
    toks_b, _, _, _ = build_decision_context("B_window_20hz_causal_agg", [], [], buf, 0.15, 0.10, 0.0)
    toks_c, times_c, _, _ = build_decision_context("C_native_async_timestamps", [], [], buf, 0.15, 0.10, 0.0)

    # Latest at t=0.15 is 4.0 N -> A misses the 12.0 N pulse completely!
    assert abs(toks_a[-1][26] * 15.0 - 4.0) < 1e-6
    # B captures window max = 12.0 N in channel 8!
    assert abs(toks_b[-1][8] * 15.0 - 12.0) < 1e-6
    # C preserves the exact 12.0 N packets with exact timestamps 0.11 and 0.12!
    spike_times = [
        round(ts, 4)
        for row, ts in zip(toks_c, times_c, strict=True)
        if row[30] == 1.0 and row[31] == 0.0 and row[20] == 1.0 and row[26] * 15.0 > 10.0
    ]
    assert spike_times == [0.11, 0.12]


def test_100hz_vs_200hz_physics_dynamic_consistency() -> None:
    """Refining plant dt from 10 ms (100 Hz) to 5 ms (200 Hz) must stay dynamically consistent."""
    scene = AsyncWipeScene(
        stiffness_k=650.0,
        z_nominal=0.001,
        curve_y_amp=0.03,
        has_recess=True,
        recess_s_start=0.42,
        recess_s_end=0.54,
        recess_depth_m=0.011,
        pulses=(ContactPulse(t_start_s=0.22, s_center=0.22, s_half_width=0.025, height_bump_m=0.007),),
    )
    scfg = SensorConfig(delay_s=0.0, force_noise_n=0.0, pos_noise_m=0.0, proprio_z_noise_m=0.0)
    r100 = run_async_episode(scene, force_profile_demo_a, 450.0, scfg, random.Random(9), dt_s=0.010)
    r200 = run_async_episode(scene, force_profile_demo_a, 450.0, scfg, random.Random(9), dt_s=0.005)
    assert abs(r100["final_progress"] - r200["final_progress"]) < 0.02
    assert abs(r100["force_rmse_n"] - r200["force_rmse_n"]) < 0.35
    assert abs(r100["peak_force_n"] - r200["peak_force_n"]) < 0.60


def test_fractional_phase_and_nonharmonic_rate_no_blackout() -> None:
    """Ensure half-step phases (5 ms, 15 ms) and 75 Hz never suffer sampling blackout."""
    for phase_ms in (0.0, 5.0, 10.0, 15.0):
        scfg = SensorConfig(
            force_period_s=0.010,
            proprio_period_s=0.020,
            pos_period_s=0.050,
            force_phase_s=phase_ms / 1000.0,
            proprio_phase_s=phase_ms / 1000.0,
            pos_phase_s=phase_ms / 1000.0,
            delay_s=0.0,
        )
        buf = CausalArrivalBuffer()
        rng = random.Random(3)
        for k in range(100):
            sample_sensors_at_tick(
                buf, k * 0.010, 0.010, 0.0, 0.3, 0.0, 0.2, 0.0, 4.0, 0.0, scfg, rng, step_idx=k
            )
        pkts = buf.all_packets_internal()
        n_force = sum(1 for p in pkts if p.modality == MOD_FORCE)
        n_prop = sum(1 for p in pkts if p.modality == MOD_PROPRIO)
        n_pos = sum(1 for p in pkts if p.modality == MOD_POS)
        assert n_force >= 98, (phase_ms, n_force)
        assert n_prop >= 49, (phase_ms, n_prop)
        assert n_pos >= 19, (phase_ms, n_pos)

    scfg_75 = SensorConfig(
        force_period_s=1.0 / 75.0,
        proprio_period_s=1.0 / 37.5,
        pos_period_s=0.050,
        delay_s=0.0,
    )
    buf75 = CausalArrivalBuffer()
    rng = random.Random(4)
    for k in range(100):
        sample_sensors_at_tick(
            buf75, k * 0.010, 0.010, 0.0, 0.3, 0.0, 0.2, 0.0, 4.0, 0.0, scfg_75, rng, step_idx=k
        )
    pkts75 = buf75.all_packets_internal()
    n_f75 = sum(1 for p in pkts75 if p.modality == MOD_FORCE)
    n_p75 = sum(1 for p in pkts75 if p.modality == MOD_PROPRIO)
    assert 73 <= n_f75 <= 76, n_f75
    assert 36 <= n_p75 <= 39, n_p75


def test_matched_physical_duration_horizon() -> None:
    """With history_horizon_s=0.60, A/B/C/D keep only samples >= t_anchor - 0.60,
    maintain fixed padded lengths, and keep C/D tokens & proprio_now identical.
    """
    scfg = SensorConfig(delay_s=0.040, jitter_max_s=0.010, force_noise_n=0.0)
    buf = CausalArrivalBuffer()
    rng = random.Random(55)
    for k in range(100):
        sample_sensors_at_tick(
            buf, k * 0.010, 0.010, -0.1 + 0.002 * k, 0.3, -0.005, 0.2, 0.0, 4.0, 0.0, scfg, rng, step_idx=k
        )
    demo_toks = [[0.0] * 32 for _ in range(9)]
    demo_times = [-2.0 + 0.125 * i for i in range(9)]
    t_decide = 0.95
    t_anchor = t_decide - 0.040  # 0.91
    cutoff = t_anchor - 0.60  # 0.31
    ctxs = {
        r: build_decision_context(
            r, demo_toks, demo_times, buf, t_decide, t_decide - 0.050, 0.040, history_horizon_s=0.60
        )
        for r in ALL_REPRESENTATIONS
    }
    for r in ("A_uniform_20hz_latest", "B_window_20hz_causal_agg"):
        assert len(ctxs[r][0]) == 9 + 14  # 23
    for r in ("C_native_async_timestamps", "D_order_only_erased_intervals"):
        assert len(ctxs[r][0]) == 9 + 154  # 163
    toks_c, times_c, pnow_c, _ = ctxs["C_native_async_timestamps"]
    toks_d, times_d, pnow_d, _ = ctxs["D_order_only_erased_intervals"]
    assert toks_c == toks_d
    assert pnow_c == pnow_d
    assert times_c != times_d
    active_times_c = [
        ts for row, ts in zip(toks_c, times_c, strict=True) if row[30] == 1.0 and row[31] == 0.0
    ]
    assert len(active_times_c) > 0
    assert min(active_times_c) >= cutoff - 1e-6


def test_hz200_horizon_and_leak_free_reflex_training() -> None:
    """Verify exact 10-step horizon at 200 Hz, zero un-delayed leak into ActionExpert p_q,
    and finite nonzero gradients through model.reflex during decoupled residual training.
    """
    from scripts.run_exp007_timing import (
        _build_paired_training_pool,
        _collate_async_batch,
        _train_one_variant,
        evaluate_condition_batched,
    )

    pools_200 = _build_paired_training_pool(
        2, seed=11, dt_s=0.005, force_period_s=0.005, pulse_width_choices_ms=(10.0, 20.0)
    )
    sample_c = pools_200["C_native_async_timestamps"][0]
    assert sample_c["target"].shape == (10, 8)
    assert sample_c["fast_seq"].shape == (10, 32)
    assert sample_c["oracle_dz_seq"].shape == (10,)

    cfg_tiny = make_lab_gen_config("tiny", horizon=10, context_seconds=28.0)
    batch, delays, fast_seq_b, odz_b = _collate_async_batch(
        cfg_tiny, pools_200["C_native_async_timestamps"][:4], torch.device("cpu"), use_local_reflex_target=True
    )
    assert delays.shape == (4,)
    assert fast_seq_b.shape == (4, 10, 32)
    assert odz_b.shape == (4, 10)
    # p_q (fed directly into ActionExpert cond) MUST remain strictly causal pnow, never fast_seq!
    for i in range(4):
        expected_pnow = torch.tensor(pools_200["C_native_async_timestamps"][i]["pnow"], dtype=torch.float32)
        assert torch.allclose(batch.proprio_fast[i, 0, 0], expected_pnow, atol=1e-7)

    pools_100 = _build_paired_training_pool(
        2, seed=17, dt_s=0.010, force_period_s=0.010, history_horizon_s=0.60
    )
    model, meta = _train_one_variant(
        "C_native_async_timestamps",
        pools_100["C_native_async_timestamps"],
        device=torch.device("cpu"),
        seed=17,
        steps=2,
        batch_size=4,
        scale="tiny",
        horizon=5,
        enable_reflex_loss=True,
    )
    assert math.isfinite(meta["final_40step_mean_cfm_loss"])
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0.0 for p in model.reflex.parameters())

    rows, agg = evaluate_condition_batched(
        policy_name="C_native_async_timestamps",
        suite_name="delay_sweep",
        cond_label="delay_40ms",
        eval_seed=99,
        n_trials=2,
        sensor_cfg=SensorConfig(delay_s=0.040),
        pulse_width_ms=50.0,
        speed_scale=1.0,
        dt_s=0.010,
        model=model,
        rep="C_native_async_timestamps",
        device=torch.device("cpu"),
        use_reflex=True,
        history_horizon_s=0.60,
    )
    assert len(rows) == 2
    assert agg["reflex_calls_total"] > 0
    assert rows[0]["fast_spinal_age_ms"] == 0.0
