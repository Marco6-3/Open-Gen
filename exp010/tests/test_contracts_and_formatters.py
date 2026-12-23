"""Unit tests for four-clock contracts and causal formatters A/B/C/D/D2/D2_mod/E."""

from __future__ import annotations

import random

import pytest

from exp010.contracts import NS_PER_S, Modality, SensorEvent
from exp010.formatters import ALL_REPS, format_causal_observation


def _make_sample_multirate_events(seed: int = 42) -> list[SensorEvent]:
    rng = random.Random(seed)
    events: list[SensorEvent] = []
    delay_ns = 40_000_000
    seq_map = {m: 0 for m in (Modality.FORCE, Modality.PROPRIO, Modality.POS, Modality.GRIPPER)}
    # Simulate 1.2 s of multi-rate asynchronous streams including GRIPPER (future hardware compatible)
    for ms in range(0, 1200, 10):
        t_s_ns = ms * 1_000_000
        # 100 Hz force with jitter & dropout
        if rng.random() >= 0.25:
            jit = rng.randint(0, 35) * 1_000_000
            f_val = 8.0 + (4.5 if 600 <= ms <= 680 else 0.0) + rng.gauss(0.0, 0.1)
            events.append(
                SensorEvent(
                    episode_id="ep_test",
                    modality=Modality.FORCE,
                    seq=seq_map[Modality.FORCE],
                    t_sample_ns=t_s_ns,
                    t_arrive_ns=t_s_ns + delay_ns + jit,
                    payload=(f_val, 1.2, f_val + 0.3),
                )
            )
        seq_map[Modality.FORCE] += 1

        if ms % 20 == 0 and rng.random() >= 0.20:
            jit = rng.randint(0, 30) * 1_000_000
            events.append(
                SensorEvent(
                    episode_id="ep_test",
                    modality=Modality.PROPRIO,
                    seq=seq_map[Modality.PROPRIO],
                    t_sample_ns=t_s_ns,
                    t_arrive_ns=t_s_ns + delay_ns + jit,
                    payload=tuple([0.1 * (ms / 1000.0)] * 14),
                )
            )
            seq_map[Modality.PROPRIO] += 1

        if ms % 50 == 0 and rng.random() >= 0.15:
            jit = rng.randint(0, 25) * 1_000_000
            events.append(
                SensorEvent(
                    episode_id="ep_test",
                    modality=Modality.POS,
                    seq=seq_map[Modality.POS],
                    t_sample_ns=t_s_ns,
                    t_arrive_ns=t_s_ns + delay_ns + jit,
                    payload=(0.5, 0.0, 0.15, ms / 1200.0, 8.0),
                )
            )
            seq_map[Modality.POS] += 1

        if ms % 10 == 0 and rng.random() >= 0.20:
            jit = rng.randint(0, 20) * 1_000_000
            events.append(
                SensorEvent(
                    episode_id="ep_test",
                    modality=Modality.GRIPPER,
                    seq=seq_map[Modality.GRIPPER],
                    t_sample_ns=t_s_ns,
                    t_arrive_ns=t_s_ns + delay_ns + jit,
                    payload=(0.45, 0.01, 0.02),
                )
            )
            seq_map[Modality.GRIPPER] += 1
    return events


def test_acausal_event_rejected() -> None:
    with pytest.raises(ValueError, match="Acausal"):
        SensorEvent(
            episode_id="bad",
            modality=Modality.FORCE,
            seq=0,
            t_sample_ns=100_000_000,
            t_arrive_ns=90_000_000,
            payload=(5.0,),
        )


def test_strict_causality_future_mutation_zero_diff() -> None:
    events = _make_sample_multirate_events(seed=101)
    t_dec = 900_000_000
    nom_delay = 40_000_000

    # Mutate every event with t_arrive_ns > t_dec aggressively
    mutated = []
    n_future = 0
    for ev in events:
        if ev.t_arrive_ns > t_dec:
            n_future += 1
            mutated.append(
                SensorEvent(
                    episode_id=ev.episode_id,
                    modality=ev.modality,
                    seq=ev.seq,
                    t_sample_ns=ev.t_sample_ns,
                    t_arrive_ns=ev.t_arrive_ns,
                    payload=tuple(x + 9999.0 for x in ev.payload),
                )
            )
        else:
            mutated.append(ev)
    assert n_future > 10

    for rep in ALL_REPS:
        r1 = format_causal_observation(rep, events, t_decide_ns=t_dec, nominal_delay_ns=nom_delay)
        r2 = format_causal_observation(rep, mutated, t_decide_ns=t_dec, nominal_delay_ns=nom_delay)
        assert r1["obs_tokens"] == r2["obs_tokens"], f"{rep}: future leak in obs_tokens!"
        assert r1["obs_times_ns"] == r2["obs_times_ns"], f"{rep}: future leak in obs_times_ns!"
        assert r1["pnow"] == r2["pnow"], f"{rep}: future leak in pnow!"
        assert r1["true_physical_targets"] == r2["true_physical_targets"]


def test_c_d_d2_d2mod_and_truth_target_invariants() -> None:
    events = _make_sample_multirate_events(seed=202)
    t_dec = 950_000_000
    nom_delay = 40_000_000
    t_anchor = t_dec - nom_delay

    out = {
        rep: format_causal_observation(rep, events, t_decide_ns=t_dec, nominal_delay_ns=nom_delay)
        for rep in ALL_REPS
    }

    # 1. Ground-truth physical targets MUST be 100% identical across ALL 7 representations!
    ref_truth = out["C_native_async_timestamps"]["true_physical_targets"]
    for rep in ALL_REPS:
        assert out[rep]["true_physical_targets"] == ref_truth, f"{rep} changed ground-truth targets!"

    # 2. C, D, D2, D2_mod share bit-identical tokens, modalities, valid masks, and pnow
    for rep in ("D_erased_intervals_and_age", "D2_global_latest_age_locked", "D2_mod_per_modality_age_locked"):
        assert out[rep]["obs_tokens"] == out["C_native_async_timestamps"]["obs_tokens"]
        assert out[rep]["obs_modality"] == out["C_native_async_timestamps"]["obs_modality"]
        assert out[rep]["obs_valid"] == out["C_native_async_timestamps"]["obs_valid"]
        assert out[rep]["pnow"] == out["C_native_async_timestamps"]["pnow"]

    # 3. True Exp008 D ends strictly at t_anchor (erases latest age); D2 locks global latest!
    c_ts = out["C_native_async_timestamps"]["obs_times_ns"]
    d_ts = out["D_erased_intervals_and_age"]["obs_times_ns"]
    d2_ts = out["D2_global_latest_age_locked"]["obs_times_ns"]
    d2m_ts = out["D2_mod_per_modality_age_locked"]["obs_times_ns"]
    mods = out["C_native_async_timestamps"]["obs_modality"]
    valid = out["C_native_async_timestamps"]["obs_valid"]

    assert d_ts[-1] == t_anchor
    assert d2_ts[-1] == c_ts[-1]

    # 4. D2_mod locks EACH modality's exact latest timestamp independently
    for m_id in (int(Modality.FORCE), int(Modality.PROPRIO), int(Modality.POS), int(Modality.GRIPPER)):
        idxs = [i for i, (v, m) in enumerate(zip(valid, mods)) if v and m == m_id]
        assert len(idxs) >= 2
        assert d2m_ts[idxs[-1]] == c_ts[idxs[-1]], f"D2_mod failed to lock latest of modality {m_id}"

    # 5. E strictly matches A/B padded token budget
    assert len(out["E_causal_salient_compression"]["obs_tokens"]) == len(
        out["B_window_20hz_causal_agg"]["obs_tokens"]
    )
    assert out["E_causal_salient_compression"]["stats"]["n_spikes_total"] >= 1
    assert out["E_causal_salient_compression"]["stats"]["miss_rate"] <= 0.5
    assert NS_PER_S == 1_000_000_000
