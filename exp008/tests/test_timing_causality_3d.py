"""Strict causality, invariance, and representation-structure tests for exp008.timing_3d."""

from __future__ import annotations

import numpy as np

from exp008.timing_3d import (
    AB_LIVE_CAP,
    ALL_REPS,
    C_LIVE_CAP,
    E_LIVE_CAP,
    MOD_FORCE,
    MOD_POS,
    MOD_PROPRIO,
    NS_PER_S,
    RawPacket,
    build_context_3d,
)


def _sample_stream() -> list[RawPacket]:
    pkts: list[RawPacket] = []
    # 1.0 s of 100 Hz force, 50 Hz proprio, 20 Hz pos with a sharp 13 N spike at t=0.82 s
    for k in range(100):
        t_s = k * 10_000_000
        f = 13.5 if k in (81, 82) else 8.0
        pkts.append(RawPacket(MOD_FORCE, k, t_s, t_s + 40_000_000, (f, 1.2, 8.5)))
        if k % 2 == 0:
            pkts.append(RawPacket(MOD_PROPRIO, k // 2, t_s, t_s + 40_000_000, tuple([0.1] * 14)))
        if k % 5 == 0:
            pkts.append(RawPacket(MOD_POS, k // 5, t_s, t_s + 40_000_000, (0.5, 0.0, 0.14, k / 100.0, 8.0)))
    return pkts


def test_future_packet_flip_zero_diff_all_reps() -> None:
    """Corrupting ANY packet with t_arrive_ns > t_decide_ns MUST produce 0.0 diff."""
    pkts = _sample_stream()
    t_dec = 890_000_000
    d_nom = 40_000_000

    # Corrupt future packets (t_arrive > t_dec)
    pkts_corrupt = [
        RawPacket(p.sensor, p.seq, p.t_sample_ns, p.t_arrive_ns, tuple(x + 999.0 for x in p.payload))
        if p.t_arrive_ns > t_dec
        else p
        for p in pkts
    ]
    for rep in ALL_REPS:
        t1, ts1, p1, _ = build_context_3d(rep, pkts, t_dec, d_nom)
        t2, ts2, p2, _ = build_context_3d(rep, pkts_corrupt, t_dec, d_nom)
        assert np.max(np.abs(np.array(t1) - np.array(t2))) == 0.0, rep
        assert np.max(np.abs(np.array(ts1) - np.array(ts2))) == 0.0, rep
        assert np.max(np.abs(np.array(p1) - np.array(p2))) == 0.0, rep


def test_c_d_d2_identical_tokens_and_d2_locked_latest_age() -> None:
    """C, D, and D2 must share identical tokens & pnow; D2 locks final timestamp to C."""
    pkts = _sample_stream()
    # Add realistic jitter so C timestamps are non-uniform and latest arrival lags
    jittered = [
        RawPacket(p.sensor, p.seq, p.t_sample_ns, p.t_sample_ns + (5_000_000 if p.seq % 2 == 0 else 45_000_000), p.payload)
        for p in pkts
    ]
    t_dec = 860_000_000
    d_nom = 40_000_000
    tc, tsc, pc, _ = build_context_3d("C_native_async_timestamps", jittered, t_dec, d_nom)
    td, tsd, pd, _ = build_context_3d("D_order_only_erased_intervals", jittered, t_dec, d_nom)
    td2, tsd2, pd2, _ = build_context_3d("D2_locked_latest_age_uniform_history", jittered, t_dec, d_nom)
    assert len(tc) == C_LIVE_CAP
    assert tc == td == td2
    assert pc == pd == pd2
    assert tsc != tsd
    # D2 MUST lock final packet timestamp to exact native t_sample_ns of C!
    assert abs(tsd2[-1] - tsc[-1]) == 0.0
    # Earlier timestamps differ from C (erased history intervals)
    assert not np.allclose(tsd2[:-1], tsc[:-1])


def test_e_matches_ab_token_cap_and_preserves_spike_timestamps() -> None:
    """E uses the exact token budget as A/B while capturing peak spike with native timestamp."""
    pkts = _sample_stream()
    t_dec = 890_000_000
    d_nom = 40_000_000
    ta, _, _, _ = build_context_3d("A_uniform_20hz_latest", pkts, t_dec, d_nom)
    tb, _, _, _ = build_context_3d("B_window_20hz_causal_agg", pkts, t_dec, d_nom)
    te, tse, _, estats = build_context_3d("E_causal_salient_compression_timestamps", pkts, t_dec, d_nom, tau_f_n=1.25)
    assert len(ta) == len(tb) == len(te) == AB_LIVE_CAP == E_LIVE_CAP
    assert estats["n_spikes_kept"] >= 1
    assert estats["miss_rate"] <= 0.5
    # Verify exact 13.5 N spike at 0.81 or 0.82 s was retained with native timestamp!
    spike_ts = [round(ts, 3) for row, ts in zip(te, tse) if row[20] == 1.0 and row[0] * 15.0 > 12.0]
    assert any(t in (0.81, 0.82) for t in spike_ts), spike_ts
    # A missed the spike completely (latest is 8.0 N)
    assert abs(ta[-1][0] * 15.0 - 8.0) < 1e-5
    # B captured spike in window max channel 26
    assert any(abs(row[26] * 15.0 - 13.5) < 1e-5 for row in tb)


def test_out_of_order_duplicates_blackout_coldstart_and_timeshift() -> None:
    pkts = _sample_stream()
    # Add duplicate packets (later arrival) and shuffle order
    dups = [RawPacket(p.sensor, p.seq, p.t_sample_ns, p.t_arrive_ns + 50_000_000, (999.0,)) for p in pkts[:10]]
    mixed = list(reversed(pkts + dups))
    t_dec = 890_000_000
    d_nom = 40_000_000
    for rep in ALL_REPS:
        t_clean, ts_clean, _, _ = build_context_3d(rep, pkts, t_dec, d_nom)
        t_mix, ts_mix, _, _ = build_context_3d(rep, mixed, t_dec, d_nom)
        assert t_clean == t_mix and ts_clean == ts_mix

    # Cold start at t=0 (empty arrival history) must produce valid finite padded context
    for rep in ALL_REPS:
        t0, ts0, p0, _ = build_context_3d(rep, pkts, 0, 40_000_000)
        assert np.all(np.isfinite(t0)) and np.all(np.isfinite(ts0)) and np.all(np.isfinite(p0))

    # >350 ms blackout gap
    gap_pkts = [p for p in pkts if not (450_000_000 <= p.t_sample_ns <= 820_000_000)]
    for rep in ALL_REPS:
        tg, tsg, _, _ = build_context_3d(rep, gap_pkts, t_dec, d_nom)
        assert np.all(np.isfinite(tg)) and np.all(np.isfinite(tsg))

    # +1.0 s global time shift invariance on relative timestamps & tokens
    for rep in ALL_REPS:
        t_a, ts_a, _, _ = build_context_3d(rep, pkts, t_dec, d_nom, time_shift_ns=0)
        t_b, ts_b, _, _ = build_context_3d(rep, pkts, t_dec, d_nom, time_shift_ns=NS_PER_S)
        assert t_a == t_b
        assert np.allclose(np.array(ts_b) - np.array(ts_a), 1.0, atol=1e-6)
