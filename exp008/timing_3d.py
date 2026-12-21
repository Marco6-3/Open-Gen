"""Causal observation timing representations A/B/C/D/D2/E for Open-Gen Exp008.

All representations share the exact same physical history duration (``0.60 s``) and
strict causality rule (only packets with ``t_arrive_ns <= t_decide_ns`` are visible).

Representations:
  - ``A_uniform_20hz_latest``: 20 Hz uniform grid, latest arrived packet per modality.
  - ``B_window_20hz_causal_agg``: 20 Hz causal window aggregation preserving peak force,
    ``|dF|`` transient, and impulse over ``[tick-50ms, tick]``.
  - ``C_native_async_timestamps``: All arrived packets in ``[t_anchor - 0.60s, t_decide]``
    with exact native ``t_sample_ns * 1e-9`` timestamps.
  - ``D_order_only_erased_intervals``: Identical arrived packet sequence and tokens as ``C``,
    timestamps replaced with uniform spacing over ``[t_anchor - 0.60s, t_anchor]``.
  - ``D2_locked_latest_age_uniform_history``: Identical arrived packet sequence and tokens
    as ``C`` and ``D``, locking the FINAL arrived packet's timestamp to its TRUE
    ``t_sample_ns * 1e-9`` (preserving latest-observation age) while spacing all earlier
    packets uniformly over ``[t_anchor - 0.60s, times_c[-1]]``.
  - ``E_causal_salient_compression_timestamps``: Causal event compressor capped to the
    EXACT same token budget as ``A/B`` (``K_AB`` live tokens), retaining latest-per-modality,
    peak forces, high-``|dF|`` transients above threshold ``tau_f``, and stratified anchors
    WITH exact native ``t_sample_ns * 1e-9`` timestamps. Tracks worst-case salience latency
    and spike miss rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

NS_PER_S = 1_000_000_000
OBS_DIM = 32

MOD_FORCE = 0
MOD_PROPRIO = 1
MOD_POS = 2

ALL_REPS = (
    "A_uniform_20hz_latest",
    "B_window_20hz_causal_agg",
    "C_native_async_timestamps",
    "D_order_only_erased_intervals",
    "D2_locked_latest_age_uniform_history",
    "E_causal_salient_compression_timestamps",
)

AB_LIVE_CAP = 14     # 13 ticks across 0.60 s at 20 Hz + 1 slack
C_LIVE_CAP = 114     # ~60 force (100Hz) + ~30 proprio (50Hz) + ~13 pos (20Hz) + slack
E_LIVE_CAP = AB_LIVE_CAP  # STRICTLY matched token budget to A/B!


@dataclass(frozen=True)
class RawPacket:
    sensor: int  # MOD_FORCE / MOD_PROPRIO / MOD_POS
    seq: int
    t_sample_ns: int
    t_arrive_ns: int
    payload: tuple[float, ...]
    valid: bool = True


def dedup_and_filter_causal(
    packets: list[RawPacket],
    t_decide_ns: int,
    t_cutoff_ns: int,
) -> list[RawPacket]:
    """Strictly filter ``t_arrive_ns <= t_decide_ns`` and ``t_sample_ns >= t_cutoff_ns``.

    Deduplicates duplicate ``(sensor, seq)`` transmissions (keeping earliest arrival)
    and orders deterministically by ``(t_sample_ns, sensor, seq)`` to handle out-of-order
    arrivals cleanly.
    """
    seen: dict[tuple[int, int], RawPacket] = {}
    for p in packets:
        if not p.valid:
            continue
        if p.t_arrive_ns > t_decide_ns:
            continue
        if p.t_sample_ns < t_cutoff_ns:
            continue
        key = (p.sensor, p.seq)
        prev = seen.get(key)
        if prev is None or p.t_arrive_ns < prev.t_arrive_ns:
            seen[key] = p
    ordered = sorted(seen.values(), key=lambda x: (x.t_sample_ns, x.sensor, x.seq))
    return ordered


def _encode_packet_token(p: RawPacket) -> list[float]:
    tok = [0.0] * OBS_DIM
    pl = p.payload
    if p.sensor == MOD_FORCE:
        f_n = float(pl[0]) if len(pl) > 0 else 0.0
        f_t = float(pl[1]) if len(pl) > 1 else 0.0
        w_f = float(pl[2]) if len(pl) > 2 else 0.0
        tok[0] = f_n / 15.0
        tok[1] = f_t / 15.0
        tok[2] = w_f / 25.0
        tok[20] = 1.0  # force modality one-hot
    elif p.sensor == MOD_PROPRIO:
        for j in range(min(7, len(pl))):
            tok[3 + j] = float(pl[j]) / 3.2
        if len(pl) >= 14:
            for j in range(min(7, len(pl) - 7)):
                tok[10 + j] = float(pl[7 + j]) / 3.0
        tok[21] = 1.0  # proprio modality one-hot
    elif p.sensor == MOD_POS:
        for j in range(min(3, len(pl))):
            tok[17 + j] = float(pl[j])
        if len(pl) > 3:
            tok[24] = float(pl[3])  # progress / target_x
        if len(pl) > 4:
            tok[25] = float(pl[4]) / 15.0  # target_force / target_y
        tok[22] = 1.0  # pos modality one-hot
    tok[30] = 1.0  # live valid flag
    tok[31] = 0.0  # not demo / not padding
    return tok


def _pad_context(
    toks: list[list[float]],
    times_s: list[float],
    target_len: int,
    pad_time_s: float,
) -> tuple[list[list[float]], list[float]]:
    if len(toks) > target_len:
        toks = toks[-target_len:]
        times_s = times_s[-target_len:]
    n_pad = target_len - len(toks)
    if n_pad > 0:
        pad_tok = [0.0] * OBS_DIM
        pad_tok[31] = 1.0  # explicit padding marker
        # Right-align or left-pad so latest token is always at the end
        toks = [list(pad_tok) for _ in range(n_pad)] + toks
        times_s = [pad_time_s] * n_pad + times_s
    return toks, times_s


def _build_latest_pnow(visible: list[RawPacket]) -> list[float]:
    """Build strictly causal latest-state summary vector ``pnow`` (no future leak)."""
    pnow = [0.0] * OBS_DIM
    last_f = last_p = last_pos = None
    for p in visible:
        if p.sensor == MOD_FORCE:
            last_f = p
        elif p.sensor == MOD_PROPRIO:
            last_p = p
        elif p.sensor == MOD_POS:
            last_pos = p
    if last_f is not None:
        pnow[0] = float(last_f.payload[0]) / 15.0
        pnow[1] = float(last_f.payload[1]) / 15.0 if len(last_f.payload) > 1 else 0.0
        pnow[20] = 1.0
    if last_p is not None:
        for j in range(min(7, len(last_p.payload))):
            pnow[3 + j] = float(last_p.payload[j]) / 3.2
        pnow[21] = 1.0
    if last_pos is not None:
        for j in range(min(3, len(last_pos.payload))):
            pnow[17 + j] = float(last_pos.payload[j])
        if len(last_pos.payload) > 4:
            pnow[25] = float(last_pos.payload[4]) / 15.0
        pnow[22] = 1.0
    pnow[30] = 1.0
    return pnow


def _compress_salient_events_e(
    visible: list[RawPacket],
    cap: int = E_LIVE_CAP,
    tau_f_n: float = 1.25,
) -> tuple[list[RawPacket], dict[str, Any]]:
    """Causal salient compression within token cap ``cap`` (preserving native timestamps).

    Priority:
      1. Most recent arrived packet of each modality (freshness anchor)
      2. Causal local force spikes & high-``|dF|`` transients exceeding ``tau_f_n``
      3. Stratified chronological anchors filling remaining capacity
    """
    if not visible:
        return [], {"tau_f_n": tau_f_n, "n_raw_force": 0, "n_spikes_total": 0, "n_spikes_kept": 0, "miss_rate": 0.0, "worst_salience_gap_ms": 0.0}

    chosen_idx: set[int] = set()
    # 1. Latest packet of each modality
    for mod in (MOD_FORCE, MOD_PROPRIO, MOD_POS):
        for i in range(len(visible) - 1, -1, -1):
            if visible[i].sensor == mod:
                chosen_idx.add(i)
                break

    # 2. Force spikes and high |dF| transients (scored causally against prior force)
    force_indices = [i for i, p in enumerate(visible) if p.sensor == MOD_FORCE]
    spike_candidates: list[tuple[float, int]] = []
    if force_indices:
        vals = [float(visible[i].payload[0]) for i in force_indices]
        med_f = float(np.median(vals))
        prev_f = vals[0]
        for idx_pos, g_idx in enumerate(force_indices):
            cur_f = vals[idx_pos]
            df = abs(cur_f - prev_f)
            dev = abs(cur_f - med_f)
            score = max(df, dev)
            if score >= tau_f_n:
                spike_candidates.append((score, g_idx))
            prev_f = cur_f
        spike_candidates.sort(key=lambda x: (-x[0], -x[1]))
        for _, g_idx in spike_candidates:
            if len(chosen_idx) >= cap:
                break
            chosen_idx.add(g_idx)

    # 3. Stratified anchors for remaining slots
    remaining = [i for i in range(len(visible)) if i not in chosen_idx]
    slots_left = cap - len(chosen_idx)
    if slots_left > 0 and remaining:
        if len(remaining) <= slots_left:
            chosen_idx.update(remaining)
        else:
            picks = np.linspace(0, len(remaining) - 1, num=slots_left, dtype=int)
            for p_i in picks:
                chosen_idx.add(remaining[int(p_i)])

    selected_idx = sorted(chosen_idx)
    selected = [visible[i] for i in selected_idx]

    n_spikes = len(spike_candidates)
    n_kept = sum(1 for _, gi in spike_candidates if gi in chosen_idx)
    miss_rate = float((n_spikes - n_kept) / n_spikes) if n_spikes > 0 else 0.0
    if len(selected) >= 2:
        gaps_ms = [(selected[k + 1].t_sample_ns - selected[k].t_sample_ns) / 1e6 for k in range(len(selected) - 1)]
        worst_gap_ms = float(max(gaps_ms))
    else:
        worst_gap_ms = 0.0

    stats = {
        "tau_f_n": tau_f_n,
        "n_raw_force": len(force_indices),
        "n_spikes_total": n_spikes,
        "n_spikes_kept": n_kept,
        "miss_rate": miss_rate,
        "worst_salience_gap_ms": worst_gap_ms,
    }
    return selected, stats


def build_context_3d(
    rep: str,
    packets: list[RawPacket],
    t_decide_ns: int,
    nominal_delay_ns: int,
    *,
    history_horizon_s: float = 0.60,
    tau_f_n: float = 1.25,
    time_shift_ns: int = 0,
) -> tuple[list[list[float]], list[float], list[float], dict[str, Any]]:
    """Build causal token sequence, timestamps (s), ``pnow``, and audit stats.

    Guarantees:
      - ``toks_C == toks_D == toks_D2`` and ``pnow_C == pnow_D == pnow_D2`` on identical packets!
      - ``times_D2[-1] == times_C[-1]`` (exact latest-observation age preserved in D2!).
      - ``len(toks_E) == len(toks_A) == len(toks_B)`` (equal token budget!).
      - Flipping any packet with ``t_arrive_ns > t_decide_ns`` yields ``0.0`` diff!
    """
    if rep not in ALL_REPS:
        raise ValueError(f"Unknown representation: {rep!r}")

    t_anchor_ns = t_decide_ns - nominal_delay_ns
    horizon_ns = int(round(history_horizon_s * NS_PER_S))
    t_cutoff_ns = t_anchor_ns - horizon_ns
    visible = dedup_and_filter_causal(packets, t_decide_ns=t_decide_ns, t_cutoff_ns=t_cutoff_ns)
    pnow = _build_latest_pnow(visible)

    # Shift timestamps only for explicit shift-invariance verification (relative to t_anchor)
    def _to_s(t_ns: int) -> float:
        return (t_ns + time_shift_ns) * 1e-9

    pad_t_s = _to_s(t_cutoff_ns)
    stats: dict[str, Any] = {
        "rep": rep,
        "n_visible_packets": len(visible),
        "latest_age_ms": ((t_decide_ns - visible[-1].t_sample_ns) / 1e6) if visible else history_horizon_s * 1000.0,
    }

    if rep in ("A_uniform_20hz_latest", "B_window_20hz_causal_agg"):
        tick_ns = 50_000_000  # 20 Hz
        n_ticks = min(AB_LIVE_CAP, int(round(history_horizon_s / 0.050)) + 1)
        toks: list[list[float]] = []
        times_s: list[float] = []
        for idx in range(n_ticks):
            t_hi = t_anchor_ns - (n_ticks - 1 - idx) * tick_ns
            t_lo = t_hi - tick_ns
            row = [0.0] * OBS_DIM
            # Latest arrived state up to t_hi (still strictly <= t_decide_ns)
            f_up = [p for p in visible if p.sensor == MOD_FORCE and p.t_sample_ns <= t_hi]
            pr_up = [p for p in visible if p.sensor == MOD_PROPRIO and p.t_sample_ns <= t_hi]
            po_up = [p for p in visible if p.sensor == MOD_POS and p.t_sample_ns <= t_hi]
            if f_up:
                row[0] = float(f_up[-1].payload[0]) / 15.0
                row[1] = float(f_up[-1].payload[1]) / 15.0 if len(f_up[-1].payload) > 1 else 0.0
                row[20] = 1.0
            if pr_up:
                for j in range(min(7, len(pr_up[-1].payload))):
                    row[3 + j] = float(pr_up[-1].payload[j]) / 3.2
                row[21] = 1.0
            if po_up:
                for j in range(min(3, len(po_up[-1].payload))):
                    row[17 + j] = float(po_up[-1].payload[j])
                if len(po_up[-1].payload) > 4:
                    row[25] = float(po_up[-1].payload[4]) / 15.0
                row[22] = 1.0

            if rep == "B_window_20hz_causal_agg":
                # Causal window summary over (t_lo, t_hi] preserving peak, min, |dF|, impulse
                f_win = [p for p in visible if p.sensor == MOD_FORCE and t_lo < p.t_sample_ns <= t_hi]
                if f_win:
                    vals = [float(p.payload[0]) for p in f_win]
                    row[26] = max(vals) / 15.0           # peak force
                    row[27] = min(vals) / 15.0           # min force
                    row[28] = float(np.mean(vals)) / 15.0
                    row[29] = (max(vals) - min(vals)) / 15.0  # transient swing |dF|
            row[30] = 1.0
            toks.append(row)
            times_s.append(_to_s(t_hi))
        toks, times_s = _pad_context(toks, times_s, AB_LIVE_CAP, pad_t_s)
        stats["active_tokens"] = sum(1 for r in toks if r[31] == 0.0)
        stats["padded_tokens"] = len(toks)
        return toks, times_s, pnow, stats

    if rep in ("C_native_async_timestamps", "D_order_only_erased_intervals", "D2_locked_latest_age_uniform_history"):
        vis_cap = visible[-C_LIVE_CAP:]
        toks = [_encode_packet_token(p) for p in vis_cap]
        native_times = [_to_s(p.t_sample_ns) for p in vis_cap]
        if rep == "C_native_async_timestamps":
            times_s = native_times
        elif rep == "D_order_only_erased_intervals":
            if len(vis_cap) == 1:
                times_s = [_to_s(t_anchor_ns)]
            elif len(vis_cap) > 1:
                times_s = np.linspace(_to_s(t_cutoff_ns), _to_s(t_anchor_ns), num=len(vis_cap)).tolist()
            else:
                times_s = []
        else:
            # D2: lock FINAL packet timestamp to its TRUE native t_sample_ns!
            if len(vis_cap) == 1:
                times_s = [native_times[-1]]
            elif len(vis_cap) > 1:
                t_last = native_times[-1]
                t_start = min(_to_s(t_cutoff_ns), t_last)
                times_s = np.linspace(t_start, t_last, num=len(vis_cap)).tolist()
                times_s[-1] = t_last  # exact bit preservation of latest sample time
            else:
                times_s = []
        toks, times_s = _pad_context(toks, times_s, C_LIVE_CAP, pad_t_s)
        stats["active_tokens"] = sum(1 for r in toks if r[31] == 0.0)
        stats["padded_tokens"] = len(toks)
        return toks, times_s, pnow, stats

    # E_causal_salient_compression_timestamps
    selected, e_stats = _compress_salient_events_e(visible, cap=E_LIVE_CAP, tau_f_n=tau_f_n)
    toks = [_encode_packet_token(p) for p in selected]
    times_s = [_to_s(p.t_sample_ns) for p in selected]
    toks, times_s = _pad_context(toks, times_s, E_LIVE_CAP, pad_t_s)
    stats.update(e_stats)
    stats["active_tokens"] = sum(1 for r in toks if r[31] == 0.0)
    stats["padded_tokens"] = len(toks)
    return toks, times_s, pnow, stats


def load_packets_from_npz(npz_path: str) -> tuple[list[RawPacket], dict[str, np.ndarray]]:
    """Load strictly typed ``RawPacket`` list and action arrays from a dataset .npz file."""
    d = np.load(npz_path)
    sids = d["sensor_ids"]
    seqs = d["seqs"]
    ts = d["t_sample_ns"]
    ta = d["t_arrive_ns"]
    val = d["valid"]
    pl = d["payload"]
    plen = d["payload_len"]
    pkts = [
        RawPacket(
            sensor=int(sids[i]),
            seq=int(seqs[i]),
            t_sample_ns=int(ts[i]),
            t_arrive_ns=int(ta[i]),
            payload=tuple(float(x) for x in pl[i, : int(plen[i])]),
            valid=bool(val[i]),
        )
        for i in range(len(sids))
    ]
    actions = {
        "ac_seq": d["ac_seq"],
        "ac_decide_ns": d["ac_decide_ns"],
        "ac_exec_ns": d["ac_exec_ns"],
        "ac_cmd": d["ac_cmd"],
        "ac_applied": d["ac_applied"],
    }
    return pkts, actions
