"""Strictly causal multi-rate observation formatters A / B / C / D / D2 / D2_mod / E.

Key upgrades over Exp008/009:
  1. Adds ``D2_mod_per_modality_age_locked`` to lock EACH modality's exact physical
     latest observation timestamp independently while erasing earlier spacing.
  2. Computes exact ground-truth physical probe targets strictly from raw causal
     ``SensorEvent`` streams BEFORE any representation-specific timestamp erasure,
     making cross-representation probing (C vs D vs B) 100% consistent.
  3. Operates natively in exact ``int64 ns`` timestamps.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from exp010.contracts import (
    NS_PER_S,
    OBS_DIM,
    Modality,
    SensorEvent,
    dedup_and_filter_causal,
)

ALL_REPS: tuple[str, ...] = (
    "A_uniform_20hz_latest",
    "B_window_20hz_causal_agg",
    "C_native_async_timestamps",
    "D_erased_intervals_and_age",
    "D2_global_latest_age_locked",
    "D2_mod_per_modality_age_locked",
    "E_causal_salient_compression",
)

AB_LIVE_CAP: int = 14
C_LIVE_CAP: int = 114
E_LIVE_CAP: int = AB_LIVE_CAP


def encode_sensor_event(ev: SensorEvent) -> list[float]:
    """Encode a ``SensorEvent`` into the unified 32-D observable token layout."""
    tok = [0.0] * OBS_DIM
    pl = ev.payload
    if ev.modality == Modality.FORCE:
        tok[0] = float(pl[0]) / 15.0 if len(pl) > 0 else 0.0
        tok[1] = float(pl[1]) / 15.0 if len(pl) > 1 else 0.0
        tok[2] = float(pl[2]) / 25.0 if len(pl) > 2 else 0.0
        tok[20] = 1.0
    elif ev.modality == Modality.PROPRIO:
        for j in range(min(7, len(pl))):
            tok[3 + j] = float(pl[j]) / 3.2
        if len(pl) >= 14:
            for j in range(min(7, len(pl) - 7)):
                tok[10 + j] = float(pl[7 + j]) / 3.0
        tok[21] = 1.0
    elif ev.modality == Modality.POS:
        for j in range(min(3, len(pl))):
            tok[17 + j] = float(pl[j])
        if len(pl) > 3:
            tok[24] = float(pl[3])
        if len(pl) > 4:
            tok[25] = float(pl[4]) / 15.0
        tok[22] = 1.0
    elif ev.modality == Modality.GRIPPER:
        # Compatible with backdrivable servo encoder + fingertip proximity/aperture logs
        tok[23] = 1.0
        if len(pl) > 0:
            tok[26] = float(pl[0])  # normalized aperture / angle
        if len(pl) > 1:
            tok[27] = float(pl[1])  # velocity or motor current
        if len(pl) > 2:
            tok[28] = float(pl[2])  # optional proximity / deflection
    elif ev.modality == Modality.RGB:
        # Compact low-dim visual embedding placeholder when vision summary tokens are streamed
        for j in range(min(8, len(pl))):
            tok[17 + j] = float(pl[j])
        tok[29] = 1.0
    tok[30] = 1.0  # live valid marker
    tok[31] = 0.0  # not padding
    return tok


def build_latest_pnow(visible: list[SensorEvent]) -> list[float]:
    """Strictly causal latest-per-modality state vector ``pnow``."""
    pnow = [0.0] * OBS_DIM
    latest: dict[Modality, SensorEvent] = {}
    for ev in visible:
        latest[ev.modality] = ev
    if Modality.FORCE in latest:
        pl = latest[Modality.FORCE].payload
        pnow[0] = float(pl[0]) / 15.0 if len(pl) > 0 else 0.0
        pnow[1] = float(pl[1]) / 15.0 if len(pl) > 1 else 0.0
        pnow[20] = 1.0
    if Modality.PROPRIO in latest:
        pl = latest[Modality.PROPRIO].payload
        for j in range(min(7, len(pl))):
            pnow[3 + j] = float(pl[j]) / 3.2
        pnow[21] = 1.0
    if Modality.POS in latest:
        pl = latest[Modality.POS].payload
        for j in range(min(3, len(pl))):
            pnow[17 + j] = float(pl[j])
        if len(pl) > 3:
            pnow[24] = float(pl[3])
        if len(pl) > 4:
            pnow[25] = float(pl[4]) / 15.0
        pnow[22] = 1.0
    if Modality.GRIPPER in latest:
        pl = latest[Modality.GRIPPER].payload
        pnow[23] = 1.0
        if len(pl) > 0:
            pnow[26] = float(pl[0])
    pnow[30] = 1.0
    return pnow


def compute_ground_truth_physical_targets(
    visible: list[SensorEvent],
    *,
    t_decide_ns: int,
    history_horizon_ns: int,
) -> dict[str, float]:
    """Compute ground-truth physical probe targets directly from causal raw events.

    Guaranteed to be 100% IDENTICAL across all representations (A/B/C/D/D2/D2_mod/E)
    for the same decision step, fixing Exp009 probe_timescales.py A4.
    """
    horizon_ms = history_horizon_ns / 1e6
    f_evs = [e for e in visible if e.modality == Modality.FORCE]
    p_evs = [e for e in visible if e.modality == Modality.PROPRIO]
    pos_evs = [e for e in visible if e.modality == Modality.POS]
    g_evs = [e for e in visible if e.modality == Modality.GRIPPER]

    true_global_age_ms = (
        (t_decide_ns - visible[-1].t_sample_ns) / 1e6 if visible else horizon_ms
    )
    true_force_age_ms = (
        (t_decide_ns - f_evs[-1].t_sample_ns) / 1e6 if f_evs else horizon_ms
    )
    true_proprio_age_ms = (
        (t_decide_ns - p_evs[-1].t_sample_ns) / 1e6 if p_evs else horizon_ms
    )
    true_pos_age_ms = (
        (t_decide_ns - pos_evs[-1].t_sample_ns) / 1e6 if pos_evs else horizon_ms
    )
    true_gripper_age_ms = (
        (t_decide_ns - g_evs[-1].t_sample_ns) / 1e6 if g_evs else horizon_ms
    )

    fast_abs_df_dt = 0.0
    fast_max_force = 0.0
    med_mean_force = 0.0
    mean_force_dt_ms = horizon_ms
    if f_evs:
        f_vals = [float(e.payload[0]) for e in f_evs]
        fast_max_force = float(max(f_vals))
        med_mean_force = float(np.mean(f_vals))
        if len(f_evs) >= 2:
            dt_last_s = max((f_evs[-1].t_sample_ns - f_evs[-2].t_sample_ns) * 1e-9, 1e-4)
            fast_abs_df_dt = float(abs(f_vals[-1] - f_vals[-2]) / dt_last_s)
            dts_ms = [
                (f_evs[i + 1].t_sample_ns - f_evs[i].t_sample_ns) / 1e6
                for i in range(len(f_evs) - 1)
            ]
            mean_force_dt_ms = float(np.mean(dts_ms))

    slow_progress = 0.0
    slow_target_force = 0.0
    if pos_evs:
        pl = pos_evs[-1].payload
        if len(pl) > 3:
            slow_progress = float(pl[3])
        if len(pl) > 4:
            slow_target_force = float(pl[4])

    cross_modal_force_minus_pos_ms = (
        (f_evs[-1].t_sample_ns - pos_evs[-1].t_sample_ns) / 1e6
        if (f_evs and pos_evs)
        else 0.0
    )

    return {
        "true_global_age_ms": float(true_global_age_ms),
        "true_force_age_ms": float(true_force_age_ms),
        "true_proprio_age_ms": float(true_proprio_age_ms),
        "true_pos_age_ms": float(true_pos_age_ms),
        "true_gripper_age_ms": float(true_gripper_age_ms),
        "cross_modal_force_minus_pos_ms": float(cross_modal_force_minus_pos_ms),
        "true_mean_force_dt_ms": float(mean_force_dt_ms),
        "true_fast_abs_dF_dt": float(fast_abs_df_dt),
        "true_fast_max_force_n": float(fast_max_force),
        "true_med_mean_force_n": float(med_mean_force),
        "true_slow_progress_s": float(slow_progress),
        "true_slow_target_force_n": float(slow_target_force),
    }


def _left_pad_int64(
    toks: list[list[float]],
    times_ns: list[int],
    true_times_ns: list[int],
    mods: list[int],
    target_len: int,
    pad_time_ns: int,
) -> tuple[list[list[float]], list[int], list[int], list[int], list[bool]]:
    if len(toks) > target_len:
        toks = toks[-target_len:]
        times_ns = times_ns[-target_len:]
        true_times_ns = true_times_ns[-target_len:]
        mods = mods[-target_len:]
    n_pad = target_len - len(toks)
    pad_tok = [0.0] * OBS_DIM
    pad_tok[31] = 1.0
    valid = [False] * n_pad + [True] * len(toks)
    toks = [list(pad_tok) for _ in range(n_pad)] + toks
    times_ns = [pad_time_ns] * n_pad + times_ns
    true_times_ns = [pad_time_ns] * n_pad + true_times_ns
    mods = [int(Modality.PAD)] * n_pad + mods
    return toks, times_ns, true_times_ns, mods, valid


def _compress_salient_events_e(
    visible: list[SensorEvent],
    *,
    cap: int = E_LIVE_CAP,
    tau_f_n: float = 1.25,
) -> tuple[list[SensorEvent], dict[str, Any]]:
    """Causal salient compression within fixed cap ``cap`` preserving native timestamps."""
    if not visible:
        return [], {
            "tau_f_n": tau_f_n,
            "n_raw_force": 0,
            "n_spikes_total": 0,
            "n_spikes_kept": 0,
            "miss_rate": 0.0,
            "worst_salience_gap_ms": 0.0,
        }
    chosen_idx: set[int] = set()
    # 1. Latest event of every present modality
    for mod in (Modality.FORCE, Modality.PROPRIO, Modality.POS, Modality.GRIPPER, Modality.RGB):
        for i in range(len(visible) - 1, -1, -1):
            if visible[i].modality == mod:
                chosen_idx.add(i)
                break
    # 2. Force spikes & |dF| transients
    f_indices = [i for i, e in enumerate(visible) if e.modality == Modality.FORCE]
    spikes: list[tuple[float, int]] = []
    if f_indices:
        vals = [float(visible[i].payload[0]) for i in f_indices]
        med_f = float(np.median(vals))
        prev_f = vals[0]
        for idx_pos, gi in enumerate(f_indices):
            cur_f = vals[idx_pos]
            score = max(abs(cur_f - prev_f), abs(cur_f - med_f))
            if score >= tau_f_n:
                spikes.append((score, gi))
            prev_f = cur_f
        spikes.sort(key=lambda x: (-x[0], -x[1]))
        for _, gi in spikes:
            if len(chosen_idx) >= cap:
                break
            chosen_idx.add(gi)
    # 3. Stratified chronological anchors
    remaining = [i for i in range(len(visible)) if i not in chosen_idx]
    slots_left = cap - len(chosen_idx)
    if slots_left > 0 and remaining:
        if len(remaining) <= slots_left:
            chosen_idx.update(remaining)
        else:
            picks = np.linspace(0, len(remaining) - 1, num=slots_left, dtype=int)
            for pi in picks:
                chosen_idx.add(remaining[int(pi)])

    sel_idx = sorted(chosen_idx)
    selected = [visible[i] for i in sel_idx]
    n_sp = len(spikes)
    n_kept = sum(1 for _, gi in spikes if gi in chosen_idx)
    miss_rate = float((n_sp - n_kept) / n_sp) if n_sp > 0 else 0.0
    worst_gap_ms = (
        float(
            max(
                (selected[k + 1].t_sample_ns - selected[k].t_sample_ns) / 1e6
                for k in range(len(selected) - 1)
            )
        )
        if len(selected) >= 2
        else 0.0
    )
    return selected, {
        "tau_f_n": tau_f_n,
        "n_raw_force": len(f_indices),
        "n_spikes_total": n_sp,
        "n_spikes_kept": n_kept,
        "miss_rate": miss_rate,
        "worst_salience_gap_ms": worst_gap_ms,
    }


def _linspace_int64(start_ns: int, end_ns: int, count: int) -> list[int]:
    if count <= 0:
        return []
    if count == 1:
        return [int(end_ns)]
    vals = [
        int(round(start_ns + (end_ns - start_ns) * (i / (count - 1))))
        for i in range(count)
    ]
    vals[0] = int(start_ns)
    vals[-1] = int(end_ns)
    return vals


def format_causal_observation(
    rep: str,
    events: list[SensorEvent],
    *,
    t_decide_ns: int,
    nominal_delay_ns: int,
    history_horizon_s: float = 0.60,
    tau_f_n: float = 1.25,
    ab_cap: int = AB_LIVE_CAP,
    c_cap: int = C_LIVE_CAP,
) -> dict[str, Any]:
    """Build strictly causal observation arrays + representation-invariant physical targets."""
    if rep not in ALL_REPS:
        raise ValueError(f"Unknown representation: {rep!r}")

    horizon_ns = int(round(history_horizon_s * NS_PER_S))
    t_anchor_ns = t_decide_ns - nominal_delay_ns
    t_cutoff_ns = t_anchor_ns - horizon_ns
    visible = dedup_and_filter_causal(
        events, t_decide_ns=t_decide_ns, t_cutoff_ns=t_cutoff_ns
    )
    pnow = build_latest_pnow(visible)
    true_targets = compute_ground_truth_physical_targets(
        visible, t_decide_ns=t_decide_ns, history_horizon_ns=horizon_ns
    )
    stats: dict[str, Any] = {"rep": rep, "n_visible_events": len(visible)}

    if rep in ("A_uniform_20hz_latest", "B_window_20hz_causal_agg"):
        tick_ns = 50_000_000
        n_ticks = min(ab_cap, int(round(history_horizon_s / 0.050)) + 1)
        toks: list[list[float]] = []
        times_ns: list[int] = []
        mods: list[int] = []
        for idx in range(n_ticks):
            t_hi = t_anchor_ns - (n_ticks - 1 - idx) * tick_ns
            t_lo = t_hi - tick_ns
            row = [0.0] * OBS_DIM
            f_up = [e for e in visible if e.modality == Modality.FORCE and e.t_sample_ns <= t_hi]
            pr_up = [e for e in visible if e.modality == Modality.PROPRIO and e.t_sample_ns <= t_hi]
            po_up = [e for e in visible if e.modality == Modality.POS and e.t_sample_ns <= t_hi]
            gr_up = [e for e in visible if e.modality == Modality.GRIPPER and e.t_sample_ns <= t_hi]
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
                if len(po_up[-1].payload) > 3:
                    row[24] = float(po_up[-1].payload[3])
                if len(po_up[-1].payload) > 4:
                    row[25] = float(po_up[-1].payload[4]) / 15.0
                row[22] = 1.0
            if gr_up:
                row[23] = 1.0
                if len(gr_up[-1].payload) > 0:
                    row[26] = float(gr_up[-1].payload[0])
            if rep == "B_window_20hz_causal_agg":
                f_win = [
                    e
                    for e in visible
                    if e.modality == Modality.FORCE and t_lo < e.t_sample_ns <= t_hi
                ]
                if f_win:
                    vals = [float(e.payload[0]) for e in f_win]
                    row[26] = max(vals) / 15.0
                    row[27] = min(vals) / 15.0
                    row[28] = float(np.mean(vals)) / 15.0
                    row[29] = (max(vals) - min(vals)) / 15.0
            row[30] = 1.0
            toks.append(row)
            times_ns.append(int(t_hi))
            mods.append(int(Modality.PROPRIO))
        toks, times_ns, true_times_ns, mods, valid = _left_pad_int64(
            toks, times_ns, list(times_ns), mods, ab_cap, t_cutoff_ns
        )
        stats["active_tokens"] = int(sum(valid))
        stats["padded_tokens"] = len(toks)
        return {
            "obs_tokens": toks,
            "obs_times_ns": times_ns,
            "true_obs_times_ns": true_times_ns,
            "obs_modality": mods,
            "obs_valid": valid,
            "pnow": pnow,
            "true_physical_targets": true_targets,
            "stats": stats,
        }

    if rep == "E_causal_salient_compression":
        selected, e_stats = _compress_salient_events_e(
            visible, cap=ab_cap, tau_f_n=tau_f_n
        )
        toks = [encode_sensor_event(e) for e in selected]
        native_ns = [int(e.t_sample_ns) for e in selected]
        mods = [int(e.modality) for e in selected]
        toks, times_ns, true_times_ns, mods, valid = _left_pad_int64(
            toks, native_ns, list(native_ns), mods, ab_cap, t_cutoff_ns
        )
        stats.update(e_stats)
        stats["active_tokens"] = int(sum(valid))
        stats["padded_tokens"] = len(toks)
        return {
            "obs_tokens": toks,
            "obs_times_ns": times_ns,
            "true_obs_times_ns": true_times_ns,
            "obs_modality": mods,
            "obs_valid": valid,
            "pnow": pnow,
            "true_physical_targets": true_targets,
            "stats": stats,
        }

    # C / D / D2 / D2_mod share IDENTICAL tokens, order, and true_obs_times_ns
    vis_cap = visible[-c_cap:]
    toks = [encode_sensor_event(e) for e in vis_cap]
    native_ns = [int(e.t_sample_ns) for e in vis_cap]
    mods = [int(e.modality) for e in vis_cap]

    if rep == "C_native_async_timestamps":
        times_ns = list(native_ns)
    elif rep == "D_erased_intervals_and_age":
        times_ns = _linspace_int64(t_cutoff_ns, t_anchor_ns, len(vis_cap))
    elif rep == "D2_global_latest_age_locked":
        if not vis_cap:
            times_ns = []
        else:
            t_last = native_ns[-1]
            t_start = min(t_cutoff_ns, t_last)
            times_ns = _linspace_int64(t_start, t_last, len(vis_cap))
    elif rep == "D2_mod_per_modality_age_locked":
        # Lock EACH modality's latest event timestamp to its exact physical t_sample_ns;
        # space each modality's earlier events uniformly over [min(t_cutoff_ns, t_last_m), t_last_m].
        times_ns = list(native_ns)
        by_mod: dict[int, list[int]] = {}
        for idx, m_id in enumerate(mods):
            by_mod.setdefault(m_id, []).append(idx)
        for m_id, idx_list in by_mod.items():
            t_last_m = native_ns[idx_list[-1]]
            t_start_m = min(t_cutoff_ns, t_last_m)
            spaced = _linspace_int64(t_start_m, t_last_m, len(idx_list))
            for pos_i, new_t in zip(idx_list, spaced):
                times_ns[pos_i] = new_t
    else:
        raise AssertionError(f"Unhandled rep: {rep}")

    toks, times_ns, true_times_ns, mods, valid = _left_pad_int64(
        toks, times_ns, native_ns, mods, c_cap, t_cutoff_ns
    )
    stats["active_tokens"] = int(sum(valid))
    stats["padded_tokens"] = len(toks)
    return {
        "obs_tokens": toks,
        "obs_times_ns": times_ns,
        "true_obs_times_ns": true_times_ns,
        "obs_modality": mods,
        "obs_valid": valid,
        "pnow": pnow,
        "true_physical_targets": true_targets,
        "stats": stats,
    }
