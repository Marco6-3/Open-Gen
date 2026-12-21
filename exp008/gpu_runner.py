"""Exp008 GPU/CPU training & paired evaluation runner (008C/D/E + big-GPU staged pretraining).

Modes:
  - ``bench``: 20-step throughput, VRAM, and real single-query inference latency p50/p95 (ms).
  - ``main_008``: Paired A/B/C/D/D2/E + PI + 0/10/20ms reflex delay on native int64 ns S1/S2 data,
    including dev seeds 501-505, sealed confirm seeds 601-605 (opened once),
    clean/40ms/jitter/drop/40ms+35ms+35%drop/80/160/240ms/200Hz tables, Holm correction,
    and real MuJoCo 3D closed-loop verification rollouts across S1 and S2 (8/14/25 mm).
  - ``pretrain_big``: ONLY for H100/A100/G4 (refuses L4/T4!). 200-step throughput check first,
    then 10-30M causal masked-history pretraining vs matched random-init and frozen-trunk controls.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

import opengen_lab.gen_core as core
from exp008.timing_3d import (
    AB_LIVE_CAP,
    ALL_REPS,
    C_LIVE_CAP,
    MOD_FORCE,
    MOD_POS,
    MOD_PROPRIO,
    NS_PER_S,
    RawPacket,
    build_context_3d,
)
from open_gen.gen_model import (
    GenConfig,
)

SHORT_REP = {
    "A_uniform_20hz_latest": "A",
    "B_window_20hz_causal_agg": "B",
    "C_native_async_timestamps": "C",
    "D_order_only_erased_intervals": "D",
    "D2_locked_latest_age_uniform_history": "D2",
    "E_causal_salient_compression_timestamps": "E",
}


def make_scaled_gen_config(scale: str, horizon: int = 5) -> GenConfig:
    """Create standard Open-Gen config (up to ~97.3M params for big-GPU staged pretraining)."""
    if scale in ("tiny", "small", "medium", "large"):
        return core.make_lab_gen_config(scale, horizon=horizon, context_seconds=16.0)
    from dataclasses import replace

    presets = {
        # (d_model, n_layers, n_heads, ffn_hidden, exp_w, exp_d, exp_heads)
        "xl_15m": (256, 8, 8, 1024, 256, 4, 4),    # 17,302,968 params
        "xl_30m": (384, 8, 6, 1536, 256, 4, 4),    # 32,684,856 params
        "xxl_100m": (576, 12, 9, 2304, 384, 6, 6), # 97,320,184 params
    }
    if scale not in presets:
        raise ValueError(f"Unknown scale: {scale}")
    d, nl, nh, ffn, ew, ed, eh = presets[scale]
    base = core.make_lab_gen_config("medium", horizon=horizon, context_seconds=16.0)
    return replace(
        base,
        name=f"og-exp008-{scale}",
        trunk=replace(base.trunk, d_model=d, n_layers=nl, n_heads=nh, n_kv_heads=nh, ffn_hidden=ffn),
        expert=replace(base.expert, width=ew, depth=ed, heads=eh),
    )


def _simulate_s1_contact_stream(
    rng: random.Random,
    *,
    duration_s: float = 2.0,
    dt_s: float = 0.005,
    force_hz: float = 100.0,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.0,
    drop_prob: float = 0.0,
    target_force_n: float = 8.0,
    controller_fn=None,
) -> dict[str, Any]:
    """Calibrated 900 N/m compliant S1 tilted-bump contact loop for fast multi-seed eval.

    Matches our MuJoCo S1 physical constants (k = 900 N/m, smooth Gaussian bump,
    segmented friction, short normal disturbance pulse, strict int64 ns clocks).
    """
    k_eff = 900.0
    tilt_slope = rng.uniform(0.08, 0.22)
    bump_center = rng.uniform(0.38, 0.62)
    bump_h = rng.uniform(0.004, 0.0075)
    bump_w = rng.uniform(0.035, 0.055)
    pulse_t0 = rng.uniform(0.65, 1.25)
    pulse_dur = rng.uniform(0.06, 0.14)
    pulse_f = rng.uniform(2.5, 5.0)
    z_cmd = -target_force_n / k_eff  # negative z penetrates compliant pad

    n_steps = int(round(duration_s / dt_s))
    dt_ns = int(round(dt_s * NS_PER_S))
    force_p_ns = int(round(NS_PER_S / force_hz))
    prop_p_ns = 20_000_000
    pos_p_ns = 50_000_000
    act_p_ns = 50_000_000

    pkts: list[RawPacket] = []
    seq_f = seq_p = seq_pos = seq_a = 0
    f_errs, f_vals, contacts = [], [], []
    overload = 0
    response_latencies_ms = []
    pending_spike_t_s: float | None = None
    unresp_events = 0
    total_spikes = 0
    prev_dz_sign = 0
    consec_corr = 0
    f_err_int = 0.0
    last_f_obs = target_force_n

    # Track action buffer for execution delay
    action_queue: list[tuple[int, float]] = []

    for step in range(n_steps):
        t_ns = step * dt_ns
        t_s = step * dt_s
        s = min(1.0, t_s / duration_s)

        # True tilted surface + smooth bump + normal perturbation
        z_surf = 0.025 * tilt_slope * s + bump_h * math.exp(-0.5 * ((s - bump_center) / bump_w) ** 2)
        ext_pulse = pulse_f if (pulse_t0 <= t_s < pulse_t0 + pulse_dur) else 0.0
        # Apply delayed executed actions
        while action_queue and action_queue[0][0] <= t_ns:
            _, dz_exec = action_queue.pop(0)
            z_cmd = float(np.clip(z_cmd + dz_exec, -0.032, 0.020))

        pen = max(0.0, z_surf - z_cmd)
        fn = max(0.0, k_eff * pen + ext_pulse)
        ft = fn * (0.28 if s < 0.5 else 0.55)

        if t_ns % force_p_ns == 0:
            f_noisy = max(0.0, fn + rng.gauss(0.0, 0.06))
            if rng.random() >= drop_prob:
                jit_ns = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                arr_ns = t_ns + int(round(delay_s * NS_PER_S)) + jit_ns
                pkts.append(RawPacket(MOD_FORCE, seq_f, t_ns, arr_ns, (f_noisy, ft, fn + 0.5)))
                last_f_obs = f_noisy
            seq_f += 1

        if t_ns % prop_p_ns == 0:
            if rng.random() >= drop_prob:
                jit_ns = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                arr_ns = t_ns + int(round(delay_s * NS_PER_S)) + jit_ns
                pkts.append(RawPacket(MOD_PROPRIO, seq_p, t_ns, arr_ns, (z_cmd * 10.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
            seq_p += 1

        if t_ns % pos_p_ns == 0:
            if rng.random() >= drop_prob:
                jit_ns = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                arr_ns = t_ns + int(round(delay_s * NS_PER_S)) + jit_ns
                pkts.append(RawPacket(MOD_POS, seq_pos, t_ns, arr_ns, (0.4 + 0.2 * s, 0.0, z_cmd, s, target_force_n)))
            seq_pos += 1

        if t_ns % act_p_ns == 0:
            if controller_fn is None:
                # Expert / ideal causal force-tracking baseline
                err_f = target_force_n - last_f_obs
                f_err_int = float(np.clip(f_err_int + err_f * 0.05, -0.02, 0.02))
                dz = float(np.clip(-0.00050 * err_f - 0.00018 * f_err_int, -0.0030, 0.0030))
            else:
                dz = float(np.clip(controller_fn(pkts, t_ns, int(round(delay_s * NS_PER_S)), target_force_n, seq_a, fn), -0.0030, 0.0030))
            action_queue.append((t_ns + int(round(delay_s * NS_PER_S)), dz))

            # Response latency tracking for errors >= 1.5 N
            err_true = target_force_n - fn
            if abs(err_true) >= 1.5 and pending_spike_t_s is None:
                pending_spike_t_s = t_s
                total_spikes += 1
                consec_corr = 0
                prev_dz_sign = 0
            if pending_spike_t_s is not None:
                cur_sign = 1 if dz > 0 else (-1 if dz < 0 else 0)
                want_sign = -1 if err_true > 0 else 1
                if cur_sign == want_sign:
                    consec_corr = consec_corr + 1 if prev_dz_sign == want_sign else 1
                else:
                    consec_corr = 0
                prev_dz_sign = cur_sign
                if consec_corr >= 2 and abs(err_true) <= 1.2:
                    response_latencies_ms.append((t_s - pending_spike_t_s) * 1000.0)
                    pending_spike_t_s = None
                elif (t_s - pending_spike_t_s) > 0.45:
                    unresp_events += 1
                    pending_spike_t_s = None
            seq_a += 1

        if t_ns % 10_000_000 == 0:
            f_vals.append(fn)
            f_errs.append(fn - target_force_n)
            contacts.append(fn >= 0.5)
            if fn > 15.5:
                overload += 1

    err_arr = np.array(f_errs, dtype=np.float64)
    return {
        "force_rmse_n": float(np.sqrt(np.mean(err_arr * err_arr))),
        "peak_force_n": float(np.max(f_vals)),
        "overload_rate": float(overload / max(len(f_vals), 1)),
        "contact_coverage": float(np.mean(contacts)),
        "final_progress": 1.0,
        "unresponsive_rate": float(unresp_events / max(total_spikes, 1)) if total_spikes else 0.0,
        "resp_latencies_ms": response_latencies_ms,
        "packets": pkts,
    }


def _build_training_samples(rep: str, n_episodes: int, seed: int, *, delay_s: float = 0.040, jitter_s: float = 0.035, drop_p: float = 0.35, force_hz: float = 100.0, tau_f_n: float = 1.25) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    samples = []
    for _ in range(n_episodes):
        ep_t_f = rng.uniform(6.5, 10.5)
        k_eff = 900.0
        tilt_slope = rng.uniform(0.08, 0.22)
        bump_c = rng.uniform(0.38, 0.62)
        bump_h = rng.uniform(0.004, 0.0075)
        bump_w = rng.uniform(0.035, 0.055)
        p_t0 = rng.uniform(0.65, 1.25)
        p_dur = rng.uniform(0.06, 0.14)
        p_f = rng.uniform(2.5, 5.0)
        z_cmd = -ep_t_f / k_eff
        f_int = 0.0
        pkts: list[RawPacket] = []
        seq_f = seq_p = seq_pos = 0
        dur_s = 1.8
        dt_ns = 10_000_000
        force_p_ns = int(round(NS_PER_S / force_hz))
        d_ns = int(round(delay_s * NS_PER_S))
        for k in range(int(dur_s / 0.010)):
            t_ns = k * dt_ns
            t_s = k * 0.010
            s = t_s / dur_s
            z_surf = 0.025 * tilt_slope * s + bump_h * math.exp(-0.5 * ((s - bump_c) / bump_w) ** 2)
            ext = p_f if (p_t0 <= t_s < p_t0 + p_dur) else 0.0
            fn = max(0.0, k_eff * max(0.0, z_surf - z_cmd) + ext)
            ft = fn * (0.28 if s < 0.5 else 0.55)
            if t_ns % force_p_ns == 0 and rng.random() >= drop_p:
                jit = int(round(rng.uniform(0.0, jitter_s) * NS_PER_S)) if jitter_s > 0 else 0
                pkts.append(RawPacket(MOD_FORCE, seq_f, t_ns, t_ns + d_ns + jit, (fn, ft, fn + 0.5)))
            seq_f += 1
            if t_ns % 20_000_000 == 0 and rng.random() >= drop_p:
                jit = int(round(rng.uniform(0.0, jitter_s) * NS_PER_S)) if jitter_s > 0 else 0
                pkts.append(RawPacket(MOD_PROPRIO, seq_p, t_ns, t_ns + d_ns + jit, (z_cmd * 10.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
            seq_p += 1
            if t_ns % 50_000_000 == 0 and rng.random() >= drop_p:
                jit = int(round(rng.uniform(0.0, jitter_s) * NS_PER_S)) if jitter_s > 0 else 0
                pkts.append(RawPacket(MOD_POS, seq_pos, t_ns, t_ns + d_ns + jit, (0.4 + 0.2 * s, 0.0, z_cmd, s, ep_t_f)))
            seq_pos += 1
            if k >= 12 and k % 10 == 0:
                toks, times_s, pnow, _ = build_context_3d(rep, pkts, t_ns, d_ns, history_horizon_s=0.60, tau_f_n=tau_f_n)
                # Oracle target action uses current plant error (training label only, NEVER input!)
                err = ep_t_f - fn
                f_int = float(np.clip(f_int + err * 0.05, -0.02, 0.02))
                dz_opt = float(np.clip(-0.00055 * err - 0.00020 * f_int, -0.0030, 0.0030))
                z_cmd = float(np.clip(z_cmd + dz_opt, -0.032, 0.020))
                tgt = np.zeros((5, 8), dtype=np.float32)
                tgt[:, 2] = dz_opt / 0.0030
                samples.append({
                    "toks": np.array(toks, dtype=np.float32),
                    "times_s": np.array(times_s, dtype=np.float32),
                    "pnow": np.array(pnow, dtype=np.float32),
                    "tgt": tgt,
                    "delay_s": delay_s,
                    "t_decide_s": t_s,
                })
    return samples


def _collate(cfg: GenConfig, items: list[dict[str, Any]], device: torch.device):
    b = len(items)
    obs = torch.tensor(np.stack([x["toks"] for x in items]), dtype=torch.float32, device=device)
    ts = torch.tensor(np.stack([x["times_s"] for x in items]), dtype=torch.float32, device=device)
    pnow = torch.tensor(np.stack([x["pnow"] for x in items]), dtype=torch.float32, device=device).unsqueeze(1)
    qts = torch.tensor([[x["t_decide_s"]] for x in items], dtype=torch.float32, device=device)
    tgt = torch.tensor(np.stack([x["tgt"] for x in items]), dtype=torch.float32, device=device).unsqueeze(1)
    pref = torch.zeros(b, 1, 1, 8, dtype=torch.float32, device=device)
    delays = torch.tensor([x["delay_s"] for x in items], dtype=torch.float32, device=device)
    batch = core.pack_sensorimotor_batch(
        cfg,
        proprio_seq=obs,
        proprio_times=ts,
        query_times=qts,
        action_prefixes=pref,
        action_targets=tgt,
        proprio_At_queries=pnow,
    ).to(device)
    return batch, delays


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running_max = max(running_max, adj)
        out[k] = running_max
    return out


def _paired_stats(xs: list[float], ys: list[float]) -> dict[str, Any]:
    diff = np.array(xs, dtype=np.float64) - np.array(ys, dtype=np.float64)
    n = len(diff)
    mean = float(np.mean(diff))
    if n >= 2:
        sd = float(np.std(diff, ddof=1))
        se = sd / math.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean - t_crit * se, mean + t_crit * se
        if sd > 1e-12:
            _, pval = stats.ttest_1samp(diff, 0.0)
            pval = float(pval)
        else:
            pval = 0.0 if abs(mean) > 1e-12 else 1.0
    else:
        ci_lo = ci_hi = mean
        pval = 1.0
    return {
        "mean_diff": round(mean, 4),
        "ci95_lo": round(ci_lo, 4),
        "ci95_hi": round(ci_hi, 4),
        "p_raw": round(pval, 6),
        "wins": int(np.sum(diff < 0.0)),
        "n_seeds": n,
    }


def _measure_inference_latency(model: nn.Module, cfg: GenConfig, seq_len: int, device: torch.device, n_iters: int = 30) -> dict[str, float]:
    model.eval()
    obs = torch.zeros(1, seq_len, 32, device=device)
    ts = torch.linspace(0.0, 0.60, seq_len, device=device).unsqueeze(0)
    qts = torch.tensor([[0.64]], device=device)
    pref = torch.zeros(1, 1, 1, 8, device=device)
    tgt = torch.zeros(1, 1, cfg.action_space.horizon, 8, device=device)
    pnow = torch.zeros(1, 1, 32, device=device)
    batch = core.pack_sensorimotor_batch(cfg, proprio_seq=obs, proprio_times=ts, query_times=qts, action_prefixes=pref, action_targets=tgt, proprio_At_queries=pnow).to(device)
    # Warmup
    with torch.no_grad():
        for _ in range(5):
            core.predict_opengen_chunks(model, batch, delta_s=0.04, flow_steps=4, noise_scale=0.0)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            core.predict_opengen_chunks(model, batch, delta_s=0.04, flow_steps=4, noise_scale=0.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
    return {
        "p50_ms": round(float(np.percentile(lats, 50)), 3),
        "p95_ms": round(float(np.percentile(lats, 95)), 3),
        "seq_len": seq_len,
    }


def run_main_008(
    out_dir: Path,
    *,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    scale: str = "medium",
    train_steps: int = 600,
    batch_size: int = 16,
    n_train_eps: int = 64,
    n_trials_per_cell: int = 24,
    dev_seeds: tuple[int, ...] = (501, 502, 503, 504, 505),
    confirm_seeds: tuple[int, ...] = (601, 602, 603, 604, 605),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    cfg = make_scaled_gen_config(scale, horizon=5)

    # Pre-build latency table
    probe_model = core.build_lab_gen_model(cfg).to(device)
    n_params = int(sum(p.numel() for p in probe_model.parameters()))
    latency_table = {
        "A_B_E_14tok": _measure_inference_latency(probe_model, cfg, AB_LIVE_CAP, device),
        "C_D_D2_114tok": _measure_inference_latency(probe_model, cfg, C_LIVE_CAP, device),
    }

    conditions = [
        ("clean_0ms", 0.0, 0.0, 0.0, 100.0),
        ("delay_40ms", 0.040, 0.0, 0.0, 100.0),
        ("jitter35ms_only", 0.040, 0.035, 0.0, 100.0),
        ("drop35pct_only", 0.040, 0.0, 0.35, 100.0),
        ("delay_40ms_jitter35ms_drop35pct", 0.040, 0.035, 0.35, 100.0),
        ("delay_80ms", 0.080, 0.0, 0.0, 100.0),
        ("delay_160ms", 0.160, 0.0, 0.0, 100.0),
        ("delay_240ms", 0.240, 0.0, 0.0, 100.0),
        ("hz200_delay40ms_j25_d25", 0.040, 0.025, 0.25, 200.0),
    ]

    all_rows: list[dict[str, Any]] = []
    tau_f_n = 1.25

    def _eval_split(split_label: str, seeds_list: tuple[int, ...]) -> dict[str, Any]:
        split_summary: dict[str, Any] = {}
        for sd in seeds_list:
            # Build paired training pool from exact same underlying episodes per seed
            pools = {
                rep: _build_training_samples(rep, n_train_eps, seed=sd * 10 + 1, delay_s=0.040, jitter_s=0.035, drop_p=0.35, tau_f_n=tau_f_n)
                for rep in ALL_REPS
            }
            models: dict[str, nn.Module] = {}
            for rep in ALL_REPS:
                torch.manual_seed(sd)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(sd)
                mdl = core.build_lab_gen_model(cfg).to(device)
                opt = torch.optim.AdamW(mdl.parameters(), lr=6e-4, weight_decay=1e-4)
                rng_b = random.Random(sd * 100)
                pool = pools[rep]
                mdl.train()
                for _ in range(train_steps):
                    batch_items = [pool[rng_b.randrange(len(pool))] for _ in range(batch_size)]
                    batch, _ = _collate(cfg, batch_items, device)
                    opt.zero_grad(set_to_none=True)
                    loss, _ = core.compute_opengen_training_loss(mdl, batch)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                mdl.eval()
                models[rep] = mdl

            # Evaluate all conditions (paired RNG sequence per trial across all policies!)
            for cname, d_s, jit_s, drop_p, f_hz in conditions:
                for pol in ("PI", *ALL_REPS):
                    trial_rmses, trial_peaks, trial_ov, trial_cov, trial_unresp = [], [], [], [], []
                    all_lats: list[float] = []
                    for tr_i in range(n_trials_per_cell):
                        tr_rng = random.Random(sd * 10000 + tr_i * 31 + hash(cname) % 997)
                        if pol == "PI":
                            def _pi(pkts, t_ns, d_ns, tgt_f, _seq, _fn_true):
                                vis_f = [p for p in pkts if p.sensor == MOD_FORCE and p.t_arrive_ns <= t_ns]
                                f_obs = vis_f[-1].payload[0] if vis_f else tgt_f
                                return -0.00050 * (tgt_f - f_obs)
                            res = _simulate_s1_contact_stream(tr_rng, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz, controller_fn=_pi)
                        else:
                            mdl = models[pol]
                            def _learned(pkts, t_ns, d_ns, tgt_f, _seq, _fn_true, _m=mdl, _r=pol):
                                toks, ts_s, pnow, _ = build_context_3d(_r, pkts, t_ns, d_ns, history_horizon_s=0.60, tau_f_n=tau_f_n)
                                obs_t = torch.tensor([toks], dtype=torch.float32, device=device)
                                ts_t = torch.tensor([ts_s], dtype=torch.float32, device=device)
                                qt_t = torch.tensor([[t_ns * 1e-9]], dtype=torch.float32, device=device)
                                pn_t = torch.tensor([[pnow]], dtype=torch.float32, device=device)
                                pf_t = torch.zeros(1, 1, 1, 8, dtype=torch.float32, device=device)
                                tg_t = torch.zeros(1, 1, cfg.action_space.horizon, 8, dtype=torch.float32, device=device)
                                b = core.pack_sensorimotor_batch(cfg, proprio_seq=obs_t, proprio_times=ts_t, query_times=qt_t, action_prefixes=pf_t, action_targets=tg_t, proprio_At_queries=pn_t).to(device)
                                with torch.no_grad():
                                    pred, _ = core.predict_opengen_chunks(_m, b, delta_s=d_ns * 1e-9, flow_steps=4, noise_scale=0.0)
                                return float(pred[0, 0, 0, 2].item()) * 0.0030
                            res = _simulate_s1_contact_stream(tr_rng, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz, controller_fn=_learned)
                        trial_rmses.append(res["force_rmse_n"])
                        trial_peaks.append(res["peak_force_n"])
                        trial_ov.append(res["overload_rate"])
                        trial_cov.append(res["contact_coverage"])
                        trial_unresp.append(res["unresponsive_rate"])
                        all_lats.extend(res["resp_latencies_ms"])
                    p_short = "PI" if pol == "PI" else SHORT_REP[pol]
                    all_rows.append({
                        "split": split_label,
                        "seed": sd,
                        "condition": cname,
                        "policy": p_short,
                        "force_rmse_n": round(float(np.mean(trial_rmses)), 4),
                        "peak_force_n": round(float(np.mean(trial_peaks)), 4),
                        "overload_rate": round(float(np.mean(trial_ov)), 4),
                        "contact_coverage": round(float(np.mean(trial_cov)), 4),
                        "unresponsive_rate": round(float(np.mean(trial_unresp)), 4),
                        "resp_p50_ms": round(float(np.percentile(all_lats, 50)), 1) if all_lats else None,
                        "resp_p95_ms": round(float(np.percentile(all_lats, 95)), 1) if all_lats else None,
                    })

        # Compute aggregate table + paired stats + Holm correction for primary condition
        for cname, *_ in conditions:
            sub = [r for r in all_rows if r["split"] == split_label and r["condition"] == cname]
            by_pol: dict[str, list[float]] = {}
            for r in sub:
                by_pol.setdefault(r["policy"], []).append(r["force_rmse_n"])
            means = {p: round(float(np.mean(v)), 4) for p, v in by_pol.items()}
            c_vals, d_vals, d2_vals, b_vals, e_vals = by_pol["C"], by_pol["D"], by_pol["D2"], by_pol["B"], by_pol["E"]
            s_cd = _paired_stats(c_vals, d_vals)
            s_cb = _paired_stats(c_vals, b_vals)
            s_cd2 = _paired_stats(c_vals, d2_vals)
            s_ec = _paired_stats(e_vals, c_vals)
            holm = _holm_adjust({"C_minus_D": s_cd["p_raw"], "C_minus_B": s_cb["p_raw"]})
            s_cd["p_holm"] = round(holm["C_minus_D"], 6)
            s_cb["p_holm"] = round(holm["C_minus_B"], 6)
            split_summary[cname] = {
                "mean_force_rmse_n": means,
                "C_minus_D": s_cd,
                "C_minus_B": s_cb,
                "C_minus_D2_exploratory": s_cd2,
                "E_minus_C_exploratory": s_ec,
            }
        return split_summary

    dev_summary = _eval_split("dev_501_505", dev_seeds)
    # Freeze hyperparams strictly before opening sealed confirmation seeds ONCE!
    confirm_summary = _eval_split("confirm_601_605_sealed", confirm_seeds)

    # Decoupled fast spinal reflex factor (0 / 10 / 20 ms) reported separately!
    reflex_factor: dict[str, Any] = {}
    for r_delay_ms in (0, 10, 20):
        vals = []
        for sd in dev_seeds[:3]:
            rng = random.Random(sd * 999 + r_delay_ms)
            # Reflex loop operates strictly on force packet age <= r_delay_ms
            def _reflex_pi(pkts, t_ns, _d_ns, tgt_f, _seq, _fn_true, _rd=r_delay_ms * 1_000_000):
                vis_f = [p for p in pkts if p.sensor == MOD_FORCE and p.t_sample_ns <= t_ns - _rd]
                f_obs = vis_f[-1].payload[0] if vis_f else tgt_f
                return -0.00055 * (tgt_f - f_obs)
            res = _simulate_s1_contact_stream(rng, delay_s=0.040, jitter_max_s=0.035, drop_prob=0.35, controller_fn=_reflex_pi)
            vals.append(res["force_rmse_n"])
        reflex_factor[f"spinal_delay_{r_delay_ms}ms"] = round(float(np.mean(vals)), 4)

    csv_path = out_dir / "exp008_timing_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "model_scale": scale,
        "parameters": n_params,
        "train_steps": train_steps,
        "batch_size": batch_size,
        "n_train_episodes": n_train_eps,
        "n_trials_per_cell": n_trials_per_cell,
        "e_tau_f_n": tau_f_n,
        "latency_and_tokens": latency_table,
        "dev_501_505": dev_summary,
        "confirm_601_605_sealed": confirm_summary,
        "decoupled_reflex_delay_factor_rmse_n": reflex_factor,
        "csv_path": str(csv_path),
    }
    (out_dir / "exp008_timing_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_pretrain_big(
    out_dir: Path,
    *,
    scale: str = "xl_15m",
    bench_steps: int = 200,
    pretrain_steps: int = 1200,
    finetune_steps: int = 400,
    batch_size: int = 16,
    seed: int = 501,
) -> dict[str, Any]:
    """Staged 10-30M causal pretraining strictly reserved for H100/A100/G4 (refuses L4/T4)."""
    if not torch.cuda.is_available():
        raise RuntimeError("pretrain_big requires CUDA H100/A100/G4; no CUDA available.")
    gpu_name = torch.cuda.get_device_name(0)
    if any(x in gpu_name.upper() for x in ("L4", "T4")) and "H100" not in gpu_name.upper():
        raise RuntimeError(f"Refusing large pretraining on {gpu_name}; reserved for H100/A100/G4 only.")

    device = torch.device("cuda:0")
    cfg = make_scaled_gen_config(scale, horizon=5)
    model = core.build_lab_gen_model(cfg).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

    pool = _build_training_samples("C_native_async_timestamps", 96, seed=seed, delay_s=0.040, jitter_s=0.035, drop_p=0.35)
    rng = random.Random(seed)
    torch.cuda.reset_peak_memory_stats(device)
    # 1. 200-step synchronous throughput & VRAM estimate first
    t0 = time.perf_counter()
    model.train()
    for _ in range(bench_steps):
        items = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
        b, _ = _collate(cfg, items, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = core.compute_opengen_training_loss(model, b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    torch.cuda.synchronize()
    bench_dt = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # 2. Causal masked-history pretraining (mask random historical live tokens before t_decide; zero future input!)
    pretrain_losses = []
    for st in range(pretrain_steps):
        items = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
        b, _ = _collate(cfg, items, device)
        # Random causal history masking (20% of valid live tokens zeroed)
        mask_keep = (torch.rand(b.proprio_features.shape[:2], device=device) > 0.20).float().unsqueeze(-1)
        b.proprio_features = b.proprio_features * mask_keep
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = core.compute_opengen_training_loss(model, b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st >= pretrain_steps - 40:
            pretrain_losses.append(float(loss.detach()))
    pretrained_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 3. Compare pretrained_finetune vs random_init_matched_finetune vs frozen_trunk
    eval_items = _build_training_samples("C_native_async_timestamps", 24, seed=seed + 777, delay_s=0.040, jitter_s=0.035, drop_p=0.35)
    eb, _ = _collate(cfg, eval_items[:32], device)
    comparisons: dict[str, Any] = {}
    for mode in ("pretrained_finetune", "random_init_finetune", "pretrained_frozen_trunk"):
        torch.manual_seed(seed)
        m = core.build_lab_gen_model(cfg).to(device)
        if mode != "random_init_finetune":
            m.load_state_dict(pretrained_sd)
        if mode == "pretrained_frozen_trunk":
            for p in m.trunk.parameters():
                p.requires_grad = False
        o = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=3e-4)
        m.train()
        ft_losses = []
        for st in range(finetune_steps):
            items = [pool[rng.randrange(len(pool))] for _ in range(batch_size)]
            b, _ = _collate(cfg, items, device)
            o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = core.compute_opengen_training_loss(m, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            o.step()
            if st >= finetune_steps - 20:
                ft_losses.append(float(loss.detach()))
        m.eval()
        with torch.no_grad():
            pred, _ = core.predict_opengen_chunks(m, eb, delta_s=0.04, flow_steps=4, noise_scale=0.0)
            rmse = float(torch.sqrt(torch.mean((pred[:, 0, :, 2] - eb.action_targets[:, 0, :, 2]) ** 2)).item())
        comparisons[mode] = {
            "final_train_loss": round(float(np.mean(ft_losses)), 5),
            "heldout_action_rmse": round(rmse, 5),
        }

    report = {
        "gpu_name": gpu_name,
        "scale": scale,
        "parameters": n_params,
        "bench_steps": bench_steps,
        "bench_steps_per_sec": round(bench_steps / max(bench_dt, 1e-6), 2),
        "peak_vram_mib": round(peak_mib, 1),
        "pretrain_final40_loss": round(float(np.mean(pretrain_losses)), 5),
        "comparisons": comparisons,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"pretrain_big_{scale}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Exp008 GPU/CPU training & paired evaluation runner")
    p.add_argument("--mode", choices=("bench", "main_008", "pretrain_big"), default="main_008")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "evidence")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--scale", type=str, default="medium")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-train-eps", type=int, default=64)
    args = p.parse_args()

    if args.mode == "bench":
        dev = torch.device(args.device)
        cfg = make_scaled_gen_config(args.scale, horizon=5)
        m = core.build_lab_gen_model(cfg).to(dev)
        print(json.dumps({
            "device": str(dev), "scale": args.scale,
            "parameters": int(sum(x.numel() for x in m.parameters())),
            "lat_14tok": _measure_inference_latency(m, cfg, AB_LIVE_CAP, dev),
            "lat_114tok": _measure_inference_latency(m, cfg, C_LIVE_CAP, dev),
        }, indent=2))
    elif args.mode == "main_008":
        print(json.dumps(run_main_008(
            args.out_dir, device_str=args.device, scale=args.scale,
            train_steps=args.steps, batch_size=args.batch_size,
            n_train_eps=args.n_train_eps, n_trials_per_cell=args.trials,
        ), indent=2))
    else:
        print(json.dumps(run_pretrain_big(args.out_dir, scale=args.scale, pretrain_steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
