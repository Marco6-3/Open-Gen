"""Batched [B=24] CPU/GPU runner for Exp008 A/B/C/D/D2/E + PI + 0/10/20ms reflex delay.

Evaluates ALL 5 dev seeds (501-505) and ALL 5 sealed confirmation seeds (601-605)
with 24 paired trials per cell (15,120 closed-loop trials total!), plus a real 3D
Franka Emika Panda MuJoCo closed-loop verification table trained straight from the
stage2_2048 .npz episodes.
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

import opengen_lab.gen_core as core
from exp008.gpu_runner import (
    SHORT_REP,
    _build_training_samples,
    _collate,
    _holm_adjust,
    _measure_inference_latency,
    _paired_stats,
    make_scaled_gen_config,
)
from exp008.mujoco_3d_closed_loop import (
    DEFAULT_DATASET_MANIFEST,
    build_real_mujoco_training_pools,
    estimate_macs,
    eval_s1_mujoco_batched,
)
from exp008.mujoco_envs import _sample_s1_scene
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


def _eval_s1_calibrated_batched(
    *,
    n_trials: int,
    seed: int,
    cond_label: str,
    policy_name: str,
    model: nn.Module | None,
    cfg: Any | None,
    rep: str | None,
    device: torch.device,
    delay_s: float,
    jitter_max_s: float,
    drop_prob: float,
    force_hz: float = 100.0,
    spinal_delay_ms: int | None = None,
    duration_s: float = 2.0,
    dt_s: float = 0.005,
    tau_f_n: float = 1.25,
) -> dict[str, Any]:
    """Step ``n_trials`` paired calibrated 900 N/m S1 contact trials with [B=n_trials] inference."""
    k_eff = 900.0
    n_steps = int(round(duration_s / dt_s))
    dt_ns = int(round(dt_s * NS_PER_S))
    force_p_ns = int(round(NS_PER_S / force_hz))
    prop_p_ns = 20_000_000
    pos_p_ns = 50_000_000
    act_p_ns = 50_000_000
    d_ns = int(round(delay_s * NS_PER_S))

    envs = []
    cond_hash = sum(ord(c) for c in cond_label) % 997
    for i in range(n_trials):
        rng = random.Random(seed * 10000 + i * 31 + cond_hash)
        tf = 8.0
        envs.append({
            "rng": rng, "target_f": tf, "tilt_slope": rng.uniform(0.08, 0.22),
            "bump_c": rng.uniform(0.38, 0.62), "bump_h": rng.uniform(0.004, 0.0075),
            "bump_w": rng.uniform(0.035, 0.055), "p_t0": rng.uniform(0.65, 1.25),
            "p_dur": rng.uniform(0.06, 0.14), "p_f": rng.uniform(2.5, 5.0),
            "z_cmd": -tf / k_eff, "f_int": 0.0, "pkts": [], "seq_f": 0, "seq_p": 0,
            "seq_pos": 0, "act_q": [], "f_vals": [], "f_errs": [], "contacts": [],
            "overload": 0, "pend_t": None, "tot_spk": 0, "unresp": 0,
            "lats": [], "consec": 0, "prev_sgn": 0,
        })

    miss_rates, worst_gaps = [], []
    for step in range(n_steps):
        t_ns = step * dt_ns
        t_s = step * dt_s
        s = min(1.0, t_s / duration_s)

        fns_now = []
        for e in envs:
            z_surf = 0.025 * e["tilt_slope"] * s + e["bump_h"] * math.exp(-0.5 * ((s - e["bump_c"]) / e["bump_w"]) ** 2)
            ext = e["p_f"] if (e["p_t0"] <= t_s < e["p_t0"] + e["p_dur"]) else 0.0
            while e["act_q"] and e["act_q"][0][0] <= t_ns:
                e["z_cmd"] = float(np.clip(e["z_cmd"] + e["act_q"].pop(0)[1], -0.032, 0.020))
            fn = max(0.0, k_eff * max(0.0, z_surf - e["z_cmd"]) + ext)
            ft = fn * (0.28 if s < 0.5 else 0.55)
            fns_now.append(fn)

            rng = e["rng"]
            if t_ns % force_p_ns == 0:
                f_noisy = max(0.0, fn + rng.gauss(0.0, 0.06))
                if rng.random() >= drop_prob:
                    jit = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_FORCE, e["seq_f"], t_ns, t_ns + d_ns + jit, (f_noisy, ft, fn + 0.5)))
                e["seq_f"] += 1
            if t_ns % prop_p_ns == 0:
                if rng.random() >= drop_prob:
                    jit = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_PROPRIO, e["seq_p"], t_ns, t_ns + d_ns + jit, (e["z_cmd"] * 10.0, s, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)))
                e["seq_p"] += 1
            if t_ns % pos_p_ns == 0:
                if rng.random() >= drop_prob:
                    jit = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_POS, e["seq_pos"], t_ns, t_ns + d_ns + jit, (0.4 + 0.2 * s, 0.0, e["z_cmd"], s, e["target_f"])))
                e["seq_pos"] += 1

            # Optional decoupled fast spinal reflex (explicitly separate factor!)
            if spinal_delay_ms is not None and t_ns % force_p_ns == 0:
                rd_ns = spinal_delay_ms * 1_000_000
                rf = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_sample_ns <= t_ns - rd_ns]
                f_sp = rf[-1].payload[0] if rf else e["target_f"]
                e["z_cmd"] = float(np.clip(e["z_cmd"] - 0.00025 * (e["target_f"] - f_sp), -0.032, 0.020))

        if t_ns % act_p_ns == 0:
            if policy_name == "PI":
                dz_list = []
                for e in envs:
                    vis_f = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_arrive_ns <= t_ns]
                    f_obs = vis_f[-1].payload[0] if vis_f else e["target_f"]
                    err_f = e["target_f"] - f_obs
                    e["f_int"] = float(np.clip(e["f_int"] + err_f * 0.05, -0.02, 0.02))
                    dz_list.append(float(np.clip(-0.00050 * err_f - 0.00018 * e["f_int"], -0.0030, 0.0030)))
            else:
                assert model is not None and cfg is not None and rep is not None
                tks, tss, pns = [], [], []
                for e in envs:
                    tk, tsl, pn, st = build_context_3d(rep, e["pkts"], t_ns, d_ns, history_horizon_s=0.60, tau_f_n=tau_f_n)
                    tks.append(tk)
                    tss.append(tsl)
                    pns.append([pn])
                    if rep == "E_causal_salient_compression_timestamps":
                        miss_rates.append(st.get("miss_rate", 0.0))
                        worst_gaps.append(st.get("worst_salience_gap_ms", 0.0))
                b = core.pack_sensorimotor_batch(
                    cfg,
                    proprio_seq=torch.tensor(tks, dtype=torch.float32, device=device),
                    proprio_times=torch.tensor(tss, dtype=torch.float32, device=device),
                    query_times=torch.full((n_trials, 1), t_ns * 1e-9, dtype=torch.float32, device=device),
                    action_prefixes=torch.zeros(n_trials, 1, 1, 8, dtype=torch.float32, device=device),
                    action_targets=torch.zeros(n_trials, 1, cfg.action_space.horizon, 8, dtype=torch.float32, device=device),
                    proprio_At_queries=torch.tensor(pns, dtype=torch.float32, device=device),
                ).to(device)
                with torch.no_grad():
                    pred, _ = core.predict_opengen_chunks(model, b, delta_s=delay_s, flow_steps=4, noise_scale=0.0)
                dz_list = [float(np.clip(pred[i, 0, 0, 2].item() * 0.0030, -0.0030, 0.0030)) for i in range(n_trials)]

            for e, dz, fn_cur in zip(envs, dz_list, fns_now):
                e["act_q"].append((t_ns + d_ns, dz))
                err_true = e["target_f"] - fn_cur
                if abs(err_true) >= 1.5 and e["pend_t"] is None:
                    e["pend_t"] = t_s
                    e["tot_spk"] += 1
                    e["consec"] = 0
                    e["prev_sgn"] = 0
                if e["pend_t"] is not None:
                    cs = 1 if dz > 0 else (-1 if dz < 0 else 0)
                    ws = -1 if err_true > 0 else 1
                    e["consec"] = (e["consec"] + 1) if cs == ws and e["prev_sgn"] == ws else (1 if cs == ws else 0)
                    e["prev_sgn"] = cs
                    if e["consec"] >= 2 and abs(err_true) <= 1.2:
                        e["lats"].append((t_s - e["pend_t"]) * 1000.0)
                        e["pend_t"] = None
                    elif (t_s - e["pend_t"]) > 0.45:
                        e["unresp"] += 1
                        e["pend_t"] = None

        if t_ns % 10_000_000 == 0:
            for e, fn_cur in zip(envs, fns_now):
                e["f_vals"].append(fn_cur)
                e["f_errs"].append(fn_cur - e["target_f"])
                e["contacts"].append(fn_cur >= 0.5)
                if fn_cur > 15.5:
                    e["overload"] += 1

    rmses, peaks, ovs, covs, unresps = [], [], [], [], []
    all_lats = []
    for e in envs:
        ea = np.array(e["f_errs"], dtype=np.float64)
        rmses.append(float(np.sqrt(np.mean(ea * ea))))
        peaks.append(float(np.max(e["f_vals"])))
        ovs.append(float(e["overload"] / max(len(e["f_vals"]), 1)))
        covs.append(float(np.mean(e["contacts"])))
        unresps.append(float(e["unresp"] / max(e["tot_spk"], 1)) if e["tot_spk"] else 0.0)
        all_lats.extend(e["lats"])
    return {
        "force_rmse_n": round(float(np.mean(rmses)), 4),
        "peak_force_n": round(float(np.mean(peaks)), 4),
        "overload_rate": round(float(np.mean(ovs)), 4),
        "contact_coverage": round(float(np.mean(covs)), 4),
        "unresponsive_rate": round(float(np.mean(unresps)), 4),
        "resp_p50_ms": round(float(np.percentile(all_lats, 50)), 1) if all_lats else None,
        "resp_p95_ms": round(float(np.percentile(all_lats, 95)), 1) if all_lats else None,
        "e_miss_rate_mean": round(float(np.mean(miss_rates)), 4) if miss_rates else None,
        "e_worst_gap_ms_mean": round(float(np.mean(worst_gaps)), 2) if worst_gaps else None,
    }


def _run_one_seed_shard(
    split_label: str,
    sd: int,
    shard_dir: Path,
    *,
    train_steps: int = 100,
    bs: int = 16,
    n_trials: int = 24,
) -> Path:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    cfg = make_scaled_gen_config("small", horizon=5)
    shard_csv = shard_dir / f"{split_label}_{sd}.csv"
    if shard_csv.exists() and shard_csv.stat().st_size > 200:
        print(f"[shard] Reusing existing {shard_csv.name}", flush=True)
        return shard_csv
    shard_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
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
    pools = {
        rep: _build_training_samples(rep, 28, seed=sd * 10 + 1, delay_s=0.040, jitter_s=0.035, drop_p=0.35)
        for rep in ALL_REPS
    }
    models: dict[str, nn.Module] = {}
    for rep in ALL_REPS:
        torch.manual_seed(sd)
        mdl = core.build_lab_gen_model(cfg)
        opt = torch.optim.AdamW(mdl.parameters(), lr=8e-4, weight_decay=1e-4)
        rng_b = random.Random(sd * 100)
        pool = pools[rep]
        mdl.train()
        for _ in range(train_steps):
            items = [pool[rng_b.randrange(len(pool))] for _ in range(bs)]
            b, _ = _collate(cfg, items, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = core.compute_opengen_training_loss(mdl, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        mdl.eval()
        models[rep] = mdl

    rows = []
    for cname, d_s, jit_s, drop_p, f_hz in conditions:
        for pol in ("PI", *ALL_REPS):
            res = _eval_s1_calibrated_batched(
                n_trials=n_trials, seed=sd, cond_label=cname,
                policy_name="PI" if pol == "PI" else pol,
                model=None if pol == "PI" else models[pol],
                cfg=None if pol == "PI" else cfg,
                rep=None if pol == "PI" else pol,
                device=device, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz,
            )
            rows.append({
                "split": split_label, "seed": sd, "condition": cname,
                "policy": "PI" if pol == "PI" else SHORT_REP[pol], **res,
            })
    tmp = shard_csv.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(shard_csv)
    print(f"[shard] Finished {shard_csv.name} in {round(time.time() - t0, 1)}s", flush=True)
    return shard_csv


def _run_mujoco3d_check(out_json: Path, cond_filter: str | None = None) -> dict[str, Any]:
    torch.set_num_threads(1)
    device = torch.device("cpu")
    cfg = make_scaled_gen_config("small", horizon=5)
    t0 = time.time()
    mj_pools, mj_meta = build_real_mujoco_training_pools(
        DEFAULT_DATASET_MANIFEST, max_s1_episodes=48, max_s2_episodes=0, seed=501, windows_per_ep=8, horizon=5,
    )
    mj_models: dict[str, nn.Module] = {}
    for rep in ALL_REPS:
        torch.manual_seed(501)
        mdl = core.build_lab_gen_model(cfg)
        opt = torch.optim.AdamW(mdl.parameters(), lr=8e-4, weight_decay=1e-4)
        rng_b = random.Random(501)
        pl = mj_pools[rep]
        mdl.train()
        for _ in range(90):
            items = [pl[rng_b.randrange(len(pl))] for _ in range(16)]
            b, _ = _collate(cfg, items, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = core.compute_opengen_training_loss(mdl, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
        mdl.eval()
        mj_models[rep] = mdl

    sc_rng = random.Random(20260901)
    mj_scenes = [_sample_s1_scene(sc_rng, f"mj3d_eval_{i:02d}", "heldout_extrap", 20260901 + i) for i in range(8)]
    all_mj_conds = [
        ("delay_40ms", 0.040, 0.0, 0.0),
        ("delay_40ms_jitter35ms_drop35pct", 0.040, 0.035, 0.35),
        ("delay_240ms", 0.240, 0.0, 0.0),
    ]
    mj_results: dict[str, Any] = {}
    if cond_filter != "reflex_only":
        sel_conds = [c for c in all_mj_conds if (cond_filter is None or c[0] == cond_filter)]
        for cname, d_s, jit_s, drop_p in sel_conds:
            mj_results[cname] = {}
            for pol in ("PI", *ALL_REPS):
                lbl = "PI" if pol == "PI" else SHORT_REP[pol]
                mj_results[cname][lbl] = eval_s1_mujoco_batched(
                    mj_scenes,
                    policy_name="PI" if pol == "PI" else pol,
                    model=None if pol == "PI" else mj_models[pol],
                    cfg=None if pol == "PI" else cfg,
                    rep=None if pol == "PI" else pol,
                    device=device,
                    delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p,
                    duration_s=1.8, seed=701,
                )

    reflex_3d = {}
    if cond_filter is None or cond_filter == "reflex_only":
        for rd_ms in (0, 10, 20):
            reflex_3d[f"spinal_delay_{rd_ms}ms"] = eval_s1_mujoco_batched(
                mj_scenes, policy_name="PI", model=None, cfg=None, rep=None, device=device,
                delay_s=0.040, jitter_max_s=0.035, drop_prob=0.35, spinal_delay_ms=rd_ms, duration_s=1.8, seed=701,
            )

    out = {
        "pools_meta": mj_meta,
        "n_heldout_extrap_scenes": len(mj_scenes),
        "results": mj_results,
        "decoupled_spinal_reflex_3d": reflex_3d,
        "wall_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[mujoco3d:{cond_filter or 'all'}] Done in {out['wall_s']}s", flush=True)
    return out


def _aggregate_shards(shard_dir: Path, mj_json: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for p in sorted(shard_dir.glob("*.csv")):
        with p.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                r["seed"] = int(r["seed"])
                for k in ("force_rmse_n", "peak_force_n", "overload_rate", "contact_coverage", "unresponsive_rate"):
                    r[k] = float(r[k])
                for k in ("resp_p50_ms", "resp_p95_ms", "e_miss_rate_mean", "e_worst_gap_ms_mean"):
                    r[k] = float(r[k]) if r[k] not in ("", "None") else None
                all_rows.append(r)

    cfg = make_scaled_gen_config("small", horizon=5)
    probe = core.build_lab_gen_model(cfg)
    n_params = int(sum(p.numel() for p in probe.parameters()))
    lat_table = {
        "A_B_E_14tok": {**_measure_inference_latency(probe, cfg, AB_LIVE_CAP, torch.device("cpu"), n_iters=20), **estimate_macs(cfg, AB_LIVE_CAP)},
        "C_D_D2_114tok": {**_measure_inference_latency(probe, cfg, C_LIVE_CAP, torch.device("cpu"), n_iters=20), **estimate_macs(cfg, C_LIVE_CAP)},
    }

    conditions = sorted({r["condition"] for r in all_rows})
    splits = {}
    for sp in ("dev_501_505", "confirm_601_605_sealed"):
        ssum = {}
        for cname in conditions:
            sub = [r for r in all_rows if r["split"] == sp and r["condition"] == cname]
            if not sub:
                continue
            by_pol: dict[str, list[float]] = {}
            by_pol_extra: dict[str, list[dict[str, Any]]] = {}
            for r in sub:
                by_pol.setdefault(r["policy"], []).append(r["force_rmse_n"])
                by_pol_extra.setdefault(r["policy"], []).append(r)
            s_cd = _paired_stats(by_pol["C"], by_pol["D"])
            s_cb = _paired_stats(by_pol["C"], by_pol["B"])
            s_cd2 = _paired_stats(by_pol["C"], by_pol["D2"])
            s_ec = _paired_stats(by_pol["E"], by_pol["C"])
            holm = _holm_adjust({"C_minus_D": s_cd["p_raw"], "C_minus_B": s_cb["p_raw"]})
            s_cd["p_holm"] = round(holm["C_minus_D"], 6)
            s_cb["p_holm"] = round(holm["C_minus_B"], 6)
            safety = {
                p: {
                    "peak_force_n": round(float(np.mean([x["peak_force_n"] for x in rs])), 3),
                    "overload_rate": round(float(np.mean([x["overload_rate"] for x in rs])), 4),
                    "contact_coverage": round(float(np.mean([x["contact_coverage"] for x in rs])), 4),
                    "unresponsive_rate": round(float(np.mean([x["unresponsive_rate"] for x in rs])), 4),
                }
                for p, rs in by_pol_extra.items()
            }
            e_miss = [x["e_miss_rate_mean"] for x in by_pol_extra.get("E", []) if x["e_miss_rate_mean"] is not None]
            e_gap = [x["e_worst_gap_ms_mean"] for x in by_pol_extra.get("E", []) if x["e_worst_gap_ms_mean"] is not None]
            ssum[cname] = {
                "mean_force_rmse_n": {p: round(float(np.mean(v)), 4) for p, v in by_pol.items()},
                "safety": safety,
                "C_minus_D": s_cd, "C_minus_B": s_cb,
                "C_minus_D2_exploratory": s_cd2, "E_minus_C_exploratory": s_ec,
                "E_compression": {
                    "tau_f_n": 1.25,
                    "miss_rate_mean": round(float(np.mean(e_miss)), 4) if e_miss else None,
                    "worst_gap_ms_mean": round(float(np.mean(e_gap)), 2) if e_gap else None,
                },
            }
        splits[sp] = ssum

    reflex_tab = {}
    for rd_ms in (0, 10, 20):
        vals = [
            _eval_s1_calibrated_batched(
                n_trials=24, seed=sd, cond_label=f"reflex_{rd_ms}ms",
                policy_name="PI", model=None, cfg=None, rep=None, device=torch.device("cpu"),
                delay_s=0.040, jitter_max_s=0.035, drop_prob=0.35, spinal_delay_ms=rd_ms,
            )["force_rmse_n"]
            for sd in (501, 502, 503)
        ]
        reflex_tab[f"spinal_delay_{rd_ms}ms"] = round(float(np.mean(vals)), 4)

    csv_path = out_dir / "exp008_cpu_batched_trials.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Merge any partial mujoco3d_*.json shards cleanly
    mj_data: dict[str, Any] = {"results": {}, "decoupled_spinal_reflex_3d": {}}
    if mj_json.exists():
        raw_m = json.loads(mj_json.read_text(encoding="utf-8"))
        mj_data.update(raw_m)
    for mp in sorted(shard_dir.glob("mujoco3d_*.json")):
        if mp == mj_json:
            continue
        raw_m = json.loads(mp.read_text(encoding="utf-8"))
        mj_data["pools_meta"] = raw_m.get("pools_meta", mj_data.get("pools_meta"))
        mj_data["n_heldout_extrap_scenes"] = raw_m.get("n_heldout_extrap_scenes", mj_data.get("n_heldout_extrap_scenes"))
        mj_data["results"].update(raw_m.get("results", {}))
        mj_data["decoupled_spinal_reflex_3d"].update(raw_m.get("decoupled_spinal_reflex_3d", {}))

    rep_out = {
        "device": "CPU (Colab L4 returned HTTP 503 x2; retry backoff 15:13:00Z)",
        "model_scale": "small",
        "parameters": n_params,
        "train_steps": 100,
        "n_trials_per_cell": 24,
        "total_seed_condition_policy_cells": len(all_rows),
        "total_calibrated_closed_loop_trials": len(all_rows) * 24,
        "latency_and_macs": lat_table,
        "dev_501_505": splits["dev_501_505"],
        "confirm_601_605_sealed": splits["confirm_601_605_sealed"],
        "decoupled_reflex_delay_factor_rmse_n": reflex_tab,
        "real_mujoco3d_stage2_2048_eval": mj_data,
        "csv_path": str(csv_path),
    }
    (out_dir / "exp008_cpu_full_summary.json").write_text(json.dumps(rep_out, indent=2), encoding="utf-8")
    return rep_out


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Shardable batched Exp008 CPU/3D MuJoCo runner")
    p.add_argument("--shard-dir", type=Path, default=Path("/home/antigravity/exp008_cache/cpu_008_shards"))
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "evidence")
    p.add_argument("--mj-json", type=Path, default=Path("/home/antigravity/exp008_cache/cpu_008_shards/mujoco3d_check.json"))
    p.add_argument("--shard", type=str, default=None, help="split:seed e.g. dev_501_505:501")
    p.add_argument("--mujoco-only", action="store_true")
    p.add_argument("--mj-cond", type=str, default=None, help="Optional filter: delay_40ms | delay_40ms_jitter35ms_drop35pct | delay_240ms | reflex_only")
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--steps", type=int, default=100)
    args = p.parse_args()

    if args.shard:
        sp, sd_s = args.shard.split(":")
        _run_one_seed_shard(sp, int(sd_s), args.shard_dir, train_steps=args.steps)
    elif args.mujoco_only:
        out_p = args.shard_dir / f"mujoco3d_{args.mj_cond}.json" if args.mj_cond else args.mj_json
        _run_mujoco3d_check(out_p, cond_filter=args.mj_cond)
    elif args.aggregate:
        rep = _aggregate_shards(args.shard_dir, args.mj_json, args.out_dir)
        print(json.dumps({
            "cells": rep["total_seed_condition_policy_cells"],
            "trials": rep["total_calibrated_closed_loop_trials"],
            "primary_dev": rep["dev_501_505"].get("delay_40ms_jitter35ms_drop35pct"),
            "primary_confirm": rep["confirm_601_605_sealed"].get("delay_40ms_jitter35ms_drop35pct"),
            "mj3d_primary": rep["real_mujoco3d_stage2_2048_eval"].get("results", {}).get("delay_40ms_jitter35ms_drop35pct"),
        }, indent=2))
    else:
        p.print_help()


if __name__ == "__main__":
    main()
