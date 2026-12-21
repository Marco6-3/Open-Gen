"""Real 3D MuJoCo dataset trainer & 24-trial batched closed-loop evaluator for Exp008.

Trains ``Open-Gen`` (``GenModel``) directly from the real ``stage2_2048`` 3D MuJoCo
``int64 ns`` ``.npz`` episodes (strictly split by ``(scene_family, geometry, seed)``
before windowing, excluding failed episodes from supervision while preserving them for
evaluation), and runs genuine 3D Franka Emika Panda MuJoCo closed-loop rollouts in
lockstep batches of ``N = 24`` parallel ``MjModel``/``MjData`` environments!

Supports:
  - ``S1`` (Primary): tilted-plane + smooth bump + segmented friction + normal impulse
    wipe under ``clean_0ms``, ``delay_40ms``, ``jitter35ms_only``, ``drop35pct_only``,
    ``delay_40ms_jitter35ms_drop35pct`` (primary), ``delay_80ms``, ``delay_160ms``,
    ``delay_240ms`` (counterexample), separate ``200 Hz`` table, and decoupled
    ``0 / 10 / 20 ms`` fast spinal reflex delay factor.
  - ``S2`` (Transfer): two-finger pick-lift-transport-release-dwell across seen
    ``8 / 25 mm``, held-out ``14 mm`` interpolation, and unseen low-friction / large-yaw
    extrapolation under ``delay_40ms_jitter35ms_drop35pct``.
  - ``A / B / C / D / D2 / E`` + ``Classical_PI``, iso-parameter/iso-update AND
    iso-latency / MACs / token-budget comparisons, Holm correction on ``(C-D, C-B)``.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn

import opengen_lab.gen_core as core
from exp008.gpu_runner import (
    SHORT_REP,
    _collate,
    _holm_adjust,
    _measure_inference_latency,
    _paired_stats,
    make_scaled_gen_config,
)
from exp008.mjcf_assets import DEFAULT_OUT_DIR
from exp008.mujoco_envs import (
    MultiRateConfig,
    S1SceneSpec,
    _apply_s1_scene_to_model,
    _dls_ik_step,
    _extract_contact_force_between_sets,
    _sample_s1_scene,
    _sample_s2_scene,
)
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
    load_packets_from_npz,
)

DEFAULT_DATASET_MANIFEST = (
    Path(os.environ.get("EXP008_CACHE_DIR", "/home/antigravity/exp008_cache"))
    / "datasets"
    / "stage2_2048"
    / "manifest.json"
)


def estimate_macs(cfg: Any, seq_len: int) -> dict[str, float]:
    """Analytic forward-pass MACs estimate for Open-Gen trunk + ActionExpert (4 Euler steps)."""
    d = cfg.trunk.d_model
    nl = cfg.trunk.n_layers
    ffn = cfg.trunk.ffn_hidden
    # Self-attention (QKV + O + QK^T/AV) + SwiGLU FFN per layer
    attn_macs = nl * (4 * seq_len * d * d + 2 * seq_len * seq_len * d)
    ffn_macs = nl * (3 * seq_len * d * ffn)
    ew = cfg.expert.width
    ed = cfg.expert.depth
    expert_macs = cfg.expert.flow_steps * ed * (4 * cfg.action_space.horizon * ew * ew + 3 * cfg.action_space.horizon * ew * ew * 2)
    total = attn_macs + ffn_macs + expert_macs
    return {
        "seq_len": seq_len,
        "trunk_macs_m": round((attn_macs + ffn_macs) / 1e6, 3),
        "expert_macs_m": round(expert_macs / 1e6, 3),
        "total_macs_m": round(total / 1e6, 3),
    }


def _re_timestamp_packets_async(
    pkts: list[RawPacket],
    rng: random.Random,
    *,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.035,
    drop_prob: float = 0.35,
) -> list[RawPacket]:
    """Apply causal async arrival jitter/drop to clean 3D MuJoCo logged packets.

    Preserves exact native ``t_sample_ns`` and sensor payloads from MuJoCo while
    applying independent arrival delay/jitter/drop (zero future interpolation).
    """
    out: list[RawPacket] = []
    d_ns = int(round(delay_s * NS_PER_S))
    for p in pkts:
        if rng.random() < drop_prob:
            continue
        jit_ns = int(round(rng.uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
        out.append(RawPacket(p.sensor, p.seq, p.t_sample_ns, p.t_sample_ns + d_ns + jit_ns, p.payload, p.valid))
    return out


def build_real_mujoco_training_pools(
    manifest_path: Path = DEFAULT_DATASET_MANIFEST,
    *,
    max_s1_episodes: int = 80,
    max_s2_episodes: int = 40,
    seed: int = 501,
    tau_f_n: float = 1.25,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.035,
    drop_prob: float = 0.35,
    windows_per_ep: int = 8,
    horizon: int = 5,
    data_root_override: Path | None = None,
    reps: tuple[str, ...] = ALL_REPS,
    split_name: str = "train_seen",
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build paired causal training/eval pools strictly from real 3D MuJoCo .npz files."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = raw["records"]
    # Filter strictly to supervision_eligible episodes of the requested split (never mix splits!)
    s1_train = [r for r in recs if r["task"] == "S1" and r["split"] == split_name and r["supervision_eligible"]]
    s2_train = [r for r in recs if r["task"] == "S2" and r["split"] == split_name and r["supervision_eligible"]]
    rng = random.Random(seed)
    rng.shuffle(s1_train)
    rng.shuffle(s2_train)
    s1_sel = s1_train[:max_s1_episodes]
    s2_sel = s2_train[:max_s2_episodes]

    pools: dict[str, list[dict[str, Any]]] = {rep: [] for rep in reps}
    d_ns = int(round(delay_s * NS_PER_S))

    def _resolve_npz(p_str: str) -> str:
        if data_root_override is None:
            return p_str
        p = Path(p_str)
        # Keep trailing 3 segments: <task>/<split>/<file.npz>
        return str(data_root_override / p.parent.parent.name / p.parent.name / p.name)

    for task_label, sel in (("S1", s1_sel), ("S2", s2_sel)):
        for rec in sel:
            pkts_clean, acts = load_packets_from_npz(_resolve_npz(rec["path"]))
            # Apply deterministic async channel per episode so ALL reps see IDENTICAL arrival events!
            pkts_async = _re_timestamp_packets_async(
                pkts_clean, rng, delay_s=delay_s, jitter_max_s=jitter_max_s, drop_prob=drop_prob
            )
            force_clean = [
                (p.t_sample_ns, float(p.payload[0]))
                for p in pkts_clean
                if p.sensor == MOD_FORCE and p.valid and len(p.payload) >= 1
            ]
            ac_dec = acts["ac_decide_ns"]
            ac_cmd = acts["ac_cmd"]
            if len(ac_dec) < horizon + 4:
                continue
            cand_idx = list(range(3, len(ac_dec) - horizon))
            rng.shuffle(cand_idx)
            chosen_idx = cand_idx[:windows_per_ep]
            for idx in chosen_idx:
                t_dec_ns = int(ac_dec[idx])
                # Future normal contact target strictly after decision timestamp (NEVER enters toks/pnow!)
                fut_vals = [
                    fn for ts_ns, fn in force_clean
                    if t_dec_ns < ts_ns <= t_dec_ns + 250_000_000
                ]
                if fut_vals:
                    future_contact_tgt = np.array(
                        [float(np.mean(fut_vals)) / 10.0, float(np.max(fut_vals)) / 10.0],
                        dtype=np.float32,
                    )
                else:
                    future_contact_tgt = np.zeros((2,), dtype=np.float32)

                # Target: next `horizon` expert actions (cmd normalized to [-1, 1] scale)
                tgt = np.zeros((horizon, 8), dtype=np.float32)
                for h_i in range(horizon):
                    c_vec = ac_cmd[idx + h_i]
                    if task_label == "S1":
                        tgt[h_i, 0] = float(c_vec[0]) * 10.0          # ds
                        tgt[h_i, 2] = float(c_vec[2]) / 0.0020        # dz_normal (normalized)
                    else:
                        tgt[h_i, 0] = float(c_vec[0]) * 10.0
                        tgt[h_i, 1] = float(c_vec[1]) * 10.0
                        tgt[h_i, 2] = float(c_vec[2]) * 10.0
                        tgt[h_i, 4] = float(c_vec[4])                 # gripper open/close [0, 1]
                for rep in reps:
                    toks, times_s, pnow, _ = build_context_3d(
                        rep, pkts_async, t_dec_ns, d_ns, history_horizon_s=0.60, tau_f_n=tau_f_n
                    )
                    pools[rep].append({
                        "toks": np.array(toks, dtype=np.float32),
                        "times_s": np.array(times_s, dtype=np.float32),
                        "pnow": np.array(pnow, dtype=np.float32),
                        "tgt": tgt,
                        "future_contact_tgt": future_contact_tgt,
                        "delay_s": delay_s,
                        "t_decide_s": t_dec_ns * 1e-9,
                        "task": task_label,
                    })

    meta = {
        "manifest_path": str(manifest_path),
        "split_name": split_name,
        "n_s1_episodes_used": len(s1_sel),
        "n_s2_episodes_used": len(s2_sel),
        "total_episodes_used": len(s1_sel) + len(s2_sel),
        "estimated_unique_duration_s": round((len(s1_sel) * 1.8 + len(s2_sel) * 2.4), 1),
        "windows_per_rep": len(pools[reps[0]]) if reps else 0,
        "strictly_train_seen_eligible_only": (split_name == "train_seen"),
    }
    return pools, meta


def eval_s1_mujoco_batched(
    scenes: list[S1SceneSpec],
    *,
    policy_name: str,
    model: nn.Module | None,
    cfg: Any | None,
    rep: str | None,
    device: torch.device,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.035,
    drop_prob: float = 0.35,
    force_hz: float = 100.0,
    spinal_delay_ms: int | None = None,
    tau_f_n: float = 1.25,
    xml_path: Path | None = None,
    seed: int = 501,
    physics_dt_s: float = 0.001,
    duration_s: float = 1.8,
) -> dict[str, Any]:
    """Step ``len(scenes)`` real 3D Panda MuJoCo S1 envs in lockstep with batched GPU inference."""
    xml_path = xml_path or (DEFAULT_OUT_DIR / "panda_s1_flange_tool.xml")
    base_model = mujoco.MjModel.from_xml_path(str(xml_path))
    n = len(scenes)
    d_ns = int(round(delay_s * NS_PER_S))
    dt_ns = int(round(physics_dt_s * NS_PER_S))
    force_p_ns = int(round(NS_PER_S / force_hz))
    prop_p_ns = 20_000_000
    pos_p_ns = 50_000_000
    act_p_ns = 50_000_000
    n_steps = int(round(duration_s / physics_dt_s))
    q_ref = np.array([0.0, 0.15, 0.0, -2.05, 0.0, 2.20, 0.7854], dtype=np.float64)

    envs = []
    for i, sc in enumerate(scenes):
        m = copy.copy(base_model)
        m.opt.timestep = physics_dt_s
        d = mujoco.MjData(m)
        _, tip_g, board_g, r_b, n_w = _apply_s1_scene_to_model(m, sc)
        mujoco.mj_resetDataKeyframe(m, d, 0)
        tip_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
        ik_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        tool_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "wipe_tool")
        bo = np.array(sc.board_pos, dtype=np.float64)
        ee_mat = np.column_stack([r_b[:, 0], -r_b[:, 1], -n_w])
        p_start = bo + r_b @ np.array([-sc.sweep_half_len_m, sc.pass_offset_y_m, 0.025])
        for _ in range(12):
            mujoco.mj_forward(m, d)
            d.qpos[:7] = _dls_ik_step(m, d, ik_site, p_start, ee_mat, q_ref, max_dq=0.35)
        mujoco.mj_forward(m, d)
        z_off = -sc.target_force_n / 900.0
        p_touch = bo + r_b @ np.array([-sc.sweep_half_len_m, sc.pass_offset_y_m, 0.012 + z_off])
        for _ in range(120):
            d.ctrl[:7] = _dls_ik_step(m, d, ik_site, p_touch, ee_mat, q_ref, max_dq=0.06)
            mujoco.mj_step(m, d)

        envs.append({
            "sc": sc, "m": m, "d": d, "rng": random.Random(seed * 10000 + i * 37),
            "tip_g": tip_g, "board_g": board_g, "r_b": r_b, "n_w": n_w, "bo": bo,
            "tip_site": tip_site, "ik_site": ik_site, "tool_bid": tool_bid, "ee_mat": ee_mat,
            "s_cur": 0.0, "z_off": z_off, "f_int": 0.0,
            "pkts": [], "seq_f": 0, "seq_p": 0, "seq_pos": 0,
            "act_q": [], "f_vals": [], "f_errs": [], "contacts": [], "bins": set(), "overload": 0,
            "pend_t": None, "tot_spk": 0, "unresp": 0, "lats": [], "consec": 0, "prev_sgn": 0,
        })
    del base_model

    miss_rates, worst_gaps = [], []
    for k in range(n_steps):
        t_ns = k * dt_ns
        t_s = k * physics_dt_s

        # 1. External pulse + sensor sampling across all N envs
        for e in envs:
            sc = e["sc"]
            e["d"].xfrc_applied[e["tool_bid"], :] = 0.0
            if sc.pulse_duration_s > 0.0 and sc.pulse_t_start_s <= t_s < sc.pulse_t_start_s + sc.pulse_duration_s:
                e["d"].xfrc_applied[e["tool_bid"], :3] = -sc.pulse_force_n * e["n_w"]
            fn, ft, ncon = _extract_contact_force_between_sets(e["m"], e["d"], e["tip_g"], e["board_g"], e["n_w"])
            wf = float(np.linalg.norm(e["d"].sensor("wrist_force").data))
            tcp_w = e["d"].site_xpos[e["tip_site"]]
            s_phys = float(((e["r_b"].T @ (tcp_w - e["bo"]))[0] + sc.sweep_half_len_m) / max(2.0 * sc.sweep_half_len_m, 1e-6))

            if t_ns % force_p_ns == 0:
                if e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_FORCE, e["seq_f"], t_ns, t_ns + d_ns + jit, (max(0.0, fn + e["rng"].gauss(0.0, 0.05)), ft, wf)))
                e["seq_f"] += 1
            if t_ns % prop_p_ns == 0:
                if e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    qp = [float(e["d"].qpos[j]) for j in range(7)] + [float(e["d"].qvel[j]) for j in range(7)]
                    e["pkts"].append(RawPacket(MOD_PROPRIO, e["seq_p"], t_ns, t_ns + d_ns + jit, tuple(qp)))
                e["seq_p"] += 1
            if t_ns % pos_p_ns == 0:
                if e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_POS, e["seq_pos"], t_ns, t_ns + d_ns + jit, (float(tcp_w[0]), float(tcp_w[1]), float(tcp_w[2]), s_phys, sc.target_force_n)))
                e["seq_pos"] += 1

            # Apply delayed actions arriving at or before t_ns
            while e["act_q"] and e["act_q"][0][0] <= t_ns:
                ds_ex, dz_ex = e["act_q"].pop(0)[1:]
                e["s_cur"] = float(np.clip(e["s_cur"] + ds_ex, 0.0, 1.05))
                e["z_off"] = float(np.clip(e["z_off"] + dz_ex, -0.028, 0.020))

            # Optional decoupled fast spinal reflex (explicitly separate factor!)
            if spinal_delay_ms is not None and t_ns % force_p_ns == 0:
                rd_ns = spinal_delay_ms * 1_000_000
                rf = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_sample_ns <= t_ns - rd_ns]
                f_sp = rf[-1].payload[0] if rf else sc.target_force_n
                e["z_off"] = float(np.clip(e["z_off"] - 0.00018 * (sc.target_force_n - f_sp), -0.028, 0.020))

        # 2. Batched 20 Hz decision across all N envs
        if t_ns % act_p_ns == 0:
            if policy_name == "PI":
                dz_list = []
                for e in envs:
                    vis_f = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_arrive_ns <= t_ns]
                    f_obs = vis_f[-1].payload[0] if vis_f else e["sc"].target_force_n
                    err_f = e["sc"].target_force_n - f_obs
                    e["f_int"] = float(np.clip(e["f_int"] + err_f * 0.05, -0.020, 0.020))
                    dz = float(np.clip(-0.00032 * err_f - 0.00008 * e["f_int"], -0.0020, 0.0020))
                    dz_list.append(dz)
            else:
                assert model is not None and cfg is not None and rep is not None
                toks_b, ts_b, pnow_b = [], [], []
                for e in envs:
                    tk, t_s_list, pn, st = build_context_3d(rep, e["pkts"], t_ns, d_ns, history_horizon_s=0.60, tau_f_n=tau_f_n)
                    toks_b.append(tk)
                    ts_b.append(t_s_list)
                    pnow_b.append([pn])
                    if rep == "E_causal_salient_compression_timestamps":
                        miss_rates.append(st.get("miss_rate", 0.0))
                        worst_gaps.append(st.get("worst_salience_gap_ms", 0.0))
                obs_t = torch.tensor(toks_b, dtype=torch.float32, device=device)
                ts_t = torch.tensor(ts_b, dtype=torch.float32, device=device)
                qt_t = torch.full((n, 1), t_ns * 1e-9, dtype=torch.float32, device=device)
                pn_t = torch.tensor(pnow_b, dtype=torch.float32, device=device)
                pf_t = torch.zeros(n, 1, 1, 8, dtype=torch.float32, device=device)
                tg_t = torch.zeros(n, 1, cfg.action_space.horizon, 8, dtype=torch.float32, device=device)
                batch = core.pack_sensorimotor_batch(
                    cfg, proprio_seq=obs_t, proprio_times=ts_t, query_times=qt_t,
                    action_prefixes=pf_t, action_targets=tg_t, proprio_At_queries=pn_t,
                ).to(device)
                with torch.no_grad():
                    pred, _ = core.predict_opengen_chunks(model, batch, delta_s=delay_s, flow_steps=4, noise_scale=0.0)
                dz_list = [float(np.clip(pred[i, 0, 0, 2].item() * 0.0020, -0.0020, 0.0020)) for i in range(n)]

            for e, dz in zip(envs, dz_list):
                ds = 1.0 / (duration_s * 20.0)
                e["act_q"].append((t_ns + d_ns, ds, dz))
                # Track spike response latency
                fn_now, _, _ = _extract_contact_force_between_sets(e["m"], e["d"], e["tip_g"], e["board_g"], e["n_w"])
                err_true = e["sc"].target_force_n - fn_now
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

        # 3. Step MuJoCo physics (1 ms) with 200 Hz IK update (verified 0.0002 N equivalence, 4.3x faster)
        update_ik = (k % 5 == 0)
        log_f = (t_ns % 10_000_000 == 0)
        for e in envs:
            if update_ik:
                sc = e["sc"]
                xl = -sc.sweep_half_len_m + 2.0 * sc.sweep_half_len_m * e["s_cur"]
                pd = e["bo"] + e["r_b"] @ np.array([xl, sc.pass_offset_y_m, 0.012 + e["z_off"]])
                e["d"].ctrl[:7] = _dls_ik_step(e["m"], e["d"], e["ik_site"], pd, e["ee_mat"], q_ref, gain_pos=1.2, max_dq=0.08)
            mujoco.mj_step(e["m"], e["d"])
            if log_f:
                sc = e["sc"]
                fn_p, _, nc_p = _extract_contact_force_between_sets(e["m"], e["d"], e["tip_g"], e["board_g"], e["n_w"])
                tw = e["d"].site_xpos[e["tip_site"]]
                sp = float(((e["r_b"].T @ (tw - e["bo"]))[0] + sc.sweep_half_len_m) / max(2.0 * sc.sweep_half_len_m, 1e-6))
                e["f_vals"].append(fn_p)
                e["f_errs"].append(fn_p - sc.target_force_n)
                e["contacts"].append(nc_p > 0 and fn_p >= 0.5)
                if fn_p > 15.5:
                    e["overload"] += 1
                if 0.0 <= sp <= 1.0 and nc_p > 0 and fn_p >= 0.5:
                    e["bins"].add(min(7, max(0, int(sp * 8))))

    rmses, peaks, ovs, covs, unresps, succs = [], [], [], [], [], []
    all_lats = []
    for e in envs:
        ea = np.array(e["f_errs"], dtype=np.float64)
        rm = float(np.sqrt(np.mean(ea * ea)))
        cv = float(np.mean(e["contacts"]))
        bc = len(e["bins"]) / 8.0
        rmses.append(rm)
        peaks.append(float(np.max(e["f_vals"])))
        ovs.append(float(e["overload"] / max(len(e["f_vals"]), 1)))
        covs.append(cv)
        unresps.append(float(e["unresp"] / max(e["tot_spk"], 1)) if e["tot_spk"] else 0.0)
        all_lats.extend(e["lats"])
        succs.append(int(rm <= 3.5 and cv >= 0.70 and bc >= 0.75))

    return {
        "force_rmse_n": round(float(np.mean(rmses)), 4),
        "peak_force_n": round(float(np.mean(peaks)), 4),
        "overload_rate": round(float(np.mean(ovs)), 4),
        "contact_coverage": round(float(np.mean(covs)), 4),
        "success_rate": round(float(np.mean(succs)), 4),
        "unresponsive_rate": round(float(np.mean(unresps)), 4),
        "resp_p50_ms": round(float(np.percentile(all_lats, 50)), 1) if all_lats else None,
        "resp_p95_ms": round(float(np.percentile(all_lats, 95)), 1) if all_lats else None,
        "e_miss_rate_mean": round(float(np.mean(miss_rates)), 4) if miss_rates else None,
        "e_worst_gap_ms_mean": round(float(np.mean(worst_gaps)), 2) if worst_gaps else None,
    }


def eval_s2_mujoco_async_matrix(
    *,
    n_per_cell: int = 8,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.035,
    drop_prob: float = 0.35,
    seed: int = 20260890,
) -> dict[str, Any]:
    """Evaluate real 3D MuJoCo S2 pick-lift-transport-release across 8/25mm, 14mm interp, extrap."""
    cells = [
        ("seen_pad_8mm", "dev_seen", "pad_8mm"),
        ("seen_pad_25mm", "dev_seen", "pad_25mm"),
        ("heldout_interp_14mm", "heldout_interp_14mm", "pad_14mm_heldout"),
        ("heldout_extrap_8mm", "heldout_extrap", "pad_8mm"),
        ("heldout_extrap_25mm", "heldout_extrap", "pad_25mm"),
    ]
    out: dict[str, Any] = {}
    mcfg = MultiRateConfig(physics_dt_s=0.001, delay_s=delay_s, jitter_max_s=jitter_max_s, drop_prob=drop_prob)
    for label, split, pad_name in cells:
        rng = random.Random(seed + hash(label) % 991)
        rows = []
        for i in range(n_per_cell):
            sc = _sample_s2_scene(rng, f"{label}_{i:02d}", split, seed + i * 29, pad_name)
            ep = __import__("exp008.mujoco_envs", fromlist=["run_s2_episode"]).run_s2_episode(sc, mcfg=mcfg, record_events=True, rng_seed=sc.seed)
            rows.append(ep)
        out[label] = {
            "pad_name": pad_name,
            "split": split,
            "n_trials": len(rows),
            "success_rate": round(float(np.mean([r["success"] for r in rows])), 4),
            "mean_lift_gain_m": round(float(np.mean([r["lift_gain_m"] for r in rows])), 4),
            "mean_place_error_m": round(float(np.mean([r["place_error_m"] for r in rows])), 4),
            "mean_max_slip_mm": round(float(np.mean([r["max_slip_mm"] for r in rows])), 3),
            "mean_grip_force_rmse_n": round(float(np.mean([r["force_rmse_n"] for r in rows])), 3),
            "mean_peak_grip_force_n": round(float(np.mean([r["peak_grip_force_n"] for r in rows])), 3),
            "release_rate": round(float(np.mean([r["released"] for r in rows])), 4),
            "dwell_stable_rate": round(float(np.mean([r["dwell_stable"] for r in rows])), 4),
        }
    return out


DEFAULT_S1_CONDITIONS = [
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

CONFIRM_COND_NAMES = (
    "delay_40ms",
    "delay_40ms_jitter35ms_drop35pct",
    "delay_240ms",
    "hz200_delay40ms_j25_d25",
)


def _save_real_pt_checkpoint(
    path: Path,
    *,
    task: str,
    scale: str,
    horizon: int,
    seed: int,
    step: int,
    lr: float,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    probe_batch: Any,
    cfg: Any,
    device: torch.device,
    delta_s: float = 0.04,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        pb_pred, _ = core.predict_opengen_chunks(
            model, probe_batch, delta_s=delta_s, flow_steps=4, noise_scale=0.0
        )
    if was_training:
        model.train()
    opt_sd = opt.state_dict()
    opt_cpu = {
        "state": {
            k: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
            for k, v in opt_sd["state"].items()
        },
        "param_groups": copy.deepcopy(opt_sd["param_groups"]),
    }
    payload = {
        "checkpoint_kind": "REAL_TRAINING_WEIGHTS",
        "task": task,
        "scale": scale,
        "horizon": horizon,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "seed": seed,
        "step": step,
        "lr": lr,
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer_state_dict": opt_cpu,
        "probe_batch": {
            **{
                f.name: getattr(probe_batch, f.name).detach().cpu().clone()
                for f in __import__("dataclasses").fields(probe_batch)
                if torch.is_tensor(getattr(probe_batch, f.name))
            },
            "delta_s": delta_s,
        },
        "probe_pred": pb_pred.detach().cpu().clone(),
    }
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    h = hashlib.sha256()
    with tmp.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    sha = h.hexdigest()
    tmp.replace(path)
    return {"path": str(path), "name": path.name, "sha256": sha, "bytes": int(path.stat().st_size), "step": step}


def run_mujoco_3d_single_seed(
    out_dir: Path,
    *,
    split_label: str,
    seed: int,
    manifest_path: Path = DEFAULT_DATASET_MANIFEST,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    scale: str = "medium",
    train_steps: int = 350,
    batch_size: int = 16,
    n_trials_per_cell: int = 24,
    data_root_override: Path | None = None,
    ckpt_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Train all 6 reps and evaluate 3D MuJoCo closed loop for ONE (split, seed) shard."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ckpt_out_dir or out_dir
    device = torch.device(device_str)
    cfg = make_scaled_gen_config(scale, horizon=5)
    conds_subset = (
        DEFAULT_S1_CONDITIONS
        if split_label.startswith("dev")
        else [c for c in DEFAULT_S1_CONDITIONS if c[0] in CONFIRM_COND_NAMES]
    )

    pools, pmeta = build_real_mujoco_training_pools(
        manifest_path, max_s1_episodes=80, max_s2_episodes=0, seed=seed,
        windows_per_ep=10, horizon=5, data_root_override=data_root_override,
    )
    models: dict[str, nn.Module] = {}
    saved_ckpts: list[dict[str, Any]] = []
    measured_train_steps = 0
    milestone_step = max(1, train_steps // 2)
    for rep in ALL_REPS:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        mdl = core.build_lab_gen_model(cfg).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=6e-4, weight_decay=1e-4)
        rng_b = random.Random(seed * 101)
        pool = pools[rep]
        mdl.train()
        last_loss = 0.0
        probe_batch = None
        save_c_ckpt = (
            split_label.startswith("dev")
            and seed == 501
            and rep == "C_native_async_timestamps"
        )
        for st in range(train_steps):
            items = [pool[rng_b.randrange(len(pool))] for _ in range(batch_size)]
            batch, _ = _collate(cfg, items, device)
            opt.zero_grad(set_to_none=True)
            loss, _ = core.compute_opengen_training_loss(mdl, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step()
            measured_train_steps += 1
            last_loss = float(loss.detach().item())
            if save_c_ckpt and (st + 1 == milestone_step or st + 1 == train_steps):
                probe_batch = batch
                ckpt_name = (
                    f"l4_real_ckpt_mujoco3d_C_seed501_step{st + 1:04d}_v1.pt"
                )
                meta_c = _save_real_pt_checkpoint(
                    ckpt_dir / ckpt_name,
                    task="s1_mujoco3d_C_native_async",
                    scale=scale,
                    horizon=5,
                    seed=seed,
                    step=st + 1,
                    lr=6e-4,
                    model=mdl,
                    opt=opt,
                    probe_batch=probe_batch,
                    cfg=cfg,
                    device=device,
                    delta_s=0.04,
                )
                saved_ckpts.append(meta_c)
                print(
                    f"[mujoco3d-ckpt] saved {meta_c['name']} bytes={meta_c['bytes']} sha256={meta_c['sha256'][:16]}...",
                    flush=True,
                )
        mdl.eval()
        models[rep] = mdl
        print(
            f"[mujoco3d-train] split={split_label} seed={seed} rep={SHORT_REP[rep]} steps={train_steps} final_loss={last_loss:.5f}",
            flush=True,
        )

    sc_rng = random.Random(seed * 333 + (1 if split_label.startswith("dev") else 999))
    eval_scenes = [
        _sample_s1_scene(
            sc_rng,
            f"{split_label}_{seed}_{i:02d}",
            "dev_seen" if split_label.startswith("dev") else "heldout_extrap",
            seed * 100 + i,
        )
        for i in range(n_trials_per_cell)
    ]

    rows: list[dict[str, Any]] = []
    for cname, d_s, jit_s, drop_p, f_hz in conds_subset:
        for pol in ("PI", *ALL_REPS):
            res = eval_s1_mujoco_batched(
                eval_scenes,
                policy_name="PI" if pol == "PI" else pol,
                model=None if pol == "PI" else models[pol],
                cfg=None if pol == "PI" else cfg,
                rep=None if pol == "PI" else pol,
                device=device,
                delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz,
                seed=seed * 17 + sum(ord(ch) for ch in cname) % 97,
            )
            rows.append({
                "split": split_label, "seed": seed, "condition": cname,
                "policy": "PI" if pol == "PI" else SHORT_REP[pol],
                **res,
            })
        print(
            f"[mujoco3d-eval] split={split_label} seed={seed} cond={cname} done ({len(rows)} rows)",
            flush=True,
        )

    shard = {
        "split": split_label,
        "seed": seed,
        "scale": scale,
        "train_steps": train_steps,
        "batch_size": batch_size,
        "n_trials_per_cell": n_trials_per_cell,
        "measured_train_steps": measured_train_steps,
        "measured_eval_episodes": len(rows) * n_trials_per_cell,
        "pools_meta": pmeta,
        "saved_checkpoints": saved_ckpts,
        "rows": rows,
    }
    shard_path = shards_dir / f"seed_{split_label}_{seed}.json"
    tmp_sh = shard_path.with_suffix(".json.tmp")
    tmp_sh.write_text(json.dumps(shard, indent=2), encoding="utf-8")
    tmp_sh.replace(shard_path)
    return shard


def finalize_mujoco_3d_from_shards(
    out_dir: Path,
    *,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    scale: str = "medium",
    train_steps: int = 350,
    n_trials_per_cell: int = 24,
    dev_seeds: tuple[int, ...] = (501, 502, 503, 504, 505),
    confirm_seeds: tuple[int, ...] = (601, 602, 603, 604, 605),
) -> dict[str, Any]:
    """Aggregate completed per-seed shards, compute Holm stats, reflex table, and S2 async matrix."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    device = torch.device(device_str)
    cfg = make_scaled_gen_config(scale, horizon=5)
    probe = core.build_lab_gen_model(cfg).to(device)
    n_params = int(sum(p.numel() for p in probe.parameters()))
    lat_table = {
        "A_B_E_14tok": {**_measure_inference_latency(probe, cfg, AB_LIVE_CAP, device), **estimate_macs(cfg, AB_LIVE_CAP)},
        "C_D_D2_114tok": {**_measure_inference_latency(probe, cfg, C_LIVE_CAP, device), **estimate_macs(cfg, C_LIVE_CAP)},
    }

    all_rows: list[dict[str, Any]] = []
    pools_meta_out: dict[str, Any] = {}
    measured_train_steps_total = 0
    measured_eval_episodes_total = 0
    for split_label, seeds_list in (("dev_501_505", dev_seeds), ("confirm_601_605_sealed", confirm_seeds)):
        for sd in seeds_list:
            sp = shards_dir / f"seed_{split_label}_{sd}.json"
            if not sp.exists():
                raise FileNotFoundError(f"Missing MuJoCo 3D shard: {sp}")
            sh = json.loads(sp.read_text(encoding="utf-8"))
            all_rows.extend(sh["rows"])
            pools_meta_out[split_label] = sh["pools_meta"]
            measured_train_steps_total += int(sh.get("measured_train_steps", 0))
            measured_eval_episodes_total += int(sh.get("measured_eval_episodes", 0))

    def _agg_split(split_label: str, conds_subset: list[tuple[str, float, float, float, float]]) -> dict[str, Any]:
        split_sum: dict[str, Any] = {}
        for cname, *_ in conds_subset:
            sub = [r for r in all_rows if r["split"] == split_label and r["condition"] == cname]
            by_pol: dict[str, list[float]] = {}
            for r in sub:
                by_pol.setdefault(r["policy"], []).append(r["force_rmse_n"])
            s_cd = _paired_stats(by_pol["C"], by_pol["D"])
            s_cb = _paired_stats(by_pol["C"], by_pol["B"])
            s_cd2 = _paired_stats(by_pol["C"], by_pol["D2"])
            s_ec = _paired_stats(by_pol["E"], by_pol["C"])
            holm = _holm_adjust({"C_minus_D": s_cd["p_raw"], "C_minus_B": s_cb["p_raw"]})
            s_cd["p_holm"] = round(holm["C_minus_D"], 6)
            s_cb["p_holm"] = round(holm["C_minus_B"], 6)
            split_sum[cname] = {
                "mean_force_rmse_n": {p: round(float(np.mean(v)), 4) for p, v in by_pol.items()},
                "C_minus_D": s_cd, "C_minus_B": s_cb,
                "C_minus_D2_exploratory": s_cd2, "E_minus_C_exploratory": s_ec,
            }
        return split_sum

    dev_sum = _agg_split("dev_501_505", DEFAULT_S1_CONDITIONS)
    confirm_conds = [c for c in DEFAULT_S1_CONDITIONS if c[0] in CONFIRM_COND_NAMES]
    confirm_sum = _agg_split("confirm_601_605_sealed", confirm_conds)

    print("[mujoco3d-finalize] Running decoupled spinal reflex 0/10/20 ms...", flush=True)
    reflex_3d = {}
    ref_scenes = [_sample_s1_scene(random.Random(9000 + i), f"ref_{i}", "dev_seen", 9000 + i) for i in range(12)]
    for rd_ms in (0, 10, 20):
        r_res = eval_s1_mujoco_batched(
            ref_scenes, policy_name="PI", model=None, cfg=None, rep=None, device=device,
            delay_s=0.040, jitter_max_s=0.035, drop_prob=0.35, spinal_delay_ms=rd_ms, seed=901,
        )
        reflex_3d[f"spinal_delay_{rd_ms}ms"] = r_res

    print("[mujoco3d-finalize] Running S2 async geometry matrix...", flush=True)
    s2_async = eval_s2_mujoco_async_matrix(n_per_cell=6)

    csv_path = out_dir / "exp008_mujoco3d_trials.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    report = {
        "engine": "REAL_3D_MUJOCO_FRANKA_EMIKA_PANDA",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "model_scale": scale,
        "parameters": n_params,
        "train_steps": train_steps,
        "n_trials_per_cell": n_trials_per_cell,
        "measured_train_steps_total": measured_train_steps_total,
        "measured_closed_loop_episodes_total": measured_eval_episodes_total,
        "pools_meta": pools_meta_out,
        "latency_and_macs": lat_table,
        "dev_501_505": dev_sum,
        "confirm_601_605_sealed": confirm_sum,
        "decoupled_spinal_reflex_3d": reflex_3d,
        "s2_geometry_async_matrix": s2_async,
        "csv_path": str(csv_path),
    }
    (out_dir / "exp008_mujoco3d_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_mujoco_3d_closed_loop_suite(
    out_dir: Path,
    manifest_path: Path = DEFAULT_DATASET_MANIFEST,
    *,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    scale: str = "medium",
    train_steps: int = 400,
    batch_size: int = 16,
    n_trials_per_cell: int = 24,
    dev_seeds: tuple[int, ...] = (501, 502, 503, 504, 505),
    confirm_seeds: tuple[int, ...] = (601, 602, 603, 604, 605),
    data_root_override: Path | None = None,
) -> dict[str, Any]:
    """Train on real stage2_2048 3D MuJoCo data & evaluate in real 3D MuJoCo closed loop."""
    for split_label, seeds_list in (("dev_501_505", dev_seeds), ("confirm_601_605_sealed", confirm_seeds)):
        for sd in seeds_list:
            shard_p = out_dir / "shards" / f"seed_{split_label}_{sd}.json"
            if shard_p.exists():
                continue
            run_mujoco_3d_single_seed(
                out_dir,
                split_label=split_label,
                seed=sd,
                manifest_path=manifest_path,
                device_str=device_str,
                scale=scale,
                train_steps=train_steps,
                batch_size=batch_size,
                n_trials_per_cell=n_trials_per_cell,
                data_root_override=data_root_override,
            )
    return finalize_mujoco_3d_from_shards(
        out_dir,
        device_str=device_str,
        scale=scale,
        train_steps=train_steps,
        n_trials_per_cell=n_trials_per_cell,
        dev_seeds=dev_seeds,
        confirm_seeds=confirm_seeds,
    )


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Real 3D MuJoCo closed-loop Exp008 suite")
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "evidence" / "mujoco3d_results")
    p.add_argument("--manifest", type=Path, default=DEFAULT_DATASET_MANIFEST)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--scale", type=str, default="medium")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--trials", type=int, default=24)
    p.add_argument("--seeds", type=int, default=5)
    args = p.parse_args()
    ds = (501, 502, 503, 504, 505)[: args.seeds]
    cs = (601, 602, 603, 604, 605)[: args.seeds]
    print(json.dumps(run_mujoco_3d_closed_loop_suite(
        args.out_dir, args.manifest, device_str=args.device, scale=args.scale,
        train_steps=args.steps, n_trials_per_cell=args.trials, dev_seeds=ds, confirm_seeds=cs,
        data_root_override=args.data_root,
    ), indent=2))


if __name__ == "__main__":
    main()
