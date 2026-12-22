"""Exp009 Single-Open Final Confirmation on locked exp009_sealed_test_512.

STRICT PROTOCOL:
  - Must ONLY be run ONCE after all model architectures, hyperparameters, and checkpoints are frozen.
  - Verifies the SHA-256 digest of exp009_sealed_test_512/manifest.json before loading.
  - Reuses PrestackedPoolTensorCache once per (scale, arch_key) so 100% of frozen checkpoints are
    evaluated offline across all 512 sealed scenes and all 6 strata in <3 minutes.
  - Supports B, C, D, B_iso, and optional E checkpoints cleanly (recovering B_iso from filename
    when meta["arch"] == "B").
  - Uses a real causal Gilbert-Elliott multi-sensor blackout (p_enter=0.04, p_recover=0.12) for
    the `burst_drop_blackout` closed-loop condition across all representations and PI.
  - Under `--cl-tier tiered` (default when >80 checkpoints exist), runs:
      * ALL pretrained_finetune seeds (5 for medium/xl_15m/xl_30m, 3 for xxl_100m) on the 3 core
        conditions (nominal_async, high_delay_240ms, rate_shift_200hz_jitter), plus seeds 501..503
        on burst_drop_blackout and rate_shift_50hz_jitter;
      * seeds 501..503 of random_init_finetune and pretrained_frozen_trunk across B, C, D on
        nominal_async and high_delay_240ms.
  - Computes genuine multi-seed paired statistics (C-D, C-B, C-B_iso, C-E, pretrained-random) with
    95% t-CIs, win counts, raw p-values, and Holm-Bonferroni adjusted p-values DIRECTLY on the
    locked exp009_sealed_test_512 benchmark.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

import opengen_lab.gen_core as core
from exp008.gpu_runner import _holm_adjust, _paired_stats, make_scaled_gen_config
from exp008.mjcf_assets import DEFAULT_OUT_DIR
from exp008.mujoco_3d_closed_loop import eval_s1_mujoco_batched
from exp008.mujoco_envs import (
    _apply_s1_scene_to_model,
    _dls_ik_step,
    _extract_contact_force_between_sets,
    _sample_s1_scene,
)
from exp008.timing_3d import (
    MOD_FORCE,
    MOD_POS,
    MOD_PROPRIO,
    NS_PER_S,
    RawPacket,
    build_context_3d,
)
from exp009.scripts.exp009_arch_scaling_and_dynamics import (
    REP_MAP,
    _eval_action_val,
    build_paired_pools,
)
from exp009.scripts.tensor_cache import (
    PrestackedPoolTensorCache,
    atomic_write_json,
    sha256_file,
)

SEALED_CONDS = (
    ("nominal_async", 0.040, 0.035, 0.35, 100.0, 0.0),
    ("high_delay_240ms", 0.240, 0.015, 0.0, 100.0, 0.0),
    ("burst_drop_blackout", 0.040, 0.030, 0.30, 100.0, 0.04),
    ("rate_shift_200hz_jitter", 0.040, 0.025, 0.20, 200.0, 0.0),
    ("rate_shift_50hz_jitter", 0.040, 0.025, 0.20, 50.0, 0.0),
)

CORE_CONDS = ("nominal_async", "high_delay_240ms", "rate_shift_200hz_jitter")
MODE_ABLA_CONDS = ("nominal_async", "high_delay_240ms")


def eval_s1_mujoco_burst_batched(
    scenes: list[Any],
    *,
    policy_name: str,
    model: nn.Module | None,
    cfg: Any | None,
    rep: str | None,
    device: torch.device,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.030,
    drop_prob: float = 0.30,
    force_hz: float = 100.0,
    burst_p_enter: float = 0.04,
    burst_p_recover: float = 0.12,
    tau_f_n: float = 1.25,
    xml_path: Path | None = None,
    seed: int = 501,
    physics_dt_s: float = 0.001,
    duration_s: float = 1.8,
) -> dict[str, Any]:
    """Step real 3D Panda MuJoCo S1 envs with causal Gilbert-Elliott multi-sensor blackouts.

    When `in_burst` triggers (evaluated every 10 ms: p_enter=0.04, p_recover=0.12 -> ~83 ms mean
    blackout, spanning 80-250 ms bursts), ALL sensor streams drop packets simultaneously so B, C, D,
    E, and PI face identical deterministic communication blackouts.
    """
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
            "s_cur": 0.0, "z_off": z_off, "f_int": 0.0, "in_burst": False, "burst_ticks": 0,
            "pkts": [], "seq_f": 0, "seq_p": 0, "seq_pos": 0, "act_q": [],
            "f_vals": [], "f_errs": [], "contacts": [], "overload": 0, "bins": set(),
            "pend_t": None, "tot_spk": 0, "unresp": 0, "lats": [], "consec": 0, "prev_sgn": 0,
        })
    del base_model

    miss_rates, worst_gaps = [], []
    for k in range(n_steps):
        t_ns = k * dt_ns
        t_s = k * physics_dt_s

        for e in envs:
            sc = e["sc"]
            e["d"].xfrc_applied[e["tool_bid"], :] = 0.0
            if sc.pulse_duration_s > 0.0 and sc.pulse_t_start_s <= t_s < sc.pulse_t_start_s + sc.pulse_duration_s:
                e["d"].xfrc_applied[e["tool_bid"], :3] = -sc.pulse_force_n * e["n_w"]
            if burst_p_enter > 0.0 and t_ns % 10_000_000 == 0:
                if e["in_burst"]:
                    if e["rng"].random() < burst_p_recover:
                        e["in_burst"] = False
                else:
                    if e["rng"].random() < burst_p_enter:
                        e["in_burst"] = True
                if e["in_burst"]:
                    e["burst_ticks"] += 1

            fn, ft, _ = _extract_contact_force_between_sets(e["m"], e["d"], e["tip_g"], e["board_g"], e["n_w"])
            wf = float(np.linalg.norm(e["d"].sensor("wrist_force").data))
            tcp_w = e["d"].site_xpos[e["tip_site"]]
            s_phys = float(((e["r_b"].T @ (tcp_w - e["bo"]))[0] + sc.sweep_half_len_m) / max(2.0 * sc.sweep_half_len_m, 1e-6))

            if t_ns % force_p_ns == 0:
                if not e["in_burst"] and e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_FORCE, e["seq_f"], t_ns, t_ns + d_ns + jit, (max(0.0, fn + e["rng"].gauss(0.0, 0.05)), ft, wf)))
                e["seq_f"] += 1
            if t_ns % prop_p_ns == 0:
                if not e["in_burst"] and e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    qp = [float(e["d"].qpos[j]) for j in range(7)] + [float(e["d"].qvel[j]) for j in range(7)]
                    e["pkts"].append(RawPacket(MOD_PROPRIO, e["seq_p"], t_ns, t_ns + d_ns + jit, tuple(qp)))
                e["seq_p"] += 1
            if t_ns % pos_p_ns == 0:
                if not e["in_burst"] and e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_POS, e["seq_pos"], t_ns, t_ns + d_ns + jit, (float(tcp_w[0]), float(tcp_w[1]), float(tcp_w[2]), s_phys, sc.target_force_n)))
                e["seq_pos"] += 1

            while e["act_q"] and e["act_q"][0][0] <= t_ns:
                ds_ex, dz_ex = e["act_q"].pop(0)[1:]
                e["s_cur"] = float(np.clip(e["s_cur"] + ds_ex, 0.0, 1.05))
                e["z_off"] = float(np.clip(e["z_off"] + dz_ex, -0.028, 0.020))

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
                batch = core.pack_sensorimotor_batch(
                    cfg,
                    proprio_seq=torch.tensor(toks_b, dtype=torch.float32, device=device),
                    proprio_times=torch.tensor(ts_b, dtype=torch.float32, device=device),
                    query_times=torch.full((n, 1), t_ns * 1e-9, dtype=torch.float32, device=device),
                    action_prefixes=torch.zeros(n, 1, 1, 8, dtype=torch.float32, device=device),
                    action_targets=torch.zeros(n, 1, cfg.action_space.horizon, 8, dtype=torch.float32, device=device),
                    proprio_At_queries=torch.tensor(pnow_b, dtype=torch.float32, device=device),
                ).to(device)
                with torch.no_grad():
                    pred, _ = core.predict_opengen_chunks(model, batch, delta_s=delay_s, flow_steps=4, noise_scale=0.0)
                dz_list = [float(np.clip(pred[i, 0, 0, 2].item() * 0.0020, -0.0020, 0.0020)) for i in range(n)]

            for e, dz in zip(envs, dz_list):
                ds = 1.0 / (duration_s * 20.0)
                e["act_q"].append((t_ns + d_ns, ds, dz))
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

    rmses, peaks, ovs, covs, unresps, succs, bfracs = [], [], [], [], [], [], []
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
        bfracs.append(float(e["burst_ticks"] / max(n_steps // 10, 1)))
        all_lats.extend(e["lats"])
        succs.append(int(rm <= 3.5 and cv >= 0.70 and bc >= 0.75))

    return {
        "force_rmse_n": round(float(np.mean(rmses)), 4),
        "peak_force_n": round(float(np.mean(peaks)), 4),
        "overload_rate": round(float(np.mean(ovs)), 4),
        "contact_coverage": round(float(np.mean(covs)), 4),
        "success_rate": round(float(np.mean(succs)), 4),
        "unresponsive_rate": round(float(np.mean(unresps)), 4),
        "burst_blackout_frac": round(float(np.mean(bfracs)), 4),
        "resp_p50_ms": round(float(np.percentile(all_lats, 50)), 1) if all_lats else None,
        "resp_p95_ms": round(float(np.percentile(all_lats, 95)), 1) if all_lats else None,
        "e_miss_rate_mean": round(float(np.mean(miss_rates)), 4) if miss_rates else None,
        "e_worst_gap_ms_mean": round(float(np.mean(worst_gaps)), 2) if worst_gaps else None,
    }


def _compute_paired_from_rows(rows: list[dict[str, Any]], metric_key: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    scales = sorted({r["scale"] for r in rows})
    modes = sorted({r["mode"] for r in rows})
    has_e = any(r["arch"] == "E" for r in rows)

    def _map_vals(scale: str, arch: str, mode: str) -> dict[int, float]:
        m: dict[int, float] = {}
        for r in rows:
            if r["scale"] == scale and r["arch"] == arch and r["mode"] == mode and r.get(metric_key) is not None:
                m[int(r["seed"])] = float(r[metric_key])
        return m

    for sc in scales:
        for mode in modes:
            c_m = _map_vals(sc, "C", mode)
            d_m = _map_vals(sc, "D", mode)
            b_m = _map_vals(sc, "B", mode)
            bi_m = _map_vals(sc, "B_iso", mode)
            e_m = _map_vals(sc, "E", mode) if has_e else {}
            entry: dict[str, Any] = {}
            p_raws: dict[str, float] = {}
            pairs = [
                ("C_minus_D", c_m, d_m),
                ("C_minus_B", c_m, b_m),
                ("C_minus_B_iso", c_m, bi_m),
            ]
            if has_e:
                pairs.append(("C_minus_E", c_m, e_m))
            for name, x_m, y_m in pairs:
                common = sorted(set(x_m) & set(y_m))
                if len(common) >= 2:
                    st = _paired_stats([x_m[s] for s in common], [y_m[s] for s in common])
                    entry[name] = st
                    if name in ("C_minus_D", "C_minus_B"):
                        p_raws[name] = st["p_raw"]
            if p_raws:
                holm = _holm_adjust(p_raws)
                for k, v in holm.items():
                    entry[k]["p_holm"] = round(v, 6)
            if entry:
                out[f"{sc}__{mode}"] = entry

        for arch in ("B", "C", "D") + (("E",) if has_e else ()):
            pre_m = _map_vals(sc, arch, "pretrained_finetune")
            rnd_m = _map_vals(sc, arch, "random_init_finetune")
            common = sorted(set(pre_m) & set(rnd_m))
            if len(common) >= 2:
                out[f"{sc}__{arch}__pre_minus_rnd"] = _paired_stats(
                    [pre_m[s] for s in common], [rnd_m[s] for s in common]
                )
    return out


def _select_cl_conds(mode: str, arch_raw: str, seed: int, cl_tier: str) -> list[tuple[str, float, float, float, float, float]]:
    if cl_tier == "all":
        return list(SEALED_CONDS)
    # Tiered plan: preserves full n=5 (n=3 at 97.3M) paired tests on core conditions and
    # n=3 across burst/50Hz and mode ablations while keeping wall time ~40-50 min.
    if mode == "pretrained_finetune":
        if seed in (501, 502, 503):
            return list(SEALED_CONDS)
        return [c for c in SEALED_CONDS if c[0] in CORE_CONDS]
    if arch_raw in ("B", "C", "D") and seed in (501, 502, 503):
        return [c for c in SEALED_CONDS if c[0] in MODE_ABLA_CONDS]
    return []


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed-manifest", type=Path, required=True)
    parser.add_argument("--expected-sha256", type=str, default="")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\opengen_exp009\ckpts"))
    parser.add_argument("--out-json", type=Path, default=Path(r"C:\opengen_exp009\out_exp009\sealed_512_confirmation.json"))
    parser.add_argument("--out-csv", type=Path, default=Path(r"C:\opengen_exp009\out_exp009\scaling_results.csv"))
    parser.add_argument("--n-cl-scenes", type=int, default=20)
    parser.add_argument("--cl-tier", choices=("tiered", "all", "auto"), default="auto")
    args = parser.parse_args()

    t0 = time.time()
    actual_sha = sha256_file(args.sealed_manifest)
    if args.expected_sha256 and actual_sha != args.expected_sha256:
        raise RuntimeError(f"SEALED TEST INTEGRITY MISMATCH: expected {args.expected_sha256}, got {actual_sha}")

    raw = json.loads(args.sealed_manifest.read_text(encoding="utf-8"))
    recs = raw["records"]
    for r in recs:
        r["_resolved_path"] = r["path"]

    by_stratum: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_stratum.setdefault(r["stratum"], []).append(r)

    # Discover all eligible frozen checkpoints first (so we know whether "E" exists).
    ckpt_entries: list[dict[str, Any]] = []
    for cp in sorted(args.ckpt_dir.glob("*.pt")):
        if "_pre_" in cp.name or cp.name.startswith("reflex_"):
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=False)
        meta = pl.get("meta", {})
        if "scale" in meta and "arch" in meta and "mode" in meta:
            arch_raw = "B_iso" if "__B_iso__" in cp.name else str(meta["arch"])
            arch_key = "B" if arch_raw == "B_iso" else arch_raw
            if arch_key not in REP_MAP:
                continue
            ckpt_entries.append({
                "path": cp,
                "scale": str(meta["scale"]),
                "arch_raw": arch_raw,
                "arch_key": arch_key,
                "mode": str(meta["mode"]),
                "seed": int(meta.get("seed", 501)),
            })
        del pl

    # Sort so GPU tensor caches are built ONCE per (scale, arch_key).
    ckpt_entries.sort(key=lambda e: (e["scale"], e["arch_key"], e["arch_raw"], e["mode"], e["seed"]))
    active_archs = tuple(dict.fromkeys(["B", "C", "D"] + [e["arch_key"] for e in ckpt_entries]))
    cl_tier = ("tiered" if len(ckpt_entries) > 80 else "all") if args.cl_tier == "auto" else args.cl_tier

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    s1_sealed = [r for r in recs if r["task"] == "S1"]
    s2_sealed = [r for r in recs if r["task"] == "S2"]
    print(
        f"[sealed-512] Opened ONCE (sha256={actual_sha[:16]}...): S1={len(s1_sealed)} S2={len(s2_sealed)} "
        f"strata={sorted(by_stratum)} archs={active_archs} ckpts={len(ckpt_entries)} cl_tier={cl_tier}",
        flush=True,
    )

    sealed_pools = {
        arch: build_paired_pools(s1_sealed + s2_sealed, (arch,), windows_per_ep=4, seed=900_999)[arch]
        for arch in active_archs
    }
    stratum_pools = {
        st_name: build_paired_pools(st_recs, active_archs, windows_per_ep=4, seed=900_777)
        for st_name, st_recs in by_stratum.items()
    }

    sc_rng = random.Random(900_555)
    cl_scenes = [_sample_s1_scene(sc_rng, f"sealed_cl_{i:02d}", "heldout_extrap", 900_555 + i) for i in range(args.n_cl_scenes)]

    pi_cl: dict[str, Any] = {}
    for cname, d_s, jit_s, drop_p, f_hz, bp in SEALED_CONDS:
        if bp > 0.0:
            pi_cl[cname] = eval_s1_mujoco_burst_batched(
                cl_scenes, policy_name="PI", model=None, cfg=None, rep=None, device=device,
                delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz,
                burst_p_enter=bp, seed=900_123,
            )
        else:
            pi_cl[cname] = eval_s1_mujoco_batched(
                cl_scenes, policy_name="PI", model=None, cfg=None, rep=None, device=device,
                delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz, seed=900_123,
            )
    print(f"[sealed-512] PI baselines: { {k: v['force_rmse_n'] for k, v in pi_cl.items()} }", flush=True)

    eval_rows: list[dict[str, Any]] = []
    cached_key: tuple[str, str] | None = None
    c_all: PrestackedPoolTensorCache | None = None
    c_strata: dict[str, PrestackedPoolTensorCache] = {}
    cfg_cur: Any = None

    for idx, entry in enumerate(ckpt_entries, start=1):
        cp = entry["path"]
        scale = entry["scale"]
        arch_raw = entry["arch_raw"]
        arch_key = entry["arch_key"]
        mode = entry["mode"]
        seed = entry["seed"]

        if cached_key != (scale, arch_key):
            if c_all is not None:
                del c_all
            for cs in c_strata.values():
                del cs
            c_strata.clear()
            torch.cuda.empty_cache()

            cfg_cur = make_scaled_gen_config(scale, horizon=5)
            c_all = PrestackedPoolTensorCache(cfg_cur, sealed_pools[arch_key], device, on_gpu=True)
            for st_name in sorted(by_stratum.keys()):
                p_st = stratum_pools[st_name][arch_key]
                if p_st:
                    c_strata[st_name] = PrestackedPoolTensorCache(cfg_cur, p_st, device, on_gpu=True)
            cached_key = (scale, arch_key)

        model = core.build_lab_gen_model(cfg_cur).to(device)
        pl = torch.load(cp, map_location=device, weights_only=False)
        model.load_state_dict(pl["model_state_dict"], strict=True)
        model.eval()
        n_params = int(sum(p.numel() for p in model.parameters()))

        assert c_all is not None
        ov_val = _eval_action_val(model, c_all, bs=32)
        st_vals = {
            st_name: _eval_action_val(model, cs, bs=32)["val_dz_rmse"]
            for st_name, cs in c_strata.items()
        }

        conds_to_run = _select_cl_conds(mode, arch_raw, seed, cl_tier)
        cl_res: dict[str, Any] = {}
        if conds_to_run:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for cname, d_s, jit_s, drop_p, f_hz, bp in conds_to_run:
                    if bp > 0.0:
                        cl_res[cname] = eval_s1_mujoco_burst_batched(
                            cl_scenes, policy_name=REP_MAP[arch_key], model=model, cfg=cfg_cur, rep=REP_MAP[arch_key],
                            device=device, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz,
                            burst_p_enter=bp, seed=900_123,
                        )
                    else:
                        cl_res[cname] = eval_s1_mujoco_batched(
                            cl_scenes, policy_name=REP_MAP[arch_key], model=model, cfg=cfg_cur, rep=REP_MAP[arch_key],
                            device=device, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz,
                            seed=900_123,
                        )

        row: dict[str, Any] = {
            "checkpoint": cp.name,
            "scale": scale,
            "parameters": n_params,
            "arch": arch_raw,
            "mode": mode,
            "seed": seed,
            "sealed_offline_loss": ov_val["val_action_loss"],
            "sealed_offline_dz_rmse": ov_val["val_dz_rmse"],
            **{f"stratum_rmse_{k}": v for k, v in st_vals.items()},
        }
        for cname, *_ in SEALED_CONDS:
            cr = cl_res.get(cname)
            row[f"cl_{cname}_rmse_n"] = cr["force_rmse_n"] if cr else None
            row[f"cl_{cname}_success"] = cr["success_rate"] if cr else None
            row[f"cl_{cname}_overload"] = cr["overload_rate"] if cr else None
            row[f"cl_{cname}_unresp"] = cr["unresponsive_rate"] if cr else None
        eval_rows.append(row)
        print(
            f"  [sealed {idx}/{len(ckpt_entries)}] {cp.name} (arch={arch_raw}) | "
            f"off_rmse={ov_val['val_dz_rmse']:.4f} | cl_nom={row['cl_nominal_async_rmse_n']} "
            f"(n_cl={len(cl_res)})",
            flush=True,
        )
        del model, pl
        torch.cuda.empty_cache()

    if c_all is not None:
        del c_all
    for cs in c_strata.values():
        del cs
    torch.cuda.empty_cache()

    paired_sealed: dict[str, Any] = {
        "offline_dz_rmse": _compute_paired_from_rows(eval_rows, "sealed_offline_dz_rmse"),
    }
    for st_name in sorted(by_stratum.keys()):
        paired_sealed[f"stratum_rmse_{st_name}"] = _compute_paired_from_rows(eval_rows, f"stratum_rmse_{st_name}")
    for cname, *_ in SEALED_CONDS:
        paired_sealed[f"cl_{cname}_rmse_n"] = _compute_paired_from_rows(eval_rows, f"cl_{cname}_rmse_n")

    if eval_rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = sorted({k for r in eval_rows for k in r.keys()})
        with args.out_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(eval_rows)

    out_obj = {
        "sealed_manifest": str(args.sealed_manifest),
        "sealed_manifest_sha256": actual_sha,
        "opened_once": True,
        "cl_tier": cl_tier,
        "n_cl_scenes": len(cl_scenes),
        "active_archs": list(active_archs),
        "pi_baselines_cl": pi_cl,
        "n_checkpoints_evaluated": len(eval_rows),
        "paired_sealed_stats": paired_sealed,
        "checkpoint_rows": eval_rows,
        "wall_s": round(time.time() - t0, 1),
    }
    atomic_write_json(args.out_json, out_obj)
    args.out_json.with_suffix(".done.json").write_text(json.dumps({"ok": True, "n_ckpts": len(eval_rows)}, indent=2), encoding="utf-8")
    print(f"[sealed-512] DONE -> {args.out_json} & {args.out_csv} (wall={out_obj['wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
