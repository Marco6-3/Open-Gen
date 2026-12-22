"""Exp009 Q3 & Q5: Trunk-Reflex Information Fusion Mechanisms in 3D MuJoCo.

Compares 4 fusion designs between the unified 20 Hz trunk (C_native_async_timestamps)
and the fast 100 Hz spinal reflex loop (realistic 10 ms sensor age) vs PI_20hz & PI_spinal_10ms:
  - F0_trunk_only_20hz: Standard Open-Gen trunk + ActionExpert at 20 Hz (ReflexHead disabled)
  - F1_unconditioned_reflex_100hz: 100 Hz ReflexHead using ONLY fast proprio/force (action_hidden zeroed)
  - F2_gen_conditioned_reflex_100hz: Standard Open-Gen ReflexHead conditioned on [action_hidden, embodiment, planned]
  - F3_innovation_gated_fusion_100hz: Trunk predicts expected normal contact force F_hat; a learned
    latency-aware gate g(delta, |F_fast - F_hat|) modulates the 100 Hz ReflexHead residual so
    steady-state tracking follows the trunk while sudden bumps/pulses trigger fast compliance
    without double-integrator oscillation at 240 ms delay!
"""

from __future__ import annotations

import argparse
import copy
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
import torch.nn.functional as F

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

import opengen_lab.gen_core as core
from exp008.gpu_runner import make_scaled_gen_config
from exp008.mjcf_assets import DEFAULT_OUT_DIR
from exp008.mujoco_3d_closed_loop import _re_timestamp_packets_async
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
    _build_latest_pnow,
    build_context_3d,
    dedup_and_filter_causal,
    load_packets_from_npz,
)
from exp009.scripts.exp009_arch_scaling_and_dynamics import (
    _cosine_lr,
    load_combined_records,
)
from exp009.scripts.tensor_cache import (
    PrestackedPoolTensorCache,
    atomic_write_json,
    set_all_seeds,
    should_stop,
)

REP_C = "C_native_async_timestamps"
FUSION_MODES = (
    "F0_trunk_only_20hz",
    "F1_unconditioned_reflex_100hz",
    "F2_gen_conditioned_reflex_100hz",
    "F3_innovation_gated_fusion_100hz",
)
TEST_CONDS = (
    ("delay_40ms_jitter35ms_drop35pct", 0.040, 0.035, 0.35, 100.0, 0.0),
    ("delay_240ms", 0.240, 0.0, 0.0, 100.0, 0.0),
    ("burst_drop50pct", 0.040, 0.025, 0.20, 100.0, 0.16),
    ("hz200_delay40ms_j25_d25", 0.040, 0.025, 0.25, 200.0, 0.0),
)


class InnovationGatedReflexHead(nn.Module):
    """Wraps Open-Gen ReflexHead with a trunk force-expectation head & latency-aware innovation gate."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.force_expect_head = nn.Linear(d_model, 1)
        # Gate inputs: [delta_s, abs(f_meas - f_hat)/10, (f_meas - f_hat)/10, f_meas/15]
        self.gate_net = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.gate_net[-1].bias, 0.0)

    def predict_expected_force_n(self, action_hidden: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.force_expect_head(action_hidden).squeeze(-1)) * 10.0

    def gate_value(self, delta_s: torch.Tensor, f_meas_n: torch.Tensor, f_hat_n: torch.Tensor) -> torch.Tensor:
        innov = f_meas_n - f_hat_n
        x = torch.stack([delta_s, innov.abs() / 10.0, innov / 10.0, f_meas_n / 15.0], dim=-1)
        return torch.sigmoid(self.gate_net(x))  # [..., 1]


def build_reflex_training_pool(
    records: list[dict[str, Any]],
    *,
    windows_per_ep: int = 8,
    horizon: int = 5,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.035,
    drop_prob: float = 0.35,
    seed: int = 501,
) -> list[dict[str, Any]]:
    """Build C pool WITH causal 100 Hz reflex residual targets from real force measurements."""
    rng = random.Random(seed)
    d_ns = int(round(delay_s * NS_PER_S))
    items: list[dict[str, Any]] = []
    for rec in records:
        if rec["task"] != "S1":
            continue
        pkts_clean, acts = load_packets_from_npz(rec["_resolved_path"])
        pkts_async = _re_timestamp_packets_async(pkts_clean, rng, delay_s=delay_s, jitter_max_s=jitter_max_s, drop_prob=drop_prob)
        force_clean = [(p.t_sample_ns, float(p.payload[0])) for p in pkts_clean if p.sensor == MOD_FORCE and p.valid]
        pos_clean = [p for p in pkts_clean if p.sensor == MOD_POS and len(p.payload) > 4]
        tgt_f_n = float(pos_clean[0].payload[4]) if pos_clean else 8.0
        ac_dec = acts["ac_decide_ns"]
        ac_cmd = acts["ac_cmd"]
        if len(ac_dec) < horizon + 4:
            continue
        cands = list(range(3, len(ac_dec) - horizon))
        rng.shuffle(cands)
        for idx in cands[:windows_per_ep]:
            t_dec_ns = int(ac_dec[idx])
            toks, ts_s, pnow, _ = build_context_3d(REP_C, pkts_async, t_dec_ns, d_ns, history_horizon_s=0.60)
            tgt = np.zeros((horizon, 8), dtype=np.float32)
            for h_i in range(horizon):
                cv = ac_cmd[idx + h_i]
                tgt[h_i, 0] = float(cv[0]) * 10.0
                tgt[h_i, 2] = float(cv[2]) / 0.0020
            # Fast causal reflex residual target at 10 ms spinal age (normalized by max_magnitude=0.15 -> 0.0015 m)
            f_sp = [fn for ts_ns, fn in force_clean if ts_ns <= t_dec_ns - 10_000_000]
            f_val = f_sp[-1] if f_sp else tgt_f_n
            # Bounded 100 Hz compliance correction target for the reflex head (100 Hz step scaling)
            dz_ref_norm = float(np.clip(-0.00016 * (tgt_f_n - f_val) / 0.0020, -0.14, 0.14))
            ref_tgt = np.zeros((1, 1, 8), dtype=np.float32)
            ref_tgt[0, 0, 2] = dz_ref_norm
            # Covariate-matched pnow layout (proprio + pos + target_force + 10ms spinal force)
            pnow_fast = list(pnow)
            pnow_fast[0] = f_val / 15.0
            pnow_fast[20] = 1.0
            # Expected normal force at decision time (for F3 innovation gate supervision)
            f_dec = [fn for ts_ns, fn in force_clean if ts_ns <= t_dec_ns]
            f_dec_val = f_dec[-1] if f_dec else tgt_f_n
            items.append({
                "toks": np.array(toks, dtype=np.float32),
                "times_s": np.array(ts_s, dtype=np.float32),
                "pnow": np.array(pnow_fast, dtype=np.float32),
                "tgt": tgt,
                "reflex_tgt": ref_tgt,
                "future_contact_tgt": np.array([f_dec_val / 10.0, tgt_f_n / 10.0], dtype=np.float32),
                "delay_s": delay_s,
                "t_decide_s": t_dec_ns * 1e-9,
                "task": "S1",
            })
    return items


def eval_fusion_closed_loop(
    scenes: list[Any],
    *,
    fusion_mode: str,
    model: nn.Module | None,
    f3_head: InnovationGatedReflexHead | None,
    cfg: Any | None,
    device: torch.device,
    delay_s: float,
    jitter_max_s: float,
    drop_prob: float,
    force_hz: float,
    burst_p_enter: float,
    spinal_age_ms: int = 10,
    seed: int = 501,
) -> dict[str, Any]:
    """Run real 3D Panda MuJoCo closed-loop evaluation for F0..F3, PI_20hz, or PI_spinal_10ms."""
    xml_path = DEFAULT_OUT_DIR / "panda_s1_flange_tool.xml"
    base_model = mujoco.MjModel.from_xml_path(str(xml_path))
    n = len(scenes)
    d_ns = int(round(delay_s * NS_PER_S))
    force_p_ns = int(round(NS_PER_S / force_hz))
    q_ref = np.array([0.0, 0.15, 0.0, -2.05, 0.0, 2.20, 0.7854], dtype=np.float64)

    envs = []
    for i, sc in enumerate(scenes):
        m = copy.copy(base_model)
        m.opt.timestep = 0.001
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
            "s_cur": 0.0, "z_off": z_off, "f_int": 0.0, "in_burst": False,
            "pkts": [], "seq_f": 0, "seq_p": 0, "seq_pos": 0, "act_q": [],
            "last_act_h": None, "last_emb": None, "last_plan": np.zeros((1, 8), dtype=np.float32),
            "last_f_hat": sc.target_force_n, "gru_h": None,
            "f_vals": [], "f_errs": [], "contacts": [], "overload": 0,
        })
    del base_model

    for k in range(1800):
        t_ns = k * 1_000_000
        t_s = k * 0.001
        for e in envs:
            sc = e["sc"]
            e["d"].xfrc_applied[e["tool_bid"], :] = 0.0
            if sc.pulse_duration_s > 0.0 and sc.pulse_t_start_s <= t_s < sc.pulse_t_start_s + sc.pulse_duration_s:
                e["d"].xfrc_applied[e["tool_bid"], :3] = -sc.pulse_force_n * e["n_w"]
            if burst_p_enter > 0.0 and t_ns % 10_000_000 == 0:
                e["in_burst"] = (e["rng"].random() >= 0.30) if e["in_burst"] else (e["rng"].random() < burst_p_enter)

            fn, ft, _ = _extract_contact_force_between_sets(e["m"], e["d"], e["tip_g"], e["board_g"], e["n_w"])
            wf = float(np.linalg.norm(e["d"].sensor("wrist_force").data))
            tcp_w = e["d"].site_xpos[e["tip_site"]]
            s_phys = float(((e["r_b"].T @ (tcp_w - e["bo"]))[0] + sc.sweep_half_len_m) / max(2.0 * sc.sweep_half_len_m, 1e-6))

            if t_ns % force_p_ns == 0:
                if not e["in_burst"] and e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_FORCE, e["seq_f"], t_ns, t_ns + d_ns + jit, (max(0.0, fn + e["rng"].gauss(0.0, 0.05)), ft, wf)))
                e["seq_f"] += 1
            if t_ns % 20_000_000 == 0:
                if not e["in_burst"] and e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    qp = tuple([float(e["d"].qpos[j]) for j in range(7)] + [float(e["d"].qvel[j]) for j in range(7)])
                    e["pkts"].append(RawPacket(MOD_PROPRIO, e["seq_p"], t_ns, t_ns + d_ns + jit, qp))
                e["seq_p"] += 1
            if t_ns % 50_000_000 == 0:
                if not e["in_burst"] and e["rng"].random() >= drop_prob:
                    jit = int(round(e["rng"].uniform(0.0, jitter_max_s) * NS_PER_S)) if jitter_max_s > 0 else 0
                    e["pkts"].append(RawPacket(MOD_POS, e["seq_pos"], t_ns, t_ns + d_ns + jit, (float(tcp_w[0]), float(tcp_w[1]), float(tcp_w[2]), s_phys, sc.target_force_n)))
                e["seq_pos"] += 1

            while e["act_q"] and e["act_q"][0][0] <= t_ns:
                ds_ex, dz_ex = e["act_q"].pop(0)[1:]
                e["s_cur"] = float(np.clip(e["s_cur"] + ds_ex, 0.0, 1.05))
                e["z_off"] = float(np.clip(e["z_off"] + dz_ex, -0.028, 0.020))

            # Fast 100 Hz spinal reflex step (strictly causal: force sample age >= spinal_age_ms)
            if t_ns % force_p_ns == 0:
                if fusion_mode == "PI_spinal_10ms":
                    rd_ns = spinal_age_ms * 1_000_000
                    rf = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_sample_ns <= t_ns - rd_ns]
                    f_sp = rf[-1].payload[0] if rf else sc.target_force_n
                    e["z_off"] = float(np.clip(e["z_off"] - 0.00018 * (sc.target_force_n - f_sp), -0.028, 0.020))
                elif fusion_mode in ("F1_unconditioned_reflex_100hz", "F2_gen_conditioned_reflex_100hz", "F3_innovation_gated_fusion_100hz") and e["last_act_h"] is not None:
                    assert model is not None
                    rd_ns = spinal_age_ms * 1_000_000
                    rf = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_sample_ns <= t_ns - rd_ns]
                    f_sp = rf[-1].payload[0] if rf else sc.target_force_n
                    vis_fast = dedup_and_filter_causal(e["pkts"], t_decide_ns=t_ns, t_cutoff_ns=t_ns - 600_000_000)
                    p_fast = np.array([[_build_latest_pnow(vis_fast)]], dtype=np.float32)
                    p_fast[0, 0, 0] = f_sp / 15.0
                    p_fast[0, 0, 20] = 1.0
                    pf_t = torch.from_numpy(p_fast).to(device)
                    pl_t = torch.from_numpy(e["last_plan"]).unsqueeze(0).to(device)
                    ah = torch.zeros_like(e["last_act_h"]) if fusion_mode == "F1_unconditioned_reflex_100hz" else e["last_act_h"]
                    rcond = torch.cat((ah, e["last_emb"]), dim=-1)
                    with torch.no_grad():
                        res_t, new_h = model.reflex(pf_t, pl_t, rcond, e["gru_h"])
                        dz_ref = float(res_t[0, 0, 2].item()) * 0.0020
                        if fusion_mode == "F3_innovation_gated_fusion_100hz" and f3_head is not None:
                            g_val = float(f3_head.gate_value(
                                torch.tensor([delay_s], device=device),
                                torch.tensor([f_sp], device=device),
                                torch.tensor([e["last_f_hat"]], device=device),
                            ).item())
                            dz_ref *= g_val
                    e["gru_h"] = new_h
                    e["z_off"] = float(np.clip(e["z_off"] + dz_ref, -0.028, 0.020))

        # 20 Hz trunk decision
        if t_ns % 50_000_000 == 0:
            if fusion_mode.startswith("PI"):
                dz_list = []
                for e in envs:
                    vf = [p for p in e["pkts"] if p.sensor == MOD_FORCE and p.t_arrive_ns <= t_ns]
                    f_obs = vf[-1].payload[0] if vf else e["sc"].target_force_n
                    err_f = e["sc"].target_force_n - f_obs
                    e["f_int"] = float(np.clip(e["f_int"] + err_f * 0.05, -0.020, 0.020))
                    dz_list.append(float(np.clip(-0.00032 * err_f - 0.00008 * e["f_int"], -0.0020, 0.0020)))
            else:
                assert model is not None and cfg is not None
                tk_b, ts_b, pn_b = [], [], []
                for e in envs:
                    tk, tsl, pn, _ = build_context_3d(REP_C, e["pkts"], t_ns, d_ns, history_horizon_s=0.60)
                    tk_b.append(tk)
                    ts_b.append(tsl)
                    pn_b.append([pn])
                batch = core.pack_sensorimotor_batch(
                    cfg,
                    proprio_seq=torch.tensor(tk_b, dtype=torch.float32, device=device),
                    proprio_times=torch.tensor(ts_b, dtype=torch.float32, device=device),
                    query_times=torch.full((n, 1), t_ns * 1e-9, dtype=torch.float32, device=device),
                    action_prefixes=torch.zeros(n, 1, 1, 8, dtype=torch.float32, device=device),
                    action_targets=torch.zeros(n, 1, cfg.action_space.horizon, 8, dtype=torch.float32, device=device),
                    proprio_At_queries=torch.tensor(pn_b, dtype=torch.float32, device=device),
                ).to(device)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred, out = core.predict_opengen_chunks(model, batch, delta_s=delay_s, flow_steps=4, noise_scale=0.0)
                    f_hats = (
                        f3_head.predict_expected_force_n(out.action_hidden[:, 0, :].float()).cpu().numpy()
                        if (fusion_mode == "F3_innovation_gated_fusion_100hz" and f3_head is not None)
                        else None
                    )
                dz_list = []
                for i, e in enumerate(envs):
                    dz_norm = float(pred[i, 0, 0, 2].item())
                    dz_list.append(float(np.clip(dz_norm * 0.0020, -0.0020, 0.0020)))
                    e["last_act_h"] = out.action_hidden[i : i + 1, 0, :].detach().float()
                    e["last_emb"] = out.embodiment[i : i + 1].detach().float()
                    e["last_plan"] = pred[i, 0, :1, :].detach().float().cpu().numpy()
                    if f_hats is not None:
                        e["last_f_hat"] = float(f_hats[i])
            for e, dz in zip(envs, dz_list):
                e["act_q"].append((t_ns + d_ns, 1.0 / (1.8 * 20.0), dz))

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
                fn_p, _, nc_p = _extract_contact_force_between_sets(e["m"], e["d"], e["tip_g"], e["board_g"], e["n_w"])
                e["f_vals"].append(fn_p)
                e["f_errs"].append(fn_p - e["sc"].target_force_n)
                e["contacts"].append(nc_p > 0 and fn_p >= 0.5)
                if fn_p > 15.5:
                    e["overload"] += 1

    rmses = [float(np.sqrt(np.mean(np.square(e["f_errs"])))) for e in envs]
    peaks = [float(np.max(e["f_vals"])) for e in envs]
    ovs = [float(e["overload"] / max(len(e["f_vals"]), 1)) for e in envs]
    covs = [float(np.mean(e["contacts"])) for e in envs]
    return {
        "force_rmse_n": round(float(np.mean(rmses)), 4),
        "peak_force_n": round(float(np.mean(peaks)), 4),
        "overload_rate": round(float(np.mean(ovs)), 4),
        "contact_coverage": round(float(np.mean(covs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--out-json", type=Path, default=Path(r"C:\opengen_exp009\out_exp009\reflex_fusion_results.json"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\opengen_exp009\ckpts"))
    parser.add_argument("--scales", nargs="+", default=["xl_15m", "xl_30m"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503])
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-eval-scenes", type=int, default=24)
    parser.add_argument("--deadline-epoch", type=float, default=1797945305.0)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tr_recs, tr_meta = load_combined_records(args.manifests, "train_seen", max_s1=1024, max_s2=0, seed=501)
    print(f"[reflex] Building causal 100Hz reflex training pool from {len(tr_recs)} S1 scenes...", flush=True)
    tr_items = build_reflex_training_pool(tr_recs, windows_per_ep=8, seed=501)

    results: dict[str, Any] = (
        json.loads(args.out_json.read_text(encoding="utf-8"))
        if args.out_json.exists()
        else {"pool_meta": tr_meta, "baselines_pi": {}, "runs": {}}
    )

    # Evaluate PI_20hz and PI_spinal_10ms baselines on identical heldout_extrap scenes
    for pi_mode in ("PI_20hz", "PI_spinal_10ms"):
        if pi_mode not in results["baselines_pi"]:
            by_c: dict[str, list[float]] = {c[0]: [] for c in TEST_CONDS}
            for sd in args.seeds:
                sc_rng = random.Random(sd * 333 + 999)
                ev = [_sample_s1_scene(sc_rng, f"rf_{sd}_{i:02d}", "heldout_extrap", sd * 100 + i) for i in range(args.n_eval_scenes)]
                for cname, d_s, jit_s, drop_p, f_hz, bp in TEST_CONDS:
                    r = eval_fusion_closed_loop(
                        ev, fusion_mode=pi_mode, model=None, f3_head=None, cfg=None, device=device,
                        delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz, burst_p_enter=bp, seed=sd + 200,
                    )
                    by_c[cname].append(r["force_rmse_n"])
            results["baselines_pi"][pi_mode] = {
                cname: {"mean_rmse_n": round(float(np.mean(v)), 4), "per_seed": v}
                for cname, v in by_c.items()
            }
            atomic_write_json(args.out_json, results)
            print(f"[reflex] Baseline {pi_mode}: {results['baselines_pi'][pi_mode]}", flush=True)

    for scale in args.scales:
        cfg = make_scaled_gen_config(scale, horizon=5)
        tr_cache = PrestackedPoolTensorCache(cfg, tr_items, device, on_gpu=True)
        for fmode in FUSION_MODES:
            for sd in args.seeds:
                key = f"{scale}__{fmode}__s{sd}"
                if key in results["runs"]:
                    continue
                stop, reason = should_stop(args.deadline_epoch)
                if stop:
                    print(f"[reflex] STOP: {reason}", flush=True)
                    atomic_write_json(args.out_json, results)
                    return
                t0 = time.time()
                set_all_seeds(sd, device)
                model = core.build_lab_gen_model(cfg).to(device)
                f3_head = InnovationGatedReflexHead(cfg.trunk.d_model).to(device) if fmode == "F3_innovation_gated_fusion_100hz" else None
                params = list(model.parameters()) + (list(f3_head.parameters()) if f3_head is not None else [])
                opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
                rng = random.Random(sd * 709)
                last_loss = 0.0
                for st in range(args.steps):
                    cur_lr = _cosine_lr(st, args.steps, args.lr)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    model.train()
                    idxs = [rng.randrange(tr_cache.n) for _ in range(args.bs)]
                    b, delays, fut_tgt = tr_cache.gather(idxs)
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = core.compute_opengen_training_loss(model, b, delta=delays)
                        if fmode == "F1_unconditioned_reflex_100hz":
                            out = model(b, delta=delays)
                            zero_ah = torch.zeros_like(out.action_hidden[:, 0, :])
                            rcond = torch.cat((zero_ah, out.embodiment), dim=-1)
                            res, _ = model.reflex(b.proprio_fast[:, 0], b.action_targets[:, 0, :1].detach(), rcond)
                            loss = loss + 0.5 * F.mse_loss(res, b.reflex_target[:, 0])
                        elif fmode == "F2_gen_conditioned_reflex_100hz":
                            out = model(b, delta=delays)
                            rcond = torch.cat((out.action_hidden[:, 0, :], out.embodiment), dim=-1)
                            res, _ = model.reflex(b.proprio_fast[:, 0], b.action_targets[:, 0, :1].detach(), rcond)
                            loss = loss + 0.5 * F.mse_loss(res, b.reflex_target[:, 0])
                        elif fmode == "F3_innovation_gated_fusion_100hz" and f3_head is not None:
                            out = model(b, delta=delays)
                            f_hat = f3_head.predict_expected_force_n(out.action_hidden[:, 0, :])
                            f_dec = fut_tgt[:, 0] * 10.0
                            f_meas = b.proprio_fast[:, 0, 0, 0] * 15.0
                            g_val = f3_head.gate_value(delays, f_meas, f_hat.detach())
                            rcond = torch.cat((out.action_hidden[:, 0, :], out.embodiment), dim=-1)
                            res, _ = model.reflex(b.proprio_fast[:, 0], b.action_targets[:, 0, :1].detach(), rcond)
                            loss = loss + 0.1 * F.mse_loss(f_hat, f_dec) + 0.5 * F.mse_loss(res * g_val.unsqueeze(-1), b.reflex_target[:, 0])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    last_loss = float(loss.detach().item())

                sc_rng = random.Random(sd * 333 + 999)
                ev = [_sample_s1_scene(sc_rng, f"rf_{sd}_{i:02d}", "heldout_extrap", sd * 100 + i) for i in range(args.n_eval_scenes)]
                cond_res: dict[str, Any] = {}
                model.eval()
                for cname, d_s, jit_s, drop_p, f_hz, bp in TEST_CONDS:
                    cond_res[cname] = eval_fusion_closed_loop(
                        ev, fusion_mode=fmode, model=model, f3_head=f3_head, cfg=cfg, device=device,
                        delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz, burst_p_enter=bp, seed=sd + 200,
                    )
                if sd == args.seeds[0]:
                    cp = args.ckpt_dir / f"reflex_{key}.pt"
                    torch.save({
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "f3_head_state_dict": ({k: v.detach().cpu() for k, v in f3_head.state_dict().items()} if f3_head else None),
                        "meta": {"scale": scale, "fusion_mode": fmode, "seed": sd},
                    }, cp)
                results["runs"][key] = {
                    "scale": scale, "fusion_mode": fmode, "seed": sd,
                    "final_loss": round(last_loss, 5), "closed_loop_3d": cond_res,
                    "wall_s": round(time.time() - t0, 1),
                }
                atomic_write_json(args.out_json, results)
                prim = cond_res["delay_40ms_jitter35ms_drop35pct"]["force_rmse_n"]
                d240 = cond_res["delay_240ms"]["force_rmse_n"]
                print(f"[reflex] DONE {key} | prim={prim} | d240={d240} | wall={results['runs'][key]['wall_s']}s", flush=True)
                del model, f3_head, opt
                torch.cuda.empty_cache()
        del tr_cache
        torch.cuda.empty_cache()

    args.out_json.with_suffix(".done.json").write_text(json.dumps({"ok": True, "n_runs": len(results["runs"])}, indent=2), encoding="utf-8")
    print(f"[reflex] ALL DONE -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
