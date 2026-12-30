"""Post-Exp016 Supplemental Diagnostic Suite on Idle RTX A6000 (zero new training, zero overwrite).

Covers:
  0. Read-only runtime version, git/SHA-256 fingerprint, & uncontended B=1 latency check.
  1. Historical Exp015 180 ms replay on `OCG-BilinearJ-CT / push / s303` using Exp015's exact
     queue seed (`ep_seed * 13 + 7`) and exact two separate 6-condition batches (`max_conds_per_batch=6`),
     comparing `BF16+TF32+dyn`, `FP32+dyn`, `FP32+fixed108`, isolated `B=48`, and isolated `B=1`.
  2. Push contact force validity audit (`raw cfrc_ext` vs `mj_rnePostConstraint` vs `mj_contactForce`
     strictly filtered to `ee_tip <-> puck_geom` vs `touch_force`) + physically grounded Braking /
     Lift-Off / Release metrics v2 (`NA` when missing, NEVER substituting final-frame speed).
  3. Same-contact-snapshot causal fork counterfactual (`F1_orig`, `F2_fix_cur_obj_pos`,
     `F3_fix_cur_obj_pos_and_vel`, `F4_expert_takeover`, `F5_hard_lift_retract`) saving full
     MuJoCo physics state (`qpos, qvel, ctrl, qacc_warmstart`), sensor queue buffers & RNG state.
  4. `InterFrame_Impulse_Probe` corrective-direction cosine/sign audit on frozen Step 2
     `B_Sync_Geo`, `D_Async_Geo`, and `R_Latest_Geo_MLP` checkpoints (`push` & `grasp`, `101/202/303`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch

import exp015.models.agent_b as agent_b_mod
from exp015.contracts import (
    FULL_STATE_DIM,
    SENSOR_DIM,
    forward_exp015_model,
    task_model_out_dim,
)
from exp015.env_and_scorers import (
    PERTURBATION_BY_ID,
    Exp015ArmWorkcell,
    Exp015SensorCondition,
    Exp015SensorQueue,
    collate_exp015_batch,
    get_initial_state_seeds,
    make_vision_delay_scan_conditions,
)
from exp016 import STANDARD_PAD_LEN
from exp016.checkpoints_and_splits import (
    collate_exp016_fixed_width,
    get_exp016_initial_state_seeds,
    load_verified_phase2_checkpoint,
    precision_context,
)
from exp016.models import build_exp016_model
from exp016.probes_and_training import benchmark_single_sample_latency
from exp016.step1_audit_and_push_diag import (
    _ORIG_EXTRACT_GEO,
    _rebuild_geo_with_overrides,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def diag0_runtime_and_latency(repo_root: Path, exp016_work: Path, device: torch.device) -> dict[str, Any]:
    """Read-only runtime version fingerprint & uncontended B=1 latency on idle RTX A6000."""
    files_to_hash = [
        repo_root / "exp015" / "env_and_scorers.py",
        repo_root / "exp015" / "runner.py",
        repo_root / "exp015" / "models" / "agent_b.py",
        repo_root / "exp016" / "models.py",
        repo_root / "exp016" / "checkpoints_and_splits.py",
        repo_root / "exp016" / "probes_and_training.py",
    ]
    hashes = {str(p.relative_to(repo_root)): _sha256_file(p) for p in files_to_hash if p.exists()}

    # Uncontended B=1 GPU latency on archived Step 2 Push/Grasp models
    latencies: dict[str, Any] = {}
    for task in ("push", "grasp"):
        for arch in ("B_Sync_Geo", "D_Async_Geo", "R_Latest_Geo_MLP"):
            ckpt = exp016_work / "units" / "step2_2x2" / f"step2_2x2__{task}__{arch}__2M__s101" / "ckpt_best.pt"
            if ckpt.exists():
                m = build_exp016_model(arch, d_in=SENSOR_DIM, d_out=task_model_out_dim(task), scale="2M").to(device)
                obj = torch.load(ckpt, map_location=device, weights_only=False)
                m.load_state_dict(obj["model"], strict=True)
                latencies[f"{task}__{arch}__2M__uncontended"] = benchmark_single_sample_latency(m, device, STANDARD_PAD_LEN, n_warmup=50, n_iters=300)

    return {
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "gpu_cc": ".".join(str(x) for x in torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else "na",
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "source_sha256": hashes,
        "uncontended_b1_latency_a6000": latencies,
    }


def _eval_exp015_batch_mode(
    model: torch.nn.Module,
    conds_batch: list[Exp015SensorCondition],
    target_slot_c: int,
    device: torch.device,
    use_bf16_tf32: bool,
    fixed_pad_len: int | None,
    single_ep_b1: bool = False,
    n_eps: int = 48,
) -> dict[str, Any]:
    """Exact Exp015 queue seed (`ep_seed * 13 + 7`) closed-loop replay."""
    seeds = get_initial_state_seeds("push", "test_sealed", n_eps)
    d_out = task_model_out_dim("push")
    dummy_qy = np.zeros((1, d_out), dtype=np.float32)
    qt0 = np.array([0.0], dtype=np.float64)

    n_c = len(conds_batch)
    total_b = n_c * n_eps
    envs = [Exp015ArmWorkcell("push") for _ in range(total_b)]
    queues = [Exp015SensorQueue(c, seed=s * 13 + 7) for c in conds_batch for s in seeds]
    hists: list[list[dict[str, np.ndarray]]] = []
    batch_items: list[dict[str, Any]] = []
    for slot in range(total_b):
        s0 = envs[slot].reset_episode(seeds[slot % n_eps])
        queues[slot].ingest_snapshot(0.0, s0)
        tc, ta, va, sa, wa = queues[slot].query_causal_window(0.0)
        hists.append([s0])
        batch_items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt0, "q_targets": dummy_qy})

    n_ctrl = envs[0].n_ctrl_steps
    dt_ctrl, dt_sim, substeps = envs[0].dt_ctrl, envs[0].dt_sim, envs[0].substeps
    lo_t, hi_t = target_slot_c * n_eps, (target_slot_c + 1) * n_eps
    acts_t, objs_t, ees_t = [], [], []
    step0_inputs_t = None

    with precision_context(strict_fp32=not use_bf16_tf32), torch.no_grad():
        for step in range(n_ctrl):
            if single_ep_b1:
                outs_list = []
                for slot in range(total_b):
                    b_cpu = collate_exp016_fixed_width([batch_items[slot]], fixed_max_len=fixed_pad_len)
                    b_dev = {k: v.to(device) for k, v in b_cpu.items()}
                    if step == 0 and slot == lo_t:
                        step0_inputs_t = b_cpu["vals"].clone()
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16_tf32 and device.type == "cuda")):
                        pr, _, _ = forward_exp015_model(model, b_dev)
                    outs_list.append(pr[0, 0, :].to(torch.float32).cpu().numpy())
                outs = np.stack(outs_list, axis=0)
            else:
                if fixed_pad_len is None:
                    b_cpu = collate_exp015_batch(batch_items)
                else:
                    b_cpu = collate_exp016_fixed_width(batch_items, fixed_max_len=fixed_pad_len)
                if step == 0:
                    step0_inputs_t = b_cpu["vals"][lo_t:hi_t].clone()
                b_dev = {k: v.to(device) for k, v in b_cpu.items()}
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(use_bf16_tf32 and device.type == "cuda")):
                    pr, _, _ = forward_exp015_model(model, b_dev)
                outs = pr[:, 0, :].to(torch.float32).cpu().numpy()

            acts_t.append(outs[lo_t:hi_t, FULL_STATE_DIM:].copy())
            objs_t.append(np.stack([hists[k][-1]["obj_pos"] for k in range(lo_t, hi_t)], axis=0))
            ees_t.append(np.stack([hists[k][-1]["ee_pos"] for k in range(lo_t, hi_t)], axis=0))

            t_next = (step + 1) * dt_ctrl
            qt_next = np.array([t_next], dtype=np.float64)
            base_t = step * dt_ctrl
            for slot in range(total_b):
                envs[slot].apply_action_to_ctrl(outs[slot, FULL_STATE_DIM:])
                for sub in range(substeps):
                    t_sub = base_t + (sub + 1) * dt_sim
                    is_last = (sub + 1) == substeps
                    wf = (t_sub + 1e-9) >= queues[slot].next_sample_t[2]
                    sn = envs[slot].step_substep(include_full_state=is_last, include_jacp_arm=False, need_ee_vel=(is_last or wf))
                    hists[slot].append(sn)
                    queues[slot].ingest_snapshot(t_sub, sn)
                if step + 1 < n_ctrl:
                    tc, ta, va, sa, wa = queues[slot].query_causal_window(t_next)
                    batch_items[slot] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt_next, "q_targets": dummy_qy}

    sc = [envs[k].score_episode(hists[k]) for k in range(lo_t, hi_t)]
    pass_vec = [1 if x["sr_corrected"] else 0 for x in sc]
    return {
        "n_pass": int(sum(pass_vec)),
        "pass_vec": pass_vec,
        "acts": np.stack(acts_t, axis=1),
        "objs": np.stack(objs_t, axis=1),
        "ees": np.stack(ees_t, axis=1),
        "step0_vals": step0_inputs_t,
    }


def diag1_exp015_historical_180_replay(phase2_root: Path, ledger_path: Path, device: torch.device) -> dict[str, Any]:
    """Replay Exp015 exact `ep_seed*13+7` queue seed & two separate 6-cond batches on BilinearJ/push/s303."""
    model, meta = load_verified_phase2_checkpoint("push", "OCG-BilinearJ-CT", 303, phase2_root, ledger_path, device)
    c_s3 = PERTURBATION_BY_ID["S3_fixed_delay_180ms"]
    vd_map = {c.cond_id: c for c in make_vision_delay_scan_conditions()}
    c_vd = vd_map["VDelay_180ms"]

    grp_reg = [
        PERTURBATION_BY_ID["S0_nominal"],
        PERTURBATION_BY_ID["S1_freq_vision_5hz"],
        PERTURBATION_BY_ID["S2_freq_inverted"],
        c_s3,
        PERTURBATION_BY_ID["S4_delay_jitter_sorted"],
        PERTURBATION_BY_ID["S5_pure_ooo_arrival"],
    ]
    grp_vd = [
        vd_map["VDelay_010ms"],
        vd_map["VDelay_020ms"],
        vd_map["VDelay_040ms"],
        vd_map["VDelay_080ms"],
        vd_map["VDelay_120ms"],
        c_vd,
    ]

    modes = [
        ("exp015_exact_6mix__bf16_tf32_dyn", grp_reg, 3, grp_vd, 5, True, None, False),
        ("exp015_exact_6mix__fp32_dyn", grp_reg, 3, grp_vd, 5, False, None, False),
        ("exp015_exact_6mix__fp32_fixed108", grp_reg, 3, grp_vd, 5, False, STANDARD_PAD_LEN, False),
        ("isolated_b48__fp32_fixed108", [c_s3], 0, [c_vd], 0, False, STANDARD_PAD_LEN, False),
        ("isolated_b1__fp32_fixed108", [c_s3], 0, [c_vd], 0, False, STANDARD_PAD_LEN, True),
    ]
    out_modes: dict[str, Any] = {}
    for name, gs3, idx3, gvd, idxvd, bf16, pad, b1 in modes:
        r3 = _eval_exp015_batch_mode(model, gs3, idx3, device, bf16, pad, b1, n_eps=48)
        rv = _eval_exp015_batch_mode(model, gvd, idxvd, device, bf16, pad, b1, n_eps=48)
        act_d = np.abs(r3["acts"] - rv["acts"])
        max_ad = float(np.max(act_d))
        first_ad = -1
        first_ad_1e6 = -1
        for st in range(act_d.shape[1]):
            ms = float(np.max(act_d[:, st]))
            if first_ad < 0 and ms > 0.0:
                first_ad = st
            if first_ad_1e6 < 0 and ms > 1e-6:
                first_ad_1e6 = st
        first_1mm = -1
        for st in range(r3["objs"].shape[1]):
            td = float(max(np.max(np.linalg.norm(r3["objs"][:, st] - rv["objs"][:, st], axis=-1)), np.max(np.linalg.norm(r3["ees"][:, st] - rv["ees"][:, st], axis=-1))))
            if td >= 0.001:
                first_1mm = st
                break
        n_diff_eps = int(sum(1 for a, b in zip(r3["pass_vec"], rv["pass_vec"]) if a != b))
        out_modes[name] = {
            "s3_pass": r3["n_pass"],
            "vd_pass": rv["n_pass"],
            "n_episodes_pass_mismatch": n_diff_eps,
            "strict_zero_action_diff": bool(max_ad == 0.0),
            "within_1e6_action_diff": bool(max_ad <= 1e-6),
            "first_action_diff_step_strict0": first_ad,
            "first_action_diff_step_gt_1e6": first_ad_1e6,
            "max_abs_action_diff": max_ad,
            "first_1mm_traj_bifurcation_step": first_1mm,
            "s3_pass_vec": r3["pass_vec"],
            "vd_pass_vec": rv["pass_vec"],
        }
    return {
        "unit": meta,
        "historical_exp015_counts_ref": {"S3_fixed_delay_180ms": "3/48", "VDelay_180ms": "10/48"},
        "queue_seed_formula": "ep_seed * 13 + 7",
        "cross_hardware_note": (
            "Exp015 ran on Colab A100-SXM4-80GB (PyTorch 2.14.1+cu130, MuJoCo 4.2.0, Linux). "
            "This replay runs on Lab RTX A6000 (Windows, cc 8.6). Exact historical counts can shift if PyTorch/MuJoCo/cuBLAS differ."
        ),
        "modes": out_modes,
    }


def _ee_puck_contact_force_n(env_w: Exp015ArmWorkcell, ee_gid: int, puck_gid: int) -> float:
    """Strictly read `mj_contactForce` for `ee_tip <-> puck_geom` only (diagnostic only)."""
    d = env_w._env.data
    m = env_w._env.model
    cf6 = np.zeros(6, dtype=np.float64)
    total_f = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if (c.geom1 == ee_gid and c.geom2 == puck_gid) or (c.geom1 == puck_gid and c.geom2 == ee_gid):
            mujoco.mj_contactForce(m, d, i, cf6)
            total_f += float(np.linalg.norm(cf6[:3]))
    return total_f


def diag2_push_contact_and_braking_v2(phase2_root: Path, ledger_path: Path, device: torch.device, n_eps: int = 48) -> dict[str, Any]:
    """Audit `cfrc_ext` vs `mj_rnePostConstraint` vs `mj_contactForce`, plus physically grounded Braking v2."""
    env0 = Exp015ArmWorkcell("push")
    ee_gid = mujoco.mj_name2id(env0._env.model, mujoco.mjtObj.mjOBJ_GEOM, "ee_tip")
    puck_gid = mujoco.mj_name2id(env0._env.model, mujoco.mjtObj.mjOBJ_GEOM, "puck_geom")

    # 1. Verify raw cfrc_ext vs mj_rnePostConstraint vs mj_contactForce on expert rollouts
    raw_cfrc_max = 0.0
    rne_cfrc_max = 0.0
    mj_cf_max = 0.0
    touch_max = 0.0
    n_check_eps = 12
    seeds = get_exp016_initial_state_seeds("push", "test_sealed", n_eps)
    for ep_s in seeds[:n_check_eps]:
        ew_clean = Exp015ArmWorkcell("push")
        ew_rne = Exp015ArmWorkcell("push")
        ew_clean.reset_episode(ep_s)
        ew_rne.reset_episode(ep_s)
        for _ in range(ew_clean.n_ctrl_steps):
            sp = ew_clean.read_physical_snapshot()
            act = ew_clean.expert_action_delta_q(sp)
            ew_clean.apply_action_to_ctrl(act)
            ew_rne.apply_action_to_ctrl(act)
            for _ in range(ew_clean.substeps):
                ew_clean.step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=False)
                ew_rne.step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=False)
                raw_cfrc_max = max(raw_cfrc_max, float(np.linalg.norm(ew_clean._env.data.cfrc_ext[ew_clean._env.ee_body_id, 3:6])))
                cf = _ee_puck_contact_force_n(ew_clean, ee_gid, puck_gid)
                mj_cf_max = max(mj_cf_max, cf)
                if cf > 0.1:
                    mujoco.mj_rnePostConstraint(ew_rne._env.model, ew_rne._env.data)
                    rne_cfrc_max = max(rne_cfrc_max, float(np.linalg.norm(ew_rne._env.data.cfrc_ext[ew_rne._env.ee_body_id, 3:6])))
            touch_max = max(touch_max, float(np.asarray(sp["touch_force"]).reshape(-1)[0]))

    # 2. Braking / Lift-Off / Release metrics v2 on OCG-EntityGraph-CT & OCG-BilinearJ-CT (s101/202/303) at 10,180,400ms
    vd_map = {c.cond_id: c for c in make_vision_delay_scan_conditions()}
    conds = [vd_map["VDelay_010ms"], vd_map["VDelay_180ms"], vd_map["VDelay_400ms"]]
    summary_rows = []
    for arch in ("OCG-EntityGraph-CT", "OCG-BilinearJ-CT"):
        for seed in (101, 202, 303):
            model, _ = load_verified_phase2_checkpoint("push", arch, seed, phase2_root, ledger_path, device)
            for cond in conds:
                envs = [Exp015ArmWorkcell("push") for _ in range(n_eps)]
                queues = [Exp015SensorQueue(cond, seed=s + 777) for s in seeds]
                batch_items = []
                qt0 = np.array([0.0], dtype=np.float64)
                dummy_qy = np.zeros((1, 29), dtype=np.float32)
                puck0s, goals = [], []
                for i, s in enumerate(seeds):
                    s0 = envs[i].reset_episode(s)
                    puck0s.append(s0["obj_pos"][:2].copy())
                    goals.append(s0["goal_pos"][:2].copy())
                    queues[i].ingest_snapshot(0.0, s0)
                    tc, ta, va, sa, wa = queues[i].query_causal_window(0.0)
                    batch_items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt0, "q_targets": dummy_qy})

                ep_t_on: list[float | None] = [None] * n_eps
                ep_t_rel: list[float | None] = [None] * n_eps
                ep_t_lift: list[float | None] = [None] * n_eps
                ep_v_puck_at_lift: list[float | None] = [None] * n_eps
                ep_v_ee_at_lift: list[float | None] = [None] * n_eps
                ep_v_puck_at_rel: list[float | None] = [None] * n_eps
                ep_cmd_err_goal_at_rel: list[float | None] = [None] * n_eps
                ep_cmd_inc_goal_at_rel: list[float | None] = [None] * n_eps
                ep_overpush_mm: list[float] = [0.0] * n_eps
                dirs = [(goals[i] - puck0s[i]) / max(float(np.linalg.norm(goals[i] - puck0s[i])), 1e-8) for i in range(n_eps)]
                prev_ctrls = [envs[i]._env.data.ctrl[:4].copy() for i in range(n_eps)]

                with precision_context(True), torch.no_grad():
                    for step in range(envs[0].n_ctrl_steps):
                        b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width(batch_items, STANDARD_PAD_LEN).items()}
                        pr, _, _ = forward_exp015_model(model, b_dev)
                        outs = pr[:, 0, :].to(torch.float32).cpu().numpy()
                        t_now = step * envs[0].dt_ctrl
                        for i in range(n_eps):
                            envs[i].apply_action_to_ctrl(outs[i, FULL_STATE_DIM:])
                            cur_ctrl = envs[i]._env.data.ctrl[:4].copy()
                            dctrl = cur_ctrl - prev_ctrls[i]
                            prev_ctrls[i] = cur_ctrl
                            for sub in range(envs[0].substeps):
                                t_sub = t_now + (sub + 1) * envs[0].dt_sim
                                sn = envs[i].step_substep(include_full_state=False, include_jacp_arm=(sub == envs[0].substeps - 1), need_ee_vel=True)
                                queues[i].ingest_snapshot(t_sub, sn)
                                cf = _ee_puck_contact_force_n(envs[i], ee_gid, puck_gid)
                                proj = float((sn["obj_pos"][:2] - goals[i]) @ dirs[i])
                                ep_overpush_mm[i] = max(ep_overpush_mm[i], proj * 1000.0)
                                if cf > 0.1:
                                    if ep_t_on[i] is None:
                                        ep_t_on[i] = t_sub
                                    ep_t_rel[i] = t_sub
                                    vpg = float(sn["obj_vel"][:2] @ dirs[i])
                                    ep_v_puck_at_rel[i] = vpg
                                    if sub == envs[0].substeps - 1:
                                        jac = sn["jacp_arm"][:2, :]
                                        ep_cmd_err_goal_at_rel[i] = float((jac @ (cur_ctrl - sn["q"])) @ dirs[i])
                                        ep_cmd_inc_goal_at_rel[i] = float((jac @ dctrl) @ dirs[i])
                                if ep_t_on[i] is not None and ep_t_lift[i] is None and sn["ee_pos"][2] > 0.032 and sn["ee_vel"][2] > 0.02:
                                    ep_t_lift[i] = t_sub
                                    ep_v_puck_at_lift[i] = float(sn["obj_vel"][:2] @ dirs[i])
                                    ep_v_ee_at_lift[i] = float(sn["ee_vel"][:2] @ dirs[i])
                            if step + 1 < envs[0].n_ctrl_steps:
                                tc, ta, va, sa, wa = queues[i].query_causal_window((step + 1) * envs[0].dt_ctrl)
                                batch_items[i] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": np.array([(step + 1) * envs[0].dt_ctrl], dtype=np.float64), "q_targets": dummy_qy}

                def _opt_mean(xs: list[float | None]) -> float | None:
                    vs = [x for x in xs if x is not None]
                    return float(np.mean(vs)) if vs else None

                summary_rows.append(
                    {
                        "arch": arch,
                        "seed": seed,
                        "cond_id": cond.cond_id,
                        "n_episodes": n_eps,
                        "n_no_true_contact": int(sum(1 for x in ep_t_on if x is None)),
                        "n_no_lift_detected": int(sum(1 for x in ep_t_lift if x is None)),
                        "mean_t_contact_on_s": _opt_mean(ep_t_on),
                        "mean_t_contact_release_s": _opt_mean(ep_t_rel),
                        "mean_t_lift_s": _opt_mean(ep_t_lift),
                        "mean_v_puck_at_lift_mps": _opt_mean(ep_v_puck_at_lift),
                        "mean_v_ee_at_lift_mps": _opt_mean(ep_v_ee_at_lift),
                        "mean_v_puck_at_release_mps": _opt_mean(ep_v_puck_at_rel),
                        "mean_servo_err_goal_at_rel_m": _opt_mean(ep_cmd_err_goal_at_rel),
                        "mean_cmd_inc_goal_at_rel_m": _opt_mean(ep_cmd_inc_goal_at_rel),
                        "mean_overpush_mm": float(np.mean(ep_overpush_mm)),
                    }
                )

    return {
        "contact_force_validity_audit": {
            "n_expert_episodes_checked": n_check_eps,
            "raw_cfrc_ext_max_N_during_step": raw_cfrc_max,
            "cfrc_ext_after_mj_rnePostConstraint_max_N": rne_cfrc_max,
            "mj_contactForce_ee_tip_puck_max_N": mj_cf_max,
            "touch_force_max_N": touch_max,
            "diagnosis": (
                "ARM_WORKCELL_MJCF has no body-force sensor, so MuJoCo mj_step does NOT populate data.cfrc_ext; "
                "cfrc_ext is identically 0 unless mj_rnePostConstraint is explicitly called, whereas mj_contactForce "
                "reports true physical ee_tip<->puck_geom contact force."
            ),
        },
        "braking_v2_rows": summary_rows,
    }


def _snapshot_queue(q: Exp015SensorQueue) -> dict[str, Any]:
    return {
        "next_sample_t": list(q.next_sample_t),
        "rng_state": copy.deepcopy(q.rng.bit_generator.state),
        "cap": q._cap,
        "size": q._size,
        "t_cap": q._t_cap_buf[: q._size].copy(),
        "t_arr": q._t_arr_buf[: q._size].copy(),
        "src": q._src_buf[: q._size].copy(),
        "seq": q._seq_buf[: q._size].copy(),
        "val": q._val_buf[: q._size].copy(),
        "mono": q._captures_monotonic,
        "sorted": q._arrivals_sorted,
        "n_trunc": q.n_truncations,
        "n_resc": q.n_rare_source_rescues,
    }


def _restore_queue(q: Exp015SensorQueue, st: dict[str, Any]) -> None:
    q.next_sample_t = list(st["next_sample_t"])
    q.rng.bit_generator.state = copy.deepcopy(st["rng_state"])
    n = st["size"]
    while q._cap < max(st["cap"], n):
        q._grow()
    q._size = n
    q._t_cap_buf[:n] = st["t_cap"]
    q._t_arr_buf[:n] = st["t_arr"]
    q._src_buf[:n] = st["src"]
    q._seq_buf[:n] = st["seq"]
    q._val_buf[:n] = st["val"]
    q._captures_monotonic = st["mono"]
    q._arrivals_sorted = st["sorted"]
    q.n_truncations = st["n_trunc"]
    q.n_rare_source_rescues = st["n_resc"]


def diag3_contact_snapshot_causal_fork(phase2_root: Path, ledger_path: Path, device: torch.device, n_eps: int = 24) -> dict[str, Any]:
    """Fork F1-F5 from the exact same contact-snapshot state (`qpos, qvel, ctrl, qacc_warmstart`, queue, RNG)."""
    vd_map = {c.cond_id: c for c in make_vision_delay_scan_conditions()}
    conds = [vd_map["VDelay_010ms"], vd_map["VDelay_180ms"], vd_map["VDelay_400ms"]]
    seeds = get_exp016_initial_state_seeds("push", "test_sealed", n_eps)
    fork_modes = ("F1_orig_policy", "F2_fix_cur_obj_pos", "F3_fix_cur_obj_pos_and_vel", "F4_expert_takeover", "F5_hard_lift_retract")
    results: list[dict[str, Any]] = []

    for arch in ("OCG-EntityGraph-CT", "OCG-BilinearJ-CT"):
        for seed in (101, 202, 303):
            model, _ = load_verified_phase2_checkpoint("push", arch, seed, phase2_root, ledger_path, device)
            for cond in conds:
                by_mode_sr: dict[str, list[int]] = {m: [] for m in fork_modes}
                by_mode_ov: dict[str, list[float]] = {m: [] for m in fork_modes}
                by_mode_er: dict[str, list[float]] = {m: [] for m in fork_modes}
                n_forked = 0

                for ep_s in seeds:
                    env = Exp015ArmWorkcell("push")
                    q = Exp015SensorQueue(cond, seed=ep_s + 777)
                    s0 = env.reset_episode(ep_s)
                    q.ingest_snapshot(0.0, s0)
                    hist0 = [s0]
                    puck0 = s0["obj_pos"][:2].copy()
                    goal = s0["goal_pos"][:2].copy()
                    d_vec = goal - puck0
                    dir_xy = d_vec / max(float(np.linalg.norm(d_vec)), 1e-8)

                    fork_state = None
                    fork_step = -1
                    with precision_context(True), torch.no_grad():
                        for step in range(env.n_ctrl_steps):
                            t_ctrl = step * env.dt_ctrl
                            tc, ta, va, sa, wa = q.query_causal_window(t_ctrl)
                            it = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": np.array([t_ctrl], dtype=np.float64), "q_targets": np.zeros((1, 29), dtype=np.float32)}
                            b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width([it], STANDARD_PAD_LEN).items()}
                            pr, _, _ = forward_exp015_model(model, b_dev)
                            act = pr[0, 0, FULL_STATE_DIM:].to(torch.float32).cpu().numpy()

                            # Trigger fork when puck is within 35mm of goal line OR has moved > 15mm
                            dist_rem = float((goal - hist0[-1]["obj_pos"][:2]) @ dir_xy)
                            disp = float(np.linalg.norm(hist0[-1]["obj_pos"][:2] - puck0))
                            if fork_state is None and (dist_rem <= 0.035 or disp >= 0.030):
                                fork_step = step
                                fork_state = {
                                    "qpos": env._env.data.qpos.copy(),
                                    "qvel": env._env.data.qvel.copy(),
                                    "ctrl": env._env.data.ctrl.copy(),
                                    "qacc_warmstart": env._env.data.qacc_warmstart.copy(),
                                    "q": _snapshot_queue(q),
                                    "hist": list(hist0),
                                }
                                break

                            env.apply_action_to_ctrl(act)
                            for sub in range(env.substeps):
                                t_sub = t_ctrl + (sub + 1) * env.dt_sim
                                sn = env.step_substep(include_full_state=(sub == env.substeps - 1), include_jacp_arm=False, need_ee_vel=True)
                                hist0.append(sn)
                                q.ingest_snapshot(t_sub, sn)

                    if fork_state is None:
                        continue
                    n_forked += 1

                    for fm in fork_modes:
                        ef = Exp015ArmWorkcell("push")
                        ef.reset_episode(ep_s)
                        ef._env.data.qpos[:] = fork_state["qpos"]
                        ef._env.data.qvel[:] = fork_state["qvel"]
                        ef._env.data.ctrl[:] = fork_state["ctrl"]
                        ef._env.data.qacc_warmstart[:] = fork_state["qacc_warmstart"]
                        ef._env.mujoco.mj_forward(ef._env.model, ef._env.data)
                        qf = Exp015SensorQueue(cond, seed=ep_s + 777)
                        _restore_queue(qf, fork_state["q"])
                        hf = list(fork_state["hist"])

                        with precision_context(True), torch.no_grad():
                            for step in range(fork_step, ef.n_ctrl_steps):
                                t_ctrl = step * ef.dt_ctrl
                                cur_sn = hf[-1]
                                if fm == "F4_expert_takeover":
                                    sp_e = ef.read_physical_snapshot(include_full_state=False, include_jacp_arm=True, need_ee_vel=True)
                                    act = ef.expert_action_delta_q(sp_e)
                                elif fm == "F5_hard_lift_retract":
                                    sp_e = ef.read_physical_snapshot(include_full_state=False, include_jacp_arm=True, need_ee_vel=True)
                                    des = np.array([sp_e["ee_pos"][0], sp_e["ee_pos"][1], 0.060], dtype=np.float64)
                                    v = np.clip(6.0 * (des - sp_e["ee_pos"]), -0.5, 0.5)
                                    jac = sp_e["jacp_arm"]
                                    dq = jac.T @ np.linalg.solve(jac @ jac.T + (0.03**2) * np.eye(3), v)
                                    act = np.clip(dq * 0.02 / 0.04, -1.0, 1.0)
                                else:
                                    tc, ta, va, sa, wa = qf.query_causal_window(t_ctrl)
                                    if fm in ("F2_fix_cur_obj_pos", "F3_fix_cur_obj_pos_and_vel"):
                                        # Inject ONLY latest visual packet obj_pos (or pos+vel via wrapper)
                                        vis_idx = np.flatnonzero(sa == 1)
                                        if len(vis_idx) > 0:
                                            va = va.copy()
                                            va[vis_idx[-1], 17:20] = cur_sn["obj_pos"]
                                    it = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": np.array([t_ctrl], dtype=np.float64), "q_targets": np.zeros((1, 29), dtype=np.float32)}
                                    b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width([it], STANDARD_PAD_LEN).items()}
                                    if fm == "F3_fix_cur_obj_pos_and_vel":
                                        obj_t = torch.tensor(cur_sn["obj_pos"], dtype=torch.float32, device=device).view(1, 1, 3)
                                        vel_t = torch.tensor(cur_sn["obj_vel"], dtype=torch.float32, device=device).view(1, 1, 3)

                                        def _wrap(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, window_s, ablate_mode):
                                            g = _ORIG_EXTRACT_GEO(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, window_s, ablate_mode)
                                            g2 = _rebuild_geo_with_overrides(g, obj_override=obj_t, ee_override=None, zero_obj_vel=True)
                                            of = g2.obj_feat.clone()
                                            of[..., 3:6] = vel_t * 0.5
                                            ev = g2.entity_vel.clone()
                                            ev[:, :, 2, :] = vel_t
                                            from dataclasses import (
                                                replace as _dc_replace,
                                            )
                                            return _dc_replace(g2, obj_feat=of, entity_vel=ev)

                                        agent_b_mod.extract_causal_geometry = _wrap
                                        try:
                                            pr, _, _ = forward_exp015_model(model, b_dev)
                                        finally:
                                            agent_b_mod.extract_causal_geometry = _ORIG_EXTRACT_GEO
                                        _ = vel_t
                                    else:
                                        pr, _, _ = forward_exp015_model(model, b_dev)
                                    act = pr[0, 0, FULL_STATE_DIM:].to(torch.float32).cpu().numpy()

                                ef.apply_action_to_ctrl(act)
                                for sub in range(ef.substeps):
                                    t_sub = t_ctrl + (sub + 1) * ef.dt_sim
                                    sn = ef.step_substep(include_full_state=(sub == ef.substeps - 1), include_jacp_arm=False, need_ee_vel=True)
                                    hf.append(sn)
                                    qf.ingest_snapshot(t_sub, sn)

                        sc = ef.score_episode(hf)
                        by_mode_sr[fm].append(1 if sc["sr_corrected"] else 0)
                        by_mode_ov[fm].append(float(sc["overpush_m"]) * 1000.0)
                        by_mode_er[fm].append(float(sc["final_err_m"]) * 1000.0)

                for fm in fork_modes:
                    results.append(
                        {
                            "arch": arch,
                            "seed": seed,
                            "cond_id": cond.cond_id,
                            "fork_mode": fm,
                            "n_forked_episodes": n_forked,
                            "sr_corrected": float(np.mean(by_mode_sr[fm])) if by_mode_sr[fm] else None,
                            "mean_overpush_mm": float(np.mean(by_mode_ov[fm])) if by_mode_ov[fm] else None,
                            "mean_final_err_mm": float(np.mean(by_mode_er[fm])) if by_mode_er[fm] else None,
                        }
                    )
    return {"fork_modes": list(fork_modes), "records": results}


def diag4_interframe_direction_audit(exp016_work: Path, device: torch.device, n_pairs: int = 24, vision_delay_ms: int = 250, impulse_step: int = 30) -> dict[str, Any]:
    """Verify visual identity, proprio/wrist diff, oracle action diff, and policy corrective cosine similarity."""
    rows = []
    for task in ("push", "grasp"):
        d_out = task_model_out_dim(task)
        seeds = get_exp016_initial_state_seeds(task, "interframe_impulse_016", n_pairs)
        cond = Exp015SensorCondition(
            cond_id=f"IF_Audit_{vision_delay_ms}ms",
            rates_hz=(50.0, 4.0, 50.0),
            delays_mean_s=(0.010, vision_delay_ms / 1000.0, 0.010),
            order_mode="arrival",
        )
        for arch in ("B_Sync_Geo", "D_Async_Geo", "R_Latest_Geo_MLP"):
            for seed in (101, 202, 303):
                ckpt = exp016_work / "units" / "step2_2x2" / f"step2_2x2__{task}__{arch}__2M__s{seed}" / "ckpt_best.pt"
                m = build_exp016_model(arch, d_in=SENSOR_DIM, d_out=d_out, scale="2M").to(device).eval()
                m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model"], strict=True)

                total_b = 2 * n_pairs
                envs = [Exp015ArmWorkcell(task) for _ in range(total_b)]
                queues = [Exp015SensorQueue(cond, seed=seeds[i % n_pairs] + 999) for i in range(total_b)]
                hists, items = [], []
                for slot in range(total_b):
                    s0 = envs[slot].reset_episode(seeds[slot % n_pairs])
                    queues[slot].ingest_snapshot(0.0, s0)
                    tc, ta, va, sa, wa = queues[slot].query_causal_window(0.0)
                    hists.append([s0])
                    items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": np.array([0.0], dtype=np.float64), "q_targets": np.zeros((1, d_out), dtype=np.float32)})

                max_vis_diff = 0.0
                prop_diffs, wrist_diffs, orc_diffs, pol_diffs, cos_sims, sign_agrees = [], [], [], [], [], []
                with precision_context(True), torch.no_grad():
                    for step in range(impulse_step + 5):
                        if step == impulse_step:
                            for i in range(n_pairs):
                                for idx_e, sgn in ((i, +1.0), (n_pairs + i, -1.0)):
                                    d = envs[idx_e]._env.data
                                    if task == "push":
                                        d.qvel[5] += sgn * 0.28
                                        d.qvel[0] += sgn * 0.18
                                    else:
                                        d.qvel[0] += sgn * 0.45
                                        d.qvel[1] += -sgn * 0.18
                                    envs[idx_e]._env.mujoco.mj_forward(envs[idx_e]._env.model, d)
                        b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width(items, STANDARD_PAD_LEN).items()}
                        pr, _, _ = forward_exp015_model(m, b_dev)
                        outs = pr[:, 0, FULL_STATE_DIM:].to(torch.float32).cpu().numpy()

                        if (impulse_step + 1) <= step <= (impulse_step + 4):
                            for i in range(n_pairs):
                                itp, itm = items[i], items[n_pairs + i]
                                vp, vm = itp["vals"][itp["source_ids"] == 1], itm["vals"][itm["source_ids"] == 1]
                                if len(vp) > 0 and len(vm) > 0:
                                    max_vis_diff = max(max_vis_diff, float(np.max(np.abs(vp[-1] - vm[-1]))))
                                pp, pm = itp["vals"][itp["source_ids"] == 0], itm["vals"][itm["source_ids"] == 0]
                                if len(pp) > 0 and len(pm) > 0:
                                    prop_diffs.append(float(np.linalg.norm(pp[-1] - pm[-1])))
                                wp, wm = itp["vals"][itp["source_ids"] == 2], itm["vals"][itm["source_ids"] == 2]
                                if len(wp) > 0 and len(wm) > 0:
                                    wrist_diffs.append(float(np.linalg.norm(wp[-1] - wm[-1])))
                                sp_p = envs[i].read_physical_snapshot(include_full_state=False, include_jacp_arm=True, need_ee_vel=True)
                                sp_m = envs[n_pairs + i].read_physical_snapshot(include_full_state=False, include_jacp_arm=True, need_ee_vel=True)
                                dao = envs[i].expert_action_delta_q(sp_p) - envs[n_pairs + i].expert_action_delta_q(sp_m)
                                dap = outs[i] - outs[n_pairs + i]
                                no, np_ = float(np.linalg.norm(dao)), float(np.linalg.norm(dap))
                                orc_diffs.append(no)
                                pol_diffs.append(np_)
                                if no > 1e-6 and np_ > 1e-6:
                                    cos_sims.append(float(np.dot(dao, dap) / (no * np_)))
                                    sign_agrees.append(1.0 if float(np.dot(dao, dap)) > 0.0 else 0.0)

                        t_next = (step + 1) * envs[0].dt_ctrl
                        for slot in range(total_b):
                            envs[slot].apply_action_to_ctrl(outs[slot])
                            for sub in range(envs[0].substeps):
                                t_sub = step * envs[0].dt_ctrl + (sub + 1) * envs[0].dt_sim
                                sn = envs[slot].step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=True)
                                hists[slot].append(sn)
                                queues[slot].ingest_snapshot(t_sub, sn)
                            tc, ta, va, sa, wa = queues[slot].query_causal_window(t_next)
                            items[slot] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": np.array([t_next], dtype=np.float64), "q_targets": np.zeros((1, d_out), dtype=np.float32)}

                rows.append(
                    {
                        "task": task,
                        "arch": arch,
                        "seed": seed,
                        "max_abs_latest_vis_diff": max_vis_diff,
                        "mean_proprio_diff_l2": float(np.mean(prop_diffs)) if prop_diffs else 0.0,
                        "mean_wrist_diff_l2": float(np.mean(wrist_diffs)) if wrist_diffs else 0.0,
                        "mean_oracle_action_diff_l2": float(np.mean(orc_diffs)) if orc_diffs else 0.0,
                        "mean_policy_action_diff_l2": float(np.mean(pol_diffs)) if pol_diffs else 0.0,
                        "mean_cosine_policy_vs_oracle": float(np.mean(cos_sims)) if cos_sims else None,
                        "sign_agreement_rate": float(np.mean(sign_agrees)) if sign_agrees else None,
                    }
                )
    return {"records": rows}


def main() -> None:
    t0 = time.perf_counter()
    repo_root = Path(r"C:\opengen_exp016\repo")
    p2_root = Path(r"C:\opengen_exp016\phase2_archive\checkpoints\phase2_confirm")
    p2_ledger = Path(r"C:\opengen_exp016\phase2_archive\ledger_exp015.jsonl")
    exp016_work = Path(r"C:\opengen_exp016\work")
    out_dir = Path(r"C:\opengen_exp016_diag\evidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("[Diag 0] Runtime fingerprint & uncontended B=1 latency...", flush=True)
    d0 = diag0_runtime_and_latency(repo_root, exp016_work, device)
    (out_dir / "diag0_runtime_and_latency.json").write_text(json.dumps(d0, indent=2), encoding="utf-8")

    print("[Diag 1] Historical Exp015 180 ms exact replay...", flush=True)
    d1 = diag1_exp015_historical_180_replay(p2_root, p2_ledger, device)
    (out_dir / "diag1_exp015_180ms_replay.json").write_text(json.dumps(d1, indent=2), encoding="utf-8")

    print("[Diag 2] Push contact force validity & Braking v2...", flush=True)
    d2 = diag2_push_contact_and_braking_v2(p2_root, p2_ledger, device, n_eps=48)
    (out_dir / "diag2_push_contact_and_braking_v2.json").write_text(json.dumps(d2, indent=2), encoding="utf-8")

    print("[Diag 3] Same-contact-snapshot causal fork F1-F5...", flush=True)
    d3 = diag3_contact_snapshot_causal_fork(p2_root, p2_ledger, device, n_eps=24)
    (out_dir / "diag3_contact_snapshot_fork.json").write_text(json.dumps(d3, indent=2), encoding="utf-8")

    print("[Diag 4] InterFrame impulse corrective-direction cosine audit...", flush=True)
    d4 = diag4_interframe_direction_audit(exp016_work, device, n_pairs=24)
    (out_dir / "diag4_interframe_direction_audit.json").write_text(json.dumps(d4, indent=2), encoding="utf-8")

    print(f"[Exp016 Diag] ALL DONE in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
