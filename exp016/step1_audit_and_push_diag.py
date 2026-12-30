"""Exp016 Step 1: Zero-retraining audit of Exp015 Phase 2 checkpoints (1A-1E).

Sub-steps:
  - 1A: Strict 72/72 SHA-256 & `(task, arch, seed, d_out)` binding audit (zero fallback).
  - 1B: Dual 180 ms discrepancy (`S3_fixed_delay_180ms` vs `VDelay_180ms`):
        deep-dive on `OCG-BilinearJ-CT / push / s303` across batching & precision modes,
        followed by all 24 Push units (`8 models x 3 seeds`) fixed-width IEEE FP32 verification.
  - 1C: Grasp last-0.60 s Stage-5 -> Stage-6 failure taxonomy (`dropped`, `overshot_goal`,
        `swing_back`, `gripper_reopen`) on `S0`, `250 ms`, `400 ms` + horizontal carry distance audit.
  - 1D: `S8_dup_burst_4x` duplicate vs `max_window_events=108` truncation 4-way disentanglement
        (`Q1_raw_S0`, `Q2_dup4x_full_cap432`, `Q3_short_history_27`, `Q4_orig_S8_cap108`).
  - 1E: Push overshoot & extrapolation 5-way zero-retraining intervention (`E1_orig`,
        `E2_no_obj_extrap`, `E3_no_wrist_integ`, `E4_no_both_extrap`, `E5_oracle_obj_upper_bound`)
        at `10, 180, 400 ms` on `diag_explore_016` and `test_sealed`, plus live `cfrc_ext` vs
        `touch_force` check and expert braking-frame ratio.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

import exp015.models.agent_b as agent_b_mod
from exp015.contracts import FULL_STATE_DIM, forward_exp015_model, task_model_out_dim
from exp015.env_and_scorers import (
    PERTURBATION_BY_ID,
    Exp015ArmWorkcell,
    Exp015SensorCondition,
    Exp015SensorQueue,
    aggregate_task_scores,
    collect_exp015_demonstrations,
    make_vision_delay_scan_conditions,
)
from exp016 import NONTRUNC_DUP4X_PAD_LEN, STANDARD_PAD_LEN
from exp016.checkpoints_and_splits import (
    collate_exp016_fixed_width,
    evaluate_closed_loop_exp016,
    get_exp016_initial_state_seeds,
    load_verified_phase2_checkpoint,
    precision_context,
    verify_all_phase2_checkpoints,
)

PUSH_MODELS_ALL: tuple[str, ...] = (
    "OCG-EntityGraph-CT",
    "OCG-BilinearJ-CT",
    "Ref-Sync-ZOH-Grid",
    "Ref-MW-CTAttn",
    "MRH-FastSlowCascade",
    "Sync-ZOH-Age-Extrap",
    "Sync-ZOH-Age",
    "Ref-LMW-Mamba",
)
S8_MODELS: tuple[str, ...] = (
    "OCG-EntityGraph-CT",
    "OCG-BilinearJ-CT",
    "Ref-MW-CTAttn",
    "Ref-Sync-ZOH-Grid",
)
SEEDS_3: tuple[int, ...] = (101, 202, 303)

_PATCH_LOCK = threading.Lock()
_ORIG_EXTRACT_GEO = agent_b_mod.extract_causal_geometry
_ORACLE_TRUE_OBJ: list[torch.Tensor | None] = [None]


@contextmanager
def patch_agent_b_extrapolation(mode: str) -> Iterator[None]:
    """Non-invasively toggle object/wrist extrapolation or oracle object override in `agent_b`.

    Modes:
      - `E1_orig`: unchanged
      - `E2_no_obj_extrap`: turn OFF 2-frame object velocity extrapolation (`obj_hat = obj_vis`, `obj_vel = 0`)
      - `E3_no_wrist_integ`: turn OFF wrist Voronoi velocity integration (`dp_ee_now = 0`, `ee_hat = ee_vis`)
      - `E4_no_both_extrap`: both E2 and E3 off
      - `E5_oracle_obj_upper_bound`: replace visual `obj_pos` with current ground-truth `obj_pos`
        (**diagnostic_upper_bound_only=True**)
    """
    if mode not in ("E1_orig", "E2_no_obj_extrap", "E3_no_wrist_integ", "E4_no_both_extrap", "E5_oracle_obj_upper_bound"):
        raise ValueError(f"Unknown extrapolation patch mode: {mode!r}")

    with _PATCH_LOCK:
        def _wrapped(
            times: torch.Tensor,
            vals: torch.Tensor,
            source_ids: torch.Tensor,
            weights: torch.Tensor,
            valid_mask: torch.Tensor,
            q_times: torch.Tensor,
            arrival_times: torch.Tensor | None,
            window_s: float,
            ablate_mode: str | None,
        ) -> Any:
            if mode == "E1_orig":
                return _ORIG_EXTRACT_GEO(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, window_s, ablate_mode)

            if mode == "E5_oracle_obj_upper_bound":
                # Replace visual obj_pos slice [17:20] on ALL valid vision events with current true obj_pos
                true_obj = _ORACLE_TRUE_OBJ[0]
                if true_obj is not None:
                    vals_mod = vals.clone()
                    is_vis = (source_ids == 1) & valid_mask.bool()
                    vals_mod[:, :, 17:20] = torch.where(
                        is_vis.unsqueeze(-1),
                        true_obj.unsqueeze(1).to(vals_mod.dtype),
                        vals_mod[:, :, 17:20],
                    )
                    # Also zero object velocity extrapolation since oracle pos is already current
                    geo = _ORIG_EXTRACT_GEO(times, vals_mod, source_ids, weights, valid_mask, q_times, arrival_times, window_s, ablate_mode)
                    bsz, n_q, _ = geo.obj_feat.shape
                    obj_cur = true_obj.unsqueeze(1).expand(bsz, n_q, 3).to(geo.entity_pos.dtype)
                    return _rebuild_geo_with_overrides(geo, obj_override=obj_cur, ee_override=None, zero_obj_vel=True)
                return _ORIG_EXTRACT_GEO(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, window_s, ablate_mode)

            # Compute unextrapolated latest snapshots from the same causal mask
            geo = _ORIG_EXTRACT_GEO(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, window_s, ablate_mode)
            if ablate_mode == "no_geo_prior":
                return geo

            bsz, n_q = geo.entity_pos.shape[0], geo.entity_pos.shape[1]
            device = vals.device
            t_cap_64 = times.to(torch.float64)
            neg_inf = torch.tensor(-1e30, device=device, dtype=torch.float64)
            mask_v = geo.causal_mask & (geo.src_clean == 1)
            has_v = mask_v.any(dim=1, keepdim=True)
            t_lat = torch.where(mask_v, t_cap_64, neg_inf).max(dim=1, keepdim=True).values
            is_lat = mask_v & (t_cap_64 >= (t_lat - 1e-11))
            w_lat = is_lat.to(torch.float32) / is_lat.to(torch.float32).sum(dim=1, keepdim=True).clamp(min=1.0)
            v30 = geo.vals_clean[:, :, :30]
            ee_vis = torch.where(has_v, torch.einsum("bn,bnd->bd", w_lat, v30[:, :, 14:17]), torch.zeros((bsz, 3), device=device))
            obj_vis = torch.where(has_v, torch.einsum("bn,bnd->bd", w_lat, v30[:, :, 17:20]), torch.zeros((bsz, 3), device=device))

            obj_ov = obj_vis.unsqueeze(1).expand(bsz, n_q, 3) if mode in ("E2_no_obj_extrap", "E4_no_both_extrap") else None
            ee_ov = ee_vis.unsqueeze(1).expand(bsz, n_q, 3) if mode in ("E3_no_wrist_integ", "E4_no_both_extrap") else None
            zero_ov = mode in ("E2_no_obj_extrap", "E4_no_both_extrap")
            zero_dp = mode in ("E3_no_wrist_integ", "E4_no_both_extrap")
            return _rebuild_geo_with_overrides(geo, obj_override=obj_ov, ee_override=ee_ov, zero_obj_vel=zero_ov, zero_dp_ee=zero_dp)

        agent_b_mod.extract_causal_geometry = _wrapped
        try:
            yield
        finally:
            agent_b_mod.extract_causal_geometry = _ORIG_EXTRACT_GEO
            _ORACLE_TRUE_OBJ[0] = None


def _rebuild_geo_with_overrides(
    geo: Any,
    obj_override: torch.Tensor | None = None,
    ee_override: torch.Tensor | None = None,
    zero_obj_vel: bool = False,
    zero_dp_ee: bool = False,
) -> Any:
    """Recompute entity positions, velocities, displacements, and entity features consistently."""
    base_pos = geo.entity_pos[:, :, 0, :]
    ee_hat = ee_override if ee_override is not None else geo.entity_pos[:, :, 1, :]
    obj_hat = obj_override if obj_override is not None else geo.entity_pos[:, :, 2, :]
    goal_hat = geo.entity_pos[:, :, 3, :]

    base_vel = geo.entity_vel[:, :, 0, :]
    ee_vel = geo.entity_vel[:, :, 1, :]
    obj_vel = torch.zeros_like(geo.entity_vel[:, :, 2, :]) if zero_obj_vel else geo.entity_vel[:, :, 2, :]

    vis_valid_q = geo.has_mod[:, 1:2].unsqueeze(1).expand_as(ee_hat[..., 0:1])
    d_ee_goal = agent_b_mod._disp_features(goal_hat - ee_hat, geo.cos_q0, geo.sin_q0, vis_valid_q)
    d_ee_obj = agent_b_mod._disp_features(obj_hat - ee_hat, geo.cos_q0, geo.sin_q0, vis_valid_q)
    d_obj_goal = agent_b_mod._disp_features(goal_hat - obj_hat, geo.cos_q0, geo.sin_q0, vis_valid_q)

    # Patch EE feat [0:3]=ee_hat, [12:15]=dp_ee_now, [15:25]=d_ee_obj/goal slices
    ee_feat = geo.ee_feat.clone()
    ee_feat[..., 0:3] = ee_hat
    if zero_dp_ee:
        ee_feat[..., 12:15] = 0.0
    ee_feat[..., 15:18] = d_ee_obj[..., 3:6]
    ee_feat[..., 18:21] = d_ee_goal[..., 3:6]
    ee_feat[..., 21:22] = d_ee_obj[..., 6:7]
    ee_feat[..., 22:23] = d_ee_goal[..., 6:7]
    ee_feat[..., 23:24] = d_ee_obj[..., 7:8]
    ee_feat[..., 24:25] = d_ee_goal[..., 7:8]

    obj_feat = torch.cat([obj_hat, obj_vel * 0.5, d_obj_goal, d_ee_obj[..., 0:3]], dim=-1)
    goal_feat = torch.cat([goal_hat, d_ee_goal[..., 0:3], d_obj_goal[..., 0:3], vis_valid_q.to(torch.float32)], dim=-1)
    rel_triad_feat = torch.cat([d_ee_goal, d_ee_obj, d_obj_goal], dim=-1)

    return replace(
        geo,
        ee_feat=ee_feat,
        obj_feat=obj_feat,
        goal_feat=goal_feat,
        entity_pos=torch.stack([base_pos, ee_hat, obj_hat, goal_hat], dim=2),
        entity_vel=torch.stack([base_vel, ee_vel, obj_vel, base_vel], dim=2),
        rel_triad_feat=rel_triad_feat,
    )


def run_step1a_checkpoint_audit(phase2_root: Path, ledger_path: Path) -> dict[str, Any]:
    """1A: Strict 72/72 Phase 2 checkpoint binding verification."""
    res = verify_all_phase2_checkpoints(phase2_root, ledger_path, verify_sha256=True)
    # Strip full per-file list into concise summary while verifying zero mismatches
    d_out_map = {"reach": 29, "push": 29, "grasp": 30}
    res["d_out_by_task"] = d_out_map
    res["binding_rule"] = "exact (task, arch, seed, scale=2M, d_out, config_hash, checkpoint_sha256, state_dict_sha256) with zero fallback"
    return res


def _run_dual_180_batch_probe(
    model: torch.nn.Module,
    conds_batch: list[Exp015SensorCondition],
    target_idx_s3: int,
    target_idx_vd: int,
    device: torch.device,
    split: str,
    n_eps: int,
    fixed_pad_len: int | None,
    strict_fp32: bool,
    use_bf16_amp: bool,
) -> dict[str, Any]:
    """Run one batching configuration containing `S3_fixed_delay_180ms` and `VDelay_180ms` and compare outputs."""
    d_out = task_model_out_dim("push")
    seeds = get_exp016_initial_state_seeds("push", split, n_eps)
    dummy_qy = np.zeros((1, d_out), dtype=np.float32)
    n_c = len(conds_batch)
    total_b = n_c * n_eps

    envs = [Exp015ArmWorkcell("push") for _ in range(total_b)]
    queues = [Exp015SensorQueue(c, seed=s + 777) for c in conds_batch for s in seeds]
    snaps_hists: list[list[dict[str, np.ndarray]]] = []
    batch_items: list[dict[str, Any]] = []
    qt0 = np.array([0.0], dtype=np.float64)
    for slot in range(total_b):
        s0 = envs[slot].reset_episode(seeds[slot % n_eps])
        queues[slot].ingest_snapshot(0.0, s0)
        tc, ta, va, sa, wa = queues[slot].query_causal_window(0.0)
        snaps_hists.append([s0])
        batch_items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt0, "q_targets": dummy_qy})

    n_ctrl = envs[0].n_ctrl_steps
    dt_ctrl, dt_sim, substeps = envs[0].dt_ctrl, envs[0].dt_sim, envs[0].substeps
    amp_en = bool(use_bf16_amp and (not strict_fp32) and device.type == "cuda")

    first_act_diff_step = -1
    max_act_diff_same_input = 0.0
    first_traj_1mm_step = -1
    s3_acts, vd_acts = [], []
    s3_obj, vd_obj = [], []
    s3_ee, vd_ee = [], []

    with precision_context(strict_fp32=strict_fp32), torch.no_grad():
        for step in range(n_ctrl):
            b_cpu = collate_exp016_fixed_width(batch_items, fixed_max_len=fixed_pad_len)
            b_dev = {k: v.to(device) for k, v in b_cpu.items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_en):
                pred, _, _ = forward_exp015_model(model, b_dev)
            outs = pred[:, 0, :].to(torch.float32).cpu().numpy()

            lo_s3, hi_s3 = target_idx_s3 * n_eps, (target_idx_s3 + 1) * n_eps
            lo_vd, hi_vd = target_idx_vd * n_eps, (target_idx_vd + 1) * n_eps
            a_s3 = outs[lo_s3:hi_s3, FULL_STATE_DIM:]
            a_vd = outs[lo_vd:hi_vd, FULL_STATE_DIM:]
            s3_acts.append(a_s3)
            vd_acts.append(a_vd)

            cur_s3_obj = np.stack([snaps_hists[k][-1]["obj_pos"] for k in range(lo_s3, hi_s3)], axis=0)
            cur_vd_obj = np.stack([snaps_hists[k][-1]["obj_pos"] for k in range(lo_vd, hi_vd)], axis=0)
            cur_s3_ee = np.stack([snaps_hists[k][-1]["ee_pos"] for k in range(lo_s3, hi_s3)], axis=0)
            cur_vd_ee = np.stack([snaps_hists[k][-1]["ee_pos"] for k in range(lo_vd, hi_vd)], axis=0)
            s3_obj.append(cur_s3_obj)
            vd_obj.append(cur_vd_obj)
            s3_ee.append(cur_s3_ee)
            vd_ee.append(cur_vd_ee)

            act_diff = float(np.max(np.abs(a_s3 - a_vd)))
            traj_diff = float(max(np.max(np.linalg.norm(cur_s3_obj - cur_vd_obj, axis=-1)), np.max(np.linalg.norm(cur_s3_ee - cur_vd_ee, axis=-1))))
            if first_act_diff_step < 0 and act_diff > 0.0:
                first_act_diff_step = step
                max_act_diff_same_input = act_diff
            if first_traj_1mm_step < 0 and traj_diff >= 0.001:
                first_traj_1mm_step = step

            t_next = (step + 1) * dt_ctrl
            qt_next = np.array([t_next], dtype=np.float64)
            base_t = step * dt_ctrl
            for slot in range(total_b):
                envs[slot].apply_action_to_ctrl(outs[slot, FULL_STATE_DIM:])
                for sub in range(substeps):
                    t_sub = base_t + (sub + 1) * dt_sim
                    is_last = (sub + 1) == substeps
                    wf = (t_sub + 1e-9) >= queues[slot].next_sample_t[2]
                    snap = envs[slot].step_substep(include_full_state=is_last, include_jacp_arm=False, need_ee_vel=(is_last or wf))
                    snaps_hists[slot].append(snap)
                    queues[slot].ingest_snapshot(t_sub, snap)
                if step + 1 < n_ctrl:
                    tc, ta, va, sa, wa = queues[slot].query_causal_window(t_next)
                    batch_items[slot] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt_next, "q_targets": dummy_qy}

    sc_s3 = [envs[k].score_episode(snaps_hists[k]) for k in range(target_idx_s3 * n_eps, (target_idx_s3 + 1) * n_eps)]
    sc_vd = [envs[k].score_episode(snaps_hists[k]) for k in range(target_idx_vd * n_eps, (target_idx_vd + 1) * n_eps)]
    sr_s3 = sum(1 for x in sc_s3 if x["sr_corrected"])
    sr_vd = sum(1 for x in sc_vd if x["sr_corrected"])
    return {
        "s3_success_count": sr_s3,
        "vd_success_count": sr_vd,
        "n_episodes": n_eps,
        "s3_sr": sr_s3 / n_eps,
        "vd_sr": sr_vd / n_eps,
        "first_action_diff_step": first_act_diff_step,
        "max_abs_action_diff_at_first_diff": max_act_diff_same_input,
        "max_abs_action_diff_overall": float(np.max(np.abs(np.stack(s3_acts, axis=1) - np.stack(vd_acts, axis=1)))),
        "trajectory_1mm_bifurcation_step": first_traj_1mm_step,
        "s3_obj_pos": np.stack(s3_obj, axis=1).astype(np.float32),
        "vd_obj_pos": np.stack(vd_obj, axis=1).astype(np.float32),
        "s3_ee_pos": np.stack(s3_ee, axis=1).astype(np.float32),
        "vd_ee_pos": np.stack(vd_ee, axis=1).astype(np.float32),
        "s3_actions": np.stack(s3_acts, axis=1).astype(np.float32),
        "vd_actions": np.stack(vd_acts, axis=1).astype(np.float32),
    }


def run_step1b_dual_180_audit(
    phase2_root: Path,
    ledger_path: Path,
    device: torch.device,
    traj_dir: Path,
    n_eps: int = 48,
) -> dict[str, Any]:
    """1B: Diagnose S3 vs VDelay_180ms discrepancy on BilinearJ/push/s303 and verify all 24 Push units."""
    traj_dir.mkdir(parents=True, exist_ok=True)
    c_s3 = PERTURBATION_BY_ID["S3_fixed_delay_180ms"]
    vd_map = {c.cond_id: c for c in make_vision_delay_scan_conditions()}
    c_vd = vd_map["VDelay_180ms"]

    # Original 6-condition groups from Exp015 Phase 2 (10+8 conditions chunked by 6)
    orig_grp_s3 = [
        PERTURBATION_BY_ID["S0_nominal"],
        PERTURBATION_BY_ID["S1_freq_vision_5hz"],
        PERTURBATION_BY_ID["S2_freq_inverted"],
        c_s3,
        PERTURBATION_BY_ID["S4_delay_jitter_sorted"],
        PERTURBATION_BY_ID["S5_pure_ooo_arrival"],
    ]
    orig_grp_vd = [
        PERTURBATION_BY_ID["S8_dup_burst_4x"],
        PERTURBATION_BY_ID["S9_combined"],
        vd_map["VDelay_010ms"],
        vd_map["VDelay_020ms"],
        vd_map["VDelay_040ms"],
        vd_map["VDelay_080ms"],
    ]
    # Note: VDelay_180ms was in the 3rd chunk with VDelay_120, 180, 250, 400
    orig_grp_vd_actual = [
        vd_map["VDelay_120ms"],
        c_vd,
        vd_map["VDelay_250ms"],
        vd_map["VDelay_400ms"],
    ]
    _ = orig_grp_vd  # keep documented

    # Deep-dive on OCG-BilinearJ-CT / push / s303 across batching & precision modes
    model_bj, meta_bj = load_verified_phase2_checkpoint("push", "OCG-BilinearJ-CT", 303, phase2_root, ledger_path, device)
    modes = [
        ("isolated_dynamic_pad__bf16_tf32", None, False, True, "isolated"),
        ("isolated_dynamic_pad__strict_fp32", None, True, False, "isolated"),
        ("isolated_fixed_pad_108__bf16_tf32", STANDARD_PAD_LEN, False, True, "isolated"),
        ("isolated_fixed_pad_108__strict_fp32", STANDARD_PAD_LEN, True, False, "isolated"),
        ("orig_6cond_mix__bf16_tf32", None, False, True, "orig_mix"),
        ("orig_6cond_mix__strict_fp32", None, True, False, "orig_mix"),
        ("orig_6cond_mix_fixed108__strict_fp32", STANDARD_PAD_LEN, True, False, "orig_mix"),
        ("swapped_pair__bf16_tf32", None, False, True, "swapped_pair"),
        ("swapped_pair__strict_fp32", STANDARD_PAD_LEN, True, False, "swapped_pair"),
    ]

    deep_dive: dict[str, Any] = {"unit": meta_bj, "modes": {}}
    saved_traj_arrays: dict[str, np.ndarray] = {}

    for m_name, pad_len, s_fp32, amp_bf16, layout in modes:
        if layout == "isolated":
            r_s3 = _run_dual_180_batch_probe(model_bj, [c_s3], 0, 0, device, "test_sealed", n_eps, pad_len, s_fp32, amp_bf16)
            r_vd = _run_dual_180_batch_probe(model_bj, [c_vd], 0, 0, device, "test_sealed", n_eps, pad_len, s_fp32, amp_bf16)
            act_d = float(np.max(np.abs(r_s3["s3_actions"] - r_vd["vd_actions"])))
            first_ad = -1
            for st in range(r_s3["s3_actions"].shape[1]):
                if float(np.max(np.abs(r_s3["s3_actions"][:, st] - r_vd["vd_actions"][:, st]))) > 0.0:
                    first_ad = st
                    break
            first_td = -1
            for st in range(r_s3["s3_obj_pos"].shape[1]):
                td = float(max(np.max(np.linalg.norm(r_s3["s3_obj_pos"][:, st] - r_vd["vd_obj_pos"][:, st], axis=-1)), np.max(np.linalg.norm(r_s3["s3_ee_pos"][:, st] - r_vd["vd_ee_pos"][:, st], axis=-1))))
                if td >= 0.001:
                    first_td = st
                    break
            entry = {
                "s3_success_count": r_s3["s3_success_count"],
                "vd_success_count": r_vd["vd_success_count"],
                "n_episodes": n_eps,
                "first_action_diff_step": first_ad,
                "max_abs_action_diff_overall": act_d,
                "trajectory_1mm_bifurcation_step": first_td,
            }
            if m_name in ("isolated_fixed_pad_108__strict_fp32", "isolated_dynamic_pad__bf16_tf32"):
                saved_traj_arrays[f"{m_name}_s3_obj"] = r_s3["s3_obj_pos"]
                saved_traj_arrays[f"{m_name}_vd_obj"] = r_vd["vd_obj_pos"]
                saved_traj_arrays[f"{m_name}_s3_actions"] = r_s3["s3_actions"]
                saved_traj_arrays[f"{m_name}_vd_actions"] = r_vd["vd_actions"]
        elif layout == "orig_mix":
            r_s3 = _run_dual_180_batch_probe(model_bj, orig_grp_s3, 3, 3, device, "test_sealed", n_eps, pad_len, s_fp32, amp_bf16)
            r_vd = _run_dual_180_batch_probe(model_bj, orig_grp_vd_actual, 1, 1, device, "test_sealed", n_eps, pad_len, s_fp32, amp_bf16)
            act_d = float(np.max(np.abs(r_s3["s3_actions"] - r_vd["vd_actions"])))
            first_ad = -1
            for st in range(r_s3["s3_actions"].shape[1]):
                if float(np.max(np.abs(r_s3["s3_actions"][:, st] - r_vd["vd_actions"][:, st]))) > 0.0:
                    first_ad = st
                    break
            first_td = -1
            for st in range(r_s3["s3_obj_pos"].shape[1]):
                td = float(max(np.max(np.linalg.norm(r_s3["s3_obj_pos"][:, st] - r_vd["vd_obj_pos"][:, st], axis=-1)), np.max(np.linalg.norm(r_s3["s3_ee_pos"][:, st] - r_vd["vd_ee_pos"][:, st], axis=-1))))
                if td >= 0.001:
                    first_td = st
                    break
            entry = {
                "s3_success_count": r_s3["s3_success_count"],
                "vd_success_count": r_vd["vd_success_count"],
                "n_episodes": n_eps,
                "first_action_diff_step": first_ad,
                "max_abs_action_diff_overall": act_d,
                "trajectory_1mm_bifurcation_step": first_td,
            }
            if m_name == "orig_6cond_mix__bf16_tf32":
                saved_traj_arrays[f"{m_name}_s3_obj"] = r_s3["s3_obj_pos"]
                saved_traj_arrays[f"{m_name}_vd_obj"] = r_vd["vd_obj_pos"]
                saved_traj_arrays[f"{m_name}_s3_actions"] = r_s3["s3_actions"]
                saved_traj_arrays[f"{m_name}_vd_actions"] = r_vd["vd_actions"]
        else:
            r_pair = _run_dual_180_batch_probe(model_bj, [c_vd, c_s3], 1, 0, device, "test_sealed", n_eps, pad_len, s_fp32, amp_bf16)
            entry = {k: v for k, v in r_pair.items() if not isinstance(v, np.ndarray)}
        deep_dive["modes"][m_name] = entry

    traj_path = traj_dir / "step1b_bilinearJ_push_s303_dual180.npz"
    np.savez_compressed(traj_path, **saved_traj_arrays)

    # Full 24-unit Push verification under fixed L_pad=108 + strict IEEE FP32
    all24_records: list[dict[str, Any]] = []
    n_discrepancies = 0
    for arch in PUSH_MODELS_ALL:
        for seed in SEEDS_3:
            mod, meta = load_verified_phase2_checkpoint("push", arch, seed, phase2_root, ledger_path, device)
            r_pair = _run_dual_180_batch_probe(mod, [c_s3, c_vd], 0, 1, device, "test_sealed", n_eps, STANDARD_PAD_LEN, True, False)
            ok_exact = (r_pair["s3_success_count"] == r_pair["vd_success_count"]) and (r_pair["max_abs_action_diff_overall"] <= 1e-6)
            if not ok_exact:
                n_discrepancies += 1
            all24_records.append(
                {
                    "arch": arch,
                    "seed": seed,
                    "s3_success_count": r_pair["s3_success_count"],
                    "vd_success_count": r_pair["vd_success_count"],
                    "max_abs_action_diff": r_pair["max_abs_action_diff_overall"],
                    "first_action_diff_step": r_pair["first_action_diff_step"],
                    "exact_match": ok_exact,
                }
            )
    return {
        "deep_dive_bilinearJ_s303": deep_dive,
        "trajectory_npz": str(traj_path),
        "all_24_fixed108_strict_fp32": {
            "n_units": len(all24_records),
            "n_discrepancies": n_discrepancies,
            "all_exact_match": n_discrepancies == 0,
            "records": all24_records,
        },
    }


def _classify_grasp_last_600ms_failures(
    snaps_ep: list[dict[str, np.ndarray]],
    ep_score: dict[str, Any],
    dt_sim: float = 0.002,
) -> str:
    """Classify Stage-5 -> Stage-6 Grasp failure into dropped / overshot_goal / swing_back / gripper_reopen."""
    if ep_score["sr_corrected"]:
        return "passed"
    if not ep_score["stages"]["s5_carry"]:
        return "failed_before_s5"
    tail = snaps_ep[-max(1, int(round(0.60 / dt_sim))):]
    zs = np.array([float(s["obj_pos"][2]) for s in tail], dtype=np.float64)
    gws = np.array([float(np.asarray(s["grip_w"]).reshape(-1)[0]) for s in tail], dtype=np.float64)
    objs = np.stack([np.asarray(s["obj_pos"], dtype=np.float64) for s in tail], axis=0)
    goal = np.asarray(tail[-1]["goal_pos"], dtype=np.float64)
    dists = np.linalg.norm(objs - goal[None, :], axis=-1)

    cube0_xy = np.asarray(snaps_ep[0]["obj_pos"], dtype=np.float64)[:2]
    horiz = goal[:2] - cube0_xy
    h_norm = float(np.linalg.norm(horiz))
    h_dir = horiz / max(h_norm, 1e-8)
    proj = (objs[:, :2] - goal[None, :2]) @ h_dir

    # Priority order based on physical mechanism
    if float(np.min(zs)) < 0.065 or (float(zs[-1]) < 0.085 and float(np.max(zs)) >= 0.085):
        return "dropped"
    if float(np.max(gws)) > 0.025:
        return "gripper_reopen"
    if h_norm > 0.01 and float(np.max(proj)) > 0.038:
        return "overshot_goal"
    # Swing-back / oscillation: came within 3.8cm then exited or large variance
    if bool(np.any(dists < 0.038)) and float(np.mean(dists[-150:])) >= 0.038:
        return "swing_back"
    if float(np.std(dists)) > 0.010:
        return "swing_back"
    return "steady_offset_unclassified"


def run_step1c_grasp_hold_taxonomy(
    phase2_root: Path,
    ledger_path: Path,
    device: torch.device,
    traj_dir: Path,
    n_eps: int = 48,
) -> dict[str, Any]:
    """1C: Grasp S0 / 250ms / 400ms final-0.60s replay & horizontal carry distance audit."""
    traj_dir.mkdir(parents=True, exist_ok=True)
    vd_map = {c.cond_id: c for c in make_vision_delay_scan_conditions()}
    conds = [PERTURBATION_BY_ID["S0_nominal"], vd_map["VDelay_250ms"], vd_map["VDelay_400ms"]]
    seeds = get_exp016_initial_state_seeds("grasp", "test_sealed", n_eps)

    # Audit initial horizontal carry distances on test_sealed
    env_tmp = Exp015ArmWorkcell("grasp")
    h_dists_mm = []
    for s in seeds:
        s0 = env_tmp.reset_episode(s)
        hd = float(np.linalg.norm(s0["goal_pos"][:2] - s0["obj_pos"][:2])) * 1000.0
        h_dists_mm.append(hd)
    h_arr = np.asarray(h_dists_mm, dtype=np.float64)

    records: list[dict[str, Any]] = []
    for arch in ("OCG-EntityGraph-CT", "OCG-BilinearJ-CT"):
        for seed in SEEDS_3:
            model, _ = load_verified_phase2_checkpoint("grasp", arch, seed, phase2_root, ledger_path, device)
            save_traj = (arch == "OCG-EntityGraph-CT" and seed == 303)
            for cond in conds:
                envs = [Exp015ArmWorkcell("grasp") for _ in range(n_eps)]
                queues = [Exp015SensorQueue(cond, seed=s + 777) for s in seeds]
                hists: list[list[dict[str, np.ndarray]]] = []
                batch_items: list[dict[str, Any]] = []
                qt0 = np.array([0.0], dtype=np.float64)
                dummy_qy = np.zeros((1, 30), dtype=np.float32)
                for i, s in enumerate(seeds):
                    s0 = envs[i].reset_episode(s)
                    queues[i].ingest_snapshot(0.0, s0)
                    tc, ta, va, sa, wa = queues[i].query_causal_window(0.0)
                    hists.append([s0])
                    batch_items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt0, "q_targets": dummy_qy})

                with precision_context(True), torch.no_grad():
                    for step in range(envs[0].n_ctrl_steps):
                        b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width(batch_items, STANDARD_PAD_LEN).items()}
                        pred, _, _ = forward_exp015_model(model, b_dev)
                        outs = pred[:, 0, :].to(torch.float32).cpu().numpy()
                        t_next = (step + 1) * envs[0].dt_ctrl
                        qt_next = np.array([t_next], dtype=np.float64)
                        base_t = step * envs[0].dt_ctrl
                        for i in range(n_eps):
                            envs[i].apply_action_to_ctrl(outs[i, FULL_STATE_DIM:])
                            for sub in range(envs[0].substeps):
                                t_sub = base_t + (sub + 1) * envs[0].dt_sim
                                is_last = (sub + 1) == envs[0].substeps
                                wf = (t_sub + 1e-9) >= queues[i].next_sample_t[2]
                                sn = envs[i].step_substep(include_full_state=is_last, include_jacp_arm=False, need_ee_vel=(is_last or wf))
                                hists[i].append(sn)
                                queues[i].ingest_snapshot(t_sub, sn)
                            if step + 1 < envs[0].n_ctrl_steps:
                                tc, ta, va, sa, wa = queues[i].query_causal_window(t_next)
                                batch_items[i] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt_next, "q_targets": dummy_qy}

                ep_scores = [envs[i].score_episode(hists[i]) for i in range(n_eps)]
                agg = aggregate_task_scores("grasp", ep_scores)
                labels = [_classify_grasp_last_600ms_failures(hists[i], ep_scores[i]) for i in range(n_eps)]
                tax_counts: dict[str, int] = {}
                for lb in labels:
                    tax_counts[lb] = tax_counts.get(lb, 0) + 1
                records.append(
                    {
                        "arch": arch,
                        "seed": seed,
                        "cond_id": cond.cond_id,
                        "n_episodes": n_eps,
                        "sr_corrected": agg["sr_corrected"],
                        "s5_carry_count": agg["funnel_counts"]["s5_carry"],
                        "s6_hold_count": agg["funnel_counts"]["s6_hold_300ms"],
                        "failure_taxonomy": tax_counts,
                    }
                )
                if save_traj and cond.cond_id == "VDelay_400ms":
                    tail_obj = np.stack([np.stack([s["obj_pos"] for s in hists[i][-300:]], axis=0) for i in range(n_eps)], axis=0)
                    tail_ee = np.stack([np.stack([s["ee_pos"] for s in hists[i][-300:]], axis=0) for i in range(n_eps)], axis=0)
                    tail_gw = np.stack([np.array([float(np.asarray(s["grip_w"]).reshape(-1)[0]) for s in hists[i][-300:]]) for i in range(n_eps)], axis=0)
                    goals = np.stack([hists[i][-1]["goal_pos"] for i in range(n_eps)], axis=0)
                    np.savez_compressed(
                        traj_dir / "step1c_entitygraph_grasp_s303_400ms.npz",
                        seeds=np.array(seeds, dtype=np.int64),
                        tail_obj_pos=tail_obj.astype(np.float32),
                        tail_ee_pos=tail_ee.astype(np.float32),
                        tail_grip_w=tail_gw.astype(np.float32),
                        goal_pos=goals.astype(np.float32),
                        labels=np.array(labels),
                    )

    return {
        "horizontal_carry_audit_test_sealed": {
            "n_episodes": n_eps,
            "count_lt_38mm": int(np.sum(h_arr < 38.0)),
            "count_ge_38mm": int(np.sum(h_arr >= 38.0)),
            "min_mm": float(np.min(h_arr)),
            "median_mm": float(np.median(h_arr)),
            "max_mm": float(np.max(h_arr)),
        },
        "records": records,
    }


def run_step1d_s8_disentanglement(
    phase2_root: Path,
    ledger_path: Path,
    device: torch.device,
    n_eps: int = 48,
) -> dict[str, Any]:
    """1D: Separate S8 duplicate invariance from max_window_events=108 truncation."""
    c_raw = PERTURBATION_BY_ID["S0_nominal"]
    c_dup = PERTURBATION_BY_ID["S8_dup_burst_4x"]
    configs = [
        ("Q1_raw_S0", c_raw, 0.60, STANDARD_PAD_LEN, STANDARD_PAD_LEN),
        ("Q2_dup4x_full_cap432", c_dup, 0.60, NONTRUNC_DUP4X_PAD_LEN, NONTRUNC_DUP4X_PAD_LEN),
        ("Q3_short_history_27", c_raw, 0.224, 27, 27),
        ("Q4_orig_S8_cap108", c_dup, 0.60, STANDARD_PAD_LEN, STANDARD_PAD_LEN),
    ]
    records: list[dict[str, Any]] = []
    for task in ("grasp", "push"):
        for arch in S8_MODELS:
            for seed in SEEDS_3:
                model, _ = load_verified_phase2_checkpoint(task, arch, seed, phase2_root, ledger_path, device)
                row: dict[str, Any] = {"task": task, "arch": arch, "seed": seed, "conditions": {}}
                for q_name, cond, win_s, cap_n, pad_n in configs:
                    res, _ = evaluate_closed_loop_exp016(
                        model=model,
                        task=task,
                        conditions=[cond],
                        device=device,
                        split="test_sealed",
                        n_eval_episodes=n_eps,
                        window_s=win_s,
                        max_window_events=cap_n,
                        fixed_pad_len=pad_n,
                        strict_fp32=True,
                        use_bf16_amp=False,
                    )
                    r0 = res[cond.cond_id]
                    row["conditions"][q_name] = {
                        "sr_corrected": r0["sr_corrected"],
                        "queue_truncations": r0["queue_truncations"],
                        "online_state_25d_nrmse": r0["online_state_25d_nrmse"],
                        "mean_overpush_mm": float(r0.get("mean_overpush_m", 0.0)) * 1000.0,
                    }
                records.append(row)
    return {"configs": [c[0] for c in configs], "records": records}


def run_step1e_push_overshoot_decomp(
    phase2_root: Path,
    ledger_path: Path,
    device: torch.device,
    n_eps: int = 48,
) -> dict[str, Any]:
    """1E: Zero-retraining Push extrapolation & overshoot 5-way decomposition + cfrc_ext & demo braking audit."""
    vd_map = {c.cond_id: c for c in make_vision_delay_scan_conditions()}
    conds = [vd_map["VDelay_010ms"], vd_map["VDelay_180ms"], vd_map["VDelay_400ms"]]
    extrap_modes = [
        ("E1_orig", False, False),
        ("E2_no_obj_extrap", False, False),
        ("E3_no_wrist_integ", False, False),
        ("E4_no_both_extrap", False, False),
        ("E5_oracle_obj_upper_bound", True, True),
    ]

    # Audit Push training demonstrations braking-frame fraction & live MuJoCo cfrc_ext vs touch_force
    push_demos = collect_exp015_demonstrations("push", "train", 220, dart_noise_std=0.14, n_sim_workers=4)
    total_ctrl = 0
    braking_ctrl = 0
    cfrc_nonzero_demos = 0
    touch_nonzero_demos = 0
    for ep in push_demos:
        acts = np.asarray(ep["ctrl_targets"], dtype=np.float64)[:, FULL_STATE_DIM:]
        anorms = np.linalg.norm(acts, axis=-1)
        total_ctrl += len(anorms)
        braking_ctrl += int(np.sum(anorms < 0.15))
        max_cf = max(float(np.linalg.norm(s.get("contact_force", np.zeros(3)))) for s in ep["sub_snaps"])
        max_tf = max(float(np.asarray(s.get("touch_force", np.zeros(1))).reshape(-1)[0]) for s in ep["sub_snaps"])
        if max_cf > 0.25:
            cfrc_nonzero_demos += 1
        if max_tf > 0.05:
            touch_nonzero_demos += 1

    deployable_records: list[dict[str, Any]] = []
    oracle_upper_bound_records: list[dict[str, Any]] = []

    for split in ("diag_explore_016", "test_sealed"):
        for arch in ("OCG-EntityGraph-CT", "OCG-BilinearJ-CT"):
            for seed in SEEDS_3:
                model, _ = load_verified_phase2_checkpoint("push", arch, seed, phase2_root, ledger_path, device)
                for mode_name, is_oracle, diag_only in extrap_modes:
                    def _set_oracle(val: torch.Tensor | None) -> None:
                        _ORACLE_TRUE_OBJ[0] = val

                    with patch_agent_b_extrapolation(mode_name):
                        res, _ = evaluate_closed_loop_exp016(
                            model=model,
                            task="push",
                            conditions=conds,
                            device=device,
                            split=split,
                            n_eval_episodes=n_eps,
                            fixed_pad_len=STANDARD_PAD_LEN,
                            strict_fp32=True,
                            use_bf16_amp=False,
                            oracle_obj_replace=is_oracle,
                            oracle_obj_setter=_set_oracle if is_oracle else None,
                        )
                    for c_id, rv in res.items():
                        rec = {
                            "split": split,
                            "arch": arch,
                            "seed": seed,
                            "mode": mode_name,
                            "cond_id": c_id,
                            "diagnostic_upper_bound_only": diag_only,
                            "sr_corrected": rv["sr_corrected"],
                            "mean_overpush_mm": float(rv["mean_overpush_m"]) * 1000.0,
                            "mean_settle_err_300ms_mm": float(rv["mean_settle_err_300ms_m"]) * 1000.0,
                            "mean_final_err_mm": float(rv["mean_final_err_m"]) * 1000.0,
                            "force_contact_rate": rv["force_contact_rate"],
                            "touch_nonzero_rate": rv["touch_nonzero_rate"],
                            "mean_force_contact_time_s": rv["mean_force_contact_time_s"],
                            "mean_disp_contact_time_s": rv["mean_disp_contact_time_s"],
                            "mean_stop_action_time_s": rv["mean_stop_action_time_s"],
                            "mean_goal_dir_speed_max_mps": rv["mean_goal_dir_speed_max_mps"],
                            "mean_goal_dir_speed_at_stop_mps": rv["mean_goal_dir_speed_at_stop_mps"],
                        }
                        if diag_only:
                            oracle_upper_bound_records.append(rec)
                        else:
                            deployable_records.append(rec)

    return {
        "push_demo_contact_and_braking_audit": {
            "n_demos": len(push_demos),
            "total_ctrl_frames": total_ctrl,
            "braking_ctrl_frames_norm_lt_0_15": braking_ctrl,
            "braking_frame_fraction": float(braking_ctrl / max(total_ctrl, 1)),
            "cfrc_ext_nonzero_demo_fraction": float(cfrc_nonzero_demos / max(len(push_demos), 1)),
            "touch_force_nonzero_demo_fraction": float(touch_nonzero_demos / max(len(push_demos), 1)),
        },
        "deployable_interventions": deployable_records,
        "diagnostic_upper_bound_only_oracle_obj": {
            "diagnostic_upper_bound_only": True,
            "warning": "NEVER mix oracle object upper-bound rows into deployable model comparisons.",
            "records": oracle_upper_bound_records,
        },
    }


def run_all_step1_audits(
    phase2_root: Path,
    ledger_path: Path,
    evidence_dir: Path,
    device: torch.device,
    n_eps: int = 48,
    parallel_substeps: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = evidence_dir / "trajectories"

    print("[Exp016 Step 1A] Verifying all 72 Phase 2 checkpoints...", flush=True)
    s1a = run_step1a_checkpoint_audit(phase2_root, ledger_path)
    if not s1a["all_verified"]:
        raise RuntimeError(f"Step 1A FAILED: {s1a['n_verified']}/72 verified, {s1a['n_mismatches']} mismatches")
    (evidence_dir / "step1a_manifest_entries.json").write_text(json.dumps(s1a["entries"], indent=2), encoding="utf-8")

    if parallel_substeps:
        sub_dir = evidence_dir / "_step1_parts"
        sub_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["TORCH_NUM_THREADS"] = "1"
        env["EXP015_SIM_WORKERS"] = "12"
        parts = ("1b", "1c", "1d", "1e")
        procs: dict[str, subprocess.Popen[str]] = {}
        for part in parts:
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "exp016.step1_audit_and_push_diag",
                "--part",
                part,
                "--phase2-root",
                str(phase2_root),
                "--phase2-ledger",
                str(ledger_path),
                "--evidence-dir",
                str(evidence_dir),
                "--n-eps",
                str(n_eps),
            ]
            print(f"[Exp016 Step 1] Launching parallel worker for {part.upper()} (EXP015_SIM_WORKERS=12)...", flush=True)
            procs[part] = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        for part, proc in procs.items():
            out_s, err_s = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Step {part.upper()} worker FAILED (exit={proc.returncode}):\nSTDOUT:\n{out_s[-2000:]}\nSTDERR:\n{err_s[-2000:]}"
                )
            print(f"[Exp016 Step 1] Worker {part.upper()} completed cleanly.", flush=True)

        s1b = json.loads((sub_dir / "step1b.json").read_text(encoding="utf-8"))
        s1c = json.loads((sub_dir / "step1c.json").read_text(encoding="utf-8"))
        s1d = json.loads((sub_dir / "step1d.json").read_text(encoding="utf-8"))
        s1e = json.loads((sub_dir / "step1e.json").read_text(encoding="utf-8"))
    else:
        print("[Exp016 Step 1B] Auditing S3 vs VDelay_180ms discrepancy...", flush=True)
        s1b = run_step1b_dual_180_audit(phase2_root, ledger_path, device, traj_dir, n_eps=n_eps)

        print("[Exp016 Step 1C] Replaying Grasp S0/250ms/400ms final 0.60s failures...", flush=True)
        s1c = run_step1c_grasp_hold_taxonomy(phase2_root, ledger_path, device, traj_dir, n_eps=n_eps)

        print("[Exp016 Step 1D] Disentangling S8 duplicate invariance vs 108 truncation...", flush=True)
        s1d = run_step1d_s8_disentanglement(phase2_root, ledger_path, device, n_eps=n_eps)

        print("[Exp016 Step 1E] Running Push extrapolation & overshoot 5-way decomposition...", flush=True)
        s1e = run_step1e_push_overshoot_decomp(phase2_root, ledger_path, device, n_eps=n_eps)

    summary = {
        "exp": "Exp016_Step1_Audit",
        "elapsed_s": time.perf_counter() - t0,
        "parallel_substeps": bool(parallel_substeps),
        "step1a_checkpoint_binding": {k: v for k, v in s1a.items() if k != "entries"},
        "step1b_dual_180_audit": s1b,
        "step1c_grasp_hold_taxonomy": s1c,
        "step1d_s8_disentanglement": s1d,
        "step1e_push_overshoot_decomp": s1e,
    }
    out_p = evidence_dir / "summary_exp016_step1.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp016 Step 1] Complete in {summary['elapsed_s']:.1f}s -> {out_p}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["all", "1a", "1b", "1c", "1d", "1e"], default="all")
    parser.add_argument("--phase2-root", required=True)
    parser.add_argument("--phase2-ledger", required=True)
    parser.add_argument("--evidence-dir", required=True)
    parser.add_argument("--n-eps", type=int, default=48)
    args = parser.parse_args(argv)

    p2_root = Path(args.phase2_root)
    p2_ledger = Path(args.phase2_ledger)
    ev_dir = Path(args.evidence_dir)
    ev_dir.mkdir(parents=True, exist_ok=True)
    sub_dir = ev_dir / "_step1_parts"
    sub_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = ev_dir / "trajectories"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if args.part == "all":
        run_all_step1_audits(p2_root, p2_ledger, ev_dir, device, n_eps=args.n_eps, parallel_substeps=True)
    elif args.part == "1a":
        res = run_step1a_checkpoint_audit(p2_root, p2_ledger)
        (ev_dir / "step1a_manifest_entries.json").write_text(json.dumps(res["entries"], indent=2), encoding="utf-8")
        (sub_dir / "step1a.json").write_text(json.dumps({k: v for k, v in res.items() if k != "entries"}, indent=2), encoding="utf-8")
        if not res["all_verified"]:
            raise RuntimeError(f"Step 1A FAILED: {res['n_verified']}/72 verified, {res['n_mismatches']} mismatches")
    elif args.part == "1b":
        res = run_step1b_dual_180_audit(p2_root, p2_ledger, device, traj_dir, n_eps=args.n_eps)
        (sub_dir / "step1b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "1c":
        res = run_step1c_grasp_hold_taxonomy(p2_root, p2_ledger, device, traj_dir, n_eps=args.n_eps)
        (sub_dir / "step1c.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "1d":
        res = run_step1d_s8_disentanglement(p2_root, p2_ledger, device, n_eps=args.n_eps)
        (sub_dir / "step1d.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    elif args.part == "1e":
        res = run_step1e_push_overshoot_decomp(p2_root, p2_ledger, device, n_eps=args.n_eps)
        (sub_dir / "step1e.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
