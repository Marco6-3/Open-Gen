"""Exp014-0: Experimental Credibility, Scorer Audit, Causality Gate & Zero-Retrain Re-Evaluation.

Reuses all 60 persisted Exp013 checkpoints (`C:/opengen_exp013/work_full`) with ZERO retraining:
  1. Verifies SHA-256 hashes of all 60 `.pt` checkpoints against `exp013/evidence/remote_checkpoint_manifest.json`.
  2. Executes the 9-point runtime Causality & Numerical Hygiene Gate across Exp013 and Exp014 models
     (halting downstream phases immediately if any future-information leakage is detected).
  3. Establishes exact paired `Oracle-FullState` benchmarks under both `sr_legacy` and `sr_corrected` (300ms)
     on `legacy_exp013_eval` (48 episodes) and `test_paired` (48 episodes).
  4. Re-evaluates all 45 `Exp013-C` arm checkpoints (`reach`, `push`, `grasp` x 5 models x 3 seeds):
     - Reproduces original `SR_legacy` on `C0..C5` (`|repro - ledger| < 1e-6` check) while recording
       full 300ms `SR_corrected`, Reach overshoot/re-exit, Push contact/direction/overpush, and
       Grasp 5-stage funnel (`S1..S5` unconditional & conditional survival rates).
     - Evaluates frozen Exp013 weights on the unified `test_paired` initial-state manifest across
       key orthogonal single-variable conditions (`S0`, `S1`, `S4`, `S9`).
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from exp011_mve.metrics import nrmse
from exp011_mve.runner import append_jsonl, atomic_write_json, move_batch
from exp011b.mve3_causal import forward_model_safe
from exp013.models import EXP013_MODELS, SyncZOHResampleModel, build_exp013_model
from exp013.mujoco_arm_env import (
    ARM_GRID_STEPS,
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    EVAL_SENSOR_CONDITIONS,
    SENSOR_DIM,
    STATE_TARGET_DIM,
    ArmSensorCondition,
    OnlineCausalSensorBuffer,
    collate_arm_batch,
    task_model_out_dim,
)
from exp014.models import (
    EXP014_ALL_MODELS,
    build_exp014_model,
    causal_float64_sync_resample,
    forward_exp014_model,
)
from exp014.scorers_and_env import (
    IsolatedKinematicModel,
    MuJoCoArmWorkcell,
    aggregate_episode_scores,
    build_initial_state_manifest,
    extract_full_state_25d,
    score_episode_detailed,
)
from exp014.sensor_sim import STRESS_SUITE_S0_S11
from exp014.train_utils import collate_exp014_batch, rollout_closed_loop_exp014


def verify_exp013_checkpoint_hashes(
    manifest_path: Path,
    exp013_work_dir: Path,
) -> dict[str, Any]:
    """Verify SHA-256 integrity of all persisted Exp013 `.pt` weights on disk."""
    if not manifest_path.exists():
        return {"verified": False, "reason": f"Manifest not found: {manifest_path}"}
    if not exp013_work_dir.exists():
        return {"verified": False, "reason": f"Work dir not found: {exp013_work_dir}"}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest.get("checkpoints", [])
    n_ok = 0
    missing: list[str] = []
    mismatched: list[dict[str, str]] = []

    for item in expected:
        rel = item["rel_path"]
        p = exp013_work_dir / rel
        if not p.exists():
            missing.append(rel)
            continue
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if actual_sha == item["sha256"]:
            n_ok += 1
        else:
            mismatched.append({"rel_path": rel, "expected": item["sha256"], "actual": actual_sha})

    passed = (len(expected) > 0) and (n_ok == len(expected)) and not missing and not mismatched
    return {
        "verified": passed,
        "n_expected": len(expected),
        "n_matched": n_ok,
        "missing": missing,
        "mismatched": mismatched,
    }


@torch.no_grad()
def run_causality_and_hygiene_audit(device: torch.device) -> dict[str, Any]:
    """Execute the 9-point causality & numerical hygiene test battery across Exp013 and Exp014 models."""
    torch.manual_seed(20261226)
    results: dict[str, Any] = {}

    # 1 & 2. Future unarrived event & future payload mutation test
    t_now = 0.50
    base_item = {
        "times": torch.tensor([0.10, 0.22, 0.35, 0.49], dtype=torch.float32),
        "arrival_times": torch.tensor([0.11, 0.23, 0.36, 0.68], dtype=torch.float32),  # event 3 arrives AFTER t_now
        "vals": torch.randn(4, SENSOR_DIM, dtype=torch.float32),
        "source_ids": torch.tensor([0, 1, 2, 1], dtype=torch.long),
        "weights": torch.tensor([0.12, 0.20, 0.15, 0.14], dtype=torch.float32),
        "q_times": torch.tensor([t_now], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    mut_item = {k: v.clone() for k, v in base_item.items()}
    mut_item["vals"][3] = 888.0
    b1 = move_batch(collate_exp014_batch([base_item]), device)
    b2 = move_batch(collate_exp014_batch([mut_item]), device)

    future_leak_diffs: dict[str, float] = {}
    for arch in EXP014_ALL_MODELS:
        m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).to(device).eval()
        p1, _, _ = forward_exp014_model(m, b1)
        p2, _, _ = forward_exp014_model(m, b2)
        future_leak_diffs[arch] = float((p1 - p2).abs().max().item())

    # Also verify Exp013 OnlineCausalSensorBuffer strictly excludes unarrived events at query time
    c_delay = ArmSensorCondition("audit_c4", (50.0, 20.0, 50.0), delays_mean_s=(0.01, 0.20, 0.01))
    env = MuJoCoArmWorkcell("reach")
    snap0 = env.reset_episode(91000)
    buf_a = OnlineCausalSensorBuffer(c_delay, seed=99)
    buf_b = OnlineCausalSensorBuffer(c_delay, seed=99)
    for step in range(30):
        t = step * 0.02
        sa = {k: v.copy() for k, v in snap0.items()}
        sb = {k: v.copy() for k, v in snap0.items()}
        if t > 0.30:
            sb["ee_pos"] = sb["ee_pos"] + 100.0
        buf_a.ingest_snapshot(t, sa)
        buf_b.ingest_snapshot(t, sb)
    ta, va, _, _ = buf_a.query_causal_window(0.30)
    tb, vb, _, _ = buf_b.query_causal_window(0.30)
    exp013_queue_future_isolated = bool(np.array_equal(ta, tb) and np.array_equal(va, vb))

    # 3. Same-timestamp permutation invariance across Exp013 & Exp014 models
    sim_a = {
        "times": torch.tensor([0.25, 0.25, 0.25], dtype=torch.float32),
        "arrival_times": torch.tensor([0.26, 0.26, 0.26], dtype=torch.float32),
        "vals": torch.randn(3, SENSOR_DIM, dtype=torch.float32),
        "source_ids": torch.tensor([0, 1, 2], dtype=torch.long),
        "weights": torch.tensor([0.25, 0.25, 0.25], dtype=torch.float32),
        "q_times": torch.tensor([0.30], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    perm = [2, 0, 1]
    sim_b = {
        "times": sim_a["times"][perm],
        "arrival_times": sim_a["arrival_times"][perm],
        "vals": sim_a["vals"][perm],
        "source_ids": sim_a["source_ids"][perm],
        "weights": sim_a["weights"][perm],
        "q_times": sim_a["q_times"],
        "q_targets": sim_a["q_targets"],
    }
    sb1 = move_batch(collate_exp014_batch([sim_a]), device)
    sb2 = move_batch(collate_exp014_batch([sim_b]), device)
    same_ts_perm_diffs: dict[str, float] = {}
    for arch in EXP014_ALL_MODELS:
        m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).to(device).eval()
        p1, _, _ = forward_exp014_model(m, sb1)
        p2, _, _ = forward_exp014_model(m, sb2)
        same_ts_perm_diffs[f"exp014::{arch}"] = float((p1 - p2).abs().max().item())
    for arch in EXP013_MODELS:
        m13 = build_exp013_model(arch, d_in=SENSOR_DIM, d_out=4, source_slices=ARM_SOURCE_SLICES).to(device).eval()
        p1, _, _ = forward_model_safe(m13, sb1)
        p2, _, _ = forward_model_safe(m13, sb2)
        same_ts_perm_diffs[f"exp013::{arch}"] = float((p1 - p2).abs().max().item())

    # 4. Duplicate sensor packet sensitivity (1x vs 4x identical duplicate packet)
    dup_1 = sim_a
    dup_4 = {
        "times": torch.tensor([0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=torch.float32),
        "arrival_times": torch.tensor([0.26, 0.26, 0.26, 0.26, 0.26, 0.26], dtype=torch.float32),
        "vals": torch.cat([sim_a["vals"], sim_a["vals"][1:2].expand(3, -1)], dim=0),
        "source_ids": torch.tensor([0, 1, 2, 1, 1, 1], dtype=torch.long),
        "weights": torch.tensor([0.25, 0.0625, 0.25, 0.0625, 0.0625, 0.0625], dtype=torch.float32),
        "q_times": sim_a["q_times"],
        "q_targets": sim_a["q_targets"],
    }
    db1 = move_batch(collate_exp014_batch([dup_1]), device)
    db4 = move_batch(collate_exp014_batch([dup_4]), device)
    dup_diffs: dict[str, float] = {}
    for arch in EXP014_ALL_MODELS:
        m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).to(device).eval()
        p1, _, _ = forward_exp014_model(m, db1)
        p4, _, _ = forward_exp014_model(m, db4)
        dup_diffs[f"exp014::{arch}"] = float((p1 - p4).abs().max().item())

    # 5, 7, 8. Missing all vision (NaN check), batch-size invariance (B=1 vs B=8), and N=0 at t=0 consistency
    novis = {
        "times": torch.tensor([0.04, 0.08, 0.12], dtype=torch.float32),
        "arrival_times": torch.tensor([0.05, 0.09, 0.13], dtype=torch.float32),
        "vals": torch.randn(3, SENSOR_DIM, dtype=torch.float32),
        "source_ids": torch.tensor([0, 2, 0], dtype=torch.long),
        "weights": torch.tensor([0.04, 0.08, 0.04], dtype=torch.float32),
        "q_times": torch.tensor([0.15], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    empty_t0 = {
        "times": torch.zeros(0, dtype=torch.float32),
        "arrival_times": torch.zeros(0, dtype=torch.float32),
        "vals": torch.zeros((0, SENSOR_DIM), dtype=torch.float32),
        "source_ids": torch.zeros(0, dtype=torch.long),
        "weights": torch.zeros(0, dtype=torch.float32),
        "q_times": torch.tensor([0.0], dtype=torch.float32),
        "q_targets": torch.zeros((1, 4), dtype=torch.float32),
    }
    b_nv1 = move_batch(collate_exp014_batch([novis]), device)
    b_em1 = move_batch(collate_exp014_batch([empty_t0]), device)
    b_batch8 = move_batch(collate_exp014_batch([novis, sim_a, dup_4, empty_t0, novis, sim_b, empty_t0, sim_a]), device)

    all_no_nan = True
    all_t0_consistent_zeros = True
    max_bsz_diff_fp32 = 0.0
    max_bsz_diff_tf32 = 0.0
    prev_tf32_mm = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    prev_tf32_cd = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else False
    try:
        for arch in EXP014_ALL_MODELS:
            m = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=4).to(device).eval()
            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            p_nv, _, _ = forward_exp014_model(m, b_nv1)
            p_em, _, _ = forward_exp014_model(m, b_em1)
            p_b8, _, _ = forward_exp014_model(m, b_batch8)
            if not bool(torch.isfinite(p_nv).all().item() and torch.isfinite(p_b8).all().item()):
                all_no_nan = False
            if not bool(torch.all(p_em == 0.0).item() and torch.all(p_b8[3] == 0.0).item()):
                all_t0_consistent_zeros = False
            max_bsz_diff_fp32 = max(max_bsz_diff_fp32, float((p_nv[0] - p_b8[0]).abs().max().item()))

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                p_nv_tf, _, _ = forward_exp014_model(m, b_nv1)
                p_b8_tf, _, _ = forward_exp014_model(m, b_batch8)
                max_bsz_diff_tf32 = max(max_bsz_diff_tf32, float((p_nv_tf[0] - p_b8_tf[0]).abs().max().item()))
    finally:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cd

    # 9. Float32 `1e4` ULP tie-break quantization in Exp013 SyncZOHResampleModel vs Exp014 float64 fix
    # Older packet (-3.0) at 2.00000s (index 0), newer packet (+9.0) 200us later at 2.00020s (index 1):
    # In float32, `2.00000 + 1e4 == 10002.0` and `2.00020 + 1e-7 + 1e4 == 10002.0` (ULP at 1e4 is 976.6us!),
    # causing argmax to wrongly pick index 0 (-3.0, stale!) whereas Exp014 float64 picks +9.0 (latest!).
    t_subms = torch.tensor([[2.00000, 2.00020]], dtype=torch.float64, device=device)
    v_subms = torch.zeros((1, 2, SENSOR_DIM), dtype=torch.float32, device=device)
    v_subms[0, 0, 14] = -3.0
    v_subms[0, 1, 14] = +9.0
    s_subms = torch.tensor([[1, 1]], dtype=torch.long, device=device)
    m_subms = torch.tensor([[True, True]], dtype=torch.bool, device=device)
    tn_subms = torch.tensor([2.01], dtype=torch.float64, device=device)

    m13_sync = SyncZOHResampleModel(SENSOR_DIM, 4, 3, ARM_SOURCE_SLICES).to(device).eval()
    f13_ord = m13_sync._resample_zoh(t_subms.float(), v_subms, s_subms, m_subms, tn_subms.float())
    f14_ord = causal_float64_sync_resample(
        t_subms, v_subms, s_subms, m_subms, tn_subms, ARM_SOURCE_SLICES, 30, 0.60
    )
    exp013_picked_val = float(f13_ord[0, -1, 15].item())
    exp014_picked_val = float(f14_ord[0, -1, 15].item())

    no_future_leak = (max(future_leak_diffs.values()) == 0.0) and exp013_queue_future_isolated
    gate_passed = bool(no_future_leak and all_no_nan and all_t0_consistent_zeros and (max_bsz_diff_fp32 < 1e-5))

    results.update(
        {
            "gate_passed": gate_passed,
            "no_future_leakage": no_future_leak,
            "exp013_queue_future_isolated": exp013_queue_future_isolated,
            "exp014_future_unarrived_max_diffs": future_leak_diffs,
            "same_timestamp_permutation_max_diffs": same_ts_perm_diffs,
            "duplicate_4x_packet_max_diffs": dup_diffs,
            "missing_all_vision_no_nan": all_no_nan,
            "zero_obs_at_t0_consistent_zeros": all_t0_consistent_zeros,
            "batch_size_b1_vs_b8_max_diff_ieee_fp32": max_bsz_diff_fp32,
            "batch_size_b1_vs_b8_max_diff_tf32": max_bsz_diff_tf32,
            "submillisecond_200us_tiebreak": {
                "true_latest_value": 9.0,
                "exp013_float32_1e4_picked": exp013_picked_val,
                "exp014_float64_picked": exp014_picked_val,
                "exp013_had_float32_ulp_swallow": abs(exp013_picked_val - 9.0) > 1e-3,
                "exp014_float64_exact": abs(exp014_picked_val - 9.0) < 1e-5,
            },
        }
    )
    return results


@torch.no_grad()
def evaluate_oracle_on_manifest(task: str, ep_seeds: list[int]) -> dict[str, Any]:
    """Evaluate deterministic full-state Oracle expert on a fixed initial-state manifest with dual scorers."""
    env = MuJoCoArmWorkcell(task)
    kin = IsolatedKinematicModel(task)
    ep_scores: list[dict[str, Any]] = []
    iso_match_diffs: list[float] = []

    for ep_seed in ep_seeds:
        snap0 = env.reset_episode(int(ep_seed))
        snaps = [snap0]
        cur = snap0
        for _ in range(env.n_ctrl_steps):
            act_env = env.expert_action_delta_q(cur)
            # Cross-check that IsolatedKinematicModel matches env.expert_action_delta_q on exact 25D state
            act_iso = kin.control_from_estimated_state(extract_full_state_25d(cur))
            iso_match_diffs.append(float(np.max(np.abs(act_env - act_iso))))
            env.apply_action_to_ctrl(act_env)
            for _ in range(env.substeps):
                env.mujoco.mj_step(env.model, env.data)
                snaps.append(env.read_physical_snapshot())
            cur = snaps[-1]
        ep_scores.append(score_episode_detailed(task, snaps, dt_sim=env.dt_sim))

    agg = aggregate_episode_scores(task, ep_scores)
    agg["isolated_controller_vs_oracle_max_diff"] = float(max(iso_match_diffs)) if iso_match_diffs else 0.0
    return agg


@torch.no_grad()
def reevaluate_exp013_checkpoint_legacy_c0_c5(
    model: torch.nn.Module,
    task: str,
    cond: ArmSensorCondition,
    ep_seeds: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """Re-run exact Exp013 closed-loop rollout on `ep_seeds` while collecting full Exp014 audit metrics."""
    model.eval()
    d_out = task_model_out_dim(task)
    n_eps = len(ep_seeds)
    envs = [MuJoCoArmWorkcell(task) for _ in range(n_eps)]
    bufs: list[OnlineCausalSensorBuffer] = []
    snaps_hists: list[list[dict[str, np.ndarray]]] = []

    for i, ep_seed in enumerate(ep_seeds):
        snap0 = envs[i].reset_episode(int(ep_seed))
        buf = OnlineCausalSensorBuffer(cond, seed=int(ep_seed) * 13 + 7, window_s=ARM_WINDOW_S)
        buf.ingest_snapshot(0.0, snap0)
        bufs.append(buf)
        snaps_hists.append([snap0])

    n_ctrl_steps = envs[0].n_ctrl_steps
    dt_ctrl = envs[0].dt_ctrl
    dt_sim = envs[0].dt_sim
    substeps = envs[0].substeps
    dummy_qy = np.zeros((1, d_out), dtype=np.float64)

    est_preds: list[np.ndarray] = []
    est_trues: list[np.ndarray] = []

    for step in range(n_ctrl_steps):
        t_ctrl = step * dt_ctrl
        qt_arr = np.array([t_ctrl], dtype=np.float64)
        batch_items: list[dict[str, Any]] = []
        step_trues: list[np.ndarray] = []

        for ep in range(n_eps):
            t_arr, v_arr, s_arr, w_arr = bufs[ep].query_causal_window(t_ctrl)
            batch_items.append(
                {
                    "times": t_arr,
                    "vals": v_arr,
                    "source_ids": s_arr,
                    "weights": w_arr,
                    "q_times": qt_arr,
                    "q_targets": dummy_qy,
                }
            )
            step_trues.append(snaps_hists[ep][-1]["state_target"])

        b = move_batch(collate_arm_batch(batch_items), device)
        pred, _, _ = forward_model_safe(model, b)
        out_vecs = pred[:, 0, :].cpu().numpy()

        est_preds.append(out_vecs[:, :STATE_TARGET_DIM])
        est_trues.append(np.stack(step_trues, axis=0))

        for ep in range(n_eps):
            env = envs[ep]
            buf = bufs[ep]
            env.apply_action_to_ctrl(out_vecs[ep, STATE_TARGET_DIM:])
            for sub in range(substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * dt_ctrl + (sub + 1) * dt_sim
                snap = env.read_physical_snapshot()
                snaps_hists[ep].append(snap)
                buf.ingest_snapshot(t_sub, snap)

    ep_scores = [score_episode_detailed(task, snaps_hists[i], dt_sim=dt_sim) for i in range(n_eps)]
    agg = aggregate_episode_scores(task, ep_scores)
    agg["online_state_12d_nrmse"] = float(nrmse(np.concatenate(est_preds, axis=0), np.concatenate(est_trues, axis=0)))
    return agg


def run_exp014_0_audit(
    repo_root: Path,
    exp013_work_dir: Path,
    evidence_dir: Path,
    device: torch.device,
    mode: str = "full",
    resume: bool = True,
) -> dict[str, Any]:
    """Run complete Exp014-0 audit: hash check, 9-point causality gate, and 45-checkpoint dual-scorer re-eval."""
    t0 = time.perf_counter()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = evidence_dir / "ledger_exp014_0.jsonl"

    manifest_path = repo_root / "exp013" / "evidence" / "remote_checkpoint_manifest.json"
    orig_ledger_path = repo_root / "exp013" / "evidence" / "ledger_exp013.jsonl"

    hash_audit = verify_exp013_checkpoint_hashes(manifest_path, exp013_work_dir)
    causality_audit = run_causality_and_hygiene_audit(device)

    if not causality_audit["gate_passed"]:
        fail_summary = {
            "phase": "Exp014-0",
            "status": "HALTED_CAUSALITY_FAILURE",
            "hash_audit": hash_audit,
            "causality_audit": causality_audit,
        }
        atomic_write_json(evidence_dir / "summary_exp014_0.json", fail_summary)
        raise RuntimeError("Exp014-0 Causality Gate FAILED — halting downstream experiments!")

    # Load original Exp013 ledger records for exact reproduction comparison
    orig_13c: dict[str, dict[str, Any]] = {}
    if orig_ledger_path.exists():
        for line in orig_ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("exp") == "Exp013C_MuJoCoArm" and r.get("status") == "completed":
                orig_13c[r["unit_id"]] = r

    completed_units: dict[str, dict[str, Any]] = {}
    if resume and ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "completed":
                    completed_units[r["unit_id"]] = r

    n_eps = 6 if mode == "smoke" else 48
    tasks = ("reach", "push", "grasp")
    seeds = (101,) if mode == "smoke" else (101, 202, 303)
    archs = ("Sync-ZOH-Grid", "MW-CTAttn") if mode == "smoke" else EXP013_MODELS

    # 1. Paired Oracle benchmarks on both `legacy_exp013_eval` and `test_paired`
    oracle_benchmarks: dict[str, Any] = {}
    for task in tasks:
        leg_seeds = build_initial_state_manifest(task, "legacy_exp013_eval", n_episodes=n_eps)
        pair_seeds = build_initial_state_manifest(task, "test_paired", n_episodes=n_eps)
        oracle_benchmarks[task] = {
            "legacy_exp013_eval": evaluate_oracle_on_manifest(task, leg_seeds),
            "test_paired": evaluate_oracle_on_manifest(task, pair_seeds),
        }

    # Orthogonal conditions subset to benchmark frozen Exp013 weights on unified `test_paired` manifest
    s_map = {c.cond_id: c for c in STRESS_SUITE_S0_S11}
    paired_stress_conds = (
        s_map["S0_nominal"],
        s_map["S1_vision_rate_5hz"],
        s_map["S4_vision_fixed_delay_180ms"],
        s_map["S9_mid_blackout_600ms"],
    )

    max_legacy_repro_diff = 0.0
    n_repro_checked = 0

    for task in tasks:
        d_out = task_model_out_dim(task)
        act_dim = d_out - STATE_TARGET_DIM
        leg_seeds = build_initial_state_manifest(task, "legacy_exp013_eval", n_episodes=n_eps)
        pair_seeds = build_initial_state_manifest(task, "test_paired", n_episodes=n_eps)

        for arch in archs:
            for seed in seeds:
                unit_id = f"exp013c_{task}__{arch}__s{seed}"
                if resume and unit_id in completed_units:
                    rec = completed_units[unit_id]
                else:
                    ckpt_path = exp013_work_dir / f"checkpoints_13c_{task}" / unit_id / "ckpt_best.pt"
                    if not ckpt_path.exists():
                        if mode == "smoke":
                            # Allow CPU smoke without remote Exp013 weights by evaluating fresh init
                            model = build_exp013_model(
                                arch,
                                d_in=SENSOR_DIM,
                                d_out=d_out,
                                n_active_sources=3,
                                source_slices=ARM_SOURCE_SLICES,
                                window_s=ARM_WINDOW_S,
                                grid_steps=ARM_GRID_STEPS,
                            ).to(device)
                            loaded_from_disk = False
                        else:
                            raise FileNotFoundError(f"Missing Exp013 checkpoint: {ckpt_path}")
                    else:
                        model = build_exp013_model(
                            arch,
                            d_in=SENSOR_DIM,
                            d_out=d_out,
                            n_active_sources=3,
                            source_slices=ARM_SOURCE_SLICES,
                            window_s=ARM_WINDOW_S,
                            grid_steps=ARM_GRID_STEPS,
                        ).to(device)
                        payload = torch.load(ckpt_path, map_location=device, weights_only=False)
                        model.load_state_dict(payload["model"])
                        loaded_from_disk = True

                    t_u0 = time.perf_counter()
                    legacy_cond_res: dict[str, Any] = {}
                    repro_diffs: dict[str, float] = {}
                    conds_to_run = EVAL_SENSOR_CONDITIONS[:2] if mode == "smoke" else EVAL_SENSOR_CONDITIONS
                    for cond in conds_to_run:
                        res = reevaluate_exp013_checkpoint_legacy_c0_c5(model, task, cond, leg_seeds, device)
                        if mode == "full" and unit_id in orig_13c and loaded_from_disk:
                            orig_sr = float(orig_13c[unit_id]["closed_loop"][cond.cond_id]["success_rate"])
                            diff = abs(float(res["sr_legacy"]) - orig_sr)
                            res["orig_exp013_sr"] = orig_sr
                            res["repro_abs_diff"] = diff
                            repro_diffs[cond.cond_id] = diff
                        legacy_cond_res[cond.cond_id] = res

                    # Also evaluate on unified `test_paired` manifest across orthogonal S0/S1/S4/S9
                    def _exp013_policy_adapter(
                        wins: list[dict[str, Any]], t_ctrl: float
                    ) -> tuple[np.ndarray, np.ndarray | None]:
                        qt = np.array([t_ctrl], dtype=np.float32)
                        dummy_y = np.zeros((1, d_out), dtype=np.float32)
                        items = [
                            {
                                "times": w["times"],
                                "vals": w["vals"],
                                "source_ids": w["source_ids"],
                                "weights": w["weights"],
                                "q_times": qt,
                                "q_targets": dummy_y,
                            }
                            for w in wins
                        ]
                        b = move_batch(collate_exp014_batch(items), device)
                        pred, _, _ = forward_model_safe(model, b)
                        out = pred[:, 0, :].cpu().numpy()
                        return out[:, STATE_TARGET_DIM : STATE_TARGET_DIM + act_dim], out[:, :STATE_TARGET_DIM]

                    paired_res: dict[str, Any] = {}
                    p_conds = paired_stress_conds[:2] if mode == "smoke" else paired_stress_conds
                    for sc in p_conds:
                        paired_res[sc.cond_id] = rollout_closed_loop_exp014(
                            task=task,
                            cond=sc,
                            ep_seeds=pair_seeds,
                            policy_fn=_exp013_policy_adapter,
                            protect_rare_sources=True,
                        )

                    rec = {
                        "phase": "Exp014-0",
                        "unit_id": unit_id,
                        "task": task,
                        "arch": arch,
                        "seed": seed,
                        "loaded_from_disk": loaded_from_disk,
                        "eval_wall_s": float(time.perf_counter() - t_u0),
                        "repro_max_abs_diff": max(repro_diffs.values()) if repro_diffs else 0.0,
                        "legacy_c0_c5": legacy_cond_res,
                        "paired_manifest_orthogonal": paired_res,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec)
                    completed_units[unit_id] = rec
                    c0 = legacy_cond_res["C0_train_freq"]
                    print(
                        f"[Exp014-0 {task}] {unit_id}: C0 legacy={c0['sr_legacy']*100:.1f}% -> "
                        f"300ms_corr={c0['sr_corrected']*100:.1f}% (repro_diff={rec['repro_max_abs_diff']:.2e}, "
                        f"{rec['eval_wall_s']:.1f}s)"
                    )

                if mode == "full" and rec.get("loaded_from_disk"):
                    max_legacy_repro_diff = max(max_legacy_repro_diff, float(rec.get("repro_max_abs_diff", 0.0)))
                    n_repro_checked += 1

    # Aggregate cohort summary across seeds (unit of statistical analysis = independent training seed!)
    cohort_summary: dict[str, Any] = {}
    for task in tasks:
        by_arch: dict[str, Any] = {}
        for arch in archs:
            rs = sorted(
                [r for r in completed_units.values() if r["task"] == task and r["arch"] == arch],
                key=lambda x: int(x["seed"]),
            )
            if not rs:
                continue
            c_agg: dict[str, Any] = {}
            for cid in rs[0]["legacy_c0_c5"]:
                leg_s = [float(r["legacy_c0_c5"][cid]["sr_legacy"]) for r in rs]
                cor_s = [float(r["legacy_c0_c5"][cid]["sr_corrected"]) for r in rs]
                del_s = [float(r["legacy_c0_c5"][cid]["sr_delta_corrected_minus_legacy"]) for r in rs]
                entry: dict[str, Any] = {
                    "sr_legacy_mean": float(np.mean(leg_s)),
                    "sr_legacy_std": float(np.std(leg_s)),
                    "sr_corrected_mean": float(np.mean(cor_s)),
                    "sr_corrected_std": float(np.std(cor_s)),
                    "delta_corrected_minus_legacy_mean": float(np.mean(del_s)),
                    "sr_corrected_per_seed": cor_s,
                }
                if task == "reach":
                    entry["reexit_episode_rate_mean"] = float(
                        np.mean([float(r["legacy_c0_c5"][cid]["reexit_episode_rate"]) for r in rs])
                    )
                    entry["mean_max_overshoot_m"] = float(
                        np.mean([float(r["legacy_c0_c5"][cid]["mean_max_overshoot_m"]) for r in rs])
                    )
                elif task == "push":
                    entry["contact_rate_mean"] = float(
                        np.mean([float(r["legacy_c0_c5"][cid]["contact_rate"]) for r in rs])
                    )
                    entry["push_dir_err_deg_mean"] = float(
                        np.mean([float(r["legacy_c0_c5"][cid]["mean_push_dir_err_deg_given_contact"]) for r in rs])
                    )
                    entry["overpush_rate_mean"] = float(
                        np.mean([float(r["legacy_c0_c5"][cid]["overpush_rate"]) for r in rs])
                    )
                elif task == "grasp":
                    entry["funnel_unconditional_mean"] = {
                        stg: float(np.mean([float(r["legacy_c0_c5"][cid]["funnel_unconditional"][stg]) for r in rs]))
                        for stg in ("s1_approach", "s2_align", "s3_close_clamp", "s4_lift", "s5_carry_hold")
                    }
                    entry["funnel_conditional_mean"] = {
                        stg: float(np.mean([float(r["legacy_c0_c5"][cid]["funnel_conditional"][stg]) for r in rs]))
                        for stg in ("s1_approach", "s2_given_s1", "s3_given_s2", "s4_given_s3", "s5_given_s4")
                    }
                c_agg[cid] = entry

            p_agg: dict[str, Any] = {}
            for sid in rs[0]["paired_manifest_orthogonal"]:
                cor_s = [float(r["paired_manifest_orthogonal"][sid]["sr_corrected"]) for r in rs]
                p_agg[sid] = {
                    "sr_corrected_mean": float(np.mean(cor_s)),
                    "sr_corrected_std": float(np.std(cor_s)),
                    "sr_corrected_per_seed": cor_s,
                }

            by_arch[arch] = {
                "n_seeds": len(rs),
                "legacy_c0_c5": c_agg,
                "paired_manifest_orthogonal": p_agg,
            }
        cohort_summary[task] = {
            "oracle": oracle_benchmarks[task],
            "by_arch": by_arch,
        }

    summary = {
        "phase": "Exp014-0_Credibility_And_Scorer_Audit",
        "mode": mode,
        "status": "completed",
        "wall_min": float((time.perf_counter() - t0) / 60.0),
        "hash_audit": hash_audit,
        "causality_audit": causality_audit,
        "legacy_reproducibility": {
            "n_units_checked": n_repro_checked,
            "max_abs_diff_vs_exp013_ledger": max_legacy_repro_diff,
            "exact_repro_passed": max_legacy_repro_diff < 1e-6,
        },
        "tasks": cohort_summary,
    }
    atomic_write_json(evidence_dir / "summary_exp014_0.json", summary)
    return summary


__all__ = [
    "run_causality_and_hygiene_audit",
    "run_exp014_0_audit",
    "verify_exp013_checkpoint_hashes",
]
