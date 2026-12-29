"""Exp014-C (Round 1 Screening): Strong Time-Aware Synchronous Baselines vs Native Async Models.

Challenges native asynchronous architectures (`MW-CTAttn`, `LMW-Mamba`) against four strong causal
synchronous baselines (`Sync-ZOH`, `Sync-ZOH-Age`, `Sync-ZOH-Age-Delta`, `Sync-Extrapolation`, all
~2.00M +/- 5% params) on `Reach` and `Push` across:
  1. Complete 12-condition single-variable perturbation battery `S0..S11` (including `S5` vs `S7`
     controlled pure arrival-order OOO test on identical arrived event sets!).
  2. Pure Vision Fixed-Delay Sweep: `10, 20, 40, 80, 120, 180, 250, 400 ms` (with all other rates
     and clocks held strictly identical to `S0_nominal`).
  3. Evaluates BOTH end-to-end joint policies (`B3_joint_25d`) AND decoupled 25D state estimator +
     deterministic kinematic controller (`B2_est25d_det_ctrl`), reusing already-trained `Exp014-B`
     checkpoints for the 4 shared models so zero GPU compute is wasted on duplicate training!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from exp011_mve.runner import append_jsonl, atomic_write_json, set_seed
from exp013.mujoco_arm_env import task_action_dim
from exp014 import DEFAULT_SEEDS, FULL_STATE_DIM
from exp014.models import build_exp014_model, count_parameters
from exp014.scorers_and_env import IsolatedKinematicModel, build_initial_state_manifest
from exp014.sensor_sim import (
    ARM_SOURCE_SLICES,
    EXP014_TRAIN_CONDITIONS,
    SENSOR_DIM,
    STRESS_SUITE_S0_S11,
    build_vision_fixed_delay_conditions,
)
from exp014.train_utils import (
    Exp014AsyncControlDataset,
    collect_manifest_expert_episodes,
    make_decoupled_estimator_policy,
    make_neural_e2e_policy,
    rollout_closed_loop_exp014,
    train_resumable_unit,
)

EXP014_C_MODELS: tuple[str, ...] = (
    "Sync-ZOH",
    "Sync-ZOH-Age",
    "Sync-ZOH-Age-Delta",
    "Sync-Extrapolation",
    "MW-CTAttn",
    "LMW-Mamba",
)


def run_exp014_c_sync_challenge(
    work_dir: Path,
    evidence_dir: Path,
    device: torch.device,
    git_commit: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    tasks: tuple[str, ...] = ("reach", "push"),
    mode: str = "full",
    resume: bool = True,
    heartbeat_cb: Any = None,
) -> dict[str, Any]:
    """Run Exp014-C Round 1 (`Reach` & `Push` across `S0..S11` and `10..400ms` pure delay sweep)."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = evidence_dir / "ledger_exp014_c.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if resume and ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "completed":
                    completed[r["unit_id"]] = r

    if mode == "smoke":
        seeds = (101,)
        tasks = ("reach",)
        archs = ("Sync-ZOH", "Sync-ZOH-Age", "Sync-Extrapolation", "MW-CTAttn")
        n_tr, n_va, n_te, win_ep, epochs, bsz = 10, 4, 6, 6, 2, 32
        stress_conds = (STRESS_SUITE_S0_S11[0], STRESS_SUITE_S0_S11[4], STRESS_SUITE_S0_S11[5], STRESS_SUITE_S0_S11[7])
        delay_conds = build_vision_fixed_delay_conditions()[::3]
    else:
        archs = EXP014_C_MODELS
        n_tr, n_va, n_te, win_ep, epochs, bsz = 220, 32, 48, 20, 60, 64
        stress_conds = STRESS_SUITE_S0_S11
        delay_conds = build_vision_fixed_delay_conditions()

    for task in tasks:
        act_dim = task_action_dim(task)
        kin = IsolatedKinematicModel(task)
        tr_seeds = build_initial_state_manifest(task, "train", n_episodes=n_tr)
        va_seeds = build_initial_state_manifest(task, "val", n_episodes=n_va)
        te_seeds = build_initial_state_manifest(task, "test_paired", n_episodes=n_te)

        tr_eps = collect_manifest_expert_episodes(task, tr_seeds, dart_noise_std=0.14)
        va_eps = collect_manifest_expert_episodes(task, va_seeds, dart_noise_std=0.0)

        va_ds_25_act = Exp014AsyncControlDataset(va_eps, seed=92011, windows_per_ep=win_ep, paired_view=False)
        va_ds_25_only = Exp014AsyncControlDataset(
            va_eps,
            seed=92011,
            windows_per_ep=win_ep,
            paired_view=False,
            target_builder=lambda s25, _a: s25,
        )

        for seed in seeds:
            tr_ds_25_act = Exp014AsyncControlDataset(
                tr_eps, seed=92100 + seed, windows_per_ep=win_ep, paired_view=True, conditions=EXP014_TRAIN_CONDITIONS
            )
            tr_ds_25_only = Exp014AsyncControlDataset(
                tr_eps,
                seed=92100 + seed,
                windows_per_ep=win_ep,
                paired_view=True,
                conditions=EXP014_TRAIN_CONDITIONS,
                target_builder=lambda s25, _a: s25,
            )

            for arch in archs:
                # 1. End-to-End 25D+Action (`E2E_25d`) — reuse Exp014-B checkpoint directory when available!
                uid_e2e = f"exp014c_{task}__E2E_25d__{arch}__s{seed}"
                if not (resume and uid_e2e in completed):
                    shared_b3j_uid = f"exp014b_{task}__B3_joint_25d__{arch}__s{seed}"
                    shared_b3j_dir = work_dir / "exp014_b" / shared_b3j_uid
                    ckpt_dir_e2e = (
                        shared_b3j_dir
                        if (shared_b3j_dir / "train_complete.json").exists()
                        else (work_dir / "exp014_c" / uid_e2e)
                    )
                    cfg_uid = shared_b3j_uid if ckpt_dir_e2e == shared_b3j_dir else uid_e2e

                    set_seed(seed)
                    m_e2e = build_exp014_model(
                        arch, d_in=SENSOR_DIM, d_out=FULL_STATE_DIM + act_dim, source_slices=ARM_SOURCE_SLICES
                    ).to(device)

                    def _loss_25_act(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        return F.mse_loss(p[:, :, :FULL_STATE_DIM], y[:, :, :FULL_STATE_DIM]) + 4.0 * F.mse_loss(
                            p[:, :, FULL_STATE_DIM:], y[:, :, FULL_STATE_DIM:]
                        )

                    tr_e2e = train_resumable_unit(
                        model=m_e2e,
                        train_ds=tr_ds_25_act,
                        val_ds=va_ds_25_act,
                        ckpt_dir=ckpt_dir_e2e,
                        device=device,
                        seed=seed,
                        epochs=epochs,
                        batch_size=bsz,
                        lr=1e-3,
                        weight_decay=1e-4,
                        loss_fn=_loss_25_act,
                        config_meta={"uid": cfg_uid, "epochs": epochs, "bsz": bsz, "mode": mode},
                        git_commit=git_commit,
                        resume=resume,
                        heartbeat_cb=heartbeat_cb,
                    )
                    pol_e2e = make_neural_e2e_policy(m_e2e, state_dim=FULL_STATE_DIM, act_dim=act_dim, device=device)
                    s_res = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_e2e) for c in stress_conds}
                    d_res = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_e2e) for c in delay_conds}

                    rec_e2e = {
                        "phase": "Exp014-C",
                        "task": task,
                        "control_mode": "E2E_25d",
                        "arch": arch,
                        "seed": seed,
                        "unit_id": uid_e2e,
                        "n_params": count_parameters(m_e2e),
                        "train": tr_e2e,
                        "stress_S0_S11": s_res,
                        "vision_delay_sweep": d_res,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec_e2e)
                    completed[uid_e2e] = rec_e2e
                    print(
                        f"[Exp014-C {task} E2E] {uid_e2e}: S0={s_res['S0_nominal']['sr_corrected']*100:.1f}%, "
                        f"S4_180ms={s_res['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
                    )

                # 2. Decoupled 25D State Estimator + Isolated Deterministic Controller (`Decoupled_B2`)
                uid_dec = f"exp014c_{task}__Decoupled_B2__{arch}__s{seed}"
                if not (resume and uid_dec in completed):
                    shared_b2_uid = f"exp014b_{task}__B2_est25d_det__{arch}__s{seed}"
                    shared_b2_dir = work_dir / "exp014_b" / shared_b2_uid
                    ckpt_dir_dec = (
                        shared_b2_dir
                        if (shared_b2_dir / "train_complete.json").exists()
                        else (work_dir / "exp014_c" / uid_dec)
                    )
                    cfg_uid_dec = shared_b2_uid if ckpt_dir_dec == shared_b2_dir else uid_dec

                    set_seed(seed)
                    m_dec = build_exp014_model(
                        arch, d_in=SENSOR_DIM, d_out=FULL_STATE_DIM, source_slices=ARM_SOURCE_SLICES
                    ).to(device)
                    tr_dec = train_resumable_unit(
                        model=m_dec,
                        train_ds=tr_ds_25_only,
                        val_ds=va_ds_25_only,
                        ckpt_dir=ckpt_dir_dec,
                        device=device,
                        seed=seed,
                        epochs=epochs,
                        batch_size=bsz,
                        lr=1e-3,
                        weight_decay=1e-4,
                        loss_fn=F.mse_loss,
                        config_meta={"uid": cfg_uid_dec, "epochs": epochs, "bsz": bsz, "mode": mode},
                        git_commit=git_commit,
                        resume=resume,
                        heartbeat_cb=heartbeat_cb,
                    )
                    pol_dec = make_decoupled_estimator_policy(m_dec, kin, device)
                    s_res_d = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_dec) for c in stress_conds}
                    d_res_d = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_dec) for c in delay_conds}

                    rec_dec = {
                        "phase": "Exp014-C",
                        "task": task,
                        "control_mode": "Decoupled_B2",
                        "arch": arch,
                        "seed": seed,
                        "unit_id": uid_dec,
                        "n_params": count_parameters(m_dec),
                        "train": tr_dec,
                        "stress_S0_S11": s_res_d,
                        "vision_delay_sweep": d_res_d,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec_dec)
                    completed[uid_dec] = rec_dec
                    print(
                        f"[Exp014-C {task} Decoupled] {uid_dec}: S0={s_res_d['S0_nominal']['sr_corrected']*100:.1f}%, "
                        f"S4_180ms={s_res_d['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
                    )

    summary = summarize_exp014_c(completed, mode=mode, wall_min=(time.perf_counter() - t0) / 60.0)
    atomic_write_json(evidence_dir / "summary_exp014_c.json", summary)
    return summary


def summarize_exp014_c(completed: dict[str, dict[str, Any]], mode: str, wall_min: float) -> dict[str, Any]:
    tasks_out: dict[str, Any] = {}
    for task in ("reach", "push", "grasp"):
        t_recs = [r for r in completed.values() if r.get("task") == task]
        if not t_recs:
            continue
        by_mode_arch: dict[str, Any] = {}
        keys = sorted({(r["control_mode"], r["arch"]) for r in t_recs})
        for cmode, arch in keys:
            rs = sorted(
                [r for r in t_recs if r["control_mode"] == cmode and r["arch"] == arch],
                key=lambda x: int(x["seed"]),
            )
            stress_agg: dict[str, Any] = {}
            for cid in rs[0]["stress_S0_S11"]:
                srs = [float(r["stress_S0_S11"][cid]["sr_corrected"]) for r in rs]
                ests = [
                    float(r["stress_S0_S11"][cid]["online_state_25d_nrmse"])
                    for r in rs
                    if "online_state_25d_nrmse" in r["stress_S0_S11"][cid]
                ]
                stress_agg[cid] = {
                    "sr_corrected_mean": float(np.mean(srs)),
                    "sr_corrected_std": float(np.std(srs)),
                    "sr_corrected_per_seed": srs,
                    "state_25d_nrmse_mean": float(np.mean(ests)) if ests else -1.0,
                }

            delay_agg: dict[str, Any] = {}
            for did in rs[0]["vision_delay_sweep"]:
                srs = [float(r["vision_delay_sweep"][did]["sr_corrected"]) for r in rs]
                delay_agg[did] = {
                    "sr_corrected_mean": float(np.mean(srs)),
                    "sr_corrected_std": float(np.std(srs)),
                    "sr_corrected_per_seed": srs,
                }

            # Pure OOO effect: S7 (arrival order) minus S5 (capture sorted on identical visible arrived events!)
            ooo_deltas = []
            if "S5_vision_delay_jitter_only" in rs[0]["stress_S0_S11"] and "S7_pure_ooo_arrival_order" in rs[0]["stress_S0_S11"]:
                ooo_deltas = [
                    float(
                        r["stress_S0_S11"]["S7_pure_ooo_arrival_order"]["sr_corrected"]
                        - r["stress_S0_S11"]["S5_vision_delay_jitter_only"]["sr_corrected"]
                    )
                    for r in rs
                ]

            delay_curve_vals = [v["sr_corrected_mean"] for v in delay_agg.values()]
            unseen_s = [k for k in stress_agg if k != "S0_nominal"]
            unseen_per_seed = [
                float(np.mean([float(r["stress_S0_S11"][k]["sr_corrected"]) for k in unseen_s])) for r in rs
            ] if unseen_s else [0.0]

            by_mode_arch[f"{cmode}::{arch}"] = {
                "control_mode": cmode,
                "arch": arch,
                "n_seeds": len(rs),
                "unseen_S1_S11_sr_mean": float(np.mean(unseen_per_seed)),
                "unseen_S1_S11_sr_std": float(np.std(unseen_per_seed)),
                "unseen_S1_S11_sr_per_seed": unseen_per_seed,
                "delay_sweep_mean_sr": float(np.mean(delay_curve_vals)) if delay_curve_vals else 0.0,
                "pure_ooo_S7_minus_S5_sr_per_seed": ooo_deltas,
                "pure_ooo_S7_minus_S5_sr_mean": float(np.mean(ooo_deltas)) if ooo_deltas else 0.0,
                "stress_S0_S11": stress_agg,
                "vision_delay_sweep": delay_agg,
            }
        tasks_out[task] = by_mode_arch

    return {
        "phase": "Exp014-C_Round1_Strong_Sync_Challenge",
        "mode": mode,
        "status": "completed",
        "wall_min": float(wall_min),
        "tasks": tasks_out,
    }


__all__ = ["EXP014_C_MODELS", "run_exp014_c_sync_challenge", "summarize_exp014_c"]
