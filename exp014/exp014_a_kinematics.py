"""Exp014-A: Kinematics Learning Bottleneck Diagnosis (`A1 -> A5` on `ArmReach3D`).

Decomposes `ArmReach3D` into five progressively coupled mathematical & control stages across
four ~2.0M parameter-matched architectures (`Concat-MLP`, `Sync-ZOH`, `MW-CTAttn`, `LMW-Mamba`):
  - `A1_fk`: Joint angles `q(t)` (PROPRIO only) -> forward kinematics `p_ee = f(q)`.
  - `A2_spatial_delta`: Vision `p_ee(t), p_goal(t)` (VISION only) -> spatial vector `Delta_p = p_goal - p_ee`.
  - `A3_cross_modal_ik`: Synchronous 50Hz `PROPRIO` `q(t)` + `VISION` `(p_ee, p_goal)` at `0ms` lag
    delivered as separate modality tokens -> expert DLS-IK joint action `Delta_q`.
  - `A4_time_skew`: Pure Proprio-to-Vision time difference sweep `T0..T7` (`0, 5, 10, 20, 40, 80, 160, 320 ms`)
    holding trajectory distribution and all other sensor settings strictly constant.
  - `A5_loop_ladder`: Five-rung open-to-closed-loop ladder on `ArmReach3D` (`S0_nominal`):
      1. Offline single-step action prediction (NRMSE & cosine similarity);
      2. Continuous action prediction along complete held-out expert trajectories;
      3. Short-horizon (`0.60s` / 30-step) closed-loop rollout from mid-trajectory expert states;
      4. Full-episode (`3.00s` / 150-step) closed-loop rollout (`sr_corrected`, `sr_legacy`);
      5. Impulse-perturbed closed-loop recovery (`+0.18 rad` joint disturbance at `t=1.20s`),
     plus a `3x` training budget probe (`180` epochs) on `MW-CTAttn` to distinguish optimization
     under-convergence from architectural cross-token representation bottlenecks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from exp011_mve.metrics import nrmse
from exp011_mve.runner import append_jsonl, atomic_write_json, move_batch, set_seed
from exp011b.mve3_causal import compute_local_measure_dt_safe
from exp014 import DEFAULT_SEEDS, FULL_STATE_DIM
from exp014.models import build_exp014_model, count_parameters, forward_exp014_model
from exp014.scorers_and_env import (
    MuJoCoArmWorkcell,
    aggregate_episode_scores,
    build_initial_state_manifest,
    score_episode_detailed,
)
from exp014.sensor_sim import (
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    EXP014_TRAIN_CONDITIONS,
    SENSOR_DIM,
    STRESS_SUITE_S0_S11,
    CausalAsyncSensorQueue,
    Exp014SensorCondition,
)
from exp014.train_utils import (
    Exp014AsyncControlDataset,
    collate_exp014_batch,
    collect_manifest_expert_episodes,
    make_neural_e2e_policy,
    rollout_closed_loop_exp014,
    train_resumable_unit,
)

EXP014_A_MODELS: tuple[str, ...] = ("Concat-MLP", "Sync-ZOH", "MW-CTAttn", "LMW-Mamba")
A4_SKEW_MS: tuple[int, ...] = (0, 5, 10, 20, 40, 80, 160, 320)


class SubtaskTokenDataset(Dataset):
    """Controlled token-stream dataset for `A1_fk`, `A2_spatial_delta`, and `A3_cross_modal_ik` (0ms skew)."""

    def __init__(
        self,
        episodes: list[dict[str, Any]],
        subtask: str,
        seed: int,
        windows_per_ep: int = 20,
    ) -> None:
        super().__init__()
        assert subtask in ("A1_fk", "A2_spatial_delta", "A3_cross_modal_ik")
        rng = np.random.default_rng(seed)
        self.samples: list[dict[str, Any]] = []

        # Exact 50Hz noise-free synchronous capture across the 0.60s window so A1/A2/A3 isolate
        # pure single-modality vs cross-token nonlinear mapping with ZERO timing noise!
        cond_sync50 = Exp014SensorCondition(
            "a123_sync50_0ms",
            rates_hz=(50.0, 50.0, 50.0),
            sampling_mode="periodic_exact",
            delays_mean_s=(0.0, 0.0, 0.0),
            noise_scale=0.0,
        )

        for ep_idx, ep in enumerate(episodes):
            n_ctrl = len(ep["ctrl_times"])
            chosen = set(
                int(x) for x in rng.choice(np.arange(0, n_ctrl), size=min(windows_per_ep, n_ctrl), replace=False)
            )
            q = CausalAsyncSensorQueue(cond_sync50, seed=seed * 100 + ep_idx, protect_rare_sources=True)
            sub_ptr = 0
            sub_times = ep["sub_times"]
            sub_snaps = ep["sub_snaps"]

            for c_step in range(n_ctrl):
                t_ctrl = ep["ctrl_times"][c_step]
                while sub_ptr < len(sub_times) and sub_times[sub_ptr] <= t_ctrl + 1e-12:
                    q.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
                    sub_ptr += 1

                if c_step not in chosen:
                    continue

                w = q.query_window(t_ctrl)
                srcs = w["source_ids"]
                if subtask == "A1_fk":
                    keep = srcs == 0
                    # Zero out ctrl_arm/grip slots so A1 purely tests q -> ee_pos forward kinematics
                    vals = w["vals"][keep].copy()
                    vals[:, 4:] = 0.0
                    s25 = ep["ctrl_state_25d"][c_step]
                    tgt = s25[8:11]  # ee_pos (3D)
                elif subtask == "A2_spatial_delta":
                    keep = srcs == 1
                    vals = w["vals"][keep].copy()
                    vals[:, 17:20] = 0.0  # mask obj_pos so only ee_pos and goal_pos are present
                    s25 = ep["ctrl_state_25d"][c_step]
                    tgt = s25[20:23] - s25[8:11]  # goal_pos - ee_pos (3D)
                else:
                    keep = (srcs == 0) | (srcs == 1)
                    vals = w["vals"][keep].copy()
                    tgt = ep["ctrl_actions"][c_step]  # expert 4D DLS-IK delta_q action

                t_cap = w["times"][keep]
                t_arr = w["arrival_times"][keep]
                s_keep = srcs[keep]
                t_min = max(0.0, t_ctrl - ARM_WINDOW_S)
                wts = compute_local_measure_dt_safe(t_cap - t_min, s_keep, max(t_ctrl - t_min, 0.02))

                self.samples.append(
                    {
                        "times": torch.from_numpy(t_cap.astype(np.float32)),
                        "arrival_times": torch.from_numpy(t_arr.astype(np.float32)),
                        "vals": torch.from_numpy(vals.astype(np.float32)),
                        "source_ids": torch.from_numpy(s_keep.astype(np.int64)),
                        "weights": torch.from_numpy(wts.astype(np.float32)),
                        "q_times": torch.tensor([t_ctrl], dtype=torch.float32),
                        "q_targets": torch.from_numpy(tgt[None, :].astype(np.float32)),
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


@torch.no_grad()
def _eval_offline_dataset(model: nn.Module, ds: Dataset, device: torch.device, is_pos_m: bool = False) -> dict[str, float]:
    model.eval()
    ldr = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_exp014_batch)
    preds: list[np.ndarray] = []
    trues: list[np.ndarray] = []
    for batch in ldr:
        b = move_batch(batch, device)
        p, _, _ = forward_exp014_model(model, b)
        preds.append(p[:, 0, :].cpu().numpy())
        trues.append(b["q_targets"][:, 0, :].cpu().numpy())
    yp = np.concatenate(preds, axis=0)
    yt = np.concatenate(trues, axis=0)

    # Action/vector direction cosine similarity on non-trivial target norms
    norms_p = np.linalg.norm(yp, axis=-1)
    norms_t = np.linalg.norm(yt, axis=-1)
    active = norms_t > 0.02
    if np.any(active):
        cos_sim = float(
            np.mean(
                np.sum(yp[active] * yt[active], axis=-1)
                / np.maximum(norms_p[active] * norms_t[active], 1e-8)
            )
        )
    else:
        cos_sim = 1.0

    res = {
        "nrmse": float(nrmse(yp, yt)),
        "rmse": float(np.sqrt(np.mean((yp - yt) ** 2))),
        "cosine_sim": cos_sim,
    }
    if is_pos_m:
        res["euclidean_err_mm"] = float(np.mean(np.linalg.norm(yp - yt, axis=-1)) * 1000.0)
    return res


@torch.no_grad()
def _eval_a5_ladder(
    model: nn.Module,
    state_dim: int,
    test_eps: list[dict[str, Any]],
    test_seeds: list[int],
    cond_s0: Exp014SensorCondition,
    device: torch.device,
) -> dict[str, Any]:
    """Run all 5 rungs of `A5` open-to-closed-loop ladder on `ArmReach3D`."""
    model.eval()
    act_dim = 4
    d_out = state_dim + act_dim
    dummy_y = np.zeros((1, d_out), dtype=np.float32)

    # Rung 1 & 2: Continuous action prediction along complete held-out expert trajectories
    traj_preds: list[np.ndarray] = []
    traj_trues: list[np.ndarray] = []
    for ep_i, ep in enumerate(test_eps):
        q = CausalAsyncSensorQueue(cond_s0, seed=int(ep["ep_seed"]) * 13 + 7, protect_rare_sources=True)
        sub_ptr = 0
        sub_times = ep["sub_times"]
        sub_snaps = ep["sub_snaps"]
        items = []
        for c_step, t_ctrl in enumerate(ep["ctrl_times"]):
            while sub_ptr < len(sub_times) and sub_times[sub_ptr] <= t_ctrl + 1e-12:
                q.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
                sub_ptr += 1
            w = q.query_window(t_ctrl)
            items.append(
                {
                    "times": w["times"],
                    "arrival_times": w["arrival_times"],
                    "vals": w["vals"],
                    "source_ids": w["source_ids"],
                    "weights": w["weights"],
                    "q_times": np.array([t_ctrl], dtype=np.float32),
                    "q_targets": dummy_y,
                }
            )
            traj_trues.append(ep["ctrl_actions"][c_step])
        b = move_batch(collate_exp014_batch(items), device)
        pred, _, _ = forward_exp014_model(model, b)
        traj_preds.append(pred[:, 0, state_dim : state_dim + act_dim].cpu().numpy())

    yp = np.concatenate(traj_preds, axis=0)
    yt = np.stack(traj_trues, axis=0)
    active = np.linalg.norm(yt, axis=-1) > 0.03
    cos_sim = (
        float(
            np.mean(
                np.sum(yp[active] * yt[active], axis=-1)
                / np.maximum(np.linalg.norm(yp[active], axis=-1) * np.linalg.norm(yt[active], axis=-1), 1e-8)
            )
        )
        if np.any(active)
        else 1.0
    )

    # Rung 3: Short-horizon (0.60s / 30 control steps) closed-loop rollout starting from mid-trajectory (step=40)
    short_errs_mm: list[float] = []
    for ep in test_eps:
        env = MuJoCoArmWorkcell("reach")
        env.reset_episode(int(ep["ep_seed"]))
        q = CausalAsyncSensorQueue(cond_s0, seed=int(ep["ep_seed"]) * 13 + 7, protect_rare_sources=True)
        # Replay expert actions for first 40 control steps (0.80s), then hand over to neural model for 30 steps (0.60s)
        snap0 = env.read_physical_snapshot()
        q.ingest_snapshot(0.0, snap0)
        for step in range(70):
            t_ctrl = step * env.dt_ctrl
            if step < 40:
                act = ep["ctrl_actions"][step]
            else:
                w = q.query_window(t_ctrl)
                b = move_batch(
                    collate_exp014_batch(
                        [
                            {
                                "times": w["times"],
                                "arrival_times": w["arrival_times"],
                                "vals": w["vals"],
                                "source_ids": w["source_ids"],
                                "weights": w["weights"],
                                "q_times": np.array([t_ctrl], dtype=np.float32),
                                "q_targets": dummy_y,
                            }
                        ]
                    ),
                    device,
                )
                p, _, _ = forward_exp014_model(model, b)
                act = p[0, 0, state_dim : state_dim + act_dim].cpu().numpy()
            env.apply_action_to_ctrl(act)
            for sub in range(env.substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * env.dt_ctrl + (sub + 1) * env.dt_sim
                q.ingest_snapshot(t_sub, env.read_physical_snapshot())
        snap_end = env.read_physical_snapshot()
        ref_ee = ep["sub_snaps"][min(70 * env.substeps, len(ep["sub_snaps"]) - 1)]["ee_pos"]
        short_errs_mm.append(float(np.linalg.norm(snap_end["ee_pos"] - ref_ee) * 1000.0))

    # Rung 4: Full 3.00s closed-loop rollout on `test_seeds`
    pol = make_neural_e2e_policy(model, state_dim=state_dim, act_dim=act_dim, device=device)
    full_cl = rollout_closed_loop_exp014("reach", cond_s0, test_seeds, pol)

    # Rung 5: Full closed-loop rollout with +0.18 rad impulse joint perturbation at t = 1.20s (step = 60)
    n_eps = len(test_seeds)
    envs = [MuJoCoArmWorkcell("reach") for _ in range(n_eps)]
    queues: list[CausalAsyncSensorQueue] = []
    hists: list[list[dict[str, np.ndarray]]] = []
    for i, es in enumerate(test_seeds):
        s0 = envs[i].reset_episode(int(es))
        qu = CausalAsyncSensorQueue(cond_s0, seed=int(es) * 13 + 7, protect_rare_sources=True)
        qu.ingest_snapshot(0.0, s0)
        queues.append(qu)
        hists.append([s0])

    for step in range(envs[0].n_ctrl_steps):
        t_ctrl = step * envs[0].dt_ctrl
        if step == 60:
            for env in envs:
                env.data.qpos[0] = float(np.clip(env.data.qpos[0] + 0.18, -1.8, 1.8))
                env.data.qpos[1] = float(np.clip(env.data.qpos[1] - 0.12, -1.65, 0.65))
                env.mujoco.mj_forward(env.model, env.data)
        wins = [qu.query_window(t_ctrl) for qu in queues]
        acts, _ = pol(wins, t_ctrl)
        for i, env in enumerate(envs):
            env.apply_action_to_ctrl(acts[i])
            for sub in range(env.substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * env.dt_ctrl + (sub + 1) * env.dt_sim
                sn = env.read_physical_snapshot()
                hists[i].append(sn)
                queues[i].ingest_snapshot(t_sub, sn)

    pert_agg = aggregate_episode_scores(
        "reach", [score_episode_detailed("reach", hists[i], dt_sim=envs[0].dt_sim) for i in range(n_eps)]
    )

    return {
        "L2_offline_traj_action_nrmse": float(nrmse(yp, yt)),
        "L2_offline_traj_action_cosine": cos_sim,
        "L3_short_0p6s_deviation_vs_expert_mm": float(np.mean(short_errs_mm)),
        "L4_full_closed_loop": full_cl,
        "L5_perturbed_recovery": pert_agg,
    }


def run_exp014_a_kinematics(
    work_dir: Path,
    evidence_dir: Path,
    device: torch.device,
    git_commit: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    mode: str = "full",
    resume: bool = True,
    heartbeat_cb: Any = None,
) -> dict[str, Any]:
    """Execute complete Exp014-A (`A1 -> A5`) kinematics diagnosis suite."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = evidence_dir / "ledger_exp014_a.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if resume and ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "completed":
                    completed[r["unit_id"]] = r

    if mode == "smoke":
        seeds = (101,)
        n_tr, n_va, n_te, win_ep, epochs_sub, epochs_main, bsz = 10, 4, 6, 6, 2, 2, 32
        skew_list = (0, 40, 160)
    else:
        n_tr, n_va, n_te, win_ep, epochs_sub, epochs_main, bsz = 220, 32, 48, 20, 45, 60, 64
        skew_list = A4_SKEW_MS

    tr_seeds = build_initial_state_manifest("reach", "train", n_episodes=n_tr)
    va_seeds = build_initial_state_manifest("reach", "val", n_episodes=n_va)
    te_seeds = build_initial_state_manifest("reach", "test_paired", n_episodes=n_te)

    tr_eps = collect_manifest_expert_episodes("reach", tr_seeds, dart_noise_std=0.14)
    va_eps = collect_manifest_expert_episodes("reach", va_seeds, dart_noise_std=0.0)
    te_eps = collect_manifest_expert_episodes("reach", te_seeds, dart_noise_std=0.0)

    # Part 1: A1 (FK), A2 (Spatial Delta), A3 (0ms Cross-Token IK)
    for subtask, d_out, is_pos in (("A1_fk", 3, True), ("A2_spatial_delta", 3, True), ("A3_cross_modal_ik", 4, False)):
        va_ds = SubtaskTokenDataset(va_eps, subtask=subtask, seed=91011, windows_per_ep=win_ep)
        te_ds = SubtaskTokenDataset(te_eps, subtask=subtask, seed=91029, windows_per_ep=win_ep)

        for seed in seeds:
            tr_ds = SubtaskTokenDataset(tr_eps, subtask=subtask, seed=91000 + seed, windows_per_ep=win_ep)
            for arch in EXP014_A_MODELS:
                unit_id = f"exp014a_{subtask}__{arch}__s{seed}"
                if resume and unit_id in completed:
                    continue
                set_seed(seed)
                model = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=d_out, source_slices=ARM_SOURCE_SLICES).to(device)
                tr_meta = train_resumable_unit(
                    model=model,
                    train_ds=tr_ds,
                    val_ds=va_ds,
                    ckpt_dir=work_dir / "exp014_a" / unit_id,
                    device=device,
                    seed=seed,
                    epochs=epochs_sub,
                    batch_size=bsz,
                    lr=1e-3,
                    weight_decay=1e-4,
                    loss_fn=F.mse_loss,
                    config_meta={"unit_id": unit_id, "epochs": epochs_sub, "bsz": bsz, "mode": mode},
                    git_commit=git_commit,
                    resume=resume,
                    heartbeat_cb=heartbeat_cb,
                )
                off_metrics = _eval_offline_dataset(model, te_ds, device, is_pos_m=is_pos)
                extra: dict[str, Any] = {}
                if subtask == "A3_cross_modal_ik":
                    # Evaluate A3 in closed-loop across A4 pure Proprio-Vision lag sweep (0ms..320ms)!
                    pol = make_neural_e2e_policy(model, state_dim=0, act_dim=4, device=device)
                    skew_cl: dict[str, Any] = {}
                    for ms in skew_list:
                        c_skew = Exp014SensorCondition(
                            f"T_{ms:03d}ms",
                            rates_hz=(50.0, 50.0, 50.0),
                            sampling_mode="periodic_exact",
                            delays_mean_s=(0.0, ms / 1000.0, 0.0),
                            noise_scale=0.0,
                        )
                        skew_cl[f"T_{ms:03d}ms"] = rollout_closed_loop_exp014("reach", c_skew, te_seeds, pol)
                    extra["A4_zero_shot_skew_sweep"] = skew_cl

                rec = {
                    "phase": "Exp014-A",
                    "subtask": subtask,
                    "unit_id": unit_id,
                    "arch": arch,
                    "seed": seed,
                    "n_params": count_parameters(model),
                    "train": tr_meta,
                    "offline_test": off_metrics,
                    **extra,
                    "status": "completed",
                }
                append_jsonl(ledger_path, rec)
                completed[unit_id] = rec
                print(
                    f"[Exp014-A {subtask}] {unit_id}: NRMSE={off_metrics['nrmse']:.4f}, "
                    f"cos={off_metrics['cosine_sim']:.4f}"
                )

    # Part 2: A4 (Multi-rate trained models under pure Proprio-Vision skew T0..T7) + A5 (5-rung loop ladder)
    cond_s0 = STRESS_SUITE_S0_S11[0]
    va_async_ds = Exp014AsyncControlDataset(va_eps, seed=91111, windows_per_ep=win_ep, paired_view=False)
    te_async_ds = Exp014AsyncControlDataset(te_eps, seed=91222, windows_per_ep=win_ep, paired_view=False)

    def _joint_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(pred[:, :, :FULL_STATE_DIM], target[:, :, :FULL_STATE_DIM]) + 4.0 * F.mse_loss(
            pred[:, :, FULL_STATE_DIM:], target[:, :, FULL_STATE_DIM:]
        )

    run_specs: list[tuple[str, str, int]] = [(arch, "60ep", epochs_main) for arch in EXP014_A_MODELS]
    # Include 3x longer training budget check on MW-CTAttn to isolate under-convergence vs representation
    run_specs.append(("MW-CTAttn", "180ep_long", epochs_main * 3 if mode == "full" else 4))

    for seed in seeds:
        tr_async_ds = Exp014AsyncControlDataset(
            tr_eps, seed=91300 + seed, windows_per_ep=win_ep, paired_view=True, conditions=EXP014_TRAIN_CONDITIONS
        )
        for arch, tag, ep_budget in run_specs:
            unit_id = f"exp014a_A5_{tag}__{arch}__s{seed}"
            if resume and unit_id in completed:
                continue
            set_seed(seed)
            d_out = FULL_STATE_DIM + 4
            model = build_exp014_model(arch, d_in=SENSOR_DIM, d_out=d_out, source_slices=ARM_SOURCE_SLICES).to(device)
            tr_meta = train_resumable_unit(
                model=model,
                train_ds=tr_async_ds,
                val_ds=va_async_ds,
                ckpt_dir=work_dir / "exp014_a" / unit_id,
                device=device,
                seed=seed,
                epochs=ep_budget,
                batch_size=bsz,
                lr=1e-3,
                weight_decay=1e-4,
                loss_fn=_joint_loss,
                config_meta={"unit_id": unit_id, "epochs": ep_budget, "bsz": bsz, "mode": mode},
                git_commit=git_commit,
                resume=resume,
                heartbeat_cb=heartbeat_cb,
            )

            # Rung 1: Offline single-step action NRMSE & cosine on held-out windows
            ldr_te = DataLoader(te_async_ds, batch_size=64, shuffle=False, collate_fn=collate_exp014_batch)
            p_acts, t_acts = [], []
            model.eval()
            with torch.no_grad():
                for batch in ldr_te:
                    b = move_batch(batch, device)
                    p, _, _ = forward_exp014_model(model, b)
                    p_acts.append(p[:, 0, FULL_STATE_DIM:].cpu().numpy())
                    t_acts.append(b["q_targets"][:, 0, FULL_STATE_DIM:].cpu().numpy())
            yp1 = np.concatenate(p_acts, axis=0)
            yt1 = np.concatenate(t_acts, axis=0)
            act_mask = np.linalg.norm(yt1, axis=-1) > 0.03
            l1_cos = (
                float(
                    np.mean(
                        np.sum(yp1[act_mask] * yt1[act_mask], axis=-1)
                        / np.maximum(np.linalg.norm(yp1[act_mask], axis=-1) * np.linalg.norm(yt1[act_mask], axis=-1), 1e-8)
                    )
                )
                if np.any(act_mask)
                else 1.0
            )
            ladder = _eval_a5_ladder(model, FULL_STATE_DIM, te_eps, te_seeds, cond_s0, device)
            ladder["L1_offline_1step_action_nrmse"] = float(nrmse(yp1, yt1))
            ladder["L1_offline_1step_action_cosine"] = l1_cos

            # A4 skew sweep on this async-trained policy
            pol = make_neural_e2e_policy(model, state_dim=FULL_STATE_DIM, act_dim=4, device=device)
            a4_skew: dict[str, Any] = {}
            for ms in skew_list:
                c_skew = Exp014SensorCondition(
                    f"T_{ms:03d}ms",
                    rates_hz=(50.0, 20.0, 50.0),
                    sampling_mode="periodic_jitter",
                    delays_mean_s=(0.010, 0.010 + ms / 1000.0, 0.010),
                )
                a4_skew[f"T_{ms:03d}ms"] = rollout_closed_loop_exp014("reach", c_skew, te_seeds, pol)

            rec = {
                "phase": "Exp014-A",
                "subtask": f"A5_{tag}",
                "unit_id": unit_id,
                "arch": arch,
                "budget_tag": tag,
                "seed": seed,
                "n_params": count_parameters(model),
                "train": tr_meta,
                "A5_ladder": ladder,
                "A4_async_skew_sweep": a4_skew,
                "status": "completed",
            }
            append_jsonl(ledger_path, rec)
            completed[unit_id] = rec
            sr_c = ladder["L4_full_closed_loop"]["sr_corrected"]
            print(
                f"[Exp014-A A5_{tag}] {unit_id}: L1_nrmse={ladder['L1_offline_1step_action_nrmse']:.4f}, "
                f"L4_SR_300ms={sr_c*100:.1f}%, L5_Perturb_SR={ladder['L5_perturbed_recovery']['sr_corrected']*100:.1f}%"
            )

    summary = summarize_exp014_a(completed, mode=mode, wall_min=(time.perf_counter() - t0) / 60.0)
    atomic_write_json(evidence_dir / "summary_exp014_a.json", summary)
    return summary


def summarize_exp014_a(completed: dict[str, dict[str, Any]], mode: str, wall_min: float) -> dict[str, Any]:
    subtasks_agg: dict[str, Any] = {}
    for subtask in ("A1_fk", "A2_spatial_delta", "A3_cross_modal_ik"):
        by_arch: dict[str, Any] = {}
        for arch in EXP014_A_MODELS:
            rs = sorted(
                [r for r in completed.values() if r.get("subtask") == subtask and r["arch"] == arch],
                key=lambda x: int(x["seed"]),
            )
            if not rs:
                continue
            nrmses = [float(r["offline_test"]["nrmse"]) for r in rs]
            coss = [float(r["offline_test"]["cosine_sim"]) for r in rs]
            entry: dict[str, Any] = {
                "n_seeds": len(rs),
                "nrmse_mean": float(np.mean(nrmses)),
                "nrmse_std": float(np.std(nrmses)),
                "nrmse_per_seed": nrmses,
                "cosine_sim_mean": float(np.mean(coss)),
            }
            if "euclidean_err_mm" in rs[0]["offline_test"]:
                mms = [float(r["offline_test"]["euclidean_err_mm"]) for r in rs]
                entry["euclidean_err_mm_mean"] = float(np.mean(mms))
            if subtask == "A3_cross_modal_ik" and "A4_zero_shot_skew_sweep" in rs[0]:
                entry["zero_shot_skew_sr_corrected"] = {
                    k: float(np.mean([float(r["A4_zero_shot_skew_sweep"][k]["sr_corrected"]) for r in rs]))
                    for k in rs[0]["A4_zero_shot_skew_sweep"]
                }
            by_arch[arch] = entry
        subtasks_agg[subtask] = by_arch

    a5_agg: dict[str, Any] = {}
    for tag in ("60ep", "180ep_long"):
        for arch in EXP014_A_MODELS:
            rs = sorted(
                [r for r in completed.values() if r.get("subtask") == f"A5_{tag}" and r["arch"] == arch],
                key=lambda x: int(x["seed"]),
            )
            if not rs:
                continue
            key = f"{arch}__{tag}"
            a5_agg[key] = {
                "n_seeds": len(rs),
                "L1_1step_nrmse_mean": float(np.mean([r["A5_ladder"]["L1_offline_1step_action_nrmse"] for r in rs])),
                "L1_1step_cosine_mean": float(np.mean([r["A5_ladder"]["L1_offline_1step_action_cosine"] for r in rs])),
                "L2_traj_nrmse_mean": float(np.mean([r["A5_ladder"]["L2_offline_traj_action_nrmse"] for r in rs])),
                "L3_short_0p6s_dev_mm_mean": float(
                    np.mean([r["A5_ladder"]["L3_short_0p6s_deviation_vs_expert_mm"] for r in rs])
                ),
                "L4_full_cl_sr_corrected_mean": float(
                    np.mean([r["A5_ladder"]["L4_full_closed_loop"]["sr_corrected"] for r in rs])
                ),
                "L4_full_cl_sr_corrected_per_seed": [
                    float(r["A5_ladder"]["L4_full_closed_loop"]["sr_corrected"]) for r in rs
                ],
                "L4_full_cl_sr_legacy_mean": float(
                    np.mean([r["A5_ladder"]["L4_full_closed_loop"]["sr_legacy"] for r in rs])
                ),
                "L5_perturbed_sr_corrected_mean": float(
                    np.mean([r["A5_ladder"]["L5_perturbed_recovery"]["sr_corrected"] for r in rs])
                ),
                "A4_skew_sr_corrected_mean": {
                    k: float(np.mean([float(r["A4_async_skew_sweep"][k]["sr_corrected"]) for r in rs]))
                    for k in rs[0]["A4_async_skew_sweep"]
                },
            }

    # Automated Diagnostic Table Classification for MW-CTAttn
    mw_a1 = subtasks_agg.get("A1_fk", {}).get("MW-CTAttn", {}).get("nrmse_mean", 1.0)
    mw_a2 = subtasks_agg.get("A2_spatial_delta", {}).get("MW-CTAttn", {}).get("nrmse_mean", 1.0)
    mw_a3 = subtasks_agg.get("A3_cross_modal_ik", {}).get("MW-CTAttn", {}).get("nrmse_mean", 1.0)
    mw_60_sr = a5_agg.get("MW-CTAttn__60ep", {}).get("L4_full_cl_sr_corrected_mean", 0.0)
    mw_180_sr = a5_agg.get("MW-CTAttn__180ep_long", {}).get("L4_full_cl_sr_corrected_mean", 0.0)

    if mw_a1 > 0.25:
        verdict = "A1_FAILURE: Single-modality encoder/normalization bottleneck"
    elif mw_a2 <= 0.15 and mw_a3 > 0.28:
        verdict = "A3_CROSS_MODAL_BOTTLENECK: Separate-token cross-modal bilinear IK interaction failure even at 0ms skew"
    elif (mw_180_sr - mw_60_sr) >= 0.25:
        verdict = "TRAINING_BUDGET_RECOVERY: Substantial closed-loop recovery under 3x optimization steps"
    elif mw_a3 <= 0.28 and mw_60_sr < 0.50:
        verdict = "A4_A5_TEMPORAL_OR_CLOSED_LOOP_SHIFT: Multi-rate temporal alignment / closed-loop compounding error"
    else:
        verdict = "MIXED_BOTTLENECK: Inspect per-rung A1-A5 curves"

    return {
        "phase": "Exp014-A_Kinematics_Diagnosis",
        "mode": mode,
        "status": "completed",
        "wall_min": float(wall_min),
        "subtasks_A1_A3": subtasks_agg,
        "A5_and_A4_async": a5_agg,
        "mw_ctattn_automated_diagnosis": verdict,
    }


__all__ = ["EXP014_A_MODELS", "run_exp014_a_kinematics", "summarize_exp014_a"]
