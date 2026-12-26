"""Exp014-B: Decoupling State Estimation and Control (`B1`, `B2`, `B3_frozen`, `B3_joint`, `B4` Classical/EKF).

Compares four system organizations on unified paired initial-state manifests (`Reach`, `Push`, `Grasp`):
  - `B1_e2e_12d`: Original Exp013-style 12D state + end-to-end action supervision.
  - `B2_est25d_det_ctrl`: Neural 25D full physical state estimator + strictly isolated deterministic
    kinematic controller (`IsolatedKinematicModel`, `J(q_hat)` computed solely from `q_hat`).
  - `B3_frozen_head`: Frozen `B2` 25D state estimator + separately trained residual MLP action head.
  - `B3_joint_25d`: End-to-end joint training with complete 25D controller state supervision + action head.
  - `B4` Non-neural & Oracle baselines:
      * `B4_Oracle_FullState`: Ground-truth 25D state -> deterministic controller.
      * `B4_Classical_ZOH`: Causal latest arrived sensor values -> deterministic controller.
      * `B4_Classical_ConstVel`: Causal constant-velocity extrapolated 25D state -> deterministic controller.
      * `B4_Classical_AsyncEKF`: Causal out-of-order replay Extended Kalman Filter fusing multi-rate
        Proprio `(q, qvel)`, Wrist `ee_vel = J(q) qvel`, and delayed Vision `(ee_pos = f_FK(q), obj_pos)` ->
        deterministic controller.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from exp011_mve.runner import (
    append_jsonl,
    atomic_save_torch,
    atomic_write_json,
    move_batch,
    set_seed,
)
from exp013.mujoco_arm_env import task_action_dim
from exp014 import DEFAULT_SEEDS, FULL_STATE_DIM, LEGACY_STATE_DIM
from exp014.models import build_exp014_model, count_parameters, forward_exp014_model
from exp014.scorers_and_env import (
    IsolatedKinematicModel,
    MuJoCoArmWorkcell,
    aggregate_episode_scores,
    build_initial_state_manifest,
    extract_full_state_25d,
    legacy_12d_from_full_25d,
    score_episode_detailed,
)
from exp014.sensor_sim import (
    ARM_SOURCE_SLICES,
    EXP014_TRAIN_CONDITIONS,
    SENSOR_DIM,
    STRESS_SUITE_S0_S11,
)
from exp014.train_utils import (
    Exp014AsyncControlDataset,
    collate_exp014_batch,
    collect_manifest_expert_episodes,
    make_decoupled_estimator_policy,
    make_neural_e2e_policy,
    rollout_closed_loop_exp014,
    train_resumable_unit,
)

EXP014_B_MODELS: tuple[str, ...] = ("Sync-ZOH", "Sync-ZOH-Age", "MW-CTAttn", "LMW-Mamba")

EXP014_B_EVAL_COND_IDS: tuple[str, ...] = (
    "S0_nominal",
    "S1_vision_rate_5hz",
    "S4_vision_fixed_delay_180ms",
    "S5_vision_delay_jitter_only",
    "S6_poisson_clock_only",
    "S7_pure_ooo_arrival_order",
    "S9_mid_blackout_600ms",
    "S11_combined_realistic",
)


def _classical_estimate_window_zoh_or_cv(
    w: dict[str, Any],
    t_ctrl: float,
    kin: IsolatedKinematicModel,
    extrapolate_cv: bool = False,
) -> np.ndarray:
    """Reconstruct scaled 25D physical state from causal window `w` via ZOH or Constant-Velocity extrapolation."""
    t_cap = w["times"]
    t_arr = w["arrival_times"]
    vals = w["vals"]
    srcs = w["source_ids"]

    valid = t_arr <= (t_ctrl + 1e-11)
    t_cap = t_cap[valid]
    vals = vals[valid]
    srcs = srcs[valid]

    q_nom = np.array([0.0, -1.0, 1.55, -0.55], dtype=np.float64)
    q_hat = q_nom.copy()
    qvel_hat = np.zeros(4, dtype=np.float64)
    grip_w_scaled = 0.0
    has_prop = False

    idx0 = np.where(srcs == 0)[0]
    if len(idx0) > 0:
        has_prop = True
        order0 = idx0[np.argsort(t_cap[idx0])]
        v0 = vals[order0[-1]]
        dt0 = max(0.0, float(t_ctrl - t_cap[order0[-1]]))
        q_hat = v0[0:4].astype(np.float64)
        qvel_hat = (v0[4:8] / 0.25).astype(np.float64)
        grip_w_scaled = float(v0[12])
        if extrapolate_cv:
            dt_e = min(dt0, 0.25)
            q_hat = np.clip(q_hat + dt_e * qvel_hat, kin.q_lo, kin.q_hi)

    ee_fk, jac = kin.fk_and_jacobian(q_hat)
    ee_vel_hat = jac @ qvel_hat
    touch_f_scaled = 0.0

    idx2 = np.where(srcs == 2)[0]
    if len(idx2) > 0:
        order2 = idx2[np.argsort(t_cap[idx2])]
        v2 = vals[order2[-1]]
        dt2 = max(0.0, float(t_ctrl - t_cap[order2[-1]]))
        if dt2 <= 0.10:
            ee_vel_hat = (v2[23:26] / 0.5).astype(np.float64)
        touch_f_scaled = float(v2[29])

    ee_hat = ee_fk.copy()
    obj_hat = np.array([0.28, 0.0, 0.02], dtype=np.float64)
    obj_vel_hat = np.zeros(3, dtype=np.float64)
    goal_hat = np.array([0.30, 0.0, 0.12], dtype=np.float64)

    idx1 = np.where(srcs == 1)[0]
    if len(idx1) > 0:
        order1 = idx1[np.argsort(t_cap[idx1])]
        v1 = vals[order1[-1]]
        dt1 = max(0.0, float(t_ctrl - t_cap[order1[-1]]))
        ee_vis = v1[14:17].astype(np.float64)
        obj_hat = v1[17:20].astype(np.float64)
        goal_hat = v1[20:23].astype(np.float64)

        if len(order1) >= 2:
            t_prev = float(t_cap[order1[-2]])
            t_curr = float(t_cap[order1[-1]])
            if (t_curr - t_prev) >= 0.005:
                v_prev = vals[order1[-2]]
                obj_vel_hat = np.clip((obj_hat - v_prev[17:20]) / (t_curr - t_prev), -1.5, 1.5)

        if extrapolate_cv:
            dt_e1 = min(dt1, 0.25)
            # Fuse fresh proprioceptive FK when vision is stale (>25ms), otherwise extrapolate vision with ee_vel
            ee_hat = ee_fk if (has_prop and dt1 > 0.025) else (ee_vis + dt_e1 * ee_vel_hat)
            obj_hat = obj_hat + dt_e1 * obj_vel_hat
        else:
            ee_hat = ee_vis

    return np.concatenate(
        [
            q_hat,
            qvel_hat * 0.25,
            ee_hat,
            ee_vel_hat * 0.4,
            obj_hat,
            obj_vel_hat * 0.4,
            goal_hat,
            np.array([grip_w_scaled], dtype=np.float64),
            np.array([touch_f_scaled], dtype=np.float64),
        ],
        axis=0,
    )


def _classical_estimate_window_async_ekf(
    w: dict[str, Any],
    t_ctrl: float,
    kin: IsolatedKinematicModel,
) -> np.ndarray:
    """Causal Out-of-Order Historical-Replay EKF over arrived events in `[t_ctrl - W, t_ctrl]`.

    State `x = [q(4), qvel(4), obj_pos(3), obj_vel(3)]` (14D):
      - Sorts all arrived observations (`t_arrival <= t_ctrl`) chronologically by capture time `t_capture`
        (standard OOO-replay Kalman fusion).
      - Propagates damped constant-velocity kinematics between consecutive `t_capture` timestamps.
      - Applies linear Joseph-form Kalman updates for `PROPRIO` `(q, qvel)` and `VISION` `obj_pos`,
        plus nonlinear EKF updates using `J(q_hat)` for `VISION` `ee_pos = f_FK(q)` and `WRIST` `ee_vel = J(q) qvel`.
      - Propagates state forward from final `t_capture` to `t_ctrl`.
    """
    t_cap = w["times"]
    t_arr = w["arrival_times"]
    vals = w["vals"]
    srcs = w["source_ids"]

    valid = t_arr <= (t_ctrl + 1e-11)
    t_cap = t_cap[valid]
    vals = vals[valid]
    srcs = srcs[valid]

    if len(t_cap) == 0:
        return _classical_estimate_window_zoh_or_cv(w, t_ctrl, kin, extrapolate_cv=False)

    order = np.argsort(t_cap, kind="mergesort")
    t_cap = t_cap[order]
    vals = vals[order]
    srcs = srcs[order]

    # Initialize state x (14D) and covariance P (14x14)
    x = np.zeros(14, dtype=np.float64)
    x[0:4] = [0.0, -1.0, 1.55, -0.55]
    x[8:11] = [0.28, 0.0, 0.02]
    p_cov = np.diag([0.25] * 4 + [1.0] * 4 + [0.10] * 3 + [0.50] * 3).astype(np.float64)

    goal_hat = np.array([0.30, 0.0, 0.12], dtype=np.float64)
    grip_w_scaled = 0.0
    touch_f_scaled = 0.0
    ctrl_last = x[0:4].copy()
    has_ctrl = False

    def _predict_step(x_in: np.ndarray, p_in: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        if dt <= 1e-7:
            return x_in, p_in
        f_mat = np.eye(14, dtype=np.float64)
        decay_q = math.exp(-2.0 * dt)
        decay_o = math.exp(-3.0 * dt)
        for j in range(4):
            f_mat[j, 4 + j] = dt
            f_mat[4 + j, 4 + j] = decay_q
        for j in range(3):
            f_mat[8 + j, 11 + j] = dt
            f_mat[11 + j, 11 + j] = decay_o

        x_pred = f_mat @ x_in
        if has_ctrl:
            # Weak actuator spring pull toward known commanded joint target ctrl_last
            alpha = (1.0 - decay_q) * 0.35
            x_pred[4:8] = x_pred[4:8] + alpha * np.clip((ctrl_last - x_in[0:4]) / 0.08, -3.0, 3.0)
        x_pred[0:4] = np.clip(x_pred[0:4], kin.q_lo, kin.q_hi)

        q_proc = np.diag(
            [1e-4 * dt + 1e-7] * 4
            + [0.40 * dt + 1e-5] * 4
            + [2e-4 * dt + 1e-7] * 3
            + [0.35 * dt + 1e-5] * 3
        )
        p_pred = f_mat @ p_in @ f_mat.T + q_proc
        return x_pred, p_pred

    def _kalman_update(
        x_in: np.ndarray,
        p_in: np.ndarray,
        y_res: np.ndarray,
        h_mat: np.ndarray,
        r_diag: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        s_mat = h_mat @ p_in @ h_mat.T + np.diag(r_diag)
        k_gain = p_in @ h_mat.T @ np.linalg.solve(s_mat, np.eye(len(r_diag), dtype=np.float64))
        x_up = x_in + k_gain @ y_res
        x_up[0:4] = np.clip(x_up[0:4], kin.q_lo, kin.q_hi)
        i_kh = np.eye(14, dtype=np.float64) - k_gain @ h_mat
        p_up = i_kh @ p_in @ i_kh.T + k_gain @ np.diag(r_diag) @ k_gain.T
        return x_up, p_up

    t_prev = float(t_cap[0])
    for i in range(len(t_cap)):
        t_cur = float(t_cap[i])
        x, p_cov = _predict_step(x, p_cov, max(0.0, t_cur - t_prev))
        t_prev = t_cur

        m = int(srcs[i])
        v = vals[i]
        if m == 0:
            z_q = v[0:4].astype(np.float64)
            z_qv = (v[4:8] / 0.25).astype(np.float64)
            ctrl_last = v[8:12].astype(np.float64)
            has_ctrl = True
            grip_w_scaled = float(v[12])

            h0 = np.zeros((8, 14), dtype=np.float64)
            h0[0:8, 0:8] = np.eye(8)
            z0 = np.concatenate([z_q, z_qv])
            r0 = np.array([4e-6] * 4 + [3e-4] * 4, dtype=np.float64)
            x, p_cov = _kalman_update(x, p_cov, z0 - x[0:8], h0, r0)

        elif m == 1:
            z_ee = v[14:17].astype(np.float64)
            z_obj = v[17:20].astype(np.float64)
            goal_hat = v[20:23].astype(np.float64)

            ee_fk, jac = kin.fk_and_jacobian(x[0:4])
            h1 = np.zeros((6, 14), dtype=np.float64)
            h1[0:3, 0:4] = jac
            h1[3:6, 8:11] = np.eye(3)
            pred1 = np.concatenate([ee_fk, x[8:11]])
            z1 = np.concatenate([z_ee, z_obj])
            r1 = np.array([2e-5] * 3 + [1e-5] * 3, dtype=np.float64)
            x, p_cov = _kalman_update(x, p_cov, z1 - pred1, h1, r1)

        else:
            z_eev = (v[23:26] / 0.5).astype(np.float64)
            touch_f_scaled = float(v[29])
            _, jac = kin.fk_and_jacobian(x[0:4])
            h2 = np.zeros((3, 14), dtype=np.float64)
            h2[0:3, 4:8] = jac
            pred2 = jac @ x[4:8]
            r2 = np.array([4e-4] * 3, dtype=np.float64)
            x, p_cov = _kalman_update(x, p_cov, z_eev - pred2, h2, r2)

    # Propagate from latest captured event to current control query time `t_ctrl`
    dt_rem = min(max(0.0, float(t_ctrl - t_prev)), 0.35)
    x, _ = _predict_step(x, p_cov, dt_rem)
    ee_fk, jac = kin.fk_and_jacobian(x[0:4])
    ee_vel = jac @ x[4:8]

    return np.concatenate(
        [
            x[0:4],
            x[4:8] * 0.25,
            ee_fk,
            ee_vel * 0.4,
            x[8:11],
            x[11:14] * 0.4,
            goal_hat,
            np.array([grip_w_scaled], dtype=np.float64),
            np.array([touch_f_scaled], dtype=np.float64),
        ],
        axis=0,
    )


class FrozenEstimatorActionHead(nn.Module):
    """Lightweight 2-layer residual MLP action head trained on top of a frozen `B2` 25D state estimator."""

    def __init__(self, d_latent: int, state_dim: int, act_dim: int, d_hidden: int = 256) -> None:
        super().__init__()
        in_d = d_latent + state_dim
        self.net = nn.Sequential(
            nn.LayerNorm(in_d),
            nn.Linear(in_d, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, act_dim),
        )

    def forward(self, h_q: torch.Tensor, s_hat: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h_q, s_hat], dim=-1))


class FrozenEstimatorWithHeadPolicy(nn.Module):
    """Combines frozen `B2` estimator backbone (`s_hat_25d`) with learnable `FrozenEstimatorActionHead`."""

    def __init__(self, estimator: nn.Module, head: FrozenEstimatorActionHead) -> None:
        super().__init__()
        self.estimator = estimator
        for p in self.estimator.parameters():
            p.requires_grad_(False)
        self.head = head

    def forward_combined(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.no_grad():
            self.estimator.eval()
            s_hat, h_q, _ = forward_exp014_model(self.estimator, batch)
        act = self.head(h_q.detach(), s_hat.detach())
        return torch.cat([s_hat, act], dim=-1)


def _train_b3_frozen_head(
    estimator: nn.Module,
    d_latent: int,
    act_dim: int,
    train_ds: Exp014AsyncControlDataset,
    val_ds: Exp014AsyncControlDataset,
    ckpt_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple[FrozenEstimatorActionHead, dict[str, Any]]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_p = ckpt_dir / "head_best.pt"
    done_p = ckpt_dir / "head_done.json"
    head = FrozenEstimatorActionHead(d_latent, FULL_STATE_DIM, act_dim).to(device)
    if done_p.exists() and best_p.exists():
        head.load_state_dict(torch.load(best_p, map_location=device, weights_only=False)["head"])
        return head, json.loads(done_p.read_text(encoding="utf-8"))

    set_seed(seed + 700)
    combined = FrozenEstimatorWithHeadPolicy(estimator, head).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    gen = torch.Generator().manual_seed(seed * 71 + 9)
    tr_ldr = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_exp014_batch)
    va_ldr = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_exp014_batch)

    best_val = float("inf")
    steps = 0
    t0 = time.perf_counter()
    for ep in range(epochs):
        head.train()
        for batch in tr_ldr:
            b = move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            y_act = b["q_targets"][:, :, FULL_STATE_DIM:]
            out1 = combined.forward_combined(b)
            loss = F.mse_loss(out1[:, :, FULL_STATE_DIM:], y_act)
            if "pair_times" in b:
                b2 = {
                    "times": b["pair_times"],
                    "arrival_times": b["pair_arrival_times"],
                    "vals": b["pair_vals"],
                    "source_ids": b["pair_source_ids"],
                    "weights": b["pair_weights"],
                    "valid_mask": b["pair_valid_mask"],
                    "q_times": b["q_times"],
                }
                out2 = combined.forward_combined(b2)
                loss = 0.5 * (loss + F.mse_loss(out2[:, :, FULL_STATE_DIM:], y_act))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            steps += 1
        sched.step()
        if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
            head.eval()
            vls = []
            with torch.no_grad():
                for vb in va_ldr:
                    bv = move_batch(vb, device)
                    ov = combined.forward_combined(bv)
                    vls.append(float(F.mse_loss(ov[:, :, FULL_STATE_DIM:], bv["q_targets"][:, :, FULL_STATE_DIM:]).item()))
            cv = float(np.mean(vls))
            if cv < best_val:
                best_val = cv
                atomic_save_torch(best_p, {"head": head.state_dict(), "epoch": ep, "best_val": best_val})

    if best_p.exists():
        head.load_state_dict(torch.load(best_p, map_location=device, weights_only=False)["head"])
    meta = {"best_val_act_mse": best_val, "steps": steps, "wall_s": float(time.perf_counter() - t0)}
    atomic_write_json(done_p, meta)
    return head, meta


def run_exp014_b_decoupled(
    work_dir: Path,
    evidence_dir: Path,
    device: torch.device,
    git_commit: str,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    tasks: tuple[str, ...] = ("reach", "push", "grasp"),
    mode: str = "full",
    resume: bool = True,
    heartbeat_cb: Any = None,
) -> dict[str, Any]:
    """Execute complete Exp014-B (`B1`, `B2`, `B3_frozen`, `B3_joint`, `B4` ZOH/CV/EKF/Oracle) comparison."""
    t0 = time.perf_counter()
    work_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = evidence_dir / "ledger_exp014_b.jsonl"

    completed: dict[str, dict[str, Any]] = {}
    if resume and ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "completed":
                    completed[r["unit_id"]] = r

    if mode == "smoke":
        seeds = (101,)
        tasks = ("reach", "grasp")
        archs = ("Sync-ZOH-Age", "MW-CTAttn")
        n_tr, n_va, n_te, win_ep, epochs, head_epochs, bsz = 10, 4, 6, 6, 2, 2, 32
        eval_cids = ("S0_nominal", "S4_vision_fixed_delay_180ms")
    else:
        archs = EXP014_B_MODELS
        n_tr, n_va, n_te, win_ep, epochs, head_epochs, bsz = 220, 32, 48, 20, 60, 32, 64
        eval_cids = EXP014_B_EVAL_COND_IDS

    cond_map = {c.cond_id: c for c in STRESS_SUITE_S0_S11}
    eval_conds = tuple(cond_map[cid] for cid in eval_cids)

    for task in tasks:
        act_dim = task_action_dim(task)
        kin = IsolatedKinematicModel(task)
        tr_seeds = build_initial_state_manifest(task, "train", n_episodes=n_tr)
        va_seeds = build_initial_state_manifest(task, "val", n_episodes=n_va)
        te_seeds = build_initial_state_manifest(task, "test_paired", n_episodes=n_te)

        tr_eps = collect_manifest_expert_episodes(task, tr_seeds, dart_noise_std=0.14)
        va_eps = collect_manifest_expert_episodes(task, va_seeds, dart_noise_std=0.0)

        # ---- B4: Oracle & Non-Neural Classical Baselines (0 training cost, deterministic) ----
        oracle_id = f"exp014b_{task}__B4_Oracle_FullState"
        if not (resume and oracle_id in completed):
            env = MuJoCoArmWorkcell(task)
            ep_scores = []
            for es in te_seeds:
                sn0 = env.reset_episode(int(es))
                hist = [sn0]
                cur = sn0
                for _ in range(env.n_ctrl_steps):
                    act = kin.control_from_estimated_state(extract_full_state_25d(cur))
                    env.apply_action_to_ctrl(act)
                    for _ in range(env.substeps):
                        env.mujoco.mj_step(env.model, env.data)
                        hist.append(env.read_physical_snapshot())
                    cur = hist[-1]
                ep_scores.append(score_episode_detailed(task, hist, dt_sim=env.dt_sim))
            ora_agg = aggregate_episode_scores(task, ep_scores)
            rec_ora = {
                "phase": "Exp014-B",
                "task": task,
                "paradigm": "B4_Oracle",
                "arch": "Oracle-FullState",
                "seed": 0,
                "unit_id": oracle_id,
                "closed_loop": {c.cond_id: ora_agg for c in eval_conds},
                "status": "completed",
            }
            append_jsonl(ledger_path, rec_ora)
            completed[oracle_id] = rec_ora

        for b4_name in ("Classical-ZOH", "Classical-ConstVel", "Classical-AsyncEKF"):
            uid_b4 = f"exp014b_{task}__B4_{b4_name}"
            if resume and uid_b4 in completed:
                continue
            t_b4 = time.perf_counter()

            def _make_b4_pol(kind: str) -> Any:
                def _pol(wins: list[dict[str, Any]], t_ctrl: float) -> tuple[np.ndarray, np.ndarray]:
                    if kind == "Classical-ZOH":
                        s_hats = np.stack(
                            [_classical_estimate_window_zoh_or_cv(w, t_ctrl, kin, False) for w in wins], axis=0
                        )
                    elif kind == "Classical-ConstVel":
                        s_hats = np.stack(
                            [_classical_estimate_window_zoh_or_cv(w, t_ctrl, kin, True) for w in wins], axis=0
                        )
                    else:
                        s_hats = np.stack([_classical_estimate_window_async_ekf(w, t_ctrl, kin) for w in wins], axis=0)
                    acts = np.stack([kin.control_from_estimated_state(s_hats[i]) for i in range(len(wins))], axis=0)
                    return acts, s_hats

                return _pol

            b4_cl = {
                c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, _make_b4_pol(b4_name)) for c in eval_conds
            }
            rec_b4 = {
                "phase": "Exp014-B",
                "task": task,
                "paradigm": f"B4_{b4_name}",
                "arch": b4_name,
                "seed": 0,
                "unit_id": uid_b4,
                "eval_wall_s": float(time.perf_counter() - t_b4),
                "closed_loop": b4_cl,
                "status": "completed",
            }
            append_jsonl(ledger_path, rec_b4)
            completed[uid_b4] = rec_b4
            print(
                f"[Exp014-B {task}] {uid_b4}: S0_SR={b4_cl['S0_nominal']['sr_corrected']*100:.1f}%, "
                f"S4_180ms_SR={b4_cl['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
            )

        # Validation datasets for B1 (12D+act), B2 (25D state only), and B3 (25D+act)
        va_ds_25_act = Exp014AsyncControlDataset(va_eps, seed=92011, windows_per_ep=win_ep, paired_view=False)
        va_ds_25_only = Exp014AsyncControlDataset(
            va_eps,
            seed=92011,
            windows_per_ep=win_ep,
            paired_view=False,
            target_builder=lambda s25, _a: s25,
        )
        va_ds_12_act = Exp014AsyncControlDataset(
            va_eps,
            seed=92011,
            windows_per_ep=win_ep,
            paired_view=False,
            target_builder=lambda s25, a: np.concatenate([legacy_12d_from_full_25d(s25), a], axis=0),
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
            tr_ds_12_act = Exp014AsyncControlDataset(
                tr_eps,
                seed=92100 + seed,
                windows_per_ep=win_ep,
                paired_view=True,
                conditions=EXP014_TRAIN_CONDITIONS,
                target_builder=lambda s25, a: np.concatenate([legacy_12d_from_full_25d(s25), a], axis=0),
            )

            for arch in archs:
                # ---- B2: Pure 25D Neural State Estimator + Isolated Deterministic Controller ----
                uid_b2 = f"exp014b_{task}__B2_est25d_det__{arch}__s{seed}"
                b2_ckpt_dir = work_dir / "exp014_b" / uid_b2
                est_model = build_exp014_model(
                    arch, d_in=SENSOR_DIM, d_out=FULL_STATE_DIM, source_slices=ARM_SOURCE_SLICES
                ).to(device)

                if not (resume and uid_b2 in completed):
                    set_seed(seed)
                    est_model = build_exp014_model(
                        arch, d_in=SENSOR_DIM, d_out=FULL_STATE_DIM, source_slices=ARM_SOURCE_SLICES
                    ).to(device)
                    tr_b2 = train_resumable_unit(
                        model=est_model,
                        train_ds=tr_ds_25_only,
                        val_ds=va_ds_25_only,
                        ckpt_dir=b2_ckpt_dir,
                        device=device,
                        seed=seed,
                        epochs=epochs,
                        batch_size=bsz,
                        lr=1e-3,
                        weight_decay=1e-4,
                        loss_fn=F.mse_loss,
                        config_meta={"uid": uid_b2, "epochs": epochs, "bsz": bsz, "mode": mode},
                        git_commit=git_commit,
                        resume=resume,
                        heartbeat_cb=heartbeat_cb,
                    )
                    pol_b2 = make_decoupled_estimator_policy(est_model, kin, device)
                    cl_b2 = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_b2) for c in eval_conds}
                    rec_b2 = {
                        "phase": "Exp014-B",
                        "task": task,
                        "paradigm": "B2_est25d_det_ctrl",
                        "arch": arch,
                        "seed": seed,
                        "unit_id": uid_b2,
                        "n_params": count_parameters(est_model),
                        "train": tr_b2,
                        "closed_loop": cl_b2,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec_b2)
                    completed[uid_b2] = rec_b2
                    print(
                        f"[Exp014-B {task}] {uid_b2}: S0_SR={cl_b2['S0_nominal']['sr_corrected']*100:.1f}%, "
                        f"S4_180ms_SR={cl_b2['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
                    )
                else:
                    best_p = b2_ckpt_dir / "ckpt_best.pt"
                    if best_p.exists():
                        est_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=False)["model"])

                # ---- B3_frozen: Frozen B2 25D Estimator + Learnable Action Head ----
                uid_b3f = f"exp014b_{task}__B3_frozen_head__{arch}__s{seed}"
                if not (resume and uid_b3f in completed):
                    d_lat = 512 if arch == "Concat-MLP" else 192
                    head, tr_b3f = _train_b3_frozen_head(
                        estimator=est_model,
                        d_latent=d_lat,
                        act_dim=act_dim,
                        train_ds=tr_ds_25_act,
                        val_ds=va_ds_25_act,
                        ckpt_dir=work_dir / "exp014_b" / uid_b3f,
                        device=device,
                        seed=seed,
                        epochs=head_epochs,
                        batch_size=bsz,
                    )
                    comb = FrozenEstimatorWithHeadPolicy(est_model, head).to(device).eval()

                    def _pol_b3f(wins: list[dict[str, Any]], t_ctrl: float) -> tuple[np.ndarray, np.ndarray]:
                        qt = np.array([t_ctrl], dtype=np.float32)
                        dy = np.zeros((1, FULL_STATE_DIM + act_dim), dtype=np.float32)
                        items = [
                            {
                                "times": w["times"],
                                "arrival_times": w["arrival_times"],
                                "vals": w["vals"],
                                "source_ids": w["source_ids"],
                                "weights": w["weights"],
                                "q_times": qt,
                                "q_targets": dy,
                            }
                            for w in wins
                        ]
                        b = move_batch(collate_exp014_batch(items), device)
                        out = comb.forward_combined(b)[:, 0, :].cpu().numpy()
                        return out[:, FULL_STATE_DIM:], out[:, :FULL_STATE_DIM]

                    cl_b3f = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, _pol_b3f) for c in eval_conds}
                    rec_b3f = {
                        "phase": "Exp014-B",
                        "task": task,
                        "paradigm": "B3_frozen_head",
                        "arch": arch,
                        "seed": seed,
                        "unit_id": uid_b3f,
                        "n_params_head": count_parameters(head),
                        "train": tr_b3f,
                        "closed_loop": cl_b3f,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec_b3f)
                    completed[uid_b3f] = rec_b3f
                    print(
                        f"[Exp014-B {task}] {uid_b3f}: S0_SR={cl_b3f['S0_nominal']['sr_corrected']*100:.1f}%, "
                        f"S4_180ms_SR={cl_b3f['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
                    )

                # ---- B3_joint: End-to-End Joint 25D Full State + Action Supervision ----
                uid_b3j = f"exp014b_{task}__B3_joint_25d__{arch}__s{seed}"
                if not (resume and uid_b3j in completed):
                    set_seed(seed)
                    m_b3j = build_exp014_model(
                        arch, d_in=SENSOR_DIM, d_out=FULL_STATE_DIM + act_dim, source_slices=ARM_SOURCE_SLICES
                    ).to(device)

                    def _loss_25_act(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        return F.mse_loss(p[:, :, :FULL_STATE_DIM], y[:, :, :FULL_STATE_DIM]) + 4.0 * F.mse_loss(
                            p[:, :, FULL_STATE_DIM:], y[:, :, FULL_STATE_DIM:]
                        )

                    tr_b3j = train_resumable_unit(
                        model=m_b3j,
                        train_ds=tr_ds_25_act,
                        val_ds=va_ds_25_act,
                        ckpt_dir=work_dir / "exp014_b" / uid_b3j,
                        device=device,
                        seed=seed,
                        epochs=epochs,
                        batch_size=bsz,
                        lr=1e-3,
                        weight_decay=1e-4,
                        loss_fn=_loss_25_act,
                        config_meta={"uid": uid_b3j, "epochs": epochs, "bsz": bsz, "mode": mode},
                        git_commit=git_commit,
                        resume=resume,
                        heartbeat_cb=heartbeat_cb,
                    )
                    pol_b3j = make_neural_e2e_policy(m_b3j, state_dim=FULL_STATE_DIM, act_dim=act_dim, device=device)
                    cl_b3j = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_b3j) for c in eval_conds}
                    rec_b3j = {
                        "phase": "Exp014-B",
                        "task": task,
                        "paradigm": "B3_joint_25d",
                        "arch": arch,
                        "seed": seed,
                        "unit_id": uid_b3j,
                        "n_params": count_parameters(m_b3j),
                        "train": tr_b3j,
                        "closed_loop": cl_b3j,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec_b3j)
                    completed[uid_b3j] = rec_b3j
                    print(
                        f"[Exp014-B {task}] {uid_b3j}: S0_SR={cl_b3j['S0_nominal']['sr_corrected']*100:.1f}%, "
                        f"S4_180ms_SR={cl_b3j['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
                    )

                # ---- B1: End-to-End Legacy 12D State + Action Supervision Control ----
                uid_b1 = f"exp014b_{task}__B1_e2e_12d__{arch}__s{seed}"
                if not (resume and uid_b1 in completed):
                    set_seed(seed)
                    m_b1 = build_exp014_model(
                        arch, d_in=SENSOR_DIM, d_out=LEGACY_STATE_DIM + act_dim, source_slices=ARM_SOURCE_SLICES
                    ).to(device)

                    def _loss_12_act(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                        return F.mse_loss(p[:, :, :LEGACY_STATE_DIM], y[:, :, :LEGACY_STATE_DIM]) + 4.0 * F.mse_loss(
                            p[:, :, LEGACY_STATE_DIM:], y[:, :, LEGACY_STATE_DIM:]
                        )

                    tr_b1 = train_resumable_unit(
                        model=m_b1,
                        train_ds=tr_ds_12_act,
                        val_ds=va_ds_12_act,
                        ckpt_dir=work_dir / "exp014_b" / uid_b1,
                        device=device,
                        seed=seed,
                        epochs=epochs,
                        batch_size=bsz,
                        lr=1e-3,
                        weight_decay=1e-4,
                        loss_fn=_loss_12_act,
                        config_meta={"uid": uid_b1, "epochs": epochs, "bsz": bsz, "mode": mode},
                        git_commit=git_commit,
                        resume=resume,
                        heartbeat_cb=heartbeat_cb,
                    )
                    pol_b1 = make_neural_e2e_policy(m_b1, state_dim=LEGACY_STATE_DIM, act_dim=act_dim, device=device)
                    cl_b1 = {c.cond_id: rollout_closed_loop_exp014(task, c, te_seeds, pol_b1) for c in eval_conds}
                    rec_b1 = {
                        "phase": "Exp014-B",
                        "task": task,
                        "paradigm": "B1_e2e_12d",
                        "arch": arch,
                        "seed": seed,
                        "unit_id": uid_b1,
                        "n_params": count_parameters(m_b1),
                        "train": tr_b1,
                        "closed_loop": cl_b1,
                        "status": "completed",
                    }
                    append_jsonl(ledger_path, rec_b1)
                    completed[uid_b1] = rec_b1
                    print(
                        f"[Exp014-B {task}] {uid_b1}: S0_SR={cl_b1['S0_nominal']['sr_corrected']*100:.1f}%, "
                        f"S4_180ms_SR={cl_b1['S4_vision_fixed_delay_180ms']['sr_corrected']*100:.1f}%"
                    )

    summary = summarize_exp014_b(completed, eval_cids=eval_cids, mode=mode, wall_min=(time.perf_counter() - t0) / 60.0)
    atomic_write_json(evidence_dir / "summary_exp014_b.json", summary)
    return summary


def summarize_exp014_b(
    completed: dict[str, dict[str, Any]],
    eval_cids: tuple[str, ...],
    mode: str,
    wall_min: float,
) -> dict[str, Any]:
    tasks_out: dict[str, Any] = {}
    for task in ("reach", "push", "grasp"):
        t_recs = [r for r in completed.values() if r.get("task") == task]
        if not t_recs:
            continue
        groups: dict[str, Any] = {}
        keys = sorted({(r["paradigm"], r["arch"]) for r in t_recs})
        for paradigm, arch in keys:
            rs = sorted(
                [r for r in t_recs if r["paradigm"] == paradigm and r["arch"] == arch],
                key=lambda x: int(x["seed"]),
            )
            cond_agg: dict[str, Any] = {}
            for cid in eval_cids:
                if cid not in rs[0]["closed_loop"]:
                    continue
                srs = [float(r["closed_loop"][cid]["sr_corrected"]) for r in rs]
                est25 = [
                    float(r["closed_loop"][cid]["online_state_25d_nrmse"])
                    for r in rs
                    if "online_state_25d_nrmse" in r["closed_loop"][cid]
                ]
                est12 = [
                    float(r["closed_loop"][cid]["online_state_12d_nrmse"])
                    for r in rs
                    if "online_state_12d_nrmse" in r["closed_loop"][cid]
                ]
                entry: dict[str, Any] = {
                    "sr_corrected_mean": float(np.mean(srs)),
                    "sr_corrected_std": float(np.std(srs)),
                    "sr_corrected_per_seed": srs,
                }
                if est25:
                    entry["state_25d_nrmse_mean"] = float(np.mean(est25))
                if est12:
                    entry["state_12d_nrmse_mean"] = float(np.mean(est12))
                if task == "grasp" and "funnel_unconditional" in rs[0]["closed_loop"][cid]:
                    entry["funnel_unconditional_mean"] = {
                        stg: float(np.mean([float(r["closed_loop"][cid]["funnel_unconditional"][stg]) for r in rs]))
                        for stg in ("s1_approach", "s2_align", "s3_close_clamp", "s4_lift", "s5_carry_hold")
                    }
                cond_agg[cid] = entry

            unseen = [c for c in eval_cids if c != "S0_nominal" and c in cond_agg]
            unseen_per_seed = [
                float(np.mean([float(r["closed_loop"][c]["sr_corrected"]) for c in unseen])) for r in rs
            ] if unseen else [0.0]
            groups[f"{paradigm}::{arch}"] = {
                "paradigm": paradigm,
                "arch": arch,
                "n_seeds": len(rs),
                "unseen_sr_corrected_mean": float(np.mean(unseen_per_seed)),
                "unseen_sr_corrected_std": float(np.std(unseen_per_seed)),
                "unseen_sr_corrected_per_seed": unseen_per_seed,
                "by_condition": cond_agg,
            }
        tasks_out[task] = groups

    return {
        "phase": "Exp014-B_State_Estimation_Control_Decoupling",
        "mode": mode,
        "status": "completed",
        "wall_min": float(wall_min),
        "tasks": tasks_out,
    }


__all__ = [
    "EXP014_B_EVAL_COND_IDS",
    "EXP014_B_MODELS",
    "run_exp014_b_decoupled",
    "summarize_exp014_b",
]
