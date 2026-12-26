"""Exp014 unified initial-state manifests, 25D controller state, isolated kinematic Jacobian, and audit scorers.

Leaves `exp013/` completely unmodified while fixing all five review issues:
  1. Dual Reach settle scoring: `sr_legacy` (15 substeps = 30ms) vs `sr_corrected` (150 substeps = 300ms)
     plus overshoot, first arrival time, settle speed, and target-zone re-exit count.
  2. Rich Push physical diagnostics (contact rate, contact timing/position error, push direction error, overpush).
  3. 5-stage Grasp funnel (`approach -> align -> close_clamp -> lift -> carry_hold`) with unconditional &
     conditional transition rates.
  4. Unified pre-generated initial-state manifests shared identically across Oracle, classical filters, and neural models.
  5. Expanded 25D full controller state supervision + `IsolatedKinematicModel` computing `J(q_hat)` strictly
     from estimated joint angles `q_hat` with zero access to live MuJoCo ground-truth state.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from exp013.mujoco_arm_env import (
    ARM_GRASP_WORKCELL_MJCF,
    ARM_WORKCELL_MJCF,
    MuJoCoArmWorkcell,
    task_action_dim,
)
from exp014 import FULL_STATE_DIM

TASK_SEED_OFFSETS: dict[str, int] = {
    "reach": 91000,
    "push": 95000,
    "grasp": 98000,
}

# 25D full controller physical state layout (well-conditioned O(0.1..1.0) coordinates):
#   [0:4]   q (rad)
#   [4:8]   qvel * 0.25 (rad/s scaled)
#   [8:11]  ee_pos (m)
#   [11:14] ee_vel * 0.4 (m/s scaled)
#   [14:17] obj_pos (m)
#   [17:20] obj_vel * 0.4 (m/s scaled)
#   [20:23] goal_pos (m)
#   [23:24] (grip_w - 0.018) * 20.0
#   [24:25] touch_force * 0.3
FULL_STATE_COMPONENT_SLICES: dict[str, tuple[int, int]] = {
    "q": (0, 4),
    "qvel_scaled": (4, 8),
    "ee_pos": (8, 11),
    "ee_vel_scaled": (11, 14),
    "obj_pos": (14, 17),
    "obj_vel_scaled": (17, 20),
    "goal_pos": (20, 23),
    "grip_w_scaled": (23, 24),
    "touch_f_scaled": (24, 25),
}


def build_initial_state_manifest(task: str, split: str, n_episodes: int | None = None) -> list[int]:
    """Return deterministic, disjoint initial-state episode seeds for train/val/test_paired/legacy_exp013_eval."""
    assert task in TASK_SEED_OFFSETS, f"Unknown task: {task}"
    base = TASK_SEED_OFFSETS[task]
    if split == "train":
        n = 220 if n_episodes is None else n_episodes
        return [base + ep * 17 for ep in range(n)]
    if split == "train_ext":
        # Extended independent trajectories for Exp014-E scaling (disjoint from val/test/legacy)
        n = 3520 if n_episodes is None else n_episodes
        return [base + 300000 + ep * 19 for ep in range(n)]
    if split == "val":
        n = 32 if n_episodes is None else n_episodes
        return [base + 50000 + ep * 17 for ep in range(n)]
    if split == "legacy_exp013_eval":
        # Exact 48 closed-loop evaluation seeds used in Exp013 (`eval_base_seed + ep * 29`)
        n = 48 if n_episodes is None else n_episodes
        return [base + 90000 + ep * 29 for ep in range(n)]
    if split == "test_paired":
        # Clean held-out paired evaluation manifest shared identically across Oracle, EKF/ZOH, and all models
        n = 48 if n_episodes is None else n_episodes
        return [base + 160000 + ep * 37 for ep in range(n)]
    raise ValueError(f"Unknown split: {split}")


def extract_full_state_25d(snap: dict[str, np.ndarray]) -> np.ndarray:
    """Pack complete 25D controller-sufficient physical state from a MuJoCo snapshot."""
    vec = np.concatenate(
        [
            np.asarray(snap["q"], dtype=np.float64),
            np.asarray(snap["qvel"], dtype=np.float64) * 0.25,
            np.asarray(snap["ee_pos"], dtype=np.float64),
            np.asarray(snap["ee_vel"], dtype=np.float64) * 0.4,
            np.asarray(snap["obj_pos"], dtype=np.float64),
            np.asarray(snap["obj_vel"], dtype=np.float64) * 0.4,
            np.asarray(snap["goal_pos"], dtype=np.float64),
            (np.asarray(snap["grip_w"], dtype=np.float64).reshape(1) - 0.018) * 20.0,
            np.asarray(snap["touch_force"], dtype=np.float64).reshape(1) * 0.3,
        ],
        axis=0,
    )
    assert vec.shape == (FULL_STATE_DIM,)
    return vec


def unscale_full_state_25d(vec: np.ndarray) -> dict[str, np.ndarray]:
    """Unpack scaled 25D state vector back into physical SI units for controller/diagnostics."""
    v = np.asarray(vec, dtype=np.float64).reshape(FULL_STATE_DIM)
    return {
        "q": v[0:4].copy(),
        "qvel": v[4:8] / 0.25,
        "ee_pos": v[8:11].copy(),
        "ee_vel": v[11:14] / 0.4,
        "obj_pos": v[14:17].copy(),
        "obj_vel": v[17:20] / 0.4,
        "goal_pos": v[20:23].copy(),
        "grip_w": np.array([v[23] / 20.0 + 0.018], dtype=np.float64),
        "touch_force": np.array([max(0.0, v[24] / 0.3)], dtype=np.float64),
    }


def legacy_12d_from_full_25d(vec_25d: np.ndarray) -> np.ndarray:
    """Slice exact legacy 12D `[ee_pos, ee_vel*0.4, obj_pos, goal_pos]` from 25D state."""
    return np.concatenate([vec_25d[..., 8:17], vec_25d[..., 20:23]], axis=-1)


class IsolatedKinematicModel:
    """Strictly isolated robot kinematic model & deterministic controller.

    Maintains its own private `MjModel`/`MjData` used ONLY for forward kinematics `f_FK(q_hat)`
    and analytical site Jacobian `J(q_hat)`. Never accesses or holds a reference to any live
    simulation environment, making ground-truth state leakage structurally impossible.
    """

    def __init__(self, task: str) -> None:
        import mujoco

        assert task in ("reach", "push", "grasp")
        self.mujoco = mujoco
        self.task = task
        xml = ARM_GRASP_WORKCELL_MJCF if task == "grasp" else ARM_WORKCELL_MJCF
        self._kin_model = mujoco.MjModel.from_xml_string(xml)
        self._kin_data = mujoco.MjData(self._kin_model)
        self._ee_site_id = mujoco.mj_name2id(self._kin_model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.q_lo = self._kin_model.jnt_range[:4, 0].copy()
        self.q_hi = self._kin_model.jnt_range[:4, 1].copy()
        self.act_dim = task_action_dim(task)

    def fk_and_jacobian(self, q_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(ee_pos_fk, J_arm[3, 4])` strictly from estimated 4-DOF joint angles `q_hat`."""
        q_clean = np.clip(np.nan_to_num(np.asarray(q_hat, dtype=np.float64), nan=0.0), self.q_lo, self.q_hi)
        self._kin_data.qpos[:] = 0.0
        self._kin_data.qpos[:4] = q_clean
        self.mujoco.mj_kinematics(self._kin_model, self._kin_data)
        self.mujoco.mj_comPos(self._kin_model, self._kin_data)
        ee_fk = self._kin_data.site_xpos[self._ee_site_id].copy()
        jacp = np.zeros((3, self._kin_model.nv), dtype=np.float64)
        self.mujoco.mj_jacSite(self._kin_model, self._kin_data, jacp, None, self._ee_site_id)
        return ee_fk, jacp[:, :4].copy()

    def control_from_estimated_state(
        self,
        s_hat_25d: np.ndarray,
        use_fk_for_ee: bool = False,
    ) -> np.ndarray:
        """Compute deterministic DLS-IK action strictly from estimated 25D state + `J(q_hat)`."""
        st = unscale_full_state_25d(np.nan_to_num(s_hat_25d, nan=0.0))
        q = np.clip(st["q"], self.q_lo, self.q_hi)
        ee_fk, jac = self.fk_and_jacobian(q)
        ee = ee_fk if use_fk_for_ee else st["ee_pos"]

        if self.task == "grasp":
            cube = st["obj_pos"]
            goal = st["goal_pos"]
            grip_w = float(st["grip_w"][0])
            touch_f = float(st["touch_force"][0])

            xy_err = float(np.linalg.norm(ee[:2] - cube[:2]))
            z_err = abs(float(ee[2] - (cube[2] + 0.002)))

            if cube[2] > 0.028 or (xy_err < 0.018 and z_err < 0.018 and grip_w < 0.019 and touch_f > 1.2):
                des_ee = goal
                grip_act = -1.0
            elif xy_err < 0.014 and z_err < 0.014:
                des_ee = np.array([cube[0], cube[1], cube[2] + 0.002], dtype=np.float64)
                grip_act = -1.0
            elif xy_err < 0.022:
                des_ee = np.array([cube[0], cube[1], cube[2] + 0.002], dtype=np.float64)
                grip_act = 1.0
            else:
                des_ee = np.array([cube[0], cube[1], max(0.085, cube[2] + 0.065)], dtype=np.float64)
                grip_act = 1.0

            j4 = np.zeros((4, 4), dtype=np.float64)
            j4[:3, :] = jac
            j4[3, :] = [0.0, 1.0, 1.0, 1.0]
            v3 = np.clip(6.0 * (des_ee - ee), -0.50, 0.50)
            vpitch = float(np.clip(-4.0 * (q[1] + q[2] + q[3]), -1.2, 1.2))
            v4 = np.array([v3[0], v3[1], v3[2], vpitch], dtype=np.float64)
            dq = j4.T @ np.linalg.solve(j4 @ j4.T + (0.025**2) * np.eye(4, dtype=np.float64), v4)
            act_arm = np.clip(dq * 0.02 / 0.04, -1.0, 1.0)
            return np.concatenate([act_arm, np.array([grip_act], dtype=np.float64)]).astype(np.float64)

        if self.task == "reach":
            des_ee = st["goal_pos"]
            kp_task = 5.5
            max_v = 0.55
            q_nom = np.array([0.0, -0.90, 1.45, -0.55], dtype=np.float64)
        else:
            puck = st["obj_pos"]
            goal = st["goal_pos"]
            to_goal = goal[:2] - puck[:2]
            dist_pg = float(np.linalg.norm(to_goal))
            dir_xy = to_goal / max(dist_pg, 1e-5)

            pre_xy = puck[:2] - 0.052 * dir_xy
            along = float((ee[:2] - puck[:2]) @ dir_xy)
            lat_err = abs(float((ee[0] - puck[0]) * (-dir_xy[1]) + (ee[1] - puck[1]) * dir_xy[0]))

            if dist_pg < 0.015:
                des_ee = np.array([ee[0], ee[1], 0.045], dtype=np.float64)
            elif (-0.075 <= along <= 0.015) and lat_err < 0.028 and ee[2] < 0.045:
                lead_xy = puck[:2] + min(0.040, dist_pg) * dir_xy
                des_ee = np.array([lead_xy[0], lead_xy[1], 0.022], dtype=np.float64)
            elif float(np.linalg.norm(ee[:2] - pre_xy)) < 0.024:
                des_ee = np.array([pre_xy[0], pre_xy[1], 0.022], dtype=np.float64)
            else:
                des_ee = np.array([pre_xy[0], pre_xy[1], 0.095], dtype=np.float64)
            kp_task = 6.0
            max_v = 0.50
            q_nom = np.array([0.0, -0.95, 1.55, -0.60], dtype=np.float64)

        v_cart = np.clip(kp_task * (des_ee - ee), -max_v, max_v)
        jjt = jac @ jac.T + (0.03**2) * np.eye(3, dtype=np.float64)
        dq = jac.T @ np.linalg.solve(jjt, v_cart)
        null_proj = np.eye(4) - jac.T @ np.linalg.solve(jjt, jac)
        dq = dq + 0.35 * (null_proj @ (q_nom - q))
        return np.clip(dq * 0.02 / 0.04, -1.0, 1.0).astype(np.float64)


def score_episode_detailed(
    task: str,
    history_snaps: list[dict[str, np.ndarray]],
    dt_sim: float = 0.002,
) -> dict[str, Any]:
    """Audit-grade physical trajectory scorer reporting both `sr_legacy` and `sr_corrected` (300ms)."""
    n_snaps = len(history_snaps)
    assert n_snaps >= 2
    n_settle_300ms = min(150, n_snaps)  # 150 * 0.002s = 0.300s full physical settle window
    last = history_snaps[-1]

    if task == "reach":
        goal = last["goal_pos"]
        ee0 = history_snaps[0]["ee_pos"]
        axis = goal - ee0
        axis_norm = float(np.linalg.norm(axis))
        u_axis = axis / max(axis_norm, 1e-8)

        dists = np.array([float(np.linalg.norm(s["ee_pos"] - goal)) for s in history_snaps], dtype=np.float64)
        speeds = np.array([float(np.linalg.norm(s["ee_vel"])) for s in history_snaps], dtype=np.float64)

        # Legacy Exp013 window: final 15 substeps (0.030s)
        legacy_err = float(np.mean(dists[-15:]))
        final_spd = float(speeds[-1])
        sr_legacy = bool(legacy_err < 0.028 and final_spd < 0.15)

        # Corrected 300ms settle window: final 150 substeps (0.300s)
        tail_dists = dists[-n_settle_300ms:]
        tail_speeds = speeds[-n_settle_300ms:]
        corr_err = float(np.mean(tail_dists))
        settle_spd = float(np.mean(tail_speeds))
        sr_corrected = bool(corr_err < 0.028 and final_spd < 0.15)
        sr_strict_300ms = bool(float(np.max(tail_dists)) < 0.028 and float(np.max(tail_speeds)) < 0.15)

        arrived_idxs = np.where(dists < 0.028)[0]
        arrived_ever = len(arrived_idxs) > 0
        first_arrival_s = float(arrived_idxs[0] * dt_sim) if arrived_ever else -1.0

        # Maximum overshoot beyond goal plane along initial-to-goal direction
        proj_past_goal = [float(np.dot(s["ee_pos"] - goal, u_axis)) for s in history_snaps]
        max_overshoot_m = float(max(0.0, max(proj_past_goal)))

        # Re-exit count with 4mm hysteresis band (enter < 0.028m, exit > 0.032m)
        in_zone = False
        reexit_count = 0
        for d in dists:
            if not in_zone and d < 0.028:
                in_zone = True
            elif in_zone and d > 0.032:
                in_zone = False
                reexit_count += 1

        return {
            "sr_legacy": sr_legacy,
            "sr_corrected": sr_corrected,
            "sr_strict_300ms": sr_strict_300ms,
            "final_err_m": float(dists[-1]),
            "legacy_30ms_err_m": legacy_err,
            "settle_300ms_err_m": corr_err,
            "arrived_ever": arrived_ever,
            "first_arrival_time_s": first_arrival_s,
            "max_overshoot_m": max_overshoot_m,
            "settle_speed_mps": settle_spd,
            "final_speed_mps": final_spd,
            "reexit_count": int(reexit_count),
        }

    if task == "push":
        puck0 = history_snaps[0]["obj_pos"][:2].copy()
        goal_xy = last["goal_pos"][:2].copy()
        des_vec = goal_xy - puck0
        des_dist = float(np.linalg.norm(des_vec))
        dir_xy = des_vec / max(des_dist, 1e-8)
        ideal_contact_xy = puck0 - 0.034 * dir_xy

        puck_errs = np.array(
            [float(np.linalg.norm(s["obj_pos"][:2] - goal_xy)) for s in history_snaps],
            dtype=np.float64,
        )
        puck_spds = np.array(
            [float(np.linalg.norm(s["obj_vel"][:2])) for s in history_snaps],
            dtype=np.float64,
        )
        puck_disps = np.array(
            [float(np.linalg.norm(s["obj_pos"][:2] - puck0)) for s in history_snaps],
            dtype=np.float64,
        )

        final_err = float(puck_errs[-1])
        final_spd = float(puck_spds[-1])
        sr_legacy = bool(final_err < 0.038 and final_spd < 0.12)

        tail_puck_err = float(np.mean(puck_errs[-n_settle_300ms:]))
        tail_puck_spd = float(np.mean(puck_spds[-n_settle_300ms:]))
        sr_corrected = bool(tail_puck_err < 0.038 and final_spd < 0.12)

        # Contact detection: puck moved > 2mm OR contact force > 0.25N near puck
        contact_idx = -1
        for i, s in enumerate(history_snaps):
            cf = float(np.linalg.norm(s["contact_force"]))
            ee_puck = float(np.linalg.norm(s["ee_pos"][:2] - s["obj_pos"][:2]))
            if puck_disps[i] > 0.002 or (cf > 0.25 and ee_puck < 0.065):
                contact_idx = i
                break

        contacted = contact_idx >= 0
        first_contact_s = float(contact_idx * dt_sim) if contacted else -1.0
        contact_pos_err = (
            float(np.linalg.norm(history_snaps[contact_idx]["ee_pos"][:2] - ideal_contact_xy))
            if contacted
            else float(np.min([np.linalg.norm(s["ee_pos"][:2] - ideal_contact_xy) for s in history_snaps]))
        )

        actual_vec = last["obj_pos"][:2] - puck0
        actual_dist = float(np.linalg.norm(actual_vec))
        if actual_dist > 0.003:
            cos_ang = float(np.clip(np.dot(actual_vec / actual_dist, dir_xy), -1.0, 1.0))
            push_dir_err_deg = float(math.degrees(math.acos(cos_ang)))
        else:
            push_dir_err_deg = 180.0

        overpush_dist = float(np.dot(last["obj_pos"][:2] - goal_xy, dir_xy))
        overpush = bool(overpush_dist > 0.038)

        return {
            "sr_legacy": sr_legacy,
            "sr_corrected": sr_corrected,
            "contacted": contacted,
            "first_contact_time_s": first_contact_s,
            "contact_pos_err_m": contact_pos_err,
            "push_dir_err_deg": push_dir_err_deg,
            "final_err_m": final_err,
            "settle_300ms_err_m": tail_puck_err,
            "final_speed_mps": final_spd,
            "settle_speed_mps": tail_puck_spd,
            "overpush": overpush,
        }

    # ArmGrasp3D: 5-stage physical manipulation funnel
    assert task == "grasp"
    goal = last["goal_pos"]
    cube_zs = np.array([float(s["obj_pos"][2]) for s in history_snaps], dtype=np.float64)
    goal_errs = np.array([float(np.linalg.norm(s["obj_pos"] - goal)) for s in history_snaps], dtype=np.float64)

    sr_legacy = bool(cube_zs[-1] > 0.085 and goal_errs[-1] < 0.038)
    tail_z = float(np.mean(cube_zs[-n_settle_300ms:]))
    tail_err = float(np.mean(goal_errs[-n_settle_300ms:]))
    sr_corrected = bool(tail_z > 0.085 and tail_err < 0.038)

    raw_approach = False
    raw_align = False
    raw_clamp = False
    raw_lift = bool(np.max(cube_zs) > 0.055)

    min_ee_cube_3d = float("inf")
    max_touch_f = 0.0
    for s in history_snaps:
        ee = s["ee_pos"]
        cube = s["obj_pos"]
        gw = float(s["grip_w"][0])
        tf = float(s["touch_force"][0])
        max_touch_f = max(max_touch_f, tf)
        d3 = float(np.linalg.norm(ee - cube))
        min_ee_cube_3d = min(min_ee_cube_3d, d3)
        xy_e = float(np.linalg.norm(ee[:2] - cube[:2]))
        z_e = abs(float(ee[2] - (cube[2] + 0.002)))

        if d3 < 0.045:
            raw_approach = True
        if xy_e < 0.020 and z_e < 0.020:
            raw_align = True
        if xy_e < 0.026 and gw < 0.022 and tf > 0.8:
            raw_clamp = True

    s1_approach = raw_approach
    s2_align = s1_approach and raw_align
    s3_close_clamp = s2_align and raw_clamp
    s4_lift = s3_close_clamp and raw_lift
    s5_carry_hold = s4_lift and sr_corrected

    return {
        "sr_legacy": sr_legacy,
        "sr_corrected": sr_corrected,
        "final_err_m": float(goal_errs[-1]),
        "settle_300ms_err_m": tail_err,
        "max_cube_z_m": float(np.max(cube_zs)),
        "min_ee_cube_dist_m": min_ee_cube_3d,
        "max_touch_force_n": max_touch_f,
        "s1_approach": bool(s1_approach),
        "s2_align": bool(s2_align),
        "s3_close_clamp": bool(s3_close_clamp),
        "s4_lift": bool(s4_lift),
        "s5_carry_hold": bool(s5_carry_hold),
    }


def aggregate_episode_scores(task: str, ep_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-episode audit metrics into cohort summary rates & conditional Grasp funnel."""
    n = max(len(ep_scores), 1)
    sr_leg = float(np.mean([float(x["sr_legacy"]) for x in ep_scores]))
    sr_cor = float(np.mean([float(x["sr_corrected"]) for x in ep_scores]))
    out: dict[str, Any] = {
        "n_episodes": len(ep_scores),
        "sr_legacy": sr_leg,
        "sr_corrected": sr_cor,
        "sr_delta_corrected_minus_legacy": float(sr_cor - sr_leg),
        "mean_final_err_m": float(np.mean([float(x["final_err_m"]) for x in ep_scores])),
        "mean_settle_300ms_err_m": float(np.mean([float(x["settle_300ms_err_m"]) for x in ep_scores])),
    }

    if task == "reach":
        arr = [float(x["first_arrival_time_s"]) for x in ep_scores if x["arrived_ever"]]
        out.update(
            {
                "sr_strict_300ms": float(np.mean([float(x["sr_strict_300ms"]) for x in ep_scores])),
                "arrived_ever_rate": float(np.mean([float(x["arrived_ever"]) for x in ep_scores])),
                "mean_first_arrival_time_s": float(np.mean(arr)) if arr else -1.0,
                "mean_max_overshoot_m": float(np.mean([float(x["max_overshoot_m"]) for x in ep_scores])),
                "mean_settle_speed_mps": float(np.mean([float(x["settle_speed_mps"]) for x in ep_scores])),
                "mean_reexit_count": float(np.mean([float(x["reexit_count"]) for x in ep_scores])),
                "reexit_episode_rate": float(np.mean([float(x["reexit_count"] > 0) for x in ep_scores])),
            }
        )
    elif task == "push":
        cts = [float(x["first_contact_time_s"]) for x in ep_scores if x["contacted"]]
        dirs = [float(x["push_dir_err_deg"]) for x in ep_scores if x["contacted"]]
        out.update(
            {
                "contact_rate": float(np.mean([float(x["contacted"]) for x in ep_scores])),
                "mean_first_contact_time_s": float(np.mean(cts)) if cts else -1.0,
                "mean_contact_pos_err_m": float(np.mean([float(x["contact_pos_err_m"]) for x in ep_scores])),
                "mean_push_dir_err_deg_given_contact": float(np.mean(dirs)) if dirs else 180.0,
                "mean_final_speed_mps": float(np.mean([float(x["final_speed_mps"]) for x in ep_scores])),
                "overpush_rate": float(np.mean([float(x["overpush"]) for x in ep_scores])),
            }
        )
    elif task == "grasp":
        c1 = sum(int(x["s1_approach"]) for x in ep_scores)
        c2 = sum(int(x["s2_align"]) for x in ep_scores)
        c3 = sum(int(x["s3_close_clamp"]) for x in ep_scores)
        c4 = sum(int(x["s4_lift"]) for x in ep_scores)
        c5 = sum(int(x["s5_carry_hold"]) for x in ep_scores)
        out.update(
            {
                "funnel_unconditional": {
                    "s1_approach": float(c1 / n),
                    "s2_align": float(c2 / n),
                    "s3_close_clamp": float(c3 / n),
                    "s4_lift": float(c4 / n),
                    "s5_carry_hold": float(c5 / n),
                },
                "funnel_conditional": {
                    "s1_approach": float(c1 / n),
                    "s2_given_s1": float(c2 / c1) if c1 > 0 else 0.0,
                    "s3_given_s2": float(c3 / c2) if c2 > 0 else 0.0,
                    "s4_given_s3": float(c4 / c3) if c3 > 0 else 0.0,
                    "s5_given_s4": float(c5 / c4) if c4 > 0 else 0.0,
                },
                "mean_max_cube_z_m": float(np.mean([float(x["max_cube_z_m"]) for x in ep_scores])),
                "mean_min_ee_cube_dist_m": float(np.mean([float(x["min_ee_cube_dist_m"]) for x in ep_scores])),
            }
        )
    return out


__all__ = [
    "FULL_STATE_COMPONENT_SLICES",
    "IsolatedKinematicModel",
    "MuJoCoArmWorkcell",
    "TASK_SEED_OFFSETS",
    "aggregate_episode_scores",
    "build_initial_state_manifest",
    "extract_full_state_25d",
    "legacy_12d_from_full_25d",
    "score_episode_detailed",
    "unscale_full_state_25d",
]
