"""Credibility-hardened MuJoCo Arm environment wrapper, disjoint splits, causal sensor queue, and scorers.

Wraps `MuJoCoArmWorkcell` from `exp013.mujoco_arm_env` without modifying `exp013/` and resolves
all pre-training credibility items:
  1. Unified pairwise-disjoint initial-state seed manifests for `train`, `val_select`, `test_sealed`,
     and `legacy_exp013_eval`, with a runtime Phase 1 seal lock forbidding `test_sealed` access.
  2. Dual Reach scorer reporting both `sr_legacy` (`[-15:]` = 30ms at 500Hz) and `sr_corrected`
     (`[-150:]` = full 300ms at 500Hz `dt_sim=0.002s`), plus overshoot, first-arrival time, re-exit count.
  3. Push diagnostics: `sr_legacy`, `sr_corrected` (300ms), contact rate, contact error, push direction
     error, and overpush.
  4. Grasp 6-stage sequential funnel: `s1_approach`, `s2_align`, `s3_close`, `s4_lift`, `s5_carry`,
     `s6_hold_300ms` (reporting both unconditional and conditional stage transition rates).
  5. Complete 25D state target supervision and 6-group component-wise RMSE/NRMSE breakdown:
     `joint`, `ee`, `object`, `relative_ee_to_obj_and_goal`, `contact_and_touch`, and `gripper`.
  6. Single-variable causal async sensor simulator `Exp015SensorQueue` tracking `(t_capture, t_arrival,
     source_id, payload)` in `float64` with a rare-source truncation guard (`>108` events), orthogonal
     perturbations `S0`..`S9`, and pure vision fixed-delay scan (`10..400ms`).
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from exp013.mujoco_arm_env import MuJoCoArmWorkcell
from exp015.contracts import (
    ARM_WINDOW_S,
    FULL_STATE_COMPONENT_SLICES,
    FULL_STATE_DIM,
    LEGACY_12D_IN_FULL25_INDICES,
    SENSOR_DIM,
    forward_exp015_model,
    task_model_out_dim,
)

VALID_TASKS: tuple[str, ...] = ("reach", "push", "grasp")
VALID_SPLITS: tuple[str, ...] = ("train", "val_select", "test_sealed", "legacy_exp013_eval")

_LEGACY_TASK_OFFSETS: dict[str, int] = {"reach": 91000, "push": 95000, "grasp": 98000}
_TASK_IDS: dict[str, int] = {"reach": 1, "push": 2, "grasp": 3}
_SPLIT_BASES: dict[str, tuple[int, int]] = {
    "train": (1_000_000, 37),
    "val_select": (2_000_000, 41),
    "test_sealed": (3_000_000, 43),
}

_PHASE1_SEAL_LOCKED = False
_SEALED_TEST_ACCESS_COUNT = 0

_SIM_EXECUTOR: ThreadPoolExecutor | None = None
_SIM_EXECUTOR_WORKERS: int = 0


def get_default_sim_workers() -> int:
    """Default thread pool width for GIL-releasing MuJoCo C++ stepping & per-episode sensor queues."""
    env_ov = os.environ.get("EXP015_SIM_WORKERS")
    if env_ov is not None:
        return max(1, int(env_ov))
    return min(12, max(1, os.cpu_count() or 4))


def _get_sim_executor(n_workers: int) -> ThreadPoolExecutor:
    global _SIM_EXECUTOR, _SIM_EXECUTOR_WORKERS
    if _SIM_EXECUTOR is None or _SIM_EXECUTOR_WORKERS != n_workers:
        if _SIM_EXECUTOR is not None:
            _SIM_EXECUTOR.shutdown(wait=False)
        _SIM_EXECUTOR = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="exp015_sim")
        _SIM_EXECUTOR_WORKERS = n_workers
    return _SIM_EXECUTOR


def _partition_episode_chunks(n_episodes: int, n_workers: int) -> list[tuple[int, int]]:
    if n_episodes <= 0:
        return []
    eff = min(max(1, n_workers), n_episodes)
    base, rem = divmod(n_episodes, eff)
    chunks: list[tuple[int, int]] = []
    cur = 0
    for i in range(eff):
        nxt = cur + base + (1 if i < rem else 0)
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


def set_phase1_test_seal(locked: bool) -> None:
    """Lock or unlock runtime access to `test_sealed` during Phase 1 screening & model selection."""
    global _PHASE1_SEAL_LOCKED
    _PHASE1_SEAL_LOCKED = bool(locked)


def is_phase1_test_sealed() -> bool:
    return _PHASE1_SEAL_LOCKED


def get_sealed_test_access_count() -> int:
    return _SEALED_TEST_ACCESS_COUNT


def reset_sealed_test_access_count() -> None:
    global _SEALED_TEST_ACCESS_COUNT
    _SEALED_TEST_ACCESS_COUNT = 0


def get_initial_state_seeds(task: str, split: str, n_episodes: int) -> list[int]:
    """Return deterministic, pairwise-disjoint initial-state seeds for `task` and `split`."""
    global _SEALED_TEST_ACCESS_COUNT
    if task not in VALID_TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {VALID_TASKS}")
    if split not in VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {VALID_SPLITS}")
    if n_episodes < 0 or n_episodes > 20_000:
        raise ValueError(f"n_episodes={n_episodes} out of range [0, 20000]")

    if split == "test_sealed":
        if _PHASE1_SEAL_LOCKED:
            raise PermissionError(
                "CRITICAL AUDIT VIOLATION: accessing 'test_sealed' is strictly forbidden during Phase 1 selection!"
            )
        _SEALED_TEST_ACCESS_COUNT += 1

    if split == "legacy_exp013_eval":
        base = _LEGACY_TASK_OFFSETS[task] + 90_000
        return [base + ep * 29 for ep in range(n_episodes)]

    base_offset, stride = _SPLIT_BASES[split]
    task_prefix = _TASK_IDS[task] * 10_000_000
    return [task_prefix + base_offset + ep * stride for ep in range(n_episodes)]


def verify_split_disjointness(n_episodes: int = 512) -> dict[str, Any]:
    """Verify zero seed overlap across `train`, `val_select`, `test_sealed`, and `legacy_exp013_eval`."""
    global _SEALED_TEST_ACCESS_COUNT
    prev_lock = _PHASE1_SEAL_LOCKED
    prev_cnt = _SEALED_TEST_ACCESS_COUNT
    try:
        set_phase1_test_seal(False)
        per_task: dict[str, Any] = {}
        all_sets: list[set[int]] = []
        for task in VALID_TASKS:
            sets = {sp: set(get_initial_state_seeds(task, sp, n_episodes)) for sp in VALID_SPLITS}
            overlaps = {}
            sp_list = list(VALID_SPLITS)
            for i in range(len(sp_list)):
                for j in range(i + 1, len(sp_list)):
                    inter = sets[sp_list[i]] & sets[sp_list[j]]
                    overlaps[f"{sp_list[i]}__vs__{sp_list[j]}"] = len(inter)
                    if inter:
                        raise AssertionError(
                            f"Seed collision in {task} between {sp_list[i]} and {sp_list[j]}: {sorted(inter)[:5]}"
                        )
            per_task[task] = {"counts": {k: len(v) for k, v in sets.items()}, "overlaps": overlaps}
            all_sets.extend(sets.values())

        union_total = len(set().union(*all_sets))
        expected_total = len(VALID_TASKS) * len(VALID_SPLITS) * n_episodes
        if union_total != expected_total:
            raise AssertionError(f"Cross-task seed collision detected: {union_total} != {expected_total}")
        return {"disjoint": True, "n_episodes_checked": n_episodes, "per_task": per_task}
    finally:
        set_phase1_test_seal(prev_lock)
        _SEALED_TEST_ACCESS_COUNT = prev_cnt


def extract_full_state_25d(snap: dict[str, np.ndarray]) -> np.ndarray:
    """Extract normalized 25D full physical state target from a MuJoCo snapshot dictionary.

    Layout (`FULL_STATE_DIM = 25`):
      `[q(4), qvel*0.25(4), ee_pos(3), ee_vel*0.4(3), obj_pos(3), obj_vel*0.4(3),
        goal_pos(3), (grip_w-0.018)*20(1), touch_force*0.3(1)]`
    """
    out = np.empty(FULL_STATE_DIM, dtype=np.float64)
    out[0:4] = np.asarray(snap["q"], dtype=np.float64).reshape(4)
    out[4:8] = np.asarray(snap["qvel"], dtype=np.float64).reshape(4) * 0.25
    out[8:11] = np.asarray(snap["ee_pos"], dtype=np.float64).reshape(3)
    out[11:14] = np.asarray(snap["ee_vel"], dtype=np.float64).reshape(3) * 0.4
    out[14:17] = np.asarray(snap["obj_pos"], dtype=np.float64).reshape(3)
    out[17:20] = np.asarray(snap["obj_vel"], dtype=np.float64).reshape(3) * 0.4
    out[20:23] = np.asarray(snap["goal_pos"], dtype=np.float64).reshape(3)
    out[23] = (float(np.asarray(snap["grip_w"]).reshape(-1)[0]) - 0.018) * 20.0
    out[24] = float(np.asarray(snap["touch_force"]).reshape(-1)[0]) * 0.3
    return out


class Exp015ArmWorkcell:
    """Non-invasive wrapper around `exp013.mujoco_arm_env.MuJoCoArmWorkcell`."""

    def __init__(self, task: str) -> None:
        self._env = MuJoCoArmWorkcell(task)
        self.task = task
        self.dt_sim = self._env.dt_sim
        self.substeps = self._env.substeps
        self.dt_ctrl = self._env.dt_ctrl
        self.n_ctrl_steps = self._env.n_ctrl_steps
        self.act_dim = self._env.act_dim
        self._jacp_buf = np.zeros((3, self._env.model.nv), dtype=np.float64)

    def reset_episode(self, ep_seed: int) -> dict[str, np.ndarray]:
        self._env.goal_pos = np.zeros(3, dtype=np.float64)
        snap = self._env.reset_episode(ep_seed)
        snap["full_state_25d"] = extract_full_state_25d(snap)
        return snap

    def read_physical_snapshot(
        self,
        include_full_state: bool = True,
        include_jacp_arm: bool = True,
        need_ee_vel: bool = True,
    ) -> dict[str, np.ndarray]:
        """Fast physical snapshot reader avoiding unused `mj_jacSite` & 25D allocations on intermediate substeps."""
        env = self._env
        data = env.data
        q = data.qpos[:4].copy()
        qvel = data.qvel[:4].copy()
        ee_pos = data.site_xpos[env.ee_site_id].copy()

        if need_ee_vel or include_full_state or include_jacp_arm:
            jacp = self._jacp_buf
            jacp.fill(0.0)
            env.mujoco.mj_jacSite(env.model, data, jacp, None, env.ee_site_id)
            ee_vel = jacp[:, :4] @ qvel
        else:
            jacp = self._jacp_buf
            ee_vel = np.zeros(3, dtype=np.float64)

        if env.task == "reach":
            obj_pos = env.goal_pos.copy()
            obj_vel = np.zeros(3, dtype=np.float64)
            grip_w = 0.018
            grip_vel = 0.0
            touch_f = 0.0
        elif env.task == "push":
            obj_pos = data.site_xpos[env.obj_site_id].copy()
            obj_vel = np.array([data.qvel[4], data.qvel[5], 0.0], dtype=np.float64)
            grip_w = 0.018
            grip_vel = 0.0
            touch_f = 0.0
        else:
            obj_pos = data.site_xpos[env.obj_site_id].copy()
            obj_vel = data.qvel[6:9].copy()
            grip_w = 0.5 * float(data.qpos[4] + data.qpos[5])
            grip_vel = 0.5 * float(data.qvel[4] + data.qvel[5])
            touch_f = 0.5 * (float(data.sensordata[0]) + float(data.sensordata[1]))

        snap: dict[str, np.ndarray] = {
            "q": q,
            "qvel": qvel,
            "ctrl_arm": data.ctrl[:4].copy(),
            "ee_pos": ee_pos,
            "ee_vel": ee_vel,
            "obj_pos": obj_pos,
            "obj_vel": obj_vel,
            "goal_pos": env.goal_pos.copy(),
            "contact_force": data.cfrc_ext[env.ee_body_id, 3:6].copy(),
            "grip_w": np.array([grip_w], dtype=np.float64),
            "grip_vel": np.array([grip_vel], dtype=np.float64),
            "touch_force": np.array([touch_f], dtype=np.float64),
        }
        if include_jacp_arm:
            snap["jacp_arm"] = jacp[:, :4].copy()
        if include_full_state:
            out25 = np.empty(FULL_STATE_DIM, dtype=np.float64)
            out25[0:4] = q
            out25[4:8] = qvel * 0.25
            out25[8:11] = ee_pos
            out25[11:14] = ee_vel * 0.4
            out25[14:17] = obj_pos
            out25[17:20] = obj_vel * 0.4
            out25[20:23] = snap["goal_pos"]
            out25[23] = (grip_w - 0.018) * 20.0
            out25[24] = touch_f * 0.3
            snap["full_state_25d"] = out25
        return snap

    def expert_action_delta_q(self, snap: dict[str, np.ndarray]) -> np.ndarray:
        return self._env.expert_action_delta_q(snap)

    def apply_action_to_ctrl(self, action_norm: np.ndarray) -> np.ndarray:
        return self._env.apply_action_to_ctrl(action_norm)

    def step_substep(
        self,
        include_full_state: bool = True,
        include_jacp_arm: bool = True,
        need_ee_vel: bool = True,
    ) -> dict[str, np.ndarray]:
        self._env.mujoco.mj_step(self._env.model, self._env.data)
        return self.read_physical_snapshot(
            include_full_state=include_full_state,
            include_jacp_arm=include_jacp_arm,
            need_ee_vel=need_ee_vel,
        )

    def score_episode(self, history_snaps: list[dict[str, np.ndarray]]) -> dict[str, Any]:
        return score_task_episode(self.task, history_snaps, dt_sim=self.dt_sim)


# ---------------------------------------------------------------------------
# Dual & Diagnostic Task Scorers (Reach / Push / Grasp 6-Stage Funnel)
# ---------------------------------------------------------------------------

def score_reach_episode(
    history_snaps: list[dict[str, np.ndarray]],
    dt_sim: float = 0.002,
) -> dict[str, Any]:
    """Dual Reach scorer (`sr_legacy` 30ms vs `sr_corrected` full 300ms) + kinematic diagnostics."""
    if not history_snaps:
        raise ValueError("history_snaps must be non-empty")

    n_300ms = max(1, int(round(0.30 / dt_sim)))  # 150 substeps at 500 Hz
    ee_all = np.stack([np.asarray(s["ee_pos"], dtype=np.float64) for s in history_snaps], axis=0)
    goal = np.asarray(history_snaps[-1]["goal_pos"], dtype=np.float64)
    dists = np.linalg.norm(ee_all - goal[None, :], axis=-1)
    final_speed = float(np.linalg.norm(np.asarray(history_snaps[-1]["ee_vel"], dtype=np.float64)))

    settle_err_legacy = float(np.mean(dists[-15:]))
    sr_legacy = bool(settle_err_legacy < 0.028 and final_speed < 0.15)

    has_full_300ms = len(dists) >= n_300ms
    tail_300ms = dists[-n_300ms:] if has_full_300ms else dists
    settle_err_300ms = float(np.mean(tail_300ms))
    sr_corrected = bool(has_full_300ms and settle_err_300ms < 0.028 and final_speed < 0.15)
    sr_strict_hold_300ms = bool(has_full_300ms and float(np.max(tail_300ms)) < 0.028 and final_speed < 0.15)

    # Overshoot along initial approach vector (goal - ee_0)
    approach_vec = goal - ee_all[0]
    approach_norm = float(np.linalg.norm(approach_vec))
    if approach_norm > 1e-8:
        u_axis = approach_vec / approach_norm
        proj_past_goal = (ee_all - goal[None, :]) @ u_axis
        overshoot_m = float(max(0.0, float(np.max(proj_past_goal))))
    else:
        overshoot_m = 0.0

    in_zone = dists < 0.028
    arrived_indices = np.where(in_zone)[0]
    arrived = len(arrived_indices) > 0
    first_arrival_time_s = float(arrived_indices[0] * dt_sim) if arrived else None
    re_exit_count = int(np.sum(in_zone[:-1] & (~in_zone[1:]))) if len(in_zone) >= 2 else 0

    return {
        "sr_legacy": sr_legacy,
        "sr_corrected": sr_corrected,
        "sr_strict_hold_300ms": sr_strict_hold_300ms,
        "final_err_m": float(dists[-1]),
        "settle_err_30ms_m": settle_err_legacy,
        "settle_err_300ms_m": settle_err_300ms,
        "final_speed_mps": final_speed,
        "overshoot_m": overshoot_m,
        "arrived": arrived,
        "first_arrival_time_s": first_arrival_time_s,
        "re_exit_count": re_exit_count,
    }


def score_push_episode(
    history_snaps: list[dict[str, np.ndarray]],
    dt_sim: float = 0.002,
) -> dict[str, Any]:
    """Dual Push scorer (`sr_legacy` vs `sr_corrected` 300ms) + contact, direction, and overpush metrics."""
    if not history_snaps:
        raise ValueError("history_snaps must be non-empty")

    n_300ms = max(1, int(round(0.30 / dt_sim)))
    ee_all = np.stack([np.asarray(s["ee_pos"], dtype=np.float64) for s in history_snaps], axis=0)
    obj_all = np.stack([np.asarray(s["obj_pos"], dtype=np.float64) for s in history_snaps], axis=0)
    goal = np.asarray(history_snaps[-1]["goal_pos"], dtype=np.float64)
    last_obj_vel = np.asarray(history_snaps[-1]["obj_vel"], dtype=np.float64)

    xy_errs = np.linalg.norm(obj_all[:, :2] - goal[None, :2], axis=-1)
    puck_spd = float(np.linalg.norm(last_obj_vel[:2]))

    sr_legacy = bool(float(xy_errs[-1]) < 0.038 and puck_spd < 0.12)
    has_full_300ms = len(xy_errs) >= n_300ms
    tail_xy_errs = xy_errs[-n_300ms:] if has_full_300ms else xy_errs
    settle_err_300ms = float(np.mean(tail_xy_errs))
    sr_corrected = bool(has_full_300ms and settle_err_300ms < 0.038 and puck_spd < 0.12)

    puck_xy0 = obj_all[0, :2]
    goal_xy = goal[:2]
    desired_vec = goal_xy - puck_xy0
    desired_dist = float(np.linalg.norm(desired_vec))
    dir_xy = desired_vec / max(desired_dist, 1e-8)

    puck_disps = np.linalg.norm(obj_all[:, :2] - puck_xy0[None, :], axis=-1)
    max_puck_disp = float(np.max(puck_disps))
    cforces = [
        float(np.linalg.norm(np.asarray(s.get("contact_force", np.zeros(3)), dtype=np.float64)))
        for s in history_snaps
    ]
    max_cforce = float(max(cforces))
    ee_puck_xy_dists = np.linalg.norm(ee_all[:, :2] - obj_all[:, :2], axis=-1)
    made_contact = bool(max_puck_disp > 0.003 or max_cforce > 0.25 or float(np.min(ee_puck_xy_dists)) < 0.056)

    # Ideal contact point sits on the rear rim of the 3.4cm puck opposite goal_xy at z=0.022m
    ideal_contact = np.zeros_like(obj_all)
    ideal_contact[:, :2] = obj_all[:, :2] - 0.034 * dir_xy[None, :]
    ideal_contact[:, 2] = 0.022
    contact_err_m = float(np.min(np.linalg.norm(ee_all - ideal_contact, axis=-1)))

    actual_disp = obj_all[-1, :2] - puck_xy0
    actual_norm = float(np.linalg.norm(actual_disp))
    if actual_norm > 1e-4 and desired_dist > 1e-4:
        cos_ang = float(np.clip(np.dot(actual_disp / actual_norm, dir_xy), -1.0, 1.0))
        push_dir_err_rad = float(math.acos(cos_ang))
    else:
        push_dir_err_rad = float(math.pi * 0.5)

    proj_past_goal = (obj_all[:, :2] - goal_xy[None, :]) @ dir_xy
    overpush_m = float(max(0.0, float(np.max(proj_past_goal))))

    return {
        "sr_legacy": sr_legacy,
        "sr_corrected": sr_corrected,
        "final_err_m": float(xy_errs[-1]),
        "settle_err_300ms_m": settle_err_300ms,
        "final_puck_speed_mps": puck_spd,
        "made_contact": made_contact,
        "contact_err_m": contact_err_m,
        "push_dir_err_rad": push_dir_err_rad,
        "push_dir_err_deg": float(math.degrees(push_dir_err_rad)),
        "overpush_m": overpush_m,
    }


GRASP_STAGE_NAMES: tuple[str, ...] = (
    "s1_approach",
    "s2_align",
    "s3_close",
    "s4_lift",
    "s5_carry",
    "s6_hold_300ms",
)


def score_grasp_episode(
    history_snaps: list[dict[str, np.ndarray]],
    dt_sim: float = 0.002,
) -> dict[str, Any]:
    """6-stage sequential Grasp funnel (`s1_approach` .. `s6_hold_300ms`) + dual `sr_legacy`/`sr_corrected`."""
    if not history_snaps:
        raise ValueError("history_snaps must be non-empty")

    n_300ms = max(1, int(round(0.30 / dt_sim)))
    s1 = False
    s2 = False
    s3 = False
    s4 = False
    s5 = False

    cube_zs: list[float] = []
    goal_errs_3d: list[float] = []

    for snap in history_snaps:
        ee = np.asarray(snap["ee_pos"], dtype=np.float64)
        cube = np.asarray(snap["obj_pos"], dtype=np.float64)
        goal = np.asarray(snap["goal_pos"], dtype=np.float64)
        grip_w = float(np.asarray(snap["grip_w"], dtype=np.float64).reshape(-1)[0])
        touch_f = float(np.asarray(snap["touch_force"], dtype=np.float64).reshape(-1)[0])

        xy_err = float(np.linalg.norm(ee[:2] - cube[:2]))
        z_align_err = abs(float(ee[2] - (cube[2] + 0.002)))
        err_3d = float(np.linalg.norm(cube - goal))
        cube_zs.append(float(cube[2]))
        goal_errs_3d.append(err_3d)

        if not s1 and (xy_err < 0.042 and abs(float(ee[2] - cube[2])) < 0.095):
            s1 = True
        if s1 and not s2 and (xy_err < 0.024 and z_align_err < 0.025 and grip_w > 0.017):
            s2 = True
        if s2 and not s3 and (xy_err < 0.026 and grip_w < 0.025 and touch_f > 0.45):
            s3 = True
        if s3 and not s4 and (cube[2] > 0.045):
            s4 = True
        if s4 and not s5 and (cube[2] > 0.085 and err_3d < 0.038):
            s5 = True

    has_full_300ms = len(history_snaps) >= n_300ms
    tail_zs = cube_zs[-n_300ms:] if has_full_300ms else cube_zs
    tail_errs = goal_errs_3d[-n_300ms:] if has_full_300ms else goal_errs_3d
    s6 = bool(s5 and has_full_300ms and min(tail_zs) > 0.085 and float(np.mean(tail_errs)) < 0.038)

    sr_legacy = bool(cube_zs[-1] > 0.085 and goal_errs_3d[-1] < 0.038)
    sr_corrected = s6

    return {
        "sr_legacy": sr_legacy,
        "sr_corrected": sr_corrected,
        "final_err_m": float(goal_errs_3d[-1]),
        "settle_err_300ms_m": float(np.mean(tail_errs)),
        "max_cube_z_m": float(max(cube_zs)),
        "final_cube_z_m": float(cube_zs[-1]),
        "stages": {
            "s1_approach": s1,
            "s2_align": s2,
            "s3_close": s3,
            "s4_lift": s4,
            "s5_carry": s5,
            "s6_hold_300ms": s6,
        },
    }


def score_task_episode(
    task: str,
    history_snaps: list[dict[str, np.ndarray]],
    dt_sim: float = 0.002,
) -> dict[str, Any]:
    if task == "reach":
        return score_reach_episode(history_snaps, dt_sim=dt_sim)
    if task == "push":
        return score_push_episode(history_snaps, dt_sim=dt_sim)
    if task == "grasp":
        return score_grasp_episode(history_snaps, dt_sim=dt_sim)
    raise ValueError(f"Unknown task {task!r}")


def aggregate_task_scores(task: str, ep_scores: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-episode task scores into summary rates & diagnostics."""
    n = max(len(ep_scores), 1)
    base: dict[str, Any] = {
        "n_episodes": len(ep_scores),
        "sr_legacy": float(np.mean([float(s["sr_legacy"]) for s in ep_scores])) if ep_scores else 0.0,
        "sr_corrected": float(np.mean([float(s["sr_corrected"]) for s in ep_scores])) if ep_scores else 0.0,
        "mean_final_err_m": float(np.mean([float(s["final_err_m"]) for s in ep_scores])) if ep_scores else 0.0,
        "mean_settle_err_300ms_m": (
            float(np.mean([float(s["settle_err_300ms_m"]) for s in ep_scores])) if ep_scores else 0.0
        ),
    }
    if not ep_scores:
        return base

    if task == "reach":
        arr_times = [float(s["first_arrival_time_s"]) for s in ep_scores if s["first_arrival_time_s"] is not None]
        base.update(
            {
                "sr_strict_hold_300ms": float(np.mean([float(s["sr_strict_hold_300ms"]) for s in ep_scores])),
                "mean_settle_err_30ms_m": float(np.mean([float(s["settle_err_30ms_m"]) for s in ep_scores])),
                "mean_overshoot_m": float(np.mean([float(s["overshoot_m"]) for s in ep_scores])),
                "arrival_rate": float(len(arr_times) / n),
                "mean_first_arrival_time_s": float(np.mean(arr_times)) if arr_times else -1.0,
                "mean_re_exit_count": float(np.mean([float(s["re_exit_count"]) for s in ep_scores])),
            }
        )
    elif task == "push":
        base.update(
            {
                "contact_rate": float(np.mean([float(s["made_contact"]) for s in ep_scores])),
                "mean_contact_err_m": float(np.mean([float(s["contact_err_m"]) for s in ep_scores])),
                "mean_push_dir_err_rad": float(np.mean([float(s["push_dir_err_rad"]) for s in ep_scores])),
                "mean_push_dir_err_deg": float(np.mean([float(s["push_dir_err_deg"]) for s in ep_scores])),
                "mean_overpush_m": float(np.mean([float(s["overpush_m"]) for s in ep_scores])),
            }
        )
    elif task == "grasp":
        counts = {st: sum(1 for s in ep_scores if s["stages"][st]) for st in GRASP_STAGE_NAMES}
        uncond = {st: float(counts[st] / n) for st in GRASP_STAGE_NAMES}
        cond_rates = {
            "s1_approach_given_start": uncond["s1_approach"],
            "s2_align_given_s1": float(counts["s2_align"] / counts["s1_approach"]) if counts["s1_approach"] > 0 else 0.0,
            "s3_close_given_s2": float(counts["s3_close"] / counts["s2_align"]) if counts["s2_align"] > 0 else 0.0,
            "s4_lift_given_s3": float(counts["s4_lift"] / counts["s3_close"]) if counts["s3_close"] > 0 else 0.0,
            "s5_carry_given_s4": float(counts["s5_carry"] / counts["s4_lift"]) if counts["s4_lift"] > 0 else 0.0,
            "s6_hold_300ms_given_s5": (
                float(counts["s6_hold_300ms"] / counts["s5_carry"]) if counts["s5_carry"] > 0 else 0.0
            ),
        }
        base.update(
            {
                "mean_max_cube_z_m": float(np.mean([float(s["max_cube_z_m"]) for s in ep_scores])),
                "funnel_counts": counts,
                "funnel_unconditional": uncond,
                "funnel_conditional": cond_rates,
            }
        )
    return base


# ---------------------------------------------------------------------------
# Component-Wise 25D State Estimation Breakdown
# ---------------------------------------------------------------------------

def _rmse_and_nrmse(pred: np.ndarray, target: np.ndarray, min_std: float = 1e-3) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((p - t) ** 2)))
    t_std = float(np.std(t))
    return {
        "rmse": rmse,
        "nrmse": float(rmse / max(t_std, min_std)),
        "target_std": t_std,
    }


def compute_component_state_metrics(
    pred_state_25d: np.ndarray,
    true_state_25d: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute separate RMSE & NRMSE for joint, EE, object, relative vectors, contact/touch, and gripper."""
    p = np.asarray(pred_state_25d, dtype=np.float64).reshape(-1, FULL_STATE_DIM)
    t = np.asarray(true_state_25d, dtype=np.float64).reshape(-1, FULL_STATE_DIM)

    p_ee = p[:, 8:11]
    t_ee = t[:, 8:11]
    p_obj = p[:, 14:17]
    t_obj = t[:, 14:17]
    p_goal = p[:, 20:23]
    t_goal = t[:, 20:23]

    p_rel = np.concatenate([p_obj - p_ee, p_goal - p_ee, p_goal - p_obj], axis=-1)
    t_rel = np.concatenate([t_obj - t_ee, t_goal - t_ee, t_goal - t_obj], axis=-1)

    joint_lo, joint_hi = FULL_STATE_COMPONENT_SLICES["joint"]
    ee_lo, ee_hi = FULL_STATE_COMPONENT_SLICES["ee"]
    obj_lo, obj_hi = FULL_STATE_COMPONENT_SLICES["object"]
    grip_lo, grip_hi = FULL_STATE_COMPONENT_SLICES["gripper"]
    ct_lo, ct_hi = FULL_STATE_COMPONENT_SLICES["contact_and_touch"]

    idx12 = list(LEGACY_12D_IN_FULL25_INDICES)

    joint_m = _rmse_and_nrmse(p[:, joint_lo:joint_hi], t[:, joint_lo:joint_hi])
    joint_m["q_rmse"] = float(np.sqrt(np.mean((p[:, 0:4] - t[:, 0:4]) ** 2)))
    joint_m["qvel_scaled_rmse"] = float(np.sqrt(np.mean((p[:, 4:8] - t[:, 4:8]) ** 2)))

    ee_m = _rmse_and_nrmse(p[:, ee_lo:ee_hi], t[:, ee_lo:ee_hi])
    ee_m["pos_rmse"] = float(np.sqrt(np.mean((p_ee - t_ee) ** 2)))
    ee_m["vel_scaled_rmse"] = float(np.sqrt(np.mean((p[:, 11:14] - t[:, 11:14]) ** 2)))

    obj_m = _rmse_and_nrmse(p[:, obj_lo:obj_hi], t[:, obj_lo:obj_hi])
    obj_m["pos_rmse"] = float(np.sqrt(np.mean((p_obj - t_obj) ** 2)))
    obj_m["vel_scaled_rmse"] = float(np.sqrt(np.mean((p[:, 17:20] - t[:, 17:20]) ** 2)))

    rel_m = _rmse_and_nrmse(p_rel, t_rel)
    rel_m["ee_to_obj_rmse"] = float(np.sqrt(np.mean(((p_obj - p_ee) - (t_obj - t_ee)) ** 2)))
    rel_m["ee_to_goal_rmse"] = float(np.sqrt(np.mean(((p_goal - p_ee) - (t_goal - t_ee)) ** 2)))

    return {
        "overall_25d": _rmse_and_nrmse(p, t),
        "legacy_12d": _rmse_and_nrmse(p[:, idx12], t[:, idx12]),
        "joint": joint_m,
        "ee": ee_m,
        "object": obj_m,
        "relative_ee_to_obj_and_goal": rel_m,
        "contact_and_touch": _rmse_and_nrmse(p[:, ct_lo:ct_hi], t[:, ct_lo:ct_hi]),
        "gripper": _rmse_and_nrmse(p[:, grip_lo:grip_hi], t[:, grip_lo:grip_hi]),
    }


# ---------------------------------------------------------------------------
# Single-Variable Causal Async Sensor Simulator (`Exp015SensorQueue`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Exp015SensorCondition:
    cond_id: str
    rates_hz: tuple[float, float, float] = (50.0, 20.0, 50.0)
    sampling_mode: str = "periodic_jitter"  # periodic_jitter | poisson
    delays_mean_s: tuple[float, float, float] = (0.010, 0.010, 0.010)
    delays_lognorm_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    order_mode: str = "arrival"  # arrival | capture_sorted
    blackout_window_s: tuple[float, float] | None = None
    blackout_sources: tuple[int, ...] = (0, 1)
    dup_burst_factor: int = 1
    perturbed_variable: str = "none"


TRAIN_SENSOR_CONDITIONS_EXP015: tuple[Exp015SensorCondition, ...] = (
    Exp015SensorCondition("tr_0", (50.0, 20.0, 50.0), delays_mean_s=(0.008, 0.018, 0.008)),
    Exp015SensorCondition("tr_1", (40.0, 15.0, 40.0), delays_mean_s=(0.010, 0.022, 0.010)),
    Exp015SensorCondition("tr_2", (60.0, 25.0, 60.0), delays_mean_s=(0.006, 0.015, 0.006)),
)

PERTURBATION_CONDITIONS_EXP015: tuple[Exp015SensorCondition, ...] = (
    Exp015SensorCondition(
        "S0_nominal",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.010, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        perturbed_variable="nominal_control",
    ),
    Exp015SensorCondition(
        "S1_freq_vision_5hz",
        rates_hz=(100.0, 5.0, 100.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.010, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        perturbed_variable="rates_hz_only_20to1_sparse_vision",
    ),
    Exp015SensorCondition(
        "S2_freq_inverted",
        rates_hz=(15.0, 30.0, 80.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.010, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        perturbed_variable="rates_hz_only_inverted",
    ),
    Exp015SensorCondition(
        "S3_fixed_delay_180ms",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.180, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="capture_sorted",
        perturbed_variable="vision_mean_delay_only_180ms_no_jitter",
    ),
    Exp015SensorCondition(
        "S4_delay_jitter_sorted",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.180, 0.010),
        delays_lognorm_std=(0.003, 0.090, 0.004),
        order_mode="capture_sorted",
        perturbed_variable="delay_jitter_only_capture_sorted_vs_S3",
    ),
    Exp015SensorCondition(
        "S5_pure_ooo_arrival",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.180, 0.010),
        delays_lognorm_std=(0.003, 0.090, 0.004),
        order_mode="arrival",
        perturbed_variable="arrival_ordering_only_vs_S4",
    ),
    Exp015SensorCondition(
        "S6_poisson_clock",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="poisson",
        delays_mean_s=(0.010, 0.010, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        perturbed_variable="sampling_clock_only_poisson",
    ),
    Exp015SensorCondition(
        "S7_blackout_600ms",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.010, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        blackout_window_s=(0.80, 1.40),
        blackout_sources=(0, 1),
        perturbed_variable="mid_episode_blackout_only_600ms",
    ),
    Exp015SensorCondition(
        "S8_dup_burst_4x",
        rates_hz=(50.0, 20.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, 0.010, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        dup_burst_factor=4,
        perturbed_variable="zero_new_info_duplicate_burst_4x_only",
    ),
    Exp015SensorCondition(
        "S9_combined",
        rates_hz=(80.0, 8.0, 80.0),
        sampling_mode="poisson",
        delays_mean_s=(0.010, 0.180, 0.012),
        delays_lognorm_std=(0.003, 0.070, 0.004),
        order_mode="arrival",
        perturbed_variable="combined_rates_poisson_delay_jitter_ooo",
    ),
)

PERTURBATION_BY_ID: dict[str, Exp015SensorCondition] = {c.cond_id: c for c in PERTURBATION_CONDITIONS_EXP015}

PHASE1_VAL_CONDITION_IDS: tuple[str, ...] = (
    "S0_nominal",
    "S1_freq_vision_5hz",
    "S2_freq_inverted",
    "S3_fixed_delay_180ms",
    "S5_pure_ooo_arrival",
    "S7_blackout_600ms",
)

VISION_DELAY_SCAN_MS: tuple[int, ...] = (10, 20, 40, 80, 120, 180, 250, 400)


def make_vision_delay_scan_conditions() -> tuple[Exp015SensorCondition, ...]:
    """Build single-variable pure vision fixed-delay scan conditions (`10..400ms`)."""
    conds: list[Exp015SensorCondition] = []
    for d_ms in VISION_DELAY_SCAN_MS:
        conds.append(
            Exp015SensorCondition(
                cond_id=f"VDelay_{d_ms:03d}ms",
                rates_hz=(50.0, 20.0, 50.0),
                sampling_mode="periodic_jitter",
                delays_mean_s=(0.010, d_ms / 1000.0, 0.010),
                delays_lognorm_std=(0.0, 0.0, 0.0),
                order_mode="capture_sorted",
                perturbed_variable=f"pure_vision_fixed_delay_{d_ms}ms",
            )
        )
    return tuple(conds)


EXTREME_STRESS_CONDITIONS_EXP015: tuple[Exp015SensorCondition, ...] = (
    Exp015SensorCondition(
        "X1_extreme_rate_120_3_120",
        rates_hz=(120.0, 3.0, 120.0),
        perturbed_variable="extreme_unseen_rate_40to1",
    ),
    Exp015SensorCondition(
        "X2_extreme_rate_8_40_100",
        rates_hz=(8.0, 40.0, 100.0),
        perturbed_variable="extreme_unseen_rate_slow_proprio_8hz",
    ),
    Exp015SensorCondition(
        "X3_vision_400ms_blackout_1000ms",
        rates_hz=(50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.400, 0.010),
        blackout_window_s=(0.60, 1.60),
        blackout_sources=(0, 1),
        perturbed_variable="extreme_400ms_delay_plus_1s_dual_blackout",
    ),
)


def compute_local_measure_dt_exp015(
    times_64: np.ndarray,
    source_ids: np.ndarray,
    t_span: float,
) -> np.ndarray:
    """Permutation-invariant per-source trapezoidal quadrature in `float64` with tie-group averaging."""
    n = len(times_64)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    t_arr = np.asarray(times_64, dtype=np.float64)
    s_arr = np.asarray(source_ids, dtype=np.int64)
    w = np.zeros(n, dtype=np.float64)
    span_f = float(t_span)
    min_span = max(span_f, 1e-3)

    max_s = int(s_arr.max())
    src_iter = (0, 1, 2) if (max_s <= 2 and int(s_arr.min()) >= 0) else tuple(int(x) for x in np.unique(s_arr))

    for m in src_iter:
        idx = np.flatnonzero(s_arr == m)
        k_m = len(idx)
        if k_m == 0:
            continue
        if k_m == 1:
            w[idx[0]] = min_span
            continue
        tm = t_arr[idx]
        # Fast path when already monotonically non-decreasing (95%+ of queries)
        diffs = tm[1:] - tm[:-1]
        if np.all(diffs > 1e-12):
            wu = np.empty(k_m, dtype=np.float64)
            wu[0] = 0.5 * (tm[1] - tm[0]) + 0.5 * max(float(tm[0]), 0.0)
            if k_m > 2:
                wu[1:-1] = 0.5 * (tm[2:] - tm[:-2])
            wu[-1] = 0.5 * (tm[-1] - tm[-2]) + 0.5 * max(span_f - float(tm[-1]), 0.0)
            w[idx] = np.maximum(wu, 1e-6)
            continue

        order = np.argsort(tm, kind="mergesort")
        idx_s = idx[order]
        tm_s = tm[order]
        s_diffs = tm_s[1:] - tm_s[:-1]
        if np.all(s_diffs > 1e-12):
            wu = np.empty(k_m, dtype=np.float64)
            wu[0] = 0.5 * (tm_s[1] - tm_s[0]) + 0.5 * max(float(tm_s[0]), 0.0)
            if k_m > 2:
                wu[1:-1] = 0.5 * (tm_s[2:] - tm_s[:-2])
            wu[-1] = 0.5 * (tm_s[-1] - tm_s[-2]) + 0.5 * max(span_f - float(tm_s[-1]), 0.0)
            w[idx_s] = np.maximum(wu, 1e-6)
            continue

        # Tie-group averaging path (S8 duplicate bursts & simultaneous same-source events)
        uniq_t: list[float] = [float(tm_s[0])]
        groups: list[list[int]] = [[0]]
        for k in range(1, k_m):
            if abs(float(tm_s[k]) - uniq_t[-1]) <= 1e-12:
                groups[-1].append(k)
            else:
                uniq_t.append(float(tm_s[k]))
                groups.append([k])

        u = np.asarray(uniq_t, dtype=np.float64)
        if len(u) == 1:
            wu = np.array([min_span], dtype=np.float64)
        else:
            wu = np.empty_like(u)
            wu[0] = 0.5 * (u[1] - u[0]) + 0.5 * max(float(u[0]), 0.0)
            if len(u) > 2:
                wu[1:-1] = 0.5 * (u[2:] - u[:-2])
            wu[-1] = 0.5 * (u[-1] - u[-2]) + 0.5 * max(span_f - float(u[-1]), 0.0)

        wm = np.empty_like(tm_s)
        for g_idx, members in enumerate(groups):
            per_dup = max(float(wu[g_idx]) / float(len(members)), 1e-6)
            for pos in members:
                wm[pos] = per_dup
        w[idx_s] = wm
    return w


class Exp015SensorQueue:
    """Causal multi-rate asynchronous sensor simulator in `float64` with contiguous NumPy buffers."""

    def __init__(
        self,
        cond: Exp015SensorCondition,
        seed: int,
        window_s: float = ARM_WINDOW_S,
        max_window_events: int = 108,
        min_protected_per_source: int = 4,
    ) -> None:
        self.cond = cond
        self.rng = np.random.default_rng(seed)
        self.window_s = float(window_s)
        self.max_window_events = int(max_window_events)
        self.min_protected_per_source = int(min_protected_per_source)
        self.next_sample_t = [0.0, 0.0, 0.0]

        init_cap = 256
        self._cap = init_cap
        self._size = 0
        self._t_cap_buf = np.empty(init_cap, dtype=np.float64)
        self._t_arr_buf = np.empty(init_cap, dtype=np.float64)
        self._src_buf = np.empty(init_cap, dtype=np.int64)
        self._seq_buf = np.empty(init_cap, dtype=np.int64)
        self._val_buf = np.empty((init_cap, SENSOR_DIM), dtype=np.float64)
        self._captures_monotonic = True
        self._arrivals_sorted = True
        self.n_truncations = 0
        self.n_rare_source_rescues = 0

    def _grow(self) -> None:
        new_cap = self._cap * 2
        tc = np.empty(new_cap, dtype=np.float64)
        ta = np.empty(new_cap, dtype=np.float64)
        sr = np.empty(new_cap, dtype=np.int64)
        sq = np.empty(new_cap, dtype=np.int64)
        vl = np.empty((new_cap, SENSOR_DIM), dtype=np.float64)
        n = self._size
        tc[:n] = self._t_cap_buf[:n]
        ta[:n] = self._t_arr_buf[:n]
        sr[:n] = self._src_buf[:n]
        sq[:n] = self._seq_buf[:n]
        vl[:n] = self._val_buf[:n]
        self._t_cap_buf, self._t_arr_buf, self._src_buf, self._seq_buf, self._val_buf = tc, ta, sr, sq, vl
        self._cap = new_cap

    def _draw_delay(self, m: int) -> float:
        mean_d = float(self.cond.delays_mean_s[m])
        std_d = float(self.cond.delays_lognorm_std[m])
        if std_d <= 1e-9:
            return max(mean_d, 0.0)
        sig2 = math.log(1.0 + (std_d * std_d) / max(mean_d * mean_d, 1e-12))
        mu = math.log(max(mean_d, 1e-6)) - 0.5 * sig2
        return float(self.rng.lognormal(mu, math.sqrt(sig2)))

    def append_raw_event(self, t_capture: float, t_arrival: float, source_id: int, payload: np.ndarray) -> None:
        """Directly insert a raw sensor packet (used for unit tests and replay diagnostics)."""
        n = self._size
        if n >= self._cap:
            self._grow()
        tc = float(t_capture)
        ta = float(t_arrival)
        ms = int(source_id)
        if n > 0:
            if tc < self._t_cap_buf[n - 1] or (tc == self._t_cap_buf[n - 1] and ms < self._src_buf[n - 1]):
                self._captures_monotonic = False
            if ta < self._t_arr_buf[n - 1] or (ta == self._t_arr_buf[n - 1] and ms < self._src_buf[n - 1]):
                self._arrivals_sorted = False
        self._t_cap_buf[n] = tc
        self._t_arr_buf[n] = ta
        self._src_buf[n] = ms
        self._seq_buf[n] = n
        self._val_buf[n] = np.asarray(payload, dtype=np.float64).reshape(SENSOR_DIM)
        self._size = n + 1

    def ingest_snapshot(self, t_phys: float, snap: dict[str, np.ndarray]) -> None:
        t_p = float(t_phys)
        if (
            t_p + 1e-9 < self.next_sample_t[0]
            and t_p + 1e-9 < self.next_sample_t[1]
            and t_p + 1e-9 < self.next_sample_t[2]
        ):
            return

        in_blackout = (
            self.cond.blackout_window_s is not None
            and self.cond.blackout_window_s[0] <= t_p <= self.cond.blackout_window_s[1]
        )

        for m in (0, 1, 2):
            if t_p + 1e-9 < self.next_sample_t[m]:
                continue
            rate = max(float(self.cond.rates_hz[m]), 1e-3)
            if self.cond.sampling_mode == "poisson":
                step = float(self.rng.exponential(1.0 / rate))
            else:
                step = max(1e-3, (1.0 / rate) + float(self.rng.normal(0.0, 0.05 / rate)))
            self.next_sample_t[m] = t_p + step

            if in_blackout and m in self.cond.blackout_sources:
                continue

            vec = np.zeros(SENSOR_DIM, dtype=np.float64)
            if m == 0:
                vec[0:4] = snap["q"] + self.rng.normal(0.0, 0.002, size=4)
                vec[4:8] = snap["qvel"] * 0.25 + self.rng.normal(0.0, 0.004, size=4)
                vec[8:12] = snap["ctrl_arm"]
                vec[12] = (float(snap["grip_w"][0]) - 0.018) * 20.0
                vec[13] = float(snap["grip_vel"][0]) * 5.0
            elif m == 1:
                vec[14:17] = snap["ee_pos"] + self.rng.normal(0.0, 0.002, size=3)
                vec[17:20] = snap["obj_pos"] + self.rng.normal(0.0, 0.002, size=3)
                vec[20:23] = snap["goal_pos"]
            else:
                vec[23:26] = snap["ee_vel"] * 0.5 + self.rng.normal(0.0, 0.005, size=3)
                vec[26:29] = np.clip(snap["contact_force"] * 0.1, -3.0, 3.0)
                vec[29] = float(np.clip(float(snap["touch_force"][0]) * 0.3, 0.0, 3.0))

            t_arr = 0.0 if t_p <= 1e-12 else (t_p + self._draw_delay(m))
            n_copies = max(int(self.cond.dup_burst_factor), 1)
            for _ in range(n_copies):
                self.append_raw_event(t_p, t_arr, m, vec)

    def _apply_rare_source_truncation_indices(self, ordered_idx: np.ndarray) -> np.ndarray:
        """Truncate `ordered_idx` to `max_window_events` while protecting rare active modalities."""
        n_vis = len(ordered_idx)
        if n_vis <= self.max_window_events:
            return ordered_idx

        self.n_truncations += 1
        srcs_ord = self._src_buf[ordered_idx]
        tcap_ord = self._t_cap_buf[ordered_idx]

        present_mask = [bool(np.any(srcs_ord == m)) for m in (0, 1, 2)]
        naive_tail_srcs = srcs_ord[-self.max_window_events :]
        naive_mask = [bool(np.any(naive_tail_srcs == m)) for m in (0, 1, 2)]
        if present_mask != naive_mask:
            self.n_rare_source_rescues += 1

        keep_flags = np.zeros(n_vis, dtype=bool)
        n_prot = 0
        # Handle standard sources 0,1,2 + any synthetic custom source id
        max_s = int(srcs_ord.max())
        all_m = (0, 1, 2) if (max_s <= 2 and int(srcs_ord.min()) >= 0) else tuple(int(x) for x in np.unique(srcs_ord))
        for m in all_m:
            m_pos = np.flatnonzero(srcs_ord == m)
            if len(m_pos) == 0:
                continue
            # Sort m_pos by (t_capture, position) to pick the most recent readings of source m
            m_t = tcap_ord[m_pos]
            if len(m_pos) > 1 and not np.all(m_t[1:] >= m_t[:-1]):
                m_pos = m_pos[np.lexsort((m_pos, m_t))]
            chosen = m_pos[-self.min_protected_per_source :]
            keep_flags[chosen] = True
            n_prot += len(chosen)

        rem = max(0, self.max_window_events - n_prot)
        if rem > 0:
            unprot = np.flatnonzero(~keep_flags)
            if len(unprot) > 0:
                keep_flags[unprot[-rem:]] = True

        kept_pos = np.flatnonzero(keep_flags)[-self.max_window_events :]
        return ordered_idx[kept_pos]

    def query_causal_window(
        self,
        t_ctrl: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(t_capture, t_arrival, vals, source_ids, weights)` in `float64` for `t_arrival <= t_ctrl`."""
        n = self._size
        if n == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros((0, SENSOR_DIM), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
            )

        t_c = float(t_ctrl)
        t_min = max(0.0, t_c - self.window_s)
        lo_bound = t_min - 1e-9
        hi_bound = t_c + 1e-12

        tc_all = self._t_cap_buf[:n]
        ta_all = self._t_arr_buf[:n]

        if self._captures_monotonic:
            start_i = int(np.searchsorted(tc_all, lo_bound, side="left"))
            end_i = int(np.searchsorted(tc_all, hi_bound, side="right"))
            if start_i >= end_i:
                vis_idx = np.empty(0, dtype=np.int64)
            else:
                ta_sub = ta_all[start_i:end_i]
                if self._arrivals_sorted:
                    arr_end = start_i + int(np.searchsorted(ta_sub, hi_bound, side="right"))
                    vis_idx = np.arange(start_i, arr_end, dtype=np.int64)
                else:
                    vis_idx = np.flatnonzero(ta_sub <= hi_bound) + start_i
        else:
            vis_idx = np.flatnonzero((ta_all <= hi_bound) & (tc_all <= hi_bound) & (tc_all >= lo_bound))

        if len(vis_idx) == 0:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros((0, SENSOR_DIM), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
            )

        if self.cond.order_mode == "capture_sorted":
            if not self._captures_monotonic and len(vis_idx) > 1:
                ord_p = np.lexsort((self._seq_buf[vis_idx], self._src_buf[vis_idx], tc_all[vis_idx]))
                vis_idx = vis_idx[ord_p]
        else:
            if not self._arrivals_sorted and len(vis_idx) > 1:
                ord_p = np.lexsort((self._seq_buf[vis_idx], self._src_buf[vis_idx], ta_all[vis_idx]))
                vis_idx = vis_idx[ord_p]

        if len(vis_idx) > self.max_window_events:
            vis_idx = self._apply_rare_source_truncation_indices(vis_idx)

        t_cap = tc_all[vis_idx].copy()
        t_arr = ta_all[vis_idx].copy()
        vals = self._val_buf[vis_idx].copy()
        srcs = self._src_buf[vis_idx].copy()
        w = compute_local_measure_dt_exp015(t_cap - t_min, srcs, max(t_c - t_min, 0.02))
        return t_cap, t_arr, vals, srcs, w


# ---------------------------------------------------------------------------
# Expert Demonstration Collection, Paired Async Dataset, and Closed-Loop Eval
# ---------------------------------------------------------------------------

def _rollout_single_expert_episode(
    env: Any,
    task: str,
    split: str,
    ep_idx: int,
    ep_seed: int,
    dart_noise_std: float,
) -> dict[str, Any]:
    noise_rng = np.random.default_rng(ep_seed * 31 + 5)
    use_dart = dart_noise_std > 0.0 and (ep_idx % 3 != 0)
    snap0 = env.reset_episode(ep_seed)
    sub_times: list[float] = [0.0]
    sub_snaps: list[dict[str, np.ndarray]] = [snap0]
    ctrl_times: list[float] = []
    ctrl_targets_25d_act: list[np.ndarray] = []

    cur_snap = snap0
    for step in range(env.n_ctrl_steps):
        t_now = step * env.dt_ctrl
        act_clean = np.clip(env.expert_action_delta_q(cur_snap), -1.0, 1.0)
        ctrl_times.append(t_now)
        ctrl_targets_25d_act.append(np.concatenate([cur_snap["full_state_25d"], act_clean], axis=0))

        if use_dart:
            act_exec = act_clean.copy()
            act_exec[:4] = np.clip(act_exec[:4] + noise_rng.normal(0.0, dart_noise_std, size=4), -1.0, 1.0)
        else:
            act_exec = act_clean
        env.apply_action_to_ctrl(act_exec)

        for sub in range(env.substeps):
            t_sub = step * env.dt_ctrl + (sub + 1) * env.dt_sim
            sub_times.append(t_sub)
            is_last_sub = (sub + 1) == env.substeps
            # Expert trajectories get stored in demo_cache for arbitrary downstream sensor rates, so keep ee_vel exact
            sub_snaps.append(
                env.step_substep(include_full_state=is_last_sub, include_jacp_arm=is_last_sub, need_ee_vel=True)
            )

        cur_snap = sub_snaps[-1]

    ep_score = env.score_episode(sub_snaps)
    return {
        "task": task,
        "split": split,
        "ep_seed": ep_seed,
        "sub_times": sub_times,
        "sub_snaps": sub_snaps,
        "ctrl_times": ctrl_times,
        "ctrl_targets": ctrl_targets_25d_act,
        "expert_score": ep_score,
    }


def collect_exp015_demonstrations(
    task: str,
    split: str,
    n_episodes: int,
    dart_noise_std: float = 0.0,
    n_sim_workers: int = 1,
    env_factory: Any = Exp015ArmWorkcell,
) -> list[dict[str, Any]]:
    """Collect 500 Hz MuJoCo expert demonstrations on the unified disjoint `split` seed manifest.

    Defaults to `n_sim_workers=1` (zero GIL contention); supports `n_sim_workers > 1` with bit-for-bit
    `0.0` difference relative to `n_sim_workers=1`.
    """
    seeds = get_initial_state_seeds(task, split, n_episodes)
    if n_episodes == 0:
        return []
    eff_workers = max(1, int(n_sim_workers))

    if eff_workers == 1 or n_episodes == 1:
        env = env_factory(task)
        return [
            _rollout_single_expert_episode(env, task, split, idx, ep_seed, dart_noise_std)
            for idx, ep_seed in enumerate(seeds)
        ]

    chunks = _partition_episode_chunks(n_episodes, eff_workers)

    def _run_demo_chunk(bounds: tuple[int, int]) -> list[dict[str, Any]]:
        lo, hi = bounds
        local_env = env_factory(task)
        return [
            _rollout_single_expert_episode(local_env, task, split, idx, seeds[idx], dart_noise_std)
            for idx in range(lo, hi)
        ]

    pool = _get_sim_executor(len(chunks))
    chunk_lists = list(pool.map(_run_demo_chunk, chunks))
    out_eps: list[dict[str, Any]] = []
    for cl in chunk_lists:
        out_eps.extend(cl)
    return out_eps


def _build_episode_async_windows(
    ep: dict[str, Any],
    ep_idx: int,
    seed: int,
    chosen_steps: np.ndarray,
    c1: Exp015SensorCondition,
    c2: Exp015SensorCondition,
    paired_view: bool,
) -> list[dict[str, Any]]:
    n_ctrl = len(ep["ctrl_times"])
    q1 = Exp015SensorQueue(c1, seed=seed * 100 + ep_idx * 2)
    q2 = Exp015SensorQueue(c2, seed=seed * 100 + ep_idx * 2 + 1) if paired_view else None

    chosen_set = {int(s) for s in chosen_steps}
    sub_ptr = 0
    sub_times = ep["sub_times"]
    sub_snaps = ep["sub_snaps"]
    ep_samples: list[dict[str, Any]] = []

    for c_step in range(n_ctrl):
        t_ctrl = float(ep["ctrl_times"][c_step])
        while sub_ptr < len(sub_times) and sub_times[sub_ptr] <= t_ctrl + 1e-12:
            q1.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
            if q2 is not None:
                q2.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
            sub_ptr += 1

        if c_step in chosen_set:
            tc1, ta1, v1, s1, w1 = q1.query_causal_window(t_ctrl)
            rec: dict[str, Any] = {
                "times": tc1,
                "arrival_times": ta1,
                "vals": v1.astype(np.float32),
                "source_ids": s1,
                "weights": w1.astype(np.float32),
                "q_times": np.array([t_ctrl], dtype=np.float64),
                "q_targets": ep["ctrl_targets"][c_step][None, :].astype(np.float32),
            }
            if q2 is not None:
                tc2, ta2, v2, s2, w2 = q2.query_causal_window(t_ctrl)
                rec.update(
                    {
                        "pair_times": tc2,
                        "pair_arrival_times": ta2,
                        "pair_vals": v2.astype(np.float32),
                        "pair_source_ids": s2,
                        "pair_weights": w2.astype(np.float32),
                    }
                )
            ep_samples.append(rec)
    return ep_samples


class Exp015AsyncImitationDataset(Dataset):
    """Derives paired `T3a` multi-rate asynchronous control windows with full 25D state + action targets."""

    def __init__(
        self,
        episodes: list[dict[str, Any]],
        seed: int,
        windows_per_ep: int = 20,
        paired_view: bool = True,
        n_sim_workers: int = 1,
    ) -> None:
        super().__init__()
        self.paired_view = paired_view
        rng = np.random.default_rng(seed)

        # Pre-draw per-episode window choices & sensor conditions in exact sequential order
        ep_specs: list[tuple[int, np.ndarray, Exp015SensorCondition, Exp015SensorCondition]] = []
        for ep_idx, ep in enumerate(episodes):
            n_ctrl = len(ep["ctrl_times"])
            chosen_steps = rng.choice(np.arange(0, n_ctrl), size=min(windows_per_ep, n_ctrl), replace=False)
            c1 = TRAIN_SENSOR_CONDITIONS_EXP015[int(rng.integers(0, len(TRAIN_SENSOR_CONDITIONS_EXP015)))]
            c2 = TRAIN_SENSOR_CONDITIONS_EXP015[int(rng.integers(0, len(TRAIN_SENSOR_CONDITIONS_EXP015)))]
            ep_specs.append((ep_idx, chosen_steps, c1, c2))

        eff_workers = max(1, int(n_sim_workers))
        self.samples: list[dict[str, Any]] = []

        if eff_workers == 1 or len(episodes) <= 1:
            for ep_idx, chosen_steps, c1, c2 in ep_specs:
                self.samples.extend(
                    _build_episode_async_windows(episodes[ep_idx], ep_idx, seed, chosen_steps, c1, c2, paired_view)
                )
        else:
            chunks = _partition_episode_chunks(len(episodes), eff_workers)

            def _build_ds_chunk(bounds: tuple[int, int]) -> list[dict[str, Any]]:
                lo, hi = bounds
                chunk_out: list[dict[str, Any]] = []
                for idx in range(lo, hi):
                    ep_i, ch_s, cond1, cond2 = ep_specs[idx]
                    chunk_out.extend(
                        _build_episode_async_windows(episodes[ep_i], ep_i, seed, ch_s, cond1, cond2, paired_view)
                    )
                return chunk_out

            pool = _get_sim_executor(len(chunks))
            for chunk_res in pool.map(_build_ds_chunk, chunks):
                self.samples.extend(chunk_res)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_exp015_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate variable-length asynchronous windows into contiguous PyTorch tensors with minimal overhead."""
    bsz = len(items)
    it0 = items[0]
    qy0 = it0["q_targets"]
    qt0 = it0["q_times"]
    d_out = int(qy0.shape[-1])
    n_q = int(qt0.shape[0])
    max_n = max(len(it["times"]) for it in items)
    alloc_n = max(max_n, 1)

    times_np = np.zeros((bsz, alloc_n), dtype=np.float32)
    arr_np = np.zeros((bsz, alloc_n), dtype=np.float32)
    vals_np = np.zeros((bsz, alloc_n, SENSOR_DIM), dtype=np.float32)
    src_np = np.zeros((bsz, alloc_n), dtype=np.int64)
    w_np = np.zeros((bsz, alloc_n), dtype=np.float32)
    mask_np = np.zeros((bsz, alloc_n), dtype=bool)
    qt_np = np.zeros((bsz, n_q), dtype=np.float32)
    qy_np = np.zeros((bsz, n_q, d_out), dtype=np.float32)

    for b, it in enumerate(items):
        t_v = it["times"]
        n = len(t_v)
        if n > 0:
            ta_v = it.get("arrival_times", t_v)
            v_v = it["vals"]
            s_v = it["source_ids"]
            w_v = it["weights"]
            times_np[b, :n] = t_v.detach().cpu().numpy() if isinstance(t_v, torch.Tensor) else t_v
            arr_np[b, :n] = ta_v.detach().cpu().numpy() if isinstance(ta_v, torch.Tensor) else ta_v
            vals_np[b, :n] = v_v.detach().cpu().numpy() if isinstance(v_v, torch.Tensor) else v_v
            src_np[b, :n] = s_v.detach().cpu().numpy() if isinstance(s_v, torch.Tensor) else s_v
            w_np[b, :n] = w_v.detach().cpu().numpy() if isinstance(w_v, torch.Tensor) else w_v
            mask_np[b, :n] = True
        qtv = it["q_times"]
        qyv = it["q_targets"]
        qt_np[b] = qtv.detach().cpu().numpy() if isinstance(qtv, torch.Tensor) else qtv
        qy_np[b] = qyv.detach().cpu().numpy() if isinstance(qyv, torch.Tensor) else qyv

    out: dict[str, torch.Tensor] = {
        "times": torch.from_numpy(times_np),
        "arrival_times": torch.from_numpy(arr_np),
        "vals": torch.from_numpy(vals_np),
        "source_ids": torch.from_numpy(src_np),
        "weights": torch.from_numpy(w_np),
        "valid_mask": torch.from_numpy(mask_np),
        "q_times": torch.from_numpy(qt_np),
        "q_targets": torch.from_numpy(qy_np),
    }

    if "pair_times" in it0:
        max_n2 = max(len(it["pair_times"]) for it in items)
        alloc_n2 = max(max_n2, 1)
        pt_np = np.zeros((bsz, alloc_n2), dtype=np.float32)
        pta_np = np.zeros((bsz, alloc_n2), dtype=np.float32)
        pv_np = np.zeros((bsz, alloc_n2, SENSOR_DIM), dtype=np.float32)
        ps_np = np.zeros((bsz, alloc_n2), dtype=np.int64)
        pw_np = np.zeros((bsz, alloc_n2), dtype=np.float32)
        pm_np = np.zeros((bsz, alloc_n2), dtype=bool)
        for b, it in enumerate(items):
            t2 = it["pair_times"]
            n2 = len(t2)
            if n2 > 0:
                ta2 = it.get("pair_arrival_times", t2)
                v2 = it["pair_vals"]
                s2 = it["pair_source_ids"]
                w2 = it["pair_weights"]
                pt_np[b, :n2] = t2.detach().cpu().numpy() if isinstance(t2, torch.Tensor) else t2
                pta_np[b, :n2] = ta2.detach().cpu().numpy() if isinstance(ta2, torch.Tensor) else ta2
                pv_np[b, :n2] = v2.detach().cpu().numpy() if isinstance(v2, torch.Tensor) else v2
                ps_np[b, :n2] = s2.detach().cpu().numpy() if isinstance(s2, torch.Tensor) else s2
                pw_np[b, :n2] = w2.detach().cpu().numpy() if isinstance(w2, torch.Tensor) else w2
                pm_np[b, :n2] = True
        out.update(
            {
                "pair_times": torch.from_numpy(pt_np),
                "pair_arrival_times": torch.from_numpy(pta_np),
                "pair_vals": torch.from_numpy(pv_np),
                "pair_source_ids": torch.from_numpy(ps_np),
                "pair_weights": torch.from_numpy(pw_np),
                "pair_valid_mask": torch.from_numpy(pm_np),
            }
        )
    return out


@torch.no_grad()
def evaluate_closed_loop_exp015(
    model: torch.nn.Module,
    task: str,
    cond: Exp015SensorCondition,
    split: str,
    n_eval_episodes: int,
    device: torch.device,
    use_bf16: bool = False,
    n_sim_workers: int = 1,
    env_factory: Any = Exp015ArmWorkcell,
) -> dict[str, Any]:
    """Run lockstep batched 500 Hz MuJoCo / 50 Hz closed-loop rollouts on `split`.

    Defaults to `n_sim_workers=1` inside the 50 Hz loop to avoid Python GIL thread-pool dispatch
    overhead (using vectorized NumPy `Exp015SensorQueue` + skipped unused intermediate allocations),
    while supporting optional `n_sim_workers > 1` with bit-for-bit `0.0` numerical identity.
    """
    seeds = get_initial_state_seeds(task, split, n_eval_episodes)
    model.eval()
    d_out = task_model_out_dim(task)
    eff_workers = max(1, int(n_sim_workers))
    chunks = _partition_episode_chunks(n_eval_episodes, eff_workers)
    use_pool = len(chunks) > 1
    pool = _get_sim_executor(len(chunks)) if use_pool else None

    envs: list[Any] = [None] * n_eval_episodes
    queues: list[Exp015SensorQueue] = [None] * n_eval_episodes  # type: ignore[list-item]
    snaps_hists: list[list[dict[str, np.ndarray]]] = [[] for _ in range(n_eval_episodes)]
    dummy_qy = np.zeros((1, d_out), dtype=np.float32)
    qt0 = np.array([0.0], dtype=np.float64)
    batch_items: list[dict[str, Any]] = [None] * n_eval_episodes  # type: ignore[list-item]

    for ep_i, ep_seed in enumerate(seeds):
        env_i = env_factory(task)
        snap0 = env_i.reset_episode(ep_seed)
        q_i = Exp015SensorQueue(cond, seed=ep_seed * 13 + 7, window_s=ARM_WINDOW_S)
        q_i.ingest_snapshot(0.0, snap0)
        tc, ta, va, sa, wa = q_i.query_causal_window(0.0)
        envs[ep_i] = env_i
        queues[ep_i] = q_i
        snaps_hists[ep_i] = [snap0]
        batch_items[ep_i] = {
            "times": tc,
            "arrival_times": ta,
            "vals": va,
            "source_ids": sa,
            "weights": wa,
            "q_times": qt0,
            "q_targets": dummy_qy,
        }

    n_ctrl_steps = envs[0].n_ctrl_steps
    dt_ctrl = envs[0].dt_ctrl
    dt_sim = envs[0].dt_sim
    substeps = envs[0].substeps

    est_preds: list[np.ndarray] = []
    est_trues: list[np.ndarray] = []

    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    for step in range(n_ctrl_steps):
        step_trues = [snaps_hists[ep][-1]["full_state_25d"] for ep in range(n_eval_episodes)]

        batch = {k: v.to(device) for k, v in collate_exp015_batch(batch_items).items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            pred, _, _ = forward_exp015_model(model, batch)
        out_vecs = pred[:, 0, :].to(torch.float32).cpu().numpy()

        est_preds.append(out_vecs[:, :FULL_STATE_DIM])
        est_trues.append(np.stack(step_trues, axis=0))

        need_next_query = (step + 1) < n_ctrl_steps
        t_next_ctrl = (step + 1) * dt_ctrl
        qt_next = np.array([t_next_ctrl], dtype=np.float64)
        base_t = step * dt_ctrl

        if pool is None:
            for ep_i in range(n_eval_episodes):
                env_i = envs[ep_i]
                q_i = queues[ep_i]
                hist_i = snaps_hists[ep_i]
                env_i.apply_action_to_ctrl(out_vecs[ep_i, FULL_STATE_DIM:])
                for sub in range(substeps):
                    t_sub = base_t + (sub + 1) * dt_sim
                    is_last = (sub + 1) == substeps
                    wrist_fires = (t_sub + 1e-9) >= q_i.next_sample_t[2]
                    snap = env_i.step_substep(
                        include_full_state=is_last,
                        include_jacp_arm=False,
                        need_ee_vel=(is_last or wrist_fires),
                    )
                    hist_i.append(snap)
                    q_i.ingest_snapshot(t_sub, snap)
                if need_next_query:
                    tc, ta, va, sa, wa = q_i.query_causal_window(t_next_ctrl)
                    batch_items[ep_i] = {
                        "times": tc,
                        "arrival_times": ta,
                        "vals": va,
                        "source_ids": sa,
                        "weights": wa,
                        "q_times": qt_next,
                        "q_targets": dummy_qy,
                    }
        else:
            def _step_ep_chunk(
                bounds: tuple[int, int],
                acts: np.ndarray = out_vecs,
                t0_step: float = base_t,
                do_q: bool = need_next_query,
                t_q_next: float = t_next_ctrl,
                qt_arr_next: np.ndarray = qt_next,
            ) -> list[tuple[int, dict[str, Any] | None]]:
                lo, hi = bounds
                next_items: list[tuple[int, dict[str, Any] | None]] = []
                for ep_i in range(lo, hi):
                    env_i = envs[ep_i]
                    q_i = queues[ep_i]
                    hist_i = snaps_hists[ep_i]
                    env_i.apply_action_to_ctrl(acts[ep_i, FULL_STATE_DIM:])
                    for sub in range(substeps):
                        t_sub = t0_step + (sub + 1) * dt_sim
                        is_last = (sub + 1) == substeps
                        wrist_fires = (t_sub + 1e-9) >= q_i.next_sample_t[2]
                        snap = env_i.step_substep(
                            include_full_state=is_last,
                            include_jacp_arm=False,
                            need_ee_vel=(is_last or wrist_fires),
                        )
                        hist_i.append(snap)
                        q_i.ingest_snapshot(t_sub, snap)
                    if do_q:
                        tc, ta, va, sa, wa = q_i.query_causal_window(t_q_next)
                        next_items.append(
                            (
                                ep_i,
                                {
                                    "times": tc,
                                    "arrival_times": ta,
                                    "vals": va,
                                    "source_ids": sa,
                                    "weights": wa,
                                    "q_times": qt_arr_next,
                                    "q_targets": dummy_qy,
                                },
                            )
                        )
                    else:
                        next_items.append((ep_i, None))
                return next_items

            step_groups = list(pool.map(_step_ep_chunk, chunks))
            if need_next_query:
                for grp in step_groups:
                    for ep_i, nxt_it in grp:
                        if nxt_it is not None:
                            batch_items[ep_i] = nxt_it

    ep_scores = [envs[ep].score_episode(snaps_hists[ep]) for ep in range(n_eval_episodes)]
    task_summary = aggregate_task_scores(task, ep_scores)
    comp_metrics = compute_component_state_metrics(
        np.concatenate(est_preds, axis=0),
        np.concatenate(est_trues, axis=0),
    )

    task_summary.update(
        {
            "cond_id": cond.cond_id,
            "perturbed_variable": cond.perturbed_variable,
            "split": split,
            "online_state_25d_nrmse": comp_metrics["overall_25d"]["nrmse"],
            "online_state_legacy_12d_nrmse": comp_metrics["legacy_12d"]["nrmse"],
            "state_components": comp_metrics,
            "queue_truncations": int(sum(q.n_truncations for q in queues)),
            "queue_rare_source_rescues": int(sum(q.n_rare_source_rescues for q in queues)),
        }
    )
    return task_summary


@torch.no_grad()
def evaluate_closed_loop_multi_condition_exp015(
    model: torch.nn.Module,
    task: str,
    conditions: list[Exp015SensorCondition] | tuple[Exp015SensorCondition, ...],
    split: str,
    n_eval_episodes: int,
    device: torch.device,
    use_bf16: bool = False,
    max_conds_per_batch: int = 6,
    env_factory: Any = Exp015ArmWorkcell,
) -> dict[str, dict[str, Any]]:
    """Evaluate multiple perturbation conditions in lockstep GPU batches (`[C * n_eval_episodes]`).

    Reduces GPU kernel-launch overhead by up to `6x` on A100 while keeping each `(cond, episode)`
    MuJoCo `MjData` and `Exp015SensorQueue` 100% isolated and single-process (zero GIL contention).
    """
    if not conditions:
        return {}
    seeds = get_initial_state_seeds(task, split, n_eval_episodes)
    model.eval()
    d_out = task_model_out_dim(task)
    dummy_qy = np.zeros((1, d_out), dtype=np.float32)
    qt0 = np.array([0.0], dtype=np.float64)
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    results: dict[str, dict[str, Any]] = {}
    cond_list = list(conditions)

    for g_start in range(0, len(cond_list), max(1, max_conds_per_batch)):
        grp_conds = cond_list[g_start : g_start + max(1, max_conds_per_batch)]
        n_c = len(grp_conds)
        total_b = n_c * n_eval_episodes

        envs: list[Any] = [None] * total_b
        queues: list[Exp015SensorQueue] = [None] * total_b  # type: ignore[list-item]
        snaps_hists: list[list[dict[str, np.ndarray]]] = [[] for _ in range(total_b)]
        batch_items: list[dict[str, Any]] = [None] * total_b  # type: ignore[list-item]

        for c_i, cond in enumerate(grp_conds):
            base_idx = c_i * n_eval_episodes
            for ep_i, ep_seed in enumerate(seeds):
                slot = base_idx + ep_i
                env_i = env_factory(task)
                snap0 = env_i.reset_episode(ep_seed)
                q_i = Exp015SensorQueue(cond, seed=ep_seed * 13 + 7, window_s=ARM_WINDOW_S)
                q_i.ingest_snapshot(0.0, snap0)
                tc, ta, va, sa, wa = q_i.query_causal_window(0.0)
                envs[slot] = env_i
                queues[slot] = q_i
                snaps_hists[slot] = [snap0]
                batch_items[slot] = {
                    "times": tc,
                    "arrival_times": ta,
                    "vals": va,
                    "source_ids": sa,
                    "weights": wa,
                    "q_times": qt0,
                    "q_targets": dummy_qy,
                }

        n_ctrl_steps = envs[0].n_ctrl_steps
        dt_ctrl = envs[0].dt_ctrl
        dt_sim = envs[0].dt_sim
        substeps = envs[0].substeps

        est_preds_by_c: list[list[np.ndarray]] = [[] for _ in range(n_c)]
        est_trues_by_c: list[list[np.ndarray]] = [[] for _ in range(n_c)]

        for step in range(n_ctrl_steps):
            batch = {k: v.to(device) for k, v in collate_exp015_batch(batch_items).items()}
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pred, _, _ = forward_exp015_model(model, batch)
            out_vecs = pred[:, 0, :].to(torch.float32).cpu().numpy()

            for c_i in range(n_c):
                lo = c_i * n_eval_episodes
                hi = lo + n_eval_episodes
                est_preds_by_c[c_i].append(out_vecs[lo:hi, :FULL_STATE_DIM])
                est_trues_by_c[c_i].append(
                    np.stack([snaps_hists[s][-1]["full_state_25d"] for s in range(lo, hi)], axis=0)
                )

            need_next_query = (step + 1) < n_ctrl_steps
            t_next_ctrl = (step + 1) * dt_ctrl
            qt_next = np.array([t_next_ctrl], dtype=np.float64)
            base_t = step * dt_ctrl

            for slot in range(total_b):
                env_i = envs[slot]
                q_i = queues[slot]
                hist_i = snaps_hists[slot]
                env_i.apply_action_to_ctrl(out_vecs[slot, FULL_STATE_DIM:])
                for sub in range(substeps):
                    t_sub = base_t + (sub + 1) * dt_sim
                    is_last = (sub + 1) == substeps
                    wrist_fires = (t_sub + 1e-9) >= q_i.next_sample_t[2]
                    snap = env_i.step_substep(
                        include_full_state=is_last,
                        include_jacp_arm=False,
                        need_ee_vel=(is_last or wrist_fires),
                    )
                    hist_i.append(snap)
                    q_i.ingest_snapshot(t_sub, snap)
                if need_next_query:
                    tc, ta, va, sa, wa = q_i.query_causal_window(t_next_ctrl)
                    batch_items[slot] = {
                        "times": tc,
                        "arrival_times": ta,
                        "vals": va,
                        "source_ids": sa,
                        "weights": wa,
                        "q_times": qt_next,
                        "q_targets": dummy_qy,
                    }

        for c_i, cond in enumerate(grp_conds):
            lo = c_i * n_eval_episodes
            hi = lo + n_eval_episodes
            ep_scores = [envs[s].score_episode(snaps_hists[s]) for s in range(lo, hi)]
            task_summary = aggregate_task_scores(task, ep_scores)
            comp_metrics = compute_component_state_metrics(
                np.concatenate(est_preds_by_c[c_i], axis=0),
                np.concatenate(est_trues_by_c[c_i], axis=0),
            )
            task_summary.update(
                {
                    "cond_id": cond.cond_id,
                    "perturbed_variable": cond.perturbed_variable,
                    "split": split,
                    "online_state_25d_nrmse": comp_metrics["overall_25d"]["nrmse"],
                    "online_state_legacy_12d_nrmse": comp_metrics["legacy_12d"]["nrmse"],
                    "state_components": comp_metrics,
                    "queue_truncations": int(sum(queues[s].n_truncations for s in range(lo, hi))),
                    "queue_rare_source_rescues": int(sum(queues[s].n_rare_source_rescues for s in range(lo, hi))),
                }
            )
            results[cond.cond_id] = task_summary

    return results


__all__ = [
    "EXTREME_STRESS_CONDITIONS_EXP015",
    "Exp015ArmWorkcell",
    "Exp015AsyncImitationDataset",
    "Exp015SensorCondition",
    "Exp015SensorQueue",
    "GRASP_STAGE_NAMES",
    "PERTURBATION_BY_ID",
    "PERTURBATION_CONDITIONS_EXP015",
    "PHASE1_VAL_CONDITION_IDS",
    "TRAIN_SENSOR_CONDITIONS_EXP015",
    "VALID_SPLITS",
    "VALID_TASKS",
    "VISION_DELAY_SCAN_MS",
    "aggregate_task_scores",
    "collate_exp015_batch",
    "collect_exp015_demonstrations",
    "compute_component_state_metrics",
    "compute_local_measure_dt_exp015",
    "evaluate_closed_loop_exp015",
    "evaluate_closed_loop_multi_condition_exp015",
    "extract_full_state_25d",
    "get_default_sim_workers",
    "get_initial_state_seeds",
    "get_sealed_test_access_count",
    "is_phase1_test_sealed",
    "make_vision_delay_scan_conditions",
    "reset_sealed_test_access_count",
    "score_grasp_episode",
    "score_push_episode",
    "score_reach_episode",
    "score_task_episode",
    "set_phase1_test_seal",
    "verify_split_disjointness",
]
