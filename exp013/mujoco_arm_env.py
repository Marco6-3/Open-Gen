"""Exp013-C Primary Validation: MuJoCo 3D Articulated Robot Arm Multi-Sensor Frequency Generalization.

Implements the complete 3-stage 3D physical manipulation progression in MuJoCo 4.0+:
  1. `ArmReach3D` (`reach`): 4-DOF 3D articulated arm reaching & settling at randomized 3D workspace goals.
  2. `ArmPush3D` (`push`): 4-DOF 3D articulated arm physically contacting & pushing a sliding tabletop puck
     into randomized target zones under sliding friction.
  3. `ArmGrasp3D` (`grasp`): 4-DOF 3D articulated arm + parallel-jaw tactile gripper approaching, closing jaws
     around a 6-DOF `freejoint` 3D tabletop cube, lifting it against gravity, and carrying it to an aerial goal.

Sensor Architecture (Data001 EAGERx-style multi-rate causal queues; no single sensor is state-complete):
  - `source_id = 0` (`PROPRIO`): joint angles, velocities, & jaw state `[q(4), qvel(4), grip_w(1), grip_vel(1)]`
  - `source_id = 1` (`VISION`): 3D positions `[ee_pos(3), obj_pos(3), goal_pos(3)]`
  - `source_id = 2` (`WRIST_IMU_FORCE`): tip velocity, 3D force, & tactile pad squeeze `[ee_vel(3), cforce(3), touch(1)]`

Evaluates frozen weights across:
  - `C0_train_freq` `(50, 20, 50) Hz` (ID reference)
  - `C1_unseen_sparse_vision` `(100, 5, 100) Hz` (pure frequency change, 20:1 ratio)
  - `C2_unseen_inverted_rates` `(15, 30, 80) Hz` (pure frequency change, inverted fast/slow)
  - `C3_unseen_aperiodic_poisson` `(35, 8, 70) Hz` Poisson (pure sampling clock change)
  - `C4_unseen_delay_ooo` `(80, 8, 80) Hz` + Vision `180ms` LogNormal delay (async OOO arrival)
  - `C5_mid_episode_blackout` `(50, 20, 50) Hz` + `0.60s` complete Vision+Proprio blackout `[0.80s, 1.40s]`
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from exp011_mve.metrics import nrmse
from exp011_mve.runner import append_jsonl, atomic_save_torch, move_batch, set_seed
from exp011b.mve3_causal import compute_local_measure_dt_safe, forward_model_safe
from exp011b.mve6_sira_split import state_dict_sha256
from exp013.models import EXP013_MODELS, build_exp013_model, count_parameters

ARM_WORKCELL_MJCF = """
<mujoco model="exp013_arm3d_workcell">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>

  <default>
    <joint damping="1.2" armature="0.025"/>
    <geom condim="3" friction="0.45 0.01 0.005" solref="0.012 1.0"/>
  </default>

  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="0 0 -1"/>
    <geom name="table" type="box" pos="0.22 0.0 -0.02" size="0.55 0.55 0.02" rgba="0.86 0.86 0.88 1"/>

    <!-- Articulated 4-DOF 3D Robot Arm -->
    <body name="base_link" pos="0.0 0.0 0.04">
      <geom type="cylinder" size="0.045 0.04" rgba="0.25 0.28 0.32 1" contype="0" conaffinity="0"/>
      <joint name="j_yaw" type="hinge" axis="0 0 1" range="-1.8 1.8" damping="1.4" armature="0.03"/>

      <body name="shoulder_link" pos="0 0 0.04">
        <joint name="j_shoulder" type="hinge" axis="0 1 0" range="-1.65 0.65" damping="1.4" armature="0.03"/>
        <geom type="capsule" fromto="0 0 0 0.22 0 0.06" size="0.024" rgba="0.30 0.48 0.72 1" contype="0" conaffinity="0"/>

        <body name="forearm_link" pos="0.22 0 0.06">
          <joint name="j_elbow" type="hinge" axis="0 1 0" range="-0.4 2.4" damping="1.0" armature="0.02"/>
          <geom type="capsule" fromto="0 0 0 0.20 0 -0.02" size="0.020" rgba="0.36 0.56 0.80 1" contype="0" conaffinity="0"/>

          <body name="wrist_link" pos="0.20 0 -0.02">
            <joint name="j_wrist" type="hinge" axis="0 1 0" range="-1.7 1.7" damping="0.6" armature="0.01"/>
            <geom type="capsule" fromto="0 0 0 0.09 0 -0.03" size="0.016" rgba="0.22 0.25 0.30 1" contype="0" conaffinity="0"/>
            <body name="ee_tip_body" pos="0.09 0 -0.03">
              <geom name="ee_tip" type="sphere" size="0.022" mass="0.08" rgba="0.90 0.35 0.20 1" friction="0.6 0.01 0.005"/>
              <site name="ee_site" pos="0 0 0" size="0.012"/>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- Sliding Tabletop Puck for ArmPush3D (parked away during ArmReach3D) -->
    <body name="puck" pos="0.30 0.0 0.02">
      <joint name="puck_x" type="slide" axis="1 0 0" range="-0.5 0.8" damping="2.2" armature="0.005"/>
      <joint name="puck_y" type="slide" axis="0 1 0" range="-0.6 0.6" damping="2.2" armature="0.005"/>
      <geom name="puck_geom" type="cylinder" size="0.034 0.020" mass="0.16" rgba="0.20 0.72 0.42 1" friction="0.25 0.01 0.005"/>
      <site name="puck_site" pos="0 0 0" size="0.01"/>
    </body>

    <site name="goal_site" pos="0.35 0.10 0.02" size="0.025" rgba="0.95 0.80 0.15 0.5"/>
  </worldbody>

  <actuator>
    <position name="act_yaw" joint="j_yaw" kp="320" dampratio="1.0" ctrlrange="-1.8 1.8"/>
    <position name="act_shoulder" joint="j_shoulder" kp="380" dampratio="1.0" ctrlrange="-1.65 0.65"/>
    <position name="act_elbow" joint="j_elbow" kp="320" dampratio="1.0" ctrlrange="-0.4 2.4"/>
    <position name="act_wrist" joint="j_wrist" kp="220" dampratio="1.0" ctrlrange="-1.7 1.7"/>
  </actuator>
</mujoco>
"""

ARM_GRASP_WORKCELL_MJCF = """
<mujoco model="exp013_arm3d_grasp_workcell">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>

  <default>
    <joint damping="1.2" armature="0.025"/>
    <geom condim="4" friction="0.8 0.02 0.01" solref="0.010 1.0"/>
  </default>

  <worldbody>
    <light pos="0.3 -0.3 1.2" dir="0 0 -1"/>
    <geom name="table" type="box" pos="0.22 0.0 -0.02" size="0.55 0.55 0.02" rgba="0.86 0.86 0.88 1"/>

    <body name="base_link" pos="0.0 0.0 0.04">
      <geom type="cylinder" size="0.045 0.04" rgba="0.25 0.28 0.32 1" contype="0" conaffinity="0"/>
      <joint name="j_yaw" type="hinge" axis="0 0 1" range="-1.8 1.8" damping="1.4" armature="0.03"/>

      <body name="shoulder_link" pos="0 0 0.04">
        <joint name="j_shoulder" type="hinge" axis="0 1 0" range="-1.65 0.65" damping="1.4" armature="0.03"/>
        <geom type="capsule" fromto="0 0 0 0.22 0 0.06" size="0.024" rgba="0.30 0.48 0.72 1" contype="0" conaffinity="0"/>

        <body name="forearm_link" pos="0.22 0 0.06">
          <joint name="j_elbow" type="hinge" axis="0 1 0" range="-0.4 2.4" damping="1.0" armature="0.02"/>
          <geom type="capsule" fromto="0 0 0 0.20 0 -0.02" size="0.020" rgba="0.36 0.56 0.80 1" contype="0" conaffinity="0"/>

          <body name="wrist_link" pos="0.20 0 -0.02">
            <joint name="j_wrist" type="hinge" axis="0 1 0" range="-1.7 1.7" damping="0.6" armature="0.01"/>
            <geom type="capsule" fromto="0 0 0 0.07 0 -0.01" size="0.015" rgba="0.22 0.25 0.30 1" contype="0" conaffinity="0"/>

            <body name="ee_tip_body" pos="0.07 0 -0.01">
              <geom name="palm" type="box" pos="0.008 0 0.012" size="0.010 0.036 0.008" mass="0.05" rgba="0.25 0.25 0.28 1"/>
              <site name="ee_site" pos="0.016 0 -0.016" size="0.008"/>

              <body name="finger_l" pos="0.016 0 -0.016">
                <joint name="j_grip_l" type="slide" axis="0 1 0" range="0.0 0.038" damping="2.5" armature="0.008"/>
                <geom name="pad_l" type="box" pos="0 0.005 0" size="0.015 0.005 0.020" mass="0.025" friction="1.8 0.05 0.02" rgba="0.90 0.35 0.20 1"/>
                <site name="touch_l_site" pos="0 0.003 0" size="0.018 0.008 0.023" type="box"/>
              </body>
              <body name="finger_r" pos="0.016 0 -0.016">
                <joint name="j_grip_r" type="slide" axis="0 -1 0" range="0.0 0.038" damping="2.5" armature="0.008"/>
                <geom name="pad_r" type="box" pos="0 -0.005 0" size="0.015 0.005 0.020" mass="0.025" friction="1.8 0.05 0.02" rgba="0.90 0.35 0.20 1"/>
                <site name="touch_r_site" pos="0 -0.003 0" size="0.018 0.008 0.023" type="box"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- 6-DOF Freejoint 3D Tabletop Cube for ArmGrasp3D -->
    <body name="cube" pos="0.28 0.0 0.018">
      <freejoint name="cube_free"/>
      <geom name="cube_geom" type="box" size="0.017 0.017 0.018" mass="0.060" friction="1.6 0.04 0.02" rgba="0.22 0.68 0.85 1"/>
      <site name="cube_site" pos="0 0 0" size="0.008"/>
    </body>

    <site name="goal_site" pos="0.28 0.0 0.13" size="0.022" rgba="0.95 0.80 0.15 0.5"/>
  </worldbody>

  <sensor>
    <touch name="touch_l" site="touch_l_site"/>
    <touch name="touch_r" site="touch_r_site"/>
  </sensor>

  <actuator>
    <position name="act_yaw" joint="j_yaw" kp="340" dampratio="1.0" ctrlrange="-1.8 1.8"/>
    <position name="act_shoulder" joint="j_shoulder" kp="400" dampratio="1.0" ctrlrange="-1.65 0.65"/>
    <position name="act_elbow" joint="j_elbow" kp="340" dampratio="1.0" ctrlrange="-0.4 2.4"/>
    <position name="act_wrist" joint="j_wrist" kp="240" dampratio="1.0" ctrlrange="-1.7 1.7"/>
    <position name="act_grip_l" joint="j_grip_l" kp="200" dampratio="1.0" ctrlrange="0.0 0.038"/>
    <position name="act_grip_r" joint="j_grip_r" kp="200" dampratio="1.0" ctrlrange="0.0 0.038"/>
  </actuator>
</mujoco>
"""

# Disjoint 30-dim physical sensor layout (zero cross-sensor coordinate collision under linear val_proj!):
#   source 0 (PROPRIO, slots [0..14)): [q(4), qvel*0.25(4), ctrl(4), (grip_w-0.018)*20(1), grip_vel*5(1)]
#   source 1 (VISION,  slots [14..23)): [ee_pos(3), obj_pos(3), goal_pos(3)]
#   source 2 (WRIST,   slots [23..30)): [ee_vel*0.5(3), contact_force*0.1(3), touch_force*0.3(1)]
SENSOR_DIM = 30
ARM_SOURCE_SLICES: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30))
ARM_WINDOW_S = 0.60
ARM_GRID_STEPS = 30
STATE_TARGET_DIM = 12


def task_action_dim(task: str) -> int:
    return 5 if task == "grasp" else 4


def task_model_out_dim(task: str) -> int:
    return STATE_TARGET_DIM + task_action_dim(task)


@dataclass(frozen=True)
class ArmSensorCondition:
    cond_id: str
    rates_hz: tuple[float, float, float]  # (proprio, vision, wrist)
    sampling_mode: str = "periodic_jitter"  # periodic_jitter | poisson
    delays_mean_s: tuple[float, float, float] = (0.010, 0.010, 0.010)
    delays_lognorm_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    blackout_window_s: tuple[float, float] | None = None


EVAL_SENSOR_CONDITIONS: tuple[ArmSensorCondition, ...] = (
    ArmSensorCondition("C0_train_freq", (50.0, 20.0, 50.0)),
    ArmSensorCondition("C1_unseen_sparse_vision", (100.0, 5.0, 100.0)),
    ArmSensorCondition("C2_unseen_inverted_rates", (15.0, 30.0, 80.0)),
    ArmSensorCondition("C3_unseen_aperiodic_poisson", (35.0, 8.0, 70.0), sampling_mode="poisson"),
    ArmSensorCondition(
        "C4_unseen_delay_ooo",
        (80.0, 8.0, 80.0),
        sampling_mode="poisson",
        delays_mean_s=(0.010, 0.180, 0.012),
        delays_lognorm_std=(0.003, 0.070, 0.004),
    ),
    ArmSensorCondition("C5_mid_episode_blackout", (50.0, 20.0, 50.0), blackout_window_s=(0.80, 1.40)),
)

TRAIN_SENSOR_CONDITIONS: tuple[ArmSensorCondition, ...] = (
    ArmSensorCondition("tr_0", (50.0, 20.0, 50.0), delays_mean_s=(0.008, 0.018, 0.008)),
    ArmSensorCondition("tr_1", (40.0, 15.0, 40.0), delays_mean_s=(0.010, 0.022, 0.010)),
    ArmSensorCondition("tr_2", (60.0, 25.0, 60.0), delays_mean_s=(0.006, 0.015, 0.006)),
)


class MuJoCoArmWorkcell:
    """Deterministic 500 Hz MuJoCo physics simulator with 50 Hz control & multi-rate sensor sampler."""

    def __init__(self, task: str) -> None:
        import mujoco

        assert task in ("reach", "push", "grasp")
        self.mujoco = mujoco
        self.task = task
        xml = ARM_GRASP_WORKCELL_MJCF if task == "grasp" else ARM_WORKCELL_MJCF
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        obj_site_name = "cube_site" if task == "grasp" else "puck_site"
        self.obj_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, obj_site_name)
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self.ee_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ee_tip_body")

        self.dt_sim = 0.002
        self.substeps = 10
        self.dt_ctrl = self.dt_sim * self.substeps  # 0.02s (50 Hz)
        self.n_ctrl_steps = 150 if task == "reach" else 200
        self.act_dim = task_action_dim(task)
        self.goal_pos = np.zeros(3, dtype=np.float64)

    def reset_episode(self, ep_seed: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(ep_seed)
        self.mujoco.mj_resetData(self.model, self.data)

        if self.task == "reach":
            q0 = np.array(
                [
                    rng.uniform(-0.85, 0.85),
                    rng.uniform(-1.15, -0.55),
                    rng.uniform(0.95, 1.75),
                    rng.uniform(-0.80, -0.20),
                ],
                dtype=np.float64,
            )
            self.data.qpos[:4] = q0
            self.data.ctrl[:4] = q0
            self.data.qpos[4] = 0.48
            self.data.qpos[5] = 0.55
            self.mujoco.mj_forward(self.model, self.data)

            ee0 = self.data.site_xpos[self.ee_site_id].copy()
            for _ in range(50):
                r = rng.uniform(0.20, 0.40)
                th = rng.uniform(-0.95, 0.95)
                zg = rng.uniform(0.06, 0.25)
                cand = np.array([r * math.cos(th), r * math.sin(th), zg], dtype=np.float64)
                if np.linalg.norm(cand - ee0) >= 0.14:
                    self.goal_pos = cand
                    break

        elif self.task == "push":
            puck_r = rng.uniform(0.22, 0.29)
            puck_th = rng.uniform(-0.40, 0.40)
            puck_xy = np.array([puck_r * math.cos(puck_th), puck_r * math.sin(puck_th)], dtype=np.float64)

            push_dist = rng.uniform(0.09, 0.14)
            push_ang = puck_th + rng.uniform(-0.25, 0.25)
            goal_xy = puck_xy + push_dist * np.array([math.cos(push_ang), math.sin(push_ang)], dtype=np.float64)
            goal_xy[0] = float(np.clip(goal_xy[0], 0.25, 0.41))
            goal_xy[1] = float(np.clip(goal_xy[1], -0.26, 0.26))

            self.data.qpos[4] = puck_xy[0] - 0.30
            self.data.qpos[5] = puck_xy[1] - 0.0
            self.goal_pos = np.array([goal_xy[0], goal_xy[1], 0.02], dtype=np.float64)

            q0 = np.array([puck_th + rng.uniform(-0.10, 0.10), -1.05, 1.65, -0.60], dtype=np.float64)
            self.data.qpos[:4] = q0
            self.data.ctrl[:4] = q0

        else:
            # ArmGrasp3D: 6-DOF freejoint tabletop cube + 3D aerial lift goal
            r = rng.uniform(0.22, 0.34)
            th = rng.uniform(-0.55, 0.55)
            cx, cy = r * math.cos(th), r * math.sin(th)
            self.goal_pos = np.array(
                [cx + rng.uniform(-0.04, 0.04), cy + rng.uniform(-0.04, 0.04), rng.uniform(0.11, 0.15)],
                dtype=np.float64,
            )
            q0 = np.array([th + rng.uniform(-0.18, 0.18), -1.10, 1.65, -0.55], dtype=np.float64)
            self.data.qpos[:4] = q0
            self.data.qpos[4] = 0.034
            self.data.qpos[5] = 0.034
            cyaw = th + rng.uniform(-0.12, 0.12)
            self.data.qpos[6:9] = [cx, cy, 0.018]
            self.data.qpos[9:13] = [math.cos(0.5 * cyaw), 0.0, 0.0, math.sin(0.5 * cyaw)]
            self.data.ctrl[:4] = q0
            self.data.ctrl[4] = 0.034
            self.data.ctrl[5] = 0.034

        self.model.site_pos[self.goal_site_id] = self.goal_pos
        self.mujoco.mj_forward(self.model, self.data)
        return self.read_physical_snapshot()

    def read_physical_snapshot(self) -> dict[str, np.ndarray]:
        q = self.data.qpos[:4].copy()
        qvel = self.data.qvel[:4].copy()
        ee_pos = self.data.site_xpos[self.ee_site_id].copy()

        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self.mujoco.mj_jacSite(self.model, self.data, jacp, None, self.ee_site_id)
        ee_vel = jacp[:, :4] @ qvel

        if self.task == "reach":
            obj_pos = self.goal_pos.copy()
            obj_vel = np.zeros(3, dtype=np.float64)
            grip_w = 0.018
            grip_vel = 0.0
            touch_f = 0.0
        elif self.task == "push":
            obj_pos = self.data.site_xpos[self.obj_site_id].copy()
            obj_vel = np.array([self.data.qvel[4], self.data.qvel[5], 0.0], dtype=np.float64)
            grip_w = 0.018
            grip_vel = 0.0
            touch_f = 0.0
        else:
            obj_pos = self.data.site_xpos[self.obj_site_id].copy()
            obj_vel = self.data.qvel[6:9].copy()
            grip_w = 0.5 * float(self.data.qpos[4] + self.data.qpos[5])
            grip_vel = 0.5 * float(self.data.qvel[4] + self.data.qvel[5])
            touch_f = 0.5 * (float(self.data.sensordata[0]) + float(self.data.sensordata[1]))

        cforce = self.data.cfrc_ext[self.ee_body_id, 3:6].copy()
        ctrl_arm = self.data.ctrl[:4].copy()
        state_target = np.concatenate([ee_pos, ee_vel * 0.4, obj_pos, self.goal_pos]).astype(np.float64)
        return {
            "q": q,
            "qvel": qvel,
            "ctrl_arm": ctrl_arm,
            "ee_pos": ee_pos,
            "ee_vel": ee_vel,
            "obj_pos": obj_pos,
            "obj_vel": obj_vel,
            "goal_pos": self.goal_pos.copy(),
            "contact_force": cforce,
            "grip_w": np.array([grip_w], dtype=np.float64),
            "grip_vel": np.array([grip_vel], dtype=np.float64),
            "touch_force": np.array([touch_f], dtype=np.float64),
            "jacp_arm": jacp[:, :4].copy(),
            "state_target": state_target,
        }

    def expert_action_delta_q(self, snap: dict[str, np.ndarray]) -> np.ndarray:
        """Smooth damped least-squares Jacobian IK expert outputting normalized action in [-1, 1]^act_dim."""
        ee = snap["ee_pos"]
        jac = snap["jacp_arm"]  # [3, 4]
        q = snap["q"]

        if self.task == "grasp":
            cube = snap["obj_pos"]
            goal = snap["goal_pos"]
            grip_w = float(snap["grip_w"][0])
            touch_f = float(snap["touch_force"][0])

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
            des_ee = snap["goal_pos"]
            kp_task = 5.5
            max_v = 0.55
            q_nom = np.array([0.0, -0.90, 1.45, -0.55], dtype=np.float64)
        else:
            puck = snap["obj_pos"]
            goal = snap["goal_pos"]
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

        act = np.clip(dq * 0.02 / 0.04, -1.0, 1.0)
        return act.astype(np.float64)

    def apply_action_to_ctrl(self, action_norm: np.ndarray) -> np.ndarray:
        act = np.clip(np.asarray(action_norm, dtype=np.float64), -1.0, 1.0)
        lo = self.model.actuator_ctrlrange[:4, 0]
        hi = self.model.actuator_ctrlrange[:4, 1]
        self.data.ctrl[:4] = np.clip(self.data.ctrl[:4] + 0.04 * act[:4], lo, hi)
        if self.task == "grasp":
            g_tgt = float(np.clip(self.data.ctrl[4] + 0.0045 * float(act[4]), 0.002, 0.036))
            self.data.ctrl[4] = g_tgt
            self.data.ctrl[5] = g_tgt
        return act

    def check_episode_success(self, history_snaps: list[dict[str, np.ndarray]]) -> dict[str, Any]:
        last = history_snaps[-1]
        if self.task == "reach":
            tail = history_snaps[-15:]  # final 0.30s settle window
            tail_dists = [float(np.linalg.norm(s["ee_pos"] - s["goal_pos"])) for s in tail]
            mean_tail_err = float(np.mean(tail_dists))
            final_speed = float(np.linalg.norm(last["ee_vel"]))
            ok = bool(mean_tail_err < 0.028 and final_speed < 0.15)
            return {"success": ok, "final_err_m": float(tail_dists[-1]), "settle_err_m": mean_tail_err}
        if self.task == "push":
            puck_err = float(np.linalg.norm(last["obj_pos"][:2] - last["goal_pos"][:2]))
            puck_spd = float(np.linalg.norm(last["obj_vel"][:2]))
            ok = bool(puck_err < 0.038 and puck_spd < 0.12)
            return {"success": ok, "final_err_m": puck_err, "settle_err_m": puck_err}
        # ArmGrasp3D: 6-DOF cube lifted above z=0.085m and held within 3.8cm of 3D aerial goal
        cube_pos = last["obj_pos"]
        err_3d = float(np.linalg.norm(cube_pos - last["goal_pos"]))
        ok = bool(cube_pos[2] > 0.085 and err_3d < 0.038)
        return {"success": ok, "final_err_m": err_3d, "settle_err_m": err_3d}


class OnlineCausalSensorBuffer:
    """Real-time multi-rate asynchronous sensor simulator & causal arrival queue during 500 Hz MuJoCo rollout."""

    def __init__(self, cond: ArmSensorCondition, seed: int, window_s: float = ARM_WINDOW_S) -> None:
        self.cond = cond
        self.rng = np.random.default_rng(seed)
        self.window_s = window_s
        self.next_sample_t = [0.0, 0.0, 0.0]
        # Every sensor takes its initial calibration reading at t=0.0s before episodes start moving
        self._events: list[tuple[float, float, int, np.ndarray]] = []

    def _draw_delay(self, m: int) -> float:
        mean_d = self.cond.delays_mean_s[m]
        std_d = self.cond.delays_lognorm_std[m]
        if std_d <= 1e-6:
            return max(mean_d, 0.0)
        sig2 = math.log(1.0 + (std_d * std_d) / max(mean_d * mean_d, 1e-9))
        mu = math.log(max(mean_d, 1e-6)) - 0.5 * sig2
        return float(self.rng.lognormal(mu, math.sqrt(sig2)))

    def ingest_snapshot(self, t_phys: float, snap: dict[str, np.ndarray]) -> None:
        in_blackout = (
            self.cond.blackout_window_s is not None
            and self.cond.blackout_window_s[0] <= t_phys <= self.cond.blackout_window_s[1]
        )

        for m in range(3):
            if t_phys + 1e-9 < self.next_sample_t[m]:
                continue
            rate = max(self.cond.rates_hz[m], 1e-3)
            if self.cond.sampling_mode == "poisson":
                step = float(self.rng.exponential(1.0 / rate))
            else:
                step = max(1e-3, (1.0 / rate) + float(self.rng.normal(0.0, 0.05 / rate)))
            self.next_sample_t[m] = t_phys + step

            if in_blackout and m in (0, 1):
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

            t_arr = (0.0 if t_phys <= 1e-12 else t_phys + self._draw_delay(m))
            self._events.append((t_phys, t_arr, m, vec))

    def query_causal_window(self, t_ctrl: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return arrived events in `[t_ctrl - window_s, t_ctrl]` ordered by arrival time `t_arrival`."""
        t_min = max(0.0, t_ctrl - self.window_s)
        vis = [ev for ev in self._events if (ev[1] <= t_ctrl + 1e-12 and ev[0] >= t_min - 1e-9)]
        if not vis:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros((0, SENSOR_DIM), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
            )
        vis.sort(key=lambda x: (x[1], x[2]))
        if len(vis) > 108:
            vis = vis[-108:]
        t_cap = np.array([x[0] for x in vis], dtype=np.float64)
        vals = np.stack([x[3] for x in vis], axis=0)
        srcs = np.array([x[2] for x in vis], dtype=np.int64)
        w = compute_local_measure_dt_safe(t_cap - t_min, srcs, max(t_ctrl - t_min, 0.02))
        return t_cap, vals, srcs, w


def collect_expert_demonstrations(
    task: str,
    n_episodes: int,
    base_seed: int,
    dart_noise_std: float = 0.0,
) -> list[dict[str, Any]]:
    """Roll out MuJoCo expert trajectories once, storing 500 Hz snapshots & time-aligned corrective labels."""
    env = MuJoCoArmWorkcell(task)
    episodes: list[dict[str, Any]] = []
    successes = 0
    for ep in range(n_episodes):
        ep_seed = base_seed + ep * 17
        noise_rng = np.random.default_rng(ep_seed * 31 + 5)
        use_dart = dart_noise_std > 0.0 and (ep % 3 != 0)
        snap0 = env.reset_episode(ep_seed)
        sub_times: list[float] = [0.0]
        sub_snaps: list[dict[str, np.ndarray]] = [snap0]
        ctrl_times: list[float] = []
        ctrl_targets: list[np.ndarray] = []

        cur_snap = snap0
        for step in range(env.n_ctrl_steps):
            t_now = step * env.dt_ctrl
            # Exact causal label at t_now: true physical state at t_now + corrective expert action at t_now!
            act_clean = np.clip(env.expert_action_delta_q(cur_snap), -1.0, 1.0)
            ctrl_times.append(t_now)
            ctrl_targets.append(np.concatenate([cur_snap["state_target"], act_clean]))

            if use_dart:
                act_exec = act_clean.copy()
                act_exec[:4] = np.clip(act_exec[:4] + noise_rng.normal(0.0, dart_noise_std, size=4), -1.0, 1.0)
            else:
                act_exec = act_clean
            env.apply_action_to_ctrl(act_exec)

            for sub in range(env.substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * env.dt_ctrl + (sub + 1) * env.dt_sim
                sub_times.append(t_sub)
                sub_snaps.append(env.read_physical_snapshot())

            cur_snap = sub_snaps[-1]

        ep_res = env.check_episode_success(sub_snaps)
        successes += int(ep_res["success"])
        episodes.append(
            {
                "ep_seed": ep_seed,
                "sub_times": sub_times,
                "sub_snaps": sub_snaps,
                "ctrl_times": ctrl_times,
                "ctrl_targets": ctrl_targets,
                "expert_success": ep_res["success"],
            }
        )
    print(f"[Exp013-C {task}] Collected {n_episodes} expert episodes (oracle success={successes}/{n_episodes})")
    return episodes


class ArmAsyncImitationDataset(Dataset):
    """Derives paired `T3a` multi-rate asynchronous control windows from MuJoCo expert episodes."""

    def __init__(
        self,
        episodes: list[dict[str, Any]],
        seed: int,
        windows_per_ep: int = 12,
        paired_view: bool = True,
    ) -> None:
        super().__init__()
        self.paired_view = paired_view
        rng = np.random.default_rng(seed)
        self.samples: list[dict[str, Any]] = []

        for ep_idx, ep in enumerate(episodes):
            n_ctrl = len(ep["ctrl_times"])
            chosen_steps = rng.choice(np.arange(0, n_ctrl), size=min(windows_per_ep, n_ctrl), replace=False)
            c1 = TRAIN_SENSOR_CONDITIONS[int(rng.integers(0, len(TRAIN_SENSOR_CONDITIONS)))]
            c2 = TRAIN_SENSOR_CONDITIONS[int(rng.integers(0, len(TRAIN_SENSOR_CONDITIONS)))]

            buf1 = OnlineCausalSensorBuffer(c1, seed=seed * 100 + ep_idx * 2)
            buf2 = OnlineCausalSensorBuffer(c2, seed=seed * 100 + ep_idx * 2 + 1) if paired_view else None

            chosen_set = set(int(s) for s in chosen_steps)
            sub_ptr = 0
            sub_times = ep["sub_times"]
            sub_snaps = ep["sub_snaps"]

            for c_step in range(n_ctrl):
                t_ctrl = ep["ctrl_times"][c_step]
                while sub_ptr < len(sub_times) and sub_times[sub_ptr] <= t_ctrl + 1e-12:
                    buf1.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
                    if buf2 is not None:
                        buf2.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
                    sub_ptr += 1

                if c_step in chosen_set:
                    t1, v1, s1, w1 = buf1.query_causal_window(t_ctrl)
                    rec: dict[str, Any] = {
                        "times": torch.from_numpy(t1.astype(np.float32)),
                        "vals": torch.from_numpy(v1.astype(np.float32)),
                        "source_ids": torch.from_numpy(s1.astype(np.int64)),
                        "weights": torch.from_numpy(w1.astype(np.float32)),
                        "q_times": torch.tensor([t_ctrl], dtype=torch.float32),
                        "q_targets": torch.from_numpy(ep["ctrl_targets"][c_step][None, :].astype(np.float32)),
                    }
                    if buf2 is not None:
                        t2, v2, s2, w2 = buf2.query_causal_window(t_ctrl)
                        rec.update(
                            {
                                "pair_times": torch.from_numpy(t2.astype(np.float32)),
                                "pair_vals": torch.from_numpy(v2.astype(np.float32)),
                                "pair_source_ids": torch.from_numpy(s2.astype(np.int64)),
                                "pair_weights": torch.from_numpy(w2.astype(np.float32)),
                            }
                        )
                    self.samples.append(rec)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_arm_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(items)
    d_out = int(items[0]["q_targets"].shape[-1])
    max_n = max(len(it["times"]) for it in items)
    alloc_n = max(max_n, 1)

    times = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    vals = torch.zeros((bsz, alloc_n, SENSOR_DIM), dtype=torch.float32)
    src = torch.zeros((bsz, alloc_n), dtype=torch.long)
    w = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    mask = torch.zeros((bsz, alloc_n), dtype=torch.bool)
    qt = torch.zeros((bsz, 1), dtype=torch.float32)
    qy = torch.zeros((bsz, 1, d_out), dtype=torch.float32)

    for b, it in enumerate(items):
        n = len(it["times"])
        if n > 0:
            if isinstance(it["times"], torch.Tensor):
                times[b, :n] = it["times"]
                vals[b, :n] = it["vals"]
                src[b, :n] = it["source_ids"]
                w[b, :n] = it["weights"]
            else:
                times[b, :n] = torch.from_numpy(it["times"].astype(np.float32))
                vals[b, :n] = torch.from_numpy(it["vals"].astype(np.float32))
                src[b, :n] = torch.from_numpy(it["source_ids"].astype(np.int64))
                w[b, :n] = torch.from_numpy(it["weights"].astype(np.float32))
            mask[b, :n] = True
        qt[b] = it["q_times"] if isinstance(it["q_times"], torch.Tensor) else torch.from_numpy(it["q_times"].astype(np.float32))
        qy[b] = it["q_targets"] if isinstance(it["q_targets"], torch.Tensor) else torch.from_numpy(it["q_targets"].astype(np.float32))

    out = {
        "times": times,
        "vals": vals,
        "source_ids": src,
        "weights": w,
        "valid_mask": mask,
        "q_times": qt,
        "q_targets": qy,
    }
    if "pair_times" in items[0]:
        max_n2 = max(len(it["pair_times"]) for it in items)
        alloc_n2 = max(max_n2, 1)
        pt = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pv = torch.zeros((bsz, alloc_n2, SENSOR_DIM), dtype=torch.float32)
        ps = torch.zeros((bsz, alloc_n2), dtype=torch.long)
        pw = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pm = torch.zeros((bsz, alloc_n2), dtype=torch.bool)
        for b, it in enumerate(items):
            n2 = len(it["pair_times"])
            if n2 > 0:
                if isinstance(it["pair_times"], torch.Tensor):
                    pt[b, :n2] = it["pair_times"]
                    pv[b, :n2] = it["pair_vals"]
                    ps[b, :n2] = it["pair_source_ids"]
                    pw[b, :n2] = it["pair_weights"]
                else:
                    pt[b, :n2] = torch.from_numpy(it["pair_times"].astype(np.float32))
                    pv[b, :n2] = torch.from_numpy(it["pair_vals"].astype(np.float32))
                    ps[b, :n2] = torch.from_numpy(it["pair_source_ids"].astype(np.int64))
                    pw[b, :n2] = torch.from_numpy(it["pair_weights"].astype(np.float32))
                pm[b, :n2] = True
        out.update({"pair_times": pt, "pair_vals": pv, "pair_source_ids": ps, "pair_weights": pw, "pair_valid_mask": pm})
    return out


@torch.no_grad()
def evaluate_closed_loop_condition(
    model: torch.nn.Module,
    task: str,
    cond: ArmSensorCondition,
    n_eval_episodes: int,
    eval_base_seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Run lockstep batched 3D MuJoCo closed-loop rollouts across `n_eval_episodes` matched initial states."""
    model.eval()
    d_out = task_model_out_dim(task)
    envs = [MuJoCoArmWorkcell(task) for _ in range(n_eval_episodes)]
    bufs: list[OnlineCausalSensorBuffer] = []
    snaps_hists: list[list[dict[str, np.ndarray]]] = []

    for ep in range(n_eval_episodes):
        ep_seed = eval_base_seed + ep * 29
        snap0 = envs[ep].reset_episode(ep_seed)
        buf = OnlineCausalSensorBuffer(cond, seed=ep_seed * 13 + 7, window_s=ARM_WINDOW_S)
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

        for ep in range(n_eval_episodes):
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
        out_vecs = pred[:, 0, :].cpu().numpy()  # [B, d_out]

        est_preds.append(out_vecs[:, :STATE_TARGET_DIM])
        est_trues.append(np.stack(step_trues, axis=0))

        for ep in range(n_eval_episodes):
            env = envs[ep]
            buf = bufs[ep]
            env.apply_action_to_ctrl(out_vecs[ep, STATE_TARGET_DIM:])
            for sub in range(substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * dt_ctrl + (sub + 1) * dt_sim
                snap = env.read_physical_snapshot()
                snaps_hists[ep].append(snap)
                buf.ingest_snapshot(t_sub, snap)

    successes = 0
    final_errs: list[float] = []
    for ep in range(n_eval_episodes):
        res = envs[ep].check_episode_success(snaps_hists[ep])
        successes += int(res["success"])
        final_errs.append(float(res["final_err_m"]))

    return {
        "success_rate": float(successes / max(n_eval_episodes, 1)),
        "mean_final_err_m": float(np.mean(final_errs)),
        "online_state_est_nrmse": nrmse(np.concatenate(est_preds, axis=0), np.concatenate(est_trues, axis=0)),
    }


def run_exp013c_mujoco_arm(
    work_dir: Any,
    ledger_path: Any,
    device: torch.device,
    seeds: list[int],
    tasks: tuple[str, ...],
    n_train_eps: int,
    n_val_eps: int,
    n_eval_eps: int,
    windows_per_ep: int,
    epochs: int,
    batch_size: int,
    resume: bool,
    completed: set[str],
    gpu_info: dict[str, str],
    git_commit: str,
) -> dict[str, Any]:
    oracle_stats: dict[str, Any] = {}
    records: list[dict[str, Any]] = []
    task_seed_offsets = {"reach": 91000, "push": 95000, "grasp": 98000}

    for task in tasks:
        t_seed_offset = task_seed_offsets[task]
        d_out = task_model_out_dim(task)
        tr_eps = collect_expert_demonstrations(task, n_train_eps, base_seed=t_seed_offset, dart_noise_std=0.14)
        va_eps = collect_expert_demonstrations(task, n_val_eps, base_seed=t_seed_offset + 50000, dart_noise_std=0.0)
        eval_test_eps = collect_expert_demonstrations(
            task, n_eval_eps, base_seed=t_seed_offset + 90000, dart_noise_std=0.0
        )
        oracle_stats[task] = {
            "n_eval_episodes": n_eval_eps,
            "oracle_fullstate_success_rate": float(np.mean([e["expert_success"] for e in eval_test_eps])),
        }

        va_ds = ArmAsyncImitationDataset(va_eps, seed=t_seed_offset + 11, windows_per_ep=windows_per_ep, paired_view=False)
        va_ldr = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_arm_batch)

        for seed in seeds:
            tr_ds = ArmAsyncImitationDataset(
                tr_eps, seed=t_seed_offset + seed, windows_per_ep=windows_per_ep, paired_view=True
            )
            for arch in EXP013_MODELS:
                unit_id = f"exp013c_{task}__{arch}__s{seed}"
                if resume and unit_id in completed:
                    print(f"[Exp013-C {task}] Skipping completed {unit_id}")
                    continue

                print(f"\n[Exp013-C {task}] Training {unit_id} (samples={len(tr_ds)})...")
                set_seed(seed)
                model = build_exp013_model(
                    arch,
                    d_in=SENSOR_DIM,
                    d_out=d_out,
                    n_active_sources=3,
                    source_slices=ARM_SOURCE_SLICES,
                    window_s=ARM_WINDOW_S,
                    grid_steps=ARM_GRID_STEPS,
                ).to(device)
                n_params = count_parameters(model)

                gen = torch.Generator()
                gen.manual_seed(seed * 1000 + {"reach": 13, "push": 31, "grasp": 47}[task])
                tr_ldr = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_arm_batch)

                lr_eff = 1.4e-3 if batch_size >= 128 else 1e-3
                opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
                ckpt_dir = work_dir / f"checkpoints_13c_{task}" / unit_id
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                best_ckpt = ckpt_dir / "ckpt_best.pt"
                best_val = float("inf")
                steps = 0
                t0 = time.perf_counter()

                for ep in range(epochs):
                    model.train()
                    for batch in tr_ldr:
                        b = move_batch(batch, device)
                        opt.zero_grad(set_to_none=True)
                        y_st = b["q_targets"][:, :, :STATE_TARGET_DIM]
                        y_ac = b["q_targets"][:, :, STATE_TARGET_DIM:]
                        p1, _, _ = forward_model_safe(model, b)
                        l1 = 0.5 * (
                            F.mse_loss(p1[:, :, :STATE_TARGET_DIM], y_st)
                            + 4.0 * F.mse_loss(p1[:, :, STATE_TARGET_DIM:], y_ac)
                        )
                        l1.backward()
                        b2 = {
                            "times": b["pair_times"],
                            "vals": b["pair_vals"],
                            "source_ids": b["pair_source_ids"],
                            "weights": b["pair_weights"],
                            "valid_mask": b["pair_valid_mask"],
                            "q_times": b["q_times"],
                            "q_targets": b["q_targets"],
                        }
                        p2, _, _ = forward_model_safe(model, b2)
                        l2 = 0.5 * (
                            F.mse_loss(p2[:, :, :STATE_TARGET_DIM], y_st)
                            + 4.0 * F.mse_loss(p2[:, :, STATE_TARGET_DIM:], y_ac)
                        )
                        l2.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        steps += 1
                    sched.step()

                    if (ep + 1) % 4 == 0 or (ep + 1) == epochs:
                        model.eval()
                        v_losses = []
                        with torch.no_grad():
                            for vb in va_ldr:
                                b = move_batch(vb, device)
                                vp, _, _ = forward_model_safe(model, b)
                                v_losses.append(float(F.mse_loss(vp, b["q_targets"]).item()))
                        cur_v = float(np.mean(v_losses))
                        if cur_v < best_val:
                            best_val = cur_v
                            atomic_save_torch(best_ckpt, {"epoch": ep, "steps": steps, "model": model.state_dict()})

                if best_ckpt.exists():
                    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False)["model"])
                train_wall = time.perf_counter() - t0

                t_ev0 = time.perf_counter()
                cond_results: dict[str, Any] = {}
                for cond in EVAL_SENSOR_CONDITIONS:
                    cond_results[cond.cond_id] = evaluate_closed_loop_condition(
                        model=model,
                        task=task,
                        cond=cond,
                        n_eval_episodes=n_eval_eps,
                        eval_base_seed=t_seed_offset + 90000,
                        device=device,
                    )
                eval_wall = time.perf_counter() - t_ev0

                c0_sr = cond_results["C0_train_freq"]["success_rate"]
                for cr in cond_results.values():
                    cr["delta_success_vs_train_freq"] = float(cr["success_rate"] - c0_sr)

                rec = {
                    "exp": "Exp013C_MuJoCoArm",
                    "task": task,
                    "unit_id": unit_id,
                    "arch": arch,
                    "seed": seed,
                    "n_params": n_params,
                    "trained_param_sha256": state_dict_sha256(model),
                    "git_commit": git_commit,
                    "gpu": gpu_info,
                    "status": "completed",
                    "train": {
                        "best_val_mse": best_val,
                        "total_steps": steps,
                        "train_wall_s": train_wall,
                        "eval_wall_s": eval_wall,
                    },
                    "closed_loop": cond_results,
                }
                append_jsonl(ledger_path, rec)
                records.append(rec)
                print(
                    f"[Exp013-C {task}] DONE {unit_id} (train={train_wall:.1f}s, eval={eval_wall:.1f}s): "
                    f"C0_SR={c0_sr*100:.1f}%, "
                    f"C1_SparseVis={cond_results['C1_unseen_sparse_vision']['success_rate']*100:.1f}% "
                    f"(est={cond_results['C1_unseen_sparse_vision']['online_state_est_nrmse']:.3f}), "
                    f"C4_DelayOOO={cond_results['C4_unseen_delay_ooo']['success_rate']*100:.1f}%, "
                    f"C5_Blackout={cond_results['C5_mid_episode_blackout']['success_rate']*100:.1f}%"
                )

    return {"oracle_stats": oracle_stats, "n_new_records": len(records)}
