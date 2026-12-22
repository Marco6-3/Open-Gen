"""Exp009 scalable native int64-ns 3D MuJoCo dataset builder & sealed benchmark generator.

Extends Exp008's Panda MuJoCo schema without modifying ``exp008/``:
  - Generates expanded MJCF assets into ``<cache_dir>/exp009_assets/`` (pads 6/8/11/14/17/20/25/30 mm;
    workpiece shapes box/cylinder/ellipsoid).
  - Randomizes S1 stiffness (450-1800 N/m), damping (35-140 Ns/m), contact solref (0.008-0.050 s),
    low/high friction, multi-pulse 3D normal+tangential disturbances (2.0-8.5 N).
  - Randomizes S2 mass (0.06-0.38 kg), friction (0.30-1.05), CoM offset, yaw (-48..48 deg),
    shape (box/cylinder/ellipsoid), and pad width.
  - Supports multi-rate force sampling {50, 100, 200, 250} Hz, monotonic non-uniform sample clock
    jitter (sigma 0-2.5 ms), delay [10, 260] ms, log-normal/uniform arrival jitter, and
    Gilbert-Elliott burst + random packet drop.
  - Emits 100% ``exp008.timing_3d.load_packets_from_npz`` compatible ``.npz`` files and
    validates strict causality (``t_arrive_ns >= t_sample_ns``, ``ac_exec_ns >= ac_decide_ns``)
    and strict seed separation across splits and tiers.
  - Sets worker priority to ``BelowNormal`` so Socket 1 user jobs and GPU training are unaffected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

from exp008.dataset_builder import (
    _pack_events_npz,
    _sha256_file,
    validate_dataset_manifest,
)
from exp008.mjcf_assets import (
    PadSpec,
    _add_cameras_and_common_assets,
    _add_sensors,
    _configure_hand_sites_and_wrist_cam,
    _load_panda_tree,
    _parameterize_finger_pads,
    _tune_arm_actuators_for_precision,
    build_s1_flange_wipe_mjcf,
)
from exp008.mujoco_envs import (
    NS_PER_S,
    _apply_s1_scene_to_model,
    _apply_s2_scene_to_model,
    _dls_ik_step,
    _downward_rot_mat,
    _euler_xyz_to_mat,
    _extract_contact_force_between_sets,
    _mat_to_quat,
)

# Expanded synthetic pad variants (never modifies exp008/)
EXP009_PAD_SPECS: dict[str, PadSpec] = {
    "pad_6mm_extrap": PadSpec(name="pad_6mm_extrap", width_mm=6.0, split="heldout_extrap"),
    "pad_8mm": PadSpec(name="pad_8mm", width_mm=8.0, split="seen_train"),
    "pad_11mm": PadSpec(name="pad_11mm", width_mm=11.0, split="seen_train"),
    "pad_14mm_heldout": PadSpec(name="pad_14mm_heldout", width_mm=14.0, split="heldout_interp"),
    "pad_17mm_base": PadSpec(name="pad_17mm_base", width_mm=17.0, split="menagerie_ref"),
    "pad_20mm": PadSpec(name="pad_20mm", width_mm=20.0, split="seen_train"),
    "pad_25mm": PadSpec(name="pad_25mm", width_mm=25.0, split="seen_train"),
    "pad_30mm_extrap": PadSpec(name="pad_30mm_extrap", width_mm=30.0, split="heldout_extrap"),
}

SHAPES = ("box", "cylinder", "ellipsoid")


@dataclass(frozen=True)
class Exp009S1Spec:
    scene_id: str
    split: str
    stratum: str
    seed: int
    board_pos: tuple[float, float, float]
    tilt_roll_rad: float
    tilt_pitch_rad: float
    bump_x_local: float
    bump_y_local: float
    bump_height_m: float
    bump_radius_x_m: float
    bump_radius_y_m: float
    friction_low: float
    friction_high: float
    target_force_n: float
    sweep_half_len_m: float
    duration_s: float
    pass_offset_y_m: float
    # Expanded contact physics
    tip_stiffness: float = 900.0
    tip_damping: float = 75.0
    solref_tc: float = 0.045
    # Multi-pulse 3D disturbance (normal + tangential)
    pulse1_t_s: float = 0.90
    pulse1_dur_s: float = 0.10
    pulse1_fn: float = 3.5
    pulse1_ft: float = 1.0
    pulse2_t_s: float = 1.60
    pulse2_dur_s: float = 0.08
    pulse2_fn: float = 0.0
    pulse2_ft: float = 0.0
    # Sensor timing config recorded per scene
    force_hz: float = 100.0
    clock_jitter_ms: float = 0.0
    delay_s: float = 0.0
    jitter_max_s: float = 0.0
    drop_prob: float = 0.0
    burst_p_enter: float = 0.0
    burst_p_exit: float = 0.5


@dataclass(frozen=True)
class Exp009S2Spec:
    scene_id: str
    split: str
    stratum: str
    seed: int
    pad_name: str
    obj_shape: str
    obj_start_xy: tuple[float, float]
    obj_yaw_rad: float
    obj_half_size: tuple[float, float, float]
    obj_mass_kg: float
    obj_com_offset_x_m: float
    obj_friction: float
    solref_tc: float
    target_xy: tuple[float, float]
    lift_height_m: float
    grip_target_force_n: float
    disturb_t_s: float
    disturb_force_n: float
    duration_s: float = 2.8
    force_hz: float = 100.0
    clock_jitter_ms: float = 0.0
    delay_s: float = 0.0
    jitter_max_s: float = 0.0
    drop_prob: float = 0.0
    burst_p_enter: float = 0.0
    burst_p_exit: float = 0.5


def build_exp009_assets(assets_dir: Path, panda_dir: Path) -> dict[str, Any]:
    assets_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"s1_xml": "", "s2_xmls": {}}
    s1_xml = assets_dir / "panda_s1_exp009.xml"
    build_s1_flange_wipe_mjcf(s1_xml, panda_dir=panda_dir, timestep=0.001)
    meta["s1_xml"] = str(s1_xml)

    for pad_name, spec in EXP009_PAD_SPECS.items():
        for shape in SHAPES:
            out_path = assets_dir / f"panda_s2_{pad_name}_{shape}.xml"
            if not out_path.exists():
                tree, root = _load_panda_tree(panda_dir, timestep=0.001)
                root.set("model", f"panda_s2_{pad_name}_{shape}")
                _add_cameras_and_common_assets(root, table_z=0.0)
                _configure_hand_sites_and_wrist_cam(root)
                _parameterize_finger_pads(root, spec)
                _tune_arm_actuators_for_precision(root)
                _add_sensors(root, include_finger_sites=True)
                wb = root.find("worldbody")
                assert wb is not None
                tgt = ET.SubElement(wb, "body", {"name": "target_zone", "pos": "0.52 0.16 0.0005"})
                ET.SubElement(tgt, "geom", {
                    "name": "target_zone_vis", "type": "box", "size": "0.045 0.045 0.0005",
                    "contype": "0", "conaffinity": "0", "rgba": "0.18 0.72 0.32 0.55",
                })
                obj = ET.SubElement(wb, "body", {"name": "workpiece", "pos": "0.48 -0.06 0.025"})
                ET.SubElement(obj, "freejoint", {"name": "workpiece_free"})
                ET.SubElement(obj, "inertial", {
                    "pos": "0 0 0", "mass": "0.16", "diaginertia": "6.5e-5 6.5e-5 6.5e-5",
                })
                geom_size = "0.022 0.022 0.025" if shape != "cylinder" else "0.021 0.025"
                ET.SubElement(obj, "geom", {
                    "name": "workpiece_geom", "type": shape, "size": geom_size,
                    "condim": "4", "friction": "0.75 0.005 0.0001",
                    "solref": "0.015 1.2", "solimp": "0.85 0.96 0.002",
                    "material": "workpiece_mat",
                })
                key = root.find("./keyframe/key[@name='home']")
                assert key is not None
                key.set("qpos", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 0.04 0.04 0.48 -0.06 0.025 1 0 0 0")
                key.set("ctrl", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 255")
                ET.indent(tree, space="  ")
                tree.write(out_path, encoding="unicode", xml_declaration=False)
            meta["s2_xmls"][f"{pad_name}__{shape}"] = str(out_path)
    (assets_dir / "exp009_assets_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _apply_exp009_s1_physics(model: mujoco.MjModel, sc: Exp009S1Spec) -> tuple[int, set[int], set[int], np.ndarray, np.ndarray]:
    # Delegate board placement & friction via duck-typed call
    class _Shim:
        board_pos = sc.board_pos
        tilt_roll_rad = sc.tilt_roll_rad
        tilt_pitch_rad = sc.tilt_pitch_rad
        friction_low = sc.friction_low
        friction_high = sc.friction_high
        bump_x_local = sc.bump_x_local
        bump_y_local = sc.bump_y_local
        bump_radius_x_m = sc.bump_radius_x_m
        bump_radius_y_m = sc.bump_radius_y_m
        bump_height_m = sc.bump_height_m

    b_id, tip_geoms, board_geoms, r_board, n_world = _apply_s1_scene_to_model(model, _Shim())  # type: ignore[arg-type]
    j_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "wipe_tip_comp")
    model.jnt_stiffness[j_id] = sc.tip_stiffness
    dof_id = model.jnt_dofadr[j_id]
    model.dof_damping[dof_id] = sc.tip_damping
    for gid in board_geoms:
        model.geom_solref[gid, 0] = sc.solref_tc
    return b_id, tip_geoms, board_geoms, r_board, n_world


def _gen_monotonic_sample_times_ns(
    rng: random.Random,
    duration_s: float,
    hz: float,
    jitter_ms: float,
) -> set[int]:
    """Generate strictly monotonic non-uniform sample timestamps (rounded to 1 ms physics steps)."""
    period_s = 1.0 / hz
    out: set[int] = set()
    t = 0.0
    last_ms = -1
    sigma_s = jitter_ms / 1000.0
    while t < duration_s:
        if sigma_s > 0.0:
            jt = rng.gauss(0.0, sigma_s)
            jt = max(-0.4 * period_s, min(0.4 * period_s, jt))
        else:
            jt = 0.0
        ms = int(round((t + jt) * 1000.0))
        if ms <= last_ms:
            ms = last_ms + 1
        if ms * 0.001 < duration_s:
            out.add(ms * 1_000_000)
            last_ms = ms
        t += period_s
    return out


def _channel_emit(
    events: list[dict[str, Any]],
    episode_id: str,
    sensor: str,
    seq: int,
    t_sample_ns: int,
    payload: list[float],
    delay_s: float,
    jitter_max_s: float,
    drop_prob: float,
    in_burst: bool,
    rng: random.Random,
) -> None:
    if in_burst or (drop_prob > 0.0 and rng.random() < drop_prob):
        return
    if jitter_max_s > 0.0:
        if rng.random() < 0.35:
            # Heavy-tail log-normal-like jitter clipped to 2x jitter_max_s
            jit_s = min(2.0 * jitter_max_s, jitter_max_s * math.exp(rng.gauss(-0.6, 0.55)))
        else:
            jit_s = rng.uniform(0.0, jitter_max_s)
        jit_ns = int(round(jit_s * NS_PER_S))
    else:
        jit_ns = 0
    arr_ns = t_sample_ns + int(round(delay_s * NS_PER_S)) + jit_ns
    events.append({
        "episode_id": episode_id,
        "sensor": sensor,
        "seq": seq,
        "t_sample_ns": t_sample_ns,
        "t_arrive_ns": arr_ns,
        "payload": payload,
        "valid": True,
    })


def run_exp009_s1(sc: Exp009S1Spec, s1_xml: str) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_path(s1_xml)
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)
    _, tip_geoms, board_geoms, r_board, n_world = _apply_exp009_s1_physics(model, sc)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tool_tip_site")
    ik_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
    tool_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wipe_tool")
    board_origin = np.array(sc.board_pos, dtype=np.float64)
    q_ref = np.array([0.0, 0.15, 0.0, -2.05, 0.0, 2.20, 0.7854], dtype=np.float64)
    ee_target_mat = np.column_stack([r_board[:, 0], -r_board[:, 1], -n_world])

    p_start = board_origin + r_board @ np.array([-sc.sweep_half_len_m, sc.pass_offset_y_m, 0.025])
    for _ in range(14):
        mujoco.mj_forward(model, data)
        data.qpos[:7] = _dls_ik_step(model, data, ik_site, p_start, ee_target_mat, q_ref, max_dq=0.35)
    mujoco.mj_forward(model, data)
    init_z_off = -sc.target_force_n / max(sc.tip_stiffness, 200.0)
    p_touch = board_origin + r_board @ np.array([-sc.sweep_half_len_m, sc.pass_offset_y_m, 0.012 + init_z_off])
    for _ in range(120):
        data.ctrl[:7] = _dls_ik_step(model, data, ik_site, p_touch, ee_target_mat, q_ref, max_dq=0.06)
        mujoco.mj_step(model, data)

    rng = random.Random(sc.seed)
    force_times_ns = _gen_monotonic_sample_times_ns(rng, sc.duration_s, sc.force_hz, sc.clock_jitter_ms)
    n_steps = int(round(sc.duration_s / 0.001))
    events: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    seq_f = seq_p = seq_pos = seq_act = 0
    s_cur = 0.0
    z_off = init_z_off
    f_int = 0.0
    f_meas = sc.target_force_n
    in_burst = False
    f_errs, f_vals, contacts = [], [], []
    bins: set[int] = set()
    tang_vec = r_board[:, 0]
    kp = 0.00028 * (900.0 / max(sc.tip_stiffness, 300.0)) ** 0.55
    ki = 0.00008 * (900.0 / max(sc.tip_stiffness, 300.0)) ** 0.55

    for k in range(n_steps):
        t_ns = k * 1_000_000
        t_s = k * 0.001
        data.xfrc_applied[tool_bid, :] = 0.0
        fx = np.zeros(3, dtype=np.float64)
        if sc.pulse1_dur_s > 0.0 and sc.pulse1_t_s <= t_s < sc.pulse1_t_s + sc.pulse1_dur_s:
            fx += -sc.pulse1_fn * n_world + sc.pulse1_ft * tang_vec
        if sc.pulse2_dur_s > 0.0 and sc.pulse2_t_s <= t_s < sc.pulse2_t_s + sc.pulse2_dur_s:
            fx += -sc.pulse2_fn * n_world + sc.pulse2_ft * tang_vec
        data.xfrc_applied[tool_bid, :3] = fx

        if sc.burst_p_enter > 0.0 and (t_ns % 10_000_000 == 0):
            if in_burst:
                if rng.random() < sc.burst_p_exit:
                    in_burst = False
            else:
                if rng.random() < sc.burst_p_enter:
                    in_burst = True

        fn, ft, ncon = _extract_contact_force_between_sets(model, data, tip_geoms, board_geoms, n_world)
        wf = float(np.linalg.norm(data.sensor("wrist_force").data))
        tcp_w = data.site_xpos[tip_site]
        s_phys = float(((r_board.T @ (tcp_w - board_origin))[0] + sc.sweep_half_len_m) / max(2.0 * sc.sweep_half_len_m, 1e-6))

        if t_ns in force_times_ns:
            f_noisy = max(0.0, fn + rng.gauss(0.0, 0.05))
            f_meas = f_noisy
            _channel_emit(
                events, sc.scene_id, "force", seq_f, t_ns, [f_noisy, ft, wf],
                sc.delay_s, sc.jitter_max_s, sc.drop_prob, in_burst, rng,
            )
            seq_f += 1
        if t_ns % 20_000_000 == 0:
            qp = [float(data.qpos[j] + rng.gauss(0.0, 0.001)) for j in range(7)] + [float(data.qvel[j]) for j in range(7)]
            _channel_emit(
                events, sc.scene_id, "proprio", seq_p, t_ns, qp,
                sc.delay_s, sc.jitter_max_s, sc.drop_prob, in_burst, rng,
            )
            seq_p += 1
        if t_ns % 50_000_000 == 0:
            pw = [float(tcp_w[j] + rng.gauss(0.0, 0.002)) for j in range(3)] + [s_phys, sc.target_force_n]
            _channel_emit(
                events, sc.scene_id, "pos", seq_pos, t_ns, pw,
                sc.delay_s, sc.jitter_max_s, sc.drop_prob, in_burst, rng,
            )
            seq_pos += 1

        if t_ns % 50_000_000 == 0:
            ds = 1.0 / (sc.duration_s * 20.0)
            err = sc.target_force_n - f_meas
            f_int = float(np.clip(f_int + err * 0.05, -0.025, 0.025))
            dz = float(np.clip(-kp * err - ki * f_int, -0.0022, 0.0022))
            actions.append({
                "episode_id": sc.scene_id, "seq": seq_act,
                "t_decide_ns": t_ns, "t_execute_ns": t_ns + int(round(sc.delay_s * NS_PER_S)),
                "cmd": [ds, 0.0, dz, 0.0, 0.0, 0.0, 0.0, 0.0],
                "applied": [ds, 0.0, dz, 0.0, 0.0, 0.0, 0.0, 0.0],
            })
            seq_act += 1
            s_cur = float(np.clip(s_cur + ds, 0.0, 1.08))
            z_off = float(np.clip(z_off + dz, -0.028, 0.024))
        elif t_ns % 10_000_000 == 0:
            err = sc.target_force_n - f_meas
            z_off = float(np.clip(z_off - 0.35 * kp * err, -0.028, 0.024))

        if k % 5 == 0:
            xl = -sc.sweep_half_len_m + 2.0 * sc.sweep_half_len_m * s_cur
            pd = board_origin + r_board @ np.array([xl, sc.pass_offset_y_m, 0.012 + z_off])
            data.ctrl[:7] = _dls_ik_step(model, data, ik_site, pd, ee_target_mat, q_ref, gain_pos=1.2, max_dq=0.08)
        mujoco.mj_step(model, data)

        if t_ns % 10_000_000 == 0:
            fn_p, _, nc_p = _extract_contact_force_between_sets(model, data, tip_geoms, board_geoms, n_world)
            f_vals.append(fn_p)
            f_errs.append(fn_p - sc.target_force_n)
            contacts.append(nc_p > 0 and fn_p >= 0.5)
            if 0.0 <= s_phys <= 1.0 and nc_p > 0 and fn_p >= 0.5:
                bins.add(min(7, max(0, int(s_phys * 8))))

    ea = np.array(f_errs, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(ea * ea)))
    cov = float(np.mean(contacts))
    succ = bool(rmse <= 4.0 and cov >= 0.65 and (len(bins) / 8.0) >= 0.75)
    return {
        "scene_id": sc.scene_id,
        "split": sc.split,
        "duration_s": sc.duration_s,
        "success": succ,
        "supervision_eligible": succ,
        "force_rmse_n": rmse,
        "peak_force_n": float(np.max(f_vals)),
        "events": events,
        "actions": actions,
        "max_slip_mm": 0.0,
    }


def run_exp009_s2(sc: Exp009S2Spec, s2_xml: str) -> dict[str, Any]:
    model = mujoco.MjModel.from_xml_path(s2_xml)
    model.opt.timestep = 0.001
    data = mujoco.MjData(model)

    class _Shim:
        obj_half_size = sc.obj_half_size
        obj_friction = sc.obj_friction
        obj_mass_kg = sc.obj_mass_kg
        obj_com_offset_x_m = sc.obj_com_offset_x_m
        target_xy = sc.target_xy

    obj_body, obj_geom, _, lp_g, rp_g, obj_g = _apply_s2_scene_to_model(model, _Shim())  # type: ignore[arg-type]
    if sc.obj_shape == "cylinder":
        r = 0.5 * (sc.obj_half_size[0] + sc.obj_half_size[1])
        model.geom_size[obj_geom] = np.array([r, sc.obj_half_size[2], 0.0], dtype=np.float64)
    model.geom_solref[obj_geom, 0] = sc.solref_tc

    tcp_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
    q_ref = np.array([0.0, 0.15, 0.0, -2.05, 0.0, 2.20, 0.7854], dtype=np.float64)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    j_adr = model.body_jntadr[obj_body]
    q_adr = model.jnt_qposadr[j_adr]
    sx, sy = sc.obj_start_xy
    tx, ty = sc.target_xy
    hz = sc.obj_half_size[2]
    data.qpos[q_adr : q_adr + 3] = np.array([sx, sy, hz + 0.0002], dtype=np.float64)
    data.qpos[q_adr + 3 : q_adr + 7] = _mat_to_quat(_euler_xyz_to_mat(0.0, 0.0, sc.obj_yaw_rad))
    data.qpos[7:9] = [0.04, 0.04]
    data.ctrl[7] = 255.0

    mat_start = _downward_rot_mat(sc.obj_yaw_rad)
    mat_goal = _downward_rot_mat(0.0)
    p_above = np.array([sx, sy, hz + 0.13], dtype=np.float64)
    for _ in range(14):
        mujoco.mj_forward(model, data)
        data.qpos[:7] = _dls_ik_step(model, data, tcp_site, p_above, mat_start, q_ref, max_dq=0.35)
    mujoco.mj_forward(model, data)

    rng = random.Random(sc.seed)
    force_times_ns = _gen_monotonic_sample_times_ns(rng, sc.duration_s, sc.force_hz, sc.clock_jitter_ms)
    n_steps = int(round(sc.duration_s / 0.001))
    events: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    seq_f = seq_p = seq_pos = seq_act = 0
    in_burst = False
    grasp_z = hz + 0.002
    lift_z = grasp_z + sc.lift_height_m
    f_vals, f_errs = [], []
    max_z = hz
    max_slip = 0.0
    grip_ref_pos: np.ndarray | None = None
    prev_p = p_above.copy()
    closed_any = False
    released_end = False

    for k in range(n_steps):
        t_ns = k * 1_000_000
        t_s = k * 0.001
        data.xfrc_applied[obj_body, :] = 0.0
        if sc.disturb_t_s <= t_s < sc.disturb_t_s + 0.10:
            data.xfrc_applied[obj_body, :3] = np.array([sc.disturb_force_n, 0.0, 0.0], dtype=np.float64)

        if sc.burst_p_enter > 0.0 and (t_ns % 10_000_000 == 0):
            in_burst = (rng.random() >= sc.burst_p_exit) if in_burst else (rng.random() < sc.burst_p_enter)

        if t_s < 0.45:
            u = t_s / 0.45
            p_des = np.array([sx, sy, (hz + 0.13) * (1 - u) + grasp_z * u])
            m_des = mat_start
            g_ctrl = 255.0
        elif t_s < 0.78:
            p_des = np.array([sx, sy, grasp_z])
            m_des = mat_start
            g_ctrl = 0.0
            closed_any = True
        elif t_s < 1.25:
            u = (t_s - 0.78) / 0.47
            p_des = np.array([sx, sy, grasp_z * (1 - u) + lift_z * u])
            m_des = mat_start
            g_ctrl = 0.0
        elif t_s < 1.95:
            u = (t_s - 1.25) / 0.70
            p_des = np.array([sx * (1 - u) + tx * u, sy * (1 - u) + ty * u, lift_z])
            m_des = _downward_rot_mat(sc.obj_yaw_rad * (1 - u))
            g_ctrl = 0.0
        elif t_s < 2.25:
            u = (t_s - 1.95) / 0.30
            p_des = np.array([tx, ty, lift_z * (1 - u) + (grasp_z + 0.008) * u])
            m_des = mat_goal
            g_ctrl = 0.0
        elif t_s < 2.50:
            p_des = np.array([tx, ty, grasp_z + 0.015])
            m_des = mat_goal
            g_ctrl = 255.0
            released_end = True
        else:
            p_des = np.array([tx, ty, hz + 0.11])
            m_des = mat_goal
            g_ctrl = 255.0

        fn_l, ft_l, nc_l = _extract_contact_force_between_sets(model, data, lp_g, obj_g)
        fn_r, ft_r, nc_r = _extract_contact_force_between_sets(model, data, rp_g, obj_g)
        fn_g = 0.5 * (fn_l + fn_r)
        ft_g = 0.5 * (ft_l + ft_r)
        wf = float(np.linalg.norm(data.sensor("wrist_force").data))
        tcp_w = data.site_xpos[tcp_site]
        obj_p = data.qpos[q_adr : q_adr + 3]
        max_z = max(max_z, float(obj_p[2]))
        if 0.85 <= t_s <= 2.10 and nc_l > 0 and nc_r > 0:
            rel = obj_p - tcp_w
            if grip_ref_pos is None:
                grip_ref_pos = rel.copy()
            else:
                max_slip = max(max_slip, float(np.linalg.norm(rel - grip_ref_pos) * 1000.0))

        if t_ns in force_times_ns:
            f_noisy = max(0.0, fn_g + rng.gauss(0.0, 0.05))
            _channel_emit(
                events, sc.scene_id, "force", seq_f, t_ns, [f_noisy, ft_g, wf],
                sc.delay_s, sc.jitter_max_s, sc.drop_prob, in_burst, rng,
            )
            seq_f += 1
        if t_ns % 20_000_000 == 0:
            qp = [float(data.qpos[j]) for j in range(7)] + [float(data.qvel[j]) for j in range(7)]
            _channel_emit(
                events, sc.scene_id, "proprio", seq_p, t_ns, qp,
                sc.delay_s, sc.jitter_max_s, sc.drop_prob, in_burst, rng,
            )
            seq_p += 1
        if t_ns % 50_000_000 == 0:
            pw = [float(tcp_w[j]) for j in range(3)] + [min(1.0, t_s / sc.duration_s), sc.grip_target_force_n]
            _channel_emit(
                events, sc.scene_id, "pos", seq_pos, t_ns, pw,
                sc.delay_s, sc.jitter_max_s, sc.drop_prob, in_burst, rng,
            )
            seq_pos += 1
        if t_ns % 50_000_000 == 0:
            dp = p_des - prev_p
            prev_p = p_des.copy()
            g_norm = g_ctrl / 255.0
            actions.append({
                "episode_id": sc.scene_id, "seq": seq_act,
                "t_decide_ns": t_ns, "t_execute_ns": t_ns + int(round(sc.delay_s * NS_PER_S)),
                "cmd": [float(dp[0]), float(dp[1]), float(dp[2]), 0.0, g_norm, 0.0, 0.0, 0.0],
                "applied": [float(dp[0]), float(dp[1]), float(dp[2]), 0.0, g_norm, 0.0, 0.0, 0.0],
            })
            seq_act += 1

        if k % 5 == 0:
            data.ctrl[:7] = _dls_ik_step(model, data, tcp_site, p_des, m_des, q_ref, gain_pos=1.2, max_dq=0.08)
        data.ctrl[7] = g_ctrl
        mujoco.mj_step(model, data)

        if t_ns % 10_000_000 == 0:
            f_vals.append(fn_g)
            f_errs.append(fn_g - sc.grip_target_force_n)

    obj_final = data.qpos[q_adr : q_adr + 3]
    place_err = float(math.hypot(float(obj_final[0] - tx), float(obj_final[1] - ty)))
    lift_gain = max_z - hz
    succ = bool(closed_any and released_end and lift_gain >= 0.045 and place_err <= 0.065)
    return {
        "scene_id": sc.scene_id,
        "split": sc.split,
        "duration_s": sc.duration_s,
        "success": succ,
        "supervision_eligible": succ,
        "force_rmse_n": float(np.sqrt(np.mean(np.square(f_errs)))),
        "peak_force_n": float(np.max(f_vals)),
        "events": events,
        "actions": actions,
        "max_slip_mm": max_slip,
        "place_error_m": place_err,
        "lift_gain_m": lift_gain,
    }


def _set_below_normal_priority() -> None:
    try:
        import psutil
        p = psutil.Process(os.getpid())
        if sys.platform == "win32":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(10)
    except Exception:
        pass


def _worker(job: tuple[str, dict[str, Any], str, str]) -> dict[str, Any]:
    _set_below_normal_priority()
    task, sc_dict, xml_path, out_file = job
    out_p = Path(out_file)
    if out_p.exists() and out_p.stat().st_size > 200:
        try:
            d = np.load(out_p)
            if len(d["sensor_ids"]) > 0 and len(d["ac_cmd"]) > 0 and not np.any(d["t_arrive_ns"] < d["t_sample_ns"]):
                f_mask = d["sensor_ids"] == 0
                f_vals = d["payload"][f_mask, 0] if np.any(f_mask) else np.zeros(1)
                tgt = float(sc_dict.get("target_force_n", sc_dict.get("grip_target_force_n", 8.0)))
                rmse = float(np.sqrt(np.mean((f_vals - tgt) ** 2)))
                succ = bool(rmse <= 4.0) if task == "S1" else bool(np.any(d["ac_cmd"][:, 4] < 0.5) and np.max(f_vals) >= 0.5)
                return {
                    "episode_id": sc_dict["scene_id"], "split": sc_dict["split"], "stratum": sc_dict["stratum"],
                    "path": str(out_p), "n_events": int(len(d["sensor_ids"])), "n_actions": int(len(d["ac_cmd"])),
                    "duration_s": float(sc_dict["duration_s"]), "success": succ, "supervision_eligible": succ,
                    "force_rmse_n": rmse, "peak_force_n": float(np.max(f_vals)),
                    "native_clock_present": True, "force_valid": True, "source": "exp009_mujoco_native",
                    "task": task, "pad_name": sc_dict.get("pad_name", "flange_tool"),
                    "obj_shape": sc_dict.get("obj_shape", "none"), "seed": int(sc_dict["seed"]),
                    "force_hz": float(sc_dict["force_hz"]), "tip_stiffness": float(sc_dict.get("tip_stiffness", 0.0)),
                    "max_slip_mm": 0.0, "resumed": True,
                }
        except Exception:
            pass
    if task == "S1":
        sc = Exp009S1Spec(**sc_dict)
        ep = run_exp009_s1(sc, xml_path)
    else:
        sc = Exp009S2Spec(**sc_dict)
        ep = run_exp009_s2(sc, xml_path)
    rec = _pack_events_npz(ep, out_p)
    rec.update({
        "task": task,
        "stratum": sc_dict["stratum"],
        "pad_name": sc_dict.get("pad_name", "flange_tool"),
        "obj_shape": sc_dict.get("obj_shape", "none"),
        "seed": int(sc_dict["seed"]),
        "force_hz": float(sc_dict["force_hz"]),
        "clock_jitter_ms": float(sc_dict["clock_jitter_ms"]),
        "tip_stiffness": float(sc_dict.get("tip_stiffness", 0.0)),
        "solref_tc": float(sc_dict.get("solref_tc", 0.0)),
        "max_slip_mm": float(ep.get("max_slip_mm", 0.0)),
        "source": "exp009_mujoco_native",
    })
    return rec


def _sample_exp009_s1(rng: random.Random, scene_id: str, split: str, stratum: str, seed: int) -> Exp009S1Spec:
    extrap = split in ("heldout_extrap", "sealed_test")
    if stratum == "high_delay_240ms":
        delay_s, jit_s, drop_p, bp_e, bp_x, f_hz, cj = 0.240, 0.015, 0.0, 0.0, 0.5, 100.0, 0.0
    elif stratum == "burst_drop_blackout":
        delay_s, jit_s, drop_p, bp_e, bp_x, f_hz, cj = 0.040, 0.030, 0.15, 0.18, 0.28, 100.0, 0.5
    elif stratum == "rate_shift_clock_jitter":
        f_hz = rng.choice([50.0, 200.0, 250.0])
        delay_s, jit_s, drop_p, bp_e, bp_x, cj = 0.040, 0.025, 0.20, 0.05, 0.4, rng.uniform(0.8, 2.5)
    elif stratum == "nominal_async":
        delay_s, jit_s, drop_p, bp_e, bp_x, f_hz, cj = 0.040, 0.035, 0.35, 0.0, 0.5, 100.0, 0.0
    else:
        f_hz = rng.choice([100.0, 100.0, 200.0, 50.0, 250.0]) if not extrap else rng.choice([50.0, 100.0, 200.0, 250.0])
        delay_s = rng.uniform(0.010, 0.120) if not extrap else rng.uniform(0.040, 0.260)
        jit_s = rng.uniform(0.0, 0.040)
        drop_p = rng.uniform(0.0, 0.35)
        bp_e = rng.uniform(0.0, 0.10)
        bp_x = rng.uniform(0.25, 0.55)
        cj = rng.uniform(0.0, 2.0)

    if extrap or stratum == "stiff_lowfric_extrap":
        k_tip = rng.choice([rng.uniform(450.0, 620.0), rng.uniform(1350.0, 1800.0)])
        c_tip = rng.uniform(35.0, 140.0)
        sol_tc = rng.uniform(0.008, 0.050)
        f_lo = rng.uniform(0.14, 0.24)
        f_hi = rng.uniform(0.62, 0.88)
        bump_h = rng.uniform(0.006, 0.009)
        p1_f = rng.uniform(4.5, 8.0)
        p2_f = rng.uniform(2.5, 6.0)
    else:
        k_tip = rng.uniform(620.0, 1300.0)
        c_tip = rng.uniform(45.0, 115.0)
        sol_tc = rng.uniform(0.015, 0.048)
        f_lo = rng.uniform(0.22, 0.42)
        f_hi = rng.uniform(0.42, 0.68)
        bump_h = rng.uniform(0.003, 0.007)
        p1_f = rng.uniform(2.0, 5.5)
        p2_f = rng.uniform(0.0, 3.5)

    return Exp009S1Spec(
        scene_id=scene_id, split=split, stratum=stratum, seed=seed,
        board_pos=(rng.uniform(0.46, 0.53), rng.uniform(-0.04, 0.04), rng.uniform(0.13, 0.17)),
        tilt_roll_rad=math.radians(rng.uniform(-11.0, 11.0)),
        tilt_pitch_rad=math.radians(rng.uniform(6.0, 20.0)),
        bump_x_local=rng.uniform(-0.038, 0.038),
        bump_y_local=rng.uniform(-0.015, 0.015),
        bump_height_m=bump_h,
        bump_radius_x_m=rng.uniform(0.026, 0.042),
        bump_radius_y_m=0.055,
        friction_low=f_lo, friction_high=f_hi,
        target_force_n=rng.uniform(6.0, 11.0),
        sweep_half_len_m=rng.uniform(0.085, 0.105),
        duration_s=1.8,
        pass_offset_y_m=rng.uniform(-0.015, 0.015),
        tip_stiffness=k_tip, tip_damping=c_tip, solref_tc=sol_tc,
        pulse1_t_s=rng.uniform(0.55, 0.95), pulse1_dur_s=rng.uniform(0.06, 0.14),
        pulse1_fn=p1_f, pulse1_ft=rng.uniform(-2.0, 2.0),
        pulse2_t_s=rng.uniform(1.15, 1.45), pulse2_dur_s=rng.uniform(0.05, 0.11),
        pulse2_fn=p2_f, pulse2_ft=rng.uniform(-1.5, 1.5),
        force_hz=f_hz, clock_jitter_ms=cj,
        delay_s=delay_s, jitter_max_s=jit_s, drop_prob=drop_p,
        burst_p_enter=bp_e, burst_p_exit=bp_x,
    )


def _sample_exp009_s2(rng: random.Random, scene_id: str, split: str, stratum: str, seed: int, pad: str, shape: str) -> Exp009S2Spec:
    extrap = split in ("heldout_extrap", "sealed_test")
    fric = rng.uniform(0.30, 0.50) if extrap else rng.uniform(0.55, 1.05)
    yaw = math.radians(rng.choice([-1.0, 1.0]) * rng.uniform(28.0, 48.0)) if extrap else math.radians(rng.uniform(-22.0, 22.0))
    mass = rng.uniform(0.06, 0.38) if extrap else rng.uniform(0.09, 0.28)
    hx = rng.uniform(0.017, 0.024)
    hy = rng.uniform(0.017, 0.024)
    hz = rng.uniform(0.022, 0.029)
    return Exp009S2Spec(
        scene_id=scene_id, split=split, stratum=stratum, seed=seed,
        pad_name=pad, obj_shape=shape,
        obj_start_xy=(rng.uniform(0.44, 0.51), rng.uniform(-0.12, -0.05)),
        obj_yaw_rad=yaw, obj_half_size=(hx, hy, hz),
        obj_mass_kg=mass, obj_com_offset_x_m=rng.uniform(-0.008, 0.008),
        obj_friction=fric, solref_tc=rng.uniform(0.010, 0.035),
        target_xy=(rng.uniform(0.46, 0.54), rng.uniform(0.11, 0.18)),
        lift_height_m=rng.uniform(0.080, 0.115),
        grip_target_force_n=rng.uniform(13.0, 23.0),
        disturb_t_s=rng.uniform(1.30, 1.65),
        disturb_force_n=rng.uniform(0.6, 2.2) if extrap else rng.uniform(0.3, 1.3),
        duration_s=2.8,
        force_hz=rng.choice([50.0, 100.0, 200.0, 250.0]),
        clock_jitter_ms=rng.uniform(0.0, 2.0),
        delay_s=rng.uniform(0.020, 0.080),
        jitter_max_s=rng.uniform(0.0, 0.035),
        drop_prob=rng.uniform(0.0, 0.30),
        burst_p_enter=0.05 if extrap else 0.0,
        burst_p_exit=0.35,
    )


def build_sealed_test_512(out_dir: Path, assets_meta: dict[str, Any], workers: int = 8) -> dict[str, Any]:
    """Generate and SHA-256 lock the NEW strict exp009_sealed_test_512 benchmark."""
    t0 = time.time()
    rng = random.Random(900_000)
    jobs: list[tuple[str, dict[str, Any], str, str]] = []
    s1_strata = [
        ("nominal_async", 96),
        ("high_delay_240ms", 80),
        ("burst_drop_blackout", 80),
        ("rate_shift_clock_jitter", 80),
        ("stiff_lowfric_extrap", 80),
    ]
    sid = 900_100
    for stratum, count in s1_strata:
        for i in range(count):
            sc = _sample_exp009_s1(rng, f"sealed_s1_{stratum}_{i:03d}", "sealed_test", stratum, sid)
            out_f = str(out_dir / "s1" / "sealed_test" / f"{sc.scene_id}.npz")
            jobs.append(("S1", asdict(sc), assets_meta["s1_xml"], out_f))
            sid += 1
    # 96 S2 unseen pad/geometry extrapolation scenes -> total 512!
    ext_pads = ("pad_6mm_extrap", "pad_8mm", "pad_14mm_heldout", "pad_25mm", "pad_30mm_extrap")
    for i in range(96):
        pad = ext_pads[i % len(ext_pads)]
        shape = SHAPES[i % len(SHAPES)]
        sc = _sample_exp009_s2(rng, f"sealed_s2_geom_extrap_{i:03d}", "sealed_test", "s2_pad_geom_extrap", sid, pad, shape)
        out_f = str(out_dir / "s2" / "sealed_test" / f"{sc.scene_id}.npz")
        jobs.append(("S2", asdict(sc), assets_meta["s2_xmls"][f"{pad}__{shape}"], out_f))
        sid += 1

    with ProcessPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(_worker, jobs))
    audit = validate_dataset_manifest(recs)
    # Lock SHA-256 of every npz and manifest
    npz_hashes = {r["episode_id"]: _sha256_file(Path(r["path"])) for r in recs}
    manifest_obj = {
        "dataset": "exp009_sealed_test_512",
        "seed_base": 900_000,
        "locked_before_eval": True,
        "audit": audit,
        "stratum_counts": {st: sum(1 for r in recs if r["stratum"] == st) for st in set(r["stratum"] for r in recs)},
        "success_rate_by_stratum": {
            st: round(float(np.mean([r["success"] for r in recs if r["stratum"] == st])), 4)
            for st in set(r["stratum"] for r in recs)
        },
        "npz_sha256_digest": hashlib.sha256(json.dumps(npz_hashes, sort_keys=True).encode()).hexdigest(),
        "wall_s": round(time.time() - t0, 1),
        "records": recs,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    manifest_obj["manifest_sha256"] = _sha256_file(mpath)
    return {k: v for k, v in manifest_obj.items() if k != "records"}


def build_expansion_tier(
    tier_name: str,
    n_new: int,
    seed_base: int,
    out_dir: Path,
    assets_meta: dict[str, Any],
    workers: int = 8,
    s1_frac: float = 0.65,
) -> dict[str, Any]:
    """Generate ``n_new`` strictly disjoint independent MuJoCo scenes for scaling tiers."""
    t0 = time.time()
    rng = random.Random(seed_base + 7)
    n_s1 = int(round(n_new * s1_frac))
    n_s2 = n_new - n_s1
    jobs: list[tuple[str, dict[str, Any], str, str]] = []
    seen_pads = ("pad_8mm", "pad_11mm", "pad_20mm", "pad_25mm")

    for i in range(n_s1):
        if i < int(0.80 * n_s1):
            sp, sid = "train_seen", seed_base + 10_000 + i
        elif i < int(0.90 * n_s1):
            sp, sid = "dev_seen", seed_base + 40_000 + i
        else:
            sp, sid = "heldout_extrap", seed_base + 60_000 + i
        sc = _sample_exp009_s1(rng, f"{tier_name}_s1_{sp}_{i:05d}", sp, "mixed_physics_async", sid)
        out_f = str(out_dir / "s1" / sp / f"{sc.scene_id}.npz")
        jobs.append(("S1", asdict(sc), assets_meta["s1_xml"], out_f))

    for i in range(n_s2):
        shape = SHAPES[i % len(SHAPES)]
        if i < int(0.76 * n_s2):
            sp, pad, sid = "train_seen", seen_pads[i % len(seen_pads)], seed_base + 80_000 + i
        elif i < int(0.86 * n_s2):
            sp, pad, sid = "dev_seen", seen_pads[i % len(seen_pads)], seed_base + 110_000 + i
        elif i < int(0.93 * n_s2):
            sp, pad, sid = "heldout_interp_14mm", "pad_14mm_heldout", seed_base + 130_000 + i
        else:
            sp, pad, sid = "heldout_extrap", rng.choice(["pad_6mm_extrap", "pad_8mm", "pad_25mm", "pad_30mm_extrap"]), seed_base + 150_000 + i
        sc = _sample_exp009_s2(rng, f"{tier_name}_s2_{sp}_{i:05d}", sp, "mixed_pad_geom_async", sid, pad, shape)
        out_f = str(out_dir / "s2" / sp / f"{sc.scene_id}.npz")
        jobs.append(("S2", asdict(sc), assets_meta["s2_xmls"][f"{pad}__{shape}"], out_f))

    # Execute in chunks to write incremental progress
    recs: list[dict[str, Any]] = []
    chunk_sz = max(64, workers * 16)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for start in range(0, len(jobs), chunk_sz):
            sub = jobs[start : start + chunk_sz]
            recs.extend(list(ex.map(_worker, sub)))
            elapsed = time.time() - t0
            rate = len(recs) / max(elapsed, 1e-6)
            eta_m = ((len(jobs) - len(recs)) / max(rate, 1e-6)) / 60.0
            print(f"[{tier_name}] {len(recs)}/{len(jobs)} eps | {rate:.2f} ep/s | elapsed={elapsed/60:.1f}m | eta={eta_m:.1f}m", flush=True)

    audit = validate_dataset_manifest(recs)
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps({"tier": tier_name, "seed_base": seed_base, "audit": audit, "records": recs}, indent=2), encoding="utf-8")
    return {
        "tier": tier_name,
        "seed_base": seed_base,
        "n_new_episodes": len(recs),
        "success_rate": round(float(np.mean([r["success"] for r in recs])), 4),
        "audit": audit,
        "manifest_path": str(mpath),
        "manifest_sha256": _sha256_file(mpath),
        "wall_s": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path(r"C:\opengen_exp009\cache009"))
    parser.add_argument("--out-root", type=Path, default=Path(r"C:\opengen_exp009\datasets_exp009"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--mode", choices=("sealed512", "add2048", "add4096", "add8192", "auto_pipeline"), default="auto_pipeline")
    parser.add_argument("--deadline-epoch", type=float, default=1797945305.0)
    args = parser.parse_args()

    workers = max(1, min(8, args.workers))
    panda_dir = args.cache_dir / "mujoco_menagerie" / "franka_emika_panda"
    assets_meta = build_exp009_assets(args.cache_dir / "exp009_assets", panda_dir)
    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_root / "dataset_scaling_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    def _save() -> None:
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def _done(tag: str, obj: Any) -> None:
        (args.out_root / f"{tag}.done.json").write_text(json.dumps(obj, indent=2), encoding="utf-8")

    if args.mode in ("sealed512", "auto_pipeline"):
        if "exp009_sealed_test_512" not in summary:
            print("[data-scale] Building exp009_sealed_test_512...", flush=True)
            s512 = build_sealed_test_512(args.out_root / "exp009_sealed_test_512", assets_meta, workers=workers)
            summary["exp009_sealed_test_512"] = s512
            _save()
            _done("sealed512", s512)
            print(f"[data-scale] sealed512 DONE passed={s512['audit']['passed']} wall_s={s512['wall_s']}", flush=True)

    if args.mode in ("add2048", "auto_pipeline"):
        if "add_2048_for_4096" not in summary and time.time() < args.deadline_epoch - 1800:
            print("[data-scale] Building add_2048 (for combined 4,096 unique scenes)...", flush=True)
            r2k = build_expansion_tier("add_2048", 2048, 300_000, args.out_root / "add_2048", assets_meta, workers=workers)
            summary["add_2048_for_4096"] = r2k
            summary["combined_unique_scenes"] = 2048 + r2k["n_new_episodes"]
            _save()
            _done("add2048", r2k)
            print(f"[data-scale] add_2048 DONE passed={r2k['audit']['passed']} wall_s={r2k['wall_s']}", flush=True)

    if args.mode in ("add4096", "auto_pipeline"):
        r2k = summary.get("add_2048_for_4096")
        est_4k_s = (r2k["wall_s"] * 2.0) if r2k else 3600.0
        if "add_4096_for_8192" not in summary and (args.mode == "add4096" or (est_4k_s < 9000 and time.time() + est_4k_s < args.deadline_epoch - 3600)):
            print(f"[data-scale] Building add_4096 (est={est_4k_s/60:.1f} min)...", flush=True)
            r4k = build_expansion_tier("add_4096", 4096, 400_000, args.out_root / "add_4096", assets_meta, workers=workers)
            summary["add_4096_for_8192"] = r4k
            summary["combined_unique_scenes"] = 2048 + (r2k["n_new_episodes"] if r2k else 0) + r4k["n_new_episodes"]
            _save()
            _done("add4096", r4k)
            print(f"[data-scale] add_4096 DONE passed={r4k['audit']['passed']} wall_s={r4k['wall_s']}", flush=True)
        else:
            print(f"[data-scale] Skipping add_4096 (est={est_4k_s/60:.1f} min or past budget)", flush=True)

    if args.mode in ("add8192", "auto_pipeline"):
        r4k = summary.get("add_4096_for_8192")
        est_8k_s = (r4k["wall_s"] * 2.0) if r4k else 7200.0
        if "add_8192_for_16384" not in summary and (args.mode == "add8192" or (r4k and est_8k_s < 16200 and time.time() + est_8k_s < args.deadline_epoch - 5400)):
            print(f"[data-scale] Building add_8192 (est={est_8k_s/60:.1f} min)...", flush=True)
            r8k = build_expansion_tier("add_8192", 8192, 600_000, args.out_root / "add_8192", assets_meta, workers=workers)
            summary["add_8192_for_16384"] = r8k
            summary["combined_unique_scenes"] = 2048 + 2048 + 4096 + r8k["n_new_episodes"]
            _save()
            _done("add8192", r8k)
            print(f"[data-scale] add_8192 DONE passed={r8k['audit']['passed']} wall_s={r8k['wall_s']}", flush=True)
        else:
            print(f"[data-scale] Skipping add_8192 (est={est_8k_s/60:.1f} min or past budget)", flush=True)

    _done("auto_pipeline", summary)


if __name__ == "__main__":
    main()
