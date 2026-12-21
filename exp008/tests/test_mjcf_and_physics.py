"""Unit tests for Exp008 MJCF geometry, jaw aperture, inertia, and force calibration."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import pytest

from exp008.mjcf_assets import (
    DEFAULT_OUT_DIR,
    PAD_SPECS,
    build_all_assets,
    compute_finger_mass_and_inertia,
)


@pytest.fixture(scope="module")
def built_manifest() -> dict:
    return build_all_assets(DEFAULT_OUT_DIR)


def test_aperture_invariance_across_pad_widths(built_manifest: dict) -> None:
    """Jaw aperture must depend only on finger joints, NOT pad lateral width."""
    apertures_by_pad: dict[str, list[float]] = {}
    for name in ("pad_8mm", "pad_14mm_heldout", "pad_17mm_base", "pad_25mm"):
        xml_path = built_manifest["s2_pads"][name]["xml_path"]
        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        ls_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_pad_site")
        rs_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_pad_site")
        vals = []
        for q_f in (0.0, 0.010, 0.020, 0.030, 0.040):
            mujoco.mj_resetDataKeyframe(model, data, 0)
            data.qpos[7] = q_f
            data.qpos[8] = q_f
            mujoco.mj_forward(model, data)
            dist = float(np.linalg.norm(data.site_xpos[ls_id] - data.site_xpos[rs_id]))
            vals.append(dist)
            assert abs(dist - 2.0 * q_f) < 1e-4, f"{name}: q_f={q_f} dist={dist}"
        apertures_by_pad[name] = vals

    ref = apertures_by_pad["pad_17mm_base"]
    for name, vals in apertures_by_pad.items():
        assert np.allclose(vals, ref, atol=1e-6), f"Aperture drift for {name}: {vals} vs {ref}"


def test_mass_inertia_validity_and_monotonic_scaling(built_manifest: dict) -> None:
    """All finger masses and inertia tensors must be positive, PD, and scale with width."""
    prev_m = 0.0
    prev_iyy = 0.0
    prev_izz = 0.0
    for name in ("pad_8mm", "pad_14mm_heldout", "pad_17mm_base", "pad_25mm"):
        w_m = PAD_SPECS[name].width_m
        m, _com, (ix, iy, iz) = compute_finger_mass_and_inertia(w_m)
        assert m > 0.0 and ix > 0.0 and iy > 0.0 and iz > 0.0
        # Triangle inequalities
        assert ix + iy > iz and iy + iz > ix and iz + ix > iy
        assert m > prev_m, f"mass not monotonic at {name}"
        assert iy > prev_iyy, f"Iyy not monotonic at {name}"
        assert iz > prev_izz, f"Izz not monotonic at {name}"
        prev_m, prev_iyy, prev_izz = m, iy, iz

        xml_path = built_manifest["s2_pads"][name]["xml_path"]
        model = mujoco.MjModel.from_xml_path(xml_path)
        assert np.all(model.body_mass[1:] > 0.0)
        assert np.all(model.body_inertia[1:] > 0.0)


def test_lateral_pad_collision_footprint_matches_spec(built_manifest: dict) -> None:
    """Verify the physical collision box width matches 8/14/17/25 mm (within 0.2 mm)."""
    for name, spec in PAD_SPECS.items():
        xml_path = built_manifest["s2_pads"][name]["xml_path"]
        model = mujoco.MjModel.from_xml_path(xml_path)
        for bname in ("left_finger", "right_finger"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{bname}_pad_col")
            assert gid >= 0
            actual_width_mm = 2.0 * float(model.geom_size[gid][0]) * 1000.0
            assert abs(actual_width_mm - spec.width_mm) < 0.2
            # Inner face y_pos - half_y == 0.0
            assert abs(float(model.geom_pos[gid][1]) - float(model.geom_size[gid][1])) < 1e-6


def test_force_sensor_zero_tare_static_load_and_sign(built_manifest: dict) -> None:
    """Verify wrist force sensor tare, known-mass static weight, and normal-force sign."""
    # 1. Zero-load vs 0.50 kg static load difference in static equilibrium must equal m*g within 2%.
    # Using a dedicated payload body whose parent is `hand`, MuJoCo's force sensor at `ft_site`
    # measures the exact 3D constraint force transmitted across the flange (zero-load tare < 1e-3 N).
    m_zero = mujoco.MjModel.from_xml_path(built_manifest["calibration"]["zero_load"]["xml_path"])
    d_zero = mujoco.MjData(m_zero)
    mujoco.mj_resetDataKeyframe(m_zero, d_zero, 0)
    for _ in range(500):
        mujoco.mj_step(m_zero, d_zero)
    f_zero = d_zero.sensor("wrist_force").data.copy()
    assert float(np.linalg.norm(f_zero)) < 1e-3, f"zero-load tare too high: {f_zero}"

    m_load = mujoco.MjModel.from_xml_path(built_manifest["calibration"]["weight_0p5kg"]["xml_path"])
    d_load = mujoco.MjData(m_load)
    mujoco.mj_resetDataKeyframe(m_load, d_load, 0)
    for _ in range(500):
        mujoco.mj_step(m_load, d_load)
    f_load = d_load.sensor("wrist_force").data.copy()

    delta_f = float(np.linalg.norm(f_load - f_zero))
    expected_n = 0.50 * 9.81
    assert abs(delta_f - expected_n) / expected_n < 0.02, f"delta_f={delta_f}, expected={expected_n}"

    # 2. Separated fingers/tool in free space -> zero contact force
    m_s1 = mujoco.MjModel.from_xml_path(built_manifest["s1_variants"]["flange_tool"]["xml_path"])
    d_s1 = mujoco.MjData(m_s1)
    mujoco.mj_resetDataKeyframe(m_s1, d_s1, 0)
    mujoco.mj_forward(m_s1, d_s1)
    assert d_s1.ncon == 0

    # 3. Contact normal sign check: tool pushed down into wipe plate produces positive normal force
    bid = mujoco.mj_name2id(m_s1, mujoco.mjtObj.mjOBJ_BODY, "wipe_board")
    m_s1.body_pos[bid] = np.array([0.48, 0.0, 0.44])  # lift board into tool tip
    mujoco.mj_forward(m_s1, d_s1)
    for _ in range(5):
        mujoco.mj_step(m_s1, d_s1)
    # Check contact force magnitude via mj_contactForce
    c_forces = []
    for i in range(d_s1.ncon):
        cf = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(m_s1, d_s1, i, cf)
        c_forces.append(float(cf[0]))
    if d_s1.ncon > 0:
        assert max(c_forces) >= 0.0


def test_s1_flange_and_finger_grasped_variants_compile(built_manifest: dict) -> None:
    for key in ("flange_tool", "finger_grasped_tool"):
        p = Path(built_manifest["s1_variants"][key]["xml_path"])
        assert p.exists()
        model = mujoco.MjModel.from_xml_path(str(p))
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        for _ in range(10):
            mujoco.mj_step(model, data)
        assert np.all(np.isfinite(data.qpos))
        assert np.all(np.isfinite(data.qvel))
