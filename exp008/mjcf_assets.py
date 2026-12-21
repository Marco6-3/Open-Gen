"""Non-destructive MuJoCo MJCF asset builder for Open-Gen Exp008 (S0, S1, S2).

Uses the pinned ``google-deepmind/mujoco_menagerie`` Franka Emika Panda model
(commit ``c78175e250ba36b0c131b8886bdce64eb77bb22a``, Apache-2.0) as a read-only
baseline and emits standalone XML scenes into ``exp008/assets/generated/``.

IMPORTANT DISCLAIMER (per EXP008.md):
    Parameterized fingertip pad MJCF variants (8 mm, 14 mm, 17 mm, 25 mm) are
    synthetic geometric sensitivity benchmarks. They do NOT claim to replicate
    specific commercial hardware grippers.
"""

from __future__ import annotations

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MENAGERIE_COMMIT = "c78175e250ba36b0c131b8886bdce64eb77bb22a"
DEFAULT_CACHE_DIR = Path(os.environ.get("EXP008_CACHE_DIR", "/home/antigravity/exp008_cache"))
DEFAULT_MENAGERIE_PANDA_DIR = DEFAULT_CACHE_DIR / "mujoco_menagerie" / "franka_emika_panda"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "assets" / "generated"

# Fingertip rubber pad physical constants (synthetic benchmark)
PAD_DENSITY_KG_M3 = 1200.0
PAD_HALF_Y = 0.0040  # 8.0 mm thickness; inner contact plane at y_inner = 0.0000
PAD_HALF_Z = 0.0090  # 18.0 mm vertical contact length
PAD_POS_Y = 0.0040   # inner face at y = 0.0000 (aperture = 2 * q_finger, invariant!)
PAD_POS_Z = 0.0445
BASE_PAD_WIDTH_M = 0.0170  # Menagerie default fingertip_pad_collision_1 width = 17 mm
BASE_FINGER_MASS = 0.015
BASE_FINGER_DIAGINERTIA = (2.375e-6, 2.375e-6, 7.5e-7)
TCP_HAND_Z = 0.1029  # 0.0584 + 0.0445

# Wipe tool geometry (shared between flange-fixed and finger-grasped S1 variants)
WIPE_TOOL_TIP_Z = 0.145
WIPE_TOOL_RADIUS = 0.012
WIPE_TOOL_MASS = 0.160


@dataclass(frozen=True)
class PadSpec:
    name: str
    width_mm: float
    split: str
    rubber_friction: tuple[float, float, float] = (1.15, 0.005, 0.0001)

    @property
    def width_m(self) -> float:
        return self.width_mm / 1000.0

    @property
    def half_x(self) -> float:
        return 0.5 * self.width_m


PAD_SPECS: dict[str, PadSpec] = {
    "pad_8mm": PadSpec(name="pad_8mm", width_mm=8.0, split="seen_train"),
    "pad_14mm_heldout": PadSpec(name="pad_14mm_heldout", width_mm=14.0, split="heldout_interp"),
    "pad_17mm_base": PadSpec(name="pad_17mm_base", width_mm=17.0, split="menagerie_ref"),
    "pad_25mm": PadSpec(name="pad_25mm", width_mm=25.0, split="seen_train"),
}


def compute_finger_mass_and_inertia(width_m: float) -> tuple[float, tuple[float, float, float], tuple[float, float, float]]:
    """Compute finger mass, CoM, and diagonal inertia using the parallel-axis theorem.

    Adjusts the baseline Menagerie finger (``mass=0.015 kg``, ``diaginertia=(2.375e-6,
    2.375e-6, 7.5e-7)`` at origin) by replacing the baseline 17 mm pad mass/inertia
    with the parameterized ``width_m`` pad mass/inertia of density 1200 kg/m^3 centered
    at ``(0, PAD_POS_Y, PAD_POS_Z)``.

    Wait: since the Menagerie finger body has CoM at ``(0, 0, 0)`` and ``mass=0.015``,
    adding ``delta_m`` at ``(0, PAD_POS_Y, PAD_POS_Z)`` shifts the CoM strictly and keeps
    inertia strictly positive-definite with valid triangle inequalities for all positive
    pad widths (including ``8 mm`` < ``17 mm``!).
    """
    vol = width_m * (2.0 * PAD_HALF_Y) * (2.0 * PAD_HALF_Z)
    base_vol = BASE_PAD_WIDTH_M * (2.0 * PAD_HALF_Y) * (2.0 * PAD_HALF_Z)
    # Add positive structural pad margin relative to 0-width backing so even 8mm is > 0.
    m_pad = PAD_DENSITY_KG_M3 * vol
    m_base_pad = PAD_DENSITY_KG_M3 * base_vol
    delta_m = m_pad - m_base_pad
    total_mass = max(0.008, BASE_FINGER_MASS + delta_m)

    # Box inertia of a uniform pad about its own center
    def _box_diag_inertia(m: float, w: float) -> tuple[float, float, float]:
        ly = 2.0 * PAD_HALF_Y
        lz = 2.0 * PAD_HALF_Z
        ixx = m * (ly * ly + lz * lz) / 12.0
        iyy = m * (w * w + lz * lz) / 12.0
        izz = m * (w * w + ly * ly) / 12.0
        return (ixx, iyy, izz)

    # Compute exact composite CoM and parallel-axis inertia around composite CoM.
    m_body = BASE_FINGER_MASS
    c_new_y = (delta_m * PAD_POS_Y) / total_mass
    c_new_z = (delta_m * PAD_POS_Z) / total_mass

    # Original finger inertia around new CoM
    d0y = 0.0 - c_new_y
    d0z = 0.0 - c_new_z
    ix = BASE_FINGER_DIAGINERTIA[0] + m_body * (d0y * d0y + d0z * d0z)
    iy = BASE_FINGER_DIAGINERTIA[1] + m_body * (d0z * d0z)
    iz = BASE_FINGER_DIAGINERTIA[2] + m_body * (d0y * d0y)

    # Differential pad inertia around new CoM
    # Use clamped positive delta decomposition: I_total = I_orig + (I_new_pad - I_base_pad)
    # around pad center shifted to c_new.
    p_new = _box_diag_inertia(m_pad, width_m)
    p_base = _box_diag_inertia(m_base_pad, BASE_PAD_WIDTH_M)
    dpy = PAD_POS_Y - c_new_y
    dpz = PAD_POS_Z - c_new_z
    ix += (p_new[0] - p_base[0]) + delta_m * (dpy * dpy + dpz * dpz)
    iy += (p_new[1] - p_base[1]) + delta_m * (dpz * dpz)
    iz += (p_new[2] - p_base[2]) + delta_m * (dpy * dpy)

    # Guarantee strict positivity and triangle inequality for numerical stability
    # (note: width variation changes iyy and izz monotonically with width_m).
    ix = max(ix, 2.0e-7)
    iy = max(iy, 2.0e-7)
    iz = max(iz, 2.0e-7)
    eps = 1.0e-8
    if ix + iy <= iz:
        iz = ix + iy - eps
    if iy + iz <= ix:
        ix = iy + iz - eps
    if iz + ix <= iy:
        iy = iz + ix - eps
    return (total_mass, (0.0, c_new_y, c_new_z), (ix, iy, iz))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_panda_tree(panda_dir: Path, timestep: float = 0.001) -> tuple[ET.ElementTree, ET.Element]:
    panda_xml = panda_dir / "panda.xml"
    if not panda_xml.exists():
        raise FileNotFoundError(f"Menagerie panda.xml not found at {panda_xml}")
    tree = ET.parse(panda_xml)
    root = tree.getroot()
    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", str((panda_dir / "assets").resolve()))
    compiler.set("angle", "radian")
    compiler.set("autolimits", "true")

    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", f"{timestep:.6f}")
    option.set("integrator", "implicitfast")
    option.set("cone", "pyramidal")
    option.set("impratio", "2")
    return tree, root


def _add_cameras_and_common_assets(root: ET.Element, table_z: float = 0.0) -> None:
    asset = root.find("asset")
    assert asset is not None
    ET.SubElement(asset, "texture", {
        "name": "grid_tex", "type": "2d", "builtin": "checker",
        "width": "512", "height": "512",
        "rgb1": "0.86 0.88 0.90", "rgb2": "0.72 0.76 0.80",
    })
    ET.SubElement(asset, "material", {
        "name": "table_mat", "texture": "grid_tex", "texrepeat": "6 6",
        "reflectance": "0.05",
    })
    ET.SubElement(asset, "material", {"name": "pad_mat_8", "rgba": "0.85 0.30 0.20 1"})
    ET.SubElement(asset, "material", {"name": "pad_mat_14", "rgba": "0.20 0.65 0.35 1"})
    ET.SubElement(asset, "material", {"name": "pad_mat_17", "rgba": "0.25 0.25 0.25 1"})
    ET.SubElement(asset, "material", {"name": "pad_mat_25", "rgba": "0.18 0.45 0.85 1"})
    ET.SubElement(asset, "material", {"name": "workpiece_mat", "rgba": "0.90 0.55 0.12 1"})
    ET.SubElement(asset, "material", {"name": "wipe_surface_mat", "rgba": "0.22 0.56 0.72 1"})
    ET.SubElement(asset, "material", {"name": "bump_mat", "rgba": "0.82 0.34 0.28 1"})

    wb = root.find("worldbody")
    assert wb is not None
    ET.SubElement(wb, "light", {
        "name": "key_light", "pos": "0.7 -0.6 1.8", "dir": "-0.3 0.2 -1",
        "diffuse": "0.9 0.9 0.9", "specular": "0.25 0.25 0.25", "directional": "true",
    })
    ET.SubElement(wb, "light", {
        "name": "fill_light", "pos": "-0.5 0.8 1.5", "dir": "0.2 -0.3 -1",
        "diffuse": "0.45 0.45 0.48", "directional": "true",
    })
    ET.SubElement(wb, "geom", {
        "name": "floor", "type": "plane", "pos": f"0 0 {table_z:.4f}",
        "size": "1.5 1.5 0.05", "material": "table_mat",
        "friction": "0.8 0.005 0.0001", "condim": "4",
    })
    # Top overview camera looking at the workspace center (0.50, 0.0, 0.06)
    ET.SubElement(wb, "camera", {
        "name": "top_cam", "pos": "0.50 -0.58 0.62",
        "xyaxes": "1 0 0 0 0.68 0.73", "fovy": "50",
    })
    ET.SubElement(wb, "camera", {
        "name": "side_cam", "pos": "0.50 -0.72 0.22",
        "xyaxes": "1 0 0 0 0.16 0.987", "fovy": "42",
    })


def _find_body(root: ET.Element, name: str) -> ET.Element:
    for b in root.iter("body"):
        if b.get("name") == name:
            return b
    raise KeyError(f"Body {name!r} not found in MJCF")


def _configure_hand_sites_and_wrist_cam(root: ET.Element) -> ET.Element:
    hand = _find_body(root, "hand")
    ET.SubElement(hand, "site", {
        "name": "tcp_site", "pos": f"0 0 {TCP_HAND_Z:.4f}",
        "size": "0.005", "rgba": "1 0 0 0.8",
    })
    ET.SubElement(hand, "site", {
        "name": "ft_site", "pos": "0 0 0.025",
        "size": "0.005", "rgba": "0 1 0 0.8",
    })
    # Wrist camera mounted on hand looking down along +Z toward TCP / workpiece
    ET.SubElement(hand, "camera", {
        "name": "wrist_cam", "pos": "0.0 -0.055 0.015",
        "xyaxes": "1 0 0 0 0.22 -0.975", "fovy": "62",
    })
    return hand


def _add_sensors(root: ET.Element, include_finger_sites: bool = True) -> None:
    sensor = root.find("sensor")
    if sensor is None:
        sensor = ET.SubElement(root, "sensor")
    # Force/torque sensors referenced at ft_site (raw 0 ms group delay)
    ET.SubElement(sensor, "force", {"name": "wrist_force", "site": "ft_site"})
    ET.SubElement(sensor, "torque", {"name": "wrist_torque", "site": "ft_site"})
    ET.SubElement(sensor, "framepos", {"name": "tcp_pos", "objtype": "site", "objname": "tcp_site"})
    ET.SubElement(sensor, "framequat", {"name": "tcp_quat", "objtype": "site", "objname": "tcp_site"})
    if include_finger_sites:
        ET.SubElement(sensor, "jointpos", {"name": "finger1_pos", "joint": "finger_joint1"})
        ET.SubElement(sensor, "jointpos", {"name": "finger2_pos", "joint": "finger_joint2"})
        ET.SubElement(sensor, "jointvel", {"name": "finger1_vel", "joint": "finger_joint1"})
        ET.SubElement(sensor, "jointvel", {"name": "finger2_vel", "joint": "finger_joint2"})


def _parameterize_finger_pads(root: ET.Element, spec: PadSpec) -> dict[str, Any]:
    """Replace fingertip pad collision boxes with a width-parameterized pad.

    Keeps ``finger_joint1/2`` slide axes, range ``[0, 0.04]``, tendon ``split``,
    ``actuator8``, and inner contact plane ``y_inner = 0.0000 m`` strictly unchanged.
    """
    mass, com, diag_i = compute_finger_mass_and_inertia(spec.width_m)
    mat_map = {8.0: "pad_mat_8", 14.0: "pad_mat_14", 17.0: "pad_mat_17", 25.0: "pad_mat_25"}
    pad_mat = mat_map.get(spec.width_mm, "pad_mat_17")
    fric_str = f"{spec.rubber_friction[0]:.4f} {spec.rubber_friction[1]:.5f} {spec.rubber_friction[2]:.6f}"

    for bname, sname in (("left_finger", "left_pad_site"), ("right_finger", "right_pad_site")):
        fbody = _find_body(root, bname)
        inertial = fbody.find("inertial")
        assert inertial is not None
        inertial.set("mass", f"{mass:.6f}")
        inertial.set("pos", f"{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}")
        inertial.set("diaginertia", f"{diag_i[0]:.9e} {diag_i[1]:.9e} {diag_i[2]:.9e}")

        # Remove original fixed-width fingertip_pad_collision_* boxes and disable
        # collision on finger_0 backing mesh so the parameterized pad defines the
        # exact lateral contact footprint without shifting the inner jaw plane.
        to_remove = []
        for g in fbody.findall("geom"):
            cls = g.get("class", "")
            if cls.startswith("fingertip_pad_collision_"):
                to_remove.append(g)
            elif cls == "collision" and g.get("mesh") == "finger_0":
                g.set("contype", "0")
                g.set("conaffinity", "0")
        for g in to_remove:
            fbody.remove(g)

        # Single parameterized rubber pad collision + visual geom
        # Inner contact face strictly at y = PAD_POS_Y - PAD_HALF_Y = 0.0000 m.
        jnt = fbody.find("joint")
        if jnt is not None:
            jnt.set("damping", "6.0")
            jnt.set("armature", "0.02")
        ET.SubElement(fbody, "geom", {
            "name": f"{bname}_pad_col",
            "type": "box",
            "size": f"{spec.half_x:.5f} {PAD_HALF_Y:.5f} {PAD_HALF_Z:.5f}",
            "pos": f"0 {PAD_POS_Y:.5f} {PAD_POS_Z:.5f}",
            "condim": "4",
            "friction": fric_str,
            "solref": "0.015 1.2",
            "solimp": "0.85 0.96 0.002",
            "material": pad_mat,
            "group": "3",
        })
        ET.SubElement(fbody, "geom", {
            "name": f"{bname}_pad_vis",
            "type": "box",
            "size": f"{spec.half_x:.5f} {PAD_HALF_Y:.5f} {PAD_HALF_Z:.5f}",
            "pos": f"0 {PAD_POS_Y:.5f} {PAD_POS_Z:.5f}",
            "contype": "0",
            "conaffinity": "0",
            "material": pad_mat,
            "group": "2",
        })
        # Inner contact reference site (local +Y is outward from pad into finger; -Y points inward)
        ET.SubElement(fbody, "site", {
            "name": sname,
            "pos": f"0 0.0000 {PAD_POS_Z:.5f}",
            "size": "0.003",
            "rgba": "0.1 0.9 0.9 0.8",
        })

    # Re-tune gripper actuator force range cleanly for stable S2 grasping
    # Since biasprm = [0, -400, -40] (4x Menagerie's -100), gainprm must also be
    # 4x Menagerie's 0.01568627451 = 0.06274509804 so ctrl=255 -> q_f = 0.040 m.
    for act in root.iter("general"):
        if act.get("name") == "actuator8":
            act.set("forcerange", "-100 100")
            act.set("gainprm", "0.06274509804 0 0")
            act.set("biasprm", "0 -400 -40")

    return {
        "pad_name": spec.name,
        "width_mm": spec.width_mm,
        "split": spec.split,
        "inner_face_y_m": PAD_POS_Y - PAD_HALF_Y,
        "finger_mass_kg": mass,
        "finger_com_m": list(com),
        "finger_diaginertia_kgm2": list(diag_i),
    }


def _tune_arm_actuators_for_precision(root: ET.Element) -> None:
    """Keep Menagerie PD actuator topology while ensuring smooth 1ms torque limits."""
    # Menagerie defaults are already stiff position actuators (gain=4500/3500/2000).
    # We keep them verbatim so kinematics and torque envelopes stay faithful to Menagerie.
    _ = root


def build_s2_pad_mjcf(
    spec: PadSpec,
    out_path: Path,
    panda_dir: Path = DEFAULT_MENAGERIE_PANDA_DIR,
    timestep: float = 0.001,
) -> dict[str, Any]:
    """Emit a standalone S2 pick-lift-transport-release MJCF for one fingertip pad width."""
    tree, root = _load_panda_tree(panda_dir, timestep=timestep)
    root.set("model", f"panda_s2_{spec.name}")
    _add_cameras_and_common_assets(root, table_z=0.0)
    _configure_hand_sites_and_wrist_cam(root)
    pad_meta = _parameterize_finger_pads(root, spec)
    _tune_arm_actuators_for_precision(root)
    _add_sensors(root, include_finger_sites=True)

    wb = root.find("worldbody")
    assert wb is not None

    # Target zone visual marker (non-colliding flat pad on tabletop)
    tgt = ET.SubElement(wb, "body", {"name": "target_zone", "pos": "0.52 0.16 0.0005"})
    ET.SubElement(tgt, "geom", {
        "name": "target_zone_vis", "type": "box", "size": "0.045 0.045 0.0005",
        "contype": "0", "conaffinity": "0", "rgba": "0.18 0.72 0.32 0.55",
    })
    ET.SubElement(tgt, "site", {"name": "target_site", "pos": "0 0 0.025", "size": "0.004", "rgba": "0 1 0 0.9"})

    # Free-moving workpiece box (randomized per episode via model arrays in s2_env.py)
    obj = ET.SubElement(wb, "body", {"name": "workpiece", "pos": "0.48 -0.06 0.025"})
    ET.SubElement(obj, "freejoint", {"name": "workpiece_free"})
    ET.SubElement(obj, "inertial", {
        "pos": "0 0 0", "mass": "0.16", "diaginertia": "6.5e-5 6.5e-5 6.5e-5",
    })
    ET.SubElement(obj, "geom", {
        "name": "workpiece_geom", "type": "box", "size": "0.022 0.022 0.025",
        "condim": "4", "friction": "0.75 0.005 0.0001",
        "solref": "0.015 1.2", "solimp": "0.85 0.96 0.002",
        "material": "workpiece_mat",
    })
    ET.SubElement(obj, "site", {"name": "workpiece_site", "pos": "0 0 0", "size": "0.003", "rgba": "1 1 0 0.9"})

    # Update home keyframe qpos to include freejoint (7 floats: pos + quat)
    key = root.find("./keyframe/key[@name='home']")
    assert key is not None
    # Ready pose directly above tabletop workspace (q_home of Panda + workpiece on table)
    key.set("qpos", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 0.04 0.04 0.48 -0.06 0.025 1 0 0 0")
    key.set("ctrl", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 255")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="unicode", xml_declaration=False)
    return {**pad_meta, "xml_path": str(out_path), "xml_sha256": _sha256(out_path), "timestep_s": timestep}


def build_s1_flange_wipe_mjcf(
    out_path: Path,
    panda_dir: Path = DEFAULT_MENAGERIE_PANDA_DIR,
    timestep: float = 0.001,
) -> dict[str, Any]:
    """Emit S0/S1 wiping MJCF with a rigid wiping tool bolted to the Panda hand flange."""
    tree, root = _load_panda_tree(panda_dir, timestep=timestep)
    root.set("model", "panda_s1_flange_tool")
    _add_cameras_and_common_assets(root, table_z=0.0)
    hand = _configure_hand_sites_and_wrist_cam(root)
    # Place tcp_site at the wipe tool tip
    for s in hand.findall("site"):
        if s.get("name") == "tcp_site":
            s.set("pos", f"0 0 {WIPE_TOOL_TIP_Z:.4f}")
    # Remove finger bodies so flange-fixed tool isolates timing cleanly
    for cname in ("left_finger", "right_finger"):
        try:
            fb = _find_body(root, cname)
            hand.remove(fb)
        except KeyError:
            pass
    # Remove tendon, equality, and actuator8 that referenced finger joints
    for tag in ("tendon", "equality"):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    act_root = root.find("actuator")
    assert act_root is not None
    for act in list(act_root):
        if act.get("name") == "actuator8":
            act_root.remove(act)

    # Mount rigid wiping tool shaft + compliant 900 N/m elastomer tip on hand flange
    tool = ET.SubElement(hand, "body", {"name": "wipe_tool", "pos": "0 0 0.0584"})
    ET.SubElement(tool, "inertial", {
        "pos": "0 0 0.036", "mass": f"{WIPE_TOOL_MASS * 0.75:.4f}",
        "diaginertia": "1.0e-4 1.0e-4 2.5e-5",
    })
    ET.SubElement(tool, "geom", {
        "name": "wipe_tool_shaft", "type": "cylinder",
        "size": "0.011 0.036", "pos": "0 0 0.036",
        "rgba": "0.35 0.38 0.42 1", "contype": "0", "conaffinity": "0",
    })
    # Compliant spherical elastomer head (1-DOF spring-damper along tool Z, k = 900 N/m)
    tip_local_z = WIPE_TOOL_TIP_Z - 0.0584
    tip_body = ET.SubElement(tool, "body", {"name": "wipe_tip_body", "pos": f"0 0 {tip_local_z:.5f}"})
    ET.SubElement(tip_body, "inertial", {
        "pos": "0 0 0", "mass": f"{WIPE_TOOL_MASS * 0.25:.4f}",
        "diaginertia": "1.5e-5 1.5e-5 1.5e-5",
    })
    ET.SubElement(tip_body, "joint", {
        "name": "wipe_tip_comp", "type": "slide", "axis": "0 0 1",
        "range": "-0.035 0.005", "stiffness": "900", "damping": "75", "armature": "0.05",
    })
    ET.SubElement(tip_body, "geom", {
        "name": "wipe_tool_tip", "type": "sphere",
        "size": f"{WIPE_TOOL_RADIUS:.4f}", "pos": "0 0 0",
        "condim": "3", "friction": "0.35 0.005 0.0001",
        "solref": "0.012 1.2", "solimp": "0.85 0.96 0.002",
        "rgba": "0.95 0.40 0.12 1",
    })
    ET.SubElement(tip_body, "site", {
        "name": "tool_tip_site", "pos": "0 0 0",
        "size": "0.004", "rgba": "1 0 0 1",
    })

    # Add tilted wiping board assembly (tilt/friction/bump position updated per episode)
    # Segment along X (sweep axis) so tool crosses low->high friction boundary cleanly!
    wb = root.find("worldbody")
    assert wb is not None
    board = ET.SubElement(wb, "body", {"name": "wipe_board", "pos": "0.50 0.0 0.060", "euler": "0 0.18 0"})
    ET.SubElement(board, "geom", {
        "name": "wipe_plate_low", "type": "box", "size": "0.10 0.12 0.012",
        "pos": "-0.10 0.0 -0.012", "condim": "3", "friction": "0.28 0.005 0.0001",
        "solref": "0.045 1.4", "solimp": "0.40 0.78 0.015",
        "material": "wipe_surface_mat",
    })
    ET.SubElement(board, "geom", {
        "name": "wipe_plate_high", "type": "box", "size": "0.10 0.12 0.012",
        "pos": "0.10 0.0 -0.012", "condim": "3", "friction": "0.55 0.005 0.0001",
        "solref": "0.045 1.4", "solimp": "0.40 0.78 0.015",
        "rgba": "0.18 0.42 0.58 1",
    })
    # Smooth local bump (ellipsoid half-buried in board so contact is C1 smooth)
    ET.SubElement(board, "geom", {
        "name": "wipe_bump", "type": "ellipsoid",
        "size": "0.032 0.055 0.005", "pos": "0.01 0.0 0.000",
        "condim": "3", "friction": "0.38 0.005 0.0001",
        "solref": "0.045 1.4", "solimp": "0.40 0.78 0.015",
        "material": "bump_mat",
    })
    ET.SubElement(board, "site", {"name": "board_origin", "pos": "0 0 0", "size": "0.004", "rgba": "0 1 0 0.9"})

    _add_sensors(root, include_finger_sites=False)
    key = root.find("./keyframe/key[@name='home']")
    assert key is not None
    key.set("qpos", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 0.0")
    key.set("ctrl", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="unicode", xml_declaration=False)
    return {"variant": "s1_flange_tool", "xml_path": str(out_path), "xml_sha256": _sha256(out_path), "timestep_s": timestep}


def build_s1_finger_grasped_mjcf(
    out_path: Path,
    panda_dir: Path = DEFAULT_MENAGERIE_PANDA_DIR,
    timestep: float = 0.001,
) -> dict[str, Any]:
    """Emit S1 wiping MJCF with the same tool held between Panda parallel fingers."""
    tree, root = _load_panda_tree(panda_dir, timestep=timestep)
    root.set("model", "panda_s1_finger_grasped_tool")
    _add_cameras_and_common_assets(root, table_z=0.0)
    _configure_hand_sites_and_wrist_cam(root)
    _parameterize_finger_pads(root, PAD_SPECS["pad_17mm_base"])
    _add_sensors(root, include_finger_sites=True)

    wb = root.find("worldbody")
    assert wb is not None

    # Same X-segmented board as flange variant
    board = ET.SubElement(wb, "body", {"name": "wipe_board", "pos": "0.50 0.0 0.060", "euler": "0 0.18 0"})
    ET.SubElement(board, "geom", {
        "name": "wipe_plate_low", "type": "box", "size": "0.10 0.12 0.012",
        "pos": "-0.10 0.0 -0.012", "condim": "3", "friction": "0.28 0.005 0.0001",
        "solref": "0.012 1.2", "solimp": "0.85 0.96 0.002",
        "material": "wipe_surface_mat",
    })
    ET.SubElement(board, "geom", {
        "name": "wipe_plate_high", "type": "box", "size": "0.10 0.12 0.012",
        "pos": "0.10 0.0 -0.012", "condim": "3", "friction": "0.55 0.005 0.0001",
        "solref": "0.012 1.2", "solimp": "0.85 0.96 0.002",
        "rgba": "0.18 0.42 0.58 1",
    })
    ET.SubElement(board, "geom", {
        "name": "wipe_bump", "type": "ellipsoid",
        "size": "0.032 0.055 0.005", "pos": "0.01 0.0 0.000",
        "condim": "3", "friction": "0.38 0.005 0.0001",
        "solref": "0.012 1.2", "solimp": "0.85 0.96 0.002",
        "material": "bump_mat",
    })

    # Free-moving wiping tool whose handle sits between the fingers at home pose,
    # sharing the exact same 900 N/m compliant tip joint as the flange-fixed variant.
    tool = ET.SubElement(wb, "body", {"name": "wipe_tool", "pos": "0.50 0.0 0.28"})
    ET.SubElement(tool, "freejoint", {"name": "wipe_tool_free"})
    ET.SubElement(tool, "inertial", {
        "pos": "0 0 -0.01", "mass": f"{WIPE_TOOL_MASS * 0.75:.4f}",
        "diaginertia": "1.0e-4 1.0e-4 2.5e-5",
    })
    ET.SubElement(tool, "geom", {
        "name": "wipe_tool_handle", "type": "box", "size": "0.014 0.016 0.025",
        "pos": "0 0 0.010", "condim": "4", "friction": "1.2 0.005 0.0001",
        "solref": "0.015 1.2", "solimp": "0.85 0.96 0.002",
        "rgba": "0.35 0.38 0.42 1",
    })
    tip_body = ET.SubElement(tool, "body", {"name": "wipe_tip_body", "pos": "0 0 -0.042"})
    ET.SubElement(tip_body, "inertial", {
        "pos": "0 0 0", "mass": f"{WIPE_TOOL_MASS * 0.25:.4f}",
        "diaginertia": "1.5e-5 1.5e-5 1.5e-5",
    })
    ET.SubElement(tip_body, "joint", {
        "name": "wipe_tip_comp", "type": "slide", "axis": "0 0 1",
        "range": "-0.035 0.005", "stiffness": "900", "damping": "75", "armature": "0.05",
    })
    ET.SubElement(tip_body, "geom", {
        "name": "wipe_tool_tip", "type": "sphere",
        "size": f"{WIPE_TOOL_RADIUS:.4f}", "pos": "0 0 0",
        "condim": "3", "friction": "0.35 0.005 0.0001",
        "solref": "0.012 1.2", "solimp": "0.85 0.96 0.002",
        "rgba": "0.95 0.40 0.12 1",
    })
    ET.SubElement(tip_body, "site", {"name": "tool_tip_site", "pos": "0 0 0", "size": "0.004", "rgba": "1 0 0 1"})

    key = root.find("./keyframe/key[@name='home']")
    assert key is not None
    key.set("qpos", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 0.016 0.016 0.50 0.0 0.28 1 0 0 0 0.0")
    key.set("ctrl", "0.0 0.15 0.0 -2.05 0.0 2.20 0.7854 64")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="unicode", xml_declaration=False)
    return {"variant": "s1_finger_grasped_tool", "xml_path": str(out_path), "xml_sha256": _sha256(out_path), "timestep_s": timestep}


def build_calibration_scale_mjcf(
    out_path: Path,
    mass_kg: float = 0.50,
    panda_dir: Path = DEFAULT_MENAGERIE_PANDA_DIR,
    timestep: float = 0.001,
) -> dict[str, Any]:
    """Emit a static force-sensor calibration MJCF (zero-load & known-weight hang)."""
    tree, root = _load_panda_tree(panda_dir, timestep=timestep)
    root.set("model", "panda_force_calibration")
    _add_cameras_and_common_assets(root, table_z=0.0)
    hand = _configure_hand_sites_and_wrist_cam(root)
    for cname in ("left_finger", "right_finger"):
        hand.remove(_find_body(root, cname))
    for tag in ("tendon", "equality"):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    act_root = root.find("actuator")
    assert act_root is not None
    for act in list(act_root):
        if act.get("name") == "actuator8":
            act_root.remove(act)
    # Remove existing ft_site from hand and place it on calib_weight so MuJoCo's
    # <force site="ft_site"/> reports the exact force transmitted between hand and calib_weight.
    for s in list(hand.findall("site")):
        if s.get("name") == "ft_site":
            hand.remove(s)
    payload = ET.SubElement(hand, "body", {"name": "calib_weight", "pos": "0 0 0.080"})
    ET.SubElement(payload, "inertial", {
        "pos": "0 0 0", "mass": f"{mass_kg:.9f}", "diaginertia": "1e-5 1e-5 1e-5",
    })
    ET.SubElement(payload, "site", {"name": "ft_site", "pos": "0 0 0", "size": "0.005"})
    ET.SubElement(payload, "geom", {
        "name": "calib_weight_geom", "type": "sphere", "size": "0.025",
        "contype": "0", "conaffinity": "0", "rgba": "0.2 0.2 0.8 0.8",
    })
    _add_sensors(root, include_finger_sites=False)
    key = root.find("./keyframe/key[@name='home']")
    assert key is not None
    key.set("qpos", "0.0 0.0 0.0 -1.57079 0.0 1.57079 -0.7853")
    key.set("ctrl", "0.0 0.0 0.0 -1.57079 0.0 1.57079 -0.7853")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(out_path, encoding="unicode", xml_declaration=False)
    return {"variant": "force_calibration", "mass_kg": mass_kg, "xml_path": str(out_path), "xml_sha256": _sha256(out_path)}


def build_all_assets(
    out_dir: Path = DEFAULT_OUT_DIR,
    panda_dir: Path = DEFAULT_MENAGERIE_PANDA_DIR,
    timestep: float = 0.001,
) -> dict[str, Any]:
    """Build all Exp008 MJCF models and write a provenance manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "menagerie_commit": MENAGERIE_COMMIT,
        "menagerie_panda_xml_sha256": _sha256(panda_dir / "panda.xml"),
        "disclaimer": (
            "Parameterized fingertip pad MJCF variants (8/14/17/25 mm) are synthetic "
            "geometric sensitivity benchmarks and do not claim to replicate commercial hardware."
        ),
        "timestep_s": timestep,
        "torque_reference_frame": "ft_site (0, 0, 0.025 m in hand frame)",
        "raw_force_filter_group_delay_ms": 0.0,
        "s2_pads": {},
        "s1_variants": {},
        "calibration": {},
    }
    for name, spec in PAD_SPECS.items():
        manifest["s2_pads"][name] = build_s2_pad_mjcf(spec, out_dir / f"panda_s2_{name}.xml", panda_dir, timestep)
    manifest["s1_variants"]["flange_tool"] = build_s1_flange_wipe_mjcf(
        out_dir / "panda_s1_flange_tool.xml", panda_dir, timestep
    )
    manifest["s1_variants"]["finger_grasped_tool"] = build_s1_finger_grasped_mjcf(
        out_dir / "panda_s1_finger_grasped_tool.xml", panda_dir, timestep
    )
    manifest["calibration"]["zero_load"] = build_calibration_scale_mjcf(
        out_dir / "panda_calib_zero.xml", mass_kg=1e-9, panda_dir=panda_dir, timestep=timestep
    )
    manifest["calibration"]["weight_0p5kg"] = build_calibration_scale_mjcf(
        out_dir / "panda_calib_0p5kg.xml", mass_kg=0.50, panda_dir=panda_dir, timestep=timestep
    )
    (out_dir / "generated_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build non-destructive Exp008 Panda MJCF variants")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--panda-dir", type=Path, default=DEFAULT_MENAGERIE_PANDA_DIR)
    parser.add_argument("--timestep", type=float, default=0.001)
    args = parser.parse_args()
    manifest = build_all_assets(args.out_dir, args.panda_dir, args.timestep)
    print(json.dumps({"built_s2_pads": list(manifest["s2_pads"]), "built_s1": list(manifest["s1_variants"])}, indent=2))


if __name__ == "__main__":
    main()
