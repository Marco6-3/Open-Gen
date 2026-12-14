"""Strict anti-leakage schemas, coordinate conventions, and object splits for Task 01.

Task 01 rule ("follow the touched object"):
- Every evaluation sample presents one sensorimotor demonstration and one current scene,
  each containing two distinguishable objects in 2D workspace coordinates.
- A policy receives ONLY :class:`PolicyInput` (visible features, 2D positions,
  irrelevant background vector, and demonstration end-effector trajectory / touch signal).
- Ground-truth metadata (:class:`GroundTruthMeta`) is stored separately and NEVER
  exposed to policies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ActionSide = Literal["LEFT", "RIGHT"]
LayoutCode = Literal["AB", "BA"]
TargetRole = Literal["A", "B"]
SplitName = Literal["train", "dev", "holdout"]
PairNovelty = Literal["seen_pool", "novel_combination", "novel_objects"]

COORD_CONVENTION: str = "origin_center_x_negative_left_x_positive_right_y_forward_meters"
TASK_RULE_DECLARATION: str = "select_the_object_touched_in_demonstration"

# Workspace bounds (meters). Left strictly < 0, right strictly > 0.
LEFT_X_BOUNDS: tuple[float, float] = (-0.36, -0.14)
RIGHT_X_BOUNDS: tuple[float, float] = (0.14, 0.36)
TABLE_Y_BOUNDS: tuple[float, float] = (0.18, 0.44)
HOME_EE_POS: tuple[float, float] = (0.0, 0.05)


@dataclass(frozen=True, slots=True)
class VisibleObject:
    """Purely observable 2D object state passed to a policy.

    Attributes
    ----------
    visible_features:
        6-D continuous visual appearance vector
        ``(r, g, b, aspect_ratio, cornerness, radius)`` in ``[0, 1]^6``.
        Contains NO object ID, name, or target flag.
    position:
        2-D workspace coordinates ``(x, y)`` in meters. ``x < 0`` is ``LEFT``,
        ``x > 0`` is ``RIGHT``.
    """

    visible_features: tuple[float, float, float, float, float, float]
    position: tuple[float, float]


@dataclass(frozen=True, slots=True)
class DemoStep:
    """One timestep of a 2D sensorimotor demonstration."""

    t: float
    objects: tuple[VisibleObject, VisibleObject]
    ee_position: tuple[float, float]
    action_delta: tuple[float, float]
    touch: float
    background: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Demonstration:
    """Complete sensorimotor demonstration trajectory."""

    steps: tuple[DemoStep, ...]


@dataclass(frozen=True, slots=True)
class CurrentScene:
    """Initial snapshot of the current scene prior to acting (no future frames)."""

    objects: tuple[VisibleObject, VisibleObject]
    ee_position: tuple[float, float]
    background: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class PolicyInput:
    """Scrubbed observation passed to a policy.

    No object IDs, pair IDs, task names, sample indices, layout labels, or ground-truth
    answers exist anywhere on this object or its children.
    """

    demo: Demonstration
    current: CurrentScene


# =============================================================================
# Internal / Scorer-Only Ground Truth & Catalog Structures (NEVER passed to policy)
# =============================================================================


@dataclass(frozen=True, slots=True)
class ObjectArchetype:
    """Internal catalog specification for a distinguishable physical object."""

    code: str
    description: str
    canonical_features: tuple[float, float, float, float, float, float]
    pool: SplitName


@dataclass(frozen=True, slots=True)
class ObjectPairSpec:
    """Disjoint split assignment for an unordered pair of distinct objects."""

    pair_id: str
    obj_a: ObjectArchetype
    obj_b: ObjectArchetype
    split: SplitName
    novelty: PairNovelty


@dataclass(frozen=True, slots=True)
class GroundTruthMeta:
    """Scorer-side ground-truth record aligned out-of-band with a :class:`PolicyInput`."""

    sample_uid: str
    input_sha256: str
    demo_uid: str
    current_uid: str
    split: SplitName
    novelty: PairNovelty
    pair_id: str
    block_index: int
    obj_a_code: str
    obj_b_code: str
    target_role: TargetRole
    touched_object_code: str
    demo_layout: LayoutCode
    current_layout: LayoutCode
    demo_direction: ActionSide
    expected_answer: ActionSide
    is_same_layout: bool
    cell_code: str
    shuffled_position: int


@dataclass(frozen=True, slots=True)
class Task01SplitDataset:
    """A shuffled split holding scrubbed inputs separately from ground-truth records."""

    split: SplitName
    seed: int
    coord_convention: str
    rule_declaration: str
    inputs: tuple[PolicyInput, ...]
    ground_truth: tuple[GroundTruthMeta, ...]
    background_probes: tuple[tuple[str, PolicyInput, ActionSide], ...]


# =============================================================================
# Canonical Object Catalog & Strictly Disjoint Object-Pair Splits
# =============================================================================

#: 13 well-separated visual archetypes (minimum pairwise L2 distance > 0.42 in [0, 1]^6).
OBJECT_CATALOG: dict[str, ObjectArchetype] = {
    # Train-pool objects (O01..O06)
    "O01": ObjectArchetype("O01", "red_cube_small", (0.92, 0.14, 0.14, 0.50, 0.95, 0.25), "train"),
    "O02": ObjectArchetype("O02", "blue_cylinder_tall", (0.14, 0.28, 0.92, 0.88, 0.10, 0.55), "train"),
    "O03": ObjectArchetype("O03", "green_disk_wide", (0.14, 0.84, 0.24, 0.20, 0.08, 0.85), "train"),
    "O04": ObjectArchetype("O04", "yellow_bar_long", (0.94, 0.86, 0.12, 0.92, 0.90, 0.72), "train"),
    "O05": ObjectArchetype("O05", "purple_sphere_small", (0.66, 0.16, 0.88, 0.50, 0.05, 0.28), "train"),
    "O06": ObjectArchetype("O06", "cyan_wedge_med", (0.12, 0.86, 0.88, 0.65, 0.78, 0.48), "train"),
    # Dev-only completely unseen objects (O07..O09)
    "O07": ObjectArchetype("O07", "orange_prism_tall", (0.95, 0.52, 0.10, 0.86, 0.85, 0.36), "dev"),
    "O08": ObjectArchetype("O08", "teal_ring_wide", (0.10, 0.55, 0.52, 0.24, 0.12, 0.78), "dev"),
    "O09": ObjectArchetype("O09", "magenta_cube_large", (0.90, 0.12, 0.62, 0.52, 0.94, 0.86), "dev"),
    # Holdout-only completely unseen objects (O10..O13)
    "O10": ObjectArchetype("O10", "lime_cylinder_small", (0.58, 0.92, 0.14, 0.80, 0.12, 0.22), "holdout"),
    "O11": ObjectArchetype("O11", "navy_slab_wide", (0.12, 0.14, 0.52, 0.22, 0.92, 0.82), "holdout"),
    "O12": ObjectArchetype("O12", "coral_egg_med", (0.94, 0.44, 0.44, 0.68, 0.18, 0.52), "holdout"),
    "O13": ObjectArchetype("O13", "olive_block_med", (0.48, 0.52, 0.14, 0.54, 0.88, 0.44), "holdout"),
}


def build_disjoint_pair_splits() -> dict[SplitName, tuple[ObjectPairSpec, ...]]:
    """Partition object combinations into strictly disjoint train / dev / holdout splits.

    Among the C(6, 2) = 15 pairs of train-pool objects ``O01..O06``:
    - 10 pairs are assigned to ``train`` (``seen_pool``),
    - 3 pairs are held out for ``dev`` (``novel_combination`` of known objects),
    - 2 pairs are held out for ``holdout`` (``novel_combination`` of known objects).

    Additionally:
    - ``dev`` includes all C(3, 2) = 3 pairs of unseen dev objects ``O07..O09``
      (``novel_objects``), giving 6 dev pairs total.
    - ``holdout`` includes all C(4, 2) = 6 pairs of unseen holdout objects ``O10..O13``
      (``novel_objects``), giving 8 holdout pairs total.

    Zero unordered object pairs overlap across ``train``, ``dev``, and ``holdout``.
    """
    c = OBJECT_CATALOG
    train_pairs = (
        ObjectPairSpec("TR_O01_O02", c["O01"], c["O02"], "train", "seen_pool"),
        ObjectPairSpec("TR_O01_O03", c["O01"], c["O03"], "train", "seen_pool"),
        ObjectPairSpec("TR_O01_O04", c["O01"], c["O04"], "train", "seen_pool"),
        ObjectPairSpec("TR_O02_O03", c["O02"], c["O03"], "train", "seen_pool"),
        ObjectPairSpec("TR_O02_O05", c["O02"], c["O05"], "train", "seen_pool"),
        ObjectPairSpec("TR_O03_O04", c["O03"], c["O04"], "train", "seen_pool"),
        ObjectPairSpec("TR_O03_O06", c["O03"], c["O06"], "train", "seen_pool"),
        ObjectPairSpec("TR_O04_O05", c["O04"], c["O05"], "train", "seen_pool"),
        ObjectPairSpec("TR_O04_O06", c["O04"], c["O06"], "train", "seen_pool"),
        ObjectPairSpec("TR_O05_O06", c["O05"], c["O06"], "train", "seen_pool"),
    )
    dev_pairs = (
        # Novel combinations of train-pool objects
        ObjectPairSpec("DV_O01_O05", c["O01"], c["O05"], "dev", "novel_combination"),
        ObjectPairSpec("DV_O02_O04", c["O02"], c["O04"], "dev", "novel_combination"),
        ObjectPairSpec("DV_O02_O06", c["O02"], c["O06"], "dev", "novel_combination"),
        # Pairs of completely unseen dev objects
        ObjectPairSpec("DV_O07_O08", c["O07"], c["O08"], "dev", "novel_objects"),
        ObjectPairSpec("DV_O07_O09", c["O07"], c["O09"], "dev", "novel_objects"),
        ObjectPairSpec("DV_O08_O09", c["O08"], c["O09"], "dev", "novel_objects"),
    )
    holdout_pairs = (
        # Novel combinations of train-pool objects
        ObjectPairSpec("HO_O01_O06", c["O01"], c["O06"], "holdout", "novel_combination"),
        ObjectPairSpec("HO_O03_O05", c["O03"], c["O05"], "holdout", "novel_combination"),
        # Pairs of completely unseen holdout objects
        ObjectPairSpec("HO_O10_O11", c["O10"], c["O11"], "holdout", "novel_objects"),
        ObjectPairSpec("HO_O10_O12", c["O10"], c["O12"], "holdout", "novel_objects"),
        ObjectPairSpec("HO_O10_O13", c["O10"], c["O13"], "holdout", "novel_objects"),
        ObjectPairSpec("HO_O11_O12", c["O11"], c["O12"], "holdout", "novel_objects"),
        ObjectPairSpec("HO_O11_O13", c["O11"], c["O13"], "holdout", "novel_objects"),
        ObjectPairSpec("HO_O12_O13", c["O12"], c["O13"], "holdout", "novel_objects"),
    )
    return {
        "train": train_pairs,
        "dev": dev_pairs,
        "holdout": holdout_pairs,
    }
