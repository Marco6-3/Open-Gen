"""Exhaustive 8-cell factorial benchmark generator for Task 01.

For every object pair ``(A, B)`` and kinematic episode block:
- Exhaustively constructs ``2 targets (A, B) x 2 demo layouts (AB, BA) x 2 current layouts (AB, BA) = 8 cells``.
- Forms the 8 cells as the exact ``4 demos x 2 current scenes`` Cartesian product within
  each block so that:
  1. ``I(demo; answer) == 0`` bits identically (each demo appears once with answer LEFT
     and once with answer RIGHT),
  2. ``I(current; answer) == 0`` bits identically (each current scene appears twice with
     answer LEFT and twice with answer RIGHT),
  3. Exact paired counterfactuals ("same current scene, swap demo target" and "keep demo,
     swap current objects") exist natively inside every 8-cell block.
- Enforces minimum kinematic trajectory separation across all distinct demonstrations
  across all splits so no two demonstrations are near-duplicates.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from typing import Any

from .schema import (
    COORD_CONVENTION,
    HOME_EE_POS,
    LEFT_X_BOUNDS,
    RIGHT_X_BOUNDS,
    TABLE_Y_BOUNDS,
    TASK_RULE_DECLARATION,
    ActionSide,
    CurrentScene,
    Demonstration,
    DemoStep,
    GroundTruthMeta,
    LayoutCode,
    ObjectPairSpec,
    PolicyInput,
    SplitName,
    TargetRole,
    Task01SplitDataset,
    VisibleObject,
    build_disjoint_pair_splits,
)


def _round_floats(obj: Any, digits: int = 8) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, (list, tuple)):
        return [_round_floats(v, digits) for v in obj]
    if isinstance(obj, dict):
        return {k: _round_floats(v, digits) for k, v in sorted(obj.items())}
    return obj


def policy_input_to_dict(obs: PolicyInput) -> dict[str, Any]:
    """Serialize a :class:`PolicyInput` into plain JSON-compatible primitives."""
    return {
        "demo": {
            "steps": [
                {
                    "t": step.t,
                    "objects": [
                        {
                            "visible_features": list(o.visible_features),
                            "position": list(o.position),
                        }
                        for o in step.objects
                    ],
                    "ee_position": list(step.ee_position),
                    "action_delta": list(step.action_delta),
                    "touch": step.touch,
                    "background": list(step.background),
                }
                for step in obs.demo.steps
            ]
        },
        "current": {
            "objects": [
                {
                    "visible_features": list(o.visible_features),
                    "position": list(o.position),
                }
                for o in obs.current.objects
            ],
            "ee_position": list(obs.current.ee_position),
            "background": list(obs.current.background),
        },
    }


def hash_demo(demo: Demonstration) -> str:
    payload = _round_floats(
        [
            (
                s.t,
                [(o.visible_features, o.position) for o in s.objects],
                s.ee_position,
                s.action_delta,
                s.touch,
                s.background,
            )
            for s in demo.steps
        ]
    )
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def hash_current_scene(scene: CurrentScene) -> str:
    payload = _round_floats(
        (
            [(o.visible_features, o.position) for o in scene.objects],
            scene.ee_position,
            scene.background,
        )
    )
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def hash_policy_input(obs: PolicyInput) -> str:
    """Compute a deterministic SHA-256 digest of a :class:`PolicyInput`."""
    payload = _round_floats(policy_input_to_dict(obs))
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _perturb_features(
    rng: random.Random,
    base: tuple[float, float, float, float, float, float],
    sigma: float,
) -> tuple[float, float, float, float, float, float]:
    vals = [
        round(min(1.0, max(0.0, v + (rng.gauss(0.0, sigma) if sigma > 0.0 else 0.0))), 6)
        for v in base
    ]
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def _sample_background(rng: random.Random) -> tuple[float, float, float, float]:
    return (
        round(rng.uniform(0.05, 0.95), 6),
        round(rng.uniform(0.05, 0.95), 6),
        round(rng.uniform(0.05, 0.95), 6),
        round(rng.uniform(0.05, 0.95), 6),
    )


def _distant_background(
    bg: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Construct a task-irrelevant background shifted far from ``bg`` in ``[0, 1]^4``."""
    shifted = tuple(round(v + 0.5 if v < 0.5 else v - 0.5, 6) for v in bg)
    return (shifted[0], shifted[1], shifted[2], shifted[3])


def _sample_anchor_pair(
    rng: random.Random,
) -> tuple[tuple[float, float], tuple[float, float]]:
    left_pos = (
        round(rng.uniform(LEFT_X_BOUNDS[0], LEFT_X_BOUNDS[1]), 6),
        round(rng.uniform(TABLE_Y_BOUNDS[0], TABLE_Y_BOUNDS[1]), 6),
    )
    right_pos = (
        round(rng.uniform(RIGHT_X_BOUNDS[0], RIGHT_X_BOUNDS[1]), 6),
        round(rng.uniform(TABLE_Y_BOUNDS[0], TABLE_Y_BOUNDS[1]), 6),
    )
    return left_pos, right_pos


def _kinematic_max_dist(
    traj1: tuple[tuple[float, float], ...],
    traj2: tuple[tuple[float, float], ...],
) -> float:
    return max(
        math.hypot(p1[0] - p2[0], p1[1] - p2[1])
        for p1, p2 in zip(traj1, traj2, strict=True)
    )


def _synthesize_ee_trajectory(
    rng: random.Random,
    target_pos: tuple[float, float],
    existing_trajectories: list[tuple[tuple[float, float], ...]],
    min_kinematic_sep_m: float = 0.022,
    n_steps: int = 12,
    dt: float = 0.1,
) -> tuple[tuple[tuple[float, float], ...], tuple[float, ...]]:
    """Synthesize a smooth 2D approach-and-touch trajectory distinct from prior ones."""
    for _ in range(512):
        start_x = round(HOME_EE_POS[0] + rng.uniform(-0.025, 0.025), 6)
        start_y = round(HOME_EE_POS[1] + rng.uniform(-0.020, 0.020), 6)
        ctrl_x = 0.5 * (start_x + target_pos[0]) + rng.uniform(-0.085, 0.085)
        ctrl_y = 0.5 * (start_y + target_pos[1]) + rng.uniform(-0.065, 0.065)
        touch_offset_x = rng.uniform(-0.006, 0.006)
        touch_offset_y = rng.uniform(-0.006, 0.006)
        end_x = target_pos[0] + touch_offset_x
        end_y = target_pos[1] + touch_offset_y

        positions: list[tuple[float, float]] = []
        touches: list[float] = []
        approach_steps = n_steps - 2  # final 2 steps dwell in contact
        for step_idx in range(n_steps):
            if step_idx < approach_steps:
                u = step_idx / float(approach_steps)
                # Minimum-jerk-like smooth progress s(u) = 3u^2 - 2u^3
                s = u * u * (3.0 - 2.0 * u)
                one_m = 1.0 - s
                px = one_m * one_m * start_x + 2.0 * one_m * s * ctrl_x + s * s * end_x
                py = one_m * one_m * start_y + 2.0 * one_m * s * ctrl_y + s * s * end_y
                touches.append(0.0)
            else:
                px = end_x
                py = end_y
                touches.append(1.0)
            positions.append((round(px, 6), round(py, 6)))

        cand = tuple(positions)
        if all(
            _kinematic_max_dist(cand, prev) >= min_kinematic_sep_m
            for prev in existing_trajectories
        ):
            existing_trajectories.append(cand)
            return cand, tuple(touches)

    raise RuntimeError(
        "Failed to sample a kinematically well-separated demonstration trajectory."
    )


def _build_demonstration(
    rng: random.Random,
    left_obj: VisibleObject,
    right_obj: VisibleObject,
    touch_side: ActionSide,
    bg: tuple[float, float, float, float],
    existing_trajectories: list[tuple[tuple[float, float], ...]],
    min_kinematic_sep_m: float,
    dt: float = 0.1,
) -> Demonstration:
    target_pos = left_obj.position if touch_side == "LEFT" else right_obj.position
    ee_positions, touches = _synthesize_ee_trajectory(
        rng=rng,
        target_pos=target_pos,
        existing_trajectories=existing_trajectories,
        min_kinematic_sep_m=min_kinematic_sep_m,
        dt=dt,
    )
    # Randomize slot ordering per demonstration so slot index carries zero information
    # about spatial side or object identity.
    objects = (
        (left_obj, right_obj) if rng.random() < 0.5 else (right_obj, left_obj)
    )
    steps: list[DemoStep] = []
    for idx, (ee_pos, touch) in enumerate(zip(ee_positions, touches, strict=True)):
        if idx + 1 < len(ee_positions):
            nxt = ee_positions[idx + 1]
            delta = (round(nxt[0] - ee_pos[0], 6), round(nxt[1] - ee_pos[1], 6))
        else:
            delta = (0.0, 0.0)
        steps.append(
            DemoStep(
                t=round(idx * dt, 4),
                objects=objects,
                ee_position=ee_pos,
                action_delta=delta,
                touch=touch,
                background=bg,
            )
        )
    return Demonstration(steps=tuple(steps))


def _generate_split_from_pairs(
    split: SplitName,
    pairs: tuple[ObjectPairSpec, ...],
    seed: int,
    blocks_per_pair: int,
    feature_sigma: float,
    min_kinematic_sep_m: float,
    existing_trajectories: list[tuple[tuple[float, float], ...]],
) -> Task01SplitDataset:
    gen_rng = random.Random(seed)
    unshuffled: list[tuple[PolicyInput, GroundTruthMeta, PolicyInput]] = []

    for pair in pairs:
        for block_idx in range(blocks_per_pair):
            # Sample observed visual features separately for demo and current contexts.
            demo_feat_a = _perturb_features(
                gen_rng, pair.obj_a.canonical_features, feature_sigma
            )
            demo_feat_b = _perturb_features(
                gen_rng, pair.obj_b.canonical_features, feature_sigma
            )
            curr_feat_a = _perturb_features(
                gen_rng, pair.obj_a.canonical_features, feature_sigma
            )
            curr_feat_b = _perturb_features(
                gen_rng, pair.obj_b.canonical_features, feature_sigma
            )

            # Sample distinct 2D table anchor positions for demo_AB, demo_BA, and current.
            while True:
                demo_ab_left, demo_ab_right = _sample_anchor_pair(gen_rng)
                demo_ba_left, demo_ba_right = _sample_anchor_pair(gen_rng)
                if (
                    math.hypot(
                        demo_ab_left[0] - demo_ba_left[0],
                        demo_ab_left[1] - demo_ba_left[1],
                    )
                    >= 0.025
                    and math.hypot(
                        demo_ab_right[0] - demo_ba_right[0],
                        demo_ab_right[1] - demo_ba_right[1],
                    )
                    >= 0.025
                ):
                    break

            while True:
                curr_left, curr_right = _sample_anchor_pair(gen_rng)
                if (
                    math.hypot(
                        curr_left[0] - demo_ab_left[0],
                        curr_left[1] - demo_ab_left[1],
                    )
                    >= 0.025
                    and math.hypot(
                        curr_left[0] - demo_ba_left[0],
                        curr_left[1] - demo_ba_left[1],
                    )
                    >= 0.025
                ):
                    break

            bg_demo_ab = _sample_background(gen_rng)
            bg_demo_ba = _sample_background(gen_rng)
            bg_curr = _sample_background(gen_rng)
            bg_curr_alt = _distant_background(bg_curr)
            curr_ee = (
                round(HOME_EE_POS[0] + gen_rng.uniform(-0.015, 0.015), 6),
                round(HOME_EE_POS[1] + gen_rng.uniform(-0.015, 0.015), 6),
            )

            # Build the 4 demonstrations of this 8-cell block.
            d_ab_obj_a = VisibleObject(demo_feat_a, demo_ab_left)
            d_ab_obj_b = VisibleObject(demo_feat_b, demo_ab_right)
            demo_a_ab = _build_demonstration(
                gen_rng,
                left_obj=d_ab_obj_a,
                right_obj=d_ab_obj_b,
                touch_side="LEFT",
                bg=bg_demo_ab,
                existing_trajectories=existing_trajectories,
                min_kinematic_sep_m=min_kinematic_sep_m,
            )
            demo_b_ab = _build_demonstration(
                gen_rng,
                left_obj=d_ab_obj_a,
                right_obj=d_ab_obj_b,
                touch_side="RIGHT",
                bg=bg_demo_ab,
                existing_trajectories=existing_trajectories,
                min_kinematic_sep_m=min_kinematic_sep_m,
            )

            d_ba_obj_b = VisibleObject(demo_feat_b, demo_ba_left)
            d_ba_obj_a = VisibleObject(demo_feat_a, demo_ba_right)
            demo_a_ba = _build_demonstration(
                gen_rng,
                left_obj=d_ba_obj_b,
                right_obj=d_ba_obj_a,
                touch_side="RIGHT",
                bg=bg_demo_ba,
                existing_trajectories=existing_trajectories,
                min_kinematic_sep_m=min_kinematic_sep_m,
            )
            demo_b_ba = _build_demonstration(
                gen_rng,
                left_obj=d_ba_obj_b,
                right_obj=d_ba_obj_a,
                touch_side="LEFT",
                bg=bg_demo_ba,
                existing_trajectories=existing_trajectories,
                min_kinematic_sep_m=min_kinematic_sep_m,
            )

            demos: dict[tuple[TargetRole, LayoutCode], tuple[Demonstration, ActionSide]] = {
                ("A", "AB"): (demo_a_ab, "LEFT"),
                ("B", "AB"): (demo_b_ab, "RIGHT"),
                ("A", "BA"): (demo_a_ba, "RIGHT"),
                ("B", "BA"): (demo_b_ba, "LEFT"),
            }

            # Build the 2 current scenes S_AB and S_BA (exact object swap on current anchors).
            c_ab_left_a = VisibleObject(curr_feat_a, curr_left)
            c_ab_right_b = VisibleObject(curr_feat_b, curr_right)
            c_ab_objs = (
                (c_ab_left_a, c_ab_right_b)
                if gen_rng.random() < 0.5
                else (c_ab_right_b, c_ab_left_a)
            )
            scene_ab = CurrentScene(c_ab_objs, curr_ee, bg_curr)
            scene_ab_alt_bg = CurrentScene(c_ab_objs, curr_ee, bg_curr_alt)

            c_ba_left_b = VisibleObject(curr_feat_b, curr_left)
            c_ba_right_a = VisibleObject(curr_feat_a, curr_right)
            c_ba_objs = (
                (c_ba_left_b, c_ba_right_a)
                if gen_rng.random() < 0.5
                else (c_ba_right_a, c_ba_left_b)
            )
            scene_ba = CurrentScene(c_ba_objs, curr_ee, bg_curr)
            scene_ba_alt_bg = CurrentScene(c_ba_objs, curr_ee, bg_curr_alt)

            scenes: dict[LayoutCode, tuple[CurrentScene, CurrentScene]] = {
                "AB": (scene_ab, scene_ab_alt_bg),
                "BA": (scene_ba, scene_ba_alt_bg),
            }

            # Exhaustive 2 x 2 x 2 = 8 factorial cells.
            for target_role in ("A", "B"):
                t_role: TargetRole = target_role
                for demo_layout in ("AB", "BA"):
                    d_lay: LayoutCode = demo_layout
                    demo_obj, demo_dir = demos[(t_role, d_lay)]
                    d_uid = hash_demo(demo_obj)[:16]
                    for curr_layout in ("AB", "BA"):
                        c_lay: LayoutCode = curr_layout
                        curr_scene, curr_scene_alt = scenes[c_lay]
                        c_uid = hash_current_scene(curr_scene)[:16]

                        if t_role == "A":
                            expected: ActionSide = "LEFT" if c_lay == "AB" else "RIGHT"
                            touched_code = pair.obj_a.code
                        else:
                            expected = "RIGHT" if c_lay == "AB" else "LEFT"
                            touched_code = pair.obj_b.code

                        p_input = PolicyInput(demo=demo_obj, current=curr_scene)
                        p_input_alt = PolicyInput(demo=demo_obj, current=curr_scene_alt)
                        cell_code = f"T{t_role}_D{d_lay}_C{c_lay}"
                        sample_uid = (
                            f"{split}:{pair.pair_id}:b{block_idx:02d}:{cell_code}"
                        )
                        meta = GroundTruthMeta(
                            sample_uid=sample_uid,
                            input_sha256=hash_policy_input(p_input),
                            demo_uid=d_uid,
                            current_uid=c_uid,
                            split=split,
                            novelty=pair.novelty,
                            pair_id=pair.pair_id,
                            block_index=block_idx,
                            obj_a_code=pair.obj_a.code,
                            obj_b_code=pair.obj_b.code,
                            target_role=t_role,
                            touched_object_code=touched_code,
                            demo_layout=d_lay,
                            current_layout=c_lay,
                            demo_direction=demo_dir,
                            expected_answer=expected,
                            is_same_layout=(d_lay == c_lay),
                            cell_code=cell_code,
                            shuffled_position=-1,
                        )
                        unshuffled.append((p_input, meta, p_input_alt))

    # Shuffle sample order deterministically with an independent permutation RNG.
    shuffle_rng = random.Random(seed ^ 0x5A5A5A5A)
    indices = list(range(len(unshuffled)))
    shuffle_rng.shuffle(indices)

    shuffled_inputs: list[PolicyInput] = []
    shuffled_gt: list[GroundTruthMeta] = []
    bg_probes: list[tuple[str, PolicyInput, ActionSide]] = []

    for out_pos, src_idx in enumerate(indices):
        p_in, meta, p_in_alt = unshuffled[src_idx]
        updated_meta = GroundTruthMeta(
            sample_uid=meta.sample_uid,
            input_sha256=meta.input_sha256,
            demo_uid=meta.demo_uid,
            current_uid=meta.current_uid,
            split=meta.split,
            novelty=meta.novelty,
            pair_id=meta.pair_id,
            block_index=meta.block_index,
            obj_a_code=meta.obj_a_code,
            obj_b_code=meta.obj_b_code,
            target_role=meta.target_role,
            touched_object_code=meta.touched_object_code,
            demo_layout=meta.demo_layout,
            current_layout=meta.current_layout,
            demo_direction=meta.demo_direction,
            expected_answer=meta.expected_answer,
            is_same_layout=meta.is_same_layout,
            cell_code=meta.cell_code,
            shuffled_position=out_pos,
        )
        shuffled_inputs.append(p_in)
        shuffled_gt.append(updated_meta)
        bg_probes.append((meta.sample_uid, p_in_alt, meta.expected_answer))

    return Task01SplitDataset(
        split=split,
        seed=seed,
        coord_convention=COORD_CONVENTION,
        rule_declaration=TASK_RULE_DECLARATION,
        inputs=tuple(shuffled_inputs),
        ground_truth=tuple(shuffled_gt),
        background_probes=tuple(bg_probes),
    )


def generate_all_splits(
    seed: int = 20261213,
    blocks_per_pair: int = 2,
    feature_sigma: float = 0.012,
    min_kinematic_sep_m: float = 0.018,
) -> dict[SplitName, Task01SplitDataset]:
    """Generate disjoint ``train``, ``dev``, and ``holdout`` 8-cell splits.

    Demonstrations across all three splits share one kinematic collision-avoidance
    registry so no trajectory in ``dev`` or ``holdout`` is a near-duplicate of ``train``.
    """
    pair_splits = build_disjoint_pair_splits()
    shared_trajectories: list[tuple[tuple[float, float], ...]] = []
    split_offsets: dict[SplitName, int] = {
        "train": 101,
        "dev": 202,
        "holdout": 303,
    }
    out: dict[SplitName, Task01SplitDataset] = {}
    for split_name in ("train", "dev", "holdout"):
        s_name: SplitName = split_name
        out[s_name] = _generate_split_from_pairs(
            split=s_name,
            pairs=pair_splits[s_name],
            seed=seed + split_offsets[s_name],
            blocks_per_pair=blocks_per_pair,
            feature_sigma=feature_sigma,
            min_kinematic_sep_m=min_kinematic_sep_m,
            existing_trajectories=shared_trajectories,
        )
    return out


def extract_minimal_counterexamples(
    dev_dataset: Task01SplitDataset,
) -> dict[str, dict[str, Any]]:
    """Extract two minimal single-sample counterexamples from ``dev``:

    1. ``breaks_copy_demo_direction``: swapped-layout cell ``TA_DAB_CBA`` where copying
       the demo's ``LEFT`` motion selects the wrong object (true answer: ``RIGHT``).
    2. ``breaks_reverse_demo_direction``: same-layout cell ``TA_DAB_CAB`` where blindly
       reversing the demo's ``LEFT`` motion selects the wrong object (true answer: ``LEFT``).
    """
    by_key: dict[tuple[str, int, str], tuple[PolicyInput, GroundTruthMeta]] = {
        (m.pair_id, m.block_index, m.cell_code): (inp, m)
        for inp, m in zip(dev_dataset.inputs, dev_dataset.ground_truth, strict=True)
    }
    # Pick the first dev pair, block 0.
    first_pair_id = sorted({m.pair_id for m in dev_dataset.ground_truth})[0]
    copy_fail_in, copy_fail_gt = by_key[(first_pair_id, 0, "TA_DAB_CBA")]
    rev_fail_in, rev_fail_gt = by_key[(first_pair_id, 0, "TA_DAB_CAB")]

    return {
        "breaks_copy_demo_direction": {
            "summary": (
                "Swapped layout: demonstration touches object A on the LEFT (x < 0), "
                "but in the current scene object A moved to the RIGHT (x > 0). "
                "Copying the demonstration direction outputs LEFT and touches distractor B."
            ),
            "sample_uid": copy_fail_gt.sample_uid,
            "cell_code": copy_fail_gt.cell_code,
            "demo_layout": copy_fail_gt.demo_layout,
            "current_layout": copy_fail_gt.current_layout,
            "demo_direction": copy_fail_gt.demo_direction,
            "expected_answer": copy_fail_gt.expected_answer,
            "policy_input": policy_input_to_dict(copy_fail_in),
            "_raw_input": copy_fail_in,
        },
        "breaks_reverse_demo_direction": {
            "summary": (
                "Same layout: demonstration touches object A on the LEFT (x < 0), "
                "and in the current scene object A remains on the LEFT (x < 0). "
                "Always reversing the demonstration direction outputs RIGHT and touches distractor B."
            ),
            "sample_uid": rev_fail_gt.sample_uid,
            "cell_code": rev_fail_gt.cell_code,
            "demo_layout": rev_fail_gt.demo_layout,
            "current_layout": rev_fail_gt.current_layout,
            "demo_direction": rev_fail_gt.demo_direction,
            "expected_answer": rev_fail_gt.expected_answer,
            "policy_input": policy_input_to_dict(rev_fail_in),
            "_raw_input": rev_fail_in,
        },
    }
