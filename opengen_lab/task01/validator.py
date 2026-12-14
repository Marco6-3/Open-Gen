"""Fail-closed dataset integrity, near-duplicate, counterfactual, and anti-leakage checks."""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from .generator import hash_current_scene, hash_demo, hash_policy_input
from .policies import PolicyFn, match_touched_object
from .schema import (
    OBJECT_CATALOG,
    ActionSide,
    Demonstration,
    GroundTruthMeta,
    PolicyInput,
    SplitName,
    Task01SplitDataset,
    VisibleObject,
)


class DatasetIntegrityError(AssertionError):
    """Raised when a Task 01 dataset violates grid completeness, pairing, or anti-leakage."""


CANONICAL_8_CELLS: frozenset[tuple[str, str, str]] = frozenset(
    (t, dl, cl)
    for t in ("A", "B")
    for dl in ("AB", "BA")
    for cl in ("AB", "BA")
)

FORBIDDEN_KEY_SUBSTRINGS: tuple[str, ...] = (
    "target",
    "answer",
    "label",
    "expected",
    "ground_truth",
    "gt_",
    "object_id",
    "obj_id",
    "code",
    "pair_id",
    "task",
    "name",
    "cell",
    "layout",
    "split",
    "index",
    "order",
    "uid",
    "sha",
    "future",
    "role",
    "novelty",
)


def _l2(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b, strict=True)))


def _spatial_pair(
    objects: tuple[VisibleObject, VisibleObject],
) -> tuple[VisibleObject, VisibleObject]:
    """Return ``(left_obj, right_obj)`` and verify strict coordinate convention."""
    o0, o1 = objects
    if o0.position[0] < 0.0 and o1.position[0] > 0.0:
        return o0, o1
    if o1.position[0] < 0.0 and o0.position[0] > 0.0:
        return o1, o0
    raise DatasetIntegrityError(
        f"Coordinate convention violated: expected one x < 0 and one x > 0, "
        f"got x0={o0.position[0]}, x1={o1.position[0]}"
    )


def _demo_kinematic_trace(demo: Demonstration) -> tuple[tuple[float, float], ...]:
    return tuple(step.ee_position for step in demo.steps)


def _demo_full_vector(demo: Demonstration) -> tuple[float, ...]:
    left_obj, right_obj = _spatial_pair(demo.steps[0].objects)
    vec: list[float] = []
    vec.extend(left_obj.visible_features)
    vec.extend(left_obj.position)
    vec.extend(right_obj.visible_features)
    vec.extend(right_obj.position)
    for step in demo.steps:
        vec.extend(step.ee_position)
        vec.extend(step.action_delta)
        vec.append(step.touch)
    return tuple(vec)


def check_exhaustive_8cell_grid(dataset: Task01SplitDataset) -> dict[str, int]:
    """Verify every ``(pair_id, block_index)`` has all 8 factorial cells with no missing/extra."""
    if len(dataset.inputs) != len(dataset.ground_truth):
        raise DatasetIntegrityError(
            f"inputs/ground_truth length mismatch: {len(dataset.inputs)} != {len(dataset.ground_truth)}"
        )
    if len(dataset.inputs) == 0:
        raise DatasetIntegrityError("Dataset is empty.")

    cells_by_block: dict[tuple[str, int], list[tuple[str, str, str]]] = defaultdict(list)
    for meta in dataset.ground_truth:
        key = (meta.pair_id, meta.block_index)
        cells_by_block[key].append(
            (meta.target_role, meta.demo_layout, meta.current_layout)
        )

    for block_key, cell_list in cells_by_block.items():
        if len(cell_list) != 8:
            missing = CANONICAL_8_CELLS - set(cell_list)
            raise DatasetIntegrityError(
                f"Block {block_key} has {len(cell_list)} cells instead of 8; missing={sorted(missing)}"
            )
        if frozenset(cell_list) != CANONICAL_8_CELLS:
            missing = CANONICAL_8_CELLS - set(cell_list)
            raise DatasetIntegrityError(
                f"Block {block_key} fails exhaustive 8-cell check; missing={sorted(missing)}"
            )

    return {
        "n_samples": len(dataset.inputs),
        "n_blocks": len(cells_by_block),
        "n_pairs": len({k[0] for k in cells_by_block}),
    }


def check_disjoint_object_pair_splits(
    datasets: dict[SplitName, Task01SplitDataset],
) -> dict[str, Any]:
    """Verify ``train``, ``dev``, and ``holdout`` have strictly disjoint object pairs."""
    pairs_by_split: dict[str, set[frozenset[str]]] = {}
    for split_name, ds in datasets.items():
        pair_set: set[frozenset[str]] = set()
        for inp, meta in zip(ds.inputs, ds.ground_truth, strict=True):
            if meta.obj_a_code == meta.obj_b_code:
                raise DatasetIntegrityError(
                    f"Indistinguishable pair in {meta.sample_uid}: {meta.obj_a_code}"
                )
            # Also verify visible features of the two objects are genuinely distinct.
            c_left, c_right = _spatial_pair(inp.current.objects)
            feat_dist = _l2(c_left.visible_features, c_right.visible_features)
            if feat_dist < 0.25:
                raise DatasetIntegrityError(
                    f"Objects in {meta.sample_uid} are not visually distinguishable (d={feat_dist:.4f})"
                )
            pair_set.add(frozenset((meta.obj_a_code, meta.obj_b_code)))
        pairs_by_split[split_name] = pair_set

    split_names = list(pairs_by_split.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = pairs_by_split[s1] & pairs_by_split[s2]
            if overlap:
                readable = [sorted(p) for p in overlap]
                raise DatasetIntegrityError(
                    f"Object-pair overlap detected between splits '{s1}' and '{s2}': {readable}"
                )

    return {
        split_name: len(pair_set) for split_name, pair_set in pairs_by_split.items()
    }


def check_no_duplicates_and_near_duplicates(
    datasets: dict[SplitName, Task01SplitDataset],
    min_kinematic_sep_m: float = 0.015,
    min_full_rms_sep: float = 0.008,
) -> dict[str, float | int]:
    """Check for exact duplicate samples and near-duplicate demonstration trajectories."""
    seen_uids: set[str] = set()
    seen_input_hashes: set[str] = set()

    # Key unique demonstrations by their canonical demo slot (4 distinct demos per 8-cell block).
    unique_demos: dict[tuple[str, str, int, str, str], Demonstration] = {}

    for split_name, ds in datasets.items():
        for inp, meta in zip(ds.inputs, ds.ground_truth, strict=True):
            if meta.sample_uid in seen_uids:
                raise DatasetIntegrityError(f"Duplicate sample_uid: {meta.sample_uid}")
            seen_uids.add(meta.sample_uid)

            digest = hash_policy_input(inp)
            if digest in seen_input_hashes:
                raise DatasetIntegrityError(
                    f"Exact duplicate PolicyInput detected at {meta.sample_uid}"
                )
            seen_input_hashes.add(digest)

            demo_slot_key = (
                split_name,
                meta.pair_id,
                meta.block_index,
                meta.target_role,
                meta.demo_layout,
            )
            if demo_slot_key in unique_demos:
                # Within the 4x2 Cartesian block, the 2 cells sharing (target, demo_layout)
                # must reference the exact same demonstration.
                if hash_demo(unique_demos[demo_slot_key]) != hash_demo(inp.demo):
                    raise DatasetIntegrityError(
                        f"Inconsistent demo reuse inside block for {demo_slot_key}"
                    )
            else:
                unique_demos[demo_slot_key] = inp.demo

    demo_items = list(unique_demos.items())
    kin_traces = [(k, _demo_kinematic_trace(d)) for k, d in demo_items]
    full_vecs = [(k, _demo_full_vector(d)) for k, d in demo_items]

    min_kin_within = float("inf")
    min_kin_cross = float("inf")
    min_full_dist = float("inf")

    for i in range(len(demo_items)):
        k1, tr1 = kin_traces[i]
        _, fv1 = full_vecs[i]
        for j in range(i + 1, len(demo_items)):
            k2, tr2 = kin_traces[j]
            _, fv2 = full_vecs[j]
            if len(tr1) != len(tr2):
                continue
            kin_d = max(
                math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                for p1, p2 in zip(tr1, tr2, strict=True)
            )
            rms_full = _l2(fv1, fv2) / math.sqrt(len(fv1))

            if k1[0] == k2[0]:
                min_kin_within = min(min_kin_within, kin_d)
            else:
                min_kin_cross = min(min_kin_cross, kin_d)
            min_full_dist = min(min_full_dist, rms_full)

            if kin_d < min_kinematic_sep_m:
                raise DatasetIntegrityError(
                    f"Near-duplicate kinematic trajectory between {k1} and {k2}: "
                    f"max_dist={kin_d:.5f} m < {min_kinematic_sep_m:.5f} m"
                )
            if rms_full < min_full_rms_sep:
                raise DatasetIntegrityError(
                    f"Near-duplicate full trajectory between {k1} and {k2}: "
                    f"rms_dist={rms_full:.5f} < {min_full_rms_sep:.5f}"
                )

    return {
        "n_unique_samples": len(seen_input_hashes),
        "n_unique_demos": len(unique_demos),
        "min_kinematic_sep_within_split_m": round(min_kin_within, 6)
        if math.isfinite(min_kin_within)
        else 0.0,
        "min_kinematic_sep_cross_split_m": round(min_kin_cross, 6)
        if math.isfinite(min_kin_cross)
        else 0.0,
        "min_full_rms_sep": round(min_full_dist, 6)
        if math.isfinite(min_full_dist)
        else 0.0,
    }


def check_shuffle_pairing_integrity(dataset: Task01SplitDataset) -> dict[str, Any]:
    """Verify shuffled inputs match ground-truth hashes, object pairs, and recomputed labels."""
    if len(dataset.inputs) != len(dataset.ground_truth):
        raise DatasetIntegrityError("Mismatched inputs and ground_truth lengths.")

    # Verify order is actually shuffled relative to lexicographic (pair_id, block, cell_code).
    if len(dataset.ground_truth) >= 8:
        natural_keys = [
            (m.pair_id, m.block_index, m.cell_code) for m in dataset.ground_truth
        ]
        if natural_keys == sorted(natural_keys):
            raise DatasetIntegrityError(
                "Sample sequence is unshuffled (still in canonical lexicographic order)."
            )

    for idx, (inp, meta) in enumerate(
        zip(dataset.inputs, dataset.ground_truth, strict=True)
    ):
        if meta.shuffled_position != idx:
            raise DatasetIntegrityError(
                f"shuffled_position mismatch at idx={idx}: meta says {meta.shuffled_position}"
            )
        actual_sha = hash_policy_input(inp)
        if actual_sha != meta.input_sha256:
            raise DatasetIntegrityError(
                f"Corrupted shuffle pairing at idx={idx} ({meta.sample_uid}): "
                f"input hash {actual_sha[:12]} != expected {meta.input_sha256[:12]}"
            )

        # First-principles geometric and visual verification against catalog archetypes.
        arch_a = OBJECT_CATALOG[meta.obj_a_code].canonical_features
        arch_b = OBJECT_CATALOG[meta.obj_b_code].canonical_features

        d_left, d_right = _spatial_pair(inp.demo.steps[0].objects)
        c_left, c_right = _spatial_pair(inp.current.objects)

        # Identify demo layout from visual features.
        d_ab_cost = _l2(d_left.visible_features, arch_a) + _l2(
            d_right.visible_features, arch_b
        )
        d_ba_cost = _l2(d_left.visible_features, arch_b) + _l2(
            d_right.visible_features, arch_a
        )
        if min(d_ab_cost, d_ba_cost) > 0.25:
            raise DatasetIntegrityError(
                f"Demo objects in {meta.sample_uid} do not match pair ({meta.obj_a_code}, {meta.obj_b_code})"
            )
        inferred_demo_layout = "AB" if d_ab_cost < d_ba_cost else "BA"

        # Identify current layout from visual features (catches mismatched demo/current pair!).
        c_ab_cost = _l2(c_left.visible_features, arch_a) + _l2(
            c_right.visible_features, arch_b
        )
        c_ba_cost = _l2(c_left.visible_features, arch_b) + _l2(
            c_right.visible_features, arch_a
        )
        if min(c_ab_cost, c_ba_cost) > 0.25:
            raise DatasetIntegrityError(
                f"Current scene objects in {meta.sample_uid} do not match demo pair "
                f"({meta.obj_a_code}, {meta.obj_b_code})"
            )
        inferred_curr_layout = "AB" if c_ab_cost < c_ba_cost else "BA"

        # Identify touched demo side & object from contact step.
        touch_steps = [s for s in inp.demo.steps if s.touch >= 0.5]
        if not touch_steps:
            raise DatasetIntegrityError(
                f"Demonstration in {meta.sample_uid} has no touch step."
            )
        touch_pos = touch_steps[0].ee_position
        dist_left = math.hypot(
            touch_pos[0] - d_left.position[0], touch_pos[1] - d_left.position[1]
        )
        dist_right = math.hypot(
            touch_pos[0] - d_right.position[0], touch_pos[1] - d_right.position[1]
        )
        if min(dist_left, dist_right) > 0.05:
            raise DatasetIntegrityError(
                f"Touch position in {meta.sample_uid} failed to contact either demo object."
            )
        inferred_demo_dir: ActionSide = "LEFT" if dist_left < dist_right else "RIGHT"

        if inferred_demo_layout == "AB":
            inferred_target = "A" if inferred_demo_dir == "LEFT" else "B"
        else:
            inferred_target = "B" if inferred_demo_dir == "LEFT" else "A"

        if inferred_target == "A":
            inferred_answer: ActionSide = (
                "LEFT" if inferred_curr_layout == "AB" else "RIGHT"
            )
        else:
            inferred_answer = "RIGHT" if inferred_curr_layout == "AB" else "LEFT"

        if (
            inferred_demo_layout != meta.demo_layout
            or inferred_curr_layout != meta.current_layout
            or inferred_demo_dir != meta.demo_direction
            or inferred_target != meta.target_role
            or inferred_answer != meta.expected_answer
        ):
            raise DatasetIntegrityError(
                f"Label mismatch at {meta.sample_uid}: inferred="
                f"({inferred_target}, {inferred_demo_layout}, {inferred_curr_layout}, {inferred_answer}) "
                f"vs meta=({meta.target_role}, {meta.demo_layout}, {meta.current_layout}, {meta.expected_answer})"
            )

    return {"verified_pairs": len(dataset.inputs)}


def _audit_object_tree_for_leaks(node: Any, path: str = "PolicyInput") -> None:
    """Recursively ensure no forbidden field names or string tokens exist in a PolicyInput."""
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        for f in dataclasses.fields(node):
            low = f.name.lower()
            for bad in FORBIDDEN_KEY_SUBSTRINGS:
                if bad in low:
                    raise DatasetIntegrityError(
                        f"Forbidden field name '{f.name}' at {path}.{f.name}"
                    )
            _audit_object_tree_for_leaks(getattr(node, f.name), f"{path}.{f.name}")
        # Also verify no extra dynamic attributes were monkey-patched onto the instance.
        if hasattr(node, "__dict__"):
            for k in node.__dict__:
                low = k.lower()
                for bad in FORBIDDEN_KEY_SUBSTRINGS:
                    if bad in low:
                        raise DatasetIntegrityError(
                            f"Forbidden dynamic attribute '{k}' at {path}.{k}"
                        )
    elif isinstance(node, dict):
        for k, v in node.items():
            low = str(k).lower()
            for bad in FORBIDDEN_KEY_SUBSTRINGS:
                if bad in low:
                    raise DatasetIntegrityError(
                        f"Forbidden dict key '{k}' at {path}[{k!r}]"
                    )
            _audit_object_tree_for_leaks(v, f"{path}[{k!r}]")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            _audit_object_tree_for_leaks(v, f"{path}[{i}]")
    elif isinstance(node, str):
        raise DatasetIntegrityError(
            f"String token leak detected inside PolicyInput at {path}: {node!r}"
        )
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        if not math.isfinite(float(node)):
            raise DatasetIntegrityError(f"Non-finite numeric value at {path}: {node}")
    else:
        raise DatasetIntegrityError(
            f"Disallowed value type {type(node).__name__} inside PolicyInput at {path}"
        )


def check_no_target_leakage(
    dataset: Task01SplitDataset,
    extra_raw_inputs: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Multi-layer target leakage audit:

    1. Recursive schema & value inspection (no IDs, names, labels, strings, or future steps).
    2. Exact Bayes-optimal ``current``-only oracle accuracy must equal 0.50 (zero leak in scene).
    3. Exact Bayes-optimal ``demo``-only oracle accuracy must equal 0.50 (zero leak in demo).
    4. Slot-index correspondence shortcut accuracy must remain within chance bounds around 0.50.
    """
    for inp in dataset.inputs:
        _audit_object_tree_for_leaks(inp)
        # Ensure current sceneee_position is near neutral start (no future touch leaked into current!).
        if abs(inp.current.ee_position[0]) > 0.08:
            raise DatasetIntegrityError(
                f"Future EE position leaked into CurrentScene: x={inp.current.ee_position[0]}"
            )

    if extra_raw_inputs is not None:
        for obj in extra_raw_inputs:
            _audit_object_tree_for_leaks(obj)

    # Layer 2a: Optimal Bayes classifier using ONLY CurrentScene (no demo).
    by_curr: dict[str, dict[ActionSide, int]] = defaultdict(
        lambda: {"LEFT": 0, "RIGHT": 0}
    )
    # Layer 2b: Optimal Bayes classifier using ONLY Demonstration (no current scene).
    by_demo: dict[str, dict[ActionSide, int]] = defaultdict(
        lambda: {"LEFT": 0, "RIGHT": 0}
    )

    slot_shortcut_hits = 0
    n_total = len(dataset.inputs)

    for inp, meta in zip(dataset.inputs, dataset.ground_truth, strict=True):
        c_hash = hash_current_scene(inp.current)
        d_hash = hash_demo(inp.demo)
        by_curr[c_hash][meta.expected_answer] += 1
        by_demo[d_hash][meta.expected_answer] += 1

        # Layer 3: Test whether matching slot index (0 vs 1) between demo and current leaks target.
        touch_step = next((s for s in inp.demo.steps if s.touch >= 0.5), inp.demo.steps[-1])
        d0 = math.hypot(
            touch_step.objects[0].position[0] - touch_step.ee_position[0],
            touch_step.objects[0].position[1] - touch_step.ee_position[1],
        )
        d1 = math.hypot(
            touch_step.objects[1].position[0] - touch_step.ee_position[0],
            touch_step.objects[1].position[1] - touch_step.ee_position[1],
        )
        touched_slot = 0 if d0 < d1 else 1
        slot_matched_obj = inp.current.objects[touched_slot]
        slot_pred: ActionSide = "LEFT" if slot_matched_obj.position[0] < 0.0 else "RIGHT"
        if slot_pred == meta.expected_answer:
            slot_shortcut_hits += 1

    bayes_curr_only_acc = (
        sum(max(counts["LEFT"], counts["RIGHT"]) for counts in by_curr.values())
        / n_total
    )
    bayes_demo_only_acc = (
        sum(max(counts["LEFT"], counts["RIGHT"]) for counts in by_demo.values())
        / n_total
    )
    slot_shortcut_acc = slot_shortcut_hits / n_total

    if abs(bayes_curr_only_acc - 0.5) > 1e-9:
        raise DatasetIntegrityError(
            f"Target leakage in CurrentScene! Optimal no-demo Bayes oracle achieved "
            f"{bayes_curr_only_acc:.4f} != 0.5000"
        )
    if abs(bayes_demo_only_acc - 0.5) > 1e-9:
        raise DatasetIntegrityError(
            f"Target leakage in Demonstration! Optimal demo-only Bayes oracle achieved "
            f"{bayes_demo_only_acc:.4f} != 0.5000"
        )
    # Binomial 4-sigma guard on slot-index shortcut around 0.5.
    max_dev = max(4.0 * math.sqrt(0.25 / n_total), 0.15)
    if abs(slot_shortcut_acc - 0.5) > max_dev:
        raise DatasetIntegrityError(
            f"Slot-index correspondence leak detected! Accuracy={slot_shortcut_acc:.4f} "
            f"(allowed 0.50 +/- {max_dev:.4f})"
        )

    return {
        "optimal_no_demo_oracle_acc": round(bayes_curr_only_acc, 6),
        "optimal_demo_only_oracle_acc": round(bayes_demo_only_acc, 6),
        "slot_index_shortcut_acc": round(slot_shortcut_acc, 6),
    }


def check_counterfactual_contracts(
    dataset: Task01SplitDataset,
    policies: dict[str, PolicyFn] | None = None,
) -> dict[str, Any]:
    """Verify the three counterfactual contracts required by Task 01:

    1. Same current scene, swap demo target -> ground-truth answer & relational policy MUST flip.
    2. Keep demo, swap current objects -> ground-truth answer & relational policy MUST flip.
    3. Change task-irrelevant background -> ground-truth answer & all policies MUST stay invariant.
    """
    by_cell: dict[tuple[str, int, str, str, str], tuple[PolicyInput, GroundTruthMeta]] = {
        (
            m.pair_id,
            m.block_index,
            m.target_role,
            m.demo_layout,
            m.current_layout,
        ): (inp, m)
        for inp, m in zip(dataset.inputs, dataset.ground_truth, strict=True)
    }

    blocks = sorted({(m.pair_id, m.block_index) for m in dataset.ground_truth})
    demo_swap_pairs = 0
    demo_swap_flips = 0
    layout_swap_pairs = 0
    layout_swap_flips = 0

    for pair_id, blk in blocks:
        # 1. Same current scene, swap demo target (A <-> B) under identical demo_layout & current_layout.
        for d_lay in ("AB", "BA"):
            for c_lay in ("AB", "BA"):
                in_a, gt_a = by_cell[(pair_id, blk, "A", d_lay, c_lay)]
                in_b, gt_b = by_cell[(pair_id, blk, "B", d_lay, c_lay)]
                if hash_current_scene(in_a.current) != hash_current_scene(in_b.current):
                    raise DatasetIntegrityError(
                        f"Demo-swap pair in ({pair_id}, {blk}, D={d_lay}, C={c_lay}) "
                        f"does not share an identical current scene!"
                    )
                if gt_a.expected_answer == gt_b.expected_answer:
                    raise DatasetIntegrityError(
                        f"Ground-truth answer failed to flip under demo target swap at ({pair_id}, {blk})"
                    )
                demo_swap_pairs += 1
                if match_touched_object(in_a) != match_touched_object(in_b):
                    demo_swap_flips += 1

        # 2. Keep demo, swap current objects (CAB <-> CBA) under identical target_role & demo_layout.
        for t_role in ("A", "B"):
            for d_lay in ("AB", "BA"):
                in_ab, gt_ab = by_cell[(pair_id, blk, t_role, d_lay, "AB")]
                in_ba, gt_ba = by_cell[(pair_id, blk, t_role, d_lay, "BA")]
                if hash_demo(in_ab.demo) != hash_demo(in_ba.demo):
                    raise DatasetIntegrityError(
                        f"Layout-swap pair in ({pair_id}, {blk}, T={t_role}, D={d_lay}) "
                        f"does not share an identical demonstration!"
                    )
                if gt_ab.expected_answer == gt_ba.expected_answer:
                    raise DatasetIntegrityError(
                        f"Ground-truth answer failed to flip under current object swap at ({pair_id}, {blk})"
                    )
                layout_swap_pairs += 1
                if match_touched_object(in_ab) != match_touched_object(in_ba):
                    layout_swap_flips += 1

    if demo_swap_flips != demo_swap_pairs:
        raise DatasetIntegrityError(
            f"match_touched_object failed demo-swap flip check: {demo_swap_flips}/{demo_swap_pairs}"
        )
    if layout_swap_flips != layout_swap_pairs:
        raise DatasetIntegrityError(
            f"match_touched_object failed layout-swap flip check: {layout_swap_flips}/{layout_swap_pairs}"
        )

    # 3. Irrelevant background perturbation invariance.
    orig_by_uid: dict[str, tuple[PolicyInput, GroundTruthMeta]] = {
        m.sample_uid: (inp, m)
        for inp, m in zip(dataset.inputs, dataset.ground_truth, strict=True)
    }
    check_policies = policies or {"match_touched_object": match_touched_object}
    bg_checked = 0
    for uid, alt_inp, alt_expected in dataset.background_probes:
        orig_inp, orig_gt = orig_by_uid[uid]
        if alt_expected != orig_gt.expected_answer:
            raise DatasetIntegrityError(
                f"Background probe changed ground-truth answer at {uid}"
            )
        if _l2(orig_inp.current.background, alt_inp.current.background) < 0.5:
            raise DatasetIntegrityError(
                f"Background probe perturbation too small at {uid}"
            )
        for p_name, p_fn in check_policies.items():
            if p_fn(orig_inp) != p_fn(alt_inp):
                raise DatasetIntegrityError(
                    f"Policy '{p_name}' violated background invariance at {uid}"
                )
        bg_checked += 1

    return {
        "demo_swap_pairs_verified": demo_swap_pairs,
        "demo_swap_flip_rate": 1.0,
        "layout_swap_pairs_verified": layout_swap_pairs,
        "layout_swap_flip_rate": 1.0,
        "background_probes_verified": bg_checked,
        "background_invariance_rate": 1.0,
    }
