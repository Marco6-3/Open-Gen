"""Automated positive and fault-injection tests for Task 01 benchmark and scorer."""

from __future__ import annotations

import dataclasses
import unittest

from opengen_lab.task01 import (
    CurrentScene,
    DatasetIntegrityError,
    Demonstration,
    DemoStep,
    HANDCRAFTED_POLICIES,
    PolicyInput,
    Task01SplitDataset,
    VisibleObject,
    check_counterfactual_contracts,
    check_disjoint_object_pair_splits,
    check_exhaustive_8cell_grid,
    check_no_duplicates_and_near_duplicates,
    check_no_target_leakage,
    check_shuffle_pairing_integrity,
    copy_demo_direction,
    evaluate_policy,
    extract_minimal_counterexamples,
    generate_all_splits,
    hash_policy_input,
    match_touched_object,
    policy_input_to_dict,
    reverse_demo_direction,
    verify_expected_handcrafted_table,
)


class Task01OpticGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = generate_all_splits(seed=20261213, blocks_per_pair=2)
        cls.dev = cls.splits["dev"]

    def test_exhaustive_8cell_grid_passes_and_catches_missing_cell(self) -> None:
        info = check_exhaustive_8cell_grid(self.dev)
        self.assertEqual(info["n_pairs"], 6)
        self.assertEqual(info["n_blocks"], 12)
        self.assertEqual(info["n_samples"], 96)

        # Inject missing cell (drop 1 cell).
        dropped = dataclasses.replace(
            self.dev,
            inputs=self.dev.inputs[:-1],
            ground_truth=self.dev.ground_truth[:-1],
        )
        with self.assertRaises(DatasetIntegrityError):
            check_exhaustive_8cell_grid(dropped)

        # Inject duplicate cell code replacing another cell (length stays 96, 1 cell missing).
        gt_list = list(self.dev.ground_truth)
        in_list = list(self.dev.inputs)
        same_block_indices = [
            i
            for i, m in enumerate(gt_list)
            if m.pair_id == gt_list[0].pair_id and m.block_index == gt_list[0].block_index
        ]
        i0, i1 = same_block_indices[0], same_block_indices[1]
        gt_list[i1] = dataclasses.replace(gt_list[i0], shuffled_position=i1)
        in_list[i1] = in_list[i0]
        dup_cell_ds = dataclasses.replace(
            self.dev, inputs=tuple(in_list), ground_truth=tuple(gt_list)
        )
        with self.assertRaises(DatasetIntegrityError):
            check_exhaustive_8cell_grid(dup_cell_ds)

    def test_duplicate_and_near_duplicate_trajectory_detection(self) -> None:
        summary = check_no_duplicates_and_near_duplicates(self.splits)
        self.assertGreaterEqual(
            float(summary["min_kinematic_sep_within_split_m"]), 0.015
        )
        self.assertGreaterEqual(
            float(summary["min_kinematic_sep_cross_split_m"]), 0.015
        )

        # Fault 1: exact duplicate sample_uid.
        gt_dup = list(self.dev.ground_truth)
        gt_dup[1] = dataclasses.replace(gt_dup[1], sample_uid=gt_dup[0].sample_uid)
        bad_uid_ds = dataclasses.replace(self.dev, ground_truth=tuple(gt_dup))
        with self.assertRaises(DatasetIntegrityError):
            check_no_duplicates_and_near_duplicates({"dev": bad_uid_ds})

        # Fault 2: near-duplicate trajectory (1 mm shift copied into a distinct block's demo).
        src_demo = self.dev.inputs[0].demo
        src_meta = self.dev.ground_truth[0]
        tiny_shifted_steps = tuple(
            dataclasses.replace(
                s,
                ee_position=(round(s.ee_position[0] + 0.001, 6), s.ee_position[1]),
            )
            for s in src_demo.steps
        )
        near_dup_demo = Demonstration(steps=tiny_shifted_steps)

        in_mod = list(self.dev.inputs)
        gt_mod = list(self.dev.ground_truth)
        for idx, m in enumerate(gt_mod):
            if (
                m.pair_id != src_meta.pair_id
                and m.block_index == 0
                and m.target_role == "A"
                and m.demo_layout == "AB"
            ):
                new_in = dataclasses.replace(in_mod[idx], demo=near_dup_demo)
                in_mod[idx] = new_in
                gt_mod[idx] = dataclasses.replace(
                    m, input_sha256=hash_policy_input(new_in)
                )
        near_dup_ds = dataclasses.replace(
            self.dev, inputs=tuple(in_mod), ground_truth=tuple(gt_mod)
        )
        with self.assertRaises(DatasetIntegrityError):
            check_no_duplicates_and_near_duplicates({"dev": near_dup_ds})

    def test_disjoint_object_pair_splits_and_overlap_rejection(self) -> None:
        counts = check_disjoint_object_pair_splits(self.splits)
        self.assertEqual(counts, {"train": 10, "dev": 6, "holdout": 8})

        # Fault: leak one train object pair into dev (with reversed A/B order to test unordered set check).
        tr_meta = self.splits["train"].ground_truth[0]
        gt_leak = list(self.dev.ground_truth)
        gt_leak[0] = dataclasses.replace(
            gt_leak[0],
            obj_a_code=tr_meta.obj_b_code,
            obj_b_code=tr_meta.obj_a_code,
        )
        leaked_dev = dataclasses.replace(self.dev, ground_truth=tuple(gt_leak))
        with self.assertRaises(DatasetIntegrityError):
            check_disjoint_object_pair_splits(
                {"train": self.splits["train"], "dev": leaked_dev}
            )

    def test_corrupted_shuffle_pairing_detection(self) -> None:
        res = check_shuffle_pairing_integrity(self.dev)
        self.assertEqual(res["verified_pairs"], len(self.dev.inputs))

        # Fault 1: unshuffled lexicographic order.
        paired = sorted(
            zip(self.dev.inputs, self.dev.ground_truth, strict=True),
            key=lambda x: (x[1].pair_id, x[1].block_index, x[1].cell_code),
        )
        unshuffled_in = tuple(p[0] for p in paired)
        unshuffled_gt = tuple(
            dataclasses.replace(p[1], shuffled_position=i)
            for i, p in enumerate(paired)
        )
        unshuffled_ds = dataclasses.replace(
            self.dev, inputs=unshuffled_in, ground_truth=unshuffled_gt
        )
        with self.assertRaises(DatasetIntegrityError):
            check_shuffle_pairing_integrity(unshuffled_ds)

        # Fault 2: swap two inputs without swapping ground_truth.
        in_swapped = list(self.dev.inputs)
        in_swapped[0], in_swapped[1] = in_swapped[1], in_swapped[0]
        misaligned_ds = dataclasses.replace(self.dev, inputs=tuple(in_swapped))
        with self.assertRaises(DatasetIntegrityError):
            check_shuffle_pairing_integrity(misaligned_ds)

        # Fault 3: pair demo from pair A with current scene from a different object pair B, updating sha.
        idx_a = 0
        pair_a = self.dev.ground_truth[idx_a].pair_id
        idx_b = next(
            i for i, m in enumerate(self.dev.ground_truth) if m.pair_id != pair_a
        )
        mismatched_in = PolicyInput(
            demo=self.dev.inputs[idx_a].demo,
            current=self.dev.inputs[idx_b].current,
        )
        in_mm = list(self.dev.inputs)
        gt_mm = list(self.dev.ground_truth)
        in_mm[idx_a] = mismatched_in
        gt_mm[idx_a] = dataclasses.replace(
            gt_mm[idx_a], input_sha256=hash_policy_input(mismatched_in)
        )
        mm_ds = dataclasses.replace(
            self.dev, inputs=tuple(in_mm), ground_truth=tuple(gt_mm)
        )
        with self.assertRaises(DatasetIntegrityError):
            check_shuffle_pairing_integrity(mm_ds)

        # Fault 4: corrupted ground-truth answer with intact hash.
        gt_flip = list(self.dev.ground_truth)
        wrong_ans = "RIGHT" if gt_flip[0].expected_answer == "LEFT" else "LEFT"
        gt_flip[0] = dataclasses.replace(gt_flip[0], expected_answer=wrong_ans)
        flipped_ds = dataclasses.replace(self.dev, ground_truth=tuple(gt_flip))
        with self.assertRaises(DatasetIntegrityError):
            check_shuffle_pairing_integrity(flipped_ds)

    def test_target_leakage_detection_all_layers(self) -> None:
        leak_stats = check_no_target_leakage(self.dev)
        self.assertEqual(leak_stats["optimal_no_demo_oracle_acc"], 0.5)
        self.assertEqual(leak_stats["optimal_demo_only_oracle_acc"], 0.5)

        # Fault 1: forbidden metadata key or string value leaked into serialized input.
        bad_payload = policy_input_to_dict(self.dev.inputs[0])
        bad_payload["target_object_id"] = 1
        with self.assertRaises(DatasetIntegrityError):
            check_no_target_leakage(self.dev, extra_raw_inputs=[bad_payload])

        bad_str_payload = policy_input_to_dict(self.dev.inputs[0])
        bad_str_payload["current"]["hint"] = "LEFT"
        with self.assertRaises(DatasetIntegrityError):
            check_no_target_leakage(self.dev, extra_raw_inputs=[bad_str_payload])

        # Fault 2: future EE state leaked into CurrentScene.
        leaked_curr = dataclasses.replace(
            self.dev.inputs[0].current, ee_position=(-0.25, 0.30)
        )
        in_future = list(self.dev.inputs)
        in_future[0] = dataclasses.replace(in_future[0], current=leaked_curr)
        future_ds = dataclasses.replace(self.dev, inputs=tuple(in_future))
        with self.assertRaises(DatasetIntegrityError):
            check_no_target_leakage(future_ds)

        # Fault 3: subtle numerical leak in CurrentScene correlated with expected_answer (breaks no-demo Bayes=0.5).
        in_subtle: list[PolicyInput] = []
        for inp, meta in zip(self.dev.inputs, self.dev.ground_truth, strict=True):
            eps = 1e-4 if meta.expected_answer == "RIGHT" else -1e-4
            c = inp.current
            leaked_scene = dataclasses.replace(
                c, ee_position=(round(c.ee_position[0] + eps, 6), c.ee_position[1])
            )
            in_subtle.append(dataclasses.replace(inp, current=leaked_scene))
        subtle_ds = dataclasses.replace(self.dev, inputs=tuple(in_subtle))
        with self.assertRaises(DatasetIntegrityError):
            check_no_target_leakage(subtle_ds)

        # Fault 4: slot-index correspondence leak (slot 0 is always target object in both demo and current!).
        in_slot_leak: list[PolicyInput] = []
        for inp, meta in zip(self.dev.inputs, self.dev.ground_truth, strict=True):
            # Order demo objects so touched object is always at slot 0, and current objects
            # so expected_answer side object is always at slot 0.
            d_objs = inp.demo.steps[0].objects
            d_left = d_objs[0] if d_objs[0].position[0] < 0 else d_objs[1]
            d_right = d_objs[1] if d_objs[0].position[0] < 0 else d_objs[0]
            ordered_d = (
                (d_left, d_right)
                if meta.demo_direction == "LEFT"
                else (d_right, d_left)
            )
            new_steps = tuple(
                dataclasses.replace(s, objects=ordered_d) for s in inp.demo.steps
            )

            c_objs = inp.current.objects
            c_left = c_objs[0] if c_objs[0].position[0] < 0 else c_objs[1]
            c_right = c_objs[1] if c_objs[0].position[0] < 0 else c_objs[0]
            ordered_c = (
                (c_left, c_right)
                if meta.expected_answer == "LEFT"
                else (c_right, c_left)
            )
            in_slot_leak.append(
                PolicyInput(
                    demo=Demonstration(steps=new_steps),
                    current=dataclasses.replace(inp.current, objects=ordered_c),
                )
            )
        slot_leak_ds: Task01SplitDataset = dataclasses.replace(
            self.dev, inputs=tuple(in_slot_leak)
        )
        with self.assertRaises(DatasetIntegrityError):
            check_no_target_leakage(slot_leak_ds)

    def test_feature_ablation_collapses_relational_policy_to_chance(self) -> None:
        uniform_feat = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
        blinded_inputs: list[PolicyInput] = []
        for inp in self.dev.inputs:
            new_steps = tuple(
                DemoStep(
                    t=s.t,
                    objects=(
                        VisibleObject(uniform_feat, s.objects[0].position),
                        VisibleObject(uniform_feat, s.objects[1].position),
                    ),
                    ee_position=s.ee_position,
                    action_delta=s.action_delta,
                    touch=s.touch,
                    background=s.background,
                )
                for s in inp.demo.steps
            )
            new_curr = CurrentScene(
                objects=(
                    VisibleObject(uniform_feat, inp.current.objects[0].position),
                    VisibleObject(uniform_feat, inp.current.objects[1].position),
                ),
                ee_position=inp.current.ee_position,
                background=inp.current.background,
            )
            blinded_inputs.append(
                PolicyInput(demo=Demonstration(new_steps), current=new_curr)
            )
        blinded_ds = dataclasses.replace(self.dev, inputs=tuple(blinded_inputs))
        rep, _ = evaluate_policy("match_touched_object", match_touched_object, blinded_ds)
        # Without distinguishable visual features, relational matching collapses to 50% chance.
        self.assertAlmostEqual(
            rep.total_hits / rep.total_samples, 0.5, delta=0.15
        )

    def test_slot_order_and_presentation_order_invariance(self) -> None:
        # Reverse object slot order in every demo and current scene.
        swapped_slot_inputs: list[PolicyInput] = []
        for inp in self.dev.inputs:
            rev_steps = tuple(
                dataclasses.replace(s, objects=(s.objects[1], s.objects[0]))
                for s in inp.demo.steps
            )
            rev_curr = dataclasses.replace(
                inp.current,
                objects=(inp.current.objects[1], inp.current.objects[0]),
            )
            swapped_slot_inputs.append(
                PolicyInput(demo=Demonstration(rev_steps), current=rev_curr)
            )

        for name, fn in HANDCRAFTED_POLICIES.items():
            for orig, rev in zip(self.dev.inputs, swapped_slot_inputs, strict=True):
                self.assertEqual(
                    fn(orig),
                    fn(rev),
                    msg=f"Policy {name} depended on object tuple slot ordering!",
                )

        # Reverse dataset presentation order and confirm identical aggregate scores.
        rev_ds = dataclasses.replace(
            self.dev,
            inputs=tuple(reversed(self.dev.inputs)),
            ground_truth=tuple(
                dataclasses.replace(m, shuffled_position=i)
                for i, m in enumerate(reversed(self.dev.ground_truth))
            ),
        )
        orig_reports, _ = verify_expected_handcrafted_table(self.dev)
        rev_reports, _ = verify_expected_handcrafted_table(rev_ds)
        for name in HANDCRAFTED_POLICIES:
            self.assertEqual(
                orig_reports[name].to_dict(), rev_reports[name].to_dict()
            )

    def test_counterfactual_contracts_and_background_invariance(self) -> None:
        cf = check_counterfactual_contracts(self.dev, HANDCRAFTED_POLICIES)
        self.assertEqual(cf["demo_swap_flip_rate"], 1.0)
        self.assertEqual(cf["layout_swap_flip_rate"], 1.0)
        self.assertEqual(cf["background_invariance_rate"], 1.0)

        # Fault: background-sensitive policy must be rejected by check_counterfactual_contracts.
        def bad_bg_policy(obs: PolicyInput):
            return "LEFT" if obs.current.background[0] < 0.5 else "RIGHT"

        with self.assertRaises(DatasetIntegrityError):
            check_counterfactual_contracts(self.dev, {"bad_bg": bad_bg_policy})

    def test_four_handcrafted_policies_exact_8cell_table_and_minimal_counterexamples(
        self,
    ) -> None:
        for seed in (1, 42, 20261213):
            splits = generate_all_splits(seed=seed, blocks_per_pair=2)
            reports, _ = verify_expected_handcrafted_table(splits["dev"])
            self.assertEqual(
                (
                    reports["always_left"].same_per_4,
                    reports["always_left"].swapped_per_4,
                    reports["always_left"].total_per_8,
                ),
                (2.0, 2.0, 4.0),
            )
            self.assertEqual(
                (
                    reports["copy_demo_direction"].same_per_4,
                    reports["copy_demo_direction"].swapped_per_4,
                    reports["copy_demo_direction"].total_per_8,
                ),
                (4.0, 0.0, 4.0),
            )
            self.assertEqual(
                (
                    reports["reverse_demo_direction"].same_per_4,
                    reports["reverse_demo_direction"].swapped_per_4,
                    reports["reverse_demo_direction"].total_per_8,
                ),
                (0.0, 4.0, 4.0),
            )
            self.assertEqual(
                (
                    reports["match_touched_object"].same_per_4,
                    reports["match_touched_object"].swapped_per_4,
                    reports["match_touched_object"].total_per_8,
                ),
                (4.0, 4.0, 8.0),
            )

        cex = extract_minimal_counterexamples(self.dev)
        c1_in = cex["breaks_copy_demo_direction"]["_raw_input"]
        c1_ans = cex["breaks_copy_demo_direction"]["expected_answer"]
        self.assertNotEqual(copy_demo_direction(c1_in), c1_ans)
        self.assertEqual(match_touched_object(c1_in), c1_ans)

        c2_in = cex["breaks_reverse_demo_direction"]["_raw_input"]
        c2_ans = cex["breaks_reverse_demo_direction"]["expected_answer"]
        self.assertNotEqual(reverse_demo_direction(c2_in), c2_ans)
        self.assertEqual(match_touched_object(c2_in), c2_ans)


if __name__ == "__main__":
    unittest.main()
