"""Out-of-band scorer and exact handcrafted-table verifier for Task 01."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .policies import EXPECTED_8CELL_TABLE, HANDCRAFTED_POLICIES, PolicyFn
from .schema import ActionSide, GroundTruthMeta, Task01SplitDataset


@dataclass(frozen=True, slots=True)
class PolicyScoreReport:
    """Aggregate and stratified Task 01 evaluation metrics for one policy."""

    policy_name: str
    split: str
    n_blocks: int
    same_layout_hits: int
    same_layout_total: int
    swapped_layout_hits: int
    swapped_layout_total: int
    total_hits: int
    total_samples: int
    demo_swap_both_correct: int
    demo_swap_pairs: int
    layout_swap_both_correct: int
    layout_swap_pairs: int
    novel_combination_hits: int
    novel_combination_total: int
    novel_objects_hits: int
    novel_objects_total: int
    per_cell_hits: dict[str, tuple[int, int]]

    @property
    def same_per_4(self) -> float:
        return 4.0 * self.same_layout_hits / max(self.same_layout_total, 1)

    @property
    def swapped_per_4(self) -> float:
        return 4.0 * self.swapped_layout_hits / max(self.swapped_layout_total, 1)

    @property
    def total_per_8(self) -> float:
        return 8.0 * self.total_hits / max(self.total_samples, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "split": self.split,
            "n_blocks": self.n_blocks,
            "same_layout": {
                "hits": self.same_layout_hits,
                "total": self.same_layout_total,
                "accuracy": round(self.same_layout_hits / max(self.same_layout_total, 1), 6),
                "normalized_of_4": round(self.same_per_4, 4),
            },
            "swapped_layout": {
                "hits": self.swapped_layout_hits,
                "total": self.swapped_layout_total,
                "accuracy": round(
                    self.swapped_layout_hits / max(self.swapped_layout_total, 1), 6
                ),
                "normalized_of_4": round(self.swapped_per_4, 4),
            },
            "overall": {
                "hits": self.total_hits,
                "total": self.total_samples,
                "accuracy": round(self.total_hits / max(self.total_samples, 1), 6),
                "normalized_of_8": round(self.total_per_8, 4),
            },
            "paired_counterfactuals": {
                "same_scene_swap_demo_both_correct": self.demo_swap_both_correct,
                "same_scene_swap_demo_pairs": self.demo_swap_pairs,
                "same_scene_swap_demo_rate": round(
                    self.demo_swap_both_correct / max(self.demo_swap_pairs, 1), 6
                ),
                "same_demo_swap_layout_both_correct": self.layout_swap_both_correct,
                "same_demo_swap_layout_pairs": self.layout_swap_pairs,
                "same_demo_swap_layout_rate": round(
                    self.layout_swap_both_correct / max(self.layout_swap_pairs, 1), 6
                ),
            },
            "by_novelty": {
                "novel_combination": {
                    "hits": self.novel_combination_hits,
                    "total": self.novel_combination_total,
                    "accuracy": round(
                        self.novel_combination_hits / max(self.novel_combination_total, 1),
                        6,
                    )
                    if self.novel_combination_total > 0
                    else None,
                },
                "novel_objects": {
                    "hits": self.novel_objects_hits,
                    "total": self.novel_objects_total,
                    "accuracy": round(
                        self.novel_objects_hits / max(self.novel_objects_total, 1), 6
                    )
                    if self.novel_objects_total > 0
                    else None,
                },
            },
            "per_cell_hits": {
                code: {"hits": h, "total": tot, "accuracy": round(h / max(tot, 1), 6)}
                for code, (h, tot) in sorted(self.per_cell_hits.items())
            },
        }


def evaluate_policy(
    policy_name: str,
    policy_fn: PolicyFn,
    dataset: Task01SplitDataset,
) -> tuple[PolicyScoreReport, list[dict[str, Any]]]:
    """Run ``policy_fn`` blindly on ``dataset.inputs`` and score out-of-band."""
    predictions: list[ActionSide] = []
    for obs in dataset.inputs:
        pred = policy_fn(obs)
        if pred not in ("LEFT", "RIGHT"):
            raise ValueError(f"Policy '{policy_name}' returned invalid side: {pred!r}")
        predictions.append(pred)

    same_hits = 0
    same_tot = 0
    swap_hits = 0
    swap_tot = 0
    nov_comb_hits = 0
    nov_comb_tot = 0
    nov_obj_hits = 0
    nov_obj_tot = 0
    cell_counts: dict[str, list[int]] = {}
    correct_by_cell_key: dict[tuple[str, int, str, str, str], bool] = {}
    records: list[dict[str, Any]] = []

    for pred, meta in zip(predictions, dataset.ground_truth, strict=True):
        ok = pred == meta.expected_answer
        if meta.is_same_layout:
            same_tot += 1
            same_hits += int(ok)
        else:
            swap_tot += 1
            swap_hits += int(ok)

        if meta.novelty == "novel_combination":
            nov_comb_tot += 1
            nov_comb_hits += int(ok)
        elif meta.novelty == "novel_objects":
            nov_obj_tot += 1
            nov_obj_hits += int(ok)

        if meta.cell_code not in cell_counts:
            cell_counts[meta.cell_code] = [0, 0]
        cell_counts[meta.cell_code][0] += int(ok)
        cell_counts[meta.cell_code][1] += 1

        correct_by_cell_key[
            (
                meta.pair_id,
                meta.block_index,
                meta.target_role,
                meta.demo_layout,
                meta.current_layout,
            )
        ] = ok

        records.append(
            {
                "policy": policy_name,
                "sample_uid": meta.sample_uid,
                "shuffled_position": meta.shuffled_position,
                "split": meta.split,
                "novelty": meta.novelty,
                "pair_id": meta.pair_id,
                "block_index": meta.block_index,
                "cell_code": meta.cell_code,
                "target_role": meta.target_role,
                "touched_object_code": meta.touched_object_code,
                "demo_layout": meta.demo_layout,
                "current_layout": meta.current_layout,
                "is_same_layout": meta.is_same_layout,
                "demo_direction": meta.demo_direction,
                "expected_answer": meta.expected_answer,
                "prediction": pred,
                "correct": ok,
            }
        )

    blocks = sorted({(m.pair_id, m.block_index) for m in dataset.ground_truth})
    demo_swap_both = 0
    demo_swap_pairs = 0
    layout_swap_both = 0
    layout_swap_pairs = 0

    for pair_id, blk in blocks:
        for d_lay in ("AB", "BA"):
            for c_lay in ("AB", "BA"):
                demo_swap_pairs += 1
                if (
                    correct_by_cell_key[(pair_id, blk, "A", d_lay, c_lay)]
                    and correct_by_cell_key[(pair_id, blk, "B", d_lay, c_lay)]
                ):
                    demo_swap_both += 1
        for t_role in ("A", "B"):
            for d_lay in ("AB", "BA"):
                layout_swap_pairs += 1
                if (
                    correct_by_cell_key[(pair_id, blk, t_role, d_lay, "AB")]
                    and correct_by_cell_key[(pair_id, blk, t_role, d_lay, "BA")]
                ):
                    layout_swap_both += 1

    report = PolicyScoreReport(
        policy_name=policy_name,
        split=dataset.split,
        n_blocks=len(blocks),
        same_layout_hits=same_hits,
        same_layout_total=same_tot,
        swapped_layout_hits=swap_hits,
        swapped_layout_total=swap_tot,
        total_hits=same_hits + swap_hits,
        total_samples=same_tot + swap_tot,
        demo_swap_both_correct=demo_swap_both,
        demo_swap_pairs=demo_swap_pairs,
        layout_swap_both_correct=layout_swap_both,
        layout_swap_pairs=layout_swap_pairs,
        novel_combination_hits=nov_comb_hits,
        novel_combination_total=nov_comb_tot,
        novel_objects_hits=nov_obj_hits,
        novel_objects_total=nov_obj_tot,
        per_cell_hits={k: (v[0], v[1]) for k, v in cell_counts.items()},
    )
    return report, records


def verify_expected_handcrafted_table(
    dataset: Task01SplitDataset,
) -> tuple[dict[str, PolicyScoreReport], list[dict[str, Any]]]:
    """Evaluate all 4 handcrafted policies and assert exact match on EVERY 8-cell block."""
    reports: dict[str, PolicyScoreReport] = {}
    all_records: list[dict[str, Any]] = []

    for name, fn in HANDCRAFTED_POLICIES.items():
        exp_same, exp_swap, exp_tot = EXPECTED_8CELL_TABLE[name]
        rep, recs = evaluate_policy(name, fn, dataset)
        reports[name] = rep
        all_records.extend(recs)

        # Check aggregate exact counts (scaled by n_blocks).
        b = rep.n_blocks
        if (
            rep.same_layout_hits != exp_same * b
            or rep.swapped_layout_hits != exp_swap * b
            or rep.total_hits != exp_tot * b
        ):
            raise AssertionError(
                f"Handcrafted policy '{name}' failed expected table on split '{dataset.split}': "
                f"got ({rep.same_layout_hits}/{rep.same_layout_total}, "
                f"{rep.swapped_layout_hits}/{rep.swapped_layout_total}, "
                f"{rep.total_hits}/{rep.total_samples}), "
                f"expected ({exp_same * b}/{4 * b}, {exp_swap * b}/{4 * b}, {exp_tot * b}/{8 * b})"
            )

        # Also assert every individual 8-cell block matches (exp_same, exp_swap, exp_tot).
        by_block: dict[tuple[str, int], list[int]] = {}
        for r in recs:
            key = (r["pair_id"], r["block_index"])
            if key not in by_block:
                by_block[key] = [0, 0, 0]
            hit = int(r["correct"])
            if r["is_same_layout"]:
                by_block[key][0] += hit
            else:
                by_block[key][1] += hit
            by_block[key][2] += hit

        for key, (s_hit, sw_hit, t_hit) in by_block.items():
            if (s_hit, sw_hit, t_hit) != (exp_same, exp_swap, exp_tot):
                raise AssertionError(
                    f"Handcrafted policy '{name}' deviated on individual 8-cell block {key}: "
                    f"got ({s_hit}/4, {sw_hit}/4, {t_hit}/8), "
                    f"expected ({exp_same}/4, {exp_swap}/4, {exp_tot}/8)"
                )

    return reports, all_records
