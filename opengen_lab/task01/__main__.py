"""Reproducible CLI runner for Task 01 (Experiment 001).

Usage:
    python3 -m opengen_lab.task01 --out-dir experiments/exp_001_task01_optic_grid --seed 20261213
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .generator import (
    extract_minimal_counterexamples,
    generate_all_splits,
    policy_input_to_dict,
)
from .policies import HANDCRAFTED_POLICIES
from .schema import SplitName, Task01SplitDataset
from .scorer import verify_expected_handcrafted_table
from .validator import (
    check_counterfactual_contracts,
    check_disjoint_object_pair_splits,
    check_exhaustive_8cell_grid,
    check_no_duplicates_and_near_duplicates,
    check_no_target_leakage,
    check_shuffle_pairing_integrity,
)


def _serialize_dataset(ds: Task01SplitDataset) -> dict[str, Any]:
    return {
        "split": ds.split,
        "seed": ds.seed,
        "coord_convention": ds.coord_convention,
        "rule_declaration": ds.rule_declaration,
        "samples": [
            {
                "policy_input": policy_input_to_dict(inp),
                "ground_truth": dataclasses.asdict(meta),
            }
            for inp, meta in zip(ds.inputs, ds.ground_truth, strict=True)
        ],
    }


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def run_experiment_001(
    out_dir: Path,
    seed: int = 20261213,
    blocks_per_pair: int = 4,
    run_pytest_or_unittest: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cpu0 = time.process_time()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-registration record (Section 5 requirement).
    prereg = {
        "experiment_id": "exp_001_task01_optic_grid",
        "mission_version": "1.0 (2026-12-13)",
        "upstream_open_gen_commit": "394e12e72f35d1ea8fa6bed4f92cd9a3e38062dd",
        "prior_handover_found": False,
        "recorded_gaps": [
            "Prior OpenGen-Lab code (766/768 synthetic direction run cited in mission brief) "
            "is not present in workspace; implemented independent anti-leakage Task 01 "
            "generator, validator, and scorer from scratch."
        ],
        "single_sentence_failure_hypothesis": (
            "最可能失败的地方是生成器在样本槽位顺序、随机数种子或单侧场景复用上的隐式不对称导致"
            "无示范或仅靠槽位索引就能拿到显著高于 50% 的准确率；只有当无示范最优贝叶斯分类器与"
            "仅示范最优贝叶斯分类器在打乱数据上严格等于 50.0%（4/8），且四种手写策略在全部 8 格块上"
            "零偏差命中理论应得值时，才改变这一判断并认定判分器可信。"
        ),
        "decision_to_make": (
            "Verify Task 01 benchmark and scorer integrity before permitting any neural policy training."
        ),
        "strongest_current_method": (
            "match_touched_object (2-stage deterministic relational matcher: demo touch -> feature match in current)"
        ),
        "competing_explanations_and_shortcuts": [
            "always_left: constant spatial bias (expected 2/4 same, 2/4 swapped, 4/8 total)",
            "copy_demo_direction: spatial trajectory imitation ignoring scene layout (expected 4/4 same, 0/4 swapped, 4/8 total)",
            "reverse_demo_direction: constant spatial inversion (expected 0/4 same, 4/4 swapped, 4/8 total)",
            "single-side or metadata/slot-order leakage allowing > 4/8 without combining demo and current",
        ],
        "budget_cap": {
            "compute": "Local CPU only, 0 GPU, 0 paid cloud, 0 neural training steps",
            "max_wall_seconds": 30.0,
        },
        "acceptance_rule": (
            "Exact match on 8-cell table for all 4 handcrafted policies across every block; "
            "100% pass on missing-cell, duplicate/near-duplicate, shuffle-pairing, target-leakage, "
            "and 3 counterfactual invariance audits; 100% unit test pass."
        ),
        "next_round_variance_and_power_plan": {
            "independent_replicate_unit": "independent_training_seed (never frames, noise draws, or checkpoint replays)",
            "recommended_independent_seeds": 5,
            "dev_evaluation_structure": f"6 disjoint dev object pairs x {blocks_per_pair} kinematic blocks x 8 factorial cells = {6 * blocks_per_pair * 8} cells",
            "shortcut_ceiling_accuracy": 0.50,
            "dev_block_binomial_se_at_chance": round((0.25 / (6 * blocks_per_pair)) ** 0.5, 4),
            "minimum_meaningful_lift_over_shortcut": 0.25,
            "pass_criterion_for_neural_demo_policy": (
                "Swapped-layout accuracy >= 0.75, overall >= 0.80, same-scene demo-swap both-correct >= 0.60 "
                "across >= 5 independent training seeds, while matched no-demo baseline stays within 0.50 +/- 0.06."
            ),
        },
    }
    _write_json(out_dir / "protocol_preregistration.json", prereg)

    # 2. Generate strictly disjoint train / dev / holdout splits.
    splits = generate_all_splits(
        seed=seed,
        blocks_per_pair=blocks_per_pair,
        feature_sigma=0.012,
        min_kinematic_sep_m=0.022,
    )

    # 3. Run fail-closed validators across splits.
    disjoint_summary = check_disjoint_object_pair_splits(splits)
    near_dup_summary = check_no_duplicates_and_near_duplicates(
        splits,
        min_kinematic_sep_m=0.015,
        min_full_rms_sep=0.008,
    )

    per_split_audits: dict[str, Any] = {}
    dataset_checksums: dict[str, str] = {}
    for s_name in ("train", "dev", "holdout"):
        sp: SplitName = s_name
        ds = splits[sp]
        grid_info = check_exhaustive_8cell_grid(ds)
        shuffle_info = check_shuffle_pairing_integrity(ds)
        leak_info = check_no_target_leakage(ds)
        cf_info = check_counterfactual_contracts(ds, HANDCRAFTED_POLICIES)
        per_split_audits[sp] = {
            "grid": grid_info,
            "shuffle": shuffle_info,
            "leakage": leak_info,
            "counterfactuals": cf_info,
        }
        target_name = (
            "holdout_sealed.json"
            if sp == "holdout"
            else f"{sp}_inputs_and_meta.json"
        )
        dataset_checksums[sp] = _write_json(
            out_dir / "datasets" / target_name,
            _serialize_dataset(ds),
        )

    # 4. Score all 4 deterministic handcrafted policies on dev (active diagnostic split).
    dev_ds = splits["dev"]
    dev_reports, dev_records = verify_expected_handcrafted_table(dev_ds)

    # Save per-cell JSONL and CSV records for dev.
    jsonl_path = out_dir / "dev_per_cell_records.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in dev_records:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    csv_path = out_dir / "dev_per_cell_records.csv"
    fieldnames = [
        "policy",
        "sample_uid",
        "shuffled_position",
        "split",
        "novelty",
        "pair_id",
        "block_index",
        "cell_code",
        "target_role",
        "touched_object_code",
        "demo_layout",
        "current_layout",
        "is_same_layout",
        "demo_direction",
        "expected_answer",
        "prediction",
        "correct",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dev_records)

    # Also write a compact 8-row canonical table for dev first pair block 0 across all 4 policies.
    first_pair = sorted({m.pair_id for m in dev_ds.ground_truth})[0]
    canonical_rows: list[dict[str, Any]] = []
    by_pol_cell = {
        (r["policy"], r["cell_code"]): r
        for r in dev_records
        if r["pair_id"] == first_pair and r["block_index"] == 0
    }
    for cell_code in sorted({m.cell_code for m in dev_ds.ground_truth}):
        base = by_pol_cell[("match_touched_object", cell_code)]
        canonical_rows.append(
            {
                "pair_id": first_pair,
                "block_index": 0,
                "cell_code": cell_code,
                "is_same_layout": base["is_same_layout"],
                "demo_layout": base["demo_layout"],
                "current_layout": base["current_layout"],
                "demo_direction": base["demo_direction"],
                "expected_answer": base["expected_answer"],
                "always_left": by_pol_cell[("always_left", cell_code)]["prediction"],
                "copy_demo_direction": by_pol_cell[("copy_demo_direction", cell_code)][
                    "prediction"
                ],
                "reverse_demo_direction": by_pol_cell[
                    ("reverse_demo_direction", cell_code)
                ]["prediction"],
                "match_touched_object": base["prediction"],
            }
        )
    with (out_dir / "dev_single_block_8cell_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(canonical_rows[0].keys()))
        writer.writeheader()
        writer.writerows(canonical_rows)

    # 5. Extract and verify the two minimal counterexamples.
    raw_counterexamples = extract_minimal_counterexamples(dev_ds)
    serializable_cex: dict[str, Any] = {}
    for key, item in raw_counterexamples.items():
        raw_in = item["_raw_input"]
        preds = {name: fn(raw_in) for name, fn in HANDCRAFTED_POLICIES.items()}
        expected = item["expected_answer"]
        serializable_cex[key] = {
            k: v for k, v in item.items() if k != "_raw_input"
        }
        serializable_cex[key]["policy_predictions"] = preds
        serializable_cex[key]["policy_correct"] = {
            name: (p == expected) for name, p in preds.items()
        }

    if serializable_cex["breaks_copy_demo_direction"]["policy_correct"][
        "copy_demo_direction"
    ]:
        raise AssertionError("Minimal counterexample 1 failed to break copy_demo_direction!")
    if not serializable_cex["breaks_copy_demo_direction"]["policy_correct"][
        "match_touched_object"
    ]:
        raise AssertionError("Minimal counterexample 1 broke match_touched_object!")
    if serializable_cex["breaks_reverse_demo_direction"]["policy_correct"][
        "reverse_demo_direction"
    ]:
        raise AssertionError("Minimal counterexample 2 failed to break reverse_demo_direction!")
    if not serializable_cex["breaks_reverse_demo_direction"]["policy_correct"][
        "match_touched_object"
    ]:
        raise AssertionError("Minimal counterexample 2 broke match_touched_object!")

    _write_json(out_dir / "minimal_counterexamples.json", serializable_cex)

    # 6. Run automated unit test suite if requested and record exit status.
    test_result: dict[str, Any] = {"executed": False}
    if run_pytest_or_unittest:
        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        (out_dir / "unittest_run.log").write_text(
            proc.stdout + "\n" + proc.stderr, encoding="utf-8"
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Automated unit tests failed (rc={proc.returncode}):\n{proc.stderr}"
            )
        test_result = {
            "executed": True,
            "command": f"{sys.executable} -m unittest discover -s tests -v",
            "returncode": proc.returncode,
            "log_file": str(out_dir / "unittest_run.log"),
        }

    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - cpu0

    manifest = {
        "experiment_id": "exp_001_task01_optic_grid",
        "seed": seed,
        "blocks_per_pair": blocks_per_pair,
        "disjoint_object_pairs_per_split": disjoint_summary,
        "dataset_sha256": dataset_checksums,
        "holdout_sealed_for_blind_eval": True,
    }
    _write_json(out_dir / "split_manifest.json", manifest)

    summary = {
        "experiment_id": "exp_001_task01_optic_grid",
        "seed": seed,
        "blocks_per_pair": blocks_per_pair,
        "resource_usage": {
            "device": "CPU",
            "wall_seconds": round(wall_s, 4),
            "cpu_seconds": round(cpu_s, 4),
            "gpu_hours": 0.0,
            "neural_training_steps": 0,
        },
        "disjoint_splits": disjoint_summary,
        "near_duplicate_audit": near_dup_summary,
        "per_split_audits": per_split_audits,
        "dev_handcrafted_scores": {
            name: rep.to_dict() for name, rep in dev_reports.items()
        },
        "minimal_counterexamples_overview": {
            k: {
                "sample_uid": v["sample_uid"],
                "cell_code": v["cell_code"],
                "demo_direction": v["demo_direction"],
                "expected_answer": v["expected_answer"],
                "policy_predictions": v["policy_predictions"],
                "policy_correct": v["policy_correct"],
            }
            for k, v in serializable_cex.items()
        },
        "unit_tests": test_result,
    }
    _write_json(out_dir / "audit_and_scores.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate, audit, and score Task 01 anti-shortcut 8-cell benchmark."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp_001_task01_optic_grid"),
        help="Output directory for raw data, per-cell logs, counterexamples, and reports.",
    )
    parser.add_argument("--seed", type=int, default=20261213, help="Master RNG seed.")
    parser.add_argument(
        "--blocks-per-pair",
        type=int,
        default=4,
        help="Number of independent 8-cell kinematic blocks per object pair.",
    )
    parser.add_argument(
        "--skip-unittests",
        action="store_true",
        help="Skip invoking the unittest suite inside the CLI run.",
    )
    args = parser.parse_args()

    summary = run_experiment_001(
        out_dir=args.out_dir,
        seed=args.seed,
        blocks_per_pair=args.blocks_per_pair,
        run_pytest_or_unittest=not args.skip_unittests,
    )

    print(f"[exp_001_task01_optic_grid] seed={summary['seed']} completed in {summary['resource_usage']['wall_seconds']:.3f}s (CPU)")
    print(f"Disjoint object pairs : {summary['disjoint_splits']}")
    print(
        f"Near-dup min kinematic: within={summary['near_duplicate_audit']['min_kinematic_sep_within_split_m']:.4f} m, "
        f"cross={summary['near_duplicate_audit']['min_kinematic_sep_cross_split_m']:.4f} m"
    )
    dev_leak = summary["per_split_audits"]["dev"]["leakage"]
    print(
        f"Leakage upper bounds  : no_demo_bayes={dev_leak['optimal_no_demo_oracle_acc']:.4f}, "
        f"demo_only_bayes={dev_leak['optimal_demo_only_oracle_acc']:.4f}, "
        f"slot_shortcut={dev_leak['slot_index_shortcut_acc']:.4f}"
    )
    print("\nDev 8-cell handcrafted policy verification (6 pairs x 4 blocks = 24 blocks = 192 cells):")
    print(f"{'Policy':<26} {'Same (of 4)':<18} {'Swapped (of 4)':<18} {'Total (of 8)':<18} {'SwapDemo2x':<12} {'SwapLay2x':<12}")
    for name in (
        "always_left",
        "copy_demo_direction",
        "reverse_demo_direction",
        "match_touched_object",
    ):
        r = summary["dev_handcrafted_scores"][name]
        s = r["same_layout"]
        sw = r["swapped_layout"]
        ov = r["overall"]
        cf = r["paired_counterfactuals"]
        print(
            f"{name:<26} "
            f"{s['hits']:>3}/{s['total']:<3} ({s['normalized_of_4']:.1f}/4)   "
            f"{sw['hits']:>3}/{sw['total']:<3} ({sw['normalized_of_4']:.1f}/4)   "
            f"{ov['hits']:>3}/{ov['total']:<3} ({ov['normalized_of_8']:.1f}/8)   "
            f"{cf['same_scene_swap_demo_both_correct']:>2}/{cf['same_scene_swap_demo_pairs']:<3}      "
            f"{cf['same_demo_swap_layout_both_correct']:>2}/{cf['same_demo_swap_layout_pairs']:<3}"
        )


if __name__ == "__main__":
    main()
