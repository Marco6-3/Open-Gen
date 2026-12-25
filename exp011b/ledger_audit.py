"""Step 1 of Exp011B: Historical MVE-6 ledger audit & checkpoint persistence verification.

Summarizes actual wall-clock seconds, optimizer steps, inferred stopping reason, processed views,
and throughput (steps/s and sample-views/s) across all 48 MVE-6 units from Exp011 (`9890a45`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from exp011b import BASELINE_EXP011_COMMIT

MVE6_N_TRAIN = 2400
MVE6_BATCH_SIZE = 32
MVE6_MAX_EPOCHS = 60
MVE6_STEPS_PER_EPOCH = MVE6_N_TRAIN // MVE6_BATCH_SIZE  # 75
MVE6_MAX_STEPS = MVE6_MAX_EPOCHS * MVE6_STEPS_PER_EPOCH  # 4500
MVE6_WALL_BUDGET_S = 120.0


def infer_mve6_stop_reason(
    total_steps: int,
    train_wall_s: float,
    max_steps: int = MVE6_MAX_STEPS,
    wall_budget_s: float = MVE6_WALL_BUDGET_S,
) -> str:
    """Infer stopping reason of an Exp011 MVE-6 unit; return 'unknown' if ambiguous."""
    if total_steps <= 0 or not np.isfinite(train_wall_s) or train_wall_s <= 0.0:
        return "unknown"
    # Hit 60-epoch cap (4,500 steps) strictly before the 120s wall-clock cap
    if total_steps == max_steps and train_wall_s < (wall_budget_s - 0.5):
        return "epoch_cap_60_reached"
    # Stopped before 4,500 steps right at/after the 120s wall-clock check
    if total_steps < max_steps and train_wall_s >= (wall_budget_s - 0.5):
        return "wall_budget_120s_reached"
    # Edge case where step 4500 coincided within 0.5s of 120s or unexpected count
    return "unknown"


def views_per_step_for_strategy(strategy: str) -> int:
    """Number of forward views evaluated per optimizer step (1 for T0/T1/T2, 2 for T3/T3a/T3b)."""
    if strategy in ("T3", "T3a", "T3b"):
        return 2
    return 1


def audit_exp011_mve6_ledger(
    ledger_path: Path,
    drive_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit all completed MVE-6 records in `exp011_mve/evidence/ledger.jsonl`."""
    recs_by_uid: dict[str, dict[str, Any]] = {}
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("exp") == "MVE-6" and r.get("status") == "completed":
                recs_by_uid[r["unit_id"]] = r

    records = sorted(
        recs_by_uid.values(),
        key=lambda x: (x["arch"], x["train_strategy"], int(x["seed"])),
    )

    per_unit: list[dict[str, Any]] = []
    by_cell_raw: dict[str, list[dict[str, Any]]] = {}

    for r in records:
        arch = str(r["arch"])
        strat = str(r["train_strategy"])
        seed = int(r["seed"])
        steps = int(r["train"]["total_steps"])
        wall_s = float(r["train"]["train_wall_s"])
        vps = views_per_step_for_strategy(strat)
        view_batches = steps * vps
        sample_views = view_batches * MVE6_BATCH_SIZE
        steps_per_s = float(steps / max(wall_s, 1e-8))
        views_per_s = float(sample_views / max(wall_s, 1e-8))
        stop_reason = infer_mve6_stop_reason(steps, wall_s)

        item = {
            "unit_id": r["unit_id"],
            "arch": arch,
            "train_strategy": strat,
            "seed": seed,
            "total_steps": steps,
            "train_wall_s": wall_s,
            "stop_reason": stop_reason,
            "views_per_step": vps,
            "view_batches_processed": view_batches,
            "sample_views_processed": sample_views,
            "steps_per_s": steps_per_s,
            "sample_views_per_s": views_per_s,
            "id_nrmse": float(r["id_nrmse"]),
            "ood_nrmse": float(r["ood_nrmse"]),
        }
        per_unit.append(item)
        by_cell_raw.setdefault(f"{arch}__{strat}", []).append(item)

    by_cell: dict[str, Any] = {}
    stop_reason_totals: dict[str, int] = {}
    for cell_key, items in by_cell_raw.items():
        reasons: dict[str, int] = {}
        for it in items:
            sr = it["stop_reason"]
            reasons[sr] = reasons.get(sr, 0) + 1
            stop_reason_totals[sr] = stop_reason_totals.get(sr, 0) + 1

        by_cell[cell_key] = {
            "arch": items[0]["arch"],
            "train_strategy": items[0]["train_strategy"],
            "n_seeds": len(items),
            "views_per_step": items[0]["views_per_step"],
            "stop_reasons": reasons,
            "wall_s_mean": float(np.mean([x["train_wall_s"] for x in items])),
            "wall_s_std": float(np.std([x["train_wall_s"] for x in items])),
            "steps_mean": float(np.mean([x["total_steps"] for x in items])),
            "steps_std": float(np.std([x["total_steps"] for x in items])),
            "view_batches_mean": float(np.mean([x["view_batches_processed"] for x in items])),
            "sample_views_mean": float(np.mean([x["sample_views_processed"] for x in items])),
            "steps_per_s_mean": float(np.mean([x["steps_per_s"] for x in items])),
            "sample_views_per_s_mean": float(np.mean([x["sample_views_per_s"] for x in items])),
            "id_nrmse_mean": float(np.mean([x["id_nrmse"] for x in items])),
            "id_nrmse_std": float(np.std([x["id_nrmse"] for x in items])),
            "ood_nrmse_mean": float(np.mean([x["ood_nrmse"] for x in items])),
            "ood_nrmse_std": float(np.std([x["ood_nrmse"] for x in items])),
        }

    # Check whether any .pt checkpoints from Exp011 were persisted locally or on Drive
    local_pts = list(ledger_path.parent.parent.rglob("*.pt"))
    drive_pts = list(drive_dir.rglob("*.pt")) if (drive_dir is not None and drive_dir.exists()) else []

    # Highlight key budget confound discovered in Exp011 MVE-6
    mw_t2 = by_cell.get("MW-CTAttn__T2", {})
    mw_t3 = by_cell.get("MW-CTAttn__T3", {})
    ct_t2 = by_cell.get("Trans-CTRoPE__T2", {})
    ct_t3 = by_cell.get("Trans-CTRoPE__T3", {})

    return {
        "exp": "Exp011B_Step1_MVE6_Ledger_Audit",
        "baseline_commit": BASELINE_EXP011_COMMIT,
        "source_ledger": str(ledger_path.as_posix()),
        "protocol_constants": {
            "n_train": MVE6_N_TRAIN,
            "batch_size": MVE6_BATCH_SIZE,
            "max_epochs": MVE6_MAX_EPOCHS,
            "max_steps": MVE6_MAX_STEPS,
            "wall_budget_s": MVE6_WALL_BUDGET_S,
        },
        "n_mve6_units": len(per_unit),
        "stop_reason_totals": stop_reason_totals,
        "persisted_exp011_checkpoints": {
            "local_pt_count": len(local_pts),
            "drive_pt_count": len(drive_pts),
            "retrain_policy": (
                "No .pt checkpoints or hidden-state dumps were persisted from Colab A100 Exp011; "
                "retrain only required ~2M units on RTX A6000 and persist verifiable .pt checkpoints."
            ),
        },
        "key_audit_findings": {
            "early_epoch_cap_cells": [
                k for k, v in by_cell.items() if "epoch_cap_60_reached" in v["stop_reasons"]
            ],
            "wall_cap_cells": [
                k for k, v in by_cell.items() if "wall_budget_120s_reached" in v["stop_reasons"]
            ],
            "mw_ctattn_t2_vs_t3_views": {
                "T2_steps_mean": mw_t2.get("steps_mean"),
                "T2_sample_views_mean": mw_t2.get("sample_views_mean"),
                "T2_wall_s_mean": mw_t2.get("wall_s_mean"),
                "T3_steps_mean": mw_t3.get("steps_mean"),
                "T3_sample_views_mean": mw_t3.get("sample_views_mean"),
                "T3_wall_s_mean": mw_t3.get("wall_s_mean"),
            },
            "trans_ctrope_t2_vs_t3_views": {
                "T2_steps_mean": ct_t2.get("steps_mean"),
                "T2_sample_views_mean": ct_t2.get("sample_views_mean"),
                "T2_wall_s_mean": ct_t2.get("wall_s_mean"),
                "T3_steps_mean": ct_t3.get("steps_mean"),
                "T3_sample_views_mean": ct_t3.get("sample_views_mean"),
                "T3_wall_s_mean": ct_t3.get("wall_s_mean"),
            },
        },
        "by_cell": by_cell,
        "per_unit": per_unit,
    }
