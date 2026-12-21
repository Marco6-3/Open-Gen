"""Isolated S2 geometry interpolation/extrapolation & slip benchmark evaluator."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from exp008.mujoco_envs import _sample_s2_scene, run_s2_episode


def evaluate_s2_geometry_matrix(
    out_json: Path | None = None,
    *,
    n_scenes_per_cell: int = 8,
    seed: int = 20260850,
) -> dict[str, Any]:
    """Evaluate S2 pick-lift-transport-release across seen 8/25mm, heldout 14mm, and extrap."""
    cells = [
        ("seen_pad_8mm", "dev_seen", "pad_8mm"),
        ("seen_pad_25mm", "dev_seen", "pad_25mm"),
        ("heldout_interp_14mm", "heldout_interp_14mm", "pad_14mm_heldout"),
        ("heldout_extrap_lowfric_yaw_8mm", "heldout_extrap", "pad_8mm"),
        ("heldout_extrap_lowfric_yaw_25mm", "heldout_extrap", "pad_25mm"),
    ]
    report: dict[str, Any] = {}
    rng = random.Random(seed)
    for label, split, pad_name in cells:
        rows = []
        for i in range(n_scenes_per_cell):
            sc = _sample_s2_scene(rng, f"{label}_{i:02d}", split, seed + i * 17, pad_name)
            ep = run_s2_episode(sc, record_events=False, rng_seed=sc.seed)
            rows.append({
                "success": ep["success"],
                "lift_gain_m": ep["lift_gain_m"],
                "place_error_m": ep["place_error_m"],
                "max_slip_mm": ep["max_slip_mm"],
                "peak_grip_force_n": ep["peak_grip_force_n"],
                "released": ep["released"],
                "dwell_stable": ep["dwell_stable"],
            })
        report[label] = {
            "pad_name": pad_name,
            "split": split,
            "n_trials": len(rows),
            "success_rate": round(float(np.mean([r["success"] for r in rows])), 4),
            "mean_lift_gain_m": round(float(np.mean([r["lift_gain_m"] for r in rows])), 4),
            "mean_place_error_m": round(float(np.mean([r["place_error_m"] for r in rows])), 4),
            "mean_max_slip_mm": round(float(np.mean([r["max_slip_mm"] for r in rows])), 3),
            "mean_peak_grip_force_n": round(float(np.mean([r["peak_grip_force_n"] for r in rows])), 3),
            "release_rate": round(float(np.mean([r["released"] for r in rows])), 4),
            "dwell_stable_rate": round(float(np.mean([r["dwell_stable"] for r in rows])), 4),
        }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Evaluate S2 3D geometry transfer matrix (8/14/25 mm + extrap)")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "evidence" / "s2_geometry_matrix.json")
    p.add_argument("--n-per-cell", type=int, default=8)
    args = p.parse_args()
    print(json.dumps(evaluate_s2_geometry_matrix(args.out, n_scenes_per_cell=args.n_per_cell), indent=2))


if __name__ == "__main__":
    main()
