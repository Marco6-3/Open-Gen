"""Offline supplemental diagnostics reusing saved Exp016 evidence and trajectories (zero GPU)."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def analyze_step1c_grasp_s303_offsets(npz_path: Path) -> dict[str, Any]:
    """Decompose the 35 `steady_offset_unclassified` failures in Step 1C Grasp s303 400ms."""
    d = np.load(npz_path, allow_pickle=True)
    tail_obj = d["tail_obj_pos"]  # [48, 300, 3]
    tail_ee = d["tail_ee_pos"]  # [48, 300, 3]
    tail_gw = d["tail_grip_w"]  # [48, 300]
    goals = d["goal_pos"]  # [48, 3]
    labels = [str(x) for x in d["labels"]]
    seeds = d["seeds"]

    # Last 300 ms = final 150 substeps at 500 Hz
    obj_tail300 = tail_obj[:, -150:, :]
    goal_exp = goals[:, None, :]
    err_vec = obj_tail300 - goal_exp  # [48, 150, 3]
    err_3d = np.linalg.norm(err_vec, axis=-1)  # [48, 150]
    err_xy = np.linalg.norm(err_vec[..., :2], axis=-1)
    mean_err_3d = err_3d.mean(axis=-1) * 1000.0
    mean_err_xy = err_xy.mean(axis=-1) * 1000.0
    mean_dxyz = err_vec.mean(axis=1) * 1000.0  # [48, 3]
    final_z_mm = tail_obj[:, -1, 2] * 1000.0
    min_z_tail300_mm = obj_tail300[:, :, 2].min(axis=-1) * 1000.0
    final_gw_mm = tail_gw[:, -1] * 1000.0
    cube_spd_end = np.linalg.norm(tail_obj[:, -1, :] - tail_obj[:, -2, :], axis=-1) / 0.002

    idx_un = [i for i, lb in enumerate(labels) if lb == "steady_offset_unclassified"]
    idx_pa = [i for i, lb in enumerate(labels) if lb == "passed"]

    def _stats(idxs: list[int]) -> dict[str, Any]:
        if not idxs:
            return {"count": 0}
        arr_xyz = mean_dxyz[idxs]
        return {
            "count": len(idxs),
            "dx_mm_mean": float(np.mean(arr_xyz[:, 0])),
            "dx_mm_abs_mean": float(np.mean(np.abs(arr_xyz[:, 0]))),
            "dy_mm_mean": float(np.mean(arr_xyz[:, 1])),
            "dy_mm_abs_mean": float(np.mean(np.abs(arr_xyz[:, 1]))),
            "dz_mm_mean": float(np.mean(arr_xyz[:, 2])),
            "dz_mm_abs_mean": float(np.mean(np.abs(arr_xyz[:, 2]))),
            "err_xy_300ms_mm_mean": float(np.mean(mean_err_xy[idxs])),
            "err_3d_300ms_mm_mean": float(np.mean(mean_err_3d[idxs])),
            "err_3d_300ms_mm_min": float(np.min(mean_err_3d[idxs])),
            "err_3d_300ms_mm_max": float(np.max(mean_err_3d[idxs])),
            "final_obj_z_mm_mean": float(np.mean(final_z_mm[idxs])),
            "final_obj_z_lt_85mm_count": int(np.sum(final_z_mm[idxs] < 85.0)),
            "min_tail300_z_lt_85mm_count": int(np.sum(min_z_tail300_mm[idxs] < 85.0)),
            "err_3d_ge_38mm_count": int(np.sum(mean_err_3d[idxs] >= 38.0)),
            "err_xy_ge_38mm_count": int(np.sum(mean_err_xy[idxs] >= 38.0)),
            "final_grip_w_mm_mean": float(np.mean(final_gw_mm[idxs])),
            "final_cube_spd_mps_mean": float(np.mean(cube_spd_end[idxs])),
            "z_dominated_count": int(np.sum(np.abs(arr_xyz[:, 2]) > np.linalg.norm(arr_xyz[:, :2], axis=-1))),
            "xy_dominated_count": int(np.sum(np.linalg.norm(arr_xyz[:, :2], axis=-1) >= np.abs(arr_xyz[:, 2]))),
            "sample_episodes": [
                {
                    "seed": int(seeds[i]),
                    "dx_mm": round(float(mean_dxyz[i, 0]), 2),
                    "dy_mm": round(float(mean_dxyz[i, 1]), 2),
                    "dz_mm": round(float(mean_dxyz[i, 2]), 2),
                    "err_xy_mm": round(float(mean_err_xy[i]), 2),
                    "err_3d_mm": round(float(mean_err_3d[i]), 2),
                    "final_z_mm": round(float(final_z_mm[i]), 2),
                    "ee_minus_obj_z_mm": round(float((tail_ee[i, -1, 2] - tail_obj[i, -1, 2]) * 1000.0), 2),
                }
                for i in idxs[:8]
            ],
        }

    return {
        "n_episodes": len(labels),
        "label_counts": {lb: labels.count(lb) for lb in sorted(set(labels))},
        "steady_offset_unclassified_breakdown": _stats(idx_un),
        "passed_reference": _stats(idx_pa),
    }


def extract_step1e_per_seed_table(step1e_path: Path) -> list[dict[str, Any]]:
    """Flatten Step 1E E1-E5 per `(split, arch, seed, mode, cond_id)` for exact reporting."""
    d = json.loads(step1e_path.read_text(encoding="utf-8"))
    rows = d["deployable_interventions"] + d["diagnostic_upper_bound_only_oracle_obj"]["records"]
    rows_sorted = sorted(rows, key=lambda r: (r["split"], r["arch"], r["cond_id"], r["mode"], int(r["seed"])))
    return rows_sorted


def extract_step2_3_per_seed_table(ev_dir: Path) -> dict[str, Any]:
    """Build exact per-seed tables for B_Sync_Geo, D_Async_Geo, R_Latest_Geo_MLP (plus A, C)."""
    r2 = [json.loads(l) for l in (ev_dir / "ledger_exp016_step2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r5e = [json.loads(l) for l in (ev_dir / "ledger_exp016_step3_5seed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    r8 = [json.loads(l) for l in (ev_dir / "ledger_exp016_step3_8m.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    by_2m: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in r2 + r5e:
        by_2m[(r["task"], r["arch"], int(r["seed"]))] = r

    table_2m: list[dict[str, Any]] = []
    for (t, a, s), r in sorted(by_2m.items()):
        table_2m.append(
            {
                "task": t,
                "arch": a,
                "scale": "2M",
                "seed": s,
                "sr_s0": round(float(r["sr_s0"]) * 100.0, 2),
                "sr_stress_nt": round(float(r["sr_stress_nontrunc_mean"]) * 100.0, 2),
                "sr_ld180_400": round(float(r["sr_long_delay_180_400_mean"]) * 100.0, 2),
                "if_sr": round(float(r["interframe_impulse_probe"]["sr_corrected"]) * 100.0, 2),
                "if_vis_ident": round(float(r["interframe_impulse_probe"]["vis_frame_identical_after_impulse_fraction"]), 3),
                "if_oracle_div": round(float(r["interframe_impulse_probe"]["oracle_action_diff_l2_mean"]), 4),
                "if_policy_div": round(float(r["interframe_impulse_probe"]["policy_action_diff_l2_after_impulse"]), 4),
            }
        )

    table_8m: list[dict[str, Any]] = []
    for r in sorted(r8, key=lambda x: (x["task"], x["arch"], int(x["seed"]))):
        table_8m.append(
            {
                "task": r["task"],
                "arch": r["arch"],
                "scale": "8M",
                "seed": int(r["seed"]),
                "sr_s0": round(float(r["sr_s0"]) * 100.0, 2),
                "sr_stress_nt": round(float(r["sr_stress_nontrunc_mean"]) * 100.0, 2),
                "sr_ld180_400": round(float(r["sr_long_delay_180_400_mean"]) * 100.0, 2),
                "if_sr": round(float(r["interframe_impulse_probe"]["sr_corrected"]) * 100.0, 2),
            }
        )

    paired_bdr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in ("push", "grasp"):
        for s in (101, 202, 303, 404, 505):
            if (t, "B_Sync_Geo", s) in by_2m and (t, "D_Async_Geo", s) in by_2m:
                rb = by_2m[(t, "B_Sync_Geo", s)]
                rd = by_2m[(t, "D_Async_Geo", s)]
                rr = by_2m.get((t, "R_Latest_Geo_MLP", s))
                paired_bdr[t].append(
                    {
                        "seed": s,
                        "B_S0": round(rb["sr_s0"] * 100.0, 2),
                        "D_S0": round(rd["sr_s0"] * 100.0, 2),
                        "R_S0": round(rr["sr_s0"] * 100.0, 2) if rr else None,
                        "B_StrNT": round(rb["sr_stress_nontrunc_mean"] * 100.0, 2),
                        "D_StrNT": round(rd["sr_stress_nontrunc_mean"] * 100.0, 2),
                        "R_StrNT": round(rr["sr_stress_nontrunc_mean"] * 100.0, 2) if rr else None,
                        "B_LD180": round(rb["sr_long_delay_180_400_mean"] * 100.0, 2),
                        "D_LD180": round(rd["sr_long_delay_180_400_mean"] * 100.0, 2),
                        "R_LD180": round(rr["sr_long_delay_180_400_mean"] * 100.0, 2) if rr else None,
                        "D_minus_B_LD180": round((rd["sr_long_delay_180_400_mean"] - rb["sr_long_delay_180_400_mean"]) * 100.0, 2),
                        "D_minus_B_StrNT": round((rd["sr_stress_nontrunc_mean"] - rb["sr_stress_nontrunc_mean"]) * 100.0, 2),
                    }
                )

    return {
        "confound_note": (
            "D_Async_Geo - B_Sync_Geo compares the full asynchronous temporal scheme "
            "(raw event sequence + CT-RoPE + per-source log-measure bias + cross-attention query) "
            "against the full synchronous scheme (uniform float64 ZOH grid + learned pos_emb + last-tick readout). "
            "SharedSnapshotAndGeometryExtractor and SharedKinematicSpatialReadout are byte-identical."
        ),
        "confirm_split_calibration_hygiene": {
            "calib_accessed_test_confirm_016": True,
            "calib_n_eps": 4,
            "calib_task": "push",
            "calib_purpose": "Wall-clock concurrency timing across w=4,8,12 only (zero model/ckpt/hyperparameter selection used test_confirm_016).",
            "exp016_original_report_unchanged": True,
        },
        "table_2m": table_2m,
        "table_8m": table_8m,
        "paired_bdr_2m": dict(paired_bdr),
    }


def run_offline_diagnostics(exp016_ev_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    grasp_npz = exp016_ev_dir / "trajectories" / "step1c_entitygraph_grasp_s303_400ms.npz"
    grasp_decomp = analyze_step1c_grasp_s303_offsets(grasp_npz)
    s1e_rows = extract_step1e_per_seed_table(exp016_ev_dir / "_step1_parts" / "step1e.json")
    s23 = extract_step2_3_per_seed_table(exp016_ev_dir)

    out = {
        "exp": "Exp016_PostDiag_Offline",
        "step1c_grasp_s303_400ms_decomp": grasp_decomp,
        "step1e_per_seed_count": len(s1e_rows),
        "step1e_per_seed_rows": s1e_rows,
        "step2_3_per_seed": s23,
    }
    (out_dir / "offline_diag_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_offline_diagnostics(Path("exp016/evidence"), Path("exp016_diag/evidence"))
    print("Grasp s303 400ms:", json.dumps(res["step1c_grasp_s303_400ms_decomp"]["steady_offset_unclassified_breakdown"], indent=2))
