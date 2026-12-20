#!/usr/bin/env python3
"""Aggregate all completed exp_007_timing paired runs into master_results_summary.json.

Supports combining paired seed ranges (e.g., 501..505 + 506..510 -> 10 paired seeds),
paired t 95% confidence intervals, per-seed win counts, peak force, violation rate,
contact bin coverage, response latency p50/p95, unresponsive rate, sensor information
age at t_decide and t_execute, active/padded tokens, trunk MACs, and GPU wall-clock p50/p95.
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "experiments" / "exp_007_timing" / "runs"
OUT_PATH = ROOT / "experiments" / "exp_007_timing" / "master_results_summary.json"

POLICIES = (
    "Classical_PI",
    "A_uniform_20hz_latest",
    "B_window_20hz_causal_agg",
    "C_native_async_timestamps",
    "D_order_only_erased_intervals",
)

PAIRS = (
    ("C_minus_A", "C_native_async_timestamps", "A_uniform_20hz_latest"),
    ("C_minus_B", "C_native_async_timestamps", "B_window_20hz_causal_agg"),
    ("C_minus_D", "C_native_async_timestamps", "D_order_only_erased_intervals"),
    ("B_minus_A", "B_window_20hz_causal_agg", "A_uniform_20hz_latest"),
)

# Exact two-sided 95% Student-t critical values for df = 1..20 (avoid scipy dependency).
T95_CRIT = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
}


def _stats(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_half": None}
    mu = statistics.mean(vals)
    sd = statistics.stdev(vals) if n > 1 else 0.0
    t_crit = T95_CRIT.get(n - 1, 1.96) if n > 1 else 0.0
    half = t_crit * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mu, 4),
        "std": round(sd, 4),
        "ci95_half": round(half, 4),
        "ci95_low": round(mu - half, 4),
        "ci95_high": round(mu + half, 4),
    }


def _summarize_per_seed_dict(per_seed: dict[str, Any]) -> dict[str, Any]:
    seeds = sorted(per_seed.keys(), key=lambda s: int(s))
    conds = list(per_seed[seeds[0]]["eval"]["Classical_PI"].keys())
    compute: dict[str, Any] = {}
    for rep in POLICIES[1:]:
        act_toks = [per_seed[s]["train_meta"][rep]["mean_context_tokens"] for s in seeds if rep in per_seed[s].get("train_meta", {})]
        pad_toks = [per_seed[s]["train_meta"][rep]["padded_seq_tokens"] for s in seeds if rep in per_seed[s].get("train_meta", {})]
        macs = [per_seed[s]["train_meta"][rep]["approx_trunk_attn_macs_per_dec"] for s in seeds if rep in per_seed[s].get("train_meta", {})]
        params = [per_seed[s]["train_meta"][rep]["parameters"] for s in seeds if rep in per_seed[s].get("train_meta", {})]
        train_s = [per_seed[s]["train_meta"][rep]["train_wall_seconds"] for s in seeds if rep in per_seed[s].get("train_meta", {})]
        peak_mib = [per_seed[s]["train_meta"][rep]["peak_allocated_mib"] for s in seeds if rep in per_seed[s].get("train_meta", {})]
        w50 = [per_seed[s]["wall_clock"][rep]["wall_clock_p50_ms"] for s in seeds if rep in per_seed[s].get("wall_clock", {})]
        w95 = [per_seed[s]["wall_clock"][rep]["wall_clock_p95_ms"] for s in seeds if rep in per_seed[s].get("wall_clock", {})]
        compute[rep] = {
            "parameters": int(params[0]) if params else None,
            "active_tokens_mean": round(statistics.mean(act_toks), 2) if act_toks else None,
            "padded_tokens": int(pad_toks[0]) if pad_toks else None,
            "trunk_attn_macs_per_dec": int(macs[0]) if macs else None,
            "train_wall_seconds_mean": round(statistics.mean(train_s), 2) if train_s else None,
            "peak_allocated_mib_max": round(max(peak_mib), 2) if peak_mib else None,
            "gpu_wall_p50_ms_mean": round(statistics.mean(w50), 3) if w50 else None,
            "gpu_wall_p95_ms_mean": round(statistics.mean(w95), 3) if w95 else None,
        }

    conditions_out: dict[str, Any] = {}
    scorecard = {"total_conditions": len(conds), "C_beats_A": 0, "C_beats_B": 0, "C_beats_D": 0, "C_beats_all_ABD": 0}
    for cond in conds:
        by_pol: dict[str, Any] = {}
        for pol in POLICIES:
            rmses = [float(per_seed[s]["eval"][pol][cond]["force_rmse_n"]) for s in seeds]
            peaks = [float(per_seed[s]["eval"][pol][cond]["peak_force_n"]) for s in seeds]
            pviol = [float(per_seed[s]["eval"][pol][cond]["peak_violation_rate"]) for s in seeds]
            covs = [float(per_seed[s]["eval"][pol][cond]["contact_bin_coverage"]) for s in seeds]
            progs = [
                float(per_seed[s]["eval"][pol][cond]["final_progress_mean"])
                for s in seeds
                if per_seed[s]["eval"][pol][cond].get("final_progress_mean") is not None
            ]
            unrs = [float(per_seed[s]["eval"][pol][cond]["unresponsive_rate"]) for s in seeds]
            lat50 = [
                float(per_seed[s]["eval"][pol][cond]["response_latency_p50_ms"])
                for s in seeds
                if per_seed[s]["eval"][pol][cond].get("response_latency_p50_ms") is not None
            ]
            lat95 = [
                float(per_seed[s]["eval"][pol][cond]["response_latency_p95_ms"])
                for s in seeds
                if per_seed[s]["eval"][pol][cond].get("response_latency_p95_ms") is not None
            ]
            age_d = [float(per_seed[s]["eval"][pol][cond]["age_force_decide_ms"]) for s in seeds]
            age_e = [float(per_seed[s]["eval"][pol][cond]["age_force_exec_ms"]) for s in seeds]
            rcalls = [int(per_seed[s]["eval"][pol][cond].get("reflex_calls_total", 0)) for s in seeds]
            by_pol[pol] = {
                "force_rmse_n": _stats(rmses),
                "peak_force_n": _stats(peaks),
                "peak_violation_rate_mean": round(statistics.mean(pviol), 4),
                "contact_bin_coverage_mean": round(statistics.mean(covs), 4),
                "final_progress_mean": round(statistics.mean(progs), 4) if progs else None,
                "unresponsive_rate_mean": round(statistics.mean(unrs), 4),
                "response_latency_p50_ms_mean": round(statistics.mean(lat50), 2) if lat50 else None,
                "response_latency_p95_ms_mean": round(statistics.mean(lat95), 2) if lat95 else None,
                "age_force_decide_ms_mean": round(statistics.mean(age_d), 2),
                "age_force_exec_ms_mean": round(statistics.mean(age_e), 2),
                "reflex_calls_mean": round(statistics.mean(rcalls), 1),
            }
        diffs: dict[str, Any] = {}
        for name, p1, p2 in PAIRS:
            d_vals = [
                float(per_seed[s]["eval"][p1][cond]["force_rmse_n"])
                - float(per_seed[s]["eval"][p2][cond]["force_rmse_n"])
                for s in seeds
            ]
            st = _stats(d_vals)
            st["wins_p1"] = sum(1 for x in d_vals if x < 0.0)
            st["per_seed"] = [round(x, 4) for x in d_vals]
            diffs[name] = st
        ca = diffs["C_minus_A"]["mean"]
        cb = diffs["C_minus_B"]["mean"]
        cd = diffs["C_minus_D"]["mean"]
        if ca < 0:
            scorecard["C_beats_A"] += 1
        if cb < 0:
            scorecard["C_beats_B"] += 1
        if cd < 0:
            scorecard["C_beats_D"] += 1
        if ca < 0 and cb < 0 and cd < 0:
            scorecard["C_beats_all_ABD"] += 1
        conditions_out[cond] = {"by_policy": by_pol, "paired_diffs_rmse_n": diffs}

    return {
        "n_seeds": len(seeds),
        "seeds": [int(s) for s in seeds],
        "compute": compute,
        "scorecard_mean_rmse": scorecard,
        "conditions": conditions_out,
    }


def main() -> None:
    runs: dict[str, Any] = {}
    raw_loaded: dict[str, dict[str, Any]] = {}
    total_gpu_steps = 0

    for d in sorted(RUNS_DIR.iterdir()):
        sp = d / "summary.json"
        if not d.is_dir() or not sp.exists():
            continue
        data = json.loads(sp.read_text(encoding="utf-8"))
        tag = d.name
        raw_loaded[tag] = data
        if data.get("loaded_from_ckpt") is None and "per_seed" in data:
            n_s = len(data["per_seed"])
            st = int(data.get("steps_per_variant", 0))
            total_gpu_steps += n_s * 4 * st
        entry = _summarize_per_seed_dict(data["per_seed"])
        entry["mode"] = data.get("mode")
        entry["version"] = data.get("version")
        entry["history_horizon_s"] = data.get("history_horizon_s")
        entry["clean_periodic_train"] = data.get("clean_periodic_train")
        entry["enable_reflex"] = data.get("enable_reflex")
        entry["scale"] = data.get("scale")
        entry["dt_ms"] = data.get("dt_ms")
        entry["steps_per_variant"] = data.get("steps_per_variant")
        entry["train_episodes"] = data.get("train_episodes")
        entry["eval_trials_per_cond"] = data.get("eval_trials_per_cond")
        entry["loaded_from_ckpt"] = data.get("loaded_from_ckpt")
        entry["elapsed_wall_seconds"] = data.get("elapsed_wall_seconds")
        runs[tag] = entry

    combined: dict[str, Any] = {}
    merge_specs = [
        ("matched_dur060s_10seeds", ["matched_dur060s_5seeds", "matched_dur060s_seeds506_510"]),
        ("clean_periodic_dur060s_10seeds", ["clean_periodic_dur060s_5seeds", "clean_periodic_dur060s_seeds506_510"]),
        ("regime_matrix_dur060s_10seeds", ["regime_matrix_dur060s_5seeds", "regime_matrix_dur060s_seeds506_510"]),
    ]
    for cname, src_tags in merge_specs:
        if all(t in raw_loaded for t in src_tags):
            merged_ps: dict[str, Any] = {}
            for t in src_tags:
                merged_ps.update(raw_loaded[t]["per_seed"])
            c_entry = _summarize_per_seed_dict(merged_ps)
            c_entry["source_runs"] = src_tags
            combined[cname] = c_entry

    payload = {
        "total_completed_gpu_training_steps_recorded": total_gpu_steps,
        "n_run_directories": len(runs),
        "runs": runs,
        "combined_10seed_benchmarks": combined,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[summary] Wrote {OUT_PATH} ({len(runs)} runs, {len(combined)} combined, {total_gpu_steps:,} GPU training steps)")
    for tag, r in runs.items():
        sc = r["scorecard_mean_rmse"]
        print(
            f"  {tag:36s} seeds={r['n_seeds']:2d} step={str(r['steps_per_variant']):>4s} "
            f"ckpt={int(r['loaded_from_ckpt'] is not None)} "
            f"C<A,B,D={sc['C_beats_all_ABD']:2d}/{sc['total_conditions']:2d} "
            f"C<B={sc['C_beats_B']:2d}/{sc['total_conditions']:2d} "
            f"C<D={sc['C_beats_D']:2d}/{sc['total_conditions']:2d}"
        )


if __name__ == "__main__":
    main()
