"""Exp016 High-Efficiency Parallel RTX A6000 Orchestrator (48 GB VRAM + 48 Xeon Cores).

Modes:
  - `calibrate`             : Benchmark 4, 6, 8, 10 concurrent GPU worker processes (VRAM + throughput).
  - `step1_audits`          : Run zero-retraining Step 1A-1E audits on archived Exp015 Phase 2 weights.
  - `step2_train_2x2`       : Parallel 2x2 controlled training (`A, B, C, D, R x {push, grasp} x {101, 202, 303}` = 30 units).
  - `step3_confirm_and_scale`: Extra seeds `404, 505` for `B_Sync_Geo` & `D_Async_Geo` (8 units), then
                               evaluate pre-registered 2M->8M scaling gate (conditional 12 units).
  - `full_campaign`         : Execute `calibrate` -> `step1_audits` -> `step2_train_2x2` -> `step3_confirm_and_scale`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from exp016 import (
    DEFAULT_SEEDS_3,
    DEFAULT_SEEDS_5,
    EXTRA_CONFIRM_SEEDS,
    MODEL_NAMES_STEP2,
)
from exp016.checkpoints_and_splits import verify_all_exp016_splits_disjoint
from exp016.probes_and_training import (
    build_or_load_task_tensor_cache,
    train_and_eval_exp016_unit,
)
from exp016.step1_audit_and_push_diag import run_all_step1_audits


def _append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _worker_env(sim_workers: int) -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["TORCH_NUM_THREADS"] = "1"
    env["EXP015_SIM_WORKERS"] = str(max(1, sim_workers))
    return env


def run_parallel_pool(
    jobs: list[dict[str, Any]],
    n_workers: int,
    work_dir: Path,
    ledger_path: Path,
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Run unit jobs in parallel subprocesses on RTX A6000 with partitioned CPU threads."""
    sim_w = max(2, 48 // max(n_workers, 1))
    env = _worker_env(sim_w)
    results: list[dict[str, Any]] = []
    pending = list(jobs)
    active: list[tuple[dict[str, Any], subprocess.Popen[str]]] = []

    while pending or active:
        while pending and len(active) < n_workers:
            j = pending.pop(0)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "exp016.a6000_parallel_orchestrator",
                "--mode",
                "single_unit",
                "--repo-root",
                str(repo_root),
                "--work-dir",
                str(work_dir),
                "--phase",
                str(j["phase"]),
                "--arch",
                str(j["arch"]),
                "--scale",
                str(j["scale"]),
                "--task",
                str(j["task"]),
                "--seed",
                str(j["seed"]),
                "--epochs",
                str(j["epochs"]),
                "--batch-size",
                str(j["batch_size"]),
                "--lr",
                str(j["lr"]),
                "--cache-path",
                str(j["cache_path"]),
                "--n-confirm-eps",
                str(j.get("n_confirm_eps", 48)),
                "--n-val-eval-eps",
                str(j.get("n_val_eval_eps", 32)),
            ]
            print(f"[Pool w={n_workers}] Launch {j['phase']}__{j['task']}__{j['arch']}__{j['scale']}__s{j['seed']}", flush=True)
            proc = subprocess.Popen(cmd, cwd=str(repo_root), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            active.append((j, proc))

        time.sleep(0.5)
        still: list[tuple[dict[str, Any], subprocess.Popen[str]]] = []
        for j, proc in active:
            ret = proc.poll()
            if ret is None:
                still.append((j, proc))
                continue
            out_s, err_s = proc.communicate()
            uid = f"{j['phase']}__{j['task']}__{j['arch']}__{j['scale']}__s{j['seed']}"
            if ret != 0:
                raise RuntimeError(f"Worker FAILED on {uid} (exit={ret}):\nSTDOUT:\n{out_s[-2000:]}\nSTDERR:\n{err_s[-2000:]}")
            rp = work_dir / "units" / j["phase"] / uid / "unit_result.json"
            rec = json.loads(rp.read_text(encoding="utf-8"))
            results.append(rec)
            _append_jsonl(ledger_path, rec)
            print(
                f"[Pool w={n_workers}] DONE {uid} | S0={rec['sr_s0']*100:.1f}% "
                f"StressNT={rec['sr_stress_nontrunc_mean']*100:.1f}% "
                f"LD180-400={rec['sr_long_delay_180_400_mean']*100:.1f}% "
                f"IF={rec['interframe_impulse_probe']['sr_corrected']*100:.1f}% "
                f"train={rec['train_wall_time_s']:.1f}s eval={rec['eval_wall_time_s']:.1f}s "
                f"vram={rec['peak_vram_mib']:.0f}MiB",
                flush=True,
            )
        active = still
    return results


def run_calibrate(work_dir: Path, repo_root: Path, evidence_dir: Path) -> dict[str, Any]:
    """Benchmark 4, 6, 8, 10 concurrent workers on short GPU training+eval probes to pick optimal A6000 parallelism."""
    cache_dir = work_dir / "dataset_cache"
    push_cache = build_or_load_task_tensor_cache("push", cache_dir, n_sim_workers=12)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    bench_rows: list[dict[str, Any]] = []

    for nw in (4, 8, 12):
        jobs = [
            {
                "phase": f"calib_w{nw}",
                "arch": "D_Async_Geo" if (i % 2 == 0) else "B_Sync_Geo",
                "scale": "2M",
                "task": "push",
                "seed": 900 + i,
                "epochs": 2,
                "batch_size": 128,
                "lr": 1.4e-3,
                "cache_path": str(push_cache),
                "n_confirm_eps": 4,
                "n_val_eval_eps": 4,
            }
            for i in range(nw)
        ]
        t0 = time.perf_counter()
        recs = run_parallel_pool(jobs, nw, work_dir, work_dir / f"calib_w{nw}.jsonl", repo_root)
        wall = time.perf_counter() - t0
        throughput_units_per_min = (len(recs) / max(wall, 1e-6)) * 60.0
        sum_vram = float(sum(r["peak_vram_mib"] for r in recs))
        row = {
            "n_workers": nw,
            "n_units": len(recs),
            "wall_time_s": float(wall),
            "throughput_units_per_min": float(throughput_units_per_min),
            "sum_worker_peak_vram_mib": sum_vram,
        }
        bench_rows.append(row)
        print(f"[Calibrate] w={nw}: wall={wall:.1f}s thr={throughput_units_per_min:.2f} units/min sum_vram={sum_vram:.0f}MiB", flush=True)

    best = max(bench_rows, key=lambda x: x["throughput_units_per_min"])
    out = {"benchmarks": bench_rows, "selected_workers_2m": int(best["n_workers"]), "selected_workers_8m": max(2, min(4, int(best["n_workers"]) // 2))}
    (evidence_dir / "a6000_concurrency_calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _summarize_paired(records: list[dict[str, Any]], arch_a: str, arch_b: str, task: str, seeds: tuple[int, ...], metric: str) -> dict[str, Any]:
    by_key = {(r["task"], r["arch"], int(r["seed"])): r for r in records}
    diffs = []
    per_seed = {}
    for s in seeds:
        if (task, arch_a, s) in by_key and (task, arch_b, s) in by_key:
            va = float(by_key[(task, arch_a, s)][metric]) if metric != "if_sr" else float(by_key[(task, arch_a, s)]["interframe_impulse_probe"]["sr_corrected"])
            vb = float(by_key[(task, arch_b, s)][metric]) if metric != "if_sr" else float(by_key[(task, arch_b, s)]["interframe_impulse_probe"]["sr_corrected"])
            d = va - vb
            diffs.append(d)
            per_seed[str(s)] = {"a": va, "b": vb, "diff_a_minus_b": d}
    arr = np.asarray(diffs, dtype=np.float64)
    return {
        "task": task,
        "metric": metric,
        "comparison": f"{arch_a} - {arch_b}",
        "n_seeds": len(diffs),
        "mean_diff": float(np.mean(arr)) if len(arr) else 0.0,
        "std_diff": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "n_positive": int(np.sum(arr > 0.0)) if len(arr) else 0,
        "per_seed": per_seed,
    }


def evaluate_scaling_gate(records_2m_5seed: list[dict[str, Any]], step1b_exact_ok: bool) -> dict[str, Any]:
    """Pre-registered scaling gate: trigger 2M->8M only if step1B exact AND D beats B >= +3pp on >=4/5 seeds."""
    checks = []
    for task in ("push", "grasp"):
        for metric in ("sr_long_delay_180_400_mean", "sr_stress_nontrunc_mean", "if_sr"):
            p = _summarize_paired(records_2m_5seed, "D_Async_Geo", "B_Sync_Geo", task, DEFAULT_SEEDS_5, metric)
            passed = bool(p["n_seeds"] == 5 and p["mean_diff"] >= 0.03 and p["n_positive"] >= 4)
            checks.append({"task": task, "metric": metric, "mean_diff_pp": p["mean_diff"] * 100.0, "n_positive": p["n_positive"], "passed": passed})
    triggered = bool(step1b_exact_ok and any(c["passed"] for c in checks))
    return {
        "step1b_exact_reproducibility": bool(step1b_exact_ok),
        "checks": checks,
        "trigger_8m_scaling": triggered,
        "reason": (
            "TRIGGERED: D_Async_Geo beat B_Sync_Geo by >= +3.0 pp on >= 4/5 seeds with exact FP32 reproducibility."
            if triggered
            else "NOT TRIGGERED: Keep 2M findings cleanly; advantage did not meet pre-registered >= +3.0 pp & >= 4/5 seeds gate."
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["calibrate", "step1_audits", "step2_train_2x2", "step3_confirm_and_scale", "full_campaign", "single_unit"])
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--work-dir", default=r"C:\opengen_exp016\work")
    parser.add_argument("--evidence-dir", default=r"C:\opengen_exp016\evidence")
    parser.add_argument("--phase2-root", default=r"C:\opengen_exp016\phase2_archive\checkpoints\phase2_confirm")
    parser.add_argument("--phase2-ledger", default=r"C:\opengen_exp016\phase2_archive\ledger_exp015.jsonl")
    parser.add_argument("--workers", type=int, default=0)
    # single_unit args
    parser.add_argument("--phase", default="step2_2x2")
    parser.add_argument("--arch", default="D_Async_Geo")
    parser.add_argument("--scale", default="2M")
    parser.add_argument("--task", default="push")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--cache-path", default="")
    parser.add_argument("--n-confirm-eps", type=int, default=48)
    parser.add_argument("--n-val-eval-eps", type=int, default=32)
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    ev_dir = Path(args.evidence_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "single_unit":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        train_and_eval_exp016_unit(
            phase=args.phase,
            arch=args.arch,
            scale=args.scale,
            task=args.task,
            seed=args.seed,
            cache_path=Path(args.cache_path),
            work_dir=work_dir,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            n_val_eval_eps=args.n_val_eval_eps,
            n_confirm_eps=args.n_confirm_eps,
            resume=True,
        )
        return

    verify_all_exp016_splits_disjoint(512)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _get_workers_2m() -> int:
        if args.workers > 0:
            return args.workers
        cp = ev_dir / "a6000_concurrency_calibration.json"
        if cp.exists():
            return int(json.loads(cp.read_text(encoding="utf-8"))["selected_workers_2m"])
        return 6

    if args.mode in ("calibrate", "full_campaign"):
        run_calibrate(work_dir, repo_root, ev_dir)

    if args.mode in ("step1_audits", "full_campaign"):
        s1 = run_all_step1_audits(Path(args.phase2_root), Path(args.phase2_ledger), ev_dir, device, n_eps=48)
        if not s1["step1b_dual_180_audit"]["all_24_fixed108_strict_fp32"]["all_exact_match"]:
            print("[WARNING] Step 1B found residual discrepancies under fixed108+FP32!", flush=True)
            if args.mode == "full_campaign":
                raise RuntimeError("Halting campaign per re-plan rule: Step 1B residual discrepancy under fixed108+FP32.")

    if args.mode in ("step2_train_2x2", "full_campaign"):
        cache_dir = work_dir / "dataset_cache"
        caches = {t: build_or_load_task_tensor_cache(t, cache_dir, n_sim_workers=12) for t in ("push", "grasp")}
        jobs_s2 = [
            {
                "phase": "step2_2x2",
                "arch": arch,
                "scale": "2M",
                "task": task,
                "seed": seed,
                "epochs": 60,
                "batch_size": 128,
                "lr": 1.4e-3,
                "cache_path": str(caches[task]),
            }
            for task in ("push", "grasp")
            for seed in DEFAULT_SEEDS_3
            for arch in MODEL_NAMES_STEP2
        ]
        nw = _get_workers_2m()
        recs_s2 = run_parallel_pool(jobs_s2, nw, work_dir, ev_dir / "ledger_exp016_step2.jsonl", repo_root)
        comps = [
            _summarize_paired(recs_s2, a, b, t, DEFAULT_SEEDS_3, m)
            for t in ("push", "grasp")
            for a, b in (("D_Async_Geo", "B_Sync_Geo"), ("B_Sync_Geo", "A_Sync_Base"), ("D_Async_Geo", "C_Async_Base"), ("B_Sync_Geo", "R_Latest_Geo_MLP"), ("D_Async_Geo", "R_Latest_Geo_MLP"))
            for m in ("sr_s0", "sr_stress_nontrunc_mean", "sr_long_delay_180_400_mean", "if_sr")
        ]
        s2_sum = {"exp": "Exp016_Step2_2x2", "n_units": len(recs_s2), "workers": nw, "paired_comparisons_3seed": comps, "confirm_split_accessed": all(r["confirm_split_accessed"] for r in recs_s2)}
        (ev_dir / "summary_exp016_step2.json").write_text(json.dumps(s2_sum, indent=2), encoding="utf-8")

    if args.mode in ("step3_confirm_and_scale", "full_campaign"):
        cache_dir = work_dir / "dataset_cache"
        caches = {t: build_or_load_task_tensor_cache(t, cache_dir, n_sim_workers=12) for t in ("push", "grasp")}
        jobs_extra = [
            {
                "phase": "step3_5seed",
                "arch": arch,
                "scale": "2M",
                "task": task,
                "seed": seed,
                "epochs": 60,
                "batch_size": 128,
                "lr": 1.4e-3,
                "cache_path": str(caches[task]),
            }
            for task in ("push", "grasp")
            for seed in EXTRA_CONFIRM_SEEDS
            for arch in ("B_Sync_Geo", "D_Async_Geo")
        ]
        nw = _get_workers_2m()
        recs_extra = run_parallel_pool(jobs_extra, nw, work_dir, ev_dir / "ledger_exp016_step3_5seed.jsonl", repo_root)

        # Combine 3-seed Step 2 records for B & D with extra seeds 404, 505
        recs_s2_all = []
        s2_units_dir = work_dir / "units" / "step2_2x2"
        if s2_units_dir.exists():
            for rp in sorted(s2_units_dir.glob("*/unit_result.json")):
                recs_s2_all.append(json.loads(rp.read_text(encoding="utf-8")))
        recs_5seed = [r for r in (recs_s2_all + recs_extra) if r["arch"] in ("B_Sync_Geo", "D_Async_Geo") and r["scale"] == "2M"]

        s1_path = ev_dir / "summary_exp016_step1.json"
        s1_ok = bool(json.loads(s1_path.read_text(encoding="utf-8"))["step1b_dual_180_audit"]["all_24_fixed108_strict_fp32"]["all_exact_match"]) if s1_path.exists() else False
        gate = evaluate_scaling_gate(recs_5seed, s1_ok)

        recs_8m: list[dict[str, Any]] = []
        if gate["trigger_8m_scaling"]:
            nw8 = max(2, min(4, nw // 2))
            jobs_8m = [
                {
                    "phase": "step3_8m",
                    "arch": arch,
                    "scale": "8M",
                    "task": task,
                    "seed": seed,
                    "epochs": 60,
                    "batch_size": 128,
                    "lr": 1.0e-3,
                    "cache_path": str(caches[task]),
                }
                for task in ("push", "grasp")
                for seed in DEFAULT_SEEDS_3
                for arch in ("B_Sync_Geo", "D_Async_Geo")
            ]
            recs_8m = run_parallel_pool(jobs_8m, nw8, work_dir, ev_dir / "ledger_exp016_step3_8m.jsonl", repo_root)

        comps_5 = [
            _summarize_paired(recs_5seed, "D_Async_Geo", "B_Sync_Geo", t, DEFAULT_SEEDS_5, m)
            for t in ("push", "grasp")
            for m in ("sr_s0", "sr_stress_nontrunc_mean", "sr_long_delay_180_400_mean", "if_sr")
        ]
        s3_sum = {
            "exp": "Exp016_Step3_Confirm_And_Scale",
            "n_extra_5seed_units": len(recs_extra),
            "n_8m_units": len(recs_8m),
            "paired_D_minus_B_5seed": comps_5,
            "scaling_gate": gate,
            "confirm_split_accessed": all(r["confirm_split_accessed"] for r in recs_5seed),
        }
        (ev_dir / "summary_exp016_step3.json").write_text(json.dumps(s3_sum, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
