"""Unified fault-tolerant runner & summarizer for Exp013-C (MuJoCo Arm) and Exp013-A (dysts)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if os.name == "nt":
    _py_root = Path(sys.executable).resolve().parent
    for _sub in ("bin", "Library/bin", "Scripts"):
        _cand = _py_root / _sub
        if _cand.is_dir():
            os.environ["PATH"] = str(_cand) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(_cand))
                except OSError:
                    pass

import numpy as np
import torch

from exp011_mve.runner import atomic_write_json, get_gpu_info, load_completed_units
from exp013 import DEFAULT_SEEDS, EXP013_VERSION
from exp013.dysts_bench import run_exp013a_dysts
from exp013.models import EXP013_MODELS
from exp013.mujoco_arm_env import EVAL_SENSOR_CONDITIONS, run_exp013c_mujoco_arm


def get_git_commit(repo_root: Path) -> str:
    stamp = repo_root / "GIT_COMMIT.txt"
    if stamp.exists():
        txt = stamp.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def summarize_exp013(
    ledger_path: Path,
    oracle_stats: dict[str, Any],
    git_commit: str,
    gpu_info: dict[str, str],
) -> dict[str, Any]:
    recs_c: dict[str, dict[str, Any]] = {}
    recs_a: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") != "completed":
                    continue
                if r.get("exp") == "Exp013C_MuJoCoArm":
                    recs_c[r["unit_id"]] = r
                elif r.get("exp") == "Exp013A_Dysts":
                    recs_a[r["unit_id"]] = r

    # Summarize Exp013-C by task & architecture
    c_summary: dict[str, Any] = {}
    for task in ("reach", "push", "grasp"):
        t_recs = [r for r in recs_c.values() if r["task"] == task]
        if not t_recs:
            continue
        by_arch: dict[str, Any] = {}
        for arch in EXP013_MODELS:
            rs = sorted([r for r in t_recs if r["arch"] == arch], key=lambda x: int(x["seed"]))
            if not rs:
                continue
            cond_agg: dict[str, Any] = {}
            for cond in EVAL_SENSOR_CONDITIONS:
                cid = cond.cond_id
                srs = [float(x["closed_loop"][cid]["success_rate"]) for x in rs]
                ests = [float(x["closed_loop"][cid]["online_state_est_nrmse"]) for x in rs]
                errs = [float(x["closed_loop"][cid]["mean_final_err_m"]) for x in rs]
                dsrs = [float(x["closed_loop"][cid]["delta_success_vs_train_freq"]) for x in rs]
                cond_agg[cid] = {
                    "success_rate_per_seed": srs,
                    "success_rate_mean": float(np.mean(srs)),
                    "success_rate_std": float(np.std(srs)),
                    "delta_success_vs_train_mean": float(np.mean(dsrs)),
                    "online_state_est_nrmse_per_seed": ests,
                    "online_state_est_nrmse_mean": float(np.mean(ests)),
                    "online_state_est_nrmse_std": float(np.std(ests)),
                    "mean_final_err_m_mean": float(np.mean(errs)),
                }
            unseen_cids = [c.cond_id for c in EVAL_SENSOR_CONDITIONS if c.cond_id != "C0_train_freq"]
            mean_unseen_sr = [
                float(np.mean([x["closed_loop"][cid]["success_rate"] for cid in unseen_cids])) for x in rs
            ]
            mean_unseen_est = [
                float(np.mean([x["closed_loop"][cid]["online_state_est_nrmse"] for cid in unseen_cids])) for x in rs
            ]
            by_arch[arch] = {
                "n_seeds": len(rs),
                "seeds": [int(x["seed"]) for x in rs],
                "n_params": rs[0]["n_params"],
                "unseen_avg_success_rate_per_seed": mean_unseen_sr,
                "unseen_avg_success_rate_mean": float(np.mean(mean_unseen_sr)),
                "unseen_avg_success_rate_std": float(np.std(mean_unseen_sr)),
                "unseen_avg_state_est_nrmse_mean": float(np.mean(mean_unseen_est)),
                "by_condition": cond_agg,
            }
        c_summary[task] = {
            "oracle": oracle_stats.get(task, {}),
            "n_units": len(t_recs),
            "by_arch": by_arch,
        }

    # Summarize Exp013-A by architecture, split group, and sampling condition
    a_summary: dict[str, Any] = {}
    for arch in EXP013_MODELS:
        rs = sorted([r for r in recs_a.values() if r["arch"] == arch], key=lambda x: int(x["seed"]))
        if not rs:
            continue
        grp_agg: dict[str, Any] = {}
        for grp in ("A1_seen_sys_id", "A2_seen_sys_ood_params", "A3_unseen_sys_families"):
            cond_agg = {}
            for cond in ("S0_sync_20hz", "S1_multirate_async", "S2_async_ooo_delay", "S3_dup_burst_8x"):
                ovs = [float(x["eval"][grp][cond]["overall_nrmse"]) for x in rs]
                sts = [float(x["eval"][grp][cond]["state_est_nrmse"]) for x in rs]
                fcs = [float(x["eval"][grp][cond]["forecast_nrmse"]) for x in rs]
                cond_agg[cond] = {
                    "overall_nrmse_per_seed": ovs,
                    "overall_nrmse_mean": float(np.mean(ovs)),
                    "overall_nrmse_std": float(np.std(ovs)),
                    "state_est_nrmse_mean": float(np.mean(sts)),
                    "forecast_nrmse_mean": float(np.mean(fcs)),
                }
            grp_agg[grp] = cond_agg
        a_summary[arch] = {
            "n_seeds": len(rs),
            "seeds": [int(x["seed"]) for x in rs],
            "n_params": rs[0]["n_params"],
            "by_group": grp_agg,
        }

    return {
        "exp": "Exp013_Frozen_Generalization",
        "version": EXP013_VERSION,
        "git_commit": git_commit,
        "gpu": gpu_info,
        "n_completed_13c_units": len(recs_c),
        "n_completed_13a_units": len(recs_a),
        "exp013c_mujoco_arm": c_summary,
        "exp013a_dysts_external": a_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp013 Runner (Exp013-C MuJoCo Arm + Exp013-A dysts)")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--work-dir", type=str, default="C:/opengen_exp013/work")
    parser.add_argument("--evidence-dir", type=str, default="exp013/evidence")
    parser.add_argument("--mode", type=str, choices=["smoke", "full"], default="full")
    parser.add_argument("--suites", nargs="+", choices=["13c", "13a"], default=["13c", "13a"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    repo_root = Path(args.repo_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    ev_dir = Path(args.evidence_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()
    git_commit = get_git_commit(repo_root)
    resume = not args.no_resume
    ledger_path = ev_dir / "ledger_exp013.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    t0 = time.perf_counter()
    oracle_path = ev_dir / "oracle_stats_13c.json"
    oracle_stats = json.loads(oracle_path.read_text(encoding="utf-8")) if oracle_path.exists() else {}

    if args.mode == "smoke":
        seeds = [101]
        cfg_c = dict(
            tasks=("reach", "push", "grasp"),
            n_train_eps=10,
            n_val_eps=4,
            n_eval_eps=6,
            windows_per_ep=6,
            epochs=2,
            batch_size=32,
        )
        cfg_a = dict(n_train_per_fam=8, n_val_per_fam=3, n_test_per_fam=4, epochs=2, batch_size=16)
    else:
        seeds = list(args.seeds)
        cfg_c = dict(
            tasks=("reach", "push", "grasp"),
            n_train_eps=220,
            n_val_eps=32,
            n_eval_eps=48,
            windows_per_ep=20,
            epochs=60,
            batch_size=64,
        )
        cfg_a = dict(n_train_per_fam=320, n_val_per_fam=48, n_test_per_fam=64, epochs=55, batch_size=64)

    if "13c" in args.suites:
        res_c = run_exp013c_mujoco_arm(
            work_dir=work_dir,
            ledger_path=ledger_path,
            device=device,
            seeds=seeds,
            resume=resume,
            completed=completed,
            gpu_info=gpu_info,
            git_commit=git_commit,
            **cfg_c,
        )
        oracle_stats.update(res_c["oracle_stats"])
        atomic_write_json(oracle_path, oracle_stats)
        atomic_write_json(ev_dir / "summary_exp013.json", summarize_exp013(ledger_path, oracle_stats, git_commit, gpu_info))

    if "13a" in args.suites:
        run_exp013a_dysts(
            work_dir=work_dir,
            ledger_path=ledger_path,
            device=device,
            seeds=seeds,
            resume=resume,
            completed=completed,
            gpu_info=gpu_info,
            git_commit=git_commit,
            **cfg_a,
        )
        atomic_write_json(ev_dir / "summary_exp013.json", summarize_exp013(ledger_path, oracle_stats, git_commit, gpu_info))

    # Auto-write SHA-256 checkpoint manifest upon completion so unattended overnight runs self-archive
    import hashlib

    ckpts = []
    for p in sorted(work_dir.rglob("*.pt")):
        ckpts.append(
            {
                "rel_path": p.relative_to(work_dir).as_posix(),
                "size_bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
        )
    atomic_write_json(
        ev_dir / "remote_checkpoint_manifest.json",
        {"remote_work_dir": str(work_dir), "n_checkpoints": len(ckpts), "checkpoints": ckpts},
    )
    print(f"\n=== EXP013 FINISHED ({args.mode}) in {(time.perf_counter() - t0) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()
