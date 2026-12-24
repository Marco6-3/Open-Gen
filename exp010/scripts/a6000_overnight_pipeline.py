"""Detached A6000 Overnight Orchestrator for Exp010 (Zero-Train Exp009 Re-Audit + Stage 1).

Executes 3 sequential stages on a single RTX A6000 with crash-proof atomic resume:
  1. Stage A (Zero-Training Exp009 Re-Audit): full 512-scene un-truncated coverage +
     deep H5 (E1-E3) probes_v2 & CF-0..CF-5 across 2.08M / 17.3M / 32.7M / 97.3M.
  2. Stage B (Stage 1 Phase 1A — medium 2.1M, 9 tasks x 3 seeds = 162 runs, 2 shards).
  3. Stage C (Stage 1 Phase 1B — xl_30m 32.7M, 9 tasks x 5 seeds = 255 runs, 2 shards).

Writes live stage transitions to ``pipeline_status.json`` and per-stage logs under
``<work_root>/logs/``. Designed to run fully detached on Windows A6000 after client
SSH disconnects or client laptop shuts down.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _run_parallel_cmds(
    jobs: list[tuple[str, list[str], Path]],
    cwd: Path,
    env: dict[str, str],
) -> dict[str, int]:
    procs: list[tuple[str, subprocess.Popen[Any], Any]] = []
    for name, cmd, log_path in jobs:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = log_path.open("a", encoding="utf-8", buffering=1)
        fh.write(f"\n=== START {name} @ {_now_iso()} ===\nCMD: {' '.join(cmd)}\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=fh, stderr=subprocess.STDOUT)
        procs.append((name, p, fh))

    rcs: dict[str, int] = {}
    for name, p, fh in procs:
        rc = p.wait()
        fh.write(f"\n=== END {name} rc={rc} @ {_now_iso()} ===\n")
        fh.flush()
        fh.close()
        rcs[name] = int(rc)
    return rcs


def main() -> None:
    parser = argparse.ArgumentParser(description="Detached A6000 Exp010 Overnight Orchestrator")
    parser.add_argument("--work-root", type=Path, default=Path(r"C:\opengen_exp010"))
    parser.add_argument("--repo-dir", type=Path, default=Path(r"C:\opengen_exp010\repo"))
    parser.add_argument("--python", type=Path, default=Path(r"C:\opengen_exp009\venv\python.exe"))
    parser.add_argument("--steps-2m", type=int, default=1200)
    parser.add_argument("--steps-32m", type=int, default=1200)
    parser.add_argument("--num-shards", type=int, default=2)
    parser.add_argument("--skip-reaudit", action="store_true")
    parser.add_argument("--skip-phase1b", action="store_true")
    args = parser.parse_args()

    logs_dir = args.work_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    status_path = args.work_root / "pipeline_status.json"
    out_reaudit = args.work_root / "out_reaudit_exp009"
    out_stage1 = args.work_root / "out_stage1_twins"

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(args.repo_dir)
    py = str(args.python)

    status: dict[str, Any] = {
        "pid": os.getpid(),
        "started_at": _now_iso(),
        "current_stage": "initializing",
        "stages": {},
        "config": {
            "steps_2m": args.steps_2m,
            "steps_32m": args.steps_32m,
            "num_shards": args.num_shards,
        },
    }
    _write_json(status_path, status)

    t_all = time.time()

    # Stage A: Zero-Training Exp009 Checkpoint Re-Audit (full 512 + H5 E1-E3)
    if not args.skip_reaudit:
        status["current_stage"] = "stageA_exp009_zero_train_reaudit"
        status["stages"]["stageA"] = {"started_at": _now_iso(), "status": "running"}
        _write_json(status_path, status)
        t0 = time.time()
        rcs = _run_parallel_cmds(
            [
                (
                    "stageA_reaudit",
                    [
                        py,
                        "-u",
                        str(args.repo_dir / "exp010" / "scripts" / "reaudit_exp009_checkpoints.py"),
                        "--out-dir",
                        str(out_reaudit),
                        "--resume",
                    ],
                    logs_dir / "stageA_reaudit.log",
                )
            ],
            cwd=args.repo_dir,
            env=env,
        )
        status["stages"]["stageA"] = {
            "started_at": status["stages"]["stageA"]["started_at"],
            "finished_at": _now_iso(),
            "wall_s": round(time.time() - t0, 1),
            "rcs": rcs,
            "status": "done" if all(v == 0 for v in rcs.values()) else "failed",
        }
        _write_json(status_path, status)

    # Stage B: Stage 1 Phase 1A (medium 2.1M, 9 tasks x 3 seeds = 162 runs, parallel shards)
    status["current_stage"] = "stageB_stage1_phase1a_2m"
    status["stages"]["stageB"] = {"started_at": _now_iso(), "status": "running"}
    _write_json(status_path, status)
    t0 = time.time()
    jobs_b = [
        (
            f"phase1a_2m_shard{si}",
            [
                py,
                "-u",
                str(args.repo_dir / "exp010" / "scripts" / "run_stage1_analytic_twins.py"),
                "--phase",
                "phase1a_2m",
                "--out-dir",
                str(out_stage1),
                "--steps-2m",
                str(args.steps_2m),
                "--shard-idx",
                str(si),
                "--num-shards",
                str(args.num_shards),
                "--resume",
            ],
            logs_dir / f"stageB_2m_shard{si}.log",
        )
        for si in range(args.num_shards)
    ]
    rcs_b = _run_parallel_cmds(jobs_b, cwd=args.repo_dir, env=env)
    rcs_mb = _run_parallel_cmds(
        [
            (
                "merge_after_2m",
                [
                    py,
                    "-u",
                    str(args.repo_dir / "exp010" / "scripts" / "run_stage1_analytic_twins.py"),
                    "--out-dir",
                    str(out_stage1),
                    "--merge-only",
                ],
                logs_dir / "stageB_merge.log",
            )
        ],
        cwd=args.repo_dir,
        env=env,
    )
    status["stages"]["stageB"] = {
        "started_at": status["stages"]["stageB"]["started_at"],
        "finished_at": _now_iso(),
        "wall_s": round(time.time() - t0, 1),
        "rcs": {**rcs_b, **rcs_mb},
        "status": "done" if all(v == 0 for v in {**rcs_b, **rcs_mb}.values()) else "failed",
    }
    _write_json(status_path, status)

    # Stage C: Stage 1 Phase 1B (xl_30m 32.7M, 9 tasks x 5 seeds = 255 runs, parallel shards)
    if not args.skip_phase1b:
        status["current_stage"] = "stageC_stage1_phase1b_32m"
        status["stages"]["stageC"] = {"started_at": _now_iso(), "status": "running"}
        _write_json(status_path, status)
        t0 = time.time()
        jobs_c = [
            (
                f"phase1b_32m_shard{si}",
                [
                    py,
                    "-u",
                    str(args.repo_dir / "exp010" / "scripts" / "run_stage1_analytic_twins.py"),
                    "--phase",
                    "phase1b_32m",
                    "--out-dir",
                    str(out_stage1),
                    "--steps-32m",
                    str(args.steps_32m),
                    "--shard-idx",
                    str(si),
                    "--num-shards",
                    str(args.num_shards),
                    "--resume",
                ],
                logs_dir / f"stageC_32m_shard{si}.log",
            )
            for si in range(args.num_shards)
        ]
        rcs_c = _run_parallel_cmds(jobs_c, cwd=args.repo_dir, env=env)
        rcs_mc = _run_parallel_cmds(
            [
                (
                    "merge_after_32m",
                    [
                        py,
                        "-u",
                        str(args.repo_dir / "exp010" / "scripts" / "run_stage1_analytic_twins.py"),
                        "--out-dir",
                        str(out_stage1),
                        "--merge-only",
                    ],
                    logs_dir / "stageC_merge.log",
                )
            ],
            cwd=args.repo_dir,
            env=env,
        )
        status["stages"]["stageC"] = {
            "started_at": status["stages"]["stageC"]["started_at"],
            "finished_at": _now_iso(),
            "wall_s": round(time.time() - t0, 1),
            "rcs": {**rcs_c, **rcs_mc},
            "status": "done" if all(v == 0 for v in {**rcs_c, **rcs_mc}.values()) else "failed",
        }
        _write_json(status_path, status)

    status["current_stage"] = "completed"
    status["finished_at"] = _now_iso()
    status["wall_total_s"] = round(time.time() - t_all, 1)
    _write_json(status_path, status)
    print(f"PIPELINE COMPLETED in {status['wall_total_s']}s -> {status_path}", flush=True)


if __name__ == "__main__":
    main()
