"""Centralized Colab A100 Autonomous Campaign Orchestrator for Exp015 (`Phases 0 -> 4`).

Executes sequentially inside the Colab VM (`/content/opengen_exp015`):
  1. `phase0_env` (hardware, `bfloat16` sanity, split disjointness, 17-model contract gate)
  2. `phase0_smoke` (end-to-end training + checkpoint + closed-loop MuJoCo smoke test)
  3. Optional 1-vs-2 worker GPU+MuJoCo throughput micro-benchmark on A100 (per Section V rule:
     defaults strictly to 1 centralized GPU process unless 2 workers strictly improve wall-clock
     throughput by >= 1.25x with 0 errors/OOM and safe VRAM headroom)
  4. `phase1_screen` (all 17 models at `2M` on `reach` + `push`, selecting Top-3 novel strictly on `val_select`)
  5. `phase2_confirm` (Top-3 novel + top sync challenger + 3 references across `reach, push, grasp` x 3 seeds on `test_sealed`)
  6. `phase3_scale` (`2M -> 8M -> 32M` + demonstration sweep `110/220/440` on `test_sealed`)
  7. `phase4_falsify` (10 mechanistic counterfactual & extreme-stress interventions `F01..F10`)

Writes live `/content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm/evidence/campaign_status.json`
after EVERY unit and EVERY phase so `@auditor-g`, `@falsifier-h`, and `@coordinator` can monitor
and audit live from Google Drive without interrupting GPU execution.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import torch

from exp015 import A100_CU_PER_HOUR_ESTIMATE, DEFAULT_SEEDS, EXP015_VERSION
from exp015.models.registry import get_model_spec, list_registered_models
from exp015.runner import (
    DEFAULT_DRIVE_DIR,
    VALID_PHASES,
    _get_or_collect_demos,
    _has_mujoco,
    _load_phase_config,
    append_jsonl,
    atomic_write_json,
    get_git_commit,
    get_gpu_hardware_info,
    load_completed_unit_records,
    resolve_drive_dir,
    run_exp015_phase,
    sync_file_to_drive,
    utc_now_iso,
)

DEFAULT_CAMPAIGN_SEQUENCE: tuple[str, ...] = (
    "phase0_env",
    "phase0_smoke",
    "phase1_screen",
    "phase2_confirm",
    "phase3_scale",
    "phase4_falsify",
)


class CampaignStatusTracker:
    """Persists live `campaign_status.json` locally and synced to Google Drive after every unit & phase."""

    def __init__(
        self,
        ev_dir: Path,
        drive_root: Path | None,
        git_commit: str,
        gpu_info: dict[str, Any],
        planned_phases: list[str],
    ) -> None:
        self.ev_dir = ev_dir
        self.drive_root = drive_root
        self.local_status_path = ev_dir / "campaign_status.json"
        self.t0 = time.perf_counter()
        self.phase_t0 = self.t0

        self.state: dict[str, Any] = {
            "exp": "Exp015_A100_Architecture_Swarm",
            "version": EXP015_VERSION,
            "campaign_state": "initializing",
            "pid": os.getpid(),
            "git_commit": git_commit,
            "gpu": gpu_info,
            "started_at_utc": utc_now_iso(),
            "updated_at_utc": utc_now_iso(),
            "elapsed_campaign_wall_s": 0.0,
            "estimated_campaign_wall_cu": 0.0,
            "estimated_cu_rate_per_hour": A100_CU_PER_HOUR_ESTIMATE,
            "estimated_cu_note": "Estimated at ~13.08 CU/hour Colab A100 reference rate",
            "planned_phases": planned_phases,
            "current_phase": None,
            "phases_completed": [],
            "concurrency_benchmark": {"mode_selected": "single_process", "workers": 1, "benchmarked": False},
            "phase_progress": {},
            "cumulative_ledger_telemetry": {
                "completed_units_total": 0,
                "sum_unit_gpu_wall_s": 0.0,
                "sum_unit_estimated_cu": 0.0,
                "max_peak_vram_mib": 0.0,
            },
            "phase1_selection_preview": None,
            "phase_summaries": {},
            "last_error": None,
        }
        self.flush()

    def flush(self) -> None:
        elapsed = float(time.perf_counter() - self.t0)
        self.state["updated_at_utc"] = utc_now_iso()
        self.state["elapsed_campaign_wall_s"] = elapsed
        self.state["estimated_campaign_wall_cu"] = float((elapsed / 3600.0) * A100_CU_PER_HOUR_ESTIMATE)

        ledger_path = self.ev_dir / "ledger_exp015.jsonl"
        recs = load_completed_unit_records(ledger_path)
        if recs:
            self.state["cumulative_ledger_telemetry"] = {
                "completed_units_total": len(recs),
                "sum_unit_gpu_wall_s": float(sum(float(r.get("gpu_wall_time_s", 0.0)) for r in recs.values())),
                "sum_unit_estimated_cu": float(sum(float(r.get("estimated_cu", 0.0)) for r in recs.values())),
                "max_peak_vram_mib": float(max(float(r.get("peak_vram_mib", 0.0)) for r in recs.values())),
            }

        atomic_write_json(self.local_status_path, self.state)
        sync_file_to_drive(self.local_status_path, Path("evidence/campaign_status.json"), self.drive_root)

    def mark_phase_start(self, phase: str) -> None:
        self.phase_t0 = time.perf_counter()
        self.state["campaign_state"] = "running"
        self.state["current_phase"] = phase
        self.state["phase_progress"] = {
            "phase": phase,
            "phase_started_at_utc": utc_now_iso(),
            "completed_units_in_phase": 0,
            "total_planned_units_in_phase": None,
            "last_completed_unit_id": None,
            "eta_current_phase_min": None,
        }
        self.flush()

    def on_unit_complete(self, rec: dict[str, Any], done_in_phase: int, total_in_phase: int) -> None:
        phase_elapsed = max(1e-3, time.perf_counter() - self.phase_t0)
        rem_units = max(0, total_in_phase - done_in_phase)
        avg_s_per_unit = phase_elapsed / max(done_in_phase, 1)
        eta_min = round((rem_units * avg_s_per_unit) / 60.0, 2)

        s0_sr = None
        cl = rec.get("closed_loop_metrics", {})
        if isinstance(cl, dict) and "S0_nominal" in cl and isinstance(cl["S0_nominal"], dict):
            s0_sr = cl["S0_nominal"].get("sr_corrected")

        self.state["phase_progress"] = {
            "phase": self.state["current_phase"],
            "completed_units_in_phase": int(done_in_phase),
            "total_planned_units_in_phase": int(total_in_phase),
            "last_completed_unit_id": rec.get("unit_id"),
            "last_arch": rec.get("arch"),
            "last_task": rec.get("task"),
            "last_seed": rec.get("seed"),
            "last_unit_wall_s": round(float(rec.get("gpu_wall_time_s", 0.0)), 2),
            "last_unit_tokens_per_sec": round(float(rec.get("tokens_per_sec", 0.0)), 1),
            "last_unit_peak_vram_mib": round(float(rec.get("peak_vram_mib", 0.0)), 1),
            "last_unit_S0_sr_corrected": s0_sr,
            "phase_elapsed_min": round(phase_elapsed / 60.0, 2),
            "eta_current_phase_min": eta_min,
        }
        self.flush()

    def mark_phase_done(self, phase: str, summary: dict[str, Any]) -> None:
        if phase not in self.state["phases_completed"]:
            self.state["phases_completed"].append(phase)
        if phase == "phase1_screen" and "phase1_selection" in summary:
            sel = summary["phase1_selection"]
            self.state["phase1_selection_preview"] = {
                "selected_top_novel_candidates": sel.get("selected_top_novel_candidates", []),
                "top_synchronous_challenger": sel.get("top_synchronous_challenger"),
                "selection_split": sel.get("selection_split"),
                "test_sealed_used": sel.get("test_sealed_used"),
            }
        compact = {
            k: v
            for k, v in summary.items()
            if k not in ("contract_audit", "phase1_selection", "models", "interventions_spec")
        }
        self.state["phase_summaries"][phase] = compact
        self.flush()

    def mark_campaign_completed(self) -> None:
        self.state["campaign_state"] = "completed"
        self.state["current_phase"] = None
        self.flush()

    def mark_campaign_failed(self, err_msg: str) -> None:
        self.state["campaign_state"] = "failed"
        self.state["last_error"] = err_msg
        self.flush()


def benchmark_1_vs_2_workers_a100(
    repo_root: Path,
    work_dir: Path,
    ev_dir: Path,
    drive_root: Path | None,
    allow_synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Empirical 1-vs-2 worker GPU+MuJoCo throughput check in an isolated scratch folder.

    Per Section V governance rule: defaults strictly to 1 centralized training process unless
    2 concurrent workers achieve >= 1.25x wall-clock speedup with 0 errors and < 70% total VRAM.
    """
    bench_root = work_dir / "_concurrency_bench"
    bench_cfg_path = bench_root / "bench_cfg.json"
    bench_root.mkdir(parents=True, exist_ok=True)

    bench_cfg = {
        "phase": "phase0_smoke",
        "scale": "2M",
        "tasks": ["reach"],
        "seeds": [101],
        "train_split": "train",
        "val_split": "val_select",
        "closed_loop_eval_split": "val_select",
        "forbid_test_sealed": True,
        "n_train_eps": 8,
        "n_val_eps": 4,
        "n_eval_eps": 4,
        "windows_per_ep": 6,
        "dart_noise_std": 0.10,
        "epochs": 3,
        "batch_size": 32,
        "lr": 1.0e-3,
        "val_every_epochs": 3,
        "checkpoint_interval_s": 120.0,
        "use_bf16": True,
        "eval_conditions": ["S0_nominal"],
    }
    atomic_write_json(bench_cfg_path, bench_cfg)
    pair_models = ("Ref-MW-CTAttn", "Ref-Sync-ZOH-Grid")
    extra_flags = ["--allow-synthetic-smoke"] if (allow_synthetic_smoke and not _has_mujoco()) else []

    # Pre-warm shared demo cache in bench_root/work before timing 1 vs 2 workers
    warm_cmd = [
        sys.executable,
        "-m",
        "exp015.runner",
        "--phase",
        "phase0_smoke",
        "--repo-root",
        str(repo_root),
        "--work-dir",
        str(bench_root / "work_w1"),
        "--evidence-dir",
        str(bench_root / "ev_w1"),
        "--drive-dir",
        "",
        "--config",
        str(bench_cfg_path),
        "--models",
        pair_models[0],
        "--no-resume",
        *extra_flags,
    ]
    subprocess.run(warm_cmd, cwd=str(repo_root), check=True, capture_output=True, text=True)

    # Copy warmed demo_cache to work_w2 so both 1-worker and 2-worker start from warm demo cache
    demo_w1 = bench_root / "work_w1" / "demo_cache"
    demo_w2 = bench_root / "work_w2" / "demo_cache"
    if demo_w1.exists():
        import shutil

        if demo_w2.exists():
            shutil.rmtree(demo_w2)
        shutil.copytree(demo_w1, demo_w2)

    # 1. Measure single-process sequential execution of the 2 models
    t1_start = time.perf_counter()
    cmd_w1 = [
        sys.executable,
        "-m",
        "exp015.runner",
        "--phase",
        "phase0_smoke",
        "--repo-root",
        str(repo_root),
        "--work-dir",
        str(bench_root / "work_w1"),
        "--evidence-dir",
        str(bench_root / "ev_w1"),
        "--drive-dir",
        "",
        "--config",
        str(bench_cfg_path),
        "--models",
        *pair_models,
        "--no-resume",
        *extra_flags,
    ]
    r1 = subprocess.run(cmd_w1, cwd=str(repo_root), capture_output=True, text=True)
    w1_wall_s = float(time.perf_counter() - t1_start)
    w1_ok = r1.returncode == 0

    recs_w1 = load_completed_unit_records(bench_root / "ev_w1" / "ledger_exp015.jsonl")
    w1_peak_vram = max((float(r.get("peak_vram_mib", 0.0)) for r in recs_w1.values()), default=0.0)

    # 2. Measure 2-process concurrent execution of the exact same 2 models
    t2_start = time.perf_counter()
    procs: list[subprocess.Popen[str]] = []
    for idx, m_name in enumerate(pair_models):
        cmd_i = [
            sys.executable,
            "-m",
            "exp015.runner",
            "--phase",
            "phase0_smoke",
            "--repo-root",
            str(repo_root),
            "--work-dir",
            str(bench_root / "work_w2"),
            "--evidence-dir",
            str(bench_root / f"ev_w2_{idx}"),
            "--drive-dir",
            "",
            "--config",
            str(bench_cfg_path),
            "--models",
            m_name,
            "--no-resume",
            *extra_flags,
        ]
        procs.append(subprocess.Popen(cmd_i, cwd=str(repo_root), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    outs = [p.communicate() for p in procs]
    w2_wall_s = float(time.perf_counter() - t2_start)
    w2_ok = all(p.returncode == 0 for p in procs)
    del outs

    total_vram_mib = (
        float(torch.cuda.get_device_properties(0).total_memory / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )
    speedup = float(w1_wall_s / max(w2_wall_s, 1e-6)) if (w1_ok and w2_ok) else 0.0
    vram_safe = (not torch.cuda.is_available()) or (2.0 * w1_peak_vram < 0.70 * max(total_vram_mib, 1.0))

    recommend_two = bool(w1_ok and w2_ok and vram_safe and speedup >= 1.25)
    selected_workers = 2 if recommend_two else 1
    mode_selected = "two_worker_parallel_2M" if selected_workers == 2 else "single_process"
    result = {
        "benchmarked": True,
        "w1_ok": w1_ok,
        "w2_ok": w2_ok,
        "w1_wall_s_for_2_units": round(w1_wall_s, 3),
        "w2_wall_s_for_2_units": round(w2_wall_s, 3),
        "speedup_2_over_1": round(speedup, 3),
        "w1_peak_vram_mib": round(w1_peak_vram, 1),
        "total_gpu_vram_mib": round(total_vram_mib, 1),
        "vram_headroom_safe": vram_safe,
        "two_workers_faster_gt_1_25x": recommend_two,
        "mode_selected": mode_selected,
        "workers": selected_workers,
        "decision_reason": (
            f"Measured 1-worker={w1_wall_s:.2f}s vs 2-worker={w2_wall_s:.2f}s (speedup={speedup:.2f}x, "
            f"peak_vram={w1_peak_vram:.1f}/{total_vram_mib:.1f} MiB) -> selected {selected_workers} worker(s) "
            "(Phase 3 8M/32M scaling always runs single-process for uncontended VRAM/throughput curves)."
        ),
        "timestamp_utc": utc_now_iso(),
    }
    out_p = ev_dir / "worker_concurrency_benchmark.json"
    atomic_write_json(out_p, result)
    sync_file_to_drive(out_p, Path("evidence/worker_concurrency_benchmark.json"), drive_root)
    return result


def _run_phase_two_workers_race_free(
    phase: str,
    repo_root: Path,
    work_dir: Path,
    ev_dir: Path,
    drive_root: Path | None,
    drive_dir_str: str | None,
    tracker: CampaignStatusTracker,
    resume: bool,
    allow_synthetic_smoke: bool,
    device_str: str | None,
    n_workers: int = 2,
) -> dict[str, Any]:
    """Dispatch `phase1_screen` or `phase2_confirm` across `n_workers` concurrent unit workers without I/O races."""
    cfg_rel = "configs/phase1_screening.json" if phase == "phase1_screen" else "configs/phase2_confirm.json"
    cfg = _load_phase_config(cfg_rel, None)
    all_reg = list_registered_models(force_reload=True)

    if phase == "phase1_screen":
        target_models = all_reg
    else:
        sel_path = ev_dir / "phase1_selection.json"
        selected_novel: list[str] = []
        top_sync: str | None = None
        if sel_path.exists():
            sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
            selected_novel = list(sel_data.get("selected_top_novel_candidates", []))
            top_sync = sel_data.get("top_synchronous_challenger")
        always_inc = [m for m in cfg.get("always_include_models", []) if m in all_reg]
        ordered: list[str] = []
        for m in selected_novel + ([top_sync] if top_sync and top_sync in all_reg else []) + always_inc:
            if m not in ordered:
                ordered.append(m)
        target_models = ordered if ordered else all_reg

    tasks = list(cfg["tasks"])
    seeds = [int(s) for s in cfg.get("seeds", list(DEFAULT_SEEDS))]
    n_tr = int(cfg["n_train_eps"])
    n_va = int(cfg["n_val_eps"])
    dart_std = float(cfg.get("dart_noise_std", 0.14))

    # Pre-warm demo cache in parent process so workers never race on demo_cache creation
    demo_cache: dict[tuple[str, str, int, float], list[dict[str, Any]]] = {}
    for task in tasks:
        _get_or_collect_demos(
            demo_cache, work_dir, task, str(cfg.get("train_split", "train")), n_tr, dart_std, allow_synthetic_smoke
        )
        _get_or_collect_demos(
            demo_cache, work_dir, task, str(cfg.get("val_split", "val_select")), n_va, 0.0, allow_synthetic_smoke
        )
    del demo_cache

    ledger_path = ev_dir / "ledger_exp015.jsonl"
    completed_map = load_completed_unit_records(ledger_path) if resume else {}

    unit_jobs: list[tuple[str, str, int, str]] = []
    for task in tasks:
        for seed in seeds:
            for arch in target_models:
                if cfg.get("scale", "2M") != "2M" and get_model_spec(arch).get("low_param_reference", False):
                    continue
                uid = f"{phase}__{task}__{arch}__2M__s{seed}"
                unit_jobs.append((uid, task, seed, arch))

    total_units = len(unit_jobs)
    done_count = 0
    pending_jobs: list[tuple[str, str, int, str]] = []
    for job in unit_jobs:
        uid = job[0]
        if resume and uid in completed_map:
            done_count += 1
            tracker.on_unit_complete(completed_map[uid], done_count, total_units)
        else:
            pending_jobs.append(job)

    worker_ev_root = work_dir / "_worker_ev" / phase
    worker_ev_root.mkdir(parents=True, exist_ok=True)
    active: list[tuple[tuple[str, str, int, str], subprocess.Popen[str], Path]] = []
    job_idx = 0
    worker_env = os.environ.copy()
    worker_env["OMP_NUM_THREADS"] = "2"
    worker_env["MKL_NUM_THREADS"] = "2"
    worker_env["PYTHONPATH"] = str(repo_root)

    while job_idx < len(pending_jobs) or active:
        while len(active) < n_workers and job_idx < len(pending_jobs):
            job = pending_jobs[job_idx]
            job_idx += 1
            uid, task, seed, arch = job
            iso_ev = worker_ev_root / uid
            iso_ev.mkdir(parents=True, exist_ok=True)
            if phase == "phase2_confirm" and (ev_dir / "phase1_selection.json").exists():
                atomic_write_json(
                    iso_ev / "phase1_selection.json",
                    json.loads((ev_dir / "phase1_selection.json").read_text(encoding="utf-8")),
                )
            cmd = [
                sys.executable,
                "-m",
                "exp015.runner",
                "--phase",
                phase,
                "--repo-root",
                str(repo_root),
                "--work-dir",
                str(work_dir),
                "--evidence-dir",
                str(iso_ev),
                "--drive-dir",
                "",
                "--models",
                arch,
                "--tasks",
                task,
                "--seeds",
                str(seed),
            ]
            if device_str:
                cmd.extend(["--device", device_str])
            if not resume:
                cmd.append("--no-resume")
            if allow_synthetic_smoke:
                cmd.append("--allow-synthetic-smoke")
            print(f"[Exp015 {n_workers}w {phase}] Launching {uid} ({job_idx}/{len(pending_jobs)} pending)...", flush=True)
            proc = subprocess.Popen(
                cmd,
                cwd=str(repo_root),
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            active.append((job, proc, iso_ev))

        time.sleep(0.5)
        still_running: list[tuple[tuple[str, str, int, str], subprocess.Popen[str], Path]] = []
        for job, proc, iso_ev in active:
            ret = proc.poll()
            if ret is None:
                still_running.append((job, proc, iso_ev))
                continue
            out_s, err_s = proc.communicate()
            uid = job[0]
            if ret != 0:
                raise RuntimeError(f"Worker failed on {uid} (exit={ret}):\nSTDOUT:\n{out_s}\nSTDERR:\n{err_s}")
            iso_recs = load_completed_unit_records(iso_ev / "ledger_exp015.jsonl")
            if uid not in iso_recs:
                raise RuntimeError(f"Worker exited 0 on {uid} without writing completed ledger record")
            rec = iso_recs[uid]
            rec["concurrent_workers"] = n_workers
            append_jsonl(ledger_path, rec)
            sync_file_to_drive(ledger_path, Path("evidence") / ledger_path.name, drive_root)
            best_rel = rec.get("best_checkpoint_relpath")
            if best_rel:
                sync_file_to_drive(work_dir / best_rel, Path(best_rel), drive_root)
            done_count += 1
            tracker.on_unit_complete(rec, done_count, total_units)
            s0 = rec.get("closed_loop_metrics", {}).get("S0_nominal", {}).get("sr_corrected", -1.0)
            print(
                f"[Exp015 {n_workers}w {phase}] DONE {uid} ({done_count}/{total_units}, "
                f"S0={s0*100:.1f}%, wall={rec.get('gpu_wall_time_s', 0):.1f}s)",
                flush=True,
            )
        active = still_running

    # Finalize phase summary & Phase 1 selection cleanly from the completed master ledger
    return run_exp015_phase(
        phase=phase,
        repo_root=repo_root,
        work_dir=work_dir,
        ev_dir=ev_dir,
        drive_dir_str=drive_dir_str,
        resume=True,
        allow_synthetic_smoke=allow_synthetic_smoke,
        device_str=device_str,
    )


def run_colab_campaign(
    repo_root: Path,
    work_dir: Path,
    ev_dir: Path,
    drive_dir_str: str | None = DEFAULT_DRIVE_DIR,
    phases: list[str] | None = None,
    smoke_models: list[str] | None = None,
    run_worker_benchmark: bool = True,
    max_workers: int | None = None,
    resume: bool = True,
    allow_synthetic_smoke: bool = False,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Execute the full Exp015 Colab A100 campaign sequentially with live Google Drive telemetry."""
    planned = list(phases) if phases else list(DEFAULT_CAMPAIGN_SEQUENCE)
    for ph in planned:
        if ph not in VALID_PHASES:
            raise ValueError(f"Invalid phase {ph!r} in campaign; expected subset of {VALID_PHASES}")

    work_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    drive_root = resolve_drive_dir(drive_dir_str)
    git_commit = get_git_commit(repo_root)
    gpu_info = get_gpu_hardware_info()

    tracker = CampaignStatusTracker(
        ev_dir=ev_dir,
        drive_root=drive_root,
        git_commit=git_commit,
        gpu_info=gpu_info,
        planned_phases=planned,
    )
    active_workers = int(max_workers) if max_workers in (1, 2, 3, 4) else 1
    if active_workers >= 2:
        tracker.state["concurrency_benchmark"] = {
            "mode_selected": f"{active_workers}_worker_parallel_2M_user_authorized",
            "workers": active_workers,
            "benchmarked": False,
        }
        tracker.flush()

    try:
        for ph in planned:
            tracker.mark_phase_start(ph)
            if active_workers >= 2 and ph in ("phase1_screen", "phase2_confirm"):
                summary = _run_phase_two_workers_race_free(
                    phase=ph,
                    repo_root=repo_root,
                    work_dir=work_dir,
                    ev_dir=ev_dir,
                    drive_root=drive_root,
                    drive_dir_str=drive_dir_str,
                    tracker=tracker,
                    resume=resume,
                    allow_synthetic_smoke=allow_synthetic_smoke,
                    device_str=device_str,
                    n_workers=active_workers,
                )
            else:
                models_ov = (
                    (smoke_models or ["Ref-MW-CTAttn", "Ref-Sync-ZOH-Grid", "Sync-ZOH-Age"])
                    if ph == "phase0_smoke"
                    else None
                )
                summary = run_exp015_phase(
                    phase=ph,
                    repo_root=repo_root,
                    work_dir=work_dir,
                    ev_dir=ev_dir,
                    drive_dir_str=drive_dir_str,
                    models_override=models_ov,
                    resume=resume,
                    allow_synthetic_smoke=allow_synthetic_smoke,
                    device_str=device_str,
                    on_unit_complete=tracker.on_unit_complete,
                )
            tracker.mark_phase_done(ph, summary)

            if ph == "phase0_smoke" and run_worker_benchmark and max_workers is None:
                bench_res = benchmark_1_vs_2_workers_a100(
                    repo_root=repo_root,
                    work_dir=work_dir,
                    ev_dir=ev_dir,
                    drive_root=drive_root,
                    allow_synthetic_smoke=allow_synthetic_smoke,
                )
                tracker.state["concurrency_benchmark"] = bench_res
                active_workers = int(bench_res["workers"])
                tracker.flush()

        tracker.mark_campaign_completed()
        return tracker.state
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        tracker.mark_campaign_failed(err_str)
        raise


def build_campaign_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp015 Centralized Colab A100 Campaign Driver (Phases 0-4)")
    parser.add_argument("--drive-dir", type=str, default=DEFAULT_DRIVE_DIR)
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--work-dir", type=str, default="/content/opengen_exp015/work")
    parser.add_argument("--evidence-dir", type=str, default="/content/opengen_exp015/exp015/evidence")
    parser.add_argument("--phases", nargs="+", choices=list(VALID_PHASES), default=list(DEFAULT_CAMPAIGN_SEQUENCE))
    parser.add_argument("--smoke-models", nargs="+", type=str, default=None)
    parser.add_argument("--skip-worker-benchmark", action="store_true")
    parser.add_argument("--max-workers", type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-synthetic-smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_campaign_parser().parse_args(argv)
    return run_colab_campaign(
        repo_root=Path(args.repo_root).resolve(),
        work_dir=Path(args.work_dir).resolve(),
        ev_dir=Path(args.evidence_dir).resolve(),
        drive_dir_str=args.drive_dir,
        phases=list(args.phases),
        smoke_models=args.smoke_models,
        run_worker_benchmark=not args.skip_worker_benchmark,
        max_workers=args.max_workers,
        resume=not args.no_resume,
        allow_synthetic_smoke=args.allow_synthetic_smoke,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
