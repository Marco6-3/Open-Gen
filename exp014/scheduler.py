"""Standalone Fault-Tolerant A6000 Background Queue Scheduler & Morning Digest Generator for Exp014.

Directory contract on remote Windows A6000 (`C:/opengen_exp014`):
  source/       Deployed repository snapshot
  configs/      Stage & campaign JSON configs
  queue/        Pending/running/completed/quarantined job JSON descriptors
  checkpoints/  Mid-training rotating & best model checkpoints (`ckpt_latest_a/b.pt`, `ckpt_best.pt`)
  evidence/     Append-only JSONL ledgers and phase summary JSONs
  logs/         Per-job and daemon stdout/stderr logs
  reports/      Auto-generated `MORNING_DIGEST_EXP014.md` after every completed phase
  heartbeat/    `daemon_heartbeat.json` updated every 30s with VRAM, disk free GB, and step progress
  work/         Scratch / intermediate cache

Fault-tolerance rules:
  1. Completely detached from SSH / local laptop power state (launched via Windows Task Scheduler
     `schtasks` or WMI `Win32_Process.Create` outside `sshd.exe` job object).
  2. Polls free disk space (`>= 10 GB` required to start new jobs).
  3. Checks GPU politeness: if external processes occupy `> 12,000 MiB` VRAM, waits cleanly in queue
     without killing foreign processes.
  4. Enforces stage gates: if `Exp014-0` causality gate fails, pauses all downstream jobs.
  5. Retries transient failures up to `max_retries=2` (resuming seamlessly from `ckpt_latest_a/b.pt`
     and `ledger_exp014_*.jsonl`), quarantining persistently failing jobs so healthy jobs continue.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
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

import torch

from exp011_mve.runner import atomic_write_json, get_gpu_info
from exp014 import DEFAULT_SEEDS, EXP014_VERSION
from exp014.exp014_0_audit import run_exp014_0_audit
from exp014.exp014_a_kinematics import run_exp014_a_kinematics
from exp014.exp014_b_decoupled import run_exp014_b_decoupled
from exp014.exp014_c_sync_challenge import run_exp014_c_sync_challenge

REQUIRED_SUBDIRS = (
    "source",
    "configs",
    "queue",
    "checkpoints",
    "evidence",
    "logs",
    "reports",
    "heartbeat",
    "work",
)


def ensure_exp014_dirs(root_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {"root": root_dir}
    root_dir.mkdir(parents=True, exist_ok=True)
    for sub in REQUIRED_SUBDIRS:
        p = root_dir / sub
        p.mkdir(parents=True, exist_ok=True)
        paths[sub] = p
    return paths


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


def query_nvidia_smi_live() -> dict[str, Any]:
    try:
        out = (
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
            .splitlines()[0]
        )
        parts = [float(x.strip()) for x in out.split(",")]
        return {
            "vram_used_mib": parts[0],
            "vram_total_mib": parts[1],
            "gpu_util_pct": parts[2],
            "gpu_temp_c": parts[3],
        }
    except Exception:
        return {"vram_used_mib": 0.0, "vram_total_mib": 0.0, "gpu_util_pct": 0.0, "gpu_temp_c": 0.0}


def get_free_disk_gb(path: Path) -> float:
    usage = shutil.disk_usage(str(path))
    return float(usage.free) / (1024.0**3)


def write_heartbeat(paths: dict[str, Path], state: str, active_job: str | None, progress: dict[str, Any] | None = None) -> None:
    hb = {
        "timestamp_iso": dt.datetime.now().isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "version": EXP014_VERSION,
        "daemon_state": state,
        "active_job": active_job,
        "progress": progress or {},
        "free_disk_gb": round(get_free_disk_gb(paths["root"]), 2),
        "gpu_live": query_nvidia_smi_live(),
    }
    atomic_write_json(paths["heartbeat"] / "daemon_heartbeat.json", hb)


def generate_morning_digest(paths: dict[str, Path]) -> Path:
    """Render a concise Markdown morning digest summarizing all completed Exp014 phases so far."""
    ev = paths["evidence"]
    lines: list[str] = [
        "# Exp014 自动进度与清晨摘要 (Morning Digest)",
        "",
        f"- **更新时间**: `{dt.datetime.now().isoformat(timespec='seconds')}`",
        f"- **磁盘剩余空间**: `{get_free_disk_gb(paths['root']):.2f} GB`",
        "",
    ]

    # Queue overview
    q_files = sorted(paths["queue"].glob("*.json"))
    if q_files:
        lines.extend(["## 队列任务状态", "", "| 任务 ID | 阶段 | 状态 | 尝试次数 | 耗时 (min) |", "|---|---|---|---|---|"])
        for qf in q_files:
            jd = json.loads(qf.read_text(encoding="utf-8"))
            lines.append(
                f"| `{jd.get('job_id')}` | `{jd.get('phase')}` | **{jd.get('status')}** | "
                f"`{jd.get('attempts', 0)}` | `{jd.get('wall_min', 0.0):.2f}` |"
            )
        lines.append("")

    # Exp014-0 Digest
    s0_path = ev / "summary_exp014_0.json"
    if s0_path.exists():
        s0 = json.loads(s0_path.read_text(encoding="utf-8"))
        ca = s0.get("causality_audit", {})
        ha = s0.get("hash_audit", {})
        rep = s0.get("legacy_reproducibility", {})
        lines.extend(
            [
                "## 一、Exp014-0 可信度、因果门禁与 60 权重双口径复测",
                "",
                f"- **权重 SHA-256 核验**: `{ha.get('n_matched', 0)}/{ha.get('n_expected', 0)}` (`verified={ha.get('verified')}`)",
                f"- **9 项因果与数值卫生门禁**: `gate_passed={ca.get('gate_passed')}` (`no_future_leakage={ca.get('no_future_leakage')}`)",
                f"- **原版 `SR_legacy` 复现最大误差**: `{rep.get('max_abs_diff_vs_exp013_ledger', 0.0):.2e}`",
                "",
                "| 任务 | 架构 | C0 `SR_legacy` (30ms) | C0 `SR_corrected` (300ms) | 差值 (300ms - 30ms) | C4 `SR_corrected` |",
                "|---|---|---|---|---|---|",
            ]
        )
        for task, td in s0.get("tasks", {}).items():
            ora_l = td.get("oracle", {}).get("legacy_exp013_eval", {})
            if ora_l:
                lines.append(
                    f"| `{task}` | `Oracle-FullState` | `{ora_l.get('sr_legacy', 0)*100:.1f}%` | "
                    f"`{ora_l.get('sr_corrected', 0)*100:.1f}%` | "
                    f"`{ora_l.get('sr_delta_corrected_minus_legacy', 0)*100:+.1f}%` | — |"
                )
            for arch, ad in td.get("by_arch", {}).items():
                c0 = ad.get("legacy_c0_c5", {}).get("C0_train_freq", {})
                c4 = ad.get("legacy_c0_c5", {}).get("C4_unseen_delay_ooo", {})
                if c0:
                    lines.append(
                        f"| `{task}` | `{arch}` | `{c0.get('sr_legacy_mean', 0)*100:.1f}%` | "
                        f"`{c0.get('sr_corrected_mean', 0)*100:.1f}%` | "
                        f"`{c0.get('delta_corrected_minus_legacy_mean', 0)*100:+.1f}%` | "
                        f"`{c4.get('sr_corrected_mean', 0)*100:.1f}%` |"
                    )
        lines.append("")

    # Exp014-A Digest
    sa_path = ev / "summary_exp014_a.json"
    if sa_path.exists():
        sa = json.loads(sa_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "## 二、Exp014-A 运动学瓶颈拆解 (`A1 -> A5`)",
                "",
                f"- **自动诊断结论**: `{sa.get('mw_ctattn_automated_diagnosis')}`",
                "",
                "| 架构 | `A1_fk` NRMSE | `A2_delta` NRMSE | `A3_0ms_IK` NRMSE | `A5` 单步动作 NRMSE | `A5` 300ms 闭环 SR | `A5` 扰动恢复 SR |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        sub = sa.get("subtasks_A1_A3", {})
        a5 = sa.get("A5_and_A4_async", {})
        for key, vd in a5.items():
            arch_base = key.split("__")[0]
            r1 = sub.get("A1_fk", {}).get(arch_base, {}).get("nrmse_mean", -1.0)
            r2 = sub.get("A2_spatial_delta", {}).get(arch_base, {}).get("nrmse_mean", -1.0)
            r3 = sub.get("A3_cross_modal_ik", {}).get(arch_base, {}).get("nrmse_mean", -1.0)
            lines.append(
                f"| `{key}` | `{r1:.4f}` | `{r2:.4f}` | `{r3:.4f}` | "
                f"`{vd.get('L1_1step_nrmse_mean', 0):.4f}` | "
                f"`{vd.get('L4_full_cl_sr_corrected_mean', 0)*100:.1f}%` | "
                f"`{vd.get('L5_perturbed_sr_corrected_mean', 0)*100:.1f}%` |"
            )
        lines.append("")

    # Exp014-B Digest
    sb_path = ev / "summary_exp014_b.json"
    if sb_path.exists():
        sb = json.loads(sb_path.read_text(encoding="utf-8"))
        lines.extend(["## 三、Exp014-B 状态估计与控制解耦 (`B1–B4`)", ""])
        for task, groups in sb.get("tasks", {}).items():
            lines.extend(
                [
                    f"### `{task}`",
                    "",
                    "| 范式 :: 架构 | `S0` 300ms SR | `S4` (180ms纯延迟) SR | 未见条件平均 SR | 25D 状态估计 NRMSE (`S4`) |",
                    "|---|---|---|---|---|",
                ]
            )
            for gk, gd in groups.items():
                bc = gd.get("by_condition", {})
                s0_sr = bc.get("S0_nominal", {}).get("sr_corrected_mean", 0.0)
                s4_sr = bc.get("S4_vision_fixed_delay_180ms", {}).get("sr_corrected_mean", 0.0)
                s4_est = bc.get("S4_vision_fixed_delay_180ms", {}).get("state_25d_nrmse_mean", -1.0)
                est_str = f"`{s4_est:.4f}`" if s4_est >= 0 else "—"
                lines.append(
                    f"| `{gk}` | `{s0_sr*100:.1f}%` | `{s4_sr*100:.1f}%` | "
                    f"`{gd.get('unseen_sr_corrected_mean', 0)*100:.1f}%` | {est_str} |"
                )
            lines.append("")

    # Exp014-C Digest
    sc_path = ev / "summary_exp014_c.json"
    if sc_path.exists():
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        lines.extend(["## 四、Exp014-C 时间感知强同步基线挑战 (`S0–S11` & `10–400ms` 纯延迟扫描)", ""])
        for task, groups in sc.get("tasks", {}).items():
            lines.extend(
                [
                    f"### `{task}`",
                    "",
                    "| 控制方式 :: 架构 | `S0` SR | `S1..S11` 未见平均 SR | `10..400ms` 延迟曲线均值 SR | 纯乱序效应 (`S7 - S5`) |",
                    "|---|---|---|---|---|",
                ]
            )
            for gk, gd in groups.items():
                s0_sr = gd.get("stress_S0_S11", {}).get("S0_nominal", {}).get("sr_corrected_mean", 0.0)
                lines.append(
                    f"| `{gk}` | `{s0_sr*100:.1f}%` | `{gd.get('unseen_S1_S11_sr_mean', 0)*100:.1f}%` | "
                    f"`{gd.get('delay_sweep_mean_sr', 0)*100:.1f}%` | "
                    f"`{gd.get('pure_ooo_S7_minus_S5_sr_mean', 0)*100:+.1f}%` |"
                )
            lines.append("")

    report_path = paths["reports"] / "MORNING_DIGEST_EXP014.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _check_upstream_gates(job: dict[str, Any], evidence_dir: Path) -> tuple[bool, str]:
    """Verify upstream stage gates before launching dependent phases."""
    requires_gate = job.get("requires_exp014_0_gate", False)
    if requires_gate:
        s0_path = evidence_dir / "summary_exp014_0.json"
        if not s0_path.exists():
            return False, "Missing upstream summary_exp014_0.json"
        s0 = json.loads(s0_path.read_text(encoding="utf-8"))
        if not s0.get("causality_audit", {}).get("gate_passed", False):
            return False, "Exp014-0 causality gate did not pass!"

    if job.get("phase") == "exp014_c":
        for req_file in ("summary_exp014_a.json", "summary_exp014_b.json"):
            rp = evidence_dir / req_file
            if not rp.exists():
                return False, f"Missing upstream {req_file} for Exp014-C stage gate"
            rd = json.loads(rp.read_text(encoding="utf-8"))
            if rd.get("status") != "completed":
                return False, f"Upstream {req_file} status is {rd.get('status')}"
    return True, "ok"


def execute_job(job: dict[str, Any], paths: dict[str, Path], repo_root: Path, exp013_work_dir: Path) -> dict[str, Any]:
    phase = job["phase"]
    mode = job.get("mode", "full")
    seeds = tuple(int(s) for s in job.get("seeds", list(DEFAULT_SEEDS)))
    resume = bool(job.get("resume", True))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    git_commit = get_git_commit(repo_root)

    def _hb(prog: dict[str, Any]) -> None:
        write_heartbeat(paths, state="running_job", active_job=job["job_id"], progress=prog)

    if phase == "disconnect_smoke":
        # Dedicated 15-minute multi-epoch disconnect verification smoke job writing continuous step heartbeats
        duration_min = float(job.get("target_duration_min", 6.0))
        t_start = time.perf_counter()
        step_idx = 0
        smoke_res = run_exp014_a_kinematics(
            work_dir=paths["work"] / "disconnect_smoke",
            evidence_dir=paths["evidence"] / "disconnect_smoke",
            device=device,
            git_commit=git_commit,
            seeds=(101,),
            mode="smoke",
            resume=False,
            heartbeat_cb=_hb,
        )
        # Keep exercising real GPU mini-batches + checkpoint rotation until `target_duration_min` elapses
        from exp011_mve.runner import atomic_save_torch
        from exp014.models import build_exp014_model, forward_exp014_model
        from exp014.sensor_sim import SENSOR_DIM

        probe_m = build_exp014_model("MW-CTAttn", d_in=SENSOR_DIM, d_out=29).to(device).train()
        opt = torch.optim.AdamW(probe_m.parameters(), lr=1e-3)
        while (time.perf_counter() - t_start) < (duration_min * 60.0):
            batch = {
                "times": torch.linspace(0.0, 0.58, 64, device=device).unsqueeze(0).expand(32, -1),
                "arrival_times": torch.linspace(0.01, 0.59, 64, device=device).unsqueeze(0).expand(32, -1),
                "vals": torch.randn(32, 64, SENSOR_DIM, device=device),
                "source_ids": (torch.arange(64, device=device) % 3).unsqueeze(0).expand(32, -1),
                "weights": torch.full((32, 64), 0.01, device=device),
                "valid_mask": torch.ones((32, 64), dtype=torch.bool, device=device),
                "q_times": torch.full((32, 1), 0.60, device=device),
            }
            opt.zero_grad(set_to_none=True)
            p, _, _ = forward_exp014_model(probe_m, batch)
            loss = p.pow(2).mean()
            loss.backward()
            opt.step()
            step_idx += 1
            if step_idx % 40 == 0:
                elapsed_s = time.perf_counter() - t_start
                atomic_save_torch(
                    paths["work"] / "disconnect_smoke" / "probe_latest.pt",
                    {"step": step_idx, "elapsed_s": elapsed_s, "model": probe_m.state_dict()},
                )
                _hb({"disconnect_probe_step": step_idx, "elapsed_s": round(elapsed_s, 1)})
                print(f"[DisconnectSmoke] step={step_idx}, elapsed={elapsed_s:.1f}s", flush=True)
            time.sleep(0.05)
        return {"smoke_a": smoke_res["status"], "probe_steps": step_idx}

    if phase == "exp014_0":
        return run_exp014_0_audit(
            repo_root=repo_root,
            exp013_work_dir=exp013_work_dir,
            evidence_dir=paths["evidence"],
            device=device,
            mode=mode,
            resume=resume,
        )
    if phase == "exp014_a":
        return run_exp014_a_kinematics(
            work_dir=paths["checkpoints"],
            evidence_dir=paths["evidence"],
            device=device,
            git_commit=git_commit,
            seeds=seeds,
            mode=mode,
            resume=resume,
            heartbeat_cb=_hb,
        )
    if phase == "exp014_b":
        tasks = tuple(job.get("tasks", ["reach", "push", "grasp"]))
        return run_exp014_b_decoupled(
            work_dir=paths["checkpoints"],
            evidence_dir=paths["evidence"],
            device=device,
            git_commit=git_commit,
            seeds=seeds,
            tasks=tasks,
            mode=mode,
            resume=resume,
            heartbeat_cb=_hb,
        )
    if phase == "exp014_c":
        tasks = tuple(job.get("tasks", ["reach", "push"]))
        return run_exp014_c_sync_challenge(
            work_dir=paths["checkpoints"],
            evidence_dir=paths["evidence"],
            device=device,
            git_commit=git_commit,
            seeds=seeds,
            tasks=tasks,
            mode=mode,
            resume=resume,
            heartbeat_cb=_hb,
        )
    raise ValueError(f"Unknown job phase: {phase}")


def enqueue_job(
    root_dir: Path,
    job_id: str,
    phase: str,
    mode: str = "full",
    requires_exp014_0_gate: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    paths = ensure_exp014_dirs(root_dir)
    job_path = paths["queue"] / f"{job_id}.json"
    payload: dict[str, Any] = {
        "job_id": job_id,
        "phase": phase,
        "mode": mode,
        "status": "pending",
        "attempts": 0,
        "max_retries": 2,
        "requires_exp014_0_gate": requires_exp014_0_gate,
        "created_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    if extra:
        payload.update(extra)
    atomic_write_json(job_path, payload)
    return job_path


def run_daemon_loop(
    root_dir: Path,
    repo_root: Path,
    exp013_work_dir: Path,
    exit_when_empty: bool = True,
    min_free_disk_gb: float = 10.0,
) -> None:
    """Process queued Exp014 jobs sequentially with disk, VRAM, stage-gate, and retry safeguards."""
    paths = ensure_exp014_dirs(root_dir)
    gpu_info = get_gpu_info()
    print(f"[Exp014 Scheduler] Started PID={os.getpid()} on {gpu_info}", flush=True)
    write_heartbeat(paths, state="starting", active_job=None)

    while True:
        q_files = sorted(paths["queue"].glob("*.json"))
        next_qf: Path | None = None
        next_job: dict[str, Any] | None = None

        for qf in q_files:
            jd = json.loads(qf.read_text(encoding="utf-8"))
            if jd.get("status") in ("pending", "retry_wait", "running"):
                # Note: a job left in `running` when daemon starts is an interrupted job -> auto-recover!
                next_qf = qf
                next_job = jd
                break

        if next_qf is None or next_job is None:
            generate_morning_digest(paths)
            write_heartbeat(paths, state="idle_queue_complete", active_job=None)
            if exit_when_empty:
                print("[Exp014 Scheduler] All queued jobs finished. Releasing GPU cleanly.", flush=True)
                break
            time.sleep(15.0)
            continue

        # 1. Disk space guard
        free_gb = get_free_disk_gb(paths["root"])
        if free_gb < min_free_disk_gb:
            msg = f"Free disk {free_gb:.2f} GB < {min_free_disk_gb} GB; pausing queue to protect existing results."
            print(f"[Exp014 Scheduler] {msg}", flush=True)
            write_heartbeat(paths, state="paused_low_disk", active_job=next_job["job_id"], progress={"reason": msg})
            break

        # 2. Polite foreign GPU occupancy check
        live = query_nvidia_smi_live()
        if live["vram_used_mib"] > 12000.0:
            print(
                f"[Exp014 Scheduler] External GPU usage {live['vram_used_mib']:.0f} MiB > 12000 MiB; waiting 60s...",
                flush=True,
            )
            write_heartbeat(paths, state="waiting_for_gpu", active_job=next_job["job_id"])
            time.sleep(60.0)
            continue

        # 3. Upstream stage-gate verification
        gate_ok, gate_reason = _check_upstream_gates(next_job, paths["evidence"])
        if not gate_ok:
            next_job["status"] = "blocked_by_stage_gate"
            next_job["block_reason"] = gate_reason
            atomic_write_json(next_qf, next_job)
            print(f"[Exp014 Scheduler] Blocked {next_job['job_id']}: {gate_reason}", flush=True)
            continue

        # 4. Execute job with automatic retry & checkpoint recovery
        next_job["status"] = "running"
        next_job["attempts"] = int(next_job.get("attempts", 0)) + 1
        next_job["started_at"] = dt.datetime.now().isoformat(timespec="seconds")
        atomic_write_json(next_qf, next_job)
        write_heartbeat(paths, state="running_job", active_job=next_job["job_id"])

        t_j0 = time.perf_counter()
        try:
            print(
                f"\n=== [Exp014 Scheduler] Launching {next_job['job_id']} "
                f"(phase={next_job['phase']}, attempt={next_job['attempts']}) ===",
                flush=True,
            )
            execute_job(next_job, paths, repo_root=repo_root, exp013_work_dir=exp013_work_dir)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            next_job["status"] = "completed"
            next_job["wall_min"] = round((time.perf_counter() - t_j0) / 60.0, 3)
            next_job["finished_at"] = dt.datetime.now().isoformat(timespec="seconds")
            atomic_write_json(next_qf, next_job)
            generate_morning_digest(paths)
            print(f"=== [Exp014 Scheduler] Completed {next_job['job_id']} in {next_job['wall_min']:.2f} min ===", flush=True)

        except Exception as exc:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            tb = traceback.format_exc()
            err_log = paths["logs"] / f"{next_job['job_id']}_attempt{next_job['attempts']}_error.log"
            err_log.write_text(tb, encoding="utf-8")
            print(f"[Exp014 Scheduler] Error in {next_job['job_id']}: {exc}\n{tb}", flush=True)

            max_retries = int(next_job.get("max_retries", 2))
            if "Causality Gate FAILED" in str(exc):
                next_job["status"] = "halted_causality_gate"
                next_job["last_error"] = str(exc)
                atomic_write_json(next_qf, next_job)
                write_heartbeat(paths, state="halted_causality_gate", active_job=next_job["job_id"])
                break
            elif next_job["attempts"] <= max_retries:
                next_job["status"] = "retry_wait"
                next_job["last_error"] = str(exc)
                atomic_write_json(next_qf, next_job)
                time.sleep(5.0)
            else:
                next_job["status"] = "quarantined_failed"
                next_job["last_error"] = str(exc)
                atomic_write_json(next_qf, next_job)
                generate_morning_digest(paths)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp014 Standalone Fault-Tolerant A6000 Queue Scheduler")
    parser.add_argument("--root-dir", type=str, default="C:/opengen_exp014")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--exp013-work-dir", type=str, default="C:/opengen_exp013/work_full")
    parser.add_argument(
        "--action",
        type=str,
        choices=["daemon", "enqueue_smoke_disconnect", "enqueue_wave1_overnight", "smoke_all_local", "digest"],
        default="daemon",
    )
    parser.add_argument("--smoke-duration-min", type=float, default=7.0)
    parser.add_argument("--keep-alive", action="store_true")
    args = parser.parse_args()

    root_dir = Path(args.root_dir).resolve()
    repo_root = Path(args.repo_root).resolve()
    exp013_work_dir = Path(args.exp013_work_dir).resolve()
    paths = ensure_exp014_dirs(root_dir)

    if args.action == "digest":
        p = generate_morning_digest(paths)
        print(f"Wrote digest: {p}")
        return

    if args.action == "enqueue_smoke_disconnect":
        enqueue_job(
            root_dir=root_dir,
            job_id="00_disconnect_smoke",
            phase="disconnect_smoke",
            mode="smoke",
            requires_exp014_0_gate=False,
            extra={"target_duration_min": args.smoke_duration_min},
        )
        enqueue_job(
            root_dir=root_dir,
            job_id="01_exp014_0_audit",
            phase="exp014_0",
            mode="full",
            requires_exp014_0_gate=False,
        )
        print("[Exp014 Scheduler] Enqueued 00_disconnect_smoke + 01_exp014_0_audit.")
        return

    if args.action == "enqueue_wave1_overnight":
        enqueue_job(
            root_dir=root_dir,
            job_id="02_exp014_a_kinematics",
            phase="exp014_a",
            mode="full",
            requires_exp014_0_gate=True,
        )
        enqueue_job(
            root_dir=root_dir,
            job_id="03_exp014_b_decoupled",
            phase="exp014_b",
            mode="full",
            requires_exp014_0_gate=True,
            extra={"tasks": ["reach", "push", "grasp"]},
        )
        enqueue_job(
            root_dir=root_dir,
            job_id="04_exp014_c_round1_reach_push",
            phase="exp014_c",
            mode="full",
            requires_exp014_0_gate=True,
            extra={"tasks": ["reach", "push"]},
        )
        print("[Exp014 Scheduler] Enqueued overnight Wave 1: 02_exp014_a -> 03_exp014_b -> 04_exp014_c_round1.")
        return

    if args.action == "smoke_all_local":
        for jid, ph in (
            ("s0_audit", "exp014_0"),
            ("s1_kin", "exp014_a"),
            ("s2_dec", "exp014_b"),
            ("s3_sync", "exp014_c"),
        ):
            enqueue_job(root_dir, jid, ph, mode="smoke", requires_exp014_0_gate=(ph != "exp014_0"))
        run_daemon_loop(root_dir, repo_root, exp013_work_dir, exit_when_empty=True, min_free_disk_gb=1.0)
        return

    run_daemon_loop(
        root_dir=root_dir,
        repo_root=repo_root,
        exp013_work_dir=exp013_work_dir,
        exit_when_empty=not args.keep_alive,
    )


if __name__ == "__main__":
    main()
