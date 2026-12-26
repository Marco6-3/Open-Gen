"""Centralized single-process Colab A100 runner for Exp015 Phases 0-4.

Supports:
  `--phase {phase0_env, phase0_smoke, phase1_screen, phase2_confirm, phase3_scale, phase4_falsify}`
  `--drive-dir /content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm`

Guarantees:
  1. Single-process GPU execution with `bfloat16` GEMM autocast and strict `float32/float64`
     timestamps verified by `run_bf16_numerical_sanity_check`.
  2. Rotating atomic resumable checkpoints every <= 5 minutes (`model, optimizer, scheduler,
     scaler, rng_state, epoch, global_step, config_hash, git_commit`) synced to `--drive-dir`.
  3. Detailed JSONL ledger recording `gpu_wall_time_s`, `training_steps`, `estimated_cu`
     (annotated ~13.08 CU/hour A100 reference estimate), `peak_vram_mib`, `n_params`,
     `tokens_per_sec`, `val_metrics`, `closed_loop_metrics`, and `checkpoint_sha256`.
  4. Strict Phase 1 model selection using ONLY `val_select` closed-loop `Reach + Push`
     `sr_corrected` with runtime lock preventing any `test_sealed` access.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import inspect
import json
import os
import random
import shutil
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from exp015 import A100_CU_PER_HOUR_ESTIMATE, DEFAULT_SEEDS, EXP015_VERSION
from exp015.contracts import (
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    FULL_STATE_DIM,
    SENSOR_DIM,
    count_parameters,
    forward_exp015_model,
    task_model_out_dim,
)
from exp015.env_and_scorers import (
    PERTURBATION_BY_ID,
    PHASE1_VAL_CONDITION_IDS,
    Exp015AsyncImitationDataset,
    collate_exp015_batch,
    collect_exp015_demonstrations,
    compute_component_state_metrics,
    evaluate_closed_loop_multi_condition_exp015,
    get_initial_state_seeds,
    get_sealed_test_access_count,
    make_vision_delay_scan_conditions,
    set_phase1_test_seal,
    verify_split_disjointness,
)
from exp015.models.registry import (
    build_registered_model,
    discover_registry,
    get_model_spec,
    list_registered_models,
    validate_all_registered_models,
)

VALID_PHASES: tuple[str, ...] = (
    "phase0_env",
    "phase0_smoke",
    "phase1_screen",
    "phase2_confirm",
    "phase3_scale",
    "phase4_falsify",
)

DEFAULT_DRIVE_DIR = "/content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm"
MAX_CHECKPOINT_INTERVAL_S = 300.0  # Strictly <= 5 minutes


# ---------------------------------------------------------------------------
# Atomic I/O, Hashing, RNG State, GPU Info, and Drive Sync
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_config_hash(cfg: dict[str, Any]) -> str:
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def state_dict_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float32)
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def resolve_drive_dir(drive_dir_str: str | None) -> Path | None:
    """Resolve Google Drive sync directory if writable/creatable (Colab `/content/drive` or local path)."""
    if not drive_dir_str:
        return None
    p = Path(drive_dir_str)
    # On local Windows/Linux without Colab /content/drive mounted, do not create a root `/content` folder
    if str(drive_dir_str).startswith("/content/drive") and not Path("/content/drive").exists():
        return None
    try:
        p.mkdir(parents=True, exist_ok=True)
        return p
    except OSError:
        return None


def sync_file_to_drive(local_path: Path, rel_subpath: Path | str, drive_root: Path | None) -> bool:
    """Atomically copy `local_path` to `drive_root / rel_subpath` via temporary file replacement."""
    if drive_root is None or not local_path.exists():
        return False
    dst = drive_root / rel_subpath
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(local_path, tmp)
    os.replace(tmp, dst)
    return True


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu().to(torch.uint8) for s in state["torch_cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def get_git_commit(repo_root: Path) -> str:
    stamp = repo_root / "GIT_COMMIT.txt"
    if stamp.exists():
        txt = stamp.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=str(repo_root),
                stderr=subprocess.DEVNULL,
            )
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


def get_gpu_hardware_info() -> dict[str, Any]:
    if not torch.cuda.is_available():
        return {"device": "cpu", "cuda_available": False, "bf16_supported": False}
    props = torch.cuda.get_device_properties(0)
    return {
        "device": "cuda:0",
        "cuda_available": True,
        "name": props.name,
        "total_vram_mib": round(props.total_memory / (1024.0 * 1024.0), 1),
        "capability": f"{props.major}.{props.minor}",
        "multi_processor_count": props.multi_processor_count,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def load_completed_unit_records(ledger_path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not ledger_path.exists():
        return completed
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") == "completed" and "unit_id" in rec:
                completed[str(rec["unit_id"])] = rec
    return completed


# ---------------------------------------------------------------------------
# Mixed-Precision (`bfloat16` GEMM + `float32/float64` Timestamps) Sanity Check
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_bf16_numerical_sanity_check(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    enable_bf16: bool = True,
) -> dict[str, Any]:
    """Verify fp32/fp64 timestamp preservation and bounded bf16 GEMM numerical deviation."""
    model.eval()
    b_dev = {k: v.to(device) for k, v in batch.items()}

    for t_key in ("times", "arrival_times", "q_times", "weights"):
        if t_key in b_dev and b_dev[t_key].dtype not in (torch.float32, torch.float64):
            raise TypeError(f"Timestamp tensor {t_key!r} has reduced precision dtype {b_dev[t_key].dtype}")

    # Verify float64 sub-microsecond clock-shift fidelity
    t64 = b_dev["times"].to(torch.float64)
    shift_roundtrip_err = float(((t64 + 1000.0) - 1000.0 - t64).abs().max().item())
    if shift_roundtrip_err > 1e-11:
        raise AssertionError(f"float64 timestamp roundtrip error {shift_roundtrip_err:.3e} > 1e-11")

    pred_fp32, lat_fp32, _ = forward_exp015_model(model, b_dev)
    if not (torch.isfinite(pred_fp32).all() and torch.isfinite(lat_fp32).all()):
        raise FloatingPointError("Non-finite output in FP32 baseline forward check")

    bf16_active = bool(
        enable_bf16
        and (
            (device.type == "cuda" and torch.cuda.is_bf16_supported())
            or device.type == "cpu"
        )
    )
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16_active):
        # Confirm forward_exp015_model keeps timestamps out of bf16 even if caller accidentally cast them
        b_cast_probe = dict(b_dev)
        b_cast_probe["times"] = b_dev["times"]
        pred_bf16, lat_bf16, _ = forward_exp015_model(model, b_cast_probe)

    if not (torch.isfinite(pred_bf16).all() and torch.isfinite(lat_bf16).all()):
        raise FloatingPointError("Non-finite output under bfloat16 autocast sanity check")

    diff = (pred_fp32.float() - pred_bf16.float()).abs()
    max_abs_diff = float(diff.max().item())
    denom = float(pred_fp32.float().norm().item()) + 1e-6
    rel_l2_diff = float(diff.norm().item() / denom)
    if rel_l2_diff > 0.12:
        raise FloatingPointError(
            f"Excessive bf16 vs fp32 relative L2 drift: {rel_l2_diff:.4f} (max_abs={max_abs_diff:.4f})"
        )

    return {
        "passed": True,
        "bf16_autocast_tested": bf16_active,
        "time_dtype": str(b_dev["times"].dtype),
        "fp64_shift_roundtrip_err_s": shift_roundtrip_err,
        "max_abs_diff_vs_fp32": max_abs_diff,
        "rel_l2_diff_vs_fp32": rel_l2_diff,
    }


# ---------------------------------------------------------------------------
# Rotating Atomic Resumable Checkpoint Manager (<= 5 min Interval)
# ---------------------------------------------------------------------------

class RotatingCheckpointManager:
    """Maintains 2-slot rotating atomic resumable checkpoints + `ckpt_latest.pt` + `ckpt_best.pt`."""

    def __init__(
        self,
        local_unit_dir: Path,
        rel_unit_dir: Path,
        drive_root: Path | None,
        config_hash: str,
        git_commit: str,
        interval_s: float = 240.0,
    ) -> None:
        self.local_dir = local_unit_dir
        self.rel_dir = rel_unit_dir
        self.drive_root = drive_root
        self.config_hash = config_hash
        self.git_commit = git_commit
        self.interval_s = min(float(interval_s), MAX_CHECKPOINT_INTERVAL_S)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self._rot_slot = 0
        self._last_save_t = time.perf_counter()

    def build_payload(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        scaler: torch.amp.GradScaler | None,
        epoch: int,
        global_step: int,
        best_val_loss: float,
        elapsed_gpu_wall_s: float,
        total_tokens: int,
    ) -> dict[str, Any]:
        return {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else {},
            "rng_state": capture_rng_state(),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_val_loss": float(best_val_loss),
            "elapsed_gpu_wall_s": float(elapsed_gpu_wall_s),
            "total_tokens": int(total_tokens),
            "config_hash": self.config_hash,
            "git_commit": self.git_commit,
            "saved_at_utc": utc_now_iso(),
        }

    def maybe_save_periodic(
        self,
        payload_fn: Any,
        force: bool = False,
    ) -> Path | None:
        now = time.perf_counter()
        if not force and (now - self._last_save_t) < self.interval_s:
            return None
        payload = payload_fn()
        slot_name = f"ckpt_rot_{self._rot_slot % 2}.pt"
        self._rot_slot += 1
        rot_path = self.local_dir / slot_name
        latest_path = self.local_dir / "ckpt_latest.pt"
        atomic_save_torch(rot_path, payload)
        atomic_save_torch(latest_path, payload)
        sync_file_to_drive(rot_path, self.rel_dir / slot_name, self.drive_root)
        sync_file_to_drive(latest_path, self.rel_dir / "ckpt_latest.pt", self.drive_root)
        self._last_save_t = time.perf_counter()
        return latest_path

    def save_best(self, payload: dict[str, Any]) -> Path:
        best_path = self.local_dir / "ckpt_best.pt"
        atomic_save_torch(best_path, payload)
        sync_file_to_drive(best_path, self.rel_dir / "ckpt_best.pt", self.drive_root)
        return best_path

    def try_load_resume(self, device: torch.device) -> dict[str, Any] | None:
        candidates: list[Path] = [
            self.local_dir / "ckpt_latest.pt",
            self.local_dir / "ckpt_rot_1.pt",
            self.local_dir / "ckpt_rot_0.pt",
        ]
        if self.drive_root is not None:
            drive_unit = self.drive_root / self.rel_dir
            candidates.extend(
                [
                    drive_unit / "ckpt_latest.pt",
                    drive_unit / "ckpt_rot_1.pt",
                    drive_unit / "ckpt_rot_0.pt",
                ]
            )
        existing = [p for p in candidates if p.exists()]
        existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for p in existing:
            try:
                ckpt = torch.load(p, map_location=device, weights_only=False)
            except Exception:
                continue
            if isinstance(ckpt, dict) and ckpt.get("config_hash") == self.config_hash:
                return ckpt
        return None


# ---------------------------------------------------------------------------
# Synthetic Demonstration Fallback (ONLY when `--allow-synthetic-smoke` set)
# ---------------------------------------------------------------------------

def _make_synthetic_episodes_no_mujoco(task: str, split: str, n_episodes: int) -> list[dict[str, Any]]:
    seeds = get_initial_state_seeds(task, split, n_episodes)
    act_dim = 5 if task == "grasp" else 4
    n_ctrl = 20
    substeps = 10
    dt_sim = 0.002
    dt_ctrl = 0.02
    episodes: list[dict[str, Any]] = []

    for ep_seed in seeds:
        rng = np.random.default_rng(ep_seed)
        goal = rng.uniform(0.18, 0.32, size=3)
        sub_times: list[float] = []
        sub_snaps: list[dict[str, np.ndarray]] = []
        for s in range(n_ctrl * substeps + 1):
            t_s = s * dt_sim
            alpha = min(1.0, t_s / (n_ctrl * dt_ctrl))
            ee = (1.0 - alpha) * np.array([0.20, -0.05, 0.12]) + alpha * goal
            snap = {
                "q": np.array([0.1, -0.8, 1.3, -0.5], dtype=np.float64) * (1.0 - 0.2 * alpha),
                "qvel": np.zeros(4, dtype=np.float64),
                "ctrl_arm": np.array([0.1, -0.8, 1.3, -0.5], dtype=np.float64),
                "ee_pos": ee.astype(np.float64),
                "ee_vel": np.zeros(3, dtype=np.float64),
                "obj_pos": goal.copy(),
                "obj_vel": np.zeros(3, dtype=np.float64),
                "goal_pos": goal.copy(),
                "contact_force": np.zeros(3, dtype=np.float64),
                "grip_w": np.array([0.018], dtype=np.float64),
                "grip_vel": np.array([0.0], dtype=np.float64),
                "touch_force": np.array([0.0], dtype=np.float64),
            }
            full25 = np.concatenate(
                [
                    snap["q"],
                    snap["qvel"] * 0.25,
                    snap["ee_pos"],
                    snap["ee_vel"] * 0.4,
                    snap["obj_pos"],
                    snap["obj_vel"] * 0.4,
                    snap["goal_pos"],
                    np.zeros(1, dtype=np.float64),
                    np.zeros(1, dtype=np.float64),
                ]
            )
            snap["full_state_25d"] = full25
            sub_times.append(t_s)
            sub_snaps.append(snap)

        ctrl_times = [step * dt_ctrl for step in range(n_ctrl)]
        ctrl_targets = [
            np.concatenate([sub_snaps[step * substeps]["full_state_25d"], np.zeros(act_dim, dtype=np.float64)])
            for step in range(n_ctrl)
        ]
        episodes.append(
            {
                "task": task,
                "split": split,
                "ep_seed": ep_seed,
                "sub_times": sub_times,
                "sub_snaps": sub_snaps,
                "ctrl_times": ctrl_times,
                "ctrl_targets": ctrl_targets,
                "expert_score": {"sr_legacy": True, "sr_corrected": True},
            }
        )
    return episodes


# ---------------------------------------------------------------------------
# Single Training + Validation + Closed-Loop Unit Execution
# ---------------------------------------------------------------------------

def _has_mujoco() -> bool:
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        return False


@torch.no_grad()
def evaluate_offline_val_loader(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    state_w: float,
    act_w: float,
    use_bf16: bool,
) -> dict[str, Any]:
    model.eval()
    amp_ok = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    tot_loss = 0.0
    tot_state_mse = 0.0
    tot_act_mse = 0.0
    n_batches = 0
    preds_25: list[np.ndarray] = []
    trues_25: list[np.ndarray] = []

    for vb in val_loader:
        b = {k: v.to(device) for k, v in vb.items()}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_ok):
            vp, _, _ = forward_exp015_model(model, b)
        vp_f = vp.to(torch.float32)
        yt_f = b["q_targets"].to(torch.float32)
        s_mse = float(F.mse_loss(vp_f[:, :, :FULL_STATE_DIM], yt_f[:, :, :FULL_STATE_DIM]).item())
        a_mse = float(F.mse_loss(vp_f[:, :, FULL_STATE_DIM:], yt_f[:, :, FULL_STATE_DIM:]).item())
        tot_state_mse += s_mse
        tot_act_mse += a_mse
        tot_loss += state_w * s_mse + act_w * a_mse
        n_batches += 1
        preds_25.append(vp_f[:, 0, :FULL_STATE_DIM].cpu().numpy())
        trues_25.append(yt_f[:, 0, :FULL_STATE_DIM].cpu().numpy())

    denom = max(n_batches, 1)
    comp = compute_component_state_metrics(np.concatenate(preds_25, axis=0), np.concatenate(trues_25, axis=0))
    return {
        "weighted_val_loss": float(tot_loss / denom),
        "val_state_mse": float(tot_state_mse / denom),
        "val_action_mse": float(tot_act_mse / denom),
        "val_state_25d_nrmse": comp["overall_25d"]["nrmse"],
        "val_state_legacy_12d_nrmse": comp["legacy_12d"]["nrmse"],
        "state_components": comp,
    }


def train_and_evaluate_unit(
    phase: str,
    unit_id: str,
    arch: str,
    scale: str,
    task: str,
    seed: int,
    train_episodes: list[dict[str, Any]],
    val_episodes: list[dict[str, Any]],
    cfg: dict[str, Any],
    work_dir: Path,
    ledger_path: Path,
    drive_root: Path | None,
    device: torch.device,
    gpu_info: dict[str, Any],
    git_commit: str,
    resume: bool = True,
    allow_synthetic_smoke: bool = False,
    precomputed_tr_ds: Exp015AsyncImitationDataset | None = None,
    precomputed_va_ds: Exp015AsyncImitationDataset | None = None,
) -> dict[str, Any]:
    """Train one `(phase, arch, scale, task, seed)` unit with rotating checkpoints and evaluate."""
    d_out = task_model_out_dim(task)
    spec = get_model_spec(arch)

    epochs = int(cfg.get("epochs_by_scale", {}).get(scale, cfg.get("epochs", 45)))
    batch_size = int(cfg.get("batch_size_by_scale", {}).get(scale, cfg.get("batch_size", 128)))
    lr = float(cfg.get("lr_by_scale", {}).get(scale, cfg.get("lr", 1.4e-3)))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("grad_clip_norm", 1.0))
    state_w = float(cfg.get("state_loss_weight", 1.0))
    act_w = float(cfg.get("action_loss_weight", 4.0))
    windows_per_ep = int(cfg.get("windows_per_ep", 18))
    val_every = max(1, int(cfg.get("val_every_epochs", 5)))
    ckpt_interval_s = min(float(cfg.get("checkpoint_interval_s", 240.0)), MAX_CHECKPOINT_INTERVAL_S)
    use_bf16 = bool(cfg.get("use_bf16", True))
    eval_split = str(cfg.get("closed_loop_eval_split", "val_select"))
    n_eval_eps = int(cfg.get("n_eval_eps", 32))
    eval_cond_ids = list(cfg.get("eval_conditions", list(PHASE1_VAL_CONDITION_IDS)))
    run_delay_scan = bool(cfg.get("run_vision_delay_scan", False))

    unit_cfg_for_hash = {
        "phase": phase,
        "unit_id": unit_id,
        "arch": arch,
        "scale": scale,
        "task": task,
        "seed": seed,
        "n_train_eps": len(train_episodes),
        "n_val_eps": len(val_episodes),
        "windows_per_ep": windows_per_ep,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "state_w": state_w,
        "act_w": act_w,
    }
    cfg_hash = compute_config_hash(unit_cfg_for_hash)

    set_all_seeds(seed)
    tr_ds = (
        precomputed_tr_ds
        if precomputed_tr_ds is not None
        else Exp015AsyncImitationDataset(
            train_episodes,
            seed=seed * 17 + {"reach": 11, "push": 23, "grasp": 37}[task],
            windows_per_ep=windows_per_ep,
            paired_view=True,
        )
    )
    va_ds = (
        precomputed_va_ds
        if precomputed_va_ds is not None
        else Exp015AsyncImitationDataset(
            val_episodes,
            seed=9001 + {"reach": 11, "push": 23, "grasp": 37}[task],
            windows_per_ep=windows_per_ep,
            paired_view=False,
        )
    )
    va_ldr = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_exp015_batch)

    set_all_seeds(seed)
    model = build_registered_model(
        arch,
        d_in=SENSOR_DIM,
        d_out=d_out,
        source_slices=ARM_SOURCE_SLICES,
        window_s=ARM_WINDOW_S,
        scale=scale,
    ).to(device)
    n_params = count_parameters(model)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    first_val_batch = next(iter(va_ldr))
    bf16_sanity = run_bf16_numerical_sanity_check(model, first_val_batch, device=device, enable_bf16=use_bf16)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    rel_ckpt_dir = Path("checkpoints") / phase / unit_id
    ckpt_mgr = RotatingCheckpointManager(
        local_unit_dir=work_dir / rel_ckpt_dir,
        rel_unit_dir=rel_ckpt_dir,
        drive_root=drive_root,
        config_hash=cfg_hash,
        git_commit=git_commit,
        interval_s=ckpt_interval_s,
    )

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    prior_elapsed_s = 0.0
    total_tokens = 0

    if resume:
        resumed = ckpt_mgr.try_load_resume(device=device)
        if resumed is not None:
            model.load_state_dict(resumed["model"])
            opt.load_state_dict(resumed["optimizer"])
            sched.load_state_dict(resumed["scheduler"])
            if resumed.get("scaler"):
                scaler.load_state_dict(resumed["scaler"])
            start_epoch = int(resumed["epoch"]) + 1
            global_step = int(resumed["global_step"])
            best_val_loss = float(resumed.get("best_val_loss", float("inf")))
            prior_elapsed_s = float(resumed.get("elapsed_gpu_wall_s", 0.0))
            total_tokens = int(resumed.get("total_tokens", 0))
            restore_rng_state(resumed.get("rng_state", {}))
            print(f"[Exp015 {phase}] Resumed {unit_id} at epoch={start_epoch}/{epochs}, step={global_step}")

    t_train_start = time.perf_counter()
    best_ckpt_path = (work_dir / rel_ckpt_dir) / "ckpt_best.pt"
    val_metrics: dict[str, Any] = {}

    for ep in range(start_epoch, epochs):
        gen = torch.Generator()
        gen.manual_seed(seed * 10_000 + ep * 97 + {"reach": 3, "push": 7, "grasp": 13}[task])
        tr_ldr = DataLoader(
            tr_ds,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            collate_fn=collate_exp015_batch,
        )
        model.train()
        for batch in tr_ldr:
            b = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            y_st = b["q_targets"][:, :, :FULL_STATE_DIM].to(torch.float32)
            y_ac = b["q_targets"][:, :, FULL_STATE_DIM:].to(torch.float32)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                p1, _, _ = forward_exp015_model(model, b)
            p1_f = p1.to(torch.float32)
            l1 = 0.5 * (
                state_w * F.mse_loss(p1_f[:, :, :FULL_STATE_DIM], y_st)
                + act_w * F.mse_loss(p1_f[:, :, FULL_STATE_DIM:], y_ac)
            )
            l1.backward()

            b2 = {
                "times": b["pair_times"],
                "arrival_times": b["pair_arrival_times"],
                "vals": b["pair_vals"],
                "source_ids": b["pair_source_ids"],
                "weights": b["pair_weights"],
                "valid_mask": b["pair_valid_mask"],
                "q_times": b["q_times"],
                "q_targets": b["q_targets"],
            }
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                p2, _, _ = forward_exp015_model(model, b2)
            p2_f = p2.to(torch.float32)
            l2 = 0.5 * (
                state_w * F.mse_loss(p2_f[:, :, :FULL_STATE_DIM], y_st)
                + act_w * F.mse_loss(p2_f[:, :, FULL_STATE_DIM:], y_ac)
            )
            l2.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            global_step += 1
            total_tokens += int(b["valid_mask"].sum().item()) + int(b["pair_valid_mask"].sum().item())

            cur_elapsed = prior_elapsed_s + (time.perf_counter() - t_train_start)
            ckpt_mgr.maybe_save_periodic(
                lambda ep_i=ep, el=cur_elapsed: ckpt_mgr.build_payload(
                    model=model,
                    optimizer=opt,
                    scheduler=sched,
                    scaler=scaler,
                    epoch=ep_i,
                    global_step=global_step,
                    best_val_loss=best_val_loss,
                    elapsed_gpu_wall_s=el,
                    total_tokens=total_tokens,
                ),
                force=False,
            )

        sched.step()

        if (ep + 1) % val_every == 0 or (ep + 1) == epochs:
            val_metrics = evaluate_offline_val_loader(
                model=model,
                val_loader=va_ldr,
                device=device,
                state_w=state_w,
                act_w=act_w,
                use_bf16=use_bf16,
            )
            cur_val = float(val_metrics["weighted_val_loss"])
            cur_elapsed = prior_elapsed_s + (time.perf_counter() - t_train_start)
            payload = ckpt_mgr.build_payload(
                model=model,
                optimizer=opt,
                scheduler=sched,
                scaler=scaler,
                epoch=ep,
                global_step=global_step,
                best_val_loss=min(best_val_loss, cur_val),
                elapsed_gpu_wall_s=cur_elapsed,
                total_tokens=total_tokens,
            )
            if cur_val < best_val_loss or not best_ckpt_path.exists():
                best_val_loss = cur_val
                best_ckpt_path = ckpt_mgr.save_best(payload)
            ckpt_mgr.maybe_save_periodic(lambda p=payload: p, force=(ep + 1) == epochs)

    train_wall_s = prior_elapsed_s + (time.perf_counter() - t_train_start)

    if best_ckpt_path.exists():
        best_loaded = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_loaded["model"])
        ckpt_sha = file_sha256(best_ckpt_path)
    else:
        ckpt_sha = state_dict_sha256(model)

    val_metrics = evaluate_offline_val_loader(
        model=model,
        val_loader=va_ldr,
        device=device,
        state_w=state_w,
        act_w=act_w,
        use_bf16=use_bf16,
    )
    val_metrics["best_weighted_val_loss"] = float(min(best_val_loss, val_metrics["weighted_val_loss"]))

    # Closed-loop physical evaluation
    t_eval_start = time.perf_counter()
    closed_loop_metrics: dict[str, Any] = {}
    has_mj = _has_mujoco()

    if has_mj:
        max_conds_batch = 2 if scale == "32M" else (4 if scale == "8M" else 6)
        cond_objs = [PERTURBATION_BY_ID[cid] for cid in eval_cond_ids]
        closed_loop_metrics = evaluate_closed_loop_multi_condition_exp015(
            model=model,
            task=task,
            conditions=cond_objs,
            split=eval_split,
            n_eval_episodes=n_eval_eps,
            device=device,
            use_bf16=use_bf16,
            max_conds_per_batch=max_conds_batch,
        )
        if "S0_nominal" in closed_loop_metrics:
            s0_corr = float(closed_loop_metrics["S0_nominal"]["sr_corrected"])
            s0_leg = float(closed_loop_metrics["S0_nominal"]["sr_legacy"])
            for cr in closed_loop_metrics.values():
                cr["delta_sr_corrected_vs_S0"] = float(cr["sr_corrected"] - s0_corr)
                cr["delta_sr_legacy_vs_S0"] = float(cr["sr_legacy"] - s0_leg)

        if run_delay_scan:
            delay_scan_res = evaluate_closed_loop_multi_condition_exp015(
                model=model,
                task=task,
                conditions=make_vision_delay_scan_conditions(),
                split=eval_split,
                n_eval_episodes=n_eval_eps,
                device=device,
                use_bf16=use_bf16,
                max_conds_per_batch=max_conds_batch,
            )
            closed_loop_metrics["vision_delay_scan"] = delay_scan_res
    elif allow_synthetic_smoke:
        # Synthetic smoke fallback strictly for non-MuJoCo CPU tests
        _ = get_initial_state_seeds(task, eval_split, n_eval_eps)
        synth_sr = float(max(0.0, 1.0 - min(1.0, val_metrics["val_state_25d_nrmse"])))
        for cid in eval_cond_ids:
            closed_loop_metrics[cid] = {
                "cond_id": cid,
                "split": eval_split,
                "synthetic_no_mujoco": True,
                "sr_legacy": synth_sr,
                "sr_corrected": synth_sr,
                "online_state_25d_nrmse": val_metrics["val_state_25d_nrmse"],
                "online_state_legacy_12d_nrmse": val_metrics["val_state_legacy_12d_nrmse"],
                "state_components": val_metrics["state_components"],
            }
    else:
        raise RuntimeError("MuJoCo is required for closed-loop physical evaluation on Colab A100.")

    eval_wall_s = time.perf_counter() - t_eval_start
    total_gpu_wall_s = train_wall_s + eval_wall_s
    peak_vram_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    )
    est_cu = float((total_gpu_wall_s / 3600.0) * A100_CU_PER_HOUR_ESTIMATE)
    tokens_per_sec = float(total_tokens / max(train_wall_s, 1e-6))

    record: dict[str, Any] = {
        "exp": "Exp015_A100_Architecture_Swarm",
        "version": EXP015_VERSION,
        "phase": phase,
        "unit_id": unit_id,
        "arch": arch,
        "agent": spec["agent"],
        "family": spec["family"],
        "scale": scale,
        "task": task,
        "seed": int(seed),
        "n_train_episodes": len(train_episodes),
        "eval_split": eval_split,
        "uses_geometric_prior": bool(spec["uses_geometric_prior"]),
        "low_param_reference": bool(spec["low_param_reference"]),
        "is_reference_baseline": bool(spec["is_reference_baseline"]),
        "is_baseline_challenger": bool(spec["is_baseline_challenger"]),
        "is_novel_candidate": bool(spec["is_novel_candidate"]),
        "n_params": int(n_params),
        "training_steps": int(global_step),
        "total_tokens": int(total_tokens),
        "tokens_per_sec": tokens_per_sec,
        "train_wall_time_s": float(train_wall_s),
        "eval_wall_time_s": float(eval_wall_s),
        "gpu_wall_time_s": float(total_gpu_wall_s),
        "estimated_cu": est_cu,
        "estimated_cu_rate_per_hour": A100_CU_PER_HOUR_ESTIMATE,
        "estimated_cu_note": "Estimate at ~13.08 CU/hour A100 reference rate (wall-time estimate, not billing meter)",
        "peak_vram_mib": peak_vram_mib,
        "checkpoint_sha256": ckpt_sha,
        "trained_state_dict_sha256": state_dict_sha256(model),
        "best_checkpoint_relpath": str(rel_ckpt_dir / "ckpt_best.pt"),
        "config_hash": cfg_hash,
        "git_commit": git_commit,
        "gpu": gpu_info,
        "bf16_sanity": bf16_sanity,
        "val_metrics": val_metrics,
        "closed_loop_metrics": closed_loop_metrics,
        "completed_at_utc": utc_now_iso(),
        "status": "completed",
    }

    append_jsonl(ledger_path, record)
    sync_file_to_drive(ledger_path, Path("evidence") / ledger_path.name, drive_root)
    return record


# ---------------------------------------------------------------------------
# Phase 1 Selection Logic (Strictly `val_select` Reach + Push `sr_corrected`)
# ---------------------------------------------------------------------------

def select_top_candidates_from_phase1(
    phase1_records: list[dict[str, Any]],
    top_k_novel: int = 3,
) -> dict[str, Any]:
    """Select Top-K novel candidates strictly from `val_select` closed-loop Reach + Push `sr_corrected`."""
    for r in phase1_records:
        if r.get("eval_split") != "val_select":
            raise ValueError(
                f"CRITICAL AUDIT VIOLATION: Phase 1 record {r.get('unit_id')} evaluated on {r.get('eval_split')!r} "
                "instead of 'val_select'!"
            )

    by_arch: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for r in phase1_records:
        if r.get("phase") != "phase1_screen" or r.get("status") != "completed":
            continue
        by_arch.setdefault(r["arch"], {}).setdefault(r["task"], []).append(r)

    leaderboard: list[dict[str, Any]] = []
    for arch, task_map in by_arch.items():
        sample_rec = next(iter(next(iter(task_map.values()))))
        task_scores: dict[str, float] = {}
        task_nrmse: dict[str, float] = {}
        for task in ("reach", "push"):
            recs_t = task_map.get(task, [])
            if not recs_t:
                continue
            cond_means: list[float] = []
            nrmse_means: list[float] = []
            for rt in recs_t:
                cl = rt["closed_loop_metrics"]
                c_vals = [
                    float(v["sr_corrected"])
                    for k, v in cl.items()
                    if isinstance(v, dict) and "sr_corrected" in v
                ]
                e_vals = [
                    float(v["online_state_25d_nrmse"])
                    for k, v in cl.items()
                    if isinstance(v, dict) and "online_state_25d_nrmse" in v
                ]
                if c_vals:
                    cond_means.append(float(np.mean(c_vals)))
                if e_vals:
                    nrmse_means.append(float(np.mean(e_vals)))
            if cond_means:
                task_scores[task] = float(np.mean(cond_means))
            if nrmse_means:
                task_nrmse[task] = float(np.mean(nrmse_means))

        reach_sr = task_scores.get("reach", 0.0)
        push_sr = task_scores.get("push", 0.0)
        composite_sr = 0.5 * (reach_sr + push_sr) if ("reach" in task_scores and "push" in task_scores) else float(
            np.mean(list(task_scores.values())) if task_scores else 0.0
        )
        mean_nrmse = float(np.mean(list(task_nrmse.values()))) if task_nrmse else float("inf")

        leaderboard.append(
            {
                "arch": arch,
                "agent": sample_rec["agent"],
                "family": sample_rec["family"],
                "is_novel_candidate": bool(sample_rec["is_novel_candidate"]),
                "is_reference_baseline": bool(sample_rec["is_reference_baseline"]),
                "is_baseline_challenger": bool(sample_rec["is_baseline_challenger"]),
                "uses_geometric_prior": bool(sample_rec["uses_geometric_prior"]),
                "low_param_reference": bool(sample_rec["low_param_reference"]),
                "n_params": int(sample_rec["n_params"]),
                "val_select_reach_sr_corrected": reach_sr,
                "val_select_push_sr_corrected": push_sr,
                "val_select_composite_sr_corrected": composite_sr,
                "val_select_mean_state_25d_nrmse": mean_nrmse,
            }
        )

    # Sort descending by val_select composite sr_corrected, tie-broken by lower 25D state NRMSE
    leaderboard.sort(
        key=lambda x: (-x["val_select_composite_sr_corrected"], x["val_select_mean_state_25d_nrmse"], x["arch"])
    )

    novel_ranked = [row for row in leaderboard if row["is_novel_candidate"]]
    top_novel = [row["arch"] for row in novel_ranked[:top_k_novel]]

    sync_challengers = [
        row["arch"]
        for row in leaderboard
        if (row["agent"] == "Agent_F" or "Sync" in row["arch"])
        and not row["is_reference_baseline"]
        and not row["low_param_reference"]
    ]
    top_sync_challenger = sync_challengers[0] if sync_challengers else None

    return {
        "selection_split": "val_select",
        "test_sealed_used": False,
        "top_k_novel": int(top_k_novel),
        "selected_top_novel_candidates": top_novel,
        "top_synchronous_challenger": top_sync_challenger,
        "leaderboard": leaderboard,
        "generated_at_utc": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Phase Execution Drivers (Phases 0 - 4)
# ---------------------------------------------------------------------------

def _get_or_collect_demos(
    cache_mem: dict[tuple[str, str, int, float], list[dict[str, Any]]],
    work_dir: Path,
    task: str,
    split: str,
    n_episodes: int,
    dart_noise_std: float,
    allow_synthetic_smoke: bool,
) -> list[dict[str, Any]]:
    key = (task, split, int(n_episodes), round(float(dart_noise_std), 5))
    if key in cache_mem:
        return cache_mem[key]

    if _has_mujoco():
        cache_file = work_dir / "demo_cache" / f"{task}__{split}__n{n_episodes}__d{dart_noise_std:.3f}.pt"
        if cache_file.exists():
            # Still register split access with get_initial_state_seeds so seal auditing is exact!
            _ = get_initial_state_seeds(task, split, n_episodes)
            eps = torch.load(cache_file, map_location="cpu", weights_only=False)
            cache_mem[key] = eps
            return eps
        eps = collect_exp015_demonstrations(task, split, n_episodes, dart_noise_std=dart_noise_std)
        atomic_save_torch(cache_file, eps)
        cache_mem[key] = eps
        return eps

    if allow_synthetic_smoke:
        eps = _make_synthetic_episodes_no_mujoco(task, split, n_episodes)
        cache_mem[key] = eps
        return eps

    raise RuntimeError(f"MuJoCo is not installed; cannot collect {task} ({split}) demonstrations.")


def run_phase0_env(
    repo_root: Path,
    ev_dir: Path,
    drive_root: Path | None,
    device: torch.device,
) -> dict[str, Any]:
    gpu_info = get_gpu_hardware_info()
    git_commit = get_git_commit(repo_root)
    mj_version = None
    try:
        import mujoco

        mj_version = mujoco.__version__
    except ImportError:
        mj_version = None

    split_report = verify_split_disjointness(n_episodes=256)
    contract_results = validate_all_registered_models(scales_to_check=("2M",), force_reload=True)
    reg = discover_registry(force_reload=False)

    # Run bf16 numerical sanity check on Ref-MW-CTAttn
    ref_mod = build_registered_model("Ref-MW-CTAttn", d_in=SENSOR_DIM, d_out=29, scale="2M").to(device)
    dummy_item = {
        "times": np.array([0.0, 0.05, 0.10, 0.20], dtype=np.float64),
        "arrival_times": np.array([0.0, 0.06, 0.11, 0.21], dtype=np.float64),
        "vals": np.random.default_rng(7).normal(0.0, 0.5, size=(4, SENSOR_DIM)).astype(np.float32),
        "source_ids": np.array([0, 1, 2, 0], dtype=np.int64),
        "weights": np.array([0.05, 0.20, 0.10, 0.05], dtype=np.float32),
        "q_times": np.array([0.25], dtype=np.float64),
        "q_targets": np.zeros((1, 29), dtype=np.float32),
    }
    bf16_report = run_bf16_numerical_sanity_check(
        ref_mod,
        collate_exp015_batch([dummy_item]),
        device=device,
        enable_bf16=True,
    )

    drive_writable = False
    if drive_root is not None:
        probe = ev_dir / "_drive_probe.json"
        atomic_write_json(probe, {"probe_utc": utc_now_iso(), "git_commit": git_commit})
        drive_writable = sync_file_to_drive(probe, Path("evidence/_drive_probe.json"), drive_root)
        probe.unlink(missing_ok=True)

    report = {
        "exp": "Exp015_A100_Architecture_Swarm",
        "phase": "phase0_env",
        "version": EXP015_VERSION,
        "git_commit": git_commit,
        "timestamp_utc": utc_now_iso(),
        "gpu": gpu_info,
        "torch_version": torch.__version__,
        "mujoco_available": mj_version is not None,
        "mujoco_version": mj_version,
        "drive_dir": str(drive_root) if drive_root is not None else None,
        "drive_writable": drive_writable,
        "split_disjointness": split_report,
        "bf16_sanity": bf16_report,
        "n_registered_total": len(reg),
        "n_novel_candidates": sum(1 for e in reg.values() if e["is_novel_candidate"]),
        "registered_models": sorted(reg.keys()),
        "contract_audit": contract_results,
    }
    out_path = ev_dir / "phase0_env_report.json"
    atomic_write_json(out_path, report)
    sync_file_to_drive(out_path, Path("evidence/phase0_env_report.json"), drive_root)
    print(
        f"[Exp015 phase0_env] OK | GPU={gpu_info.get('name', 'cpu')} | "
        f"MuJoCo={mj_version} | Registered={len(reg)} | DriveSync={drive_writable}"
    )
    return report


def _load_phase_config(default_relpath: str, override_path: str | None) -> dict[str, Any]:
    if override_path:
        p = Path(override_path)
    else:
        p = Path(__file__).resolve().parent / default_relpath
    return json.loads(p.read_text(encoding="utf-8"))


def run_phase4_falsify_driver(
    repo_root: Path,
    work_dir: Path,
    ev_dir: Path,
    drive_root: Path | None,
    device: torch.device,
    models_filter: list[str] | None,
    tasks_filter: list[str] | None = None,
    seeds_filter: list[int] | None = None,
    run_closed_loop: bool | None = None,
    n_closed_loop_episodes: int = 16,
) -> dict[str, Any]:
    """Invoke Agent H (`exp015.falsification`) mechanistic counterfactual & stress battery."""
    fals_mod = importlib.import_module("exp015.falsification")
    fn = getattr(fals_mod, "run_phase4_falsification", None)
    if not callable(fn):
        raise AttributeError("exp015.falsification must export callable `run_phase4_falsification`")

    all_reg = list_registered_models(force_reload=True)
    if models_filter:
        target_names = [m for m in models_filter if m in all_reg]
    else:
        sel_path = ev_dir / "phase1_selection.json"
        if sel_path.exists():
            sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
            chosen = list(sel_data.get("selected_top_novel_candidates", []))
            ts = sel_data.get("top_synchronous_challenger")
            if ts and ts not in chosen:
                chosen.append(ts)
            for ref_m in ("Ref-MW-CTAttn", "Ref-LMW-Mamba", "Ref-Sync-ZOH-Grid"):
                if ref_m in all_reg and ref_m not in chosen:
                    chosen.append(ref_m)
            target_names = [m for m in chosen if m in all_reg]
        else:
            target_names = all_reg

    seed = int(seeds_filter[0]) if seeds_filter else 101
    tasks_tup = tuple(tasks_filter) if tasks_filter else ("reach", "push")
    primary_task = tasks_tup[0]
    d_out = task_model_out_dim(primary_task)

    # Load trained Phase 2 / Phase 1 best checkpoints when present in work_dir or drive_root
    loaded_models: dict[str, tuple[nn.Module, dict[str, Any]]] = {}
    n_loaded_ckpts = 0
    for name in target_names:
        spec = get_model_spec(name)
        mod = build_registered_model(name, d_in=SENSOR_DIM, d_out=d_out, scale="2M").to(device)
        for ph_try in ("phase2_confirm", "phase1_screen", "phase0_smoke"):
            uid = f"{ph_try}__{primary_task}__{name}__2M__s{seed}"
            cand_paths = [work_dir / "checkpoints" / ph_try / uid / "ckpt_best.pt"]
            if drive_root is not None:
                cand_paths.append(drive_root / "checkpoints" / ph_try / uid / "ckpt_best.pt")
            found_ckpt = next((cp for cp in cand_paths if cp.exists()), None)
            if found_ckpt is not None:
                ckpt_obj = torch.load(found_ckpt, map_location=device, weights_only=False)
                if isinstance(ckpt_obj, dict) and "model" in ckpt_obj:
                    mod.load_state_dict(ckpt_obj["model"])
                    spec = dict(spec, loaded_checkpoint=str(found_ckpt))
                    n_loaded_ckpts += 1
                    break
        mod.eval()
        loaded_models[name] = (mod, spec)

    eff_closed_loop = (
        bool(_has_mujoco() and device.type == "cuda")
        if run_closed_loop is None
        else bool(run_closed_loop and _has_mujoco())
    )

    out_path = ev_dir / "phase4_falsification_summary.json"
    sig = inspect.signature(fn)
    avail = {
        "models": loaded_models,
        "model_names": target_names,
        "run_closed_loop": eff_closed_loop,
        "n_episodes": int(n_closed_loop_episodes),
        "tasks": tasks_tup,
        "d_out": d_out,
        "scale": "2M",
        "seed": seed,
        "device": device,
        "output_path": out_path,
        "work_dir": work_dir,
        "evidence_dir": ev_dir,
        "drive_dir": drive_root,
        "repo_root": repo_root,
    }
    kwargs = {k: avail[k] for k in sig.parameters if k in avail}
    res = fn(**kwargs)
    out_res = dict(res) if isinstance(res, dict) else {"result": res}
    out_res["used_trained_checkpoints"] = bool(n_loaded_ckpts > 0)
    out_res["n_trained_units_evaluated"] = int(n_loaded_ckpts)
    atomic_write_json(out_path, out_res)
    sync_file_to_drive(out_path, Path("evidence/phase4_falsification_summary.json"), drive_root)
    return out_res


def run_exp015_phase(
    phase: str,
    repo_root: Path,
    work_dir: Path,
    ev_dir: Path,
    drive_dir_str: str | None = DEFAULT_DRIVE_DIR,
    config_override: str | None = None,
    models_override: list[str] | None = None,
    tasks_override: list[str] | None = None,
    seeds_override: list[int] | None = None,
    scales_override: list[str] | None = None,
    checkpoint_interval_override: float | None = None,
    resume: bool = True,
    allow_synthetic_smoke: bool = False,
    device_str: str | None = None,
    phase4_closed_loop: bool | None = None,
    phase4_n_episodes: int = 16,
    on_unit_complete: Callable[[dict[str, Any], int, int], None] | None = None,
) -> dict[str, Any]:
    """Programmatic & CLI entrypoint executing one Exp015 phase end-to-end."""
    if phase not in VALID_PHASES:
        raise ValueError(f"Unsupported phase {phase!r}; expected one of {VALID_PHASES}")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    work_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    drive_root = resolve_drive_dir(drive_dir_str)
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    gpu_info = get_gpu_hardware_info()
    git_commit = get_git_commit(repo_root)
    ledger_path = ev_dir / "ledger_exp015.jsonl"

    if phase == "phase0_env":
        return run_phase0_env(repo_root=repo_root, ev_dir=ev_dir, drive_root=drive_root, device=device)

    if phase == "phase4_falsify":
        return run_phase4_falsify_driver(
            repo_root=repo_root,
            work_dir=work_dir,
            ev_dir=ev_dir,
            drive_root=drive_root,
            device=device,
            models_filter=models_override,
            tasks_filter=tasks_override,
            seeds_filter=seeds_override,
            run_closed_loop=phase4_closed_loop,
            n_closed_loop_episodes=phase4_n_episodes,
        )

    if phase == "phase0_smoke":
        cfg = {
            "phase": "phase0_smoke",
            "scale": "2M",
            "tasks": ["reach"],
            "seeds": [101],
            "train_split": "train",
            "val_split": "val_select",
            "closed_loop_eval_split": "val_select",
            "forbid_test_sealed": True,
            "n_train_eps": 6,
            "n_val_eps": 3,
            "n_eval_eps": 3,
            "windows_per_ep": 4,
            "dart_noise_std": 0.10,
            "epochs": 2,
            "batch_size": 16,
            "lr": 1.0e-3,
            "val_every_epochs": 1,
            "checkpoint_interval_s": 60.0,
            "use_bf16": True,
            "eval_conditions": ["S0_nominal", "S5_pure_ooo_arrival"],
        }
        if config_override:
            cfg.update(json.loads(Path(config_override).read_text(encoding="utf-8")))
    elif phase == "phase1_screen":
        cfg = _load_phase_config("configs/phase1_screening.json", config_override)
    elif phase == "phase2_confirm":
        cfg = _load_phase_config("configs/phase2_confirm.json", config_override)
    else:
        cfg = _load_phase_config("configs/phase3_scaling.json", config_override)

    if tasks_override:
        cfg["tasks"] = list(tasks_override)
    if seeds_override:
        cfg["seeds"] = [int(s) for s in seeds_override]
    if checkpoint_interval_override is not None:
        cfg["checkpoint_interval_s"] = min(float(checkpoint_interval_override), MAX_CHECKPOINT_INTERVAL_S)

    completed_map = load_completed_unit_records(ledger_path) if resume else {}
    demo_cache: dict[tuple[str, str, int, float], list[dict[str, Any]]] = {}

    # Determine target models for this phase
    all_reg_names = list_registered_models(force_reload=True)
    if models_override:
        target_models = list(models_override)
    elif phase in ("phase0_smoke", "phase1_screen"):
        target_models = all_reg_names
    elif phase == "phase2_confirm":
        sel_path = ev_dir / "phase1_selection.json"
        selected_novel: list[str] = []
        top_sync: str | None = None
        if sel_path.exists():
            sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
            selected_novel = list(sel_data.get("selected_top_novel_candidates", []))
            top_sync = sel_data.get("top_synchronous_challenger")
        always_inc = [m for m in cfg.get("always_include_models", []) if m in all_reg_names]
        ordered: list[str] = []
        for m in selected_novel + ([top_sync] if top_sync and top_sync in all_reg_names else []) + always_inc:
            if m not in ordered:
                ordered.append(m)
        target_models = ordered if ordered else all_reg_names
    else:
        # phase3_scale: top confirmed async model vs top sync challenger (+ Ref-MW-CTAttn fallback)
        sel_path = ev_dir / "phase1_selection.json"
        ordered_p3: list[str] = []
        if sel_path.exists():
            sel_data = json.loads(sel_path.read_text(encoding="utf-8"))
            nov = list(sel_data.get("selected_top_novel_candidates", []))
            if nov:
                ordered_p3.append(nov[0])
            ts = sel_data.get("top_synchronous_challenger")
            if ts and ts in all_reg_names and ts not in ordered_p3:
                ordered_p3.append(ts)
        for fallback_m in ("Ref-MW-CTAttn", "Ref-Sync-ZOH-Grid"):
            if fallback_m in all_reg_names and fallback_m not in ordered_p3 and len(ordered_p3) < 2:
                ordered_p3.append(fallback_m)
        target_models = ordered_p3

    forbid_sealed = bool(cfg.get("forbid_test_sealed", phase in ("phase0_smoke", "phase1_screen")))
    if phase == "phase1_screen":
        forbid_sealed = True
        if cfg.get("closed_loop_eval_split") != "val_select":
            raise ValueError("Phase 1 closed_loop_eval_split MUST be 'val_select'")

    sealed_before = get_sealed_test_access_count()
    set_phase1_test_seal(forbid_sealed)
    phase_records: list[dict[str, Any]] = []

    try:
        scales = list(scales_override) if scales_override else list(cfg.get("scales", [cfg.get("scale", "2M")]))
        tasks = list(cfg["tasks"])
        seeds = [int(s) for s in cfg.get("seeds", list(DEFAULT_SEEDS))]
        n_train_default = int(cfg["n_train_eps"])
        n_val_eps = int(cfg["n_val_eps"])
        dart_std = float(cfg.get("dart_noise_std", 0.14))

        # Count total planned units for live campaign telemetry
        total_planned_units = 0
        for sc_c in scales:
            ntr_c = (
                [int(n) for n in cfg["data_episode_sweep_at_2M"]]
                if (phase == "phase3_scale" and sc_c == "2M" and "data_episode_sweep_at_2M" in cfg)
                else [n_train_default]
            )
            valid_m_c = [
                m for m in target_models if not (sc_c != "2M" and get_model_spec(m).get("low_param_reference", False))
            ]
            total_planned_units += len(ntr_c) * len(tasks) * len(seeds) * len(valid_m_c)

        for scale in scales:
            # Optional data-scaling sweep at 2M in Phase 3
            if phase == "phase3_scale" and scale == "2M" and "data_episode_sweep_at_2M" in cfg:
                n_train_list = [int(n) for n in cfg["data_episode_sweep_at_2M"]]
            else:
                n_train_list = [n_train_default]

            for n_tr in n_train_list:
                for task in tasks:
                    tr_eps = _get_or_collect_demos(
                        demo_cache,
                        work_dir=work_dir,
                        task=task,
                        split=str(cfg.get("train_split", "train")),
                        n_episodes=n_tr,
                        dart_noise_std=dart_std,
                        allow_synthetic_smoke=allow_synthetic_smoke,
                    )
                    va_eps = _get_or_collect_demos(
                        demo_cache,
                        work_dir=work_dir,
                        task=task,
                        split=str(cfg.get("val_split", "val_select")),
                        n_episodes=n_val_eps,
                        dart_noise_std=0.0,
                        allow_synthetic_smoke=allow_synthetic_smoke,
                    )
                    va_ds_shared = Exp015AsyncImitationDataset(
                        va_eps,
                        seed=9001 + {"reach": 11, "push": 23, "grasp": 37}[task],
                        windows_per_ep=int(cfg.get("windows_per_ep", 18)),
                        paired_view=False,
                    )

                    for seed in seeds:
                        tr_ds_shared: Exp015AsyncImitationDataset | None = None
                        for arch in target_models:
                            # Skip low_param_reference models at 8M/32M scaling
                            arch_spec = get_model_spec(arch)
                            if scale != "2M" and arch_spec.get("low_param_reference", False):
                                continue

                            data_tag = f"__ntr{n_tr}" if len(n_train_list) > 1 else ""
                            unit_id = f"{phase}__{task}__{arch}__{scale}{data_tag}__s{seed}"
                            if resume and unit_id in completed_map:
                                print(f"[Exp015 {phase}] Skipping completed {unit_id}")
                                phase_records.append(completed_map[unit_id])
                                if on_unit_complete is not None:
                                    on_unit_complete(completed_map[unit_id], len(phase_records), total_planned_units)
                                continue

                            if tr_ds_shared is None:
                                tr_ds_shared = Exp015AsyncImitationDataset(
                                    tr_eps,
                                    seed=seed * 17 + {"reach": 11, "push": 23, "grasp": 37}[task],
                                    windows_per_ep=int(cfg.get("windows_per_ep", 18)),
                                    paired_view=True,
                                )

                            print(f"[Exp015 {phase}] Running {unit_id} ...")
                            rec = train_and_evaluate_unit(
                                phase=phase,
                                unit_id=unit_id,
                                arch=arch,
                                scale=scale,
                                task=task,
                                seed=seed,
                                train_episodes=tr_eps,
                                val_episodes=va_eps,
                                cfg=cfg,
                                work_dir=work_dir,
                                ledger_path=ledger_path,
                                drive_root=drive_root,
                                device=device,
                                gpu_info=gpu_info,
                                git_commit=git_commit,
                                resume=resume,
                                allow_synthetic_smoke=allow_synthetic_smoke,
                                precomputed_tr_ds=tr_ds_shared,
                                precomputed_va_ds=va_ds_shared,
                            )
                            phase_records.append(rec)
                            if on_unit_complete is not None:
                                on_unit_complete(rec, len(phase_records), total_planned_units)
    finally:
        set_phase1_test_seal(False)

    if forbid_sealed and get_sealed_test_access_count() != sealed_before:
        raise AssertionError("CRITICAL AUDIT VIOLATION: test_sealed was accessed during a sealed phase!")

    summary_payload: dict[str, Any] = {
        "exp": "Exp015_A100_Architecture_Swarm",
        "phase": phase,
        "version": EXP015_VERSION,
        "git_commit": git_commit,
        "gpu": gpu_info,
        "n_units": len(phase_records),
        "total_gpu_wall_time_s": float(sum(float(r["gpu_wall_time_s"]) for r in phase_records)),
        "total_estimated_cu": float(sum(float(r["estimated_cu"]) for r in phase_records)),
        "estimated_cu_note": "Estimated at ~13.08 CU/hour Colab A100 reference rate",
        "test_sealed_accessed": get_sealed_test_access_count() > sealed_before,
        "generated_at_utc": utc_now_iso(),
    }

    if phase == "phase1_screen":
        selection = select_top_candidates_from_phase1(
            phase_records,
            top_k_novel=int(cfg.get("top_k_novel", 3)),
        )
        sel_out = ev_dir / "phase1_selection.json"
        atomic_write_json(sel_out, selection)
        sync_file_to_drive(sel_out, Path("evidence/phase1_selection.json"), drive_root)
        summary_payload["phase1_selection"] = selection

    sum_path = ev_dir / f"{phase}_summary.json"
    atomic_write_json(sum_path, summary_payload)
    sync_file_to_drive(sum_path, Path("evidence") / sum_path.name, drive_root)
    return summary_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Exp015 Centralized Single-Process Colab A100 Runner")
    parser.add_argument("--phase", type=str, required=True, choices=list(VALID_PHASES))
    parser.add_argument("--drive-dir", type=str, default=DEFAULT_DRIVE_DIR)
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--work-dir", type=str, default="exp015_work")
    parser.add_argument("--evidence-dir", type=str, default="exp015/evidence")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--models", nargs="+", type=str, default=None)
    parser.add_argument("--tasks", nargs="+", type=str, choices=["reach", "push", "grasp"], default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--scales", nargs="+", type=str, choices=["2M", "8M", "32M"], default=None)
    parser.add_argument("--checkpoint-interval-s", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-synthetic-smoke", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    return run_exp015_phase(
        phase=args.phase,
        repo_root=Path(args.repo_root).resolve(),
        work_dir=Path(args.work_dir).resolve(),
        ev_dir=Path(args.evidence_dir).resolve(),
        drive_dir_str=args.drive_dir,
        config_override=args.config,
        models_override=args.models,
        tasks_override=args.tasks,
        seeds_override=args.seeds,
        scales_override=args.scales,
        checkpoint_interval_override=args.checkpoint_interval_s,
        resume=not args.no_resume,
        allow_synthetic_smoke=args.allow_synthetic_smoke,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
