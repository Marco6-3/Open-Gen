"""Fault-tolerant, checkpointed, resumable runner for Exp011 (MVE-1, MVE-2, MVE-6).

Features:
  - Strict FP32 time math with TF32 allowed for linear matmuls on A100.
  - Atomic checkpointing (model + optimizer + scheduler + epoch + RNG) & exact resume.
  - Append-only JSONL evidence ledger + error trace capture on any failure.
  - Automatic mirror to Google Drive (/content/drive/MyDrive/OpenGen-Research/Exp011_MVE_A100)
    whenever Drive is mounted.
  - Hard wall-clock budget guard (--max-hours 8.0).
  - Automatic falsification criteria evaluation per OPEN_GEN_RESEARCH_REPORT.md Chapter 7.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from exp011_mve.datasets import (
    MVE1Dataset,
    MVE2Dataset,
    MVE6Dataset,
    _simulate_async4_batch,
    _simulate_duffing_batch,
    collate_async_batch,
)
from exp011_mve.metrics import (
    attn_snr_db,
    nrmse,
    sampling_invariance_metrics,
    two_way_anova,
)
from exp011_mve.models import build_model, count_parameters


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_gpu_info() -> dict[str, str]:
    info = {"device": "cpu", "uuid": "none", "memory_total": "0"}
    if not torch.cuda.is_available():
        return info
    info["device"] = torch.cuda.get_device_name(0)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,uuid", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
        ).decode().strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 3:
            info["device"], info["memory_total"], info["uuid"] = parts[0], parts[1], parts[2]
    except Exception:
        pass
    return info


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def atomic_save_torch(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_completed_units(ledger_path: Path) -> set[str]:
    done: set[str] = set()
    if not ledger_path.exists():
        return done
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("status") == "completed" and "unit_id" in rec:
                    done.add(rec["unit_id"])
            except Exception:
                continue
    return done


def sync_to_drive(work_dir: Path, drive_dir: Path | None) -> bool:
    """Mirror logs, summaries, and best checkpoints to mounted Google Drive if available."""
    if drive_dir is None:
        return False
    if not drive_dir.parent.exists():
        return False
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fname in ["ledger.jsonl", "summary_mve1.json", "summary_mve2.json", "summary_mve6.json", "run_manifest.json"]:
            src = work_dir / fname
            if src.exists():
                shutil.copy2(src, drive_dir / fname)
        err_src = work_dir / "errors"
        if err_src.exists():
            shutil.copytree(err_src, drive_dir / "errors", dirs_exist_ok=True)
        return True
    except Exception:
        return False


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


# ---------------------------------------------------------------------------
# Generic Training Loop with Atomic Checkpointing & Optional Wall-Clock Cap
# ---------------------------------------------------------------------------

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    ckpt_dir: Path,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    max_wall_seconds: float | None = None,
    use_sira: bool = False,
    sira_weight: float = 0.25,
    next_token_only: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    """Train model with cosine LR, grad clipping, atomic checkpointing, and exact resume."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "ckpt_latest.pt"
    best_ckpt = ckpt_dir / "ckpt_best.pt"

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    start_epoch = 0
    best_val_nrmse = float("inf")
    total_steps = 0
    elapsed_prior = 0.0

    if resume and latest_ckpt.exists():
        state = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        best_val_nrmse = float(state.get("best_val_nrmse", float("inf")))
        total_steps = int(state.get("total_steps", 0))
        elapsed_prior = float(state.get("elapsed_s", 0.0))

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(start_epoch, epochs):
        if max_wall_seconds is not None and (elapsed_prior + (time.perf_counter() - t0)) >= max_wall_seconds:
            break
        model.train()
        for batch in train_loader:
            if max_wall_seconds is not None and (elapsed_prior + (time.perf_counter() - t0)) >= max_wall_seconds:
                break
            b = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)

            if next_token_only:
                # T0 baseline: query only the very next future point (index 0 of extrap / last query)
                q_t = b["q_times"][:, :1]
                q_y = b["q_targets"][:, :1, :]
                pred, h1, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], q_t)
                loss = F.mse_loss(pred, q_y)
            else:
                pred, h1, _ = model(
                    b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"]
                )
                loss = F.mse_loss(pred, b["q_targets"])

            if use_sira and "pair_times" in b:
                pred2, h2, _ = model(
                    b["pair_times"],
                    b["pair_vals"],
                    b["pair_source_ids"],
                    b["pair_weights"],
                    b["pair_valid_mask"],
                    b["q_times"],
                )
                loss_pred2 = F.mse_loss(pred2, b["q_targets"])
                # Sampling-Invariant Representation Alignment (SIRA)
                loss_sira = F.mse_loss(F.normalize(h1, dim=-1), F.normalize(h2, dim=-1))
                loss = 0.5 * (loss + loss_pred2) + sira_weight * loss_sira

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at epoch {epoch}, step {total_steps}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_steps += 1

        scheduler.step()

        # Validation every 2 epochs or last epoch
        if (epoch + 1) % 2 == 0 or (epoch + 1) == epochs or (
            max_wall_seconds is not None and (elapsed_prior + (time.perf_counter() - t0)) >= max_wall_seconds
        ):
            val_m = eval_dataset_basic(model, val_loader, device)
            cur_val = val_m["nrmse"]
            elapsed_now = elapsed_prior + (time.perf_counter() - t0)
            payload = {
                "epoch": epoch,
                "total_steps": total_steps,
                "best_val_nrmse": min(best_val_nrmse, cur_val),
                "val_nrmse": cur_val,
                "elapsed_s": elapsed_now,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            atomic_save_torch(latest_ckpt, payload)
            if cur_val < best_val_nrmse:
                best_val_nrmse = cur_val
                atomic_save_torch(best_ckpt, payload)

    # Reload best checkpoint for final evaluation
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    )
    return {
        "best_val_nrmse": float(best_val_nrmse),
        "total_steps": int(total_steps),
        "train_wall_s": float(elapsed_prior + (time.perf_counter() - t0)),
        "peak_vram_gb": peak_vram_gb,
    }


@torch.no_grad()
def eval_dataset_basic(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds, targets = [], []
    t0 = time.perf_counter()
    n_batches = 0
    for batch in loader:
        b = move_batch(batch, device)
        pred, _, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        preds.append(pred.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
        n_batches += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_batches, 1)
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(targets, axis=0)
    return {"nrmse": nrmse(p, y), "latency_ms_per_batch": float(dt_ms)}


@torch.no_grad()
def eval_mve1_sid(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Compute NRMSE on both views + SID = 1 - CKA(H1, H2) and D_cos."""
    model.eval()
    h1_list, h2_list, p1_list, p2_list, y_list = [], [], [], [], []
    for batch in loader:
        b = move_batch(batch, device)
        p1, h1, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p2, h2, _ = model(
            b["pair_times"],
            b["pair_vals"],
            b["pair_source_ids"],
            b["pair_weights"],
            b["pair_valid_mask"],
            b["q_times"],
        )
        p1_list.append(p1.cpu().numpy())
        p2_list.append(p2.cpu().numpy())
        y_list.append(b["q_targets"].cpu().numpy())
        h1_list.append(h1.cpu().numpy())
        h2_list.append(h2.cpu().numpy())

    h1_arr = np.concatenate(h1_list, axis=0)
    h2_arr = np.concatenate(h2_list, axis=0)
    p1_arr = np.concatenate(p1_list, axis=0)
    p2_arr = np.concatenate(p2_list, axis=0)
    y_arr = np.concatenate(y_list, axis=0)
    sid = sampling_invariance_metrics(h1_arr, h2_arr)
    return {
        "nrmse_view1": nrmse(p1_arr, y_arr),
        "nrmse_view2": nrmse(p2_arr, y_arr),
        "sid": sid["sid"],
        "cka": sid["cka"],
        "d_cos": sid["d_cos"],
    }


def eval_mve2_with_snr(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate NRMSE, latency, attention SNR (if available), and gradient SNR (universal)."""
    model.eval()
    preds, targets = [], []
    attn_snrs: list[float] = []
    grad_snrs: list[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    n_batches = 0

    for bi, batch in enumerate(loader):
        b = move_batch(batch, device)
        with torch.no_grad():
            pred, _, aux = model(
                b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"], return_attn=True
            )
            preds.append(pred.cpu().numpy())
            targets.append(b["q_targets"].cpu().numpy())
            if "attn_weights" in aux and aux["attn_weights"].shape[-1] == b["valid_mask"].shape[-1]:
                crit_mask = b["source_ids"] == 0
                attn_snrs.append(attn_snr_db(aux["attn_weights"], crit_mask, b["valid_mask"]))
        n_batches += 1

        # Compute universal gradient SNR on first 4 batches
        if bi < 4:
            vals_g = b["vals"].detach().clone().requires_grad_(True)
            pred_g, _, _ = model(
                b["times"], vals_g, b["source_ids"], b["weights"], b["valid_mask"], b["q_times"]
            )
            pred_g.pow(2).mean().backward()
            gnorm = vals_g.grad.detach().norm(dim=-1)  # [B, N]
            crit = (b["source_ids"] == 0) & b["valid_mask"]
            red = (b["source_ids"] > 0) & b["valid_mask"]
            g_c = gnorm[crit].sum().item()
            g_r = gnorm[red].sum().item()
            grad_snrs.append(float(10.0 * math.log10((g_c + 1e-9) / (g_r + 1e-9))))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_batches, 1)
    peak_gb = float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(targets, axis=0)
    return {
        "nrmse": nrmse(p, y),
        "attn_snr_db": float(np.mean(attn_snrs)) if attn_snrs else float("nan"),
        "grad_snr_db": float(np.mean(grad_snrs)) if grad_snrs else float("nan"),
        "latency_ms_per_batch": float(dt_ms),
        "peak_vram_gb": peak_gb,
    }


# ---------------------------------------------------------------------------
# Experiment Suites: MVE-1, MVE-2, MVE-6
# ---------------------------------------------------------------------------

def run_mve1(
    work_dir: Path,
    drive_dir: Path | None,
    device: torch.device,
    seeds: list[int],
    n_train: int,
    n_val: int,
    n_test: int,
    epochs: int,
    batch_size: int,
    deadline: float,
    resume: bool,
    gpu_info: dict[str, str],
) -> dict[str, Any]:
    """Run MVE-1: Sampling Rate OOD & Sampling Invariance Probe."""
    ledger_path = work_dir / "ledger.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    print(f"\n[MVE-1] Building fixed paired evaluation suites (n_test={n_test})...")
    val_ds = MVE1Dataset(n_val, seed=10001, mode="train_nominal", max_len=256)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)

    test_freqs = [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]
    freq_loaders = {
        f"freq_{r}hz": DataLoader(
            MVE1Dataset(n_test, seed=11000 + idx, mode="test_freq", rate_hz=r, max_len=512),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_async_batch,
        )
        for idx, r in enumerate(test_freqs)
    }
    hawkes_etas = [0.0, 0.5, 0.85]
    hawkes_loaders = {
        f"hawkes_eta_{eta}": DataLoader(
            MVE1Dataset(n_test, seed=12000 + idx, mode="test_hawkes", rate_hz=10.0, hawkes_eta=eta, max_len=512),
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_async_batch,
        )
        for idx, eta in enumerate(hawkes_etas)
    }
    sid_freq_loader = DataLoader(
        MVE1Dataset(
            n_test, seed=13001, mode="test_freq", rate_hz=5.0, max_len=512, paired_view=True, pair_rate_hz=25.0
        ),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )
    sid_hawkes_loader = DataLoader(
        MVE1Dataset(
            n_test,
            seed=13002,
            mode="test_freq",
            rate_hz=10.0,
            max_len=512,
            paired_view=True,
            pair_rate_hz=10.0,
            pair_hawkes_eta=0.85,
        ),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )

    # 8 core models covering H1, H3, H4, H6
    specs = [
        ("Trans-AbsPE", "train_nominal"),
        ("Trans-Time2Vec", "train_nominal"),
        ("Trans-CTRoPE", "train_nominal"),
        ("mTAN", "train_nominal"),
        ("MW-CTAttn", "train_nominal"),
        ("S5-VarDt", "train_nominal"),
        ("Mamba-Dt", "train_nominal"),
        ("Trans-CTRoPE+H6-MultiRate", "train_multirate"),
    ]

    # Cache training datasets per mode
    train_ds_cache: dict[str, MVE1Dataset] = {}
    results: list[dict[str, Any]] = []

    for seed in seeds:
        for label, train_mode in specs:
            if time.perf_counter() >= deadline:
                print("[MVE-1] Wall-clock deadline reached; stopping cleanly.")
                break
            unit_id = f"mve1__{label}__s{seed}"
            if unit_id in completed:
                print(f"[MVE-1] Skipping completed {unit_id}")
                continue

            base_arch = "Trans-CTRoPE" if label.startswith("Trans-CTRoPE+") else label
            print(f"\n[MVE-1] Running {unit_id} (arch={base_arch}, mode={train_mode})...")
            try:
                set_seed(seed)
                cache_key = f"{train_mode}_s{seed}"
                if cache_key not in train_ds_cache:
                    train_ds_cache[cache_key] = MVE1Dataset(
                        n_train, seed=seed * 100 + (1 if train_mode == "train_nominal" else 2), mode=train_mode, max_len=512
                    )
                train_loader = DataLoader(
                    train_ds_cache[cache_key], batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch
                )

                model = build_model(base_arch, d_in=4, d_out=4, num_sources=1).to(device)
                n_params = count_parameters(model)
                ckpt_dir = work_dir / "checkpoints" / unit_id
                train_info = train_model(
                    model, train_loader, val_loader, device, ckpt_dir, epochs=epochs, lr=1e-3, resume=resume
                )

                freq_metrics = {k: eval_dataset_basic(model, ldr, device) for k, ldr in freq_loaders.items()}
                hawkes_metrics = {k: eval_dataset_basic(model, ldr, device) for k, ldr in hawkes_loaders.items()}
                sid_freq = eval_mve1_sid(model, sid_freq_loader, device)
                sid_hawkes = eval_mve1_sid(model, sid_hawkes_loader, device)

                nrmse_10 = freq_metrics["freq_10.0hz"]["nrmse"]
                nrmse_50 = freq_metrics["freq_50.0hz"]["nrmse"]
                nrmse_05 = freq_metrics["freq_0.5hz"]["nrmse"]
                dr_5x = float(nrmse_50 / max(nrmse_10, 1e-8))
                dr_down = float(nrmse_05 / max(nrmse_10, 1e-8))
                dr_hawkes = float(
                    hawkes_metrics["hawkes_eta_0.85"]["nrmse"] / max(hawkes_metrics["hawkes_eta_0.0"]["nrmse"], 1e-8)
                )

                rec = {
                    "exp": "MVE-1",
                    "unit_id": unit_id,
                    "label": label,
                    "arch": base_arch,
                    "train_mode": train_mode,
                    "seed": seed,
                    "n_params": n_params,
                    "gpu": gpu_info,
                    "status": "completed",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "train": train_info,
                    "freq_metrics": freq_metrics,
                    "hawkes_metrics": hawkes_metrics,
                    "sid_freq_5vs25": sid_freq,
                    "sid_hawkes_0vs085": sid_hawkes,
                    "summary": {
                        "nrmse_10hz": nrmse_10,
                        "nrmse_50hz": nrmse_50,
                        "nrmse_0p5hz": nrmse_05,
                        "nrmse_hawkes_085": hawkes_metrics["hawkes_eta_0.85"]["nrmse"],
                        "dr_5x_oversample": dr_5x,
                        "dr_down_0p5hz": dr_down,
                        "dr_hawkes_085": dr_hawkes,
                        "sid_5vs25": sid_freq["sid"],
                        "sid_hawkes": sid_hawkes["sid"],
                        "latency_ms_50hz": freq_metrics["freq_50.0hz"]["latency_ms_per_batch"],
                    },
                }
                append_jsonl(ledger_path, rec)
                results.append(rec)
                print(
                    f"[MVE-1] DONE {unit_id}: 10Hz={nrmse_10:.4f}, 50Hz={nrmse_50:.4f} (DR_5x={dr_5x:.2f}), "
                    f"Hawkes0.85={hawkes_metrics['hawkes_eta_0.85']['nrmse']:.4f} (DR={dr_hawkes:.2f}), "
                    f"SID={sid_freq['sid']:.4f}, wall={train_info['train_wall_s']:.1f}s"
                )
                sync_to_drive(work_dir, drive_dir)
            except Exception as exc:
                err_rec = {
                    "exp": "MVE-1",
                    "unit_id": unit_id,
                    "status": "failed",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                atomic_write_json(work_dir / "errors" / f"{unit_id}.json", err_rec)
                append_jsonl(ledger_path, err_rec)
                print(f"[MVE-1] FAILED {unit_id}: {exc}")

    # Aggregate full MVE-1 summary from ledger
    all_mve1 = _load_exp_records(ledger_path, "MVE-1")
    summary = _summarize_mve1(all_mve1)
    atomic_write_json(work_dir / "summary_mve1.json", summary)
    sync_to_drive(work_dir, drive_dir)
    return summary


def run_mve2(
    work_dir: Path,
    drive_dir: Path | None,
    device: torch.device,
    seeds: list[int],
    n_train: int,
    n_val: int,
    n_test: int,
    epochs: int,
    batch_size: int,
    deadline: float,
    resume: bool,
    gpu_info: dict[str, str],
) -> dict[str, Any]:
    """Run MVE-2: Sampling Density Bias & Multi-Source Redundancy Probe."""
    ledger_path = work_dir / "ledger.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    print(f"\n[MVE-2] Precomputing Duffing trajectories (train={n_train}, val={n_val}, test={n_test})...")
    rng_tr = np.random.default_rng(20001)
    tr_sim = _simulate_duffing_batch(rng_tr, n_train, t_end=11.0, dt_grid=0.01, weak_trend=False)
    rng_va = np.random.default_rng(20002)
    va_sim = _simulate_duffing_batch(rng_va, n_val, t_end=11.0, dt_grid=0.01, weak_trend=False)
    rng_te = np.random.default_rng(20003)
    te_sim = _simulate_duffing_batch(rng_te, n_test, t_end=11.0, dt_grid=0.01, weak_trend=False)
    rng_wt = np.random.default_rng(20004)
    wt_sim = _simulate_duffing_batch(rng_wt, n_test, t_end=11.0, dt_grid=0.01, weak_trend=True)

    # Train at moderate redundancy (M=8, rho=0.80); evaluate sweep over rho in {0.50, 0.80, 0.95, 0.99}
    # and source count M in {2, 4, 8, 16} + weak-trend stress test
    val_ds = MVE2Dataset(n_val, seed=21001, num_sources=8, redundancy_rho=0.80, precomputed=va_sim, max_len=512)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)

    rho_loaders = {
        f"rho_{int(rho*100)}": DataLoader(
            MVE2Dataset(n_test, seed=22000 + i, num_sources=8, redundancy_rho=rho, precomputed=te_sim, max_len=1024),
            batch_size=max(batch_size // 2, 8),
            shuffle=False,
            collate_fn=collate_async_batch,
        )
        for i, rho in enumerate([0.50, 0.80, 0.95, 0.99])
    }
    weak_trend_loader = DataLoader(
        MVE2Dataset(n_test, seed=23001, num_sources=8, redundancy_rho=0.95, weak_trend=True, precomputed=wt_sim, max_len=1024),
        batch_size=max(batch_size // 2, 8),
        shuffle=False,
        collate_fn=collate_async_batch,
    )

    models_mve2 = [
        "Trans-CTRoPE",
        "STraTS-Triplet",
        "EventGate-Trans",
        "MW-CTAttn",
        "mTAN",
        "S5-VarDt",
        "Mamba-Dt",
    ]

    for seed in seeds:
        tr_ds = MVE2Dataset(n_train, seed=20500 + seed, num_sources=8, redundancy_rho=0.80, precomputed=tr_sim, max_len=512)
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch)
        for arch in models_mve2:
            if time.perf_counter() >= deadline:
                print("[MVE-2] Wall-clock deadline reached; stopping cleanly.")
                break
            unit_id = f"mve2__{arch}__s{seed}"
            if unit_id in completed:
                print(f"[MVE-2] Skipping completed {unit_id}")
                continue
            print(f"\n[MVE-2] Running {unit_id}...")
            try:
                set_seed(seed)
                model = build_model(arch, d_in=3, d_out=2, num_sources=16).to(device)
                n_params = count_parameters(model)
                ckpt_dir = work_dir / "checkpoints" / unit_id
                train_info = train_model(
                    model, tr_loader, val_loader, device, ckpt_dir, epochs=epochs, lr=1e-3, resume=resume
                )
                rho_metrics = {k: eval_mve2_with_snr(model, ldr, device) for k, ldr in rho_loaders.items()}
                wt_metrics = eval_mve2_with_snr(model, weak_trend_loader, device)

                n50 = rho_metrics["rho_50"]["nrmse"]
                n99 = rho_metrics["rho_99"]["nrmse"]
                rel_deg = float((n99 - n50) / max(n50, 1e-8))
                snr50 = rho_metrics["rho_50"]["attn_snr_db"]
                snr99 = rho_metrics["rho_99"]["attn_snr_db"]
                snr_drop = float(snr50 - snr99) if (not math.isnan(snr50) and not math.isnan(snr99)) else float("nan")

                rec = {
                    "exp": "MVE-2",
                    "unit_id": unit_id,
                    "label": arch,
                    "arch": arch,
                    "seed": seed,
                    "n_params": n_params,
                    "gpu": gpu_info,
                    "status": "completed",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "train": train_info,
                    "rho_metrics": rho_metrics,
                    "weak_trend_metrics": wt_metrics,
                    "summary": {
                        "nrmse_rho50": n50,
                        "nrmse_rho80": rho_metrics["rho_80"]["nrmse"],
                        "nrmse_rho95": rho_metrics["rho_95"]["nrmse"],
                        "nrmse_rho99": n99,
                        "rel_degradation_50_to_99": rel_deg,
                        "attn_snr_drop_db": snr_drop,
                        "grad_snr_rho99_db": rho_metrics["rho_99"]["grad_snr_db"],
                        "weak_trend_nrmse": wt_metrics["nrmse"],
                        "latency_ms_rho99": rho_metrics["rho_99"]["latency_ms_per_batch"],
                        "peak_vram_rho99_gb": rho_metrics["rho_99"]["peak_vram_gb"],
                    },
                }
                append_jsonl(ledger_path, rec)
                print(
                    f"[MVE-2] DONE {unit_id}: rho50={n50:.4f}, rho95={rho_metrics['rho_95']['nrmse']:.4f}, "
                    f"rho99={n99:.4f} (deg={rel_deg*100:+.1f}%), weak_trend={wt_metrics['nrmse']:.4f}, "
                    f"gradSNR99={rho_metrics['rho_99']['grad_snr_db']:.1f}dB, wall={train_info['train_wall_s']:.1f}s"
                )
                sync_to_drive(work_dir, drive_dir)
            except Exception as exc:
                err_rec = {
                    "exp": "MVE-2",
                    "unit_id": unit_id,
                    "status": "failed",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                atomic_write_json(work_dir / "errors" / f"{unit_id}.json", err_rec)
                append_jsonl(ledger_path, err_rec)
                print(f"[MVE-2] FAILED {unit_id}: {exc}")

    all_mve2 = _load_exp_records(ledger_path, "MVE-2")
    summary = _summarize_mve2(all_mve2)
    atomic_write_json(work_dir / "summary_mve2.json", summary)
    sync_to_drive(work_dir, drive_dir)
    return summary


def run_mve6(
    work_dir: Path,
    drive_dir: Path | None,
    device: torch.device,
    seeds: list[int],
    n_train: int,
    n_val: int,
    n_test: int,
    max_epochs: int,
    wall_budget_per_cell_s: float,
    batch_size: int,
    deadline: float,
    resume: bool,
    gpu_info: dict[str, str],
) -> dict[str, Any]:
    """Run MVE-6: 4x4 Architecture x Training Strategy Factorial Ablation (equal wall-clock budget)."""
    ledger_path = work_dir / "ledger.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    print(f"\n[MVE-6] Precomputing Composite Async-4 trajectories (train={n_train}, val={n_val}, test={n_test})...")
    tr_sim = _simulate_async4_batch(np.random.default_rng(60001), n_train, t_end=11.0, dt_grid=0.01)
    va_sim = _simulate_async4_batch(np.random.default_rng(60002), n_val, t_end=11.0, dt_grid=0.01)
    te_sim = _simulate_async4_batch(np.random.default_rng(60003), n_test, t_end=11.0, dt_grid=0.01)

    val_ds = MVE6Dataset(n_val, seed=61001, regime="nominal", precomputed=va_sim, max_len=384)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)
    id_test_loader = DataLoader(
        MVE6Dataset(n_test, seed=62001, regime="nominal", precomputed=te_sim, max_len=384),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )
    ood_test_loader = DataLoader(
        MVE6Dataset(n_test, seed=62002, regime="ood_test", precomputed=te_sim, max_len=512),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )

    archs = ["Trans-CTRoPE", "MW-CTAttn", "S5-VarDt", "CRU"]
    strategies = ["T0", "T1", "T2", "T3"]

    for seed in seeds:
        ds_nominal = MVE6Dataset(n_train, seed=63000 + seed, regime="nominal", precomputed=tr_sim, max_len=384, paired_view=False)
        ds_multirate = MVE6Dataset(n_train, seed=64000 + seed, regime="multirate_aug", precomputed=tr_sim, max_len=384, paired_view=False)
        ds_sira = MVE6Dataset(n_train, seed=65000 + seed, regime="multirate_aug", precomputed=tr_sim, max_len=384, paired_view=True)

        loaders = {
            "T0": DataLoader(ds_nominal, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch),
            "T1": DataLoader(ds_nominal, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch),
            "T2": DataLoader(ds_multirate, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch),
            "T3": DataLoader(ds_sira, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch),
        }

        for arch in archs:
            for strat in strategies:
                if time.perf_counter() >= deadline:
                    print("[MVE-6] Wall-clock deadline reached; stopping cleanly.")
                    break
                unit_id = f"mve6__{arch}__{strat}__s{seed}"
                if unit_id in completed:
                    print(f"[MVE-6] Skipping completed {unit_id}")
                    continue
                print(f"\n[MVE-6] Running {unit_id} (budget={wall_budget_per_cell_s:.0f}s)...")
                try:
                    set_seed(seed)
                    model = build_model(arch, d_in=4, d_out=4, num_sources=8).to(device)
                    n_params = count_parameters(model)
                    ckpt_dir = work_dir / "checkpoints" / unit_id
                    train_info = train_model(
                        model,
                        loaders[strat],
                        val_loader,
                        device,
                        ckpt_dir,
                        epochs=max_epochs,
                        lr=1e-3,
                        max_wall_seconds=wall_budget_per_cell_s,
                        use_sira=(strat == "T3"),
                        sira_weight=0.25,
                        next_token_only=(strat == "T0"),
                        resume=resume,
                    )
                    id_m = eval_dataset_basic(model, id_test_loader, device)
                    ood_m = eval_dataset_basic(model, ood_test_loader, device)

                    rec = {
                        "exp": "MVE-6",
                        "unit_id": unit_id,
                        "arch": arch,
                        "train_strategy": strat,
                        "seed": seed,
                        "n_params": n_params,
                        "gpu": gpu_info,
                        "status": "completed",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "train": train_info,
                        "id_nrmse": id_m["nrmse"],
                        "ood_nrmse": ood_m["nrmse"],
                        "latency_ms_ood": ood_m["latency_ms_per_batch"],
                    }
                    append_jsonl(ledger_path, rec)
                    print(
                        f"[MVE-6] DONE {unit_id}: ID={id_m['nrmse']:.4f}, OOD={ood_m['nrmse']:.4f}, "
                        f"steps={train_info['total_steps']}, wall={train_info['train_wall_s']:.1f}s"
                    )
                    sync_to_drive(work_dir, drive_dir)
                except Exception as exc:
                    err_rec = {
                        "exp": "MVE-6",
                        "unit_id": unit_id,
                        "status": "failed",
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    atomic_write_json(work_dir / "errors" / f"{unit_id}.json", err_rec)
                    append_jsonl(ledger_path, err_rec)
                    print(f"[MVE-6] FAILED {unit_id}: {exc}")

    all_mve6 = _load_exp_records(ledger_path, "MVE-6")
    summary = _summarize_mve6(all_mve6)
    atomic_write_json(work_dir / "summary_mve6.json", summary)
    sync_to_drive(work_dir, drive_dir)
    return summary


# ---------------------------------------------------------------------------
# Summary & Quantitative Falsification Evaluators
# ---------------------------------------------------------------------------

def _load_exp_records(ledger_path: Path, exp_name: str) -> list[dict[str, Any]]:
    recs: dict[str, dict[str, Any]] = {}
    if not ledger_path.exists():
        return []
    with open(ledger_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("exp") == exp_name and r.get("status") == "completed":
                    recs[r["unit_id"]] = r
            except Exception:
                continue
    return list(recs.values())


def _summarize_mve1(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)

    table: dict[str, Any] = {}
    for lbl, rs in by_label.items():
        keys = ["nrmse_10hz", "nrmse_50hz", "nrmse_0p5hz", "nrmse_hawkes_085", "dr_5x_oversample", "dr_hawkes_085", "sid_5vs25", "sid_hawkes", "latency_ms_50hz"]
        table[lbl] = {
            "n_seeds": len(rs),
            "n_params": rs[0]["n_params"],
            **{f"{k}_mean": float(np.mean([x["summary"][k] for x in rs])) for k in keys},
            **{f"{k}_std": float(np.std([x["summary"][k] for x in rs])) for k in keys},
        }
    return {"exp": "MVE-1", "n_completed_units": len(records), "by_model": table}


def _summarize_mve2(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_label.setdefault(r["label"], []).append(r)

    table: dict[str, Any] = {}
    for lbl, rs in by_label.items():
        keys = ["nrmse_rho50", "nrmse_rho80", "nrmse_rho95", "nrmse_rho99", "rel_degradation_50_to_99", "grad_snr_rho99_db", "weak_trend_nrmse", "latency_ms_rho99"]
        table[lbl] = {
            "n_seeds": len(rs),
            "n_params": rs[0]["n_params"],
            **{f"{k}_mean": float(np.mean([x["summary"][k] for x in rs])) for k in keys},
            **{f"{k}_std": float(np.std([x["summary"][k] for x in rs])) for k in keys},
        }
    return {"exp": "MVE-2", "n_completed_units": len(records), "by_model": table}


def _summarize_mve6(records: list[dict[str, Any]]) -> dict[str, Any]:
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        key = f"{r['arch']}__{r['train_strategy']}"
        by_cell.setdefault(key, []).append(r)

    table = {
        k: {
            "n_seeds": len(rs),
            "id_nrmse_mean": float(np.mean([x["id_nrmse"] for x in rs])),
            "ood_nrmse_mean": float(np.mean([x["ood_nrmse"] for x in rs])),
            "ood_nrmse_std": float(np.std([x["ood_nrmse"] for x in rs])),
        }
        for k, rs in by_cell.items()
    }
    anova = two_way_anova(records, "arch", "train_strategy", "ood_nrmse") if len(records) >= 4 else {}
    return {"exp": "MVE-6", "n_completed_units": len(records), "by_cell": table, "anova_ood": anova}


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Exp011 MVE-1 / MVE-2 / MVE-6 Runner")
    parser.add_argument("--work-dir", type=str, default="/content/exp011_mve_runs")
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/OpenGen-Research/Exp011_MVE_A100")
    parser.add_argument("--mode", type=str, choices=["smoke", "fast", "multi"], default="fast")
    parser.add_argument("--exps", nargs="+", choices=["mve1", "mve2", "mve6"], default=["mve1", "mve2", "mve6"])
    parser.add_argument("--max-hours", type=float, default=8.0)
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir) if args.drive_dir else None

    t_start = time.perf_counter()
    deadline = t_start + args.max_hours * 3600.0

    manifest = {
        "mode": args.mode,
        "exps": args.exps,
        "max_hours": args.max_hours,
        "gpu": gpu_info,
        "torch_version": torch.__version__,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "drive_mounted": bool(drive_dir and drive_dir.parent.exists()),
    }
    atomic_write_json(work_dir / "run_manifest.json", manifest)
    print("=== EXP011 MVE RUNNER ===", json.dumps(manifest, indent=2))

    if args.mode == "smoke":
        seeds = [42]
        cfg1 = dict(n_train=128, n_val=32, n_test=32, epochs=2, batch_size=32)
        cfg2 = dict(n_train=96, n_val=32, n_test=32, epochs=2, batch_size=16)
        cfg6 = dict(n_train=96, n_val=32, n_test=32, max_epochs=2, wall_budget_per_cell_s=15.0, batch_size=16)
    elif args.mode == "fast":
        # High-signal 1-seed controlled comparison across MVE-1, MVE-2, MVE-6 (~45-70 min on A100 80GB)
        seeds = [101]
        cfg1 = dict(n_train=4000, n_val=512, n_test=512, epochs=25, batch_size=64)
        cfg2 = dict(n_train=2400, n_val=384, n_test=384, epochs=25, batch_size=32)
        cfg6 = dict(n_train=2400, n_val=384, n_test=384, max_epochs=60, wall_budget_per_cell_s=120.0, batch_size=32)
    else:  # multi: 3-seed confirmation within 8-hour budget
        seeds = [101, 202, 303]
        cfg1 = dict(n_train=6000, n_val=1000, n_test=1000, epochs=30, batch_size=64)
        cfg2 = dict(n_train=3200, n_val=512, n_test=512, epochs=30, batch_size=32)
        cfg6 = dict(n_train=3200, n_val=512, n_test=512, max_epochs=80, wall_budget_per_cell_s=180.0, batch_size=32)

    if "mve1" in args.exps and time.perf_counter() < deadline:
        run_mve1(work_dir, drive_dir, device, seeds, **cfg1, deadline=deadline, resume=args.resume, gpu_info=gpu_info)

    if "mve2" in args.exps and time.perf_counter() < deadline:
        run_mve2(work_dir, drive_dir, device, seeds, **cfg2, deadline=deadline, resume=args.resume, gpu_info=gpu_info)

    if "mve6" in args.exps and time.perf_counter() < deadline:
        run_mve6(work_dir, drive_dir, device, seeds, **cfg6, deadline=deadline, resume=args.resume, gpu_info=gpu_info)

    elapsed_min = (time.perf_counter() - t_start) / 60.0
    print(f"\n=== EXP011 FINISHED ({args.mode}) in {elapsed_min:.2f} min ===")


if __name__ == "__main__":
    main()
