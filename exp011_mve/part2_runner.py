"""Fault-tolerant, checkpointed, Drive-synced runner for Exp011 Part 2 (MVE-3, MVE-4, MVE-5, MVE-1B).

Directly mirrors every completed unit's ledger & summaries to mounted Google Drive
(/content/drive/MyDrive/OpenGen-Research/Exp011_MVE_A100) so progress is 100% safe even if the
user shuts down their local PC.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp011_mve.datasets import MVE1Dataset, collate_async_batch
from exp011_mve.metrics import nrmse
from exp011_mve.models import count_parameters
from exp011_mve.part2_datasets import (
    MVE3Dataset,
    MVE4Dataset,
    MVE5Dataset,
    _simulate_mve3_coupled_batch,
    _simulate_mve4_level,
)
from exp011_mve.part2_models import build_part2_model
from exp011_mve.runner import (
    append_jsonl,
    atomic_write_json,
    eval_dataset_basic,
    eval_mve1_sid,
    get_gpu_info,
    load_completed_units,
    move_batch,
    set_seed,
    train_model,
)


def sync_part2_to_drive(work_dir: Path, drive_dir: Path | None) -> bool:
    if drive_dir is None or not drive_dir.parent.exists():
        return False
    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fn in [
            "ledger_part2.jsonl",
            "summary_mve3.json",
            "summary_mve4.json",
            "summary_mve5.json",
            "summary_mve1b.json",
            "run_manifest_part2.json",
            "runner_part2.log",
        ]:
            src = work_dir / fn
            if src.exists():
                shutil.copy2(src, drive_dir / fn)
        err_src = work_dir / "errors_part2"
        if err_src.exists():
            shutil.copytree(err_src, drive_dir / "errors_part2", dirs_exist_ok=True)
        return True
    except Exception:
        return False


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


# ---------------------------------------------------------------------------
# Specialized Evaluators (MVE-3 divergence, MVE-4 VPT, MVE-5 GP + Ridge R^2)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_mve3_safe(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate MVE-3 while explicitly measuring numerical divergence / NaN rate on negative dt."""
    model.eval()
    preds, targets = [], []
    n_nan_batches = 0
    n_total = 0
    total_neg_dt = 0
    t0 = time.perf_counter()
    for batch in loader:
        b = move_batch(batch, device)
        pred, _, aux = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        n_total += 1
        total_neg_dt += int(aux.get("n_neg_dt", 0))
        if not torch.isfinite(pred).all() or pred.abs().max().item() > 1e4:
            n_nan_batches += 1
            pred = torch.nan_to_num(pred, nan=0.0, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        preds.append(pred.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(n_total, 1)
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(targets, axis=0)
    return {
        "nrmse": nrmse(p, y),
        "divergence_rate": float(n_nan_batches / max(n_total, 1)),
        "total_neg_dt": int(total_neg_dt),
        "latency_ms_per_batch": float(dt_ms),
    }


@torch.no_grad()
def eval_mve4_vpt(model: torch.nn.Module, loader: DataLoader, device: torch.device, t_obs_end: float = 4.0) -> dict[str, float]:
    """Compute overall NRMSE and Valid Prediction Time (VPT: first query time where NRMSE > 0.2)."""
    model.eval()
    preds, targets, qts = [], [], []
    for batch in loader:
        b = move_batch(batch, device)
        pred, _, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        preds.append(pred.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
        qts.append(b["q_times"].cpu().numpy())
    p = np.concatenate(preds, axis=0)  # [N, Q, D]
    y = np.concatenate(targets, axis=0)
    qt = np.concatenate(qts, axis=0)  # [N, Q]

    overall = nrmse(p, y)
    # Per-horizon NRMSE across Q query points
    q_mean_t = qt.mean(axis=0) - t_obs_end
    std_y = float(np.std(y)) + 1e-8
    vpt = float(q_mean_t[-1])
    for qi in range(p.shape[1]):
        err_q = float(np.sqrt(np.mean((p[:, qi, :] - y[:, qi, :]) ** 2))) / std_y
        if err_q > 0.20:
            vpt = float(q_mean_t[qi])
            break
    return {"nrmse": overall, "vpt_s": vpt}


def eval_rbf_gp_baseline(ds: MVE5Dataset, lengthscale: float = 0.6, noise: float = 1e-3) -> float:
    """Exact analytical RBF Gaussian Process regression baseline for MVE-5."""
    preds, targets = [], []
    for i in range(len(ds)):
        t_obs = ds.obs_times[i]
        y_obs = ds.obs_vals[i]  # [K, 2]
        t_q = ds.q_times[i]
        k_oo = np.exp(-0.5 * ((t_obs[:, None] - t_obs[None, :]) / lengthscale) ** 2) + noise * np.eye(len(t_obs))
        k_qo = np.exp(-0.5 * ((t_q[:, None] - t_obs[None, :]) / lengthscale) ** 2)
        alpha = np.linalg.solve(k_oo, y_obs)
        preds.append(k_qo @ alpha)
        targets.append(ds.q_targets[i])
    return nrmse(np.asarray(preds), np.asarray(targets))


@torch.no_grad()
def eval_mve5_icl_and_probe(
    model: torch.nn.Module,
    loader: DataLoader,
    thetas: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate MVE-5 NRMSE + Ridge linear probe R^2 recovering hidden physical params theta*."""
    model.eval()
    preds, targets, h_list = [], [], []
    for batch in loader:
        b = move_batch(batch, device)
        pred, h_q, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        preds.append(pred.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
        # Pool representation over queries -> [B, D]
        h_list.append(h_q.mean(dim=1).cpu().numpy())
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(targets, axis=0)
    H = np.concatenate(h_list, axis=0)  # [N, D]

    # 70/30 split Ridge regression probe for true theta = [omega0, zeta, beta, A]
    n = len(H)
    n_tr = int(0.7 * n)
    X_tr, X_te = H[:n_tr], H[n_tr:]
    Y_tr, Y_te = thetas[:n_tr], thetas[n_tr:]
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = (X_tr - mu_x) / sd_x
    X_te_n = (X_te - mu_x) / sd_x

    # Closed-form Ridge with simple alpha selection
    best_r2 = -1e9
    r2_omega0 = -1e9
    for alpha in [1.0, 10.0, 100.0]:
        d = X_tr_n.shape[1]
        W = np.linalg.solve(X_tr_n.T @ X_tr_n + alpha * np.eye(d), X_tr_n.T @ (Y_tr - Y_tr.mean(axis=0, keepdims=True)))
        Y_hat = X_te_n @ W + Y_tr.mean(axis=0, keepdims=True)
        ss_res = np.sum((Y_te - Y_hat) ** 2, axis=0)
        ss_tot = np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
        r2_per_dim = 1.0 - ss_res / ss_tot
        mean_r2 = float(np.mean(r2_per_dim))
        if mean_r2 > best_r2:
            best_r2 = mean_r2
            r2_omega0 = float(r2_per_dim[0])
    return {"nrmse": nrmse(p, y), "probe_r2_mean": best_r2, "probe_r2_omega0": r2_omega0}


# ---------------------------------------------------------------------------
# Suite Runners: MVE-3, MVE-4, MVE-5, MVE-1B
# ---------------------------------------------------------------------------

def run_mve3(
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
    ledger_path = work_dir / "ledger_part2.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    print(f"\n[MVE-3] Precomputing 4D coupled trajectories (train={n_train}, val={n_val}, test={n_test})...")
    tr_sim = _simulate_mve3_coupled_batch(np.random.default_rng(30001), n_train)
    va_sim = _simulate_mve3_coupled_batch(np.random.default_rng(30002), n_val)
    te_sim = _simulate_mve3_coupled_batch(np.random.default_rng(30003), n_test)

    specs = [
        ("Trans-CTRoPE(t_obs)", "Trans-CTRoPE", False, False),
        ("Trans-CTRoPE(t_obs,t_arr)", "Trans-CTRoPE-DualTime", True, False),
        ("MW-CTAttn(t_obs,t_arr)", "MW-CTAttn-DualTime", True, False),
        ("S5-VarDt(stream)", "S5-VarDt-Stream", False, False),
        ("Mamba-Dt(stream)", "Mamba-Dt-Stream", False, False),
        ("Trans-CTRoPE+H6-LatencyAug", "Trans-CTRoPE-DualTime", True, True),
    ]

    for seed in seeds:
        for label, arch_key, dual_time, lat_aug in specs:
            if time.perf_counter() >= deadline:
                break
            unit_id = f"mve3__{label}__s{seed}"
            if unit_id in completed:
                print(f"[MVE-3] Skipping completed {unit_id}")
                continue
            print(f"\n[MVE-3] Running {unit_id}...")
            try:
                set_seed(seed)
                # Train in ordered (p_ooo=0) unless H6-LatencyAug
                tr_ds = MVE3Dataset(n_train, seed=31000 + seed, p_ooo=0.0, latency_aug=lat_aug, dual_time=dual_time, precomputed=tr_sim)
                va_ds = MVE3Dataset(n_val, seed=31500, p_ooo=0.0, dual_time=dual_time, precomputed=va_sim)
                tr_ldr = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch)
                va_ldr = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)

                model = build_part2_model(arch_key, d_in=4, d_out=4, num_sources=8).to(device)
                n_params = count_parameters(model)
                train_info = train_model(
                    model, tr_ldr, va_ldr, device, work_dir / "checkpoints_p2" / unit_id, epochs=epochs, lr=1e-3, resume=resume
                )

                # Test sweeps: OOO ratio, Jitter, Quantization
                ooo_res = {}
                for p_ooo in [0.0, 0.1, 0.3, 0.5]:
                    ldr = DataLoader(
                        MVE3Dataset(n_test, seed=32000 + int(p_ooo * 100), p_ooo=p_ooo, dual_time=dual_time, precomputed=te_sim),
                        batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch,
                    )
                    ooo_res[f"ooo_{int(p_ooo*100)}"] = eval_mve3_safe(model, ldr, device)

                jit_res = {}
                for jr in [0.15, 0.30]:
                    ldr = DataLoader(
                        MVE3Dataset(n_test, seed=33000 + int(jr * 100), p_ooo=0.0, jitter_ratio=jr, dual_time=dual_time, precomputed=te_sim),
                        batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch,
                    )
                    jit_res[f"jitter_{int(jr*100)}"] = eval_mve3_safe(model, ldr, device)

                q_res = {}
                for qms in [50.0, 200.0]:
                    ldr = DataLoader(
                        MVE3Dataset(n_test, seed=34000 + int(qms), p_ooo=0.0, quant_ms=qms, dual_time=dual_time, precomputed=te_sim),
                        batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch,
                    )
                    q_res[f"quant_{int(qms)}ms"] = eval_mve3_safe(model, ldr, device)

                n0 = ooo_res["ooo_0"]["nrmse"]
                n30 = ooo_res["ooo_30"]["nrmse"]
                n50 = ooo_res["ooo_50"]["nrmse"]
                rec = {
                    "exp": "MVE-3",
                    "unit_id": unit_id,
                    "label": label,
                    "arch": arch_key,
                    "seed": seed,
                    "n_params": n_params,
                    "gpu": gpu_info,
                    "status": "completed",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "train": train_info,
                    "ooo_metrics": ooo_res,
                    "jitter_metrics": jit_res,
                    "quant_metrics": q_res,
                    "summary": {
                        "nrmse_ooo0": n0,
                        "nrmse_ooo30": n30,
                        "nrmse_ooo50": n50,
                        "dr_ooo30": float(n30 / max(n0, 1e-8)),
                        "div_rate_ooo30": ooo_res["ooo_30"]["divergence_rate"],
                        "nrmse_jitter30": jit_res["jitter_30"]["nrmse"],
                        "nrmse_quant200ms": q_res["quant_200ms"]["nrmse"],
                    },
                }
                append_jsonl(ledger_path, rec)
                print(
                    f"[MVE-3] DONE {unit_id}: ooo0={n0:.4f}, ooo30={n30:.4f} (DR={n30/max(n0,1e-8):.2f}, div={ooo_res['ooo_30']['divergence_rate']:.2f}), "
                    f"ooo50={n50:.4f}, jit30={jit_res['jitter_30']['nrmse']:.4f}, q200ms={q_res['quant_200ms']['nrmse']:.4f}"
                )
                sync_part2_to_drive(work_dir, drive_dir)
            except Exception as exc:
                err_rec = {"exp": "MVE-3", "unit_id": unit_id, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
                atomic_write_json(work_dir / "errors_part2" / f"{unit_id}.json", err_rec)
                append_jsonl(ledger_path, err_rec)
                print(f"[MVE-3] FAILED {unit_id}: {exc}")

    recs = _load_exp_records(ledger_path, "MVE-3")
    by_lbl: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_lbl.setdefault(r["label"], []).append(r)
    keys = ["nrmse_ooo0", "nrmse_ooo30", "nrmse_ooo50", "dr_ooo30", "div_rate_ooo30", "nrmse_jitter30", "nrmse_quant200ms"]
    summary = {
        "exp": "MVE-3",
        "n_completed_units": len(recs),
        "by_model": {
            lbl: {
                "n_seeds": len(rs),
                **{f"{k}_mean": float(np.mean([x["summary"][k] for x in rs])) for k in keys},
                **{f"{k}_std": float(np.std([x["summary"][k] for x in rs])) for k in keys},
            }
            for lbl, rs in by_lbl.items()
        },
    }
    atomic_write_json(work_dir / "summary_mve3.json", summary)
    sync_part2_to_drive(work_dir, drive_dir)
    return summary


def run_mve4(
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
    ledger_path = work_dir / "ledger_part2.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    levels = ["L1", "L2", "L3", "L4"]
    models_mve4 = ["Trans-CTRoPE", "MW-CTAttn", "S5-VarDt", "Mamba-Dt", "Hybrid-S5-Attn"]

    for level in levels:
        if time.perf_counter() >= deadline:
            break
        print(f"\n[MVE-4 {level}] Precomputing trajectories (train={n_train}, val={n_val}, test={n_test})...")
        tr_sim = _simulate_mve4_level(np.random.default_rng(40000 + levels.index(level) * 10 + 1), level, n_train)
        va_sim = _simulate_mve4_level(np.random.default_rng(40000 + levels.index(level) * 10 + 2), level, n_val)
        te_sim = _simulate_mve4_level(np.random.default_rng(40000 + levels.index(level) * 10 + 3), level, n_test)
        d = 3 if level == "L3" else 4

        va_ldr = DataLoader(MVE4Dataset(n_val, seed=41000, level=level, horizon_ratio=1.0, precomputed=va_sim), batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)
        h_loaders = {
            f"H_{hr}": DataLoader(
                MVE4Dataset(n_test, seed=42000 + i, level=level, horizon_ratio=hr, precomputed=te_sim),
                batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch,
            )
            for i, hr in enumerate([0.2, 0.5, 1.0, 2.0])
        }

        for seed in seeds:
            tr_ldr = DataLoader(
                MVE4Dataset(n_train, seed=43000 + seed, level=level, horizon_ratio=2.0, precomputed=tr_sim),
                batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch,
            )
            for arch in models_mve4:
                if time.perf_counter() >= deadline:
                    break
                unit_id = f"mve4__{level}__{arch}__s{seed}"
                if unit_id in completed:
                    print(f"[MVE-4] Skipping completed {unit_id}")
                    continue
                print(f"\n[MVE-4] Running {unit_id}...")
                try:
                    set_seed(seed)
                    model = build_part2_model(arch, d_in=d, d_out=d, num_sources=4).to(device)
                    n_params = count_parameters(model)
                    train_info = train_model(
                        model, tr_ldr, va_ldr, device, work_dir / "checkpoints_p2" / unit_id, epochs=epochs, lr=1e-3, resume=resume
                    )
                    h_res = {k: eval_mve4_vpt(model, ldr, device, t_obs_end=4.0) for k, ldr in h_loaders.items()}
                    rec = {
                        "exp": "MVE-4",
                        "unit_id": unit_id,
                        "level": level,
                        "arch": arch,
                        "seed": seed,
                        "n_params": n_params,
                        "gpu": gpu_info,
                        "status": "completed",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "train": train_info,
                        "horizon_metrics": h_res,
                        "summary": {
                            "nrmse_h02": h_res["H_0.2"]["nrmse"],
                            "nrmse_h05": h_res["H_0.5"]["nrmse"],
                            "nrmse_h10": h_res["H_1.0"]["nrmse"],
                            "nrmse_h20": h_res["H_2.0"]["nrmse"],
                            "vpt_h20_s": h_res["H_2.0"]["vpt_s"],
                        },
                    }
                    append_jsonl(ledger_path, rec)
                    print(
                        f"[MVE-4] DONE {unit_id}: H0.2={h_res['H_0.2']['nrmse']:.4f}, H1.0={h_res['H_1.0']['nrmse']:.4f}, "
                        f"H2.0={h_res['H_2.0']['nrmse']:.4f}, VPT={h_res['H_2.0']['vpt_s']:.2f}s, wall={train_info['train_wall_s']:.1f}s"
                    )
                    sync_part2_to_drive(work_dir, drive_dir)
                except Exception as exc:
                    err_rec = {"exp": "MVE-4", "unit_id": unit_id, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
                    atomic_write_json(work_dir / "errors_part2" / f"{unit_id}.json", err_rec)
                    append_jsonl(ledger_path, err_rec)
                    print(f"[MVE-4] FAILED {unit_id}: {exc}")

    recs = _load_exp_records(ledger_path, "MVE-4")
    by_key: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_key.setdefault(f"{r['level']}__{r['arch']}", []).append(r)
    keys = ["nrmse_h02", "nrmse_h05", "nrmse_h10", "nrmse_h20", "vpt_h20_s"]
    summary = {
        "exp": "MVE-4",
        "n_completed_units": len(recs),
        "by_level_arch": {
            k: {
                "n_seeds": len(rs),
                **{f"{m}_mean": float(np.mean([x["summary"][m] for x in rs])) for m in keys},
                **{f"{m}_std": float(np.std([x["summary"][m] for x in rs])) for m in keys},
            }
            for k, rs in by_key.items()
        },
    }
    atomic_write_json(work_dir / "summary_mve4.json", summary)
    sync_part2_to_drive(work_dir, drive_dir)
    return summary


def run_mve5(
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
    ledger_path = work_dir / "ledger_part2.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    print(f"\n[MVE-5] Building CT-ICL 5-param Forced Duffing datasets (train={n_train}, val={n_val}, test={n_test})...")
    va_ds = MVE5Dataset(n_val, seed=50002, ood=False, k_context=32)
    va_ldr = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)

    id_k_ds = {k: MVE5Dataset(n_test, seed=51000 + k, ood=False, k_context=k) for k in [8, 16, 32, 64]}
    ood_k_ds = {k: MVE5Dataset(n_test, seed=52000 + k, ood=True, k_context=k) for k in [8, 16, 32, 64]}
    gp_baselines = {
        f"gp_id_k{k}": eval_rbf_gp_baseline(id_k_ds[k]) for k in [8, 16, 32, 64]
    }
    gp_baselines.update({
        f"gp_ood_k{k}": eval_rbf_gp_baseline(ood_k_ds[k]) for k in [8, 16, 32, 64]
    })
    print("[MVE-5] RBF-GP baselines:", json.dumps(gp_baselines))

    specs = [
        ("Trans-CTRoPE", "Trans-CTRoPE", False),
        ("MW-CTAttn", "MW-CTAttn", False),
        ("S5-VarDt", "S5-VarDt", False),
        ("Mamba-Dt", "Mamba-Dt", False),
        ("Hybrid-S5-Attn", "Hybrid-S5-Attn", False),
        ("Trans-CTRoPE+H6-MetaTask", "Trans-CTRoPE", True),
    ]

    for seed in seeds:
        tr_fixed = MVE5Dataset(n_train, seed=53000 + seed, ood=False, k_context=32, meta_multirate=False)
        tr_meta = MVE5Dataset(n_train, seed=54000 + seed, ood=False, k_context=32, meta_multirate=True)
        for label, arch_key, is_meta in specs:
            if time.perf_counter() >= deadline:
                break
            unit_id = f"mve5__{label}__s{seed}"
            if unit_id in completed:
                print(f"[MVE-5] Skipping completed {unit_id}")
                continue
            print(f"\n[MVE-5] Running {unit_id}...")
            try:
                set_seed(seed)
                tr_ldr = DataLoader(tr_meta if is_meta else tr_fixed, batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch)
                model = build_part2_model(arch_key, d_in=2, d_out=2, num_sources=4).to(device)
                n_params = count_parameters(model)
                train_info = train_model(
                    model, tr_ldr, va_ldr, device, work_dir / "checkpoints_p2" / unit_id, epochs=epochs, lr=1e-3, resume=resume
                )
                id_res = {
                    f"k{k}": eval_mve5_icl_and_probe(
                        model, DataLoader(id_k_ds[k], batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch), id_k_ds[k].thetas, device
                    )
                    for k in [8, 16, 32, 64]
                }
                ood_res = {
                    f"k{k}": eval_mve5_icl_and_probe(
                        model, DataLoader(ood_k_ds[k], batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch), ood_k_ds[k].thetas, device
                    )
                    for k in [8, 16, 32, 64]
                }
                rec = {
                    "exp": "MVE-5",
                    "unit_id": unit_id,
                    "label": label,
                    "arch": arch_key,
                    "seed": seed,
                    "n_params": n_params,
                    "gpu": gpu_info,
                    "status": "completed",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "train": train_info,
                    "id_metrics": id_res,
                    "ood_metrics": ood_res,
                    "summary": {
                        "id_k32_nrmse": id_res["k32"]["nrmse"],
                        "id_k64_nrmse": id_res["k64"]["nrmse"],
                        "ood_k16_nrmse": ood_res["k16"]["nrmse"],
                        "ood_k32_nrmse": ood_res["k32"]["nrmse"],
                        "ood_k64_nrmse": ood_res["k64"]["nrmse"],
                        "ood_k64_probe_r2_mean": ood_res["k64"]["probe_r2_mean"],
                        "ood_k64_probe_r2_omega0": ood_res["k64"]["probe_r2_omega0"],
                    },
                }
                append_jsonl(ledger_path, rec)
                print(
                    f"[MVE-5] DONE {unit_id}: ID_k64={id_res['k64']['nrmse']:.4f}, OOD_k64={ood_res['k64']['nrmse']:.4f} "
                    f"(GP={gp_baselines['gp_ood_k64']:.4f}), probeR2={ood_res['k64']['probe_r2_mean']:.3f} (w0={ood_res['k64']['probe_r2_omega0']:.3f})"
                )
                sync_part2_to_drive(work_dir, drive_dir)
            except Exception as exc:
                err_rec = {"exp": "MVE-5", "unit_id": unit_id, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
                atomic_write_json(work_dir / "errors_part2" / f"{unit_id}.json", err_rec)
                append_jsonl(ledger_path, err_rec)
                print(f"[MVE-5] FAILED {unit_id}: {exc}")

    recs = _load_exp_records(ledger_path, "MVE-5")
    by_lbl: dict[str, list[dict[str, Any]]] = {}
    for r in recs:
        by_lbl.setdefault(r["label"], []).append(r)
    keys = ["id_k32_nrmse", "id_k64_nrmse", "ood_k16_nrmse", "ood_k32_nrmse", "ood_k64_nrmse", "ood_k64_probe_r2_mean", "ood_k64_probe_r2_omega0"]
    summary = {
        "exp": "MVE-5",
        "n_completed_units": len(recs),
        "gp_baselines": gp_baselines,
        "by_model": {
            lbl: {
                "n_seeds": len(rs),
                **{f"{k}_mean": float(np.mean([x["summary"][k] for x in rs])) for k in keys},
                **{f"{k}_std": float(np.std([x["summary"][k] for x in rs])) for k in keys},
            }
            for lbl, rs in by_lbl.items()
        },
    }
    atomic_write_json(work_dir / "summary_mve5.json", summary)
    sync_part2_to_drive(work_dir, drive_dir)
    return summary


def run_mve1b(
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
    """Targeted MVE-1 follow-up: Hybrid-T2V-MW-CTAttn (testing if absolute anchor closes 0.5Hz gap)."""
    ledger_path = work_dir / "ledger_part2.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    val_ldr = DataLoader(MVE1Dataset(n_val, seed=10001, mode="train_nominal", max_len=256), batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)
    freq_loaders = {
        f"freq_{r}hz": DataLoader(MVE1Dataset(n_test, seed=11000 + i, mode="test_freq", rate_hz=r, max_len=512), batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)
        for i, r in enumerate([0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0])
    }
    hawkes_ldr = DataLoader(MVE1Dataset(n_test, seed=12002, mode="test_hawkes", rate_hz=10.0, hawkes_eta=0.85, max_len=512), batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)
    sid_ldr = DataLoader(MVE1Dataset(n_test, seed=13001, mode="test_freq", rate_hz=5.0, max_len=512, paired_view=True, pair_rate_hz=25.0), batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)

    for seed in seeds:
        if time.perf_counter() >= deadline:
            break
        unit_id = f"mve1b__Hybrid-T2V-MW-CTAttn__s{seed}"
        if unit_id in completed:
            continue
        print(f"\n[MVE-1B] Running {unit_id}...")
        try:
            set_seed(seed)
            tr_ldr = DataLoader(MVE1Dataset(n_train, seed=seed * 100 + 1, mode="train_nominal", max_len=512), batch_size=batch_size, shuffle=True, collate_fn=collate_async_batch)
            model = build_part2_model("Hybrid-T2V-MW-CTAttn", d_in=4, d_out=4, num_sources=1).to(device)
            train_info = train_model(model, tr_ldr, val_ldr, device, work_dir / "checkpoints_p2" / unit_id, epochs=epochs, lr=1e-3, resume=resume)
            fm = {k: eval_dataset_basic(model, ldr, device) for k, ldr in freq_loaders.items()}
            hm = eval_dataset_basic(model, hawkes_ldr, device)
            sid = eval_mve1_sid(model, sid_ldr, device)
            rec = {
                "exp": "MVE-1B",
                "unit_id": unit_id,
                "label": "Hybrid-T2V-MW-CTAttn",
                "seed": seed,
                "n_params": count_parameters(model),
                "status": "completed",
                "train": train_info,
                "summary": {
                    "nrmse_10hz": fm["freq_10.0hz"]["nrmse"],
                    "nrmse_50hz": fm["freq_50.0hz"]["nrmse"],
                    "nrmse_0p5hz": fm["freq_0.5hz"]["nrmse"],
                    "nrmse_hawkes_085": hm["nrmse"],
                    "sid_5vs25": sid["sid"],
                },
            }
            append_jsonl(ledger_path, rec)
            print(
                f"[MVE-1B] DONE {unit_id}: 10Hz={fm['freq_10.0hz']['nrmse']:.4f}, 50Hz={fm['freq_50.0hz']['nrmse']:.4f}, "
                f"0.5Hz={fm['freq_0.5hz']['nrmse']:.4f}, Hawkes0.85={hm['nrmse']:.4f}, SID={sid['sid']:.4f}"
            )
            sync_part2_to_drive(work_dir, drive_dir)
        except Exception as exc:
            err_rec = {"exp": "MVE-1B", "unit_id": unit_id, "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()}
            atomic_write_json(work_dir / "errors_part2" / f"{unit_id}.json", err_rec)
            append_jsonl(ledger_path, err_rec)

    recs = _load_exp_records(ledger_path, "MVE-1B")
    keys = ["nrmse_10hz", "nrmse_50hz", "nrmse_0p5hz", "nrmse_hawkes_085", "sid_5vs25"]
    summary = {
        "exp": "MVE-1B",
        "n_completed_units": len(recs),
        "Hybrid-T2V-MW-CTAttn": {
            "n_seeds": len(recs),
            **{f"{k}_mean": float(np.mean([x["summary"][k] for x in recs])) for k in keys},
            **{f"{k}_std": float(np.std([x["summary"][k] for x in recs])) for k in keys},
        } if recs else {},
    }
    atomic_write_json(work_dir / "summary_mve1b.json", summary)
    sync_part2_to_drive(work_dir, drive_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp011 Part 2 Runner (MVE-3, MVE-4, MVE-5, MVE-1B)")
    parser.add_argument("--work-dir", type=str, default="/content/exp011_mve_runs")
    parser.add_argument("--drive-dir", type=str, default="/content/drive/MyDrive/OpenGen-Research/Exp011_MVE_A100")
    parser.add_argument("--mode", type=str, choices=["smoke", "full"], default="full")
    parser.add_argument("--max-hours", type=float, default=3.2)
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

    t0 = time.perf_counter()
    deadline = t0 + args.max_hours * 3600.0
    manifest = {
        "part": 2,
        "mode": args.mode,
        "max_hours": args.max_hours,
        "gpu": gpu_info,
        "drive_mounted": bool(drive_dir and drive_dir.parent.exists()),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(work_dir / "run_manifest_part2.json", manifest)
    print("=== EXP011 PART 2 RUNNER ===", json.dumps(manifest, indent=2))

    if args.mode == "smoke":
        seeds = [42]
        run_mve1b(work_dir, drive_dir, device, seeds, n_train=64, n_val=16, n_test=16, epochs=1, batch_size=32, deadline=deadline, resume=False, gpu_info=gpu_info)
        run_mve3(work_dir, drive_dir, device, seeds, n_train=64, n_val=16, n_test=16, epochs=1, batch_size=32, deadline=deadline, resume=False, gpu_info=gpu_info)
        run_mve4(work_dir, drive_dir, device, seeds, n_train=64, n_val=16, n_test=16, epochs=1, batch_size=32, deadline=deadline, resume=False, gpu_info=gpu_info)
        run_mve5(work_dir, drive_dir, device, seeds, n_train=64, n_val=16, n_test=32, epochs=1, batch_size=32, deadline=deadline, resume=False, gpu_info=gpu_info)
    else:
        seeds = [101, 202, 303]
        run_mve1b(work_dir, drive_dir, device, seeds, n_train=4000, n_val=512, n_test=512, epochs=25, batch_size=64, deadline=deadline, resume=args.resume, gpu_info=gpu_info)
        run_mve3(work_dir, drive_dir, device, seeds, n_train=2400, n_val=384, n_test=384, epochs=25, batch_size=64, deadline=deadline, resume=args.resume, gpu_info=gpu_info)
        run_mve4(work_dir, drive_dir, device, seeds, n_train=2400, n_val=384, n_test=384, epochs=25, batch_size=64, deadline=deadline, resume=args.resume, gpu_info=gpu_info)
        run_mve5(work_dir, drive_dir, device, seeds, n_train=3000, n_val=384, n_test=384, epochs=25, batch_size=64, deadline=deadline, resume=args.resume, gpu_info=gpu_info)

    print(f"\n=== EXP011 PART 2 FINISHED ({args.mode}) in {(time.perf_counter()-t0)/60.0:.2f} min ===")


if __name__ == "__main__":
    main()
