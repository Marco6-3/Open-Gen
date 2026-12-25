"""Step 4 of Exp011B: MVE-5 Independent Train/Val/Test Trajectory-Split Ridge Probe.

Protocol:
  1. Split trajectories strictly into disjoint `train`, `val`, and `test` trajectory sets.
  2. Fit feature standardization (mean, std) and target centering ONLY on `train`.
  3. Select Ridge regularization strength alpha ONLY on `val` (never peeking at `test`).
  4. Lock `(W, mu_x, sd_x, mu_y, alpha*)` and evaluate ONCE on `test`.
  5. Report BOTH ID (`omega0 in [0.5, 2.0]`) and OOD (`omega0 in [2.5, 3.5]`) frequency `R^2_{omega0}`
     and prediction `NRMSE` across all 6 MVE-5 models x 3 seeds, plus cross-regime ID->OOD linear transfer
     diagnostic. Note: linear readability does NOT prove causal utilization by the prediction decoder.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp011_mve.datasets import collate_async_batch
from exp011_mve.metrics import nrmse
from exp011_mve.models import count_parameters
from exp011_mve.part2_datasets import MVE5Dataset
from exp011_mve.part2_models import build_part2_model
from exp011_mve.part2_runner import eval_rbf_gp_baseline
from exp011_mve.runner import append_jsonl, move_batch, set_seed, train_model

DEFAULT_ALPHA_GRID = (1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)

MVE5B_SPECS = [
    ("Trans-CTRoPE", "Trans-CTRoPE", False),
    ("MW-CTAttn", "MW-CTAttn", False),
    ("S5-VarDt", "S5-VarDt", False),
    ("Mamba-Dt", "Mamba-Dt", False),
    ("Hybrid-S5-Attn", "Hybrid-S5-Attn", False),
    ("Trans-CTRoPE+H6-MetaTask", "Trans-CTRoPE", True),
]


def _r2_per_dim(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - np.mean(y_true, axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return 1.0 - ss_res / ss_tot


def fit_locked_ridge_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
) -> dict[str, Any]:
    """Fit Ridge weights strictly on `train`, select per-target alpha* strictly on `val`, and lock."""
    assert x_tr.ndim == 2 and x_va.ndim == 2
    assert y_tr.ndim == 2 and y_va.ndim == 2
    assert x_tr.shape[0] == y_tr.shape[0] and x_va.shape[0] == y_va.shape[0]
    assert x_tr.shape[1] == x_va.shape[1] and y_tr.shape[1] == y_va.shape[1]

    # Standardization strictly on training split ONLY
    mu_x = x_tr.mean(axis=0, keepdims=True)
    sd_x = x_tr.std(axis=0, keepdims=True) + 1e-6
    mu_y = y_tr.mean(axis=0, keepdims=True)

    x_tr_n = (x_tr - mu_x) / sd_x
    x_va_n = (x_va - mu_x) / sd_x
    y_tr_c = y_tr - mu_y

    d = x_tr_n.shape[1]
    p_dim = y_tr.shape[1]
    xtx = x_tr_n.T @ x_tr_n
    xty = x_tr_n.T @ y_tr_c

    best_val_r2_per_dim = np.full(p_dim, -1e18, dtype=np.float64)
    best_alpha_per_dim = np.full(p_dim, float(alpha_grid[0]), dtype=np.float64)
    locked_w = np.zeros((d, p_dim), dtype=np.float64)

    for alpha in alpha_grid:
        w = np.linalg.solve(xtx + float(alpha) * np.eye(d, dtype=np.float64), xty)
        y_va_hat = x_va_n @ w + mu_y
        va_r2 = _r2_per_dim(y_va, y_va_hat)
        for j in range(p_dim):
            if va_r2[j] > best_val_r2_per_dim[j]:
                best_val_r2_per_dim[j] = float(va_r2[j])
                best_alpha_per_dim[j] = float(alpha)
                locked_w[:, j] = w[:, j]

    return {
        "mu_x": mu_x,
        "sd_x": sd_x,
        "mu_y": mu_y,
        "w": locked_w,
        "selected_alphas": [float(a) for a in best_alpha_per_dim],
        "val_r2_per_dim": [float(v) for v in best_val_r2_per_dim],
    }


def eval_locked_ridge_probe(locked: dict[str, Any], x_te: np.ndarray, y_te: np.ndarray) -> dict[str, Any]:
    """Evaluate a locked Ridge probe once on held-out `test` trajectories without refitting."""
    x_te_n = (x_te - locked["mu_x"]) / locked["sd_x"]
    y_hat = x_te_n @ locked["w"] + locked["mu_y"]
    r2_dims = _r2_per_dim(y_te, y_hat)
    return {
        "test_r2_omega0": float(r2_dims[0]),
        "test_r2_zeta": float(r2_dims[1]) if len(r2_dims) > 1 else float("nan"),
        "test_r2_beta": float(r2_dims[2]) if len(r2_dims) > 2 else float("nan"),
        "test_r2_amp": float(r2_dims[3]) if len(r2_dims) > 3 else float("nan"),
        "test_r2_mean": float(np.mean(r2_dims)),
        "selected_alpha_omega0": float(locked["selected_alphas"][0]),
        "selected_alphas": locked["selected_alphas"],
        "val_r2_omega0": float(locked["val_r2_per_dim"][0]),
        "val_r2_mean": float(np.mean(locked["val_r2_per_dim"])),
    }


def fit_and_eval_split_probe(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
) -> dict[str, Any]:
    locked = fit_locked_ridge_probe(x_tr, y_tr, x_va, y_va, alpha_grid=alpha_grid)
    return eval_locked_ridge_probe(locked, x_te, y_te)


@torch.no_grad()
def extract_predictions_and_hidden(
    model: torch.nn.Module,
    ds: MVE5Dataset,
    batch_size: int,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run model once over `ds`, returning `(pred_nrmse, H [N, D], thetas [N, 4])`."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)
    preds, targets, h_list = [], [], []
    for batch in loader:
        b = move_batch(batch, device)
        pred, h_q, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        preds.append(pred.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
        h_list.append(h_q.mean(dim=1).cpu().numpy())
    p = np.concatenate(preds, axis=0)
    y = np.concatenate(targets, axis=0)
    h_mat = np.concatenate(h_list, axis=0).astype(np.float64)
    return nrmse(p, y), h_mat, ds.thetas.copy()


def eval_within_dataset_3way_probe(
    h_mat: np.ndarray,
    thetas: np.ndarray,
) -> dict[str, Any]:
    """Secondary sensitivity check: 60/20/20 disjoint trajectory split within the 384-trajectory test set."""
    n = len(h_mat)
    n_tr = int(0.6 * n)
    n_va = int(0.8 * n)
    return fit_and_eval_split_probe(
        h_mat[:n_tr],
        thetas[:n_tr],
        h_mat[n_tr:n_va],
        thetas[n_tr:n_va],
        h_mat[n_va:],
        thetas[n_va:],
    )


def run_step4_mve5_probe(
    work_dir: Path,
    ledger_path: Path,
    device: torch.device,
    seeds: list[int],
    n_train: int,
    n_val: int,
    n_test: int,
    n_probe_train: int,
    n_probe_val: int,
    epochs: int,
    batch_size: int,
    resume: bool,
    completed_ids: set[str],
    gpu_info: dict[str, str],
    git_commit: str,
) -> dict[str, Any]:
    """Run MVE-5B models x 3 seeds with strictly disjoint train/val/test trajectory Ridge probes."""
    print(
        f"\n[Step 4 / MVE-5B] Building CT-ICL datasets (model_train={n_train}, probe_tr={n_probe_train}, "
        f"probe_va={n_probe_val}, test={n_test})..."
    )
    va_ds = MVE5Dataset(n_val, seed=50002, ood=False, k_context=32)
    va_ldr = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch)

    k_list = [16, 32, 64]
    # Disjoint trajectory splits for both ID and OOD probes (test seeds 51000+k / 52000+k match Exp011!)
    id_probe_tr = {k: MVE5Dataset(n_probe_train, seed=55000 + k, ood=False, k_context=k) for k in k_list}
    id_probe_va = {k: MVE5Dataset(n_probe_val, seed=56000 + k, ood=False, k_context=k) for k in k_list}
    id_test_ds = {k: MVE5Dataset(n_test, seed=51000 + k, ood=False, k_context=k) for k in k_list}

    ood_probe_tr = {k: MVE5Dataset(n_probe_train, seed=57000 + k, ood=True, k_context=k) for k in k_list}
    ood_probe_va = {k: MVE5Dataset(n_probe_val, seed=58000 + k, ood=True, k_context=k) for k in k_list}
    ood_test_ds = {k: MVE5Dataset(n_test, seed=52000 + k, ood=True, k_context=k) for k in k_list}

    gp_baselines = {f"gp_id_k{k}": eval_rbf_gp_baseline(id_test_ds[k]) for k in k_list}
    gp_baselines.update({f"gp_ood_k{k}": eval_rbf_gp_baseline(ood_test_ds[k]) for k in k_list})

    repr_dir = work_dir / "representations_mve5b"
    repr_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        tr_fixed = MVE5Dataset(n_train, seed=53000 + seed, ood=False, k_context=32, meta_multirate=False)
        tr_meta = MVE5Dataset(n_train, seed=54000 + seed, ood=False, k_context=32, meta_multirate=True)

        for label, arch_key, is_meta in MVE5B_SPECS:
            unit_id = f"exp011b_mve5__{label}__s{seed}"
            if resume and unit_id in completed_ids:
                print(f"[Step 4 / MVE-5B] Skipping completed {unit_id}")
                continue

            print(f"\n[Step 4 / MVE-5B] Running {unit_id}...")
            set_seed(seed)
            model = build_part2_model(arch_key, d_in=2, d_out=2, num_sources=4).to(device)
            n_params = count_parameters(model)

            loader_gen = torch.Generator()
            loader_gen.manual_seed(seed * 1000 + 51)
            tr_ldr = DataLoader(
                tr_meta if is_meta else tr_fixed,
                batch_size=batch_size,
                shuffle=True,
                generator=loader_gen,
                collate_fn=collate_async_batch,
            )
            ckpt_dir = work_dir / "checkpoints_mve5b" / unit_id
            train_info = train_model(
                model, tr_ldr, va_ldr, device, ckpt_dir, epochs=epochs, lr=1e-3, resume=resume
            )

            per_k_metrics: dict[str, Any] = {}
            saved_k64: dict[str, np.ndarray] = {}

            for k in k_list:
                _, h_id_tr, y_id_tr = extract_predictions_and_hidden(model, id_probe_tr[k], batch_size, device)
                _, h_id_va, y_id_va = extract_predictions_and_hidden(model, id_probe_va[k], batch_size, device)
                id_nrmse, h_id_te, y_id_te = extract_predictions_and_hidden(model, id_test_ds[k], batch_size, device)

                _, h_ood_tr, y_ood_tr = extract_predictions_and_hidden(model, ood_probe_tr[k], batch_size, device)
                _, h_ood_va, y_ood_va = extract_predictions_and_hidden(model, ood_probe_va[k], batch_size, device)
                ood_nrmse, h_ood_te, y_ood_te = extract_predictions_and_hidden(model, ood_test_ds[k], batch_size, device)

                id_locked = fit_locked_ridge_probe(h_id_tr, y_id_tr, h_id_va, y_id_va)
                id_probe = eval_locked_ridge_probe(id_locked, h_id_te, y_id_te)

                ood_locked = fit_locked_ridge_probe(h_ood_tr, y_ood_tr, h_ood_va, y_ood_va)
                ood_probe = eval_locked_ridge_probe(ood_locked, h_ood_te, y_ood_te)

                # Diagnostic: zero-refit cross-regime transfer of ID-locked linear probe onto OOD test
                id_to_ood_transfer = eval_locked_ridge_probe(id_locked, h_ood_te, y_ood_te)

                # Secondary check: 60/20/20 disjoint split strictly inside the 384 test set
                id_within384 = eval_within_dataset_3way_probe(h_id_te, y_id_te)
                ood_within384 = eval_within_dataset_3way_probe(h_ood_te, y_ood_te)

                per_k_metrics[f"k{k}"] = {
                    "id_pred_nrmse": id_nrmse,
                    "ood_pred_nrmse": ood_nrmse,
                    "id_probe": id_probe,
                    "ood_probe": ood_probe,
                    "id_to_ood_linear_transfer": id_to_ood_transfer,
                    "id_within384_60_20_20_probe": id_within384,
                    "ood_within384_60_20_20_probe": ood_within384,
                }
                if k == 64:
                    saved_k64 = {
                        "h_id_tr": h_id_tr.astype(np.float32),
                        "y_id_tr": y_id_tr.astype(np.float32),
                        "h_id_va": h_id_va.astype(np.float32),
                        "y_id_va": y_id_va.astype(np.float32),
                        "h_id_te": h_id_te.astype(np.float32),
                        "y_id_te": y_id_te.astype(np.float32),
                        "h_ood_tr": h_ood_tr.astype(np.float32),
                        "y_ood_tr": y_ood_tr.astype(np.float32),
                        "h_ood_va": h_ood_va.astype(np.float32),
                        "y_ood_va": y_ood_va.astype(np.float32),
                        "h_ood_te": h_ood_te.astype(np.float32),
                        "y_ood_te": y_ood_te.astype(np.float32),
                    }

            npz_path = repr_dir / f"{unit_id}_k64_repr.npz"
            if saved_k64:
                np.savez_compressed(npz_path, **saved_k64)

            k64 = per_k_metrics["k64"]
            rec = {
                "exp": "Exp011B_MVE5",
                "unit_id": unit_id,
                "label": label,
                "arch": arch_key,
                "seed": seed,
                "n_params": n_params,
                "git_commit": git_commit,
                "gpu": gpu_info,
                "status": "completed",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "ckpt_best_path": str((ckpt_dir / "ckpt_best.pt").as_posix()),
                "repr_k64_npz_path": str(npz_path.as_posix()),
                "train": train_info,
                "per_k": per_k_metrics,
            }
            append_jsonl(ledger_path, rec)
            print(
                f"[Step 4 / MVE-5B] DONE {unit_id} (K=64): "
                f"ID_NRMSE={k64['id_pred_nrmse']:.4f}, ID_R2_w0={k64['id_probe']['test_r2_omega0']:.3f} "
                f"(alpha={k64['id_probe']['selected_alpha_omega0']:.1f}) | "
                f"OOD_NRMSE={k64['ood_pred_nrmse']:.4f} (GP={gp_baselines['gp_ood_k64']:.4f}), "
                f"OOD_R2_w0={k64['ood_probe']['test_r2_omega0']:.3f} "
                f"(within384={k64['ood_within384_60_20_20_probe']['test_r2_omega0']:.3f}, "
                f"ID->OOD={k64['id_to_ood_linear_transfer']['test_r2_omega0']:.3f})"
            )

    return summarize_step4_mve5(ledger_path, gp_baselines, git_commit)


def summarize_step4_mve5(
    ledger_path: Path,
    gp_baselines: dict[str, float],
    git_commit: str,
) -> dict[str, Any]:
    """Summarize locked train/val/test ID and OOD frequency R^2 and prediction NRMSE across seeds."""
    recs: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("exp") == "Exp011B_MVE5" and r.get("status") == "completed":
                    recs[r["unit_id"]] = r

    by_label: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(recs.values(), key=lambda x: (x["label"], int(x["seed"]))):
        by_label.setdefault(r["label"], []).append(r)

    models_out: dict[str, Any] = {}
    for lbl, rs in by_label.items():
        per_k_summary: dict[str, Any] = {}
        for k_key in ("k16", "k32", "k64"):
            id_nrmse = [x["per_k"][k_key]["id_pred_nrmse"] for x in rs]
            ood_nrmse = [x["per_k"][k_key]["ood_pred_nrmse"] for x in rs]
            id_r2_w0 = [x["per_k"][k_key]["id_probe"]["test_r2_omega0"] for x in rs]
            id_r2_all = [x["per_k"][k_key]["id_probe"]["test_r2_mean"] for x in rs]
            ood_r2_w0 = [x["per_k"][k_key]["ood_probe"]["test_r2_omega0"] for x in rs]
            ood_r2_all = [x["per_k"][k_key]["ood_probe"]["test_r2_mean"] for x in rs]
            ood_w384_w0 = [x["per_k"][k_key]["ood_within384_60_20_20_probe"]["test_r2_omega0"] for x in rs]
            id_w384_w0 = [x["per_k"][k_key]["id_within384_60_20_20_probe"]["test_r2_omega0"] for x in rs]
            xfer_w0 = [x["per_k"][k_key]["id_to_ood_linear_transfer"]["test_r2_omega0"] for x in rs]

            per_k_summary[k_key] = {
                "seeds": [int(x["seed"]) for x in rs],
                "id_pred_nrmse_per_seed": id_nrmse,
                "id_pred_nrmse_mean": float(np.mean(id_nrmse)),
                "id_pred_nrmse_std": float(np.std(id_nrmse)),
                "ood_pred_nrmse_per_seed": ood_nrmse,
                "ood_pred_nrmse_mean": float(np.mean(ood_nrmse)),
                "ood_pred_nrmse_std": float(np.std(ood_nrmse)),
                "id_probe_r2_omega0_per_seed": id_r2_w0,
                "id_probe_r2_omega0_mean": float(np.mean(id_r2_w0)),
                "id_probe_r2_omega0_std": float(np.std(id_r2_w0)),
                "id_probe_r2_all_mean": float(np.mean(id_r2_all)),
                "ood_probe_r2_omega0_per_seed": ood_r2_w0,
                "ood_probe_r2_omega0_mean": float(np.mean(ood_r2_w0)),
                "ood_probe_r2_omega0_std": float(np.std(ood_r2_w0)),
                "ood_probe_r2_all_mean": float(np.mean(ood_r2_all)),
                "id_within384_probe_r2_omega0_mean": float(np.mean(id_w384_w0)),
                "ood_within384_probe_r2_omega0_mean": float(np.mean(ood_w384_w0)),
                "id_to_ood_linear_transfer_r2_omega0_mean": float(np.mean(xfer_w0)),
                "id_to_ood_linear_transfer_r2_omega0_std": float(np.std(xfer_w0)),
                "selected_alphas_id_omega0": [x["per_k"][k_key]["id_probe"]["selected_alpha_omega0"] for x in rs],
                "selected_alphas_ood_omega0": [x["per_k"][k_key]["ood_probe"]["selected_alpha_omega0"] for x in rs],
            }

        models_out[lbl] = {
            "n_seeds": len(rs),
            "n_params": rs[0]["n_params"],
            "by_k": per_k_summary,
        }

    return {
        "exp": "Exp011B_Step4_MVE5_Locked_Probe",
        "git_commit": git_commit,
        "causal_caveat": (
            "Linear decodability (probe R^2) measures only whether omega0 is linearly recoverable from "
            "pooled hidden states; it does NOT prove causal usage of omega0 by the prediction decoder."
        ),
        "n_completed_units": len(recs),
        "gp_baselines": gp_baselines,
        "by_model": models_out,
    }
