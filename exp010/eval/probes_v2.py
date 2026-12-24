"""Upgraded multi-probe representation diagnostics (probes_v2) for H5 / Q4 resolution.

Directly resolves all 5 Exp009 probe_timescales.py confounds (Audit A4-A5):
  1. Uses ONLY ground-truth physical targets computed from unmodified raw causal events
     (never from representation-erased input timestamps!).
  2. Uses strict Episode-Grouped K-Fold CV (zero episode overlap between train & val folds).
  3. Replaces fixed alpha=10.0 Ridge with Nested-CV Ridge over alpha in [1e-2 .. 1e5],
     using dual/Woodbury solve when d > n_train so high-dim models (d=384/576) never blow up.
  4. Adds PCA-Matched-Dimension Ridge (k=64 fit strictly on train fold) to decouple hidden
     dimensionality d from probe generalization variance.
  5. Adds a Nonlinear 2-Layer MLP probe (d -> 128 -> 1, SiLU + Dropout + early stopping)
     to test competing explanation E3 (nonlinear temporal encoding in RoPE phase pairs).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn

DEFAULT_ALPHA_GRID: tuple[float, ...] = (
    1e-2,
    1e-1,
    1.0,
    10.0,
    1e2,
    1e3,
    1e4,
    1e5,
)


def make_episode_grouped_folds(
    episode_ids: list[str],
    n_folds: int = 5,
    seed: int = 202610,
) -> list[np.ndarray]:
    """Partition sample indices into ``n_folds`` disjoint folds grouped strictly by ``episode_id``."""
    n = len(episode_ids)
    if n < n_folds:
        raise ValueError(f"Need at least n_folds={n_folds} samples, got {n}")
    by_ep: dict[str, list[int]] = {}
    for idx, ep in enumerate(episode_ids):
        by_ep.setdefault(ep, []).append(idx)

    unique_eps = list(by_ep.keys())
    if len(unique_eps) < n_folds:
        raise ValueError(
            f"Episode-grouped {n_folds}-fold CV requires >= {n_folds} unique episodes, "
            f"got {len(unique_eps)}"
        )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique_eps))
    # Greedy size-balanced assignment of whole episodes to folds
    fold_lists: list[list[int]] = [[] for _ in range(n_folds)]
    for ep_i in order:
        ep = unique_eps[int(ep_i)]
        smallest = min(range(n_folds), key=lambda f: len(fold_lists[f]))
        fold_lists[smallest].extend(by_ep[ep])

    folds = [np.array(sorted(fl), dtype=np.int64) for fl in fold_lists]
    # Strict zero-overlap verification
    for fi in range(n_folds):
        ep_val = {episode_ids[int(i)] for i in folds[fi]}
        for fj in range(fi + 1, n_folds):
            ep_other = {episode_ids[int(i)] for i in folds[fj]}
            assert ep_val.isdisjoint(ep_other), "Episode leak across CV folds!"
    return folds


def _ridge_fit_predict(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, alpha: float) -> np.ndarray:
    """Numerically stable closed-form Ridge using primal (n>=d) or dual/Woodbury (d>n) form."""
    xm = x_tr.mean(axis=0, keepdims=True)
    xs = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
    xtr = (x_tr - xm) / xs
    xva = (x_va - xm) / xs
    ym = float(y_tr.mean())
    yc = y_tr - ym
    n, d = xtr.shape
    if d <= n:
        gram = xtr.T @ xtr
        gram[np.diag_indices(d)] += alpha
        w = np.linalg.solve(gram, xtr.T @ yc)
        return xva @ w + ym
    # Dual form: w = X^T (X X^T + alpha I)^{-1} y
    k_mat = xtr @ xtr.T
    k_mat[np.diag_indices(n)] += alpha
    dual = np.linalg.solve(k_mat, yc)
    return (xva @ xtr.T) @ dual + ym


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return float(max(-1.0, min(1.0, 1.0 - ss_res / ss_tot)))


def nested_cv_ridge_probe(
    X: np.ndarray,
    y: np.ndarray,
    episode_ids: list[str],
    *,
    n_folds: int = 5,
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
    pca_dim: int | None = None,
    seed: int = 202610,
) -> dict[str, Any]:
    """Episode-grouped outer CV + inner CV Ridge probe (optional train-fold PCA projection)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if float(np.std(y)) < 1e-8:
        return {"r2": 0.0, "fold_r2s": [], "selected_alphas": [], "pca_dim": pca_dim}

    folds = make_episode_grouped_folds(episode_ids, n_folds=n_folds, seed=seed)
    preds = np.zeros_like(y)
    fold_r2s: list[float] = []
    chosen_alphas: list[float] = []
    evrs: list[float] = []

    for fi in range(n_folds):
        va_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        x_tr, y_tr = X[tr_idx], y[tr_idx]
        x_va = X[va_idx]

        # Optional train-fold-only PCA projection (strictly zero validation leakage!)
        if pca_dim is not None:
            k = min(int(pca_dim), x_tr.shape[1], max(1, x_tr.shape[0] - 1))
            mu = x_tr.mean(axis=0, keepdims=True)
            xc_tr = x_tr - mu
            xc_va = x_va - mu
            _, svals, vt = np.linalg.svd(xc_tr, full_matrices=False)
            total_var = float(np.sum(svals ** 2))
            kept_var = float(np.sum(svals[:k] ** 2))
            evrs.append(kept_var / max(total_var, 1e-12))
            proj = vt[:k].T  # [D, k]
            x_tr = xc_tr @ proj
            x_va = xc_va @ proj

        # Inner CV strictly grouped by episode inside tr_idx
        tr_eps = [episode_ids[int(i)] for i in tr_idx]
        inner_k = min(3, len(set(tr_eps)))
        inner_folds = make_episode_grouped_folds(tr_eps, n_folds=inner_k, seed=seed + fi + 17)
        best_alpha = alpha_grid[0]
        best_inner_mse = float("inf")
        for alpha in alpha_grid:
            in_preds = np.zeros_like(y_tr)
            for in_fi in range(inner_k):
                in_va = inner_folds[in_fi]
                in_tr = np.concatenate([inner_folds[j] for j in range(inner_k) if j != in_fi])
                in_preds[in_va] = _ridge_fit_predict(x_tr[in_tr], y_tr[in_tr], x_tr[in_va], alpha)
            mse = float(np.mean((y_tr - in_preds) ** 2))
            if mse < best_inner_mse:
                best_inner_mse = mse
                best_alpha = alpha

        chosen_alphas.append(float(best_alpha))
        fold_pred = _ridge_fit_predict(x_tr, y_tr, x_va, best_alpha)
        preds[va_idx] = fold_pred
        fold_r2s.append(round(_r2_score(y[va_idx], fold_pred), 4))

    out: dict[str, Any] = {
        "r2": round(_r2_score(y, preds), 4),
        "fold_r2_mean": round(float(np.mean(fold_r2s)), 4),
        "fold_r2_std": round(float(np.std(fold_r2s)), 4),
        "selected_alphas": chosen_alphas,
        "pca_dim": pca_dim,
    }
    if evrs:
        out["pca_explained_var_mean"] = round(float(np.mean(evrs)), 4)
    return out


def nonlinear_mlp_probe(
    X: np.ndarray,
    y: np.ndarray,
    episode_ids: list[str],
    *,
    n_folds: int = 5,
    hidden_dim: int = 128,
    max_epochs: int = 80,
    patience: int = 12,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 202610,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Episode-grouped 2-layer nonlinear MLP probe (tests competing explanation E2/E3)."""
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if float(np.std(y)) < 1e-8:
        return {"r2": 0.0, "fold_r2_mean": 0.0, "fold_r2_std": 0.0}

    dev = torch.device(device)
    folds = make_episode_grouped_folds(episode_ids, n_folds=n_folds, seed=seed)
    preds = np.zeros_like(y, dtype=np.float64)
    fold_r2s: list[float] = []

    for fi in range(n_folds):
        va_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        tr_eps = [episode_ids[int(i)] for i in tr_idx]
        # Carve an episode-disjoint inner early-stopping split from tr_idx
        in_folds = make_episode_grouped_folds(tr_eps, n_folds=min(5, len(set(tr_eps))), seed=seed + fi + 99)
        es_va_rel = in_folds[0]
        es_tr_rel = np.concatenate(in_folds[1:])
        fit_idx = tr_idx[es_tr_rel]
        es_idx = tr_idx[es_va_rel]

        xm = X[fit_idx].mean(axis=0, keepdims=True)
        xs = np.maximum(X[fit_idx].std(axis=0, keepdims=True), 1e-6)
        ym = float(y[fit_idx].mean())
        ys = max(float(y[fit_idx].std()), 1e-6)

        x_fit = torch.from_numpy((X[fit_idx] - xm) / xs).to(dev)
        y_fit = torch.from_numpy(((y[fit_idx] - ym) / ys)[:, None]).to(dev)
        x_es = torch.from_numpy((X[es_idx] - xm) / xs).to(dev)
        y_es = torch.from_numpy(((y[es_idx] - ym) / ys)[:, None]).to(dev)
        x_va = torch.from_numpy((X[va_idx] - xm) / xs).to(dev)

        torch.manual_seed(seed + fi)
        net = nn.Sequential(
            nn.Linear(X.shape[1], hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
        best_es = float("inf")
        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        stale = 0

        for _ in range(max_epochs):
            net.train()
            opt.zero_grad(set_to_none=True)
            loss = ((net(x_fit) - y_fit) ** 2).mean()
            loss.backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                es_loss = float(((net(x_es) - y_es) ** 2).mean().item())
            if es_loss < best_es - 1e-5:
                best_es = es_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            fold_pred = (net(x_va).squeeze(-1).detach().cpu().numpy() * ys + ym).astype(np.float64)
        preds[va_idx] = fold_pred
        fold_r2s.append(round(_r2_score(y[va_idx].astype(np.float64), fold_pred), 4))

    return {
        "r2": round(_r2_score(y.astype(np.float64), preds), 4),
        "fold_r2_mean": round(float(np.mean(fold_r2s)), 4),
        "fold_r2_std": round(float(np.std(fold_r2s)), 4),
    }


def run_probes_v2_suite(
    layer_features: dict[str, np.ndarray],
    true_physical_targets: dict[str, np.ndarray],
    episode_ids: list[str],
    *,
    n_folds: int = 5,
    pca_dim: int = 64,
    include_mlp: bool = True,
    mlp_epochs: int = 80,
    seed: int = 202610,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run L1 (Nested Ridge), L2 (PCA-matched Ridge), and NL1 (MLP) probes across layers."""
    results: dict[str, Any] = {
        "n_samples": len(episode_ids),
        "n_unique_episodes": len(set(episode_ids)),
        "n_folds": n_folds,
        "pca_dim": pca_dim,
        "layers": {},
    }
    for lname, X in layer_features.items():
        layer_out: dict[str, Any] = {"feature_dim": int(X.shape[1]), "targets": {}}
        for tname, y in true_physical_targets.items():
            entry: dict[str, Any] = {
                "ridge_nested": nested_cv_ridge_probe(
                    X, y, episode_ids, n_folds=n_folds, pca_dim=None, seed=seed
                ),
                "ridge_pca_matched": nested_cv_ridge_probe(
                    X, y, episode_ids, n_folds=n_folds, pca_dim=pca_dim, seed=seed
                ),
            }
            if include_mlp:
                entry["mlp_nonlinear"] = nonlinear_mlp_probe(
                    X,
                    y,
                    episode_ids,
                    n_folds=n_folds,
                    max_epochs=mlp_epochs,
                    seed=seed,
                    device=device,
                )
            layer_out["targets"][tname] = entry
        results["layers"][lname] = layer_out
    return results
