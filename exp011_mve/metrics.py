"""Metrics, representation invariance (SID/CKA), SNR, and statistical tests for Exp011 MVE."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy import stats


def nrmse(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    """Normalized RMSE: RMSE / std(target)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    denom = float(np.std(target)) + eps
    return rmse / denom


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Centered linear CKA between two [N, D] representation matrices."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim > 2:
        x = x.reshape(-1, x.shape[-1])
    if y.ndim > 2:
        y = y.reshape(-1, y.shape[-1])
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    xtx = x.T @ x
    yty = y.T @ y
    num = float(np.sum(xty * xty))
    den = float(np.sqrt(np.sum(xtx * xtx) * np.sum(yty * yty))) + eps
    return float(np.clip(num / den, 0.0, 1.0))


def cosine_distance(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> float:
    """Mean cosine distance 1 - cos(x_i, y_i) over matching rows."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    y = np.asarray(y, dtype=np.float64).reshape(-1, y.shape[-1])
    nx = np.linalg.norm(x, axis=-1) + eps
    ny = np.linalg.norm(y, axis=-1) + eps
    cos = np.sum(x * y, axis=-1) / (nx * ny)
    return float(np.mean(1.0 - np.clip(cos, -1.0, 1.0)))


def sampling_invariance_metrics(h1: np.ndarray, h2: np.ndarray) -> dict[str, float]:
    """Compute SID = 1 - CKA(h1, h2) and mean cosine distance."""
    cka = linear_cka(h1, h2)
    return {
        "cka": cka,
        "sid": float(1.0 - cka),
        "d_cos": cosine_distance(h1, h2),
    }


def attn_snr_db(
    attn_weights: torch.Tensor,
    crit_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-9,
) -> float:
    """Attention SNR in dB: 10 * log10(sum_crit_attn / sum_red_attn).

    attn_weights: [B, Q, N] (averaged over heads)
    crit_mask: [B, N] bool (True for critical source m=0)
    valid_mask: [B, N] bool (True for non-padding tokens)
    """
    with torch.no_grad():
        c_mask = (crit_mask & valid_mask).unsqueeze(1).float()
        r_mask = ((~crit_mask) & valid_mask).unsqueeze(1).float()
        w_crit = (attn_weights * c_mask).sum(dim=-1)
        w_red = (attn_weights * r_mask).sum(dim=-1)
        ratio = (w_crit + eps) / (w_red + eps)
        return float(10.0 * torch.log10(ratio).mean().item())


def paired_wilcoxon(x: list[float], y: list[float]) -> dict[str, float]:
    """Paired Wilcoxon signed-rank test (returns stat, p_value, mean_diff)."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    if len(diff) < 2 or np.allclose(diff, 0.0):
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": float(np.mean(diff))}
    try:
        res = stats.wilcoxon(xa, ya)
        return {"stat": float(res.statistic), "p_value": float(res.pvalue), "mean_diff": float(np.mean(diff))}
    except ValueError:
        return {"stat": 0.0, "p_value": 1.0, "mean_diff": float(np.mean(diff))}


def two_way_anova(
    records: list[dict[str, Any]],
    factor_a: str = "arch",
    factor_b: str = "train_strategy",
    metric: str = "ood_nrmse",
) -> dict[str, Any]:
    """Balanced/unbalanced Type-I/balanced two-way ANOVA computing eta^2 for MVE-6."""
    levels_a = sorted({r[factor_a] for r in records})
    levels_b = sorted({r[factor_b] for r in records})
    vals = np.asarray([float(r[metric]) for r in records], dtype=np.float64)
    grand_mean = float(np.mean(vals))
    ss_total = float(np.sum((vals - grand_mean) ** 2))

    # Group means
    cell_vals: dict[tuple[str, str], list[float]] = {}
    a_vals: dict[str, list[float]] = {a: [] for a in levels_a}
    b_vals: dict[str, list[float]] = {b: [] for b in levels_b}
    for r in records:
        v = float(r[metric])
        a, b = r[factor_a], r[factor_b]
        cell_vals.setdefault((a, b), []).append(v)
        a_vals[a].append(v)
        b_vals[b].append(v)

    ss_a = sum(len(vs) * (np.mean(vs) - grand_mean) ** 2 for vs in a_vals.values() if vs)
    ss_b = sum(len(vs) * (np.mean(vs) - grand_mean) ** 2 for vs in b_vals.values() if vs)

    ss_within = 0.0
    ss_ab = 0.0
    for a in levels_a:
        ma = float(np.mean(a_vals[a])) if a_vals[a] else grand_mean
        for b in levels_b:
            mb = float(np.mean(b_vals[b])) if b_vals[b] else grand_mean
            vs = cell_vals.get((a, b), [])
            if not vs:
                continue
            mc = float(np.mean(vs))
            ss_ab += len(vs) * ((mc - ma - mb + grand_mean) ** 2)
            ss_within += float(np.sum((np.asarray(vs) - mc) ** 2))

    df_a = max(len(levels_a) - 1, 1)
    df_b = max(len(levels_b) - 1, 1)
    df_ab = max((len(levels_a) - 1) * (len(levels_b) - 1), 1)
    df_err = max(len(vals) - len(cell_vals), 1)

    ms_a = ss_a / df_a
    ms_b = ss_b / df_b
    ms_ab = ss_ab / df_ab
    ms_err = ss_within / df_err if df_err > 0 and ss_within > 0 else 1e-12

    f_a = ms_a / ms_err
    f_b = ms_b / ms_err
    f_ab = ms_ab / ms_err

    p_a = float(1.0 - stats.f.cdf(f_a, df_a, df_err)) if len(vals) > len(cell_vals) else math.nan
    p_b = float(1.0 - stats.f.cdf(f_b, df_b, df_err)) if len(vals) > len(cell_vals) else math.nan
    p_ab = float(1.0 - stats.f.cdf(f_ab, df_ab, df_err)) if len(vals) > len(cell_vals) else math.nan

    denom = ss_total + 1e-12
    return {
        "n_obs": len(vals),
        "levels_a": levels_a,
        "levels_b": levels_b,
        "ss_total": float(ss_total),
        "ss_arch": float(ss_a),
        "ss_train": float(ss_b),
        "ss_interaction": float(ss_ab),
        "ss_error": float(ss_within),
        "eta2_arch": float(ss_a / denom),
        "eta2_train": float(ss_b / denom),
        "eta2_interaction": float(ss_ab / denom),
        "eta2_ratio_train_over_arch": float((ss_b / denom) / max(ss_a / denom, 1e-12)),
        "F_arch": float(f_a),
        "p_arch": p_a,
        "F_train": float(f_b),
        "p_train": p_b,
        "F_interaction": float(f_ab),
        "p_interaction": p_ab,
    }
