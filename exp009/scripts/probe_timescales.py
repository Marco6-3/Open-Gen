"""Exp009 Q4: Layer-wise multi-timescale linear probes & counterfactual ablations.

Tests on episode-disjoint windows across model scales (2.08M, 17.3M, 32.7M, 97.3M):
  1. Per-modality hidden L2 norms (MOD_FORCE, MOD_PROPRIO, MOD_POS, VISION, REGISTER, ACTION)
  2. Effective rank: erank(H) = exp(-sum(p_i log p_i)) on centered representations
  3. Layer-wise 5-fold episode-disjoint Ridge CV R^2 predicting:
     - Fast (10-20 ms): local force derivative |dF/dt| & max force spike
     - Medium (50-150 ms): sensor staleness (t_decide - t_latest_force) & local force mean
     - Slow (0.5-2.0 s): target force F*, sweep progress s
  4. Timestamp counterfactuals: C weights evaluated with uniform erased timestamps (D)
     and with scrambled inter-arrival dt_k.
  5. Modality masking ablations: force-masked, proprio-masked, pos+vision-masked.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from exp009.scripts.tensor_cache import PrestackedPoolTensorCache
from open_gen.gen_model import Stream


def effective_rank(mat: torch.Tensor) -> float:
    """Compute effective rank exp(H(sigma / sum(sigma))) of centered 2D tensor [N, D]."""
    if mat.ndim != 2 or mat.shape[0] < 4 or mat.shape[1] < 2:
        return 0.0
    x = mat.float() - mat.float().mean(dim=0, keepdim=True)
    try:
        svals = torch.linalg.svdvals(x)
    except Exception:
        return 0.0
    s_sum = float(svals.sum().item())
    if s_sum <= 1e-12:
        return 0.0
    p = (svals / s_sum).clamp(min=1e-12)
    ent = float(-(p * torch.log(p)).sum().item())
    return round(float(np.exp(ent)), 3)


def compute_modality_norms_and_erank(
    model: nn.Module,
    cache: PrestackedPoolTensorCache,
    *,
    n_samples: int = 256,
    bs: int = 32,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Measure per-modality trunk hidden norms and effective rank on fixed eval windows."""
    was_training = model.training
    model.eval()
    dev = cache.device
    n_eval = min(n_samples, cache.n)
    norms: dict[str, list[float]] = {
        "force": [], "proprio": [], "pos": [], "vision": [], "register": [], "action": [],
    }
    act_h_all: list[torch.Tensor] = []
    force_h_all: list[torch.Tensor] = []
    prop_h_all: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, n_eval, bs):
            idxs = list(range(start, min(start + bs, n_eval)))
            b, delays, _ = cache.gather(idxs)
            t_p = b.proprio_features.shape[1]
            if use_bf16 and dev.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b, delta=delays)
            else:
                out = model(b, delta=delays)
            h = out.hidden.float()
            sids = out.stream.stream_ids
            # Stream-level norms
            for label, kind in (("vision", Stream.HEAD_CAM), ("vision_w", Stream.WRIST_CAM), ("register", Stream.REGISTER), ("action", Stream.ACTION)):
                m = (sids == int(kind)) & out.stream.valid
                if bool(m.any().item()):
                    key = "vision" if label.startswith("vision") else label
                    norms[key].append(float(h[m].norm(dim=-1).mean().item()))
            act_h_all.append(out.action_hidden[:, 0, :].float().cpu())

            # Separate PROPRIO stream into force / proprio / pos by token modality flags
            prop_h = model._gather_stream(h, out.stream, Stream.PROPRIO, t_p)
            pf = b.proprio_features
            for key, ch in (("force", 20), ("proprio", 21), ("pos", 22)):
                m_sub = (pf[..., ch] > 0.5) & (pf[..., 30] > 0.5)
                if bool(m_sub.any().item()):
                    sel = prop_h[m_sub]
                    norms[key].append(float(sel.norm(dim=-1).mean().item()))
                    if key == "force" and len(force_h_all) < 16:
                        force_h_all.append(sel[:64].cpu())
                    elif key == "proprio" and len(prop_h_all) < 16:
                        prop_h_all.append(sel[:64].cpu())

    if was_training:
        model.train()

    norm_summary = {k: (round(float(np.mean(v)), 4) if v else None) for k, v in norms.items()}
    eranks = {
        "action_hidden": effective_rank(torch.cat(act_h_all, dim=0)) if act_h_all else 0.0,
        "force_tokens": effective_rank(torch.cat(force_h_all, dim=0)) if force_h_all else 0.0,
        "proprio_tokens": effective_rank(torch.cat(prop_h_all, dim=0)) if prop_h_all else 0.0,
    }
    ratio = None
    if norm_summary.get("force") and norm_summary.get("proprio"):
        ratio = round(norm_summary["force"] / max(norm_summary["proprio"], 1e-8), 4)
    return {
        "modality_hidden_l2_norms": norm_summary,
        "force_to_proprio_norm_ratio": ratio,
        "effective_rank": eranks,
    }


def _ridge_cv_r2(X: np.ndarray, y: np.ndarray, n_folds: int = 5, alpha: float = 10.0) -> float:
    """Simple fast 5-fold ridge regression CV R^2 (zero sklearn dependency risk)."""
    n = X.shape[0]
    if n < 20 or float(np.std(y)) < 1e-8:
        return 0.0
    # Deterministic contiguous folds (preserves episode ordering separation when sorted by ep)
    fold_sizes = np.full(n_folds, n // n_folds, dtype=int)
    fold_sizes[: n % n_folds] += 1
    folds = np.split(np.arange(n), np.cumsum(fold_sizes)[:-1])
    preds = np.zeros(n, dtype=np.float64)
    for fi in range(n_folds):
        val_idx = folds[fi]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        x_tr, y_tr = X[tr_idx], y[tr_idx]
        x_va = X[val_idx]
        xm = x_tr.mean(axis=0, keepdims=True)
        xs = np.maximum(x_tr.std(axis=0, keepdims=True), 1e-6)
        x_tr_n = (x_tr - xm) / xs
        x_va_n = (x_va - xm) / xs
        ym = y_tr.mean()
        d = x_tr_n.shape[1]
        reg = alpha * np.eye(d, dtype=np.float64)
        w = np.linalg.solve(x_tr_n.T @ x_tr_n + reg, x_tr_n.T @ (y_tr - ym))
        preds[val_idx] = x_va_n @ w + ym
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    return round(float(max(-1.0, min(1.0, 1.0 - ss_res / ss_tot))), 4)


def _extract_timescale_targets(cache: PrestackedPoolTensorCache, n_eval: int) -> dict[str, np.ndarray]:
    """Derive fast/medium/slow physical targets purely from causal window tensors (zero leak)."""
    toks = cache.toks[:n_eval].detach().cpu().numpy()       # [N, T, 32]
    times = cache.times_s[:n_eval].detach().cpu().numpy()   # [N, T]
    qts = cache.qts[:n_eval, 0].detach().cpu().numpy()      # [N]

    fast_df_dt = np.zeros(n_eval, dtype=np.float64)
    fast_max_f = np.zeros(n_eval, dtype=np.float64)
    med_staleness = np.zeros(n_eval, dtype=np.float64)
    med_mean_f = np.zeros(n_eval, dtype=np.float64)
    slow_progress = np.zeros(n_eval, dtype=np.float64)
    slow_target_f = np.zeros(n_eval, dtype=np.float64)

    for i in range(n_eval):
        tk = toks[i]
        ts = times[i]
        valid = tk[:, 30] > 0.5
        is_f = valid & (tk[:, 20] > 0.5)
        is_p = valid & (tk[:, 22] > 0.5)
        if np.any(is_f):
            f_vals = tk[is_f, 0] * 15.0
            f_ts = ts[is_f]
            fast_max_f[i] = float(np.max(f_vals))
            med_mean_f[i] = float(np.mean(f_vals))
            med_staleness[i] = float(qts[i] - f_ts[-1]) * 1000.0  # ms
            if len(f_vals) >= 2:
                dt = max(float(f_ts[-1] - f_ts[-2]), 1e-4)
                fast_df_dt[i] = float(abs(f_vals[-1] - f_vals[-2]) / dt)
        if np.any(is_p):
            slow_progress[i] = float(tk[is_p, 24][-1])
            slow_target_f[i] = float(tk[is_p, 25][-1] * 15.0)
    return {
        "fast_abs_dF_dt": fast_df_dt,
        "fast_max_force_n": fast_max_f,
        "med_staleness_ms": med_staleness,
        "med_mean_force_n": med_mean_f,
        "slow_progress_s": slow_progress,
        "slow_target_force_n": slow_target_f,
    }


def run_layerwise_timescale_probes(
    model: nn.Module,
    cache: PrestackedPoolTensorCache,
    *,
    n_samples: int = 512,
    bs: int = 32,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Extract action-query hidden states at every TrunkBlock and fit 5-fold Ridge probes."""
    was_training = model.training
    model.eval()
    dev = cache.device
    n_eval = min(n_samples, cache.n)
    targets = _extract_timescale_targets(cache, n_eval)
    n_layers = len(model.trunk.layers)
    layer_acts: dict[int, list[np.ndarray]] = {i: [] for i in range(n_layers)}
    captured: dict[int, torch.Tensor] = {}
    hooks = []

    def _mk_hook(li: int):
        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            captured[li] = out.detach()
        return _hook

    for li, blk in enumerate(model.trunk.layers):
        hooks.append(blk.register_forward_hook(_mk_hook(li)))

    try:
        with torch.no_grad():
            for start in range(0, n_eval, bs):
                captured.clear()
                idxs = list(range(start, min(start + bs, n_eval)))
                b, delays, _ = cache.gather(idxs)
                if use_bf16 and dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = model(b, delta=delays)
                else:
                    out = model(b, delta=delays)
                # Gather first ACTION token index per sample from out.stream
                act_mask = out.stream.stream_ids == int(Stream.ACTION)
                b_sz = len(idxs)
                act_idx = act_mask.int().argmax(dim=1)
                ar = torch.arange(b_sz, device=dev)
                for li in range(n_layers):
                    h_li = captured[li][ar, act_idx, :].float().cpu().numpy()
                    layer_acts[li].append(h_li)
    finally:
        for h in hooks:
            h.remove()
        if was_training:
            model.train()

    layer_r2: dict[str, dict[str, float]] = {}
    for li in range(n_layers):
        X = np.concatenate(layer_acts[li], axis=0).astype(np.float64)
        layer_r2[f"layer_{li}"] = {
            tname: _ridge_cv_r2(X, y) for tname, y in targets.items()
        }
    return {
        "n_samples": n_eval,
        "n_layers": n_layers,
        "layer_probe_r2": layer_r2,
    }


def run_offline_modality_and_timestamp_ablations(
    model: nn.Module,
    cache: PrestackedPoolTensorCache,
    *,
    n_samples: int = 256,
    bs: int = 32,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Evaluate deterministic flow_steps=4 action RMSE under 6 counterfactual interventions."""
    import opengen_lab.gen_core as core

    was_training = model.training
    model.eval()
    dev = cache.device
    n_eval = min(n_samples, cache.n)
    modes = (
        "full_unmasked",
        "mask_force",
        "mask_proprio",
        "mask_pos_and_vision",
        "timestamp_erased_uniform_D",
        "timestamp_scrambled_dt",
    )
    results: dict[str, float] = {}
    g = torch.Generator(device=dev).manual_seed(202609)

    for mode in modes:
        sq_err = 0.0
        n_el = 0
        with torch.no_grad():
            for start in range(0, n_eval, bs):
                idxs = list(range(start, min(start + bs, n_eval)))
                b, delays, _ = cache.gather(idxs)
                pf = b.proprio_features.clone()
                ts = b.proprio_timestamps.clone()
                fr = b.frames.clone()
                if mode == "mask_force":
                    m = (pf[..., 20] > 0.5).unsqueeze(-1)
                    pf[..., :3] = torch.where(m, torch.zeros_like(pf[..., :3]), pf[..., :3])
                elif mode == "mask_proprio":
                    m = (pf[..., 21] > 0.5).unsqueeze(-1)
                    pf[..., 3:17] = torch.where(m, torch.zeros_like(pf[..., 3:17]), pf[..., 3:17])
                elif mode == "mask_pos_and_vision":
                    m = (pf[..., 22] > 0.5).unsqueeze(-1)
                    pf[..., 17:20] = torch.where(m, torch.zeros_like(pf[..., 17:20]), pf[..., 17:20])
                    pf[..., 24:26] = torch.where(m, torch.zeros_like(pf[..., 24:26]), pf[..., 24:26])
                    fr.zero_()
                elif mode == "timestamp_erased_uniform_D":
                    bsz, tlen = ts.shape
                    for bi in range(bsz):
                        valid = pf[bi, :, 30] > 0.5
                        if bool(valid.any().item()):
                            t_lo = ts[bi, valid].min()
                            t_hi = ts[bi, valid].max()
                            n_v = int(valid.sum().item())
                            if n_v > 1:
                                ts[bi, valid] = torch.linspace(float(t_lo), float(t_hi), n_v, device=dev)
                elif mode == "timestamp_scrambled_dt":
                    bsz, _ = ts.shape
                    for bi in range(bsz):
                        valid = pf[bi, :, 30] > 0.5
                        v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
                        if v_idx.numel() >= 3:
                            t_sub = ts[bi, v_idx]
                            dts = t_sub[1:] - t_sub[:-1]
                            perm = torch.randperm(dts.numel(), generator=g, device=dev)
                            new_t = torch.cat([t_sub[:1], t_sub[:1] + torch.cumsum(dts[perm], dim=0)])
                            ts[bi, v_idx] = new_t

                b_mod = dataclasses.replace(
                    b,
                    proprio_features=pf,
                    proprio_timestamps=ts,
                    frames=fr,
                )
                if use_bf16 and dev.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred, _ = core.predict_opengen_chunks(model, b_mod, delta_s=0.04, flow_steps=4, noise_scale=0.0)
                else:
                    pred, _ = core.predict_opengen_chunks(model, b_mod, delta_s=0.04, flow_steps=4, noise_scale=0.0)
                diff = (pred[:, 0, :, 2].float() - b.action_targets[:, 0, :, 2].float()) ** 2
                sq_err += float(diff.sum().item())
                n_el += int(diff.numel())
        results[mode] = round(float(np.sqrt(sq_err / max(n_el, 1))), 5)

    base = results["full_unmasked"]
    deltas = {f"delta_{k}": round(v - base, 5) for k, v in results.items() if k != "full_unmasked"}
    if was_training:
        model.train()
    return {"action_dz_rmse": results, "delta_vs_full": deltas}
