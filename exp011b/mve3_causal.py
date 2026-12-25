"""Step 2 of Exp011B: Disentangling Out-of-Order Arrival from Latency-Induced Missingness in MVE-3.

Key guarantees:
  1. Strict causal visibility (`t_obs <= t_now` AND `t_arr <= t_now`): NEVER pads unarrived/future
     events (`vis[:2] = True` is strictly forbidden).
  2. Clean handling of empty streams (`N = 0`) and single-event streams (`N = 1`) without crashes,
     NaNs, or batch-padding sensitivity.
  3. Three paired views per trajectory & query timestamp:
       - `full_sorted`: all events sampled in `[0, t_now]` sorted by `t_obs` (zero missingness, zero OOO)
       - `vis_sorted`: strictly arrived events (`t_arr <= t_now`) sorted by `t_obs` (offline re-sorted reference)
       - `vis_arrival`: exact same arrived event multiset ordered by `t_arr` (online streaming order)
  4. Detailed stream diagnostics: per-source visibility rates, latency quantiles (ms), and fraction
     of adjacent pairs in arrival order where sampling time steps backward (`t_obs[k] < t_obs[k-1]`).
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from exp011_mve.metrics import nrmse
from exp011_mve.models import _fp32, count_parameters, parallel_linear_scan
from exp011_mve.part2_datasets import _simulate_mve3_coupled_batch
from exp011_mve.part2_models import StreamingS5OutOfOrderModel, build_part2_model
from exp011_mve.runner import append_jsonl, atomic_save_torch, move_batch, set_seed


def sample_strict_poisson_times(
    rng: np.random.Generator,
    t_end: float,
    rate_hz: float,
    max_len: int,
) -> np.ndarray:
    """True homogeneous Poisson process on [0, t_end] without artificial min-2 clamping."""
    if t_end <= 0.0 or rate_hz <= 0.0 or max_len <= 0:
        return np.zeros(0, dtype=np.float64)
    n = min(int(rng.poisson(t_end * rate_hz)), max_len)
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.sort(rng.uniform(0.0, t_end, size=n)).astype(np.float64)


def compute_local_measure_dt_safe(
    times: np.ndarray,
    source_ids: np.ndarray,
    t_end: float,
) -> np.ndarray:
    """Permutation-invariant per-source trapezoidal measure weights supporting empty & 1-event streams."""
    n = len(times)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    w = np.zeros(n, dtype=np.float64)
    for m in np.unique(source_ids):
        idx = np.where(source_ids == m)[0]
        if len(idx) == 1:
            w[idx[0]] = max(t_end, 1e-3)
            continue
        tm = times[idx]
        order = np.argsort(tm, kind="mergesort")
        idx_s = idx[order]
        tm_s = tm[order]
        wm = np.empty_like(tm_s)
        wm[0] = 0.5 * (tm_s[1] - tm_s[0]) + 0.5 * max(tm_s[0], 0.0)
        if len(tm_s) > 2:
            wm[1:-1] = 0.5 * (tm_s[2:] - tm_s[:-2])
        wm[-1] = 0.5 * (tm_s[-1] - tm_s[-2]) + 0.5 * max(t_end - tm_s[-1], 0.0)
        w[idx_s] = np.maximum(wm, 1e-5)
    return w


def build_causal_triplet_views_from_raw(
    raw_t_obs_true: np.ndarray,
    raw_t_obs_meas: np.ndarray,
    raw_t_arr: np.ndarray,
    raw_vals_4d: np.ndarray,
    raw_sources: np.ndarray,
    t_now: float,
    dual_time: bool = False,
) -> dict[str, Any]:
    """Construct `full_sorted`, `vis_sorted`, and `vis_arrival` views from one trajectory's raw events.

    Strictly enforces `t_obs_true <= t_now` for full stream and `(t_obs_true <= t_now) & (t_arr <= t_now)`
    for visible streams. Never injects future or unarrived events even if visible count is 0 or 1.
    """
    in_window = raw_t_obs_true <= t_now + 1e-12
    t_true = raw_t_obs_true[in_window]
    t_meas = raw_t_obs_meas[in_window]
    t_arr = raw_t_arr[in_window]
    vals4 = raw_vals_4d[in_window]
    srcs = raw_sources[in_window]

    feat_dim = 5 if dual_time else 4
    feats = np.zeros((len(t_true), feat_dim), dtype=np.float64)
    if len(t_true) > 0:
        feats[:, :4] = vals4
        if dual_time:
            feats[:, 4] = np.clip(t_arr - t_meas, 0.0, 2.0)

    # 1. Full sorted stream (all events sampled up to t_now, sorted by measured t_obs, tie-broken by source)
    if len(t_meas) > 0:
        ord_full = np.lexsort((srcs, t_meas))
    else:
        ord_full = np.zeros(0, dtype=np.int64)
    full_t = t_meas[ord_full]
    full_v = feats[ord_full]
    full_s = srcs[ord_full]
    full_w = compute_local_measure_dt_safe(full_t, full_s, t_now)

    # 2. Strictly arrived subset: t_arr <= t_now (NO vis[:2] = True fallback!)
    vis_mask = t_arr <= t_now + 1e-12
    vis_t_raw = t_meas[vis_mask]
    vis_arr_raw = t_arr[vis_mask]
    vis_v_raw = feats[vis_mask]
    vis_s_raw = srcs[vis_mask]
    # Compute permutation-invariant weights ONCE on the visible set so vis_sorted & vis_arrival
    # contain the exact same multiset of event tuples!
    vis_w_raw = compute_local_measure_dt_safe(vis_t_raw, vis_s_raw, t_now)

    if len(vis_t_raw) > 0:
        ord_vis_time = np.lexsort((vis_s_raw, vis_t_raw))
        ord_vis_arr = np.lexsort((vis_s_raw, vis_arr_raw))
    else:
        ord_vis_time = np.zeros(0, dtype=np.int64)
        ord_vis_arr = np.zeros(0, dtype=np.int64)

    vis_sorted = {
        "times": vis_t_raw[ord_vis_time],
        "t_arr": vis_arr_raw[ord_vis_time],
        "vals": vis_v_raw[ord_vis_time],
        "source_ids": vis_s_raw[ord_vis_time],
        "weights": vis_w_raw[ord_vis_time],
    }
    vis_arrival = {
        "times": vis_t_raw[ord_vis_arr],
        "t_arr": vis_arr_raw[ord_vis_arr],
        "vals": vis_v_raw[ord_vis_arr],
        "source_ids": vis_s_raw[ord_vis_arr],
        "weights": vis_w_raw[ord_vis_arr],
    }
    full_sorted = {
        "times": full_t,
        "t_arr": t_arr[ord_full],
        "vals": full_v,
        "source_ids": full_s,
        "weights": full_w,
    }

    # Diagnostics for this trajectory
    lat_all = t_arr - t_true
    lat_vis = vis_arr_raw - t_true[vis_mask]
    arr_tobs = vis_arrival["times"]
    if len(arr_tobs) >= 2:
        diffs = arr_tobs[1:] - arr_tobs[:-1]
        n_adj_pairs = int(len(diffs))
        n_adj_inversions = int(np.sum(diffs < -1e-9))
    else:
        n_adj_pairs = 0
        n_adj_inversions = 0

    src_total_counts = [int(np.sum(srcs == m)) for m in range(4)]
    src_vis_counts = [int(np.sum(vis_s_raw == m)) for m in range(4)]

    return {
        "full_sorted": full_sorted,
        "vis_sorted": vis_sorted,
        "vis_arrival": vis_arrival,
        "diag": {
            "n_full": int(len(t_true)),
            "n_vis": int(len(vis_t_raw)),
            "src_total_counts": src_total_counts,
            "src_vis_counts": src_vis_counts,
            "lat_all_s": lat_all,
            "lat_vis_s": lat_vis,
            "lat_src_all_s": [lat_all[srcs == m] for m in range(4)],
            "n_adj_pairs": n_adj_pairs,
            "n_adj_inversions": n_adj_inversions,
        },
    }


class MVE3CausalDataset(Dataset):
    """Strict causal MVE-3 dataset supporting `full_sorted`, `vis_sorted`, and `vis_arrival` replay."""

    def __init__(
        self,
        n_samples: int,
        seed: int,
        p_ooo: float = 0.0,
        jitter_ratio: float = 0.0,
        quant_ms: float = 0.0,
        latency_aug: bool = False,
        dual_time: bool = False,
        view_mode: str = "vis_arrival",  # full_sorted | vis_sorted | vis_arrival
        t_now: float = 10.0,
        t_query_end: float = 10.8,
        n_queries: int = 8,
        per_src_rate: float = 1.25,
        max_len_per_src: int = 128,
        precomputed: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        assert view_mode in ("full_sorted", "vis_sorted", "vis_arrival")
        self.view_mode = view_mode
        self.dual_time = dual_time
        self.t_now = t_now
        rng = np.random.default_rng(seed)

        if precomputed is None:
            t_grid, states = _simulate_mve3_coupled_batch(rng, n_samples, t_end=t_query_end + 0.2, dt=0.01)
        else:
            t_grid, states = precomputed
            n_samples = states.shape[0]
        self.n_samples = n_samples
        self.d_in = 5 if dual_time else 4

        self.triplets: list[dict[str, Any]] = []
        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, 4), dtype=np.float64)

        for i in range(n_samples):
            t_true_l, t_meas_l, t_arr_l, v4_l, src_l = [], [], [], [], []
            cur_p_ooo = float(rng.uniform(0.0, 0.5)) if latency_aug else p_ooo
            cur_jitter = float(rng.uniform(0.0, 0.25)) if latency_aug else jitter_ratio

            for m in range(4):
                tm = sample_strict_poisson_times(rng, t_now, per_src_rate, max_len=max_len_per_src)
                if cur_p_ooo <= 1e-6:
                    lat = np.full_like(tm, 0.01)
                else:
                    if m < 2:
                        lat = rng.lognormal(math.log(0.02), 0.35, size=len(tm))
                    else:
                        scale = 0.15 + 0.65 * cur_p_ooo
                        lat = rng.lognormal(math.log(scale), 0.5, size=len(tm))
                t_arr = tm + lat

                t_meas = tm.copy()
                if len(tm) > 0 and cur_jitter > 0.0:
                    t_meas = np.clip(t_meas + rng.normal(0.0, cur_jitter * 0.2, size=len(tm)), 0.0, t_now)
                if len(tm) > 0 and quant_ms > 0.0:
                    q_s = quant_ms / 1000.0
                    t_meas = np.clip(np.round(t_meas / q_s) * q_s, 0.0, t_now)

                v4 = np.zeros((len(tm), 4), dtype=np.float64)
                if len(tm) > 0:
                    v4[:, m] = np.interp(tm, t_grid, states[i, :, m])

                t_true_l.append(tm)
                t_meas_l.append(t_meas)
                t_arr_l.append(t_arr)
                v4_l.append(v4)
                src_l.append(np.full(len(tm), m, dtype=np.int64))

            built = build_causal_triplet_views_from_raw(
                raw_t_obs_true=np.concatenate(t_true_l),
                raw_t_obs_meas=np.concatenate(t_meas_l),
                raw_t_arr=np.concatenate(t_arr_l),
                raw_vals_4d=np.concatenate(v4_l, axis=0),
                raw_sources=np.concatenate(src_l),
                t_now=t_now,
                dual_time=dual_time,
            )
            self.triplets.append(built)

            tq = np.linspace(t_now, t_query_end, n_queries, dtype=np.float64)
            self.q_times[i] = tq
            for c in range(4):
                self.q_targets[i, :, c] = np.interp(tq, t_grid, states[i, :, c])

    def set_view_mode(self, mode: str) -> MVE3CausalDataset:
        assert mode in ("full_sorted", "vis_sorted", "vis_arrival")
        self.view_mode = mode
        return self

    def summarize_diagnostics(self) -> dict[str, Any]:
        """Compute visibility rates, latency quantiles (ms), and arrival-order time-reversal fraction."""
        tot_full = sum(t["diag"]["n_full"] for t in self.triplets)
        tot_vis = sum(t["diag"]["n_vis"] for t in self.triplets)
        src_tot = np.sum([t["diag"]["src_total_counts"] for t in self.triplets], axis=0)
        src_vis = np.sum([t["diag"]["src_vis_counts"] for t in self.triplets], axis=0)

        n_empty = sum(1 for t in self.triplets if t["diag"]["n_vis"] == 0)
        n_single = sum(1 for t in self.triplets if t["diag"]["n_vis"] == 1)
        tot_adj_pairs = sum(t["diag"]["n_adj_pairs"] for t in self.triplets)
        tot_adj_inv = sum(t["diag"]["n_adj_inversions"] for t in self.triplets)
        per_traj_inv = [
            (t["diag"]["n_adj_inversions"] / t["diag"]["n_adj_pairs"]) if t["diag"]["n_adj_pairs"] > 0 else 0.0
            for t in self.triplets
        ]

        def _q_ms(arr_list: list[np.ndarray]) -> dict[str, float]:
            non_empty = [a for a in arr_list if len(a) > 0]
            if not non_empty:
                return {f"p{q}": 0.0 for q in (10, 25, 50, 75, 90, 95, 99)}
            cat = np.concatenate(non_empty) * 1000.0
            qs = np.percentile(cat, [10, 25, 50, 75, 90, 95, 99])
            return {f"p{q}": float(v) for q, v in zip((10, 25, 50, 75, 90, 95, 99), qs)}

        lat_all_list = [t["diag"]["lat_all_s"] for t in self.triplets]
        lat_vis_list = [t["diag"]["lat_vis_s"] for t in self.triplets]
        fast_list = [t["diag"]["lat_src_all_s"][m] for t in self.triplets for m in (0, 1)]
        slow_list = [t["diag"]["lat_src_all_s"][m] for t in self.triplets for m in (2, 3)]

        return {
            "n_trajectories": self.n_samples,
            "total_generated_events": int(tot_full),
            "total_visible_events": int(tot_vis),
            "vis_rate_total": float(tot_vis / max(tot_full, 1)),
            "vis_rate_by_source": {
                f"src_{m}": float(src_vis[m] / max(int(src_tot[m]), 1)) for m in range(4)
            },
            "empty_stream_count": int(n_empty),
            "empty_stream_frac": float(n_empty / max(self.n_samples, 1)),
            "single_event_count": int(n_single),
            "single_event_frac": float(n_single / max(self.n_samples, 1)),
            "adj_inversion_pairs": int(tot_adj_inv),
            "adj_total_pairs": int(tot_adj_pairs),
            "adj_inversion_frac": float(tot_adj_inv / max(tot_adj_pairs, 1)),
            "adj_inversion_per_traj_mean": float(np.mean(per_traj_inv)) if per_traj_inv else 0.0,
            "latency_quantiles_all_ms": _q_ms(lat_all_list),
            "latency_quantiles_vis_ms": _q_ms(lat_vis_list),
            "latency_quantiles_fast_src01_ms": _q_ms(fast_list),
            "latency_quantiles_slow_src23_ms": _q_ms(slow_list),
        }

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        v = self.triplets[idx][self.view_mode]
        return {
            "times": v["times"],
            "vals": v["vals"],
            "source_ids": v["source_ids"],
            "weights": v["weights"],
            "q_times": self.q_times[idx],
            "q_targets": self.q_targets[idx],
            "d_in": self.d_in,
        }


def collate_async_batch_safe(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Safe variable-length async collate supporting empty streams (`N = 0`) and single-event streams."""
    bsz = len(items)
    max_n = max(len(it["times"]) for it in items)
    alloc_n = max(max_n, 1)  # Allocate >=1 slot with valid_mask=False when empty to avoid 0-size indexing
    d_in = int(items[0]["vals"].shape[-1]) if items[0]["vals"].ndim == 2 else int(items[0].get("d_in", 4))
    n_q = len(items[0]["q_times"])
    d_out = items[0]["q_targets"].shape[-1]

    times = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    vals = torch.zeros((bsz, alloc_n, d_in), dtype=torch.float32)
    source_ids = torch.zeros((bsz, alloc_n), dtype=torch.long)
    weights = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, alloc_n), dtype=torch.bool)
    q_times = torch.zeros((bsz, n_q), dtype=torch.float32)
    q_targets = torch.zeros((bsz, n_q, d_out), dtype=torch.float32)

    for b, it in enumerate(items):
        n = len(it["times"])
        if n > 0:
            times[b, :n] = torch.from_numpy(it["times"].astype(np.float32))
            vals[b, :n] = torch.from_numpy(it["vals"].astype(np.float32))
            source_ids[b, :n] = torch.from_numpy(it["source_ids"].astype(np.int64))
            weights[b, :n] = torch.from_numpy(it["weights"].astype(np.float32))
            valid_mask[b, :n] = True
        q_times[b] = torch.from_numpy(it["q_times"].astype(np.float32))
        q_targets[b] = torch.from_numpy(it["q_targets"].astype(np.float32))

    return {
        "times": times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
        "q_targets": q_targets,
    }


def forward_model_safe(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Forward wrapper providing deterministic zero-prior prediction for zero-event (`N=0`) rows."""
    valid_mask = batch["valid_mask"]
    has_obs = valid_mask.any(dim=1)  # [B]
    bsz, n_q = batch["q_times"].shape
    d_out = batch["q_targets"].shape[-1]

    if not bool(has_obs.any().item()):
        # Entire batch has 0 arrived events: exact zero-observation prior mean 0
        pred = torch.zeros((bsz, n_q, d_out), device=batch["q_times"].device, dtype=torch.float32)
        h_q = torch.zeros((bsz, n_q, 1), device=batch["q_times"].device, dtype=torch.float32)
        return pred, h_q, {"n_neg_dt": 0, "n_empty_rows": int(bsz)}

    if bool(has_obs.all().item()):
        # Trim any trailing all-False columns so single-event batches run at exact length
        max_valid = int(valid_mask.long().sum(dim=1).max().item())
        pred, h_q, aux = model(
            batch["times"][:, :max_valid],
            batch["vals"][:, :max_valid],
            batch["source_ids"][:, :max_valid],
            batch["weights"][:, :max_valid],
            valid_mask[:, :max_valid],
            batch["q_times"],
        )
        out_aux = dict(aux)
        out_aux["n_empty_rows"] = 0
        return pred, h_q, out_aux

    # Mixed batch containing both non-empty and empty streams: evaluate non-empty subset cleanly
    idx_nonempty = torch.where(has_obs)[0]
    sub_mask = valid_mask[idx_nonempty]
    max_valid = int(sub_mask.long().sum(dim=1).max().item())
    sub_pred, sub_hq, aux = model(
        batch["times"][idx_nonempty, :max_valid],
        batch["vals"][idx_nonempty, :max_valid],
        batch["source_ids"][idx_nonempty, :max_valid],
        batch["weights"][idx_nonempty, :max_valid],
        sub_mask[:, :max_valid],
        batch["q_times"][idx_nonempty],
    )
    pred = torch.zeros((bsz, n_q, d_out), device=sub_pred.device, dtype=sub_pred.dtype)
    h_q = torch.zeros((bsz, n_q, sub_hq.shape[-1]), device=sub_hq.device, dtype=sub_hq.dtype)
    pred[idx_nonempty] = sub_pred
    h_q[idx_nonempty] = sub_hq
    out_aux = dict(aux)
    out_aux["n_empty_rows"] = int((~has_obs).sum().item())
    return pred, h_q, out_aux


@torch.no_grad()
def forward_s5_stream_clamped_dt(
    model: StreamingS5OutOfOrderModel,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Inference-only diagnostic on trained S5-VarDt(stream): clamp negative dt to 0 in arrival order.

    Isolates exponential amplification (`exp(lambda * dt)` for `dt < 0`) from non-chronological
    state ordering without modifying weights.
    """
    valid_mask = batch["valid_mask"]
    has_obs = valid_mask.any(dim=1)
    bsz, n_q = batch["q_times"].shape
    d_out = batch["q_targets"].shape[-1]
    if not bool(has_obs.any().item()):
        return torch.zeros((bsz, n_q, d_out), device=batch["q_times"].device, dtype=torch.float32)

    idx = torch.where(has_obs)[0]
    sub_mask = valid_mask[idx]
    max_v = int(sub_mask.long().sum(dim=1).max().item())
    times = batch["times"][idx, :max_v]
    vals = batch["vals"][idx, :max_v]
    source_ids = batch["source_ids"][idx, :max_v]
    q_times = batch["q_times"][idx]

    dt = torch.zeros_like(times, dtype=torch.float32)
    dt[:, 1:] = torch.clamp(_fp32(times[:, 1:]) - _fp32(times[:, :-1]), min=0.0)
    dt[:, 0] = 0.05

    x = model.val_proj(vals) + model.src_emb(source_ids.clamp(min=0, max=model.src_emb.num_embeddings - 1))
    for layer in model.layers:
        u = layer.norm1(x).float()
        lam_re = -F.softplus(layer.log_neg_re.float()) - 1e-4
        lam_im = layer.im.float()
        lam = torch.complex(lam_re, lam_im)
        dt_f = _fp32(dt).unsqueeze(-1)
        z = dt_f * lam.view(1, 1, -1)
        a_bar = torch.exp(z)
        zoh = torch.where(torch.abs(z) > 1e-4, (a_bar - 1.0) / lam.view(1, 1, -1), dt_f * (1.0 + 0.5 * z))
        bu = torch.complex(layer.b_re(u), layer.b_im(u)) * zoh
        m = sub_mask.unsqueeze(-1)
        a_bar = torch.where(m, a_bar, torch.ones_like(a_bar))
        bu = torch.where(m, bu, torch.zeros_like(bu))
        h = parallel_linear_scan(a_bar, bu)
        y = layer.c_re(h.real) - layer.c_im(h.imag) + u * layer.d_skip.float()
        x = x + y.to(x.dtype)
        x = x + layer.ff(layer.norm2(x))
    x = model.final_norm(x)

    sub_b, n_k, d = x.shape
    last_idx = (sub_mask.long() * torch.arange(1, n_k + 1, device=x.device).view(1, -1)).argmax(dim=-1)
    h_last = x[torch.arange(sub_b, device=x.device), last_idx].unsqueeze(1).expand(sub_b, q_times.shape[1], d)
    t_last = _fp32(times)[torch.arange(sub_b, device=x.device), last_idx].unsqueeze(1)
    dt_q = torch.clamp(_fp32(q_times) - t_last, min=0.0, max=20.0).unsqueeze(-1)
    c_re, c_im = model.q_to_c(h_last.float()).chunk(2, dim=-1)
    lam = torch.complex(-F.softplus(model.q_neg_re.float()) - 1e-4, model.q_im.float())
    evolved = (torch.complex(c_re, c_im) * torch.exp(dt_q * lam.view(1, 1, -1))).real
    sub_pred = model.head(model.q_out(evolved.to(x.dtype)))

    pred = torch.zeros((bsz, n_q, d_out), device=sub_pred.device, dtype=sub_pred.dtype)
    pred[idx] = sub_pred
    return pred


def train_mve3_causal_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    ckpt_dir: Path,
    epochs: int = 25,
    lr: float = 1e-3,
    resume: bool = True,
) -> dict[str, Any]:
    """Train MVE-3B model using safe causal collate & forward, saving atomic verifiable checkpoints."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = ckpt_dir / "ckpt_latest.pt"
    best_ckpt = ckpt_dir / "ckpt_best.pt"

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    start_epoch = 0
    best_val = float("inf")
    total_steps = 0
    elapsed_prior = 0.0

    if resume and latest_ckpt.exists():
        st = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        start_epoch = int(st["epoch"]) + 1
        best_val = float(st.get("best_val_nrmse", float("inf")))
        total_steps = int(st.get("total_steps", 0))
        elapsed_prior = float(st.get("elapsed_s", 0.0))

    t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs):
        model.train()
        for batch in train_loader:
            b = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred, _, _ = forward_model_safe(model, b)
            loss = F.mse_loss(pred, b["q_targets"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch}, step={total_steps}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_steps += 1
        scheduler.step()

        if (epoch + 1) % 2 == 0 or (epoch + 1) == epochs:
            val_res = eval_mve3_view(model, val_loader, device)
            cur_val = val_res["nrmse"]
            elapsed_now = elapsed_prior + (time.perf_counter() - t0)
            payload = {
                "epoch": epoch,
                "total_steps": total_steps,
                "best_val_nrmse": min(best_val, cur_val),
                "val_nrmse": cur_val,
                "elapsed_s": elapsed_now,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            }
            atomic_save_torch(latest_ckpt, payload)
            if cur_val < best_val:
                best_val = cur_val
                atomic_save_torch(best_ckpt, payload)

    if best_ckpt.exists():
        st = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])

    return {
        "best_val_nrmse": float(best_val),
        "total_steps": int(total_steps),
        "train_wall_s": float(elapsed_prior + (time.perf_counter() - t0)),
    }


@torch.no_grad()
def eval_mve3_view(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    """Evaluate one MVE-3B stream view (`full_sorted`, `vis_sorted`, or `vis_arrival`)."""
    model.eval()
    preds, targets = [], []
    preds_clamped: list[np.ndarray] = []
    is_s5_stream = isinstance(model, StreamingS5OutOfOrderModel)
    n_nan_batches = 0
    n_total = 0
    total_neg_dt = 0
    total_empty = 0

    for batch in loader:
        b = move_batch(batch, device)
        pred, _, aux = forward_model_safe(model, b)
        n_total += 1
        total_neg_dt += int(aux.get("n_neg_dt", 0))
        total_empty += int(aux.get("n_empty_rows", 0))
        if not torch.isfinite(pred).all() or pred.abs().max().item() > 1e4:
            n_nan_batches += 1
            pred = torch.nan_to_num(pred, nan=0.0, posinf=1e3, neginf=-1e3).clamp(-1e3, 1e3)
        preds.append(pred.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
        if is_s5_stream:
            pc = forward_s5_stream_clamped_dt(model, b)
            preds_clamped.append(pc.cpu().numpy())

    p = np.concatenate(preds, axis=0)
    y = np.concatenate(targets, axis=0)
    res: dict[str, Any] = {
        "nrmse": nrmse(p, y),
        "divergence_rate": float(n_nan_batches / max(n_total, 1)),
        "total_neg_dt": int(total_neg_dt),
        "total_empty_rows": int(total_empty),
    }
    if is_s5_stream and preds_clamped:
        res["nrmse_clamped_dt0"] = nrmse(np.concatenate(preds_clamped, axis=0), y)
    return res


@torch.no_grad()
def eval_mve3_triplet_decomposition(
    model: nn.Module,
    ds: MVE3CausalDataset,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate `full_sorted`, `vis_sorted`, and `vis_arrival` on the exact same trajectories."""
    prev_mode = ds.view_mode
    out_views: dict[str, Any] = {}
    for mode in ("full_sorted", "vis_sorted", "vis_arrival"):
        ds.set_view_mode(mode)
        ldr = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch_safe)
        out_views[mode] = eval_mve3_view(model, ldr, device)
    ds.set_view_mode(prev_mode)

    e_full = out_views["full_sorted"]["nrmse"]
    e_vis_sort = out_views["vis_sorted"]["nrmse"]
    e_vis_arr = out_views["vis_arrival"]["nrmse"]

    delta_missing = float(e_vis_sort - e_full)
    delta_pure_ooo = float(e_vis_arr - e_vis_sort)
    delta_combined = float(e_vis_arr - e_full)

    decomp: dict[str, Any] = {
        "nrmse_full_sorted": e_full,
        "nrmse_vis_sorted": e_vis_sort,
        "nrmse_vis_arrival": e_vis_arr,
        "delta_missing": delta_missing,
        "delta_pure_ooo": delta_pure_ooo,
        "delta_combined": delta_combined,
        "dr_missing": float(e_vis_sort / max(e_full, 1e-8)),
        "dr_pure_ooo": float(e_vis_arr / max(e_vis_sort, 1e-8)),
        "dr_combined": float(e_vis_arr / max(e_full, 1e-8)),
        "pure_ooo_share": float(delta_pure_ooo / delta_combined) if abs(delta_combined) > 1e-6 else 0.0,
        "views": out_views,
    }
    if "nrmse_clamped_dt0" in out_views["vis_arrival"]:
        e_clamp = float(out_views["vis_arrival"]["nrmse_clamped_dt0"])
        decomp["nrmse_vis_arrival_clamped_dt0"] = e_clamp
        decomp["delta_order_clamped_vs_sorted"] = float(e_clamp - e_vis_sort)
        decomp["delta_neg_dt_amplification"] = float(e_vis_arr - e_clamp)
    return decomp


MVE3B_SPECS = [
    ("Trans-CTRoPE(t_obs)", "Trans-CTRoPE", False, False),
    ("Trans-CTRoPE(t_obs,t_arr)", "Trans-CTRoPE-DualTime", True, False),
    ("MW-CTAttn(t_obs,t_arr)", "MW-CTAttn-DualTime", True, False),
    ("Trans-CTRoPE+H6-LatencyAug", "Trans-CTRoPE-DualTime", True, True),
    ("S5-VarDt(stream)", "S5-VarDt-Stream", False, False),
    ("Mamba-Dt(stream)", "Mamba-Dt-Stream", False, False),
]


def _sign_consistency(diffs: list[float], tol: float = 1e-5) -> str:
    pos = sum(1 for d in diffs if d > tol)
    neg = sum(1 for d in diffs if d < -tol)
    zero = len(diffs) - pos - neg
    if zero == len(diffs):
        return "null_effect"
    if pos == len(diffs):
        return "consistent_positive"
    if neg == len(diffs):
        return "consistent_negative"
    return "undecided"


def run_step2_mve3_causal(
    work_dir: Path,
    ledger_path: Path,
    device: torch.device,
    seeds: list[int],
    n_train: int,
    n_val: int,
    n_test: int,
    epochs: int,
    batch_size: int,
    resume: bool,
    completed_ids: set[str],
    gpu_info: dict[str, str],
    git_commit: str,
) -> dict[str, Any]:
    """Execute Step 2 MVE-3B causal decomposition across all 6 specs x 3 seeds."""
    print(f"\n[Step 2 / MVE-3B] Precomputing 4D coupled trajectories (train={n_train}, val={n_val}, test={n_test})...")
    tr_sim = _simulate_mve3_coupled_batch(np.random.default_rng(30001), n_train)
    va_sim = _simulate_mve3_coupled_batch(np.random.default_rng(30002), n_val)
    te_sim = _simulate_mve3_coupled_batch(np.random.default_rng(30003), n_test)

    p_levels = [0.0, 0.1, 0.3, 0.5]
    # Pre-build paired test suites for single-time (d_in=4) and dual-time (d_in=5)
    test_suites: dict[tuple[bool, float], MVE3CausalDataset] = {}
    stream_diagnostics: dict[str, Any] = {}
    for p_ooo in p_levels:
        for dual in (False, True):
            ds = MVE3CausalDataset(
                n_test,
                seed=32000 + int(p_ooo * 100),
                p_ooo=p_ooo,
                dual_time=dual,
                precomputed=te_sim,
            )
            test_suites[(dual, p_ooo)] = ds
            if not dual:
                stream_diagnostics[f"ooo_{int(p_ooo * 100)}"] = ds.summarize_diagnostics()

    for seed in seeds:
        for label, arch_key, dual_time, lat_aug in MVE3B_SPECS:
            unit_id = f"exp011b_mve3__{label}__s{seed}"
            if resume and unit_id in completed_ids:
                print(f"[Step 2 / MVE-3B] Skipping completed {unit_id}")
                continue

            print(f"\n[Step 2 / MVE-3B] Running {unit_id}...")
            set_seed(seed)
            model = build_part2_model(arch_key, d_in=4, d_out=4, num_sources=8).to(device)
            n_params = count_parameters(model)

            tr_ds = MVE3CausalDataset(
                n_train,
                seed=31000 + seed,
                p_ooo=0.0,
                latency_aug=lat_aug,
                dual_time=dual_time,
                view_mode="vis_arrival",
                precomputed=tr_sim,
            )
            va_ds = MVE3CausalDataset(
                n_val,
                seed=31500,
                p_ooo=0.0,
                dual_time=dual_time,
                view_mode="vis_arrival",
                precomputed=va_sim,
            )
            gen = torch.Generator()
            gen.manual_seed(seed * 1000 + 31)
            tr_ldr = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_async_batch_safe)
            va_ldr = DataLoader(va_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_async_batch_safe)

            ckpt_dir = work_dir / "checkpoints_mve3b" / unit_id
            train_info = train_mve3_causal_model(
                model, tr_ldr, va_ldr, device, ckpt_dir, epochs=epochs, lr=1e-3, resume=resume
            )

            ooo_decomp = {
                f"ooo_{int(p_ooo * 100)}": eval_mve3_triplet_decomposition(
                    model, test_suites[(dual_time, p_ooo)], batch_size=batch_size, device=device
                )
                for p_ooo in p_levels
            }

            rec = {
                "exp": "Exp011B_MVE3",
                "unit_id": unit_id,
                "label": label,
                "arch": arch_key,
                "dual_time": dual_time,
                "latency_aug": lat_aug,
                "seed": seed,
                "n_params": n_params,
                "git_commit": git_commit,
                "gpu": gpu_info,
                "status": "completed",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "ckpt_best_path": str((ckpt_dir / "ckpt_best.pt").as_posix()),
                "train": train_info,
                "ooo_decomposition": ooo_decomp,
            }
            append_jsonl(ledger_path, rec)
            d30 = ooo_decomp["ooo_30"]
            print(
                f"[Step 2 / MVE-3B] DONE {unit_id}: p_ooo=0.30 -> full={d30['nrmse_full_sorted']:.4f}, "
                f"vis_sorted={d30['nrmse_vis_sorted']:.4f} (d_miss={d30['delta_missing']:+.4f}), "
                f"vis_arrival={d30['nrmse_vis_arrival']:.4f} (d_ooo={d30['delta_pure_ooo']:+.4f}, "
                f"DR_ooo={d30['dr_pure_ooo']:.2f}x)"
            )

    return summarize_step2_mve3(ledger_path, stream_diagnostics, git_commit)


def summarize_step2_mve3(
    ledger_path: Path,
    stream_diagnostics: dict[str, Any],
    git_commit: str,
) -> dict[str, Any]:
    """Aggregate per-seed paired differences and mean/std for Step 2 MVE-3B."""
    recs: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("exp") == "Exp011B_MVE3" and r.get("status") == "completed":
                    recs[r["unit_id"]] = r

    by_label: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(recs.values(), key=lambda x: (x["label"], int(x["seed"]))):
        by_label.setdefault(r["label"], []).append(r)

    summary_models: dict[str, Any] = {}
    for lbl, rs in by_label.items():
        per_p: dict[str, Any] = {}
        for p_key in ("ooo_0", "ooo_10", "ooo_30", "ooo_50"):
            full_v = [x["ooo_decomposition"][p_key]["nrmse_full_sorted"] for x in rs]
            vsort_v = [x["ooo_decomposition"][p_key]["nrmse_vis_sorted"] for x in rs]
            varr_v = [x["ooo_decomposition"][p_key]["nrmse_vis_arrival"] for x in rs]
            d_miss = [x["ooo_decomposition"][p_key]["delta_missing"] for x in rs]
            d_ooo = [x["ooo_decomposition"][p_key]["delta_pure_ooo"] for x in rs]
            d_comb = [x["ooo_decomposition"][p_key]["delta_combined"] for x in rs]
            dr_miss = [x["ooo_decomposition"][p_key]["dr_missing"] for x in rs]
            dr_ooo = [x["ooo_decomposition"][p_key]["dr_pure_ooo"] for x in rs]
            dr_comb = [x["ooo_decomposition"][p_key]["dr_combined"] for x in rs]

            entry: dict[str, Any] = {
                "seeds": [int(x["seed"]) for x in rs],
                "nrmse_full_sorted_mean": float(np.mean(full_v)),
                "nrmse_full_sorted_std": float(np.std(full_v)),
                "nrmse_vis_sorted_mean": float(np.mean(vsort_v)),
                "nrmse_vis_sorted_std": float(np.std(vsort_v)),
                "nrmse_vis_arrival_mean": float(np.mean(varr_v)),
                "nrmse_vis_arrival_std": float(np.std(varr_v)),
                "delta_missing_per_seed": d_miss,
                "delta_missing_mean": float(np.mean(d_miss)),
                "delta_missing_std": float(np.std(d_miss)),
                "delta_missing_direction": _sign_consistency(d_miss),
                "delta_pure_ooo_per_seed": d_ooo,
                "delta_pure_ooo_mean": float(np.mean(d_ooo)),
                "delta_pure_ooo_std": float(np.std(d_ooo)),
                "delta_pure_ooo_direction": _sign_consistency(d_ooo),
                "delta_combined_per_seed": d_comb,
                "delta_combined_mean": float(np.mean(d_comb)),
                "delta_combined_std": float(np.std(d_comb)),
                "dr_missing_mean": float(np.mean(dr_miss)),
                "dr_pure_ooo_mean": float(np.mean(dr_ooo)),
                "dr_pure_ooo_std": float(np.std(dr_ooo)),
                "dr_combined_mean": float(np.mean(dr_comb)),
            }
            if "nrmse_vis_arrival_clamped_dt0" in rs[0]["ooo_decomposition"][p_key]:
                clamp_v = [x["ooo_decomposition"][p_key]["nrmse_vis_arrival_clamped_dt0"] for x in rs]
                d_ord_clamp = [x["ooo_decomposition"][p_key]["delta_order_clamped_vs_sorted"] for x in rs]
                d_neg_amp = [x["ooo_decomposition"][p_key]["delta_neg_dt_amplification"] for x in rs]
                entry["nrmse_vis_arrival_clamped_dt0_mean"] = float(np.mean(clamp_v))
                entry["nrmse_vis_arrival_clamped_dt0_std"] = float(np.std(clamp_v))
                entry["delta_order_clamped_vs_sorted_mean"] = float(np.mean(d_ord_clamp))
                entry["delta_neg_dt_amplification_mean"] = float(np.mean(d_neg_amp))
            per_p[p_key] = entry

        # Also compare arrival-order p_ooo=0.30 against arrival-order p_ooo=0.00 (legacy MVE-3 metric)
        legacy_dr30 = [
            x["ooo_decomposition"]["ooo_30"]["nrmse_vis_arrival"]
            / max(x["ooo_decomposition"]["ooo_0"]["nrmse_vis_arrival"], 1e-8)
            for x in rs
        ]
        summary_models[lbl] = {
            "n_seeds": len(rs),
            "n_params": rs[0]["n_params"],
            "legacy_arrival_dr_ooo30_vs_ooo0_mean": float(np.mean(legacy_dr30)),
            "legacy_arrival_dr_ooo30_vs_ooo0_std": float(np.std(legacy_dr30)),
            "by_p_ooo": per_p,
        }

    return {
        "exp": "Exp011B_Step2_MVE3_Causal_Decomposition",
        "git_commit": git_commit,
        "n_completed_units": len(recs),
        "stream_diagnostics": stream_diagnostics,
        "by_model": summary_models,
    }
