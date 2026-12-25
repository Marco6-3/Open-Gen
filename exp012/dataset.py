"""Data001-backed multi-rate asynchronous dataset & Standard Evaluation Suite (D) perturbations for Exp012.

Covers:
  - Mixed 4D nonlinear coupled Duffing-chain + 4D Lorenz-63 chaotic dynamics (`t in [0, 10.2s]`).
  - Observation window `[0, t_now = 6.0s]`; query grid `t_q in [6.0s, 10.0s]` (slot 0 is exact
    state estimation `t_q = t_now`; slots 1..16 span autonomous blackout horizons `+0.10s .. +4.00s`).
  - Dual-view multi-rate asynchronous training (`T3a`, alignment weight 0.0 per Exp011B decision).
  - Standard Evaluation Suite D test generators:
      1. `nominal_async` (arrival-ordered multi-rate async)
      2. `ooo_full_sorted` / `ooo_vis_sorted` / `ooo_vis_arrival` (Exp011B causal OOO vs missingness split)
      3. `dup_burst_8x` (8x duplicate burst on sources 0,1 with ZERO new physical information)
      4. `true_oversample_5x` (5x genuine physical sampling rate adding real intermediate states)
      5. `cf_clock_shift_1000s` & `cf_erase_timestamps` (Exp010 physical-time counterfactuals)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.integrate import solve_ivp
from torch.utils.data import Dataset

from exp011b.mve3_causal import (
    compute_local_measure_dt_safe,
    sample_strict_poisson_times,
)


def simulate_exp012_hybrid_trajectories(
    rng: np.random.Generator,
    n_samples: int,
    t_end: float = 10.2,
    dt_grid: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate balanced 50/50 mix of 4D nonlinear coupled Duffing-chain & 4D Lorenz-63 trajectories."""
    n_steps = int(round(t_end / dt_grid))
    t_grid = np.linspace(0.0, t_end, n_steps + 1, dtype=np.float64)
    states = np.zeros((n_samples, len(t_grid), 4), dtype=np.float64)

    for i in range(n_samples):
        if i % 2 == 0:
            # 4D nonlinear coupled Duffing oscillator with per-trajectory randomized stiffness
            w_scale = float(rng.uniform(0.85, 1.35))
            w = np.array([1.0, 1.75, 2.55, 3.4], dtype=np.float64) * w_scale
            y0 = rng.uniform(-1.0, 1.0, size=8)

            def rhs_osc(_t: float, y: np.ndarray) -> np.ndarray:
                q, p = y[:4], y[4:]
                dp = -(w**2) * q - 0.08 * p - 0.25 * (q**3) + 0.45 * (np.roll(q, 1) + np.roll(q, -1) - 2.0 * q)
                return np.concatenate([p, dp])

            sol = solve_ivp(rhs_osc, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8)
            states[i] = sol.y[:4].T
        else:
            # 4D Lorenz-63 chaotic attractor + coupled damped auxiliary readout
            sigma, rho, beta_l = 10.0, float(rng.uniform(25.0, 30.0)), 8.0 / 3.0
            y_init = np.array([1.0, 1.0, 20.0, 0.0], dtype=np.float64) + rng.uniform(-3.5, 3.5, size=4)

            def rhs_lor(_t: float, y: np.ndarray) -> list[float]:
                return [
                    0.25 * sigma * (y[1] - y[0]),
                    0.25 * (y[0] * (rho - y[2]) - y[1]),
                    0.25 * (y[0] * y[1] - beta_l * y[2]),
                    -0.5 * y[3] + 0.08 * (y[0] + 0.5 * y[1]),
                ]

            burn = solve_ivp(rhs_lor, (0.0, 3.0), y_init, method="RK45", rtol=1e-6, atol=1e-8)
            sol = solve_ivp(rhs_lor, (0.0, t_end), burn.y[:, -1], t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8)
            st = sol.y.T.copy()
            st[:, 0] /= 10.0
            st[:, 1] /= 12.0
            st[:, 2] = (st[:, 2] - 25.0) / 10.0
            states[i] = st

    return t_grid, states


EXP012_QUERY_OFFSETS = np.array(
    [0.0, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.40, 2.80, 3.20, 3.60, 4.00],
    dtype=np.float64,
)


def _sample_multirate_async_view(
    rng: np.random.Generator,
    t_grid: np.ndarray,
    traj: np.ndarray,
    t_now: float,
    rates_hz: list[float],
    lat_scales_s: list[float],
    order: str = "vis_arrival",  # full_sorted | vis_sorted | vis_arrival
    max_per_src: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    t_obs_l, t_arr_l, val_l, src_l = [], [], [], []
    for m in range(4):
        tm = sample_strict_poisson_times(rng, t_now, rates_hz[m], max_len=max_per_src)
        if len(tm) == 0:
            continue
        if lat_scales_s[m] <= 1e-6:
            lat = np.zeros_like(tm)
        else:
            lat = rng.lognormal(math.log(lat_scales_s[m]), 0.45, size=len(tm))
        t_arr = tm + lat
        v4 = np.zeros((len(tm), 4), dtype=np.float64)
        v4[:, m] = np.interp(tm, t_grid, traj[:, m])

        t_obs_l.append(tm)
        t_arr_l.append(t_arr)
        val_l.append(v4)
        src_l.append(np.full(len(tm), m, dtype=np.int64))

    if not t_obs_l:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 4), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )

    all_t = np.concatenate(t_obs_l)
    all_arr = np.concatenate(t_arr_l)
    all_v = np.concatenate(val_l, axis=0)
    all_s = np.concatenate(src_l)

    if order == "full_sorted":
        perm = np.lexsort((all_s, all_t))
        t_out, v_out, s_out = all_t[perm], all_v[perm], all_s[perm]
        w_out = compute_local_measure_dt_safe(t_out, s_out, t_now)
        return t_out, v_out, s_out, w_out

    # Strict causal arrival filter: t_arr <= t_now (zero future padding!)
    vis = all_arr <= t_now + 1e-12
    vt = all_t[vis]
    varr = all_arr[vis]
    vv = all_v[vis]
    vs = all_s[vis]
    vw = compute_local_measure_dt_safe(vt, vs, t_now)
    if len(vt) == 0:
        return vt, vv, vs, vw

    if order == "vis_sorted":
        perm = np.lexsort((vs, vt))
    else:
        perm = np.lexsort((vs, varr))
    return vt[perm], vv[perm], vs[perm], vw[perm]


class Exp012TrainValDataset(Dataset):
    """Dual-view (`T3a`) multi-rate async training / validation dataset for Exp012."""

    def __init__(
        self,
        t_grid: np.ndarray,
        states: np.ndarray,
        seed: int,
        paired_view: bool = True,
        t_now: float = 6.0,
    ) -> None:
        super().__init__()
        self.n_samples = states.shape[0]
        self.paired_view = paired_view
        rng = np.random.default_rng(seed)

        self.v1_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.v2_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        q_times_1d = t_now + EXP012_QUERY_OFFSETS
        self.q_times = np.tile(q_times_1d[None, :], (self.n_samples, 1))
        self.q_targets = np.zeros((self.n_samples, len(q_times_1d), 4), dtype=np.float64)

        for i in range(self.n_samples):
            rates1 = [float(rng.uniform(1.5, 18.0)) for _ in range(4)]
            lats1 = [float(rng.uniform(0.01, 0.22)) for _ in range(4)]
            self.v1_list.append(
                _sample_multirate_async_view(rng, t_grid, states[i], t_now, rates1, lats1, order="vis_arrival")
            )
            if paired_view:
                rates2 = [float(rng.uniform(1.5, 18.0)) for _ in range(4)]
                lats2 = [float(rng.uniform(0.01, 0.22)) for _ in range(4)]
                self.v2_list.append(
                    _sample_multirate_async_view(rng, t_grid, states[i], t_now, rates2, lats2, order="vis_arrival")
                )
            for c in range(4):
                self.q_targets[i, :, c] = np.interp(q_times_1d, t_grid, states[i, :, c])

        # Pre-cast to torch tensors once after all RNG sampling finishes (0 RNG impact, 8x faster DataLoader)
        self._items: list[dict[str, torch.Tensor]] = []
        qt_t = torch.from_numpy(self.q_times.astype(np.float32))
        qy_t = torch.from_numpy(self.q_targets.astype(np.float32))
        for i in range(self.n_samples):
            t1, v1, s1, w1 = self.v1_list[i]
            rec: dict[str, torch.Tensor] = {
                "times": torch.from_numpy(t1.astype(np.float32)),
                "vals": torch.from_numpy(v1.astype(np.float32)),
                "source_ids": torch.from_numpy(s1.astype(np.int64)),
                "weights": torch.from_numpy(w1.astype(np.float32)),
                "q_times": qt_t[i],
                "q_targets": qy_t[i],
            }
            if self.paired_view:
                t2, v2, s2, w2 = self.v2_list[i]
                rec.update(
                    {
                        "pair_times": torch.from_numpy(t2.astype(np.float32)),
                        "pair_vals": torch.from_numpy(v2.astype(np.float32)),
                        "pair_source_ids": torch.from_numpy(s2.astype(np.int64)),
                        "pair_weights": torch.from_numpy(w2.astype(np.float32)),
                    }
                )
            self._items.append(rec)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def build_standard_eval_suite_d(
    t_grid: np.ndarray,
    states: np.ndarray,
    seed: int = 72001,
    t_now: float = 6.0,
) -> dict[str, list[dict[str, Any]]]:
    """Construct all paired test conditions of Standard Evaluation Suite (D) on identical trajectories."""
    n_test = states.shape[0]
    q_times_1d = t_now + EXP012_QUERY_OFFSETS

    suite: dict[str, list[dict[str, Any]]] = {
        "nominal_async": [],
        "ooo_full_sorted": [],
        "ooo_vis_sorted": [],
        "ooo_vis_arrival": [],
        "dup_burst_8x": [],
        "true_oversample_5x": [],
        "cf_clock_shift_1000s": [],
        "cf_erase_timestamps": [],
    }

    for i in range(n_test):
        q_targets = np.stack([np.interp(q_times_1d, t_grid, states[i, :, c]) for c in range(4)], axis=-1)

        # 1. Nominal multi-rate async (6 Hz per channel = 24 Hz total, mild 25ms latency)
        st_rng = np.random.default_rng(seed * 100 + i)
        t_nom, v_nom, s_nom, w_nom = _sample_multirate_async_view(
            st_rng, t_grid, states[i], t_now, [6.0, 6.0, 6.0, 6.0], [0.025, 0.025, 0.025, 0.025], order="vis_arrival"
        )
        nom_item = {
            "times": t_nom,
            "vals": v_nom,
            "source_ids": s_nom,
            "weights": w_nom,
            "q_times": q_times_1d.copy(),
            "q_targets": q_targets,
        }
        suite["nominal_async"].append(nom_item)

        # 5. CF Clock Shift +1000s (exact same observations shifted by +1000s)
        suite["cf_clock_shift_1000s"].append(
            {
                "times": t_nom + 1000.0,
                "vals": v_nom.copy(),
                "source_ids": s_nom.copy(),
                "weights": w_nom.copy(),
                "q_times": q_times_1d + 1000.0,
                "q_targets": q_targets,
            }
        )

        # 6. CF Erase Physical Timestamps -> uniform grid [0, t_now]
        if len(t_nom) >= 2:
            t_erased = np.linspace(0.0, t_now, len(t_nom), dtype=np.float64)
        elif len(t_nom) == 1:
            t_erased = np.array([t_now], dtype=np.float64)
        else:
            t_erased = t_nom.copy()
        w_erased = compute_local_measure_dt_safe(t_erased, s_nom, t_now)
        suite["cf_erase_timestamps"].append(
            {
                "times": t_erased,
                "vals": v_nom.copy(),
                "source_ids": s_nom.copy(),
                "weights": w_erased,
                "q_times": q_times_1d.copy(),
                "q_targets": q_targets,
            }
        )

        # 2. Heavy OOO vs Missingness Triplet (fast sources 0,1 @ 15ms; slow sources 2,3 @ 380ms LogNormal)
        for mode_key, order_name in (
            ("ooo_full_sorted", "full_sorted"),
            ("ooo_vis_sorted", "vis_sorted"),
            ("ooo_vis_arrival", "vis_arrival"),
        ):
            ooo_rng = np.random.default_rng(seed * 200 + i)  # Identical raw events across all 3 views!
            to, vo, so, wo = _sample_multirate_async_view(
                ooo_rng,
                t_grid,
                states[i],
                t_now,
                [4.0, 4.0, 4.0, 4.0],
                [0.015, 0.015, 0.380, 0.380],
                order=order_name,
            )
            suite[mode_key].append(
                {
                    "times": to,
                    "vals": vo,
                    "source_ids": so,
                    "weights": wo,
                    "q_times": q_times_1d.copy(),
                    "q_targets": q_targets,
                }
            )

        # 3. Pure Duplicate Burst 8x (+0 new physical information! Duplicates arrived tokens of sources 0 & 1)
        dup_t_l, dup_v_l, dup_s_l = [t_nom], [v_nom], [s_nom]
        mask_01 = (s_nom == 0) | (s_nom == 1)
        if np.any(mask_01):
            base_t = t_nom[mask_01]
            base_v = v_nom[mask_01]
            base_s = s_nom[mask_01]
            for rep in range(1, 8):
                # Sub-millisecond timestamp micro-offset holding exact same captured value (+0 physical info!)
                jitter_t = np.clip(base_t + (rep - 4) * 1e-4, 0.0, t_now)
                dup_t_l.append(jitter_t)
                dup_v_l.append(base_v.copy())
                dup_s_l.append(base_s.copy())
        dt_all = np.concatenate(dup_t_l)
        dv_all = np.concatenate(dup_v_l, axis=0)
        ds_all = np.concatenate(dup_s_l)
        d_ord = np.lexsort((ds_all, dt_all))
        dt_s, dv_s, ds_s = dt_all[d_ord], dv_all[d_ord], ds_all[d_ord]
        dw_s = compute_local_measure_dt_safe(dt_s, ds_s, t_now)
        suite["dup_burst_8x"].append(
            {
                "times": dt_s,
                "vals": dv_s,
                "source_ids": ds_s,
                "weights": dw_s,
                "q_times": q_times_1d.copy(),
                "q_targets": q_targets,
            }
        )

        # 4. True High-Rate Physical Oversampling 5x (30 Hz per channel = genuine new physical observations!)
        ov_rng = np.random.default_rng(seed * 300 + i)
        t_ov, v_ov, s_ov, w_ov = _sample_multirate_async_view(
            ov_rng,
            t_grid,
            states[i],
            t_now,
            [30.0, 30.0, 30.0, 30.0],
            [0.025, 0.025, 0.025, 0.025],
            order="vis_arrival",
            max_per_src=220,
        )
        suite["true_oversample_5x"].append(
            {
                "times": t_ov,
                "vals": v_ov,
                "source_ids": s_ov,
                "weights": w_ov,
                "q_times": q_times_1d.copy(),
                "q_targets": q_targets,
            }
        )

    return suite


def collate_exp012_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Safe variable-length batch collation supporting optional `pair_*` dual views and empty streams."""
    bsz = len(items)
    max_n = max(len(it["times"]) for it in items)
    alloc_n = max(max_n, 1)
    n_q = len(items[0]["q_times"])

    times = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    vals = torch.zeros((bsz, alloc_n, 4), dtype=torch.float32)
    src = torch.zeros((bsz, alloc_n), dtype=torch.long)
    w = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    mask = torch.zeros((bsz, alloc_n), dtype=torch.bool)
    qt = torch.zeros((bsz, n_q), dtype=torch.float32)
    qy = torch.zeros((bsz, n_q, 4), dtype=torch.float32)

    for b, it in enumerate(items):
        n = len(it["times"])
        if n > 0:
            if isinstance(it["times"], torch.Tensor):
                times[b, :n] = it["times"]
                vals[b, :n] = it["vals"]
                src[b, :n] = it["source_ids"]
                w[b, :n] = it["weights"]
            else:
                times[b, :n] = torch.from_numpy(it["times"].astype(np.float32))
                vals[b, :n] = torch.from_numpy(it["vals"].astype(np.float32))
                src[b, :n] = torch.from_numpy(it["source_ids"].astype(np.int64))
                w[b, :n] = torch.from_numpy(it["weights"].astype(np.float32))
            mask[b, :n] = True
        qt[b] = it["q_times"] if isinstance(it["q_times"], torch.Tensor) else torch.from_numpy(it["q_times"].astype(np.float32))
        qy[b] = it["q_targets"] if isinstance(it["q_targets"], torch.Tensor) else torch.from_numpy(it["q_targets"].astype(np.float32))

    out = {
        "times": times,
        "vals": vals,
        "source_ids": src,
        "weights": w,
        "valid_mask": mask,
        "q_times": qt,
        "q_targets": qy,
    }

    if "pair_times" in items[0]:
        max_n2 = max(len(it["pair_times"]) for it in items)
        alloc_n2 = max(max_n2, 1)
        pt = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pv = torch.zeros((bsz, alloc_n2, 4), dtype=torch.float32)
        ps = torch.zeros((bsz, alloc_n2), dtype=torch.long)
        pw = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pm = torch.zeros((bsz, alloc_n2), dtype=torch.bool)
        for b, it in enumerate(items):
            n2 = len(it["pair_times"])
            if n2 > 0:
                if isinstance(it["pair_times"], torch.Tensor):
                    pt[b, :n2] = it["pair_times"]
                    pv[b, :n2] = it["pair_vals"]
                    ps[b, :n2] = it["pair_source_ids"]
                    pw[b, :n2] = it["pair_weights"]
                else:
                    pt[b, :n2] = torch.from_numpy(it["pair_times"].astype(np.float32))
                    pv[b, :n2] = torch.from_numpy(it["pair_vals"].astype(np.float32))
                    ps[b, :n2] = torch.from_numpy(it["pair_source_ids"].astype(np.int64))
                    pw[b, :n2] = torch.from_numpy(it["pair_weights"].astype(np.float32))
                pm[b, :n2] = True
        out.update(
            {
                "pair_times": pt,
                "pair_vals": pv,
                "pair_source_ids": ps,
                "pair_weights": pw,
                "pair_valid_mask": pm,
            }
        )

    return out
