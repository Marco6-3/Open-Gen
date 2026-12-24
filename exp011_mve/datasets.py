"""Deterministic synthetic data generators for MVE-1, MVE-2, and MVE-6.

Strictly follows OPEN_GEN_RESEARCH_REPORT.md Chapter 7:
  - MVE-1: Analytical damped coupled harmonic oscillator (eigenfrequencies 0.2, 0.7, 1.8 Hz,
           4D observation projection), Uniform / Poisson / exact Ogata-thinning Hawkes.
  - MVE-2: Forced Duffing oscillator (RK45 high-precision), M in {2,4,8,16} sources,
           redundancy ratio rho in {0.50, 0.80, 0.95, 0.99}, plus weak-trend stress test.
  - MVE-6: Composite Async-4 Probe (4-channel nonlinear coupled oscillator with high-freq
           redundancy + LogNormal arrival latency + paired views for SIRA).
All timestamps are generated in float64 and cast to float32 only after delta/measure computation.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from scipy.integrate import solve_ivp
from torch.utils.data import Dataset

# ---------------------------------------------------------------------------
# Point-process samplers (exact float64)
# ---------------------------------------------------------------------------

def sample_uniform_times(rng: np.random.Generator, t_end: float, rate_hz: float, max_len: int) -> np.ndarray:
    n = max(2, min(int(round(t_end * rate_hz)), max_len))
    return np.linspace(0.0, t_end, n, dtype=np.float64)


def sample_poisson_times(rng: np.random.Generator, t_end: float, rate_hz: float, max_len: int) -> np.ndarray:
    n_expected = max(2, int(rng.poisson(t_end * rate_hz)))
    n = min(n_expected, max_len)
    times = np.sort(rng.uniform(0.0, t_end, size=n)).astype(np.float64)
    return times


def sample_hawkes_times(
    rng: np.random.Generator,
    t_end: float,
    mean_rate_hz: float,
    eta: float,
    beta: float = 5.0,
    max_len: int = 512,
) -> np.ndarray:
    """Exact Ogata thinning simulator for exponential Hawkes process.

    lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta * (t - t_i))
    with alpha = eta * beta and mu = mean_rate_hz * (1 - eta),
    so long-run stationary mean rate equals mean_rate_hz regardless of eta in [0, 0.95).
    """
    if eta <= 1e-6:
        return sample_poisson_times(rng, t_end, mean_rate_hz, max_len)
    alpha = eta * beta
    mu = mean_rate_hz * (1.0 - eta)
    events: list[float] = []
    t = 0.0
    # Running excitation sum R = sum exp(-beta * (t - t_i))
    exc = 0.0
    while t < t_end and len(events) < max_len:
        lam_bar = mu + alpha * exc
        if lam_bar <= 1e-9:
            break
        u = rng.uniform()
        dt = -math.log(max(u, 1e-12)) / lam_bar
        t += dt
        if t >= t_end:
            break
        exc *= math.exp(-beta * dt)
        lam_t = mu + alpha * exc
        if rng.uniform() * lam_bar <= lam_t:
            events.append(t)
            exc += 1.0
    if len(events) < 2:
        return sample_poisson_times(rng, t_end, mean_rate_hz, max_len)
    return np.asarray(events, dtype=np.float64)


def compute_local_measure_dt(times: np.ndarray, source_ids: np.ndarray, t_end: float) -> np.ndarray:
    """Compute per-source trapezoidal local time measure w_j = dt_j^(m) in float64.

    For each source m with sorted timestamps t_0 < t_1 < ... < t_{k-1}:
      w_0     = 0.5 * (t_1 - t_0) + 0.5 * t_0
      w_j     = 0.5 * (t_{j+1} - t_{j-1})
      w_{k-1} = 0.5 * (t_{k-1} - t_{k-2}) + 0.5 * max(t_end - t_{k-1}, 0)
    For single-event source: w_0 = t_end.
    Total measure per active source sums to ~t_end, canceling sampling-density bias.
    """
    n = len(times)
    w = np.zeros(n, dtype=np.float64)
    for m in np.unique(source_ids):
        idx = np.where(source_ids == m)[0]
        if len(idx) == 1:
            w[idx[0]] = max(t_end, 1e-3)
            continue
        tm = times[idx]
        order = np.argsort(tm)
        idx_s = idx[order]
        tm_s = tm[order]
        wm = np.empty_like(tm_s)
        wm[0] = 0.5 * (tm_s[1] - tm_s[0]) + 0.5 * max(tm_s[0], 0.0)
        if len(tm_s) > 2:
            wm[1:-1] = 0.5 * (tm_s[2:] - tm_s[:-2])
        wm[-1] = 0.5 * (tm_s[-1] - tm_s[-2]) + 0.5 * max(t_end - tm_s[-1], 0.0)
        w[idx_s] = np.maximum(wm, 1e-5)
    return w


# ---------------------------------------------------------------------------
# MVE-1: Analytical Damped Coupled Harmonic Oscillator (0.2, 0.7, 1.8 Hz)
# ---------------------------------------------------------------------------

def _build_mve1_system() -> tuple[np.ndarray, np.ndarray]:
    """Build 6D damped coupled harmonic oscillator (exact eigenfreqs 0.2, 0.7, 1.8 Hz)
    and fixed 4x6 orthogonal-like observation projection C so observed state is 4D.
    """
    freqs = np.array([0.2, 0.7, 1.8], dtype=np.float64)
    omegas = 2.0 * math.pi * freqs
    damp = np.array([0.04, 0.06, 0.08], dtype=np.float64)

    # Diagonal modal matrix then orthogonal coupling rotation Q
    a_modal = np.zeros((6, 6), dtype=np.float64)
    for k in range(3):
        a_modal[2 * k, 2 * k + 1] = 1.0
        a_modal[2 * k + 1, 2 * k] = -(omegas[k] ** 2)
        a_modal[2 * k + 1, 2 * k + 1] = -2.0 * damp[k] * omegas[k]

    rng_fixed = np.random.default_rng(20261224)
    q_mat, _ = np.linalg.qr(rng_fixed.standard_normal((6, 6)))
    a_sys = q_mat @ a_modal @ q_mat.T
    # 4D observation matrix preserving all 3 modes
    c_obs = q_mat[:4, :]
    return a_sys, c_obs


_MVE1_A, _MVE1_C = _build_mve1_system()


def eval_mve1_trajectory(z0: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Exact analytical evaluation of MVE-1 trajectory at arbitrary times via expm."""
    # Eigendecomposition of _MVE1_A for vectorized exact evaluation
    eigvals, eigvecs = np.linalg.eig(_MVE1_A)
    coeffs = np.linalg.solve(eigvecs, z0)
    # exp(eigvals * t): [N, 6]
    phases = np.exp(np.outer(times, eigvals))
    z_t = (phases * coeffs[None, :]) @ eigvecs.T
    y_t = np.real(z_t @ _MVE1_C.T)
    return y_t.astype(np.float64)


class MVE1Dataset(Dataset):
    """Dataset for MVE-1 (Sampling Rate OOD & Sampling Invariance Probe)."""

    def __init__(
        self,
        n_samples: int,
        seed: int,
        mode: str = "train_nominal",  # train_nominal | train_multirate | test_freq | test_hawkes | test_uniform
        rate_hz: float = 10.0,
        hawkes_eta: float = 0.0,
        t_obs_end: float = 10.0,
        t_query_end: float = 11.0,
        n_queries: int = 16,
        max_len: int = 512,
        paired_view: bool = False,
        pair_rate_hz: float = 25.0,
        pair_hawkes_eta: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_samples = n_samples
        self.max_len = max_len
        self.t_obs_end = t_obs_end
        self.paired_view = paired_view
        rng = np.random.default_rng(seed)

        # Precompute eigendecomposition once for fast vectorized exact generation
        eigvals, eigvecs = np.linalg.eig(_MVE1_A)
        eigvecs_inv = np.linalg.inv(eigvecs)

        self.z0 = rng.standard_normal((n_samples, 6)).astype(np.float64)
        self.obs_times: list[np.ndarray] = []
        self.obs_vals: list[np.ndarray] = []
        self.obs_w: list[np.ndarray] = []

        self.pair_times: list[np.ndarray] = []
        self.pair_vals: list[np.ndarray] = []
        self.pair_w: list[np.ndarray] = []

        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, 4), dtype=np.float64)

        train_rates = [2.0, 5.0, 10.0]
        multirate_rates = [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]

        for i in range(n_samples):
            coeffs = eigvecs_inv @ self.z0[i]

            def _eval(ts: np.ndarray) -> np.ndarray:
                ph = np.exp(np.outer(ts, eigvals))
                zt = (ph * coeffs[None, :]) @ eigvecs.T
                return np.real(zt @ _MVE1_C.T)

            if mode == "train_nominal":
                r = float(train_rates[i % len(train_rates)])
                ts = sample_poisson_times(rng, t_obs_end, r, max_len)
            elif mode == "train_multirate":
                r = float(rng.choice(multirate_rates))
                eta = float(rng.choice([0.0, 0.0, 0.5, 0.85]))
                ts = sample_hawkes_times(rng, t_obs_end, r, eta=eta, max_len=max_len)
            elif mode == "test_uniform":
                ts = sample_uniform_times(rng, t_obs_end, rate_hz, max_len)
            elif mode == "test_hawkes":
                ts = sample_hawkes_times(rng, t_obs_end, rate_hz, eta=hawkes_eta, max_len=max_len)
            else:  # test_freq
                ts = sample_poisson_times(rng, t_obs_end, rate_hz, max_len)

            src = np.zeros(len(ts), dtype=np.int64)
            self.obs_times.append(ts)
            self.obs_vals.append(_eval(ts))
            self.obs_w.append(compute_local_measure_dt(ts, src, t_obs_end))

            if paired_view:
                if pair_hawkes_eta > 0.0:
                    ts2 = sample_hawkes_times(rng, t_obs_end, pair_rate_hz, eta=pair_hawkes_eta, max_len=max_len)
                else:
                    ts2 = sample_poisson_times(rng, t_obs_end, pair_rate_hz, max_len)
                src2 = np.zeros(len(ts2), dtype=np.int64)
                self.pair_times.append(ts2)
                self.pair_vals.append(_eval(ts2))
                self.pair_w.append(compute_local_measure_dt(ts2, src2, t_obs_end))

            # Half interpolation in [0.5, 10.0], half short extrapolation in [10.0, 11.0]
            n_interp = n_queries // 2
            n_extrap = n_queries - n_interp
            tq = np.concatenate([
                np.sort(rng.uniform(0.5, t_obs_end, size=n_interp)),
                np.sort(rng.uniform(t_obs_end, t_query_end, size=n_extrap)),
            ])
            self.q_times[i] = tq
            self.q_targets[i] = _eval(tq)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {
            "times": self.obs_times[idx],
            "vals": self.obs_vals[idx],
            "source_ids": np.zeros(len(self.obs_times[idx]), dtype=np.int64),
            "weights": self.obs_w[idx],
            "q_times": self.q_times[idx],
            "q_targets": self.q_targets[idx],
        }
        if self.paired_view:
            item["pair_times"] = self.pair_times[idx]
            item["pair_vals"] = self.pair_vals[idx]
            item["pair_source_ids"] = np.zeros(len(self.pair_times[idx]), dtype=np.int64)
            item["pair_weights"] = self.pair_w[idx]
        return item


# ---------------------------------------------------------------------------
# MVE-2: Forced Duffing Oscillator + Multi-Source Density Bias
# ---------------------------------------------------------------------------

def _simulate_duffing_batch(
    rng: np.random.Generator,
    n_samples: int,
    t_end: float = 11.0,
    dt_grid: float = 0.01,
    weak_trend: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate forced Duffing oscillator on fine grid (100 Hz) for exact interpolation.

    x'' + delta*x' + alpha*x + beta*x^3 = u(t)
    Returns (t_grid [T], states [N, T, 2], forcing [N, T]).
    """
    t_grid = np.arange(0.0, t_end + 1e-9, dt_grid, dtype=np.float64)
    n_t = len(t_grid)
    states = np.zeros((n_samples, n_t, 2), dtype=np.float64)
    forcings = np.zeros((n_samples, n_t), dtype=np.float64)

    delta, alpha, beta = 0.25, 1.0, 0.5

    for i in range(n_samples):
        # 2-4 sparse pulse/step forcing events in [0, 10]
        n_pulses = int(rng.integers(2, 5))
        p_times = np.sort(rng.uniform(0.5, 9.5, size=n_pulses))
        p_amps = rng.uniform(-2.5, 2.5, size=n_pulses)
        p_widths = rng.uniform(0.4, 1.2, size=n_pulses)
        # Optional slow weak trend stress test (20% amplitude slow ramp)
        trend_slope = float(rng.uniform(-0.18, 0.18)) if weak_trend else 0.0

        def u_fn(t: float) -> float:
            val = trend_slope * (t / 10.0)
            for pt, pa, pw in zip(p_times, p_amps, p_widths):
                if pt <= t <= pt + pw:
                    val += pa
            return val

        y0 = rng.uniform(-0.8, 0.8, size=2)

        def rhs(t: float, y: np.ndarray) -> list[float]:
            return [y[1], -delta * y[1] - alpha * y[0] - beta * (y[0] ** 3) + u_fn(t)]

        sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8)
        states[i] = sol.y.T
        forcings[i] = np.array([u_fn(float(t)) for t in t_grid], dtype=np.float64)

    return t_grid, states, forcings


class MVE2Dataset(Dataset):
    """Dataset for MVE-2 (Sampling Density Bias & Multi-Source Redundancy Probe)."""

    def __init__(
        self,
        n_samples: int,
        seed: int,
        num_sources: int = 8,
        redundancy_rho: float = 0.90,
        weak_trend: bool = False,
        t_obs_end: float = 10.0,
        t_query_end: float = 11.0,
        n_queries: int = 8,
        max_len: int = 1024,
        precomputed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.n_samples = n_samples
        self.num_sources = num_sources
        self.redundancy_rho = redundancy_rho
        self.max_len = max_len
        rng = np.random.default_rng(seed)

        if precomputed is None:
            t_grid, states, forcings = _simulate_duffing_batch(
                rng, n_samples, t_end=t_query_end, dt_grid=0.01, weak_trend=weak_trend
            )
        else:
            t_grid, states, forcings = precomputed
            n_samples = states.shape[0]
            self.n_samples = n_samples

        self.obs_times: list[np.ndarray] = []
        self.obs_vals: list[np.ndarray] = []
        self.obs_src: list[np.ndarray] = []
        self.obs_w: list[np.ndarray] = []
        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, 2), dtype=np.float64)

        crit_rate = 0.5  # 0.5 Hz -> ~5 critical tokens in [0, 10s]
        n_red_sources = max(1, num_sources - 1)
        # Solve N_red / (N_crit + N_red) = rho -> total_red_rate = crit_rate * rho / (1 - rho)
        total_red_rate = crit_rate * redundancy_rho / max(1.0 - redundancy_rho, 1e-3)
        per_red_rate = min(total_red_rate / n_red_sources, (max_len - 12) / (t_obs_end * n_red_sources))

        for i in range(n_samples):
            ts_list: list[np.ndarray] = []
            vs_list: list[np.ndarray] = []
            src_list: list[np.ndarray] = []

            # Critical source m = 0 (carries true [x, v, u(t)] at 0.5 Hz)
            tc = sample_poisson_times(rng, t_obs_end, crit_rate, max_len=20)
            xc = np.interp(tc, t_grid, states[i, :, 0])
            vc = np.interp(tc, t_grid, states[i, :, 1])
            uc = np.interp(tc, t_grid, forcings[i])
            ts_list.append(tc)
            vs_list.append(np.stack([xc, vc, uc], axis=-1))
            src_list.append(np.zeros(len(tc), dtype=np.int64))

            # Redundant noisy sources m = 1..M-1
            for m in range(1, num_sources):
                tm = sample_poisson_times(rng, t_obs_end, per_red_rate, max_len=max(2, int(max_len // n_red_sources)))
                xm = np.interp(tm, t_grid, states[i, :, 0])
                drift_freq = rng.uniform(0.3, 2.0)
                drift_phase = rng.uniform(0.0, 2.0 * math.pi)
                eta_m = 0.6 * np.sin(2.0 * math.pi * drift_freq * tm + drift_phase)
                eps1 = rng.normal(0.0, 0.35, size=len(tm))
                eps2 = rng.normal(0.0, 0.35, size=len(tm))
                eps3 = rng.normal(0.0, 0.35, size=len(tm))
                ym = np.stack([0.1 * xm + eta_m + eps1, eta_m + eps2, eps3], axis=-1)
                ts_list.append(tm)
                vs_list.append(ym)
                src_list.append(np.full(len(tm), m, dtype=np.int64))

            all_t = np.concatenate(ts_list)
            all_v = np.concatenate(vs_list, axis=0)
            all_s = np.concatenate(src_list)
            order = np.argsort(all_t)
            if len(order) > max_len:
                # Always keep critical source tokens + uniform subsample of redundant tokens
                crit_idx = order[all_s[order] == 0]
                red_idx = order[all_s[order] > 0]
                keep_red = rng.choice(red_idx, size=max(1, max_len - len(crit_idx)), replace=False)
                order = np.sort(np.concatenate([crit_idx, keep_red]))

            t_s = all_t[order]
            v_s = all_v[order]
            s_s = all_s[order]
            w_s = compute_local_measure_dt(t_s, s_s, t_obs_end)

            self.obs_times.append(t_s)
            self.obs_vals.append(v_s)
            self.obs_src.append(s_s)
            self.obs_w.append(w_s)

            tq = np.sort(rng.uniform(t_obs_end, t_query_end, size=n_queries))
            self.q_times[i] = tq
            self.q_targets[i, :, 0] = np.interp(tq, t_grid, states[i, :, 0])
            self.q_targets[i, :, 1] = np.interp(tq, t_grid, states[i, :, 1])

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "times": self.obs_times[idx],
            "vals": self.obs_vals[idx],
            "source_ids": self.obs_src[idx],
            "weights": self.obs_w[idx],
            "q_times": self.q_times[idx],
            "q_targets": self.q_targets[idx],
        }


# ---------------------------------------------------------------------------
# MVE-6: Composite Async-4 Probe (Multi-rate + Redundancy + LogNormal Latency)
# ---------------------------------------------------------------------------

def _simulate_async4_batch(
    rng: np.random.Generator,
    n_samples: int,
    t_end: float = 11.0,
    dt_grid: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """4-channel nonlinear coupled Duffing oscillators (8D phase space -> 4D positions)."""
    t_grid = np.arange(0.0, t_end + 1e-9, dt_grid, dtype=np.float64)
    n_t = len(t_grid)
    pos = np.zeros((n_samples, n_t, 4), dtype=np.float64)

    omega = np.array([1.2, 2.1, 3.3, 4.5], dtype=np.float64)
    damp = 0.12
    k_couple = 0.35
    beta = 0.25

    for i in range(n_samples):
        y0 = rng.uniform(-1.0, 1.0, size=8)

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            q = y[:4]
            p = y[4:]
            dq = p
            dp = np.empty(4, dtype=np.float64)
            for c in range(4):
                left = q[(c - 1) % 4]
                right = q[(c + 1) % 4]
                dp[c] = (
                    -(omega[c] ** 2) * q[c]
                    - damp * p[c]
                    - beta * (q[c] ** 3)
                    + k_couple * (left + right - 2.0 * q[c])
                )
            return np.concatenate([dq, dp])

        sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8)
        pos[i] = sol.y[:4].T
    return t_grid, pos


class MVE6Dataset(Dataset):
    """Dataset for MVE-6 (4x4 Architecture x Training Strategy Factorial Ablation)."""

    def __init__(
        self,
        n_samples: int,
        seed: int,
        regime: str = "nominal",  # nominal | multirate_aug | ood_test
        t_obs_end: float = 10.0,
        t_query_end: float = 11.0,
        n_queries: int = 12,
        max_len: int = 512,
        paired_view: bool = False,
        precomputed: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.n_samples = n_samples
        self.paired_view = paired_view
        self.max_len = max_len
        rng = np.random.default_rng(seed)

        if precomputed is None:
            t_grid, pos = _simulate_async4_batch(rng, n_samples, t_end=t_query_end, dt_grid=0.01)
        else:
            t_grid, pos = precomputed
            n_samples = pos.shape[0]
            self.n_samples = n_samples

        self.obs_times: list[np.ndarray] = []
        self.obs_vals: list[np.ndarray] = []
        self.obs_src: list[np.ndarray] = []
        self.obs_w: list[np.ndarray] = []

        self.pair_times: list[np.ndarray] = []
        self.pair_vals: list[np.ndarray] = []
        self.pair_src: list[np.ndarray] = []
        self.pair_w: list[np.ndarray] = []

        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, 4), dtype=np.float64)

        def _sample_view(traj: np.ndarray, reg: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            ts_l, vs_l, sc_l = [], [], []
            if reg == "nominal":
                rates = [2.0, 2.0, 6.0, 6.0]
                eta = 0.0
                lat_scale = 0.03
            elif reg == "multirate_aug":
                rates = [
                    float(rng.uniform(0.8, 5.0)),
                    float(rng.uniform(0.8, 5.0)),
                    float(rng.uniform(4.0, 25.0)),
                    float(rng.uniform(4.0, 25.0)),
                ]
                eta = float(rng.choice([0.0, 0.5, 0.8]))
                lat_scale = float(rng.uniform(0.02, 0.20))
            else:  # ood_test: strong rate imbalance + Hawkes + heavy latency
                rates = [1.0, 1.5, 18.0, 24.0]
                eta = 0.80
                lat_scale = 0.18

            for m in range(4):
                tm = sample_hawkes_times(rng, t_obs_end, rates[m], eta=eta, max_len=max_len // 4)
                # Causal arrival latency filter: only keep events arrived by t_obs_end
                lat = rng.lognormal(mean=math.log(lat_scale), sigma=0.5, size=len(tm))
                t_arr = tm + lat
                keep = t_arr <= t_obs_end
                if keep.sum() < 2:
                    keep[: min(2, len(keep))] = True
                tm = tm[keep]
                val_m = np.interp(tm, t_grid, traj[:, m])
                # Encode channel value in 4D sparse slot + scalar value
                v_feat = np.zeros((len(tm), 4), dtype=np.float64)
                v_feat[:, m] = val_m
                ts_l.append(tm)
                vs_l.append(v_feat)
                sc_l.append(np.full(len(tm), m, dtype=np.int64))

            all_t = np.concatenate(ts_l)
            all_v = np.concatenate(vs_l, axis=0)
            all_s = np.concatenate(sc_l)
            order = np.argsort(all_t)
            if len(order) > max_len:
                order = order[np.linspace(0, len(order) - 1, max_len, dtype=np.int64)]
            t_s, v_s, s_s = all_t[order], all_v[order], all_s[order]
            w_s = compute_local_measure_dt(t_s, s_s, t_obs_end)
            return t_s, v_s, s_s, w_s

        for i in range(n_samples):
            t1, v1, s1, w1 = _sample_view(pos[i], regime)
            self.obs_times.append(t1)
            self.obs_vals.append(v1)
            self.obs_src.append(s1)
            self.obs_w.append(w1)

            if paired_view:
                t2, v2, s2, w2 = _sample_view(pos[i], "multirate_aug")
                self.pair_times.append(t2)
                self.pair_vals.append(v2)
                self.pair_src.append(s2)
                self.pair_w.append(w2)

            n_interp = n_queries // 2
            n_extrap = n_queries - n_interp
            tq = np.concatenate([
                np.sort(rng.uniform(1.0, t_obs_end, size=n_interp)),
                np.sort(rng.uniform(t_obs_end, t_query_end, size=n_extrap)),
            ])
            self.q_times[i] = tq
            for c in range(4):
                self.q_targets[i, :, c] = np.interp(tq, t_grid, pos[i, :, c])

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {
            "times": self.obs_times[idx],
            "vals": self.obs_vals[idx],
            "source_ids": self.obs_src[idx],
            "weights": self.obs_w[idx],
            "q_times": self.q_times[idx],
            "q_targets": self.q_targets[idx],
        }
        if self.paired_view:
            item["pair_times"] = self.pair_times[idx]
            item["pair_vals"] = self.pair_vals[idx]
            item["pair_source_ids"] = self.pair_src[idx]
            item["pair_weights"] = self.pair_w[idx]
        return item


# ---------------------------------------------------------------------------
# Collate function (strict FP32 for timestamps & weights)
# ---------------------------------------------------------------------------

def collate_async_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad variable-length async observation sequences into a batched dict."""
    bsz = len(items)
    max_n = max(len(it["times"]) for it in items)
    d_in = items[0]["vals"].shape[-1]
    n_q = len(items[0]["q_times"])
    d_out = items[0]["q_targets"].shape[-1]

    times = torch.zeros((bsz, max_n), dtype=torch.float32)
    vals = torch.zeros((bsz, max_n, d_in), dtype=torch.float32)
    source_ids = torch.zeros((bsz, max_n), dtype=torch.long)
    weights = torch.zeros((bsz, max_n), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    q_times = torch.zeros((bsz, n_q), dtype=torch.float32)
    q_targets = torch.zeros((bsz, n_q, d_out), dtype=torch.float32)

    for b, it in enumerate(items):
        n = len(it["times"])
        times[b, :n] = torch.from_numpy(it["times"].astype(np.float32))
        vals[b, :n] = torch.from_numpy(it["vals"].astype(np.float32))
        source_ids[b, :n] = torch.from_numpy(it["source_ids"].astype(np.int64))
        weights[b, :n] = torch.from_numpy(it["weights"].astype(np.float32))
        valid_mask[b, :n] = True
        q_times[b] = torch.from_numpy(it["q_times"].astype(np.float32))
        q_targets[b] = torch.from_numpy(it["q_targets"].astype(np.float32))

    out = {
        "times": times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
        "q_targets": q_targets,
    }

    if "pair_times" in items[0]:
        max_n2 = max(len(it["pair_times"]) for it in items)
        p_times = torch.zeros((bsz, max_n2), dtype=torch.float32)
        p_vals = torch.zeros((bsz, max_n2, d_in), dtype=torch.float32)
        p_src = torch.zeros((bsz, max_n2), dtype=torch.long)
        p_w = torch.zeros((bsz, max_n2), dtype=torch.float32)
        p_mask = torch.zeros((bsz, max_n2), dtype=torch.bool)
        for b, it in enumerate(items):
            n2 = len(it["pair_times"])
            p_times[b, :n2] = torch.from_numpy(it["pair_times"].astype(np.float32))
            p_vals[b, :n2] = torch.from_numpy(it["pair_vals"].astype(np.float32))
            p_src[b, :n2] = torch.from_numpy(it["pair_source_ids"].astype(np.int64))
            p_w[b, :n2] = torch.from_numpy(it["pair_weights"].astype(np.float32))
            p_mask[b, :n2] = True
        out.update({
            "pair_times": p_times,
            "pair_vals": p_vals,
            "pair_source_ids": p_src,
            "pair_weights": p_w,
            "pair_valid_mask": p_mask,
        })

    return out
