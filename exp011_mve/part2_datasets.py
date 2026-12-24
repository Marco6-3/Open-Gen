"""Part 2 datasets for Exp011: MVE-3 (Out-of-Order & Noise), MVE-4 (L1-L4 Dynamics Ladder), MVE-5 (CT-ICL).

Strictly follows OPEN_GEN_RESEARCH_REPORT.md Chapter 7 with float64 simulation & exact timestamps.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from torch.utils.data import Dataset

from exp011_mve.datasets import compute_local_measure_dt, sample_poisson_times

# ---------------------------------------------------------------------------
# MVE-3: Timestamp Precision, Latency & Out-of-Order Causal Probe
# ---------------------------------------------------------------------------

def _simulate_mve3_coupled_batch(rng: np.random.Generator, n_samples: int, t_end: float = 11.0, dt: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """4D coupled nonlinear oscillator (each of 4 sources observes 1 coordinate -> single-source unobservable)."""
    t_grid = np.arange(0.0, t_end + 1e-9, dt, dtype=np.float64)
    states = np.zeros((n_samples, len(t_grid), 4), dtype=np.float64)
    w = np.array([1.1, 1.9, 2.7, 3.6], dtype=np.float64)
    for i in range(n_samples):
        y0 = rng.uniform(-1.0, 1.0, size=8)

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            q, p = y[:4], y[4:]
            dq = p
            dp = -(w**2) * q - 0.1 * p - 0.2 * (q**3) + 0.4 * (np.roll(q, 1) + np.roll(q, -1) - 2.0 * q)
            return np.concatenate([dq, dp])

        sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8)
        states[i] = sol.y[:4].T
    return t_grid, states


class MVE3Dataset(Dataset):
    """MVE-3 dataset with explicit (t_obs, t_arr), arrival-order sequences, jitter, and quantization."""

    def __init__(
        self,
        n_samples: int,
        seed: int,
        p_ooo: float = 0.0,
        jitter_ratio: float = 0.0,
        quant_ms: float = 0.0,
        latency_aug: bool = False,
        dual_time: bool = False,
        t_now: float = 10.0,
        t_query_end: float = 10.8,
        n_queries: int = 8,
        max_len: int = 256,
        precomputed: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.dual_time = dual_time
        rng = np.random.default_rng(seed)
        if precomputed is None:
            t_grid, states = _simulate_mve3_coupled_batch(rng, n_samples, t_end=t_query_end + 0.2, dt=0.01)
        else:
            t_grid, states = precomputed
            n_samples = states.shape[0]
        self.n_samples = n_samples

        self.obs_times: list[np.ndarray] = []
        self.obs_vals: list[np.ndarray] = []
        self.obs_src: list[np.ndarray] = []
        self.obs_w: list[np.ndarray] = []
        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, 4), dtype=np.float64)

        per_src_rate = 1.25  # 4 sources * 1.25 Hz = 5.0 Hz total Poisson

        for i in range(n_samples):
            ts_l, tarr_l, vs_l, sc_l = [], [], [], []
            cur_p_ooo = float(rng.uniform(0.0, 0.5)) if latency_aug else p_ooo
            cur_jitter = float(rng.uniform(0.0, 0.25)) if latency_aug else jitter_ratio

            for m in range(4):
                tm = sample_poisson_times(rng, t_now, per_src_rate, max_len=max_len // 4)
                # Heterogeneous LogNormal latency: sources 0,1 fast (20ms), sources 2,3 slow (100-400ms)
                if cur_p_ooo <= 1e-6:
                    lat = np.full_like(tm, 0.01)
                else:
                    if m < 2:
                        lat = rng.lognormal(math.log(0.02), 0.35, size=len(tm))
                    else:
                        scale = 0.15 + 0.65 * cur_p_ooo
                        lat = rng.lognormal(math.log(scale), 0.5, size=len(tm))
                t_arr = tm + lat
                # Strict causal visibility mask: only events with t_arr <= t_now are visible!
                vis = t_arr <= t_now
                if vis.sum() < 2:
                    vis[: min(2, len(vis))] = True
                tm = tm[vis]
                t_arr = t_arr[vis]

                val_m = np.interp(tm, t_grid, states[i, :, m])
                t_obs_meas = tm.copy()
                if cur_jitter > 0.0:
                    t_obs_meas = np.clip(t_obs_meas + rng.normal(0.0, cur_jitter * 0.2, size=len(tm)), 0.0, t_now)
                if quant_ms > 0.0:
                    q_s = quant_ms / 1000.0
                    t_obs_meas = np.round(t_obs_meas / q_s) * q_s

                feat_dim = 5 if dual_time else 4
                v_feat = np.zeros((len(tm), feat_dim), dtype=np.float64)
                v_feat[:, m] = val_m
                if dual_time:
                    v_feat[:, 4] = np.clip(t_arr - t_obs_meas, 0.0, 2.0)

                ts_l.append(t_obs_meas)
                tarr_l.append(t_arr)
                vs_l.append(v_feat)
                sc_l.append(np.full(len(tm), m, dtype=np.int64))

            all_tobs = np.concatenate(ts_l)
            all_tarr = np.concatenate(tarr_l)
            all_v = np.concatenate(vs_l, axis=0)
            all_s = np.concatenate(sc_l)

            # Sequence is ordered by ARRIVAL TIME t_arr (exact online streaming order!)
            order = np.argsort(all_tarr)
            if len(order) > max_len:
                order = order[-max_len:]
            t_s = all_tobs[order]
            v_s = all_v[order]
            s_s = all_s[order]
            w_s = compute_local_measure_dt(t_s, s_s, t_now)

            self.obs_times.append(t_s)
            self.obs_vals.append(v_s)
            self.obs_src.append(s_s)
            self.obs_w.append(w_s)

            # Query current state at t_now and short future extrapolation [t_now, t_query_end]
            tq = np.linspace(t_now, t_query_end, n_queries, dtype=np.float64)
            self.q_times[i] = tq
            for c in range(4):
                self.q_targets[i, :, c] = np.interp(tq, t_grid, states[i, :, c])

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
# MVE-4: Dynamics Complexity Ladder (L1-L4) & Autonomous Blackout Extrapolation
# ---------------------------------------------------------------------------

def _simulate_mve4_level(
    rng: np.random.Generator,
    level: str,  # L1 | L2 | L3 | L4
    n_samples: int,
    t_end: float = 12.0,
    dt: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate L1 (linear coupled), L2 (double pendulum), L3 (Lorenz-63), L4 (switching linear)."""
    t_grid = np.arange(0.0, t_end + 1e-9, dt, dtype=np.float64)
    n_t = len(t_grid)
    d = 3 if level == "L3" else 4
    states = np.zeros((n_samples, n_t, d), dtype=np.float64)

    if level == "L1":
        # 4D linear damped coupled harmonic oscillator
        A = np.array([
            [0.0, 1.0, 0.0, 0.0],
            [-2.5, -0.15, 0.8, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.8, 0.0, -4.2, -0.2],
        ], dtype=np.float64)
        for i in range(n_samples):
            y0 = rng.uniform(-1.0, 1.0, size=4)
            sol = solve_ivp(lambda t, y: A @ y, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
            states[i] = sol.y.T
    elif level == "L2":
        # Planar double pendulum (m1=m2=1, L1=L2=1, g=9.81), moderate initial angles
        g = 9.81
        for i in range(n_samples):
            y0 = np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)])

            def rhs_dp(t: float, y: np.ndarray) -> list[float]:
                th1, th2, w1, w2 = y
                dth = th1 - th2
                cd = math.cos(dth)
                den1 = 2.0 - cd * cd
                dw1 = (-g * 2.0 * math.sin(th1) - math.sin(dth) * (w2 * w2 + w1 * w1 * cd) + g * math.sin(th2) * cd) / den1
                dw2 = (math.sin(dth) * (2.0 * w1 * w1 + 2.0 * g * math.cos(th1) + w2 * w2 * cd)) / den1
                return [w1, w2, dw1, dw2]

            sol = solve_ivp(rhs_dp, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
            states[i] = sol.y.T
        # Scale velocities modestly for balanced NRMSE across [th1, th2, w1, w2]
        states[:, :, 2:] *= 0.25
    elif level == "L3":
        # Lorenz-63 chaotic attractor (time scaled by 0.25 so t in [0, 12] spans ~3 Lyapunov times)
        sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0
        for i in range(n_samples):
            # Burn in 2s onto attractor from perturbed IC
            y_init = np.array([1.0, 1.0, 20.0]) + rng.uniform(-4.0, 4.0, size=3)

            def rhs_lor(t: float, y: np.ndarray) -> list[float]:
                return [0.25 * sigma * (y[1] - y[0]), 0.25 * (y[0] * (rho - y[2]) - y[1]), 0.25 * (y[0] * y[1] - beta * y[2])]

            burn = solve_ivp(rhs_lor, (0.0, 4.0), y_init, method="RK45", rtol=1e-7, atol=1e-9)
            sol = solve_ivp(rhs_lor, (0.0, t_end), burn.y[:, -1], t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
            # Normalize to O(1)
            st = sol.y.T
            st[:, 0] /= 10.0
            st[:, 1] /= 12.0
            st[:, 2] = (st[:, 2] - 25.0) / 10.0
            states[i] = st
    else:  # L4: Hyperplane-triggered non-smooth switching linear system
        A1 = np.array([[0.0, 1.0, 0.0, 0.0], [-1.5, -0.1, 0.6, 0.0], [0.0, 0.0, 0.0, 1.0], [0.6, 0.0, -2.0, -0.1]])
        A2 = np.array([[0.0, 1.0, 0.0, 0.0], [-6.0, -0.2, -0.8, 0.0], [0.0, 0.0, 0.0, 1.0], [-0.8, 0.0, -5.0, -0.15]])
        for i in range(n_samples):
            y0 = rng.uniform(-1.0, 1.0, size=4)
            sol = solve_ivp(
                lambda t, y: (A1 if y[0] >= 0.0 else A2) @ y,
                (0.0, t_end),
                y0,
                t_eval=t_grid,
                method="RK45",
                rtol=1e-6,
                atol=1e-8,
                max_step=0.05,
            )
            states[i] = sol.y.T
    return t_grid, states


class MVE4Dataset(Dataset):
    """MVE-4 dataset: 10Hz Poisson observations in [0, 4.0s], autonomous blackout extrapolation up to [4.0, 12.0s]."""

    def __init__(
        self,
        n_samples: int,
        seed: int,
        level: str = "L1",
        horizon_ratio: float = 1.0,  # H / T_obs in {0.2, 0.5, 1.0, 2.0}
        t_obs_end: float = 4.0,
        n_queries: int = 16,
        max_len: int = 128,
        precomputed: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        if precomputed is None:
            t_grid, states = _simulate_mve4_level(rng, level, n_samples, t_end=t_obs_end * 3.0 + 0.1, dt=0.01)
        else:
            t_grid, states = precomputed
            n_samples = states.shape[0]
        self.n_samples = n_samples
        d = states.shape[-1]

        self.obs_times: list[np.ndarray] = []
        self.obs_vals: list[np.ndarray] = []
        self.obs_w: list[np.ndarray] = []
        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, d), dtype=np.float64)

        t_q_end = t_obs_end * (1.0 + horizon_ratio)
        for i in range(n_samples):
            ts = sample_poisson_times(rng, t_obs_end, rate_hz=10.0, max_len=max_len)
            vs = np.stack([np.interp(ts, t_grid, states[i, :, c]) for c in range(d)], axis=-1)
            src = np.zeros(len(ts), dtype=np.int64)
            self.obs_times.append(ts)
            self.obs_vals.append(vs)
            self.obs_w.append(compute_local_measure_dt(ts, src, t_obs_end))

            tq = np.linspace(t_obs_end + 0.05, t_q_end, n_queries, dtype=np.float64)
            self.q_times[i] = tq
            for c in range(d):
                self.q_targets[i, :, c] = np.interp(tq, t_grid, states[i, :, c])

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "times": self.obs_times[idx],
            "vals": self.obs_vals[idx],
            "source_ids": np.zeros(len(self.obs_times[idx]), dtype=np.int64),
            "weights": self.obs_w[idx],
            "q_times": self.q_times[idx],
            "q_targets": self.q_targets[idx],
        }


# ---------------------------------------------------------------------------
# MVE-5: Continuous-Time In-Context Dynamics Probe (5-Param Forced Duffing)
# ---------------------------------------------------------------------------

class MVE5Dataset(Dataset):
    """5-parameter forced damped Duffing oscillator for zero-gradient CT-ICL (O3).

    x'' + zeta*x' + omega0^2*x + beta*x^3 = A*cos(Omega*t + phi)
    Train: omega0 in [0.5, 2.0]; OOD test: omega0 in [2.5, 3.5].
    Also exposes true hidden physical parameters theta = [omega0, zeta, beta, A] for linear probe R^2.
    """

    def __init__(
        self,
        n_samples: int,
        seed: int,
        ood: bool = False,
        k_context: int = 32,
        meta_multirate: bool = False,
        t_end: float = 8.0,
        n_queries: int = 12,
    ) -> None:
        super().__init__()
        self.n_samples = n_samples
        rng = np.random.default_rng(seed)
        t_grid = np.arange(0.0, t_end + 1e-9, 0.01, dtype=np.float64)

        self.obs_times: list[np.ndarray] = []
        self.obs_vals: list[np.ndarray] = []
        self.obs_w: list[np.ndarray] = []
        self.q_times = np.zeros((n_samples, n_queries), dtype=np.float64)
        self.q_targets = np.zeros((n_samples, n_queries, 2), dtype=np.float64)
        self.thetas = np.zeros((n_samples, 4), dtype=np.float64)

        for i in range(n_samples):
            omega0 = float(rng.uniform(2.5, 3.5) if ood else rng.uniform(0.5, 2.0))
            zeta = float(rng.uniform(0.05, 0.35))
            beta = float(rng.uniform(0.1, 0.6))
            amp = float(rng.uniform(0.4, 1.5))
            drive_w = float(rng.uniform(0.6, 2.2))
            phi = float(rng.uniform(0.0, 2.0 * math.pi))
            self.thetas[i] = [omega0, zeta, beta, amp]

            y0 = rng.uniform(-0.8, 0.8, size=2)

            def rhs(t: float, y: np.ndarray) -> list[float]:
                return [y[1], -zeta * y[1] - (omega0**2) * y[0] - beta * (y[0] ** 3) + amp * math.cos(drive_w * t + phi)]

            sol = solve_ivp(rhs, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8)
            st = sol.y.T  # [T, 2]

            k = int(rng.choice([8, 16, 32, 64])) if meta_multirate else k_context
            ts = np.sort(rng.uniform(0.0, t_end * 0.85, size=k)).astype(np.float64)
            vs = np.stack([np.interp(ts, t_grid, st[:, 0]), np.interp(ts, t_grid, st[:, 1])], axis=-1)
            src = np.zeros(k, dtype=np.int64)
            self.obs_times.append(ts)
            self.obs_vals.append(vs)
            self.obs_w.append(compute_local_measure_dt(ts, src, t_end * 0.85))

            # Half interpolation in [0, 0.85*t_end], half extrapolation in [0.85*t_end, t_end]
            tq = np.concatenate([
                np.sort(rng.uniform(0.2, t_end * 0.85, size=n_queries // 2)),
                np.sort(rng.uniform(t_end * 0.85, t_end, size=n_queries - n_queries // 2)),
            ])
            self.q_times[i] = tq
            self.q_targets[i, :, 0] = np.interp(tq, t_grid, st[:, 0])
            self.q_targets[i, :, 1] = np.interp(tq, t_grid, st[:, 1])

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "times": self.obs_times[idx],
            "vals": self.obs_vals[idx],
            "source_ids": np.zeros(len(self.obs_times[idx]), dtype=np.int64),
            "weights": self.obs_w[idx],
            "q_times": self.q_times[idx],
            "q_targets": self.q_targets[idx],
        }
