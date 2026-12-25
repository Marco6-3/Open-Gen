"""Trajectory generation, on-demand disk caching, and optional dysts/tabular adapters for Data001 v1."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from data001 import DATA001_GENERATOR_VERSION
from data001.schema import GroundTruthTrajectory


def _canon_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def simulate_system_trajectory(
    trajectory_id: str,
    system_family: str,
    param_group_id: str,
    params: dict[str, float],
    seed: int,
    t_end: float = 10.0,
    dt_grid: float = 0.005,
) -> GroundTruthTrajectory:
    """Simulate continuous-time dynamical system in float64 (RK45, rtol=1e-7, atol=1e-9).

    Families:
      - `coupled_osc_4d`: 4-mode nonlinear coupled oscillator (4D observed positions; 8D internal state)
      - `forced_duffing_4d`: 2 coupled forced Duffing oscillators (4D `[x1, v1, x2, v2]`)
      - `lorenz63_4d`: Lorenz-63 chaotic system embedded with auxiliary damped readout channel (4D)
      - `rossler_4d`: Held-out Rössler chaotic oscillator + damped linear mode (4D, unseen system family)
    """
    rng = np.random.default_rng(seed)
    t_grid = np.arange(0.0, t_end + 1e-12, dt_grid, dtype=np.float64)

    if system_family == "coupled_osc_4d":
        w_scale = float(params.get("omega_scale", 1.0))
        k_c = float(params.get("coupling", 0.35))
        damp = float(params.get("damping", 0.12))
        w = np.array([1.1, 1.9, 2.7, 3.6], dtype=np.float64) * w_scale
        y0 = rng.uniform(-1.0, 1.0, size=8)

        def rhs_osc(_t: float, y: np.ndarray) -> np.ndarray:
            q, p = y[:4], y[4:]
            dp = -(w**2) * q - damp * p - 0.2 * (q**3) + k_c * (np.roll(q, 1) + np.roll(q, -1) - 2.0 * q)
            return np.concatenate([p, dp])

        sol = solve_ivp(rhs_osc, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
        states = sol.y[:4].T

    elif system_family == "forced_duffing_4d":
        omega0 = float(params.get("omega0", 1.4))
        zeta = float(params.get("zeta", 0.18))
        beta = float(params.get("beta", 0.35))
        amp = float(params.get("amp", 0.9))
        drive_w = float(params.get("drive_w", 1.1))
        y0 = rng.uniform(-0.9, 0.9, size=4)

        def rhs_duf(t: float, y: np.ndarray) -> list[float]:
            x1, v1, x2, v2 = y
            u = amp * math.cos(drive_w * t)
            dv1 = -zeta * v1 - (omega0**2) * x1 - beta * (x1**3) + 0.25 * (x2 - x1) + u
            dv2 = -zeta * v2 - ((1.25 * omega0) ** 2) * x2 - beta * (x2**3) + 0.25 * (x1 - x2)
            return [v1, dv1, v2, dv2]

        sol = solve_ivp(rhs_duf, (0.0, t_end), y0, t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
        states = sol.y.T

    elif system_family == "lorenz63_4d":
        sigma = float(params.get("sigma", 10.0))
        rho = float(params.get("rho", 28.0))
        beta_l = float(params.get("beta", 8.0 / 3.0))
        y_init = np.array([1.0, 1.0, 20.0, 0.0], dtype=np.float64) + rng.uniform(-3.0, 3.0, size=4)

        def rhs_lor(_t: float, y: np.ndarray) -> list[float]:
            return [
                0.25 * sigma * (y[1] - y[0]),
                0.25 * (y[0] * (rho - y[2]) - y[1]),
                0.25 * (y[0] * y[1] - beta_l * y[2]),
                -0.8 * y[3] + 0.05 * y[0],
            ]

        burn = solve_ivp(rhs_lor, (0.0, 3.0), y_init, method="RK45", rtol=1e-7, atol=1e-9)
        sol = solve_ivp(rhs_lor, (0.0, t_end), burn.y[:, -1], t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
        st = sol.y.T.copy()
        st[:, 0] /= 10.0
        st[:, 1] /= 12.0
        st[:, 2] = (st[:, 2] - 25.0) / 10.0
        states = st

    elif system_family == "rossler_4d":
        a = float(params.get("a", 0.2))
        b = float(params.get("b", 0.2))
        c = float(params.get("c", 5.7))
        y_init = np.array([1.0, 0.5, 0.5, 0.0], dtype=np.float64) + rng.uniform(-0.8, 0.8, size=4)

        def rhs_ros(_t: float, y: np.ndarray) -> list[float]:
            return [
                0.5 * (-y[1] - y[2]),
                0.5 * (y[0] + a * y[1]),
                0.5 * (b + y[2] * (y[0] - c)),
                -0.6 * y[3] + 0.1 * y[0],
            ]

        burn = solve_ivp(rhs_ros, (0.0, 4.0), y_init, method="RK45", rtol=1e-7, atol=1e-9)
        sol = solve_ivp(rhs_ros, (0.0, t_end), burn.y[:, -1], t_eval=t_grid, method="RK45", rtol=1e-7, atol=1e-9)
        st = sol.y.T.copy()
        st[:, :3] /= 8.0
        states = st

    else:
        raise ValueError(f"Unsupported system_family: {system_family}")

    return GroundTruthTrajectory(
        trajectory_id=trajectory_id,
        system_family=system_family,
        param_group_id=param_group_id,
        params=dict(params),
        seed=seed,
        t_grid=t_grid,
        states=states.astype(np.float64),
    )


class TrajectoryDiskCache:
    """On-demand deterministic disk cache for high-cost ground-truth trajectories."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = cache_dir
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def get_or_create(
        self,
        trajectory_id: str,
        system_family: str,
        param_group_id: str,
        params: dict[str, float],
        seed: int,
        t_end: float = 10.0,
        dt_grid: float = 0.005,
    ) -> GroundTruthTrajectory:
        key_spec = {
            "gen_ver": DATA001_GENERATOR_VERSION,
            "trajectory_id": trajectory_id,
            "system_family": system_family,
            "param_group_id": param_group_id,
            "params": params,
            "seed": seed,
            "t_end": t_end,
            "dt_grid": dt_grid,
        }
        key = _canon_hash(key_spec)
        if self.cache_dir is not None:
            npz_path = self.cache_dir / f"{trajectory_id}__{key}.npz"
            if npz_path.exists():
                self.hits += 1
                with np.load(npz_path, allow_pickle=False) as data:
                    return GroundTruthTrajectory(
                        trajectory_id=trajectory_id,
                        system_family=system_family,
                        param_group_id=param_group_id,
                        params=dict(params),
                        seed=seed,
                        t_grid=data["t_grid"].astype(np.float64),
                        states=data["states"].astype(np.float64),
                    )

        self.misses += 1
        traj = simulate_system_trajectory(
            trajectory_id=trajectory_id,
            system_family=system_family,
            param_group_id=param_group_id,
            params=params,
            seed=seed,
            t_end=t_end,
            dt_grid=dt_grid,
        )
        if self.cache_dir is not None:
            npz_path = self.cache_dir / f"{trajectory_id}__{key}.npz"
            tmp_path = npz_path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp_path, t_grid=traj.t_grid, states=traj.states)
            tmp_path.replace(npz_path)
        return traj
