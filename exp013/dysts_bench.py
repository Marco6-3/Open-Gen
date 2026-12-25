"""Exp013-A: External Cross-Dynamics Generalization Benchmark across 10 Gilpin `dysts` Chaotic Flows.

Separately evaluates frozen-weight ~2M models on:
  - `A1_seen_sys_id`: 6 training chaotic system families (`Lorenz`, `Chen`, `Rossler`, `Halvorsen`,
    `SprottB`, `Aizawa`) under in-distribution physical parameters;
  - `A2_seen_sys_ood_params`: same 6 system families under held-out shifted physical parameters;
  - `A3_unseen_sys_families`: 4 completely held-out chaotic system families (`Thomas`, `Dadras`,
    `RabinovichFabrikant`, `Lorenz84`) never seen during training.

Within each group, holds observation duration (`T_obs = 6.0s`) and prediction span (`H = 1.5s`)
strictly fixed while pairing 4 sampling conditions (`S0_sync_20hz`, `S1_multirate_async`,
`S2_async_ooo_delay`, `S3_dup_burst_8x`) on the exact same trajectories.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import solve_ivp
from torch.utils.data import DataLoader, Dataset

from exp011_mve.metrics import nrmse
from exp011_mve.runner import append_jsonl, atomic_save_torch, move_batch, set_seed
from exp011b.mve3_causal import (
    compute_local_measure_dt_safe,
    forward_model_safe,
    sample_strict_poisson_times,
)
from exp011b.mve6_sira_split import state_dict_sha256
from exp013.models import EXP013_MODELS, build_exp013_model, count_parameters

SEEN_DYSTS_FAMILIES = ("Lorenz", "Chen", "Rossler", "Halvorsen", "SprottB", "Aizawa")
UNSEEN_DYSTS_FAMILIES = ("Thomas", "Dadras", "RabinovichFabrikant", "Lorenz84")

DYSTS_QUERY_OFFSETS = np.array(
    [0.0, 0.10, 0.20, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.35, 1.50],
    dtype=np.float64,
)


def _dysts_rhs_and_timescale(family: str, ood_params: bool, rng: np.random.Generator) -> tuple[Any, np.ndarray, float]:
    """Return `(rhs_fn(t, y), y_init, time_scale)` matching canonical Gilpin `dysts.flows` equations."""
    s = float(rng.uniform(1.22, 1.38)) if ood_params else float(rng.uniform(0.95, 1.05))

    if family == "Lorenz":
        sigma, rho, beta = 10.0 * s, (35.0 if ood_params else 28.0), 8.0 / 3.0
        y0 = np.array([1.0, 1.0, 20.0]) + rng.uniform(-3.0, 3.0, size=3)
        return (lambda _t, y: [sigma * (y[1] - y[0]), y[0] * (rho - y[2]) - y[1], y[0] * y[1] - beta * y[2]]), y0, 0.30

    if family == "Chen":
        a, b, c = 35.0, 3.0, (29.5 if ood_params else 28.0)
        if ood_params:
            a = 38.0
        y0 = np.array([-1.0, 0.5, 18.0]) + rng.uniform(-2.0, 2.0, size=3)
        return (lambda _t, y: [a * (y[1] - y[0]), (c - a) * y[0] - y[0] * y[2] + c * y[1], y[0] * y[1] - b * y[2]]), y0, 0.14

    if family == "Rossler":
        a, b, c = 0.2, 0.2, (7.4 if ood_params else 5.7)
        y0 = np.array([1.0, 1.0, 0.5]) + rng.uniform(-1.0, 1.0, size=3)
        return (lambda _t, y: [-y[1] - y[2], y[0] + a * y[1], b + y[2] * (y[0] - c)]), y0, 0.75

    if family == "Halvorsen":
        a = 1.68 if ood_params else 1.40
        y0 = np.array([-1.48, -1.51, 2.04]) + rng.uniform(-0.4, 0.4, size=3)
        return (
            lambda _t, y: [
                -a * y[0] - 4.0 * y[1] - 4.0 * y[2] - y[1] ** 2,
                -a * y[1] - 4.0 * y[2] - 4.0 * y[0] - y[2] ** 2,
                -a * y[2] - 4.0 * y[0] - 4.0 * y[1] - y[0] ** 2,
            ],
            y0,
            0.35,
        )

    if family == "SprottB":
        a, b, c = 0.4 * s, 1.2 * s, 1.0
        y0 = np.array([0.1, 0.2, 0.1]) + rng.uniform(-0.3, 0.3, size=3)
        return (lambda _t, y: [a * y[1] * y[2], y[0] - b * y[1], c - y[0] * y[1]]), y0, 0.85

    if family == "Aizawa":
        a, b, c, d, e, f = 0.95, 0.7, 0.6, (4.2 if ood_params else 3.5), 0.25, 0.1
        y0 = np.array([0.1, 0.1, 0.1]) + rng.uniform(-0.15, 0.15, size=3)
        return (
            lambda _t, y: [
                (y[2] - b) * y[0] - d * y[1],
                d * y[0] + (y[2] - b) * y[1],
                c + a * y[2] - (y[2] ** 3) / 3.0 - (y[0] ** 2 + y[1] ** 2) * (1.0 + e * y[2]) + f * y[2] * (y[0] ** 3),
            ],
            y0,
            0.55,
        )

    if family == "Thomas":
        b = 0.19
        y0 = np.array([1.1, -1.1, 0.5]) + rng.uniform(-0.6, 0.6, size=3)
        return (
            lambda _t, y: [math.sin(y[1]) - b * y[0], math.sin(y[2]) - b * y[1], math.sin(y[0]) - b * y[2]],
            y0,
            0.95,
        )

    if family == "Dadras":
        p, q, r, s_d, e = 3.0, 2.7, 1.7, 2.0, 9.0
        y0 = np.array([1.1, 2.1, -2.0]) + rng.uniform(-0.5, 0.5, size=3)
        return (
            lambda _t, y: [
                y[1] - p * y[0] + q * y[1] * y[2],
                r * y[1] - y[0] * y[2] + y[2],
                s_d * y[0] * y[1] - e * y[2],
            ],
            y0,
            0.22,
        )

    if family == "RabinovichFabrikant":
        # Classic bounded chaotic regime
        alpha, gamma = 1.1, 0.87
        y0 = np.array([-1.0, 0.0, 0.5]) + rng.uniform(-0.08, 0.08, size=3)
        return (
            lambda _t, y: [
                y[1] * (y[2] - 1.0 + y[0] ** 2) + gamma * y[0],
                y[0] * (3.0 * y[2] + 1.0 - y[0] ** 2) + gamma * y[1],
                -2.0 * y[2] * (alpha + y[0] * y[1]),
            ],
            y0,
            0.35,
        )

    if family == "Lorenz84":
        a, b, f_l, g_l = 0.25, 4.0, 8.0, 1.0
        y0 = np.array([1.0, 0.5, -0.5]) + rng.uniform(-0.5, 0.5, size=3)
        return (
            lambda _t, y: [
                -y[1] ** 2 - y[2] ** 2 - a * y[0] + a * f_l,
                y[0] * y[1] - b * y[0] * y[2] - y[1] + g_l,
                b * y[0] * y[1] + y[0] * y[2] - y[2],
            ],
            y0,
            0.60,
        )

    raise ValueError(f"Unknown dysts family: {family}")


def simulate_dysts_group(
    families: tuple[str, ...],
    n_per_family: int,
    seed: int,
    ood_params: bool = False,
    t_end: float = 7.7,
    dt_grid: float = 0.01,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Simulate and standardize trajectories onto attractor across `families`."""
    rng = np.random.default_rng(seed)
    n_steps = int(round(t_end / dt_grid))
    t_grid = np.linspace(0.0, t_end, n_steps + 1, dtype=np.float64)
    total = len(families) * n_per_family
    states = np.zeros((total, len(t_grid), 3), dtype=np.float64)
    fam_labels: list[str] = []

    idx = 0
    for fam in families:
        got = 0
        attempts = 0
        while got < n_per_family and attempts < n_per_family * 8:
            attempts += 1
            rhs, y0, t_scale = _dysts_rhs_and_timescale(fam, ood_params, rng)

            def scaled_rhs(t: float, y: np.ndarray, fn=rhs, ts=t_scale) -> list[float]:
                dy = fn(t, y)
                return [ts * dy[0], ts * dy[1], ts * dy[2]]

            burn = solve_ivp(scaled_rhs, (0.0, 4.0), y0, method="RK45", rtol=1e-6, atol=1e-8)
            if not burn.success or not np.all(np.isfinite(burn.y[:, -1])) or np.max(np.abs(burn.y[:, -1])) > 1e3:
                continue
            sol = solve_ivp(
                scaled_rhs, (0.0, t_end), burn.y[:, -1], t_eval=t_grid, method="RK45", rtol=1e-6, atol=1e-8
            )
            if not sol.success or sol.y.shape[1] != len(t_grid) or not np.all(np.isfinite(sol.y)):
                continue
            st = sol.y.T  # [T, 3]
            if np.max(np.abs(st)) > 500.0 or np.min(np.std(st, axis=0)) < 1e-3:
                continue
            # Per-trajectory causal observation-window standardization (using [0, 6.0s] stats)
            obs_len = int(round(6.0 / dt_grid))
            mu = np.mean(st[:obs_len], axis=0, keepdims=True)
            sd = np.std(st[:obs_len], axis=0, keepdims=True) + 1e-5
            st_norm = (st - mu) / sd
            if np.max(np.abs(st_norm)) > 15.0:
                continue

            states[idx] = st_norm
            fam_labels.append(fam)
            idx += 1
            got += 1

        if got < n_per_family:
            raise RuntimeError(f"Failed to simulate enough bounded trajectories for {fam} (got {got}/{n_per_family})")

    return t_grid, states, fam_labels


def _sample_dysts_condition(
    rng: np.random.Generator,
    t_grid: np.ndarray,
    traj: np.ndarray,  # [T, 3]
    condition: str,
    t_now: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if condition == "S0_sync_20hz":
        ts = np.linspace(0.05, t_now, int(round(t_now * 20.0)), dtype=np.float64)
        t_l, v_l, s_l = [], [], []
        for m in range(3):
            v3 = np.zeros((len(ts), 3), dtype=np.float64)
            v3[:, m] = np.interp(ts, t_grid, traj[:, m])
            t_l.append(ts)
            v_l.append(v3)
            s_l.append(np.full(len(ts), m, dtype=np.int64))
        at, av, asrc = np.concatenate(t_l), np.concatenate(v_l, axis=0), np.concatenate(s_l)
        perm = np.lexsort((asrc, at))
        at, av, asrc = at[perm], av[perm], asrc[perm]
        return at, av, asrc, compute_local_measure_dt_safe(at, asrc, t_now)

    if condition == "train_aug":
        rates = [float(rng.uniform(3.0, 25.0)) for _ in range(3)]
        lats = [float(rng.uniform(0.005, 0.16)) for _ in range(3)]
    elif condition == "S1_multirate_async":
        rates = [28.0, 6.0, 14.0]
        lats = [0.015, 0.015, 0.015]
    elif condition in ("S2_async_ooo_delay", "S3_dup_burst_8x"):
        rates = [24.0, 6.0, 10.0] if condition == "S2_async_ooo_delay" else [10.0, 6.0, 8.0]
        lats = [0.015, 0.280, 0.220] if condition == "S2_async_ooo_delay" else [0.020, 0.020, 0.020]
    else:
        raise ValueError(f"Unknown dysts sampling condition: {condition}")

    t_l, arr_l, v_l, s_l = [], [], [], []
    for m in range(3):
        tm = sample_strict_poisson_times(rng, t_now, rates[m], max_len=180)
        if len(tm) == 0:
            continue
        lat = rng.lognormal(math.log(lats[m]), 0.45, size=len(tm))
        arr = tm + lat
        vis = arr <= t_now + 1e-12
        tm, arr = tm[vis], arr[vis]
        if len(tm) == 0:
            continue
        v3 = np.zeros((len(tm), 3), dtype=np.float64)
        v3[:, m] = np.interp(tm, t_grid, traj[:, m])
        t_l.append(tm)
        arr_l.append(arr)
        v_l.append(v3)
        s_l.append(np.full(len(tm), m, dtype=np.int64))

    if not t_l:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
        )

    at = np.concatenate(t_l)
    aarr = np.concatenate(arr_l)
    av = np.concatenate(v_l, axis=0)
    asrc = np.concatenate(s_l)

    if condition == "S3_dup_burst_8x":
        m0 = asrc == 0
        if np.any(m0):
            bt, ba, bv, bs = at[m0], aarr[m0], av[m0], asrc[m0]
            dt_l, da_l, dv_l, ds_l = [at], [aarr], [av], [asrc]
            for rep in range(1, 8):
                jt = np.clip(bt + (rep - 4) * 1e-4, 0.0, t_now)
                ja = np.clip(ba + (rep - 4) * 1e-4, 0.0, t_now)
                dt_l.append(jt)
                da_l.append(ja)
                dv_l.append(bv.copy())
                ds_l.append(bs.copy())
            at = np.concatenate(dt_l)
            aarr = np.concatenate(da_l)
            av = np.concatenate(dv_l, axis=0)
            asrc = np.concatenate(ds_l)

    aw = compute_local_measure_dt_safe(at, asrc, t_now)
    perm = np.lexsort((asrc, aarr))
    return at[perm], av[perm], asrc[perm], aw[perm]


class DystsAsyncDataset(Dataset):
    def __init__(
        self,
        t_grid: np.ndarray,
        states: np.ndarray,
        seed: int,
        condition: str = "train_aug",
        paired_view: bool = False,
        t_now: float = 6.0,
    ) -> None:
        super().__init__()
        self.n_samples = states.shape[0]
        self.paired_view = paired_view
        rng = np.random.default_rng(seed)
        q1d = t_now + DYSTS_QUERY_OFFSETS
        self.q_times = np.tile(q1d[None, :], (self.n_samples, 1))
        self.q_targets = np.zeros((self.n_samples, len(q1d), 3), dtype=np.float64)
        self.v1: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.v2: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

        for i in range(self.n_samples):
            self.v1.append(_sample_dysts_condition(rng, t_grid, states[i], condition, t_now=t_now))
            if paired_view:
                self.v2.append(_sample_dysts_condition(rng, t_grid, states[i], condition, t_now=t_now))
            for c in range(3):
                self.q_targets[i, :, c] = np.interp(q1d, t_grid, states[i, :, c])

        self._items: list[dict[str, torch.Tensor]] = []
        qt_t = torch.from_numpy(self.q_times.astype(np.float32))
        qy_t = torch.from_numpy(self.q_targets.astype(np.float32))
        for i in range(self.n_samples):
            t1, v1, s1, w1 = self.v1[i]
            rec: dict[str, torch.Tensor] = {
                "times": torch.from_numpy(t1.astype(np.float32)),
                "vals": torch.from_numpy(v1.astype(np.float32)),
                "source_ids": torch.from_numpy(s1.astype(np.int64)),
                "weights": torch.from_numpy(w1.astype(np.float32)),
                "q_times": qt_t[i],
                "q_targets": qy_t[i],
            }
            if self.paired_view:
                t2, v2, s2, w2 = self.v2[i]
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


def collate_dysts_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(items)
    d_in = items[0]["q_targets"].shape[-1]
    max_n = max(len(it["times"]) for it in items)
    alloc_n = max(max_n, 1)
    n_q = len(items[0]["q_times"])

    times = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    vals = torch.zeros((bsz, alloc_n, d_in), dtype=torch.float32)
    src = torch.zeros((bsz, alloc_n), dtype=torch.long)
    w = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    mask = torch.zeros((bsz, alloc_n), dtype=torch.bool)
    qt = torch.zeros((bsz, n_q), dtype=torch.float32)
    qy = torch.zeros((bsz, n_q, d_in), dtype=torch.float32)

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
        pv = torch.zeros((bsz, alloc_n2, d_in), dtype=torch.float32)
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
        out.update({"pair_times": pt, "pair_vals": pv, "pair_source_ids": ps, "pair_weights": pw, "pair_valid_mask": pm})
    return out


@torch.no_grad()
def _eval_dysts_loader(model: torch.nn.Module, ds: DystsAsyncDataset, batch_size: int, device: torch.device) -> dict[str, float]:
    model.eval()
    ldr = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_dysts_batch)
    preds, targets = [], []
    for batch in ldr:
        b = move_batch(batch, device)
        p, _, _ = forward_model_safe(model, b)
        preds.append(p.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
    pa = np.concatenate(preds, axis=0)
    ya = np.concatenate(targets, axis=0)
    return {
        "state_est_nrmse": nrmse(pa[:, 0, :], ya[:, 0, :]),
        "forecast_nrmse": nrmse(pa[:, 1:, :], ya[:, 1:, :]),
        "overall_nrmse": nrmse(pa, ya),
    }


def run_exp013a_dysts(
    work_dir: Any,
    ledger_path: Any,
    device: torch.device,
    seeds: list[int],
    n_train_per_fam: int,
    n_val_per_fam: int,
    n_test_per_fam: int,
    epochs: int,
    batch_size: int,
    resume: bool,
    completed: set[str],
    gpu_info: dict[str, str],
    git_commit: str,
) -> list[dict[str, Any]]:
    print(
        f"\n[Exp013-A / dysts] Simulating 6 seen + 4 unseen chaotic families "
        f"(train/fam={n_train_per_fam}, test/fam={n_test_per_fam})..."
    )
    t_grid, tr_states, _ = simulate_dysts_group(SEEN_DYSTS_FAMILIES, n_train_per_fam, seed=81001, ood_params=False)
    _, va_states, _ = simulate_dysts_group(SEEN_DYSTS_FAMILIES, n_val_per_fam, seed=81002, ood_params=False)
    _, a1_states, _ = simulate_dysts_group(SEEN_DYSTS_FAMILIES, n_test_per_fam, seed=81003, ood_params=False)
    _, a2_states, _ = simulate_dysts_group(SEEN_DYSTS_FAMILIES, n_test_per_fam, seed=81004, ood_params=True)
    _, a3_states, _ = simulate_dysts_group(UNSEEN_DYSTS_FAMILIES, n_test_per_fam, seed=81005, ood_params=False)

    va_ds = DystsAsyncDataset(t_grid, va_states, seed=82000, condition="train_aug", paired_view=False)
    eval_conds = ("S0_sync_20hz", "S1_multirate_async", "S2_async_ooo_delay", "S3_dup_burst_8x")
    eval_sets = {
        grp: {
            cond: DystsAsyncDataset(t_grid, st, seed=83000 + gi * 100 + ci, condition=cond, paired_view=False)
            for ci, cond in enumerate(eval_conds)
        }
        for gi, (grp, st) in enumerate(
            [
                ("A1_seen_sys_id", a1_states),
                ("A2_seen_sys_ood_params", a2_states),
                ("A3_unseen_sys_families", a3_states),
            ]
        )
    }

    records: list[dict[str, Any]] = []
    for seed in seeds:
        tr_ds = DystsAsyncDataset(t_grid, tr_states, seed=82500 + seed, condition="train_aug", paired_view=True)
        for arch in EXP013_MODELS:
            unit_id = f"exp013a_dysts__{arch}__s{seed}"
            if resume and unit_id in completed:
                print(f"[Exp013-A] Skipping completed {unit_id}")
                continue

            print(f"\n[Exp013-A] Training {unit_id}...")
            set_seed(seed)
            model = build_exp013_model(
                arch, d_in=3, d_out=3, n_active_sources=3, window_s=6.0, grid_steps=120
            ).to(device)
            n_params = count_parameters(model)

            gen = torch.Generator()
            gen.manual_seed(seed * 1000 + 131)
            tr_ldr = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_dysts_batch)

            lr_eff = 1.4e-3 if batch_size >= 128 else 1e-3
            opt = torch.optim.AdamW(model.parameters(), lr=lr_eff, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
            ckpt_dir = work_dir / "checkpoints_13a" / unit_id
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            best_ckpt = ckpt_dir / "ckpt_best.pt"
            best_val = float("inf")
            steps = 0
            t0 = time.perf_counter()

            for ep in range(epochs):
                model.train()
                for batch in tr_ldr:
                    b = move_batch(batch, device)
                    opt.zero_grad(set_to_none=True)
                    p1, _, _ = forward_model_safe(model, b)
                    (0.5 * F.mse_loss(p1, b["q_targets"])).backward()
                    b2 = {
                        "times": b["pair_times"],
                        "vals": b["pair_vals"],
                        "source_ids": b["pair_source_ids"],
                        "weights": b["pair_weights"],
                        "valid_mask": b["pair_valid_mask"],
                        "q_times": b["q_times"],
                        "q_targets": b["q_targets"],
                    }
                    p2, _, _ = forward_model_safe(model, b2)
                    (0.5 * F.mse_loss(p2, b["q_targets"])).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    steps += 1
                sched.step()
                if (ep + 1) % 3 == 0 or (ep + 1) == epochs:
                    vm = _eval_dysts_loader(model, va_ds, batch_size, device)["overall_nrmse"]
                    if vm < best_val:
                        best_val = vm
                        atomic_save_torch(best_ckpt, {"epoch": ep, "steps": steps, "model": model.state_dict()})

            if best_ckpt.exists():
                model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False)["model"])
            wall_s = time.perf_counter() - t0

            eval_out = {
                grp: {cond: _eval_dysts_loader(model, ds, batch_size, device) for cond, ds in cond_map.items()}
                for grp, cond_map in eval_sets.items()
            }
            rec = {
                "exp": "Exp013A_Dysts",
                "unit_id": unit_id,
                "arch": arch,
                "seed": seed,
                "n_params": n_params,
                "trained_param_sha256": state_dict_sha256(model),
                "git_commit": git_commit,
                "gpu": gpu_info,
                "status": "completed",
                "train": {"best_val_nrmse": best_val, "total_steps": steps, "train_wall_s": wall_s},
                "eval": eval_out,
            }
            append_jsonl(ledger_path, rec)
            records.append(rec)
            print(
                f"[Exp013-A] DONE {unit_id} ({wall_s:.1f}s): "
                f"A1_OOO={eval_out['A1_seen_sys_id']['S2_async_ooo_delay']['overall_nrmse']:.4f}, "
                f"A2_OODParam_OOO={eval_out['A2_seen_sys_ood_params']['S2_async_ooo_delay']['overall_nrmse']:.4f}, "
                f"A3_UnseenSys_OOO={eval_out['A3_unseen_sys_families']['S2_async_ooo_delay']['overall_nrmse']:.4f}"
            )

    return records
