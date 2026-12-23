"""Tier 1 Time-Necessary Paired Twin Benchmarks (Analytic Dynamics) + Oracle Policy.

Implements docs/EXP010_BENCHMARK_SPEC.md §2.2:
  - Strict Twin Identifiability: For every twin pair (batch_a, batch_b),
      obs_tokens_a == obs_tokens_b (bit-identical!),
      obs_modality_a == obs_modality_b,
      obs_valid_a == obs_valid_b (same token order & count!),
      ONLY the designated physical timestamp factor differs, and
      optimal actions a*_a vs a*_b are strictly separated.
  - Provides exact closed-form ``bayes_blind_rmse`` (provable lower bound for any
    timestamp-blind policy).
  - Provides ``OracleAnalyticPolicy`` (reads ONLY batch obs_tokens & timestamps — zero
    hidden state!) to calibrate CF-0..CF-5 before testing neural networks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from exp010.contracts import ACT_DIM, NS_PER_S, OBS_DIM, Modality, PhysicalTimeBatch

TWIN_TASKS: tuple[str, ...] = (
    "T1_interval_velocity",
    "T1_interval_nonuniform_accel",
    "T2a_staleness_latest_age",
    "T2b_cross_modal_skew",
    "T3a_action_start_delay",
    "T3b_action_step_cadence",
    "T_scale_fine_5_25ms",
    "T_scale_mid_40_240ms",
    "T_scale_ext_1_5s",
)


@dataclass
class TwinPairDataset:
    task_name: str
    batch_a: PhysicalTimeBatch
    batch_b: PhysicalTimeBatch
    bayes_blind_rmse: float
    mean_action_separation: float
    meta: dict[str, Any]


def compute_bayes_blind_rmse(
    tgt_a: Tensor, tgt_b: Tensor, action_valid: Tensor
) -> tuple[float, float]:
    """Closed-form Bayes-optimal RMSE lower bound for any timestamp-blind policy.

    Since a timestamp-blind policy receives identical inputs on twin branches A and B,
    its optimal constant prediction is ``0.5 * (a*_A + a*_B)``, yielding squared error
    ``0.25 * ||a*_A - a*_B||^2`` per active coordinate.
    """
    mask = action_valid.unsqueeze(1).expand_as(tgt_a).to(torch.float64)
    diff = (tgt_a.to(torch.float64) - tgt_b.to(torch.float64)) * mask
    denom = float(mask.sum().clamp(min=1.0).item())
    mse_floor = float((0.25 * (diff ** 2)).sum().item() / denom)
    sep = math.sqrt(float((diff ** 2).sum().item()) / denom)
    return math.sqrt(mse_floor), sep


def assert_strict_twin_identifiability(
    batch_a: PhysicalTimeBatch,
    batch_b: PhysicalTimeBatch,
    *,
    min_action_sep: float = 0.05,
) -> dict[str, float]:
    """Verify all 4 strict twin identifiability invariants from Benchmark Spec §2.1."""
    assert torch.equal(batch_a.obs_tokens, batch_b.obs_tokens), "Twin obs_tokens must be bit-identical!"
    assert torch.equal(batch_a.obs_modality, batch_b.obs_modality), "Twin obs_modality must match!"
    assert torch.equal(batch_a.obs_valid, batch_b.obs_valid), "Twin token count/valid mask must match!"
    assert torch.equal(batch_a.pnow, batch_b.pnow), "Twin pnow must be identical!"

    obs_time_diff = not torch.equal(batch_a.obs_rel_times_s, batch_b.obs_rel_times_s)
    act_time_diff = not torch.equal(batch_a.action_rel_times_s, batch_b.action_rel_times_s)
    assert obs_time_diff or act_time_diff, "Twins must differ in obs or action timestamps!"

    floor_rmse, mean_sep = compute_bayes_blind_rmse(
        batch_a.action_targets, batch_b.action_targets, batch_a.action_valid
    )
    assert mean_sep >= min_action_sep, f"Insufficient optimal action separation: {mean_sep:.4f}"
    return {
        "bayes_blind_rmse": round(floor_rmse, 6),
        "mean_action_separation": round(mean_sep, 6),
    }


def _pack_batch(
    *,
    obs_tokens: np.ndarray,
    obs_times_ns: np.ndarray,
    obs_modality: np.ndarray,
    obs_valid: np.ndarray,
    t_decide_ns: np.ndarray,
    action_times_ns: np.ndarray,
    action_targets: np.ndarray,
    action_valid: np.ndarray,
    pnow: np.ndarray,
    nominal_delay_ns: np.ndarray,
    history_horizon_ns: np.ndarray,
    episode_ids: list[str],
    true_physical_targets: dict[str, np.ndarray],
    task_name: str,
) -> PhysicalTimeBatch:
    return PhysicalTimeBatch(
        obs_tokens=torch.from_numpy(obs_tokens.astype(np.float32)),
        obs_times_ns=torch.from_numpy(obs_times_ns.astype(np.int64)),
        obs_modality=torch.from_numpy(obs_modality.astype(np.int64)),
        obs_valid=torch.from_numpy(obs_valid.astype(bool)),
        t_decide_ns=torch.from_numpy(t_decide_ns.astype(np.int64)),
        action_times_ns=torch.from_numpy(action_times_ns.astype(np.int64)),
        action_targets=torch.from_numpy(action_targets.astype(np.float32)),
        action_valid=torch.from_numpy(action_valid.astype(bool)),
        pnow=torch.from_numpy(pnow.astype(np.float32)),
        nominal_delay_ns=torch.from_numpy(nominal_delay_ns.astype(np.int64)),
        history_horizon_ns=torch.from_numpy(history_horizon_ns.astype(np.int64)),
        episode_ids=episode_ids,
        true_obs_times_ns=torch.from_numpy(obs_times_ns.astype(np.int64)).clone(),
        true_physical_targets={
            k: torch.from_numpy(v.astype(np.float32)) for k, v in true_physical_targets.items()
        },
        meta={"task_name": task_name},
    )


def generate_analytic_twin_pairs(
    task_name: str,
    *,
    n_pairs: int = 128,
    n_obs: int = 8,
    horizon: int = 5,
    seed: int = 202610,
) -> TwinPairDataset:
    """Generate strictly identifiable paired twin batches for Tier 1 analytic dynamics."""
    if task_name not in TWIN_TASKS:
        raise ValueError(f"Unknown twin task: {task_name!r}")
    rng = np.random.default_rng(seed)

    # All tasks use 32-D tokens (POS in channels 17:19 + flag 22, FORCE in ch 0 + flag 20)
    obs_tokens = np.zeros((n_pairs, n_obs, OBS_DIM), dtype=np.float32)
    obs_mod = np.full((n_pairs, n_obs), int(Modality.POS), dtype=np.int64)
    obs_valid = np.ones((n_pairs, n_obs), dtype=bool)
    t_obs_a = np.zeros((n_pairs, n_obs), dtype=np.int64)
    t_obs_b = np.zeros((n_pairs, n_obs), dtype=np.int64)
    t_dec = np.full((n_pairs,), 10_000_000_000, dtype=np.int64)  # 10.0 s base clock
    t_act_a = np.zeros((n_pairs, horizon), dtype=np.int64)
    t_act_b = np.zeros((n_pairs, horizon), dtype=np.int64)
    tgt_a = np.zeros((n_pairs, horizon, ACT_DIM), dtype=np.float32)
    tgt_b = np.zeros((n_pairs, horizon, ACT_DIM), dtype=np.float32)
    act_valid = np.zeros((n_pairs, ACT_DIM), dtype=bool)
    pnow = np.zeros((n_pairs, OBS_DIM), dtype=np.float32)
    nom_delay_ns = np.full((n_pairs,), 40_000_000, dtype=np.int64)
    hist_horizon_ns = np.full((n_pairs,), 1_200_000_000, dtype=np.int64)

    true_age_a = np.zeros(n_pairs, dtype=np.float32)
    true_age_b = np.zeros(n_pairs, dtype=np.float32)
    true_dt_a = np.zeros(n_pairs, dtype=np.float32)
    true_dt_b = np.zeros(n_pairs, dtype=np.float32)
    true_skew_a = np.zeros(n_pairs, dtype=np.float32)
    true_skew_b = np.zeros(n_pairs, dtype=np.float32)

    eps_a = [f"{task_name}_ep{i:04d}_A" for i in range(n_pairs)]
    eps_b = [f"{task_name}_ep{i:04d}_B" for i in range(n_pairs)]

    if task_name in ("T1_interval_velocity", "T_scale_fine_5_25ms", "T_scale_mid_40_240ms", "T_scale_ext_1_5s"):
        act_valid[:, 0:2] = True  # [pred_x, pred_y]
        if task_name == "T_scale_fine_5_25ms":
            dt_lo, dt_hi, age_s, delay_s, act_dt_s = 0.005, 0.025, 0.015, 0.020, 0.005
            hist_horizon_ns[:] = 300_000_000
        elif task_name == "T_scale_ext_1_5s":
            # Total 8-step observation span covers ~1.26 s (branch A) to ~5.04 s (branch B),
            # testing long-horizon resolution beyond Chronos's 2.0 s max period with clear separation.
            dt_lo, dt_hi, age_s, delay_s, act_dt_s = 0.18, 0.72, 0.35, 0.45, 0.25
            hist_horizon_ns[:] = 6_000_000_000
        else:
            # Standard T1 & mid-band 40-240ms
            dt_lo, dt_hi, age_s, delay_s, act_dt_s = 0.020, 0.095, 0.040, 0.060, 0.020
            hist_horizon_ns[:] = 1_200_000_000

        for i in range(n_pairs):
            p0 = rng.uniform(-0.3, 0.3, size=2)
            # Identical spatial increments dp per observation step -> identical obs_tokens!
            step_disp = rng.uniform(0.015, 0.045, size=2) * rng.choice([-1.0, 1.0], size=2)
            pts = np.stack([p0 + k * step_disp for k in range(n_obs)], axis=0)
            for k in range(n_obs):
                obs_tokens[i, k, 17:19] = pts[k]
                obs_tokens[i, k, 22] = 1.0
                obs_tokens[i, k, 30] = 1.0
            pnow[i] = obs_tokens[i, -1]

            dt_a = float(rng.uniform(dt_lo, dt_lo + 0.35 * (dt_hi - dt_lo)))
            dt_b = float(rng.uniform(dt_lo + 0.65 * (dt_hi - dt_lo), dt_hi))
            t_last_ns = int(t_dec[i]) - int(round(age_s * NS_PER_S))
            for k in range(n_obs):
                t_obs_a[i, k] = t_last_ns - int(round((n_obs - 1 - k) * dt_a * NS_PER_S))
                t_obs_b[i, k] = t_last_ns - int(round((n_obs - 1 - k) * dt_b * NS_PER_S))

            v_a = step_disp / dt_a
            v_b = step_disp / dt_b
            for j in range(horizon):
                t_aj = int(t_dec[i]) + int(round((delay_s + j * act_dt_s) * NS_PER_S))
                t_act_a[i, j] = t_aj
                t_act_b[i, j] = t_aj
                el_s = (t_aj - t_last_ns) * 1e-9
                tgt_a[i, j, 0:2] = pts[-1] + v_a * el_s
                tgt_b[i, j, 0:2] = pts[-1] + v_b * el_s

            true_age_a[i] = age_s * 1000.0
            true_age_b[i] = age_s * 1000.0
            true_dt_a[i] = dt_a * 1000.0
            true_dt_b[i] = dt_b * 1000.0

    elif task_name == "T1_interval_nonuniform_accel":
        # IDENTICAL obs_tokens, IDENTICAL endpoints (t_0 and t_last), ONLY interior spacing differs!
        # Branch A: dense early, sparse late -> decelerating / lower terminal velocity.
        # Branch B: sparse early, dense late -> accelerating / higher terminal velocity.
        act_valid[:, 0:2] = True
        span_s, age_s, delay_s, act_dt_s = 0.42, 0.04, 0.08, 0.02
        u = np.linspace(0.0, 1.0, n_obs)
        frac_a = u ** 1.75        # dense near t_0, sparse near t_last -> slow late velocity
        frac_b = 1.0 - (1.0 - u) ** 1.75  # sparse near t_0, dense near t_last -> fast late velocity
        for i in range(n_pairs):
            p0 = rng.uniform(-0.25, 0.25, size=2)
            step_disp = rng.uniform(0.02, 0.05, size=2) * rng.choice([-1.0, 1.0], size=2)
            pts = np.stack([p0 + k * step_disp for k in range(n_obs)], axis=0)
            for k in range(n_obs):
                obs_tokens[i, k, 17:19] = pts[k]
                obs_tokens[i, k, 22] = 1.0
                obs_tokens[i, k, 30] = 1.0
            pnow[i] = obs_tokens[i, -1]

            t_last_ns = int(t_dec[i]) - int(round(age_s * NS_PER_S))
            t_first_ns = t_last_ns - int(round(span_s * NS_PER_S))
            for k in range(n_obs):
                t_obs_a[i, k] = t_first_ns + int(round(frac_a[k] * span_s * NS_PER_S))
                t_obs_b[i, k] = t_first_ns + int(round(frac_b[k] * span_s * NS_PER_S))
            t_obs_a[i, 0] = t_obs_b[i, 0] = t_first_ns
            t_obs_a[i, -1] = t_obs_b[i, -1] = t_last_ns

            # Terminal velocity from last two samples (exact local secant dynamics)
            dt_last_a = (t_obs_a[i, -1] - t_obs_a[i, -2]) * 1e-9
            dt_last_b = (t_obs_b[i, -1] - t_obs_b[i, -2]) * 1e-9
            v_a = step_disp / dt_last_a
            v_b = step_disp / dt_last_b
            for j in range(horizon):
                t_aj = int(t_dec[i]) + int(round((delay_s + j * act_dt_s) * NS_PER_S))
                t_act_a[i, j] = t_aj
                t_act_b[i, j] = t_aj
                el_s = (t_aj - t_last_ns) * 1e-9
                tgt_a[i, j, 0:2] = pts[-1] + v_a * el_s
                tgt_b[i, j, 0:2] = pts[-1] + v_b * el_s

            true_age_a[i] = age_s * 1000.0
            true_age_b[i] = age_s * 1000.0
            true_dt_a[i] = dt_last_a * 1000.0
            true_dt_b[i] = dt_last_b * 1000.0

    elif task_name == "T2a_staleness_latest_age":
        # IDENTICAL obs_tokens AND IDENTICAL internal spacing dt -> same velocity v!
        # ONLY latest observation age differs (15-40 ms vs 150-240 ms).
        act_valid[:, 0:2] = True
        delay_s, act_dt_s = 0.04, 0.02
        for i in range(n_pairs):
            p0 = rng.uniform(-0.25, 0.25, size=2)
            v = rng.uniform(0.6, 1.4, size=2) * rng.choice([-1.0, 1.0], size=2)
            dt = float(rng.uniform(0.030, 0.055))
            pts = np.stack([p0 + k * dt * v for k in range(n_obs)], axis=0)
            for k in range(n_obs):
                obs_tokens[i, k, 17:19] = pts[k]
                obs_tokens[i, k, 22] = 1.0
                obs_tokens[i, k, 30] = 1.0
            pnow[i] = obs_tokens[i, -1]

            age_a = float(rng.uniform(0.015, 0.040))
            age_b = float(rng.uniform(0.150, 0.240))
            t_last_a = int(t_dec[i]) - int(round(age_a * NS_PER_S))
            t_last_b = int(t_dec[i]) - int(round(age_b * NS_PER_S))
            for k in range(n_obs):
                off_ns = int(round((n_obs - 1 - k) * dt * NS_PER_S))
                t_obs_a[i, k] = t_last_a - off_ns
                t_obs_b[i, k] = t_last_b - off_ns

            for j in range(horizon):
                t_aj = int(t_dec[i]) + int(round((delay_s + j * act_dt_s) * NS_PER_S))
                t_act_a[i, j] = t_aj
                t_act_b[i, j] = t_aj
                tgt_a[i, j, 0:2] = pts[-1] + v * ((t_aj - t_last_a) * 1e-9)
                tgt_b[i, j, 0:2] = pts[-1] + v * ((t_aj - t_last_b) * 1e-9)

            true_age_a[i] = age_a * 1000.0
            true_age_b[i] = age_b * 1000.0
            true_dt_a[i] = dt * 1000.0
            true_dt_b[i] = dt * 1000.0

    elif task_name == "T2b_cross_modal_skew":
        # Two modalities interleaved identically in token layout:
        #   first n_pos tokens = POS, remaining n_force tokens = FORCE (with a contact spike!).
        # IDENTICAL token content, order, count, and within-modality spacing!
        # Branch A: FORCE latest occurred BEFORE POS latest (t_f < t_pos -> post-rebound, push down -dz)
        # Branch B: FORCE latest occurred AFTER POS latest (t_f > t_pos -> active impact, retract +dz)
        act_valid[:, 2] = True  # compliance dz
        n_pos = max(2, n_obs // 2)
        n_force = n_obs - n_pos
        obs_mod[:, :n_pos] = int(Modality.POS)
        obs_mod[:, n_pos:] = int(Modality.FORCE)
        dt_pos, dt_force = 0.050, 0.015
        delay_s, act_dt_s = 0.040, 0.020

        for i in range(n_pairs):
            z_base = float(rng.uniform(0.01, 0.05))
            f_mag = float(rng.uniform(4.0, 12.0))
            for k in range(n_pos):
                obs_tokens[i, k, 17:20] = [0.0, 0.0, z_base + 0.002 * k]
                obs_tokens[i, k, 22] = 1.0
                obs_tokens[i, k, 30] = 1.0
            for k in range(n_force):
                val = f_mag if k == n_force - 1 else 1.5
                obs_tokens[i, n_pos + k, 0] = val / 15.0
                obs_tokens[i, n_pos + k, 20] = 1.0
                obs_tokens[i, n_pos + k, 30] = 1.0
            pnow[i] = obs_tokens[i, -1]
            pnow[i, 17:20] = obs_tokens[i, n_pos - 1, 17:20]
            pnow[i, 22] = 1.0

            skew_s = float(rng.uniform(0.050, 0.110))
            # Branch A: pos is newer (age=25ms), force is older (age=25ms + skew)
            t_pos_last_a = int(t_dec[i]) - 25_000_000
            t_f_last_a = t_pos_last_a - int(round(skew_s * NS_PER_S))
            # Branch B: force is newer (age=25ms), pos is older (age=25ms + skew)
            t_f_last_b = int(t_dec[i]) - 25_000_000
            t_pos_last_b = t_f_last_b - int(round(skew_s * NS_PER_S))

            for k in range(n_pos):
                off = int(round((n_pos - 1 - k) * dt_pos * NS_PER_S))
                t_obs_a[i, k] = t_pos_last_a - off
                t_obs_b[i, k] = t_pos_last_b - off
            for k in range(n_force):
                off = int(round((n_force - 1 - k) * dt_force * NS_PER_S))
                t_obs_a[i, n_pos + k] = t_f_last_a - off
                t_obs_b[i, n_pos + k] = t_f_last_b - off

            # Optimal compliance action depends strictly on sign & magnitude of (t_f_last - t_pos_last)
            act_a = -(f_mag / 15.0) * math.tanh(skew_s / 0.05)  # force stale -> push down
            act_b = +(f_mag / 15.0) * math.tanh(skew_s / 0.05)  # force fresh -> retract
            for j in range(horizon):
                t_aj = int(t_dec[i]) + int(round((delay_s + j * act_dt_s) * NS_PER_S))
                t_act_a[i, j] = t_aj
                t_act_b[i, j] = t_aj
                tgt_a[i, j, 2] = act_a
                tgt_b[i, j, 2] = act_b

            true_age_a[i] = (int(t_dec[i]) - t_f_last_a) / 1e6
            true_age_b[i] = (int(t_dec[i]) - t_f_last_b) / 1e6
            true_dt_a[i] = dt_force * 1000.0
            true_dt_b[i] = dt_force * 1000.0
            true_skew_a[i] = -skew_s * 1000.0
            true_skew_b[i] = +skew_s * 1000.0

    elif task_name in ("T3a_action_start_delay", "T3b_action_step_cadence"):
        # 100% IDENTICAL obs_tokens AND 100% IDENTICAL obs_times_ns!
        # ONLY action_times_ns differ (T3a: start delay d_t; T3b: step cadence dt_a).
        act_valid[:, 0:2] = True
        age_s = 0.030
        for i in range(n_pairs):
            p0 = rng.uniform(-0.25, 0.25, size=2)
            v = rng.uniform(0.6, 1.4, size=2) * rng.choice([-1.0, 1.0], size=2)
            dt = float(rng.uniform(0.025, 0.050))
            pts = np.stack([p0 + k * dt * v for k in range(n_obs)], axis=0)
            for k in range(n_obs):
                obs_tokens[i, k, 17:19] = pts[k]
                obs_tokens[i, k, 22] = 1.0
                obs_tokens[i, k, 30] = 1.0
            pnow[i] = obs_tokens[i, -1]

            t_last_ns = int(t_dec[i]) - int(round(age_s * NS_PER_S))
            for k in range(n_obs):
                t_k = t_last_ns - int(round((n_obs - 1 - k) * dt * NS_PER_S))
                t_obs_a[i, k] = t_k
                t_obs_b[i, k] = t_k

            if task_name == "T3a_action_start_delay":
                d_a = float(rng.uniform(0.015, 0.045))
                d_b = float(rng.uniform(0.160, 0.240))
                cad_a = cad_b = 0.020
            else:
                d_a = d_b = 0.040
                cad_a = 0.010  # 100 Hz dense chunk
                cad_b = 0.050  # 20 Hz coarse chunk

            for j in range(horizon):
                t_aj = int(t_dec[i]) + int(round((d_a + j * cad_a) * NS_PER_S))
                t_bj = int(t_dec[i]) + int(round((d_b + j * cad_b) * NS_PER_S))
                t_act_a[i, j] = t_aj
                t_act_b[i, j] = t_bj
                tgt_a[i, j, 0:2] = pts[-1] + v * ((t_aj - t_last_ns) * 1e-9)
                tgt_b[i, j, 0:2] = pts[-1] + v * ((t_bj - t_last_ns) * 1e-9)

            true_age_a[i] = age_s * 1000.0
            true_age_b[i] = age_s * 1000.0
            true_dt_a[i] = dt * 1000.0
            true_dt_b[i] = dt * 1000.0

    batch_a = _pack_batch(
        obs_tokens=obs_tokens.copy(),
        obs_times_ns=t_obs_a,
        obs_modality=obs_mod.copy(),
        obs_valid=obs_valid.copy(),
        t_decide_ns=t_dec.copy(),
        action_times_ns=t_act_a,
        action_targets=tgt_a,
        action_valid=act_valid.copy(),
        pnow=pnow.copy(),
        nominal_delay_ns=nom_delay_ns.copy(),
        history_horizon_ns=hist_horizon_ns.copy(),
        episode_ids=eps_a,
        true_physical_targets={
            "true_age_ms": true_age_a,
            "true_dt_ms": true_dt_a,
            "true_cross_modal_skew_ms": true_skew_a,
        },
        task_name=task_name,
    )
    batch_b = _pack_batch(
        obs_tokens=obs_tokens.copy(),
        obs_times_ns=t_obs_b,
        obs_modality=obs_mod.copy(),
        obs_valid=obs_valid.copy(),
        t_decide_ns=t_dec.copy(),
        action_times_ns=t_act_b,
        action_targets=tgt_b,
        action_valid=act_valid.copy(),
        pnow=pnow.copy(),
        nominal_delay_ns=nom_delay_ns.copy(),
        history_horizon_ns=hist_horizon_ns.copy(),
        episode_ids=eps_b,
        true_physical_targets={
            "true_age_ms": true_age_b,
            "true_dt_ms": true_dt_b,
            "true_cross_modal_skew_ms": true_skew_b,
        },
        task_name=task_name,
    )
    stats = assert_strict_twin_identifiability(batch_a, batch_b)
    return TwinPairDataset(
        task_name=task_name,
        batch_a=batch_a,
        batch_b=batch_b,
        bayes_blind_rmse=stats["bayes_blind_rmse"],
        mean_action_separation=stats["mean_action_separation"],
        meta={"n_pairs": n_pairs, "n_obs": n_obs, "horizon": horizon, "seed": seed},
    )


class OracleAnalyticPolicy:
    """Closed-form physical oracle reading ONLY ``batch`` tokens & timestamps (zero hidden truth).

    Used as the automated calibration ruler for ``CF-0..CF-5`` and twin benchmarks.
    """

    def __init__(self, task_name: str) -> None:
        self.task_name = task_name

    @torch.no_grad()
    def predict_chunk(
        self, batch: PhysicalTimeBatch, *, steps: int | None = None
    ) -> tuple[Tensor, dict[str, Any]]:
        b = batch.batch_size
        h = batch.horizon
        pred = torch.zeros(b, h, ACT_DIM, dtype=torch.float32, device=batch.device)
        obs_t = batch.obs_rel_times_s.to(torch.float64)
        act_t = batch.action_rel_times_s.to(torch.float64)

        if self.task_name == "T2b_cross_modal_skew":
            for bi in range(b):
                valid = batch.obs_valid[bi]
                p_idx = (valid & (batch.obs_modality[bi] == int(Modality.POS))).nonzero(as_tuple=False).squeeze(-1)
                f_idx = (valid & (batch.obs_modality[bi] == int(Modality.FORCE))).nonzero(as_tuple=False).squeeze(-1)
                t_pos = float(obs_t[bi, p_idx[-1]].item())
                t_f = float(obs_t[bi, f_idx[-1]].item())
                f_norm = float(batch.obs_tokens[bi, f_idx[-1], 0].item())
                skew = t_f - t_pos
                val = f_norm * math.tanh(skew / 0.05)
                pred[bi, :, 2] = float(val)
            return pred, {}

        # Velocity-extrapolation family (T1, T1-NonUniform, T2a, T3a, T3b, T_scale_*)
        for bi in range(b):
            v_idx = batch.obs_valid[bi].nonzero(as_tuple=False).squeeze(-1)
            i1, i2 = int(v_idx[-2].item()), int(v_idx[-1].item())
            p1 = batch.obs_tokens[bi, i1, 17:19].to(torch.float64)
            p2 = batch.obs_tokens[bi, i2, 17:19].to(torch.float64)
            dt = max(float((obs_t[bi, i2] - obs_t[bi, i1]).item()), 1e-6)
            vel = (p2 - p1) / dt
            for j in range(h):
                el = float((act_t[bi, j] - obs_t[bi, i2]).item())
                pred[bi, j, 0:2] = (p2 + vel * el).to(torch.float32)
        return pred, {}


def evaluate_twin_pair_metrics(
    pred_a: Tensor,
    pred_b: Tensor,
    twins: TwinPairDataset,
    *,
    tol_frac: float = 0.25,
) -> dict[str, float]:
    """Compute RMSE, ratio vs Bayes-blind floor, and Twin Disambiguation Accuracy."""
    mask = twins.batch_a.action_valid.unsqueeze(1).expand_as(pred_a).to(torch.float64)
    denom = float(mask.sum().clamp(min=1.0).item())
    pa = pred_a.to(torch.float64)
    pb = pred_b.to(torch.float64)
    ta = twins.batch_a.action_targets.to(torch.float64)
    tb = twins.batch_b.action_targets.to(torch.float64)

    mse = 0.5 * (
        float((((pa - ta) ** 2) * mask).sum().item() / denom)
        + float((((pb - tb) ** 2) * mask).sum().item() / denom)
    )
    rmse = math.sqrt(mse)

    # Per-pair disambiguation: direction aligns AND both branches within tol_frac * sep
    n_pairs = pa.shape[0]
    disambig = 0
    for i in range(n_pairs):
        m_i = mask[i] > 0.5
        da = (pa[i] - ta[i])[m_i]
        db = (pb[i] - tb[i])[m_i]
        sep_vec = (ta[i] - tb[i])[m_i]
        pred_vec = (pa[i] - pb[i])[m_i]
        sep_norm = float(torch.linalg.norm(sep_vec).item())
        dir_ok = float(torch.dot(pred_vec, sep_vec).item()) > 0.0
        err_a = float(torch.linalg.norm(da).item())
        err_b = float(torch.linalg.norm(db).item())
        if dir_ok and err_a <= tol_frac * sep_norm and err_b <= tol_frac * sep_norm:
            disambig += 1

    return {
        "rmse": round(rmse, 6),
        "bayes_blind_rmse": round(twins.bayes_blind_rmse, 6),
        "rmse_over_bayes_floor": round(rmse / max(twins.bayes_blind_rmse, 1e-8), 4),
        "twin_disambiguation_acc": round(disambig / max(n_pairs, 1), 4),
    }
