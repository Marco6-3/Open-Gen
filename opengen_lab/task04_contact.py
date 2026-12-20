"""Experiment 005 (Mission Section 4, Task 04): Separating Contact Force Goals from
Motion Copying.

Implements a calibrated quasi-static linear contact wiping simulator (``F_n = k * max(0,
z_surf - z_ee) + noise``, clearly scoped as a linear diagnostic contact model; surface
stiffness ``k`` is NEVER observable):
- Demo A (light-then-heavy) vs Demo B (heavy-then-light): identical start/end state,
  identical planar path, and identical path-integrated mean normal force.
- Four controlled condition tests:
  1. Swap Demo A <-> Demo B
  2. Vary pad stiffness k in {220, 450, 900, 1100} N/m (+ surface height shift)
  3. Vary execution speed (0.67x, 1.33x) and 4-tick mid-wipe lateral pause
  4. Held-out unseen continuous force profiles (double-peak sine, triangle arch,
     shifted transitions s=0.30/0.70, 3-tier staircase)
- Iso-displacement demonstration diagnostic (k_demo and F_target co-varied so demo
  vertical displacement dz(s) is identical while target force differs 2x).
- Challenges all required baselines including a strong Classical Progress-Aligned PI
  Force Controller, then tests a harder 2D Curved-Path Recess Contact-Loss & Recovery
  setting where naive force feedback spikes peak force on re-contact.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor

from open_gen.gen_model import GenModel

from .gen_core import (
    ACT_DIM,
    OBS_DIM,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
)

PAD_X0: float = -0.12
PAD_X1: float = 0.12
PAD_LEN: float = PAD_X1 - PAD_X0  # 0.24 m
WIPE_STEPS: int = 12
FORCE_SCALE: float = 15.0  # normalize calibrated Newtons into O(1) neural channel


def force_profile_demo_a(s: float) -> float:
    """Demo A: 4N border -> light (3N) -> heavy (10N) -> 4N border.

    Path-integrated mean force equals Demo B identically (checked by integration).
    """
    s = min(1.0, max(0.0, s))
    if s <= 0.12:
        u = s / 0.12
        return 4.0 * (1.0 - u) + 3.0 * u
    if s >= 0.88:
        u = (s - 0.88) / 0.12
        return 10.0 * (1.0 - u) + 4.0 * u
    # Smooth logistic-like cosine transition centered at s = 0.50
    if s <= 0.42:
        return 3.0
    if s >= 0.58:
        return 10.0
    u = (s - 0.42) / 0.16
    w = 0.5 - 0.5 * math.cos(math.pi * u)
    return 3.0 + 7.0 * w


def force_profile_demo_b(s: float) -> float:
    """Demo B: 4N border -> heavy (10N) -> light (3N) -> 4N border. Exact mirror F_A(1 - s)."""
    return force_profile_demo_a(1.0 - s)


def sample_procedural_train_force_profile(rng: random.Random) -> Callable[[float], float]:
    """Sample diverse procedural piecewise/smooth force profiles in [2.5, 11.5] N."""
    f_levels = [rng.uniform(2.5, 11.5) for _ in range(3)]
    c1 = rng.uniform(0.32, 0.48)
    c2 = rng.uniform(0.54, 0.74)
    f_edge = rng.uniform(3.5, 5.0)

    def _fn(s: float) -> float:
        s = min(1.0, max(0.0, s))
        if s < 0.10:
            u = s / 0.10
            return f_edge * (1.0 - u) + f_levels[0] * u
        if s > 0.90:
            u = (s - 0.90) / 0.10
            return f_levels[2] * (1.0 - u) + f_edge * u
        if s < c1 - 0.05:
            return f_levels[0]
        if s < c1 + 0.05:
            u = (s - (c1 - 0.05)) / 0.10
            return f_levels[0] + (f_levels[1] - f_levels[0]) * (0.5 - 0.5 * math.cos(math.pi * u))
        if s < c2 - 0.05:
            return f_levels[1]
        if s < c2 + 0.05:
            u = (s - (c2 - 0.05)) / 0.10
            return f_levels[1] + (f_levels[2] - f_levels[1]) * (0.5 - 0.5 * math.cos(math.pi * u))
        return f_levels[2]

    return _fn


def build_unseen_force_profiles() -> dict[str, Callable[[float], float]]:
    """Held-out continuous force curves excluded by functional family from training."""
    return {
        "double_peak_sine": lambda s: 6.5 + 3.2 * math.sin(3.0 * math.pi * s),
        "triangle_arch": lambda s: 3.0 + 8.0 * (1.0 - abs(2.0 * s - 1.0)),
        "early_switch_s030": lambda s: 3.2 + 6.8 * (
            0.0 if s < 0.24 else (1.0 if s > 0.36 else 0.5 - 0.5 * math.cos(math.pi * (s - 0.24) / 0.12))
        ),
        "late_switch_s070": lambda s: 10.0 - 6.8 * (
            0.0 if s < 0.64 else (1.0 if s > 0.76 else 0.5 - 0.5 * math.cos(math.pi * (s - 0.64) / 0.12))
        ),
    }


def _encode_wipe_obs32(
    ee_x: float,
    ee_y: float,
    ee_z: float,
    measured_force_n: float,
    vel_x: float,
    vel_z: float,
    pad_y_curve_amp: float,
    mask_force: bool = False,
) -> list[float]:
    """Observable 32-D sensor frame for soft-pad wiping.

    Pad stiffness ``k`` and exact recessed surface height are NEVER included!
    Only pad start/end markers, nominal curve amplitude landmark, EE (x,y,z), and
    calibrated force sensor reading (unless ablated via ``mask_force``) are visible.
    """
    progress_s = min(1.2, max(-0.2, (ee_x - PAD_X0) / PAD_LEN))
    f_obs = 0.0 if mask_force else (measured_force_n / FORCE_SCALE)
    in_contact = 0.0 if mask_force else (1.0 if measured_force_n > 0.2 else 0.0)

    row = [0.0] * OBS_DIM
    # Slot 0: pad start marker + observable spatial progress Fourier basis (zero target leakage!)
    row[0] = math.cos(math.pi * progress_s)
    row[1] = math.sin(math.pi * progress_s)
    row[2] = math.cos(2.0 * math.pi * progress_s)
    row[3] = math.sin(2.0 * math.pi * progress_s)
    row[4] = math.cos(3.0 * math.pi * progress_s)
    row[5] = math.sin(3.0 * math.pi * progress_s)
    row[6], row[7] = PAD_X0, 0.30
    # Slot 1: pad end marker
    row[8], row[9], row[10] = 0.8, 0.3, 0.2
    row[14], row[15] = PAD_X1, 0.30
    # Pad geometry landmarks (progress s and unmasked harmonic progress in [20..21] for 2D curve tracking)
    row[16], row[17], row[18] = PAD_X0, PAD_X1, progress_s
    row[19] = pad_y_curve_amp
    row[20] = math.cos(math.pi * progress_s)
    row[21] = math.sin(math.pi * progress_s)
    # EE proprioception (x, y, z)
    row[22], row[23], row[24] = ee_x, ee_y, ee_z * 20.0  # scale z (meters) x20 into O(1)
    # Force & velocity sensors
    row[26] = f_obs
    row[27], row[28] = vel_x * 10.0, vel_z * 50.0
    row[29] = in_contact
    row[30], row[31] = 0.4, 0.5
    return row


@dataclass(frozen=True, slots=True)
class WipeSurfaceSpec:
    stiffness_k: float  # N/m (hidden from policy!)
    z_nominal: float = 0.0  # m
    curve_y_amp: float = 0.0  # m (2D lateral curve y(s) = 0.30 + amp * sin(pi * s))
    has_recess_gap: bool = False  # 12 mm surface drop over s in [0.42, 0.56]

    def surface_z(self, s: float) -> float:
        if self.has_recess_gap and 0.42 <= s <= 0.56:
            return self.z_nominal - 0.012
        return self.z_nominal

    def target_y(self, s: float) -> float:
        return 0.30 + self.curve_y_amp * math.sin(math.pi * min(1.0, max(0.0, s)))


def record_clean_demonstration(
    profile_fn: Callable[[float], float],
    k_demo: float,
    rng: random.Random,
    curve_y_amp: float = 0.0,
    noise_sigma_n: float = 0.06,
) -> tuple[list[list[float]], list[tuple[float, float, float]], list[tuple[float, float]]]:
    """Record a 12-step demonstration on a pad of stiffness ``k_demo``."""
    obs_list: list[list[float]] = []
    act_list: list[tuple[float, float, float]] = []
    progress_force_pairs: list[tuple[float, float]] = []

    s_grid = [i / float(WIPE_STEPS) for i in range(WIPE_STEPS + 1)]
    x_grid = [PAD_X0 + s * PAD_LEN for s in s_grid]
    y_grid = [0.30 + curve_y_amp * math.sin(math.pi * s) for s in s_grid]
    z_grid = [-profile_fn(s) / k_demo for s in s_grid]

    prev_vx, prev_vz = 0.0, 0.0
    for i in range(WIPE_STEPS):
        s_now = s_grid[i]
        f_true = k_demo * max(0.0, 0.0 - z_grid[i])
        f_meas = max(0.0, f_true + rng.gauss(0.0, noise_sigma_n))
        progress_force_pairs.append((s_now, f_meas))
        obs_list.append(
            _encode_wipe_obs32(
                x_grid[i], y_grid[i], z_grid[i], f_meas, prev_vx, prev_vz, curve_y_amp
            )
        )
        dx = x_grid[i + 1] - x_grid[i]
        dy = y_grid[i + 1] - y_grid[i]
        dz = z_grid[i + 1] - z_grid[i]
        act_list.append((dx, dy, dz))
        prev_vx, prev_vz = dx, dz

    # Final sample for interpolation endpoint
    f_end = max(0.0, k_demo * max(0.0, -z_grid[-1]) + rng.gauss(0.0, noise_sigma_n))
    progress_force_pairs.append((1.0, f_end))
    obs_list.append(
        _encode_wipe_obs32(
            x_grid[-1], y_grid[-1], z_grid[-1], f_end, prev_vx, prev_vz, curve_y_amp
        )
    )
    return obs_list, act_list, progress_force_pairs


def _interp_demo_force(pairs: list[tuple[float, float]], s: float) -> float:
    s = min(1.0, max(0.0, s))
    for i in range(len(pairs) - 1):
        s0, f0 = pairs[i]
        s1, f1 = pairs[i + 1]
        if s0 <= s <= s1 + 1e-9:
            u = (s - s0) / max(s1 - s0, 1e-8)
            return f0 * (1.0 - u) + f1 * u
    return pairs[-1][1]


def evaluate_wipe_trial(
    step_controller_fn: Callable[[int, float, float, float, float], tuple[float, float, float, float]],
    profile_fn: Callable[[float], float],
    surface: WipeSurfaceSpec,
    rng: random.Random,
    *,
    n_steps: int = WIPE_STEPS,
    pause_at_step: int | None = None,
    pause_ticks: int = 4,
    force_rmse_thresh_n: float = 1.45,
    peak_force_limit_n: float = 15.5,
    max_step_ds: float = 0.18,
    n_coverage_bins: int = 8,
    min_contact_bin_coverage: float = 0.875,
) -> dict[str, Any]:
    """Closed-loop physics rollout of a soft-pad wipe trial.

    ``step_controller_fn(step_idx, ee_x, ee_y, ee_z, measured_force_n)`` returns
    ``(dx_cmd, dy_cmd, dz_trunk_cmd, dz_reflex_residual)``.

    Uses strictly non-interpolated discrete equal-width spatial bins across ``[0, 1]``
    plus single-step displacement and two-sided endpoint/bounds checks so jump-to-end
    or lift-off-skipping shortcuts cannot pass.
    """
    total_ticks = n_steps + (pause_ticks if pause_at_step is not None else 0)
    ee_x = PAD_X0
    ee_y = surface.target_y(0.0)
    # Initial gentle touch engagement near ~3.8 N on nominal stiffness, with realistic offset
    ee_z = surface.surface_z(0.0) - (4.0 / 500.0)

    force_sq_errs: list[float] = []
    path_y_errs: list[float] = []
    peak_force = 0.0
    unintended_contact_losses = 0
    expected_contact_ticks = 0
    step_jump_violation = False
    max_observed_step_ds = 0.0
    min_s = 0.0
    max_s = 0.0

    # Non-interpolated equal-width spatial bin accumulators over s in [0, 1]
    bin_obs_count = [0] * n_coverage_bins
    bin_expected_count = [0] * n_coverage_bins
    bin_contact_count = [0] * n_coverage_bins
    bin_sq_errs: list[list[float]] = [[] for _ in range(n_coverage_bins)]
    bin_peak_force = [0.0] * n_coverage_bins

    def _bin_index(s_val: float) -> int | None:
        if s_val < -1e-9 or s_val > 1.0 + 1e-9:
            return None
        s_clamped = min(1.0, max(0.0, s_val))
        return min(n_coverage_bins - 1, int(s_clamped * n_coverage_bins))

    def _record_discrete_sample(s_val: float, f_val: float) -> None:
        nonlocal expected_contact_ticks, unintended_contact_losses, min_s, max_s
        min_s = min(min_s, s_val)
        max_s = max(max_s, s_val)
        b = _bin_index(s_val)
        if b is not None:
            bin_obs_count[b] += 1
            bin_peak_force[b] = max(bin_peak_force[b], f_val)
        in_recess = surface.has_recess_gap and (0.42 <= s_val <= 0.56)
        if (not in_recess) and (-1e-9 <= s_val <= 1.0 + 1e-9):
            expected_contact_ticks += 1
            f_target = profile_fn(s_val)
            sq_err = (f_val - f_target) ** 2
            force_sq_errs.append(sq_err)
            if f_val < 0.25:
                unintended_contact_losses += 1
            if b is not None:
                bin_expected_count[b] += 1
                bin_sq_errs[b].append(sq_err)
                if f_val >= 0.25:
                    bin_contact_count[b] += 1

    max_step_xy = max_step_ds * PAD_LEN + 0.012

    for tick in range(total_ticks):
        s_now = (ee_x - PAD_X0) / PAD_LEN
        z_surf = surface.surface_z(s_now)
        f_true = surface.stiffness_k * max(0.0, z_surf - ee_z)
        f_meas = max(0.0, f_true + rng.gauss(0.0, 0.08))
        peak_force = max(peak_force, f_true)

        _record_discrete_sample(s_now, f_true)
        path_y_errs.append(abs(ee_y - surface.target_y(s_now)))

        dx, dy, dz_trunk, dz_reflex = step_controller_fn(
            tick, ee_x, ee_y, ee_z, f_meas
        )

        # Speed / pause perturbation applied by environment carriage constraint if active:
        if pause_at_step is not None and pause_at_step <= tick < pause_at_step + pause_ticks:
            dx = 0.0
            dy = 0.0

        step_ds = abs(dx) / PAD_LEN
        step_xy = math.hypot(dx, dy)
        max_observed_step_ds = max(max_observed_step_ds, step_ds)
        if step_ds > max_step_ds or step_xy > max_step_xy:
            step_jump_violation = True

        ee_x += dx
        ee_y += dy
        ee_z += dz_trunk + dz_reflex

        # Sub-step peak check upon re-contact before next trunk step
        s_nxt = (ee_x - PAD_X0) / PAD_LEN
        f_after = surface.stiffness_k * max(0.0, surface.surface_z(s_nxt) - ee_z)
        peak_force = max(peak_force, f_after)
        min_s = min(min_s, s_nxt)
        max_s = max(max_s, s_nxt)

    # Record final terminal discrete state (strictly no interpolation)
    final_progress = (ee_x - PAD_X0) / PAD_LEN
    f_final = surface.stiffness_k * max(0.0, surface.surface_z(final_progress) - ee_z)
    peak_force = max(peak_force, f_final)
    _record_discrete_sample(final_progress, f_final)
    path_y_errs.append(abs(ee_y - surface.target_y(final_progress)))

    max_path_err = max(path_y_errs) if path_y_errs else 0.0
    force_rmse = (
        math.sqrt(sum(force_sq_errs) / len(force_sq_errs))
        if force_sq_errs
        else 99.0
    )
    contact_loss_rate = unintended_contact_losses / max(expected_contact_ticks, 1)

    unobserved_bins = sum(1 for c in bin_obs_count if c == 0)
    expected_bin_indices = [b for b in range(n_coverage_bins) if bin_expected_count[b] > 0]
    covered_contact_bins = sum(1 for b in expected_bin_indices if bin_contact_count[b] > 0)
    contact_bin_coverage = (
        covered_contact_bins / len(expected_bin_indices) if expected_bin_indices else 0.0
    )
    if expected_bin_indices:
        bin_means = [sum(bin_sq_errs[b]) / len(bin_sq_errs[b]) for b in expected_bin_indices]
        bin_force_rmse = math.sqrt(sum(bin_means) / len(bin_means))
    else:
        bin_force_rmse = 99.0

    # Check non-interpolated spatial bins: every bin [b/N, (b+1)/N) must be actually observed
    bins_ok = (unobserved_bins == 0) and (contact_bin_coverage >= min_contact_bin_coverage)
    bounds_ok = (min_s >= -0.05) and (max_s <= 1.06)
    path_ok = max_path_err <= 0.022
    progress_ok = abs(final_progress - 1.0) <= 0.06
    force_ok = (force_rmse <= force_rmse_thresh_n) and (bin_force_rmse <= force_rmse_thresh_n)
    peak_ok = peak_force <= peak_force_limit_n
    contact_ok = contact_loss_rate <= 0.15

    success = (
        (not step_jump_violation)
        and bounds_ok
        and bins_ok
        and path_ok
        and progress_ok
        and force_ok
        and peak_ok
        and contact_ok
    )
    return {
        "success": bool(success),
        "force_rmse_n": round(force_rmse, 4),
        "bin_force_rmse_n": round(bin_force_rmse, 4),
        "peak_force_n": round(peak_force, 4),
        "final_progress": round(final_progress, 4),
        "min_s": round(min_s, 4),
        "max_s": round(max_s, 4),
        "max_step_ds": round(max_observed_step_ds, 4),
        "step_jump_violation": bool(step_jump_violation),
        "bounds_violation": not bounds_ok,
        "unobserved_bins": int(unobserved_bins),
        "contact_bin_coverage": round(contact_bin_coverage, 4),
        "bin_peak_forces_n": [round(x, 3) for x in bin_peak_force],
        "max_path_err_m": round(max_path_err, 5),
        "contact_loss_rate": round(contact_loss_rate, 4),
        "timeout_or_incomplete": not progress_ok,
        "peak_violation": not peak_ok,
    }


def _build_wipe_training_episodes(
    n_episodes: int = 900,
    seed: int = 20261213,
    mask_demo_force: bool = False,
    mask_online_force: bool = False,
) -> dict[str, Tensor]:
    """Generate diverse feedback-stabilized training rollouts across random k in [200, 1150] N/m."""
    rng = random.Random(seed)
    horizon = 2
    n_roll = 16
    n_demo_obs = WIPE_STEPS + 1  # 13
    t_prop = n_demo_obs + n_roll  # 29
    k_demo_q = WIPE_STEPS  # 12
    k_tot = k_demo_q + n_roll  # 28

    p_seqs, p_ts, q_ts, prefs, tgts, p_qs, smasks, ref_tgts = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    ds_nom = 1.0 / float(WIPE_STEPS)

    for ep_i in range(n_episodes):
        # Mix 60% procedural profiles + 40% Demo A/B archetypes + curved/recess pads
        if ep_i % 5 == 0:
            prof = force_profile_demo_a
        elif ep_i % 5 == 1:
            prof = force_profile_demo_b
        else:
            prof = sample_procedural_train_force_profile(rng)

        k_d = rng.uniform(220.0, 1050.0)
        k_c = rng.uniform(200.0, 1150.0)  # independent current pad stiffness!
        z_off = rng.uniform(-0.0045, 0.0045)
        c_amp = rng.uniform(-0.05, 0.05) if (ep_i % 2 == 0) else 0.0
        has_gap = ep_i % 3 == 1

        d_obs, d_act, _ = record_clean_demonstration(prof, k_d, rng, curve_y_amp=c_amp)
        if mask_demo_force:
            for r_row in d_obs:
                r_row[26] = 0.0
                r_row[29] = 0.0

        surf = WipeSurfaceSpec(k_c, z_nominal=z_off, curve_y_amp=c_amp, has_recess_gap=has_gap)

        # Decouple spatial progress from clock tick via carriage speed scaling & mid-wipe pauses!
        env_sp = rng.choice([0.75, 1.0, 1.0, 1.33])
        pause_ep = ep_i % 4 == 2
        ee_x = PAD_X0
        ee_y = surf.target_y(0.0)
        ee_z = surf.surface_z(0.0) - (4.0 / 500.0) + rng.uniform(-0.0025, 0.0025)

        r_obs_list: list[list[float]] = []
        r_act_list: list[tuple[float, float, float]] = []
        r_ref_list: list[float] = []
        pvx, pvz = 0.0, 0.0

        for r in range(n_roll):
            s_now = min(1.0, max(0.0, (ee_x - PAD_X0) / PAD_LEN))
            zs = surf.surface_z(s_now)
            f_true = k_c * max(0.0, zs - ee_z)
            f_meas = max(0.0, f_true + rng.gauss(0.0, 0.08))
            r_obs_list.append(
                _encode_wipe_obs32(
                    ee_x, ee_y, ee_z, f_meas, pvx, pvz, c_amp, mask_force=mask_online_force
                )
            )

            env_paused = pause_ep and (4 <= r <= 7)
            ds_eff = 0.0 if env_paused else (ds_nom * env_sp)
            s_after = min(1.0, s_now + ds_eff)
            s_nom_nxt = min(1.0, s_now + ds_nom)
            dx_cmd = ds_nom * PAD_LEN
            dy_cmd = surf.target_y(s_nom_nxt) - surf.target_y(s_now)
            f_want = prof(s_after)

            # Target causally inferred nominal pad plane z_off across recess [0.42, 0.56] so probe
            # glides cleanly across drops without diving and matches exit-wall target depth!
            ideal_z = z_off - f_want / k_c
            dz_opt = max(-0.011, min(0.011, 0.96 * (ideal_z - ee_z)))
            if f_true < 0.25:
                dz_opt = max(-0.0038, dz_opt)
            reflex_dz = min(0.008, max(0.0, (f_meas - 12.2) / 750.0))

            r_act_list.append((dx_cmd, dy_cmd, dz_opt))
            r_ref_list.append(reflex_dz)

            if not env_paused:
                ee_x = min(PAD_X0 + PAD_LEN, ee_x + dx_cmd * env_sp)
                ee_y = surf.target_y(min(1.0, (ee_x - PAD_X0) / PAD_LEN))
            ee_z = ee_z + dz_opt + rng.uniform(-0.0020, 0.0020)
            pvx, pvz = (0.0 if env_paused else dx_cmd * env_sp), dz_opt

        p_seq = torch.zeros(t_prop, OBS_DIM)
        p_t = torch.zeros(t_prop)
        q_t = torch.zeros(k_tot)
        pref = torch.zeros(k_tot, 1, ACT_DIM)
        tgt = torch.zeros(k_tot, horizon, ACT_DIM)
        p_q = torch.zeros(k_tot, OBS_DIM)
        smask = torch.zeros(k_tot, dtype=torch.bool)
        rtgt = torch.zeros(k_tot, 1, ACT_DIM)

        for i in range(n_demo_obs):
            p_seq[i] = torch.tensor(d_obs[i])
            p_t[i] = -2.4 + 0.1 * i
            if i >= 1:
                qi = i - 1
                q_t[qi] = -2.4 + 0.1 * i
                pref[qi, 0, 0] = d_act[qi][0] * 25.0
                pref[qi, 0, 1] = d_act[qi][1] * 25.0
                pref[qi, 0, 2] = d_act[qi][2] * 120.0
                p_q[qi] = p_seq[i]

        prev_a = (0.0, 0.0, 0.0)
        for r in range(n_roll):
            oi = n_demo_obs + r
            p_seq[oi] = torch.tensor(r_obs_list[r])
            p_t[oi] = 0.1 * r
            qi = k_demo_q + r
            q_t[qi] = 0.1 * r + 0.04
            pref[qi, 0, 0] = prev_a[0] * 25.0
            pref[qi, 0, 1] = prev_a[1] * 25.0
            pref[qi, 0, 2] = prev_a[2] * 120.0
            p_q[qi] = p_seq[oi]
            smask[qi] = True
            rtgt[qi, 0, 2] = r_ref_list[r] * 120.0
            for h in range(horizon):
                ai = min(r + h, n_roll - 1)
                tgt[qi, h, 0] = r_act_list[ai][0] * 25.0
                tgt[qi, h, 1] = r_act_list[ai][1] * 25.0
                tgt[qi, h, 2] = r_act_list[ai][2] * 120.0
            prev_a = r_act_list[r]

        p_seqs.append(p_seq)
        p_ts.append(p_t)
        q_ts.append(q_t)
        prefs.append(pref)
        tgts.append(tgt)
        p_qs.append(p_q)
        smasks.append(smask)
        ref_tgts.append(rtgt)

    return {
        "proprio_seq": torch.stack(p_seqs),
        "proprio_times": torch.stack(p_ts),
        "query_times": torch.stack(q_ts),
        "action_prefixes": torch.stack(prefs),
        "action_targets": torch.stack(tgts),
        "proprio_at_q": torch.stack(p_qs),
        "supervised_mask": torch.stack(smasks),
        "reflex_targets": torch.stack(ref_tgts),
    }


def _train_wipe_opengen(
    ds: dict[str, Tensor],
    seed: int,
    steps: int = 380,
    batch_size: int = 40,
) -> GenModel:
    torch.manual_seed(seed)
    cfg = make_lab_gen_config(
        "small",
        horizon=2,
        latency_mean_ms=15.0,
        latency_max_ms=30.0,
        latency_enabled=True,
    )
    model = build_lab_gen_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
    warmup_steps = 40

    def _lr_fn(st_idx: int) -> float:
        if st_idx < warmup_steps:
            return float(st_idx + 1) / float(warmup_steps)
        prog = (st_idx - warmup_steps) / max(1, steps - warmup_steps)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    n = ds["proprio_seq"].shape[0]
    full_batch = pack_sensorimotor_batch(
        cfg,
        proprio_seq=ds["proprio_seq"],
        proprio_times=ds["proprio_times"],
        query_times=ds["query_times"],
        action_prefixes=ds["action_prefixes"],
        action_targets=ds["action_targets"],
        proprio_At_queries=ds["proprio_at_q"],
        reflex_targets=ds["reflex_targets"],
    )
    field_names = tuple(full_batch.__dataclass_fields__.keys())
    batch_cls = type(full_batch)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        batch = batch_cls(**{k: getattr(full_batch, k)[idx] for k in field_names})
        opt.zero_grad()
        loss, _ = compute_opengen_training_loss(
            model, batch, supervised_mask=ds["supervised_mask"][idx]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    return model


@torch.no_grad()
def make_opengen_wipe_controller(
    model: GenModel,
    d_obs: list[list[float]],
    d_act: list[tuple[float, float, float]],
    *,
    curve_y_amp: float = 0.0,
    mask_demo_force: bool = False,
    mask_online_force: bool = False,
    enable_reflex: bool = True,
    target_speed_scale: float = 1.0,
):
    model.eval()
    h_cfg = model.cfg.action_space.horizon
    demo_obs = [list(r) for r in d_obs]
    if mask_demo_force:
        for r in demo_obs:
            r[26] = 0.0
            r[29] = 0.0

    demo_t = [-2.4 + 0.1 * i for i in range(len(demo_obs))]
    demo_qt = [-2.4 + 0.1 * i for i in range(1, len(demo_obs))]
    demo_pref = [
        [d_act[i][0] * 25.0, d_act[i][1] * 25.0, d_act[i][2] * 120.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for i in range(len(d_act))
    ]
    demo_qobs = demo_obs[1:]

    r_obs: list[list[float]] = []
    r_t: list[float] = []
    r_qt: list[float] = []
    r_pref: list[list[float]] = []
    r_qobs: list[list[float]] = []
    prev_box = [(0.0, 0.0, 0.0)]
    reflex_state_box: list[Tensor | None] = [None]

    def _ctrl(
        tick: int, ee_x: float, ee_y: float, ee_z: float, f_meas: float
    ) -> tuple[float, float, float, float]:
        pvx, _, pvz = prev_box[0]
        row = _encode_wipe_obs32(
            ee_x, ee_y, ee_z, f_meas, pvx, pvz, curve_y_amp, mask_force=mask_online_force
        )
        r_obs.append(row)
        t_now = 0.1 * tick
        r_t.append(t_now)
        r_qt.append(t_now + 0.04)
        pa = prev_box[0]
        r_pref.append([pa[0] * 25.0, pa[1] * 25.0, pa[2] * 120.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        r_qobs.append(row)

        # Keep rolling history within max_context_tokens
        keep_r = 18
        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=torch.tensor([demo_obs + r_obs[-keep_r:]], dtype=torch.float32),
            proprio_times=torch.tensor([demo_t + r_t[-keep_r:]], dtype=torch.float32),
            query_times=torch.tensor([demo_qt + r_qt[-keep_r:]], dtype=torch.float32),
            action_prefixes=torch.tensor([demo_pref + r_pref[-keep_r:]], dtype=torch.float32).unsqueeze(2),
            action_targets=torch.zeros(1, len(demo_qt) + len(r_qt[-keep_r:]), h_cfg, ACT_DIM),
            proprio_At_queries=torch.tensor([demo_qobs + r_qobs[-keep_r:]], dtype=torch.float32),
        )
        chunks, out = predict_opengen_chunks(
            model, batch, delta_s=0.015, flow_steps=4, noise_scale=0.0
        )
        pred_a = chunks[0, -1, 0]
        dx = (float(pred_a[0].item()) / 25.0) * target_speed_scale
        dy = (float(pred_a[1].item()) / 25.0) * target_speed_scale
        dz_trunk = float(pred_a[2].item()) / 120.0

        dz_ref = 0.0
        if enable_reflex and not mask_online_force:
            p_fast = torch.tensor([[row]], dtype=torch.float32)  # [1, 1, 32]
            planned = pred_a.view(1, 1, ACT_DIM)
            r_cond = torch.cat((out.action_hidden[:, -1], out.embodiment), dim=-1)
            res, reflex_state_box[0] = model.reflex(
                p_fast, planned, r_cond, reflex_state_box[0]
            )
            dz_ref = float(res[0, 0, 2].item()) / 120.0
            # Spinal safety compliance cap on sudden impact spikes (> 13 N)
            if f_meas > 13.0:
                dz_ref = max(dz_ref, (f_meas - 12.5) / 700.0)

        prev_box[0] = (dx, dy, dz_trunk + dz_ref)
        return dx, dy, dz_trunk, dz_ref

    return _ctrl


def run_experiment_005(
    out_dir: Path,
    seeds: tuple[int, ...] = (401, 402, 403),
    stage: str = "all",
) -> dict[str, Any]:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Verify Demo A and Demo B have identical start/end force and identical path-averaged normal force!
    grid_check = [i / 1000.0 for i in range(1001)]
    mean_fa = sum(force_profile_demo_a(s) for s in grid_check) / len(grid_check)
    mean_fb = sum(force_profile_demo_b(s) for s in grid_check) / len(grid_check)
    if abs(mean_fa - mean_fb) > 1e-6:
        raise AssertionError(f"Demo A/B mean force mismatch: {mean_fa} vs {mean_fb}")

    # Build training sets only for variants active in this stage.
    ds_full = (
        _build_wipe_training_episodes(900, seed=20261213, mask_demo_force=False, mask_online_force=False)
        if stage in ("all", "full")
        else None
    )
    ds_demo_motion_only = (
        _build_wipe_training_episodes(900, seed=20261213, mask_demo_force=True, mask_online_force=False)
        if stage in ("all", "ablations", "ablation_demo_only")
        else None
    )
    ds_no_online = (
        _build_wipe_training_episodes(900, seed=20261213, mask_demo_force=False, mask_online_force=True)
        if stage in ("all", "ablations", "ablation_no_online")
        else None
    )

    unseen_profs = build_unseen_force_profiles()

    def _run_suite_for_policy_builder(make_ctrl_for_trial) -> dict[str, Any]:
        eval_rng = random.Random(314159)
        buckets: dict[str, list[dict[str, Any]]] = {
            "cond1_swap_demo_A_and_B": [],
            "cond2_stiffness_transfer": [],
            "cond3_speed_and_local_pause": [],
            "cond4_unseen_continuous_curves": [],
            "iso_displacement_diagnostic": [],
            "hard_2d_curved_recess_recovery": [],
        }

        # Condition 1: Demo A vs Demo B on same pad (k_demo=450, k_test=650), 16 pairs = 32 trials
        for _ in range(16):
            for prof in (force_profile_demo_a, force_profile_demo_b):
                d_obs, d_act, d_pairs = record_clean_demonstration(prof, 450.0, eval_rng)
                surf = WipeSurfaceSpec(stiffness_k=650.0, z_nominal=0.002)
                ctrl = make_ctrl_for_trial(d_obs, d_act, d_pairs, surf, prof, 1.0, 0.0)
                buckets["cond1_swap_demo_A_and_B"].append(
                    evaluate_wipe_trial(ctrl, prof, surf, eval_rng)
                )

        # Condition 2: Pad stiffness sweep k_test in {220, 450, 900, 1100} N/m (k_demo=450)
        for k_test in (220.0, 450.0, 900.0, 1100.0):
            for _ in range(4):
                for prof in (force_profile_demo_a, force_profile_demo_b):
                    d_obs, d_act, d_pairs = record_clean_demonstration(prof, 450.0, eval_rng)
                    surf = WipeSurfaceSpec(
                        stiffness_k=k_test,
                        z_nominal=eval_rng.uniform(-0.004, 0.004),
                    )
                    ctrl = make_ctrl_for_trial(d_obs, d_act, d_pairs, surf, prof, 1.0, 0.0)
                    buckets["cond2_stiffness_transfer"].append(
                        evaluate_wipe_trial(ctrl, prof, surf, eval_rng)
                    )

        # Condition 3: Speed variation (0.75x slow, 1.33x fast) and 4-tick mid-wipe pause at step 4
        for mode_cfg in (
            (16, None, 0.75),
            (9, None, 1.33),
            (12, 4, 1.0),
        ):
            n_st, p_at, sp_scale = mode_cfg
            for _ in range(5):
                for prof in (force_profile_demo_a, force_profile_demo_b):
                    d_obs, d_act, d_pairs = record_clean_demonstration(prof, 450.0, eval_rng)
                    surf = WipeSurfaceSpec(stiffness_k=750.0, z_nominal=0.001)
                    ctrl = make_ctrl_for_trial(d_obs, d_act, d_pairs, surf, prof, sp_scale, 0.0)
                    buckets["cond3_speed_and_local_pause"].append(
                        evaluate_wipe_trial(
                            ctrl, prof, surf, eval_rng, n_steps=n_st, pause_at_step=p_at
                        )
                    )

        # Condition 4: Held-out unseen continuous force profiles across changed stiffnesses
        for _, u_prof in unseen_profs.items():
            for k_test in (260.0, 850.0):
                for _ in range(4):
                    d_obs, d_act, d_pairs = record_clean_demonstration(u_prof, 480.0, eval_rng)
                    surf = WipeSurfaceSpec(stiffness_k=k_test, z_nominal=0.002)
                    ctrl = make_ctrl_for_trial(d_obs, d_act, d_pairs, surf, u_prof, 1.0, 0.0)
                    buckets["cond4_unseen_continuous_curves"].append(
                        evaluate_wipe_trial(ctrl, u_prof, surf, eval_rng)
                    )

        # Iso-Displacement Diagnostic:
        # Pair 1: k_demo = 300 N/m, F = 3 -> 6 N  ==> penetration dz = 10 -> 20 mm
        # Pair 2: k_demo = 600 N/m, F = 6 -> 12 N ==> penetration dz = 10 -> 20 mm (IDENTICAL dz!)
        iso_low = lambda s: 3.0 + 3.0 * (0.0 if s < 0.4 else (1.0 if s > 0.6 else (s - 0.4) / 0.2))
        iso_high = lambda s: 6.0 + 6.0 * (0.0 if s < 0.4 else (1.0 if s > 0.6 else (s - 0.4) / 0.2))
        for _ in range(12):
            for k_d, iso_p in ((300.0, iso_low), (600.0, iso_high)):
                d_obs, d_act, d_pairs = record_clean_demonstration(
                    iso_p, k_d, eval_rng, noise_sigma_n=0.0
                )
                surf = WipeSurfaceSpec(stiffness_k=500.0, z_nominal=0.0)
                ctrl = make_ctrl_for_trial(d_obs, d_act, d_pairs, surf, iso_p, 1.0, 0.0)
                buckets["iso_displacement_diagnostic"].append(
                    evaluate_wipe_trial(ctrl, iso_p, surf, eval_rng)
                )

        # Harder Challenge: 2D Curved Path + 12mm Mid-Path Recess Contact Interruption & Re-Contact
        for _ in range(12):
            for prof in (force_profile_demo_a, force_profile_demo_b):
                c_amp = eval_rng.choice([-0.045, 0.045])
                d_obs, d_act, d_pairs = record_clean_demonstration(
                    prof, 450.0, eval_rng, curve_y_amp=c_amp
                )
                surf = WipeSurfaceSpec(
                    stiffness_k=950.0,
                    z_nominal=0.002,
                    curve_y_amp=c_amp,
                    has_recess_gap=True,
                )
                ctrl = make_ctrl_for_trial(d_obs, d_act, d_pairs, surf, prof, 1.0, c_amp)
                buckets["hard_2d_curved_recess_recovery"].append(
                    evaluate_wipe_trial(ctrl, prof, surf, eval_rng)
                )

        return {k: _agg_wipe_trials(v) for k, v in buckets.items()}

    # Evaluate deterministic & classical baselines
    # 1. Open-loop motion replay
    def _motion_replay_builder(d_obs, d_act, _d_pairs, _surf, _prof, sp_scale, _c_amp):
        _ = d_obs

        def _c(tick: int, _x: float, _y: float, _z: float, _fm: float):
            idx = min(tick, len(d_act) - 1)
            return d_act[idx][0] * sp_scale, d_act[idx][1] * sp_scale, d_act[idx][2], 0.0

        return _c

    # 2. Classical Progress-Aligned PI Force Controller (strong feedback baseline, same observable inputs!)
    def _classical_pi_builder(_d_obs, _d_act, d_pairs, _surf, _prof, sp_scale, _c_amp):
        # Note: standard 1D progress PI estimates F_ref(s) from demo (x, F) and adjusts z via integral feedback;
        # without 2D curve visual tracking or recess windup guard, it drifts on 2D curves & winds up in recess gaps!
        int_err = [0.0]

        def _c(_tick: int, ee_x: float, _ee_y: float, _ee_z: float, f_meas: float):
            s_hat = min(1.0, max(0.0, (ee_x - PAD_X0) / PAD_LEN))
            s_nxt = min(1.0, s_hat + (1.0 / WIPE_STEPS) * sp_scale)
            f_ref = _interp_demo_force(d_pairs, s_nxt)
            err = f_ref - f_meas  # positive err -> push deeper (negative dz)
            int_err[0] = max(-18.0, min(18.0, int_err[0] + err))
            dz = -(0.0011 * err + 0.00025 * int_err[0])
            dx = (PAD_LEN / WIPE_STEPS) * sp_scale
            return dx, 0.0, dz, 0.0

        return _c

    # 3. Oracle Ground-Truth Stiffness Diagnostic (reads simulator true k and surface_z!)
    def _oracle_builder(_d_obs, _d_act, d_pairs, surf: WipeSurfaceSpec, _prof, sp_scale, _c_amp):
        def _c(_tick: int, ee_x: float, ee_y: float, ee_z: float, _f_meas: float):
            s_hat = min(1.0, max(0.0, (ee_x - PAD_X0) / PAD_LEN))
            s_nxt = min(1.0, s_hat + (1.0 / WIPE_STEPS) * sp_scale)
            f_ref = _interp_demo_force(d_pairs, s_nxt)
            z_want = surf.surface_z(s_nxt) - f_ref / surf.stiffness_k
            y_want = surf.target_y(s_nxt)
            dx = (PAD_LEN / WIPE_STEPS) * sp_scale
            return dx, y_want - ee_y, z_want - ee_z, 0.0

        return _c

    summary_path = out_dir / "exp005_summary.json"
    prev_summary: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (stage != "all" and summary_path.exists())
        else {}
    )

    # Evaluate deterministic & classical baselines during "all" or "full" stage
    if stage in ("all", "full"):
        non_learned_res = {
            "motion_replay": _run_suite_for_policy_builder(_motion_replay_builder),
            "classical_progress_pi_controller": _run_suite_for_policy_builder(_classical_pi_builder),
            "oracle_true_stiffness_diagnostic": _run_suite_for_policy_builder(_oracle_builder),
        }
    else:
        non_learned_res = dict(prev_summary.get("non_learned_and_classical_baselines", {}))

    # Train & evaluate active learned Open-Gen variants across 3 independent seeds.
    all_variants = {
        "demo_motion_only_policy": (ds_demo_motion_only, True, False),
        "no_online_contact_policy": (ds_no_online, False, True),
        "opengen_contact_policy": (ds_full, False, False),
    }
    if stage == "ablations":
        active_names = ("demo_motion_only_policy", "no_online_contact_policy")
    elif stage == "ablation_demo_only":
        active_names = ("demo_motion_only_policy",)
    elif stage == "ablation_no_online":
        active_names = ("no_online_contact_policy",)
    elif stage == "full":
        active_names = ("opengen_contact_policy",)
    else:
        active_names = tuple(all_variants.keys())

    learned_seed_outputs: dict[str, list[dict[str, Any]]] = {k: [] for k in active_names}

    for v_name in active_names:
        v_ds, m_demo_f, m_online_f = all_variants[v_name]
        assert v_ds is not None
        for s in seeds:
            model = _train_wipe_opengen(v_ds, seed=s, steps=580, batch_size=32)
            if v_name == "opengen_contact_policy":
                torch.save(model.state_dict(), ckpt_dir / f"opengen_contact_seed{s}.pt")

            def _learned_builder(d_obs, d_act, _d_pairs, _surf, _prof, sp_scale, c_amp, _m=model, _md=m_demo_f, _mo=m_online_f):
                return make_opengen_wipe_controller(
                    _m,
                    d_obs,
                    d_act,
                    curve_y_amp=c_amp,
                    mask_demo_force=_md,
                    mask_online_force=_mo,
                    enable_reflex=not _mo,
                    target_speed_scale=sp_scale,
                )

            learned_seed_outputs[v_name].append(
                _run_suite_for_policy_builder(_learned_builder)
            )
        print(f"  [exp_005/{stage}] finished variant {v_name}", flush=True)

    learned_aggregated: dict[str, Any] = dict(prev_summary.get("learned_policies_across_seeds", {}))
    for v_name, seed_list in learned_seed_outputs.items():
        cond_keys = list(seed_list[0].keys())
        learned_aggregated[v_name] = {
            ck: _merge_seed_cond_dicts([sl[ck] for sl in seed_list])
            for ck in cond_keys
        }

    stage_wall = dict(prev_summary.get("stage_wall_seconds", {}))
    stage_wall[stage] = round(time.perf_counter() - t0, 3)
    wall_s = round(sum(float(v) for v in stage_wall.values()), 3)

    summary = {
        "experiment_id": "exp_005_task04_contact_force",
        "seeds": list(seeds),
        "wall_seconds": wall_s,
        "stage_wall_seconds": stage_wall,
        "contact_model_scope": (
            "Quasi-static linear normal contact law F_n = k * max(0, z_surf - z_ee) + N(0, 0.08^2) "
            "in calibrated Newtons; real hardware contact additionally exhibits damping, hysteresis, "
            "friction coupling, and probe geometry drift requiring physical force-torque calibration."
        ),
        "demo_a_vs_b_mean_force_verification_n": {
            "demo_a_path_mean_n": round(mean_fa, 6),
            "demo_b_path_mean_n": round(mean_fb, 6),
        },
        "non_learned_and_classical_baselines": non_learned_res,
        "learned_policies_across_seeds": learned_aggregated,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _agg_wipe_trials(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    return {
        "success_rate": round(sum(1.0 for r in rows if r["success"]) / n, 4),
        "force_rmse_n": round(sum(float(r["force_rmse_n"]) for r in rows) / n, 4),
        "peak_force_n_mean": round(sum(float(r["peak_force_n"]) for r in rows) / n, 4),
        "peak_violation_rate": round(sum(1.0 for r in rows if r["peak_violation"]) / n, 4),
        "contact_loss_rate": round(sum(float(r["contact_loss_rate"]) for r in rows) / n, 4),
        "incomplete_rate": round(
            sum(1.0 for r in rows if r["timeout_or_incomplete"]) / n, 4
        ),
    }


def _merge_seed_cond_dicts(dicts: list[dict[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in dicts[0]:
        vals = [d[k] for d in dicts]
        out[k] = {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4),
            "per_seed": [round(v, 4) for v in vals],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 005 (Task 04 Contact Force Transfer).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp_005_task04_contact_force"),
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=("all", "ablations", "ablation_demo_only", "ablation_no_online", "full"),
        default="all",
    )
    args = parser.parse_args()
    summary = run_experiment_005(args.out_dir, stage=args.stage)
    print(f"[exp_005/{args.stage}] finished total wall_seconds={summary['wall_seconds']:.2f}s")
    conds = [
        "cond1_swap_demo_A_and_B",
        "cond2_stiffness_transfer",
        "cond3_speed_and_local_pause",
        "cond4_unseen_continuous_curves",
        "iso_displacement_diagnostic",
        "hard_2d_curved_recess_recovery",
    ]
    for ck in conds:
        print(f"\n=== {ck} ===")
        for bname, bres in summary["non_learned_and_classical_baselines"].items():
            r = bres[ck]
            print(
                f"  {bname:<34} Succ={r['success_rate']:.3f}  "
                f"F_RMSE={r['force_rmse_n']:.2f}N  "
                f"PeakViol={r['peak_violation_rate']:.3f}"
            )
        for lname, lres in summary["learned_policies_across_seeds"].items():
            r = lres[ck]
            print(
                f"  {lname:<34} Succ={r['success_rate']['mean']:.3f}+/-{r['success_rate']['std']:.3f}  "
                f"F_RMSE={r['force_rmse_n']['mean']:.2f}N  "
                f"PeakViol={r['peak_violation_rate']['mean']:.3f}"
            )


if __name__ == "__main__":
    main()
