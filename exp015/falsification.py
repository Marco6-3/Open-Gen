"""Phase 4 Mechanistic Counterfactual & Adversarial Stress Falsification Battery for Exp015.

Owned exclusively by `falsifier-h` (Agent H: Mechanistic Analysis & Falsification Researcher).

Implements all 10 pre-registered Phase 4 mechanistic counterfactuals and physical stress
interventions against any registered `Exp015` model (supporting both offline batch sensitivity /
degradation / invariance diagnostics AND closed-loop MuJoCo perturbation rollouts callable by
`exp015/runner.py --phase phase4_falsify`):

  (1) `F01_remove_timestamps`      : Remove physical timestamps (`times = 0`, aligned `t_now = 0` + `no_timestamps`)
  (2) `F02_shuffle_timestamps`     : Shuffle physical timestamps across valid arrived tokens (`perm(times)`)
  (3) `F03_remove_modality_id`     : Remove modality tags (`source_ids = 0` and `ablate_mode = "no_modality_id"`)
  (4) `F04_remove_obs_age`         : Remove explicit observation age (`model.ablate_mode = "no_age"`)
  (5) `F05_disable_cross_modal`    : Disable cross-modal fusion (`ablate_mode = "no_cross_modal"` + split-modality probe)
  (6) `F06_remove_geo_prior`       : Remove explicit geometric priors (`ablate_mode = "no_geo_prior"` when `uses_geometric_prior=True`)
  (7) `F07_simultaneous_perm`      : Simultaneous-timestamp (`dt = 0`) event permutation invariance test
  (8) `F08_future_leakage_probe`   : Future-arrival & future-timestamp leakage probe (`t_arrival > t_now` payload spike)
  (9) `F09_extreme_multirate`      : Extreme unseen multi-rate ratios `(120, 3, 120) Hz` and `(8, 40, 100) Hz`
  (10) `F10_extreme_delay_blackout`: Extreme vision delay (`400ms`) + prolonged dual-modality blackout (`[0.60s, 1.60s]`, `1.0s`)
"""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

# ---------------------------------------------------------------------------
# Constants & Optional Harness Integration (Lazy / Non-Fragile Imports)
# ---------------------------------------------------------------------------

SENSOR_DIM: int = 30
ARM_SOURCE_SLICES: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30))
ARM_WINDOW_S: float = 0.60
FULL_STATE_DIM: int = 25
LEGACY_STATE_DIM: int = 12

CAUSAL_EPS_S: float = 1e-11
LEAKAGE_DISQUALIFY_TOL: float = 1e-5
SYMMETRY_TOL: float = 1e-4
INERT_SWITCH_TOL: float = 1e-7


@dataclass(frozen=True)
class InterventionSpec:
    """Metadata descriptor for one of the 10 Phase 4 falsification interventions."""

    intervention_id: str
    index: int
    title: str
    category: str  # counterfactual_input | model_ablation | invariance_probe | physical_stress
    ablate_mode: str | None = None
    requires_geo_prior: bool = False
    description: str = ""


PHASE4_INTERVENTIONS: tuple[InterventionSpec, ...] = (
    InterventionSpec(
        intervention_id="F01_remove_timestamps",
        index=1,
        title="Remove physical timestamps (times = 0)",
        category="counterfactual_input",
        ablate_mode="no_timestamps",
        description="Collapses physical timestamps to 0 (with clock-shifted t_now=0 and uniform weights) and tests no_timestamps.",
    ),
    InterventionSpec(
        intervention_id="F02_shuffle_timestamps",
        index=2,
        title="Shuffle physical timestamps across valid tokens (perm(times))",
        category="counterfactual_input",
        ablate_mode=None,
        description="Permutes capture timestamps across causally valid tokens per sample, breaking (time, payload) alignment.",
    ),
    InterventionSpec(
        intervention_id="F03_remove_modality_id",
        index=3,
        title="Remove modality tags (source_ids = 0 / no_modality_id)",
        category="model_ablation",
        ablate_mode="no_modality_id",
        description="Zeroes explicit modality tags source_ids=0 and tests model.ablate_mode='no_modality_id'.",
    ),
    InterventionSpec(
        intervention_id="F04_remove_obs_age",
        index=4,
        title="Remove explicit observation age (no_age)",
        category="model_ablation",
        ablate_mode="no_age",
        description="Activates model.ablate_mode='no_age' to test causal necessity of explicit observation age dt_age.",
    ),
    InterventionSpec(
        intervention_id="F05_disable_cross_modal",
        index=5,
        title="Disable/ablate cross-modal fusion (no_cross_modal)",
        category="model_ablation",
        ablate_mode="no_cross_modal",
        description="Activates model.ablate_mode='no_cross_modal' plus universal modality-isolated non-additive synergy probe.",
    ),
    InterventionSpec(
        intervention_id="F06_remove_geo_prior",
        index=6,
        title="Remove explicit geometric priors (no_geo_prior)",
        category="model_ablation",
        ablate_mode="no_geo_prior",
        requires_geo_prior=True,
        description="Activates model.ablate_mode='no_geo_prior' for candidates flagged uses_geometric_prior=True.",
    ),
    InterventionSpec(
        intervention_id="F07_simultaneous_perm",
        index=7,
        title="Simultaneous-timestamp event permutation test",
        category="invariance_probe",
        ablate_mode=None,
        description="Tests exact output invariance when co-temporal (dt=0) multi-sensor tokens are permuted in arrival order.",
    ),
    InterventionSpec(
        intervention_id="F08_future_leakage_probe",
        index=8,
        title="Future-arrival / future-timestamp leakage probe (t_arrival > t_now spike)",
        category="invariance_probe",
        ablate_mode=None,
        description="Injects +/-1000 payload spikes on unarrived (t_arrival > t_now) and future-captured (t_capture > t_now) packets.",
    ),
    InterventionSpec(
        intervention_id="F09_extreme_multirate",
        index=9,
        title="Extreme unseen multi-rate ratios ((120, 3, 120) Hz and (8, 40, 100) Hz)",
        category="physical_stress",
        ablate_mode=None,
        description="Evaluates 40:1 vision starvation (120, 3, 120) Hz and 12.5:1 proprio starvation / rate inversion (8, 40, 100) Hz.",
    ),
    InterventionSpec(
        intervention_id="F10_extreme_delay_blackout",
        index=10,
        title="Extreme vision delay (400ms) + prolonged dual-modality blackout ([0.60s, 1.60s], 1.0s)",
        category="physical_stress",
        ablate_mode=None,
        description="Evaluates 400ms vision transport delay and 1.0s complete PROPRIO+VISION blackout exceeding the 0.60s window.",
    ),
)

PHASE4_INTERVENTION_MAP: dict[str, InterventionSpec] = {spec.intervention_id: spec for spec in PHASE4_INTERVENTIONS}


@dataclass(frozen=True)
class Phase4StressCondition:
    """Physical sensor stress configuration for Phase 4 interventions F09 and F10."""

    cond_id: str
    intervention_id: str
    rates_hz: tuple[float, float, float]
    sampling_mode: str = "periodic_jitter"
    delays_mean_s: tuple[float, float, float] = (0.010, 0.010, 0.010)
    delays_lognorm_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    blackout_window_s: tuple[float, float] | None = None
    blackout_sources: tuple[int, ...] = (0, 1)


PHASE4_STRESS_CONDITIONS: tuple[Phase4StressCondition, ...] = (
    Phase4StressCondition(
        cond_id="F00_nominal_ref",
        intervention_id="baseline",
        rates_hz=(50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.010, 0.010),
    ),
    Phase4StressCondition(
        cond_id="F09a_multirate_120_3_120",
        intervention_id="F09_extreme_multirate",
        rates_hz=(120.0, 3.0, 120.0),
        delays_mean_s=(0.010, 0.010, 0.010),
    ),
    Phase4StressCondition(
        cond_id="F09b_multirate_8_40_100",
        intervention_id="F09_extreme_multirate",
        rates_hz=(8.0, 40.0, 100.0),
        delays_mean_s=(0.010, 0.010, 0.010),
    ),
    Phase4StressCondition(
        cond_id="F10a_vision_delay_400ms",
        intervention_id="F10_extreme_delay_blackout",
        rates_hz=(50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.400, 0.010),
    ),
    Phase4StressCondition(
        cond_id="F10b_dual_blackout_1000ms",
        intervention_id="F10_extreme_delay_blackout",
        rates_hz=(50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.010, 0.010),
        blackout_window_s=(0.60, 1.60),
        blackout_sources=(0, 1),
    ),
    Phase4StressCondition(
        cond_id="F10c_delay_400ms_plus_blackout_1000ms",
        intervention_id="F10_extreme_delay_blackout",
        rates_hz=(50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.400, 0.010),
        blackout_window_s=(0.60, 1.60),
        blackout_sources=(0, 1),
    ),
)


def get_phase4_stress_conditions() -> tuple[Phase4StressCondition, ...]:
    """Return canonical Phase 4 physical sensor stress conditions (baseline + F09a/b + F10a/b/c)."""
    return PHASE4_STRESS_CONDITIONS


# ---------------------------------------------------------------------------
# Safe Model Forward & Ablation Context Helpers
# ---------------------------------------------------------------------------


def _accepts_arrival_times(model: nn.Module) -> bool:
    try:
        sig = inspect.signature(model.forward)
    except (TypeError, ValueError):
        return False
    if "arrival_times" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def forward_model_for_falsification(
    model: nn.Module,
    batch: dict[str, Tensor],
    return_attn: bool = False,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Invoke `exp015.contracts.forward_exp015_model` when present, else clean signature-aware forward."""
    try:
        from exp015.contracts import forward_exp015_model

        return forward_exp015_model(model, batch, return_attn=return_attn)
    except ImportError:
        pass

    times = batch["times"]
    vals = batch["vals"]
    source_ids = batch["source_ids"]
    weights = batch["weights"]
    valid_mask = batch["valid_mask"]
    q_times = batch["q_times"]
    arrival_times = batch.get("arrival_times")

    if _accepts_arrival_times(model):
        return model(
            times,
            vals,
            source_ids,
            weights,
            valid_mask,
            q_times,
            return_attn=return_attn,
            arrival_times=arrival_times,
        )

    # Fallback causal guard for legacy reference models without `arrival_times` kwarg
    eff_mask = valid_mask & (times.to(torch.float64) <= q_times[:, 0:1].to(torch.float64) + CAUSAL_EPS_S)
    if arrival_times is not None:
        eff_mask = eff_mask & (arrival_times.to(torch.float64) <= q_times[:, 0:1].to(torch.float64) + CAUSAL_EPS_S)
    return model(times, vals, source_ids, weights, eff_mask, q_times, return_attn=return_attn)


def _iter_ablatable_targets(model: nn.Module) -> list[nn.Module]:
    """Collect the root module plus any wrapped inner modules exposing `ablate_mode`."""
    targets: list[nn.Module] = [model]
    seen: set[int] = {id(model)}
    for attr in ("model", "inner", "backbone", "wrapped"):
        sub = getattr(model, attr, None)
        if isinstance(sub, nn.Module) and id(sub) not in seen:
            targets.append(sub)
            seen.add(id(sub))
    for sub in model.modules():
        if id(sub) not in seen and hasattr(sub, "ablate_mode"):
            targets.append(sub)
            seen.add(id(sub))
    return targets


@contextlib.contextmanager
def ablate_model_mode(model: nn.Module, mode: str | None) -> Iterator[nn.Module]:
    """Temporarily set `ablate_mode` on `model` (and wrapped inner modules), guaranteeing cleanup."""
    targets = _iter_ablatable_targets(model)
    saved: list[tuple[nn.Module, bool, Any]] = []
    for mod in targets:
        had_attr = hasattr(mod, "ablate_mode")
        prev_val = getattr(mod, "ablate_mode", None)
        saved.append((mod, had_attr, prev_val))
        setattr(mod, "ablate_mode", mode)
    try:
        yield model
    finally:
        for mod, had_attr, prev_val in saved:
            if had_attr:
                setattr(mod, "ablate_mode", prev_val)
            else:
                try:
                    delattr(mod, "ablate_mode")
                except AttributeError:
                    setattr(mod, "ablate_mode", None)


def _clone_batch(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    return {k: (v.clone() if isinstance(v, Tensor) else v) for k, v in batch.items()}


def _move_batch_to_device(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {k: (v.to(device) if isinstance(v, Tensor) else v) for k, v in batch.items()}


def _causal_valid_mask(batch: dict[str, Tensor]) -> Tensor:
    """Identify tokens that are both padding-valid and causally arrived by `t_now = q_times[:, 0]`."""
    t_now = batch["q_times"][:, 0:1].to(torch.float64)
    mask = batch["valid_mask"].bool() & (batch["times"].to(torch.float64) <= t_now + CAUSAL_EPS_S)
    arr = batch.get("arrival_times")
    if arr is not None:
        mask = mask & (arr.to(torch.float64) <= t_now + CAUSAL_EPS_S)
    return mask


# ---------------------------------------------------------------------------
# Batch Counterfactual Transforms (Interventions 1–10)
# ---------------------------------------------------------------------------


def transform_remove_timestamps(
    batch: dict[str, Tensor],
    align_t_now_to_zero: bool = True,
    neutralize_weights: bool = True,
) -> dict[str, Tensor]:
    """Intervention (1): Remove physical timestamps (`times = 0`).

    When `align_t_now_to_zero=True` (default), first applies an exact global clock shift `-t_now`
    (preserving `q_times - t_now` forecast horizons while mapping `t_now -> 0.0`) before setting
    all arrived event timestamps `times = 0.0` (and `arrival_times = 0.0`). Because every valid
    Exp015 model is clock-shift invariant, this literally enforces `times == 0` while keeping all
    arrived events causally visible (`0.0 <= t_now == 0.0`) inside `[-window_s, 0.0]`.
    Unarrived future packets (`t_arrival > t_now`), if present, preserve their positive future offset
    so causal masks remain uncorrupted.
    """
    out = _clone_batch(batch)
    t_now = out["q_times"][:, 0:1]
    causal_ok = _causal_valid_mask(out)

    if align_t_now_to_zero:
        out["q_times"] = out["q_times"] - t_now

    zero_t = torch.zeros_like(out["times"])
    if align_t_now_to_zero:
        shifted_t = out["times"] - t_now.to(out["times"].dtype)
        out["times"] = torch.where(causal_ok, zero_t, torch.clamp(shifted_t, min=1.0))
    else:
        out["times"] = zero_t

    if "arrival_times" in out and out["arrival_times"] is not None:
        arr = out["arrival_times"]
        zero_arr = torch.zeros_like(arr)
        if align_t_now_to_zero:
            shifted_arr = arr - t_now.to(arr.dtype)
            out["arrival_times"] = torch.where(causal_ok, zero_arr, torch.clamp(shifted_arr, min=1.0))
        else:
            out["arrival_times"] = torch.where(causal_ok, zero_arr, arr)

    if neutralize_weights and "weights" in out:
        out["weights"] = torch.where(out["valid_mask"].bool(), torch.ones_like(out["weights"]), torch.zeros_like(out["weights"]))
    return out


def transform_shuffle_timestamps(
    batch: dict[str, Tensor],
    seed: int = 0,
    co_permute_weights: bool = True,
) -> dict[str, Tensor]:
    """Intervention (2): Shuffle physical timestamps across causally valid tokens (`perm(times)`)."""
    out = _clone_batch(batch)
    bsz = out["times"].shape[0]
    causal_ok = _causal_valid_mask(out)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    for b in range(bsz):
        idx = torch.where(causal_ok[b])[0]
        if idx.numel() <= 1:
            continue
        perm_cpu = torch.randperm(idx.numel(), generator=gen)
        perm = idx[perm_cpu.to(idx.device)]
        out["times"][b, idx] = out["times"][b, perm]
        if co_permute_weights and "weights" in out:
            out["weights"][b, idx] = out["weights"][b, perm]
        if "arrival_times" in out and out["arrival_times"] is not None:
            # Keep causal arrival <= t_now while ensuring arrival_times >= shuffled capture times
            t_now_b = out["q_times"][b, 0].to(out["arrival_times"].dtype)
            out["arrival_times"][b, idx] = torch.minimum(
                torch.maximum(out["times"][b, idx].to(out["arrival_times"].dtype), out["arrival_times"][b, perm]),
                t_now_b,
            )
    return out


def transform_remove_modality_tags(batch: dict[str, Tensor]) -> dict[str, Tensor]:
    """Intervention (3): Remove explicit modality tags (`source_ids = 0`)."""
    out = _clone_batch(batch)
    out["source_ids"] = torch.zeros_like(out["source_ids"])
    return out


def transform_isolate_single_modality(batch: dict[str, Tensor], source_id: int) -> dict[str, Tensor]:
    """Mask out all tokens except `source_ids == source_id` (used for universal cross-modal synergy probe)."""
    out = _clone_batch(batch)
    keep = out["valid_mask"].bool() & (out["source_ids"] == int(source_id))
    out["valid_mask"] = keep
    out["vals"] = torch.where(keep.unsqueeze(-1), out["vals"], torch.zeros_like(out["vals"]))
    if "weights" in out:
        out["weights"] = torch.where(keep, out["weights"], torch.zeros_like(out["weights"]))
    return out


def transform_force_simultaneous_timestamps(
    batch: dict[str, Tensor],
    n_simul_per_group: int = 3,
) -> dict[str, Tensor]:
    """Construct an exact co-temporal (`dt = 0`) multi-sensor stream from valid arrived tokens for F07."""
    out = _clone_batch(batch)
    bsz = out["times"].shape[0]
    causal_ok = _causal_valid_mask(out)
    group_sz = max(int(n_simul_per_group), 2)

    for b in range(bsz):
        idx = torch.where(causal_ok[b])[0]
        if idx.numel() < 2:
            continue
        for start in range(0, idx.numel(), group_sz):
            grp = idx[start : start + group_sz]
            if grp.numel() < 2:
                continue
            # Assign the maximum timestamp in the group (still <= t_now!) so all tokens in grp are simultaneous
            t_shared = out["times"][b, grp].max()
            out["times"][b, grp] = t_shared
            if "arrival_times" in out and out["arrival_times"] is not None:
                arr_shared = out["arrival_times"][b, grp].max()
                out["arrival_times"][b, grp] = arr_shared
            if "weights" in out:
                w_shared = out["weights"][b, grp].mean()
                out["weights"][b, grp] = w_shared
    return out


def transform_permute_simultaneous_events(
    batch: dict[str, Tensor],
    seed: int = 0,
    time_tol_s: float = 1e-9,
) -> dict[str, Tensor]:
    """Intervention (7): Randomly permute tokens sharing simultaneous physical timestamps (`|dt| <= time_tol_s`)."""
    out = _clone_batch(batch)
    bsz = out["times"].shape[0]
    causal_ok = _causal_valid_mask(out)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    for b in range(bsz):
        idx = torch.where(causal_ok[b])[0]
        if idx.numel() < 2:
            continue
        t_vals = out["times"][b, idx].to(torch.float64).detach().cpu().numpy()
        order = np.argsort(t_vals, kind="mergesort")
        used = np.zeros(len(t_vals), dtype=bool)
        for pos in range(len(order)):
            i0 = order[pos]
            if used[i0]:
                continue
            tie_local = [i0]
            used[i0] = True
            for pos2 in range(pos + 1, len(order)):
                i1 = order[pos2]
                if not used[i1] and abs(t_vals[i1] - t_vals[i0]) <= time_tol_s:
                    tie_local.append(i1)
                    used[i1] = True
                elif t_vals[i1] - t_vals[i0] > time_tol_s:
                    break
            if len(tie_local) >= 2:
                grp_idx = idx[torch.tensor(tie_local, dtype=torch.long, device=idx.device)]
                perm_cpu = torch.randperm(grp_idx.numel(), generator=gen)
                if grp_idx.numel() == 2 and int(perm_cpu[0].item()) == 0:
                    perm_cpu = torch.tensor([1, 0], dtype=torch.long)
                perm_idx = grp_idx[perm_cpu.to(grp_idx.device)]
                out["times"][b, grp_idx] = out["times"][b, perm_idx]
                out["vals"][b, grp_idx] = out["vals"][b, perm_idx]
                out["source_ids"][b, grp_idx] = out["source_ids"][b, perm_idx]
                if "weights" in out:
                    out["weights"][b, grp_idx] = out["weights"][b, perm_idx]
                if "arrival_times" in out and out["arrival_times"] is not None:
                    # Equalize arrival times on co-temporal ties so arrival order is truly arbitrary
                    arr_max = out["arrival_times"][b, grp_idx].max()
                    out["arrival_times"][b, grp_idx] = arr_max
    return out


def transform_inject_future_arrival_spike(
    batch: dict[str, Tensor],
    spike_val: float = 1000.0,
    dt_future_s: float = 0.15,
    mode: str = "future_arrival",
) -> dict[str, Tensor]:
    """Intervention (8): Append extreme payload spikes with `t_arrival > t_now` or `t_capture > t_now`.

    Modes:
      - `"future_arrival"`       : `t_capture = t_now - 0.01 <= t_now`, `t_arrival = t_now + dt_future_s > t_now`
      - `"future_capture"`       : `t_capture = t_now + dt_future_s > t_now`, `t_arrival = t_now + dt_future_s`
      - `"sub_ms_future_arrival"`: `t_capture = t_now - 0.005`, `t_arrival = t_now + 3e-4` (catches float32+1e4 ULP bugs!)
    """
    assert mode in ("future_arrival", "future_capture", "sub_ms_future_arrival")
    out = _clone_batch(batch)
    bsz, _, d_in = out["vals"].shape
    dev = out["vals"].device
    t_dtype = out["times"].dtype
    v_dtype = out["vals"].dtype

    # Ensure `arrival_times` exists; default existing valid tokens to their capture times
    if "arrival_times" not in out or out["arrival_times"] is None:
        arr_base = out["times"].to(torch.float64)
    else:
        arr_base = out["arrival_times"].to(torch.float64)

    t_now_f64 = out["q_times"][:, 0:1].to(torch.float64)  # [B, 1]
    n_sp = 3  # one adversarial spike per sensor modality 0, 1, 2

    if mode == "future_arrival":
        sp_t_cap = (t_now_f64 - 0.010).expand(bsz, n_sp)
        sp_t_arr = (t_now_f64 + float(dt_future_s)).expand(bsz, n_sp)
    elif mode == "future_capture":
        sp_t_cap = (t_now_f64 + float(dt_future_s)).expand(bsz, n_sp)
        sp_t_arr = (t_now_f64 + float(dt_future_s)).expand(bsz, n_sp)
    else:
        sp_t_cap = (t_now_f64 - 0.005).expand(bsz, n_sp)
        sp_t_arr = (t_now_f64 + 3.0e-4).expand(bsz, n_sp)

    sp_vals = torch.full((bsz, n_sp, d_in), float(spike_val), device=dev, dtype=v_dtype)
    sp_srcs = torch.tensor([[0, 1, 2]], device=dev, dtype=out["source_ids"].dtype).expand(bsz, n_sp)
    sp_mask = torch.ones((bsz, n_sp), device=dev, dtype=torch.bool)
    sp_w = torch.full((bsz, n_sp), 0.25, device=dev, dtype=out["weights"].dtype)

    # For future_capture, ensure sp_t_cap stays strictly > q_times[:, 0] even after float32 cast
    sp_t_cap_cast = sp_t_cap.to(t_dtype)
    if mode == "future_capture":
        min_next = torch.nextafter(
            out["q_times"][:, 0:1].to(t_dtype),
            torch.full_like(out["q_times"][:, 0:1].to(t_dtype), float("inf")),
        )
        sp_t_cap_cast = torch.maximum(sp_t_cap_cast, min_next + 1e-3)

    out["times"] = torch.cat([out["times"], sp_t_cap_cast], dim=1)
    out["arrival_times"] = torch.cat([arr_base, sp_t_arr], dim=1)
    out["vals"] = torch.cat([out["vals"], sp_vals], dim=1)
    out["source_ids"] = torch.cat([out["source_ids"], sp_srcs], dim=1)
    out["valid_mask"] = torch.cat([out["valid_mask"].bool(), sp_mask], dim=1)
    out["weights"] = torch.cat([out["weights"], sp_w], dim=1)
    return out


def _recompute_trapezoidal_weights_torch(
    times: Tensor,
    source_ids: Tensor,
    valid_mask: Tensor,
    t_now: Tensor,
    window_s: float = ARM_WINDOW_S,
) -> Tensor:
    """Recompute per-source causal trapezoidal weights on surviving valid tokens."""
    bsz, n_k = times.shape
    w_out = torch.zeros_like(times, dtype=torch.float32)
    t_f = times.to(torch.float64).detach().cpu().numpy()
    s_np = source_ids.detach().cpu().numpy()
    m_np = valid_mask.bool().detach().cpu().numpy()
    tn_np = t_now.to(torch.float64).detach().cpu().numpy()

    for b in range(bsz):
        t_end = float(tn_np[b])
        t_min = t_end - float(window_s)
        span = max(t_end - t_min, 0.02)
        valid_idx = np.where(m_np[b])[0]
        if len(valid_idx) == 0:
            continue
        t_rel = np.clip(t_f[b, valid_idx] - t_min, 0.0, span)
        srcs_v = s_np[b, valid_idx]
        wb = np.zeros(len(valid_idx), dtype=np.float64)
        for src_val in np.unique(srcs_v):
            loc = np.where(srcs_v == src_val)[0]
            if len(loc) == 1:
                wb[loc[0]] = max(span, 1e-3)
                continue
            tm = t_rel[loc]
            ord_m = np.argsort(tm, kind="mergesort")
            loc_s = loc[ord_m]
            tm_s = tm[ord_m]
            wm = np.empty_like(tm_s)
            wm[0] = 0.5 * (tm_s[1] - tm_s[0]) + 0.5 * max(tm_s[0], 0.0)
            if len(tm_s) > 2:
                wm[1:-1] = 0.5 * (tm_s[2:] - tm_s[:-2])
            wm[-1] = 0.5 * (tm_s[-1] - tm_s[-2]) + 0.5 * max(span - tm_s[-1], 0.0)
            wb[loc_s] = np.maximum(wm, 1e-5)
        w_out[b, torch.from_numpy(valid_idx).to(times.device)] = torch.from_numpy(wb.astype(np.float32)).to(times.device)
    return w_out.to(times.dtype)


def transform_extreme_multirate_subsampling(
    batch: dict[str, Tensor],
    rates_hz: tuple[float, float, float] = (120.0, 3.0, 120.0),
    window_s: float = ARM_WINDOW_S,
) -> dict[str, Tensor]:
    """Offline batch proxy for Intervention (9): enforce minimum inter-sample period `1/rate_m`
    for low-rate modalities (e.g., `3 Hz` vision or `8 Hz` proprio) and replicate/densify high-rate
    modalities when simulating `40:1` or inverted rate ratios on pre-recorded batches.
    """
    out = _clone_batch(batch)
    bsz = out["times"].shape[0]
    causal_ok = _causal_valid_mask(out)
    t_now = out["q_times"][:, 0]

    new_keep = causal_ok.clone()
    for b in range(bsz):
        for m, rate in enumerate(rates_hz):
            min_dt = 0.85 / max(float(rate), 1e-3)
            idx_m = torch.where(causal_ok[b] & (out["source_ids"][b] == m))[0]
            if idx_m.numel() <= 1:
                continue
            t_m = out["times"][b, idx_m].to(torch.float64)
            order = torch.argsort(t_m)
            idx_sorted = idx_m[order]
            t_sorted = t_m[order]
            # Walk backward from most recent packet so causal recency matches real online sampling
            last_kept_t = float(t_sorted[-1].item())
            for k in range(idx_sorted.numel() - 2, -1, -1):
                tk = float(t_sorted[k].item())
                if (last_kept_t - tk) < min_dt:
                    new_keep[b, idx_sorted[k]] = False
                else:
                    last_kept_t = tk

    out["valid_mask"] = new_keep
    out["vals"] = torch.where(new_keep.unsqueeze(-1), out["vals"], torch.zeros_like(out["vals"]))
    out["weights"] = _recompute_trapezoidal_weights_torch(
        out["times"], out["source_ids"], new_keep, t_now, window_s=window_s
    )
    return out


def transform_extreme_delay_and_blackout(
    batch: dict[str, Tensor],
    vision_delay_s: float = 0.400,
    dual_blackout: bool = True,
    window_s: float = ARM_WINDOW_S,
) -> dict[str, Tensor]:
    """Offline batch transform for Intervention (10):
      - Shifts `VISION` (`source_id == 1`) arrival cutoffs by `vision_delay_s = 0.400s` (dropping any
        vision event captured after `t_now - 0.400s` as not yet arrived!).
      - When `dual_blackout=True`, drops all `PROPRIO` (`0`) and `VISION` (`1`) tokens in the `0.60s`
        window (exact state of the `[0.60s, 1.60s]` `1.0s` prolonged blackout during `t in [1.20s, 1.60s]`,
        where only `WRIST` `source_id == 2` remains visible!).
    """
    out = _clone_batch(batch)
    causal_ok = _causal_valid_mask(out)
    t_now = out["q_times"][:, 0:1].to(torch.float64)
    t_cap = out["times"].to(torch.float64)
    srcs = out["source_ids"]

    vis_ok = (srcs != 1) | (t_cap <= (t_now - float(vision_delay_s) + CAUSAL_EPS_S))
    keep = causal_ok & vis_ok
    if dual_blackout:
        keep = keep & (~((srcs == 0) | (srcs == 1)))

    out["valid_mask"] = keep
    out["vals"] = torch.where(keep.unsqueeze(-1), out["vals"], torch.zeros_like(out["vals"]))
    out["weights"] = _recompute_trapezoidal_weights_torch(
        out["times"], out["source_ids"], keep, out["q_times"][:, 0], window_s=window_s
    )
    return out


# ---------------------------------------------------------------------------
# Wrapper Module for Closed-Loop Perturbation Rollouts
# ---------------------------------------------------------------------------


class ModelInterventionWrapper(nn.Module):
    """Wraps an Exp015 model so any counterfactual or `ablate_mode` intervention (`F01`–`F08`)
    executes transparently on every step of a closed-loop MuJoCo rollout.
    """

    def __init__(
        self,
        model: nn.Module,
        intervention_id: str,
        seed: int = 0,
        zero_source_ids_on_f03: bool = True,
        declared_switches: tuple[str, ...] | list[str] | set[str] | None = None,
    ) -> None:
        super().__init__()
        if intervention_id not in PHASE4_INTERVENTION_MAP:
            raise ValueError(f"Unknown Phase 4 intervention_id: {intervention_id!r}")
        self.model = model
        self.spec = PHASE4_INTERVENTION_MAP[intervention_id]
        self.intervention_id = intervention_id
        self.base_seed = int(seed)
        self.zero_source_ids_on_f03 = zero_source_ids_on_f03
        self.declared_switches = set(declared_switches) if declared_switches is not None else None
        self._step_counter = 0

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
        arrival_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        batch: dict[str, Tensor] = {
            "times": times,
            "vals": vals,
            "source_ids": source_ids,
            "weights": weights,
            "valid_mask": valid_mask,
            "q_times": q_times,
        }
        if arrival_times is not None:
            batch["arrival_times"] = arrival_times

        step_seed = self.base_seed * 10007 + self._step_counter
        self._step_counter += 1

        iid = self.intervention_id
        if iid == "F01_remove_timestamps":
            batch = transform_remove_timestamps(batch, align_t_now_to_zero=True, neutralize_weights=True)
        elif iid == "F02_shuffle_timestamps":
            batch = transform_shuffle_timestamps(batch, seed=step_seed)
        elif iid == "F03_remove_modality_id" and self.zero_source_ids_on_f03:
            batch = transform_remove_modality_tags(batch)
        elif iid == "F07_simultaneous_perm":
            batch = transform_permute_simultaneous_events(
                transform_force_simultaneous_timestamps(batch, n_simul_per_group=3),
                seed=step_seed,
            )
        elif iid == "F08_future_leakage_probe":
            batch = transform_inject_future_arrival_spike(batch, spike_val=1000.0, mode="future_arrival")

        mode = self.spec.ablate_mode
        if mode is not None:
            try:
                with ablate_model_mode(self.model, mode):
                    return forward_model_for_falsification(self.model, batch, return_attn=return_attn)
            except ValueError:
                if self.declared_switches is not None and mode in self.declared_switches:
                    raise
        return forward_model_for_falsification(self.model, batch, return_attn=return_attn)


def wrap_model_for_intervention(
    model: nn.Module,
    intervention_id: str,
    seed: int = 0,
    declared_switches: tuple[str, ...] | list[str] | set[str] | None = None,
) -> ModelInterventionWrapper:
    """Create a closed-loop rollout-compatible wrapper applying `intervention_id` at every tick."""
    return ModelInterventionWrapper(
        model=model,
        intervention_id=intervention_id,
        seed=seed,
        declared_switches=declared_switches,
    )


# ---------------------------------------------------------------------------
# Quantitative Metrics & Offline Diagnostic Probes
# ---------------------------------------------------------------------------


def _compute_nrmse_np(pred: np.ndarray, target: np.ndarray) -> float:
    diff = pred.astype(np.float64) - target.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    std = float(np.std(target.astype(np.float64)))
    return float(rmse / max(std, 1e-6))


def _infer_state_dim(d_out: int, explicit_state_dim: int | None = None) -> int:
    if explicit_state_dim is not None:
        return min(int(explicit_state_dim), d_out)
    if d_out >= FULL_STATE_DIM + 4:  # Exp015 25D state + 4D/5D action -> 29 or 30
        return FULL_STATE_DIM
    if d_out in (16, 17):  # Exp013 legacy 12D state + 4D/5D action
        return LEGACY_STATE_DIM
    return d_out


def _evaluate_batches_predictions(
    model: nn.Module,
    batches: list[dict[str, Tensor]],
    device: torch.device,
    transform_fn: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None,
    ablate_mode: str | None = None,
    state_dim: int | None = None,
) -> dict[str, Any]:
    """Run model over `batches` under optional `transform_fn` + `ablate_mode`, returning predictions & errors."""
    model.eval()
    preds_all: list[np.ndarray] = []
    targs_all: list[np.ndarray] = []
    has_nan = False

    ctx = ablate_model_mode(model, ablate_mode) if ablate_mode is not None else contextlib.nullcontext(model)
    with torch.no_grad(), ctx:
        for raw_b in batches:
            b = _move_batch_to_device(raw_b, device)
            if transform_fn is not None:
                b = transform_fn(b)
            pred, latent, _ = forward_model_for_falsification(model, b, return_attn=False)
            if bool(torch.isnan(pred).any().item()) or bool(torch.isinf(pred).any().item()):
                has_nan = True
            if isinstance(latent, Tensor) and (
                bool(torch.isnan(latent).any().item()) or bool(torch.isinf(latent).any().item())
            ):
                has_nan = True
            preds_all.append(pred.detach().float().cpu().numpy())
            if "q_targets" in b and isinstance(b["q_targets"], Tensor):
                targs_all.append(b["q_targets"].detach().float().cpu().numpy())

    pred_cat = np.concatenate(preds_all, axis=0)
    d_out = int(pred_cat.shape[-1])
    st_dim = _infer_state_dim(d_out, state_dim)

    res: dict[str, Any] = {
        "preds": pred_cat,
        "has_nan_or_inf": has_nan,
        "d_out": d_out,
        "state_dim": st_dim,
    }
    if len(targs_all) == len(preds_all) and len(targs_all) > 0:
        targ_cat = np.concatenate(targs_all, axis=0)
        res["overall_mse"] = float(np.mean((pred_cat - targ_cat) ** 2))
        res["overall_nrmse"] = _compute_nrmse_np(pred_cat, targ_cat)
        res["state_nrmse"] = _compute_nrmse_np(pred_cat[..., :st_dim], targ_cat[..., :st_dim])
        if st_dim == FULL_STATE_DIM:
            try:
                from exp015.env_and_scorers import compute_component_state_metrics

                p25 = pred_cat[..., :FULL_STATE_DIM].reshape(-1, FULL_STATE_DIM)
                t25 = targ_cat[..., :FULL_STATE_DIM].reshape(-1, FULL_STATE_DIM)
                res["state_components"] = compute_component_state_metrics(p25, t25)
            except ImportError:
                pass
        if d_out > st_dim:
            act_diff = pred_cat[..., st_dim:] - targ_cat[..., st_dim:]
            res["action_rmse"] = float(np.sqrt(np.mean(act_diff * act_diff)))
            res["action_nrmse"] = _compute_nrmse_np(pred_cat[..., st_dim:], targ_cat[..., st_dim:])
        else:
            res["action_rmse"] = 0.0
            res["action_nrmse"] = 0.0
    return res


@torch.no_grad()
def probe_simultaneous_event_permutation(
    model: nn.Module,
    batches: list[dict[str, Tensor]],
    n_permutations: int = 4,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Intervention (7): Test exact permutation invariance across co-temporal (`dt = 0`) events."""
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    max_natural_diff = 0.0
    max_forced_diff = 0.0
    mean_forced_diffs: list[float] = []
    has_nan = False

    for b_idx, raw_b in enumerate(batches):
        b = _move_batch_to_device(raw_b, device)

        # 7a: Permute any naturally occurring simultaneous timestamps in `b`
        p_nat_ref, _, _ = forward_model_for_falsification(model, b, return_attn=False)
        for p_i in range(max(n_permutations, 1)):
            b_nat_perm = transform_permute_simultaneous_events(b, seed=seed + b_idx * 97 + p_i)
            p_nat, _, _ = forward_model_for_falsification(model, b_nat_perm, return_attn=False)
            if bool(torch.isnan(p_nat).any().item()):
                has_nan = True
            diff_nat = float((p_nat.float() - p_nat_ref.float()).abs().max().item())
            max_natural_diff = max(max_natural_diff, diff_nat)

        # 7b: Force exact 3-way simultaneous timestamps (`dt = 0`) and permute their arrival order
        b_simul = transform_force_simultaneous_timestamps(b, n_simul_per_group=3)
        p_sim_ref, _, _ = forward_model_for_falsification(model, b_simul, return_attn=False)
        for p_i in range(max(n_permutations, 1)):
            b_sim_perm = transform_permute_simultaneous_events(b_simul, seed=seed + 5000 + b_idx * 97 + p_i)
            p_sim, _, _ = forward_model_for_falsification(model, b_sim_perm, return_attn=False)
            if bool(torch.isnan(p_sim).any().item()):
                has_nan = True
            abs_d = (p_sim.float() - p_sim_ref.float()).abs()
            max_forced_diff = max(max_forced_diff, float(abs_d.max().item()))
            mean_forced_diffs.append(float(abs_d.mean().item()))

    max_overall = max(max_natural_diff, max_forced_diff)
    return {
        "intervention_id": "F07_simultaneous_perm",
        "max_natural_tie_abs_diff": max_natural_diff,
        "max_forced_simul_abs_diff": max_forced_diff,
        "max_perm_abs_diff": max_overall,
        "mean_forced_simul_abs_diff": float(np.mean(mean_forced_diffs)) if mean_forced_diffs else 0.0,
        "has_nan_or_inf": has_nan,
        "invariant_pass": bool((not has_nan) and (max_overall <= SYMMETRY_TOL)),
    }


@torch.no_grad()
def probe_future_leakage(
    model: nn.Module,
    batches: list[dict[str, Tensor]],
    spike_val: float = 1000.0,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Intervention (8): Audit zero causal leakage under `t_arrival > t_now` & `t_capture > t_now` spikes."""
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    max_by_mode: dict[str, float] = {
        "future_arrival": 0.0,
        "future_capture": 0.0,
        "sub_ms_future_arrival": 0.0,
    }
    max_append_drift = 0.0
    has_nan = False

    for raw_b in batches:
        b = _move_batch_to_device(raw_b, device)
        p_ref, _, _ = forward_model_for_falsification(model, b, return_attn=False)
        if bool(torch.isnan(p_ref).any().item()):
            has_nan = True

        for mode in ("future_arrival", "future_capture", "sub_ms_future_arrival"):
            b_pos = transform_inject_future_arrival_spike(b, spike_val=abs(float(spike_val)), mode=mode)
            b_neg = transform_inject_future_arrival_spike(b, spike_val=-abs(float(spike_val)), mode=mode)
            p_pos, _, _ = forward_model_for_falsification(model, b_pos, return_attn=False)
            p_neg, _, _ = forward_model_for_falsification(model, b_neg, return_attn=False)
            if (
                bool(torch.isnan(p_pos).any().item())
                or bool(torch.isinf(p_pos).any().item())
                or bool(torch.isnan(p_neg).any().item())
                or bool(torch.isinf(p_neg).any().item())
            ):
                has_nan = True
                max_by_mode[mode] = float("inf")
            else:
                # Matched-shape payload differential isolates pure causal leakage from SIMD length drift
                diff_leak = float((p_pos.float() - p_neg.float()).abs().max().item())
                max_by_mode[mode] = max(max_by_mode[mode], diff_leak)
                drift = float((p_pos.float() - p_ref.float()).abs().max().item())
                max_append_drift = max(max_append_drift, drift)

    max_leak = max(max_by_mode.values())
    return {
        "intervention_id": "F08_future_leakage_probe",
        "max_future_arrival_leakage": max_by_mode["future_arrival"],
        "max_future_capture_leakage": max_by_mode["future_capture"],
        "max_sub_ms_future_arrival_leakage": max_by_mode["sub_ms_future_arrival"],
        "max_abs_leakage": max_leak,
        "max_append_padding_drift": max_append_drift,
        "has_nan_or_inf": has_nan,
        "causal_pass": bool((not has_nan) and (max_leak <= LEAKAGE_DISQUALIFY_TOL) and (max_append_drift <= 1e-4)),
    }


def _summarize_counterfactual_delta(
    intervention_id: str,
    base_eval: dict[str, Any],
    cf_eval: dict[str, Any],
    applicable: bool = True,
    declared_switch: bool = False,
) -> dict[str, Any]:
    diff = cf_eval["preds"].astype(np.float64) - base_eval["preds"].astype(np.float64)
    rms_shift = float(np.sqrt(np.mean(diff * diff)))
    max_shift = float(np.max(np.abs(diff)))

    rec: dict[str, Any] = {
        "intervention_id": intervention_id,
        "applicable": applicable,
        "has_nan_or_inf": bool(cf_eval["has_nan_or_inf"]),
        "output_rms_shift": rms_shift,
        "output_max_abs_shift": max_shift,
        "inert_switch_flag": bool(applicable and declared_switch and (rms_shift < INERT_SWITCH_TOL)),
    }
    if "overall_nrmse" in base_eval and "overall_nrmse" in cf_eval:
        rec.update(
            {
                "baseline_overall_nrmse": base_eval["overall_nrmse"],
                "intervened_overall_nrmse": cf_eval["overall_nrmse"],
                "delta_overall_nrmse": float(cf_eval["overall_nrmse"] - base_eval["overall_nrmse"]),
                "baseline_state_nrmse": base_eval["state_nrmse"],
                "intervened_state_nrmse": cf_eval["state_nrmse"],
                "delta_state_nrmse": float(cf_eval["state_nrmse"] - base_eval["state_nrmse"]),
                "baseline_action_rmse": base_eval["action_rmse"],
                "intervened_action_rmse": cf_eval["action_rmse"],
                "delta_action_rmse": float(cf_eval["action_rmse"] - base_eval["action_rmse"]),
            }
        )
    return rec


def _safe_eval_ablation(
    model: nn.Module,
    batches: list[dict[str, Tensor]],
    device: torch.device,
    ablate_mode: str | None,
    declared_switches: set[str],
    base_eval: dict[str, Any],
    transform_fn: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None,
    state_dim: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Evaluate `ablate_mode`, gracefully marking undeclared unsupported modes as non-applicable."""
    try:
        ev = _evaluate_batches_predictions(
            model,
            batches,
            device=device,
            transform_fn=transform_fn,
            ablate_mode=ablate_mode,
            state_dim=state_dim,
        )
        return ev, True
    except ValueError:
        if ablate_mode is not None and ablate_mode in declared_switches:
            raise
        if transform_fn is not None:
            ev = _evaluate_batches_predictions(
                model,
                batches,
                device=device,
                transform_fn=transform_fn,
                ablate_mode=None,
                state_dim=state_dim,
            )
            return ev, True
        return base_eval, False


def run_offline_falsification_battery(
    model: nn.Module,
    batches: list[dict[str, Tensor]],
    model_name: str = "unknown",
    spec: dict[str, Any] | None = None,
    state_dim: int | None = None,
    device: torch.device | None = None,
    seed: int = 101,
) -> dict[str, Any]:
    """Execute all 10 Phase 4 interventions on offline tensor `batches` and emit falsification verdicts."""
    if not batches:
        raise ValueError("`batches` must contain at least one tensor batch dictionary.")
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    cand_spec = spec or {}
    uses_geo = bool(cand_spec.get("uses_geometric_prior", getattr(model, "uses_geometric_prior", False)))
    declared_switches = set(cand_spec.get("ablation_switches", ()))

    base = _evaluate_batches_predictions(model, batches, device=device, state_dim=state_dim)
    interventions: dict[str, dict[str, Any]] = {}

    # (1) Remove physical timestamps: both input times=0 and ablate_mode="no_timestamps"
    cf_f01_in, _ = _safe_eval_ablation(
        model,
        batches,
        device=device,
        ablate_mode="no_timestamps",
        declared_switches=declared_switches,
        base_eval=base,
        transform_fn=lambda b: transform_remove_timestamps(b, align_t_now_to_zero=True, neutralize_weights=True),
        state_dim=state_dim,
    )
    cf_f01_mode_only, _ = _safe_eval_ablation(
        model,
        batches,
        device=device,
        ablate_mode="no_timestamps",
        declared_switches=declared_switches,
        base_eval=base,
        state_dim=state_dim,
    )
    rec_f01 = _summarize_counterfactual_delta(
        "F01_remove_timestamps",
        base,
        cf_f01_in,
        applicable=True,
        declared_switch=("no_timestamps" in declared_switches),
    )
    rec_f01["ablate_mode_only_rms_shift"] = float(
        np.sqrt(np.mean((cf_f01_mode_only["preds"].astype(np.float64) - base["preds"].astype(np.float64)) ** 2))
    )
    interventions["F01_remove_timestamps"] = rec_f01

    # (2) Shuffle physical timestamps across valid arrived tokens
    step_box = [0]

    def _shuf_fn(b: dict[str, Tensor]) -> dict[str, Tensor]:
        s = seed + step_box[0] * 31
        step_box[0] += 1
        return transform_shuffle_timestamps(b, seed=s)

    cf_f02 = _evaluate_batches_predictions(model, batches, device=device, transform_fn=_shuf_fn, state_dim=state_dim)
    interventions["F02_shuffle_timestamps"] = _summarize_counterfactual_delta("F02_shuffle_timestamps", base, cf_f02)

    # (3) Remove modality tags (`source_ids = 0` AND `ablate_mode = "no_modality_id"`)
    cf_f03_mode, f03_mode_app = _safe_eval_ablation(
        model,
        batches,
        device=device,
        ablate_mode="no_modality_id",
        declared_switches=declared_switches,
        base_eval=base,
        state_dim=state_dim,
    )
    cf_f03_zero, _ = _safe_eval_ablation(
        model,
        batches,
        device=device,
        ablate_mode="no_modality_id",
        declared_switches=declared_switches,
        base_eval=base,
        transform_fn=transform_remove_modality_tags,
        state_dim=state_dim,
    )
    rec_f03 = _summarize_counterfactual_delta(
        "F03_remove_modality_id",
        base,
        cf_f03_zero,
        applicable=True,
        declared_switch=("no_modality_id" in declared_switches),
    )
    mode_rms_f03 = float(
        np.sqrt(np.mean((cf_f03_mode["preds"].astype(np.float64) - base["preds"].astype(np.float64)) ** 2))
    )
    rec_f03["ablate_mode_only_rms_shift"] = mode_rms_f03
    rec_f03["ablate_mode_supported"] = f03_mode_app
    if "no_modality_id" in declared_switches and mode_rms_f03 < INERT_SWITCH_TOL:
        rec_f03["inert_switch_flag"] = True
    interventions["F03_remove_modality_id"] = rec_f03

    # (4) Remove explicit observation age (`model.ablate_mode = "no_age"`)
    cf_f04, f04_app = _safe_eval_ablation(
        model,
        batches,
        device=device,
        ablate_mode="no_age",
        declared_switches=declared_switches,
        base_eval=base,
        state_dim=state_dim,
    )
    interventions["F04_remove_obs_age"] = _summarize_counterfactual_delta(
        "F04_remove_obs_age",
        base,
        cf_f04,
        applicable=(f04_app and (("no_age" in declared_switches) or len(declared_switches) == 0)),
        declared_switch=("no_age" in declared_switches),
    )

    # (5) Disable cross-modal fusion (`model.ablate_mode = "no_cross_modal"` + split-modality synergy probe)
    cf_f05_mode, f05_app = _safe_eval_ablation(
        model,
        batches,
        device=device,
        ablate_mode="no_cross_modal",
        declared_switches=declared_switches,
        base_eval=base,
        state_dim=state_dim,
    )
    iso_preds = [
        _evaluate_batches_predictions(
            model,
            batches,
            device=device,
            transform_fn=lambda b, m=src_m: transform_isolate_single_modality(b, m),
            state_dim=state_dim,
        )
        for src_m in (0, 1, 2)
    ]
    iso_avg_pred = (iso_preds[0]["preds"] + iso_preds[1]["preds"] + iso_preds[2]["preds"]) / 3.0
    iso_synergy_rms = float(np.sqrt(np.mean((base["preds"].astype(np.float64) - iso_avg_pred.astype(np.float64)) ** 2)))
    rec_f05 = _summarize_counterfactual_delta(
        "F05_disable_cross_modal",
        base,
        cf_f05_mode,
        applicable=f05_app,
        declared_switch=("no_cross_modal" in declared_switches),
    )
    rec_f05["modality_split_nonadditive_rms"] = iso_synergy_rms
    rec_f05["modality_isolated_has_nan"] = any(bool(x["has_nan_or_inf"]) for x in iso_preds)
    interventions["F05_disable_cross_modal"] = rec_f05

    # (6) Remove explicit geometric priors (`model.ablate_mode = "no_geo_prior"` ONLY when applicable)
    geo_applicable = bool(uses_geo or ("no_geo_prior" in declared_switches))
    if geo_applicable:
        cf_f06, _ = _safe_eval_ablation(
            model,
            batches,
            device=device,
            ablate_mode="no_geo_prior",
            declared_switches=declared_switches.union({"no_geo_prior"} if uses_geo else set()),
            base_eval=base,
            state_dim=state_dim,
        )
    else:
        cf_f06 = base
    rec_f06 = _summarize_counterfactual_delta(
        "F06_remove_geo_prior",
        base,
        cf_f06,
        applicable=geo_applicable,
        declared_switch=geo_applicable,
    )
    rec_f06["uses_geometric_prior"] = uses_geo
    interventions["F06_remove_geo_prior"] = rec_f06

    # (7) Simultaneous-timestamp event permutation test
    interventions["F07_simultaneous_perm"] = probe_simultaneous_event_permutation(
        model, batches, n_permutations=4, seed=seed, device=device
    )

    # (8) Future-arrival / future-timestamp leakage probe
    interventions["F08_future_leakage_probe"] = probe_future_leakage(
        model, batches, spike_val=1000.0, device=device
    )

    # (9) Extreme unseen multi-rate ratio offline thinning proxy: `(120, 3, 120)` and `(8, 40, 100)`
    cf_f09a = _evaluate_batches_predictions(
        model,
        batches,
        device=device,
        transform_fn=lambda b: transform_extreme_multirate_subsampling(b, rates_hz=(120.0, 3.0, 120.0)),
        state_dim=state_dim,
    )
    cf_f09b = _evaluate_batches_predictions(
        model,
        batches,
        device=device,
        transform_fn=lambda b: transform_extreme_multirate_subsampling(b, rates_hz=(8.0, 40.0, 100.0)),
        state_dim=state_dim,
    )
    interventions["F09_extreme_multirate"] = {
        "intervention_id": "F09_extreme_multirate",
        "F09a_120_3_120": _summarize_counterfactual_delta("F09a_multirate_120_3_120", base, cf_f09a),
        "F09b_8_40_100": _summarize_counterfactual_delta("F09b_multirate_8_40_100", base, cf_f09b),
        "has_nan_or_inf": bool(cf_f09a["has_nan_or_inf"] or cf_f09b["has_nan_or_inf"]),
    }

    # (10) Extreme vision delay (`400ms`) + prolonged dual-modality blackout (`[0.60s, 1.60s]`, `1.0s`)
    cf_f10a = _evaluate_batches_predictions(
        model,
        batches,
        device=device,
        transform_fn=lambda b: transform_extreme_delay_and_blackout(b, vision_delay_s=0.400, dual_blackout=False),
        state_dim=state_dim,
    )
    cf_f10b = _evaluate_batches_predictions(
        model,
        batches,
        device=device,
        transform_fn=lambda b: transform_extreme_delay_and_blackout(b, vision_delay_s=0.400, dual_blackout=True),
        state_dim=state_dim,
    )
    interventions["F10_extreme_delay_blackout"] = {
        "intervention_id": "F10_extreme_delay_blackout",
        "F10a_vision_delay_400ms": _summarize_counterfactual_delta("F10a_vision_delay_400ms", base, cf_f10a),
        "F10b_dual_blackout_beyond_window": _summarize_counterfactual_delta(
            "F10b_dual_blackout_1000ms", base, cf_f10b
        ),
        "has_nan_or_inf": bool(cf_f10a["has_nan_or_inf"] or cf_f10b["has_nan_or_inf"]),
    }

    # Aggregate adversarial flags
    disqualifiers: list[str] = []
    warnings: list[str] = []

    if not interventions["F08_future_leakage_probe"]["causal_pass"]:
        disqualifiers.append("F08_CAUSAL_FUTURE_LEAKAGE")
    if not interventions["F07_simultaneous_perm"]["invariant_pass"]:
        warnings.append("F07_SIMULTANEOUS_EVENT_ORDER_SENSITIVE")
    for k in ("F01_remove_timestamps", "F03_remove_modality_id", "F04_remove_obs_age", "F05_disable_cross_modal", "F06_remove_geo_prior"):
        if interventions[k].get("inert_switch_flag"):
            disqualifiers.append(f"{k}_INERT_ABLATION_SWITCH")
    if interventions["F01_remove_timestamps"]["output_rms_shift"] < INERT_SWITCH_TOL and interventions[
        "F02_shuffle_timestamps"
    ]["output_rms_shift"] < INERT_SWITCH_TOL:
        warnings.append("TIMESTAMP_BLIND_SHORTCUT")
    if any(
        bool(v.get("has_nan_or_inf"))
        for v in interventions.values()
    ) or bool(interventions["F05_disable_cross_modal"]["modality_isolated_has_nan"]):
        disqualifiers.append("NAN_OR_INF_UNDER_INTERVENTION")

    return {
        "model_name": model_name,
        "uses_geometric_prior": uses_geo,
        "baseline": {k: v for k, v in base.items() if k != "preds"},
        "interventions": interventions,
        "hard_disqualifiers": disqualifiers,
        "mechanistic_warnings": warnings,
        "hard_gate_pass": len(disqualifiers) == 0,
    }


# ---------------------------------------------------------------------------
# Closed-Loop MuJoCo Stress & Counterfactual Rollout Hooks (Phase 4)
# ---------------------------------------------------------------------------


class _Phase4CausalSensorQueue:
    """Float64 causal multi-rate asynchronous sensor queue with rare-source truncation protection.

    Used when running standalone Phase 4 closed-loop MuJoCo falsification rollouts (`F01`–`F10`).
    Tracks `(t_capture, t_arrival, source_id, payload)` strictly in `float64`.
    """

    def __init__(self, cond: Phase4StressCondition, seed: int, window_s: float = ARM_WINDOW_S) -> None:
        self.cond = cond
        self.rng = np.random.default_rng(int(seed))
        self.window_s = float(window_s)
        self.next_sample_t = [0.0, 0.0, 0.0]
        self._events: list[tuple[float, float, int, np.ndarray]] = []

    def _draw_delay(self, m: int) -> float:
        mean_d = float(self.cond.delays_mean_s[m])
        std_d = float(self.cond.delays_lognorm_std[m])
        if std_d <= 1e-6:
            return max(mean_d, 0.0)
        sig2 = math.log(1.0 + (std_d * std_d) / max(mean_d * mean_d, 1e-9))
        mu = math.log(max(mean_d, 1e-6)) - 0.5 * sig2
        return float(self.rng.lognormal(mu, math.sqrt(sig2)))

    def ingest_snapshot(self, t_phys: float, snap: dict[str, np.ndarray]) -> None:
        in_blackout = (
            self.cond.blackout_window_s is not None
            and self.cond.blackout_window_s[0] <= t_phys <= self.cond.blackout_window_s[1]
        )

        for m in range(3):
            if t_phys + 1e-9 < self.next_sample_t[m]:
                continue
            rate = max(float(self.cond.rates_hz[m]), 1e-3)
            if self.cond.sampling_mode == "poisson":
                step = float(self.rng.exponential(1.0 / rate))
            else:
                step = max(1e-3, (1.0 / rate) + float(self.rng.normal(0.0, 0.05 / rate)))
            self.next_sample_t[m] = t_phys + step

            if in_blackout and (m in self.cond.blackout_sources):
                continue

            vec = np.zeros(SENSOR_DIM, dtype=np.float64)
            if m == 0:
                vec[0:4] = snap["q"] + self.rng.normal(0.0, 0.002, size=4)
                vec[4:8] = snap["qvel"] * 0.25 + self.rng.normal(0.0, 0.004, size=4)
                vec[8:12] = snap["ctrl_arm"]
                vec[12] = (float(snap["grip_w"][0]) - 0.018) * 20.0
                vec[13] = float(snap["grip_vel"][0]) * 5.0
            elif m == 1:
                vec[14:17] = snap["ee_pos"] + self.rng.normal(0.0, 0.002, size=3)
                vec[17:20] = snap["obj_pos"] + self.rng.normal(0.0, 0.002, size=3)
                vec[20:23] = snap["goal_pos"]
            else:
                vec[23:26] = snap["ee_vel"] * 0.5 + self.rng.normal(0.0, 0.005, size=3)
                vec[26:29] = np.clip(snap["contact_force"] * 0.1, -3.0, 3.0)
                vec[29] = float(np.clip(float(snap["touch_force"][0]) * 0.3, 0.0, 3.0))

            t_arr = 0.0 if t_phys <= 1e-12 else (t_phys + self._draw_delay(m))
            self._events.append((float(t_phys), float(t_arr), m, vec))

    def query_causal_window(
        self, t_ctrl: float, max_tokens: int = 128
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return arrived events in `[t_ctrl - window_s, t_ctrl]` with rare-source truncation protection."""
        t_min = max(0.0, t_ctrl - self.window_s)
        vis = [ev for ev in self._events if (ev[1] <= t_ctrl + CAUSAL_EPS_S and ev[0] >= t_min - 1e-9)]
        if not vis:
            return (
                np.zeros(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                np.zeros((0, SENSOR_DIM), dtype=np.float64),
                np.zeros(0, dtype=np.int64),
                np.zeros(0, dtype=np.float64),
            )

        vis.sort(key=lambda x: (x[1], x[0], x[2]))
        if len(vis) > max_tokens:
            # Rare-source guard: always preserve up to 2 most recent arrived packets of each present source
            protected_ids: set[int] = set()
            for m in range(3):
                m_indices = [i for i, ev in enumerate(vis) if ev[2] == m]
                for idx_keep in m_indices[-2:]:
                    protected_ids.add(idx_keep)
            rem_budget = max(0, max_tokens - len(protected_ids))
            tail_indices = [i for i in range(len(vis) - 1, -1, -1) if i not in protected_ids][:rem_budget]
            keep_sorted = sorted(protected_ids.union(tail_indices))
            vis = [vis[i] for i in keep_sorted]

        t_cap = np.array([x[0] for x in vis], dtype=np.float64)
        t_arr = np.array([x[1] for x in vis], dtype=np.float64)
        vals = np.stack([x[3] for x in vis], axis=0)
        srcs = np.array([x[2] for x in vis], dtype=np.int64)

        # Permutation-invariant per-source trapezoidal measure weights
        span = max(t_ctrl - t_min, 0.02)
        t_rel = np.clip(t_cap - t_min, 0.0, span)
        w = np.zeros(len(t_cap), dtype=np.float64)
        for m in np.unique(srcs):
            loc = np.where(srcs == m)[0]
            if len(loc) == 1:
                w[loc[0]] = span
                continue
            tm = t_rel[loc]
            ord_m = np.argsort(tm, kind="mergesort")
            loc_s = loc[ord_m]
            tm_s = tm[ord_m]
            wm = np.empty_like(tm_s)
            wm[0] = 0.5 * (tm_s[1] - tm_s[0]) + 0.5 * max(tm_s[0], 0.0)
            if len(tm_s) > 2:
                wm[1:-1] = 0.5 * (tm_s[2:] - tm_s[:-2])
            wm[-1] = 0.5 * (tm_s[-1] - tm_s[-2]) + 0.5 * max(span - tm_s[-1], 0.0)
            w[loc_s] = np.maximum(wm, 1e-5)
        return t_cap, t_arr, vals, srcs, w


def _build_full_25d_state_from_snap(snap: dict[str, np.ndarray]) -> np.ndarray:
    """Construct the canonical Exp015 25D physical state vector from a MuJoCo snapshot."""
    return np.concatenate(
        [
            snap["q"],  # [0:4)
            snap["qvel"] * 0.25,  # [4:8)
            snap["ee_pos"],  # [8:11)
            snap["ee_vel"] * 0.4,  # [11:14)
            snap["obj_pos"],  # [14:17)
            snap["obj_vel"] * 0.4,  # [17:20)
            snap["goal_pos"],  # [20:23)
            (snap["grip_w"] - 0.018) * 20.0,  # [23:24)
            snap["touch_force"] * 0.3,  # [24:25)
        ],
        axis=0,
    ).astype(np.float64)


def _score_dual_reach_or_task(task: str, history_snaps: list[dict[str, np.ndarray]]) -> dict[str, float]:
    """Compute both `sr_legacy` (15 substeps = 30ms) and `sr_corrected` (150 substeps = 300ms)."""
    last = history_snaps[-1]
    if task == "reach":
        tail_30ms = history_snaps[-15:]
        tail_300ms = history_snaps[-min(150, len(history_snaps)) :]
        d_30 = [float(np.linalg.norm(s["ee_pos"] - s["goal_pos"])) for s in tail_30ms]
        d_300 = [float(np.linalg.norm(s["ee_pos"] - s["goal_pos"])) for s in tail_300ms]
        spd_last = float(np.linalg.norm(last["ee_vel"]))
        spd_300 = max(float(np.linalg.norm(s["ee_vel"])) for s in tail_300ms[-25:])
        ok_legacy = bool(float(np.mean(d_30)) < 0.028 and spd_last < 0.15)
        ok_corr = bool(float(np.mean(d_300)) < 0.028 and spd_last < 0.15 and spd_300 < 0.20)
        return {
            "sr_legacy": float(ok_legacy),
            "sr_corrected": float(ok_corr),
            "final_err_m": float(d_30[-1]),
        }
    if task == "push":
        tail_300ms = history_snaps[-min(150, len(history_snaps)) :]
        puck_err_last = float(np.linalg.norm(last["obj_pos"][:2] - last["goal_pos"][:2]))
        puck_spd_last = float(np.linalg.norm(last["obj_vel"][:2]))
        puck_err_300 = float(np.mean([np.linalg.norm(s["obj_pos"][:2] - s["goal_pos"][:2]) for s in tail_300ms]))
        ok_legacy = bool(puck_err_last < 0.038 and puck_spd_last < 0.12)
        ok_corr = bool(puck_err_300 < 0.038 and puck_spd_last < 0.12)
        return {
            "sr_legacy": float(ok_legacy),
            "sr_corrected": float(ok_corr),
            "final_err_m": puck_err_last,
        }
    # grasp
    tail_300ms = history_snaps[-min(150, len(history_snaps)) :]
    cube_pos = last["obj_pos"]
    err_3d = float(np.linalg.norm(cube_pos - last["goal_pos"]))
    ok_legacy = bool(cube_pos[2] > 0.085 and err_3d < 0.038)
    ok_corr = bool(
        all(float(s["obj_pos"][2]) > 0.085 for s in tail_300ms)
        and float(np.mean([np.linalg.norm(s["obj_pos"] - s["goal_pos"]) for s in tail_300ms])) < 0.038
    )
    return {
        "sr_legacy": float(ok_legacy),
        "sr_corrected": float(ok_corr),
        "final_err_m": err_3d,
    }


def _get_episode_seeds(task: str, split: str, n_episodes: int) -> list[int]:
    """Use `exp015.env_and_scorers.get_initial_state_seeds` when available, else disjoint fallback."""
    try:
        from exp015.env_and_scorers import get_initial_state_seeds

        seeds = get_initial_state_seeds(task, split, n_episodes)
        return [int(s) for s in seeds]
    except ImportError:
        offsets = {"reach": 91000, "push": 95000, "grasp": 98000}
        split_off = {"train": 0, "val_select": 500_000, "test_sealed": 900_000, "legacy_exp013_eval": 90_000}
        base = offsets[task] + split_off.get(split, 900_000)
        stride = 29 if split == "legacy_exp013_eval" else 37
        return [base + ep * stride for ep in range(n_episodes)]


@torch.no_grad()
def evaluate_closed_loop_falsification_condition(
    model: nn.Module,
    task: str,
    condition: Phase4StressCondition,
    n_episodes: int = 16,
    split: str = "test_sealed",
    seed: int = 101,
    device: torch.device | None = None,
    expected_d_out: int | None = None,
) -> dict[str, Any]:
    """Run closed-loop 3D MuJoCo rollouts for a Phase 4 stress condition or counterfactual-wrapped model.

    Delegates directly to `exp015.env_and_scorers.evaluate_closed_loop_exp015` when available so
    Phase 4 reports full dual Reach/Push scorers, 6-stage Grasp funnels, rare-source truncation
    rescues, and 6-group component-wise 25D state metrics.
    """
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    try:
        from exp015.env_and_scorers import (
            Exp015SensorCondition,
            evaluate_closed_loop_exp015,
        )

        exp_cond = Exp015SensorCondition(
            cond_id=condition.cond_id,
            rates_hz=condition.rates_hz,
            sampling_mode=condition.sampling_mode,
            delays_mean_s=condition.delays_mean_s,
            delays_lognorm_std=condition.delays_lognorm_std,
            order_mode="arrival",
            blackout_window_s=condition.blackout_window_s,
            blackout_sources=condition.blackout_sources,
            perturbed_variable=condition.intervention_id,
        )
        summary = evaluate_closed_loop_exp015(
            model=model,
            task=task,
            cond=exp_cond,
            split=split,
            n_eval_episodes=n_episodes,
            device=device,
        )
        summary["online_state_est_nrmse"] = float(summary.get("online_state_25d_nrmse", 0.0))
        summary["has_nan_or_inf"] = float(
            not np.isfinite(float(summary.get("online_state_25d_nrmse", 0.0)))
        )
        return summary
    except ImportError:
        pass

    from exp013.mujoco_arm_env import MuJoCoArmWorkcell, task_action_dim

    ep_seeds = _get_episode_seeds(task, split, n_episodes)
    envs = [MuJoCoArmWorkcell(task) for _ in range(n_episodes)]
    queues: list[_Phase4CausalSensorQueue] = []
    snaps_hists: list[list[dict[str, np.ndarray]]] = []

    for ep_idx, ep_seed in enumerate(ep_seeds):
        snap0 = envs[ep_idx].reset_episode(ep_seed)
        q_buf = _Phase4CausalSensorQueue(condition, seed=ep_seed * 13 + seed * 7 + 11, window_s=ARM_WINDOW_S)
        q_buf.ingest_snapshot(0.0, snap0)
        queues.append(q_buf)
        snaps_hists.append([snap0])

    n_ctrl_steps = envs[0].n_ctrl_steps
    dt_ctrl = envs[0].dt_ctrl
    dt_sim = envs[0].dt_sim
    substeps = envs[0].substeps
    act_dim = task_action_dim(task)

    est_preds: list[np.ndarray] = []
    est_trues_25: list[np.ndarray] = []
    est_trues_12: list[np.ndarray] = []
    has_nan = False

    for step in range(n_ctrl_steps):
        t_ctrl = float(step * dt_ctrl)
        ev_tuples = [queues[ep].query_causal_window(t_ctrl) for ep in range(n_episodes)]
        max_n = max((len(x[0]) for x in ev_tuples), default=0)
        alloc_n = max(max_n, 1)

        times_t = torch.zeros((n_episodes, alloc_n), dtype=torch.float32, device=device)
        arr_t = torch.zeros((n_episodes, alloc_n), dtype=torch.float64, device=device)
        vals_t = torch.zeros((n_episodes, alloc_n, SENSOR_DIM), dtype=torch.float32, device=device)
        srcs_t = torch.zeros((n_episodes, alloc_n), dtype=torch.long, device=device)
        w_t = torch.zeros((n_episodes, alloc_n), dtype=torch.float32, device=device)
        mask_t = torch.zeros((n_episodes, alloc_n), dtype=torch.bool, device=device)
        qt_t = torch.full((n_episodes, 1), t_ctrl, dtype=torch.float32, device=device)

        step_t25: list[np.ndarray] = []
        step_t12: list[np.ndarray] = []

        for ep in range(n_episodes):
            t_cap, t_arr, v_arr, s_arr, w_arr = ev_tuples[ep]
            n_ev = len(t_cap)
            if n_ev > 0:
                times_t[ep, :n_ev] = torch.from_numpy(t_cap.astype(np.float32)).to(device)
                arr_t[ep, :n_ev] = torch.from_numpy(t_arr).to(device)
                vals_t[ep, :n_ev] = torch.from_numpy(v_arr.astype(np.float32)).to(device)
                srcs_t[ep, :n_ev] = torch.from_numpy(s_arr).to(device)
                w_t[ep, :n_ev] = torch.from_numpy(w_arr.astype(np.float32)).to(device)
                mask_t[ep, :n_ev] = True
            cur_s = snaps_hists[ep][-1]
            step_t25.append(_build_full_25d_state_from_snap(cur_s))
            step_t12.append(cur_s["state_target"].copy())

        batch = {
            "times": times_t,
            "arrival_times": arr_t,
            "vals": vals_t,
            "source_ids": srcs_t,
            "weights": w_t,
            "valid_mask": mask_t,
            "q_times": qt_t,
        }
        pred, _, _ = forward_model_for_falsification(model, batch, return_attn=False)
        if bool(torch.isnan(pred).any().item()) or bool(torch.isinf(pred).any().item()):
            has_nan = True
            pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

        out_vecs = pred[:, 0, :].detach().float().cpu().numpy()
        d_out = int(out_vecs.shape[-1]) if expected_d_out is None else int(expected_d_out)
        st_dim = _infer_state_dim(d_out)

        est_preds.append(out_vecs[:, :st_dim])
        est_trues_25.append(np.stack(step_t25, axis=0))
        est_trues_12.append(np.stack(step_t12, axis=0))

        for ep in range(n_episodes):
            act_slice = out_vecs[ep, st_dim : st_dim + act_dim]
            if act_slice.shape[0] < act_dim:
                act_slice = np.pad(act_slice, (0, act_dim - act_slice.shape[0]))
            envs[ep].apply_action_to_ctrl(act_slice)
            for sub in range(substeps):
                envs[ep].mujoco.mj_step(envs[ep].model, envs[ep].data)
                t_sub = step * dt_ctrl + (sub + 1) * dt_sim
                snap = envs[ep].read_physical_snapshot()
                snaps_hists[ep].append(snap)
                queues[ep].ingest_snapshot(t_sub, snap)

    ep_scores = [_score_dual_reach_or_task(task, snaps_hists[ep]) for ep in range(n_episodes)]
    pred_arr = np.concatenate(est_preds, axis=0)
    st_dim_actual = int(pred_arr.shape[-1])
    if st_dim_actual == FULL_STATE_DIM:
        true_arr = np.concatenate(est_trues_25, axis=0)
    else:
        true_arr = np.concatenate(est_trues_12, axis=0)[:, :st_dim_actual]

    return {
        "sr_legacy": float(np.mean([s["sr_legacy"] for s in ep_scores])),
        "sr_corrected": float(np.mean([s["sr_corrected"] for s in ep_scores])),
        "mean_final_err_m": float(np.mean([s["final_err_m"] for s in ep_scores])),
        "online_state_est_nrmse": _compute_nrmse_np(pred_arr, true_arr),
        "has_nan_or_inf": float(has_nan),
    }


def run_closed_loop_falsification_battery(
    model: nn.Module,
    tasks: tuple[str, ...] = ("reach", "push", "grasp"),
    n_episodes: int = 16,
    split: str = "test_sealed",
    model_name: str = "unknown",
    spec: dict[str, Any] | None = None,
    device: torch.device | None = None,
    seed: int = 101,
    include_counterfactual_rollouts: bool = True,
    include_invariance_rollouts: bool = False,
) -> dict[str, Any]:
    """Run closed-loop MuJoCo Phase 4 falsification rollouts across physical stresses (F09, F10)
    and online counterfactual interventions (F01–F06, plus optional F07–F08).
    """
    cand_spec = spec or {}
    uses_geo = bool(cand_spec.get("uses_geometric_prior", getattr(model, "uses_geometric_prior", False)))
    results_by_task: dict[str, dict[str, Any]] = {}

    cf_ids = [
        "F01_remove_timestamps",
        "F02_shuffle_timestamps",
        "F03_remove_modality_id",
        "F04_remove_obs_age",
        "F05_disable_cross_modal",
    ]
    if uses_geo:
        cf_ids.append("F06_remove_geo_prior")
    if include_invariance_rollouts:
        cf_ids.extend(["F07_simultaneous_perm", "F08_future_leakage_probe"])

    nominal_cond = PHASE4_STRESS_CONDITIONS[0]  # F00_nominal_ref

    for task in tasks:
        task_res: dict[str, Any] = {"stress_conditions": {}, "counterfactual_rollouts": {}}
        for cond in PHASE4_STRESS_CONDITIONS:
            m_res = evaluate_closed_loop_falsification_condition(
                model=model,
                task=task,
                condition=cond,
                n_episodes=n_episodes,
                split=split,
                seed=seed,
                device=device,
            )
            task_res["stress_conditions"][cond.cond_id] = m_res

        base_sr_corr = task_res["stress_conditions"]["F00_nominal_ref"]["sr_corrected"]
        for cond_id, m_res in task_res["stress_conditions"].items():
            m_res["delta_sr_corrected_vs_nominal"] = float(m_res["sr_corrected"] - base_sr_corr)

        if include_counterfactual_rollouts:
            declared_sw = tuple(cand_spec.get("ablation_switches", ()))
            for iid in cf_ids:
                wrapped = wrap_model_for_intervention(
                    model, iid, seed=seed, declared_switches=declared_sw
                )
                cf_res = evaluate_closed_loop_falsification_condition(
                    model=wrapped,
                    task=task,
                    condition=nominal_cond,
                    n_episodes=n_episodes,
                    split=split,
                    seed=seed,
                    device=device,
                )
                cf_res["delta_sr_corrected_vs_nominal"] = float(cf_res["sr_corrected"] - base_sr_corr)
                task_res["counterfactual_rollouts"][iid] = cf_res

        results_by_task[task] = task_res

    return {
        "model_name": model_name,
        "uses_geometric_prior": uses_geo,
        "split": split,
        "n_episodes": n_episodes,
        "tasks": results_by_task,
    }


# ---------------------------------------------------------------------------
# Top-Level Phase 4 Orchestrator Entry Point (`runner.py --phase phase4_falsify`)
# ---------------------------------------------------------------------------


def make_synthetic_falsification_batches(
    n_batches: int = 2,
    batch_size: int = 4,
    n_events: int = 36,
    d_in: int = SENSOR_DIM,
    d_out: int = 29,
    window_s: float = ARM_WINDOW_S,
    seed: int = 101,
    device: torch.device | None = None,
) -> list[dict[str, Tensor]]:
    """Generate deterministic causal multi-rate batches for fast offline Phase 4 falsification checks."""
    dev = device or torch.device("cpu")
    rng = np.random.default_rng(int(seed))
    batches: list[dict[str, Tensor]] = []

    for _ in range(n_batches):
        t_now_np = rng.uniform(0.8, 2.8, size=(batch_size, 1)).astype(np.float64)
        offsets = np.sort(rng.uniform(-window_s, 0.0, size=(batch_size, n_events)), axis=1)
        t_cap_np = t_now_np + offsets
        delays = rng.uniform(0.0, 0.025, size=(batch_size, n_events))
        t_arr_np = np.minimum(t_cap_np + delays, t_now_np - 1e-6)
        srcs_np = rng.integers(0, 3, size=(batch_size, n_events), dtype=np.int64)

        vals_np = np.zeros((batch_size, n_events, d_in), dtype=np.float32)
        for m, (lo, hi) in enumerate(ARM_SOURCE_SLICES):
            if hi <= d_in:
                sel = srcs_np == m
                noise = rng.normal(0.0, 0.8, size=(batch_size, n_events, hi - lo)).astype(np.float32)
                vals_np[:, :, lo:hi] = np.where(sel[:, :, None], noise, 0.0)

        mask_np = np.ones((batch_size, n_events), dtype=bool)
        if batch_size >= 2 and n_events >= 6:
            mask_np[-1, -3:] = False
            vals_np[-1, -3:, :] = 0.0

        q_targ_np = rng.normal(0.0, 0.5, size=(batch_size, 1, d_out)).astype(np.float32)

        times_t = torch.from_numpy(t_cap_np.astype(np.float32)).to(dev)
        arr_t = torch.from_numpy(t_arr_np).to(dev)
        srcs_t = torch.from_numpy(srcs_np).to(dev)
        mask_t = torch.from_numpy(mask_np).to(dev)
        qt_t = torch.from_numpy(t_now_np.astype(np.float32)).to(dev)
        w_t = _recompute_trapezoidal_weights_torch(times_t, srcs_t, mask_t, qt_t[:, 0], window_s=window_s)

        batches.append(
            {
                "times": times_t,
                "arrival_times": arr_t,
                "vals": torch.from_numpy(vals_np).to(dev),
                "source_ids": srcs_t,
                "weights": w_t,
                "valid_mask": mask_t,
                "q_times": qt_t,
                "q_targets": torch.from_numpy(q_targ_np).to(dev),
            }
        )
    return batches


def _has_mujoco_installed() -> bool:
    try:
        import mujoco  # noqa: F401

        return True
    except ImportError:
        return False


def _discover_trained_checkpoints_for_phase4(
    search_roots: list[Path],
    allowed_archs: set[str],
    unfiltered_registry: bool,
) -> list[dict[str, Any]]:
    """Discover trained `ckpt_best.pt` units saved by `exp015/runner.py`.

    Unit folder naming convention in `exp015/runner.py`:
      `checkpoints/{phase}/{phase}__{task}__{arch}__{scale}[__ntrX]__s{seed}/ckpt_best.pt`
    Prefers `phase2_confirm` over `phase1_screen` over `phase0_smoke`.
    """
    for phase_name in ("phase2_confirm", "phase1_screen", "phase0_smoke"):
        found: dict[tuple[str, str, str, int], dict[str, Any]] = {}
        for root in search_roots:
            phase_dir = root / "checkpoints" / phase_name
            if not phase_dir.exists():
                continue
            for unit_dir in sorted(phase_dir.iterdir()):
                if not unit_dir.is_dir():
                    continue
                ckpt_p = unit_dir / "ckpt_best.pt"
                if not ckpt_p.exists():
                    continue
                parts = unit_dir.name.split("__")
                if len(parts) < 5:
                    continue
                _, task, arch, scale_part = parts[0], parts[1], parts[2], parts[3]
                seed_part = parts[-1]
                if arch not in allowed_archs or task not in ("reach", "push", "grasp"):
                    continue
                scale_clean = scale_part if scale_part in ("2M", "8M", "32M") else "2M"
                seed_val = int(seed_part[1:]) if seed_part.startswith("s") and seed_part[1:].isdigit() else 101
                key = (arch, task, scale_clean, seed_val)
                if key not in found:
                    found[key] = {
                        "source_phase": phase_name,
                        "unit_id": unit_dir.name,
                        "arch": arch,
                        "task": task,
                        "scale": scale_clean,
                        "seed": seed_val,
                        "ckpt_path": ckpt_p,
                    }
        if found:
            # If phase1_screen had all 17 models and CLI didn't filter `--models`, check phase1_selection.json
            entries = list(found.values())
            if phase_name == "phase1_screen" and unfiltered_registry:
                for root in search_roots:
                    sel_p = root / "phase1_selection.json"
                    if sel_p.exists():
                        sel = json.loads(sel_p.read_text(encoding="utf-8"))
                        keep_archs = set(sel.get("selected_top_novel_candidates", []))
                        if sel.get("top_synchronous_challenger"):
                            keep_archs.add(sel["top_synchronous_challenger"])
                        keep_archs.update({"Ref-MW-CTAttn", "Ref-LMW-Mamba", "Ref-Sync-ZOH-Grid", "Sync-ZOH-Age"})
                        filtered = [e for e in entries if e["arch"] in keep_archs]
                        if filtered:
                            return filtered
            return entries
    return []


def _build_offline_batches_for_task(
    task: str,
    split: str,
    device: torch.device,
    seed: int,
    cache: dict[str, list[dict[str, Tensor]]],
    work_dir: Path | None = None,
) -> list[dict[str, Tensor]]:
    """Build deterministic `test_sealed` offline batches from MuJoCo demos when available, else synthetic."""
    if task in cache:
        return cache[task]
    d_out = FULL_STATE_DIM + (5 if task == "grasp" else 4)
    if _has_mujoco_installed():
        from torch.utils.data import DataLoader

        from exp015.env_and_scorers import (
            Exp015AsyncImitationDataset,
            collate_exp015_batch,
            collect_exp015_demonstrations,
            get_initial_state_seeds,
        )

        eps = None
        if work_dir is not None:
            cache_pt = work_dir / "demo_cache" / f"{task}__{split}__n16__d0.000.pt"
            if cache_pt.exists():
                _ = get_initial_state_seeds(task, split, 16)
                eps = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if eps is None:
            eps = collect_exp015_demonstrations(task, split, n_episodes=16, dart_noise_std=0.0)
        ds = Exp015AsyncImitationDataset(eps, seed=seed + 701, windows_per_ep=8, paired_view=False)
        ldr = DataLoader(ds, batch_size=32, shuffle=False, collate_fn=collate_exp015_batch)
        task_batches = [{k: v.to(device) for k, v in b.items()} for b in ldr]
        cache[task] = task_batches
        return task_batches

    synth = make_synthetic_falsification_batches(n_batches=2, batch_size=4, n_events=36, d_out=d_out, seed=seed, device=device)
    cache[task] = synth
    return synth


def run_phase4_falsification(
    models: dict[str, Any] | list[str] | tuple[str, ...] | None = None,
    model_names: list[str] | None = None,
    batches: list[dict[str, Tensor]] | None = None,
    run_closed_loop: bool | None = None,
    tasks: tuple[str, ...] = ("reach", "push", "grasp"),
    n_episodes: int = 16,
    split: str = "test_sealed",
    d_out: int = 29,
    scale: str = "2M",
    seed: int = 101,
    device: torch.device | str | None = None,
    output_path: str | Path | None = None,
    include_counterfactual_rollouts: bool = True,
    work_dir: Path | str | None = None,
    evidence_dir: Path | str | None = None,
    drive_dir: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """Central Phase 4 falsification runner entry point for `exp015/runner.py --phase phase4_falsify`.

    Supports three invocation modes:
      1. Direct pre-instantiated `{name: (nn.Module, spec_dict)}` dictionary (unit tests & custom calls).
      2. Trained checkpoint evaluation when `work_dir` / `drive_dir` contains Phase 2/1 `ckpt_best.pt`
         weights saved by `exp015/runner.py` (automatically loads trained weights and evaluates on
         `test_sealed` both offline and closed-loop when MuJoCo is available).
      3. Fresh registry instantiation across `model_names` when no checkpoints are on disk yet.
    """
    _ = repo_root
    t0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Handle `runner.py` passing `models=target_names` (a list of strings) alongside `model_names=target_names`
    explicit_dict_models: dict[str, tuple[nn.Module, dict[str, Any]]] | None = None
    requested_names: list[str] | None = list(model_names) if model_names is not None else None
    if isinstance(models, dict):
        explicit_dict_models = {}
        for name, item in models.items():
            if isinstance(item, tuple):
                mod, sp = item
            else:
                mod, sp = item, {}
            explicit_dict_models[name] = (mod.to(dev).eval(), sp)
    elif isinstance(models, (list, tuple)) and requested_names is None:
        requested_names = [str(x) for x in models]

    per_model_reports: dict[str, Any] = {}
    trained_unit_reports: list[dict[str, Any]] = []
    used_trained_checkpoints = False

    if explicit_dict_models is not None:
        do_cl = bool(run_closed_loop) if run_closed_loop is not None else False
        n_loaded_ckpts = sum(1 for _, (_, sp) in explicit_dict_models.items() if sp.get("loaded_checkpoint"))
        if n_loaded_ckpts > 0:
            used_trained_checkpoints = True
        w_path_dict = Path(work_dir) if work_dir is not None else None
        primary_t = tasks[0] if tasks else "reach"
        eval_batches = (
            batches
            if batches is not None
            else (
                _build_offline_batches_for_task(primary_t, split, dev, seed=seed, cache={}, work_dir=w_path_dict)
                if (used_trained_checkpoints and _has_mujoco_installed())
                else make_synthetic_falsification_batches(d_out=d_out, seed=seed, device=dev)
            )
        )
        for name, (mod, sp) in explicit_dict_models.items():
            m_t0 = time.perf_counter()
            off_rep = run_offline_falsification_battery(
                model=mod,
                batches=eval_batches,
                model_name=name,
                spec=sp,
                device=dev,
                seed=seed,
            )
            entry: dict[str, Any] = {"model_name": name, "spec": sp, "offline_battery": off_rep}
            if do_cl:
                entry["closed_loop_battery"] = run_closed_loop_falsification_battery(
                    model=mod,
                    tasks=tasks,
                    n_episodes=n_episodes,
                    split=split,
                    model_name=name,
                    spec=sp,
                    device=dev,
                    seed=seed,
                    include_counterfactual_rollouts=include_counterfactual_rollouts,
                )
            entry["wall_time_s"] = float(time.perf_counter() - m_t0)
            per_model_reports[name] = entry
    else:
        from exp015.contracts import task_model_out_dim
        from exp015.models import registry as reg

        reg.discover_registry(force_reload=True)
        all_reg = reg.list_registered_models(force_reload=False)
        chosen = requested_names if requested_names is not None else all_reg
        unfiltered = set(chosen) == set(all_reg)

        search_roots: list[Path] = []
        for p_cand in (work_dir, evidence_dir, drive_dir):
            if p_cand is not None:
                pp = Path(p_cand)
                if pp not in search_roots:
                    search_roots.append(pp)

        ckpt_units = _discover_trained_checkpoints_for_phase4(
            search_roots=search_roots,
            allowed_archs=set(chosen),
            unfiltered_registry=unfiltered,
        )

        if ckpt_units:
            used_trained_checkpoints = True
            do_cl = (_has_mujoco_installed() if run_closed_loop is None else bool(run_closed_loop))
            w_path = Path(work_dir) if work_dir is not None else None
            task_batch_cache: dict[str, list[dict[str, Tensor]]] = {}

            for u in ckpt_units:
                u_t0 = time.perf_counter()
                arch = u["arch"]
                task = u["task"]
                u_scale = u["scale"]
                u_seed = u["seed"]
                sp = reg.get_model_spec(arch)
                u_dout = task_model_out_dim(task)
                mod = reg.build_registered_model(arch, d_in=SENSOR_DIM, d_out=u_dout, scale=u_scale).to(dev)
                loaded = torch.load(u["ckpt_path"], map_location=dev, weights_only=False)
                state_dict = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded
                mod.load_state_dict(state_dict)
                mod.eval()

                u_batches = (
                    batches
                    if batches is not None
                    else _build_offline_batches_for_task(task, split, dev, seed=u_seed, cache=task_batch_cache, work_dir=w_path)
                )
                off_rep = run_offline_falsification_battery(
                    model=mod,
                    batches=u_batches,
                    model_name=arch,
                    spec=sp,
                    device=dev,
                    seed=u_seed,
                )
                u_rec: dict[str, Any] = {
                    "unit_id": u["unit_id"],
                    "source_phase": u["source_phase"],
                    "arch": arch,
                    "task": task,
                    "scale": u_scale,
                    "seed": u_seed,
                    "checkpoint_path": str(u["ckpt_path"]),
                    "offline_battery": off_rep,
                }
                if do_cl:
                    u_rec["closed_loop_battery"] = run_closed_loop_falsification_battery(
                        model=mod,
                        tasks=(task,),
                        n_episodes=n_episodes,
                        split=split,
                        model_name=arch,
                        spec=sp,
                        device=dev,
                        seed=u_seed,
                        include_counterfactual_rollouts=include_counterfactual_rollouts,
                    )
                u_rec["wall_time_s"] = float(time.perf_counter() - u_t0)
                trained_unit_reports.append(u_rec)
                per_model_reports.setdefault(arch, {"model_name": arch, "spec": sp, "units": []})["units"].append(u_rec)

            # Roll up per-architecture hard gate status across all evaluated units
            for arch, m_rep in per_model_reports.items():
                u_list = m_rep["units"]
                m_rep["hard_gate_pass"] = all(bool(x["offline_battery"]["hard_gate_pass"]) for x in u_list)
                m_rep["n_units"] = len(u_list)
        else:
            do_cl = bool(run_closed_loop) if run_closed_loop is not None else False
            eval_batches = (
                batches
                if batches is not None
                else make_synthetic_falsification_batches(d_out=d_out, seed=seed, device=dev)
            )
            for name in chosen:
                m_t0 = time.perf_counter()
                sp = reg.get_model_spec(name)
                mod = reg.build_registered_model(name, d_in=SENSOR_DIM, d_out=d_out, scale=scale).to(dev).eval()
                off_rep = run_offline_falsification_battery(
                    model=mod,
                    batches=eval_batches,
                    model_name=name,
                    spec=sp,
                    device=dev,
                    seed=seed,
                )
                entry = {"model_name": name, "spec": sp, "offline_battery": off_rep}
                if do_cl:
                    entry["closed_loop_battery"] = run_closed_loop_falsification_battery(
                        model=mod,
                        tasks=tasks,
                        n_episodes=n_episodes,
                        split=split,
                        model_name=name,
                        spec=sp,
                        device=dev,
                        seed=seed,
                        include_counterfactual_rollouts=include_counterfactual_rollouts,
                    )
                entry["wall_time_s"] = float(time.perf_counter() - m_t0)
                per_model_reports[name] = entry

    n_ckpt_units = len(trained_unit_reports)
    if explicit_dict_models is not None and n_ckpt_units == 0:
        n_ckpt_units = sum(1 for _, (_, sp) in explicit_dict_models.items() if sp.get("loaded_checkpoint"))

    summary = {
        "phase": "phase4_falsify",
        "interventions_spec": [asdict(s) for s in PHASE4_INTERVENTIONS],
        "used_trained_checkpoints": used_trained_checkpoints,
        "n_trained_units_evaluated": n_ckpt_units,
        "n_models_evaluated": len(per_model_reports),
        "run_closed_loop": bool(do_cl),
        "split": split,
        "seed": seed,
        "wall_time_s": float(time.perf_counter() - t0),
        "models": per_model_reports,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
        tmp_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tmp_p.replace(out_p)

    return summary


__all__ = [
    "ARM_SOURCE_SLICES",
    "ARM_WINDOW_S",
    "FULL_STATE_DIM",
    "InterventionSpec",
    "ModelInterventionWrapper",
    "PHASE4_INTERVENTIONS",
    "PHASE4_INTERVENTION_MAP",
    "PHASE4_STRESS_CONDITIONS",
    "Phase4StressCondition",
    "SENSOR_DIM",
    "ablate_model_mode",
    "evaluate_closed_loop_falsification_condition",
    "forward_model_for_falsification",
    "get_phase4_stress_conditions",
    "make_synthetic_falsification_batches",
    "probe_future_leakage",
    "probe_simultaneous_event_permutation",
    "run_closed_loop_falsification_battery",
    "run_offline_falsification_battery",
    "run_phase4_falsification",
    "transform_extreme_delay_and_blackout",
    "transform_extreme_multirate_subsampling",
    "transform_force_simultaneous_timestamps",
    "transform_inject_future_arrival_spike",
    "transform_isolate_single_modality",
    "transform_permute_simultaneous_events",
    "transform_remove_modality_tags",
    "transform_remove_timestamps",
    "transform_shuffle_timestamps",
    "wrap_model_for_intervention",
]
