"""Shared model interface, physical-time tensor contract, and automated validator for Exp015.

All candidate architectures proposed by Agents A-F and wrapped reference baselines adhere
to this shared contract:
  - Disjoint 30D multi-rate sensor payload (`PROPRIO [0:14)`, `VISION [14:23)`, `WRIST [23:30)`).
  - Full 25D physical state estimation target + task action target (`d_out = 29` for Reach/Push,
    `d_out = 30` for Grasp).
  - Strict `float32`/`float64` timestamp precision (`float64` causal arrival/capture ordering).
  - Zero future leakage (`t_capture > t_now` or `t_arrival > t_now` strictly masked to 0.0 effect).
  - Deterministic zero output on empty streams (`N = 0`), NaN-free under missing modalities,
    and global clock-shift invariance (`+1000s`).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

# Disjoint 30-dim physical sensor layout:
#   source 0 (PROPRIO, [0:14)): [q(4), qvel*0.25(4), ctrl(4), (grip_w-0.018)*20(1), grip_vel*5(1)]
#   source 1 (VISION,  [14:23)): [ee_pos(3), obj_pos(3), goal_pos(3)]
#   source 2 (WRIST,   [23:30)): [ee_vel*0.5(3), contact_force*0.1(3), touch_force*0.3(1)]
SENSOR_DIM = 30
ARM_SOURCE_SLICES: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30))
ARM_WINDOW_S = 0.60
ARM_GRID_STEPS = 30

# Complete 25-dim physical state supervision layout:
#   [0:4]   q (4)
#   [4:8]   qvel * 0.25 (4)
#   [8:11]  ee_pos (3)
#   [11:14] ee_vel * 0.4 (3)
#   [14:17] obj_pos (3)
#   [17:20] obj_vel * 0.4 (3)
#   [20:23] goal_pos (3)
#   [23:24] (grip_w - 0.018) * 20.0 (1)
#   [24:25] touch_force * 0.3 (1)
FULL_STATE_DIM = 25
FULL_STATE_COMPONENT_SLICES: dict[str, tuple[int, int]] = {
    "q": (0, 4),
    "qvel_scaled": (4, 8),
    "joint": (0, 8),
    "ee_pos": (8, 11),
    "ee_vel_scaled": (11, 14),
    "ee": (8, 14),
    "obj_pos": (14, 17),
    "obj_vel_scaled": (17, 20),
    "object": (14, 20),
    "goal_pos": (20, 23),
    "gripper": (23, 24),
    "contact_and_touch": (24, 25),
}
LEGACY_12D_IN_FULL25_INDICES: tuple[int, ...] = (8, 9, 10, 11, 12, 13, 14, 15, 16, 20, 21, 22)

PARAM_BUDGETS: dict[str, tuple[int, int]] = {
    "2M": (1_900_000, 2_100_000),
    "8M": (7_500_000, 8_500_000),
    "32M": (30_000_000, 34_000_000),
}

VALID_ABLATE_MODES: tuple[str, ...] = (
    "no_timestamps",
    "no_age",
    "no_modality_id",
    "no_cross_modal",
    "no_geo_prior",
    "no_decay",
)

CAUSAL_TIME_EPS_S = 1e-11


def task_action_dim(task: str) -> int:
    """Return normalized continuous control dimension for a MuJoCo arm task."""
    if task not in ("reach", "push", "grasp"):
        raise ValueError(f"Unknown task: {task!r}")
    return 5 if task == "grasp" else 4


def task_model_out_dim(task: str) -> int:
    """Return joint state-estimation + control output dimension (`29` for reach/push, `30` for grasp)."""
    return FULL_STATE_DIM + task_action_dim(task)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters of a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def ensure_high_precision_time(t: Tensor) -> Tensor:
    """Ensure timestamps are never downcast to fp16/bf16 under mixed-precision autocast."""
    if t.dtype in (torch.float16, torch.bfloat16):
        return t.to(torch.float32)
    return t


def compute_causal_event_mask(
    times: Tensor,
    valid_mask: Tensor,
    q_times: Tensor,
    arrival_times: Tensor | None = None,
    eps_s: float = CAUSAL_TIME_EPS_S,
) -> Tensor:
    """Compute strict `float64` causal visibility mask: `t_capture <= t_now` and `t_arrival <= t_now`."""
    t_now_64 = q_times[:, 0:1].to(torch.float64)
    mask = valid_mask.to(torch.bool) & (times.to(torch.float64) <= (t_now_64 + eps_s))
    if arrival_times is not None:
        mask = mask & (arrival_times.to(torch.float64) <= (t_now_64 + eps_s))
    return mask


def forward_exp015_model(
    model: nn.Module,
    batch: dict[str, Tensor],
    return_attn: bool = False,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Standardized forward entry point for all Exp015 candidate and reference models.

    Preserves `float32`/`float64` timestamp precision even inside `bfloat16` autocast regions
    and forwards `arrival_times=batch.get("arrival_times")` to the model.
    """
    times = ensure_high_precision_time(batch["times"])
    vals = batch["vals"]
    source_ids = batch["source_ids"].to(torch.long)
    weights = ensure_high_precision_time(batch["weights"])
    valid_mask = batch["valid_mask"].to(torch.bool)
    q_times = ensure_high_precision_time(batch["q_times"])
    arrival_times = batch.get("arrival_times")
    if arrival_times is not None:
        arrival_times = ensure_high_precision_time(arrival_times)

    sig = inspect.signature(model.forward)
    accepts_arrival = "arrival_times" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_arrival:
        pred, latent, aux = model(
            times,
            vals,
            source_ids,
            weights,
            valid_mask,
            q_times,
            return_attn=return_attn,
            arrival_times=arrival_times,
        )
    else:
        causal_mask = compute_causal_event_mask(times, valid_mask, q_times, arrival_times=arrival_times)
        safe_vals = torch.where(causal_mask.unsqueeze(-1), vals, torch.zeros_like(vals))
        safe_w = torch.where(causal_mask, weights, torch.zeros_like(weights))
        pred, latent, aux = model(
            times,
            safe_vals,
            source_ids,
            safe_w,
            causal_mask,
            q_times,
            return_attn=return_attn,
        )

    if not isinstance(aux, dict):
        raise TypeError(f"Expected aux_dict to be dict, got {type(aux)!r}")
    return pred, latent, aux


def _make_synthetic_contract_batch(
    bsz: int = 3,
    n_events: int = 18,
    n_queries: int = 2,
    seed: int = 12345,
    include_vision: bool = True,
) -> dict[str, Tensor]:
    g = torch.Generator()
    g.manual_seed(seed)
    # Binary-exact multiples of 1/256s in [0.0, 0.5625] so +1000.0s is bit-exact in both fp32 and fp64
    raw_steps = torch.randint(0, 145, (bsz, n_events), generator=g, dtype=torch.int64)
    times = raw_steps.to(torch.float32) / 256.0
    delays = torch.randint(1, 9, (bsz, n_events), generator=g, dtype=torch.int64).to(torch.float32) / 256.0
    t_now = torch.full((bsz, 1), 0.625, dtype=torch.float32)
    arrival_times = torch.minimum(times + delays, t_now - (1.0 / 256.0))

    if include_vision:
        source_ids = torch.randint(0, 3, (bsz, n_events), generator=g, dtype=torch.long)
    else:
        source_ids = (torch.randint(0, 2, (bsz, n_events), generator=g, dtype=torch.long) * 2)

    vals = torch.zeros((bsz, n_events, SENSOR_DIM), dtype=torch.float32)
    raw_vals = torch.randn((bsz, n_events, SENSOR_DIM), generator=g, dtype=torch.float32)
    for m, (lo, hi) in enumerate(ARM_SOURCE_SLICES):
        m_mask = (source_ids == m).unsqueeze(-1)
        vals[:, :, lo:hi] = torch.where(m_mask, raw_vals[:, :, lo:hi], torch.zeros_like(raw_vals[:, :, lo:hi]))

    weights = torch.full((bsz, n_events), 0.02, dtype=torch.float32)
    valid_mask = torch.ones((bsz, n_events), dtype=torch.bool)
    valid_mask[:, -2:] = False
    if n_queries == 1:
        q_times = t_now
    else:
        offsets = (torch.arange(n_queries, dtype=torch.float32) / 64.0).unsqueeze(0)
        q_times = t_now + offsets

    return {
        "times": times,
        "arrival_times": arrival_times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
    }


@torch.no_grad()
def validate_candidate_contract(
    name: str,
    spec: dict[str, Any],
    builder: Callable[..., nn.Module],
    scales_to_check: tuple[str, ...] = ("2M",),
    shift_tol: float = 1e-4,
    leak_tol: float = 1e-7,
    pad_tol: float = 1e-5,
) -> dict[str, Any]:
    """Validate parameter fairness, tags, strict causality, N=0, NaN safety, and +1000s invariance."""
    if not isinstance(spec, dict):
        raise TypeError(f"{name}: spec must be a dict, got {type(spec)!r}")
    if "uses_geometric_prior" not in spec or not isinstance(spec["uses_geometric_prior"], bool):
        raise ValueError(f"{name}: spec must explicitly declare boolean 'uses_geometric_prior'")

    low_param_ref = bool(spec.get("low_param_reference", False))
    param_counts: dict[str, dict[str, int]] = {}

    for scale in scales_to_check:
        if scale not in PARAM_BUDGETS:
            raise ValueError(f"Unsupported scale {scale!r}; expected one of {tuple(PARAM_BUDGETS)}")
        lo_p, hi_p = PARAM_BUDGETS[scale]
        param_counts[scale] = {}
        for d_out in (29, 30):
            mod = builder(
                name,
                d_in=SENSOR_DIM,
                d_out=d_out,
                source_slices=ARM_SOURCE_SLICES,
                window_s=ARM_WINDOW_S,
                scale=scale,
            )
            n_p = count_parameters(mod)
            param_counts[scale][f"d_out_{d_out}"] = n_p
            if scale == "2M":
                if low_param_ref:
                    if not (1 <= n_p <= hi_p):
                        raise ValueError(f"{name} (low_param_reference): invalid 2M param count {n_p}")
                elif not (lo_p <= n_p <= hi_p):
                    raise ValueError(
                        f"{name}: scale='2M' d_out={d_out} has {n_p:,} params, outside [{lo_p:,}, {hi_p:,}]"
                    )
            elif not low_param_ref and not (lo_p <= n_p <= hi_p):
                raise ValueError(
                    f"{name}: scale={scale!r} d_out={d_out} has {n_p:,} params, outside [{lo_p:,}, {hi_p:,}]"
                )

    model = builder(
        name,
        d_in=SENSOR_DIM,
        d_out=29,
        source_slices=ARM_SOURCE_SLICES,
        window_s=ARM_WINDOW_S,
        scale="2M",
    )
    model.eval()

    # 1. Nominal forward shape & finiteness
    batch = _make_synthetic_contract_batch(bsz=3, n_events=18, n_queries=2, seed=202615)
    pred, latent, aux = forward_exp015_model(model, batch)
    if pred.shape != (3, 2, 29):
        raise ValueError(f"{name}: expected pred shape (3, 2, 29), got {tuple(pred.shape)}")
    if latent.ndim != 3 or latent.shape[:2] != (3, 2):
        raise ValueError(f"{name}: expected latent shape (3, 2, D), got {tuple(latent.shape)}")
    if not (torch.isfinite(pred).all() and torch.isfinite(latent).all()):
        raise ValueError(f"{name}: non-finite output on nominal batch")

    # 2. Strict t_arrival <= t_now causality (0.0 future-arrival leakage)
    b_arr_a = {k: v.clone() for k, v in batch.items()}
    b_arr_b = {k: v.clone() for k, v in batch.items()}
    # Event 4 was captured in the past (t_capture <= t_now), but has NOT arrived yet (t_arrival > t_now)!
    b_arr_a["valid_mask"][:, 4] = True
    b_arr_b["valid_mask"][:, 4] = True
    b_arr_a["arrival_times"][:, 4] = b_arr_a["q_times"][:, 0] + 0.05
    b_arr_b["arrival_times"][:, 4] = b_arr_b["q_times"][:, 0] + 0.05
    b_arr_a["vals"][:, 4, :] = -75.0
    b_arr_b["vals"][:, 4, :] = +125.0
    pa_arr, _, _ = forward_exp015_model(model, b_arr_a)
    pb_arr, _, _ = forward_exp015_model(model, b_arr_b)
    future_arrival_leak = float((pa_arr - pb_arr).abs().max().item())
    if not (future_arrival_leak <= leak_tol):
        raise ValueError(f"{name}: future arrival leakage {future_arrival_leak:.3e} > {leak_tol:.1e}")

    # 3. Strict t_capture <= t_now causality (0.0 future-capture leakage even if arrival_times omitted)
    b_cap_a = {k: v.clone() for k, v in batch.items() if k != "arrival_times"}
    b_cap_b = {k: v.clone() for k, v in batch.items() if k != "arrival_times"}
    b_cap_a["valid_mask"][:, 5] = True
    b_cap_b["valid_mask"][:, 5] = True
    b_cap_a["times"][:, 5] = b_cap_a["q_times"][:, 0] + 0.04
    b_cap_b["times"][:, 5] = b_cap_b["q_times"][:, 0] + 0.04
    b_cap_a["vals"][:, 5, :] = -90.0
    b_cap_b["vals"][:, 5, :] = +110.0
    pa_cap, _, _ = forward_exp015_model(model, b_cap_a)
    pb_cap, _, _ = forward_exp015_model(model, b_cap_b)
    future_capture_leak = float((pa_cap - pb_cap).abs().max().item())
    if not (future_capture_leak <= leak_tol):
        raise ValueError(f"{name}: future capture leakage {future_capture_leak:.3e} > {leak_tol:.1e}")

    # 4. N=0 empty stream -> exact 0.0 output (both all-False valid_mask AND all-unarrived events)
    b_empty = {k: v.clone() for k, v in batch.items()}
    b_empty["valid_mask"].zero_()
    p_empty, l_empty, _ = forward_exp015_model(model, b_empty)
    if not (torch.isfinite(p_empty).all() and torch.isfinite(l_empty).all()):
        raise ValueError(f"{name}: NaN/Inf on N=0 empty batch")
    empty_max_abs = float(p_empty.abs().max().item())
    if empty_max_abs != 0.0:
        raise ValueError(f"{name}: N=0 empty batch must output exact 0.0, got max_abs={empty_max_abs:.3e}")

    b_unarrived = {k: v.clone() for k, v in batch.items()}
    b_unarrived["arrival_times"] = b_unarrived["q_times"][:, 0:1].expand_as(b_unarrived["times"]) + 0.25
    p_unarr, l_unarr, _ = forward_exp015_model(model, b_unarrived)
    if not (torch.isfinite(p_unarr).all() and torch.isfinite(l_unarr).all()):
        raise ValueError(f"{name}: NaN/Inf when all events have t_arrival > t_now")
    unarr_max_abs = float(p_unarr.abs().max().item())
    if unarr_max_abs != 0.0:
        raise ValueError(
            f"{name}: batch with 0 arrived events must output exact 0.0, got max_abs={unarr_max_abs:.3e}"
        )

    # 5. Missing-vision NaN safety
    b_novis = _make_synthetic_contract_batch(bsz=2, n_events=14, n_queries=2, seed=9981, include_vision=False)
    p_novis, l_novis, _ = forward_exp015_model(model, b_novis)
    if not (torch.isfinite(p_novis).all() and torch.isfinite(l_novis).all()):
        raise ValueError(f"{name}: NaN/Inf when VISION modality is completely absent")

    # 6. +1000.0s global clock-shift invariance
    b_shift = {k: v.clone() for k, v in batch.items()}
    b_shift["times"] = b_shift["times"] + 1000.0
    b_shift["arrival_times"] = b_shift["arrival_times"] + 1000.0
    b_shift["q_times"] = b_shift["q_times"] + 1000.0
    p_shift, _, _ = forward_exp015_model(model, b_shift)
    clock_shift_diff = float((pred - p_shift).abs().max().item())
    if not (clock_shift_diff < shift_tol):
        raise ValueError(f"{name}: +1000s clock-shift drift {clock_shift_diff:.3e} >= {shift_tol:.1e}")

    # 7. Batch-size / padding invariance (B=1 trimmed vs B=3 padded)
    valid_len_0 = int(batch["valid_mask"][0].sum().item())
    b_single = {
        "times": batch["times"][0:1, :valid_len_0],
        "arrival_times": batch["arrival_times"][0:1, :valid_len_0],
        "vals": batch["vals"][0:1, :valid_len_0],
        "source_ids": batch["source_ids"][0:1, :valid_len_0],
        "weights": batch["weights"][0:1, :valid_len_0],
        "valid_mask": batch["valid_mask"][0:1, :valid_len_0],
        "q_times": batch["q_times"][0:1],
    }
    p_single, _, _ = forward_exp015_model(model, b_single)
    batch_pad_diff = float((pred[0:1] - p_single).abs().max().item())
    if not (batch_pad_diff < pad_tol):
        raise ValueError(f"{name}: B=1 vs B=3 padding drift {batch_pad_diff:.3e} >= {pad_tol:.1e}")

    # 8. Geometric-prior ablation hook verification if declared
    geo_ablation_checked = False
    if spec["uses_geometric_prior"]:
        setattr(model, "ablate_mode", "no_geo_prior")
        try:
            p_nogeo, _, _ = forward_exp015_model(model, batch)
            if not torch.isfinite(p_nogeo).all():
                raise ValueError(f"{name}: non-finite output under ablate_mode='no_geo_prior'")
            geo_ablation_checked = True
        finally:
            setattr(model, "ablate_mode", None)

    return {
        "name": name,
        "passed": True,
        "uses_geometric_prior": spec["uses_geometric_prior"],
        "low_param_reference": low_param_ref,
        "param_counts": param_counts,
        "future_arrival_leakage": future_arrival_leak,
        "future_capture_leakage": future_capture_leak,
        "empty_stream_max_abs": empty_max_abs,
        "clock_shift_1000s_max_diff": clock_shift_diff,
        "batch_padding_max_diff": batch_pad_diff,
        "geo_ablation_checked": geo_ablation_checked,
    }


__all__ = [
    "ARM_GRID_STEPS",
    "ARM_SOURCE_SLICES",
    "ARM_WINDOW_S",
    "CAUSAL_TIME_EPS_S",
    "FULL_STATE_COMPONENT_SLICES",
    "FULL_STATE_DIM",
    "LEGACY_12D_IN_FULL25_INDICES",
    "PARAM_BUDGETS",
    "SENSOR_DIM",
    "VALID_ABLATE_MODES",
    "compute_causal_event_mask",
    "count_parameters",
    "ensure_high_precision_time",
    "forward_exp015_model",
    "task_action_dim",
    "task_model_out_dim",
    "validate_candidate_contract",
]
