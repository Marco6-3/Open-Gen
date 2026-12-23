"""Orthogonal physical-time counterfactual interventions (CF-0..CF-5) & invariant checks.

Directly fixes all Exp009 probe_timescales.py counterfactual flaws (Audit A1-A3):
  - CF-0: Clock-origin shift invariance (+C s applied to both obs and action times).
  - CF-1: True Exp008 D erasure: linspace(t_cutoff, t_anchor, n_v) — erases BOTH
          historical intervals AND latest observation age (unlike Exp009's endpoint lock!).
  - CF-2a: True D2 global latest-age lock: locks global max t_last, spaces earlier uniformly.
  - CF-2b: Per-modality latest-age lock (D2_mod): locks EACH modality's exact t_last_m.
  - CF-3: Single-modality latest-age shift: shifts ONLY modality m by -age_delta_ns,
          preserving within-modality spacing and all other modalities' timestamps.
  - CF-4: Pure interior interval perturbation (uniformize / scramble / stretch interior
          while locking endpoints and per-modality latest timestamps).
  - CF-5a / CF-5b: Pure action execution time interventions (shift start delay d_t or
          rescale chunk step cadence dt_a while holding all obs tokens & t_o identical).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from exp010.contracts import NS_PER_S, Modality, PhysicalTimeBatch


def _linspace_int64_tensor(start_ns: int, end_ns: int, count: int, device: torch.device) -> Tensor:
    if count <= 0:
        return torch.empty(0, dtype=torch.int64, device=device)
    if count == 1:
        return torch.tensor([int(end_ns)], dtype=torch.int64, device=device)
    vals = [
        int(round(start_ns + (end_ns - start_ns) * (i / (count - 1))))
        for i in range(count)
    ]
    vals[0] = int(start_ns)
    vals[-1] = int(end_ns)
    return torch.tensor(vals, dtype=torch.int64, device=device)


def apply_cf0_clock_shift(batch: PhysicalTimeBatch, shift_s: float = 1000.0) -> PhysicalTimeBatch:
    """CF-0: Shift ALL timestamps (obs, t_decide, action) by the exact same constant +C."""
    out = batch.clone()
    shift_ns = int(round(shift_s * NS_PER_S))
    out.obs_times_ns = out.obs_times_ns + shift_ns
    out.t_decide_ns = out.t_decide_ns + shift_ns
    out.action_times_ns = out.action_times_ns + shift_ns
    if out.true_obs_times_ns is not None:
        out.true_obs_times_ns = out.true_obs_times_ns + shift_ns
    out.meta["cf_mode"] = "CF-0_clock_shift"
    out.meta["cf_shift_ns"] = shift_ns
    return out


def apply_cf1_true_exp008_d(batch: PhysicalTimeBatch) -> PhysicalTimeBatch:
    """CF-1: True Exp008 D erasure over [t_cutoff, t_anchor] (erases intervals AND latest age)."""
    out = batch.clone()
    dev = out.device
    for bi in range(out.batch_size):
        valid = out.obs_valid[bi]
        v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
        n_v = int(v_idx.numel())
        if n_v == 0:
            continue
        t_anchor = int(out.t_decide_ns[bi].item()) - int(out.nominal_delay_ns[bi].item())
        t_cutoff = t_anchor - int(out.history_horizon_ns[bi].item())
        out.obs_times_ns[bi, v_idx] = _linspace_int64_tensor(t_cutoff, t_anchor, n_v, dev)
    out.meta["cf_mode"] = "CF-1_true_exp008_D"
    return out


def apply_cf2a_global_latest_locked(batch: PhysicalTimeBatch) -> PhysicalTimeBatch:
    """CF-2a: True D2 — lock global latest valid timestamp, uniformize earlier history."""
    out = batch.clone()
    dev = out.device
    for bi in range(out.batch_size):
        valid = out.obs_valid[bi]
        v_idx = valid.nonzero(as_tuple=False).squeeze(-1)
        n_v = int(v_idx.numel())
        if n_v == 0:
            continue
        t_last = int(out.obs_times_ns[bi, v_idx[-1]].item())
        t_anchor = int(out.t_decide_ns[bi].item()) - int(out.nominal_delay_ns[bi].item())
        t_cutoff = min(t_anchor - int(out.history_horizon_ns[bi].item()), t_last)
        out.obs_times_ns[bi, v_idx] = _linspace_int64_tensor(t_cutoff, t_last, n_v, dev)
    out.meta["cf_mode"] = "CF-2a_global_D2"
    return out


def apply_cf2b_per_modality_latest_locked(batch: PhysicalTimeBatch) -> PhysicalTimeBatch:
    """CF-2b: D2_mod — lock EACH modality's exact latest timestamp; uniformize earlier per modality."""
    out = batch.clone()
    dev = out.device
    for bi in range(out.batch_size):
        valid = out.obs_valid[bi]
        mods = out.obs_modality[bi]
        t_anchor = int(out.t_decide_ns[bi].item()) - int(out.nominal_delay_ns[bi].item())
        t_cutoff_base = t_anchor - int(out.history_horizon_ns[bi].item())
        present_mods = torch.unique(mods[valid]).tolist()
        for m_id in present_mods:
            m_idx = (valid & (mods == int(m_id))).nonzero(as_tuple=False).squeeze(-1)
            n_m = int(m_idx.numel())
            if n_m <= 1:
                continue
            t_last_m = int(out.obs_times_ns[bi, m_idx[-1]].item())
            t_start_m = min(t_cutoff_base, t_last_m)
            out.obs_times_ns[bi, m_idx] = _linspace_int64_tensor(t_start_m, t_last_m, n_m, dev)
    out.meta["cf_mode"] = "CF-2b_per_modality_D2_mod"
    return out


def apply_cf3_modality_age_shift(
    batch: PhysicalTimeBatch,
    *,
    target_modality: Modality,
    age_delta_ms: float = 80.0,
) -> PhysicalTimeBatch:
    """CF-3: Shift ONLY ``target_modality`` timestamps so its age changes by ``age_delta_ms``.

    Positive ``age_delta_ms`` makes the modality older (shifts timestamps earlier by
    ``age_delta_ms``, always strictly causal). Negative ``age_delta_ms`` shifts timestamps
    later, clamped per-sample to ``t_decide_ns`` so causality is never violated.
    """
    out = batch.clone()
    delta_ns = int(round(age_delta_ms * 1e6))
    applied_shifts: list[int] = []
    for bi in range(out.batch_size):
        m_mask = out.obs_valid[bi] & (out.obs_modality[bi] == int(target_modality))
        m_idx = m_mask.nonzero(as_tuple=False).squeeze(-1)
        if m_idx.numel() == 0:
            applied_shifts.append(0)
            continue
        t_dec = int(out.t_decide_ns[bi].item())
        t_max_m = int(out.obs_times_ns[bi, m_idx].max().item())
        # Timestamp shift = -delta_ns (older => smaller t_sample)
        raw_shift = -delta_ns
        clamped_shift = min(raw_shift, t_dec - t_max_m)
        out.obs_times_ns[bi, m_idx] = out.obs_times_ns[bi, m_idx] + clamped_shift
        applied_shifts.append(clamped_shift)
    out.meta["cf_mode"] = f"CF-3_mod{int(target_modality)}_age_{age_delta_ms:+.0f}ms"
    out.meta["cf_target_modality"] = int(target_modality)
    out.meta["cf_applied_shifts_ns"] = applied_shifts
    return out


def apply_cf4_interior_intervals(
    batch: PhysicalTimeBatch,
    *,
    variant: str = "scramble",  # "uniform_lock_ends" | "scramble" | "stretch_around_last"
    stretch_factor: float = 2.0,
    seed: int = 202610,
) -> PhysicalTimeBatch:
    """CF-4: Perturb internal inter-sample intervals ``dt_k`` per modality.

    - ``uniform_lock_ends`` & ``scramble`` lock BOTH the earliest and latest timestamp of
      each modality while altering only internal spacing.
    - ``stretch_around_last`` locks each modality's latest timestamp ``t_last_m`` and scales
      historical offsets ``t_last_m - t_k`` by ``stretch_factor`` (isolates pure dt scale!).
    """
    out = batch.clone()
    dev = out.device
    g = torch.Generator(device=dev).manual_seed(seed)
    for bi in range(out.batch_size):
        valid = out.obs_valid[bi]
        mods = out.obs_modality[bi]
        present_mods = torch.unique(mods[valid]).tolist()
        for m_id in present_mods:
            m_idx = (valid & (mods == int(m_id))).nonzero(as_tuple=False).squeeze(-1)
            n_m = int(m_idx.numel())
            if n_m < 2:
                continue
            t_sub = out.obs_times_ns[bi, m_idx]
            if variant == "uniform_lock_ends":
                out.obs_times_ns[bi, m_idx] = _linspace_int64_tensor(
                    int(t_sub[0].item()), int(t_sub[-1].item()), n_m, dev
                )
            elif variant == "scramble":
                if n_m >= 3:
                    dts = t_sub[1:] - t_sub[:-1]
                    perm = torch.randperm(dts.numel(), generator=g, device=dev)
                    # If permutation accidentally equals identity and dts are not constant, reverse
                    if bool(torch.equal(dts[perm], dts)) and int(dts.max().item()) != int(dts.min().item()):
                        perm = torch.arange(dts.numel() - 1, -1, -1, device=dev)
                    new_t = torch.cat([t_sub[:1], t_sub[:1] + torch.cumsum(dts[perm], dim=0)])
                    new_t[-1] = t_sub[-1]
                    out.obs_times_ns[bi, m_idx] = new_t
            elif variant == "stretch_around_last":
                t_last = t_sub[-1]
                offsets = t_last - t_sub  # >= 0
                scaled = torch.round(offsets.to(torch.float64) * float(stretch_factor)).to(torch.int64)
                out.obs_times_ns[bi, m_idx] = t_last - scaled
            else:
                raise ValueError(f"Unknown CF-4 variant: {variant!r}")
    out.meta["cf_mode"] = f"CF-4_{variant}"
    return out


def apply_cf5_action_time(
    batch: PhysicalTimeBatch,
    *,
    variant: str = "shift_start_delay",  # "shift_start_delay" | "scale_cadence"
    delta_delay_ms: float = 120.0,
    cadence_scale: float = 2.0,
) -> PhysicalTimeBatch:
    """CF-5: Intervene ONLY on queried action execution times ``t_{a,j}``, keeping ``O`` and ``t_o`` fixed."""
    out = batch.clone()
    if variant == "shift_start_delay":
        shift_ns = int(round(delta_delay_ms * 1e6))
        # Keep action execution causal (>= t_decide_ns)
        shifted = out.action_times_ns + shift_ns
        min_allowed = out.t_decide_ns.unsqueeze(1)
        out.action_times_ns = torch.maximum(shifted, min_allowed)
    elif variant == "scale_cadence":
        t0 = out.action_times_ns[:, :1]
        offs = out.action_times_ns - t0
        scaled = torch.round(offs.to(torch.float64) * float(cadence_scale)).to(torch.int64)
        out.action_times_ns = t0 + scaled
    else:
        raise ValueError(f"Unknown CF-5 variant: {variant!r}")
    out.meta["cf_mode"] = f"CF-5_{variant}"
    return out


def verify_counterfactual_invariants(
    base: PhysicalTimeBatch,
    cf_batch: PhysicalTimeBatch,
) -> dict[str, Any]:
    """Automated pre-flight gate verifying exact mathematical invariants of CF-0..CF-5."""
    mode = str(cf_batch.meta.get("cf_mode", ""))
    # 1. Payload, order, modality, valid mask NEVER change across any timing counterfactual
    assert torch.equal(base.obs_tokens, cf_batch.obs_tokens), f"{mode}: obs_tokens mutated!"
    assert torch.equal(base.obs_modality, cf_batch.obs_modality), f"{mode}: obs_modality mutated!"
    assert torch.equal(base.obs_valid, cf_batch.obs_valid), f"{mode}: obs_valid mutated!"

    # 2. Strict causality check on valid observation tokens: t_obs <= t_decide
    for bi in range(cf_batch.batch_size):
        v = cf_batch.obs_valid[bi]
        if bool(v.any().item()):
            max_obs = int(cf_batch.obs_times_ns[bi, v].max().item())
            t_dec = int(cf_batch.t_decide_ns[bi].item())
            assert max_obs <= t_dec, f"{mode}: causality violation max_obs={max_obs} > t_decide={t_dec}"

    # 3. Mode-specific exact assertions
    if mode.startswith("CF-0"):
        assert torch.allclose(base.obs_rel_times_s, cf_batch.obs_rel_times_s, atol=1e-6), "CF-0 relative obs times changed!"
        assert torch.allclose(base.action_rel_times_s, cf_batch.action_rel_times_s, atol=1e-6), "CF-0 relative action times changed!"
    elif mode == "CF-1_true_exp008_D":
        assert torch.equal(base.action_times_ns, cf_batch.action_times_ns)
        for bi in range(cf_batch.batch_size):
            v_idx = cf_batch.obs_valid[bi].nonzero(as_tuple=False).squeeze(-1)
            if v_idx.numel() > 0:
                t_anchor = int(cf_batch.t_decide_ns[bi].item()) - int(cf_batch.nominal_delay_ns[bi].item())
                assert int(cf_batch.obs_times_ns[bi, v_idx[-1]].item()) == t_anchor, "CF-1 must end at t_anchor!"
    elif mode == "CF-2a_global_D2":
        assert torch.equal(base.action_times_ns, cf_batch.action_times_ns)
        for bi in range(cf_batch.batch_size):
            v_idx = cf_batch.obs_valid[bi].nonzero(as_tuple=False).squeeze(-1)
            if v_idx.numel() > 0:
                assert int(cf_batch.obs_times_ns[bi, v_idx[-1]].item()) == int(base.obs_times_ns[bi, v_idx[-1]].item())
    elif mode == "CF-2b_per_modality_D2_mod":
        assert torch.equal(base.action_times_ns, cf_batch.action_times_ns)
        for bi in range(cf_batch.batch_size):
            valid = cf_batch.obs_valid[bi]
            for m_id in torch.unique(cf_batch.obs_modality[bi, valid]).tolist():
                m_idx = (valid & (cf_batch.obs_modality[bi] == int(m_id))).nonzero(as_tuple=False).squeeze(-1)
                assert int(cf_batch.obs_times_ns[bi, m_idx[-1]].item()) == int(base.obs_times_ns[bi, m_idx[-1]].item())
    elif mode.startswith("CF-3"):
        assert torch.equal(base.action_times_ns, cf_batch.action_times_ns)
        tgt_m = int(cf_batch.meta["cf_target_modality"])
        shifts = cf_batch.meta["cf_applied_shifts_ns"]
        for bi in range(cf_batch.batch_size):
            valid = cf_batch.obs_valid[bi]
            other = valid & (cf_batch.obs_modality[bi] != tgt_m)
            if bool(other.any().item()):
                assert torch.equal(base.obs_times_ns[bi, other], cf_batch.obs_times_ns[bi, other]), "CF-3 leaked into non-target modality!"
            tgt_mask = valid & (cf_batch.obs_modality[bi] == tgt_m)
            if bool(tgt_mask.any().item()):
                diff = cf_batch.obs_times_ns[bi, tgt_mask] - base.obs_times_ns[bi, tgt_mask]
                assert bool((diff == int(shifts[bi])).all().item()), "CF-3 altered internal spacing of target modality!"
    elif mode.startswith("CF-4"):
        assert torch.equal(base.action_times_ns, cf_batch.action_times_ns)
        for bi in range(cf_batch.batch_size):
            valid = cf_batch.obs_valid[bi]
            for m_id in torch.unique(cf_batch.obs_modality[bi, valid]).tolist():
                m_idx = (valid & (cf_batch.obs_modality[bi] == int(m_id))).nonzero(as_tuple=False).squeeze(-1)
                assert int(cf_batch.obs_times_ns[bi, m_idx[-1]].item()) == int(base.obs_times_ns[bi, m_idx[-1]].item()), "CF-4 altered latest age!"
                if mode in ("CF-4_uniform_lock_ends", "CF-4_scramble"):
                    assert int(cf_batch.obs_times_ns[bi, m_idx[0]].item()) == int(base.obs_times_ns[bi, m_idx[0]].item()), "CF-4 altered earliest endpoint!"
    elif mode.startswith("CF-5"):
        assert torch.equal(base.obs_times_ns, cf_batch.obs_times_ns), "CF-5 mutated obs_times_ns!"
        assert not torch.equal(base.action_times_ns, cf_batch.action_times_ns), "CF-5 failed to change action_times_ns!"

    obs_max_diff_ms = float(
        (cf_batch.obs_times_ns[cf_batch.obs_valid] - base.obs_times_ns[base.obs_valid]).abs().max().item() / 1e6
    ) if bool(base.obs_valid.any().item()) else 0.0
    act_max_diff_ms = float(
        (cf_batch.action_times_ns - base.action_times_ns).abs().max().item() / 1e6
    )
    return {
        "cf_mode": mode,
        "invariants_ok": True,
        "obs_times_max_abs_diff_ms": round(obs_max_diff_ms, 4),
        "action_times_max_abs_diff_ms": round(act_max_diff_ms, 4),
    }


def _masked_action_rmse(pred: Tensor, target: Tensor, action_valid: Tensor) -> float:
    mask = action_valid.unsqueeze(1).expand_as(target).to(torch.float64)
    diff2 = ((pred.to(torch.float64) - target.to(torch.float64)) ** 2) * mask
    denom = float(mask.sum().clamp(min=1.0).item())
    return float(torch.sqrt(diff2.sum() / denom).item())


def run_counterfactual_suite(
    policy: Any,
    batch: PhysicalTimeBatch,
    *,
    target_modality_cf3: Modality = Modality.POS,
    age_delta_ms: float = 100.0,
    action_delay_shift_ms: float = 120.0,
    steps: int | None = None,
) -> dict[str, Any]:
    """Run all CF-0..CF-5 interventions on ``policy`` with full-active-dim RMSE & output-shift audit."""
    base_pred, _ = policy.predict_chunk(batch, steps=steps)
    base_rmse = _masked_action_rmse(base_pred, batch.action_targets, batch.action_valid)

    interventions: dict[str, PhysicalTimeBatch] = {
        "CF-0_clock_shift_1000s": apply_cf0_clock_shift(batch, shift_s=1000.0),
        "CF-1_true_exp008_D": apply_cf1_true_exp008_d(batch),
        "CF-2a_global_D2": apply_cf2a_global_latest_locked(batch),
        "CF-2b_per_modality_D2_mod": apply_cf2b_per_modality_latest_locked(batch),
        "CF-3_modality_age_shift": apply_cf3_modality_age_shift(
            batch, target_modality=target_modality_cf3, age_delta_ms=age_delta_ms
        ),
        "CF-4a_interior_scramble": apply_cf4_interior_intervals(batch, variant="scramble"),
        "CF-4b_interior_stretch_2x": apply_cf4_interior_intervals(
            batch, variant="stretch_around_last", stretch_factor=2.0
        ),
        "CF-5a_action_delay_shift": apply_cf5_action_time(
            batch, variant="shift_start_delay", delta_delay_ms=action_delay_shift_ms
        ),
        "CF-5b_action_cadence_2x": apply_cf5_action_time(
            batch, variant="scale_cadence", cadence_scale=2.0
        ),
    }

    report: dict[str, Any] = {
        "base_rmse": round(base_rmse, 6),
        "interventions": {},
    }
    mask = batch.action_valid.unsqueeze(1).expand_as(base_pred).to(torch.float64)
    denom = float(mask.sum().clamp(min=1.0).item())

    for name, cf_b in interventions.items():
        inv = verify_counterfactual_invariants(batch, cf_b)
        cf_pred, _ = policy.predict_chunk(cf_b, steps=steps)
        cf_rmse = _masked_action_rmse(cf_pred, batch.action_targets, batch.action_valid)
        pred_shift_rmse = float(
            torch.sqrt((((cf_pred.to(torch.float64) - base_pred.to(torch.float64)) ** 2) * mask).sum() / denom).item()
        )
        pred_shift_max = float(
            ((cf_pred.to(torch.float64) - base_pred.to(torch.float64)).abs() * mask).max().item()
        )
        report["interventions"][name] = {
            **inv,
            "rmse": round(cf_rmse, 6),
            "delta_rmse_vs_base": round(cf_rmse - base_rmse, 6),
            "pred_shift_rmse": round(pred_shift_rmse, 6),
            "pred_shift_max_abs": round(pred_shift_max, 6),
        }
    return report
