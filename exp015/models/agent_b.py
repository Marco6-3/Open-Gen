"""Agent B: Object-Centric Geometric Representation Candidates for Open-Gen Exp015.

Exports two strictly causal, continuous-time object-centric geometric architectures
calibrated to 2.00M (+/- 5%), 8.00M (+/- 5%), and 32.00M (+/- 5%) parameters:

1. `OCG-EntityGraph-CT`:
   Asynchronous Object-Centric Entity Graph factorizing multi-rate sensor streams into
   four persistent physical entities (`ARM_KIN`, `END_EFFECTOR`, `OBJECT`, `GOAL`).
   Uses float64 Voronoi Wrist-velocity Riemann integration for delay-compensated 3D EE
   extrapolation, SO(2)^4 trigonometric joint-chain harmonics, asynchronous CT-RoPE
   event-to-entity cross-attention, and directed yaw-frame 3D relational edge message
   passing.

2. `OCG-BilinearJ-CT`:
   Full-resolution Continuous-Time RoPE Multimodal Event Stream augmented with Layer-0
   delay-compensated modality anchors (`PROPRIO`, `VISION`, `WRIST`), per-modality
   calibrated log-measure weighting, and an explicit low-rank factorized Jacobian-transpose
   (`J(q)^T Delta_p`) bilinear kinematic-spatial readout field.

Rule III.7 Compliance:
  - Both models explicitly declare `"uses_geometric_prior": True` in `CANDIDATE_SPECS`.
  - Both models never touch MuJoCo ground-truth state or simulator APIs; all geometric
    features are derived purely from causally arrived sensor payload slices
    (`times <= t_now` and `arrival_times <= t_now` verified in `torch.float64`).
  - Setting `model.ablate_mode = "no_geo_prior"` strictly zeroes all explicit geometric
    and kinematic coordinate features (relative displacements, distances, unit vectors,
    yaw rotations, trigonometric joint harmonics, kinematic extrapolations, and bilinear
    outer-product terms) while keeping the continuous-time neural trunk active.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

VALID_ABLATE_MODES: frozenset[str | None] = frozenset(
    {
        None,
        "none",
        "no_geo_prior",
        "no_timestamps",
        "no_age",
        "no_modality_id",
        "no_cross_modal",
    }
)

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "OCG-EntityGraph-CT": {
        "agent": "Agent_B",
        "family": "Object_Centric_Geometric",
        "uses_geometric_prior": True,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": [
            "no_geo_prior",
            "no_timestamps",
            "no_age",
            "no_modality_id",
            "no_cross_modal",
        ],
        "description": (
            "Asynchronous Object-Centric Entity Graph (Arm, EE, Object, Goal) with "
            "float64 Voronoi Wrist-velocity kinematic extrapolation, SO(2)^4 joint "
            "harmonics, and directed yaw-frame 3D relational edge message passing."
        ),
    },
    "OCG-BilinearJ-CT": {
        "agent": "Agent_B",
        "family": "Object_Centric_Geometric",
        "uses_geometric_prior": True,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": [
            "no_geo_prior",
            "no_timestamps",
            "no_age",
            "no_modality_id",
            "no_cross_modal",
        ],
        "description": (
            "Continuous-Time RoPE Multimodal Event Stream with Layer-0 delay-compensated "
            "modality anchors and an explicit low-rank factorized Jacobian-transpose "
            "(J(q)^T Delta_p) bilinear readout field."
        ),
    },
}


# ---------------------------------------------------------------------------
# Strict Float64 / Float32 Causal Time & Geometry Primitives
# ---------------------------------------------------------------------------


def _smooth_norm(vec: Tensor, eps: float = 1e-8) -> Tensor:
    """Differentiable Euclidean norm with finite gradient at exact zero."""
    return torch.sqrt(torch.sum(vec * vec, dim=-1, keepdim=True) + eps) - math.sqrt(eps)


def _unit_dir(vec: Tensor, eps: float = 1e-6) -> Tensor:
    """Differentiable unit direction vector safe at exact zero displacement."""
    denom = torch.sqrt(torch.sum(vec * vec, dim=-1, keepdim=True) + eps)
    return vec / denom


def _rotate_world_to_yaw(vec3: Tensor, cos_q0: Tensor, sin_q0: Tensor) -> Tensor:
    """Rotate 3D world vector by R_z(-q0) into the arm's sagittal yaw plane."""
    vx = vec3[..., 0:1]
    vy = vec3[..., 1:2]
    vz = vec3[..., 2:3]
    rx = cos_q0 * vx + sin_q0 * vy
    ry = -sin_q0 * vx + cos_q0 * vy
    return torch.cat([rx, ry, vz], dim=-1)


def _joint_chain_harmonics(q: Tensor) -> Tensor:
    """12D universal SO(2)^4 articulated serial-chain trigonometric harmonics (zero link lengths)."""
    q1 = q[..., 1:2]
    q2 = q[..., 2:3]
    q3 = q[..., 3:4]
    q12 = q1 + q2
    q123 = q12 + q3
    return torch.cat(
        [
            torch.sin(q),
            torch.cos(q),
            torch.sin(q12),
            torch.cos(q12),
            torch.sin(q123),
            torch.cos(q123),
        ],
        dim=-1,
    )


def _disp_features(
    delta_world: Tensor,
    cos_q0: Tensor,
    sin_q0: Tensor,
    valid_pair: Tensor,
) -> Tensor:
    """13D relational 3D displacement features: world, yaw-aligned, norm, RBFs, unit dir."""
    mask_f = valid_pair.to(delta_world.dtype)
    dw = delta_world * mask_f
    dyaw = _rotate_world_to_yaw(dw, cos_q0, sin_q0) * mask_f
    dist = _smooth_norm(dw) * mask_f
    sq = torch.sum(dw * dw, dim=-1, keepdim=True)
    # Multi-scale proximity kernels matching manipulation regimes (1.5cm grasp, 4cm push/reach, 12cm approach)
    rbf_fine = (torch.exp(-sq / (0.018 * 0.018)) * mask_f)
    rbf_mid = (torch.exp(-sq / (0.045 * 0.045)) * mask_f)
    rbf_coarse = (torch.exp(-sq / (0.140 * 0.140)) * mask_f)
    udir = _unit_dir(dw) * mask_f
    return torch.cat([dw, dyaw, dist, rbf_fine, rbf_mid, rbf_coarse, udir], dim=-1)


def _age_fourier_features(age_s: Tensor, window_s: float) -> Tensor:
    """6D smooth bounded observation-age encoding in float32."""
    a = age_s.clamp(min=0.0, max=10.0)
    norm_a = (a / max(window_s, 0.05)).clamp(max=5.0)
    return torch.cat(
        [
            norm_a,
            torch.exp(-a / 0.04),
            torch.exp(-a / 0.18),
            torch.exp(-a / 0.60),
            torch.sin(2.0 * math.pi * norm_a),
            torch.cos(2.0 * math.pi * norm_a) - 1.0,
        ],
        dim=-1,
    )


class ShiftInvariantCTRoPE(nn.Module):
    """Continuous-time Rotary Position Embedding operating on float64-derived relative times."""

    omega: Tensor

    def __init__(self, head_dim: int, min_period: float = 0.02, max_period: float = 12.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        half = head_dim // 2
        exps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
        periods = min_period * ((max_period / min_period) ** exps)
        omega = (2.0 * math.pi / periods).to(torch.float32)
        self.register_buffer("omega", omega, persistent=False)

    def apply(self, x: Tensor, rel_times: Tensor) -> Tensor:
        """Rotate `x` (`[B, H, L, Dh]`) by `rel_times` (`[B, L]`) computed in FP32."""
        orig_dtype = x.dtype
        t = rel_times.to(torch.float32)
        angles = t.unsqueeze(-1) * self.omega.view(1, 1, -1)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        xf = x.to(torch.float32)
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.cat([out1, out2], dim=-1).to(orig_dtype)


@dataclass
class CausalGeometricSummary:
    """Strictly causal, permutation-invariant physical & geometric snapshot at `t_now` and `q_times`."""

    causal_mask: Tensor  # [B, N] bool
    has_any: Tensor  # [B] bool
    rel_t: Tensor  # [B, N] float32 (t_cap - t_now)
    rel_q: Tensor  # [B, Q] float32 (t_q - t_now)
    vals_clean: Tensor  # [B, N, d_in] float32
    src_clean: Tensor  # [B, N] long
    w_clean: Tensor  # [B, N] float32
    has_mod: Tensor  # [B, 3] bool
    ages_now: Tensor  # [B, 3] float32
    ages_q: Tensor  # [B, Q, 3] float32
    # Per-query [B, Q, *] physical & geometric features (zeroed under ablate_mode == "no_geo_prior")
    arm_feat: Tensor  # [B, Q, 30]
    ee_feat: Tensor  # [B, Q, 26]
    obj_feat: Tensor  # [B, Q, 22]
    goal_feat: Tensor  # [B, Q, 10]
    # Entity 3D positions & velocities [B, Q, 4, 3] for (ARM_BASE, EE, OBJ, GOAL)
    entity_pos: Tensor  # [B, Q, 4, 3]
    entity_vel: Tensor  # [B, Q, 4, 3]
    entity_pos_valid: Tensor  # [B, Q, 4] bool
    cos_q0: Tensor  # [B, Q, 1]
    sin_q0: Tensor  # [B, Q, 1]
    # Event-level local geometric enrichment [B, N, 16]
    event_geo: Tensor  # [B, N, 16]
    # Global relational geometric vector [B, Q, 39] (3 pairs x 13D)
    rel_triad_feat: Tensor  # [B, Q, 39]


def extract_causal_geometry(
    times: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    weights: Tensor,
    valid_mask: Tensor,
    q_times: Tensor,
    arrival_times: Tensor | None,
    window_s: float,
    ablate_mode: str | None,
) -> CausalGeometricSummary:
    """Filter unarrived/future events in float64 and build permutation-invariant geometric features."""
    if ablate_mode not in VALID_ABLATE_MODES:
        raise ValueError(f"Unsupported ablate_mode={ablate_mode!r}; expected one of {sorted(str(m) for m in VALID_ABLATE_MODES)}")

    device = vals.device
    bsz, n_tok, d_in = vals.shape
    n_q = q_times.shape[1]

    t_cap_64 = times.to(torch.float64)
    t_q_64 = q_times.to(torch.float64)
    t_now_64 = t_q_64[:, 0:1]  # [B, 1] decision wall-clock timestamp

    causal_mask = valid_mask.bool() & (t_cap_64 <= (t_now_64 + 1e-11))
    if arrival_times is not None:
        t_arr_64 = arrival_times.to(torch.float64)
        causal_mask = causal_mask & (t_arr_64 <= (t_now_64 + 1e-11))

    has_any = causal_mask.any(dim=1)  # [B]

    # Clean inputs via torch.where BEFORE any arithmetic so NaN/1e12 future spikes have 0.0 effect
    vals_f32 = torch.where(causal_mask.unsqueeze(-1), vals.to(torch.float32), torch.zeros((bsz, n_tok, d_in), device=device, dtype=torch.float32))
    src_clean = torch.where(causal_mask, source_ids.to(torch.long).clamp(min=0, max=15), torch.zeros((bsz, n_tok), device=device, dtype=torch.long))
    w_clean = torch.where(causal_mask, weights.to(torch.float32).clamp(min=1e-6), torch.ones((bsz, n_tok), device=device, dtype=torch.float32))

    rel_t_64 = torch.where(causal_mask, t_cap_64 - t_now_64, torch.zeros_like(t_cap_64))
    rel_t = rel_t_64.to(torch.float32)  # [B, N]
    rel_q = (t_q_64 - t_now_64).to(torch.float32)  # [B, Q]

    no_ts = ablate_mode == "no_timestamps"
    no_age = ablate_mode in ("no_age", "no_timestamps")
    no_geo = ablate_mode == "no_geo_prior"
    no_cm = ablate_mode == "no_cross_modal"

    if no_ts:
        rel_t = torch.zeros_like(rel_t)
        rel_q = torch.zeros_like(rel_q)
        w_clean = torch.ones_like(w_clean)

    # Pad/slice to standard 30D physical schema safely even if d_in != 30 in synthetic unit tests
    if d_in >= 30:
        v30 = vals_f32[:, :, :30]
    else:
        v30 = F.pad(vals_f32, (0, 30 - d_in))

    neg_inf = torch.tensor(-1e30, device=device, dtype=torch.float64)
    pos_inf = torch.tensor(1e30, device=device, dtype=torch.float64)

    # Tie-averaged latest & second-latest packet extractor per modality m in {0, 1, 2}
    mod_slices = ((0, 14), (14, 23), (23, 30))
    latest_vals: list[Tensor] = []
    prev_vals: list[Tensor] = []
    has_mods: list[Tensor] = []
    has_prevs: list[Tensor] = []
    t_latests_64: list[Tensor] = []
    dt_pairs: list[Tensor] = []

    for m, (lo, hi) in enumerate(mod_slices):
        dm = hi - lo
        if n_tok == 0:
            has_m = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            has_p = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
            t_lat = t_now_64.clone()
            lat_v = torch.zeros((bsz, dm), device=device, dtype=torch.float32)
            prv_v = torch.zeros((bsz, dm), device=device, dtype=torch.float32)
            dt_p = torch.ones((bsz, 1), device=device, dtype=torch.float32)
        else:
            mask_m = causal_mask & (src_clean == m)  # [B, N]
            has_m = mask_m.any(dim=1, keepdim=True)  # [B, 1]
            t_m = torch.where(mask_m, t_cap_64, neg_inf)
            t_lat = t_m.max(dim=1, keepdim=True).values  # [B, 1] float64
            is_lat = mask_m & (t_cap_64 >= (t_lat - 1e-11))
            w_lat = is_lat.to(torch.float32) / is_lat.to(torch.float32).sum(dim=1, keepdim=True).clamp(min=1.0)
            lat_v = torch.einsum("bn,bnd->bd", w_lat, v30[:, :, lo:hi])
            lat_v = torch.where(has_m, lat_v, torch.zeros_like(lat_v))

            mask_p = mask_m & (t_cap_64 < (t_lat - 1e-4))
            has_p = mask_p.any(dim=1, keepdim=True)
            t_prv = torch.where(mask_p, t_cap_64, neg_inf).max(dim=1, keepdim=True).values
            is_prv = mask_p & (t_cap_64 >= (t_prv - 1e-11))
            w_prv = is_prv.to(torch.float32) / is_prv.to(torch.float32).sum(dim=1, keepdim=True).clamp(min=1.0)
            prv_v = torch.einsum("bn,bnd->bd", w_prv, v30[:, :, lo:hi])
            prv_v = torch.where(has_p, prv_v, torch.zeros_like(prv_v))
            dt_p = torch.where(has_m & has_p, (t_lat - t_prv).to(torch.float32).clamp(min=5e-3), torch.ones((bsz, 1), device=device, dtype=torch.float32))
            t_lat = torch.where(has_m, t_lat, t_now_64)

        latest_vals.append(lat_v)
        prev_vals.append(prv_v)
        has_mods.append(has_m)
        has_prevs.append(has_p)
        t_latests_64.append(t_lat)
        dt_pairs.append(dt_p)

    has_mod = torch.cat(has_mods, dim=1)  # [B, 3]
    t_lat_stack_64 = torch.cat(t_latests_64, dim=1)  # [B, 3] float64

    ages_now_raw = (t_now_64 - t_lat_stack_64).to(torch.float32).clamp(min=0.0, max=10.0)
    ages_now = torch.where(has_mod, ages_now_raw, torch.full_like(ages_now_raw, window_s))  # [B, 3]

    # Per-query modality ages [B, Q, 3]
    ages_q_raw = (t_q_64.unsqueeze(-1) - t_lat_stack_64.unsqueeze(1)).to(torch.float32).clamp(min=-2.0, max=10.0)
    ages_q = torch.where(has_mod.unsqueeze(1), ages_q_raw, torch.full_like(ages_q_raw, window_s))
    if no_age:
        ages_now = torch.zeros_like(ages_now)
        ages_q = torch.zeros_like(ages_q)

    # Unpack latest sensor slices
    prop_lat = latest_vals[0]  # [B, 14]: q(4), qvel*0.25(4), ctrl(4), grip_w_s(1), grip_vel_s(1)
    vis_lat = latest_vals[1]  # [B, 9]: ee_pos(3), obj_pos(3), goal_pos(3)
    vis_prv = prev_vals[1]  # [B, 9]
    wrist_lat = latest_vals[2]  # [B, 7]: ee_vel*0.5(3), cforce*0.1(3), touch*0.3(1)

    has_prop = has_mods[0]  # [B, 1]
    has_vis = has_mods[1]  # [B, 1]
    has_wrist = has_mods[2]  # [B, 1]
    has_vis_2 = has_vis & has_prevs[1]  # [B, 1]

    q_lat = prop_lat[:, 0:4]
    qvel_lat = prop_lat[:, 4:8] * 4.0  # unscaled rad/s
    ctrl_lat = prop_lat[:, 8:12]
    grip_lat = prop_lat[:, 12:14]

    ee_vis = vis_lat[:, 0:3]
    obj_vis = vis_lat[:, 3:6]
    goal_vis = vis_lat[:, 6:9]

    ee_vel_wrist = wrist_lat[:, 0:3] * 2.0  # unscaled m/s
    cforce_lat = wrist_lat[:, 3:6]
    touch_lat = wrist_lat[:, 6:7]

    # Causal 2-frame visual finite-difference velocity (clamped for noise resilience)
    v_ee_vis_fd = torch.where(
        has_vis_2,
        ((ee_vis - vis_prv[:, 0:3]) / dt_pairs[1]).clamp(min=-1.5, max=1.5),
        torch.zeros_like(ee_vis),
    )
    v_obj_vis_fd = torch.where(
        has_vis_2,
        ((obj_vis - vis_prv[:, 3:6]) / dt_pairs[1]).clamp(min=-1.5, max=1.5),
        torch.zeros_like(obj_vis),
    )

    # Permutation-invariant float64 Voronoi Riemann integral of arrived WRIST velocity over (t_vis, t_now]
    t_vis_64 = t_latests_64[1]  # [B, 1]
    if n_tok > 0 and not (no_geo or no_age or no_cm):
        in_gap = causal_mask & (src_clean == 2) & has_vis & (t_cap_64 > (t_vis_64 + 1e-11))  # [B, N]
        has_gap_w = in_gap.any(dim=1, keepdim=True)  # [B, 1]

        ti = t_cap_64.unsqueeze(2)  # [B, N, 1]
        tj = t_cap_64.unsqueeze(1)  # [B, 1, N]
        valid_pair_ij = in_gap.unsqueeze(2) & in_gap.unsqueeze(1)

        earlier = valid_pair_ij & (tj < (ti - 1e-11))
        has_earlier = earlier.any(dim=2)  # [B, N]
        t_prev_gap = torch.where(earlier, tj, neg_inf).max(dim=2).values  # [B, N]
        left_w = torch.where(has_earlier, 0.5 * (t_cap_64 - t_prev_gap), t_cap_64 - t_vis_64)

        later = valid_pair_ij & (tj > (ti + 1e-11))
        has_later = later.any(dim=2)  # [B, N]
        t_next_gap = torch.where(later, tj, pos_inf).min(dim=2).values  # [B, N]
        right_w = torch.where(has_later, 0.5 * (t_next_gap - t_cap_64), t_now_64 - t_cap_64)

        same_t = valid_pair_ij & (torch.abs(tj - ti) <= 1e-11)
        mult = same_t.to(torch.float64).sum(dim=2).clamp(min=1.0)  # [B, N]
        vor_w = torch.where(in_gap, ((left_w + right_w) / mult).clamp(min=0.0, max=0.60), torch.zeros_like(t_cap_64)).to(torch.float32)

        wrist_v_all = v30[:, :, 23:26] * 2.0  # [B, N, 3] m/s
        dp_voronoi = torch.einsum("bn,bnd->bd", vor_w, wrist_v_all)  # [B, 3]

        age_vis_now = (t_now_64 - t_vis_64).to(torch.float32).clamp(min=0.0, max=0.25)
        wrist_fresh = has_wrist & ((t_vis_64 - t_latests_64[2]).to(torch.float32) < 0.15)
        v_fallback = torch.where(wrist_fresh, ee_vel_wrist, v_ee_vis_fd)
        dp_ee_now = torch.where(has_gap_w, dp_voronoi, v_fallback * age_vis_now)
        dp_ee_now = torch.where(has_vis, dp_ee_now.clamp(min=-0.35, max=0.35), torch.zeros_like(dp_ee_now))
    else:
        dp_ee_now = torch.zeros_like(ee_vis)

    # Expand across queries Q: [B, Q, *]
    dt_q_from_now = rel_q.unsqueeze(-1).clamp(min=-0.25, max=0.25)  # [B, Q, 1]
    dt_prop_q = ages_q[:, :, 0:1].clamp(min=-0.15, max=0.15)  # [B, Q, 1]
    dt_vis_q = ages_q[:, :, 1:2].clamp(min=-0.25, max=0.25)  # [B, Q, 1]

    if no_geo or no_age:
        q_hat = q_lat.unsqueeze(1).expand(bsz, n_q, 4)
        ee_hat = ee_vis.unsqueeze(1).expand(bsz, n_q, 3)
        obj_hat = obj_vis.unsqueeze(1).expand(bsz, n_q, 3)
    else:
        q_hat = torch.where(
            has_prop.unsqueeze(1),
            q_lat.unsqueeze(1) + qvel_lat.unsqueeze(1) * dt_prop_q,
            torch.zeros((bsz, n_q, 4), device=device, dtype=torch.float32),
        )
        v_ee_curr = torch.where(
            (has_wrist & (not no_cm)),
            ee_vel_wrist,
            v_ee_vis_fd,
        )
        ee_now = ee_vis + dp_ee_now
        ee_hat = torch.where(
            has_vis.unsqueeze(1),
            ee_now.unsqueeze(1) + v_ee_curr.unsqueeze(1) * dt_q_from_now,
            torch.zeros((bsz, n_q, 3), device=device, dtype=torch.float32),
        )
        obj_hat = torch.where(
            has_vis.unsqueeze(1),
            obj_vis.unsqueeze(1) + (v_obj_vis_fd.unsqueeze(1) * dt_vis_q).clamp(min=-0.25, max=0.25),
            torch.zeros((bsz, n_q, 3), device=device, dtype=torch.float32),
        )

    goal_hat = goal_vis.unsqueeze(1).expand(bsz, n_q, 3)
    qvel_q = qvel_lat.unsqueeze(1).expand(bsz, n_q, 4) * 0.25
    ctrl_err_q = torch.where(
        has_prop.unsqueeze(1),
        (ctrl_lat - q_lat).unsqueeze(1).expand(bsz, n_q, 4),
        torch.zeros((bsz, n_q, 4), device=device, dtype=torch.float32),
    )
    grip_q = grip_lat.unsqueeze(1).expand(bsz, n_q, 2)
    cforce_q = cforce_lat.unsqueeze(1).expand(bsz, n_q, 3)
    touch_q = touch_lat.unsqueeze(1).expand(bsz, n_q, 1)
    ee_vel_best = torch.where(has_wrist & (not no_cm), ee_vel_wrist, v_ee_vis_fd).unsqueeze(1).expand(bsz, n_q, 3)
    obj_vel_q = v_obj_vis_fd.unsqueeze(1).expand(bsz, n_q, 3)

    if no_geo:
        trig_q = torch.zeros((bsz, n_q, 12), device=device, dtype=torch.float32)
        cos_q0 = torch.ones((bsz, n_q, 1), device=device, dtype=torch.float32)
        sin_q0 = torch.zeros((bsz, n_q, 1), device=device, dtype=torch.float32)
        d_ee_goal = torch.zeros((bsz, n_q, 13), device=device, dtype=torch.float32)
        d_ee_obj = torch.zeros((bsz, n_q, 13), device=device, dtype=torch.float32)
        d_obj_goal = torch.zeros((bsz, n_q, 13), device=device, dtype=torch.float32)
        arm_feat = torch.zeros((bsz, n_q, 30), device=device, dtype=torch.float32)
        ee_feat = torch.zeros((bsz, n_q, 26), device=device, dtype=torch.float32)
        obj_feat = torch.zeros((bsz, n_q, 22), device=device, dtype=torch.float32)
        goal_feat = torch.zeros((bsz, n_q, 10), device=device, dtype=torch.float32)
        event_geo = torch.zeros((bsz, n_tok, 16), device=device, dtype=torch.float32)
    else:
        trig_q = torch.where(has_prop.unsqueeze(1), _joint_chain_harmonics(q_hat), torch.zeros((bsz, n_q, 12), device=device, dtype=torch.float32))
        if no_cm:
            cos_q0 = torch.ones((bsz, n_q, 1), device=device, dtype=torch.float32)
            sin_q0 = torch.zeros((bsz, n_q, 1), device=device, dtype=torch.float32)
        else:
            cos_q0 = torch.where(has_prop.unsqueeze(1), torch.cos(q_hat[..., 0:1]), torch.ones((bsz, n_q, 1), device=device, dtype=torch.float32))
            sin_q0 = torch.where(has_prop.unsqueeze(1), torch.sin(q_hat[..., 0:1]), torch.zeros((bsz, n_q, 1), device=device, dtype=torch.float32))

        vis_valid_q = has_vis.unsqueeze(1).expand(bsz, n_q, 1)
        d_ee_goal = _disp_features(goal_hat - ee_hat, cos_q0, sin_q0, vis_valid_q)
        d_ee_obj = _disp_features(obj_hat - ee_hat, cos_q0, sin_q0, vis_valid_q)
        d_obj_goal = _disp_features(goal_hat - obj_hat, cos_q0, sin_q0, vis_valid_q)

        # Entity feature summaries (strictly causal)
        # ARM (30D): q_hat(4), qvel_s(4), ctrl_err(4), ctrl_lat(4), grip(2), trig(12)
        ctrl_q = ctrl_lat.unsqueeze(1).expand(bsz, n_q, 4)
        arm_feat = torch.cat([q_hat, qvel_q, ctrl_err_q, ctrl_q, grip_q, trig_q], dim=-1)
        if no_cm:
            ee_feat = torch.cat(
                [
                    torch.zeros((bsz, n_q, 3), device=device, dtype=torch.float32),
                    (ee_vel_wrist * 0.5).unsqueeze(1).expand(bsz, n_q, 3),
                    cforce_q,
                    touch_q,
                    torch.zeros((bsz, n_q, 16), device=device, dtype=torch.float32),
                ],
                dim=-1,
            )
        else:
            # EE (26D): ee_hat(3), ee_vel*0.5(3), cforce(3), touch(1), grip(2), dp_ee_now(3), d_ee_obj_yaw(3), d_ee_goal_yaw(3), dists(2), rbfs_fine(2), has_vis(1)
            ee_feat = torch.cat(
                [
                    ee_hat,
                    ee_vel_best * 0.5,
                    cforce_q,
                    touch_q,
                    grip_q,
                    dp_ee_now.unsqueeze(1).expand(bsz, n_q, 3),
                    d_ee_obj[..., 3:6],
                    d_ee_goal[..., 3:6],
                    d_ee_obj[..., 6:7],
                    d_ee_goal[..., 6:7],
                    d_ee_obj[..., 7:8],
                    d_ee_goal[..., 7:8],
                    vis_valid_q.to(torch.float32),
                ],
                dim=-1,
            )
        # OBJ (22D): obj_hat(3), obj_vel*0.5(3), d_obj_goal(13), d_ee_obj_world(3)
        obj_feat = torch.cat([obj_hat, obj_vel_q * 0.5, d_obj_goal, d_ee_obj[..., 0:3]], dim=-1)
        # GOAL (10D): goal_hat(3), d_ee_goal_world(3), d_obj_goal_world(3), vis_valid(1)
        goal_feat = torch.cat([goal_hat, d_ee_goal[..., 0:3], d_obj_goal[..., 0:3], vis_valid_q.to(torch.float32)], dim=-1)

        # Per-event local geometric enrichment [B, N, 16] (source-specific geometric invariants!)
        is_p = (causal_mask & (src_clean == 0)).unsqueeze(-1).to(torch.float32)
        is_v = (causal_mask & (src_clean == 1)).unsqueeze(-1).to(torch.float32)
        is_w = (causal_mask & (src_clean == 2)).unsqueeze(-1).to(torch.float32)

        ev_q = v30[:, :, 0:4]
        ev_trig = _joint_chain_harmonics(ev_q)  # [B, N, 12]
        ev_ctrl_err = v30[:, :, 8:12] - ev_q  # [B, N, 4]
        ev_p_geo = torch.cat([ev_trig, ev_ctrl_err], dim=-1) * is_p  # [B, N, 16]

        ev_ee = v30[:, :, 14:17]
        ev_obj = v30[:, :, 17:20]
        ev_goal = v30[:, :, 20:23]
        ev_deo = ev_obj - ev_ee
        ev_deg = ev_goal - ev_ee
        ev_dog = ev_goal - ev_obj
        ev_v_geo = torch.cat(
            [
                ev_deo,
                ev_deg,
                ev_dog,
                _smooth_norm(ev_deo),
                _smooth_norm(ev_deg),
                _smooth_norm(ev_dog),
                _unit_dir(ev_deg),
                torch.ones((bsz, n_tok, 1), device=device, dtype=torch.float32),
            ],
            dim=-1,
        ) * is_v  # [B, N, 16]

        ev_wv = v30[:, :, 23:26]
        ev_wf = v30[:, :, 26:29]
        ev_wt = v30[:, :, 29:30]
        ev_w_geo = torch.cat(
            [
                ev_wv,
                _smooth_norm(ev_wv),
                _unit_dir(ev_wv),
                ev_wf,
                _smooth_norm(ev_wf),
                _unit_dir(ev_wf),
                ev_wt,
                (ev_wt > 0.35).to(torch.float32),
            ],
            dim=-1,
        ) * is_w  # [B, N, 16]
        event_geo = ev_p_geo + ev_v_geo + ev_w_geo

    rel_triad_feat = torch.cat([d_ee_goal, d_ee_obj, d_obj_goal], dim=-1)  # [B, Q, 39]

    # Entity 3D positions & velocities: 0=ARM_BASE (0,0,0.08), 1=EE, 2=OBJ, 3=GOAL
    base_pos = torch.zeros((bsz, n_q, 3), device=device, dtype=torch.float32)
    base_pos[..., 2] = 0.08
    base_vel = torch.zeros((bsz, n_q, 3), device=device, dtype=torch.float32)
    entity_pos = torch.stack([base_pos, ee_hat, obj_hat, goal_hat], dim=2)  # [B, Q, 4, 3]
    entity_vel = torch.stack([base_vel, ee_vel_best, obj_vel_q, base_vel], dim=2)  # [B, Q, 4, 3]

    vis_ok = has_vis.expand(bsz, n_q)
    prop_ok = has_prop.expand(bsz, n_q)
    entity_pos_valid = torch.stack([prop_ok, vis_ok, vis_ok, vis_ok], dim=2)  # [B, Q, 4]

    return CausalGeometricSummary(
        causal_mask=causal_mask,
        has_any=has_any,
        rel_t=rel_t,
        rel_q=rel_q,
        vals_clean=vals_f32,
        src_clean=src_clean,
        w_clean=w_clean,
        has_mod=has_mod,
        ages_now=ages_now,
        ages_q=ages_q,
        arm_feat=arm_feat,
        ee_feat=ee_feat,
        obj_feat=obj_feat,
        goal_feat=goal_feat,
        entity_pos=entity_pos,
        entity_vel=entity_vel,
        entity_pos_valid=entity_pos_valid,
        cos_q0=cos_q0,
        sin_q0=sin_q0,
        event_geo=event_geo,
        rel_triad_feat=rel_triad_feat,
    )


# ---------------------------------------------------------------------------
# Shared Continuous-Time Attention & SwiGLU Building Blocks
# ---------------------------------------------------------------------------


class SafeCTAttention(nn.Module):
    """Multi-head continuous-time RoPE attention with NaN-safe empty-row masking and per-source measure calibration."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_rope: bool = True,
        use_calibrated_measure: bool = False,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} not divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.use_calibrated_measure = use_calibrated_measure

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        if use_rope:
            self.rope = ShiftInvariantCTRoPE(self.head_dim)
        if use_calibrated_measure:
            self.measure_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5, dtype=torch.float32))
            self.source_log_prior = nn.Parameter(torch.zeros(16, n_heads, dtype=torch.float32))

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        q_rel_t: Tensor,
        kv_rel_t: Tensor,
        kv_valid: Tensor,
        kv_weights: Tensor | None = None,
        kv_sources: Tensor | None = None,
        pair_allow_mask: Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        """Compute NaN-safe attention.

        Args:
            q_in: `[B, Q, D]`
            kv_in: `[B, K, D]`
            q_rel_t: `[B, Q]` float32 relative timestamps
            kv_rel_t: `[B, K]` float32 relative timestamps
            kv_valid: `[B, K]` bool
            kv_weights: optional `[B, K]` float32 quadrature weights
            kv_sources: optional `[B, K]` long modality ids
            pair_allow_mask: optional `[B, Q, K]` bool restriction (e.g. for `no_cross_modal`)
            return_attn: whether to return `[B, Q, K]` mean head attention weights
        """
        bsz, n_q, _ = q_in.shape
        n_k = kv_in.shape[1]
        if n_k == 0:
            z = torch.zeros_like(q_in) + 0.0 * self.out_proj.weight.sum()
            zw = torch.zeros((bsz, n_q, 0), device=q_in.device, dtype=torch.float32) if return_attn else None
            return z, zw

        q = self.q_proj(q_in).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q = self.rope.apply(q, q_rel_t)
            k = self.rope.apply(k, kv_rel_t)

        allow = kv_valid.unsqueeze(1).expand(bsz, n_q, n_k)  # [B, Q, K]
        if pair_allow_mask is not None:
            allow = allow & pair_allow_mask

        row_has_key = allow.any(dim=-1, keepdim=True)  # [B, Q, 1]
        # Prevent all-masked softmax NaN by falling back to uniform dummy slot 0, then zeroing row output
        safe_allow = torch.where(row_has_key, allow, torch.ones_like(allow))

        bias = torch.zeros((bsz, self.n_heads, n_q, n_k), device=q.device, dtype=torch.float32)
        if self.use_calibrated_measure and kv_weights is not None:
            log_w = torch.log(kv_weights.to(torch.float32).clamp(min=1e-6)).view(bsz, 1, 1, n_k)
            bias = bias + self.measure_scale.to(torch.float32) * log_w
            if kv_sources is not None:
                src_b = self.source_log_prior[kv_sources.clamp(0, 15)].permute(0, 2, 1).unsqueeze(2)  # [B, H, 1, K]
                bias = bias + src_b.to(torch.float32)

        bias = bias.masked_fill(~safe_allow.unsqueeze(1), -1e9)

        if return_attn:
            scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + bias
            attn_w = F.softmax(scores, dim=-1)
            attn_w = attn_w * row_has_key.unsqueeze(1).to(torch.float32)
            out = torch.matmul(attn_w, v.to(torch.float32)).to(q_in.dtype)
            attn_mean = attn_w.mean(dim=1)  # [B, Q, K]
        else:
            out = F.scaled_dot_product_attention(
                q.to(torch.float32),
                k.to(torch.float32),
                v.to(torch.float32),
                attn_mask=bias,
            ).to(q_in.dtype)
            out = out * row_has_key.unsqueeze(1).to(out.dtype)
            attn_mean = None

        out = out.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)
        out = self.out_proj(out) * row_has_key.to(q_in.dtype)
        return out, attn_mean


class CTEventBlock(nn.Module):
    """Pre-LN Continuous-Time Event Transformer Block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_calibrated_measure: bool = True) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SafeCTAttention(d_model, n_heads, use_rope=True, use_calibrated_measure=use_calibrated_measure)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: Tensor,
        rel_t: Tensor,
        valid_mask: Tensor,
        weights: Tensor | None = None,
        sources: Tensor | None = None,
        pair_allow_mask: Tensor | None = None,
    ) -> Tensor:
        nx = self.norm1(x)
        h, _ = self.attn(
            nx,
            nx,
            rel_t,
            rel_t,
            valid_mask,
            kv_weights=weights,
            kv_sources=sources,
            pair_allow_mask=pair_allow_mask,
            return_attn=False,
        )
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x * valid_mask.unsqueeze(-1).to(x.dtype)


class LowRankBilinearField(nn.Module):
    """Factorized Low-Rank Bilinear Interaction `(U_a a) * (U_b b)` modelling `J(q)^T Delta_p`."""

    def __init__(self, d_in_a: int, d_in_b: int, rank: int, d_out: int) -> None:
        super().__init__()
        self.norm_a = nn.LayerNorm(d_in_a)
        self.norm_b = nn.LayerNorm(d_in_b)
        self.u_a = nn.Linear(d_in_a, rank)
        self.u_b = nn.Linear(d_in_b, rank)
        self.proj = nn.Linear(rank, d_out)

    def forward(self, a: Tensor, b: Tensor, active: bool = True) -> Tensor:
        if not active:
            return torch.zeros((*a.shape[:-1], self.proj.out_features), device=a.device, dtype=a.dtype)
        za = torch.tanh(self.u_a(self.norm_a(a)))
        zb = self.u_b(self.norm_b(b))
        return self.proj(za * zb)


# ---------------------------------------------------------------------------
# Candidate 1: OCG-EntityGraph-CT
# ---------------------------------------------------------------------------


class RelationalEntityGraphBlock(nn.Module):
    """Edge-conditioned relational attention over the 4 physical entities `(ARM, EE, OBJ, GOAL)`."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.edge_k = nn.Linear(d_model, d_model, bias=False)
        self.edge_v = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)

        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, nodes: Tensor, edge_emb: Tensor, allow_edges: Tensor | None = None) -> Tensor:
        """Update entity graph nodes.

        Args:
            nodes: `[B*Q, E, D]` (`E = 4`)
            edge_emb: `[B*Q, E, E, D]` directed pairwise geometric edge embeddings
            allow_edges: optional `[E, E]` bool mask (`eye(4)` when `ablate_mode == "no_cross_modal"`)
        """
        b_q, n_e, _ = nodes.shape
        h_in = self.norm1(nodes)

        q = self.q_proj(h_in).view(b_q, n_e, self.n_heads, self.head_dim)  # [BQ, E, H, Dh]
        k_node = self.k_proj(h_in).view(b_q, 1, n_e, self.n_heads, self.head_dim)
        v_node = self.v_proj(h_in).view(b_q, 1, n_e, self.n_heads, self.head_dim)

        k_pair = k_node + self.edge_k(edge_emb).view(b_q, n_e, n_e, self.n_heads, self.head_dim)
        v_pair = v_node + self.edge_v(edge_emb).view(b_q, n_e, n_e, self.n_heads, self.head_dim)

        scores = torch.einsum("bihd,bijhd->bhij", q.to(torch.float32), k_pair.to(torch.float32)) / math.sqrt(self.head_dim)
        if allow_edges is not None:
            scores = scores.masked_fill(~allow_edges.view(1, 1, n_e, n_e), -1e9)
        attn = F.softmax(scores, dim=-1)
        agg = torch.einsum("bhij,bijhd->bihd", attn, v_pair.to(torch.float32)).to(nodes.dtype)
        agg = agg.contiguous().view(b_q, n_e, self.d_model)

        nodes = nodes + self.out_proj(agg)
        nodes = nodes + self.ff(self.norm2(nodes))
        return nodes


class OCGEntityGraphCTModel(nn.Module):
    """Candidate 1: Asynchronous Object-Centric Entity Graph with Kinematic Extrapolation."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 192,
        n_heads: int = 6,
        n_event_layers: int = 2,
        n_graph_layers: int = 2,
        d_ff: int = 472,
        bilinear_rank: int = 128,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = source_slices
        self.window_s = window_s
        self.d_model = d_model
        self.ablate_mode: str | None = None

        # 1. Asynchronous Event Stream Frontend & CT-RoPE Encoder
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(16, d_model)
        self.ev_geo_proj = nn.Sequential(
            nn.Linear(16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ev_age_proj = nn.Sequential(
            nn.Linear(6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.event_layers = nn.ModuleList(
            [CTEventBlock(d_model, n_heads, d_ff, use_calibrated_measure=True) for _ in range(n_event_layers)]
        )
        self.event_norm = nn.LayerNorm(d_model)

        # 2. Object-Centric Entity Seeds: 0=ARM_KIN, 1=END_EFFECTOR, 2=OBJECT, 3=GOAL
        self.entity_tokens = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        entity_feat_dims = (30, 26, 22, 10)
        self.entity_geo_encoders = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(f_dim, d_model),
                    nn.LayerNorm(d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for f_dim in entity_feat_dims
            ]
        )
        # Modality age + availability conditioning per entity (3 modalities x (6D age + 1D has_mod) = 21D)
        self.entity_age_cond = nn.Linear(21, 4 * d_model)

        # 3. Asynchronous Event-to-Entity CT-RoPE Cross-Attention
        self.norm_ent_q = nn.LayerNorm(d_model)
        self.cross_attn = SafeCTAttention(d_model, n_heads, use_rope=True, use_calibrated_measure=True)
        self.norm_ent_ff = nn.LayerNorm(d_model)
        self.cross_ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

        # 4. Pairwise Directed 3D Geometric Edge Encoder + Relational Entity Graph
        self.pair_type_emb = nn.Embedding(16, d_model // 2)
        # Edge geometric input: 13D disp + 3D rel_vel + 2D validity = 18D
        self.edge_mlp = nn.Sequential(
            nn.Linear(18 + d_model // 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.graph_layers = nn.ModuleList(
            [RelationalEntityGraphBlock(d_model, n_heads, d_ff) for _ in range(n_graph_layers)]
        )
        self.graph_norm = nn.LayerNorm(d_model)

        # 5. Kinematic-Spatial Bilinear Coupler & Output Readout
        self.rel_triad_proj = nn.Linear(39, d_model)
        self.bilinear_ik = LowRankBilinearField(d_model, 3 * d_model, bilinear_rank, d_model)
        self.readout_fusion = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _build_pairwise_edges(self, geo: CausalGeometricSummary, bsz: int, n_q: int, dtype: torch.dtype) -> Tensor:
        device = geo.vals_clean.device
        pair_ids = torch.arange(16, device=device, dtype=torch.long).view(1, 4, 4).expand(bsz * n_q, 4, 4)
        p_emb = self.pair_type_emb(pair_ids)  # [BQ, 4, 4, D//2]

        if self.ablate_mode in ("no_geo_prior", "no_cross_modal"):
            raw_edge = torch.zeros((bsz * n_q, 4, 4, 18), device=device, dtype=torch.float32)
        else:
            pos = geo.entity_pos.view(bsz * n_q, 4, 3)  # [BQ, 4, 3]
            vel = geo.entity_vel.view(bsz * n_q, 4, 3)
            p_ok = geo.entity_pos_valid.view(bsz * n_q, 4)
            valid_uv = (p_ok.unsqueeze(2) & p_ok.unsqueeze(1)).unsqueeze(-1)  # [BQ, 4, 4, 1]

            delta_p = pos.unsqueeze(1) - pos.unsqueeze(2)  # pos_v - pos_u: [BQ, 4, 4, 3]
            delta_v = (vel.unsqueeze(1) - vel.unsqueeze(2)) * 0.5 * valid_uv.to(torch.float32)
            cq = geo.cos_q0.reshape(bsz * n_q, 1, 1, 1).expand(bsz * n_q, 4, 4, 1)
            sq = geo.sin_q0.reshape(bsz * n_q, 1, 1, 1).expand(bsz * n_q, 4, 4, 1)
            disp13 = _disp_features(delta_p, cq, sq, valid_uv)  # [BQ, 4, 4, 13]
            diag_flag = torch.eye(4, device=device, dtype=torch.float32).view(1, 4, 4, 1).expand(bsz * n_q, 4, 4, 1)
            raw_edge = torch.cat([disp13, delta_v, valid_uv.to(torch.float32), diag_flag], dim=-1)  # [BQ, 4, 4, 18]

        edge_in = torch.cat([raw_edge.to(dtype), p_emb.to(dtype)], dim=-1)
        return self.edge_mlp(edge_in)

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
        geo = extract_causal_geometry(
            times=times,
            vals=vals,
            source_ids=source_ids,
            weights=weights,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            window_s=self.window_s,
            ablate_mode=self.ablate_mode,
        )
        bsz, n_tok, _ = vals.shape
        n_q = q_times.shape[1]
        work_dtype = self.val_proj.weight.dtype
        out_dtype = vals.dtype if vals.is_floating_point() else torch.float32

        if not bool(geo.has_any.any().item()):
            zero_anchor = 0.0 * self.head.weight.sum()
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype) + zero_anchor.to(out_dtype)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype) + zero_anchor.to(out_dtype)
            aux_empty: dict[str, Any] = {}
            if return_attn:
                aux_empty["attn_weights"] = torch.zeros((bsz, n_q, n_tok), device=vals.device, dtype=torch.float32)
            return zp, zh, aux_empty

        no_geo = self.ablate_mode == "no_geo_prior"
        no_age = self.ablate_mode in ("no_age", "no_timestamps")
        no_mod = self.ablate_mode == "no_modality_id"
        no_cm = self.ablate_mode == "no_cross_modal"

        # 1. Encode causal arrived events
        ev = self.val_proj(geo.vals_clean.to(work_dtype))
        if not no_mod:
            ev = ev + self.src_emb(geo.src_clean)
        if not no_geo:
            ev = ev + self.ev_geo_proj(geo.event_geo.to(work_dtype))
        if not no_age:
            ev_age = (-geo.rel_t).clamp(min=0.0, max=10.0).unsqueeze(-1)
            ev = ev + self.ev_age_proj(_age_fourier_features(ev_age, self.window_s).to(work_dtype))
        ev = ev * geo.causal_mask.unsqueeze(-1).to(ev.dtype)

        ev_pair_mask = (geo.src_clean.unsqueeze(2) == geo.src_clean.unsqueeze(1)) if no_cm else None
        for layer in self.event_layers:
            ev = layer(
                ev,
                geo.rel_t,
                geo.causal_mask,
                weights=geo.w_clean,
                sources=None if no_mod else geo.src_clean,
                pair_allow_mask=ev_pair_mask,
            )
        ev = self.event_norm(ev) * geo.causal_mask.unsqueeze(-1).to(ev.dtype)

        # 2. Construct 4 Object-Centric Entity Queries per query timestamp [B, Q, 4, D]
        ent_base = self.entity_tokens.view(1, 1, 4, self.d_model).expand(bsz, n_q, 4, self.d_model)
        if no_geo:
            ent_geo = torch.zeros_like(ent_base)
        else:
            g0 = self.entity_geo_encoders[0](geo.arm_feat.to(work_dtype))
            g1 = self.entity_geo_encoders[1](geo.ee_feat.to(work_dtype))
            g2 = self.entity_geo_encoders[2](geo.obj_feat.to(work_dtype))
            g3 = self.entity_geo_encoders[3](geo.goal_feat.to(work_dtype))
            ent_geo = torch.stack([g0, g1, g2, g3], dim=2)

        if no_age:
            age_vec = torch.cat(
                [
                    torch.zeros((bsz, n_q, 18), device=vals.device, dtype=torch.float32),
                    geo.has_mod.unsqueeze(1).expand(bsz, n_q, 3).to(torch.float32),
                ],
                dim=-1,
            )
        else:
            a0 = _age_fourier_features(geo.ages_q[:, :, 0:1], self.window_s)
            a1 = _age_fourier_features(geo.ages_q[:, :, 1:2], self.window_s)
            a2 = _age_fourier_features(geo.ages_q[:, :, 2:3], self.window_s)
            age_vec = torch.cat(
                [a0, a1, a2, geo.has_mod.unsqueeze(1).expand(bsz, n_q, 3).to(torch.float32)],
                dim=-1,
            )
        ent_age = self.entity_age_cond(age_vec.to(work_dtype)).view(bsz, n_q, 4, self.d_model)
        ent = ent_base + ent_geo + ent_age  # [B, Q, 4, D]

        # 3. Asynchronous Event-to-Entity CT-RoPE Cross-Attention (flattened over Q*4 queries per batch item)
        ent_flat = ent.view(bsz, n_q * 4, self.d_model)
        ent_rel_q = geo.rel_q.unsqueeze(-1).expand(bsz, n_q, 4).reshape(bsz, n_q * 4)

        cross_allow: Tensor | None = None
        if no_cm and n_tok > 0:
            # Restrict entity 0->PROPRIO(0), entity 1->WRIST(2), entities 2,3->VISION(1)
            ent_pref_src = torch.tensor([0, 2, 1, 1], device=vals.device, dtype=torch.long).view(1, 1, 4, 1)
            ent_pref_flat = ent_pref_src.expand(bsz, n_q, 4, 1).reshape(bsz, n_q * 4, 1)
            cross_allow = ent_pref_flat == geo.src_clean.unsqueeze(1)

        h_cross, attn_w = self.cross_attn(
            self.norm_ent_q(ent_flat),
            ev,
            ent_rel_q,
            geo.rel_t,
            geo.causal_mask,
            kv_weights=geo.w_clean,
            kv_sources=None if no_mod else geo.src_clean,
            pair_allow_mask=cross_allow,
            return_attn=return_attn,
        )
        ent_flat = ent_flat + h_cross
        ent_flat = ent_flat + self.cross_ff(self.norm_ent_ff(ent_flat))

        # 4. Pairwise Directed 3D Relational Entity Graph Message Passing
        nodes = ent_flat.view(bsz * n_q, 4, self.d_model)
        edges = self._build_pairwise_edges(geo, bsz, n_q, nodes.dtype)
        graph_allow = torch.eye(4, device=vals.device, dtype=torch.bool) if no_cm else None
        for g_layer in self.graph_layers:
            nodes = g_layer(nodes, edges, allow_edges=graph_allow)
        nodes = self.graph_norm(nodes).view(bsz, n_q, 4, self.d_model)

        # 5. Bilinear Kinematic-Spatial Readout (J(q)^T Delta_p inductive bias)
        h_arm = nodes[:, :, 0, :]  # [B, Q, D]
        h_ee = nodes[:, :, 1, :]
        h_obj = nodes[:, :, 2, :]
        h_goal = nodes[:, :, 3, :]

        triad_emb = torch.zeros_like(h_arm) if (no_geo or no_cm) else self.rel_triad_proj(geo.rel_triad_feat.to(work_dtype))
        h_spatial = torch.cat([h_ee + triad_emb, h_obj, h_goal], dim=-1)  # [B, Q, 3*D]
        h_bi = self.bilinear_ik(h_arm, h_spatial, active=not (no_geo or no_cm))

        h_fused = self.readout_fusion(nodes.reshape(bsz, n_q, 4 * self.d_model)) + h_bi
        latent = self.final_norm(h_fused)
        pred = self.head(latent)

        has_mask = geo.has_any.view(bsz, 1, 1)
        pred = torch.where(has_mask, pred.to(out_dtype), torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype))
        latent_out = torch.where(has_mask, latent.to(out_dtype), torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype))

        aux: dict[str, Any] = {}
        if attn_w is not None:
            # Average attention over the 4 entities -> [B, Q, N]
            aux["attn_weights"] = attn_w.view(bsz, n_q, 4, n_tok).mean(dim=2)
        return pred, latent_out, aux


# ---------------------------------------------------------------------------
# Candidate 2: OCG-BilinearJ-CT
# ---------------------------------------------------------------------------


class OCGBilinearJCTModel(nn.Module):
    """Candidate 2: Continuous-Time RoPE Stream + Layer-0 Modality Anchors + Low-Rank Jacobian-Transpose Field."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 516,
        bilinear_rank: int = 128,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = source_slices
        self.window_s = window_s
        self.d_model = d_model
        self.ablate_mode: str | None = None

        # 1. Event Stream Tokenization
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(16, d_model)
        self.ev_geo_proj = nn.Sequential(
            nn.Linear(16, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.ev_age_proj = nn.Linear(6, d_model)

        # 2. Layer-0 Delay-Compensated Modality Anchor Tokens (0=PROPRIO, 1=VISION, 2=WRIST) stamped at t_now
        self.anchor_tokens = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        # Anchor inputs at t_now: PROPRIO(30D arm_feat), VISION(32D obj+goal), WRIST(26D ee_feat)
        self.anchor_prop_proj = nn.Sequential(nn.Linear(30 + 7, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.anchor_vis_proj = nn.Sequential(nn.Linear(32 + 7, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.anchor_wrist_proj = nn.Sequential(nn.Linear(26 + 7, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))

        # 3. Deep CT-RoPE Multimodal Trunk over [3 Modality Anchors + N Arrived Events]
        self.layers = nn.ModuleList(
            [CTEventBlock(d_model, n_heads, d_ff, use_calibrated_measure=True) for _ in range(n_layers)]
        )
        self.trunk_norm = nn.LayerNorm(d_model)

        # 4. Continuous-Time Query Cross-Attention + Explicit Factorized J(q)^T Delta_p Bilinear Field
        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.query_age_proj = nn.Linear(21, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.query_attn = SafeCTAttention(d_model, n_heads, use_rope=True, use_calibrated_measure=True)
        self.norm_q_ff = nn.LayerNorm(d_model)
        self.query_ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

        # Kinematic configuration branch z_kin & Spatial task displacement branch z_sp
        self.kin_branch = nn.Sequential(
            nn.Linear(d_model + 30, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.spatial_branch = nn.Sequential(
            nn.Linear(2 * d_model + 39 + 26, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.bilinear_field = LowRankBilinearField(d_model, d_model, bilinear_rank, d_model)
        self.combine_proj = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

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
        geo = extract_causal_geometry(
            times=times,
            vals=vals,
            source_ids=source_ids,
            weights=weights,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            window_s=self.window_s,
            ablate_mode=self.ablate_mode,
        )
        bsz, n_tok, _ = vals.shape
        n_q = q_times.shape[1]
        work_dtype = self.val_proj.weight.dtype
        out_dtype = vals.dtype if vals.is_floating_point() else torch.float32

        if not bool(geo.has_any.any().item()):
            zero_anchor = 0.0 * self.head.weight.sum()
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype) + zero_anchor.to(out_dtype)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype) + zero_anchor.to(out_dtype)
            aux_empty: dict[str, Any] = {}
            if return_attn:
                aux_empty["attn_weights"] = torch.zeros((bsz, n_q, n_tok), device=vals.device, dtype=torch.float32)
            return zp, zh, aux_empty

        no_geo = self.ablate_mode == "no_geo_prior"
        no_age = self.ablate_mode in ("no_age", "no_timestamps")
        no_mod = self.ablate_mode == "no_modality_id"
        no_cm = self.ablate_mode == "no_cross_modal"

        # 1. Event tokens
        ev = self.val_proj(geo.vals_clean.to(work_dtype))
        if not no_mod:
            ev = ev + self.src_emb(geo.src_clean)
        if not no_geo:
            ev = ev + self.ev_geo_proj(geo.event_geo.to(work_dtype))
        if not no_age:
            ev_age = (-geo.rel_t).clamp(min=0.0, max=10.0).unsqueeze(-1)
            ev = ev + self.ev_age_proj(_age_fourier_features(ev_age, self.window_s).to(work_dtype))
        ev = ev * geo.causal_mask.unsqueeze(-1).to(ev.dtype)

        # 2. Build 3 Layer-0 Modality Anchor Tokens at t_now (query index 0)
        age_now_0 = torch.zeros((bsz, 6), device=vals.device, dtype=torch.float32) if no_age else _age_fourier_features(geo.ages_now[:, 0:1], self.window_s)
        age_now_1 = torch.zeros((bsz, 6), device=vals.device, dtype=torch.float32) if no_age else _age_fourier_features(geo.ages_now[:, 1:2], self.window_s)
        age_now_2 = torch.zeros((bsz, 6), device=vals.device, dtype=torch.float32) if no_age else _age_fourier_features(geo.ages_now[:, 2:3], self.window_s)

        anc_p_in = torch.cat([geo.arm_feat[:, 0, :], age_now_0, geo.has_mod[:, 0:1].to(torch.float32)], dim=-1)
        anc_v_in = torch.cat([geo.obj_feat[:, 0, :], geo.goal_feat[:, 0, :], age_now_1, geo.has_mod[:, 1:2].to(torch.float32)], dim=-1)
        anc_w_in = torch.cat([geo.ee_feat[:, 0, :], age_now_2, geo.has_mod[:, 2:3].to(torch.float32)], dim=-1)

        anc = self.anchor_tokens.expand(bsz, 3, self.d_model) + torch.stack(
            [
                self.anchor_prop_proj(anc_p_in.to(work_dtype)),
                self.anchor_vis_proj(anc_v_in.to(work_dtype)),
                self.anchor_wrist_proj(anc_w_in.to(work_dtype)),
            ],
            dim=1,
        )
        anc_srcs = torch.tensor([0, 1, 2], device=vals.device, dtype=torch.long).unsqueeze(0).expand(bsz, 3)
        if not no_mod:
            anc = anc + self.src_emb(anc_srcs)

        # Anchor validity: anchor m is active whenever sample has observations (or in no_cm only if modality m exists)
        anc_valid = geo.has_mod if no_cm else geo.has_any.unsqueeze(1).expand(bsz, 3)
        anc = anc * anc_valid.unsqueeze(-1).to(anc.dtype)

        seq = torch.cat([anc, ev], dim=1)  # [B, 3 + N, D]
        seq_rel_t = torch.cat([torch.zeros((bsz, 3), device=vals.device, dtype=torch.float32), geo.rel_t], dim=1)
        seq_valid = torch.cat([anc_valid, geo.causal_mask], dim=1)
        seq_weights = torch.cat([torch.ones((bsz, 3), device=vals.device, dtype=torch.float32), geo.w_clean], dim=1)
        seq_srcs = torch.cat([anc_srcs, geo.src_clean], dim=1)

        seq_pair_mask = (seq_srcs.unsqueeze(2) == seq_srcs.unsqueeze(1)) if no_cm else None
        for layer in self.layers:
            seq = layer(
                seq,
                seq_rel_t,
                seq_valid,
                weights=seq_weights,
                sources=None if no_mod else seq_srcs,
                pair_allow_mask=seq_pair_mask,
            )
        seq = self.trunk_norm(seq) * seq_valid.unsqueeze(-1).to(seq.dtype)

        anc_out = seq[:, :3, :]  # [B, 3, D]

        # 3. Query Cross-Attention over [3 Modality Anchors + N Events]
        if no_age:
            q_age_vec = torch.cat(
                [
                    torch.zeros((bsz, n_q, 18), device=vals.device, dtype=torch.float32),
                    geo.has_mod.unsqueeze(1).expand(bsz, n_q, 3).to(torch.float32),
                ],
                dim=-1,
            )
        else:
            q_age_vec = torch.cat(
                [
                    _age_fourier_features(geo.ages_q[:, :, 0:1], self.window_s),
                    _age_fourier_features(geo.ages_q[:, :, 1:2], self.window_s),
                    _age_fourier_features(geo.ages_q[:, :, 2:3], self.window_s),
                    geo.has_mod.unsqueeze(1).expand(bsz, n_q, 3).to(torch.float32),
                ],
                dim=-1,
            )
        q_tok = self.query_token.expand(bsz, n_q, self.d_model) + self.query_age_proj(q_age_vec.to(work_dtype))
        hq, attn_full = self.query_attn(
            self.norm_q(q_tok),
            seq,
            geo.rel_q,
            seq_rel_t,
            seq_valid,
            kv_weights=seq_weights,
            kv_sources=None if no_mod else seq_srcs,
            return_attn=return_attn,
        )
        q_tok = q_tok + hq
        q_tok = q_tok + self.query_ff(self.norm_q_ff(q_tok))

        # 4. Explicit Factorized Low-Rank Jacobian-Transpose Bilinear Field
        anc_p_q = anc_out[:, 0:1, :].expand(bsz, n_q, self.d_model)
        anc_v_q = anc_out[:, 1:2, :].expand(bsz, n_q, self.d_model)
        anc_w_q = anc_out[:, 2:3, :].expand(bsz, n_q, self.d_model)

        z_kin = self.kin_branch(torch.cat([anc_p_q, geo.arm_feat.to(work_dtype)], dim=-1))
        triad_in = torch.zeros_like(geo.rel_triad_feat) if no_cm else geo.rel_triad_feat
        if no_cm:
            z_sp_v = self.spatial_branch(
                torch.cat(
                    [
                        anc_v_q,
                        torch.zeros_like(anc_w_q),
                        torch.zeros_like(triad_in).to(work_dtype),
                        torch.zeros_like(geo.ee_feat).to(work_dtype),
                    ],
                    dim=-1,
                )
            )
            z_sp_w = self.spatial_branch(
                torch.cat(
                    [
                        torch.zeros_like(anc_v_q),
                        anc_w_q,
                        torch.zeros_like(triad_in).to(work_dtype),
                        geo.ee_feat.to(work_dtype),
                    ],
                    dim=-1,
                )
            )
            z_sp = 0.5 * (z_sp_v + z_sp_w)
        else:
            z_sp = self.spatial_branch(
                torch.cat([anc_v_q, anc_w_q, triad_in.to(work_dtype), geo.ee_feat.to(work_dtype)], dim=-1)
            )
        z_bi = self.bilinear_field(z_kin, z_sp, active=not (no_geo or no_cm))

        combined = self.combine_proj(torch.cat([q_tok, z_kin, z_sp], dim=-1)) + q_tok + z_bi
        latent = self.final_norm(combined)
        pred = self.head(latent)

        has_mask = geo.has_any.view(bsz, 1, 1)
        pred = torch.where(has_mask, pred.to(out_dtype), torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype))
        latent_out = torch.where(has_mask, latent.to(out_dtype), torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype))

        aux: dict[str, Any] = {}
        if attn_full is not None:
            ev_attn = attn_full[:, :, 3:]  # [B, Q, N]
            ev_sum = ev_attn.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            aux["attn_weights"] = ev_attn / ev_sum
            aux["anchor_attn_weights"] = attn_full[:, :, :3]
        return pred, latent_out, aux


# ---------------------------------------------------------------------------
# Scale Presets & Builder Entrypoint
# ---------------------------------------------------------------------------

_ENTITY_GRAPH_SCALES: dict[str, dict[str, int]] = {
    "2M": {
        "d_model": 176,
        "n_heads": 8,
        "n_event_layers": 2,
        "n_graph_layers": 2,
        "d_ff": 384,
        "bilinear_rank": 128,
    },
    "8M": {
        "d_model": 352,
        "n_heads": 8,
        "n_event_layers": 2,
        "n_graph_layers": 2,
        "d_ff": 816,
        "bilinear_rank": 256,
    },
    "32M": {
        "d_model": 704,
        "n_heads": 16,
        "n_event_layers": 2,
        "n_graph_layers": 2,
        "d_ff": 1676,
        "bilinear_rank": 512,
    },
}

_BILINEAR_J_SCALES: dict[str, dict[str, int]] = {
    "2M": {
        "d_model": 180,
        "n_heads": 6,
        "n_layers": 4,
        "d_ff": 454,
        "bilinear_rank": 128,
    },
    "8M": {
        "d_model": 368,
        "n_heads": 8,
        "n_layers": 4,
        "d_ff": 876,
        "bilinear_rank": 256,
    },
    "32M": {
        "d_model": 736,
        "n_heads": 16,
        "n_layers": 4,
        "d_ff": 1796,
        "bilinear_rank": 512,
    },
}


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_candidate(
    name: str,
    d_in: int = 30,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
    window_s: float = 0.60,
    scale: str = "2M",
) -> nn.Module:
    """Build an Agent B Object-Centric Geometric candidate model at `2M`, `8M`, or `32M` scale."""
    if name not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown Agent B candidate {name!r}; available: {list(CANDIDATE_SPECS)}")
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale={scale!r}; expected one of ('2M', '8M', '32M')")

    if name == "OCG-EntityGraph-CT":
        cfg = _ENTITY_GRAPH_SCALES[scale]
        return OCGEntityGraphCTModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            window_s=window_s,
            **cfg,
        )

    cfg = _BILINEAR_J_SCALES[scale]
    return OCGBilinearJCTModel(
        d_in=d_in,
        d_out=d_out,
        source_slices=source_slices,
        window_s=window_s,
        **cfg,
    )


__all__ = [
    "CANDIDATE_SPECS",
    "OCGBilinearJCTModel",
    "OCGEntityGraphCTModel",
    "build_candidate",
    "count_parameters",
]
