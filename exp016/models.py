"""Exp016 Strictly Controlled 2x2 Models: (Sync ZOH vs Async Raw Events) x (Base vs Shared Explicit Geometry).

All 5 models share:
  1. `SharedSnapshotAndGeometryExtractor`: identical `float64` causal filtering (`t_capture <= t_now`
     AND `t_arrival <= t_now`), per-source tie-averaged latest snapshots (`prop_lat`, `vis_lat`,
     `wrist_lat`), validity masks `has_mod`, bounded 4-basis observation ages, ZERO object velocity
     extrapolation, ZERO wrist-velocity position integration, and identical toggleable explicit
     relative geometry (`SO(2)^4` 12D joint harmonics + world/yaw-frame 39D relative displacements).
  2. `SharedKinematicSpatialReadout`: identical fusion + LayerNorm + GELU readout head producing
     `[state_25d, action]` so temporal trunk differences are completely unconfounded.

Scale calibration:
  - `A_Sync_Base`, `B_Sync_Geo`, `C_Async_Base`, `D_Async_Geo`: strictly `2.00M +/- 5%` at `scale="2M"`
    and `8.00M +/- 5%` at `scale="8M"`.
  - `R_Latest_Geo_MLP`: low-cost no-history reference (`~0.4M` params, reported separately).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from exp015.contracts import (
    ARM_GRID_STEPS,
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    CAUSAL_TIME_EPS_S,
    SENSOR_DIM,
)

MAX_BOUNDED_AGE_S = 2.0
TIE_TOL_S = 1e-11


def _smooth_norm(vec: Tensor, eps: float = 1e-8) -> Tensor:
    return torch.sqrt(torch.sum(vec * vec, dim=-1, keepdim=True) + eps) - math.sqrt(eps)


def _unit_dir(vec: Tensor, eps: float = 1e-6) -> Tensor:
    return vec / torch.sqrt(torch.sum(vec * vec, dim=-1, keepdim=True) + eps)


def _rotate_world_to_yaw(vec3: Tensor, cos_q0: Tensor, sin_q0: Tensor) -> Tensor:
    vx, vy, vz = vec3[..., 0:1], vec3[..., 1:2], vec3[..., 2:3]
    return torch.cat([cos_q0 * vx + sin_q0 * vy, -sin_q0 * vx + cos_q0 * vy, vz], dim=-1)


def _joint_chain_harmonics(q: Tensor) -> Tensor:
    q0 = q[..., 0:1]
    q1 = q[..., 1:2]
    q2 = q[..., 2:3]
    q3 = q[..., 3:4]
    q12 = q1 + q2
    q123 = q12 + q3
    return torch.cat(
        [
            torch.sin(q0),
            torch.cos(q0),
            torch.sin(q1),
            torch.cos(q1),
            torch.sin(q2),
            torch.cos(q2),
            torch.sin(q3),
            torch.cos(q3),
            torch.sin(q12),
            torch.cos(q12),
            torch.sin(q123),
            torch.cos(q123),
        ],
        dim=-1,
    )


def _disp_features(delta_w: Tensor, cos_q0: Tensor, sin_q0: Tensor, valid: Tensor) -> Tensor:
    """13D displacement descriptor: world(3), yaw(3), dist(1), rbf(2), unit_yaw(3), valid(1)."""
    d_yaw = _rotate_world_to_yaw(delta_w, cos_q0, sin_q0)
    dist = _smooth_norm(delta_w)
    rbf_fine = torch.exp(-((dist / 0.04) ** 2))
    rbf_coarse = torch.exp(-((dist / 0.16) ** 2))
    u_yaw = _unit_dir(d_yaw)
    vf = valid.to(delta_w.dtype)
    feat = torch.cat([delta_w, d_yaw, dist, rbf_fine, rbf_coarse, u_yaw, vf], dim=-1)
    return torch.where(valid.bool(), feat, torch.zeros_like(feat))


def _bounded_age_basis(age_s: Tensor) -> Tensor:
    """Bounded 4D observation age encoding preventing OOD linear blow-up at 400ms+ delays."""
    a = age_s.clamp(min=0.0, max=MAX_BOUNDED_AGE_S)
    return torch.cat(
        [
            a,
            torch.log1p(a * 20.0),
            1.0 - torch.exp(-5.0 * a),
            1.0 - torch.exp(-25.0 * a),
        ],
        dim=-1,
    )


def _build_grid_offsets_64(window_s: float, grid_steps: int, device: torch.device) -> Tensor:
    if grid_steps <= 1:
        return torch.zeros((1,), device=device, dtype=torch.float64)
    step = float(window_s) / float(grid_steps)
    hist_idx = torch.arange(grid_steps - 1, 0, -1, device=device, dtype=torch.float64)
    hist_offsets = -(hist_idx - 0.4713) * step
    zero_now = torch.zeros((1,), device=device, dtype=torch.float64)
    return torch.cat([hist_offsets, zero_now], dim=0)


@dataclass
class SharedSnapshotFeatures:
    """Shared strictly causal snapshot, validity mask, bounded age, and optional geometry at `t_now`."""

    causal_mask: Tensor  # [B, N] bool
    has_any: Tensor  # [B] bool
    rel_t: Tensor  # [B, N] float32 (t_cap - t_now)
    rel_q: Tensor  # [B, Q] float32 (t_q - t_now)
    vals_clean: Tensor  # [B, N, D_in] float32
    src_clean: Tensor  # [B, N] long
    w_clean: Tensor  # [B, N] float32
    has_mod: Tensor  # [B, 3] bool
    raw_snapshot: Tensor  # [B, 30] float32 (prop_lat, vis_lat, wrist_lat)
    age_feats: Tensor  # [B, 12] float32 (3 sources x 4 bounded bases)
    geo_feats: Tensor  # [B, 51] float32 (12D joint trig + 39D relative triad; zero when geo=False)


class SharedSnapshotAndGeometryExtractor(nn.Module):
    """Identical extractor shared by A, B, C, D, and R (zero object/wrist extrapolation)."""

    def __init__(
        self,
        source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        use_explicit_geometry: bool = False,
    ) -> None:
        super().__init__()
        self.source_slices = source_slices
        self.window_s = float(window_s)
        self.use_explicit_geometry = bool(use_explicit_geometry)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        arrival_times: Tensor | None = None,
        ablate_mode: str | None = None,
    ) -> SharedSnapshotFeatures:
        device = vals.device
        bsz, n_tok, d_in = vals.shape
        t_cap_64 = times.to(torch.float64)
        t_q_64 = q_times.to(torch.float64)
        t_now_64 = t_q_64[:, 0:1]

        causal_mask = valid_mask.bool() & (t_cap_64 <= (t_now_64 + CAUSAL_TIME_EPS_S))
        if arrival_times is not None:
            causal_mask = causal_mask & (arrival_times.to(torch.float64) <= (t_now_64 + CAUSAL_TIME_EPS_S))
        has_any = causal_mask.any(dim=1)

        vals_f32 = torch.where(
            causal_mask.unsqueeze(-1),
            vals.to(torch.float32),
            torch.zeros((bsz, n_tok, d_in), device=device, dtype=torch.float32),
        )
        src_clean = torch.where(
            causal_mask,
            source_ids.to(torch.long).clamp(min=0, max=15),
            torch.zeros((bsz, n_tok), device=device, dtype=torch.long),
        )
        w_clean = torch.where(
            causal_mask,
            weights.to(torch.float32).clamp(min=1e-6),
            torch.ones((bsz, n_tok), device=device, dtype=torch.float32),
        )
        rel_t = torch.where(causal_mask, t_cap_64 - t_now_64, torch.zeros_like(t_cap_64)).to(torch.float32)
        rel_q = (t_q_64 - t_now_64).to(torch.float32)

        if ablate_mode == "no_timestamps":
            rel_t = torch.zeros_like(rel_t)
            rel_q = torch.zeros_like(rel_q)
            w_clean = torch.ones_like(w_clean)

        v30 = vals_f32[:, :, :30] if d_in >= 30 else F.pad(vals_f32, (0, 30 - d_in))
        neg_inf = torch.tensor(-1e30, device=device, dtype=torch.float64)

        latest_parts: list[Tensor] = []
        has_mods: list[Tensor] = []
        age_parts: list[Tensor] = []

        for m, (lo, hi) in enumerate(self.source_slices):
            dm = hi - lo
            if n_tok == 0:
                has_m = torch.zeros((bsz, 1), device=device, dtype=torch.bool)
                lat_v = torch.zeros((bsz, dm), device=device, dtype=torch.float32)
                age_m = torch.full((bsz, 1), min(self.window_s, MAX_BOUNDED_AGE_S), device=device, dtype=torch.float32)
            else:
                mask_m = causal_mask & (src_clean == m)
                has_m = mask_m.any(dim=1, keepdim=True)
                t_max = torch.where(mask_m, t_cap_64, neg_inf).max(dim=1, keepdim=True).values
                is_lat = mask_m & (t_cap_64 >= (t_max - TIE_TOL_S))
                w_lat = is_lat.to(torch.float64)
                denom = w_lat.sum(dim=1, keepdim=True).clamp(min=1.0)
                lat_v = (torch.bmm(w_lat.unsqueeze(1), v30[:, :, lo:hi].to(torch.float64)).squeeze(1) / denom).to(
                    torch.float32
                )
                lat_v = torch.where(has_m, lat_v, torch.zeros_like(lat_v))
                raw_age = (t_now_64 - torch.where(has_m, t_max, t_now_64)).to(torch.float32)
                age_m = torch.where(has_m, raw_age, torch.full_like(raw_age, self.window_s))

            if ablate_mode in ("no_age", "no_timestamps"):
                age_b = torch.zeros((bsz, 4), device=device, dtype=torch.float32)
            else:
                age_b = _bounded_age_basis(age_m)
            latest_parts.append(lat_v)
            has_mods.append(has_m)
            age_parts.append(age_b)

        raw_snapshot = torch.cat(latest_parts, dim=-1)  # [B, 30]
        has_mod = torch.cat(has_mods, dim=-1)  # [B, 3]
        age_feats = torch.cat(age_parts, dim=-1)  # [B, 12]

        # Shared explicit relative geometry — ZERO object or wrist extrapolation!
        use_geo = self.use_explicit_geometry and (ablate_mode != "no_geo_prior")
        if use_geo:
            q_lat = latest_parts[0][:, 0:4]
            ee_vis = latest_parts[1][:, 0:3]
            obj_vis = latest_parts[1][:, 3:6]
            goal_vis = latest_parts[1][:, 6:9]
            has_prop = has_mods[0]
            has_vis = has_mods[1]

            trig_q = torch.where(has_prop, _joint_chain_harmonics(q_lat), torch.zeros((bsz, 12), device=device))
            cos_q0 = torch.where(has_prop, torch.cos(q_lat[:, 0:1]), torch.ones((bsz, 1), device=device))
            sin_q0 = torch.where(has_prop, torch.sin(q_lat[:, 0:1]), torch.zeros((bsz, 1), device=device))

            d_ee_goal = _disp_features(goal_vis - ee_vis, cos_q0, sin_q0, has_vis)
            d_ee_obj = _disp_features(obj_vis - ee_vis, cos_q0, sin_q0, has_vis)
            d_obj_goal = _disp_features(goal_vis - obj_vis, cos_q0, sin_q0, has_vis)
            geo_feats = torch.cat([trig_q, d_ee_goal, d_ee_obj, d_obj_goal], dim=-1)  # [B, 51]
        else:
            geo_feats = torch.zeros((bsz, 51), device=device, dtype=torch.float32)

        return SharedSnapshotFeatures(
            causal_mask=causal_mask,
            has_any=has_any,
            rel_t=rel_t,
            rel_q=rel_q,
            vals_clean=vals_f32,
            src_clean=src_clean,
            w_clean=w_clean,
            has_mod=has_mod,
            raw_snapshot=raw_snapshot,
            age_feats=age_feats,
            geo_feats=geo_feats,
        )


class SharedKinematicSpatialReadout(nn.Module):
    """Identical readout head shared across A, B, C, D, and R."""

    def __init__(self, d_model: int, d_out: int, d_hidden: int | None = None) -> None:
        super().__init__()
        dh = d_hidden if d_hidden is not None else d_model
        # Always accepts [h_temporal(D), raw_snapshot(30), has_mod(3), age_feats(12), geo_feats(51)]
        in_dim = d_model + 30 + 3 + 12 + 51
        self.proj_in = nn.Linear(in_dim, dh)
        self.norm1 = nn.LayerNorm(dh)
        self.fc1 = nn.Linear(dh, dh)
        self.norm2 = nn.LayerNorm(dh)
        self.head = nn.Linear(dh, d_out)

    def forward(self, h_temporal: Tensor, snap: SharedSnapshotFeatures) -> tuple[Tensor, Tensor]:
        # h_temporal: [B, Q, D]
        bsz, n_q, _ = h_temporal.shape
        cond = torch.cat(
            [
                snap.raw_snapshot,
                snap.has_mod.to(torch.float32),
                snap.age_feats,
                snap.geo_feats,
            ],
            dim=-1,
        ).unsqueeze(1).expand(bsz, n_q, -1)
        x = torch.cat([h_temporal, cond.to(h_temporal.dtype)], dim=-1)
        h = F.gelu(self.norm1(self.proj_in(x)))
        h = h + F.gelu(self.fc1(self.norm2(h)))
        pred = self.head(h)
        return pred, h


class _ShiftInvariantCTRoPE(nn.Module):
    def __init__(self, head_dim: int, min_period: float = 0.02, max_period: float = 12.0) -> None:
        super().__init__()
        half = head_dim // 2
        exps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
        periods = min_period * ((max_period / min_period) ** exps)
        omega = (2.0 * math.pi / periods).to(torch.float32)
        self.register_buffer("omega", omega, persistent=False)

    def apply(self, x: Tensor, rel_times: Tensor) -> Tensor:
        orig_dtype = x.dtype
        angles = rel_times.to(torch.float32).unsqueeze(-1) * self.omega.view(1, 1, -1)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        xf = x.to(torch.float32)
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(orig_dtype)


class _SafeMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_rope: bool, use_measure_bias: bool) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.use_measure_bias = use_measure_bias
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        if use_rope:
            self.rope = _ShiftInvariantCTRoPE(self.head_dim)
        if use_measure_bias:
            self.measure_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5, dtype=torch.float32))
            self.source_log_prior = nn.Parameter(torch.zeros(16, n_heads, dtype=torch.float32))

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        q_rel_t: Tensor | None,
        kv_rel_t: Tensor | None,
        kv_valid: Tensor,
        kv_weights: Tensor | None = None,
        kv_sources: Tensor | None = None,
    ) -> Tensor:
        bsz, n_q, _ = q_in.shape
        n_k = kv_in.shape[1]
        if n_k == 0:
            return torch.zeros_like(q_in) + 0.0 * self.out_proj.weight.sum()
        q = self.q_proj(q_in).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        if self.use_rope and q_rel_t is not None and kv_rel_t is not None:
            q = self.rope.apply(q, q_rel_t)
            k = self.rope.apply(k, kv_rel_t)
        allow = kv_valid.unsqueeze(1).expand(bsz, n_q, n_k)
        row_has = allow.any(dim=-1, keepdim=True)
        safe_allow = torch.where(row_has, allow, torch.ones_like(allow))
        bias = torch.zeros((bsz, self.n_heads, n_q, n_k), device=q.device, dtype=torch.float32)
        if self.use_measure_bias and kv_weights is not None:
            log_w = torch.log(kv_weights.to(torch.float32).clamp(min=1e-6)).view(bsz, 1, 1, n_k)
            bias = bias + self.measure_scale.to(torch.float32) * log_w
            if kv_sources is not None:
                bias = bias + self.source_log_prior[kv_sources.clamp(0, 15)].permute(0, 2, 1).unsqueeze(2)
        bias = bias.masked_fill(~safe_allow.unsqueeze(1), -1e9)
        sdpa_dtype = torch.float32 if q_in.dtype == torch.float32 else q_in.dtype
        out = F.scaled_dot_product_attention(
            q.to(sdpa_dtype),
            k.to(sdpa_dtype),
            v.to(sdpa_dtype),
            attn_mask=bias.to(sdpa_dtype),
        ).to(q_in.dtype)
        out = out.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)
        return self.out_proj(out) * row_has.to(q_in.dtype)


class _TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_rope: bool, use_measure_bias: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = _SafeMHA(d_model, n_heads, use_rope=use_rope, use_measure_bias=use_measure_bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(
        self,
        x: Tensor,
        valid: Tensor,
        rel_t: Tensor | None = None,
        weights: Tensor | None = None,
        sources: Tensor | None = None,
    ) -> Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), rel_t, rel_t, valid, kv_weights=weights, kv_sources=sources)
        x = x + self.ff(self.norm2(x))
        return x * valid.unsqueeze(-1).to(x.dtype)


def _resample_causal_zoh_grid_no_extrap(
    times: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    valid_mask: Tensor,
    q_times: Tensor,
    arrival_times: Tensor | None,
    source_slices: tuple[tuple[int, int], ...],
    window_s: float,
    grid_steps: int,
    ablate_mode: str | None = None,
) -> Tensor:
    """Strict float64 causal ZOH grid (`t_capture <= tau_g` AND `t_arrival <= tau_g`), ZERO extrapolation.

    Per tick & modality outputs: `[v_latest(dm), bounded_age_basis(4), has_m(1)]`.
    Total feature width for 30D 3-source arm = `30 + 3*5 = 45`.
    """
    bsz, n_ev, _ = vals.shape
    device = vals.device
    feat_dim = sum((hi - lo) + 5 for lo, hi in source_slices)
    if n_ev == 0:
        return torch.zeros((bsz, grid_steps, feat_dim), device=device, dtype=torch.float32)

    offsets_64 = _build_grid_offsets_64(window_s, grid_steps, device)
    t_now_64 = q_times[:, 0:1].to(torch.float64)
    rel_cap_64 = times.to(torch.float64) - t_now_64
    rel_arr_64 = (arrival_times.to(torch.float64) - t_now_64) if arrival_times is not None else rel_cap_64

    global_ok = (
        valid_mask.bool()
        & (rel_cap_64 <= CAUSAL_TIME_EPS_S)
        & (rel_arr_64 <= CAUSAL_TIME_EPS_S)
    )
    safe_vals_64 = torch.where(global_ok.unsqueeze(-1), vals.to(torch.float64), torch.zeros((1, 1, 1), device=device, dtype=torch.float64))

    if ablate_mode == "no_timestamps":
        causal_grid = global_ok.unsqueeze(1).expand(bsz, grid_steps, n_ev)
        eff_cap_64 = torch.zeros_like(rel_cap_64)
    else:
        g_view = offsets_64.view(1, grid_steps, 1)
        causal_grid = (
            global_ok.unsqueeze(1)
            & (rel_cap_64.unsqueeze(1) <= (g_view + CAUSAL_TIME_EPS_S))
            & (rel_arr_64.unsqueeze(1) <= (g_view + CAUSAL_TIME_EPS_S))
        )
        eff_cap_64 = rel_cap_64

    neg_inf = torch.tensor(-1e30, device=device, dtype=torch.float64)
    cap_exp = eff_cap_64.unsqueeze(1).expand(bsz, grid_steps, n_ev)
    offs_col = offsets_64.view(1, grid_steps, 1)
    src_eff = torch.zeros_like(source_ids) if ablate_mode == "no_modality_id" else source_ids

    out_parts: list[Tensor] = []
    for m, (lo, hi) in enumerate(source_slices):
        vals_m_64 = safe_vals_64[:, :, lo:hi]
        mask_m = causal_grid & (src_eff == m).unsqueeze(1)
        has_m = mask_m.any(dim=-1, keepdim=True)
        t_max = torch.where(mask_m, cap_exp, neg_inf).amax(dim=-1, keepdim=True)
        is_lat = mask_m & (cap_exp >= (t_max - TIE_TOL_S))
        w_64 = is_lat.to(torch.float64)
        denom = w_64.sum(dim=-1, keepdim=True).clamp(min=1.0)
        v_lat = (torch.bmm(w_64, vals_m_64) / denom).to(torch.float32)
        v_lat = torch.where(has_m, v_lat, torch.zeros_like(v_lat))
        raw_age = torch.where(has_m, (offs_col - t_max).clamp(min=0.0, max=MAX_BOUNDED_AGE_S), torch.zeros_like(t_max)).to(torch.float32)
        age_b = torch.zeros((bsz, grid_steps, 4), device=device, dtype=torch.float32) if ablate_mode in ("no_age", "no_timestamps") else _bounded_age_basis(raw_age)
        out_parts.extend([v_lat, age_b, has_m.to(torch.float32)])
    return torch.cat(out_parts, dim=-1)


class SyncZOHControlledModel(nn.Module):
    """Exp016 `A_Sync_Base` and `B_Sync_Geo`: causal ZOH grid + shared extractor + shared readout."""

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        use_explicit_geometry: bool = False,
        source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        grid_steps: int = ARM_GRID_STEPS,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 560,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_model = d_model
        self.source_slices = source_slices
        self.window_s = float(window_s)
        self.grid_steps = int(grid_steps)
        self.use_explicit_geometry = bool(use_explicit_geometry)
        self.ablate_mode: str | None = None

        self.extractor = SharedSnapshotAndGeometryExtractor(source_slices, window_s, use_explicit_geometry)
        grid_feat_dim = sum((hi - lo) + 5 for lo, hi in source_slices)
        self.grid_proj = nn.Linear(grid_feat_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, grid_steps, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, d_ff, use_rope=False, use_measure_bias=False) for _ in range(n_layers)]
        )
        self.trunk_norm = nn.LayerNorm(d_model)
        self.readout = SharedKinematicSpatialReadout(d_model, d_out)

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
        snap = self.extractor(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, self.ablate_mode)
        bsz = vals.shape[0]
        n_q = q_times.shape[1]
        out_dtype = vals.dtype if vals.is_floating_point() else torch.float32
        work_dtype = self.grid_proj.weight.dtype

        if vals.shape[1] == 0:
            z_anchor = 0.0 * self.readout.head.weight.sum()
            return (
                torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype) + z_anchor.to(out_dtype),
                torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype) + z_anchor.to(out_dtype),
                {},
            )

        grid_x = _resample_causal_zoh_grid_no_extrap(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            source_slices=self.source_slices,
            window_s=self.window_s,
            grid_steps=self.grid_steps,
            ablate_mode=self.ablate_mode,
        )
        h = self.grid_proj(grid_x.to(work_dtype)) + self.pos_emb.to(work_dtype)
        g_valid = torch.ones((bsz, self.grid_steps), device=vals.device, dtype=torch.bool)
        for layer in self.layers:
            h = layer(h, g_valid)
        h = self.trunk_norm(h)
        h_now = h[:, -1:, :].expand(bsz, n_q, self.d_model)
        pred, latent = self.readout(h_now, snap)
        mask = snap.has_any.view(bsz, 1, 1)
        pred = torch.where(mask, pred.to(out_dtype), torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype))
        latent = torch.where(mask, latent.to(out_dtype), torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype))
        return pred, latent, {}


class AsyncEventControlledModel(nn.Module):
    """Exp016 `C_Async_Base` and `D_Async_Geo`: raw arrived events + CT-RoPE + measure bias + shared readout."""

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        use_explicit_geometry: bool = False,
        source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 440,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_model = d_model
        self.source_slices = source_slices
        self.window_s = float(window_s)
        self.use_explicit_geometry = bool(use_explicit_geometry)
        self.ablate_mode: str | None = None

        self.extractor = SharedSnapshotAndGeometryExtractor(source_slices, window_s, use_explicit_geometry)
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(16, d_model)
        self.ev_age_proj = nn.Linear(4, d_model)
        self.layers = nn.ModuleList(
            [_TransformerBlock(d_model, n_heads, d_ff, use_rope=True, use_measure_bias=True) for _ in range(n_layers)]
        )
        self.trunk_norm = nn.LayerNorm(d_model)
        self.query_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.q_norm = nn.LayerNorm(d_model)
        self.q_attn = _SafeMHA(d_model, n_heads, use_rope=True, use_measure_bias=True)
        self.q_norm2 = nn.LayerNorm(d_model)
        self.q_ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.readout = SharedKinematicSpatialReadout(d_model, d_out)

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
        snap = self.extractor(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, self.ablate_mode)
        bsz = vals.shape[0]
        n_q = q_times.shape[1]
        out_dtype = vals.dtype if vals.is_floating_point() else torch.float32
        work_dtype = self.val_proj.weight.dtype

        if vals.shape[1] == 0:
            z_anchor = 0.0 * self.readout.head.weight.sum()
            return (
                torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype) + z_anchor.to(out_dtype),
                torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype) + z_anchor.to(out_dtype),
                {},
            )

        no_mod = self.ablate_mode == "no_modality_id"
        no_age = self.ablate_mode in ("no_age", "no_timestamps")
        ev = self.val_proj(snap.vals_clean.to(work_dtype))
        if not no_mod:
            ev = ev + self.src_emb(snap.src_clean)
        if not no_age:
            ev = ev + self.ev_age_proj(_bounded_age_basis((-snap.rel_t).unsqueeze(-1)).to(work_dtype))
        ev = ev * snap.causal_mask.unsqueeze(-1).to(ev.dtype)

        src_arg = None if no_mod else snap.src_clean
        for layer in self.layers:
            ev = layer(ev, snap.causal_mask, rel_t=snap.rel_t, weights=snap.w_clean, sources=src_arg)
        ev = self.trunk_norm(ev) * snap.causal_mask.unsqueeze(-1).to(ev.dtype)

        q = self.query_tok.expand(bsz, n_q, self.d_model).to(work_dtype)
        q = q + self.q_attn(
            self.q_norm(q),
            ev,
            snap.rel_q,
            snap.rel_t,
            snap.causal_mask,
            kv_weights=snap.w_clean,
            kv_sources=src_arg,
        )
        q = q + self.q_ff(self.q_norm2(q))

        pred, latent = self.readout(q, snap)
        mask = snap.has_any.view(bsz, 1, 1)
        pred = torch.where(mask, pred.to(out_dtype), torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype))
        latent = torch.where(mask, latent.to(out_dtype), torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype))
        return pred, latent, {}


class LatestGeoMLPReference(nn.Module):
    """Exp016 `R_Latest_Geo_MLP`: low-cost no-history geometry MLP sharing extractor & readout."""

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        d_model: int = 192,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_model = d_model
        self.source_slices = source_slices
        self.window_s = float(window_s)
        self.use_explicit_geometry = True
        self.ablate_mode: str | None = None

        self.extractor = SharedSnapshotAndGeometryExtractor(source_slices, window_s, True)
        self.mlp = nn.Sequential(
            nn.Linear(30 + 3 + 12 + 51, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.readout = SharedKinematicSpatialReadout(d_model, d_out)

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
        snap = self.extractor(times, vals, source_ids, weights, valid_mask, q_times, arrival_times, self.ablate_mode)
        bsz = vals.shape[0]
        n_q = q_times.shape[1]
        out_dtype = vals.dtype if vals.is_floating_point() else torch.float32
        work_dtype = self.readout.proj_in.weight.dtype

        if vals.shape[1] == 0:
            z_anchor = 0.0 * self.readout.head.weight.sum()
            return (
                torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype) + z_anchor.to(out_dtype),
                torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype) + z_anchor.to(out_dtype),
                {},
            )

        x = torch.cat([snap.raw_snapshot, snap.has_mod.to(torch.float32), snap.age_feats, snap.geo_feats], dim=-1)
        h = self.mlp(x.to(work_dtype)).unsqueeze(1).expand(bsz, n_q, self.d_model)
        pred, latent = self.readout(h, snap)
        mask = snap.has_any.view(bsz, 1, 1)
        pred = torch.where(mask, pred.to(out_dtype), torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=out_dtype))
        latent = torch.where(mask, latent.to(out_dtype), torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=out_dtype))
        return pred, latent, {}


_SYNC_CFG: dict[str, dict[str, int]] = {
    "2M": {"d_model": 192, "n_heads": 6, "n_layers": 4, "d_ff": 840},
    "8M": {"d_model": 384, "n_heads": 8, "n_layers": 4, "d_ff": 1708},
}
_ASYNC_CFG: dict[str, dict[str, int]] = {
    "2M": {"d_model": 192, "n_heads": 6, "n_layers": 4, "d_ff": 596},
    "8M": {"d_model": 384, "n_heads": 8, "n_layers": 4, "d_ff": 1214},
}


def build_exp016_model(
    name: str,
    d_in: int = SENSOR_DIM,
    d_out: int = 29,
    scale: str = "2M",
) -> nn.Module:
    if name in ("A_Sync_Base", "B_Sync_Geo"):
        cfg = _SYNC_CFG[scale]
        return SyncZOHControlledModel(
            d_in=d_in,
            d_out=d_out,
            use_explicit_geometry=(name == "B_Sync_Geo"),
            **cfg,
        )
    if name in ("C_Async_Base", "D_Async_Geo"):
        cfg = _ASYNC_CFG[scale]
        return AsyncEventControlledModel(
            d_in=d_in,
            d_out=d_out,
            use_explicit_geometry=(name == "D_Async_Geo"),
            **cfg,
        )
    if name == "R_Latest_Geo_MLP":
        return LatestGeoMLPReference(d_in=d_in, d_out=d_out, d_model=192)
    raise ValueError(f"Unknown exp016 model: {name!r}")
