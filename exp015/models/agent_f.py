"""Agent F: Strong Synchronous Challenger Architectures for Exp015.

Fixes the `exp013/models.py:109` `float32 + 1e4` timestamp precision loss (`~0.98 ms` ULP)
and index tie-breaking bias by performing all causal grid comparisons
(`t_capture <= tau_g` AND `t_arrival <= tau_g`) and simultaneous-event averaging in
`torch.float64`.

Exports two novel ~2.00M ranked synchronous challengers and two controlled baseline challengers:
  1. `Sync-ZOH-Age-Extrap` (~2.00M, novel challenger #1): Causal `float64` grid ZOH + explicit
     multi-scale observation age + causal 2-packet damped finite-difference velocity & clamped
     linear extrapolation + intra-modality age-gated GLU stem + causal relative-time RoPE
     Transformer with latest-tick anchored query readout.
  2. `Sync-TimeAware-GRU` (~2.00M, novel challenger #2): Multi-layer Pre-LN Residual GRU + FFN
     over synchronous grid frames with `[v_latest, v_extrap, dv_dt, age_basis, fresh_flag, has_m, has_prev]`
     and explicit grid-step interval conditioning.
  3. `Sync-ZOH-Age` (~2.00M, `is_baseline_challenger=True`): Clean pure ZOH + explicit observation
     age Transformer control isolating age compensation without velocity extrapolation.
  4. `Sync-LatestAge-MLP` (~0.25M at 2M scale, `is_baseline_challenger=True`, `low_param_reference=True`):
     Single-tick (`tau = t_now`) memoryless Residual MLP baseline testing whether sequence memory
     beyond `[v_latest, v_extrap, dv_dt, dt_age]` at `t_now` is needed.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from exp011_mve.models import ContinuousTimeRoPE, continuous_sinusoidal_pe
from exp015.contracts import (
    ARM_GRID_STEPS,
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    CAUSAL_TIME_EPS_S,
    SENSOR_DIM,
)

TIE_TIME_TOL_S: float = 1e-11
MIN_FD_DT_S: float = 1e-4
FD_DAMP_TAU_S: float = 0.015
EXTRAP_MAX_HORIZON_S: float = 0.25
MAX_AGE_CLAMP_S: float = 10.0

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "Sync-ZOH-Age-Extrap": {
        "agent": "Agent_F",
        "family": "Synchronous_Challenger",
        "description": (
            "Causal float64 synchronous grid Transformer with ZOH, multi-scale observation age, "
            "damped 2-packet finite-difference velocity, clamped linear extrapolation, and "
            "intra-modality age-gated stems."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_age", "no_timestamps", "no_modality_id", "no_cross_modal", "no_decay"],
    },
    "Sync-TimeAware-GRU": {
        "agent": "Agent_F",
        "family": "Synchronous_Challenger",
        "description": (
            "Multi-layer causal synchronous grid Pre-LN Residual GRU + FFN conditioned on ZOH value, "
            "observation age, causal finite-difference velocity, fresh-arrival flag, and step dt."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_age", "no_timestamps", "no_modality_id", "no_cross_modal", "no_decay"],
    },
    "Sync-ZOH-Age": {
        "agent": "Agent_F",
        "family": "Synchronous_Baseline_Challenger",
        "description": (
            "Precision-fixed float64 causal synchronous ZOH + explicit observation age Transformer "
            "control (without finite-difference velocity or extrapolation)."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": True,
        "ablation_switches": ["no_age", "no_timestamps", "no_modality_id", "no_cross_modal", "no_decay"],
    },
    "Sync-LatestAge-MLP": {
        "agent": "Agent_F",
        "family": "Synchronous_Baseline_Challenger",
        "description": (
            "Lightweight (~0.25M) single-tick memoryless synchronous MLP at t_now using latest ZOH, "
            "explicit observation age, and 2-packet causal velocity/extrapolation."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": True,
        "is_baseline_challenger": True,
        "ablation_switches": ["no_age", "no_timestamps", "no_modality_id", "no_cross_modal", "no_decay"],
    },
}


def _resolve_source_slices(
    d_in: int,
    source_slices: tuple[tuple[int, int], ...] | None,
) -> tuple[tuple[int, int], ...]:
    if source_slices is not None and len(source_slices) > 0:
        return tuple((int(lo), int(hi)) for lo, hi in source_slices)
    if d_in == SENSOR_DIM:
        return ARM_SOURCE_SLICES
    return ((0, d_in),)


def _build_grid_offsets_64(window_s: float, grid_steps: int, device: torch.device) -> Tensor:
    """Construct relative causal grid offsets `tau_g - t_now <= 0` in `float64`.

    For `grid_steps == 1`, returns `[0.0]` (`tau_0 = t_now`).
    For `grid_steps > 1`, places `G - 1` historical ticks shifted slightly inside `[-window_s, 0)`
    away from standard decimal/dyadic sensor timestamps (preventing float32 boundary-flip drift
    when external callers add `+1000.0` in float32), and anchors tick `G - 1` at exact `0.0` (`t_now`).
    """
    if grid_steps <= 1:
        return torch.zeros((1,), device=device, dtype=torch.float64)
    step = float(window_s) / float(grid_steps)
    # Shift historical ticks by +0.5287 * step so g=0 is inside [-window_s, 0) and ticks avoid 500Hz/256Hz collisions
    hist_idx = torch.arange(grid_steps - 1, 0, -1, device=device, dtype=torch.float64)
    hist_offsets = -(hist_idx - 0.4713) * step
    zero_now = torch.zeros((1,), device=device, dtype=torch.float64)
    return torch.cat([hist_offsets, zero_now], dim=0)


class CausalSyncResampler(nn.Module):
    """Exact `torch.float64` causal synchronous resampler with permutation-invariant tie averaging.

    Enforces:
      - `t_capture <= tau_g + 1e-11` AND `t_arrival <= tau_g + 1e-11` in `float64` at every tick `tau_g`.
      - Exact arithmetic mean across simultaneous same-source packets (`|t_cap - t_max| <= 1e-11`) in `float64`.
      - Zero payload contamination from invalid, future-captured, or unarrived packets (even if NaN/Inf).
      - Optional causal 2-packet damped finite-difference velocity, clamped linear extrapolation, and fresh flag.
    """

    def __init__(
        self,
        source_slices: tuple[tuple[int, int], ...],
        window_s: float = ARM_WINDOW_S,
        grid_steps: int = ARM_GRID_STEPS,
        include_velocity_extrap: bool = True,
        include_fresh_flag: bool = False,
    ) -> None:
        super().__init__()
        self.source_slices = source_slices
        self.n_sources = len(source_slices)
        self.window_s = float(window_s)
        self.grid_steps = int(grid_steps)
        self.include_velocity_extrap = bool(include_velocity_extrap)
        self.include_fresh_flag = bool(include_fresh_flag)

    def per_modality_feature_dims(self) -> list[int]:
        dims: list[int] = []
        for lo, hi in self.source_slices:
            dm = hi - lo
            if self.include_velocity_extrap:
                # [v_latest(dm), v_extrap(dm), dv_dt(dm), age_basis(4), (fresh(1)), has_m(1), has_prev(1)]
                extra = 7 if self.include_fresh_flag else 6
                dims.append(3 * dm + extra)
            else:
                # [v_latest(dm), age_basis(4), has_m(1)]
                dims.append(dm + 5)
        return dims

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        arrival_times: Tensor | None = None,
        ablate_mode: str | None = None,
    ) -> tuple[list[Tensor], Tensor, Tensor, Tensor]:
        """Resample irregular multi-source events onto synchronous relative grid ticks.

        Returns:
          - `mod_feats`: list of `M` tensors, each `[B, G, feat_dim_m]` in `float32`
          - `offsets_f32`: `[G]` grid offsets `tau_g - t_now <= 0` in `float32`
          - `step_dt_f32`: `[G]` grid step intervals in `float32`
          - `has_any_obs`: `[B]` boolean mask indicating samples with >=1 causal arrived active-source event
        """
        bsz, n_ev, _ = vals.shape
        device = vals.device
        g_steps = self.grid_steps
        offsets_64 = _build_grid_offsets_64(self.window_s, g_steps, device=device)  # [G]
        offsets_f32 = offsets_64.to(torch.float32)
        if g_steps > 1:
            first_dt = torch.full((1,), self.window_s / float(g_steps), device=device, dtype=torch.float64)
            step_dt_64 = torch.cat([first_dt, offsets_64[1:] - offsets_64[:-1]], dim=0)
        else:
            step_dt_64 = torch.full((1,), max(self.window_s, 0.02), device=device, dtype=torch.float64)
        step_dt_f32 = step_dt_64.to(torch.float32)

        if n_ev == 0:
            empty_feats = [
                torch.zeros((bsz, g_steps, fd), device=device, dtype=torch.float32)
                for fd in self.per_modality_feature_dims()
            ]
            return empty_feats, offsets_f32, step_dt_f32, torch.zeros((bsz,), device=device, dtype=torch.bool)

        t_now_64 = q_times[:, 0:1].to(torch.float64)  # [B, 1]
        true_rel_cap_64 = times.to(torch.float64) - t_now_64  # [B, N]
        if arrival_times is not None:
            true_rel_arr_64 = arrival_times.to(torch.float64) - t_now_64
        else:
            true_rel_arr_64 = true_rel_cap_64

        eff_src = torch.zeros_like(source_ids) if ablate_mode == "no_modality_id" else source_ids
        in_known_source = (eff_src >= 0) & (eff_src < self.n_sources)

        # Global causal eligibility at t_now (wipes unarrived/future/invalid values BEFORE any bmm)
        global_causal = (
            valid_mask.to(torch.bool)
            & in_known_source
            & (true_rel_cap_64 <= CAUSAL_TIME_EPS_S)
            & (true_rel_arr_64 <= CAUSAL_TIME_EPS_S)
        )  # [B, N]
        has_any_obs = global_causal.any(dim=1)  # [B]
        if not bool(has_any_obs.any().item()):
            empty_feats = [
                torch.zeros((bsz, g_steps, fd), device=device, dtype=torch.float32)
                for fd in self.per_modality_feature_dims()
            ]
            return empty_feats, offsets_f32, step_dt_f32, has_any_obs

        zero_scalar_64 = torch.zeros((1, 1, 1), device=device, dtype=torch.float64)
        safe_vals_64 = torch.where(global_causal.unsqueeze(-1), vals.to(torch.float64), zero_scalar_64)

        if ablate_mode == "no_timestamps":
            # Strictly preserve causal filtering against t_now, then collapse timestamps to 0.0
            causal_grid = global_causal.unsqueeze(1).expand(bsz, g_steps, n_ev)
            eff_rel_cap_64 = torch.zeros_like(true_rel_cap_64)
        else:
            grid_offs_view = offsets_64.view(1, g_steps, 1)  # [1, G, 1]
            causal_grid = (
                global_causal.unsqueeze(1)
                & (true_rel_cap_64.unsqueeze(1) <= (grid_offs_view + CAUSAL_TIME_EPS_S))
                & (true_rel_arr_64.unsqueeze(1) <= (grid_offs_view + CAUSAL_TIME_EPS_S))
            )  # [B, G, N]
            eff_rel_cap_64 = true_rel_cap_64

        neg_inf_64 = torch.tensor(-1e30, device=device, dtype=torch.float64)
        cap_exp_64 = eff_rel_cap_64.unsqueeze(1).expand(bsz, g_steps, n_ev)  # [B, G, N]
        offs_col_64 = offsets_64.view(1, g_steps, 1)
        step_dt_col_64 = step_dt_64.view(1, g_steps, 1)

        no_age = ablate_mode in ("no_age", "no_timestamps")
        no_decay = ablate_mode == "no_decay"

        mod_feats: list[Tensor] = []
        for m, (lo, hi) in enumerate(self.source_slices):
            vals_m_64 = safe_vals_64[:, :, lo:hi]  # [B, N, dm]
            mask_m = causal_grid & (eff_src == m).unsqueeze(1)  # [B, G, N]
            has_m = mask_m.any(dim=-1, keepdim=True)  # [B, G, 1]

            masked_t1 = torch.where(mask_m, cap_exp_64, neg_inf_64)
            t_max1 = masked_t1.amax(dim=-1, keepdim=True)  # [B, G, 1]
            is_latest = mask_m & (cap_exp_64 >= (t_max1 - TIE_TIME_TOL_S))
            w1_64 = is_latest.to(torch.float64)
            denom1_64 = w1_64.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v_latest = (torch.bmm(w1_64, vals_m_64) / denom1_64).to(torch.float32)
            v_latest = torch.where(has_m, v_latest, torch.zeros_like(v_latest))

            raw_age_64 = torch.where(
                has_m,
                (offs_col_64 - t_max1).clamp(min=0.0, max=MAX_AGE_CLAMP_S),
                torch.zeros_like(t_max1),
            )
            age_f32 = torch.zeros_like(raw_age_64, dtype=torch.float32) if no_age else raw_age_64.to(torch.float32)
            age_log = torch.log1p(age_f32 * 20.0)
            if no_age or no_decay:
                age_dec_slow = torch.zeros_like(age_f32)
                age_dec_fast = torch.zeros_like(age_f32)
            else:
                age_dec_slow = 1.0 - torch.exp(-5.0 * age_f32)
                age_dec_fast = 1.0 - torch.exp(-25.0 * age_f32)
            age_basis = torch.cat([age_f32, age_log, age_dec_slow, age_dec_fast], dim=-1)  # [B, G, 4]
            has_m_f32 = has_m.to(torch.float32)

            if not self.include_velocity_extrap:
                mod_feats.append(torch.cat([v_latest, age_basis, has_m_f32], dim=-1))
                continue

            # Second-latest distinct capture level for damped finite-difference velocity
            mask_prev = mask_m & (cap_exp_64 < (t_max1 - MIN_FD_DT_S))
            has_prev = mask_prev.any(dim=-1, keepdim=True)  # [B, G, 1]
            masked_t2 = torch.where(mask_prev, cap_exp_64, neg_inf_64)
            t_max2 = masked_t2.amax(dim=-1, keepdim=True)
            is_prev = mask_prev & (cap_exp_64 >= (t_max2 - TIE_TIME_TOL_S))
            w2_64 = is_prev.to(torch.float64)
            denom2_64 = w2_64.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v_prev = (torch.bmm(w2_64, vals_m_64) / denom2_64).to(torch.float32)

            dt_12_f32 = (t_max1 - t_max2).clamp(min=MIN_FD_DT_S).to(torch.float32)
            raw_vel = (v_latest - v_prev) / (dt_12_f32 + FD_DAMP_TAU_S)
            valid_vel = has_m & has_prev & (ablate_mode != "no_timestamps")
            dv_dt = torch.where(valid_vel, 10.0 * torch.tanh(raw_vel * 0.1), torch.zeros_like(v_latest))

            extrap_dt = age_f32.clamp(min=0.0, max=EXTRAP_MAX_HORIZON_S)
            v_extrap = v_latest + dv_dt * extrap_dt
            v_extrap = torch.where(has_m, v_extrap, torch.zeros_like(v_extrap))
            has_prev_f32 = (has_m & has_prev).to(torch.float32)

            parts = [v_latest, v_extrap, dv_dt, age_basis]
            if self.include_fresh_flag:
                if no_age:
                    fresh_f32 = torch.zeros_like(has_m_f32)
                else:
                    is_fresh = has_m & (raw_age_64 <= (step_dt_col_64 + 1e-6))
                    fresh_f32 = is_fresh.to(torch.float32)
                parts.append(fresh_f32)
            parts.extend([has_m_f32, has_prev_f32])
            mod_feats.append(torch.cat(parts, dim=-1))

        return mod_feats, offsets_f32, step_dt_f32, has_any_obs


class ModalityAgeGatedStem(nn.Module):
    """Intra-modality Pre-LN GLU stem allowing observation age to multiplicatively gate stale signals."""

    def __init__(self, in_dim: int, d_model: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.glu = nn.Linear(d_model, 2 * d_model)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(self.in_proj(x))
        val, gate = self.glu(h).chunk(2, dim=-1)
        return F.silu(val) * torch.sigmoid(gate)


class CausalGridRoPEAttention(nn.Module):
    """Multi-head relative-time CT-RoPE attention supporting causal grid self-attn & query cross-attn."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0 or (d_model // n_heads) % 2 != 0:
            raise ValueError(f"d_model={d_model} must divide into even head_dim across n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = ContinuousTimeRoPE(self.head_dim)

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        q_rel_times: Tensor,
        kv_rel_times: Tensor,
        causal_grid_mask: bool = False,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz, n_q, _ = q_in.shape
        n_k = kv_in.shape[1]

        q = self.q_proj(q_in).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply(q, q_rel_times)
        k = self.rope.apply(k, kv_rel_times)

        attn_mask: Tensor | None = None
        if causal_grid_mask and n_q == n_k:
            upper = torch.triu(torch.ones((n_q, n_k), device=q.device, dtype=torch.bool), diagonal=1)
            attn_mask = torch.zeros((1, 1, n_q, n_k), device=q.device, dtype=torch.float32).masked_fill(
                upper.view(1, 1, n_q, n_k), -1e9
            )

        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                scores = scores + attn_mask
            attn_w = F.softmax(scores, dim=-1)
            out = torch.matmul(attn_w, v.float()).to(q_in.dtype)
            attn_mean = attn_w.mean(dim=1)
        else:
            out = F.scaled_dot_product_attention(
                q.float(),
                k.float(),
                v.float(),
                attn_mask=attn_mask,
                dropout_p=0.0,
            ).to(q_in.dtype)
            attn_mean = None

        out = out.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)
        return self.out_proj(out), attn_mean


class CausalSyncTransformerBlock(nn.Module):
    """Pre-LN causal synchronous grid Transformer block with relative-time CT-RoPE."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, causal_grid: bool = True) -> None:
        super().__init__()
        self.causal_grid = causal_grid
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalGridRoPEAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: Tensor, grid_rel_times: Tensor) -> Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, grid_rel_times, grid_rel_times, causal_grid_mask=self.causal_grid)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class AnchoredQueryDecoder(nn.Module):
    """Continuous-horizon readout anchored on the `t_now` synchronous state `x[:, -1]` + CT-RoPE cross-attn."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.query_proj = nn.Linear(2 * d_model, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = CausalGridRoPEAttention(d_model, n_heads)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        ctx: Tensor,
        grid_rel_times: Tensor,
        q_rel_times: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz, n_q = q_rel_times.shape
        latest_anchor = ctx[:, -1:, :].expand(bsz, n_q, -1)
        horizon_pe = continuous_sinusoidal_pe(q_rel_times, self.d_model).to(ctx.dtype)
        q = self.query_proj(torch.cat([latest_anchor, horizon_pe], dim=-1))
        h, attn_w = self.cross_attn(
            self.norm_q(q),
            self.norm_kv(ctx),
            q_rel_times,
            grid_rel_times,
            causal_grid_mask=False,
            return_attn=return_attn,
        )
        q = q + h
        q = q + self.ff(self.norm_ff(q))
        return self.out_norm(q), attn_w


class SyncZOHAgeExtrapModel(nn.Module):
    """Primary Novel Synchronous Challenger #1: `Sync-ZOH-Age-Extrap` (~2.00M / ~8.00M / ~32.00M)."""

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] | None = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        grid_steps: int = ARM_GRID_STEPS,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 480,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = _resolve_source_slices(d_in, source_slices)
        self.window_s = float(window_s)
        self.grid_steps = int(grid_steps)
        self.d_model = d_model
        self.ablate_mode: str | None = None

        self.resampler = CausalSyncResampler(
            self.source_slices,
            window_s=self.window_s,
            grid_steps=self.grid_steps,
            include_velocity_extrap=True,
            include_fresh_flag=False,
        )
        self.mod_stems = nn.ModuleList(
            [ModalityAgeGatedStem(fd, d_model) for fd in self.resampler.per_modality_feature_dims()]
        )
        self.grid_pe = nn.Parameter(torch.randn(1, self.grid_steps, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [CausalSyncTransformerBlock(d_model, n_heads, d_ff, causal_grid=True) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = AnchoredQueryDecoder(d_model, n_heads, d_ff)
        self.head = nn.Linear(d_model, d_out)

    def _encode_and_decode(
        self,
        frame_x: Tensor,
        grid_rel_times: Tensor,
        q_rel_times: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        x = frame_x + self.grid_pe.to(frame_x.dtype)
        for layer in self.layers:
            x = layer(x, grid_rel_times)
        x = self.final_norm(x)
        return self.decoder(x, grid_rel_times, q_rel_times, return_attn=return_attn)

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
        del weights
        bsz, n_q = q_times.shape
        mod_feats, offsets_f32, _, has_any_obs = self.resampler(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            ablate_mode=self.ablate_mode,
        )
        if not bool(has_any_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32)
            return zp, zh, {}

        t_now_64 = q_times[:, 0:1].to(torch.float64)
        q_rel_f32 = (q_times.to(torch.float64) - t_now_64).to(torch.float32)
        if self.ablate_mode == "no_timestamps":
            q_rel_f32 = torch.zeros_like(q_rel_f32)
            grid_rel_f32 = torch.zeros((bsz, self.grid_steps), device=vals.device, dtype=torch.float32)
        else:
            grid_rel_f32 = offsets_f32.unsqueeze(0).expand(bsz, -1)

        if self.ablate_mode == "no_cross_modal":
            lat_parts: list[Tensor] = []
            for m, stem in enumerate(self.mod_stems):
                xm = stem(mod_feats[m])
                lm, _ = self._encode_and_decode(xm, grid_rel_f32, q_rel_f32, return_attn=False)
                lat_parts.append(lm)
            latent = torch.stack(lat_parts, dim=0).mean(dim=0)
            attn_w = None
        else:
            frame_x = sum(stem(mod_feats[m]) for m, stem in enumerate(self.mod_stems))
            latent, attn_w = self._encode_and_decode(frame_x, grid_rel_f32, q_rel_f32, return_attn=return_attn)

        pred = self.head(latent).float()
        latent = latent.float()
        if not bool(has_any_obs.all().item()):
            obs_mask = has_any_obs.view(bsz, 1, 1)
            pred = torch.where(obs_mask, pred, torch.zeros_like(pred))
            latent = torch.where(obs_mask, latent, torch.zeros_like(latent))

        aux: dict[str, Any] = {}
        if return_attn and attn_w is not None:
            aux["attn"] = attn_w
        return pred, latent, aux


class ResidualTimeAwareGRUBlock(nn.Module):
    """Pre-LN causal GRU + Pre-LN GELU FFN residual block for synchronous grid dynamics."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.gru(self.norm1(x))
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x


class SyncTimeAwareGRUModel(nn.Module):
    """Primary Novel Synchronous Challenger #2: `Sync-TimeAware-GRU` (~2.00M / ~8.00M / ~32.00M)."""

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] | None = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        grid_steps: int = ARM_GRID_STEPS,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 328,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = _resolve_source_slices(d_in, source_slices)
        self.window_s = float(window_s)
        self.grid_steps = int(grid_steps)
        self.d_model = d_model
        self.ablate_mode: str | None = None

        self.resampler = CausalSyncResampler(
            self.source_slices,
            window_s=self.window_s,
            grid_steps=self.grid_steps,
            include_velocity_extrap=True,
            include_fresh_flag=True,
        )
        self.mod_stems = nn.ModuleList(
            [ModalityAgeGatedStem(fd, d_model) for fd in self.resampler.per_modality_feature_dims()]
        )
        self.step_dt_proj = nn.Linear(4, d_model)
        self.layers = nn.ModuleList([ResidualTimeAwareGRUBlock(d_model, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = AnchoredQueryDecoder(d_model, n_heads, d_ff)
        self.head = nn.Linear(d_model, d_out)

    def _step_dt_embedding(self, step_dt_f32: Tensor) -> Tensor:
        if self.ablate_mode == "no_timestamps":
            dt = torch.zeros_like(step_dt_f32)
        else:
            dt = step_dt_f32
        feat = torch.stack(
            [dt, torch.log1p(dt * 50.0), 1.0 - torch.exp(-10.0 * dt), 1.0 - torch.exp(-40.0 * dt)],
            dim=-1,
        )  # [G, 4]
        return self.step_dt_proj(feat).unsqueeze(0)  # [1, G, D]

    def _encode_and_decode(
        self,
        frame_x: Tensor,
        dt_emb: Tensor,
        grid_rel_times: Tensor,
        q_rel_times: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        x = frame_x + dt_emb.to(frame_x.dtype)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return self.decoder(x, grid_rel_times, q_rel_times, return_attn=return_attn)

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
        del weights
        bsz, n_q = q_times.shape
        mod_feats, offsets_f32, step_dt_f32, has_any_obs = self.resampler(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            ablate_mode=self.ablate_mode,
        )
        if not bool(has_any_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32)
            return zp, zh, {}

        t_now_64 = q_times[:, 0:1].to(torch.float64)
        q_rel_f32 = (q_times.to(torch.float64) - t_now_64).to(torch.float32)
        if self.ablate_mode == "no_timestamps":
            q_rel_f32 = torch.zeros_like(q_rel_f32)
            grid_rel_f32 = torch.zeros((bsz, self.grid_steps), device=vals.device, dtype=torch.float32)
        else:
            grid_rel_f32 = offsets_f32.unsqueeze(0).expand(bsz, -1)
        dt_emb = self._step_dt_embedding(step_dt_f32)

        if self.ablate_mode == "no_cross_modal":
            lat_parts = [
                self._encode_and_decode(stem(mod_feats[m]), dt_emb, grid_rel_f32, q_rel_f32, return_attn=False)[0]
                for m, stem in enumerate(self.mod_stems)
            ]
            latent = torch.stack(lat_parts, dim=0).mean(dim=0)
            attn_w = None
        else:
            frame_x = sum(stem(mod_feats[m]) for m, stem in enumerate(self.mod_stems))
            latent, attn_w = self._encode_and_decode(
                frame_x, dt_emb, grid_rel_f32, q_rel_f32, return_attn=return_attn
            )

        pred = self.head(latent).float()
        latent = latent.float()
        if not bool(has_any_obs.all().item()):
            obs_mask = has_any_obs.view(bsz, 1, 1)
            pred = torch.where(obs_mask, pred, torch.zeros_like(pred))
            latent = torch.where(obs_mask, latent, torch.zeros_like(latent))

        aux: dict[str, Any] = {}
        if return_attn and attn_w is not None:
            aux["attn"] = attn_w
        return pred, latent, aux


class SyncZOHAgeModel(nn.Module):
    """Controlled Baseline Challenger: `Sync-ZOH-Age` (~2.00M, `is_baseline_challenger=True`).

    Direct precision-fixed upgrade of `Exp013` `Sync-ZOH-Grid` adding explicit observation age
    without finite-difference velocity or linear extrapolation.
    """

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] | None = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        grid_steps: int = ARM_GRID_STEPS,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 644,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = _resolve_source_slices(d_in, source_slices)
        self.window_s = float(window_s)
        self.grid_steps = int(grid_steps)
        self.d_model = d_model
        self.ablate_mode: str | None = None

        self.resampler = CausalSyncResampler(
            self.source_slices,
            window_s=self.window_s,
            grid_steps=self.grid_steps,
            include_velocity_extrap=False,
            include_fresh_flag=False,
        )
        self.mod_projs = nn.ModuleList(
            [nn.Linear(fd, d_model) for fd in self.resampler.per_modality_feature_dims()]
        )
        self.grid_pe = nn.Parameter(torch.randn(1, self.grid_steps, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [CausalSyncTransformerBlock(d_model, n_heads, d_ff, causal_grid=False) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = CausalGridRoPEAttention(d_model, n_heads)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _encode_and_decode(
        self,
        frame_x: Tensor,
        grid_rel_times: Tensor,
        q_rel_times: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz, n_q = q_rel_times.shape
        x = frame_x + self.grid_pe.to(frame_x.dtype)
        for layer in self.layers:
            x = layer(x, grid_rel_times)
        x = self.final_norm(x)

        q = self.query_token.expand(bsz, n_q, -1).to(x.dtype) + continuous_sinusoidal_pe(
            q_rel_times, self.d_model
        ).to(x.dtype)
        h, attn_w = self.cross_attn(
            self.norm_q(q),
            self.norm_kv(x),
            q_rel_times,
            grid_rel_times,
            causal_grid_mask=False,
            return_attn=return_attn,
        )
        q = q + h
        q = q + self.ff(self.norm_ff(q))
        return self.out_norm(q), attn_w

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
        del weights
        bsz, n_q = q_times.shape
        mod_feats, offsets_f32, _, has_any_obs = self.resampler(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            ablate_mode=self.ablate_mode,
        )
        if not bool(has_any_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32)
            return zp, zh, {}

        t_now_64 = q_times[:, 0:1].to(torch.float64)
        q_rel_f32 = (q_times.to(torch.float64) - t_now_64).to(torch.float32)
        if self.ablate_mode == "no_timestamps":
            q_rel_f32 = torch.zeros_like(q_rel_f32)
            grid_rel_f32 = torch.zeros((bsz, self.grid_steps), device=vals.device, dtype=torch.float32)
        else:
            grid_rel_f32 = offsets_f32.unsqueeze(0).expand(bsz, -1)

        if self.ablate_mode == "no_cross_modal":
            lat_parts = [
                self._encode_and_decode(proj(mod_feats[m]), grid_rel_f32, q_rel_f32, return_attn=False)[0]
                for m, proj in enumerate(self.mod_projs)
            ]
            latent = torch.stack(lat_parts, dim=0).mean(dim=0)
            attn_w = None
        else:
            frame_x = sum(proj(mod_feats[m]) for m, proj in enumerate(self.mod_projs))
            latent, attn_w = self._encode_and_decode(frame_x, grid_rel_f32, q_rel_f32, return_attn=return_attn)

        pred = self.head(latent).float()
        latent = latent.float()
        if not bool(has_any_obs.all().item()):
            obs_mask = has_any_obs.view(bsz, 1, 1)
            pred = torch.where(obs_mask, pred, torch.zeros_like(pred))
            latent = torch.where(obs_mask, latent, torch.zeros_like(latent))

        aux: dict[str, Any] = {}
        if return_attn and attn_w is not None:
            aux["attn"] = attn_w
        return pred, latent, aux


class ResidualMLPBlock(nn.Module):
    """Pre-LN SiLU residual MLP block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(F.silu(self.fc1(self.norm(x))))


class SyncLatestAgeMLPModel(nn.Module):
    """Lightweight Memoryless Synchronous Challenger: `Sync-LatestAge-MLP` (~0.25M at `2M` scale)."""

    def __init__(
        self,
        d_in: int = SENSOR_DIM,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] | None = ARM_SOURCE_SLICES,
        window_s: float = ARM_WINDOW_S,
        d_model: int = 160,
        n_layers: int = 3,
        d_ff: int = 208,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = _resolve_source_slices(d_in, source_slices)
        self.window_s = float(window_s)
        self.d_model = d_model
        self.ablate_mode: str | None = None

        self.resampler = CausalSyncResampler(
            self.source_slices,
            window_s=self.window_s,
            grid_steps=1,
            include_velocity_extrap=True,
            include_fresh_flag=False,
        )
        self.mod_projs = nn.ModuleList(
            [nn.Linear(fd, d_model) for fd in self.resampler.per_modality_feature_dims()]
        )
        self.q_proj = nn.Linear(d_model, d_model)
        self.blocks = nn.ModuleList([ResidualMLPBlock(d_model, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _run_mlp(self, x_snap: Tensor, q_emb: Tensor) -> Tensor:
        # x_snap: [B, 1, D], q_emb: [B, Q, D]
        x = x_snap + q_emb
        for blk in self.blocks:
            x = blk(x)
        return self.final_norm(x)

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
        del weights
        bsz, n_q = q_times.shape
        mod_feats, _, _, has_any_obs = self.resampler(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            ablate_mode=self.ablate_mode,
        )
        if not bool(has_any_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32)
            return zp, zh, {}

        t_now_64 = q_times[:, 0:1].to(torch.float64)
        q_rel_f32 = (q_times.to(torch.float64) - t_now_64).to(torch.float32)
        if self.ablate_mode == "no_timestamps":
            q_rel_f32 = torch.zeros_like(q_rel_f32)
        q_pe = continuous_sinusoidal_pe(q_rel_f32, self.d_model).to(mod_feats[0].dtype)
        q_emb = self.q_proj(q_pe)

        if self.ablate_mode == "no_cross_modal":
            lat_parts = [self._run_mlp(proj(mod_feats[m]), q_emb) for m, proj in enumerate(self.mod_projs)]
            latent = torch.stack(lat_parts, dim=0).mean(dim=0)
        else:
            x_snap = sum(proj(mod_feats[m]) for m, proj in enumerate(self.mod_projs))
            latent = self._run_mlp(x_snap, q_emb)

        pred = self.head(latent).float()
        latent = latent.float()
        if not bool(has_any_obs.all().item()):
            obs_mask = has_any_obs.view(bsz, 1, 1)
            pred = torch.where(obs_mask, pred, torch.zeros_like(pred))
            latent = torch.where(obs_mask, latent, torch.zeros_like(latent))

        aux: dict[str, Any] = {}
        if return_attn:
            aux["attn"] = torch.ones((bsz, n_q, 1), device=vals.device, dtype=torch.float32)
        return pred, latent, aux


_SCALE_CONFIGS: dict[str, dict[str, dict[str, int]]] = {
    "Sync-ZOH-Age-Extrap": {
        "2M": {"d_model": 192, "n_heads": 6, "n_layers": 4, "d_ff": 480},
        "8M": {"d_model": 384, "n_heads": 8, "n_layers": 4, "d_ff": 984},
        "32M": {"d_model": 640, "n_heads": 10, "n_layers": 6, "d_ff": 1900},
    },
    "Sync-TimeAware-GRU": {
        "2M": {"d_model": 192, "n_heads": 6, "n_layers": 4, "d_ff": 328},
        "8M": {"d_model": 384, "n_heads": 8, "n_layers": 4, "d_ff": 676},
        "32M": {"d_model": 640, "n_heads": 10, "n_layers": 6, "d_ff": 1356},
    },
    "Sync-ZOH-Age": {
        "2M": {"d_model": 192, "n_heads": 6, "n_layers": 4, "d_ff": 644},
        "8M": {"d_model": 384, "n_heads": 8, "n_layers": 4, "d_ff": 1300},
        "32M": {"d_model": 640, "n_heads": 10, "n_layers": 6, "d_ff": 2280},
    },
    "Sync-LatestAge-MLP": {
        "2M": {"d_model": 160, "n_layers": 3, "d_ff": 208},
        "8M": {"d_model": 320, "n_layers": 3, "d_ff": 436},
        "32M": {"d_model": 640, "n_layers": 3, "d_ff": 896},
    },
}


def build_candidate(
    name: str,
    d_in: int = SENSOR_DIM,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
    window_s: float = ARM_WINDOW_S,
    scale: str = "2M",
) -> nn.Module:
    """Instantiate an Agent F synchronous challenger at `scale in ('2M', '8M', '32M')`."""
    if name not in CANDIDATE_SPECS:
        raise KeyError(f"Unknown Agent F candidate {name!r}; available: {tuple(CANDIDATE_SPECS)}")
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale {scale!r}; expected one of ('2M', '8M', '32M')")

    cfg = _SCALE_CONFIGS[name][scale]
    if name == "Sync-ZOH-Age-Extrap":
        return SyncZOHAgeExtrapModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            window_s=window_s,
            grid_steps=ARM_GRID_STEPS,
            **cfg,
        )
    if name == "Sync-TimeAware-GRU":
        return SyncTimeAwareGRUModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            window_s=window_s,
            grid_steps=ARM_GRID_STEPS,
            **cfg,
        )
    if name == "Sync-ZOH-Age":
        return SyncZOHAgeModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            window_s=window_s,
            grid_steps=ARM_GRID_STEPS,
            **cfg,
        )
    return SyncLatestAgeMLPModel(
        d_in=d_in,
        d_out=d_out,
        source_slices=source_slices,
        window_s=window_s,
        **cfg,
    )


__all__ = [
    "CANDIDATE_SPECS",
    "CausalSyncResampler",
    "SyncLatestAgeMLPModel",
    "SyncTimeAwareGRUModel",
    "SyncZOHAgeExtrapModel",
    "SyncZOHAgeModel",
    "build_candidate",
]
