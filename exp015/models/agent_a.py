"""Agent A — Temporal Anchor Fusion candidate architectures for Exp015.

Implements two native asynchronous continuous-time multimodal architectures without
hand-crafted geometric priors (`uses_geometric_prior = False`):

1. `TAF-QueryCrossModal`:
   Query-anchored per-modality multi-scale continuous-time kernel aggregation with
   symmetric local crowding density normalization, explicit per-modality staleness
   descriptors (`dt_age = t_q - t_latest_m`), and a deep co-temporal SwiGLU cross-modal
   fusion trunk operating directly at `t_query`.

2. `TAF-MultiScaleAnchor`:
   Log-concentrated multi-scale causal temporal anchor lattice (`tau_1 < ... < tau_R = t_now`,
   ultra-fine near `t_now` and geometrically coarser over `[t_now - W, t_now]`), performing
   strictly causal per-modality aggregation at every anchor, co-temporal cross-modal
   fusion + staleness conditioning per anchor, causal CT-RoPE anchor sequence attention,
   and horizon-conditioned query readout.

Numerical & Causal Invariants:
- All timestamp ordering, causal filtering (`times <= t_now + 1e-11` and
  `arrival_times <= t_now + 1e-11`), and re-centering (`t - t_now`) execute in `torch.float64`
  before `torch.float32` continuous-time RoPE / kernel decay math.
- Zero future-capture or future-arrival leakage (`0.0` forward and gradient effect even under
  extreme payload spikes on unarrived tokens).
- Exact `0.0` tensor output when a sample has `N = 0` valid arrived observations.
- NaN-free under missing modalities (e.g., 100% `VISION` drop/blackout) via learnable
  modality-specific null observation priors.
- Invariant (`<< 1e-4`) to global clock shifts (`+1000s`), simultaneous-timestamp event
  permutations, arrival-order permutations, and batch padding (`B=1` vs `B=4/5`).
- Supports `model.ablate_mode` in `{"no_timestamps", "no_age", "no_modality_id", "no_cross_modal"}`.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "TAF-QueryCrossModal": {
        "agent": "Agent_A",
        "family": "Temporal_Anchor_Fusion",
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": [
            "no_timestamps",
            "no_age",
            "no_modality_id",
            "no_cross_modal",
        ],
        "description": (
            "Query-time per-modality multi-scale continuous-time kernel aggregation "
            "with symmetric crowding normalization, explicit modality staleness, and "
            "deep co-temporal SwiGLU cross-modal fusion trunk."
        ),
    },
    "TAF-MultiScaleAnchor": {
        "agent": "Agent_A",
        "family": "Temporal_Anchor_Fusion",
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": [
            "no_timestamps",
            "no_age",
            "no_modality_id",
            "no_cross_modal",
        ],
        "description": (
            "Log-spaced multi-scale causal temporal anchor lattice with per-anchor "
            "per-modality kernel aggregation, explicit anchor staleness, and causal "
            "CT-RoPE cross-modal anchor sequence Transformer."
        ),
    },
}

_AGE_FEAT_DIM = 8
_TIME_BASIS_DIM = 16


# ---------------------------------------------------------------------------
# Strict Float64/Float32 Continuous-Time Primitives
# ---------------------------------------------------------------------------


class RelativeCTRoPE(nn.Module):
    """Continuous-Time Rotary Position Embedding evaluated strictly on `t_now`-centered FP32 offsets.

    Evaluating RoPE on `rel_t = float32(float64(t) - float64(t_now))` eliminates large-angle
    float32 phase ULP drift under arbitrary global clock shifts (`t -> t + 1000s`).
    """

    omega: Tensor

    def __init__(self, head_dim: int, min_period: float = 0.04, max_period: float = 12.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RelativeCTRoPE, got {head_dim}")
        half = head_dim // 2
        exps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
        periods = min_period * ((max_period / min_period) ** exps)
        omega = (2.0 * math.pi / periods).to(torch.float32)
        self.register_buffer("omega", omega, persistent=False)

    def apply(self, x: Tensor, rel_times_f32: Tensor, enabled: bool = True) -> Tensor:
        """Rotate `x` (`[B, H, L, Dh]`) by `rel_times_f32` (`[B, L]`) in FP32."""
        if not enabled:
            return x
        orig_dtype = x.dtype
        angles = rel_times_f32.to(torch.float32).unsqueeze(-1) * self.omega.view(1, 1, -1)
        cos = torch.cos(angles).unsqueeze(1)
        sin = torch.sin(angles).unsqueeze(1)
        xf = x.float()
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.cat([out1, out2], dim=-1).to(orig_dtype)


def encode_relative_lag_basis(
    lag_s_f32: Tensor,
    window_s: float,
    enabled: bool = True,
) -> Tensor:
    """Smooth bounded continuous-time feature basis (`[..., 16]`) for non-negative lag/horizon `lag_s`."""
    if not enabled:
        return torch.zeros((*lag_s_f32.shape, _TIME_BASIS_DIM), device=lag_s_f32.device, dtype=torch.float32)
    tau = torch.clamp(lag_s_f32.to(torch.float32), min=0.0, max=20.0)
    w = max(float(window_s), 0.05)
    norm_tau = torch.clamp(tau / w, max=10.0)
    log_tau_fast = torch.log1p(tau / 0.015)
    log_tau_med = torch.log1p(tau / 0.080)
    log_tau_slow = torch.log1p(tau / 0.300)
    exp_1 = torch.exp(-tau / 0.015)
    exp_2 = torch.exp(-tau / 0.050)
    exp_3 = torch.exp(-tau / 0.160)
    exp_4 = torch.exp(-tau / 0.600)

    # Multi-frequency smooth phase features on log-compressed lag
    u = torch.log1p(tau / 0.020)
    freqs = (1.0, 2.5, 6.0, 14.0)
    trig = []
    for f in freqs:
        trig.append(torch.sin(u * f))
        trig.append(torch.cos(u * f))

    return torch.stack(
        [
            norm_tau,
            log_tau_fast,
            log_tau_med,
            log_tau_slow,
            exp_1,
            exp_2,
            exp_3,
            exp_4,
            *trig,
        ],
        dim=-1,
    )


def build_modality_age_descriptor(
    has_m: Tensor,
    age_s_f32: Tensor,
    count_m_f32: Tensor,
    window_s: float,
    use_age: bool = True,
) -> Tensor:
    """Construct `[..., 8]` explicit per-modality presence, density, and staleness descriptor."""
    present = has_m.to(torch.float32)
    cnt_feat = torch.log1p(torch.clamp(count_m_f32.to(torch.float32), min=0.0)) * 0.25
    if not use_age:
        zeros = torch.zeros_like(present)
        return torch.stack([present, cnt_feat, zeros, zeros, zeros, zeros, zeros, zeros], dim=-1)

    w = max(float(window_s), 0.05)
    dt = torch.where(has_m, torch.clamp(age_s_f32.to(torch.float32), min=0.0, max=20.0), torch.full_like(present, w))
    norm_age = torch.clamp(dt / w, max=5.0)
    log_age = torch.log1p(dt / 0.020)
    fresh_20ms = present * torch.exp(-dt / 0.020)
    fresh_80ms = present * torch.exp(-dt / 0.080)
    fresh_250ms = present * torch.exp(-dt / 0.250)
    fresh_600ms = present * torch.exp(-dt / 0.600)
    return torch.stack(
        [present, cnt_feat, norm_age, log_age, fresh_20ms, fresh_80ms, fresh_250ms, fresh_600ms],
        dim=-1,
    )


def compute_symmetric_crowding_weights(
    rel_t_f32: Tensor,
    eff_src: Tensor,
    causal_mask: Tensor,
    sigma_s: float = 0.025,
    use_modality_partition: bool = True,
    use_timestamps: bool = True,
) -> Tensor:
    """Compute exact permutation- & simultaneous-timestamp-invariant local measure weights `1 / crowd_j`.

    Unlike argsort-based trapezoidal differences (which assign asymmetric weights to simultaneous
    same-source packets and inflate blackout-boundary packets), kernel crowding `c_j` is strictly
    symmetric for co-temporal tokens (`t_i == t_j => c_i == c_j`), cancels duplicate packet bursts
    (`4x` burst `=> w_j = 0.25`), and ignores padded/unarrived slots.
    """
    bsz, n_tok = rel_t_f32.shape
    if n_tok == 0:
        return torch.ones((bsz, 0), device=rel_t_f32.device, dtype=torch.float32)

    valid_pair = causal_mask.unsqueeze(2) & causal_mask.unsqueeze(1)  # [B, N, N]
    if use_modality_partition:
        same_mod = eff_src.unsqueeze(2) == eff_src.unsqueeze(1)
        valid_pair = valid_pair & same_mod

    if use_timestamps:
        dt_abs = torch.abs(rel_t_f32.unsqueeze(2) - rel_t_f32.unsqueeze(1))
        kern = torch.exp(-dt_abs / max(sigma_s, 1e-4))
    else:
        kern = torch.ones((bsz, n_tok, n_tok), device=rel_t_f32.device, dtype=torch.float32)

    kern = torch.where(valid_pair, kern, torch.zeros_like(kern))
    crowd = kern.sum(dim=-1)  # [B, N], >= 1.0 on every valid token since (j, j) is valid!
    w = torch.where(causal_mask, 1.0 / torch.clamp(crowd, min=1.0), torch.ones_like(crowd))
    return w


def sanitize_causal_inputs(
    times: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    valid_mask: Tensor,
    q_times: Tensor,
    arrival_times: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Perform strict float64 causal filtering and zero-fill unarrived/invalid token payloads.

    Guarantees 0.0 forward and backward leakage from any event with `times > t_now + 1e-11`
    or `arrival_times > t_now + 1e-11`, even if unarrived `vals` contain extreme spikes or NaNs.
    """
    t_ev64 = times.to(torch.float64)
    q_t64 = q_times.to(torch.float64)
    t_now64 = q_t64[:, 0:1]  # [B, 1]

    if vals.shape[1] == 0:
        empty_mask = torch.zeros((vals.shape[0], 0), device=vals.device, dtype=torch.bool)
        has_obs = torch.zeros((vals.shape[0],), device=vals.device, dtype=torch.bool)
        rel_q_f32 = (q_t64 - t_now64).to(torch.float32)
        return (
            empty_mask,
            has_obs,
            torch.zeros((vals.shape[0], 0), device=vals.device, dtype=torch.float64),
            torch.zeros((vals.shape[0], 0), device=vals.device, dtype=torch.float32),
            rel_q_f32,
            vals,
            source_ids,
        )

    causal_mask = valid_mask.bool() & torch.isfinite(t_ev64) & (t_ev64 <= t_now64 + 1e-11)
    if arrival_times is not None:
        t_arr64 = arrival_times.to(torch.float64)
        causal_mask = causal_mask & torch.isfinite(t_arr64) & (t_arr64 <= t_now64 + 1e-11)

    has_obs = causal_mask.any(dim=1)  # [B]

    # Zero-fill masked payloads BEFORE any linear layer or norm touches them
    mask_3d = causal_mask.unsqueeze(-1)
    safe_vals = vals.masked_fill(~mask_3d, 0.0)
    safe_vals = torch.where(mask_3d, torch.nan_to_num(safe_vals, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(vals))
    safe_srcs = torch.where(causal_mask, source_ids.clamp(min=0), torch.zeros_like(source_ids))

    # Re-center timestamps relative to t_now in float64 before casting to float32
    safe_t64 = torch.where(causal_mask, t_ev64, t_now64.expand_as(t_ev64))
    rel_ev_64 = safe_t64 - t_now64  # <= 1e-11, in [-W, 0]
    rel_ev_f32 = rel_ev_64.to(torch.float32)
    rel_q_f32 = (q_t64 - t_now64).to(torch.float32)

    return causal_mask, has_obs, rel_ev_64, rel_ev_f32, rel_q_f32, safe_vals, safe_srcs


# ---------------------------------------------------------------------------
# Shared Neural Building Blocks
# ---------------------------------------------------------------------------


class SwiGLUFFN(nn.Module):
    """Multiplicative gated feed-forward block `(SiLU(W_g x) * W_v x) W_o`."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff)
        self.w_val = nn.Linear(d_model, d_ff)
        self.w_out = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_out(F.silu(self.w_gate(x)) * self.w_val(x))


class GatedCrossModalResBlock(nn.Module):
    """Pre-LN SwiGLU residual block for co-temporal multimodal feature interaction."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.ffn(self.norm(x))


class EventContextLayer(nn.Module):
    """Permutation-invariant continuous-time event self-attention with null key/value guard."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, window_s: float = 0.60) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_s = max(float(window_s), 0.05)

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RelativeCTRoPE(self.head_dim, min_period=0.04, max_period=10.0)

        # Multi-scale local temporal locality rates + crowding measure weights
        init_gamma = torch.log(torch.exp(torch.linspace(0.5, 6.0, n_heads, dtype=torch.float32)) - 1.0)
        self.raw_gamma = nn.Parameter(init_gamma.view(1, n_heads, 1, 1))
        init_alpha = torch.linspace(0.0, 0.5, n_heads, dtype=torch.float32)
        self.crowd_alpha = nn.Parameter(init_alpha.view(1, n_heads, 1, 1))
        self.null_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), -2.0, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim, dtype=torch.float32))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: Tensor,
        rel_t_f32: Tensor,
        crowd_w: Tensor,
        eff_src: Tensor,
        causal_mask: Tensor,
        use_timestamps: bool = True,
        intra_modal_only: bool = False,
    ) -> Tensor:
        bsz, n_tok, _ = x.shape
        mask_3d = causal_mask.unsqueeze(-1)
        xn = self.norm1(x).masked_fill(~mask_3d, 0.0)

        q = self.q_proj(xn).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(xn).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(xn).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply(q, rel_t_f32, enabled=use_timestamps)
        k = self.rope.apply(k, rel_t_f32, enabled=use_timestamps)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if use_timestamps:
            dt_abs = torch.abs(rel_t_f32.unsqueeze(2) - rel_t_f32.unsqueeze(1)).unsqueeze(1)
            gamma = F.softplus(self.raw_gamma.float())
            scores = scores - gamma * (dt_abs / self.window_s)

        log_w = torch.log(torch.clamp(crowd_w.float(), min=1e-4)).view(bsz, 1, 1, n_tok)
        scores = scores + self.crowd_alpha.float() * log_w

        pair_valid = causal_mask.view(bsz, 1, 1, n_tok)
        if intra_modal_only:
            same_src = (eff_src.unsqueeze(2) == eff_src.unsqueeze(1)).unsqueeze(1)
            pair_valid = pair_valid & same_src

        scores = scores.masked_fill(~pair_valid, float("-inf"))
        null_col = torch.clamp(self.null_logit.float(), -15.0, 15.0).expand(bsz, self.n_heads, n_tok, 1)
        attn_w = F.softmax(torch.cat([scores, null_col], dim=-1), dim=-1)

        null_v_col = self.null_v.float().expand(bsz, self.n_heads, 1, self.head_dim)
        v_ext = torch.cat([v.float(), null_v_col], dim=2)
        attn_out = torch.matmul(attn_w, v_ext).to(x.dtype)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, n_tok, self.d_model)

        x = x + self.out_proj(attn_out)
        x = x.masked_fill(~mask_3d, 0.0)
        x = x + self.ffn(self.norm2(x))
        return x.masked_fill(~mask_3d, 0.0)


# ---------------------------------------------------------------------------
# Candidate 1: TAF-QueryCrossModal
# ---------------------------------------------------------------------------


class ModalityMultiScaleQueryPool(nn.Module):
    """Query-anchored per-modality multi-scale continuous-time kernel aggregation at `q_times`.

    Each sensor modality `m in 0..M-1` aggregates exclusively over its arrived packets via `H`
    multi-scale exponential recency heads (from ~12ms instantaneous state heads with zero measure
    suppression up to ~600ms smooth trend heads), paired with a modality-specific null prior for
    dropout/blackout resilience and exact `float64 -> float32` modality staleness calculation.
    """

    def __init__(self, n_modalities: int, d_model: int, n_heads: int, window_s: float = 0.60) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_modalities = n_modalities
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_s = max(float(window_s), 0.05)

        self.mod_queries = nn.Parameter(torch.randn(1, 1, n_modalities, d_model) * 0.02)
        self.q_horizon_proj = nn.Linear(_TIME_BASIS_DIM, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RelativeCTRoPE(self.head_dim, min_period=0.04, max_period=10.0)

        # Per-modality, per-head multi-scale recency decay rates (timescales ~12ms .. ~600ms)
        taus = torch.logspace(math.log10(0.012), math.log10(0.60), n_heads, dtype=torch.float32)
        gammas = 1.0 / taus  # [H] in s^-1 (~83.3 down to ~1.67 s^-1, capped safely)
        gammas = torch.clamp(gammas, max=45.0)
        raw_g = torch.log(torch.expm1(gammas)).view(1, 1, n_heads, 1, 1).repeat(1, n_modalities, 1, 1, 1)
        self.raw_recency_gamma = nn.Parameter(raw_g)

        # Fast heads use 0.0 crowding bias (sharp instantaneous reading); slow heads use 0.5
        init_alpha = torch.linspace(0.0, 0.6, n_heads, dtype=torch.float32)
        init_alpha[: max(n_heads // 2, 1)] = 0.0
        self.crowd_alpha = nn.Parameter(init_alpha.view(1, 1, n_heads, 1, 1).repeat(1, n_modalities, 1, 1, 1))

        self.null_logit = nn.Parameter(torch.full((1, n_modalities, n_heads, 1, 1), -2.5, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_modalities, n_heads, 1, self.head_dim, dtype=torch.float32))

    def forward(
        self,
        ev_ctx: Tensor,  # [B, N, D]
        rel_ev_64: Tensor,  # [B, N] float64 (t_ev - t_now <= 0)
        rel_ev_f32: Tensor,  # [B, N] float32
        rel_q_f32: Tensor,  # [B, Q] float32 (t_q - t_now)
        crowd_w: Tensor,  # [B, N] float32
        eff_src: Tensor,  # [B, N] int64
        causal_mask: Tensor,  # [B, N] bool
        use_timestamps: bool = True,
        use_age: bool = True,
        use_modality_id: bool = True,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        bsz, n_tok, _ = ev_ctx.shape
        n_q = rel_q_f32.shape[1]
        m_cnt = self.n_modalities
        mask_3d = causal_mask.unsqueeze(-1)

        # Query embeddings for every (query q, modality m): [B, Q, M, D]
        q_h_basis = encode_relative_lag_basis(
            torch.clamp(rel_q_f32, min=0.0),
            self.window_s,
            enabled=use_timestamps,
        )  # [B, Q, 16]
        q_base = self.mod_queries.expand(bsz, n_q, m_cnt, self.d_model)
        if not use_modality_id:
            # Collapse modality-specific query vectors to their shared mean
            q_base = q_base.mean(dim=2, keepdim=True).expand_as(q_base)
        q_in = self.norm_q(q_base + self.q_horizon_proj(q_h_basis).to(q_base.dtype).unsqueeze(2))

        kv_in = self.norm_kv(ev_ctx).masked_fill(~mask_3d, 0.0)
        k = self.k_proj(kv_in).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        k_rot = self.rope.apply(k, rel_ev_f32, enabled=use_timestamps)  # [B, H, N, Dh]

        # Flatten (Q * M) queries so all modalities & query horizons execute in one batched GEMM
        qm_flat = q_in.reshape(bsz, n_q * m_cnt, self.d_model)
        q_proj = self.q_proj(qm_flat).view(bsz, n_q * m_cnt, self.n_heads, self.head_dim).transpose(1, 2)
        rel_qm_f32 = rel_q_f32.unsqueeze(2).expand(bsz, n_q, m_cnt).reshape(bsz, n_q * m_cnt)
        q_rot = self.rope.apply(q_proj, rel_qm_f32, enabled=use_timestamps)  # [B, H, Q*M, Dh]

        scores = torch.matmul(q_rot.float(), k_rot.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.view(bsz, self.n_heads, n_q, m_cnt, n_tok).permute(0, 3, 1, 2, 4)  # [B, M, H, Q, N]

        # Exact float64 -> float32 lag dt_{q, j} = (t_q - t_now) - (t_j - t_now)
        rel_q_64 = rel_q_f32.to(torch.float64)  # [B, Q]
        dt_q_ev_64 = rel_q_64.unsqueeze(-1) - rel_ev_64.unsqueeze(1)  # [B, Q, N]
        dt_q_ev_f32 = torch.clamp(dt_q_ev_64.to(torch.float32), min=0.0, max=30.0)  # [B, Q, N]

        if use_timestamps and use_age:
            gamma = torch.clamp(F.softplus(self.raw_recency_gamma.float()), max=45.0)  # [1, M, H, 1, 1]
            scores = scores - gamma * dt_q_ev_f32.view(bsz, 1, 1, n_q, n_tok)

        log_w = torch.log(torch.clamp(crowd_w.float(), min=1e-4)).view(bsz, 1, 1, 1, n_tok)
        alpha = self.crowd_alpha.float()
        if not use_modality_id:
            alpha = alpha.mean(dim=1, keepdim=True).expand_as(alpha)
        scores = scores + alpha * log_w

        # Modality partition mask: [B, M, N]
        if use_modality_id:
            mod_ids = torch.arange(m_cnt, device=ev_ctx.device, dtype=eff_src.dtype).view(1, m_cnt, 1)
            mod_valid = causal_mask.unsqueeze(1) & (eff_src.unsqueeze(1) == mod_ids)  # [B, M, N]
        else:
            mod_valid = causal_mask.unsqueeze(1).expand(bsz, m_cnt, n_tok)

        scores = scores.masked_fill(~mod_valid.view(bsz, m_cnt, 1, 1, n_tok), float("-inf"))
        null_logit = torch.clamp(self.null_logit.float(), -15.0, 15.0)
        if not use_modality_id:
            null_logit = null_logit.mean(dim=1, keepdim=True).expand_as(null_logit)
        null_col = null_logit.expand(bsz, m_cnt, self.n_heads, n_q, 1)
        attn_w = F.softmax(torch.cat([scores, null_col], dim=-1), dim=-1)  # [B, M, H, Q, N+1]

        # Multiply real attention weights [B, M, H, Q, N] with v [B, 1, H, N, Dh] + null_v contribution
        attn_real = attn_w[..., :n_tok]  # [B, M, H, Q, N]
        attn_null = attn_w[..., n_tok:]  # [B, M, H, Q, 1]
        out_real = torch.matmul(attn_real, v.float().unsqueeze(1))  # [B, M, H, Q, Dh]
        nv = self.null_v.float()
        if not use_modality_id:
            nv = nv.mean(dim=1, keepdim=True).expand_as(nv)
        out_total = (out_real + attn_null * nv).to(ev_ctx.dtype)  # [B, M, H, Q, Dh]

        # Reshape back to [B, Q, M, D]
        z_mod = out_total.permute(0, 3, 1, 2, 4).contiguous().view(bsz, n_q, m_cnt, self.d_model)
        z_mod = self.out_proj(z_mod)

        # Compute exact permutation-invariant latest observation age per (B, Q, M) in float64!
        # dt_q_ev_64: [B, Q, N], mod_valid: [B, M, N] -> [B, Q, M, N]
        qm_valid = mod_valid.unsqueeze(1).expand(bsz, n_q, m_cnt, n_tok)
        has_qm = qm_valid.any(dim=-1)  # [B, Q, M]
        count_qm = qm_valid.to(torch.float32).sum(dim=-1)  # [B, Q, M]
        if n_tok > 0:
            dt_qm_64 = torch.where(
                qm_valid,
                torch.clamp(dt_q_ev_64.unsqueeze(2), min=0.0),
                torch.full((bsz, n_q, m_cnt, n_tok), 1e9, device=ev_ctx.device, dtype=torch.float64),
            )
            min_age_s_f32 = dt_qm_64.min(dim=-1).values.to(torch.float32)  # [B, Q, M]
        else:
            min_age_s_f32 = torch.full((bsz, n_q, m_cnt), self.window_s, device=ev_ctx.device, dtype=torch.float32)
        min_age_s_f32 = torch.where(has_qm, min_age_s_f32, torch.full_like(min_age_s_f32, self.window_s))

        age_desc = build_modality_age_descriptor(
            has_m=has_qm,
            age_s_f32=min_age_s_f32,
            count_m_f32=count_qm,
            window_s=self.window_s,
            use_age=(use_timestamps and use_age),
        )  # [B, Q, M, 8]

        mean_attn = attn_real.mean(dim=(1, 2)) if return_attn else None  # [B, Q, N]
        return z_mod, age_desc, min_age_s_f32, has_qm, mean_attn


class TAFQueryCrossModalModel(nn.Module):
    """Candidate 1 (`TAF-QueryCrossModal`): Query-Time Per-Modality Multi-Scale Aggregation + SwiGLU Fusion."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 160,
        n_heads: int = 5,
        n_event_layers: int = 2,
        d_ff_event: int = 320,
        d_fusion: int = 256,
        n_fusion_layers: int = 4,
        d_ff_fusion: int = 384,
        num_sources: int = 8,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = source_slices or ((0, d_in), (0, d_in), (0, d_in))
        self.n_modalities = len(self.source_slices)
        self.window_s = max(float(window_s), 0.05)
        self.d_model = d_model
        self.d_fusion = d_fusion
        self.uses_geometric_prior = False
        self.ablate_mode: str | None = None

        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, self.n_modalities + 1), d_model)
        self.age_proj = nn.Linear(_TIME_BASIS_DIM, d_model)

        self.event_layers = nn.ModuleList(
            [EventContextLayer(d_model, n_heads, d_ff_event, window_s=self.window_s) for _ in range(n_event_layers)]
        )
        self.event_norm = nn.LayerNorm(d_model)

        self.query_pool = ModalityMultiScaleQueryPool(
            n_modalities=self.n_modalities,
            d_model=d_model,
            n_heads=n_heads,
            window_s=self.window_s,
        )

        joint_in_dim = self.n_modalities * (d_model + _AGE_FEAT_DIM) + _TIME_BASIS_DIM
        self.fusion_in_proj = nn.Linear(joint_in_dim, d_fusion)
        self.fusion_blocks = nn.ModuleList(
            [GatedCrossModalResBlock(d_fusion, d_ff_fusion) for _ in range(n_fusion_layers)]
        )
        self.fusion_norm = nn.LayerNorm(d_fusion)
        self.latent_proj = nn.Linear(d_fusion, d_model)
        self.head = nn.Linear(d_fusion, d_out)

    def _run_fusion_trunk(self, z_mod: Tensor, age_desc: Tensor, q_h_basis: Tensor) -> Tensor:
        bsz, n_q, _, _ = z_mod.shape
        flat_z = z_mod.reshape(bsz, n_q, self.n_modalities * self.d_model)
        flat_a = age_desc.reshape(bsz, n_q, self.n_modalities * _AGE_FEAT_DIM)
        joint = torch.cat([flat_z, flat_a.to(flat_z.dtype), q_h_basis.to(flat_z.dtype)], dim=-1)
        u = self.fusion_in_proj(joint)
        for blk in self.fusion_blocks:
            u = blk(u)
        return self.fusion_norm(u)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor | None,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
        arrival_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        del weights  # Replaced by symmetric simultaneous-safe kernel crowding weights
        mode = self.ablate_mode
        use_timestamps = mode != "no_timestamps"
        use_age = mode not in ("no_timestamps", "no_age")
        use_modality_id = mode != "no_modality_id"
        no_cross_modal = mode == "no_cross_modal"

        bsz, n_q = q_times.shape
        (
            causal_mask,
            has_obs,
            rel_ev_64,
            rel_ev_f32,
            rel_q_f32,
            safe_vals,
            safe_srcs,
        ) = sanitize_causal_inputs(times, vals, source_ids, valid_mask, q_times, arrival_times)

        if safe_vals.shape[1] == 0 or not bool(has_obs.any().item()):
            zero_anchor = self.head.weight.sum() * 0.0
            z_pred = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32) + zero_anchor
            z_lat = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32) + zero_anchor
            aux_empty: dict[str, Any] = {}
            if return_attn:
                aux_empty["attn_weights"] = torch.zeros(
                    (bsz, n_q, safe_vals.shape[1]), device=vals.device, dtype=torch.float32
                )
            return z_pred, z_lat, aux_empty

        eff_src = safe_srcs.clamp(min=0, max=self.src_emb.num_embeddings - 1)
        crowd_w = compute_symmetric_crowding_weights(
            rel_t_f32=rel_ev_f32,
            eff_src=eff_src,
            causal_mask=causal_mask,
            sigma_s=0.025,
            use_modality_partition=use_modality_id,
            use_timestamps=use_timestamps,
        )

        mask_3d = causal_mask.unsqueeze(-1)
        ev_age_basis = encode_relative_lag_basis(-rel_ev_f32, self.window_s, enabled=use_age)
        x = self.val_proj(safe_vals) + self.age_proj(ev_age_basis).to(safe_vals.dtype)
        if use_modality_id:
            x = x + self.src_emb(eff_src)
        x = x.masked_fill(~mask_3d, 0.0)

        for layer in self.event_layers:
            x = layer(
                x,
                rel_t_f32=rel_ev_f32,
                crowd_w=crowd_w,
                eff_src=eff_src,
                causal_mask=causal_mask,
                use_timestamps=use_timestamps,
                intra_modal_only=no_cross_modal,
            )
        x = self.event_norm(x).masked_fill(~mask_3d, 0.0)

        z_mod, age_desc, min_age_s, has_qm, attn_w = self.query_pool(
            ev_ctx=x,
            rel_ev_64=rel_ev_64,
            rel_ev_f32=rel_ev_f32,
            rel_q_f32=rel_q_f32,
            crowd_w=crowd_w,
            eff_src=eff_src,
            causal_mask=causal_mask,
            use_timestamps=use_timestamps,
            use_age=use_age,
            use_modality_id=use_modality_id,
            return_attn=return_attn,
        )

        q_h_basis = encode_relative_lag_basis(
            torch.clamp(rel_q_f32, min=0.0),
            self.window_s,
            enabled=use_timestamps,
        )

        if not no_cross_modal:
            u = self._run_fusion_trunk(z_mod, age_desc, q_h_basis)
        else:
            # Pure additive per-modality decomposition (eliminates all cross-modal product terms)
            u_acc = torch.zeros((bsz, n_q, self.d_fusion), device=vals.device, dtype=z_mod.dtype)
            for m in range(self.n_modalities):
                zm_iso = torch.zeros_like(z_mod)
                am_iso = torch.zeros_like(age_desc)
                zm_iso[:, :, m, :] = z_mod[:, :, m, :]
                am_iso[:, :, m, :] = age_desc[:, :, m, :]
                u_acc = u_acc + self._run_fusion_trunk(zm_iso, am_iso, q_h_basis)
            u = u_acc / float(max(self.n_modalities, 1))

        pred = self.head(u).float()
        h_q = self.latent_proj(u).float()

        obs_row = has_obs.view(bsz, 1, 1)
        pred = torch.where(obs_row, pred, torch.zeros_like(pred))
        h_q = torch.where(obs_row, h_q, torch.zeros_like(h_q))

        aux: dict[str, Any] = {
            "modality_ages_s": min_age_s.detach(),
            "modality_present": has_qm.detach(),
        }
        if return_attn and attn_w is not None:
            aux["attn_weights"] = torch.where(obs_row, attn_w.float(), torch.zeros_like(attn_w.float()))
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Candidate 2: TAF-MultiScaleAnchor
# ---------------------------------------------------------------------------


def build_log_concentrated_anchor_offsets(n_anchors: int, window_s: float, kappa: float = 7.0) -> Tensor:
    """Return float64 non-positive anchor offsets `rel_tau in [-window_s, 0.0]` (`rel_tau[-1] == 0.0`).

    Concentrates anchor resolution exponentially near `t_now` (~8-14ms spacing for sharp kinematics)
    while spanning the full `[t_now - window_s, t_now]` history window in `R` compact tokens.
    """
    if n_anchors <= 1:
        return torch.zeros((1,), dtype=torch.float64)
    s = torch.linspace(1.0, 0.0, n_anchors, dtype=torch.float64)
    # delta(s=0) = 0 (at t_now), delta(s=1) = window_s (at t_now - window_s)
    deltas = float(window_s) * (((1.0 + kappa) ** s - 1.0) / kappa)
    rel_offsets = -deltas
    rel_offsets[-1] = 0.0
    return rel_offsets


class AnchorModalityPool(nn.Module):
    """Strictly causal per-anchor, per-modality multi-scale kernel aggregation over arrived events.

    At anchor `tau_r <= t_now`, only events satisfying BOTH arrival causality (`t_arr <= t_now`,
    `t_cap <= t_now`) AND physical anchor causality (`t_cap <= tau_r + 1e-11`) are visible.
    """

    anchor_rel_64: Tensor
    anchor_scale_f32: Tensor

    def __init__(
        self,
        n_modalities: int,
        n_anchors: int,
        d_model: int,
        n_heads: int,
        window_s: float = 0.60,
        kappa: float = 7.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_modalities = n_modalities
        self.n_anchors = n_anchors
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_s = max(float(window_s), 0.05)

        rel_64 = build_log_concentrated_anchor_offsets(n_anchors, self.window_s, kappa=kappa)
        # Local anchor spacing scale s_r so kernel bandwidth adapts smoothly across the log lattice
        spacings = torch.empty_like(rel_64)
        if n_anchors > 1:
            spacings[:-1] = rel_64[1:] - rel_64[:-1]
            spacings[-1] = spacings[-2]
        else:
            spacings[0] = self.window_s
        scales = torch.clamp(spacings.to(torch.float32) * 2.0, min=0.015, max=self.window_s)

        self.register_buffer("anchor_rel_64", rel_64, persistent=False)
        self.register_buffer("anchor_scale_f32", scales, persistent=False)

        self.anchor_mod_q = nn.Parameter(torch.randn(1, n_anchors, n_modalities, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RelativeCTRoPE(self.head_dim, min_period=0.04, max_period=10.0)

        init_g = torch.log(torch.expm1(torch.linspace(0.6, 3.2, n_heads, dtype=torch.float32)))
        self.raw_gamma = nn.Parameter(init_g.view(1, 1, n_heads, 1, 1).repeat(1, n_modalities, 1, 1, 1))
        init_alpha = torch.linspace(0.0, 0.5, n_heads, dtype=torch.float32)
        init_alpha[: max(n_heads // 2, 1)] = 0.0
        self.crowd_alpha = nn.Parameter(init_alpha.view(1, 1, n_heads, 1, 1).repeat(1, n_modalities, 1, 1, 1))

        self.null_logit = nn.Parameter(torch.full((1, n_modalities, n_heads, 1, 1), -2.5, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_modalities, n_heads, 1, self.head_dim, dtype=torch.float32))

    def forward(
        self,
        ev_ctx: Tensor,  # [B, N, D]
        rel_ev_64: Tensor,  # [B, N] float64
        rel_ev_f32: Tensor,  # [B, N] float32
        crowd_w: Tensor,  # [B, N] float32
        eff_src: Tensor,  # [B, N] int64
        causal_mask: Tensor,  # [B, N] bool
        use_timestamps: bool = True,
        use_age: bool = True,
        use_modality_id: bool = True,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor | None]:
        bsz, n_tok, _ = ev_ctx.shape
        n_r = self.n_anchors
        m_cnt = self.n_modalities
        mask_3d = causal_mask.unsqueeze(-1)

        rel_tau_64 = self.anchor_rel_64.view(1, n_r).expand(bsz, n_r)  # [B, R]
        rel_tau_f32 = rel_tau_64.to(torch.float32)

        q_base = self.anchor_mod_q.expand(bsz, n_r, m_cnt, self.d_model)
        if not use_modality_id:
            q_base = q_base.mean(dim=2, keepdim=True).expand_as(q_base)
        if not use_timestamps:
            q_base = q_base.mean(dim=1, keepdim=True).expand_as(q_base)
        q_in = self.norm_q(q_base)

        kv_in = self.norm_kv(ev_ctx).masked_fill(~mask_3d, 0.0)
        k = self.k_proj(kv_in).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).masked_fill(~mask_3d, 0.0).view(bsz, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        k_rot = self.rope.apply(k, rel_ev_f32, enabled=use_timestamps)

        rm_flat = q_in.reshape(bsz, n_r * m_cnt, self.d_model)
        q_proj = self.q_proj(rm_flat).view(bsz, n_r * m_cnt, self.n_heads, self.head_dim).transpose(1, 2)
        rel_rm_f32 = rel_tau_f32.unsqueeze(2).expand(bsz, n_r, m_cnt).reshape(bsz, n_r * m_cnt)
        q_rot = self.rope.apply(q_proj, rel_rm_f32, enabled=use_timestamps)

        scores = torch.matmul(q_rot.float(), k_rot.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.view(bsz, self.n_heads, n_r, m_cnt, n_tok).permute(0, 3, 1, 2, 4)  # [B, M, H, R, N]

        # Strict float64 anchor causality: event capture time <= anchor time + 1e-11
        dt_r_ev_64 = rel_tau_64.unsqueeze(-1) - rel_ev_64.unsqueeze(1)  # [B, R, N]
        if use_timestamps:
            anchor_causal = (dt_r_ev_64 >= -1e-11) & causal_mask.unsqueeze(1)  # [B, R, N]
        else:
            anchor_causal = causal_mask.unsqueeze(1).expand(bsz, n_r, n_tok)

        dt_r_ev_f32 = torch.clamp(dt_r_ev_64.to(torch.float32), min=0.0, max=30.0)
        if use_timestamps and use_age:
            gamma = torch.clamp(F.softplus(self.raw_gamma.float()), max=20.0)  # [1, M, H, 1, 1]
            scale_r = self.anchor_scale_f32.view(1, 1, 1, n_r, 1)
            scores = scores - gamma * (dt_r_ev_f32.unsqueeze(1).unsqueeze(2) / scale_r)

        log_w = torch.log(torch.clamp(crowd_w.float(), min=1e-4)).view(bsz, 1, 1, 1, n_tok)
        alpha = self.crowd_alpha.float()
        if not use_modality_id:
            alpha = alpha.mean(dim=1, keepdim=True).expand_as(alpha)
        scores = scores + alpha * log_w

        if use_modality_id:
            mod_ids = torch.arange(m_cnt, device=ev_ctx.device, dtype=eff_src.dtype).view(1, m_cnt, 1, 1)
            rm_valid = anchor_causal.unsqueeze(1) & (eff_src.view(bsz, 1, 1, n_tok) == mod_ids)  # [B, M, R, N]
        else:
            rm_valid = anchor_causal.unsqueeze(1).expand(bsz, m_cnt, n_r, n_tok)

        scores = scores.masked_fill(~rm_valid.unsqueeze(2), float("-inf"))
        null_logit = torch.clamp(self.null_logit.float(), -15.0, 15.0)
        if not use_modality_id:
            null_logit = null_logit.mean(dim=1, keepdim=True).expand_as(null_logit)
        null_col = null_logit.expand(bsz, m_cnt, self.n_heads, n_r, 1)
        attn_w = F.softmax(torch.cat([scores, null_col], dim=-1), dim=-1)  # [B, M, H, R, N+1]

        attn_real = attn_w[..., :n_tok]
        attn_null = attn_w[..., n_tok:]
        out_real = torch.matmul(attn_real, v.float().unsqueeze(1))
        nv = self.null_v.float()
        if not use_modality_id:
            nv = nv.mean(dim=1, keepdim=True).expand_as(nv)
        out_total = (out_real + attn_null * nv).to(ev_ctx.dtype)  # [B, M, H, R, Dh]

        z_rm = out_total.permute(0, 3, 1, 2, 4).contiguous().view(bsz, n_r, m_cnt, self.d_model)
        z_rm = self.out_proj(z_rm)

        # Exact float64 -> float32 per-anchor, per-modality staleness descriptor
        rm_valid_t = rm_valid.permute(0, 2, 1, 3)  # [B, R, M, N]
        has_rm = rm_valid_t.any(dim=-1)  # [B, R, M]
        count_rm = rm_valid_t.to(torch.float32).sum(dim=-1)
        if n_tok > 0:
            dt_rm_64 = torch.where(
                rm_valid_t,
                torch.clamp(dt_r_ev_64.unsqueeze(2), min=0.0),
                torch.full((bsz, n_r, m_cnt, n_tok), 1e9, device=ev_ctx.device, dtype=torch.float64),
            )
            min_age_rm = dt_rm_64.min(dim=-1).values.to(torch.float32)
        else:
            min_age_rm = torch.full((bsz, n_r, m_cnt), self.window_s, device=ev_ctx.device, dtype=torch.float32)
        min_age_rm = torch.where(has_rm, min_age_rm, torch.full_like(min_age_rm, self.window_s))

        age_rm = build_modality_age_descriptor(
            has_m=has_rm,
            age_s_f32=min_age_rm,
            count_m_f32=count_rm,
            window_s=self.window_s,
            use_age=(use_timestamps and use_age),
        )  # [B, R, M, 8]

        # Terminal anchor (r = R-1, at t_now) attention weights [B, 1, N] for diagnostics
        term_attn = attn_real[:, :, :, -1:, :].mean(dim=(1, 2)) if return_attn else None
        return z_rm, age_rm, rel_tau_f32, term_attn


class CausalAnchorTransformerBlock(nn.Module):
    """Causal CT-RoPE Transformer block over the chronological `R`-anchor multimodal lattice."""

    causal_tri: Tensor

    def __init__(self, d_anchor: int, n_heads: int, d_ff: int, n_anchors: int) -> None:
        super().__init__()
        if d_anchor % n_heads != 0:
            raise ValueError(f"d_anchor={d_anchor} must be divisible by n_heads={n_heads}")
        self.d_anchor = d_anchor
        self.n_heads = n_heads
        self.head_dim = d_anchor // n_heads

        tri = torch.tril(torch.ones((n_anchors, n_anchors), dtype=torch.bool))
        self.register_buffer("causal_tri", tri, persistent=False)

        self.norm1 = nn.LayerNorm(d_anchor)
        self.q_proj = nn.Linear(d_anchor, d_anchor)
        self.k_proj = nn.Linear(d_anchor, d_anchor)
        self.v_proj = nn.Linear(d_anchor, d_anchor)
        self.out_proj = nn.Linear(d_anchor, d_anchor)
        self.rope = RelativeCTRoPE(self.head_dim, min_period=0.04, max_period=10.0)

        self.norm2 = nn.LayerNorm(d_anchor)
        self.ffn = SwiGLUFFN(d_anchor, d_ff)

    def forward(self, h: Tensor, rel_tau_f32: Tensor, use_timestamps: bool = True) -> Tensor:
        bsz, n_r, _ = h.shape
        hn = self.norm1(h)
        q = self.q_proj(hn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply(q, rel_tau_f32, enabled=use_timestamps)
        k = self.rope.apply(k, rel_tau_f32, enabled=use_timestamps)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if use_timestamps:
            scores = scores.masked_fill(~self.causal_tri.view(1, 1, n_r, n_r), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_w, v.float()).to(h.dtype)
        out = out.transpose(1, 2).contiguous().view(bsz, n_r, self.d_anchor)

        h = h + self.out_proj(out)
        h = h + self.ffn(self.norm2(h))
        return h


class AnchorHorizonReadout(nn.Module):
    """Decodes predictions at `q_times` from terminal anchor `h_R(t_now)` + CT-RoPE anchor cross-attention."""

    def __init__(self, d_anchor: int, n_heads: int, d_ff: int, d_out: int, window_s: float = 0.60) -> None:
        super().__init__()
        self.d_anchor = d_anchor
        self.n_heads = n_heads
        self.head_dim = d_anchor // n_heads
        self.window_s = max(float(window_s), 0.05)

        self.horizon_proj = nn.Linear(_TIME_BASIS_DIM, d_anchor)
        self.norm_q = nn.LayerNorm(d_anchor)
        self.norm_kv = nn.LayerNorm(d_anchor)
        self.q_proj = nn.Linear(d_anchor, d_anchor)
        self.k_proj = nn.Linear(d_anchor, d_anchor)
        self.v_proj = nn.Linear(d_anchor, d_anchor)
        self.out_proj = nn.Linear(d_anchor, d_anchor)
        self.rope = RelativeCTRoPE(self.head_dim, min_period=0.04, max_period=10.0)

        self.post_block = GatedCrossModalResBlock(d_anchor, d_ff)
        self.final_norm = nn.LayerNorm(d_anchor)
        self.head = nn.Linear(d_anchor, d_out)

    def forward(
        self,
        anchors: Tensor,  # [B, R, Da]
        rel_tau_f32: Tensor,  # [B, R]
        rel_q_f32: Tensor,  # [B, Q]
        use_timestamps: bool = True,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_r, _ = anchors.shape
        n_q = rel_q_f32.shape[1]

        q_h_basis = encode_relative_lag_basis(
            torch.clamp(rel_q_f32, min=0.0),
            self.window_s,
            enabled=use_timestamps,
        )
        # Seed every query from terminal anchor h(t_now) + continuous horizon basis
        h_now = anchors[:, -1:, :].expand(bsz, n_q, self.d_anchor)
        q_seed = h_now + self.horizon_proj(q_h_basis).to(anchors.dtype)

        qn = self.norm_q(q_seed)
        kvn = self.norm_kv(anchors)
        q = self.q_proj(qn).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.rope.apply(q, rel_q_f32, enabled=use_timestamps)
        k = self.rope.apply(k, rel_tau_f32, enabled=use_timestamps)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_w = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_w, v.float()).to(anchors.dtype)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, n_q, self.d_anchor)

        u = self.post_block(q_seed + self.out_proj(ctx))
        u = self.final_norm(u)
        return self.head(u).float(), u.float()


class TAFMultiScaleAnchorModel(nn.Module):
    """Candidate 2 (`TAF-MultiScaleAnchor`): Multi-Scale Per-Modality Temporal Anchor Lattice + Transformer."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        n_anchors: int = 16,
        d_model: int = 128,
        n_heads_event: int = 4,
        n_event_layers: int = 1,
        d_ff_event: int = 256,
        d_anchor: int = 192,
        n_heads_anchor: int = 6,
        n_anchor_layers: int = 3,
        d_ff_anchor: int = 384,
        num_sources: int = 8,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = source_slices or ((0, d_in), (0, d_in), (0, d_in))
        self.n_modalities = len(self.source_slices)
        self.window_s = max(float(window_s), 0.05)
        self.n_anchors = n_anchors
        self.d_model = d_model
        self.d_anchor = d_anchor
        self.uses_geometric_prior = False
        self.ablate_mode: str | None = None

        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, self.n_modalities + 1), d_model)
        self.age_proj = nn.Linear(_TIME_BASIS_DIM, d_model)
        self.event_layers = nn.ModuleList(
            [
                EventContextLayer(d_model, n_heads_event, d_ff_event, window_s=self.window_s)
                for _ in range(n_event_layers)
            ]
        )
        self.event_norm = nn.LayerNorm(d_model)

        self.anchor_pool = AnchorModalityPool(
            n_modalities=self.n_modalities,
            n_anchors=n_anchors,
            d_model=d_model,
            n_heads=n_heads_event,
            window_s=self.window_s,
        )

        anchor_in_dim = self.n_modalities * (d_model + _AGE_FEAT_DIM)
        self.anchor_fuse_proj = nn.Linear(anchor_in_dim, d_anchor)
        self.anchor_pre_block = GatedCrossModalResBlock(d_anchor, d_ff_anchor)
        self.anchor_blocks = nn.ModuleList(
            [
                CausalAnchorTransformerBlock(d_anchor, n_heads_anchor, d_ff_anchor, n_anchors=n_anchors)
                for _ in range(n_anchor_layers)
            ]
        )
        self.readout = AnchorHorizonReadout(
            d_anchor=d_anchor,
            n_heads=n_heads_anchor,
            d_ff=d_ff_anchor,
            d_out=d_out,
            window_s=self.window_s,
        )

    def _run_anchor_trunk(
        self,
        z_rm: Tensor,
        age_rm: Tensor,
        rel_tau_f32: Tensor,
        rel_q_f32: Tensor,
        use_timestamps: bool,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_r, _, _ = z_rm.shape
        flat_z = z_rm.reshape(bsz, n_r, self.n_modalities * self.d_model)
        flat_a = age_rm.reshape(bsz, n_r, self.n_modalities * _AGE_FEAT_DIM)
        h = self.anchor_fuse_proj(torch.cat([flat_z, flat_a.to(flat_z.dtype)], dim=-1))
        h = self.anchor_pre_block(h)
        for blk in self.anchor_blocks:
            h = blk(h, rel_tau_f32, use_timestamps=use_timestamps)
        return self.readout(h, rel_tau_f32, rel_q_f32, use_timestamps=use_timestamps)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor | None,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
        arrival_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        del weights
        mode = self.ablate_mode
        use_timestamps = mode != "no_timestamps"
        use_age = mode not in ("no_timestamps", "no_age")
        use_modality_id = mode != "no_modality_id"
        no_cross_modal = mode == "no_cross_modal"

        bsz, n_q = q_times.shape
        (
            causal_mask,
            has_obs,
            rel_ev_64,
            rel_ev_f32,
            rel_q_f32,
            safe_vals,
            safe_srcs,
        ) = sanitize_causal_inputs(times, vals, source_ids, valid_mask, q_times, arrival_times)

        if safe_vals.shape[1] == 0 or not bool(has_obs.any().item()):
            zero_anchor = self.readout.head.weight.sum() * 0.0
            z_pred = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32) + zero_anchor
            z_lat = torch.zeros((bsz, n_q, self.d_anchor), device=vals.device, dtype=torch.float32) + zero_anchor
            aux_empty: dict[str, Any] = {}
            if return_attn:
                aux_empty["attn_weights"] = torch.zeros(
                    (bsz, 1, safe_vals.shape[1]), device=vals.device, dtype=torch.float32
                )
            return z_pred, z_lat, aux_empty

        eff_src = safe_srcs.clamp(min=0, max=self.src_emb.num_embeddings - 1)
        crowd_w = compute_symmetric_crowding_weights(
            rel_t_f32=rel_ev_f32,
            eff_src=eff_src,
            causal_mask=causal_mask,
            sigma_s=0.025,
            use_modality_partition=use_modality_id,
            use_timestamps=use_timestamps,
        )

        mask_3d = causal_mask.unsqueeze(-1)
        ev_age_basis = encode_relative_lag_basis(-rel_ev_f32, self.window_s, enabled=use_age)
        x = self.val_proj(safe_vals) + self.age_proj(ev_age_basis).to(safe_vals.dtype)
        if use_modality_id:
            x = x + self.src_emb(eff_src)
        x = x.masked_fill(~mask_3d, 0.0)

        for layer in self.event_layers:
            x = layer(
                x,
                rel_t_f32=rel_ev_f32,
                crowd_w=crowd_w,
                eff_src=eff_src,
                causal_mask=causal_mask,
                use_timestamps=use_timestamps,
                intra_modal_only=no_cross_modal,
            )
        x = self.event_norm(x).masked_fill(~mask_3d, 0.0)

        z_rm, age_rm, rel_tau_f32, term_attn = self.anchor_pool(
            ev_ctx=x,
            rel_ev_64=rel_ev_64,
            rel_ev_f32=rel_ev_f32,
            crowd_w=crowd_w,
            eff_src=eff_src,
            causal_mask=causal_mask,
            use_timestamps=use_timestamps,
            use_age=use_age,
            use_modality_id=use_modality_id,
            return_attn=return_attn,
        )

        if not no_cross_modal:
            pred, h_q = self._run_anchor_trunk(z_rm, age_rm, rel_tau_f32, rel_q_f32, use_timestamps=use_timestamps)
        else:
            p_acc = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32)
            h_acc = torch.zeros((bsz, n_q, self.d_anchor), device=vals.device, dtype=torch.float32)
            for m in range(self.n_modalities):
                zm_iso = torch.zeros_like(z_rm)
                am_iso = torch.zeros_like(age_rm)
                zm_iso[:, :, m, :] = z_rm[:, :, m, :]
                am_iso[:, :, m, :] = age_rm[:, :, m, :]
                pm, hm = self._run_anchor_trunk(zm_iso, am_iso, rel_tau_f32, rel_q_f32, use_timestamps=use_timestamps)
                p_acc = p_acc + pm
                h_acc = h_acc + hm
            denom = float(max(self.n_modalities, 1))
            pred = p_acc / denom
            h_q = h_acc / denom

        obs_row = has_obs.view(bsz, 1, 1)
        pred = torch.where(obs_row, pred, torch.zeros_like(pred))
        h_q = torch.where(obs_row, h_q, torch.zeros_like(h_q))

        aux: dict[str, Any] = {
            "anchor_rel_times_s": rel_tau_f32[0].detach(),
        }
        if return_attn and term_attn is not None:
            aux["attn_weights"] = torch.where(
                has_obs.view(bsz, 1, 1),
                term_attn.float(),
                torch.zeros_like(term_attn.float()),
            )
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Scale Presets & Candidate Factory (`2M`, `8M`, `32M`)
# ---------------------------------------------------------------------------

_QUERY_CROSS_MODAL_SCALES: dict[str, dict[str, int]] = {
    "2M": {
        "d_model": 160,
        "n_heads": 5,
        "n_event_layers": 2,
        "d_ff_event": 320,
        "d_fusion": 256,
        "n_fusion_layers": 4,
        "d_ff_fusion": 384,
    },
    "8M": {
        "d_model": 288,
        "n_heads": 6,
        "n_event_layers": 3,
        "d_ff_event": 576,
        "d_fusion": 448,
        "n_fusion_layers": 5,
        "d_ff_fusion": 680,
    },
    "32M": {
        "d_model": 512,
        "n_heads": 8,
        "n_event_layers": 4,
        "d_ff_event": 1024,
        "d_fusion": 832,
        "n_fusion_layers": 6,
        "d_ff_fusion": 1248,
    },
}

_MULTISCALE_ANCHOR_SCALES: dict[str, dict[str, int]] = {
    "2M": {
        "n_anchors": 16,
        "d_model": 128,
        "n_heads_event": 4,
        "n_event_layers": 1,
        "d_ff_event": 256,
        "d_anchor": 192,
        "n_heads_anchor": 6,
        "n_anchor_layers": 3,
        "d_ff_anchor": 370,
    },
    "8M": {
        "n_anchors": 20,
        "d_model": 224,
        "n_heads_event": 7,
        "n_event_layers": 2,
        "d_ff_event": 448,
        "d_anchor": 352,
        "n_heads_anchor": 8,
        "n_anchor_layers": 4,
        "d_ff_anchor": 632,
    },
    "32M": {
        "n_anchors": 24,
        "d_model": 384,
        "n_heads_event": 8,
        "n_event_layers": 3,
        "d_ff_event": 768,
        "d_anchor": 600,
        "n_heads_anchor": 10,
        "n_anchor_layers": 6,
        "d_ff_anchor": 1120,
    },
}


def build_candidate(
    name: str,
    d_in: int = 30,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
    window_s: float = 0.60,
    scale: str = "2M",
) -> nn.Module:
    """Build an Agent A Temporal Anchor Fusion candidate at `scale in ("2M", "8M", "32M")`."""
    if name not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown Agent A candidate '{name}'. Expected one of {tuple(CANDIDATE_SPECS)}.")
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale '{scale}'. Expected one of ('2M', '8M', '32M').")

    eff_slices = source_slices or ((0, d_in), (0, d_in), (0, d_in))
    if any(lo < 0 or hi > d_in or lo >= hi for lo, hi in eff_slices):
        eff_slices = tuple((0, d_in) for _ in range(len(eff_slices)))

    if name == "TAF-QueryCrossModal":
        cfg = _QUERY_CROSS_MODAL_SCALES[scale]
        return TAFQueryCrossModalModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=eff_slices,
            window_s=window_s,
            **cfg,
        )

    cfg = _MULTISCALE_ANCHOR_SCALES[scale]
    return TAFMultiScaleAnchorModel(
        d_in=d_in,
        d_out=d_out,
        source_slices=eff_slices,
        window_s=window_s,
        **cfg,
    )


__all__ = [
    "CANDIDATE_SPECS",
    "TAFMultiScaleAnchorModel",
    "TAFQueryCrossModalModel",
    "build_candidate",
]
