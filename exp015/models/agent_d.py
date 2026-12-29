"""Agent D: Multi-Rate Hierarchical Networks for Open-Gen Exp015.

Explores native asynchronous multi-rate sensorimotor architectures where each sensor modality
(`PROPRIO`, `VISION`, `WRIST`) updates at its own native rate/timescale without forced
single-grid Zero-Order Hold (ZOH) smearing and without hardcoded geometric coordinate priors:

  1. `MRH-FastSlowCascade`:
     Separates high-rate local-frame kinematics/contact (`PROPRIO` + `WRIST` on a 32-tick fast
     stream) from sparse/delayed world-frame observations (`VISION` on an 8-tick slow stream),
     coupled through bidirectional causal cross-rate attention + FiLM stages and a retrospective
     latent lag-displacement readout (`h_fast(t_now) - h_fast(t_last_vis)`) explicitly conditioned
     on `dt_fast_minus_slow`.

  2. `MRH-HarmonicClockwork`:
     Encodes each modality first at its own un-quantized irregular event timestamps via per-modality
     causal continuous-time RoPE self-attention, then fuses all modalities across a 3-band `1:2:4`
     Harmonic Clockwork Tick Cascade (`66.7 Hz / 33.3 Hz / 16.7 Hz` for `W=0.60s`) with bidirectional
     inter-band clockwork conditioning and pairwise cross-modality time-lag query readout.

All timestamp comparisons and relative offsets (`t - t_now`) are computed in `torch.float64` first,
and all trigonometric / exponential / softmax time kernels execute in `torch.float32` (with AMP
autocast disabled on time-sensitive kernels) while GEMMs remain `bfloat16`-compatible on A100.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

DEFAULT_SOURCE_SLICES: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30))

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "MRH-FastSlowCascade": {
        "agent": "Agent_D",
        "family": "Multi_Rate_Hierarchical",
        "description": (
            "Fast-Slow Hierarchical Dual-Stream Network (32-tick fast Proprio/Wrist kinematic-contact "
            "stream + 8-tick slow Vision scene stream) with bidirectional causal cross-rate coupling "
            "and retrospective latent lag-displacement readout conditioned on dt_fast_minus_slow."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "scales": ("2M", "8M", "32M"),
        "ablation_switches": ("no_timestamps", "no_age", "no_cross_modal", "no_modality_id"),
    },
    "MRH-HarmonicClockwork": {
        "agent": "Agent_D",
        "family": "Multi_Rate_Hierarchical",
        "description": (
            "Per-modality native continuous-time event encoders fused through a 3-band 1:2:4 Harmonic "
            "Clockwork Tick Cascade (66.7 / 33.3 / 16.7 Hz) with causal inter-band conditioning and "
            "pairwise cross-modality time-lag query readout."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "scales": ("2M", "8M", "32M"),
        "ablation_switches": ("no_timestamps", "no_age", "no_cross_modal", "no_modality_id"),
    },
}


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@contextlib.contextmanager
def _fp32_time_ctx(device: torch.device):
    """Disable AMP autocast locally so continuous-time phases, decays, and softmax stay FP32."""
    if device.type in ("cuda", "cpu"):
        with torch.amp.autocast(device_type=device.type, enabled=False):
            yield
    else:
        yield


class RelativeCTRoPE(nn.Module):
    """Continuous-Time Rotary Position Embedding evaluated strictly on relative times (t - t_now)."""

    omega: Tensor

    def __init__(self, head_dim: int, min_period: float = 0.010, max_period: float = 12.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RelativeCTRoPE requires even head_dim, got {head_dim}")
        half = head_dim // 2
        exps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
        periods = min_period * ((max_period / min_period) ** exps)
        omega = (2.0 * math.pi / periods).to(torch.float32)
        self.register_buffer("omega", omega, persistent=False)

    def apply(self, x: Tensor, rel_times_f32: Tensor) -> Tensor:
        """Rotate x [B, H, N, Dh] by relative timestamp rel_times_f32 [B, N] in FP32."""
        orig_dtype = x.dtype
        with _fp32_time_ctx(x.device):
            t = rel_times_f32.to(torch.float32)
            angles = t.unsqueeze(-1) * self.omega.view(1, 1, -1)  # [B, N, Dh/2]
            cos = torch.cos(angles).unsqueeze(1)
            sin = torch.sin(angles).unsqueeze(1)
            xf = x.to(torch.float32)
            half = xf.shape[-1] // 2
            x1, x2 = xf[..., :half], xf[..., half:]
            out1 = x1 * cos - x2 * sin
            out2 = x1 * sin + x2 * cos
            return torch.cat([out1, out2], dim=-1).to(orig_dtype)


class ContinuousTimeFourierMLP(nn.Module):
    """Shift-invariant multi-frequency sinusoidal + signed log-time encoder for ages and lags."""

    freqs: Tensor

    def __init__(
        self,
        in_time_dim: int,
        in_extra_dim: int,
        d_hidden: int,
        d_out: int,
        n_freqs: int = 6,
    ) -> None:
        super().__init__()
        self.in_time_dim = in_time_dim
        self.in_extra_dim = in_extra_dim
        self.n_freqs = n_freqs
        periods = torch.logspace(math.log10(0.008), math.log10(4.0), n_freqs, dtype=torch.float32)
        self.register_buffer("freqs", (2.0 * math.pi) / periods, persistent=False)
        feat_dim = in_time_dim * (2 * n_freqs + 2) + in_extra_dim
        self.net = nn.Sequential(
            nn.Linear(feat_dim, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, dt_f32: Tensor, extra: Tensor | None = None, target_dtype: torch.dtype | None = None) -> Tensor:
        with _fp32_time_ctx(dt_f32.device):
            dt = torch.clamp(dt_f32.to(torch.float32), min=-20.0, max=20.0)
            ang = dt.unsqueeze(-1) * self.freqs.view(*([1] * dt.ndim), -1)  # [..., T, F]
            sin_f = torch.sin(ang).flatten(start_dim=-2)
            cos_f = torch.cos(ang).flatten(start_dim=-2)
            signed_log = torch.sign(dt) * torch.log1p(dt.abs() / 0.02)
            clamped_lin = torch.clamp(dt, min=-2.0, max=2.0)
            parts = [sin_f, cos_f, signed_log, clamped_lin]
            if extra is not None:
                parts.append(extra.to(torch.float32))
            feat = torch.cat(parts, dim=-1)
        if target_dtype is not None:
            feat = feat.to(target_dtype)
        return self.net(feat)


class NullSafeTimeAttention(nn.Module):
    """Multi-head CT-RoPE self/cross attention with per-head causal decay and invariant null KV fallback.

    Appends a learnable translation- and permutation-invariant null key/value slot so rows with zero
    valid keys never produce NaNs in softmax and padded/masked keys contribute exact 0.0 weight.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        window_s: float = 0.60,
        use_decay_bias: bool = True,
        use_measure_bias: bool = False,
        decay_range: tuple[float, float] = (0.35, 4.0),
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_s = max(window_s, 1e-3)
        self.use_decay_bias = use_decay_bias
        self.use_measure_bias = use_measure_bias

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.rope = RelativeCTRoPE(self.head_dim)
        if use_decay_bias:
            rates = torch.linspace(decay_range[0], decay_range[1], n_heads, dtype=torch.float32)
            init_raw = torch.log(torch.expm1(rates).clamp(min=1e-4))
            self.raw_decay = nn.Parameter(init_raw.view(1, n_heads, 1, 1))
        if use_measure_bias:
            self.measure_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.5, dtype=torch.float32))

        self.null_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), -2.0, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim, dtype=torch.float32))

    def forward(
        self,
        q_in: Tensor,  # [B, R, D]
        q_rel_f32: Tensor,  # [B, R]
        kv_in: Tensor,  # [B, N, D]
        kv_rel_f32: Tensor,  # [B, N]
        allowed_mask: Tensor,  # [B, R, N] bool
        kv_weights_f32: Tensor | None = None,  # [B, N]
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz, n_r, _ = q_in.shape
        n_k = kv_in.shape[1]
        if n_k == 0:
            with _fp32_time_ctx(q_in.device):
                nv = self.null_v.to(torch.float32).expand(bsz, self.n_heads, n_r, self.head_dim)
            out0 = nv.transpose(1, 2).contiguous().view(bsz, n_r, self.d_model).to(q_in.dtype)
            empty_attn = (
                torch.zeros((bsz, n_r, 0), device=q_in.device, dtype=torch.float32) if return_attn else None
            )
            return self.out_proj(out0), empty_attn

        qn = self.norm_q(q_in)
        kvn = self.norm_kv(kv_in)
        q = self.q_proj(qn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        q_rot = self.rope.apply(q, q_rel_f32)
        k_rot = self.rope.apply(k, kv_rel_f32)

        with _fp32_time_ctx(q_in.device):
            scores = torch.matmul(
                q_rot.to(torch.float32), k_rot.to(torch.float32).transpose(-2, -1)
            ) / math.sqrt(self.head_dim)

            if self.use_decay_bias:
                dt_rel = q_rel_f32.to(torch.float32).unsqueeze(-1) - kv_rel_f32.to(torch.float32).unsqueeze(1)
                gamma = F.softplus(self.raw_decay.to(torch.float32))
                scores = scores - gamma * (torch.clamp(dt_rel, min=0.0) / self.window_s).unsqueeze(1)

            if self.use_measure_bias and kv_weights_f32 is not None:
                log_w = torch.log(torch.clamp(kv_weights_f32.to(torch.float32), min=1e-4)).view(bsz, 1, 1, n_k)
                scores = scores + self.measure_alpha.to(torch.float32) * log_w

            scores = scores.masked_fill(~allowed_mask.unsqueeze(1), float("-inf"))
            null_col = self.null_logit.to(torch.float32).expand(bsz, self.n_heads, n_r, 1)
            scores_ext = torch.cat([scores, null_col], dim=-1)  # [B, H, R, N+1]
            attn_ext = F.softmax(scores_ext, dim=-1)

            null_v_col = self.null_v.to(torch.float32).expand(bsz, self.n_heads, 1, self.head_dim)
            v_ext = torch.cat([v.to(torch.float32), null_v_col], dim=2)  # [B, H, N+1, Dh]
            ctx = torch.matmul(attn_ext, v_ext)
            attn_keys = attn_ext[..., :n_k].mean(dim=1) if return_attn else None

        out = ctx.transpose(1, 2).contiguous().view(bsz, n_r, self.d_model).to(q_in.dtype)
        return self.out_proj(out), attn_keys


class CausalTickTransformerBlock(nn.Module):
    """Causal continuous-time self-attention + Pre-LN FFN block on relative tick coordinates."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, window_s: float = 0.60) -> None:
        super().__init__()
        self.attn = NullSafeTimeAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_s=window_s,
            use_decay_bias=True,
            use_measure_bias=False,
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: Tensor, tick_rel_f32: Tensor, causal_mask: Tensor) -> Tensor:
        h, _ = self.attn(x, tick_rel_f32, x, tick_rel_f32, causal_mask, return_attn=False)
        x = x + h
        x = x + self.ff(self.norm_ff(x))
        return x


def _sanitize_causal_inputs(
    times: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    weights: Tensor,
    valid_mask: Tensor,
    q_times: Tensor,
    arrival_times: Tensor | None,
    ablate_mode: str | None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Enforce float64 causality (t_cap <= t_now and t_arr <= t_now) and sanitize invalid slots."""
    t_now64 = q_times[:, 0:1].to(torch.float64)  # [B, 1]
    t64 = times.to(torch.float64)
    eff_valid = valid_mask.bool() & (t64 <= t_now64 + 1e-11)
    if arrival_times is not None:
        arr64 = arrival_times.to(torch.float64)
        eff_valid = eff_valid & (arr64 <= t_now64 + 1e-11)

    vals_clean = torch.where(eff_valid.unsqueeze(-1), vals, torch.zeros_like(vals))
    src_clean = torch.where(eff_valid, source_ids.long(), torch.zeros_like(source_ids.long()))

    if ablate_mode == "no_timestamps":
        rel_t64 = torch.zeros_like(t64)
        rel_q64 = torch.zeros_like(q_times.to(torch.float64))
        w_clean = torch.ones_like(t64, dtype=torch.float32)
    else:
        rel_t64 = torch.where(eff_valid, t64 - t_now64, torch.zeros_like(t64))
        rel_q64 = q_times.to(torch.float64) - t_now64
        w_f32 = weights.to(torch.float32)
        w_clean = torch.where(eff_valid, torch.clamp(w_f32, min=1e-4, max=1e4), torch.ones_like(w_f32))

    return eff_valid, vals_clean, src_clean, w_clean, rel_t64, rel_q64, t_now64


def _compute_exact_modality_tick_stats(
    vals_m: Tensor,  # [B, N, d_m]
    rel_t64: Tensor,  # [B, N] float64
    mask_m: Tensor,  # [B, N] bool
    tick_rel64: Tensor,  # [B, R] float64
    zero_age: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute float64 causal mask, presence flag, exact staleness, and tie-averaged boundary reading."""
    bsz, n_k, d_m = vals_m.shape
    n_r = tick_rel64.shape[1]
    if n_k == 0:
        m_causal = torch.zeros((bsz, n_r, 0), device=vals_m.device, dtype=torch.bool)
        has_m = torch.zeros((bsz, n_r), device=vals_m.device, dtype=torch.bool)
        age_f32 = torch.zeros((bsz, n_r), device=vals_m.device, dtype=torch.float32)
        v_last = torch.zeros((bsz, n_r, d_m), device=vals_m.device, dtype=vals_m.dtype)
        t_last_now64 = torch.zeros((bsz,), device=vals_m.device, dtype=torch.float64)
        return m_causal, has_m, age_f32, v_last, t_last_now64

    m_causal = mask_m.unsqueeze(1) & (rel_t64.unsqueeze(1) <= tick_rel64.unsqueeze(2) + 1e-12)  # [B, R, N]
    has_m = m_causal.any(dim=-1)  # [B, R]

    neg_sentinel = torch.full((bsz, n_r, n_k), -1e18, device=vals_m.device, dtype=torch.float64)
    t_masked = torch.where(m_causal, rel_t64.unsqueeze(1).expand(bsz, n_r, n_k), neg_sentinel)
    t_max64 = t_masked.amax(dim=-1)  # [B, R]
    t_last64 = torch.where(has_m, t_max64, tick_rel64)

    # Exact permutation-invariant average across simultaneous max-timestamp readings (10 ps tie band)
    is_latest = m_causal & (rel_t64.unsqueeze(1) >= t_last64.unsqueeze(-1) - 1e-11)
    with _fp32_time_ctx(vals_m.device):
        cnt = is_latest.sum(dim=-1, keepdim=True).clamp(min=1).to(torch.float32)
        v_sum = torch.bmm(is_latest.to(torch.float32), vals_m.to(torch.float32))
        v_last = (v_sum / cnt).to(vals_m.dtype)

    if zero_age:
        age_f32 = torch.zeros((bsz, n_r), device=vals_m.device, dtype=torch.float32)
    else:
        age_f32 = torch.clamp((tick_rel64 - t_last64).to(torch.float32), min=0.0, max=20.0)

    t_last_now64 = t_last64[:, -1]  # [B] at tick_rel64[:, -1] == 0.0 (t_now)
    return m_causal, has_m, age_f32, v_last, t_last_now64


class PerModalityCausalTickAggregator(nn.Module):
    """Aggregates irregular events of a single modality onto a native-rate tick grid without ZOH smearing."""

    def __init__(
        self,
        d_mod_in: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_s: float = 0.60,
        decay_range: tuple[float, float] = (0.35, 4.0),
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.event_mlp = nn.Sequential(
            nn.Linear(d_mod_in, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.boundary_proj = nn.Linear(d_mod_in, d_model)
        self.age_enc = ContinuousTimeFourierMLP(
            in_time_dim=1,
            in_extra_dim=1,
            d_hidden=max(d_model // 2, 32),
            d_out=d_model,
        )
        self.missing_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cross_attn = NullSafeTimeAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_s=window_s,
            use_decay_bias=True,
            use_measure_bias=True,
            decay_range=decay_range,
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        vals_m: Tensor,  # [B, N, d_m]
        rel_t64: Tensor,  # [B, N] float64
        w_clean: Tensor,  # [B, N] float32
        mask_m: Tensor,  # [B, N] bool
        tick_rel64: Tensor,  # [B, R] float64
        zero_age: bool = False,
        return_last_attn: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        bsz = vals_m.shape[0]
        n_r = tick_rel64.shape[1]
        m_causal, has_m, age_f32, v_last, t_last_now64 = _compute_exact_modality_tick_stats(
            vals_m, rel_t64, mask_m, tick_rel64, zero_age=zero_age
        )

        has_f = has_m.unsqueeze(-1).to(torch.float32)  # [B, R, 1]
        age_emb = self.age_enc(age_f32.unsqueeze(-1), extra=has_f, target_dtype=vals_m.dtype)
        present_seed = self.boundary_proj(v_last) + age_emb
        miss_seed = self.missing_token.to(vals_m.dtype).expand(bsz, n_r, -1) + age_emb
        q_seed = torch.where(has_m.unsqueeze(-1), present_seed, miss_seed)

        kv = self.event_mlp(vals_m)
        kv = torch.where(mask_m.unsqueeze(-1), kv, torch.zeros_like(kv))

        tick_rel_f32 = tick_rel64.to(torch.float32)
        rel_t_f32 = rel_t64.to(torch.float32)
        delta_ctx, attn_w = self.cross_attn(
            q_in=q_seed,
            q_rel_f32=tick_rel_f32,
            kv_in=kv,
            kv_rel_f32=rel_t_f32,
            allowed_mask=m_causal,
            kv_weights_f32=w_clean,
            return_attn=return_last_attn,
        )
        z = q_seed + delta_ctx
        z = z + self.ff(self.norm_ff(z))
        last_attn = attn_w[:, -1, :] if attn_w is not None else None  # [B, N]
        return z, age_f32, has_m, t_last_now64, last_attn


class FastSlowHierarchicalStage(nn.Module):
    """Bidirectional causal cross-rate interaction block coupling Fast (32-tick) and Slow (8-tick) streams."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, window_s: float = 0.60) -> None:
        super().__init__()
        self.fast_self = CausalTickTransformerBlock(d_model, n_heads, d_ff, window_s=window_s)
        self.slow_self = CausalTickTransformerBlock(d_model, n_heads, d_ff, window_s=window_s)

        # Bottom-Up (Fast -> Slow): kinematic & contact motion summary into slow visual belief
        self.f2s_attn = NullSafeTimeAttention(
            d_model, n_heads, window_s=window_s, use_decay_bias=True, decay_range=(0.25, 2.5)
        )
        self.f2s_gate = nn.Parameter(torch.full((1, 1, d_model), 0.5, dtype=torch.float32))

        # Top-Down (Slow -> Fast): scene/target context + multiplicative FiLM conditioning on fast kinematics
        self.s2f_attn = NullSafeTimeAttention(
            d_model, n_heads, window_s=window_s, use_decay_bias=True, decay_range=(0.15, 1.8)
        )
        self.film_norm = nn.LayerNorm(d_model)
        self.film_proj = nn.Linear(d_model, d_model * 2)
        self.cross_ff_norm = nn.LayerNorm(d_model)
        self.cross_ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        h_fast: Tensor,  # [B, R_f, D]
        fast_rel_f32: Tensor,  # [B, R_f]
        fast_self_mask: Tensor,  # [B, R_f, R_f]
        h_slow: Tensor,  # [B, R_s, D]
        slow_rel_f32: Tensor,  # [B, R_s]
        slow_self_mask: Tensor,  # [B, R_s, R_s]
        f2s_mask: Tensor,  # [B, R_s, R_f]
        s2f_mask: Tensor,  # [B, R_f, R_s]
        enable_cross_rate: bool = True,
    ) -> tuple[Tensor, Tensor]:
        h_fast = self.fast_self(h_fast, fast_rel_f32, fast_self_mask)
        h_slow = self.slow_self(h_slow, slow_rel_f32, slow_self_mask)

        if enable_cross_rate:
            bu_delta, _ = self.f2s_attn(h_slow, slow_rel_f32, h_fast, fast_rel_f32, f2s_mask)
            h_slow = h_slow + self.f2s_gate.to(h_slow.dtype) * bu_delta

            td_ctx, _ = self.s2f_attn(h_fast, fast_rel_f32, h_slow, slow_rel_f32, s2f_mask)
            gamma, beta = self.film_proj(td_ctx).chunk(2, dim=-1)
            gamma = torch.tanh(gamma)
            h_fast = h_fast + td_ctx + gamma * self.film_norm(h_fast) + beta
            h_fast = h_fast + self.cross_ff(self.cross_ff_norm(h_fast))

        return h_fast, h_slow


class MRHFastSlowCascadeModel(nn.Module):
    """Candidate 1 (`MRH-FastSlowCascade`): Fast-Slow Dual-Stream Hierarchy + Retrospective Lag Readout."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = DEFAULT_SOURCE_SLICES,
        window_s: float = 0.60,
        d_model: int = 132,
        n_heads: int = 6,
        n_stages: int = 2,
        d_ff: int = 288,
        d_agg_ff: int = 240,
        r_fast: int = 32,
        r_slow: int = 8,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = tuple(source_slices)
        self.n_sources = len(self.source_slices)
        self.window_s = max(window_s, 1e-3)
        self.d_model = d_model
        self.n_heads = n_heads
        self.r_fast = r_fast
        self.r_slow = r_slow
        self.ablate_mode: str | None = None

        self.slow_idx = 1 if self.n_sources >= 2 else 0
        self.fast_indices = tuple(m for m in range(self.n_sources) if m != self.slow_idx) or (0,)

        # Dedicated per-modality continuous-time tick aggregators
        self.fast_aggs = nn.ModuleList(
            [
                PerModalityCausalTickAggregator(
                    d_mod_in=self.source_slices[m][1] - self.source_slices[m][0],
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_agg_ff,
                    window_s=self.window_s,
                    decay_range=(0.5, 5.0),
                )
                for m in self.fast_indices
            ]
        )
        slow_lo, slow_hi = self.source_slices[self.slow_idx]
        self.slow_agg = PerModalityCausalTickAggregator(
            d_mod_in=slow_hi - slow_lo,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_agg_ff,
            window_s=self.window_s,
            decay_range=(0.12, 1.8),
        )

        # Layer-0 fast stream fusion: additive single-sensor streams + gated cross-fast interaction MLP
        self.fast_uni_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in self.fast_indices])
        n_f = len(self.fast_indices)
        self.fast_pair_lag_enc = ContinuousTimeFourierMLP(
            in_time_dim=max(n_f - 1, 1),
            in_extra_dim=n_f,
            d_hidden=max(d_model // 2, 32),
            d_out=d_model,
        )
        self.fast_cross_mlp = nn.Sequential(
            nn.LayerNorm(d_model * (n_f + 1)),
            nn.Linear(d_model * (n_f + 1), d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

        # Hierarchical bidirectional cross-rate stages
        self.stages = nn.ModuleList(
            [FastSlowHierarchicalStage(d_model, n_heads, d_ff, window_s=self.window_s) for _ in range(n_stages)]
        )
        self.norm_fast_out = nn.LayerNorm(d_model)
        self.norm_slow_out = nn.LayerNorm(d_model)

        # Retrospective latent state probe at t_last_vis along the fast trajectory
        self.retro_q_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.retro_attn = NullSafeTimeAttention(
            d_model, n_heads, window_s=self.window_s, use_decay_bias=True, decay_range=(0.5, 6.0)
        )

        # Query horizon evolution & cross-rate lag-conditioned readout
        self.fast_q_attn = NullSafeTimeAttention(
            d_model, n_heads, window_s=self.window_s, use_decay_bias=True, decay_range=(0.4, 4.5)
        )
        self.slow_q_attn = NullSafeTimeAttention(
            d_model, n_heads, window_s=self.window_s, use_decay_bias=True, decay_range=(0.15, 2.0)
        )
        self.fast_decay_proj = nn.Linear(d_model, d_model)
        self.slow_decay_proj = nn.Linear(d_model, d_model)

        # Lag encoder takes [dt_fast_minus_slow(1), per_mod_query_ages(M), rel_q(1)] + has_mod_now(M)
        self.readout_lag_enc = ContinuousTimeFourierMLP(
            in_time_dim=self.n_sources + 2,
            in_extra_dim=self.n_sources,
            d_hidden=d_model,
            d_out=d_model,
        )

        # Additive per-stream readout paths + nonlinear cross-rate fusion MLP
        self.uni_fast_readout = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.uni_slow_readout = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cross_readout_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _evolve_stream_to_queries(
        self,
        h_stream: Tensor,  # [B, R, D]
        tick_rel_f32: Tensor,  # [B, R]
        rel_q_f32: Tensor,  # [B, Q]
        decay_proj: nn.Linear,
        q_attn: NullSafeTimeAttention,
    ) -> Tensor:
        bsz, n_q = rel_q_f32.shape
        n_r = h_stream.shape[1]
        h_now = h_stream[:, -1:, :].expand(bsz, n_q, -1)  # [B, Q, D]
        with _fp32_time_ctx(h_stream.device):
            dt_q = torch.clamp(rel_q_f32.to(torch.float32), min=0.0, max=20.0).unsqueeze(-1)
            rate = F.softplus(decay_proj(h_now).to(torch.float32)) + 1e-3
            h_decayed = (h_now.to(torch.float32) * torch.exp(-dt_q * rate)).to(h_stream.dtype)

        all_ticks_mask = torch.ones((bsz, n_q, n_r), device=h_stream.device, dtype=torch.bool)
        ctx_q, _ = q_attn(h_decayed, rel_q_f32, h_stream, tick_rel_f32, all_ticks_mask)
        return h_decayed + ctx_q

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
        bsz, n_k = times.shape
        n_q = q_times.shape[1]
        mode = self.ablate_mode
        zero_age = mode in ("no_age", "no_timestamps")
        enable_cross = mode != "no_cross_modal"

        if n_k == 0:
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=vals.dtype)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=vals.dtype)
            aux0: dict[str, Any] = {}
            if return_attn:
                aux0["attn_weights"] = torch.zeros((bsz, n_q, 0), device=vals.device, dtype=torch.float32)
            return zp, zh, aux0

        eff_valid, vals_clean, src_clean, w_clean, rel_t64, rel_q64, _ = _sanitize_causal_inputs(
            times, vals, source_ids, weights, valid_mask, q_times, arrival_times, mode
        )
        has_any_obs = eff_valid.any(dim=1)
        if not bool(has_any_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=vals.dtype)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=vals.dtype)
            aux_e: dict[str, Any] = {}
            if return_attn:
                aux_e["attn_weights"] = torch.zeros((bsz, n_q, n_k), device=vals.device, dtype=torch.float32)
            return zp, zh, aux_e

        # Construct shift-invariant relative tick grids on [-window_s, 0.0] in float64
        fast_offsets64 = torch.linspace(-self.window_s, 0.0, self.r_fast, device=vals.device, dtype=torch.float64)
        slow_offsets64 = torch.linspace(-self.window_s, 0.0, self.r_slow, device=vals.device, dtype=torch.float64)
        fast_rel64 = fast_offsets64.unsqueeze(0).expand(bsz, -1)  # [B, R_f]
        slow_rel64 = slow_offsets64.unsqueeze(0).expand(bsz, -1)  # [B, R_s]
        fast_rel_f32 = fast_rel64.to(torch.float32)
        slow_rel_f32 = slow_rel64.to(torch.float32)
        rel_q_f32 = rel_q64.to(torch.float32)

        # Causal tick masks in float64
        fast_self_mask = fast_rel64.unsqueeze(1) <= fast_rel64.unsqueeze(2) + 1e-12
        slow_self_mask = slow_rel64.unsqueeze(1) <= slow_rel64.unsqueeze(2) + 1e-12
        f2s_mask = fast_rel64.unsqueeze(1) <= slow_rel64.unsqueeze(2) + 1e-12  # [B, R_s, R_f]
        s2f_mask = slow_rel64.unsqueeze(1) <= fast_rel64.unsqueeze(2) + 1e-12  # [B, R_f, R_s]

        # Per-modality masks & latest timestamps
        t_last_by_mod64: dict[int, Tensor] = {}
        has_now_by_mod: dict[int, Tensor] = {}
        attn_accum = torch.zeros((bsz, n_k), device=vals.device, dtype=torch.float32) if return_attn else None

        fast_z_list: list[Tensor] = []
        fast_age_list: list[Tensor] = []
        fast_has_list: list[Tensor] = []
        for idx_f, m in enumerate(self.fast_indices):
            lo, hi = self.source_slices[m]
            vals_m = vals_clean[:, :, lo:hi]
            mask_m = eff_valid if mode == "no_modality_id" else (eff_valid & (src_clean == m))
            z_m, age_m, has_m, t_last_m64, last_attn_m = self.fast_aggs[idx_f](
                vals_m,
                rel_t64,
                w_clean,
                mask_m,
                fast_rel64,
                zero_age=zero_age,
                return_last_attn=return_attn,
            )
            fast_z_list.append(z_m)
            fast_age_list.append(age_m)
            fast_has_list.append(has_m)
            t_last_by_mod64[m] = t_last_m64
            has_now_by_mod[m] = has_m[:, -1]
            if attn_accum is not None and last_attn_m is not None:
                attn_accum = attn_accum + last_attn_m

        slo, shi = self.source_slices[self.slow_idx]
        vals_slow = vals_clean[:, :, slo:shi]
        mask_slow = eff_valid if mode == "no_modality_id" else (eff_valid & (src_clean == self.slow_idx))
        h_slow0, _, has_slow_ticks, t_last_slow64, last_attn_slow = self.slow_agg(
            vals_slow,
            rel_t64,
            w_clean,
            mask_slow,
            slow_rel64,
            zero_age=zero_age,
            return_last_attn=return_attn,
        )
        t_last_by_mod64[self.slow_idx] = t_last_slow64
        has_now_by_mod[self.slow_idx] = has_slow_ticks[:, -1]
        if attn_accum is not None and last_attn_slow is not None:
            attn_accum = attn_accum + last_attn_slow

        if not enable_cross:
            # Strict zero cross-modal coupling path: each modality stream evolves & predicts additively
            h_slow = h_slow0
            for stage in self.stages:
                _, h_slow = stage(
                    h_fast=fast_z_list[0],
                    fast_rel_f32=fast_rel_f32,
                    fast_self_mask=fast_self_mask,
                    h_slow=h_slow,
                    slow_rel_f32=slow_rel_f32,
                    slow_self_mask=slow_self_mask,
                    f2s_mask=f2s_mask,
                    s2f_mask=s2f_mask,
                    enable_cross_rate=False,
                )
            h_slow = self.norm_slow_out(h_slow)
            slow_q = self._evolve_stream_to_queries(
                h_slow, slow_rel_f32, rel_q_f32, self.slow_decay_proj, self.slow_q_attn
            )
            lat_sum = self.uni_slow_readout(slow_q)

            n_f = max(len(fast_z_list), 1)
            for idx_f, z_m in enumerate(fast_z_list):
                hf_m = self.fast_uni_projs[idx_f](z_m)
                for stage in self.stages:
                    hf_m, _ = stage(
                        h_fast=hf_m,
                        fast_rel_f32=fast_rel_f32,
                        fast_self_mask=fast_self_mask,
                        h_slow=h_slow0,
                        slow_rel_f32=slow_rel_f32,
                        slow_self_mask=slow_self_mask,
                        f2s_mask=f2s_mask,
                        s2f_mask=s2f_mask,
                        enable_cross_rate=False,
                    )
                hf_m = self.norm_fast_out(hf_m)
                fq_m = self._evolve_stream_to_queries(
                    hf_m, fast_rel_f32, rel_q_f32, self.fast_decay_proj, self.fast_q_attn
                )
                lat_sum = lat_sum + self.uni_fast_readout(fq_m) / float(n_f)

            latent = lat_sum
            pred = self._linear_sum_head_no_cross(slow_q, fast_z_list, fast_rel_f32, fast_self_mask, h_slow0,
                                                  slow_rel_f32, slow_self_mask, f2s_mask, s2f_mask, rel_q_f32)
        else:
            # Layer-0 fast kinematic + wrist force/tactile joint fusion
            h_fast_uni = sum(proj(z_m) for proj, z_m in zip(self.fast_uni_projs, fast_z_list))
            if len(fast_age_list) > 1:
                intra_fast_lags = torch.stack(
                    [fast_age_list[i] - fast_age_list[0] for i in range(1, len(fast_age_list))], dim=-1
                )
            else:
                intra_fast_lags = torch.zeros((bsz, self.r_fast, 1), device=vals.device, dtype=torch.float32)
            if zero_age:
                intra_fast_lags = torch.zeros_like(intra_fast_lags)
            intra_fast_has = torch.stack([hm.to(torch.float32) for hm in fast_has_list], dim=-1)
            pair_lag_emb = self.fast_pair_lag_enc(
                intra_fast_lags, extra=intra_fast_has, target_dtype=vals_clean.dtype
            )
            h_fast = h_fast_uni + self.fast_cross_mlp(torch.cat([*fast_z_list, pair_lag_emb], dim=-1))
            h_slow = h_slow0

            for stage in self.stages:
                h_fast, h_slow = stage(
                    h_fast=h_fast,
                    fast_rel_f32=fast_rel_f32,
                    fast_self_mask=fast_self_mask,
                    h_slow=h_slow,
                    slow_rel_f32=slow_rel_f32,
                    slow_self_mask=slow_self_mask,
                    f2s_mask=f2s_mask,
                    s2f_mask=s2f_mask,
                    enable_cross_rate=True,
                )

            h_fast = self.norm_fast_out(h_fast)
            h_slow = self.norm_slow_out(h_slow)

            # Retrospective fast state h_fast(t_last_vis) to compensate camera transport/rate delay
            has_vis_now = has_now_by_mod[self.slow_idx]  # [B]
            if zero_age:
                delta_h_fast = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=h_fast.dtype)
            else:
                vis_rel64 = torch.where(has_vis_now, t_last_slow64, torch.zeros_like(t_last_slow64))
                vis_rel_clamped64 = torch.clamp(vis_rel64, min=-self.window_s, max=0.0).unsqueeze(1)  # [B, 1]
                tick_step = self.window_s / max(self.r_fast - 1, 1)
                retro_mask = fast_rel64.unsqueeze(1) <= (vis_rel_clamped64.unsqueeze(2) + tick_step + 1e-12)
                retro_q = self.retro_q_token.to(h_fast.dtype).expand(bsz, 1, -1)
                h_at_vis, _ = self.retro_attn(
                    retro_q, vis_rel_clamped64.to(torch.float32), h_fast, fast_rel_f32, retro_mask
                )
                disp = (h_fast[:, -1:, :] - h_at_vis) * has_vis_now.view(bsz, 1, 1).to(h_fast.dtype)
                delta_h_fast = disp.expand(bsz, n_q, -1)

            fast_q = self._evolve_stream_to_queries(
                h_fast, fast_rel_f32, rel_q_f32, self.fast_decay_proj, self.fast_q_attn
            )
            slow_q = self._evolve_stream_to_queries(
                h_slow, slow_rel_f32, rel_q_f32, self.slow_decay_proj, self.slow_q_attn
            )

            # Explicit inter-stream time-lag dt_fast_minus_slow & per-modality query ages in float64
            fast_has_stack = torch.stack([has_now_by_mod[m] for m in self.fast_indices], dim=-1)  # [B, Nf]
            has_any_fast = fast_has_stack.any(dim=-1)  # [B]
            fast_t_stack64 = torch.stack([t_last_by_mod64[m] for m in self.fast_indices], dim=-1)
            fast_t_masked64 = torch.where(fast_has_stack, fast_t_stack64, torch.full_like(fast_t_stack64, -1e18))
            t_last_fast64 = torch.where(
                has_any_fast, fast_t_masked64.amax(dim=-1), torch.zeros_like(t_last_slow64)
            )
            both_streams_present = has_any_fast & has_vis_now
            dt_fast_minus_slow_f32 = torch.where(
                both_streams_present & (not zero_age),
                (t_last_fast64 - t_last_slow64).to(torch.float32),
                torch.zeros((bsz,), device=vals.device, dtype=torch.float32),
            )

            mod_ages_q: list[Tensor] = []
            mod_has_q: list[Tensor] = []
            for m in range(self.n_sources):
                hm = has_now_by_mod[m]  # [B]
                tm64 = t_last_by_mod64[m].unsqueeze(1)  # [B, 1]
                if zero_age:
                    aq = torch.zeros((bsz, n_q), device=vals.device, dtype=torch.float32)
                else:
                    aq_raw = torch.clamp((rel_q64 - tm64).to(torch.float32), min=0.0, max=20.0)
                    aq = torch.where(hm.unsqueeze(1), aq_raw, torch.zeros_like(aq_raw))
                mod_ages_q.append(aq)
                mod_has_q.append(hm.unsqueeze(1).expand(bsz, n_q).to(torch.float32))

            lag_vec = torch.cat(
                [
                    dt_fast_minus_slow_f32.unsqueeze(1).expand(bsz, n_q).unsqueeze(-1),
                    torch.stack(mod_ages_q, dim=-1),
                    rel_q_f32.unsqueeze(-1),
                ],
                dim=-1,
            )
            has_vec = torch.stack(mod_has_q, dim=-1)
            lag_emb = self.readout_lag_enc(lag_vec, extra=has_vec, target_dtype=fast_q.dtype)

            uni_lat = self.uni_fast_readout(fast_q) + self.uni_slow_readout(slow_q)
            cross_lat = self.cross_readout_mlp(torch.cat([fast_q, slow_q, delta_h_fast, lag_emb], dim=-1))
            latent = self.final_norm(uni_lat + cross_lat)
            pred = self.head(latent)

        if not bool(has_any_obs.all().item()):
            keep = has_any_obs.view(bsz, 1, 1)
            pred = torch.where(keep, pred, torch.zeros_like(pred))
            latent = torch.where(keep, latent, torch.zeros_like(latent))

        aux: dict[str, Any] = {}
        if return_attn and attn_accum is not None:
            norm_a = attn_accum / float(max(self.n_sources, 1))
            aux["attn_weights"] = norm_a.unsqueeze(1).expand(bsz, n_q, n_k).contiguous()
        return pred, latent, aux

    def _linear_sum_head_no_cross(
        self,
        slow_q: Tensor,
        fast_z_list: list[Tensor],
        fast_rel_f32: Tensor,
        fast_self_mask: Tensor,
        h_slow0: Tensor,
        slow_rel_f32: Tensor,
        slow_self_mask: Tensor,
        f2s_mask: Tensor,
        s2f_mask: Tensor,
        rel_q_f32: Tensor,
    ) -> Tensor:
        """Strictly separable additive per-modality prediction (zero cross-modal mixed derivatives)."""
        lat_slow = self.final_norm(self.uni_slow_readout(slow_q))
        pred_acc = F.linear(lat_slow, self.head.weight, self.head.bias)
        n_f = max(len(fast_z_list), 1)
        for idx_f, z_m in enumerate(fast_z_list):
            hf_m = self.fast_uni_projs[idx_f](z_m)
            for stage in self.stages:
                hf_m, _ = stage(
                    h_fast=hf_m,
                    fast_rel_f32=fast_rel_f32,
                    fast_self_mask=fast_self_mask,
                    h_slow=h_slow0,
                    slow_rel_f32=slow_rel_f32,
                    slow_self_mask=slow_self_mask,
                    f2s_mask=f2s_mask,
                    s2f_mask=s2f_mask,
                    enable_cross_rate=False,
                )
            hf_m = self.norm_fast_out(hf_m)
            fq_m = self._evolve_stream_to_queries(
                hf_m, fast_rel_f32, rel_q_f32, self.fast_decay_proj, self.fast_q_attn
            )
            lat_f = self.final_norm(self.uni_fast_readout(fq_m))
            pred_acc = pred_acc + F.linear(lat_f, self.head.weight, None) / float(n_f)
        return pred_acc


class PerModalityNativeEventEncoder(nn.Module):
    """Encodes raw irregular events of one modality strictly on its own continuous timestamps."""

    def __init__(self, d_mod_in: int, d_model: int, n_heads: int, d_ff: int, window_s: float = 0.60) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(d_mod_in, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.self_attn = NullSafeTimeAttention(
            d_model=d_model,
            n_heads=n_heads,
            window_s=window_s,
            use_decay_bias=True,
            use_measure_bias=True,
            decay_range=(0.25, 4.5),
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.norm_out = nn.LayerNorm(d_model)

    def forward(
        self,
        vals_m: Tensor,  # [B, N, d_m]
        rel_t64: Tensor,  # [B, N] float64
        w_clean: Tensor,  # [B, N] float32
        mask_m: Tensor,  # [B, N] bool
    ) -> Tensor:
        x = self.in_proj(vals_m)
        x = torch.where(mask_m.unsqueeze(-1), x, torch.zeros_like(x))
        # Within-modality causal event mask: i attends to j iff mask_m[i] & mask_m[j] & t_j <= t_i
        causal_m = mask_m.unsqueeze(2) & mask_m.unsqueeze(1) & (
            rel_t64.unsqueeze(1) <= rel_t64.unsqueeze(2) + 1e-12
        )
        rel_t_f32 = rel_t64.to(torch.float32)
        h, _ = self.self_attn(x, rel_t_f32, x, rel_t_f32, causal_m, kv_weights_f32=w_clean)
        x = x + h
        x = x + self.ff(self.norm_ff(x))
        x = self.norm_out(x)
        return torch.where(mask_m.unsqueeze(-1), x, torch.zeros_like(x))


class HarmonicBandProjector(nn.Module):
    """Projects M modality-native event streams onto one harmonic clockwork band with staleness tokens."""

    def __init__(
        self,
        n_sources: int,
        source_dims: tuple[int, ...],
        d_model: int,
        n_heads: int,
        d_ff: int,
        window_s: float = 0.60,
        decay_range: tuple[float, float] = (0.3, 4.0),
    ) -> None:
        super().__init__()
        self.n_sources = n_sources
        self.d_model = d_model
        self.boundary_projs = nn.ModuleList([nn.Linear(dm, d_model) for dm in source_dims])
        self.missing_tokens = nn.Parameter(torch.randn(n_sources, 1, 1, d_model) * 0.02)
        self.mod_attns = nn.ModuleList(
            [
                NullSafeTimeAttention(
                    d_model=d_model,
                    n_heads=n_heads,
                    window_s=window_s,
                    use_decay_bias=True,
                    use_measure_bias=True,
                    decay_range=decay_range,
                )
                for _ in range(n_sources)
            ]
        )
        self.band_age_enc = ContinuousTimeFourierMLP(
            in_time_dim=n_sources,
            in_extra_dim=n_sources,
            d_hidden=d_model,
            d_out=d_model,
        )
        self.fuse_mlp = nn.Sequential(
            nn.LayerNorm(d_model * (n_sources + 1)),
            nn.Linear(d_model * (n_sources + 1), d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        vals_slices: list[Tensor],
        native_latents: list[Tensor],
        masks_m: list[Tensor],
        rel_t64: Tensor,
        w_clean: Tensor,
        band_rel64: Tensor,
        zero_age: bool = False,
        return_last_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz = rel_t64.shape[0]
        n_r = band_rel64.shape[1]
        n_k = rel_t64.shape[1]
        band_rel_f32 = band_rel64.to(torch.float32)
        rel_t_f32 = rel_t64.to(torch.float32)

        mod_band_feats: list[Tensor] = []
        ages_list: list[Tensor] = []
        has_list: list[Tensor] = []
        attn_acc = torch.zeros((bsz, n_k), device=rel_t64.device, dtype=torch.float32) if return_last_attn else None

        for m in range(self.n_sources):
            m_causal, has_m, age_f32, v_last, _ = _compute_exact_modality_tick_stats(
                vals_slices[m], rel_t64, masks_m[m], band_rel64, zero_age=zero_age
            )
            miss_m = self.missing_tokens[m].to(vals_slices[m].dtype).expand(bsz, n_r, -1)
            seed_m = torch.where(has_m.unsqueeze(-1), self.boundary_projs[m](v_last), miss_m)
            ctx_m, attn_m = self.mod_attns[m](
                q_in=seed_m,
                q_rel_f32=band_rel_f32,
                kv_in=native_latents[m],
                kv_rel_f32=rel_t_f32,
                allowed_mask=m_causal,
                kv_weights_f32=w_clean,
                return_attn=return_last_attn,
            )
            mod_band_feats.append(seed_m + ctx_m)
            ages_list.append(age_f32)
            has_list.append(has_m.to(torch.float32))
            if attn_acc is not None and attn_m is not None:
                attn_acc = attn_acc + attn_m[:, -1, :]

        age_emb = self.band_age_enc(
            torch.stack(ages_list, dim=-1),
            extra=torch.stack(has_list, dim=-1),
            target_dtype=mod_band_feats[0].dtype,
        )
        fused = sum(mod_band_feats) + self.fuse_mlp(torch.cat([*mod_band_feats, age_emb], dim=-1))
        if attn_acc is not None:
            attn_acc = attn_acc / float(max(self.n_sources, 1))
        return fused, attn_acc


class ClockworkCascadeStage(nn.Module):
    """Coupled 3-band 1:2:4 Harmonic Clockwork stage (H3 slow <-> H2 mid <-> H1 fast)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, window_s: float = 0.60) -> None:
        super().__init__()
        self.h3_self = CausalTickTransformerBlock(d_model, n_heads, d_ff, window_s=window_s)
        self.h2_self = CausalTickTransformerBlock(d_model, n_heads, d_ff, window_s=window_s)
        self.h1_self = CausalTickTransformerBlock(d_model, n_heads, d_ff, window_s=window_s)

        # Top-down harmonic conditioning: H3 -> H2 and H2 -> H1 (with FiLM)
        self.h3_to_h2 = NullSafeTimeAttention(
            d_model, n_heads, window_s=window_s, use_decay_bias=True, decay_range=(0.15, 2.0)
        )
        self.h2_to_h1 = NullSafeTimeAttention(
            d_model, n_heads, window_s=window_s, use_decay_bias=True, decay_range=(0.30, 3.5)
        )
        self.h1_film_norm = nn.LayerNorm(d_model)
        self.h1_film_proj = nn.Linear(d_model, d_model * 2)

        # Bottom-up harmonic feedback: H1 -> H2 and H2 -> H3
        self.h1_to_h2 = NullSafeTimeAttention(
            d_model, n_heads, window_s=window_s, use_decay_bias=True, decay_range=(0.35, 4.0)
        )
        self.h2_to_h3 = NullSafeTimeAttention(
            d_model, n_heads, window_s=window_s, use_decay_bias=True, decay_range=(0.20, 2.5)
        )

    def forward(
        self,
        h3: Tensor,  # [B, R3, D]
        t3_f32: Tensor,
        m33: Tensor,
        h2: Tensor,  # [B, R2, D]
        t2_f32: Tensor,
        m22: Tensor,
        h1: Tensor,  # [B, R1, D]
        t1_f32: Tensor,
        m11: Tensor,
        m_3to2: Tensor,  # [B, R2, R3]
        m_2to1: Tensor,  # [B, R1, R2]
        m_1to2: Tensor,  # [B, R2, R1]
        m_2to3: Tensor,  # [B, R3, R2]
    ) -> tuple[Tensor, Tensor, Tensor]:
        h3 = self.h3_self(h3, t3_f32, m33)

        td_32, _ = self.h3_to_h2(h2, t2_f32, h3, t3_f32, m_3to2)
        h2 = self.h2_self(h2 + td_32, t2_f32, m22)

        td_21, _ = self.h2_to_h1(h1, t1_f32, h2, t2_f32, m_2to1)
        gamma, beta = self.h1_film_proj(td_21).chunk(2, dim=-1)
        h1_cond = h1 + td_21 + torch.tanh(gamma) * self.h1_film_norm(h1) + beta
        h1 = self.h1_self(h1_cond, t1_f32, m11)

        bu_12, _ = self.h1_to_h2(h2, t2_f32, h1, t1_f32, m_1to2)
        h2 = h2 + 0.5 * bu_12
        bu_23, _ = self.h2_to_h3(h3, t3_f32, h2, t2_f32, m_2to3)
        h3 = h3 + 0.5 * bu_23
        return h3, h2, h1


class MRHHarmonicClockworkModel(nn.Module):
    """Candidate 2 (`MRH-HarmonicClockwork`): Native CT Modality Encoders + 1:2:4 Harmonic Clockwork Trunk."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = DEFAULT_SOURCE_SLICES,
        window_s: float = 0.60,
        d_model: int = 120,
        n_heads: int = 6,
        n_stages: int = 2,
        d_ff: int = 240,
        r_h1: int = 40,
        r_h2: int = 20,
        r_h3: int = 10,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = tuple(source_slices)
        self.n_sources = len(self.source_slices)
        self.source_dims = tuple(hi - lo for lo, hi in self.source_slices)
        self.window_s = max(window_s, 1e-3)
        self.d_model = d_model
        self.n_heads = n_heads
        self.r_h1 = r_h1
        self.r_h2 = r_h2
        self.r_h3 = r_h3
        self.ablate_mode: str | None = None

        # Stage 1: Per-modality native irregular continuous-time event encoders
        self.native_encoders = nn.ModuleList(
            [
                PerModalityNativeEventEncoder(dm, d_model, n_heads, d_ff, window_s=self.window_s)
                for dm in self.source_dims
            ]
        )

        # Direct per-modality continuous-time query path (also serves as exact separable path in no_cross_modal)
        self.native_missing_q = nn.Parameter(torch.randn(self.n_sources, 1, 1, d_model) * 0.02)
        self.native_decay_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(self.n_sources)])
        self.native_uni_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, d_model),
                    nn.GELU(),
                    nn.Linear(d_model, d_model),
                )
                for _ in range(self.n_sources)
            ]
        )

        # Stage 2: 3-Band 1:2:4 Harmonic Tick Projectors (H3=10 slow, H2=20 mid, H1=40 fast)
        self.proj_h3 = HarmonicBandProjector(
            self.n_sources, self.source_dims, d_model, n_heads, d_ff, self.window_s, decay_range=(0.10, 1.5)
        )
        self.proj_h2 = HarmonicBandProjector(
            self.n_sources, self.source_dims, d_model, n_heads, d_ff, self.window_s, decay_range=(0.25, 3.0)
        )
        self.proj_h1 = HarmonicBandProjector(
            self.n_sources, self.source_dims, d_model, n_heads, d_ff, self.window_s, decay_range=(0.60, 6.0)
        )

        # Stage 3: Coupled Clockwork Multi-Rate Conditioning Trunk
        self.stages = nn.ModuleList(
            [ClockworkCascadeStage(d_model, n_heads, d_ff, window_s=self.window_s) for _ in range(n_stages)]
        )
        self.norm_h3 = nn.LayerNorm(d_model)
        self.norm_h2 = nn.LayerNorm(d_model)
        self.norm_h1 = nn.LayerNorm(d_model)

        # Stage 4: Multi-harmonic horizon decay + pairwise cross-modality lag readout
        self.band_decay_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        self.band_q_attns = nn.ModuleList(
            [
                NullSafeTimeAttention(d_model, n_heads, window_s=self.window_s, use_decay_bias=True)
                for _ in range(3)
            ]
        )
        n_pairs = max(self.n_sources * (self.n_sources - 1) // 2, 1)
        self.lag_readout_enc = ContinuousTimeFourierMLP(
            in_time_dim=n_pairs + self.n_sources + 1,
            in_extra_dim=self.n_sources,
            d_hidden=d_model,
            d_out=d_model,
        )
        self.harmonic_fusion_mlp = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _evolve_band(
        self,
        h_band: Tensor,
        band_rel_f32: Tensor,
        rel_q_f32: Tensor,
        decay_proj: nn.Linear,
        q_attn: NullSafeTimeAttention,
    ) -> Tensor:
        bsz, n_q = rel_q_f32.shape
        n_r = h_band.shape[1]
        h_now = h_band[:, -1:, :].expand(bsz, n_q, -1)
        with _fp32_time_ctx(h_band.device):
            dt_q = torch.clamp(rel_q_f32.to(torch.float32), min=0.0, max=20.0).unsqueeze(-1)
            rate = F.softplus(decay_proj(h_now).to(torch.float32)) + 1e-3
            evolved = (h_now.to(torch.float32) * torch.exp(-dt_q * rate)).to(h_band.dtype)
        full_mask = torch.ones((bsz, n_q, n_r), device=h_band.device, dtype=torch.bool)
        ctx, _ = q_attn(evolved, rel_q_f32, h_band, band_rel_f32, full_mask)
        return evolved + ctx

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
        bsz, n_k = times.shape
        n_q = q_times.shape[1]
        mode = self.ablate_mode
        zero_age = mode in ("no_age", "no_timestamps")
        enable_cross = mode != "no_cross_modal"

        if n_k == 0:
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=vals.dtype)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=vals.dtype)
            aux0: dict[str, Any] = {}
            if return_attn:
                aux0["attn_weights"] = torch.zeros((bsz, n_q, 0), device=vals.device, dtype=torch.float32)
            return zp, zh, aux0

        eff_valid, vals_clean, src_clean, w_clean, rel_t64, rel_q64, _ = _sanitize_causal_inputs(
            times, vals, source_ids, weights, valid_mask, q_times, arrival_times, mode
        )
        has_any_obs = eff_valid.any(dim=1)
        if not bool(has_any_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=vals.dtype)
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=vals.dtype)
            auxe: dict[str, Any] = {}
            if return_attn:
                auxe["attn_weights"] = torch.zeros((bsz, n_q, n_k), device=vals.device, dtype=torch.float32)
            return zp, zh, auxe

        rel_q_f32 = rel_q64.to(torch.float32)
        now_tick64 = torch.zeros((bsz, 1), device=vals.device, dtype=torch.float64)

        # Stage 1: Per-modality native event encoding + latest un-gridded event readout
        vals_slices: list[Tensor] = []
        masks_m: list[Tensor] = []
        native_latents: list[Tensor] = []
        t_last_mods64: list[Tensor] = []
        has_now_mods: list[Tensor] = []
        uni_q_contribs: list[Tensor] = []

        for m, (lo, hi) in enumerate(self.source_slices):
            vm = vals_clean[:, :, lo:hi]
            mm = eff_valid if mode == "no_modality_id" else (eff_valid & (src_clean == m))
            zn_m = self.native_encoders[m](vm, rel_t64, w_clean, mm)
            vals_slices.append(vm)
            masks_m.append(mm)
            native_latents.append(zn_m)

            _, has_now1, _, z_last_m, t_last_m64 = _compute_exact_modality_tick_stats(
                zn_m, rel_t64, mm, now_tick64, zero_age=zero_age
            )
            hm = has_now1[:, 0]  # [B]
            has_now_mods.append(hm)
            t_last_mods64.append(t_last_m64)

            miss_q = self.native_missing_q[m].to(zn_m.dtype).expand(bsz, n_q, -1)
            z_base_q = torch.where(hm.view(bsz, 1, 1), z_last_m.expand(bsz, n_q, -1), miss_q)
            with _fp32_time_ctx(zn_m.device):
                if zero_age:
                    dt_mod_q = torch.clamp(rel_q_f32.to(torch.float32), min=0.0, max=20.0)
                else:
                    dt_raw = torch.clamp((rel_q64 - t_last_m64.unsqueeze(1)).to(torch.float32), min=0.0, max=20.0)
                    dt_mod_q = torch.where(hm.unsqueeze(1), dt_raw, torch.zeros_like(dt_raw))
                rate_m = F.softplus(self.native_decay_projs[m](z_base_q).to(torch.float32)) + 1e-3
                z_evol_q = (z_base_q.to(torch.float32) * torch.exp(-dt_mod_q.unsqueeze(-1) * rate_m)).to(zn_m.dtype)
            uni_q_contribs.append(self.native_uni_mlps[m](z_evol_q))

        if not enable_cross:
            # Strictly separable additive per-modality predictions (zero cross-modal interaction)
            latent = sum(uni_q_contribs)
            pred = F.linear(self.final_norm(uni_q_contribs[0]), self.head.weight, self.head.bias)
            for uc in uni_q_contribs[1:]:
                pred = pred + F.linear(self.final_norm(uc), self.head.weight, None)
            attn_fast = None
            if return_attn:
                attn_fast = torch.zeros((bsz, n_k), device=vals.device, dtype=torch.float32)
        else:
            # Stage 2: 3-Band 1:2:4 Harmonic Tick Grids on [-window_s, 0.0]
            t3_64 = torch.linspace(-self.window_s, 0.0, self.r_h3, device=vals.device, dtype=torch.float64)
            t2_64 = torch.linspace(-self.window_s, 0.0, self.r_h2, device=vals.device, dtype=torch.float64)
            t1_64 = torch.linspace(-self.window_s, 0.0, self.r_h1, device=vals.device, dtype=torch.float64)
            b_t3_64 = t3_64.unsqueeze(0).expand(bsz, -1)
            b_t2_64 = t2_64.unsqueeze(0).expand(bsz, -1)
            b_t1_64 = t1_64.unsqueeze(0).expand(bsz, -1)
            t3_f32 = b_t3_64.to(torch.float32)
            t2_f32 = b_t2_64.to(torch.float32)
            t1_f32 = b_t1_64.to(torch.float32)

            h3, _ = self.proj_h3(vals_slices, native_latents, masks_m, rel_t64, w_clean, b_t3_64, zero_age=zero_age)
            h2, _ = self.proj_h2(vals_slices, native_latents, masks_m, rel_t64, w_clean, b_t2_64, zero_age=zero_age)
            h1, attn_fast = self.proj_h1(
                vals_slices,
                native_latents,
                masks_m,
                rel_t64,
                w_clean,
                b_t1_64,
                zero_age=zero_age,
                return_last_attn=return_attn,
            )

            m33 = b_t3_64.unsqueeze(1) <= b_t3_64.unsqueeze(2) + 1e-12
            m22 = b_t2_64.unsqueeze(1) <= b_t2_64.unsqueeze(2) + 1e-12
            m11 = b_t1_64.unsqueeze(1) <= b_t1_64.unsqueeze(2) + 1e-12
            m_3to2 = b_t3_64.unsqueeze(1) <= b_t2_64.unsqueeze(2) + 1e-12
            m_2to1 = b_t2_64.unsqueeze(1) <= b_t1_64.unsqueeze(2) + 1e-12
            m_1to2 = b_t1_64.unsqueeze(1) <= b_t2_64.unsqueeze(2) + 1e-12
            m_2to3 = b_t2_64.unsqueeze(1) <= b_t3_64.unsqueeze(2) + 1e-12

            for stage in self.stages:
                h3, h2, h1 = stage(h3, t3_f32, m33, h2, t2_f32, m22, h1, t1_f32, m11, m_3to2, m_2to1, m_1to2, m_2to3)

            h3 = self.norm_h3(h3)
            h2 = self.norm_h2(h2)
            h1 = self.norm_h1(h1)

            q_h3 = self._evolve_band(h3, t3_f32, rel_q_f32, self.band_decay_projs[0], self.band_q_attns[0])
            q_h2 = self._evolve_band(h2, t2_f32, rel_q_f32, self.band_decay_projs[1], self.band_q_attns[1])
            q_h1 = self._evolve_band(h1, t1_f32, rel_q_f32, self.band_decay_projs[2], self.band_q_attns[2])

            # Pairwise inter-modality time lags (dt_ij = t_last_i - t_last_j) + query ages in float64
            pair_lags: list[Tensor] = []
            for i in range(self.n_sources):
                for j in range(i + 1, self.n_sources):
                    both_ij = has_now_mods[i] & has_now_mods[j]
                    lag_ij = torch.where(
                        both_ij & (not zero_age),
                        (t_last_mods64[i] - t_last_mods64[j]).to(torch.float32),
                        torch.zeros((bsz,), device=vals.device, dtype=torch.float32),
                    )
                    pair_lags.append(lag_ij.unsqueeze(1).expand(bsz, n_q))
            if not pair_lags:
                pair_lags.append(torch.zeros((bsz, n_q), device=vals.device, dtype=torch.float32))

            ages_q: list[Tensor] = []
            has_q: list[Tensor] = []
            for m in range(self.n_sources):
                hm = has_now_mods[m]
                if zero_age:
                    aq = torch.zeros((bsz, n_q), device=vals.device, dtype=torch.float32)
                else:
                    aq_raw = torch.clamp((rel_q64 - t_last_mods64[m].unsqueeze(1)).to(torch.float32), min=0.0, max=20.0)
                    aq = torch.where(hm.unsqueeze(1), aq_raw, torch.zeros_like(aq_raw))
                ages_q.append(aq)
                has_q.append(hm.unsqueeze(1).expand(bsz, n_q).to(torch.float32))

            lag_in = torch.cat(
                [torch.stack(pair_lags, dim=-1), torch.stack(ages_q, dim=-1), rel_q_f32.unsqueeze(-1)],
                dim=-1,
            )
            lag_emb = self.lag_readout_enc(lag_in, extra=torch.stack(has_q, dim=-1), target_dtype=q_h1.dtype)

            harmonic_lat = self.harmonic_fusion_mlp(torch.cat([q_h1, q_h2, q_h3, lag_emb], dim=-1))
            latent = self.final_norm(sum(uni_q_contribs) + harmonic_lat)
            pred = self.head(latent)

        if not bool(has_any_obs.all().item()):
            keep = has_any_obs.view(bsz, 1, 1)
            pred = torch.where(keep, pred, torch.zeros_like(pred))
            latent = torch.where(keep, latent, torch.zeros_like(latent))

        aux_out: dict[str, Any] = {}
        if return_attn:
            if attn_fast is None:
                attn_fast = torch.zeros((bsz, n_k), device=vals.device, dtype=torch.float32)
            aux_out["attn_weights"] = attn_fast.unsqueeze(1).expand(bsz, n_q, n_k).contiguous()
        return pred, latent, aux_out


_FAST_SLOW_SCALES: dict[str, dict[str, int]] = {
    "2M": {"d_model": 120, "n_heads": 6, "n_stages": 2, "d_ff": 288, "d_agg_ff": 220},
    "8M": {"d_model": 224, "n_heads": 8, "n_stages": 3, "d_ff": 460, "d_agg_ff": 376},
    "32M": {"d_model": 408, "n_heads": 12, "n_stages": 4, "d_ff": 872, "d_agg_ff": 720},
}

_HARMONIC_SCALES: dict[str, dict[str, int]] = {
    "2M": {"d_model": 96, "n_heads": 6, "n_stages": 2, "d_ff": 176},
    "8M": {"d_model": 176, "n_heads": 8, "n_stages": 3, "d_ff": 336},
    "32M": {"d_model": 312, "n_heads": 12, "n_stages": 4, "d_ff": 792},
}


def build_candidate(
    name: str,
    d_in: int = 30,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] | None = DEFAULT_SOURCE_SLICES,
    window_s: float = 0.60,
    scale: str = "2M",
    **kwargs: Any,
) -> nn.Module:
    """Build an Agent D Multi-Rate Hierarchical candidate model at `scale in ('2M', '8M', '32M')`."""
    if name not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown Agent D candidate {name!r}; expected one of {tuple(CANDIDATE_SPECS)}")
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale {scale!r}; expected one of ('2M', '8M', '32M')")

    resolved_slices = tuple(source_slices) if source_slices is not None else tuple((0, d_in) for _ in range(3))
    if any(lo < 0 or hi > d_in or lo >= hi for lo, hi in resolved_slices):
        resolved_slices = tuple((0, d_in) for _ in range(max(len(resolved_slices), 1)))

    if name == "MRH-FastSlowCascade":
        cfg = _FAST_SLOW_SCALES[scale]
        return MRHFastSlowCascadeModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=resolved_slices,
            window_s=window_s,
            **cfg,
        )

    cfg_h = _HARMONIC_SCALES[scale]
    return MRHHarmonicClockworkModel(
        d_in=d_in,
        d_out=d_out,
        source_slices=resolved_slices,
        window_s=window_s,
        **cfg_h,
    )


__all__ = [
    "CANDIDATE_SPECS",
    "MRHFastSlowCascadeModel",
    "MRHHarmonicClockworkModel",
    "build_candidate",
    "count_parameters",
]
