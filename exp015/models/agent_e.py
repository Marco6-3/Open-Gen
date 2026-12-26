"""Agent E: Persistent Asynchronous Event Memory architectures for Exp015.

Explores fixed-capacity latent memory registers (`K` learnable Perceiver-style / stateful cache
slots) updated asynchronously by arrived multi-rate sensor events conditioned on continuous
relative observation age `t_now - t_capture`, followed by `L` steps of dense `O(K^2)` latent
self-attention refinement before horizon-aware query readout.

Exported Candidates (`uses_geometric_prior = False`):
  1. `PAEM-PartSlot`: Partitioned dedicated per-modality multi-horizon slots + shared multimodal
     event-cache slots with continuous age-FiLM event encoding, explicit slot-staleness moment
     injection, mid-stack event re-read refresh, and `L`-layer `O(K^2)` SwiGLU latent refinement.
  2. `PAEM-SoftStageCache`: Lipschitz-smooth causal multi-stage persistent register cache with
     inter-stage autonomous exponential-Euler memory evolution, observation-mass-gated register
     erase/write updates across blackout intervals, and `O(K^2)` latent self-attention refinement.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "PAEM-PartSlot": {
        "agent": "Agent_E",
        "family": "Persistent_Async_Event_Memory",
        "description": (
            "Partitioned dedicated per-modality multi-horizon slots + shared multimodal Perceiver "
            "memory bank with continuous age-FiLM encoding, slot-staleness moments, mid-stack "
            "event re-read, and L-step O(K^2) latent self-attention refinement."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_timestamps", "no_age", "no_modality_id", "no_cross_modal"],
    },
    "PAEM-SoftStageCache": {
        "agent": "Agent_E",
        "family": "Persistent_Async_Event_Memory",
        "description": (
            "Lipschitz-smooth causal multi-stage gated persistent register cache with autonomous "
            "inter-stage exponential-Euler drift, observation-mass-gated erase/write transitions, "
            "and O(K^2) latent self-attention refinement."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_timestamps", "no_age", "no_modality_id", "no_cross_modal"],
    },
}

_VALID_ABLATIONS = frozenset(
    {None, "no_timestamps", "no_age", "no_modality_id", "no_cross_modal", "no_geo_prior", "no_decay"}
)


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Strict Float64/Float32 Continuous-Time Primitives
# ---------------------------------------------------------------------------


def _prepare_causal_relative_frame(
    times: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    weights: Tensor | None,
    valid_mask: Tensor,
    q_times: Tensor,
    arrival_times: Tensor | None,
    window_s: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Filter strictly causal arrived events in float64 and shift to a t_now-centered frame.

    Enforces `times <= t_now + 1e-11` AND (`arrival_times <= t_now + 1e-11` if provided) in
    `torch.float64`, guaranteeing `0.0` future leakage and exact global clock-shift invariance.
    """
    t_now_64 = q_times[:, 0:1].to(torch.float64)  # [B, 1]
    t_cap_64 = times.to(torch.float64)  # [B, N]

    eff_valid = valid_mask.bool() & (t_cap_64 <= t_now_64 + 1e-11)
    if arrival_times is not None:
        t_arr_64 = arrival_times.to(torch.float64)
        eff_valid = eff_valid & (t_arr_64 <= t_now_64 + 1e-11)

    # Relative capture offset rel_t <= 0 and non-negative age dt_age >= 0 computed in float64
    rel_t_64 = (t_cap_64 - t_now_64).masked_fill(~eff_valid, 0.0)
    dt_age_64 = torch.clamp(-rel_t_64, min=0.0).masked_fill(~eff_valid, 0.0)

    rel_t = rel_t_64.to(torch.float32)
    age_norm = (dt_age_64 / max(float(window_s), 1e-3)).to(torch.float32)

    rel_q_64 = q_times.to(torch.float64) - t_now_64  # [B, Q]
    rel_q = rel_q_64.to(torch.float32)

    # Zero out unarrived/future/padded payloads BEFORE any linear layer so even Inf/spike payloads
    # at masked positions have strictly 0.0 forward activation and 0.0 backward gradient.
    vals_clean = torch.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    vals_clean = vals_clean.masked_fill(~eff_valid.unsqueeze(-1), 0.0)

    src_clean = source_ids.long().masked_fill(~eff_valid, 0).clamp(min=0, max=15)

    if weights is None:
        w_clean = torch.ones_like(rel_t)
    else:
        w_clean = torch.nan_to_num(weights.to(torch.float32), nan=1.0, posinf=1.0, neginf=1e-5)
        w_clean = torch.clamp(w_clean, min=1e-5).masked_fill(~eff_valid, 1.0)

    return eff_valid, rel_t, age_norm, rel_q, vals_clean, src_clean, w_clean


class ContinuousRelativeRoPE(nn.Module):
    """Continuous-time RoPE applied strictly to t_now-relative offsets `t - t_now` in FP32."""

    omega: Tensor

    def __init__(self, head_dim: int, min_period: float = 0.05, max_period: float = 20.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for ContinuousRelativeRoPE, got {head_dim}")
        half = head_dim // 2
        exps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
        periods = min_period * ((max_period / min_period) ** exps)
        omega = (2.0 * math.pi / periods).to(torch.float32)
        self.register_buffer("omega", omega, persistent=False)

    def forward(self, x: Tensor, rel_times: Tensor) -> Tensor:
        """Rotate x: [B, H, M, Dh] by continuous relative time rel_times: [B, M] (seconds)."""
        orig_dtype = x.dtype
        angles = rel_times.to(torch.float32).unsqueeze(-1) * self.omega.view(1, 1, -1)  # [B, M, Dh/2]
        cos = torch.cos(angles).unsqueeze(1)  # [B, 1, M, Dh/2]
        sin = torch.sin(angles).unsqueeze(1)
        xf = x.float()
        half = xf.shape[-1] // 2
        x1, x2 = xf[..., :half], xf[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.cat([out1, out2], dim=-1).to(orig_dtype)


class ContinuousHorizonEncoder(nn.Module):
    """Smooth multi-scale Fourier + log/exp feature map for normalized age or query horizon."""

    freqs: Tensor

    def __init__(self, n_freqs: int = 16, min_freq: float = 0.5, max_freq: float = 12.0) -> None:
        super().__init__()
        self.n_freqs = n_freqs
        self.out_dim = 2 * n_freqs + 2
        exps = torch.linspace(math.log(min_freq), math.log(max_freq), n_freqs, dtype=torch.float64)
        self.register_buffer("freqs", torch.exp(exps).to(torch.float32), persistent=False)

    def forward(self, u: Tensor, signed: bool = False) -> Tensor:
        """Map normalized time `u` ([B, M] float32) to `[B, M, 2*n_freqs + 2]` float32 features."""
        uf = u.to(torch.float32).unsqueeze(-1)  # [B, M, 1]
        ang = uf * self.freqs.view(1, 1, -1)
        if signed:
            extra1 = torch.asinh(uf)
            extra2 = torch.exp(-torch.clamp(uf.abs(), max=30.0))
        else:
            uc = torch.clamp(uf, min=0.0)
            extra1 = torch.log1p(uc)
            extra2 = torch.exp(-torch.clamp(uc, max=30.0))
        return torch.cat([torch.sin(ang), torch.cos(ang), extra1, extra2], dim=-1)


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward block for compact O(K^2) latent memory refinement."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff)
        self.w3 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        u, gate = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * u)


class AgeConditionedEventTokenizer(nn.Module):
    """Projects arrived asynchronous sensor events with modality identity and continuous age FiLM."""

    def __init__(self, d_in: int, d_model: int, num_sources: int = 16, n_age_freqs: int = 16) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.norm = nn.LayerNorm(d_model)
        self.age_enc = ContinuousHorizonEncoder(n_freqs=n_age_freqs)
        self.age_film = nn.Sequential(
            nn.Linear(self.age_enc.out_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )

    def forward(
        self,
        vals_clean: Tensor,
        src_clean: Tensor,
        age_norm: Tensor,
        eff_valid: Tensor,
        use_modality_id: bool = True,
        use_age_film: bool = True,
    ) -> Tensor:
        h = self.val_proj(vals_clean)
        if use_modality_id:
            h = h + self.src_emb(src_clean)
        else:
            h = h + self.src_emb(torch.zeros_like(src_clean))
        h = self.norm(h)
        if use_age_film:
            age_feats = self.age_enc(age_norm, signed=False).to(h.dtype)
            gamma, beta = self.age_film(age_feats).chunk(2, dim=-1)
            h = h * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        return h.masked_fill(~eff_valid.unsqueeze(-1), 0.0)


class LatentSelfAttnBlock(nn.Module):
    """Pre-LN O(K^2) multi-head self-attention + SwiGLU FFN over K persistent memory registers."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, z: Tensor, slot_attn_mask: Tensor | None = None) -> Tensor:
        bsz, n_slots, _ = z.shape
        zn = self.norm1(z)
        q, k, v = self.qkv_proj(zn).chunk(3, dim=-1)
        q = q.view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if slot_attn_mask is not None:
            scores = scores.masked_fill(~slot_attn_mask.view(1, 1, n_slots, n_slots), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        out = torch.matmul(attn_w, v.float()).to(z.dtype)
        out = out.transpose(1, 2).contiguous().view(bsz, n_slots, self.d_model)

        z = z + self.out_proj(out)
        z = z + self.ffn(self.norm2(z))
        return z


# ---------------------------------------------------------------------------
# Candidate 1: PAEM-PartSlot (Partitioned Perceiver Asynchronous Event Memory)
# ---------------------------------------------------------------------------


class EventToSlotWriteBlock(nn.Module):
    """Age-conditioned causal event-to-slot Perceiver write with null prior & staleness moments."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, n_slots: int, n_dedicated_per_source: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_slots = n_slots

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = ContinuousRelativeRoPE(self.head_dim, min_period=0.05, max_period=20.0)

        # Multi-horizon exponential age decay rates per slot & head (from sharp local to persistent)
        slot_rates = torch.ones(n_slots, dtype=torch.float32)
        n_ded = 3 * n_dedicated_per_source
        if n_ded <= n_slots and n_dedicated_per_source > 0:
            ded_profile = torch.logspace(math.log10(8.0), math.log10(0.4), n_dedicated_per_source)
            slot_rates[:n_ded] = ded_profile.repeat(3)
        if n_slots > n_ded:
            slot_rates[n_ded:] = torch.logspace(math.log10(6.0), math.log10(0.4), n_slots - n_ded)
        head_scales = torch.linspace(0.75, 1.35, n_heads, dtype=torch.float32).view(1, n_heads, 1, 1)
        target_gamma = slot_rates.view(1, 1, n_slots, 1) * head_scales
        raw_gamma = torch.log(torch.expm1(torch.clamp(target_gamma, min=0.05)))
        self.raw_age_gamma = nn.Parameter(raw_gamma)

        self.measure_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.75, dtype=torch.float32))
        self.null_logit = nn.Parameter(torch.full((1, n_heads, n_slots, 1), -2.0, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim, dtype=torch.float32))

        self.staleness_proj = nn.Linear(3 * n_heads, d_model)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        slots: Tensor,  # [B, K, D]
        slot_rel_times: Tensor,  # [B, K] float32
        ev_tokens: Tensor,  # [B, N, D]
        ev_rel_times: Tensor,  # [B, N] float32
        ev_age_norm: Tensor,  # [B, N] float32
        ev_weights: Tensor,  # [B, N] float32
        slot_ev_valid: Tensor,  # [B, K, N] bool
        use_timestamps: bool = True,
        use_age: bool = True,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        bsz, n_slots, _ = slots.shape
        n_ev = ev_tokens.shape[1]

        qn = self.norm_q(slots)
        kvn = self.norm_kv(ev_tokens)
        q = self.q_proj(qn).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_ev, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_ev, self.n_heads, self.head_dim).transpose(1, 2)

        if use_timestamps:
            q = self.rope(q, slot_rel_times)
            k = self.rope(k, ev_rel_times)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if use_timestamps and use_age:
            gamma = F.softplus(self.raw_age_gamma.float())  # [1, H, K, 1]
            scores = scores - gamma * ev_age_norm.view(bsz, 1, 1, n_ev)
        if use_timestamps:
            log_w = torch.log(torch.clamp(ev_weights.float(), min=1e-6)).view(bsz, 1, 1, n_ev)
            scores = scores + self.measure_alpha.float() * log_w

        scores = scores.masked_fill(~slot_ev_valid.unsqueeze(1), float("-inf"))

        null_col = self.null_logit.float().expand(bsz, self.n_heads, n_slots, 1)
        scores_ext = torch.cat([scores, null_col], dim=-1)  # [B, H, K, N+1]
        attn_w = F.softmax(scores_ext, dim=-1)

        # Float64 reduction over N+1 guarantees machine-exact permutation invariance across event orderings
        null_v_col = self.null_v.double().expand(bsz, self.n_heads, 1, self.head_dim)
        v_ext_64 = torch.cat([v.double(), null_v_col], dim=2)  # [B, H, N+1, Dh]
        out = torch.matmul(attn_w.double(), v_ext_64).to(slots.dtype)
        out = out.transpose(1, 2).contiguous().view(bsz, n_slots, self.d_model)

        obs_mass = (1.0 - attn_w[..., n_ev]).float()  # [B, H, K]
        if use_timestamps and use_age:
            attn_ev_64 = attn_w[..., :n_ev].double()
            age_64 = ev_age_norm.double().view(bsz, 1, 1, n_ev)
            mean_age_64 = (attn_ev_64 * age_64).sum(dim=-1)
            var_age_64 = (attn_ev_64 * (age_64 - mean_age_64.unsqueeze(-1)).square()).sum(dim=-1)
            spread_age = (torch.sqrt(torch.clamp(var_age_64, min=0.0) + 1e-2) - 0.1).float()
            stale_feats = torch.cat([obs_mass, mean_age_64.float(), spread_age], dim=1).transpose(1, 2)
            stale_emb = self.staleness_proj(stale_feats.to(slots.dtype))
        else:
            stale_emb = torch.zeros_like(slots)

        slots = slots + self.out_proj(out) + stale_emb
        slots = slots + self.ffn(self.norm_ff(slots))

        attn_summary = attn_w[..., :n_ev].mean(dim=1) if return_attn else None  # [B, K, N]
        return slots, obs_mass.mean(dim=1), attn_summary


class PAEMQueryReadout(nn.Module):
    """Horizon-conditioned query readout from refined K-slot persistent event memory."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        d_out: int,
        n_active_sources: int = 3,
        n_dedicated_per_source: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_out = d_out
        self.n_active_sources = n_active_sources
        self.n_dedicated_per_source = n_dedicated_per_source

        self.final_norm = nn.LayerNorm(d_model)
        self.q_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ded_pool_proj = nn.Linear(n_active_sources * d_model, d_model)
        self.horizon_enc = ContinuousHorizonEncoder(n_freqs=16)
        self.horizon_mlp = nn.Sequential(
            nn.Linear(self.horizon_enc.out_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = ContinuousRelativeRoPE(self.head_dim, min_period=0.05, max_period=20.0)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)
        self.head = nn.Linear(d_model, d_out)

    def _decode_single_subset(
        self,
        q_base: Tensor,
        mem_norm: Tensor,
        rel_q: Tensor,
        slot_rel_times: Tensor,
        key_valid_mask: Tensor | None,
        use_timestamps: bool,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_q, _ = q_base.shape
        n_slots = mem_norm.shape[1]
        qn = self.norm_q(q_base)
        kvn = self.norm_kv(mem_norm)

        q = self.q_proj(qn).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)

        if use_timestamps:
            q = self.rope(q, rel_q)
            k = self.rope(k, slot_rel_times)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if key_valid_mask is not None:
            scores = scores.masked_fill(~key_valid_mask.view(1, 1, 1, n_slots), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_w, v.float()).to(q_base.dtype)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)

        hq = q_base + self.out_proj(ctx)
        hq = hq + self.ffn(self.norm_ff(hq))
        return self.head(hq), hq

    def forward(
        self,
        mem: Tensor,  # [B, K, D]
        slot_rel_times: Tensor,  # [B, K]
        rel_q: Tensor,  # [B, Q]
        window_s: float,
        slot_mods: Tensor,  # [K]
        use_timestamps: bool = True,
        no_cross_modal: bool = False,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_q = rel_q.shape
        mem_n = self.final_norm(mem)

        q_init = self.q_token.expand(bsz, n_q, -1)
        if use_timestamps:
            rel_q_norm = rel_q / max(float(window_s), 1e-3)
            h_emb = self.horizon_mlp(self.horizon_enc(rel_q_norm, signed=True).to(mem_n.dtype))
            q_init = q_init + h_emb

        if no_cross_modal:
            # Pure additive per-modality readout with zero nonlinear cross-modal coupling
            preds: list[Tensor] = []
            latents: list[Tensor] = []
            for m in range(self.n_active_sources):
                m_mask = slot_mods == m
                pm, hm = self._decode_single_subset(q_init, mem_n, rel_q, slot_rel_times, m_mask, use_timestamps)
                preds.append(pm)
                latents.append(hm)
            pred = torch.stack(preds, dim=0).mean(dim=0)
            hq = torch.stack(latents, dim=0).mean(dim=0)
            return pred, hq

        # Pool dedicated per-modality summary groups to seed joint cross-modal query representation
        ded_summaries: list[Tensor] = []
        s_per = self.n_dedicated_per_source
        for m in range(self.n_active_sources):
            lo = m * s_per
            hi = (m + 1) * s_per
            ded_summaries.append(mem_n[:, lo:hi, :].mean(dim=1))
        joint_seed = self.ded_pool_proj(torch.cat(ded_summaries, dim=-1)).unsqueeze(1)  # [B, 1, D]
        q_base = q_init + joint_seed
        return self._decode_single_subset(q_base, mem_n, rel_q, slot_rel_times, None, use_timestamps)


class PAEMPartSlotModel(nn.Module):
    """Candidate 1 (`PAEM-PartSlot`): Partitioned Dedicated + Shared Multi-Horizon Perceiver Memory."""

    slot_anchor_fracs: Tensor
    slot_home_mods: Tensor

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 160,
        n_heads: int = 5,
        d_ff: int = 206,
        n_layers_pre: int = 3,
        n_layers_post: int = 3,
        n_dedicated_per_source: int = 4,
        n_shared_slots: int = 12,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_active_sources = len(source_slices) if source_slices else 3
        self.source_slices = source_slices
        self.window_s = float(window_s)
        self.d_model = d_model
        self.n_dedicated_per_source = n_dedicated_per_source
        self.n_dedicated_total = self.n_active_sources * n_dedicated_per_source
        self.n_shared_slots = n_shared_slots
        self.n_slots = self.n_dedicated_total + n_shared_slots
        self.ablate_mode: str | None = None

        # Characteristic relative anchor offsets in [-0.75 * W, 0] for multi-horizon slots
        ded_fracs = torch.linspace(0.0, -0.45, n_dedicated_per_source, dtype=torch.float32).repeat(
            self.n_active_sources
        )
        shared_fracs = torch.linspace(0.0, -0.75, n_shared_slots, dtype=torch.float32)
        self.register_buffer("slot_anchor_fracs", torch.cat([ded_fracs, shared_fracs], dim=0), persistent=False)

        ded_mods = torch.arange(self.n_active_sources, dtype=torch.long).repeat_interleave(n_dedicated_per_source)
        shared_mods = torch.arange(n_shared_slots, dtype=torch.long) % self.n_active_sources
        self.register_buffer("slot_home_mods", torch.cat([ded_mods, shared_mods], dim=0), persistent=False)

        self.tokenizer = AgeConditionedEventTokenizer(d_in=d_in, d_model=d_model, num_sources=16)
        self.slot_queries = nn.Parameter(torch.randn(1, self.n_slots, d_model) * 0.02)

        self.write_init = EventToSlotWriteBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_slots=self.n_slots,
            n_dedicated_per_source=n_dedicated_per_source,
        )
        self.pre_blocks = nn.ModuleList([LatentSelfAttnBlock(d_model, n_heads, d_ff) for _ in range(n_layers_pre)])
        self.write_refresh = EventToSlotWriteBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_slots=self.n_slots,
            n_dedicated_per_source=n_dedicated_per_source,
        )
        self.post_blocks = nn.ModuleList([LatentSelfAttnBlock(d_model, n_heads, d_ff) for _ in range(n_layers_post)])
        self.readout = PAEMQueryReadout(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            d_out=d_out,
            n_active_sources=self.n_active_sources,
            n_dedicated_per_source=n_dedicated_per_source,
        )

    def _build_slot_event_mask(
        self,
        eff_valid: Tensor,  # [B, N]
        src_clean: Tensor,  # [B, N]
        no_modality_id: bool,
        no_cross_modal: bool,
    ) -> Tensor:
        bsz, n_ev = eff_valid.shape
        base_valid = eff_valid.unsqueeze(1).expand(bsz, self.n_slots, n_ev)
        if no_modality_id:
            return base_valid
        if no_cross_modal:
            # Every slot strictly reads only its assigned home modality
            mod_match = src_clean.unsqueeze(1) == self.slot_home_mods.view(1, self.n_slots, 1)
            return base_valid & mod_match

        # Normal partitioned routing: dedicated slots [0..n_ded) strictly filter by modality,
        # while shared slots [n_ded..K) read across all arrived modalities.
        is_shared = torch.arange(self.n_slots, device=eff_valid.device) >= self.n_dedicated_total
        mod_match = src_clean.unsqueeze(1) == self.slot_home_mods.view(1, self.n_slots, 1)
        allowed = mod_match | is_shared.view(1, self.n_slots, 1)
        return base_valid & allowed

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
        if self.ablate_mode not in _VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablate_mode={self.ablate_mode!r}; expected one of {_VALID_ABLATIONS}")

        bsz, n_q = q_times.shape
        zero_anchor = 0.0 * self.readout.head.weight.sum()
        if times.shape[1] == 0:
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32) + zero_anchor
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32) + zero_anchor
            return zp, zh, {"n_valid_events": 0}

        eff_valid, rel_t, age_norm, rel_q, vals_clean, src_clean, w_clean = _prepare_causal_relative_frame(
            times=times,
            vals=vals,
            source_ids=source_ids,
            weights=weights,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            window_s=self.window_s,
        )

        has_obs = eff_valid.any(dim=1)  # [B]
        if not bool(has_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32) + zero_anchor
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32) + zero_anchor
            return zp, zh, {"n_valid_events": 0}

        use_timestamps = self.ablate_mode != "no_timestamps"
        use_age = self.ablate_mode not in ("no_timestamps", "no_age", "no_decay")
        no_modality_id = self.ablate_mode == "no_modality_id"
        no_cross_modal = self.ablate_mode == "no_cross_modal"

        if not use_timestamps:
            rel_t = torch.zeros_like(rel_t)
            age_norm = torch.zeros_like(age_norm)
            rel_q = torch.zeros_like(rel_q)
            w_clean = torch.ones_like(w_clean)

        ev_tokens = self.tokenizer(
            vals_clean=vals_clean,
            src_clean=src_clean,
            age_norm=age_norm,
            eff_valid=eff_valid,
            use_modality_id=not no_modality_id,
            use_age_film=use_age,
        )

        slot_ev_valid = self._build_slot_event_mask(eff_valid, src_clean, no_modality_id, no_cross_modal)
        if use_timestamps and use_age:
            slot_rel_times = (self.slot_anchor_fracs * self.window_s).unsqueeze(0).expand(bsz, -1)
        else:
            slot_rel_times = torch.zeros((bsz, self.n_slots), device=vals.device, dtype=torch.float32)

        slot_attn_mask: Tensor | None = None
        if no_cross_modal:
            slot_attn_mask = self.slot_home_mods.unsqueeze(1) == self.slot_home_mods.unsqueeze(0)

        slots = self.slot_queries.expand(bsz, -1, -1)
        slots, obs_mass_1, attn_1 = self.write_init(
            slots=slots,
            slot_rel_times=slot_rel_times,
            ev_tokens=ev_tokens,
            ev_rel_times=rel_t,
            ev_age_norm=age_norm,
            ev_weights=w_clean,
            slot_ev_valid=slot_ev_valid,
            use_timestamps=use_timestamps,
            use_age=use_age,
            return_attn=return_attn,
        )

        for blk in self.pre_blocks:
            slots = blk(slots, slot_attn_mask=slot_attn_mask)

        slots, obs_mass_2, attn_2 = self.write_refresh(
            slots=slots,
            slot_rel_times=slot_rel_times,
            ev_tokens=ev_tokens,
            ev_rel_times=rel_t,
            ev_age_norm=age_norm,
            ev_weights=w_clean,
            slot_ev_valid=slot_ev_valid,
            use_timestamps=use_timestamps,
            use_age=use_age,
            return_attn=return_attn,
        )

        for blk in self.post_blocks:
            slots = blk(slots, slot_attn_mask=slot_attn_mask)

        pred, h_q = self.readout(
            mem=slots,
            slot_rel_times=slot_rel_times,
            rel_q=rel_q,
            window_s=self.window_s,
            slot_mods=self.slot_home_mods,
            use_timestamps=use_timestamps,
            no_cross_modal=no_cross_modal,
        )

        pred_f = pred.float()
        hq_f = h_q.float()
        if not bool(has_obs.all().item()):
            obs_gate = has_obs.view(bsz, 1, 1).to(torch.float32)
            pred_f = pred_f * obs_gate
            hq_f = hq_f * obs_gate

        aux: dict[str, Any] = {
            "slot_obs_mass": 0.5 * (obs_mass_1.detach() + obs_mass_2.detach()),
        }
        if return_attn and attn_1 is not None and attn_2 is not None:
            aux["attn_weights"] = 0.5 * (attn_1 + attn_2)
        return pred_f, hq_f, aux


# ---------------------------------------------------------------------------
# Candidate 2: PAEM-SoftStageCache (Multi-Stage Gated Persistent Register Cache)
# ---------------------------------------------------------------------------


class SoftStageCacheCell(nn.Module):
    """Recurrent continuous-time stage drift + smooth Gaussian-window observation-mass-gated write."""

    stage_centers: Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_slots: int,
        n_stages: int = 6,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_slots = n_slots
        self.n_stages = n_stages

        # Chronological normalized lookback centers from oldest (1.0 * W) to newest (0.0 * W)
        self.register_buffer(
            "stage_centers",
            torch.linspace(1.0, 0.0, n_stages, dtype=torch.float32),
            persistent=False,
        )
        self.stage_emb = nn.Parameter(torch.randn(n_stages, 1, d_model) * 0.02)

        # Autonomous inter-stage exponential-Euler register propagation
        self.drift_norm = nn.LayerNorm(d_model)
        self.decay_proj = nn.Linear(d_model, d_model)
        self.drift_block = LatentSelfAttnBlock(d_model, n_heads, d_ff)

        # Stage event-to-register cross-attention (k_proj/v_proj computed once across stages!)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = ContinuousRelativeRoPE(self.head_dim, min_period=0.05, max_period=20.0)

        self.measure_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.75, dtype=torch.float32))
        self.null_logit = nn.Parameter(torch.full((1, n_heads, n_slots, 1), -2.0, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim, dtype=torch.float32))
        self.staleness_proj = nn.Linear(3 * n_heads, d_model)

        # Observation-mass-gated register candidate & write gate
        self.cand_norm = nn.LayerNorm(d_model)
        self.cand_ff = SwiGLUFFN(d_model, d_ff)
        self.gate_proj = nn.Linear(2 * d_model + 3 * n_heads, d_model)

    def _compute_smooth_stage_log_weights(self, age_norm: Tensor, use_stage_kernel: bool) -> Tensor:
        """Compute C^inf Lipschitz-smooth stage log-weights [B, S, N] with open persistent tail at s=0."""
        bsz, n_ev = age_norm.shape
        if not use_stage_kernel:
            return torch.zeros((bsz, self.n_stages, n_ev), device=age_norm.device, dtype=torch.float32)

        delta = 1.0 / max(self.n_stages - 1, 1)
        u = age_norm.to(torch.float32).unsqueeze(1)  # [B, 1, N]
        centers = self.stage_centers.view(1, self.n_stages, 1)  # [1, S, 1]

        # Stages 1..S-1: Gaussian bells; Stage 0 (center=1.0): flat plateau for u >= 1.0 so pre-window
        # persistent events during >0.6s blackouts retain full weight without truncation.
        diff = u - centers
        diff_s0 = -torch.clamp(1.0 - age_norm.to(torch.float32), min=0.0).unsqueeze(1)  # [B, 1, N]
        diff = torch.cat([diff_s0, diff[:, 1:, :]], dim=1)
        log_w = -1.0 * (diff / delta).square()
        return torch.clamp(log_w, min=-60.0)

    def forward(
        self,
        mem_init: Tensor,  # [B, K, D]
        ev_tokens: Tensor,  # [B, N, D]
        ev_rel_times: Tensor,  # [B, N] float32
        ev_age_norm: Tensor,  # [B, N] float32
        ev_weights: Tensor,  # [B, N] float32
        slot_ev_valid: Tensor,  # [B, K, N] bool
        window_s: float,
        slot_attn_mask: Tensor | None = None,
        use_timestamps: bool = True,
        use_age: bool = True,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        bsz, n_slots, _ = mem_init.shape
        n_ev = ev_tokens.shape[1]

        # Pre-project event keys/values once for all S stages
        kvn = self.norm_kv(ev_tokens)
        k_ev = self.k_proj(kvn).view(bsz, n_ev, self.n_heads, self.head_dim).transpose(1, 2)
        v_ev = self.v_proj(kvn).view(bsz, n_ev, self.n_heads, self.head_dim).transpose(1, 2)
        if use_timestamps:
            k_ev = self.rope(k_ev, ev_rel_times)

        stage_log_w = self._compute_smooth_stage_log_weights(ev_age_norm, use_timestamps and use_age)
        meas_bias = (
            self.measure_alpha.float() * torch.log(torch.clamp(ev_weights.float(), min=1e-6)).view(bsz, 1, 1, n_ev)
            if use_timestamps
            else 0.0
        )
        null_v_col = self.null_v.double().expand(bsz, self.n_heads, 1, self.head_dim)
        v_ext_64 = torch.cat([v_ev.double(), null_v_col], dim=2)  # [B, H, N+1, Dh]

        delta_norm = 1.0 / max(self.n_stages - 1, 1)
        mem = mem_init
        obs_mass_acc = torch.zeros((bsz, n_slots), device=mem.device, dtype=torch.float32)
        attn_acc: Tensor | None = (
            torch.zeros((bsz, n_slots, n_ev), device=mem.device, dtype=torch.float32) if return_attn else None
        )

        for s in range(self.n_stages):
            if s > 0 and use_timestamps and use_age:
                # Autonomous exponential-Euler continuous-time memory drift across stage step delta_norm
                mn = self.drift_norm(mem)
                alpha = F.softplus(self.decay_proj(mn)).float() + 1e-3  # [B, K, D]
                drift_target = self.drift_block(mem, slot_attn_mask=slot_attn_mask) - mem
                decay = torch.exp(-delta_norm * alpha)
                phi1 = torch.where(
                    delta_norm * alpha > 1e-4,
                    (1.0 - decay) / alpha,
                    torch.full_like(alpha, delta_norm) * (1.0 - 0.5 * delta_norm * alpha),
                )
                mem = (decay * mem.float() + phi1 * drift_target.float()).to(mem.dtype)

            q_in = self.norm_q(mem + self.stage_emb[s].unsqueeze(0))
            q = self.q_proj(q_in).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
            if use_timestamps:
                stage_rel_t = torch.full(
                    (bsz, n_slots),
                    -float(self.stage_centers[s].item()) * float(window_s),
                    device=mem.device,
                    dtype=torch.float32,
                )
                q = self.rope(q, stage_rel_t)

            scores = torch.matmul(q.float(), k_ev.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + stage_log_w[:, s, :].view(bsz, 1, 1, n_ev) + meas_bias
            scores = scores.masked_fill(~slot_ev_valid.unsqueeze(1), float("-inf"))

            null_col = self.null_logit.float().expand(bsz, self.n_heads, n_slots, 1)
            attn_w = F.softmax(torch.cat([scores, null_col], dim=-1), dim=-1)

            read_out = torch.matmul(attn_w.double(), v_ext_64).to(mem.dtype)
            read_out = read_out.transpose(1, 2).contiguous().view(bsz, n_slots, self.d_model)

            obs_mass_h = (1.0 - attn_w[..., n_ev]).float()  # [B, H, K]
            obs_mass_slot = obs_mass_h.mean(dim=1)  # [B, K]
            obs_mass_acc = obs_mass_acc + obs_mass_slot / float(self.n_stages)

            if use_timestamps and use_age:
                attn_ev_64 = attn_w[..., :n_ev].double()
                stage_c = float(self.stage_centers[s].item())
                local_age_64 = (ev_age_norm.double() - stage_c).view(bsz, 1, 1, n_ev)
                mean_age_64 = (attn_ev_64 * local_age_64).sum(dim=-1)
                var_age_64 = (attn_ev_64 * (local_age_64 - mean_age_64.unsqueeze(-1)).square()).sum(dim=-1)
                spread_age = (torch.sqrt(torch.clamp(var_age_64, min=0.0) + 1e-2) - 0.1).float()
                stale_feats = torch.cat([obs_mass_h, mean_age_64.float(), spread_age], dim=1).transpose(1, 2)
                stale_emb = self.staleness_proj(stale_feats.to(mem.dtype))
            else:
                stale_feats = torch.zeros((bsz, n_slots, 3 * self.n_heads), device=mem.device, dtype=torch.float32)
                stale_emb = torch.zeros_like(mem)

            u_cand = self.out_proj(read_out) + stale_emb
            u_cand = u_cand + self.cand_ff(self.cand_norm(u_cand))

            gate_in = torch.cat([mem, u_cand, stale_feats.to(mem.dtype)], dim=-1)
            eff_gate = obs_mass_slot.unsqueeze(-1).to(mem.dtype) * torch.sigmoid(self.gate_proj(gate_in))
            mem = (1.0 - eff_gate) * mem + eff_gate * u_cand

            if attn_acc is not None:
                attn_acc = attn_acc + attn_w[..., :n_ev].mean(dim=1) / float(self.n_stages)

        return mem, obs_mass_acc, attn_acc


class SoftStageQueryReadout(nn.Module):
    """Autonomous multi-substep horizon evolution + register cross-attention readout."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        d_out: int,
        n_active_sources: int = 3,
        n_dedicated_per_source: int = 3,
        n_substeps: int = 4,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_active_sources = n_active_sources
        self.n_dedicated_per_source = n_dedicated_per_source
        self.n_substeps = n_substeps

        self.final_norm = nn.LayerNorm(d_model)
        self.q_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ded_pool_proj = nn.Linear(n_active_sources * d_model, d_model)

        # Autonomous forecast rollout vector field across dt_q = max(q_times - t_now, 0)
        self.vf_norm = nn.LayerNorm(d_model)
        self.decay_q = nn.Linear(d_model, d_model)
        self.rhs_q = SwiGLUFFN(d_model, d_ff)

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = ContinuousRelativeRoPE(self.head_dim, min_period=0.05, max_period=20.0)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)
        self.head = nn.Linear(d_model, d_out)

    def _evolve_and_attend(
        self,
        q_seed: Tensor,  # [B, Q, D]
        mem_n: Tensor,  # [B, K, D]
        rel_q: Tensor,  # [B, Q]
        window_s: float,
        key_mask: Tensor | None,
        use_timestamps: bool,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_q, _ = q_seed.shape
        n_slots = mem_n.shape[1]

        z = q_seed.float()
        if use_timestamps:
            dt_pos = torch.clamp(rel_q, min=0.0, max=20.0) / max(float(window_s), 0.1)
            dt_sub = (dt_pos / float(self.n_substeps)).unsqueeze(-1)  # [B, Q, 1]
            for _ in range(self.n_substeps):
                zn = self.vf_norm(z.to(q_seed.dtype))
                alpha = F.softplus(self.decay_q(zn)).float() + 1e-3
                rhs = self.rhs_q(zn).float()
                decay = torch.exp(-dt_sub * alpha)
                phi1 = torch.where(
                    dt_sub * alpha > 1e-4,
                    (1.0 - decay) / alpha,
                    dt_sub * (1.0 - 0.5 * dt_sub * alpha),
                )
                z = decay * z + phi1 * rhs

        q_cur = z.to(q_seed.dtype)
        qn = self.norm_q(q_cur)
        kvn = self.norm_kv(mem_n)
        q = self.q_proj(qn).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)

        if use_timestamps:
            q = self.rope(q, rel_q)
            zero_slot_t = torch.zeros((bsz, n_slots), device=mem_n.device, dtype=torch.float32)
            k = self.rope(k, zero_slot_t)

        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask.view(1, 1, 1, n_slots), float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn_w, v.float()).to(q_seed.dtype)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)

        hq = q_cur + self.out_proj(ctx)
        hq = hq + self.ffn(self.norm_ff(hq))
        return self.head(hq), hq

    def forward(
        self,
        mem: Tensor,
        rel_q: Tensor,
        window_s: float,
        slot_mods: Tensor,
        use_timestamps: bool = True,
        no_cross_modal: bool = False,
    ) -> tuple[Tensor, Tensor]:
        bsz, n_q = rel_q.shape
        mem_n = self.final_norm(mem)
        q_base = self.q_token.expand(bsz, n_q, -1)

        if no_cross_modal:
            preds: list[Tensor] = []
            latents: list[Tensor] = []
            for m in range(self.n_active_sources):
                m_mask = slot_mods == m
                m_seed = q_base + mem_n[:, m_mask, :].mean(dim=1, keepdim=True)
                pm, hm = self._evolve_and_attend(m_seed, mem_n, rel_q, window_s, m_mask, use_timestamps)
                preds.append(pm)
                latents.append(hm)
            return torch.stack(preds, dim=0).mean(dim=0), torch.stack(latents, dim=0).mean(dim=0)

        s_per = self.n_dedicated_per_source
        ded_list = [mem_n[:, m * s_per : (m + 1) * s_per, :].mean(dim=1) for m in range(self.n_active_sources)]
        q_seed = q_base + self.ded_pool_proj(torch.cat(ded_list, dim=-1)).unsqueeze(1)
        return self._evolve_and_attend(q_seed, mem_n, rel_q, window_s, None, use_timestamps)


class PAEMSoftStageCacheModel(nn.Module):
    """Candidate 2 (`PAEM-SoftStageCache`): Multi-Stage Gated Persistent Register Cache."""

    slot_home_mods: Tensor

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 160,
        n_heads: int = 5,
        d_ff: int = 200,
        n_refine_layers: int = 5,
        n_stages: int = 6,
        n_dedicated_per_source: int = 3,
        n_shared_slots: int = 7,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_active_sources = len(source_slices) if source_slices else 3
        self.source_slices = source_slices
        self.window_s = float(window_s)
        self.d_model = d_model
        self.n_dedicated_per_source = n_dedicated_per_source
        self.n_dedicated_total = self.n_active_sources * n_dedicated_per_source
        self.n_shared_slots = n_shared_slots
        self.n_slots = self.n_dedicated_total + n_shared_slots
        self.ablate_mode: str | None = None

        ded_mods = torch.arange(self.n_active_sources, dtype=torch.long).repeat_interleave(n_dedicated_per_source)
        shared_mods = torch.arange(n_shared_slots, dtype=torch.long) % self.n_active_sources
        self.register_buffer("slot_home_mods", torch.cat([ded_mods, shared_mods], dim=0), persistent=False)

        self.tokenizer = AgeConditionedEventTokenizer(d_in=d_in, d_model=d_model, num_sources=16)
        self.init_registers = nn.Parameter(torch.randn(1, self.n_slots, d_model) * 0.02)
        self.stage_cache = SoftStageCacheCell(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_slots=self.n_slots,
            n_stages=n_stages,
        )
        self.refine_blocks = nn.ModuleList(
            [LatentSelfAttnBlock(d_model, n_heads, d_ff) for _ in range(n_refine_layers)]
        )
        self.readout = SoftStageQueryReadout(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            d_out=d_out,
            n_active_sources=self.n_active_sources,
            n_dedicated_per_source=n_dedicated_per_source,
            n_substeps=4,
        )

    def _build_slot_event_mask(
        self,
        eff_valid: Tensor,
        src_clean: Tensor,
        no_modality_id: bool,
        no_cross_modal: bool,
    ) -> Tensor:
        bsz, n_ev = eff_valid.shape
        base_valid = eff_valid.unsqueeze(1).expand(bsz, self.n_slots, n_ev)
        if no_modality_id:
            return base_valid
        if no_cross_modal:
            return base_valid & (src_clean.unsqueeze(1) == self.slot_home_mods.view(1, self.n_slots, 1))
        is_shared = torch.arange(self.n_slots, device=eff_valid.device) >= self.n_dedicated_total
        mod_match = src_clean.unsqueeze(1) == self.slot_home_mods.view(1, self.n_slots, 1)
        return base_valid & (mod_match | is_shared.view(1, self.n_slots, 1))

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
        if self.ablate_mode not in _VALID_ABLATIONS:
            raise ValueError(f"Unsupported ablate_mode={self.ablate_mode!r}; expected one of {_VALID_ABLATIONS}")

        bsz, n_q = q_times.shape
        zero_anchor = 0.0 * self.readout.head.weight.sum()
        if times.shape[1] == 0:
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32) + zero_anchor
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32) + zero_anchor
            return zp, zh, {"n_valid_events": 0}

        eff_valid, rel_t, age_norm, rel_q, vals_clean, src_clean, w_clean = _prepare_causal_relative_frame(
            times=times,
            vals=vals,
            source_ids=source_ids,
            weights=weights,
            valid_mask=valid_mask,
            q_times=q_times,
            arrival_times=arrival_times,
            window_s=self.window_s,
        )

        has_obs = eff_valid.any(dim=1)
        if not bool(has_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32) + zero_anchor
            zh = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=torch.float32) + zero_anchor
            return zp, zh, {"n_valid_events": 0}

        use_timestamps = self.ablate_mode != "no_timestamps"
        use_age = self.ablate_mode not in ("no_timestamps", "no_age", "no_decay")
        no_modality_id = self.ablate_mode == "no_modality_id"
        no_cross_modal = self.ablate_mode == "no_cross_modal"

        if not use_timestamps:
            rel_t = torch.zeros_like(rel_t)
            age_norm = torch.zeros_like(age_norm)
            rel_q = torch.zeros_like(rel_q)
            w_clean = torch.ones_like(w_clean)

        ev_tokens = self.tokenizer(
            vals_clean=vals_clean,
            src_clean=src_clean,
            age_norm=age_norm,
            eff_valid=eff_valid,
            use_modality_id=not no_modality_id,
            use_age_film=use_age,
        )

        slot_ev_valid = self._build_slot_event_mask(eff_valid, src_clean, no_modality_id, no_cross_modal)
        slot_attn_mask: Tensor | None = None
        if no_cross_modal:
            slot_attn_mask = self.slot_home_mods.unsqueeze(1) == self.slot_home_mods.unsqueeze(0)

        mem, obs_mass, attn_mean = self.stage_cache(
            mem_init=self.init_registers.expand(bsz, -1, -1),
            ev_tokens=ev_tokens,
            ev_rel_times=rel_t,
            ev_age_norm=age_norm,
            ev_weights=w_clean,
            slot_ev_valid=slot_ev_valid,
            window_s=self.window_s,
            slot_attn_mask=slot_attn_mask,
            use_timestamps=use_timestamps,
            use_age=use_age,
            return_attn=return_attn,
        )

        for blk in self.refine_blocks:
            mem = blk(mem, slot_attn_mask=slot_attn_mask)

        pred, h_q = self.readout(
            mem=mem,
            rel_q=rel_q,
            window_s=self.window_s,
            slot_mods=self.slot_home_mods,
            use_timestamps=use_timestamps,
            no_cross_modal=no_cross_modal,
        )

        pred_f = pred.float()
        hq_f = h_q.float()
        if not bool(has_obs.all().item()):
            obs_gate = has_obs.view(bsz, 1, 1).to(torch.float32)
            pred_f = pred_f * obs_gate
            hq_f = hq_f * obs_gate

        aux: dict[str, Any] = {"slot_obs_mass": obs_mass.detach()}
        if return_attn and attn_mean is not None:
            aux["attn_weights"] = attn_mean
        return pred_f, hq_f, aux


# ---------------------------------------------------------------------------
# Scale Configurations & Builder (`2M`, `8M`, `32M`)
# ---------------------------------------------------------------------------

_PARTSLOT_SCALES: dict[str, dict[str, int]] = {
    "2M": {"d_model": 160, "n_heads": 5, "d_ff": 202, "n_layers_pre": 3, "n_layers_post": 3},
    "8M": {"d_model": 320, "n_heads": 10, "d_ff": 414, "n_layers_pre": 3, "n_layers_post": 3},
    "32M": {"d_model": 512, "n_heads": 8, "d_ff": 838, "n_layers_pre": 5, "n_layers_post": 5},
}

_SOFTSTAGE_SCALES: dict[str, dict[str, int]] = {
    "2M": {"d_model": 160, "n_heads": 5, "d_ff": 210, "n_refine_layers": 5},
    "8M": {"d_model": 320, "n_heads": 10, "d_ff": 429, "n_refine_layers": 5},
    "32M": {"d_model": 512, "n_heads": 8, "d_ff": 845, "n_refine_layers": 9},
}


def build_candidate(
    name: str,
    d_in: int = 30,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
    window_s: float = 0.60,
    scale: str = "2M",
) -> nn.Module:
    """Build an Agent E Persistent Asynchronous Event Memory candidate at `2M`, `8M`, or `32M` scale."""
    if name not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown Agent E candidate {name!r}; available: {tuple(CANDIDATE_SPECS)}")
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale {scale!r}; expected one of ('2M', '8M', '32M')")

    slices = tuple(source_slices) if source_slices else ((0, d_in), (0, d_in), (0, d_in))
    if name == "PAEM-PartSlot":
        cfg = _PARTSLOT_SCALES[scale]
        return PAEMPartSlotModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=slices,
            window_s=window_s,
            **cfg,
        )

    cfg = _SOFTSTAGE_SCALES[scale]
    return PAEMSoftStageCacheModel(
        d_in=d_in,
        d_out=d_out,
        source_slices=slices,
        window_s=window_s,
        **cfg,
    )


__all__ = [
    "CANDIDATE_SPECS",
    "PAEMPartSlotModel",
    "PAEMSoftStageCacheModel",
    "build_candidate",
    "count_parameters",
]
