"""Six ~2.00M (+/-5%) architectures for Exp012, including candidate `LMW-Mamba` and `Trans-IndexPE`.

All physical-time calculations, RoPE rotations, local measures, anchor deltas, and autonomous
rollout integrators strictly execute in FP32.
"""

from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from exp011_mve.models import (
    ContinuousTimeRoPE,
    MambaDtLayer,
    TransformerBlock,
    _fp32,
    build_model,
    continuous_sinusoidal_pe,
    count_parameters,
    parallel_linear_scan,
)
from exp011_mve.part2_models import build_part2_model

EXP012_MODELS = (
    "Trans-IndexPE",
    "Trans-CTRoPE",
    "MW-CTAttn",
    "Mamba-Dt",
    "Hybrid-S5-Attn",
    "LMW-Mamba",
)


class DiscreteIndexTransformerModel(nn.Module):
    """Discrete arrival-index positional encoding Transformer (~2.00M params).

    Context encoder uses ONLY discrete arrival index `0, 1, ..., N-1` (ignoring sensor `times`
    and `weights`), while query decoder receives relative forecast horizon `q_times - t_now`
    so the model knows which future horizon is requested without seeing sensor timestamps.
    """

    def __init__(
        self,
        d_in: int = 4,
        d_out: int = 4,
        num_sources: int = 16,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 704,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, use_rope=False, use_measure_bias=False) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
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
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        bsz, n_k, _ = vals.shape
        # Discrete token arrival indices normalized to [0, 10] (completely blind to `times`!)
        idx_pos = torch.arange(n_k, device=vals.device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1) * 0.1
        x = (
            self.val_proj(vals)
            + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
            + continuous_sinusoidal_pe(idx_pos, self.d_model).to(vals.dtype)
        )
        dummy_t = torch.zeros_like(times, dtype=torch.float32)
        for layer in self.layers:
            x = layer(x, dummy_t, valid_mask, None)
        x = self.final_norm(x)

        # Query horizon relative to query slot 0 (t_now)
        t_now = _fp32(q_times[:, :1])
        rel_q = _fp32(q_times) - t_now
        q = self.query_token.expand(bsz, q_times.shape[1], -1) + continuous_sinusoidal_pe(
            rel_q, self.d_model
        ).to(vals.dtype)

        # Guard against all-False valid_mask row
        has_obs = valid_mask.any(dim=1)
        safe_key_padding_mask = ~valid_mask.clone()
        if not bool(has_obs.all().item()):
            safe_key_padding_mask[~has_obs, 0] = False

        h, _ = self.cross_attn(
            self.norm_q(q),
            self.norm_kv(x),
            self.norm_kv(x),
            key_padding_mask=safe_key_padding_mask,
            need_weights=False,
        )
        if not bool(has_obs.all().item()):
            h = torch.where(has_obs.view(bsz, 1, 1), h, torch.zeros_like(h))
        q = q + h
        q = q + self.ff(self.norm_ff(q))
        pred = self.head(q)
        if not bool(has_obs.all().item()):
            pred = torch.where(has_obs.view(bsz, 1, 1), pred, torch.zeros_like(pred))
        return pred, q, {}


class LocalMeasureAnchorCrossAttn(nn.Module):
    """Causal Local Measure-Weighted CT-RoPE Cross-Attention from raw async events to R anchors.

    Guarantees:
      1. Exact arrival-order permutation invariance (zero token-index PE).
      2. Exact global clock-shift invariance (scores depend strictly on `tau_r - t_j` and `w_j`).
      3. Density-bias cancellation via Radon-Nikodym measure bias `alpha_h * log(w_j)`.
      4. Null-prior key/value column (`null_logit`, `null_v`) so empty intervals / empty streams
         (`N=0`) never produce NaNs and explicitly signal observation absence to Mamba-Dt.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, window_s: float = 6.0) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window_s = window_s

        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.rope = ContinuousTimeRoPE(self.head_dim, min_period=0.04, max_period=20.0)
        self.measure_alpha = nn.Parameter(torch.ones(1, n_heads, 1, 1, dtype=torch.float32))
        # Per-head multi-scale causal locality decay rates (from sharp 0.25s local to broad 6.0s global)
        init_decay = torch.log(torch.exp(torch.linspace(0.3, 4.0, n_heads, dtype=torch.float32)) - 1.0)
        self.raw_locality_gamma = nn.Parameter(init_decay.view(1, n_heads, 1, 1))

        # Translation- & permutation-invariant null observation slot
        self.null_logit = nn.Parameter(torch.full((1, n_heads, 1, 1), -1.5, dtype=torch.float32))
        self.null_v = nn.Parameter(torch.zeros(1, n_heads, 1, self.head_dim, dtype=torch.float32))

        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(
        self,
        anchors: Tensor,  # [B, R, D]
        anchor_times: Tensor,  # [B, R] float32
        kv_in: Tensor,  # [B, N, D]
        kv_times: Tensor,  # [B, N] float32
        kv_weights: Tensor,  # [B, N] float32
        kv_valid_mask: Tensor,  # [B, N] bool
    ) -> Tensor:
        bsz, n_r, _ = anchors.shape
        n_k = kv_in.shape[1]

        qn = self.norm_q(anchors)
        kvn = self.norm_kv(kv_in)
        q = self.q_proj(qn).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        q_rot = self.rope.apply(q, anchor_times)
        k_rot = self.rope.apply(k, kv_times)

        scores = torch.matmul(q_rot.float(), k_rot.float().transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal relative age dt_rel = anchor_t - event_t: [B, 1, R, N]
        dt_rel = (_fp32(anchor_times).unsqueeze(-1) - _fp32(kv_times).unsqueeze(1)).unsqueeze(1)
        gamma = F.softplus(self.raw_locality_gamma.float())
        locality_bias = -gamma * (torch.clamp(dt_rel, min=0.0) / max(self.window_s, 1e-3))

        log_w = torch.log(torch.clamp(_fp32(kv_weights), min=1e-6)).view(bsz, 1, 1, n_k)
        scores = scores + self.measure_alpha.float() * log_w + locality_bias

        # Mask out events strictly after anchor_r or padded events
        causal_valid = (dt_rel >= -1e-6) & kv_valid_mask.view(bsz, 1, 1, n_k)
        scores = scores.masked_fill(~causal_valid, -1e9)

        # Append invariant null key-value column so rows with 0 valid events attend cleanly to null_v
        null_col = self.null_logit.float().expand(bsz, self.n_heads, n_r, 1)
        scores_ext = torch.cat([scores, null_col], dim=-1)  # [B, H, R, N+1]
        attn_w = F.softmax(scores_ext, dim=-1)

        null_v_col = self.null_v.float().expand(bsz, self.n_heads, 1, self.head_dim)
        v_ext = torch.cat([v.float(), null_v_col], dim=2)  # [B, H, N+1, Dh]
        out = torch.matmul(attn_w, v_ext).to(anchors.dtype)
        out = out.transpose(1, 2).contiguous().view(bsz, n_r, self.d_model)

        anchors = anchors + self.out_proj(out)
        anchors = anchors + self.ff(self.norm_ff(anchors))
        return anchors


class AutonomousSelectiveRolloutHead(nn.Module):
    """Multi-substep autonomous continuous-time exponential-Euler rollout from `h(t_now)`.

    Integrates nonlinear latent dynamics across arbitrary blackout horizons `dt_q = max(t_q - t_now, 0)`
    using `n_substeps` exact exponential-Euler substeps in FP32, fused with anchor cross-attention.
    """

    def __init__(self, d_model: int, n_heads: int, d_out: int, n_substeps: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_substeps = n_substeps

        # Autonomous nonlinear vector field dz/dt = -alpha(z) * z + rhs(z)
        self.vf_norm = nn.LayerNorm(d_model)
        self.decay_proj = nn.Linear(d_model, d_model)
        self.rhs_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model),
        )

        # Anchor cross-attention for fine local interpolation & recent phase alignment
        self.q_base = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_a = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.rope = ContinuousTimeRoPE(self.head_dim, min_period=0.04, max_period=20.0)
        self.fusion_gate = nn.Sequential(nn.Linear(d_model * 2 + 1, d_model), nn.Sigmoid())
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_out),
        )

    def forward(
        self,
        anchor_states: Tensor,  # [B, R, D]
        anchor_times: Tensor,  # [B, R] float32 (anchor_times[:, -1] == t_now)
        q_times: Tensor,  # [B, Q] float32
    ) -> tuple[Tensor, Tensor]:
        bsz, n_q = q_times.shape
        t_now = _fp32(anchor_times[:, -1:])  # [B, 1]
        dt_total = torch.clamp(_fp32(q_times) - t_now, min=0.0, max=20.0)  # [B, Q]
        dt_sub = (dt_total / float(self.n_substeps)).unsqueeze(-1)  # [B, Q, 1]

        # Start autonomous rollout for every query from the integrated current state h(t_now)
        z = anchor_states[:, -1:, :].float().expand(bsz, n_q, self.d_model).contiguous()
        for _ in range(self.n_substeps):
            zn = self.vf_norm(z)
            alpha = F.softplus(self.decay_proj(zn)) + 1e-3  # [B, Q, D] > 0
            rhs = self.rhs_mlp(zn)
            decay = torch.exp(-dt_sub * alpha)
            phi1 = torch.where(dt_sub * alpha > 1e-4, (1.0 - decay) / alpha, dt_sub * (1.0 - 0.5 * dt_sub * alpha))
            z = decay * z + phi1 * rhs

        # Cross-attend from evolved query state + CT-RoPE(q_times) back to chronological anchors
        q_in = self.norm_q(z.to(anchor_states.dtype) + self.q_base)
        a_in = self.norm_a(anchor_states)
        n_r = anchor_states.shape[1]
        q = self.q_proj(q_in).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(a_in).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(a_in).view(bsz, n_r, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.rope.apply(q, q_times)
        k = self.rope.apply(k, anchor_times)

        ctx = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)

        dt_feat = torch.log1p(dt_total).unsqueeze(-1)
        gate = self.fusion_gate(torch.cat([z, ctx, dt_feat], dim=-1))
        h_q = (gate * z + (1.0 - gate) * ctx).to(anchor_states.dtype)
        return self.out_mlp(h_q), h_q


class LMWMambaModel(nn.Module):
    """Candidate Decoupled Hybrid (`LMW-Mamba`, ~2.00M params):
    2 x Local Measure-Weighted CT-RoPE Anchor Cross-Attn -> 2 x Selective Mamba-Dt -> 8-step Rollout.
    """

    def __init__(
        self,
        d_in: int = 4,
        d_out: int = 4,
        num_sources: int = 16,
        d_model: int = 180,
        n_heads: int = 6,
        d_ff: int = 540,
        d_inner: int = 360,
        d_state: int = 16,
        n_anchors: int = 64,
        window_s: float = 6.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_anchors = n_anchors
        self.window_s = window_s

        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        # Learnable relative-anchor slot embeddings (relative to t_now, preserving global shift invariance!)
        self.anchor_queries = nn.Parameter(torch.randn(1, n_anchors, d_model) * 0.02)

        self.lmw_blocks = nn.ModuleList(
            [LocalMeasureAnchorCrossAttn(d_model, n_heads, d_ff, window_s=window_s) for _ in range(2)]
        )
        self.mamba_layers = nn.ModuleList([MambaDtLayer(d_model, d_inner, d_state) for _ in range(2)])
        self.final_norm = nn.LayerNorm(d_model)
        self.rollout_head = AutonomousSelectiveRolloutHead(d_model, n_heads, d_out, n_substeps=8)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        bsz = times.shape[0]
        has_obs = valid_mask.any(dim=1)
        if not bool(has_obs.any().item()):
            d_out = self.rollout_head.out_mlp[-1].out_features
            z_p = torch.zeros((bsz, q_times.shape[1], d_out), device=q_times.device, dtype=torch.float32)
            z_h = torch.zeros((bsz, q_times.shape[1], self.d_model), device=q_times.device, dtype=torch.float32)
            return z_p, z_h, {}

        # Anchor grid strictly relative to t_now = q_times[:, 0]
        t_now = _fp32(q_times[:, 0])  # [B]
        rel_offsets = torch.linspace(-self.window_s, 0.0, self.n_anchors, device=times.device, dtype=torch.float32)
        anchor_times = t_now.unsqueeze(1) + rel_offsets.unsqueeze(0)  # [B, R]
        dt_anchor = torch.full(
            (bsz, self.n_anchors),
            self.window_s / max(self.n_anchors - 1, 1),
            device=times.device,
            dtype=torch.float32,
        )
        anchor_valid = torch.ones((bsz, self.n_anchors), device=times.device, dtype=torch.bool)

        kv = self.val_proj(vals) + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        anchors = self.anchor_queries.expand(bsz, -1, -1)
        for blk in self.lmw_blocks:
            anchors = blk(anchors, anchor_times, kv, times, weights, valid_mask)

        for mamba in self.mamba_layers:
            anchors = mamba(anchors, dt_anchor, anchor_valid)

        anchors = self.final_norm(anchors)
        pred, h_q = self.rollout_head(anchors, anchor_times, q_times)

        if not bool(has_obs.all().item()):
            pred = torch.where(has_obs.view(bsz, 1, 1), pred, torch.zeros_like(pred))
            h_q = torch.where(has_obs.view(bsz, 1, 1), h_q, torch.zeros_like(h_q))
        return pred, h_q, {}


class FastExactMambaScanFn(torch.autograd.Function):
    """Exact 2-level Blelloch forward & reverse-adjoint backward with zero 4D [B, N, Di, Ds] storage."""

    @staticmethod
    def forward(
        ctx: Any,
        u_f: Tensor,
        delta_eff: Tensor,
        b_sel: Tensor,
        c_sel: Tensor,
        valid_mask: Tensor,
        a_neg: Tensor,
    ) -> Tensor:
        bsz, n, di = u_f.shape
        ds = a_neg.shape[1]
        d_flat = di * ds
        k = 16
        n_blocks = (n + k - 1) // k
        n_pad = n_blocks * k
        pad_len = n_pad - n

        if pad_len > 0:
            delta_p = F.pad(delta_eff, (0, 0, 0, pad_len))
            u_p = F.pad(u_f, (0, 0, 0, pad_len))
            b_p = F.pad(b_sel, (0, 0, 0, pad_len))
            c_p = F.pad(c_sel, (0, 0, 0, pad_len))
            m_p = F.pad(valid_mask, (0, pad_len), value=False)
        else:
            delta_p, u_p, b_p, c_p, m_p = delta_eff, u_f, b_sel, c_sel, valid_mask

        m_f = m_p.to(torch.float32).unsqueeze(-1)
        dt_m = (delta_p * m_f).view(bsz, n_blocks, k, di)
        du_m = (delta_p * u_p * m_f).view(bsz, n_blocks, k, di)
        b_blk_in = b_p.view(bsz, n_blocks, k, ds)
        c_blk_in = c_p.view(bsz, n_blocks, k, ds)

        a_view = a_neg.view(1, 1, di, ds)
        sig = torch.cumsum(dt_m, dim=2)
        a_blk = torch.exp(sig[:, :, -1, :].unsqueeze(-1) * a_view)

        b_blk = torch.zeros((bsz, n_blocks, di, ds), dtype=torch.float32, device=u_f.device)
        for j in range(k):
            a_j = torch.exp(dt_m[:, :, j, :].unsqueeze(-1) * a_view)
            b_blk = a_j * b_blk + du_m[:, :, j, :].unsqueeze(-1) * b_blk_in[:, :, j, :].unsqueeze(2)

        h_end = parallel_linear_scan(
            a_blk.reshape(bsz, n_blocks, d_flat),
            b_blk.reshape(bsz, n_blocks, d_flat),
        ).reshape(bsz, n_blocks, di, ds)

        h_zero = torch.zeros((bsz, 1, di, ds), dtype=torch.float32, device=u_f.device)
        h_in = torch.cat([h_zero, h_end[:, :-1]], dim=1)

        h_cur = h_in
        y_steps = []
        for j in range(k):
            a_j = torch.exp(dt_m[:, :, j, :].unsqueeze(-1) * a_view)
            h_cur = a_j * h_cur + du_m[:, :, j, :].unsqueeze(-1) * b_blk_in[:, :, j, :].unsqueeze(2)
            y_steps.append((h_cur * c_blk_in[:, :, j, :].unsqueeze(2)).sum(dim=-1))

        ctx.save_for_backward(u_f, delta_eff, b_sel, c_sel, valid_mask, a_neg, h_in)
        return torch.stack(y_steps, dim=2).reshape(bsz, n_pad, di)[:, :n, :]

    @staticmethod
    def backward(ctx: Any, grad_y: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, None, Tensor]:
        u_f, delta_eff, b_sel, c_sel, valid_mask, a_neg, h_in = ctx.saved_tensors
        bsz, n, di = u_f.shape
        ds = a_neg.shape[1]
        d_flat = di * ds
        k = 16
        n_blocks = (n + k - 1) // k
        n_pad = n_blocks * k
        pad_len = n_pad - n

        if pad_len > 0:
            delta_p = F.pad(delta_eff, (0, 0, 0, pad_len))
            u_p = F.pad(u_f, (0, 0, 0, pad_len))
            b_p = F.pad(b_sel, (0, 0, 0, pad_len))
            c_p = F.pad(c_sel, (0, 0, 0, pad_len))
            gy_p = F.pad(grad_y.float(), (0, 0, 0, pad_len))
            m_p = F.pad(valid_mask, (0, pad_len), value=False)
        else:
            delta_p, u_p, b_p, c_p, gy_p, m_p = delta_eff, u_f, b_sel, c_sel, grad_y.float(), valid_mask

        m_f = m_p.to(torch.float32).unsqueeze(-1)
        dt_flat = delta_p * m_f
        dt_next_flat = torch.cat(
            [dt_flat[:, 1:, :], torch.zeros((bsz, 1, di), dtype=torch.float32, device=u_f.device)], dim=1
        )

        dt_m = dt_flat.view(bsz, n_blocks, k, di)
        dt_next_m = dt_next_flat.view(bsz, n_blocks, k, di)
        u_m = u_p.view(bsz, n_blocks, k, di)
        m_m = m_f.view(bsz, n_blocks, k, 1)
        b_m = b_p.view(bsz, n_blocks, k, ds)
        c_m = c_p.view(bsz, n_blocks, k, ds)
        gy_m = gy_p.view(bsz, n_blocks, k, di)

        a_view = a_neg.view(1, 1, di, ds)

        sig_rev = torch.cumsum(dt_next_m, dim=2)
        a_blk_rev = torch.exp(sig_rev[:, :, -1, :].unsqueeze(-1) * a_view)

        psi_blk_local = torch.zeros((bsz, n_blocks, di, ds), dtype=torch.float32, device=u_f.device)
        for j in range(k - 1, -1, -1):
            a_next_j = torch.exp(dt_next_m[:, :, j, :].unsqueeze(-1) * a_view)
            psi_blk_local = gy_m[:, :, j, :].unsqueeze(-1) * c_m[:, :, j, :].unsqueeze(2) + a_next_j * psi_blk_local

        a_blk_flip = torch.flip(a_blk_rev, dims=[1])
        b_blk_flip = torch.flip(psi_blk_local, dims=[1])
        psi_start_flip = parallel_linear_scan(
            a_blk_flip.reshape(bsz, n_blocks, d_flat),
            b_blk_flip.reshape(bsz, n_blocks, d_flat),
        ).reshape(bsz, n_blocks, di, ds)
        psi_start = torch.flip(psi_start_flip, dims=[1])
        psi_zero = torch.zeros((bsz, 1, di, ds), dtype=torch.float32, device=u_f.device)
        psi_after_block = torch.cat([psi_start[:, 1:], psi_zero], dim=1)

        h_prev_list = []
        h_cur = h_in
        a_j_list = []
        for j in range(k):
            h_prev_list.append(h_cur)
            a_j = torch.exp(dt_m[:, :, j, :].unsqueeze(-1) * a_view)
            a_j_list.append(a_j)
            h_cur = a_j * h_cur + (dt_m[:, :, j, :] * u_m[:, :, j, :]).unsqueeze(-1) * b_m[:, :, j, :].unsqueeze(2)

        gu_steps, gdt_steps, gb_steps, gc_steps = [], [], [], []
        ga_neg = torch.zeros((di, ds), dtype=torch.float32, device=u_f.device)
        psi_next = psi_after_block

        for j in range(k - 1, -1, -1):
            a_next_j = torch.exp(dt_next_m[:, :, j, :].unsqueeze(-1) * a_view)
            psi_j = gy_m[:, :, j, :].unsqueeze(-1) * c_m[:, :, j, :].unsqueeze(2) + a_next_j * psi_next
            psi_next = psi_j

            h_prev_j = h_prev_list[j]
            a_j = a_j_list[j]
            h_j = a_j * h_prev_j + (dt_m[:, :, j, :] * u_m[:, :, j, :]).unsqueeze(-1) * b_m[:, :, j, :].unsqueeze(2)

            gc_j = (gy_m[:, :, j, :].unsqueeze(-1) * h_j).sum(dim=2)
            psi_b = (psi_j * b_m[:, :, j, :].unsqueeze(2)).sum(dim=-1)
            mask_j = m_m[:, :, j, :]
            gu_j = mask_j * dt_m[:, :, j, :] * psi_b

            ah_term = psi_j * a_j * h_prev_j
            gdt_j = mask_j * (u_m[:, :, j, :] * psi_b + (ah_term * a_view).sum(dim=-1))

            du_j = (dt_m[:, :, j, :] * u_m[:, :, j, :]).unsqueeze(-1)
            gb_j = (psi_j * du_j).sum(dim=2)

            ga_neg = ga_neg + (ah_term * dt_m[:, :, j, :].unsqueeze(-1)).sum(dim=(0, 1))

            gu_steps.append(gu_j)
            gdt_steps.append(gdt_j)
            gb_steps.append(gb_j)
            gc_steps.append(gc_j)

        gu = torch.stack(gu_steps[::-1], dim=2).reshape(bsz, n_pad, di)[:, :n, :]
        gdt = torch.stack(gdt_steps[::-1], dim=2).reshape(bsz, n_pad, di)[:, :n, :]
        gb = torch.stack(gb_steps[::-1], dim=2).reshape(bsz, n_pad, ds)[:, :n, :]
        gc = torch.stack(gc_steps[::-1], dim=2).reshape(bsz, n_pad, ds)[:, :n, :]
        return gu, gdt, gb, gc, None, ga_neg


def _chunked_mamba_dt_layer_forward(self: MambaDtLayer, x: Tensor, dt: Tensor, valid_mask: Tensor) -> Tensor:
    """VRAM-safe & 5x-faster exact analytic-adjoint Blelloch scan forward for MambaDtLayer."""
    xz = self.in_proj(self.norm(x))
    u, z_gate = xz.chunk(2, dim=-1)
    u_f = F.silu(u).float()

    dt_phys = torch.clamp(_fp32(dt), min=1e-5, max=20.0).unsqueeze(-1)
    delta_eff = dt_phys * F.softplus(self.dt_proj(u_f))
    a_neg = -torch.exp(self.a_log.float())
    b_sel = self.b_proj(u_f)
    c_sel = self.c_proj(u_f)

    y_scan = FastExactMambaScanFn.apply(u_f, delta_eff, b_sel, c_sel, valid_mask, a_neg)
    y = y_scan + u_f * self.d_skip.float()
    y = y * F.silu(z_gate.float())
    return x + self.out_proj(y.to(x.dtype))


def patch_mamba_dt_layers_chunked(model: nn.Module) -> nn.Module:
    """Bind exact chunked associative scan onto MambaDtLayer instances without altering parameters."""
    for mod in model.modules():
        if isinstance(mod, MambaDtLayer):
            mod.forward = types.MethodType(_chunked_mamba_dt_layer_forward, mod)  # type: ignore[method-assign]
    return model


def build_exp012_model(name: str, d_in: int = 4, d_out: int = 4, num_sources: int = 16) -> nn.Module:
    if name == "Trans-IndexPE":
        return DiscreteIndexTransformerModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656)
    if name in ("Trans-CTRoPE", "MW-CTAttn", "Mamba-Dt"):
        mod = build_model(name, d_in=d_in, d_out=d_out, num_sources=num_sources)
        return patch_mamba_dt_layers_chunked(mod)
    if name == "Hybrid-S5-Attn":
        return build_part2_model("Hybrid-S5-Attn", d_in=d_in, d_out=d_out, num_sources=num_sources)
    if name == "LMW-Mamba":
        mod = LMWMambaModel(
            d_in,
            d_out,
            num_sources,
            d_model=192,
            n_heads=6,
            d_ff=644,
            d_inner=384,
            d_state=16,
            n_anchors=64,
            window_s=6.0,
        )
        return patch_mamba_dt_layers_chunked(mod)
    raise ValueError(f"Unknown Exp012 model: {name}")


__all__ = ["EXP012_MODELS", "LMWMambaModel", "DiscreteIndexTransformerModel", "build_exp012_model", "count_parameters"]
