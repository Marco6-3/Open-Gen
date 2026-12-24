"""Competitive baseline model families for Exp011 (MVE-1, MVE-2, MVE-6).

All 9 models are calibrated to 2.0M +/- 5% parameters (1.90M - 2.10M) and strictly enforce
FP32 arithmetic for all timestamps, time intervals dt, CT-RoPE phases, SSM matrix exponentials,
and continuous-time Kalman updates (OPEN_GEN_RESEARCH_REPORT.md Section 7.3.2).

Model Registry:
  Family A (H1): Trans-AbsPE, Trans-Time2Vec, Trans-CTRoPE
  Family B (H2): STraTS-Triplet, EventGate-Trans
  Family C (H3): mTAN, MW-CTAttn
  Family D (H4): S5-VarDt, Mamba-Dt
  Family E (H5): CRU
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ---------------------------------------------------------------------------
# Strict FP32 Continuous-Time Primitives
# ---------------------------------------------------------------------------

def _fp32(x: Tensor) -> Tensor:
    return x.to(torch.float32)


def continuous_sinusoidal_pe(times: Tensor, d_model: int, min_period: float = 0.05, max_period: float = 20.0) -> Tensor:
    """Continuous sinusoidal absolute time encoding in FP32."""
    t = _fp32(times).unsqueeze(-1)  # [B, N, 1]
    half = d_model // 2
    exps = torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
    periods = min_period * ((max_period / min_period) ** exps)
    omega = (2.0 * math.pi) / periods  # [half]
    angles = t * omega  # [B, N, half]
    pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
    if pe.shape[-1] < d_model:
        pe = F.pad(pe, (0, d_model - pe.shape[-1]))
    return pe


class Time2Vec(nn.Module):
    """Learnable linear + periodic continuous time representation (Kazemi et al. 2019) in FP32."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.w0 = nn.Parameter(torch.randn(1, dtype=torch.float32) * 0.1)
        self.b0 = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        freqs = torch.logspace(-1.0, 1.5, d_model - 1, dtype=torch.float32)
        self.w = nn.Parameter(freqs)
        self.b = nn.Parameter(torch.zeros(d_model - 1, dtype=torch.float32))

    def forward(self, times: Tensor) -> Tensor:
        t = _fp32(times).unsqueeze(-1)
        lin = t * self.w0.float() + self.b0.float()
        per = torch.sin(t * self.w.float() + self.b.float())
        return torch.cat([lin, per], dim=-1)


class ContinuousTimeRoPE(nn.Module):
    """Continuous physical-time Rotary Position Embedding (FP32 phase computation).

    Satisfies strict time-translation invariance: R(t_i)^T R(t_j) = R(t_j - t_i).
    """

    omega: Tensor

    def __init__(self, head_dim: int, min_period: float = 0.05, max_period: float = 20.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0
        half = head_dim // 2
        exps = torch.arange(half, dtype=torch.float64) / max(half - 1, 1)
        periods = min_period * ((max_period / min_period) ** exps)
        omega = (2.0 * math.pi / periods).to(torch.float32)
        self.register_buffer("omega", omega, persistent=False)

    def apply(self, x: Tensor, times: Tensor) -> Tensor:
        """Apply continuous RoPE to x: [B, H, N, Dh] using times: [B, N] in FP32."""
        orig_dtype = x.dtype
        t = _fp32(times)  # [B, N]
        angles = t.unsqueeze(-1) * self.omega.view(1, 1, -1)  # [B, N, Dh/2]
        cos = torch.cos(angles).unsqueeze(1)  # [B, 1, N, Dh/2]
        sin = torch.sin(angles).unsqueeze(1)
        x_f = x.float()
        half = x_f.shape[-1] // 2
        x1, x2 = x_f[..., :half], x_f[..., half:]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.cat([out1, out2], dim=-1).to(orig_dtype)


# ---------------------------------------------------------------------------
# Attention Blocks (Standard, CT-RoPE, Measure-Weighted CT-Attn)
# ---------------------------------------------------------------------------

class MultiHeadTimeAttention(nn.Module):
    """Multi-head self/cross attention supporting optional CT-RoPE and Measure Weighting."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        use_rope: bool = False,
        use_measure_bias: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.use_measure_bias = use_measure_bias
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        if use_rope:
            self.rope = ContinuousTimeRoPE(self.head_dim)
        if use_measure_bias:
            # Learnable measure scaling initialized at 1.0 (exact Radon-Nikodym quadrature)
            self.measure_alpha = nn.Parameter(torch.ones(1, n_heads, 1, 1, dtype=torch.float32))

    def forward(
        self,
        q_in: Tensor,
        kv_in: Tensor,
        q_times: Tensor,
        kv_times: Tensor,
        kv_valid_mask: Tensor,
        kv_weights: Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        bsz, n_q, _ = q_in.shape
        n_k = kv_in.shape[1]

        q = self.q_proj(q_in).view(bsz, n_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, n_k, self.n_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            q = self.rope.apply(q, q_times)
            k = self.rope.apply(k, kv_times)

        # Build float32 additive mask / measure bias
        attn_bias = torch.zeros((bsz, self.n_heads, n_q, n_k), device=q.device, dtype=torch.float32)
        if self.use_measure_bias and kv_weights is not None:
            log_w = torch.log(torch.clamp(_fp32(kv_weights), min=1e-6))  # [B, N_k]
            attn_bias = attn_bias + self.measure_alpha.float() * log_w.view(bsz, 1, 1, n_k)

        invalid = (~kv_valid_mask).view(bsz, 1, 1, n_k)
        attn_bias = attn_bias.masked_fill(invalid, -1e9)

        if return_attn:
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores = scores + attn_bias
            attn_w = F.softmax(scores, dim=-1)
            out = torch.matmul(attn_w, v.float()).to(q.dtype)
            attn_mean = attn_w.mean(dim=1)  # [B, Q, K]
        else:
            out = F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(),
                attn_mask=attn_bias,
                dropout_p=self.dropout if self.training else 0.0,
            ).to(q.dtype)
            attn_mean = None

        out = out.transpose(1, 2).contiguous().view(bsz, n_q, self.d_model)
        return self.out_proj(out), attn_mean


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with optional CT-RoPE and Measure Weighting."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        use_rope: bool = False,
        use_measure_bias: bool = False,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadTimeAttention(d_model, n_heads, use_rope=use_rope, use_measure_bias=use_measure_bias)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(
        self,
        x: Tensor,
        times: Tensor,
        valid_mask: Tensor,
        weights: Tensor | None = None,
    ) -> Tensor:
        h, _ = self.attn(self.norm1(x), self.norm1(x), times, times, valid_mask, weights, return_attn=False)
        x = x + h
        x = x + self.ff(self.norm2(x))
        return x


class QueryCrossAttnDecoder(nn.Module):
    """Decodes arbitrary continuous query times t_query from encoded context."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        d_out: int,
        time_mode: str = "ctrope",  # abspe | time2vec | ctrope | mw_ctrope
    ) -> None:
        super().__init__()
        self.time_mode = time_mode
        use_rope = time_mode in ("ctrope", "mw_ctrope")
        use_mw = time_mode == "mw_ctrope"
        self.query_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        if time_mode == "time2vec":
            self.t2v = Time2Vec(d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadTimeAttention(d_model, n_heads, use_rope=use_rope, use_measure_bias=use_mw)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.head = nn.Linear(d_model, d_out)

    def forward(
        self,
        ctx: Tensor,
        ctx_times: Tensor,
        ctx_valid_mask: Tensor,
        ctx_weights: Tensor | None,
        q_times: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        bsz, n_q = q_times.shape
        q = self.query_token.expand(bsz, n_q, -1)
        if self.time_mode == "abspe":
            q = q + continuous_sinusoidal_pe(q_times, q.shape[-1]).to(q.dtype)
        elif self.time_mode == "time2vec":
            q = q + self.t2v(q_times).to(q.dtype)

        h, attn_w = self.cross_attn(
            self.norm_q(q),
            self.norm_kv(ctx),
            q_times,
            ctx_times,
            ctx_valid_mask,
            ctx_weights,
            return_attn=return_attn,
        )
        q = q + h
        q = q + self.ff(self.norm_ff(q))
        pred = self.head(q)
        return pred, q, attn_w


# ---------------------------------------------------------------------------
# Family A (H1) & Family C (MW-CTAttn): Transformer Backbones
# ---------------------------------------------------------------------------

class AsyncTransformerModel(nn.Module):
    """Unified Transformer family: Trans-AbsPE, Trans-Time2Vec, Trans-CTRoPE, MW-CTAttn."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 704,
        time_mode: str = "ctrope",  # abspe | time2vec | ctrope | mw_ctrope
    ) -> None:
        super().__init__()
        self.time_mode = time_mode
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        if time_mode == "time2vec":
            self.t2v = Time2Vec(d_model)
        use_rope = time_mode in ("ctrope", "mw_ctrope")
        use_mw = time_mode == "mw_ctrope"
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_rope=use_rope, use_measure_bias=use_mw)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = QueryCrossAttnDecoder(d_model, n_heads, d_ff, d_out, time_mode=time_mode)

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
        x = self.val_proj(vals) + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        if self.time_mode == "abspe":
            x = x + continuous_sinusoidal_pe(times, x.shape[-1]).to(x.dtype)
        elif self.time_mode == "time2vec":
            x = x + self.t2v(times).to(x.dtype)

        for layer in self.layers:
            x = layer(x, times, valid_mask, weights)
        x = self.final_norm(x)
        pred, h_q, attn_w = self.decoder(x, times, valid_mask, weights, q_times, return_attn=return_attn)
        aux: dict[str, Any] = {}
        if attn_w is not None:
            aux["attn_weights"] = attn_w
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Family B (H2): STraTS-Triplet (CVE) & EventGate-Trans (Delta-Gated Frontend)
# ---------------------------------------------------------------------------

class STraTSTripletModel(nn.Module):
    """STraTS-style Continuous Value Embedding (CVE) for (t, source_id, val) triplets."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 640,
    ) -> None:
        super().__init__()
        self.cve_time = nn.Sequential(nn.Linear(1, d_model), nn.Tanh(), nn.Linear(d_model, d_model))
        self.cve_val = nn.Sequential(nn.Linear(d_in, d_model), nn.Tanh(), nn.Linear(d_model, d_model))
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_rope=False, use_measure_bias=False)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = QueryCrossAttnDecoder(d_model, n_heads, d_ff, d_out, time_mode="abspe")
        self.q_cve_time = nn.Sequential(nn.Linear(1, d_model), nn.Tanh(), nn.Linear(d_model, d_model))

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
        t_in = _fp32(times).unsqueeze(-1)
        x = (
            self.cve_time(t_in)
            + self.cve_val(vals)
            + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        )
        for layer in self.layers:
            x = layer(x, times, valid_mask, None)
        x = self.final_norm(x)
        pred, h_q, attn_w = self.decoder(x, times, valid_mask, None, q_times, return_attn=return_attn)
        aux: dict[str, Any] = {}
        if attn_w is not None:
            aux["attn_weights"] = attn_w
        return pred, h_q, aux


class EventGateTransModel(nn.Module):
    """H2 Delta-Gated Event Compressor frontend + CT-RoPE Transformer backbone.

    Computes learned information-gain / delta-change gate per token to suppress
    redundant high-frequency tokens (and top-k / soft-gate compression) before attention.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 672,
    ) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        # Delta-event salience scorer: takes [val, delta_val, log_dt] -> salience logit
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_in * 2 + 1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_rope=True, use_measure_bias=False)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = QueryCrossAttnDecoder(d_model, n_heads, d_ff, d_out, time_mode="ctrope")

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
        # Compute local finite difference delta_val and log_dt in FP32
        dv = torch.zeros_like(vals)
        dv[:, 1:] = vals[:, 1:] - vals[:, :-1]
        dt = torch.zeros_like(times, dtype=torch.float32)
        dt[:, 1:] = torch.clamp(_fp32(times[:, 1:]) - _fp32(times[:, :-1]), min=1e-5)
        dt[:, 0] = 1.0
        log_dt = torch.log(dt).unsqueeze(-1)
        gate_in = torch.cat([vals.float(), dv.float(), log_dt], dim=-1)
        salience = torch.sigmoid(self.gate_mlp(gate_in))  # [B, N, 1]

        x = (
            self.val_proj(vals)
            + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        ) * salience.to(vals.dtype)

        # Hard-drop bottom-salience redundant tokens when sequence is very long (>128)
        # while keeping differentiable straight-through scaling
        if x.shape[1] > 128:
            k_keep = min(128, x.shape[1])
            s_score = salience.squeeze(-1).masked_fill(~valid_mask, -1e9)
            topk_idx = torch.topk(s_score, k=k_keep, dim=1, sorted=False).indices
            topk_idx, _ = torch.sort(topk_idx, dim=1)
            batch_idx = torch.arange(x.shape[0], device=x.device).unsqueeze(-1)
            x = x[batch_idx, topk_idx]
            times_kept = times[batch_idx, topk_idx]
            mask_kept = valid_mask[batch_idx, topk_idx]
        else:
            times_kept = times
            mask_kept = valid_mask

        for layer in self.layers:
            x = layer(x, times_kept, mask_kept, None)
        x = self.final_norm(x)
        pred, h_q, attn_w = self.decoder(x, times_kept, mask_kept, None, q_times, return_attn=return_attn)
        aux: dict[str, Any] = {"mean_gate": float(salience.mean().item())}
        if attn_w is not None and x.shape[1] == valid_mask.shape[1]:
            aux["attn_weights"] = attn_w
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Family C (H3): mTAN (Multi-Time Attention Network, Shukla & Marlin ICLR 2021)
# ---------------------------------------------------------------------------

class MTANModel(nn.Module):
    """Multi-Time Attention Network: maps irregular observations onto R reference time points
    using purely time-driven multi-head attention, followed by latent Transformer + query readout.
    """

    ref_times: Tensor

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 672,
        n_ref: int = 64,
        t_max: float = 10.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.register_buffer("ref_times", torch.linspace(0.0, t_max, n_ref, dtype=torch.float32))
        self.t2v = Time2Vec(d_model)
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.mtan_q = nn.Linear(d_model, d_model)
        self.mtan_k = nn.Linear(d_model, d_model)
        self.mtan_out = nn.Linear(d_model, d_model)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_rope=False, use_measure_bias=False)
            for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = QueryCrossAttnDecoder(d_model, n_heads, d_ff, d_out, time_mode="time2vec")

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
        ref_t = self.ref_times.unsqueeze(0).expand(bsz, -1)  # [B, R]
        # Pure time-driven multi-head cross-attention from ref_t -> times
        tq_emb = self.mtan_q(self.t2v(ref_t)).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)
        tk_emb = self.mtan_k(self.t2v(times)).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)
        v_emb = (
            self.val_proj(vals)
            + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        ).view(bsz, -1, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(tq_emb.float(), tk_emb.float().transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill((~valid_mask).view(bsz, 1, 1, -1), -1e9)
        w = F.softmax(scores, dim=-1)
        z = torch.matmul(w, v_emb.float()).transpose(1, 2).contiguous().view(bsz, -1, self.d_model)
        z = self.mtan_out(z)

        ref_mask = torch.ones((bsz, ref_t.shape[1]), device=times.device, dtype=torch.bool)
        for layer in self.layers:
            z = layer(z, ref_t, ref_mask, None)
        z = self.final_norm(z)
        pred, h_q, _ = self.decoder(z, ref_t, ref_mask, None, q_times, return_attn=False)
        aux: dict[str, Any] = {}
        if return_attn:
            aux["attn_weights"] = w.mean(dim=1)  # [B, R, N]
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Family D (H4): Parallel Associative Scan + S5-VarDt + Mamba-Dt
# ---------------------------------------------------------------------------

def parallel_linear_scan(a: Tensor, b: Tensor) -> Tensor:
    """Exact O(log N) parallel associative scan for h_k = a_k * h_{k-1} + b_k.

    Works on both real float32 and complex64 tensors of shape [B, N, D].
    """
    n = a.shape[1]
    a_cur = a
    b_cur = b
    step = 1
    while step < n:
        a_prev = a_cur[:, :-step]
        b_prev = b_cur[:, :-step]
        a_next = a_cur[:, step:]
        b_next = b_cur[:, step:]
        new_b = a_next * b_prev + b_next
        new_a = a_next * a_prev
        a_cur = torch.cat([a_cur[:, :step], new_a], dim=1)
        b_cur = torch.cat([b_cur[:, :step], new_b], dim=1)
        step *= 2
    return b_cur


class S5VarDtLayer(nn.Module):
    """MIMO diagonal complex continuous-time SSM with exact physical-step ZOH discretization in FP32."""

    def __init__(self, d_model: int, d_state: int, d_ff: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.norm1 = nn.LayerNorm(d_model)
        # Complex eigenvalues lambda = -softplus(log_neg_re) + i * im
        self.log_neg_re = nn.Parameter(torch.linspace(-1.5, 1.0, d_state, dtype=torch.float32))
        self.im = nn.Parameter(torch.linspace(0.2, 15.0, d_state, dtype=torch.float32))
        self.b_re = nn.Linear(d_model, d_state, bias=False)
        self.b_im = nn.Linear(d_model, d_state, bias=False)
        self.c_re = nn.Linear(d_state, d_model, bias=False)
        self.c_im = nn.Linear(d_state, d_model, bias=False)
        self.d_skip = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x: Tensor, dt: Tensor, valid_mask: Tensor) -> Tensor:
        u = self.norm1(x).float()
        lam_re = -F.softplus(self.log_neg_re.float()) - 1e-4  # strictly < 0
        lam_im = self.im.float()
        lam = torch.complex(lam_re, lam_im)  # [P]

        dt_f = torch.clamp(_fp32(dt), min=0.0, max=50.0).unsqueeze(-1)  # [B, N, 1]
        z = dt_f * lam.view(1, 1, -1)  # complex64 [B, N, P]
        a_bar = torch.exp(z)
        # Stable ZOH factor (exp(z) - 1) / lam
        zoh = torch.where(
            torch.abs(z) > 1e-4,
            (a_bar - 1.0) / lam.view(1, 1, -1),
            dt_f * (1.0 + 0.5 * z),
        )
        bu = torch.complex(self.b_re(u), self.b_im(u)) * zoh

        # Mask out padded positions: identity transition a=1, b=0 so final state is preserved
        m = valid_mask.unsqueeze(-1)
        a_bar = torch.where(m, a_bar, torch.ones_like(a_bar))
        bu = torch.where(m, bu, torch.zeros_like(bu))

        h = parallel_linear_scan(a_bar, bu)  # [B, N, P] complex64
        y = self.c_re(h.real) - self.c_im(h.imag) + u * self.d_skip.float()
        x = x + y.to(x.dtype)
        x = x + self.ff(self.norm2(x))
        return x


class S5VarDtModel(nn.Module):
    """Full S5-VarDt model with continuous-time query evolution at arbitrary t_query."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 216,
        d_state: int = 128,
        n_layers: int = 4,
        d_ff: int = 768,
    ) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.layers = nn.ModuleList([S5VarDtLayer(d_model, d_state, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        # Continuous-time query readout: evolves last state before t_q by exp(A_q * dt_q)
        self.q_neg_re = nn.Parameter(torch.linspace(-1.5, 1.0, d_model, dtype=torch.float32))
        self.q_im = nn.Parameter(torch.linspace(0.2, 15.0, d_model, dtype=torch.float32))
        self.q_to_c = nn.Linear(d_model, d_model * 2)
        self.q_out = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.head = nn.Linear(d_model, d_out)

    def _query_readout(self, ctx: Tensor, times: Tensor, valid_mask: Tensor, q_times: Tensor) -> tuple[Tensor, Tensor]:
        bsz, n_k, d = ctx.shape
        n_q = q_times.shape[1]
        # For each query time t_q, find last valid observation with t_j <= t_q (or first valid if none)
        t_k = _fp32(times).masked_fill(~valid_mask, 1e9)  # [B, N]
        t_q = _fp32(q_times)  # [B, Q]
        le_mask = (t_k.unsqueeze(1) <= t_q.unsqueeze(2)) & valid_mask.unsqueeze(1)  # [B, Q, N]
        idx_range = torch.arange(n_k, device=ctx.device).view(1, 1, n_k)
        last_idx = (le_mask.long() * (idx_range + 1)).argmax(dim=-1)  # [B, Q]
        # Gather state and timestamp
        gather_idx = last_idx.unsqueeze(-1).expand(bsz, n_q, d)
        h_last = torch.gather(ctx, 1, gather_idx)  # [B, Q, D]
        t_last = torch.gather(_fp32(times), 1, last_idx)  # [B, Q]
        dt_q = torch.clamp(t_q - t_last, min=-10.0, max=20.0).unsqueeze(-1)  # [B, Q, 1]

        # Evolve h_last continuously via diagonal complex exponential in FP32
        c_pair = self.q_to_c(h_last.float())
        c_re, c_im = c_pair.chunk(2, dim=-1)
        lam = torch.complex(-F.softplus(self.q_neg_re.float()) - 1e-4, self.q_im.float())
        decay = torch.exp(torch.clamp(dt_q, min=0.0) * lam.view(1, 1, -1))
        evolved = (torch.complex(c_re, c_im) * decay).real
        h_q = self.q_out(evolved.to(ctx.dtype))
        return self.head(h_q), h_q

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
        dt = torch.zeros_like(times, dtype=torch.float32)
        dt[:, 1:] = torch.clamp(_fp32(times[:, 1:]) - _fp32(times[:, :-1]), min=0.0)
        dt[:, 0] = 0.05
        x = self.val_proj(vals) + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        for layer in self.layers:
            x = layer(x, dt, valid_mask)
        x = self.final_norm(x)
        pred, h_q = self._query_readout(x, times, valid_mask, q_times)
        return pred, h_q, {}


class MambaDtLayer(nn.Module):
    """Selective SSM layer modulated by physical dt_k in FP32 with O(log N) parallel scan."""

    def __init__(self, d_model: int, d_inner: int, d_state: int = 16) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner
        self.d_state = d_state
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_inner * 2)
        self.dt_proj = nn.Linear(d_inner, d_inner)
        self.b_proj = nn.Linear(d_inner, d_state)
        self.c_proj = nn.Linear(d_inner, d_state)
        self.a_log = nn.Parameter(torch.log(torch.linspace(0.5, 8.0, d_state, dtype=torch.float32)).unsqueeze(0).repeat(d_inner, 1))
        self.d_skip = nn.Parameter(torch.ones(d_inner, dtype=torch.float32))
        self.out_proj = nn.Linear(d_inner, d_model)

    def forward(self, x: Tensor, dt: Tensor, valid_mask: Tensor) -> Tensor:
        bsz, n, _ = x.shape
        xz = self.in_proj(self.norm(x))
        u, z_gate = xz.chunk(2, dim=-1)
        u_f = F.silu(u).float()

        # Selective effective step = physical dt * softplus(dt_proj(u))
        dt_phys = torch.clamp(_fp32(dt), min=1e-5, max=20.0).unsqueeze(-1)  # [B, N, 1]
        delta_eff = dt_phys * F.softplus(self.dt_proj(u_f))  # [B, N, d_inner]

        a_neg = -torch.exp(self.a_log.float())  # [d_inner, d_state]
        # Flatten d_inner * d_state for parallel scan
        a_bar = torch.exp(delta_eff.unsqueeze(-1) * a_neg.view(1, 1, self.d_inner, self.d_state))  # [B, N, Di, Ds]
        b_sel = self.b_proj(u_f)  # [B, N, Ds]
        c_sel = self.c_proj(u_f)  # [B, N, Ds]
        bu = (delta_eff * u_f).unsqueeze(-1) * b_sel.unsqueeze(2)  # [B, N, Di, Ds]

        m = valid_mask.view(bsz, n, 1, 1)
        a_bar = torch.where(m, a_bar, torch.ones_like(a_bar))
        bu = torch.where(m, bu, torch.zeros_like(bu))

        h = parallel_linear_scan(
            a_bar.reshape(bsz, n, self.d_inner * self.d_state),
            bu.reshape(bsz, n, self.d_inner * self.d_state),
        ).reshape(bsz, n, self.d_inner, self.d_state)

        y = (h * c_sel.unsqueeze(2)).sum(dim=-1) + u_f * self.d_skip.float()
        y = y * F.silu(z_gate.float())
        return x + self.out_proj(y.to(x.dtype))


class MambaDtModel(nn.Module):
    """Full Mamba-Dt selective continuous-time SSM model."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 256,
        d_inner: int = 512,
        d_state: int = 16,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.layers = nn.ModuleList([MambaDtLayer(d_model, d_inner, d_state) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.q_neg_re = nn.Parameter(torch.linspace(-1.5, 1.0, d_model, dtype=torch.float32))
        self.q_im = nn.Parameter(torch.linspace(0.2, 15.0, d_model, dtype=torch.float32))
        self.q_to_c = nn.Linear(d_model, d_model * 2)
        self.q_out = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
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
        dt = torch.zeros_like(times, dtype=torch.float32)
        dt[:, 1:] = torch.clamp(_fp32(times[:, 1:]) - _fp32(times[:, :-1]), min=0.0)
        dt[:, 0] = 0.05
        x = self.val_proj(vals) + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        for layer in self.layers:
            x = layer(x, dt, valid_mask)
        x = self.final_norm(x)

        bsz, n_k, d = x.shape
        n_q = q_times.shape[1]
        t_k = _fp32(times).masked_fill(~valid_mask, 1e9)
        t_q = _fp32(q_times)
        le_mask = (t_k.unsqueeze(1) <= t_q.unsqueeze(2)) & valid_mask.unsqueeze(1)
        idx_range = torch.arange(n_k, device=x.device).view(1, 1, n_k)
        last_idx = (le_mask.long() * (idx_range + 1)).argmax(dim=-1)
        h_last = torch.gather(x, 1, last_idx.unsqueeze(-1).expand(bsz, n_q, d))
        t_last = torch.gather(_fp32(times), 1, last_idx)
        dt_q = torch.clamp(t_q - t_last, min=0.0, max=20.0).unsqueeze(-1)
        c_re, c_im = self.q_to_c(h_last.float()).chunk(2, dim=-1)
        lam = torch.complex(-F.softplus(self.q_neg_re.float()) - 1e-4, self.q_im.float())
        evolved = (torch.complex(c_re, c_im) * torch.exp(dt_q * lam.view(1, 1, -1))).real
        h_q = self.q_out(evolved.to(x.dtype))
        return self.head(h_q), h_q, {}


# ---------------------------------------------------------------------------
# Family E (H5): CRU (Continuous Recurrent Unit, Schirmer et al. ICML 2022)
# ---------------------------------------------------------------------------

class CRUModel(nn.Module):
    """Continuous Recurrent Unit: latent linear SDE + exact analytic Gaussian Kalman update in FP32.

    Zero ODE solver; strictly closed-form prediction & update across arbitrary dt_k.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_latent: int = 256,
        d_hidden: int = 512,
    ) -> None:
        super().__init__()
        self.d_latent = d_latent
        self.src_emb = nn.Embedding(max(num_sources, 16), d_hidden)
        self.enc = nn.Sequential(
            nn.Linear(d_in + d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_latent * 2),  # obs mean + log obs var
        )
        # Continuous linear SDE parameters: dz = A z dt + sqrt(Q) dW
        # Use 2x2 damped oscillator blocks + diagonal decay for rich continuous latent dynamics
        self.neg_decay = nn.Parameter(torch.linspace(-1.5, 1.0, d_latent, dtype=torch.float32))
        self.freq = nn.Parameter(torch.linspace(0.2, 12.0, d_latent // 2, dtype=torch.float32))
        self.log_q = nn.Parameter(torch.full((d_latent,), -2.0, dtype=torch.float32))
        self.dec = nn.Sequential(
            nn.Linear(d_latent * 2, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_latent),
        )
        self.head = nn.Linear(d_latent, d_out)

    def _predict_step(self, mu: Tensor, var: Tensor, dt: Tensor) -> tuple[Tensor, Tensor]:
        """Exact closed-form 2x2 damped rotational SDE transition in FP32."""
        dt_c = torch.clamp(dt, min=0.0, max=20.0).unsqueeze(-1)  # [B, 1] or [B, Q, 1]
        gamma = F.softplus(self.neg_decay.float()) + 1e-4  # [D]
        q_proc = F.softplus(self.log_q.float()) + 1e-5  # [D]
        exp_g = torch.exp(-gamma * dt_c)
        # Apply 2x2 rotation on pairs (x1, x2)
        half = self.d_latent // 2
        ang = self.freq.float() * dt_c
        cos_a, sin_a = torch.cos(ang), torch.sin(ang)
        m1, m2 = mu[..., :half], mu[..., half:]
        r1 = m1 * cos_a - m2 * sin_a
        r2 = m1 * sin_a + m2 * cos_a
        mu_pred = torch.cat([r1, r2], dim=-1) * exp_g

        exp_2g = exp_g * exp_g
        var_pred = var * exp_2g + (q_proc / (2.0 * gamma)) * (1.0 - exp_2g)
        return mu_pred, torch.clamp(var_pred, min=1e-6, max=1e4)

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
        bsz, n_k = times.shape
        src_e = self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        obs_out = self.enc(torch.cat([vals, src_e], dim=-1)).float()
        y_obs, r_raw = obs_out.chunk(2, dim=-1)
        r_var = F.softplus(r_raw) + 1e-3  # observation noise variance

        mu = torch.zeros((bsz, self.d_latent), device=times.device, dtype=torch.float32)
        var = torch.ones((bsz, self.d_latent), device=times.device, dtype=torch.float32)
        t_prev = torch.zeros((bsz,), device=times.device, dtype=torch.float32)

        mu_hist = []
        var_hist = []
        t_f = _fp32(times)

        for k in range(n_k):
            tk = t_f[:, k]
            mk = valid_mask[:, k]
            dt = torch.where(mk, torch.clamp(tk - t_prev, min=0.0), torch.zeros_like(tk))
            mu_p, var_p = self._predict_step(mu, var, dt)
            # Analytic diagonal Kalman update
            gain = var_p / (var_p + r_var[:, k])
            mu_u = mu_p + gain * (y_obs[:, k] - mu_p)
            var_u = (1.0 - gain) * var_p

            mk_u = mk.unsqueeze(-1)
            mu = torch.where(mk_u, mu_u, mu)
            var = torch.where(mk_u, var_u, var)
            t_prev = torch.where(mk, tk, t_prev)
            mu_hist.append(mu)
            var_hist.append(var)

        mu_all = torch.stack(mu_hist, dim=1)  # [B, N, D]
        var_all = torch.stack(var_hist, dim=1)

        # Continuous query prediction from last valid state <= t_q
        n_q = q_times.shape[1]
        t_k = t_f.masked_fill(~valid_mask, 1e9)
        t_q = _fp32(q_times)
        le_mask = (t_k.unsqueeze(1) <= t_q.unsqueeze(2)) & valid_mask.unsqueeze(1)
        idx_range = torch.arange(n_k, device=times.device).view(1, 1, n_k)
        last_idx = (le_mask.long() * (idx_range + 1)).argmax(dim=-1)
        g_idx = last_idx.unsqueeze(-1).expand(bsz, n_q, self.d_latent)
        mu_last = torch.gather(mu_all, 1, g_idx)
        var_last = torch.gather(var_all, 1, g_idx)
        t_last = torch.gather(t_f, 1, last_idx)
        dt_q = torch.clamp(t_q - t_last, min=0.0, max=20.0)

        mu_q, var_q = self._predict_step(mu_last, var_last, dt_q)
        h_q = self.dec(torch.cat([mu_q, torch.log(var_q + 1e-6)], dim=-1))
        pred = self.head(h_q)
        return pred, h_q, {"mean_pred_var": float(var_q.mean().item())}


# ---------------------------------------------------------------------------
# Factory & Parameter Alignment Audit (2.0M +/- 5%)
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(name: str, d_in: int, d_out: int, num_sources: int = 16) -> nn.Module:
    """Instantiate any registered MVE baseline calibrated to 2.0M +/- 5% params."""
    if name == "Trans-AbsPE":
        return AsyncTransformerModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656, time_mode="abspe")
    if name == "Trans-Time2Vec":
        return AsyncTransformerModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656, time_mode="time2vec")
    if name == "Trans-CTRoPE":
        return AsyncTransformerModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656, time_mode="ctrope")
    if name == "MW-CTAttn":
        return AsyncTransformerModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656, time_mode="mw_ctrope")
    if name == "STraTS-Triplet":
        return STraTSTripletModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=608)
    if name == "EventGate-Trans":
        return EventGateTransModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656)
    if name == "mTAN":
        return MTANModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=608, n_ref=64)
    if name == "S5-VarDt":
        return S5VarDtModel(d_in, d_out, num_sources, d_model=216, d_state=128, n_layers=4, d_ff=784)
    if name == "Mamba-Dt":
        return MambaDtModel(d_in, d_out, num_sources, d_model=208, d_inner=416, d_state=16, n_layers=4)
    if name == "CRU":
        return CRUModel(d_in, d_out, num_sources, d_latent=256, d_hidden=560)
    raise ValueError(f"Unknown model name: {name!r}")


ALL_MODELS = [
    "Trans-AbsPE",
    "Trans-Time2Vec",
    "Trans-CTRoPE",
    "STraTS-Triplet",
    "EventGate-Trans",
    "mTAN",
    "MW-CTAttn",
    "S5-VarDt",
    "Mamba-Dt",
    "CRU",
]
