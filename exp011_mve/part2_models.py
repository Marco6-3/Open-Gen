"""Part 2 models for Exp011: H7 Hybrid-S5-Attn, Hybrid-T2V-MW-CTAttn, and MVE-3 streaming/dual-time wrappers.

All models calibrated to 2.00M +/- 5% parameters with strict FP32 time math.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from exp011_mve.models import (
    AsyncTransformerModel,
    MambaDtLayer,
    QueryCrossAttnDecoder,
    S5VarDtLayer,
    Time2Vec,
    TransformerBlock,
    _fp32,
    build_model,
    parallel_linear_scan,
)


class HybridS5AttnModel(nn.Module):
    """H7 Hybrid Continuous-State + Attention Decoupling: 2 S5-VarDt layers + 2 MW-CTAttn layers."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 192,
        d_state: int = 128,
        n_heads: int = 6,
        d_ff: int = 640,
    ) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.ssm_layers = nn.ModuleList([S5VarDtLayer(d_model, d_state, d_ff) for _ in range(2)])
        self.attn_layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_rope=True, use_measure_bias=True) for _ in range(2)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.decoder = QueryCrossAttnDecoder(d_model, n_heads, d_ff, d_out, time_mode="mw_ctrope")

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
        for ssm in self.ssm_layers:
            x = ssm(x, dt, valid_mask)
        for attn in self.attn_layers:
            x = attn(x, times, valid_mask, weights)
        x = self.final_norm(x)
        pred, h_q, attn_w = self.decoder(x, times, valid_mask, weights, q_times, return_attn=return_attn)
        aux: dict[str, Any] = {}
        if attn_w is not None:
            aux["attn_weights"] = attn_w
        return pred, h_q, aux


class HybridT2VMWCTAttnModel(nn.Module):
    """Data-driven hybrid from Exp011 Part 1: MW-CTAttn + learnable gated Time2Vec absolute anchor.

    Designed to close MVE-1's 0.5Hz sub-Nyquist gap while retaining MW-CTAttn's 50Hz & 99% density invariance.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 656,
    ) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.t2v = Time2Vec(d_model)
        self.t2v_gate = nn.Parameter(torch.full((1, 1, d_model), 0.25, dtype=torch.float32))
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, use_rope=True, use_measure_bias=True) for _ in range(n_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.q_t2v = Time2Vec(d_model)
        self.q_gate = nn.Parameter(torch.full((1, 1, d_model), 0.25, dtype=torch.float32))
        self.decoder = QueryCrossAttnDecoder(d_model, n_heads, d_ff, d_out, time_mode="mw_ctrope")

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
        x = (
            self.val_proj(vals)
            + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
            + self.t2v_gate * self.t2v(times).to(vals.dtype)
        )
        for layer in self.layers:
            x = layer(x, times, valid_mask, weights)
        x = self.final_norm(x)
        pred, h_q, attn_w = self.decoder(x, times, valid_mask, weights, q_times, return_attn=return_attn)
        aux: dict[str, Any] = {}
        if attn_w is not None:
            aux["attn_weights"] = attn_w
        return pred, h_q, aux


class StreamingS5OutOfOrderModel(nn.Module):
    """Streaming S5-VarDt fed in arrival order without full-history resort (MVE-3 counterexample probe).

    When tokens arrive out-of-order (t_obs_k < t_obs_{k-1}), dt_k is negative!
    Unclamped negative dt_k in exp(lambda * dt_k) with Re(lambda) < 0 causes exponential amplification
    (clamped only at [-2.0, 50.0] to distinguish soft divergence vs hard NaN/Inf overflow).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 216,
        d_state: int = 128,
        n_layers: int = 4,
        d_ff: int = 784,
    ) -> None:
        super().__init__()
        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(max(num_sources, 16), d_model)
        self.layers = nn.ModuleList([S5VarDtLayer(d_model, d_state, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.q_neg_re = nn.Parameter(torch.linspace(-1.5, 1.0, d_model, dtype=torch.float32))
        self.q_im = nn.Parameter(torch.linspace(0.2, 15.0, d_model, dtype=torch.float32))
        self.q_to_c = nn.Linear(d_model, d_model * 2)
        self.q_out = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.head = nn.Linear(d_model, d_out)

    def _layer_raw_dt(self, layer: S5VarDtLayer, x: Tensor, dt: Tensor, valid_mask: Tensor) -> Tensor:
        u = layer.norm1(x).float()
        lam_re = -F.softplus(layer.log_neg_re.float()) - 1e-4
        lam_im = layer.im.float()
        lam = torch.complex(lam_re, lam_im)
        # Allow negative dt_k directly (the exact streaming OOO failure mode!)
        dt_f = _fp32(dt).unsqueeze(-1)
        z = dt_f * lam.view(1, 1, -1)
        a_bar = torch.exp(z)
        zoh = torch.where(torch.abs(z) > 1e-4, (a_bar - 1.0) / lam.view(1, 1, -1), dt_f * (1.0 + 0.5 * z))
        bu = torch.complex(layer.b_re(u), layer.b_im(u)) * zoh
        m = valid_mask.unsqueeze(-1)
        a_bar = torch.where(m, a_bar, torch.ones_like(a_bar))
        bu = torch.where(m, bu, torch.zeros_like(bu))
        h = parallel_linear_scan(a_bar, bu)
        y = layer.c_re(h.real) - layer.c_im(h.imag) + u * layer.d_skip.float()
        x = x + y.to(x.dtype)
        x = x + layer.ff(layer.norm2(x))
        return x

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
        # Raw signed dt in arrival order (negative when out-of-order!)
        dt = torch.zeros_like(times, dtype=torch.float32)
        dt[:, 1:] = _fp32(times[:, 1:]) - _fp32(times[:, :-1])
        dt[:, 0] = 0.05
        n_neg_dt = int(((dt < -1e-6) & valid_mask).sum().item())

        x = self.val_proj(vals) + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        for layer in self.layers:
            x = self._layer_raw_dt(layer, x, dt, valid_mask)
        x = self.final_norm(x)

        # Read from final valid streaming state
        bsz, n_k, d = x.shape
        last_idx = (valid_mask.long() * torch.arange(1, n_k + 1, device=x.device).view(1, -1)).argmax(dim=-1)
        h_last = x[torch.arange(bsz, device=x.device), last_idx].unsqueeze(1).expand(bsz, q_times.shape[1], d)
        t_last = _fp32(times)[torch.arange(bsz, device=x.device), last_idx].unsqueeze(1)
        dt_q = torch.clamp(_fp32(q_times) - t_last, min=0.0, max=20.0).unsqueeze(-1)
        c_re, c_im = self.q_to_c(h_last.float()).chunk(2, dim=-1)
        lam = torch.complex(-F.softplus(self.q_neg_re.float()) - 1e-4, self.q_im.float())
        evolved = (torch.complex(c_re, c_im) * torch.exp(dt_q * lam.view(1, 1, -1))).real
        h_q = self.q_out(evolved.to(x.dtype))
        return self.head(h_q), h_q, {"n_neg_dt": n_neg_dt}


class StreamingMambaOutOfOrderModel(nn.Module):
    """Streaming Mamba-Dt fed in arrival order without full-history resort (MVE-3 probe)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        num_sources: int = 16,
        d_model: int = 208,
        d_inner: int = 416,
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
        # Streaming arrival order: clamp negative dt to 1e-5 (best-case causal safe fallback)
        # so Mamba doesn't NaN immediately, exposing pure ordering/state-corruption degradation
        dt = torch.zeros_like(times, dtype=torch.float32)
        raw_dt = _fp32(times[:, 1:]) - _fp32(times[:, :-1])
        dt[:, 1:] = torch.clamp(raw_dt, min=1e-5)
        dt[:, 0] = 0.05
        n_neg_dt = int(((raw_dt < -1e-6) & valid_mask[:, 1:]).sum().item())

        x = self.val_proj(vals) + self.src_emb(source_ids.clamp(min=0, max=self.src_emb.num_embeddings - 1))
        for layer in self.layers:
            x = layer(x, dt, valid_mask)
        x = self.final_norm(x)

        bsz, n_k, d = x.shape
        last_idx = (valid_mask.long() * torch.arange(1, n_k + 1, device=x.device).view(1, -1)).argmax(dim=-1)
        h_last = x[torch.arange(bsz, device=x.device), last_idx].unsqueeze(1).expand(bsz, q_times.shape[1], d)
        t_last = _fp32(times)[torch.arange(bsz, device=x.device), last_idx].unsqueeze(1)
        dt_q = torch.clamp(_fp32(q_times) - t_last, min=0.0, max=20.0).unsqueeze(-1)
        c_re, c_im = self.q_to_c(h_last.float()).chunk(2, dim=-1)
        lam = torch.complex(-F.softplus(self.q_neg_re.float()) - 1e-4, self.q_im.float())
        evolved = (torch.complex(c_re, c_im) * torch.exp(dt_q * lam.view(1, 1, -1))).real
        h_q = self.q_out(evolved.to(x.dtype))
        return self.head(h_q), h_q, {"n_neg_dt": n_neg_dt}


def build_part2_model(name: str, d_in: int, d_out: int, num_sources: int = 16) -> nn.Module:
    if name == "Hybrid-S5-Attn":
        return HybridS5AttnModel(d_in, d_out, num_sources, d_model=192, d_state=128, n_heads=6, d_ff=656)
    if name == "Hybrid-T2V-MW-CTAttn":
        return HybridT2VMWCTAttnModel(d_in, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656)
    if name == "S5-VarDt-Stream":
        return StreamingS5OutOfOrderModel(d_in, d_out, num_sources)
    if name == "Mamba-Dt-Stream":
        return StreamingMambaOutOfOrderModel(d_in, d_out, num_sources)
    if name == "Trans-CTRoPE-DualTime":
        # Takes [vals, (t_arr - t_obs)] as d_in + 1 input features
        return AsyncTransformerModel(d_in + 1, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656, time_mode="ctrope")
    if name == "MW-CTAttn-DualTime":
        return AsyncTransformerModel(d_in + 1, d_out, num_sources, d_model=192, n_heads=6, n_layers=4, d_ff=656, time_mode="mw_ctrope")
    return build_model(name, d_in, d_out, num_sources)
