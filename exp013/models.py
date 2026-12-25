"""~2.00M (+/-5%) parameter-matched models for Exp013, following Exp012's single-family retention verdict.

Per Exp012 pre-registered decision (`retain_hybrid_for_exp013 = false`) and NEXT.md simplicity rule,
compares single-family `MW-CTAttn` and `Mamba-Dt` against industry-standard synchronous resampling
`Sync-ZOH-Grid` and discrete arrival-index `Trans-IndexPE`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from exp011_mve.models import (
    TransformerBlock,
    _fp32,
    continuous_sinusoidal_pe,
    count_parameters,
)
from exp012.models import build_exp012_model

EXP013_MODELS = (
    "Sync-ZOH-Grid",
    "Trans-IndexPE",
    "MW-CTAttn",
    "Mamba-Dt",
    "LMW-Mamba",
)


class SyncZOHResampleModel(nn.Module):
    """Causal synchronous fixed-grid Zero-Order Hold (ZOH) resampled Transformer (~2.00M params).

    Industry-standard synchronous control/estimation baseline:
      1. Given arrived irregular multi-source events `(times, vals, source_ids, valid_mask)` up to `t_now`,
         constructs a uniform synchronous grid `tau_0 < tau_1 < ... < tau_{G-1} = t_now` over `[t_now - W, t_now]`.
      2. At each synchronous tick `tau_g` and for each sensor source `m in 0..M-1`, holds the active payload
         slice of the most recently captured arrived event (`t_j <= tau_g`, choosing max `t_j`, tie-broken by
         last arrival) along with a binary `has_reading` validity flag.
      3. Processes the synchronous `G`-step dense frame sequence with a 4-layer Pre-LN Transformer
         and decodes query predictions at `q_times`.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        n_active_sources: int = 3,
        source_slices: tuple[tuple[int, int], ...] | None = None,
        grid_steps: int = 30,
        window_s: float = 0.60,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 648,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.n_active_sources = n_active_sources
        self.source_slices = source_slices or tuple((0, d_in) for _ in range(n_active_sources))
        self.grid_steps = grid_steps
        self.window_s = window_s
        self.d_model = d_model

        frame_dim = sum((hi - lo) + 1 for lo, hi in self.source_slices)
        self.frame_proj = nn.Linear(frame_dim, d_model)
        self.grid_pe = nn.Parameter(torch.randn(1, grid_steps, d_model) * 0.02)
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

    def _resample_zoh(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        valid_mask: Tensor,
        t_now: Tensor,
    ) -> Tensor:
        bsz, n_k, _ = vals.shape
        g = self.grid_steps
        offsets = torch.linspace(-self.window_s, 0.0, g, device=times.device, dtype=torch.float32)
        grid_t = _fp32(t_now).unsqueeze(1) + offsets.unsqueeze(0)  # [B, G]

        t_f = _fp32(times)
        causal_ok = (t_f.unsqueeze(1) <= (grid_t.unsqueeze(2) + 1e-6)) & valid_mask.unsqueeze(1)
        idx_tie = torch.arange(n_k, device=times.device, dtype=torch.float32).view(1, 1, n_k) * 1e-7

        frames: list[Tensor] = []
        for m in range(self.n_active_sources):
            lo, hi = self.source_slices[m]
            dm = hi - lo
            vals_m = vals[:, :, lo:hi]
            src_m = (source_ids == m).unsqueeze(1) & causal_ok
            has_m = src_m.any(dim=-1, keepdim=True)
            score = torch.where(src_m, t_f.unsqueeze(1) + idx_tie + 1e4, torch.full_like(idx_tie, -1e9))
            best_idx = score.argmax(dim=-1)
            gathered = torch.gather(vals_m, 1, best_idx.unsqueeze(-1).expand(bsz, g, dm))
            gathered = torch.where(has_m, gathered, torch.zeros_like(gathered))
            frames.append(gathered)
            frames.append(has_m.to(vals.dtype))

        return torch.cat(frames, dim=-1)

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
            zp = torch.zeros((bsz, q_times.shape[1], self.d_out), device=q_times.device, dtype=torch.float32)
            zh = torch.zeros((bsz, q_times.shape[1], self.d_model), device=q_times.device, dtype=torch.float32)
            return zp, zh, {}

        t_now = _fp32(q_times[:, 0])
        zoh_frames = self._resample_zoh(times, vals, source_ids, valid_mask, t_now)
        x = self.frame_proj(zoh_frames) + self.grid_pe
        grid_mask = torch.ones((bsz, self.grid_steps), device=times.device, dtype=torch.bool)
        dummy_t = torch.zeros((bsz, self.grid_steps), device=times.device, dtype=torch.float32)
        for layer in self.layers:
            x = layer(x, dummy_t, grid_mask, None)
        x = self.final_norm(x)

        rel_q = _fp32(q_times) - t_now.unsqueeze(1)
        q = self.query_token.expand(bsz, q_times.shape[1], -1) + continuous_sinusoidal_pe(
            rel_q, self.d_model
        ).to(vals.dtype)
        h, _ = self.cross_attn(self.norm_q(q), self.norm_kv(x), self.norm_kv(x), need_weights=False)
        q = q + h
        q = q + self.ff(self.norm_ff(q))
        pred = self.head(q)
        if not bool(has_obs.all().item()):
            pred = torch.where(has_obs.view(bsz, 1, 1), pred, torch.zeros_like(pred))
            q = torch.where(has_obs.view(bsz, 1, 1), q, torch.zeros_like(q))
        return pred, q, {}


def build_exp013_model(
    name: str,
    d_in: int,
    d_out: int,
    n_active_sources: int = 3,
    source_slices: tuple[tuple[int, int], ...] | None = None,
    window_s: float = 0.60,
    grid_steps: int = 30,
) -> nn.Module:
    """Build ~2.00M (+/-5%) parameter-matched model for Exp013-C (arm) or Exp013-A (dysts)."""
    if name == "Sync-ZOH-Grid":
        return SyncZOHResampleModel(
            d_in=d_in,
            d_out=d_out,
            n_active_sources=n_active_sources,
            source_slices=source_slices,
            grid_steps=grid_steps,
            window_s=window_s,
            d_model=192,
            n_heads=6,
            n_layers=4,
            d_ff=648,
        )
    if name == "LMW-Mamba":
        from exp012.models import LMWMambaModel, patch_mamba_dt_layers_chunked

        mod = LMWMambaModel(
            d_in=d_in,
            d_out=d_out,
            num_sources=16,
            d_model=192,
            n_heads=6,
            d_ff=644,
            d_inner=384,
            d_state=16,
            n_anchors=36 if window_s <= 1.5 else 64,
            window_s=window_s,
        )
        return patch_mamba_dt_layers_chunked(mod)
    return build_exp012_model(name, d_in=d_in, d_out=d_out, num_sources=16)


__all__ = ["EXP013_MODELS", "SyncZOHResampleModel", "build_exp013_model", "count_parameters"]
