"""Exp014 ~2.00M (+/-5%) parameter-matched model registry.

Fixes `SyncZOHResampleModel` float32 `1e4` ULP tie-break precision loss by running all causal
timestamp comparisons in float64 with permutation-invariant same-timestamp averaging, distinguishes
`t_capture`, `t_arrival`, and `t_query`, enforces identical zero-observation (`N=0`) fallback across
all architectures, and implements the strong time-aware synchronous baselines for Exp014-C:
  - `Concat-MLP` (~2.01M): Residual MLP on latest causal ZOH multi-modal snapshot `[v_m, M_m]`.
  - `Sync-ZOH` (~1.99M): Float64-indexed 30-step causal ZOH grid Transformer `[v_m, M_m]`.
  - `Sync-ZOH-Age` (~2.00M): Adds explicit observation age `[v_m, dt_age_m, log1p_age_m, M_m]`.
  - `Sync-ZOH-Age-Delta` (~2.00M): Adds causal two-packet finite-difference velocity `[v_m, dv_dt_m, dt_age_m, M_m]`.
  - `Sync-Extrapolation` (~2.00M): Causal constant-velocity extrapolation `[v_m, v_extrap_m, dt_age_m, M_m]`.
  - `MW-CTAttn` (~2.00M): Native asynchronous Measure-Weighted CT-RoPE Transformer (wrapped with N=0 guard).
  - `LMW-Mamba` (~2.01M): Native local measure-weighted anchor + Mamba-Dt hybrid.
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
from exp012.models import (
    LMWMambaModel,
    build_exp012_model,
    patch_mamba_dt_layers_chunked,
)

EXP014_SYNC_MODES = ("zoh", "zoh_age", "zoh_age_delta", "extrapolation")

EXP014_ALL_MODELS = (
    "Concat-MLP",
    "Sync-ZOH",
    "Sync-ZOH-Age",
    "Sync-ZOH-Age-Delta",
    "Sync-Extrapolation",
    "MW-CTAttn",
    "LMW-Mamba",
)


def causal_float64_sync_resample(
    times: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    valid_mask: Tensor,
    t_now: Tensor,
    source_slices: tuple[tuple[int, int], ...],
    grid_steps: int,
    window_s: float,
    mode: str = "zoh",
    arrival_times: Tensor | None = None,
    strict_grid_arrival: bool = True,
) -> Tensor:
    """Float64-precise, permutation-invariant causal synchronous grid resampler.

    For each grid tick `tau_g in [t_now - window_s, t_now]` and modality `m`:
      - Filters strictly causal events: `t_capture <= tau_g` AND `t_arrival <= t_now`
        (and when `strict_grid_arrival=True` and `arrival_times` is given, `t_arrival <= tau_g`,
        so historical grid frames reflect only packets that had actually arrived by `tau_g`).
      - Selects the maximum `t_capture` in full float64 precision (no `1e4` float32 ULP quantization!).
      - Averages simultaneous events sharing the exact maximum `t_capture` (`<= 1e-11s`), guaranteeing
        exact arrival-order permutation invariance and zero duplicate-packet drift.
      - Computes observation age `dt_age = tau_g - t_capture_latest >= 0` and (for `zoh_age_delta` /
        `extrapolation`) causal finite-difference velocity from the second-latest distinct timestamp.
    """
    assert mode in EXP014_SYNC_MODES
    bsz, n_k, _ = vals.shape
    device = times.device
    out_dtype = vals.dtype

    offsets_64 = torch.linspace(-float(window_s), 0.0, grid_steps, device=device, dtype=torch.float64)
    grid_t = t_now.to(torch.float64).unsqueeze(1) + offsets_64.unsqueeze(0)  # [B, G]
    t_cap = times.to(torch.float64)  # [B, N]

    # Always enforce query-time arrival causality; optionally also per-tick arrival causality
    t_now_ok = valid_mask
    if arrival_times is not None:
        t_arr = arrival_times.to(torch.float64)
        t_now_ok = t_now_ok & (t_arr <= (t_now.to(torch.float64).unsqueeze(1) + 1e-11))
        if strict_grid_arrival:
            arr_grid_ok = t_arr.unsqueeze(1) <= (grid_t.unsqueeze(2) + 1e-11)
        else:
            arr_grid_ok = torch.ones((bsz, grid_steps, n_k), device=device, dtype=torch.bool)
    else:
        arr_grid_ok = torch.ones((bsz, grid_steps, n_k), device=device, dtype=torch.bool)

    cap_grid_ok = t_cap.unsqueeze(1) <= (grid_t.unsqueeze(2) + 1e-11)
    causal_ok = cap_grid_ok & arr_grid_ok & t_now_ok.unsqueeze(1)  # [B, G, N]

    neg_inf_64 = torch.tensor(-1e18, device=device, dtype=torch.float64)
    frames: list[Tensor] = []

    for m, (lo, hi) in enumerate(source_slices):
        vals_m = vals[:, :, lo:hi].to(torch.float32)  # [B, N, Dm]
        src_m = (source_ids == m).unsqueeze(1) & causal_ok  # [B, G, N]
        has_m = src_m.any(dim=-1, keepdim=True)  # [B, G, 1]

        masked_t1 = torch.where(src_m, t_cap.unsqueeze(1), neg_inf_64)  # [B, G, N]
        max_t1 = masked_t1.max(dim=-1, keepdim=True).values  # [B, G, 1]
        is_latest = src_m & (t_cap.unsqueeze(1) >= (max_t1 - 1e-11))  # [B, G, N]
        w1 = is_latest.to(torch.float32)
        denom1 = w1.sum(dim=-1, keepdim=True).clamp(min=1.0)
        v1 = torch.einsum("bgn,bnd->bgd", w1, vals_m) / denom1  # [B, G, Dm]
        v1 = torch.where(has_m, v1, torch.zeros_like(v1))

        dt_age = torch.clamp(grid_t.unsqueeze(-1) - max_t1, min=0.0, max=10.0).to(torch.float32)
        dt_age = torch.where(has_m, dt_age, torch.zeros_like(dt_age))

        if mode == "zoh":
            frames.extend([v1.to(out_dtype), has_m.to(out_dtype)])
        elif mode == "zoh_age":
            log_age = torch.log1p(dt_age / 0.05)
            frames.extend([v1.to(out_dtype), dt_age.to(out_dtype), log_age.to(out_dtype), has_m.to(out_dtype)])
        else:
            # Find second-most-recent distinct capture timestamp (< max_t1 - 1e-4s) for causal finite difference
            older_m = src_m & (t_cap.unsqueeze(1) < (max_t1 - 1e-4))
            has_2 = older_m.any(dim=-1, keepdim=True)
            masked_t2 = torch.where(older_m, t_cap.unsqueeze(1), neg_inf_64)
            max_t2 = masked_t2.max(dim=-1, keepdim=True).values
            is_second = older_m & (t_cap.unsqueeze(1) >= (max_t2 - 1e-11))
            w2 = is_second.to(torch.float32)
            denom2 = w2.sum(dim=-1, keepdim=True).clamp(min=1.0)
            v2 = torch.einsum("bgn,bnd->bgd", w2, vals_m) / denom2

            dt_12 = torch.clamp(max_t1 - max_t2, min=0.005, max=10.0).to(torch.float32)
            dv_dt = torch.where(has_2, torch.clamp((v1 - v2) / dt_12, min=-15.0, max=15.0), torch.zeros_like(v1))

            if mode == "zoh_age_delta":
                frames.extend([v1.to(out_dtype), dv_dt * 0.1, dt_age.to(out_dtype), has_m.to(out_dtype)])
            else:
                # Causal constant-velocity extrapolation clamped to 0.25s horizon to prevent long-blackout blowup
                dt_ext = torch.clamp(dt_age, min=0.0, max=0.25)
                v_ext = torch.where(has_m, v1 + dt_ext * dv_dt, torch.zeros_like(v1))
                frames.extend([v1.to(out_dtype), v_ext.to(out_dtype), dt_age.to(out_dtype), has_m.to(out_dtype)])

    return torch.cat(frames, dim=-1)


def _sync_frame_dim(source_slices: tuple[tuple[int, int], ...], mode: str) -> int:
    raw_d = sum(hi - lo for lo, hi in source_slices)
    m = len(source_slices)
    if mode == "zoh":
        return raw_d + m
    if mode == "zoh_age":
        return raw_d + 3 * m
    # zoh_age_delta and extrapolation both carry 2 * raw_d + 2 * m features
    return 2 * raw_d + 2 * m


class CausalSyncGridTransformer(nn.Module):
    """~2.00M parameter-matched synchronous Transformer family (`Sync-ZOH`, `Age`, `Age-Delta`, `Extrapolation`)."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        source_slices: tuple[tuple[int, int], ...],
        mode: str = "zoh",
        grid_steps: int = 30,
        window_s: float = 0.60,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 648,
        strict_grid_arrival: bool = True,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = source_slices
        self.mode = mode
        self.grid_steps = grid_steps
        self.window_s = window_s
        self.d_model = d_model
        self.strict_grid_arrival = strict_grid_arrival

        frame_dim = _sync_frame_dim(source_slices, mode)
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
        bsz = times.shape[0]
        t_now = q_times[:, 0]
        eff_mask = valid_mask
        if arrival_times is not None:
            eff_mask = eff_mask & (arrival_times.to(torch.float64) <= (t_now.to(torch.float64).unsqueeze(1) + 1e-11))
        has_obs = eff_mask.any(dim=1)
        if not bool(has_obs.any().item()):
            zp = torch.zeros((bsz, q_times.shape[1], self.d_out), device=q_times.device, dtype=torch.float32)
            zh = torch.zeros((bsz, q_times.shape[1], self.d_model), device=q_times.device, dtype=torch.float32)
            return zp, zh, {}

        frames = causal_float64_sync_resample(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=eff_mask,
            t_now=t_now,
            source_slices=self.source_slices,
            grid_steps=self.grid_steps,
            window_s=self.window_s,
            mode=self.mode,
            arrival_times=arrival_times,
            strict_grid_arrival=self.strict_grid_arrival,
        )
        x = self.frame_proj(frames) + self.grid_pe
        grid_mask = torch.ones((bsz, self.grid_steps), device=times.device, dtype=torch.bool)
        dummy_t = torch.zeros((bsz, self.grid_steps), device=times.device, dtype=torch.float32)
        for layer in self.layers:
            x = layer(x, dummy_t, grid_mask, None)
        x = self.final_norm(x)

        rel_q = _fp32(q_times) - _fp32(t_now).unsqueeze(1)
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


class _ResidualMLPBlock(nn.Module):
    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


class ConcatMLPModel(nn.Module):
    """~2.00M parameter-matched simple latest-observation concatenation MLP baseline for Exp014-A."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        source_slices: tuple[tuple[int, int], ...],
        window_s: float = 0.60,
        d_model: int = 512,
        d_hidden: int = 480,
        n_blocks: int = 4,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.source_slices = source_slices
        self.window_s = window_s
        self.d_model = d_model

        in_dim = _sync_frame_dim(source_slices, "zoh_age")
        self.in_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList([_ResidualMLPBlock(d_model, d_hidden) for _ in range(n_blocks)])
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
        bsz, n_q = q_times.shape
        t_now = q_times[:, 0]
        eff_mask = valid_mask
        if arrival_times is not None:
            eff_mask = eff_mask & (arrival_times.to(torch.float64) <= (t_now.to(torch.float64).unsqueeze(1) + 1e-11))
        has_obs = eff_mask.any(dim=1)
        if not bool(has_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=q_times.device, dtype=torch.float32)
            zh = torch.zeros((bsz, n_q, self.d_model), device=q_times.device, dtype=torch.float32)
            return zp, zh, {}

        # Extract single-frame latest causal observation + age at t_now (grid_steps=1, window_s=0.0)
        latest_frame = causal_float64_sync_resample(
            times=times,
            vals=vals,
            source_ids=source_ids,
            valid_mask=eff_mask,
            t_now=t_now,
            source_slices=self.source_slices,
            grid_steps=1,
            window_s=0.0,
            mode="zoh_age",
            arrival_times=arrival_times,
            strict_grid_arrival=True,
        )  # [B, 1, F]
        h = self.in_proj(latest_frame.expand(bsz, n_q, -1))
        for blk in self.blocks:
            h = blk(h)
        h = self.final_norm(h)
        pred = self.head(h)
        if not bool(has_obs.all().item()):
            pred = torch.where(has_obs.view(bsz, 1, 1), pred, torch.zeros_like(pred))
            h = torch.where(has_obs.view(bsz, 1, 1), h, torch.zeros_like(h))
        return pred, h, {}


class SafeAsyncModelWrapper(nn.Module):
    """Wraps native async models (`MW-CTAttn`, `LMW-Mamba`) to enforce strict `t_arrival <= t_now` & `N=0` zeros."""

    def __init__(self, inner: nn.Module, d_out: int, d_model: int = 192) -> None:
        super().__init__()
        self.inner = inner
        self.d_out = d_out
        self.d_model = d_model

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
        bsz, n_q = q_times.shape
        t_now = q_times[:, 0]
        eff_mask = valid_mask
        if arrival_times is not None:
            eff_mask = eff_mask & (arrival_times.to(torch.float64) <= (t_now.to(torch.float64).unsqueeze(1) + 1e-11))
        has_obs = eff_mask.any(dim=1)
        if not bool(has_obs.any().item()):
            zp = torch.zeros((bsz, n_q, self.d_out), device=q_times.device, dtype=torch.float32)
            zh = torch.zeros((bsz, n_q, self.d_model), device=q_times.device, dtype=torch.float32)
            return zp, zh, {}

        # Prevent NaN in attention softmax on rows with 0 arrived observations while zeroing their outputs after
        safe_mask = eff_mask.clone()
        if not bool(has_obs.all().item()):
            safe_mask[~has_obs, 0] = True
        pred, h_q, aux = self.inner(times, vals, source_ids, weights, safe_mask, q_times, return_attn=return_attn)
        if not bool(has_obs.all().item()):
            pred = torch.where(has_obs.view(bsz, 1, 1), pred, torch.zeros_like(pred))
            h_q = torch.where(has_obs.view(bsz, 1, 1), h_q, torch.zeros_like(h_q))
        return pred, h_q, aux


def build_exp014_model(
    name: str,
    d_in: int,
    d_out: int,
    source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
    window_s: float = 0.60,
    grid_steps: int = 30,
) -> nn.Module:
    """Build ~2.00M (+/-5%) parameter-matched model for Exp014."""
    if name == "Concat-MLP":
        return ConcatMLPModel(d_in=d_in, d_out=d_out, source_slices=source_slices, window_s=window_s)
    if name == "Sync-ZOH":
        return CausalSyncGridTransformer(
            d_in=d_in, d_out=d_out, source_slices=source_slices, mode="zoh", grid_steps=grid_steps, window_s=window_s
        )
    if name == "Sync-ZOH-Age":
        return CausalSyncGridTransformer(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            mode="zoh_age",
            grid_steps=grid_steps,
            window_s=window_s,
        )
    if name == "Sync-ZOH-Age-Delta":
        return CausalSyncGridTransformer(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            mode="zoh_age_delta",
            grid_steps=grid_steps,
            window_s=window_s,
        )
    if name == "Sync-Extrapolation":
        return CausalSyncGridTransformer(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            mode="extrapolation",
            grid_steps=grid_steps,
            window_s=window_s,
        )
    if name == "LMW-Mamba":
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
        return SafeAsyncModelWrapper(patch_mamba_dt_layers_chunked(mod), d_out=d_out, d_model=192)
    if name == "MW-CTAttn":
        inner = build_exp012_model("MW-CTAttn", d_in=d_in, d_out=d_out, num_sources=16)
        return SafeAsyncModelWrapper(inner, d_out=d_out, d_model=192)
    raise ValueError(f"Unknown Exp014 model: {name}")


def forward_exp014_model(
    model: nn.Module,
    batch: dict[str, Tensor],
    return_attn: bool = False,
) -> tuple[Tensor, Tensor, dict[str, Any]]:
    """Unified forward call passing `arrival_times` when supported and guarding `N=0` empty streams."""
    arr = batch.get("arrival_times")
    if isinstance(model, (CausalSyncGridTransformer, ConcatMLPModel, SafeAsyncModelWrapper)):
        return model(
            batch["times"],
            batch["vals"],
            batch["source_ids"],
            batch["weights"],
            batch["valid_mask"],
            batch["q_times"],
            return_attn=return_attn,
            arrival_times=arr,
        )
    from exp011b.mve3_causal import forward_model_safe

    return forward_model_safe(model, batch, return_attn=return_attn)


__all__ = [
    "CausalSyncGridTransformer",
    "ConcatMLPModel",
    "EXP014_ALL_MODELS",
    "EXP014_SYNC_MODES",
    "SafeAsyncModelWrapper",
    "build_exp014_model",
    "causal_float64_sync_resample",
    "count_parameters",
    "forward_exp014_model",
]
