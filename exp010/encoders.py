"""Replaceable physical-time encoders and theoretical RoPE kernel analysis (H4).

Implements the 5 time-encoding variants specified in docs/EXP010_PHYSICAL_TIME.md:
  - ``index_pos``: Sequence-index RoPE (timestamp-blind baseline).
  - ``add_time_fourier``: Chronos-AddTime (16 sin + 16 cos -> 2-layer GELU MLP added to tokens).
  - ``rope_chronos``: Partial physical-time RoPE, log-spaced periods 0.1-2.0 s, 50% rotary
    (for head_dim=64 this rotates exactly 16 pairs = 32 dims, matching Chronos Policy §A.2).
  - ``rope_opengen_v0``: Full-dim physical-time RoPE, log-spaced periods 0.01-60.0 s, 100% rotary
    (matching open_gen/gen_model.py ContinuousTimeRoPE).
  - ``rope_band_ablation``: Configurable (min_period, max_period, rotary_fraction) for H4 sweeps.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor


@dataclass(frozen=True)
class TimeEncoderConfig:
    kind: str = "rope_chronos"  # index_pos | add_time_fourier | rope_chronos | rope_opengen_v0 | rope_band_ablation
    min_period: float = 0.1
    max_period: float = 2.0
    rotary_fraction: float = 0.5
    fourier_pairs: int = 16


def make_time_encoder_config(preset: str, **overrides: Any) -> TimeEncoderConfig:
    """Create a standard preset config for H4 comparisons."""
    presets: dict[str, TimeEncoderConfig] = {
        "index_pos": TimeEncoderConfig(
            kind="index_pos", min_period=1.0, max_period=10000.0, rotary_fraction=1.0
        ),
        "add_time_fourier": TimeEncoderConfig(
            kind="add_time_fourier", min_period=0.1, max_period=2.0, fourier_pairs=16
        ),
        "rope_chronos": TimeEncoderConfig(
            kind="rope_chronos", min_period=0.1, max_period=2.0, rotary_fraction=0.5
        ),
        "rope_chronos_full": TimeEncoderConfig(
            kind="rope_band_ablation", min_period=0.1, max_period=2.0, rotary_fraction=1.0
        ),
        "rope_opengen_v0": TimeEncoderConfig(
            kind="rope_opengen_v0", min_period=0.01, max_period=60.0, rotary_fraction=1.0
        ),
        "rope_band_0p02_4s": TimeEncoderConfig(
            kind="rope_band_ablation", min_period=0.02, max_period=4.0, rotary_fraction=0.5
        ),
    }
    if preset not in presets:
        raise ValueError(f"Unknown time encoder preset: {preset!r}")
    base = presets[preset]
    if not overrides:
        return base
    return TimeEncoderConfig(
        kind=overrides.get("kind", base.kind),
        min_period=float(overrides.get("min_period", base.min_period)),
        max_period=float(overrides.get("max_period", base.max_period)),
        rotary_fraction=float(overrides.get("rotary_fraction", base.rotary_fraction)),
        fourier_pairs=int(overrides.get("fourier_pairs", base.fourier_pairs)),
    )


def apply_partial_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embedding to the leading ``rot_dim`` channels of ``x``.

    Parameters
    ----------
    x:
        ``[B, H, N, Dh]`` query or key tensor.
    cos, sin:
        ``[B, 1, N, rot_dim]`` where ``rot_dim <= Dh`` is even.
    """
    rot_dim = cos.shape[-1]
    if rot_dim == 0:
        return x
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    half = rot_dim // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    out_rot = x_rot * cos + rotated * sin
    if rot_dim == x.shape[-1]:
        return out_rot
    return torch.cat((out_rot, x_pass), dim=-1)


class PhysicalTimeEncoder(nn.Module):
    """Unified interface exposing both optional additive token embeddings and RoPE factors."""

    omega: Tensor

    def __init__(self, d_model: int, head_dim: int, cfg: TimeEncoderConfig) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even, got {head_dim}")
        self.d_model = d_model
        self.head_dim = head_dim
        self.cfg = cfg

        if cfg.kind == "add_time_fourier":
            self.rot_dim = 0
            n_pairs = cfg.fourier_pairs
            exps = torch.arange(n_pairs, dtype=torch.float64) / max(n_pairs - 1, 1)
            periods = cfg.min_period * (cfg.max_period / cfg.min_period) ** exps
            omega = (2.0 * math.pi / periods).to(torch.float32)
            self.register_buffer("omega", omega, persistent=False)
            self.add_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(n_pairs * 2, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
        else:
            raw_pairs = int(round((head_dim // 2) * cfg.rotary_fraction))
            n_pairs = max(1, min(head_dim // 2, raw_pairs))
            self.rot_dim = n_pairs * 2
            exps = torch.arange(n_pairs, dtype=torch.float64) / max(n_pairs - 1, 1)
            if cfg.kind == "index_pos":
                # Standard integer-index RoPE base=10000
                omega = (1.0 / (10000.0 ** (torch.arange(n_pairs, dtype=torch.float64) / max(n_pairs, 1)))).to(torch.float32)
            else:
                periods = cfg.min_period * (cfg.max_period / cfg.min_period) ** exps
                omega = (2.0 * math.pi / periods).to(torch.float32)
            self.register_buffer("omega", omega, persistent=False)
            self.add_mlp = None

    @property
    def uses_physical_time(self) -> bool:
        return self.cfg.kind != "index_pos"

    def token_time_bias(self, rel_times_s: Tensor) -> Tensor | None:
        """Return ``[B, N, D]`` additive time embedding (only for ``add_time_fourier``)."""
        if self.add_mlp is None:
            return None
        angles = rel_times_s.to(torch.float32).unsqueeze(-1) * self.omega  # [B, N, P]
        feats = torch.cat((angles.sin(), angles.cos()), dim=-1)
        return self.add_mlp(feats)

    def rope_factors(self, rel_times_s: Tensor) -> tuple[Tensor, Tensor] | None:
        """Return ``(cos, sin)`` each ``[B, 1, N, rot_dim]`` (or ``None`` for ``add_time_fourier``)."""
        if self.rot_dim == 0:
            return None
        b, n = rel_times_s.shape
        if self.cfg.kind == "index_pos":
            coords = torch.arange(n, device=rel_times_s.device, dtype=torch.float32).unsqueeze(0).expand(b, -1)
        else:
            coords = rel_times_s.to(torch.float32)
        angles = coords.unsqueeze(-1) * self.omega  # [B, N, P]
        angles = torch.cat((angles, angles), dim=-1)  # [B, N, rot_dim]
        return angles.cos().unsqueeze(1), angles.sin().unsqueeze(1)


def analyze_rope_kernel(
    min_period: float,
    max_period: float,
    n_pairs: int,
    *,
    probe_dts: tuple[float, ...] = (0.005, 0.010, 0.020, 0.040, 0.100, 0.240, 1.0, 2.0, 5.0),
) -> dict[str, Any]:
    """Exact theoretical phase, smoothness, and side-lobe metrics for H4 analysis."""
    periods = [
        min_period * ((max_period / min_period) ** (i / max(n_pairs - 1, 1)))
        for i in range(n_pairs)
    ]
    omegas = [2.0 * math.pi / p for p in periods]
    fisher_rms = math.sqrt(sum(w * w for w in omegas) / n_pairs)

    dt_table: dict[str, dict[str, float]] = {}
    for dt in probe_dts:
        phases = [dt * w for w in omegas]
        mean_cos = sum(math.cos(ph) for ph in phases) / n_pairs
        rot_dist = math.sqrt(max(0.0, sum(2.0 - 2.0 * math.cos(ph) for ph in phases) / n_pairs))
        dt_table[f"{dt:.3f}s"] = {
            "max_angle_rad": round(phases[0], 4),
            "max_cycles": round(phases[0] / (2.0 * math.pi), 4),
            "min_angle_rad": round(phases[-1], 4),
            "mean_cos_kernel": round(mean_cos, 5),
            "rms_rot_dist": round(rot_dist, 5),
        }

    def _max_sidelobe(t_min: float, t_max: float, n_pts: int = 2001) -> dict[str, float]:
        best_sim = -2.0
        best_dt = t_min
        for i in range(n_pts):
            t = t_min + (t_max - t_min) * i / (n_pts - 1)
            sim = sum(math.cos(t * w) for w in omegas) / n_pairs
            if sim > best_sim:
                best_sim = sim
                best_dt = t
        return {"max_cos_sim": round(best_sim, 5), "at_dt_s": round(best_dt, 4)}

    return {
        "min_period_s": min_period,
        "max_period_s": max_period,
        "n_pairs": n_pairs,
        "fisher_rms_rad_per_s": round(fisher_rms, 3),
        "dt_profile": dt_table,
        "sidelobe_0p05_to_2s": _max_sidelobe(0.05, 2.0),
        "sidelobe_0p5_to_5s": _max_sidelobe(0.5, 5.0),
        "sidelobe_0p5_to_30s": _max_sidelobe(0.5, 30.0),
    }
