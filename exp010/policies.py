"""Minimal replaceable policy backbones for Exp010 (Hypothesis v0 vs Chronos-style vs Oracle).

1. ``OpenGenV0Adapter``: Zero-edit wrapper around untouched ``open_gen/gen_model.py``
   (Hypothesis v0), fixing Exp009's hardcoded ``delta_s=0.04`` and exposing per-layer
   trunk activations cleanly for ``probes_v2``.
2. ``ChronosJointTimePolicy``: Clean joint-physical-time Transformer DiT where both
   observations (t_o) and EVERY queried action step (t_{a,j} = t_decide + d_t + j*dt_a)
   attend through the same replaceable ``PhysicalTimeEncoder`` (supporting ``index_pos``,
   ``add_time_fourier``, ``rope_chronos``, ``rope_opengen_v0``, and band ablations),
   with selectable unified objective (``flow_matching`` or ``clean_l1``).
3. ``estimate_policy_macs``: Analytic MACs estimator for rigorous iso-FLOPs controls.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import opengen_lab.gen_core as core
from exp008.gpu_runner import make_scaled_gen_config
from exp010.contracts import ACT_DIM, OBS_DIM, PhysicalTimeBatch
from exp010.encoders import (
    PhysicalTimeEncoder,
    TimeEncoderConfig,
    apply_partial_rope,
    make_time_encoder_config,
)
from open_gen.gen_model import RMSNorm, Stream, SwiGLU


@dataclass(frozen=True)
class ChronosPolicyConfig:
    scale_name: str = "tiny_debug"
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    ffn_hidden: int = 192
    obs_dim: int = OBS_DIM
    act_dim: int = ACT_DIM
    objective: str = "flow_matching"  # "flow_matching" | "clean_l1"
    flow_steps: int = 4
    time_encoder: TimeEncoderConfig = TimeEncoderConfig()


def make_chronos_config(
    scale: str = "tiny_debug",
    *,
    time_preset: str = "rope_chronos",
    objective: str = "flow_matching",
    flow_steps: int = 4,
    time_overrides: dict[str, Any] | None = None,
) -> ChronosPolicyConfig:
    """Scale presets roughly matched to OpenGen-v0 (2.08M, 32.7M, 97.3M) plus tiny CPU debug."""
    # (d_model, n_layers, n_heads, ffn_hidden) — matched within < 3% of OpenGen-v0 scales!
    presets: dict[str, tuple[int, int, int, int]] = {
        "tiny_debug": (64, 2, 4, 176),
        "medium": (160, 5, 5, 416),       # ~2.09M params (head_dim=32; OpenGen-v0 = 2.08M)
        "xl_30m": (512, 8, 8, 1280),      # ~32.9M params (head_dim=64 -> exact 16-pair Chronos; OpenGen-v0 = 32.7M)
        "xxl_100m": (768, 11, 12, 1792),  # ~98.1M params (head_dim=64 -> exact 16-pair Chronos; OpenGen-v0 = 97.3M)
    }
    if scale not in presets:
        raise ValueError(f"Unknown Chronos scale: {scale!r}")
    d_model, n_layers, n_heads, ffn_hidden = presets[scale]
    tcfg = make_time_encoder_config(time_preset, **(time_overrides or {}))
    return ChronosPolicyConfig(
        scale_name=scale,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_hidden=ffn_hidden,
        objective=objective,
        flow_steps=flow_steps,
        time_encoder=tcfg,
    )


def _sinusoidal_scalar(val: Tensor, dim: int, max_period: float = 1000.0) -> Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=val.device, dtype=torch.float32)
        / max(half - 1, 1)
    )
    args = val.to(torch.float32).unsqueeze(-1) * freqs
    out = torch.cat((args.sin(), args.cos()), dim=-1)
    if dim % 2 == 1:
        out = F.pad(out, (0, 1))
    return out.to(val.dtype)


class _JointPhysicalTimeBlock(nn.Module):
    """Pre-norm Transformer block with physical-time RoPE and AdaLN flow-step conditioning."""

    def __init__(self, d_model: int, n_heads: int, ffn_hidden: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ffn_hidden)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 4 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: Tensor,
        step_cond: Tensor,
        attn_mask: Tensor,
        rope: tuple[Tensor, Tensor] | None,
    ) -> Tensor:
        b, n, d = x.shape
        shift1, scale1, shift2, scale2 = self.ada(step_cond).unsqueeze(1).chunk(4, dim=-1)
        h = self.norm1(x) * (1.0 + scale1) + shift1
        qkv = self.qkv(h).view(b, n, 3, self.n_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(1, 2))
        k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = apply_partial_rope(q, cos, sin)
            k = apply_partial_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.proj(out)
        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + self.ffn(h2)
        return x


class ChronosJointTimePolicy(nn.Module):
    """Joint observation+action physical-time DiT policy (Chronos Policy formulation).

    Observations enter at capture times ``t_o`` and every action chunk step enters
    at its queried execution time ``t_{a,j} = t_decide + d_t + j * dt_a``.
    Attention uses a block-causal mask:
      - Observation tokens attend only to valid observation tokens;
      - Action tokens attend to all valid observation tokens and all action tokens.
    """

    def __init__(self, cfg: ChronosPolicyConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.cfg = cfg
        head_dim = cfg.d_model // cfg.n_heads
        self.obs_proj = nn.Sequential(
            nn.Linear(cfg.obs_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.act_proj = nn.Linear(cfg.act_dim, cfg.d_model)
        self.role_embed = nn.Embedding(2, cfg.d_model)  # 0=obs, 1=action
        self.mod_embed = nn.Embedding(8, cfg.d_model)   # 0=PAD, 1..7=Modality+1
        self.time_encoder = PhysicalTimeEncoder(cfg.d_model, head_dim, cfg.time_encoder)
        self.step_mlp = nn.Sequential(
            nn.Linear(64, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.blocks = nn.ModuleList(
            [
                _JointPhysicalTimeBlock(cfg.d_model, cfg.n_heads, cfg.ffn_hidden)
                for _ in range(cfg.n_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.d_model)
        self.out_head = nn.Linear(cfg.d_model, cfg.act_dim)

    def _build_joint_mask(self, obs_valid: Tensor, horizon: int) -> Tensor:
        b, t_o = obs_valid.shape
        n = t_o + horizon
        # allowed[b, q, k]
        obs_ok = obs_valid.unsqueeze(1).expand(b, n, t_o)
        act_cols_for_obs = torch.zeros(b, t_o, horizon, dtype=torch.bool, device=obs_valid.device)
        act_cols_for_act = torch.ones(b, horizon, horizon, dtype=torch.bool, device=obs_valid.device)
        act_cols = torch.cat((act_cols_for_obs, act_cols_for_act), dim=1)
        allowed = torch.cat((obs_ok, act_cols), dim=2)
        # Keep diagonal allowed so fully padded rows never produce NaN softmax
        eye = torch.eye(n, dtype=torch.bool, device=obs_valid.device).unsqueeze(0)
        return (allowed | eye).unsqueeze(1)  # [B, 1, N, N]

    def forward_denoiser(
        self,
        batch: PhysicalTimeBatch,
        noisy_actions: Tensor,
        flow_time: Tensor,
        *,
        return_layer_hidden: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        b, t_o, _ = batch.obs_tokens.shape
        h = noisy_actions.shape[1]
        dev = batch.device

        obs_h = self.obs_proj(batch.obs_tokens)
        mod_idx = (batch.obs_modality + 1).clamp(0, 7)
        obs_h = obs_h + self.mod_embed(mod_idx) + self.role_embed(
            torch.zeros(b, t_o, dtype=torch.long, device=dev)
        )
        act_h = self.act_proj(noisy_actions) + self.role_embed(
            torch.ones(b, h, dtype=torch.long, device=dev)
        )
        x = torch.cat((obs_h, act_h), dim=1)  # [B, T_o + H, D]

        rel_times = torch.cat((batch.obs_rel_times_s, batch.action_rel_times_s), dim=1)
        # Mask padded obs timestamps to 0.0 so they never overflow
        pad_mask = torch.cat(
            (batch.obs_valid, torch.ones(b, h, dtype=torch.bool, device=dev)), dim=1
        )
        rel_times = torch.where(pad_mask, rel_times, torch.zeros_like(rel_times))

        t_bias = self.time_encoder.token_time_bias(rel_times)
        if t_bias is not None:
            x = x + t_bias
        rope = self.time_encoder.rope_factors(rel_times)
        attn_mask = self._build_joint_mask(batch.obs_valid, h)
        step_cond = self.step_mlp(_sinusoidal_scalar(flow_time, 64))

        layer_hidden: list[Tensor] = []
        for blk in self.blocks:
            x = blk(x, step_cond, attn_mask, rope)
            if return_layer_hidden:
                # Action-query hidden state at first action slot (index t_o)
                layer_hidden.append(x[:, t_o, :].detach())

        pred = self.out_head(self.out_norm(x[:, t_o:, :]))
        aux: dict[str, Any] = {}
        if return_layer_hidden:
            aux["layer_hidden"] = layer_hidden
        return pred, aux

    def compute_loss(self, batch: PhysicalTimeBatch) -> tuple[Tensor, dict[str, float]]:
        b = batch.batch_size
        dev = batch.device
        tgt = batch.action_targets
        chan = batch.action_valid.unsqueeze(1).expand_as(tgt).to(tgt.dtype)
        denom = chan.sum().clamp(min=1.0)

        if self.cfg.objective == "clean_l1":
            # Diffusion-style clean-action L1 prediction (matching Chronos Policy Eq. 7-8)
            s = torch.rand(b, device=dev, dtype=tgt.dtype)
            eps = torch.randn_like(tgt) * 0.25
            noisy = s.view(b, 1, 1) * tgt + (1.0 - s.view(b, 1, 1)) * eps
            pred_clean, _ = self.forward_denoiser(batch, noisy, s)
            loss = ((pred_clean - tgt).abs() * chan).sum() / denom
            return loss, {"loss": float(loss.detach()), "objective": 1.0}

        # Rectified Flow matching (aligned with OpenGen-v0 for fair H2 objective control)
        s = torch.rand(b, device=dev, dtype=tgt.dtype) * 0.90
        eps = torch.randn_like(tgt) * 0.25
        s3 = s.view(b, 1, 1)
        noisy = s3 * tgt + (1.0 - s3) * eps
        pred_vel, _ = self.forward_denoiser(batch, noisy, s)
        target_vel = tgt - eps
        loss = (((1.0 - s3) ** 2) * ((pred_vel - target_vel) ** 2) * chan).sum() / denom
        return loss, {"loss": float(loss.detach()), "objective": 0.0}

    @torch.no_grad()
    def predict_chunk(
        self,
        batch: PhysicalTimeBatch,
        *,
        steps: int | None = None,
        return_layer_hidden: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        was_training = self.training
        self.eval()
        n_steps = steps or self.cfg.flow_steps
        b = batch.batch_size
        h = batch.horizon
        dev = batch.device
        a = torch.zeros(b, h, self.cfg.act_dim, device=dev, dtype=batch.obs_tokens.dtype)
        aux_last: dict[str, Any] = {}

        if self.cfg.objective == "clean_l1":
            for i in range(n_steps):
                s = torch.full((b,), i / max(n_steps, 1), device=dev, dtype=a.dtype)
                pred_clean, aux_last = self.forward_denoiser(
                    batch, a, s, return_layer_hidden=(return_layer_hidden and i == n_steps - 1)
                )
                frac = (i + 1) / max(n_steps, 1)
                a = frac * pred_clean + (1.0 - frac) * a
        else:
            dt = 1.0 / max(n_steps, 1)
            for i in range(n_steps):
                s = torch.full((b,), i * dt, device=dev, dtype=a.dtype)
                vel, aux_last = self.forward_denoiser(
                    batch, a, s, return_layer_hidden=(return_layer_hidden and i == n_steps - 1)
                )
                a = a + dt * vel

        if was_training:
            self.train()
        return a, aux_last


class OpenGenV0Adapter(nn.Module):
    """Zero-edit adapter around untouched ``open_gen/gen_model.py`` (Hypothesis v0).

    Fixes Exp009's hardcoded ``delta_s=0.04`` by forwarding per-sample ``batch.start_delay_s``
    directly into ``GenModel`` and ``ActionExpert``, while preserving ``open_gen/gen_model.py``
    without any source modifications.
    """

    def __init__(self, scale: str = "medium", horizon: int = 5, flow_steps: int = 4) -> None:
        super().__init__()
        self.scale = scale
        self.horizon = horizon
        self.flow_steps = flow_steps
        self.gen_cfg = make_scaled_gen_config(scale, horizon=horizon)
        self.model = core.build_lab_gen_model(self.gen_cfg)

    def _to_gen_batch(self, batch: PhysicalTimeBatch) -> Any:
        b = batch.batch_size
        dev = batch.device
        # Use relative seconds anchored at t_decide_ns=0.0 so shift invariance is exact!
        obs_rel = batch.obs_rel_times_s
        obs_rel = torch.where(batch.obs_valid, obs_rel, torch.full_like(obs_rel, -1.0))
        qt = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        prefixes = torch.zeros(b, 1, self.gen_cfg.action_space.prefix_steps, ACT_DIM, device=dev)
        targets = batch.action_targets.unsqueeze(1)
        pnow = batch.pnow.unsqueeze(1)
        gb = core.pack_sensorimotor_batch(
            self.gen_cfg,
            proprio_seq=batch.obs_tokens,
            proprio_times=obs_rel,
            query_times=qt,
            action_prefixes=prefixes,
            action_targets=targets,
            proprio_At_queries=pnow,
        )
        # Override action_valid to match the batch's exact active channels
        gb.action_valid = batch.action_valid.to(dev)
        return gb

    def compute_loss(self, batch: PhysicalTimeBatch) -> tuple[Tensor, dict[str, float]]:
        gb = self._to_gen_batch(batch)
        delta = batch.start_delay_s.clamp(min=0.0)
        return core.compute_opengen_training_loss(self.model, gb, delta=delta)

    @torch.no_grad()
    def predict_chunk(
        self,
        batch: PhysicalTimeBatch,
        *,
        steps: int | None = None,
        return_layer_hidden: bool = False,
    ) -> tuple[Tensor, dict[str, Any]]:
        was_training = self.training
        self.eval()
        gb = self._to_gen_batch(batch)
        delta = batch.start_delay_s.clamp(min=0.0)

        captured: dict[int, Tensor] = {}
        hooks = []
        if return_layer_hidden:
            for li, blk in enumerate(self.model.trunk.layers):
                def _mk(idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out_t: Tensor) -> None:
                        captured[idx] = out_t.detach()
                    return _hook
                hooks.append(blk.register_forward_hook(_mk(li)))

        try:
            out = self.model(gb, delta=delta)
            b, k = gb.action_timestamps.shape
            cfg_a = self.model.cfg.action_space
            m = b * k
            cond = out.action_cond.reshape(m, -1)
            latency = delta.view(b, 1).expand(b, k).reshape(-1)
            prefix = gb.action_prefix.reshape(m, cfg_a.prefix_steps, cfg_a.dim)
            n_steps = steps or self.flow_steps
            a = torch.zeros(m, cfg_a.horizon, cfg_a.dim, device=cond.device, dtype=cond.dtype)
            dt = 1.0 / max(n_steps, 1)
            for i in range(n_steps):
                s = torch.full((m,), i * dt, device=cond.device, dtype=cond.dtype)
                a = a + dt * self.model.expert(a, s, cond, latency, prefix)
            chunks = a.view(b, k, cfg_a.horizon, cfg_a.dim)
            adapted = self.model.adapter(chunks, out.embodiment, gb.action_valid)[:, 0, :, :]

            aux: dict[str, Any] = {}
            if return_layer_hidden:
                act_mask = out.stream.stream_ids == int(Stream.ACTION)
                act_idx = act_mask.int().argmax(dim=1)
                ar = torch.arange(b, device=batch.device)
                aux["layer_hidden"] = [
                    captured[li][ar, act_idx, :] for li in range(len(self.model.trunk.layers))
                ]
        finally:
            for hk in hooks:
                hk.remove()
            if was_training:
                self.train()
        return adapted, aux


def estimate_policy_macs(
    *,
    d_model: int,
    n_layers: int,
    ffn_hidden: int,
    seq_len: int,
    flow_steps: int = 4,
) -> dict[str, float]:
    """Analytic forward MACs estimate for strict iso-FLOPs step budgeting."""
    per_pass_attn = n_layers * (4 * seq_len * d_model * d_model + 2 * seq_len * seq_len * d_model)
    per_pass_ffn = n_layers * (3 * seq_len * d_model * ffn_hidden)
    one_pass = per_pass_attn + per_pass_ffn
    return {
        "seq_len": float(seq_len),
        "train_fwd_macs_m": round(one_pass / 1e6, 4),
        "train_fwd_bwd_flops_m": round(6.0 * one_pass / 1e6, 4),  # ~2 FLOPs/MAC * 3 (fwd+bwd)
        "infer_macs_m": round((flow_steps * one_pass) / 1e6, 4),
    }


def count_trainable_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
