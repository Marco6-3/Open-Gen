"""Centralized dynamic model registry for Exp015 (Agents A-F + Reference Baselines).

Auto-discovers `exp015.models.agent_a` .. `exp015.models.agent_f` via `importlib` whenever
present on disk, and wraps `Ref-MW-CTAttn`, `Ref-LMW-Mamba`, and `Ref-Sync-ZOH-Grid` from
`exp013.models` (without modifying `exp013/`) with strict `float64` `t_arrival <= t_now`
causality, `N=0` zero-output guards, `+1000s` clock-shift invariance, and `ablate_mode` hooks.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any

import torch
import torch.nn as nn
from torch import Tensor

from exp011_mve.models import AsyncTransformerModel
from exp012.models import LMWMambaModel, patch_mamba_dt_layers_chunked
from exp013.models import SyncZOHResampleModel, build_exp013_model
from exp015.contracts import (
    ARM_GRID_STEPS,
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    SENSOR_DIM,
    compute_causal_event_mask,
    validate_candidate_contract,
)

AGENT_MODULES: tuple[str, ...] = (
    "exp015.models.agent_a",
    "exp015.models.agent_b",
    "exp015.models.agent_c",
    "exp015.models.agent_d",
    "exp015.models.agent_e",
    "exp015.models.agent_f",
)

MAX_NOVEL_CANDIDATES = 12

REFERENCE_SPECS: dict[str, dict[str, Any]] = {
    "Ref-MW-CTAttn": {
        "agent": "Reference",
        "family": "Measure_Weighted_CT_Attention",
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_reference_baseline": True,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_timestamps", "no_modality_id", "no_cross_modal"],
        "exp013_name": "MW-CTAttn",
    },
    "Ref-LMW-Mamba": {
        "agent": "Reference",
        "family": "Local_Measure_Anchor_Mamba_Dt",
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_reference_baseline": True,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_timestamps", "no_modality_id", "no_cross_modal"],
        "exp013_name": "LMW-Mamba",
    },
    "Ref-Sync-ZOH-Grid": {
        "agent": "Reference",
        "family": "Synchronous_ZOH_Grid_Transformer",
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_reference_baseline": True,
        "is_baseline_challenger": False,
        "ablation_switches": ["no_timestamps", "no_cross_modal"],
        "exp013_name": "Sync-ZOH-Grid",
    },
}


def _resample_zoh_float64_safe(
    zoh_mod: SyncZOHResampleModel,
    times_64: Tensor,
    vals: Tensor,
    source_ids: Tensor,
    valid_mask: Tensor,
    t_now_64: Tensor,
) -> Tensor:
    """Sub-millisecond accurate `float64` ZOH resampler with symmetric tie-averaging (no `+1e4` ULP loss)."""
    bsz, _, _ = vals.shape
    g = zoh_mod.grid_steps
    offsets = torch.linspace(-zoh_mod.window_s, 0.0, g, device=times_64.device, dtype=torch.float64)
    grid_t = t_now_64.view(bsz, 1) + offsets.unsqueeze(0)  # [B, G] float64

    t_64 = times_64.unsqueeze(1)  # [B, 1, N]
    causal_ok = (t_64 <= (grid_t.unsqueeze(2) + 1e-11)) & valid_mask.unsqueeze(1)  # [B, G, N]

    frames: list[Tensor] = []
    neg_inf = torch.tensor(-1e18, device=times_64.device, dtype=torch.float64)
    for m in range(zoh_mod.n_active_sources):
        lo, hi = zoh_mod.source_slices[m]
        vals_m = vals[:, :, lo:hi]  # [B, N, dm]
        src_m = (source_ids == m).unsqueeze(1) & causal_ok  # [B, G, N]
        has_m = src_m.any(dim=-1, keepdim=True)  # [B, G, 1]
        masked_t = torch.where(src_m, t_64, neg_inf)
        max_t = masked_t.max(dim=-1, keepdim=True).values  # [B, G, 1]
        is_latest = src_m & ((t_64 - max_t).abs() <= 1e-12)  # [B, G, N] permutation-invariant tie average
        tie_cnt = is_latest.sum(dim=-1, keepdim=True).clamp(min=1).to(vals.dtype)
        weights_m = is_latest.to(vals.dtype) / tie_cnt  # [B, G, N]
        gathered = torch.matmul(weights_m, vals_m)  # [B, G, dm]
        gathered = torch.where(has_m, gathered, torch.zeros_like(gathered))
        frames.append(gathered)
        frames.append(has_m.to(vals.dtype))
    return torch.cat(frames, dim=-1)


class ReferenceModelWrapper(nn.Module):
    """Wraps `exp013.models` baselines to satisfy all Exp015 causal, precision, and ablation contracts."""

    def __init__(
        self,
        ref_name: str,
        backbone: nn.Module,
        d_out: int,
        d_model: int,
        source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
    ) -> None:
        super().__init__()
        self.ref_name = ref_name
        self.backbone = backbone
        self.d_out = d_out
        self.d_model = d_model
        self.source_slices = source_slices
        self.ablate_mode: str | None = None

    def _forward_nonempty_backbone(
        self,
        rel_times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        causal_mask: Tensor,
        rel_q_times: Tensor,
        times_64: Tensor,
        t_now_64: Tensor,
        return_attn: bool = False,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        if isinstance(self.backbone, SyncZOHResampleModel):
            bsz = rel_times.shape[0]
            zoh_frames = _resample_zoh_float64_safe(
                self.backbone, times_64, vals, source_ids, causal_mask, t_now_64
            )
            x = self.backbone.frame_proj(zoh_frames) + self.backbone.grid_pe.to(zoh_frames.dtype)
            grid_mask = torch.ones((bsz, self.backbone.grid_steps), device=vals.device, dtype=torch.bool)
            dummy_t = torch.zeros((bsz, self.backbone.grid_steps), device=vals.device, dtype=torch.float32)
            for layer in self.backbone.layers:
                x = layer(x, dummy_t, grid_mask, None)
            x = self.backbone.final_norm(x)

            from exp011_mve.models import continuous_sinusoidal_pe

            q = self.backbone.query_token.expand(bsz, rel_q_times.shape[1], -1).to(x.dtype)
            q = q + continuous_sinusoidal_pe(rel_q_times, self.backbone.d_model).to(x.dtype)
            h, attn_w = self.backbone.cross_attn(
                self.backbone.norm_q(q),
                self.backbone.norm_kv(x),
                self.backbone.norm_kv(x),
                need_weights=return_attn,
            )
            q = q + h
            q = q + self.backbone.ff(self.backbone.norm_ff(q))
            pred = self.backbone.head(q)
            aux: dict[str, Any] = {}
            if return_attn and attn_w is not None:
                aux["attn_weights"] = attn_w
            return pred, q, aux

        return self.backbone(
            rel_times,
            vals,
            source_ids,
            weights,
            causal_mask,
            rel_q_times,
            return_attn=return_attn,
        )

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
        causal_mask = compute_causal_event_mask(times, valid_mask, q_times, arrival_times=arrival_times)
        has_obs = causal_mask.any(dim=1)  # [B] bool on device (zero CUDA->CPU sync!)

        t_now_64 = q_times[:, 0:1].to(torch.float64)
        times_64 = times.to(torch.float64)
        rel_times = (times_64 - t_now_64).to(torch.float32)
        rel_q_times = (q_times.to(torch.float64) - t_now_64).to(torch.float32)

        eff_vals = torch.where(causal_mask.unsqueeze(-1), vals, torch.zeros_like(vals))
        eff_weights = torch.where(causal_mask, weights.to(torch.float32), torch.zeros_like(rel_times))
        eff_src = torch.where(causal_mask, source_ids, torch.zeros_like(source_ids))

        if self.ablate_mode == "no_timestamps":
            rel_times = torch.zeros_like(rel_times)
            times_64 = t_now_64.expand_as(times_64)
            eff_weights = torch.where(causal_mask, torch.ones_like(eff_weights), torch.zeros_like(eff_weights))
        elif self.ablate_mode == "no_modality_id":
            eff_src = torch.zeros_like(eff_src)

        # Safe mask for empty rows: enable dummy slot 0 during attention softmax to prevent 0/0 NaN,
        # then zero out predictions/latents on empty rows via torch.where(has_obs_3d, ..., 0.0).
        safe_mask = causal_mask.clone()
        safe_mask[:, 0] = safe_mask[:, 0] | (~has_obs)

        if self.ablate_mode == "no_cross_modal":
            mod_preds: list[Tensor] = []
            mod_lats: list[Tensor] = []
            mod_has: list[Tensor] = []
            for m in range(len(self.source_slices)):
                m_mask = causal_mask & (eff_src == m)
                m_has = m_mask.any(dim=1)  # [B]
                m_safe_mask = m_mask.clone()
                m_safe_mask[:, 0] = m_safe_mask[:, 0] | (~m_has)
                p_m, l_m, _ = self._forward_nonempty_backbone(
                    rel_times,
                    torch.where(m_mask.unsqueeze(-1), eff_vals, torch.zeros_like(eff_vals)),
                    eff_src,
                    torch.where(m_mask, eff_weights, torch.zeros_like(eff_weights)),
                    m_safe_mask,
                    rel_q_times,
                    times_64,
                    t_now_64,
                    return_attn=False,
                )
                m_has_3d = m_has.view(bsz, 1, 1)
                mod_preds.append(torch.where(m_has_3d, p_m, torch.zeros_like(p_m)))
                mod_lats.append(torch.where(m_has_3d, l_m, torch.zeros_like(l_m)))
                mod_has.append(m_has.to(p_m.dtype).view(bsz, 1, 1))
            denom = torch.stack(mod_has, dim=0).sum(dim=0).clamp(min=1.0)
            pred = torch.stack(mod_preds, dim=0).sum(dim=0) / denom
            lat = torch.stack(mod_lats, dim=0).sum(dim=0) / denom
            aux: dict[str, Any] = {"ablate_mode": "no_cross_modal"}
        else:
            # SyncZOH and LMWMamba use exact causal_mask (built-in has_m / null_col handles 0-event rows);
            # AsyncTransformerModel uses safe_mask to prevent all-masked softmax NaN before zeroing empty rows.
            mask_for_backbone = causal_mask if isinstance(self.backbone, (SyncZOHResampleModel, LMWMambaModel)) else safe_mask
            pred, lat, aux = self._forward_nonempty_backbone(
                rel_times,
                eff_vals,
                eff_src,
                eff_weights,
                mask_for_backbone,
                rel_q_times,
                times_64,
                t_now_64,
                return_attn=return_attn,
            )

        has_obs_3d = has_obs.view(bsz, 1, 1)
        pred = torch.where(has_obs_3d, pred, torch.zeros_like(pred))
        lat = torch.where(has_obs_3d, lat, torch.zeros_like(lat))
        return pred, lat, dict(aux)


def build_reference_model(
    name: str,
    d_in: int = SENSOR_DIM,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
    window_s: float = ARM_WINDOW_S,
    scale: str = "2M",
) -> nn.Module:
    """Build wrapped reference baseline at `scale in ('2M', '8M', '32M')`."""
    if name not in REFERENCE_SPECS:
        raise KeyError(f"Unknown reference model: {name!r}")
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale {scale!r}")

    if scale == "2M":
        exp013_name = REFERENCE_SPECS[name]["exp013_name"]
        backbone = build_exp013_model(
            exp013_name,
            d_in=d_in,
            d_out=d_out,
            n_active_sources=len(source_slices),
            source_slices=source_slices,
            window_s=window_s,
            grid_steps=ARM_GRID_STEPS,
        )
        return ReferenceModelWrapper(name, backbone, d_out=d_out, d_model=192, source_slices=source_slices)

    if name == "Ref-MW-CTAttn":
        cfg = (
            dict(d_model=320, n_heads=8, n_layers=6, d_ff=1136)
            if scale == "8M"
            else dict(d_model=576, n_heads=12, n_layers=8, d_ff=1952)
        )
        backbone = AsyncTransformerModel(d_in=d_in, d_out=d_out, num_sources=16, time_mode="mw_ctrope", **cfg)
        return ReferenceModelWrapper(name, backbone, d_out=d_out, d_model=cfg["d_model"], source_slices=source_slices)

    if name == "Ref-Sync-ZOH-Grid":
        cfg = (
            dict(d_model=320, n_heads=8, n_layers=6, d_ff=1136)
            if scale == "8M"
            else dict(d_model=576, n_heads=12, n_layers=8, d_ff=1952)
        )
        backbone = SyncZOHResampleModel(
            d_in=d_in,
            d_out=d_out,
            n_active_sources=len(source_slices),
            source_slices=source_slices,
            grid_steps=ARM_GRID_STEPS,
            window_s=window_s,
            **cfg,
        )
        return ReferenceModelWrapper(name, backbone, d_out=d_out, d_model=cfg["d_model"], source_slices=source_slices)

    # Ref-LMW-Mamba at 8M / 32M
    if scale == "8M":
        d_m = 384
        backbone = patch_mamba_dt_layers_chunked(
            LMWMambaModel(
                d_in=d_in,
                d_out=d_out,
                num_sources=16,
                d_model=d_m,
                n_heads=8,
                d_ff=1408,
                d_inner=768,
                d_state=16,
                n_anchors=36 if window_s <= 1.5 else 64,
                window_s=window_s,
            )
        )
    else:
        d_m = 768
        backbone = patch_mamba_dt_layers_chunked(
            LMWMambaModel(
                d_in=d_in,
                d_out=d_out,
                num_sources=16,
                d_model=d_m,
                n_heads=12,
                d_ff=2816,
                d_inner=1536,
                d_state=16,
                n_anchors=36 if window_s <= 1.5 else 64,
                window_s=window_s,
            )
        )
    return ReferenceModelWrapper(name, backbone, d_out=d_out, d_model=d_m, source_slices=source_slices)


_REGISTRY_CACHE: dict[str, dict[str, Any]] | None = None
_DISCOVERED_MODULES: set[str] = set()


def _normalize_entry(
    name: str,
    raw_spec: dict[str, Any],
    module_name: str,
    builder: Any,
) -> dict[str, Any]:
    is_ref = bool(raw_spec.get("is_reference_baseline", False))
    is_challenger_base = bool(raw_spec.get("is_baseline_challenger", False))
    low_param = bool(raw_spec.get("low_param_reference", False))
    if "uses_geometric_prior" not in raw_spec or not isinstance(raw_spec["uses_geometric_prior"], bool):
        raise ValueError(f"Model {name!r} in {module_name} missing boolean 'uses_geometric_prior'")
    is_novel = (not is_ref) and (not is_challenger_base) and (not low_param)

    merged_spec = dict(raw_spec)
    merged_spec.update(
        {
            "name": name,
            "module": module_name,
            "is_reference_baseline": is_ref,
            "is_baseline_challenger": is_challenger_base,
            "low_param_reference": low_param,
            "is_novel_candidate": is_novel,
        }
    )
    return {
        "name": name,
        "module": module_name,
        "agent": str(raw_spec.get("agent", module_name.rsplit(".", 1)[-1])),
        "family": str(raw_spec.get("family", "unknown")),
        "uses_geometric_prior": raw_spec["uses_geometric_prior"],
        "low_param_reference": low_param,
        "is_reference_baseline": is_ref,
        "is_baseline_challenger": is_challenger_base,
        "is_novel_candidate": is_novel,
        "spec": merged_spec,
        "builder": builder,
    }


def discover_registry(force_reload: bool = False) -> dict[str, dict[str, Any]]:
    """Dynamically discover all available Agent A-F candidates and reference baselines."""
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is not None and not force_reload:
        # Check if any previously absent agent module has now landed on disk
        newly_available = False
        for mod_name in AGENT_MODULES:
            if mod_name not in _DISCOVERED_MODULES:
                importlib.invalidate_caches()
                if importlib.util.find_spec(mod_name) is not None:
                    newly_available = True
                    break
        if not newly_available:
            return dict(_REGISTRY_CACHE)

    importlib.invalidate_caches()
    reg: dict[str, dict[str, Any]] = {}
    for ref_name, ref_spec in REFERENCE_SPECS.items():
        reg[ref_name] = _normalize_entry(ref_name, ref_spec, "exp015.models.registry", build_reference_model)

    for mod_name in AGENT_MODULES:
        try:
            if force_reload and mod_name in sys.modules:
                mod = importlib.reload(sys.modules[mod_name])
            else:
                mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name == mod_name:
                continue
            raise

        _DISCOVERED_MODULES.add(mod_name)
        cand_specs = getattr(mod, "CANDIDATE_SPECS", None)
        build_fn = getattr(mod, "build_candidate", None)
        if not isinstance(cand_specs, dict) or not callable(build_fn):
            raise AttributeError(
                f"{mod_name} must export `CANDIDATE_SPECS: dict` and `build_candidate(...) -> nn.Module`"
            )
        for cand_name, spec in cand_specs.items():
            if cand_name in reg:
                raise ValueError(f"Duplicate model name {cand_name!r} registered by {mod_name}")
            reg[cand_name] = _normalize_entry(cand_name, spec, mod_name, build_fn)

    _REGISTRY_CACHE = reg
    return dict(reg)


def list_registered_models(
    include_references: bool = True,
    include_challenger_baselines: bool = True,
    novel_only: bool = False,
    force_reload: bool = False,
) -> list[str]:
    """List registered model names filtered by role."""
    reg = discover_registry(force_reload=force_reload)
    names: list[str] = []
    for name, entry in reg.items():
        if novel_only:
            if entry["is_novel_candidate"]:
                names.append(name)
            continue
        if not include_references and entry["is_reference_baseline"]:
            continue
        if not include_challenger_baselines and (
            entry["is_baseline_challenger"] or entry["low_param_reference"]
        ):
            continue
        names.append(name)
    return names


def list_novel_candidates(force_reload: bool = False) -> list[str]:
    """List strictly novel competing candidates (must be <= 12 across Agents A-F)."""
    return list_registered_models(novel_only=True, force_reload=force_reload)


def list_reference_models() -> list[str]:
    """List wrapped Exp013 reference baselines."""
    return list(REFERENCE_SPECS.keys())


def get_model_spec(name: str, force_reload: bool = False) -> dict[str, Any]:
    """Return normalized metadata spec for a registered model."""
    reg = discover_registry(force_reload=force_reload)
    if name not in reg:
        raise KeyError(f"Model {name!r} is not registered. Available: {sorted(reg)}")
    return dict(reg[name]["spec"])


def build_registered_model(
    name: str,
    d_in: int = SENSOR_DIM,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ARM_SOURCE_SLICES,
    window_s: float = ARM_WINDOW_S,
    scale: str = "2M",
    force_reload: bool = False,
) -> nn.Module:
    """Instantiate any registered model by name and parameter scale (`'2M'`, `'8M'`, `'32M'`)."""
    reg = discover_registry(force_reload=force_reload)
    if name not in reg:
        raise KeyError(f"Model {name!r} is not registered. Available: {sorted(reg)}")
    builder = reg[name]["builder"]
    return builder(
        name,
        d_in=d_in,
        d_out=d_out,
        source_slices=source_slices,
        window_s=window_s,
        scale=scale,
    )


build_exp015_model = build_registered_model


def validate_all_registered_models(
    scales_to_check: tuple[str, ...] = ("2M",),
    force_reload: bool = True,
) -> dict[str, dict[str, Any]]:
    """Audit novel-candidate count (<= 12) and run full contract validation on every registered model."""
    reg = discover_registry(force_reload=force_reload)
    novel = [n for n, e in reg.items() if e["is_novel_candidate"]]
    if len(novel) > MAX_NOVEL_CANDIDATES:
        raise ValueError(
            f"Registered {len(novel)} novel candidates ({novel}), exceeding max {MAX_NOVEL_CANDIDATES}"
        )
    results: dict[str, dict[str, Any]] = {}
    for name, entry in reg.items():
        results[name] = validate_candidate_contract(
            name=name,
            spec=entry["spec"],
            builder=entry["builder"],
            scales_to_check=scales_to_check,
        )
    return results


__all__ = [
    "AGENT_MODULES",
    "MAX_NOVEL_CANDIDATES",
    "REFERENCE_SPECS",
    "ReferenceModelWrapper",
    "build_exp015_model",
    "build_reference_model",
    "build_registered_model",
    "discover_registry",
    "get_model_spec",
    "list_novel_candidates",
    "list_reference_models",
    "list_registered_models",
    "validate_all_registered_models",
]
