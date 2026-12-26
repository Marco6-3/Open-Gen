"""Agent C: Continuous-Time Latent Dynamics Candidates for Exp015.

Addresses the three concrete failure modes observed in streaming `Mamba-Dt` during Exp013
while preserving and extending its continuous-time mid-episode blackout (`C5`) advantage:
  1. Out-of-order delayed arrival (`Exp013-C4`, `-22.2%` drop): resolved by strict `float64`
     causal filtering (`t_capture <= t_now` and `t_arrival <= t_now`) followed by historical
     `t_capture` chronological sorting/re-filtering over the arrived causal window.
  2. Simultaneous multi-sensor zero-step collapse (`Exp013-A S0_sync_20hz`, `NRMSE = 0.9018`):
     resolved by collapsing co-temporal events (`|dt| <= 1e-9`) via associative `float64`
     `scatter_add_` in natural/information parameters `(I_m = sum beta_j * y_j, P_m = sum beta_j)`,
     guaranteeing exact simultaneous-event permutation invariance and strictly positive `dt > 0`
     between distinct physical instants (zero `dt = 0` double-decay).
  3. Shallow cross-modal coupling failure (`Exp013-C ArmReach3D`, `1.4%` SR): resolved by
     multi-compartment precision-weighted belief preservation, explicit causal per-modality
     observation age tracking (`cummax` in `float64`), and per-instant SwiGLU channel mixing.

Exports two distinct parameter-matched (`2M`, `8M`, `32M`) architectures (`uses_geometric_prior=False`):
  - `CTLD-KalmanSSM`: Exact O(log M) parallel Mobius-Riccati 2D damped-oscillator Kalman-SDE
    state-space filter stacked with SwiGLU cross-modal blocks and analytic SDE query evolution.
  - `CTLD-NeuralJumpODE`: Two-level O(log M) exponential jump backbone coupled with K=8 chunked
    nonlinear Exponential-Euler Neural Jump-ODE updates and 6-substep autonomous ODE rollout.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

CAUSAL_EPS_S: float = 1e-11
COTEMPORAL_EPS_S: float = 1e-9

CANDIDATE_SPECS: dict[str, dict[str, Any]] = {
    "CTLD-KalmanSSM": {
        "agent": "Agent_C",
        "family": "Continuous_Time_Latent_Dynamics",
        "description": (
            "Causal capture-sorted natural-parameter co-temporal sensor fusion + exact O(log M) "
            "parallel Mobius-Riccati 2D damped-oscillator Kalman-SDE filter with SwiGLU mixing."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": [
            "no_timestamps",
            "no_decay",
            "no_age",
            "no_modality_id",
            "no_cross_modal",
        ],
    },
    "CTLD-NeuralJumpODE": {
        "agent": "Agent_C",
        "family": "Continuous_Time_Latent_Dynamics",
        "description": (
            "Causal capture-sorted natural-parameter co-temporal sensor fusion + two-level "
            "chunked nonlinear Exponential-Euler Neural Jump-ODE with 6-substep autonomous rollout."
        ),
        "uses_geometric_prior": False,
        "low_param_reference": False,
        "is_baseline_challenger": False,
        "ablation_switches": [
            "no_timestamps",
            "no_decay",
            "no_age",
            "no_modality_id",
            "no_cross_modal",
        ],
    },
}

_KALMAN_SSM_SCALES: dict[str, dict[str, int]] = {
    "2M": {"d_model": 192, "n_layers": 4, "d_ff": 384},
    "8M": {"d_model": 320, "n_layers": 6, "d_ff": 704},
    "32M": {"d_model": 576, "n_layers": 8, "d_ff": 1216},
}

_NEURAL_JUMP_ODE_SCALES: dict[str, dict[str, int]] = {
    "2M": {"d_model": 176, "n_layers": 3, "d_ff": 212, "chunk_size": 8, "rollout_steps": 6},
    "8M": {"d_model": 288, "n_layers": 5, "d_ff": 332, "chunk_size": 8, "rollout_steps": 6},
    "32M": {"d_model": 512, "n_layers": 6, "d_ff": 816, "chunk_size": 8, "rollout_steps": 6},
}


# ---------------------------------------------------------------------------
# Exact Parallel Associative Continuous-Time Scans (Strict FP32 / Complex64)
# ---------------------------------------------------------------------------


def parallel_linear_scan(a: Tensor, b: Tensor) -> Tensor:
    """Exact O(log M) parallel associative scan for h_m = a_m * h_{m-1} + b_m (h_{-1} = 0).

    Supports real float32 and complex64 tensors of shape [B, M, D].
    Position m depends strictly on prefix 0..m, preserving exact batch-padding invariance.
    """
    m_len = a.shape[1]
    a_cur = a
    b_cur = b
    step = 1
    while step < m_len:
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


def parallel_mobius_riccati_scan(
    a2: Tensor,
    q_step: Tensor,
    prec: Tensor,
    var_init: Tensor,
) -> tuple[Tensor, Tensor]:
    """Exact O(log M) parallel associative scan for 1D/isotropic-2D Kalman Riccati variance.

    Solves the coupled continuous-discrete Riccati recursion without sequential Python loops:
      var_minus[m] = a2[m] * var_plus[m-1] + q_step[m],   with var_plus[-1] = var_init
      var_plus[m]  = var_minus[m] / (1 + prec[m] * var_minus[m])

    Via projective 2x2 Mobius composition:
      [u_m; v_m] = [[a2_m, q_m], [prec_m * a2_m, 1 + prec_m * q_m]] @ [u_{m-1}; v_{m-1}]
    normalized at each tree level by positive `t11 >= 1` to prevent overflow/underflow.
    """
    t00 = a2
    t01 = q_step
    t10 = prec * a2
    t11 = 1.0 + prec * q_step

    m_len = a2.shape[1]
    step = 1
    while step < m_len:
        a00, a01 = t00[:, :-step], t01[:, :-step]
        a10, a11 = t10[:, :-step], t11[:, :-step]
        b00, b01 = t00[:, step:], t01[:, step:]
        b10, b11 = t10[:, step:], t11[:, step:]

        c00 = b00 * a00 + b01 * a10
        c01 = b00 * a01 + b01 * a11
        c10 = b10 * a00 + b11 * a10
        c11 = b10 * a01 + b11 * a11

        scale = torch.clamp(c11, min=1e-12)
        t00 = torch.cat([t00[:, :step], c00 / scale], dim=1)
        t01 = torch.cat([t01[:, :step], c01 / scale], dim=1)
        t10 = torch.cat([t10[:, :step], c10 / scale], dim=1)
        t11 = torch.cat([t11[:, :step], c11 / scale], dim=1)
        step *= 2

    num = t00 * var_init + t01
    den = torch.clamp(t10 * var_init + t11, min=1e-12)
    var_plus = torch.clamp(num / den, min=1e-6, max=1e4)

    v_init_col = var_init.expand(a2.shape[0], 1, a2.shape[2])
    var_prev = torch.cat([v_init_col, var_plus[:, :-1]], dim=1)
    var_minus = torch.clamp(a2 * var_prev + q_step, min=1e-6, max=1e4)
    return var_minus, var_plus


# ---------------------------------------------------------------------------
# Shared Building Blocks: SwiGLU, Causal Capture-Time Sorting & Fusion
# ---------------------------------------------------------------------------


class SwiGLUFFN(nn.Module):
    """Pre-LN SwiGLU channel-mixing FFN enabling multiplicative cross-modal state coupling."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.w12 = nn.Linear(d_model, d_ff * 2)
        self.w3 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.w3(F.silu(gate) * up)


def _encode_age_features(mod_age: Tensor, mod_seen: Tensor, window_s: float) -> Tensor:
    """Map per-modality observation age `[..., M]` and seen flags `[..., M]` to `[..., 4*M]`."""
    w_ref = max(float(window_s), 0.05)
    seen_f = mod_seen.to(torch.float32)
    age_s = mod_age * seen_f
    f_norm = torch.clamp(age_s / w_ref, min=0.0, max=10.0)
    f_log = torch.log1p(age_s * 10.0) * seen_f
    f_exp = torch.exp(-age_s / (0.25 * w_ref)) * seen_f
    return torch.cat([f_norm, f_log, f_exp, seen_f], dim=-1)


class _BaseContinuousLatentModel(nn.Module):
    """Shared causal float64 capture-time re-filtering & co-temporal natural-parameter frontend."""

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_model: int,
        source_slices: tuple[tuple[int, int], ...],
        window_s: float,
        num_sources: int = 16,
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_model = d_model
        self.source_slices = source_slices
        self.n_modalities = max(len(source_slices), 3)
        self.window_s = float(window_s)
        self.num_sources = max(num_sources, self.n_modalities + 1, 16)
        self.ablate_mode: str | None = None

        self.val_proj = nn.Linear(d_in, d_model)
        self.src_emb = nn.Embedding(self.num_sources, d_model)
        self.obs_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model * 2),
        )
        self.init_prior = nn.Parameter(torch.ones(d_model, dtype=torch.float32))
        age_dim = self.n_modalities * 4
        self.fuse_in = nn.Linear(d_model * 2 + age_dim, d_model)

    def _causal_sort_and_collapse(
        self,
        rel_t64: Tensor,
        vals_clean: Tensor,
        src_clean: Tensor,
        causal_mask: Tensor,
    ) -> dict[str, Tensor]:
        """Sort causally arrived events by `t_capture` in float64 and fuse `|dt| <= 1e-9` groups."""
        bsz, n_ev, _ = vals_clean.shape
        device = vals_clean.device

        # Sort valid causal events chronologically by relative capture time; push invalid to +1e12
        sort_key64 = torch.where(causal_mask, rel_t64, torch.full_like(rel_t64, 1e12))
        sort_idx = torch.argsort(sort_key64, dim=1, stable=True)

        t_sorted64 = torch.gather(rel_t64, 1, sort_idx)
        valid_sorted = torch.gather(causal_mask, 1, sort_idx)
        vals_sorted = torch.gather(vals_clean, 1, sort_idx.unsqueeze(-1).expand(-1, -1, self.d_in))
        src_sorted = torch.gather(src_clean, 1, sort_idx)

        # Per-event modality-conditioned sensor observation encoding
        tok_in = self.val_proj(vals_sorted) + self.src_emb(src_sorted)
        y_raw, prec_raw = self.obs_mlp(tok_in).chunk(2, dim=-1)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            valid_u = valid_sorted.unsqueeze(-1)
            beta = torch.where(
                valid_u,
                F.softplus(prec_raw.float()) + 1e-3,
                torch.zeros((bsz, n_ev, self.d_model), device=device, dtype=torch.float32),
            )
            eta = beta * torch.where(valid_u, y_raw.float(), torch.zeros_like(beta))

            # Partition sorted valid events into strictly distinct physical instants (|dt| > 1e-9)
            is_new_grp = torch.zeros_like(valid_sorted)
            is_new_grp[:, 0] = valid_sorted[:, 0]
            if n_ev > 1:
                is_new_grp[:, 1:] = valid_sorted[:, 1:] & (
                    (t_sorted64[:, 1:] - t_sorted64[:, :-1]) > COTEMPORAL_EPS_S
                )
            grp_idx = (torch.cumsum(is_new_grp.to(torch.long), dim=1) - 1).clamp(min=0)
            grp_idx_d = grp_idx.unsqueeze(-1).expand(-1, -1, self.d_model)

            # Accumulate simultaneous natural parameters in float64 for exact permutation invariance
            p_grp64 = torch.zeros((bsz, n_ev, self.d_model), device=device, dtype=torch.float64)
            i_grp64 = torch.zeros((bsz, n_ev, self.d_model), device=device, dtype=torch.float64)
            p_grp64.scatter_add_(1, grp_idx_d, beta.to(torch.float64))
            i_grp64.scatter_add_(1, grp_idx_d, eta.to(torch.float64))

            t_sum64 = torch.zeros((bsz, n_ev), device=device, dtype=torch.float64)
            cnt64 = torch.zeros((bsz, n_ev), device=device, dtype=torch.float64)
            t_sum64.scatter_add_(
                1, grp_idx, torch.where(valid_sorted, t_sorted64, torch.zeros_like(t_sorted64))
            )
            cnt64.scatter_add_(1, grp_idx, valid_sorted.to(torch.float64))

            grp_valid = cnt64 > 0.5
            tau_grp64 = torch.where(
                grp_valid, t_sum64 / cnt64.clamp(min=1.0), torch.zeros_like(t_sum64)
            )

            dt_grp = torch.zeros((bsz, n_ev), device=device, dtype=torch.float32)
            if n_ev > 1:
                dt_raw64 = (tau_grp64[:, 1:] - tau_grp64[:, :-1]).clamp(min=0.0, max=50.0)
                dt_grp[:, 1:] = torch.where(
                    grp_valid[:, 1:], dt_raw64.to(torch.float32), torch.zeros_like(dt_grp[:, 1:])
                )

            # Exact per-modality causal staleness via parallel cummax over monotone tau_grp64
            src_clamped = src_sorted.clamp(min=0, max=self.n_modalities - 1)
            src_oh64 = F.one_hot(src_clamped, num_classes=self.n_modalities).to(
                torch.float64
            ) * valid_sorted.unsqueeze(-1).to(torch.float64)
            mod_cnt64 = torch.zeros((bsz, n_ev, self.n_modalities), device=device, dtype=torch.float64)
            mod_cnt64.scatter_add_(
                1, grp_idx.unsqueeze(-1).expand(-1, -1, self.n_modalities), src_oh64
            )
            mod_present = (mod_cnt64 > 0.5) & grp_valid.unsqueeze(-1)
            neg_sentinel = torch.full_like(mod_cnt64, -1e12)
            t_cand64 = torch.where(mod_present, tau_grp64.unsqueeze(-1), neg_sentinel)
            last_mod_t64 = torch.cummax(t_cand64, dim=1).values
            mod_seen = (last_mod_t64 > -1e11) & grp_valid.unsqueeze(-1)
            mod_age = torch.where(
                mod_seen,
                (tau_grp64.unsqueeze(-1) - last_mod_t64).clamp(min=0.0, max=50.0),
                torch.zeros_like(last_mod_t64),
            ).to(torch.float32)

            if self.ablate_mode in ("no_age", "no_timestamps"):
                mod_age = torch.zeros_like(mod_age)
            if self.ablate_mode == "no_modality_id":
                mod_age = torch.zeros_like(mod_age)
                mod_seen = grp_valid.unsqueeze(-1).expand_as(mod_seen)

            p_grp = p_grp64.to(torch.float32)
            i_grp = i_grp64.to(torch.float32)
            prior_p = F.softplus(self.init_prior.float()).view(1, 1, self.d_model) + 1e-2
            y_bar = i_grp / (p_grp + prior_p)
            log_p = torch.log1p(p_grp)
            age_feat = _encode_age_features(mod_age, mod_seen, self.window_s)
            fuse_vec = torch.cat([y_bar, log_p, age_feat], dim=-1)

        x0 = self.fuse_in(fuse_vec.to(tok_in.dtype))
        x0 = torch.where(grp_valid.unsqueeze(-1), x0, torch.zeros_like(x0))

        return {
            "x0": x0,
            "p_grp": p_grp,
            "i_grp": i_grp,
            "tau_grp64": tau_grp64,
            "dt_grp": dt_grp,
            "grp_valid": grp_valid,
            "last_mod_t64": last_mod_t64,
            "sort_idx": sort_idx,
            "grp_idx": grp_idx,
            "valid_sorted": valid_sorted,
            "beta_sorted": beta,
        }

    def _gather_query_context(
        self,
        collapsed: dict[str, Tensor],
        rel_q64: Tensor,
    ) -> dict[str, Tensor]:
        """Locate latest causal collapsed instant `tau_m <= t_q` and compute exact horizons/ages."""
        tau_grp64 = collapsed["tau_grp64"]
        grp_valid = collapsed["grp_valid"]
        last_mod_t64 = collapsed["last_mod_t64"]
        bsz, n_ev = tau_grp64.shape
        n_q = rel_q64.shape[1]
        device = tau_grp64.device

        tau_masked64 = torch.where(grp_valid, tau_grp64, torch.full_like(tau_grp64, 1e12))
        q_le = (tau_masked64.unsqueeze(1) <= (rel_q64.unsqueeze(2) + CAUSAL_EPS_S)) & grp_valid.unsqueeze(1)
        q_has_obs = q_le.any(dim=-1)  # [B, Q]

        idx_1based = torch.arange(1, n_ev + 1, device=device, dtype=torch.long).view(1, 1, n_ev)
        last_idx = ((q_le.to(torch.long) * idx_1based).amax(dim=-1) - 1).clamp(min=0)  # [B, Q]

        tau_last64 = torch.gather(tau_grp64, 1, last_idx)
        dt_q = torch.where(
            q_has_obs,
            (rel_q64 - tau_last64).clamp(min=0.0, max=50.0),
            torch.zeros_like(rel_q64),
        ).to(torch.float32)

        mod_t_last64 = torch.gather(
            last_mod_t64, 1, last_idx.unsqueeze(-1).expand(bsz, n_q, self.n_modalities)
        )
        q_mod_seen = (mod_t_last64 > -1e11) & q_has_obs.unsqueeze(-1)
        q_mod_age = torch.where(
            q_mod_seen,
            (rel_q64.unsqueeze(-1) - mod_t_last64).clamp(min=0.0, max=50.0),
            torch.zeros_like(mod_t_last64),
        ).to(torch.float32)

        dt_q_feat = dt_q
        if self.ablate_mode in ("no_age", "no_timestamps"):
            q_mod_age = torch.zeros_like(q_mod_age)
            dt_q_feat = torch.zeros_like(dt_q_feat)
        if self.ablate_mode == "no_modality_id":
            q_mod_age = torch.zeros_like(q_mod_age)
            q_mod_seen = q_has_obs.unsqueeze(-1).expand_as(q_mod_seen)

        q_age_feat = _encode_age_features(q_mod_age, q_mod_seen, self.window_s)
        horizon_feat = torch.stack(
            [
                torch.clamp(dt_q_feat / max(self.window_s, 0.05), min=0.0, max=10.0),
                torch.log1p(dt_q_feat * 10.0),
            ],
            dim=-1,
        )
        return {
            "q_has_obs": q_has_obs,
            "last_idx": last_idx,
            "dt_q": dt_q,
            "q_age_feat": torch.cat([q_age_feat, horizon_feat], dim=-1),
        }

    def _build_causal_event_attn(
        self,
        collapsed: dict[str, Tensor],
        rel_q64: Tensor,
        q_has_obs: Tensor,
    ) -> Tensor:
        """Construct an exact causal, permutation-covariant `[B, Q, N]` event relevance map."""
        sort_idx = collapsed["sort_idx"]
        grp_idx = collapsed["grp_idx"]
        valid_sorted = collapsed["valid_sorted"]
        beta_sorted = collapsed["beta_sorted"]
        tau_grp64 = collapsed["tau_grp64"]
        bsz, n_ev = sort_idx.shape
        n_q = rel_q64.shape[1]

        with torch.amp.autocast(device_type=sort_idx.device.type, enabled=False):
            ev_tau64 = torch.gather(tau_grp64, 1, grp_idx)  # [B, N]
            dt64 = (rel_q64.unsqueeze(2) - ev_tau64.unsqueeze(1)).clamp(min=0.0, max=50.0)
            ev_ok = valid_sorted.unsqueeze(1) & (
                ev_tau64.unsqueeze(1) <= (rel_q64.unsqueeze(2) + CAUSAL_EPS_S)
            )
            ev_strength = beta_sorted.mean(dim=-1).unsqueeze(1)  # [B, 1, N]
            decay = torch.exp(-dt64.to(torch.float32) / max(self.window_s, 0.05))
            w_sorted = torch.where(ev_ok, ev_strength * decay, torch.zeros_like(decay))
            denom = w_sorted.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            w_sorted = torch.where(q_has_obs.unsqueeze(-1), w_sorted / denom, torch.zeros_like(w_sorted))

            w_orig = torch.zeros((bsz, n_q, n_ev), device=sort_idx.device, dtype=torch.float32)
            w_orig.scatter_(2, sort_idx.unsqueeze(1).expand(bsz, n_q, n_ev), w_sorted)
        return w_orig

    def _forward_single_stream(
        self,
        rel_t64: Tensor,
        vals_clean: Tensor,
        src_clean: Tensor,
        causal_mask: Tensor,
        rel_q64: Tensor,
        return_attn: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        raise NotImplementedError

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
        del weights  # Native continuous-time precision filtering derives measure directly from timestamps
        bsz, n_q = q_times.shape
        n_ev = times.shape[1]
        if n_ev == 0:
            z_pred = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=vals.dtype)
            z_lat = torch.zeros((bsz, n_q, self.d_model), device=vals.device, dtype=vals.dtype)
            aux_empty: dict[str, Any] = {"n_empty_rows": int(bsz)}
            if return_attn:
                aux_empty["attn_weights"] = torch.zeros(
                    (bsz, n_q, 0), device=vals.device, dtype=torch.float32
                )
            return z_pred, z_lat, aux_empty

        # Strict float64 causal visibility filtering & relative shift (t - t_now)
        t_now64 = q_times[:, 0:1].to(torch.float64)
        t_cap64 = times.to(torch.float64)
        causal_mask = valid_mask.to(torch.bool) & (t_cap64 <= (t_now64 + CAUSAL_EPS_S))
        if arrival_times is not None:
            causal_mask = causal_mask & (
                arrival_times.to(torch.float64) <= (t_now64 + CAUSAL_EPS_S)
            )

        rel_t64 = torch.where(causal_mask, t_cap64 - t_now64, torch.zeros_like(t_cap64))
        rel_q64 = q_times.to(torch.float64) - t_now64

        # Sanitize masked/unarrived inputs prior to any linear or embedding layer
        vals_clean = torch.where(causal_mask.unsqueeze(-1), vals, torch.zeros_like(vals))
        src_clean = torch.where(
            causal_mask,
            source_ids.to(torch.long),
            torch.zeros_like(source_ids, dtype=torch.long),
        ).clamp(min=0, max=self.num_sources - 1)

        if self.ablate_mode == "no_timestamps":
            rel_t64 = torch.zeros_like(rel_t64)
            rel_q64 = torch.zeros_like(rel_q64)
        elif self.ablate_mode == "no_modality_id":
            src_clean = torch.zeros_like(src_clean)

        if self.ablate_mode == "no_cross_modal":
            mod_preds: list[Tensor] = []
            mod_lats: list[Tensor] = []
            mod_active: list[Tensor] = []
            for m_id in range(self.n_modalities):
                m_mask = causal_mask & (src_clean == m_id)
                m_vals = torch.where(m_mask.unsqueeze(-1), vals_clean, torch.zeros_like(vals_clean))
                p_m, l_m, _ = self._forward_single_stream(
                    rel_t64, m_vals, src_clean, m_mask, rel_q64, return_attn=False
                )
                has_m = m_mask.any(dim=1).to(p_m.dtype).view(bsz, 1, 1)
                mod_preds.append(p_m * has_m)
                mod_lats.append(l_m * has_m)
                mod_active.append(has_m)
            denom = torch.stack(mod_active, dim=0).sum(dim=0).clamp(min=1.0)
            pred = torch.stack(mod_preds, dim=0).sum(dim=0) / denom
            lat = torch.stack(mod_lats, dim=0).sum(dim=0) / denom
            has_any = causal_mask.any(dim=1).view(bsz, 1, 1)
            pred = torch.where(has_any, pred, torch.zeros_like(pred))
            lat = torch.where(has_any, lat, torch.zeros_like(lat))
            return pred, lat, {"ablate_mode": "no_cross_modal"}

        return self._forward_single_stream(
            rel_t64, vals_clean, src_clean, causal_mask, rel_q64, return_attn=return_attn
        )


# ---------------------------------------------------------------------------
# Candidate 1: CTLD-KalmanSSM (Parallel Mobius-Riccati Kalman-SDE SSM)
# ---------------------------------------------------------------------------


class KalmanSSMBlock(nn.Module):
    """Exact O(log M) parallel Mobius-Riccati 2D damped-oscillator Kalman-SDE + SwiGLU block."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % 2 == 0
        self.d_model = d_model
        self.half = d_model // 2

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, self.half * 3)
        self.raw_gamma = nn.Parameter(torch.linspace(-1.2, 1.8, self.half, dtype=torch.float32))
        self.omega = nn.Parameter(torch.linspace(0.2, 14.0, self.half, dtype=torch.float32))
        self.raw_q = nn.Parameter(torch.full((self.half,), -1.5, dtype=torch.float32))
        self.raw_v0 = nn.Parameter(torch.zeros(self.half, dtype=torch.float32))

        self.gate_proj = nn.Linear(self.half * 3, d_model)
        self.d_skip = nn.Parameter(torch.ones(d_model, dtype=torch.float32) * 0.5)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: Tensor,
        dt_dyn: Tensor,
        grp_valid: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        u = self.norm(x)
        i_re_raw, i_im_raw, p_raw = self.in_proj(u).chunk(3, dim=-1)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            m_u = grp_valid.unsqueeze(-1)
            dt_f = torch.where(grp_valid, dt_dyn.float(), torch.zeros_like(dt_dyn, dtype=torch.float32))
            dt_u = dt_f.unsqueeze(-1)  # [B, M, 1]

            gamma = F.softplus(self.raw_gamma.float()).view(1, 1, self.half) + 1e-3
            q_stat = F.softplus(self.raw_q.float()).view(1, 1, self.half) + 1e-4
            v0 = F.softplus(self.raw_v0.float()).view(1, 1, self.half) + 1e-2
            omega = self.omega.float().view(1, 1, self.half)

            a_mag = torch.exp(-gamma * dt_u)
            a2 = torch.where(m_u, a_mag * a_mag, torch.ones_like(a_mag))
            q_step = torch.where(m_u, q_stat * (1.0 - a2), torch.zeros_like(a2))
            prec = torch.where(m_u, F.softplus(p_raw.float()), torch.zeros_like(a2))

            var_minus, var_plus = parallel_mobius_riccati_scan(a2, q_step, prec, v0)

            # Complex damped-oscillator Kalman state recurrence:
            # mu_plus[m] = ((a_mag * exp(i*omega*dt)) / (1 + prec * var_minus)) * mu_plus[m-1] + var_plus * I_m
            ang = omega * dt_u
            rot = torch.complex(torch.cos(ang), torch.sin(ang))
            retain = (a_mag / (1.0 + prec * var_minus)).to(torch.complex64) * rot
            a_state = torch.where(m_u, retain, torch.ones_like(retain))

            info_c = torch.complex(prec * i_re_raw.float(), prec * i_im_raw.float())
            b_state = torch.where(m_u, var_plus.to(torch.complex64) * info_c, torch.zeros_like(info_c))

            mu_plus = parallel_linear_scan(a_state, b_state)
            mu_vec = torch.cat([mu_plus.real, mu_plus.imag], dim=-1)
            gate_in = torch.cat([mu_vec, torch.log(var_plus + 1e-6)], dim=-1)

        gate = torch.sigmoid(self.gate_proj(gate_in.to(x.dtype)))
        y = mu_vec.to(x.dtype) * gate + u * self.d_skip.to(x.dtype)
        x = x + self.out_proj(y)
        x = x + self.ffn(x)
        x = torch.where(grp_valid.unsqueeze(-1), x, torch.zeros_like(x))
        return x, mu_plus, var_plus


class CTLDKalmanSSMModel(_BaseContinuousLatentModel):
    """Candidate 1 (`CTLD-KalmanSSM`): Parallel Mobius-Riccati Kalman-SDE State-Space Filter."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 192,
        n_layers: int = 4,
        d_ff: int = 384,
    ) -> None:
        super().__init__(
            d_in=d_in,
            d_out=d_out,
            d_model=d_model,
            source_slices=source_slices,
            window_s=window_s,
        )
        self.half = d_model // 2
        self.blocks = nn.ModuleList([KalmanSSMBlock(d_model, d_ff) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)

        # Analytic continuous-time SDE query evolution parameters
        self.q_raw_gamma = nn.Parameter(torch.linspace(-1.2, 1.5, self.half, dtype=torch.float32))
        self.q_omega = nn.Parameter(torch.linspace(0.2, 12.0, self.half, dtype=torch.float32))
        self.q_raw_q = nn.Parameter(torch.full((self.half,), -1.5, dtype=torch.float32))

        age_q_dim = self.n_modalities * 4 + 2
        self.q_fuse = nn.Linear(d_model + self.half * 3 + age_q_dim, d_model)
        self.q_ffn = SwiGLUFFN(d_model, d_ff)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _forward_single_stream(
        self,
        rel_t64: Tensor,
        vals_clean: Tensor,
        src_clean: Tensor,
        causal_mask: Tensor,
        rel_q64: Tensor,
        return_attn: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        collapsed = self._causal_sort_and_collapse(rel_t64, vals_clean, src_clean, causal_mask)
        x = collapsed["x0"]
        grp_valid = collapsed["grp_valid"]
        dt_dyn = (
            torch.zeros_like(collapsed["dt_grp"])
            if self.ablate_mode == "no_decay"
            else collapsed["dt_grp"]
        )

        mu_top: Tensor | None = None
        var_top: Tensor | None = None
        for blk in self.blocks:
            x, mu_top, var_top = blk(x, dt_dyn, grp_valid)
        assert mu_top is not None and var_top is not None
        x = self.final_norm(x)

        q_ctx = self._gather_query_context(collapsed, rel_q64)
        q_has_obs = q_ctx["q_has_obs"]
        last_idx = q_ctx["last_idx"]
        bsz, n_q = last_idx.shape

        x_last = torch.gather(x, 1, last_idx.unsqueeze(-1).expand(bsz, n_q, self.d_model))
        idx_half = last_idx.unsqueeze(-1).expand(bsz, n_q, self.half)
        mu_last_re = torch.gather(mu_top.real, 1, idx_half)
        mu_last_im = torch.gather(mu_top.imag, 1, idx_half)
        var_last = torch.gather(var_top, 1, idx_half)

        dt_q_dyn = (
            torch.zeros_like(q_ctx["dt_q"]) if self.ablate_mode == "no_decay" else q_ctx["dt_q"]
        )
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            dt_u = dt_q_dyn.unsqueeze(-1)  # [B, Q, 1]
            gamma_q = F.softplus(self.q_raw_gamma.float()).view(1, 1, self.half) + 1e-3
            omega_q = self.q_omega.float().view(1, 1, self.half)
            q_proc = F.softplus(self.q_raw_q.float()).view(1, 1, self.half) + 1e-4

            dec_q = torch.exp(-gamma_q * dt_u)
            ang_q = omega_q * dt_u
            cos_q, sin_q = torch.cos(ang_q), torch.sin(ang_q)
            mu_q_re = (mu_last_re * cos_q - mu_last_im * sin_q) * dec_q
            mu_q_im = (mu_last_re * sin_q + mu_last_im * cos_q) * dec_q
            var_q = var_last * (dec_q * dec_q) + q_proc * (1.0 - dec_q * dec_q)
            sde_q_feat = torch.cat([mu_q_re, mu_q_im, torch.log(var_q + 1e-6)], dim=-1)

        q_in = torch.cat(
            [x_last, sde_q_feat.to(x.dtype), q_ctx["q_age_feat"].to(x.dtype)], dim=-1
        )
        h_q = self.q_fuse(q_in)
        h_q = h_q + self.q_ffn(h_q)
        h_q = self.head_norm(h_q)
        pred = self.head(h_q)

        q_mask = q_has_obs.unsqueeze(-1)
        h_q = torch.where(q_mask, h_q, torch.zeros_like(h_q))
        pred = torch.where(q_mask, pred, torch.zeros_like(pred))

        aux: dict[str, Any] = {}
        if return_attn:
            aux["attn_weights"] = self._build_causal_event_attn(collapsed, rel_q64, q_has_obs)
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Candidate 2: CTLD-NeuralJumpODE (Chunked Nonlinear Exponential-Euler Jump-ODE)
# ---------------------------------------------------------------------------


class ChunkedJumpODEBlock(nn.Module):
    """Two-level O(log M) Exponential Backbone + K-step Chunked Nonlinear Neural Jump-ODE Block."""

    def __init__(self, d_model: int, d_ff: int, chunk_size: int = 8) -> None:
        super().__init__()
        self.d_model = d_model
        self.chunk_size = chunk_size

        # Pass 1: Global O(log M) continuous-time exponential jump backbone providing chunk priors
        self.bb_norm = nn.LayerNorm(d_model)
        self.bb_proj = nn.Linear(d_model, d_model * 3)

        # Pass 2: Intra-chunk nonlinear autonomous vector field dz/dt = -alpha(z)*z + rhs(z)
        self.vf_norm = nn.LayerNorm(d_model)
        self.vf_proj = nn.Linear(d_model, d_model * 3)

        # Precision-weighted state-observation innovation residual jump
        self.jump_norm = nn.LayerNorm(d_model * 3)
        self.jump_proj = nn.Linear(d_model * 3, d_model * 2)

        self.out_proj = nn.Linear(d_model, d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(
        self,
        x: Tensor,
        obs_conf: Tensor,
        dt_dyn: Tensor,
        grp_valid: Tensor,
    ) -> Tensor:
        bsz, m_len, d = x.shape
        k = self.chunk_size

        # Pass 1: Exact global causal boundary states via O(log M) parallel exponential jump scan
        bb_u = self.bb_norm(x)
        raw_lam, raw_g, drive = self.bb_proj(bb_u).chunk(3, dim=-1)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            m_u = grp_valid.unsqueeze(-1)
            dt_f = torch.where(grp_valid, dt_dyn.float(), torch.zeros_like(dt_dyn, dtype=torch.float32))
            lam = F.softplus(raw_lam.float()) + 1e-3
            gate_bb = torch.sigmoid(raw_g.float())
            a_bb = (1.0 - gate_bb) * torch.exp(-lam * dt_f.unsqueeze(-1))
            b_bb = gate_bb * drive.float()
            a_bb = torch.where(m_u, a_bb, torch.ones_like(a_bb))
            b_bb = torch.where(m_u, b_bb, torch.zeros_like(b_bb))
            s_global = parallel_linear_scan(a_bb, b_bb)  # [B, M, D]

        # Pad sequence length to multiple of chunk_size K (strictly padding-invariant via grp_valid)
        n_chunks = (m_len + k - 1) // k
        m_pad = n_chunks * k
        pad_len = m_pad - m_len
        if pad_len > 0:
            x_p = F.pad(x, (0, 0, 0, pad_len))
            conf_p = F.pad(obs_conf, (0, 0, 0, pad_len))
            dt_p = F.pad(dt_dyn, (0, pad_len))
            val_p = F.pad(grp_valid, (0, pad_len), value=False)
            s_p = F.pad(s_global, (0, 0, 0, pad_len))
        else:
            x_p, conf_p, dt_p, val_p, s_p = x, obs_conf, dt_dyn, grp_valid, s_global

        # Causal chunk boundary initial states: chunk 0 starts at 0, chunk c >= 1 starts at s[c*K - 1]
        s_chunks = s_p.view(bsz, n_chunks, k, d)
        z_zero = torch.zeros((bsz, 1, d), device=x.device, dtype=torch.float32)
        if n_chunks > 1:
            z_init = torch.cat([z_zero, s_chunks[:, :-1, -1, :]], dim=1)
        else:
            z_init = z_zero

        bc = bsz * n_chunks
        z_cur = z_init.reshape(bc, d)
        x_c = x_p.view(bc, k, d)
        conf_c = conf_p.view(bc, k, d).float()
        dt_c = dt_p.view(bc, k, 1).float()
        val_c = val_p.view(bc, k, 1)

        z_outs: list[Tensor] = []
        for j in range(k):
            vj = val_c[:, j]  # [B*C, 1]
            dt_j = torch.where(vj, dt_c[:, j], torch.zeros_like(dt_c[:, j]))

            # Nonlinear continuous-time vector field & exact Exponential-Euler integration
            vf_a, vf_v, vf_g = self.vf_proj(self.vf_norm(z_cur.to(x.dtype))).chunk(3, dim=-1)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                alpha = F.softplus(vf_a.float()) + 1e-3
                rhs = torch.tanh(vf_v.float()) * F.silu(vf_g.float())
                u_dt = alpha * dt_j
                dec = torch.exp(-u_dt)
                phi1 = torch.where(
                    u_dt > 1e-4, (1.0 - dec) / alpha, dt_j * (1.0 - 0.5 * u_dt)
                )
                z_minus = dec * z_cur + phi1 * rhs

                # State-observation precision-weighted innovation residual
                xj_f = x_c[:, j].float()
                cj_f = conf_c[:, j]
                innov = cj_f * (xj_f - z_minus)
                jump_cat = torch.cat([z_minus, innov, cj_f * xj_f], dim=-1)

            jg, ju = self.jump_proj(self.jump_norm(jump_cat.to(x.dtype))).chunk(2, dim=-1)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                z_plus = z_minus + torch.sigmoid(jg.float()) * ju.float()
                z_cur = torch.where(vj, z_plus, z_cur)
            z_outs.append(z_cur)

        z_seq = torch.stack(z_outs, dim=1).view(bsz, m_pad, d)[:, :m_len, :]
        x = x + self.out_proj(z_seq.to(x.dtype))
        x = x + self.ffn(x)
        return torch.where(grp_valid.unsqueeze(-1), x, torch.zeros_like(x))


class CTLDNeuralJumpODEModel(_BaseContinuousLatentModel):
    """Candidate 2 (`CTLD-NeuralJumpODE`): Chunked Nonlinear Exponential-Euler Neural Jump-ODE."""

    def __init__(
        self,
        d_in: int = 30,
        d_out: int = 29,
        source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
        window_s: float = 0.60,
        d_model: int = 176,
        n_layers: int = 3,
        d_ff: int = 212,
        chunk_size: int = 8,
        rollout_steps: int = 6,
    ) -> None:
        super().__init__(
            d_in=d_in,
            d_out=d_out,
            d_model=d_model,
            source_slices=source_slices,
            window_s=window_s,
        )
        self.rollout_steps = rollout_steps
        self.blocks = nn.ModuleList(
            [ChunkedJumpODEBlock(d_model, d_ff, chunk_size=chunk_size) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # Multi-substep autonomous continuous-time ODE rollout vector field from tau_last -> q_times
        self.ro_norm = nn.LayerNorm(d_model)
        self.ro_proj = nn.Linear(d_model, d_model * 3)

        age_q_dim = self.n_modalities * 4 + 2
        self.q_fuse = nn.Linear(d_model * 2 + age_q_dim, d_model)
        self.q_ffn = SwiGLUFFN(d_model, d_ff)
        self.head_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, d_out)

    def _forward_single_stream(
        self,
        rel_t64: Tensor,
        vals_clean: Tensor,
        src_clean: Tensor,
        causal_mask: Tensor,
        rel_q64: Tensor,
        return_attn: bool,
    ) -> tuple[Tensor, Tensor, dict[str, Any]]:
        collapsed = self._causal_sort_and_collapse(rel_t64, vals_clean, src_clean, causal_mask)
        x = collapsed["x0"]
        p_grp = collapsed["p_grp"]
        grp_valid = collapsed["grp_valid"]
        dt_dyn = (
            torch.zeros_like(collapsed["dt_grp"])
            if self.ablate_mode == "no_decay"
            else collapsed["dt_grp"]
        )

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            prior_p = F.softplus(self.init_prior.float()).view(1, 1, self.d_model) + 1e-2
            obs_conf = p_grp / (p_grp + prior_p)

        for blk in self.blocks:
            x = blk(x, obs_conf, dt_dyn, grp_valid)
        x = self.final_norm(x)

        q_ctx = self._gather_query_context(collapsed, rel_q64)
        q_has_obs = q_ctx["q_has_obs"]
        last_idx = q_ctx["last_idx"]
        bsz, n_q = last_idx.shape

        z_anchor = torch.gather(x, 1, last_idx.unsqueeze(-1).expand(bsz, n_q, self.d_model))
        dt_q_dyn = (
            torch.zeros_like(q_ctx["dt_q"]) if self.ablate_mode == "no_decay" else q_ctx["dt_q"]
        )
        dt_sub = (dt_q_dyn / float(max(self.rollout_steps, 1))).unsqueeze(-1)  # [B, Q, 1]

        z_ro = z_anchor.float()
        for _ in range(self.rollout_steps):
            ro_a, ro_v, ro_g = self.ro_proj(self.ro_norm(z_ro.to(x.dtype))).chunk(3, dim=-1)
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                alpha = F.softplus(ro_a.float()) + 1e-3
                rhs = torch.tanh(ro_v.float()) * F.silu(ro_g.float())
                u_dt = alpha * dt_sub
                dec = torch.exp(-u_dt)
                phi1 = torch.where(
                    u_dt > 1e-4, (1.0 - dec) / alpha, dt_sub * (1.0 - 0.5 * u_dt)
                )
                z_ro = dec * z_ro + phi1 * rhs

        q_in = torch.cat(
            [z_anchor, z_ro.to(x.dtype), q_ctx["q_age_feat"].to(x.dtype)], dim=-1
        )
        h_q = self.q_fuse(q_in)
        h_q = h_q + self.q_ffn(h_q)
        h_q = self.head_norm(h_q)
        pred = self.head(h_q)

        q_mask = q_has_obs.unsqueeze(-1)
        h_q = torch.where(q_mask, h_q, torch.zeros_like(h_q))
        pred = torch.where(q_mask, pred, torch.zeros_like(pred))

        aux: dict[str, Any] = {}
        if return_attn:
            aux["attn_weights"] = self._build_causal_event_attn(collapsed, rel_q64, q_has_obs)
        return pred, h_q, aux


# ---------------------------------------------------------------------------
# Public Candidate Builder
# ---------------------------------------------------------------------------


def build_candidate(
    name: str,
    d_in: int = 30,
    d_out: int = 29,
    source_slices: tuple[tuple[int, int], ...] = ((0, 14), (14, 23), (23, 30)),
    window_s: float = 0.60,
    scale: str = "2M",
) -> nn.Module:
    """Build an Agent C Continuous-Time Latent Dynamics candidate at `scale in ('2M', '8M', '32M')`."""
    if scale not in ("2M", "8M", "32M"):
        raise ValueError(f"Unsupported scale {scale!r}; expected one of ('2M', '8M', '32M')")

    if name == "CTLD-KalmanSSM":
        cfg = _KALMAN_SSM_SCALES[scale]
        return CTLDKalmanSSMModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            window_s=window_s,
            **cfg,
        )

    if name == "CTLD-NeuralJumpODE":
        cfg = _NEURAL_JUMP_ODE_SCALES[scale]
        return CTLDNeuralJumpODEModel(
            d_in=d_in,
            d_out=d_out,
            source_slices=source_slices,
            window_s=window_s,
            **cfg,
        )

    raise KeyError(
        f"Unknown Agent C candidate {name!r}; available: {tuple(CANDIDATE_SPECS.keys())}"
    )


__all__ = [
    "CANDIDATE_SPECS",
    "CTLDKalmanSSMModel",
    "CTLDNeuralJumpODEModel",
    "build_candidate",
    "parallel_linear_scan",
    "parallel_mobius_riccati_scan",
]
