"""Four-clock int64-ns sensorimotor contracts for Exp010.

Designed to:
  1. Enforce strict causality (t_sample_ns <= t_arrive_ns <= t_decide_ns).
  2. Preserve exact int64 nanosecond timestamps so clock-origin shift invariance
     (CF-0) and real hardware Unix timestamps never suffer float32 cancellation.
  3. Decouple ground-truth physical probe targets from representation-modified
     input timestamps (fixing Exp009 probe_timescales.py A4).
  4. Remain extensible to real asynchronous multi-rate hardware logs (e.g.,
     arm encoders + backdrivable servo gripper angle + USB wrist camera + F/T).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import torch
from torch import Tensor

NS_PER_S: int = 1_000_000_000
OBS_DIM: int = 32
ACT_DIM: int = 8


class Modality(IntEnum):
    """Extensible asynchronous sensor modality identifiers."""

    PAD = -1
    FORCE = 0
    PROPRIO = 1
    POS = 2
    GRIPPER = 3
    RGB = 4


ALL_SENSOR_MODALITIES: tuple[Modality, ...] = (
    Modality.FORCE,
    Modality.PROPRIO,
    Modality.POS,
    Modality.GRIPPER,
    Modality.RGB,
)


@dataclass(frozen=True)
class SensorEvent:
    """One strictly causal sensor measurement stamped in int64 nanoseconds."""

    episode_id: str
    modality: Modality
    seq: int
    t_sample_ns: int
    t_arrive_ns: int
    payload: tuple[float, ...]
    valid: bool = True

    def __post_init__(self) -> None:
        if self.t_arrive_ns < self.t_sample_ns:
            raise ValueError(
                f"Acausal SensorEvent: t_arrive_ns ({self.t_arrive_ns}) "
                f"< t_sample_ns ({self.t_sample_ns})"
            )


def dedup_and_filter_causal(
    events: list[SensorEvent],
    *,
    t_decide_ns: int,
    t_cutoff_ns: int,
) -> list[SensorEvent]:
    """Keep only strictly causal events with ``t_arrive_ns <= t_decide_ns`` and
    ``t_sample_ns >= t_cutoff_ns``.

    Deduplicates retransmissions by ``(modality, seq)`` keeping earliest arrival,
    and sorts deterministically by ``(t_sample_ns, int(modality), seq)``.
    """
    seen: dict[tuple[int, int], SensorEvent] = {}
    for ev in events:
        if not ev.valid:
            continue
        if ev.t_arrive_ns > t_decide_ns:
            continue
        if ev.t_sample_ns < t_cutoff_ns:
            continue
        key = (int(ev.modality), ev.seq)
        prev = seen.get(key)
        if prev is None or ev.t_arrive_ns < prev.t_arrive_ns:
            seen[key] = ev
    return sorted(seen.values(), key=lambda e: (e.t_sample_ns, int(e.modality), e.seq))


@dataclass
class PhysicalTimeBatch:
    """Unified batch tensor contract shared across all replaceable Exp010 modules.

    All timestamps are stored as exact ``int64`` nanoseconds so relative times
    ``(t_ns - t_decide_ns) * 1e-9`` are computed in float64 before casting to
    model dtype — guaranteeing exact clock-origin shift invariance even at
    large Unix epoch timestamps.
    """

    obs_tokens: Tensor          # [B, T_o, D_obs] float32
    obs_times_ns: Tensor        # [B, T_o] int64 (model input timestamps, possibly erased/intervened)
    obs_modality: Tensor        # [B, T_o] int64 (Modality enum, -1 for PAD)
    obs_valid: Tensor           # [B, T_o] bool
    t_decide_ns: Tensor         # [B] int64 (policy decision / request timestamp)
    action_times_ns: Tensor     # [B, H] int64 (queried execution timestamps t_{a,j})
    action_targets: Tensor      # [B, H, D_act] float32
    action_valid: Tensor        # [B, D_act] bool (active action channels)
    pnow: Tensor                # [B, D_obs] float32 (strictly causal latest snapshot)
    nominal_delay_ns: Tensor    # [B] int64 (channel nominal delay, used for true Exp008 D anchor)
    history_horizon_ns: Tensor  # [B] int64 (physical lookback duration)
    episode_ids: list[str] = field(default_factory=list)
    true_obs_times_ns: Tensor | None = None  # [B, T_o] int64 (unmodified physical capture times)
    true_physical_targets: dict[str, Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return int(self.obs_tokens.shape[0])

    @property
    def obs_len(self) -> int:
        return int(self.obs_tokens.shape[1])

    @property
    def horizon(self) -> int:
        return int(self.action_times_ns.shape[1])

    @property
    def device(self) -> torch.device:
        return self.obs_tokens.device

    @property
    def obs_rel_times_s(self) -> Tensor:
        """Observation times relative to ``t_decide_ns`` in float32 seconds."""
        diff_ns = self.obs_times_ns - self.t_decide_ns.unsqueeze(1)
        return (diff_ns.to(torch.float64) * 1e-9).to(torch.float32)

    @property
    def action_rel_times_s(self) -> Tensor:
        """Queried action execution times relative to ``t_decide_ns`` in float32 seconds."""
        diff_ns = self.action_times_ns - self.t_decide_ns.unsqueeze(1)
        return (diff_ns.to(torch.float64) * 1e-9).to(torch.float32)

    @property
    def start_delay_s(self) -> Tensor:
        """First queried action start delay ``d_t = (t_{a,0} - t_decide) * 1e-9`` [B]."""
        diff_ns = self.action_times_ns[:, 0] - self.t_decide_ns
        return (diff_ns.to(torch.float64) * 1e-9).to(torch.float32)

    def to(self, device: torch.device | str) -> PhysicalTimeBatch:
        dev = torch.device(device)
        return PhysicalTimeBatch(
            obs_tokens=self.obs_tokens.to(dev),
            obs_times_ns=self.obs_times_ns.to(dev),
            obs_modality=self.obs_modality.to(dev),
            obs_valid=self.obs_valid.to(dev),
            t_decide_ns=self.t_decide_ns.to(dev),
            action_times_ns=self.action_times_ns.to(dev),
            action_targets=self.action_targets.to(dev),
            action_valid=self.action_valid.to(dev),
            pnow=self.pnow.to(dev),
            nominal_delay_ns=self.nominal_delay_ns.to(dev),
            history_horizon_ns=self.history_horizon_ns.to(dev),
            episode_ids=list(self.episode_ids),
            true_obs_times_ns=(
                self.true_obs_times_ns.to(dev)
                if self.true_obs_times_ns is not None
                else None
            ),
            true_physical_targets={
                k: v.to(dev) for k, v in self.true_physical_targets.items()
            },
            meta=dict(self.meta),
        )

    def clone(self) -> PhysicalTimeBatch:
        return PhysicalTimeBatch(
            obs_tokens=self.obs_tokens.clone(),
            obs_times_ns=self.obs_times_ns.clone(),
            obs_modality=self.obs_modality.clone(),
            obs_valid=self.obs_valid.clone(),
            t_decide_ns=self.t_decide_ns.clone(),
            action_times_ns=self.action_times_ns.clone(),
            action_targets=self.action_targets.clone(),
            action_valid=self.action_valid.clone(),
            pnow=self.pnow.clone(),
            nominal_delay_ns=self.nominal_delay_ns.clone(),
            history_horizon_ns=self.history_horizon_ns.clone(),
            episode_ids=list(self.episode_ids),
            true_obs_times_ns=(
                self.true_obs_times_ns.clone()
                if self.true_obs_times_ns is not None
                else None
            ),
            true_physical_targets={
                k: v.clone() for k, v in self.true_physical_targets.items()
            },
            meta=dict(self.meta),
        )
