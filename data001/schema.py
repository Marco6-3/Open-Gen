"""Core schemas for Data001 v1: EAGERx-style channel configs, asynchronous events, and split manifests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SourceChannelConfig:
    """EAGERx-inspired sensor node & transmission channel specification.

    Independently configures sampling rate, capture jitter, transport delay, packet drop,
    and device-clock perturbation (offset, drift, device timestamp jitter).
    """

    source_id: int
    modality: str
    obs_indices: tuple[int, ...]
    rate_hz: float
    sampling_mode: str = "periodic_jitter"  # periodic_jitter | poisson
    capture_jitter_s: float = 0.0
    delay_dist: str = "constant"  # constant | lognormal | uniform
    delay_mean_s: float = 0.01
    delay_std_s: float = 0.0
    drop_prob: float = 0.0
    clock_offset_s: float = 0.0
    clock_drift_ppm: float = 0.0
    device_ts_jitter_s: float = 0.0
    obs_noise_std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["obs_indices"] = list(self.obs_indices)
        return d


@dataclass(frozen=True)
class SamplingProfileConfig:
    """Named multi-sensor asynchronous observation stream profile."""

    profile_id: str
    t_horizon_s: float
    channels: tuple[SourceChannelConfig, ...]
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "t_horizon_s": self.t_horizon_s,
            "description": self.description,
            "channels": [c.to_dict() for c in self.channels],
        }


@dataclass
class AsyncEventStream:
    """Vectorized asynchronous observation event stream for a single `(trajectory_id, view_id)`.

    Required fields per NEXT.md:
      - `trajectory_id`: parent trajectory identifier (string, broadcast across events)
      - `event_id`: unique integer event identifier `[N]`
      - `source_id`: sensor source identifier `[N]`
      - `modality`: modality label per event `[N]` (object/string array or list)
      - `t_capture`: unified physical reference capture timestamp in seconds `[N]` (float64)
      - `t_arrival`: unified physical reference arrival timestamp in seconds `[N]` (float64)
      - `t_device`: separately stored perturbed device clock timestamp in seconds `[N]` (float64)
      - `value`: padded payload tensor `[N, D_val]` (float64)
      - `valid_mask`: boolean payload validity mask `[N]` (bool)

    Note: Ground-truth trajectory states are intentionally NOT stored here; ground truth is restricted
    exclusively to generation and final scoring (`GroundTruthTrajectory`).
    """

    trajectory_id: str
    view_id: str
    profile_id: str
    seed: int
    event_id: np.ndarray  # int64 [N]
    source_id: np.ndarray  # int64 [N]
    modality: tuple[str, ...]  # length N
    t_capture: np.ndarray  # float64 [N]
    t_arrival: np.ndarray  # float64 [N]
    t_device: np.ndarray  # float64 [N]
    value: np.ndarray  # float64 [N, D_val]
    valid_mask: np.ndarray  # bool [N]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self.event_id)
        assert self.source_id.shape == (n,)
        assert len(self.modality) == n
        assert self.t_capture.shape == (n,)
        assert self.t_arrival.shape == (n,)
        assert self.t_device.shape == (n,)
        assert self.value.ndim == 2 and self.value.shape[0] == n
        assert self.valid_mask.shape == (n,)

    @property
    def num_events(self) -> int:
        return int(len(self.event_id))

    @property
    def num_valid_events(self) -> int:
        return int(np.sum(self.valid_mask))


@dataclass(frozen=True)
class GroundTruthTrajectory:
    """Isolated ground-truth trajectory vault entry (used ONLY for event generation & scoring)."""

    trajectory_id: str
    system_family: str
    param_group_id: str
    params: dict[str, float]
    seed: int
    t_grid: np.ndarray  # float64 [T]
    states: np.ndarray  # float64 [T, D_state]

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[-1])

    def evaluate_at(self, t_query: np.ndarray) -> np.ndarray:
        """Interpolate exact continuous ground-truth state at query times `t_query` `[Q]`."""
        tq = np.asarray(t_query, dtype=np.float64)
        out = np.zeros((len(tq), self.state_dim), dtype=np.float64)
        for d in range(self.state_dim):
            out[:, d] = np.interp(tq, self.t_grid, self.states[:, d])
        return out
