"""Exp014 strict causal asynchronous sensor simulator and orthogonal single-variable stress suite `S0-S11`.

Explicitly tracks `(t_capture, t_arrival, source_id, payload)` in float64, enforces strict causality
`t_arrival <= t_query`, prevents high-rate modality starvation under window truncation via optional
per-source quota or larger causal buffer, and isolates every individual timing perturbation factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from exp011b.mve3_causal import compute_local_measure_dt_safe
from exp013.mujoco_arm_env import ARM_SOURCE_SLICES, ARM_WINDOW_S, SENSOR_DIM


@dataclass(frozen=True)
class Exp014SensorCondition:
    cond_id: str
    rates_hz: tuple[float, float, float] = (50.0, 20.0, 50.0)  # (proprio, vision, wrist)
    sampling_mode: str = "periodic_jitter"  # periodic_exact | periodic_jitter | poisson
    jitter_rel_std: float = 0.05
    delays_mean_s: tuple[float, float, float] = (0.010, 0.010, 0.010)
    delays_lognorm_std: tuple[float, float, float] = (0.0, 0.0, 0.0)
    drop_prob: tuple[float, float, float] = (0.0, 0.0, 0.0)
    blackout_window_s: tuple[float, float] | None = None
    dup_burst_prob: float = 0.0
    dup_burst_mult: int = 1
    order_mode: str = "arrival"  # arrival | capture_sorted
    delay_at_t0: bool = False
    noise_scale: float = 1.0


# Orthogonal Single-Variable Stress Suite S0-S11 (each changes ONE variable relative to S0 unless noted)
STRESS_SUITE_S0_S11: tuple[Exp014SensorCondition, ...] = (
    Exp014SensorCondition("S0_nominal", (50.0, 20.0, 50.0)),
    Exp014SensorCondition("S1_vision_rate_5hz", (50.0, 5.0, 50.0)),
    Exp014SensorCondition("S2_proprio_rate_15hz", (15.0, 20.0, 50.0)),
    Exp014SensorCondition("S3_wrist_rate_15hz", (50.0, 20.0, 15.0)),
    Exp014SensorCondition(
        "S4_vision_fixed_delay_180ms",
        (50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.180, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
    ),
    Exp014SensorCondition(
        "S5_vision_delay_jitter_only",
        (50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.120, 0.010),
        delays_lognorm_std=(0.0, 0.075, 0.0),
        order_mode="capture_sorted",
    ),
    Exp014SensorCondition("S6_poisson_clock_only", (50.0, 20.0, 50.0), sampling_mode="poisson"),
    # S7 pairs directly with S5: identical sampling, delay mean/jitter, and visible arrived event set,
    # differing ONLY in arrival-ordered delivery vs capture-time-sorted delivery!
    Exp014SensorCondition(
        "S7_pure_ooo_arrival_order",
        (50.0, 20.0, 50.0),
        delays_mean_s=(0.010, 0.120, 0.010),
        delays_lognorm_std=(0.0, 0.075, 0.0),
        order_mode="arrival",
    ),
    Exp014SensorCondition("S8_random_packet_drop_35pct", (50.0, 20.0, 50.0), drop_prob=(0.35, 0.35, 0.35)),
    Exp014SensorCondition("S9_mid_blackout_600ms", (50.0, 20.0, 50.0), blackout_window_s=(0.80, 1.40)),
    Exp014SensorCondition("S10_dup_burst_4x", (50.0, 20.0, 50.0), dup_burst_prob=0.25, dup_burst_mult=4),
    Exp014SensorCondition(
        "S11_combined_realistic",
        (65.0, 12.0, 65.0),
        sampling_mode="poisson",
        delays_mean_s=(0.008, 0.140, 0.010),
        delays_lognorm_std=(0.003, 0.055, 0.003),
        drop_prob=(0.05, 0.08, 0.05),
    ),
)

VISION_FIXED_DELAY_SWEEP_MS: tuple[int, ...] = (10, 20, 40, 80, 120, 180, 250, 400)


def build_vision_fixed_delay_conditions() -> tuple[Exp014SensorCondition, ...]:
    """Pure vision fixed-delay sweep keeping rates `(50, 20, 50) Hz` and all other variables identical to S0."""
    return tuple(
        Exp014SensorCondition(
            cond_id=f"D_vis_{ms:03d}ms",
            rates_hz=(50.0, 20.0, 50.0),
            sampling_mode="periodic_jitter",
            delays_mean_s=(0.010, ms / 1000.0, 0.010),
            delays_lognorm_std=(0.0, 0.0, 0.0),
        )
        for ms in VISION_FIXED_DELAY_SWEEP_MS
    )


EXP014_TRAIN_CONDITIONS: tuple[Exp014SensorCondition, ...] = (
    Exp014SensorCondition("tr_0", (50.0, 20.0, 50.0), delays_mean_s=(0.008, 0.018, 0.008)),
    Exp014SensorCondition("tr_1", (40.0, 15.0, 40.0), delays_mean_s=(0.010, 0.022, 0.010)),
    Exp014SensorCondition("tr_2", (60.0, 25.0, 60.0), delays_mean_s=(0.006, 0.015, 0.006)),
)


class CausalAsyncSensorQueue:
    """Float64 causal multi-rate sensor queue tracking `(t_capture, t_arrival, source_id, payload, seq_id)`."""

    def __init__(
        self,
        cond: Exp014SensorCondition,
        seed: int,
        window_s: float = ARM_WINDOW_S,
        max_events: int = 108,
        protect_rare_sources: bool = False,
    ) -> None:
        self.cond = cond
        self.rng = np.random.default_rng(seed)
        self.window_s = window_s
        self.max_events = max_events
        self.protect_rare_sources = protect_rare_sources
        self.next_sample_t = [0.0, 0.0, 0.0]
        # Tuple layout: (t_capture, t_arrival, source_id, vec_30d, seq_id)
        self._events: list[tuple[float, float, int, np.ndarray, int]] = []
        self._seq_counter = 0

    def _draw_delay(self, m: int) -> float:
        mean_d = self.cond.delays_mean_s[m]
        std_d = self.cond.delays_lognorm_std[m]
        if std_d <= 1e-8:
            return max(mean_d, 0.0)
        sig2 = math.log(1.0 + (std_d * std_d) / max(mean_d * mean_d, 1e-9))
        mu = math.log(max(mean_d, 1e-6)) - 0.5 * sig2
        return float(self.rng.lognormal(mu, math.sqrt(sig2)))

    def ingest_snapshot(self, t_phys: float, snap: dict[str, np.ndarray]) -> None:
        in_blackout = (
            self.cond.blackout_window_s is not None
            and self.cond.blackout_window_s[0] <= t_phys <= self.cond.blackout_window_s[1]
        )
        ns = self.cond.noise_scale

        for m in range(3):
            if t_phys + 1e-9 < self.next_sample_t[m]:
                continue
            rate = max(self.cond.rates_hz[m], 1e-3)
            if self.cond.sampling_mode == "poisson":
                step = float(self.rng.exponential(1.0 / rate))
            elif self.cond.sampling_mode == "periodic_exact":
                step = 1.0 / rate
            else:
                step = max(1e-3, (1.0 / rate) + float(self.rng.normal(0.0, self.cond.jitter_rel_std / rate)))
            self.next_sample_t[m] = t_phys + step

            if in_blackout and m in (0, 1):
                continue

            # Draw noise & delay BEFORE drop check so random stream stays well-behaved
            vec = np.zeros(SENSOR_DIM, dtype=np.float64)
            if m == 0:
                vec[0:4] = snap["q"] + self.rng.normal(0.0, 0.002 * ns, size=4)
                vec[4:8] = snap["qvel"] * 0.25 + self.rng.normal(0.0, 0.004 * ns, size=4)
                vec[8:12] = snap["ctrl_arm"]
                vec[12] = (float(snap["grip_w"][0]) - 0.018) * 20.0
                vec[13] = float(snap["grip_vel"][0]) * 5.0
            elif m == 1:
                vec[14:17] = snap["ee_pos"] + self.rng.normal(0.0, 0.002 * ns, size=3)
                vec[17:20] = snap["obj_pos"] + self.rng.normal(0.0, 0.002 * ns, size=3)
                vec[20:23] = snap["goal_pos"]
            else:
                vec[23:26] = snap["ee_vel"] * 0.5 + self.rng.normal(0.0, 0.005 * ns, size=3)
                vec[26:29] = np.clip(snap["contact_force"] * 0.1, -3.0, 3.0)
                vec[29] = float(np.clip(float(snap["touch_force"][0]) * 0.3, 0.0, 3.0))

            d_s = self._draw_delay(m)
            if self.cond.drop_prob[m] > 0.0 and float(self.rng.random()) < self.cond.drop_prob[m]:
                continue

            if t_phys <= 1e-12 and not self.cond.delay_at_t0:
                t_arr = 0.0
            else:
                t_arr = t_phys + d_s

            n_copies = 1
            if self.cond.dup_burst_prob > 0.0 and self.cond.dup_burst_mult > 1:
                if float(self.rng.random()) < self.cond.dup_burst_prob:
                    n_copies = self.cond.dup_burst_mult

            for c in range(n_copies):
                self._events.append((t_phys, t_arr + c * 1e-5, m, vec.copy(), self._seq_counter))
                self._seq_counter += 1

    def query_window(self, t_query: float) -> dict[str, Any]:
        """Return strictly arrived events (`t_arrival <= t_query`) within `[t_query - window_s, t_query]`."""
        t_min = max(0.0, t_query - self.window_s)
        vis = [ev for ev in self._events if (ev[1] <= t_query + 1e-12 and ev[0] >= t_min - 1e-9)]
        if not vis:
            return {
                "times": np.zeros(0, dtype=np.float64),
                "arrival_times": np.zeros(0, dtype=np.float64),
                "vals": np.zeros((0, SENSOR_DIM), dtype=np.float64),
                "source_ids": np.zeros(0, dtype=np.int64),
                "weights": np.zeros(0, dtype=np.float64),
                "n_raw_visible": 0,
                "truncated": False,
            }

        if self.cond.order_mode == "capture_sorted":
            vis.sort(key=lambda x: (x[0], x[2], x[4]))
        else:
            vis.sort(key=lambda x: (x[1], x[2], x[4]))

        n_raw = len(vis)
        truncated = n_raw > self.max_events
        if truncated:
            if self.protect_rare_sources:
                # Guarantee at least the 2 most recent arrived packets of every present modality survive truncation
                protected_ids: set[int] = set()
                for m in range(3):
                    m_evs = [ev for ev in vis if ev[2] == m]
                    for ev in m_evs[-2:]:
                        protected_ids.add(ev[4])
                tail = vis[-(self.max_events - len(protected_ids)) :] if self.max_events > len(protected_ids) else []
                keep_ids = protected_ids | {ev[4] for ev in tail}
                vis = [ev for ev in vis if ev[4] in keep_ids][-self.max_events :]
            else:
                vis = vis[-self.max_events :]

        t_cap = np.array([x[0] for x in vis], dtype=np.float64)
        t_arr = np.array([x[1] for x in vis], dtype=np.float64)
        vals = np.stack([x[3] for x in vis], axis=0)
        srcs = np.array([x[2] for x in vis], dtype=np.int64)
        w = compute_local_measure_dt_safe(t_cap - t_min, srcs, max(t_query - t_min, 0.02))
        return {
            "times": t_cap,
            "arrival_times": t_arr,
            "vals": vals,
            "source_ids": srcs,
            "weights": w,
            "n_raw_visible": n_raw,
            "truncated": truncated,
        }


__all__ = [
    "ARM_SOURCE_SLICES",
    "ARM_WINDOW_S",
    "CausalAsyncSensorQueue",
    "EXP014_TRAIN_CONDITIONS",
    "Exp014SensorCondition",
    "SENSOR_DIM",
    "STRESS_SUITE_S0_S11",
    "VISION_FIXED_DELAY_SWEEP_MS",
    "build_vision_fixed_delay_conditions",
]
