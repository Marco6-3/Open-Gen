"""Multi-rate asynchronous event generator and causal query queue for Data001 v1."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from data001.schema import (
    AsyncEventStream,
    GroundTruthTrajectory,
    SamplingProfileConfig,
    SourceChannelConfig,
)


def _sample_capture_times(
    rng: np.random.Generator,
    cfg: SourceChannelConfig,
    t_horizon_s: float,
) -> np.ndarray:
    if cfg.rate_hz <= 0.0 or t_horizon_s <= 0.0:
        return np.zeros(0, dtype=np.float64)

    if cfg.sampling_mode == "poisson":
        n = int(rng.poisson(cfg.rate_hz * t_horizon_s))
        if n <= 0:
            return np.zeros(0, dtype=np.float64)
        return np.sort(rng.uniform(0.0, t_horizon_s, size=n)).astype(np.float64)

    # periodic_jitter (EAGERx sensor clock tick with bounded physical phase + jitter)
    dt = 1.0 / cfg.rate_hz
    phase0 = float(rng.uniform(0.0, dt))
    nominal = np.arange(phase0, t_horizon_s + 1e-12, dt, dtype=np.float64)
    if len(nominal) == 0:
        return np.zeros(0, dtype=np.float64)
    if cfg.capture_jitter_s > 0.0:
        jitter = rng.normal(0.0, cfg.capture_jitter_s, size=len(nominal))
        t_cap = np.clip(nominal + jitter, 0.0, t_horizon_s)
        t_cap = np.sort(t_cap)
    else:
        t_cap = nominal
    return t_cap.astype(np.float64)


def _sample_delays(
    rng: np.random.Generator,
    cfg: SourceChannelConfig,
    n: int,
) -> np.ndarray:
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if cfg.delay_dist == "constant" or cfg.delay_std_s <= 1e-12:
        return np.full(n, max(cfg.delay_mean_s, 0.0), dtype=np.float64)
    if cfg.delay_dist == "uniform":
        half = math.sqrt(3.0) * cfg.delay_std_s
        lo = max(0.0, cfg.delay_mean_s - half)
        hi = max(lo, cfg.delay_mean_s + half)
        return rng.uniform(lo, hi, size=n).astype(np.float64)
    if cfg.delay_dist == "lognormal":
        mean = max(cfg.delay_mean_s, 1e-6)
        var = cfg.delay_std_s**2
        sigma2 = math.log(1.0 + var / (mean * mean))
        mu = math.log(mean) - 0.5 * sigma2
        return rng.lognormal(mean=mu, sigma=math.sqrt(sigma2), size=n).astype(np.float64)
    raise ValueError(f"Unsupported delay_dist: {cfg.delay_dist}")


def generate_async_event_stream(
    truth: GroundTruthTrajectory,
    profile: SamplingProfileConfig,
    view_id: str,
    seed: int,
) -> AsyncEventStream:
    """Sample a multi-rate asynchronous event stream from `truth` without leaking `truth` into output."""
    rng = np.random.default_rng(seed)
    d_state = truth.state_dim

    src_l: list[np.ndarray] = []
    mod_l: list[str] = []
    tcap_l: list[np.ndarray] = []
    tarr_l: list[np.ndarray] = []
    tdev_l: list[np.ndarray] = []
    val_l: list[np.ndarray] = []
    mask_l: list[np.ndarray] = []

    total_attempted = 0
    total_dropped = 0

    for ch in profile.channels:
        t_cap = _sample_capture_times(rng, ch, min(profile.t_horizon_s, float(truth.t_grid[-1])))
        n_raw = len(t_cap)
        total_attempted += n_raw
        if n_raw == 0:
            continue

        # Packet dropout
        if ch.drop_prob > 0.0:
            keep = rng.uniform(0.0, 1.0, size=n_raw) >= ch.drop_prob
            total_dropped += int(np.sum(~keep))
            t_cap = t_cap[keep]
        n = len(t_cap)
        if n == 0:
            continue

        delays = _sample_delays(rng, ch, n)
        t_arr = t_cap + np.maximum(delays, 0.0)

        # Separately stored perturbed device clock timestamp (never overwrites unified t_capture!)
        dev_jitter = (
            rng.normal(0.0, ch.device_ts_jitter_s, size=n)
            if ch.device_ts_jitter_s > 0.0
            else np.zeros(n, dtype=np.float64)
        )
        t_dev = t_cap * (1.0 + ch.clock_drift_ppm * 1e-6) + ch.clock_offset_s + dev_jitter

        # Interpolate ground-truth values ONLY for observed dimensions of this sensor source
        gt_at_cap = truth.evaluate_at(t_cap)  # [n, d_state]
        v_mat = np.zeros((n, d_state), dtype=np.float64)
        for idx in ch.obs_indices:
            noise = rng.normal(0.0, ch.obs_noise_std, size=n) if ch.obs_noise_std > 0.0 else 0.0
            v_mat[:, idx] = gt_at_cap[:, idx] + noise

        src_l.append(np.full(n, ch.source_id, dtype=np.int64))
        mod_l.extend([ch.modality] * n)
        tcap_l.append(t_cap)
        tarr_l.append(t_arr)
        tdev_l.append(t_dev)
        val_l.append(v_mat)
        mask_l.append(np.ones(n, dtype=bool))

    if not tcap_l:
        empty_f = np.zeros(0, dtype=np.float64)
        empty_i = np.zeros(0, dtype=np.int64)
        return AsyncEventStream(
            trajectory_id=truth.trajectory_id,
            view_id=view_id,
            profile_id=profile.profile_id,
            seed=seed,
            event_id=empty_i,
            source_id=empty_i,
            modality=(),
            t_capture=empty_f,
            t_arrival=empty_f,
            t_device=empty_f,
            value=np.zeros((0, d_state), dtype=np.float64),
            valid_mask=np.zeros(0, dtype=bool),
            meta={"total_attempted": total_attempted, "total_dropped": total_dropped},
        )

    all_src = np.concatenate(src_l)
    all_tcap = np.concatenate(tcap_l)
    all_tarr = np.concatenate(tarr_l)
    all_tdev = np.concatenate(tdev_l)
    all_val = np.concatenate(val_l, axis=0)
    all_mask = np.concatenate(mask_l)

    # Assign canonical deterministic event_id sorted by physical capture order (t_capture, source_id)
    canon_ord = np.lexsort((all_src, all_tcap))
    all_src = all_src[canon_ord]
    all_mod = tuple(mod_l[i] for i in canon_ord)
    all_tcap = all_tcap[canon_ord]
    all_tarr = all_tarr[canon_ord]
    all_tdev = all_tdev[canon_ord]
    all_val = all_val[canon_ord]
    all_mask = all_mask[canon_ord]
    event_ids = np.arange(len(all_src), dtype=np.int64)

    # Store queue natively in physical arrival order (t_arrival, source_id, event_id)
    arr_ord = np.lexsort((event_ids, all_src, all_tarr))
    return AsyncEventStream(
        trajectory_id=truth.trajectory_id,
        view_id=view_id,
        profile_id=profile.profile_id,
        seed=seed,
        event_id=event_ids[arr_ord],
        source_id=all_src[arr_ord],
        modality=tuple(all_mod[i] for i in arr_ord),
        t_capture=all_tcap[arr_ord],
        t_arrival=all_tarr[arr_ord],
        t_device=all_tdev[arr_ord],
        value=all_val[arr_ord],
        valid_mask=all_mask[arr_ord],
        meta={"total_attempted": total_attempted, "total_dropped": total_dropped},
    )


class AsyncEventQueue:
    """Causal query interface over an `AsyncEventStream`.

    Enforces `t_arrival <= t_query` and supports paired replay in arrival order vs capture order
    on the exact same visible event set.
    """

    def __init__(self, stream: AsyncEventStream) -> None:
        self._stream = stream

    @property
    def trajectory_id(self) -> str:
        return self._stream.trajectory_id

    @property
    def view_id(self) -> str:
        return self._stream.view_id

    def query(
        self,
        t_query: float,
        order: str = "arrival",  # arrival | capture | device_time
    ) -> AsyncEventStream:
        """Return strictly arrived valid events (`t_arrival <= t_query` & `valid_mask`) in requested order."""
        assert order in ("arrival", "capture", "device_time")
        s = self._stream
        vis = (s.t_arrival <= float(t_query) + 1e-12) & s.valid_mask
        idx = np.where(vis)[0]
        if len(idx) == 0:
            empty_f = np.zeros(0, dtype=np.float64)
            empty_i = np.zeros(0, dtype=np.int64)
            return AsyncEventStream(
                trajectory_id=s.trajectory_id,
                view_id=s.view_id,
                profile_id=s.profile_id,
                seed=s.seed,
                event_id=empty_i,
                source_id=empty_i,
                modality=(),
                t_capture=empty_f,
                t_arrival=empty_f,
                t_device=empty_f,
                value=np.zeros((0, s.value.shape[1]), dtype=np.float64),
                valid_mask=np.zeros(0, dtype=bool),
                meta={"t_query": float(t_query), "order": order},
            )

        ev = s.event_id[idx]
        src = s.source_id[idx]
        tcap = s.t_capture[idx]
        tarr = s.t_arrival[idx]
        tdev = s.t_device[idx]

        if order == "arrival":
            perm = np.lexsort((ev, src, tarr))
        elif order == "capture":
            perm = np.lexsort((ev, src, tcap))
        else:
            perm = np.lexsort((ev, src, tdev))

        sel = idx[perm]
        return AsyncEventStream(
            trajectory_id=s.trajectory_id,
            view_id=s.view_id,
            profile_id=s.profile_id,
            seed=s.seed,
            event_id=s.event_id[sel],
            source_id=s.source_id[sel],
            modality=tuple(s.modality[i] for i in sel),
            t_capture=s.t_capture[sel],
            t_arrival=s.t_arrival[sel],
            t_device=s.t_device[sel],
            value=s.value[sel],
            valid_mask=s.valid_mask[sel],
            meta={"t_query": float(t_query), "order": order},
        )

    def measure_stream_statistics(self, t_query: float | None = None) -> dict[str, Any]:
        """Measure empirical out-of-order rate, latency quantiles, drop rate, and visibility."""
        s = self._stream if t_query is None else self.query(t_query, order="arrival")
        n = s.num_events
        if n == 0:
            return {
                "num_events": 0,
                "adj_capture_inversion_rate": 0.0,
                "adj_device_inversion_rate": 0.0,
                "global_ooo_event_fraction": 0.0,
                "delay_p50_ms": 0.0,
                "delay_p95_ms": 0.0,
            }

        # Ensure ordered by arrival when measuring arrival-stream OOO statistics
        perm = np.lexsort((s.event_id, s.source_id, s.t_arrival))
        tcap = s.t_capture[perm]
        tdev = s.t_device[perm]
        tarr = s.t_arrival[perm]
        delays_ms = (tarr - tcap) * 1000.0

        if n >= 2:
            adj_cap_inv = float(np.mean((tcap[1:] - tcap[:-1]) < -1e-12))
            adj_dev_inv = float(np.mean((tdev[1:] - tdev[:-1]) < -1e-12))
            running_max_tcap = np.maximum.accumulate(tcap)
            global_ooo = float(np.mean(tcap < (running_max_tcap - 1e-12)))
        else:
            adj_cap_inv = 0.0
            adj_dev_inv = 0.0
            global_ooo = 0.0

        attempted = int(self._stream.meta.get("total_attempted", self._stream.num_events))
        dropped = int(self._stream.meta.get("total_dropped", 0))

        return {
            "num_events": n,
            "attempted_events": attempted,
            "dropped_events": dropped,
            "empirical_drop_rate": float(dropped / max(attempted, 1)),
            "visibility_rate_at_query": float(n / max(self._stream.num_valid_events, 1)),
            "adj_capture_inversion_rate": adj_cap_inv,
            "adj_device_inversion_rate": adj_dev_inv,
            "global_ooo_event_fraction": global_ooo,
            "delay_p50_ms": float(np.percentile(delays_ms, 50)),
            "delay_p90_ms": float(np.percentile(delays_ms, 90)),
            "delay_p95_ms": float(np.percentile(delays_ms, 95)),
            "delay_p99_ms": float(np.percentile(delays_ms, 99)),
        }
