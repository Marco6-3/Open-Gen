"""exp_007_timing: Physically consistent multi-rate asynchronous contact simulator & representations.

Explicitly separates 4 clocks:
  1. t_sample:  physical instant when an independent sensor actually samples
  2. t_arrive:  instant when packet reaches decision buffer (t_sample + delay_s + jitter_s)
  3. t_decide:  20 Hz decision clock (every 50 ms), reading ONLY packets with t_arrive <= t_decide
  4. t_execute: 100 Hz (or 200 Hz) actuation instant when predicted H sub-steps apply to the plant

Never copies observations across modalities or steps to fake higher sampling rates.
Provides 4 matched learned representations (A, B, C, D) plus a separate Classical_PI baseline:
  - A_uniform_20hz_latest:         1 token / 50 ms, latest arrived sample per modality
  - B_window_20hz_causal_agg:      1 token / 50 ms, causal (t_{k-1}, t_k] latest/mean/min/max/count
  - C_native_async_timestamps:     1 token / arrived packet, modality one-hot, exact true t_sample
  - D_order_only_erased_intervals: exact same tokens & order as C, uniform synthetic timestamps
  - Classical_PI (separate):       progress-aligned PI + lateral tracker on same causal buffer & limits
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import torch
from torch import Tensor

from open_gen.gen_model import GenConfig, GenModel

from .gen_core import (
    ACT_DIM,
    OBS_DIM,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
)
from .task04_contact import (
    FORCE_SCALE,
    PAD_LEN,
    PAD_X0,
    PAD_X1,
    force_profile_demo_a,
    force_profile_demo_b,
    sample_procedural_train_force_profile,
)

RepresentationName = Literal[
    "A_uniform_20hz_latest",
    "B_window_20hz_causal_agg",
    "C_native_async_timestamps",
    "D_order_only_erased_intervals",
]

ALL_REPRESENTATIONS: tuple[RepresentationName, ...] = (
    "A_uniform_20hz_latest",
    "B_window_20hz_causal_agg",
    "C_native_async_timestamps",
    "D_order_only_erased_intervals",
)

# Shared control & plant constants
NOMINAL_DURATION_S: float = 1.20
DECISION_PERIOD_S: float = 0.050  # 20 Hz decision clock
SUBSTEP_DT_100HZ: float = 0.010  # 100 Hz execution/plant clock
EXEC_SUBSTEPS_PER_DECISION: int = 5  # H = 5 sub-steps * 10 ms = 50 ms

# Shared physical actuator slew limits expressed per 10 ms (100 Hz)
MAX_DX_PER_10MS: float = 0.0048  # m / 10ms (0.48 m/s; accommodates up to 2.4x speed)
MAX_DY_PER_10MS: float = 0.0035  # m / 10ms (0.35 m/s)
MAX_DZ_PER_10MS: float = 0.0030  # m / 10ms (0.30 m/s)

# Nominal combined sensor arrival density for D interval matching (100 + 50 + 20 = 170 Hz)
D_UNIFORM_INTERVAL_S: float = 1.0 / 170.0

# Action normalization scales (unitless O(1) for flow-matching expert)
ACT_SCALE_XY: float = 250.0  # 0.002 m/10ms -> 0.5
ACT_SCALE_Z: float = 400.0  # 0.0015 m/10ms -> 0.6

# Fixed rolling window token caps (matched A==B and C==D)
WINDOW_CAP_AB: int = 24  # 24 * 50 ms = 1.20 s
WINDOW_CAP_CD: int = 64  # up to 64 recent async packets inside context window

# Padding token & fixed pre-demo timestamp (identical across train and eval)
PAD_TIMESTAMP_S: float = -3.5

# Neutral constant placeholder frame (zero synthetic vision leakage, identical across A/B/C/D)
NEUTRAL_FRAME_8X8: Tensor = torch.zeros(1, 3, 8, 8, dtype=torch.float32)

# Modality IDs
MOD_FORCE: int = 0
MOD_PROPRIO: int = 1
MOD_POS: int = 2


@dataclass(frozen=True, slots=True)
class ContactPulse:
    """Short transient surface height/stiffness perturbation for causal response timing."""

    t_start_s: float  # nominal physical start time along trajectory (used for reference logging)
    s_center: float  # spatial center along pad s in [0, 1]
    s_half_width: float  # spatial half-width corresponding to pulse_duration_s at nominal speed
    height_bump_m: float  # positive = raised hard bump (force spike), negative = dip
    stiffness_mult: float = 1.0  # local stiffness multiplier during bump


@dataclass(frozen=True, slots=True)
class AsyncWipeScene:
    """Complete physical world specification (hidden stiffness/recess/pulse from policy)."""

    stiffness_k: float
    z_nominal: float
    curve_y_amp: float
    has_recess: bool
    recess_s_start: float
    recess_s_end: float
    recess_depth_m: float
    pulses: tuple[ContactPulse, ...]
    duration_s: float = NOMINAL_DURATION_S
    speed_scale: float = 1.0

    def in_recess(self, s: float) -> bool:
        return self.has_recess and (self.recess_s_start <= s <= self.recess_s_end)

    def surface_z_and_k(self, s: float) -> tuple[float, float]:
        z = self.z_nominal
        k = self.stiffness_k
        if self.in_recess(s):
            z -= self.recess_depth_m
        for p in self.pulses:
            if abs(s - p.s_center) <= p.s_half_width:
                # Smooth raised-cosine ridge for clean continuous-time consistency
                u = (s - p.s_center) / max(p.s_half_width, 1e-6)
                w = 0.5 * (1.0 + math.cos(math.pi * u))
                z += p.height_bump_m * w
                k *= 1.0 + (p.stiffness_mult - 1.0) * w
        return z, k

    def target_y(self, s: float) -> float:
        return 0.30 + self.curve_y_amp * math.sin(math.pi * min(1.0, max(0.0, s)))


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """Independent sampling periods, phases, causal communication delay, jitter, and drops."""

    force_period_s: float = 0.010  # 100 Hz (or 0.005 s for 200 Hz tactile check)
    proprio_period_s: float = 0.020  # 50 Hz
    pos_period_s: float = 0.050  # 20 Hz (low-rate position only, NOT image)
    force_phase_s: float = 0.0
    proprio_phase_s: float = 0.0
    pos_phase_s: float = 0.0
    delay_s: float = 0.040  # 0, 0.040, 0.080, 0.160, 0.240 s
    jitter_max_s: float = 0.0  # causal extra uniform [0, jitter_max_s]
    drop_prob_force: float = 0.0
    drop_prob_proprio: float = 0.0
    drop_prob_pos: float = 0.0
    force_noise_n: float = 0.08
    pos_noise_m: float = 0.0005
    proprio_z_noise_m: float = 0.0001


@dataclass(frozen=True, slots=True)
class SensorPacket:
    """One genuinely sampled asynchronous sensor event with explicit sample & arrival clocks."""

    modality: int  # 0=force, 1=proprio, 2=pos
    t_sample: float
    t_arrive: float
    values: tuple[float, ...]  # force: (f_meas, in_contact); proprio: (ee_z, vel_x, vel_z); pos: (ee_x, ee_y, s, amp)


class CausalArrivalBuffer:
    """Strictly causal arrival buffer exposing ONLY packets with t_arrive <= t_decide."""

    def __init__(self) -> None:
        self._packets: list[SensorPacket] = []

    def push(self, pkt: SensorPacket) -> None:
        self._packets.append(pkt)

    def all_packets_internal(self) -> list[SensorPacket]:
        return list(self._packets)

    def query_arrived(self, t_decide: float) -> list[SensorPacket]:
        arrived = [p for p in self._packets if p.t_arrive <= t_decide + 1e-9]
        # Deterministic ordering by physical sample time, then modality
        arrived.sort(key=lambda p: (p.t_sample, p.modality, p.t_arrive))
        return arrived

    def query_arrived_in_window(self, t_lo: float, t_hi: float) -> list[SensorPacket]:
        win = [
            p
            for p in self._packets
            if (p.t_arrive > t_lo + 1e-9) and (p.t_arrive <= t_hi + 1e-9)
        ]
        win.sort(key=lambda p: (p.t_sample, p.modality, p.t_arrive))
        return win

    def latest_by_modality(self, t_decide: float) -> dict[int, SensorPacket | None]:
        out: dict[int, SensorPacket | None] = {MOD_FORCE: None, MOD_PROPRIO: None, MOD_POS: None}
        for p in self.query_arrived(t_decide):
            cur = out[p.modality]
            if cur is None or p.t_sample >= cur.t_sample:
                out[p.modality] = p
        return out

    def mutate_unarrived_after(self, t_decide: float, offset: float = 99.0) -> int:
        """Test helper: corrupt ALL packets with t_arrive > t_decide to verify strict causality."""
        changed = 0
        new_list: list[SensorPacket] = []
        for p in self._packets:
            if p.t_arrive > t_decide + 1e-9:
                changed += 1
                new_list.append(
                    SensorPacket(
                        modality=p.modality,
                        t_sample=p.t_sample,
                        t_arrive=p.t_arrive,
                        values=tuple(v + offset for v in p.values),
                    )
                )
            else:
                new_list.append(p)
        self._packets = new_list
        return changed


def delay_ms_to_steps(delay_ms: int | float, dt_s: float = SUBSTEP_DT_100HZ) -> int:
    """Convert causal delay in ms to exact integer physics steps (e.g. 40 ms @ 10 ms = 4)."""
    steps_f = (delay_ms / 1000.0) / dt_s
    steps = int(round(steps_f))
    if abs(steps - steps_f) > 1e-6:
        raise ValueError(f"Delay {delay_ms} ms is not an exact integer multiple of dt={dt_s*1000:.2f} ms")
    return steps


def _due_to_sample(step_idx: int, period_s: float, phase_s: float, dt_s: float) -> bool:
    """Exact floor-crossing periodic sampler check: fires once per period without phase blackout."""
    t_now = step_idx * dt_s
    if t_now + 1e-9 < phase_s:
        return False
    c_now = math.floor((t_now - phase_s + 1e-9) / period_s)
    if step_idx == 0:
        return c_now >= 0
    t_prev = (step_idx - 1) * dt_s
    if t_prev + 1e-9 < phase_s:
        return c_now >= 0
    c_prev = math.floor((t_prev - phase_s + 1e-9) / period_s)
    return c_now > c_prev


def sample_sensors_at_tick(
    buf: CausalArrivalBuffer,
    t_now: float,
    dt_s: float,
    ee_x: float,
    ee_y: float,
    ee_z: float,
    vel_x: float,
    vel_z: float,
    f_true: float,
    curve_y_amp: float,
    cfg: SensorConfig,
    rng: random.Random,
    *,
    step_idx: int | None = None,
) -> list[SensorPacket]:
    """Emit genuinely independent sensor packets according to each modality's clock & drops."""
    emitted: list[SensorPacket] = []
    idx = int(round(t_now / dt_s)) if step_idx is None else step_idx

    if _due_to_sample(idx, cfg.force_period_s, cfg.force_phase_s, dt_s):
        if rng.random() >= cfg.drop_prob_force:
            jitter = rng.uniform(0.0, cfg.jitter_max_s) if cfg.jitter_max_s > 0.0 else 0.0
            f_meas = max(0.0, f_true + rng.gauss(0.0, cfg.force_noise_n))
            in_c = 1.0 if f_meas > 0.25 else 0.0
            pkt = SensorPacket(MOD_FORCE, t_now, t_now + cfg.delay_s + jitter, (f_meas, in_c))
            buf.push(pkt)
            emitted.append(pkt)

    if _due_to_sample(idx, cfg.proprio_period_s, cfg.proprio_phase_s, dt_s):
        if rng.random() >= cfg.drop_prob_proprio:
            jitter = rng.uniform(0.0, cfg.jitter_max_s) if cfg.jitter_max_s > 0.0 else 0.0
            zm = ee_z + rng.gauss(0.0, cfg.proprio_z_noise_m)
            pkt = SensorPacket(MOD_PROPRIO, t_now, t_now + cfg.delay_s + jitter, (zm, vel_x, vel_z))
            buf.push(pkt)
            emitted.append(pkt)

    if _due_to_sample(idx, cfg.pos_period_s, cfg.pos_phase_s, dt_s):
        if rng.random() >= cfg.drop_prob_pos:
            jitter = rng.uniform(0.0, cfg.jitter_max_s) if cfg.jitter_max_s > 0.0 else 0.0
            xm = ee_x + rng.gauss(0.0, cfg.pos_noise_m)
            ym = ee_y + rng.gauss(0.0, cfg.pos_noise_m)
            s_est = min(1.2, max(-0.2, (xm - PAD_X0) / PAD_LEN))
            pkt = SensorPacket(
                MOD_POS, t_now, t_now + cfg.delay_s + jitter, (xm, ym, s_est, curve_y_amp)
            )
            buf.push(pkt)
            emitted.append(pkt)

    return emitted


def shared_planar_step(
    buf: CausalArrivalBuffer,
    t_decide: float,
    speed_scale: float,
    dt_s: float,
    substeps_per_dec: int,
) -> tuple[float, float]:
    """Shared causal planar carriage tracker used identically by Classical_PI and A/B/C/D."""
    px = buf.latest_by_modality(t_decide)[MOD_POS]
    v_x = (PAD_LEN / NOMINAL_DURATION_S) * speed_scale
    dx_nom = v_x * dt_s
    if px is not None:
        _xm, ym, s_hat, c_amp = px.values
    else:
        ym, s_hat, c_amp = 0.30, 0.0, 0.0
    s_nxt = min(1.0, max(0.0, s_hat + (dx_nom / PAD_LEN) * substeps_per_dec))
    y_want = 0.30 + c_amp * math.sin(math.pi * s_nxt)
    dy_nom = (y_want - ym) / max(1, substeps_per_dec)
    return dx_nom, dy_nom


def clamp_substep_action(dx: float, dy: float, dz: float, dt_s: float = SUBSTEP_DT_100HZ) -> tuple[float, float, float]:
    """Shared physical actuator rate limit scaled continuously by dt_s."""
    scale = dt_s / SUBSTEP_DT_100HZ
    lx, ly, lz = MAX_DX_PER_10MS * scale, MAX_DY_PER_10MS * scale, MAX_DZ_PER_10MS * scale
    return (
        max(-lx, min(lx, dx)),
        max(-ly, min(ly, dy)),
        max(-lz, min(lz, dz)),
    )


def _encode_demo_summary_tokens(
    profile_fn: Callable[[float], float],
    k_demo: float,
    curve_y_amp: float,
    rng: random.Random,
    n_demo_pts: int = 9,
) -> tuple[list[list[float]], list[float], list[tuple[float, float]]]:
    """Encode a clean reference demonstration (shared identically across A/B/C/D)."""
    toks: list[list[float]] = []
    times: list[float] = []
    pairs: list[tuple[float, float]] = []
    for i in range(n_demo_pts):
        s = i / float(n_demo_pts - 1)
        f_true = profile_fn(s)
        f_meas = max(0.0, f_true + rng.gauss(0.0, 0.05))
        pairs.append((s, f_meas))
        ee_x = PAD_X0 + s * PAD_LEN
        ee_y = 0.30 + curve_y_amp * math.sin(math.pi * s)
        ee_z = -f_true / k_demo
        row = [0.0] * OBS_DIM
        # Demo token flag in channel 31 = 1.0
        row[0] = math.cos(math.pi * s)
        row[1] = math.sin(math.pi * s)
        row[2] = math.cos(2.0 * math.pi * s)
        row[3] = math.sin(2.0 * math.pi * s)
        row[6], row[7] = ee_x, ee_y
        row[16], row[17], row[18], row[19] = PAD_X0, PAD_X1, s, curve_y_amp
        row[24] = ee_z * 20.0
        row[26] = f_meas / FORCE_SCALE
        row[29] = 1.0 if f_meas > 0.25 else 0.0
        row[30] = 1.0  # present
        row[31] = 1.0  # is_demo
        toks.append(row)
        times.append(-2.0 + 0.125 * i)
    return toks, times, pairs


def _interp_force_pairs(pairs: list[tuple[float, float]], s: float) -> float:
    s = min(1.0, max(0.0, s))
    for i in range(len(pairs) - 1):
        s0, f0 = pairs[i]
        s1, f1 = pairs[i + 1]
        if s0 <= s <= s1 + 1e-9:
            u = (s - s0) / max(s1 - s0, 1e-8)
            return f0 * (1.0 - u) + f1 * u
    return pairs[-1][1]


def encode_latest_token(latest: dict[int, SensorPacket | None], t_decide: float) -> list[float]:
    """Representation A: strictly latest arrived value per modality (zero future info).

    Age scalars are intentionally omitted (channels 12..14 stay 0.0) so that C and D
    differ SOLELY in ContinuousTimeRoPE timestamps without leaking true sample age
    through ``proprio_now``.
    """
    _ = t_decide
    row = [0.0] * OBS_DIM
    pf = latest[MOD_FORCE]
    pp = latest[MOD_PROPRIO]
    px = latest[MOD_POS]
    if pf is not None:
        row[26] = pf.values[0] / FORCE_SCALE
        row[29] = pf.values[1]
        row[20] = 1.0  # force present
    if pp is not None:
        row[24] = pp.values[0] * 20.0
        row[27] = pp.values[1] * 20.0
        row[28] = pp.values[2] * 100.0
        row[21] = 1.0  # proprio present
    if px is not None:
        xm, ym, s_est, amp = px.values
        row[0] = math.cos(math.pi * s_est)
        row[1] = math.sin(math.pi * s_est)
        row[2] = math.cos(2.0 * math.pi * s_est)
        row[3] = math.sin(2.0 * math.pi * s_est)
        row[6], row[7] = xm, ym
        row[16], row[17], row[18], row[19] = PAD_X0, PAD_X1, s_est, amp
        row[22] = 1.0  # pos present
    row[30] = 1.0  # valid online token
    return row


def encode_window_agg_token(
    window_pkts: list[SensorPacket],
    latest: dict[int, SensorPacket | None],
    t_decide: float,
) -> list[float]:
    """Representation B: causal (t_{k-1}, t_k] aggregation including latest/mean/min/max/count."""
    row = encode_latest_token(latest, t_decide)
    f_vals = [p.values[0] / FORCE_SCALE for p in window_pkts if p.modality == MOD_FORCE]
    z_vals = [p.values[0] * 20.0 for p in window_pkts if p.modality == MOD_PROPRIO]
    if f_vals:
        row[4] = sum(f_vals) / len(f_vals)  # mean force in window
        row[5] = min(f_vals)  # min force in window
        row[8] = max(f_vals)  # max force in window (captures short spikes!)
        row[9] = len(f_vals) / 10.0  # force packet count
    if z_vals:
        row[10] = sum(z_vals) / len(z_vals)  # mean z
        row[11] = max(z_vals) - min(z_vals)  # z excursion in window
        row[15] = len(z_vals) / 5.0  # proprio packet count
    row[23] = 1.0  # aggregated window marker
    return row


def encode_async_packet_token(pkt: SensorPacket) -> list[float]:
    """Representation C/D: ONE individual genuinely arrived packet; other modalities strictly 0!"""
    row = [0.0] * OBS_DIM
    if pkt.modality == MOD_FORCE:
        row[26] = pkt.values[0] / FORCE_SCALE
        row[29] = pkt.values[1]
        row[20] = 1.0  # one-hot force
    elif pkt.modality == MOD_PROPRIO:
        row[24] = pkt.values[0] * 20.0
        row[27] = pkt.values[1] * 20.0
        row[28] = pkt.values[2] * 100.0
        row[21] = 1.0  # one-hot proprio
    elif pkt.modality == MOD_POS:
        xm, ym, s_est, amp = pkt.values
        row[0] = math.cos(math.pi * s_est)
        row[1] = math.sin(math.pi * s_est)
        row[2] = math.cos(2.0 * math.pi * s_est)
        row[3] = math.sin(2.0 * math.pi * s_est)
        row[6], row[7] = xm, ym
        row[16], row[17], row[18], row[19] = PAD_X0, PAD_X1, s_est, amp
        row[22] = 1.0  # one-hot pos
    row[30] = 1.0  # online packet
    return row


def build_decision_context(
    rep: RepresentationName,
    demo_toks: list[list[float]],
    demo_times: list[float],
    buf: CausalArrivalBuffer,
    t_decide: float,
    t_prev_decide: float,
    delay_s: float,
    *,
    ab_history_toks: list[list[float]] | None = None,
    ab_history_times: list[float] | None = None,
    history_horizon_s: float | None = None,
    dt_s: float = SUBSTEP_DT_100HZ,
) -> tuple[list[list[float]], list[float], list[float], dict[str, float]]:
    """Build strictly causal model input tokens, timestamps, proprio_now, and info-age stats.

    Guarantees ZERO access to any packet with ``t_arrive > t_decide + 1e-9``.
    When ``history_horizon_s`` is set, ALL representations (A, B, C, D) truncate
    their rolling context to the exact same physical lookback window
    ``t_sample >= (t_decide - delay_s) - history_horizon_s``.
    """
    arrived = buf.query_arrived(t_decide)
    latest = buf.latest_by_modality(t_decide)

    ages_ms: dict[str, float] = {}
    for mod_name, mod_id in (("force", MOD_FORCE), ("proprio", MOD_PROPRIO), ("pos", MOD_POS)):
        p = latest[mod_id]
        ages_ms[f"age_{mod_name}_ms"] = (t_decide - p.t_sample) * 1000.0 if p is not None else -1.0

    # proprio_now (fed to ActionExpert fast cond) is ALWAYS strictly causal from arrived packets!
    proprio_now = encode_latest_token(latest, t_decide)
    if rep == "B_window_20hz_causal_agg":
        win = buf.query_arrived_in_window(t_prev_decide, t_decide)
        proprio_now = encode_window_agg_token(win, latest, t_decide)

    t_anchor = t_decide - delay_s
    t_cutoff = (t_anchor - history_horizon_s - 1e-9) if history_horizon_s is not None else None
    is_200hz = dt_s < 0.0075

    # 1. Fixed padding for A/B
    if rep in ("A_uniform_20hz_latest", "B_window_20hz_causal_agg"):
        cur_tok = (
            encode_latest_token(latest, t_decide)
            if rep == "A_uniform_20hz_latest"
            else encode_window_agg_token(buf.query_arrived_in_window(t_prev_decide, t_decide), latest, t_decide)
        )
        all_t = list(ab_history_toks or []) + [cur_tok]
        all_ts = list(ab_history_times or []) + [t_anchor]
        if history_horizon_s is not None and t_cutoff is not None:
            cap_ab = int(round(history_horizon_s / DECISION_PERIOD_S)) + 2
            kept = [(tk, ts) for tk, ts in zip(all_t, all_ts, strict=True) if ts >= t_cutoff]
            kept = kept[-cap_ab:]
            hist_t = [x[0] for x in kept]
            hist_ts = [x[1] for x in kept]
        else:
            cap_ab = WINDOW_CAP_AB
            hist_t = all_t[-cap_ab:]
            hist_ts = all_ts[-cap_ab:]
        n_p = len(hist_t)
        ages_ms["n_active_tokens"] = float(len(demo_toks) + n_p)
        pad_n = cap_ab - n_p
        pad_toks = [[0.0] * OBS_DIM for _ in range(pad_n)]
        pad_times = [PAD_TIMESTAMP_S] * pad_n
        return demo_toks + pad_toks + hist_t, demo_times + pad_times + hist_ts, proprio_now, ages_ms

    # C and D share the EXACT SAME arrived packet sequence, token vectors, and padding!
    if history_horizon_s is not None and t_cutoff is not None:
        cap_cd = int(round(history_horizon_s * (310.0 if is_200hz else 230.0))) + 16
        tail = [p for p in arrived if p.t_sample >= t_cutoff][-cap_cd:]
        d_interval = (1.0 / 270.0) if is_200hz else D_UNIFORM_INTERVAL_S
    else:
        cap_cd = WINDOW_CAP_CD
        tail = arrived[-cap_cd:]
        d_interval = D_UNIFORM_INTERVAL_S

    pkt_toks = [encode_async_packet_token(p) for p in tail]
    n_p = len(pkt_toks)
    ages_ms["n_active_tokens"] = float(len(demo_toks) + n_p)
    pad_n = cap_cd - n_p
    pad_toks = [[0.0] * OBS_DIM for _ in range(pad_n)]
    pad_times = [PAD_TIMESTAMP_S] * pad_n
    if rep == "C_native_async_timestamps":
        pkt_times = [p.t_sample for p in tail]
    elif rep == "D_order_only_erased_intervals":
        # Erase real inter-sample spacing ONLY for real arrived online packets!
        pkt_times = [t_anchor - (n_p - 1 - i) * d_interval for i in range(n_p)]
    else:
        raise ValueError(f"Unknown representation: {rep}")

    return demo_toks + pad_toks + pkt_toks, demo_times + pad_times + pkt_times, proprio_now, ages_ms


def sample_async_scene(
    rng: random.Random,
    *,
    is_test: bool = False,
    pulse_width_ms: float = 30.0,
    speed_scale: float = 1.0,
    has_recess: bool = True,
    force_profile_override: Callable[[float], float] | None = None,
) -> tuple[AsyncWipeScene, Callable[[float], float], float]:
    """Sample a paired physical wiping scene with randomized recess & short contact pulses."""
    if force_profile_override is not None:
        prof = force_profile_override
    elif is_test:
        prof = rng.choice((force_profile_demo_a, force_profile_demo_b))
    else:
        r = rng.random()
        if r < 0.25:
            prof = force_profile_demo_a
        elif r < 0.50:
            prof = force_profile_demo_b
        else:
            prof = sample_procedural_train_force_profile(rng)

    k_demo = rng.uniform(380.0, 560.0) if not is_test else 450.0
    k_surf = rng.uniform(260.0, 1050.0)
    z_nom = rng.uniform(-0.003, 0.003)
    c_amp = rng.uniform(-0.04, 0.04) if rng.random() < 0.6 else 0.0

    # Randomized recess (never fixed to one hardcoded location!)
    r_start = rng.uniform(0.32, 0.56)
    r_width = rng.uniform(0.08, 0.14)
    r_depth = rng.uniform(0.008, 0.014)

    # Short contact pulse (half-width in normalized spatial progress s)
    s_half = 0.5 * ((pulse_width_ms / 1000.0) / NOMINAL_DURATION_S)
    # Place pulse off-recess so response latency measurement is unconfounded
    p_center = rng.uniform(0.18, 0.28) if rng.random() < 0.5 else rng.uniform(0.72, 0.84)
    bump_sign = 1.0 if rng.random() < 0.7 else -1.0
    bump_h = bump_sign * rng.uniform(0.0055, 0.0095)
    p_t_start = max(0.0, (p_center - s_half) * NOMINAL_DURATION_S / max(speed_scale, 0.2))
    pulse = ContactPulse(
        t_start_s=p_t_start,
        s_center=p_center,
        s_half_width=s_half,
        height_bump_m=bump_h,
        stiffness_mult=1.25 if bump_sign > 0 else 1.0,
    )
    scene = AsyncWipeScene(
        stiffness_k=k_surf,
        z_nominal=z_nom,
        curve_y_amp=c_amp,
        has_recess=has_recess,
        recess_s_start=r_start,
        recess_s_end=r_start + r_width,
        recess_depth_m=r_depth,
        pulses=(pulse,),
        duration_s=NOMINAL_DURATION_S / max(speed_scale, 0.2),
        speed_scale=speed_scale,
    )
    return scene, prof, k_demo


def make_oracle_substep_action(
    scene: AsyncWipeScene,
    profile_fn: Callable[[float], float],
    ee_x: float,
    ee_y: float,
    ee_z: float,
    dt_s: float = SUBSTEP_DT_100HZ,
) -> tuple[float, float, float]:
    """Reference teacher generating physical target actions for training supervision."""
    v_x = (PAD_LEN / NOMINAL_DURATION_S) * scene.speed_scale
    dx = v_x * dt_s
    s_nxt = min(1.0, max(0.0, (ee_x + dx - PAD_X0) / PAD_LEN))
    y_want = scene.target_y(s_nxt)
    dy = y_want - ee_y
    z_surf, k_loc = scene.surface_z_and_k(s_nxt)
    if scene.in_recess(s_nxt):
        # Hold nominal approach plane across recess instead of diving
        z_want = scene.z_nominal - profile_fn(s_nxt) / scene.stiffness_k
    else:
        z_want = z_surf - profile_fn(s_nxt) / k_loc
    dz = z_want - ee_z
    return clamp_substep_action(dx, dy, dz, dt_s=dt_s)


def build_classical_pi_controller(
    demo_pairs: list[tuple[float, float]],
    *,
    dt_s: float = SUBSTEP_DT_100HZ,
    kp: float = 0.00055,
    ki: float = 0.00009,
    speed_scale: float = 1.0,
):
    """Separate hand-coded Classical PI baseline reading ONLY the causal arrival buffer."""
    int_err = [0.0]

    def _ctrl(
        buf: CausalArrivalBuffer,
        t_decide: float,
        _n_sub: int = EXEC_SUBSTEPS_PER_DECISION,
    ) -> list[tuple[float, float, float]]:
        latest = buf.latest_by_modality(t_decide)
        px = latest[MOD_POS]
        pf = latest[MOD_FORCE]
        dx_nom, dy_nom = shared_planar_step(buf, t_decide, speed_scale, dt_s, _n_sub)
        s_hat = px.values[2] if px is not None else 0.0
        f_meas = pf.values[0] if pf is not None else 4.0

        f_ref = _interp_force_pairs(demo_pairs, s_hat)
        err = f_ref - f_meas
        # Simple causal integral action with windup clamp (no oracle recess awareness!)
        int_err[0] = max(-25.0, min(25.0, int_err[0] + err))
        dz_step = -(kp * err + ki * int_err[0]) / max(1, _n_sub)
        act = clamp_substep_action(dx_nom, dy_nom, dz_step, dt_s=dt_s)
        return [act for _ in range(_n_sub)]

    return _ctrl


def compute_response_latency_metrics(
    tick_log: list[dict[str, Any]],
    scene: AsyncWipeScene,
    dt_s: float = SUBSTEP_DT_100HZ,
) -> dict[str, Any]:
    """Pre-defined perturbation -> first effective correction latency.

    Effective correction: after |f_true - f_target| >= 1.5 N following pulse onset,
    action dz moves in the error-reducing direction (|dz| >= 0.00025 m/10ms scaled by dt)
    for 2 consecutive ticks AND |f_true - f_target| drops >= 0.5 N within the next 40 ms.
    """
    if not scene.pulses:
        return {"detected": False, "latency_ms": None, "unresponsive": False}

    p = scene.pulses[0]
    onset_idx = None
    for i, rec in enumerate(tick_log):
        if abs(rec["s"] - p.s_center) <= p.s_half_width and abs(rec["f_err"]) >= 1.5:
            onset_idx = i
            break
    if onset_idx is None:
        return {"detected": False, "latency_ms": None, "unresponsive": False}

    t_onset = tick_log[onset_idx]["t_exec"]
    min_dz = 0.00025 * (dt_s / SUBSTEP_DT_100HZ)
    lookahead_40ms = max(1, int(round(0.040 / dt_s)))

    for i in range(onset_idx, len(tick_log) - 1):
        err_i = tick_log[i]["f_err"]  # f_true - f_target (>0 means too hard -> want dz > 0)
        if abs(err_i) < 1.5:
            continue
        sign_needed = 1.0 if err_i > 0.0 else -1.0
        dz0 = tick_log[i]["dz"]
        dz1 = tick_log[i + 1]["dz"]
        if dz0 * sign_needed >= min_dz and dz1 * sign_needed >= min_dz:
            j_end = min(len(tick_log) - 1, i + lookahead_40ms)
            future_min_err = min(abs(tick_log[j]["f_err"]) for j in range(i + 1, j_end + 1))
            if abs(err_i) - future_min_err >= 0.5:
                return {
                    "detected": True,
                    "latency_ms": round((tick_log[i]["t_exec"] - t_onset) * 1000.0, 2),
                    "unresponsive": False,
                }
    return {"detected": True, "latency_ms": None, "unresponsive": True}


def run_async_episode(
    scene: AsyncWipeScene,
    profile_fn: Callable[[float], float],
    k_demo: float,
    sensor_cfg: SensorConfig,
    rng: random.Random,
    *,
    dt_s: float = SUBSTEP_DT_100HZ,
    decision_fn: Callable[[CausalArrivalBuffer, float, float, list[list[float]], list[float], dict[str, Any]], list[tuple[float, float, float]]] | None = None,
    record_for_training: bool = False,
    rep_for_training: RepresentationName = "C_native_async_timestamps",
    n_coverage_bins: int = 8,
    peak_force_limit_n: float = 15.5,
    history_horizon_s: float | None = None,
) -> dict[str, Any]:
    """Run one complete closed-loop 4-clock asynchronous contact episode."""
    demo_toks, demo_times, demo_pairs = _encode_demo_summary_tokens(
        profile_fn, k_demo, scene.curve_y_amp, rng
    )
    buf = CausalArrivalBuffer()
    total_substeps = int(round(scene.duration_s / dt_s))
    substeps_per_dec = int(round(DECISION_PERIOD_S / dt_s))

    ee_x = PAD_X0
    ee_y = scene.target_y(0.0)
    z0, k0 = scene.surface_z_and_k(0.0)
    ee_z = z0 - profile_fn(0.0) / k0
    vel_x = 0.0
    vel_z = 0.0

    cur_chunk: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * substeps_per_dec
    chunk_ptr = 0
    a_hist_toks: list[list[float]] = []
    a_hist_times: list[float] = []
    b_hist_toks: list[list[float]] = []
    b_hist_times: list[float] = []
    t_prev_decide = -1e-6
    behav_mode = rng.random() if record_for_training else 1.0
    behav_pi = build_classical_pi_controller(demo_pairs, dt_s=dt_s, speed_scale=scene.speed_scale)
    ou_z = rng.uniform(-0.003, 0.003)
    last_prev_action = [0.0] * ACT_DIM
    dt_ratio = dt_s / SUBSTEP_DT_100HZ

    tick_log: list[dict[str, Any]] = []
    train_samples: list[dict[str, Any]] = []
    age_force_list: list[float] = []
    age_proprio_list: list[float] = []
    age_pos_list: list[float] = []
    exec_age_force_list: list[float] = []
    token_counts: list[int] = []
    force_sq_errs: list[float] = []
    path_y_errs: list[float] = []
    peak_force = 0.0

    bin_obs = [0] * n_coverage_bins
    bin_expected = [0] * n_coverage_bins
    bin_contact = [0] * n_coverage_bins

    for step_idx in range(total_substeps):
        t_now = step_idx * dt_s
        s_now = (ee_x - PAD_X0) / PAD_LEN
        z_surf, k_loc = scene.surface_z_and_k(s_now)
        f_true = k_loc * max(0.0, z_surf - ee_z)
        peak_force = max(peak_force, f_true)

        # 1. Clock 1 (t_sample) & Clock 2 (t_arrive)
        sample_sensors_at_tick(
            buf,
            t_now,
            dt_s,
            ee_x,
            ee_y,
            ee_z,
            vel_x,
            vel_z,
            f_true,
            scene.curve_y_amp,
            sensor_cfg,
            rng,
            step_idx=step_idx,
        )

        # 2. Clock 3 (t_decide @ 20 Hz)
        if step_idx % substeps_per_dec == 0:
            t_decide = t_now
            latest_meta = buf.latest_by_modality(t_decide)
            if latest_meta[MOD_FORCE] is not None:
                age_force_list.append((t_decide - latest_meta[MOD_FORCE].t_sample) * 1000.0)
            if latest_meta[MOD_PROPRIO] is not None:
                age_proprio_list.append((t_decide - latest_meta[MOD_PROPRIO].t_sample) * 1000.0)
            if latest_meta[MOD_POS] is not None:
                age_pos_list.append((t_decide - latest_meta[MOD_POS].t_sample) * 1000.0)

            if record_for_training:
                # Build all 4 representations from the EXACT same causal arrival state!
                rep_ctx: dict[str, Any] = {}
                for rname in ALL_REPRESENTATIONS:
                    if rname == "A_uniform_20hz_latest":
                        h_toks_in, h_ts_in = a_hist_toks, a_hist_times
                    elif rname == "B_window_20hz_causal_agg":
                        h_toks_in, h_ts_in = b_hist_toks, b_hist_times
                    else:
                        h_toks_in, h_ts_in = None, None
                    toks, times, pnow, _ages = build_decision_context(
                        rname,
                        demo_toks,
                        demo_times,
                        buf,
                        t_decide,
                        t_prev_decide,
                        sensor_cfg.delay_s,
                        ab_history_toks=h_toks_in,
                        ab_history_times=h_ts_in,
                        history_horizon_s=history_horizon_s,
                        dt_s=dt_s,
                    )
                    rep_ctx[rname] = (toks, times, pnow)
                # Update rolling histories for A and B independently with their OWN latest token!
                win_now = buf.query_arrived_in_window(t_prev_decide, t_decide)
                keep_ab = (int(round(history_horizon_s / DECISION_PERIOD_S)) + 2) if history_horizon_s is not None else WINDOW_CAP_AB
                a_hist_toks.append(encode_latest_token(latest_meta, t_decide))
                a_hist_times.append(t_decide - sensor_cfg.delay_s)
                del a_hist_toks[:-keep_ab]
                del a_hist_times[:-keep_ab]
                b_hist_toks.append(encode_window_agg_token(win_now, latest_meta, t_decide))
                b_hist_times.append(t_decide - sensor_cfg.delay_s)
                del b_hist_toks[:-keep_ab]
                del b_hist_times[:-keep_ab]

                # Generate optimal physical recovery target chunk from current state (ee_x, ee_y, ee_z)
                sim_x, sim_y, sim_z = ee_x, ee_y, ee_z
                tgt_chunk: list[tuple[float, float, float]] = []
                for _h in range(substeps_per_dec):
                    adx, ady, adz = make_oracle_substep_action(
                        scene, profile_fn, sim_x, sim_y, sim_z, dt_s=dt_s
                    )
                    tgt_chunk.append((adx, ady, adz))
                    sim_x += adx
                    sim_y += ady
                    sim_z += adz
                train_samples.append(
                    {
                        "t_decide": t_decide,
                        "delay_s": sensor_cfg.delay_s,
                        "contexts": rep_ctx,
                        "target_chunk": tgt_chunk,
                        "prev_action": list(last_prev_action),
                        "local_fast": [
                            ee_z * 20.0,
                            vel_x * 20.0,
                            vel_z * 100.0,
                            f_true / FORCE_SCALE,
                            1.0 if f_true > 0.25 else 0.0,
                        ],
                        "substep_fast": [],
                        "substep_oracle_dz_norm": [],
                    }
                )

                # Perturbed behavioral policy during data collection so states cover real
                # force spikes, stiffness mismatches, and recess recoveries!
                ou_z = 0.72 * ou_z + rng.gauss(0.0, 0.0012)
                ou_z = max(-0.004, min(0.004, ou_z))
                if behav_mode < 0.55:
                    pi_chunk = behav_pi(buf, t_decide, substeps_per_dec)
                    cur_chunk = [
                        clamp_substep_action(dx, dy, dz + (ou_z * 0.25 if h == 0 else 0.0), dt_s=dt_s)
                        for h, (dx, dy, dz) in enumerate(pi_chunk)
                    ]
                elif behav_mode < 0.80:
                    # Open-loop demo stiffness depth (creates genuine force error when k_surf != k_demo)
                    v_x = (PAD_LEN / NOMINAL_DURATION_S) * scene.speed_scale
                    dx_ol = v_x * dt_s
                    cur_chunk = []
                    sx, sy, sz = ee_x, ee_y, ee_z
                    for _h in range(substeps_per_dec):
                        sn = min(1.0, max(0.0, (sx + dx_ol - PAD_X0) / PAD_LEN))
                        yw = scene.target_y(sn)
                        zw = scene.z_nominal - profile_fn(sn) / k_demo + ou_z * 0.3
                        act = clamp_substep_action(dx_ol, yw - sy, zw - sz + rng.gauss(0.0, 0.0004), dt_s=dt_s)
                        cur_chunk.append(act)
                        sx += act[0]
                        sy += act[1]
                        sz += act[2]
                else:
                    cur_chunk = [
                        clamp_substep_action(
                            adx,
                            ady,
                            adz + rng.gauss(0.0, 0.0005),
                            dt_s=dt_s,
                        )
                        for adx, ady, adz in tgt_chunk
                    ]
            elif decision_fn is not None:
                info = {
                    "step_idx": step_idx,
                    "t_prev_decide": t_prev_decide,
                    "delay_s": sensor_cfg.delay_s,
                    "demo_toks": demo_toks,
                    "demo_times": demo_times,
                    "demo_pairs": demo_pairs,
                    "substeps_per_dec": substeps_per_dec,
                    "dt_s": dt_s,
                    "speed_scale": scene.speed_scale,
                    "prev_action": list(last_prev_action),
                }
                cur_chunk = decision_fn(buf, t_decide, t_prev_decide, demo_toks, demo_times, info)
                if "n_tokens" in info:
                    token_counts.append(int(info["n_tokens"]))
            else:
                # Step a local simulated copy (x, y, z) identically across dt so 100 Hz and 200 Hz match
                sim_x, sim_y, sim_z = ee_x, ee_y, ee_z
                cur_chunk = []
                for _h in range(substeps_per_dec):
                    adx, ady, adz = make_oracle_substep_action(
                        scene, profile_fn, sim_x, sim_y, sim_z, dt_s=dt_s
                    )
                    cur_chunk.append((adx, ady, adz))
                    sim_x += adx
                    sim_y += ady
                    sim_z += adz
            chunk_ptr = 0
            t_prev_decide = t_decide

        # 3. Clock 4 (t_execute @ 100/200 Hz)
        raw_dx, raw_dy, raw_dz = cur_chunk[min(chunk_ptr, len(cur_chunk) - 1)]
        dx, dy, dz = clamp_substep_action(raw_dx, raw_dy, raw_dz, dt_s=dt_s)
        chunk_ptr += 1

        # Record execution-time force information age
        lf_exec = buf.latest_by_modality(t_now)[MOD_FORCE]
        if lf_exec is not None:
            exec_age_force_list.append((t_now - lf_exec.t_sample) * 1000.0)

        in_recess = scene.in_recess(s_now)
        f_target = profile_fn(min(1.0, max(0.0, s_now)))
        if (not in_recess) and (-1e-9 <= s_now <= 1.0 + 1e-9):
            force_sq_errs.append((f_true - f_target) ** 2)
        path_y_errs.append(abs(ee_y - scene.target_y(s_now)))

        if -1e-9 <= s_now <= 1.0 + 1e-9:
            b = min(n_coverage_bins - 1, int(min(1.0, max(0.0, s_now)) * n_coverage_bins))
            bin_obs[b] += 1
            if not in_recess:
                bin_expected[b] += 1
                if f_true >= 0.25:
                    bin_contact[b] += 1

        tick_log.append(
            {
                "t_exec": t_now,
                "s": s_now,
                "ee_x": ee_x,
                "ee_y": ee_y,
                "ee_z": ee_z,
                "f_true": f_true,
                "f_target": f_target,
                "f_err": f_true - f_target,
                "dx": dx,
                "dy": dy,
                "dz": dz,
            }
        )

        if record_for_training and train_samples:
            _, _, odz = make_oracle_substep_action(scene, profile_fn, ee_x, ee_y, ee_z, dt_s=dt_s)
            train_samples[-1]["substep_fast"].append(
                [
                    ee_z * 20.0,
                    vel_x * 20.0,
                    vel_z * 100.0,
                    f_true / FORCE_SCALE,
                    1.0 if f_true > 0.25 else 0.0,
                ]
            )
            train_samples[-1]["substep_oracle_dz_norm"].append((odz / dt_ratio) * ACT_SCALE_Z)

        ee_x += dx
        ee_y += dy
        ee_z += dz
        vel_x = dx / dt_s
        vel_z = dz / dt_s
        last_prev_action = [
            (dx / dt_ratio) * 250.0,
            (dy / dt_ratio) * 250.0,
            (dz / dt_ratio) * ACT_SCALE_Z,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]

    # Final post-step check
    s_end = (ee_x - PAD_X0) / PAD_LEN
    z_end, k_end = scene.surface_z_and_k(s_end)
    f_end = k_end * max(0.0, z_end - ee_z)
    peak_force = max(peak_force, f_end)
    if -1e-9 <= s_end <= 1.0 + 1e-9:
        b = min(n_coverage_bins - 1, int(min(1.0, max(0.0, s_end)) * n_coverage_bins))
        bin_obs[b] += 1
        if not scene.in_recess(s_end):
            bin_expected[b] += 1
            if f_end >= 0.25:
                bin_contact[b] += 1

    exp_bins = [b for b in range(n_coverage_bins) if bin_expected[b] > 0]
    cov_bins = sum(1 for b in exp_bins if bin_contact[b] > 0)
    contact_bin_coverage = cov_bins / max(1, len(exp_bins))
    force_rmse = math.sqrt(sum(force_sq_errs) / max(1, len(force_sq_errs)))
    resp = compute_response_latency_metrics(tick_log, scene, dt_s=dt_s)

    return {
        "force_rmse_n": round(force_rmse, 4),
        "peak_force_n": round(peak_force, 4),
        "peak_violation": bool(peak_force > peak_force_limit_n),
        "final_progress": round(s_end, 4),
        "contact_bin_coverage": round(contact_bin_coverage, 4),
        "unobserved_bins": sum(1 for c in bin_obs if c == 0),
        "max_path_err_m": round(max(path_y_errs) if path_y_errs else 0.0, 5),
        "response_detected": resp["detected"],
        "response_latency_ms": resp["latency_ms"],
        "unresponsive": resp["unresponsive"],
        "mean_tokens_per_decision": round(sum(token_counts) / max(1, len(token_counts)), 2),
        "age_force_decide_mean_ms": round(sum(age_force_list) / max(1, len(age_force_list)), 2),
        "age_proprio_decide_mean_ms": round(sum(age_proprio_list) / max(1, len(age_proprio_list)), 2),
        "age_pos_decide_mean_ms": round(sum(age_pos_list) / max(1, len(age_pos_list)), 2),
        "age_force_exec_mean_ms": round(sum(exec_age_force_list) / max(1, len(exec_age_force_list)), 2),
        "train_samples": train_samples if record_for_training else [],
        "tick_log": tick_log,
        "demo_pairs": demo_pairs,
    }


def make_learned_async_decision_fn(
    model: GenModel,
    rep: RepresentationName,
    device: torch.device,
    *,
    flow_steps: int = 4,
    use_reflex: bool = False,
    reflex_calls_counter: list[int] | None = None,
    history_horizon_s: float | None = None,
):
    """Wrap a trained GenModel into a strictly causal 20 Hz decision callable.

    Contains ZERO hand-written feedback/PI/safety overrides!
    """
    model.eval()
    ab_toks: list[list[float]] = []
    ab_times: list[float] = []
    reflex_state_box: list[Tensor | None] = [None]
    prev_action_box: list[list[float]] = [[0.0] * ACT_DIM]

    @torch.no_grad()
    def _decide(
        buf: CausalArrivalBuffer,
        t_decide: float,
        t_prev_decide: float,
        demo_toks: list[list[float]],
        demo_times: list[float],
        info: dict[str, Any],
    ) -> list[tuple[float, float, float]]:
        delay_s = float(info["delay_s"])
        sub_n = int(info["substeps_per_dec"])
        dt_s = float(info["dt_s"])
        # Feed exact previous executed action vector (matches batched eval & training!)
        if "prev_action" in info:
            prev_action_box[0] = list(info["prev_action"])
        toks, times, pnow, ages = build_decision_context(
            rep,
            demo_toks,
            demo_times,
            buf,
            t_decide,
            t_prev_decide,
            delay_s,
            ab_history_toks=ab_toks,
            ab_history_times=ab_times,
            history_horizon_s=history_horizon_s,
            dt_s=dt_s,
        )
        if rep in ("A_uniform_20hz_latest", "B_window_20hz_causal_agg"):
            keep_ab = (int(round(history_horizon_s / DECISION_PERIOD_S)) + 2) if history_horizon_s is not None else WINDOW_CAP_AB
            ab_toks.append(toks[-1])
            ab_times.append(times[-1])
            del ab_toks[:-keep_ab]
            del ab_times[:-keep_ab]

        info["n_tokens"] = int(ages.get("n_active_tokens", len(toks)))
        h_cfg = model.cfg.action_space.horizon
        p_seq = torch.tensor([toks], dtype=torch.float32, device=device)
        p_t = torch.tensor([times], dtype=torch.float32, device=device)
        q_t = torch.tensor([[t_decide]], dtype=torch.float32, device=device)
        pref = torch.tensor([[prev_action_box[0]]], dtype=torch.float32, device=device).unsqueeze(2)
        dummy_tgt = torch.zeros(1, 1, h_cfg, ACT_DIM, dtype=torch.float32, device=device)
        p_q = torch.tensor([[pnow]], dtype=torch.float32, device=device)
        # Neutral constant 1-frame placeholder anchored at demo start
        frame_seq = NEUTRAL_FRAME_8X8.unsqueeze(0).to(device)
        frame_t = torch.tensor([[demo_times[0]]], dtype=torch.float32, device=device)

        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=p_seq,
            proprio_times=p_t,
            query_times=q_t,
            action_prefixes=pref,
            action_targets=dummy_tgt,
            proprio_At_queries=p_q,
            frame_seq=frame_seq,
            frame_times=frame_t,
        )
        chunks, out = predict_opengen_chunks(
            model, batch, delta_s=delay_s, flow_steps=flow_steps, noise_scale=0.0
        )
        pred_chunk = chunks[0, 0]  # [H, 8]

        if use_reflex:
            if reflex_calls_counter is not None:
                reflex_calls_counter[0] += 1
            p_fast = p_q  # [1, 1, 32] strictly causal arrived snapshot!
            planned = pred_chunk[:1].unsqueeze(0)  # [1, 1, 8]
            r_cond = torch.cat((out.action_hidden[:, -1], out.embodiment), dim=-1)
            res, reflex_state_box[0] = model.reflex(p_fast, planned, r_cond, reflex_state_box[0])
            pred_chunk = pred_chunk.clone()
            pred_chunk[:, :3] = pred_chunk[:, :3] + res[0, 0, :3].unsqueeze(0)

        prev_action_box[0] = pred_chunk[0].detach().cpu().tolist()
        dt_ratio = dt_s / SUBSTEP_DT_100HZ
        # Shared causal planar carriage tracking (dx, dy) matches Classical_PI identically!
        dx_nom, dy_nom = shared_planar_step(
            buf, t_decide, float(info.get("speed_scale", 1.0)), dt_s, sub_n
        )
        actions: list[tuple[float, float, float]] = []
        for h in range(sub_n):
            idx = min(h, pred_chunk.shape[0] - 1)
            dz = (float(pred_chunk[idx, 2].item()) / ACT_SCALE_Z) * dt_ratio
            actions.append((dx_nom, dy_nom, dz))
        prev_action_box[0] = [
            (dx_nom / dt_ratio) * 250.0,
            (dy_nom / dt_ratio) * 250.0,
            (actions[-1][2] / dt_ratio) * ACT_SCALE_Z,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
        return actions

    return _decide
