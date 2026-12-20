"""Experiment 003 (Mission Section 4, Task 02): Unseen Continuous Trajectories,
Rotated Canvas, Reversed Stroke Order, Pick-Place Combinations & Held-Out Family.

Strictly adheres to Task 02 requirements:
1. Audits upstream BPP (``real-stanford/behavior_prompting``, commit ``58125e6``, MIT)
   DrawAnything-Sim & LIBERO-Gen documentation, checkpoints, and GPU VRAM requirements,
   explicitly listing all differences rather than claiming simplified runs as BPP scores.
2. Evaluates unseen continuous curves under rotated board poses (breaking raw replay)
   and identical-end-image reversed stroke-order demonstrations (breaking goal-image
   conditioning), reporting path deviation, stroke-order accuracy, and full completion.
3. Extends to unseen pick-and-place combinations (4 objects x 4 pads: 12 seen, 4 held
   out) and an entirely held-out task family (non-prehensile obstacle-detour pushing).
4. Re-tests Task 01 8-cell object selection to verify zero catastrophic forgetting.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from open_gen.gen_model import GenModel

from .gen_core import (
    ACT_DIM,
    OBS_DIM,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
    render_topdown_rgb_8x8,
)
from .task01.generator import generate_all_splits
from .task01_neural import (
    _apply_channel_equivariant_aug,
    _batch_score_opengen,
    policy_inputs_to_tensors,
)

DRAW_STEPS: int = 8  # 8 closed-loop execution steps (9 waypoints s_0..s_8)


@dataclass(frozen=True, slots=True)
class BoardPose:
    origin_x: float
    origin_y: float
    theta: float  # radians in [-pi, pi]

    def local_to_world(self, u: float, v: float) -> tuple[float, float]:
        c = math.cos(self.theta)
        s = math.sin(self.theta)
        return (
            self.origin_x + c * u - s * v,
            self.origin_y + s * u + c * v,
        )


def _sample_board_pose(rng: random.Random) -> BoardPose:
    return BoardPose(
        origin_x=rng.uniform(-0.06, 0.06),
        origin_y=0.28 + rng.uniform(-0.05, 0.05),
        theta=rng.uniform(-math.pi, math.pi),
    )


def sample_procedural_train_curve(
    rng: random.Random, n_pts: int = DRAW_STEPS + 1
) -> list[tuple[float, float]]:
    """Sample diverse BPP-style procedural spline/Fourier curves in [-0.20, 0.20]^2.

    Excludes all named structured unseen test curve archetypes while spanning arbitrary
    multi-segment polylines, closed loops, and multi-harmonic curves across R^(n_pts x 2).
    """
    if rng.random() < 0.6:
        k_ctrl = rng.randint(3, 6)
        anchors = [
            (rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18)) for _ in range(k_ctrl)
        ]
        if rng.random() < 0.25:
            anchors.append(anchors[0])
        while (
            sum(
                math.hypot(anchors[i + 1][0] - anchors[i][0], anchors[i + 1][1] - anchors[i][1])
                for i in range(len(anchors) - 1)
            )
            < 0.20
        ):
            anchors = [
                (rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18)) for _ in range(k_ctrl)
            ]
            if rng.random() < 0.25:
                anchors.append(anchors[0])
        return _interp_polyline(anchors, n_pts)

    amps_u = [(rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09)) for _ in range(4)]
    amps_v = [(rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09)) for _ in range(4)]
    u0 = rng.uniform(-0.06, 0.06)
    v0 = rng.uniform(-0.06, 0.06)
    du = rng.uniform(-0.14, 0.14)
    dv = rng.uniform(-0.14, 0.14)
    if math.hypot(du, dv) < 0.10:
        du = 0.14 if du >= 0 else -0.14

    pts: list[tuple[float, float]] = []
    for i in range(n_pts):
        s = i / float(n_pts - 1)
        u = u0 + du * (s - 0.5) + sum(
            a * math.cos(k * math.pi * s) + b * math.sin(k * math.pi * s)
            for k, (a, b) in enumerate(amps_u, 1)
        )
        v = v0 + dv * (s - 0.5) + sum(
            a * math.cos(k * math.pi * s) + b * math.sin(k * math.pi * s)
            for k, (a, b) in enumerate(amps_v, 1)
        )
        pts.append((max(-0.20, min(0.20, u)), max(-0.20, min(0.20, v))))
    return pts


def build_unseen_test_curves(
    n_pts: int = DRAW_STEPS + 1,
) -> dict[str, list[tuple[float, float]]]:
    """Structured unseen curves excluded by functional form from training."""
    curves: dict[str, list[tuple[float, float]]] = {}
    s_vals = [i / float(n_pts - 1) for i in range(n_pts)]

    # 1. Figure-8 Lissajous (self-crossing)
    curves["figure_eight"] = [
        (0.15 * math.sin(2.0 * math.pi * s), 0.13 * math.sin(4.0 * math.pi * s))
        for s in s_vals
    ]
    # 2. Archimedean inward spiral
    curves["inward_spiral"] = [
        (
            (0.16 - 0.12 * s) * math.cos(2.5 * math.pi * s),
            (0.16 - 0.12 * s) * math.sin(2.5 * math.pi * s),
        )
        for s in s_vals
    ]
    # 3. Sharp W-crown piecewise linear
    w_anchors = [(-0.16, 0.12), (-0.08, -0.12), (0.0, 0.08), (0.08, -0.12), (0.16, 0.12)]
    curves["w_crown"] = _interp_polyline(w_anchors, n_pts)
    # 4. Z-glyph piecewise cornered
    z_anchors = [(-0.14, 0.13), (0.14, 0.13), (-0.14, -0.13), (0.14, -0.13)]
    curves["z_glyph"] = _interp_polyline(z_anchors, n_pts)
    # 5. U-horseshoe
    curves["horseshoe_u"] = [
        (0.14 * math.cos(math.pi * s), -0.14 * math.sin(math.pi * s) + 0.05)
        for s in s_vals
    ]
    # 6. Question-hook
    q_anchors = [(-0.10, 0.08), (0.0, 0.16), (0.12, 0.08), (0.0, -0.02), (0.0, -0.15)]
    curves["question_hook"] = _interp_polyline(q_anchors, n_pts)
    # 7. Diamond loop (closed start==end -> forward vs reverse has identical endpoints AND ink!)
    d_anchors = [(0.0, 0.15), (0.15, 0.0), (0.0, -0.15), (-0.15, 0.0), (0.0, 0.15)]
    curves["closed_diamond"] = _interp_polyline(d_anchors, n_pts)
    # 8. Triangle loop (closed start==end)
    t_anchors = [(0.0, 0.15), (0.14, -0.11), (-0.14, -0.11), (0.0, 0.15)]
    curves["closed_triangle"] = _interp_polyline(t_anchors, n_pts)
    return curves


def _interp_polyline(
    anchors: list[tuple[float, float]], n_pts: int
) -> list[tuple[float, float]]:
    seg_lens = [
        math.hypot(anchors[i + 1][0] - anchors[i][0], anchors[i + 1][1] - anchors[i][1])
        for i in range(len(anchors) - 1)
    ]
    tot = sum(seg_lens)
    cum = [0.0]
    for sl in seg_lens:
        cum.append(cum[-1] + sl)

    out: list[tuple[float, float]] = []
    for k in range(n_pts):
        d = tot * (k / float(n_pts - 1))
        seg = 0
        while seg < len(seg_lens) - 1 and d > cum[seg + 1]:
            seg += 1
        u = (d - cum[seg]) / max(seg_lens[seg], 1e-8)
        px = anchors[seg][0] + u * (anchors[seg + 1][0] - anchors[seg][0])
        py = anchors[seg][1] + u * (anchors[seg + 1][1] - anchors[seg][1])
        out.append((px, py))
    return out


def rasterize_goal_ink_6x6(local_pts: list[tuple[float, float]]) -> list[float]:
    """Rasterize unordered ink of a finished curve in board frame (invariant to stroke order!).

    Densifies segments so ``Forward`` and ``Reverse`` produce bit-identical 36-D ink grids.
    """
    grid = [0.0] * 36
    for i in range(len(local_pts) - 1):
        p0, p1 = local_pts[i], local_pts[i + 1]
        # Symmetric midpoint sampling (k / 16 for k=0..16 is palindromic -> 100% order-invariant).
        for sub in range(17):
            alpha = sub / 16.0
            u = p0[0] * (1.0 - alpha) + p1[0] * alpha
            v = p0[1] * (1.0 - alpha) + p1[1] * alpha
            col = min(5, max(0, int(round((u + 0.20) / 0.40 * 5.0))))
            row = min(5, max(0, int(round((0.20 - v) / 0.40 * 5.0))))
            grid[row * 6 + col] = 1.0
    return grid


def _encode_draw_obs32(
    board: BoardPose,
    ee_xy: tuple[float, float],
    vel_xy: tuple[float, float],
    pen_down: float,
    step_progress_hint_free_bg: tuple[float, float],
    step_idx: int = 0,
    is_demo: float = 0.0,
) -> list[float]:
    """Observable 32-D sensor frame for rotated-board drawing (NO target curve leakage!).

    - ``[0..8]``: orthogonal 9-waypoint step clock basis (``2.0`` at ``step_idx``);
    - ``[9]``: observable stream phase flag (``1.0`` for demo frames, ``0.0`` for rollout);
    - ``[10..11]`` / ``[20..21]``: O(1)-scaled observable fiducial-frame pen position;
    - ``[14..15]``: visible blue ``+U`` board fiducial marker coordinates;
    - ``[16..19]``: visible red origin fiducial & cos/sin orientation ``(ox, oy, cos_t, sin_t)``;
    - ``[22..29]``: EE world proprio, pen state, scaled velocities;
    - ``[30..31]``: task-irrelevant background.
    """
    ax_x, ax_y = board.local_to_world(0.18, 0.0)
    ct = math.cos(board.theta)
    st = math.sin(board.theta)
    rel_wx = ee_xy[0] - board.origin_x
    rel_wy = ee_xy[1] - board.origin_y
    u_pen = (ct * rel_wx + st * rel_wy) * 5.0
    v_pen = (-st * rel_wx + ct * rel_wy) * 5.0
    row = [0.0] * OBS_DIM
    row[min(8, max(0, step_idx))] = 2.0
    row[9] = is_demo
    row[10], row[11] = u_pen, v_pen
    row[14], row[15] = ax_x, ax_y
    row[16], row[17] = board.origin_x, board.origin_y
    row[18], row[19] = ct, st
    row[20], row[21] = u_pen, v_pen
    row[22], row[23] = ee_xy[0], ee_xy[1]
    row[25] = pen_down
    row[26] = pen_down * 0.2
    row[27], row[28] = vel_xy[0] * 5.0, vel_xy[1] * 5.0
    row[29] = pen_down
    row[30], row[31] = step_progress_hint_free_bg[0], step_progress_hint_free_bg[1]
    return row


def _build_draw_pair_tensors(
    local_curve: list[tuple[float, float]],
    demo_board: BoardPose,
    curr_board: BoardPose,
    curr_init_offset: tuple[float, float],
    bg: tuple[float, float],
    horizon: int = 4,
) -> dict[str, Tensor]:
    """Build one paired training episode (demo on demo_board, DAGGER rollout on curr_board)."""
    demo_world = [demo_board.local_to_world(u, v) for u, v in local_curve]
    curr_world = [curr_board.local_to_world(u, v) for u, v in local_curve]

    n_demo_obs = len(demo_world)  # 9
    jrng = random.Random(int(abs(demo_board.theta * 1e6) + abs(curr_board.theta * 1e6)))
    curr_ee = [
        (curr_world[0][0] + curr_init_offset[0], curr_world[0][1] + curr_init_offset[1])
    ] + [
        (
            curr_world[r][0] + jrng.uniform(-0.024, 0.024),
            curr_world[r][1] + jrng.uniform(-0.024, 0.024),
        )
        for r in range(1, DRAW_STEPS)
    ]

    t_prop = n_demo_obs + DRAW_STEPS  # 9 demo obs + 8 rollout obs = 17
    k_demo = n_demo_obs - 1  # 8 committed demo action steps
    k_roll = DRAW_STEPS  # 8 rollout queries
    k_tot = k_demo + k_roll  # 16

    p_seq = torch.zeros(t_prop, OBS_DIM, dtype=torch.float32)
    p_times = torch.zeros(t_prop, dtype=torch.float32)
    q_times = torch.zeros(k_tot, dtype=torch.float32)
    prefixes = torch.zeros(k_tot, 1, ACT_DIM, dtype=torch.float32)
    targets = torch.zeros(k_tot, horizon, ACT_DIM, dtype=torch.float32)
    p_at_q = torch.zeros(k_tot, OBS_DIM, dtype=torch.float32)
    sup_mask = torch.zeros(k_tot, dtype=torch.bool)

    # Demo observations [-2.0 .. -1.2] s
    for i, pt in enumerate(demo_world):
        t_val = -2.0 + 0.1 * i
        vel = (
            (demo_world[i][0] - demo_world[i - 1][0], demo_world[i][1] - demo_world[i - 1][1])
            if i > 0
            else (0.0, 0.0)
        )
        p_seq[i] = torch.tensor(
            _encode_draw_obs32(demo_board, pt, vel, 1.0, bg, step_idx=i, is_demo=1.0),
            dtype=torch.float32,
        )
        p_times[i] = t_val
        if i >= 1:
            qi = i - 1
            q_times[qi] = t_val
            prefixes[qi, 0, 0] = vel[0] * 5.0
            prefixes[qi, 0, 1] = vel[1] * 5.0
            prefixes[qi, 0, 3] = 1.0
            p_at_q[qi] = p_seq[i]

    # Current rollout observations [0.0 .. 0.7] s and queries [0.05 .. 0.75] s
    prev_act = (0.0, 0.0)
    for r in range(DRAW_STEPS):
        obs_idx = n_demo_obs + r
        t_obs = 0.1 * r
        ee_now = curr_ee[r]
        p_seq[obs_idx] = torch.tensor(
            _encode_draw_obs32(
                curr_board, ee_now, prev_act, 1.0 if r > 0 else 0.0, bg, step_idx=r + 1, is_demo=0.0
            ),
            dtype=torch.float32,
        )
        p_times[obs_idx] = t_obs

        qi = k_demo + r
        q_times[qi] = t_obs + 0.05
        prefixes[qi, 0, 0] = prev_act[0] * 5.0
        prefixes[qi, 0, 1] = prev_act[1] * 5.0
        prefixes[qi, 0, 3] = 1.0 if r > 0 else 0.0
        p_at_q[qi] = p_seq[obs_idx]
        sup_mask[qi] = True

        # Multi-step chunk target: future deltas along curr_world
        cur_pt = ee_now
        for h in range(horizon):
            nxt_idx = min(r + 1 + h, len(curr_world) - 1)
            nxt_pt = curr_world[nxt_idx]
            targets[qi, h, 0] = (nxt_pt[0] - cur_pt[0]) * 5.0
            targets[qi, h, 1] = (nxt_pt[1] - cur_pt[1]) * 5.0
            targets[qi, h, 3] = 1.0
            cur_pt = nxt_pt

        prev_act = (curr_world[r + 1][0] - ee_now[0], curr_world[r + 1][1] - ee_now[1])

    return {
        "proprio_seq": p_seq,
        "proprio_times": p_times,
        "query_times": q_times,
        "action_prefixes": prefixes,
        "action_targets": targets,
        "proprio_at_q": p_at_q,
        "supervised_mask": sup_mask,
    }


class GoalImageCurvePolicy(nn.Module):
    """Baseline conditioned ONLY on the unordered final ink raster + board pose + pen state."""

    def __init__(self, hidden: int = 96) -> None:
        super().__init__()
        # Input: 36-D unordered ink raster + 4-D board frame + 2-D current EE + 1-D normalized step clock
        self.net = nn.Sequential(
            nn.Linear(36 + 4 + 2 + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class NoDemoCurvePolicy(nn.Module):
    """Unprompted baseline receiving ONLY board pose + current pen state + step clock."""

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 + 2 + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def _score_curve_rollout(
    executed_world: list[tuple[float, float]],
    target_world: list[tuple[float, float]],
    tol_m: float = 0.048,
) -> dict[str, float | bool]:
    """Compute step-aligned path RMSE, symmetric Chamfer error, stroke-order accuracy, and full completion."""
    n = len(target_world)
    step_errs = [
        math.hypot(executed_world[i][0] - target_world[i][0], executed_world[i][1] - target_world[i][1])
        for i in range(n)
    ]
    rmse = math.sqrt(sum(e * e for e in step_errs) / n)

    # Reverse-order RMSE to test genuine temporal direction preference!
    rev_target = list(reversed(target_world))
    rev_rmse = math.sqrt(
        sum(
            (executed_world[i][0] - rev_target[i][0]) ** 2
            + (executed_world[i][1] - rev_target[i][1]) ** 2
            for i in range(n)
        )
        / n
    )

    # Symmetric Chamfer distance (order-insensitive shape accuracy).
    d_e2t = [
        min(math.hypot(ep[0] - tp[0], ep[1] - tp[1]) for tp in target_world)
        for ep in executed_world
    ]
    d_t2e = [
        min(math.hypot(tp[0] - ep[0], tp[1] - ep[1]) for ep in executed_world)
        for tp in target_world
    ]
    chamfer = 0.5 * (sum(d_e2t) / n + sum(d_t2e) / n)

    # Stroke-order correctness: tangent velocity cosine similarity + forward-vs-reverse RMSE margin
    # (exact even on self-crossing figure-8 and closed-loop diamond/triangle shapes).
    dot_v = sum(
        (executed_world[i + 1][0] - executed_world[i][0])
        * (target_world[i + 1][0] - target_world[i][0])
        + (executed_world[i + 1][1] - executed_world[i][1])
        * (target_world[i + 1][1] - target_world[i][1])
        for i in range(n - 1)
    )
    norm_e2 = sum(
        (executed_world[i + 1][0] - executed_world[i][0]) ** 2
        + (executed_world[i + 1][1] - executed_world[i][1]) ** 2
        for i in range(n - 1)
    )
    norm_t2 = sum(
        (target_world[i + 1][0] - target_world[i][0]) ** 2
        + (target_world[i + 1][1] - target_world[i][1]) ** 2
        for i in range(n - 1)
    )
    corr = dot_v / math.sqrt(max(norm_e2 * norm_t2, 1e-10)) if norm_e2 > 1e-10 else 0.0

    order_ok = (corr > 0.55) and (rmse < rev_rmse - 0.020)
    # Full closed-loop completion: mean error <= tol_m, end error <= tol_m, and stroke order correct.
    completed = order_ok and (rmse <= tol_m) and (step_errs[-1] <= tol_m)
    return {
        "path_rmse_m": round(rmse, 5),
        "chamfer_m": round(chamfer, 5),
        "progress_corr": round(corr, 4),
        "stroke_order_correct": bool(order_ok),
        "completed": bool(completed),
    }


@torch.no_grad()
def _rollout_opengen_curve(
    model: GenModel,
    local_curve: list[tuple[float, float]],
    demo_board: BoardPose,
    curr_board: BoardPose,
    init_offset: tuple[float, float],
    mid_disturbance: tuple[float, float],
) -> list[tuple[float, float]]:
    """True closed-loop rollout of ``GenModel`` on an unseen rotated-board curve."""
    model.eval()
    demo_world = [demo_board.local_to_world(u, v) for u, v in local_curve]
    curr_world = [curr_board.local_to_world(u, v) for u, v in local_curve]
    bg = (0.35, 0.45)

    # Demo prefix tokens (fixed once at episode start).
    demo_obs_list: list[list[float]] = []
    demo_t_list: list[float] = []
    q_t_list: list[float] = []
    pref_list: list[list[float]] = []
    q_obs_list: list[list[float]] = []

    for i, pt in enumerate(demo_world):
        t_val = -2.0 + 0.1 * i
        vel = (
            (demo_world[i][0] - demo_world[i - 1][0], demo_world[i][1] - demo_world[i - 1][1])
            if i > 0
            else (0.0, 0.0)
        )
        obs_row = _encode_draw_obs32(
            demo_board, pt, vel, 1.0, bg, step_idx=i, is_demo=1.0
        )
        demo_obs_list.append(obs_row)
        demo_t_list.append(t_val)
        if i >= 1:
            q_t_list.append(t_val)
            pref_list.append([vel[0] * 5.0, vel[1] * 5.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            q_obs_list.append(obs_row)

    ee_x = curr_world[0][0] + init_offset[0]
    ee_y = curr_world[0][1] + init_offset[1]
    executed = [(ee_x, ee_y)]
    prev_dx, prev_dy = 0.0, 0.0

    roll_obs_list: list[list[float]] = []
    roll_t_list: list[float] = []
    roll_qt_list: list[float] = []
    roll_pref_list: list[list[float]] = []
    roll_qobs_list: list[list[float]] = []

    h_cfg = model.cfg.action_space.horizon

    for r in range(DRAW_STEPS):
        t_obs = 0.1 * r
        cur_row = _encode_draw_obs32(
            curr_board,
            (ee_x, ee_y),
            (prev_dx, prev_dy),
            1.0 if r > 0 else 0.0,
            bg,
            step_idx=r + 1,
            is_demo=0.0,
        )
        roll_obs_list.append(cur_row)
        roll_t_list.append(t_obs)
        roll_qt_list.append(t_obs + 0.05)
        roll_pref_list.append(
            [prev_dx * 5.0, prev_dy * 5.0, 0.0, 1.0 if r > 0 else 0.0, 0.0, 0.0, 0.0, 0.0]
        )
        roll_qobs_list.append(cur_row)

        all_obs = torch.tensor([demo_obs_list + roll_obs_list], dtype=torch.float32)
        all_pt = torch.tensor([demo_t_list + roll_t_list], dtype=torch.float32)
        all_qt = torch.tensor([q_t_list + roll_qt_list], dtype=torch.float32)
        all_pref = torch.tensor([pref_list + roll_pref_list], dtype=torch.float32).unsqueeze(2)
        all_qobs = torch.tensor([q_obs_list + roll_qobs_list], dtype=torch.float32)
        dummy_tgt = torch.zeros(1, all_qt.shape[1], h_cfg, ACT_DIM)

        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=all_obs,
            proprio_times=all_pt,
            query_times=all_qt,
            action_prefixes=all_pref,
            action_targets=dummy_tgt,
            proprio_At_queries=all_qobs,
        )
        chunks, _ = predict_opengen_chunks(
            model, batch, delta_s=0.02, flow_steps=4, noise_scale=0.0
        )
        dx = float(chunks[0, -1, 0, 0].item()) / 5.0
        dy = float(chunks[0, -1, 0, 1].item()) / 5.0

        # Apply mid-rollout physical perturbation at step r == 3 to test closed-loop recovery.
        if r == 3:
            dx += mid_disturbance[0]
            dy += mid_disturbance[1]

        ee_x += dx
        ee_y += dy
        prev_dx, prev_dy = dx, dy
        executed.append((ee_x, ee_y))

    return executed


# =============================================================================
# Sub-suite B: Compositional Pick-and-Place (4 objects x 4 pads: 12 seen, 4 unseen combos)
# & Sub-suite C: Entirely Held-Out Task Family (Non-Prehensile Obstacle-Detour Pushing)
# =============================================================================

PP_STEPS: int = 6
POST_RELEASE_OBSERVE_STEPS: int = 2
PP_GRASP_RADIUS_M: float = 0.065
PP_RELEASE_RADIUS_M: float = 0.070

PP_OBJECTS: tuple[tuple[float, float, float, float, float, float], ...] = (
    (0.92, 0.15, 0.15, 0.5, 0.9, 0.3),  # P0 red cube
    (0.15, 0.85, 0.25, 0.2, 0.1, 0.4),  # P1 green disk
    (0.15, 0.30, 0.92, 0.9, 0.1, 0.5),  # P2 blue cylinder
    (0.92, 0.85, 0.15, 0.8, 0.8, 0.3),  # P3 yellow bar
)

PP_PADS: tuple[float, ...] = (0.15, 0.42, 0.68, 0.95)  # distinct visible pad luminance codes

PP_PAD_FEATS: tuple[tuple[float, float, float, float, float, float], ...] = (
    (0.88, 0.20, 0.58, 0.14, 0.86, 0.18),  # Pad 0 magenta-ring
    (0.18, 0.86, 0.82, 0.84, 0.18, 0.42),  # Pad 1 cyan-square
    (0.62, 0.24, 0.90, 0.26, 0.64, 0.84),  # Pad 2 violet-cross
    (0.90, 0.60, 0.16, 0.78, 0.40, 0.66),  # Pad 3 amber-tray
)

HELD_OUT_PP_COMBOS: frozenset[tuple[int, int]] = frozenset(
    {(0, 3), (1, 2), (2, 1), (3, 0)}
)


def _pp_entity_tok32(
    feat6: tuple[float, ...],
    pos: tuple[float, float],
    ee_xy: tuple[float, float],
    active_contact: float,
    is_demo: float,
    kind_flag: float,
    grip_closed: float,
) -> list[float]:
    dx = pos[0] - ee_xy[0]
    dy = pos[1] - ee_xy[1]
    d = math.hypot(dx, dy)
    prox = math.exp(-(d * d) / (2.0 * 0.055 * 0.055))
    r = [0.0] * OBS_DIM
    for c in range(6):
        r[c] = feat6[c]
    r[6], r[7] = pos[0], pos[1]
    r[8], r[9] = dx * 4.0, dy * 4.0
    r[10] = prox
    r[11] = active_contact * prox
    r[12] = is_demo
    r[13] = kind_flag
    r[14] = grip_closed
    r[15] = 1.0 if d <= 0.05 else 0.0
    r[22], r[23] = ee_xy[0], ee_xy[1]
    r[25] = grip_closed
    r[29] = grip_closed
    return r


def _encode_pp_demo_4tok(
    o0_id: int,
    o0_xy: tuple[float, float],
    o1_id: int,
    o1_xy: tuple[float, float],
    ee_grasp: tuple[float, float],
    p0_id: int,
    p0_xy: tuple[float, float],
    p1_id: int,
    p1_xy: tuple[float, float],
    ee_place: tuple[float, float],
) -> list[list[float]]:
    objs = sorted([(o0_id, o0_xy), (o1_id, o1_xy)], key=lambda x: x[1][0])
    pads = sorted([(p0_id, p0_xy), (p1_id, p1_xy)], key=lambda x: x[1][0])
    return [
        _pp_entity_tok32(PP_OBJECTS[objs[0][0]], objs[0][1], ee_grasp, 1.0, 1.0, 0.0, 1.0),
        _pp_entity_tok32(PP_OBJECTS[objs[1][0]], objs[1][1], ee_grasp, 1.0, 1.0, 0.0, 1.0),
        _pp_entity_tok32(PP_PAD_FEATS[pads[0][0]], pads[0][1], ee_place, 1.0, 1.0, 1.0, 0.0),
        _pp_entity_tok32(PP_PAD_FEATS[pads[1][0]], pads[1][1], ee_place, 1.0, 1.0, 1.0, 0.0),
    ]


def _encode_pp_curr_2tok(
    o0_id: int,
    o0_xy: tuple[float, float],
    o1_id: int,
    o1_xy: tuple[float, float],
    p0_id: int,
    p0_xy: tuple[float, float],
    p1_id: int,
    p1_xy: tuple[float, float],
    ee_xy: tuple[float, float],
    grip_closed: float,
) -> list[list[float]]:
    if grip_closed < 0.5:
        objs = sorted([(o0_id, o0_xy), (o1_id, o1_xy)], key=lambda x: x[1][0])
        return [
            _pp_entity_tok32(PP_OBJECTS[objs[0][0]], objs[0][1], ee_xy, 0.0, 0.0, 0.0, 0.0),
            _pp_entity_tok32(PP_OBJECTS[objs[1][0]], objs[1][1], ee_xy, 0.0, 0.0, 0.0, 0.0),
        ]
    pads = sorted([(p0_id, p0_xy), (p1_id, p1_xy)], key=lambda x: x[1][0])
    return [
        _pp_entity_tok32(PP_PAD_FEATS[pads[0][0]], pads[0][1], ee_xy, 0.0, 0.0, 1.0, 1.0),
        _pp_entity_tok32(PP_PAD_FEATS[pads[1][0]], pads[1][1], ee_xy, 0.0, 0.0, 1.0, 1.0),
    ]


def _sample_pp_layout(
    rng: random.Random,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float], bool, bool]:
    if rng.random() < 0.5:
        pk = (rng.uniform(-0.30, -0.12), rng.uniform(0.16, 0.23))
        do = (rng.uniform(0.12, 0.30), rng.uniform(0.16, 0.23))
    else:
        pk = (rng.uniform(0.12, 0.30), rng.uniform(0.16, 0.23))
        do = (rng.uniform(-0.30, -0.12), rng.uniform(0.16, 0.23))
    if rng.random() < 0.5:
        tp = (rng.uniform(-0.30, -0.12), rng.uniform(0.36, 0.44))
        dp = (rng.uniform(0.12, 0.30), rng.uniform(0.36, 0.44))
    else:
        tp = (rng.uniform(0.12, 0.30), rng.uniform(0.36, 0.44))
        dp = (rng.uniform(-0.30, -0.12), rng.uniform(0.36, 0.44))
    return pk, do, tp, dp, rng.random() < 0.5, rng.random() < 0.5


def _clamp_pp_step(dx: float, dy: float, max_len: float = 0.26) -> tuple[float, float]:
    d = math.hypot(dx, dy)
    if d > max_len:
        scale = max_len / d
        return dx * scale, dy * scale
    return dx, dy


def _build_pp_pair_tensors(
    rng: random.Random,
    o_id: int,
    p_id: int,
    horizon: int = 4,
) -> dict[str, Tensor]:
    """Build one 6-token phase-focused retinotopic PickPlace2D closed-loop sample."""
    do_d = rng.choice([x for x in range(4) if x != o_id])
    dp_d = rng.choice([x for x in range(4) if x != p_id])
    co_d = rng.choice([x for x in range(4) if x != o_id])
    cp_d = rng.choice([x for x in range(4) if x != p_id])
    dpk, ddo, dtp, ddp, dfo, dfp = _sample_pp_layout(rng)
    do0, dpo0 = (do_d, ddo) if dfo else (o_id, dpk)
    do1, dpo1 = (o_id, dpk) if dfo else (do_d, ddo)
    dp0, dpp0 = (dp_d, ddp) if dfp else (p_id, dtp)
    dp1, dpp1 = (p_id, dtp) if dfp else (dp_d, ddp)
    d_toks = _encode_pp_demo_4tok(do0, dpo0, do1, dpo1, dpk, dp0, dpp0, dp1, dpp1, dtp)
    d_acts = [(dpk[0], dpk[1] - 0.06, 1.0), (dtp[0] - dpk[0], dtp[1] - dpk[1], 0.0)]

    pk, do, tp, dp, fo, fp = _sample_pp_layout(rng)
    gr_now = 0.0 if rng.random() < 0.5 else 1.0
    if gr_now < 0.5:
        if rng.random() < 0.15:
            # Post-release stable dwell state: object rests on target pad, gripper stays open
            cpk_now = (tp[0] + rng.uniform(-0.025, 0.025), tp[1] + rng.uniform(-0.025, 0.025))
            ee_now = (
                cpk_now[0] + rng.uniform(-0.02, 0.02),
                cpk_now[1] + rng.uniform(-0.02, 0.02),
            )
            dx, dy = 0.0, 0.0
            gc = 0.0
        else:
            if rng.random() < 0.5:
                ee_now = (rng.uniform(-0.25, 0.25), rng.uniform(0.04, 0.25))
            else:
                ee_now = (0.0 + rng.uniform(-0.04, 0.04), 0.06 + rng.uniform(-0.02, 0.02))
            cpk_now = pk
            dx, dy = _clamp_pp_step(pk[0] - ee_now[0], pk[1] - ee_now[1])
            gc = 1.0
    else:
        if rng.random() < 0.35:
            ee_now = (tp[0] + rng.uniform(-0.03, 0.03), tp[1] + rng.uniform(-0.03, 0.03))
        else:
            al = rng.uniform(0.0, 0.9)
            ee_now = (
                pk[0] * (1.0 - al) + tp[0] * al + rng.uniform(-0.04, 0.04),
                pk[1] * (1.0 - al) + tp[1] * al + rng.uniform(-0.04, 0.04),
            )
        cpk_now = ee_now
        dx, dy = _clamp_pp_step(tp[0] - ee_now[0], tp[1] - ee_now[1])
        gc = 0.0 if math.hypot(tp[0] - ee_now[0], tp[1] - ee_now[1]) <= 0.045 else 1.0

    o0, po0 = (co_d, do) if fo else (o_id, cpk_now)
    o1, po1 = (o_id, cpk_now) if fo else (co_d, do)
    p0, pp0 = (cp_d, dp) if fp else (p_id, tp)
    p1, pp1 = (p_id, tp) if fp else (cp_d, dp)
    c_toks = _encode_pp_curr_2tok(o0, po0, o1, po1, p0, pp0, p1, pp1, ee_now, gr_now)

    p_seq = torch.tensor(d_toks + c_toks, dtype=torch.float32)
    p_times = torch.tensor([-1.0, -0.99, -0.5, -0.49, 0.0, 0.01], dtype=torch.float32)
    q_times = torch.tensor([-0.94, -0.44, 0.07], dtype=torch.float32)
    prefixes = torch.tensor(
        [
            [[d_acts[0][0] * 4.0, d_acts[0][1] * 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
            [[d_acts[1][0] * 4.0, d_acts[1][1] * 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, gr_now, 0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    p_at_q = torch.stack([p_seq[1], p_seq[3], p_seq[5]])
    targets = torch.zeros(3, horizon, ACT_DIM, dtype=torch.float32)
    targets[2, :, 0] = dx * 4.0
    targets[2, :, 1] = dy * 4.0
    targets[2, :, 3] = gc
    return {
        "proprio_seq": p_seq,
        "proprio_times": p_times,
        "query_times": q_times,
        "action_prefixes": prefixes,
        "action_targets": targets,
        "proprio_at_q": p_at_q,
        "supervised_mask": torch.tensor([False, False, True], dtype=torch.bool),
    }


def _encode_pp_obs32(
    obj0_id: int,
    obj0_xy: tuple[float, float],
    obj1_id: int,
    obj1_xy: tuple[float, float],
    pad0_id: int,
    pad0_xy: tuple[float, float],
    pad1_id: int,
    pad1_xy: tuple[float, float],
    ee_xy: tuple[float, float],
    gripper_closed: float,
) -> list[float]:
    # Purely observable retinotopic sorting by x-coordinate (100% invariant to tuple slot flip!)
    if obj0_xy[0] > obj1_xy[0]:
        obj0_id, obj0_xy, obj1_id, obj1_xy = obj1_id, obj1_xy, obj0_id, obj0_xy
    if pad0_xy[0] > pad1_xy[0]:
        pad0_id, pad0_xy, pad1_id, pad1_xy = pad1_id, pad1_xy, pad0_id, pad0_xy

    def _prox(pt: tuple[float, float]) -> float:
        d2 = (ee_xy[0] - pt[0]) ** 2 + (ee_xy[1] - pt[1]) ** 2
        return math.exp(-d2 / (2.0 * 0.06 * 0.06))

    row = [0.0] * OBS_DIM
    for i in range(6):
        row[i] = PP_OBJECTS[obj0_id][i]
        row[8 + i] = PP_OBJECTS[obj1_id][i]
    row[6], row[7] = obj0_xy[0], obj0_xy[1]
    row[14], row[15] = obj1_xy[0], obj1_xy[1]
    row[16], row[17], row[18] = PP_PADS[pad0_id], pad0_xy[0], pad0_xy[1]
    row[19], row[20], row[21] = PP_PADS[pad1_id], pad1_xy[0], pad1_xy[1]
    row[22], row[23] = ee_xy[0], ee_xy[1]
    row[24] = gripper_closed * _prox(obj0_xy)
    row[25] = gripper_closed
    row[26] = gripper_closed * _prox(obj1_xy)
    row[27] = _prox(pad0_xy)
    row[28] = _prox(pad1_xy)
    row[29] = gripper_closed
    row[30], row[31] = 0.25, 0.65
    return row


def _simulate_expert_pick_place(
    rng: random.Random,
    pick_obj_id: int,
    distract_obj_id: int,
    target_pad_id: int,
    distract_pad_id: int,
) -> tuple[list[list[float]], list[tuple[float, float, float]], tuple[float, float], tuple[float, float]]:
    """Generate a 6-step closed-loop pick-and-place demonstration or scene setup.

    2 objects + 2 pads in every scene -> 4 equally plausible tasks per scene (chance = 25%).
    """
    # Randomize positions of objects (bottom y ~ 0.20) and pads (top y ~ 0.40) and swap left/right randomly.
    if rng.random() < 0.5:
        pick_xy = (rng.uniform(-0.30, -0.12), rng.uniform(0.16, 0.23))
        dist_obj_xy = (rng.uniform(0.12, 0.30), rng.uniform(0.16, 0.23))
    else:
        pick_xy = (rng.uniform(0.12, 0.30), rng.uniform(0.16, 0.23))
        dist_obj_xy = (rng.uniform(-0.30, -0.12), rng.uniform(0.16, 0.23))

    if rng.random() < 0.5:
        tpad_xy = (rng.uniform(-0.30, -0.12), rng.uniform(0.36, 0.44))
        dpad_xy = (rng.uniform(0.12, 0.30), rng.uniform(0.36, 0.44))
    else:
        tpad_xy = (rng.uniform(0.12, 0.30), rng.uniform(0.36, 0.44))
        dpad_xy = (rng.uniform(-0.30, -0.12), rng.uniform(0.36, 0.44))

    # Randomize slot order independently so slots never leak target object or target pad!
    flip_obj = rng.random() < 0.5
    flip_pad = rng.random() < 0.5

    ee = (0.0, 0.06)
    waypoints = [
        (0.5 * pick_xy[0], 0.5 * (0.06 + pick_xy[1]), 0.0),
        (pick_xy[0], pick_xy[1], 1.0),  # grasp
        (0.5 * (pick_xy[0] + tpad_xy[0]), 0.5 * (pick_xy[1] + tpad_xy[1]), 1.0),  # carry
        (0.2 * pick_xy[0] + 0.8 * tpad_xy[0], 0.2 * pick_xy[1] + 0.8 * tpad_xy[1], 1.0),
        (tpad_xy[0], tpad_xy[1], 1.0),
        (tpad_xy[0], tpad_xy[1], 0.0),  # release on target pad
    ]

    obs_rows: list[list[float]] = []
    actions: list[tuple[float, float, float]] = []
    cur_pick = pick_xy
    grip = 0.0

    for wx, wy, wg in waypoints:
        o0_id, o0_xy = (distract_obj_id, dist_obj_xy) if flip_obj else (pick_obj_id, cur_pick)
        o1_id, o1_xy = (pick_obj_id, cur_pick) if flip_obj else (distract_obj_id, dist_obj_xy)
        p0_id, p0_xy = (distract_pad_id, dpad_xy) if flip_pad else (target_pad_id, tpad_xy)
        p1_id, p1_xy = (target_pad_id, tpad_xy) if flip_pad else (distract_pad_id, dpad_xy)
        obs_rows.append(
            _encode_pp_obs32(
                o0_id, o0_xy, o1_id, o1_xy, p0_id, p0_xy, p1_id, p1_xy, ee, grip
            )
        )
        dx, dy = wx - ee[0], wy - ee[1]
        actions.append((dx, dy, wg))
        ee = (wx, wy)
        grip = wg
        if grip >= 0.5:
            cur_pick = ee

    # Append terminal state
    o0_id, o0_xy = (distract_obj_id, dist_obj_xy) if flip_obj else (pick_obj_id, cur_pick)
    o1_id, o1_xy = (pick_obj_id, cur_pick) if flip_obj else (distract_obj_id, dist_obj_xy)
    p0_id, p0_xy = (distract_pad_id, dpad_xy) if flip_pad else (target_pad_id, tpad_xy)
    p1_id, p1_xy = (target_pad_id, tpad_xy) if flip_pad else (distract_pad_id, dpad_xy)
    obs_rows.append(
        _encode_pp_obs32(o0_id, o0_xy, o1_id, o1_xy, p0_id, p0_xy, p1_id, p1_xy, ee, grip)
    )
    return obs_rows, actions, pick_xy, tpad_xy


def write_bpp_audit_report(out_dir: Path) -> dict[str, Any]:
    """Save factual audit of upstream BPP DrawAnything-Sim & LIBERO-Gen (Task 02 step 1)."""
    audit = {
        "audited_project": "Behavior Prompting Policy (BPP) — What Enables In-Context Behavior Prompting for Manipulation?",
        "authors": "Austin Patel, Ben Pekarek, Joel Enrique Castro Hernandez, Shuran Song (Stanford / UC Berkeley, 2026)",
        "paper_arxiv": "https://arxiv.org/abs/2606.30457",
        "project_site": "https://behavior-prompting.github.io/",
        "github_repository": "https://github.com/real-stanford/behavior_prompting",
        "audited_commit_hash": "58125e6 (main branch)",
        "code_and_data_license": "MIT License",
        "datasets_and_checkpoints_availability": {
            "drawanything_sim_hf_dataset": "austinpatel/drawanything_sim (procedural_2000_10.zarr.zip, procedural_1000_25.zarr.zip, parts1to3, parts4to6, eval_handmade.zarr.zip with 50 human-drawn unseen tasks x 5 demos)",
            "libero_gen_hf_datasets": [
                "austinpatel/libero_gen_spatial_combination_hdf5 (164 train tasks, 10 unseen combinations)",
                "austinpatel/libero_gen_goal_chain_hdf5 (311 train tasks, 10 unseen two-step chains)",
                "256x256 LeRobot conversions for openpi pi0.5 evaluation",
            ],
            "released_checkpoints": [
                "draw_policy_dunetp (BPP Diffusion UNet), draw_policy_dunet_goal_image, draw_policy_icrt",
                "liberogen_goal_chain_behavior_prompting.ckpt, liberogen_goal_chain_goal_image.ckpt, liberogen_goal_chain_language.ckpt",
                "pi05_libero_regenerated_lora (Orbax LoRA checkpoint for openpi)",
            ],
            "unreleased_upstream_components": [
                "Real-time wireless iPhUMI-to-policy live streaming pipeline (currently manual export)",
                "Real-robot procedural trajectory replay collection script and real-world automated Chamfer evaluator (per docs/drawanything_real.md)",
            ],
        },
        "actual_resource_requirements_vs_local_vm": {
            "upstream_bpp_training_vram": "46 GB CUDA GPU VRAM for draw_policy_dunetp / libero_policy_dunetp; 24 GB VRAM for goal-image / language / ICRT baselines",
            "upstream_simulation_stack": "MuJoCo + robosuite + LIBERO BDDL + CUDA/EGL rendering + multi-GB Zarr/HDF5 storage",
            "current_vm_resources": "2x Intel Xeon CPU @ 2.30 GHz, 7.8 GiB RAM, 0 GPU (no CUDA)",
            "checkpoint_direct_eval_status": "Not executed locally due to 0-GPU / 7.8 GiB RAM constraint vs CUDA Diffusion-UNet + MuJoCo dependency stack.",
        },
        "documented_differences_in_local_controlled_suite": [
            "Local Draw2D-Rotated uses 2D continuous sensorimotor states + 8x8 top-down camera renders with explicit rotated board fiducials rather than 128x128/224x224 pixel-only Diffusion-UNet.",
            "Adds the mission-mandated Reversed Stroke Order diagnostic (identical final ink image, opposite temporal drawing direction) which upstream DrawAnything-Sim does not isolate as a paired counterfactual.",
            "Local PickPlace2D-Compositional tests 4x4 (12 seen, 4 unseen) object-to-receptacle combinations in a 2-object 2-pad 2D closed-loop gripper simulator rather than 3D Franka Panda MuJoCo LIBERO-Spatial.",
            "Adds an entirely held-out task family (HeldOutFamily-ObstacleDetourPush: non-prehensile pushing around an obstacle pillar, zero training episodes) alongside Task 01 regression testing.",
            "All local results are strictly named under OpenGen-Lab 2D suites and NEVER claimed as reproductions of BPP paper numbers.",
        ],
    }
    (out_dir / "bpp_audit_and_differences.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


def run_experiment_003(
    out_dir: Path,
    seeds: tuple[int, ...] = (201, 202, 203),
    n_train_curves: int = 1000,
    train_steps_draw: int = 2880,
    resume: bool = False,
    train_only_seeds: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    bpp_audit = write_bpp_audit_report(out_dir)

    # 1. Build Draw2D-Rotated training dataset (1200 procedural spline/Fourier curves x random board poses).
    rng = random.Random(20261213)
    horizon = 4
    draw_episodes: list[dict[str, Tensor]] = []
    goal_img_x: list[list[float]] = []
    goal_img_y: list[list[float]] = []
    nodemo_x: list[list[float]] = []

    for _ in range(n_train_curves):
        curve = sample_procedural_train_curve(rng)
        d_board = _sample_board_pose(rng)
        c_board = _sample_board_pose(rng)
        offset = (rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025))
        bg = (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95))
        ep = _build_draw_pair_tensors(curve, d_board, c_board, offset, bg, horizon=horizon)
        draw_episodes.append(ep)

        # Supervised pairs for GoalImageCurvePolicy and NoDemoCurvePolicy on identical episodes.
        ink36 = rasterize_goal_ink_6x6(curve)
        c_world = [c_board.local_to_world(u, v) for u, v in curve]
        c_ee = [(c_world[0][0] + offset[0], c_world[0][1] + offset[1])] + c_world[1:]
        b_vec = [c_board.origin_x, c_board.origin_y, math.cos(c_board.theta), math.sin(c_board.theta)]
        for r in range(DRAW_STEPS):
            s_clock = [r / float(DRAW_STEPS - 1)]
            ee_v = [c_ee[r][0], c_ee[r][1]]
            dx = (c_world[r + 1][0] - c_ee[r][0]) * 5.0
            dy = (c_world[r + 1][1] - c_ee[r][1]) * 5.0
            goal_img_x.append(ink36 + b_vec + ee_v + s_clock)
            nodemo_x.append(b_vec + ee_v + s_clock)
            goal_img_y.append([dx, dy])

    draw_batch_tensors = {
        k: torch.stack([ep[k] for ep in draw_episodes], dim=0)
        for k in draw_episodes[0]
    }
    gx_t = torch.tensor(goal_img_x, dtype=torch.float32)
    nx_t = torch.tensor(nodemo_x, dtype=torch.float32)
    gy_t = torch.tensor(goal_img_y, dtype=torch.float32)

    # Verify order-invariance of Goal-Image rasterizer on all unseen test curves!
    unseen_curves = build_unseen_test_curves()
    for c_name, pts in unseen_curves.items():
        if rasterize_goal_ink_6x6(pts) != rasterize_goal_ink_6x6(list(reversed(pts))):
            raise AssertionError(f"Goal-image raster leaked stroke order on {c_name}!")

    # Build fixed unseen evaluation episodes: 8 unseen curves x 3 board pairs x 2 directions (Fwd & Rev) = 48 rollouts.
    eval_rng = random.Random(990011)
    unseen_eval_cases: list[dict[str, Any]] = []
    for c_name, pts in unseen_curves.items():
        for pose_idx in range(3):
            d_b = _sample_board_pose(eval_rng)
            c_b = _sample_board_pose(eval_rng)
            # Enforce large board angle difference (>= 45 deg) so raw world replay clearly fails.
            while abs(((c_b.theta - d_b.theta + math.pi) % (2 * math.pi)) - math.pi) < 0.80:
                c_b = _sample_board_pose(eval_rng)
            off = (eval_rng.uniform(-0.025, 0.025), eval_rng.uniform(-0.025, 0.025))
            dist = (eval_rng.uniform(-0.015, 0.015), eval_rng.uniform(-0.015, 0.015))
            for direction_tag, curve_seq in (("forward", pts), ("reverse", list(reversed(pts)))):
                unseen_eval_cases.append(
                    {
                        "curve_name": c_name,
                        "pose_idx": pose_idx,
                        "direction": direction_tag,
                        "local_curve": curve_seq,
                        "demo_board": d_b,
                        "curr_board": c_b,
                        "init_offset": off,
                        "mid_disturbance": dist,
                    }
                )

    # Evaluate deterministic non-neural baselines first (raw_world_replay & geometric_aligned_openloop).
    det_methods: dict[str, list[dict[str, Any]]] = {
        "raw_world_replay": [],
        "geometric_aligned_openloop_perturbed": [],
        "geometric_aligned_openloop_ideal_zero_offset": [],
    }
    for case in unseen_eval_cases:
        lc = case["local_curve"]
        db: BoardPose = case["demo_board"]
        cb: BoardPose = case["curr_board"]
        off = case["init_offset"]
        dist = case["mid_disturbance"]
        d_world = [db.local_to_world(u, v) for u, v in lc]
        c_world = [cb.local_to_world(u, v) for u, v in lc]

        # Raw world coordinate replay
        ee_raw = (c_world[0][0] + off[0], c_world[0][1] + off[1])
        tr_raw = [ee_raw]
        for r in range(DRAW_STEPS):
            dx = d_world[r + 1][0] - d_world[r][0] + (dist[0] if r == 3 else 0.0)
            dy = d_world[r + 1][1] - d_world[r][1] + (dist[1] if r == 3 else 0.0)
            ee_raw = (ee_raw[0] + dx, ee_raw[1] + dy)
            tr_raw.append(ee_raw)
        det_methods["raw_world_replay"].append(_score_curve_rollout(tr_raw, c_world))

        # Geometric aligned open-loop replay (knows d_theta = cb.theta - db.theta, open-loop under init_offset + mid_disturbance)
        dth = cb.theta - db.theta
        cd, sd = math.cos(dth), math.sin(dth)
        ee_geo = (c_world[0][0] + off[0], c_world[0][1] + off[1])
        tr_geo = [ee_geo]
        ee_ideal = c_world[0]
        tr_ideal = [ee_ideal]
        for r in range(DRAW_STEPS):
            ddx = d_world[r + 1][0] - d_world[r][0]
            ddy = d_world[r + 1][1] - d_world[r][1]
            rdx = cd * ddx - sd * ddy
            rdy = sd * ddx + cd * ddy
            ee_geo = (
                ee_geo[0] + rdx + (dist[0] if r == 3 else 0.0),
                ee_geo[1] + rdy + (dist[1] if r == 3 else 0.0),
            )
            tr_geo.append(ee_geo)
            ee_ideal = (ee_ideal[0] + rdx, ee_ideal[1] + rdy)
            tr_ideal.append(ee_ideal)
        det_methods["geometric_aligned_openloop_perturbed"].append(
            _score_curve_rollout(tr_geo, c_world)
        )
        det_methods["geometric_aligned_openloop_ideal_zero_offset"].append(
            _score_curve_rollout(tr_ideal, c_world)
        )

    # 2. Build PickPlace2D-Compositional training set (12 seen combos x 140 = 1680 samples)
    # plus Task 01 co-training episodes (for regression check: "每次扩展都复测旧能力").
    seen_pp_combos = [
        (o, p) for o in range(4) for p in range(4) if (o, p) not in HELD_OUT_PP_COMBOS
    ]
    pp_train_eps: list[dict[str, Tensor]] = [
        _build_pp_pair_tensors(rng, o_id, p_id, horizon=horizon)
        for o_id, p_id in seen_pp_combos
        for _ in range(140)
    ]
    pp_batch_tensors = {
        k: torch.stack([ep[k] for ep in pp_train_eps], dim=0) for k in pp_train_eps[0]
    }

    # Task 01 regression training & dev data
    t01_train_splits = generate_all_splits(seed=20261213, blocks_per_pair=18, min_kinematic_sep_m=0.004)
    t01_eval_splits = generate_all_splits(seed=20261213, blocks_per_pair=4, min_kinematic_sep_m=0.022)
    t01_train_t = policy_inputs_to_tensors(
        t01_train_splits["train"].inputs,
        answers=[m.expected_answer for m in t01_train_splits["train"].ground_truth],
        horizon=horizon,
    )

    # Train and evaluate across independent seeds.
    seed_draw_no_demo: list[dict[str, float]] = []
    seed_draw_goal_img: list[dict[str, float]] = []
    seed_draw_opengen: list[dict[str, float]] = []
    seed_draw_rev_pair_both_ok: list[float] = []
    seed_pp_seen: list[float] = []
    seed_pp_unseen_combo: list[float] = []
    seed_pp_no_demo: list[float] = []
    seed_heldout_family_push: list[dict[str, float]] = []
    seed_task01_regression_acc: list[float] = []

    active_seeds = train_only_seeds if train_only_seeds is not None else seeds
    for s in active_seeds:
        torch.manual_seed(s)
        ckpt_path = ckpt_dir / f"opengen_task02_multiskill_seed{s}.pt"

        if train_only_seeds is None:
            # A. Train No-Demo and Goal-Image curve baselines
            nd_curve = NoDemoCurvePolicy(hidden=64)
            gi_curve = GoalImageCurvePolicy(hidden=96)
            opt_nd = torch.optim.AdamW(nd_curve.parameters(), lr=2e-3)
            opt_gi = torch.optim.AdamW(gi_curve.parameters(), lr=2e-3)
            n_rows = gx_t.shape[0]
            for _ in range(400):
                idx = torch.randint(0, n_rows, (128,))
                opt_nd.zero_grad()
                F.mse_loss(nd_curve(nx_t[idx]), gy_t[idx]).backward()
                opt_nd.step()

                opt_gi.zero_grad()
                F.mse_loss(gi_curve(gx_t[idx]), gy_t[idx]).backward()
                opt_gi.step()

            # Rollout No-Demo and Goal-Image on all 48 unseen rotated-board cases
            nd_scores: list[dict[str, Any]] = []
            gi_scores: list[dict[str, Any]] = []
            nd_curve.eval()
            gi_curve.eval()
            with torch.no_grad():
                for case in unseen_eval_cases:
                    lc = case["local_curve"]
                    cb = case["curr_board"]
                    off = case["init_offset"]
                    dist = case["mid_disturbance"]
                    c_world = [cb.local_to_world(u, v) for u, v in lc]
                    ink36 = rasterize_goal_ink_6x6(lc)
                    b_vec = [cb.origin_x, cb.origin_y, math.cos(cb.theta), math.sin(cb.theta)]

                    for pol, bucket, use_ink in (
                        (nd_curve, nd_scores, False),
                        (gi_curve, gi_scores, True),
                    ):
                        ee = (c_world[0][0] + off[0], c_world[0][1] + off[1])
                        tr = [ee]
                        for r in range(DRAW_STEPS):
                            inp_list = (ink36 if use_ink else []) + b_vec + [ee[0], ee[1], r / float(DRAW_STEPS - 1)]
                            pred = pol(torch.tensor([inp_list], dtype=torch.float32))[0]
                            dx = float(pred[0].item()) / 5.0 + (dist[0] if r == 3 else 0.0)
                            dy = float(pred[1].item()) / 5.0 + (dist[1] if r == 3 else 0.0)
                            ee = (ee[0] + dx, ee[1] + dy)
                            tr.append(ee)
                        bucket.append(_score_curve_rollout(tr, c_world))

            seed_draw_no_demo.append(_summarize_curve_scores(nd_scores))
            seed_draw_goal_img.append(_summarize_curve_scores(gi_scores))

        # B. Train (or resume) multi-skill Open-Gen jointly on Draw2D-Rotated + PickPlace2D + Task01!
        import dataclasses

        cfg = make_lab_gen_config(
            "small",
            horizon=horizon,
            latency_mean_ms=15.0,
            latency_max_ms=35.0,
            latency_enabled=True,
        )
        cfg = dataclasses.replace(
            cfg,
            loss=dataclasses.replace(cfg.loss, world=0.0, reflex=0.0),
        )
        og_model = build_lab_gen_model(cfg)
        loaded_from_ckpt = False
        if resume and ckpt_path.exists():
            try:
                og_model.load_state_dict(
                    torch.load(ckpt_path, map_location="cpu", weights_only=True),
                    strict=True,
                )
                loaded_from_ckpt = True
                print(f"  [exp_003] loaded existing checkpoint for seed {s}", flush=True)
            except RuntimeError:
                loaded_from_ckpt = False

        if not loaded_from_ckpt:
            opt_og = torch.optim.AdamW(og_model.parameters(), lr=9.5e-4, weight_decay=0.0)
            total_steps = train_steps_draw
            warmup_steps = 90

            def _lr_fn(st_idx: int) -> float:
                if st_idx < warmup_steps:
                    return float(st_idx + 1) / float(warmup_steps)
                if st_idx < int(0.85 * total_steps):
                    return 1.0
                tail = (st_idx - int(0.85 * total_steps)) / max(1, total_steps - int(0.85 * total_steps))
                return 0.4 + 0.6 * 0.5 * (1.0 + math.cos(math.pi * tail))

            sched = torch.optim.lr_scheduler.LambdaLR(opt_og, lr_lambda=_lr_fn)

            prepacked_pools = []
            for src_d in (draw_batch_tensors, pp_batch_tensors, t01_train_t):
                fb = pack_sensorimotor_batch(
                    cfg,
                    proprio_seq=src_d["proprio_seq"],
                    proprio_times=src_d["proprio_times"],
                    query_times=src_d["query_times"],
                    action_prefixes=src_d["action_prefixes"],
                    action_targets=src_d["action_targets"],
                    proprio_At_queries=src_d["proprio_at_q"],
                )
                prepacked_pools.append((fb, src_d["supervised_mask"], src_d["proprio_seq"].shape[0]))
            field_names = tuple(prepacked_pools[0][0].__dataclass_fields__.keys())
            batch_cls = type(prepacked_pools[0][0])
            mode_schedule = (0, 1, 1, 2)

            og_model.train()
            for step_i in range(total_steps):
                opt_og.zero_grad()
                # Alternate mini-batches across the 3 task suites with 2x PickPlace2D weight (zero task IDs!)
                mode = mode_schedule[step_i % 4]
                fb_src, smask_src, n_pool = prepacked_pools[mode]
                idx = torch.randint(0, n_pool, (32,))
                fields = {k: getattr(fb_src, k)[idx] for k in field_names}
                if mode == 2:
                    noise = torch.randn(32, 1, 6) * 0.04
                    scale = 0.85 + 0.30 * torch.rand(32, 1, 6)
                    pf = fields["proprio_features"].clone()
                    pf[:, :, :6] = (0.5 + (pf[:, :, :6] - 0.5) * scale + noise).clamp(0.0, 1.0)
                    pfast = fields["proprio_fast"].clone()
                    pfast[:, :, :, :6] = (
                        0.5 + (pfast[:, :, :, :6] - 0.5) * scale.unsqueeze(2) + noise.unsqueeze(2)
                    ).clamp(0.0, 1.0)
                    fields["proprio_features"] = pf
                    fields["proprio_fast"] = pfast
                    fields["frames"] = render_topdown_rgb_8x8(pf[:, [0, 1]])

                batch = batch_cls(**fields)
                loss, _ = compute_opengen_training_loss(
                    og_model, batch, supervised_mask=smask_src[idx]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(og_model.parameters(), 1.0)
                opt_og.step()
                sched.step()
            print(f"  [exp_003] finished training seed {s}", flush=True)
            torch.save(og_model.state_dict(), ckpt_path)

        if train_only_seeds is not None:
            continue

        # Evaluate Open-Gen on all 48 unseen curve rollouts (24 forward/reverse pairs).
        og_scores: list[dict[str, Any]] = []
        for case in unseen_eval_cases:
            tr_og = _rollout_opengen_curve(
                og_model,
                case["local_curve"],
                case["demo_board"],
                case["curr_board"],
                case["init_offset"],
                case["mid_disturbance"],
            )
            c_world = [
                case["curr_board"].local_to_world(u, v) for u, v in case["local_curve"]
            ]
            og_scores.append(_score_curve_rollout(tr_og, c_world))

        seed_draw_opengen.append(_summarize_curve_scores(og_scores))
        # Paired forward+reverse order consistency on identical final ink image:
        both_dir_ok = sum(
            1
            for k in range(0, len(og_scores), 2)
            if og_scores[k]["stroke_order_correct"] and og_scores[k + 1]["stroke_order_correct"]
        ) / (len(og_scores) / 2.0)
        seed_draw_rev_pair_both_ok.append(both_dir_ok)

        # Evaluate Open-Gen on PickPlace2D-Compositional (seen combos vs 4 HELD-OUT combos vs unprompted)
        pp_eval_rng = random.Random(77000 + s)
        seen_hits = _eval_pick_place_combos(og_model, seen_pp_combos, pp_eval_rng, episodes_per_combo=4, mask_demo=False)
        unseen_hits = _eval_pick_place_combos(og_model, sorted(HELD_OUT_PP_COMBOS), pp_eval_rng, episodes_per_combo=12, mask_demo=False)
        nodemo_pp = _eval_pick_place_combos(og_model, sorted(HELD_OUT_PP_COMBOS), pp_eval_rng, episodes_per_combo=12, mask_demo=True)
        seed_pp_seen.append(seen_hits)
        seed_pp_unseen_combo.append(unseen_hits)
        seed_pp_no_demo.append(nodemo_pp)

        # Evaluate Open-Gen zero-shot on Entirely Held-Out Task Family:
        # Non-prehensile obstacle-detour puck pushing (puck only moves when pushed in contact
        # around a solid central obstacle r=0.065m at (0, 0.28) -- zero pushing/obstacle episodes in training!).
        push_res = _eval_heldout_obstacle_push_family(og_model, random.Random(88000 + s), n_episodes=24)
        seed_heldout_family_push.append(push_res)

        # Re-test Task 01 8-cell object selection benchmark ("每次扩展都复测旧能力")!
        t01_rep, _ = _batch_score_opengen(og_model, t01_eval_splits["dev"])
        seed_task01_regression_acc.append(t01_rep.total_hits / t01_rep.total_samples)

    if train_only_seeds is not None:
        return {
            "experiment_id": "exp_003_task02_unseen_trajectories",
            "stage": "train_seeds",
            "trained_seeds": list(active_seeds),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }

    wall_s = time.perf_counter() - t0
    summary = {
        "experiment_id": "exp_003_task02_unseen_trajectories",
        "seeds": list(seeds),
        "wall_seconds": round(wall_s, 3),
        "bpp_audit_file": str(out_dir / "bpp_audit_and_differences.json"),
        "bpp_upstream_commit": bpp_audit["audited_commit_hash"],
        "draw2d_rotated_unseen_curves": {
            "n_eval_rollouts_per_seed": len(unseen_eval_cases),
            "deterministic_baselines": {
                k: _summarize_curve_scores(v) for k, v in det_methods.items()
            },
            "no_demo_policy": _mean_std_dict_list(seed_draw_no_demo),
            "goal_image_only_policy": _mean_std_dict_list(seed_draw_goal_img),
            "opengen_full_demo": _mean_std_dict_list(seed_draw_opengen),
            "opengen_paired_forward_and_reverse_both_order_correct": _scalar_stats(
                seed_draw_rev_pair_both_ok
            ),
        },
        "pick_place_compositional": {
            "seen_combinations_12_success": _scalar_stats(seed_pp_seen),
            "unseen_combinations_4_success": _scalar_stats(seed_pp_unseen_combo),
            "no_demo_ablated_on_unseen_success": _scalar_stats(seed_pp_no_demo),
        },
        "heldout_task_family_obstacle_detour_push": _mean_std_dict_list(
            seed_heldout_family_push
        ),
        "regression_retest_task01_dev_8cell_acc": _scalar_stats(
            seed_task01_regression_acc
        ),
    }
    (out_dir / "exp003_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _summarize_curve_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = len(rows)
    return {
        "path_rmse_m": round(sum(float(r["path_rmse_m"]) for r in rows) / n, 5),
        "chamfer_m": round(sum(float(r["chamfer_m"]) for r in rows) / n, 5),
        "stroke_order_acc": round(
            sum(1.0 for r in rows if r["stroke_order_correct"]) / n, 4
        ),
        "completion_rate": round(sum(1.0 for r in rows if r["completed"]) / n, 4),
    }


def _scalar_stats(vals: list[float]) -> dict[str, Any]:
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4),
        "per_seed": [round(v, 4) for v in vals],
    }


def _mean_std_dict_list(dicts: list[dict[str, float]]) -> dict[str, Any]:
    keys = list(dicts[0].keys())
    return {k: _scalar_stats([d[k] for d in dicts]) for k in keys}


@torch.no_grad()
def run_pick_place_rollout(
    model: GenModel,
    d_toks: list[list[float]],
    d_acts: list[tuple[float, float, float]],
    o_id: int,
    init_obj_xy: tuple[float, float],
    dist_o_id: int,
    dist_obj_xy: tuple[float, float],
    p_id: int,
    tpad_xy: tuple[float, float],
    dist_p_id: int,
    dpad_xy: tuple[float, float],
    init_ee: tuple[float, float],
    flip_obj: bool,
    flip_pad: bool,
    *,
    action_steps: int = PP_STEPS,
    min_dwell_steps: int = POST_RELEASE_OBSERVE_STEPS,
    grasp_radius_m: float = PP_GRASP_RADIUS_M,
    release_radius_m: float = PP_RELEASE_RADIUS_M,
    predict_fn=None,
) -> dict[str, Any]:
    """Shared strict PickPlace2D rollout and success predicate used across Task 02 & Task 05.

    Requires:
    1. Correct grasp of target object without touching/grasping distractor.
    2. No early drop outside the target pad.
    3. Explicit release command (g_cmd < 0.5) inside the target pad radius.
    4. At least ``min_dwell_steps`` observed post-release steps remaining undisturbed
       inside the target pad with gripper open (no early break on release!).
    """
    h_cfg = model.cfg.action_space.horizon
    max_steps = action_steps + min_dwell_steps
    ee = init_ee
    cur_pick = init_obj_xy
    grasped = False
    correct_grasp = False
    touched_wrong_obj = False
    early_drop = False
    released_in_target = False
    disturbed_after_release = False
    release_step: int | None = None
    post_release_dwell_steps = 0

    all_pt = torch.tensor([[-1.0, -0.99, -0.5, -0.49, 0.0, 0.01]], dtype=torch.float32)
    all_qt = torch.tensor([[-0.94, -0.44, 0.07]], dtype=torch.float32)
    dummy_tgt = torch.zeros(1, 3, h_cfg, ACT_DIM)
    p_fn = predict_fn if predict_fn is not None else predict_opengen_chunks

    for step_idx in range(max_steps):
        gr_now = 1.0 if grasped else 0.0
        o0_id, o0_xy = (dist_o_id, dist_obj_xy) if flip_obj else (o_id, cur_pick)
        o1_id, o1_xy = (o_id, cur_pick) if flip_obj else (dist_o_id, dist_obj_xy)
        p0_id, p0_xy = (dist_p_id, dpad_xy) if flip_pad else (p_id, tpad_xy)
        p1_id, p1_xy = (p_id, tpad_xy) if flip_pad else (dist_p_id, dpad_xy)
        c_toks = _encode_pp_curr_2tok(
            o0_id, o0_xy, o1_id, o1_xy, p0_id, p0_xy, p1_id, p1_xy, ee, gr_now
        )
        all_obs = torch.tensor([d_toks + c_toks], dtype=torch.float32)
        all_pref = torch.tensor(
            [
                [
                    [[d_acts[0][0] * 4.0, d_acts[0][1] * 4.0, 0.0, d_acts[0][2], 0.0, 0.0, 0.0, 0.0]],
                    [[d_acts[1][0] * 4.0, d_acts[1][1] * 4.0, 0.0, d_acts[1][2], 0.0, 0.0, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0, gr_now, 0.0, 0.0, 0.0, 0.0]],
                ]
            ],
            dtype=torch.float32,
        )
        all_qobs = torch.stack([all_obs[:, 1], all_obs[:, 3], all_obs[:, 5]], dim=1)
        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=all_obs,
            proprio_times=all_pt,
            query_times=all_qt,
            action_prefixes=all_pref,
            action_targets=dummy_tgt,
            proprio_At_queries=all_qobs,
        )
        # Keep inference tensors on the model's device when model is an nn.Module on GPU
        dev = next(model.parameters()).device if hasattr(model, "parameters") else torch.device("cpu")
        if dev.type != "cpu":
            batch = batch.to(dev)
        chunks, _ = p_fn(model, batch, delta_s=0.02, flow_steps=4, noise_scale=0.0)
        dx = float(chunks[0, -1, 0, 0].item()) / 4.0
        dy = float(chunks[0, -1, 0, 1].item()) / 4.0
        g_cmd = 1.0 if float(chunks[0, -1, 0, 3].item()) >= 0.5 else 0.0

        ee = (ee[0] + dx, ee[1] + dy)
        if not grasped:
            if g_cmd >= 0.5:
                if math.hypot(ee[0] - cur_pick[0], ee[1] - cur_pick[1]) <= grasp_radius_m:
                    grasped = True
                    cur_pick = ee
                    if released_in_target:
                        disturbed_after_release = True
                    else:
                        correct_grasp = True
                elif math.hypot(ee[0] - dist_obj_xy[0], ee[1] - dist_obj_xy[1]) <= grasp_radius_m:
                    touched_wrong_obj = True
                    if released_in_target:
                        disturbed_after_release = True
            elif (
                released_in_target
                and release_step is not None
                and step_idx > release_step
                and (not disturbed_after_release)
                and math.hypot(cur_pick[0] - tpad_xy[0], cur_pick[1] - tpad_xy[1]) <= release_radius_m
            ):
                post_release_dwell_steps += 1
        else:
            if g_cmd >= 0.5:
                cur_pick = ee
            else:
                grasped = False
                if math.hypot(cur_pick[0] - tpad_xy[0], cur_pick[1] - tpad_xy[1]) <= release_radius_m:
                    if (not touched_wrong_obj) and (not early_drop) and (not released_in_target):
                        released_in_target = True
                        release_step = step_idx
                else:
                    early_drop = True

    final_on_pad = math.hypot(cur_pick[0] - tpad_xy[0], cur_pick[1] - tpad_xy[1]) <= release_radius_m
    success = (
        correct_grasp
        and (not touched_wrong_obj)
        and (not early_drop)
        and released_in_target
        and (not disturbed_after_release)
        and (not grasped)
        and (post_release_dwell_steps >= min_dwell_steps)
        and final_on_pad
    )
    return {
        "success": bool(success),
        "obj_xy": cur_pick,
        "ee_xy": ee,
        "correct_grasp": bool(correct_grasp),
        "touched_wrong_obj": bool(touched_wrong_obj),
        "early_drop": bool(early_drop),
        "released_in_target": bool(released_in_target),
        "disturbed_after_release": bool(disturbed_after_release),
        "still_grasped_at_end": bool(grasped),
        "post_release_dwell_steps": int(post_release_dwell_steps),
        "final_on_pad": bool(final_on_pad),
    }


@torch.no_grad()
def _eval_pick_place_combos(
    model: GenModel,
    combos: list[tuple[int, int]],
    rng: random.Random,
    episodes_per_combo: int,
    mask_demo: bool,
) -> float:
    """Closed-loop PickPlace2D evaluation using shared strict release+dwell rollout."""
    model.eval()
    successes = 0
    total = 0

    for o_id, p_id in combos:
        for _ in range(episodes_per_combo):
            total += 1
            d_o_dist = rng.choice([x for x in range(4) if x != o_id])
            d_p_dist = rng.choice([x for x in range(4) if x != p_id])
            c_o_dist = rng.choice([x for x in range(4) if x != o_id])
            c_p_dist = rng.choice([x for x in range(4) if x != p_id])

            dpk, ddo, dtp, ddp, dfo, dfp = _sample_pp_layout(rng)
            do0, dpo0 = (d_o_dist, ddo) if dfo else (o_id, dpk)
            do1, dpo1 = (o_id, dpk) if dfo else (d_o_dist, ddo)
            dp0, dpp0 = (d_p_dist, ddp) if dfp else (p_id, dtp)
            dp1, dpp1 = (p_id, dtp) if dfp else (d_p_dist, ddp)
            d_toks = (
                [[0.0] * OBS_DIM for _ in range(4)]
                if mask_demo
                else _encode_pp_demo_4tok(do0, dpo0, do1, dpo1, dpk, dp0, dpp0, dp1, dpp1, dtp)
            )
            d_acts = (
                [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)]
                if mask_demo
                else [(dpk[0], dpk[1] - 0.06, 1.0), (dtp[0] - dpk[0], dtp[1] - dpk[1], 0.0)]
            )

            pick_xy, dist_obj_xy, tpad_xy, dpad_xy, flip_obj, flip_pad = _sample_pp_layout(rng)
            res = run_pick_place_rollout(
                model,
                d_toks,
                d_acts,
                o_id,
                pick_xy,
                c_o_dist,
                dist_obj_xy,
                p_id,
                tpad_xy,
                c_p_dist,
                dpad_xy,
                (0.0, 0.06),
                flip_obj,
                flip_pad,
                predict_fn=predict_opengen_chunks,
            )
            if res["success"]:
                successes += 1

    return successes / max(total, 1)


@torch.no_grad()
def _eval_heldout_obstacle_push_family(
    model: GenModel, rng: random.Random, n_episodes: int = 24
) -> dict[str, float]:
    """Entirely held-out task family: non-prehensile puck pushing around a blocking pillar.

    Zero episodes of non-prehensile pushing or obstacle pillars exist in training.
    Uses the exact 6-token entity prompt schema and measures both detour direction matching
    AND full physical puck-to-goal completion (exposing out-of-family pushing limits).
    """
    model.eval()
    h_cfg = model.cfg.action_space.horizon
    detour_side_matches = 0
    puck_goal_completions = 0

    obstacle_xy = (0.0, 0.28)
    obstacle_r = 0.065

    for ep_i in range(n_episodes):
        detour_sign = -1.0 if ep_i % 2 == 0 else 1.0  # pass left (-1) vs right (+1) of pillar
        puck_start = (rng.uniform(-0.04, 0.04), 0.15)
        goal_xy = (rng.uniform(-0.05, 0.05), 0.42)
        detour_wp = (0.14 * detour_sign, 0.28)

        d_toks = _encode_pp_demo_4tok(
            0, detour_wp, 2, obstacle_xy, detour_wp, 1, goal_xy, 3, (-0.30, 0.42), goal_xy
        )
        d_acts = [(detour_wp[0], detour_wp[1] - 0.06, 1.0), (goal_xy[0] - detour_wp[0], goal_xy[1] - detour_wp[1], 0.0)]

        # Test scene with shifted puck & goal
        c_puck = (rng.uniform(-0.04, 0.04), 0.15)
        c_goal = (rng.uniform(-0.05, 0.05), 0.42)
        ee = (0.0, 0.06)
        lateral_mid_x = 0.0
        hit_pillar = False

        for r in range(PP_STEPS):
            c_toks = _encode_pp_curr_2tok(
                0, c_puck, 2, obstacle_xy, 1, c_goal, 3, (-0.30, 0.42), ee, 0.0
            )
            all_obs = torch.tensor([d_toks + c_toks], dtype=torch.float32)
            all_pt = torch.tensor([[-1.0, -0.99, -0.5, -0.49, 0.0, 0.01]], dtype=torch.float32)
            all_qt = torch.tensor([[-0.94, -0.44, 0.07]], dtype=torch.float32)
            all_pref = torch.tensor(
                [
                    [
                        [[d_acts[0][0] * 4.0, d_acts[0][1] * 4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
                        [[d_acts[1][0] * 4.0, d_acts[1][1] * 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                        [[0.0] * ACT_DIM],
                    ]
                ],
                dtype=torch.float32,
            )
            all_qobs = torch.stack([all_obs[:, 1], all_obs[:, 3], all_obs[:, 5]], dim=1)
            batch = pack_sensorimotor_batch(
                model.cfg,
                proprio_seq=all_obs,
                proprio_times=all_pt,
                query_times=all_qt,
                action_prefixes=all_pref,
                action_targets=torch.zeros(1, 3, h_cfg, ACT_DIM),
                proprio_At_queries=all_qobs,
            )
            chunks, _ = predict_opengen_chunks(model, batch, delta_s=0.02, flow_steps=4, noise_scale=0.0)
            dx = float(chunks[0, -1, 0, 0].item()) / 4.0
            dy = float(chunks[0, -1, 0, 1].item()) / 4.0
            nxt_ee = (ee[0] + dx, ee[1] + dy)

            # Obstacle collision check
            if math.hypot(nxt_ee[0] - obstacle_xy[0], nxt_ee[1] - obstacle_xy[1]) < obstacle_r:
                hit_pillar = True
                nxt_ee = ee  # blocked by rigid pillar

            # Non-prehensile pushing physics: puck only translates if EE sweeps within contact radius 0.045m
            if math.hypot(nxt_ee[0] - c_puck[0], nxt_ee[1] - c_puck[1]) <= 0.045:
                c_puck = (c_puck[0] + 0.75 * dx, c_puck[1] + 0.75 * dy)

            ee = nxt_ee
            if r in (2, 3):
                lateral_mid_x += ee[0]

        if lateral_mid_x * detour_sign > 0.02 and not hit_pillar:
            detour_side_matches += 1
        if (
            not hit_pillar
            and math.hypot(c_puck[0] - c_goal[0], c_puck[1] - c_goal[1]) <= 0.065
        ):
            puck_goal_completions += 1

    return {
        "detour_route_side_follow_rate": round(detour_side_matches / n_episodes, 4),
        "full_nonprehensile_push_success_rate": round(
            puck_goal_completions / n_episodes, 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 003 (Task 02 Unseen Trajectories & Pick-Place).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp_003_task02_unseen_trajectories"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing compatible multiskill seed checkpoints under out-dir/checkpoints.",
    )
    parser.add_argument(
        "--train-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional subset of seeds to train and save checkpoints for before resuming full eval.",
    )
    args = parser.parse_args()
    summary = run_experiment_003(
        args.out_dir,
        resume=args.resume,
        train_only_seeds=tuple(args.train_seeds) if args.train_seeds is not None else None,
    )
    if args.train_seeds is not None:
        print(
            f"[exp_003:train_seeds] finished in {summary['wall_seconds']:.2f}s "
            f"for seeds={summary['trained_seeds']}",
            flush=True,
        )
        return
    print(f"[exp_003] finished in {summary['wall_seconds']:.2f}s across seeds={summary['seeds']}")
    dr = summary["draw2d_rotated_unseen_curves"]
    print("\nDraw2D-Rotated Unseen Curves (including identical-ink forward vs reverse stroke order):")
    for k, v in dr["deterministic_baselines"].items():
        print(f"  {k:<44} RMSE={v['path_rmse_m']:.4f}m  Order={v['stroke_order_acc']:.3f}  Complete={v['completion_rate']:.3f}")
    for k in ("no_demo_policy", "goal_image_only_policy", "opengen_full_demo"):
        v = dr[k]
        print(
            f"  {k:<44} RMSE={v['path_rmse_m']['mean']:.4f}m  "
            f"Order={v['stroke_order_acc']['mean']:.3f}  "
            f"Complete={v['completion_rate']['mean']:.3f}"
        )
    pp = summary["pick_place_compositional"]
    print(
        f"\nPickPlace2D: seen(12)={pp['seen_combinations_12_success']['mean']:.3f}, "
        f"unseen_combos(4)={pp['unseen_combinations_4_success']['mean']:.3f}, "
        f"no_demo={pp['no_demo_ablated_on_unseen_success']['mean']:.3f}"
    )
    hf = summary["heldout_task_family_obstacle_detour_push"]
    print(
        f"HeldOutFamily (Obstacle Push): detour_follow={hf['detour_route_side_follow_rate']['mean']:.3f}, "
        f"full_push_success={hf['full_nonprehensile_push_success_rate']['mean']:.3f}"
    )
    print(
        f"Task 01 Regression Retest (dev 8-cell): {summary['regression_retest_task01_dev_8cell_acc']['mean']:.3f}"
    )


if __name__ == "__main__":
    main()
