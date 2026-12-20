"""Experiment 004 (Mission Section 4, Task 03): Which Training Experiences Make One
Demonstration Useful?

Compares four controlled training regimes under identical model capacity, token budget,
causal mask, and flow-matching objective across 3 independent training seeds:
- Group A (Explicit Pairing): capability reference with aligned (demo, rollout) pairs.
- Group B (Continuous Experience): random sliding windows cut from uninterrupted
  multi-cycle bench streams; NO task labels, NO prompt role tags, uniform action loss
  over all steps in the window.
- Group C (Destroyed Early Correlation): identical recent suffix and loss budget as B,
  but replaces earlier prefix [0..b) with an uncorrelated task stream at splice point b.
- Group D (Preserved-Correlation Splice, diagnostic only): splices an independent
  recording of the SAME task at the exact same breakpoint b as C to isolate boundary-jump
  artifacts from task-correlation value.

Also runs on Group B:
1. Fixed-budget Task Diversity vs Task Repetition sweep (4x300 vs 16x75 vs 48x25 = 1200 windows).
2. Model Scale sweep (Open-Gen tiny vs small vs large) + 2nd architecture cross-check
   (CausalSensorimotorGRU) + 2nd unseen continuous waypoint-reaching task family.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from open_gen.gen_model import GenModel, count_parameters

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

CYCLE_LEN: int = 1  # 1 conveyor tray event per step (arrival + post-tap tactile feedback)
STREAM_CYCLES: int = 8  # 8 consecutive trays per uninterrupted stream
WIN_LEN: int = 4  # 4-tray random truncation window (16 entity tokens + 4 action queries)


def _sample_visual_archetypes(n_archetypes: int, seed: int = 7001) -> list[tuple[float, ...]]:
    """Sample well-separated 6-D continuous visual archetypes in [0.08, 0.94]^6."""
    rng = random.Random(seed)
    out: list[tuple[float, ...]] = []
    while len(out) < n_archetypes:
        cand = tuple(round(rng.uniform(0.08, 0.94), 4) for _ in range(6))
        if all(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(cand, prev, strict=True))) >= 0.34
            for prev in out
        ):
            out.append(cand)
    return out


def _encode_bench_tick_entities(
    f0: tuple[float, ...],
    p0: tuple[float, float],
    f1: tuple[float, ...],
    p1: tuple[float, float],
    ee: tuple[float, float],
    vel: tuple[float, float],
    touch: float,
    bg: tuple[float, float],
) -> tuple[list[float], list[float]]:
    """Emit 2 purely observable spatial entity tokens (sorted left-to-right by x).

    Contains NO task labels, NO prompt role tags, and NO object IDs: channel 12 is solely
    the observable physical tactile contact state (0.0 on arrival, 1.0 during post-tap
    feedback).
    """
    if p0[0] > p1[0]:
        f0, p0, f1, p1 = f1, p1, f0, p0

    toks: list[list[float]] = []
    for feat, pos in ((f0, p0), (f1, p1)):
        dx_ee = pos[0] - ee[0]
        dy_ee = pos[1] - ee[1]
        prox = math.exp(-(dx_ee * dx_ee + dy_ee * dy_ee) / (2.0 * 0.06 * 0.06))
        row = [0.0] * OBS_DIM
        for c_i in range(6):
            row[c_i] = feat[c_i]
        row[6], row[7] = pos[0], pos[1]
        row[8], row[9] = dx_ee * 4.0, dy_ee * 4.0
        row[10] = prox
        row[11] = touch * prox
        row[12] = touch
        row[22], row[23] = ee[0], ee[1]
        row[27], row[28] = vel[0], vel[1]
        row[29] = touch
        row[30], row[31] = bg[0], bg[1]
        toks.append(row)
    return toks[0], toks[1]


def generate_continuous_bench_stream(
    rng: random.Random,
    target_feat: tuple[float, ...],
    distractor_pool: list[tuple[float, ...]],
    n_cycles: int = STREAM_CYCLES,
) -> tuple[list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]], list[tuple[float, float, float]]]:
    """Generate one uninterrupted multi-tray physical conveyor stream.

    Within one stream, ambient lighting ``bg`` stays physically continuous and home staging
    pose ``ee`` evolves via smooth bounded drift across arriving trays, while tray-level
    left/right layout, 2D coordinates, tuple slot order, and distractors are independently
    randomized.  Each tray records:
    - ``arrive_pair`` (touch = 0.0 at arrival time ``t`` before query ``t + 0.07``);
    - ``feedback_pair`` (touch = 1.0 at tactile impact ``t + 0.20``, strictly AFTER ``q_i``!).
    """
    home = (rng.uniform(-0.02, 0.02), 0.05 + rng.uniform(-0.01, 0.01))
    bg = (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))
    primary_dist = rng.choice(distractor_pool)
    obs_stream: list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]] = []
    act_stream: list[tuple[float, float, float]] = []

    for _ in range(n_cycles):
        dist_feat = primary_dist if rng.random() < 0.75 else rng.choice(distractor_pool)
        t_feat = tuple(min(1.0, max(0.0, v + rng.gauss(0.0, 0.01))) for v in target_feat)
        d_feat = tuple(min(1.0, max(0.0, v + rng.gauss(0.0, 0.01))) for v in dist_feat)

        left_xy = (rng.uniform(-0.34, -0.15), rng.uniform(0.22, 0.40))
        right_xy = (rng.uniform(0.15, 0.34), rng.uniform(0.22, 0.40))
        target_on_left = rng.random() < 0.5
        tgt_xy = left_xy if target_on_left else right_xy
        dis_xy = right_xy if target_on_left else left_xy

        slot_flip = rng.random() < 0.5
        f0, p0 = (d_feat, dis_xy) if slot_flip else (t_feat, tgt_xy)
        f1, p1 = (t_feat, tgt_xy) if slot_flip else (d_feat, dis_xy)

        dx, dy = tgt_xy[0] - home[0], tgt_xy[1] - home[1]
        arr_pair = _encode_bench_tick_entities(f0, p0, f1, p1, home, (0.0, 0.0), 0.0, bg)
        fbk_pair = _encode_bench_tick_entities(f0, p0, f1, p1, tgt_xy, (dx, dy), 1.0, bg)
        obs_stream.append((arr_pair, fbk_pair))
        act_stream.append((dx, dy, 1.0))
        home = (
            max(-0.02, min(0.02, home[0] + rng.uniform(-0.005, 0.005))),
            max(0.04, min(0.06, home[1] + rng.uniform(-0.004, 0.004))),
        )

    return obs_stream, act_stream


def _window_to_tensors(
    obs_win: list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]],
    act_win: list[tuple[float, float, float]],
    *,
    supervise_from: int = 0,
    time_jump_at: int | None = None,
    horizon: int = 1,
) -> dict[str, Tensor]:
    w = len(obs_win)
    p_rows: list[list[float]] = []
    p_times_list: list[float] = []
    q_times = torch.zeros(w, dtype=torch.float32)
    prefixes = torch.zeros(w, 1, ACT_DIM, dtype=torch.float32)
    targets = torch.zeros(w, horizon, ACT_DIM, dtype=torch.float32)
    p_at_q = torch.zeros(w, OBS_DIM, dtype=torch.float32)
    sup_mask = torch.zeros(w, dtype=torch.bool)

    for i in range(w):
        if time_jump_at is not None and i < time_jump_at:
            base_t = -2.0 + 0.5 * i
        elif time_jump_at is not None:
            base_t = 0.5 * (i - time_jump_at)
        else:
            base_t = 0.5 * i

        arr_pair, fbk_pair = obs_win[i]
        # Arrival tokens at base_t + {0.00, 0.01} (visible to query q_i at base_t + 0.07)
        p_rows.extend((arr_pair[0], arr_pair[1]))
        p_times_list.extend((base_t, base_t + 0.01))
        # Post-tap tactile feedback tokens at base_t + {0.20, 0.21} (strictly masked from q_i!)
        p_rows.extend((fbk_pair[0], fbk_pair[1]))
        p_times_list.extend((base_t + 0.20, base_t + 0.21))

        q_times[i] = base_t + 0.07
        p_at_q[i] = torch.tensor(arr_pair[1], dtype=torch.float32)
        for h in range(horizon):
            targets[i, h, 0] = act_win[i][0] * 4.0
            targets[i, h, 1] = act_win[i][1] * 4.0
            targets[i, h, 3] = act_win[i][2]
        if i >= supervise_from:
            sup_mask[i] = True

    return {
        "proprio_seq": torch.tensor(p_rows, dtype=torch.float32),
        "proprio_times": torch.tensor(p_times_list, dtype=torch.float32),
        "query_times": q_times,
        "action_prefixes": prefixes,
        "action_targets": targets,
        "proprio_at_q": p_at_q,
        "supervised_mask": sup_mask,
    }


def build_abcd_datasets(
    n_train_tasks: int = 32,
    windows_per_task: int = 44,
    seed: int = 20261213,
) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any], list[tuple[float, ...]], list[tuple[float, ...]]]:
    """Construct matched A, B, C, D training datasets and log boundary jump diagnostics."""
    rng = random.Random(seed)
    all_arch = _sample_visual_archetypes(max(n_train_tasks, 48) + 16, seed=7001)
    train_arch = all_arch[:n_train_tasks]
    holdout_arch = all_arch[-16:]

    streams_by_task: list[
        list[
            tuple[
                list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]],
                list[tuple[float, float, float]],
            ]
        ]
    ] = []
    for t_idx, t_feat in enumerate(train_arch):
        others = [f for j, f in enumerate(train_arch) if j != t_idx]
        task_streams = [
            generate_continuous_bench_stream(rng, t_feat, others, n_cycles=STREAM_CYCLES)
            for _ in range(max(4, windows_per_task // 6 + 2))
        ]
        streams_by_task.append(task_streams)

    eps_a, eps_b, eps_c, eps_d = [], [], [], []
    jumps_b, jumps_c, jumps_d = [], [], []
    recent_ee_norms: list[float] = []
    bp = 2  # shared splice breakpoint with WIN_LEN=4 -> last 2 trays identical across B, C, D!

    for t_idx in range(n_train_tasks):
        t_feat = train_arch[t_idx]
        others = [f for j, f in enumerate(train_arch) if j != t_idx]
        t_pool = streams_by_task[t_idx]

        for w_i in range(windows_per_task):
            s_primary = t_pool[w_i % len(t_pool)]
            s_same_alt = t_pool[(w_i + 1) % len(t_pool)]
            other_t_idx = rng.choice([j for j in range(n_train_tasks) if j != t_idx])
            s_diff = rng.choice(streams_by_task[other_t_idx])

            t0 = rng.randint(0, STREAM_CYCLES - WIN_LEN)
            obs_b = s_primary[0][t0 : t0 + WIN_LEN]
            act_b = s_primary[1][t0 : t0 + WIN_LEN]

            # Group C: replace early prefix [0..bp) with uncorrelated task stream
            t0_c = rng.randint(0, STREAM_CYCLES - WIN_LEN)
            obs_c = s_diff[0][t0_c : t0_c + bp] + obs_b[bp:]
            act_c = s_diff[1][t0_c : t0_c + bp] + act_b[bp:]

            # Group D: replace early prefix [0..bp) with independent recording of SAME task
            t0_d = rng.randint(0, STREAM_CYCLES - WIN_LEN)
            obs_d = s_same_alt[0][t0_d : t0_d + bp] + obs_b[bp:]
            act_d = s_same_alt[1][t0_d : t0_d + bp] + act_b[bp:]

            def _jump(seq: list[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]], k: int) -> float:
                # L2 boundary shift in ambient/home scene channels between arrival k-1 and k
                # plus tactile entity continuity
                v_now = seq[k][0][0] + seq[k][0][1]
                v_prv = seq[k - 1][0][0] + seq[k - 1][0][1]
                return math.sqrt(sum((a - b) ** 2 for a, b in zip(v_now, v_prv, strict=True)))

            jumps_b.append(_jump(obs_b, bp))
            jumps_c.append(_jump(obs_c, bp))
            jumps_d.append(_jump(obs_d, bp))
            recent_ee_norms.append(math.hypot(obs_b[bp][0][0][22], obs_b[bp][0][0][23]))

            # B, C, D use IDENTICAL uniform loss mask over all 4 trays (supervise_from=0) and contiguous clock!
            eps_b.append(_window_to_tensors(obs_b, act_b, supervise_from=0, time_jump_at=None))
            eps_c.append(_window_to_tensors(obs_c, act_c, supervise_from=0, time_jump_at=None))
            eps_d.append(_window_to_tensors(obs_d, act_d, supervise_from=0, time_jump_at=None))

            # Group A (Explicit Pairing): aligned 2 demo trays + 2 rollout trays with time jump & rollout-only loss
            d_stream = generate_continuous_bench_stream(rng, t_feat, others, n_cycles=2)
            r_stream = generate_continuous_bench_stream(rng, t_feat, others, n_cycles=2)
            obs_a = d_stream[0][:2] + r_stream[0][:2]
            act_a = d_stream[1][:2] + r_stream[1][:2]
            eps_a.append(_window_to_tensors(obs_a, act_a, supervise_from=2, time_jump_at=2))

    def _stack(eps: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        return {k: torch.stack([e[k] for e in eps], dim=0) for k in eps[0]}

    datasets = {
        "A_explicit_paired": _stack(eps_a),
        "B_continuous_window": _stack(eps_b),
        "C_broken_early_corr": _stack(eps_c),
        "D_spliced_same_task": _stack(eps_d),
    }
    diagnostics = {
        "n_windows_per_group": len(eps_b),
        "window_length_trays": WIN_LEN,
        "breakpoint_tray_idx": bp,
        "recent_ee_norm_mean_shared_BCD": round(statistics.mean(recent_ee_norms), 4),
        "boundary_jump_l2_mean": {
            "B_continuous_window": round(statistics.mean(jumps_b), 4),
            "C_broken_early_corr": round(statistics.mean(jumps_c), 4),
            "D_spliced_same_task": round(statistics.mean(jumps_d), 4),
        },
    }
    return datasets, diagnostics, train_arch, holdout_arch


class CausalSensorimotorGRU(nn.Module):
    """Second architecture for Task 03 cross-check: entity causal attention + GRU readout."""

    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        ent_dim = hidden // 2
        self.ent_proj = nn.Linear(OBS_DIM, ent_dim)
        self.q_proj = nn.Linear(ent_dim, ent_dim)
        self.k_proj = nn.Linear(ent_dim, ent_dim)
        self.v_proj = nn.Linear(ent_dim, ent_dim)
        self.step_proj = nn.Linear(ent_dim * 2 + ACT_DIM, hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, ACT_DIM)

    def forward(self, proprio_seq: Tensor, action_prefixes: Tensor) -> Tensor:
        b, n_tok, _ = proprio_seq.shape
        k_steps = action_prefixes.shape[1]
        assert n_tok == 4 * k_steps
        e = self.ent_proj(proprio_seq)  # [B, 4*K, E]
        q = self.q_proj(e)
        k = self.k_proj(e)
        v = self.v_proj(e)

        # Arrival tokens {4*i, 4*i+1} at step i may ONLY attend to past trays j < 4*i
        # (with step 0 self-attending to avoid NaN softmax). Never exposes step i's feedback!
        causal = torch.zeros(n_tok, n_tok, device=e.device, dtype=torch.bool)
        for i in range(k_steps):
            row0 = 4 * i
            if i == 0:
                causal[0, 0] = True
                causal[1, 1] = True
            else:
                causal[row0 : row0 + 2, :row0] = True
            causal[row0 + 2, : row0 + 3] = True
            causal[row0 + 3, : row0 + 4] = True

        scores = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(e.shape[-1])
        scores = scores.masked_fill(~causal.unsqueeze(0), -1e9)
        matched = torch.bmm(F.softmax(scores, dim=-1), v)
        comb = (e + matched).view(b, k_steps, 4, -1)[:, :, :2, :].reshape(b, k_steps, -1)
        x = F.gelu(self.step_proj(torch.cat((comb, action_prefixes[:, :, 0, :]), dim=-1)))
        h, _ = self.gru(x)
        return self.head(h)


@torch.no_grad()
def evaluate_oneshot_heldout(
    predict_first_dx_fn,
    holdout_arch: list[tuple[float, ...]],
    seed: int = 55001,
    n_blocks_per_pair: int = 2,
    use_discontinuous_time_jump: bool = True,
) -> dict[str, float]:
    """Evaluate one-shot target selection on unseen held-out object pairs under 3 prompts:
    1. ``valid_demo`` (8-cell balanced factorial grid: 4 same-layout + 4 swapped-layout),
    2. ``counter_demo`` (same current scene, demo points to the OTHER object -> must switch!),
    3. ``no_demo`` (empty history -> verifies ~50% chance).
    """
    rng = random.Random(seed)
    pairs = [(holdout_arch[2 * i], holdout_arch[2 * i + 1]) for i in range(len(holdout_arch) // 2)]

    same_hits, same_tot = 0, 0
    swap_hits, swap_tot = 0, 0
    demo_switch_both_ok, demo_switch_pairs = 0, 0
    nodemo_hits, nodemo_tot = 0, 0

    zero_pair = ([0.0] * OBS_DIM, [0.0] * OBS_DIM)
    zero_tray = (zero_pair, zero_pair)

    for feat_a, feat_b in pairs:
        for _ in range(n_blocks_per_pair):
            c_left = (rng.uniform(-0.33, -0.16), rng.uniform(0.24, 0.38))
            c_right = (rng.uniform(0.16, 0.33), rng.uniform(0.24, 0.38))
            bg_c = (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))

            def _make_demo_tray(
                t_role: str, d_lay: str
            ) -> tuple[tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]], tuple[float, float, float]]:
                dl = (rng.uniform(-0.33, -0.16), rng.uniform(0.24, 0.38))
                dr = (rng.uniform(0.16, 0.33), rng.uniform(0.24, 0.38))
                pos_a, pos_b = (dl, dr) if d_lay == "AB" else (dr, dl)
                tgt_xy = pos_a if t_role == "A" else pos_b
                flip = rng.random() < 0.5
                f0, p0 = (feat_b, pos_b) if flip else (feat_a, pos_a)
                f1, p1 = (feat_a, pos_a) if flip else (feat_b, pos_b)
                ee = (0.0, 0.05)
                bg_d = (rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9))
                dx, dy = tgt_xy[0] - ee[0], tgt_xy[1] - ee[1]
                arr = _encode_bench_tick_entities(f0, p0, f1, p1, ee, (0.0, 0.0), 0.0, bg_d)
                fbk = _encode_bench_tick_entities(f0, p0, f1, p1, tgt_xy, (dx, dy), 1.0, bg_d)
                return (arr, fbk), (dx, dy, 1.0)

            demos = {
                (tr, dl): _make_demo_tray(tr, dl)
                for tr in ("A", "B")
                for dl in ("AB", "BA")
            }

            scenes: dict[str, tuple[list[float], list[float]]] = {}
            for c_lay in ("AB", "BA"):
                pa, pb = (c_left, c_right) if c_lay == "AB" else (c_right, c_left)
                flip = rng.random() < 0.5
                f0, p0 = (feat_b, pb) if flip else (feat_a, pa)
                f1, p1 = (feat_a, pa) if flip else (feat_b, pb)
                scenes[c_lay] = _encode_bench_tick_entities(
                    f0, p0, f1, p1, (0.0, 0.05), (0.0, 0.0), 0.0, bg_c
                )

            cell_ok: dict[tuple[str, str, str], bool] = {}
            for tr in ("A", "B"):
                for dl in ("AB", "BA"):
                    d_tray, d_act = demos[(tr, dl)]
                    for cl in ("AB", "BA"):
                        c_arr = scenes[cl]
                        # Explicitly zero current tray post-tap feedback (never pass future tokens!)
                        c_tray = (c_arr, zero_pair)
                        expected = (
                            ("LEFT" if cl == "AB" else "RIGHT")
                            if tr == "A"
                            else ("RIGHT" if cl == "AB" else "LEFT")
                        )
                        t_pack = _window_to_tensors(
                            [d_tray, c_tray],
                            [d_act, (0.0, 0.0, 0.0)],
                            supervise_from=1,
                            time_jump_at=1 if use_discontinuous_time_jump else None,
                        )
                        dx = predict_first_dx_fn(t_pack, has_demo=True)
                        pred = "RIGHT" if dx >= 0.0 else "LEFT"
                        ok = pred == expected
                        cell_ok[(tr, dl, cl)] = ok
                        if dl == cl:
                            same_tot += 1
                            same_hits += int(ok)
                        else:
                            swap_tot += 1
                            swap_hits += int(ok)

                        t_nodemo = _window_to_tensors(
                            [zero_tray, c_tray],
                            [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)],
                            supervise_from=1,
                            time_jump_at=1 if use_discontinuous_time_jump else None,
                        )
                        dx_nd = predict_first_dx_fn(t_nodemo, has_demo=False)
                        pred_nd = "RIGHT" if dx_nd >= 0.0 else "LEFT"
                        nodemo_tot += 1
                        nodemo_hits += int(pred_nd == expected)

            for dl in ("AB", "BA"):
                for cl in ("AB", "BA"):
                    demo_switch_pairs += 1
                    if cell_ok[("A", dl, cl)] and cell_ok[("B", dl, cl)]:
                        demo_switch_both_ok += 1

    return {
        "same_layout_acc": round(same_hits / max(same_tot, 1), 4),
        "swapped_layout_acc": round(swap_hits / max(swap_tot, 1), 4),
        "overall_8cell_acc": round((same_hits + swap_hits) / max(same_tot + swap_tot, 1), 4),
        "same_scene_counter_demo_both_correct": round(
            demo_switch_both_ok / max(demo_switch_pairs, 1), 4
        ),
        "no_demo_acc": round(nodemo_hits / max(nodemo_tot, 1), 4),
    }


@torch.no_grad()
def evaluate_second_task_family_continuous_target(
    predict_first_dx_fn,
    holdout_arch: list[tuple[float, ...]],
    seed: int = 66001,
    n_trials: int = 48,
    use_discontinuous_time_jump: bool = False,
    predict_xy_fn=None,
) -> dict[str, Any]:
    """Second evaluation family: continuous workspace target selection with exact
    counter-demo pairs on identical current scenes.

    Constructs ``n_trials // 2`` pairs (``n_trials`` must be even). Each pair shares
    the exact same current observation ``c_arr`` with two objects drawn symmetrically
    from ``|x| ~ Uniform(0.12, 0.35)``, paired with two opposing demonstrations that
    target object A vs object B respectively. Any demo-blind rule scores exactly 0.5.
    """
    if n_trials % 2 != 0:
        raise ValueError(f"n_trials must be even for counter-demo pairs, got {n_trials}")
    rng = random.Random(seed)
    zero_pair = ([0.0] * OBS_DIM, [0.0] * OBS_DIM)
    ee = (0.0, 0.05)

    n_pairs = n_trials // 2
    first_step_hits = 0
    pair_both_hits = 0
    full_traj_hits = 0

    for p_i in range(n_pairs):
        fa = holdout_arch[p_i % len(holdout_arch)]
        fb = holdout_arch[(p_i + 3) % len(holdout_arch)]

        # Identical current scene with unbiased left/right magnitudes and randomized slot order
        left_mag = rng.uniform(0.12, 0.35)
        right_mag = rng.uniform(0.12, 0.35)
        y_left = rng.uniform(0.20, 0.40)
        y_right = rng.uniform(0.20, 0.40)
        fa_on_left = rng.random() < 0.5
        pos_a = (-left_mag, y_left) if fa_on_left else (right_mag, y_right)
        pos_b = (right_mag, y_right) if fa_on_left else (-left_mag, y_left)

        flip_curr = rng.random() < 0.5
        cf0, cp0 = (fb, pos_b) if flip_curr else (fa, pos_a)
        cf1, cp1 = (fa, pos_a) if flip_curr else (fb, pos_b)
        c_arr = _encode_bench_tick_entities(
            cf0, cp0, cf1, cp1, ee, (0.0, 0.0), 0.0, (0.7, 0.2)
        )

        # Two opposing demonstrations targeting fa vs fb in independent layouts
        pair_ok = True
        for tgt_feat, dist_feat, tgt_pos_curr in ((fa, fb, pos_a), (fb, fa, pos_b)):
            d_side = rng.choice([-1.0, 1.0])
            xd = d_side * rng.uniform(0.14, 0.34)
            yd = rng.uniform(0.22, 0.38)
            xb = -d_side * rng.uniform(0.14, 0.34)
            yb = rng.uniform(0.22, 0.38)
            dx_d, dy_d = xd - ee[0], yd - ee[1]
            flip_demo = rng.random() < 0.5
            df0, dp0 = (dist_feat, (xb, yb)) if flip_demo else (tgt_feat, (xd, yd))
            df1, dp1 = (tgt_feat, (xd, yd)) if flip_demo else (dist_feat, (xb, yb))
            d_arr = _encode_bench_tick_entities(
                df0, dp0, df1, dp1, ee, (0.0, 0.0), 0.0, (0.4, 0.4)
            )
            d_fbk = _encode_bench_tick_entities(
                df0, dp0, df1, dp1, (xd, yd), (dx_d, dy_d), 1.0, (0.4, 0.4)
            )

            t_pack = _window_to_tensors(
                [(d_arr, d_fbk), (c_arr, zero_pair)],
                [(dx_d, dy_d, 1.0), (0.0, 0.0, 0.0)],
                supervise_from=1,
                time_jump_at=1 if use_discontinuous_time_jump else None,
            )
            pred_dx = float(predict_first_dx_fn(t_pack, has_demo=True))
            # Match sign of predicted horizontal step against target object side
            pred_sign = 1.0 if pred_dx >= 0.0 else -1.0
            dir_ok = pred_sign * tgt_pos_curr[0] > 0.0
            first_step_hits += int(dir_ok)
            pair_ok = pair_ok and dir_ok

            if predict_xy_fn is not None:
                # 4-step bounded rollout from initial ee using predicted (dx, dy)
                cur_ee = ee
                for _ in range(4):
                    c_step = _encode_bench_tick_entities(
                        cf0, cp0, cf1, cp1, cur_ee, (0.0, 0.0), 0.0, (0.7, 0.2)
                    )
                    step_pack = _window_to_tensors(
                        [(d_arr, d_fbk), (c_step, zero_pair)],
                        [(dx_d, dy_d, 1.0), (0.0, 0.0, 0.0)],
                        supervise_from=1,
                        time_jump_at=1 if use_discontinuous_time_jump else None,
                    )
                    sdx, sdy = predict_xy_fn(step_pack, has_demo=True)
                    step_len = math.hypot(sdx, sdy)
                    if step_len > 0.25:
                        scale = 0.25 / step_len
                        sdx, sdy = sdx * scale, sdy * scale
                    cur_ee = (cur_ee[0] + sdx, cur_ee[1] + sdy)
                    if math.hypot(cur_ee[0] - tgt_pos_curr[0], cur_ee[1] - tgt_pos_curr[1]) <= 0.06:
                        full_traj_hits += 1
                        break

        pair_both_hits += int(pair_ok)

    first_rate = round(first_step_hits / n_trials, 4)
    return {
        "swapped_continuous_arc_follow_rate": first_rate,
        "first_step_direction_rate": first_rate,
        "counter_demo_pair_switch_rate": round(pair_both_hits / n_pairs, 4),
        "full_trajectory_reach_rate": (
            round(full_traj_hits / n_trials, 4) if predict_xy_fn is not None else None
        ),
        "n_pairs": n_pairs,
        "n_trials": n_trials,
    }


def _train_opengen_on_windows(
    ds: dict[str, Tensor],
    *,
    scale: str = "small",
    seed: int,
    steps: int = 640,
    batch_size: int = 32,
    lr: float = 9.5e-4,
    use_channel_aug: bool = True,
) -> tuple[GenModel, list[float]]:
    import dataclasses

    torch.manual_seed(seed)
    cfg = make_lab_gen_config(
        scale,  # type: ignore[arg-type]
        horizon=1,
        latency_mean_ms=15.0,
        latency_max_ms=30.0,
        latency_enabled=True,
    )
    cfg = dataclasses.replace(
        cfg,
        loss=dataclasses.replace(cfg.loss, world=0.0, reflex=0.0),
    )
    model = build_lab_gen_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    warmup_steps = 45

    def _lr_fn(st_idx: int) -> float:
        if st_idx < warmup_steps:
            return float(st_idx + 1) / float(warmup_steps)
        if st_idx < int(0.85 * steps):
            return 1.0
        tail = (st_idx - int(0.85 * steps)) / max(1, steps - int(0.85 * steps))
        return 0.5 + 0.5 * 0.5 * (1.0 + math.cos(math.pi * tail))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)

    full_batch = pack_sensorimotor_batch(
        cfg,
        proprio_seq=ds["proprio_seq"],
        proprio_times=ds["proprio_times"],
        query_times=ds["query_times"],
        action_prefixes=ds["action_prefixes"],
        action_targets=ds["action_targets"],
        proprio_At_queries=ds["proprio_at_q"],
    )
    sup_all = ds["supervised_mask"]
    field_names = tuple(full_batch.__dataclass_fields__.keys())
    batch_cls = type(full_batch)

    n = ds["proprio_seq"].shape[0]
    curve: list[float] = []
    model.train()
    for step_i in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        fields = {k: getattr(full_batch, k)[idx] for k in field_names}
        if use_channel_aug:
            sign = torch.where(torch.rand(batch_size, 1, 6) < 0.5, -1.0, 1.0)
            scale_j = 0.80 + 0.40 * torch.rand(batch_size, 1, 6)
            pf = fields["proprio_features"].clone()
            pf[:, :, :6] = (0.5 + (pf[:, :, :6] - 0.5) * sign * scale_j).clamp(0.0, 1.0)
            pfast = fields["proprio_fast"].clone()
            pfast[:, :, :, :6] = (
                0.5 + (pfast[:, :, :, :6] - 0.5) * sign.unsqueeze(2) * scale_j.unsqueeze(2)
            ).clamp(0.0, 1.0)
            fields["proprio_features"] = pf
            fields["proprio_fast"] = pfast
            fields["frames"] = render_topdown_rgb_8x8(pf[:, [0, 1]])

        batch = batch_cls(**fields)
        opt.zero_grad()
        loss, metrics = compute_opengen_training_loss(
            model, batch, supervised_mask=sup_all[idx]
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step_i % 80 == 0 or step_i == steps - 1:
            curve.append(round(metrics["action_cfm"], 5))
    return model, curve


def _make_opengen_dx_fn(model: GenModel):
    model.eval()

    @torch.no_grad()
    def _fn(t_pack: dict[str, Tensor], has_demo: bool = True) -> float:
        _ = has_demo
        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=t_pack["proprio_seq"].unsqueeze(0),
            proprio_times=t_pack["proprio_times"].unsqueeze(0),
            query_times=t_pack["query_times"].unsqueeze(0),
            action_prefixes=t_pack["action_prefixes"].unsqueeze(0),
            action_targets=t_pack["action_targets"].unsqueeze(0),
            proprio_At_queries=t_pack["proprio_at_q"].unsqueeze(0),
        )
        chunks, _ = predict_opengen_chunks(
            model, batch, delta_s=0.015, flow_steps=4, noise_scale=0.0
        )
        return float(chunks[0, -1, 0, 0].item())

    return _fn


def _agg_metrics(rows: list[dict[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4),
            "per_seed": [round(v, 4) for v in vals],
        }
    return out


def run_experiment_004(
    out_dir: Path,
    seeds: tuple[int, ...] = (301, 302, 303),
    stage: str = "all",
) -> dict[str, Any]:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "exp004_summary.json"

    if summary_path.exists() and stage != "all":
        summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "experiment_id": "exp_004_task03_training_experiences",
            "seeds": list(seeds),
            "wall_seconds": 0.0,
            "wall_seconds_by_stage": {},
            "generative_source_note": (
                "Simulated continuous multi-tray conveyor streams (8 consecutive trays per "
                "recording with continuous ambient lighting and smooth drift of home staging "
                "pose, sliced into 4-tray windows at random phase offsets without task labels "
                "or prompt tags). Not independent episodes pasted together, and not real-world "
                "human wearable video; conclusions apply to controlled continuous multi-tray "
                "sensorimotor streams."
            ),
        }

    # 1. Main A / B / C / D Comparison (32 tasks x 44 windows = 1408 windows, identical budget).
    if stage in ("all", "abcd", "abcd_ab", "abcd_cd"):
        t_s = time.perf_counter()
        abcd_data, abcd_diag, _, holdout_arch = build_abcd_datasets(
            n_train_tasks=32, windows_per_task=44, seed=20261213
        )
        if stage == "abcd_ab":
            target_groups = ("A_explicit_paired", "B_continuous_window")
        elif stage == "abcd_cd":
            target_groups = ("C_broken_early_corr", "D_spliced_same_task")
        else:
            target_groups = tuple(abcd_data.keys())

        abcd_comp = dict(summary.get("abcd_comparison", {}))
        abcd_curves = dict(summary.get("abcd_training_loss_curves", {}))

        for g_name in target_groups:
            g_ds = abcd_data[g_name]
            g_rows: list[dict[str, float]] = []
            g_curves: list[list[float]] = []
            for s in seeds:
                model, lcurve = _train_opengen_on_windows(
                    g_ds, scale="small", seed=s, steps=640, batch_size=32, lr=9.5e-4
                )
                g_curves.append(lcurve)
                fn = _make_opengen_dx_fn(model)
                ev = evaluate_oneshot_heldout(
                    fn,
                    holdout_arch,
                    seed=55001,
                    n_blocks_per_pair=2,
                    use_discontinuous_time_jump=(g_name == "A_explicit_paired"),
                )
                ev_contig = evaluate_oneshot_heldout(
                    fn, holdout_arch, seed=55001, n_blocks_per_pair=2, use_discontinuous_time_jump=False
                )
                ev["contiguous_clock_overall_acc"] = ev_contig["overall_8cell_acc"]
                g_rows.append(ev)
                if s == seeds[0]:
                    torch.save(model.state_dict(), ckpt_dir / f"{g_name}_seed{s}.pt")
            abcd_comp[g_name] = _agg_metrics(g_rows)
            abcd_curves[g_name] = g_curves
            print(f"  [exp_004/{stage}] finished group {g_name}", flush=True)

        summary["abcd_window_and_boundary_diagnostics"] = abcd_diag
        summary["abcd_comparison"] = abcd_comp
        summary["abcd_training_loss_curves"] = abcd_curves
        summary["wall_seconds_by_stage"][stage] = round(time.perf_counter() - t_s, 3)

    # 2. Fixed-Budget Diversity vs Repetition Sweep on Group B (fixed 1,200 windows total!).
    if stage in ("all", "diversity"):
        t_s = time.perf_counter()
        div_configs = [
            ("low_div_4tasks_x_300", 4, 300),
            ("mid_div_16tasks_x_75", 16, 75),
            ("high_div_48tasks_x_25", 48, 25),
        ]
        diversity_results: dict[str, Any] = {}
        for tag, n_t, w_per_t in div_configs:
            d_sets, _, _, ho_arch = build_abcd_datasets(
                n_train_tasks=n_t, windows_per_task=w_per_t, seed=20261213
            )
            b_ds = d_sets["B_continuous_window"]
            rows = []
            for s in seeds:
                # Note: NO channel augmentation during the diversity sweep so we measure
                # the true raw effect of 4 vs 16 vs 48 distinct training task archetypes!
                m, _ = _train_opengen_on_windows(
                    b_ds,
                    scale="small",
                    seed=s,
                    steps=520,
                    batch_size=32,
                    lr=9.0e-4,
                    use_channel_aug=False,
                )
                rows.append(
                    evaluate_oneshot_heldout(
                        _make_opengen_dx_fn(m),
                        ho_arch,
                        seed=55001,
                        n_blocks_per_pair=2,
                        use_discontinuous_time_jump=False,
                    )
                )
            diversity_results[tag] = {
                "n_tasks": n_t,
                "windows_per_task": w_per_t,
                "total_windows": n_t * w_per_t,
                "metrics": _agg_metrics(rows),
            }
            print(f"  [exp_004/diversity] finished {tag}", flush=True)

        summary["fixed_budget_diversity_vs_repetition_on_group_B"] = diversity_results
        summary["wall_seconds_by_stage"]["diversity"] = round(time.perf_counter() - t_s, 3)

    # 3. Model Scale Sweep (tiny vs small vs large) + 2nd Architecture (CausalGRU on B vs C) + 2nd Task Family!
    if stage in ("all", "scale", "scale_og", "scale_ts", "scale_large", "scale_gru"):
        d_sets_hi, _, _, holdout_arch = build_abcd_datasets(
            n_train_tasks=48, windows_per_task=25, seed=20261213
        )
        scale_results: dict[str, Any] = dict(
            summary.get("scale_and_second_architecture_on_group_B", {})
        )

        if stage in ("all", "scale", "scale_og", "scale_ts", "scale_large"):
            t_s = time.perf_counter()
            high_div_b_ds = d_sets_hi["B_continuous_window"]
            target_scales = (
                ("tiny", "small")
                if stage == "scale_ts"
                else (("large",) if stage == "scale_large" else ("tiny", "small", "large"))
            )
            for sc in target_scales:
                rows = []
                fam2_rows = []
                p_count = 0
                for s in seeds:
                    m, _ = _train_opengen_on_windows(
                        high_div_b_ds,
                        scale=sc,
                        seed=s,
                        steps=600,
                        batch_size=32,
                        lr=7.5e-4 if sc == "large" else 9.5e-4,
                    )
                    p_count = int(count_parameters(m)["total"])
                    fn = _make_opengen_dx_fn(m)
                    rows.append(
                        evaluate_oneshot_heldout(
                            fn,
                            holdout_arch,
                            seed=55001,
                            n_blocks_per_pair=2,
                            use_discontinuous_time_jump=False,
                        )
                    )
                    fam2_rows.append(
                        evaluate_second_task_family_continuous_target(
                            fn, holdout_arch, seed=66001, use_discontinuous_time_jump=False
                        )
                    )
                scale_results[f"opengen_{sc}"] = {
                    "total_parameters": p_count,
                    "task01_8cell_heldout": _agg_metrics(rows),
                    "second_family_continuous_arc": _agg_metrics(fam2_rows),
                }
                print(f"  [exp_004/{stage}] finished scale {sc}", flush=True)
            summary["wall_seconds_by_stage"][stage] = round(time.perf_counter() - t_s, 3)

        if stage in ("all", "scale", "scale_gru"):
            t_s = time.perf_counter()
            for g_key, out_key in (
                ("B_continuous_window", "second_arch_causal_gru_group_B"),
                ("C_broken_early_corr", "second_arch_causal_gru_group_C"),
            ):
                gru_ds = d_sets_hi[g_key]
                gru_rows = []
                gru_fam2 = []
                gru_params = 0
                for s in seeds:
                    torch.manual_seed(s)
                    gru = CausalSensorimotorGRU(hidden=128)
                    gru_params = sum(p.numel() for p in gru.parameters())
                    opt = torch.optim.AdamW(gru.parameters(), lr=1.5e-3, weight_decay=1e-4)
                    n_w = gru_ds["proprio_seq"].shape[0]
                    gru.train()
                    for _ in range(600):
                        idx = torch.randint(0, n_w, (48,))
                        p_b = gru_ds["proprio_seq"][idx].clone()
                        sign = torch.where(torch.rand(48, 1, 6) < 0.5, -1.0, 1.0)
                        scale_j = 0.80 + 0.40 * torch.rand(48, 1, 6)
                        p_b[:, :, :6] = (0.5 + (p_b[:, :, :6] - 0.5) * sign * scale_j).clamp(0.0, 1.0)
                        pred = gru(p_b, gru_ds["action_prefixes"][idx])
                        tgt = gru_ds["action_targets"][idx, :, 0, :]
                        opt.zero_grad()
                        F.mse_loss(pred, tgt).backward()
                        opt.step()

                    gru.eval()

                    @torch.no_grad()
                    def _gru_dx(t_pack: dict[str, Tensor], has_demo: bool = True, _g=gru) -> float:
                        _ = has_demo
                        out = _g(
                            t_pack["proprio_seq"].unsqueeze(0),
                            t_pack["action_prefixes"].unsqueeze(0),
                        )
                        return float(out[0, -1, 0].item())

                    gru_rows.append(
                        evaluate_oneshot_heldout(
                            _gru_dx,
                            holdout_arch,
                            seed=55001,
                            n_blocks_per_pair=2,
                            use_discontinuous_time_jump=False,
                        )
                    )
                    gru_fam2.append(
                        evaluate_second_task_family_continuous_target(
                            _gru_dx, holdout_arch, seed=66001, use_discontinuous_time_jump=False
                        )
                    )

                scale_results[out_key] = {
                    "total_parameters": gru_params,
                    "task01_8cell_heldout": _agg_metrics(gru_rows),
                    "second_family_continuous_arc": _agg_metrics(gru_fam2),
                }
                print(f"  [exp_004/scale_gru] finished {out_key}", flush=True)
            summary["wall_seconds_by_stage"]["scale_gru"] = round(time.perf_counter() - t_s, 3)

        summary["scale_and_second_architecture_on_group_B"] = scale_results

    summary["wall_seconds"] = round(
        sum(float(v) for v in summary["wall_seconds_by_stage"].values())
        if summary.get("wall_seconds_by_stage")
        else (time.perf_counter() - t0),
        3,
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 004 (Task 03 Training Experiences A/B/C/D).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp_004_task03_training_experiences"),
    )
    parser.add_argument(
        "--stage",
        choices=[
            "all",
            "abcd",
            "abcd_ab",
            "abcd_cd",
            "diversity",
            "scale",
            "scale_og",
            "scale_ts",
            "scale_large",
            "scale_gru",
        ],
        default="all",
    )
    args = parser.parse_args()
    summary = run_experiment_004(args.out_dir, stage=args.stage)
    print(f"[exp_004/{args.stage}] total recorded wall_seconds={summary['wall_seconds']:.2f}s")
    if "abcd_comparison" in summary and args.stage in ("all", "abcd", "abcd_ab", "abcd_cd"):
        print("Boundary jumps:", summary["abcd_window_and_boundary_diagnostics"]["boundary_jump_l2_mean"])
        print("\nA / B / C / D Held-Out One-Shot Comparison:")
        for g, m in summary["abcd_comparison"].items():
            print(
                f"  {g:<24} Same={m['same_layout_acc']['mean']:.3f}  "
                f"Swap={m['swapped_layout_acc']['mean']:.3f}  "
                f"All8={m['overall_8cell_acc']['mean']:.3f}  "
                f"ContigClock={m['contiguous_clock_overall_acc']['mean']:.3f}  "
                f"DemoSwitch2x={m['same_scene_counter_demo_both_correct']['mean']:.3f}  "
                f"NoDemo={m['no_demo_acc']['mean']:.3f}"
            )
    if "fixed_budget_diversity_vs_repetition_on_group_B" in summary and args.stage in ("all", "diversity"):
        print("\nGroup B Fixed-Budget Diversity vs Repetition (1200 windows):")
        for tag, d in summary["fixed_budget_diversity_vs_repetition_on_group_B"].items():
            m = d["metrics"]
            print(
                f"  {tag:<26} Swap={m['swapped_layout_acc']['mean']:.3f}  "
                f"All8={m['overall_8cell_acc']['mean']:.3f}  "
                f"DemoSwitch2x={m['same_scene_counter_demo_both_correct']['mean']:.3f}"
            )
    if "scale_and_second_architecture_on_group_B" in summary and args.stage in (
        "all",
        "scale",
        "scale_og",
        "scale_ts",
        "scale_large",
        "scale_gru",
    ):
        print("\nGroup B Model Scale & 2nd Architecture Cross-Check:")
        for tag, d in summary["scale_and_second_architecture_on_group_B"].items():
            m = d["task01_8cell_heldout"]
            f2 = d["second_family_continuous_arc"]["swapped_continuous_arc_follow_rate"]
            print(
                f"  {tag:<28} params={d['total_parameters']:<8d} "
                f"All8={m['overall_8cell_acc']['mean']:.3f}  "
                f"Fam2Arc={f2['mean']:.3f}"
            )


if __name__ == "__main__":
    main()
