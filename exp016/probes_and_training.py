"""Exp016 VRAM-resident T3a training, targeted physical probes, and 50 Hz latency benchmarking.

Includes:
  1. Cached tensorized dataset builder (`build_or_load_task_tensor_cache`) eliminating CPU DataLoader
     bottlenecks during 60-epoch training on RTX A6000.
  2. `train_and_eval_exp016_unit`: dual-view T3a training with deterministic fixed-width IEEE FP32
     `val_select` checkpoint selection and frozen evaluation on `test_confirm_016` (`S0..S9` +
     non-truncating `S8_dup4x_cap432` + `10..400ms` vision delay scan).
  3. `evaluate_interframe_impulse_probe`: paired `(ep+, ep-)` episodes sharing the exact same
     latest visual frame before opposite short velocity impulses observed by 50 Hz proprio/wrist.
     Verifies Oracle action divergence and measures recovery time, overshoot/error, and `sr_corrected`.
  4. `evaluate_grasp_longcarry_probe`: 48 Grasp episodes requiring horizontal transport `>= 75 mm`
     (plus a mid-episode goal shift variant) so vertical-only lift cannot satisfy success.
  5. `benchmark_single_sample_latency`: `B=1` GPU wall-clock P50/P95/P99 latency vs 50 Hz (20 ms).
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp015.contracts import (
    FULL_STATE_DIM,
    SENSOR_DIM,
    count_parameters,
    forward_exp015_model,
    task_model_out_dim,
)
from exp015.env_and_scorers import (
    PERTURBATION_BY_ID,
    PERTURBATION_CONDITIONS_EXP015,
    PHASE1_VAL_CONDITION_IDS,
    Exp015ArmWorkcell,
    Exp015AsyncImitationDataset,
    Exp015SensorCondition,
    Exp015SensorQueue,
    collect_exp015_demonstrations,
    make_vision_delay_scan_conditions,
)
from exp016 import NONTRUNC_DUP4X_PAD_LEN, STANDARD_PAD_LEN
from exp016.checkpoints_and_splits import (
    collate_exp016_fixed_width,
    evaluate_closed_loop_exp016,
    file_sha256,
    get_exp016_initial_state_seeds,
    precision_context,
    state_dict_sha256,
)
from exp016.models import build_exp016_model


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _pack_dataset_to_tensors(ds: Exp015AsyncImitationDataset, fixed_pad_len: int = STANDARD_PAD_LEN) -> dict[str, torch.Tensor]:
    """Pack all dual-view dataset items into single contiguous fixed-width CPU tensors (<20 MB/task)."""
    items = [ds[i] for i in range(len(ds))]
    bsz = len(items)
    d_out = int(items[0]["q_targets"].shape[-1])
    n_q = int(items[0]["q_times"].shape[0])

    def _alloc() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.zeros((bsz, fixed_pad_len), dtype=torch.float32),
            torch.zeros((bsz, fixed_pad_len), dtype=torch.float32),
            torch.zeros((bsz, fixed_pad_len, SENSOR_DIM), dtype=torch.float32),
            torch.zeros((bsz, fixed_pad_len), dtype=torch.int64),
            torch.zeros((bsz, fixed_pad_len), dtype=torch.float32),
            torch.zeros((bsz, fixed_pad_len), dtype=torch.bool),
        )

    t1, ta1, v1, s1, w1, m1 = _alloc()
    t2, ta2, v2, s2, w2, m2 = _alloc()
    qt = torch.zeros((bsz, n_q), dtype=torch.float32)
    qy = torch.zeros((bsz, n_q, d_out), dtype=torch.float32)

    for b, it in enumerate(items):
        n1 = len(it["times"])
        if n1 > 0:
            if n1 > fixed_pad_len:
                raise ValueError(f"View1 length {n1} > fixed_pad_len={fixed_pad_len}")
            t1[b, :n1] = torch.from_numpy(np.asarray(it["times"], dtype=np.float32))
            ta1[b, :n1] = torch.from_numpy(np.asarray(it.get("arrival_times", it["times"]), dtype=np.float32))
            v1[b, :n1] = torch.from_numpy(np.asarray(it["vals"], dtype=np.float32))
            s1[b, :n1] = torch.from_numpy(np.asarray(it["source_ids"], dtype=np.int64))
            w1[b, :n1] = torch.from_numpy(np.asarray(it["weights"], dtype=np.float32))
            m1[b, :n1] = True
        if "pair_times" in it:
            n2 = len(it["pair_times"])
            if n2 > 0:
                if n2 > fixed_pad_len:
                    raise ValueError(f"View2 length {n2} > fixed_pad_len={fixed_pad_len}")
                t2[b, :n2] = torch.from_numpy(np.asarray(it["pair_times"], dtype=np.float32))
                ta2[b, :n2] = torch.from_numpy(np.asarray(it.get("pair_arrival_times", it["pair_times"]), dtype=np.float32))
                v2[b, :n2] = torch.from_numpy(np.asarray(it["pair_vals"], dtype=np.float32))
                s2[b, :n2] = torch.from_numpy(np.asarray(it["pair_source_ids"], dtype=np.int64))
                w2[b, :n2] = torch.from_numpy(np.asarray(it["pair_weights"], dtype=np.float32))
                m2[b, :n2] = True
        qt[b] = torch.from_numpy(np.asarray(it["q_times"], dtype=np.float32))
        qy[b] = torch.from_numpy(np.asarray(it["q_targets"], dtype=np.float32))

    return {
        "times": t1,
        "arrival_times": ta1,
        "vals": v1,
        "source_ids": s1,
        "weights": w1,
        "valid_mask": m1,
        "pair_times": t2,
        "pair_arrival_times": ta2,
        "pair_vals": v2,
        "pair_source_ids": s2,
        "pair_weights": w2,
        "pair_valid_mask": m2,
        "q_times": qt,
        "q_targets": qy,
    }


def build_or_load_task_tensor_cache(
    task: str,
    cache_dir: Path,
    n_train_eps: int = 220,
    n_val_eps: int = 32,
    windows_per_ep: int = 20,
    dart_noise_std: float = 0.14,
    dataset_seed: int = 20261229,
    n_sim_workers: int = 8,
) -> Path:
    """Build deterministic VRAM-ready tensor cache once per task (`train` + `val_select`)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{task}_tr{n_train_eps}_va{n_val_eps}_w{windows_per_ep}_s{dataset_seed}.pt"
    if cache_path.exists():
        return cache_path

    print(f"[Exp016 Cache] Building {cache_path.name} (workers={n_sim_workers})...", flush=True)
    tr_eps = collect_exp015_demonstrations(task, "train", n_train_eps, dart_noise_std=dart_noise_std, n_sim_workers=n_sim_workers)
    va_eps = collect_exp015_demonstrations(task, "val_select", n_val_eps, dart_noise_std=0.0, n_sim_workers=n_sim_workers)
    tr_ds = Exp015AsyncImitationDataset(tr_eps, seed=dataset_seed, windows_per_ep=windows_per_ep, paired_view=True, n_sim_workers=n_sim_workers)
    va_ds = Exp015AsyncImitationDataset(va_eps, seed=dataset_seed + 1, windows_per_ep=windows_per_ep, paired_view=False, n_sim_workers=n_sim_workers)
    bundle = {
        "task": task,
        "train": _pack_dataset_to_tensors(tr_ds, STANDARD_PAD_LEN),
        "val": _pack_dataset_to_tensors(va_ds, STANDARD_PAD_LEN),
    }
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(bundle, tmp)
    tmp.replace(cache_path)
    return cache_path


def _slice_batch(tensors: dict[str, torch.Tensor], idx: torch.Tensor, view2: bool = False) -> dict[str, torch.Tensor]:
    if not view2:
        return {
            "times": tensors["times"][idx],
            "arrival_times": tensors["arrival_times"][idx],
            "vals": tensors["vals"][idx],
            "source_ids": tensors["source_ids"][idx],
            "weights": tensors["weights"][idx],
            "valid_mask": tensors["valid_mask"][idx],
            "q_times": tensors["q_times"][idx],
            "q_targets": tensors["q_targets"][idx],
        }
    return {
        "times": tensors["pair_times"][idx],
        "arrival_times": tensors["pair_arrival_times"][idx],
        "vals": tensors["pair_vals"][idx],
        "source_ids": tensors["pair_source_ids"][idx],
        "weights": tensors["pair_weights"][idx],
        "valid_mask": tensors["pair_valid_mask"][idx],
        "q_times": tensors["q_times"][idx],
        "q_targets": tensors["q_targets"][idx],
    }


@torch.no_grad()
def evaluate_interframe_impulse_probe(
    model: nn.Module,
    task: str,
    device: torch.device,
    n_pairs: int = 24,
    vision_delay_ms: int = 250,
    impulse_step: int = 30,
    impulse_vel_mag: float = 0.28,
) -> dict[str, Any]:
    """Paired `(ep+, ep-)` inter-frame disturbance probe (PDF P6-03 green box).

    Protocol:
      1. Both episodes share the exact same initial state and exact same latest visual frame
         at `t_impulse = impulse_step * dt_ctrl` (vision delayed by `vision_delay_ms`).
      2. At `t_impulse`, apply opposite short velocity impulses `(+dv, -dv)` on the arm/object
         so 50 Hz proprio/wrist observe the divergence BEFORE the next delayed visual frame arrives.
      3. Verify that Oracle ideal action genuinely differs between `ep+` and `ep-`.
      4. Compare recovery time, max overshoot/error, and `sr_corrected`.
    """
    d_out = task_model_out_dim(task)
    seeds = get_exp016_initial_state_seeds(task, "interframe_impulse_016", n_pairs)
    cond = Exp015SensorCondition(
        cond_id=f"IF_Delay{vision_delay_ms}ms",
        rates_hz=(50.0, 4.0, 50.0),
        sampling_mode="periodic_jitter",
        delays_mean_s=(0.010, vision_delay_ms / 1000.0, 0.010),
        delays_lognorm_std=(0.0, 0.0, 0.0),
        order_mode="arrival",
        perturbed_variable=f"interframe_opposite_impulse_{vision_delay_ms}ms",
    )

    def _inject_impulse(env_w: Exp015ArmWorkcell, sign: float) -> None:
        d = env_w._env.data
        if task == "push":
            d.qvel[5] += sign * impulse_vel_mag  # lateral puck impulse
            d.qvel[0] += sign * 0.18  # coupled wrist/base impulse observed by 50Hz proprio/wrist
        else:
            d.qvel[0] += sign * 0.45  # lateral base yaw impulse observed by 50Hz proprio/wrist
            d.qvel[1] += -sign * 0.18
        env_w._env.mujoco.mj_forward(env_w._env.model, d)

    # First verify Oracle ideal actions diverge between + and - branches over blind inter-frame steps
    oracle_action_diffs: list[float] = []
    for ep_seed in seeds[:8]:
        ep_p, ep_m = Exp015ArmWorkcell(task), Exp015ArmWorkcell(task)
        ep_p.reset_episode(ep_seed)
        ep_m.reset_episode(ep_seed)
        for st in range(impulse_step + 5):
            if st == impulse_step:
                _inject_impulse(ep_p, +1.0)
                _inject_impulse(ep_m, -1.0)
            sp_p = ep_p.read_physical_snapshot()
            sp_m = ep_m.read_physical_snapshot()
            if (impulse_step + 1) <= st <= (impulse_step + 4):
                ap = ep_p.expert_action_delta_q(sp_p)
                am = ep_m.expert_action_delta_q(sp_m)
                oracle_action_diffs.append(float(np.linalg.norm(ap - am)))
            ep_p.apply_action_to_ctrl(ep_p.expert_action_delta_q(sp_p))
            ep_m.apply_action_to_ctrl(ep_m.expert_action_delta_q(sp_m))
            for _ in range(ep_p.substeps):
                ep_p.step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=False)
                ep_m.step_substep(include_full_state=False, include_jacp_arm=False, need_ee_vel=False)

    # Evaluate frozen policy on paired (ep+, ep-)
    model.eval()
    total_b = 2 * n_pairs
    envs = [Exp015ArmWorkcell(task) for _ in range(total_b)]
    queues = [Exp015SensorQueue(cond, seed=seeds[i % n_pairs] + 999) for i in range(total_b)]
    hists: list[list[dict[str, np.ndarray]]] = []
    batch_items: list[dict[str, Any]] = []
    qt0 = np.array([0.0], dtype=np.float64)
    dummy_qy = np.zeros((1, d_out), dtype=np.float32)

    for slot in range(total_b):
        s0 = envs[slot].reset_episode(seeds[slot % n_pairs])
        queues[slot].ingest_snapshot(0.0, s0)
        tc, ta, va, sa, wa = queues[slot].query_causal_window(0.0)
        hists.append([s0])
        batch_items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt0, "q_targets": dummy_qy})

    n_ctrl = envs[0].n_ctrl_steps
    dt_ctrl, dt_sim, substeps = envs[0].dt_ctrl, envs[0].dt_sim, envs[0].substeps
    act_diffs_window: list[float] = []
    vis_frame_identical_count = 0

    with precision_context(True):
        for step in range(n_ctrl):
            if step == impulse_step:
                for i in range(n_pairs):
                    _inject_impulse(envs[i], +1.0)
                    _inject_impulse(envs[n_pairs + i], -1.0)
            b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width(batch_items, STANDARD_PAD_LEN).items()}
            pred, _, _ = forward_exp015_model(model, b_dev)
            outs = pred[:, 0, :].to(torch.float32).cpu().numpy()

            # Check identical latest visual frame & policy action divergence over blind inter-frame steps
            if (impulse_step + 1) <= step <= (impulse_step + 4):
                if step == impulse_step + 1:
                    for i in range(n_pairs):
                        it_p, it_m = batch_items[i], batch_items[n_pairs + i]
                        vp = it_p["vals"][it_p["source_ids"] == 1]
                        vm = it_m["vals"][it_m["source_ids"] == 1]
                        if len(vp) > 0 and len(vm) > 0 and np.allclose(vp[-1], vm[-1], atol=1e-6):
                            vis_frame_identical_count += 1
                ap = outs[:n_pairs, FULL_STATE_DIM:]
                am = outs[n_pairs:, FULL_STATE_DIM:]
                act_diffs_window.append(float(np.mean(np.linalg.norm(ap - am, axis=-1))))

            t_next = (step + 1) * dt_ctrl
            qt_next = np.array([t_next], dtype=np.float64)
            base_t = step * dt_ctrl
            for slot in range(total_b):
                envs[slot].apply_action_to_ctrl(outs[slot, FULL_STATE_DIM:])
                for sub in range(substeps):
                    t_sub = base_t + (sub + 1) * dt_sim
                    is_last = (sub + 1) == substeps
                    wf = (t_sub + 1e-9) >= queues[slot].next_sample_t[2]
                    sn = envs[slot].step_substep(include_full_state=is_last, include_jacp_arm=False, need_ee_vel=(is_last or wf))
                    hists[slot].append(sn)
                    queues[slot].ingest_snapshot(t_sub, sn)
                if step + 1 < n_ctrl:
                    tc, ta, va, sa, wa = queues[slot].query_causal_window(t_next)
                    batch_items[slot] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt_next, "q_targets": dummy_qy}

    scores = [envs[s].score_episode(hists[s]) for s in range(total_b)]
    sr_corr = float(np.mean([1.0 if s["sr_corrected"] else 0.0 for s in scores]))
    overshoots_mm = [float(s.get("overpush_m", s.get("overshoot_m", 0.0))) * 1000.0 for s in scores]

    # Recovery time: time after impulse until target error drops < 50mm (Push/Grasp) or stays settled
    rec_times: list[float] = []
    imp_sub = impulse_step * substeps
    for slot in range(total_b):
        hist = hists[slot]
        rt = float((len(hist) - imp_sub) * dt_sim)
        for k in range(imp_sub + 10, len(hist)):
            if task == "push":
                err = float(np.linalg.norm(hist[k]["obj_pos"][:2] - hist[k]["goal_pos"][:2]))
            else:
                err = float(np.linalg.norm(hist[k]["obj_pos"] - hist[k]["goal_pos"]))
            if err < 0.050:
                rt = float((k - imp_sub) * dt_sim)
                break
        rec_times.append(rt)

    return {
        "n_pairs": n_pairs,
        "vision_delay_ms": vision_delay_ms,
        "impulse_step": impulse_step,
        "oracle_action_diff_l2_mean": float(np.mean(oracle_action_diffs)) if oracle_action_diffs else 0.0,
        "oracle_action_diverges": bool(np.mean(oracle_action_diffs) > 0.05) if oracle_action_diffs else False,
        "vis_frame_identical_after_impulse_fraction": float(vis_frame_identical_count / max(n_pairs, 1)),
        "policy_action_diff_l2_after_impulse": float(np.mean(act_diffs_window)) if act_diffs_window else 0.0,
        "sr_corrected": sr_corr,
        "mean_overshoot_mm": float(np.mean(overshoots_mm)),
        "mean_recovery_time_s": float(np.mean(rec_times)),
        "mean_final_err_mm": float(np.mean([float(s["final_err_m"]) * 1000.0 for s in scores])),
    }


@torch.no_grad()
def evaluate_grasp_longcarry_probe(
    model: nn.Module,
    device: torch.device,
    n_episodes: int = 48,
    min_horiz_carry_m: float = 0.075,
    mid_episode_goal_shift: bool = False,
) -> dict[str, Any]:
    """Grasp probe enforcing horizontal transport `>= 75 mm` (+ optional mid-episode goal shift)."""
    seeds = get_exp016_initial_state_seeds("grasp", "grasp_longcarry_016", n_episodes)
    cond = PERTURBATION_BY_ID["S0_nominal"]
    envs = [Exp015ArmWorkcell("grasp") for _ in range(n_episodes)]
    queues = [Exp015SensorQueue(cond, seed=s + 555) for s in seeds]
    hists: list[list[dict[str, np.ndarray]]] = []
    batch_items: list[dict[str, Any]] = []
    qt0 = np.array([0.0], dtype=np.float64)
    dummy_qy = np.zeros((1, 30), dtype=np.float32)

    horiz_mm = []
    for i, s in enumerate(seeds):
        s0 = envs[i].reset_episode(s)
        rng = np.random.default_rng(s + 313)
        cube_xy = s0["obj_pos"][:2]
        ang = float(rng.uniform(-0.8, 0.8))
        dist = float(rng.uniform(min_horiz_carry_m, 0.115))
        gx = float(np.clip(cube_xy[0] + dist * math.cos(ang), 0.18, 0.39))
        gy = float(np.clip(cube_xy[1] + dist * math.sin(ang), -0.22, 0.22))
        gz = float(s0["goal_pos"][2])
        new_goal = np.array([gx, gy, gz], dtype=np.float64)
        envs[i]._env.goal_pos = new_goal
        envs[i]._env.model.site_pos[envs[i]._env.goal_site_id] = new_goal
        envs[i]._env.mujoco.mj_forward(envs[i]._env.model, envs[i]._env.data)
        s0 = envs[i].read_physical_snapshot()
        horiz_mm.append(float(np.linalg.norm(new_goal[:2] - cube_xy)) * 1000.0)

        queues[i].ingest_snapshot(0.0, s0)
        tc, ta, va, sa, wa = queues[i].query_causal_window(0.0)
        hists.append([s0])
        batch_items.append({"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt0, "q_targets": dummy_qy})

    n_ctrl = envs[0].n_ctrl_steps
    shift_step = 90
    model.eval()
    with precision_context(True):
        for step in range(n_ctrl):
            if mid_episode_goal_shift and step == shift_step:
                for i in range(n_episodes):
                    g = envs[i]._env.goal_pos.copy()
                    g[1] = float(np.clip(g[1] + (0.045 if g[1] < 0 else -0.045), -0.24, 0.24))
                    envs[i]._env.goal_pos = g
                    envs[i]._env.model.site_pos[envs[i]._env.goal_site_id] = g
            b_dev = {k: v.to(device) for k, v in collate_exp016_fixed_width(batch_items, STANDARD_PAD_LEN).items()}
            pred, _, _ = forward_exp015_model(model, b_dev)
            outs = pred[:, 0, :].to(torch.float32).cpu().numpy()
            t_next = (step + 1) * envs[0].dt_ctrl
            qt_next = np.array([t_next], dtype=np.float64)
            base_t = step * envs[0].dt_ctrl
            for i in range(n_episodes):
                envs[i].apply_action_to_ctrl(outs[i, FULL_STATE_DIM:])
                for sub in range(envs[0].substeps):
                    t_sub = base_t + (sub + 1) * envs[0].dt_sim
                    is_last = (sub + 1) == envs[0].substeps
                    wf = (t_sub + 1e-9) >= queues[i].next_sample_t[2]
                    sn = envs[i].step_substep(include_full_state=is_last, include_jacp_arm=False, need_ee_vel=(is_last or wf))
                    hists[i].append(sn)
                    queues[i].ingest_snapshot(t_sub, sn)
                if step + 1 < n_ctrl:
                    tc, ta, va, sa, wa = queues[i].query_causal_window(t_next)
                    batch_items[i] = {"times": tc, "arrival_times": ta, "vals": va, "source_ids": sa, "weights": wa, "q_times": qt_next, "q_targets": dummy_qy}

    ep_scores = [envs[i].score_episode(hists[i]) for i in range(n_episodes)]
    return {
        "n_episodes": n_episodes,
        "mid_episode_goal_shift": bool(mid_episode_goal_shift),
        "min_horiz_carry_mm": float(np.min(horiz_mm)),
        "median_horiz_carry_mm": float(np.median(horiz_mm)),
        "sr_corrected": float(np.mean([1.0 if s["sr_corrected"] else 0.0 for s in ep_scores])),
        "s5_carry_rate": float(np.mean([1.0 if s["stages"]["s5_carry"] else 0.0 for s in ep_scores])),
        "s6_hold_rate": float(np.mean([1.0 if s["stages"]["s6_hold_300ms"] else 0.0 for s in ep_scores])),
        "mean_final_err_mm": float(np.mean([float(s["final_err_m"]) * 1000.0 for s in ep_scores])),
    }


@torch.no_grad()
def benchmark_single_sample_latency(
    model: nn.Module,
    device: torch.device,
    seq_len: int = STANDARD_PAD_LEN,
    n_warmup: int = 30,
    n_iters: int = 200,
) -> dict[str, float]:
    """Measure B=1 inference wall-clock latency (P50/P95/P99 ms) against 50 Hz (20 ms) budget."""
    model.eval()
    g = torch.Generator(device="cpu").manual_seed(42)
    t = torch.linspace(0.0, 0.58, seq_len, dtype=torch.float32).unsqueeze(0).to(device)
    batch = {
        "times": t,
        "arrival_times": t + 0.01,
        "vals": torch.randn((1, seq_len, SENSOR_DIM), generator=g).to(device),
        "source_ids": (torch.arange(seq_len) % 3).unsqueeze(0).to(device),
        "weights": torch.full((1, seq_len), 0.01, dtype=torch.float32).to(device),
        "valid_mask": torch.ones((1, seq_len), dtype=torch.bool).to(device),
        "q_times": torch.full((1, 1), 0.60, dtype=torch.float32).to(device),
    }
    with precision_context(True):
        for _ in range(n_warmup):
            forward_exp015_model(model, batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lats_ms: list[float] = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            forward_exp015_model(model, batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            lats_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lats_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
        "meets_50hz_p99": bool(float(np.percentile(arr, 99)) < 20.0),
    }


def train_and_eval_exp016_unit(
    phase: str,
    arch: str,
    scale: str,
    task: str,
    seed: int,
    cache_path: Path,
    work_dir: Path,
    device: torch.device,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1.4e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    action_loss_w: float = 4.0,
    state_loss_w: float = 1.0,
    val_every: int = 5,
    n_val_eval_eps: int = 32,
    n_confirm_eps: int = 48,
    eval_split: str = "test_confirm_016",
    resume: bool = True,
) -> dict[str, Any]:
    """Train one VRAM-resident T3a Exp016 unit and run full frozen confirmation + targeted probes."""
    unit_id = f"{phase}__{task}__{arch}__{scale}__s{seed}"
    unit_dir = work_dir / "units" / phase / unit_id
    unit_dir.mkdir(parents=True, exist_ok=True)
    result_path = unit_dir / "unit_result.json"
    ckpt_best = unit_dir / "ckpt_best.pt"
    if resume and result_path.exists() and ckpt_best.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    _set_all_seeds(seed)
    d_out = task_model_out_dim(task)
    model = build_exp016_model(arch, d_in=SENSOR_DIM, d_out=d_out, scale=scale).to(device)
    n_params = count_parameters(model)

    bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
    tr_gpu = {k: v.to(device, non_blocking=True) for k, v in bundle["train"].items()}
    va_gpu = {k: v.to(device, non_blocking=True) for k, v in bundle["val"].items()}
    n_tr = int(tr_gpu["times"].shape[0])
    n_va = int(va_gpu["times"].shape[0])

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_ep = max(1, (n_tr + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=lr * 0.05)

    val_conds = [PERTURBATION_BY_ID[cid] for cid in PHASE1_VAL_CONDITION_IDS]
    best_val_loss = float("inf")
    best_epoch = 0
    global_step = 0
    gen = torch.Generator(device=device).manual_seed(seed + 1000)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s_i in range(0, n_tr, batch_size):
            idx = perm[s_i : s_i + batch_size]
            b1 = _slice_batch(tr_gpu, idx, view2=False)
            b2 = _slice_batch(tr_gpu, idx, view2=True)
            qy = b1["q_targets"]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                p1, _, _ = forward_exp015_model(model, b1)
                p2, _, _ = forward_exp015_model(model, b2)
                s_loss = 0.5 * (
                    F.mse_loss(p1[:, :, :FULL_STATE_DIM], qy[:, :, :FULL_STATE_DIM])
                    + F.mse_loss(p2[:, :, :FULL_STATE_DIM], qy[:, :, :FULL_STATE_DIM])
                )
                a_loss = 0.5 * (
                    F.mse_loss(p1[:, :, FULL_STATE_DIM:], qy[:, :, FULL_STATE_DIM:])
                    + F.mse_loss(p2[:, :, FULL_STATE_DIM:], qy[:, :, FULL_STATE_DIM:])
                )
                loss = state_loss_w * s_loss + action_loss_w * a_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            global_step += 1

        if ep % val_every == 0 or ep == epochs:
            model.eval()
            va_losses: list[float] = []
            with torch.no_grad(), precision_context(True):
                for v_i in range(0, n_va, batch_size):
                    vidx = torch.arange(v_i, min(v_i + batch_size, n_va), device=device)
                    bv = _slice_batch(va_gpu, vidx, view2=False)
                    pv, _, _ = forward_exp015_model(model, bv)
                    qvy = bv["q_targets"]
                    vl = state_loss_w * F.mse_loss(pv[:, :, :FULL_STATE_DIM], qvy[:, :, :FULL_STATE_DIM]) + action_loss_w * F.mse_loss(
                        pv[:, :, FULL_STATE_DIM:], qvy[:, :, FULL_STATE_DIM:]
                    )
                    va_losses.append(float(vl.item()))
            cur_vl = float(np.mean(va_losses))
            if cur_vl < best_val_loss:
                best_val_loss = cur_vl
                best_epoch = ep
                torch.save(
                    {
                        "unit_id": unit_id,
                        "task": task,
                        "arch": arch,
                        "scale": scale,
                        "seed": seed,
                        "d_out": d_out,
                        "epoch": ep,
                        "global_step": global_step,
                        "best_val_loss": best_val_loss,
                        "model": model.state_dict(),
                    },
                    ckpt_best,
                )

    train_wall_s = time.perf_counter() - t_start
    peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0

    # Reload best val checkpoint strictly for frozen evaluation
    best_obj = torch.load(ckpt_best, map_location=device, weights_only=False)
    model.load_state_dict(best_obj["model"], strict=True)
    model.eval()

    t_eval = time.perf_counter()
    # Closed-loop validation score (val_select, quick reference)
    val_cl, _ = evaluate_closed_loop_exp016(
        model, task, [val_conds[0], val_conds[3]], device, split="val_select", n_eval_episodes=n_val_eval_eps
    )

    # Frozen confirmation on brand-new test_confirm_016 (S0..S9 + vision delay scan)
    std_conds = list(PERTURBATION_CONDITIONS_EXP015) + list(make_vision_delay_scan_conditions())
    confirm_cl, _ = evaluate_closed_loop_exp016(
        model, task, std_conds, device, split=eval_split, n_eval_episodes=n_confirm_eps,
        max_window_events=STANDARD_PAD_LEN, fixed_pad_len=STANDARD_PAD_LEN, strict_fp32=True,
    )
    # Non-truncating S8_dup4x_cap432
    s8_nt, _ = evaluate_closed_loop_exp016(
        model, task, [PERTURBATION_BY_ID["S8_dup_burst_4x"]], device, split=eval_split, n_eval_episodes=n_confirm_eps,
        max_window_events=NONTRUNC_DUP4X_PAD_LEN, fixed_pad_len=NONTRUNC_DUP4X_PAD_LEN, strict_fp32=True,
    )
    confirm_cl["S8_dup_burst_4x_cap432"] = s8_nt["S8_dup_burst_4x"]

    # Targeted physical probes
    if_probe = evaluate_interframe_impulse_probe(model, task, device, n_pairs=24, vision_delay_ms=250)
    longcarry_probe = evaluate_grasp_longcarry_probe(model, device, n_episodes=n_confirm_eps, mid_episode_goal_shift=False) if task == "grasp" else None
    longcarry_shift_probe = evaluate_grasp_longcarry_probe(model, device, n_episodes=n_confirm_eps, mid_episode_goal_shift=True) if task == "grasp" else None
    lat_bench = benchmark_single_sample_latency(model, device, seq_len=STANDARD_PAD_LEN)
    eval_wall_s = time.perf_counter() - t_eval

    # Aggregate summary metrics (for Gate evaluation without episode pseudoreplication)
    s1_to_s9_keys = [
        "S1_freq_vision_5hz", "S2_freq_inverted", "S3_fixed_delay_180ms", "S4_delay_jitter_sorted",
        "S5_pure_ooo_arrival", "S6_poisson_clock", "S7_blackout_600ms", "S8_dup_burst_4x_cap432", "S9_combined",
    ]
    long_delay_keys = ["VDelay_180ms", "VDelay_250ms", "VDelay_400ms"]
    vdelay_all_keys = [c.cond_id for c in make_vision_delay_scan_conditions()]

    rec = {
        "exp": "Exp016",
        "phase": phase,
        "unit_id": unit_id,
        "task": task,
        "arch": arch,
        "scale": scale,
        "seed": int(seed),
        "n_params": int(n_params),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "global_steps": int(global_step),
        "best_val_loss": float(best_val_loss),
        "train_wall_time_s": float(train_wall_s),
        "eval_wall_time_s": float(eval_wall_s),
        "peak_vram_mib": float(peak_vram_mib),
        "checkpoint_path": str(ckpt_best),
        "checkpoint_sha256": file_sha256(ckpt_best),
        "state_dict_sha256": state_dict_sha256(model),
        "eval_split": eval_split,
        "confirm_split_accessed": True,
        "sr_s0": float(confirm_cl["S0_nominal"]["sr_corrected"]),
        "sr_stress_nontrunc_mean": float(np.mean([confirm_cl[k]["sr_corrected"] for k in s1_to_s9_keys])),
        "sr_vdelay_all_mean": float(np.mean([confirm_cl[k]["sr_corrected"] for k in vdelay_all_keys])),
        "sr_long_delay_180_400_mean": float(np.mean([confirm_cl[k]["sr_corrected"] for k in long_delay_keys])),
        "val_closed_loop": val_cl,
        "confirm_closed_loop": confirm_cl,
        "interframe_impulse_probe": if_probe,
        "grasp_longcarry_probe": longcarry_probe,
        "grasp_longcarry_shift_probe": longcarry_shift_probe,
        "latency_b1_a6000": lat_bench,
    }
    tmp_r = result_path.with_suffix(".json.tmp")
    tmp_r.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    tmp_r.replace(result_path)
    return rec
