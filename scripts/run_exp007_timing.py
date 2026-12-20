#!/usr/bin/env python3
"""Paired multi-seed GPU training & batched evaluation runner for exp_007_timing (v2).

Fixes from pilot_s501 v1 diagnostic:
  - Uses exact floor-crossing periodic sampler (zero phase blackout on 5ms/15ms/75Hz)
  - Feeds real prev_action into action_prefix consistently in BOTH training and eval
  - Shared causal planar carriage tracking (dx, dy) across Classical_PI and A/B/C/D
  - Matches D uniform nominal interval (1/170 Hz) to C's nominal window span
  - Batches all n_trials episodes per condition on GPU (B = n_trials) for ~15x faster eval
  - Supports --clean-periodic-train, --save-ckpt-dir, --load-ckpt-dir, and pure learned
    100 Hz local spinal model.reflex (--enable-reflex) with zero hand-written overrides.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opengen_lab.async_contact_sim import (  # noqa: E402
    ACT_SCALE_Z,
    ALL_REPRESENTATIONS,
    DECISION_PERIOD_S,
    EXEC_SUBSTEPS_PER_DECISION,
    MOD_FORCE,
    MOD_POS,
    MOD_PROPRIO,
    NEUTRAL_FRAME_8X8,
    PAD_LEN,
    PAD_X0,
    SUBSTEP_DT_100HZ,
    WINDOW_CAP_AB,
    CausalArrivalBuffer,
    RepresentationName,
    SensorConfig,
    _encode_demo_summary_tokens,
    build_classical_pi_controller,
    build_decision_context,
    clamp_substep_action,
    compute_response_latency_metrics,
    make_learned_async_decision_fn,
    run_async_episode,
    sample_async_scene,
    sample_sensors_at_tick,
    shared_planar_step,
)
from opengen_lab.gen_core import (  # noqa: E402
    ACT_DIM,
    OBS_DIM,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
)
from opengen_lab.task04_contact import FORCE_SCALE  # noqa: E402
from opengen_lab.train_007b import configure_determinism, resolve_device  # noqa: E402


def _build_paired_training_pool(
    n_episodes: int,
    seed: int,
    *,
    dt_s: float = SUBSTEP_DT_100HZ,
    force_period_s: float = 0.010,
    pulse_width_choices_ms: tuple[float, ...] = (20.0, 35.0, 50.0, 75.0),
    delay_choices_ms: tuple[int, ...] = (0, 40, 80, 160, 240),
    clean_periodic: bool = False,
    jitter_train_s: float = 0.010,
    drop_train_prob: float = 0.05,
    history_horizon_s: float | None = None,
) -> dict[RepresentationName, list[dict[str, Any]]]:
    """Generate identical physical worlds & sensor packets across A, B, C, and D."""
    rng = random.Random(seed)
    pools: dict[RepresentationName, list[dict[str, Any]]] = {r: [] for r in ALL_REPRESENTATIONS}
    dt_ratio = dt_s / SUBSTEP_DT_100HZ
    substeps_per_dec = int(round(DECISION_PERIOD_S / dt_s))

    for ep_i in range(n_episodes):
        pw_ms = pulse_width_choices_ms[ep_i % len(pulse_width_choices_ms)]
        delay_ms = delay_choices_ms[ep_i % len(delay_choices_ms)]
        scene, prof, k_demo = sample_async_scene(
            rng, is_test=False, pulse_width_ms=pw_ms, speed_scale=1.0, has_recess=True
        )
        if clean_periodic:
            scfg = SensorConfig(
                force_period_s=force_period_s,
                proprio_period_s=0.020,
                pos_period_s=0.050,
                force_phase_s=0.0,
                proprio_phase_s=0.0,
                pos_phase_s=0.0,
                delay_s=delay_ms / 1000.0,
                jitter_max_s=0.0,
                drop_prob_force=0.0,
                drop_prob_proprio=0.0,
                drop_prob_pos=0.0,
            )
        else:
            scfg = SensorConfig(
                force_period_s=force_period_s,
                proprio_period_s=0.020,
                pos_period_s=0.050,
                force_phase_s=rng.uniform(0.0, force_period_s),
                proprio_phase_s=rng.uniform(0.0, 0.020),
                pos_phase_s=rng.uniform(0.0, 0.050),
                delay_s=delay_ms / 1000.0,
                jitter_max_s=jitter_train_s if ep_i % 3 != 0 else 0.0,
                drop_prob_force=drop_train_prob if ep_i % 4 == 0 else 0.0,
                drop_prob_proprio=drop_train_prob if ep_i % 4 == 0 else 0.0,
                drop_prob_pos=0.0,
            )
        ep_res = run_async_episode(
            scene,
            prof,
            k_demo,
            scfg,
            rng,
            dt_s=dt_s,
            record_for_training=True,
            history_horizon_s=history_horizon_s,
        )
        for sample in ep_res["train_samples"]:
            raw_tgt = sample["target_chunk"]
            tgt_mat = torch.zeros(substeps_per_dec, ACT_DIM, dtype=torch.float32)
            for h in range(substeps_per_dec):
                src_idx = min(len(raw_tgt) - 1, h)
                adx, ady, adz = raw_tgt[src_idx]
                tgt_mat[h, 0] = (adx / dt_ratio) * 250.0
                tgt_mat[h, 1] = (ady / dt_ratio) * 250.0
                tgt_mat[h, 2] = (adz / dt_ratio) * ACT_SCALE_Z
            prev_act = torch.tensor(sample["prev_action"], dtype=torch.float32)
            # Local spinal fast observation sequence (used ONLY by ReflexHead when --enable-reflex; never fed to ActionExpert!)
            sf_list = sample.get("substep_fast") or [sample["local_fast"]]
            odz_list = sample.get("substep_oracle_dz_norm") or [float(tgt_mat[0, 2].item())]
            fast_seq = torch.zeros(substeps_per_dec, OBS_DIM, dtype=torch.float32)
            oracle_dz_seq = torch.zeros(substeps_per_dec, dtype=torch.float32)
            for h in range(substeps_per_dec):
                s_i = min(len(sf_list) - 1, h)
                lf = sf_list[s_i]
                fast_seq[h, 24], fast_seq[h, 27], fast_seq[h, 28], fast_seq[h, 26], fast_seq[h, 29] = lf
                fast_seq[h, 20], fast_seq[h, 21], fast_seq[h, 30] = 1.0, 1.0, 1.0
                oracle_dz_seq[h] = float(odz_list[min(len(odz_list) - 1, h)])

            for rname in ALL_REPRESENTATIONS:
                toks, times, pnow = sample["contexts"][rname]
                pools[rname].append(
                    {
                        "toks": toks,
                        "times": times,
                        "pnow": pnow,
                        "t_decide": float(sample["t_decide"]),
                        "delay_s": float(sample["delay_s"]),
                        "prev_action": prev_act,
                        "fast_seq": fast_seq,
                        "oracle_dz_seq": oracle_dz_seq,
                        "target": tgt_mat,
                    }
                )
    return pools


def _collate_async_batch(
    cfg,
    items: list[dict[str, Any]],
    device: torch.device,
    *,
    use_local_reflex_target: bool = False,
):
    b = len(items)
    max_t = max(len(it["toks"]) for it in items)
    h_len = int(items[0]["target"].shape[0])
    p_seq = torch.zeros(b, max_t, OBS_DIM, dtype=torch.float32)
    p_t = torch.full((b, max_t), -3.5, dtype=torch.float32)
    q_t = torch.zeros(b, 1, dtype=torch.float32)
    pref = torch.zeros(b, 1, 1, ACT_DIM, dtype=torch.float32)
    tgt = torch.zeros(b, 1, h_len, ACT_DIM, dtype=torch.float32)
    p_q = torch.zeros(b, 1, OBS_DIM, dtype=torch.float32)
    ref_tgt = torch.zeros(b, 1, 1, ACT_DIM, dtype=torch.float32)
    frame_seq = NEUTRAL_FRAME_8X8.unsqueeze(0).expand(b, -1, -1, -1, -1).contiguous()
    frame_t = torch.full((b, 1), -2.0, dtype=torch.float32)
    delays = torch.zeros(b, dtype=torch.float32)
    fast_seq_batch = torch.zeros(b, h_len, OBS_DIM, dtype=torch.float32) if use_local_reflex_target else None
    oracle_dz_batch = torch.zeros(b, h_len, dtype=torch.float32) if use_local_reflex_target else None

    for i, it in enumerate(items):
        t_len = len(it["toks"])
        pad = max_t - t_len
        p_seq[i, pad:] = torch.tensor(it["toks"], dtype=torch.float32)
        p_t[i, pad:] = torch.tensor(it["times"], dtype=torch.float32)
        q_t[i, 0] = it["t_decide"]
        pref[i, 0, 0] = it["prev_action"]
        tgt[i, 0] = it["target"]
        # ALWAYS keep p_q strictly causal from arrived packets so ActionExpert sees zero un-delayed leak!
        p_q[i, 0] = torch.tensor(it["pnow"], dtype=torch.float32)
        if use_local_reflex_target and fast_seq_batch is not None and oracle_dz_batch is not None:
            fast_seq_batch[i] = it["fast_seq"]
            oracle_dz_batch[i] = it["oracle_dz_seq"]
        frame_t[i, 0] = it["times"][0]
        delays[i] = it["delay_s"]

    batch = pack_sensorimotor_batch(
        cfg,
        proprio_seq=p_seq,
        proprio_times=p_t,
        query_times=q_t,
        action_prefixes=pref,
        action_targets=tgt,
        proprio_At_queries=p_q,
        frame_seq=frame_seq,
        frame_times=frame_t,
        reflex_targets=ref_tgt,
    ).to(device)
    if use_local_reflex_target and fast_seq_batch is not None and oracle_dz_batch is not None:
        return batch, delays.to(device), fast_seq_batch.to(device), oracle_dz_batch.to(device)
    return batch, delays.to(device)


def _train_one_variant(
    rep: RepresentationName,
    samples: list[dict[str, Any]],
    *,
    device: torch.device,
    seed: int,
    steps: int,
    batch_size: int,
    scale: str = "medium",
    horizon: int = EXEC_SUBSTEPS_PER_DECISION,
    enable_reflex_loss: bool = False,
    lr: float = 1.0e-3,
    save_ckpt: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    configure_determinism(seed, device)
    cfg = make_lab_gen_config(
        scale,  # type: ignore[arg-type]
        horizon=horizon,
        execute_steps=1,
        latency_mean_ms=80.0,
        latency_max_ms=260.0,
        latency_enabled=True,
        context_seconds=28.0,
    )
    # Keep ReflexHead loss strictly decoupled from compute_opengen_training_loss so ActionExpert
    # remains 100% causal at delay delta and ReflexHead learns the true residual on local 0 ms obs.
    cfg = dataclasses.replace(cfg, loss=dataclasses.replace(cfg.loss, world=0.0, reflex=0.0))
    if enable_reflex_loss:
        cfg = dataclasses.replace(cfg, reflex=dataclasses.replace(cfg.reflex, max_magnitude=0.60))

    model = build_lab_gen_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = max(20, steps // 10)

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = (st - warmup) / max(1, steps - warmup)
        return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    n_pool = len(samples)
    sample_rng = random.Random(seed * 97 + 13)
    losses_tail: list[float] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    model.train()

    for step_i in range(steps):
        idxs = [sample_rng.randrange(n_pool) for _ in range(batch_size)]
        collated = _collate_async_batch(
            cfg, [samples[j] for j in idxs], device, use_local_reflex_target=enable_reflex_loss
        )
        if enable_reflex_loss:
            batch, delays, fast_seq_batch, oracle_dz_batch = collated
        else:
            batch, delays = collated
            fast_seq_batch, oracle_dz_batch = None, None
        opt.zero_grad(set_to_none=True)
        cfm_loss, metrics = compute_opengen_training_loss(model, batch, delta=delays)
        if enable_reflex_loss and fast_seq_batch is not None and oracle_dz_batch is not None:
            b_sz = delays.shape[0]
            with torch.no_grad():
                out_det = model(batch, delta=delays)
                cond_det = out_det.action_cond[:, 0]
                pref_det = batch.action_prefix[:, 0]
                a_det = torch.zeros(b_sz, horizon, ACT_DIM, device=device, dtype=cond_det.dtype)
                dt_ode = 0.25
                for k_ode in range(4):
                    s_ode = torch.full((b_sz,), k_ode * dt_ode, device=device, dtype=cond_det.dtype)
                    a_det = a_det + dt_ode * model.expert(a_det, s_ode, cond_det, delays, pref_det)
                planned_seq = model.adapter(
                    a_det.unsqueeze(1), out_det.embodiment, batch.action_valid
                )[:, 0]  # [B, H, ACT_DIM]
                r_cond = torch.cat((out_det.action_hidden[:, 0], out_det.embodiment), dim=-1)
            fast_noisy = fast_seq_batch.clone()
            f_noisy = (
                fast_seq_batch[:, :, 26] * FORCE_SCALE
                + torch.randn_like(fast_seq_batch[:, :, 26]) * 0.12
            ).clamp(min=0.0)
            fast_noisy[:, :, 26] = f_noisy / FORCE_SCALE
            fast_noisy[:, :, 29] = (f_noisy > 0.25).float()
            res_pred, _ = model.reflex(fast_noisy, planned_seq, r_cond, None)
            res_tgt_z = (oracle_dz_batch - planned_seq[:, :, 2]).clamp(-0.60, 0.60)
            ref_loss = (
                F.mse_loss(res_pred[:, :, 2], res_tgt_z)
                + 0.25 * (res_pred[:, :, [0, 1, 3]] ** 2).mean()
                + 1e-3 * (res_pred ** 2).mean()
            )
            loss = cfm_loss + 0.50 * ref_loss
            metrics["reflex"] = float(ref_loss.detach())
        else:
            loss = cfm_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss in {rep} seed={seed} step={step_i}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step_i >= steps - 40:
            losses_tail.append(float(metrics["action_cfm"]))
        if (step_i + 1) % max(200, steps // 3) == 0 or step_i == steps - 1:
            print(
                f"  [train] rep={rep} seed={seed} step={step_i+1}/{steps} "
                f"loss={metrics['action_cfm']:.5f} ref={metrics['reflex']:.5f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(device) / (2**20) if device.type == "cuda" else 0.0
    n_params = sum(p.numel() for p in model.parameters())
    mean_active_tokens = sum(
        sum(1 for r in s["toks"] if r[30] == 1.0) for s in samples[: min(200, len(samples))]
    ) / max(1, min(200, len(samples)))
    seq_len = len(samples[0]["toks"]) if samples else 0

    meta = {
        "parameters": n_params,
        "train_wall_seconds": round(train_s, 3),
        "steps": steps,
        "batch_size": batch_size,
        "final_40step_mean_cfm_loss": round(sum(losses_tail) / max(1, len(losses_tail)), 5),
        "peak_allocated_mib": round(peak_mib, 2),
        "mean_context_tokens": round(mean_active_tokens, 2),
        "padded_seq_tokens": seq_len,
        "approx_trunk_attn_macs_per_dec": round(
            cfg.trunk.n_layers * (seq_len ** 2) * cfg.trunk.d_model, 0
        ),
        "enable_reflex_loss": enable_reflex_loss,
    }
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "meta": meta, "scale": scale, "enable_reflex": enable_reflex_loss}, save_ckpt)
    return model, meta


def _load_model_from_ckpt(
    ckpt_path: Path,
    device: torch.device,
    scale: str,
    enable_reflex: bool,
    *,
    horizon: int = EXEC_SUBSTEPS_PER_DECISION,
):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = make_lab_gen_config(
        scale,  # type: ignore[arg-type]
        horizon=horizon,
        execute_steps=1,
        latency_mean_ms=80.0,
        latency_max_ms=260.0,
        latency_enabled=True,
        context_seconds=28.0,
    )
    cfg = dataclasses.replace(cfg, loss=dataclasses.replace(cfg.loss, world=0.0, reflex=0.0))
    if enable_reflex:
        cfg = dataclasses.replace(cfg, reflex=dataclasses.replace(cfg.reflex, max_magnitude=0.60))
    model = build_lab_gen_model(cfg).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload["meta"]


def _profile_gpu_wall_clock(
    model,
    rep: RepresentationName,
    device: torch.device,
    delay_s: float = 0.040,
    history_horizon_s: float | None = None,
) -> dict[str, float]:
    buf = CausalArrivalBuffer()
    scfg = SensorConfig(delay_s=delay_s)
    rng = random.Random(1)
    for k in range(60):
        sample_sensors_at_tick(
            buf, k * 0.010, 0.010, -0.05, 0.30, -0.006, 0.2, 0.0, 5.0, 0.0, scfg, rng, step_idx=k
        )
    demo_toks = [[0.0] * OBS_DIM for _ in range(9)]
    demo_times = [-2.0 + 0.125 * i for i in range(9)]
    fn = make_learned_async_decision_fn(
        model, rep, device, flow_steps=4, use_reflex=False, history_horizon_s=history_horizon_s
    )
    info = {"delay_s": delay_s, "substeps_per_dec": 5, "dt_s": 0.010, "speed_scale": 1.0}
    times_ms: list[float] = []
    for i in range(25):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn(buf, 0.55, 0.50, demo_toks, demo_times, info)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if i >= 5:
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    return {
        "wall_clock_p50_ms": round(statistics.median(times_ms), 3),
        "wall_clock_p95_ms": round(times_ms[min(len(times_ms) - 1, int(0.95 * len(times_ms)))], 3),
    }


@torch.no_grad()
def evaluate_condition_batched(
    *,
    policy_name: str,
    suite_name: str,
    cond_label: str,
    eval_seed: int,
    n_trials: int,
    sensor_cfg: SensorConfig,
    pulse_width_ms: float,
    speed_scale: float,
    dt_s: float,
    model=None,
    rep: RepresentationName | None = None,
    device: torch.device | None = None,
    use_reflex: bool = False,
    n_coverage_bins: int = 8,
    peak_force_limit_n: float = 15.5,
    history_horizon_s: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run all ``n_trials`` episodes of a condition simultaneously in one GPU batch."""
    substeps_per_dec = int(round(DECISION_PERIOD_S / dt_s))
    dt_ratio = dt_s / SUBSTEP_DT_100HZ

    # Initialize independent episodes with bit-identical RNG per trial_idx across all policies
    envs: list[dict[str, Any]] = []
    for t_i in range(n_trials):
        rng = random.Random(eval_seed + t_i * 1009)
        scene, prof, k_demo = sample_async_scene(
            rng, is_test=True, pulse_width_ms=pulse_width_ms, speed_scale=speed_scale, has_recess=True
        )
        demo_toks, demo_times, demo_pairs = _encode_demo_summary_tokens(
            prof, k_demo, scene.curve_y_amp, rng
        )
        z0, k0 = scene.surface_z_and_k(0.0)
        ee_z0 = z0 - prof(0.0) / k0
        envs.append(
            {
                "rng": rng,
                "scene": scene,
                "prof": prof,
                "demo_toks": demo_toks,
                "demo_times": demo_times,
                "buf": CausalArrivalBuffer(),
                "pi_ctrl": (
                    build_classical_pi_controller(demo_pairs, dt_s=dt_s, speed_scale=speed_scale)
                    if policy_name == "Classical_PI"
                    else None
                ),
                "ee_x": PAD_X0,
                "ee_y": scene.target_y(0.0),
                "ee_z": ee_z0,
                "vel_x": 0.0,
                "vel_z": 0.0,
                "prev_action": [0.0] * ACT_DIM,
                "ab_toks": [],
                "ab_times": [],
                "cur_chunk": [(0.0, 0.0, 0.0)] * substeps_per_dec,
                "chunk_ptr": 0,
                "t_prev_decide": -1e-6,
                "tick_log": [],
                "force_sq_errs": [],
                "path_y_errs": [],
                "peak_force": 0.0,
                "bin_obs": [0] * n_coverage_bins,
                "bin_expected": [0] * n_coverage_bins,
                "bin_contact": [0] * n_coverage_bins,
                "age_force_decide": [],
                "age_force_exec": [],
                "n_tokens": [],
                "total_substeps": int(round(scene.duration_s / dt_s)),
                "last_trunk_hidden": None,
                "last_emb": None,
                "last_plan_dz": 0.0,
            }
        )

    max_substeps = max(e["total_substeps"] for e in envs)
    reflex_calls = 0
    reflex_state = None
    frame_seq_batch = None
    if model is not None and device is not None:
        model.eval()
        frame_seq_batch = NEUTRAL_FRAME_8X8.unsqueeze(0).expand(n_trials, -1, -1, -1, -1).contiguous().to(device)
        h_cfg = model.cfg.action_space.horizon

    for step_idx in range(max_substeps):
        t_now = step_idx * dt_s
        for e in envs:
            if step_idx >= e["total_substeps"]:
                continue
            s_now = (e["ee_x"] - PAD_X0) / PAD_LEN
            z_surf, k_loc = e["scene"].surface_z_and_k(s_now)
            f_true = k_loc * max(0.0, z_surf - e["ee_z"])
            e["peak_force"] = max(e["peak_force"], f_true)
            e["f_true_cur"] = f_true
            sample_sensors_at_tick(
                e["buf"],
                t_now,
                dt_s,
                e["ee_x"],
                e["ee_y"],
                e["ee_z"],
                e["vel_x"],
                e["vel_z"],
                f_true,
                e["scene"].curve_y_amp,
                sensor_cfg,
                e["rng"],
                step_idx=step_idx,
            )

        if step_idx % substeps_per_dec == 0:
            t_decide = t_now
            if policy_name == "Classical_PI":
                for e in envs:
                    lf = e["buf"].latest_by_modality(t_decide)[MOD_FORCE]
                    if lf is not None:
                        e["age_force_decide"].append((t_decide - lf.t_sample) * 1000.0)
                    e["n_tokens"].append(0)
                    e["cur_chunk"] = e["pi_ctrl"](e["buf"], t_decide, substeps_per_dec)
                    e["chunk_ptr"] = 0
                    e["t_prev_decide"] = t_decide
            else:
                assert model is not None and rep is not None and device is not None
                toks_list, times_list, pnow_list, pref_list, ft_list = [], [], [], [], []
                for e in envs:
                    lf = e["buf"].latest_by_modality(t_decide)[MOD_FORCE]
                    if lf is not None:
                        e["age_force_decide"].append((t_decide - lf.t_sample) * 1000.0)
                    toks, times, pnow, ages = build_decision_context(
                        rep,
                        e["demo_toks"],
                        e["demo_times"],
                        e["buf"],
                        t_decide,
                        e["t_prev_decide"],
                        sensor_cfg.delay_s,
                        ab_history_toks=e["ab_toks"],
                        ab_history_times=e["ab_times"],
                        history_horizon_s=history_horizon_s,
                        dt_s=dt_s,
                    )
                    if rep in ("A_uniform_20hz_latest", "B_window_20hz_causal_agg"):
                        keep_ab = (int(round(history_horizon_s / DECISION_PERIOD_S)) + 2) if history_horizon_s is not None else WINDOW_CAP_AB
                        e["ab_toks"].append(toks[-1])
                        e["ab_times"].append(times[-1])
                        del e["ab_toks"][:-keep_ab]
                        del e["ab_times"][:-keep_ab]
                    e["n_tokens"].append(int(ages["n_active_tokens"]))
                    toks_list.append(toks)
                    times_list.append(times)
                    pnow_list.append(pnow)
                    pref_list.append([[e["prev_action"]]])
                    ft_list.append([e["demo_times"][0]])

                p_seq = torch.tensor(toks_list, dtype=torch.float32, device=device)
                p_t = torch.tensor(times_list, dtype=torch.float32, device=device)
                q_t = torch.full((n_trials, 1), t_decide, dtype=torch.float32, device=device)
                pref = torch.tensor(pref_list, dtype=torch.float32, device=device)
                dummy_tgt = torch.zeros(n_trials, 1, h_cfg, ACT_DIM, dtype=torch.float32, device=device)
                p_q = torch.tensor(pnow_list, dtype=torch.float32, device=device).unsqueeze(1)
                frame_t = torch.tensor(ft_list, dtype=torch.float32, device=device)
                batch = pack_sensorimotor_batch(
                    model.cfg,
                    proprio_seq=p_seq,
                    proprio_times=p_t,
                    query_times=q_t,
                    action_prefixes=pref,
                    action_targets=dummy_tgt,
                    proprio_At_queries=p_q,
                    frame_seq=frame_seq_batch,
                    frame_times=frame_t,
                )
                chunks, out = predict_opengen_chunks(
                    model, batch, delta_s=sensor_cfg.delay_s, flow_steps=4, noise_scale=0.0
                )
                pred_cpu = chunks[:, 0].detach().cpu()  # [B, H, 8]
                r_cond_all = torch.cat((out.action_hidden[:, -1], out.embodiment), dim=-1) if use_reflex else None
                if use_reflex:
                    reflex_state = None

                for bi, e in enumerate(envs):
                    dx_nom, dy_nom = shared_planar_step(
                        e["buf"], t_decide, speed_scale, dt_s, substeps_per_dec
                    )
                    acts = []
                    for h in range(substeps_per_dec):
                        idx = min(h, pred_cpu.shape[1] - 1)
                        dz = (float(pred_cpu[bi, idx, 2].item()) / ACT_SCALE_Z) * dt_ratio
                        acts.append((dx_nom, dy_nom, dz))
                    e["cur_chunk"] = acts
                    e["chunk_ptr"] = 0
                    e["t_prev_decide"] = t_decide
                    if use_reflex and r_cond_all is not None:
                        e["r_cond"] = r_cond_all[bi]
                        e["planned_chunk"] = chunks[bi, 0]

        # Optional genuine 100/200 Hz local spinal model.reflex residual (0 ms local sensor age, ZERO hand-coded rules!)
        reflex_dz_batch = [0.0] * n_trials
        if use_reflex and policy_name != "Classical_PI" and model is not None and device is not None:
            reflex_calls += n_trials
            p_fast_rows = []
            planned_rows = []
            r_cond_rows = []
            for e in envs:
                f_local = max(0.0, e["f_true_cur"] + e["rng"].gauss(0.0, sensor_cfg.force_noise_n))
                row = [0.0] * OBS_DIM
                row[24] = e["ee_z"] * 20.0
                row[27] = e["vel_x"] * 20.0
                row[28] = e["vel_z"] * 100.0
                row[26] = f_local / FORCE_SCALE
                row[29] = 1.0 if f_local > 0.25 else 0.0
                row[20], row[21], row[30] = 1.0, 1.0, 1.0
                p_fast_rows.append([row])
                p_idx = min(e["chunk_ptr"], e["planned_chunk"].shape[0] - 1)
                planned_rows.append(e["planned_chunk"][p_idx : p_idx + 1])
                r_cond_rows.append(e["r_cond"])
            pf_t = torch.tensor(p_fast_rows, dtype=torch.float32, device=device)
            pl_t = torch.stack(planned_rows, dim=0)
            rc_t = torch.stack(r_cond_rows, dim=0)
            res_t, reflex_state = model.reflex(pf_t, pl_t, rc_t, reflex_state)
            rdz = (res_t[:, 0, 2] / ACT_SCALE_Z * dt_ratio).detach().cpu().tolist()
            reflex_dz_batch = rdz

        for bi, e in enumerate(envs):
            if step_idx >= e["total_substeps"]:
                continue
            raw_dx, raw_dy, raw_dz = e["cur_chunk"][min(e["chunk_ptr"], len(e["cur_chunk"]) - 1)]
            dx, dy, dz = clamp_substep_action(
                raw_dx, raw_dy, raw_dz + reflex_dz_batch[bi], dt_s=dt_s
            )
            e["chunk_ptr"] += 1

            lf_ex = e["buf"].latest_by_modality(t_now)[MOD_FORCE]
            if lf_ex is not None:
                e["age_force_exec"].append((t_now - lf_ex.t_sample) * 1000.0)

            s_now = (e["ee_x"] - PAD_X0) / PAD_LEN
            in_rec = e["scene"].in_recess(s_now)
            f_tgt = e["prof"](min(1.0, max(0.0, s_now)))
            f_true = e["f_true_cur"]
            if (not in_rec) and (-1e-9 <= s_now <= 1.0 + 1e-9):
                e["force_sq_errs"].append((f_true - f_tgt) ** 2)
            e["path_y_errs"].append(abs(e["ee_y"] - e["scene"].target_y(s_now)))
            if -1e-9 <= s_now <= 1.0 + 1e-9:
                b = min(n_coverage_bins - 1, int(min(1.0, max(0.0, s_now)) * n_coverage_bins))
                e["bin_obs"][b] += 1
                if not in_rec:
                    e["bin_expected"][b] += 1
                    if f_true >= 0.25:
                        e["bin_contact"][b] += 1

            e["tick_log"].append(
                {"t_exec": t_now, "s": s_now, "f_true": f_true, "f_target": f_tgt, "f_err": f_true - f_tgt, "dz": dz}
            )
            e["ee_x"] += dx
            e["ee_y"] += dy
            e["ee_z"] += dz
            e["vel_x"] = dx / dt_s
            e["vel_z"] = dz / dt_s
            e["prev_action"] = [
                (dx / dt_ratio) * 250.0,
                (dy / dt_ratio) * 250.0,
                (dz / dt_ratio) * ACT_SCALE_Z,
                0.0, 0.0, 0.0, 0.0, 0.0,
            ]

    rows: list[dict[str, Any]] = []
    for t_i, e in enumerate(envs):
        s_end = (e["ee_x"] - PAD_X0) / PAD_LEN
        z_end, k_end = e["scene"].surface_z_and_k(s_end)
        f_end = k_end * max(0.0, z_end - e["ee_z"])
        e["peak_force"] = max(e["peak_force"], f_end)
        if -1e-9 <= s_end <= 1.0 + 1e-9:
            b = min(n_coverage_bins - 1, int(min(1.0, max(0.0, s_end)) * n_coverage_bins))
            e["bin_obs"][b] += 1
            if not e["scene"].in_recess(s_end):
                e["bin_expected"][b] += 1
                if f_end >= 0.25:
                    e["bin_contact"][b] += 1
        exp_bins = [b for b in range(n_coverage_bins) if e["bin_expected"][b] > 0]
        cov_bins = sum(1 for b in exp_bins if e["bin_contact"][b] > 0)
        cov = cov_bins / max(1, len(exp_bins))
        rmse = math.sqrt(sum(e["force_sq_errs"]) / max(1, len(e["force_sq_errs"])))
        resp = compute_response_latency_metrics(e["tick_log"], e["scene"], dt_s=dt_s)
        rows.append(
            {
                "policy": policy_name,
                "suite": suite_name,
                "condition": cond_label,
                "trial_idx": t_i,
                "delay_ms": round(sensor_cfg.delay_s * 1000.0, 1),
                "pulse_width_ms": pulse_width_ms,
                "speed_scale": speed_scale,
                "dt_ms": round(dt_s * 1000.0, 2),
                "force_rmse_n": round(rmse, 4),
                "peak_force_n": round(e["peak_force"], 4),
                "peak_violation": int(e["peak_force"] > peak_force_limit_n),
                "contact_bin_coverage": round(cov, 4),
                "unobserved_bins": sum(1 for c in e["bin_obs"] if c == 0),
                "final_progress": round(s_end, 4),
                "max_path_err_m": round(max(e["path_y_errs"]) if e["path_y_errs"] else 0.0, 5),
                "response_detected": int(resp["detected"]),
                "response_latency_ms": resp["latency_ms"],
                "unresponsive": int(resp["unresponsive"]),
                "mean_tokens": round(sum(e["n_tokens"]) / max(1, len(e["n_tokens"])), 2),
                "age_force_decide_ms": round(sum(e["age_force_decide"]) / max(1, len(e["age_force_decide"])), 2),
                "age_force_exec_ms": round(sum(e["age_force_exec"]) / max(1, len(e["age_force_exec"])), 2),
                "fast_spinal_age_ms": 0.0 if (use_reflex and policy_name != "Classical_PI") else -1.0,
                "reflex_calls": reflex_calls,
            }
        )

    lat_vals = sorted(float(r["response_latency_ms"]) for r in rows if r["response_latency_ms"] is not None)
    det_count = sum(r["response_detected"] for r in rows)
    unresp_count = sum(r["unresponsive"] for r in rows)
    agg = {
        "n_trials": n_trials,
        "force_rmse_n": round(statistics.mean(r["force_rmse_n"] for r in rows), 4),
        "peak_force_n": round(statistics.mean(r["peak_force_n"] for r in rows), 4),
        "peak_violation_rate": round(statistics.mean(r["peak_violation"] for r in rows), 4),
        "contact_bin_coverage": round(statistics.mean(r["contact_bin_coverage"] for r in rows), 4),
        "final_progress_mean": round(statistics.mean(r["final_progress"] for r in rows), 4),
        "response_latency_p50_ms": round(statistics.median(lat_vals), 2) if lat_vals else None,
        "response_latency_p95_ms": (
            round(lat_vals[min(len(lat_vals) - 1, int(0.95 * len(lat_vals)))], 2) if lat_vals else None
        ),
        "unresponsive_rate": round(unresp_count / max(1, det_count), 4),
        "mean_tokens": round(statistics.mean(r["mean_tokens"] for r in rows), 2),
        "age_force_decide_ms": round(statistics.mean(r["age_force_decide_ms"] for r in rows), 2),
        "age_force_exec_ms": round(statistics.mean(r["age_force_exec_ms"] for r in rows), 2),
        "reflex_calls_total": reflex_calls,
    }
    return rows, agg


def build_eval_suites(
    *, mode: str, force_period_base: float, eval_delays_ms: tuple[int, ...] = (0, 40, 80, 160, 240)
) -> list[tuple[str, str, SensorConfig, float, float]]:
    suites: list[tuple[str, str, SensorConfig, float, float]] = []
    if mode in ("core", "pilot"):
        for d_ms in eval_delays_ms:
            suites.append(
                ("delay_sweep", f"delay_{d_ms}ms", SensorConfig(force_period_s=force_period_base, delay_s=d_ms / 1000.0), 50.0, 1.0)
            )
    elif mode == "delay_curve":
        for d_ms in eval_delays_ms:
            suites.append(
                ("delay_curve", f"delay_{d_ms}ms", SensorConfig(force_period_s=force_period_base, delay_s=d_ms / 1000.0), 50.0, 1.0)
            )
        return suites
    if mode in ("core", "pilot"):
        for ph_ms in (10, 20, 30):
            suites.append(
                (
                    "ood_phase",
                    f"phase_{ph_ms}ms",
                    SensorConfig(force_period_s=force_period_base, force_phase_s=ph_ms / 1000.0, proprio_phase_s=(ph_ms / 2.0) / 1000.0, delay_s=0.040),
                    50.0,
                    1.0,
                )
            )
        suites.append(("ood_rate", "rate_50_25_20hz", SensorConfig(force_period_s=0.020, proprio_period_s=0.040, pos_period_s=0.050, delay_s=0.040), 50.0, 1.0))
        suites.append(("ood_rate", "rate_75_37_20hz", SensorConfig(force_period_s=1.0 / 75.0, proprio_period_s=1.0 / 37.5, pos_period_s=0.050, delay_s=0.040), 50.0, 1.0))
        suites.append(("ood_jitter_drop", "jitter25ms_drop20pct", SensorConfig(force_period_s=force_period_base, delay_s=0.040, jitter_max_s=0.025, drop_prob_force=0.20, drop_prob_proprio=0.20), 50.0, 1.0))
        suites.append(("ood_jitter_drop", "jitter35ms_drop35pct", SensorConfig(force_period_s=force_period_base, delay_s=0.040, jitter_max_s=0.035, drop_prob_force=0.35, drop_prob_proprio=0.35), 50.0, 1.0))
        for sp in (0.75, 1.00, 1.33):
            suites.append(("speed_sweep", f"speed_{sp:.2f}x", SensorConfig(force_period_s=force_period_base, delay_s=0.040), 50.0, sp))
    elif mode == "regime_matrix":
        for pw_ms in (10.0, 20.0, 35.0, 50.0, 80.0):
            for dp in (0.0, 0.15, 0.30, 0.45):
                suites.append(
                    (
                        "regime_matrix",
                        f"pw{int(pw_ms)}ms_drop{int(dp*100)}pct",
                        SensorConfig(force_period_s=force_period_base, delay_s=0.040, drop_prob_force=dp, drop_prob_proprio=dp, jitter_max_s=0.015 if dp > 0 else 0.0),
                        pw_ms,
                        1.0,
                    )
                )
    elif mode == "regime_matrix_d160":
        for pw_ms in (20.0, 50.0, 80.0):
            for dp in (0.0, 0.20, 0.40):
                suites.append(
                    (
                        "regime_matrix_d160",
                        f"d160_pw{int(pw_ms)}ms_drop{int(dp*100)}pct",
                        SensorConfig(force_period_s=force_period_base, delay_s=0.160, drop_prob_force=dp, drop_prob_proprio=dp, jitter_max_s=0.015 if dp > 0 else 0.0),
                        pw_ms,
                        1.0,
                    )
                )
    elif mode == "hz200":
        for d_ms in (0, 40, 80, 160, 240):
            for pw_ms in (10.0, 20.0):
                suites.append(
                    ("hz200_micropulse", f"delay{d_ms}ms_pw{int(pw_ms)}ms", SensorConfig(force_period_s=0.005, proprio_period_s=0.020, pos_period_s=0.050, delay_s=d_ms / 1000.0), pw_ms, 1.0)
                )
    return suites


def _compute_paired_summary(
    per_seed: dict[str, Any], suites: list[tuple[str, str, SensorConfig, float, float]]
) -> dict[str, Any]:
    policies = ["Classical_PI", *ALL_REPRESENTATIONS]
    out: dict[str, Any] = {}
    for s_name, c_label, _, _, _ in suites:
        key = f"{s_name}/{c_label}"
        entry: dict[str, Any] = {"by_policy": {}, "paired_diffs_rmse_n": {}, "paired_diffs_peak_n": {}}
        for p in policies:
            vals_rmse = [per_seed[s]["eval"][p][key]["force_rmse_n"] for s in per_seed]
            vals_peak = [per_seed[s]["eval"][p][key]["peak_force_n"] for s in per_seed]
            vals_cov = [per_seed[s]["eval"][p][key]["contact_bin_coverage"] for s in per_seed]
            vals_prog = [per_seed[s]["eval"][p][key]["final_progress_mean"] for s in per_seed]
            vals_unr = [per_seed[s]["eval"][p][key]["unresponsive_rate"] for s in per_seed]
            vals_lat = [
                per_seed[s]["eval"][p][key]["response_latency_p50_ms"]
                for s in per_seed
                if per_seed[s]["eval"][p][key]["response_latency_p50_ms"] is not None
            ]
            entry["by_policy"][p] = {
                "force_rmse_n_mean": round(statistics.mean(vals_rmse), 4),
                "force_rmse_n_std": round(statistics.stdev(vals_rmse) if len(vals_rmse) > 1 else 0.0, 4),
                "peak_force_n_mean": round(statistics.mean(vals_peak), 4),
                "contact_bin_coverage_mean": round(statistics.mean(vals_cov), 4),
                "final_progress_mean": round(statistics.mean(vals_prog), 4),
                "unresponsive_rate_mean": round(statistics.mean(vals_unr), 4),
                "response_latency_p50_ms_mean": round(statistics.mean(vals_lat), 2) if vals_lat else None,
            }
        for name, p1, p2 in (
            ("C_minus_A", "C_native_async_timestamps", "A_uniform_20hz_latest"),
            ("C_minus_B", "C_native_async_timestamps", "B_window_20hz_causal_agg"),
            ("C_minus_D", "C_native_async_timestamps", "D_order_only_erased_intervals"),
            ("B_minus_A", "B_window_20hz_causal_agg", "A_uniform_20hz_latest"),
        ):
            d_rmse = [
                per_seed[s]["eval"][p1][key]["force_rmse_n"] - per_seed[s]["eval"][p2][key]["force_rmse_n"]
                for s in per_seed
            ]
            d_peak = [
                per_seed[s]["eval"][p1][key]["peak_force_n"] - per_seed[s]["eval"][p2][key]["peak_force_n"]
                for s in per_seed
            ]
            entry["paired_diffs_rmse_n"][name] = {
                "mean": round(statistics.mean(d_rmse), 4),
                "std": round(statistics.stdev(d_rmse) if len(d_rmse) > 1 else 0.0, 4),
                "per_seed": [round(x, 4) for x in d_rmse],
            }
            entry["paired_diffs_peak_n"][name] = {
                "mean": round(statistics.mean(d_peak), 4),
                "std": round(statistics.stdev(d_peak) if len(d_peak) > 1 else 0.0, 4),
                "per_seed": [round(x, 4) for x in d_peak],
            }
        out[key] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired multi-seed exp_007_timing v2 runner")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="core_5seeds_1800")
    parser.add_argument(
        "--mode",
        default="core",
        choices=("pilot", "core", "delay_curve", "regime_matrix", "regime_matrix_d160", "hz200"),
    )
    parser.add_argument("--history-horizon-s", type=float, default=None)
    parser.add_argument("--eval-delays-ms", default="0,40,80,160,240")
    parser.add_argument("--seeds", default="501,502,503,504,505")
    parser.add_argument("--train-episodes", type=int, default=260)
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-trials", type=int, default=24)
    parser.add_argument("--scale", default="medium")
    parser.add_argument("--enable-reflex", action="store_true")
    parser.add_argument("--clean-periodic-train", action="store_true")
    parser.add_argument("--save-ckpt-dir", type=Path, default=None)
    parser.add_argument("--load-ckpt-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp_007_timing/runs"))
    args = parser.parse_args()

    device = resolve_device(args.device)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    dt_s = 0.005 if args.mode == "hz200" else SUBSTEP_DT_100HZ
    force_period_s = 0.005 if args.mode == "hz200" else 0.010
    substeps_per_dec = int(round(DECISION_PERIOD_S / dt_s))

    run_dir = args.out_dir / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_delays = tuple(int(x.strip()) for x in args.eval_delays_ms.split(",") if x.strip())
    suites = build_eval_suites(mode=args.mode, force_period_base=force_period_s, eval_delays_ms=eval_delays)

    raw_csv_path = run_dir / "trials_raw.csv"
    summary_path = run_dir / "summary.json"
    all_raw_rows: list[dict[str, Any]] = []
    per_seed_results: dict[str, Any] = {}

    t_global = time.perf_counter()
    print(
        f"[exp007_timing_v3/{args.tag}] device={device} gpu={torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'} "
        f"mode={args.mode} seeds={seeds} steps={args.steps} bs={args.batch_size} scale={args.scale} "
        f"episodes={args.train_episodes} dt={dt_s*1000:.1f}ms horizon_s={args.history_horizon_s} "
        f"reflex={args.enable_reflex} clean_train={args.clean_periodic_train} load_ckpt={args.load_ckpt_dir}",
        flush=True,
    )

    for seed in seeds:
        t_seed = time.perf_counter()
        pools = None
        if args.load_ckpt_dir is None:
            print(f"\n=== Seed {seed}: building paired pools ({args.train_episodes} episodes) ===", flush=True)
            pools = _build_paired_training_pool(
                args.train_episodes,
                seed=seed * 100 + 7,
                dt_s=dt_s,
                force_period_s=force_period_s,
                clean_periodic=args.clean_periodic_train,
                pulse_width_choices_ms=(10.0, 20.0, 35.0) if args.mode == "hz200" else (20.0, 35.0, 50.0, 75.0),
                history_horizon_s=args.history_horizon_s,
            )
        seed_entry: dict[str, Any] = {"train_meta": {}, "wall_clock": {}, "eval": {}}

        pi_eval: dict[str, Any] = {}
        for s_name, c_label, scfg, pw_ms, sp in suites:
            rows, agg = evaluate_condition_batched(
                policy_name="Classical_PI",
                suite_name=s_name,
                cond_label=c_label,
                eval_seed=910000 + seed * 1000,
                n_trials=args.eval_trials,
                sensor_cfg=scfg,
                pulse_width_ms=pw_ms,
                speed_scale=sp,
                dt_s=dt_s,
            )
            for r in rows:
                r["seed"] = seed
            all_raw_rows.extend(rows)
            pi_eval[f"{s_name}/{c_label}"] = agg
        seed_entry["eval"]["Classical_PI"] = pi_eval

        for rep in ALL_REPRESENTATIONS:
            if args.load_ckpt_dir is not None:
                ckpt_p = args.load_ckpt_dir / f"s{seed}_{rep}.pt"
                model, meta = _load_model_from_ckpt(
                    ckpt_p, device, args.scale, args.enable_reflex, horizon=substeps_per_dec
                )
            else:
                assert pools is not None
                save_p = (args.save_ckpt_dir / f"s{seed}_{rep}.pt") if args.save_ckpt_dir is not None else None
                model, meta = _train_one_variant(
                    rep,
                    pools[rep],
                    device=device,
                    seed=seed,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    scale=args.scale,
                    horizon=substeps_per_dec,
                    enable_reflex_loss=args.enable_reflex,
                    save_ckpt=save_p,
                )
            seed_entry["train_meta"][rep] = meta
            seed_entry["wall_clock"][rep] = _profile_gpu_wall_clock(
                model, rep, device, history_horizon_s=args.history_horizon_s
            )

            rep_eval: dict[str, Any] = {}
            for s_name, c_label, scfg, pw_ms, sp in suites:
                rows, agg = evaluate_condition_batched(
                    policy_name=rep,
                    suite_name=s_name,
                    cond_label=c_label,
                    eval_seed=910000 + seed * 1000,
                    n_trials=args.eval_trials,
                    sensor_cfg=scfg,
                    pulse_width_ms=pw_ms,
                    speed_scale=sp,
                    dt_s=dt_s,
                    model=model,
                    rep=rep,
                    device=device,
                    use_reflex=args.enable_reflex,
                    history_horizon_s=args.history_horizon_s,
                )
                for r in rows:
                    r["seed"] = seed
                all_raw_rows.extend(rows)
                rep_eval[f"{s_name}/{c_label}"] = agg
            seed_entry["eval"][rep] = rep_eval
            first_key = next(iter(rep_eval))
            print(
                f"  [eval done] seed={seed} rep={rep} "
                f"d40_or_first={rep_eval.get('delay_sweep/delay_40ms', rep_eval[first_key])['force_rmse_n']}N "
                f"prog={rep_eval.get('delay_sweep/delay_40ms', rep_eval[first_key])['final_progress_mean']} "
                f"wall_p50={seed_entry['wall_clock'][rep]['wall_clock_p50_ms']}ms",
                flush=True,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_seed_results[str(seed)] = seed_entry
        if all_raw_rows:
            fieldnames = list(all_raw_rows[0].keys())
            with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(all_raw_rows)

        summary = {
            "version": "v3.1_hz200_horizon_and_leakfree_reflex",
            "tag": args.tag,
            "mode": args.mode,
            "history_horizon_s": args.history_horizon_s,
            "eval_delays_ms": list(eval_delays),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "scale": args.scale,
            "seeds_completed": list(per_seed_results.keys()),
            "steps_per_variant": args.steps,
            "batch_size": args.batch_size,
            "train_episodes": args.train_episodes,
            "eval_trials_per_cond": args.eval_trials,
            "dt_ms": round(dt_s * 1000.0, 2),
            "enable_reflex": args.enable_reflex,
            "clean_periodic_train": args.clean_periodic_train,
            "loaded_from_ckpt": str(args.load_ckpt_dir) if args.load_ckpt_dir else None,
            "elapsed_wall_seconds": round(time.perf_counter() - t_global, 2),
            "per_seed": per_seed_results,
            "paired_summary": _compute_paired_summary(per_seed_results, suites),
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"=== Seed {seed} completed in {time.perf_counter()-t_seed:.1f}s -> {summary_path} ===", flush=True)


if __name__ == "__main__":
    main()
