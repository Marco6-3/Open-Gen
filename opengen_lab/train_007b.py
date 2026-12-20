"""exp_007B: Real four-task training, deterministic checkpoint/resume, and device evaluation.

Supports strict ``--device cuda`` (never silently falling back to CPU) and CPU testing.
Reuses ``task05_unified._build_all_domain_pools`` and ``gen_core`` training/prediction paths
with task rotation schedule ``(0, 1, 2, 2, 3)`` (select -> draw -> pp -> pp -> wipe).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from open_gen.gen_model import GenBatch, GenModel

from .gen_core import (
    ACT_DIM,
    build_embodiment_tensor,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
    render_topdown_rgb_8x8,
)
from .task01.generator import generate_all_splits
from .task01_neural import policy_inputs_to_tensors
from .task02_trajectories import (
    HELD_OUT_PP_COMBOS,
    _eval_pick_place_combos,
    _rollout_opengen_curve,
    _sample_board_pose,
    _score_curve_rollout,
    build_unseen_test_curves,
)
from .task04_contact import (
    WipeSurfaceSpec,
    evaluate_wipe_trial,
    force_profile_demo_a,
    force_profile_demo_b,
    make_opengen_wipe_controller,
    record_clean_demonstration,
)
from .task05_unified import (
    SEEN_GRIPPERS,
    _build_all_domain_pools,
    universal_to_actuator_cmd,
)

TASK_NAMES: tuple[str, ...] = ("task01", "task02_draw", "task02_pp", "task04_wipe")
POOL_SCHEDULE: tuple[int, ...] = (0, 1, 2, 2, 3)


def configure_determinism(seed: int, device: torch.device, *, allow_bf16: bool = False) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        if not allow_bf16:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(
                "ERROR: --device cuda requested, but torch.cuda.is_available() is False. "
                "Refusing silent fallback to CPU."
            )
        return torch.device("cuda", torch.cuda.current_device())
    if device_str.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise SystemExit(
                f"ERROR: --device {device_str} requested, but CUDA is unavailable. "
                "Refusing silent fallback to CPU."
            )
        idx = int(device_str.split(":", 1)[1])
        if idx >= torch.cuda.device_count():
            raise SystemExit(
                f"ERROR: --device {device_str} out of range (device_count={torch.cuda.device_count()})."
            )
        return torch.device("cuda", idx)
    if device_str == "cpu":
        return torch.device("cpu")
    raise SystemExit(f"ERROR: unsupported --device value: {device_str}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_lr_lambda(warmup_steps: int, sched_total_steps: int):
    def _lr_fn(st_idx: int) -> float:
        if st_idx < warmup_steps:
            return float(st_idx + 1) / float(max(1, warmup_steps))
        prog = (st_idx - warmup_steps) / max(1, sched_total_steps - warmup_steps)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    return _lr_fn


def _state_dict_max_abs_diff(sd_a: dict[str, Tensor], sd_b: dict[str, Tensor]) -> tuple[float, str]:
    max_diff = 0.0
    worst_key = ""
    for k in sd_a:
        va = sd_a[k].detach().cpu().float()
        vb = sd_b[k].detach().cpu().float()
        d = float((va - vb).abs().max().item()) if va.numel() > 0 else 0.0
        if d > max_diff:
            max_diff = d
            worst_key = k
    return max_diff, worst_key


def _make_wipe_controller_on_device(
    model: GenModel,
    device: torch.device,
    d_obs: list[list[float]],
    d_act: list[tuple[float, float, float]],
    *,
    curve_y_amp: float = 0.0,
):
    model.eval()
    h_cfg = model.cfg.action_space.horizon
    demo_obs = [list(r) for r in d_obs]
    demo_t = [-2.4 + 0.1 * i for i in range(len(demo_obs))]
    demo_qt = [-2.4 + 0.1 * i for i in range(1, len(demo_obs))]
    demo_pref = [
        [d_act[i][0] * 25.0, d_act[i][1] * 25.0, d_act[i][2] * 120.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for i in range(len(d_act))
    ]
    demo_qobs = demo_obs[1:]

    r_obs: list[list[float]] = []
    r_t: list[float] = []
    r_qt: list[float] = []
    r_pref: list[list[float]] = []
    r_qobs: list[list[float]] = []
    prev_box = [(0.0, 0.0, 0.0)]
    reflex_state_box: list[Tensor | None] = [None]

    from .task04_contact import _encode_wipe_obs32

    @torch.no_grad()
    def _ctrl(tick: int, ee_x: float, ee_y: float, ee_z: float, f_meas: float):
        pvx, _, pvz = prev_box[0]
        row = _encode_wipe_obs32(ee_x, ee_y, ee_z, f_meas, pvx, pvz, curve_y_amp, mask_force=False)
        r_obs.append(row)
        t_now = 0.1 * tick
        r_t.append(t_now)
        r_qt.append(t_now + 0.04)
        pa = prev_box[0]
        r_pref.append([pa[0] * 25.0, pa[1] * 25.0, pa[2] * 120.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        r_qobs.append(row)
        keep_r = 18
        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=torch.tensor([demo_obs + r_obs[-keep_r:]], dtype=torch.float32),
            proprio_times=torch.tensor([demo_t + r_t[-keep_r:]], dtype=torch.float32),
            query_times=torch.tensor([demo_qt + r_qt[-keep_r:]], dtype=torch.float32),
            action_prefixes=torch.tensor([demo_pref + r_pref[-keep_r:]], dtype=torch.float32).unsqueeze(2),
            action_targets=torch.zeros(1, len(demo_qt) + len(r_qt[-keep_r:]), h_cfg, ACT_DIM),
            proprio_At_queries=torch.tensor([demo_qobs + r_qobs[-keep_r:]], dtype=torch.float32),
        ).to(device)
        chunks, out = predict_opengen_chunks(model, batch, delta_s=0.015, flow_steps=4, noise_scale=0.0)
        pred_a = chunks[0, -1, 0]
        dx = float(pred_a[0].item()) / 25.0
        dy = float(pred_a[1].item()) / 25.0
        dz_trunk = float(pred_a[2].item()) / 120.0

        p_fast = torch.tensor([[row]], dtype=torch.float32, device=device)
        planned = pred_a.view(1, 1, ACT_DIM)
        r_cond = torch.cat((out.action_hidden[:, -1], out.embodiment), dim=-1)
        res, reflex_state_box[0] = model.reflex(p_fast, planned, r_cond, reflex_state_box[0])
        dz_ref = float(res[0, 0, 2].item()) / 120.0
        prev_box[0] = (dx, dy, dz_trunk + dz_ref)
        return dx, dy, dz_trunk, dz_ref

    return _ctrl


@torch.no_grad()
def evaluate_dev_small(model: GenModel, device: torch.device, seed: int = 20261220) -> dict[str, Any]:
    """Small-scale closed-loop dev evaluation across all 4 tasks on ``device``.

    NOTE: After 20 steps this validates only the eval execution path, NOT learning.
    """
    model.eval()
    h_cfg = model.cfg.action_space.horizon
    out: dict[str, Any] = {
        "device": str(device),
        "disclaimer": "20-step dev eval verifies closed-loop evaluation pipeline only; not a learning claim.",
    }

    # 1. Task 01 (8 dev samples)
    t01_dev = generate_all_splits(seed=20261213, blocks_per_pair=1)["dev"]
    n_t01 = min(8, len(t01_dev.inputs))
    t01_hits = 0
    for i in range(n_t01):
        tp = policy_inputs_to_tensors((t01_dev.inputs[i],), answers=None, horizon=h_cfg)
        b = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=tp["proprio_seq"],
            proprio_times=tp["proprio_times"],
            query_times=tp["query_times"],
            action_prefixes=tp["action_prefixes"],
            action_targets=tp["action_targets"],
            proprio_At_queries=tp["proprio_at_q"],
        ).to(device)
        ch, _ = predict_opengen_chunks(model, b, delta_s=0.02, flow_steps=4, noise_scale=0.0)
        pred = "RIGHT" if float(ch[0, -1, 0, 0].item()) >= 0.0 else "LEFT"
        t01_hits += int(pred == t01_dev.ground_truth[i].expected_answer)
    out["task01_dev_hits"] = f"{t01_hits}/{n_t01}"

    # 2. Task 02 Draw (4 unseen curves)
    rng_draw = random.Random(seed)
    curves = list(build_unseen_test_curves().items())[:4]
    draw_ok = 0
    draw_err: list[str] = []
    for name, pts in curves:
        try:
            db = _sample_board_pose(rng_draw)
            cb = _sample_board_pose(rng_draw)
            # Run on CPU if _rollout_opengen_curve hardcodes CPU tensors
            orig_dev = next(model.parameters()).device
            model_cpu = model.to("cpu") if orig_dev.type != "cpu" else model
            pts_exec = _rollout_opengen_curve(model_cpu, pts, db, cb, (0.0, 0.0), (0.5, 0.5))
            if orig_dev.type != "cpu":
                model.to(orig_dev)
            curr_world = [cb.local_to_world(u, v) for u, v in pts]
            res = _score_curve_rollout(pts_exec, curr_world)
            draw_ok += int(res["completed"])
        except Exception as exc:  # noqa: BLE001
            draw_err.append(f"{name}: {exc}")
    out["task02_draw_hits"] = f"{draw_ok}/{len(curves)}"
    out["task02_draw_note"] = "rolled out on cpu helper" if device.type != "cpu" else "cpu"
    if draw_err:
        out["task02_draw_errors"] = draw_err

    # 3. Task 02 PickPlace (4 held-out combos x 2 = 8 trials, strict release+dwell scorer)
    pp_rate = _eval_pick_place_combos(
        model, sorted(HELD_OUT_PP_COMBOS), random.Random(seed + 1), episodes_per_combo=2, mask_demo=False
    )
    out["task02_pp_hits"] = f"{round(8 * pp_rate)}/8"

    # 4. Task 04 Wipe (4 trials on device, pure learned reflex, zero hand-coded override)
    rng_w = random.Random(seed + 2)
    w_hits = 0
    w_rmse = []
    for i in range(4):
        prof = force_profile_demo_a if i % 2 == 0 else force_profile_demo_b
        d_obs, d_act, _ = record_clean_demonstration(prof, 450.0, rng_w)
        surf = WipeSurfaceSpec(stiffness_k=650.0, z_nominal=0.002)
        ctrl = _make_wipe_controller_on_device(model, device, d_obs, d_act)
        wr = evaluate_wipe_trial(ctrl, prof, surf, rng_w)
        w_hits += int(wr["success"])
        w_rmse.append(wr["force_rmse_n"])
    out["task04_wipe_hits"] = f"{w_hits}/4"
    out["task04_wipe_force_rmse_n"] = w_rmse
    return out


def run_training_segment(
    *,
    device: torch.device,
    scale: str,
    horizon: int,
    seed: int,
    batch_size: int,
    steps: int,
    total_schedule_steps: int,
    out_dir: Path,
    log_name: str,
    save_ckpt: Path | None = None,
    resume_ckpt: Path | None = None,
    run_eval: bool = False,
    pool_seed: int = 20261213,
    use_bf16: bool = False,
    grad_accum_steps: int = 1,
    multi_gripper: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_determinism(seed, device, allow_bf16=use_bf16)

    cfg = make_lab_gen_config(
        scale,  # type: ignore[arg-type]
        horizon=horizon,
        latency_mean_ms=35.0,
        latency_max_ms=180.0,
        latency_enabled=True,
        context_seconds=28.0,
    )
    model = build_lab_gen_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=9.5e-4, weight_decay=0.0)
    warmup_steps = max(2, min(30, total_schedule_steps // 12)) if total_schedule_steps < 360 else max(30, total_schedule_steps // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_make_lr_lambda(warmup_steps, total_schedule_steps))

    start_step = 0
    if resume_ckpt is not None:
        if not resume_ckpt.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.to(device)
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        start_step = int(ckpt["next_step"])
        if int(ckpt["total_schedule_steps"]) != total_schedule_steps:
            raise ValueError(
                f"total_schedule_steps mismatch: ckpt={ckpt['total_schedule_steps']} vs arg={total_schedule_steps}"
            )
        random.setstate(ckpt["python_rng_state"])
        torch.set_rng_state(ckpt["cpu_torch_rng_state"])
        if device.type == "cuda" and ckpt.get("cuda_torch_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_torch_rng_state_all"])

    init_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Build the 4 real domain pools in CPU memory (identical deterministic seed)
    pool_dict = _build_all_domain_pools(seed=pool_seed, horizon=horizon)
    pools = [pool_dict[name] for name in TASK_NAMES]

    if multi_gripper:
        g_triples = [build_embodiment_tensor(cfg, g) for g in SEEN_GRIPPERS]
        g_emb = torch.stack([t[0] for t in g_triples], dim=0)
        g_ch = torch.stack([t[1] for t in g_triples], dim=0)
        g_act = torch.stack([t[2] for t in g_triples], dim=0)
    else:
        g_emb = g_ch = g_act = None

    prepacked = []
    for src in pools:
        u_all = src["action_targets"][:, :, :horizon, :].contiguous()
        fb = pack_sensorimotor_batch(
            cfg,
            proprio_seq=src["proprio_seq"],
            proprio_times=src["proprio_times"],
            query_times=src["query_times"],
            action_prefixes=src["action_prefixes"],
            action_targets=u_all,
            proprio_At_queries=src["proprio_at_q"],
            reflex_targets=src["reflex_targets"],
        )
        act_by_grip = (
            torch.stack([universal_to_actuator_cmd(u_all, g) for g in SEEN_GRIPPERS], dim=0)
            if multi_gripper
            else None
        )
        prepacked.append((fb, src["supervised_mask"], u_all, act_by_grip, src["proprio_seq"].shape[0]))

    field_names = tuple(prepacked[0][0].__dataclass_fields__.keys())
    batch_cls = type(prepacked[0][0])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    per_task_counts = {name: 0 for name in TASK_NAMES}
    log_rows: list[dict[str, Any]] = []
    step_times_s: list[float] = []
    model.train()
    t_wall_start = time.perf_counter()

    for local_i, step_i in enumerate(range(start_step, start_step + steps)):
        p_idx = POOL_SCHEDULE[step_i % len(POOL_SCHEDULE)]
        task_name = TASK_NAMES[p_idx]
        fb_src, smask_src, u_all, act_by_grip, n_pool = prepacked[p_idx]

        # Sample indices and grippers deterministically on CPU
        idx = torch.randint(0, n_pool, (batch_size,))
        g_idx = torch.randint(0, len(SEEN_GRIPPERS), (batch_size,)) if multi_gripper else None

        fields = {k: getattr(fb_src, k)[idx] for k in field_names}
        u_targets = u_all[idx]
        if multi_gripper and g_emb is not None and g_ch is not None and g_act is not None and act_by_grip is not None and g_idx is not None:
            fields["embodiment_features"] = g_emb[g_idx]
            fields["channel_valid"] = g_ch[g_idx]
            fields["action_valid"] = g_act[g_idx]
            fields["action_targets"] = act_by_grip[g_idx, idx]

        batch = batch_cls(**fields).to(device)
        smask = smask_src[idx].to(device)
        u_dev = u_targets.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        lr_before = float(opt.param_groups[0]["lr"])
        opt.zero_grad(set_to_none=True)

        if use_bf16 and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss, metrics = compute_opengen_training_loss(
                    model, batch, supervised_mask=smask, universal_targets=u_dev
                )
        else:
            loss, metrics = compute_opengen_training_loss(
                model, batch, supervised_mask=smask, universal_targets=u_dev
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step_i}: {loss.item()}")
        loss.backward()
        grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        grad_norm = float(grad_norm_t.detach().item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm at step {step_i}: {grad_norm}")
        opt.step()
        sched.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt_s = time.perf_counter() - t0
        if local_i >= 2:
            step_times_s.append(dt_s)

        per_task_counts[task_name] += 1
        row = {
            "step": step_i,
            "task": task_name,
            "pool_idx": p_idx,
            "sample_indices": idx.tolist(),
            "gripper_indices": g_idx.tolist() if g_idx is not None else [],
            "lr": lr_before,
            "loss_total": float(loss.detach().item()),
            "loss_action_cfm": float(metrics["action_cfm"]),
            "loss_world": float(metrics["world"]),
            "loss_reflex": float(metrics["reflex"]),
            "grad_norm": grad_norm,
            "step_seconds": round(dt_s, 6),
        }
        log_rows.append(row)

    total_wall_s = time.perf_counter() - t_wall_start
    final_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    param_delta_sq = sum(
        float((final_snapshot[k].float() - init_snapshot[k].float()).pow(2).sum().item())
        for k in init_snapshot
    )
    param_delta_l2 = math.sqrt(param_delta_sq)

    log_path = out_dir / log_name
    with log_path.open("w", encoding="utf-8") as f:
        for r in log_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ckpt_sha256 = None
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "next_step": start_step + steps,
            "total_schedule_steps": total_schedule_steps,
            "python_rng_state": random.getstate(),
            "cpu_torch_rng_state": torch.get_rng_state(),
            "cuda_torch_rng_state_all": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            ),
            "scale": scale,
            "horizon": horizon,
            "seed": seed,
        }
        torch.save(payload, save_ckpt)
        ckpt_sha256 = _sha256_file(save_ckpt)

    peak_alloc_mib = (
        torch.cuda.max_memory_allocated(device) / (2**20) if device.type == "cuda" else 0.0
    )
    peak_res_mib = (
        torch.cuda.max_memory_reserved(device) / (2**20) if device.type == "cuda" else 0.0
    )
    mean_step_s = (sum(step_times_s) / len(step_times_s)) if step_times_s else (total_wall_s / max(1, steps))
    summary: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "precision": "bf16_autocast" if use_bf16 else "fp32_strict",
        "scale": scale,
        "parameters": sum(p.numel() for p in model.parameters()),
        "horizon": horizon,
        "seed": seed,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "start_step": start_step,
        "steps_run": steps,
        "end_step": start_step + steps,
        "total_schedule_steps": total_schedule_steps,
        "per_task_updates": per_task_counts,
        "param_delta_l2": round(param_delta_l2, 6),
        "final_loss": round(log_rows[-1]["loss_total"], 6),
        "final_grad_norm": round(log_rows[-1]["grad_norm"], 6),
        "all_losses_finite": True,
        "all_grads_finite": True,
        "peak_allocated_mib": round(peak_alloc_mib, 3),
        "peak_reserved_mib": round(peak_res_mib, 3),
        "mean_step_seconds_post_warmup": round(mean_step_s, 6),
        "throughput_steps_per_sec": round(1.0 / max(mean_step_s, 1e-9), 3),
        "throughput_samples_per_sec": round(batch_size / max(mean_step_s, 1e-9), 3),
        "total_wall_seconds": round(total_wall_s, 3),
        "log_path": str(log_path),
        "ckpt_path": str(save_ckpt) if save_ckpt is not None else None,
        "ckpt_sha256": ckpt_sha256,
        "disclaimer": (
            "Short multi-task training run verifies training/resume/device pipeline only; "
            "do not interpret 20-step dev eval scores as learning efficacy."
        ),
    }

    if run_eval:
        summary["dev_eval"] = evaluate_dev_small(model, device, seed=seed + 1000)

    return summary


def compare_continuous_vs_subprocess_resume(
    *,
    device_str: str,
    scale: str,
    horizon: int,
    seed: int,
    batch_size: int,
    total_steps: int,
    out_dir: Path,
    run_eval: bool = False,
    tol: float = 1e-5,
) -> dict[str, Any]:
    assert total_steps % 2 == 0, "total_steps must be even for split resume test"
    half = total_steps // 2
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device_str)

    ckpt_cont = out_dir / f"ckpt_continuous_{total_steps}.pt"
    ckpt_half = out_dir / f"ckpt_split_{half}.pt"
    ckpt_resumed = out_dir / f"ckpt_resumed_{total_steps}.pt"

    print(f"[007B] Running Path A: continuous {total_steps} steps on {device}...", flush=True)
    sum_cont = run_training_segment(
        device=device,
        scale=scale,
        horizon=horizon,
        seed=seed,
        batch_size=batch_size,
        steps=total_steps,
        total_schedule_steps=total_steps,
        out_dir=out_dir,
        log_name=f"steps_continuous_{total_steps}.jsonl",
        save_ckpt=ckpt_cont,
        run_eval=run_eval,
    )

    print(f"[007B] Running Path B part 1: {half} steps + save checkpoint...", flush=True)
    sum_p1 = run_training_segment(
        device=device,
        scale=scale,
        horizon=horizon,
        seed=seed,
        batch_size=batch_size,
        steps=half,
        total_schedule_steps=total_steps,
        out_dir=out_dir,
        log_name=f"steps_part1_{half}.jsonl",
        save_ckpt=ckpt_half,
        run_eval=False,
    )

    print(f"[007B] Running Path B part 2: brand-new subprocess resume {half} steps...", flush=True)
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_007b_multitask.py"
    cmd = [
        sys.executable,
        "-B",
        "-X",
        "utf8",
        str(script_path),
        "--device",
        device_str,
        "--scale",
        scale,
        "--horizon",
        str(horizon),
        "--seed",
        str(seed),
        "--batch-size",
        str(batch_size),
        "--steps",
        str(half),
        "--total-schedule-steps",
        str(total_steps),
        "--resume-ckpt",
        str(ckpt_half),
        "--save-ckpt",
        str(ckpt_resumed),
        "--out-dir",
        str(out_dir),
        "--log-name",
        f"steps_part2_{half}.jsonl",
    ]
    env = os.environ.copy()
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Subprocess resume failed (exit={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    rows_cont = [
        json.loads(line)
        for line in (out_dir / f"steps_continuous_{total_steps}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows_p1 = [
        json.loads(line)
        for line in (out_dir / f"steps_part1_{half}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows_p2 = [
        json.loads(line)
        for line in (out_dir / f"steps_part2_{half}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows_split = rows_p1 + rows_p2
    merged_log = out_dir / f"steps_resumed_{half}plus{half}.jsonl"
    merged_log.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows_split) + "\n", encoding="utf-8"
    )

    sample_order_exact = True
    gripper_order_exact = True
    max_lr_diff = 0.0
    max_loss_diff = 0.0
    max_grad_diff = 0.0

    for a, b in zip(rows_cont, rows_split, strict=True):
        if a["step"] != b["step"] or a["pool_idx"] != b["pool_idx"] or a["sample_indices"] != b["sample_indices"]:
            sample_order_exact = False
        if a["gripper_indices"] != b["gripper_indices"]:
            gripper_order_exact = False
        max_lr_diff = max(max_lr_diff, abs(a["lr"] - b["lr"]))
        max_loss_diff = max(max_loss_diff, abs(a["loss_total"] - b["loss_total"]))
        max_grad_diff = max(max_grad_diff, abs(a["grad_norm"] - b["grad_norm"]))

    sd_cont = torch.load(ckpt_cont, map_location="cpu", weights_only=False)["model"]
    sd_res = torch.load(ckpt_resumed, map_location="cpu", weights_only=False)["model"]
    max_param_diff, worst_param_key = _state_dict_max_abs_diff(sd_cont, sd_res)

    passed = (
        sample_order_exact
        and gripper_order_exact
        and (max_lr_diff <= tol)
        and (max_loss_diff <= tol)
        and (max_param_diff <= tol)
    )
    diff_report = {
        "device": sum_cont["device"],
        "gpu_name": sum_cont["gpu_name"],
        "total_steps": total_steps,
        "split_at_step": half,
        "tolerance": tol,
        "sample_order_exact": sample_order_exact,
        "gripper_order_exact": gripper_order_exact,
        "max_lr_abs_diff": max_lr_diff,
        "max_loss_abs_diff": max_loss_diff,
        "max_grad_norm_abs_diff": max_grad_diff,
        "max_final_param_abs_diff": max_param_diff,
        "worst_param_key": worst_param_key,
        "passed": passed,
        "ckpt_hashes": {
            "continuous": _sha256_file(ckpt_cont),
            "split_half": _sha256_file(ckpt_half),
            "resumed_end": _sha256_file(ckpt_resumed),
        },
        "continuous_summary": sum_cont,
        "part1_summary": sum_p1,
    }
    (out_dir / "resume_diff_report.json").write_text(
        json.dumps(diff_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "run_007b_summary.json").write_text(
        json.dumps(sum_cont, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if run_eval and "dev_eval" in sum_cont:
        (out_dir / "dev_eval_20step.json").write_text(
            json.dumps(sum_cont["dev_eval"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if not passed:
        raise RuntimeError(f"007B resume equivalence FAILED: {json.dumps(diff_report, ensure_ascii=False)}")
    return diff_report
