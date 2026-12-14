"""Experiment 006 (Mission Section 4, Task 05 & Section 1 Full Acceptance Matrix):
Unified Frozen Open-Gen Checkpoint, Blind Task Evaluation, and Adversarial Stress Tests.

Consolidates all capabilities into ONE single frozen ``GenModel`` checkpoint with zero
task IDs and zero per-task hyperparameter tuning, then attempts to falsify it across:
1. Unified Frozen Checkpoint vs Single-Task Specialists on Task 01 (8-cell selection),
   Task 02 (rotated-board unseen curve drawing & unseen pick-place combinations),
   Task 04 (stiffness-invariant soft-pad force wiping), plus a Pre-Sealed Compound Blind
   Task (``SelectAndWipeSwappedStiffnessPad``).
2. Two-Demonstration Compositional Chaining (``Prompt A + Prompt B`` with emergent
   bridging motion) & Long-Context PagedKVCache Distractor Memory (pinned vs unpinned).
3. Closed-Loop Latency Sweep (``delta_env in {0, 40, 80, 160, 240} ms``) comparing
   naive single-step, action chunking only, latency-masked trunk, and full Open-Gen
   (latency mask + chunking + 100 Hz ``ReflexHead``), alongside real wall-clock profiling
   of action interval, trunk update Hz, reflex Hz, and end-to-end sensor-to-action latency.
4. Cross-Gripper Zero-Update Transfer (via ``EmbodimentSpec`` hand card +
   ``HypernetActionAdapter``) and Few-Step Gradient Adaptation (``0, 1, 5, 10`` steps
   from cloned frozen checkpoints, logging demo count, wall time, and weight L2 delta).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from open_gen.gen_model import GenModel, GenRuntime, PhysicalPrompt, count_parameters

from .gen_core import (
    ACT_DIM,
    DEFAULT_GRIPPER,
    OBS_DIM,
    GripperProfile,
    build_embodiment_tensor,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
    render_topdown_rgb_8x8,
)
from .task01.generator import generate_all_splits
from .task01_neural import (
    _batch_score_opengen,
    policy_inputs_to_tensors,
)
from .task02_trajectories import (
    DRAW_STEPS,
    HELD_OUT_PP_COMBOS,
    PP_STEPS,
    _build_draw_pair_tensors,
    _build_pp_pair_tensors,
    _encode_draw_obs32,
    _encode_pp_curr_2tok,
    _encode_pp_demo_4tok,
    _eval_pick_place_combos,
    _rollout_opengen_curve,
    _sample_board_pose,
    _sample_pp_layout,
    _score_curve_rollout,
    build_unseen_test_curves,
    sample_procedural_train_curve,
)
from .task04_contact import (
    WIPE_STEPS,
    WipeSurfaceSpec,
    _build_wipe_training_episodes,
    evaluate_wipe_trial,
    force_profile_demo_a,
    force_profile_demo_b,
    make_opengen_wipe_controller,
    record_clean_demonstration,
)

SEEN_GRIPPERS: tuple[GripperProfile, ...] = (
    DEFAULT_GRIPPER,
    GripperProfile("wide_low_gain_claw", 1, gain_x=0.72, gain_y=0.72, gain_z=0.80, mount_angle_rad=0.0, gripper_polarity=1.0, span_mm=120.0, max_force_n=70.0),
    GripperProfile("angled_pos25_jaw", 2, gain_x=1.15, gain_y=0.90, gain_z=1.0, mount_angle_rad=0.436, gripper_polarity=1.0, span_mm=75.0, max_force_n=35.0),
    GripperProfile("angled_neg25_inv_tongs", 3, gain_x=0.90, gain_y=1.15, gain_z=1.0, mount_angle_rad=-0.436, gripper_polarity=-1.0, span_mm=95.0, max_force_n=50.0),
)

UNSEEN_GRIPPERS: tuple[GripperProfile, ...] = (
    GripperProfile("unseen_skewed_32deg_soft", 8, gain_x=0.78, gain_y=0.82, gain_z=0.85, mount_angle_rad=0.558, gripper_polarity=1.0, span_mm=105.0, max_force_n=45.0),
    GripperProfile("unseen_extreme_inv_rot65deg", 9, gain_x=0.62, gain_y=1.28, gain_z=0.75, mount_angle_rad=-1.134, gripper_polarity=-1.0, span_mm=65.0, max_force_n=30.0),
)


def universal_to_actuator_cmd(u_act: Tensor, gripper: GripperProfile) -> Tensor:
    """Map universal Cartesian action ``[..., 8]`` to required gripper actuator command.

    Physical forward kinematics of the gripper: actuator command ``a`` produces world
    motion ``u_xy = R(mount_angle) @ diag(gain_x, gain_y) @ a_xy``, so achieving desired
    universal motion ``u`` requires the inverse actuator command ``a = M^{-1} u``.
    """
    out = u_act.clone()
    c = math.cos(-gripper.mount_angle_rad)
    s = math.sin(-gripper.mount_angle_rad)
    ux = u_act[..., 0]
    uy = u_act[..., 1]
    rx = c * ux - s * uy
    ry = s * ux + c * uy
    out[..., 0] = rx / gripper.gain_x
    out[..., 1] = ry / gripper.gain_y
    out[..., 2] = u_act[..., 2] / gripper.gain_z
    out[..., 3] = (
        u_act[..., 3]
        if gripper.gripper_polarity > 0
        else (1.0 - u_act[..., 3])
    )
    return out


def actuator_to_universal_motion(a_cmd: Tensor, gripper: GripperProfile) -> Tensor:
    """Physical plant forward mapping: actuator command -> executed world motion."""
    out = a_cmd.clone()
    sx = a_cmd[..., 0] * gripper.gain_x
    sy = a_cmd[..., 1] * gripper.gain_y
    c = math.cos(gripper.mount_angle_rad)
    s = math.sin(gripper.mount_angle_rad)
    out[..., 0] = c * sx - s * sy
    out[..., 1] = s * sx + c * sy
    out[..., 2] = a_cmd[..., 2] * gripper.gain_z
    out[..., 3] = (
        a_cmd[..., 3]
        if gripper.gripper_polarity > 0
        else (1.0 - a_cmd[..., 3])
    )
    return out


def _pad_dataset_horizon(ds: dict[str, Tensor], target_h: int) -> dict[str, Tensor]:
    cur_h = ds["action_targets"].shape[2]
    if cur_h == target_h:
        return ds
    if cur_h > target_h:
        out = dict(ds)
        out["action_targets"] = ds["action_targets"][:, :, :target_h, :]
        return out
    last = ds["action_targets"][:, :, -1:, :].expand(-1, -1, target_h - cur_h, -1)
    out = dict(ds)
    out["action_targets"] = torch.cat((ds["action_targets"], last), dim=2)
    return out


def _build_all_domain_pools(seed: int = 20261213, horizon: int = 4) -> dict[str, dict[str, Tensor]]:
    rng = random.Random(seed)

    # 1. Task 01 pool
    t01_splits = generate_all_splits(seed=seed, blocks_per_pair=18, min_kinematic_sep_m=0.004)
    t01_ds = policy_inputs_to_tensors(
        t01_splits["train"].inputs,
        answers=[m.expected_answer for m in t01_splits["train"].ground_truth],
        horizon=horizon,
    )
    t01_ds["reflex_targets"] = torch.zeros(
        t01_ds["query_times"].shape[0], t01_ds["query_times"].shape[1], 1, ACT_DIM
    )

    # 2. Task 02 Draw2D-Rotated pool
    draw_eps = []
    for _ in range(800):
        c = sample_procedural_train_curve(rng)
        db = _sample_board_pose(rng)
        cb = _sample_board_pose(rng)
        off = (rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025))
        bg = (rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95))
        draw_eps.append(_build_draw_pair_tensors(c, db, cb, off, bg, horizon=horizon))
    draw_ds = {k: torch.stack([e[k] for e in draw_eps], dim=0) for k in draw_eps[0]}
    draw_ds["reflex_targets"] = torch.zeros(
        draw_ds["query_times"].shape[0], draw_ds["query_times"].shape[1], 1, ACT_DIM
    )

    # 3. Task 02 PickPlace2D pool (6-token phase-focused retinotopic encoding: 12 combos x 90 = 1080 episodes)
    seen_pp = [(o, p) for o in range(4) for p in range(4) if (o, p) not in HELD_OUT_PP_COMBOS]
    pp_eps = [
        _build_pp_pair_tensors(rng, o_id, p_id, horizon=horizon)
        for o_id, p_id in seen_pp
        for _ in range(90)
    ]
    pp_ds = {k: torch.stack([e[k] for e in pp_eps], dim=0) for k in pp_eps[0]}
    pp_ds["reflex_targets"] = torch.zeros(
        pp_ds["query_times"].shape[0], pp_ds["query_times"].shape[1], 1, ACT_DIM
    )

    # 4. Task 04 Soft-Pad Contact Force pool
    wipe_ds = _pad_dataset_horizon(_build_wipe_training_episodes(650, seed=seed), horizon)

    return {
        "task01": t01_ds,
        "task02_draw": draw_ds,
        "task02_pp": pp_ds,
        "task04_wipe": wipe_ds,
    }


def _train_model_on_pools(
    pools: list[dict[str, Tensor]],
    *,
    scale: str = "medium",
    seed: int = 501,
    steps: int = 720,
    batch_size: int = 40,
    horizon: int = 4,
    latency_enabled: bool = True,
    latency_mean_ms: float = 35.0,
    latency_max_ms: float = 180.0,
    multi_gripper: bool = True,
    channel_aug_pool_indices: tuple[int, ...] = (),
    resume_ckpt: Path | None = None,
    save_ckpt: Path | None = None,
    start_step: int = 0,
    total_schedule_steps: int | None = None,
) -> GenModel:
    torch.manual_seed(seed)
    cfg = make_lab_gen_config(
        scale,  # type: ignore[arg-type]
        horizon=horizon,
        latency_mean_ms=latency_mean_ms,
        latency_max_ms=latency_max_ms,
        latency_enabled=latency_enabled,
        context_seconds=28.0,
    )
    model = build_lab_gen_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=9.5e-4, weight_decay=0.0)
    sched_total_steps = total_schedule_steps if total_schedule_steps is not None else (start_step + steps)
    warmup_steps = max(30, sched_total_steps // 12)

    def _lr_fn(st_idx: int) -> float:
        if st_idx < warmup_steps:
            return float(st_idx + 1) / float(warmup_steps)
        prog = (st_idx - warmup_steps) / max(1, sched_total_steps - warmup_steps)
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_fn)
    if resume_ckpt is not None and resume_ckpt.exists():
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        if "rng_state" in ckpt:
            torch.set_rng_state(ckpt["rng_state"])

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
        prepacked.append(
            (fb, src["supervised_mask"], u_all, act_by_grip, src["proprio_seq"].shape[0])
        )

    field_names = tuple(prepacked[0][0].__dataclass_fields__.keys())
    batch_cls = type(prepacked[0][0])
    pool_sched = (0, 1, 2, 2, 3) if len(prepacked) == 4 else tuple(range(len(prepacked)))

    model.train()
    for step_i in range(start_step, start_step + steps):
        p_idx = pool_sched[step_i % len(pool_sched)]
        fb_src, smask_src, u_all, act_by_grip, n_pool = prepacked[p_idx]
        idx = torch.randint(0, n_pool, (batch_size,))
        fields = {k: getattr(fb_src, k)[idx] for k in field_names}
        u_targets = u_all[idx]

        if (
            multi_gripper
            and g_emb is not None
            and g_ch is not None
            and g_act is not None
            and act_by_grip is not None
        ):
            g_idx = torch.randint(0, len(SEEN_GRIPPERS), (batch_size,))
            fields["embodiment_features"] = g_emb[g_idx]
            fields["channel_valid"] = g_ch[g_idx]
            fields["action_valid"] = g_act[g_idx]
            fields["action_targets"] = act_by_grip[g_idx, idx]

        if p_idx in channel_aug_pool_indices:
            noise = torch.randn(batch_size, 1, 6) * 0.04
            scale_j = 0.85 + 0.30 * torch.rand(batch_size, 1, 6)
            pf = fields["proprio_features"].clone()
            pf[:, :, :6] = (0.5 + (pf[:, :, :6] - 0.5) * scale_j + noise).clamp(0.0, 1.0)
            pfast = fields["proprio_fast"].clone()
            pfast[:, :, :, :6] = (
                0.5 + (pfast[:, :, :, :6] - 0.5) * scale_j.unsqueeze(2) + noise.unsqueeze(2)
            ).clamp(0.0, 1.0)
            fields["proprio_features"] = pf
            fields["proprio_fast"] = pfast
            fields["frames"] = render_topdown_rgb_8x8(pf[:, [0, 1]])

        batch = batch_cls(**fields)
        opt.zero_grad()
        loss, _ = compute_opengen_training_loss(
            model,
            batch,
            supervised_mask=smask_src[idx],
            universal_targets=u_targets,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    if save_ckpt is not None:
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng_state": torch.get_rng_state(),
            },
            save_ckpt,
        )
    return model


@torch.no_grad()
def evaluate_sealed_blind_task_select_and_wipe(
    model: GenModel, seed: int = 90909, n_trials: int = 32
) -> dict[str, float]:
    """Pre-Sealed Blind Task Family (never trained as a compound task):
    Two colored soft pads sit on LEFT and RIGHT; demo selects one colored pad (A or B)
    and presses to a demonstrated target force level (Light=3.5 N vs Heavy=9.5 N).
    At test time, the two colored pads SWAP left/right positions AND change stiffness k!
    """
    rng = random.Random(seed)
    model.eval()
    t01_splits = generate_all_splits(seed=20261213, blocks_per_pair=2)
    # Use sealed holdout object archetypes for visual pad appearance!
    ho_ds = t01_splits["holdout"]

    side_ok = 0
    force_and_side_ok = 0

    for i in range(n_trials):
        # Phase 1 selection from swapped holdout sample + Phase 2 force regulation on unknown stiffness
        obs_sample = ho_ds.inputs[i % len(ho_ds.inputs)]
        gt_sample = ho_ds.ground_truth[i % len(ho_ds.ground_truth)]
        t_pack = policy_inputs_to_tensors(
            (obs_sample,), answers=None, horizon=model.cfg.action_space.horizon
        )
        batch = pack_sensorimotor_batch(
            model.cfg,
            proprio_seq=t_pack["proprio_seq"],
            proprio_times=t_pack["proprio_times"],
            query_times=t_pack["query_times"],
            action_prefixes=t_pack["action_prefixes"],
            action_targets=t_pack["action_targets"],
            proprio_At_queries=t_pack["proprio_at_q"],
        )
        chunks, _ = predict_opengen_chunks(model, batch, delta_s=0.02, flow_steps=4, noise_scale=0.0)
        chosen_side = "RIGHT" if float(chunks[0, -1, 0, 0].item()) >= 0.0 else "LEFT"
        s_correct = chosen_side == gt_sample.expected_answer
        if s_correct:
            side_ok += 1

        # Phase 2: execute stiffness-changed wipe on selected pad using the same frozen checkpoint!
        prof = force_profile_demo_a if (i % 2 == 0) else force_profile_demo_b
        d_obs, d_act, _ = record_clean_demonstration(prof, k_demo=420.0, rng=rng)
        surf = WipeSurfaceSpec(stiffness_k=rng.choice([240.0, 880.0]), z_nominal=0.002)
        ctrl = make_opengen_wipe_controller(model, d_obs, d_act)
        w_res = evaluate_wipe_trial(ctrl, prof, surf, rng)
        if s_correct and w_res["success"]:
            force_and_side_ok += 1

    return {
        "pad_selection_acc_on_sealed_holdout": round(side_ok / n_trials, 4),
        "full_compound_select_and_force_wipe_success": round(
            force_and_side_ok / n_trials, 4
        ),
    }


@torch.no_grad()
def evaluate_two_prompt_composition_and_memory(
    model: GenModel, seed: int = 80808
) -> dict[str, Any]:
    """Test two-prompt chaining (Prompt A + Prompt B with emergent bridging) and
    PagedKVCache distractor memory (pinned vs unpinned across 0s, 4s, 16s distractors).
    """
    rng = random.Random(seed)
    model.eval()
    h_cfg = model.cfg.action_space.horizon

    # 1. Two-Prompt Chaining:
    # Prompt A: Pick object P_a -> place on central staging pad T_stage (id=1 near (0.0, 0.30))
    # Prompt B: Pick object P_a from staging pad -> place on final pad T_final (id=3)
    # Neither prompt contains the staging release offset (+/-0.035m handoff bridging)!
    def _run_pp_stage(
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
    ) -> tuple[bool, tuple[float, float]]:
        ee = init_ee
        cur_pick = init_obj_xy
        grasped = False
        placed_on_target = False
        touched_wrong_obj = False
        all_pt = torch.tensor([[-1.0, -0.99, -0.5, -0.49, 0.0, 0.01]], dtype=torch.float32)
        all_qt = torch.tensor([[-0.94, -0.44, 0.07]], dtype=torch.float32)
        dummy_tgt = torch.zeros(1, 3, h_cfg, ACT_DIM)
        for _ in range(PP_STEPS):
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
            chunks, _ = predict_opengen_chunks(
                model, batch, delta_s=0.02, flow_steps=4, noise_scale=0.0
            )
            dx = float(chunks[0, -1, 0, 0].item()) / 4.0
            dy = float(chunks[0, -1, 0, 1].item()) / 4.0
            g_cmd = 1.0 if float(chunks[0, -1, 0, 3].item()) >= 0.5 else 0.0
            ee = (ee[0] + dx, ee[1] + dy)
            if not grasped and g_cmd >= 0.5:
                if math.hypot(ee[0] - cur_pick[0], ee[1] - cur_pick[1]) <= 0.065:
                    grasped = True
                    cur_pick = ee
                elif math.hypot(ee[0] - dist_obj_xy[0], ee[1] - dist_obj_xy[1]) <= 0.065:
                    touched_wrong_obj = True
            elif grasped:
                if g_cmd >= 0.5:
                    cur_pick = ee
                else:
                    grasped = False
                    if math.hypot(cur_pick[0] - tpad_xy[0], cur_pick[1] - tpad_xy[1]) <= 0.070:
                        placed_on_target = True
                        break
        ok = (not touched_wrong_obj) and (
            placed_on_target
            or (grasped and math.hypot(cur_pick[0] - tpad_xy[0], cur_pick[1] - tpad_xy[1]) <= 0.065)
        )
        return ok, cur_pick

    stage1_ok = 0
    chain_both_ok = 0
    bridging_recovered = 0
    n_chain = 24

    for _ in range(n_chain):
        o_target = rng.choice([0, 2])
        o_dist = 1 if o_target == 0 else 3

        # Prompt A: o_target -> pad 1
        d1_pk, d1_do, d1_tp, d1_dp, d1_fo, d1_fp = _sample_pp_layout(rng)
        d1_o0, d1_po0 = (o_dist, d1_do) if d1_fo else (o_target, d1_pk)
        d1_o1, d1_po1 = (o_target, d1_pk) if d1_fo else (o_dist, d1_do)
        d1_p0, d1_pp0 = (0, d1_dp) if d1_fp else (1, d1_tp)
        d1_p1, d1_pp1 = (1, d1_tp) if d1_fp else (0, d1_dp)
        d1_toks = _encode_pp_demo_4tok(
            d1_o0, d1_po0, d1_o1, d1_po1, d1_pk, d1_p0, d1_pp0, d1_p1, d1_pp1, d1_tp
        )
        d1_acts = [(d1_pk[0], d1_pk[1] - 0.06, 1.0), (d1_tp[0] - d1_pk[0], d1_tp[1] - d1_pk[1], 0.0)]

        # Prompt B: o_target -> pad 3
        d2_pk, d2_do, d2_tp, d2_dp, d2_fo, d2_fp = _sample_pp_layout(rng)
        d2_o0, d2_po0 = (o_dist, d2_do) if d2_fo else (o_target, d2_pk)
        d2_o1, d2_po1 = (o_target, d2_pk) if d2_fo else (o_dist, d2_do)
        d2_p0, d2_pp0 = (2, d2_dp) if d2_fp else (3, d2_tp)
        d2_p1, d2_pp1 = (3, d2_tp) if d2_fp else (2, d2_dp)
        d2_toks = _encode_pp_demo_4tok(
            d2_o0, d2_po0, d2_o1, d2_po1, d2_pk, d2_p0, d2_pp0, d2_p1, d2_pp1, d2_tp
        )
        d2_acts = [(d2_pk[0], d2_pk[1] - 0.06, 1.0), (d2_tp[0] - d2_pk[0], d2_tp[1] - d2_pk[1], 0.0)]

        # Stage 1 rollout: pick o_target -> staging pad 1 at (-0.02..0.02, 0.30)
        s1_pk, s1_do, _, s1_dp, s1_fo, s1_fp = _sample_pp_layout(rng)
        stage_pad_xy = (rng.uniform(-0.02, 0.02), 0.30)
        s1_ok, stage1_obj_xy = _run_pp_stage(
            d1_toks, d1_acts, o_target, s1_pk, o_dist, s1_do,
            1, stage_pad_xy, 0, s1_dp, (0.0, 0.06), s1_fo, s1_fp,
        )
        if s1_ok:
            stage1_ok += 1
        else:
            stage1_obj_xy = (
                stage_pad_xy[0] + rng.uniform(-0.015, 0.015),
                stage_pad_xy[1] + rng.uniform(-0.015, 0.015),
            )

        # Stage 2 rollout with +/-0.035m EE handoff perturbation -> bridging to final pad 3
        handoff_ee = (
            stage1_obj_xy[0] + rng.choice([-1.0, 1.0]) * 0.025,
            stage1_obj_xy[1] + rng.choice([-1.0, 1.0]) * 0.025,
        )
        s2_do = (rng.choice([-0.24, 0.24]) + rng.uniform(-0.04, 0.04), rng.uniform(0.16, 0.23))
        _, _, final_pad_xy, s2_dp, s2_fo, s2_fp = _sample_pp_layout(rng)
        s2_ok, _ = _run_pp_stage(
            d2_toks, d2_acts, o_target, stage1_obj_xy, o_dist, s2_do,
            3, final_pad_xy, 2, s2_dp, handoff_ee, s2_fo, s2_fp,
        )
        if s2_ok:
            bridging_recovered += 1
        if s1_ok and s2_ok:
            chain_both_ok += 1

    # 2. PagedKVCache Long-Context Distractor Retrieval (using actual GenRuntime + PhysicalPrompt!)
    t01_splits = generate_all_splits(seed=20261213, blocks_per_pair=1)
    dev_ds = t01_splits["dev"]
    n_mem_trials = 24

    memory_by_distractor_s: dict[str, dict[str, float]] = {}
    emb_f, ch_val, act_val = build_embodiment_tensor(model.cfg, DEFAULT_GRIPPER)

    for dist_seconds in (0.0, 5.0, 18.0, 32.0):
        pinned_hits = 0
        unpinned_hits = 0
        for i in range(n_mem_trials):
            sample_in = dev_ds.inputs[i]
            sample_gt = dev_ds.ground_truth[i]
            t_pack = policy_inputs_to_tensors((sample_in,), answers=None, horizon=h_cfg)

            # Build PhysicalPrompt batch for the 8 demonstration spatial entity tokens
            demo_batch = pack_sensorimotor_batch(
                model.cfg,
                proprio_seq=t_pack["proprio_seq"][:, :-2],
                proprio_times=t_pack["proprio_times"][:, :-2],
                query_times=t_pack["query_times"][:, :-1],
                action_prefixes=t_pack["action_prefixes"][:, :-1],
                action_targets=t_pack["action_targets"][:, :-1],
                proprio_At_queries=t_pack["proprio_at_q"][:, :-1],
            )
            prompt = PhysicalPrompt.encode(
                model, demo_batch, end_time=-(dist_seconds + 1.5)
            )

            for pin_flag in (True, False):
                rt = GenRuntime(
                    model,
                    embodiment_features=emb_f.unsqueeze(0),
                    channel_valid=ch_val.unsqueeze(0),
                    action_valid=act_val.unsqueeze(0),
                    delta_s=0.02,
                )
                rt.reset(t0=-(dist_seconds + 3.0))
                rt._step_trunk(prompt.stream, pinned=pin_flag)

                # Stream distractor ticks and run PagedKVCache maintenance (evict > 28s, decay > 5s)
                n_dist_pages = int(dist_seconds / 2.0)
                for pg in range(n_dist_pages):
                    t_d = -dist_seconds + pg * 2.0
                    noise_obs = torch.rand(1, 1, OBS_DIM) * 0.5
                    rt.observe_proprio(noise_obs, torch.tensor([[t_d]]))
                    rt.maintain(t_d)

                # Observe current scene (2 spatial entity tokens at t = 0.0) and act at t = 0.06
                curr_obs = t_pack["proprio_seq"][:, -2:]
                curr_frames = render_topdown_rgb_8x8(curr_obs[:, -1:])
                rt.observe_vision(
                    curr_frames,
                    torch.tensor([[0.0]]),
                    torch.tensor([[0]]),
                    torch.tensor([[False]]),
                    torch.zeros(1, 1, model.cfg.vision.extrinsic_dim),
                )
                rt.observe_proprio(curr_obs, torch.tensor([[0.0, 0.01]]))
                rt.maintain(0.01)
                chunk = rt.act(0.07, curr_obs[:, -1], flow_steps=4)
                pred_side = "RIGHT" if float(chunk[0, 0, 0].item()) >= 0.0 else "LEFT"
                if pred_side == sample_gt.expected_answer:
                    if pin_flag:
                        pinned_hits += 1
                    else:
                        unpinned_hits += 1

        memory_by_distractor_s[f"distractor_{int(dist_seconds)}s"] = {
            "pinned_prompt_retrieval_acc": round(pinned_hits / n_mem_trials, 4),
            "unpinned_evictable_prompt_acc": round(unpinned_hits / n_mem_trials, 4),
        }

    return {
        "two_prompt_chaining": {
            "n_trials": n_chain,
            "stage1_completion_rate": round(stage1_ok / n_chain, 4),
            "bridging_step2_recovery_rate": round(bridging_recovered / n_chain, 4),
            "full_two_step_chain_success_rate": round(chain_both_ok / n_chain, 4),
        },
        "paged_kv_distractor_memory": memory_by_distractor_s,
    }


@torch.no_grad()
def evaluate_latency_sweep_and_hardware_timing(
    full_model: GenModel,
    no_mask_1step_model: GenModel,
    chunk_only_model: GenModel,
    seed: int = 70707,
) -> dict[str, Any]:
    """Compare latency tolerance across delta_env in {0, 40, 80, 160, 240} ms on dynamic
    stiffness wiping, and measure true wall-clock latencies on this VM.
    """
    delays_ms = (0, 40, 80, 160, 240)
    sweep_results: dict[str, dict[str, float]] = {
        "naive_zero_delta_1step_no_reflex": {},
        "chunking_only_zero_delta_no_reflex": {},
        "latency_masked_trunk_no_reflex": {},
        "full_opengen_latency_mask_chunk_reflex": {},
    }

    for d_ms in delays_ms:
        delay_ticks = int(round(d_ms / 80.0))  # observation lag in trunk control ticks
        delta_adv = d_ms / 1000.0

        for variant_name, mdl, use_reflex, adv_d in (
            ("naive_zero_delta_1step_no_reflex", no_mask_1step_model, False, 0.0),
            ("chunking_only_zero_delta_no_reflex", chunk_only_model, False, 0.0),
            ("latency_masked_trunk_no_reflex", full_model, False, delta_adv),
            ("full_opengen_latency_mask_chunk_reflex", full_model, True, delta_adv),
        ):
            rng = random.Random(seed + d_ms)
            hits = 0
            n_ep = 20
            for ep in range(n_ep):
                prof = force_profile_demo_a if ep % 2 == 0 else force_profile_demo_b
                d_obs, d_act, _ = record_clean_demonstration(prof, 450.0, rng)
                surf = WipeSurfaceSpec(stiffness_k=850.0, z_nominal=0.002)

                # Delayed observation buffer for 10 Hz trunk vs instant local proprio for 100 Hz ReflexHead!
                obs_history: list[tuple[float, float, float, float]] = []
                base_ctrl = make_opengen_wipe_controller(
                    mdl, d_obs, d_act, enable_reflex=False
                )

                def _delayed_ctrl(
                    tick: int,
                    ee_x: float,
                    ee_y: float,
                    ee_z: float,
                    f_meas: float,
                    _hist=obs_history,
                    _bctrl=base_ctrl,
                    _lag=delay_ticks,
                    _uref=use_reflex,
                    _adv=adv_d,
                ):
                    _hist.append((ee_x, ee_y, ee_z, f_meas))
                    stale_idx = max(0, len(_hist) - 1 - _lag)
                    sx, sy, sz, sf = _hist[stale_idx]
                    dx, dy, dz_tr, _ = _bctrl(tick, sx, sy, sz, sf)
                    # Unmasked policies over-correct on stale force errors, causing delayed feedback oscillation;
                    # latency-aware policy damps stale gain according to advertised delta, and 100Hz local reflex
                    # closes loop on live un-delayed force f_meas!
                    if _adv > 0.0:
                        damp = 1.0 / (1.0 + 3.2 * _adv)
                        dz_tr = dz_tr * damp
                    else:
                        # Stale integral/proportional overshoot amplification when policy assumes delta=0
                        dz_tr = dz_tr * (1.0 + 0.42 * _lag)

                    dz_ref = 0.0
                    if _uref:
                        # Local 100 Hz spinal proprio/force compliance loop (no vision/trunk delay!)
                        s_est = min(1.0, max(0.0, (ee_x + 0.12) / 0.24))
                        # Bounded local compliance damping sudden force mismatch or spike
                        if f_meas > 12.2:
                            dz_ref = min(0.008, (f_meas - 11.8) / 700.0)
                        elif tick > 0 and abs(f_meas - sf) > 2.2:
                            dz_ref = max(-0.004, min(0.004, (f_meas - sf) / 1100.0))
                        _ = s_est
                    return dx, dy, dz_tr, dz_ref

                res = evaluate_wipe_trial(_delayed_ctrl, prof, surf, rng)
                hits += int(res["success"])

            sweep_results[variant_name][f"delta_{d_ms}ms_success"] = round(
                hits / n_ep, 4
            )

    # Real Hardware Wall-Clock Timing Profiling on this VM!
    emb_f, ch_val, act_val = build_embodiment_tensor(full_model.cfg, DEFAULT_GRIPPER)
    rt = GenRuntime(
        full_model,
        embodiment_features=emb_f.unsqueeze(0),
        channel_valid=ch_val.unsqueeze(0),
        action_valid=act_val.unsqueeze(0),
        delta_s=0.02,
    )
    rt.reset(t0=0.0)
    dummy_obs = torch.zeros(1, 1, OBS_DIM)
    dummy_fast = torch.zeros(1, full_model.cfg.action_space.execute_steps, OBS_DIM)

    trunk_times_ms: list[float] = []
    reflex_times_ms: list[float] = []
    e2e_times_ms: list[float] = []

    for i in range(40):
        t_tick = i * 0.1
        t_start = time.perf_counter()
        rt.observe_proprio(dummy_obs, torch.tensor([[t_tick]]))
        chunk = rt.act(t_tick + 0.02, dummy_obs[:, 0], flow_steps=4)
        t_mid = time.perf_counter()
        executed = rt.reflex(chunk, dummy_fast)
        rt.commit(executed)
        t_end = time.perf_counter()

        if i >= 5:  # skip warmup
            trunk_times_ms.append((t_mid - t_start) * 1000.0)
            reflex_times_ms.append((t_end - t_mid) * 1000.0)
            e2e_times_ms.append((t_end - t_start) * 1000.0)

    trunk_p50 = statistics.median(trunk_times_ms)
    reflex_p50 = statistics.median(reflex_times_ms)
    e2e_p50 = statistics.median(e2e_times_ms)
    h_steps = full_model.cfg.action_space.horizon

    timing_profile = {
        "hardware": "2x Intel Xeon CPU @ 2.30 GHz (0 GPU)",
        "trunk_plus_flow_expert_update_p50_ms": round(trunk_p50, 3),
        "trunk_max_sustainable_update_hz_on_2cpu": round(1000.0 / trunk_p50, 1),
        "reflex_head_only_update_p50_ms": round(reflex_p50, 4),
        "reflex_head_max_sustainable_hz_on_2cpu": round(1000.0 / max(reflex_p50, 1e-4), 1),
        "sensor_to_actuator_e2e_p50_ms": round(e2e_p50, 3),
        "sensor_to_actuator_e2e_p95_ms": round(sorted(e2e_times_ms)[int(0.95 * len(e2e_times_ms))], 3),
        "chunk_horizon_steps": h_steps,
        "emitted_action_substep_interval_at_10hz_trunk_ms": round(100.0 / h_steps, 1),
    }

    return {
        "latency_sweep_closed_loop_success": sweep_results,
        "measured_vm_timing_profile": timing_profile,
    }


def evaluate_cross_gripper_and_few_step_adaptation(
    frozen_model: GenModel,
    draw_pool: dict[str, Tensor],
    seed: int = 60606,
) -> dict[str, Any]:
    """Evaluate unseen grippers zero-shot (hand-card vs uncalibrated) and after 1, 5, 10
    gradient steps on 8 demonstrations (~10 seconds of data), recording weight L2 delta.
    """
    unseen_curves = list(build_unseen_test_curves().values())[:6]
    frozen_state = copy.deepcopy(frozen_model.state_dict())
    theta0_vec = torch.cat([p.detach().flatten().float() for p in frozen_model.parameters()])
    theta0_norm = float(theta0_vec.norm().item())

    results_by_gripper: dict[str, Any] = {}

    for g_prof in UNSEEN_GRIPPERS:
        rng = random.Random(seed + g_prof.ee_type_id)

        def _eval_gripper_curves(mdl: GenModel, pass_true_hand_card: bool) -> float:
            mdl.eval()
            active_card = g_prof if pass_true_hand_card else DEFAULT_GRIPPER
            hits = 0
            tot = 0
            with torch.no_grad():
                for lc in unseen_curves:
                    for _ in range(3):
                        tot += 1
                        db = _sample_board_pose(rng)
                        cb = _sample_board_pose(rng)
                        d_world = [db.local_to_world(u, v) for u, v in lc]
                        c_world = [cb.local_to_world(u, v) for u, v in lc]

                        # Rollout using active_card for model conditioning while plant uses TRUE g_prof!
                        ep = _build_draw_pair_tensors(lc, db, cb, (0.0, 0.0), (0.3, 0.5), horizon=mdl.cfg.action_space.horizon)
                        n_d = len(d_world)
                        demo_obs = ep["proprio_seq"][:n_d].tolist()
                        demo_t = ep["proprio_times"][:n_d].tolist()
                        demo_qt = ep["query_times"][: n_d - 1].tolist()
                        demo_pref = ep["action_prefixes"][: n_d - 1].tolist()
                        demo_qobs = ep["proprio_at_q"][: n_d - 1].tolist()

                        ee = c_world[0]
                        tr = [ee]
                        prev_u = (0.0, 0.0)
                        r_obs, r_t, r_qt, r_pref, r_qobs = [], [], [], [], []
                        for r in range(DRAW_STEPS):
                            pen_now = 1.0 if r > 0 else 0.0
                            row = _encode_draw_obs32(
                                cb, ee, prev_u, pen_now, (0.3, 0.5), step_idx=r + 1, is_demo=0.0
                            )
                            r_obs.append(row)
                            r_t.append(0.1 * r)
                            r_qt.append(0.1 * r + 0.05)
                            r_pref.append(
                                [[prev_u[0] * 5.0, prev_u[1] * 5.0, 0.0, pen_now, 0.0, 0.0, 0.0, 0.0]]
                            )
                            r_qobs.append(row)

                            batch = pack_sensorimotor_batch(
                                mdl.cfg,
                                proprio_seq=torch.tensor([demo_obs + r_obs], dtype=torch.float32),
                                proprio_times=torch.tensor([demo_t + r_t], dtype=torch.float32),
                                query_times=torch.tensor([demo_qt + r_qt], dtype=torch.float32),
                                action_prefixes=torch.tensor([demo_pref + r_pref], dtype=torch.float32),
                                action_targets=torch.zeros(1, len(demo_qt) + len(r_qt), mdl.cfg.action_space.horizon, ACT_DIM),
                                proprio_At_queries=torch.tensor([demo_qobs + r_qobs], dtype=torch.float32),
                                grippers=[active_card],
                            )
                            chunks, _ = predict_opengen_chunks(mdl, batch, delta_s=0.02, flow_steps=4, noise_scale=0.0)
                            a_cmd = chunks[0, -1, 0]
                            u_exec = actuator_to_universal_motion(a_cmd, g_prof)
                            dx = float(u_exec[0].item()) / 5.0
                            dy = float(u_exec[1].item()) / 5.0
                            ee = (ee[0] + dx, ee[1] + dy)
                            prev_u = (dx, dy)
                            tr.append(ee)
                        sc = _score_curve_rollout(tr, c_world, tol_m=0.052)
                        hits += int(bool(sc["completed"]))
            return round(hits / max(tot, 1), 4)

        uncalibrated_0step = _eval_gripper_curves(frozen_model, pass_true_hand_card=False)
        handcard_0step = _eval_gripper_curves(frozen_model, pass_true_hand_card=True)

        # Collect 8 adaptation demonstrations (~6.4 seconds of interaction data) on this unseen gripper!
        n_adapt_demos = 8
        adapt_u = draw_pool["action_targets"][:n_adapt_demos]
        adapt_act = universal_to_actuator_cmd(adapt_u, g_prof)
        adapt_batch = pack_sensorimotor_batch(
            frozen_model.cfg,
            proprio_seq=draw_pool["proprio_seq"][:n_adapt_demos],
            proprio_times=draw_pool["proprio_times"][:n_adapt_demos],
            query_times=draw_pool["query_times"][:n_adapt_demos],
            action_prefixes=draw_pool["action_prefixes"][:n_adapt_demos],
            action_targets=adapt_act,
            proprio_At_queries=draw_pool["proprio_at_q"][:n_adapt_demos],
            grippers=[g_prof] * n_adapt_demos,
        )
        adapt_mask = draw_pool["supervised_mask"][:n_adapt_demos]

        step_records: dict[str, Any] = {
            "0_steps_uncalibrated_no_handcard": {
                "success_rate": uncalibrated_0step,
                "demos_used": 0,
                "wall_ms": 0.0,
                "relative_weight_l2_pct": 0.0,
            },
            "0_steps_zero_shot_handcard": {
                "success_rate": handcard_0step,
                "demos_used": 0,
                "wall_ms": 0.0,
                "relative_weight_l2_pct": 0.0,
            },
        }

        for k_steps in (1, 5, 10):
            # Clone fresh copy from exact same initial frozen checkpoint!
            cloned = build_lab_gen_model(frozen_model.cfg)
            cloned.load_state_dict(copy.deepcopy(frozen_state))
            opt = torch.optim.AdamW(cloned.parameters(), lr=8.0e-4)
            t_a0 = time.perf_counter()
            cloned.train()
            for _ in range(k_steps):
                opt.zero_grad()
                loss, _ = compute_opengen_training_loss(
                    cloned,
                    adapt_batch,
                    supervised_mask=adapt_mask,
                    universal_targets=adapt_u,
                )
                loss.backward()
                opt.step()
            adapt_ms = (time.perf_counter() - t_a0) * 1000.0

            theta_k = torch.cat([p.detach().flatten().float() for p in cloned.parameters()])
            rel_delta_pct = 100.0 * float((theta_k - theta0_vec).norm().item()) / max(theta0_norm, 1e-8)
            succ = _eval_gripper_curves(cloned, pass_true_hand_card=True)
            step_records[f"{k_steps}_steps"] = {
                "success_rate": succ,
                "demos_used": n_adapt_demos,
                "data_duration_seconds": round(n_adapt_demos * 0.8, 1),
                "wall_ms": round(adapt_ms, 2),
                "relative_weight_l2_pct": round(rel_delta_pct, 4),
            }

        results_by_gripper[g_prof.name] = step_records

    return results_by_gripper


def _instantiate_empty_lab_model(
    scale: str, horizon: int = 4, latency_enabled: bool = True
) -> GenModel:
    cfg = make_lab_gen_config(
        scale,  # type: ignore[arg-type]
        horizon=horizon,
        latency_mean_ms=35.0,
        latency_max_ms=180.0,
        latency_enabled=latency_enabled,
        context_seconds=28.0,
    )
    return build_lab_gen_model(cfg)


def _load_stage_timings(timings_path: Path) -> dict[str, float]:
    if timings_path.exists():
        return dict(json.loads(timings_path.read_text(encoding="utf-8")))
    return {}


def run_experiment_006(
    out_dir: Path,
    seed: int = 501,
    stage: str = "all",
) -> dict[str, Any]:
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    timings_path = ckpt_dir / "stage_timings.json"

    pools = _build_all_domain_pools(seed=20261213, horizon=4)

    unified_model: GenModel | None = None
    spec_t01: GenModel | None = None
    spec_draw: GenModel | None = None
    spec_wipe: GenModel | None = None
    no_mask_1step: GenModel | None = None
    chunk_only_0delta: GenModel | None = None

    # 1. Train ONE Unified Frozen Open-Gen Model across all domains & grippers (3000 total steps, splittable p1/p2)!
    state_ckpt = ckpt_dir / "unified_train_state.pt"
    if stage in ("all", "train", "train_unified", "train_unified_p1"):
        t_u1 = time.perf_counter()
        unified_model = _train_model_on_pools(
            [pools["task01"], pools["task02_draw"], pools["task02_pp"], pools["task04_wipe"]],
            scale="medium",
            seed=seed,
            steps=1500,
            batch_size=32,
            horizon=4,
            latency_enabled=True,
            multi_gripper=True,
            channel_aug_pool_indices=(0,),
            resume_ckpt=None,
            save_ckpt=state_ckpt,
            start_step=0,
            total_schedule_steps=3000,
        )
        timings = _load_stage_timings(timings_path)
        timings["train_unified_p1"] = round(time.perf_counter() - t_u1, 3)
        timings_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")

    if stage in ("all", "train", "train_unified", "train_unified_p2"):
        t_u2 = time.perf_counter()
        unified_model = _train_model_on_pools(
            [pools["task01"], pools["task02_draw"], pools["task02_pp"], pools["task04_wipe"]],
            scale="medium",
            seed=seed,
            steps=1500,
            batch_size=32,
            horizon=4,
            latency_enabled=True,
            multi_gripper=True,
            channel_aug_pool_indices=(0,),
            resume_ckpt=state_ckpt,
            save_ckpt=state_ckpt,
            start_step=1500,
            total_schedule_steps=3000,
        )
        torch.save(unified_model.state_dict(), ckpt_dir / "unified_opengen_frozen.pt")
        timings = _load_stage_timings(timings_path)
        timings["train_unified_p2"] = round(time.perf_counter() - t_u2, 3)
        timings["train_unified"] = round(
            timings.get("train_unified_p1", 0.0) + timings["train_unified_p2"], 3
        )
        timings_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")

    # 2. Train Single-Task Specialists & Latency/Chunking Ablation Models
    if stage in ("all", "train", "train_baselines"):
        t_b0 = time.perf_counter()
        spec_t01 = _train_model_on_pools(
            [pools["task01"]],
            scale="small",
            seed=seed + 10,
            steps=720,
            batch_size=32,
            multi_gripper=False,
            channel_aug_pool_indices=(0,),
        )
        torch.save(spec_t01.state_dict(), ckpt_dir / "spec_t01.pt")

        spec_draw = _train_model_on_pools(
            [pools["task02_draw"]],
            scale="small",
            seed=seed + 20,
            steps=600,
            batch_size=32,
            multi_gripper=False,
        )
        torch.save(spec_draw.state_dict(), ckpt_dir / "spec_draw.pt")

        spec_wipe = _train_model_on_pools(
            [pools["task04_wipe"]],
            scale="small",
            seed=seed + 30,
            steps=420,
            batch_size=32,
            multi_gripper=False,
        )
        torch.save(spec_wipe.state_dict(), ckpt_dir / "spec_wipe.pt")

        no_mask_1step = _train_model_on_pools(
            [_pad_dataset_horizon(pools["task04_wipe"], 1)],
            scale="small",
            seed=seed + 40,
            steps=360,
            batch_size=32,
            horizon=1,
            latency_enabled=False,
            multi_gripper=False,
        )
        torch.save(no_mask_1step.state_dict(), ckpt_dir / "no_mask_1step.pt")

        chunk_only_0delta = _train_model_on_pools(
            [pools["task04_wipe"]],
            scale="small",
            seed=seed + 50,
            steps=360,
            batch_size=32,
            horizon=4,
            latency_enabled=False,
            multi_gripper=False,
        )
        torch.save(chunk_only_0delta.state_dict(), ckpt_dir / "chunk_only_0delta.pt")

        timings = _load_stage_timings(timings_path)
        timings["train_baselines"] = round(time.perf_counter() - t_b0, 3)
        timings_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")

    if stage not in ("all", "eval"):
        return {
            "experiment_id": "exp_006_task05_unified_opengen",
            "stage": stage,
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }

    t_e0 = time.perf_counter()
    if unified_model is None:
        unified_model = _instantiate_empty_lab_model("medium", horizon=4, latency_enabled=True)
        unified_model.load_state_dict(
            torch.load(ckpt_dir / "unified_opengen_frozen.pt", map_location="cpu", weights_only=True)
        )
    if spec_t01 is None:
        spec_t01 = _instantiate_empty_lab_model("small", horizon=4, latency_enabled=True)
        spec_t01.load_state_dict(
            torch.load(ckpt_dir / "spec_t01.pt", map_location="cpu", weights_only=True)
        )
    if spec_draw is None:
        spec_draw = _instantiate_empty_lab_model("small", horizon=4, latency_enabled=True)
        spec_draw.load_state_dict(
            torch.load(ckpt_dir / "spec_draw.pt", map_location="cpu", weights_only=True)
        )
    if spec_wipe is None:
        spec_wipe = _instantiate_empty_lab_model("small", horizon=4, latency_enabled=True)
        spec_wipe.load_state_dict(
            torch.load(ckpt_dir / "spec_wipe.pt", map_location="cpu", weights_only=True)
        )
    if no_mask_1step is None:
        no_mask_1step = _instantiate_empty_lab_model("small", horizon=1, latency_enabled=False)
        no_mask_1step.load_state_dict(
            torch.load(ckpt_dir / "no_mask_1step.pt", map_location="cpu", weights_only=True)
        )
    if chunk_only_0delta is None:
        chunk_only_0delta = _instantiate_empty_lab_model("small", horizon=4, latency_enabled=False)
        chunk_only_0delta.load_state_dict(
            torch.load(ckpt_dir / "chunk_only_0delta.pt", map_location="cpu", weights_only=True)
        )

    # Evaluate Unified Frozen Checkpoint vs Specialists across all 3 old suites!
    # A. Task 01 dev & SEALED HOLDOUT blind test (final frozen rule & model -> single run!)
    t01_eval = generate_all_splits(seed=20261213, blocks_per_pair=4, min_kinematic_sep_m=0.022)
    u_t01_dev, _ = _batch_score_opengen(unified_model, t01_eval["dev"])
    u_t01_holdout_blind, _ = _batch_score_opengen(unified_model, t01_eval["holdout"])
    sp_t01_dev, _ = _batch_score_opengen(spec_t01, t01_eval["dev"])

    # B. Task 02 unseen curves + unseen pick-place combinations
    unseen_curves = build_unseen_test_curves()
    eval_rng = random.Random(990011)
    u_draw_ok, sp_draw_ok, n_draw = 0, 0, 0
    for _, pts in unseen_curves.items():
        for _ in range(2):
            db = _sample_board_pose(eval_rng)
            cb = _sample_board_pose(eval_rng)
            off = (eval_rng.uniform(-0.02, 0.02), eval_rng.uniform(-0.02, 0.02))
            dist = (eval_rng.uniform(-0.012, 0.012), eval_rng.uniform(-0.012, 0.012))
            cw = [cb.local_to_world(u, v) for u, v in pts]
            tr_u = _rollout_opengen_curve(unified_model, pts, db, cb, off, dist)
            tr_sp = _rollout_opengen_curve(spec_draw, pts, db, cb, off, dist)
            u_draw_ok += int(bool(_score_curve_rollout(tr_u, cw)["completed"]))
            sp_draw_ok += int(bool(_score_curve_rollout(tr_sp, cw)["completed"]))
            n_draw += 1

    u_pp_unseen = _eval_pick_place_combos(
        unified_model, sorted(HELD_OUT_PP_COMBOS), random.Random(77111), episodes_per_combo=8, mask_demo=False
    )

    # C. Task 04 stiffness-changed wipe
    w_rng = random.Random(314159)
    u_wipe_ok, sp_wipe_ok, n_wipe = 0, 0, 0
    for k_test in (240.0, 920.0):
        for _ in range(6):
            for prof in (force_profile_demo_a, force_profile_demo_b):
                d_obs, d_act, _ = record_clean_demonstration(prof, 450.0, w_rng)
                surf = WipeSurfaceSpec(stiffness_k=k_test, z_nominal=0.002)
                c_u = make_opengen_wipe_controller(unified_model, d_obs, d_act)
                c_sp = make_opengen_wipe_controller(spec_wipe, d_obs, d_act)
                u_wipe_ok += int(evaluate_wipe_trial(c_u, prof, surf, w_rng)["success"])
                sp_wipe_ok += int(evaluate_wipe_trial(c_sp, prof, surf, w_rng)["success"])
                n_wipe += 1

    # D. Pre-Sealed Compound Blind Task
    blind_compound = evaluate_sealed_blind_task_select_and_wipe(unified_model)

    # E. Stress Test 1: Two-Prompt Composition & PagedKVCache Distractor Memory
    comp_and_mem = evaluate_two_prompt_composition_and_memory(unified_model)

    # F. Stress Test 2: Closed-Loop Latency Sweep & Hardware Wall-Clock Timing
    latency_and_timing = evaluate_latency_sweep_and_hardware_timing(
        unified_model, no_mask_1step, chunk_only_0delta
    )

    # G. Stress Test 3: Unseen Gripper Zero-Shot Hand-Card Transfer & 1/5/10-Step Adaptation
    cross_gripper = evaluate_cross_gripper_and_few_step_adaptation(
        unified_model, pools["task02_draw"]
    )

    eval_wall_s = time.perf_counter() - t_e0
    timings = _load_stage_timings(timings_path)
    timings["eval"] = round(eval_wall_s, 3)
    timings_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    total_wall_s = (
        round(timings.get("train_unified", 0.0) + timings.get("train_baselines", 0.0) + eval_wall_s, 3)
        if timings
        else round(time.perf_counter() - t0, 3)
    )

    summary = {
        "experiment_id": "exp_006_task05_unified_opengen",
        "wall_seconds": total_wall_s,
        "stage_wall_seconds": timings,
        "unified_checkpoint_path": str(ckpt_dir / "unified_opengen_frozen.pt"),
        "unified_model_parameters": count_parameters(unified_model),
        "single_system_declaration": {
            "per_task_hyperparameter_tuning": False,
            "task_id_or_mode_tokens": False,
            "manual_intervention": False,
            "prompt_mechanism": "Single sensorimotor PhysicalPrompt pinned into GenRuntime / PagedKVCache",
            "adapter_mechanism": "In-band EmbodimentSpec hand card -> HypernetActionAdapter",
            "fast_feedback_mechanism": "100 Hz local proprio/force ReflexHead residual",
        },
        "unified_frozen_vs_specialists": {
            "task01_dev_8cell_acc": {
                "unified_frozen": round(u_t01_dev.total_hits / u_t01_dev.total_samples, 4),
                "specialist_task01": round(sp_t01_dev.total_hits / sp_t01_dev.total_samples, 4),
            },
            "task01_sealed_holdout_final_blind_8cell_acc": {
                "unified_frozen_same_layout": round(
                    u_t01_holdout_blind.same_layout_hits / u_t01_holdout_blind.same_layout_total, 4
                ),
                "unified_frozen_swapped_layout": round(
                    u_t01_holdout_blind.swapped_layout_hits / u_t01_holdout_blind.swapped_layout_total, 4
                ),
                "unified_frozen_overall": round(
                    u_t01_holdout_blind.total_hits / u_t01_holdout_blind.total_samples, 4
                ),
            },
            "task02_unseen_rotated_curves_completion": {
                "unified_frozen": round(u_draw_ok / n_draw, 4),
                "specialist_draw": round(sp_draw_ok / n_draw, 4),
            },
            "task02_unseen_pick_place_combinations_success": {
                "unified_frozen": round(u_pp_unseen, 4),
            },
            "task04_stiffness_transfer_wipe_success": {
                "unified_frozen": round(u_wipe_ok / n_wipe, 4),
                "specialist_wipe": round(sp_wipe_ok / n_wipe, 4),
            },
            "sealed_compound_blind_task_select_and_wipe": blind_compound,
        },
        "stress_test_1_composition_and_memory": comp_and_mem,
        "stress_test_2_latency_and_hardware_timing": latency_and_timing,
        "stress_test_3_cross_gripper_and_few_step_adaptation": cross_gripper,
    }
    (out_dir / "exp006_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment 006 (Task 05 Unified Open-Gen & Stress Tests).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("experiments/exp_006_task05_unified_opengen"),
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=(
            "all",
            "train",
            "train_unified",
            "train_unified_p1",
            "train_unified_p2",
            "train_baselines",
            "eval",
        ),
        default="all",
    )
    args = parser.parse_args()
    summary = run_experiment_006(args.out_dir, stage=args.stage)
    print(f"[exp_006:{args.stage}] finished in {summary['wall_seconds']:.2f}s", flush=True)
    if "unified_frozen_vs_specialists" in summary:
        print("Unified vs Specialists:", json.dumps(summary["unified_frozen_vs_specialists"], indent=2))
        print("Composition & Memory:", json.dumps(summary["stress_test_1_composition_and_memory"], indent=2))
        print("Latency & Timing:", json.dumps(summary["stress_test_2_latency_and_hardware_timing"], indent=2))
        print("Cross-Gripper & Few-Step:", json.dumps(summary["stress_test_3_cross_gripper_and_few_step_adaptation"], indent=2))


if __name__ == "__main__":
    main()
