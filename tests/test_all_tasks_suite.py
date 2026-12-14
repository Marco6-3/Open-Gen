"""Automated verification suite for Tasks 01--05 physical invariants, anti-leakage
encodings, and Open-Gen runtime integration.
"""

from __future__ import annotations

import random

import torch

from open_gen.gen_model import GenRuntime, PhysicalPrompt

from opengen_lab.gen_core import (
    DEFAULT_GRIPPER,
    build_embodiment_tensor,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
    render_topdown_rgb_8x8,
)
from opengen_lab.task01.generator import generate_all_splits
from opengen_lab.task01.schema import CurrentScene, Demonstration, DemoStep, PolicyInput
from opengen_lab.task01_neural import policy_inputs_to_tensors
from opengen_lab.task02_trajectories import (
    _encode_pp_obs32,
    build_unseen_test_curves,
    rasterize_goal_ink_6x6,
    sample_procedural_train_curve,
)
from opengen_lab.task03_experiences import build_abcd_datasets
from opengen_lab.task04_contact import (
    force_profile_demo_a,
    force_profile_demo_b,
    record_clean_demonstration,
)
from opengen_lab.task05_unified import (
    SEEN_GRIPPERS,
    UNSEEN_GRIPPERS,
    actuator_to_universal_motion,
    universal_to_actuator_cmd,
)


def test_task01_entity_tokens_slot_permutation_invariance() -> None:
    """Swapping VisibleObject tuple order in demo and current must leave encoded tensors bit-identical."""
    ds = generate_all_splits(seed=20261213, blocks_per_pair=1)["dev"]
    sample = ds.inputs[0]
    flipped_steps = tuple(
        DemoStep(
            t=s.t,
            objects=(s.objects[1], s.objects[0]),
            ee_position=s.ee_position,
            action_delta=s.action_delta,
            touch=s.touch,
            background=s.background,
        )
        for s in sample.demo.steps
    )
    flipped_curr = CurrentScene(
        objects=(sample.current.objects[1], sample.current.objects[0]),
        ee_position=sample.current.ee_position,
        background=sample.current.background,
    )
    flipped_input = PolicyInput(demo=Demonstration(steps=flipped_steps), current=flipped_curr)

    t_orig = policy_inputs_to_tensors((sample,), answers=None)
    t_flip = policy_inputs_to_tensors((flipped_input,), answers=None)
    assert torch.equal(t_orig["proprio_seq"], t_flip["proprio_seq"])
    assert torch.equal(t_orig["proprio_times"], t_flip["proprio_times"])
    assert torch.all(t_orig["action_targets"] == 0.0)


def test_task02_goal_image_raster_exact_stroke_order_invariance() -> None:
    """Forward and reversed drawing trajectories must yield bit-identical 6x6 goal ink rasters."""
    for name, pts in build_unseen_test_curves().items():
        assert rasterize_goal_ink_6x6(pts) == rasterize_goal_ink_6x6(list(reversed(pts))), name
    rng = random.Random(12345)
    for _ in range(20):
        pts = sample_procedural_train_curve(rng)
        assert rasterize_goal_ink_6x6(pts) == rasterize_goal_ink_6x6(list(reversed(pts)))


def test_task02_pick_place_retinotopic_slot_invariance() -> None:
    """_encode_pp_obs32 must be invariant to swapping object slots and pad slots."""
    r1 = _encode_pp_obs32(0, (-0.22, 0.18), 2, (0.24, 0.21), 1, (-0.20, 0.40), 3, (0.21, 0.39), (0.0, 0.10), 0.0)
    r2 = _encode_pp_obs32(2, (0.24, 0.21), 0, (-0.22, 0.18), 3, (0.21, 0.39), 1, (-0.20, 0.40), (0.0, 0.10), 0.0)
    assert r1 == r2


def test_task03_abcd_shared_suffix_and_boundary_jump_invariants() -> None:
    """Groups B, C, D must share identical recent suffix actions and uniform loss masks,
    while C and D exhibit larger splice boundary jumps than continuous Group B.
    """
    datasets, diag, train_arch, holdout_arch = build_abcd_datasets(
        n_train_tasks=6, windows_per_task=4, seed=99
    )
    assert set(train_arch).isdisjoint(set(holdout_arch))
    b_ds = datasets["B_continuous_window"]
    c_ds = datasets["C_broken_early_corr"]
    d_ds = datasets["D_spliced_same_task"]
    assert torch.equal(b_ds["supervised_mask"], c_ds["supervised_mask"])
    assert torch.equal(b_ds["supervised_mask"], d_ds["supervised_mask"])
    assert bool(b_ds["supervised_mask"].all())
    # Final 2 steps of every window are strictly after max breakpoint (bp <= 5, W = 8) -> identical across B, C, D!
    assert torch.equal(b_ds["action_targets"][:, -2:], c_ds["action_targets"][:, -2:])
    assert torch.equal(b_ds["action_targets"][:, -2:], d_ds["action_targets"][:, -2:])
    jumps = diag["boundary_jump_l2_mean"]
    assert jumps["C_broken_early_corr"] > jumps["B_continuous_window"]
    assert jumps["D_spliced_same_task"] > jumps["B_continuous_window"]


def test_task04_demo_ab_force_integral_and_iso_displacement() -> None:
    """Demo A and Demo B must match start/end/integrated force, and iso-displacement demos
    must have identical vertical z(s) trajectories despite 2x force difference.
    """
    assert abs(force_profile_demo_a(0.0) - force_profile_demo_b(0.0)) < 1e-9
    assert abs(force_profile_demo_a(1.0) - force_profile_demo_b(1.0)) < 1e-9
    grid = [i / 2000.0 for i in range(2001)]
    mean_a = sum(force_profile_demo_a(s) for s in grid) / len(grid)
    mean_b = sum(force_profile_demo_b(s) for s in grid) / len(grid)
    assert abs(mean_a - mean_b) < 1e-9

    iso_low = lambda s: 3.0 + 3.0 * s
    iso_high = lambda s: 6.0 + 6.0 * s
    obs_lo, act_lo, _ = record_clean_demonstration(iso_low, 300.0, random.Random(1), noise_sigma_n=0.0)
    obs_hi, act_hi, _ = record_clean_demonstration(iso_high, 600.0, random.Random(1), noise_sigma_n=0.0)
    for a1, a2 in zip(act_lo, act_hi, strict=True):
        assert abs(a1[0] - a2[0]) < 1e-9
        assert abs(a1[2] - a2[2]) < 1e-9  # identical vertical displacement dz!
    # Yet measured force channel [26] differs by 2x!
    assert abs(obs_hi[6][26] - 2.0 * obs_lo[6][26]) < 1e-6


def test_task05_gripper_kinematics_and_opengen_runtime_pipeline() -> None:
    """Gripper forward/inverse actuator transforms must be exact inverses, and build_lab_gen_model
    must run forward, training loss, ODE sampling, PhysicalPrompt, and GenRuntime cleanly.
    """
    u = torch.tensor([[0.35, -0.20, 0.12, 1.0, 0.0, 0.0, 0.0, 0.0], [-0.15, 0.40, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0]])
    for g in (*SEEN_GRIPPERS, *UNSEEN_GRIPPERS):
        cmd = universal_to_actuator_cmd(u, g)
        rec = actuator_to_universal_motion(cmd, g)
        assert torch.allclose(u, rec, atol=1e-5), g.name

    cfg = make_lab_gen_config("tiny", horizon=2)
    model = build_lab_gen_model(cfg)
    ds = generate_all_splits(seed=20261213, blocks_per_pair=1)["train"]
    t_pack = policy_inputs_to_tensors(ds.inputs[:2], answers=["LEFT", "RIGHT"], horizon=2)
    batch = pack_sensorimotor_batch(
        cfg,
        proprio_seq=t_pack["proprio_seq"],
        proprio_times=t_pack["proprio_times"],
        query_times=t_pack["query_times"],
        action_prefixes=t_pack["action_prefixes"],
        action_targets=t_pack["action_targets"],
        proprio_At_queries=t_pack["proprio_at_q"],
    )
    loss, metrics = compute_opengen_training_loss(model, batch, supervised_mask=t_pack["supervised_mask"])
    loss.backward()
    assert metrics["action_cfm"] >= 0.0

    chunks, _ = predict_opengen_chunks(model, batch, flow_steps=2, noise_scale=0.0)
    assert chunks.shape == (2, t_pack["query_times"].shape[1], 2, 8)

    # Verify PhysicalPrompt + GenRuntime incremental KV-cache path
    demo_batch = pack_sensorimotor_batch(
        cfg,
        proprio_seq=t_pack["proprio_seq"][:1, :-2],
        proprio_times=t_pack["proprio_times"][:1, :-2],
        query_times=t_pack["query_times"][:1, :-1],
        action_prefixes=t_pack["action_prefixes"][:1, :-1],
        action_targets=t_pack["action_targets"][:1, :-1],
        proprio_At_queries=t_pack["proprio_at_q"][:1, :-1],
    )
    prompt = PhysicalPrompt.encode(model, demo_batch, end_time=-1.0)
    emb_f, ch_v, act_v = build_embodiment_tensor(cfg, DEFAULT_GRIPPER)
    rt = GenRuntime(model, emb_f.unsqueeze(0), ch_v.unsqueeze(0), act_v.unsqueeze(0), delta_s=0.02)
    rt.reset(t0=-2.0)
    rt._step_trunk(prompt.stream, pinned=True)
    curr_obs = t_pack["proprio_seq"][:1, -2:]
    rt.observe_vision(
        render_topdown_rgb_8x8(curr_obs[:, -1:]),
        torch.tensor([[0.0]]),
        torch.tensor([[0]]),
        torch.tensor([[False]]),
        torch.zeros(1, 1, cfg.vision.extrinsic_dim),
    )
    rt.observe_proprio(curr_obs, torch.tensor([[0.0, 0.01]]))
    act_chunk = rt.act(0.07, curr_obs[:, -1], flow_steps=2)
    assert act_chunk.shape == (1, 2, 8)
