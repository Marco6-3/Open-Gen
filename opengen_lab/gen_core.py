"""Shared Open-Gen neural bridge, 8x8 visual renderer, and training utilities.

Connects ``open_gen.gen_model.GenModel`` (``VisionTokenizer``, ``ProprioTokenizer``,
``EmbodimentEncoder``, ``HarmonicTrunk`` with ``ContinuousTimeRoPE`` and
``LatencySchedule``, ``ActionExpert`` flow-matching, ``HypernetActionAdapter``,
``ReflexHead``, ``PhysicalPrompt``, and ``GenRuntime``) to all controlled 2D physical
tasks (Tasks 01--05) with zero target or metadata leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from open_gen.gen_model import (
    ActionExpert,
    ActionExpertConfig,
    ActionSpaceConfig,
    EmbodimentSpec,
    GenBatch,
    GenConfig,
    GenModel,
    GenOutput,
    HarmonicLadderConfig,
    LatencyConfig,
    LossConfig,
    ProprioConfig,
    ReflexConfig,
    SwiGLU,
    TrunkConfig,
    VisionConfig,
)

ScalePreset = Literal["tiny", "small", "medium", "large"]

OBS_DIM: int = 32
ACT_DIM: int = 8  # [dx, dy, dz, gripper_cmd, pad0..3]


class LinearDriftFlowExpert(ActionExpert):
    """Exact flow-matching ``ActionExpert`` with linear + gated SwiGLU mean-drift skip path.

    Decomposes the rectified-flow velocity field as:
    ``v_theta(a_s, s, c) = (mu_theta(c) - a_s) / max(1 - s, 0.05) + v_AdaLN(a_s, s, c)``,
    where ``mu_theta(c) = mean_proj(c) + drift_out(z + SwiGLU_2(SwiGLU_1(z)))`` supports
    both rank-preserving linear relational induction and bilinear SE(2) / impedance gating.
    This preserves exact probability-flow Euler ODE transport while bypassing the 6-layer
    ``adaLN-Zero`` initial Jacobian attenuation (``~1e-5``).
    """

    def __init__(self, base: ActionExpert, cond_dim: int) -> None:
        super().__init__(base.cfg, base.space, cond_dim)
        self.mean_proj = nn.Linear(cond_dim, base.space.horizon * base.space.dim)
        h = max(128, cond_dim)
        self.drift_in = nn.Linear(cond_dim, h)
        self.drift_g1 = SwiGLU(h, h * 2)
        self.drift_g2 = SwiGLU(h, h * 2)
        self.drift_out = nn.Linear(h, base.space.horizon * base.space.dim)
        nn.init.zeros_(self.drift_out.weight)
        nn.init.zeros_(self.drift_out.bias)

    def forward(
        self,
        noisy: Tensor,
        flow_time: Tensor,
        cond: Tensor,
        latency: Tensor,
        prefix: Tensor,
    ) -> Tensor:
        v_dit = super().forward(noisy, flow_time, cond, latency, prefix)
        m = noisy.shape[0]
        c_geom = cond.clone()
        c_geom[:, -32:-16] = 0.0
        z = self.drift_in(c_geom)
        z = z + self.drift_g1(z)
        z = z + self.drift_g2(z)
        mu = (self.mean_proj(cond) + self.drift_out(z)).view(
            m, self.space.horizon, self.space.dim
        )
        denom = (1.0 - flow_time).clamp(min=0.05).view(m, 1, 1)
        return (mu - noisy) / denom + v_dit


@dataclass(frozen=True, slots=True)
class GripperProfile:
    """Physical end-effector specification encoded in-band via EmbodimentSpec hand card.

    Used across Tasks 01--05 and specifically for cross-gripper transfer in Task 05.
    Never exposes any task information; describes only the robot's actuator geometry.
    """

    name: str
    ee_type_id: int
    gain_x: float = 1.0
    gain_y: float = 1.0
    gain_z: float = 1.0
    mount_angle_rad: float = 0.0
    gripper_polarity: float = 1.0
    span_mm: float = 85.0
    max_force_n: float = 40.0


DEFAULT_GRIPPER = GripperProfile(name="standard_parallel_jaw", ee_type_id=0)


def make_lab_gen_config(
    scale: ScalePreset = "small",
    *,
    horizon: int = 4,
    execute_steps: int = 1,
    prefix_steps: int = 1,
    latency_mean_ms: float = 30.0,
    latency_max_ms: float = 100.0,
    latency_enabled: bool = True,
    context_seconds: float = 16.0,
) -> GenConfig:
    """Construct a genuine ``GenConfig`` scaled for multi-seed CPU experimentation."""
    presets: dict[ScalePreset, tuple[int, int, int, int, int, int]] = {
        # (d_model, n_layers, n_heads, ffn_hidden, expert_width, expert_depth)
        "tiny": (32, 2, 4, 96, 32, 1),
        "small": (64, 3, 4, 176, 64, 2),
        "medium": (96, 4, 4, 256, 96, 2),
        "large": (128, 4, 4, 352, 128, 3),
    }
    d_model, n_layers, n_heads, ffn_hidden, exp_w, exp_d = presets[scale]
    return GenConfig(
        name=f"og-lab-{scale}",
        vision=VisionConfig(
            image_size=8,
            patch_size=8,
            in_channels=3,
            width=max(32, d_model // 2),
            depth=1,
            heads=4,
            head_latents=1,
            wrist_latents=1,
            resampler_depth=1,
            resampler_heads=4,
            frames_per_group=1,
            max_cameras=4,
            extrinsic_dim=9,
        ),
        proprio=ProprioConfig(
            max_joints=10,
            max_ft=4,
            max_tactile=2,  # n_channels = 16
            bin_ms=10.0,
            bins_per_token=1,
            stats_per_bin=2,  # feature_dim = 32, fast_dim = 32
            hidden=max(48, d_model),
        ),
        action_space=ActionSpaceConfig(
            ee_dim=4,
            gripper_dim=2,
            joint_dim=2,  # dim = 8
            horizon=horizon,
            execute_steps=execute_steps,
            prefix_steps=prefix_steps,
            blend_steps=1,
        ),
        trunk=TrunkConfig(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            n_kv_heads=n_heads,
            ffn_hidden=ffn_hidden,
            rope_min_period=0.01,
            rope_max_period=60.0,
            qk_norm=True,
            sliding_window_fraction=0.0,  # full temporal attention across prompt jumps
            sliding_window_seconds=4.0,
            n_registers=1,
            use_mup_scaling=False,
        ),
        expert=ActionExpertConfig(
            width=exp_w,
            depth=exp_d,
            heads=4,
            mlp_ratio=2.0,
            flow_steps=4,
            time_freq_dim=32,
            adapter_rank=4,
        ),
        reflex=ReflexConfig(
            hidden=32,
            layers=1,
            rate_hz=100.0,
            max_magnitude=0.15,
        ),
        ladder=HarmonicLadderConfig(
            base_tick_hz=100.0,
            action_divisor=10,
            proprio_divisor=10,
            wrist_cam_divisor=10,
            head_cam_divisor=20,
            register_divisor=400,  # 0.25 Hz sparse thought registers
            context_seconds=context_seconds,
        ),
        latency=LatencyConfig(
            mean_ms=latency_mean_ms,
            log_sigma=0.35,
            min_ms=5.0,
            max_ms=latency_max_ms,
            enabled=latency_enabled,
        ),
        loss=LossConfig(
            action=1.0,
            world=0.0,
            language=0.0,
            reflex=0.05,
            reflex_magnitude=1e-3,
            world_horizons=(0.2, 0.5),
            language_dropout=1.0,
        ),
        text_embed_dim=16,
        vocab_size=32,
        n_hand_card_tokens=1,
        max_context_tokens=512,
    )


def build_lab_gen_model(cfg: GenConfig) -> GenModel:
    """Instantiate ``GenModel`` without modifying upstream ``open_gen/gen_model.py``,
    configuring rank-preserving linear proprio projection and ``LinearDriftFlowExpert``
    so relational cross-attention induction circuits train cleanly under flow matching.
    """
    model = GenModel(cfg)
    nn.init.zeros_(model.proprio.channel_mask_embed.weight)
    model.proprio.net = nn.Linear(cfg.proprio.feature_dim, cfg.trunk.d_model)  # type: ignore[assignment]
    cond_dim = cfg.trunk.d_model * 2 + cfg.proprio.fast_dim
    model.expert = LinearDriftFlowExpert(model.expert, cond_dim)
    return model


def build_embodiment_tensor(
    cfg: GenConfig,
    gripper: GripperProfile = DEFAULT_GRIPPER,
    device: torch.device | str = "cpu",
) -> tuple[Tensor, Tensor, Tensor]:
    """Encode a :class:`GripperProfile` into an :class:`EmbodimentSpec` feature vector.

    Returns ``(embodiment_features [F], channel_valid [C], action_valid [A])``.
    """
    dev = torch.device(device)
    p, v, a = cfg.proprio, cfg.vision, cfg.action_space
    j = p.max_joints

    joint_axes = torch.zeros(j, 3, device=dev)
    c_ang = float(torch.cos(torch.tensor(gripper.mount_angle_rad)))
    s_ang = float(torch.sin(torch.tensor(gripper.mount_angle_rad)))
    joint_axes[0] = torch.tensor([c_ang, s_ang, 0.0], device=dev)
    joint_axes[1] = torch.tensor([-s_ang, c_ang, 0.0], device=dev)
    joint_axes[2] = torch.tensor([0.0, 0.0, 1.0], device=dev)
    for idx in range(3, j):
        joint_axes[idx, idx % 3] = 1.0

    joint_limits = torch.stack(
        (
            -torch.ones(j, device=dev) * gripper.gain_x,
            torch.ones(j, device=dev) * gripper.gain_y,
        ),
        dim=-1,
    )
    link_lengths = torch.full((j,), 0.25 * gripper.gain_z, device=dev)

    ee_geom = torch.zeros(64, device=dev)
    ee_geom[0] = gripper.gain_x
    ee_geom[1] = gripper.gain_y
    ee_geom[2] = gripper.gain_z
    ee_geom[3] = c_ang
    ee_geom[4] = s_ang
    ee_geom[5] = gripper.gripper_polarity
    ee_geom[6] = gripper.span_mm / 100.0
    ee_geom[7] = gripper.max_force_n / 100.0

    cam_ext = torch.zeros(v.max_cameras, v.extrinsic_dim, device=dev)
    cam_ext[:, 0] = 1.0
    cam_valid = torch.zeros(v.max_cameras, dtype=torch.bool, device=dev)
    cam_valid[:2] = True

    channel_valid = torch.ones(p.n_channels, dtype=torch.bool, device=dev)
    action_valid = torch.zeros(a.dim, dtype=torch.bool, device=dev)
    action_valid[:4] = True  # [dx, dy, dz, gripper_cmd]

    spec = EmbodimentSpec(
        dof=4,
        joint_axes=joint_axes,
        joint_limits=joint_limits,
        link_lengths=link_lengths,
        ee_type_id=gripper.ee_type_id % 32,
        ee_scalars=torch.tensor(
            [gripper.span_mm, gripper.max_force_n, gripper.gain_x, gripper.gripper_polarity],
            device=dev,
        ),
        ee_geometry=ee_geom,
        camera_extrinsics=cam_ext,
        camera_valid=cam_valid,
        channel_valid=channel_valid,
        action_valid=action_valid,
        control_mode=0,
    )
    return spec.feature_vector(), channel_valid, action_valid


def render_topdown_rgb_8x8(obs_seq: Tensor) -> Tensor:
    """Render observable 32-D states ``[..., 32]`` into ``[..., 3, 8, 8]`` RGB frames.

    Draws the two visible objects (using their observable RGB + 2D coordinates) and the
    end-effector cursor onto an 8x8 top-down camera grid.  Purely deterministic function
    of observable channels -- zero ground-truth metadata.
    """
    lead_shape = obs_seq.shape[:-1]
    flat = obs_seq.reshape(-1, OBS_DIM)
    m = flat.shape[0]
    dev = flat.device

    # Background tint from observable background channels [30, 31].
    img = torch.zeros(m, 3, 8, 8, device=dev, dtype=flat.dtype)
    bg0 = flat[:, 30].view(m, 1, 1) * 0.15
    bg1 = flat[:, 31].view(m, 1, 1) * 0.15
    img[:, 0] = bg0
    img[:, 1] = 0.08 + 0.5 * (bg0 + bg1)
    img[:, 2] = bg1

    def _to_px(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        # Map x in [-0.45, 0.45] -> [0..7], y in [0.0, 0.55] -> [0..7].
        col = ((x + 0.45) / 0.90 * 7.0).round().long().clamp(0, 7)
        row = ((0.55 - y) / 0.55 * 7.0).round().long().clamp(0, 7)
        return row, col

    b_idx = torch.arange(m, device=dev)

    # Object slot 0: channels [0..2]=RGB, [6..7]=(x, y)
    r0, c0 = _to_px(flat[:, 6], flat[:, 7])
    img[b_idx, :, r0, c0] = flat[:, 0:3]

    # Object slot 1: channels [8..10]=RGB, [14..15]=(x, y)
    r1, c1 = _to_px(flat[:, 14], flat[:, 15])
    img[b_idx, :, r1, c1] = flat[:, 8:11]

    # End-effector cursor: channels [22..23]=(ee_x, ee_y), bright white/yellow marker.
    re, ce = _to_px(flat[:, 22], flat[:, 23])
    contact = flat[:, 29].clamp(0.0, 1.0)
    img[b_idx, 0, re, ce] = 1.0
    img[b_idx, 1, re, ce] = 1.0 - 0.5 * contact
    img[b_idx, 2, re, ce] = 1.0 - contact

    return img.reshape(*lead_shape, 3, 8, 8)


def pack_sensorimotor_batch(
    cfg: GenConfig,
    *,
    proprio_seq: Tensor,
    proprio_times: Tensor,
    query_times: Tensor,
    action_prefixes: Tensor,
    action_targets: Tensor,
    proprio_At_queries: Tensor,
    frame_seq: Tensor | None = None,
    frame_times: Tensor | None = None,
    reflex_targets: Tensor | None = None,
    grippers: list[GripperProfile] | None = None,
) -> GenBatch:
    """Assemble a valid :class:`GenBatch` from timestamped sensorimotor sequences.

    Parameters
    ----------
    proprio_seq:
        ``[B, T_p, 32]`` observable state stream.
    proprio_times:
        ``[B, T_p]`` timestamps in seconds (negative for prompt, >= 0 for rollout).
    query_times:
        ``[B, K]`` action query timestamps in seconds.
    action_prefixes:
        ``[B, K, P, 8]`` previously committed actions before each query timestamp.
    action_targets:
        ``[B, K, H, 8]`` target action chunks (used only during training loss).
    proprio_At_queries:
        ``[B, K, 32]`` fast proprio snapshot available at each query.
    """
    b, k = query_times.shape
    dev = proprio_seq.device
    v, p, a = cfg.vision, cfg.proprio, cfg.action_space

    if frame_seq is None or frame_times is None:
        # Render 2 causal camera snapshots from early demo context (HEAD_CAM + WRIST_CAM)
        # so timestamps remain causally identical between full-episode batching and online rollouts.
        t_p = proprio_seq.shape[1]
        pick_idx = [0, min(1, t_p - 1)]
        picked_obs = proprio_seq[:, pick_idx]  # [B, 2, 32]
        frame_seq = render_topdown_rgb_8x8(picked_obs)
        frame_times = proprio_times[:, pick_idx].contiguous()

    n_f = frame_seq.shape[1]
    camera_ids = (torch.arange(n_f, device=dev) % 2).unsqueeze(0).expand(b, -1).contiguous()
    is_wrist = (camera_ids == 1).contiguous()
    extrinsics = torch.zeros(b, n_f, v.extrinsic_dim, device=dev)
    extrinsics[:, :, 0] = 1.0

    if grippers is None:
        emb_f, ch_val, act_val = build_embodiment_tensor(cfg, DEFAULT_GRIPPER, device=dev)
        emb_batch = emb_f.unsqueeze(0).expand(b, -1).contiguous()
        ch_batch = ch_val.unsqueeze(0).expand(b, -1).contiguous()
        act_batch = act_val.unsqueeze(0).expand(b, -1).contiguous()
    else:
        triples = [build_embodiment_tensor(cfg, g, device=dev) for g in grippers]
        emb_batch = torch.stack([t[0] for t in triples], dim=0)
        ch_batch = torch.stack([t[1] for t in triples], dim=0)
        act_batch = torch.stack([t[2] for t in triples], dim=0)

    proprio_fast = (
        proprio_At_queries.unsqueeze(2)
        .expand(b, k, a.execute_steps, p.fast_dim)
        .contiguous()
    )
    if reflex_targets is None:
        reflex_targets = torch.zeros(b, k, a.execute_steps, a.dim, device=dev)

    # All valid prompt + rollout action tokens have action_query_valid=True so
    # HarmonicTrunk attends to prompt actions (see gen_model.py L834 & L2854).
    query_valid = torch.ones(b, k, dtype=torch.bool, device=dev)

    return GenBatch(
        frames=frame_seq.contiguous(),
        frame_timestamps=frame_times.contiguous(),
        camera_ids=camera_ids,
        is_wrist=is_wrist,
        extrinsics=extrinsics,
        proprio_features=proprio_seq.contiguous(),
        proprio_timestamps=proprio_times.contiguous(),
        proprio_fast=proprio_fast,
        text_embeddings=torch.zeros(b, 1, cfg.text_embed_dim, device=dev),
        text_timestamps=proprio_times[:, :1].contiguous(),
        text_target_ids=torch.zeros(b, 1, dtype=torch.long, device=dev),
        embodiment_features=emb_batch,
        channel_valid=ch_batch,
        action_valid=act_batch,
        action_timestamps=query_times.contiguous(),
        action_targets=action_targets.contiguous(),
        action_prefix=action_prefixes.contiguous(),
        action_query_valid=query_valid,
        reflex_target=reflex_targets.contiguous(),
    )


def compute_opengen_training_loss(
    model: GenModel,
    batch: GenBatch,
    supervised_mask: Tensor | None = None,
    delta: Tensor | None = None,
    universal_targets: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Train ``GenModel`` end-to-end (including ``HypernetActionAdapter`` and ``ReflexHead``)
    while restricting action supervision to ``supervised_mask`` (e.g., rollout queries in
    paired training, or all queries in continuous Group B training).
    """
    out: GenOutput = model(batch, delta=delta)
    cfg_a = model.cfg.action_space
    b, k = batch.action_timestamps.shape

    if supervised_mask is None:
        supervised_mask = batch.action_query_valid

    # Select supervised query slots [M, ...] to avoid wasted ActionExpert FLOPs on prompt slots.
    flat_mask = supervised_mask.reshape(-1)
    idx = flat_mask.nonzero(as_tuple=True)[0]
    m = idx.numel()
    if m == 0:
        raise ValueError("supervised_mask selected zero queries.")

    batch_owner = torch.arange(b, device=batch.device).unsqueeze(1).expand(b, k).reshape(-1)[idx]

    actuator_target = batch.action_targets.reshape(b * k, cfg_a.horizon, cfg_a.dim)[idx]
    u_target = (
        universal_targets.reshape(b * k, cfg_a.horizon, cfg_a.dim)[idx]
        if universal_targets is not None
        else actuator_target
    )
    prefix = batch.action_prefix.reshape(b * k, cfg_a.prefix_steps, cfg_a.dim)[idx]
    cond = out.action_cond.reshape(b * k, -1)[idx]
    latency = out.delta.view(b, 1).expand(b, k).reshape(-1)[idx]
    emb_sel = out.embodiment[batch_owner]
    act_valid_sel = batch.action_valid[batch_owner]

    # 1. Variance-bounded Rectified Flow in universal action space for ActionExpert.
    eps = torch.randn_like(u_target) * 0.25
    s = torch.rand(m, device=u_target.device, dtype=u_target.dtype) * 0.90
    s_3d = s.view(m, 1, 1)
    one_minus_s = 1.0 - s_3d
    noisy = s_3d * u_target + one_minus_s * eps
    raw_vel = model.expert(noisy, s, cond, latency, prefix)

    chan = act_valid_sel.view(m, 1, cfg_a.dim).expand(m, cfg_a.horizon, cfg_a.dim).to(u_target.dtype)
    denom = chan.sum().clamp(min=1.0)
    expert_cfm = ((one_minus_s ** 2) * ((raw_vel - (u_target - eps)) ** 2) * chan).sum() / denom

    # 2. HypernetActionAdapter mapping universal endpoint -> embodiment actuator target.
    u_clean_est = noisy + one_minus_s * raw_vel
    adapted_est = model.adapter(u_clean_est, emb_sel, act_valid_sel)
    adapter_mse = (((adapted_est - actuator_target) ** 2) * chan).sum() / denom
    cfm_loss = 0.5 * expert_cfm + 0.5 * adapter_mse

    w = model.cfg.loss
    world_loss = (
        model._world_loss(out)
        if w.world > 0.0
        else torch.zeros((), device=u_target.device, dtype=u_target.dtype)
    )

    if w.reflex > 0.0:
        # 100 Hz ReflexHead residual loss on supervised slots.
        steps = batch.proprio_fast.shape[2]
        planned = actuator_target[:, :steps]
        reflex_cond = torch.cat(
            (out.action_hidden.reshape(b * k, -1)[idx], emb_sel), dim=-1
        )
        p_fast_sel = batch.proprio_fast.reshape(b * k, steps, -1)[idx]
        ref_tgt_sel = batch.reflex_target.reshape(b * k, steps, cfg_a.dim)[idx]
        residual, _ = model.reflex(p_fast_sel, planned.detach(), reflex_cond)
        r_chan = act_valid_sel.view(m, 1, cfg_a.dim).expand(m, steps, cfg_a.dim).to(actuator_target.dtype)
        r_denom = r_chan.sum().clamp(min=1.0)
        reflex_fit = (((residual - ref_tgt_sel) ** 2) * r_chan).sum() / r_denom
        reflex_mag = ((residual ** 2) * r_chan).sum() / r_denom
        reflex_loss = reflex_fit + w.reflex_magnitude * reflex_mag
    else:
        reflex_loss = torch.zeros((), device=u_target.device, dtype=u_target.dtype)

    total = w.action * cfm_loss + w.world * world_loss + w.reflex * reflex_loss
    metrics = {
        "total": float(total.detach()),
        "action_cfm": float(cfm_loss.detach()),
        "world": float(world_loss.detach()),
        "reflex": float(reflex_loss.detach()),
    }
    return total, metrics


@torch.no_grad()
def predict_opengen_chunks(
    model: GenModel,
    batch: GenBatch,
    *,
    delta_s: float = 0.02,
    flow_steps: int = 4,
    noise_scale: float = 0.0,
    seed: int | None = None,
) -> tuple[Tensor, GenOutput]:
    """Integrate ``ActionExpert`` probability-flow ODE + ``HypernetActionAdapter``.

    During closed-loop deterministic evaluation ``noise_scale=0.0`` integrates from the
    prior mean ``a_0 = 0`` (variance-reduced ODE mean flow); pass ``noise_scale=1.0``
    for stochastic multimodal sampling and reverse-KL evaluation.
    """
    was_training = model.training
    model.eval()
    b, k = batch.action_timestamps.shape
    cfg_a = model.cfg.action_space
    delta = torch.full((b,), delta_s, device=batch.device)
    out = model(batch, delta=delta)

    # Integrate ODE only on the final query (or all queries if needed -- K is small <= 24).
    m = b * k
    cond = out.action_cond.reshape(m, -1)
    latency = delta.view(b, 1).expand(b, k).reshape(m)
    prefix = batch.action_prefix.reshape(m, cfg_a.prefix_steps, cfg_a.dim)

    if noise_scale <= 0.0:
        a = torch.zeros(
            m, cfg_a.horizon, cfg_a.dim, device=cond.device, dtype=cond.dtype
        )
    else:
        gen = None
        if seed is not None:
            gen = torch.Generator(device=cond.device)
            gen.manual_seed(seed)
        a = (
            torch.randn(
                m,
                cfg_a.horizon,
                cfg_a.dim,
                device=cond.device,
                dtype=cond.dtype,
                generator=gen,
            )
            * noise_scale
        )

    dt = 1.0 / flow_steps
    for i in range(flow_steps):
        s = torch.full((m,), i * dt, device=cond.device, dtype=cond.dtype)
        a = a + dt * model.expert(a, s, cond, latency, prefix)

    chunks = a.view(b, k, cfg_a.horizon, cfg_a.dim)
    adapted = model.adapter(chunks, out.embodiment, batch.action_valid)
    if was_training:
        model.train()
    return adapted, out
