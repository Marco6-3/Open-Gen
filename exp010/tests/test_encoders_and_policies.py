"""Unit tests for TimeEncoders (H4 math) and Policies (Chronos-style vs OpenGen-v0)."""

from __future__ import annotations

import math

import pytest
import torch

from exp010.encoders import analyze_rope_kernel
from exp010.eval.counterfactuals import apply_cf0_clock_shift
from exp010.eval.twins_analytic import generate_analytic_twin_pairs
from exp010.policies import (
    ChronosJointTimePolicy,
    OpenGenV0Adapter,
    count_trainable_params,
    estimate_policy_macs,
    make_chronos_config,
)


def test_chronos_rope_math_distinguishes_10ms_and_is_quasiperiodic() -> None:
    """Directly verify Requirement 3 mathematical analysis (no false aliasing assumptions!)."""
    res = analyze_rope_kernel(min_period=0.1, max_period=2.0, n_pairs=16)
    dt10 = res["dt_profile"]["0.010s"]
    # At 10 ms, fastest pair (T=0.1s) rotates 2*pi*(0.01/0.1) = 0.6283 rad (~36 deg)
    assert abs(dt10["max_angle_rad"] - (2.0 * math.pi * 0.1)) < 1e-3
    assert dt10["rms_rot_dist"] > 0.25
    # Beyond 2.0 s, log-spaced incommensurate periods do NOT alias to 1.0
    assert res["sidelobe_0p5_to_30s"]["max_cos_sim"] < 0.75


@pytest.mark.parametrize("preset", ["index_pos", "add_time_fourier", "rope_chronos", "rope_opengen_v0", "rope_band_0p02_4s"])
@pytest.mark.parametrize("objective", ["flow_matching", "clean_l1"])
def test_chronos_policy_forward_backward_and_shift_invariance(preset: str, objective: str) -> None:
    torch.manual_seed(7)
    twins = generate_analytic_twin_pairs("T1_interval_velocity", n_pairs=4, n_obs=6, horizon=5, seed=11)
    cfg = make_chronos_config("tiny_debug", time_preset=preset, objective=objective, flow_steps=2)
    policy = ChronosJointTimePolicy(cfg)

    loss, metrics = policy.compute_loss(twins.batch_a)
    assert torch.isfinite(loss)
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in policy.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    # CF-0 clock-origin shift invariance (+1000 s!) MUST be < 1e-5!
    pred_base, aux = policy.predict_chunk(twins.batch_a, return_layer_hidden=True)
    assert len(aux["layer_hidden"]) == cfg.n_layers
    assert aux["layer_hidden"][0].shape == (4, cfg.d_model)

    shifted = apply_cf0_clock_shift(twins.batch_a, shift_s=1000.0)
    pred_shift, _ = policy.predict_chunk(shifted)
    max_diff = float((pred_base - pred_shift).abs().max().item())
    assert max_diff <= 1e-5, f"{preset}/{objective} violated CF-0 shift invariance: {max_diff}"
    assert "loss" in metrics


def test_opengen_v0_adapter_forward_backward_and_shift_invariance() -> None:
    """Verify Hypothesis v0 wrapper runs untouched open_gen/gen_model.py cleanly with dynamic delay."""
    torch.manual_seed(13)
    twins = generate_analytic_twin_pairs("T3a_action_start_delay", n_pairs=4, n_obs=6, horizon=5, seed=19)
    adapter = OpenGenV0Adapter(scale="tiny", horizon=5, flow_steps=2)
    loss, metrics = adapter.compute_loss(twins.batch_a)
    assert torch.isfinite(loss) and "action_cfm" in metrics
    loss.backward()

    pred_a, aux = adapter.predict_chunk(twins.batch_a, return_layer_hidden=True)
    assert pred_a.shape == (4, 5, 8)
    assert len(aux["layer_hidden"]) == adapter.gen_cfg.trunk.n_layers

    # CF-0 shift invariance on Hypothesis v0 wrapper
    shifted = apply_cf0_clock_shift(twins.batch_a, shift_s=500.0)
    pred_s, _ = adapter.predict_chunk(shifted)
    assert float((pred_a - pred_s).abs().max().item()) <= 1e-5

    # Verify T3a dynamic start_delay_s actually changes OpenGenV0 output (no hardcoded delta_s=0.04!)
    pred_b, _ = adapter.predict_chunk(twins.batch_b)
    assert float((pred_a - pred_b).abs().max().item()) > 1e-5


def test_scale_param_parity_and_macs_helper() -> None:
    with torch.device("meta"):
        p2 = count_trainable_params(ChronosJointTimePolicy(make_chronos_config("medium")))
        p32 = count_trainable_params(ChronosJointTimePolicy(make_chronos_config("xl_30m")))
        p97 = count_trainable_params(ChronosJointTimePolicy(make_chronos_config("xxl_100m")))
    assert 1.8e6 <= p2 <= 2.4e6, f"Unexpected 2M param count: {p2}"
    assert 30.0e6 <= p32 <= 36.0e6, f"Unexpected 32.7M param count: {p32}"
    assert 92.0e6 <= p97 <= 104.0e6, f"Unexpected 97.3M param count: {p97}"

    macs_short = estimate_policy_macs(d_model=512, n_layers=10, ffn_hidden=1408, seq_len=19)
    macs_long = estimate_policy_macs(d_model=512, n_layers=10, ffn_hidden=1408, seq_len=119)
    assert macs_long["train_fwd_bwd_flops_m"] > 5.0 * macs_short["train_fwd_bwd_flops_m"]
