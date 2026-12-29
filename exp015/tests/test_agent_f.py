"""Self-contained PyTorch CPU unit tests for Agent F Synchronous Challengers (`exp015.models.agent_f`).

Verifies:
  1. Exact parameter budgets across `2M`, `8M`, `32M` and `d_out in (29, 30)`, plus `<= 2` novel cap.
  2. `20 us` (`2e-5 s`) sub-millisecond `float64` ordering precision even at `t = 10,000.0 s` (`1e4`),
     directly contrasting against the `exp013/models.py:109` `float32 + 1e4` (`~0.98 ms` ULP) precision bug.
  3. Dual historical grid causality (`t_capture <= tau_g` AND `t_arrival <= tau_g`) and `0.0` future leakage
     (including under `1e12` and `NaN` unarrived payload spikes).
  4. Exact `0.0` output on `N = 0` empty streams (zero columns, all-invalid mask, all-unarrived, mixed batch).
  5. Missing-vision (and single-modality-only) NaN/Inf safety.
  6. `+1000.0 s` global clock-shift invariance (`< 1e-5`).
  7. Simultaneous same-timestamp permutation invariance (`< 1e-6`) and arbitrary arrival-order invariance.
  8. `B = 1` vs `B = 5` batch-padding invariance (`< 1e-5`).
  9. All runtime `ablate_mode` counterfactual hooks (`no_age`, `no_timestamps`, `no_modality_id`, `no_cross_modal`).
 10. Finite, non-degenerate backward gradients across all trainable parameters.
"""

from __future__ import annotations

import pytest
import torch

from exp015.contracts import (
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    PARAM_BUDGETS,
    SENSOR_DIM,
    count_parameters,
    forward_exp015_model,
    validate_candidate_contract,
)
from exp015.models.agent_f import (
    CANDIDATE_SPECS,
    CausalSyncResampler,
    build_candidate,
)

ALL_AGENT_F_MODELS: tuple[str, ...] = tuple(CANDIDATE_SPECS.keys())


def _make_batch(
    bsz: int = 3,
    n_events: int = 20,
    n_queries: int = 2,
    seed: int = 202606,
    dtype_time: torch.dtype = torch.float64,
    include_vision: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator()
    g.manual_seed(seed)
    steps = torch.randint(0, 140, (bsz, n_events), generator=g, dtype=torch.int64)
    times = steps.to(dtype_time) / 256.0
    delays = torch.randint(1, 10, (bsz, n_events), generator=g, dtype=torch.int64).to(dtype_time) / 256.0
    t_now = torch.full((bsz, 1), 0.625, dtype=dtype_time)
    arrival_times = torch.minimum(times + delays, t_now - (1.0 / 256.0))

    if include_vision:
        source_ids = torch.randint(0, 3, (bsz, n_events), generator=g, dtype=torch.long)
    else:
        source_ids = torch.randint(0, 2, (bsz, n_events), generator=g, dtype=torch.long) * 2

    vals = torch.zeros((bsz, n_events, SENSOR_DIM), dtype=torch.float32)
    raw = torch.randn((bsz, n_events, SENSOR_DIM), generator=g, dtype=torch.float32)
    for m, (lo, hi) in enumerate(ARM_SOURCE_SLICES):
        vals[:, :, lo:hi] = torch.where((source_ids == m).unsqueeze(-1), raw[:, :, lo:hi], 0.0)

    weights = torch.full((bsz, n_events), 0.02, dtype=torch.float32)
    valid_mask = torch.ones((bsz, n_events), dtype=torch.bool)
    if n_events >= 3:
        valid_mask[:, -2:] = False

    q_offs = (torch.arange(n_queries, dtype=dtype_time) / 64.0).unsqueeze(0)
    q_times = t_now + q_offs
    return {
        "times": times,
        "arrival_times": arrival_times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
    }


def test_candidate_specs_novel_budget_and_contract() -> None:
    assert set(ALL_AGENT_F_MODELS) == {
        "Sync-ZOH-Age-Extrap",
        "Sync-TimeAware-GRU",
        "Sync-ZOH-Age",
        "Sync-LatestAge-MLP",
    }
    novel_names = [
        name
        for name, spec in CANDIDATE_SPECS.items()
        if not spec.get("is_baseline_challenger", False) and not spec.get("low_param_reference", False)
    ]
    assert novel_names == ["Sync-ZOH-Age-Extrap", "Sync-TimeAware-GRU"]
    assert len(novel_names) <= 2

    assert CANDIDATE_SPECS["Sync-ZOH-Age"]["is_baseline_challenger"] is True
    assert CANDIDATE_SPECS["Sync-ZOH-Age"]["low_param_reference"] is False
    assert CANDIDATE_SPECS["Sync-LatestAge-MLP"]["is_baseline_challenger"] is True
    assert CANDIDATE_SPECS["Sync-LatestAge-MLP"]["low_param_reference"] is True

    for name, spec in CANDIDATE_SPECS.items():
        assert spec["uses_geometric_prior"] is False
        report = validate_candidate_contract(
            name=name,
            spec=spec,
            builder=build_candidate,
            scales_to_check=("2M", "8M", "32M"),
        )
        assert report["passed"] is True
        assert report["future_arrival_leakage"] == 0.0
        assert report["future_capture_leakage"] == 0.0
        assert report["empty_stream_max_abs"] == 0.0


@pytest.mark.parametrize("name", ALL_AGENT_F_MODELS)
@pytest.mark.parametrize("scale", ("2M", "8M", "32M"))
@pytest.mark.parametrize("d_out", (29, 30))
def test_parameter_counts_across_scales_and_outputs(name: str, scale: str, d_out: int) -> None:
    mod = build_candidate(name, d_in=SENSOR_DIM, d_out=d_out, source_slices=ARM_SOURCE_SLICES, scale=scale)
    n_p = count_parameters(mod)
    if CANDIDATE_SPECS[name]["low_param_reference"]:
        low_ranges = {
            "2M": (200_000, 320_000),
            "8M": (850_000, 1_200_000),
            "32M": (3_500_000, 4_600_000),
        }
        lo, hi = low_ranges[scale]
        assert lo <= n_p <= hi, f"{name} ({scale}, d_out={d_out}) expected lightweight [{lo}, {hi}], got {n_p:,}"
    else:
        lo, hi = PARAM_BUDGETS[scale]
        assert lo <= n_p <= hi, f"{name} ({scale}, d_out={d_out}) has {n_p:,} params outside [{lo:,}, {hi:,}]"


@pytest.mark.parametrize("name", ALL_AGENT_F_MODELS)
def test_submillisecond_20us_float64_ordering_precision(name: str) -> None:
    """Two packets separated by 20 us (2e-5 s) at t = 10,000 s MUST resolve exact latest value.

    In `exp013/models.py:109`, `float32(t) + idx_tie + 1e4` has ULP ~ 0.98 ms, collapsing 20 us
    into a tie and picking whichever index comes last. Our float64 resampler must resolve 20 us
    regardless of packet ordering in the buffer!
    """
    t_base = 10_000.0
    # Event A at t_now - 40 us with payload -3.0; Event B at t_now - 20 us with payload +5.0
    t_older = t_base - 4.0e-5
    t_newer = t_base - 2.0e-5

    vals_ab = torch.zeros((1, 2, SENSOR_DIM), dtype=torch.float32)
    vals_ab[0, 0, 0:14] = -3.0
    vals_ab[0, 1, 0:14] = +5.0
    times_ab = torch.tensor([[t_older, t_newer]], dtype=torch.float64)

    # Reversed buffer order: newer packet at index 0, older packet at index 1!
    vals_ba = torch.zeros((1, 2, SENSOR_DIM), dtype=torch.float32)
    vals_ba[0, 0, 0:14] = +5.0
    vals_ba[0, 1, 0:14] = -3.0
    times_ba = torch.tensor([[t_newer, t_older]], dtype=torch.float64)

    src = torch.zeros((1, 2), dtype=torch.long)
    w = torch.full((1, 2), 0.01, dtype=torch.float32)
    mask = torch.ones((1, 2), dtype=torch.bool)
    q_times = torch.tensor([[t_base]], dtype=torch.float64)

    # Direct resampler verification at tau_{G-1} = t_now: v_latest MUST equal +5.0 in BOTH orders!
    resampler = CausalSyncResampler(ARM_SOURCE_SLICES, window_s=ARM_WINDOW_S, grid_steps=30)
    feats_ab, _, _, _ = resampler(times_ab, vals_ab, src, mask, q_times, arrival_times=times_ab)
    feats_ba, _, _, _ = resampler(times_ba, vals_ba, src, mask, q_times, arrival_times=times_ba)
    assert torch.allclose(feats_ab[0][:, -1, :14], torch.full((1, 14), 5.0), atol=1e-6)
    assert torch.allclose(feats_ba[0][:, -1, :14], torch.full((1, 14), 5.0), atol=1e-6)

    # End-to-end model invariance and sensitivity to 20 us ordering swap
    mod = build_candidate(name, scale="2M").eval()
    with torch.no_grad():
        p_ab, _, _ = mod(times_ab, vals_ab, src, w, mask, q_times, arrival_times=times_ab)
        p_ba, _, _ = mod(times_ba, vals_ba, src, w, mask, q_times, arrival_times=times_ba)
        # Swap timestamps so -3.0 is now the newer (t_now - 20 us) packet -> output MUST change!
        vals_flipped = vals_ab.clone()
        vals_flipped[0, 0, 0:14] = +5.0
        vals_flipped[0, 1, 0:14] = -3.0
        p_flip, _, _ = mod(times_ab, vals_flipped, src, w, mask, q_times, arrival_times=times_ab)

    assert float((p_ab - p_ba).abs().max().item()) < 1e-6
    assert float((p_ab - p_flip).abs().max().item()) > 1e-3


def test_historical_grid_enforces_both_capture_and_arrival_causality() -> None:
    """An event captured at t=0.20s but arriving at t=0.58s must NOT appear at grid ticks tau_g < 0.58s."""
    resampler = CausalSyncResampler(ARM_SOURCE_SLICES, window_s=0.60, grid_steps=30)
    t_now = torch.tensor([[0.60]], dtype=torch.float64)
    # Event 0: calibration at t_cap=0.0, t_arr=0.0, val=1.0
    # Event 1: captured early at t_cap=0.20, delayed until t_arr=0.58, val=9.0
    times = torch.tensor([[0.0, 0.20]], dtype=torch.float64)
    arrivals = torch.tensor([[0.0, 0.58]], dtype=torch.float64)
    vals = torch.zeros((1, 2, SENSOR_DIM), dtype=torch.float32)
    vals[0, 0, 0:14] = 1.0
    vals[0, 1, 0:14] = 9.0
    src = torch.zeros((1, 2), dtype=torch.long)
    mask = torch.ones((1, 2), dtype=torch.bool)

    mod_feats, offsets_f32, _, _ = resampler(times, vals, src, mask, t_now, arrival_times=arrivals)
    tau_grid = 0.60 + offsets_f32  # [30]
    proprio_zoh = mod_feats[0][0, :, 0]  # [30]
    before_arrival = tau_grid < 0.575
    at_now = tau_grid >= 0.599
    assert before_arrival.any() and at_now.any()
    assert torch.allclose(proprio_zoh[before_arrival], torch.ones_like(proprio_zoh[before_arrival]))
    assert torch.allclose(proprio_zoh[at_now], torch.full_like(proprio_zoh[at_now], 9.0))


@pytest.mark.parametrize("name", ALL_AGENT_F_MODELS)
def test_zero_future_leakage_even_with_extreme_or_nan_spikes(name: str) -> None:
    mod = build_candidate(name, scale="2M").eval()
    base = _make_batch(bsz=2, n_events=12, n_queries=2, seed=77)
    with torch.no_grad():
        p_ref, _, _ = forward_exp015_model(mod, base)

        # 1. Future arrival (t_capture <= t_now, but t_arrival = t_now + 20 us) with huge/NaN payload
        b_fut_arr = {k: v.clone() for k, v in base.items()}
        b_fut_arr["valid_mask"][:, -1] = True
        b_fut_arr["times"][:, -1] = b_fut_arr["q_times"][:, 0] - 0.10
        b_fut_arr["arrival_times"][:, -1] = b_fut_arr["q_times"][:, 0] + 2.0e-5
        b_fut_arr["vals"][0, -1, :] = 1e12
        b_fut_arr["vals"][1, -1, :] = float("nan")
        p_fut_arr, _, _ = forward_exp015_model(mod, b_fut_arr)

        # 2. Future capture (t_capture = t_now + 20 us, arrival_times=None) with huge/NaN payload
        b_fut_cap = {k: v.clone() for k, v in base.items() if k != "arrival_times"}
        p_ref_noarr, _, _ = forward_exp015_model(mod, b_fut_cap)
        b_fut_cap["valid_mask"][:, -1] = True
        b_fut_cap["times"][:, -1] = b_fut_cap["q_times"][:, 0] + 2.0e-5
        b_fut_cap["vals"][0, -1, :] = -1e12
        b_fut_cap["vals"][1, -1, :] = float("inf")
        p_fut_cap, _, _ = forward_exp015_model(mod, b_fut_cap)

    assert torch.isfinite(p_fut_arr).all()
    assert float((p_ref - p_fut_arr).abs().max().item()) == 0.0
    assert torch.isfinite(p_fut_cap).all()
    assert float((p_ref_noarr - p_fut_cap).abs().max().item()) == 0.0


@pytest.mark.parametrize("name", ALL_AGENT_F_MODELS)
def test_empty_stream_n0_and_mixed_batch_zero_output(name: str) -> None:
    mod = build_candidate(name, scale="2M").eval()
    # Case A: literal N=0 zero-length event dimension
    b_zero_cols = {
        "times": torch.zeros((2, 0), dtype=torch.float64),
        "arrival_times": torch.zeros((2, 0), dtype=torch.float64),
        "vals": torch.zeros((2, 0, SENSOR_DIM), dtype=torch.float32),
        "source_ids": torch.zeros((2, 0), dtype=torch.long),
        "weights": torch.zeros((2, 0), dtype=torch.float32),
        "valid_mask": torch.zeros((2, 0), dtype=torch.bool),
        "q_times": torch.tensor([[0.60, 0.64], [0.60, 0.64]], dtype=torch.float64),
    }
    with torch.no_grad():
        p0, h0, _ = forward_exp015_model(mod, b_zero_cols)
    assert p0.shape == (2, 2, 29)
    assert float(p0.abs().max().item()) == 0.0
    assert float(h0.abs().max().item()) == 0.0

    # Case B: mixed batch where row 0 has 0 arrived events and row 1 has normal events
    b_mix = _make_batch(bsz=2, n_events=14, n_queries=2, seed=314)
    b_mix["valid_mask"][0, :] = False
    b_row1_only = {k: v[1:2].clone() for k, v in b_mix.items()}
    with torch.no_grad():
        p_mix, h_mix, _ = forward_exp015_model(mod, b_mix)
        p_r1, _, _ = forward_exp015_model(mod, b_row1_only)
    assert float(p_mix[0].abs().max().item()) == 0.0
    assert float(h_mix[0].abs().max().item()) == 0.0
    assert float((p_mix[1:2] - p_r1).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", ALL_AGENT_F_MODELS)
def test_missing_vision_and_clock_shift_and_permutation_and_batch_invariance(name: str) -> None:
    mod = build_candidate(name, scale="2M").eval()

    # 1. Missing vision modality
    b_novis = _make_batch(bsz=3, n_events=16, n_queries=2, seed=505, include_vision=False)
    with torch.no_grad():
        p_novis, h_novis, aux_attn = mod(
            b_novis["times"],
            b_novis["vals"],
            b_novis["source_ids"],
            b_novis["weights"],
            b_novis["valid_mask"],
            b_novis["q_times"],
            return_attn=True,
            arrival_times=b_novis["arrival_times"],
        )
    assert torch.isfinite(p_novis).all() and torch.isfinite(h_novis).all()
    assert "attn" in aux_attn and torch.isfinite(aux_attn["attn"]).all()

    # 2. +1000s clock shift invariance (tested in BOTH float64 and float32!)
    for dt_type in (torch.float64, torch.float32):
        b = _make_batch(bsz=3, n_events=18, n_queries=2, seed=808, dtype_time=dt_type)
        b_shift = {k: v.clone() for k, v in b.items()}
        b_shift["times"] = b_shift["times"] + 1000.0
        b_shift["arrival_times"] = b_shift["arrival_times"] + 1000.0
        b_shift["q_times"] = b_shift["q_times"] + 1000.0
        with torch.no_grad():
            p1, _, _ = forward_exp015_model(mod, b)
            p2, _, _ = forward_exp015_model(mod, b_shift)
        assert float((p1 - p2).abs().max().item()) < 1e-5

    # 3. Simultaneous same-timestamp & same-source permutation invariance + general OOO permutation invariance
    b_sim = _make_batch(bsz=2, n_events=12, n_queries=2, seed=909)
    b_sim["valid_mask"][:] = True
    # Force 4 simultaneous same-source events right at t = 0.50s and 3 simultaneous at t = 0.30s
    b_sim["times"][:, 0:4] = 0.50
    b_sim["arrival_times"][:, 0:4] = 0.52
    b_sim["source_ids"][:, 0:4] = 1
    b_sim["times"][:, 4:7] = 0.30
    b_sim["arrival_times"][:, 4:7] = 0.31
    b_sim["source_ids"][:, 4:7] = 1

    perm = torch.tensor([3, 1, 9, 0, 6, 2, 11, 4, 8, 5, 10, 7], dtype=torch.long)
    b_perm = {
        "times": b_sim["times"][:, perm],
        "arrival_times": b_sim["arrival_times"][:, perm],
        "vals": b_sim["vals"][:, perm, :],
        "source_ids": b_sim["source_ids"][:, perm],
        "weights": b_sim["weights"][:, perm],
        "valid_mask": b_sim["valid_mask"][:, perm],
        "q_times": b_sim["q_times"],
    }
    with torch.no_grad():
        p_orig, _, _ = forward_exp015_model(mod, b_sim)
        p_perm, _, _ = forward_exp015_model(mod, b_perm)
    assert float((p_orig - p_perm).abs().max().item()) < 1e-6

    # 4. Batch-size / padding invariance: B=1 trimmed vs B=5 padded
    b5 = _make_batch(bsz=5, n_events=24, n_queries=2, seed=1111)
    b5["valid_mask"][0, 11:] = False
    b1 = {
        "times": b5["times"][0:1, :11],
        "arrival_times": b5["arrival_times"][0:1, :11],
        "vals": b5["vals"][0:1, :11],
        "source_ids": b5["source_ids"][0:1, :11],
        "weights": b5["weights"][0:1, :11],
        "valid_mask": b5["valid_mask"][0:1, :11],
        "q_times": b5["q_times"][0:1],
    }
    with torch.no_grad():
        p5, _, _ = forward_exp015_model(mod, b5)
        p1_solo, _, _ = forward_exp015_model(mod, b1)
    assert float((p5[0:1] - p1_solo).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", ALL_AGENT_F_MODELS)
def test_ablate_modes_and_finite_gradients(name: str) -> None:
    mod = build_candidate(name, scale="2M")
    mod.eval()
    batch = _make_batch(bsz=2, n_events=16, n_queries=2, seed=4242)

    with torch.no_grad():
        p_base, _, _ = forward_exp015_model(mod, batch)
        for mode in ("no_age", "no_timestamps", "no_modality_id", "no_cross_modal", "no_decay"):
            mod.ablate_mode = mode
            p_abl, h_abl, _ = forward_exp015_model(mod, batch)
            assert torch.isfinite(p_abl).all() and torch.isfinite(h_abl).all()
            assert float((p_base - p_abl).abs().max().item()) > 1e-6, f"{name}: {mode} had zero effect"
        mod.ablate_mode = None

    # Finite backward gradients across all trainable parameters
    mod.train()
    mod.zero_grad(set_to_none=True)
    pred, latent, _ = forward_exp015_model(mod, batch)
    loss = pred.pow(2).mean() + 0.01 * latent.pow(2).mean()
    loss.backward()

    grad_norms: list[float] = []
    for p_name, param in mod.named_parameters():
        assert param.grad is not None, f"{name}: parameter {p_name} received None grad"
        assert torch.isfinite(param.grad).all(), f"{name}: parameter {p_name} has NaN/Inf grad"
        grad_norms.append(float(param.grad.norm().item()))
    assert sum(g > 0.0 for g in grad_norms) == len(grad_norms)
