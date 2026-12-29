"""Comprehensive CPU unit tests for Agent E (Persistent Asynchronous Event Memory) candidates."""

from __future__ import annotations

import pytest
import torch

from exp015.models.agent_e import CANDIDATE_SPECS, build_candidate, count_parameters

CANDIDATE_NAMES = tuple(CANDIDATE_SPECS.keys())


def _make_async_batch(
    bsz: int = 3,
    n_ev: int = 24,
    d_in: int = 30,
    n_q: int = 2,
    seed: int = 42,
    dtype_time: torch.dtype = torch.float64,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    t_now = torch.linspace(1.2, 2.4, bsz, dtype=dtype_time).unsqueeze(1)
    q_offsets = torch.linspace(0.0, 0.08, n_q, dtype=dtype_time).unsqueeze(0)
    q_times = t_now + q_offsets  # [B, Q]

    rel_ages = torch.rand((bsz, n_ev), generator=g, dtype=dtype_time) * 0.55
    times = t_now - rel_ages
    delays = torch.rand((bsz, n_ev), generator=g, dtype=dtype_time) * 0.03
    arrival_times = torch.minimum(times + delays, t_now - 1e-4)

    vals = torch.randn((bsz, n_ev, d_in), generator=g, dtype=torch.float32) * 0.5
    source_ids = torch.randint(0, 3, (bsz, n_ev), generator=g, dtype=torch.long)
    weights = torch.rand((bsz, n_ev), generator=g, dtype=torch.float32) * 0.04 + 0.005
    valid_mask = torch.ones((bsz, n_ev), dtype=torch.bool)
    valid_mask[:, -3:] = False
    return {
        "times": times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
        "arrival_times": arrival_times,
    }


def test_candidate_specs_contract() -> None:
    assert 1 <= len(CANDIDATE_SPECS) <= 2
    for name, spec in CANDIDATE_SPECS.items():
        assert spec["agent"] == "Agent_E"
        assert spec["uses_geometric_prior"] is False
        assert spec["low_param_reference"] is False
        for mode in ("no_timestamps", "no_age", "no_modality_id", "no_cross_modal"):
            assert mode in spec["ablation_switches"], f"{name} missing ablation switch {mode}"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize(
    ("scale", "lo", "hi"),
    [
        ("2M", 1_900_000, 2_100_000),
        ("8M", 7_500_000, 8_500_000),
        ("32M", 30_000_000, 34_000_000),
    ],
)
@pytest.mark.parametrize("d_out", [29, 30])
def test_parameter_budgets_all_scales(name: str, scale: str, lo: int, hi: int, d_out: int) -> None:
    model = build_candidate(name, d_in=30, d_out=d_out, scale=scale)
    n_params = count_parameters(model)
    assert lo <= n_params <= hi, f"{name}@{scale} (d_out={d_out}) has {n_params:,} params, outside [{lo:,}, {hi:,}]"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_strict_zero_future_capture_and_arrival_leakage(name: str) -> None:
    torch.manual_seed(7)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_async_batch(bsz=2, n_ev=20, seed=101, dtype_time=torch.float64)

    # Mark last 6 slots as valid in valid_mask, 3 with future capture time and 3 with future arrival time
    t_now = b["q_times"][:, 0:1]
    b["valid_mask"][:, 14:] = True
    b["times"][:, 14:17] = t_now + torch.tensor([[1e-6, 0.05, 0.50]], dtype=torch.float64)
    b["arrival_times"][:, 14:17] = t_now + torch.tensor([[1e-5, 0.06, 0.55]], dtype=torch.float64)

    # Captured in the past, but NOT YET ARRIVED at t_now (even by 20 microseconds!)
    b["times"][:, 17:20] = t_now - torch.tensor([[0.10, 0.05, 0.01]], dtype=torch.float64)
    b["arrival_times"][:, 17:20] = t_now + torch.tensor([[2e-5, 0.02, 0.18]], dtype=torch.float64)

    with torch.no_grad():
        pred_clean, lat_clean, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )

        # Inject extreme 1e7 payload spikes + corrupt weights/sources on unarrived & future events
        vals_spiked = b["vals"].clone()
        vals_spiked[:, 14:] = 1.0e7
        w_spiked = b["weights"].clone()
        w_spiked[:, 14:] = 1.0e5
        pred_spiked, lat_spiked, _ = model(
            b["times"],
            vals_spiked,
            b["source_ids"],
            w_spiked,
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )

    assert float((pred_clean - pred_spiked).abs().max().item()) == 0.0
    assert float((lat_clean - lat_spiked).abs().max().item()) == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_empty_input_exact_zero_output(name: str) -> None:
    torch.manual_seed(11)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()

    # Case 1: N = 0 zero-width sequence
    q_times = torch.tensor([[0.50], [1.20]], dtype=torch.float32)
    p0, h0, _ = model(
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0, 30), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.bool),
        q_times,
    )
    assert p0.shape == (2, 1, 29)
    assert float(p0.abs().max().item()) == 0.0
    assert float(h0.abs().max().item()) == 0.0

    # Case 2: Mixed batch where row 1 has valid_mask=False and row 2 has only unarrived events
    b = _make_async_batch(bsz=3, n_ev=12, seed=55)
    b["valid_mask"][1, :] = False
    b["arrival_times"][2, :] = b["q_times"][2, 0] + 0.25
    with torch.no_grad():
        pm, hm, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )
    assert torch.isfinite(pm).all()
    assert float(pm[0].abs().max().item()) > 0.0
    assert float(pm[1].abs().max().item()) == 0.0
    assert float(pm[2].abs().max().item()) == 0.0
    assert float(hm[1].abs().max().item()) == 0.0
    assert float(hm[2].abs().max().item()) == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_missing_vision_and_single_modality_nan_safety(name: str) -> None:
    torch.manual_seed(19)
    model = build_candidate(name, d_in=30, d_out=30, scale="2M").train()
    b = _make_async_batch(bsz=3, n_ev=18, seed=77)
    # Remove all VISION (source_id == 1) events across batch, and make sample 2 WRIST-only (source 2)
    b["source_ids"] = torch.where(b["source_ids"] == 1, torch.zeros_like(b["source_ids"]), b["source_ids"])
    b["source_ids"][2, :] = 2

    pred, lat, aux = model(
        b["times"],
        b["vals"],
        b["source_ids"],
        b["weights"],
        b["valid_mask"],
        b["q_times"],
        return_attn=True,
        arrival_times=b["arrival_times"],
    )
    assert torch.isfinite(pred).all()
    assert torch.isfinite(lat).all()
    assert "attn_weights" in aux and torch.isfinite(aux["attn_weights"]).all()

    loss = pred.square().mean()
    loss.backward()
    for pname, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {pname}"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize("dtype_time", [torch.float64, torch.float32])
def test_clock_shift_invariance_1000s(name: str, dtype_time: torch.dtype) -> None:
    torch.manual_seed(23)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_async_batch(bsz=3, n_ev=24, seed=88, dtype_time=dtype_time)
    if dtype_time == torch.float32:
        # Quantize test timestamps to binary-exact 1/256s ticks so +1000.0s in fp32 tests the model
        # itself without external 0.122ms fp32 ULP rounding of input tensors prior to forward().
        b["q_times"] = torch.round(b["q_times"] * 256.0) / 256.0
        b["times"] = torch.minimum(torch.round(b["times"] * 256.0) / 256.0, b["q_times"][:, 0:1] - (1.0 / 256.0))
        b["arrival_times"] = torch.minimum(
            torch.round(b["arrival_times"] * 256.0) / 256.0, b["q_times"][:, 0:1] - (1.0 / 256.0)
        )
    shift = torch.tensor(1000.0, dtype=dtype_time)

    with torch.no_grad():
        p1, h1, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )
        p2, h2, _ = model(
            b["times"] + shift,
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"] + shift,
            arrival_times=b["arrival_times"] + shift,
        )

    assert float((p1 - p2).abs().max().item()) < 1e-4
    assert float((h1 - h2).abs().max().item()) < 1e-4


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_arrival_order_and_simultaneous_timestamp_permutation_invariance(name: str) -> None:
    torch.manual_seed(29)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_async_batch(bsz=3, n_ev=18, seed=99, dtype_time=torch.float64)

    # Create simultaneous multi-sensor and same-sensor packets at identical timestamps
    t_sim = b["q_times"][:, 0:1] - 0.04
    b["times"][:, :6] = t_sim
    b["arrival_times"][:, :6] = t_sim + 0.01
    b["source_ids"][:, :6] = torch.tensor([[0, 1, 2, 0, 1, 2]], dtype=torch.long).expand(3, -1)
    b["valid_mask"][:, :] = True

    perm = torch.tensor([5, 12, 0, 17, 3, 8, 1, 14, 4, 9, 2, 16, 7, 11, 6, 15, 10, 13], dtype=torch.long)

    with torch.no_grad():
        p_orig, h_orig, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )
        p_perm, h_perm, _ = model(
            b["times"][:, perm],
            b["vals"][:, perm],
            b["source_ids"][:, perm],
            b["weights"][:, perm],
            b["valid_mask"][:, perm],
            b["q_times"],
            arrival_times=b["arrival_times"][:, perm],
        )

    assert float((p_orig - p_perm).abs().max().item()) < 1e-6
    assert float((h_orig - h_perm).abs().max().item()) < 1e-6


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_batch_size_and_padding_invariance(name: str) -> None:
    torch.manual_seed(31)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_async_batch(bsz=4, n_ev=16, seed=123)

    # Single-sample trimmed input for sample 0 vs padded 4-sample batch with garbage in padded columns
    valid_n0 = int(b["valid_mask"][0].sum().item())
    pad_extra = 10
    times_pad = torch.cat([b["times"], torch.full((4, pad_extra), -999.0)], dim=1)
    vals_pad = torch.cat([b["vals"], torch.full((4, pad_extra, 30), 1.0e6)], dim=1)
    srcs_pad = torch.cat([b["source_ids"], torch.full((4, pad_extra), 2, dtype=torch.long)], dim=1)
    w_pad = torch.cat([b["weights"], torch.full((4, pad_extra), 500.0)], dim=1)
    mask_pad = torch.cat([b["valid_mask"], torch.zeros((4, pad_extra), dtype=torch.bool)], dim=1)
    arr_pad = torch.cat([b["arrival_times"], torch.full((4, pad_extra), -999.0, dtype=torch.float64)], dim=1)

    with torch.no_grad():
        p_single, h_single, _ = model(
            b["times"][0:1, :valid_n0],
            b["vals"][0:1, :valid_n0],
            b["source_ids"][0:1, :valid_n0],
            b["weights"][0:1, :valid_n0],
            b["valid_mask"][0:1, :valid_n0],
            b["q_times"][0:1],
            arrival_times=b["arrival_times"][0:1, :valid_n0],
        )
        p_batched, h_batched, _ = model(
            times_pad,
            vals_pad,
            srcs_pad,
            w_pad,
            mask_pad,
            b["q_times"],
            arrival_times=arr_pad,
        )

    assert float((p_single[0] - p_batched[0]).abs().max().item()) < 1e-5
    assert float((h_single[0] - h_batched[0]).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_ablation_modes_and_finite_gradients(name: str) -> None:
    torch.manual_seed(37)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M")
    b = _make_async_batch(bsz=3, n_ev=20, seed=222)

    model.eval()
    with torch.no_grad():
        p_base, _, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )

        for mode in ("no_timestamps", "no_age", "no_modality_id", "no_cross_modal"):
            model.ablate_mode = mode
            p_abl, h_abl, _ = model(
                b["times"],
                b["vals"],
                b["source_ids"],
                b["weights"],
                b["valid_mask"],
                b["q_times"],
                arrival_times=b["arrival_times"],
            )
            assert torch.isfinite(p_abl).all() and torch.isfinite(h_abl).all()
            assert float((p_base - p_abl).abs().max().item()) > 1e-5, f"{name} ablate_mode={mode} had zero effect"

        # Under no_timestamps, altering timestamps within causal past must have 0.0 effect
        model.ablate_mode = "no_timestamps"
        t_alt = b["q_times"][:, 0:1] - 0.001
        p_nt1, _, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p_nt2, _, _ = model(
            t_alt.expand_as(b["times"]),
            b["vals"],
            b["source_ids"],
            b["weights"] * 7.0,
            b["valid_mask"],
            b["q_times"],
        )
        assert float((p_nt1 - p_nt2).abs().max().item()) == 0.0

    # Reset ablate_mode and verify finite backward gradients across all trainable parameters
    model.ablate_mode = None
    model.train()
    model.zero_grad(set_to_none=True)
    vals_req = b["vals"].clone().requires_grad_(True)
    pred, lat, _ = model(
        b["times"],
        vals_req,
        b["source_ids"],
        b["weights"],
        b["valid_mask"],
        b["q_times"],
        arrival_times=b["arrival_times"],
    )
    loss = pred.square().mean() + 0.1 * lat.square().mean()
    loss.backward()
    assert vals_req.grad is not None and torch.isfinite(vals_req.grad).all()
    n_with_grad = 0
    for pname, p in model.named_parameters():
        assert p.grad is not None, f"{name} parameter {pname} received None gradient"
        assert torch.isfinite(p.grad).all(), f"{name} parameter {pname} has non-finite gradient"
        n_with_grad += 1
    assert n_with_grad > 0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_no_cross_modal_strict_additive_independence_and_bf16_autocast(name: str) -> None:
    torch.manual_seed(43)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_async_batch(bsz=2, n_ev=18, seed=333)
    b["valid_mask"][:, :] = True
    b["source_ids"][:, :6] = 0
    b["source_ids"][:, 6:12] = 1
    b["source_ids"][:, 12:] = 2

    # Verify strict additive cross-modal decoupling under ablate_mode="no_cross_modal":
    # Delta from changing PROPRIO must be completely independent of VISION values!
    model.ablate_mode = "no_cross_modal"
    vals_prop_b = b["vals"].clone()
    vals_prop_b[:, :6, :] += 1.5
    vals_vis_shift = b["vals"].clone()
    vals_vis_shift[:, 6:12, :] -= 2.0
    vals_both = vals_prop_b.clone()
    vals_both[:, 6:12, :] -= 2.0

    with torch.no_grad():
        p00, _, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p10, _, _ = model(b["times"], vals_prop_b, b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p01, _, _ = model(b["times"], vals_vis_shift, b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p11, _, _ = model(b["times"], vals_both, b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])

    cross_interaction = ((p11 - p01) - (p10 - p00)).abs().max().item()
    assert float(cross_interaction) < 1e-5

    # Verify bfloat16 autocast compatibility (A100 mixed-precision path)
    model.ablate_mode = None
    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        p_bf16, h_bf16, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )
    assert p_bf16.dtype == torch.float32 and h_bf16.dtype == torch.float32
    assert torch.isfinite(p_bf16).all() and torch.isfinite(h_bf16).all()


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_shared_exp015_contract_validator(name: str) -> None:
    from exp015.contracts import validate_candidate_contract

    report = validate_candidate_contract(
        name=name,
        spec=CANDIDATE_SPECS[name],
        builder=build_candidate,
        scales_to_check=("2M", "8M", "32M"),
    )
    assert report["passed"] is True
    assert report["future_arrival_leakage"] == 0.0
    assert report["future_capture_leakage"] == 0.0
    assert report["empty_stream_max_abs"] == 0.0


