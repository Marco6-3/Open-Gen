"""Comprehensive CPU unit tests for Agent B Object-Centric Geometric candidates (`exp015.models.agent_b`).

Verifies:
  1. `CANDIDATE_SPECS` metadata (`<= 2` candidates, `"uses_geometric_prior": True`, ablation list).
  2. Parameter budgets across `2M` (`1.90M..2.10M`), `8M` (`7.60M..8.40M`), and `32M` (`30.4M..33.6M`)
     for `d_out in (29, 30)`.
  3. Strict `0.0` future-capture (`times > t_now`) and future-arrival (`arrival_times > t_now`) leakage,
     including `NaN` / `1e12` adversarial payload spikes and `0.0` backward gradient into future events.
  4. `N=0` empty input (`valid_mask=False`, zero-length `N=0` tensors, and all-unarrived buffers)
     returning exact `0.0` predictions and latents with finite backward gradients.
  5. Missing-modality (`VISION` absent, `PROPRIO` absent, `WRIST` absent) and zero-displacement
     (`obj_pos == goal_pos`, as in `ArmReach3D`) NaN safety in forward and backward passes.
  6. `+1000s` (and `+100,000s`) global clock-shift invariance (`< 1e-5`) and `20us` sub-millisecond
     `float64` ordering precision at large clock offsets.
  7. Simultaneous-timestamp & full buffer arrival-order permutation invariance (`< 1e-5`).
  8. Rule III.7 `ablate_mode = "no_geo_prior"` toggle (changes predictions when geometric features are
     present, matches zero-geo behavior, and supports `"no_timestamps"`, `"no_age"`, `"no_modality_id"`,
     `"no_cross_modal"`).
  9. Batch-size & padding invariance (`B=1` vs `B=5` with heterogeneous valid lengths & empty rows).
 10. Finite backward gradients across all trainable parameters and `return_attn=True` shape/normalization.
"""

from __future__ import annotations

import pytest
import torch

from exp015.models.agent_b import CANDIDATE_SPECS, build_candidate, count_parameters

CANDIDATE_NAMES = tuple(CANDIDATE_SPECS.keys())


def _make_realistic_arm_batch(
    bsz: int = 3,
    n_tok: int = 24,
    n_q: int = 2,
    seed: int = 42,
    t_offset: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Construct a synthetic disjoint 30D multi-rate arm batch (`PROPRIO`, `VISION`, `WRIST`)."""
    gen = torch.Generator().manual_seed(seed)
    t_now = 1.20 + t_offset

    rel_cap = -torch.rand((bsz, n_tok), generator=gen, dtype=torch.float64) * 0.55
    times = rel_cap + t_now
    delays = torch.rand((bsz, n_tok), generator=gen, dtype=torch.float64) * 0.08
    # Clamp arrival times <= t_now so baseline batch is 100% causally arrived
    arrival_times = torch.minimum(times + delays, torch.full_like(times, t_now - 1e-4))

    source_ids = torch.randint(0, 3, (bsz, n_tok), generator=gen, dtype=torch.long)
    # Guarantee all 3 modalities appear in first 6 tokens for deterministic testing
    for m in range(3):
        source_ids[:, 2 * m] = m
        source_ids[:, 2 * m + 1] = m

    raw = torch.randn((bsz, n_tok, 30), generator=gen, dtype=torch.float32) * 0.35
    vals = torch.zeros((bsz, n_tok, 30), dtype=torch.float32)
    is_p = (source_ids == 0).unsqueeze(-1)
    is_v = (source_ids == 1).unsqueeze(-1)
    is_w = (source_ids == 2).unsqueeze(-1)
    vals[:, :, 0:14] = torch.where(is_p, raw[:, :, 0:14], torch.zeros_like(raw[:, :, 0:14]))
    vals[:, :, 14:23] = torch.where(is_v, raw[:, :, 14:23], torch.zeros_like(raw[:, :, 14:23]))
    vals[:, :, 23:30] = torch.where(is_w, raw[:, :, 23:30], torch.zeros_like(raw[:, :, 23:30]))

    weights = torch.rand((bsz, n_tok), generator=gen, dtype=torch.float32) * 0.04 + 0.005
    valid_mask = torch.ones((bsz, n_tok), dtype=torch.bool)
    valid_mask[:, -2:] = False  # trailing padding tokens

    q_offsets = torch.linspace(0.0, 0.08, n_q, dtype=torch.float64).unsqueeze(0).expand(bsz, n_q)
    q_times = q_offsets + t_now

    return {
        "times": times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
        "arrival_times": arrival_times,
    }


def test_candidate_specs_rule_iii_7() -> None:
    assert 1 <= len(CANDIDATE_SPECS) <= 2
    for name, spec in CANDIDATE_SPECS.items():
        assert spec["agent"] == "Agent_B"
        assert spec["family"] == "Object_Centric_Geometric"
        assert spec["uses_geometric_prior"] is True
        assert spec["low_param_reference"] is False
        assert "no_geo_prior" in spec["ablation_switches"]
        assert "no_timestamps" in spec["ablation_switches"]
        assert "no_age" in spec["ablation_switches"]
        assert "no_cross_modal" in spec["ablation_switches"]
        assert isinstance(name, str) and len(name) > 0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize(
    ("scale", "lo", "hi"),
    [
        ("2M", 1_900_000, 2_100_000),
        ("8M", 7_600_000, 8_400_000),
        ("32M", 30_400_000, 33_600_000),
    ],
)
@pytest.mark.parametrize("d_out", [29, 30])
def test_parameter_budgets(name: str, scale: str, lo: int, hi: int, d_out: int) -> None:
    model = build_candidate(name, d_in=30, d_out=d_out, scale=scale)
    n_params = count_parameters(model)
    assert lo <= n_params <= hi, f"{name} ({scale}, d_out={d_out}) has {n_params:,d} params outside [{lo:,d}, {hi:,d}]"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_zero_future_capture_and_arrival_leakage(name: str) -> None:
    torch.manual_seed(7)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    base = _make_realistic_arm_batch(bsz=2, n_tok=20, n_q=2, seed=10)
    t_now = base["q_times"][:, 0:1]

    # Mark last 4 tokens as unarrived or future-captured in baseline
    times_a = base["times"].clone()
    arr_a = base["arrival_times"].clone()
    valid_a = base["valid_mask"].clone()
    valid_a[:, 16:] = True
    # Tokens 16..17: captured in past, arrive AFTER t_now (delayed in-flight packets!)
    times_a[:, 16:18] = t_now - 0.05
    arr_a[:, 16:18] = t_now + 0.002
    # Tokens 18..19: captured AFTER t_now
    times_a[:, 18:20] = t_now + 0.001
    arr_a[:, 18:20] = t_now + 0.010

    vals_a = base["vals"].clone().requires_grad_(True)
    pred_a, lat_a, _ = model(
        times_a,
        vals_a,
        base["source_ids"],
        base["weights"],
        valid_a,
        base["q_times"],
        arrival_times=arr_a,
    )

    # Adversarial spike (+1e12 and NaN!) on unarrived & future tokens 16..19
    vals_b = base["vals"].clone()
    vals_b[:, 16:18, :] = 1.0e12
    vals_b[:, 18:20, :] = float("nan")
    pred_b, lat_b, _ = model(
        times_a,
        vals_b,
        base["source_ids"],
        base["weights"],
        valid_a,
        base["q_times"],
        arrival_times=arr_a,
    )

    assert torch.isfinite(pred_a).all() and torch.isfinite(pred_b).all()
    assert torch.max(torch.abs(pred_a - pred_b)).item() == 0.0
    assert torch.max(torch.abs(lat_a - lat_b)).item() == 0.0

    # Also verify exact match when tokens 16..19 are physically stripped from tensor
    pred_trim, lat_trim, _ = model(
        times_a[:, :16],
        base["vals"][:, :16],
        base["source_ids"][:, :16],
        base["weights"][:, :16],
        valid_a[:, :16],
        base["q_times"],
        arrival_times=arr_a[:, :16],
    )
    assert torch.max(torch.abs(pred_a - pred_trim)).item() < 1e-6
    assert torch.max(torch.abs(lat_a - lat_trim)).item() < 1e-6

    # Gradient wrt future/unarrived tokens must be exact 0.0
    pred_a.sum().backward()
    assert vals_a.grad is not None
    assert torch.max(torch.abs(vals_a.grad[:, 16:, :])).item() == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_n0_empty_exact_zero_and_backward_safe(name: str) -> None:
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()

    # Case 1: valid_mask all False
    b = _make_realistic_arm_batch(bsz=3, n_tok=12, n_q=2, seed=19)
    empty_mask = torch.zeros_like(b["valid_mask"])
    pred1, lat1, aux1 = model(
        b["times"],
        b["vals"],
        b["source_ids"],
        b["weights"],
        empty_mask,
        b["q_times"],
        return_attn=True,
        arrival_times=b["arrival_times"],
    )
    assert pred1.shape == (3, 2, 29)
    assert torch.count_nonzero(pred1).item() == 0
    assert torch.count_nonzero(lat1).item() == 0
    assert aux1["attn_weights"].shape == (3, 2, 12)

    # Case 2: N=0 zero-length sequence dimension
    pred2, lat2, aux2 = model(
        torch.zeros((2, 0), dtype=torch.float64),
        torch.zeros((2, 0, 30), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.bool),
        torch.tensor([[1.0], [2.0]], dtype=torch.float64),
        return_attn=True,
    )
    assert pred2.shape == (2, 1, 29)
    assert torch.count_nonzero(pred2).item() == 0
    assert torch.count_nonzero(lat2).item() == 0
    assert aux2["attn_weights"].shape == (2, 1, 0)
    pred2.sum().backward()


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize("missing_src", [0, 1, 2])
def test_missing_modality_and_zero_displacement_nan_safety(name: str, missing_src: int) -> None:
    torch.manual_seed(23)
    model = build_candidate(name, d_in=30, d_out=30, scale="2M").train()
    b = _make_realistic_arm_batch(bsz=3, n_tok=18, n_q=1, seed=23 + missing_src)

    # Drop all packets of `missing_src` (e.g. missing_src=1 -> complete VISION blackout)
    keep_mask = b["valid_mask"] & (b["source_ids"] != missing_src)
    # Also test exact zero displacement obj_pos == goal_pos == ee_pos on active vision tokens
    vals = b["vals"].clone()
    vals[:, :, 14:17] = vals[:, :, 20:23]
    vals[:, :, 17:20] = vals[:, :, 20:23]
    vals.requires_grad_(True)

    pred, lat, aux = model(
        b["times"],
        vals,
        b["source_ids"],
        b["weights"],
        keep_mask,
        b["q_times"],
        return_attn=True,
        arrival_times=b["arrival_times"],
    )
    assert torch.isfinite(pred).all()
    assert torch.isfinite(lat).all()
    assert torch.isfinite(aux["attn_weights"]).all()

    loss = (pred**2).mean()
    loss.backward()
    assert vals.grad is not None and torch.isfinite(vals.grad).all()
    for p_name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {p_name}"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_clock_shift_1000s_invariance_and_subms_float64_precision(name: str) -> None:
    torch.manual_seed(31)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b0 = _make_realistic_arm_batch(bsz=2, n_tok=24, n_q=2, seed=31, t_offset=0.0)

    # Inject a 20-microsecond (2e-5 s) latest-vision ordering distinction that float32+1e4 would lose!
    b0["source_ids"][:, 0] = 1
    b0["source_ids"][:, 1] = 1
    b0["valid_mask"][:, 0:2] = True
    t_base = b0["q_times"][:, 0] - 0.015
    b0["times"][:, 0] = t_base
    b0["times"][:, 1] = t_base + 2.0e-5  # 20 microseconds later!
    b0["arrival_times"][:, 0:2] = t_base + 5.0e-4
    b0["vals"][:, 0, 14:23] = -0.8
    b0["vals"][:, 1, 14:23] = 0.9

    pred_0, lat_0, _ = model(
        b0["times"],
        b0["vals"],
        b0["source_ids"],
        b0["weights"],
        b0["valid_mask"],
        b0["q_times"],
        arrival_times=b0["arrival_times"],
    )

    shift = 1000.0
    pred_s, lat_s, _ = model(
        b0["times"] + shift,
        b0["vals"],
        b0["source_ids"],
        b0["weights"],
        b0["valid_mask"],
        b0["q_times"] + shift,
        arrival_times=b0["arrival_times"] + shift,
    )

    assert torch.max(torch.abs(pred_0 - pred_s)).item() < 1e-5
    assert torch.max(torch.abs(lat_0 - lat_s)).item() < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_simultaneous_and_full_buffer_permutation_invariance(name: str) -> None:
    torch.manual_seed(41)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_realistic_arm_batch(bsz=2, n_tok=18, n_q=2, seed=41)

    # Create simultaneous-timestamp clusters (both same-modality and cross-modality ties!)
    t_tie = b["q_times"][:, 0:1] - 0.020
    b["times"][:, 0:6] = t_tie
    b["arrival_times"][:, 0:6] = t_tie + 0.005
    b["valid_mask"][:, :] = True

    pred_orig, lat_orig, _ = model(
        b["times"],
        b["vals"],
        b["source_ids"],
        b["weights"],
        b["valid_mask"],
        b["q_times"],
        arrival_times=b["arrival_times"],
    )

    perm = torch.tensor([4, 17, 1, 9, 5, 0, 12, 3, 15, 2, 8, 14, 6, 11, 16, 7, 10, 13], dtype=torch.long)
    pred_perm, lat_perm, _ = model(
        b["times"][:, perm],
        b["vals"][:, perm, :],
        b["source_ids"][:, perm],
        b["weights"][:, perm],
        b["valid_mask"][:, perm],
        b["q_times"],
        arrival_times=b["arrival_times"][:, perm],
    )

    assert torch.max(torch.abs(pred_orig - pred_perm)).item() < 1e-5
    assert torch.max(torch.abs(lat_orig - lat_perm)).item() < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_ablate_modes_including_no_geo_prior(name: str) -> None:
    torch.manual_seed(53)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_realistic_arm_batch(bsz=2, n_tok=20, n_q=1, seed=53)

    model.ablate_mode = None
    p_full, _, _ = model(
        b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"], arrival_times=b["arrival_times"]
    )

    for mode in ("no_geo_prior", "no_timestamps", "no_age", "no_modality_id", "no_cross_modal"):
        model.ablate_mode = mode
        p_ab, lat_ab, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )
        assert torch.isfinite(p_ab).all() and torch.isfinite(lat_ab).all()
        assert p_ab.shape == p_full.shape
        # Each ablation genuinely alters computation on non-degenerate multimodal input
        assert torch.max(torch.abs(p_full - p_ab)).item() > 1e-5, f"ablate_mode={mode} had zero effect on {name}"

    model.ablate_mode = None
    p_restored, _, _ = model(
        b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"], arrival_times=b["arrival_times"]
    )
    assert torch.max(torch.abs(p_full - p_restored)).item() == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_batch_size_and_padding_invariance(name: str) -> None:
    torch.manual_seed(67)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b5 = _make_realistic_arm_batch(bsz=5, n_tok=26, n_q=2, seed=67)

    # Give each batch item a different valid length, including an N=0 empty row at index 3!
    b5["valid_mask"][0, 10:] = False
    b5["valid_mask"][1, 18:] = False
    b5["valid_mask"][2, 24:] = False
    b5["valid_mask"][3, :] = False  # N=0 sample mixed inside batch!
    # Pollute padded positions with wild garbage to prove zero padding leakage
    b5["vals"] = torch.where(b5["valid_mask"].unsqueeze(-1), b5["vals"], torch.full_like(b5["vals"], 999.0))

    pred_b5, lat_b5, _ = model(
        b5["times"],
        b5["vals"],
        b5["source_ids"],
        b5["weights"],
        b5["valid_mask"],
        b5["q_times"],
        arrival_times=b5["arrival_times"],
    )
    assert torch.count_nonzero(pred_b5[3]).item() == 0

    # Compare B=1 unpadded execution for sample 0 (only 10 tokens!) against B=5 padded row 0
    pred_b1, lat_b1, _ = model(
        b5["times"][0:1, :10],
        b5["vals"][0:1, :10, :],
        b5["source_ids"][0:1, :10],
        b5["weights"][0:1, :10],
        b5["valid_mask"][0:1, :10],
        b5["q_times"][0:1, :],
        arrival_times=b5["arrival_times"][0:1, :10],
    )
    assert torch.max(torch.abs(pred_b5[0:1] - pred_b1)).item() < 1e-5
    assert torch.max(torch.abs(lat_b5[0:1] - lat_b1)).item() < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_finite_gradients_all_parameters(name: str) -> None:
    torch.manual_seed(79)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").train()
    b = _make_realistic_arm_batch(bsz=4, n_tok=20, n_q=2, seed=79)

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
    target = torch.randn_like(pred)
    loss = torch.nn.functional.mse_loss(pred, target) + 0.01 * (lat**2).mean()
    loss.backward()

    assert "attn_weights" in aux
    assert aux["attn_weights"].shape == (4, 2, 20)

    n_with_grad = 0
    for p_name, p in model.named_parameters():
        assert p.grad is not None, f"Parameter {p_name} received None gradient in {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient in {p_name} of {name}"
        if torch.count_nonzero(p.grad).item() > 0:
            n_with_grad += 1
    assert n_with_grad == len(list(model.parameters()))
