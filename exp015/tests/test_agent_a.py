"""Self-contained PyTorch CPU unit & contract tests for Agent A (`exp015.models.agent_a`).

Verifies:
  1. Registry discovery & `CANDIDATE_SPECS` metadata schema (`<= 2` novel candidates, `uses_geometric_prior=False`).
  2. Exact parameter budgets across `2M` (`1.90M..2.10M`), `8M` (`7.50M..8.50M`), and `32M` (`30.0M..34.0M`)
     for both `d_out = 29` (Reach/Push) and `d_out = 30` (Grasp).
  3. Zero (`0.0`) future-arrival (`t_arrival > t_now`) and future-capture (`t_capture > t_now`) leakage in
     both forward predictions and backward gradients, including extreme payload spikes (`1e8`, `NaN`).
  4. Sub-millisecond (`20 us`) `float64` causal boundary precision around `t_now = 1000.0s`.
  5. Exact `0.0` tensor output on `N = 0` empty streams (all-False mask, 0-length sequence, all-unarrived,
     and mixed empty/non-empty batch rows).
  6. Missing-modality (`VISION` completely absent, or dual `PROPRIO`+`VISION` absent) NaN safety.
  7. Global clock-shift invariance (`+1000.0s` and `-2500.0s`, `< 1e-4`).
  8. Simultaneous same-timestamp permutation invariance (both cross-modality and same-modality co-temporal
     packets!) and arbitrary arrival-order permutation invariance.
  9. Batch-size & padding invariance (`B = 1` trimmed vs `B = 4` padded with dummy/unarrived slots).
  10. Phase 4 `ablate_mode` switches (`no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal`) and
      finite backward gradients across all trainable parameters.
"""

from __future__ import annotations

import pytest
import torch

from exp015.models.agent_a import CANDIDATE_SPECS, build_candidate

CANDIDATE_NAMES = tuple(CANDIDATE_SPECS.keys())


def _count_trainable_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _make_async_batch(
    bsz: int = 4,
    n_events: int = 24,
    n_queries: int = 2,
    seed: int = 42,
    include_vision: bool = True,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    # Binary-exact sub-millisecond timestamps in [0.05, 0.60]
    times = (torch.randint(50, 600, (bsz, n_events), generator=g, dtype=torch.int64).to(torch.float32)) / 1024.0
    delays = (torch.randint(1, 30, (bsz, n_events), generator=g, dtype=torch.int64).to(torch.float32)) / 1024.0
    t_now = torch.full((bsz, 1), 620.0 / 1024.0, dtype=torch.float32)
    arrival_times = torch.minimum(times + delays, t_now - (1.0 / 1024.0))

    if include_vision:
        source_ids = torch.randint(0, 3, (bsz, n_events), generator=g, dtype=torch.long)
    else:
        source_ids = torch.randint(0, 2, (bsz, n_events), generator=g, dtype=torch.long) * 2  # only 0 and 2

    raw_vals = torch.randn((bsz, n_events, 30), generator=g, dtype=torch.float32)
    vals = torch.zeros_like(raw_vals)
    slices = ((0, 14), (14, 23), (23, 30))
    for m, (lo, hi) in enumerate(slices):
        vals[:, :, lo:hi] = torch.where(
            (source_ids == m).unsqueeze(-1),
            raw_vals[:, :, lo:hi],
            torch.zeros_like(raw_vals[:, :, lo:hi]),
        )

    weights = torch.full((bsz, n_events), 0.02, dtype=torch.float32)
    valid_mask = torch.ones((bsz, n_events), dtype=torch.bool)
    valid_mask[:, -3:] = False

    q_offsets = (torch.arange(n_queries, dtype=torch.float32) * (16.0 / 1024.0)).unsqueeze(0)
    q_times = t_now + q_offsets
    return {
        "times": times,
        "arrival_times": arrival_times,
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times,
    }


def test_candidate_specs_schema() -> None:
    assert 1 <= len(CANDIDATE_SPECS) <= 2
    for name, spec in CANDIDATE_SPECS.items():
        assert isinstance(name, str) and name.startswith("TAF-")
        assert spec["agent"] == "Agent_A"
        assert spec["family"] == "Temporal_Anchor_Fusion"
        assert spec["uses_geometric_prior"] is False
        assert spec["low_param_reference"] is False
        for req_sw in ("no_timestamps", "no_age", "no_modality_id", "no_cross_modal"):
            assert req_sw in spec["ablation_switches"]


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize(
    ("scale", "lo_p", "hi_p"),
    [
        ("2M", 1_900_000, 2_100_000),
        ("8M", 7_500_000, 8_500_000),
        ("32M", 30_000_000, 34_000_000),
    ],
)
@pytest.mark.parametrize("d_out", [29, 30])
def test_parameter_budgets_all_scales(name: str, scale: str, lo_p: int, hi_p: int, d_out: int) -> None:
    model = build_candidate(name, d_in=30, d_out=d_out, scale=scale)
    n_trainable = _count_trainable_params(model)
    n_total = sum(p.numel() for p in model.parameters())
    assert n_trainable == n_total
    assert lo_p <= n_trainable <= hi_p, f"{name}@{scale} (d_out={d_out}) has {n_trainable:,} params"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_zero_future_arrival_and_capture_leakage(name: str) -> None:
    torch.manual_seed(101)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    batch = _make_async_batch(bsz=3, n_events=20, n_queries=2, seed=101)

    # 1. Future arrival (t_capture < t_now, but t_arrival > t_now) with huge spikes & NaNs
    ba = {k: v.clone() for k, v in batch.items()}
    bb = {k: v.clone() for k, v in batch.items()}
    for idx in (2, 7, 13):
        ba["valid_mask"][:, idx] = True
        bb["valid_mask"][:, idx] = True
        ba["arrival_times"][:, idx] = ba["q_times"][:, 0] + 0.005
        bb["arrival_times"][:, idx] = bb["q_times"][:, 0] + 0.005
        ba["vals"][:, idx, :] = -1e4
        bb["vals"][:, idx, :] = 1e8
    bb["vals"][0, 7, 0] = float("nan")

    pa, la, _ = model(
        ba["times"],
        ba["vals"],
        ba["source_ids"],
        ba["weights"],
        ba["valid_mask"],
        ba["q_times"],
        arrival_times=ba["arrival_times"],
    )
    pb, lb, _ = model(
        bb["times"],
        bb["vals"],
        bb["source_ids"],
        bb["weights"],
        bb["valid_mask"],
        bb["q_times"],
        arrival_times=bb["arrival_times"],
    )
    assert torch.isfinite(pa).all() and torch.isfinite(pb).all()
    assert float((pa - pb).abs().max().item()) == 0.0
    assert float((la - lb).abs().max().item()) == 0.0

    # 2. Future capture (t_capture > t_now when arrival_times is None) + gradient zero-leakage check
    vals_req = batch["vals"].clone()
    times_c = batch["times"].clone()
    mask_c = batch["valid_mask"].clone()
    mask_c[:, 5] = True
    times_c[:, 5] = batch["q_times"][:, 0] + 1e-4
    vals_req[:, 5, :] = 500.0
    vals_req.requires_grad_(True)

    pred_c, _, _ = model(times_c, vals_req, batch["source_ids"], batch["weights"], mask_c, batch["q_times"])
    pred_c.sum().backward()
    assert vals_req.grad is not None
    assert float(vals_req.grad[:, 5, :].abs().max().item()) == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_submillisecond_float64_causal_boundary(name: str) -> None:
    """Verify 20-microsecond float64 boundary discrimination at t_now = 1000.0s (where fp32 ULP is ~61us)."""
    torch.manual_seed(202)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()

    t_now = torch.tensor([[1000.0]], dtype=torch.float64)
    # Event 0 arrived at 999.95s; Event 1 arrived at 1000.000020s (+20 us after t_now!)
    times = torch.tensor([[999.95, 999.99]], dtype=torch.float64)
    arr_times = torch.tensor([[999.96, 1000.0 + 2e-5]], dtype=torch.float64)
    vals_1 = torch.ones((1, 2, 30), dtype=torch.float32)
    vals_2 = vals_1.clone()
    vals_2[0, 1, :] = 999.0
    srcs = torch.tensor([[0, 1]], dtype=torch.long)
    w = torch.tensor([[0.02, 0.02]], dtype=torch.float32)
    mask = torch.tensor([[True, True]], dtype=torch.bool)

    p1, _, _ = model(times, vals_1, srcs, w, mask, t_now, arrival_times=arr_times)
    p2, _, _ = model(times, vals_2, srcs, w, mask, t_now, arrival_times=arr_times)
    assert float((p1 - p2).abs().max().item()) == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_empty_stream_exact_zero_output(name: str) -> None:
    torch.manual_seed(303)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    batch = _make_async_batch(bsz=4, n_events=12, n_queries=3, seed=303)

    # Case A: all valid_mask == False
    mask_none = torch.zeros_like(batch["valid_mask"])
    p_none, l_none, aux_none = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        mask_none,
        batch["q_times"],
        return_attn=True,
        arrival_times=batch["arrival_times"],
    )
    assert torch.isfinite(p_none).all() and torch.isfinite(l_none).all()
    assert float(p_none.abs().max().item()) == 0.0
    assert float(l_none.abs().max().item()) == 0.0
    assert "attn_weights" in aux_none

    # Case B: 0-column sequence [B, 0, 30]
    p_zlen, l_zlen, _ = model(
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0, 30), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.bool),
        torch.ones((2, 1), dtype=torch.float32),
    )
    assert p_zlen.shape == (2, 1, 29)
    assert float(p_zlen.abs().max().item()) == 0.0
    assert float(l_zlen.abs().max().item()) == 0.0

    # Case C: Mixed batch where row 1 has valid_mask=False and row 2 has all arrival_times > t_now
    b_mix = {k: v.clone() for k, v in batch.items()}
    b_mix["valid_mask"][1].zero_()
    b_mix["arrival_times"][2] = b_mix["q_times"][2, 0] + 0.50
    p_mix, l_mix, _ = model(
        b_mix["times"],
        b_mix["vals"],
        b_mix["source_ids"],
        b_mix["weights"],
        b_mix["valid_mask"],
        b_mix["q_times"],
        arrival_times=b_mix["arrival_times"],
    )
    assert torch.isfinite(p_mix).all()
    assert float(p_mix[1].abs().max().item()) == 0.0
    assert float(p_mix[2].abs().max().item()) == 0.0
    assert float(l_mix[1].abs().max().item()) == 0.0
    assert float(l_mix[2].abs().max().item()) == 0.0
    assert float(p_mix[0].abs().max().item()) > 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_missing_vision_and_single_modality_nan_safety(name: str) -> None:
    torch.manual_seed(404)
    model = build_candidate(name, d_in=30, d_out=30, scale="2M").train()

    # 1. Completely missing VISION (source_id == 1 absent)
    b_novis = _make_async_batch(bsz=3, n_events=16, n_queries=2, seed=404, include_vision=False)
    pred, lat, aux = model(
        b_novis["times"],
        b_novis["vals"],
        b_novis["source_ids"],
        b_novis["weights"],
        b_novis["valid_mask"],
        b_novis["q_times"],
        return_attn=True,
        arrival_times=b_novis["arrival_times"],
    )
    assert torch.isfinite(pred).all() and torch.isfinite(lat).all()
    if "modality_present" in aux:
        assert not bool(aux["modality_present"][:, :, 1].any().item())

    # 2. Only WRIST present with N = 1 single event per sample + backward check
    b_wrist = _make_async_batch(bsz=2, n_events=4, n_queries=1, seed=405, include_vision=False)
    b_wrist["source_ids"].fill_(2)
    b_wrist["valid_mask"].zero_()
    b_wrist["valid_mask"][:, 0] = True
    p_w, l_w, _ = model(
        b_wrist["times"],
        b_wrist["vals"],
        b_wrist["source_ids"],
        b_wrist["weights"],
        b_wrist["valid_mask"],
        b_wrist["q_times"],
        arrival_times=b_wrist["arrival_times"],
    )
    loss = (p_w.pow(2).mean() + l_w.pow(2).mean())
    loss.backward()
    assert torch.isfinite(loss)
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize("shift_s", [1000.0, -2500.0])
def test_global_clock_shift_invariance(name: str, shift_s: float) -> None:
    torch.manual_seed(505)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    batch = _make_async_batch(bsz=3, n_events=22, n_queries=2, seed=505)

    p_ref, l_ref, _ = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        arrival_times=batch["arrival_times"],
    )
    p_shift, l_shift, _ = model(
        batch["times"] + shift_s,
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"] + shift_s,
        arrival_times=batch["arrival_times"] + shift_s,
    )
    assert float((p_ref - p_shift).abs().max().item()) < 1e-4
    assert float((l_ref - l_shift).abs().max().item()) < 1e-4


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_simultaneous_timestamp_and_arrival_permutation_invariance(name: str) -> None:
    torch.manual_seed(606)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    batch = _make_async_batch(bsz=3, n_events=18, n_queries=2, seed=606)

    # Force 3 cross-modality co-temporal events (slots 0,1,2) AND 3 same-modality co-temporal events (slots 3,4,5)!
    t_simul_a = torch.full((3,), 400.0 / 1024.0, dtype=torch.float32)
    t_simul_b = torch.full((3,), 520.0 / 1024.0, dtype=torch.float32)
    for k, m in enumerate((0, 1, 2)):
        batch["times"][:, k] = t_simul_a
        batch["arrival_times"][:, k] = t_simul_a + (4.0 / 1024.0)
        batch["source_ids"][:, k] = m
        batch["valid_mask"][:, k] = True
    for k in (3, 4, 5):
        batch["times"][:, k] = t_simul_b
        batch["arrival_times"][:, k] = t_simul_b + (2.0 / 1024.0)
        batch["source_ids"][:, k] = 0  # Same modality, distinct random payloads!
        batch["vals"][:, k, 0:14] = torch.randn((3, 14))
        batch["valid_mask"][:, k] = True

    # Also assign asymmetric external `weights` on slots 3,4,5 to prove internal symmetric crowding immunity
    w_asym = batch["weights"].clone()
    w_asym[:, 3] = 0.25
    w_asym[:, 4] = 1e-5
    w_asym[:, 5] = 0.08

    p_orig, l_orig, _ = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        w_asym,
        batch["valid_mask"],
        batch["q_times"],
        arrival_times=batch["arrival_times"],
    )

    # Permute simultaneous events & entire valid sequence order, even WITHOUT permuting external `w_asym`!
    perm = torch.tensor([2, 0, 1, 5, 3, 4, 14, 11, 9, 6, 13, 8, 7, 12, 10, 17, 15, 16], dtype=torch.long)
    p_perm, l_perm, _ = model(
        batch["times"][:, perm],
        batch["vals"][:, perm],
        batch["source_ids"][:, perm],
        w_asym,
        batch["valid_mask"][:, perm],
        batch["q_times"],
        arrival_times=batch["arrival_times"][:, perm],
    )
    assert float((p_orig - p_perm).abs().max().item()) < 1e-5
    assert float((l_orig - l_perm).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_batch_size_and_padding_invariance_b1_vs_b4(name: str) -> None:
    torch.manual_seed(707)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b4 = _make_async_batch(bsz=4, n_events=28, n_queries=2, seed=707)
    # Give sample 0 only 9 valid tokens and 19 padded tokens (some with valid_mask=False, some unarrived)
    b4["valid_mask"][0, 9:22] = False
    b4["valid_mask"][0, 22:] = True
    b4["arrival_times"][0, 22:] = b4["q_times"][0, 0] + 0.25
    b4["vals"][0, 9:] = 42.0

    p_b4, l_b4, _ = model(
        b4["times"],
        b4["vals"],
        b4["source_ids"],
        b4["weights"],
        b4["valid_mask"],
        b4["q_times"],
        arrival_times=b4["arrival_times"],
    )

    # Evaluate sample 0 alone (B=1) trimmed strictly to its 9 valid arrived tokens
    p_b1, l_b1, _ = model(
        b4["times"][0:1, :9],
        b4["vals"][0:1, :9],
        b4["source_ids"][0:1, :9],
        b4["weights"][0:1, :9],
        b4["valid_mask"][0:1, :9],
        b4["q_times"][0:1],
        arrival_times=b4["arrival_times"][0:1, :9],
    )
    assert float((p_b4[0:1] - p_b1).abs().max().item()) < 1e-5
    assert float((l_b4[0:1] - l_b1).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_ablation_modes_and_finite_backward_gradients(name: str) -> None:
    torch.manual_seed(808)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    batch = _make_async_batch(bsz=3, n_events=18, n_queries=2, seed=808)

    p_full, _, _ = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        arrival_times=batch["arrival_times"],
    )

    for mode in ("no_timestamps", "no_age", "no_modality_id", "no_cross_modal"):
        model.ablate_mode = mode
        p_abl, l_abl, _ = model(
            batch["times"],
            batch["vals"],
            batch["source_ids"],
            batch["weights"],
            batch["valid_mask"],
            batch["q_times"],
            arrival_times=batch["arrival_times"],
        )
        assert torch.isfinite(p_abl).all() and torch.isfinite(l_abl).all()
        assert float((p_full - p_abl).abs().max().item()) > 1e-5, f"{name}: {mode} had no effect"

        if mode == "no_timestamps":
            # Under no_timestamps, altering historical capture timestamps (while remaining <= t_now) has 0.0 effect
            t_alt = torch.where(batch["valid_mask"], batch["q_times"][:, 0:1] - 0.33, batch["times"])
            p_alt, _, _ = model(
                t_alt,
                batch["vals"],
                batch["source_ids"],
                batch["weights"],
                batch["valid_mask"],
                batch["q_times"],
                arrival_times=batch["arrival_times"],
            )
            assert float((p_abl - p_alt).abs().max().item()) < 1e-6

        if mode == "no_modality_id":
            # Under no_modality_id, changing source_ids (keeping vals fixed) has 0.0 effect
            s_alt = (batch["source_ids"] + 1) % 3
            p_salt, _, _ = model(
                batch["times"],
                batch["vals"],
                s_alt,
                batch["weights"],
                batch["valid_mask"],
                batch["q_times"],
                arrival_times=batch["arrival_times"],
            )
            assert float((p_abl - p_salt).abs().max().item()) < 1e-6

    # Reset ablate_mode and verify end-to-end backward gradients across ALL parameters
    model.ablate_mode = None
    model.train()
    model.zero_grad(set_to_none=True)
    pred, lat, aux = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        return_attn=True,
        arrival_times=batch["arrival_times"],
    )
    assert "attn_weights" in aux and torch.isfinite(aux["attn_weights"]).all()
    target = torch.randn_like(pred)
    loss = torch.nn.functional.mse_loss(pred, target) + 0.01 * lat.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)

    n_with_grad = 0
    for pname, param in model.named_parameters():
        assert param.grad is not None, f"{name}: missing grad on {pname}"
        assert torch.isfinite(param.grad).all(), f"{name}: non-finite grad on {pname}"
        if float(param.grad.abs().max().item()) > 0.0:
            n_with_grad += 1
    assert n_with_grad == len(list(model.parameters()))
