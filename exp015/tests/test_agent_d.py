"""Self-contained PyTorch CPU unit tests for Agent D (Multi-Rate Hierarchical Networks).

Verifies for all registered candidates in `exp015.models.agent_d`:
  1. `2M` (`1.90M..2.10M`), `8M` (`7.50M..8.50M`), and `32M` (`30.0M..34.0M`) parameter budgets
     across `d_out in (29, 30)` and `"uses_geometric_prior": False` metadata contract.
  2. Strict `float64` causality: `0.0` future-capture (`times > t_now`) and `0.0` future-arrival
     (`arrival_times > t_now`) leakage (both finite payload spike invariance and exact `0.0`
     autograd input gradient), plus `20 us` sub-millisecond `float64` ordering precision at `t = 1e4 s`.
  3. Exact `0.0` output fallback on `N = 0` empty tensors, all-False `valid_mask`, all-unarrived
     packets, and empty rows inside mixed batches.
  4. Missing-vision (`source_id == 1` absent) and single-modality-only forward & backward NaN safety.
  5. `+1000.0 s` global clock-shift invariance (`< 1e-4`).
  6. Simultaneous-timestamp (`dt = 0`) & general arrival-order permutation invariance (`< 1e-5`).
  7. Batch-size & padding-garbage invariance (`B = 1` trimmed vs `B = 5` padded, `< 1e-5`).
  8. Active `model.ablate_mode` hooks (`"no_timestamps"`, `"no_age"`, `"no_cross_modal"`,
     `"no_modality_id"`), zero cross-modal mixed partials under `"no_cross_modal"`, and finite
     backward gradients for all trainable parameters.
"""

from __future__ import annotations

import pytest
import torch
from torch import Tensor

from exp015.models.agent_d import (
    CANDIDATE_SPECS,
    DEFAULT_SOURCE_SLICES,
    build_candidate,
    count_parameters,
)

CANDIDATE_NAMES: tuple[str, ...] = tuple(CANDIDATE_SPECS.keys())


def _make_multirate_batch(
    bsz: int = 3,
    n_events: int = 21,
    n_queries: int = 2,
    d_in: int = 30,
    t_now: float = 1.25,
    seed: int = 202604,
    include_sources: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Tensor]:
    g = torch.Generator()
    g.manual_seed(seed)

    # Exact dyadic fractions (1/512 s) so +1000.0 s shift is bit-exact in both float32 and float64
    step_ticks = torch.randint(1, 280, (bsz, n_events), generator=g, dtype=torch.int64)
    rel_back = step_ticks.to(torch.float64) / 512.0
    t_now64 = torch.full((bsz, 1), float(t_now), dtype=torch.float64)
    times64 = t_now64 - rel_back

    delay_ticks = torch.randint(1, 40, (bsz, n_events), generator=g, dtype=torch.int64)
    arr64 = torch.minimum(times64 + delay_ticks.to(torch.float64) / 512.0, t_now64 - (1.0 / 512.0))

    src_choices = torch.tensor(include_sources, dtype=torch.long)
    choice_idx = torch.randint(0, len(include_sources), (bsz, n_events), generator=g)
    source_ids = src_choices[choice_idx]

    # Realistic camera transport lag: make source 1 (VISION) slightly older on average
    is_vis = source_ids == 1
    times64 = torch.where(is_vis, times64 - (48.0 / 512.0), times64)

    raw_vals = torch.randn((bsz, n_events, d_in), generator=g, dtype=torch.float32)
    vals = torch.zeros((bsz, n_events, d_in), dtype=torch.float32)
    for m, (lo, hi) in enumerate(DEFAULT_SOURCE_SLICES):
        vals[:, :, lo:hi] = torch.where(
            (source_ids == m).unsqueeze(-1),
            raw_vals[:, :, lo:hi],
            torch.zeros_like(raw_vals[:, :, lo:hi]),
        )

    weights = torch.rand((bsz, n_events), generator=g, dtype=torch.float32) * 0.05 + 0.005
    valid_mask = torch.ones((bsz, n_events), dtype=torch.bool)
    q_offsets = (torch.arange(n_queries, dtype=torch.float64) / 64.0).unsqueeze(0)
    q_times64 = t_now64 + q_offsets

    return {
        "times": times64.to(torch.float32),
        "arrival_times": arr64.to(torch.float32),
        "vals": vals,
        "source_ids": source_ids,
        "weights": weights,
        "valid_mask": valid_mask,
        "q_times": q_times64.to(torch.float32),
    }


def test_candidate_specs_metadata_contract() -> None:
    assert 1 <= len(CANDIDATE_SPECS) <= 2
    for name, spec in CANDIDATE_SPECS.items():
        assert spec["agent"] == "Agent_D"
        assert spec["uses_geometric_prior"] is False
        assert spec.get("low_param_reference", False) is False
        assert spec.get("is_baseline_challenger", False) is False
        for req_sw in ("no_timestamps", "no_age", "no_cross_modal", "no_modality_id"):
            assert req_sw in spec["ablation_switches"], f"{name} missing ablation switch {req_sw}"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_parameter_budgets_2m_8m_32m(name: str) -> None:
    budgets = {
        "2M": (1_900_000, 2_100_000),
        "8M": (7_500_000, 8_500_000),
        "32M": (30_000_000, 34_000_000),
    }
    for scale, (lo_p, hi_p) in budgets.items():
        for d_out in (29, 30):
            model = build_candidate(name, d_in=30, d_out=d_out, scale=scale)
            n_p = count_parameters(model)
            assert lo_p <= n_p <= hi_p, (
                f"{name} scale={scale} d_out={d_out} has {n_p:,} params outside [{lo_p:,}, {hi_p:,}]"
            )


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_zero_future_capture_and_future_arrival_leakage(name: str) -> None:
    torch.manual_seed(11)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    base = _make_multirate_batch(bsz=2, n_events=16, n_queries=2, t_now=1.25, seed=701)

    with torch.no_grad():
        pred_base, lat_base, aux_base = model(
            base["times"],
            base["vals"],
            base["source_ids"],
            base["weights"],
            base["valid_mask"],
            base["q_times"],
            return_attn=True,
            arrival_times=base["arrival_times"],
        )
    assert pred_base.shape == (2, 2, 29)
    assert lat_base.shape[:2] == (2, 2)
    assert "attn_weights" in aux_base and aux_base["attn_weights"].shape == (2, 2, 16)

    # 1. Past capture (t_cap <= t_now), FUTURE arrival (t_arr > t_now) + extreme payload spikes
    t_now_val = float(base["q_times"][0, 0].item())
    k_sp = 3
    fut_cap_past = torch.full((2, k_sp), t_now_val - 0.01, dtype=torch.float64)
    fut_arr_late = torch.full((2, k_sp), t_now_val + 2e-4, dtype=torch.float64)  # sub-ms future arrival!
    sp_src = torch.tensor([[0, 1, 2], [2, 1, 0]], dtype=torch.long)
    sp_w = torch.full((2, k_sp), 0.25, dtype=torch.float32)
    sp_m = torch.ones((2, k_sp), dtype=torch.bool)

    sp_pos = torch.full((2, k_sp, 30), +1e6, dtype=torch.float32)
    sp_neg = torch.full((2, k_sp, 30), -1e6, dtype=torch.float32)

    with torch.no_grad():
        p_pos, _, _ = model(
            torch.cat([base["times"].to(torch.float64), fut_cap_past], dim=1),
            torch.cat([base["vals"], sp_pos], dim=1),
            torch.cat([base["source_ids"], sp_src], dim=1),
            torch.cat([base["weights"], sp_w], dim=1),
            torch.cat([base["valid_mask"], sp_m], dim=1),
            base["q_times"].to(torch.float64),
            arrival_times=torch.cat([base["arrival_times"].to(torch.float64), fut_arr_late], dim=1),
        )
        p_neg, _, _ = model(
            torch.cat([base["times"].to(torch.float64), fut_cap_past], dim=1),
            torch.cat([base["vals"], sp_neg], dim=1),
            torch.cat([base["source_ids"], sp_src], dim=1),
            torch.cat([base["weights"], sp_w], dim=1),
            torch.cat([base["valid_mask"], sp_m], dim=1),
            base["q_times"].to(torch.float64),
            arrival_times=torch.cat([base["arrival_times"].to(torch.float64), fut_arr_late], dim=1),
        )

    assert float((p_pos - p_neg).abs().max().item()) == 0.0
    assert float((p_pos - pred_base).abs().max().item()) < 1e-5

    # 2. Future capture (t_cap > t_now) when arrival_times is None
    fut_cap_late = torch.full((2, k_sp), t_now_val + 2e-4, dtype=torch.float64)
    with torch.no_grad():
        pc_pos, _, _ = model(
            torch.cat([base["times"].to(torch.float64), fut_cap_late], dim=1),
            torch.cat([base["vals"], sp_pos], dim=1),
            torch.cat([base["source_ids"], sp_src], dim=1),
            torch.cat([base["weights"], sp_w], dim=1),
            torch.cat([base["valid_mask"], sp_m], dim=1),
            base["q_times"].to(torch.float64),
            arrival_times=None,
        )
        pc_neg, _, _ = model(
            torch.cat([base["times"].to(torch.float64), fut_cap_late], dim=1),
            torch.cat([base["vals"], sp_neg], dim=1),
            torch.cat([base["source_ids"], sp_src], dim=1),
            torch.cat([base["weights"], sp_w], dim=1),
            torch.cat([base["valid_mask"], sp_m], dim=1),
            base["q_times"].to(torch.float64),
            arrival_times=None,
        )
    assert float((pc_pos - pc_neg).abs().max().item()) == 0.0

    # 3. Exact 0.0 autograd Jacobian wrt unarrived packets
    vals_cat = torch.cat([base["vals"], torch.full((2, k_sp, 30), 3.0)], dim=1).requires_grad_(True)
    p_grad, _, _ = model(
        torch.cat([base["times"].to(torch.float64), fut_cap_past], dim=1),
        vals_cat,
        torch.cat([base["source_ids"], sp_src], dim=1),
        torch.cat([base["weights"], sp_w], dim=1),
        torch.cat([base["valid_mask"], sp_m], dim=1),
        base["q_times"].to(torch.float64),
        arrival_times=torch.cat([base["arrival_times"].to(torch.float64), fut_arr_late], dim=1),
    )
    p_grad.sum().backward()
    assert vals_cat.grad is not None
    assert float(vals_cat.grad[:, -k_sp:, :].abs().max().item()) == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_n_zero_empty_and_mixed_empty_exact_zero_output(name: str) -> None:
    torch.manual_seed(22)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()

    # Case A: literal N=0 zero-length event dimension
    p0, l0, aux0 = model(
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0, 30), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.bool),
        torch.tensor([[1.0, 1.02], [2.0, 2.02]], dtype=torch.float32),
        return_attn=True,
    )
    assert p0.shape == (2, 2, 29)
    assert torch.isfinite(p0).all() and torch.isfinite(l0).all()
    assert float(p0.abs().max().item()) == 0.0
    assert float(l0.abs().max().item()) == 0.0
    assert aux0["attn_weights"].shape == (2, 2, 0)

    # Case B: N > 0 with valid_mask=False and NaN/garbage in masked slots
    b = _make_multirate_batch(bsz=3, n_events=10, n_queries=1, seed=88)
    b_empty = {k: v.clone() for k, v in b.items()}
    b_empty["valid_mask"].zero_()
    b_empty["vals"].fill_(float("nan"))
    with torch.no_grad():
        pe, le, _ = model(
            b_empty["times"],
            b_empty["vals"],
            b_empty["source_ids"],
            b_empty["weights"],
            b_empty["valid_mask"],
            b_empty["q_times"],
            arrival_times=b_empty["arrival_times"],
        )
    assert torch.isfinite(pe).all() and torch.isfinite(le).all()
    assert float(pe.abs().max().item()) == 0.0 and float(le.abs().max().item()) == 0.0

    # Case C: Mixed batch where row 1 has valid_mask=False and row 2 has all arrival_times > t_now
    b_mix = {k: v.clone() for k, v in b.items()}
    b_mix["valid_mask"][1].zero_()
    b_mix["vals"][1].fill_(999.0)
    b_mix["arrival_times"][2] = b_mix["q_times"][2, 0] + 0.50
    with torch.no_grad():
        pm, lm, _ = model(
            b_mix["times"],
            b_mix["vals"],
            b_mix["source_ids"],
            b_mix["weights"],
            b_mix["valid_mask"],
            b_mix["q_times"],
            arrival_times=b_mix["arrival_times"],
        )
        p_row0, _, _ = model(
            b["times"][0:1],
            b["vals"][0:1],
            b["source_ids"][0:1],
            b["weights"][0:1],
            b["valid_mask"][0:1],
            b["q_times"][0:1],
            arrival_times=b["arrival_times"][0:1],
        )
    assert torch.isfinite(pm).all() and torch.isfinite(lm).all()
    assert float(pm[1].abs().max().item()) == 0.0
    assert float(pm[2].abs().max().item()) == 0.0
    assert float((pm[0:1] - p_row0).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize("active_sources", [(0, 2), (0,), (1,), (2,)])
def test_missing_vision_and_missing_modality_nan_safety_forward_backward(
    name: str, active_sources: tuple[int, ...]
) -> None:
    torch.manual_seed(33)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M")
    model.train()
    b = _make_multirate_batch(bsz=2, n_events=12, n_queries=2, seed=404, include_sources=active_sources)
    vals = b["vals"].clone().requires_grad_(True)
    pred, latent, _ = model(
        b["times"],
        vals,
        b["source_ids"],
        b["weights"],
        b["valid_mask"],
        b["q_times"],
        arrival_times=b["arrival_times"],
    )
    assert torch.isfinite(pred).all() and torch.isfinite(latent).all()
    loss = (pred.square().mean() + 0.1 * latent.square().mean())
    loss.backward()
    assert vals.grad is not None and torch.isfinite(vals.grad).all()
    for p_name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"{name} non-finite grad in {p_name}"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_clock_shift_1000s_and_20us_float64_sub_ms_ordering(name: str) -> None:
    torch.manual_seed(44)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_multirate_batch(bsz=3, n_events=20, n_queries=2, t_now=1.25, seed=505)

    with torch.no_grad():
        p_orig, l_orig, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )
        p_shift, l_shift, _ = model(
            b["times"] + 1000.0,
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"] + 1000.0,
            arrival_times=b["arrival_times"] + 1000.0,
        )

    assert float((p_orig - p_shift).abs().max().item()) < 1e-5
    assert float((l_orig - l_shift).abs().max().item()) < 1e-5

    # Sub-millisecond (20 us) float64 ordering precision at large wall-clock t_now = 10,000.0 s
    t_now_large = torch.tensor([[10_000.0]], dtype=torch.float64)
    t_pair_a = torch.tensor([[10_000.0 - 40e-6, 10_000.0 - 20e-6]], dtype=torch.float64)
    t_pair_b = torch.tensor([[10_000.0 - 20e-6, 10_000.0 - 40e-6]], dtype=torch.float64)
    v_pair = torch.zeros((1, 2, 30), dtype=torch.float32)
    v_pair[0, 0, :14] = -4.0
    v_pair[0, 1, :14] = +4.0
    s_pair = torch.zeros((1, 2), dtype=torch.long)
    w_pair = torch.full((1, 2), 0.01, dtype=torch.float32)
    m_pair = torch.ones((1, 2), dtype=torch.bool)

    with torch.no_grad():
        pa, _, _ = model(t_pair_a, v_pair, s_pair, w_pair, m_pair, t_now_large)
        pb, _, _ = model(t_pair_b, v_pair, s_pair, w_pair, m_pair, t_now_large)
    # Swapping which payload (-4 vs +4) has the newer 20us timestamp must change boundary readout!
    assert float((pa - pb).abs().max().item()) > 1e-4


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_simultaneous_and_general_permutation_invariance(name: str) -> None:
    torch.manual_seed(55)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_multirate_batch(bsz=2, n_events=18, n_queries=2, t_now=1.25, seed=606)

    # Force co-temporal ties (both cross-modality and same-modality simultaneous timestamps)
    for grp in ((0, 1, 2), (3, 4, 5), (6, 7, 8, 9)):
        idx = torch.tensor(grp, dtype=torch.long)
        b["times"][:, idx] = b["times"][:, idx[0]:idx[0] + 1]
        b["arrival_times"][:, idx] = b["arrival_times"][:, idx[0]:idx[0] + 1]
        b["weights"][:, idx] = b["weights"][:, idx[0]:idx[0] + 1]
    # Ensure same-modality tie exists inside group (6, 7)
    b["source_ids"][:, 6] = 0
    b["source_ids"][:, 7] = 0
    b["vals"][:, 6, 14:] = 0.0
    b["vals"][:, 7, 14:] = 0.0

    with torch.no_grad():
        p_ref, _, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )

    g = torch.Generator()
    g.manual_seed(999)
    for _ in range(5):
        perm = torch.randperm(b["times"].shape[1], generator=g)
        with torch.no_grad():
            p_perm, _, _ = model(
                b["times"][:, perm],
                b["vals"][:, perm, :],
                b["source_ids"][:, perm],
                b["weights"][:, perm],
                b["valid_mask"][:, perm],
                b["q_times"],
                arrival_times=b["arrival_times"][:, perm],
            )
        assert float((p_ref - p_perm).abs().max().item()) < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_batch_size_and_padding_invariance(name: str) -> None:
    torch.manual_seed(66)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()

    lengths = (5, 11, 17, 9, 23)
    max_len = 32
    singles: list[Tensor] = []

    b_times = torch.full((5, max_len), -99.0, dtype=torch.float32)
    b_arr = torch.full((5, max_len), 999.0, dtype=torch.float32)
    b_vals = torch.full((5, max_len, 30), 5e4, dtype=torch.float32)  # extreme garbage in padding!
    b_srcs = torch.full((5, max_len), 2, dtype=torch.long)
    b_w = torch.full((5, max_len), 88.0, dtype=torch.float32)
    b_mask = torch.zeros((5, max_len), dtype=torch.bool)
    b_qt = torch.zeros((5, 2), dtype=torch.float32)

    for i, k_len in enumerate(lengths):
        sub = _make_multirate_batch(bsz=1, n_events=k_len, n_queries=2, t_now=1.0 + 0.25 * i, seed=800 + i)
        with torch.no_grad():
            p_single, _, _ = model(
                sub["times"],
                sub["vals"],
                sub["source_ids"],
                sub["weights"],
                sub["valid_mask"],
                sub["q_times"],
                arrival_times=sub["arrival_times"],
            )
        singles.append(p_single[0])
        b_times[i, :k_len] = sub["times"][0]
        b_arr[i, :k_len] = sub["arrival_times"][0]
        b_vals[i, :k_len] = sub["vals"][0]
        b_srcs[i, :k_len] = sub["source_ids"][0]
        b_w[i, :k_len] = sub["weights"][0]
        b_mask[i, :k_len] = True
        b_qt[i] = sub["q_times"][0]

    with torch.no_grad():
        p_batched, _, _ = model(b_times, b_vals, b_srcs, b_w, b_mask, b_qt, arrival_times=b_arr)

    for i in range(5):
        diff = float((p_batched[i] - singles[i]).abs().max().item())
        assert diff < 1e-5, f"{name} row {i} padding drift {diff:.3e}"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_ablation_switches_and_finite_gradients(name: str) -> None:
    torch.manual_seed(77)
    model = build_candidate(name, d_in=30, d_out=29, scale="2M").eval()
    b = _make_multirate_batch(bsz=2, n_events=18, n_queries=2, t_now=1.25, seed=909)

    with torch.no_grad():
        model.ablate_mode = None
        p_nom, _, _ = model(
            b["times"],
            b["vals"],
            b["source_ids"],
            b["weights"],
            b["valid_mask"],
            b["q_times"],
            arrival_times=b["arrival_times"],
        )

    for mode in ("no_timestamps", "no_age", "no_cross_modal", "no_modality_id"):
        model.ablate_mode = mode
        with torch.no_grad():
            p_ab, l_ab, _ = model(
                b["times"],
                b["vals"],
                b["source_ids"],
                b["weights"],
                b["valid_mask"],
                b["q_times"],
                arrival_times=b["arrival_times"],
            )
        assert torch.isfinite(p_ab).all() and torch.isfinite(l_ab).all()
        shift = float((p_ab - p_nom).abs().max().item())
        assert shift > 1e-4, f"{name} ablate_mode={mode!r} was inert (max_shift={shift:.3e})"

    # Under no_timestamps, shuffling valid causal timestamps has 0.0 effect
    model.ablate_mode = "no_timestamps"
    t_shuf = b["times"][:, torch.randperm(b["times"].shape[1])]
    with torch.no_grad():
        p_nt1, _, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p_nt2, _, _ = model(t_shuf, b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
    assert float((p_nt1 - p_nt2).abs().max().item()) < 1e-6

    # Under no_modality_id, zeroing source_ids has 0.0 effect
    model.ablate_mode = "no_modality_id"
    with torch.no_grad():
        p_nm1, _, _ = model(b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
        p_nm2, _, _ = model(
            b["times"], b["vals"], torch.zeros_like(b["source_ids"]), b["weights"], b["valid_mask"], b["q_times"]
        )
    assert float((p_nm1 - p_nm2).abs().max().item()) == 0.0

    # Under no_cross_modal, changing VISION payload must NOT change gradient wrt PROPRIO payload
    model.ablate_mode = "no_cross_modal"
    vals_v1 = b["vals"].clone().detach().requires_grad_(True)
    p_cm1, _, _ = model(b["times"], vals_v1, b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
    p_cm1.sum().backward()
    g_prop_1 = vals_v1.grad[:, :, :14].detach().clone()

    vals_v2_raw = b["vals"].clone().detach()
    vis_tokens = b["source_ids"] == 1
    vals_v2_raw[:, :, 14:23] = torch.where(
        vis_tokens.unsqueeze(-1), vals_v2_raw[:, :, 14:23] + 10.0, vals_v2_raw[:, :, 14:23]
    )
    vals_v2 = vals_v2_raw.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    p_cm2, _, _ = model(b["times"], vals_v2, b["source_ids"], b["weights"], b["valid_mask"], b["q_times"])
    p_cm2.sum().backward()
    g_prop_2 = vals_v2.grad[:, :, :14].detach().clone()
    assert float((g_prop_1 - g_prop_2).abs().max().item()) < 1e-6

    # Full training backward pass check with ablate_mode=None
    model.ablate_mode = None
    model.train()
    model.zero_grad(set_to_none=True)
    pred_tr, lat_tr, _ = model(
        b["times"],
        b["vals"],
        b["source_ids"],
        b["weights"],
        b["valid_mask"],
        b["q_times"],
        arrival_times=b["arrival_times"],
    )
    loss = pred_tr.square().mean() + 0.05 * lat_tr.square().mean()
    loss.backward()
    grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(gn == gn and gn < 1e6 for gn in grad_norms)
