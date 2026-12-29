"""Self-contained PyTorch CPU verification tests for Agent C (`exp015/models/agent_c.py`).

Verifies:
  1. Exact 2M / 8M / 32M parameter budgets across d_out in (29, 30) and contract compliance.
  2. Strict 0.0 future-arrival (`t_arrival > t_now`) and future-capture (`t_capture > t_now`)
     leakage (both forward invariance against spikes/NaNs and 0.0 input gradient).
  3. Exact 0.0 output on empty streams (`N=0` zero-column, all-False `valid_mask`, all-unarrived,
     and mixed empty/non-empty rows).
  4. Missing-Vision (`source_id == 1` absent) NaN/Inf safety.
  5. Global clock-shift invariance (`+1000.0s` in float32 and `+50000.0s` in float64) + 20us
     sub-millisecond float64 timestamp ordering precision.
  6. Exact arrival-order out-of-order (OOO) permutation invariance and simultaneous-timestamp
     (`dt = 0` and `dt <= 1e-9`) permutation invariance without double-decay.
  7. Batch-size / trailing-padding invariance (`B=1` trimmed vs `B=5` padded).
  8. Mechanistic `ablate_mode` hooks (`no_timestamps`, `no_decay`, `no_age`, `no_modality_id`,
     `no_cross_modal`), `bfloat16` autocast safety, and finite backward gradients.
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
    validate_candidate_contract,
)
from exp015.models.agent_c import (
    CANDIDATE_SPECS,
    build_candidate,
    parallel_mobius_riccati_scan,
)
from exp015.models.registry import discover_registry

CANDIDATE_NAMES = tuple(CANDIDATE_SPECS.keys())


def _make_batch(
    bsz: int = 4,
    n_events: int = 24,
    n_queries: int = 2,
    seed: int = 42,
    include_vision: bool = True,
    dtype_time: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    g = torch.Generator()
    g.manual_seed(seed)
    steps = torch.randint(0, 145, (bsz, n_events), generator=g, dtype=torch.int64)
    times = steps.to(dtype_time) / 256.0
    delays = torch.randint(1, 12, (bsz, n_events), generator=g, dtype=torch.int64).to(dtype_time) / 256.0
    t_now = torch.full((bsz, 1), 0.625, dtype=dtype_time)
    arrival_times = torch.minimum(times + delays, t_now - (1.0 / 256.0))

    if include_vision:
        source_ids = torch.randint(0, 3, (bsz, n_events), generator=g, dtype=torch.long)
    else:
        source_ids = torch.randint(0, 2, (bsz, n_events), generator=g, dtype=torch.long) * 2

    vals = torch.zeros((bsz, n_events, SENSOR_DIM), dtype=torch.float32)
    raw = torch.randn((bsz, n_events, SENSOR_DIM), generator=g, dtype=torch.float32)
    for m, (lo, hi) in enumerate(ARM_SOURCE_SLICES):
        vals[:, :, lo:hi] = torch.where(
            (source_ids == m).unsqueeze(-1), raw[:, :, lo:hi], torch.zeros_like(raw[:, :, lo:hi])
        )

    weights = torch.full((bsz, n_events), 0.02, dtype=dtype_time)
    valid_mask = torch.ones((bsz, n_events), dtype=torch.bool)
    valid_mask[:, -3:] = False

    q_offsets = (torch.arange(n_queries, dtype=dtype_time) / 32.0).unsqueeze(0)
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


def test_candidate_specs_and_registry_discovery() -> None:
    assert 1 <= len(CANDIDATE_SPECS) <= 2
    reg = discover_registry(force_reload=True)
    for name, spec in CANDIDATE_SPECS.items():
        assert spec["agent"] == "Agent_C"
        assert spec["uses_geometric_prior"] is False
        assert name in reg
        assert reg[name]["is_novel_candidate"] is True


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
@pytest.mark.parametrize("scale", ("2M", "8M", "32M"))
@pytest.mark.parametrize("d_out", (29, 30))
def test_parameter_budgets_across_scales(name: str, scale: str, d_out: int) -> None:
    lo_p, hi_p = PARAM_BUDGETS[scale]
    model = build_candidate(
        name,
        d_in=SENSOR_DIM,
        d_out=d_out,
        source_slices=ARM_SOURCE_SLICES,
        window_s=ARM_WINDOW_S,
        scale=scale,
    )
    n_params = count_parameters(model)
    assert lo_p <= n_params <= hi_p, f"{name}@{scale} (d_out={d_out}): {n_params:,} not in [{lo_p:,}, {hi_p:,}]"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_shared_contract_validator_all_scales(name: str) -> None:
    res = validate_candidate_contract(
        name=name,
        spec=CANDIDATE_SPECS[name],
        builder=build_candidate,
        scales_to_check=("2M", "8M", "32M"),
    )
    assert res["passed"] is True
    assert res["future_arrival_leakage"] == 0.0
    assert res["future_capture_leakage"] == 0.0
    assert res["empty_stream_max_abs"] == 0.0
    assert res["clock_shift_1000s_max_diff"] < 1e-5
    assert res["batch_padding_max_diff"] < 1e-5


def test_mobius_riccati_scan_matches_sequential_exact() -> None:
    g = torch.Generator().manual_seed(777)
    bsz, m_len, dim = 3, 29, 16
    a2 = torch.rand((bsz, m_len, dim), generator=g) * 0.75 + 0.20
    q_step = torch.rand((bsz, m_len, dim), generator=g) * 0.12
    prec = torch.rand((bsz, m_len, dim), generator=g) * 3.0
    v0 = torch.full((1, 1, dim), 0.85)

    vm_par, vp_par = parallel_mobius_riccati_scan(a2, q_step, prec, v0)

    vc = v0.view(1, dim).expand(bsz, dim).clone()
    vm_list, vp_list = [], []
    for k in range(m_len):
        vm = a2[:, k] * vc + q_step[:, k]
        vp = vm / (1.0 + prec[:, k] * vm)
        vc = vp
        vm_list.append(vm)
        vp_list.append(vp)
    vm_seq = torch.stack(vm_list, dim=1)
    vp_seq = torch.stack(vp_list, dim=1)

    assert (vm_par - vm_seq).abs().max().item() < 1e-6
    assert (vp_par - vp_seq).abs().max().item() < 1e-6


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_zero_future_leakage_against_nan_and_grad(name: str) -> None:
    model = build_candidate(name, scale="2M")
    model.eval()
    batch = _make_batch(bsz=2, n_events=16, n_queries=3, seed=101)

    # Inject extreme values and NaNs into BOTH an unarrived past-capture token (slot 3)
    # and a future-capture token (slot 7), plus verify zero gradient wrt their payloads.
    b_clean = {k: v.clone() for k, v in batch.items()}
    b_clean["arrival_times"][:, 3] = b_clean["q_times"][:, 0] + 0.01
    b_clean["times"][:, 7] = b_clean["q_times"][:, 0] + 0.02

    b_spike = {k: v.clone() for k, v in b_clean.items()}
    b_spike["vals"][:, 3, :] = float("nan")
    b_spike["vals"][:, 7, :] = 1e30
    b_spike["vals"][:, -1, :] = float("inf")  # invalid_mask slot

    p_clean, l_clean, aux_clean = model(
        b_clean["times"],
        b_clean["vals"],
        b_clean["source_ids"],
        b_clean["weights"],
        b_clean["valid_mask"],
        b_clean["q_times"],
        return_attn=True,
        arrival_times=b_clean["arrival_times"],
    )
    vals_req = b_spike["vals"].clone().requires_grad_(True)
    p_spike, l_spike, aux_spike = model(
        b_spike["times"],
        vals_req,
        b_spike["source_ids"],
        b_spike["weights"],
        b_spike["valid_mask"],
        b_spike["q_times"],
        return_attn=True,
        arrival_times=b_spike["arrival_times"],
    )

    assert torch.isfinite(p_spike).all() and torch.isfinite(l_spike).all()
    assert (p_clean - p_spike).abs().max().item() == 0.0
    assert (l_clean - l_spike).abs().max().item() == 0.0
    assert aux_spike["attn_weights"][:, :, 3].abs().max().item() == 0.0
    assert aux_spike["attn_weights"][:, :, 7].abs().max().item() == 0.0
    assert (aux_clean["attn_weights"] - aux_spike["attn_weights"]).abs().max().item() == 0.0

    p_spike.sum().backward()
    assert vals_req.grad is not None
    assert torch.isfinite(vals_req.grad).all()
    assert vals_req.grad[:, 3, :].abs().max().item() == 0.0
    assert vals_req.grad[:, 7, :].abs().max().item() == 0.0


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_empty_n0_and_missing_vision_safety(name: str) -> None:
    model = build_candidate(name, scale="2M")
    model.eval()

    # Case 1: N = 0 zero-column tensors
    p0, l0, a0 = model(
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0, SENSOR_DIM), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((2, 0), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.bool),
        torch.tensor([[0.5, 0.6], [1.0, 1.1]], dtype=torch.float32),
        return_attn=True,
    )
    assert p0.shape == (2, 2, 29)
    assert p0.abs().max().item() == 0.0 and l0.abs().max().item() == 0.0
    assert a0["attn_weights"].shape == (2, 2, 0)

    # Case 2: Mixed batch (row 0 empty, row 1 missing vision)
    batch = _make_batch(bsz=2, n_events=14, n_queries=2, seed=202, include_vision=False)
    batch["valid_mask"][0, :] = False
    vals_req = batch["vals"].clone().requires_grad_(True)
    pm, lm, _ = model(
        batch["times"],
        vals_req,
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        arrival_times=batch["arrival_times"],
    )
    assert torch.isfinite(pm).all() and torch.isfinite(lm).all()
    assert pm[0].abs().max().item() == 0.0 and lm[0].abs().max().item() == 0.0
    assert pm[1].abs().max().item() > 0.0
    pm.sum().backward()
    assert vals_req.grad is not None and torch.isfinite(vals_req.grad).all()


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_clock_shift_and_submillisecond_float64_ordering(name: str) -> None:
    model = build_candidate(name, scale="2M")
    model.eval()

    # Sub-millisecond 20us spacing around t = 10,000s (where float32 loses <1ms resolution!)
    base_t = 10_000.0
    t_a = torch.tensor([[0.10000, 0.10002, 0.10004, 0.10006]], dtype=torch.float64)
    q_a = torch.tensor([[0.10010]], dtype=torch.float64)
    g = torch.Generator().manual_seed(303)
    vals = torch.randn((1, 4, SENSOR_DIM), generator=g, dtype=torch.float32)
    srcs = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
    w = torch.full((1, 4), 0.02, dtype=torch.float32)
    mask = torch.ones((1, 4), dtype=torch.bool)

    pa, la, _ = model(t_a, vals, srcs, w, mask, q_a)
    pb, lb, _ = model(t_a + base_t, vals, srcs, w, mask, q_a + base_t)
    assert (pa - pb).abs().max().item() < 1e-6
    assert (la - lb).abs().max().item() < 1e-6

    # Reversing the 20us timestamps at t=10,000s MUST change the trajectory (proving 20us resolution!)
    t_rev = torch.tensor([[0.10006, 0.10004, 0.10002, 0.10000]], dtype=torch.float64) + base_t
    p_rev, _, _ = model(t_rev, vals, srcs, w, mask, q_a + base_t)
    assert (pb - p_rev).abs().max().item() > 1e-4


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_ooo_arrival_and_simultaneous_event_permutation_invariance(name: str) -> None:
    model = build_candidate(name, scale="2M")
    model.eval()

    g = torch.Generator().manual_seed(404)
    bsz, n_ev = 3, 18
    # Construct multi-sensor stream with exact simultaneous triplets AND sub-nanosecond (5e-10s) ties
    t_cap = torch.tensor(
        [
            0.05, 0.05, 0.05,          # 3 simultaneous events at 0.05s
            0.12, 0.12 + 5e-10,        # 2 co-temporal events within 1e-9s
            0.18, 0.22, 0.25, 0.25,    # distinct + simultaneous pair
            0.31, 0.37, 0.40, 0.40, 0.40,
            0.48, 0.52, 0.55, 0.55,
        ],
        dtype=torch.float64,
    ).unsqueeze(0).expand(bsz, -1).clone()
    t_now = torch.full((bsz, 1), 0.60, dtype=torch.float64)
    # Out-of-order delayed arrival times (all <= t_now)
    t_arr = torch.minimum(t_cap + torch.rand((bsz, n_ev), generator=g, dtype=torch.float64) * 0.18, t_now - 1e-4)
    vals = torch.randn((bsz, n_ev, SENSOR_DIM), generator=g, dtype=torch.float32)
    srcs = torch.tensor([0, 1, 2] * 6, dtype=torch.long).unsqueeze(0).expand(bsz, -1).clone()
    w = torch.full((bsz, n_ev), 0.02, dtype=torch.float32)
    mask = torch.ones((bsz, n_ev), dtype=torch.bool)
    q_times = torch.cat([t_now, t_now + 0.10], dim=1)

    p_ref, l_ref, _ = model(t_cap, vals, srcs, w, mask, q_times, arrival_times=t_arr)

    # Apply 5 random permutations across ALL events (scrambling both OOO arrival order & simultaneous ties)
    for trial in range(5):
        perm = torch.randperm(n_ev, generator=g)
        p_perm, l_perm, _ = model(
            t_cap[:, perm],
            vals[:, perm],
            srcs[:, perm],
            w[:, perm],
            mask[:, perm],
            q_times,
            arrival_times=t_arr[:, perm],
        )
        assert (p_ref - p_perm).abs().max().item() < 1e-6, f"{name} perm trial {trial} drifted"
        assert (l_ref - l_perm).abs().max().item() < 1e-6, f"{name} latent perm trial {trial} drifted"


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_batch_size_padding_invariance_b1_vs_b5(name: str) -> None:
    model = build_candidate(name, scale="2M")
    model.eval()
    batch = _make_batch(bsz=5, n_events=30, n_queries=2, seed=505)
    # Vary valid prefix lengths sharply across the 5 batch rows
    batch["valid_mask"][0, 7:] = False
    batch["valid_mask"][1, 13:] = False
    batch["valid_mask"][2, 29:] = False
    batch["valid_mask"][3, :] = False  # completely empty row inside B=5 batch!
    batch["valid_mask"][4, 19:] = False

    p_batched, l_batched, _ = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        arrival_times=batch["arrival_times"],
    )

    for b in range(5):
        k_len = int(batch["valid_mask"][b].sum().item())
        p_one, l_one, _ = model(
            batch["times"][b : b + 1, :k_len],
            batch["vals"][b : b + 1, :k_len],
            batch["source_ids"][b : b + 1, :k_len],
            batch["weights"][b : b + 1, :k_len],
            batch["valid_mask"][b : b + 1, :k_len],
            batch["q_times"][b : b + 1],
            arrival_times=batch["arrival_times"][b : b + 1, :k_len],
        )
        assert (p_batched[b : b + 1] - p_one).abs().max().item() < 1e-5
        assert (l_batched[b : b + 1] - l_one).abs().max().item() < 1e-5


@pytest.mark.parametrize("name", CANDIDATE_NAMES)
def test_ablation_modes_bfloat16_and_finite_gradients(name: str) -> None:
    model = build_candidate(name, scale="2M")
    batch = _make_batch(bsz=3, n_events=20, n_queries=2, seed=606)

    model.eval()
    p_base, _, _ = model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        arrival_times=batch["arrival_times"],
    )

    for mode in ("no_timestamps", "no_decay", "no_age", "no_modality_id", "no_cross_modal"):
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
        assert (p_base - p_abl).abs().max().item() > 1e-5, f"{name} ablate_mode={mode!r} had zero effect"

        if mode == "no_modality_id":
            alt_src = (batch["source_ids"] + 1) % 3
            p_alt, _, _ = model(
                batch["times"],
                batch["vals"],
                alt_src,
                batch["weights"],
                batch["valid_mask"],
                batch["q_times"],
                arrival_times=batch["arrival_times"],
            )
            assert (p_abl - p_alt).abs().max().item() < 1e-6

    model.ablate_mode = None

    # Verify bfloat16 mixed-precision autocast + full backward gradient finiteness
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        p_bf16, l_bf16, _ = model(
            batch["times"],
            batch["vals"],
            batch["source_ids"],
            batch["weights"],
            batch["valid_mask"],
            batch["q_times"],
            arrival_times=batch["arrival_times"],
        )
        loss = (p_bf16.float() ** 2).mean() + 0.01 * (l_bf16.float() ** 2).mean()
    assert torch.isfinite(p_bf16).all() and torch.isfinite(l_bf16).all()
    loss.backward()

    grad_norms = []
    for p_name, param in model.named_parameters():
        assert param.grad is not None, f"{name}: missing grad on {p_name}"
        assert torch.isfinite(param.grad).all(), f"{name}: non-finite grad on {p_name}"
        grad_norms.append(float(param.grad.norm().item()))
    assert sum(g > 0.0 for g in grad_norms) == len(grad_norms)
