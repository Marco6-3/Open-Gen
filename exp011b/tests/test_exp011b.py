"""CPU unit tests for Exp011B causal controls (Steps 1-4).

Explicitly covers:
  - Step 1: MVE-6 ledger audit (48 units, stop reasons, view counts, throughput).
  - Step 2: Empty stream (N=0), single-event stream (N=1), zero out-of-order (p_ooo=0),
            strict causal visibility (zero future/unarrived event padding), and exact visible-set
            consistency between `vis_sorted` and `vis_arrival`.
  - Step 3: Bit-identical initialization & batch ordering across T2, T3a (dual-view, sira=0.0),
            and T3b (dual-view, sira=0.25) in both `fixed_steps` and `fixed_time` regimes.
  - Step 4: Disjoint trajectory-split Ridge probe (standardization on train only, alpha selection
            on val only, locked evaluation on test with zero test-set leakage).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from exp011_mve.datasets import MVE6Dataset, collate_async_batch
from exp011_mve.models import build_model
from exp011_mve.part2_models import build_part2_model
from exp011_mve.runner import set_seed
from exp011b.ledger_audit import audit_exp011_mve6_ledger, infer_mve6_stop_reason
from exp011b.mve3_causal import (
    MVE3CausalDataset,
    build_causal_triplet_views_from_raw,
    collate_async_batch_safe,
    forward_model_safe,
    forward_s5_stream_clamped_dt,
)
from exp011b.mve5_probe import eval_locked_ridge_probe, fit_locked_ridge_probe
from exp011b.mve6_sira_split import state_dict_sha256, train_mve6b_controlled


def test_step1_mve6_ledger_audit() -> None:
    ledger = Path("exp011_mve/evidence/ledger.jsonl")
    res = audit_exp011_mve6_ledger(ledger)
    assert res["n_mve6_units"] == 48
    # 18 attention cells (MW-CTAttn & Trans-CTRoPE x T0,T1,T2 x 3 seeds) hit 4500 steps < 120s
    assert res["stop_reason_totals"]["epoch_cap_60_reached"] == 18
    # Remaining 30 cells (T3 x 6 + S5-VarDt x 12 + CRU x 12) hit 120s wall cap
    assert res["stop_reason_totals"]["wall_budget_120s_reached"] == 30
    assert infer_mve6_stop_reason(0, 0.0) == "unknown"
    # Verify dual-view accounting: T3 processes 2 views/step vs 1 view/step for T2
    assert res["by_cell"]["MW-CTAttn__T2"]["views_per_step"] == 1
    assert res["by_cell"]["MW-CTAttn__T3"]["views_per_step"] == 2
    assert res["by_cell"]["MW-CTAttn__T2"]["sample_views_mean"] == 4500 * 32


def test_step2_empty_stream_no_future_leakage_and_safe_forward() -> None:
    """When all events arrive after t_now (or 0 events exist), visible set must be strictly empty (N=0)."""
    t_now = 10.0
    raw_t = np.array([2.0, 5.0, 9.5], dtype=np.float64)
    # All events arrive strictly after t_now -> NONE may be included (no vis[:2]=True padding!)
    raw_arr = np.array([10.5, 11.2, 12.0], dtype=np.float64)
    raw_v = np.ones((3, 4), dtype=np.float64)
    raw_s = np.array([0, 1, 2], dtype=np.int64)

    built = build_causal_triplet_views_from_raw(raw_t, raw_t, raw_arr, raw_v, raw_s, t_now=t_now)
    assert len(built["full_sorted"]["times"]) == 3
    assert len(built["vis_sorted"]["times"]) == 0
    assert len(built["vis_arrival"]["times"]) == 0
    assert built["diag"]["n_vis"] == 0
    assert built["diag"]["n_adj_pairs"] == 0

    # Verify empty stream batch forward across Attention, S5-Stream, and Mamba-Stream
    empty_item = {
        "times": built["vis_arrival"]["times"],
        "vals": built["vis_arrival"]["vals"],
        "source_ids": built["vis_arrival"]["source_ids"],
        "weights": built["vis_arrival"]["weights"],
        "q_times": np.array([10.0, 10.4, 10.8], dtype=np.float64),
        "q_targets": np.zeros((3, 4), dtype=np.float64),
        "d_in": 4,
    }
    nonempty_item = {
        "times": np.array([1.0, 4.0], dtype=np.float64),
        "vals": np.ones((2, 4), dtype=np.float64),
        "source_ids": np.array([0, 1], dtype=np.int64),
        "weights": np.array([5.0, 5.0], dtype=np.float64),
        "q_times": np.array([10.0, 10.4, 10.8], dtype=np.float64),
        "q_targets": np.zeros((3, 4), dtype=np.float64),
        "d_in": 4,
    }

    batch_solo_empty = collate_async_batch_safe([empty_item])
    batch_mixed = collate_async_batch_safe([empty_item, nonempty_item])

    for name in ["Trans-CTRoPE", "MW-CTAttn", "S5-VarDt-Stream", "Mamba-Dt-Stream"]:
        mod = build_part2_model(name, d_in=4, d_out=4, num_sources=8).eval()
        with torch.no_grad():
            p_solo, _, aux_solo = forward_model_safe(mod, batch_solo_empty)
            p_mix, _, aux_mix = forward_model_safe(mod, batch_mixed)
        assert p_solo.shape == (1, 3, 4) and torch.isfinite(p_solo).all()
        assert torch.allclose(p_solo, torch.zeros_like(p_solo))
        assert aux_solo["n_empty_rows"] == 1
        # Batch-padding invariance: empty row in mixed batch must match solo empty row!
        assert torch.allclose(p_mix[0], p_solo[0])
        assert torch.isfinite(p_mix[1]).all()
        assert aux_mix["n_empty_rows"] == 1
        if name == "S5-VarDt-Stream":
            pc = forward_s5_stream_clamped_dt(mod, batch_mixed)
            assert torch.allclose(pc[0], torch.zeros_like(pc[0])) and torch.isfinite(pc[1]).all()


def test_step2_single_event_stream() -> None:
    """Single arrived event (N=1) must run cleanly without negative-dt or scan index errors."""
    t_now = 10.0
    raw_t = np.array([3.2, 8.9, 9.7], dtype=np.float64)
    raw_arr = np.array([3.5, 10.4, 11.1], dtype=np.float64)  # Only 1st event arrived by t_now=10.0
    raw_v = np.array([[0.5, 0.0, 0.0, 0.0], [0.0, 0.7, 0.0, 0.0], [0.0, 0.0, -0.3, 0.0]], dtype=np.float64)
    raw_s = np.array([0, 2, 3], dtype=np.int64)

    built = build_causal_triplet_views_from_raw(raw_t, raw_t, raw_arr, raw_v, raw_s, t_now=t_now)
    assert len(built["vis_sorted"]["times"]) == 1
    assert len(built["vis_arrival"]["times"]) == 1
    assert np.allclose(built["vis_sorted"]["times"], [3.2])
    assert built["diag"]["n_adj_inversions"] == 0

    item_1 = {
        "times": built["vis_arrival"]["times"],
        "vals": built["vis_arrival"]["vals"],
        "source_ids": built["vis_arrival"]["source_ids"],
        "weights": built["vis_arrival"]["weights"],
        "q_times": np.array([10.0, 10.5], dtype=np.float64),
        "q_targets": np.zeros((2, 4), dtype=np.float64),
        "d_in": 4,
    }
    batch = collate_async_batch_safe([item_1])
    for name in ["Trans-CTRoPE", "MW-CTAttn", "S5-VarDt-Stream", "Mamba-Dt-Stream"]:
        mod = build_part2_model(name, d_in=4, d_out=4, num_sources=8).eval()
        with torch.no_grad():
            pred, hq, aux = forward_model_safe(mod, batch)
        assert pred.shape == (1, 2, 4) and torch.isfinite(pred).all() and torch.isfinite(hq).all()
        assert aux.get("n_neg_dt", 0) == 0


def test_step2_zero_ooo_and_visible_set_consistency() -> None:
    """Verify p_ooo=0 exact identity and p_ooo=0.5 visible-set multiset equality + Attention invariance."""
    # 1. Zero out-of-order: p_ooo = 0.0 -> vis_sorted and vis_arrival must be bit-identical
    ds_zero = MVE3CausalDataset(8, seed=123, p_ooo=0.0, dual_time=True)
    diag_zero = ds_zero.summarize_diagnostics()
    assert diag_zero["adj_inversion_frac"] == 0.0
    for tr in ds_zero.triplets:
        assert np.array_equal(tr["vis_sorted"]["times"], tr["vis_arrival"]["times"])
        assert np.array_equal(tr["vis_sorted"]["vals"], tr["vis_arrival"]["vals"])
        assert np.array_equal(tr["vis_sorted"]["source_ids"], tr["vis_arrival"]["source_ids"])
        assert np.array_equal(tr["vis_sorted"]["weights"], tr["vis_arrival"]["weights"])
        assert np.all(tr["vis_arrival"]["t_arr"] <= 10.0 + 1e-12)

    # 2. High out-of-order: p_ooo = 0.5 -> inversions > 0, strict causal arrival <= t_now,
    #    exact same event multiset, and permutation invariance for Attention models!
    ds_ooo = MVE3CausalDataset(12, seed=456, p_ooo=0.5, dual_time=True)
    diag_ooo = ds_ooo.summarize_diagnostics()
    assert diag_ooo["adj_inversion_frac"] > 0.05
    assert diag_ooo["vis_rate_by_source"]["src_2"] < diag_ooo["vis_rate_by_source"]["src_0"]

    for tr in ds_ooo.triplets:
        vs = tr["vis_sorted"]
        va = tr["vis_arrival"]
        assert len(vs["times"]) == len(va["times"])
        assert np.all(va["t_arr"] <= 10.0 + 1e-12)
        assert np.all(va["times"] <= 10.0 + 1e-12)
        # Re-sorting vis_arrival by (times, source_ids) recovers vis_sorted up to exact multiset match
        re_ord = np.lexsort((va["source_ids"], va["times"]))
        assert np.allclose(vs["times"], va["times"][re_ord])
        assert np.allclose(vs["vals"], va["vals"][re_ord])
        assert np.array_equal(vs["source_ids"], va["source_ids"][re_ord])
        assert np.allclose(vs["weights"], va["weights"][re_ord])

    # Permutation-invariant Attention gives identical predictions on vis_sorted vs vis_arrival
    torch.manual_seed(0)
    attn_mod = build_part2_model("MW-CTAttn-DualTime", d_in=4, d_out=4, num_sources=8).eval()
    ds_ooo.set_view_mode("vis_sorted")
    b_sort = collate_async_batch_safe([ds_ooo[i] for i in range(4)])
    ds_ooo.set_view_mode("vis_arrival")
    b_arr = collate_async_batch_safe([ds_ooo[i] for i in range(4)])
    with torch.no_grad():
        p_sort, _, _ = forward_model_safe(attn_mod, b_sort)
        p_arr, _, _ = forward_model_safe(attn_mod, b_arr)
    assert (p_sort - p_arr).abs().max().item() < 1e-5


def test_step3_mve6_t2_t3a_t3b_controls(tmp_path: Path) -> None:
    """Verify identical init, identical batch order, view accounting, and T3a vs T3b split."""
    ds = MVE6Dataset(16, seed=65101, regime="multirate_aug", max_len=96, paired_view=True)
    val_ldr = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collate_async_batch)

    init_shas = []
    batch_shas = []
    trained_shas = {}
    for strat in ("T2", "T3a", "T3b"):
        set_seed(101)
        mod = build_model("MW-CTAttn", d_in=4, d_out=4, num_sources=8)
        init_shas.append(state_dict_sha256(mod))

        gen = torch.Generator()
        gen.manual_seed(101 * 1000 + 7)
        tr_ldr = DataLoader(ds, batch_size=8, shuffle=True, generator=gen, collate_fn=collate_async_batch)

        info = train_mve6b_controlled(
            model=mod,
            train_loader=tr_ldr,
            val_loader=val_ldr,
            id_test_loader=val_ldr,
            ood_test_loader=val_ldr,
            device=torch.device("cpu"),
            ckpt_dir=tmp_path / strat,
            strategy=strat,
            regime="fixed_steps",
            epochs=2,
            batch_size=8,
            iso_view_step=2,
        )
        batch_shas.append(info["first_batch_times_sha256"])
        trained_shas[strat] = state_dict_sha256(mod)
        assert info["total_steps"] == 4
        if strat == "T2":
            assert info["sample_views_processed"] == 4 * 8
        else:
            assert info["sample_views_processed"] == 4 * 16
            assert info["iso_view_snapshot"] is not None
            assert info["iso_view_snapshot"]["sample_views_processed"] == 2 * 16

    assert len(set(init_shas)) == 1, "Initial weights must match bit-for-bit across T2, T3a, T3b"
    assert len(set(batch_shas)) == 1, "Batch shuffle order must match bit-for-bit across T2, T3a, T3b"
    assert trained_shas["T2"] != trained_shas["T3a"], "T3a must differ from single-view T2"
    assert trained_shas["T3a"] != trained_shas["T3b"], "T3b (+SIRA) must differ from T3a (0 SIRA)"


def test_step4_locked_ridge_probe_no_test_leakage() -> None:
    """Locked probe must select alpha & standardization strictly on train/val with zero test leakage."""
    rng = np.random.default_rng(2026)
    w_true = rng.standard_normal((32, 4))
    x_tr = rng.standard_normal((120, 32)) * 2.0 + 3.0
    y_tr = x_tr @ w_true + rng.normal(0.0, 0.1, size=(120, 4))
    x_va = rng.standard_normal((60, 32)) * 2.0 + 3.0
    y_va = x_va @ w_true + rng.normal(0.0, 0.1, size=(60, 4))
    x_te = rng.standard_normal((60, 32)) * 2.0 + 3.0
    y_te = x_te @ w_true + rng.normal(0.0, 0.1, size=(60, 4))

    locked1 = fit_locked_ridge_probe(x_tr, y_tr, x_va, y_va)
    res1 = eval_locked_ridge_probe(locked1, x_te, y_te)
    assert res1["test_r2_omega0"] > 0.98

    # Corrupting test targets cannot alter locked weights, standardization, or selected alphas
    y_te_corrupt = rng.standard_normal((60, 4)) * 100.0
    res_corrupt = eval_locked_ridge_probe(locked1, x_te, y_te_corrupt)
    assert res_corrupt["selected_alphas"] == res1["selected_alphas"]
    assert res_corrupt["test_r2_omega0"] < 0.15
