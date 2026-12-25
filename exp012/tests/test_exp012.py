"""Unit tests for Exp012 (~2M parameter parity, LMW-Mamba invariants, and Standard Eval Suite D)."""

from __future__ import annotations

import numpy as np
import torch

from exp012.dataset import (
    build_standard_eval_suite_d,
    collate_exp012_batch,
    simulate_exp012_hybrid_trajectories,
)
from exp012.models import EXP012_MODELS, build_exp012_model, count_parameters


def test_exp012_all_6_models_parameter_alignment() -> None:
    """Every Exp012 model must lie strictly inside 2.00M +/- 5% (1.90M .. 2.10M)."""
    for name in EXP012_MODELS:
        mod = build_exp012_model(name, d_in=4, d_out=4, num_sources=16)
        n = count_parameters(mod)
        assert 1_900_000 <= n <= 2_100_000, f"{name} has {n:,} params (outside 2.00M +/- 5%)"


def test_lmw_mamba_permutation_and_clock_shift_invariance_and_empty_stream() -> None:
    """LMW-Mamba must be invariant to arrival-order permutation AND +1000s shift, and handle N=0."""
    torch.manual_seed(42)
    mod = build_exp012_model("LMW-Mamba", d_in=4, d_out=4, num_sources=16).eval()

    rng = np.random.default_rng(7)
    times = np.sort(rng.uniform(0.2, 5.9, size=24))
    vals = rng.standard_normal((24, 4))
    srcs = rng.integers(0, 4, size=24, dtype=np.int64)
    weights = np.full(24, 6.0 / 24.0, dtype=np.float64)
    q_times = np.array([6.0, 6.5, 7.5, 9.5], dtype=np.float64)
    q_targets = np.zeros((4, 4), dtype=np.float64)

    perm = rng.permutation(24)
    it_sorted = {
        "times": times,
        "vals": vals,
        "source_ids": srcs,
        "weights": weights,
        "q_times": q_times,
        "q_targets": q_targets,
    }
    it_perm = {
        "times": times[perm],
        "vals": vals[perm],
        "source_ids": srcs[perm],
        "weights": weights[perm],
        "q_times": q_times,
        "q_targets": q_targets,
    }
    it_shift = {
        "times": times + 1000.0,
        "vals": vals,
        "source_ids": srcs,
        "weights": weights,
        "q_times": q_times + 1000.0,
        "q_targets": q_targets,
    }
    it_empty = {
        "times": np.zeros(0, dtype=np.float64),
        "vals": np.zeros((0, 4), dtype=np.float64),
        "source_ids": np.zeros(0, dtype=np.int64),
        "weights": np.zeros(0, dtype=np.float64),
        "q_times": q_times,
        "q_targets": q_targets,
    }

    b_sorted = collate_exp012_batch([it_sorted])
    b_perm = collate_exp012_batch([it_perm])
    b_shift = collate_exp012_batch([it_shift])
    b_empty = collate_exp012_batch([it_empty])

    with torch.no_grad():
        p_sorted, _, _ = mod(**{k: v for k, v in b_sorted.items() if k != "q_targets"})
        p_perm, _, _ = mod(**{k: v for k, v in b_perm.items() if k != "q_targets"})
        p_shift, _, _ = mod(**{k: v for k, v in b_shift.items() if k != "q_targets"})
        p_empty, _, _ = mod(**{k: v for k, v in b_empty.items() if k != "q_targets"})

    assert (p_sorted - p_perm).abs().max().item() < 1e-5, "LMW-Mamba broke arrival-order permutation invariance!"
    assert (p_sorted - p_shift).abs().max().item() < 1e-3, "LMW-Mamba broke +1000s clock-shift invariance!"
    assert torch.allclose(p_empty, torch.zeros_like(p_empty)), "Empty stream should yield exact zero prior!"


def test_trans_index_pe_is_truly_timestamp_blind_and_all_gradients_finite() -> None:
    """Trans-IndexPE must produce identical outputs when timestamps are erased, and all 6 models backprop."""
    t_grid, states = simulate_exp012_hybrid_trajectories(np.random.default_rng(3), n_samples=4)
    suite = build_standard_eval_suite_d(t_grid, states, seed=99)

    b_nom = collate_exp012_batch(suite["nominal_async"][:2])
    b_erase = collate_exp012_batch(suite["cf_erase_timestamps"][:2])

    idx_mod = build_exp012_model("Trans-IndexPE").eval()
    with torch.no_grad():
        p1, _, _ = idx_mod(**{k: v for k, v in b_nom.items() if k != "q_targets"})
        p2, _, _ = idx_mod(**{k: v for k, v in b_erase.items() if k != "q_targets"})
    assert torch.allclose(p1, p2, atol=1e-6), "Trans-IndexPE leaked physical sensor timestamps!"

    for name in EXP012_MODELS:
        mod = build_exp012_model(name)
        pred, hq, _ = mod(**{k: v for k, v in b_nom.items() if k != "q_targets"})
        assert pred.shape == (2, 16, 4) and torch.isfinite(pred).all() and torch.isfinite(hq).all()
        pred.pow(2).mean().backward()
        assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in mod.parameters())


def test_chunked_mamba_dt_exact_forward_and_backward_equivalence() -> None:
    """Chunked Mamba-Dt must match unchunked exp011_mve Mamba-Dt in SHA256, outputs, and gradients."""
    from exp011_mve.models import build_model
    from exp011b.mve6_sira_split import state_dict_sha256

    torch.manual_seed(123)
    ref_mod = build_model("Mamba-Dt", d_in=4, d_out=4, num_sources=16)
    torch.manual_seed(123)
    chk_mod = build_exp012_model("Mamba-Dt", d_in=4, d_out=4, num_sources=16)
    assert state_dict_sha256(ref_mod) == state_dict_sha256(chk_mod)

    rng = np.random.default_rng(77)
    items = []
    for n_tok in (85, 143):
        t = np.sort(rng.uniform(0.05, 5.95, size=n_tok))
        items.append(
            {
                "times": t,
                "vals": rng.standard_normal((n_tok, 4)),
                "source_ids": rng.integers(0, 4, size=n_tok, dtype=np.int64),
                "weights": np.full(n_tok, 6.0 / n_tok),
                "q_times": np.array([6.0, 6.5, 8.0]),
                "q_targets": rng.standard_normal((3, 4)),
            }
        )
    batch = collate_exp012_batch(items)
    kw = {k: v for k, v in batch.items() if k != "q_targets"}

    p_ref, _, _ = ref_mod(**kw)
    ((p_ref - batch["q_targets"]) ** 2).mean().backward()

    p_chk, _, _ = chk_mod(**kw)
    ((p_chk - batch["q_targets"]) ** 2).mean().backward()

    assert (p_ref - p_chk).abs().max().item() < 1e-5, f"Max output diff: {(p_ref - p_chk).abs().max().item()}"
    for (n1, pr), (_, pc) in zip(ref_mod.named_parameters(), chk_mod.named_parameters()):
        assert pr.grad is not None and pc.grad is not None
        g_diff = (pr.grad - pc.grad).abs().max().item()
        assert g_diff < 1e-4, f"Grad mismatch on {n1}: {g_diff}"
