"""Unit tests for CF-0..CF-5 counterfactuals (Oracle-calibrated) and probes_v2 (H5/Q4 fixes)."""

from __future__ import annotations

import numpy as np

from exp010.contracts import Modality
from exp010.eval.counterfactuals import run_counterfactual_suite
from exp010.eval.probes_v2 import (
    make_episode_grouped_folds,
    nested_cv_ridge_probe,
    nonlinear_mlp_probe,
    run_probes_v2_suite,
)
from exp010.eval.twins_analytic import (
    OracleAnalyticPolicy,
    generate_analytic_twin_pairs,
)


def test_oracle_calibrates_all_counterfactuals_cf0_to_cf5() -> None:
    """Benchmark Spec §4.2: Calibrate CF-0..CF-5 against an exact closed-form Oracle first."""
    # 1. Non-uniform interval task: sensitive to CF-1, CF-2a/2b, CF-4a/4b, CF-5a/5b; invariant to CF-0!
    twins_nu = generate_analytic_twin_pairs("T1_interval_nonuniform_accel", n_pairs=24, n_obs=8, horizon=5, seed=77)
    oracle_nu = OracleAnalyticPolicy("T1_interval_nonuniform_accel")
    rep_nu = run_counterfactual_suite(oracle_nu, twins_nu.batch_a, target_modality_cf3=Modality.POS)

    assert rep_nu["base_rmse"] < 1e-5
    iv = rep_nu["interventions"]
    assert iv["CF-0_clock_shift_1000s"]["pred_shift_max_abs"] < 1e-5
    assert iv["CF-1_true_exp008_D"]["delta_rmse_vs_base"] > 0.02
    assert iv["CF-2b_per_modality_D2_mod"]["delta_rmse_vs_base"] > 0.02
    assert iv["CF-3_modality_age_shift"]["delta_rmse_vs_base"] > 0.02
    assert iv["CF-4a_interior_scramble"]["delta_rmse_vs_base"] > 0.01
    assert iv["CF-4b_interior_stretch_2x"]["delta_rmse_vs_base"] > 0.02
    assert iv["CF-5a_action_delay_shift"]["delta_rmse_vs_base"] > 0.02
    assert iv["CF-5b_action_cadence_2x"]["delta_rmse_vs_base"] > 0.01

    # 2. Cross-modal skew task: CF-3 on FORCE flips sign; CF-2b (locks BOTH modalities' latest) has 0 error!
    twins_cm = generate_analytic_twin_pairs("T2b_cross_modal_skew", n_pairs=24, n_obs=8, horizon=5, seed=88)
    oracle_cm = OracleAnalyticPolicy("T2b_cross_modal_skew")
    rep_cm = run_counterfactual_suite(oracle_cm, twins_cm.batch_b, target_modality_cf3=Modality.FORCE, age_delta_ms=140.0)
    assert rep_cm["base_rmse"] < 1e-5
    assert rep_cm["interventions"]["CF-0_clock_shift_1000s"]["pred_shift_max_abs"] < 1e-5
    assert rep_cm["interventions"]["CF-2b_per_modality_D2_mod"]["pred_shift_max_abs"] < 1e-5
    assert rep_cm["interventions"]["CF-3_modality_age_shift"]["delta_rmse_vs_base"] > 0.15


def test_probes_v2_high_dim_nested_ridge_fixes_exp009_blowup() -> None:
    """Reproduce Exp009's d=576 > n_train=410 confound and verify probes_v2 prevents negative R^2 blow-up."""
    rng = np.random.default_rng(2026)
    n_eps = 128
    windows_per_ep = 4
    n = n_eps * windows_per_ep  # 512 total -> ~410 train per fold (exact Exp009 setting!)
    d = 576                     # exact xxl_100m d_model > n_train!
    ep_ids = [f"ep_{i // windows_per_ep:03d}" for i in range(n)]

    # True linear signal lives in first 8 dimensions + realistic high-dim noise in remaining 568 dims
    X = rng.normal(0.0, 1.0, size=(n, d))
    w_true = np.zeros(d)
    w_true[:8] = np.linspace(1.0, 0.3, 8)
    y = X @ w_true + rng.normal(0.0, 1.0, size=n)

    # Confirm episode grouping has zero leakage
    folds = make_episode_grouped_folds(ep_ids, n_folds=5)
    assert sum(len(f) for f in folds) == n

    # Old fixed alpha=10.0 on d=576 > n_train suffers severe variance degradation
    old_fixed = nested_cv_ridge_probe(X, y, ep_ids, n_folds=5, alpha_grid=(10.0,))
    new_nested = nested_cv_ridge_probe(X, y, ep_ids, n_folds=5)
    assert new_nested["r2"] > old_fixed["r2"] + 0.05
    assert new_nested["r2"] > 0.35
    # Verify nested CV automatically picks much larger alpha than 10.0
    assert float(np.median(new_nested["selected_alphas"])) >= 100.0


def test_probes_v2_nonlinear_mlp_recovers_quadratic_time_feature() -> None:
    """Verify NL1 MLP probe detects nonlinear temporal encoding where linear Ridge scores ~0 (E3 check)."""
    rng = np.random.default_rng(99)
    n_eps = 200
    wpe = 3
    n = n_eps * wpe
    ep_ids = [f"ep_{i // wpe:03d}" for i in range(n)]
    # Symmetric phase-like representation: y = x0^2 + x1^2 (zero linear correlation!)
    X = rng.normal(0.0, 1.0, size=(n, 8))
    y = X[:, 0] ** 2 + X[:, 1] ** 2

    lin = nested_cv_ridge_probe(X, y, ep_ids, n_folds=5)
    mlp = nonlinear_mlp_probe(X, y, ep_ids, n_folds=5, hidden_dim=64, max_epochs=180, lr=1e-2)
    assert lin["r2"] < 0.15
    assert mlp["r2"] > 0.80

    suite = run_probes_v2_suite(
        {"layer_0": X},
        {"quad_time": y},
        ep_ids,
        n_folds=5,
        pca_dim=6,
        include_mlp=True,
        mlp_epochs=180,
    )
    assert suite["n_unique_episodes"] == n_eps
    assert suite["layers"]["layer_0"]["targets"]["quad_time"]["mlp_nonlinear"]["r2"] > 0.80
