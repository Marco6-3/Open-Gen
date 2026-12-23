"""Unit tests for Tier 1 Analytic Twin Benchmarks (H1-H4) and Zero-Truncation Coverage Guard."""

from __future__ import annotations

import pytest
import torch

from exp010.eval.coverage_guard import (
    OfflineWindowRecord,
    evaluate_full_offline_dataset,
)
from exp010.eval.twins_analytic import (
    TWIN_TASKS,
    OracleAnalyticPolicy,
    assert_strict_twin_identifiability,
    evaluate_twin_pair_metrics,
    generate_analytic_twin_pairs,
)
from exp010.policies import ChronosJointTimePolicy, make_chronos_config


@pytest.mark.parametrize("task_name", TWIN_TASKS)
def test_all_analytic_twins_satisfy_strict_identifiability_and_oracle_solves_100pct(task_name: str) -> None:
    twins = generate_analytic_twin_pairs(task_name, n_pairs=32, n_obs=8, horizon=5, seed=2026)
    stats = assert_strict_twin_identifiability(twins.batch_a, twins.batch_b)
    assert stats["bayes_blind_rmse"] > 0.02

    # 1. Exact Oracle achieves ~0.0 RMSE and 100% twin disambiguation
    oracle = OracleAnalyticPolicy(task_name)
    pa, _ = oracle.predict_chunk(twins.batch_a)
    pb, _ = oracle.predict_chunk(twins.batch_b)
    m_oracle = evaluate_twin_pair_metrics(pa, pb, twins)
    assert m_oracle["rmse"] < 1e-5
    assert m_oracle["twin_disambiguation_acc"] == 1.0

    # 2. Any timestamp-blind policy (IndexPos) outputs IDENTICAL predictions -> 0% disambiguation & >= Bayes floor!
    blind = ChronosJointTimePolicy(make_chronos_config("tiny_debug", time_preset="index_pos", flow_steps=2))
    ba, _ = blind.predict_chunk(twins.batch_a)
    bb, _ = blind.predict_chunk(twins.batch_b)
    assert torch.equal(ba, bb), f"IndexPos must output identical actions on twin pair {task_name}!"
    m_blind = evaluate_twin_pair_metrics(ba, bb, twins)
    assert m_blind["twin_disambiguation_acc"] == 0.0
    assert m_blind["rmse"] >= twins.bayes_blind_rmse - 1e-6


def test_tiny_cpu_smoke_chronos_rope_beats_index_pos_and_bayes_floor() -> None:
    """Fast CPU gradient-flow sanity test (NOT GPU training): verify Chronos-RoPE breaks Bayes floor
    while timestamp-blind IndexPos stays strictly above the Bayes floor under identical budget."""
    twins = generate_analytic_twin_pairs("T2b_cross_modal_skew", n_pairs=16, n_obs=6, horizon=3, seed=55)

    def _run(preset: str) -> dict[str, float]:
        torch.manual_seed(123)
        policy = ChronosJointTimePolicy(
            make_chronos_config("tiny_debug", time_preset=preset, objective="clean_l1", flow_steps=2)
        )
        opt = torch.optim.AdamW(policy.parameters(), lr=6e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=2e-4)
        for _ in range(220):
            opt.zero_grad(set_to_none=True)
            la, _ = policy.compute_loss(twins.batch_a)
            lb, _ = policy.compute_loss(twins.batch_b)
            (0.5 * (la + lb)).backward()
            opt.step()
            sched.step()
        pa, _ = policy.predict_chunk(twins.batch_a)
        pb, _ = policy.predict_chunk(twins.batch_b)
        if preset == "index_pos":
            assert torch.equal(pa, pb), "IndexPos must remain bit-identical on twin pairs after training!"
        return evaluate_twin_pair_metrics(pa, pb, twins)

    m_chronos = _run("rope_chronos")
    m_blind = _run("index_pos")
    assert m_chronos["rmse_over_bayes_floor"] < 0.50, f"Expected Chronos-RoPE to break Bayes floor: {m_chronos}"
    assert m_chronos["twin_disambiguation_acc"] >= 0.70, f"Expected high twin disambiguation: {m_chronos}"
    assert m_blind["rmse_over_bayes_floor"] >= 0.99, f"IndexPos cannot beat Bayes blind floor: {m_blind}"
    assert m_blind["twin_disambiguation_acc"] == 0.0


@pytest.mark.parametrize("n_windows", [257, 2048])
def test_coverage_guard_never_truncates_257_or_2048_windows(n_windows: int) -> None:
    """Directly satisfies exp009/README.md §05 requirement: test 257 and 2,048 window full coverage!"""
    # Build synthetic records spanning 2 tasks and 4 strata with distinct delays (40 ms vs 240 ms)
    n_scenes = max(65, n_windows // 4)
    twins = generate_analytic_twin_pairs("T3a_action_start_delay", n_pairs=2, n_obs=4, horizon=3, seed=9)
    # Extract single-item template batches with exact distinct delays
    item_40 = twins.batch_a.clone()
    item_40.obs_tokens = item_40.obs_tokens[:1]
    item_40.obs_times_ns = item_40.obs_times_ns[:1]
    item_40.obs_modality = item_40.obs_modality[:1]
    item_40.obs_valid = item_40.obs_valid[:1]
    item_40.t_decide_ns = item_40.t_decide_ns[:1]
    item_40.action_times_ns = item_40.action_times_ns[:1]
    item_40.action_targets = item_40.action_targets[:1]
    item_40.action_valid = item_40.action_valid[:1]
    item_40.pnow = item_40.pnow[:1]
    item_40.nominal_delay_ns = item_40.nominal_delay_ns[:1]
    item_40.history_horizon_ns = item_40.history_horizon_ns[:1]
    item_40.true_obs_times_ns = item_40.true_obs_times_ns[:1]
    item_40.episode_ids = ["s0"]

    item_240 = twins.batch_b.clone()
    item_240.obs_tokens = item_240.obs_tokens[:1]
    item_240.obs_times_ns = item_240.obs_times_ns[:1]
    item_240.obs_modality = item_240.obs_modality[:1]
    item_240.obs_valid = item_240.obs_valid[:1]
    item_240.t_decide_ns = item_240.t_decide_ns[:1]
    item_240.action_times_ns = item_240.action_times_ns[:1]
    item_240.action_targets = item_240.action_targets[:1]
    item_240.action_valid = item_240.action_valid[:1]
    item_240.pnow = item_240.pnow[:1]
    item_240.nominal_delay_ns = item_240.nominal_delay_ns[:1]
    item_240.history_horizon_ns = item_240.history_horizon_ns[:1]
    item_240.true_obs_times_ns = item_240.true_obs_times_ns[:1]
    item_240.episode_ids = ["s1"]

    d40 = float(item_40.start_delay_s[0].item())
    d240 = float(item_240.start_delay_s[0].item())
    assert abs(d240 - d40) > 0.08

    records: list[OfflineWindowRecord] = []
    strata = ("nominal_async", "high_delay_240ms", "burst_drop_blackout", "s2_pad_geom_extrap")
    for idx in range(n_windows):
        sc_idx = idx % n_scenes
        st = strata[sc_idx % len(strata)]
        task = "S2" if st == "s2_pad_geom_extrap" else "S1"
        use_240 = st == "high_delay_240ms"
        records.append(
            OfflineWindowRecord(
                scene_id=f"sc_{sc_idx:04d}",
                task=task,
                stratum=st,
                split="sealed_test",
                record_delay_s=(d240 if use_240 else d40),
                batch_item=(item_240 if use_240 else item_40),
            )
        )

    oracle = OracleAnalyticPolicy("T3a_action_start_delay")
    res = evaluate_full_offline_dataset(oracle, records, batch_size=64, strict_sealed_delay_check=True)
    assert res["truncated"] is False
    assert res["n_windows_evaluated"] == n_windows
    assert res["n_unique_scenes_evaluated"] == n_scenes
    assert set(res["by_task"].keys()) == {"S1", "S2"}
    assert set(res["by_stratum"].keys()) == set(strata)
    assert res["by_task"]["S1"]["overall_active_rmse"] < 1e-5
    assert "dim_0" in res["by_task"]["S1"]["per_dim_rmse"]
    assert "dim_1" in res["by_task"]["S1"]["per_dim_rmse"]

    # Negative check: corrupting sealed delay (simulating Exp009's 40ms overwrite on 240ms stratum) MUST raise!
    bad_rec = OfflineWindowRecord(
        scene_id="sc_corrupt",
        task="S1",
        stratum="high_delay_240ms",
        split="sealed_test",
        record_delay_s=0.240,
        batch_item=item_40,
    )
    with pytest.raises(ValueError, match="Sealed delay mismatch"):
        evaluate_full_offline_dataset(oracle, [bad_rec], strict_sealed_delay_check=True)
