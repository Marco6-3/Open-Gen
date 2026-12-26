"""Phase 0 verification suite for Exp015 core contracts, scorers, sensor queue, registry, and runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn

from exp015.colab_campaign import run_colab_campaign
from exp015.contracts import (
    ARM_SOURCE_SLICES,
    ARM_WINDOW_S,
    FULL_STATE_DIM,
    SENSOR_DIM,
    count_parameters,
    forward_exp015_model,
    task_action_dim,
    task_model_out_dim,
    validate_candidate_contract,
)
from exp015.env_and_scorers import (
    PERTURBATION_BY_ID,
    PERTURBATION_CONDITIONS_EXP015,
    VISION_DELAY_SCAN_MS,
    Exp015SensorCondition,
    Exp015SensorQueue,
    aggregate_task_scores,
    collate_exp015_batch,
    collect_exp015_demonstrations,
    compute_component_state_metrics,
    evaluate_closed_loop_exp015,
    evaluate_closed_loop_multi_condition_exp015,
    extract_full_state_25d,
    get_initial_state_seeds,
    make_vision_delay_scan_conditions,
    score_grasp_episode,
    score_push_episode,
    score_reach_episode,
    set_phase1_test_seal,
    verify_split_disjointness,
)
from exp015.models.registry import (
    REFERENCE_SPECS,
    build_reference_model,
    build_registered_model,
    discover_registry,
    list_reference_models,
    validate_all_registered_models,
)
from exp015.runner import (
    RotatingCheckpointManager,
    load_completed_unit_records,
    run_bf16_numerical_sanity_check,
    run_exp015_phase,
    select_top_candidates_from_phase1,
)


def test_contracts_constants_and_reference_validation() -> None:
    assert SENSOR_DIM == 30
    assert ARM_SOURCE_SLICES == ((0, 14), (14, 23), (23, 30))
    assert ARM_WINDOW_S == pytest.approx(0.60)
    assert FULL_STATE_DIM == 25
    assert task_action_dim("reach") == 4
    assert task_action_dim("push") == 4
    assert task_action_dim("grasp") == 5
    assert task_model_out_dim("reach") == 29
    assert task_model_out_dim("grasp") == 30

    assert set(list_reference_models()) == {"Ref-MW-CTAttn", "Ref-LMW-Mamba", "Ref-Sync-ZOH-Grid"}
    for ref_name, ref_spec in REFERENCE_SPECS.items():
        res = validate_candidate_contract(
            ref_name,
            ref_spec,
            build_reference_model,
            scales_to_check=("2M", "8M"),
        )
        assert res["passed"] is True
        assert res["future_arrival_leakage"] == 0.0
        assert res["empty_stream_max_abs"] == 0.0
        assert res["clock_shift_1000s_max_diff"] < 1e-4


def test_contract_validator_catches_leakage_and_budget_violations() -> None:
    class LeakyOrSmallDummy(nn.Module):
        def __init__(self, d_in: int, d_out: int, leak: bool = False) -> None:
            super().__init__()
            self.leak = leak
            self.ablate_mode: str | None = None
            self.net = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, d_out))

        def forward(
            self,
            times: torch.Tensor,
            vals: torch.Tensor,
            source_ids: torch.Tensor,
            weights: torch.Tensor,
            valid_mask: torch.Tensor,
            q_times: torch.Tensor,
            return_attn: bool = False,
            arrival_times: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
            if self.leak:
                mask = valid_mask
            else:
                t_now = q_times[:, 0:1].to(torch.float64)
                mask = valid_mask & (times.to(torch.float64) <= t_now + 1e-11)
                if arrival_times is not None:
                    mask = mask & (arrival_times.to(torch.float64) <= t_now + 1e-11)
            cnt = mask.sum(dim=1, keepdim=True).clamp(min=1).unsqueeze(-1).to(vals.dtype)
            pooled = (torch.where(mask.unsqueeze(-1), vals, torch.zeros_like(vals)).sum(dim=1, keepdim=True)) / cnt
            out = self.net(pooled).expand(-1, q_times.shape[1], -1)
            has_any = mask.any(dim=1).view(-1, 1, 1)
            out = torch.where(has_any, out, torch.zeros_like(out))
            return out, out, {}

    # 1. Fails 2M budget when low_param_reference=False
    with pytest.raises(ValueError, match="outside"):
        validate_candidate_contract(
            "SmallIllegal",
            {"uses_geometric_prior": False, "low_param_reference": False},
            lambda name, d_in, d_out, **kw: LeakyOrSmallDummy(d_in, d_out, leak=False),
        )

    # 2. Passes when low_param_reference=True and causal
    ok = validate_candidate_contract(
        "SmallRefLegal",
        {"uses_geometric_prior": False, "low_param_reference": True},
        lambda name, d_in, d_out, **kw: LeakyOrSmallDummy(d_in, d_out, leak=False),
    )
    assert ok["passed"] is True

    # 3. Catches future arrival leakage immediately
    with pytest.raises(ValueError, match="future arrival leakage"):
        validate_candidate_contract(
            "LeakyArrival",
            {"uses_geometric_prior": False, "low_param_reference": True},
            lambda name, d_in, d_out, **kw: LeakyOrSmallDummy(d_in, d_out, leak=True),
        )


def test_ref_sync_zoh_submillisecond_float64_and_tie_symmetry() -> None:
    model = build_registered_model("Ref-Sync-ZOH-Grid", d_in=30, d_out=29, scale="2M")
    model.eval()

    # Two events separated by 20 microseconds (0.000020s) at t ~ 10000.0s (where fp32 ULP is ~0.98ms!)
    t_base = 10_000.0
    v_older = torch.full((1, 1, 30), -3.0, dtype=torch.float32)
    v_newer = torch.full((1, 1, 30), +5.0, dtype=torch.float32)
    batch = {
        "times": torch.tensor([[t_base + 0.100000, t_base + 0.100020]], dtype=torch.float64),
        "arrival_times": torch.tensor([[t_base + 0.100000, t_base + 0.100020]], dtype=torch.float64),
        "vals": torch.cat([v_older, v_newer], dim=1),
        "source_ids": torch.tensor([[0, 0]], dtype=torch.long),
        "weights": torch.tensor([[0.05, 0.05]], dtype=torch.float32),
        "valid_mask": torch.tensor([[True, True]], dtype=torch.bool),
        "q_times": torch.tensor([[t_base + 0.200000]], dtype=torch.float64),
    }
    batch_perm = {
        "times": batch["times"][:, [1, 0]],
        "arrival_times": batch["arrival_times"][:, [1, 0]],
        "vals": batch["vals"][:, [1, 0], :],
        "source_ids": batch["source_ids"],
        "weights": batch["weights"],
        "valid_mask": batch["valid_mask"],
        "q_times": batch["q_times"],
    }
    p1, _, _ = forward_exp015_model(model, batch)
    p2, _, _ = forward_exp015_model(model, batch_perm)
    assert float((p1 - p2).abs().max().item()) < 1e-6


def test_disjoint_splits_and_phase1_runtime_seal() -> None:
    report = verify_split_disjointness(n_episodes=300)
    assert report["disjoint"] is True

    legacy_reach = get_initial_state_seeds("reach", "legacy_exp013_eval", 5)
    assert legacy_reach == [91000 + 90000 + ep * 29 for ep in range(5)]

    set_phase1_test_seal(True)
    try:
        _ = get_initial_state_seeds("reach", "val_select", 8)
        with pytest.raises(PermissionError, match="test_sealed"):
            _ = get_initial_state_seeds("reach", "test_sealed", 8)
    finally:
        set_phase1_test_seal(False)


def test_dual_reach_push_and_grasp_6stage_funnel_scorers() -> None:
    # 1. Reach: enters <2.8cm only in final 20ms (10 substeps at 500Hz), outside for prior 280ms
    #    -> sr_legacy (last 15 substeps = 30ms mean < 2.8cm) is True, sr_corrected (last 150 = 300ms) is False!
    goal = np.array([0.30, 0.0, 0.12], dtype=np.float64)
    reach_hist: list[dict[str, np.ndarray]] = []
    for k in range(200):
        dist = 0.060 if k < 186 else 0.004
        ee = goal + np.array([dist, 0.0, 0.0], dtype=np.float64)
        reach_hist.append({"ee_pos": ee, "goal_pos": goal, "ee_vel": np.zeros(3, dtype=np.float64)})

    r_score = score_reach_episode(reach_hist, dt_sim=0.002)
    assert r_score["sr_legacy"] is True
    assert r_score["sr_corrected"] is False
    assert r_score["arrived"] is True
    assert r_score["first_arrival_time_s"] == pytest.approx(186 * 0.002)

    # 2. Push diagnostics
    push_hist: list[dict[str, np.ndarray]] = []
    p_goal = np.array([0.34, 0.0, 0.02], dtype=np.float64)
    for k in range(200):
        frac = min(1.0, k / 120.0)
        obj_x = 0.24 + frac * 0.115  # slight 1.5cm overpush past 0.34, still < 3.8cm radius
        obj = np.array([obj_x, 0.0, 0.02], dtype=np.float64)
        ee = np.array([obj_x - 0.034, 0.0, 0.022], dtype=np.float64)
        push_hist.append(
            {
                "ee_pos": ee,
                "obj_pos": obj,
                "goal_pos": p_goal,
                "obj_vel": np.zeros(3, dtype=np.float64),
                "contact_force": np.array([1.2, 0.0, 0.0], dtype=np.float64),
            }
        )
    p_score = score_push_episode(push_hist, dt_sim=0.002)
    assert p_score["sr_legacy"] is True
    assert p_score["sr_corrected"] is True
    assert p_score["made_contact"] is True
    assert p_score["overpush_m"] == pytest.approx(0.015, abs=1e-4)
    assert p_score["push_dir_err_deg"] < 1.0

    # 3. Grasp 6-stage sequential funnel: Episode A completes s1..s6; Episode B drops cube during hold (s1..s5, !s6)
    g_goal = np.array([0.28, 0.0, 0.13], dtype=np.float64)

    def _make_grasp_ep(drop_at_end: bool) -> list[dict[str, np.ndarray]]:
        snaps: list[dict[str, np.ndarray]] = []
        for k in range(240):
            if k < 15:
                ee = np.array([0.28, 0.0, 0.075])
                cube = np.array([0.28, 0.0, 0.018])
                gw, tf = 0.034, 0.0
            elif k < 30:
                ee = np.array([0.28, 0.0, 0.020])
                cube = np.array([0.28, 0.0, 0.018])
                gw, tf = 0.032, 0.0
            elif k < 45:
                ee = np.array([0.28, 0.0, 0.020])
                cube = np.array([0.28, 0.0, 0.018])
                gw, tf = 0.017, 2.2
            elif k < 70:
                ee = np.array([0.28, 0.0, 0.070])
                cube = np.array([0.28, 0.0, 0.068])
                gw, tf = 0.017, 2.2
            elif drop_at_end and k >= 210:
                ee = g_goal.copy()
                cube = np.array([0.28, 0.0, 0.018])
                gw, tf = 0.017, 0.0
            else:
                ee = g_goal.copy()
                cube = g_goal.copy()
                gw, tf = 0.017, 2.2
            snaps.append(
                {
                    "ee_pos": ee,
                    "obj_pos": cube,
                    "goal_pos": g_goal,
                    "grip_w": np.array([gw]),
                    "touch_force": np.array([tf]),
                }
            )
        return snaps

    g_ok = score_grasp_episode(_make_grasp_ep(drop_at_end=False), dt_sim=0.002)
    g_drop = score_grasp_episode(_make_grasp_ep(drop_at_end=True), dt_sim=0.002)
    assert all(g_ok["stages"].values())
    assert g_drop["stages"]["s5_carry"] is True
    assert g_drop["stages"]["s6_hold_300ms"] is False

    agg = aggregate_task_scores("grasp", [g_ok, g_drop])
    assert agg["funnel_unconditional"]["s5_carry"] == pytest.approx(1.0)
    assert agg["funnel_unconditional"]["s6_hold_300ms"] == pytest.approx(0.5)
    assert agg["funnel_conditional"]["s6_hold_300ms_given_s5"] == pytest.approx(0.5)


def test_25d_state_extraction_and_component_breakdown() -> None:
    rng = np.random.default_rng(42)
    snaps = []
    for _ in range(32):
        s = {
            "q": rng.normal(0.0, 0.5, size=4),
            "qvel": rng.normal(0.0, 1.0, size=4),
            "ee_pos": rng.uniform(0.15, 0.35, size=3),
            "ee_vel": rng.normal(0.0, 0.3, size=3),
            "obj_pos": rng.uniform(0.20, 0.35, size=3),
            "obj_vel": rng.normal(0.0, 0.2, size=3),
            "goal_pos": rng.uniform(0.20, 0.38, size=3),
            "grip_w": np.array([0.025]),
            "touch_force": np.array([0.0]),  # zero variance edge case
        }
        snaps.append(extract_full_state_25d(s))
    true_25 = np.stack(snaps, axis=0)
    pred_25 = true_25 + rng.normal(0.0, 0.02, size=true_25.shape)
    comp = compute_component_state_metrics(pred_25, true_25)
    required_groups = {
        "overall_25d",
        "legacy_12d",
        "joint",
        "ee",
        "object",
        "relative_ee_to_obj_and_goal",
        "contact_and_touch",
        "gripper",
    }
    assert required_groups.issubset(set(comp.keys()))
    for grp in required_groups:
        assert np.isfinite(comp[grp]["rmse"])
        assert np.isfinite(comp[grp]["nrmse"])


def test_sensor_queue_causality_rare_source_guard_and_single_variable_suite() -> None:
    assert len(PERTURBATION_CONDITIONS_EXP015) == 10
    delay_conds = make_vision_delay_scan_conditions()
    assert len(delay_conds) == len(VISION_DELAY_SCAN_MS) == 8

    # Rare-source truncation guard: 2 early VISION events + 140 later PROPRIO/WRIST events + 1 unarrived VISION
    q = Exp015SensorQueue(PERTURBATION_BY_ID["S0_nominal"], seed=7, window_s=0.60, max_window_events=108)
    vis_payload = np.ones(SENSOR_DIM, dtype=np.float64) * 3.0
    unarr_payload = np.ones(SENSOR_DIM, dtype=np.float64) * 999.0
    q.append_raw_event(t_capture=0.05, t_arrival=0.06, source_id=1, payload=vis_payload)
    q.append_raw_event(t_capture=0.10, t_arrival=0.11, source_id=1, payload=vis_payload)
    # Unarrived future event at t_ctrl=0.55 (captured at 0.45, arrives at 0.63 > 0.55)
    q.append_raw_event(t_capture=0.45, t_arrival=0.63, source_id=1, payload=unarr_payload)
    for i in range(140):
        tc = 0.12 + i * 0.0028
        q.append_raw_event(t_capture=tc, t_arrival=tc + 0.005, source_id=(0 if i % 2 == 0 else 2), payload=np.zeros(30))

    t_cap, t_arr, vals, srcs, weights = q.query_causal_window(t_ctrl=0.55)
    assert t_cap.dtype == np.float64 and t_arr.dtype == np.float64
    assert len(t_cap) == 108
    assert np.all(t_arr <= 0.55 + 1e-12)
    assert not np.any(vals > 100.0)  # zero unarrived leakage
    assert np.sum(srcs == 1) == 2  # both arrived rare VISION packets rescued from truncation!
    assert q.n_rare_source_rescues == 1

    # S4 (delay_jitter_sorted) vs S5 (pure_ooo_arrival) must yield identical visible event multiset!
    q_s4 = Exp015SensorQueue(PERTURBATION_BY_ID["S4_delay_jitter_sorted"], seed=555, window_s=0.60)
    q_s5 = Exp015SensorQueue(PERTURBATION_BY_ID["S5_pure_ooo_arrival"], seed=555, window_s=0.60)
    dummy_snap = {
        "q": np.zeros(4),
        "qvel": np.zeros(4),
        "ctrl_arm": np.zeros(4),
        "grip_w": np.array([0.018]),
        "grip_vel": np.array([0.0]),
        "ee_pos": np.ones(3) * 0.25,
        "obj_pos": np.ones(3) * 0.30,
        "goal_pos": np.ones(3) * 0.35,
        "ee_vel": np.zeros(3),
        "contact_force": np.zeros(3),
        "touch_force": np.array([0.0]),
    }
    for step in range(250):
        t_p = step * 0.002
        q_s4.ingest_snapshot(t_p, dummy_snap)
        q_s5.ingest_snapshot(t_p, dummy_snap)

    tc4, ta4, v4, s4, w4 = q_s4.query_causal_window(0.48)
    tc5, ta5, v5, s5, w5 = q_s5.query_causal_window(0.48)
    assert len(tc4) == len(tc5) > 10
    assert np.all(np.diff(tc4) >= -1e-12)  # S4 is capture-sorted
    assert np.allclose(np.sort(tc4), np.sort(tc5))
    assert np.isclose(np.sum(w4), np.sum(w5))

    # S8 duplicate burst 4x preserves total trapezoidal integral weight per source vs S0 nominal
    q_s0 = Exp015SensorQueue(Exp015SensorCondition("s0_det", dup_burst_factor=1), seed=777, max_window_events=500)
    q_s8 = Exp015SensorQueue(Exp015SensorCondition("s8_det", dup_burst_factor=4), seed=777, max_window_events=500)
    for step in range(100):
        t_p = step * 0.004
        q_s0.ingest_snapshot(t_p, dummy_snap)
        q_s8.ingest_snapshot(t_p, dummy_snap)
    _, _, _, s0_ids, w0 = q_s0.query_causal_window(0.36)
    _, _, _, s8_ids, w8 = q_s8.query_causal_window(0.36)
    assert len(w8) == 4 * len(w0)
    for m in (0, 1, 2):
        assert np.isclose(np.sum(w0[s0_ids == m]), np.sum(w8[s8_ids == m]), rtol=1e-6)


def test_runner_configs_checkpoints_bf16_sanity_and_phase1_selection(tmp_path: Path) -> None:
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    for fname in ("phase1_screening.json", "phase2_confirm.json", "phase3_scaling.json"):
        data = json.loads((cfg_dir / fname).read_text(encoding="utf-8"))
        assert data["checkpoint_interval_s"] <= 300.0
    p1_cfg = json.loads((cfg_dir / "phase1_screening.json").read_text(encoding="utf-8"))
    assert p1_cfg["closed_loop_eval_split"] == "val_select"
    assert p1_cfg["forbid_test_sealed"] is True

    # Registry dynamic validation (validates Ref-* plus any Agent A-F files already present)
    reg = discover_registry(force_reload=True)
    assert len(reg) >= 3
    audit_res = validate_all_registered_models(scales_to_check=("2M",), force_reload=False)
    assert all(v["passed"] for v in audit_res.values())

    # Rotating checkpoint atomic save + Drive sync + resume verification
    drive_dir = tmp_path / "mock_drive"
    work_dir = tmp_path / "work"
    ev_dir = tmp_path / "evidence"
    mod = build_registered_model("Ref-MW-CTAttn", d_in=30, d_out=29, scale="2M")
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5)
    mgr = RotatingCheckpointManager(
        local_unit_dir=work_dir / "checkpoints/test_u",
        rel_unit_dir=Path("checkpoints/test_u"),
        drive_root=drive_dir,
        config_hash="abc123hash",
        git_commit="deadbeef",
        interval_s=0.0,
    )
    mgr.maybe_save_periodic(
        lambda: mgr.build_payload(mod, opt, sched, None, epoch=2, global_step=44, best_val_loss=0.12, elapsed_gpu_wall_s=9.5, total_tokens=4096),
        force=True,
    )
    assert (drive_dir / "checkpoints/test_u/ckpt_latest.pt").exists()
    loaded = mgr.try_load_resume(device=torch.device("cpu"))
    assert loaded is not None and loaded["epoch"] == 2 and loaded["global_step"] == 44

    # End-to-end phase0_env and synthetic phase0_smoke
    repo_root = Path(__file__).resolve().parents[2]
    env_rep = run_exp015_phase(
        phase="phase0_env",
        repo_root=repo_root,
        work_dir=work_dir,
        ev_dir=ev_dir,
        drive_dir_str=str(drive_dir),
        device_str="cpu",
    )
    assert env_rep["bf16_sanity"]["passed"] is True
    assert (drive_dir / "evidence/phase0_env_report.json").exists()

    smoke_rep = run_exp015_phase(
        phase="phase0_smoke",
        repo_root=repo_root,
        work_dir=work_dir,
        ev_dir=ev_dir,
        drive_dir_str=str(drive_dir),
        models_override=["Ref-MW-CTAttn"],
        allow_synthetic_smoke=True,
        device_str="cpu",
    )
    assert smoke_rep["n_units"] == 1
    assert smoke_rep["test_sealed_accessed"] is False
    recs = load_completed_unit_records(ev_dir / "ledger_exp015.jsonl")
    assert len(recs) == 1
    rec = next(iter(recs.values()))
    for required_key in (
        "gpu_wall_time_s",
        "training_steps",
        "estimated_cu",
        "peak_vram_mib",
        "n_params",
        "tokens_per_sec",
        "val_metrics",
        "closed_loop_metrics",
        "checkpoint_sha256",
    ):
        assert required_key in rec

    # Phase 1 selection strictly enforces val_select and ranks top 3 novel candidates
    mock_p1_recs = []
    for idx, (cname, is_nov, sr) in enumerate(
        [
            ("Ref-Sync-ZOH-Grid", False, 0.90),
            ("Novel-Cand-1", True, 0.72),
            ("Novel-Cand-2", True, 0.85),
            ("Novel-Cand-3", True, 0.61),
            ("Novel-Cand-4", True, 0.79),
        ]
    ):
        for t_name in ("reach", "push"):
            mock_p1_recs.append(
                {
                    "phase": "phase1_screen",
                    "status": "completed",
                    "unit_id": f"p1_{t_name}_{cname}",
                    "arch": cname,
                    "task": t_name,
                    "eval_split": "val_select",
                    "agent": f"Agent_{idx}",
                    "family": "TestFam",
                    "is_novel_candidate": is_nov,
                    "is_reference_baseline": not is_nov,
                    "is_baseline_challenger": False,
                    "uses_geometric_prior": False,
                    "low_param_reference": False,
                    "n_params": 2_000_000,
                    "closed_loop_metrics": {
                        "S0_nominal": {"sr_corrected": sr, "online_state_25d_nrmse": 0.2},
                    },
                }
            )
    sel = select_top_candidates_from_phase1(mock_p1_recs, top_k_novel=3)
    assert sel["selected_top_novel_candidates"] == ["Novel-Cand-2", "Novel-Cand-4", "Novel-Cand-1"]

    # Rejects any accidental test_sealed record in Phase 1 selection
    bad_rec = dict(mock_p1_recs[0], eval_split="test_sealed")
    with pytest.raises(ValueError, match="val_select"):
        select_top_candidates_from_phase1([bad_rec], top_k_novel=3)

    # Direct bf16 sanity helper check
    dummy_b = collate_exp015_batch(
        [
            {
                "times": np.array([0.0, 0.1], dtype=np.float64),
                "arrival_times": np.array([0.0, 0.11], dtype=np.float64),
                "vals": np.zeros((2, 30), dtype=np.float32),
                "source_ids": np.array([0, 1], dtype=np.int64),
                "weights": np.array([0.1, 0.1], dtype=np.float32),
                "q_times": np.array([0.2], dtype=np.float64),
                "q_targets": np.zeros((1, 29), dtype=np.float32),
            }
        ]
    )
    sanity = run_bf16_numerical_sanity_check(mod, dummy_b, device=torch.device("cpu"), enable_bf16=True)
    assert sanity["passed"] is True
    assert count_parameters(mod) > 1_900_000

    # Verify Phase 4 runner driver hooks into exp015.falsification cleanly & fast (run_closed_loop=False in unit test)
    p4_rep = run_exp015_phase(
        phase="phase4_falsify",
        repo_root=repo_root,
        work_dir=work_dir,
        ev_dir=ev_dir,
        drive_dir_str=str(drive_dir),
        models_override=["Sync-LatestAge-MLP"] if "Sync-LatestAge-MLP" in reg else ["Ref-MW-CTAttn"],
        device_str="cpu",
        phase4_closed_loop=False,
        phase4_n_episodes=2,
    )
    assert p4_rep["phase"] == "phase4_falsify"
    assert p4_rep["used_trained_checkpoints"] is False
    assert (ev_dir / "phase4_falsification_summary.json").exists()

    # Verify colab_campaign writes live campaign_status.json after every unit & phase to Google Drive
    camp_state = run_colab_campaign(
        repo_root=repo_root,
        work_dir=tmp_path / "camp_work",
        ev_dir=tmp_path / "camp_ev",
        drive_dir_str=str(drive_dir),
        phases=["phase0_env", "phase0_smoke"],
        smoke_models=["Sync-LatestAge-MLP"] if "Sync-LatestAge-MLP" in reg else ["Ref-MW-CTAttn"],
        run_worker_benchmark=False,
        allow_synthetic_smoke=True,
        device_str="cpu",
    )
    assert camp_state["campaign_state"] == "completed"
    assert camp_state["phases_completed"] == ["phase0_env", "phase0_smoke"]
    drive_status = json.loads((drive_dir / "evidence/campaign_status.json").read_text(encoding="utf-8"))
    assert drive_status["campaign_state"] == "completed"
    assert drive_status["cumulative_ledger_telemetry"]["completed_units_total"] == 1


def test_vectorized_queue_and_parallel_sim_bit_exact_identity() -> None:
    """Verify bit-for-bit 0.0 numerical identity across vectorized queue, lazy ee_vel, and 1-vs-4 sim workers."""

    class _DeterministicMockWorkcell:
        def __init__(self, task: str) -> None:
            self.task = task
            self.dt_sim = 0.002
            self.substeps = 10
            self.dt_ctrl = 0.02
            self.n_ctrl_steps = 25
            self.act_dim = 5 if task == "grasp" else 4
            self.q = np.zeros(4, dtype=np.float64)
            self.qvel = np.zeros(4, dtype=np.float64)
            self.ctrl = np.zeros(4, dtype=np.float64)
            self.goal = np.zeros(3, dtype=np.float64)
            self._jac = np.array(
                [[0.15, -0.10, 0.08, 0.04], [0.12, 0.05, -0.06, 0.02], [0.02, 0.18, 0.11, -0.05]],
                dtype=np.float64,
            )

        def reset_episode(self, ep_seed: int) -> dict[str, np.ndarray]:
            rng = np.random.default_rng(ep_seed)
            self.q = rng.uniform(-0.4, 0.4, size=4).astype(np.float64)
            self.qvel = np.zeros(4, dtype=np.float64)
            self.ctrl = self.q.copy()
            self.goal = rng.uniform(0.20, 0.35, size=3).astype(np.float64)
            return self._snap(include_full_state=True, include_jacp_arm=True, need_ee_vel=True)

        def _snap(
            self,
            include_full_state: bool = True,
            include_jacp_arm: bool = True,
            need_ee_vel: bool = True,
        ) -> dict[str, np.ndarray]:
            ee_pos = np.array([0.25, 0.0, 0.10], dtype=np.float64) + self._jac @ self.q
            ee_vel = (self._jac @ self.qvel) if (need_ee_vel or include_full_state or include_jacp_arm) else np.zeros(3)
            snap: dict[str, np.ndarray] = {
                "q": self.q.copy(),
                "qvel": self.qvel.copy(),
                "ctrl_arm": self.ctrl.copy(),
                "ee_pos": ee_pos,
                "ee_vel": ee_vel,
                "obj_pos": self.goal.copy(),
                "obj_vel": np.zeros(3, dtype=np.float64),
                "goal_pos": self.goal.copy(),
                "contact_force": np.zeros(3, dtype=np.float64),
                "grip_w": np.array([0.018], dtype=np.float64),
                "grip_vel": np.array([0.0], dtype=np.float64),
                "touch_force": np.array([0.0], dtype=np.float64),
            }
            if include_jacp_arm:
                snap["jacp_arm"] = self._jac.copy()
            if include_full_state:
                snap["full_state_25d"] = extract_full_state_25d(snap)
            return snap

        def expert_action_delta_q(self, snap: dict[str, np.ndarray]) -> np.ndarray:
            err = snap["goal_pos"] - snap["ee_pos"]
            return np.clip(self._jac.T @ err * 4.0, -1.0, 1.0)

        def apply_action_to_ctrl(self, action_norm: np.ndarray) -> np.ndarray:
            act = np.clip(np.asarray(action_norm, dtype=np.float64), -1.0, 1.0)
            self.ctrl = self.ctrl + 0.04 * act[:4]
            return act

        def step_substep(
            self,
            include_full_state: bool = True,
            include_jacp_arm: bool = True,
            need_ee_vel: bool = True,
        ) -> dict[str, np.ndarray]:
            acc = 18.0 * (self.ctrl - self.q) - 3.5 * self.qvel
            self.qvel = self.qvel + self.dt_sim * acc
            self.q = self.q + self.dt_sim * self.qvel
            return self._snap(
                include_full_state=include_full_state,
                include_jacp_arm=include_jacp_arm,
                need_ee_vel=need_ee_vel,
            )

        def score_episode(self, history_snaps: list[dict[str, np.ndarray]]) -> dict[str, Any]:
            return score_reach_episode(history_snaps, dt_sim=self.dt_sim)

    # 1. Expert demo collection: n_sim_workers=1 vs n_sim_workers=4 bit-exact check
    demos_w1 = collect_exp015_demonstrations(
        "reach", "val_select", n_episodes=6, dart_noise_std=0.14, n_sim_workers=1, env_factory=_DeterministicMockWorkcell
    )
    demos_w4 = collect_exp015_demonstrations(
        "reach", "val_select", n_episodes=6, dart_noise_std=0.14, n_sim_workers=4, env_factory=_DeterministicMockWorkcell
    )
    for e1, e4 in zip(demos_w1, demos_w4):
        assert e1["ep_seed"] == e4["ep_seed"]
        for t1, t4 in zip(e1["ctrl_targets"], e4["ctrl_targets"]):
            assert np.array_equal(t1, t4)

    # 2. Closed-loop evaluation across OOO + sparse-vision truncation: n_sim_workers=1 vs n_sim_workers=4
    torch.manual_seed(101)
    mod = build_registered_model("Ref-MW-CTAttn", d_in=30, d_out=29, scale="2M").eval()
    for cid in ("S1_freq_vision_5hz", "S5_pure_ooo_arrival", "S8_dup_burst_4x"):
        r1 = evaluate_closed_loop_exp015(
            mod,
            "reach",
            PERTURBATION_BY_ID[cid],
            "val_select",
            n_eval_episodes=6,
            device=torch.device("cpu"),
            n_sim_workers=1,
            env_factory=_DeterministicMockWorkcell,
        )
        r4 = evaluate_closed_loop_exp015(
            mod,
            "reach",
            PERTURBATION_BY_ID[cid],
            "val_select",
            n_eval_episodes=6,
            device=torch.device("cpu"),
            n_sim_workers=4,
            env_factory=_DeterministicMockWorkcell,
        )
        assert r1["sr_legacy"] == r4["sr_legacy"]
        assert r1["sr_corrected"] == r4["sr_corrected"]
        assert r1["online_state_25d_nrmse"] == r4["online_state_25d_nrmse"]
        for comp_k in r1["state_components"]:
            assert r1["state_components"][comp_k]["rmse"] == r4["state_components"][comp_k]["rmse"]

    # 3. Multi-condition lockstep batched evaluation matches single-condition evaluation
    multi_conds = [PERTURBATION_BY_ID[cid] for cid in ("S1_freq_vision_5hz", "S5_pure_ooo_arrival", "S8_dup_burst_4x")]
    multi_res = evaluate_closed_loop_multi_condition_exp015(
        mod,
        "reach",
        multi_conds,
        "val_select",
        n_eval_episodes=6,
        device=torch.device("cpu"),
        max_conds_per_batch=3,
        env_factory=_DeterministicMockWorkcell,
    )
    for cid in ("S1_freq_vision_5hz", "S5_pure_ooo_arrival", "S8_dup_burst_4x"):
        single_res = evaluate_closed_loop_exp015(
            mod,
            "reach",
            PERTURBATION_BY_ID[cid],
            "val_select",
            n_eval_episodes=6,
            device=torch.device("cpu"),
            n_sim_workers=1,
            env_factory=_DeterministicMockWorkcell,
        )
        assert multi_res[cid]["sr_legacy"] == single_res["sr_legacy"]
        assert multi_res[cid]["sr_corrected"] == single_res["sr_corrected"]
        assert multi_res[cid]["online_state_25d_nrmse"] == pytest.approx(
            single_res["online_state_25d_nrmse"], abs=1e-5
        )


def test_mujoco_physics_rollout_when_installed() -> None:
    pytest.importorskip("mujoco")
    eps_1 = collect_exp015_demonstrations("reach", "val_select", n_episodes=4, dart_noise_std=0.14, n_sim_workers=1)
    eps_4 = collect_exp015_demonstrations("reach", "val_select", n_episodes=4, dart_noise_std=0.14, n_sim_workers=4)
    assert len(eps_1) == 4
    assert eps_1[0]["ctrl_targets"][0].shape == (29,)
    for a, b in zip(eps_1, eps_4):
        for ca, cb in zip(a["ctrl_targets"], b["ctrl_targets"]):
            assert np.array_equal(ca, cb)

    mod = build_registered_model("Ref-Sync-ZOH-Grid", d_in=30, d_out=29, scale="2M").eval()
    res_1 = evaluate_closed_loop_exp015(
        model=mod,
        task="reach",
        cond=PERTURBATION_BY_ID["S5_pure_ooo_arrival"],
        split="val_select",
        n_eval_episodes=4,
        device=torch.device("cpu"),
        n_sim_workers=1,
    )
    res_4 = evaluate_closed_loop_exp015(
        model=mod,
        task="reach",
        cond=PERTURBATION_BY_ID["S5_pure_ooo_arrival"],
        split="val_select",
        n_eval_episodes=4,
        device=torch.device("cpu"),
        n_sim_workers=4,
    )
    assert res_1["sr_legacy"] == res_4["sr_legacy"]
    assert res_1["sr_corrected"] == res_4["sr_corrected"]
    assert res_1["online_state_25d_nrmse"] == res_4["online_state_25d_nrmse"]
    assert "state_components" in res_1
