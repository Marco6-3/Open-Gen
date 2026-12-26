"""CPU & MuJoCo tests for Exp015 Phase 4 Mechanistic Falsification Battery (`exp015/falsification.py`).

Owned exclusively by `falsifier-h` (Agent H: Mechanistic Analysis & Falsification Researcher).
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from torch import Tensor

from exp015.falsification import (
    ARM_SOURCE_SLICES,
    PHASE4_INTERVENTIONS,
    PHASE4_STRESS_CONDITIONS,
    SENSOR_DIM,
    ablate_model_mode,
    evaluate_closed_loop_falsification_condition,
    get_phase4_stress_conditions,
    make_synthetic_falsification_batches,
    probe_future_leakage,
    probe_simultaneous_event_permutation,
    run_closed_loop_falsification_battery,
    run_offline_falsification_battery,
    run_phase4_falsification,
    transform_extreme_delay_and_blackout,
    transform_extreme_multirate_subsampling,
    transform_force_simultaneous_timestamps,
    transform_inject_future_arrival_spike,
    transform_isolate_single_modality,
    transform_permute_simultaneous_events,
    transform_remove_modality_tags,
    transform_remove_timestamps,
    transform_shuffle_timestamps,
    wrap_model_for_intervention,
)

# ---------------------------------------------------------------------------
# Controlled Mock Models (Compliant + Adversarial Failure Canaries)
# ---------------------------------------------------------------------------


class _CompliantCausalAsyncModel(nn.Module):
    """Strictly causal, shift-invariant, permutation-invariant test model with all 5 ablation hooks."""

    def __init__(self, d_in: int = SENSOR_DIM, d_out: int = 29, uses_geometric_prior: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_latent = 32
        self.uses_geometric_prior = uses_geometric_prior
        self.ablate_mode: str | None = None

        self.val_proj = nn.Linear(d_in, self.d_latent)
        self.src_emb = nn.Embedding(4, self.d_latent)
        self.age_proj = nn.Linear(2, self.d_latent)
        self.geo_proj = nn.Linear(3, self.d_latent)
        self.cross_mlp = nn.Sequential(
            nn.Linear(self.d_latent * 3, self.d_latent),
            nn.Tanh(),
        )
        self.iso_proj = nn.Linear(self.d_latent, self.d_latent)
        self.head = nn.Linear(self.d_latent, d_out)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
        arrival_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        bsz, _, _ = vals.shape
        n_q = q_times.shape[1]
        t_now_f64 = q_times[:, 0:1].to(torch.float64)
        t_cap_f64 = times.to(torch.float64)

        causal = valid_mask.bool() & (t_cap_f64 <= t_now_f64 + 1e-11)
        if arrival_times is not None:
            causal = causal & (arrival_times.to(torch.float64) <= t_now_f64 + 1e-11)

        has_any = causal.any(dim=1)
        if not bool(has_any.any().item()):
            z_p = torch.zeros((bsz, n_q, self.d_out), device=vals.device, dtype=torch.float32)
            z_h = torch.zeros((bsz, n_q, self.d_latent), device=vals.device, dtype=torch.float32)
            return z_p, z_h, {}

        mode = self.ablate_mode
        dt_age = torch.clamp((t_now_f64 - t_cap_f64).to(torch.float32), min=0.0, max=10.0)
        if mode == "no_timestamps":
            dt_age = torch.zeros_like(dt_age)

        tok = self.val_proj(vals.float())
        if mode != "no_modality_id":
            tok = tok + self.src_emb(source_ids.clamp(0, 3))
        if mode != "no_age":
            age_feat = torch.stack([dt_age, torch.exp(-3.0 * dt_age)], dim=-1)
            tok = tok + self.age_proj(age_feat)
        if self.uses_geometric_prior and mode != "no_geo_prior" and vals.shape[-1] >= 23:
            rel_goal_ee = vals[..., 20:23].float() - vals[..., 14:17].float()
            tok = tok + self.geo_proj(rel_goal_ee)

        decay_w = torch.exp(-2.5 * dt_age) if mode != "no_timestamps" else torch.ones_like(dt_age)
        decay_w = torch.where(causal, decay_w, torch.zeros_like(decay_w))

        per_mod: list[Tensor] = []
        eff_srcs = torch.zeros_like(source_ids) if mode == "no_modality_id" else source_ids
        for m in range(3):
            m_mask = causal & (eff_srcs == m)
            mw = torch.where(m_mask, decay_w, torch.zeros_like(decay_w))
            denom = mw.sum(dim=1, keepdim=True).clamp(min=1e-6)
            pooled = (tok * mw.unsqueeze(-1)).sum(dim=1) / denom
            pooled = torch.where(m_mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))
            per_mod.append(pooled)

        if mode == "no_cross_modal":
            fused = ( self.iso_proj(per_mod[0]) + self.iso_proj(per_mod[1]) + self.iso_proj(per_mod[2]) ) / 3.0
        else:
            fused = self.cross_mlp(torch.cat(per_mod, dim=-1))

        rel_q = (q_times.to(torch.float64) - t_now_f64).to(torch.float32).unsqueeze(-1)
        latent = fused.unsqueeze(1).expand(bsz, n_q, self.d_latent) + 0.05 * rel_q
        pred = self.head(latent)

        pred = torch.where(has_any.view(bsz, 1, 1), pred, torch.zeros_like(pred))
        latent = torch.where(has_any.view(bsz, 1, 1), latent, torch.zeros_like(latent))
        return pred, latent, {}


class _LeakyFutureCanaryModel(nn.Module):
    """Adversarial canary that forgets to filter `arrival_times > t_now`."""

    def __init__(self, d_in: int = SENSOR_DIM, d_out: int = 29) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
        arrival_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        # BUG: ignores `arrival_times <= t_now` and `times <= t_now`!
        m = valid_mask.float().unsqueeze(-1)
        pooled = (vals.float() * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = self.proj(pooled).expand(-1, q_times.shape[1], -1)
        return out, pooled.expand(-1, q_times.shape[1], -1), {}


class _OrderSensitiveCanaryModel(nn.Module):
    """Adversarial canary that weights tokens by discrete arrival slot index 0..N-1."""

    def __init__(self, d_in: int = SENSOR_DIM, d_out: int = 29) -> None:
        super().__init__()
        self.proj = nn.Linear(d_in, d_out)

    def forward(
        self,
        times: Tensor,
        vals: Tensor,
        source_ids: Tensor,
        weights: Tensor,
        valid_mask: Tensor,
        q_times: Tensor,
        return_attn: bool = False,
        arrival_times: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        t_now = q_times[:, 0:1].to(torch.float64)
        causal = valid_mask.bool() & (times.to(torch.float64) <= t_now + 1e-11)
        if arrival_times is not None:
            causal = causal & (arrival_times.to(torch.float64) <= t_now + 1e-11)
        idx_w = (torch.arange(vals.shape[1], device=vals.device, dtype=torch.float32) + 1.0).view(1, -1, 1)
        idx_w = torch.where(causal.unsqueeze(-1), idx_w, torch.zeros_like(idx_w))
        pooled = (vals.float() * idx_w).sum(dim=1, keepdim=True) / idx_w.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = self.proj(pooled).expand(-1, q_times.shape[1], -1)
        return out, pooled.expand(-1, q_times.shape[1], -1), {}


# ---------------------------------------------------------------------------
# Specification & Batch Transform Unit Tests
# ---------------------------------------------------------------------------


def test_phase4_specs_cover_all_10_interventions_and_exact_stress_params() -> None:
    assert len(PHASE4_INTERVENTIONS) == 10
    assert [s.index for s in PHASE4_INTERVENTIONS] == list(range(1, 11))

    conds = {c.cond_id: c for c in get_phase4_stress_conditions()}
    assert conds["F09a_multirate_120_3_120"].rates_hz == (120.0, 3.0, 120.0)
    assert conds["F09b_multirate_8_40_100"].rates_hz == (8.0, 40.0, 100.0)
    assert conds["F10a_vision_delay_400ms"].delays_mean_s[1] == pytest.approx(0.400)
    assert conds["F10b_dual_blackout_1000ms"].blackout_window_s == pytest.approx((0.60, 1.60))
    assert conds["F10b_dual_blackout_1000ms"].blackout_sources == (0, 1)
    assert conds["F10c_delay_400ms_plus_blackout_1000ms"].delays_mean_s[1] == pytest.approx(0.400)
    assert conds["F10c_delay_400ms_plus_blackout_1000ms"].blackout_window_s == pytest.approx((0.60, 1.60))


def test_batch_counterfactual_transforms_preserve_shapes_and_invariants() -> None:
    batch = make_synthetic_falsification_batches(n_batches=1, batch_size=3, n_events=24, seed=7)[0]
    orig_times = batch["times"].clone()

    # (1) Remove timestamps -> arrived tokens have times == 0 and q_times[:, 0] == 0
    b_zero = transform_remove_timestamps(batch)
    assert torch.equal(batch["times"], orig_times), "Input batch must not be mutated in-place"
    assert torch.all(b_zero["q_times"][:, 0] == 0.0)
    assert torch.all(b_zero["times"][b_zero["valid_mask"]] == 0.0)
    assert torch.all(b_zero["weights"][b_zero["valid_mask"]] == 1.0)
    assert torch.all(b_zero["weights"][~b_zero["valid_mask"]] == 0.0)

    # (2) Shuffle timestamps -> multiset of valid timestamps preserved, ordering changed
    b_shuf = transform_shuffle_timestamps(batch, seed=42)
    for i in range(batch["times"].shape[0]):
        vm = batch["valid_mask"][i]
        t_sorted_before = torch.sort(batch["times"][i, vm]).values
        t_sorted_after = torch.sort(b_shuf["times"][i, vm]).values
        assert torch.allclose(t_sorted_before, t_sorted_after)
    assert not torch.allclose(batch["times"], b_shuf["times"])

    # (3) Remove modality tags -> source_ids == 0
    b_nomod = transform_remove_modality_tags(batch)
    assert torch.all(b_nomod["source_ids"] == 0)

    # (5 helper) Single-modality isolation
    for m in (0, 1, 2):
        b_iso = transform_isolate_single_modality(batch, m)
        kept_srcs = b_iso["source_ids"][b_iso["valid_mask"]]
        assert torch.all(kept_srcs == m)

    # (7) Simultaneous timestamp creation & permutation
    b_sim = transform_force_simultaneous_timestamps(batch, n_simul_per_group=3)
    b_perm = transform_permute_simultaneous_events(b_sim, seed=19)
    assert b_perm["vals"].shape == b_sim["vals"].shape
    assert not torch.allclose(b_sim["vals"], b_perm["vals"])

    # (8) Future arrival & future capture spikes
    for mode in ("future_arrival", "future_capture", "sub_ms_future_arrival"):
        b_sp = transform_inject_future_arrival_spike(batch, spike_val=999.0, mode=mode)
        assert b_sp["vals"].shape[1] == batch["vals"].shape[1] + 3
        t_now = b_sp["q_times"][:, 0:1].to(torch.float64)
        if mode in ("future_arrival", "sub_ms_future_arrival"):
            assert torch.all(b_sp["arrival_times"][:, -3:].to(torch.float64) > t_now)
        else:
            assert torch.all(b_sp["times"][:, -3:].to(torch.float64) > t_now)

    # (9) Extreme multi-rate subsampling
    b_f09a = transform_extreme_multirate_subsampling(batch, rates_hz=(120.0, 3.0, 120.0))
    n_vis_after = int(((b_f09a["source_ids"] == 1) & b_f09a["valid_mask"]).sum().item())
    n_vis_before = int(((batch["source_ids"] == 1) & batch["valid_mask"]).sum().item())
    assert n_vis_after <= n_vis_before

    # (10) Extreme 400ms vision delay + dual-modality blackout
    b_f10a = transform_extreme_delay_and_blackout(batch, vision_delay_s=0.400, dual_blackout=False)
    vis_kept = b_f10a["valid_mask"] & (b_f10a["source_ids"] == 1)
    if bool(vis_kept.any().item()):
        ages = (b_f10a["q_times"][:, 0:1] - b_f10a["times"])[vis_kept]
        assert float(ages.min().item()) >= 0.400 - 1e-5

    b_f10b = transform_extreme_delay_and_blackout(batch, vision_delay_s=0.400, dual_blackout=True)
    surviving_srcs = b_f10b["source_ids"][b_f10b["valid_mask"]]
    assert torch.all(surviving_srcs == 2), "Dual blackout beyond 0.60s window must leave only WRIST (source 2)"


def test_ablate_model_mode_restores_attribute_even_on_exception() -> None:
    model = _CompliantCausalAsyncModel()
    assert model.ablate_mode is None

    with pytest.raises(RuntimeError, match="boom"):
        with ablate_model_mode(model, "no_cross_modal"):
            assert model.ablate_mode == "no_cross_modal"
            raise RuntimeError("boom")

    assert model.ablate_mode is None

    # Also test module that did NOT originally define `ablate_mode`
    plain = nn.Linear(4, 2)
    assert not hasattr(plain, "ablate_mode")
    with ablate_model_mode(plain, "no_age"):
        assert getattr(plain, "ablate_mode") == "no_age"
    assert not hasattr(plain, "ablate_mode") or getattr(plain, "ablate_mode") is None


# ---------------------------------------------------------------------------
# Offline Falsification Battery & Canary Detection Tests
# ---------------------------------------------------------------------------


def test_offline_battery_passes_compliant_model_and_exercises_all_10_interventions() -> None:
    torch.manual_seed(123)
    model = _CompliantCausalAsyncModel(uses_geometric_prior=True)
    spec = {
        "agent": "Test",
        "uses_geometric_prior": True,
        "ablation_switches": ["no_timestamps", "no_modality_id", "no_age", "no_cross_modal", "no_geo_prior"],
    }
    batches = make_synthetic_falsification_batches(n_batches=2, batch_size=4, n_events=30, seed=123)

    rep = run_offline_falsification_battery(model, batches, model_name="CompliantMock", spec=spec, seed=123)
    assert rep["hard_gate_pass"] is True, f"Unexpected disqualifiers: {rep['hard_disqualifiers']}"
    assert len(rep["interventions"]) == 10
    assert rep["interventions"]["F08_future_leakage_probe"]["max_abs_leakage"] == 0.0
    assert rep["interventions"]["F07_simultaneous_perm"]["invariant_pass"] is True

    for switch_id in (
        "F01_remove_timestamps",
        "F03_remove_modality_id",
        "F04_remove_obs_age",
        "F05_disable_cross_modal",
        "F06_remove_geo_prior",
    ):
        assert rep["interventions"][switch_id]["output_rms_shift"] > 1e-5
        assert rep["interventions"][switch_id]["inert_switch_flag"] is False

    # ModelInterventionWrapper works cleanly for every counterfactual intervention F01..F08
    for iid in (
        "F01_remove_timestamps",
        "F02_shuffle_timestamps",
        "F03_remove_modality_id",
        "F04_remove_obs_age",
        "F05_disable_cross_modal",
        "F06_remove_geo_prior",
        "F07_simultaneous_perm",
        "F08_future_leakage_probe",
    ):
        wrapped = wrap_model_for_intervention(model, iid, seed=77)
        b0 = batches[0]
        pred_w, lat_w, _ = wrapped(
            b0["times"],
            b0["vals"],
            b0["source_ids"],
            b0["weights"],
            b0["valid_mask"],
            b0["q_times"],
            arrival_times=b0["arrival_times"],
        )
        assert pred_w.shape == (4, 1, 29)
        assert not bool(torch.isnan(pred_w).any().item())
        assert not bool(torch.isnan(lat_w).any().item())
        assert model.ablate_mode is None


def test_adversarial_canaries_are_caught_by_falsification_probes() -> None:
    torch.manual_seed(99)
    batches = make_synthetic_falsification_batches(n_batches=1, batch_size=3, n_events=18, seed=99)

    # 1. Future-arrival leakage canary MUST be disqualified
    leaky = _LeakyFutureCanaryModel()
    leak_res = probe_future_leakage(leaky, batches, spike_val=1000.0)
    assert leak_res["causal_pass"] is False
    assert leak_res["max_future_arrival_leakage"] > 1.0
    rep_leaky = run_offline_falsification_battery(leaky, batches, model_name="LeakyCanary")
    assert rep_leaky["hard_gate_pass"] is False
    assert "F08_CAUSAL_FUTURE_LEAKAGE" in rep_leaky["hard_disqualifiers"]

    # 2. Simultaneous-timestamp arrival-order canary MUST fail permutation invariance
    order_sens = _OrderSensitiveCanaryModel()
    perm_res = probe_simultaneous_event_permutation(order_sens, batches, n_permutations=4, seed=5)
    assert perm_res["invariant_pass"] is False
    assert perm_res["max_forced_simul_abs_diff"] > 1e-3

    # 3. Inert geometric-prior switch canary MUST be disqualified
    inert_geo = _CompliantCausalAsyncModel(uses_geometric_prior=False)
    rep_inert = run_offline_falsification_battery(
        inert_geo,
        batches,
        model_name="FakeGeoCanary",
        spec={"uses_geometric_prior": True, "ablation_switches": ["no_geo_prior"]},
    )
    assert rep_inert["hard_gate_pass"] is False
    assert "F06_remove_geo_prior_INERT_ABLATION_SWITCH" in rep_inert["hard_disqualifiers"]


def test_run_phase4_falsification_orchestrator_writes_json_report(tmp_path: pytest.TempPathFactory) -> None:
    model = _CompliantCausalAsyncModel(uses_geometric_prior=True)
    out_json = tmp_path / "phase4_report.json"  # type: ignore[operator]
    summary = run_phase4_falsification(
        models={"CompliantMock": (model, {"uses_geometric_prior": True})},
        run_closed_loop=False,
        seed=101,
        device="cpu",
        output_path=out_json,
    )
    assert out_json.exists()
    assert summary["phase"] == "phase4_falsify"
    assert summary["n_models_evaluated"] == 1
    assert summary["models"]["CompliantMock"]["offline_battery"]["hard_gate_pass"] is True
    assert ARM_SOURCE_SLICES == ((0, 14), (14, 23), (23, 30))


def test_offline_falsification_battery_on_all_registered_exp015_models() -> None:
    from exp015.models.registry import (
        build_registered_model,
        get_model_spec,
        list_registered_models,
    )

    names = list_registered_models(force_reload=True)
    assert len(names) == 17, f"Expected all 17 registered Exp015 models (12 novel + 2 sync base + 3 ref), got {names}"
    batches = make_synthetic_falsification_batches(n_batches=1, batch_size=2, n_events=24, d_out=29, seed=2026)

    for name in names:
        spec = get_model_spec(name)
        model = build_registered_model(name, d_in=SENSOR_DIM, d_out=29, scale="2M")
        rep = run_offline_falsification_battery(model, batches, model_name=name, spec=spec, seed=2026)
        assert len(rep["interventions"]) == 10, f"{name}: missing interventions"
        assert rep["interventions"]["F08_future_leakage_probe"]["causal_pass"] is True, (
            f"{name}: failed F08 causal leakage probe: {rep['interventions']['F08_future_leakage_probe']}"
        )
        assert rep["interventions"]["F07_simultaneous_perm"]["invariant_pass"] is True, (
            f"{name}: failed F07 simultaneous-event permutation invariance: {rep['interventions']['F07_simultaneous_perm']}"
        )
        assert rep["hard_gate_pass"] is True, (
            f"{name}: failed Phase 4 hard gate: {rep['hard_disqualifiers']}"
        )


def test_runner_phase4_falsify_driver_end_to_end_and_checkpoint_loading(
    tmp_path: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import exp015.falsification as fals_mod
    import exp015.runner as runner_mod
    from exp015.models.registry import build_registered_model
    from exp015.runner import run_phase4_falsify_driver

    # Keep dry-run driver & checkpoint-loading unit test fast (<0.5s) even when MuJoCo is installed;
    # real closed-loop MuJoCo rollouts are tested in `test_closed_loop_mujoco_falsification_rollouts` below.
    monkeypatch.setattr(runner_mod, "_has_mujoco", lambda: False)
    monkeypatch.setattr(fals_mod, "_has_mujoco_installed", lambda: False)

    work_dir = tmp_path / "work"  # type: ignore[operator]
    ev_dir = tmp_path / "evidence"  # type: ignore[operator]
    work_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dry-run without trained checkpoints (fresh instantiation via runner signature)
    res_fresh = run_phase4_falsify_driver(
        repo_root=tmp_path,  # type: ignore[arg-type]
        work_dir=work_dir,
        ev_dir=ev_dir,
        drive_root=None,
        device=torch.device("cpu"),
        models_filter=["Sync-LatestAge-MLP"],
    )
    assert res_fresh["phase"] == "phase4_falsify"
    assert res_fresh["used_trained_checkpoints"] is False
    assert res_fresh["run_closed_loop"] is False
    assert "Sync-LatestAge-MLP" in res_fresh["models"]
    assert (ev_dir / "phase4_falsification_summary.json").exists()

    # 2. Trained checkpoint discovery & loading path (`checkpoints/phase2_confirm/.../ckpt_best.pt`)
    unit_dir = work_dir / "checkpoints" / "phase2_confirm" / "phase2_confirm__reach__Sync-LatestAge-MLP__2M__s101"
    unit_dir.mkdir(parents=True, exist_ok=True)
    trained_mod = build_registered_model("Sync-LatestAge-MLP", d_in=SENSOR_DIM, d_out=29, scale="2M")
    torch.save({"model": trained_mod.state_dict(), "epoch": 1, "global_step": 10}, unit_dir / "ckpt_best.pt")

    res_ckpt = run_phase4_falsify_driver(
        repo_root=tmp_path,  # type: ignore[arg-type]
        work_dir=work_dir,
        ev_dir=ev_dir,
        drive_root=None,
        device=torch.device("cpu"),
        models_filter=["Sync-LatestAge-MLP"],
    )
    assert res_ckpt["used_trained_checkpoints"] is True
    assert res_ckpt["n_trained_units_evaluated"] == 1
    assert "loaded_checkpoint" in res_ckpt["models"]["Sync-LatestAge-MLP"]["spec"]
    assert res_ckpt["models"]["Sync-LatestAge-MLP"]["offline_battery"]["hard_gate_pass"] is True


# ---------------------------------------------------------------------------
# Closed-Loop MuJoCo Perturbation Rollout Tests (Skipped cleanly if no mujoco)
# ---------------------------------------------------------------------------


def test_closed_loop_mujoco_falsification_rollouts() -> None:
    pytest.importorskip("mujoco")
    torch.manual_seed(7)
    model = _CompliantCausalAsyncModel(d_out=29, uses_geometric_prior=True)

    # Test extreme delay + 1.0s prolonged dual blackout (`F10c`), extreme multi-rate (`F09a`),
    # and online counterfactual wrapper (`F06_remove_geo_prior`) directly with n_episodes=1 for speed
    cond_f09a = next(c for c in PHASE4_STRESS_CONDITIONS if c.cond_id == "F09a_multirate_120_3_120")
    cond_f10c = next(c for c in PHASE4_STRESS_CONDITIONS if c.cond_id == "F10c_delay_400ms_plus_blackout_1000ms")

    res_09 = evaluate_closed_loop_falsification_condition(
        model, task="reach", condition=cond_f09a, n_episodes=1, split="test_sealed", seed=7
    )
    res_10 = evaluate_closed_loop_falsification_condition(
        model, task="reach", condition=cond_f10c, n_episodes=1, split="test_sealed", seed=7
    )
    wrapped_f06 = wrap_model_for_intervention(model, "F06_remove_geo_prior", seed=7)
    res_06 = evaluate_closed_loop_falsification_condition(
        wrapped_f06, task="reach", condition=PHASE4_STRESS_CONDITIONS[0], n_episodes=1, split="test_sealed", seed=7
    )
    assert res_09["has_nan_or_inf"] == 0.0
    assert res_10["has_nan_or_inf"] == 0.0
    assert res_06["has_nan_or_inf"] == 0.0
    assert 0.0 <= res_09["sr_corrected"] <= 1.0
    assert 0.0 <= res_10["sr_corrected"] <= 1.0

    # Test closed-loop stress battery hook on 1 episode (skipping 6 redundant CF rollouts in unit test)
    cl_rep = run_closed_loop_falsification_battery(
        model,
        tasks=("reach",),
        n_episodes=1,
        split="test_sealed",
        model_name="CompliantMock",
        spec={"uses_geometric_prior": True},
        seed=7,
        include_counterfactual_rollouts=False,
    )
    assert "F09a_multirate_120_3_120" in cl_rep["tasks"]["reach"]["stress_conditions"]
    assert "F10c_delay_400ms_plus_blackout_1000ms" in cl_rep["tasks"]["reach"]["stress_conditions"]
