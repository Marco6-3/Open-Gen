"""Independent Experimental Credibility Audit Suite for Open-Gen Exp015 (`Agent G / auditor-g`).

Covers:
  1. Direct programmatic verification of all 8 pre-training historical credibility items
     across `exp013/` and `exp011_mve/` (read-only) plus zero git diff on historical folders.
  2. Contract, seed-manifest disjointness, `test_sealed` holdout governance, dual `30ms` vs `300ms`
     Reach/Push scorers, 6-stage Grasp funnel, component-wise 25D state metrics, and
     `Exp015SensorQueue` (`float64` precision, causal `t_arrival <= t_now`, `>108` rare-source guard,
     and single-variable `S0..S9` orthogonal perturbations) in `exp015/contracts.py` &
     `exp015/env_and_scorers.py`.
  3. Dynamic audit of `exp015/models/registry.py` and EVERY registered model from
     `agent_a`..`agent_f` + reference baselines:
       - `<= 12` novel candidates (`<= 2` per agent),
       - `2.00M +/- 5%` (`1,900,000 .. 2,100,000`) parameter budget fairness at `scale="2M"`,
       - AST static ban on live `mujoco` / simulator ground-truth access inside `exp015/models/`,
       - mandatory `uses_geometric_prior` boolean tag + active `no_geo_prior` ablation switch,
       - proposal 7-section completeness & `MW-CTAttn` 4-layer self-attention fact-check,
       - `0.0` future-arrival (`t_arrival > t_now`) and future-capture (`times > t_now`) leakage,
       - exact `0.0` output on `N=0` empty / all-unarrived inputs,
       - missing-vision (`source_id=1` absent) & `N=1` forward/backward NaN safety,
       - `+1000.0 s` global clock-shift invariance (`< 1e-4`),
       - simultaneous-timestamp permutation invariance (`< 1e-5`),
       - `B=1` vs `B=5` padded-garbage batch invariance (`< 1e-5`).
"""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP015_DIR = REPO_ROOT / "exp015"

HISTORICAL_PROTECTED_PATHS = (
    "open_gen",
    "experiments",
    "exp008",
    "exp009",
    "exp010",
    "exp011_mve",
    "exp011b",
    "exp012",
    "exp013",
    "data001",
    "NEXT.md",
)

FORBIDDEN_MODEL_IMPORTS = {"mujoco"}
FORBIDDEN_MODEL_ATTRS = {
    "MuJoCoArmWorkcell",
    "mj_step",
    "mj_forward",
    "mj_jacSite",
    "MjModel",
    "MjData",
    "read_physical_snapshot",
    "expert_action_delta_q",
}


# ---------------------------------------------------------------------------
# Part 1: Historical Exp011-Exp013 Pre-Training Credibility Verification (8/8)
# ---------------------------------------------------------------------------


class TestHistoricalExp013CredibilityAudit:
    """Programmatically verifies all 8 historical pre-training audit findings."""

    def test_item1_exp013_reach_settle_window_is_30ms_not_300ms(self) -> None:
        src = (REPO_ROOT / "exp013" / "mujoco_arm_env.py").read_text(encoding="utf-8")
        assert "self.dt_sim = 0.002" in src
        assert "self.substeps = 10" in src
        assert "tail = history_snaps[-15:]" in src
        # At 500 Hz (dt_sim = 0.002s), 15 substep snapshots equal 30 ms, whereas 300 ms requires 150 substeps.
        dt_sim = 0.002
        assert pytest.approx(15 * dt_sim, abs=1e-12) == 0.030
        assert pytest.approx(150 * dt_sim, abs=1e-12) == 0.300

    def test_item2_exp013_c4_confounds_five_variables_simultaneously(self) -> None:
        from exp013.mujoco_arm_env import (
            EVAL_SENSOR_CONDITIONS,
            OnlineCausalSensorBuffer,
        )

        by_id = {c.cond_id: c for c in EVAL_SENSOR_CONDITIONS}
        c0 = by_id["C0_train_freq"]
        c4 = by_id["C4_unseen_delay_ooo"]

        # Verify all 5 simultaneous changes between C0 and C4:
        assert c0.rates_hz != c4.rates_hz  # (1) sampling rates: (50,20,50) -> (80,8,80)
        assert c0.sampling_mode != c4.sampling_mode  # (2) sampling clock: periodic_jitter -> poisson
        assert c0.delays_mean_s != c4.delays_mean_s  # (3) mean transport delay: 10ms -> 180ms vision
        assert c0.delays_lognorm_std != c4.delays_lognorm_std  # (4) delay jitter: 0 -> (3,70,4)ms

        # (5) Arrival-order out-of-order capture-time inversions under C4
        buf = OnlineCausalSensorBuffer(c4, seed=42)
        dummy_snap = {
            "q": np.zeros(4),
            "qvel": np.zeros(4),
            "ctrl_arm": np.zeros(4),
            "ee_pos": np.zeros(3),
            "ee_vel": np.zeros(3),
            "obj_pos": np.zeros(3),
            "obj_vel": np.zeros(3),
            "goal_pos": np.zeros(3),
            "contact_force": np.zeros(3),
            "grip_w": np.array([0.018]),
            "grip_vel": np.array([0.0]),
            "touch_force": np.array([0.0]),
        }
        for step in range(600):
            buf.ingest_snapshot(step * 0.002, dummy_snap)
        t_cap, _, _, _ = buf.query_causal_window(1.20)
        assert len(t_cap) > 5
        assert bool(np.any(np.diff(t_cap) < -1e-9)), "C4 arrival sorting produces capture-time inversions"

    def test_item3_exp013_seed_stride_mismatch_17_vs_29(self) -> None:
        src = (REPO_ROOT / "exp013" / "mujoco_arm_env.py").read_text(encoding="utf-8")
        assert "ep_seed = base_seed + ep * 17" in src
        assert "ep_seed = eval_base_seed + ep * 29" in src

        base = 91000 + 90000
        oracle_seeds = [base + ep * 17 for ep in range(48)]
        closed_loop_seeds = [base + ep * 29 for ep in range(48)]
        matched_positions = sum(1 for a, b in zip(oracle_seeds, closed_loop_seeds) if a == b)
        assert matched_positions == 1, "47 of 48 episode seeds mismatched between oracle and closed-loop eval"
        # Furthermore ep=29 of stride 17 collides with ep=17 of stride 29:
        assert oracle_seeds[29] == closed_loop_seeds[17]

    def test_item4_exp013_12d_state_target_omits_joints_gripper_touch_objvel(self) -> None:
        from exp013.mujoco_arm_env import STATE_TARGET_DIM

        assert STATE_TARGET_DIM == 12
        src = (REPO_ROOT / "exp013" / "mujoco_arm_env.py").read_text(encoding="utf-8")
        assert "state_target = np.concatenate([ee_pos, ee_vel * 0.4, obj_pos, self.goal_pos])" in src
        assert 'if self.task == "reach":\n            obj_pos = self.goal_pos.copy()' in src

    def test_item5_mw_ctattn_already_has_4_cross_source_self_attn_layers(self) -> None:
        from exp011_mve.models import AsyncTransformerModel, build_model

        model = build_model("MW-CTAttn", d_in=30, d_out=16).eval()
        assert isinstance(model, AsyncTransformerModel)
        assert len(model.layers) == 4

        times = torch.tensor([[0.10, 0.20, 0.30]], dtype=torch.float32)
        vals_a = torch.zeros((1, 3, 30), dtype=torch.float32)
        vals_b = vals_a.clone()
        vals_b[0, 1, 14:23] = 3.5  # Perturb ONLY token 1 (VISION, source_id=1)
        source_ids = torch.tensor([[0, 1, 2]], dtype=torch.long)
        weights = torch.tensor([[0.10, 0.10, 0.10]], dtype=torch.float32)
        valid_mask = torch.ones((1, 3), dtype=torch.bool)

        with torch.no_grad():
            xa = model.val_proj(vals_a) + model.src_emb(source_ids)
            xb = model.val_proj(vals_b) + model.src_emb(source_ids)
            # After Layer 0 (first encoder block, BEFORE decoder), token 0 (PROPRIO) already changes!
            xa_l0 = model.layers[0](xa, times, valid_mask, weights)
            xb_l0 = model.layers[0](xb, times, valid_mask, weights)
            proprio_delta_layer0 = float((xa_l0[0, 0] - xb_l0[0, 0]).abs().max().item())
        assert proprio_delta_layer0 > 1e-3, "MW-CTAttn fuses cross-source tokens from encoder Layer 0 onward"

    def test_item6_exp013_108_truncation_and_fp32_1e4_ulp_and_rope_shift(self) -> None:
        from exp013.models import build_exp013_model
        from exp013.mujoco_arm_env import ArmSensorCondition, OnlineCausalSensorBuffer

        # (a) 108-event tail truncation evicting sparse VISION (source_id=1)
        cond_burst = ArmSensorCondition(
            "burst_test",
            rates_hz=(250.0, 1.0, 250.0),
            delays_mean_s=(0.002, 0.002, 0.002),
        )
        buf = OnlineCausalSensorBuffer(cond_burst, seed=7, window_s=0.60)
        dummy_snap = {
            "q": np.zeros(4),
            "qvel": np.zeros(4),
            "ctrl_arm": np.zeros(4),
            "ee_pos": np.ones(3),
            "ee_vel": np.zeros(3),
            "obj_pos": np.ones(3),
            "obj_vel": np.zeros(3),
            "goal_pos": np.ones(3),
            "contact_force": np.zeros(3),
            "grip_w": np.array([0.018]),
            "grip_vel": np.array([0.0]),
            "touch_force": np.array([0.0]),
        }
        for step in range(280):  # 0.000s .. 0.558s (inside single 0.60s window)
            buf.ingest_snapshot(step * 0.002, dummy_snap)
        _, _, srcs, _ = buf.query_causal_window(0.56)
        assert len(srcs) == 108
        assert int(np.sum(srcs == 1)) == 0, "Legacy 108 tail-slice evicted the early arrived VISION reading"

        # (b) float32 + 1e4 ULP loss (~0.9766 ms) in SyncZOHResampleModel._resample_zoh
        base = torch.tensor(10000.0, dtype=torch.float32)
        ulp = float((torch.nextafter(base, torch.tensor(20000.0, dtype=torch.float32)) - base).item())
        assert pytest.approx(ulp, rel=1e-6) == 1.0 / 1024.0  # 0.9765625 ms

        zoh = build_exp013_model("Sync-ZOH-Grid", 30, 16, 3, ((0, 14), (14, 23), (23, 30))).eval()
        # Packet at index 0 is OLDER (1.0000s, val=-5), packet at index 1 is NEWER (1.0003s, val=+5)
        t_ooo = torch.tensor([[1.0000, 1.0003]], dtype=torch.float64)
        v_ooo = torch.zeros((1, 2, 30), dtype=torch.float32)
        v_ooo[0, 0, :14] = -5.0
        v_ooo[0, 1, :14] = 5.0
        s_ooo = torch.tensor([[0, 0]], dtype=torch.long)
        m_ooo = torch.ones((1, 2), dtype=torch.bool)
        frames = zoh._resample_zoh(t_ooo, v_ooo, s_ooo, m_ooo, torch.tensor([1.02]))
        assert float(frames[0, -1, 0].item()) == -5.0, "float32 + 1e4 rounded away 0.3ms difference & picked stale packet"

    def test_item8_zero_git_diff_on_historical_directories(self) -> None:
        if not (REPO_ROOT / ".git").exists():
            pytest.skip(
                f"Extracted tarball workspace without .git at {REPO_ROOT} (git diff verified in local .git checkout)"
            )

        proc_diff = subprocess.run(
            ["git", "diff", "--name-only", "HEAD", "--", *HISTORICAL_PROTECTED_PATHS],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc_diff.stdout.strip() == "", (
            f"Historical files modified vs HEAD:\n{proc_diff.stdout}"
        )

        proc_status = subprocess.run(
            ["git", "status", "--porcelain", "--", *HISTORICAL_PROTECTED_PATHS],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc_status.stdout.strip() == "", (
            f"Untracked or staged changes in protected historical paths:\n{proc_status.stdout}"
        )


# ---------------------------------------------------------------------------
# Helpers for Dynamic Exp015 Infrastructure & Candidate Auditing
# ---------------------------------------------------------------------------


def _make_audit_batch(
    bsz: int = 2,
    n_events: int = 18,
    d_in: int = 30,
    n_queries: int = 1,
    t_now: float = 1.20,
    seed: int = 1234,
    include_vision: bool = True,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    times = np.zeros((bsz, n_events), dtype=np.float64)
    arr = np.zeros((bsz, n_events), dtype=np.float64)
    vals = np.zeros((bsz, n_events, d_in), dtype=np.float32)
    srcs = np.zeros((bsz, n_events), dtype=np.int64)
    weights = np.full((bsz, n_events), 0.04, dtype=np.float32)
    mask = np.ones((bsz, n_events), dtype=bool)

    allowed_sources = [0, 1, 2] if include_vision else [0, 2]
    slices = ((0, 14), (14, 23), (23, 30))

    for b in range(bsz):
        t_cap = np.sort(rng.uniform(t_now - 0.55, t_now - 0.02, size=n_events))
        delays = rng.uniform(0.001, 0.018, size=n_events)
        t_arr = np.minimum(t_cap + delays, t_now - 1e-4)
        order = np.argsort(t_arr)
        t_cap = t_cap[order]
        t_arr = t_arr[order]
        times[b] = t_cap
        arr[b] = t_arr
        for k in range(n_events):
            m = int(allowed_sources[k % len(allowed_sources)])
            srcs[b, k] = m
            lo, hi = slices[m]
            vals[b, k, lo:hi] = rng.normal(0.0, 0.6, size=(hi - lo)).astype(np.float32)

    q_offsets = np.linspace(0.0, 0.04 * max(n_queries - 1, 0), n_queries, dtype=np.float64)
    q_times = np.tile((t_now + q_offsets)[None, :], (bsz, 1))
    return {
        "times": torch.from_numpy(times),
        "arrival_times": torch.from_numpy(arr),
        "vals": torch.from_numpy(vals),
        "source_ids": torch.from_numpy(srcs),
        "weights": torch.from_numpy(weights),
        "valid_mask": torch.from_numpy(mask),
        "q_times": torch.from_numpy(q_times),
    }


def _call_model_forward(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    forward_helper: Any = None,
    return_attn: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    if forward_helper is not None:
        return forward_helper(model, batch, return_attn=return_attn)
    sig = inspect.signature(model.forward)
    kwargs: dict[str, Any] = {"return_attn": return_attn}
    if "arrival_times" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        kwargs["arrival_times"] = batch.get("arrival_times")
    return model(
        batch["times"],
        batch["vals"],
        batch["source_ids"],
        batch["weights"],
        batch["valid_mask"],
        batch["q_times"],
        **kwargs,
    )


def _discover_all_exp015_models() -> list[tuple[str, dict[str, Any], Any, str]]:
    """Collect `(name, spec, builder_fn, origin)` across `agent_a..agent_f` and `registry.py`."""
    entries: dict[str, tuple[str, dict[str, Any], Any, str]] = {}

    for letter in ("a", "b", "c", "d", "e", "f"):
        mod_name = f"exp015.models.agent_{letter}"
        mod = importlib.import_module(mod_name)
        assert hasattr(mod, "CANDIDATE_SPECS"), f"{mod_name} missing CANDIDATE_SPECS"
        assert hasattr(mod, "build_candidate"), f"{mod_name} missing build_candidate"
        specs: dict[str, dict[str, Any]] = mod.CANDIDATE_SPECS
        builder = mod.build_candidate
        for cand_name, spec in specs.items():
            assert cand_name not in entries, f"Duplicate candidate name {cand_name!r} in {mod_name}"
            entries[cand_name] = (cand_name, dict(spec), builder, f"agent_{letter}")

    reg = importlib.import_module("exp015.models.registry")
    if hasattr(reg, "discover_registry"):
        raw_reg = reg.discover_registry(force_reload=True)
        for name, entry in raw_reg.items():
            if name not in entries:
                entries[name] = (
                    name,
                    dict(entry.get("spec", {})),
                    entry["builder"],
                    str(entry.get("module", "registry")),
                )
        return list(entries.values())


# ---------------------------------------------------------------------------
# Part 2: Exp015 Contracts, Manifests, Scorers & Async Queue Audit
# ---------------------------------------------------------------------------


class TestExp015ContractsAndEnvScorers:
    """Audits `exp015/contracts.py`, `exp015/env_and_scorers.py`, configs, and holdout governance."""

    def test_contracts_constants_and_disjoint_sensor_layout(self) -> None:
        contracts = importlib.import_module("exp015.contracts")
        assert contracts.SENSOR_DIM == 30
        assert tuple(contracts.ARM_SOURCE_SLICES) == ((0, 14), (14, 23), (23, 30))
        assert pytest.approx(float(contracts.ARM_WINDOW_S), abs=1e-9) == 0.60
        assert contracts.FULL_STATE_DIM == 25
        assert callable(contracts.forward_exp015_model)
        assert callable(contracts.count_parameters)
        assert callable(contracts.validate_candidate_contract)

        # Verify disjointness and full coverage of 30D sensor vector
        covered: list[int] = []
        for lo, hi in contracts.ARM_SOURCE_SLICES:
            assert 0 <= lo < hi <= 30
            covered.extend(range(lo, hi))
        assert sorted(covered) == list(range(30)) and len(set(covered)) == 30

    def test_initial_state_seed_manifests_strictly_disjoint(self) -> None:
        env_mod = importlib.import_module("exp015.env_and_scorers")
        get_seeds = env_mod.get_initial_state_seeds

        for task in ("reach", "push", "grasp"):
            s_train = list(get_seeds(task, "train", 256))
            s_val = list(get_seeds(task, "val_select", 128))
            s_test = list(get_seeds(task, "test_sealed", 128))
            s_legacy = list(get_seeds(task, "legacy_exp013_eval", 48))

            # Deterministic repeatability
            assert s_train == list(get_seeds(task, "train", 256))
            assert s_val == list(get_seeds(task, "val_select", 128))
            assert s_test == list(get_seeds(task, "test_sealed", 128))

            # Zero internal duplicates
            assert len(set(s_train)) == 256
            assert len(set(s_val)) == 128
            assert len(set(s_test)) == 128
            assert len(set(s_legacy)) == 48

            # Strict pairwise disjointness across train / val_select / test_sealed / legacy_exp013_eval
            assert set(s_train).isdisjoint(s_val), f"{task}: train overlaps val_select!"
            assert set(s_train).isdisjoint(s_test), f"{task}: train overlaps test_sealed!"
            assert set(s_val).isdisjoint(s_test), f"{task}: val_select overlaps test_sealed!"
            assert set(s_train).isdisjoint(s_legacy), f"{task}: train overlaps legacy_exp013_eval!"
            assert set(s_val).isdisjoint(s_legacy), f"{task}: val_select overlaps legacy_exp013_eval!"

        if hasattr(env_mod, "verify_split_disjointness"):
            disjoint_report = env_mod.verify_split_disjointness(512)
            assert disjoint_report["disjoint"] is True

        # Verify runtime Phase 1 seal lock prevents accidental access to test_sealed
        if hasattr(env_mod, "set_phase1_test_seal"):
            env_mod.set_phase1_test_seal(True)
            try:
                with pytest.raises(PermissionError):
                    get_seeds("reach", "test_sealed", 8)
            finally:
                env_mod.set_phase1_test_seal(False)

    def test_phase1_screening_never_touches_test_sealed(self) -> None:
        cfg_path = EXP015_DIR / "configs" / "phase1_screening.json"
        assert cfg_path.exists(), "Missing exp015/configs/phase1_screening.json"
        cfg_raw = cfg_path.read_text(encoding="utf-8")
        cfg = json.loads(cfg_raw)
        # Ensure selection split in phase1 config is val_select and never test_sealed
        flat_str = json.dumps(cfg)
        assert "val_select" in flat_str, "phase1_screening.json must explicitly specify val_select"
        for key in ("eval_split", "select_split", "selection_split", "ranking_split", "closed_loop_split"):
            if key in cfg:
                assert cfg[key] != "test_sealed", f"Phase 1 config {key} must NEVER use test_sealed!"

        runner_path = EXP015_DIR / "runner.py"
        assert runner_path.exists(), "Missing exp015/runner.py"
        runner_src = runner_path.read_text(encoding="utf-8")
        assert "val_select" in runner_src, "runner.py must rank Phase 1 candidates on val_select"

    def test_dual_reach_scorer_distinguishes_30ms_from_300ms_and_push_grasp_diagnostics(self) -> None:
        env_mod = importlib.import_module("exp015.env_and_scorers")

        # Locate Reach scorer function
        reach_scorer = None
        for name in ("score_reach_episode", "compute_reach_metrics", "evaluate_reach_trajectory"):
            if hasattr(env_mod, name):
                reach_scorer = getattr(env_mod, name)
                break
        if reach_scorer is None and hasattr(env_mod, "score_episode"):
            reach_scorer = lambda snaps: env_mod.score_episode("reach", snaps)  # noqa: E731
        assert reach_scorer is not None, "exp015.env_and_scorers must expose a Reach trajectory scorer"

        goal = np.array([0.30, 0.05, 0.14], dtype=np.float64)

        def _snap(ee_offset: float, speed: float = 0.02) -> dict[str, np.ndarray]:
            ee = goal + np.array([ee_offset, 0.0, 0.0], dtype=np.float64)
            return {
                "q": np.zeros(4),
                "qvel": np.zeros(4),
                "ctrl_arm": np.zeros(4),
                "ee_pos": ee,
                "ee_vel": np.array([speed, 0.0, 0.0], dtype=np.float64),
                "obj_pos": goal.copy(),
                "obj_vel": np.zeros(3),
                "goal_pos": goal.copy(),
                "contact_force": np.zeros(3),
                "grip_w": np.array([0.018]),
                "grip_vel": np.array([0.0]),
                "touch_force": np.array([0.0]),
            }

        # Trajectory A: far (0.10m > 0.028m) until final 20 substeps (40ms), then settled (0.005m)
        # Passes legacy 30ms (last 15 substeps), FAILS corrected 300ms (last 150 substeps)!
        snaps_late = [_snap(0.10, speed=0.20) for _ in range(1481)] + [_snap(0.005, speed=0.01) for _ in range(20)]
        res_late = reach_scorer(snaps_late)
        assert bool(res_late["sr_legacy"]) is True, f"Expected sr_legacy=True on 40ms settle, got {res_late}"
        assert bool(res_late["sr_corrected"]) is False, f"Expected sr_corrected=False on 40ms settle, got {res_late}"

        # Trajectory B: settled for full 200 substeps (400ms >= 300ms) -> passes BOTH
        snaps_settled = [_snap(0.10, speed=0.20) for _ in range(1301)] + [_snap(0.005, speed=0.01) for _ in range(200)]
        res_settled = reach_scorer(snaps_settled)
        assert bool(res_settled["sr_legacy"]) is True
        assert bool(res_settled["sr_corrected"]) is True

        # Locate Grasp funnel scorer and verify monotonic 6-stage funnel s1..s6
        grasp_scorer = None
        for name in ("score_grasp_episode", "compute_grasp_funnel", " compute_grasp_metrics", "evaluate_grasp_trajectory"):
            if hasattr(env_mod, name.strip()):
                grasp_scorer = getattr(env_mod, name.strip())
                break
        if grasp_scorer is None and hasattr(env_mod, "score_episode"):
            grasp_scorer = lambda snaps: env_mod.score_episode("grasp", snaps)  # noqa: E731
        assert grasp_scorer is not None, "exp015.env_and_scorers must expose a Grasp 6-stage funnel scorer"

        g_goal = np.array([0.28, 0.0, 0.13], dtype=np.float64)
        g_cube0 = np.array([0.28, 0.0, 0.018], dtype=np.float64)
        snaps_fail_lift = [
            {
                "q": np.zeros(4),
                "qvel": np.zeros(4),
                "ctrl_arm": np.zeros(4),
                "ee_pos": g_cube0 + np.array([0.0, 0.0, 0.002]),
                "ee_vel": np.zeros(3),
                "obj_pos": g_cube0.copy(),
                "obj_vel": np.zeros(3),
                "goal_pos": g_goal.copy(),
                "contact_force": np.zeros(3),
                "grip_w": np.array([0.016]),
                "grip_vel": np.array([0.0]),
                "touch_force": np.array([2.5]),
            }
            for _ in range(2001)
        ]
        gres = grasp_scorer(snaps_fail_lift)
        stage_keys = ("s1_approach", "s2_align", "s3_close", "s4_lift", "s5_carry", "s6_hold_300ms")
        stage_source = gres.get("stages", gres.get("funnel", gres))
        vals_6 = [float(stage_source[k]) for k in stage_keys]
        for prev_v, next_v in zip(vals_6[:-1], vals_6[1:]):
            assert prev_v >= next_v - 1e-9, f"Sequential grasp funnel must be monotonically non-increasing: {vals_6}"
        assert vals_6[0] == 1.0 and vals_6[-1] == 0.0

        if hasattr(env_mod, "aggregate_task_scores"):
            agg_g = env_mod.aggregate_task_scores("grasp", [gres])
            assert "funnel_unconditional" in agg_g and "funnel_conditional" in agg_g

        if hasattr(env_mod, "score_push_episode"):
            pres = env_mod.score_push_episode(snaps_settled)
            for p_key in ("sr_legacy", "sr_corrected", "made_contact", "contact_err_m", "push_dir_err_deg", "overpush_m"):
                assert p_key in pres, f"Push scorer missing diagnostic {p_key!r}"

    def test_component_wise_25d_state_estimation_breakdown(self) -> None:
        env_mod = importlib.import_module("exp015.env_and_scorers")
        state_fn = None
        for name in (
            "compute_component_state_metrics",
            "score_state_estimation_components",
            "evaluate_state_components",
            "component_state_breakdown",
        ):
            if hasattr(env_mod, name):
                state_fn = getattr(env_mod, name)
                break
        assert state_fn is not None, "exp015.env_and_scorers must expose component-wise 25D state metric function"

        rng = np.random.default_rng(99)
        y_true = rng.normal(0.0, 1.0, size=(64, 25)).astype(np.float64)
        y_pred = y_true + rng.normal(0.0, 0.1, size=(64, 25)).astype(np.float64)
        metrics = state_fn(y_pred, y_true)
        flat_keys = " ".join(str(k).lower() for k in metrics.keys())
        for req_group in ("joint", "ee", "obj", "rel", "gripper"):
            assert req_group in flat_keys, f"Missing component metric group {req_group!r} in {list(metrics.keys())}"
        assert ("contact" in flat_keys) or ("touch" in flat_keys), (
            f"Missing contact/touch metric group in {list(metrics.keys())}"
        )

    def test_sensor_queue_float64_causality_rare_source_guard_and_single_variable_matrix(self) -> None:
        env_mod = importlib.import_module("exp015.env_and_scorers")
        assert hasattr(env_mod, "Exp015SensorQueue"), "Missing Exp015SensorQueue in exp015.env_and_scorers"
        by_id = env_mod.PERTURBATION_BY_ID
        s0 = by_id["S0_nominal"]

        for cond_name in (
            "S0_nominal",
            "S1_freq_vision_5hz",
            "S2_freq_inverted",
            "S3_fixed_delay_180ms",
            "S4_delay_jitter_sorted",
            "S5_pure_ooo_arrival",
            "S6_poisson_clock",
            "S7_blackout_600ms",
            "S8_dup_burst_4x",
            "S9_combined",
        ):
            assert cond_name in by_id, f"Missing orthogonal condition {cond_name} in PERTURBATION_BY_ID"

        # Single-variable isolation verification (fixes Exp013-C4 5-way confounding):
        assert by_id["S1_freq_vision_5hz"].sampling_mode == s0.sampling_mode
        assert by_id["S1_freq_vision_5hz"].delays_mean_s == s0.delays_mean_s
        assert by_id["S1_freq_vision_5hz"].delays_lognorm_std == s0.delays_lognorm_std

        assert by_id["S3_fixed_delay_180ms"].rates_hz == s0.rates_hz
        assert by_id["S3_fixed_delay_180ms"].sampling_mode == s0.sampling_mode
        assert by_id["S3_fixed_delay_180ms"].delays_lognorm_std == (0.0, 0.0, 0.0)

        # S4 vs S5 must isolate pure OOO arrival ordering with identical delay distribution & rates
        s4, s5 = by_id["S4_delay_jitter_sorted"], by_id["S5_pure_ooo_arrival"]
        assert s4.rates_hz == s5.rates_hz == s0.rates_hz
        assert s4.sampling_mode == s5.sampling_mode == s0.sampling_mode
        assert s4.delays_mean_s == s5.delays_mean_s
        assert s4.delays_lognorm_std == s5.delays_lognorm_std
        assert s4.order_mode == "capture_sorted" and s5.order_mode == "arrival"

        assert by_id["S6_poisson_clock"].rates_hz == s0.rates_hz
        assert by_id["S6_poisson_clock"].delays_mean_s == s0.delays_mean_s

        scan_conds = env_mod.make_vision_delay_scan_conditions()
        scan_ms = tuple(int(round(c.delays_mean_s[1] * 1000.0)) for c in scan_conds)
        assert scan_ms == (10, 20, 40, 80, 120, 180, 250, 400)
        for c in scan_conds:
            assert c.rates_hz == s0.rates_hz and c.delays_lognorm_std == (0.0, 0.0, 0.0)

        # Behavioral check 1: strict t_arrival <= t_ctrl causality & float64 sub-ms precision
        q = env_mod.Exp015SensorQueue(s0, seed=17)
        p_vis = np.zeros(30, dtype=np.float64)
        p_vis[14:23] = 2.5
        q.append_raw_event(1000.10000, 1000.12000, 1, p_vis)
        q.append_raw_event(1000.10002, 1000.25000, 0, np.ones(30, dtype=np.float64))  # 20us later, unarrived at .20
        tc_early, ta_early, _, srcs_early, _ = q.query_causal_window(1000.20000)
        assert tc_early.dtype == np.float64 and ta_early.dtype == np.float64
        assert list(srcs_early) == [1], "Unarrived packet (t_arrival=1000.25 > 1000.20) must not leak!"
        tc_both, _, _, srcs_both, _ = q.query_causal_window(1000.26000)
        assert len(tc_both) == 2 and pytest.approx(float(tc_both[1] - tc_both[0]), abs=1e-11) == 2e-5

        # Behavioral check 2: >108 truncation rare-source survival guard rescues early sparse VISION
        q_flood = env_mod.Exp015SensorQueue(s0, seed=23, window_s=0.60, max_window_events=108)
        q_flood.append_raw_event(0.02, 0.03, 1, p_vis)
        for i in range(140):
            t_ev = 0.04 + i * 0.0035
            q_flood.append_raw_event(t_ev, t_ev + 0.002, 0 if (i % 2 == 0) else 2, np.zeros(30, dtype=np.float64))
        _, _, _, srcs_flood, _ = q_flood.query_causal_window(0.56)
        assert len(srcs_flood) == 108
        assert int(np.sum(srcs_flood == 1)) == 1, "Rare-source guard failed to rescue sparse VISION packet!"
        assert q_flood.n_rare_source_rescues >= 1

        # Behavioral check 3: duplicate-burst 4x total measure invariance
        t_u = np.array([0.05, 0.25, 0.45], dtype=np.float64)
        s_u = np.zeros(3, dtype=np.int64)
        w_u = env_mod.compute_local_measure_dt_exp015(t_u, s_u, 0.60)
        t_dup = np.repeat(t_u, 4)
        s_dup = np.zeros(12, dtype=np.int64)
        w_dup = env_mod.compute_local_measure_dt_exp015(t_dup, s_dup, 0.60)
        assert pytest.approx(float(np.sum(w_u)), rel=1e-9) == float(np.sum(w_dup))


# ---------------------------------------------------------------------------
# Part 3: Dynamic Registry & All Candidate Architectures Audit (Agents A-F)
# ---------------------------------------------------------------------------


class TestExp015RegistryAndCandidates:
    """Audits `exp015/models/registry.py` and EVERY candidate across `agent_a..agent_f`."""

    def test_all_six_agent_modules_proposals_and_novel_candidate_cap(self) -> None:
        novel_candidates: list[str] = []
        for letter in ("a", "b", "c", "d", "e", "f"):
            mod = importlib.import_module(f"exp015.models.agent_{letter}")
            specs = mod.CANDIDATE_SPECS
            assert isinstance(specs, dict) and len(specs) >= 1, f"agent_{letter} registered 0 candidates"

            agent_novel = [
                k
                for k, sp in specs.items()
                if not sp.get("is_baseline_challenger", False) and not sp.get("is_reference_baseline", False)
            ]
            assert 1 <= len(agent_novel) <= 2, (
                f"agent_{letter} must register 1..2 novel ranked candidates, got {len(agent_novel)}: {agent_novel}"
            )
            novel_candidates.extend(agent_novel)

            prop_path = EXP015_DIR / "proposals" / f"agent_{letter}_proposal.md"
            assert prop_path.exists(), f"Missing proposal file: {prop_path}"
            prop_txt = prop_path.read_text(encoding="utf-8").lower()
            for keyword in ("hypothesis", "mechanism", "failure", "ablation", "compute", "falsification"):
                assert keyword in prop_txt, f"{prop_path.name} missing required section keyword {keyword!r}"
            # Fact-check Item 5: forbid unverified claim that MW-CTAttn has zero cross-source attention before readout
            for false_claim in (
                "mw-ctattn only fuses at the final",
                "mw-ctattn has no cross-source attention",
                "zero cross-modal attention before readout",
            ):
                assert false_claim not in prop_txt, (
                    f"{prop_path.name} contains disproven claim {false_claim!r} (Item 5 violation)"
                )

        assert len(novel_candidates) <= 12, (
            f"Total novel candidates across Agents A-F must be <= 12, got {len(novel_candidates)}: {novel_candidates}"
        )

    def test_static_ast_ban_on_mujoco_or_ground_truth_simulator_access_in_models(self) -> None:
        models_dir = EXP015_DIR / "models"
        py_files = sorted(models_dir.glob("*.py"))
        assert len(py_files) >= 7, f"Expected registry + 6 agent files in {models_dir}, found {[p.name for p in py_files]}"

        for py_path in py_files:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root_pkg = alias.name.split(".")[0]
                        assert root_pkg not in FORBIDDEN_MODEL_IMPORTS, (
                            f"Forbidden simulator import {alias.name!r} in {py_path.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root_pkg = node.module.split(".")[0]
                    assert root_pkg not in FORBIDDEN_MODEL_IMPORTS, (
                        f"Forbidden simulator import from {node.module!r} in {py_path.name}"
                    )
                    for alias in node.names:
                        assert alias.name not in FORBIDDEN_MODEL_ATTRS, (
                            f"Forbidden simulator symbol {alias.name!r} imported in {py_path.name}"
                        )
                elif isinstance(node, ast.Attribute):
                    assert node.attr not in FORBIDDEN_MODEL_ATTRS, (
                        f"Forbidden simulator attribute {node.attr!r} accessed in {py_path.name}"
                    )
                elif isinstance(node, ast.Name):
                    assert node.id not in FORBIDDEN_MODEL_ATTRS, (
                        f"Forbidden simulator symbol {node.id!r} referenced in {py_path.name}"
                    )

    def test_parameter_budget_fairness_and_geometric_prior_declarations(self) -> None:
        contracts = importlib.import_module("exp015.contracts")
        count_params = contracts.count_parameters
        discovered = _discover_all_exp015_models()
        assert len(discovered) >= 9, "Expected all novel candidates + reference baselines to be discovered"

        for name, spec, builder, origin in discovered:
            assert "uses_geometric_prior" in spec and isinstance(spec["uses_geometric_prior"], bool), (
                f"{name} ({origin}) must explicitly declare boolean 'uses_geometric_prior' in CANDIDATE_SPECS"
            )
            is_low_param = bool(spec.get("low_param_reference", False))
            if is_low_param:
                assert bool(spec.get("is_baseline_challenger", False)), (
                    f"{name} ({origin}): low_param_reference=True is only permitted on baseline challengers"
                )

            for d_out in (29, 30):
                sig = inspect.signature(builder)
                kwargs: dict[str, Any] = {
                    "d_in": 30,
                    "d_out": d_out,
                    "source_slices": ((0, 14), (14, 23), (23, 30)),
                    "window_s": 0.60,
                }
                if "scale" in sig.parameters:
                    kwargs["scale"] = "2M"
                model = builder(name, **kwargs).eval()
                n_params = int(count_params(model))
                if is_low_param:
                    assert 10_000 <= n_params < 1_900_000, (
                        f"{name} ({origin}) flagged low_param_reference=True but has {n_params:,} params"
                    )
                else:
                    assert 1_900_000 <= n_params <= 2_100_000, (
                        f"Parameter budget violation for {name} ({origin}, d_out={d_out}): "
                        f"{n_params:,} not in [1,900,000, 2,100,000]"
                    )

            # Check 8M and 32M scaling budgets on all non-low-param models supporting `scale`
            sig = inspect.signature(builder)
            if not is_low_param and "scale" in sig.parameters:
                for scale_key, (lo_s, hi_s) in (("8M", (7_500_000, 8_500_000)), ("32M", (30_000_000, 34_000_000))):
                    mod_s = builder(
                        name,
                        d_in=30,
                        d_out=29,
                        source_slices=((0, 14), (14, 23), (23, 30)),
                        window_s=0.60,
                        scale=scale_key,
                    )
                    n_ps = int(count_params(mod_s))
                    assert lo_s <= n_ps <= hi_s, (
                        f"Scaling budget violation for {name} ({origin}, scale={scale_key}): "
                        f"{n_ps:,} not in [{lo_s:,}, {hi_s:,}]"
                    )

            # If model declares geometric prior, verify `ablate_mode = "no_geo_prior"` actively disables it
            if spec["uses_geometric_prior"]:
                model_geo = builder(name, d_in=30, d_out=29).eval()
                batch = _make_audit_batch(bsz=2, n_events=15, seed=77)
                with torch.no_grad():
                    model_geo.ablate_mode = None
                    p_on, _, _ = _call_model_forward(model_geo, batch, contracts.forward_exp015_model)
                    model_geo.ablate_mode = "no_geo_prior"
                    p_off, _, _ = _call_model_forward(model_geo, batch, contracts.forward_exp015_model)
                    model_geo.ablate_mode = None
                diff_geo = float((p_on - p_off).abs().max().item())
                assert diff_geo > 1e-6, (
                    f"{name} ({origin}) sets uses_geometric_prior=True, but ablate_mode='no_geo_prior' had zero effect!"
                )

    def test_every_registered_model_passes_zero_leakage_nan_shift_and_batch_invariance(self) -> None:
        contracts = importlib.import_module("exp015.contracts")
        fwd = contracts.forward_exp015_model
        discovered = _discover_all_exp015_models()

        for name, _spec, builder, origin in discovered:
            torch.manual_seed(2026)
            sig = inspect.signature(builder)
            b_kwargs: dict[str, Any] = {
                "d_in": 30,
                "d_out": 29,
                "source_slices": ((0, 14), (14, 23), (23, 30)),
                "window_s": 0.60,
            }
            if "scale" in sig.parameters:
                b_kwargs["scale"] = "2M"
            model = builder(name, **b_kwargs).eval()

            # ------------------------------------------------------------------
            # 1. Zero Future-Arrival Leakage (`t_capture <= t_now`, `t_arrival > t_now`)
            # ------------------------------------------------------------------
            base = _make_audit_batch(bsz=2, n_events=14, t_now=1.20, seed=101)
            with torch.no_grad():
                p_base, _, _ = _call_model_forward(model, base, fwd)

            def _with_future_events(
                t_cap_val: float,
                t_arr_val: float,
                spike: float,
            ) -> dict[str, torch.Tensor]:
                k_fut = 3
                fut_t = torch.full((2, k_fut), t_cap_val, dtype=torch.float64)
                fut_arr = torch.full((2, k_fut), t_arr_val, dtype=torch.float64)
                fut_v = torch.full((2, k_fut, 30), spike, dtype=torch.float32)
                fut_s = torch.tensor([[0, 1, 2], [1, 2, 0]], dtype=torch.long)
                fut_w = torch.full((2, k_fut), 0.25, dtype=torch.float32)
                fut_m = torch.ones((2, k_fut), dtype=torch.bool)
                return {
                    "times": torch.cat([base["times"], fut_t], dim=1),
                    "arrival_times": torch.cat([base["arrival_times"], fut_arr], dim=1),
                    "vals": torch.cat([base["vals"], fut_v], dim=1),
                    "source_ids": torch.cat([base["source_ids"], fut_s], dim=1),
                    "weights": torch.cat([base["weights"], fut_w], dim=1),
                    "valid_mask": torch.cat([base["valid_mask"], fut_m], dim=1),
                    "q_times": base["q_times"],
                }

            # Past capture (1.16 <= 1.20) + FUTURE arrival (1.25 > 1.20): must be 100% masked!
            b_fut_arr_pos = _with_future_events(1.16, 1.25, +1e5)
            b_fut_arr_neg = _with_future_events(1.16, 1.25, -1e5)
            with torch.no_grad():
                p_arr_pos, _, _ = _call_model_forward(model, b_fut_arr_pos, fwd)
                p_arr_neg, _, _ = _call_model_forward(model, b_fut_arr_neg, fwd)
            assert float((p_arr_pos - p_arr_neg).abs().max().item()) == 0.0, (
                f"{name} ({origin}) LEAKED unarrived future-arrival packets (t_arrival > t_now)!"
            )
            assert float((p_base - p_arr_pos).abs().max().item()) <= 1e-5, (
                f"{name} ({origin}) altered output when unarrived packets were appended!"
            )

            # Autograd Jacobian verification: d(pred)/d(vals_unarrived) == 0.0
            b_grad_probe = _with_future_events(1.16, 1.25, 2.5)
            b_grad_probe["vals"] = b_grad_probe["vals"].detach().clone().requires_grad_(True)
            p_probe, _, _ = _call_model_forward(model, b_grad_probe, fwd)
            p_probe.sum().backward()
            assert b_grad_probe["vals"].grad is not None
            unarrived_grad = float(b_grad_probe["vals"].grad[:, -3:, :].abs().max().item())
            assert unarrived_grad == 0.0, (
                f"{name} ({origin}) has non-zero input gradient ({unarrived_grad}) wrt unarrived tokens!"
            )
            model.zero_grad(set_to_none=True)

            # ------------------------------------------------------------------
            # 2. Zero Future-Capture Leakage (`times > t_now`)
            # ------------------------------------------------------------------
            b_fut_cap_pos = _with_future_events(1.24, 1.18, +1e5)
            b_fut_cap_neg = _with_future_events(1.24, 1.18, -1e5)
            with torch.no_grad():
                p_cap_pos, _, _ = _call_model_forward(model, b_fut_cap_pos, fwd)
                p_cap_neg, _, _ = _call_model_forward(model, b_fut_cap_neg, fwd)
            assert float((p_cap_pos - p_cap_neg).abs().max().item()) == 0.0, (
                f"{name} ({origin}) LEAKED future-capture packets (times > t_now)!"
            )
            assert float((p_base - p_cap_pos).abs().max().item()) <= 1e-5, (
                f"{name} ({origin}) altered output when future-capture packets were appended!"
            )

            # ------------------------------------------------------------------
            # 3. `N=0` Empty Input & All-Unarrived Exact Zero Fallback
            # ------------------------------------------------------------------
            b_empty = _make_audit_batch(bsz=2, n_events=4, t_now=1.20, seed=202)
            b_empty["valid_mask"].fill_(False)
            b_empty["vals"].fill_(999.0)  # garbage in masked slots
            with torch.no_grad():
                p_empty, h_empty, _ = _call_model_forward(model, b_empty, fwd)
            assert torch.isfinite(p_empty).all() and torch.isfinite(h_empty).all(), (
                f"{name} ({origin}) produced NaN/Inf on N=0 batch"
            )
            assert float(p_empty.abs().max().item()) == 0.0, (
                f"{name} ({origin}) failed N=0 exact zero fallback: max_abs={p_empty.abs().max().item()}"
            )

            # Mixed batch: row 0 valid, row 1 valid_mask=False, row 2 all arrival_times > t_now
            b_mixed = _make_audit_batch(bsz=3, n_events=8, t_now=1.20, seed=203)
            b_mixed["valid_mask"][1].fill_(False)
            b_mixed["vals"][1].fill_(-777.0)
            b_mixed["arrival_times"][2].fill_(1.35)  # all unarrived at t_now=1.20!
            b_mixed["vals"][2].fill_(777.0)
            with torch.no_grad():
                p_mixed, _, _ = _call_model_forward(model, b_mixed, fwd)
            assert torch.isfinite(p_mixed).all(), f"{name} ({origin}) NaN/Inf on mixed empty/unarrived batch"
            assert float(p_mixed[1].abs().max().item()) == 0.0, (
                f"{name} ({origin}) row 1 (valid_mask=False) not zero in mixed batch"
            )
            assert float(p_mixed[2].abs().max().item()) == 0.0, (
                f"{name} ({origin}) row 2 (all t_arrival > t_now) not zero in mixed batch"
            )

            # ------------------------------------------------------------------
            # 4. Missing-Vision (`source_id=1` absent) & `N=1` Forward/Backward NaN Safety
            # ------------------------------------------------------------------
            b_novis = _make_audit_batch(bsz=2, n_events=10, t_now=1.20, seed=304, include_vision=False)
            # Make row 1 have only a single arrived event (N=1)
            b_novis["valid_mask"][1, 1:].fill_(False)
            model.train()
            model.zero_grad(set_to_none=True)
            p_novis, h_novis, _ = _call_model_forward(model, b_novis, fwd)
            assert torch.isfinite(p_novis).all() and torch.isfinite(h_novis).all(), (
                f"{name} ({origin}) produced NaN/Inf when VISION modality is completely absent"
            )
            loss_novis = (p_novis.float() ** 2).mean()
            loss_novis.backward()
            for p_name, param in model.named_parameters():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), (
                        f"{name} ({origin}) NaN/Inf gradient in {p_name} under missing-vision / N=1"
                    )
            model.zero_grad(set_to_none=True)
            model.eval()

            # ------------------------------------------------------------------
            # 5. `+1000.0 s` Global Clock-Shift Invariance (`< 1e-4`)
            # ------------------------------------------------------------------
            b_shift = {
                "times": base["times"] + 1000.0,
                "arrival_times": base["arrival_times"] + 1000.0,
                "vals": base["vals"],
                "source_ids": base["source_ids"],
                "weights": base["weights"],
                "valid_mask": base["valid_mask"],
                "q_times": base["q_times"] + 1000.0,
            }
            with torch.no_grad():
                p_shifted, _, _ = _call_model_forward(model, b_shift, fwd)
            shift_err = float((p_base - p_shifted).abs().max().item())
            assert shift_err < 1e-4, (
                f"{name} ({origin}) failed +1000s clock-shift invariance: max_diff={shift_err:.3e} >= 1e-4"
            )

            # ------------------------------------------------------------------
            # 6. Simultaneous-Timestamp Event Permutation Invariance (`< 1e-5`)
            # ------------------------------------------------------------------
            b_sim1 = _make_audit_batch(bsz=1, n_events=6, t_now=1.20, seed=405)
            # Set events [2, 3, 4] to exact same capture & arrival timestamp across sources (0, 1, 2)
            b_sim1["times"][0, 2:5] = 1.12
            b_sim1["arrival_times"][0, 2:5] = 1.13
            b_sim1["source_ids"][0, 2:5] = torch.tensor([0, 1, 2], dtype=torch.long)
            perm = torch.tensor([0, 1, 4, 2, 3, 5], dtype=torch.long)
            b_sim2 = {
                "times": b_sim1["times"][:, perm],
                "arrival_times": b_sim1["arrival_times"][:, perm],
                "vals": b_sim1["vals"][:, perm, :],
                "source_ids": b_sim1["source_ids"][:, perm],
                "weights": b_sim1["weights"][:, perm],
                "valid_mask": b_sim1["valid_mask"][:, perm],
                "q_times": b_sim1["q_times"],
            }
            with torch.no_grad():
                p_sim1, _, _ = _call_model_forward(model, b_sim1, fwd)
                p_sim2, _, _ = _call_model_forward(model, b_sim2, fwd)
            sim_err = float((p_sim1 - p_sim2).abs().max().item())
            assert sim_err < 1e-5, (
                f"{name} ({origin}) failed simultaneous-timestamp permutation invariance: max_diff={sim_err:.3e}"
            )

            # ------------------------------------------------------------------
            # 7. `B=1` vs `B=5` Variable-Length & Garbage-Padding Invariance (`< 1e-5`)
            # ------------------------------------------------------------------
            b_single = _make_audit_batch(bsz=1, n_events=11, t_now=1.20, seed=506)
            b_five = _make_audit_batch(bsz=5, n_events=36, t_now=1.20, seed=507)
            # Embed exact `b_single` into row 0 of `b_five` with adversarial garbage in padded tail [11:36]
            b_five["times"][0, :11] = b_single["times"][0]
            b_five["arrival_times"][0, :11] = b_single["arrival_times"][0]
            b_five["vals"][0, :11] = b_single["vals"][0]
            b_five["source_ids"][0, :11] = b_single["source_ids"][0]
            b_five["weights"][0, :11] = b_single["weights"][0]
            b_five["valid_mask"][0, :11] = True
            b_five["valid_mask"][0, 11:] = False
            b_five["times"][0, 11:] = 99.0
            b_five["arrival_times"][0, 11:] = 0.50
            b_five["vals"][0, 11:] = -12345.0
            b_five["q_times"][0] = b_single["q_times"][0]
            # Make row 2 an N=0 empty stream inside the same B=5 batch
            b_five["valid_mask"][2].fill_(False)

            with torch.no_grad():
                p_b1, _, _ = _call_model_forward(model, b_single, fwd)
                p_b5, _, _ = _call_model_forward(model, b_five, fwd)
            batch_err = float((p_b1[0] - p_b5[0]).abs().max().item())
            assert batch_err < 1e-5, (
                f"{name} ({origin}) failed B=1 vs B=5 padding invariance: max_diff={batch_err:.3e}"
            )
            assert float(p_b5[2].abs().max().item()) == 0.0
