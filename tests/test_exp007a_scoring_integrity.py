"""exp_007A scoring integrity regression tests (positive & negative cases).

Covers the REAL reporting evaluation entrypoints:
- opengen_lab.task03_experiences.evaluate_second_task_family_continuous_target
- opengen_lab.task02_trajectories._eval_pick_place_combos
- opengen_lab.task05_unified.evaluate_two_prompt_composition_and_memory
- opengen_lab.task04_contact.evaluate_wipe_trial
"""

from __future__ import annotations

import math
import random
from types import SimpleNamespace
from unittest.mock import patch

import torch

import opengen_lab.gen_core as core
import opengen_lab.task02_trajectories as traj
import opengen_lab.task03_experiences as exp
import opengen_lab.task04_contact as wipe
import opengen_lab.task05_unified as uni


# ---------------------------------------------------------------------------
# 1. Continuous target (exp_004) — counter-demo pairs & geometry rules
# ---------------------------------------------------------------------------


def _demo_reading_dx_fn(pack: dict[str, torch.Tensor], has_demo: bool = True) -> float:
    _ = has_demo
    p = pack["proprio_seq"]
    # Demo feedback tick is at index 2 (pair 0: [arr0, arr1, fbk0, fbk1]); current arr is [4, 5]
    fbk = p[2:4]
    dist_to_ee = (fbk[:, 6] - fbk[:, 22]).pow(2) + (fbk[:, 7] - fbk[:, 23]).pow(2)
    target_feat = fbk[dist_to_ee.argmin(), :6]
    cur = p[4:6]
    match_err = (cur[:, :6] - target_feat).pow(2).sum(dim=-1)
    return float(cur[match_err.argmin(), 6])


def _demo_reading_xy_fn(pack: dict[str, torch.Tensor], has_demo: bool = True) -> tuple[float, float]:
    _ = has_demo
    p = pack["proprio_seq"]
    fbk = p[2:4]
    dist_to_ee = (fbk[:, 6] - fbk[:, 22]).pow(2) + (fbk[:, 7] - fbk[:, 23]).pow(2)
    target_feat = fbk[dist_to_ee.argmin(), :6]
    cur = p[4:6]
    match_err = (cur[:, :6] - target_feat).pow(2).sum(dim=-1)
    tgt = cur[match_err.argmin()]
    return (float(tgt[6] - tgt[22]), float(tgt[7] - tgt[23]))


def test_007a_continuous_target_counter_demo_pairs() -> None:
    holdout = exp._sample_visual_archetypes(64, seed=7001)[-16:]
    rules = {
        "farther_x": lambda pk, has_demo=True: float(
            pk["proprio_seq"][-4:-2, 6][pk["proprio_seq"][-4:-2, 6].abs().argmax()]
        ),
        "nearer_x": lambda pk, has_demo=True: float(
            pk["proprio_seq"][-4:-2, 6][pk["proprio_seq"][-4:-2, 6].abs().argmin()]
        ),
        "always_left": lambda _pk, has_demo=True: -0.2,
        "always_right": lambda _pk, has_demo=True: 0.2,
    }
    for seed in (66001, 66002, 66003, 66101, 66102, 66103):
        for name, rule_fn in rules.items():
            m = exp.evaluate_second_task_family_continuous_target(
                rule_fn, holdout, seed=seed, n_trials=48, use_discontinuous_time_jump=False
            )
            assert round(48 * m["swapped_continuous_arc_follow_rate"]) == 24, (name, seed, m)
            assert m["first_step_direction_rate"] == 0.5, (name, seed, m)
            assert m["counter_demo_pair_switch_rate"] == 0.0, (name, seed, m)

        m_ref = exp.evaluate_second_task_family_continuous_target(
            _demo_reading_dx_fn,
            holdout,
            seed=seed,
            n_trials=48,
            use_discontinuous_time_jump=False,
            predict_xy_fn=_demo_reading_xy_fn,
        )
        assert round(48 * m_ref["swapped_continuous_arc_follow_rate"]) == 48, (seed, m_ref)
        assert m_ref["first_step_direction_rate"] == 1.0, (seed, m_ref)
        assert m_ref["counter_demo_pair_switch_rate"] == 1.0, (seed, m_ref)
        assert m_ref["full_trajectory_reach_rate"] == 1.0, (seed, m_ref)


# ---------------------------------------------------------------------------
# 2. Pick-and-place (_eval_pick_place_combos AND task05 two-prompt chaining)
# ---------------------------------------------------------------------------


def _pp_predict_factory(mode: str):
    """Build synthetic policies targeting the real _eval_pick_place_combos & _run_pp_stage."""

    def _predict(_model, batch, **_kwargs):
        tokens = batch.proprio_features[0]
        gr_now = float(tokens[-1, 14])
        cur_ee_x, cur_ee_y = float(tokens[-1, 22]), float(tokens[-1, 23])
        refs = tokens[2:4] if gr_now > 0.5 else tokens[:2]
        # In wrong_obj mode pick the NON-matching distractor object first
        if mode == "wrong_obj" and gr_now < 0.5:
            ref_feat = refs[refs[:, 11].argmax(), :6]
            current = tokens[-2:]
            selected = current[(current[:, :6] - ref_feat).square().sum(1).argmax()]
        else:
            ref_feat = refs[refs[:, 11].argmax(), :6]
            current = tokens[-2:]
            selected = current[(current[:, :6] - ref_feat).square().sum(1).argmin()]

        dx_raw, dy_raw = float(selected[8]) / 4.0, float(selected[9]) / 4.0
        dist = math.hypot(dx_raw, dy_raw)
        result = torch.zeros_like(batch.action_targets)

        if mode == "always_closed":
            dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
            result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
            result[0, -1, 0, 3] = 1.0
        elif mode == "wrong_obj":
            dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
            result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
            result[0, -1, 0, 3] = 1.0 if gr_now < 0.5 else (0.0 if dist <= 0.045 else 1.0)
        elif mode == "early_drop":
            if gr_now < 0.5:
                dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                result[0, -1, 0, 3] = 1.0
            else:
                # Drop halfway toward target pad (outside 0.070m pad radius)
                dx, dy = traj._clamp_pp_step(dx_raw * 0.4, dy_raw * 0.4)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                result[0, -1, 0, 3] = 0.0
        elif mode == "regrasp_after_release":
            # Re-grasp immediately during dwell after placing on target pad
            if gr_now < 0.5:
                dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                result[0, -1, 0, 3] = 1.0
            else:
                dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                result[0, -1, 0, 3] = 0.0 if dist <= 0.045 else 1.0
        elif mode == "valid":
            # Proper demo-reading grasp -> carry -> release in target -> stay open & dwell
            if gr_now < 0.5:
                # Check if target object is already on target pad (post-release dwell)
                # Note: in curr_2tok when gr_now < 0.5, tokens are objects; check distance to demo's object pos vs pad
                if math.hypot(cur_ee_x, cur_ee_y) > 0.25 and dist <= 0.045:
                    result[0, -1, 0, 3] = 0.0
                else:
                    dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                    result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                    result[0, -1, 0, 3] = 1.0
            else:
                dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                result[0, -1, 0, 3] = 0.0 if dist <= 0.045 else 1.0
        else:
            raise ValueError(mode)
        return result, None

    return _predict


def test_007a_pick_place_combos_and_two_prompt_share_strict_scoring() -> None:
    dummy = SimpleNamespace(
        cfg=core.make_lab_gen_config("medium", horizon=4), eval=lambda: None
    )
    for seed in (77111, 77222):
        for bad_mode in ("always_closed", "wrong_obj", "early_drop", "regrasp_after_release"):
            with patch.object(traj, "predict_opengen_chunks", _pp_predict_factory(bad_mode)):
                rate = traj._eval_pick_place_combos(
                    dummy,
                    sorted(traj.HELD_OUT_PP_COMBOS),
                    random.Random(seed),
                    episodes_per_combo=8,
                    mask_demo=False,
                )
            assert round(32 * rate) == 0, (bad_mode, seed, rate)

        # Stateful valid policy knows whether it already released in the episode
        state = {"released": False}

        def _valid_predict(_model, batch, **_kwargs):
            tokens = batch.proprio_features[0]
            gr_now = float(tokens[-1, 14])
            # Detect new episode start (ee reset near start or obj far from ee when gr_now==0)
            refs = tokens[2:4] if gr_now > 0.5 else tokens[:2]
            ref_feat = refs[refs[:, 11].argmax(), :6]
            current = tokens[-2:]
            selected = current[(current[:, :6] - ref_feat).square().sum(1).argmin()]
            dx_raw, dy_raw = float(selected[8]) / 4.0, float(selected[9]) / 4.0
            dist = math.hypot(dx_raw, dy_raw)
            result = torch.zeros_like(batch.action_targets)
            if gr_now < 0.5 and state["released"] and dist <= 0.045:
                result[0, -1, 0, 3] = 0.0
                return result, None
            if gr_now < 0.5:
                state["released"] = False
                dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                result[0, -1, 0, 3] = 1.0
            else:
                dx, dy = traj._clamp_pp_step(dx_raw, dy_raw)
                result[0, -1, 0, :2] = torch.tensor([4.0 * dx, 4.0 * dy])
                if dist <= 0.045:
                    result[0, -1, 0, 3] = 0.0
                    state["released"] = True
                else:
                    result[0, -1, 0, 3] = 1.0
            return result, None

        with patch.object(traj, "predict_opengen_chunks", _valid_predict):
            rate_ok = traj._eval_pick_place_combos(
                dummy,
                sorted(traj.HELD_OUT_PP_COMBOS),
                random.Random(seed),
                episodes_per_combo=8,
                mask_demo=False,
            )
        assert round(32 * rate_ok) == 32, (seed, rate_ok)

    # Also verify task05_unified two-prompt chaining uses the exact same strict rule
    model = core.build_lab_gen_model(core.make_lab_gen_config("tiny", horizon=4))
    with (
        patch.object(traj, "predict_opengen_chunks", _pp_predict_factory("always_closed")),
        patch.object(uni, "predict_opengen_chunks", _pp_predict_factory("always_closed")),
    ):
        res_bad = uni.evaluate_two_prompt_composition_and_memory(model, seed=80808)
    assert res_bad["two_prompt_chaining"]["stage1_completion_rate"] == 0.0, res_bad
    assert res_bad["two_prompt_chaining"]["full_two_step_chain_success_rate"] == 0.0, res_bad


# ---------------------------------------------------------------------------
# 3. Soft-pad wiping (evaluate_wipe_trial) — jump / miss / overshoot / spike
# ---------------------------------------------------------------------------


def _run_cond1_wipe(controller_factory, seed: int = 314159) -> list[dict]:
    rng = random.Random(seed)
    results = []
    for _ in range(16):
        for profile in (wipe.force_profile_demo_a, wipe.force_profile_demo_b):
            d_obs, d_act, d_pairs = wipe.record_clean_demonstration(profile, 450.0, rng)
            surface = wipe.WipeSurfaceSpec(stiffness_k=650.0, z_nominal=0.002)
            ctrl = controller_factory(d_obs, d_act, d_pairs, surface, profile)
            results.append(wipe.evaluate_wipe_trial(ctrl, profile, surface, rng))
    return results


def test_007a_wipe_rejects_jump_skip_overshoot_spike_and_passes_valid() -> None:
    def _jump(_do, _da, _dp, _surf, _prof):
        return lambda tick, _x, _y, _z, _f: (
            1.01 * wipe.PAD_LEN if tick == 0 else 0.0,
            0.0,
            0.0,
            0.0,
        )

    def _skip_middle(_do, _da, _dp, _surf, _prof):
        def _c(tick: int, ee_x: float, _y: float, ee_z: float, f_meas: float):
            if tick in (4, 5, 6):
                # Lift off above surface across middle segment and rush forward
                return (wipe.PAD_LEN / 12.0 * 1.4, 0.0, 0.04, 0.0)
            s_now = (ee_x - wipe.PAD_X0) / wipe.PAD_LEN
            dx = wipe.PAD_LEN / 12.0
            return (dx, 0.0, -(5.0 - f_meas) / 1000.0 if s_now < 0.98 else 0.0, 0.0)

        return _c

    def _overshoot(_do, _da, d_pairs, _surf, _prof):
        def _c(_tick: int, ee_x: float, _y: float, _z: float, f_meas: float):
            s_hat = min(1.0, max(0.0, (ee_x - wipe.PAD_X0) / wipe.PAD_LEN))
            f_ref = wipe._interp_demo_force(d_pairs, min(1.0, s_hat + 1.0 / 12.0))
            dz = -(f_ref - f_meas) / 650.0
            # Overshoot past PAD_X1 to s_end ~= 1.12
            return (1.12 * wipe.PAD_LEN / 12.0, 0.0, dz, 0.0)

        return _c

    def _spike(_do, _da, d_pairs, _surf, _prof):
        def _c(tick: int, ee_x: float, _y: float, _z: float, f_meas: float):
            s_hat = min(1.0, max(0.0, (ee_x - wipe.PAD_X0) / wipe.PAD_LEN))
            f_ref = wipe._interp_demo_force(d_pairs, min(1.0, s_hat + 1.0 / 12.0))
            dz = -0.025 if tick == 3 else (0.025 if tick == 4 else -(f_ref - f_meas) / 650.0)
            return (wipe.PAD_LEN / 12.0, 0.0, dz, 0.0)

        return _c

    def _valid_pi(_do, _da, d_pairs, _surf, _prof):
        int_err = [0.0]

        def _c(_tick: int, ee_x: float, _y: float, _z: float, f_meas: float):
            s_hat = min(1.0, max(0.0, (ee_x - wipe.PAD_X0) / wipe.PAD_LEN))
            f_ref = wipe._interp_demo_force(d_pairs, min(1.0, s_hat + 1.0 / 12.0))
            err = f_ref - f_meas
            int_err[0] = max(-18.0, min(18.0, int_err[0] + err))
            dz = -(0.0011 * err + 0.00025 * int_err[0])
            return (wipe.PAD_LEN / 12.0, 0.0, dz, 0.0)

        return _c

    for seed in (314159, 314260):
        assert sum(int(r["success"]) for r in _run_cond1_wipe(_jump, seed)) == 0
        assert sum(int(r["success"]) for r in _run_cond1_wipe(_skip_middle, seed)) == 0
        assert sum(int(r["success"]) for r in _run_cond1_wipe(_overshoot, seed)) == 0
        assert sum(int(r["success"]) for r in _run_cond1_wipe(_spike, seed)) == 0
        valid_res = _run_cond1_wipe(_valid_pi, seed)
        assert sum(int(r["success"]) for r in valid_res) == 32, (seed, valid_res[0])
        assert all(r["unobserved_bins"] == 0 for r in valid_res)
        assert all(r["contact_bin_coverage"] >= 0.875 for r in valid_res)
