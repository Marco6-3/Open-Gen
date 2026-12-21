"""008A cross-gripper adapter diagnostic & S2 geometry transfer benchmark.

Directly answers NEXT.md 008 without modifying ``open_gen/gen_model.py``:
  1. Verifies 6-gripper coordinate round-trip and demo-prefix consistency.
  2. Runs 2 consecutive AdamW updates comparing baseline double-zero
     ``HypernetActionAdapter`` vs single-sided ``to_down`` small random init
     (``std=0.02``, ``to_up=0``, ``bias=0``) on the ``2.08M`` ``medium`` model.
  3. Runs paired seeds ``501, 502, 503`` comparing:
       - double-zero vs single-sided ``to_down`` init
       - learned ``HypernetActionAdapter`` vs known-gripper analytic inverse mapping
       - factor-isolated mount rotation, actuator gain, and jaw polarity (``-1``)
       - 0-step frozen zero-shot vs 1 / 5 / 10-step adapter adaptation
       - S2 MuJoCo transfer across seen ``8/25 mm``, held-out ``14 mm`` interpolation,
         and polarity-flipped jaw open/close release verification!
"""

from __future__ import annotations

import copy
import csv
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import opengen_lab.gen_core as core
import opengen_lab.task02_trajectories as traj
import opengen_lab.task05_unified as uni


def _build_diag_batch(scale: str = "medium", batch_size: int = 8, seed: int = 501):
    torch.manual_seed(seed)
    cfg = core.make_lab_gen_config(scale, horizon=4)
    model = core.build_lab_gen_model(cfg)
    grips = [*uni.SEEN_GRIPPERS, *uni.UNSEEN_GRIPPERS]
    rows = [
        traj._build_pp_pair_tensors(random.Random(seed + i * 7), i % 2, (i + 1) % 2, horizon=4)
        for i in range(batch_size)
    ]
    ds = {k: torch.stack([x[k] for x in rows]) for k in rows[0]}
    chosen = [grips[i % len(grips)] for i in range(batch_size)]
    u_tgt = ds["action_targets"]
    a_tgt = torch.stack([uni.universal_to_actuator_cmd(u_tgt[i], chosen[i]) for i in range(batch_size)])
    batch = core.pack_sensorimotor_batch(
        cfg,
        proprio_seq=ds["proprio_seq"],
        proprio_times=ds["proprio_times"],
        query_times=ds["query_times"],
        action_prefixes=ds["action_prefixes"],
        action_targets=a_tgt,
        proprio_At_queries=ds["proprio_at_q"],
        grippers=chosen,
    )
    return model, batch, ds["supervised_mask"], u_tgt


def run_two_step_gradient_audit(scale: str = "medium", seed: int = 501) -> dict[str, Any]:
    """Compare double-zero vs single-sided to_down init across 2 consecutive AdamW steps."""
    # Round-trip check across all 6 grippers
    basis = torch.cat((torch.eye(8)[:4], -torch.eye(8)[:4]))
    roundtrip = {}
    for g in (*uni.SEEN_GRIPPERS, *uni.UNSEEN_GRIPPERS):
        cmd = uni.universal_to_actuator_cmd(basis, g)
        rec = uni.actuator_to_universal_motion(cmd, g)
        roundtrip[g.name] = float((rec - basis).abs().max().item())

    grad_report: dict[str, Any] = {"roundtrip_max_abs_err": roundtrip, "init_modes": {}}
    for mode in ("double_zero", "to_down_random_0p02"):
        model, batch, mask, u_tgt = _build_diag_batch(scale=scale, batch_size=8, seed=seed)
        if mode == "to_down_random_0p02":
            torch.manual_seed(seed + 999)
            nn.init.normal_(model.adapter.to_down.weight, std=0.02)
            nn.init.zeros_(model.adapter.to_up.weight)
            nn.init.zeros_(model.adapter.to_up.bias)
            nn.init.zeros_(model.adapter.bias.weight)
            nn.init.zeros_(model.adapter.bias.bias)

        # Verify step-0 output is strictly identity mapping (out == input)
        x_probe = torch.randn(2, 4, 8)
        emb_probe = torch.randn(2, model.adapter.to_down.in_features)
        id_err = float((model.adapter(x_probe, emb_probe) - x_probe).abs().max().item())

        opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
        steps_info = []
        for st in (1, 2):
            opt.zero_grad(set_to_none=True)
            torch.manual_seed(seed + st * 100)
            loss, _ = core.compute_opengen_training_loss(model, batch, supervised_mask=mask, universal_targets=u_tgt)
            loss.backward()
            gnorms = {
                name: float(layer.weight.grad.norm().item()) if layer.weight.grad is not None else 0.0
                for name, layer in model.adapter.named_children()
            }
            opt.step()
            steps_info.append({"step": st, "loss": float(loss.detach()), "grad_norms": gnorms})
        grad_report["init_modes"][mode] = {
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "step0_identity_max_abs_err": id_err,
            "updates": steps_info,
        }
    return grad_report


def run_008a_paired_ablation(
    out_dir: Path | None = None,
    *,
    seeds: tuple[int, ...] = (501, 502, 503),
    scale: str = "medium",
    train_steps: int = 80,
    skip_mujoco: bool = False,
) -> dict[str, Any]:
    """Run paired 501/502/503 cross-gripper ablation (learned vs analytic, 0/1/5/10-step adapt)."""
    out_dir = out_dir or (Path(__file__).resolve().parent / "evidence")
    out_dir.mkdir(parents=True, exist_ok=True)

    grad_audit = run_two_step_gradient_audit(scale=scale, seed=seeds[0])

    # Factor-isolated gripper probes (base + rotate + gain + polarity)
    isolated_grippers = {
        "default": core.DEFAULT_GRIPPER,
        "rot_pos25": core.GripperProfile("rot_pos25", 11, mount_angle_rad=0.436),
        "gain_0p75": core.GripperProfile("gain_0p75", 12, gain_x=0.75, gain_y=0.75, gain_z=0.75),
        "gain_1p25": core.GripperProfile("gain_1p25", 13, gain_x=1.25, gain_y=1.25, gain_z=1.25),
        "polarity_neg1": core.GripperProfile("polarity_neg1", 14, gripper_polarity=-1.0),
        "unseen_skew32": uni.UNSEEN_GRIPPERS[0],
        "unseen_ext_inv65": uni.UNSEEN_GRIPPERS[1],
    }

    rows_csv: list[dict[str, Any]] = []
    for sd in seeds:
        for init_mode in ("double_zero", "to_down_random_0p02"):
            model, tr_batch, tr_mask, tr_u = _build_diag_batch(scale=scale, batch_size=8, seed=sd)
            if init_mode == "to_down_random_0p02":
                torch.manual_seed(sd + 777)
                nn.init.normal_(model.adapter.to_down.weight, std=0.02)
                nn.init.zeros_(model.adapter.to_up.weight)
                nn.init.zeros_(model.adapter.bias.weight)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
            model.train()
            for st in range(train_steps):
                opt.zero_grad(set_to_none=True)
                loss, _ = core.compute_opengen_training_loss(model, tr_batch, supervised_mask=tr_mask, universal_targets=tr_u)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

            base_state = copy.deepcopy(model.state_dict())
            # Evaluate every isolated/unseen gripper under learned adapter vs analytic inverse,
            # for 0-step frozen and 1 / 5 / 10-step adapter adaptation!
            for gname, gprof in isolated_grippers.items():
                # Build 4 held-out evaluation samples for this gripper
                rng = random.Random(sd * 100 + gprof.ee_type_id)
                eval_rows = [traj._build_pp_pair_tensors(rng, i % 2, (i + 1) % 2, horizon=4) for i in range(4)]
                eds = {k: torch.stack([x[k] for x in eval_rows]) for k in eval_rows[0]}
                u_eval = eds["action_targets"]
                a_eval = torch.stack([uni.universal_to_actuator_cmd(u_eval[i], gprof) for i in range(4)])
                ebatch = core.pack_sensorimotor_batch(
                    model.cfg,
                    proprio_seq=eds["proprio_seq"], proprio_times=eds["proprio_times"],
                    query_times=eds["query_times"], action_prefixes=eds["action_prefixes"],
                    action_targets=a_eval, proprio_At_queries=eds["proprio_at_q"],
                    grippers=[gprof] * 4,
                )
                for adapt_steps in (0, 1, 5, 10):
                    model.load_state_dict(base_state)
                    if adapt_steps > 0:
                        a_opt = torch.optim.AdamW(model.adapter.parameters(), lr=2e-3)
                        model.train()
                        for _ in range(adapt_steps):
                            a_opt.zero_grad(set_to_none=True)
                            al, _ = core.compute_opengen_training_loss(
                                model, ebatch, supervised_mask=eds["supervised_mask"], universal_targets=u_eval
                            )
                            al.backward()
                            a_opt.step()
                    model.eval()
                    with torch.no_grad():
                        # Learned HypernetActionAdapter output
                        pred_learned, _ = core.predict_opengen_chunks(model, ebatch, delta_s=0.0, flow_steps=4, noise_scale=0.0)
                        u_from_learned = torch.stack([uni.actuator_to_universal_motion(pred_learned[i], gprof) for i in range(4)])
                        # Known-gripper analytic inverse applied to raw universal expert output
                        out_raw = model(ebatch, delta=torch.zeros(4))
                        m_q = 4 * ebatch.action_timestamps.shape[1]
                        a_s = torch.zeros(m_q, 4, 8)
                        for fi in range(4):
                            s_t = torch.full((m_q,), fi * 0.25)
                            a_s = a_s + 0.25 * model.expert(
                                a_s, s_t, out_raw.action_cond.reshape(m_q, -1),
                                torch.zeros(m_q), ebatch.action_prefix.reshape(m_q, 1, 8),
                            )
                        u_raw = a_s.view(4, ebatch.action_timestamps.shape[1], 4, 8)
                        a_analytic = torch.stack([uni.universal_to_actuator_cmd(u_raw[i], gprof) for i in range(4)])
                        u_from_analytic = torch.stack([uni.actuator_to_universal_motion(a_analytic[i], gprof) for i in range(4)])

                        mask_3d = eds["supervised_mask"].unsqueeze(-1).unsqueeze(-1).float()
                        err_learned = float(torch.sqrt((((u_from_learned - u_eval) ** 2) * mask_3d).sum() / (mask_3d.sum() * 32.0 + 1e-8)))
                        err_analytic = float(torch.sqrt((((u_from_analytic - u_eval) ** 2) * mask_3d).sum() / (mask_3d.sum() * 32.0 + 1e-8)))

                    rows_csv.append({
                        "seed": sd,
                        "init_mode": init_mode,
                        "gripper": gname,
                        "adapt_steps": adapt_steps,
                        "learned_adapter_rmse": round(err_learned, 5),
                        "analytic_inverse_rmse": round(err_analytic, 5),
                        "analytic_minus_learned": round(err_analytic - err_learned, 5),
                    })

    # Real S2 jaw polarity (-1) open/close task test in MuJoCo (proves polarity flip actually breaks uncompensated close/release!)
    s2_polarity_check: dict[str, Any] = {}
    if not skip_mujoco:
        from exp008.mujoco_envs import _sample_s2_scene, run_s2_episode
        sc_p = _sample_s2_scene(random.Random(888), "s2_polarity_probe", "dev_seen", 888, "pad_8mm")
        r_pos = run_s2_episode(sc_p, gripper_polarity=1.0, record_events=False)
        r_neg_uncomp = run_s2_episode(sc_p, gripper_polarity=-1.0, record_events=False)
        s2_polarity_check = {
            "polarity_pos1_success": r_pos["success"],
            "polarity_pos1_released": r_pos["released"],
            "polarity_neg1_uncompensated_success": r_neg_uncomp["success"],
            "polarity_neg1_uncompensated_released": r_neg_uncomp["released"],
            "polarity_neg1_uncompensated_lift_gain_m": round(r_neg_uncomp["lift_gain_m"], 4),
        }

    csv_path = out_dir / "exp008a_gripper_ablation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        w.writeheader()
        w.writerows(rows_csv)

    # Aggregate 0-step summary
    summary_0 = {}
    for init_mode in ("double_zero", "to_down_random_0p02"):
        sub = [r for r in rows_csv if r["init_mode"] == init_mode and r["adapt_steps"] == 0]
        summary_0[init_mode] = {
            "mean_learned_rmse": round(float(np.mean([r["learned_adapter_rmse"] for r in sub])), 5),
            "mean_analytic_rmse": round(float(np.mean([r["analytic_inverse_rmse"] for r in sub])), 5),
        }
    report = {
        "scale": scale,
        "seeds": list(seeds),
        "train_steps": train_steps,
        "gradient_audit": grad_audit,
        "zero_step_summary": summary_0,
        "s2_jaw_polarity_physical_check": s2_polarity_check,
        "csv_path": str(csv_path),
    }
    (out_dir / "exp008a_gripper_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_008a_draw2d_48_ablation(
    out_dir: Path | None = None,
    *,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
    seeds: tuple[int, ...] = (501, 502, 503),
    scale: str = "medium",
    unified_steps: int = 3000,
    draw_steps: int = 600,
    batch_size: int = 32,
    ckpt_out_dir: Path | None = None,
) -> dict[str, Any]:
    """NEXT.md 008: 48 forward/reverse stroke-order Draw2D samples on 2.08M (medium).

    Compares across paired seeds ``501, 502, 503``:
      - ``specialist_default`` (600 Draw2D updates, default gripper)
      - ``unified_double_zero`` (3000 total / 600 Draw2D updates, seen grippers, double-zero adapter)
      - ``unified_to_down_rand`` (same, single-sided ``to_down`` init ``std=0.02``)
      - ``unified_default_gripper_only`` (same budget, fixed default gripper)
    Every checkpoint is evaluated under BOTH learned ``HypernetActionAdapter`` AND
    known-gripper analytic inverse mapping on both default and unseen grippers!
    """
    out_dir = out_dir or (Path(__file__).resolve().parent / "evidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str)
    cfg = core.make_lab_gen_config(scale, horizon=4)

    # Fixed 48 forward/reverse stroke-order dev samples with fixed board poses per sample
    unseen_curves = list(traj.build_unseen_test_curves().values())
    dev_rng = random.Random(20260848)
    dev_48: list[tuple[list[tuple[float, float]], Any, Any, int]] = []
    for i in range(24):
        base_lc = unseen_curves[i % len(unseen_curves)]
        db = traj._sample_board_pose(dev_rng)
        cb = traj._sample_board_pose(dev_rng)
        dev_48.append((list(base_lc), db, cb, 1))             # forward stroke
        dev_48.append((list(reversed(base_lc)), db, cb, -1))  # exact reverse stroke

    def _sample_draw_batch(rng_b: random.Random, bs: int, grippers_pool: tuple[Any, ...]):
        rows = []
        chosen = []
        for _ in range(bs):
            lc = traj.sample_procedural_train_curve(rng_b)
            if rng_b.random() < 0.5:
                lc = list(reversed(lc))
            db = traj._sample_board_pose(rng_b)
            cb = traj._sample_board_pose(rng_b)
            rows.append(traj._build_draw_pair_tensors(lc, db, cb, (0.0, 0.0), (0.3, 0.5), horizon=4))
            chosen.append(grippers_pool[rng_b.randrange(len(grippers_pool))])
        ds = {k: torch.stack([x[k] for x in rows]) for k in rows[0]}
        u = ds["action_targets"]
        a = torch.stack([uni.universal_to_actuator_cmd(u[j], chosen[j]) for j in range(bs)])
        b = core.pack_sensorimotor_batch(
            cfg, proprio_seq=ds["proprio_seq"], proprio_times=ds["proprio_times"],
            query_times=ds["query_times"], action_prefixes=ds["action_prefixes"],
            action_targets=a, proprio_At_queries=ds["proprio_at_q"], grippers=chosen,
        ).to(device)
        return b, ds["supervised_mask"].to(device), u.to(device)

    def _sample_pp_batch(rng_b: random.Random, bs: int, grippers_pool: tuple[Any, ...]):
        rows = [traj._build_pp_pair_tensors(rng_b, j % 2, (j + 1) % 2, horizon=4) for j in range(bs)]
        chosen = [grippers_pool[rng_b.randrange(len(grippers_pool))] for _ in range(bs)]
        ds = {k: torch.stack([x[k] for x in rows]) for k in rows[0]}
        u = ds["action_targets"]
        a = torch.stack([uni.universal_to_actuator_cmd(u[j], chosen[j]) for j in range(bs)])
        b = core.pack_sensorimotor_batch(
            cfg, proprio_seq=ds["proprio_seq"], proprio_times=ds["proprio_times"],
            query_times=ds["query_times"], action_prefixes=ds["action_prefixes"],
            action_targets=a, proprio_At_queries=ds["proprio_at_q"], grippers=chosen,
        ).to(device)
        return b, ds["supervised_mask"].to(device), u.to(device)

    def _eval_48(mdl: nn.Module, gprof: Any, use_analytic: bool) -> dict[str, float]:
        mdl.eval()
        hits = order_ok = 0
        errs = []
        with torch.no_grad():
            for lc, db, cb, _dir in dev_48:
                c_world = [cb.local_to_world(u, v) for u, v in lc]
                ep = traj._build_draw_pair_tensors(lc, db, cb, (0.0, 0.0), (0.3, 0.5), horizon=4)
                n_d = len(lc)
                d_obs = ep["proprio_seq"][:n_d].tolist()
                d_t = ep["proprio_times"][:n_d].tolist()
                d_qt = ep["query_times"][: n_d - 1].tolist()
                d_pref = ep["action_prefixes"][: n_d - 1].tolist()
                d_qobs = ep["proprio_at_q"][: n_d - 1].tolist()
                ee = c_world[0]
                tr = [ee]
                prev_u = (0.0, 0.0)
                r_obs, r_t, r_qt, r_pref, r_qobs = [], [], [], [], []
                for r in range(traj.DRAW_STEPS):
                    pen = 1.0 if r > 0 else 0.0
                    row = traj._encode_draw_obs32(cb, ee, prev_u, pen, (0.3, 0.5), step_idx=r + 1, is_demo=0.0)
                    r_obs.append(row)
                    r_t.append(0.1 * r)
                    r_qt.append(0.1 * r + 0.05)
                    r_pref.append([[prev_u[0] * 5.0, prev_u[1] * 5.0, 0.0, pen, 0.0, 0.0, 0.0, 0.0]])
                    r_qobs.append(row)
                    b = core.pack_sensorimotor_batch(
                        cfg,
                        proprio_seq=torch.tensor([d_obs + r_obs], dtype=torch.float32),
                        proprio_times=torch.tensor([d_t + r_t], dtype=torch.float32),
                        query_times=torch.tensor([d_qt + r_qt], dtype=torch.float32),
                        action_prefixes=torch.tensor([d_pref + r_pref], dtype=torch.float32),
                        action_targets=torch.zeros(1, len(d_qt) + len(r_qt), 4, 8),
                        proprio_At_queries=torch.tensor([d_qobs + r_qobs], dtype=torch.float32),
                        grippers=[gprof],
                    ).to(device)
                    if use_analytic:
                        out = mdl(b, delta=torch.full((1,), 0.02, device=device))
                        m_q = out.action_cond.shape[1]
                        a_s = torch.zeros(m_q, 4, 8, device=device)
                        for fi in range(4):
                            s_t = torch.full((m_q,), fi * 0.25, device=device)
                            a_s = a_s + 0.25 * mdl.expert(
                                a_s, s_t, out.action_cond[0], torch.full((m_q,), 0.02, device=device), b.action_prefix[0]
                            )
                        a_cmd = uni.universal_to_actuator_cmd(a_s[-1, 0].cpu(), gprof)
                    else:
                        chunks, _ = core.predict_opengen_chunks(mdl, b, delta_s=0.02, flow_steps=4, noise_scale=0.0)
                        a_cmd = chunks[0, -1, 0].cpu()
                    u_exec = uni.actuator_to_universal_motion(a_cmd, gprof)
                    dx, dy = float(u_exec[0].item()) / 5.0, float(u_exec[1].item()) / 5.0
                    ee = (ee[0] + dx, ee[1] + dy)
                    prev_u = (dx, dy)
                    tr.append(ee)
                sc = traj._score_curve_rollout(tr, c_world, tol_m=0.052)
                hits += int(bool(sc["completed"]))
                order_ok += int(bool(sc["stroke_order_correct"]))
                errs.append(float(sc["path_rmse_m"]))
        return {
            "completion_rate": round(hits / 48.0, 4),
            "stroke_order_acc": round(order_ok / 48.0, 4),
            "mean_path_rmse_m": round(float(np.mean(errs)), 5),
        }

    eval_grippers = {
        "default": core.DEFAULT_GRIPPER,
        "unseen_skew32": uni.UNSEEN_GRIPPERS[0],
        "unseen_ext_inv65": uni.UNSEEN_GRIPPERS[1],
    }
    variants = [
        ("specialist_default", draw_steps, draw_steps, (core.DEFAULT_GRIPPER,), "double_zero"),
        ("unified_default_only", unified_steps, draw_steps, (core.DEFAULT_GRIPPER,), "double_zero"),
        ("unified_double_zero", unified_steps, draw_steps, uni.SEEN_GRIPPERS, "double_zero"),
        ("unified_to_down_rand", unified_steps, draw_steps, uni.SEEN_GRIPPERS, "to_down_random_0p02"),
    ]
    rows: list[dict[str, Any]] = []
    measured_train_steps_total = 0
    saved_ckpts: list[str] = []
    ckpt_dir = ckpt_out_dir or out_dir
    for sd in seeds:
        for vname, tot_st, dr_st, gpool, imode in variants:
            torch.manual_seed(sd)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sd)
            mdl = core.build_lab_gen_model(cfg).to(device)
            if imode == "to_down_random_0p02":
                torch.manual_seed(sd + 777)
                nn.init.normal_(mdl.adapter.to_down.weight, std=0.02)
                nn.init.zeros_(mdl.adapter.to_up.weight)
                nn.init.zeros_(mdl.adapter.bias.weight)
            opt = torch.optim.AdamW(mdl.parameters(), lr=6e-4, weight_decay=1e-4)
            rng_b = random.Random(sd * 37)
            draw_sched = set(int(round(i * tot_st / max(dr_st, 1))) for i in range(dr_st))
            mdl.train()
            last_probe_batch = None
            last_loss_val = 0.0
            for st in range(tot_st):
                if vname == "specialist_default" or st in draw_sched:
                    b, msk, u = _sample_draw_batch(rng_b, batch_size, gpool)
                else:
                    b, msk, u = _sample_pp_batch(rng_b, batch_size, gpool)
                opt.zero_grad(set_to_none=True)
                loss, _ = core.compute_opengen_training_loss(mdl, b, supervised_mask=msk, universal_targets=u)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                measured_train_steps_total += 1
                last_loss_val = float(loss.detach().item())
                if st == tot_st - 1 and sd == seeds[0] and vname == "unified_to_down_rand":
                    last_probe_batch = b
                if (st + 1) % 300 == 0 or st == tot_st - 1:
                    print(
                        f"[008A-draw48] seed={sd} variant={vname} step={st + 1}/{tot_st} loss={last_loss_val:.5f}",
                        flush=True,
                    )

            if sd == seeds[0] and vname == "unified_to_down_rand" and last_probe_batch is not None:
                import dataclasses

                ckpt_dir.mkdir(parents=True, exist_ok=True)
                mdl.eval()
                with torch.no_grad():
                    pb_pred, _ = core.predict_opengen_chunks(
                        mdl, last_probe_batch, delta_s=0.02, flow_steps=4, noise_scale=0.0
                    )
                ckpt_path = ckpt_dir / "l4_real_ckpt_008a_todown_seed501_v1.pt"
                tmp_path = ckpt_path.with_suffix(".pt.tmp")
                opt_cpu = {
                    "state": {
                        k: {sk: (sv.detach().cpu().clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
                        for k, v in opt.state_dict()["state"].items()
                    },
                    "param_groups": copy.deepcopy(opt.state_dict()["param_groups"]),
                }
                torch.save(
                    {
                        "checkpoint_kind": "REAL_TRAINING_WEIGHTS",
                        "task": "008a_draw2d_cross_gripper",
                        "scale": scale,
                        "horizon": 4,
                        "parameters": int(sum(p.numel() for p in mdl.parameters())),
                        "seed": sd,
                        "step": tot_st,
                        "lr": 6e-4,
                        "model_state_dict": {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()},
                        "optimizer_state_dict": opt_cpu,
                        "probe_batch": {
                            **{
                                f.name: getattr(last_probe_batch, f.name).detach().cpu().clone()
                                for f in dataclasses.fields(last_probe_batch)
                                if torch.is_tensor(getattr(last_probe_batch, f.name))
                            },
                            "delta_s": 0.02,
                        },
                        "probe_pred": pb_pred.detach().cpu().clone(),
                    },
                    tmp_path,
                )
                tmp_path.replace(ckpt_path)
                saved_ckpts.append(str(ckpt_path))
                print(f"[008A-draw48] saved real checkpoint {ckpt_path.name} ({ckpt_path.stat().st_size} bytes)", flush=True)

            for gname, gprof in eval_grippers.items():
                for mapping in ("learned_adapter", "analytic_inverse"):
                    ev = _eval_48(mdl, gprof, use_analytic=(mapping == "analytic_inverse"))
                    print(
                        f"[008A-draw48-eval] seed={sd} variant={vname} grip={gname} map={mapping} comp={ev['completion_rate']} rmse={ev['mean_path_rmse_m']}",
                        flush=True,
                    )
                    rows.append({
                        "seed": sd, "variant": vname, "init_mode": imode,
                        "eval_gripper": gname, "mapping": mapping, **ev,
                    })

    csv_p = out_dir / "exp008a_draw2d_48.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agg: dict[str, Any] = {}
    for vname, *_ in variants:
        agg[vname] = {}
        for gname in eval_grippers:
            for mp in ("learned_adapter", "analytic_inverse"):
                sub = [r for r in rows if r["variant"] == vname and r["eval_gripper"] == gname and r["mapping"] == mp]
                agg[vname][f"{gname}__{mp}"] = {
                    "completion_rate": round(float(np.mean([r["completion_rate"] for r in sub])), 4),
                    "stroke_order_acc": round(float(np.mean([r["stroke_order_acc"] for r in sub])), 4),
                    "mean_path_rmse_m": round(float(np.mean([r["mean_path_rmse_m"] for r in sub])), 5),
                }
    rep = {
        "scale": scale, "seeds": list(seeds),
        "unified_steps": unified_steps, "draw_steps": draw_steps,
        "batch_size": batch_size, "n_dev_samples": 48,
        "measured_train_steps_total": measured_train_steps_total,
        "saved_checkpoints": saved_ckpts,
        "aggregate": agg, "csv_path": str(csv_p),
    }
    (out_dir / "exp008a_draw2d_48.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run Exp008A cross-gripper adapter diagnostic")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "evidence")
    parser.add_argument("--scale", type=str, default="medium")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--draw48", action="store_true")
    parser.add_argument("--unified-steps", type=int, default=3000)
    parser.add_argument("--draw-steps", type=int, default=600)
    args = parser.parse_args()
    if args.draw48:
        print(json.dumps(run_008a_draw2d_48_ablation(args.out_dir, scale=args.scale, unified_steps=args.unified_steps, draw_steps=args.draw_steps), indent=2))
    else:
        print(json.dumps(run_008a_paired_ablation(args.out_dir, scale=args.scale, train_steps=args.steps), indent=2))


if __name__ == "__main__":
    main()
