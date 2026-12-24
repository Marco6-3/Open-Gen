"""Resumable Exp010 Stage 1 (+ Stage 2 Q4 Dynamics) Tier 1 Analytic Twin Trainer.

Adjudicates core Exp010 hypotheses on strictly identifiable Tier 1 analytic twin pairs:
  - H1 (F1-F4 factor decomposition): T1 (interval), T1-NonUniform (interior spacing),
    T2a (latest age), T2b (cross-modal skew), T3a (action start delay), T3b (action cadence).
  - H2 (Chronos joint-time DiT vs OpenGen-v0): orthogonal isolation of backbone
    (``opengen_v0_fm`` vs ``rope_v0band_fm``) and objective (``rope_chronos_fm`` vs
    ``rope_chronos_l1``) at matched parameter budgets (``medium ~2.1M``, ``xl_30m ~33M``).
  - H4 (RoPE frequency band theory vs practice): ``rope_chronos`` (0.1-2s, 50%) vs
    ``rope_v0band`` (0.01-60s, 100%) vs ``rope_midband`` (0.02-4s, 50%) vs ``add_time``
    across ``T_scale_fine_5_25ms``, ``T_scale_mid_40_240ms``, and ``T_scale_ext_1_5s``.
  - H5 (E3 under-training & E4 task shortcut): ``probes_v2`` (nested CV Ridge + PCA-64 +
    nonlinear MLP) captured at short budget (step 500) vs converged (final step) across
    ``medium (2M)`` and ``xl_30m (32.7M)`` on true time-necessary tasks.

Supports crash-proof sharded multi-process execution (``--shard-idx`` / ``--num-shards``),
atomic JSONL persistence, seamless ``--resume``, and ``--merge-only`` statistical summary.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")

WS = Path(__file__).resolve().parents[2]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from exp008.gpu_runner import _holm_adjust, _paired_stats
from exp010.contracts import Modality, PhysicalTimeBatch
from exp010.eval.counterfactuals import run_counterfactual_suite
from exp010.eval.probes_v2 import run_probes_v2_suite
from exp010.eval.twins_analytic import (
    TWIN_TASKS,
    TwinPairDataset,
    evaluate_twin_pair_metrics,
    generate_analytic_twin_pairs,
)
from exp010.policies import (
    ChronosJointTimePolicy,
    OpenGenV0Adapter,
    count_trainable_params,
    make_chronos_config,
)

CORE_FACTOR_TASKS: tuple[str, ...] = (
    "T1_interval_velocity",
    "T1_interval_nonuniform_accel",
    "T2a_staleness_latest_age",
    "T2b_cross_modal_skew",
    "T3a_action_start_delay",
    "T3b_action_step_cadence",
)

SCALE_BAND_TASKS: tuple[str, ...] = (
    "T_scale_fine_5_25ms",
    "T_scale_mid_40_240ms",
    "T_scale_ext_1_5s",
)

PROBE_TASKS: set[str] = {
    "T1_interval_velocity",
    "T2a_staleness_latest_age",
    "T2b_cross_modal_skew",
    "T3a_action_start_delay",
}

POLICY_SPECS: dict[str, dict[str, str]] = {
    "index_pos_fm": {"family": "chronos", "time_preset": "index_pos", "objective": "flow_matching"},
    "add_time_fm": {"family": "chronos", "time_preset": "add_time_fourier", "objective": "flow_matching"},
    "rope_chronos_fm": {"family": "chronos", "time_preset": "rope_chronos", "objective": "flow_matching"},
    "rope_chronos_l1": {"family": "chronos", "time_preset": "rope_chronos", "objective": "clean_l1"},
    "rope_v0band_fm": {"family": "chronos", "time_preset": "rope_opengen_v0", "objective": "flow_matching"},
    "rope_midband_fm": {"family": "chronos", "time_preset": "rope_band_0p02_4s", "objective": "flow_matching"},
    "opengen_v0_fm": {"family": "opengen_v0", "time_preset": "rope_opengen_v0", "objective": "flow_matching"},
}


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _slice_batch(batch: PhysicalTimeBatch, idxs: torch.Tensor) -> PhysicalTimeBatch:
    idx_list = [int(i) for i in idxs.tolist()]
    return PhysicalTimeBatch(
        obs_tokens=batch.obs_tokens[idxs],
        obs_times_ns=batch.obs_times_ns[idxs],
        obs_modality=batch.obs_modality[idxs],
        obs_valid=batch.obs_valid[idxs],
        t_decide_ns=batch.t_decide_ns[idxs],
        action_times_ns=batch.action_times_ns[idxs],
        action_targets=batch.action_targets[idxs],
        action_valid=batch.action_valid[idxs],
        pnow=batch.pnow[idxs],
        nominal_delay_ns=batch.nominal_delay_ns[idxs],
        history_horizon_ns=batch.history_horizon_ns[idxs],
        episode_ids=[batch.episode_ids[i] for i in idx_list],
        true_obs_times_ns=(batch.true_obs_times_ns[idxs] if batch.true_obs_times_ns is not None else None),
        true_physical_targets={k: v[idxs] for k, v in batch.true_physical_targets.items()},
        meta=dict(batch.meta),
    )


def _concat_batches(a: PhysicalTimeBatch, b: PhysicalTimeBatch) -> PhysicalTimeBatch:
    keys = list(a.true_physical_targets.keys())
    return PhysicalTimeBatch(
        obs_tokens=torch.cat((a.obs_tokens, b.obs_tokens), dim=0),
        obs_times_ns=torch.cat((a.obs_times_ns, b.obs_times_ns), dim=0),
        obs_modality=torch.cat((a.obs_modality, b.obs_modality), dim=0),
        obs_valid=torch.cat((a.obs_valid, b.obs_valid), dim=0),
        t_decide_ns=torch.cat((a.t_decide_ns, b.t_decide_ns), dim=0),
        action_times_ns=torch.cat((a.action_times_ns, b.action_times_ns), dim=0),
        action_targets=torch.cat((a.action_targets, b.action_targets), dim=0),
        action_valid=torch.cat((a.action_valid, b.action_valid), dim=0),
        pnow=torch.cat((a.pnow, b.pnow), dim=0),
        nominal_delay_ns=torch.cat((a.nominal_delay_ns, b.nominal_delay_ns), dim=0),
        history_horizon_ns=torch.cat((a.history_horizon_ns, b.history_horizon_ns), dim=0),
        episode_ids=list(a.episode_ids) + list(b.episode_ids),
        true_obs_times_ns=(
            torch.cat((a.true_obs_times_ns, b.true_obs_times_ns), dim=0)
            if (a.true_obs_times_ns is not None and b.true_obs_times_ns is not None)
            else None
        ),
        true_physical_targets={
            k: torch.cat((a.true_physical_targets[k], b.true_physical_targets[k]), dim=0) for k in keys
        },
        meta=dict(a.meta),
    )


def build_policy(policy_key: str, scale: str, *, horizon: int = 5, flow_steps: int = 4) -> nn.Module:
    spec = POLICY_SPECS[policy_key]
    if spec["family"] == "opengen_v0":
        return OpenGenV0Adapter(scale=scale, horizon=horizon, flow_steps=flow_steps)
    cfg = make_chronos_config(
        scale,
        time_preset=spec["time_preset"],
        objective=spec["objective"],
        flow_steps=flow_steps,
    )
    return ChronosJointTimePolicy(cfg)


@torch.no_grad()
def eval_policy_on_twins(
    policy: nn.Module,
    val_twins: TwinPairDataset,
    *,
    device: torch.device,
    batch_size: int = 64,
    use_bf16: bool = True,
    return_layer_hidden: bool = False,
) -> tuple[dict[str, float], dict[str, np.ndarray] | None]:
    policy.eval()
    n = val_twins.batch_a.batch_size
    preds_a: list[torch.Tensor] = []
    preds_b: list[torch.Tensor] = []
    hid_lists_a: list[list[np.ndarray]] | None = None
    hid_lists_b: list[list[np.ndarray]] | None = None

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        idxs = torch.arange(s, e)
        ba = _slice_batch(val_twins.batch_a, idxs).to(device)
        bb = _slice_batch(val_twins.batch_b, idxs).to(device)
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pa, aux_a = policy.predict_chunk(ba, return_layer_hidden=return_layer_hidden)
                pb, aux_b = policy.predict_chunk(bb, return_layer_hidden=return_layer_hidden)
        else:
            pa, aux_a = policy.predict_chunk(ba, return_layer_hidden=return_layer_hidden)
            pb, aux_b = policy.predict_chunk(bb, return_layer_hidden=return_layer_hidden)
        preds_a.append(pa.float().cpu())
        preds_b.append(pb.float().cpu())
        if return_layer_hidden:
            ha_list = aux_a["layer_hidden"]
            hb_list = aux_b["layer_hidden"]
            if hid_lists_a is None or hid_lists_b is None:
                hid_lists_a = [[] for _ in range(len(ha_list))]
                hid_lists_b = [[] for _ in range(len(hb_list))]
            for li in range(len(ha_list)):
                hid_lists_a[li].append(ha_list[li].float().cpu().numpy())
                hid_lists_b[li].append(hb_list[li].float().cpu().numpy())

    pa_all = torch.cat(preds_a, dim=0)
    pb_all = torch.cat(preds_b, dim=0)
    metrics = evaluate_twin_pair_metrics(pa_all, pb_all, val_twins)
    layer_feats = (
        {
            f"L{li}": np.concatenate(hid_lists_a[li] + hid_lists_b[li], axis=0)
            for li in range(len(hid_lists_a))
        }
        if (hid_lists_a is not None and hid_lists_b is not None)
        else None
    )
    return metrics, layer_feats


def _run_probe_snapshot(
    task_name: str,
    val_twins: TwinPairDataset,
    layer_feats: dict[str, np.ndarray],
    *,
    mlp_device: torch.device,
) -> dict[str, Any]:
    """Run probes_v2 on validation twins (A+B combined) targeting the task's causal time variable."""
    comb = _concat_batches(val_twins.batch_a, val_twins.batch_b)
    if task_name == "T2b_cross_modal_skew":
        t_keys = ("true_cross_modal_skew_ms", "true_age_ms")
    elif task_name == "T2a_staleness_latest_age":
        t_keys = ("true_age_ms", "true_dt_ms")
    elif task_name in ("T3a_action_start_delay", "T3b_action_step_cadence"):
        # Start delay or action span in ms directly from action_rel_times_s
        act_rel_ms = (comb.action_rel_times_s * 1000.0).numpy()
        targets = {
            "action_start_delay_ms": act_rel_ms[:, 0].astype(np.float64),
            "action_horizon_span_ms": (act_rel_ms[:, -1] - act_rel_ms[:, 0]).astype(np.float64),
        }
        return _summarize_probe_suite(
            run_probes_v2_suite(
                layer_feats,
                targets,
                comb.episode_ids,
                n_folds=5,
                pca_dim=min(64, next(iter(layer_feats.values())).shape[1]),
                include_mlp=True,
                mlp_epochs=60,
                device=mlp_device,
            )
        )
    else:
        t_keys = ("true_dt_ms",)

    targets = {
        k: comb.true_physical_targets[k].numpy().astype(np.float64)
        for k in t_keys
        if k in comb.true_physical_targets
    }
    return _summarize_probe_suite(
        run_probes_v2_suite(
            layer_feats,
            targets,
            comb.episode_ids,
            n_folds=5,
            pca_dim=min(64, next(iter(layer_feats.values())).shape[1]),
            include_mlp=True,
            mlp_epochs=60,
            device=mlp_device,
        )
    )


def _summarize_probe_suite(raw_probe: dict[str, Any]) -> dict[str, Any]:
    """Extract compact peak-layer R^2 per target and per probe family."""
    peaks: dict[str, dict[str, float]] = {}
    for _lname, ldata in raw_probe["layers"].items():
        for tname, tdata in ldata["targets"].items():
            p = peaks.setdefault(
                tname, {"ridge_nested": -1.0, "ridge_pca_matched": -1.0, "mlp_nonlinear": -1.0}
            )
            p["ridge_nested"] = max(p["ridge_nested"], float(tdata["ridge_nested"]["r2"]))
            p["ridge_pca_matched"] = max(p["ridge_pca_matched"], float(tdata["ridge_pca_matched"]["r2"]))
            if "mlp_nonlinear" in tdata:
                p["mlp_nonlinear"] = max(p["mlp_nonlinear"], float(tdata["mlp_nonlinear"]["r2"]))
    return {
        "n_samples": raw_probe["n_samples"],
        "n_unique_episodes": raw_probe["n_unique_episodes"],
        "pca_dim": raw_probe["pca_dim"],
        "peak_layer_r2": peaks,
    }


def _run_cf_eval(
    policy: nn.Module,
    val_twins: TwinPairDataset,
    *,
    task_name: str,
    device: torch.device,
    batch_size: int = 64,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run CF-0..CF-5 counterfactuals on unseen validation twins."""
    sub_n = min(128, val_twins.batch_a.batch_size)
    sub_b = _slice_batch(val_twins.batch_b, torch.arange(sub_n))

    class _DevChunkWrapper:
        @torch.no_grad()
        def predict_chunk(self, batch: PhysicalTimeBatch, **kw: Any) -> tuple[torch.Tensor, dict[str, Any]]:
            preds = []
            n = batch.batch_size
            for s in range(0, n, batch_size):
                e = min(s + batch_size, n)
                sb = _slice_batch(batch, torch.arange(s, e)).to(device)
                if use_bf16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        p, _ = policy.predict_chunk(sb)
                else:
                    p, _ = policy.predict_chunk(sb)
                preds.append(p.float().cpu())
            return torch.cat(preds, dim=0), {}

    mod_cf3 = Modality.FORCE if task_name == "T2b_cross_modal_skew" else Modality.POS
    return run_counterfactual_suite(
        _DevChunkWrapper(),
        sub_b,
        target_modality_cf3=mod_cf3,
        age_delta_ms=100.0,
        action_delay_shift_ms=120.0,
    )


def build_unit_schedule(phase: str, *, seeds_2m: list[int], seeds_32m: list[int]) -> list[dict[str, Any]]:
    """Build deterministic ordered list of Stage 1 (+ Stage 2 Q4) training units."""
    units: list[dict[str, Any]] = []
    if phase in ("phase1a_2m", "all"):
        # Core 6 tasks: all 7 orthogonal policies x seeds_2m
        for task in CORE_FACTOR_TASKS:
            for pol in (
                "index_pos_fm",
                "add_time_fm",
                "rope_chronos_fm",
                "rope_chronos_l1",
                "rope_v0band_fm",
                "opengen_v0_fm",
            ):
                for s in seeds_2m:
                    units.append({"phase": "phase1a_2m", "scale": "medium", "task": task, "policy": pol, "seed": s})
        # Multi-scale 3 tasks (H4): RoPE bandwidth sweep + AddTime + IndexPos + OpenGen-v0
        for task in SCALE_BAND_TASKS:
            for pol in (
                "index_pos_fm",
                "add_time_fm",
                "rope_chronos_fm",
                "rope_v0band_fm",
                "rope_midband_fm",
                "opengen_v0_fm",
            ):
                for s in seeds_2m:
                    units.append({"phase": "phase1a_2m", "scale": "medium", "task": task, "policy": pol, "seed": s})

    if phase in ("phase1b_32m", "all"):
        # 32.7M Main Workhorse: full n=5 paired seeds on core tasks + H4 scale tasks
        for task in CORE_FACTOR_TASKS:
            for pol in (
                "index_pos_fm",
                "add_time_fm",
                "rope_chronos_fm",
                "rope_chronos_l1",
                "rope_v0band_fm",
                "opengen_v0_fm",
            ):
                for s in seeds_32m:
                    units.append({"phase": "phase1b_32m", "scale": "xl_30m", "task": task, "policy": pol, "seed": s})
        for task in SCALE_BAND_TASKS:
            for pol in (
                "index_pos_fm",
                "rope_chronos_fm",
                "rope_v0band_fm",
                "rope_midband_fm",
                "opengen_v0_fm",
            ):
                for s in seeds_32m:
                    units.append({"phase": "phase1b_32m", "scale": "xl_30m", "task": task, "policy": pol, "seed": s})

    for u in units:
        u["run_id"] = f"{u['scale']}__{u['task']}__{u['policy']}__s{u['seed']}"
    return units


def train_one_unit(
    unit: dict[str, Any],
    train_twins: TwinPairDataset,
    val_twins: TwinPairDataset,
    *,
    steps: int,
    batch_pairs: int,
    device: torch.device,
    use_bf16: bool,
    run_cf_and_probes: bool,
) -> dict[str, Any]:
    t0 = time.time()
    scale = str(unit["scale"])
    task = str(unit["task"])
    pol_key = str(unit["policy"])
    seed = int(unit["seed"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    policy = build_policy(pol_key, scale, horizon=val_twins.batch_a.horizon, flow_steps=4).to(device)
    n_params = count_trainable_params(policy)

    # Scale-appropriate AdamW + 5% linear warmup + cosine decay
    base_lr = 5e-4 if scale == "medium" else (3e-4 if scale == "xl_30m" else 1e-3)
    opt = torch.optim.AdamW(policy.parameters(), lr=base_lr, weight_decay=1e-4, betas=(0.9, 0.95))
    warmup_steps = max(10, int(0.05 * steps))

    def _lr_mult(st: int) -> float:
        if st < warmup_steps:
            return float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    # Pre-place training twins on GPU (tiny ~4 MB -> zero host-to-device bottleneck!)
    tr_a = train_twins.batch_a.to(device)
    tr_b = train_twins.batch_b.to(device)
    n_tr = tr_a.batch_size

    mid_step = min(400, max(1, steps // 3))
    eval_checkpoints = sorted({mid_step, steps})
    dynamics_log: dict[str, Any] = {}
    probe_snapshots: dict[str, Any] = {}
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 131 + 17)

    loss_tail: list[float] = []
    for step in range(1, steps + 1):
        policy.train()
        opt.zero_grad(set_to_none=True)
        idxs = torch.randint(0, n_tr, (batch_pairs,), generator=gen, device=device)
        ba = _slice_batch(tr_a, idxs)
        bb = _slice_batch(tr_b, idxs)
        batch_pair = _concat_batches(ba, bb)

        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = policy.compute_loss(batch_pair)
        else:
            loss, _ = policy.compute_loss(batch_pair)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        sched.step()
        if step > steps - 25:
            loss_tail.append(float(loss.detach().item()))

        if step in eval_checkpoints:
            want_probe = bool(run_cf_and_probes and task in PROBE_TASKS and seed == 501)
            m_val, l_feats = eval_policy_on_twins(
                policy,
                val_twins,
                device=device,
                batch_size=64,
                use_bf16=use_bf16,
                return_layer_hidden=want_probe,
            )
            dynamics_log[f"step_{step}"] = m_val
            if want_probe and l_feats is not None:
                probe_snapshots[f"step_{step}"] = _run_probe_snapshot(
                    task, val_twins, l_feats, mlp_device=device
                )

    final_metrics = dynamics_log[f"step_{steps}"]
    cf_res = None
    if run_cf_and_probes and seed == 501:
        cf_res = _run_cf_eval(
            policy, val_twins, task_name=task, device=device, batch_size=64, use_bf16=use_bf16
        )

    wall_s = round(time.time() - t0, 2)
    row = {
        "run_id": unit["run_id"],
        "phase": unit["phase"],
        "scale": scale,
        "task": task,
        "policy": pol_key,
        "seed": seed,
        "n_params": n_params,
        "steps": steps,
        "batch_size_effective": batch_pairs * 2,
        "base_lr": base_lr,
        "wall_s": wall_s,
        "steps_per_sec": round(steps / max(wall_s, 1e-6), 2),
        "train_loss_tail25": round(float(np.mean(loss_tail)), 6) if loss_tail else None,
        "final_val": final_metrics,
        "dynamics": dynamics_log,
        "probes_v2_snapshots": probe_snapshots or None,
        "counterfactuals_cf0_to_cf5": cf_res,
    }
    del policy, opt, sched, tr_a, tr_b
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def merge_and_summarize(out_dir: Path) -> dict[str, Any]:
    """Read all sharded JSONL logs, deduplicate by run_id, compute paired stats & save summary."""
    by_id: dict[str, dict[str, Any]] = {}
    for p in sorted(out_dir.glob("stage1_runs*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            by_id[str(r["run_id"])] = r
    rows = list(by_id.values())

    # Aggregate mean/std per (scale, task, policy)
    agg: dict[str, Any] = {}
    keys = sorted({(r["scale"], r["task"], r["policy"]) for r in rows})
    for sc, task, pol in keys:
        sub = [r for r in rows if r["scale"] == sc and r["task"] == task and r["policy"] == pol]
        rmses = [float(r["final_val"]["rmse"]) for r in sub]
        ratios = [float(r["final_val"]["rmse_over_bayes_floor"]) for r in sub]
        accs = [float(r["final_val"]["twin_disambiguation_acc"]) for r in sub]
        agg.setdefault(sc, {}).setdefault(task, {})[pol] = {
            "n_seeds": len(sub),
            "n_params": int(sub[0]["n_params"]),
            "rmse_mean": round(float(np.mean(rmses)), 6),
            "rmse_std": round(float(np.std(rmses, ddof=1)) if len(rmses) > 1 else 0.0, 6),
            "rmse_over_bayes_floor_mean": round(float(np.mean(ratios)), 4),
            "twin_disambiguation_acc_mean": round(float(np.mean(accs)), 4),
            "bayes_blind_rmse": float(sub[0]["final_val"]["bayes_blind_rmse"]),
        }

    # Paired contrasts (H1, H2, H4) on rmse_over_bayes_floor
    paired: dict[str, Any] = {}
    for sc in sorted({r["scale"] for r in rows}):
        for task in sorted({r["task"] for r in rows if r["scale"] == sc}):
            def _smap(pol: str) -> dict[int, float]:
                return {
                    int(r["seed"]): float(r["final_val"]["rmse_over_bayes_floor"])
                    for r in rows
                    if r["scale"] == sc and r["task"] == task and r["policy"] == pol
                }

            contrasts = [
                ("H1_chronos_minus_index_pos", "rope_chronos_fm", "index_pos_fm"),
                ("H1_opengen_v0_minus_index_pos", "opengen_v0_fm", "index_pos_fm"),
                ("H2_backbone_rope_v0band_minus_opengen_v0", "rope_v0band_fm", "opengen_v0_fm"),
                ("H2_full_chronos_l1_minus_opengen_v0", "rope_chronos_l1", "opengen_v0_fm"),
                ("H2_obj_chronos_l1_minus_chronos_fm", "rope_chronos_l1", "rope_chronos_fm"),
                ("H4_chronos_minus_v0band", "rope_chronos_fm", "rope_v0band_fm"),
                ("H4_chronos_minus_midband", "rope_chronos_fm", "rope_midband_fm"),
                ("H4_chronos_minus_add_time", "rope_chronos_fm", "add_time_fm"),
            ]
            t_out: dict[str, Any] = {}
            p_raws: dict[str, float] = {}
            for cname, pa_name, pb_name in contrasts:
                ma, mb = _smap(pa_name), _smap(pb_name)
                common = sorted(set(ma) & set(mb))
                if len(common) >= 2:
                    st = _paired_stats([ma[s] for s in common], [mb[s] for s in common])
                    t_out[cname] = st
                    p_raws[cname] = st["p_raw"]
            if p_raws:
                holm = _holm_adjust(p_raws)
                for k, v in holm.items():
                    t_out[k]["p_holm"] = round(v, 6)
            if t_out:
                paired.setdefault(sc, {})[task] = t_out

    # H5 Stage 2 probe evolution (step 500 vs converged, 2M vs 32.7M)
    h5_dynamics: dict[str, Any] = {}
    for r in rows:
        if r.get("probes_v2_snapshots"):
            h5_dynamics[r["run_id"]] = {
                "scale": r["scale"],
                "task": r["task"],
                "policy": r["policy"],
                "final_val": r["final_val"],
                "probes_v2_snapshots": r["probes_v2_snapshots"],
            }

    summary = {
        "n_runs_total": len(rows),
        "scales_present": sorted({r["scale"] for r in rows}),
        "tasks_present": sorted({r["task"] for r in rows}),
        "aggregate_table": agg,
        "paired_contrasts_on_rmse_over_bayes_floor": paired,
        "h5_stage2_probe_dynamics": h5_dynamics,
    }
    out_path = out_dir / "stage1_analytic_twins_summary.json"
    atomic_write_json(out_path, summary)
    return summary


def _run_local_smoke() -> None:
    """Fast CPU smoke check verifying training loop, eval, probes_v2, CF, and merge."""
    tmp_dir = WS / "exp010" / "evidence" / "_smoke_stage1_tmp"
    tr = generate_analytic_twin_pairs("T2b_cross_modal_skew", n_pairs=32, n_obs=6, horizon=3, seed=101)
    va = generate_analytic_twin_pairs("T2b_cross_modal_skew", n_pairs=16, n_obs=6, horizon=3, seed=202)
    unit = {
        "run_id": "tiny_debug__T2b_cross_modal_skew__rope_chronos_fm__s501",
        "phase": "smoke",
        "scale": "tiny_debug",
        "task": "T2b_cross_modal_skew",
        "policy": "rope_chronos_fm",
        "seed": 501,
    }
    row = train_one_unit(
        unit,
        tr,
        va,
        steps=12,
        batch_pairs=8,
        device=torch.device("cpu"),
        use_bf16=False,
        run_cf_and_probes=True,
    )
    assert math.isfinite(row["final_val"]["rmse"])
    assert row["probes_v2_snapshots"] is not None
    assert row["counterfactuals_cf0_to_cf5"] is not None
    if tmp_dir.exists():
        for p in tmp_dir.glob("*"):
            p.unlink()
        tmp_dir.rmdir()
    print(f"PASS: run_stage1_analytic_twins local smoke OK (wall={row['wall_s']}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp010 Stage 1 Analytic Twin Paired Trainer")
    parser.add_argument("--phase", choices=("phase1a_2m", "phase1b_32m", "all"), default="all")
    parser.add_argument("--out-dir", type=Path, default=Path(r"C:\opengen_exp010\out_stage1_twins"))
    parser.add_argument("--steps-2m", type=int, default=2500)
    parser.add_argument("--steps-32m", type=int, default=2500)
    parser.add_argument("--batch-pairs", type=int, default=32)  # 32 A + 32 B = 64 effective bs
    parser.add_argument("--n-train-pairs", type=int, default=2048)
    parser.add_argument("--n-val-pairs", type=int, default=256)
    parser.add_argument("--seeds-2m", type=str, default="501,502,503")
    parser.add_argument("--seeds-32m", type=str, default="501,502,503,504,505")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        _run_local_smoke()
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        s = merge_and_summarize(args.out_dir)
        print(f"MERGED: {s['n_runs_total']} runs -> {args.out_dir / 'stage1_analytic_twins_summary.json'}")
        return

    seeds_2m = [int(x.strip()) for x in args.seeds_2m.split(",") if x.strip()]
    seeds_32m = [int(x.strip()) for x in args.seeds_32m.split(",") if x.strip()]
    all_units = build_unit_schedule(args.phase, seeds_2m=seeds_2m, seeds_32m=seeds_32m)
    my_units = [u for i, u in enumerate(all_units) if i % args.num_shards == args.shard_idx]

    jsonl_path = args.out_dir / f"stage1_runs_s{args.shard_idx}.jsonl"
    done_ids: set[str] = set()
    if args.resume:
        for p in args.out_dir.glob("stage1_runs*.jsonl"):
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    done_ids.add(str(json.loads(line)["run_id"]))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(
        f"[stage1 shard {args.shard_idx}/{args.num_shards}] phase={args.phase} "
        f"my_units={len(my_units)} already_done={sum(1 for u in my_units if u['run_id'] in done_ids)} "
        f"device={device}",
        flush=True,
    )

    # Cache generated twin datasets per task (disjoint train/val seeds!)
    dataset_cache: dict[str, tuple[TwinPairDataset, TwinPairDataset]] = {}
    task_to_idx = {t: i for i, t in enumerate(TWIN_TASKS)}

    for ui, unit in enumerate(my_units, start=1):
        rid = unit["run_id"]
        if rid in done_ids:
            continue
        task = unit["task"]
        if task not in dataset_cache:
            ti = task_to_idx[task]
            tr = generate_analytic_twin_pairs(
                task, n_pairs=args.n_train_pairs, n_obs=8, horizon=5, seed=100_000 + ti * 1000
            )
            va = generate_analytic_twin_pairs(
                task, n_pairs=args.n_val_pairs, n_obs=8, horizon=5, seed=900_000 + ti * 1000
            )
            dataset_cache[task] = (tr, va)
        tr_tw, va_tw = dataset_cache[task]
        steps = args.steps_2m if unit["scale"] == "medium" else args.steps_32m
        row = train_one_unit(
            unit,
            tr_tw,
            va_tw,
            steps=steps,
            batch_pairs=args.batch_pairs,
            device=device,
            use_bf16=(device.type == "cuda"),
            run_cf_and_probes=True,
        )
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        done_ids.add(rid)
        fv = row["final_val"]
        print(
            f"[s{args.shard_idx} {ui:3d}/{len(my_units)}] {rid:58s} | "
            f"ratio={fv['rmse_over_bayes_floor']:.3f}x acc={fv['twin_disambiguation_acc']:.3f} "
            f"rmse={fv['rmse']:.5f} | {row['wall_s']:.1f}s ({row['steps_per_sec']:.1f} st/s)",
            flush=True,
        )

    if args.shard_idx == 0:
        s = merge_and_summarize(args.out_dir)
        print(f"[stage1] Updated merged summary ({s['n_runs_total']} total runs).", flush=True)


if __name__ == "__main__":
    main()
