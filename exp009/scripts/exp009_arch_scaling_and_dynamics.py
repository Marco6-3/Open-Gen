"""Exp009 P1/P2: Paired Architecture Scaling (B vs C vs D [+E]), Training Modes & Dynamics.

Features:
  - Strict unit-level resumability & atomic SHA-256 checkpointing
  - Independent hard-deadline check (--deadline-epoch & STOP_NOW.flag) every 20 steps
  - PrestackedPoolTensorCache + BF16 autocast + TF32 + cosine LR with 5% linear warmup
  - Supports multi-manifest combined datasets (e.g., stage2_2048 + add_2048 -> 4,096 unique scenes)
  - Paired controls across (B, C, D [, E]) x (random_init_finetune, pretrained_finetune, pretrained_frozen_trunk)
    using IDENTICAL episodes, splits, and batch index sequences per seed
  - Optional B_iso_compute control (scaled step budget matching C's wall-clock / FLOPs)
  - P2 dynamics: train/val loss, generalization gap, grad norms (global + per-subsystem),
    per-modality hidden L2 norms, effective rank, 5-stage closed-loop curves (seed 501 C),
    modality/timestamp counterfactual ablations, and Q4 layer-wise multi-timescale linear probes.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

import opengen_lab.gen_core as core
from exp008.gpu_runner import make_scaled_gen_config
from exp008.mujoco_3d_closed_loop import (
    _re_timestamp_packets_async,
    eval_s1_mujoco_batched,
)
from exp008.mujoco_envs import _sample_s1_scene
from exp008.timing_3d import (
    MOD_FORCE,
    NS_PER_S,
    build_context_3d,
    load_packets_from_npz,
)
from exp009.scripts.probe_timescales import (
    compute_modality_norms_and_erank,
    run_layerwise_timescale_probes,
    run_offline_modality_and_timestamp_ablations,
)
from exp009.scripts.tensor_cache import (
    PrestackedPoolTensorCache,
    atomic_write_json,
    set_all_seeds,
    sha256_file,
    should_stop,
)
from open_gen.gen_model import Stream

REP_MAP = {
    "B": "B_window_20hz_causal_agg",
    "C": "C_native_async_timestamps",
    "D": "D_order_only_erased_intervals",
    "E": "E_causal_salient_compression_timestamps",
}

EVAL_CONDS = (
    ("delay_40ms_jitter35ms_drop35pct", 0.040, 0.035, 0.35, 100.0),
    ("delay_240ms", 0.240, 0.0, 0.0, 100.0),
    ("hz200_delay40ms_j25_d25", 0.040, 0.025, 0.25, 200.0),
)

MODES = ("random_init_finetune", "pretrained_finetune", "pretrained_frozen_trunk")


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    warmup = max(1, int(0.05 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    prog = float(step - warmup) / max(1.0, float(total_steps - warmup))
    prog = min(1.0, max(0.0, prog))
    return base_lr * (min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog)))


def _subsystem_grad_norms(model: nn.Module) -> dict[str, float]:
    out: dict[str, float] = {}
    tot_sq = 0.0
    for name in ("vision", "proprio", "trunk", "expert", "adapter", "reflex"):
        sub = getattr(model, name, None)
        if sub is None:
            continue
        sq = 0.0
        for p in sub.parameters():
            if p.grad is not None:
                g = float(p.grad.detach().float().norm().item())
                sq += g * g
        out[name] = round(math.sqrt(sq), 5)
        tot_sq += sq
    out["global"] = round(math.sqrt(tot_sq), 5)
    return out


def _make_masked_batch(b_clean: Any, mask_prob: float = 0.25) -> tuple[Any, torch.Tensor]:
    pf = b_clean.proprio_features
    valid_tok = pf[..., 30] > 0.5
    mask = (torch.rand(pf.shape[:2], device=pf.device) < mask_prob) & valid_tok
    if not bool(mask.any().item()):
        if bool(valid_tok.any().item()):
            nz = valid_tok.nonzero(as_tuple=False)[-1]
            mask[nz[0], nz[1]] = True
        else:
            mask[0, -1] = True
    masked_pf = pf.clone()
    masked_pf[mask] = 0.0
    masked_frames = b_clean.frames.clone()
    for fi in range(min(2, masked_frames.shape[1], mask.shape[1])):
        hit = mask[:, fi]
        if bool(hit.any().item()):
            masked_frames[hit, fi] = 0.0
    b_masked = dataclasses.replace(
        b_clean,
        proprio_features=masked_pf,
        frames=masked_frames,
        action_targets=torch.zeros_like(b_clean.action_targets),
        reflex_target=torch.zeros_like(b_clean.reflex_target),
    )
    return b_masked, mask


def load_combined_records(manifest_specs: list[str], split_name: str, *, max_s1: int, max_s2: int, seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load supervision_eligible records from one or more manifests formatted as path[:data_root]."""
    all_s1: list[dict[str, Any]] = []
    all_s2: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    for spec in manifest_specs:
        if "::" in spec:
            m_str, root_str = spec.split("::", 1)
            m_path, root_override = Path(m_str), Path(root_str)
        else:
            m_path, root_override = Path(spec), None
        if not m_path.exists():
            continue
        raw = json.loads(m_path.read_text(encoding="utf-8"))
        recs = raw["records"]
        s1_c = 0
        s2_c = 0
        for r in recs:
            if r["split"] != split_name or not r["supervision_eligible"]:
                continue
            r_copy = dict(r)
            if root_override is not None:
                p = Path(r["path"])
                r_copy["_resolved_path"] = str(root_override / p.parent.parent.name / p.parent.name / p.name)
            else:
                r_copy["_resolved_path"] = r["path"]
            if r["task"] == "S1":
                all_s1.append(r_copy)
                s1_c += 1
            else:
                all_s2.append(r_copy)
                s2_c += 1
        sources.append({"manifest": str(m_path), "s1_eligible": s1_c, "s2_eligible": s2_c})

    rng = random.Random(seed)
    rng.shuffle(all_s1)
    rng.shuffle(all_s2)
    s1_sel = all_s1[:max_s1]
    s2_sel = all_s2[:max_s2]
    return s1_sel + s2_sel, {
        "split_name": split_name,
        "sources": sources,
        "n_s1_available": len(all_s1),
        "n_s2_available": len(all_s2),
        "n_s1_used": len(s1_sel),
        "n_s2_used": len(s2_sel),
        "unique_scenes_used": len(s1_sel) + len(s2_sel),
    }


def build_paired_pools(
    records: list[dict[str, Any]],
    reps: tuple[str, ...],
    *,
    windows_per_ep: int = 8,
    horizon: int = 5,
    delay_s: float = 0.040,
    jitter_max_s: float = 0.035,
    drop_prob: float = 0.35,
    seed: int = 501,
) -> dict[str, list[dict[str, Any]]]:
    """Build strictly paired pools across representations (identical async arrivals & windows)."""
    rng = random.Random(seed)
    pools: dict[str, list[dict[str, Any]]] = {r: [] for r in reps}
    d_ns = int(round(delay_s * NS_PER_S))
    for rec in records:
        pkts_clean, acts = load_packets_from_npz(rec["_resolved_path"])
        pkts_async = _re_timestamp_packets_async(
            pkts_clean, rng, delay_s=delay_s, jitter_max_s=jitter_max_s, drop_prob=drop_prob
        )
        force_clean = [
            (p.t_sample_ns, float(p.payload[0]))
            for p in pkts_clean
            if p.sensor == MOD_FORCE and p.valid and len(p.payload) >= 1
        ]
        ac_dec = acts["ac_decide_ns"]
        ac_cmd = acts["ac_cmd"]
        if len(ac_dec) < horizon + 4:
            continue
        cands = list(range(3, len(ac_dec) - horizon))
        rng.shuffle(cands)
        task_label = rec["task"]
        for idx in cands[:windows_per_ep]:
            t_dec_ns = int(ac_dec[idx])
            fut_vals = [fn for ts_ns, fn in force_clean if t_dec_ns < ts_ns <= t_dec_ns + 250_000_000]
            if fut_vals:
                fut_tgt = np.array([float(np.mean(fut_vals)) / 10.0, float(np.max(fut_vals)) / 10.0], dtype=np.float32)
            else:
                fut_tgt = np.zeros((2,), dtype=np.float32)
            tgt = np.zeros((horizon, 8), dtype=np.float32)
            for h_i in range(horizon):
                cv = ac_cmd[idx + h_i]
                if task_label == "S1":
                    tgt[h_i, 0] = float(cv[0]) * 10.0
                    tgt[h_i, 2] = float(cv[2]) / 0.0020
                else:
                    tgt[h_i, 0] = float(cv[0]) * 10.0
                    tgt[h_i, 1] = float(cv[1]) * 10.0
                    tgt[h_i, 2] = float(cv[2]) * 10.0
                    tgt[h_i, 4] = float(cv[4])
            for r in reps:
                toks, ts_s, pnow, _ = build_context_3d(
                    REP_MAP[r], pkts_async, t_dec_ns, d_ns, history_horizon_s=0.60, tau_f_n=1.25
                )
                pools[r].append({
                    "toks": np.array(toks, dtype=np.float32),
                    "times_s": np.array(ts_s, dtype=np.float32),
                    "pnow": np.array(pnow, dtype=np.float32),
                    "tgt": tgt,
                    "future_contact_tgt": fut_tgt,
                    "delay_s": delay_s,
                    "t_decide_s": t_dec_ns * 1e-9,
                    "task": task_label,
                })
    return pools


def _eval_ssl_val(
    model: nn.Module,
    recon_head: nn.Module,
    future_head: nn.Module,
    cache: PrestackedPoolTensorCache,
    *,
    bs: int = 32,
) -> dict[str, float]:
    model.eval()
    recon_head.eval()
    future_head.eval()
    rsq = rn = fsq = fn = 0.0
    n_ev = min(256, cache.n)
    saved = torch.random.get_rng_state()
    torch.manual_seed(9991)
    with torch.no_grad():
        for i in range(0, n_ev, bs):
            idxs = list(range(i, min(i + bs, n_ev)))
            b_clean, delays, fut_tgt = cache.gather(idxs)
            b_masked, mask = _make_masked_batch(b_clean, mask_prob=0.25)
            t_prop = b_clean.proprio_features.shape[1]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(b_masked, delta=delays)
                prop_h = model._gather_stream(out.hidden, out.stream, Stream.PROPRIO, t_prop)
                pr = recon_head(prop_h)
                pf = future_head(out.action_hidden[:, 0, :])
            dr = (pr.float()[mask] - b_clean.proprio_features.float()[mask]) ** 2
            rsq += float(dr.sum().item())
            rn += int(dr.numel())
            df = ((pf.float() - fut_tgt.float()) * 10.0) ** 2
            fsq += float(df.sum().item())
            fn += int(df.numel())
    torch.random.set_rng_state(saved)
    return {
        "masked_recon_mse": round(rsq / max(rn, 1.0), 6),
        "future_contact_rmse_n": round(float((fsq / max(fn, 1.0)) ** 0.5), 5),
    }


def _eval_action_val(model: nn.Module, cache: PrestackedPoolTensorCache, *, bs: int = 32) -> dict[str, float]:
    model.eval()
    n_ev = min(256, cache.n)
    cfm_sum = 0.0
    n_batches = 0
    sq_err = 0.0
    n_el = 0
    with torch.no_grad():
        for i in range(0, n_ev, bs):
            idxs = list(range(i, min(i + bs, n_ev)))
            b, delays, _ = cache.gather(idxs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = core.compute_opengen_training_loss(model, b, delta=delays)
                pred, _ = core.predict_opengen_chunks(model, b, delta_s=0.04, flow_steps=4, noise_scale=0.0)
            cfm_sum += float(loss.detach().item())
            n_batches += 1
            diff = (pred[:, 0, :, 2].float() - b.action_targets[:, 0, :, 2].float()) ** 2
            sq_err += float(diff.sum().item())
            n_el += int(diff.numel())
    return {
        "val_action_loss": round(cfm_sum / max(n_batches, 1), 5),
        "val_dz_rmse": round(float((sq_err / max(n_el, 1)) ** 0.5), 5),
    }


def _save_unit_ckpt(path: Path, model: nn.Module, meta: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "meta": meta,
    }, tmp)
    tmp.replace(path)
    return {"path": str(path), "name": path.name, "sha256": sha256_file(path), "bytes": int(path.stat().st_size)}


def run_pretrain(
    *,
    scale: str,
    arch: str,
    train_cache: PrestackedPoolTensorCache,
    dev_cache: PrestackedPoolTensorCache,
    steps: int,
    bs: int,
    lr: float,
    seed: int,
    device: torch.device,
    dyn_log_path: Path | None,
    deadline_epoch: float,
    ckpt_save_path: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], bool]:
    cfg = make_scaled_gen_config(scale, horizon=5)
    set_all_seeds(seed, device)
    model = core.build_lab_gen_model(cfg).to(device)
    recon_head = nn.Linear(cfg.trunk.d_model, cfg.proprio.feature_dim).to(device)
    future_head = nn.Linear(cfg.trunk.d_model, 2).to(device)
    opt_m = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    opt_a = torch.optim.AdamW(list(recon_head.parameters()) + list(future_head.parameters()), lr=lr, weight_decay=1e-2)

    rng = random.Random(seed)
    t0 = time.time()
    heldout_curve: list[dict[str, Any]] = []
    h0 = _eval_ssl_val(model, recon_head, future_head, dev_cache, bs=bs)
    heldout_curve.append({"step": 0, **h0})
    aborted = False
    torch.cuda.reset_peak_memory_stats(device)
    eval_every = max(100, steps // 5)
    last_loss = 0.0

    for st in range(steps):
        if st % 20 == 0:
            stop, reason = should_stop(deadline_epoch)
            if stop:
                print(f"[ssl:{scale}:{arch}] STOP triggered at step {st}: {reason}", flush=True)
                aborted = True
                break
        cur_lr = _cosine_lr(st, steps, lr)
        for pg in opt_m.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_a.param_groups:
            pg["lr"] = cur_lr

        model.train()
        recon_head.train()
        future_head.train()
        idxs = [rng.randrange(train_cache.n) for _ in range(bs)]
        b_clean, delays, fut_tgt = train_cache.gather(idxs)
        b_masked, mask = _make_masked_batch(b_clean, mask_prob=0.25)
        t_prop = b_clean.proprio_features.shape[1]

        opt_m.zero_grad(set_to_none=True)
        opt_a.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(b_masked, delta=delays)
            prop_h = model._gather_stream(out.hidden, out.stream, Stream.PROPRIO, t_prop)
            r_loss = F.mse_loss(recon_head(prop_h)[mask], b_clean.proprio_features[mask])
            f_loss = F.mse_loss(future_head(out.action_hidden[:, 0, :]).float(), fut_tgt.float())
            loss = r_loss + 0.5 * f_loss
        loss.backward()
        gn = _subsystem_grad_norms(model) if ((st + 1) % 50 == 0) else None
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(list(recon_head.parameters()) + list(future_head.parameters()), 1.0)
        opt_m.step()
        opt_a.step()
        last_loss = float(loss.detach().item())

        if not math.isfinite(last_loss):
            print(f"[ssl:{scale}:{arch}] NON-FINITE loss at step {st+1}!", flush=True)
            aborted = True
            break

        if dyn_log_path is not None and ((st + 1) % 50 == 0 or (st + 1) == steps):
            rec_row: dict[str, Any] = {
                "phase": "pretrain", "scale": scale, "arch": arch, "seed": seed,
                "step": st + 1, "lr": round(cur_lr, 7),
                "train_loss": round(last_loss, 5),
                "recon_loss": round(float(r_loss.detach().item()), 5),
                "fut_loss": round(float(f_loss.detach().item()), 5),
                "grad_norms": gn,
            }
            with dyn_log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec_row) + "\n")

        if (st + 1) % eval_every == 0 or (st + 1) == steps:
            hv = _eval_ssl_val(model, recon_head, future_head, dev_cache, bs=bs)
            heldout_curve.append({"step": st + 1, **hv})
            print(f"[ssl:{scale}:{arch}] s={st+1}/{steps} loss={last_loss:.5f} val={hv}", flush=True)

    peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ckpt_meta = None
    if ckpt_save_path is not None and not aborted:
        ckpt_meta = _save_unit_ckpt(ckpt_save_path, model, {"phase": "pretrain", "scale": scale, "arch": arch, "seed": seed, "steps": steps})
    meta = {
        "scale": scale, "arch": arch, "seed": seed, "steps_done": st + 1 if steps > 0 else 0,
        "steps_target": steps, "bs": bs, "final_loss": round(last_loss, 5),
        "peak_vram_mib": peak_mib, "wall_s": round(time.time() - t0, 1),
        "heldout_curve": heldout_curve, "ckpt": ckpt_meta, "aborted": aborted,
    }
    del model, recon_head, future_head, opt_m, opt_a
    torch.cuda.empty_cache()
    return sd, meta, aborted


def run_finetune_unit(
    *,
    scale: str,
    arch: str,
    mode: str,
    seed: int,
    pretrained_sd: dict[str, torch.Tensor] | None,
    train_cache: PrestackedPoolTensorCache,
    dev_cache: PrestackedPoolTensorCache,
    extrap_cache: PrestackedPoolTensorCache | None,
    steps: int,
    bs: int,
    lr: float,
    device: torch.device,
    n_eval_scenes: int,
    dyn_log_path: Path | None,
    deadline_epoch: float,
    track_stage_cl: bool = False,
    run_probes: bool = False,
    save_ckpt_path: Path | None = None,
) -> tuple[dict[str, Any], bool]:
    cfg = make_scaled_gen_config(scale, horizon=5)
    set_all_seeds(seed, device)
    model = core.build_lab_gen_model(cfg).to(device)
    if mode != "random_init_finetune":
        assert pretrained_sd is not None
        model.load_state_dict(pretrained_sd, strict=True)
    if mode == "pretrained_frozen_trunk":
        for p in model.trunk.parameters():
            p.requires_grad = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-3)

    # Identical batch sequence across modes & architectures for exact pairing per seed!
    b_rng = random.Random(seed * 709)
    sc_rng = random.Random(seed * 333 + 999)
    ev_scenes = [_sample_s1_scene(sc_rng, f"e9_{scale}_{seed}_{i:02d}", "heldout_extrap", seed * 100 + i) for i in range(n_eval_scenes)]
    dev_rng = random.Random(seed * 333 + 111)
    dev_scenes = [_sample_s1_scene(dev_rng, f"e9d_{scale}_{seed}_{i:02d}", "dev_seen", seed * 200 + i) for i in range(min(16, n_eval_scenes))]

    t0 = time.time()
    eval_every = max(100, steps // 4)
    val_curve: list[dict[str, Any]] = []
    stage_cl_curve: list[dict[str, Any]] = []
    aborted = False
    last_loss = 0.0
    rep_full = REP_MAP[arch]
    if track_stage_cl:
        cl0_d = eval_s1_mujoco_batched(dev_scenes, policy_name=rep_full, model=model, cfg=cfg, rep=rep_full, device=device, delay_s=0.04, jitter_max_s=0.035, drop_prob=0.35, seed=seed + 10)
        cl0_e = eval_s1_mujoco_batched(ev_scenes[:16], policy_name=rep_full, model=model, cfg=cfg, rep=rep_full, device=device, delay_s=0.04, jitter_max_s=0.035, drop_prob=0.35, seed=seed + 20)
        stage_cl_curve.append({"step": 0, "pct": 0, "dev_rmse": cl0_d["force_rmse_n"], "extrap_rmse": cl0_e["force_rmse_n"]})

    for st in range(steps):
        if st % 20 == 0:
            stop, reason = should_stop(deadline_epoch)
            if stop:
                print(f"[ft:{scale}:{arch}:{mode}:s{seed}] STOP at {st}: {reason}", flush=True)
                aborted = True
                break
        cur_lr = _cosine_lr(st, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        idxs = [b_rng.randrange(train_cache.n) for _ in range(bs)]
        b, delays, _ = train_cache.gather(idxs)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = core.compute_opengen_training_loss(model, b, delta=delays)
        loss.backward()
        gn = _subsystem_grad_norms(model) if ((st + 1) % 50 == 0) else None
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        last_loss = float(loss.detach().item())
        if not math.isfinite(last_loss):
            print(f"[ft:{scale}:{arch}:{mode}:s{seed}] NON-FINITE loss at {st+1}!", flush=True)
            aborted = True
            break

        if dyn_log_path is not None and ((st + 1) % 50 == 0 or (st + 1) == steps):
            rec: dict[str, Any] = {
                "phase": "finetune", "scale": scale, "arch": arch, "mode": mode, "seed": seed,
                "step": st + 1, "lr": round(cur_lr, 7), "train_loss": round(last_loss, 5), "grad_norms": gn,
            }
            if (st + 1) % eval_every == 0 or (st + 1) == steps:
                vd = _eval_action_val(model, dev_cache, bs=bs)
                ve = _eval_action_val(model, extrap_cache, bs=bs) if extrap_cache else None
                mstat = compute_modality_norms_and_erank(model, dev_cache, n_samples=192, bs=bs)
                rec.update({
                    "dev_val": vd,
                    "extrap_val": ve,
                    "gen_gap": round(vd["val_action_loss"] - last_loss, 5),
                    "modality_stats": mstat,
                })
                val_curve.append({"step": st + 1, "train_loss": round(last_loss, 5), **vd, "gen_gap": rec["gen_gap"]})
                if track_stage_cl:
                    cld = eval_s1_mujoco_batched(dev_scenes, policy_name=rep_full, model=model, cfg=cfg, rep=rep_full, device=device, delay_s=0.04, jitter_max_s=0.035, drop_prob=0.35, seed=seed + 10)
                    cle = eval_s1_mujoco_batched(ev_scenes[:16], policy_name=rep_full, model=model, cfg=cfg, rep=rep_full, device=device, delay_s=0.04, jitter_max_s=0.035, drop_prob=0.35, seed=seed + 20)
                    stage_cl_curve.append({
                        "step": st + 1, "pct": int(round(100.0 * (st + 1) / steps)),
                        "dev_rmse": cld["force_rmse_n"], "extrap_rmse": cle["force_rmse_n"],
                    })
            with dyn_log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec) + "\n")

    final_val = _eval_action_val(model, dev_cache, bs=bs)
    final_extrap = _eval_action_val(model, extrap_cache, bs=bs) if extrap_cache else None

    cond_res: dict[str, Any] = {}
    if not aborted:
        model.eval()
        for cname, d_s, jit_s, drop_p, f_hz in EVAL_CONDS:
            cond_res[cname] = eval_s1_mujoco_batched(
                ev_scenes, policy_name=rep_full, model=model, cfg=cfg, rep=rep_full,
                device=device, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p,
                force_hz=f_hz, seed=seed + 200,
            )

    probe_res = None
    ablation_res = None
    mod_stats_final = None
    if run_probes and not aborted:
        mod_stats_final = compute_modality_norms_and_erank(model, dev_cache, n_samples=256, bs=bs)
        probe_res = run_layerwise_timescale_probes(model, dev_cache, n_samples=min(512, dev_cache.n), bs=bs)
        ablation_res = run_offline_modality_and_timestamp_ablations(model, extrap_cache or dev_cache, n_samples=256, bs=bs)

    ckpt_meta = None
    if save_ckpt_path is not None and not aborted:
        ckpt_meta = _save_unit_ckpt(
            save_ckpt_path, model,
            {"scale": scale, "arch": arch, "mode": mode, "seed": seed, "steps": steps, "rep": rep_full},
        )

    out = {
        "scale": scale, "arch": arch, "mode": mode, "seed": seed,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "steps": steps, "bs": bs, "final_train_loss": round(last_loss, 5),
        "dev_val": final_val, "extrap_val": final_extrap,
        "val_curve": val_curve,
        "stage_closed_loop_curve": stage_cl_curve,
        "closed_loop_3d": cond_res,
        "modality_stats_final": mod_stats_final,
        "timescale_probes": probe_res,
        "counterfactual_ablations": ablation_res,
        "ckpt": ckpt_meta,
        "wall_s": round(time.time() - t0, 1),
        "aborted": aborted,
    }
    del model, opt
    torch.cuda.empty_cache()
    return out, aborted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True, help="List of manifest.json[::data_root_override]")
    parser.add_argument("--out-dir", type=Path, default=Path(r"C:\opengen_exp009\out_exp009"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\opengen_exp009\ckpts"))
    parser.add_argument("--scales", nargs="+", default=["medium", "xl_15m", "xl_30m"])
    parser.add_argument("--archs", nargs="+", default=["B", "C", "D"])
    parser.add_argument("--modes", nargs="+", default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503, 504, 505])
    parser.add_argument("--max-s1-train", type=int, default=1600)
    parser.add_argument("--max-s2-train", type=int, default=800)
    parser.add_argument("--windows-per-ep", type=int, default=8)
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--finetune-steps", type=int, default=400)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-eval-scenes", type=int, default=24)
    parser.add_argument("--iso-b-mult", type=float, default=0.0, help="If >1.0, also run B_iso_compute with mult*steps")
    parser.add_argument("--deadline-epoch", type=float, default=1797945305.0)
    parser.add_argument("--tag", type=str, default="arch_scaling_main")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_file = args.out_dir / f"{args.tag}_results.json"
    dyn_log = args.out_dir / f"training_dynamics_{args.tag}.jsonl"

    results: dict[str, Any] = (
        json.loads(state_file.read_text(encoding="utf-8"))
        if state_file.exists()
        else {"tag": args.tag, "units": {}, "pretrains": {}, "pool_meta": {}}
    )
    if "units" not in results:
        results["units"] = {}
    if "pretrains" not in results:
        results["pretrains"] = {}

    tr_recs, tr_meta = load_combined_records(args.manifests, "train_seen", max_s1=args.max_s1_train, max_s2=args.max_s2_train, seed=501)
    dv_recs, dv_meta = load_combined_records(args.manifests, "dev_seen", max_s1=128, max_s2=64, seed=601)
    ex_recs, ex_meta = load_combined_records(args.manifests, "heldout_extrap", max_s1=128, max_s2=64, seed=701)
    results["pool_meta"] = {"train": tr_meta, "dev": dv_meta, "extrap": ex_meta}
    atomic_write_json(state_file, results)
    print(f"[{args.tag}] train={tr_meta['unique_scenes_used']} dev={dv_meta['unique_scenes_used']} extrap={ex_meta['unique_scenes_used']}", flush=True)

    reps_needed = tuple(dict.fromkeys(args.archs))
    print(f"[{args.tag}] Building paired pools for {reps_needed}...", flush=True)
    tr_pools = build_paired_pools(tr_recs, reps_needed, windows_per_ep=args.windows_per_ep, seed=501)
    dv_pools = build_paired_pools(dv_recs, reps_needed, windows_per_ep=4, seed=601)
    ex_pools = build_paired_pools(ex_recs, reps_needed, windows_per_ep=4, seed=701)

    for scale in args.scales:
        bs_use = args.bs if scale != "xxl_100m" else min(args.bs, 16)
        cfg = make_scaled_gen_config(scale, horizon=5)
        pre_steps = args.pretrain_steps if scale != "xxl_100m" else min(args.pretrain_steps, 800)
        ft_steps = args.finetune_steps if scale != "xxl_100m" else min(args.finetune_steps, 350)
        sc_seeds = args.seeds if scale != "xxl_100m" else args.seeds[:3]

        for arch in args.archs:
            stop, reason = should_stop(args.deadline_epoch)
            if stop:
                print(f"[{args.tag}] Stopping before {scale}:{arch}: {reason}", flush=True)
                atomic_write_json(state_file, results)
                return

            tr_cache = PrestackedPoolTensorCache(cfg, tr_pools[arch], device, on_gpu=True)
            dv_cache = PrestackedPoolTensorCache(cfg, dv_pools[arch], device, on_gpu=True)
            ex_cache = PrestackedPoolTensorCache(cfg, ex_pools[arch], device, on_gpu=True)

            # 1. Pretrain (shared across seeds for fixed scale+arch to keep compute budget bounded & reproducible)
            need_pre = any(m != "random_init_finetune" for m in args.modes)
            pre_key = f"{scale}__{arch}"
            pre_ckpt = args.ckpt_dir / f"{args.tag}_pre_{pre_key}.pt"
            pre_sd: dict[str, torch.Tensor] | None = None
            if need_pre:
                if pre_key in results["pretrains"] and pre_ckpt.exists():
                    pl = torch.load(pre_ckpt, map_location="cpu", weights_only=False)
                    pre_sd = pl["model_state_dict"]
                    print(f"[{args.tag}] Loaded cached pretrain {pre_key}", flush=True)
                else:
                    pre_sd, pre_meta, aborted = run_pretrain(
                        scale=scale, arch=arch, train_cache=tr_cache, dev_cache=dv_cache,
                        steps=pre_steps, bs=bs_use, lr=args.lr, seed=501, device=device,
                        dyn_log_path=dyn_log, deadline_epoch=args.deadline_epoch,
                        ckpt_save_path=pre_ckpt,
                    )
                    results["pretrains"][pre_key] = pre_meta
                    atomic_write_json(state_file, results)
                    if aborted:
                        return

            # 2. Paired finetune modes x seeds
            for sd in sc_seeds:
                for mode in args.modes:
                    ukey = f"{scale}__{arch}__{mode}__s{sd}"
                    if ukey in results["units"]:
                        continue
                    stop, reason = should_stop(args.deadline_epoch)
                    if stop:
                        print(f"[{args.tag}] Stopping before {ukey}: {reason}", flush=True)
                        atomic_write_json(state_file, results)
                        return
                    is_s501 = (sd == sc_seeds[0])
                    save_p = args.ckpt_dir / f"{args.tag}_{ukey}.pt"
                    ures, aborted = run_finetune_unit(
                        scale=scale, arch=arch, mode=mode, seed=sd, pretrained_sd=pre_sd,
                        train_cache=tr_cache, dev_cache=dv_cache, extrap_cache=ex_cache,
                        steps=ft_steps, bs=bs_use, lr=args.lr, device=device,
                        n_eval_scenes=args.n_eval_scenes, dyn_log_path=dyn_log,
                        deadline_epoch=args.deadline_epoch,
                        track_stage_cl=(is_s501 and arch == "C" and mode == "pretrained_finetune"),
                        run_probes=(is_s501 and arch in ("C", "D") and mode in ("pretrained_finetune", "random_init_finetune")),
                        save_ckpt_path=save_p,
                    )
                    results["units"][ukey] = ures
                    atomic_write_json(state_file, results)
                    prim = ures["closed_loop_3d"].get("delay_40ms_jitter35ms_drop35pct", {}).get("force_rmse_n")
                    print(f"[{args.tag}] DONE {ukey} | prim_rmse={prim} | val={ures['dev_val']['val_action_loss']} | wall={ures['wall_s']}s", flush=True)
                    if aborted:
                        return

            # 3. Optional iso-compute control for B
            if arch == "B" and args.iso_b_mult > 1.01 and scale in ("xl_15m", "xl_30m"):
                iso_pre_steps = int(round(pre_steps * args.iso_b_mult))
                iso_ft_steps = int(round(ft_steps * args.iso_b_mult))
                iso_pre_key = f"{scale}__B_iso"
                iso_pre_ckpt = args.ckpt_dir / f"{args.tag}_pre_{iso_pre_key}.pt"
                iso_sd = None
                if iso_pre_key in results["pretrains"] and iso_pre_ckpt.exists():
                    iso_sd = torch.load(iso_pre_ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
                else:
                    iso_sd, iso_meta, aborted = run_pretrain(
                        scale=scale, arch="B", train_cache=tr_cache, dev_cache=dv_cache,
                        steps=iso_pre_steps, bs=bs_use, lr=args.lr, seed=501, device=device,
                        dyn_log_path=dyn_log, deadline_epoch=args.deadline_epoch,
                        ckpt_save_path=iso_pre_ckpt,
                    )
                    results["pretrains"][iso_pre_key] = iso_meta
                    atomic_write_json(state_file, results)
                    if aborted:
                        return
                for sd in sc_seeds:
                    ukey = f"{scale}__B_iso__pretrained_finetune__s{sd}"
                    if ukey in results["units"]:
                        continue
                    stop, reason = should_stop(args.deadline_epoch)
                    if stop:
                        return
                    save_p = args.ckpt_dir / f"{args.tag}_{ukey}.pt"
                    ures, aborted = run_finetune_unit(
                        scale=scale, arch="B", mode="pretrained_finetune", seed=sd, pretrained_sd=iso_sd,
                        train_cache=tr_cache, dev_cache=dv_cache, extrap_cache=ex_cache,
                        steps=iso_ft_steps, bs=bs_use, lr=args.lr, device=device,
                        n_eval_scenes=args.n_eval_scenes, dyn_log_path=dyn_log,
                        deadline_epoch=args.deadline_epoch, save_ckpt_path=save_p,
                    )
                    ures["arch"] = "B_iso"
                    ures["iso_mult"] = args.iso_b_mult
                    results["units"][ukey] = ures
                    atomic_write_json(state_file, results)
                    print(f"[{args.tag}] DONE {ukey} (mult={args.iso_b_mult})", flush=True)
                    if aborted:
                        return

            del tr_cache, dv_cache, ex_cache
            torch.cuda.empty_cache()

    (args.out_dir / f"{args.tag}.done.json").write_text(
        json.dumps({"tag": args.tag, "n_units": len(results["units"]), "n_pretrains": len(results["pretrains"])}, indent=2),
        encoding="utf-8",
    )
    print(f"[{args.tag}] ALL DONE units={len(results['units'])}", flush=True)


if __name__ == "__main__":
    main()
