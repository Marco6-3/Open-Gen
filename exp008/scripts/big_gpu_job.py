"""Big-GPU (H100 / A100 / G4) 4-stage causal scaling pipeline on real stage2_2048 3D MuJoCo data.

Strictly refuses L4 / T4 devices. Stages controlled by ``EXP008_BIG_STAGE``:
  - ``1_bench200``: builds & caches full ``train_seen`` (768 S1 + 658 S2 x 12) and episode-disjoint
    ``dev_seen`` (64 S1 + 32 S2 x 6) pools for ``C_native_async_timestamps`` with strictly separate
    future-contact targets; benchmarks 200 steps on ``xl_15m`` (17.3M), 50 probe steps on ``xl_30m``
    (32.7M), and 50 probe steps on ``xxl_100m`` (97.3M, if VRAM >= 22 GB), plus bs=1 latency/MACs.
  - ``2_pretrain_and_eval``: ``xl_15m`` 1,500-step causal masked-event + future-contact pretraining
    (saving real ``.pt`` checkpoint at step 1000 with separate ``opt_model`` / ``opt_aux``) + 3-seed
    paired finetune controls vs random-init & frozen-trunk on real 3D Panda MuJoCo S1 closed loop.
  - ``3_xl30m_scaling``: ``xl_30m`` 1,500-step causal pretraining (saving real ``.pt`` checkpoint
    at step 1500) + 3-seed paired controls + explicit ``scale_to_100m_decision`` gate.
  - ``4_xxl100m_or_diagnostics``: runs ``xxl_100m`` (97.3M, 1,200 pretrain + 3x3x400 finetune) ONLY
    if ``scale_to_100m_decision['approved']`` is True; always runs decoupled 0/10/20 ms spinal reflex
    delay eval, failure-mode attribution, removes temp cache, writes ``big_scaling_summary.json``
    and ``SHA256SUMS.txt``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from open_gen.gen_model import Stream

WS = Path(__file__).resolve().parents[2]
CACHE = Path(os.environ.get("EXP008_CACHE_DIR", "/content/open_gen_cache")).resolve()
OUTPUT = Path(os.environ.get("EXP008_BIG_OUT", "/content/exp008_big_out")).resolve()
REP_C = "C_native_async_timestamps"
DEFAULT_EVAL_CONDS = (
    ("delay_40ms_jitter35ms_drop35pct", 0.040, 0.035, 0.35, 100.0),
    ("delay_240ms", 0.240, 0.0, 0.0, 100.0),
    ("hz200_delay40ms_j25_d25", 0.040, 0.025, 0.25, 200.0),
)
CKPT_XL15_NAME = "big_real_ckpt_xl15m_C_step1000_v1.pt"
CKPT_XL30_NAME = "big_real_ckpt_xl30m_C_step1500_v1.pt"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _write_sha256_manifest(out: Path) -> int:
    sums = [
        f"{_sha256(p)}  {p.relative_to(out).as_posix()}"
        for p in sorted(out.rglob("*"))
        if p.is_file()
        and p.name != "SHA256SUMS.txt"
        and not p.name.startswith("_")
        and not p.name.endswith(".tmp")
    ]
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return len(sums)


def _make_masked_causal_batch(
    b_clean: Any,
    *,
    mask_prob: float = 0.25,
) -> tuple[Any, torch.Tensor]:
    """Mask pre-decision live proprio events and zero targets so zero future info enters model."""
    pf = b_clean.proprio_features
    valid_tok = pf[..., 30] > 0.5  # live valid flag in timing_3d._encode_packet_token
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


def _eval_ssl_heldout(
    model: nn.Module,
    recon_head: nn.Module,
    future_head: nn.Module,
    cfg: Any,
    eval_pool: list[dict[str, Any]],
    device: torch.device,
    *,
    bs: int = 32,
    use_bf16: bool = True,
) -> dict[str, float]:
    """Evaluate causal masked-event MSE and future-contact RMSE (N) on episode-disjoint dev_seen."""
    from exp008.gpu_runner import _collate

    model.eval()
    recon_head.eval()
    future_head.eval()
    recon_sq = 0.0
    recon_n = 0
    fut_sq = 0.0
    fut_n = 0
    sample = eval_pool[: min(256, len(eval_pool))]
    saved_rng = torch.random.get_rng_state()
    torch.manual_seed(9991)
    with torch.no_grad():
        for i in range(0, len(sample), bs):
            items = sample[i : i + bs]
            b_clean, _ = _collate(cfg, items, device)
            fut_tgt = torch.tensor(
                np.stack([it["future_contact_tgt"] for it in items]),
                device=device,
                dtype=torch.float32,
            )
            b_masked, mask = _make_masked_causal_batch(b_clean, mask_prob=0.25)
            delta = torch.full((len(items),), 0.04, device=device)
            t_prop = b_clean.proprio_features.shape[1]
            if use_bf16 and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(b_masked, delta=delta)
                    prop_h = model._gather_stream(out.hidden, out.stream, Stream.PROPRIO, t_prop)
                    pred_r = recon_head(prop_h)
                    pred_f = future_head(out.action_hidden[:, 0, :])
            else:
                out = model(b_masked, delta=delta)
                prop_h = model._gather_stream(out.hidden, out.stream, Stream.PROPRIO, t_prop)
                pred_r = recon_head(prop_h)
                pred_f = future_head(out.action_hidden[:, 0, :])
            diff_r = (pred_r.float()[mask] - b_clean.proprio_features.float()[mask]) ** 2
            recon_sq += float(diff_r.sum().item())
            recon_n += int(diff_r.numel())
            diff_f = ((pred_f.float() - fut_tgt.float()) * 10.0) ** 2
            fut_sq += float(diff_f.sum().item())
            fut_n += int(diff_f.numel())
    torch.random.set_rng_state(saved_rng)
    return {
        "masked_recon_mse": round(recon_sq / max(recon_n, 1), 6),
        "future_contact_rmse_n": round(float((fut_sq / max(fut_n, 1)) ** 0.5), 5),
    }


def run_causal_pretrain_and_controls(
    *,
    scale: str,
    train_pool: list[dict[str, Any]],
    dev_pool: list[dict[str, Any]],
    pretrain_steps: int,
    finetune_steps: int,
    bs: int,
    device: torch.device,
    ckpt_path: Path | None = None,
    ckpt_save_step: int | None = None,
    seeds: tuple[int, ...] = (501, 502, 503),
    n_eval_scenes: int = 24,
    eval_conds: tuple[tuple[str, float, float, float, float], ...] = DEFAULT_EVAL_CONDS,
    eval_interval: int = 300,
    lr: float = 3e-4,
    use_bf16: bool = True,
    run_closed_loop: bool = True,
) -> dict[str, Any]:
    """Run strictly causal self-supervised pretraining (two optimizers) + paired downstream controls."""
    import opengen_lab.gen_core as core
    from exp008.gpu_runner import _collate, make_scaled_gen_config
    from exp008.mujoco_3d_closed_loop import (
        _save_real_pt_checkpoint,
        eval_s1_mujoco_batched,
    )
    from exp008.mujoco_envs import _sample_s1_scene

    t0 = time.time()
    cfg = make_scaled_gen_config(scale, horizon=5)
    torch.manual_seed(501)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(501)
    model = core.build_lab_gen_model(cfg).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    d_model = cfg.trunk.d_model
    p_dim = cfg.proprio.feature_dim
    recon_head = nn.Linear(d_model, p_dim).to(device)
    future_head = nn.Linear(d_model, 2).to(device)

    # Separate optimizers so opt_model.state_dict() matches model.parameters() exactly on .pt restore!
    opt_model = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    opt_aux = torch.optim.AdamW(
        list(recon_head.parameters()) + list(future_head.parameters()),
        lr=lr,
        weight_decay=1e-2,
    )

    rng = random.Random(501)
    heldout_curve: list[dict[str, Any]] = []
    if dev_pool:
        h0 = _eval_ssl_heldout(model, recon_head, future_head, cfg, dev_pool, device, bs=bs, use_bf16=use_bf16)
        heldout_curve.append({"step": 0, **h0})
        print(f"[{scale}-ssl] step=0/{pretrain_steps} heldout={h0}", flush=True)

    probe_batch, _ = _collate(cfg, (dev_pool or train_pool)[: min(4, len(dev_pool or train_pool))], device)
    ckpt_meta: dict[str, Any] | None = None
    save_at = ckpt_save_step if ckpt_save_step is not None else pretrain_steps
    pre_losses: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for st in range(pretrain_steps):
        model.train()
        recon_head.train()
        future_head.train()
        items = [train_pool[rng.randrange(len(train_pool))] for _ in range(bs)]
        b_clean, _ = _collate(cfg, items, device)
        fut_tgt = torch.tensor(
            np.stack([it["future_contact_tgt"] for it in items]),
            device=device,
            dtype=torch.float32,
        )
        b_masked, mask = _make_masked_causal_batch(b_clean, mask_prob=0.25)
        delta = torch.full((bs,), 0.04, device=device)
        t_prop = b_clean.proprio_features.shape[1]

        opt_model.zero_grad(set_to_none=True)
        opt_aux.zero_grad(set_to_none=True)
        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(b_masked, delta=delta)
                prop_h = model._gather_stream(out.hidden, out.stream, Stream.PROPRIO, t_prop)
                recon_loss = F.mse_loss(recon_head(prop_h)[mask], b_clean.proprio_features[mask])
                fut_loss = F.mse_loss(future_head(out.action_hidden[:, 0, :]).float(), fut_tgt)
                loss = recon_loss + 0.5 * fut_loss
        else:
            out = model(b_masked, delta=delta)
            prop_h = model._gather_stream(out.hidden, out.stream, Stream.PROPRIO, t_prop)
            recon_loss = F.mse_loss(recon_head(prop_h)[mask], b_clean.proprio_features[mask])
            fut_loss = F.mse_loss(future_head(out.action_hidden[:, 0, :]).float(), fut_tgt)
            loss = recon_loss + 0.5 * fut_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(list(recon_head.parameters()) + list(future_head.parameters()), 1.0)
        opt_model.step()
        opt_aux.step()

        l_val = float(loss.detach().item())
        if st >= max(0, pretrain_steps - 40):
            pre_losses.append(l_val)
        if (st + 1) % 100 == 0:
            print(
                f"[{scale}-ssl] step={st + 1}/{pretrain_steps} loss={l_val:.5f} "
                f"recon={float(recon_loss.detach()):.5f} fut={float(fut_loss.detach()):.5f}",
                flush=True,
            )
        if ckpt_path is not None and (st + 1) == save_at:
            ckpt_meta = _save_real_pt_checkpoint(
                ckpt_path,
                task=f"big_{scale}_causal_ssl_C",
                scale=scale,
                horizon=5,
                seed=501,
                step=st + 1,
                lr=lr,
                model=model,
                opt=opt_model,
                probe_batch=probe_batch,
                cfg=cfg,
                device=device,
                delta_s=0.04,
            )
            print(f"[{scale}-ckpt] saved {ckpt_meta['name']} bytes={ckpt_meta['bytes']}", flush=True)
        if dev_pool and ((st + 1) % eval_interval == 0 or (st + 1) == pretrain_steps):
            hm = _eval_ssl_heldout(model, recon_head, future_head, cfg, dev_pool, device, bs=bs, use_bf16=use_bf16)
            heldout_curve.append({"step": st + 1, **hm})
            print(f"[{scale}-ssl] step={st + 1}/{pretrain_steps} heldout={hm}", flush=True)

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0
    )
    pretrained_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    del opt_model, opt_aux, recon_head, future_head, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    modes = ("pretrained_finetune", "random_init_finetune", "pretrained_frozen_trunk")
    per_seed: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}
    ft_steps_total = 0
    closed_loop_eps = 0
    eb, _ = _collate(cfg, (dev_pool or train_pool)[: min(128, len(dev_pool or train_pool))], device)

    for sd in seeds:
        sc_rng = random.Random(sd * 333 + 999)
        ev_scenes = [
            _sample_s1_scene(sc_rng, f"{scale}_{sd}_{i:02d}", "heldout_extrap", sd * 100 + i)
            for i in range(n_eval_scenes)
        ]
        # Identical batch sequence across all 3 modes for strict paired comparison
        batch_rng = random.Random(sd * 709)
        ft_indices = [[batch_rng.randrange(len(train_pool)) for _ in range(bs)] for _ in range(finetune_steps)]

        for mode in modes:
            torch.manual_seed(sd)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(sd)
            m = core.build_lab_gen_model(cfg).to(device)
            if mode != "random_init_finetune":
                m.load_state_dict(pretrained_sd)
            if mode == "pretrained_frozen_trunk":
                for p in m.trunk.parameters():
                    p.requires_grad = False
            o = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=1e-3)
            m.train()
            last_ft_loss = 0.0
            for st in range(finetune_steps):
                items = [train_pool[idx] for idx in ft_indices[st]]
                b, _ = _collate(cfg, items, device)
                o.zero_grad(set_to_none=True)
                if use_bf16 and device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, _ = core.compute_opengen_training_loss(m, b)
                else:
                    loss, _ = core.compute_opengen_training_loss(m, b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                o.step()
                ft_steps_total += 1
                last_ft_loss = float(loss.detach().item())
                if (st + 1) % max(100, finetune_steps // 2) == 0:
                    print(f"[{scale}-ft] seed={sd} mode={mode} step={st + 1}/{finetune_steps} loss={last_ft_loss:.5f}", flush=True)

            m.eval()
            with torch.no_grad():
                pred, _ = core.predict_opengen_chunks(m, eb, delta_s=0.04, flow_steps=4, noise_scale=0.0)
                offline_rmse = float(torch.sqrt(torch.mean((pred[:, 0, :, 2] - eb.action_targets[:, 0, :, 2]) ** 2)).item())
            cond_res: dict[str, Any] = {}
            if run_closed_loop:
                for cname, d_s, jit_s, drop_p, f_hz in eval_conds:
                    cond_res[cname] = eval_s1_mujoco_batched(
                        ev_scenes,
                        policy_name=REP_C,
                        model=m,
                        cfg=cfg,
                        rep=REP_C,
                        device=device,
                        delay_s=d_s,
                        jitter_max_s=jit_s,
                        drop_prob=drop_p,
                        force_hz=f_hz,
                        seed=sd + 200,
                    )
                    closed_loop_eps += n_eval_scenes
            per_seed[mode].append({
                "seed": sd,
                "final_ft_loss": round(last_ft_loss, 5),
                "offline_action_rmse": round(offline_rmse, 5),
                "closed_loop_3d_mujoco": cond_res,
            })
            del m, o
            if device.type == "cuda":
                torch.cuda.empty_cache()

    agg: dict[str, Any] = {}
    for mode in modes:
        rows = per_seed[mode]
        cond_agg: dict[str, Any] = {}
        if run_closed_loop:
            for cname, *_ in eval_conds:
                rmses = [r["closed_loop_3d_mujoco"][cname]["force_rmse_n"] for r in rows]
                unresps = [r["closed_loop_3d_mujoco"][cname]["unresponsive_rate"] for r in rows]
                overs = [r["closed_loop_3d_mujoco"][cname]["overload_rate"] for r in rows]
                peaks = [r["closed_loop_3d_mujoco"][cname]["peak_force_n"] for r in rows]
                cond_agg[cname] = {
                    "force_rmse_n_mean": round(float(np.mean(rmses)), 4),
                    "force_rmse_n_per_seed": [round(float(x), 4) for x in rmses],
                    "unresponsive_rate_mean": round(float(np.mean(unresps)), 4),
                    "overload_rate_mean": round(float(np.mean(overs)), 4),
                    "peak_force_n_mean": round(float(np.mean(peaks)), 4),
                }
        agg[mode] = {
            "offline_action_rmse_mean": round(float(np.mean([r["offline_action_rmse"] for r in rows])), 5),
            "conditions": cond_agg,
            "per_seed": rows,
        }

    return {
        "scale": scale,
        "parameters": n_params,
        "batch_size": bs,
        "pretrain_steps": pretrain_steps,
        "finetune_steps_per_run": finetune_steps,
        "finetune_steps_total": ft_steps_total,
        "measured_train_steps_total": pretrain_steps + ft_steps_total,
        "closed_loop_episodes": closed_loop_eps,
        "pretrain_final40_loss": round(float(np.mean(pre_losses)), 5) if pre_losses else None,
        "peak_vram_mib": peak_vram_mib,
        "heldout_curve": heldout_curve,
        "saved_checkpoint": ckpt_meta,
        "comparisons": agg,
        "wall_s": round(time.time() - t0, 1),
    }


def _evaluate_scale_to_100m_gate(
    *,
    vram_total_mib: float,
    bench_rep: dict[str, Any],
    xl30_rep: dict[str, Any],
) -> dict[str, Any]:
    """Gate xxl_100m strictly per EXP008.md: VRAM, throughput, heldout curve & stable gain."""
    vram_ok = vram_total_mib >= 22000.0
    p100 = bench_rep.get("probes", {}).get("xxl_100m", {})
    throughput_ok = bool(p100.get("ok")) and float(p100.get("steps_per_sec", 0.0)) > 0.2
    curve = xl30_rep.get("heldout_curve", [])
    heldout_curve_ok = (
        len(curve) >= 2
        and curve[-1]["masked_recon_mse"] < curve[0]["masked_recon_mse"]
        and curve[-1]["future_contact_rmse_n"] <= curve[0]["future_contact_rmse_n"]
    )
    prim = "delay_40ms_jitter35ms_drop35pct"
    pre_rows = xl30_rep["comparisons"]["pretrained_finetune"]["conditions"][prim]["force_rmse_n_per_seed"]
    rnd_rows = xl30_rep["comparisons"]["random_init_finetune"]["conditions"][prim]["force_rmse_n_per_seed"]
    pre_mean = float(np.mean(pre_rows))
    rnd_mean = float(np.mean(rnd_rows))
    wins = sum(1 for a, b in zip(pre_rows, rnd_rows) if a < b)
    pretrain_gain_stable = (pre_mean < rnd_mean) and (wins >= 2)
    reasons = []
    if not vram_ok:
        reasons.append(f"vram_total_mib={vram_total_mib} < 22000")
    if not throughput_ok:
        reasons.append(f"xxl_100m probe not ok or too slow: {p100}")
    if not heldout_curve_ok:
        reasons.append("xl_30m heldout curve did not monotonically improve both recon and future contact")
    if not pretrain_gain_stable:
        reasons.append(f"xl_30m pretrain gain unstable (pre_mean={pre_mean:.4f} vs rnd_mean={rnd_mean:.4f}, wins={wins}/3)")
    return {
        "approved": bool(vram_ok and throughput_ok and heldout_curve_ok and pretrain_gain_stable),
        "vram_ok": vram_ok,
        "throughput_ok": throughput_ok,
        "heldout_curve_ok": heldout_curve_ok,
        "pretrain_gain_stable": pretrain_gain_stable,
        "xl30m_primary_pre_minus_rnd_n": round(pre_mean - rnd_mean, 4),
        "xl30m_primary_wins_vs_rnd": f"{wins}/{len(pre_rows)}",
        "reasons": reasons,
    }


def _probe_scale(
    scale: str,
    train_pool: list[dict[str, Any]],
    device: torch.device,
    *,
    steps: int,
    bs: int,
) -> dict[str, Any]:
    import opengen_lab.gen_core as core
    from exp008.gpu_runner import (
        _collate,
        _measure_inference_latency,
        make_scaled_gen_config,
    )
    from exp008.mujoco_3d_closed_loop import estimate_macs

    cfg = make_scaled_gen_config(scale, horizon=5)
    try:
        model = core.build_lab_gen_model(cfg).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        rng = random.Random(501)
        torch.cuda.reset_peak_memory_stats(device)
        tb = time.perf_counter()
        model.train()
        last_loss = 0.0
        for st in range(steps):
            items = [train_pool[rng.randrange(len(train_pool))] for _ in range(bs)]
            b, _ = _collate(cfg, items, device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = core.compute_opengen_training_loss(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.detach().item())
            if (st + 1) % 50 == 0 or (st + 1) == steps:
                print(f"[big-probe:{scale}] step={st + 1}/{steps} loss={last_loss:.5f}", flush=True)
        torch.cuda.synchronize()
        dt_s = time.perf_counter() - tb
        peak_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        lat = _measure_inference_latency(model, cfg, seq_len=114, device=device, n_iters=20)
        macs = estimate_macs(cfg, seq_len=114)
        del model, opt
        torch.cuda.empty_cache()
        return {
            "ok": True,
            "scale": scale,
            "parameters": n_params,
            "batch_size": bs,
            "measured_steps": steps,
            "steps_per_sec": round(steps / max(dt_s, 1e-6), 2),
            "peak_vram_mib": peak_mib,
            "final_loss": round(last_loss, 5),
            "latency_bs1_ms": lat,
            "macs_114tok": macs,
            "wall_s": round(dt_s, 2),
        }
    except Exception as exc:
        torch.cuda.empty_cache()
        return {"ok": False, "scale": scale, "batch_size": bs, "error": f"{type(exc).__name__}: {exc}"[:300]}


def _run_diagnostics_and_attribution(
    *,
    scale: str,
    ckpt_path: Path | None,
    device: torch.device,
) -> dict[str, Any]:
    """Run decoupled 0/10/20 ms spinal reflex delay factor + S1/S2 failure attribution."""
    import opengen_lab.gen_core as core
    from exp008.gpu_runner import make_scaled_gen_config
    from exp008.mujoco_3d_closed_loop import eval_s1_mujoco_batched
    from exp008.mujoco_envs import _sample_s1_scene

    cfg = make_scaled_gen_config(scale, horizon=5)
    model = core.build_lab_gen_model(cfg).to(device)
    loaded_ckpt = None
    if ckpt_path is not None and ckpt_path.exists():
        pl = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(pl["model_state_dict"], strict=True)
        loaded_ckpt = ckpt_path.name
    model.eval()

    sc_rng = random.Random(60701)
    ev_scenes = [_sample_s1_scene(sc_rng, f"diag_{i:02d}", "heldout_extrap", 60701 + i) for i in range(24)]
    spinal_res: dict[str, Any] = {}
    for sd_ms in (0, 10, 20):
        spinal_res[f"{sd_ms}ms"] = eval_s1_mujoco_batched(
            ev_scenes,
            policy_name=REP_C,
            model=model,
            cfg=cfg,
            rep=REP_C,
            device=device,
            delay_s=0.040,
            jitter_max_s=0.035,
            drop_prob=0.35,
            spinal_delay_ms=sd_ms,
            seed=701,
        )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    s2_fail_path = Path(WS, "exp008/cloud_s2/s2_failed_scenes.json")
    s2_fail_summary: dict[str, Any] = {"available": False}
    if s2_fail_path.exists():
        f_list = json.loads(s2_fail_path.read_text(encoding="utf-8"))
        pads: dict[str, int] = {}
        yaws, frics, coms, dists = [], [], [], []
        for item in f_list:
            sc = item.get("scene", {})
            pn = str(sc.get("pad_name", "unknown"))
            pads[pn] = pads.get(pn, 0) + 1
            yaws.append(abs(float(sc.get("obj_yaw_rad", 0.0))))
            frics.append(float(sc.get("obj_friction", 0.0)))
            coms.append(abs(float(sc.get("obj_com_offset_x_m", 0.0))))
            dists.append(float(sc.get("disturb_force_n", 0.0)))
        s2_fail_summary = {
            "available": True,
            "count": len(f_list),
            "by_pad": pads,
            "mean_abs_yaw_rad": round(float(np.mean(yaws)), 4) if yaws else None,
            "mean_friction": round(float(np.mean(frics)), 4) if frics else None,
            "mean_abs_com_offset_m": round(float(np.mean(coms)), 5) if coms else None,
            "mean_disturb_force_n": round(float(np.mean(dists)), 4) if dists else None,
        }

    return {
        "scale_loaded": scale,
        "checkpoint_loaded": loaded_ckpt,
        "n_s1_scenes": len(ev_scenes),
        "spinal_reflex_episodes": len(ev_scenes) * 3,
        "decoupled_spinal_reflex_delay": spinal_res,
        "s2_hard_scene_attribution": s2_fail_summary,
    }


def main() -> None:
    os.chdir(WS)
    sys.path.insert(0, str(WS))
    os.environ["EXP008_CACHE_DIR"] = str(CACHE)
    stage = os.environ.get("EXP008_BIG_STAGE", "1_bench200")
    out = OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    cache_pools = out / "_cached_pools_c.pt"
    t0 = time.time()

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU available!")
    gpu_name = torch.cuda.get_device_name(0)
    if not any(x in gpu_name.upper() for x in ("H100", "A100", "A6000", "RTX PRO 6000", "G4")):
        raise RuntimeError(f"Refusing large pretraining on {gpu_name}; check H100/A100/G4 or RTX A6000 identity.")

    vram_mib = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
    env = {"gpu_name": gpu_name, "vram_total_mib": vram_mib, "torch": torch.__version__, "cuda": torch.version.cuda}
    (out / "big_gpu_env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    xml = WS / "exp008/assets/generated/panda_s1_flange_tool.xml"
    if not xml.exists() or str(CACHE) not in xml.read_text(encoding="utf-8"):
        subprocess.run([
            sys.executable, "-m", "exp008.mjcf_assets",
            "--panda-dir", str(CACHE / "mujoco_menagerie/franka_emika_panda"),
            "--out-dir", str(WS / "exp008/assets/generated"),
        ], check=True)

    from exp008.mujoco_3d_closed_loop import build_real_mujoco_training_pools

    device = torch.device("cuda:0")
    manifest = Path(CACHE, "datasets/stage2_2048/manifest.json")
    data_root = Path(CACHE, "datasets/stage2_2048")

    def _get_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        if cache_pools.exists():
            pkg = torch.load(cache_pools, map_location="cpu", weights_only=False)
            return pkg["train_pool"], pkg["dev_pool"], pkg["train_meta"], pkg["dev_meta"]
        tr_pools, tr_meta = build_real_mujoco_training_pools(
            manifest, max_s1_episodes=1000, max_s2_episodes=1000, seed=501,
            windows_per_ep=12, horizon=5, data_root_override=data_root,
            reps=(REP_C,), split_name="train_seen",
        )
        dv_pools, dv_meta = build_real_mujoco_training_pools(
            manifest, max_s1_episodes=64, max_s2_episodes=32, seed=601,
            windows_per_ep=6, horizon=5, data_root_override=data_root,
            reps=(REP_C,), split_name="dev_seen",
        )
        pkg = {
            "train_pool": tr_pools[REP_C],
            "dev_pool": dv_pools[REP_C],
            "train_meta": tr_meta,
            "dev_meta": dv_meta,
        }
        torch.save(pkg, cache_pools)
        return pkg["train_pool"], pkg["dev_pool"], tr_meta, dv_meta

    if stage in ("all", "1_bench200"):
        train_pool, dev_pool, tr_meta, dv_meta = _get_pools()
        print(f"[big-pools] train_windows={len(train_pool)} dev_windows={len(dev_pool)} tr_meta={tr_meta}", flush=True)
        probes: dict[str, Any] = {}
        probes["xl_15m"] = _probe_scale("xl_15m", train_pool, device, steps=200, bs=32)
        probes["xl_30m"] = _probe_scale("xl_30m", train_pool, device, steps=50, bs=32)
        if vram_mib >= 22000.0:
            probes["xxl_100m"] = _probe_scale("xxl_100m", train_pool, device, steps=50, bs=16)
        measured_bench = sum(int(p.get("measured_steps", 0)) for p in probes.values() if p.get("ok"))
        p15 = probes["xl_15m"]
        bench_rep = {
            "gpu_name": gpu_name,
            "vram_total_mib": vram_mib,
            "scale": "xl_15m",
            "parameters": p15.get("parameters"),
            "measured_bench_steps": measured_bench,
            "bench_200steps_per_sec": p15.get("steps_per_sec"),
            "peak_vram_mib": p15.get("peak_vram_mib"),
            "final_loss": p15.get("final_loss"),
            "train_pool_meta": tr_meta,
            "dev_pool_meta": dv_meta,
            "probes": probes,
            "wall_s": round(time.time() - t0, 2),
        }
        (out / "big_bench200.json").write_text(json.dumps(bench_rep, indent=2), encoding="utf-8")
        print("=== BIG BENCH200 DONE ===", json.dumps({k: bench_rep[k] for k in ("gpu_name", "vram_total_mib", "measured_bench_steps", "bench_200steps_per_sec")}), flush=True)

    if stage in ("all", "2_pretrain_and_eval"):
        train_pool, dev_pool, tr_meta, dv_meta = _get_pools()
        rep15 = run_causal_pretrain_and_controls(
            scale="xl_15m",
            train_pool=train_pool,
            dev_pool=dev_pool,
            pretrain_steps=1500,
            finetune_steps=500,
            bs=32,
            device=device,
            ckpt_path=out / CKPT_XL15_NAME,
            ckpt_save_step=1000,
        )
        rep15.update({"gpu_name": gpu_name, "vram_total_mib": vram_mib, "train_pool_meta": tr_meta, "dev_pool_meta": dv_meta})
        (out / "pretrain_big_xl_15m_mujoco3d.json").write_text(json.dumps(rep15, indent=2), encoding="utf-8")
        print("=== BIG XL_15M DONE ===", json.dumps({"steps": rep15["measured_train_steps_total"], "eps": rep15["closed_loop_episodes"], "wall_s": rep15["wall_s"]}), flush=True)

    if stage in ("all", "3_xl30m_scaling"):
        train_pool, dev_pool, tr_meta, dv_meta = _get_pools()
        bench_rep = json.loads((out / "big_bench200.json").read_text(encoding="utf-8")) if (out / "big_bench200.json").exists() else {}
        rep30 = run_causal_pretrain_and_controls(
            scale="xl_30m",
            train_pool=train_pool,
            dev_pool=dev_pool,
            pretrain_steps=1500,
            finetune_steps=500,
            bs=32,
            device=device,
            ckpt_path=out / CKPT_XL30_NAME,
            ckpt_save_step=1500,
        )
        gate = _evaluate_scale_to_100m_gate(vram_total_mib=vram_mib, bench_rep=bench_rep, xl30_rep=rep30)
        rep30.update({
            "gpu_name": gpu_name,
            "vram_total_mib": vram_mib,
            "train_pool_meta": tr_meta,
            "dev_pool_meta": dv_meta,
            "scale_to_100m_decision": gate,
        })
        (out / "pretrain_big_xl_30m_mujoco3d.json").write_text(json.dumps(rep30, indent=2), encoding="utf-8")
        print("=== BIG XL_30M DONE ===", json.dumps({"steps": rep30["measured_train_steps_total"], "gate": gate, "wall_s": rep30["wall_s"]}), flush=True)

    if stage in ("all", "4_xxl100m_or_diagnostics"):
        bench_rep = json.loads((out / "big_bench200.json").read_text(encoding="utf-8")) if (out / "big_bench200.json").exists() else {}
        rep15 = json.loads((out / "pretrain_big_xl_15m_mujoco3d.json").read_text(encoding="utf-8")) if (out / "pretrain_big_xl_15m_mujoco3d.json").exists() else {}
        rep30 = json.loads((out / "pretrain_big_xl_30m_mujoco3d.json").read_text(encoding="utf-8")) if (out / "pretrain_big_xl_30m_mujoco3d.json").exists() else {}
        gate = rep30.get("scale_to_100m_decision", {"approved": False, "reasons": ["missing xl_30m report"]})

        rep100: dict[str, Any] | None = None
        if gate.get("approved"):
            train_pool, dev_pool, tr_meta, dv_meta = _get_pools()
            print("[big-xxl100m] Gate approved! Running 97.3M causal pretraining (no 1.2 GB .pt upload)...", flush=True)
            rep100 = run_causal_pretrain_and_controls(
                scale="xxl_100m",
                train_pool=train_pool,
                dev_pool=dev_pool,
                pretrain_steps=1200,
                finetune_steps=400,
                bs=16,
                device=device,
                ckpt_path=None,  # keep transfer fast & bounded to verified xl_15m + xl_30m .pt weights
            )
            rep100.update({"gpu_name": gpu_name, "vram_total_mib": vram_mib, "train_pool_meta": tr_meta, "dev_pool_meta": dv_meta})
            (out / "pretrain_big_xxl_100m_mujoco3d.json").write_text(json.dumps(rep100, indent=2), encoding="utf-8")
            print("=== BIG XXL_100M DONE ===", json.dumps({"steps": rep100["measured_train_steps_total"], "wall_s": rep100["wall_s"]}), flush=True)
        else:
            print(f"[big-xxl100m] Gate halted cleanly per EXP008.md: {gate.get('reasons')}", flush=True)

        diag_ckpt = (out / CKPT_XL30_NAME) if (out / CKPT_XL30_NAME).exists() else (out / CKPT_XL15_NAME)
        diag_scale = "xl_30m" if diag_ckpt.name == CKPT_XL30_NAME else "xl_15m"
        diagnostics = _run_diagnostics_and_attribution(scale=diag_scale, ckpt_path=diag_ckpt, device=device)

        total_steps = (
            int(bench_rep.get("measured_bench_steps", 0))
            + int(rep15.get("measured_train_steps_total", 0))
            + int(rep30.get("measured_train_steps_total", 0))
            + (int(rep100.get("measured_train_steps_total", 0)) if rep100 else 0)
        )
        total_eps = (
            int(rep15.get("closed_loop_episodes", 0))
            + int(rep30.get("closed_loop_episodes", 0))
            + (int(rep100.get("closed_loop_episodes", 0)) if rep100 else 0)
            + int(diagnostics.get("spinal_reflex_episodes", 0))
        )
        summary = {
            "gpu_name": gpu_name,
            "vram_total_mib": vram_mib,
            "measured_train_steps_total": total_steps,
            "closed_loop_episodes_total": total_eps,
            "scale_to_100m_decision": gate,
            "xxl_100m_ran": rep100 is not None,
            "scaling_table": {
                "xl_15m": {
                    "parameters": rep15.get("parameters"),
                    "conditions": {
                        m: rep15.get("comparisons", {}).get(m, {}).get("conditions", {})
                        for m in ("pretrained_finetune", "random_init_finetune", "pretrained_frozen_trunk")
                    },
                },
                "xl_30m": {
                    "parameters": rep30.get("parameters"),
                    "conditions": {
                        m: rep30.get("comparisons", {}).get(m, {}).get("conditions", {})
                        for m in ("pretrained_finetune", "random_init_finetune", "pretrained_frozen_trunk")
                    },
                },
                "xxl_100m": None if rep100 is None else {
                    "parameters": rep100.get("parameters"),
                    "conditions": {
                        m: rep100.get("comparisons", {}).get(m, {}).get("conditions", {})
                        for m in ("pretrained_finetune", "random_init_finetune", "pretrained_frozen_trunk")
                    },
                },
            },
            "diagnostics": diagnostics,
            "wall_s": round(time.time() - t0, 1),
        }
        (out / "big_scaling_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        cache_pools.unlink(missing_ok=True)
        n_files = _write_sha256_manifest(out)
        print(
            "=== BIG GPU 4-STAGE PIPELINE DONE ===",
            json.dumps({
                "gpu": gpu_name,
                "measured_train_steps_total": total_steps,
                "closed_loop_episodes_total": total_eps,
                "xxl_100m_ran": rep100 is not None,
                "files": n_files,
            }),
            flush=True,
        )


if __name__ == "__main__":
    main()
