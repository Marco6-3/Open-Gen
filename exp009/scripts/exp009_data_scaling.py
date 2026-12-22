"""Exp009 P1 Data Scaling Curve & Unique-Scenes vs Repeated-Windows Control (Q3).

Evaluates:
  1. Unique scene count scaling: N_unique in {512, 1024, 2048, 4096, 8192[, 16384]}
     (auto-restricted to tiers actually present on disk) at matched step budget.
  2. Crucial scientific control: Matched total-window budget (e.g., 16,384 windows) across
     (1024 x 16) vs (2048 x 8) vs (4096 x 4) vs (8192 x 2) to isolate genuine scene
     diversity from window oversampling!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

import opengen_lab.gen_core as core
from exp008.gpu_runner import make_scaled_gen_config
from exp008.mujoco_3d_closed_loop import eval_s1_mujoco_batched
from exp008.mujoco_envs import _sample_s1_scene
from exp009.scripts.exp009_arch_scaling_and_dynamics import (
    EVAL_CONDS,
    REP_MAP,
    _cosine_lr,
    _eval_action_val,
    build_paired_pools,
    load_combined_records,
)
from exp009.scripts.tensor_cache import (
    PrestackedPoolTensorCache,
    atomic_write_json,
    set_all_seeds,
    should_stop,
)


def train_eval_once(
    *,
    scale: str,
    arch: str,
    seed: int,
    train_cache: PrestackedPoolTensorCache,
    dev_cache: PrestackedPoolTensorCache,
    steps: int,
    bs: int,
    lr: float,
    device: torch.device,
    n_eval_scenes: int,
    deadline_epoch: float,
) -> tuple[dict[str, Any], bool]:
    cfg = make_scaled_gen_config(scale, horizon=5)
    set_all_seeds(seed, device)
    model = core.build_lab_gen_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    rng = random.Random(seed * 709)
    sc_rng = random.Random(seed * 333 + 999)
    ev_scenes = [_sample_s1_scene(sc_rng, f"ds_{scale}_{seed}_{i:02d}", "heldout_extrap", seed * 100 + i) for i in range(n_eval_scenes)]
    t0 = time.time()
    last_loss = 0.0
    aborted = False
    for st in range(steps):
        if st % 25 == 0:
            stop, reason = should_stop(deadline_epoch)
            if stop:
                print(f"[data-scale] STOP at {st}: {reason}", flush=True)
                aborted = True
                break
        cur_lr = _cosine_lr(st, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        idxs = [rng.randrange(train_cache.n) for _ in range(bs)]
        b, delays, _ = train_cache.gather(idxs)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = core.compute_opengen_training_loss(model, b, delta=delays)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        last_loss = float(loss.detach().item())

    dv = _eval_action_val(model, dev_cache, bs=bs)
    conds: dict[str, Any] = {}
    if not aborted:
        model.eval()
        for cname, d_s, jit_s, drop_p, f_hz in EVAL_CONDS[:2]:
            conds[cname] = eval_s1_mujoco_batched(
                ev_scenes, policy_name=REP_MAP[arch], model=model, cfg=cfg, rep=REP_MAP[arch],
                device=device, delay_s=d_s, jitter_max_s=jit_s, drop_prob=drop_p, force_hz=f_hz, seed=seed + 300,
            )
    del model, opt
    torch.cuda.empty_cache()
    return {
        "final_train_loss": round(last_loss, 5),
        "dev_val": dv,
        "closed_loop_3d": conds,
        "wall_s": round(time.time() - t0, 1),
        "aborted": aborted,
    }, aborted


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--out-json", type=Path, default=Path(r"C:\opengen_exp009\out_exp009\data_scaling_results.json"))
    parser.add_argument("--scales", nargs="+", default=["xl_15m", "xl_30m"])
    parser.add_argument("--archs", nargs="+", default=["B", "C"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[501, 502, 503])
    parser.add_argument("--steps", type=int, default=450)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--n-eval-scenes", type=int, default=24)
    parser.add_argument("--deadline-epoch", type=float, default=1797945305.0)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    all_s1, meta_all = load_combined_records(args.manifests, "train_seen", max_s1=20000, max_s2=0, seed=501)
    dv_recs, dv_meta = load_combined_records(args.manifests, "dev_seen", max_s1=128, max_s2=0, seed=601)
    n_avail = len(all_s1)
    print(f"[data-scale] Available unique S1 train_seen scenes: {n_avail}", flush=True)

    # Tier list limited strictly to available unique scenes
    tiers_n = [n for n in (256, 512, 1024, 2048, 4096, 8192) if n <= n_avail]
    if n_avail >= 300 and tiers_n and tiers_n[-1] < int(n_avail * 0.9):
        tiers_n.append(n_avail)

    # Matched total-window budget control (unique scenes x windows_per_ep = ~8192 or ~4096)
    max_div = max([n for n in (512, 1024, 2048, 4096) if n <= n_avail], default=tiers_n[-1])
    total_w_budget = max_div * 2
    matched_ctrl: list[tuple[int, int]] = []
    for n_sc in (512, 1024, 2048, 4096):
        if n_sc <= n_avail:
            w_ep = max(2, min(16, total_w_budget // n_sc))
            matched_ctrl.append((n_sc, w_ep))

    results: dict[str, Any] = (
        json.loads(args.out_json.read_text(encoding="utf-8"))
        if args.out_json.exists()
        else {
            "n_available_s1_train_seen": n_avail,
            "pool_meta": meta_all,
            "dev_meta": dv_meta,
            "scene_scaling": {},
            "unique_vs_repeated_windows": {},
        }
    )

    dv_pools = build_paired_pools(dv_recs, tuple(args.archs), windows_per_ep=4, seed=601)

    # 1. Unique-scene scaling (fixed windows_per_ep=8)
    for n_sc in tiers_n:
        sub_recs = all_s1[:n_sc]
        tr_pools = build_paired_pools(sub_recs, tuple(args.archs), windows_per_ep=8, seed=501)
        for scale in args.scales:
            cfg = make_scaled_gen_config(scale, horizon=5)
            for arch in args.archs:
                tr_c = PrestackedPoolTensorCache(cfg, tr_pools[arch], device, on_gpu=True)
                dv_c = PrestackedPoolTensorCache(cfg, dv_pools[arch], device, on_gpu=True)
                for sd in args.seeds:
                    key = f"n{n_sc}_w8__{scale}__{arch}__s{sd}"
                    if key in results["scene_scaling"]:
                        continue
                    stop, _ = should_stop(args.deadline_epoch)
                    if stop:
                        atomic_write_json(args.out_json, results)
                        return
                    res, aborted = train_eval_once(
                        scale=scale, arch=arch, seed=sd, train_cache=tr_c, dev_cache=dv_c,
                        steps=args.steps, bs=args.bs, lr=args.lr, device=device,
                        n_eval_scenes=args.n_eval_scenes, deadline_epoch=args.deadline_epoch,
                    )
                    res.update({"unique_scenes": n_sc, "windows_per_ep": 8, "total_windows": tr_c.n, "scale": scale, "arch": arch, "seed": sd})
                    results["scene_scaling"][key] = res
                    atomic_write_json(args.out_json, results)
                    print(f"[data-scale] DONE {key} | val={res['dev_val']['val_action_loss']} | prim={res['closed_loop_3d'].get('delay_40ms_jitter35ms_drop35pct', {}).get('force_rmse_n')}", flush=True)
                    if aborted:
                        return
                del tr_c, dv_c
                torch.cuda.empty_cache()

    # 2. Unique-scenes vs repeated-windows control (xl_15m, arch C)
    if "xl_15m" in args.scales and "C" in args.archs:
        cfg = make_scaled_gen_config("xl_15m", horizon=5)
        dv_c = PrestackedPoolTensorCache(cfg, dv_pools["C"], device, on_gpu=True)
        for n_sc, w_ep in matched_ctrl:
            tr_pools = build_paired_pools(all_s1[:n_sc], ("C",), windows_per_ep=w_ep, seed=501)
            tr_c = PrestackedPoolTensorCache(cfg, tr_pools["C"], device, on_gpu=True)
            for sd in args.seeds:
                key = f"ctrl_n{n_sc}_w{w_ep}__xl_15m__C__s{sd}"
                if key in results["unique_vs_repeated_windows"]:
                    continue
                stop, _ = should_stop(args.deadline_epoch)
                if stop:
                    atomic_write_json(args.out_json, results)
                    return
                res, aborted = train_eval_once(
                    scale="xl_15m", arch="C", seed=sd, train_cache=tr_c, dev_cache=dv_c,
                    steps=args.steps, bs=args.bs, lr=args.lr, device=device,
                    n_eval_scenes=args.n_eval_scenes, deadline_epoch=args.deadline_epoch,
                )
                res.update({"unique_scenes": n_sc, "windows_per_ep": w_ep, "total_windows": tr_c.n, "seed": sd})
                results["unique_vs_repeated_windows"][key] = res
                atomic_write_json(args.out_json, results)
                print(f"[data-scale-ctrl] DONE {key} | val={res['dev_val']['val_action_loss']} | prim={res['closed_loop_3d'].get('delay_40ms_jitter35ms_drop35pct', {}).get('force_rmse_n')}", flush=True)
                if aborted:
                    return
            del tr_c
            torch.cuda.empty_cache()
        del dv_c

    # Compact summary
    print(f"[data-scale] ALL DONE -> {args.out_json} (n_scaling={len(results['scene_scaling'])}, n_ctrl={len(results['unique_vs_repeated_windows'])})", flush=True)
    args.out_json.with_suffix(".done.json").write_text(json.dumps({"ok": True, "tiers": tiers_n, "ctrl": matched_ctrl}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
