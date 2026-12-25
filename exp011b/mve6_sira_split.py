"""Step 1 + Step 3 of Exp011B: MVE-6 Splitting Dual-View Supervision (T3a) vs SIRA Alignment (T3b).

Strictly controls all confounders between T2, T3a, and T3b:
  1. Identical model initialization (`init_param_sha256` verified across T2, T3a, T3b per arch+seed).
  2. Identical paired dataset (`ds_paired` with `paired_view=True`, built once per seed; T2 reads view 1,
     T3a and T3b read both view 1 and view 2).
  3. Identical batch shuffling order across epochs (`torch.Generator().manual_seed(seed * 1000 + 7)`).
  4. Evaluates BOTH budget regimes required by NEXT.md Step 1 & Step 3:
       - `fixed_steps`: exact same optimizer step count (4,500 steps = 60 epochs, no early wall-clock break),
         plus an exact `iso_view` midpoint evaluation (2,250 steps for T3a/T3b vs 4,500 steps for T2,
         both equaling 144,000 processed sample-views!).
       - `fixed_time`: exact uncontended wall-clock budget (120.0s per cell, `max_epochs=180` so no cell hits
         an early 60-epoch ceiling before 120s, with smooth wall-time cosine LR decay over the budget).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from exp011_mve.datasets import MVE6Dataset, _simulate_async4_batch, collate_async_batch
from exp011_mve.models import build_model, count_parameters
from exp011_mve.runner import (
    append_jsonl,
    atomic_save_torch,
    eval_dataset_basic,
    eval_mve1_sid,
    move_batch,
    set_seed,
)

MVE6B_ARCHS = ["MW-CTAttn", "Trans-CTRoPE", "S5-VarDt"]
MVE6B_STRATEGIES = ["T2", "T3a", "T3b"]


def state_dict_sha256(model: nn.Module) -> str:
    """Compute deterministic SHA-256 fingerprint of initial or trained model parameters."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode("utf-8"))
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _sign_consistency(diffs: list[float], tol: float = 1e-6) -> str:
    pos = sum(1 for d in diffs if d > tol)
    neg = sum(1 for d in diffs if d < -tol)
    if pos == len(diffs):
        return "consistent_positive"
    if neg == len(diffs):
        return "consistent_negative"
    if pos == 0 and neg == 0:
        return "null_effect"
    return "undecided"


def train_mve6b_controlled(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    id_test_loader: DataLoader,
    ood_test_loader: DataLoader,
    device: torch.device,
    ckpt_dir: Path,
    strategy: str,  # T2 | T3a | T3b
    regime: str,  # fixed_steps | fixed_time
    epochs: int,
    batch_size: int,
    wall_budget_s: float | None = None,
    iso_view_step: int | None = None,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Controlled trainer for T2, T3a (dual-view, sira=0.0), and T3b (dual-view, sira=0.25)."""
    assert strategy in ("T2", "T3a", "T3b")
    assert regime in ("fixed_steps", "fixed_time")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "ckpt_best.pt"
    final_ckpt = ckpt_dir / "ckpt_final.pt"

    use_dual_view = strategy in ("T3a", "T3b")
    sira_weight = 0.25 if strategy == "T3b" else 0.0
    views_per_step = 2 if use_dual_view else 1

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    step_scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        if regime == "fixed_steps"
        else None
    )

    best_val_nrmse = float("inf")
    total_steps = 0
    first_batch_hash = ""
    iso_view_snapshot: dict[str, Any] | None = None
    stop_reason = "unknown"

    # Measure pure training wall seconds separately from mid-run diagnostic evaluations
    train_wall_s = 0.0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    budget_hit = False
    for epoch in range(epochs):
        if regime == "fixed_time" and wall_budget_s is not None and train_wall_s >= wall_budget_s:
            budget_hit = True
            break

        for batch in train_loader:
            if regime == "fixed_time" and wall_budget_s is not None and train_wall_s >= wall_budget_s:
                budget_hit = True
                break

            t_step0 = time.perf_counter()
            model.train()
            if total_steps == 0:
                first_batch_hash = tensor_sha256(batch["times"])

            # Smooth wall-clock cosine LR for fixed_time regime so every strategy completes a full cosine cycle at wall_budget_s
            if regime == "fixed_time" and wall_budget_s is not None:
                prog = min(max(train_wall_s / max(wall_budget_s, 1e-6), 0.0), 1.0)
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in optimizer.param_groups:
                    pg["lr"] = cur_lr

            b = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)

            pred1, h1, _ = model(
                b["times"], b["vals"], b["source_ids"], b["weights"], b["valid_mask"], b["q_times"]
            )
            loss1 = F.mse_loss(pred1, b["q_targets"])

            if use_dual_view:
                pred2, h2, _ = model(
                    b["pair_times"],
                    b["pair_vals"],
                    b["pair_source_ids"],
                    b["pair_weights"],
                    b["pair_valid_mask"],
                    b["q_times"],
                )
                loss2 = F.mse_loss(pred2, b["q_targets"])
                loss = 0.5 * (loss1 + loss2)
                if sira_weight > 0.0:
                    loss_sira = F.mse_loss(F.normalize(h1, dim=-1), F.normalize(h2, dim=-1))
                    loss = loss + sira_weight * loss_sira
            else:
                loss = loss1

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {strategy} at epoch {epoch}, step {total_steps}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_wall_s += time.perf_counter() - t_step0
            total_steps += 1

            # Optional iso-view checkpoint evaluation (does not consume train_wall_s or alter DataLoader RNG)
            if (
                regime == "fixed_steps"
                and use_dual_view
                and iso_view_step is not None
                and total_steps == iso_view_step
            ):
                iso_id = eval_dataset_basic(model, id_test_loader, device)["nrmse"]
                iso_ood = eval_dataset_basic(model, ood_test_loader, device)["nrmse"]
                iso_view_snapshot = {
                    "at_step": int(total_steps),
                    "sample_views_processed": int(total_steps * views_per_step * batch_size),
                    "id_nrmse": float(iso_id),
                    "ood_nrmse": float(iso_ood),
                }

        if step_scheduler is not None:
            step_scheduler.step()

        # Validation every 2 epochs or upon termination
        if (epoch + 1) % 2 == 0 or (epoch + 1) == epochs or budget_hit:
            t_v0 = time.perf_counter()
            val_m = eval_dataset_basic(model, val_loader, device)
            cur_val = val_m["nrmse"]
            if regime == "fixed_time":
                # Count periodic validation cost toward wall-clock cell budget just like Exp011 runner.py
                train_wall_s += time.perf_counter() - t_v0
            payload = {
                "epoch": epoch,
                "total_steps": total_steps,
                "val_nrmse": cur_val,
                "best_val_nrmse": min(best_val_nrmse, cur_val),
                "train_wall_s": train_wall_s,
                "model": model.state_dict(),
            }
            atomic_save_torch(final_ckpt, payload)
            if cur_val < best_val_nrmse:
                best_val_nrmse = cur_val
                atomic_save_torch(best_ckpt, payload)

        if budget_hit:
            break

    if regime == "fixed_steps":
        stop_reason = f"fixed_steps_{total_steps}_completed"
    else:
        stop_reason = "wall_budget_reached" if budget_hit else "max_epochs_reached_before_wall_budget"

    # Reload best validation checkpoint (exact Exp011 evaluation protocol)
    if best_ckpt.exists():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
    )
    view_batches = total_steps * views_per_step
    sample_views = view_batches * batch_size
    return {
        "best_val_nrmse": float(best_val_nrmse),
        "total_steps": int(total_steps),
        "train_wall_s": float(train_wall_s),
        "stop_reason": stop_reason,
        "views_per_step": views_per_step,
        "view_batches_processed": int(view_batches),
        "sample_views_processed": int(sample_views),
        "steps_per_s": float(total_steps / max(train_wall_s, 1e-8)),
        "sample_views_per_s": float(sample_views / max(train_wall_s, 1e-8)),
        "peak_vram_gb": peak_vram_gb,
        "first_batch_times_sha256": first_batch_hash,
        "iso_view_snapshot": iso_view_snapshot,
    }


def run_step3_mve6_sira_split(
    work_dir: Path,
    ledger_path: Path,
    device: torch.device,
    seeds: list[int],
    n_train: int,
    n_val: int,
    n_test: int,
    fixed_epochs: int,
    fixed_wall_s: float,
    max_epochs_wall: int,
    batch_size: int,
    resume: bool,
    completed_ids: set[str],
    gpu_info: dict[str, str],
    git_commit: str,
) -> dict[str, Any]:
    """Run controlled MVE-6B T2 vs T3a vs T3b ablation under fixed_steps and fixed_time regimes."""
    print(f"\n[Step 3 / MVE-6B] Precomputing Async-4 trajectories (train={n_train}, val={n_val}, test={n_test})...")
    tr_sim = _simulate_async4_batch(np.random.default_rng(60001), n_train, t_end=11.0, dt_grid=0.01)
    va_sim = _simulate_async4_batch(np.random.default_rng(60002), n_val, t_end=11.0, dt_grid=0.01)
    te_sim = _simulate_async4_batch(np.random.default_rng(60003), n_test, t_end=11.0, dt_grid=0.01)

    val_loader = DataLoader(
        MVE6Dataset(n_val, seed=61001, regime="nominal", precomputed=va_sim, max_len=384),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )
    id_test_loader = DataLoader(
        MVE6Dataset(n_test, seed=62001, regime="nominal", precomputed=te_sim, max_len=384),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )
    ood_test_loader = DataLoader(
        MVE6Dataset(n_test, seed=62002, regime="ood_test", precomputed=te_sim, max_len=512),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )
    ood_paired_sid_loader = DataLoader(
        MVE6Dataset(n_test, seed=62003, regime="ood_test", precomputed=te_sim, max_len=512, paired_view=True),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_async_batch,
    )

    steps_per_epoch = math.ceil(n_train / batch_size)
    iso_view_step = (fixed_epochs * steps_per_epoch) // 2

    regimes = [
        ("fixed_steps", fixed_epochs, None),
        ("fixed_time", max_epochs_wall, fixed_wall_s),
    ]

    for seed in seeds:
        # ONE shared paired dataset per seed across T2, T3a, and T3b!
        ds_paired = MVE6Dataset(
            n_train,
            seed=65000 + seed,
            regime="multirate_aug",
            precomputed=tr_sim,
            max_len=384,
            paired_view=True,
        )

        for regime_name, ep_cap, wall_cap in regimes:
            for arch in MVE6B_ARCHS:
                init_hashes_seen: list[str] = []
                batch_hashes_seen: list[str] = []
                for strat in MVE6B_STRATEGIES:
                    unit_id = f"exp011b_mve6__{regime_name}__{arch}__{strat}__s{seed}"
                    if resume and unit_id in completed_ids:
                        print(f"[Step 3 / MVE-6B] Skipping completed {unit_id}")
                        continue

                    print(f"\n[Step 3 / MVE-6B] Running {unit_id} (ep_cap={ep_cap}, wall_cap={wall_cap})...")
                    # Deterministic init strictly before DataLoader shuffling
                    set_seed(seed)
                    model = build_model(arch, d_in=4, d_out=4, num_sources=8).to(device)
                    init_sha = state_dict_sha256(model)
                    n_params = count_parameters(model)
                    init_hashes_seen.append(init_sha)

                    # Deterministic batch order strictly identical across T2, T3a, T3b
                    loader_gen = torch.Generator()
                    loader_gen.manual_seed(seed * 1000 + 7)
                    train_loader = DataLoader(
                        ds_paired,
                        batch_size=batch_size,
                        shuffle=True,
                        generator=loader_gen,
                        collate_fn=collate_async_batch,
                    )

                    ckpt_dir = work_dir / "checkpoints_mve6b" / unit_id
                    train_info = train_mve6b_controlled(
                        model=model,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        id_test_loader=id_test_loader,
                        ood_test_loader=ood_test_loader,
                        device=device,
                        ckpt_dir=ckpt_dir,
                        strategy=strat,
                        regime=regime_name,
                        epochs=ep_cap,
                        batch_size=batch_size,
                        wall_budget_s=wall_cap,
                        iso_view_step=iso_view_step,
                        lr=1e-3,
                    )
                    batch_hashes_seen.append(train_info["first_batch_times_sha256"])

                    id_m = eval_dataset_basic(model, id_test_loader, device)
                    ood_m = eval_dataset_basic(model, ood_test_loader, device)
                    sid_m = eval_mve1_sid(model, ood_paired_sid_loader, device)

                    rec = {
                        "exp": "Exp011B_MVE6",
                        "unit_id": unit_id,
                        "regime": regime_name,
                        "arch": arch,
                        "train_strategy": strat,
                        "seed": seed,
                        "n_params": n_params,
                        "init_param_sha256": init_sha,
                        "trained_param_sha256": state_dict_sha256(model),
                        "git_commit": git_commit,
                        "gpu": gpu_info,
                        "status": "completed",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "ckpt_best_path": str((ckpt_dir / "ckpt_best.pt").as_posix()),
                        "train": train_info,
                        "id_nrmse": id_m["nrmse"],
                        "ood_nrmse": ood_m["nrmse"],
                        "ood_sid": sid_m["sid"],
                        "ood_cka": sid_m["cka"],
                        "latency_ms_ood": ood_m["latency_ms_per_batch"],
                    }
                    append_jsonl(ledger_path, rec)
                    print(
                        f"[Step 3 / MVE-6B] DONE {unit_id}: ID={id_m['nrmse']:.4f}, OOD={ood_m['nrmse']:.4f}, "
                        f"SID={sid_m['sid']:.4f}, steps={train_info['total_steps']}, "
                        f"views={train_info['sample_views_processed']}, wall={train_info['train_wall_s']:.1f}s "
                        f"({train_info['sample_views_per_s']:.0f} views/s, stop={train_info['stop_reason']})"
                    )

                if len(init_hashes_seen) > 1 and len(set(init_hashes_seen)) != 1:
                    raise RuntimeError(f"Initialization mismatch across strategies for {arch} s{seed}: {init_hashes_seen}")
                if len(batch_hashes_seen) > 1 and len(set(batch_hashes_seen)) != 1:
                    raise RuntimeError(f"Batch order mismatch across strategies for {arch} s{seed}: {batch_hashes_seen}")

    return summarize_step3_mve6(ledger_path, git_commit)


def summarize_step3_mve6(ledger_path: Path, git_commit: str) -> dict[str, Any]:
    """Summarize fixed_steps, iso_view, and fixed_time T2 -> T3a -> T3b paired contrasts."""
    recs: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("exp") == "Exp011B_MVE6" and r.get("status") == "completed":
                    recs[r["unit_id"]] = r

    by_regime: dict[str, Any] = {}
    for regime_name in ("fixed_steps", "fixed_time"):
        reg_recs = [r for r in recs.values() if r["regime"] == regime_name]
        cells: dict[str, Any] = {}
        contrasts: dict[str, Any] = {}

        # Index by (arch, strat, seed)
        idx_map: dict[tuple[str, str, int], dict[str, Any]] = {
            (r["arch"], r["train_strategy"], int(r["seed"])): r for r in reg_recs
        }

        for arch in MVE6B_ARCHS:
            for strat in MVE6B_STRATEGIES:
                rs = sorted(
                    [r for r in reg_recs if r["arch"] == arch and r["train_strategy"] == strat],
                    key=lambda x: int(x["seed"]),
                )
                if not rs:
                    continue
                stop_counts: dict[str, int] = {}
                for x in rs:
                    sr = x["train"]["stop_reason"]
                    stop_counts[sr] = stop_counts.get(sr, 0) + 1

                cell_entry: dict[str, Any] = {
                    "n_seeds": len(rs),
                    "seeds": [int(x["seed"]) for x in rs],
                    "ood_nrmse_per_seed": [float(x["ood_nrmse"]) for x in rs],
                    "ood_nrmse_mean": float(np.mean([x["ood_nrmse"] for x in rs])),
                    "ood_nrmse_std": float(np.std([x["ood_nrmse"] for x in rs])),
                    "id_nrmse_mean": float(np.mean([x["id_nrmse"] for x in rs])),
                    "id_nrmse_std": float(np.std([x["id_nrmse"] for x in rs])),
                    "ood_sid_mean": float(np.mean([x["ood_sid"] for x in rs])),
                    "ood_sid_std": float(np.std([x["ood_sid"] for x in rs])),
                    "steps_mean": float(np.mean([x["train"]["total_steps"] for x in rs])),
                    "wall_s_mean": float(np.mean([x["train"]["train_wall_s"] for x in rs])),
                    "sample_views_mean": float(np.mean([x["train"]["sample_views_processed"] for x in rs])),
                    "steps_per_s_mean": float(np.mean([x["train"]["steps_per_s"] for x in rs])),
                    "sample_views_per_s_mean": float(np.mean([x["train"]["sample_views_per_s"] for x in rs])),
                    "stop_reasons": stop_counts,
                }
                if all(x["train"].get("iso_view_snapshot") is not None for x in rs):
                    iso_oods = [float(x["train"]["iso_view_snapshot"]["ood_nrmse"]) for x in rs]
                    cell_entry["iso_view_ood_nrmse_per_seed"] = iso_oods
                    cell_entry["iso_view_ood_nrmse_mean"] = float(np.mean(iso_oods))
                    cell_entry["iso_view_ood_nrmse_std"] = float(np.std(iso_oods))
                    cell_entry["iso_view_sample_views"] = int(
                        rs[0]["train"]["iso_view_snapshot"]["sample_views_processed"]
                    )
                cells[f"{arch}__{strat}"] = cell_entry

            # Paired per-seed contrasts for this architecture
            common_seeds = sorted(
                {
                    int(r["seed"])
                    for r in reg_recs
                    if r["arch"] == arch
                    and all((arch, st, int(r["seed"])) in idx_map for st in MVE6B_STRATEGIES)
                }
            )
            if common_seeds:
                init_verified = all(
                    len({idx_map[(arch, st, s)]["init_param_sha256"] for st in MVE6B_STRATEGIES}) == 1
                    for s in common_seeds
                )
                batch_verified = all(
                    len({idx_map[(arch, st, s)]["train"]["first_batch_times_sha256"] for st in MVE6B_STRATEGIES}) == 1
                    for s in common_seeds
                )
                diff_dual_view = [
                    float(idx_map[(arch, "T3a", s)]["ood_nrmse"] - idx_map[(arch, "T2", s)]["ood_nrmse"])
                    for s in common_seeds
                ]
                diff_sira_align = [
                    float(idx_map[(arch, "T3b", s)]["ood_nrmse"] - idx_map[(arch, "T3a", s)]["ood_nrmse"])
                    for s in common_seeds
                ]
                diff_total = [
                    float(idx_map[(arch, "T3b", s)]["ood_nrmse"] - idx_map[(arch, "T2", s)]["ood_nrmse"])
                    for s in common_seeds
                ]
                sid_sira_diff = [
                    float(idx_map[(arch, "T3b", s)]["ood_sid"] - idx_map[(arch, "T3a", s)]["ood_sid"])
                    for s in common_seeds
                ]

                arch_contrast: dict[str, Any] = {
                    "seeds": common_seeds,
                    "identical_init_verified": init_verified,
                    "identical_batch_order_verified": batch_verified,
                    "dual_view_effect_T3a_minus_T2": {
                        "per_seed": diff_dual_view,
                        "mean": float(np.mean(diff_dual_view)),
                        "std": float(np.std(diff_dual_view)),
                        "rel_pct_mean": float(
                            100.0
                            * np.mean(
                                [
                                    (idx_map[(arch, "T3a", s)]["ood_nrmse"] - idx_map[(arch, "T2", s)]["ood_nrmse"])
                                    / max(idx_map[(arch, "T2", s)]["ood_nrmse"], 1e-8)
                                    for s in common_seeds
                                ]
                            )
                        ),
                        "direction": _sign_consistency(diff_dual_view),
                    },
                    "sira_alignment_effect_T3b_minus_T3a": {
                        "per_seed": diff_sira_align,
                        "mean": float(np.mean(diff_sira_align)),
                        "std": float(np.std(diff_sira_align)),
                        "rel_pct_mean": float(
                            100.0
                            * np.mean(
                                [
                                    (idx_map[(arch, "T3b", s)]["ood_nrmse"] - idx_map[(arch, "T3a", s)]["ood_nrmse"])
                                    / max(idx_map[(arch, "T3a", s)]["ood_nrmse"], 1e-8)
                                    for s in common_seeds
                                ]
                            )
                        ),
                        "direction": _sign_consistency(diff_sira_align),
                        "counterexample_seeds_where_T3b_worse_than_T3a": [
                            s for s, d in zip(common_seeds, diff_sira_align) if d > 0.0
                        ],
                    },
                    "total_T3b_minus_T2": {
                        "per_seed": diff_total,
                        "mean": float(np.mean(diff_total)),
                        "std": float(np.std(diff_total)),
                        "direction": _sign_consistency(diff_total),
                    },
                    "sid_reduction_T3b_minus_T3a": {
                        "per_seed": sid_sira_diff,
                        "mean": float(np.mean(sid_sira_diff)),
                        "std": float(np.std(sid_sira_diff)),
                        "direction": _sign_consistency(sid_sira_diff),
                    },
                }

                # Also add iso-view T3a@2250 vs T2@4500 and T3b@2250 vs T3a@2250 in fixed_steps regime
                if regime_name == "fixed_steps" and all(
                    idx_map[(arch, "T3a", s)]["train"].get("iso_view_snapshot") is not None
                    and idx_map[(arch, "T3b", s)]["train"].get("iso_view_snapshot") is not None
                    for s in common_seeds
                ):
                    iso_t3a_minus_t2 = [
                        float(
                            idx_map[(arch, "T3a", s)]["train"]["iso_view_snapshot"]["ood_nrmse"]
                            - idx_map[(arch, "T2", s)]["ood_nrmse"]
                        )
                        for s in common_seeds
                    ]
                    iso_t3b_minus_t3a = [
                        float(
                            idx_map[(arch, "T3b", s)]["train"]["iso_view_snapshot"]["ood_nrmse"]
                            - idx_map[(arch, "T3a", s)]["train"]["iso_view_snapshot"]["ood_nrmse"]
                        )
                        for s in common_seeds
                    ]
                    arch_contrast["iso_view_T3a_halfsteps_minus_T2_fullsteps"] = {
                        "per_seed": iso_t3a_minus_t2,
                        "mean": float(np.mean(iso_t3a_minus_t2)),
                        "std": float(np.std(iso_t3a_minus_t2)),
                        "direction": _sign_consistency(iso_t3a_minus_t2),
                    }
                    arch_contrast["iso_view_T3b_minus_T3a"] = {
                        "per_seed": iso_t3b_minus_t3a,
                        "mean": float(np.mean(iso_t3b_minus_t3a)),
                        "std": float(np.std(iso_t3b_minus_t3a)),
                        "direction": _sign_consistency(iso_t3b_minus_t3a),
                    }

                contrasts[arch] = arch_contrast

        by_regime[regime_name] = {
            "n_units": len(reg_recs),
            "cells": cells,
            "paired_contrasts": contrasts,
        }

    return {
        "exp": "Exp011B_Step3_MVE6_DualView_vs_SIRA_Split",
        "git_commit": git_commit,
        "n_completed_units": len(recs),
        "by_regime": by_regime,
    }
