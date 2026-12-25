"""Controlled `T3a` dual-view trainer & Standard Evaluation Suite (D) runner for Exp012."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

if os.name == "nt":
    _py_root = Path(sys.executable).resolve().parent
    for _sub in ("bin", "Library/bin", "Scripts"):
        _cand = _py_root / _sub
        if _cand.is_dir():
            os.environ["PATH"] = str(_cand) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(str(_cand))
                except OSError:
                    pass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from exp011_mve.metrics import nrmse
from exp011_mve.runner import (
    append_jsonl,
    atomic_save_torch,
    atomic_write_json,
    get_gpu_info,
    load_completed_units,
    move_batch,
    set_seed,
)
from exp011b.mve3_causal import forward_model_safe
from exp011b.mve6_sira_split import state_dict_sha256
from exp012 import DEFAULT_SEEDS, EXP012_VERSION
from exp012.dataset import (
    EXP012_QUERY_OFFSETS,
    Exp012TrainValDataset,
    build_standard_eval_suite_d,
    collate_exp012_batch,
    simulate_exp012_hybrid_trajectories,
)
from exp012.models import EXP012_MODELS, build_exp012_model, count_parameters


def get_git_commit(repo_root: Path) -> str:
    stamp = repo_root / "GIT_COMMIT.txt"
    if stamp.exists():
        txt = stamp.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(repo_root), stderr=subprocess.DEVNULL)
            .decode("utf-8")
            .strip()
        )
    except Exception:
        return "unknown"


@torch.no_grad()
def eval_predictions_on_items(
    model: nn.Module,
    items: list[dict[str, Any]],
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Return `(preds [N, Q, 4], targets [N, Q, 4], latency_ms_per_batch, peak_vram_mib)`."""
    model.eval()
    loader = DataLoader(items, batch_size=batch_size, shuffle=False, collate_fn=collate_exp012_batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    preds, targets = [], []
    n_b = 0
    for batch in loader:
        b = move_batch(batch, device)
        p, _, _ = forward_model_safe(model, b)
        preds.append(p.cpu().numpy())
        targets.append(b["q_targets"].cpu().numpy())
        n_b += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(n_b, 1)
    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    return np.concatenate(preds, axis=0), np.concatenate(targets, axis=0), float(lat_ms), peak_mib


def compute_horizon_metrics(preds: np.ndarray, targets: np.ndarray, vpt_threshold: float = 0.30) -> dict[str, float]:
    """Compute state estimation NRMSE (slot 0), short forecast, long blackout, overall, and VPT (s)."""
    state_est = nrmse(preds[:, 0, :], targets[:, 0, :])
    # Slots 1..6: +0.10s .. +1.00s; Slots 7..15: +1.25s .. +4.00s
    short_fc = nrmse(preds[:, 1:7, :], targets[:, 1:7, :])
    long_blk = nrmse(preds[:, 7:, :], targets[:, 7:, :])
    overall = nrmse(preds, targets)

    std_all = float(np.std(targets)) + 1e-8
    vpt_s = float(EXP012_QUERY_OFFSETS[-1])
    for qi in range(1, preds.shape[1]):
        err_q = float(np.sqrt(np.mean((preds[:, qi, :] - targets[:, qi, :]) ** 2))) / std_all
        if err_q > vpt_threshold:
            vpt_s = float(EXP012_QUERY_OFFSETS[qi - 1])
            break
    return {
        "state_est_nrmse": state_est,
        "short_forecast_nrmse": short_fc,
        "long_blackout_nrmse": long_blk,
        "overall_nrmse": overall,
        "blackout_vpt_s": vpt_s,
    }


def evaluate_full_standard_suite_d(
    model: nn.Module,
    suite: dict[str, list[dict[str, Any]]],
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run all 7 diagnostic axes of Standard Evaluation Suite (D) on a frozen model."""
    p_nom, y_nom, lat_ms, infer_vram_mib = eval_predictions_on_items(model, suite["nominal_async"], batch_size, device)
    m_nom = compute_horizon_metrics(p_nom, y_nom)

    p_shift, _, _, _ = eval_predictions_on_items(model, suite["cf_clock_shift_1000s"], batch_size, device)
    clock_shift_max_diff = float(np.max(np.abs(p_nom - p_shift)))

    p_erase, y_erase, _, _ = eval_predictions_on_items(model, suite["cf_erase_timestamps"], batch_size, device)
    m_erase = compute_horizon_metrics(p_erase, y_erase)

    p_full, y_full, _, _ = eval_predictions_on_items(model, suite["ooo_full_sorted"], batch_size, device)
    p_vsort, y_vsort, _, _ = eval_predictions_on_items(model, suite["ooo_vis_sorted"], batch_size, device)
    p_varr, y_varr, _, _ = eval_predictions_on_items(model, suite["ooo_vis_arrival"], batch_size, device)
    m_full = compute_horizon_metrics(p_full, y_full)
    m_vsort = compute_horizon_metrics(p_vsort, y_vsort)
    m_varr = compute_horizon_metrics(p_varr, y_varr)

    p_dup, y_dup, _, _ = eval_predictions_on_items(model, suite["dup_burst_8x"], batch_size, device)
    m_dup = compute_horizon_metrics(p_dup, y_dup)

    p_ov, y_ov, _, _ = eval_predictions_on_items(model, suite["true_oversample_5x"], batch_size, device)
    m_ov = compute_horizon_metrics(p_ov, y_ov)

    return {
        "nominal": m_nom,
        "ooo_decomposition": {
            "full_sorted_overall_nrmse": m_full["overall_nrmse"],
            "vis_sorted_overall_nrmse": m_vsort["overall_nrmse"],
            "vis_arrival_overall_nrmse": m_varr["overall_nrmse"],
            "vis_arrival_state_est_nrmse": m_varr["state_est_nrmse"],
            "delta_missing": float(m_vsort["overall_nrmse"] - m_full["overall_nrmse"]),
            "delta_pure_ooo": float(m_varr["overall_nrmse"] - m_vsort["overall_nrmse"]),
            "dr_pure_ooo": float(m_varr["overall_nrmse"] / max(m_vsort["overall_nrmse"], 1e-8)),
        },
        "density_split": {
            "dup_burst_8x_overall_nrmse": m_dup["overall_nrmse"],
            "delta_dup_burst_8x_vs_nominal": float(m_dup["overall_nrmse"] - m_nom["overall_nrmse"]),
            "rel_deg_dup_burst_8x_pct": float(
                100.0 * (m_dup["overall_nrmse"] - m_nom["overall_nrmse"]) / max(m_nom["overall_nrmse"], 1e-8)
            ),
            "true_oversample_5x_overall_nrmse": m_ov["overall_nrmse"],
            "delta_true_oversample_5x_vs_nominal": float(m_ov["overall_nrmse"] - m_nom["overall_nrmse"]),
        },
        "physical_time_counterfactuals": {
            "clock_shift_1000s_max_abs_diff": clock_shift_max_diff,
            "erase_timestamps_overall_nrmse": m_erase["overall_nrmse"],
            "delta_erase_timestamps": float(m_erase["overall_nrmse"] - m_nom["overall_nrmse"]),
        },
        "compute_profile": {
            "infer_latency_ms_per_batch": lat_ms,
            "infer_peak_vram_mib": infer_vram_mib,
        },
    }


def train_t3a_dual_view(
    model: nn.Module,
    train_loader: DataLoader,
    val_items: list[dict[str, Any]],
    device: torch.device,
    ckpt_dir: Path,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Train with `T3a` dual-view multi-rate supervision (0 SIRA weight, per Exp011B decision)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "ckpt_best.pt"

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    best_val = float("inf")
    total_steps = 0

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            b = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)

            p1, _, _ = forward_model_safe(model, b)
            loss1 = 0.5 * F.mse_loss(p1, b["q_targets"])
            if not torch.isfinite(loss1):
                raise RuntimeError(f"Non-finite loss1 at epoch {epoch}, step {total_steps}")
            loss1.backward()

            b2 = {
                "times": b["pair_times"],
                "vals": b["pair_vals"],
                "source_ids": b["pair_source_ids"],
                "weights": b["pair_weights"],
                "valid_mask": b["pair_valid_mask"],
                "q_times": b["q_times"],
                "q_targets": b["q_targets"],
            }
            p2, _, _ = forward_model_safe(model, b2)
            loss2 = 0.5 * F.mse_loss(p2, b["q_targets"])
            if not torch.isfinite(loss2):
                raise RuntimeError(f"Non-finite loss2 at epoch {epoch}, step {total_steps}")
            loss2.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_steps += 1
        scheduler.step()

        if (epoch + 1) % 3 == 0 or (epoch + 1) == epochs:
            vp, vy, _, _ = eval_predictions_on_items(model, val_items, batch_size, device)
            cur_val = nrmse(vp, vy)
            if cur_val < best_val:
                best_val = cur_val
                atomic_save_torch(
                    best_ckpt,
                    {"epoch": epoch, "total_steps": total_steps, "best_val_nrmse": best_val, "model": model.state_dict()},
                )
            if (epoch + 1) % 15 == 0:
                print(
                    f"  [ep {epoch+1:02d}/{epochs}] val={cur_val:.4f} best={best_val:.4f} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    if best_ckpt.exists():
        st = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])

    train_wall_s = time.perf_counter() - t0
    train_peak_vram_mib = float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    return {
        "best_val_nrmse": float(best_val),
        "total_steps": int(total_steps),
        "train_wall_s": float(train_wall_s),
        "train_peak_vram_mib": train_peak_vram_mib,
    }


def _sign_consistency(diffs: list[float], tol: float = 1e-5) -> str:
    pos = sum(1 for d in diffs if d > tol)
    neg = sum(1 for d in diffs if d < -tol)
    if pos == len(diffs):
        return "consistent_positive"
    if neg == len(diffs):
        return "consistent_negative"
    if pos == 0 and neg == 0:
        return "null_effect"
    return "undecided"


def summarize_exp012(ledger_path: Path, git_commit: str, gpu_info: dict[str, str]) -> dict[str, Any]:
    recs: dict[str, dict[str, Any]] = {}
    if ledger_path.exists():
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("exp") == "Exp012" and r.get("status") == "completed":
                    recs[r["unit_id"]] = r

    by_arch: dict[str, list[dict[str, Any]]] = {}
    for r in sorted(recs.values(), key=lambda x: (x["arch"], int(x["seed"]))):
        by_arch.setdefault(r["arch"], []).append(r)

    table: dict[str, Any] = {}
    for arch, rs in by_arch.items():
        nom_st = [x["eval_suite_d"]["nominal"]["state_est_nrmse"] for x in rs]
        nom_sh = [x["eval_suite_d"]["nominal"]["short_forecast_nrmse"] for x in rs]
        nom_lg = [x["eval_suite_d"]["nominal"]["long_blackout_nrmse"] for x in rs]
        nom_ov = [x["eval_suite_d"]["nominal"]["overall_nrmse"] for x in rs]
        vpt = [x["eval_suite_d"]["nominal"]["blackout_vpt_s"] for x in rs]
        d_ooo = [x["eval_suite_d"]["ooo_decomposition"]["delta_pure_ooo"] for x in rs]
        ooo_arr = [x["eval_suite_d"]["ooo_decomposition"]["vis_arrival_overall_nrmse"] for x in rs]
        dup_pct = [x["eval_suite_d"]["density_split"]["rel_deg_dup_burst_8x_pct"] for x in rs]
        d_ov5 = [x["eval_suite_d"]["density_split"]["delta_true_oversample_5x_vs_nominal"] for x in rs]
        clk_diff = [x["eval_suite_d"]["physical_time_counterfactuals"]["clock_shift_1000s_max_abs_diff"] for x in rs]
        d_erase = [x["eval_suite_d"]["physical_time_counterfactuals"]["delta_erase_timestamps"] for x in rs]
        lat_ms = [x["eval_suite_d"]["compute_profile"]["infer_latency_ms_per_batch"] for x in rs]
        vram_mib = [x["train"]["train_peak_vram_mib"] for x in rs]

        table[arch] = {
            "n_seeds": len(rs),
            "seeds": [int(x["seed"]) for x in rs],
            "n_params": rs[0]["n_params"],
            "state_est_nrmse_mean": float(np.mean(nom_st)),
            "state_est_nrmse_std": float(np.std(nom_st)),
            "short_forecast_nrmse_mean": float(np.mean(nom_sh)),
            "short_forecast_nrmse_std": float(np.std(nom_sh)),
            "long_blackout_nrmse_per_seed": nom_lg,
            "long_blackout_nrmse_mean": float(np.mean(nom_lg)),
            "long_blackout_nrmse_std": float(np.std(nom_lg)),
            "overall_nrmse_per_seed": nom_ov,
            "overall_nrmse_mean": float(np.mean(nom_ov)),
            "overall_nrmse_std": float(np.std(nom_ov)),
            "blackout_vpt_s_per_seed": vpt,
            "blackout_vpt_s_mean": float(np.mean(vpt)),
            "blackout_vpt_s_std": float(np.std(vpt)),
            "ooo_vis_arrival_nrmse_mean": float(np.mean(ooo_arr)),
            "delta_pure_ooo_per_seed": d_ooo,
            "delta_pure_ooo_mean": float(np.mean(d_ooo)),
            "delta_pure_ooo_direction": _sign_consistency(d_ooo),
            "dup_burst_8x_rel_deg_pct_per_seed": dup_pct,
            "dup_burst_8x_rel_deg_pct_mean": float(np.mean(dup_pct)),
            "delta_true_oversample_5x_mean": float(np.mean(d_ov5)),
            "clock_shift_1000s_max_diff_mean": float(np.mean(clk_diff)),
            "delta_erase_timestamps_mean": float(np.mean(d_erase)),
            "infer_latency_ms_per_batch_mean": float(np.mean(lat_ms)),
            "train_peak_vram_mib_mean": float(np.mean(vram_mib)),
        }

    # Pre-registered paired judgment: LMW-Mamba vs MW-CTAttn and Mamba-Dt
    verdict: dict[str, Any] = {}
    if all(k in by_arch for k in ("LMW-Mamba", "MW-CTAttn", "Mamba-Dt")):
        lmw_map = {int(r["seed"]): r for r in by_arch["LMW-Mamba"]}
        mw_map = {int(r["seed"]): r for r in by_arch["MW-CTAttn"]}
        mb_map = {int(r["seed"]): r for r in by_arch["Mamba-Dt"]}
        c_seeds = sorted(set(lmw_map) & set(mw_map) & set(mb_map))
        if c_seeds:
            diff_blk_vs_mw = [
                lmw_map[s]["eval_suite_d"]["nominal"]["long_blackout_nrmse"]
                - mw_map[s]["eval_suite_d"]["nominal"]["long_blackout_nrmse"]
                for s in c_seeds
            ]
            diff_ooo_vs_mb = [
                lmw_map[s]["eval_suite_d"]["ooo_decomposition"]["vis_arrival_overall_nrmse"]
                - mb_map[s]["eval_suite_d"]["ooo_decomposition"]["vis_arrival_overall_nrmse"]
                for s in c_seeds
            ]
            diff_dup_vs_mb = [
                lmw_map[s]["eval_suite_d"]["density_split"]["dup_burst_8x_overall_nrmse"]
                - mb_map[s]["eval_suite_d"]["density_split"]["dup_burst_8x_overall_nrmse"]
                for s in c_seeds
            ]
            verdict = {
                "seeds": c_seeds,
                "LMW_minus_MWCTAttn_long_blackout_nrmse": {
                    "per_seed": diff_blk_vs_mw,
                    "mean": float(np.mean(diff_blk_vs_mw)),
                    "direction": _sign_consistency(diff_blk_vs_mw),
                },
                "LMW_minus_MambaDt_ooo_arrival_nrmse": {
                    "per_seed": diff_ooo_vs_mb,
                    "mean": float(np.mean(diff_ooo_vs_mb)),
                    "direction": _sign_consistency(diff_ooo_vs_mb),
                },
                "LMW_minus_MambaDt_dup_burst_8x_nrmse": {
                    "per_seed": diff_dup_vs_mb,
                    "mean": float(np.mean(diff_dup_vs_mb)),
                    "direction": _sign_consistency(diff_dup_vs_mb),
                },
                "retain_hybrid_for_exp013": bool(
                    _sign_consistency(diff_blk_vs_mw) == "consistent_negative"
                    and _sign_consistency(diff_ooo_vs_mb) == "consistent_negative"
                ),
            }

    return {
        "exp": "Exp012_Mechanism_Verification",
        "version": EXP012_VERSION,
        "git_commit": git_commit,
        "gpu": gpu_info,
        "n_completed_units": len(recs),
        "by_arch": table,
        "hybrid_decision_verdict": verdict,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp012 ~2M Mechanism Verification Runner")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--work-dir", type=str, default="C:/opengen_exp012/work")
    parser.add_argument("--evidence-dir", type=str, default="exp012/evidence")
    parser.add_argument("--mode", type=str, choices=["smoke", "full"], default="full")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    repo_root = Path(args.repo_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    ev_dir = Path(args.evidence_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()
    git_commit = get_git_commit(repo_root)
    resume = not args.no_resume
    ledger_path = ev_dir / "ledger_exp012.jsonl"
    completed = load_completed_units(ledger_path) if resume else set()

    if args.mode == "smoke":
        seeds = [101]
        n_train, n_val, n_test, epochs, batch_size = 64, 16, 24, 2, 16
    else:
        seeds = list(args.seeds)
        n_train, n_val, n_test, epochs, batch_size = 3200, 384, 384, 60, 64

    t0 = time.perf_counter()
    print(f"=== EXP012 RUNNER ({args.mode}) === GPU={gpu_info['device']}")
    print(f"[Exp012] Simulating disjoint trajectories (train={n_train}, val={n_val}, test={n_test})...")
    t_grid, tr_states = simulate_exp012_hybrid_trajectories(np.random.default_rng(70001), n_train)
    _, va_states = simulate_exp012_hybrid_trajectories(np.random.default_rng(70002), n_val)
    _, te_states = simulate_exp012_hybrid_trajectories(np.random.default_rng(70003), n_test)

    va_ds = Exp012TrainValDataset(t_grid, va_states, seed=71500, paired_view=False)
    val_items = [va_ds[i] for i in range(len(va_ds))]
    eval_suite = build_standard_eval_suite_d(t_grid, te_states, seed=72001)

    for seed in seeds:
        tr_ds = Exp012TrainValDataset(t_grid, tr_states, seed=71000 + seed, paired_view=True)
        for arch in EXP012_MODELS:
            unit_id = f"exp012__{arch}__s{seed}"
            if resume and unit_id in completed:
                print(f"[Exp012] Skipping completed {unit_id}")
                continue

            print(f"\n[Exp012] Running {unit_id}...")
            set_seed(seed)
            model = build_exp012_model(arch, d_in=4, d_out=4, num_sources=16).to(device)
            n_params = count_parameters(model)

            gen = torch.Generator()
            gen.manual_seed(seed * 1000 + 12)
            tr_ldr = DataLoader(
                tr_ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=collate_exp012_batch
            )
            ckpt_dir = work_dir / "checkpoints" / unit_id
            train_info = train_t3a_dual_view(
                model, tr_ldr, val_items, device, ckpt_dir, epochs=epochs, batch_size=batch_size, lr=1e-3
            )
            suite_res = evaluate_full_standard_suite_d(model, eval_suite, batch_size=batch_size, device=device)

            rec = {
                "exp": "Exp012",
                "unit_id": unit_id,
                "arch": arch,
                "seed": seed,
                "n_params": n_params,
                "trained_param_sha256": state_dict_sha256(model),
                "git_commit": git_commit,
                "gpu": gpu_info,
                "status": "completed",
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "ckpt_best_path": str((ckpt_dir / "ckpt_best.pt").as_posix()),
                "train": train_info,
                "eval_suite_d": suite_res,
            }
            append_jsonl(ledger_path, rec)
            nm = suite_res["nominal"]
            od = suite_res["ooo_decomposition"]
            ds_m = suite_res["density_split"]
            print(
                f"[Exp012] DONE {unit_id}: state_est={nm['state_est_nrmse']:.4f}, "
                f"long_blk={nm['long_blackout_nrmse']:.4f} (VPT={nm['blackout_vpt_s']:.2f}s) | "
                f"OOO_arr={od['vis_arrival_overall_nrmse']:.4f} (d_ooo={od['delta_pure_ooo']:+.4f}) | "
                f"dup8x={ds_m['rel_deg_dup_burst_8x_pct']:+.1f}% | wall={train_info['train_wall_s']:.1f}s"
            )
            summary = summarize_exp012(ledger_path, git_commit, gpu_info)
            atomic_write_json(ev_dir / "summary_exp012.json", summary)

    summary = summarize_exp012(ledger_path, git_commit, gpu_info)
    atomic_write_json(ev_dir / "summary_exp012.json", summary)
    print(f"\n=== EXP012 FINISHED ({args.mode}) in {(time.perf_counter() - t0) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()
