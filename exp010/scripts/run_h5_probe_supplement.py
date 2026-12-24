"""H5 (Q4) Clean Probe Supplement on A6000:
  Part A (Zero-Training): Fixed-40ms within-stratum (``nominal_async`` ONLY, constant
    action delay = 40.0 ms) jitter-only ``true_force_age_ms`` & ``true_fast_abs_dF_dt``
    probes across 2.08M / 17.3M / 32.7M / 97.3M x B / C / D x seeds 501..503.
    Removes all cross-stratum ``delta`` correlation to test pure packet-jitter staleness.
  Part B (Aligned Stage 2 Dynamics): Re-runs ``s501`` probes_v2 snapshots (``step_400`` vs
    ``step_1200``) with the fixed A/B-aligned hidden-state collector across ``medium (2M)``
    and ``xl_30m (32.7M)`` on 4 time-necessary tasks (T1, T2a, T2b, T3a) x
    (``index_pos_fm``, ``rope_chronos_fm``, ``opengen_v0_fm``), verifying that timestamp-blind
    ``index_pos_fm`` scores ~0 while physical-time models cleanly encode physical time.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")

WS = Path(__file__).resolve().parents[2]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from exp010.eval.probes_v2 import nested_cv_ridge_probe, nonlinear_mlp_probe
from exp010.eval.twins_analytic import TWIN_TASKS, generate_analytic_twin_pairs
from exp010.scripts.reaudit_exp009_checkpoints import (
    DEFAULT_EXPECTED_SHA256,
    Exp009FrozenModelAdapter,
    _collate_records_to_batch,
    _legacy_fixed_alpha_probe,
    atomic_write_json,
    build_native_sealed_dataset,
    sha256_file,
)
from exp010.scripts.run_stage1_analytic_twins import train_one_unit


def run_part_a_fixed_40ms_jitter_probes(
    manifest_path: Path,
    ckpt_dir: Path,
    *,
    device: torch.device,
    seeds: tuple[int, ...] = (501, 502, 503),
    batch_size: int = 64,
) -> dict[str, Any]:
    """Zero-training probe strictly inside ``nominal_async`` (constant delta = 40.0 ms)."""
    t0 = time.time()
    records_by_arch, _ = build_native_sealed_dataset(
        manifest_path, ("B", "C", "D"), windows_per_ep=4
    )
    nom_by_arch = {
        arch: [r for r in recs if r.stratum == "nominal_async"]
        for arch, recs in records_by_arch.items()
    }
    # Verify constant 40.0 ms action delay inside nominal_async
    delays_ms = [r.record_delay_s * 1000.0 for r in nom_by_arch["C"]]
    assert max(delays_ms) - min(delays_ms) < 1e-3, f"Non-constant delay in nominal_async: {set(delays_ms)}"
    ages_ms = [
        float(r.batch_item.true_physical_targets["true_force_age_ms"].item())
        for r in nom_by_arch["C"]
    ]
    print(
        f"[Part A] nominal_async ONLY: n={len(nom_by_arch['C'])} windows, "
        f"scenes={len({r.scene_id for r in nom_by_arch['C']})}, "
        f"const_delay_ms={delays_ms[0]:.2f}, "
        f"true_force_age_ms mean={np.mean(ages_ms):.2f} std={np.std(ages_ms):.2f} "
        f"[{min(ages_ms):.1f}, {max(ages_ms):.1f}]",
        flush=True,
    )

    per_ckpt: list[dict[str, Any]] = []
    for scale in ("medium", "xl_15m", "xl_30m", "xxl_100m"):
        for arch in ("B", "C", "D"):
            recs = nom_by_arch[arch]
            ep_ids = [r.scene_id for r in recs]
            targets = {
                "true_force_age_ms": np.array(
                    [float(r.batch_item.true_physical_targets["true_force_age_ms"].item()) for r in recs],
                    dtype=np.float64,
                ),
                "true_fast_abs_dF_dt": np.array(
                    [float(r.batch_item.true_physical_targets["true_fast_abs_dF_dt"].item()) for r in recs],
                    dtype=np.float64,
                ),
                "true_fast_max_force_n": np.array(
                    [float(r.batch_item.true_physical_targets["true_fast_max_force_n"].item()) for r in recs],
                    dtype=np.float64,
                ),
            }
            for seed in seeds:
                cp = ckpt_dir / f"arch_scaling_main_{scale}__{arch}__pretrained_finetune__s{seed}.pt"
                if not cp.exists():
                    continue
                pl = torch.load(cp, map_location="cpu", weights_only=False)
                adapter = Exp009FrozenModelAdapter(
                    scale, pl["model_state_dict"], device=device, use_bf16=(device.type == "cuda")
                )
                del pl

                layer_lists: list[list[np.ndarray]] | None = None
                for st in range(0, len(recs), batch_size):
                    chunk = _collate_records_to_batch(recs[st : st + batch_size])
                    _, aux = adapter.predict_chunk(chunk, return_layer_hidden=True)
                    hl = aux["layer_hidden"]
                    if layer_lists is None:
                        layer_lists = [[] for _ in range(len(hl))]
                    for li, ht in enumerate(hl):
                        layer_lists[li].append(ht.numpy())
                assert layer_lists is not None
                feats = {f"L{li}": np.concatenate(parts, axis=0) for li, parts in enumerate(layer_lists)}

                peaks: dict[str, dict[str, float]] = {
                    t: {
                        "legacy_alpha10": -1.0,
                        "ridge_nested": -1.0,
                        "ridge_pca64": -1.0,
                        "mlp_nonlinear": -1.0,
                    }
                    for t in targets
                }
                for _lname, X in feats.items():
                    for tname, y in targets.items():
                        leg = _legacy_fixed_alpha_probe(X, y, ep_ids, n_cap=len(ep_ids), alpha=10.0)
                        rn = nested_cv_ridge_probe(X, y, ep_ids, n_folds=5, pca_dim=None, seed=202610)
                        rp = nested_cv_ridge_probe(X, y, ep_ids, n_folds=5, pca_dim=64, seed=202610)
                        mlp = nonlinear_mlp_probe(
                            X, y, ep_ids, n_folds=5, hidden_dim=128, max_epochs=60, patience=10,
                            seed=202610, device=device,
                        )
                        peaks[tname]["legacy_alpha10"] = max(peaks[tname]["legacy_alpha10"], leg)
                        peaks[tname]["ridge_nested"] = max(peaks[tname]["ridge_nested"], float(rn["r2"]))
                        peaks[tname]["ridge_pca64"] = max(peaks[tname]["ridge_pca64"], float(rp["r2"]))
                        peaks[tname]["mlp_nonlinear"] = max(peaks[tname]["mlp_nonlinear"], float(mlp["r2"]))

                row = {"scale": scale, "arch": arch, "seed": seed, "peak_layer_r2": peaks}
                per_ckpt.append(row)
                pa = peaks["true_force_age_ms"]
                print(
                    f"[Part A] {scale:8s} {arch} s{seed} | jitter_age_R2("
                    f"leg={pa['legacy_alpha10']:.3f}, nest={pa['ridge_nested']:.3f}, "
                    f"pca64={pa['ridge_pca64']:.3f}, mlp={pa['mlp_nonlinear']:.3f})",
                    flush=True,
                )
                del adapter
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    agg: dict[str, Any] = {}
    for scale in ("medium", "xl_15m", "xl_30m", "xxl_100m"):
        for arch in ("B", "C", "D"):
            sub = [r for r in per_ckpt if r["scale"] == scale and r["arch"] == arch]
            if not sub:
                continue
            entry: dict[str, Any] = {"n_seeds": len(sub), "targets": {}}
            for tname in ("true_force_age_ms", "true_fast_abs_dF_dt", "true_fast_max_force_n"):
                entry["targets"][tname] = {
                    m: round(float(np.mean([r["peak_layer_r2"][tname][m] for r in sub])), 4)
                    for m in ("legacy_alpha10", "ridge_nested", "ridge_pca64", "mlp_nonlinear")
                }
            agg[f"{scale}__{arch}"] = entry

    return {
        "gpu_training_steps": 0,
        "stratum": "nominal_async_only_const_40ms",
        "n_windows": len(nom_by_arch["C"]),
        "n_unique_scenes": len({r.scene_id for r in nom_by_arch["C"]}),
        "true_force_age_ms_stats": {
            "mean": round(float(np.mean(ages_ms)), 3),
            "std": round(float(np.std(ages_ms)), 3),
            "min": round(float(min(ages_ms)), 3),
            "max": round(float(max(ages_ms)), 3),
        },
        "wall_s": round(time.time() - t0, 2),
        "aggregate_by_scale_arch": agg,
        "per_checkpoint": per_ckpt,
    }


def run_part_b_aligned_stage2_probes(
    *,
    device: torch.device,
    steps: int = 1200,
) -> dict[str, Any]:
    """Re-run s501 Stage 2 probes_v2 snapshots (step_400 vs step_1200) with aligned A/B features."""
    t0 = time.time()
    tasks = (
        "T1_interval_velocity",
        "T2a_staleness_latest_age",
        "T2b_cross_modal_skew",
        "T3a_action_start_delay",
    )
    policies = ("index_pos_fm", "rope_chronos_fm", "opengen_v0_fm")
    scales = ("medium", "xl_30m")
    task_to_idx = {t: i for i, t in enumerate(TWIN_TASKS)}

    runs: dict[str, Any] = {}
    for task in tasks:
        ti = task_to_idx[task]
        tr = generate_analytic_twin_pairs(task, n_pairs=2048, n_obs=8, horizon=5, seed=100_000 + ti * 1000)
        va = generate_analytic_twin_pairs(task, n_pairs=256, n_obs=8, horizon=5, seed=900_000 + ti * 1000)
        for scale in scales:
            for pol in policies:
                rid = f"{scale}__{task}__{pol}__s501"
                unit = {
                    "run_id": rid,
                    "phase": "stage2_probe_supplement",
                    "scale": scale,
                    "task": task,
                    "policy": pol,
                    "seed": 501,
                }
                # IndexPos is timestamp-blind at any step; 200 steps suffices to verify R^2 ~ 0
                st = 200 if pol == "index_pos_fm" else steps
                row = train_one_unit(
                    unit,
                    tr,
                    va,
                    steps=st,
                    batch_pairs=32,
                    device=device,
                    use_bf16=(device.type == "cuda"),
                    run_cf_and_probes=True,
                )
                sn = row["probes_v2_snapshots"]
                last_k = f"step_{st}"
                first_k = sorted(sn.keys(), key=lambda x: int(x.split("_")[1]))[0]
                tk = next(iter(sn[last_k]["peak_layer_r2"].keys()))
                p_first = sn[first_k]["peak_layer_r2"][tk]
                p_last = sn[last_k]["peak_layer_r2"][tk]
                print(
                    f"[Part B] {scale:6s} {task:25s} {pol:15s} ratio={row['final_val']['rmse_over_bayes_floor']:.3f}x | "
                    f"{first_k}(rn={p_first['ridge_nested']:.3f},pca={p_first['ridge_pca_matched']:.3f},mlp={p_first['mlp_nonlinear']:.3f}) -> "
                    f"{last_k}(rn={p_last['ridge_nested']:.3f},pca={p_last['ridge_pca_matched']:.3f},mlp={p_last['mlp_nonlinear']:.3f}) | {row['wall_s']:.1f}s",
                    flush=True,
                )
                runs[rid] = {
                    "scale": scale,
                    "task": task,
                    "policy": pol,
                    "steps": st,
                    "wall_s": row["wall_s"],
                    "final_val": row["final_val"],
                    "dynamics": row["dynamics"],
                    "probes_v2_snapshots": sn,
                }

    return {
        "n_runs": len(runs),
        "total_gpu_train_steps": sum(int(r["steps"]) for r in runs.values()),
        "wall_s": round(time.time() - t0, 2),
        "runs": runs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp010 H5 Probe Supplement (Fixed-40ms + Aligned Stage 2)")
    parser.add_argument(
        "--sealed-manifest",
        type=Path,
        default=Path(r"C:\opengen_exp009\datasets_exp009\exp009_sealed_test_512\manifest.json"),
    )
    parser.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\opengen_exp009\ckpts"))
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path(r"C:\opengen_exp010\out_reaudit_exp009\h5_probe_supplement_summary.json"),
    )
    parser.add_argument("--steps", type=int, default=1200)
    args = parser.parse_args()

    sha = sha256_file(args.sealed_manifest)
    if sha != DEFAULT_EXPECTED_SHA256:
        raise RuntimeError(f"Manifest SHA mismatch: {sha}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    part_a = run_part_a_fixed_40ms_jitter_probes(args.sealed_manifest, args.ckpt_dir, device=device)
    part_b = run_part_b_aligned_stage2_probes(device=device, steps=args.steps)
    out = {
        "part_a_exp009_fixed_40ms_jitter_probes": part_a,
        "part_b_stage2_aligned_time_necessary_probes": part_b,
    }
    atomic_write_json(args.out_json, out)
    print(f"DONE: H5 Probe Supplement -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
