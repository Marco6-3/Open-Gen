"""Unified fault-tolerant, resumable runner for Exp011B (Steps 1-4) on CPU or RTX A6000."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Ensure Windows conda/venv CUDA NVRTC DLL directories (e.g. venv\bin) are on PATH before importing torch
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

import torch

from exp011_mve.runner import atomic_write_json, get_gpu_info, load_completed_units
from exp011b import BASELINE_EXP011_COMMIT, DEFAULT_SEEDS
from exp011b.ledger_audit import audit_exp011_mve6_ledger
from exp011b.mve3_causal import run_step2_mve3_causal
from exp011b.mve5_probe import run_step4_mve5_probe
from exp011b.mve6_sira_split import run_step3_mve6_sira_split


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


def build_overall_verdict(
    step1: dict[str, Any] | None,
    step2: dict[str, Any] | None,
    step3: dict[str, Any] | None,
    step4: dict[str, Any] | None,
    git_commit: str,
    gpu_info: dict[str, str],
) -> dict[str, Any]:
    """Synthesize decision rules defined in NEXT.md for Exp011B."""
    verdict: dict[str, Any] = {
        "exp": "Exp011B_Causal_Controls_Verdict",
        "baseline_exp011_commit": BASELINE_EXP011_COMMIT,
        "code_git_commit": git_commit,
        "gpu": gpu_info,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if step2 is not None and "by_model" in step2:
        m_s5 = step2["by_model"].get("S5-VarDt(stream)", {}).get("by_p_ooo", {}).get("ooo_30", {})
        m_mamba = step2["by_model"].get("Mamba-Dt(stream)", {}).get("by_p_ooo", {}).get("ooo_30", {})
        m_ct = step2["by_model"].get("Trans-CTRoPE(t_obs)", {}).get("by_p_ooo", {}).get("ooo_30", {})
        verdict["q1_pure_arrival_order_vs_missingness_at_p30"] = {
            "S5_VarDt_stream": {
                "delta_missing_mean": m_s5.get("delta_missing_mean"),
                "delta_pure_ooo_mean": m_s5.get("delta_pure_ooo_mean"),
                "dr_pure_ooo_mean": m_s5.get("dr_pure_ooo_mean"),
                "pure_ooo_direction": m_s5.get("delta_pure_ooo_direction"),
            },
            "Mamba_Dt_stream": {
                "delta_missing_mean": m_mamba.get("delta_missing_mean"),
                "delta_pure_ooo_mean": m_mamba.get("delta_pure_ooo_mean"),
                "dr_pure_ooo_mean": m_mamba.get("dr_pure_ooo_mean"),
                "pure_ooo_direction": m_mamba.get("delta_pure_ooo_direction"),
            },
            "Trans_CTRoPE_t_obs": {
                "delta_missing_mean": m_ct.get("delta_missing_mean"),
                "delta_pure_ooo_mean": m_ct.get("delta_pure_ooo_mean"),
                "dr_pure_ooo_mean": m_ct.get("dr_pure_ooo_mean"),
                "pure_ooo_direction": m_ct.get("delta_pure_ooo_direction"),
            },
        }

    if step3 is not None and "by_regime" in step3:
        sira_judgment: dict[str, Any] = {}
        for reg in ("fixed_steps", "fixed_time"):
            pc = step3["by_regime"].get(reg, {}).get("paired_contrasts", {})
            sira_judgment[reg] = {
                arch: {
                    "T3a_minus_T2_mean": pc[arch]["dual_view_effect_T3a_minus_T2"]["mean"],
                    "T3a_minus_T2_direction": pc[arch]["dual_view_effect_T3a_minus_T2"]["direction"],
                    "T3b_minus_T3a_mean": pc[arch]["sira_alignment_effect_T3b_minus_T3a"]["mean"],
                    "T3b_minus_T3a_direction": pc[arch]["sira_alignment_effect_T3b_minus_T3a"]["direction"],
                    "counterexample_seeds": pc[arch]["sira_alignment_effect_T3b_minus_T3a"][
                        "counterexample_seeds_where_T3b_worse_than_T3a"
                    ],
                }
                for arch in pc
            }
        verdict["q2_dual_view_vs_sira_alignment"] = sira_judgment

    if step4 is not None and "by_model" in step4:
        verdict["mve5_locked_probe_k64"] = {
            lbl: {
                "id_pred_nrmse_mean": info["by_k"]["k64"]["id_pred_nrmse_mean"],
                "id_probe_r2_omega0_mean": info["by_k"]["k64"]["id_probe_r2_omega0_mean"],
                "ood_pred_nrmse_mean": info["by_k"]["k64"]["ood_pred_nrmse_mean"],
                "ood_probe_r2_omega0_mean": info["by_k"]["k64"]["ood_probe_r2_omega0_mean"],
                "id_to_ood_transfer_r2_omega0_mean": info["by_k"]["k64"][
                    "id_to_ood_linear_transfer_r2_omega0_mean"
                ],
            }
            for lbl, info in step4["by_model"].items()
            if "k64" in info.get("by_k", {})
        }

    if step1 is not None:
        verdict["step1_mve6_historical_stop_reasons"] = step1.get("stop_reason_totals", {})

    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp011B Causal Controls Runner (Steps 1-4)")
    parser.add_argument("--repo-root", type=str, default=".")
    parser.add_argument("--work-dir", type=str, default="C:/opengen_exp011b/runs")
    parser.add_argument("--evidence-dir", type=str, default="exp011b/evidence")
    parser.add_argument("--drive-dir", type=str, default="")
    parser.add_argument("--mode", type=str, choices=["smoke", "full"], default="full")
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["step1", "step2", "step3", "step4"],
        default=["step1", "step2", "step3", "step4"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--mve6-wall-s", type=float, default=120.0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    repo_root = Path(args.repo_root).resolve()
    work_dir = Path(args.work_dir).resolve()
    evidence_dir = Path(args.evidence_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_info = get_gpu_info()
    git_commit = get_git_commit(repo_root)
    resume = not args.no_resume
    ledger_path = evidence_dir / "ledger_exp011b.jsonl"
    completed_ids = load_completed_units(ledger_path) if resume else set()

    t0 = time.perf_counter()
    manifest = {
        "exp": "Exp011B",
        "mode": args.mode,
        "steps": args.steps,
        "seeds": args.seeds if args.mode == "full" else [101],
        "baseline_exp011_commit": BASELINE_EXP011_COMMIT,
        "git_commit": git_commit,
        "gpu": gpu_info,
        "torch_version": torch.__version__,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    atomic_write_json(evidence_dir / "run_manifest_exp011b.json", manifest)
    print("=== EXP011B CAUSAL CONTROLS RUNNER ===", json.dumps(manifest, indent=2))

    step1_res = step2_res = step3_res = step4_res = None

    # Step 1: Historical MVE-6 Ledger Audit (pure CPU)
    if "step1" in args.steps:
        hist_ledger = repo_root / "exp011_mve" / "evidence" / "ledger.jsonl"
        drive_p = Path(args.drive_dir) if args.drive_dir else None
        step1_res = audit_exp011_mve6_ledger(hist_ledger, drive_dir=drive_p)
        atomic_write_json(evidence_dir / "step1_mve6_ledger_audit.json", step1_res)
        print(
            f"[Step 1] Audited {step1_res['n_mve6_units']} MVE-6 units: "
            f"stop_reasons={step1_res['stop_reason_totals']}"
        )

    if args.mode == "smoke":
        seeds = [101]
        cfg2 = dict(n_train=64, n_val=16, n_test=24, epochs=2, batch_size=16)
        cfg3 = dict(
            n_train=64,
            n_val=16,
            n_test=24,
            fixed_epochs=2,
            fixed_wall_s=3.0,
            max_epochs_wall=12,
            batch_size=16,
        )
        cfg4 = dict(
            n_train=64,
            n_val=16,
            n_test=30,
            n_probe_train=40,
            n_probe_val=20,
            epochs=2,
            batch_size=16,
        )
    else:
        seeds = list(args.seeds)
        cfg2 = dict(n_train=2400, n_val=384, n_test=384, epochs=25, batch_size=64)
        cfg3 = dict(
            n_train=2400,
            n_val=384,
            n_test=384,
            fixed_epochs=60,
            fixed_wall_s=float(args.mve6_wall_s),
            max_epochs_wall=180,
            batch_size=32,
        )
        cfg4 = dict(
            n_train=3000,
            n_val=384,
            n_test=384,
            n_probe_train=512,
            n_probe_val=256,
            epochs=25,
            batch_size=64,
        )

    if "step2" in args.steps:
        step2_res = run_step2_mve3_causal(
            work_dir=work_dir,
            ledger_path=ledger_path,
            device=device,
            seeds=seeds,
            resume=resume,
            completed_ids=completed_ids,
            gpu_info=gpu_info,
            git_commit=git_commit,
            **cfg2,
        )
        atomic_write_json(evidence_dir / "step2_mve3_causal_summary.json", step2_res)

    if "step3" in args.steps:
        step3_res = run_step3_mve6_sira_split(
            work_dir=work_dir,
            ledger_path=ledger_path,
            device=device,
            seeds=seeds,
            resume=resume,
            completed_ids=completed_ids,
            gpu_info=gpu_info,
            git_commit=git_commit,
            **cfg3,
        )
        atomic_write_json(evidence_dir / "step3_mve6_sira_split_summary.json", step3_res)

    if "step4" in args.steps:
        step4_res = run_step4_mve5_probe(
            work_dir=work_dir,
            ledger_path=ledger_path,
            device=device,
            seeds=seeds,
            resume=resume,
            completed_ids=completed_ids,
            gpu_info=gpu_info,
            git_commit=git_commit,
            **cfg4,
        )
        atomic_write_json(evidence_dir / "step4_mve5_probe_summary.json", step4_res)

    # Reload any previously saved step summaries if running subset of steps
    if step1_res is None and (evidence_dir / "step1_mve6_ledger_audit.json").exists():
        step1_res = json.loads((evidence_dir / "step1_mve6_ledger_audit.json").read_text(encoding="utf-8"))
    if step2_res is None and (evidence_dir / "step2_mve3_causal_summary.json").exists():
        step2_res = json.loads((evidence_dir / "step2_mve3_causal_summary.json").read_text(encoding="utf-8"))
    if step3_res is None and (evidence_dir / "step3_mve6_sira_split_summary.json").exists():
        step3_res = json.loads((evidence_dir / "step3_mve6_sira_split_summary.json").read_text(encoding="utf-8"))
    if step4_res is None and (evidence_dir / "step4_mve5_probe_summary.json").exists():
        step4_res = json.loads((evidence_dir / "step4_mve5_probe_summary.json").read_text(encoding="utf-8"))

    verdict = build_overall_verdict(step1_res, step2_res, step3_res, step4_res, git_commit, gpu_info)
    atomic_write_json(evidence_dir / "exp011b_overall_verdict.json", verdict)
    print(f"\n=== EXP011B FINISHED ({args.mode}) in {(time.perf_counter() - t0) / 60.0:.2f} min ===")


if __name__ == "__main__":
    main()
