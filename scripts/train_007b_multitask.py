#!/usr/bin/env python3
"""CLI entrypoint for exp_007B four-task GPU training and subprocess resume verification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from opengen_lab.train_007b import (  # noqa: E402
    compare_continuous_vs_subprocess_resume,
    resolve_device,
    run_training_segment,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="exp_007B four-task training & resume runner")
    parser.add_argument("--device", default="cuda", help="cuda, cuda:0, or cpu (no silent fallback)")
    parser.add_argument("--scale", default="medium", choices=("tiny", "small", "medium", "large"))
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--seed", type=int, default=501)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--total-schedule-steps", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("experiments/exp_007_eval_gpu/run_007b"))
    parser.add_argument("--log-name", default="steps.jsonl")
    parser.add_argument("--save-ckpt", type=Path, default=None)
    parser.add_argument("--resume-ckpt", type=Path, default=None)
    parser.add_argument("--compare-resume", action="store_true")
    parser.add_argument("--run-eval", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--tol", type=float, default=1e-5)
    args = parser.parse_args()

    if args.compare_resume:
        report = compare_continuous_vs_subprocess_resume(
            device_str=args.device,
            scale=args.scale,
            horizon=args.horizon,
            seed=args.seed,
            batch_size=args.batch_size,
            total_steps=args.steps,
            out_dir=args.out_dir,
            run_eval=args.run_eval,
            tol=args.tol,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    device = resolve_device(args.device)
    total_sched = args.total_schedule_steps if args.total_schedule_steps is not None else args.steps
    summary = run_training_segment(
        device=device,
        scale=args.scale,
        horizon=args.horizon,
        seed=args.seed,
        batch_size=args.batch_size,
        steps=args.steps,
        total_schedule_steps=total_sched,
        out_dir=args.out_dir,
        log_name=args.log_name,
        save_ckpt=args.save_ckpt,
        resume_ckpt=args.resume_ckpt,
        run_eval=args.run_eval,
        use_bf16=args.bf16,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
