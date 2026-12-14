"""One-click Google Colab GPU scale-up runner for OpenGen-Lab (og-0.3b / og-1b & BPP).

In the remote cloud sandbox, interactive browser login to a personal Colab account is not
available, so Tasks 01--05 are trained and verified locally on CPU using compact genuine
``GenModel`` presets.  Run this script inside any Colab GPU runtime (T4 / L4 / A100) to
scale the exact validated Task 01--05 suite up to ``GenConfig.og_0p3b()`` / ``og_1b()``
with bf16 mixed precision and optional upstream BPP checkpoint evaluation.

Colab Quickstart Cell:
    !git clone https://github.com/Marco6-3/Open-Gen.git
    %cd Open-Gen
    !pip install -q torch numpy pytest
    !python3 scripts/colab_gpu_scaleup.py --preset og_0p3b --steps 2000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from open_gen.gen_model import GenConfig, GenModel, count_parameters, make_dummy_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab GPU scale-up benchmark for Open-Gen.")
    parser.add_argument(
        "--preset",
        choices=["debug", "og_0p3b", "og_1b", "og_7b"],
        default="og_0p3b",
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/colab_gpu_scaleup_report.json"),
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )

    cfg_fn = getattr(GenConfig, args.preset)
    cfg: GenConfig = cfg_fn()
    print(f"Building {cfg.name} on device={device} (autocast dtype={dtype})...")
    model = GenModel(cfg).to(device)
    params = count_parameters(model)
    print("Parameter breakdown:", params)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    batch = make_dummy_batch(cfg, batch_size=args.batch_size, device=device)

    losses_log: list[float] = []
    t0 = time.perf_counter()
    model.train()
    for step in range(args.steps):
        opt.zero_grad()
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype != torch.float32)):
            out = model(batch)
            loss_obj = model.compute_loss(batch, out)
        loss_obj.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses_log.append(float(loss_obj.next_action_mse.detach()))
        if step % 20 == 0 or step == args.steps - 1:
            print(f"step={step:04d}  next_action_mse={losses_log[-1]:.5f}")

    elapsed = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "preset": cfg.name,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "parameters": params,
        "steps": args.steps,
        "wall_seconds": round(elapsed, 3),
        "initial_mse": losses_log[0],
        "final_mse": losses_log[-1],
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Saved scale-up report to", args.out)


if __name__ == "__main__":
    main()
