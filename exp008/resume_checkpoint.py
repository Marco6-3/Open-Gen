"""Atomic SHA-256-verified checkpointing and bit-exact 20 vs 10+10 subprocess resume proof."""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import opengen_lab.gen_core as core


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def save_atomic_checkpoint(
    ckpt_dir: Path,
    tag: str,
    payload: dict[str, Any],
    *,
    keep_last: int = 2,
    is_milestone: bool = False,
) -> dict[str, Any]:
    """Write checkpoint to temp file, verify SHA-256 by read-back, then update latest.json."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    target = ckpt_dir / f"{tag}.pt"
    tmp = ckpt_dir / f".{tag}.pt.tmp.{os.getpid()}"
    torch.save(payload, tmp)
    expected_sha = _sha256(tmp)
    tmp.replace(target)
    readback_sha = _sha256(target)
    if readback_sha != expected_sha:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Checkpoint SHA-256 read-back mismatch for {target}")

    meta = {
        "tag": tag,
        "path": str(target),
        "sha256": readback_sha,
        "bytes": target.stat().st_size,
        "step": int(payload.get("step", 0)),
        "is_milestone": is_milestone,
    }
    latest_path = ckpt_dir / "latest.json"
    hist_path = ckpt_dir / "history.json"
    history = json.loads(hist_path.read_text(encoding="utf-8")) if hist_path.exists() else []
    history.append(meta)

    # Prune old non-milestone checkpoints beyond keep_last
    non_mile = [h for h in history if not h.get("is_milestone")]
    if len(non_mile) > keep_last:
        to_drop = {h["path"] for h in non_mile[:-keep_last]}
        for p_str in to_drop:
            p = Path(p_str)
            if p.exists():
                p.unlink()
        history = [h for h in history if h["path"] not in to_drop]

    tmp_h = hist_path.with_suffix(".json.tmp")
    tmp_h.write_text(json.dumps(history, indent=2), encoding="utf-8")
    tmp_h.replace(hist_path)

    tmp_l = latest_path.with_suffix(".json.tmp")
    tmp_l.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    tmp_l.replace(latest_path)
    return meta


def load_verified_checkpoint(ckpt_dir: Path, device: str | torch.device = "cpu") -> dict[str, Any]:
    latest = json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8"))
    path = Path(latest["path"])
    actual_sha = _sha256(path)
    if actual_sha != latest["sha256"]:
        raise RuntimeError(f"Checkpoint integrity failure for {path}: expected {latest['sha256']}, got {actual_sha}")
    return torch.load(path, map_location=device, weights_only=False)


def _deterministic_batch(cfg, seed: int, step_idx: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed * 10000 + step_idx)
    b = 4
    seq_len = 14
    proprio = torch.randn(b, seq_len, 32, generator=g)
    times = torch.linspace(0.0, 0.60, seq_len).unsqueeze(0).expand(b, -1).contiguous()
    q_times = torch.full((b, 1), 0.64)
    prefs = torch.randn(b, 1, 1, 8, generator=g) * 0.1
    tgts = torch.randn(b, 1, cfg.action_space.horizon, 8, generator=g) * 0.2
    pnow = proprio[:, -1:]
    batch = core.pack_sensorimotor_batch(
        cfg,
        proprio_seq=proprio,
        proprio_times=times,
        query_times=q_times,
        action_prefixes=prefs,
        action_targets=tgts,
        proprio_At_queries=pnow,
    )
    return batch.to(device)


def _run_segment(
    start_step: int,
    end_step: int,
    device_str: str,
    seed: int,
    scale: str,
    save_dir: Path | None,
    resume_dir: Path | None,
    out_log: Path,
    out_final: Path,
) -> None:
    torch.use_deterministic_algorithms(False)
    device = torch.device(device_str)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    cfg = core.make_lab_gen_config(scale, horizon=4)
    model = core.build_lab_gen_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    if resume_dir is not None:
        ckpt = load_verified_checkpoint(resume_dir, device=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        torch.set_rng_state(ckpt["torch_rng_cpu"].cpu())
        if device.type == "cuda" and ckpt.get("torch_rng_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in ckpt["torch_rng_cuda"]])
        random.setstate(ckpt["py_rng"])
        np.random.set_state(ckpt["np_rng"])
        assert int(ckpt["step"]) == start_step

    losses = []
    model.train()
    for st in range(start_step, end_step):
        batch = _deterministic_batch(cfg, seed, st, device)
        opt.zero_grad(set_to_none=True)
        torch.manual_seed(seed + st + 50000)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + st + 50000)
        loss, _ = core.compute_opengen_training_loss(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append({"step": st, "loss": float(loss.detach().item())})

    if save_dir is not None:
        payload = {
            "step": end_step,
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "torch_rng_cpu": torch.get_rng_state(),
            "torch_rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "py_rng": random.getstate(),
            "np_rng": np.random.get_state(),
            "seed": seed,
            "scale": scale,
        }
        save_atomic_checkpoint(save_dir, f"step_{end_step:04d}", payload, is_milestone=True)

    out_log.write_text("\n".join(json.dumps(r) for r in losses) + "\n", encoding="utf-8")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_final)


def run_20_vs_10plus10_proof(
    work_dir: Path,
    out_json: Path,
    *,
    device: str = "cpu",
    scale: str = "medium",
    seed: int = 501,
) -> dict[str, Any]:
    """Run 20 continuous steps vs 10 + 10 fresh-subprocess resumed steps."""
    work_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    base_cmd = [py, "-m", "exp008.resume_checkpoint", "--worker", "--device", device, "--scale", scale, "--seed", str(seed)]

    # 1. Continuous 0 -> 20
    c_log = work_dir / "cont_20.jsonl"
    c_fin = work_dir / "cont_20.pt"
    subprocess.run(base_cmd + ["--start", "0", "--end", "20", "--out-log", str(c_log), "--out-final", str(c_fin)], check=True)

    # 2. Split part 1: 0 -> 10 (save verified checkpoint)
    ckpt_dir = work_dir / "ckpt"
    p1_log = work_dir / "part1_10.jsonl"
    p1_fin = work_dir / "part1_10.pt"
    subprocess.run(base_cmd + ["--start", "0", "--end", "10", "--save-dir", str(ckpt_dir), "--out-log", str(p1_log), "--out-final", str(p1_fin)], check=True)

    # 3. Fresh subprocess part 2: 10 -> 20 (resume from verified checkpoint)
    p2_log = work_dir / "part2_10.jsonl"
    p2_fin = work_dir / "part2_10.pt"
    subprocess.run(base_cmd + ["--start", "10", "--end", "20", "--resume-dir", str(ckpt_dir), "--out-log", str(p2_log), "--out-final", str(p2_fin)], check=True)

    sd_c = torch.load(c_fin, map_location="cpu", weights_only=True)
    sd_r = torch.load(p2_fin, map_location="cpu", weights_only=True)
    max_param_diff = max(float((sd_c[k] - sd_r[k]).abs().max().item()) for k in sd_c)

    lc = [json.loads(ln)["loss"] for ln in c_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lr1 = [json.loads(ln)["loss"] for ln in p1_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lr2 = [json.loads(ln)["loss"] for ln in p2_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lr_all = lr1 + lr2
    max_loss_diff = max(abs(a - b) for a, b in zip(lc, lr_all))

    report = {
        "device": device,
        "scale": scale,
        "seed": seed,
        "max_final_param_abs_diff": max_param_diff,
        "max_step_loss_abs_diff": max_loss_diff,
        "bit_exact": max_param_diff == 0.0 and max_loss_diff == 0.0,
        "ckpt_meta": json.loads((ckpt_dir / "latest.json").read_text(encoding="utf-8")),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Exp008 atomic checkpoint & 20 vs 10+10 subprocess resume proof")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--scale", type=str, default="medium")
    p.add_argument("--seed", type=int, default=501)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=20)
    p.add_argument("--save-dir", type=Path, default=None)
    p.add_argument("--resume-dir", type=Path, default=None)
    p.add_argument("--out-log", type=Path, default=None)
    p.add_argument("--out-final", type=Path, default=None)
    p.add_argument("--work-dir", type=Path, default=Path("/home/antigravity/exp008_cache/resume_proof"))
    p.add_argument("--out-json", type=Path, default=Path(__file__).resolve().parent / "evidence" / "resume_20_vs_10plus10.json")
    args = p.parse_args()

    if args.worker:
        _run_segment(args.start, args.end, args.device, args.seed, args.scale, args.save_dir, args.resume_dir, args.out_log, args.out_final)
    else:
        print(json.dumps(run_20_vs_10plus10_proof(args.work_dir, args.out_json, device=args.device, scale=args.scale, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
