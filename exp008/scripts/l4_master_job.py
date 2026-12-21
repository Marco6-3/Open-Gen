"""Modular GPU execution script run inside Colab L4 VM (exp008-l4) — REAL 3D MuJoCo Edition.

Supports stage selection via ``EXP008_L4_STAGE`` (default ``"all"``):
  - ``1_env_and_smoke``: CUDA / VRAM snapshot, 007 ``--cuda-smoke``, Panda MJCF build
  - ``2_resume_proof``: 20 vs 10+10 GPU subprocess checkpoint resume proof (max_diff == 0.0)
  - ``3_008a``: Full 008A 2.08M (medium) gradient audit + Draw2D 48-sample paired 501-503
      ablation (1500/300 steps, bs=32) + saves real ``.pt`` checkpoint
  - ``4_mujoco3d_seed``: ONE ``(EXP008_L4_SPLIT, EXP008_L4_SEED)`` shard trained from
      ``stage2_2048`` + real 3D MuJoCo closed loop; saves real milestone & final ``.pt``
      checkpoints for ``dev_501_505`` seed ``501`` rep ``C``
  - ``5_finalize``: Aggregates 10 seed shards, Holm correction, 0/10/20ms reflex table,
      S2 async matrix, and writes ``SHA256SUMS.txt``
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _write_sha256_manifest(out: Path) -> int:
    sums = []
    for p in sorted(out.rglob("*")):
        if not p.is_file() or p.name == "SHA256SUMS.txt":
            continue
        rel = p.relative_to(out).as_posix()
        sums.append(f"{_sha256(p)}  {rel}")
    (out / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return len(sums)


def main() -> None:
    os.chdir("/content/open_gen_ws")
    sys.path.insert(0, "/content/open_gen_ws")
    os.environ["EXP008_CACHE_DIR"] = "/content/open_gen_cache"
    stage = os.environ.get("EXP008_L4_STAGE", "all")
    out = Path("/content/exp008_out")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    if stage in ("all", "1_env_and_smoke"):
        env_info = {
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_total_mib": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
        (out / "l4_gpu_env.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
        print("=== L4 ENV ===", json.dumps(env_info), flush=True)
        if not env_info["cuda_available"]:
            raise RuntimeError("CUDA not available!")

        smoke = subprocess.check_output(
            [sys.executable, "-B", "-X", "utf8", "scripts/check_evidence.py", "--cuda-smoke"],
            text=True,
        )
        (out / "l4_cuda_smoke.json").write_text(smoke, encoding="utf-8")
        print("=== CUDA SMOKE OK ===", flush=True)

        subprocess.run([
            sys.executable, "-m", "exp008.mjcf_assets",
            "--panda-dir", "/content/open_gen_cache/mujoco_menagerie/franka_emika_panda",
            "--out-dir", "/content/open_gen_ws/exp008/assets/generated",
        ], check=True)
        print("=== MJCF BUILT ON L4 ===", flush=True)

    if stage in ("all", "2_resume_proof"):
        subprocess.run([
            sys.executable, "-m", "exp008.resume_checkpoint",
            "--device", "cuda", "--scale", "medium", "--seed", "501",
            "--work-dir", "/content/resume_proof_gpu",
            "--out-json", str(out / "resume_20_vs_10plus10_gpu.json"),
        ], check=True)
        print("=== GPU RESUME PROOF OK ===", flush=True)

    if stage in ("all", "3_008a"):
        from exp008.gripper_008a import (
            run_008a_draw2d_48_ablation,
            run_two_step_gradient_audit,
        )
        g_audit = run_two_step_gradient_audit(scale="medium", seed=501)
        (out / "l4_008a_grad_audit.json").write_text(json.dumps(g_audit, indent=2), encoding="utf-8")
        d48 = run_008a_draw2d_48_ablation(
            out, device_str="cuda", seeds=(501, 502, 503), scale="medium",
            unified_steps=1500, draw_steps=300, batch_size=32, ckpt_out_dir=out,
        )
        print(
            "=== 008A DRAW48 DONE ===",
            json.dumps({
                "measured_train_steps_total": d48.get("measured_train_steps_total", 0),
                "wall_s": round(time.time() - t_start, 1),
            }),
            flush=True,
        )

    if stage == "4_mujoco3d_seed":
        from exp008.mujoco_3d_closed_loop import run_mujoco_3d_single_seed

        split_label = os.environ["EXP008_L4_SPLIT"]
        seed = int(os.environ["EXP008_L4_SEED"])
        sh = run_mujoco_3d_single_seed(
            out,
            split_label=split_label,
            seed=seed,
            manifest_path=Path("/content/open_gen_cache/datasets/stage2_2048/manifest.json"),
            data_root_override=Path("/content/open_gen_cache/datasets/stage2_2048"),
            device_str="cuda",
            scale="medium",
            train_steps=350,
            batch_size=16,
            n_trials_per_cell=24,
            ckpt_out_dir=out,
        )
        print(
            "=== MUJOCO3D SEED DONE ===",
            json.dumps({
                "split": split_label,
                "seed": seed,
                "measured_train_steps": sh["measured_train_steps"],
                "measured_eval_episodes": sh["measured_eval_episodes"],
                "ckpts": [c["name"] for c in sh["saved_checkpoints"]],
                "wall_s": round(time.time() - t_start, 1),
            }),
            flush=True,
        )

    if stage == "all":
        from exp008.mujoco_3d_closed_loop import run_mujoco_3d_closed_loop_suite

        res = run_mujoco_3d_closed_loop_suite(
            out,
            manifest_path=Path("/content/open_gen_cache/datasets/stage2_2048/manifest.json"),
            data_root_override=Path("/content/open_gen_cache/datasets/stage2_2048"),
            device_str="cuda",
            scale="medium",
            train_steps=350,
            batch_size=16,
            n_trials_per_cell=24,
            dev_seeds=(501, 502, 503, 504, 505),
            confirm_seeds=(601, 602, 603, 604, 605),
        )
        n_files = _write_sha256_manifest(out)
        print(
            "=== ALL L4 REAL-3D OUTPUTS READY ===",
            json.dumps({
                "wall_s": round(time.time() - t_start, 1),
                "files": n_files,
                "measured_train_steps_total": res.get("measured_train_steps_total", 0),
                "primary_dev": res["dev_501_505"]["delay_40ms_jitter35ms_drop35pct"]["mean_force_rmse_n"],
            }),
            flush=True,
        )

    if stage == "5_finalize":
        from exp008.mujoco_3d_closed_loop import finalize_mujoco_3d_from_shards

        res = finalize_mujoco_3d_from_shards(
            out,
            device_str="cuda",
            scale="medium",
            train_steps=350,
            n_trials_per_cell=24,
            dev_seeds=(501, 502, 503, 504, 505),
            confirm_seeds=(601, 602, 603, 604, 605),
        )
        n_files = _write_sha256_manifest(out)
        print(
            "=== L4 FINALIZE DONE ===",
            json.dumps({
                "wall_s": round(time.time() - t_start, 1),
                "files": n_files,
                "measured_train_steps_total": res.get("measured_train_steps_total", 0),
                "primary_dev": res["dev_501_505"]["delay_40ms_jitter35ms_drop35pct"]["mean_force_rmse_n"],
            }),
            flush=True,
        )


if __name__ == "__main__":
    main()
