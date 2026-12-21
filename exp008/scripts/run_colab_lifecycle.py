"""Safe host-side driver for official ~/exp008-auth/colab8 CLI wrapper.

Strictly:
  - Never initiates login and never reads/copies/prints anything in ~/exp008-auth.
  - Checks ``[ -f ~/exp008-auth/verified ]`` before every command.
  - Uses ``stdin=subprocess.DEVNULL`` on non-stdin calls.
  - Passes ``--timeout 600`` to EVERY ``colab8 exec`` call so silent GPU training never
    hits the 30s default idle TimeoutError.
  - Runs L4 stages modularly with immediate incremental artifact & ``.pt`` checkpoint
    download after every stage/seed (resuming skipped shards on retry).
  - Enforces single-card execution on Big-GPU (NO unconditional card-chaining loop!).
  - Manages at most 1 VM named ``exp008-l4`` or ``exp008-big-*``; never touches foreign VMs.
  - Always stops the owned VM and verifies release in ``finally:``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

COLAB8 = Path.home() / "exp008-auth" / "colab8"
VERIFIED_MARKER = Path.home() / "exp008-auth" / "verified"
REPO_ROOT = Path("/home/antigravity/Open-Gen")
CACHE_DIR = Path("/home/antigravity/exp008_cache")
EXEC_IDLE_TIMEOUT_S = 600
EXEC_SUBPROC_TIMEOUT_S = 900

MUJOCO3D_SEEDS: list[tuple[str, int]] = (
    [("dev_501_505", s) for s in (501, 502, 503, 504, 505)]
    + [("confirm_601_605_sealed", s) for s in (601, 602, 603, 604, 605)]
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _colab(args: list[str], timeout: int = 300) -> tuple[int, str, str]:
    if not VERIFIED_MARKER.exists():
        raise RuntimeError("~/exp008-auth/verified marker missing; refusing colab8 invocation.")
    proc = subprocess.run(
        [str(COLAB8), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _colab_exec_inline(
    session_name: str,
    code: str,
    *,
    exec_timeout_s: int = EXEC_IDLE_TIMEOUT_S,
    subproc_timeout_s: int = EXEC_SUBPROC_TIMEOUT_S,
) -> tuple[int, str, str]:
    if not VERIFIED_MARKER.exists():
        raise RuntimeError("~/exp008-auth/verified marker missing; refusing colab8 invocation.")
    proc = subprocess.run(
        [str(COLAB8), "exec", "-s", session_name, "--timeout", str(exec_timeout_s)],
        input=code,
        capture_output=True,
        text=True,
        timeout=subproc_timeout_s,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _colab_exec_file(
    session_name: str,
    script_path: Path,
    *,
    env: dict[str, str] | None = None,
    exec_timeout_s: int = EXEC_IDLE_TIMEOUT_S,
    subproc_timeout_s: int = 3600,
) -> tuple[int, str, str]:
    args = ["exec", "-s", session_name, "--timeout", str(exec_timeout_s)]
    for k, v in (env or {}).items():
        args.extend(["--env", f"{k}={v}"])
    args.extend(["-f", str(script_path)])
    return _colab(args, timeout=subproc_timeout_s)


def _download_if_exists(
    session_name: str,
    remote_path: str,
    local_path: Path,
    *,
    timeout: int = 300,
) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    rc, _, _ = _colab(["download", "-s", session_name, remote_path, str(local_path)], timeout=timeout)
    if rc == 0 and local_path.exists():
        return True
    return False


def _download_large_file(
    session_name: str,
    remote_path: str,
    local_path: Path,
    *,
    chunk_mb: int = 48,
    timeout: int = 600,
) -> bool:
    """Download large remote checkpoints reliably with chunked transfer and SHA-256 verification."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    probe_code = (
        "import hashlib, json, os\n"
        f"p = {remote_path!r}\n"
        "if not os.path.isfile(p):\n"
        "    print('META:' + json.dumps({'exists': False}))\n"
        "else:\n"
        "    h = hashlib.sha256()\n"
        "    with open(p, 'rb') as f:\n"
        "        for ch in iter(lambda: f.read(1 << 20), b''):\n"
        "            h.update(ch)\n"
        "    print('META:' + json.dumps({'exists': True, 'size': os.path.getsize(p), 'sha256': h.hexdigest()}))\n"
    )
    rc_p, out_p, err_p = _colab_exec_inline(session_name, probe_code, exec_timeout_s=300, subproc_timeout_s=600)
    if rc_p != 0:
        raise RuntimeError(f"Failed probing {remote_path} on {session_name}: {(err_p or out_p)[-300:]}")
    meta_line = [ln for ln in out_p.splitlines() if ln.startswith("META:")]
    if not meta_line:
        raise RuntimeError(f"Missing META probe output for {remote_path}: {out_p[-300:]}")
    meta = json.loads(meta_line[-1][5:])
    if not meta.get("exists"):
        return False

    total_size = int(meta["size"])
    remote_sha = str(meta["sha256"])
    chunk_bytes = chunk_mb * 1024 * 1024

    tmp_local = local_path.with_suffix(local_path.suffix + ".tmp")
    tmp_local.unlink(missing_ok=True)
    if total_size <= chunk_bytes:
        rc_d, _, err_d = _colab(["download", "-s", session_name, remote_path, str(tmp_local)], timeout=timeout)
        if rc_d != 0 or not tmp_local.exists():
            raise RuntimeError(f"Failed downloading {remote_path}: {(err_d or '')[-300:]}")
    else:
        split_code = (
            "import glob, os\n"
            f"p = {remote_path!r}\n"
            f"cs = {chunk_bytes}\n"
            "for old in glob.glob('/tmp/_exp008_dl_part_*'):\n"
            "    os.remove(old)\n"
            "idx = 0\n"
            "with open(p, 'rb') as src:\n"
            "    while True:\n"
            "        buf = src.read(cs)\n"
            "        if not buf:\n"
            "            break\n"
            "        with open(f'/tmp/_exp008_dl_part_{idx:04d}', 'wb') as dst:\n"
            "            dst.write(buf)\n"
            "        idx += 1\n"
            "print(f'PARTS:{idx}')\n"
        )
        rc_sp, out_sp, err_sp = _colab_exec_inline(session_name, split_code, exec_timeout_s=300, subproc_timeout_s=600)
        if rc_sp != 0:
            raise RuntimeError(f"Failed splitting {remote_path}: {(err_sp or out_sp)[-300:]}")
        part_lines = [ln for ln in out_sp.splitlines() if ln.startswith("PARTS:")]
        if not part_lines:
            raise RuntimeError(f"Missing PARTS count splitting {remote_path}: {out_sp[-300:]}")
        n_parts = int(part_lines[-1].split(":", 1)[1].strip())
        try:
            with tmp_local.open("wb") as out_f:
                for i in range(n_parts):
                    r_part = f"/tmp/_exp008_dl_part_{i:04d}"
                    l_part = local_path.with_suffix(f".part{i:04d}")
                    l_part.unlink(missing_ok=True)
                    rc_dp, _, err_dp = _colab(["download", "-s", session_name, r_part, str(l_part)], timeout=timeout)
                    if rc_dp != 0 or not l_part.exists():
                        raise RuntimeError(f"Failed downloading chunk {i}/{n_parts} of {remote_path}: {err_dp[-240:]}")
                    with l_part.open("rb") as pf:
                        for blk in iter(lambda: pf.read(1 << 20), b""):
                            out_f.write(blk)
                    l_part.unlink(missing_ok=True)
        finally:
            _colab_exec_inline(
                session_name,
                "import glob, os\nfor f in glob.glob('/tmp/_exp008_dl_part_*'): os.remove(f)\n",
                exec_timeout_s=120,
                subproc_timeout_s=180,
            )

    actual_sha = _sha256(tmp_local)
    if actual_sha != remote_sha:
        tmp_local.unlink(missing_ok=True)
        raise RuntimeError(f"Chunked download SHA-256 mismatch on {remote_path}: {actual_sha} != {remote_sha}")
    tmp_local.replace(local_path)
    return True


def _save_progress(path: Path, data: dict[str, Any]) -> None:
    data["updated_utc"] = _utc_now()
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def build_clean_payload_tar(out_tar: Path) -> str:
    """Pack ONLY repo code + Menagerie + dataset shards needed for L4/big-GPU (ZERO auth/credentials!)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    include_paths = [
        "open_gen",
        "opengen_lab",
        "scripts/check_evidence.py",
        "pyproject.toml",
        "exp008/__init__.py",
        "exp008/mjcf_assets.py",
        "exp008/mujoco_envs.py",
        "exp008/gpu_runner.py",
        "exp008/gripper_008a.py",
        "exp008/resume_checkpoint.py",
        "exp008/timing_3d.py",
        "exp008/mujoco_3d_closed_loop.py",
        "exp008/cloud_s2/s2_failed_scenes.json",
        "exp008/scripts/l4_master_job.py",
        "exp008/scripts/big_gpu_job.py",
    ]

    def _filt(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if "__pycache__" in ti.name or "exp008-auth" in ti.name:
            return None
        return ti

    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            p = REPO_ROOT / rel
            if not p.exists():
                raise FileNotFoundError(p)
            tf.add(p, arcname=f"ws/{rel}", filter=_filt)
        men_p = CACHE_DIR / "mujoco_menagerie" / "franka_emika_panda"
        if men_p.exists():
            tf.add(men_p, arcname="cache/mujoco_menagerie/franka_emika_panda", filter=_filt)
        ds_p = CACHE_DIR / "datasets" / "stage2_2048"
        if (ds_p / "manifest.json").exists():
            tf.add(ds_p, arcname="cache/datasets/stage2_2048", filter=_filt)
    return _sha256(out_tar)


def _unpack_payload_on_vm(session_name: str, tar_sha: str) -> None:
    unpack_code = (
        "import os, shutil, tarfile, hashlib\n"
        "p = '/content/exp008_gpu_payload.tar.gz'\n"
        "assert hashlib.sha256(open(p,'rb').read()).hexdigest() == '" + tar_sha + "'\n"
        "for d in ('/content/open_gen_ws', '/content/open_gen_cache'):\n"
        "    if os.path.exists(d): shutil.rmtree(d)\n"
        "os.makedirs('/content/open_gen_ws')\n"
        "os.makedirs('/content/open_gen_cache')\n"
        "os.makedirs('/content/exp008_out/shards', exist_ok=True)\n"
        "with tarfile.open(p) as tf:\n"
        "    for m in tf.getmembers():\n"
        "        if m.name.startswith('ws/'):\n"
        "            m.name = m.name[3:]\n"
        "            tf.extract(m, '/content/open_gen_ws')\n"
        "        elif m.name.startswith('cache/'):\n"
        "            m.name = m.name[6:]\n"
        "            tf.extract(m, '/content/open_gen_cache')\n"
        "print('UNPACK_SHA_OK')\n"
    )
    rc_x, out_x, err_x = _colab_exec_inline(session_name, unpack_code)
    if rc_x != 0 or "UNPACK_SHA_OK" not in out_x:
        raise RuntimeError(f"Failed unpacking payload on {session_name}: rc={rc_x} {(err_x or out_x)[-400:]}")


def _verify_sha256_manifest(out_dir: Path) -> int:
    sums_path = out_dir / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise FileNotFoundError(f"Missing SHA256SUMS.txt in {out_dir}")
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        exp_sha, fname = line.split(None, 1)
        fname = fname.strip()
        target = out_dir / fname
        if not target.exists():
            raise RuntimeError(f"Missing file listed in SHA256SUMS.txt: {fname}")
        actual = _sha256(target)
        if actual != exp_sha:
            raise RuntimeError(f"SHA mismatch on downloaded {fname}: {actual} != {exp_sha}")
        checked += 1
    return checked


def run_l4_stage(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    ckpt_local_dir = CACHE_DIR / "checkpoints" / "l4"
    ckpt_local_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "l4_progress.json"

    progress: dict[str, Any] = {
        "stage": "l4",
        "exec_idle_timeout_s": EXEC_IDLE_TIMEOUT_S,
        "completed_stages": [],
        "completed_seeds": [],
        "measured_gpu_steps": 0,
        "pulled_files": [],
        "pulled_checkpoints": [],
        "failed_stage": None,
        "error": None,
    }
    _save_progress(progress_path, progress)

    tar_path = CACHE_DIR / "exp008_gpu_payload.tar.gz"
    tar_sha = build_clean_payload_tar(tar_path)
    print(f"[host] Built clean payload {tar_path} sha256={tar_sha[:16]}...", flush=True)

    rc_s, out_s, err_s = _colab(["sessions"])
    if rc_s != 0 or ("warning" in (out_s + err_s).lower() and "keyring" in (out_s + err_s).lower()):
        raise RuntimeError(f"colab8 sessions failed or warned: rc={rc_s} err={err_s[:200]}")
    if "[exp008-l4]" in out_s or "exp008-l4" in out_s:
        print("[host] Reusing existing exp008-l4 session.", flush=True)
    else:
        print("[host] Requesting single L4 session exp008-l4...", flush=True)
        rc_n, out_n, err_n = _colab(["new", "-s", "exp008-l4", "--gpu", "L4"], timeout=300)
        if rc_n != 0:
            rc_chk, out_chk, _ = _colab(["sessions"])
            if rc_chk != 0 or "exp008-l4" not in out_chk:
                raise RuntimeError(f"Failed to allocate exp008-l4: rc={rc_n} {err_n[:300]} {out_n[:200]}")
            print("[host] Recovered exp008-l4 after ambiguous response.", flush=True)

    t_alloc = time.time()
    script_path = REPO_ROOT / "exp008/scripts/l4_master_job.py"
    current_stage = "init"
    try:
        current_stage = "install_deps"
        print("[host] Installing open-moonvit, scipy, mujoco, imageio, pillow on L4...", flush=True)
        rc_i, _, err_i = _colab(
            ["install", "-s", "exp008-l4", "open-moonvit>=0.2.0", "scipy", "mujoco", "imageio", "pillow"],
            timeout=300,
        )
        if rc_i != 0:
            raise RuntimeError(f"colab install failed: {err_i[:300]}")

        current_stage = "upload_and_unpack"
        print("[host] Uploading clean payload...", flush=True)
        rc_u, _, err_u = _colab(
            ["upload", "-s", "exp008-l4", str(tar_path), "/content/exp008_gpu_payload.tar.gz"],
            timeout=300,
        )
        if rc_u != 0:
            raise RuntimeError(f"colab upload failed: {err_u[:300]}")
        _unpack_payload_on_vm("exp008-l4", tar_sha)

        # Stage 1: env + CUDA smoke + Panda MJCF
        current_stage = "1_env_and_smoke"
        print("[host] Running L4 stage 1_env_and_smoke (exec timeout=600s)...", flush=True)
        rc_r, out_r, err_r = _colab_exec_file("exp008-l4", script_path, env={"EXP008_L4_STAGE": "1_env_and_smoke"})
        print(out_r[-1200:], flush=True)
        if rc_r != 0:
            raise RuntimeError(f"L4 stage 1_env_and_smoke failed (rc={rc_r}): {(err_r or out_r)[-600:]}")
        for fn in ("l4_gpu_env.json", "l4_cuda_smoke.json"):
            if _download_if_exists("exp008-l4", f"/content/exp008_out/{fn}", out_dir / fn):
                progress["pulled_files"].append(fn)
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)

        # Stage 2: GPU 20 vs 10+10 bit-exact resume proof
        current_stage = "2_resume_proof"
        if not (out_dir / "resume_20_vs_10plus10_gpu.json").exists():
            print("[host] Running L4 stage 2_resume_proof...", flush=True)
            rc_r, out_r, err_r = _colab_exec_file("exp008-l4", script_path, env={"EXP008_L4_STAGE": "2_resume_proof"})
            print(out_r[-800:], flush=True)
            if rc_r != 0:
                raise RuntimeError(f"L4 stage 2_resume_proof failed (rc={rc_r}): {(err_r or out_r)[-600:]}")
            if _download_if_exists("exp008-l4", "/content/exp008_out/resume_20_vs_10plus10_gpu.json", out_dir / "resume_20_vs_10plus10_gpu.json"):
                progress["pulled_files"].append("resume_20_vs_10plus10_gpu.json")
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)

        # Stage 3: 008A 2.08M gradient audit + Draw2D 48-sample ablation + real .pt checkpoint
        current_stage = "3_008a"
        ckpt_008a = ckpt_local_dir / "l4_real_ckpt_008a_todown_seed501_v1.pt"
        if not (out_dir / "exp008a_draw2d_48.json").exists() or not ckpt_008a.exists():
            print("[host] Running L4 stage 3_008a (exec timeout=600s)...", flush=True)
            rc_r, out_r, err_r = _colab_exec_file(
                "exp008-l4", script_path, env={"EXP008_L4_STAGE": "3_008a"}, subproc_timeout_s=3600
            )
            print(out_r[-1600:], flush=True)
            if rc_r != 0:
                raise RuntimeError(f"L4 stage 3_008a failed (rc={rc_r}): {(err_r or out_r)[-600:]}")
            for fn in ("l4_008a_grad_audit.json", "exp008a_draw2d_48.json", "exp008a_draw2d_48.csv"):
                if _download_if_exists("exp008-l4", f"/content/exp008_out/{fn}", out_dir / fn):
                    if fn not in progress["pulled_files"]:
                        progress["pulled_files"].append(fn)
            if _download_if_exists("exp008-l4", "/content/exp008_out/l4_real_ckpt_008a_todown_seed501_v1.pt", ckpt_008a, timeout=600):
                progress["pulled_checkpoints"].append(ckpt_008a.name)
        if (out_dir / "exp008a_draw2d_48.json").exists():
            d48 = json.loads((out_dir / "exp008a_draw2d_48.json").read_text(encoding="utf-8"))
            progress["measured_gpu_steps"] += int(d48.get("measured_train_steps_total", 0))
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)

        # Stage 4: 10 MuJoCo 3D seeds, uploading any already-completed local shards on resume
        for split_label, sd in MUJOCO3D_SEEDS:
            shard_name = f"seed_{split_label}_{sd}.json"
            local_shard = shards_dir / shard_name
            current_stage = f"4_mujoco3d_{split_label}_{sd}"
            if local_shard.exists():
                print(f"[host] Reusing local verified shard {shard_name}; uploading to VM...", flush=True)
                rc_up, _, err_up = _colab(
                    ["upload", "-s", "exp008-l4", str(local_shard), f"/content/exp008_out/shards/{shard_name}"],
                    timeout=180,
                )
                if rc_up != 0:
                    raise RuntimeError(f"Failed uploading cached shard {shard_name}: {err_up[:200]}")
            else:
                print(f"[host] Running L4 stage {current_stage} (exec timeout=600s)...", flush=True)
                rc_r, out_r, err_r = _colab_exec_file(
                    "exp008-l4",
                    script_path,
                    env={
                        "EXP008_L4_STAGE": "4_mujoco3d_seed",
                        "EXP008_L4_SPLIT": split_label,
                        "EXP008_L4_SEED": str(sd),
                    },
                    subproc_timeout_s=2400,
                )
                print(out_r[-1200:], flush=True)
                if rc_r != 0:
                    raise RuntimeError(f"L4 stage {current_stage} failed (rc={rc_r}): {(err_r or out_r)[-600:]}")
                if not _download_if_exists("exp008-l4", f"/content/exp008_out/shards/{shard_name}", local_shard):
                    raise RuntimeError(f"Expected shard {shard_name} missing after {current_stage}")
                progress["pulled_files"].append(f"shards/{shard_name}")
                # Pull real .pt checkpoints generated on dev seed 501 immediately!
                if split_label == "dev_501_505" and sd == 501:
                    for ck_name in (
                        "l4_real_ckpt_mujoco3d_C_seed501_step0175_v1.pt",
                        "l4_real_ckpt_mujoco3d_C_seed501_step0350_v1.pt",
                    ):
                        dst = ckpt_local_dir / ck_name
                        if _download_if_exists("exp008-l4", f"/content/exp008_out/{ck_name}", dst, timeout=600):
                            progress["pulled_checkpoints"].append(ck_name)
                            print(f"[host] Pulled real checkpoint {ck_name} ({dst.stat().st_size} bytes)", flush=True)
                        else:
                            raise RuntimeError(f"Real checkpoint {ck_name} missing on L4 after dev seed 501!")
            sh_data = json.loads(local_shard.read_text(encoding="utf-8"))
            progress["measured_gpu_steps"] += int(sh_data.get("measured_train_steps", 0))
            progress["completed_seeds"].append(f"{split_label}_{sd}")
            progress["completed_stages"].append(current_stage)
            _save_progress(progress_path, progress)

        # Stage 5: Finalize aggregation, Holm stats, spinal reflex, S2 async matrix, SHA256SUMS.txt
        current_stage = "5_finalize"
        print("[host] Running L4 stage 5_finalize...", flush=True)
        rc_r, out_r, err_r = _colab_exec_file("exp008-l4", script_path, env={"EXP008_L4_STAGE": "5_finalize"})
        print(out_r[-1200:], flush=True)
        if rc_r != 0:
            raise RuntimeError(f"L4 stage 5_finalize failed (rc={rc_r}): {(err_r or out_r)[-600:]}")
        for fn in ("exp008_mujoco3d_summary.json", "exp008_mujoco3d_trials.csv", "SHA256SUMS.txt"):
            if not _download_if_exists("exp008-l4", f"/content/exp008_out/{fn}", out_dir / fn):
                raise RuntimeError(f"Failed downloading {fn} after 5_finalize")
            if fn not in progress["pulled_files"]:
                progress["pulled_files"].append(fn)

        # Ensure every file listed in SHA256SUMS.txt is verified locally (re-download non-.pt if missing)
        sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        local_only_sums = []
        for line in sums_lines:
            if not line.strip():
                continue
            exp_sha, fname = line.split(None, 1)
            fname = fname.strip()
            if fname.endswith(".pt"):
                p_ck = ckpt_local_dir / fname
                if not p_ck.exists() or _sha256(p_ck) != exp_sha:
                    raise RuntimeError(f"Real checkpoint SHA mismatch or missing locally: {fname}")
            else:
                p_loc = out_dir / fname
                if not p_loc.exists():
                    _download_if_exists("exp008-l4", f"/content/exp008_out/{fname}", p_loc)
                if not p_loc.exists() or _sha256(p_loc) != exp_sha:
                    raise RuntimeError(f"Artifact SHA mismatch or missing locally: {fname}")
                local_only_sums.append(f"{exp_sha}  {fname}")
        # Keep full remote manifest separately; verify local report SHA256SUMS.txt matches out_dir
        (out_dir / "SHA256SUMS_REMOTE_WITH_PT.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(local_only_sums) + "\n", encoding="utf-8")
        _verify_sha256_manifest(out_dir)
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)
        print("[host] All L4 artifacts & real .pt checkpoints downloaded and SHA-256 verified!", flush=True)
    except Exception as exc:
        progress["failed_stage"] = current_stage
        progress["error"] = f"{type(exc).__name__}: {exc}"[:600]
        _save_progress(progress_path, progress)
        raise
    finally:
        print("[host] Stopping exp008-l4...", flush=True)
        _colab(["stop", "-s", "exp008-l4"], timeout=120)
        _, s_after, _ = _colab(["sessions"], timeout=60)
        _, u_after, _ = _colab(["usage"], timeout=60)
        released_ok = "exp008-l4" not in s_after
        lifecycle = {
            "stage": "l4",
            "wall_seconds": round(time.time() - t_alloc, 1),
            "released_verified": released_ok,
            "active_sessions_after_has_l4": "exp008-l4" in s_after,
            "usage_rate_zero": "0.00/hr" in u_after,
            "completed_stages": progress["completed_stages"],
            "completed_seeds": progress["completed_seeds"],
            "measured_gpu_steps": progress["measured_gpu_steps"],
            "pulled_checkpoints": progress["pulled_checkpoints"],
            "failed_stage": progress["failed_stage"],
            "error": progress["error"],
        }
        (out_dir / "l4_lifecycle.json").write_text(json.dumps(lifecycle, indent=2), encoding="utf-8")
        print("[host] L4 lifecycle:", json.dumps(lifecycle), flush=True)
    return lifecycle


def run_big_gpu_stage(
    out_dir: Path,
    *,
    gpu: str = "H100",
    session_name: str | None = None,
) -> dict[str, Any]:
    """Single-card Big-GPU runner (NO unconditional card-chaining loop!).

    When called by ``queue_big.py`` with an already-allocated ``session_name``, executes
    directly on that verified card. When called standalone without ``session_name``,
    makes ONE request for ``gpu`` only and returns ``CAPACITY_503_BACKOFF`` with
    ``next_retry_delay_s=7200`` (2 hours) on HTTP 503.
    """
    if gpu not in ("H100", "A100", "G4"):
        raise ValueError(f"Unsupported Big-GPU card: {gpu!r}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_local_dir = CACHE_DIR / "checkpoints" / "big"
    ckpt_local_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "big_progress.json"
    progress: dict[str, Any] = {
        "stage": "big",
        "gpu": gpu,
        "exec_idle_timeout_s": EXEC_IDLE_TIMEOUT_S,
        "completed_stages": [],
        "measured_gpu_steps": 0,
        "pulled_checkpoints": [],
        "failed_stage": None,
        "error": None,
    }
    _save_progress(progress_path, progress)

    tar_path = CACHE_DIR / "exp008_gpu_payload.tar.gz"
    tar_sha = build_clean_payload_tar(tar_path)

    rc_s, out_s, _ = _colab(["sessions"])
    if rc_s != 0:
        return {"status": "AUTH_OR_CLI_ERROR"}
    if "exp008-l4" in out_s:
        raise RuntimeError("Refusing to run Big-GPU while exp008-l4 is still active!")

    chosen_session = session_name or f"exp008-big-{gpu.lower()}"
    if session_name is None:
        if chosen_session not in out_s:
            if "no active sessions" not in out_s.lower():
                raise RuntimeError("Refusing standalone Big-GPU request while another session is active!")
            rc_n, out_n, err_n = _colab(["new", "-s", chosen_session, "--gpu", gpu], timeout=300)
            msg = f"{out_n}\n{err_n}".strip()
            if rc_n != 0:
                _, chk, _ = _colab(["sessions"])
                if chosen_session not in chk:
                    if re.search(r"\b(400|401|403|412|429)\b|quota|entitlement|policy|unauthor|concurren", msg, re.I):
                        res = {"status": "STOP_FATAL", "gpu": gpu, "msg_head": msg[:200]}
                        (out_dir / "big_gpu_lifecycle.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                        return res
                    if re.search(r"\b503\b", msg):
                        res = {"status": "CAPACITY_503_BACKOFF", "gpu": gpu, "next_retry_delay_s": 7200, "msg_head": msg[:200]}
                        (out_dir / "big_gpu_lifecycle.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
                        return res
                    raise RuntimeError(f"Failed to allocate {chosen_session}: rc={rc_n} {msg[:240]}")

    t_alloc = time.time()
    script_path = REPO_ROOT / "exp008/scripts/big_gpu_job.py"
    current_stage = "init"
    try:
        current_stage = "install_deps"
        rc_i, _, err_i = _colab(
            ["install", "-s", chosen_session, "open-moonvit>=0.2.0", "scipy", "mujoco", "imageio", "pillow"],
            timeout=300,
        )
        if rc_i != 0:
            raise RuntimeError(f"colab install failed on {chosen_session}: {err_i[:300]}")

        current_stage = "upload_and_unpack"
        rc_u, _, err_u = _colab(
            ["upload", "-s", chosen_session, str(tar_path), "/content/exp008_gpu_payload.tar.gz"],
            timeout=300,
        )
        if rc_u != 0:
            raise RuntimeError(f"colab upload failed on {chosen_session}: {err_u[:300]}")
        _unpack_payload_on_vm(chosen_session, tar_sha)

        current_stage = "1_bench200"
        print(f"[host] Running Big-GPU ({gpu}) stage 1_bench200...", flush=True)
        rc_r, out_r, err_r = _colab_exec_file(
            chosen_session, script_path, env={"EXP008_BIG_STAGE": "1_bench200"}, subproc_timeout_s=1800
        )
        print(out_r[-1400:], flush=True)
        if rc_r != 0:
            raise RuntimeError(f"big_gpu_job 1_bench200 failed (rc={rc_r}): {(err_r or out_r)[-500:]}")
        for fn in ("big_gpu_env.json", "big_bench200.json"):
            _download_if_exists(chosen_session, f"/content/exp008_big_out/{fn}", out_dir / fn)
        if (out_dir / "big_bench200.json").exists():
            br = json.loads((out_dir / "big_bench200.json").read_text(encoding="utf-8"))
            progress["measured_gpu_steps"] += int(br.get("measured_bench_steps", 0))
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)

        current_stage = "2_pretrain_and_eval"
        print(f"[host] Running Big-GPU ({gpu}) stage 2_pretrain_and_eval (xl_15m 17.3M)...", flush=True)
        rc_r, out_r, err_r = _colab_exec_file(
            chosen_session, script_path, env={"EXP008_BIG_STAGE": "2_pretrain_and_eval"}, subproc_timeout_s=3600
        )
        print(out_r[-1800:], flush=True)
        if rc_r != 0:
            raise RuntimeError(f"big_gpu_job 2_pretrain_and_eval failed (rc={rc_r}): {(err_r or out_r)[-500:]}")
        if not _download_if_exists(
            chosen_session,
            "/content/exp008_big_out/pretrain_big_xl_15m_mujoco3d.json",
            out_dir / "pretrain_big_xl_15m_mujoco3d.json",
        ):
            raise RuntimeError("Failed downloading pretrain_big_xl_15m_mujoco3d.json")
        big_ckpt = ckpt_local_dir / "big_real_ckpt_xl15m_C_step1000_v1.pt"
        if not _download_large_file(
            chosen_session,
            "/content/exp008_big_out/big_real_ckpt_xl15m_C_step1000_v1.pt",
            big_ckpt,
            chunk_mb=48,
            timeout=600,
        ):
            raise RuntimeError("Real Big-GPU xl_15m checkpoint missing after 2_pretrain_and_eval!")
        progress["pulled_checkpoints"].append(big_ckpt.name)
        rep_15 = json.loads((out_dir / "pretrain_big_xl_15m_mujoco3d.json").read_text(encoding="utf-8"))
        progress["measured_gpu_steps"] += int(rep_15.get("measured_train_steps_total", 0))
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)

        current_stage = "3_xl30m_scaling"
        print(f"[host] Running Big-GPU ({gpu}) stage 3_xl30m_scaling (xl_30m 32.7M)...", flush=True)
        rc_r, out_r, err_r = _colab_exec_file(
            chosen_session, script_path, env={"EXP008_BIG_STAGE": "3_xl30m_scaling"}, subproc_timeout_s=3600
        )
        print(out_r[-1800:], flush=True)
        if rc_r != 0:
            raise RuntimeError(f"big_gpu_job 3_xl30m_scaling failed (rc={rc_r}): {(err_r or out_r)[-500:]}")
        if not _download_if_exists(
            chosen_session,
            "/content/exp008_big_out/pretrain_big_xl_30m_mujoco3d.json",
            out_dir / "pretrain_big_xl_30m_mujoco3d.json",
        ):
            raise RuntimeError("Failed downloading pretrain_big_xl_30m_mujoco3d.json")
        xl30_ckpt = ckpt_local_dir / "big_real_ckpt_xl30m_C_step1500_v1.pt"
        if not _download_large_file(
            chosen_session,
            "/content/exp008_big_out/big_real_ckpt_xl30m_C_step1500_v1.pt",
            xl30_ckpt,
            chunk_mb=48,
            timeout=600,
        ):
            raise RuntimeError("Real Big-GPU xl_30m checkpoint missing after 3_xl30m_scaling!")
        progress["pulled_checkpoints"].append(xl30_ckpt.name)
        rep_30 = json.loads((out_dir / "pretrain_big_xl_30m_mujoco3d.json").read_text(encoding="utf-8"))
        progress["measured_gpu_steps"] += int(rep_30.get("measured_train_steps_total", 0))
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)

        current_stage = "4_xxl100m_or_diagnostics"
        print(f"[host] Running Big-GPU ({gpu}) stage 4_xxl100m_or_diagnostics...", flush=True)
        rc_r, out_r, err_r = _colab_exec_file(
            chosen_session, script_path, env={"EXP008_BIG_STAGE": "4_xxl100m_or_diagnostics"}, subproc_timeout_s=5400
        )
        print(out_r[-1800:], flush=True)
        if rc_r != 0:
            raise RuntimeError(f"big_gpu_job 4_xxl100m_or_diagnostics failed (rc={rc_r}): {(err_r or out_r)[-500:]}")
        _download_if_exists(
            chosen_session,
            "/content/exp008_big_out/pretrain_big_xxl_100m_mujoco3d.json",
            out_dir / "pretrain_big_xxl_100m_mujoco3d.json",
        )
        for fn in ("big_scaling_summary.json", "SHA256SUMS.txt"):
            if not _download_if_exists(chosen_session, f"/content/exp008_big_out/{fn}", out_dir / fn):
                raise RuntimeError(f"Failed downloading {fn} from {chosen_session}")

        # Verify remote SHA256SUMS.txt across reports + pulled .pt checkpoints
        sums_lines = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
        local_only = []
        for line in sums_lines:
            if not line.strip():
                continue
            exp_sha, fname = line.split(None, 1)
            fname = fname.strip()
            target = (ckpt_local_dir / fname) if fname.endswith(".pt") else (out_dir / fname)
            if not target.exists() or _sha256(target) != exp_sha:
                raise RuntimeError(f"Big-GPU SHA mismatch or missing: {fname}")
            if not fname.endswith(".pt"):
                local_only.append(f"{exp_sha}  {fname}")
        (out_dir / "SHA256SUMS_REMOTE_WITH_PT.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(local_only) + "\n", encoding="utf-8")

        rep_sum = json.loads((out_dir / "big_scaling_summary.json").read_text(encoding="utf-8"))
        progress["measured_gpu_steps"] = int(rep_sum.get("measured_train_steps_total", progress["measured_gpu_steps"]))
        progress["completed_stages"].append(current_stage)
        _save_progress(progress_path, progress)
    except Exception as exc:
        progress["failed_stage"] = current_stage
        progress["error"] = f"{type(exc).__name__}: {exc}"[:600]
        _save_progress(progress_path, progress)
        raise
    finally:
        print(f"[host] Stopping {chosen_session}...", flush=True)
        _colab(["stop", "-s", chosen_session], timeout=120)
        _, s_after, _ = _colab(["sessions"], timeout=60)
        _, u_after, _ = _colab(["usage"], timeout=60)
        res = {
            "status": "FAILED" if progress["failed_stage"] else "COMPLETED",
            "gpu": gpu,
            "session": chosen_session,
            "wall_seconds": round(time.time() - t_alloc, 1),
            "released_verified": chosen_session not in s_after,
            "usage_rate_zero": "0.00/hr" in u_after,
            "completed_stages": progress["completed_stages"],
            "measured_gpu_steps": progress["measured_gpu_steps"],
            "pulled_checkpoints": progress["pulled_checkpoints"],
            "failed_stage": progress["failed_stage"],
            "error": progress["error"],
        }
        (out_dir / "big_gpu_lifecycle.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print("[host] Big-GPU lifecycle:", json.dumps(res), flush=True)
    return res


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Safe host driver for Colab L4 and single-card Big-GPU stages")
    p.add_argument("stage", choices=("l4", "big"))
    p.add_argument("--gpu", choices=("H100", "A100", "G4"), default="H100")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "l4":
        run_l4_stage(args.out_dir)
    else:
        run_big_gpu_stage(args.out_dir, gpu=args.gpu)


if __name__ == "__main__":
    main()
