"""Independent single-card Big-GPU (H100 / A100 / G4) transition daemon for Exp008.

Safety invariants:
  - Holds ``big_watcher.lock`` to prevent duplicate watchers.
  - Passively polls ``~/exp008_cache/queue/state.json`` read-only while L4 is active
    (holds NO ``queue/lock`` and makes ZERO ``colab8`` calls during L4!).
  - Once ``phase in ('l4_complete_released', 'big_wait')``, acquires the SAME exclusive
    ``queue/lock`` and re-verifies ALL gates before touching Colab:
      1. Shared total attempts ``< 12`` (L4 + Big-GPU combined) and ``time.time() < CUTOFF`` (88h).
      2. Real L4 outputs exist and match ``SHA256SUMS.txt``; ``l4_lifecycle.json`` confirms release.
      3. Drive backup receipts in ``EXP008_DRIVE_FOLDER_ID`` are verified.
      4. Real ``.pt`` model+optimizer checkpoint restore proof passed (``>= 5 MB``,
         ``checkpoint_kind == 'REAL_TRAINING_WEIGHTS'``; JSON reports explicitly rejected!).
      5. Live ``~/exp008-auth/verified``, zero active Colab sessions, and sufficient usable CU
         within the ``700.0 CU`` cap (including ``10% = 70.0 CU`` reserve).
  - Requests ONE card per attempt (NO unconditional H100->A100->G4 chaining loop!).
  - On HTTP 503 with zero active sessions: backs off ``max(7200, Retry-After)`` seconds (2 hours)
    before trying the next card in rotation on the next scheduled attempt.
"""

from __future__ import annotations

import datetime as dt
import fcntl
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from exp008 import drive_backup as db
from exp008.scripts import run_colab_lifecycle as job

ROOT = Path.home() / "exp008_cache" / "queue"
CUTOFF = dt.datetime.fromisoformat("2026-12-24T05:48:00+00:00").timestamp()
BUDGET_CU_CAP = 700.0
RESERVE_FRACTION = 0.10
USABLE_CU_CAP = BUDGET_CU_CAP * (1.0 - RESERVE_FRACTION)  # 630.0 CU
MIN_BIG_START_CU = 25.0
MAX_TOTAL_ATTEMPTS = 12
BIG_503_BACKOFF_S = 7200
GPU_ORDER = ("H100", "A100", "G4")

cli = job._colab


def stamp(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def big_delay(msg: str) -> int:
    """Strictly 2-hour backoff on HTTP 503 (honoring longer numeric Retry-After); 0 = fatal stop."""
    if re.search(
        r"quota|unauthor|forbidden|precondition|concurren|policy|insufficient|entitlement|\b(400|401|403|412|429)\b",
        msg,
        re.I,
    ):
        return 0
    if not re.search(r"\b503\b", msg):
        return 0
    wait = BIG_503_BACKOFF_S
    m = re.search(r"retry-after[\s:=]+([^\n]+)", msg, re.I)
    if m:
        raw = m[1].strip()
        if not raw.isdigit():
            return 0
        wait = max(wait, int(raw))
    return wait


def check(cmd: str) -> str:
    code, out, err = cli([cmd], timeout=60)
    text = out + "\n" + err
    if code or re.search(r"warning|unauthor|authorization code|error|failed", text, re.I):
        raise RuntimeError("check failed: " + cmd)
    return text


def _parse_balance(usage_text: str) -> float | None:
    m = re.search(r"balance:\s*([\d.]+)", usage_text, re.I)
    return float(m[1]) if m else None


def _parse_rate(usage_text: str) -> float | None:
    m = re.search(r"usage rate:\s*([\d.]+)", usage_text, re.I)
    return float(m[1]) if m else None


def empty(cu_spent: float = 0.0, min_cu: float = MIN_BIG_START_CU) -> None:
    if not job.VERIFIED_MARKER.exists():
        raise RuntimeError("~/exp008-auth/verified marker missing")
    if "no active sessions" not in check("sessions").lower():
        raise RuntimeError("busy or ambiguous sessions")
    usage = check("usage")
    bal = _parse_balance(usage)
    if bal is None or not re.search(r"active assignments:\s*0\b", usage, re.I):
        raise RuntimeError("unverified budget or busy")
    if not re.search(r"usage rate:\s*0(?:\.0+)?/hr", usage, re.I):
        raise RuntimeError("nonzero usage rate while expecting idle account")
    usable_remaining = min(bal * (1.0 - RESERVE_FRACTION), USABLE_CU_CAP - cu_spent)
    if bal < min_cu or usable_remaining < min_cu:
        raise RuntimeError("insufficient usable CU within 700 CU cap (10% reserve)")


def verify_big_gpu_preconditions(
    state: dict[str, Any],
    l4_out_dir: Path,
    *,
    min_ckpt_bytes: int = db.DEFAULT_MIN_CKPT_BYTES,
) -> list[str]:
    """Return list of gate errors (empty list == ALL gates passed)."""
    errors: list[str] = []
    if state.get("phase") not in ("l4_complete_released", "big_wait"):
        errors.append(f"invalid phase for big GPU: {state.get('phase')!r}")
    if int(state.get("attempt", 0)) >= MAX_TOTAL_ATTEMPTS:
        errors.append(f"shared attempt limit reached: {state.get('attempt')}/{MAX_TOTAL_ATTEMPTS}")
    if time.time() >= CUTOFF:
        errors.append("past 88h request cutoff")

    # 1. Real L4 outputs + SHA256SUMS.txt + released lifecycle
    required_files = (
        "exp008a_draw2d_48.json",
        "exp008a_draw2d_48.csv",
        "exp008_mujoco3d_summary.json",
        "exp008_mujoco3d_trials.csv",
        "l4_lifecycle.json",
        "SHA256SUMS.txt",
        "real_ckpt_drive_restore_proof_v1.json",
    )
    for fn in required_files:
        if not (l4_out_dir / fn).exists():
            errors.append(f"missing required L4 artifact: {fn}")

    lc_path = l4_out_dir / "l4_lifecycle.json"
    if lc_path.exists():
        lc = json.loads(lc_path.read_text(encoding="utf-8"))
        if not lc.get("released_verified"):
            errors.append("l4_lifecycle.json released_verified is not True")

    sums_path = l4_out_dir / "SHA256SUMS.txt"
    if sums_path.exists():
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            exp_sha, fname = line.split(None, 1)
            target = l4_out_dir / fname.strip()
            if not target.exists():
                errors.append(f"SHA256SUMS missing file: {fname.strip()}")
            elif _sha256(target) != exp_sha:
                errors.append(f"SHA256SUMS mismatch: {fname.strip()}")

    # 2. Drive persistent backup receipts strictly in allowlisted folder
    backups = state.get("drive_backups")
    if not isinstance(backups, dict):
        errors.append("missing state.drive_backups receipts")
    else:
        for req_key in ("report_tar", "primary_ckpt", "restore_proof"):
            rec = backups.get(req_key)
            if not isinstance(rec, dict):
                errors.append(f"missing Drive backup receipt: {req_key}")
            elif not rec.get("verified"):
                errors.append(f"Drive backup receipt not verified: {req_key}")
            elif rec.get("folder_id") != db.ALLOWED_DRIVE_FOLDER_ID:
                errors.append(f"Drive backup receipt wrong folder_id: {req_key}")

    # 3. Real `.pt` model+optimizer checkpoint restore proof (explicitly reject JSON reports!)
    if not state.get("real_ckpt_restore_verified"):
        errors.append("state.real_ckpt_restore_verified is not True")
    proof_path = l4_out_dir / "real_ckpt_drive_restore_proof_v1.json"
    if proof_path.exists():
        proof = json.loads(proof_path.read_text(encoding="utf-8"))
        if not proof.get("restore_verified"):
            errors.append("restore proof restore_verified is not True")
        if proof.get("checkpoint_kind") != "REAL_TRAINING_WEIGHTS":
            errors.append(f"invalid checkpoint_kind: {proof.get('checkpoint_kind')!r}")
        if int(proof.get("ckpt_bytes", 0)) < min_ckpt_bytes:
            errors.append(f"checkpoint bytes too small: {proof.get('ckpt_bytes')} < {min_ckpt_bytes}")
        if str(proof.get("ckpt_name", "")).lower().endswith((".json", ".csv", ".txt", ".md")):
            errors.append("report file cannot substitute for real .pt weights")
        if int(proof.get("resumed_step", 0)) != int(proof.get("restored_step", -1)) + 1:
            errors.append("restore proof did not advance resumed_step by 1")

    return errors


def _pack_big_report_tar(out_dir: Path, tar_path: Path) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file() or p.suffix == ".pt" or p.name.endswith(".tmp"):
                continue
            if p.name in db.USER_SKIP_FILENAMES or "exp008-auth" in str(p):
                continue
            tf.add(p, arcname=p.relative_to(out_dir).as_posix())
    return tar_path


def _upload_with_offmin_retry(
    local_path: Path,
    versioned_name: str,
    *,
    gdrive_fn=db.run_gdrive,
    keep_downloaded_at: Path | None = None,
) -> dict[str, Any]:
    try:
        return db.upload_versioned_and_verify_sha256(
            local_path,
            versioned_name,
            gdrive_fn=gdrive_fn,
            keep_downloaded_at=keep_downloaded_at,
        )
    except RuntimeError as exc:
        if "403" in str(exc) or "RATE_LIMIT" in str(exc).upper():
            print("[queue_big] Drive 403 persisted after 60/120/240s; sleeping off-minute 73s once...", flush=True)
            time.sleep(73)
            return db.upload_versioned_and_verify_sha256(
                local_path,
                versioned_name,
                gdrive_fn=gdrive_fn,
                keep_downloaded_at=keep_downloaded_at,
            )
        raise


def backup_and_verify_big_artifacts(
    out_dir: Path,
    ckpt_dir: Path,
    *,
    gdrive_fn=db.run_gdrive,
) -> dict[str, Any]:
    report_tar = ROOT / "big_gpu_results_report_v1.tar.gz"
    _pack_big_report_tar(out_dir, report_tar)
    receipts: dict[str, Any] = {}
    receipts["big_report_tar"] = _upload_with_offmin_retry(
        report_tar, "big_gpu_results_report_v1.tar.gz", gdrive_fn=gdrive_fn
    )
    big_ckpt = ckpt_dir / "big_real_ckpt_xl15m_C_step1000_v1.pt"
    if not big_ckpt.exists():
        raise FileNotFoundError(f"Real Big-GPU checkpoint missing: {big_ckpt}")
    dl_tmp = ROOT / "drive_verify_big_primary.pt"
    receipts["big_primary_ckpt"] = _upload_with_offmin_retry(
        big_ckpt, big_ckpt.name, gdrive_fn=gdrive_fn, keep_downloaded_at=dl_tmp
    )
    xl30m_ckpt = ckpt_dir / "big_real_ckpt_xl30m_C_step1500_v1.pt"
    if xl30m_ckpt.exists():
        receipts["xl30m_ckpt"] = _upload_with_offmin_retry(
            xl30m_ckpt, xl30m_ckpt.name, gdrive_fn=gdrive_fn
        )
    proof_path = out_dir / "big_real_ckpt_drive_restore_proof_v1.json"
    proc = subprocess.run(
        [
            sys.executable, "-m", "exp008.drive_backup",
            "--verify-ckpt", str(dl_tmp), "--out-json", str(proof_path), "--device", "cpu",
        ],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300,
    )
    if proc.returncode != 0 or not proof_path.exists():
        raise RuntimeError(f"Big-GPU checkpoint restore failed: {(proc.stderr or proc.stdout)[-400:]}")
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if not proof.get("restore_verified") or proof.get("checkpoint_kind") != "REAL_TRAINING_WEIGHTS":
        raise RuntimeError("Big-GPU real checkpoint restore proof did not pass verification gate")
    receipts["big_restore_proof"] = _upload_with_offmin_retry(
        proof_path, proof_path.name, gdrive_fn=gdrive_fn
    )
    dl_tmp.unlink(missing_ok=True)
    return {"big_drive_backups": receipts}


def _wait_for_l4_ready(state_path: Path, poll_interval_s: float = 30.0) -> str:
    """Passively wait WITHOUT holding queue/lock and with ZERO Colab calls."""
    while True:
        if time.time() >= CUTOFF:
            return "cutoff"
        if state_path.exists():
            try:
                st = json.loads(state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                time.sleep(poll_interval_s)
                continue
            phase = str(st.get("phase", ""))
            if phase in ("l4_complete_released", "big_wait"):
                return phase
            if phase in ("limit", "big_complete_released", "big_gate_failed", "big_review", "big_failed_released"):
                return phase
        time.sleep(poll_interval_s)


def main(*, poll_interval_s: float = 30.0, sleep_fn=time.sleep) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    watcher_lock = (ROOT / "big_watcher.lock").open("a")
    fcntl.flock(watcher_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state_path = ROOT / "state.json"

    print(f"[big_watcher] Started passive wait on {state_path} (no queue/lock held)", flush=True)
    ready_phase = _wait_for_l4_ready(state_path, poll_interval_s=poll_interval_s)
    if ready_phase not in ("l4_complete_released", "big_wait"):
        print(f"[big_watcher] Exiting without requesting Big-GPU; observed terminal phase={ready_phase!r}", flush=True)
        return

    # Acquire the SAME exclusive queue/lock before ANY precondition check or Colab call!
    lock = (ROOT / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state: dict[str, Any] = json.loads(state_path.read_text(encoding="utf-8"))

    def save(phase: str, **kw: Any) -> None:
        state.update(kw, phase=phase, updated=stamp(time.time()))
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(state_path)
        print(state, flush=True)

    l4_out_dir = job.REPO_ROOT / "exp008/evidence/l4_results"
    big_out_dir = job.REPO_ROOT / "exp008/evidence/big_gpu_results"
    big_ckpt_dir = job.CACHE_DIR / "checkpoints" / "big"

    gate_errors = verify_big_gpu_preconditions(state, l4_out_dir)
    if gate_errors:
        save("big_gate_failed", gate_errors=gate_errors)
        raise RuntimeError(f"Big-GPU gate check failed: {gate_errors}")

    big_gpu_idx = int(state.get("big_gpu_idx", 0))
    big_due = float(state.get("big_due", 0.0))

    while int(state.get("attempt", 0)) < MAX_TOTAL_ATTEMPTS and max(time.time(), big_due) < CUTOFF:
        if time.time() < big_due:
            save("big_wait", big_due=big_due, big_next_utc=stamp(big_due), big_gpu_idx=big_gpu_idx)
            sleep_fn(min(900.0, big_due - time.time()))
            continue

        # Re-verify live account emptiness, auth marker, and usable CU budget
        try:
            empty(float(state.get("cu_spent_est", 0.0)))
        except Exception as exc:
            save("big_gate_failed", gate_errors=[f"live_check: {type(exc).__name__}: {exc}"])
            return

        if time.time() >= CUTOFF:
            break

        gpu = GPU_ORDER[big_gpu_idx % len(GPU_ORDER)]
        sname = f"exp008-big-{gpu.lower()}"
        save(
            "big_request",
            attempt=int(state.get("attempt", 0)) + 1,
            big_gpu=gpu,
            big_gpu_idx=big_gpu_idx,
            big_next_utc=None,
        )
        try:
            rc, out, err = cli(["new", "-s", sname, "--gpu", gpu], timeout=300)
        except subprocess.TimeoutExpired:
            rc, out, err = 1, "", "timeout"

        sessions = check("sessions")
        if sname not in sessions:
            wait = big_delay(out + " " + err) if rc and "no active sessions" in sessions.lower() else 0
            if not wait:
                save("big_review", big_gpu=gpu, rc=rc, last_error=(err or out)[:300])
                return
            big_gpu_idx += 1
            big_due = time.time() + wait
            if int(state["attempt"]) >= MAX_TOTAL_ATTEMPTS or big_due >= CUTOFF:
                save("limit", big_gpu=gpu, reason="503_exhausted_attempts_or_cutoff")
                return
            save(
                "big_wait",
                big_gpu=gpu,
                big_gpu_idx=big_gpu_idx,
                big_due=big_due,
                big_next_utc=stamp(big_due),
                reason="503_2h_backoff",
            )
            continue

        save("big_allocated", big_gpu=gpu, reason=None)

        def guarded(args: list[str], timeout: int = 300) -> tuple[int, str, str]:
            if args[0] == "new":
                raise RuntimeError("duplicate allocation blocked")
            if args[0] == "sessions":
                return 0, check("sessions"), ""
            return cli(args, timeout=timeout)

        job._colab = guarded
        t_start_vm = time.time()
        rate_cu_hr = 0.0
        bal_before: float | None = None
        run_exc: Exception | None = None
        released_clean = False
        try:
            usage = check("usage")
            bal_before = _parse_balance(usage)
            rate_val = _parse_rate(usage)
            if rate_val is None or not 0 < rate_val <= 80.0:
                raise RuntimeError("unverified Big-GPU rate")
            rate_cu_hr = rate_val
            save("big_running", big_gpu=gpu, last_error=None)
            job.run_big_gpu_stage(big_out_dir, gpu=gpu, session_name=sname)
        except Exception as exc:
            run_exc = exc
        finally:
            try:
                if sname in check("sessions"):
                    cli(["stop", "-s", sname], timeout=120)
                empty(float(state.get("cu_spent_est", 0.0)), min_cu=0.0)
                released_clean = True
            except Exception as rel_exc:
                save("big_review", last_error=f"big_release_failed: {type(rel_exc).__name__}: {rel_exc}"[:400])
                raise
            finally:
                elapsed_cu = (time.time() - t_start_vm) / 3600.0 * max(rate_cu_hr, 10.0)
                delta_cu = elapsed_cu
                if bal_before is not None and released_clean:
                    bal_after = _parse_balance(check("usage"))
                    if bal_after is not None and bal_after <= bal_before:
                        delta_cu = max(elapsed_cu, bal_before - bal_after)
                state["cu_spent_est"] = round(float(state.get("cu_spent_est", 0.0)) + delta_cu, 4)

        big_steps = 0
        lc_big = big_out_dir / "big_gpu_lifecycle.json"
        if lc_big.exists():
            try:
                big_steps = int(json.loads(lc_big.read_text(encoding="utf-8")).get("measured_gpu_steps", 0))
            except (ValueError, OSError):
                big_steps = 0

        if run_exc is not None:
            save(
                "big_failed_released",
                big_gpu=gpu,
                big_measured_gpu_steps=big_steps,
                last_error=f"{type(run_exc).__name__}: {run_exc}"[:500],
                released_verified=released_clean,
            )
            raise run_exc

        if (big_out_dir / "SHA256SUMS.txt").exists():
            bk_meta = backup_and_verify_big_artifacts(big_out_dir, big_ckpt_dir)
            save(
                "big_complete_released",
                big_gpu=gpu,
                big_measured_gpu_steps=big_steps,
                released_verified=released_clean,
                **bk_meta,
            )
        else:
            save(
                "big_complete_released",
                big_gpu=gpu,
                big_measured_gpu_steps=big_steps,
                released_verified=released_clean,
            )
        return

    save("limit")


if __name__ == "__main__":
    main()
