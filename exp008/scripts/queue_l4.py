"""Single-owner, resumable Exp008 L4 queue with Drive backup and real .pt restore verification.

Run from repository root:
    python -u -m exp008.scripts.queue_l4
"""

from __future__ import annotations

import datetime as dt
import fcntl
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
MIN_START_CU = 30.0
MAX_TOTAL_ATTEMPTS = 12

cli = job._colab


def stamp(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()


def delay(msg: str, attempt: int) -> int:
    if re.search(
        r"quota|unauthor|forbidden|precondition|concurren|policy|insufficient|entitlement|\b(400|401|403|412|429)\b",
        msg,
        re.I,
    ):
        return 0
    if not re.search(r"\b503\b", msg):
        return 0
    wait = [900, 1800, 3600, 7200][min(max(attempt - 1, 0), 3)]
    m = re.search(r"retry-after[\s:=]+([^\n]+)", msg, re.I)
    if m:
        if not m[1].strip().isdigit():
            return 0
        wait = max(wait, int(m[1]))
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


def empty(cu_spent: float = 0.0, min_cu: float = MIN_START_CU) -> None:
    if "no active sessions" not in check("sessions").lower():
        raise RuntimeError("busy or ambiguous sessions")
    usage = check("usage")
    bal = _parse_balance(usage)
    if bal is None or not re.search(r"active assignments:\s*0\b", usage, re.I):
        raise RuntimeError("unverified budget or busy")
    usable_remaining = min(bal * (1.0 - RESERVE_FRACTION), USABLE_CU_CAP - cu_spent)
    if bal < min_cu or usable_remaining < min_cu:
        raise RuntimeError("insufficient usable CU within 700 CU cap (10% reserve)")


def _pack_l4_report_tar(out_dir: Path, tar_path: Path) -> Path:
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
            print("[queue_l4] Drive 403 persisted after 60/120/240s; sleeping off-minute 73s once...", flush=True)
            time.sleep(73)
            return db.upload_versioned_and_verify_sha256(
                local_path,
                versioned_name,
                gdrive_fn=gdrive_fn,
                keep_downloaded_at=keep_downloaded_at,
            )
        raise


def backup_and_verify_l4_artifacts(
    out_dir: Path,
    ckpt_dir: Path,
    *,
    gdrive_fn=db.run_gdrive,
) -> dict[str, Any]:
    """Upload L4 reports & real `.pt` checkpoints to allowlisted Drive folder, verify SHA-256 and fresh-subprocess restore."""
    report_tar = ROOT / "l4_results_report_v1.tar.gz"
    _pack_l4_report_tar(out_dir, report_tar)

    receipts: dict[str, Any] = {}
    receipts["report_tar"] = _upload_with_offmin_retry(
        report_tar,
        "l4_results_report_v1.tar.gz",
        gdrive_fn=gdrive_fn,
    )

    primary_ckpt = ckpt_dir / "l4_real_ckpt_mujoco3d_C_seed501_step0350_v1.pt"
    if not primary_ckpt.exists():
        raise FileNotFoundError(f"Primary real L4 checkpoint missing: {primary_ckpt}")
    dl_verify_path = ROOT / "drive_verify_l4_primary.pt"
    receipts["primary_ckpt"] = _upload_with_offmin_retry(
        primary_ckpt,
        primary_ckpt.name,
        gdrive_fn=gdrive_fn,
        keep_downloaded_at=dl_verify_path,
    )

    for opt_name in (
        "l4_real_ckpt_mujoco3d_C_seed501_step0175_v1.pt",
        "l4_real_ckpt_008a_todown_seed501_v1.pt",
    ):
        opt_path = ckpt_dir / opt_name
        if opt_path.exists():
            receipts[opt_name] = _upload_with_offmin_retry(
                opt_path,
                opt_name,
                gdrive_fn=gdrive_fn,
            )

    # Fresh-subprocess restore verification from the Drive-downloaded `.pt` file!
    proof_path = out_dir / "real_ckpt_drive_restore_proof_v1.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "exp008.drive_backup",
            "--verify-ckpt",
            str(dl_verify_path),
            "--out-json",
            str(proof_path),
            "--device",
            "cpu",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if proc.returncode != 0 or not proof_path.exists():
        raise RuntimeError(
            f"Fresh-subprocess real checkpoint restore failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}"
        )
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    if not proof.get("restore_verified") or proof.get("checkpoint_kind") != "REAL_TRAINING_WEIGHTS":
        raise RuntimeError("Real checkpoint restore proof did not pass verification gate")

    receipts["restore_proof"] = _upload_with_offmin_retry(
        proof_path,
        proof_path.name,
        gdrive_fn=gdrive_fn,
    )
    dl_verify_path.unlink(missing_ok=True)
    return {
        "drive_backups": receipts,
        "real_ckpt_restore_verified": True,
        "real_ckpt_restore_proof_path": str(proof_path),
        "real_ckpt_drive_file_id": receipts["primary_ckpt"]["file_id"],
        "real_ckpt_sha256": proof["ckpt_sha256"],
        "real_ckpt_bytes": proof["ckpt_bytes"],
    }


def _read_l4_measured_steps(out_dir: Path) -> int:
    lc = out_dir / "l4_lifecycle.json"
    if lc.exists():
        try:
            return int(json.loads(lc.read_text(encoding="utf-8")).get("measured_gpu_steps", 0))
        except Exception:
            return 0
    return 0


def main() -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = ROOT / "state.json"
    state: dict[str, Any] = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.exists()
        else {
            "attempt": 3,
            "phase": "wait",
            "due": dt.datetime.fromisoformat("2026-12-20T16:17:34+00:00").timestamp(),
            "cu_spent_est": 0.0,
        }
    )

    def save(phase: str, **kw: Any) -> None:
        state.update(kw, phase=phase, updated=stamp(time.time()))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(path)
        print(state, flush=True)

    # Safe stale-state recovery: inspect live sessions BEFORE ever requesting a new VM!
    resume_existing_l4 = False
    if state["phase"] in ("running", "allocated", "request", "failed_released"):
        sessions_now = check("sessions")
        if "exp008-l4" in sessions_now:
            resume_existing_l4 = True
            save("allocated", recovered_from=state["phase"], reason="reusing_live_exp008_l4")
        elif "no active sessions" in sessions_now.lower():
            empty(float(state.get("cu_spent_est", 0.0)))
            save(
                "wait",
                recovered_from=state["phase"],
                due=max(float(state.get("due", 0.0)), time.time()),
                next_utc=stamp(max(float(state.get("due", 0.0)), time.time())),
                reason="recovered_after_release",
            )
        else:
            save("review", reason="ambiguous_or_foreign_session_during_recovery")
            raise RuntimeError("ambiguous or foreign active session during stale state recovery")
    elif state["phase"] != "wait":
        raise RuntimeError(f"requires review or already complete (phase={state['phase']})")

    out_dir = job.REPO_ROOT / "exp008/evidence/l4_results"
    ckpt_dir = job.CACHE_DIR / "checkpoints" / "l4"

    while resume_existing_l4 or (state["attempt"] < MAX_TOTAL_ATTEMPTS and max(time.time(), float(state["due"])) < CUTOFF):
        if not resume_existing_l4:
            if time.time() < float(state["due"]):
                save("wait", next_utc=stamp(float(state["due"])))
                time.sleep(min(900, float(state["due"]) - time.time()))
                continue
            empty(float(state.get("cu_spent_est", 0.0)))
            if time.time() >= CUTOFF:
                break
            save("request", attempt=state["attempt"] + 1, next_utc=None)
            try:
                rc, out, err = cli(["new", "-s", "exp008-l4", "--gpu", "L4"], timeout=300)
            except subprocess.TimeoutExpired:
                rc, out, err = 1, "", "timeout"
            sessions = check("sessions")
            if "exp008-l4" not in sessions:
                wait = (
                    delay(out + " " + err, int(state["attempt"]))
                    if rc and "no active sessions" in sessions.lower()
                    else 0
                )
                if not wait:
                    save("review", rc=rc, last_error=(err or out)[:300])
                    return
                save("wait", due=time.time() + wait, reason="503", next_utc=stamp(time.time() + wait))
                continue
            save("allocated", reason=None)

        resume_existing_l4 = False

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
            if rate_val is None or not 0 < rate_val <= 10:
                raise RuntimeError("unverified L4 rate")
            rate_cu_hr = rate_val
            save("running", last_error=None)
            job.run_l4_stage(out_dir)
        except Exception as exc:
            run_exc = exc
        finally:
            try:
                if "exp008-l4" in check("sessions"):
                    cli(["stop", "-s", "exp008-l4"], timeout=120)
                empty(float(state.get("cu_spent_est", 0.0)), min_cu=0.0)
                released_clean = True
            except Exception as rel_exc:
                save("review", last_error=f"release_check_failed: {type(rel_exc).__name__}: {rel_exc}"[:400])
                raise
            finally:
                # Track conservative CU spent without ever saving raw private balance
                elapsed_cu = (time.time() - t_start_vm) / 3600.0 * max(rate_cu_hr, 2.75)
                delta_cu = elapsed_cu
                if bal_before is not None and released_clean:
                    bal_after = _parse_balance(check("usage"))
                    if bal_after is not None and bal_after <= bal_before:
                        delta_cu = max(elapsed_cu, bal_before - bal_after)
                state["cu_spent_est"] = round(float(state.get("cu_spent_est", 0.0)) + delta_cu, 4)

        measured_steps = _read_l4_measured_steps(out_dir)
        if run_exc is not None:
            save(
                "failed_released",
                last_error=f"{type(run_exc).__name__}: {run_exc}"[:500],
                measured_gpu_steps=measured_steps,
                released_verified=released_clean,
            )
            raise run_exc

        # If full L4 artifacts (SHA256SUMS.txt) are present, run Drive backup + fresh-subprocess .pt restore gate!
        if (out_dir / "SHA256SUMS.txt").exists():
            try:
                gate_meta = backup_and_verify_l4_artifacts(out_dir, ckpt_dir)
            except Exception as bk_exc:
                save(
                    "l4_backup_or_restore_failed",
                    last_error=f"{type(bk_exc).__name__}: {bk_exc}"[:500],
                    measured_gpu_steps=measured_steps,
                    released_verified=released_clean,
                    real_ckpt_restore_verified=False,
                )
                raise
            save(
                "l4_complete_released",
                measured_gpu_steps=measured_steps,
                released_verified=released_clean,
                last_error=None,
                **gate_meta,
            )
            return

        save("l4_complete_released", measured_gpu_steps=measured_steps, released_verified=released_clean)
        return

    save("limit")


if __name__ == "__main__":
    main()
