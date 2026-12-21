"""Google Drive backup (strictly scoped) and real `.pt` training checkpoint restore verifier.

Safety invariants:
  - Uses ONLY the pre-authorized ``gdrive`` CLI via ``source ~/exp008-auth/env.sh`` in a quiet
    subshell (``set +x``, stdin=/dev/null). Never reads, copies, prints, or archives credentials.
  - Folder configured via: ``EXP008_DRIVE_FOLDER_ID``
    (``OpenGen-Research/Exp008_20261220``). Any other folder raises ``ValueError``.
  - Never invokes sharing, permission, move, trash, or empty-trash commands.
  - Skips filenames owned by the user's concurrent backup
    (``exp008_evidence_bundle.tar.gz``, ``resume_20_vs_10plus10_gpu.json``).
  - Always deduplicates via ``readonly ls --json`` before uploading, backs off ``60/120/240s``
    on HTTP ``403 RATE_LIMIT_EXCEEDED``, and verifies exact SHA-256 via a fresh download.
  - Real checkpoint restoration rejects JSON/CSV reports and files below ``min_bytes`` (5 MB
    default for production), loads full ``GenModel`` + ``AdamW`` states, verifies finite
    forward probe match, and executes 1 resumed training update in a fresh subprocess.
"""

from __future__ import annotations

import os
import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

ALLOWED_DRIVE_FOLDER_ID = os.environ.get("EXP008_DRIVE_FOLDER_ID", "")
USER_SKIP_FILENAMES = frozenset(
    {
        "exp008_evidence_bundle.tar.gz",
        "resume_20_vs_10plus10_gpu.json",
    }
)
DRIVE_RATE_LIMIT_BACKOFF_S = (60, 120, 240)
FORBIDDEN_GDRIVE_OPS = frozenset(
    {
        "share",
        "remove-permission",
        "trash",
        "untrash",
        "empty-trash",
        "mv",
    }
)
DEFAULT_MIN_CKPT_BYTES = 5_000_000


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_allowed_folder(folder_id: str) -> None:
    if not ALLOWED_DRIVE_FOLDER_ID or folder_id != ALLOWED_DRIVE_FOLDER_ID:
        raise ValueError(
            f"Refusing Drive operation outside allowlisted folder {ALLOWED_DRIVE_FOLDER_ID}: {folder_id!r}"
        )


def _assert_allowed_gdrive_args(args: list[str]) -> None:
    if not args:
        raise ValueError("Empty gdrive command args")
    if any(tok in FORBIDDEN_GDRIVE_OPS for tok in args[:2]):
        raise ValueError(f"Forbidden gdrive operation rejected: {args[:2]}")
    if args[0] == "mutate" and len(args) >= 2 and args[1] not in ("upload", "update", "mkdir"):
        raise ValueError(f"Disallowed gdrive mutate subcommand rejected: {args[1]}")


def _is_rate_limit_403(rc: int, out: str, err: str) -> bool:
    if rc == 0:
        return False
    combined = f"{out}\n{err}"
    has_403 = bool(re.search(r"\b403\b", combined))
    has_rl = bool(
        re.search(
            r"RATE_LIMIT_EXCEEDED|rateLimitExceeded|userRateLimitExceeded|rate limit exceeded",
            combined,
            re.IGNORECASE,
        )
    )
    return has_403 and has_rl


def run_gdrive(
    args: list[str],
    *,
    timeout: int = 300,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, str, str]:
    """Invoke pre-authorized ``gdrive`` in a quiet subshell with 60/120/240s 403 backoff."""
    _assert_allowed_gdrive_args(args)
    shell_cmd = 'set +x; source "$HOME/exp008-auth/env.sh" >/dev/null 2>&1 && exec gdrive "$@"'
    for attempt in range(len(DRIVE_RATE_LIMIT_BACKOFF_S) + 1):
        proc = subprocess.run(
            ["bash", "-c", shell_cmd, "_", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if not _is_rate_limit_403(proc.returncode, proc.stdout, proc.stderr):
            return proc.returncode, proc.stdout, proc.stderr
        if attempt >= len(DRIVE_RATE_LIMIT_BACKOFF_S):
            return proc.returncode, proc.stdout, proc.stderr
        wait_s = DRIVE_RATE_LIMIT_BACKOFF_S[attempt]
        print(
            f"[drive_backup] HTTP 403 RATE_LIMIT_EXCEEDED on {args[:2]}; backing off {wait_s}s",
            flush=True,
        )
        sleep_fn(wait_s)
    return 1, "", "rate limit retry loop exited unexpectedly"


def _parse_json_payload(text: str) -> Any:
    stripped = text.strip()
    if not stripped:
        raise RuntimeError("Empty JSON output from gdrive")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        # Handle occasional leading CLI status lines before JSON array/object
        m = re.search(r"(\[.*\]|\{.*\})", stripped, re.DOTALL)
        if not m:
            raise RuntimeError(f"Unparseable JSON from gdrive: {stripped[:240]}")
        return json.loads(m.group(1))


def list_allowed_drive_folder(
    folder_id: str = ALLOWED_DRIVE_FOLDER_ID,
    *,
    gdrive_fn: Callable[..., tuple[int, str, str]] = run_gdrive,
) -> list[dict[str, Any]]:
    _assert_allowed_folder(folder_id)
    rc, out, err = gdrive_fn(["readonly", "ls", folder_id, "--json"], timeout=120)
    if rc != 0:
        raise RuntimeError(f"gdrive readonly ls failed (rc={rc}): {(err or out)[:300]}")
    data = _parse_json_payload(out)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("files", "items", "entries"):
            if isinstance(data.get(key), list):
                return data[key]
    raise RuntimeError(f"Unexpected gdrive ls JSON shape: {type(data).__name__}")


def _entry_id(entry: dict[str, Any]) -> str:
    return str(entry.get("id") or entry.get("file_id") or "")


def _entry_name(entry: dict[str, Any]) -> str:
    return str(entry.get("name") or entry.get("title") or "")


def _next_versioned_name(name: str) -> str:
    # Handle double extensions like .tar.gz
    if name.endswith(".tar.gz"):
        stem, suffix = name[:-7], ".tar.gz"
    else:
        p = Path(name)
        stem, suffix = p.stem, p.suffix
    m = re.search(r"^(.*)_v(\d+)$", stem)
    if m:
        return f"{m.group(1)}_v{int(m.group(2)) + 1}{suffix}"
    return f"{stem}_v2{suffix}"


def _extract_uploaded_file_id(out: str) -> str | None:
    stripped = out.strip()
    if not stripped:
        return None
    try:
        obj = _parse_json_payload(stripped)
        if isinstance(obj, dict):
            fid = obj.get("id") or obj.get("file_id")
            if fid:
                return str(fid)
            if isinstance(obj.get("file"), dict) and obj["file"].get("id"):
                return str(obj["file"]["id"])
    except RuntimeError:
        pass
    m = re.search(r"\bID[:=\s]+([A-Za-z0-9_-]{15,})\b", stripped)
    return m.group(1) if m else None


def download_from_drive(
    file_id: str,
    out_path: Path,
    *,
    gdrive_fn: Callable[..., tuple[int, str, str]] = run_gdrive,
    timeout: int = 300,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rc, out, err = gdrive_fn(
        ["readonly", "download", file_id, "--out", str(out_path)],
        timeout=timeout,
    )
    if rc != 0 or not out_path.exists():
        raise RuntimeError(f"gdrive readonly download {file_id} failed (rc={rc}): {(err or out)[:300]}")
    return out_path


def upload_versioned_and_verify_sha256(
    local_path: Path,
    versioned_name: str,
    *,
    folder_id: str = ALLOWED_DRIVE_FOLDER_ID,
    gdrive_fn: Callable[..., tuple[int, str, str]] = run_gdrive,
    keep_downloaded_at: Path | None = None,
) -> dict[str, Any]:
    """Deduplicate, upload versioned copy to allowlisted Drive folder, and verify via download SHA-256."""
    _assert_allowed_folder(folder_id)
    if not local_path.exists() or not local_path.is_file():
        raise FileNotFoundError(f"Local file missing for Drive backup: {local_path}")
    if "/" in versioned_name or "\\" in versioned_name or not versioned_name.strip():
        raise ValueError(f"versioned_name must be a single filename: {versioned_name!r}")
    if versioned_name in USER_SKIP_FILENAMES or local_path.name in USER_SKIP_FILENAMES:
        raise ValueError(
            f"Refusing to upload user-managed backup filename (do not duplicate): {versioned_name}"
        )

    local_sha = sha256_file(local_path)
    local_bytes = int(local_path.stat().st_size)

    existing_entries = list_allowed_drive_folder(folder_id, gdrive_fn=gdrive_fn)
    by_name: dict[str, list[dict[str, Any]]] = {}
    for ent in existing_entries:
        by_name.setdefault(_entry_name(ent), []).append(ent)

    target_name = versioned_name
    with tempfile.TemporaryDirectory(prefix="exp008_gdrive_") as td_str:
        td = Path(td_str)
        # 1. Deduplication check: inspect existing file(s) with the same versioned name
        for _ in range(20):
            matches = by_name.get(target_name, [])
            if not matches:
                break
            dup_id = _entry_id(matches[0])
            if not dup_id:
                target_name = _next_versioned_name(target_name)
                continue
            chk_path = td / f"dup_{target_name}"
            download_from_drive(dup_id, chk_path, gdrive_fn=gdrive_fn)
            if sha256_file(chk_path) == local_sha:
                if keep_downloaded_at is not None:
                    keep_downloaded_at.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(chk_path, keep_downloaded_at)
                return {
                    "verified": True,
                    "deduplicated": True,
                    "file_id": dup_id,
                    "name": target_name,
                    "folder_id": folder_id,
                    "sha256": local_sha,
                    "bytes": local_bytes,
                    "verified_utc": _utc_now(),
                }
            target_name = _next_versioned_name(target_name)
        else:
            raise RuntimeError(f"Could not allocate unused versioned name starting from {versioned_name}")

        # 2. Stage under exact target_name and upload
        staged = td / target_name
        shutil.copy2(local_path, staged)
        rc_u, out_u, err_u = gdrive_fn(
            ["mutate", "upload", str(staged), "--parent", folder_id, "--json"],
            timeout=600,
        )
        if rc_u != 0:
            raise RuntimeError(
                f"gdrive mutate upload {target_name} failed (rc={rc_u}): {(err_u or out_u)[:300]}"
            )
        file_id = _extract_uploaded_file_id(out_u)
        if not file_id:
            refreshed = list_allowed_drive_folder(folder_id, gdrive_fn=gdrive_fn)
            hits = [_entry_id(e) for e in refreshed if _entry_name(e) == target_name and _entry_id(e)]
            if not hits:
                raise RuntimeError(f"Uploaded {target_name} but could not resolve Drive file ID")
            file_id = hits[-1]

        # 3. Fresh download and exact SHA-256 verification
        dl_verify = td / f"verify_{target_name}"
        download_from_drive(file_id, dl_verify, gdrive_fn=gdrive_fn, timeout=600)
        remote_sha = sha256_file(dl_verify)
        remote_bytes = int(dl_verify.stat().st_size)
        if remote_sha != local_sha or remote_bytes != local_bytes:
            raise RuntimeError(
                f"Drive SHA-256/size mismatch for {target_name} ({file_id}): "
                f"local={local_sha} ({local_bytes}B) != remote={remote_sha} ({remote_bytes}B)"
            )
        if keep_downloaded_at is not None:
            keep_downloaded_at.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dl_verify, keep_downloaded_at)

    return {
        "verified": True,
        "deduplicated": False,
        "file_id": file_id,
        "name": target_name,
        "folder_id": folder_id,
        "sha256": local_sha,
        "bytes": local_bytes,
        "verified_utc": _utc_now(),
    }


def verify_real_training_checkpoint_file(
    ckpt_path: Path,
    *,
    device_str: str = "cpu",
    min_bytes: int = DEFAULT_MIN_CKPT_BYTES,
) -> dict[str, Any]:
    """Load real `.pt` model+optimizer checkpoint, verify forward probe, and execute 1 resumed step."""
    import torch

    import opengen_lab.gen_core as core
    from exp008.gpu_runner import make_scaled_gen_config

    if not ckpt_path.exists() or not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file missing: {ckpt_path}")
    if ckpt_path.suffix.lower() in (".json", ".csv", ".txt", ".md"):
        raise ValueError(
            f"Refusing non-weight report file as training checkpoint: {ckpt_path.name}"
        )
    ckpt_bytes = int(ckpt_path.stat().st_size)
    if ckpt_bytes < min_bytes:
        raise ValueError(
            f"Checkpoint {ckpt_path.name} too small ({ckpt_bytes} bytes < {min_bytes}); "
            "report files cannot substitute for real model+optimizer weights."
        )

    device = torch.device(device_str)
    ckpt_sha = sha256_file(ckpt_path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict checkpoint payload, got {type(payload).__name__}")
    if payload.get("checkpoint_kind") != "REAL_TRAINING_WEIGHTS":
        raise ValueError(
            f"Invalid checkpoint_kind={payload.get('checkpoint_kind')!r}; expected 'REAL_TRAINING_WEIGHTS'"
        )
    restored_step = int(payload.get("step", 0))
    if restored_step < 1:
        raise ValueError(f"Checkpoint step must be >= 1, got {restored_step}")

    model_sd = payload.get("model_state_dict")
    opt_sd = payload.get("optimizer_state_dict")
    if not isinstance(model_sd, dict) or not model_sd:
        raise ValueError("Checkpoint missing non-empty model_state_dict")
    if not isinstance(opt_sd, dict) or not opt_sd.get("state"):
        raise ValueError("Checkpoint missing populated optimizer_state_dict['state']")

    has_adam_moments = False
    for st in opt_sd["state"].values():
        if isinstance(st, dict) and "exp_avg" in st and "exp_avg_sq" in st:
            has_adam_moments = True
            break
    if not has_adam_moments:
        raise ValueError("optimizer_state_dict lacks AdamW exp_avg/exp_avg_sq moments")

    cfg_scale = str(payload["scale"])
    horizon = int(payload.get("horizon", 5))
    if horizon == 5 or cfg_scale in ("xl_15m", "xl_30m", "xxl_100m"):
        cfg = make_scaled_gen_config(cfg_scale, horizon=horizon)
    else:
        cfg = core.make_lab_gen_config(cfg_scale, horizon=horizon)

    model = core.build_lab_gen_model(cfg).to(device)
    model.load_state_dict(model_sd, strict=True)
    n_params = int(sum(p.numel() for p in model.parameters()))
    param_norm = float(
        torch.sqrt(sum(torch.sum(p.detach().float() ** 2) for p in model.parameters())).item()
    )
    if not (param_norm > 0.0 and torch.isfinite(torch.tensor(param_norm)).item()):
        raise ValueError(f"Invalid restored parameter L2 norm: {param_norm}")

    opt = torch.optim.AdamW(model.parameters(), lr=float(payload.get("lr", 3e-4)))
    opt.load_state_dict(opt_sd)

    pb = payload.get("probe_batch")
    if not isinstance(pb, dict):
        raise ValueError("Checkpoint missing probe_batch for forward/resume verification")
    from open_gen.gen_model import GenBatch

    delta_s = float(pb.get("delta_s", 0.04))
    batch_tensors = {
        k: v.to(device) for k, v in pb.items() if k != "delta_s" and torch.is_tensor(v)
    }
    batch = GenBatch(**batch_tensors).to(device)

    model.eval()
    with torch.no_grad():
        pred, _ = core.predict_opengen_chunks(
            model,
            batch,
            delta_s=delta_s,
            flow_steps=4,
            noise_scale=0.0,
        )
    if not bool(torch.isfinite(pred).all().item()):
        raise ValueError("Restored model produced non-finite probe prediction")
    probe_max_abs_diff = None
    if "probe_pred" in payload and payload["probe_pred"] is not None:
        ref = payload["probe_pred"].to(device)
        probe_max_abs_diff = float((pred.float() - ref.float()).abs().max().item())
        if probe_max_abs_diff >= 1e-2:
            raise ValueError(
                f"Restored probe prediction drifted too far: max_abs_diff={probe_max_abs_diff:.6f}"
            )

    # Execute 1 genuine resumed training step from restored model+optimizer state
    before = [p.detach().float().clone() for p in model.parameters()]
    model.train()
    torch.manual_seed(int(payload.get("seed", 501)) + restored_step + 1)
    opt.zero_grad(set_to_none=True)
    loss, _ = core.compute_opengen_training_loss(model, batch)
    if not bool(torch.isfinite(loss).item()):
        raise ValueError(f"Resumed training step produced non-finite loss: {loss.item()}")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    update_sq = sum(
        float(torch.sum((p.detach().float() - b) ** 2).item())
        for p, b in zip(model.parameters(), before)
    )
    param_update_l2 = float(update_sq ** 0.5)
    if not (param_update_l2 > 0.0 and torch.isfinite(torch.tensor(param_update_l2)).item()):
        raise ValueError(f"Resumed training step did not update weights: {param_update_l2}")

    return {
        "restore_verified": True,
        "checkpoint_kind": "REAL_TRAINING_WEIGHTS",
        "task": str(payload.get("task", "unknown")),
        "scale": cfg_scale,
        "horizon": horizon,
        "parameters": n_params,
        "restored_step": restored_step,
        "resumed_step": restored_step + 1,
        "resumed_loss": round(float(loss.detach().item()), 6),
        "param_l2_norm": round(param_norm, 6),
        "param_update_l2": round(param_update_l2, 6),
        "probe_max_abs_diff": round(probe_max_abs_diff, 6) if probe_max_abs_diff is not None else None,
        "ckpt_path": str(ckpt_path),
        "ckpt_name": ckpt_path.name,
        "ckpt_sha256": ckpt_sha,
        "ckpt_bytes": ckpt_bytes,
        "verified_device": str(device),
        "verified_utc": _utc_now(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Drive backup & real checkpoint restore verifier")
    parser.add_argument("--verify-ckpt", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--min-bytes", type=int, default=DEFAULT_MIN_CKPT_BYTES)
    args = parser.parse_args()
    rep = verify_real_training_checkpoint_file(
        args.verify_ckpt,
        device_str=args.device,
        min_bytes=args.min_bytes,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
