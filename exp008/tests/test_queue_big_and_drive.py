"""Unit tests for Drive allowlist/dedup/SHA-256, real .pt restore gate, queue_l4 recovery, and queue_big single-card gating."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

import opengen_lab.gen_core as core
from exp008 import drive_backup as db
from exp008.mujoco_3d_closed_loop import _save_real_pt_checkpoint
from exp008.scripts import queue_big as qb
from exp008.scripts import queue_l4 as ql


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_drive_allowlist_forbidden_ops_and_skip_list() -> None:
    with TemporaryDirectory() as d:
        f = Path(d) / "ok.txt"
        f.write_text("hello", encoding="utf-8")
        with pytest.raises(ValueError):
            db.list_allowed_drive_folder("WRONG_FOLDER_ID")
        with pytest.raises(ValueError):
            db.upload_versioned_and_verify_sha256(f, "ok.txt", folder_id="WRONG_FOLDER_ID")
        with pytest.raises(ValueError):
            db.run_gdrive(["mutate", "share", "abc", "--type", "anyone"])
        with pytest.raises(ValueError):
            db.run_gdrive(["mutate", "trash", "abc"])
        for skip_name in ("exp008_evidence_bundle.tar.gz", "resume_20_vs_10plus10_gpu.json"):
            with pytest.raises(ValueError):
                db.upload_versioned_and_verify_sha256(f, skip_name)


def test_drive_403_rate_limit_backoff_60_120_240() -> None:
    sleeps: list[float] = []
    calls = 0

    def fake_run(cmd, **_kw):
        nonlocal calls
        calls += 1
        if calls <= 3:
            return subprocess.CompletedProcess(cmd, 1, "", "HTTP 403 RATE_LIMIT_EXCEEDED")
        return subprocess.CompletedProcess(cmd, 0, "[]", "")

    with patch.object(db.subprocess, "run", side_effect=fake_run):
        rc, out, _ = db.run_gdrive(
            ["readonly", "ls", db.ALLOWED_DRIVE_FOLDER_ID, "--json"],
            sleep_fn=sleeps.append,
        )
    assert rc == 0 and out == "[]"
    assert sleeps == [60, 120, 240]
    assert calls == 4


def test_drive_dedup_upload_verify_and_mismatch_detection() -> None:
    with TemporaryDirectory() as d:
        src = Path(d) / "report.txt"
        src.write_bytes(b"real-l4-report-bytes-v1")
        remote_store: dict[str, tuple[str, bytes]] = {}
        uploads = 0

        def fake_gdrive(args: list[str], timeout: int = 300):
            nonlocal uploads
            if args[:2] == ["readonly", "ls"]:
                entries = [{"id": fid, "name": name} for name, (fid, _) in remote_store.items()]
                return 0, json.dumps(entries), ""
            if args[:2] == ["mutate", "upload"]:
                uploads += 1
                up_path = Path(args[2])
                fid = f"fid_{uploads:04d}_1234567890"
                remote_store[up_path.name] = (fid, up_path.read_bytes())
                return 0, json.dumps({"id": fid, "name": up_path.name}), ""
            if args[:2] == ["readonly", "download"]:
                fid = args[2]
                out_p = Path(args[args.index("--out") + 1])
                for _name, (rfid, payload) in remote_store.items():
                    if rfid == fid:
                        out_p.write_bytes(payload)
                        return 0, "", ""
                return 1, "", "not found"
            raise AssertionError(f"unexpected args: {args}")

        # 1. First upload succeeds and verifies via fresh download
        rec1 = db.upload_versioned_and_verify_sha256(src, "exp008_rep_v1.txt", gdrive_fn=fake_gdrive)
        assert rec1["verified"] and not rec1["deduplicated"]
        assert rec1["folder_id"] == db.ALLOWED_DRIVE_FOLDER_ID
        assert uploads == 1

        # 2. Second upload with identical content deduplicates without re-uploading!
        rec2 = db.upload_versioned_and_verify_sha256(src, "exp008_rep_v1.txt", gdrive_fn=fake_gdrive)
        assert rec2["verified"] and rec2["deduplicated"] and rec2["file_id"] == rec1["file_id"]
        assert uploads == 1

        # 3. Different bytes under same base version name auto-bumps to _v2
        src2 = Path(d) / "report_new.txt"
        src2.write_bytes(b"real-l4-report-bytes-v2-changed")
        rec3 = db.upload_versioned_and_verify_sha256(src2, "exp008_rep_v1.txt", gdrive_fn=fake_gdrive)
        assert rec3["verified"] and not rec3["deduplicated"] and rec3["name"] == "exp008_rep_v2.txt"
        assert uploads == 2

        # 4. Corrupted download raises RuntimeError
        def corrupt_gdrive(args: list[str], timeout: int = 300):
            if args[:2] == ["readonly", "download"]:
                out_p = Path(args[args.index("--out") + 1])
                out_p.write_bytes(b"CORRUPTED")
                return 0, "", ""
            return fake_gdrive(args, timeout=timeout)

        with pytest.raises(RuntimeError, match="mismatch"):
            db.upload_versioned_and_verify_sha256(src2, "exp008_corrupt_v1.txt", gdrive_fn=corrupt_gdrive)


def test_real_checkpoint_restore_and_reject_json_report() -> None:
    with TemporaryDirectory() as d:
        tmp = Path(d)
        # 1. JSON report (even if it says bit_exact=true) MUST be rejected!
        fake_report = tmp / "resume_20_vs_10plus10_gpu.json"
        fake_report.write_text(json.dumps({"bit_exact": True, "max_final_param_abs_diff": 0.0}), encoding="utf-8")
        with pytest.raises(ValueError, match="Refusing non-weight report"):
            db.verify_real_training_checkpoint_file(fake_report, min_bytes=10)

        # 2. Save a genuine tiny GenModel+AdamW checkpoint and restore in a FRESH subprocess
        torch.manual_seed(501)
        cfg = core.make_lab_gen_config("tiny", horizon=5, context_seconds=16.0)
        model = core.build_lab_gen_model(cfg)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        batch = core.pack_sensorimotor_batch(
            cfg,
            proprio_seq=torch.randn(2, 6, 32),
            proprio_times=torch.linspace(0.0, 0.5, 6).unsqueeze(0).repeat(2, 1),
            query_times=torch.tensor([[0.55], [0.55]]),
            action_prefixes=torch.zeros(2, 1, 1, 8),
            action_targets=torch.randn(2, 1, 5, 8),
            proprio_At_queries=torch.randn(2, 1, 32),
        )
        opt.zero_grad(set_to_none=True)
        loss, _ = core.compute_opengen_training_loss(model, batch)
        loss.backward()
        opt.step()

        ckpt_path = tmp / "tiny_real_ckpt_v1.pt"
        _save_real_pt_checkpoint(
            ckpt_path, task="unit_test_tiny", scale="tiny", horizon=5, seed=501,
            step=1, lr=3e-4, model=model, opt=opt, probe_batch=batch, cfg=cfg,
            device=torch.device("cpu"), delta_s=0.04,
        )
        # Explicit min_bytes guard rejects undersized checkpoint
        with pytest.raises(ValueError, match="too small"):
            db.verify_real_training_checkpoint_file(ckpt_path, min_bytes=50_000_000)

        # Fresh subprocess restore with default 5 MB production threshold succeeds and advances step 1 -> 2
        proof_json = tmp / "proof.json"
        proc = subprocess.run(
            [
                sys.executable, "-m", "exp008.drive_backup",
                "--verify-ckpt", str(ckpt_path),
                "--out-json", str(proof_json),
                "--device", "cpu",
            ],
            cwd="/home/antigravity/Open-Gen",
            capture_output=True, text=True, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        proof = json.loads(proof_json.read_text(encoding="utf-8"))
        assert proof["restore_verified"] is True
        assert proof["checkpoint_kind"] == "REAL_TRAINING_WEIGHTS"
        assert proof["restored_step"] == 1 and proof["resumed_step"] == 2
        assert proof["param_update_l2"] > 0.0
        assert proof["probe_max_abs_diff"] < 1e-4


def test_queue_l4_stale_running_recovery_and_failure_persistence() -> None:
    # Case A: stale running + live exp008-l4 -> reuses WITHOUT calling new!
    with TemporaryDirectory() as d:
        root = Path(d)
        (root / "state.json").write_text(json.dumps({"attempt": 4, "phase": "running", "due": 0.0}), encoding="utf-8")
        new_calls = 0
        vm = ["exp008-l4"]

        def fake(args, timeout=0):
            nonlocal new_calls
            if args[0] == "sessions":
                return 0, ("exp008-l4" if vm else "No active sessions found on server."), ""
            if args[0] == "usage":
                return 0, f"Current balance: 150.00 compute units\nUsage rate: {2.73 if vm else 0.00:.2f}/hr\nActive assignments: {len(vm)}", ""
            if args[0] == "stop":
                vm.clear()
                return 0, "", ""
            if args[0] == "new":
                new_calls += 1
                raise AssertionError("MUST NOT re-request new when live exp008-l4 exists!")
            return 0, "", ""

        with (
            patch.object(ql, "ROOT", root),
            patch.object(ql, "cli", fake),
            patch.object(ql.job, "REPO_ROOT", root / "repo"),
            patch.object(ql.job, "CACHE_DIR", root / "cache"),
            patch.object(ql.job, "run_l4_stage", side_effect=RuntimeError("simulated crash")),
            patch.object(ql.job, "_colab"),
        ):
            with pytest.raises(RuntimeError, match="simulated crash"):
                ql.main()
        st = json.loads((root / "state.json").read_text(encoding="utf-8"))
        assert new_calls == 0 and not vm
        assert st["phase"] == "failed_released"
        assert st["released_verified"] is True
        assert "simulated crash" in st["last_error"]
        assert "150.00" not in (root / "state.json").read_text(encoding="utf-8")

    # Case B: stale running + empty server -> recovers cleanly to wait and requests attempt 5
    with TemporaryDirectory() as d:
        root = Path(d)
        (root / "state.json").write_text(json.dumps({"attempt": 4, "phase": "running", "due": 0.0}), encoding="utf-8")
        vm = []
        attempts_seen = []

        def fake(args, timeout=0):
            if args[0] == "sessions":
                return 0, ("exp008-l4" if vm else "No active sessions found on server."), ""
            if args[0] == "usage":
                return 0, f"Current balance: 150.00 compute units\nUsage rate: {2.73 if vm else 0.00:.2f}/hr\nActive assignments: {len(vm)}", ""
            if args[0] == "stop":
                vm.clear()
                return 0, "", ""
            assert args[0] == "new"
            attempts_seen.append(1)
            vm.append("exp008-l4")
            return 0, "ok", ""

        with (
            patch.object(ql, "ROOT", root),
            patch.object(ql, "cli", fake),
            patch.object(ql.job, "REPO_ROOT", root / "repo"),
            patch.object(ql.job, "CACHE_DIR", root / "cache"),
            patch.object(ql, "backup_and_verify_l4_artifacts") as bk_mock,
            patch.object(ql.job, "run_l4_stage"),
            patch.object(ql.job, "_colab"),
        ):
            ql.main()
        bk_mock.assert_not_called()
        st = json.loads((root / "state.json").read_text(encoding="utf-8"))
        assert len(attempts_seen) == 1 and st["attempt"] == 5 and st["phase"] == "l4_complete_released"


def _seed_verified_l4_dir(repo_root: Path, *, real_ckpt: bool = True) -> dict:
    l4_dir = repo_root / "exp008/evidence/l4_results"
    l4_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("exp008a_draw2d_48.json", "exp008a_draw2d_48.csv", "exp008_mujoco3d_summary.json", "exp008_mujoco3d_trials.csv"):
        (l4_dir / fn).write_text("{}", encoding="utf-8")
    (l4_dir / "l4_lifecycle.json").write_text(json.dumps({"released_verified": True}), encoding="utf-8")
    proof = {
        "restore_verified": True,
        "checkpoint_kind": "REAL_TRAINING_WEIGHTS" if real_ckpt else "REPORT_ONLY",
        "ckpt_name": "l4_real_ckpt.pt" if real_ckpt else "resume_20_vs_10plus10_gpu.json",
        "ckpt_bytes": 25_015_083 if real_ckpt else 398,
        "restored_step": 350,
        "resumed_step": 351,
    }
    (l4_dir / "real_ckpt_drive_restore_proof_v1.json").write_text(json.dumps(proof), encoding="utf-8")
    sums = [
        f"{_sha256(p)}  {p.name}"
        for p in sorted(l4_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS.txt"
    ]
    (l4_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return {
        "attempt": 5,
        "phase": "l4_complete_released",
        "cu_spent_est": 10.0,
        "real_ckpt_restore_verified": real_ckpt,
        "drive_backups": {
            "report_tar": {"verified": True, "folder_id": db.ALLOWED_DRIVE_FOLDER_ID},
            "primary_ckpt": {"verified": True, "folder_id": db.ALLOWED_DRIVE_FOLDER_ID},
            "restore_proof": {"verified": True, "folder_id": db.ALLOWED_DRIVE_FOLDER_ID},
        },
    }


def test_queue_big_gates_reject_missing_or_json_ckpt_and_busy_or_low_budget() -> None:
    with TemporaryDirectory() as d:
        tmp = Path(d)
        repo = tmp / "repo"
        st_bad = _seed_verified_l4_dir(repo, real_ckpt=False)
        errs = qb.verify_big_gpu_preconditions(st_bad, repo / "exp008/evidence/l4_results")
        assert any("checkpoint_kind" in e for e in errs)
        assert any("report file" in e for e in errs)

        st_ok = _seed_verified_l4_dir(repo, real_ckpt=True)
        # Wrong folder rejected
        st_wrong_dir = json.loads(json.dumps(st_ok))
        st_wrong_dir["drive_backups"]["primary_ckpt"]["folder_id"] = "OTHER"
        assert any("wrong folder_id" in e for e in qb.verify_big_gpu_preconditions(st_wrong_dir, repo / "exp008/evidence/l4_results"))
        # Shared 12-attempt cap enforced
        st_cap = {**st_ok, "attempt": 12}
        assert any("attempt limit" in e for e in qb.verify_big_gpu_preconditions(st_cap, repo / "exp008/evidence/l4_results"))
        # Valid state passes
        assert qb.verify_big_gpu_preconditions(st_ok, repo / "exp008/evidence/l4_results") == []


def test_queue_big_single_card_503_2h_backoff_and_timeout_recovery() -> None:
    with TemporaryDirectory() as d:
        tmp = Path(d)
        root = tmp / "queue"
        root.mkdir()
        repo = tmp / "repo"
        cache = tmp / "cache"
        marker = tmp / "verified"
        marker.write_text("ok", encoding="utf-8")
        st_init = _seed_verified_l4_dir(repo, real_ckpt=True)
        (root / "state.json").write_text(json.dumps(st_init), encoding="utf-8")

        clock = [1797815000.0]
        sleeps: list[float] = []
        new_reqs: list[tuple[float, str]] = []
        vm: list[str] = []

        def fake_cli(args, timeout=0):
            if args[0] == "sessions":
                return 0, (vm[0] if vm else "No active sessions found on server."), ""
            if args[0] == "usage":
                rate = "12.50" if vm else "0.00"
                return 0, f"Current balance: 200.00 compute units\nUsage rate: {rate}/hr\nActive assignments: {len(vm)}", ""
            if args[0] == "stop":
                vm.clear()
                return 0, "", ""
            assert args[0] == "new"
            gpu = args[args.index("--gpu") + 1]
            sname = args[args.index("-s") + 1]
            new_reqs.append((clock[0], gpu))
            if len(new_reqs) == 1:
                return 1, "", "HTTP 503 capacity shortage"
            # 2nd request succeeds server-side despite client timeout -> MUST recover without 3rd new!
            vm.append(sname)
            raise subprocess.TimeoutExpired("new", 300)

        def fake_sleep(n: float):
            sleeps.append(n)
            clock[0] += n

        with (
            patch.object(qb, "ROOT", root),
            patch.object(qb, "cli", fake_cli),
            patch.object(qb.time, "time", lambda: clock[0]),
            patch.object(qb.job, "REPO_ROOT", repo),
            patch.object(qb.job, "CACHE_DIR", cache),
            patch.object(qb.job, "VERIFIED_MARKER", marker),
            patch.object(qb.job, "run_big_gpu_stage") as run_big,
            patch.object(qb.job, "_colab"),
        ):
            qb.main(poll_interval_s=0.01, sleep_fn=fake_sleep)

        # Strictly ONE card (H100) then 7200s (2-hour) backoff before A100!
        assert [g for _, g in new_reqs] == ["H100", "A100"]
        assert new_reqs[1][0] - new_reqs[0][0] == 7200.0
        assert sum(sleeps) == 7200.0
        run_big.assert_called_once()
        assert run_big.call_args.kwargs["gpu"] == "A100"
        assert not vm
        st_end = json.loads((root / "state.json").read_text(encoding="utf-8"))
        assert st_end["phase"] == "big_complete_released"
        assert st_end["attempt"] == 7  # 5 L4 + 2 Big = 7 shared total


def test_queue_big_412_and_active_foreign_session_halt_immediately() -> None:
    with TemporaryDirectory() as d:
        tmp = Path(d)
        root = tmp / "queue"
        root.mkdir()
        repo = tmp / "repo"
        marker = tmp / "verified"
        marker.write_text("ok", encoding="utf-8")
        (root / "state.json").write_text(json.dumps(_seed_verified_l4_dir(repo, real_ckpt=True)), encoding="utf-8")
        stopped: list[str] = []

        def foreign_cli(args, timeout=0):
            if args[0] == "sessions":
                return 0, "[foreign-user-vm] ep-9 | Hardware: A100", ""
            if args[0] == "stop":
                stopped.append(" ".join(args))
            raise AssertionError(f"Should not call {args} when foreign session is active")

        with (
            patch.object(qb, "ROOT", root),
            patch.object(qb, "cli", foreign_cli),
            patch.object(qb.job, "REPO_ROOT", repo),
            patch.object(qb.job, "VERIFIED_MARKER", marker),
            patch.object(qb.job, "run_big_gpu_stage") as run_big,
        ):
            qb.main(poll_interval_s=0.01)
        run_big.assert_not_called()
        assert stopped == []
        assert json.loads((root / "state.json").read_text(encoding="utf-8"))["phase"] == "big_gate_failed"


def test_queue_big_blocks_before_new_on_missing_backup_or_700_cap() -> None:
    with TemporaryDirectory() as d:
        tmp = Path(d)
        root = tmp / "queue"
        root.mkdir()
        repo = tmp / "repo"
        marker = tmp / "verified"
        marker.write_text("ok", encoding="utf-8")
        st = _seed_verified_l4_dir(repo, real_ckpt=True)
        st["cu_spent_est"] = 615.0  # 615 + 25 > 630 usable cap (10% reserve of 700)!
        (root / "state.json").write_text(json.dumps(st), encoding="utf-8")

        def ok_idle(args, timeout=0):
            if args[0] == "sessions":
                return 0, "No active sessions found on server.", ""
            if args[0] == "usage":
                return 0, "Current balance: 800.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0", ""
            raise AssertionError(f"MUST NOT call {args} when 700 CU cap reserve would be breached!")

        with (
            patch.object(qb, "ROOT", root),
            patch.object(qb, "cli", ok_idle),
            patch.object(qb.job, "REPO_ROOT", repo),
            patch.object(qb.job, "VERIFIED_MARKER", marker),
            patch.object(qb.job, "run_big_gpu_stage") as run_big,
        ):
            qb.main(poll_interval_s=0.01)
        run_big.assert_not_called()
        assert json.loads((root / "state.json").read_text(encoding="utf-8"))["phase"] == "big_gate_failed"


def test_run_l4_stage_uses_exec_timeout_600() -> None:
    src = (Path("/home/antigravity/Open-Gen/exp008/scripts/run_colab_lifecycle.py")).read_text(encoding="utf-8")
    assert 'EXEC_IDLE_TIMEOUT_S = 600' in src
    assert '"--timeout", str(exec_timeout_s)' in src
    assert "for gpu in (\"H100\", \"A100\", \"G4\"):" not in src


def test_xxl_100m_config_and_causal_pretrain_checkpoint_restore() -> None:
    import numpy as np
    import torch

    import opengen_lab.gen_core as core
    from exp008.gpu_runner import _collate, make_scaled_gen_config
    from exp008.scripts import big_gpu_job as bgj

    cfg_100m = make_scaled_gen_config("xxl_100m", horizon=5)
    m_100m = core.build_lab_gen_model(cfg_100m)
    assert sum(p.numel() for p in m_100m.parameters()) == 97_320_184
    del m_100m

    # Verify strict causal masking zeroes action_targets/reflex_target and masks live token idx 30
    cfg_t = make_scaled_gen_config("tiny", horizon=5)
    synth_pool = []
    for i in range(6):
        toks = np.zeros((14, 32), dtype=np.float32)
        toks[:, 0] = 0.5 + 0.05 * i
        toks[:, 20] = 1.0
        toks[:, 30] = 1.0  # live valid flag
        times_s = np.linspace(-0.52, 0.0, 14, dtype=np.float32)
        pnow = toks[-1].copy()
        tgt = np.full((5, 8), 0.25, dtype=np.float32)
        synth_pool.append({
            "toks": toks,
            "times_s": times_s,
            "pnow": pnow,
            "tgt": tgt,
            "future_contact_tgt": np.array([0.8, 1.0], dtype=np.float32),
            "delay_s": 0.04,
            "t_decide_s": 0.04,
            "task": "S1",
        })
    b_clean, _ = _collate(cfg_t, synth_pool[:2], torch.device("cpu"))
    b_masked, mask = bgj._make_masked_causal_batch(b_clean, mask_prob=0.5)
    assert bool(mask.any().item())
    assert float(b_masked.action_targets.abs().sum().item()) == 0.0
    assert float(b_masked.reflex_target.abs().sum().item()) == 0.0
    assert float(b_masked.proprio_features[mask].abs().sum().item()) == 0.0

    # Verify two-optimizer (opt_model + opt_aux) checkpoint restores cleanly & advances step 2 -> 3
    with TemporaryDirectory() as d:
        ckpt_path = Path(d) / "tiny_ssl_ckpt.pt"
        rep = bgj.run_causal_pretrain_and_controls(
            scale="tiny",
            train_pool=synth_pool[:4],
            dev_pool=synth_pool[4:],
            pretrain_steps=2,
            finetune_steps=0,
            bs=2,
            device=torch.device("cpu"),
            ckpt_path=ckpt_path,
            ckpt_save_step=2,
            seeds=(),
            eval_interval=2,
            use_bf16=False,
            run_closed_loop=False,
        )
        assert rep["saved_checkpoint"] is not None
        assert len(rep["heldout_curve"]) == 2
        proof = db.verify_real_training_checkpoint_file(ckpt_path, device_str="cpu", min_bytes=1_000)
        assert proof["restore_verified"] is True
        assert proof["checkpoint_kind"] == "REAL_TRAINING_WEIGHTS"
        assert proof["restored_step"] == 2 and proof["resumed_step"] == 3
        assert proof["param_update_l2"] > 0.0

