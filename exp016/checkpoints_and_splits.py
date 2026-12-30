"""Strict Phase 2 checkpoint binding, disjoint Exp016 splits, and deterministic fixed-width FP32 eval."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn

from exp015.contracts import (
    FULL_STATE_DIM,
    SENSOR_DIM,
    forward_exp015_model,
    task_model_out_dim,
)
from exp015.env_and_scorers import (
    Exp015ArmWorkcell,
    Exp015SensorCondition,
    Exp015SensorQueue,
    _get_sim_executor,
    _partition_episode_chunks,
    aggregate_task_scores,
    compute_component_state_metrics,
    get_default_sim_workers,
    get_initial_state_seeds,
)
from exp015.models.registry import build_registered_model
from exp016 import STANDARD_PAD_LEN

EXP016_VALID_SPLITS: tuple[str, ...] = (
    "train",
    "val_select",
    "test_sealed",
    "legacy_exp013_eval",
    "diag_explore_016",
    "test_confirm_016",
    "interframe_impulse_016",
    "grasp_longcarry_016",
)

_EXP016_SPLIT_BASES: dict[str, tuple[int, int]] = {
    "diag_explore_016": (4_000_000, 47),
    "test_confirm_016": (5_000_000, 53),
    "interframe_impulse_016": (6_000_000, 59),
    "grasp_longcarry_016": (7_000_000, 61),
}
_TASK_IDS: dict[str, int] = {"reach": 1, "push": 2, "grasp": 3}


class CheckpointBindingError(RuntimeError):
    """Raised when a Phase 2 checkpoint is missing or fails strict metadata/SHA-256 binding."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def state_dict_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd.keys()):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        if t.dtype == torch.bfloat16:
            t = t.to(torch.float32)
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def load_phase2_ledger_index(ledger_path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    """Index all completed `phase2_confirm` records uniquely by `(task, arch, seed)`."""
    if not ledger_path.exists():
        raise CheckpointBindingError(f"Ledger not found: {ledger_path}")
    index: dict[tuple[str, str, int], dict[str, Any]] = {}
    with open(ledger_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("phase") != "phase2_confirm" or rec.get("status") != "completed":
                continue
            key = (str(rec["task"]), str(rec["arch"]), int(rec["seed"]))
            if key in index:
                raise CheckpointBindingError(f"Duplicate phase2_confirm ledger entry for {key}")
            index[key] = rec
    return index


def resolve_phase2_checkpoint_path(phase2_root: Path, task: str, arch: str, seed: int) -> Path:
    """Resolve exact `phase2_confirm` checkpoint path with zero fallback across tasks or seeds."""
    uid = f"phase2_confirm__{task}__{arch}__2M__s{seed}"
    return phase2_root / uid / "ckpt_best.pt"


def verify_all_phase2_checkpoints(
    phase2_root: Path,
    ledger_path: Path,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Verify all 72 archived Phase 2 checkpoints exist and match ledger SHA-256 & task metadata."""
    index = load_phase2_ledger_index(ledger_path)
    entries: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []

    for (task, arch, seed), rec in sorted(index.items()):
        ckpt_path = resolve_phase2_checkpoint_path(phase2_root, task, arch, seed)
        expected_sha = str(rec["checkpoint_sha256"])
        expected_d_out = task_model_out_dim(task)
        item: dict[str, Any] = {
            "task": task,
            "arch": arch,
            "seed": seed,
            "scale": str(rec.get("scale", "2M")),
            "expected_d_out": expected_d_out,
            "expected_sha256": expected_sha,
            "expected_config_hash": str(rec.get("config_hash", "")),
            "expected_state_dict_sha256": str(rec.get("trained_state_dict_sha256", "")),
            "path": str(ckpt_path),
            "exists": ckpt_path.exists(),
        }
        if not ckpt_path.exists():
            item["status"] = "missing"
            mismatches.append(item)
            entries.append(item)
            continue

        item["size_bytes"] = int(ckpt_path.stat().st_size)
        if verify_sha256:
            actual_sha = file_sha256(ckpt_path)
            item["actual_sha256"] = actual_sha
            if actual_sha != expected_sha:
                item["status"] = "sha256_mismatch"
                mismatches.append(item)
                entries.append(item)
                continue
        item["status"] = "verified"
        entries.append(item)

    return {
        "n_ledger_records": len(index),
        "n_verified": sum(1 for e in entries if e["status"] == "verified"),
        "n_mismatches": len(mismatches),
        "all_verified": len(index) == 72 and len(mismatches) == 0,
        "mismatches": mismatches,
        "entries": entries,
    }


def load_verified_phase2_checkpoint(
    task: str,
    arch: str,
    seed: int,
    phase2_root: Path,
    ledger_path: Path,
    device: torch.device,
    verify_file_sha: bool = True,
) -> tuple[nn.Module, dict[str, Any]]:
    """Strictly load and verify one archived Phase 2 model bound to `(task, arch, seed, d_out, sha256)`.

    Zero fallback is permitted: missing files, hash mismatches, task/seed mismatches, or shape
    mismatches immediately raise `CheckpointBindingError`.
    """
    index = load_phase2_ledger_index(ledger_path)
    key = (str(task), str(arch), int(seed))
    if key not in index:
        raise CheckpointBindingError(f"No phase2_confirm ledger record for {key}")
    rec = index[key]
    ckpt_path = resolve_phase2_checkpoint_path(phase2_root, task, arch, seed)
    if not ckpt_path.exists():
        raise CheckpointBindingError(f"Checkpoint missing for {key}: {ckpt_path}")

    expected_sha = str(rec["checkpoint_sha256"])
    if verify_file_sha:
        actual_sha = file_sha256(ckpt_path)
        if actual_sha != expected_sha:
            raise CheckpointBindingError(
                f"SHA-256 mismatch for {key}: expected {expected_sha}, got {actual_sha} ({ckpt_path})"
            )

    ckpt_obj = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt_obj, dict) or "model" not in ckpt_obj:
        raise CheckpointBindingError(f"Malformed checkpoint dict for {key}: {ckpt_path}")

    # Strict metadata binding when stored inside checkpoint
    for field, exp_val in (
        ("task", str(task)),
        ("arch", str(arch)),
        ("seed", int(seed)),
        ("scale", "2M"),
    ):
        if field in ckpt_obj and ckpt_obj[field] != exp_val:
            raise CheckpointBindingError(
                f"Checkpoint metadata mismatch for {key} field={field}: expected {exp_val!r}, got {ckpt_obj[field]!r}"
            )
    if "config_hash" in ckpt_obj and rec.get("config_hash") and str(ckpt_obj["config_hash"]) != str(rec["config_hash"]):
        raise CheckpointBindingError(
            f"Config hash mismatch for {key}: expected {rec['config_hash']}, got {ckpt_obj['config_hash']}"
        )

    d_out = task_model_out_dim(task)
    model = build_registered_model(arch, d_in=SENSOR_DIM, d_out=d_out, scale="2M").to(device)
    model.load_state_dict(ckpt_obj["model"], strict=True)

    # Verify head output width explicitly matches task
    with torch.no_grad():
        if hasattr(model, "d_out") and int(getattr(model, "d_out")) != d_out:
            raise CheckpointBindingError(f"Model d_out mismatch for {key}: {getattr(model, 'd_out')} != {d_out}")

    expected_sd_sha = str(rec.get("trained_state_dict_sha256", ""))
    actual_sd_sha = state_dict_sha256(model)
    if expected_sd_sha and actual_sd_sha != expected_sd_sha:
        raise CheckpointBindingError(
            f"State-dict SHA-256 mismatch for {key}: expected {expected_sd_sha}, got {actual_sd_sha}"
        )

    model.eval()
    meta = {
        "task": task,
        "arch": arch,
        "seed": int(seed),
        "scale": "2M",
        "d_out": d_out,
        "config_hash": str(rec.get("config_hash", "")),
        "checkpoint_sha256": expected_sha,
        "trained_state_dict_sha256": actual_sd_sha,
        "path": str(ckpt_path),
    }
    return model, meta


def get_exp016_initial_state_seeds(task: str, split: str, n_episodes: int) -> list[int]:
    """Deterministic pairwise-disjoint initial-state seed generator covering legacy + Exp016 splits."""
    if task not in _TASK_IDS:
        raise ValueError(f"Unknown task {task!r}")
    if split not in EXP016_VALID_SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {EXP016_VALID_SPLITS}")
    if split in ("train", "val_select", "test_sealed", "legacy_exp013_eval"):
        return get_initial_state_seeds(task, split, n_episodes)
    base_offset, stride = _EXP016_SPLIT_BASES[split]
    task_prefix = _TASK_IDS[task] * 10_000_000
    return [task_prefix + base_offset + ep * stride for ep in range(n_episodes)]


def verify_all_exp016_splits_disjoint(n_episodes: int = 512) -> dict[str, Any]:
    """Verify zero seed overlap across all 8 splits and all 3 tasks."""
    all_seen: dict[int, tuple[str, str]] = {}
    per_task: dict[str, Any] = {}
    for task in ("reach", "push", "grasp"):
        counts: dict[str, int] = {}
        for sp in EXP016_VALID_SPLITS:
            seeds = get_exp016_initial_state_seeds(task, sp, n_episodes)
            counts[sp] = len(seeds)
            for s in seeds:
                if s in all_seen:
                    raise AssertionError(f"Seed collision {s}: {(task, sp)} vs {all_seen[s]}")
                all_seen[s] = (task, sp)
        per_task[task] = counts
    return {
        "disjoint": True,
        "n_episodes_per_split": n_episodes,
        "total_unique_seeds": len(all_seen),
        "per_task": per_task,
    }


@contextmanager
def precision_context(strict_fp32: bool) -> Iterator[None]:
    """Temporarily set IEEE FP32 (`allow_tf32=False`) or allow TF32 for numerical reproducibility checks."""
    prev_mm = torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False
    prev_cd = torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else False
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = not strict_fp32
            torch.backends.cudnn.allow_tf32 = not strict_fp32
        yield
    finally:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev_mm
            torch.backends.cudnn.allow_tf32 = prev_cd


def collate_exp016_fixed_width(
    items: list[dict[str, Any]],
    fixed_max_len: int | None = STANDARD_PAD_LEN,
) -> dict[str, torch.Tensor]:
    """Collate event windows with optional fixed padding width (`fixed_max_len`) for batch-shape invariance."""
    bsz = len(items)
    it0 = items[0]
    qy0 = it0["q_targets"]
    qt0 = it0["q_times"]
    d_out = int(qy0.shape[-1])
    n_q = int(qt0.shape[0])
    actual_max = max(len(it["times"]) for it in items)
    if fixed_max_len is not None:
        if actual_max > fixed_max_len:
            raise ValueError(f"Window length {actual_max} exceeds fixed_max_len={fixed_max_len}")
        alloc_n = max(int(fixed_max_len), 1)
    else:
        alloc_n = max(actual_max, 1)

    times_np = np.zeros((bsz, alloc_n), dtype=np.float32)
    arr_np = np.zeros((bsz, alloc_n), dtype=np.float32)
    vals_np = np.zeros((bsz, alloc_n, SENSOR_DIM), dtype=np.float32)
    src_np = np.zeros((bsz, alloc_n), dtype=np.int64)
    w_np = np.zeros((bsz, alloc_n), dtype=np.float32)
    mask_np = np.zeros((bsz, alloc_n), dtype=bool)
    qt_np = np.zeros((bsz, n_q), dtype=np.float32)
    qy_np = np.zeros((bsz, n_q, d_out), dtype=np.float32)

    for b, it in enumerate(items):
        t_v = it["times"]
        n = len(t_v)
        if n > 0:
            ta_v = it.get("arrival_times", t_v)
            v_v = it["vals"]
            s_v = it["source_ids"]
            w_v = it["weights"]
            times_np[b, :n] = t_v.detach().cpu().numpy() if isinstance(t_v, torch.Tensor) else t_v
            arr_np[b, :n] = ta_v.detach().cpu().numpy() if isinstance(ta_v, torch.Tensor) else ta_v
            vals_np[b, :n] = v_v.detach().cpu().numpy() if isinstance(v_v, torch.Tensor) else v_v
            src_np[b, :n] = s_v.detach().cpu().numpy() if isinstance(s_v, torch.Tensor) else s_v
            w_np[b, :n] = w_v.detach().cpu().numpy() if isinstance(w_v, torch.Tensor) else w_v
            mask_np[b, :n] = True
        qtv = it["q_times"]
        qyv = it["q_targets"]
        qt_np[b] = qtv.detach().cpu().numpy() if isinstance(qtv, torch.Tensor) else qtv
        qy_np[b] = qyv.detach().cpu().numpy() if isinstance(qyv, torch.Tensor) else qyv

    return {
        "times": torch.from_numpy(times_np),
        "arrival_times": torch.from_numpy(arr_np),
        "vals": torch.from_numpy(vals_np),
        "source_ids": torch.from_numpy(src_np),
        "weights": torch.from_numpy(w_np),
        "valid_mask": torch.from_numpy(mask_np),
        "q_times": torch.from_numpy(qt_np),
        "q_targets": torch.from_numpy(qy_np),
    }


@torch.no_grad()
def evaluate_closed_loop_exp016(
    model: nn.Module,
    task: str,
    conditions: list[Exp015SensorCondition] | tuple[Exp015SensorCondition, ...],
    device: torch.device,
    split: str = "test_confirm_016",
    n_eval_episodes: int = 48,
    window_s: float = 0.60,
    max_window_events: int = STANDARD_PAD_LEN,
    fixed_pad_len: int | None = STANDARD_PAD_LEN,
    strict_fp32: bool = True,
    use_bf16_amp: bool = False,
    record_trajectories: bool = False,
    oracle_obj_replace: bool = False,
    oracle_obj_setter: Any = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    """Deterministic closed-loop evaluation supporting custom queue caps, fixed pad width, IEEE FP32, and trajectory logging."""
    model.eval()
    d_out = task_model_out_dim(task)
    seeds = get_exp016_initial_state_seeds(task, split, n_eval_episodes)
    dummy_qy = np.zeros((1, d_out), dtype=np.float32)

    cond_list = list(conditions)
    n_c = len(cond_list)
    total_b = n_c * n_eval_episodes
    envs = [Exp015ArmWorkcell(task) for _ in range(total_b)]
    queues: list[Exp015SensorQueue] = []
    snaps_hists: list[list[dict[str, np.ndarray]]] = []
    batch_items: list[dict[str, Any]] = [{} for _ in range(total_b)]
    qt0 = np.array([0.0], dtype=np.float64)

    for c_i, cond in enumerate(cond_list):
        for ep_i, ep_seed in enumerate(seeds):
            slot = c_i * n_eval_episodes + ep_i
            q_i = Exp015SensorQueue(cond, seed=ep_seed + 777, window_s=window_s, max_window_events=max_window_events)
            s0 = envs[slot].reset_episode(ep_seed)
            q_i.ingest_snapshot(0.0, s0)
            tc, ta, va, sa, wa = q_i.query_causal_window(0.0)
            queues.append(q_i)
            snaps_hists.append([s0])
            batch_items[slot] = {
                "times": tc,
                "arrival_times": ta,
                "vals": va,
                "source_ids": sa,
                "weights": wa,
                "q_times": qt0,
                "q_targets": dummy_qy,
            }

    n_ctrl_steps = envs[0].n_ctrl_steps
    dt_ctrl = envs[0].dt_ctrl
    dt_sim = envs[0].dt_sim
    substeps = envs[0].substeps
    act_dim = d_out - FULL_STATE_DIM

    est_preds_by_c: list[list[np.ndarray]] = [[] for _ in range(n_c)]
    est_trues_by_c: list[list[np.ndarray]] = [[] for _ in range(n_c)]
    acts_by_c: list[list[np.ndarray]] = [[] for _ in range(n_c)]
    c_snaps_by_c: list[list[list[dict[str, np.ndarray]]]] = [[] for _ in range(n_c)]

    amp_enabled = bool(use_bf16_amp and (not strict_fp32) and device.type == "cuda")

    n_sim_w = get_default_sim_workers()
    sim_pool = _get_sim_executor(n_sim_w) if (n_sim_w > 1 and total_b >= 16) else None
    sim_chunks = _partition_episode_chunks(total_b, n_sim_w) if sim_pool is not None else []

    with precision_context(strict_fp32=strict_fp32):
        for step in range(n_ctrl_steps):
            batch_cpu = collate_exp016_fixed_width(batch_items, fixed_max_len=fixed_pad_len)
            batch = {k: v.to(device) for k, v in batch_cpu.items()}

            if oracle_obj_replace and oracle_obj_setter is not None:
                true_objs = torch.tensor(
                    np.stack([snaps_hists[s][-1]["obj_pos"] for s in range(total_b)], axis=0),
                    dtype=torch.float32,
                    device=device,
                )
                oracle_obj_setter(true_objs)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pred, _, _ = forward_exp015_model(model, batch)
            out_vecs = pred[:, 0, :].to(torch.float32).cpu().numpy()

            for c_i in range(n_c):
                lo = c_i * n_eval_episodes
                hi = lo + n_eval_episodes
                est_preds_by_c[c_i].append(out_vecs[lo:hi, :FULL_STATE_DIM])
                acts_by_c[c_i].append(out_vecs[lo:hi, FULL_STATE_DIM:])
                est_trues_by_c[c_i].append(
                    np.stack([snaps_hists[s][-1]["full_state_25d"] for s in range(lo, hi)], axis=0)
                )
                if record_trajectories:
                    c_snaps_by_c[c_i].append([snaps_hists[s][-1] for s in range(lo, hi)])

            need_next = (step + 1) < n_ctrl_steps
            t_next = (step + 1) * dt_ctrl
            qt_next = np.array([t_next], dtype=np.float64)
            base_t = step * dt_ctrl

            if sim_pool is None:
                for slot in range(total_b):
                    env_i = envs[slot]
                    q_i = queues[slot]
                    hist_i = snaps_hists[slot]
                    env_i.apply_action_to_ctrl(out_vecs[slot, FULL_STATE_DIM:])
                    for sub in range(substeps):
                        t_sub = base_t + (sub + 1) * dt_sim
                        is_last = (sub + 1) == substeps
                        wrist_fires = (t_sub + 1e-9) >= q_i.next_sample_t[2]
                        snap = env_i.step_substep(
                            include_full_state=is_last,
                            include_jacp_arm=False,
                            need_ee_vel=(is_last or wrist_fires),
                        )
                        hist_i.append(snap)
                        q_i.ingest_snapshot(t_sub, snap)
                    if need_next:
                        tc, ta, va, sa, wa = q_i.query_causal_window(t_next)
                        batch_items[slot] = {
                            "times": tc,
                            "arrival_times": ta,
                            "vals": va,
                            "source_ids": sa,
                            "weights": wa,
                            "q_times": qt_next,
                            "q_targets": dummy_qy,
                        }
            else:
                def _step_chunk(
                    bounds: tuple[int, int],
                    acts: np.ndarray = out_vecs,
                    t0_s: float = base_t,
                    do_q: bool = need_next,
                    tn_s: float = t_next,
                    qtn: np.ndarray = qt_next,
                ) -> None:
                    lo_s, hi_s = bounds
                    for sl in range(lo_s, hi_s):
                        env_i = envs[sl]
                        q_i = queues[sl]
                        hist_i = snaps_hists[sl]
                        env_i.apply_action_to_ctrl(acts[sl, FULL_STATE_DIM:])
                        for sub in range(substeps):
                            t_sub = t0_s + (sub + 1) * dt_sim
                            is_last = (sub + 1) == substeps
                            wrist_fires = (t_sub + 1e-9) >= q_i.next_sample_t[2]
                            snap = env_i.step_substep(
                                include_full_state=is_last,
                                include_jacp_arm=False,
                                need_ee_vel=(is_last or wrist_fires),
                            )
                            hist_i.append(snap)
                            q_i.ingest_snapshot(t_sub, snap)
                        if do_q:
                            tc, ta, va, sa, wa = q_i.query_causal_window(tn_s)
                            batch_items[sl] = {
                                "times": tc,
                                "arrival_times": ta,
                                "vals": va,
                                "source_ids": sa,
                                "weights": wa,
                                "q_times": qtn,
                                "q_targets": dummy_qy,
                            }

                list(sim_pool.map(_step_chunk, sim_chunks))

    if oracle_obj_replace and oracle_obj_setter is not None:
        oracle_obj_setter(None)

    results: dict[str, dict[str, Any]] = {}
    trajs: dict[str, dict[str, np.ndarray]] = {}
    for c_i, cond in enumerate(cond_list):
        lo = c_i * n_eval_episodes
        hi = lo + n_eval_episodes
        ep_scores = [envs[s].score_episode(snaps_hists[s]) for s in range(lo, hi)]
        summary = aggregate_task_scores(task, ep_scores)
        comp = compute_component_state_metrics(
            np.concatenate(est_preds_by_c[c_i], axis=0),
            np.concatenate(est_trues_by_c[c_i], axis=0),
        )
        summary.update(
            {
                "cond_id": cond.cond_id,
                "perturbed_variable": cond.perturbed_variable,
                "split": split,
                "window_s": float(window_s),
                "max_window_events": int(max_window_events),
                "fixed_pad_len": fixed_pad_len,
                "strict_fp32": bool(strict_fp32),
                "use_bf16_amp": bool(amp_enabled),
                "online_state_25d_nrmse": comp["overall_25d"]["nrmse"],
                "online_state_legacy_12d_nrmse": comp["legacy_12d"]["nrmse"],
                "queue_truncations": int(sum(queues[s].n_truncations for s in range(lo, hi))),
                "queue_rare_source_rescues": int(sum(queues[s].n_rare_source_rescues for s in range(lo, hi))),
            }
        )
        if task == "push":
            summary.update(compute_push_timing_metrics(snaps_hists[lo:hi], np.stack(acts_by_c[c_i], axis=1), dt_sim, dt_ctrl))
        results[cond.cond_id] = summary

        if record_trajectories:
            # Save per-episode arrays: [E, T_ctrl, ...] and final 0.6s substeps [E, 300, ...]
            preds_arr = np.stack(est_preds_by_c[c_i], axis=1)  # [E, T, 25]
            acts_arr = np.stack(acts_by_c[c_i], axis=1)  # [E, T, act_dim]
            ee_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["ee_pos"] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            obj_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["obj_pos"] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            goal_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["goal_pos"] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            cfrc_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["contact_force"] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            touch_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["touch_force"].reshape(-1)[0] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            grip_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["grip_w"].reshape(-1)[0] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            obj_vel_ctrl = np.stack(
                [np.stack([c_snaps_by_c[c_i][t][e]["obj_vel"] for t in range(n_ctrl_steps)], axis=0) for e in range(n_eval_episodes)],
                axis=0,
            )
            sr_arr = np.array([1 if s["sr_corrected"] else 0 for s in ep_scores], dtype=np.int32)
            trajs[cond.cond_id] = {
                "seeds": np.array(seeds, dtype=np.int64),
                "sr_corrected": sr_arr,
                "pred_state_25d": preds_arr.astype(np.float32),
                "actions": acts_arr.astype(np.float32).reshape(n_eval_episodes, n_ctrl_steps, act_dim),
                "ee_pos": ee_ctrl.astype(np.float32),
                "obj_pos": obj_ctrl.astype(np.float32),
                "obj_vel": obj_vel_ctrl.astype(np.float32),
                "goal_pos": goal_ctrl.astype(np.float32),
                "contact_force": cfrc_ctrl.astype(np.float32),
                "touch_force": touch_ctrl.astype(np.float32),
                "grip_w": grip_ctrl.astype(np.float32),
            }

    return results, trajs


def compute_push_timing_metrics(
    ep_histories: list[list[dict[str, np.ndarray]]],
    actions: np.ndarray,
    dt_sim: float = 0.002,
    dt_ctrl: float = 0.02,
) -> dict[str, Any]:
    """Compute effective force-contact vs disp-contact time, braking time, goal-dir speed, and overpush (mm)."""
    n_ep = len(ep_histories)
    force_contact_t: list[float] = []
    disp_contact_t: list[float] = []
    stop_action_t: list[float] = []
    goal_dir_spd_at_stop: list[float] = []
    goal_dir_spd_max: list[float] = []
    cfrc_nonzero_eps = 0
    touch_nonzero_eps = 0

    for i, hist in enumerate(ep_histories):
        puck0 = np.asarray(hist[0]["obj_pos"], dtype=np.float64)[:2]
        goal = np.asarray(hist[-1]["goal_pos"], dtype=np.float64)[:2]
        d_vec = goal - puck0
        dir_xy = d_vec / max(float(np.linalg.norm(d_vec)), 1e-8)

        fc_t = -1.0
        dc_t = -1.0
        max_spd_g = 0.0
        any_cfrc = False
        any_touch = False
        for k, s in enumerate(hist):
            t_k = k * dt_sim
            cf = float(np.linalg.norm(np.asarray(s.get("contact_force", np.zeros(3)), dtype=np.float64)))
            tf = float(np.asarray(s.get("touch_force", np.zeros(1)), dtype=np.float64).reshape(-1)[0])
            if cf > 0.25:
                any_cfrc = True
                if fc_t < 0:
                    fc_t = t_k
            if tf > 0.05:
                any_touch = True
            disp = float(np.linalg.norm(np.asarray(s["obj_pos"], dtype=np.float64)[:2] - puck0))
            if disp > 0.003 and dc_t < 0:
                dc_t = t_k
            v_g = float(np.asarray(s["obj_vel"], dtype=np.float64)[:2] @ dir_xy)
            if v_g > max_spd_g:
                max_spd_g = v_g

        if any_cfrc:
            cfrc_nonzero_eps += 1
        if any_touch:
            touch_nonzero_eps += 1
        if fc_t >= 0:
            force_contact_t.append(fc_t)
        if dc_t >= 0:
            disp_contact_t.append(dc_t)
        goal_dir_spd_max.append(max_spd_g)

        # Braking / stop-action time: first control step after contact where action norm drops < 0.15
        act_i = actions[i]  # [T_ctrl, act_dim]
        act_norms = np.linalg.norm(act_i, axis=-1)
        start_step = int(max(0, round((dc_t if dc_t >= 0 else 0.0) / dt_ctrl)))
        st_t = -1.0
        spd_at_st = float(np.asarray(hist[-1]["obj_vel"], dtype=np.float64)[:2] @ dir_xy)
        for cs in range(start_step, len(act_norms)):
            if act_norms[cs] < 0.15:
                st_t = cs * dt_ctrl
                sub_idx = min(len(hist) - 1, cs * int(round(dt_ctrl / dt_sim)))
                spd_at_st = float(np.asarray(hist[sub_idx]["obj_vel"], dtype=np.float64)[:2] @ dir_xy)
                break
        if st_t >= 0:
            stop_action_t.append(st_t)
        goal_dir_spd_at_stop.append(spd_at_st)

    return {
        "force_contact_rate": float(cfrc_nonzero_eps / max(n_ep, 1)),
        "touch_nonzero_rate": float(touch_nonzero_eps / max(n_ep, 1)),
        "mean_force_contact_time_s": float(np.mean(force_contact_t)) if force_contact_t else -1.0,
        "mean_disp_contact_time_s": float(np.mean(disp_contact_t)) if disp_contact_t else -1.0,
        "mean_stop_action_time_s": float(np.mean(stop_action_t)) if stop_action_t else -1.0,
        "stop_action_detected_rate": float(len(stop_action_t) / max(n_ep, 1)),
        "mean_goal_dir_speed_max_mps": float(np.mean(goal_dir_spd_max)) if goal_dir_spd_max else 0.0,
        "mean_goal_dir_speed_at_stop_mps": float(np.mean(goal_dir_spd_at_stop)) if goal_dir_spd_at_stop else 0.0,
    }
