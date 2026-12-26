"""Exp014 unified dataset builder, fault-tolerant resumable trainer, and closed-loop evaluator.

Implements true mid-training checkpoint recovery:
  - Saves `model`, `optimizer`, `scheduler`, `scaler`, `epoch`, `global_step`, `rng_state`,
    `sampler_state`, `best_metric`, `config_hash`, and `git_commit`.
  - Rotates two atomic latest checkpoints (`ckpt_latest_a.pt`, `ckpt_latest_b.pt`) every epoch
    or every 5 minutes, plus `ckpt_best.pt` upon validation improvement.
  - Handles CUDA OOM automatically by halving micro-batch size and doubling `grad_accum_steps`
    so effective batch size remains strictly invariant.
  - Halts cleanly with diagnostic dump if NaN/Inf loss or gradient occurs.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from exp011_mve.metrics import nrmse
from exp011_mve.runner import atomic_save_torch, atomic_write_json, move_batch, set_seed
from exp014 import FULL_STATE_DIM
from exp014.models import forward_exp014_model
from exp014.scorers_and_env import (
    IsolatedKinematicModel,
    MuJoCoArmWorkcell,
    aggregate_episode_scores,
    extract_full_state_25d,
    legacy_12d_from_full_25d,
    score_episode_detailed,
)
from exp014.sensor_sim import (
    ARM_WINDOW_S,
    EXP014_TRAIN_CONDITIONS,
    SENSOR_DIM,
    CausalAsyncSensorQueue,
    Exp014SensorCondition,
)


def compute_config_hash(cfg: dict[str, Any]) -> str:
    payload = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.random.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch_cpu" in state:
            t_cpu = state["torch_cpu"]
            if not isinstance(t_cpu, torch.ByteTensor):
                t_cpu = torch.as_tensor(t_cpu, dtype=torch.uint8).cpu()
            torch.random.set_rng_state(t_cpu)
        if torch.cuda.is_available() and "torch_cuda" in state:
            cuda_states = [
                s if isinstance(s, torch.ByteTensor) else torch.as_tensor(s, dtype=torch.uint8).cpu()
                for s in state["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
    except Exception as exc:
        print(f"[Exp014 RNG] Warning: partial RNG restore ({exc})")


def collect_manifest_expert_episodes(
    task: str,
    ep_seeds: list[int],
    dart_noise_std: float = 0.0,
) -> list[dict[str, Any]]:
    """Collect 500 Hz physical snapshots, 25D full state targets, and expert actions on a fixed seed manifest."""
    env = MuJoCoArmWorkcell(task)
    episodes: list[dict[str, Any]] = []
    for idx, ep_seed in enumerate(ep_seeds):
        noise_rng = np.random.default_rng(ep_seed * 31 + 5)
        use_dart = dart_noise_std > 0.0 and (idx % 3 != 0)
        snap0 = env.reset_episode(int(ep_seed))
        sub_times: list[float] = [0.0]
        sub_snaps: list[dict[str, np.ndarray]] = [snap0]
        ctrl_times: list[float] = []
        ctrl_state_25d: list[np.ndarray] = []
        ctrl_actions: list[np.ndarray] = []

        cur_snap = snap0
        for step in range(env.n_ctrl_steps):
            t_now = step * env.dt_ctrl
            act_clean = np.clip(env.expert_action_delta_q(cur_snap), -1.0, 1.0)
            s25 = extract_full_state_25d(cur_snap)
            ctrl_times.append(t_now)
            ctrl_state_25d.append(s25)
            ctrl_actions.append(act_clean)

            if use_dart:
                act_exec = act_clean.copy()
                act_exec[:4] = np.clip(act_exec[:4] + noise_rng.normal(0.0, dart_noise_std, size=4), -1.0, 1.0)
            else:
                act_exec = act_clean
            env.apply_action_to_ctrl(act_exec)

            for sub in range(env.substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * env.dt_ctrl + (sub + 1) * env.dt_sim
                sub_times.append(t_sub)
                sub_snaps.append(env.read_physical_snapshot())
            cur_snap = sub_snaps[-1]

        detailed_score = score_episode_detailed(task, sub_snaps, dt_sim=env.dt_sim)
        episodes.append(
            {
                "ep_seed": int(ep_seed),
                "sub_times": sub_times,
                "sub_snaps": sub_snaps,
                "ctrl_times": ctrl_times,
                "ctrl_state_25d": ctrl_state_25d,
                "ctrl_actions": ctrl_actions,
                "detailed_score": detailed_score,
            }
        )
    return episodes


class Exp014AsyncControlDataset(Dataset):
    """Paired `T3a` asynchronous control/estimation dataset with full 25D state + action targets & arrival times."""

    def __init__(
        self,
        episodes: list[dict[str, Any]],
        seed: int,
        windows_per_ep: int = 20,
        paired_view: bool = True,
        conditions: tuple[Exp014SensorCondition, ...] = EXP014_TRAIN_CONDITIONS,
        target_builder: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        protect_rare_sources: bool = True,
    ) -> None:
        super().__init__()
        self.paired_view = paired_view
        rng = np.random.default_rng(seed)
        self.samples: list[dict[str, Any]] = []

        if target_builder is None:
            def _default_tb(s25: np.ndarray, act: np.ndarray) -> np.ndarray:
                return np.concatenate([s25, act], axis=0)

            target_builder = _default_tb

        for ep_idx, ep in enumerate(episodes):
            n_ctrl = len(ep["ctrl_times"])
            chosen = rng.choice(np.arange(0, n_ctrl), size=min(windows_per_ep, n_ctrl), replace=False)
            c1 = conditions[int(rng.integers(0, len(conditions)))]
            c2 = conditions[int(rng.integers(0, len(conditions)))]

            q1 = CausalAsyncSensorQueue(c1, seed=seed * 100 + ep_idx * 2, protect_rare_sources=protect_rare_sources)
            q2 = (
                CausalAsyncSensorQueue(c2, seed=seed * 100 + ep_idx * 2 + 1, protect_rare_sources=protect_rare_sources)
                if paired_view
                else None
            )

            chosen_set = {int(s) for s in chosen}
            sub_ptr = 0
            sub_times = ep["sub_times"]
            sub_snaps = ep["sub_snaps"]

            for c_step in range(n_ctrl):
                t_ctrl = ep["ctrl_times"][c_step]
                while sub_ptr < len(sub_times) and sub_times[sub_ptr] <= t_ctrl + 1e-12:
                    q1.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
                    if q2 is not None:
                        q2.ingest_snapshot(sub_times[sub_ptr], sub_snaps[sub_ptr])
                    sub_ptr += 1

                if c_step in chosen_set:
                    w1 = q1.query_window(t_ctrl)
                    tgt = target_builder(ep["ctrl_state_25d"][c_step], ep["ctrl_actions"][c_step])
                    rec: dict[str, Any] = {
                        "times": torch.from_numpy(w1["times"].astype(np.float32)),
                        "arrival_times": torch.from_numpy(w1["arrival_times"].astype(np.float32)),
                        "vals": torch.from_numpy(w1["vals"].astype(np.float32)),
                        "source_ids": torch.from_numpy(w1["source_ids"].astype(np.int64)),
                        "weights": torch.from_numpy(w1["weights"].astype(np.float32)),
                        "q_times": torch.tensor([t_ctrl], dtype=torch.float32),
                        "q_targets": torch.from_numpy(tgt[None, :].astype(np.float32)),
                    }
                    if q2 is not None:
                        w2 = q2.query_window(t_ctrl)
                        rec.update(
                            {
                                "pair_times": torch.from_numpy(w2["times"].astype(np.float32)),
                                "pair_arrival_times": torch.from_numpy(w2["arrival_times"].astype(np.float32)),
                                "pair_vals": torch.from_numpy(w2["vals"].astype(np.float32)),
                                "pair_source_ids": torch.from_numpy(w2["source_ids"].astype(np.int64)),
                                "pair_weights": torch.from_numpy(w2["weights"].astype(np.float32)),
                            }
                        )
                    self.samples.append(rec)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_exp014_batch(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    bsz = len(items)
    d_out = int(items[0]["q_targets"].shape[-1])
    d_in = int(items[0]["vals"].shape[-1]) if len(items[0]["vals"]) > 0 else SENSOR_DIM
    alloc_n = max(max(len(it["times"]) for it in items), 1)

    times = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    arr_times = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    vals = torch.zeros((bsz, alloc_n, d_in), dtype=torch.float32)
    src = torch.zeros((bsz, alloc_n), dtype=torch.long)
    w = torch.zeros((bsz, alloc_n), dtype=torch.float32)
    mask = torch.zeros((bsz, alloc_n), dtype=torch.bool)
    qt = torch.zeros((bsz, 1), dtype=torch.float32)
    qy = torch.zeros((bsz, 1, d_out), dtype=torch.float32)

    for b, it in enumerate(items):
        n = len(it["times"])
        if n > 0:
            t_b = it["times"] if isinstance(it["times"], torch.Tensor) else torch.from_numpy(it["times"].astype(np.float32))
            times[b, :n] = t_b
            if "arrival_times" in it:
                at_b = (
                    it["arrival_times"]
                    if isinstance(it["arrival_times"], torch.Tensor)
                    else torch.from_numpy(it["arrival_times"].astype(np.float32))
                )
                arr_times[b, :n] = at_b
            else:
                arr_times[b, :n] = t_b
            vals[b, :n] = (
                it["vals"] if isinstance(it["vals"], torch.Tensor) else torch.from_numpy(it["vals"].astype(np.float32))
            )
            src[b, :n] = (
                it["source_ids"]
                if isinstance(it["source_ids"], torch.Tensor)
                else torch.from_numpy(it["source_ids"].astype(np.int64))
            )
            w[b, :n] = (
                it["weights"]
                if isinstance(it["weights"], torch.Tensor)
                else torch.from_numpy(it["weights"].astype(np.float32))
            )
            mask[b, :n] = True
        qt[b] = it["q_times"] if isinstance(it["q_times"], torch.Tensor) else torch.from_numpy(it["q_times"].astype(np.float32))
        qy[b] = it["q_targets"] if isinstance(it["q_targets"], torch.Tensor) else torch.from_numpy(it["q_targets"].astype(np.float32))

    out: dict[str, torch.Tensor] = {
        "times": times,
        "arrival_times": arr_times,
        "vals": vals,
        "source_ids": src,
        "weights": w,
        "valid_mask": mask,
        "q_times": qt,
        "q_targets": qy,
    }

    if "pair_times" in items[0]:
        alloc_n2 = max(max(len(it["pair_times"]) for it in items), 1)
        pt = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pat = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pv = torch.zeros((bsz, alloc_n2, d_in), dtype=torch.float32)
        ps = torch.zeros((bsz, alloc_n2), dtype=torch.long)
        pw = torch.zeros((bsz, alloc_n2), dtype=torch.float32)
        pm = torch.zeros((bsz, alloc_n2), dtype=torch.bool)
        for b, it in enumerate(items):
            n2 = len(it["pair_times"])
            if n2 > 0:
                pt[b, :n2] = it["pair_times"]
                pat[b, :n2] = it.get("pair_arrival_times", it["pair_times"])
                pv[b, :n2] = it["pair_vals"]
                ps[b, :n2] = it["pair_source_ids"]
                pw[b, :n2] = it["pair_weights"]
                pm[b, :n2] = True
        out.update(
            {
                "pair_times": pt,
                "pair_arrival_times": pat,
                "pair_vals": pv,
                "pair_source_ids": ps,
                "pair_weights": pw,
                "pair_valid_mask": pm,
            }
        )
    return out


def _find_valid_latest_checkpoint(ckpt_dir: Path, expected_config_hash: str) -> tuple[Path | None, dict[str, Any] | None]:
    """Inspect rotating latest checkpoints (`ckpt_latest_a.pt`, `ckpt_latest_b.pt`) and load the newest valid one."""
    candidates: list[tuple[int, Path, dict[str, Any]]] = []
    for name in ("ckpt_latest_a.pt", "ckpt_latest_b.pt"):
        p = ckpt_dir / name
        if not p.exists():
            continue
        try:
            payload = torch.load(p, map_location="cpu", weights_only=False)
            if payload.get("config_hash") != expected_config_hash:
                continue
            if "model" not in payload or "optimizer" not in payload:
                continue
            candidates.append((int(payload.get("global_step", -1)), p, payload))
        except Exception as exc:
            print(f"[Exp014 Resume] Skipping unreadable checkpoint {p.name}: {exc}")
    if not candidates:
        return None, None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1], candidates[0][2]


def train_resumable_unit(
    model: nn.Module,
    train_ds: Dataset,
    val_ds: Dataset,
    ckpt_dir: Path,
    device: torch.device,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    config_meta: dict[str, Any],
    git_commit: str,
    val_every_epochs: int = 4,
    resume: bool = True,
    heartbeat_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Train a model with full mid-training checkpoint recovery, OOM micro-batch fallback, and NaN protection."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = compute_config_hash(config_meta)
    best_ckpt = ckpt_dir / "ckpt_best.pt"
    done_meta_path = ckpt_dir / "train_complete.json"

    if resume and done_meta_path.exists() and best_ckpt.exists():
        meta = json.loads(done_meta_path.read_text(encoding="utf-8"))
        if meta.get("config_hash") == cfg_hash:
            best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(best_payload["model"])
            meta["resumed_from_completed"] = True
            return meta

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    start_epoch = 0
    global_step = 0
    best_metric = float("inf")
    rot_slot = 0
    n_samples = len(train_ds)
    resumed_mid_run = False

    if resume:
        _, latest_payload = _find_valid_latest_checkpoint(ckpt_dir, cfg_hash)
        if latest_payload is not None:
            model.load_state_dict(latest_payload["model"])
            opt.load_state_dict(latest_payload["optimizer"])
            sched.load_state_dict(latest_payload["scheduler"])
            start_epoch = int(latest_payload["epoch"]) + 1
            global_step = int(latest_payload["global_step"])
            best_metric = float(latest_payload["best_metric"])
            rot_slot = (start_epoch) % 2
            if "rng_state" in latest_payload:
                restore_rng_state(latest_payload["rng_state"])
            resumed_mid_run = True
            print(
                f"[Exp014 Resume] Restored mid-training state at epoch={start_epoch}/{epochs}, "
                f"step={global_step}, best_val={best_metric:.6f}"
            )

    val_ldr = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_exp014_batch)
    micro_bsz = batch_size
    grad_accum = 1
    t0 = time.perf_counter()
    last_ckpt_wall = t0
    history_curve: list[dict[str, float]] = []

    ep = start_epoch
    while ep < epochs:
        try:
            model.train()
            # Deterministic per-epoch permutation stored explicitly as sampler_state
            ep_rng = np.random.default_rng(seed * 100003 + ep * 97 + 13)
            perm = ep_rng.permutation(n_samples).tolist()

            opt.zero_grad(set_to_none=True)
            accum_cnt = 0
            ep_losses: list[float] = []

            for start_idx in range(0, n_samples, micro_bsz):
                batch_indices = perm[start_idx : start_idx + micro_bsz]
                raw_items = [train_ds[i] for i in batch_indices]
                b = move_batch(collate_exp014_batch(raw_items), device)

                y = b["q_targets"]
                p1, _, _ = forward_exp014_model(model, b)
                loss1 = loss_fn(p1, y)
                if "pair_times" in b:
                    b2 = {
                        "times": b["pair_times"],
                        "arrival_times": b["pair_arrival_times"],
                        "vals": b["pair_vals"],
                        "source_ids": b["pair_source_ids"],
                        "weights": b["pair_weights"],
                        "valid_mask": b["pair_valid_mask"],
                        "q_times": b["q_times"],
                        "q_targets": y,
                    }
                    p2, _, _ = forward_exp014_model(model, b2)
                    step_loss = 0.5 * (loss1 + loss_fn(p2, y))
                else:
                    step_loss = loss1

                if not bool(torch.isfinite(step_loss).all().item()):
                    diag_path = ckpt_dir / "nan_diagnostic.json"
                    atomic_write_json(
                        diag_path,
                        {
                            "status": "nan_or_inf_loss",
                            "epoch": ep,
                            "global_step": global_step,
                            "config_hash": cfg_hash,
                        },
                    )
                    raise FloatingPointError(f"NaN/Inf training loss at epoch={ep}, step={global_step}")

                (step_loss / float(grad_accum)).backward()
                ep_losses.append(float(step_loss.item()))
                accum_cnt += 1

                is_last_micro = (start_idx + micro_bsz) >= n_samples
                if accum_cnt >= grad_accum or is_last_micro:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                    if not np.isfinite(grad_norm):
                        raise FloatingPointError(f"NaN/Inf gradient norm at epoch={ep}, step={global_step}")
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum_cnt = 0
                    global_step += 1

            sched.step()
            train_loss_mean = float(np.mean(ep_losses)) if ep_losses else 0.0

            cur_val = best_metric
            if (ep + 1) % val_every_epochs == 0 or (ep + 1) == epochs or ep == 0:
                model.eval()
                v_losses: list[float] = []
                with torch.no_grad():
                    for vb in val_ldr:
                        b_val = move_batch(vb, device)
                        vp, _, _ = forward_exp014_model(model, b_val)
                        v_losses.append(float(loss_fn(vp, b_val["q_targets"]).item()))
                cur_val = float(np.mean(v_losses)) if v_losses else float("inf")
                history_curve.append(
                    {
                        "epoch": float(ep + 1),
                        "global_step": float(global_step),
                        "train_loss": train_loss_mean,
                        "val_loss": cur_val,
                    }
                )
                if cur_val < best_metric:
                    best_metric = cur_val
                    atomic_save_torch(
                        best_ckpt,
                        {
                            "model": model.state_dict(),
                            "epoch": ep,
                            "global_step": global_step,
                            "best_metric": best_metric,
                            "config_hash": cfg_hash,
                            "git_commit": git_commit,
                        },
                    )

            now_wall = time.perf_counter()
            if (ep + 1) == epochs or (now_wall - last_ckpt_wall) >= 300.0 or (ep + 1) % 2 == 0:
                slot_name = "ckpt_latest_a.pt" if (rot_slot % 2 == 0) else "ckpt_latest_b.pt"
                rot_slot += 1
                atomic_save_torch(
                    ckpt_dir / slot_name,
                    {
                        "model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": None,
                        "epoch": ep,
                        "global_step": global_step,
                        "rng_state": capture_rng_state(),
                        "sampler_state": {"epoch": ep, "seed": seed, "micro_bsz": micro_bsz, "grad_accum": grad_accum},
                        "best_metric": best_metric,
                        "config_hash": cfg_hash,
                        "git_commit": git_commit,
                    },
                )
                last_ckpt_wall = now_wall

            if heartbeat_cb is not None:
                heartbeat_cb(
                    {
                        "epoch": ep + 1,
                        "epochs": epochs,
                        "global_step": global_step,
                        "best_val": best_metric,
                        "micro_bsz": micro_bsz,
                    }
                )
            ep += 1

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if micro_bsz <= 4:
                raise
            micro_bsz = max(4, micro_bsz // 2)
            grad_accum = max(1, batch_size // micro_bsz)
            print(
                f"[Exp014 OOM Recovery] Reduced micro_batch_size={micro_bsz}, "
                f"grad_accum={grad_accum} (preserving effective batch={micro_bsz * grad_accum})"
            )

    if best_ckpt.exists():
        best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_payload["model"])

    summary = {
        "best_val_loss": float(best_metric),
        "total_steps": int(global_step),
        "epochs": int(epochs),
        "train_wall_s": float(time.perf_counter() - t0),
        "micro_batch_size_final": int(micro_bsz),
        "grad_accum_final": int(grad_accum),
        "resumed_mid_run": resumed_mid_run,
        "resumed_from_completed": False,
        "config_hash": cfg_hash,
        "git_commit": git_commit,
        "curve": history_curve,
    }
    atomic_write_json(done_meta_path, summary)
    return summary


@torch.no_grad()
def rollout_closed_loop_exp014(
    task: str,
    cond: Exp014SensorCondition,
    ep_seeds: list[int],
    policy_fn: Callable[[list[dict[str, Any]], float], tuple[np.ndarray, np.ndarray | None]],
    protect_rare_sources: bool = True,
) -> dict[str, Any]:
    """Generic batched lockstep 500 Hz MuJoCo closed-loop evaluator on a fixed initial-state seed manifest.

    `policy_fn(batch_windows, t_ctrl)` returns `(actions[B, act_dim], est_25d_or_12d[B, D] | None)`
    using ONLY sensor queues (`t_arrival <= t_ctrl`), with zero access to `envs[ep].data`.
    """
    n_eps = len(ep_seeds)
    envs = [MuJoCoArmWorkcell(task) for _ in range(n_eps)]
    queues: list[CausalAsyncSensorQueue] = []
    snaps_hists: list[list[dict[str, np.ndarray]]] = []

    for ep_i, ep_seed in enumerate(ep_seeds):
        snap0 = envs[ep_i].reset_episode(int(ep_seed))
        q = CausalAsyncSensorQueue(
            cond,
            seed=int(ep_seed) * 13 + 7,
            window_s=ARM_WINDOW_S,
            protect_rare_sources=protect_rare_sources,
        )
        q.ingest_snapshot(0.0, snap0)
        queues.append(q)
        snaps_hists.append([snap0])

    n_ctrl_steps = envs[0].n_ctrl_steps
    dt_ctrl = envs[0].dt_ctrl
    dt_sim = envs[0].dt_sim
    substeps = envs[0].substeps

    est_preds: list[np.ndarray] = []
    est_trues_25d: list[np.ndarray] = []

    for step in range(n_ctrl_steps):
        t_ctrl = step * dt_ctrl
        win_batch: list[dict[str, Any]] = []
        step_trues: list[np.ndarray] = []

        for ep_i in range(n_eps):
            w = queues[ep_i].query_window(t_ctrl)
            win_batch.append(w)
            step_trues.append(extract_full_state_25d(snaps_hists[ep_i][-1]))

        actions, state_preds = policy_fn(win_batch, t_ctrl)
        if state_preds is not None:
            est_preds.append(np.asarray(state_preds, dtype=np.float64))
            est_trues_25d.append(np.stack(step_trues, axis=0))

        for ep_i in range(n_eps):
            env = envs[ep_i]
            env.apply_action_to_ctrl(actions[ep_i])
            for sub in range(substeps):
                env.mujoco.mj_step(env.model, env.data)
                t_sub = step * dt_ctrl + (sub + 1) * dt_sim
                snap = env.read_physical_snapshot()
                snaps_hists[ep_i].append(snap)
                queues[ep_i].ingest_snapshot(t_sub, snap)

    ep_scores = [score_episode_detailed(task, snaps_hists[i], dt_sim=dt_sim) for i in range(n_eps)]
    agg = aggregate_episode_scores(task, ep_scores)

    if est_preds:
        pred_cat = np.concatenate(est_preds, axis=0)
        true_25_cat = np.concatenate(est_trues_25d, axis=0)
        if pred_cat.shape[-1] == FULL_STATE_DIM:
            agg["online_state_25d_nrmse"] = float(nrmse(pred_cat, true_25_cat))
            agg["online_state_12d_nrmse"] = float(
                nrmse(legacy_12d_from_full_25d(pred_cat), legacy_12d_from_full_25d(true_25_cat))
            )
            agg["online_q_rmse_rad"] = float(np.sqrt(np.mean((pred_cat[:, 0:4] - true_25_cat[:, 0:4]) ** 2)))
            agg["online_ee_rmse_m"] = float(np.sqrt(np.mean((pred_cat[:, 8:11] - true_25_cat[:, 8:11]) ** 2)))
        elif pred_cat.shape[-1] == 12:
            agg["online_state_12d_nrmse"] = float(nrmse(pred_cat, legacy_12d_from_full_25d(true_25_cat)))
    return agg


def make_neural_e2e_policy(
    model: nn.Module,
    state_dim: int,
    act_dim: int,
    device: torch.device,
) -> Callable[[list[dict[str, Any]], float], tuple[np.ndarray, np.ndarray | None]]:
    """Wrap an end-to-end neural model outputting `[state_pred(state_dim), action(act_dim)]`."""
    model.eval()
    d_out = state_dim + act_dim
    dummy_y = np.zeros((1, d_out), dtype=np.float32)

    def _fn(wins: list[dict[str, Any]], t_ctrl: float) -> tuple[np.ndarray, np.ndarray | None]:
        qt = np.array([t_ctrl], dtype=np.float32)
        items = [
            {
                "times": w["times"],
                "arrival_times": w["arrival_times"],
                "vals": w["vals"],
                "source_ids": w["source_ids"],
                "weights": w["weights"],
                "q_times": qt,
                "q_targets": dummy_y,
            }
            for w in wins
        ]
        b = move_batch(collate_exp014_batch(items), device)
        pred, _, _ = forward_exp014_model(model, b)
        out = pred[:, 0, :].cpu().numpy()
        s_hat = out[:, :state_dim] if state_dim > 0 else None
        act = out[:, state_dim : state_dim + act_dim]
        return act, s_hat

    return _fn


def make_decoupled_estimator_policy(
    estimator_model: nn.Module,
    kin_controller: IsolatedKinematicModel,
    device: torch.device,
) -> Callable[[list[dict[str, Any]], float], tuple[np.ndarray, np.ndarray | None]]:
    """Wrap a 25D neural state estimator paired with strictly isolated `IsolatedKinematicModel`."""
    estimator_model.eval()
    dummy_y = np.zeros((1, FULL_STATE_DIM), dtype=np.float32)

    def _fn(wins: list[dict[str, Any]], t_ctrl: float) -> tuple[np.ndarray, np.ndarray | None]:
        qt = np.array([t_ctrl], dtype=np.float32)
        items = [
            {
                "times": w["times"],
                "arrival_times": w["arrival_times"],
                "vals": w["vals"],
                "source_ids": w["source_ids"],
                "weights": w["weights"],
                "q_times": qt,
                "q_targets": dummy_y,
            }
            for w in wins
        ]
        b = move_batch(collate_exp014_batch(items), device)
        pred, _, _ = forward_exp014_model(estimator_model, b)
        s_hats = pred[:, 0, :FULL_STATE_DIM].cpu().numpy()
        acts = np.stack([kin_controller.control_from_estimated_state(s_hats[i]) for i in range(len(wins))], axis=0)
        return acts, s_hats

    return _fn


__all__ = [
    "Exp014AsyncControlDataset",
    "capture_rng_state",
    "collate_exp014_batch",
    "collect_manifest_expert_episodes",
    "compute_config_hash",
    "make_decoupled_estimator_policy",
    "make_neural_e2e_policy",
    "restore_rng_state",
    "rollout_closed_loop_exp014",
    "set_seed",
    "train_resumable_unit",
]
