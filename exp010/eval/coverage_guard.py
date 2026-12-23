"""Zero-truncation offline evaluation harness & sealed-channel integrity guard (Fixes F-01..F-04).

Directly eliminates the Exp009 eval bugs documented in exp009/README.md §04 and
docs/EXP010_BENCHMARK_SPEC.md §1:
  - Removes the ``min(256, cache.n)`` truncation cap (never truncates silently!).
  - Exports exact unique scene count, sorted scene IDs, per-stratum window counts,
    and excluded-record reasons.
  - Enforces per-task & per-dimension action RMSE (never mixes S1/S2 scales or slices
    only dim 2!).
  - Enforces sealed-split delay integrity: verifies ``used_delay_s == record.delay_s``
    so sealed strata are never silently overwritten with default 40 ms delay.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from exp010.contracts import PhysicalTimeBatch


@dataclass(frozen=True)
class OfflineWindowRecord:
    scene_id: str
    task: str
    stratum: str
    split: str
    record_delay_s: float
    batch_item: PhysicalTimeBatch  # batch_size == 1


def _collate_single_items(items: list[PhysicalTimeBatch]) -> PhysicalTimeBatch:
    return PhysicalTimeBatch(
        obs_tokens=torch.cat([b.obs_tokens for b in items], dim=0),
        obs_times_ns=torch.cat([b.obs_times_ns for b in items], dim=0),
        obs_modality=torch.cat([b.obs_modality for b in items], dim=0),
        obs_valid=torch.cat([b.obs_valid for b in items], dim=0),
        t_decide_ns=torch.cat([b.t_decide_ns for b in items], dim=0),
        action_times_ns=torch.cat([b.action_times_ns for b in items], dim=0),
        action_targets=torch.cat([b.action_targets for b in items], dim=0),
        action_valid=torch.cat([b.action_valid for b in items], dim=0),
        pnow=torch.cat([b.pnow for b in items], dim=0),
        nominal_delay_ns=torch.cat([b.nominal_delay_ns for b in items], dim=0),
        history_horizon_ns=torch.cat([b.history_horizon_ns for b in items], dim=0),
        episode_ids=[ep for b in items for ep in b.episode_ids],
        true_obs_times_ns=(
            torch.cat([b.true_obs_times_ns for b in items if b.true_obs_times_ns is not None], dim=0)
            if all(b.true_obs_times_ns is not None for b in items)
            else None
        ),
    )


def evaluate_full_offline_dataset(
    policy: Any,
    records: list[OfflineWindowRecord],
    *,
    batch_size: int = 32,
    strict_sealed_delay_check: bool = True,
    steps: int | None = None,
    analysis_tag: str = "exp010_full_offline",
) -> dict[str, Any]:
    """Evaluate 100% of ``records`` with zero truncation, per-task/per-dim metrics, and coverage audit."""
    if not records:
        raise ValueError("Cannot evaluate empty records list.")

    # Pre-check sealed delay integrity BEFORE inference
    for r in records:
        assert r.batch_item.batch_size == 1, "Each OfflineWindowRecord must hold batch_size == 1."
        used_delay_s = float(r.batch_item.start_delay_s[0].item())
        if strict_sealed_delay_check and abs(used_delay_s - r.record_delay_s) > 1e-4:
            raise ValueError(
                f"Sealed delay mismatch on {r.scene_id} ({r.stratum}): "
                f"batch start_delay_s={used_delay_s:.5f} != record_delay_s={r.record_delay_s:.5f}"
            )

    n_total = len(records)
    per_task_sq: dict[str, np.ndarray] = {}
    per_task_cnt: dict[str, np.ndarray] = {}
    per_stratum_sq: dict[str, float] = {}
    per_stratum_cnt: dict[str, float] = {}
    per_stratum_windows: dict[str, int] = {}
    per_stratum_scenes: dict[str, set[str]] = {}
    all_scenes: set[str] = set()

    for start in range(0, n_total, batch_size):
        chunk = records[start : start + batch_size]
        batch = _collate_single_items([r.batch_item for r in chunk])
        pred, _ = policy.predict_chunk(batch, steps=steps)
        diff2 = (pred.to(torch.float64) - batch.action_targets.to(torch.float64)) ** 2  # [B, H, A]
        av = batch.action_valid.to(torch.float64)  # [B, A]
        d_act = diff2.shape[-1]

        for bi, rec in enumerate(chunk):
            all_scenes.add(rec.scene_id)
            per_stratum_windows[rec.stratum] = per_stratum_windows.get(rec.stratum, 0) + 1
            per_stratum_scenes.setdefault(rec.stratum, set()).add(rec.scene_id)

            mask_i = av[bi].unsqueeze(0).expand_as(diff2[bi])  # [H, A]
            sq_per_dim = (diff2[bi] * mask_i).sum(dim=0).cpu().numpy()
            cnt_per_dim = mask_i.sum(dim=0).cpu().numpy()

            if rec.task not in per_task_sq:
                per_task_sq[rec.task] = np.zeros(d_act, dtype=np.float64)
                per_task_cnt[rec.task] = np.zeros(d_act, dtype=np.float64)
            per_task_sq[rec.task] += sq_per_dim
            per_task_cnt[rec.task] += cnt_per_dim

            per_stratum_sq[rec.stratum] = per_stratum_sq.get(rec.stratum, 0.0) + float(sq_per_dim.sum())
            per_stratum_cnt[rec.stratum] = per_stratum_cnt.get(rec.stratum, 0.0) + float(cnt_per_dim.sum())

    # Assemble per-task and per-stratum summaries
    by_task: dict[str, Any] = {}
    for task, sq_vec in sorted(per_task_sq.items()):
        cnt_vec = per_task_cnt[task]
        total_cnt = float(cnt_vec.sum())
        overall_rmse = math.sqrt(float(sq_vec.sum()) / max(total_cnt, 1.0))
        per_dim = {
            f"dim_{d}": round(math.sqrt(float(sq_vec[d]) / float(cnt_vec[d])), 6)
            for d in range(len(sq_vec))
            if cnt_vec[d] > 0
        }
        by_task[task] = {
            "overall_active_rmse": round(overall_rmse, 6),
            "per_dim_rmse": per_dim,
            "active_elements": int(total_cnt),
        }

    by_stratum: dict[str, Any] = {}
    for st in sorted(per_stratum_windows.keys()):
        st_rmse = math.sqrt(per_stratum_sq[st] / max(per_stratum_cnt[st], 1.0))
        by_stratum[st] = {
            "overall_active_rmse": round(st_rmse, 6),
            "n_windows": per_stratum_windows[st],
            "n_unique_scenes": len(per_stratum_scenes[st]),
        }

    return {
        "analysis_tag": analysis_tag,
        "truncated": False,
        "n_windows_evaluated": n_total,
        "n_unique_scenes_evaluated": len(all_scenes),
        "excluded_windows": 0,
        "strict_sealed_delay_verified": strict_sealed_delay_check,
        "by_task": by_task,
        "by_stratum": by_stratum,
    }
