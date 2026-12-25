"""Unified evaluation, causal baseline estimators, and dataset/token/throughput accounting for Data001 v1."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from data001.event_queue import AsyncEventQueue
from data001.schema import AsyncEventStream, GroundTruthTrajectory


def nrmse_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    rmse = float(np.sqrt(np.mean((pred - target) ** 2)))
    return rmse / (float(np.std(target)) + eps)


def latest_arrived_zoh_estimator(
    visible_stream: AsyncEventStream,
    t_queries: np.ndarray,
    obs_indices_by_source: dict[int, tuple[int, ...]],
    state_dim: int = 4,
) -> np.ndarray:
    """Permutation-invariant causal Zero-Order Hold (ZOH) using latest captured among arrived events.

    Uses only events already filtered by `AsyncEventQueue.query(t_now)` (`t_arrival <= t_now`),
    picking per state dimension the arrived event with maximum `t_capture` (offline-consistent ZOH).
    """
    q_len = len(t_queries)
    est = np.zeros(state_dim, dtype=np.float64)
    best_t = np.full(state_dim, -1e18, dtype=np.float64)

    for k in range(visible_stream.num_events):
        if not visible_stream.valid_mask[k]:
            continue
        src = int(visible_stream.source_id[k])
        tc = float(visible_stream.t_capture[k])
        for d in obs_indices_by_source.get(src, ()):
            if tc >= best_t[d]:
                best_t[d] = tc
                est[d] = float(visible_stream.value[k, d])

    return np.tile(est[None, :], (q_len, 1))


def streaming_arrival_last_zoh_estimator(
    visible_stream: AsyncEventStream,
    t_queries: np.ndarray,
    obs_indices_by_source: dict[int, tuple[int, ...]],
    state_dim: int = 4,
) -> np.ndarray:
    """Order-sensitive naive streaming ZOH: overwrites state in whatever order events arrive!

    Demonstrates pure arrival-order sensitivity when out-of-order events overwrite newer readings
    with stale late-arriving packets.
    """
    q_len = len(t_queries)
    est = np.zeros(state_dim, dtype=np.float64)

    for k in range(visible_stream.num_events):
        if not visible_stream.valid_mask[k]:
            continue
        src = int(visible_stream.source_id[k])
        for d in obs_indices_by_source.get(src, ()):
            est[d] = float(visible_stream.value[k, d])

    return np.tile(est[None, :], (q_len, 1))


def evaluate_paired_replay(
    queues: list[AsyncEventQueue],
    truths_by_id: dict[str, GroundTruthTrajectory],
    t_now: float,
    pred_horizons_s: tuple[float, ...],
    estimator_fn: Callable[[AsyncEventStream, np.ndarray], np.ndarray],
) -> dict[str, Any]:
    """Unified evaluation comparing `arrival` vs `capture` ordering on the exact same visible event sets."""
    t_queries = t_now + np.asarray(pred_horizons_s, dtype=np.float64)
    preds_arr, preds_cap, targets = [], [], []
    event_set_matches = 0

    for q in queues:
        vis_arr = q.query(t_now, order="arrival")
        vis_cap = q.query(t_now, order="capture")

        # Strict causal & set-identity assertions during evaluation
        if vis_arr.num_events > 0:
            assert float(np.max(vis_arr.t_arrival)) <= t_now + 1e-12, "Future arrival leaked into query!"
        if np.array_equal(np.sort(vis_arr.event_id), np.sort(vis_cap.event_id)):
            event_set_matches += 1

        preds_arr.append(estimator_fn(vis_arr, t_queries))
        preds_cap.append(estimator_fn(vis_cap, t_queries))
        targets.append(truths_by_id[q.trajectory_id].evaluate_at(t_queries))

    p_arr = np.asarray(preds_arr, dtype=np.float64)  # [N, Q, D]
    p_cap = np.asarray(preds_cap, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)

    state_est_arr = nrmse_score(p_arr[:, 0, :], y[:, 0, :])
    state_est_cap = nrmse_score(p_cap[:, 0, :], y[:, 0, :])
    forecast_arr = nrmse_score(p_arr, y)
    forecast_cap = nrmse_score(p_cap, y)

    return {
        "n_evaluated_views": len(queues),
        "visible_event_set_exact_match_rate": float(event_set_matches / max(len(queues), 1)),
        "state_est_nrmse_arrival": state_est_arr,
        "state_est_nrmse_capture": state_est_cap,
        "state_est_pure_reorder_delta": float(state_est_arr - state_est_cap),
        "forecast_nrmse_arrival": forecast_arr,
        "forecast_nrmse_capture": forecast_cap,
        "forecast_pure_reorder_delta": float(forecast_arr - forecast_cap),
        "max_abs_pred_diff_arrival_vs_capture": float(np.max(np.abs(p_arr - p_cap))),
    }


def compute_dataset_accounting(
    streams: list[AsyncEventStream],
    planned_training_epochs: int,
    train_split_ids: set[str],
    traj_gen_wall_s: float,
    stream_gen_wall_s: float,
) -> dict[str, Any]:
    """Explicitly separate unique trajectories, valid observations, repeated views, cumulative tokens, & throughput."""
    unique_tids = {s.trajectory_id for s in streams}
    train_streams = [s for s in streams if s.trajectory_id in train_split_ids]
    unique_train_tids = {s.trajectory_id for s in train_streams}

    total_valid_obs = sum(s.num_valid_events for s in streams)
    train_valid_obs_per_epoch = sum(s.num_valid_events for s in train_streams)
    views_per_traj = float(len(streams) / max(len(unique_tids), 1))
    repeated_extra_views = len(streams) - len(unique_tids)
    cumulative_training_tokens = int(train_valid_obs_per_epoch * planned_training_epochs)

    total_wall = max(traj_gen_wall_s + stream_gen_wall_s, 1e-9)
    return {
        "unique_trajectories_total": len(unique_tids),
        "unique_trajectories_train": len(unique_train_tids),
        "total_derived_views": len(streams),
        "repeated_extra_views": repeated_extra_views,
        "mean_views_per_trajectory": views_per_traj,
        "total_valid_observations": int(total_valid_obs),
        "mean_valid_observations_per_view": float(total_valid_obs / max(len(streams), 1)),
        "train_valid_tokens_per_epoch": int(train_valid_obs_per_epoch),
        "planned_training_epochs": int(planned_training_epochs),
        "cumulative_training_tokens": cumulative_training_tokens,
        "throughput": {
            "traj_sim_wall_s": float(traj_gen_wall_s),
            "stream_sampling_wall_s": float(stream_gen_wall_s),
            "total_gen_wall_s": float(total_wall),
            "unique_trajectories_per_sec": float(len(unique_tids) / max(traj_gen_wall_s, 1e-9)),
            "derived_views_per_sec": float(len(streams) / max(stream_gen_wall_s, 1e-9)),
            "end_to_end_valid_events_per_sec": float(total_valid_obs / total_wall),
        },
    }
