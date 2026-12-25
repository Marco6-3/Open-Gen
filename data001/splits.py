"""Leak-free hierarchical split builder & manifest verifier for Data001 v1.

Splits strictly by `(system_family, param_group_id, trajectory_id)` BEFORE deriving any sampling
views or query windows, guaranteeing zero cross-split trajectory/window/view leakage while reserving:
  - `train`: seen system families + seen parameter groups + paired seen sampling views
  - `val_id`: disjoint trajectories from seen systems + seen parameter groups + seen sampling views
  - `test_unseen_params`: disjoint parameter combinations on seen system families
  - `test_unseen_system`: completely held-out system family (`rossler_4d`)
  - `test_unseen_sampling`: disjoint trajectories evaluated under unseen multi-rate / high-delay profile
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from data001 import DATA001_GENERATOR_VERSION
from data001.schema import SamplingProfileConfig, SourceChannelConfig


@dataclass(frozen=True)
class TrajectorySpec:
    trajectory_id: str
    split: str
    system_family: str
    param_group_id: str
    params: dict[str, float]
    traj_seed: int
    derived_view_profiles: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["derived_view_profiles"] = list(self.derived_view_profiles)
        return d


def build_default_sampling_profiles(t_horizon_s: float = 8.0) -> dict[str, SamplingProfileConfig]:
    """Two paired training/eval observation streams + one held-out unseen OOD sampling profile."""
    # Stream A: Balanced multi-rate asynchronous sensors (fast proprio 25Hz + mid force 10Hz, low latency)
    stream_a = SamplingProfileConfig(
        profile_id="stream_a_fast_proprio_lowlat",
        t_horizon_s=t_horizon_s,
        description="Paired stream A: 25Hz proprio (dims 0,1, 12ms delay) + 10Hz force/aux (dims 2,3, 45ms lognormal delay)",
        channels=(
            SourceChannelConfig(
                source_id=0,
                modality="proprio",
                obs_indices=(0, 1),
                rate_hz=25.0,
                sampling_mode="periodic_jitter",
                capture_jitter_s=0.002,
                delay_dist="lognormal",
                delay_mean_s=0.012,
                delay_std_s=0.004,
                drop_prob=0.02,
                clock_offset_s=0.0,
                clock_drift_ppm=5.0,
                device_ts_jitter_s=0.0005,
            ),
            SourceChannelConfig(
                source_id=1,
                modality="tactile_aux",
                obs_indices=(2, 3),
                rate_hz=10.0,
                sampling_mode="poisson",
                delay_dist="lognormal",
                delay_mean_s=0.045,
                delay_std_s=0.020,
                drop_prob=0.03,
                clock_offset_s=0.003,
                clock_drift_ppm=-12.0,
                device_ts_jitter_s=0.001,
            ),
        ),
    )

    # Stream B: Complementary irregular multi-rate stream on the SAME trajectory (40Hz noisy fast + 4Hz slow vision)
    stream_b = SamplingProfileConfig(
        profile_id="stream_b_bursty_async_ooo",
        t_horizon_s=t_horizon_s,
        description="Paired stream B: 40Hz dim-0/1 fast stream (15ms) + 4Hz slow vision dims 2/3 (180ms lognormal delay -> OOO)",
        channels=(
            SourceChannelConfig(
                source_id=0,
                modality="proprio",
                obs_indices=(0, 1),
                rate_hz=40.0,
                sampling_mode="poisson",
                delay_dist="lognormal",
                delay_mean_s=0.015,
                delay_std_s=0.005,
                drop_prob=0.05,
                clock_offset_s=-0.002,
                clock_drift_ppm=8.0,
                device_ts_jitter_s=0.0005,
            ),
            SourceChannelConfig(
                source_id=1,
                modality="vision_pose",
                obs_indices=(2, 3),
                rate_hz=4.0,
                sampling_mode="periodic_jitter",
                capture_jitter_s=0.008,
                delay_dist="lognormal",
                delay_mean_s=0.180,
                delay_std_s=0.075,
                drop_prob=0.05,
                clock_offset_s=0.008,
                clock_drift_ppm=-25.0,
                device_ts_jitter_s=0.002,
            ),
        ),
    )

    # Unseen sampling profile: held-out extreme rate imbalance + heavy packet drop + 320ms slow delay
    stream_unseen = SamplingProfileConfig(
        profile_id="stream_c_unseen_extreme_delay_drop",
        t_horizon_s=t_horizon_s,
        description="Held-out sampling condition: 60Hz proprio (25% drop) + 2.5Hz vision (320ms delay, 15% drop)",
        channels=(
            SourceChannelConfig(
                source_id=0,
                modality="proprio",
                obs_indices=(0, 1),
                rate_hz=60.0,
                sampling_mode="poisson",
                delay_dist="lognormal",
                delay_mean_s=0.020,
                delay_std_s=0.008,
                drop_prob=0.25,
                clock_offset_s=0.005,
                clock_drift_ppm=20.0,
                device_ts_jitter_s=0.001,
            ),
            SourceChannelConfig(
                source_id=1,
                modality="vision_pose",
                obs_indices=(2, 3),
                rate_hz=2.5,
                sampling_mode="periodic_jitter",
                capture_jitter_s=0.015,
                delay_dist="lognormal",
                delay_mean_s=0.320,
                delay_std_s=0.120,
                drop_prob=0.15,
                clock_offset_s=-0.012,
                clock_drift_ppm=-40.0,
                device_ts_jitter_s=0.003,
            ),
        ),
    )

    return {
        stream_a.profile_id: stream_a,
        stream_b.profile_id: stream_b,
        stream_unseen.profile_id: stream_unseen,
    }


def build_hierarchical_split_manifest(
    master_seed: int = 20261225,
    n_train_per_seen_family: int = 12,
    n_val_per_seen_family: int = 4,
    n_unseen_params_per_seen_family: int = 4,
    n_unseen_system: int = 6,
    n_unseen_sampling_per_seen_family: int = 4,
    t_horizon_s: float = 8.0,
    git_commit: str = "unknown",
) -> dict[str, Any]:
    """Build deterministic hierarchical split manifest with disjoint trajectories, OOD params, & unseen system."""
    rng = np.random.default_rng(master_seed)
    profiles = build_default_sampling_profiles(t_horizon_s=t_horizon_s)
    seen_views = ("stream_a_fast_proprio_lowlat", "stream_b_bursty_async_ooo")
    unseen_view = ("stream_c_unseen_extreme_delay_drop",)

    seen_families = ["coupled_osc_4d", "forced_duffing_4d", "lorenz63_4d"]
    unseen_family = "rossler_4d"

    specs: list[TrajectorySpec] = []
    tid_counter = 0

    def _next_tid(prefix: str) -> str:
        nonlocal tid_counter
        tid_counter += 1
        return f"{prefix}_{tid_counter:05d}"

    def _sample_seen_params(fam: str, group_idx: int) -> tuple[str, dict[str, float]]:
        pg_id = f"{fam}__id_pg{group_idx:02d}"
        if fam == "coupled_osc_4d":
            return pg_id, {"omega_scale": round(0.85 + 0.10 * (group_idx % 4), 3), "coupling": 0.35, "damping": 0.12}
        if fam == "forced_duffing_4d":
            return pg_id, {"omega0": round(0.9 + 0.25 * (group_idx % 4), 3), "zeta": 0.18, "beta": 0.35, "amp": 0.9}
        return pg_id, {"sigma": 10.0, "rho": round(26.0 + 1.5 * (group_idx % 4), 3), "beta": round(8.0 / 3.0, 4)}

    def _sample_unseen_params(fam: str, group_idx: int) -> tuple[str, dict[str, float]]:
        pg_id = f"{fam}__ood_pg{group_idx:02d}"
        if fam == "coupled_osc_4d":
            return pg_id, {"omega_scale": round(1.65 + 0.20 * (group_idx % 3), 3), "coupling": 0.70, "damping": 0.06}
        if fam == "forced_duffing_4d":
            return pg_id, {"omega0": round(2.6 + 0.30 * (group_idx % 3), 3), "zeta": 0.08, "beta": 0.55, "amp": 1.3}
        return pg_id, {"sigma": 14.0, "rho": round(35.0 + 2.0 * (group_idx % 3), 3), "beta": 3.2}

    for fam in seen_families:
        for i in range(n_train_per_seen_family):
            pg_id, p = _sample_seen_params(fam, i % 4)
            specs.append(
                TrajectorySpec(
                    trajectory_id=_next_tid("traj_tr"),
                    split="train",
                    system_family=fam,
                    param_group_id=pg_id,
                    params=p,
                    traj_seed=int(rng.integers(10_000, 10_000_000)),
                    derived_view_profiles=seen_views,
                )
            )
        for i in range(n_val_per_seen_family):
            pg_id, p = _sample_seen_params(fam, i % 4)
            specs.append(
                TrajectorySpec(
                    trajectory_id=_next_tid("traj_va"),
                    split="val_id",
                    system_family=fam,
                    param_group_id=pg_id,
                    params=p,
                    traj_seed=int(rng.integers(10_000, 10_000_000)),
                    derived_view_profiles=seen_views,
                )
            )
        for i in range(n_unseen_params_per_seen_family):
            pg_id, p = _sample_unseen_params(fam, i % 3)
            specs.append(
                TrajectorySpec(
                    trajectory_id=_next_tid("traj_oodp"),
                    split="test_unseen_params",
                    system_family=fam,
                    param_group_id=pg_id,
                    params=p,
                    traj_seed=int(rng.integers(10_000, 10_000_000)),
                    derived_view_profiles=seen_views,
                )
            )
        for i in range(n_unseen_sampling_per_seen_family):
            pg_id, p = _sample_seen_params(fam, i % 4)
            specs.append(
                TrajectorySpec(
                    trajectory_id=_next_tid("traj_oods"),
                    split="test_unseen_sampling",
                    system_family=fam,
                    param_group_id=pg_id,
                    params=p,
                    traj_seed=int(rng.integers(10_000, 10_000_000)),
                    derived_view_profiles=unseen_view,
                )
            )

    for i in range(n_unseen_system):
        pg_id = f"{unseen_family}__ood_sys_pg{i % 2:02d}"
        p = {"a": 0.2, "b": 0.2, "c": 5.7 if (i % 2 == 0) else 6.1}
        specs.append(
            TrajectorySpec(
                trajectory_id=_next_tid("traj_oodsys"),
                split="test_unseen_system",
                system_family=unseen_family,
                param_group_id=pg_id,
                params=p,
                traj_seed=int(rng.integers(10_000, 10_000_000)),
                derived_view_profiles=seen_views,
            )
        )

    return {
        "generator_version": DATA001_GENERATOR_VERSION,
        "git_commit": git_commit,
        "master_seed": master_seed,
        "t_horizon_s": t_horizon_s,
        "sampling_profiles": {k: v.to_dict() for k, v in profiles.items()},
        "trajectories": [s.to_dict() for s in specs],
    }


def verify_no_split_leakage(manifest: dict[str, Any]) -> dict[str, Any]:
    """Audit manifest to verify zero trajectory, parameter-group, system-family, or sampling leakage."""
    trajs = manifest["trajectories"]
    tids_by_split: dict[str, set[str]] = {}
    fams_by_split: dict[str, set[str]] = {}
    pgs_by_split: dict[str, set[str]] = {}
    profs_by_split: dict[str, set[str]] = {}

    for t in trajs:
        sp = t["split"]
        tid = t["trajectory_id"]
        if any(tid in s_set for other_sp, s_set in tids_by_split.items() if other_sp != sp):
            raise AssertionError(f"Cross-split trajectory_id leakage detected for {tid}!")
        if tid in tids_by_split.get(sp, set()):
            raise AssertionError(f"Duplicate trajectory_id within split {sp}: {tid}!")
        tids_by_split.setdefault(sp, set()).add(tid)
        fams_by_split.setdefault(sp, set()).add(t["system_family"])
        pgs_by_split.setdefault(sp, set()).add(t["param_group_id"])
        for pf in t["derived_view_profiles"]:
            profs_by_split.setdefault(sp, set()).add(pf)

    seen_fams = fams_by_split.get("train", set()) | fams_by_split.get("val_id", set())
    seen_pgs = pgs_by_split.get("train", set()) | pgs_by_split.get("val_id", set())
    seen_profs = profs_by_split.get("train", set()) | profs_by_split.get("val_id", set())

    unseen_sys_overlap = seen_fams & fams_by_split.get("test_unseen_system", set())
    if unseen_sys_overlap:
        raise AssertionError(f"Unseen system family leaked into train/val: {unseen_sys_overlap}")

    unseen_pg_overlap = seen_pgs & pgs_by_split.get("test_unseen_params", set())
    if unseen_pg_overlap:
        raise AssertionError(f"Unseen parameter group leaked into train/val: {unseen_pg_overlap}")

    unseen_prof_overlap = seen_profs & profs_by_split.get("test_unseen_sampling", set())
    if unseen_prof_overlap:
        raise AssertionError(f"Unseen sampling profile leaked into train/val: {unseen_prof_overlap}")

    return {
        "leak_check_passed": True,
        "counts_by_split": {sp: len(s) for sp, s in tids_by_split.items()},
        "seen_families": sorted(seen_fams),
        "unseen_system_families": sorted(fams_by_split.get("test_unseen_system", set())),
        "unseen_sampling_profiles": sorted(profs_by_split.get("test_unseen_sampling", set())),
    }
