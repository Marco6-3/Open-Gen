"""External low-dim interface bridge for official robomimic Lift-PH (MIT license).

Loads ONLY ``v1.5/lift/ph/low_dim_v15.hdf5`` from the local cache directory and
maps discrete 20 Hz observations/actions into Open-Gen's ``GenBatch`` contract.

STRICT ANTI-FABRICATION RULE (per EXP008.md):
    Missing high-frequency force/torque measurements and missing native
    ``t_sample_ns`` / ``t_arrive_ns`` hardware timestamps MUST remain masked as
    unavailable (``force_valid=False``, ``native_clock_present=False``). Attempting
    to fabricate synthetic high-frequency force or mix robomimic demos into S1/S2
    native-timing pools raises ``ValueError``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from opengen_lab.gen_core import (
    ACT_DIM,
    OBS_DIM,
    build_lab_gen_model,
    compute_opengen_training_loss,
    make_lab_gen_config,
    pack_sensorimotor_batch,
    predict_opengen_chunks,
)

DEFAULT_ROBOMIMIC_PATH = (
    Path(os.environ.get("EXP008_CACHE_DIR", "/home/antigravity/exp008_cache"))
    / "robomimic"
    / "lift_ph_low_dim_v15.hdf5"
)

MISSING_FIELDS_LIFT_PH = (
    "force_100hz",
    "force_200hz",
    "wrist_ft_6d",
    "pad_contact_force_lr",
    "t_sample_ns",
    "t_arrive_ns",
    "t_exposure_ns",
    "t_execute_ns",
)


@dataclass(frozen=True)
class RobomimicDemoRecord:
    demo_id: str
    split: str
    control_hz: float
    obs_32: np.ndarray       # [T, 32]
    actions_8: np.ndarray    # [T, 8]
    nominal_times_s: np.ndarray  # [T] discrete uniform index / 20 Hz (NOT native hardware clock!)
    force_valid: bool = False
    native_clock_present: bool = False
    source: str = "robomimic_lift_ph_low_dim_v15"
    missing_fields: tuple[str, ...] = MISSING_FIELDS_LIFT_PH


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def guard_no_mix_with_native_timing_pool(records: list[Any]) -> None:
    """Reject any attempt to mix robomimic low-dim demos into native-clock S1/S2 pools."""
    for rec in records:
        src = rec.get("source", "") if isinstance(rec, dict) else getattr(rec, "source", "")
        native = rec.get("native_clock_present", True) if isinstance(rec, dict) else getattr(rec, "native_clock_present", True)
        fvalid = rec.get("force_valid", True) if isinstance(rec, dict) else getattr(rec, "force_valid", True)
        if "robomimic" in str(src).lower() or not native or not fvalid:
            raise ValueError(
                "Refusing to mix robomimic low_dim records (missing native clocks / 100 Hz force) "
                "into S1/S2 native-timing training/eval pool."
            )


def load_robomimic_lift_ph(
    hdf5_path: Path = DEFAULT_ROBOMIMIC_PATH,
    *,
    max_demos_train: int = 160,
    max_demos_valid: int = 40,
    synthesize_force: bool = False,
) -> tuple[list[RobomimicDemoRecord], list[RobomimicDemoRecord], dict[str, Any]]:
    """Load official Lift-PH low_dim HDF5 into explicit masked records."""
    if synthesize_force:
        raise ValueError(
            "Forbidden: synthesizing high-frequency force channels for robomimic Lift-PH low_dim is prohibited."
        )
    if not hdf5_path.exists():
        raise FileNotFoundError(f"robomimic Lift-PH HDF5 not found: {hdf5_path}")

    train_recs: list[RobomimicDemoRecord] = []
    valid_recs: list[RobomimicDemoRecord] = []

    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs.get("env_args", "{}"))
        control_hz = float(env_args.get("env_kwargs", {}).get("control_freq", 20.0))
        total_demos = len(f["data"].keys())
        total_steps = int(f["data"].attrs.get("total", 0))
        train_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["mask/train"][:]]
        valid_ids = [x.decode() if isinstance(x, bytes) else str(x) for x in f["mask/valid"][:]]

        def _pack_demo(demo_id: str, split: str) -> RobomimicDemoRecord:
            grp = f["data"][demo_id]
            obs = grp["obs"]
            eef_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)       # 3
            eef_quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32)     # 4
            gqpos = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)    # 2
            gqvel = np.asarray(obs["robot0_gripper_qvel"], dtype=np.float32)    # 2
            jpos = np.asarray(obs["robot0_joint_pos"], dtype=np.float32)        # 7
            jvel = np.asarray(obs["robot0_joint_vel"], dtype=np.float32)        # 7
            obj = np.asarray(obs["object"], dtype=np.float32)[:, :6]            # 6 (pos+rel)
            t_len = eef_pos.shape[0]
            # Channel 31 = force_valid flag (STRICTLY 0.0 -> missing, never fabricated!)
            force_valid_col = np.zeros((t_len, 1), dtype=np.float32)
            obs_32 = np.concatenate([eef_pos, eef_quat, gqpos, gqvel, jpos, jvel, obj, force_valid_col], axis=1)
            assert obs_32.shape == (t_len, OBS_DIM), obs_32.shape

            acts_raw = np.asarray(grp["actions"], dtype=np.float32)  # [T, 7]
            actions_8 = np.zeros((t_len, ACT_DIM), dtype=np.float32)
            actions_8[:, : min(acts_raw.shape[1], ACT_DIM)] = acts_raw[:, : min(acts_raw.shape[1], ACT_DIM)]
            nom_t = np.arange(t_len, dtype=np.float32) / control_hz
            return RobomimicDemoRecord(
                demo_id=demo_id,
                split=split,
                control_hz=control_hz,
                obs_32=obs_32,
                actions_8=actions_8,
                nominal_times_s=nom_t,
            )

        for did in train_ids[:max_demos_train]:
            train_recs.append(_pack_demo(did, "train"))
        for did in valid_ids[:max_demos_valid]:
            valid_recs.append(_pack_demo(did, "valid"))

    meta = {
        "dataset": "robomimic/robomimic_datasets v1.5/lift/ph/low_dim_v15.hdf5",
        "license": "MIT",
        "path": str(hdf5_path),
        "sha256": sha256_file(hdf5_path),
        "bytes": hdf5_path.stat().st_size,
        "control_hz": control_hz,
        "total_demos": total_demos,
        "total_transitions": total_steps,
        "loaded_train_demos": len(train_recs),
        "loaded_valid_demos": len(valid_recs),
        "force_valid": False,
        "native_clock_present": False,
        "missing_fields": list(MISSING_FIELDS_LIFT_PH),
        "note": "Used strictly as external low-dim interface / offline BC sanity reference; missing force and native timestamps remain masked.",
    }
    return train_recs, valid_recs, meta


def _sample_window_batch(
    recs: list[RobomimicDemoRecord],
    rng: np.random.Generator,
    cfg: Any,
    batch_size: int = 8,
    seq_len: int = 12,
    horizon: int = 4,
):
    obs_list, t_list, qt_list, pref_list, tgt_list, qobs_list = [], [], [], [], [], []
    for _ in range(batch_size):
        rec = recs[int(rng.integers(0, len(recs)))]
        max_start = max(1, rec.obs_32.shape[0] - seq_len - horizon)
        st = int(rng.integers(0, max_start))
        end = st + seq_len
        obs_w = rec.obs_32[st:end]
        t_w = rec.nominal_times_s[st:end] - rec.nominal_times_s[st]
        # Single final query matching Open-Gen decision interface
        q_idx = end - 1
        t_q = np.array([float(t_w[-1])], dtype=np.float32)
        pref = rec.actions_8[max(0, q_idx - 1) : max(0, q_idx - 1) + 1]
        if pref.shape[0] == 0:
            pref = np.zeros((1, ACT_DIM), dtype=np.float32)
        tgt = rec.actions_8[q_idx : q_idx + horizon]
        if tgt.shape[0] < horizon:
            pad = np.zeros((horizon - tgt.shape[0], ACT_DIM), dtype=np.float32)
            tgt = np.concatenate([tgt, pad], axis=0)
        obs_list.append(obs_w)
        t_list.append(t_w)
        qt_list.append(t_q)
        pref_list.append(pref[None, :, :])
        tgt_list.append(tgt[None, :, :])
        qobs_list.append(obs_w[-1:])

    return pack_sensorimotor_batch(
        cfg,
        proprio_seq=torch.tensor(np.stack(obs_list), dtype=torch.float32),
        proprio_times=torch.tensor(np.stack(t_list), dtype=torch.float32),
        query_times=torch.tensor(np.stack(qt_list), dtype=torch.float32),
        action_prefixes=torch.tensor(np.stack(pref_list), dtype=torch.float32),
        action_targets=torch.tensor(np.stack(tgt_list), dtype=torch.float32),
        proprio_At_queries=torch.tensor(np.stack(qobs_list), dtype=torch.float32),
    )


def run_robomimic_interface_eval(
    hdf5_path: Path = DEFAULT_ROBOMIMIC_PATH,
    out_json: Path | None = None,
    *,
    steps: int = 120,
    scale: str = "tiny",
    seed: int = 501,
) -> dict[str, Any]:
    """Run offline BC sanity check on Lift-PH low_dim and emit comparison report."""
    torch.manual_seed(seed)
    train_recs, valid_recs, meta = load_robomimic_lift_ph(hdf5_path)
    cfg = make_lab_gen_config(scale, horizon=4, context_seconds=16.0)
    model = build_lab_gen_model(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng_tr = np.random.default_rng(seed)
    rng_va = np.random.default_rng(seed + 10_000)

    losses_start, losses_end = [], []
    model.train()
    for st in range(steps):
        batch = _sample_window_batch(train_recs, rng_tr, cfg, batch_size=8)
        opt.zero_grad(set_to_none=True)
        loss, _ = compute_opengen_training_loss(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        val = float(loss.detach())
        if st < 15:
            losses_start.append(val)
        if st >= max(0, steps - 15):
            losses_end.append(val)

    # Evaluate on held-out valid demos
    model.eval()
    rmses, cos_sims = [], []
    with torch.no_grad():
        for _ in range(12):
            vb = _sample_window_batch(valid_recs, rng_va, cfg, batch_size=8)
            pred, _ = predict_opengen_chunks(model, vb, delta_s=0.0, flow_steps=4, noise_scale=0.0)
            p7 = pred[:, 0, :, :7]
            t7 = vb.action_targets[:, 0, :, :7]
            rmses.append(float(torch.sqrt(torch.mean((p7 - t7) ** 2)).item()))
            p_flat = p7.reshape(-1, 7)
            t_flat = t7.reshape(-1, 7)
            cs = torch.nn.functional.cosine_similarity(p_flat, t_flat, dim=-1)
            cos_sims.append(float(cs.mean().item()))

    report = {
        "robomimic_meta": meta,
        "schema_comparison": {
            "robomimic_lift_ph_low_dim": {
                "control_hz": 20.0,
                "force_100hz": False,
                "force_200hz": False,
                "native_t_sample_ns": False,
                "native_t_arrive_ns": False,
                "action_dim_raw": 7,
                "has_object_state_in_obs": True,
                "license": "MIT",
            },
            "exp008_mujoco_s1_s2": {
                "physics_hz": 1000.0,
                "force_100hz": True,
                "force_200hz_separate": True,
                "proprio_50hz": True,
                "pos_20hz": True,
                "action_20hz": True,
                "native_t_sample_ns": True,
                "native_t_arrive_ns": True,
                "action_dim": 8,
                "has_privileged_object_in_proprio": False,
                "license": "Apache-2.0 (Menagerie Panda base)",
            },
        },
        "offline_bc_sanity": {
            "model_scale": scale,
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "train_steps": steps,
            "loss_first15_mean": float(np.mean(losses_start)),
            "loss_last15_mean": float(np.mean(losses_end)),
            "valid_action_rmse_7d": float(np.mean(rmses)),
            "valid_action_cosine_sim": float(np.mean(cos_sims)),
        },
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run robomimic Lift-PH low_dim external interface comparison")
    parser.add_argument("--hdf5", type=Path, default=DEFAULT_ROBOMIMIC_PATH)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "evidence" / "robomimic_lift_ph_comparison.json")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--scale", type=str, default="tiny")
    args = parser.parse_args()
    print(json.dumps(run_robomimic_interface_eval(args.hdf5, args.out, steps=args.steps, scale=args.scale), indent=2))


if __name__ == "__main__":
    main()
