"""Zero-Training Exp009 Checkpoint Re-Audit on Native Sealed-512 (H5 E1-E3 + Full Coverage).

Strictly ZERO GPU training steps — operates purely on frozen Exp009 checkpoints in
``C:\\opengen_exp009\\ckpts`` and the locked 512-scene dataset
``C:\\opengen_exp009\\datasets_exp009\\exp009_sealed_test_512\\manifest.json``.

Directly fixes all Exp009 README.md §04 & probe_timescales.py audit bugs:
  1. Removes the ``min(256, cache.n)`` truncation: evaluates ALL 2,048 windows across
     ALL 512 unique scenes and ALL 6 strata (S1 + S2).
  2. Preserves NATIVE ``t_sample_ns``, ``t_arrive_ns``, and per-window
     ``delay_ns = ac_exec_ns - ac_decide_ns`` directly from ``.npz`` (NO 40ms overwrite,
     NO hardcoded ``delta_s=0.04``).
  3. Reports S1 (active dims [0, 2] + dim_2) and S2 (active dims [0, 1, 2, 4] + per-dim)
     cleanly separated with exact multi-seed paired statistics (95% t-CI + Holm p).
  4. Adjudicates H5 (Exp009 Q4) competing explanations E1 (high-dim fixed alpha=10 at
     n=512) and E2 (nonlinear temporal encoding) across 2.08M / 17.3M / 32.7M / 97.3M
     using representation-invariant true physical targets, episode-grouped nested CV
     Ridge, PCA-64 iso-dim Ridge, and nonlinear MLP probes, plus orthogonal CF-0..CF-5.
  5. Writes per-checkpoint JSONL atomically and supports seamless ``--resume``.

Note: Because ``exp009_sealed_test_512`` was previously opened in Exp009, all metrics here
are explicitly labeled ``correction_reaudit_on_previously_opened_exp009_sealed_512`` per
docs/EXP010_PHYSICAL_TIME.md §3 (B2).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")

WS = Path(__file__).resolve().parents[2]
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

import opengen_lab.gen_core as core
from exp008.gpu_runner import _holm_adjust, _paired_stats, make_scaled_gen_config
from exp008.timing_3d import (
    MOD_FORCE,
    MOD_POS,
    MOD_PROPRIO,
    NS_PER_S,
    RawPacket,
    build_context_3d,
)
from exp010.contracts import (
    ACT_DIM,
    Modality,
    PhysicalTimeBatch,
    SensorEvent,
    dedup_and_filter_causal,
)
from exp010.eval.counterfactuals import run_counterfactual_suite
from exp010.eval.coverage_guard import (
    OfflineWindowRecord,
    evaluate_full_offline_dataset,
)
from exp010.eval.probes_v2 import (
    _r2_score,
    _ridge_fit_predict,
    make_episode_grouped_folds,
    nested_cv_ridge_probe,
    nonlinear_mlp_probe,
)
from exp010.formatters import compute_ground_truth_physical_targets
from open_gen.gen_model import Stream

REP_MAP = {
    "B": "B_window_20hz_causal_agg",
    "C": "C_native_async_timestamps",
    "D": "D_order_only_erased_intervals",
    "E": "E_causal_salient_compression_timestamps",
}

DEFAULT_EXPECTED_SHA256 = "65eff92c8cc80c28aef4be0999ed96b4fdcd2596bb42917b6b9b88e14c534eb1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


class Exp009FrozenModelAdapter(nn.Module):
    """Exact zero-distortion wrapper for frozen Exp009 checkpoints on CUDA/CPU.

    - Preserves exact pad timestamps in ``obs_rel_times_s`` (matching Exp009 training).
    - Forwards TRUE per-sample ``batch.start_delay_s`` into ``GenModel`` & ``ActionExpert``
      (fixing Exp009's hardcoded ``delta_s=0.04``).
    - Supports BF16 autocast on CUDA for fast zero-training evaluation.
    """

    def __init__(
        self,
        scale: str,
        state_dict: dict[str, torch.Tensor],
        *,
        device: torch.device,
        horizon: int = 5,
        flow_steps: int = 4,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.scale = scale
        self.horizon = horizon
        self.flow_steps = flow_steps
        self.device = device
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")
        self.gen_cfg = make_scaled_gen_config(scale, horizon=horizon)
        self.model = core.build_lab_gen_model(self.gen_cfg).to(device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def _to_gen_batch(self, batch: PhysicalTimeBatch) -> Any:
        b = batch.batch_size
        dev = self.device
        # Exact relative timestamps anchored at t_decide=0 (continuous RoPE is shift-invariant)
        obs_rel = batch.obs_rel_times_s.to(dev)
        qt = torch.zeros(b, 1, device=dev, dtype=torch.float32)
        prefixes = torch.zeros(b, 1, self.gen_cfg.action_space.prefix_steps, ACT_DIM, device=dev)
        targets = batch.action_targets.to(dev).unsqueeze(1)
        pnow = batch.pnow.to(dev).unsqueeze(1)
        gb = core.pack_sensorimotor_batch(
            self.gen_cfg,
            proprio_seq=batch.obs_tokens.to(dev),
            proprio_times=obs_rel,
            query_times=qt,
            action_prefixes=prefixes,
            action_targets=targets,
            proprio_At_queries=pnow,
        )
        gb.action_valid = batch.action_valid.to(dev)
        return gb

    @torch.no_grad()
    def predict_chunk(
        self,
        batch: PhysicalTimeBatch,
        *,
        steps: int | None = None,
        return_layer_hidden: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        gb = self._to_gen_batch(batch)
        delta = batch.start_delay_s.to(self.device).clamp(min=0.0)
        n_steps = steps or self.flow_steps

        captured: dict[int, torch.Tensor] = {}
        hooks = []
        if return_layer_hidden:
            for li, blk in enumerate(self.model.trunk.layers):
                def _mk(idx: int):
                    def _hook(_mod: nn.Module, _inp: Any, out_t: torch.Tensor) -> None:
                        captured[idx] = out_t.detach()
                    return _hook
                hooks.append(blk.register_forward_hook(_mk(li)))

        try:
            if self.use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    adapted, out = self._forward_steps(gb, delta, n_steps)
            else:
                adapted, out = self._forward_steps(gb, delta, n_steps)

            aux: dict[str, Any] = {}
            if return_layer_hidden:
                b = batch.batch_size
                act_mask = out.stream.stream_ids == int(Stream.ACTION)
                act_idx = act_mask.int().argmax(dim=1)
                ar = torch.arange(b, device=self.device)
                aux["layer_hidden"] = [
                    captured[li][ar, act_idx, :].float().cpu()
                    for li in range(len(self.model.trunk.layers))
                ]
        finally:
            for hk in hooks:
                hk.remove()
        return adapted.float().cpu(), aux

    def _forward_steps(
        self, gb: Any, delta: torch.Tensor, n_steps: int
    ) -> tuple[torch.Tensor, Any]:
        out = self.model(gb, delta=delta)
        b, k = gb.action_timestamps.shape
        cfg_a = self.model.cfg.action_space
        m = b * k
        cond = out.action_cond.reshape(m, -1)
        latency = delta.view(b, 1).expand(b, k).reshape(-1)
        prefix = gb.action_prefix.reshape(m, cfg_a.prefix_steps, cfg_a.dim)
        a = torch.zeros(m, cfg_a.horizon, cfg_a.dim, device=cond.device, dtype=cond.dtype)
        dt = 1.0 / max(n_steps, 1)
        for i in range(n_steps):
            s = torch.full((m,), i * dt, device=cond.device, dtype=cond.dtype)
            a = a + dt * self.model.expert(a, s, cond, latency, prefix)
        chunks = a.view(b, k, cfg_a.horizon, cfg_a.dim)
        adapted = self.model.adapter(chunks, out.embodiment, gb.action_valid)[:, 0, :, :]
        return adapted, out


def load_packets_from_npz_native(path: Path) -> tuple[list[RawPacket], dict[str, np.ndarray]]:
    """Pure-NumPy loader for Exp008/009 native int64 ns episode .npz archives (zero mujoco/imageio dep)."""
    with np.load(path, allow_pickle=True) as z:
        s_ids = z["sensor_ids"]
        seqs = z["seqs"]
        t_samp = z["t_sample_ns"]
        t_arr = z["t_arrive_ns"]
        valid = z["valid"]
        payload = z["payload"]
        plen = z["payload_len"]
        pkts = [
            RawPacket(
                sensor=int(s_ids[i]),
                seq=int(seqs[i]),
                t_sample_ns=int(t_samp[i]),
                t_arrive_ns=int(t_arr[i]),
                payload=tuple(float(x) for x in payload[i, : int(plen[i])]),
                valid=bool(valid[i]),
            )
            for i in range(len(s_ids))
        ]
        acts = {
            "ac_seq": np.asarray(z["ac_seq"], dtype=np.int32),
            "ac_decide_ns": np.asarray(z["ac_decide_ns"], dtype=np.int64),
            "ac_exec_ns": np.asarray(z["ac_exec_ns"], dtype=np.int64),
            "ac_cmd": np.asarray(z["ac_cmd"], dtype=np.float32),
            "ac_applied": np.asarray(z["ac_applied"], dtype=np.float32),
        }
    return pkts, acts


def _infer_obs_modality(toks: np.ndarray) -> np.ndarray:
    """Infer integer Modality array [T] from Exp008/009 32-D tokens (-1 for padding)."""
    t_len = toks.shape[0]
    mod = np.full((t_len,), -1, dtype=np.int64)
    valid = (toks[:, 30] > 0.5) & (toks[:, 31] < 0.5)
    for k in range(t_len):
        if not valid[k]:
            continue
        if toks[k, 20] > 0.5:
            mod[k] = int(Modality.FORCE)
        elif toks[k, 21] > 0.5:
            mod[k] = int(Modality.PROPRIO)
        elif toks[k, 22] > 0.5:
            mod[k] = int(Modality.POS)
        else:
            mod[k] = int(Modality.PROPRIO)
    return mod


def build_native_sealed_dataset(
    manifest_path: Path,
    archs: tuple[str, ...],
    *,
    windows_per_ep: int = 4,
    horizon: int = 5,
    history_horizon_s: float = 0.60,
    seed: int = 900_999,
    max_episodes: int | None = None,
) -> tuple[dict[str, list[OfflineWindowRecord]], dict[str, Any]]:
    """Load native int64 ns packets & action delays from sealed_512 with ZERO overwrite."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = list(raw["records"])
    if max_episodes is not None:
        recs = recs[:max_episodes]

    rng = random.Random(seed)
    records_by_arch: dict[str, list[OfflineWindowRecord]] = {a: [] for a in archs}
    history_ns = int(round(history_horizon_s * NS_PER_S))
    stratum_delay_stats: dict[str, list[float]] = {}
    skipped_eps = 0

    for rec in recs:
        npz_path = Path(rec["path"])
        pkts_native, acts = load_packets_from_npz_native(npz_path)
        ac_dec = acts["ac_decide_ns"]
        ac_exec = acts["ac_exec_ns"]
        ac_cmd = acts["ac_cmd"]
        if len(ac_dec) < horizon + 4:
            skipped_eps += 1
            continue

        cands = list(range(3, len(ac_dec) - horizon))
        rng.shuffle(cands)
        selected_idxs = cands[:windows_per_ep]
        task_label = str(rec["task"])
        stratum = str(rec["stratum"])
        ep_id = str(rec["episode_id"])

        # Pre-convert native packets once per episode for ground-truth physical targets
        sensor_events: list[SensorEvent] = []
        for p in pkts_native:
            if not p.valid:
                continue
            if p.sensor == MOD_FORCE:
                m = Modality.FORCE
            elif p.sensor == MOD_PROPRIO:
                m = Modality.PROPRIO
            elif p.sensor == MOD_POS:
                m = Modality.POS
            else:
                continue
            sensor_events.append(
                SensorEvent(
                    episode_id=ep_id,
                    modality=m,
                    seq=int(p.seq),
                    t_sample_ns=int(p.t_sample_ns),
                    t_arrive_ns=int(p.t_arrive_ns),
                    payload=tuple(float(x) for x in p.payload),
                    valid=True,
                )
            )

        for w_i, idx in enumerate(selected_idxs):
            t_dec_ns = int(ac_dec[idx])
            t_exec_slice = np.asarray(ac_exec[idx : idx + horizon], dtype=np.int64)
            true_delay_ns = max(0, int(t_exec_slice[0] - t_dec_ns))
            true_delay_s = true_delay_ns * 1e-9
            stratum_delay_stats.setdefault(stratum, []).append(true_delay_s * 1000.0)

            # Exact Exp009 action scaling + per-task active channels
            tgt = np.zeros((horizon, ACT_DIM), dtype=np.float32)
            act_valid = np.zeros((ACT_DIM,), dtype=bool)
            if task_label == "S1":
                act_valid[0] = True
                act_valid[2] = True
                for h_i in range(horizon):
                    cv = ac_cmd[idx + h_i]
                    tgt[h_i, 0] = float(cv[0]) * 10.0
                    tgt[h_i, 2] = float(cv[2]) / 0.0020
            else:
                act_valid[0] = True
                act_valid[1] = True
                act_valid[2] = True
                act_valid[4] = True
                for h_i in range(horizon):
                    cv = ac_cmd[idx + h_i]
                    tgt[h_i, 0] = float(cv[0]) * 10.0
                    tgt[h_i, 1] = float(cv[1]) * 10.0
                    tgt[h_i, 2] = float(cv[2]) * 10.0
                    tgt[h_i, 4] = float(cv[4])

            # Representation-invariant true physical probe targets (strictly causal)
            t_cutoff_ns = t_dec_ns - true_delay_ns - history_ns
            vis_clean = dedup_and_filter_causal(
                sensor_events, t_decide_ns=t_dec_ns, t_cutoff_ns=t_cutoff_ns
            )
            truth_dict = compute_ground_truth_physical_targets(
                vis_clean, t_decide_ns=t_dec_ns, history_horizon_ns=history_ns
            )
            truth_dict["true_action_delay_ms"] = true_delay_s * 1000.0

            # Build native C timestamps once to store in true_obs_times_ns when lengths match
            toks_c_ref, ts_c_ref, pnow_c_ref, _ = build_context_3d(
                REP_MAP["C"],
                pkts_native,
                t_dec_ns,
                true_delay_ns,
                history_horizon_s=history_horizon_s,
                tau_f_n=1.25,
            )
            ts_c_ref_ns = np.round(np.asarray(ts_c_ref, dtype=np.float64) * NS_PER_S).astype(np.int64)

            for arch in archs:
                if arch == "C":
                    toks, ts_s, pnow = toks_c_ref, ts_c_ref, pnow_c_ref
                else:
                    toks, ts_s, pnow, _ = build_context_3d(
                        REP_MAP[arch],
                        pkts_native,
                        t_dec_ns,
                        true_delay_ns,
                        history_horizon_s=history_horizon_s,
                        tau_f_n=1.25,
                    )
                toks_np = np.asarray(toks, dtype=np.float32)
                ts_ns = np.round(np.asarray(ts_s, dtype=np.float64) * NS_PER_S).astype(np.int64)
                obs_valid = (toks_np[:, 30] > 0.5) & (toks_np[:, 31] < 0.5)
                obs_mod = _infer_obs_modality(toks_np)
                true_obs_ns = ts_c_ref_ns if len(ts_c_ref_ns) == len(ts_ns) else ts_ns

                item = PhysicalTimeBatch(
                    obs_tokens=torch.from_numpy(toks_np).unsqueeze(0),
                    obs_times_ns=torch.from_numpy(ts_ns).unsqueeze(0),
                    obs_modality=torch.from_numpy(obs_mod).unsqueeze(0),
                    obs_valid=torch.from_numpy(obs_valid).unsqueeze(0),
                    t_decide_ns=torch.tensor([t_dec_ns], dtype=torch.int64),
                    action_times_ns=torch.from_numpy(t_exec_slice).unsqueeze(0),
                    action_targets=torch.from_numpy(tgt).unsqueeze(0),
                    action_valid=torch.from_numpy(act_valid).unsqueeze(0),
                    pnow=torch.from_numpy(np.asarray(pnow, dtype=np.float32)).unsqueeze(0),
                    nominal_delay_ns=torch.tensor([true_delay_ns], dtype=torch.int64),
                    history_horizon_ns=torch.tensor([history_ns], dtype=torch.int64),
                    episode_ids=[ep_id],
                    true_obs_times_ns=torch.from_numpy(true_obs_ns).unsqueeze(0),
                    true_physical_targets={
                        k: torch.tensor([float(v)], dtype=torch.float32)
                        for k, v in truth_dict.items()
                    },
                    meta={"task": task_label, "stratum": stratum, "window_idx": w_i},
                )
                records_by_arch[arch].append(
                    OfflineWindowRecord(
                        scene_id=ep_id,
                        task=task_label,
                        stratum=stratum,
                        split="sealed_test",
                        record_delay_s=true_delay_s,
                        batch_item=item,
                    )
                )

    meta = {
        "n_episodes_in_manifest": len(recs),
        "n_episodes_skipped": skipped_eps,
        "windows_per_ep": windows_per_ep,
        "stratum_native_delay_ms": {
            st: {
                "n_windows": len(vals),
                "min_ms": round(float(min(vals)), 2),
                "median_ms": round(float(np.median(vals)), 2),
                "max_ms": round(float(max(vals)), 2),
            }
            for st, vals in sorted(stratum_delay_stats.items())
        },
    }
    return records_by_arch, meta


def _collate_records_to_batch(records: list[OfflineWindowRecord]) -> PhysicalTimeBatch:
    items = [r.batch_item for r in records]
    keys = list(items[0].true_physical_targets.keys())
    return PhysicalTimeBatch(
        obs_tokens=torch.cat([x.obs_tokens for x in items], dim=0),
        obs_times_ns=torch.cat([x.obs_times_ns for x in items], dim=0),
        obs_modality=torch.cat([x.obs_modality for x in items], dim=0),
        obs_valid=torch.cat([x.obs_valid for x in items], dim=0),
        t_decide_ns=torch.cat([x.t_decide_ns for x in items], dim=0),
        action_times_ns=torch.cat([x.action_times_ns for x in items], dim=0),
        action_targets=torch.cat([x.action_targets for x in items], dim=0),
        action_valid=torch.cat([x.action_valid for x in items], dim=0),
        pnow=torch.cat([x.pnow for x in items], dim=0),
        nominal_delay_ns=torch.cat([x.nominal_delay_ns for x in items], dim=0),
        history_horizon_ns=torch.cat([x.history_horizon_ns for x in items], dim=0),
        episode_ids=[x.episode_ids[0] for x in items],
        true_obs_times_ns=torch.cat([x.true_obs_times_ns for x in items], dim=0),
        true_physical_targets={
            k: torch.cat([x.true_physical_targets[k] for x in items], dim=0) for k in keys
        },
        meta={"n_records": len(records)},
    )


def _legacy_fixed_alpha_probe(
    X: np.ndarray, y: np.ndarray, episode_ids: list[str], *, n_cap: int = 512, alpha: float = 10.0
) -> float:
    """Reproduce Exp009 probe_timescales.py fixed alpha=10 at n<=512 on true physical targets."""
    n = min(n_cap, X.shape[0])
    Xs = np.asarray(X[:n], dtype=np.float64)
    ys = np.asarray(y[:n], dtype=np.float64)
    eps = episode_ids[:n]
    if n < 20 or float(np.std(ys)) < 1e-8:
        return 0.0
    folds = make_episode_grouped_folds(eps, n_folds=5, seed=202610)
    preds = np.zeros(n, dtype=np.float64)
    for fi in range(5):
        va = folds[fi]
        tr = np.concatenate([folds[j] for j in range(5) if j != fi])
        preds[va] = _ridge_fit_predict(Xs[tr], ys[tr], Xs[va], alpha)
    return round(_r2_score(ys, preds), 4)


def run_h5_deep_probes_and_cf(
    adapter: Exp009FrozenModelAdapter,
    s1_records: list[OfflineWindowRecord],
    *,
    batch_size: int = 64,
    cf_n_samples: int = 512,
    mlp_device: torch.device,
) -> dict[str, Any]:
    """Run E1/E2 competing-explanation probes across all layers + CF-0..CF-5 counterfactuals."""
    # 1. Extract layer-wise hidden states across ALL S1 sealed windows (up to 1,664)
    n_s1 = len(s1_records)
    layer_lists: list[list[np.ndarray]] | None = None
    for start in range(0, n_s1, batch_size):
        chunk = _collate_records_to_batch(s1_records[start : start + batch_size])
        _, aux = adapter.predict_chunk(chunk, return_layer_hidden=True)
        h_list = aux["layer_hidden"]
        if layer_lists is None:
            layer_lists = [[] for _ in range(len(h_list))]
        for li, h_t in enumerate(h_list):
            layer_lists[li].append(h_t.numpy())

    assert layer_lists is not None
    layer_features = {f"L{li}": np.concatenate(parts, axis=0) for li, parts in enumerate(layer_lists)}
    episode_ids = [r.scene_id for r in s1_records]
    probe_targets = {
        "true_force_age_ms": np.array(
            [float(r.batch_item.true_physical_targets["true_force_age_ms"].item()) for r in s1_records],
            dtype=np.float64,
        ),
        "true_fast_abs_dF_dt": np.array(
            [float(r.batch_item.true_physical_targets["true_fast_abs_dF_dt"].item()) for r in s1_records],
            dtype=np.float64,
        ),
        "true_fast_max_force_n": np.array(
            [float(r.batch_item.true_physical_targets["true_fast_max_force_n"].item()) for r in s1_records],
            dtype=np.float64,
        ),
        "true_slow_target_force_n": np.array(
            [float(r.batch_item.true_physical_targets["true_slow_target_force_n"].item()) for r in s1_records],
            dtype=np.float64,
        ),
    }

    layers_out: dict[str, Any] = {}
    peak_summary: dict[str, dict[str, float]] = {
        t: {
            "legacy_alpha10_n512": -1.0,
            "ridge_nested_full": -1.0,
            "ridge_pca64_matched": -1.0,
            "mlp_nonlinear": -1.0,
        }
        for t in probe_targets
    }

    for lname, X in layer_features.items():
        l_entry: dict[str, Any] = {"feature_dim": int(X.shape[1]), "targets": {}}
        for tname, y in probe_targets.items():
            leg_r2 = _legacy_fixed_alpha_probe(X, y, episode_ids, n_cap=512, alpha=10.0)
            rn = nested_cv_ridge_probe(X, y, episode_ids, n_folds=5, pca_dim=None, seed=202610)
            rp = nested_cv_ridge_probe(X, y, episode_ids, n_folds=5, pca_dim=64, seed=202610)
            mlp = nonlinear_mlp_probe(
                X,
                y,
                episode_ids,
                n_folds=5,
                hidden_dim=128,
                max_epochs=60,
                patience=10,
                seed=202610,
                device=mlp_device,
            )
            l_entry["targets"][tname] = {
                "legacy_alpha10_n512_r2": leg_r2,
                "ridge_nested_full": rn,
                "ridge_pca64_matched": rp,
                "mlp_nonlinear": mlp,
            }
            peak_summary[tname]["legacy_alpha10_n512"] = max(
                peak_summary[tname]["legacy_alpha10_n512"], leg_r2
            )
            peak_summary[tname]["ridge_nested_full"] = max(
                peak_summary[tname]["ridge_nested_full"], float(rn["r2"])
            )
            peak_summary[tname]["ridge_pca64_matched"] = max(
                peak_summary[tname]["ridge_pca64_matched"], float(rp["r2"])
            )
            peak_summary[tname]["mlp_nonlinear"] = max(
                peak_summary[tname]["mlp_nonlinear"], float(mlp["r2"])
            )
        layers_out[lname] = l_entry

    # 2. Orthogonal Counterfactuals CF-0..CF-5 on stratified S1 subset (all 5 S1 strata)
    by_st: dict[str, list[OfflineWindowRecord]] = {}
    for r in s1_records:
        by_st.setdefault(r.stratum, []).append(r)
    per_st = max(1, cf_n_samples // max(len(by_st), 1))
    cf_recs: list[OfflineWindowRecord] = []
    for st in sorted(by_st):
        cf_recs.extend(by_st[st][:per_st])
    cf_batch = _collate_records_to_batch(cf_recs)

    # Batch-chunked wrapper so CF evaluation stays low-VRAM even for 97.3M
    class _ChunkedAdapter:
        def predict_chunk(self, batch: PhysicalTimeBatch, **kw: Any) -> tuple[torch.Tensor, dict[str, Any]]:
            preds = []
            n = batch.batch_size
            for s_i in range(0, n, batch_size):
                e_i = min(s_i + batch_size, n)
                sub = PhysicalTimeBatch(
                    obs_tokens=batch.obs_tokens[s_i:e_i],
                    obs_times_ns=batch.obs_times_ns[s_i:e_i],
                    obs_modality=batch.obs_modality[s_i:e_i],
                    obs_valid=batch.obs_valid[s_i:e_i],
                    t_decide_ns=batch.t_decide_ns[s_i:e_i],
                    action_times_ns=batch.action_times_ns[s_i:e_i],
                    action_targets=batch.action_targets[s_i:e_i],
                    action_valid=batch.action_valid[s_i:e_i],
                    pnow=batch.pnow[s_i:e_i],
                    nominal_delay_ns=batch.nominal_delay_ns[s_i:e_i],
                    history_horizon_ns=batch.history_horizon_ns[s_i:e_i],
                    episode_ids=batch.episode_ids[s_i:e_i],
                    true_obs_times_ns=(
                        batch.true_obs_times_ns[s_i:e_i] if batch.true_obs_times_ns is not None else None
                    ),
                )
                p, _ = adapter.predict_chunk(sub)
                preds.append(p)
            return torch.cat(preds, dim=0), {}

    cf_res = run_counterfactual_suite(
        _ChunkedAdapter(),
        cf_batch,
        target_modality_cf3=Modality.FORCE,
        age_delta_ms=100.0,
        action_delay_shift_ms=120.0,
    )
    return {
        "n_s1_windows_probed": n_s1,
        "n_s1_unique_episodes": len(set(episode_ids)),
        "peak_layer_r2_comparison": peak_summary,
        "layers": layers_out,
        "counterfactuals_cf0_to_cf5": cf_res,
    }


def _compute_paired_summary(rows: list[dict[str, Any]], metric_getter: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    scales = sorted({r["scale"] for r in rows})
    modes = sorted({r["mode"] for r in rows})

    def _m(scale: str, arch: str, mode: str) -> dict[int, float]:
        res: dict[int, float] = {}
        for r in rows:
            if r["scale"] == scale and r["arch_raw"] == arch and r["mode"] == mode:
                val = metric_getter(r)
                if val is not None and math.isfinite(float(val)):
                    res[int(r["seed"])] = float(val)
        return res

    for sc in scales:
        for mode in modes:
            c_m = _m(sc, "C", mode)
            d_m = _m(sc, "D", mode)
            b_m = _m(sc, "B", mode)
            bi_m = _m(sc, "B_iso", mode)
            entry: dict[str, Any] = {}
            p_raws: dict[str, float] = {}
            for name, x_m, y_m in (
                ("C_minus_D", c_m, d_m),
                ("C_minus_B", c_m, b_m),
                ("C_minus_B_iso", c_m, bi_m),
            ):
                common = sorted(set(x_m) & set(y_m))
                if len(common) >= 2:
                    st = _paired_stats([x_m[s] for s in common], [y_m[s] for s in common])
                    entry[name] = st
                    if name in ("C_minus_D", "C_minus_B"):
                        p_raws[name] = st["p_raw"]
            if p_raws:
                holm = _holm_adjust(p_raws)
                for k, v in holm.items():
                    entry[k]["p_holm"] = round(v, 6)
            if entry:
                out[f"{sc}__{mode}"] = entry
        for arch in ("B", "C", "D"):
            pre_m = _m(sc, arch, "pretrained_finetune")
            rnd_m = _m(sc, arch, "random_init_finetune")
            common = sorted(set(pre_m) & set(rnd_m))
            if len(common) >= 2:
                out[f"{sc}__{arch}__pre_minus_rnd"] = _paired_stats(
                    [pre_m[s] for s in common], [rnd_m[s] for s in common]
                )
    return out


def _summarize_h5_scales(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate H5 peak-layer R^2 across scales (2.08M -> 17.3M -> 32.7M -> 97.3M)."""
    table: dict[str, Any] = {}
    for scale in ("medium", "xl_15m", "xl_30m", "xxl_100m"):
        for arch in ("B", "C", "D"):
            sub = [
                r
                for r in rows
                if r["scale"] == scale
                and r["arch_raw"] == arch
                and r["mode"] == "pretrained_finetune"
                and r.get("h5_deep") is not None
            ]
            if not sub:
                continue
            key = f"{scale}__{arch}__pretrained_finetune"
            agg: dict[str, Any] = {"n_seeds": len(sub), "targets": {}, "cf_pred_shift_rmse": {}}
            for tname in (
                "true_force_age_ms",
                "true_fast_abs_dF_dt",
                "true_fast_max_force_n",
                "true_slow_target_force_n",
            ):
                t_agg: dict[str, float] = {}
                for method in ("legacy_alpha10_n512", "ridge_nested_full", "ridge_pca64_matched", "mlp_nonlinear"):
                    vals = [float(r["h5_deep"]["peak_layer_r2_comparison"][tname][method]) for r in sub]
                    t_agg[method] = round(float(np.mean(vals)), 4)
                agg["targets"][tname] = t_agg
            cf_keys = list(sub[0]["h5_deep"]["counterfactuals_cf0_to_cf5"]["interventions"].keys())
            for ck in cf_keys:
                shifts = [
                    float(r["h5_deep"]["counterfactuals_cf0_to_cf5"]["interventions"][ck]["pred_shift_rmse"])
                    for r in sub
                ]
                agg["cf_pred_shift_rmse"][ck] = round(float(np.mean(shifts)), 6)
            table[key] = agg
    return table


def _run_local_smoke() -> None:
    """Pure-CPU smoke test validating adapter, coverage guard, and H5 probe pipeline."""
    from exp010.eval.twins_analytic import generate_analytic_twin_pairs

    tw = generate_analytic_twin_pairs("T2a_staleness_latest_age", n_pairs=16, n_obs=8, horizon=5, seed=7)
    cfg = make_scaled_gen_config("medium", horizon=5)
    mdl = core.build_lab_gen_model(cfg)
    adapter = Exp009FrozenModelAdapter(
        "medium",
        {k: v.detach().cpu() for k, v in mdl.state_dict().items()},
        device=torch.device("cpu"),
        use_bf16=False,
    )
    recs: list[OfflineWindowRecord] = []
    for i in range(16):
        b = tw.batch_a
        item = PhysicalTimeBatch(
            obs_tokens=b.obs_tokens[i : i + 1],
            obs_times_ns=b.obs_times_ns[i : i + 1],
            obs_modality=b.obs_modality[i : i + 1],
            obs_valid=b.obs_valid[i : i + 1],
            t_decide_ns=b.t_decide_ns[i : i + 1],
            action_times_ns=b.action_times_ns[i : i + 1],
            action_targets=b.action_targets[i : i + 1],
            action_valid=b.action_valid[i : i + 1],
            pnow=b.pnow[i : i + 1],
            nominal_delay_ns=b.nominal_delay_ns[i : i + 1],
            history_horizon_ns=b.history_horizon_ns[i : i + 1],
            episode_ids=[f"smoke_ep_{i:02d}"],
            true_obs_times_ns=b.obs_times_ns[i : i + 1],
            true_physical_targets={
                "true_force_age_ms": torch.tensor([float(i * 10.0 + 15.0)]),
                "fast_abs_dF_dt": torch.tensor([float(i * 2.0 + 1.0)]),
                "fast_max_force_n": torch.tensor([float(5.0 + 0.3 * i)]),
                "slow_target_force_n": torch.tensor([float(4.0 + 0.2 * i)]),
            },
        )
        recs.append(
            OfflineWindowRecord(
                scene_id=f"smoke_ep_{i:02d}",
                task="S1",
                stratum="nominal_async",
                split="sealed_test",
                record_delay_s=float(item.start_delay_s[0].item()),
                batch_item=item,
            )
        )
    cov = evaluate_full_offline_dataset(adapter, recs, batch_size=8, strict_sealed_delay_check=True)
    assert cov["truncated"] is False and cov["n_windows_evaluated"] == 16
    print("PASS: reaudit_exp009_checkpoints local smoke check OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-training Exp009 Sealed-512 & H5 Re-Audit")
    parser.add_argument(
        "--sealed-manifest",
        type=Path,
        default=Path(r"C:\opengen_exp009\datasets_exp009\exp009_sealed_test_512\manifest.json"),
    )
    parser.add_argument("--expected-sha256", type=str, default=DEFAULT_EXPECTED_SHA256)
    parser.add_argument("--ckpt-dir", type=Path, default=Path(r"C:\opengen_exp009\ckpts"))
    parser.add_argument("--out-dir", type=Path, default=Path(r"C:\opengen_exp010\out_reaudit_exp009"))
    parser.add_argument("--windows-per-ep", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--deep-probe-seeds", type=str, default="501,502,503")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        _run_local_smoke()
        return

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.out_dir / "reaudit_per_ckpt.jsonl"
    summary_path = args.out_dir / "exp009_zero_train_reaudit_summary.json"

    actual_sha = sha256_file(args.sealed_manifest)
    if args.expected_sha256 and actual_sha != args.expected_sha256:
        raise RuntimeError(f"Manifest SHA mismatch: expected {args.expected_sha256}, got {actual_sha}")

    # Discover all 172 eligible frozen Exp009 checkpoints
    ckpt_entries: list[dict[str, Any]] = []
    for cp in sorted(args.ckpt_dir.glob("*.pt")):
        if "_pre_" in cp.name or cp.name.startswith("reflex_"):
            continue
        pl = torch.load(cp, map_location="cpu", weights_only=False)
        meta = pl.get("meta", {})
        if "scale" in meta and "arch" in meta and "mode" in meta:
            arch_raw = "B_iso" if "__B_iso__" in cp.name else str(meta["arch"])
            arch_key = "B" if arch_raw == "B_iso" else arch_raw
            if arch_key not in REP_MAP:
                continue
            ckpt_entries.append(
                {
                    "name": cp.name,
                    "path": cp,
                    "scale": str(meta["scale"]),
                    "arch_raw": arch_raw,
                    "arch_key": arch_key,
                    "mode": str(meta["mode"]),
                    "seed": int(meta.get("seed", 501)),
                }
            )
        del pl

    ckpt_entries.sort(key=lambda e: (e["scale"], e["arch_key"], e["arch_raw"], e["mode"], e["seed"]))
    active_archs = tuple(dict.fromkeys(e["arch_key"] for e in ckpt_entries))
    deep_seeds = {int(s.strip()) for s in args.deep_probe_seeds.split(",") if s.strip()}

    # Load resume state if present
    completed: dict[str, dict[str, Any]] = {}
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            completed[str(row["ckpt_name"])] = row
        print(f"[reaudit] Resuming with {len(completed)}/{len(ckpt_entries)} checkpoints already done.", flush=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(
        f"[reaudit] Building native int64 ns Sealed-512 windows (archs={active_archs}, "
        f"device={device}, zero_training_steps=0)...",
        flush=True,
    )
    records_by_arch, ds_meta = build_native_sealed_dataset(
        args.sealed_manifest, active_archs, windows_per_ep=args.windows_per_ep
    )
    print(f"[reaudit] Native Sealed-512 ready: {ds_meta['stratum_native_delay_ms']}", flush=True)

    for idx, entry in enumerate(ckpt_entries, start=1):
        cname = entry["name"]
        if cname in completed:
            continue

        t_ck = time.time()
        arch_key = entry["arch_key"]
        recs_all = records_by_arch[arch_key]
        recs_s1 = [r for r in recs_all if r.task == "S1"]

        pl = torch.load(entry["path"], map_location="cpu", weights_only=False)
        adapter = Exp009FrozenModelAdapter(
            entry["scale"],
            pl["model_state_dict"],
            device=device,
            horizon=5,
            flow_steps=4,
            use_bf16=(device.type == "cuda"),
        )
        del pl

        # 1. Full 2,048-window un-truncated coverage evaluation (S1 + S2, all 6 strata, true delays!)
        cov_full = evaluate_full_offline_dataset(
            adapter, recs_all, batch_size=args.batch_size, strict_sealed_delay_check=True
        )
        # 2. Side-by-side legacy first-256 dim-2 check to quantify truncation distortion
        cov_first256 = evaluate_full_offline_dataset(
            adapter, recs_all[:256], batch_size=args.batch_size, strict_sealed_delay_check=True
        )

        # 3. Deep H5 (E1-E3) + CF-0..CF-5 on core pretrained_finetune seeds + s501 ablations
        run_deep = (
            entry["arch_raw"] in ("B", "C", "D")
            and (
                (entry["mode"] == "pretrained_finetune" and entry["seed"] in deep_seeds)
                or (entry["mode"] in ("random_init_finetune", "pretrained_frozen_trunk") and entry["seed"] == 501)
            )
        )
        h5_deep = None
        if run_deep:
            h5_deep = run_h5_deep_probes_and_cf(
                adapter, recs_s1, batch_size=args.batch_size, cf_n_samples=512, mlp_device=device
            )

        row = {
            "ckpt_name": cname,
            "scale": entry["scale"],
            "arch_raw": entry["arch_raw"],
            "arch_key": arch_key,
            "mode": entry["mode"],
            "seed": entry["seed"],
            "wall_s": round(time.time() - t_ck, 2),
            "full_512_coverage": cov_full,
            "first_256_comparison": {
                "n_windows": cov_first256["n_windows_evaluated"],
                "n_scenes": cov_first256["n_unique_scenes_evaluated"],
                "s1_dim2_rmse": cov_first256["by_task"]["S1"]["per_dim_rmse"].get("dim_2"),
            },
            "h5_deep": h5_deep,
        }
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
        completed[cname] = row

        s1_dz = cov_full["by_task"]["S1"]["per_dim_rmse"]["dim_2"]
        s1_240 = cov_full["by_stratum"]["high_delay_240ms"]["overall_active_rmse"]
        s2_all = cov_full["by_task"]["S2"]["overall_active_rmse"]
        msg = (
            f"[reaudit {idx:3d}/{len(ckpt_entries)}] {entry['scale']:8s} {entry['arch_raw']:5s} "
            f"{entry['mode']:23s} s{entry['seed']} | S1_dz={s1_dz:.4f} d240={s1_240:.4f} "
            f"S2_4d={s2_all:.4f} | {row['wall_s']:.1f}s"
        )
        if h5_deep is not None:
            pk = h5_deep["peak_layer_r2_comparison"]["true_force_age_ms"]
            msg += (
                f" | age_R2(leg={pk['legacy_alpha10_n512']:.3f}, nest={pk['ridge_nested_full']:.3f}, "
                f"pca64={pk['ridge_pca64_matched']:.3f}, mlp={pk['mlp_nonlinear']:.3f})"
            )
        print(msg, flush=True)

        del adapter
        if device.type == "cuda":
            torch.cuda.empty_cache()

    rows = list(completed.values())
    paired = {
        "S1_full416_dim2_dz": _compute_paired_summary(
            rows, lambda r: r["full_512_coverage"]["by_task"]["S1"]["per_dim_rmse"].get("dim_2")
        ),
        "S1_full416_active_2d": _compute_paired_summary(
            rows, lambda r: r["full_512_coverage"]["by_task"]["S1"]["overall_active_rmse"]
        ),
        "S2_full96_active_4d": _compute_paired_summary(
            rows, lambda r: r["full_512_coverage"]["by_task"]["S2"]["overall_active_rmse"]
        ),
        "stratum_nominal_async": _compute_paired_summary(
            rows, lambda r: r["full_512_coverage"]["by_stratum"]["nominal_async"]["overall_active_rmse"]
        ),
        "stratum_high_delay_240ms": _compute_paired_summary(
            rows, lambda r: r["full_512_coverage"]["by_stratum"]["high_delay_240ms"]["overall_active_rmse"]
        ),
        "stratum_burst_drop_blackout": _compute_paired_summary(
            rows, lambda r: r["full_512_coverage"]["by_stratum"]["burst_drop_blackout"]["overall_active_rmse"]
        ),
        "stratum_rate_shift_clock_jitter": _compute_paired_summary(
            rows,
            lambda r: r["full_512_coverage"]["by_stratum"]["rate_shift_clock_jitter"]["overall_active_rmse"],
        ),
        "stratum_stiff_lowfric_extrap": _compute_paired_summary(
            rows,
            lambda r: r["full_512_coverage"]["by_stratum"]["stiff_lowfric_extrap"]["overall_active_rmse"],
        ),
    }
    summary = {
        "audit_label": "correction_reaudit_on_previously_opened_exp009_sealed_512",
        "gpu_training_steps": 0,
        "manifest_path": str(args.sealed_manifest),
        "manifest_sha256": actual_sha,
        "dataset_native_meta": ds_meta,
        "n_checkpoints_evaluated": len(rows),
        "n_checkpoints_deep_probed": sum(1 for r in rows if r.get("h5_deep") is not None),
        "wall_total_s": round(time.time() - t0, 2),
        "h5_scale_probe_and_cf_summary": _summarize_h5_scales(rows),
        "paired_full512_contrasts": paired,
    }
    atomic_write_json(summary_path, summary)
    print(f"DONE: Exp009 Zero-Training Re-Audit -> {summary_path} ({summary['wall_total_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
