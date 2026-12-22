"""Fast contiguous tensor cache for Open-Gen Exp009 training pools & dynamics helpers.

Eliminates per-step Python ``np.stack`` + H2D copy overhead in ``exp008.gpu_runner._collate``
while producing bit-identical ``GenBatch`` tensors (verified against ``_collate``).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import opengen_lab.gen_core as core
from exp008.gpu_runner import _collate
from open_gen.gen_model import GenBatch, GenConfig


class PrestackedPoolTensorCache:
    """Pre-stacks a list of Exp008 window dicts into contiguous float32 tensors.

    Stores tensors on GPU (if VRAM permits) or pinned CPU memory so batch gathering
    is a pure ``index_select`` + zero-overhead ``pack_sensorimotor_batch``.
    """

    def __init__(
        self,
        cfg: GenConfig,
        items: list[dict[str, Any]],
        device: torch.device,
        *,
        on_gpu: bool = True,
    ) -> None:
        if not items:
            raise ValueError("PrestackedPoolTensorCache requires non-empty items.")
        self.cfg = cfg
        self.n = len(items)
        self.device = device
        self.on_gpu = bool(on_gpu and device.type == "cuda")
        store_dev = device if self.on_gpu else torch.device("cpu")

        toks = np.stack([it["toks"] for it in items]).astype(np.float32, copy=False)
        times_s = np.stack([it["times_s"] for it in items]).astype(np.float32, copy=False)
        pnow = np.stack([it["pnow"] for it in items]).astype(np.float32, copy=False)
        t_dec = np.array([[it["t_decide_s"]] for it in items], dtype=np.float32)
        tgt = np.stack([it["tgt"] for it in items]).astype(np.float32, copy=False)
        delays = np.array([it["delay_s"] for it in items], dtype=np.float32)
        if "future_contact_tgt" in items[0]:
            fut = np.stack([it["future_contact_tgt"] for it in items]).astype(np.float32, copy=False)
        else:
            fut = np.zeros((self.n, 2), dtype=np.float32)

        def _mk(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(np.ascontiguousarray(arr))
            if self.on_gpu:
                return t.to(store_dev, non_blocking=False)
            return t

        self.toks = _mk(toks)
        self.times_s = _mk(times_s)
        self.pnow = _mk(pnow).unsqueeze(1)
        self.qts = _mk(t_dec)
        self.tgt = _mk(tgt).unsqueeze(1)
        self.delays = _mk(delays)
        self.future_contact_tgt = _mk(fut)

        self.is_s1 = np.array([it.get("task", "S1") == "S1" for it in items], dtype=bool)
        self.n_s1 = int(self.is_s1.sum())
        self.n_s2 = self.n - self.n_s1

        # Precompute shared constant embodiment tensors on target device to skip CPU->GPU every step
        emb_f, ch_val, act_val = core.build_embodiment_tensor(cfg, core.DEFAULT_GRIPPER, device=device)
        self._emb_f = emb_f
        self._ch_val = ch_val
        self._act_val = act_val

        # Fast-index cache for reflex targets if present
        if "reflex_tgt" in items[0]:
            self.reflex_tgt: torch.Tensor | None = _mk(
                np.stack([it["reflex_tgt"] for it in items]).astype(np.float32, copy=False)
            )
        else:
            self.reflex_tgt = None

    def gather(self, indices: list[int] | torch.Tensor) -> tuple[GenBatch, torch.Tensor, torch.Tensor]:
        if isinstance(indices, torch.Tensor):
            idx = indices.to(self.toks.device, dtype=torch.long)
        else:
            idx = torch.tensor(indices, dtype=torch.long, device=self.toks.device)
        b = int(idx.numel())
        obs = self.toks.index_select(0, idx)
        ts = self.times_s.index_select(0, idx)
        pnow = self.pnow.index_select(0, idx)
        qts = self.qts.index_select(0, idx)
        tgt = self.tgt.index_select(0, idx)
        delays = self.delays.index_select(0, idx)
        fut = self.future_contact_tgt.index_select(0, idx)
        ref = self.reflex_tgt.index_select(0, idx) if self.reflex_tgt is not None else None

        if not self.on_gpu and self.device.type == "cuda":
            obs = obs.to(self.device, non_blocking=True)
            ts = ts.to(self.device, non_blocking=True)
            pnow = pnow.to(self.device, non_blocking=True)
            qts = qts.to(self.device, non_blocking=True)
            tgt = tgt.to(self.device, non_blocking=True)
            delays = delays.to(self.device, non_blocking=True)
            fut = fut.to(self.device, non_blocking=True)
            if ref is not None:
                ref = ref.to(self.device, non_blocking=True)

        dev = self.device
        t_p = obs.shape[1]
        pick_idx = [0, min(1, t_p - 1)]
        frame_seq = core.render_topdown_rgb_8x8(obs[:, pick_idx])
        frame_times = ts[:, pick_idx].contiguous()
        n_f = frame_seq.shape[1]
        camera_ids = (torch.arange(n_f, device=dev) % 2).unsqueeze(0).expand(b, -1).contiguous()
        is_wrist = (camera_ids == 1).contiguous()
        extrinsics = torch.zeros(b, n_f, self.cfg.vision.extrinsic_dim, device=dev)
        extrinsics[:, :, 0] = 1.0
        a = self.cfg.action_space
        p = self.cfg.proprio
        proprio_fast = pnow.unsqueeze(2).expand(b, 1, a.execute_steps, p.fast_dim).contiguous()
        pref = torch.zeros(b, 1, a.prefix_steps, a.dim, dtype=torch.float32, device=dev)
        if ref is None:
            ref = torch.zeros(b, 1, a.execute_steps, a.dim, device=dev)

        batch = GenBatch(
            frames=frame_seq.contiguous(),
            frame_timestamps=frame_times,
            camera_ids=camera_ids,
            is_wrist=is_wrist,
            extrinsics=extrinsics,
            proprio_features=obs.contiguous(),
            proprio_timestamps=ts.contiguous(),
            proprio_fast=proprio_fast,
            text_embeddings=torch.zeros(b, 1, self.cfg.text_embed_dim, device=dev),
            text_timestamps=ts[:, :1].contiguous(),
            text_target_ids=torch.zeros(b, 1, dtype=torch.long, device=dev),
            embodiment_features=self._emb_f.unsqueeze(0).expand(b, -1).contiguous(),
            channel_valid=self._ch_val.unsqueeze(0).expand(b, -1).contiguous(),
            action_valid=self._act_val.unsqueeze(0).expand(b, -1).contiguous(),
            action_timestamps=qts.contiguous(),
            action_targets=tgt.contiguous(),
            action_prefix=pref,
            action_query_valid=torch.ones(b, 1, dtype=torch.bool, device=dev),
            reflex_target=ref.contiguous(),
        )
        return batch, delays, fut

    def memory_bytes(self) -> int:
        total = 0
        for attr in ("toks", "times_s", "pnow", "qts", "tgt", "delays", "future_contact_tgt", "reflex_tgt"):
            t = getattr(self, attr, None)
            if torch.is_tensor(t):
                total += t.numel() * t.element_size()
        return total


def verify_cache_equivalence(
    cfg: GenConfig,
    items: list[dict[str, Any]],
    device: torch.device,
    *,
    bs: int = 16,
) -> float:
    """Verify exact numerical equivalence (max_abs_diff == 0.0) vs exp008._collate."""
    sub = items[: min(bs, len(items))]
    b_ref, d_ref = _collate(cfg, sub, device)
    cache = PrestackedPoolTensorCache(cfg, sub, device, on_gpu=(device.type == "cuda"))
    b_new, d_new, _ = cache.gather(list(range(len(sub))))
    max_diff = float((d_ref - d_new).abs().max().item())
    for field_name in (
        "frames",
        "frame_timestamps",
        "proprio_features",
        "proprio_timestamps",
        "proprio_fast",
        "embodiment_features",
        "action_timestamps",
        "action_targets",
        "action_prefix",
        "reflex_target",
    ):
        t_ref = getattr(b_ref, field_name)
        t_new = getattr(b_new, field_name)
        diff = float((t_ref - t_new).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def should_stop(deadline_epoch: float | None, stop_flag_path: Path | None = None) -> tuple[bool, str]:
    if deadline_epoch is not None and time.time() >= deadline_epoch:
        return True, f"deadline_epoch_reached ({time.time():.0f} >= {deadline_epoch:.0f})"
    flag = stop_flag_path or Path(os.environ.get("EXP009_STOP_FLAG", r"C:\opengen_exp009\STOP_NOW.flag"))
    if flag.exists():
        return True, f"stop_flag_present ({flag})"
    return False, ""


def set_all_seeds(seed: int, device: torch.device | None = None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device is not None and device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def count_params_by_subsystem(model: nn.Module) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in ("vision", "proprio", "language", "embodiment", "trunk", "expert", "adapter", "reflex", "world_head"):
        sub = getattr(model, name, None)
        if sub is not None:
            out[name] = int(sum(p.numel() for p in sub.parameters()))
    out["total"] = int(sum(p.numel() for p in model.parameters()))
    out["other"] = out["total"] - sum(v for k, v in out.items() if k != "total")
    return out
