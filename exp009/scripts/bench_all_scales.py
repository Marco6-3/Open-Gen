"""Comprehensive 4-scale x 3-architecture RTX A6000 benchmark for Open-Gen Exp009.

Measures for (medium 2.08M, xl_15m 17.3M, xl_30m 32.7M, xxl_100m 97.3M) x (B, C, D) x bs:
  - Total & per-subsystem parameter counts
  - Peak allocated & reserved VRAM (MiB) under BF16 autocast
  - steps/s and samples/s (comparing original _collate vs PrestackedPoolTensorCache)
  - Exact cache equivalence (max_abs_diff vs exp008.gpu_runner._collate)
  - Single-sample (bs=1) inference latency p50 / p95 ms (flow_steps=4)
  - Background-sampled nvidia-smi GPU utilization, memory utilization, power (W), temp (C)
  - Analytic MACs (estimate_macs) & estimated training TFLOPs/step
  - Projected wall-clock time for 1,500-step pretrain + 500-step finetune
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS))

import opengen_lab.gen_core as core
from exp008.gpu_runner import (
    _collate,
    _measure_inference_latency,
    make_scaled_gen_config,
)
from exp008.mujoco_3d_closed_loop import build_real_mujoco_training_pools, estimate_macs
from exp008.timing_3d import AB_LIVE_CAP, C_LIVE_CAP
from exp009.scripts.tensor_cache import (
    PrestackedPoolTensorCache,
    atomic_write_json,
    count_params_by_subsystem,
    verify_cache_equivalence,
)

SCALES = ("medium", "xl_15m", "xl_30m", "xxl_100m")
REPS = (
    ("B", "B_window_20hz_causal_agg", AB_LIVE_CAP),
    ("C", "C_native_async_timestamps", C_LIVE_CAP),
    ("D", "D_order_only_erased_intervals", C_LIVE_CAP),
)


class NvidiaSmiSampler:
    """Samples GPU util, memory util, power (W), and temp (C) in a background thread."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: list[dict[str, float]] = []
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,power.draw,temperature.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=3.0).strip().splitlines()[0]
                parts = [float(x.strip()) for x in out.split(",")]
                self.samples.append({
                    "gpu_util_pct": parts[0],
                    "mem_util_pct": parts[1],
                    "power_w": parts[2],
                    "temp_c": parts[3],
                    "mem_used_mib": parts[4],
                })
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if not self.samples:
            return {}
        return {
            "gpu_util_mean_pct": round(float(np.mean([s["gpu_util_pct"] for s in self.samples])), 1),
            "gpu_util_max_pct": round(float(np.max([s["gpu_util_pct"] for s in self.samples])), 1),
            "mem_util_mean_pct": round(float(np.mean([s["mem_util_pct"] for s in self.samples])), 1),
            "power_mean_w": round(float(np.mean([s["power_w"] for s in self.samples])), 1),
            "temp_max_c": round(float(np.max([s["temp_c"] for s in self.samples])), 1),
            "n_samples": len(self.samples),
        }


def bench_one(
    *,
    scale: str,
    rep_short: str,
    rep_name: str,
    seq_len: int,
    pool_items: list[dict[str, Any]],
    device: torch.device,
    batch_size: int,
    n_warmup: int = 8,
    n_steps: int = 50,
    compare_collate: bool = False,
) -> dict[str, Any]:
    cfg = make_scaled_gen_config(scale, horizon=5)
    try:
        torch.manual_seed(501)
        torch.cuda.manual_seed_all(501)
        model = core.build_lab_gen_model(cfg).to(device)
        param_breakdown = count_params_by_subsystem(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
        cache = PrestackedPoolTensorCache(cfg, pool_items, device, on_gpu=True)
        rng = random.Random(501)
        model.train()

        # Warmup
        for _ in range(n_warmup):
            idxs = [rng.randrange(len(pool_items)) for _ in range(batch_size)]
            b, _, _ = cache.gather(idxs)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = core.compute_opengen_training_loss(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        sampler = NvidiaSmiSampler(interval_s=0.25)
        sampler.start()
        t0 = time.perf_counter()
        last_loss = 0.0
        for _ in range(n_steps):
            idxs = [rng.randrange(len(pool_items)) for _ in range(batch_size)]
            b, _, _ = cache.gather(idxs)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = core.compute_opengen_training_loss(model, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.detach().item())
        torch.cuda.synchronize(device)
        dt_cache = time.perf_counter() - t0
        gpu_stats = sampler.stop()

        peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        peak_resv_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 1)
        sps_cache = n_steps / max(dt_cache, 1e-6)

        collate_sps = None
        if compare_collate:
            n_col = min(25, n_steps)
            t1 = time.perf_counter()
            for _ in range(n_col):
                items = [pool_items[rng.randrange(len(pool_items))] for _ in range(batch_size)]
                b, _ = _collate(cfg, items, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = core.compute_opengen_training_loss(model, b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            torch.cuda.synchronize(device)
            collate_sps = round(n_col / max(time.perf_counter() - t1, 1e-6), 2)

        lat = _measure_inference_latency(model, cfg, seq_len=seq_len, device=device, n_iters=30)
        macs = estimate_macs(cfg, seq_len=seq_len)
        # Training FLOPs ~= 2 (fwd MAC->FLOP) * 3 (fwd+bwd) = 6 * MACs * batch_size
        train_tflops_per_step = round((6.0 * macs["total_macs_m"] * 1e6 * batch_size) / 1e12, 4)

        del model, opt, cache
        torch.cuda.empty_cache()

        return {
            "ok": True,
            "scale": scale,
            "rep": rep_short,
            "rep_name": rep_name,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "parameters": param_breakdown["total"],
            "param_breakdown": param_breakdown,
            "measured_steps": n_steps,
            "wall_s": round(dt_cache, 3),
            "steps_per_sec": round(sps_cache, 2),
            "samples_per_sec": round(sps_cache * batch_size, 1),
            "collate_steps_per_sec": collate_sps,
            "cache_speedup_x": round(sps_cache / collate_sps, 2) if collate_sps else None,
            "peak_vram_alloc_mib": peak_alloc_mib,
            "peak_vram_reserved_mib": peak_resv_mib,
            "final_loss": round(last_loss, 5),
            "latency_bs1_ms": lat,
            "macs": macs,
            "est_train_tflops_per_step": train_tflops_per_step,
            "achieved_est_tflops_s": round(train_tflops_per_step * sps_cache, 2),
            "gpu_telemetry": gpu_stats,
            "est_1500_ssl_min": round((1500.0 / sps_cache) / 60.0, 2),
            "est_500_ft_min": round((500.0 / sps_cache) / 60.0, 2),
        }
    except Exception as exc:
        torch.cuda.empty_cache()
        return {
            "ok": False,
            "scale": scale,
            "rep": rep_short,
            "batch_size": batch_size,
            "error": f"{type(exc).__name__}: {exc}"[:300],
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=Path(os.environ.get("EXP008_CACHE_DIR", r"C:\opengen_exp009\cache009")))
    parser.add_argument("--out-json", type=Path, default=WS / "exp009" / "benchmark_results.json")
    parser.add_argument("--cached-pools", type=Path, default=None)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    vram_total_mib = round(props.total_memory / (1024 ** 2), 1)

    print(f"[bench_all_scales] GPU={gpu_name} VRAM={vram_total_mib} MiB torch={torch.__version__} cuda={torch.version.cuda}", flush=True)

    # Build small representative pools for B, C, D (same episodes across all 3 reps)
    manifest = args.cache_dir / "datasets" / "stage2_2048" / "manifest.json"
    data_root = args.cache_dir / "datasets" / "stage2_2048"
    rep_names = tuple(r[1] for r in REPS)
    print("[bench_all_scales] Building representative B/C/D pools (128 S1 + 64 S2 x 6 windows)...", flush=True)
    pools, pmeta = build_real_mujoco_training_pools(
        manifest,
        max_s1_episodes=128,
        max_s2_episodes=64,
        seed=501,
        windows_per_ep=6,
        horizon=5,
        data_root_override=data_root,
        reps=rep_names,
        split_name="train_seen",
    )

    # Verify PrestackedPoolTensorCache == _collate bit-for-bit
    cfg_check = make_scaled_gen_config("medium", horizon=5)
    equiv_diffs = {
        r_short: verify_cache_equivalence(cfg_check, pools[r_name], device, bs=16)
        for r_short, r_name, _ in REPS
    }
    print(f"[bench_all_scales] PrestackedPoolTensorCache max_abs_diff vs _collate: {equiv_diffs}", flush=True)

    # Check if p0 big_bench200.json exists to reference side-by-side
    p0_bench = Path(r"C:\opengen_exp009\out_p0_big\big_bench200.json")
    p0_summary = json.loads(p0_bench.read_text(encoding="utf-8")) if p0_bench.exists() else None

    rows: list[dict[str, Any]] = []
    for scale in SCALES:
        for r_short, r_name, seq_len in REPS:
            b_list = (16, 32)
            for bs in b_list:
                n_st = args.steps if scale != "xxl_100m" else min(args.steps, 40)
                cmp_col = (r_short == "C" and bs == 32 and scale in ("medium", "xl_15m")) or (
                    r_short == "C" and bs == 16 and scale in ("xl_30m", "xxl_100m")
                )
                print(f"[bench] scale={scale} rep={r_short} bs={bs} steps={n_st} cmp_collate={cmp_col}...", flush=True)
                res = bench_one(
                    scale=scale,
                    rep_short=r_short,
                    rep_name=r_name,
                    seq_len=seq_len,
                    pool_items=pools[r_name],
                    device=device,
                    batch_size=bs,
                    n_steps=n_st,
                    compare_collate=cmp_col,
                )
                rows.append(res)
                if res["ok"]:
                    print(
                        f"  -> {res['parameters']/1e6:.2f}M | {res['steps_per_sec']:.2f} st/s | "
                        f"{res['samples_per_sec']:.1f} samp/s | VRAM={res['peak_vram_alloc_mib']:.1f} MiB | "
                        f"lat_p50={res['latency_bs1_ms']['p50_ms']:.2f} ms | util={res['gpu_telemetry'].get('gpu_util_mean_pct')}%",
                        flush=True,
                    )
                else:
                    print(f"  -> FAILED: {res['error']}", flush=True)

    # Also compute iso-compute ratios C vs B per scale at bs=32 (or bs=16 fallback)
    iso_ratios: dict[str, Any] = {}
    for scale in SCALES:
        for bs in (32, 16):
            rb = next((x for x in rows if x["ok"] and x["scale"] == scale and x["rep"] == "B" and x["batch_size"] == bs), None)
            rc = next((x for x in rows if x["ok"] and x["scale"] == scale and x["rep"] == "C" and x["batch_size"] == bs), None)
            if rb and rc:
                iso_ratios[f"{scale}_bs{bs}"] = {
                    "wall_ratio_C_over_B": round(rb["steps_per_sec"] / max(rc["steps_per_sec"], 1e-6), 3),
                    "macs_ratio_C_over_B": round(rc["macs"]["total_macs_m"] / max(rb["macs"]["total_macs_m"], 1e-6), 3),
                    "recommended_B_iso_step_mult": round(min(4.0, max(1.0, rb["steps_per_sec"] / max(rc["steps_per_sec"], 1e-6))), 2),
                }

    report = {
        "timestamp_cst": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "gpu_name": gpu_name,
        "vram_total_mib": vram_total_mib,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "tf32_enabled": True,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "pool_meta": pmeta,
        "cache_equivalence_max_abs_diff": equiv_diffs,
        "iso_compute_ratios": iso_ratios,
        "p0_big_bench200_ref": p0_summary,
        "benchmarks": rows,
    }
    atomic_write_json(args.out_json, report)
    print(f"[bench_all_scales] Saved {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
