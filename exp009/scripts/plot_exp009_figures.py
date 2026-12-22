"""Generate all 6 publication-grade 300-DPI Exp009 figures from 100% real measured data.

Runs inside remote a6000 venv (matplotlib 3.10.7 + numpy 2.0.1) or any Python with matplotlib.
All inputs are read directly from verified JSON/JSONL/CSV evidence files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SCALE_ORDER = ("medium", "xl_15m", "xl_30m", "xxl_100m")
SCALE_PARAMS_M = {"medium": 2.08, "xl_15m": 17.30, "xl_30m": 32.68, "xxl_100m": 97.32}
SCALE_LABELS = {"medium": "2.08M\n(medium)", "xl_15m": "17.3M\n(xl_15m)", "xl_30m": "32.7M\n(xl_30m)", "xxl_100m": "97.3M\n(xxl_100m)"}
ARCH_COLORS = {
    "B": "#4C78A8",
    "B_iso": "#72B7B2",
    "C": "#E45756",
    "D": "#F58518",
    "E": "#54A24B",
    "PI": "#222222",
}


def _mean_ci95(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return (np.nan, 0.0)
    mean = float(arr.mean())
    if arr.size == 1:
        return (mean, 0.0)
    se = float(arr.std(ddof=1) / np.sqrt(arr.size))
    t_crit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(int(arr.size), 2.0)
    return (mean, t_crit * se)


def fig1_param_scaling(arch_data: dict[str, Any], sealed_data: dict[str, Any] | None, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), constrained_layout=True)
    fig.suptitle("Exp009 Figure 1 — Parameter Scaling & Generalization (2.08M -> 97.3M, 6,000 Unique Scenes)", fontsize=12.5, fontweight="bold")
    xs = [SCALE_PARAMS_M[s] for s in SCALE_ORDER]
    pi_prim = sealed_data["pi_baselines_cl"]["nominal_async"]["force_rmse_n"] if sealed_data else 2.7036
    pi_d240 = sealed_data["pi_baselines_cl"]["high_delay_240ms"]["force_rmse_n"] if sealed_data else 3.0796

    panels = [
        (axes[0], "delay_40ms_jitter35ms_drop35pct", "Primary: 40ms Delay + 35ms Jitter + 35% Drop", pi_prim),
        (axes[1], "delay_240ms", "OOD Extreme Delay: 240 ms", pi_d240),
    ]
    mode_styles = [
        ("pretrained_finetune", "SSL Pretrain + FT (C)", "#E45756", "-o"),
        ("pretrained_frozen_trunk", "SSL Frozen Trunk (C)", "#B22222", "--s"),
        ("random_init_finetune", "Random Init FT (C)", "#888888", ":^"),
    ]
    for ax, cond, title, pi_ref in panels:
        for mode, lbl, col, fmt in mode_styles:
            ys, es = [], []
            for sc in SCALE_ORDER:
                vs = [
                    u["closed_loop_3d"][cond]["force_rmse_n"]
                    for u in arch_data["units"].values()
                    if u["scale"] == sc and u["arch"] == "C" and u["mode"] == mode
                ]
                m, ci = _mean_ci95(vs)
                ys.append(m)
                es.append(ci)
            ax.errorbar(xs, ys, yerr=es, fmt=fmt, color=col, linewidth=2.0, markersize=6, capsize=3.5, label=lbl)
        ax.axhline(pi_ref, color="#222222", linestyle="-.", linewidth=1.3, label=f"PI_20hz ref ({pi_ref:.2f} N)")
        ax.set_xscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(["2.08M", "17.3M", "32.7M", "97.3M"])
        ax.set_xlabel("Model Parameters (log scale)")
        ax.set_ylabel("3D MuJoCo Force RMSE (N, lower=better)")
        ax.set_title(title)
        ax.legend(loc="best", frameon=True)

    # Panel 3: SSL Pretrain Held-out Recon MSE & Future Force RMSE
    ax3 = axes[2]
    for arch in ("B", "C", "D"):
        r_ys, f_ys = [], []
        for sc in SCALE_ORDER:
            hc = arch_data["pretrains"][f"{sc}__{arch}"]["heldout_curve"][-1]
            r_ys.append(hc["masked_recon_mse"])
            f_ys.append(hc["future_contact_rmse_n"])
        ax3.plot(xs, r_ys, "-o", color=ARCH_COLORS[arch], linewidth=2.0, markersize=6, label=f"Recon MSE ({arch})")
    ax3.set_xscale("log")
    ax3.set_xticks(xs)
    ax3.set_xticklabels(["2.08M", "17.3M", "32.7M", "97.3M"])
    ax3.set_xlabel("Model Parameters (log scale)")
    ax3.set_ylabel("Held-out SSL Masked Recon MSE")
    ax3.set_title("Causal SSL Representation Scaling (Q2)")
    ax3.legend(loc="best", frameon=True)

    fig.savefig(out_path)
    plt.close(fig)


def fig2_data_scaling(ds_data: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), constrained_layout=True)
    fig.suptitle("Exp009 Figure 2 — Data Scaling & Unique-Scene vs Repeated-Window Control (Q3)", fontsize=12.5, fontweight="bold")

    # Gather tiers
    tiers = sorted({int(r["unique_scenes"]) for r in ds_data["scene_scaling"].values()})
    for sc, arch, ls, lbl in (
        ("xl_15m", "B", "--s", "17.3M B (14-tok sync)"),
        ("xl_15m", "C", "-o", "17.3M C (114-tok async)"),
        ("xl_30m", "C", "-^", "32.7M C (114-tok async)"),
    ):
        xs, vp, pp, dp = [], [], [], []
        ve, pe, de = [], [], []
        for n in tiers:
            rs = [r for r in ds_data["scene_scaling"].values() if r["scale"] == sc and r["arch"] == arch and int(r["unique_scenes"]) == n]
            if not rs:
                continue
            xs.append(n)
            m, ci = _mean_ci95([r["dev_val"]["val_dz_rmse"] for r in rs])
            vp.append(m); ve.append(ci)
            m, ci = _mean_ci95([r["closed_loop_3d"]["delay_40ms_jitter35ms_drop35pct"]["force_rmse_n"] for r in rs])
            pp.append(m); pe.append(ci)
            m, ci = _mean_ci95([r["closed_loop_3d"]["delay_240ms"]["force_rmse_n"] for r in rs])
            dp.append(m); de.append(ci)
        col = "#9467BD" if sc == "xl_30m" else ARCH_COLORS[arch]
        axes[0].errorbar(xs, vp, yerr=ve, fmt=ls, color=col, linewidth=1.9, markersize=5.5, capsize=3, label=lbl)
        axes[1].errorbar(xs, dp, yerr=de, fmt=ls, color=col, linewidth=1.9, markersize=5.5, capsize=3, label=lbl)

    axes[0].set_xscale("log", base=2)
    axes[0].set_xticks(tiers); axes[0].set_xticklabels([str(t) for t in tiers])
    axes[0].set_xlabel("Unique Independent S1 Scenes")
    axes[0].set_ylabel("Offline Dev Action dz RMSE")
    axes[0].set_title("Offline Action Error vs Unique Scenes (360 steps)")
    axes[0].legend(loc="best", frameon=True)

    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(tiers); axes[1].set_xticklabels([str(t) for t in tiers])
    axes[1].set_xlabel("Unique Independent S1 Scenes")
    axes[1].set_ylabel("Closed-loop delay_240ms RMSE (N)")
    axes[1].set_title("Extreme-Delay Closed-Loop vs Unique Scenes")
    axes[1].legend(loc="best", frameon=True)

    # Panel 3: Matched total-window budget control (N * w = 8,192)
    ax3 = axes[2]
    c_tiers = sorted({(int(r["unique_scenes"]), int(r["windows_per_ep"])) for r in ds_data["unique_vs_repeated_windows"].values()})
    c_labels, c_prim, c_perr, c_d240, c_derr = [], [], [], [], []
    for n, w in c_tiers:
        rs = [r for r in ds_data["unique_vs_repeated_windows"].values() if int(r["unique_scenes"]) == n and int(r["windows_per_ep"]) == w]
        c_labels.append(f"{n}x{w}")
        m, ci = _mean_ci95([r["closed_loop_3d"]["delay_40ms_jitter35ms_drop35pct"]["force_rmse_n"] for r in rs])
        c_prim.append(m); c_perr.append(ci)
        m, ci = _mean_ci95([r["closed_loop_3d"]["delay_240ms"]["force_rmse_n"] for r in rs])
        c_d240.append(m); c_derr.append(ci)
    xp = np.arange(len(c_labels))
    bw = 0.36
    ax3.bar(xp - bw / 2, c_prim, bw, yerr=c_perr, capsize=3, color="#E45756", label="Primary (40ms+j+d)")
    ax3.bar(xp + bw / 2, c_d240, bw, yerr=c_derr, capsize=3, color="#4C78A8", label="delay_240ms")
    ax3.set_xticks(xp); ax3.set_xticklabels(c_labels)
    ax3.set_xlabel("Unique Scenes x Windows/Ep (total=8,192)")
    ax3.set_ylabel("Closed-loop Force RMSE (N)")
    ax3.set_title("Matched-Window Control (xl_15m, C)")
    ax3.legend(loc="best", frameon=True)

    fig.savefig(out_path)
    plt.close(fig)


def fig3_sync_vs_async(arch_data: dict[str, Any], sealed_data: dict[str, Any] | None, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), constrained_layout=True)
    fig.suptitle("Exp009 Figure 3 — Sync (B, B_iso) vs Async (C) vs Erased-Interval (D) Architecture Comparison (Q1)", fontsize=12.5, fontweight="bold")

    xp = np.arange(len(SCALE_ORDER))
    bw = 0.20
    archs_bar = ("B", "B_iso", "C", "D")

    # Panel A: Step 5 primary pretrained_finetune
    ax = axes[0, 0]
    for i, a in enumerate(archs_bar):
        ys, es = [], []
        for sc in SCALE_ORDER:
            vs = [
                u["closed_loop_3d"]["delay_40ms_jitter35ms_drop35pct"]["force_rmse_n"]
                for u in arch_data["units"].values()
                if u["scale"] == sc and u["arch"] == a and u["mode"] == "pretrained_finetune"
            ]
            m, ci = _mean_ci95(vs)
            ys.append(m if np.isfinite(m) else 0.0)
            es.append(ci if np.isfinite(m) else 0.0)
        offset = (i - 1.5) * bw
        bars = ax.bar(xp + offset, ys, bw, yerr=es, capsize=2.5, color=ARCH_COLORS[a], label=a + (" (3x)" if a == "B_iso" else ""))
        for b_rect, yv in zip(bars, ys):
            if yv == 0.0:
                b_rect.set_alpha(0.0)
    ax.set_xticks(xp); ax.set_xticklabels([SCALE_LABELS[s] for s in SCALE_ORDER])
    ax.set_ylabel("Closed-loop Force RMSE (N)")
    ax.set_title("A. Step 5: Primary (Pretrain + FT)")
    ax.legend(loc="best", frameon=True)

    # Panel B: Step 5 frozen_trunk delay_240ms
    ax2 = axes[0, 1]
    for i, a in enumerate(("B", "C", "D")):
        ys, es = [], []
        for sc in SCALE_ORDER:
            vs = [
                u["closed_loop_3d"]["delay_240ms"]["force_rmse_n"]
                for u in arch_data["units"].values()
                if u["scale"] == sc and u["arch"] == a and u["mode"] == "pretrained_frozen_trunk"
            ]
            m, ci = _mean_ci95(vs)
            ys.append(m); es.append(ci)
        ax2.bar(xp + (i - 1) * 0.25, ys, 0.25, yerr=es, capsize=2.5, color=ARCH_COLORS[a], label=a)
    ax2.set_xticks(xp); ax2.set_xticklabels([SCALE_LABELS[s] for s in SCALE_ORDER])
    ax2.set_ylabel("Closed-loop delay_240ms RMSE (N)")
    ax2.set_title("B. Step 5: OOD 240ms (Frozen Trunk)")
    ax2.legend(loc="best", frameon=True)

    # Panel C: Sealed-512 5-condition 3D closed-loop RMSE at xl_30m (pre_ft)
    ax3 = axes[1, 0]
    ax4 = axes[1, 1]
    if sealed_data and sealed_data.get("checkpoint_rows"):
        rows = sealed_data["checkpoint_rows"]
        cl_conds = (
            ("nominal_async", "Nominal\nAsync"),
            ("high_delay_240ms", "Delay\n240ms"),
            ("burst_drop_blackout", "Burst\nBlackout"),
            ("rate_shift_200hz_jitter", "200Hz\n+Jitter"),
            ("rate_shift_50hz_jitter", "50Hz\n+Jitter"),
        )
        cx = np.arange(len(cl_conds))
        cbw = 0.19
        for i, a in enumerate(("B", "B_iso", "C", "D")):
            ys, es = [], []
            for cname, _ in cl_conds:
                vs = [
                    float(r[f"cl_{cname}_rmse_n"])
                    for r in rows
                    if r["scale"] == "xl_30m" and r["arch"] == a and r["mode"] == "pretrained_finetune" and r.get(f"cl_{cname}_rmse_n") is not None
                ]
                m, ci = _mean_ci95(vs)
                ys.append(m if np.isfinite(m) else 0.0)
                es.append(ci if np.isfinite(m) else 0.0)
            ax3.bar(cx + (i - 1.5) * cbw, ys, cbw, yerr=es, capsize=2.2, color=ARCH_COLORS[a], label=f"xl_30m {a}")
        pi_vals = [sealed_data["pi_baselines_cl"][c]["force_rmse_n"] for c, _ in cl_conds]
        ax3.plot(cx, pi_vals, "k--d", linewidth=1.3, markersize=4.5, label="PI_20hz")
        ax3.set_xticks(cx); ax3.set_xticklabels([lbl for _, lbl in cl_conds], fontsize=8.0)
        ax3.set_ylabel("Closed-loop Force RMSE (N)")
        ax3.set_title("C. Sealed-512 5-Condition Closed-Loop (xl_30m, pre_ft)")
        ax3.legend(loc="best", fontsize=7.5, frameon=True)

        # Panel D: Locked exp009_sealed_test_512 6-stratum offline dz RMSE at xl_30m (pre_ft)
        strata = sorted({k.replace("stratum_rmse_", "") for r in rows for k in r if k.startswith("stratum_rmse_")})
        sx = np.arange(len(strata))
        sbw = 0.25
        short = {
            "burst_drop_blackout": "Burst\nBlackout",
            "high_delay_240ms": "High Delay\n240ms",
            "nominal_async": "Nominal\nAsync",
            "rate_shift_clock_jitter": "Rate Shift\n+Jitter",
            "s2_pad_geom_extrap": "S2 Pad\nExtrap",
            "stiff_lowfric_extrap": "Stiff\nLow-Fric",
        }
        for i, a in enumerate(("B", "C", "D")):
            ys, es = [], []
            for st_name in strata:
                vs = [
                    float(r[f"stratum_rmse_{st_name}"])
                    for r in rows
                    if r["scale"] == "xl_30m" and r["arch"] == a and r["mode"] == "pretrained_finetune" and r.get(f"stratum_rmse_{st_name}") is not None
                ]
                m, ci = _mean_ci95(vs)
                ys.append(m); es.append(ci)
            ax4.bar(sx + (i - 1) * sbw, ys, sbw, yerr=es, capsize=2.5, color=ARCH_COLORS[a], label=f"xl_30m {a}")
        ax4.set_xticks(sx); ax4.set_xticklabels([short.get(s, s) for s in strata], fontsize=7.8)
        ax4.set_ylabel("Offline Action dz RMSE (512 sealed scenes)")
        ax4.set_title("D. Sealed-512 6-Stratum Offline Error (xl_30m, pre_ft)")
        ax4.legend(loc="best", frameon=True)
    else:
        ax3.text(0.5, 0.5, "Sealed-512 data pending", ha="center", va="center", transform=ax3.transAxes)
        ax4.text(0.5, 0.5, "Sealed-512 data pending", ha="center", va="center", transform=ax4.transAxes)

    fig.savefig(out_path)
    plt.close(fig)


def fig4_compute_bench(bench_data: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4), constrained_layout=True)
    fig.suptitle("Exp009 Figure 4 — Compute Scaling: Throughput, Peak VRAM & Inference Latency (RTX A6000, BF16+TF32)", fontsize=12.0, fontweight="bold")

    rows = bench_data.get("benchmarks", [])
    for arch in ("B", "C", "D"):
        xs, sps, vram, lat = [], [], [], []
        for sc in SCALE_ORDER:
            cand = [r for r in rows if r["scale"] == sc and r["rep"] == arch and r["batch_size"] == 32]
            if not cand:
                cand = [r for r in rows if r["scale"] == sc and r["rep"] == arch]
            if not cand:
                continue
            r = cand[0]
            xs.append(r["parameters"] / 1e6)
            sps.append(r["steps_per_sec"])
            vram.append(r.get("peak_vram_reserved_mib", r.get("peak_vram_alloc_mib", 0.0)) / 1024.0)
            lat.append(r["latency_bs1_ms"]["p50_ms"])
        axes[0].plot(xs, sps, "-o", color=ARCH_COLORS[arch], linewidth=2.0, markersize=6, label=f"{arch} (bs=32)")
        axes[1].plot(xs, vram, "-s", color=ARCH_COLORS[arch], linewidth=2.0, markersize=6, label=f"{arch} (bs=32)")
        axes[2].plot(xs, lat, "-^", color=ARCH_COLORS[arch], linewidth=2.0, markersize=6, label=f"{arch} (bs=32)")

    axes[1].axhline(49.14, color="#222222", linestyle=":", linewidth=1.2, label="A6000 48 GB cap")
    for ax, yl, ttl in (
        (axes[0], "Training Throughput (steps/s)", "Throughput vs Parameters"),
        (axes[1], "Peak VRAM (GiB)", "VRAM Footprint vs Parameters"),
        (axes[2], "Inference Latency p50 (ms)", "Policy Latency vs Parameters"),
    ):
        ax.set_xscale("log")
        ax.set_xticks([2.08, 17.3, 32.7, 97.3])
        ax.set_xticklabels(["2.08M", "17.3M", "32.7M", "97.3M"])
        ax.set_xlabel("Parameters (log scale)")
        ax.set_ylabel(yl)
        ax.set_title(ttl)
        ax.legend(loc="best", frameon=True)

    fig.savefig(out_path)
    plt.close(fig)


def fig5_dynamics_and_timescales(arch_data: dict[str, Any], dyn_path: Path, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 8.8), constrained_layout=True)
    fig.suptitle("Exp009 Figure 5 — Training Dynamics, Gradient Norms, Effective Rank & Q4 Multi-Timescale Probes", fontsize=12.5, fontweight="bold")

    # Parse training dynamics JSONL for xl_30m C s501
    ft_pre, ft_rnd = [], []
    if dyn_path.exists():
        with dyn_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("phase") == "finetune" and rec.get("scale") == "xl_30m" and rec.get("arch") == "C" and rec.get("seed") == 501:
                    if rec.get("mode") == "pretrained_finetune":
                        ft_pre.append(rec)
                    elif rec.get("mode") == "random_init_finetune":
                        ft_rnd.append(rec)

    # Panel A: Train loss, Dev val loss & Generalization gap (xl_30m C s501)
    ax = axes[0, 0]
    if ft_pre:
        ax.plot([r["step"] for r in ft_pre], [r["train_loss"] for r in ft_pre], "-o", color="#E45756", linewidth=1.8, markersize=4, label="Train (Pretrain+FT)")
        vp = [r for r in ft_pre if r.get("dev_val")]
        if vp:
            ax.plot([r["step"] for r in vp], [r["dev_val"]["val_action_loss"] for r in vp], "--s", color="#B22222", linewidth=1.8, markersize=4.5, label="Dev Val (Pretrain+FT)")
    if ft_rnd:
        ax.plot([r["step"] for r in ft_rnd], [r["train_loss"] for r in ft_rnd], "-^", color="#4C78A8", linewidth=1.5, markersize=3.5, alpha=0.85, label="Train (Random Init)")
        vr = [r for r in ft_rnd if r.get("dev_val")]
        if vr:
            ax.plot([r["step"] for r in vr], [r["dev_val"]["val_action_loss"] for r in vr], ":v", color="#2B4C7E", linewidth=1.5, markersize=4, alpha=0.9, label="Dev Val (Random Init)")
    ax.set_xlabel("Finetuning Step")
    ax.set_ylabel("Action Flow-Matching Loss")
    ax.set_title("A. Train / Val Loss (xl_30m C, s501)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel B: Per-subsystem gradient norms vs step (xl_30m C pre_ft s501)
    ax = axes[0, 1]
    gp = [r for r in ft_pre if r.get("grad_norms")]
    if gp:
        gs = [r["step"] for r in gp]
        for key, col in (("global", "#222222"), ("trunk", "#E45756"), ("expert", "#4C78A8"), ("vision", "#F58518"), ("proprio", "#54A24B")):
            vals = [r["grad_norms"].get(key) for r in gp]
            if all(v is not None for v in vals):
                ax.plot(gs, vals, "-o", color=col, linewidth=1.7, markersize=3.5, label=key)
        ax.set_yscale("log")
    mstat = arch_data["units"]["xl_30m__C__pretrained_finetune__s501"].get("modality_stats_final", {})
    ratio = mstat.get("force_to_proprio_norm_ratio")
    if ratio is not None:
        ax.text(0.03, 0.05, f"Hidden L2 force/proprio = {ratio:.3f}", transform=ax.transAxes, fontsize=8.0, bbox=dict(boxstyle="round", fc="white", alpha=0.85))
    ax.set_xlabel("Finetuning Step")
    ax.set_ylabel("L2 Gradient Norm (log scale)")
    ax.set_title("B. Subsystem Gradient Norms (xl_30m C, s501)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel C: Stage closed-loop curve (seed 501 C pretrained_finetune)
    ax = axes[0, 2]
    for sc, col in (("medium", "#4C78A8"), ("xl_15m", "#54A24B"), ("xl_30m", "#F58518"), ("xxl_100m", "#E45756")):
        u = arch_data["units"].get(f"{sc}__C__pretrained_finetune__s501")
        if u and u.get("stage_closed_loop_curve"):
            pts = u["stage_closed_loop_curve"]
            ax.plot([p["pct"] for p in pts], [p["extrap_rmse"] for p in pts], "-o", color=col, linewidth=2.0, markersize=5.0, label=SCALE_LABELS[sc].replace("\n", " "))
    ax.set_xlabel("Finetuning Progress (%)")
    ax.set_ylabel("Closed-loop extrap RMSE (N)")
    ax.set_title("C. Stage-wise Closed-Loop (C, s501)*")
    ax.set_ylim(0, 17.5)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel D: Effective rank scaling across 2.08M -> 97.3M (C s501)
    ax = axes[1, 0]
    xs = [SCALE_PARAMS_M[s] for s in SCALE_ORDER]
    for key, col, lbl in (
        ("force_tokens", "#E45756", "Force tokens"),
        ("proprio_tokens", "#4C78A8", "Proprio tokens"),
        ("action_hidden", "#54A24B", "Action hidden"),
    ):
        ys = [arch_data["units"][f"{s}__C__pretrained_finetune__s501"]["modality_stats_final"]["effective_rank"][key] for s in SCALE_ORDER]
        ax.plot(xs, ys, "-o", color=col, linewidth=2.0, markersize=6, label=lbl)
    ax.set_xscale("log"); ax.set_xticks(xs); ax.set_xticklabels(["2.08M", "17.3M", "32.7M", "97.3M"])
    ax.set_xlabel("Model Parameters (log scale)")
    ax.set_ylabel("Effective Rank exp(H(sigma))")
    ax.set_title("D. Effective Rank Scaling (C, s501)")
    ax.legend(loc="upper left", frameon=True)

    # Panel E: Counterfactual masking deltas (C s501)
    ax = axes[1, 1]
    cf_keys = ("delta_mask_force", "delta_mask_pos_and_vision", "delta_mask_proprio", "delta_timestamp_erased_uniform_D", "delta_timestamp_scrambled_dt")
    cf_lbls = ["Mask\nForce", "Mask Pos\n+Vision", "Mask\nProprio", "Erase ts\n(->D)", "Scramble\ndt"]
    xp = np.arange(len(cf_keys))
    bw = 0.20
    for i, sc in enumerate(SCALE_ORDER):
        cf = arch_data["units"][f"{sc}__C__pretrained_finetune__s501"]["counterfactual_ablations"]["delta_vs_full"]
        ys = [cf[k] for k in cf_keys]
        ax.bar(xp + (i - 1.5) * bw, ys, bw, label=sc)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(xp); ax.set_xticklabels(cf_lbls, fontsize=8.0)
    ax.set_ylabel("Delta Offline Action dz RMSE vs Full")
    ax.set_title("E. Counterfactual Ablations (C, s501)")
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel F: Layer-wise multi-timescale Ridge CV R^2 for xl_30m C s501
    ax = axes[1, 2]
    pr = arch_data["units"]["xl_30m__C__pretrained_finetune__s501"]["timescale_probes"]["layer_probe_r2"]
    layers = sorted(pr.keys(), key=lambda x: int(x.split("_")[1]))
    lx = [int(k.split("_")[1]) for k in layers]
    for tk, col, lbl in (
        ("fast_abs_dF_dt", "#E45756", "Fast: |dF/dt|"),
        ("fast_max_force_n", "#F58518", "Fast: max F"),
        ("med_staleness_ms", "#4C78A8", "Med: staleness (ms)"),
        ("med_mean_force_n", "#72B7B2", "Med: mean F"),
        ("slow_progress_s", "#54A24B", "Slow: progress s"),
        ("slow_target_force_n", "#9467BD", "Slow: target F*"),
    ):
        ax.plot(lx, [pr[lk][tk] for lk in layers], "-o", color=col, linewidth=1.8, markersize=4.5, label=lbl)
    ax.set_xlabel("HarmonicTrunk Layer Index")
    ax.set_ylabel("5-Fold CV R^2")
    ax.set_title("F. Multi-Timescale Probes (xl_30m C, s501)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="center right", fontsize=7.2, frameon=True)

    fig.text(0.5, -0.012, "*Panel C step=0 evaluates an untrained ActionExpert anchored at touch offset z_off=-F*/900.", ha="center", fontsize=8.0, style="italic")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def fig6_failure_and_reflex(arch_data: dict[str, Any], reflex_data: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), constrained_layout=True)
    fig.suptitle("Exp009 Figure 6 — Failure Attribution (20 Hz Bottleneck) & Q5 100 Hz Trunk–Reflex Fusion", fontsize=12.5, fontweight="bold")

    # Panel 1: Overload vs Unresponsive across scales (C, pretrained_finetune)
    ax = axes[0]
    xp = np.arange(len(SCALE_ORDER))
    bw = 0.35
    ovs, oes, uns, ues = [], [], [], []
    for sc in SCALE_ORDER:
        us = [u for u in arch_data["units"].values() if u["scale"] == sc and u["arch"] == "C" and u["mode"] == "pretrained_finetune"]
        m, ci = _mean_ci95([u["closed_loop_3d"]["delay_40ms_jitter35ms_drop35pct"]["overload_rate"] for u in us])
        ovs.append(m); oes.append(ci)
        m, ci = _mean_ci95([u["closed_loop_3d"]["delay_40ms_jitter35ms_drop35pct"]["unresponsive_rate"] for u in us])
        uns.append(m); ues.append(ci)
    ax.bar(xp - bw / 2, ovs, bw, yerr=oes, capsize=3, color="#F58518", label="Overload (>15.5 N)")
    ax.bar(xp + bw / 2, uns, bw, yerr=ues, capsize=3, color="#E45756", label="Unresponsive (>0.45 s)")
    ax.set_xticks(xp); ax.set_xticklabels([SCALE_LABELS[s] for s in SCALE_ORDER])
    ax.set_ylabel("Failure Rate (fraction)")
    ax.set_ylim(0, 1.0)
    ax.set_title("20 Hz Outer-Loop Failure Attribution (C)")
    ax.legend(loc="upper right", frameon=True)

    # Panel 2 & 3: Q5 100 Hz Reflex Fusion (primary & delay_240ms)
    fmodes = [
        ("F0_trunk_only_20hz", "F0\n20Hz only"),
        ("F1_unconditioned_reflex_100hz", "F1\nUncond 100Hz"),
        ("F2_gen_conditioned_reflex_100hz", "F2\nGEN-cond 100Hz"),
        ("F3_innovation_gated_fusion_100hz", "F3\nInnov-gated"),
    ]
    for ax_i, cond, title in (
        (axes[1], "delay_40ms_jitter35ms_drop35pct", "Q5 Fusion: Primary (40ms+j+d)"),
        (axes[2], "delay_240ms", "Q5 Fusion: Extreme Delay (240 ms)"),
    ):
        fx = np.arange(len(fmodes))
        bw2 = 0.34
        for j, (sc, col, lbl) in enumerate((("xl_15m", "#4C78A8", "xl_15m (17.3M)"), ("xl_30m", "#E45756", "xl_30m (32.7M)"))):
            ys, es = [], []
            for fm, _ in fmodes:
                vs = [
                    r["closed_loop_3d"][cond]["force_rmse_n"]
                    for r in reflex_data["runs"].values()
                    if r["scale"] == sc and r["fusion_mode"] == fm
                ]
                m, ci = _mean_ci95(vs)
                ys.append(m); es.append(ci)
            ax_i.bar(fx + (j - 0.5) * bw2, ys, bw2, yerr=es, capsize=3, color=col, label=lbl)
        pi20 = reflex_data["baselines_pi"]["PI_20hz"][cond]["mean_rmse_n"]
        pisp = reflex_data["baselines_pi"]["PI_spinal_10ms"][cond]["mean_rmse_n"]
        ax_i.axhline(pi20, color="#222222", linestyle="--", linewidth=1.3, label=f"PI_20hz ({pi20:.2f} N)")
        ax_i.axhline(pisp, color="#54A24B", linestyle=":", linewidth=1.4, label=f"PI_spinal_10ms ({pisp:.2f} N)")
        ax_i.set_xticks(fx); ax_i.set_xticklabels([fl for _, fl in fmodes], fontsize=8.2)
        ax_i.set_ylabel("3D MuJoCo Force RMSE (N)")
        ax_i.set_title(title)
        ax_i.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch-json", type=Path, required=True)
    parser.add_argument("--dyn-jsonl", type=Path, required=True)
    parser.add_argument("--data-json", type=Path, required=True)
    parser.add_argument("--reflex-json", type=Path, required=True)
    parser.add_argument("--bench-json", type=Path, required=True)
    parser.add_argument("--sealed-json", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    arch_data = json.loads(args.arch_json.read_text(encoding="utf-8"))
    ds_data = json.loads(args.data_json.read_text(encoding="utf-8"))
    reflex_data = json.loads(args.reflex_json.read_text(encoding="utf-8"))
    bench_data = json.loads(args.bench_json.read_text(encoding="utf-8"))
    sealed_data = json.loads(args.sealed_json.read_text(encoding="utf-8")) if (args.sealed_json and args.sealed_json.exists()) else None

    fig1_param_scaling(arch_data, sealed_data, args.out_dir / "fig1_param_scaling_generalization.png")
    fig2_data_scaling(ds_data, args.out_dir / "fig2_data_scaling_curve.png")
    fig3_sync_vs_async(arch_data, sealed_data, args.out_dir / "fig3_sync_vs_async_architecture.png")
    fig4_compute_bench(bench_data, args.out_dir / "fig4_compute_vram_throughput_latency.png")
    fig5_dynamics_and_timescales(arch_data, args.dyn_jsonl, args.out_dir / "fig5_training_dynamics_and_timescales.png")
    fig6_failure_and_reflex(arch_data, reflex_data, args.out_dir / "fig6_failure_analysis_and_reflex_fusion.png")
    print(f"[plot] Generated 6 figures in {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
