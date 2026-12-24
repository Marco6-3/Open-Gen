"""Extract Exp011 summaries from Colab output, mirror to 20TB Drive, and print tables."""

from __future__ import annotations

import json
import pathlib
import shutil
import sys


def main() -> None:
    src = pathlib.Path(sys.argv[1])
    raw = json.loads(src.read_text(encoding="utf-8"))
    txt = "".join(raw["outputs"][0]["text"])
    p1 = txt.index("=== MVE-1 SUMMARY ===") + len("=== MVE-1 SUMMARY ===")
    p2 = txt.index("=== MVE-2 SUMMARY ===")
    p3 = txt.index("=== MVE-6 SUMMARY ===")
    s1 = json.loads(txt[p1:p2].strip())
    s2 = json.loads(txt[p2 + len("=== MVE-2 SUMMARY ===") : p3].strip())
    s6 = json.loads(txt[p3 + len("=== MVE-6 SUMMARY ===") :].strip())

    ev = pathlib.Path("exp011_mve/evidence")
    ev.mkdir(parents=True, exist_ok=True)
    (ev / "summary_mve1.json").write_text(json.dumps(s1, indent=2), encoding="utf-8")
    (ev / "summary_mve2.json").write_text(json.dumps(s2, indent=2), encoding="utf-8")
    (ev / "summary_mve6.json").write_text(json.dumps(s6, indent=2), encoding="utf-8")

    drive_dst = pathlib.Path(r"H:\我的云端硬盘\OpenGen-Research\Exp011_MVE_A100")
    if drive_dst.parent.exists():
        drive_dst.mkdir(parents=True, exist_ok=True)
        for f in ev.glob("*.json"):
            shutil.copy2(f, drive_dst / f.name)
        shutil.copytree(
            "exp011_mve",
            drive_dst / "code_exp011_mve",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        print("Backed up to 20TB Drive:", drive_dst)

    print("\n--- MVE-1 (3 seeds) ---")
    for k, v in s1["by_model"].items():
        print(
            f"{k:26s} | 10Hz={v['nrmse_10hz_mean']:.4f}+/-{v['nrmse_10hz_std']:.4f} "
            f"| 50Hz={v['nrmse_50hz_mean']:.4f} (DR5x={v['dr_5x_oversample_mean']:.2f}) "
            f"| 0.5Hz={v['nrmse_0p5hz_mean']:.4f} "
            f"| H0.85={v['nrmse_hawkes_085_mean']:.4f} (DR={v['dr_hawkes_085_mean']:.2f}) "
            f"| SID={v['sid_5vs25_mean']:.4f} | ms={v['latency_ms_50hz_mean']:.1f}"
        )

    print("\n--- MVE-2 (3 seeds) ---")
    for k, v in s2["by_model"].items():
        print(
            f"{k:18s} | rho50={v['nrmse_rho50_mean']:.4f} | rho80={v['nrmse_rho80_mean']:.4f} "
            f"| rho95={v['nrmse_rho95_mean']:.4f} | rho99={v['nrmse_rho99_mean']:.4f}+/-{v['nrmse_rho99_std']:.4f} "
            f"| deg={v['rel_degradation_50_to_99_mean']*100:+5.1f}% | WT={v['weak_trend_nrmse_mean']:.4f} "
            f"| gradSNR99={v['grad_snr_rho99_db_mean']:+5.1f}dB | ms={v['latency_ms_rho99_mean']:.1f}"
        )

    print("\n--- MVE-6 (3 seeds, OOD NRMSE) ---")
    for a in ["MW-CTAttn", "Trans-CTRoPE", "S5-VarDt", "CRU"]:
        row = [
            f"{s6['by_cell'][f'{a}__{t}']['ood_nrmse_mean']:.4f}+/-{s6['by_cell'][f'{a}__{t}']['ood_nrmse_std']:.4f}"
            for t in ["T0", "T1", "T2", "T3"]
        ]
        print(f"{a:14s} | " + " | ".join(row))
    for k in ["anova_ood", "anova_ood_3arch_no_cru", "anova_ood_2arch_attn"]:
        an = s6[k]
        print(
            f"{k:24s}: eta2_arch={an['eta2_arch']:.4f} (F={an['F_arch']:.2f}, p={an['p_arch']:.2e}), "
            f"eta2_train={an['eta2_train']:.4f} (F={an['F_train']:.2f}, p={an['p_train']:.2e}), "
            f"ratio(T/A)={an['eta2_ratio_train_over_arch']:.2f}"
        )


if __name__ == "__main__":
    main()
