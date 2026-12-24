"""Copy Part 2 evidence from mounted 20TB Drive and print clean 3-seed tables."""

from __future__ import annotations

import json
import pathlib
import shutil


def main() -> None:
    drv = pathlib.Path(r"H:\我的云端硬盘\OpenGen-Research\Exp011_MVE_A100")
    ev = pathlib.Path("exp011_mve/evidence")
    ev.mkdir(parents=True, exist_ok=True)
    for fn in [
        "summary_mve1b.json",
        "summary_mve3.json",
        "summary_mve4.json",
        "summary_mve5.json",
        "ledger.jsonl",
        "ledger_part2.jsonl",
    ]:
        if (drv / fn).exists():
            shutil.copy2(drv / fn, ev / fn)
            print("Copied:", fn)

    s1b = json.loads((ev / "summary_mve1b.json").read_text(encoding="utf-8"))
    print("\n=== MVE-1B (Hybrid-T2V-MW-CTAttn, 3 seeds) ===")
    print(json.dumps(s1b, indent=2))

    s3 = json.loads((ev / "summary_mve3.json").read_text(encoding="utf-8"))
    print("\n=== MVE-3 (3 seeds) ===")
    for k, v in s3["by_model"].items():
        print(
            f"{k:26s} | ooo0={v['nrmse_ooo0_mean']:.4f} | ooo30={v['nrmse_ooo30_mean']:.4f} "
            f"(DR={v['dr_ooo30_mean']:.2f}, div={v['div_rate_ooo30_mean']:.2f}) "
            f"| ooo50={v['nrmse_ooo50_mean']:.4f} | jit30={v['nrmse_jitter30_mean']:.4f} "
            f"| q200ms={v['nrmse_quant200ms_mean']:.4f}"
        )

    s4 = json.loads((ev / "summary_mve4.json").read_text(encoding="utf-8"))
    print("\n=== MVE-4 (3 seeds, H2.0 blackout NRMSE & VPT) ===")
    for lvl in ["L1", "L2", "L3", "L4"]:
        print(f"  [{lvl}]")
        for a in ["Trans-CTRoPE", "MW-CTAttn", "S5-VarDt", "Mamba-Dt", "Hybrid-S5-Attn"]:
            v = s4["by_level_arch"][f"{lvl}__{a}"]
            print(
                f"    {a:16s} | H0.2={v['nrmse_h02_mean']:.4f} | H1.0={v['nrmse_h10_mean']:.4f} "
                f"| H2.0={v['nrmse_h20_mean']:.4f}+/-{v['nrmse_h20_std']:.4f} | VPT={v['vpt_h20_s_mean']:.2f}s"
            )

    s5 = json.loads((ev / "summary_mve5.json").read_text(encoding="utf-8"))
    print(f"\n=== MVE-5 (3 seeds, GP_OOD_k64={s5['gp_baselines']['gp_ood_k64']:.4f}) ===")
    for k, v in s5["by_model"].items():
        print(
            f"{k:26s} | ID_k64={v['id_k64_nrmse_mean']:.4f} | OOD_k16={v['ood_k16_nrmse_mean']:.4f} "
            f"| OOD_k32={v['ood_k32_nrmse_mean']:.4f} | OOD_k64={v['ood_k64_nrmse_mean']:.4f}+/-{v['ood_k64_nrmse_std']:.4f} "
            f"| R2_all={v['ood_k64_probe_r2_mean_mean']:.3f} | R2_w0={v['ood_k64_probe_r2_omega0_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
