# Exp015 Handoff (`research/exp015-a100-architecture-swarm`)

> **Status**: **PAUSED CLEANLY AFTER PHASE 2 (`72 / 72` confirmed)** per user instruction (`paused_after_phase2_by_user` at `2026-12-26T11:39:18Z`). Phase 3 (`phase3_scale`) and Phase 4 (`phase4_falsify`) have **NOT** started yet and are awaiting user discussion on **RTX 5060 + Colab L4** compute allocation.

## 1. Execution & Isolation Checklist

- **Branch**: `research/exp015-a100-architecture-swarm` (based on `research/exp010-physical-time` @ `a3628675c3189e1de834a91975245dc126938405`).
- **Compute Used**: Google Colab `NVIDIA A100-SXM4-80GB` (`UUID: GPU-d3b4d8ea-f609-13da-7769-eaa58b5379e4`, `PyTorch 2.14.1+cu130`, `MuJoCo 4.2.0`).
- **Isolation Verified**:
  - Lab `a6000` (`exp014/` / `research/exp014-diagnosis`): **UNTOUCHED**.
  - Historical directories (`open_gen/`, `experiments/exp_001*..exp_007*`, `exp008/`..`exp013/`, `exp011_mve/`, `exp011b/`, `data001/`): **ZERO DIFF** (`git diff --stat` empty).
- **Google Drive Persistence Verified**:
  - Remote / Local Sync Path: `/content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm/` (`H:\我的云端硬盘\OpenGen-Research\Exp015_A100_Swarm\`).
  - **172** checkpoint files archived under `checkpoints/`.
  - All **9** evidence JSON/JSONL files synced both to Google Drive and mirrored into `exp015/evidence/`.

## 2. Distinguished Stage Ledger (Device Check vs Training vs Evaluation)

| Stage | Type | Units | Status | Key Telemetry & Evidence |
|---|---|---:|---|---|
| **Phase 0 (`phase0_env`)** | Device & Contract Check | 17 models | PASSED | A100-80GB, `bf16 rel_l2=8.62e-3`, `fp64_shift_roundtrip_err_s=0.0`, `228 passed` unit/causal tests. Evidence: `exp015/evidence/phase0_env_report.json` |
| **Phase 0 (`phase0_smoke`)** | Smoke Train + Eval | 3 | PASSED | `0` `test_sealed` accesses, checkpoint SHA-256 verified. Evidence: `exp015/evidence/phase0_smoke_summary.json` |
| **Phase 1 (`phase1_screen`)** | 1-Seed Screening (`val_select`) | 34 / 34 | COMPLETED | 17 models × (`Reach`, `Push`), `s101`, `test_sealed_used=false`, `6,173.8s` GPU wall (`~22.43 CU`). Evidence: `exp015/evidence/phase1_selection.json`, `exp015/evidence/phase1_screen_summary.json` |
| **Phase 2 (`phase2_confirm`)** | 3-Seed Confirmation (`test_sealed`) | 72 / 72 | COMPLETED | 8 models × (`Reach`, `Push`, `Grasp`) × 3 seeds (`101/202/303`) × 18 suites (`S0..S9` + 8-point `10..400ms` vision delay scan + 6-stage Grasp funnel). 4-worker parallel sharding (`99%` GPU util, `<4.3 GB` VRAM, `29,515s` cumulative unit wall compressed into `~2.4h` wall time). Evidence: `exp015/evidence/phase2_confirm_summary.json`, `exp015/evidence/ledger_exp015.jsonl` |
| **Phase 3 (`phase3_scale`)** | Controlled Scaling (`2M->8M->32M` + Data) | 0 | PAUSED (BY USER) | Stopped cleanly 4s after Phase 2 via watchdog (`campaign_state="paused_after_phase2_by_user"`). Ready for 5060 + L4 allocation. |
| **Phase 4 (`phase4_falsify`)** | Counterfactual & Stress Falsification (`F01–F10`) | 0 | PAUSED (BY USER) | Code (`exp015/falsification.py`) & unit tests verified; ready to execute on archived Phase 2 Drive checkpoints. |

## 3. Phase 2 Multi-Seed Confirmation Summary (`test_sealed`, 3 seeds `101/202/303`, 300ms `sr_corrected`)

### Reach (`test_sealed`)
| Model | `S0` (300ms) | `S0` (legacy 30ms) | Unseen Stress `S1..S9` | Vision Delay `10..400ms` | Paired `Delta` vs `Ref-Sync-ZOH-Grid` (`S1..S9`) |
|---|---:|---:|---:|---:|---:|
| `OCG-EntityGraph-CT` (`geo=True`) | `100.0 ± 0.0%` | `100.0%` | **`99.9 ± 0.1%`** | **`100.0 ± 0.0%`** | `+23.46 ± 3.59 pp` (`+27.8, +23.6, +19.0`) |
| `OCG-BilinearJ-CT` (`geo=True`) | `100.0 ± 0.0%` | `100.0%` | **`99.7 ± 0.2%`** | **`100.0 ± 0.0%`** | `+23.23 ± 3.50 pp` (`+27.5, +23.1, +19.0`) |
| `MRH-FastSlowCascade` (`geo=False`) | **`97.2 ± 3.9%`** | `96.5%` | **`79.6 ± 8.0%`** | `78.3 ± 3.4%` | `+3.16 ± 11.50 pp` (`+14.1, +8.1, -12.7`) |
| `Ref-Sync-ZOH-Grid` (`fp64`) | `93.8 ± 2.9%` | `93.8%` | `76.5 ± 3.7%` | `91.3 ± 4.0%` | `0.00 pp` (ref) |
| `Sync-ZOH-Age-Extrap` | `99.3 ± 1.0%` | `100.0%` | `61.0 ± 6.5%` | `66.9 ± 4.9%` | `-15.43 ± 5.46 pp` |
| `Sync-ZOH-Age` | `88.2 ± 5.5%` | `87.5%` | `42.9 ± 5.1%` | `55.5 ± 5.9%` | `-33.56 ± 1.50 pp` |
| `Ref-MW-CTAttn` | `5.6 ± 2.0%` | `5.6%` | `4.0 ± 2.0%` | `4.3 ± 1.5%` | `-72.45 ± 4.60 pp` |
| `Ref-LMW-Mamba` | `4.2 ± 2.9%` | `4.2%` | `3.2 ± 1.2%` | `2.6 ± 1.3%` | `-73.30 ± 4.19 pp` |

### Push (`test_sealed`)
| Model | `S0` (300ms) | Unseen Stress `S1..S9` | Vision Delay `10..400ms` | Paired `Delta` vs `Ref-Sync-ZOH-Grid` (`S1..S9`) |
|---|---:|---:|---:|---:|
| `Ref-MW-CTAttn` | `39.6 ± 2.9%` | **`38.3 ± 4.2%`** (`S8_Dup=49.3%`) | `40.8 ± 1.8%` | `+1.93 ± 13.37 pp` (`-7.9, +20.8, -7.2`) |
| `Ref-Sync-ZOH-Grid` | `46.5 ± 10.3%` | `36.3 ± 12.1%` (`S8_Dup=10.4%`) | **`47.8 ± 13.8%`** (`400ms=50.7%`) | `0.00 pp` (ref) |
| `Sync-ZOH-Age-Extrap` | `38.2 ± 3.5%` | `32.3 ± 5.2%` | `41.1 ± 6.8%` | `-4.01 ± 14.82 pp` |
| `OCG-EntityGraph-CT` (`geo=True`) | `47.2 ± 23.0%` | `31.4 ± 11.6%` | `30.9 ± 10.5%` (`400ms=9.0%`) | `-4.94 ± 18.71 pp` |
| `MRH-FastSlowCascade` | `29.2 ± 12.3%` | `26.5 ± 2.4%` | `28.0 ± 7.2%` | `-9.80 ± 14.57 pp` |
| `OCG-BilinearJ-CT` (`geo=True`) | `48.6 ± 7.1%` | `26.1 ± 4.4%` | `32.7 ± 6.4%` (`400ms=11.1%`) | `-10.26 ± 15.92 pp` |
| `Sync-ZOH-Age` | `27.8 ± 10.3%` | `25.2 ± 4.7%` | `26.1 ± 6.0%` | `-11.19 ± 7.60 pp` |
| `Ref-LMW-Mamba` | `30.6 ± 6.9%` | `24.9 ± 8.7%` | `31.9 ± 12.0%` | `-11.42 ± 15.72 pp` |

### Grasp (`test_sealed` + 6-Stage Funnel at `S0`)
| Model | `S0` (300ms) | Unseen Stress `S1..S9` | Vision Delay `10..400ms` | 6-Stage Funnel `S0` (`s1 -> s2 -> s3 -> s4 -> s5 -> s6`) |
|---|---:|---:|---:|---|
| `OCG-EntityGraph-CT` (`geo=True`) | **`100.0 ± 0.0%`** | **`94.7 ± 4.3%`** (`S8_Dup=100%`) | `94.1 ± 7.1%` | `100.0 -> 100.0 -> 100.0 -> 100.0 -> 100.0 -> 100.0%` |
| `OCG-BilinearJ-CT` (`geo=True`) | **`97.9 ± 1.7%`** | **`90.7 ± 5.4%`** | **`96.3 ± 3.2%`** (`400ms=94.4%`) | `100.0 -> 99.3 -> 99.3 -> 97.9 -> 97.9 -> 97.9%` |
| `Ref-Sync-ZOH-Grid` | `25.0 ± 2.9%` | `20.8 ± 3.8%` (`S8_Dup=0%`) | `26.6 ± 3.6%` | `97.2 -> 50.0 -> 50.0 -> 50.0 -> 31.2 -> 25.0%` |
| `Sync-ZOH-Age` | `27.1 ± 5.9%` | `18.4 ± 4.8%` (`S8_Dup=0%`) | `25.6 ± 5.5%` | `94.4 -> 61.8 -> 61.1 -> 54.9 -> 30.6 -> 27.1%` |
| `Sync-ZOH-Age-Extrap` | `52.1 ± 2.9%` | `17.9 ± 3.5%` (`S8_Dup=0%`) | `33.9 ± 5.2%` (`400ms=4.2%`) | `99.3 -> 87.5 -> 87.5 -> 81.2 -> 56.2 -> 52.1%` |
| `MRH-FastSlowCascade` | `20.8 ± 11.2%` | `15.0 ± 8.7%` (`S8_Dup=0%`) | `21.6 ± 7.5%` | `97.2 -> 67.4 -> 67.4 -> 61.8 -> 32.6 -> 20.8%` |
| `Ref-MW-CTAttn` | `15.3 ± 2.6%` | `8.0 ± 2.8%` (`S8_Dup=0%`) | `13.9 ± 4.0%` | `75.0 -> 36.1 -> 35.4 -> 29.9 -> 18.8 -> 15.3%` |
| `Ref-LMW-Mamba` | `12.5 ± 6.1%` | `7.8 ± 1.3%` (`S8_Dup=0%`) | `12.2 ± 3.4%` | `72.2 -> 38.9 -> 36.1 -> 36.1 -> 20.1 -> 12.5%` |

## 4. Next Commands & Proposed RTX 5060 + Colab L4 Split

1. **Immediate Mechanistic Falsification (`phase4_falsify` — inference/eval only on existing 2M Phase 2 checkpoints, zero training, ideal for local RTX 5060!)**:
   ```powershell
   python -m exp015.runner --phase phase4_falsify --repo-root . --work-dir <local_or_drive_work_dir> --evidence-dir exp015/evidence --drive-dir "H:\我的云端硬盘\OpenGen-Research\Exp015_A100_Swarm"
   ```
   - Especially critical: run `no_geo_prior` ablation on `OCG-EntityGraph-CT` / `OCG-BilinearJ-CT` to separate geometric-prior gains from asynchronous temporal fusion gains!
2. **Controlled Scaling (`phase3_scale` — `2M -> 8M -> 32M` + `110 / 220 / 440` data sweep, ideal for Colab L4 24GB)**:
   ```bash
   python3 -m exp015.colab_campaign --repo-root /content/opengen_exp015 --phases phase3_scale --max-workers 1 --skip-worker-benchmark
   ```
3. **Final Deliverables Remaining After Phase 3 & 4**:
   - Update `exp015/AUDIT_REPORT.md` & `exp015/FAILURE_ANALYSIS.md` with Phase 1–4 empirical tables.
   - Write `exp015/SCALING_REPORT.md` and master `exp015/REPORT_EXP015.md` (with Top-3 directions to continue + directions to abandon).
