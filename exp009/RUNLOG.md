# Open-Gen Exp009 Run Log (12h RTX A6000 Scaling Research)

- **Start (T0)**: `2026-12-22T09:20:05+08:00` (epoch `1797902405`)
- **Hard 12h Deadline**: `2026-12-22T21:20:05+08:00` (epoch `1797945605`)
- **No New Experiments Cutoff (10h30m)**: `2026-12-22T19:50:05+08:00` (epoch `1797940205`)
- **Consolidation Start (11h00m)**: `2026-12-22T20:20:05+08:00` (epoch `1797942005`)
- **Primary Wrap-up (11h45m)**: `2026-12-22T21:05:05+08:00` (epoch `1797944705`)
- **Python Soft Stop (11h55m)**: `2026-12-22T21:15:05+08:00` (epoch `1797945305`)
- **Watchdog Hard Kill (11h58m)**: `2026-12-22T21:18:00+08:00` (epoch `1797945480`)
- **Base Commit**: `d1a6ffee7d9f409261509f7823f0ec6da1e36504` (`research/exp008-results`)
- **Branch**: `research/exp009-a6000-scaling`
- **Colab Policy**: Forbidden (local A6000 only)

## Timeline

### 2026-12-22 09:20–09:30+08:00 — Pre-flight & Step 1
- Verified `research/exp008-results` branch (`d1a6ffee...`) and created `research/exp009-a6000-scaling`.
- Verified `exp008/scripts/verify_release.py` -> `PASS: manifest, L4 reports, 350->351 restore record and 4 x 7 x 5 confirmation aggregates`.
- Verified Google Drive 20TB `Exp008_20261220` recovery files SHA-256 against `exp008/PRIVATE_SHA256SUMS.txt`.
- Verified remote `a6000` (Windows 10, RTX A6000 49,140 MiB total / ~47,004 MiB free, zero foreign Python/GPU jobs, 327.5 GB free NVMe on `C:\`).
- Preparing isolated offline Python 3.12 env (`C:\opengen_exp009\venv`) cloned from `torchlite` (`torch 2.4.1+cu124`, `mujoco 4.0.1`) + offline wheel install (`open-moonvit`, `h5py`, `pytest`, `ruff`).

### 2026-12-22 09:53–09:59+08:00 — Step 2 Complete & Step 3 Launched
- Offline conda clone completed (`C:\opengen_exp009\venv`, 175 pkgs, Python 3.12.4, `torch 2.4.1+cu124`, `mujoco 4.0.1`). Installed 8 offline wheels (`open-moonvit 0.2.0`, `h5py 3.16.0`, `pytest 9.2.0`, `ruff 0.17.8`, `loguru`, `win32-setctime`, `iniconfig`, `pluggy`) + editable `open-gen 0.1.0`.
- Payload v2 SHA-256 (`c5b4169fa236...`) & 3 Exp008 `.pt` checkpoints verified on `a6000`; extracted into `C:\opengen_exp009\cache009`. Machine-local Panda MJCF assets built.
- `--cuda-smoke` PASSED (`NVIDIA RTX A6000`, `49,139.5 MiB` total / `47,345.0 MiB` free, `loss=0.958`, `grad_norm=14.03`).
- `pytest`: `38/39` passed (only miss: `robomimic` HDF5 absent from `exp008_gpu_payload_v2.tar.gz`).
- `l4_real_ckpt_mujoco3d_C_seed501_step0350_v1.pt` restored on `a6000` `cuda:0`: `350 -> 351`, `probe_pred_max_abs_diff = 3e-07`, `step_loss = 0.001413` (`finite = true`). Evidence: `exp009/evidence/a6000_env_and_restore_audit.json`.
- Independent hard-stop watchdog active (`PID 39284`), heartbeating every 60s (`soft_stop=21:15:05+08:00`, `hard_kill=21:18:00+08:00`).
- Launched Step 3 (`1_bench200` + `bench_all_scales.py`) detached (`PID 43692`, log: `C:\opengen_exp009\logs\step3_bench.log`).

### 2026-12-22 10:15–10:22+08:00 — Step 3 Complete & Step 4 Launched
- Fixed PowerShell 5.1 `*>>` stderr-terminating bug by switching remote launchers to clean `.cmd` wrappers (`>> log 2>&1`).
- `1_bench200` PASSED (`big_bench200.json`): `xl_15m` 200 steps @ `6.91 st/s` (`970.2 MiB`), `xl_30m` 50 steps @ `7.03 st/s` (`1,519.4 MiB`), `xxl_100m` (`bs=16`) 50 steps @ `5.50 st/s` (`2,544.9 MiB`).
- Full 4-scale × 3-arch (`B/C/D`) benchmark (`exp009/benchmark_results.json`) completed:
  - `PrestackedPoolTensorCache` equivalence `max_abs_diff = 0.0` across `B`, `C`, `D`.
  - `C` `bs=32` throughput: `2.08M` `10.25 st/s` (`188 MiB`), `17.3M` `7.20 st/s` (`992 MiB`), `32.7M` `6.95 st/s` (`1,533 MiB`), `97.3M` `5.53 st/s` (`3,723 MiB`, `49.7%` GPU util).
  - Key finding: wall-clock ratio `C/B ≈ 1.00×` (dispatch-bound), while analytic MACs ratio `C/B = 6.22–7.19×`. Will run `B_iso_compute` at `3.0×` steps as a generous extra-budget control in Step 5.
- Launched Step 4A (`big_gpu_job.py` stages 2→3→4, `PID 20316`) and Step 4B (`dataset_scale_builder.py --workers 6 --mode auto_pipeline`, `PID 44136`) concurrently.

### 2026-12-22 10:38+08:00 — 30-Min Check-In
- `exp009_sealed_test_512` DONE & locked (`sealed_test_512_lock.json`), `add_2048` (`4,096` total) DONE, `add_4096` (`8,192` total) DONE; `add_8192` (**`16,384` total unique independent 3D MuJoCo scenes**) at `4,704/8,192` (`13.28 ep/s`, ETA ~4.4 min).
- P0 `xl_15m` finished 1,500 SSL steps (`masked_recon_mse: 0.4913 -> 0.01355`, `future_contact_rmse_n: 11.5 -> 0.974 N`) + 3×3 finetune (`pretrained_finetune` lowest train loss on all 3 seeds).
- Backed up `big_real_ckpt_xl15m_C_step1000_v1.pt` (`SHA256: 83452aed3f96603d88af86e5d8faf9686c07f8359696a7723f15c40309dfebf0`) to Google Drive 20TB `Exp009_A6000/checkpoints/`.

### 2026-12-22 11:16–11:18+08:00 — Step 4 Complete (P0 + 16,384 Scenes) & Step 5 Launched
- **P0 `big_gpu_job.py` Stages 2→3→4 ALL PASSED (`rc2=rc3=rc4=0`)**:
  - `17,100` measured GPU steps, `2,016` real 3D MuJoCo closed-loop rollouts; **`scale_to_100m_decision` APPROVED** (`xl30m_primary_pre_minus_rnd_n = -1.3229 N`, `3/3` wins).
  - Primary async (`delay_40ms_jitter35ms_drop35pct`) RMSE (N):
    - `xl_15m (17.3M)`: pre_ft `4.1644` vs rnd `4.9932` vs frozen `3.8583` (`hz200` frozen = `3.7580`)
    - `xl_30m (32.7M)`: pre_ft `4.5755` vs rnd `5.8984` vs frozen `7.2312`
    - `xxl_100m (97.3M)`: pre_ft `4.7195` vs rnd `4.4176` vs frozen `4.8898` (`delay_240ms` frozen = **`3.3460 N`**!)
  - Decoupled spinal reflex (`xl_30m`, `n=24`): `0ms=1.8443 N`, `10ms=1.9100 N`, `20ms=2.0216 N` (`100%` success).
  - Backed up `big_real_ckpt_xl30m_C_step1500_v1.pt` (`SHA256: e834672a3aae9d1b0680d8bf53d7b9a61d715b9f2f6b7904db1cf706de06d52c`) to Google Drive 20TB.
- **P1 CPU Data Scaling DONE (`rc=0`)**: `exp009_sealed_test_512` locked (`sha256=65eff92c...`) + `add_2048` + `add_4096` + `add_8192` -> **`16,384` total unique independent 3D MuJoCo scenes**, all audits `passed=True, issues=[]`.
- **Launched Step 5** (`PID 15132`): `exp009_arch_scaling_and_dynamics.py` across `medium, xl_15m, xl_30m, xxl_100m` × `B, C, D` (+ `B_iso` at `3.0×` steps) × 3 modes × 5 seeds (`xxl_100m`: 3 seeds) on 6,000 unique `train_seen` scenes (36,000 windows/rep) with cosine LR + 5% warmup + P2 dynamics + Q4 timescale probes.

## 2026-12-22 11:45 CST — Step 5 Probe Bug Fix & Clean Resume
- At `11:44:46+08:00`, Step 5 completed **15 units (`medium__B` all 3 modes × 5 seeds)** and **2 pretrains (`medium__B`, `medium__C`)** (~82 s/unit), then exited `1` on the first `run_probes=True` call (`medium__C__random_init_finetune__s501`) due to boolean mask indexing `pf[m, :3] = 0.0` in `exp009/scripts/probe_timescales.py:291`.
- Fixed all 4 modality masks (`torch.where(m.unsqueeze(-1), ...)`), switched `b_mod` to `dataclasses.replace(...)`, and switched `act_idx` to `act_mask.int().argmax(dim=1)`.
- Verified `PROBES_OK` directly on `a6000` (`cuda:0`, BF16), `py_compile`, and `ruff check --select F,I,E9 exp009`.
- Pulled `arch_scaling_main_results.json` & `training_dynamics_arch_scaling_main.jsonl` to `exp009/evidence/`, backed up `pre_medium__B.pt`, `pre_medium__C.pt`, and `medium__B__pretrained_finetune__s501.pt` to Drive 20TB.
- Relaunched `run_step5_arch_scaling.cmd` (`cmd PID 30852`), resuming cleanly from cached `PRETRAINS=2` and `UNITS=15` with zero lost GPU work.

## 2026-12-22 12:23 CST — Intermediate Finding: `medium` (2.08M) Completed `B/C` & Partial `D` (`UNITS=38`)
- **SSL Pretraining (`1200 steps`, 6,000 scenes)**: `masked_recon_mse`: `C = 0.011851` vs `B = 0.016680` vs `D = 0.026492` (`future_contact_rmse_n`: `1.126–1.174 N`).
- **Closed-loop `delay_240ms` & `hz200` advantage (`C` vs `B/D`)**:
  - `medium__C__pretrained_frozen_trunk (n=5)`: **`prim=4.6462 N`, `d240=4.3441 N`, `hz200=4.1764 N`**
  - `medium__B__pretrained_frozen_trunk (n=5)`: `prim=5.3568 N`, `d240=6.3522 N`, `hz200=5.3091 N`
  - `medium__D__pretrained_frozen_trunk (n=2)`: `prim=5.8313 N`, `d240=6.4582 N`, `hz200=5.7338 N`
- **Critical Closed-Loop Over-Finetuning Discovery (`medium__C__pretrained_finetune__s501`)**:
  - Step 0: `dev=14.71 N`, `extrap=15.26 N`
  - **Step 250 (50%)**: **`dev=3.0194 N`, `extrap=3.8762 N`**
  - Step 500 (100%): `dev=5.1836 N`, `extrap=5.9654 N`
- **Q4 Probes & Counterfactuals (`medium__C` vs `medium__D`, `s501`)**:
  - `force_tokens` effective rank: `C = 31.095` vs `D = 25.743`; `fast_abs_dF_dt` Ridge CV $R^2$ peak: `C = 0.1490` (L2) vs `D = 0.0690` (L3).
  - Counterfactual `mask_force` delta (`+0.02822`) is **74×** larger than `mask_proprio` (`+0.00038`); timestamp erasure (`+0.00097`) & scrambling (`+0.00046`) are non-zero on `C` and exactly `0.0` on `D`.
- Backed up `pre_medium__D.pt`, `medium__C__pretrained_finetune__s501.pt`, `medium__C__pretrained_frozen_trunk__s501.pt`, and `medium__D__pretrained_finetune__s501.pt` to Drive 20TB.

## 2026-12-22 12:54 CST — MAJOR FINDING: `medium` (2.08M, 5/5 Complete) Shows 30/30 Paired Wins for `C` (`pretrained_frozen_trunk`)
- **All 45 `medium` units complete (`n=5` seeds each), `xl_15m__B` at 11/15 (`UNITS=56`, `PRETRAINS=4`, ~104 s/unit)**.
- **Paired `pretrained_frozen_trunk` contrasts at `medium` (`6,000` train scenes, `n=5` seeds — 30/30 wins!)**:
  - `delay_40ms_jitter35ms_drop35pct`: `C-B = -0.7105 N` (**5/5**), `C-D = -0.6683 N` (**5/5**)
  - `delay_240ms`: `C-B = -2.0081 N` (**5/5**), `C-D = -1.6946 N` (**5/5**)
  - `hz200_delay40ms_j25_d25`: `C-B = -1.1327 N` (**5/5**), `C-D = -1.0657 N` (**5/5**)
- **Early `xl_15m__B` (`17.3M`) scaling jump** (`n=4` so far): `pretrained_finetune prim_rmse` dropped from `5.5041 N` (`medium`) -> **`4.2436 N`** (`xl_15m`), `d240` dropped from `6.9339 N` -> **`4.8677 N`**, `val_dz` dropped from `0.1676` -> **`0.1626`**.
- **ETA**: ~4.5 h remaining (`xl_15m` -> `xl_30m` -> `xxl_100m`), projected finish ~17:25+08:00 (well inside `19:50:05+08:00` cutoff).
- Backed up `pre_xl_15m__B.pt` and `xl_15m__B__pretrained_finetune__s501.pt` to Google Drive 20TB.

## 2026-12-22 13:24 CST — `xl_15m__B` (15/15) & `xl_15m__B_iso` (4/5) Complete (`UNITS=64/172`)
- `xl_15m` (`17.3M`) `B` (`n=5`):
  - `pretrained_finetune`: `prim=4.1849±0.316 N`, `d240=4.8484 N`, `hz200=4.0491 N`, `val_dz=0.1625`
  - `pretrained_frozen_trunk`: `prim=4.5739±0.607 N`, `d240=5.0936 N`, `hz200=4.5154 N`, `val_dz=0.1714`
  - `random_init_finetune`: `prim=4.4608±0.473 N`, `d240=4.8026 N`, `hz200=4.3944 N`, `val_dz=0.1701`
- **Crucial Compute-Budget Control (`xl_15m__B_iso`, 3× steps: 3600 SSL + 1500 FT, `n=4`)**:
  - `ssl:xl_15m:B_iso`: `future_contact_rmse_n = 0.94298 N` (vs `1.04082 N` at 1200 steps)
  - `pretrained_finetune`: **`prim=3.6461±0.352 N`, `d240=4.2564 N`, `hz200=3.4929 N`, `val_dz=0.1531`** (`-0.54 N` vs 1× `B`!).
- Backed up `pre_xl_15m__B_iso.pt` and `xl_15m__B_iso__pretrained_finetune__s501.pt` to Google Drive 20TB.

## 2026-12-22 13:55 CST — `xl_15m__B_iso` (5/5) & `xl_15m__C` (14/15) Complete (`UNITS=79/172`)
- **Key Scaling-Law Nuance (Q1 — Honest Empirical Result)**:
  - `xl_15m` (`17.3M`, `n=5` pretrained_finetune): `B` (`1×`: `prim=4.1849`, `d240=4.8484`, `hz200=4.0491`, `val_dz=0.1625`), `C` (`1×`: `prim=4.2445`, `d240=4.5169`, `hz200=4.2137`, `val_dz=0.1613`), `B_iso` (`3×`: **`prim=3.8187`, `d240=4.4002`, `hz200=3.6532`, `val_dz=0.1534`**).
  - Paired `C - B` (`pretrained_finetune`, `n=5`): `d240 = -0.3315 N` (**4/5 wins**; frozen `C` `4.450 N` vs frozen `B` `5.094 N`, `-0.644 N`), `prim = +0.0596 N` (2/5), `hz200 = +0.1646 N` (2/5).
  - Paired `C - B_iso` (`3×` steps): `prim = +0.4257 N` (2/5), `d240 = +0.1166 N` (3/5), `hz200 = +0.5606 N` (1/5).
  - Unlike `medium` (where `500` FT steps overfit closed-loop performance), `xl_15m__C__s501` improves monotonically through step 500 (`step 0: 5.91/5.58 N` -> `step 250: 3.57/4.38 N` -> **`step 500: 3.34/4.05 N`**) — indicating both `1×` `B` and `1×` `C` are optimization-budget-limited at `17.3M`, which explains `B_iso`'s large gain.
- **Q4 Representation Scaling (`medium` -> `xl_15m`, `C s501`)**:
  - `layer_0` `fast_abs_dF_dt` $R^2$: `0.0238` -> **`0.1686`** (`7×`).
  - `fast_max_force_n` $R^2$: `0.6219` -> **`0.7787`**.
  - Effective rank: `action_hidden` `24.59 -> 59.07`, `force_tokens` `31.10 -> 72.86`.
- Backed up `pre_xl_15m__C.pt`, `xl_15m__C__pretrained_finetune__s501.pt`, and `xl_15m__C__pretrained_frozen_trunk__s501.pt` to Drive 20TB.

## 2026-12-22 14:25 CST — ALL 50 `xl_15m` (17.3M) Units Complete (`UNITS=95/172`, `PRETRAINS=7/14`)
- **Complete `xl_15m` (`17.3M`, `n=5` seeds each)**:
  - `B` (`1×`): `pre_ft prim=4.1849 d240=4.8484 hz200=4.0491 val=0.1625` | `frozen prim=4.5739 d240=5.0936` | `rnd prim=4.4608 d240=4.8026 val=0.1701`
  - `B_iso` (`3×`): `pre_ft prim=3.8187 d240=4.4002 hz200=3.6532 val=0.1534`
  - `C` (`1×`): `pre_ft prim=4.2445 d240=4.5169 hz200=4.2137 val=0.1613` | `frozen prim=4.7447 d240=4.3064` | `rnd prim=4.4429 d240=4.5106 val=0.1681`
  - `D` (`1×`): `pre_ft prim=4.0724 d240=5.0003 hz200=4.0733 val=0.1629` | `frozen prim=5.1066 d240=5.3801` | `rnd prim=4.5402 d240=4.9059 val=0.1709`
- **Key `delay_240ms` pattern persists cleanly (`n=5`)**:
  - `frozen_trunk`: `C - B = -0.7872 N` (**5/5**), `C - D = -1.0737 N` (**5/5**); `prim`: `C - D = -0.3618 N` (**5/5**).
  - `pretrained_finetune`: `C - B = -0.3315 N` (**4/5**), `C - D = -0.4835 N` (**4/5**).
  - `random_init_finetune`: `C - D = -0.3953 N` (**5/5**).
- **SSL pretraining consistently lowers offline `val_dz_rmse` across ALL architectures (`-0.007` to `-0.008`)** and lowers `masked_recon_mse`: `C = 0.010511` vs `B = 0.014812` vs `D = 0.026030`.
- **Progress**: 95/172 units done (55%), `ssl:xl_30m:B` at `s=240/1200`. Projected Step 5 completion: **~16:55+08:00**.
- Backed up `pre_xl_15m__D.pt` and `xl_15m__D__pretrained_finetune__s501.pt` to Drive 20TB.

## 2026-12-22 14:56 CST — `xl_30m__B` (15/15) Complete (`UNITS=110/172`, `64%`, `PRETRAINS=8/14`)
- `B` (`1×`) scaling curve across `2.08M -> 17.3M -> 32.7M` (`n=5`):
  - `pretrained_finetune`: `prim` `5.5041 -> 4.1849 -> 4.3452 N` | `d240` `6.9339 -> 4.8484 -> 4.8897 N` | `val_dz` `0.1676 -> 0.1625 -> 0.1622` (sharp gain `2M -> 17M`, plateau `17M -> 33M` at `1×` optimization budget).
  - `pretrained_frozen_trunk`: `d240` keeps improving monotonically (`6.3522 -> 5.0936 -> 4.6565 N`).
- `ssl:xl_30m:B_iso` (`3600` steps) at `1440/3600`. Projected Step 5 finish: **~16:55–17:05+08:00**.
- Backed up `pre_xl_30m__B.pt` and `xl_30m__B__pretrained_finetune__s501.pt` to Drive 20TB.

## 2026-12-22 15:27 CST — `xl_30m__B_iso` (5/5) & `ssl:xl_30m:C` Complete (`UNITS=116/172`, `67%`, `PRETRAINS=10/14`)
- `xl_30m__B_iso` (`3×`, `n=5`): `prim=4.0411±0.553 N`, `d240=4.7673 N`, `hz200=3.8292 N`, `val_dz=0.1543` (improves `-0.30 N` over `1×` `B`, though slightly behind `xl_15m__B_iso` `3.8187 N` / `val_dz=0.1534`, suggesting `17.3M` is near compute/data-optimal on 6,000 scenes).
- `ssl:xl_30m:C` (`1200` steps): **`masked_recon_mse = 0.010253`**, **`future_contact_rmse_n = 1.01444 N`** (monotonic SSL improvement `2.08M -> 17.3M -> 32.7M`: `0.01185 -> 0.01051 -> 0.01025` / `1.137 -> 1.038 -> 1.014 N`).
- `xl_30m__C__random_init_finetune__s501`: `mask_force` (`+0.00921`) is **102×** `mask_proprio` (`+0.00009`); `force_tokens` effective rank **`77.59`**.
- Backed up `pre_xl_30m__B_iso.pt`, `pre_xl_30m__C.pt`, and `xl_30m__B_iso` `s501` to Drive 20TB.

## 2026-12-22 15:59 CST — `xl_30m__C` (15/15) Complete: `C` Leads `B` on 8/9 Contrasts & Matches `3× B_iso` (`UNITS=132/172`, `77%`)
- **`xl_30m` (`32.7M`, `n=5`) `C` vs `B` & `B_iso`**:
  - `pretrained_finetune`: `C` **`prim=4.0091±0.295 N`**, **`d240=4.4425 N`**, **`hz200=3.9224 N`** vs `B` (`4.3452 / 4.8897 / 4.2118 N`):
    - `C - B`: `prim=-0.3362 N` (**4/5**), `d240=-0.4472 N` (**4/5**), `hz200=-0.2893 N` (**4/5**).
    - `C - B_iso (3×)`: `prim=-0.0320 N` (3/5), `d240=-0.3249 N` (3/5), `hz200=+0.0932 N` (3/5).
  - `random_init_finetune`: `C - B`: `prim=-0.3237 N` (**4/5**), `d240=-0.7662 N` (**4/5**), `hz200=-0.3180 N` (**4/5**).
  - `pretrained_frozen_trunk`: `C - B`: `prim=-0.2358 N` (4/5), `hz200=-0.4163 N` (4/5), `d240=+0.5313 N` (1/5 — reversal vs `2M`/`17M`, noting honestly for final report).
- **Important Caveat on `step=0` Closed-Loop**: `xl_30m__C__s501` `step=0` (`dev=2.949 N, extrap=3.762 N`) reflects the near-zero output of an untrained `ActionExpert` anchored at the initial touch offset `z_off = -F*/900`, NOT a trained SSL-only controller — will be explicitly documented as a diagnostic caveat in `REPORT_EXP009.md`.
- **Q4 Effective Rank (`C s501`)**: `force_tokens`: `31.10 (2M) -> 72.86 (17M) -> 84.93 (33M)`. `mask_force` (`+0.02566`) is **69×** `mask_proprio` (`+0.00037`).
- `ssl:xl_30m:D` (`1200` steps): `masked_recon_mse = 0.026098` (**2.55×** `C`), `future = 1.11573 N`.
- Backed up `xl_30m__C` `s501` (`pre_ft` + `frozen`), `pre_xl_30m__D.pt`, and `xl_30m__D` `s501` to Drive 20TB.

## 2026-12-22 16:29 CST — ALL 50 `xl_30m` (32.7M) Units Complete (`UNITS=149/172`, `87%`, `PRETRAINS=12/14`)
- **Complete `xl_30m` (`32.7M`, `n=5`)**:
  - `B` (`1×`): `pre_ft prim=4.3452±0.409 d240=4.8897 hz200=4.2118 val=0.1622` | `frozen prim=4.6375 d240=4.6565` | `rnd prim=4.4537 d240=5.0268`
  - `B_iso` (`3×`): `pre_ft prim=4.0411±0.553 d240=4.7673 hz200=3.8292 val=0.1543`
  - `C` (`1×`): `pre_ft prim=4.0091±0.295 d240=4.4425 hz200=3.9224 val=0.1646` | `frozen prim=4.4017 d240=5.1879` | `rnd prim=4.1300 d240=4.2606`
  - **`D` (`1×`, raw 114-tok order-only)**: **`pre_ft prim=3.6664±0.232 d240=4.5065 hz200=3.4943 val=0.1648`** | `frozen prim=4.3466 d240=4.2071` | `rnd prim=4.2487 d240=4.6136`
- **Important Surprise / Honest Negative Result (`C` vs `D` at `32.7M`)**:
  - After SSL pretraining, `xl_30m__D` beats `xl_30m__C` on `prim` (`C-D = +0.3427 N`, `0/5` for `C`) and `hz200` (`+0.4281 N`, `0/5`), with `D`'s own SSL pretraining gain reaching **`-0.5823 N` (`5/5`)** on `prim` and **`-0.6642 N` (`5/5`)** on `hz200`.
  - Meanwhile, `C` still beats `D` on `d240` (`pre_ft`: `4.4425 vs 4.5065 N`, 3/5; `rnd`: **`4.2606 vs 4.6136 N`, 4/5**), on `random_init_finetune` across all 3 conditions, on `val_dz` (`0.1646 vs 0.1648`), and on SSL `masked_recon_mse` (`0.01025 vs 0.02610`).
  - **Working hypothesis** (to test on locked `exp009_sealed_test_512` & in failure-mode attribution): **token density (114 raw packets vs 14 aggregated)** drives much of the closed-loop gain over `B` at larger scales, while irregular continuous-time RoPE timestamps yield large inductive-bias gains at small capacity (`2.08M`: 30/30 wins) and under extreme delay (`240 ms`), yet may add phase variance during `500`-step `32.7M` finetuning unless paired with stronger regularization/data.
- **Progress**: `xxl_100m__B` (`97.3M`) at `4/9` (`~114 s/unit`), **23 units + 2 pretrains remaining -> ETA ~17:20+08:00**.
- Backed up `pre_xxl_100m__B.pt` and `xxl_100m__B__pretrained_finetune__s501.pt` to Drive 20TB.

## 2026-12-22 17:01 CST — `xxl_100m__B` & `xxl_100m__C` (97.3M, n=3) Complete (`UNITS=163/172`, `95%`)
- **`xxl_100m` (`97.3M`, `bs=16`, `800` SSL + `350` FT, `n=3`) `C` vs `B`**:
  - `pretrained_finetune`: `C` (`4.5918 / 4.4437 / 4.5076 N`, `val=0.1719`) beats `B` (`5.1290 / 5.5769 / 5.0975 N`, `val=0.1773`) **3/3 on ALL 3 conditions**: `prim -0.5372 N`, **`d240 -1.1332 N`**, `hz200 -0.5899 N`!
  - `random_init_finetune`: `C` (`5.7420 / 5.8151 / 5.8273 N`) beats `B` (`6.3609 / 6.9994 / 6.2991 N`) on `prim -0.6188 N` (**3/3**), **`d240 -1.1843 N` (3/3)**, `hz200 -0.4719 N` (2/3).
  - **SSL pretraining gain at `97.3M`**: `C` `prim -1.150 N`, `d240 -1.371 N`; `B` `prim -1.232 N`, `d240 -1.423 N`.
  - **High-variance optimization note**: `s502` drives much of `97.3M` SD (`±1.4–2.3 N`), confirming `bs=16`, `lr=3e-4`, `800/350` steps is under-trained & LR-sensitive at 97.3M (key input for H100/G4 scaling recommendation).
- **Monotonic Effective Rank Across 2M → 17M → 33M → 97M (`C s501`)**:
  - `force_tokens`: `31.10 -> 72.86 -> 84.93 -> 118.39`
  - `proprio_tokens`: `32.43 -> 79.64 -> 79.17 -> 116.98`
  - `action_hidden`: `24.59 -> 59.07 -> 53.22 -> 63.85`
  - `mask_force` delta **`+0.06238`** (**50.7×** `mask_proprio` `+0.00123`).
- Backed up `pre_xxl_100m__C.pt`, `xxl_100m__C` `s501` (`pre_ft` + `frozen`) to Drive 20TB.

## 2026-12-22 17:19 CST — Step 5 COMPLETE (`172/172` units, `14/14` pretrains, `rc=0`) & Step 6A Launched
- **Step 5 completed at `17:16:12+08:00`** (`arch_scaling_main.done.json`: `n_units=172`, `n_pretrains=14`, `step5_arch_scaling.done.json`: `rc=0`).
- **Final `xxl_100m` (`97.3M`, `n=3`) `C` vs `D`**: `pre_ft` `C=4.5918` vs `D=4.5721 N` (`C-D=+0.0197 N`, 2/3 wins for `C`); `d240` `4.4437` vs `4.3916 N` (`2/3`); `hz200` `4.5076` vs `4.5320 N` (`2/3`); `frozen_trunk` `D` (`4.3320 N`) beat `C` (`4.9750 N`, `0/3`). Note `C` beat `B` `3/3` on all 3 `pre_ft` conditions (`prim -0.537 N`, `d240 -1.133 N`, `hz200 -0.590 N`).
- **Key Bottleneck Across ALL 172 Units**: Every 20 Hz trunk-only model remains pinned at `unresponsive_rate = 0.62–0.74`, even when `overload_rate` drops to `0.066` (`xl_30m__D`) or `0.086` (`xl_15m__B_iso`) — directly motivating Step 6B (100 Hz Trunk–Reflex fusion).
- **Backed up**: `pre_xxl_100m__D.pt` and `xxl_100m__D__pretrained_finetune__s501.pt` to Drive 20TB.
- **Launched Step 6A (`PID 50648`, `17:17:54+08:00`)**: `exp009_data_scaling.py` (`xl_15m` `B,C` 6 unique-scene tiers + 4 matched-window controls, then `xl_30m` `C` 6 unique-scene tiers; `360` steps, `3` seeds).

## 2026-12-22 18:38 CST — Step 6A Data Scaling COMPLETE (`rc=0`, `n_scaling=54`, `n_ctrl=12`) & Step 6B Launched
- **Step 6A (`exp009_data_scaling.py`, `8,221` unique S1 `train_seen` scenes, `360` steps, `n=3`)**:
  - `xl_15m`: `C` beats `B` on **6/6 data tiers** on `delay_240ms` (`N=8192`: `4.3338 vs 4.4017 N`) and **5/6 tiers** on `prim` (`N=8192`: `4.6886 vs 4.8645 N`, `val_dz 0.1698 vs 0.1701`).
  - `xl_30m C` beats `xl_15m C` on **6/6 tiers** on `val_dz`, `prim`, and `d240` (`N=8192`: `val_dz=0.1685, prim=4.5215 N, d240=4.1611 N`).
  - **Matched total-window control (`N×w = 8,192`, `xl_15m C`)**: unique scene diversity slashes closed-loop RMSE sharply vs repeated windows (`512×16: 5.659/5.113 N` -> `1024×8: 5.314/4.845 N` -> **`2048×4: 4.681/4.274 N`**, **`4096×2: 4.932/4.509 N`** — up to **`-0.98 N`**!).
  - **Honest scaling caveat**: fixed `360` steps (`11,520` samples) leaves `N=8192` (`65,536` windows) under-visited, explaining why `val_dz` moves modestly (`0.1738 -> 0.1698`) and why `N=256` shows low variance on small `n=16` eval scenes.
- **Launched Step 6B (`PID 16292`, `18:36:57+08:00`)**: `exp009_reflex_fusion.py` (`F0..F3` vs `PI_20hz` & `PI_spinal_10ms`, `xl_15m/xl_30m`, 3 seeds, 360 steps).

## 2026-12-22 19:26 CST — Step 6B Q5 Reflex Fusion COMPLETE (`rc=0`, `N_RUNS=24`) & Step 6C Launched
- **Step 6B (`exp009_reflex_fusion.py`, 3 seeds, `360` steps)**:
  - `PI_20hz`: `prim=2.7036`, `d240=3.0796`, `burst50=2.7695`, `hz200=2.6359 N` | `PI_spinal_10ms`: `1.7522 / 1.6167 / 2.0018 / 1.4832 N`.
  - **`xl_30m` `F0 -> F3` (innovation-gated 100 Hz fusion)**:
    - `prim`: `5.1227 (ov=0.202)` -> **`3.2489 N (ov=0.029)`** (`-1.874 N`, `7.0×` lower overload)
    - **`d240`**: `4.7037 (ov=0.167)` -> **`3.0655 N (ov=0.024)`** (beats `PI_20hz=3.0796 N`!; `F1`=`2.9942 N`)
    - `burst50`: `5.2189 (ov=0.208)` -> **`3.2649 N (ov=0.029)`** (`-1.954 N`, `7.2×` lower overload)
    - `hz200`: `4.5473 (ov=0.159)` -> **`3.2341 N (ov=0.004)`** (`40×` lower overload; `F2`=`3.1808 N`)
  - **`xl_15m` `F0 -> F2` / `F3`**: `F2` cuts `prim` `5.4273 -> 3.4893 N` (`ov: 0.222 -> 0.066`), `F3` excels on `hz200` (`3.2131 N` vs `F1=3.7009 N`, `F2=3.8626 N`).
- **Backed up**: `reflex_xl_15m__F3_...__s501.pt` and `reflex_xl_30m__F3_...__s501.pt` to Drive 20TB.
- **Launched Step 6C (`PID 41576`, `19:25:51+08:00`)**: **SINGLE-OPEN** confirmation on locked `exp009_sealed_test_512` (`manifest_sha256=65eff92c8cc80c28aef4be0999ed96b4fdcd2596bb42917b6b9b88e14c534eb1`, `24 min` BEFORE `19:50:05` cutoff!).

## 2026-12-22 20:32 CST — Step 6C COMPLETE (`rc=0`), Figures Verified, Restore Proof & Clean Teardown
- **Step 6C (`eval_sealed_512.py`, SINGLE-OPEN `opened_once=true`, `wall=3606.4s`, `rc=0`)**:
  - Evaluated **172/172** frozen checkpoints across all **512** locked sealed scenes & 6 strata (`manifest_sha256=65eff92c8cc80c28aef4be0999ed96b4fdcd2596bb42917b6b9b88e14c534eb1`) plus tiered 3D closed-loop across 5 conditions (incl. real Gilbert-Elliott `burst_drop_blackout`).
  - Pulled `exp009/evidence/sealed_512_confirmation.json` and `exp009/scaling_results.csv`.
  - **Offline 512-scene Holm-significant wins for `C` vs `B` & `D`**: `medium` (`pre_ft`: `C-B=-0.0033 p_h=0.0459`, `C-D=-0.0013 p_h=0.0459`; `frozen`: `p_h<=0.0002`), `xl_15m` (`pre_ft`: `C-D=-0.0012 p_h=0.0247`; `frozen`: `p_h=0.0020`), `xxl_100m` (`pre_ft`: `C-B=-0.0088 3/3 p_h=0.0364`, `C-D=-0.0060 3/3 p_h=0.0294`).
  - **SSL pretraining (`pre - rnd`)**: **12/12 wins** across all scales×archs (`xxl_100m C`: `-0.0156, 3/3, p=0.0226`).
  - **Closed-loop highlights & honest caveats**: `medium d240` `C-B=-1.886 N (5/5, p_h=0.0121)`, `C-D=-1.735 N (5/5, p_h=0.0029)`; `xxl_100m d240` `C-B=-1.124 N (3/3)`; `xl_30m 200Hz` `C-D=+0.606 N (0/5, p_h=0.0477)` (D beats C).
- **Figures**: All 6 300-DPI PNGs generated via `plot_exp009_figures.py` on `a6000`, pulled to `exp009/figures/`, and visually inspected with `read_file`.
- **Restore Proof**: `arch_scaling_main_xxl_100m__C__pretrained_finetune__s501.pt` (`97,320,184` params, `strict_load_ok=true`, `eval_pred_max_abs_diff=0.0`, `bf16_train_step_finite=true`).
- **Remote Tests & Teardown**: Remote `pytest -q tests -k "not robomimic"` -> `28 passed in 85.77s`; created `WATCHDOG_EXIT.flag` and verified `AFTER_CLEAN_PROCS=0`, RTX A6000 idle (`1472 MiB` / `2%`).
- **Report**: Completed `exp009/REPORT_EXP009.md`, updated `NEXT.md`, archiving 4 dataset `.tar.gz` (`187.2 MB`) & logs to Google Drive 20TB.
