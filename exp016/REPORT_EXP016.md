# Exp016 正式报告 — 评测审计、推物过冲拆解与 2×2 几何/异步历史解耦对照

- **分支与代码基准**：`research/exp010-physical-time`（合并提交 `39efed6`），所有新增代码、测试、证据均隔离于 `exp016/`，历史目录（`open_gen/`、`experiments/`、`exp008/`–`exp015/`、`exp011_mve/`、`exp011b/`、`data001/`）**零修改**。
- **算力平台**：实验室单卡 `NVIDIA RTX A6000`（`49,140 MiB` VRAM，Dual Xeon Gold 6248R 48 物理核 / 256 GB RAM），远端工作目录 `C:\opengen_exp016\`。
- **并发校准（`a6000_concurrency_calibration.json`，已排除 `w=4` 缓存续跑干扰）**：
  - `w=4`（fresh）：`180.4s`，`1.33 units/min`，`3.53 GB` 进程显存
  - `w=8`（fresh）：`209.1s`，`2.30 units/min`（`1.73×`），`11.73 GB / 49.14 GB` VRAM，`91%` GPU 利用率
  - **`w=12`（fresh，选用）**：`230.3s`，**`3.13 units/min`（`2.35×`）**，`17.08 GB / 49.14 GB` VRAM，`91%` GPU 利用率，`87°C`
- **检查点清单**：`50` 个 `Exp016` 新训最优权重（`step2_2x2` `30` + `step3_5seed` `8` + `step3_8m` `12`，合计 `645.8 MB`），完整 SHA-256 清单见 [remote_checkpoint_manifest.json](evidence/remote_checkpoint_manifest.json)。结项时 A6000 显存已清零空闲（`1,035 / 49,140 MiB`，利用率 `2%`，温度 `66°C`）。

---

## 一、Step 1 零重训评测审计（复用 72 个 Exp015 Phase 2 冻结权重）

1. **Step 1A（权重严格绑定）**：`72/72` 归档检查点全部通过 `(task, arch, seed, scale=2M, d_out, config_hash, checkpoint_sha256, state_dict_sha256)` 核验，`0` 不匹配、零回退。
2. **Step 1B（双 180 ms 内部一致性复核）**：
   - 在 `fixed_pad_len=108` + `strict_fp32=True`（`allow_tf32=False`、`autocast=False`）下，全部 **`24/24` 组 Push 模型 × 种子严格零差异（`max_abs_action_diff = 0.0`）**。
   - 在 `OCG-BilinearJ-CT / push / s303` 深挖中，所有 `isolated_*` 与 `swapped_pair` 均保持 `0.0` 差值，而 `orig_6cond_mix` 在不同批条件混合下确实复现了显著动作分叉（`BF16/TF32`：`first_diff_step=2, max_abs=1.8086, traj_1mm_step=20`；`strict_fp32`：`first_diff_step=0, max_abs=0.7748, traj_1mm_step=83`；`fixed108 + strict_fp32` 混批：`first_diff_step=0, max_abs=0.7153`）。
   - *说明*：历史 Exp015 的完整跨平台（Colab A100 vs Lab A6000）及队列种子（`ep_seed*13+7` vs `ep_seed+777`）复现将在独立目录 `exp016_diag/` 中补齐。
3. **Step 1C（抓取末段 0.60 s 失效分类）**：
   - `test_sealed` 水平搬运距离复核：**`36/48` 回合 `< 38 mm`**（`min=5.6 mm, median=31.7 mm, max=50.3 mm`）。
   - `OCG-EntityGraph-CT / grasp / s303 / VDelay_400ms` 中 `47/48` 到达 Stage 5、`12/48` 通过 Stage 6，**全部 `35` 例失败均落入 `steady_offset_unclassified`**（非掉落、非夹爪重开、非回摆、非水平越界；轨迹已存 [step1c_entitygraph_grasp_s303_400ms.npz](evidence/trajectories/step1c_entitygraph_grasp_s303_400ms.npz) 供后续分解 `dx/dy/dz`）。
4. **Step 1D（`S8_dup_burst_4x` 重复包与 108 截断剥离）**：
   - **解除 `max_window_events=108` 截断（`Q2_dup4x_full_cap432`）后**：`Ref-MW-CTAttn` 与 `Ref-Sync-ZOH-Grid` 在 Grasp/Push `6/6` 种子上与 `Q1_raw_S0` **严格 `0.0 pp` 差异**，`OCG-BilinearJ-CT` 抓取保持 `100.0 / 100.0 / 97.9%`（对比截断 `Q4`: `64.6 / 79.2 / 2.1%`）。
   - **仅缩短历史而不复制包（`Q3_short_history_27`, `window_s=0.224s`）完美复现了原 `S8` 的名次反转**：`Ref-MW-CTAttn` Push `s202/s303` 从 `31.2%/29.2%` 跃升至 **`56.2%/60.4%`**（与 `Q4`: `58.3%/62.5%` 一致），而 `Ref-Sync-ZOH-Grid` Push 三种子从 `52.1/37.5/47.9%` 跌至 `2.1/20.8/25.0%`，Grasp 上两类参考基线全员归 `0.0%`。
5. **Step 1E（推物两帧外推与过冲五路拆解，`3` 种子均值）**：
   - 在 `diag_explore_016` / `test_sealed` 双验证集上趋势完全一致：
     - **`OCG-EntityGraph-CT` (`VDelay_400ms`)**：`E1_orig = 16.7%/18.1% (过冲 104.4/106.6 mm)` → 仅关物体两帧外推 **`E2_no_obj_extrap = 41.0%/45.8% (过冲 80.7/81.9 mm)`**（`+24.3/+27.7 pp`）；仅关腕部速度积分 `E3_no_wrist_integ = 0.0%/0.7% (过冲 191.2/195.0 mm)`。
     - **`OCG-BilinearJ-CT` (`VDelay_400ms`)**：`E1_orig = 12.5%/15.3%` → `E2 = 13.2%/16.0%`（无同等改善），`E3 = 19.4%/24.3%`。
     - **诊断上限 `E5_oracle_obj_upper_bound`（严格标注 `diagnostic_upper_bound_only=True`，不混入部署对比）**：`400 ms` 下 `BilinearJ` 达 `77.8%/72.9%`（过冲 `25.4/36.0 mm`），`EntityGraph` 达 `77.1%/70.8%`（过冲 `50.9/57.1 mm`）。
   - **示范与接触力核查**：220 条 Push 示范（`44,000` 控制帧）中，`cfrc_ext_nonzero = 0.0`、`touch_force_nonzero = 0.0`；`||action|| < 0.15` 占比 `48.0%`。

---

## 二、Step 2 严格受控 2×2 几何 × 异步历史对照（全新确认集 `test_confirm_016`）

全部 5 个模型共享**完全相同的** `SharedSnapshotAndGeometryExtractor`（`float64` 因果过滤、最新快照、有效掩码、有界 4 基底年龄、**零物体外推、零腕部积分**）与 `SharedKinematicSpatialReadout`。

| 任务 | 模型 | 参数量 | `S0` | `StressNT` (`S1..S9`, `S8_432`) | `LD180–400` | `IF_SR` | `LongCarry` | `GoalShift` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Grasp | `A_Sync_Base` | ~2.0M | 24.3% | 18.8% | 22.9% | 18.1% | 0.0% | 0.0% |
| Grasp | `B_Sync_Geo` | ~2.0M | 100.0% | 84.9% | 74.5% | 63.9% | 99.3% | 99.3% |
| Grasp | `C_Async_Base` | ~2.0M | 16.0% | 16.7% | 16.7% | 13.2% | 0.0% | 0.0% |
| Grasp | `D_Async_Geo` | ~2.0M | 100.0% | 88.8% | 73.1% | 47.2% | 97.9% | 97.9% |
| Grasp | `R_Latest_Geo_MLP` | ~0.16M | **100.0%** | **93.9%** | **75.7%** | **66.0%** | 93.1% | 93.8% |
| Push | `A_Sync_Base` | ~2.0M | 33.3% | 27.6% | 32.2% | 21.5% | NA | NA |
| Push | `B_Sync_Geo` | ~2.0M | 44.4% | 56.6% | 44.2% | 11.1% | NA | NA |
| Push | `C_Async_Base` | ~2.0M | 25.7% | 32.2% | **45.8%** | **39.6%** | NA | NA |
| Push | `D_Async_Geo` | ~2.0M | 66.0% | 39.8% | 10.9% | 5.6% | NA | NA |
| Push | `R_Latest_Geo_MLP` | ~0.16M | **84.7%** | **66.0%** | 38.4% | 15.3% | NA | NA |

### 关键配对差值（`3` 种子 `101/202/303`）
- **显式相对几何主效应（`B−A`, `D−C`）**：
  - `Grasp`：`B−A` `S0=+75.7 / StrNT=+66.0 / LD180+=+51.6 pp`（均 `3/3` 正）；`D−C` `S0=+84.0 / StrNT=+72.1 / LD180+=+56.5 pp`（均 `3/3` 正）。`LongCarry (>=75mm)` 与中途改目标上无几何基线全为 `0.0%`，加几何后跃升至 `93.1%–99.3%`。
  - `Push`：`D−C` 在 `S0` 提升 `+40.3 pp (3/3)`，但在 `LD180–400` 暴跌 **`-35.0 pp (0/3)`**、`IF_SR` 暴跌 **`-34.0 pp (0/3)`**！
- **无历史几何参照 `R_Latest_Geo_MLP`（`155K` 参数）**：在 Grasp `StrNT (93.9%)` 与 Push `S0 (84.7%) / StrNT (66.0%)` 均全面压过两个 `2M` 时序模型。
- **并发下 `B=1` 延迟注记**：表内 `latency_b1_a6000` P99（`41–108 ms`）是在 `w=12` 满载并行竞争下测得，不可直接视为独占 GPU 实时延迟，需在 `exp016_diag/` 中独占复测。

---

## 三、Step 3 五种子确认与 `2M → 8M` 条件扩模

### 5 种子 `D_Async_Geo − B_Sync_Geo` 配对确认（`2M`, `101/202/303/404/505`）

| 任务 | 指标 | 均值差值 (SD) | 正向种子 | 逐种子差值 (`s101, s202, s303, s404, s505`) | 门禁 (`>=+3.0pp, >=4/5`) |
|---|---|---:|---:|---|---|
| Push | `sr_s0` | `+21.67 pp` (27.35) | 3/5 | `+33.3, +37.5, -6.2, -8.3, +52.1` | — |
| Push | `sr_stress_nontrunc_mean` | `-1.20 pp` (24.76) | 2/5 | `-18.1, -13.7, -18.5, +4.4, +39.8` | FAIL |
| Push | `sr_long_delay_180_400_mean` | **`-19.44 pp`** (25.38) | 1/5 | `-56.9, -16.7, -26.4, -9.7, +12.5` | FAIL |
| Push | `if_sr` | `-8.33 pp` (9.88) | 1/5 | `-16.7, +8.3, -8.3, -10.4, -14.6` | FAIL |
| Grasp | `sr_s0` | `+0.42 pp` (0.93) | 1/5 | `+0.0, +0.0, +0.0, +0.0, +2.1` | — |
| Grasp | `sr_stress_nontrunc_mean` | **`+3.61 pp`** (8.07) | **4/5** | `+16.0, -6.2, +2.1, +1.2, +5.1` | **PASS** |
| Grasp | `sr_long_delay_180_400_mean` | **`+3.47 pp`** (23.79) | **4/5** | `+25.7, -34.7, +4.9, +0.7, +20.8` | **PASS** |
| Grasp | `if_sr` | `-9.17 pp` (31.41) | 2/5 | `+22.9, -58.3, -14.6, -8.3, +12.5` | FAIL |

### `8M` 配对扩模结果（`3` 种子 `101/202/303`，精确参数量 `8.00M ± 0.03%`）

| 任务 | 模型 | 参数量 | `S0` | `StrNT` | `LD180–400` | `IF_SR` | 相对 `2M` `LD180+` 变化 |
|---|---|---:|---:|---:|---:|---:|---:|
| Grasp | `B_Sync_Geo` | 8,002,510 | 100.0% | 86.3% | 72.7% | 59.7% | `-1.85 pp` (`-13.9, +0.7, +7.6`) |
| Grasp | `D_Async_Geo` | 8,001,660 | **100.0%** | **92.6%** | **85.4%** | **72.2%** | **`+12.27 pp`** (`+13.2, +31.2, -7.6`) |
| Push | `B_Sync_Geo` | 8,002,125 | 50.7% | **57.9%** | **51.9%** | **13.9%** | `+7.64 pp` (`+16.0, +16.7, -9.7`) |
| Push | `D_Async_Geo` | 8,001,275 | **61.1%** | 42.6% | **11.3%** | 5.6% | `+0.46 pp` (`+13.9, -15.3, +2.8`) |

- **结论**：**Grasp 上 `D_Async_Geo` 随规模扩至 `8M` 稳步扩大优势（`LD180+`: `85.4%` vs `72.7%`, `IF_SR`: `72.2%` vs `59.7%`）；但 Push 上扩模完全无法修复 `D_Async_Geo` 的长延迟崩塌（`10.9% → 11.3%` vs `B_Sync_Geo` `51.9%`），证明其根源不在容量而在状态更新与延迟几何交互机制。**

---

## 四、证据位置与复核限制

- **本地证据**：`exp016/evidence/`（`summary_exp016_step{1,2,3}.json`、`ledger_exp016_step{2,3_5seed,3_8m}.jsonl`、`a6000_concurrency_calibration.json`、`remote_checkpoint_manifest.json`、`trajectories/*.npz`）
- **远端权重**：`a6000:C:\opengen_exp016\work\units\{step2_2x2,step3_5seed,step3_8m}\*\ckpt_best.pt`（50 个，SHA-256 已登记）
- **待跟进（Part II `exp016_diag/`）**：历史 Exp015 180 ms 原种子/分批复现、Push `cfrc_ext`/`mj_contactForce` 与物理停推指标重算、`E1–E5` 分种子表与同快照因果分叉、Step 1C `s303` 35 例 `dx/dy/dz` 拆解、帧间扰动纠偏方向余弦检验、以及独占 GPU `B=1` P99 延迟复测。
