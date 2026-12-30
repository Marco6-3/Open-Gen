# OpenGen-Lab 研究交接

## 2026-12-30 · Exp016 补充诊断（`exp016_diag/`，零新训练）完成与一页中文结论归档

[一页中文诊断结论](exp016_diag/DIAGNOSTIC_CONCLUSION_CN.md) · [Diag 0 运行时与独占延迟](exp016_diag/evidence/diag0_runtime_and_latency.json) · [Diag 1 历史 180 ms 复现](exp016_diag/evidence/diag1_exp015_180ms_replay.json) · [Diag 2 接触力与停推 v2](exp016_diag/evidence/diag2_push_contact_and_braking_v2.json) · [Diag 3 同快照分叉](exp016_diag/evidence/diag3_contact_snapshot_fork.json) · [Diag 4 帧间纠偏余弦](exp016_diag/evidence/diag4_interframe_direction_audit.json) · [离线汇总](exp016_diag/evidence/offline_diag_summary.json)

- **运行状态**: 在 `Exp016` 自然收官归档且 `a6000` 空闲后，于独立目录 `exp016_diag/` 完成全部零训练补充诊断（`EXIT_CODE=0`，**0 新训练、0 扩模、0 覆盖 `exp013`–`exp016`**）。结项确认 `a6000` 空闲（`1,035 / 49,140 MiB`, `2%` util, `68°C`）。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备与版本核验**: `a6000`（`RTX A6000 cc 8.6`, `Windows 10`, `PyTorch 2.4.1+cu124`, `MuJoCo 4.0.1`, `numpy 2.0.1`）vs `Exp015`（`A100 cc 8.0`, `PyTorch 2.14.1+cu130`, `MuJoCo 4.2.0`, `Linux`）；独占 GPU `B=1` P99 延迟全部满足 `50 Hz (<20 ms)`：`R` `6.38–6.74 ms`, `B_Sync_Geo` `13.21–14.74 ms`, `D_Async_Geo` `16.50–17.87 ms`。本地 `ruff`（`exp014–016, exp016_diag`）与 `pytest`（`exp016/tests`, `exp016_diag/tests`）通过。
  - **训练**: **0 步**（严格复用冻结权重与轨迹）。
  - **任务评测与诊断核心发现**: ① 历史 `ep_seed*13+7` 下 `fp32_fixed108`/`b48`/`b1` 严格 `max_abs_action_diff == 0.0`（`8/48` vs `8/48`），而 `bf16_tf32_dyn` 在 step 2 分叉（`max_abs=1.7734`, `6/48` 翻转）；② 双独立 workcell 证实 `Push` 的 `raw_cfrc_ext == 0.0 N`、`touch_force == 0.0 N`（`mj_contactForce` 真实接触力 `45.27 N`）；③ 同接触快照分叉中 `F5` 过冲 `0.0 mm`、`F4` 专家接管 `SR=87.5%–95.8%`、`F2` 仅改位置暴跌至 `1.4%–4.2%`、`F3` 同时修正位置与速度在 `400 ms` 回升至 `65.3%–69.4%`（`10 ms` 仍落后 `F4` 约 `39–43 pp`）；④ `s303` Grasp 35 例未分类失败 **`35/35` 为纯 Z 轴抬高 `+77.49 mm`**（水平仅 `14.27 mm`, `0` 掉落）；⑤ 帧间扰动 `Grasp` 下 `D_Async_Geo` 纠偏余弦 `+0.116 (58.1%)` > `B (+0.068)` > `R (-0.040)`；`Push` 因力通道为 0 几乎不可观，三模型余弦均为负。
- **证据位置**: `exp016_diag/` · `exp016_diag/evidence/` · 云盘 `H:\我的云端硬盘\OpenGen-Research\Exp016_PostDiag_A6000\`
- **实际跑过的核心命令**: `python -m exp016_diag.offline_analyses`、`C:\opengen_exp009\venv\python.exe -u -m exp016_diag.remote_diag_suite`、`C:\opengen_exp009\venv\python.exe -u -m exp016_diag.verify_cfrc_unmutated`
- **未完成项 / 下一步**: 补齐 Push 真实接触力传感器后做“接触力开关 × 少量 DAgger 接触后刹车纠错示范”的 2×2 最小对照（MJPC 延后，Rerun 留待真机日志接入）。
- **下一条可执行命令**:
  ```powershell
  python -m pytest -q exp016/tests exp016_diag/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp014 exp015 exp016 exp016_diag; git diff --stat -- open_gen/ experiments/ exp008/ exp009/ exp010/ exp011_mve/ exp011b/ exp012/ exp013/ exp014/ exp015/ data001/
  ```

---

## 2026-12-30 · Exp016 全套（Step 1 零重训审计 72 权重 + Step 2/3 共 50 新训单元）A6000 收官归档

[Exp016 正式报告](exp016/REPORT_EXP016.md) · [Exp016 实验章程](exp016/CHARTER_EXP016.md) · [Step 1 汇总](exp016/evidence/summary_exp016_step1.json) · [Step 2 汇总](exp016/evidence/summary_exp016_step2.json) · [Step 3 汇总](exp016/evidence/summary_exp016_step3.json) · [50 权重哈希清单](exp016/evidence/remote_checkpoint_manifest.json)

- **运行状态**: 实验室 `NVIDIA RTX A6000`（`49,140 MiB`）已完成 **Exp016 全套三阶段**（`1A–1E` 零重训审计 + `30` 个 Step 2 `2M` 单元 + `8` 个 Step 3 5 种子补测 + 自动门禁触发 `12` 个 `8M` 配对扩模 = **50/50 新训单元，`645.8 MB`**），结项显存已清零空闲（`1,035 / 49,140 MiB`，利用率 `2%`，温度 `66°C`）。历史目录（`open_gen/`、`experiments/`、`exp008/`–`exp015/`、`exp011_mve/`、`exp011b/`、`data001/`）**零修改**。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与门禁**: 本地 `pytest -q exp014/tests exp015/tests -rs` **`237 passed, 3 skipped`**；远端 `a6000` 补跑 `NEXT.md` 指定的 3 项 MuJoCo 测试 **`3 passed in 51.80s`**；`exp016/tests` 本地 `10 passed in 3.24s`、远端 `10 passed in 7.22s`，`ruff` 0 报错；A6000 并发校准：`w=4` `1.33 units/min` → `w=8` `2.30 units/min` (`91%` GPU) → **`w=12` `3.13 units/min` (`2.35×`, `17.1 GB`, `91%` GPU)**。
  - **训练（50 个独立单元，`T3a` 双视图监督，共享无外推抽取与读出头）**: `step2_2x2`（`A/B/C/D/R × {push, grasp} × {101, 202, 303}` = 30 单元，`w=12`, `60m25s`）+ `step3_5seed`（`B/D × {push, grasp} × {404, 505}` = 8 单元）+ `step3_8m`（`B/D × {push, grasp} × {101, 202, 303}` = 12 单元，`w=4`, `98%` GPU util）。
  - **任务评测**: Step `1A` `72/72` SHA-256 与任务绑定通过；Step `1B` `fixed108 + strict_fp32` 下 `24/24` 内部零差异（`orig_6cond_mix` 复现动作分叉）；Step `1C` `s303 400ms` 抓取 `47/48` 过 Stage 5、`12/48` 过 Stage 6（35 例全为 `steady_offset_unclassified`）；Step `1D` 证实 `S8` 反转完全由 `108` 截断引起（无截断 `Q2_dup4x_full_cap432` 下 `MW-CTAttn`/`Sync-ZOH` `6/6` 零差异）；Step `1E` 关物体两帧外推使 `EntityGraph` Push `400 ms` 从 `16.7%/18.1%` 升至 `41.0%/45.8%`；Step 2/3 在全新确认集 `test_confirm_016` 证实 Grasp 跃升主要来自显式相对几何（`B−A: +66.0 pp`, `D−C: +72.1 pp`, `LongCarry` `93.1%–99.3%`），无历史 `R_Latest_Geo_MLP`（`155K`）取得 Push `S0=84.7%/StrNT=66.0%` 与 Grasp `StrNT=93.9%`；**5 种子下 `D_Async_Geo` 在 Grasp 触发 `8M` 门禁并在 `8M` 进一步提升至 `LD180+=85.4%`（vs `B 72.7%`），但在 Push 上 `2M`（`-19.44 pp, 1/5`）与 `8M`（`11.3%` vs `51.9%`）均持续崩塌**。
- **证据位置**: [exp016/REPORT_EXP016.md](exp016/REPORT_EXP016.md) · `exp016/evidence/` · 云盘 `H:\我的云端硬盘\OpenGen-Research\Exp016_A6000\` · 远端权重 `a6000:C:\opengen_exp016\work\units\`
- **实际跑过的核心命令**: `exp016.step1_audit_and_push_diag --part all/--part 1e`、`exp016.a6000_parallel_orchestrator --mode calibrate/step2_train_2x2/step3_confirm_and_scale --workers 12`
- **未完成项**: 独立目录 `exp016_diag/` 补充诊断（历史 Exp015 180 ms 原种子/分批复现、真实 `mj_contactForce` 与停推指标 v2、同快照因果分叉、Step 1C 35 例 `dx/dy/dz`、帧间扰动纠偏方向余弦检验与独占 `B=1` P99 延迟）。
- **下一条可执行命令**:
  ```powershell
  python -m pytest -q exp016/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp016
  ```

---

## 2026-12-29 · Exp014 和 Exp015 合入默认研究分支

后续研究从 `research/exp010-physical-time` 继续。Exp014（`8380dec`）与 Exp015（`0f07163`）都基于 Exp013（`a362867`）。`research/capability-codesign`（`c981548`）的联合设计记录已完整保留在下方 12 月 25 日的交接中。`main` 仍指向上游原版。

- **Exp014** 已完成 A6000 首轮诊断。见[结果摘要](exp014/reports/MORNING_DIGEST_EXP014.md)和[队列终态](exp014/evidence/queue_final_status.json)。
- **Exp015** 已完成 A100 上的 Phase 0–2，确认阶段 72/72 个单元完成。Phase 3 和 Phase 4 尚未启动。见[交接](exp015/NEXT.md)、[阶段状态](exp015/evidence/campaign_status.json)和[实验账本](exp015/evidence/ledger_exp015.jsonl)。
- **本次核验** `git merge-tree --write-tree 8380dec 0f07163` 无冲突。两个实验目录的 Git 树与来源提交逐一相同。合并前在独立工作目录运行 `python -m pytest -q exp014/tests exp015/tests -rs --disable-warnings --tb=short --basetemp="$shortPath"`，其中 `$shortPath` 为全新短路径。CPU 测试 237 项通过，3 项因缺少 MuJoCo 跳过。本次未启动 GPU 训练或正式闭环评测。

下一步可在已安装 MuJoCo 的环境补跑以下三项测试。继续 Phase 4 之前，应先检查 [runner.py](exp015/runner.py) 中任务、训练种子与权重是否逐一对应，并复核 Push 的两组 180 ms 条件。下文按归档时点保留原有记录。

```bash
python -m pytest -q exp014/tests exp015/tests -k "isolated_kinematic_controller_cannot_read_live_mujoco_state or closed_loop_mujoco_falsification_rollouts or mujoco_physics_rollout_when_installed" -rs
```

---

## 2026-12-29 19:30 · Exp014 Wave 1（014-0 / A / B / C 首轮）A6000 完整收官、Google Drive 归档与 GitHub 推送

[Exp014 实验章程](exp014/CHARTER_EXP014.md) · [Exp014 完整清晨摘要](exp014/reports/MORNING_DIGEST_EXP014.md) · [Exp014 权重哈希清单](exp014/evidence/remote_checkpoint_manifest.json) · [Exp014 队列终态](exp014/evidence/queue_final_status.json) · [Exp014 最新心跳](exp014/evidence/latest_daemon_heartbeat.json) · [Exp013 正式报告](exp013/REPORT_EXP013.md)

- **运行状态**:
  1. **Wave 1 全部 5 个排队任务 100% 一次通过并释放 GPU**：实验室单卡 `NVIDIA RTX A6000`（`DESKTOP-OKA66E6`）后台任务计划程序守护 `OpenGen_Exp014_Daemon` 自 `2026-12-26 12:13` 连续运行至 `2026-12-28 11:25`（累计约 **47.2 小时**，**0 失败、0 重试、0 `stderr` 报错**），完成后优雅退出释放 GPU（`daemon_state = idle_queue_complete`，显存 `1,043 / 49,140 MiB`，利用率 `2%`，温度 `68°C`，剩余磁盘 `283.03 GB`）。
  2. **任务逐项耗时**:
     - `00_disconnect_smoke`: `completed`（`attempts=1`, `4.50 min`）
     - `01_exp014_0_audit`: `completed`（`attempts=1`, `165.75 min`）
     - `02_exp014_a_kinematics`: `completed`（`attempts=1`, `366.64 min`）
     - `03_exp014_b_decoupled`: `completed`（`attempts=1`, `1,699.86 min`）
     - `04_exp014_c_round1_reach_push`: `completed`（`attempts=1`, `595.41 min`）
  3. **云盘与 GitHub 双归档**：
     - **Google Drive**（`H:\我的云端硬盘\OpenGen-Research\Exp014_A6000\`）：完整备份全部证据 `evidence/`、摘要 `reports/`、队列与心跳 `queue/` & `heartbeat/`、运行日志 `logs/`、源码 `source/exp014/` 以及全部 **438 个最佳权重与完成标记文件**（`183 × ckpt_best.pt` + `36 × head_best.pt` + `183 × train_complete.json` + `36 × head_done.json`，合计 `1,427.65 MB`，全部通过 SHA-256 逐文件校验；8.47 GB 断点续训临时快照 `ckpt_latest_a/b.pt` 仍完整留存于远端 `a6000:C:\opengen_exp014\checkpoints\`）。
     - **GitHub**（分支 `research/exp014-diagnosis` → `Marco6-3/Open-Gen`）：提交全部代码、完整 `exp014/evidence/`（`ledger_exp014_{0,a,b,c}.jsonl`、`summary_exp014_{0,a,b,c}.json`、`remote_checkpoint_manifest.json`、`queue_final_status.json`、`latest_daemon_heartbeat.json`）与最新 `exp014/reports/MORNING_DIGEST_EXP014.md`；零大文件 `.pt` 入库、零修改历史实验目录。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与门禁**:
    - `01_exp014_0_audit`：`60/60` 历史权重 SHA-256 `verified=True`，9 项因果与数值门禁 `gate_passed=True`（`no_future_leakage=True`），原版 `SR_legacy` 复现最大误差 `0.00e+00`；300ms 修正口径 `SR_corrected` 与 30ms `SR_legacy` 在 C0 上差值仅 `0.0–1.4 pp`。
    - 归档后静态检查与单测：`ruff check --select F,I,E9 exp014` 与 `pytest -q exp014/tests` 复核通过；历史目录 `git diff --stat` 为空。
  - **训练（A6000 共完成 `183` 个主干模型 + `36` 个冻结特征动作头训练单元）**:
    - `014-A`: `51` 单元（`A1_fk`, `A2_spatial_delta`, `A3_cross_modal_ik`, `A5_60ep` × 4 架构 × 3 种子 + `MW-CTAttn` `180ep` × 3 种子）；
    - `014-B`: `144` 单元（3 任务 × 4 架构 × 3 种子 × `[B2, B3_frozen, B3_joint, B1]`）；
    - `014-C`: 复用 `014-B` 共有检查点并补训 `Sync-ZOH-Age-Delta`、`Sync-Extrapolation`（Reach + Push）。
  - **任务评测核心结果（详见 [MORNING_DIGEST_EXP014.md](exp014/reports/MORNING_DIGEST_EXP014.md)）**:
    1. **014-A 运动学诊断**：原版异步架构并非学不会正运动学（`A1_fk`: `MW-CTAttn 0.0114` vs `Sync-ZOH 0.0094`），瓶颈断崖出现在 **`A2` 空间差值 $p_{\text{goal}}-p_{\text{ee}}$**（`MW-CTAttn 0.4518`, `LMW-Mamba 0.4881` vs `Concat-MLP 0.0506`）；3 倍训练时长（`180ep`）仅把 `MW-CTAttn` Reach 闭环从 `7.6%` 提到 `18.1%`。
    2. **014-B 状态估计与控制解耦**：
       - `Reach`：`B2` 解耦让 `Sync-ZOH` 从端到端 `82.6% / 70.1%` 升至 **`97.9% / 96.6%`**（持平经典 `AsyncEKF/ConstVel` `97.3%`），但 `MW-CTAttn`（`12.5% / 7.6%`）与 `LMW-Mamba`（`18.1% / 10.4%`）仍无法通过解耦恢复。
       - `Push`：零参数经典基线 `B4_Classical-ConstVel` 达 **`S0=75.0%, S4_180ms=62.5%, 未见=47.6%`**，`B3_frozen::Sync-ZOH-Age` 未见达 **`47.5%`**。
       - `Grasp`：神经网络 25D 状态估计严重失真（NRMSE `0.28–0.64`，`B2` 全部 `<12%`）；经典 `AsyncEKF/ZOH` `S0=100.0%`，但 `180ms` 纯延迟骤降至 `10.4–16.7%`。
    3. **014-C 时间感知强同步基线挑战**：
       - **物理外推同步模型在 Reach 与 Push 上均已反超原版 `MW-CTAttn` 与 `LMW-Mamba`**：`Reach` 下 `Decoupled_B2::Sync-ZOH` 未见 **`97.1%`**（`10–400ms` 均值 **`97.9%`**）；`Push` 下 `Decoupled_B2::Sync-Extrapolation` 未见 **`42.6%`**（`10–400ms` 均值 **`53.4%`** vs `E2E::MW-CTAttn` `35.7% / 40.0%`）。
       - **两项单变量机制结论**：纯乱序效应（`S7 - S5`）全模型接近 **`0.0%`**（`±0.7%` 内）；直接喂原始线性 `age`（`Sync-ZOH-Age`）在 OOD 大延迟下反而退化（Reach `10–400ms` `86.8% → 63.8%`），与 `Exp015` 在 Colab A100 上的独立发现完全一致。
- **实际跑过的核心命令**:
  - 远端 A6000 脱机队列执行：`C:\opengen_exp009\venv\python.exe -u -m exp014.scheduler --root-dir C:\opengen_exp014 --repo-root C:\opengen_exp014\source --exp013-work-dir C:\opengen_exp013\work_full --action daemon`
  - 证据与权重归档：生成 438 文件 SHA-256 清单并流式同步至 `H:\我的云端硬盘\OpenGen-Research\Exp014_A6000\`，推送分支 `research/exp014-diagnosis` 至 `https://github.com/Marco6-3/Open-Gen.git`。
- **证据位置**:
  - GitHub (`research/exp014-diagnosis`)：[exp014/reports/MORNING_DIGEST_EXP014.md](exp014/reports/MORNING_DIGEST_EXP014.md) · `exp014/evidence/`（`summary_exp014_{0,a,b,c}.json`、`ledger_exp014_{0,a,b,c}.jsonl`、`remote_checkpoint_manifest.json`、`queue_final_status.json`、`latest_daemon_heartbeat.json`）
  - Google Drive：`H:\我的云端硬盘\OpenGen-Research\Exp014_A6000\`（含全部 438 个最佳权重、证据、日志与源码）
  - 远端 A6000：`C:\opengen_exp014\`（含完整 `checkpoints/` 含 `ckpt_latest_a/b.pt`）
- **未完成项**:
  1. 结合 `Exp014 Wave 1` 与 `Exp015 Phase 1–2`（`OCG-EntityGraph-CT`、`MRH-FastSlowCascade`、`Sync-Extrapolation`）的交叉结论，规划下一阶段：`Exp014-D/E/F`（跨模态融合消融、Scaling 与 `212-robot` 真实时序回放）与 `Exp015 Phase 3–4` 的合流与 A6000 / RTX 5060 算力分配。
- **下一条可执行命令（复核 Exp014 静态门禁、单测与历史目录零改动）**:
  ```powershell
  .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp014; python -m pytest -q exp014/tests; git diff --stat -- open_gen/ experiments/ exp008/ exp009/ exp010/ exp011_mve/ exp011b/ exp012/ exp013/ data001/
  ```

---

## 2026-12-26 12:38 · Exp014 立项、全套门禁验收、A6000 任务计划程序断连实测通过与 Wave 1（014-0 → 014-A → 014-B → 014-C 首轮）脱机队列启动

[Exp014 实验章程](exp014/CHARTER_EXP014.md) · [Exp014 调度器](exp014/scheduler.py) · [Exp014 一键同步脚本](exp014/sync_from_a6000.ps1) · [断连验证记录](exp014/evidence/00_disconnect_smoke_verified.json) · [Exp014 清晨摘要](exp014/reports/MORNING_DIGEST_EXP014.md) · [Exp013 正式报告](exp013/REPORT_EXP013.md)

- **运行状态**:
  1. **分支与立项**：已在 `a362867` 基础上合并 `marco/research/capability-codesign`（`c981548`），新建独立分支 `research/exp014-diagnosis` 并完成 `exp014/`（**Exp014 — Diagnosing Asynchronous Representation and Control Bottlenecks**）的实验章程、双口径多阶段评分器、严格因果单变量压力测试套件（`S0–S11` + `10–400ms` 纯视觉延迟扫描）、`float64` 因果同步重采样与时间感知强基线、25D 全状态隔离运动学控制器（`IsolatedKinematicModel`）与异步乱序回放 `AsyncEKF`、真断点续训器（`ckpt_latest_a/b.pt` 双槽原子轮换）及独立后台队列调度器。
  2. **A6000 脱机断连实测 100% 通过**：确认远端 `a6000` 交流电睡眠超时为 `0x00000000`（永不休眠）；通过 **Windows 任务计划程序（`OpenGen_Exp014_Daemon`，守护进程 `PID=49216`，父级为系统服务 `svchost.exe`，彻底脱离 `sshd.exe`）** 启动队列后，在**完全断开全部 SSH 连接 6 分钟**期间，`00_disconnect_smoke` 连续完成 `1,440` 步 GPU 训练与原子检查点更新并自动无缝切换至 `01_exp014_0_audit`。
  3. **Wave 1 过夜队列已挂载运行**：远端 `C:\opengen_exp014\queue\` 已按序排入 `01_exp014_0_audit`（运行中）→ `02_exp014_a_kinematics` → `03_exp014_b_decoupled` → `04_exp014_c_round1_reach_push`（总预计连续耗时约 `19.5h`）。本机笔记本 22:30 正常关机完全不影响 A6000 夜间执行；每阶段结束自动更新 `C:\opengen_exp014\reports\MORNING_DIGEST_EXP014.md`。
  4. **历史零修改校验通过**：`open_gen/`、`experiments/exp_001*..exp_007*`、`exp008/`..`exp013/`、`exp011_mve/`、`exp011b/`、`data001/` **零修改**；全程 **0 Colab GPU 消耗**。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与代码门禁**:
    - 本地静态检查与单测：`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013 exp014` **`All checks passed!`**；本地 `python -m pytest -q exp014/tests exp013/tests exp012/tests exp011b/tests data001/tests exp011_mve/tests` **`35 passed, 2 skipped`**（本地无 MuJoCo 项自动跳过）；
    - 远端 `a6000` MuJoCo `4.0.1` + CUDA 全量单测：`C:\opengen_exp009\venv\python.exe -m pytest -v exp014/tests exp013/tests` **`14 passed in 18.38s`（0 skipped，含 `IsolatedKinematicModel` 零真值泄漏校验）**；
    - 远端 `Exp013` 权重完整性与 9 项因果卫生门禁：核验 `C:\opengen_exp013\work_full` 全部 **`60/60` 个 `.pt` 权重 SHA-256 100% 匹配**；确认无任何未来未到达信息泄漏（`max_diff = 0.0`）、同时间戳置换不变、全视觉缺失无 `NaN`、`t=0` 零到达观测全架构一致输出 `0.0`、严格 IEEE `FP32` 下 `B=1` vs `B=8` 批大小不变（`< 1e-5`，同时记录 Ampere `TF32` 舍入差 `1.86e-4`），并实测证实原 `Exp013` `SyncZOHResampleModel` 在 `200us` 亚毫秒间隔下存在 `float32 + 1e4` ULP 吞没（`Exp014` `float64` 重采样已完全修复）；
    - 远端四阶段全链路 GPU 冒烟（`--action smoke_all_local`）：`014-0 → 014-A → 014-B → 014-C` 共 `7.93 min` 0 报错跑通，其中 `B4` 传统基线冒烟已初步显示在 `Grasp` `180ms` 纯视觉延迟下 `AsyncEKF`（`50.0%`）显著优于简单 `ZOH` / `ConstVel`（`0.0%`）。
  - **训练（A6000 后台队列自动推进中）**:
    - 已完成断连验证冒烟 `00_disconnect_smoke`（`4.50 min`，`1,440` 步 GPU 更新 + 原子检查点轮换）；
    - 队列待执行：`02_exp014_a_kinematics`（`A1_fk`, `A2_spatial_delta`, `A3_cross_modal_ik`, `A5_60ep` × 4 架构 × 3 种子 + `MW-CTAttn` `180ep` 3 倍训练预算探针 = `51` 训练单元）、`03_exp014_b_decoupled`（3 任务 × 4 架构 × 3 种子 × `[B2, B3_frozen, B3_joint, B1]` = `144` 单元，含真断点续训）、`04_exp014_c_round1_reach_push`（复用 `014-B` 4 个共有架构检查点，仅补训 `Sync-ZOH-Age-Delta` 与 `Sync-Extrapolation` `24` 单元）。
  - **任务评测（进行中与排队中）**:
    - **进行中 `01_exp014_0_audit`（零重训复测 45 个 `Exp013-C` 冻结权重）**：已完成的前 7 个 `Reach` 权重在原 `C0` 上 `SR_legacy` 复现误差严格为 **`0.00e+00`**，同时同步产出完整 300ms 稳定窗口 `SR_corrected`、超调/重出目标区次数、`Push` 接触/方向误差、`Grasp` 五阶段漏斗（`S1..S5`）及统一配对初态清单基准；
    - **排队中 `014-A / 014-B / 014-C` 评测**：`A4`（`0..320ms` 纯模态时差）、`A5` 五级开闭环阶梯、`B4`（`Oracle-FullState` / `Classical-ZOH` / `Classical-ConstVel` / `Classical-AsyncEKF`）与 `S0–S11` 单变量正交扰动 + `10–400ms` 纯视觉固定延迟扫描（含 `S5` vs `S7` 同可见集纯乱序对照）。
- **实际跑过的核心命令**:
  - 本地门禁：`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013 exp014`、`python -m pytest -v exp014/tests`
  - 远端门禁与四阶段冒烟：`C:\opengen_exp009\venv\python.exe -m pytest -v exp014/tests exp013/tests`、`C:\opengen_exp009\venv\python.exe -u -m exp014.scheduler --root-dir C:\opengen_exp014\work\smoke_4phase --repo-root C:\opengen_exp014\source --exp013-work-dir C:\opengen_exp013\work_full --action smoke_all_local`
  - 远端任务计划程序守护启动与入队：`powershell -NoProfile -ExecutionPolicy Bypass -File C:\opengen_exp014\register_and_start_daemon.ps1`、`C:\opengen_exp009\venv\python.exe -m exp014.scheduler --root-dir C:\opengen_exp014 --repo-root C:\opengen_exp014\source --exp013-work-dir C:\opengen_exp013\work_full --action enqueue_wave1_overnight`
- **证据位置**:
  - 本地已归档：[exp014/CHARTER_EXP014.md](exp014/CHARTER_EXP014.md) · `exp014/evidence/`（`00_disconnect_smoke_verified.json`、`disconnect_verified_heartbeat.json`、`ledger_exp014_0_daytime_partial.jsonl`）· [exp014/reports/MORNING_DIGEST_EXP014.md](exp014/reports/MORNING_DIGEST_EXP014.md)
  - 远端 `a6000` 持续生成中：`C:\opengen_exp014\evidence\`（`summary_exp014_0.json`、`summary_exp014_a.json`、`summary_exp014_b.json`、`summary_exp014_c.json` 及对应 `ledger_*.jsonl`）· `C:\opengen_exp014\reports\MORNING_DIGEST_EXP014.md` · `C:\opengen_exp014\heartbeat\daemon_heartbeat.json`
- **未完成项（12月27日上午查看摘要后按证据触发）**:
  1. 运行下方一键增量同步命令，拉取夜间完成的 `Exp014-0 / A / B / C(首轮)` 汇总 JSON 与 `MORNING_DIGEST_EXP014.md`；
  2. 根据 `Exp014-A/B/C` 实测裁决：① `Sync-ZOH-Age` 是否已追平原生异步模型；② 25D 状态解耦或全状态监督是否解决了 `Reach` / `Grasp` 漏斗卡点；③ 决定是否对筛选出的候选模型补跑 `Exp014-C` `Grasp` 并进入 `Exp014-D`（`D0–D4` 跨模态融合消融）、`Exp014-E`（训练动力学与容量扩展）及 `Exp014-F`（`212-robot` 真实时序回放与墙钟延迟评测）。
- **下一条可执行命令（今晚关机前或明早开机后：一键查看 A6000 实时队列心跳并增量拉取最新证据与清晨摘要）**:
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File exp014/sync_from_a6000.ps1
  ```

---

## 2026-12-26 10:12 · Exp013 全套 60/60 单元（MuJoCo 三阶段机械臂闭环 C + dysts 跨系统外部验证 A）完整收官归档

[Exp013 立项说明](exp013/CHARTER_EXP013.md) · [Exp013 正式报告](exp013/REPORT_EXP013.md) · [Exp013 汇总 JSON](exp013/evidence/summary_exp013.json) · [Exp013 账本](exp013/evidence/ledger_exp013.jsonl) · [Exp013 专家基准](exp013/evidence/oracle_stats_13c.json) · [Exp013 远端权重哈希清单](exp013/evidence/remote_checkpoint_manifest.json) · [Exp012 正式报告](exp012/REPORT_EXP012.md)

- **运行状态**:
  1. **`Exp013` 已在实验室单卡 `NVIDIA RTX A6000`（`49,140 MiB`，UUID `GPU-e75c3efa-c23b-39aa-778f-a09074e72eee`）完整收官（`Exp013-C` 45/45 单元 + `Exp013-A` 15/15 单元 = 60/60 个约 2M 参数单元，`EXIT_CODE=0`，0 报错，连续 GPU 耗时 `722.58 min` / `12.04h`）**。
  2. **设备已清零空闲**：结项核验 A6000 显存占用 `289 MiB / 49,140 MiB`、GPU 利用率 `1%`、温度 `64°C`、0 残留 Python 计算进程；远端 `C:\opengen_exp013\work_full` 已持久化全部 `60` 个最优权重 `.pt`（SHA-256 清单已同步本地）；全部证据与报告已双备份至本地 `exp013/` 与云盘 `H:\我的云端硬盘\OpenGen-Research\Exp013_A6000\`。
  3. **历史零修改校验通过**：`open_gen/`、`experiments/exp_001*..exp_007*`、`exp008/`、`exp009/`、`exp010/`、`exp011_mve/` **零修改**；全程 **0 Colab GPU 消耗**。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与代码门禁**:
    - 本地静态检查与全套单测：`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013` **`All checks passed!`**；`python -m pytest -q exp011_mve/tests exp011b/tests data001/tests exp012/tests exp013/tests` **`25 passed, 1 skipped`**；
    - 远端 `a6000` MuJoCo `4.0.1` 门禁与 GPU 冒烟：`exp013/tests` **`4 passed`**，`exp013.runner --mode smoke` **`6.08 min`** 0 报错通过；结项 `nvidia-smi` 空闲清零通过。
  - **训练（A6000 共 `60` 个约 2.0M 参数独立单元，统一 `T3a` 双视图多频异步监督，SIRA 权重 `0.0`）**:
    - `Exp013-C`（MuJoCo 三阶段机械臂操控）：`3` 任务（`reach`、`push`、`grasp`）× `5` 模型（`Sync-ZOH-Grid`, `Trans-IndexPE`, `MW-CTAttn`, `Mamba-Dt`, `LMW-Mamba`）× `3` 种子（`101, 202, 303`）= `45` 单元（每单元 `4,400` 双视图窗口 × `60` 轮 = `4,140` 步，仅见常规频率 `(50,20,50)/(40,15,40)/(60,25,60) Hz`）；
    - `Exp013-A`（`dysts` 混沌吸引子）：`5` 模型 × `3` 种子 = `15` 单元（仅在 6 类已知混沌族 `1,920` 条 ID 参数轨迹上训练 `55` 轮 = `1,650` 步）。
  - **任务评测（全部严格冻结权重、零测试期微调）**:
    - **`Exp013-C` 闭环物理评测（累计 `12,960` 回合 MuJoCo 500 Hz 物理仿真 / 50 Hz 闭环控制）**：在匹配的 48 组初态上分步评测 `C0`（训练频率）、`C1`（`100/5/100 Hz` 稀疏视觉）、`C2`（`15/30/80 Hz` 反转频率）、`C3`（非周期泊松时钟）、`C4`（叠加 `180 ms` 视觉延迟乱序）与 `C5`（叠加 `[0.80s, 1.40s]` 视觉+本体黑障 `0.60s`）的在线状态估计 NRMSE、闭环成功率及相对 `C0` 变化量；
    - **`Exp013-A` 三级跨动力学配对评测**：固定 `T_obs=6.0s`、`H=1.5s`，分别在 `A1`（已知 6 系统 ID 参数）、`A2`（已知 6 系统未见偏移参数 `25%–45%`）、`A3`（完全未见 4 类混沌族 `Thomas/Dadras/RabinovichFabrikant/Lorenz84`）内配对评测 `S0_sync_20hz`、`S1_multirate_async`、`S2_async_ooo_delay`、`S3_dup_burst_8x`。
- **Exp013 核心发现与瓶颈定位（完整数据与逐种子核对见 [REPORT_EXP013.md](exp013/REPORT_EXP013.md)）**:
  1. **`ArmReach3D` vs `ArmPush3D` 的结构性反转揭示跨模态同步对齐与物理时间滞后补偿的双重必要性**：
     - 在大范围随机底座偏航角的纯运动学任务 `ArmReach3D` 中，`Sync-ZOH-Grid` 因第 0 层同帧拼接三路模态、利于多层 FFN 计算非线性逆运动学 $J(q)^\top \Delta p$，在 `C0–C2` 取得 `89.6%–95.8%`（单模态事件流架构仅 `0.8%–8.3%`）；但一旦进入 `C4`（`180ms` 延迟乱序）与 `C5`（`0.60s` 黑障），`Sync-ZOH-Grid` 在 `3/3` 种子一致暴跌 **`-41.0%`（`94.4% → 53.5%`）** 与 **`-54.2%`（`94.4% → 40.3%`）**。
     - 在接触与时序主导的 `ArmPush3D` 中，**`MW-CTAttn` 未见条件平均成功率（`37.4% ± 8.7%`）跃居全场第一，在 `3/3` 种子上一致击败 `Sync-ZOH-Grid`（`27.5% ± 2.9%`）与 `Trans-IndexPE`（`22.2% ± 3.9%`）**；`Trans-IndexPE` 从训练频率 `C0` 的 `44.4%` 在未见稀疏视觉 `C1` 与泊松时钟 `C3` 下暴跌 `-27.8%` / `-29.2%`；`C4` 乱序下 `MW-CTAttn` 达 **`45.1%`**（流式 `Mamba-Dt` 退化 `-22.2%` 至 `19.4%`），而 `C5` 中途黑障下连续状态 **`Mamba-Dt`（`44.4%`）在 `3/3` 种子一致击败 `Sync-ZOH-Grid`（`27.8%`）**。
  2. **`ArmGrasp3D` 暴露端到端 `2M` 模仿头耦合瓶颈**：6-DOF 刚体触觉抓取全状态专家为 `100.0%`，但端到端 `2M` 模型未见条件均值仅 `3.1%–14.9%`（其中 `Trans-IndexPE` 在 `C1` 稀疏视觉下 `3/3` 种子全灭 `0.0%`，`Sync-ZOH-Grid` 出现 `s303` `0.0%` 崩溃反例，`LMW-Mamba` 取得最低状态估计误差 `0.3114` 与最稳健 `C4` 乱序抓取率 `15.3% ± 1.0%`），直接指明需按 `capability-codesign` 解耦状态估计与控制器。
  3. **`Exp013-A` `dysts` 外部验证确认跨参数迁移优势并划清跨全新向量场边界**：在已知系统族（`A1`）与**留出未见物理参数（`A2`）**上，`MW-CTAttn` 与 `LMW-Mamba` 在全部 `4/4` 采样条件、`3/3` 种子上一致击败 `Sync-ZOH-Grid`、`Mamba-Dt` 与 `Trans-IndexPE`（`A1` 乱序误差较 `Sync-ZOH` 降 `-41.3%`，`A2` 乱序状态估计误差降 `-25.4%`）；在完全未见的 4 类混沌族（`A3`）上，当前状态滤波仍保持有效迁移（`LMW-Mamba` `EstNRMSE = 0.60–0.66` vs `Trans-IndexPE` `1.09–1.16`），但 `1.5s` 远期预测逼近 `0.92–1.13` 饱和边界。
- **实际跑过的核心命令**:
  - 远端 A6000 过夜守护：`cmd.exe /c C:\opengen_exp013\run_overnight_detached.cmd`（内部执行 `C:\opengen_exp009\venv\python.exe -u -m exp013.runner --repo-root C:\opengen_exp013\repo --work-dir C:\opengen_exp013\work_full --evidence-dir C:\opengen_exp013\evidence_full --mode full --suites 13c 13a`）
  - 本地证据回收与门禁复核：`scp "a6000:C:/opengen_exp013/evidence_full/*" "exp013/evidence/"`、`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013`、`python -m pytest -q exp011_mve/tests exp011b/tests data001/tests exp012/tests exp013/tests`
- **证据位置**: [exp013/REPORT_EXP013.md](exp013/REPORT_EXP013.md) · `exp013/evidence/`（`summary_exp013.json`、`ledger_exp013.jsonl`、`oracle_stats_13c.json`、`remote_checkpoint_manifest.json`）· 远端 `a6000:C:\opengen_exp013\work_full\` · 云盘备份 `H:\我的云端硬盘\OpenGen-Research\Exp013_A6000\`
- **未完成项（对齐 `marco/research/capability-codesign` `c981548` 归档后决策顺序）**:
  1. **合并 `marco/research/capability-codesign` 规划并启动“状态估计与控制器解耦 + 显式观测包龄因果同步帧”对照实验**：针对 `Exp013-C` 定位出的主瓶颈，先固定确定性控制器单独评测各异步估计器 + 显式包龄因果同步帧在 `ArmReach3D / ArmPush3D / ArmGrasp3D`（`C0–C5`）上的恢复能力；
  2. **接入 `212-robot` 真实硬件离线时序日志与不停表墙钟延迟评测（AsyncRoboSim 范式）**：将主机轮询节奏、跨轴年龄差与模型自身推理耗时计入 `t_exec` 闭环重测。
- **下一条可执行命令（复核 Exp011 至 Exp013 全套单测、代码门禁与历史目录零改动）**:
  ```powershell
  python -m pytest -q exp011_mve/tests exp011b/tests data001/tests exp012/tests exp013/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013; git diff --stat -- open_gen/ experiments/ exp008/ exp009/ exp010/ exp011_mve/
  ```

---

## 2026-12-25 22:05 · Exp012 机制验证（RTX A6000 · 18/18 单元）收官与 Exp013 脱机过夜守护启动

[Exp012 立项说明](exp012/CHARTER_EXP012.md) · [Exp012 正式报告](exp012/REPORT_EXP012.md) · [Exp012 汇总 JSON](exp012/evidence/summary_exp012.json) · [Exp012 账本](exp012/evidence/ledger_exp012.jsonl) · [Exp012 远端权重哈希清单](exp012/evidence/remote_checkpoint_manifest.json) · [Exp013 立项说明](exp013/CHARTER_EXP013.md)

- **运行状态**:
  1. **`Exp012` 已在实验室单卡 `NVIDIA RTX A6000`（`49,140 MiB`，UUID `GPU-e75c3efa-c23b-39aa-778f-a09074e72eee`）完整收官（6 架构 × 3 种子 `101, 202, 303` = 18/18 个约 2M 参数单元，0 报错）**，全部证据、18 个 `.pt` 检查点 SHA-256 清单与正式报告均已落盘至本地 `exp012/` 并双备份至 `H:\我的云端硬盘\OpenGen-Research\Exp012_A6000\`。
  2. **`Exp013`（主验证 `Exp013-C` MuJoCo `ArmReach3D → ArmPush3D → ArmGrasp3D` 三阶段多传感器频率泛化 + 外部验证 `Exp013-A` `dysts` 10 系统族跨动力学泛化，共 5 模型 × 3 种子 = 60 个 GPU 单元）已通过 Windows WMI `Win32_Process.Create`（脱离 `sshd.exe` 作业对象，WMI Wrapper PID `48908`）在 `a6000` 上启动完全脱机过夜运行**，本机笔记本关机断连完全不影响 `a6000` 执行；跑完后自动写出 `summary_exp013.json`、`remote_checkpoint_manifest.json` 与 `overnight_done.flag` 并释放 GPU 至空闲。
  3. **历史零修改校验通过**：`open_gen/`、`experiments/exp_001*..exp_007*`、`exp008/`、`exp009/`、`exp010/`、`exp011_mve/` **零修改**；全程 **0 Colab GPU 消耗**。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与代码门禁**:
    - 本地静态检查与回归单测：`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013` **`All checks passed!`**；`python -m pytest -q exp011_mve/tests exp011b/tests data001/tests exp012/tests exp013/tests` **`25 passed, 1 skipped`**；
    - 远端 `a6000` MuJoCo `4.0.1` 纯 CPU 物理门禁：`exp013/tests` **`4 passed`**（含 `ArmReach3D`、`ArmPush3D`、`ArmGrasp3D` 6-DOF `freejoint` 触觉抓取抬升专家成功率门禁与 `FastExactMambaScanFn` 两级 Blelloch + 解析伴随反向算子 `< 1e-5` 等价性校验）；
    - 远端 `a6000` GPU 冒烟：`exp012.runner --mode smoke`（`0.40 min`）与 `exp013.runner --mode smoke`（`6.08 min`）均 0 报错通过。
  - **训练**:
    - **已完成 `Exp012`（18/18 GPU 单元）**：`Trans-IndexPE`、`Trans-CTRoPE`、`MW-CTAttn`、`Mamba-Dt`、`Hybrid-S5-Attn`、`LMW-Mamba`（参数量 `1,915,558` 至 `2,014,514`，全部落在 `2.00M ± 5%`）在 `3,200` 条混合轨迹上统一采用 `Exp011B` 锁定的 `T3a` 双视图多频监督（SIRA 权重 `0.0`）各训练 60 轮（`3,000` 步 × 18 单元 = `54,000` 双视图步）；
    - **脱机运行中 `Exp013`（60 GPU 单元）**：`Exp013-C` 三项三维操控任务（`reach`、`push`、`grasp` × 5 模型 × 3 种子 = 45 单元，正交 30D 三源传感器通道 + 60 轮 `T3a` 双视图训练）+ `Exp013-A` `dysts`（5 模型 × 3 种子 = 15 单元，6 类训练混沌族 × 55 轮 `T3a` 双视图训练）。
  - **任务评测**:
    - **已完成 `Exp012` 标准评测集（原 D）七轴配对评测**：在 `384` 条留出测试轨迹上配对评估当前状态估计、短跨度预测、长黑障外推及 `VPT`、`Exp011B` 纯到达序乱序分离（`vis_sorted` vs `vis_arrival`）、零新信息 $8\times$ 重复爆发 vs 真新信息 $5\times$ 物理过采样、`+1000s` 时钟平移与抹除物理时间戳反事实、A6000 推理延迟与峰值显存；
    - **脱机运行中 `Exp013` 冻结权重评测**：`Exp013-C` 在完全相同的 48 组初态上分步评测 `C0`（训练频率）、`C1–C3`（仅改频率与非周期时钟）、`C4`（叠加 `180ms` 视觉对数正态延迟乱序）、`C5`（叠加中途 `0.60s` 视觉+本体中断）的在线状态估计误差与闭环成功率；`Exp013-A` 分开评测已知系统 ID 参数（`A1`）、已知系统未见参数（`A2`）与 4 类完全未见混沌系统族（`A3`：`Thomas/Dadras/RabinovichFabrikant/Lorenz84`）× 4 类采样条件（`S0..S3`）。
- **Exp012 核心结论与架构裁决（完整逐种子表见 [REPORT_EXP012.md](exp012/REPORT_EXP012.md)）**:
  1. **采样密度双对照证实物理时间戳与局部测度加权的因果必要性**：在**零新增信息**的 $8\times$ 重复爆发下，`Trans-IndexPE` 退化 **`+60.11% ± 3.10%`**，`Trans-CTRoPE` 退化 **`+9.19% ± 1.60%`**，而局部时间测度加权 **`MW-CTAttn` 仅 `+0.30% ± 0.08%`**（压低 31 倍）；在含**真实新增中间观测**的 $5\times$ 物理过采样下，所有物理时间模型均显著受益（`MW-CTAttn` `-0.0739`、`Trans-CTRoPE` `-0.0816`、`Mamba-Dt` `-0.0897`），唯独 `Trans-IndexPE` 反向恶化 **`+0.2818`**；抹除物理时间戳使 `MW-CTAttn` 恶化 **`+0.2117`**（`+95.8%`）。
  2. **前置测度锚点修复了 SSM 乱序退化，但简洁性准则裁决保留单族 `MW-CTAttn`（`retain_hybrid_for_exp013 = false`）**：候选 `LMW-Mamba` 将纯到达序退化降至严格零（$\Delta_{\text{pure\_ooo}} = 3.5 \times 10^{-7}$ vs `Mamba-Dt` `+0.0924`，乱序总体误差 `3/3` 种子下降 `-0.2344`，训练快 `3.6×`），但因 $R=64$ 固定锚点相位量化瓶颈，其长黑障外推（`0.3011 ± 0.0057`, `VPT=2.00s`）在 `3/3` 种子上劣于单族 **`MW-CTAttn`（`0.2680 ± 0.0046`, `VPT=2.40s`，状态估计全场最优 `0.0982 ± 0.0074`）**；`Hybrid-S5-Attn` 相对 `MW-CTAttn` 存在反例种子 `s202`（**未决**）且破坏严格乱序不变性（`+0.0022`）。按简洁性原则，**单族 `MW-CTAttn` 裁决为当前最优主力异步架构**。
- **实际跑过的核心命令**:
  - 本地门禁：`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001 exp012 exp013`、`python -m pytest -q exp011_mve/tests exp011b/tests data001/tests exp012/tests exp013/tests`
  - 远端 A6000 `Exp012`：`C:\opengen_exp009\venv\python.exe -u -m exp012.runner --repo-root C:\opengen_exp012\repo --work-dir C:\opengen_exp012\work_full --evidence-dir C:\opengen_exp012\evidence_full --mode full`
  - 远端 A6000 `Exp013` 脱机过夜守护（已通过 WMI `Win32_Process.Create` 独立挂载）：`cmd.exe /c C:\opengen_exp013\run_overnight_detached.cmd`
- **证据位置**:
  - 已归档：[exp012/REPORT_EXP012.md](exp012/REPORT_EXP012.md) · `exp012/evidence/`（`summary_exp012.json`、`ledger_exp012.jsonl`、`remote_checkpoint_manifest.json`）· 云盘备份 `H:\我的云端硬盘\OpenGen-Research\Exp012_A6000\`
  - 过夜生成中（远端 `a6000`）：`C:\opengen_exp013\logs\overnight_full.log`、`C:\opengen_exp013\logs\overnight_done.flag`、`C:\opengen_exp013\evidence_full\summary_exp013.json`、`C:\opengen_exp013\evidence_full\ledger_exp013.jsonl`、`C:\opengen_exp013\evidence_full\remote_checkpoint_manifest.json`
- **未完成项（笔记本下次开机后收尾）**:
  1. 检查远端 `C:\opengen_exp013\logs\overnight_done.flag` 与 `nvidia-smi` 空闲状态，执行下方一键命令拉取 `C:\opengen_exp013\evidence_full\*` 至本地 `exp013/evidence/`；
  2. 依据 `exp013/evidence/summary_exp013.json` 撰写 `exp013/REPORT_EXP013.md`，同步备份 `Exp013_A6000` 至 Google Drive，并根据 `Exp013-C / Exp013-A` 实测结果决定进入 `Exp015`（闭环与真机）或补充跨模态融合消融。
- **下一条可执行命令（笔记本重新开机后：一键检查 A6000 过夜完成标志、GPU 空闲状态并拉取 Exp013 全部证据到本地）**:
  ```powershell
  ssh -o BatchMode=yes a6000 "if exist C:\opengen_exp013\logs\overnight_done.flag (type C:\opengen_exp013\logs\overnight_done.flag) else (echo STILL_RUNNING) & powershell -NoProfile -Command \"Get-Content C:\opengen_exp013\logs\overnight_full.log -Tail 25\" & nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv"; New-Item -ItemType Directory -Force -Path "exp013\evidence" | Out-Null; scp "a6000:C:/opengen_exp013/evidence_full/*" "exp013/evidence/"
  ```

---

## 2026-12-25 14:55 · Exp011B 全套四项因果复核（RTX A6000 · 90/90 单元）与 Data001 首版平台收官

[Exp011B 正式报告](exp011b/REPORT_EXP011B.md) · [总裁决 JSON](exp011b/evidence/exp011b_overall_verdict.json) · [Step 1 账本审计](exp011b/evidence/step1_mve6_ledger_audit.json) · [Step 2 MVE-3B 乱序/缺失分离](exp011b/evidence/step2_mve3_causal_summary.json) · [Step 3 MVE-6B T3a/T3b 拆分](exp011b/evidence/step3_mve6_sira_split_summary.json) · [Step 4 MVE-5B 锁定探针](exp011b/evidence/step4_mve5_probe_summary.json) · [远端权重哈希清单](exp011b/evidence/remote_checkpoint_manifest.json) · [Data001 首版验收](data001/evidence/data001_v1_acceptance_report.json)

- **运行状态**: 已合并 `d43a29c` 与 `4a51dd4` 最新研究路线，在实验室单卡 `NVIDIA RTX A6000`（`49,140 MiB`，UUID `GPU-e75c3efa-c23b-39aa-778f-a09074e72eee`）上完整收官 **Exp011B 全部 4 项复核（3 种子 `101, 202, 303` 共 90/90 个约 2M 参数 GPU 单元，0 报错，累计 GPU 耗时 5.04h）**，并在本地 CPU 并行完成 **Data001 首版最小异步数据平台**与验收。**全程 0 Colab GPU 消耗**；结项时 A6000 已清零空闲（`46,983 MiB` 空闲，`2%` 利用率，`66°C`，0 残留计算进程）；远端 `C:\opengen_exp011b\work_full` 已持久化全部 `90` 个 `ckpt_best.pt` 与 `18` 个 `K=64` 表征 `.npz`。历史 `open_gen/`、`experiments/exp_001*..exp_007*`、`exp008/`、`exp009/`、`exp010/`、`exp011_mve/` **零修改**。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与代码门禁**:
    - 本地与远端 A6000 `python -m pytest -q exp011_mve/tests exp011b/tests data001/tests` 全部通过（`18 passed`：Exp011 `8` + Exp011B `6` + Data001 `4`，覆盖空流 `N=0`、单事件 `N=1`、零乱序、可见集合一致性、双视图同初始化/同批次顺序及无泄漏探针/划分）；
    - `.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001` **`All checks passed!`**；
    - 核查确认原 Colab Exp011 未持久化 `.pt` 权重（本地与云盘均为 `0` 个 `.pt`），按规范仅重训对应 ~2M 单元；A6000 四步全链路 `smoke` 冒烟 `1.19 min` 0 报错通过。
  - **训练（A6000 共 `90` 个约 2.0M 参数独立单元，累计 `203,310` GPU 优化步）**:
    - Step 2（MVE-3B 严格因果可见流训练）：`6` 模型 × `3` 种子 = `18` 单元（`18 × 950 = 17,100` 步）；
    - Step 3（MVE-6B 同初始化 SHA-256、同成对样本、同批次顺序受控训练）：`3` 架构（`MW-CTAttn`, `Trans-CTRoPE`, `S5-VarDt`）× `3` 策略（`T2`, `T3a`, `T3b`）× `3` 种子 × `2` 预算（固定 `4,500` 步 `27` 单元 = `121,500` 步 + 固定 `120.0s` 无早停上限 `27` 单元 = `43,560` 步）= `54` 单元；
    - Step 4（MVE-5B 连续时间上下文推理重训与表征落盘）：`6` 模型 × `3` 种子 = `18` 单元（`18 × 1,175 = 21,150` 步）。
  - **任务评测**:
    - **Step 1 历史账本审计（0 步训练）**：核明原 MVE-6 `48` 单元中 `MW-CTAttn` 与 `Trans-CTRoPE` 的 `T0–T2`（`18` 单元）在 `103.3s–113.6s` 提前触及 60 轮（`4,500` 步 = `144,000` 样本视图）上限，而 `T3` 跑满 `120.3s` 实际处理了 `165,376` 与 `177,045` 样本视图（多处理 `14.8%–22.9%` 视图）；
    - **Step 2 MVE-3B 三视图配对回放**：在同一轨迹、同一查询时刻下严格过滤 `t_arrival <= t_now`（禁用 `vis[:2]=True` 补足），对 `full_sorted`、`vis_sorted`、`vis_arrival` 三流配对评测并记录各源可见率、延迟分位数与时间回退对占比；
    - **Step 3 MVE-6B 多预算评测**：分别报告固定 `4,500` 步、等样本视图（`144,000` 视图：`T3a/T3b` `2,250` 步 vs `T2` `4,500` 步）及固定 `120.0s` 预算下的 ID/OOD NRMSE、表征 `SID`、实际处理视图数与吞吐量；
    - **Step 4 MVE-5B 独立轨迹锁定探针**：严格按轨迹 `512 / 256 / 384`（及 `384` 内 `60/20/20`）划分训练/验证/测试集，仅在训练集标准化、验证集选 $\alpha^*$、锁定后单次评测试集 ID/OOD 频率 $R^2_{\omega_0}$ 与预测 NRMSE，并加测 `ID→OOD` 零重拟合跨域线性迁移探针；
    - **Data001 首版配对回放与吞吐评测（纯 CPU）**：`78` 条独立轨迹（5 个分层集合含留出系统 `rossler_4d`）、`144` 个派生视图、`44,615` 条有效观测冷/热缓存确定性回放与纯重排一致性核验。
- **核心裁决（完整逐种子差值与反例见 [REPORT_EXP011B.md](exp011b/REPORT_EXP011B.md)）**:
  1. **问题 1（纯乱序 vs 观测缺失）**：`p_ooo=30%`（到达序相邻时间回退对占比 `26.57%`，慢源可见率 `96.21%/95.81%`）同一可见集合上，`S5-VarDt(stream)` 缺失效应仅 `+0.0105`（`0.2375 → 0.2480`），**纯到达顺序乱序效应达 `+0.7343 ± 0.0418`**（`0.2480 → 0.9823`，**`DR_pure_ooo = 3.96×`**，`3/3` 种子一致，占总退化 `98.6%`；即便推理截断负 $\Delta t \to 0$ 仍达 `1.0607`）；`Mamba-Dt(stream)` 纯乱序效应 `+0.1171 ± 0.0076`（`1.16×`，`3/3` 一致）；4 个置换不变注意力模型纯乱序差值严格 `< 3×10⁻⁶`（`1.0000×`）。**结论：纯乱序效应并未消失，而是流式递推模型的主导失效机制。**
  2. **问题 2（双视图 `T3a` vs SIRA 对齐 `T3b`）**：固定 4,500 步下，**纯双视图监督（`T2 → T3a`，对齐权重 0）**在三类架构上 `9/9` 种子一致显著降低 OOD NRMSE（`MW-CTAttn` `0.2339 → 0.1934`, `-17.1%`；`Trans-CTRoPE` `0.2293 → 0.2052`, `-10.5%`；`S5-VarDt` `0.4964 → 0.4706`, `-5.2%`；等 144k 视图下 `MW-CTAttn`/`Trans-CTRoPE` 亦 `3/3` 胜出）。但在此基础上加入 **SIRA 对齐损失（`T3a → T3b`，权重 0.25）**虽一致降低注意力 `SID`，却**未能稳定改善预测误差**：`MW-CTAttn` 固定步数 `+0.0004 ± 0.0118`（**未决**，反例 `s202 +0.0074`、`s303 +0.0101`）、固定 120s `-0.0027 ± 0.0105`（**未决**，反例 `s202 +0.0031`、`s303 +0.0063`）；`Trans-CTRoPE` 固定步数 `-0.0029` / 固定 120s `-0.0039`（均**未决**，反例 `s303 +0.0023 / +0.0026`）；`S5-VarDt` 两种预算下均 `3/3` 变差（`+0.0023` / `+0.0007`）。**按预设判据裁决：保留双视图预测基线 `T3a`，暂不将 SIRA（`T3b`）设为默认项。**
  3. **MVE-5B 独立锁定探针**：$K=64$ 锁定测试集上注意力族 ID $R^2_{\omega_0}=0.452\text{–}0.482$、OOD $R^2_{\omega_0}=0.839\text{–}0.850$（高于 `Mamba-Dt` `0.424 / 0.572`），预测 OOD NRMSE 仍仅 `Mamba-Dt`（`0.4357 ± 0.0457`，`s101/s202` 胜 GP、`s303=0.4963` 略高于 GP `0.4814`）具备竞争力；且 ID 锁定线性探针直接迁移到 OOD 时全员 $R^2_{\omega_0} \in [-33.5, -15.1]$，证实局部线性可读性不代表跨域线性外推或因果使用。
  4. **Data001 首版验收**：`78` 独立轨迹（训练 `36`）、`144` 派生视图（额外重复视图 `66`）、`44,615` 有效观测、25 轮累计训练 Token `546,775`；冷生成吞吐 `32.6 traj/s`（`18,340 events/s`），热缓存回放吞吐 `59,018 events/s`。
- **实际跑过的核心命令**:
  - 本地门禁与 Data001：`python -m pytest -v exp011_mve/tests exp011b/tests data001/tests`、`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001`、`python -m data001.demo_replay`
  - 远端 RTX A6000：`C:\opengen_exp009\venv\python.exe -m pytest -q exp011b/tests exp011_mve/tests`、`exp011b.runner --mode smoke --no-resume`、`exp011b.runner --mode full --steps step1 step2 step4`、`exp011b.runner --mode full --steps step3`
- **证据位置**: [exp011b/REPORT_EXP011B.md](exp011b/REPORT_EXP011B.md) · `exp011b/evidence/`（含 `ledger_exp011b.jsonl` 及 Step 1–4 汇总与权重 SHA-256 清单）· `data001/evidence/`（`data001_v1_acceptance_report.json`、`data001_v1_split_manifest.json`）· 远端 `a6000:C:\opengen_exp011b\work_full\`
- **未完成项（下一步按下方路线进入 Exp012 与 Data001 外部源扩展）**:
  1. **Exp012 · 约 2M 机制验证**：基于 `Data001` 统一事件流与双视图基线 `T3a`（不默认加 SIRA），在约 2M 参数下配对比较 `Transformer`、`Trans-CTRoPE`、`MW-CTAttn`、`Mamba-Dt`、现有 `Hybrid-S5-Attn` 与候选**局部测度加权注意力 + `Mamba-Dt` 解耦架构**（联合覆盖纯重排乱序、重复观测冗余与无观测黑障有效预测时长 VPT、延迟与显存）；
  2. **Data001 接入 `dysts` 与 `MuJoCo` 受控机械臂多频传感器流**：为 `Exp013-C`（机械臂频率泛化主验证）与 `Exp013-A`（跨动力学外部验证）冻结划分清单与主指标。
- **下一条可执行命令（复核 Exp011 + Exp011B + Data001 全量单测、代码门禁与历史零改动）**:
  ```powershell
  python -m pytest -q exp011_mve/tests exp011b/tests data001/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve exp011b data001; git diff --stat -- open_gen/ experiments/ exp008/ exp009/ exp010/ exp011_mve/
  ```

---

## 2026-12-25 · 以机器人能力为目标的联合设计（Co-design）

**本分支仅供研究规划。** 据项目负责人同步，Gemini 正在运行 Exp013。当前运行沿用启动时的代码、配置、数据划分、种子、预算、检查点和评测协议。无需切换分支、合并、重启或追加实验。本页没有核验运行进度，也不把计划记为结果。后续建议从本轮归档后开始讨论。

### 长期方向与立项准则

Open-Gen 的长期目标是让机器人利用不同来源、频率和物理时间戳的观测，在传感器、硬件和任务改变后仍能稳定操作。近期里程碑是持续估计物理状态，并在采样频率变化、延迟、乱序和短时中断下按时完成闭环控制。后续依据实际瓶颈推进视觉、本体与触觉融合、跨夹爪和跨机械臂迁移、少样本与一次示范。

> 新实验应当帮助构建目标能力、定位能力瓶颈，或解释关键机制，满足其中一项即可。允许复现、吸收和联合优化已有技术。长期目标保持开放，单次实验明确变量、比较对象、评价标准和结果将影响的决策。

成熟方案可以直接成为系统组件，记录来源、许可、适配改动与验证结果。论文创新性在整理可发表贡献时单独评估。探索 GEN 的公开能力时，区分可观察行为、公开技术描述和我们自己的架构假说。

### 两类实验如何相互指导

| 实验 | 做法 | 可以得出的结论 |
|---|---|---|
| 系统联合优化 | 以当前最佳可复现系统为起点。针对同一失败场景，可同时调整采样与通信、事件表示、网络、训练目标、推理缓存和控制器。在相同任务与资源约束下配对重测。 | 判断整套方案是否更好，同时记录精度、实时性和资源代价。 |
| 受控机制验证 | 对最影响下一步决策的改动做单因素或交叉消融，固定其他条件。先复用可比较的证据。 | 判断具体因素的贡献、交互作用和失效边界。联合改动的总增益不能直接归给某个模块。 |

例如，当晚到的关节反馈使跟踪误差增大时，同时考察主机轮询与模型更新方式。用原调度和改进调度分别搭配原估计器和新估计器，比较四种组合。若调度优化已解决问题，就保留简单模型。若两者配合才有效，则记录协同条件。

### 文献对设计的启示

下表汇总外部工作，包含近期预印本。文献中的结果仅适用于各自实验条件，以下均为可借用的方法或待检验的假说。

| 参考工作 | Open-Gen 可以借鉴的设计 |
|---|---|
| [InFuser](https://arxiv.org/abs/2203.08715) · [Chronos Policy](https://changhaowang.github.io/chronospolicy/) | 比较连续时间隐状态与物理时间注意力。把采样时间、计划执行时间和训练时序随机化分开评估。 |
| [TCSC](https://arxiv.org/abs/2612.10438) · [异步观测下的世界模型](https://arxiv.org/abs/2609.07299) | 同步方法也可能有效。比较最近值保持、观测年龄、因果同步和原生事件流。仅在调度确实可知时提供下一次刷新信息。 |
| [乱序多传感器估计](https://doi.org/10.1016/j.automatica.2011.02.030) · [历史事件回放](https://autowarefoundation.gitlab.io/autoware.auto/autowareauto/state-estimation-nodes-design.html) | 在动力学可建模时加入经典滤波与迟到观测回放，比较精度、历史缓存和重算开销。 |
| [SIMPLER](https://proceedings.mlr.press/v270/li25c.html) · [AsyncRoboSim](https://corl26-async-robosim.dgrnd8pzg9mss.amplifyapp.com/) | 简单系统用于解释机制，候选模型进入匹配目标硬件的闭环仿真再排序。补测推理期间物理世界继续运行的表现。 |
| [UMI](https://arxiv.org/abs/2402.10329) · [MimicGen](https://github.com/NVlabs/mimicgen) · [RECAP](https://www.pi.website/blog/pistar06) | 根据瓶颈选择采集与部署延迟匹配、示范扩增或真实执行纠错。将改进用数据与最终测试集隔离。 |

### Exp013 归档后的决策顺序（备选）

1. **从结果找瓶颈。** 对照原协议整理逐条件结果、失败样本和资源开销。区分未测、低置信度和已复现的失败。优先选择一项最限制任务成功的因素。以下各项按需选用。
2. **用已有硬件记录校准仿真。** 从 212 机械臂的 [试点报告](https://github.com/li-dev-wei/212-robot/blob/5bcf10e18f761cae1dc2ae82157e4814a0f9339f/benchmark/docs/BASELINE_V1_REPORT.md) 和 [数据规范](https://github.com/li-dev-wei/212-robot/blob/5bcf10e18f761cae1dc2ae82157e4814a0f9339f/benchmark/docs/DATA_SPEC.md) 提取主机读取节奏、反馈序号及跨轴年龄差。将这些时序回放到 MuJoCo 轨迹上，与人工扰动配对。主机读取时刻不能代替电机采样时刻，未知时间保留缺失标识。该试点未验证独立急停，现阶段只用离线日志。
3. **区分估计与控制。** 保留两到三个有互补性的候选。先固定控制器比较状态估计和扰动恢复，再按需联合训练策略。离线回放匹配可见事件，闭环匹配初态、目标、控制频率和扰动，让各模型自行演化。优先选择动态跟踪或接触修正等时间敏感任务。
4. **核实实时收益。** 区分采样、到达、查询、推理结束、指令发送和实际执行时间。决策只能利用已到达信息与已知动作历史。执行时间未知时使用计划值并标明来源。先做可复现的事件时间仿真，再做不停表的墙钟评测。联合报告跟踪误差、恢复时间、成功率、P95/P99 端到端延迟、控制超期率与显存。
5. **逐级迁移。** 从独立真机日志回放开始。硬件安全条件和独立急停完成现场验证后，再考虑只读影子运行与受限闭环。分别报告零样本迁移、少量真机适配和纯真机训练。根据失败类型修正仿真、采集或系统设计。

**扩模由证据触发。** 若离线误差下降而闭环退化，先检查执行延迟、调度和数据分布。若增加独立轨迹持续改善留出结果，优先扩数据。若容量对照在相同评测协议下稳定改善任务表现且符合部署预算，再考虑放大模型。跨规模验证、完整 Scaling Law 和百万轨迹生产均不作为进入真机验证的前提。

**后续交接建议**。记录目标能力、失败条件、修改组合、对照与固定项、主要指标和代价、证据路径、保留或撤销的理由，以及下一项决策。

---

## 既有实验方案与历史交接

以下从 `4a51dd4` 保留 Data001、Exp011B 和 Exp013 等原计划，供核对既有实验编号与协议。历史排期不代表当前进度，文中的命令无需因本次文档更新重新运行。

**本轮调整取代 `d43a29c` 中的 Exp013 排期。** C（机械臂传感器频率泛化）是主验证，A（跨动力学系统）用于外部验证。B（连续时间上下文学习）移入 GEN 一次示范研究储备，取消上下文长度扫描。D（时间组织方式对照）合并到标准评测，不单独立项。这里的 A–D 仅指原 Exp013 的四个方向，不改变历史实验分组或 Exp011B 的复核要求。

近期以约 2M 参数验证机制。跨规模复核可选，100M 预训练、百万轨迹生产及完整 Scaling Law 拟合均不列入当前主线。

### Data001 · 可与 Exp011B 并行的最小数据平台

先用已有轨迹生成两种观测流，完成一次可复现的配对回放。首版只实现多频采样、异步事件队列与统一评测。保持 Exp011B 的对照数据和配置不变。

- **轨迹来源**。用 [dysts](https://github.com/GilpinLab/dysts) 扩充动力学系统，随后用 [MuJoCo](https://github.com/google-deepmind/mujoco) 接入受控机械系统。借鉴 [EAGERx](https://github.com/eager-dev/eagerx) 的时钟、节点与传输延迟设计。Isaac Lab 和 MimicGen 留待并行仿真或示范扩增有明确需求时评估。
- **事件与可见性**。记录 `trajectory_id, event_id, source_id, modality, t_capture, t_arrival, value, valid_mask`。统一时间基准，单独保存受扰动的设备时间戳。查询时只使用 `t_arrival <= t_query` 的事件。独立配置频率、延迟、抖动、丢包和时钟偏移，实测乱序率。真值轨迹仅用于生成与评分。
- **划分与复现**。先按系统族、参数组合及轨迹标识划分，再派生采样视图。同一轨迹的窗口和视图不能跨集合。分别保留未见参数、未见系统和未见采样条件。保存生成器版本、种子、配置及划分清单，按需生成并缓存高成本轨迹。
- **首版验收**。提交可运行示例、单测和小规模统计。检查同种子回放一致、无未来观测、无跨集泄漏、纯重排前后事件集合一致。分别报告独立轨迹数、有效观测数、重复视图、训练累计 Token 与生成吞吐。先测吞吐再定数据量。

### Exp011B · 继续执行 2026-12-24 的复核方案

**优先回答两个问题。** 相同观测仅改变到达顺序，流式模型会损失多少精度？在双视图监督完全相同时，SIRA 对齐损失还能带来多少收益？先用约 2M 参数复核，再决定是否扩大模型。

基线为 [Exp011 提交 9890a45](https://github.com/Marco6-3/Open-Gen/commit/9890a45ea1642663653da1f38575fe298d32bf02) 的 192 个已完成单元。保留原始报告与账本，新增代码、测试和结果放入 `exp011b/`。以下解释优先于历史报告中的机制推断。

#### 四项复核

1. **先做 CPU 测试与账本复核。** 运行下方 Exp011 回归命令。按架构和策略汇总 [MVE-6 账本](exp011_mve/evidence/ledger.jsonl) 的实际秒数、训练步数与停止原因（无法确定时标为未知）。原实验有 120 秒预算和 60 轮上限，部分单元在 4,500 步提前结束。分别报告固定步数与固定时间预算结果，记录处理的视图数和吞吐量。
2. **MVE-3 分离乱序与缺失。** [生成器](exp011_mve/part2_datasets.py) 中的 `p_ooo` 控制延迟分布，原 `4.15×` 是组合扰动下的退化。对同一轨迹、同一查询时刻，严格保留已到达事件，禁止为补足数量引入未来事件。对同一可见集合分别按采样时刻和到达时刻回放，前者仅作离线参照。另用完整有序流与可见有序流估计缺失影响。记录各源可见率、延迟分位数、到达序中采样时间回退的相邻事件对占比。单测覆盖空流、单事件、零乱序和可见集合一致性。
3. **MVE-6 拆分双视图与对齐损失。** 在 [训练器](exp011_mve/runner.py) 的 T2 与 T3 之间加入 T3a（双视图预测、对齐权重 0），原 T3 记为 T3b（同样双视图、权重 0.25）。固定初始化、成对样本、批次顺序和训练步数。先测 MW-CTAttn、Trans-CTRoPE，再用 S5-VarDt 对照。T2→T3a 衡量双视图训练变化，T3a→T3b 才估计对齐损失的增益。
4. **MVE-5 独立验证探针。** 将 [岭回归探针](exp011_mve/part2_runner.py) 按轨迹分成训练、验证和测试集。仅用训练集拟合标准化参数，在验证集选正则强度，锁定后评估测试集。分别报告 ID、OOD 的频率 R² 和预测 NRMSE。线性可读性不能证明模型使用了该参数。

**交付与判断。** 优先复用可核验的权重或隐藏表征，缺失时仅重训对应单元。沿用 101、202、303 三个种子，记录配置、代码版本、逐种子配对差值及均值和标准差。若效应方向不一致，标为未决并报告反例。若纯乱序效应消失，优先研究观测缺失。若 T3b 未稳定优于 T3a，保留双视图基线，暂不把 SIRA 设为默认项。

### 后续路线 · 从异步状态估计到机械臂闭环控制

**新架构的标准评测（原 D）** 复用 Exp010 的物理时间反事实、MVE-1 的频率与编码对照、MVE-2 的冗余测试和 Exp011B 的乱序与缺失分离协议。纯重排时保持可见事件集合和查询时刻相同。改变采样密度时，区分重复观测与新增物理信息。对新模型按需运行对应测试，协议一致的基线直接引用已有结果。

| 阶段 | 实验与判断依据 |
|---|---|
| Exp012 · 机制验证 | 约 2M 下比较 Transformer、CT-RoPE、MW-CTAttn、Mamba-Dt、现有 Hybrid-S5-Attn 和候选局部测度加权注意力 + Mamba-Dt。按标准评测报告状态估计误差、预测误差、无观测有效预测时长、延迟与显存。混合模型无稳定收益时保留单模型。 |
| Exp013 · 机械臂频率泛化（C） | 在 MuJoCo 从末端到达开始，再扩展到推物和抓取。预先留出训练未见的多传感器频率组合，冻结权重。先仅改变采样频率，再分别测试延迟与中断。匹配初态、控制频率和任务难度，与同步重采样及最强异步基线比较。报告状态估计误差、任务成功率及相对训练频率条件的变化。 |
| Exp013 · 外部验证（A） | 用 dysts 分开评估已知系统的新参数与完全未见的系统族。固定观测时长和预测跨度，在每组内配对改变采样条件，判断异步处理收益能否跨系统保持。 |
| Exp014 · 可选跨规模复核 | 仅当关键收益可复现且需要检验规模依赖时，对最强 Attention、最强 SSM 和候选模型各跑 2M、约 30M × 3 种子，共 18 个单元，可复用协议一致的已有结果。必要时补约 10M 至 27 个单元。固定数据和步数，另做计算预算对齐。结论限于实测范围。 |
| Exp015 · 闭环与真机 | Exp013 的机械臂频率泛化结果稳定后即可推进，无需等待 Exp014。接入视觉、本体和触觉，记录采样、到达、动作执行时刻。配对评估任务成功率、控制延迟和中断恢复。 |

每阶段交接时记录已完成单元、失败与未决项、证据路径及下一条可执行命令。若收益仅出现在某种采样条件，先复查信息量和评测偏差，再决定是否扩展。

---

## 2026-12-24 20:15 · Exp011 全套 6-MVE（MVE-1 至 MVE-6 + MVE-1B）3 种子 192/192 单元完整收官（Colab 原有 A100 80GB）

[Exp011 完整 6-MVE 总报告](exp011_mve/REPORT_EXP011_MVE.md) · [MVE-1](exp011_mve/evidence/summary_mve1.json) · [MVE-1B](exp011_mve/evidence/summary_mve1b.json) · [MVE-2](exp011_mve/evidence/summary_mve2.json) · [MVE-3](exp011_mve/evidence/summary_mve3.json) · [MVE-4](exp011_mve/evidence/summary_mve4.json) · [MVE-5](exp011_mve/evidence/summary_mve5.json) · [MVE-6](exp011_mve/evidence/summary_mve6.json)

- **运行状态**: 全程通过 Colab MCP 复用用户浏览器原有 `NVIDIA A100-SXM4-80GB`（UUID `GPU-24983aec-bd5f-7369-1510-b1fc231238d8`，未新建/释放/切换运行时）并已挂载 20TB Google Drive（`/content/drive/MyDrive/OpenGen-Research/Exp011_MVE_A100`），完成 `OPEN_GEN_RESEARCH_REPORT.md` 第七章**全部 6 项 MVE + MVE-1B** 共 **192/192 配对单元**（3 种子 `s101/s202/s303`），**0 报错**，累计 GPU 运行 **3.91 小时**（Part 1 `2.53h` + Part 2 `1.38h`）；记录时 A100 空闲（`0%` 利用率，`6 MiB` 显存，`31°C`）。历史 `open_gen/`、`experiments/exp_001*..exp_007*`、`exp008/`、`exp009/`、`exp010/` 零修改；完整代码、账本与报告均已双备份至本地 `exp011_mve/` 与 20TB 云盘 `H:\我的云端硬盘\OpenGen-Research\Exp011_MVE_A100\`。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与代码门禁**: 核验 `NVIDIA A100-SXM4-80GB (81,920 MiB)`、UUID、Drive 挂载成功；本地与 Colab `pytest -v exp011_mve/tests` `8 passed`、`ruff check --select F,I,E9 exp011_mve` 零警告；全部 16 个基线变体严格对齐 `2.00M ± 5%`、`FP32` 时间运算；Part 1 + Part 2 `smoke` 均 0 报错通过。
  - **训练（192 个独立模型单元，原子 checkpoint + 断点续训 + 云盘实时同步）**: MVE-1 `24` + MVE-1B `3` + MVE-2 `21` + MVE-3 `18` + MVE-4 `60` + MVE-5 `18` + MVE-6 `48`。
  - **任务评测**: 覆盖 8 大控制变量（频率 OOD、Hawkes 聚集、SID/CKA、99% 冗余与 `gradSNR`、乱序到达与负 $\Delta t$、抖动/量化、L1–L4 黑障 VPT、CT-ICL 与解析 RBF-GP + 参数探针 $R^2$、限时训练 Two-Way ANOVA）。
- **核心结论（完整 3 种子数据见 [REPORT_EXP011_MVE.md](exp011_mve/REPORT_EXP011_MVE.md)）**:
  1. **MVE-1 & MVE-2（密度偏差与过采样）**: `MW-CTAttn` 50Hz OOD 最优（`0.0515`）且是**唯一**在 $\rho=50\%\to 99\%$ 实现**零退化（`-1.3%`）**的模型（`S5-VarDt` `+43.5%`、`mTAN` `+35.8%`、`EventGate` `+31.3%` 均崩溃）；强聚集 Hawkes 下纯 SSM 退化 `>3.1×`。
  2. **MVE-3（乱序因果边界）**: 流式 `S5-VarDt` 在延迟、乱序与可见性共同变化时误差上升（`DR_ooo30=4.15×`, `ooo50=1.160`），而置换不变注意力全员稳健（`DR=1.01–1.08`）。
  3. **MVE-4（黑障自治推演反转）**: 连续选择性 SSM `Mamba-Dt` 在 L1/L2/L3/L4 全 4 级长黑障（H2.0）全面第一（L1 `0.0082` 领先纯注意力 `5.7×`，L3 混沌 `0.2126, VPT=3.94s`）；H7 `Hybrid-S5-Attn` 在 L2/L3 短跨度第一且 L2–L4 均胜过纯 `Trans-CTRoPE` 和 `S5-VarDt`。
  4. **MVE-5（连续时间 ICL 探针结果）**: 仅 `Mamba-Dt`（`0.4349`）在 OOD $\omega_0$ 击败解析 RBF-GP（`0.4814`），但注意力族在隐空间线性辨识 $\omega_0$ 的 $R^2$ 远高（`0.70–0.79` vs `0.27`）。
  5. **MVE-6（架构 × H6 因子消融）**: 可并行 3 架构 ANOVA 中 $\eta^2_{\text{Train}}=0.5536$ 与 $\eta^2_{\text{Arch}}=0.4192$ 共同主导；`MW-CTAttn + T3 (SIRA)` 取得全场最优 `0.1971 ± 0.0032`。
- **实际跑过的核心命令**:
  - 本地门禁：`python -m pytest -v exp011_mve/tests`、`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve`
  - Colab A100：`exp011_mve.runner`（`smoke` → `fast` → `launch_3seed.py` 93/93）+ `exp011_mve.part2_runner`（`smoke` → `full` 99/99）
  - 本地归档：`python exp011_mve/extract_results.py`、`python exp011_mve/extract_part2.py`
- **证据位置**: [exp011_mve/REPORT_EXP011_MVE.md](exp011_mve/REPORT_EXP011_MVE.md) · `exp011_mve/evidence/`（全部 7 份汇总 JSON + `ledger.jsonl` + `ledger_part2.jsonl`）· 20TB Google Drive `H:\我的云端硬盘\OpenGen-Research\Exp011_MVE_A100\`
- **下一条可执行命令（复核 Exp011 全量单测、代码门禁与历史零改动）**:
  ```powershell
  python -m pytest -q exp011_mve/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp011_mve; git diff --stat -- open_gen/ experiments/ exp008/ exp009/ exp010/
  ```

---

## 2026-12-24 10:35 · Exp010 Stage 0–2 完整收口归档（Exp009 零训练全量 512 复审 + H5 补测 + Stage 1 417 runs 已推送 GitHub）

[Stage 0–2 正式报告](exp010/REPORT_EXP010_STAGE1.md) · [Exp009 零训练复审汇总](exp010/evidence/exp009_zero_train_reaudit_summary.json) · [H5 补测汇总](exp010/evidence/h5_probe_supplement_summary.json) · [Stage 1 解析孪生汇总](exp010/evidence/stage1_analytic_twins_summary.json) · [过夜状态表](exp010/evidence/pipeline_status.json)

- **运行状态**: Exp010 Stage 0、Exp009 零训练全量 512 复审、H5 恒定 40 ms 补测（Part A）与对齐 Stage 2 探针动力学（Part B）、Stage 1 Tier 1 全部 9 项解析孪生（`2M` + `32.7M` 417 runs）已**全部收口并归档推送至 GitHub `research/exp010-physical-time`**。实验室 RTX A6000 残留训练进程已清零（`47,112 MiB` 空闲、`1%` 利用率、`67°C`）；**未使用任何 Colab GPU**；`open_gen/gen_model.py`、`experiments/exp_001*..exp_007*`、`exp008/`、`exp009/` 与远端 `C:\opengen_exp009` 保持零修改。**按用户指示，暂不启动 Stage 3（3D MuJoCo 接触闭环）。**
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查**: 远端与本地 `pytest -q exp010/tests` `31 passed`、`ruff check --select F,I,E9 exp010` 零警告、`exp008/scripts/verify_release.py` `PASS`、`exp009/SHA256SUMS.txt` `44/44 ok`；A6000 结项清零核验通过。
  - **训练（累计 `523,600` GPU 优化步）**: 预热探测 `2,400` 步 + Stage B `phase1a_2m`（`162 × 1,200 = 194,400` 步）+ Stage C `phase1b_32m`（`255 × 1,200 = 306,000` 步）+ H5 补测 Part B 对齐动力学（`24` runs = `20,800` 步）；**Exp009 全量 512 复审（Stage A）与恒定 40 ms 补测（Part A）均严格 0 步训练**。
  - **任务评测**:
    - **Stage A（`172/172` 检查点）**：原生 `int64 ns` 全量 `2,048` 窗口（512 唯一场景 × 6 分层，零截断，S1+S2 分维）+ 60 核心检查点 `probes_v2` & `CF-0..CF-5`；
    - **H5 Part A（`36` 核心检查点）**：严格限定 `nominal_async`（384 窗 / 96 场景，恒定 `40.00 ms` 延迟，纯抖动包龄 `68.3 ± 14.0 ms`）；
    - **Stage B/C（`417/417` runs）+ Part B（`24` 对齐 runs）**：未见 `256` 对（`512` 样本）配对孪生验证集 + `CF-0..CF-5` + 对齐版 `probes_v2`。
- **核心结论（完整表格与 95% $t$-CI 见 [REPORT_EXP010_STAGE1.md](exp010/REPORT_EXP010_STAGE1.md)）**:
  1. **Exp009 全量 512 复审**：`nominal_async (40 ms)` 上 `C` 与 `D` 打平（$p \ge 0.27$），原生时间戳优势集中于 **`high_delay_240ms`** 与 **`stiff_lowfric_extrap (48–258 ms)`**（`medium`/`xl_15m`/`xxl_100m` 均显著胜出，`xl_15m` 甚至 `5/5` 击败 `3×` 步数 `B_iso`）；此前隐形的 S2（96 场景 4 维）在 `xxl_100m` 误差暴涨至 `0.548–0.622`（`xl_30m` 仅 `0.274–0.318`），坐实短预算欠训练。
  2. **H5（Exp009 Q4）三重分离裁决**：① 证伪“大模型固有时间戳坍缩”——时间必要孪生上 `32.7M` 稳定保持 `R² = 0.979–1.000`（`index_pos ≈ 0`），且 Exp009 `CF-1 (C→D)` 功能敏感度在 `32.7M` 达最高峰（`0.0490`）；② 恒定 40 ms 单分层内 `C` 纯抖动包龄确随规模衰减（`0.542 → 0.431 → 0.050 → 0.005`，`PCA-64` 与 `MLP` 均复现），但同模型 `max_force_n` 保持 `0.835–0.925`、`B` 保持 `0.433–0.484`，归因于**任务冗余捷径（E4）× 114-token 短预算（E3）**；③ 意外查出 `32.7M OpenGen-v0` 主干探针已达 `0.979–0.999` 但动作却失败（`1.10–2.66x`），坐实其**主干→动作专家读出瓶颈**。
  3. **H1 / H2 / H4（`xl_30m, n = 5`）**：H1 9/9 任务 $p_{\text{holm}} < 0.0001$（`0.02–0.16x / 97–100%` vs `index_pos` `1.07–1.15x / 0%`）；H2 主干隔离 `rope_v0band_fm` 9/9 任务 `5/5` 完胜 `opengen_v0_fm`（`T3a` `0.08x` vs `2.48x`, $p_{\text{holm}}=0.0004$；`T3b` `0.13x` vs `1.28x`, $p_{\text{holm}}<0.0001$, `CF-5b=0.0000`），而 `clean_l1` vs `flow_matching` 无显著差（$p_{\text{holm}} \ge 0.34$）；H4 证实 Chronos `0.1–2.0 s`（50% 旋转）在 `5–25 ms` 达 `0.10x/100%`、在 `1.26–5.04 s` 仍达 `0.16x/98%`，与 `0.01–60 s` / `0.02–4.0 s` 无显著差（$p_{\text{holm}} = 0.25\text{–}1.00$）。
- **实际跑过的核心命令**:
  - 远端 A6000：`reaudit_exp009_checkpoints.py --resume`、`a6000_overnight_pipeline.py --steps-2m 1200 --steps-32m 1200 --num-shards 2`、`run_h5_probe_supplement.py`
  - 本地验收：`python -m pytest -q exp010/tests`、`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp010`、`python exp008/scripts/verify_release.py`、`exp009/SHA256SUMS.txt` 校验
- **证据位置**: [exp010/REPORT_EXP010_STAGE1.md](exp010/REPORT_EXP010_STAGE1.md) · `exp010/evidence/`（`stage0_gate_report.json`、`exp009_zero_train_reaudit_summary.json`、`reaudit_per_ckpt.jsonl`、`h5_probe_supplement_summary.json`、`stage1_analytic_twins_summary.json`、`stage1_runs_s0/1.jsonl`、`pipeline_status.json`）
- **未完成项（待用户下达指令后开启）**:
  1. **Exp010 Stage 3（Tier 2 修复版 `S1-v2/S2-v2` 3D MuJoCo 接触闭环 + 三频率解耦对照 + `ChronosJointTimePolicy` vs `OpenGen-v0` vs 同通道经典控制）**；
  2. **自研夹爪真机数据接入**：待新夹爪就绪后按 `exp010/contracts.py` 的 `SensorEvent`（`FORCE / PROPRIO / GRIPPER / RGB` + `int64 ns`）直接采集并验证。
- **下一条可执行命令（开启 Stage 3 前核对基线与历史完整性）**:
  ```powershell
  python -m pytest -q exp010/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp010; python exp008/scripts/verify_release.py
  ```

---

## 2026-12-23 · Exp010 Stage 0（0A+0B）纯 CPU 代码与门禁验收通过（分支 `research/exp010-physical-time`）

[Stage 0 门禁证据](exp010/evidence/stage0_gate_report.json) · [门禁脚本](exp010/scripts/stage0_gate.py) · [Exp010 主方案](docs/EXP010_PHYSICAL_TIME.md) · [假说矩阵 H1–H7](docs/EXP010_HYPOTHESIS_MATRIX.md) · [Benchmark 规格](docs/EXP010_BENCHMARK_SPEC.md)

- **阶段状态**: 已在 `exp010/` 完成 Stage 0（0A 评测/反事实/探针修复 + 0B 最小可替换组件与 Tier 1 解析孪生基准）全部纯 CPU 实现、门禁验收并同步至 GitHub `research/exp010-physical-time`；**未修改 `open_gen/gen_model.py`（Hypothesis v0）以及 `experiments/exp_001*..exp_007*`、`exp008/`、`exp009/` 任何历史文件**，且**未启动 GPU 训练**。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与代码门禁（纯 CPU）**:
    - `exp010/tests` 全量单测 **`31 passed`**（`17.66s`，含严格因果律、`int64 ns` 7 格式化器、`CF-0..CF-5` Oracle 校准、`probes_v2` 嵌套 CV Ridge + 非线性 MLP、9 个解析孪生任务、`257` 与 `2048` 窗口零截断覆盖守卫、5 种时间编码器 × 2 种目标函数前/反向与 1000 s 时钟平移不变性、`OpenGenV0Adapter` 零改源码封装与参数/MACs 账本）；
    - 代码检查 `.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp010` **`All checks passed!`**；
    - 历史回归与归档完整度：`tests`（Exp007 遗留单测）**`28 passed`**、`exp008/scripts/verify_release.py` **`PASS`**、`exp009/SHA256SUMS.txt` **`44/44 ok, 0 bad`**、`git diff --stat -- open_gen/ experiments/ exp008/ exp009/` 为空。
  - **训练**: **0 步 GPU 训练**（仅在单测 `test_tiny_cpu_smoke_chronos_rope_beats_index_pos_and_bayes_floor` 中执行 220 步微型 `tiny_debug` CPU 梯度流冒烟验证，确认 `rope_chronos` 打破贝叶斯时间盲下界而 `index_pos` 严格受限）。
  - **任务评测**: **0 回合新 MuJoCo 闭环评测**；完成 Tier 1 全部 9 项解析孪生任务（`T1–T3` + `T_scale_fine/mid/ext`）Oracle 与 IndexPos 门禁校准，以及 `CF-0..CF-5` 正交性与 `probes_v2` 合成诊断验证，结果落盘至 [stage0_gate_report.json](exp010/evidence/stage0_gate_report.json)（`all_gates_passed: true`）。
- **本轮新增模块（均位于 `exp010/`）**:
  - 数据契约与 7 组因果格式化器：`exp010/contracts.py`（已预留 `Modality.GRIPPER` 与 `Modality.RGB`，兼容后续自研夹爪数据日志）、`exp010/formatters.py`（`A/B/C/D/D2/D2_mod/E` 与不变量真值目标）；
  - 可替换时间编码与策略：`exp010/encoders.py`（`index_pos` / `add_time_fourier` / `rope_chronos` / `rope_chronos_full` / `rope_opengen_v0` / `rope_band_0p02_4s` + `analyze_rope_kernel`）、`exp010/policies.py`（`ChronosJointTimePolicy` 支持 `2.10M / 33.1M / 98.7M` 及 `flow_matching/clean_l1`，`OpenGenV0Adapter` 零改源码封装 `open_gen/gen_model.py` 并修复硬编码 `delta_s=0.04`）；
  - 修复版反事实、探针与零截断评测：`exp010/eval/counterfactuals.py`（`CF-0..CF-5` + 自动不变量校验）、`exp010/eval/probes_v2.py`（按 episode 分组、嵌套 CV 岭回归 + 非线性 MLP 探针）、`exp010/eval/twins_analytic.py`（9 项严格可辨识解析孪生 + `OracleAnalyticPolicy`）、`exp010/eval/coverage_guard.py`（零 256 截断、按任务/分层/动作维分报与封存延迟硬校验）；
  - 门禁与单测：`exp010/scripts/stage0_gate.py`、`exp010/tests/`（4 个测试文件，31 项测试）。
- **实际跑过的核心命令**:
  - `python -m pytest -v exp010/tests`（`31 passed`）
  - `.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp010`（`All checks passed!`）
  - `python exp010/scripts/stage0_gate.py`（`PASS` -> `exp010/evidence/stage0_gate_report.json`）
  - `python -m pytest -q tests`（`28 passed`）
  - `python exp008/scripts/verify_release.py`（`PASS`）与 `exp009/SHA256SUMS.txt` 校验（`44/44 ok, 0 bad`）
- **证据位置**: [exp010/evidence/stage0_gate_report.json](exp010/evidence/stage0_gate_report.json)
- **未完成项**:
  1. **A6000 零训练复审 Exp009 既有检查点（H5 竞争解释 E1–E3）**：用 `exp010/eval/probes_v2.py` 与 `counterfactuals.py`、`coverage_guard.py` 复审 `exp009` 已有 `2.08M / 17.3M / 32.7M / 97.3M` 检查点（不训练，先零成本裁决 H5 并补全 512 场景全覆盖基线）；
  2. **Stage 1（Tier 1 解析孪生 `2M` + `32.7M` 配对训练）**：验证 H1（四因素分解）、H2（Chronos 联合时间 DiT vs OpenGen-v0）、H4（RoPE 频带理论与实证）；
  3. **Stage 2–4（Tier 2 修复版 `S1-v2/S2-v2` 3D MuJoCo 接触闭环 + 频率解耦对照 + 自研夹爪真实硬件日志接入）**。
- **下一条可执行命令（复核 Stage 0 全绿并准备提交或对接 A6000 零训练复审）**:
  ```powershell
  python -m pytest -v exp010/tests; .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp010; python exp010/scripts/stage0_gate.py
  ```

---

## 2026-12-23 · Exp010 研究设计、仓库审计与 GitHub 门面整理（分支 `research/exp010-physical-time`）

[长期路线图](docs/OPEN_GEN_RESEARCH_ROADMAP.md) · [Exp010 主方案](docs/EXP010_PHYSICAL_TIME.md) · [可证伪假说矩阵 H1–H7](docs/EXP010_HYPOTHESIS_MATRIX.md) · [Benchmark 与探针规格](docs/EXP010_BENCHMARK_SPEC.md) · [仓库总览 README](README.md)

- **阶段状态**: 已基于远端已核验的 Exp009 归档 `4ac29ea`（含 `exp009/README.md` 与 `exp009/.gitattributes`）建立研究分支 `research/exp010-physical-time`，完成仓库源码审计、*Chronos Policy*（arXiv:2610.13929v1）文献与 RoPE 相位核验、4 份设计文档、根目录 `README.md` 总览重写，并同步至 GitHub 设为默认分支（`main` 原样保留与上游 `kyegomez/Open-Gen` `394e12e` 对齐）。**未修改 `open_gen/gen_model.py` 与 `experiments/exp_001*..exp_007*`、`exp008/`、`exp009/` 历史归档，未启动任何 GPU 训练或大规模代码重构。**
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查与离线校验**: 本轮仅执行本地仓库只读审计、Python 纯数值相位核验、`exp008/scripts/verify_release.py`（`PASS`）与 `exp009/SHA256SUMS.txt` 全量核验（`44/44` 零偏差）；**未申请或占用任何 GPU（本地 A6000 / 云端 Colab 均 0 消耗）**。
  - **训练**: **0 步**（仅完成审计、设计与仓库整理）。
  - **任务评测**: **0 回合新闭环评测**；仅对 Exp009 既有产物与代码执行审计复核。
- **本轮核心审计发现（驱动 Exp010 Stage 0 前置修复）**:
  1. **`exp009/README.md` 与源码联合确认的封存评测缺陷**: `_eval_action_val` 截断为 `min(256, cache.n)` 致原离线总分仅覆盖前 64 个常规 S1 场景；`build_paired_pools` 用默认 `40ms/35ms/35%` 覆写各分层到达通道且硬编码 `delta_s=0.04`；离线仅评第 2 维动作并混用 S1/S2 归一化量纲；闭环另采 12 个固定 `900 N/m` 刚度 S1 场景，无变刚度与 S2 闭环；S1 专家数据采集含未写入 `ac_cmd` 的 100 Hz 隐藏内环，闭环仅执行单标量 `dz`。
  2. **`probe_timescales.py` 反事实与探针混杂**: `timestamp_erased_uniform_D` 与 `timestamp_scrambled_dt` 均保留首尾两端点（与 Exp008 `D` 不一致）、硬编码 `delta_s=0.04`；`_extract_timescale_targets` 用输入 `cache.times_s` 算 `med_staleness_ms` 致 `D` 组 $R^2$ 全面高于 `C`；固定 `alpha=10.0` 且 `n<=512` 在 `97.3M (d=576)` 陷入高维过拟合（`fast_abs_dF_dt` 出现 `-0.32/-0.91` 负 $R^2$）。故 Q4 暂定为待验证现象，不预先认定为坍缩。
  3. **Chronos Policy 文献与数学核验纠偏**: `0.1–2.0 s`（16 对局部旋转）在 `10 ms` 已有 `36°` 相移（`rot_dist=0.2708`），可区分 `10 ms`；`>2.0 s` 呈准周期轨道（`[0.5, 30] s` 最大非对角余弦核 `0.669`，非 `1.0` 完全混叠），多尺度编码优势归入 H4 待实验验证。
- **实际跑过的核心命令**:
  - `git fetch marco` & `git checkout -B research/exp010-physical-time 4ac29ea`
  - `.\.venv\Scripts\python.exe exp008/scripts/verify_release.py`（`PASS`）
  - Python 核验 `exp009/SHA256SUMS.txt`（`0` mismatches，44/44 通过）与 `arch_scaling_main_results.json` / RoPE 相位核计算
- **证据与设计文档位置**:
  - [README.md](README.md) · [docs/OPEN_GEN_RESEARCH_ROADMAP.md](docs/OPEN_GEN_RESEARCH_ROADMAP.md) · [docs/EXP010_PHYSICAL_TIME.md](docs/EXP010_PHYSICAL_TIME.md) · [docs/EXP010_HYPOTHESIS_MATRIX.md](docs/EXP010_HYPOTHESIS_MATRIX.md) · [docs/EXP010_BENCHMARK_SPEC.md](docs/EXP010_BENCHMARK_SPEC.md) · [exp009/README.md](exp009/README.md)
- **未完成项**:
  - Stage 0 实现与门禁：新建 `exp010/` 最小可替换接口、`CF-0..CF-5` 反事实、`probes_v2`（零训练先用 Exp009 检查点裁决 H5 的 E1–E3）、修复版 `S1-v2/S2-v2` 与 `T1–T3` 解析孪生基准单测；
  - Stage 1–4 实验执行（`2M` 快验 → `32.7M` 主力 iso-step & iso-FLOPs → 条件触发 `97.3M` 确认与单次开封 `exp010_sealed_v2`）。
- **下一条可执行命令（进入 Stage 0 前复核基线与历史哈希完整性）**:
  ```bash
  git status -sb && python exp008/scripts/verify_release.py
  ```

---

> **Exp009 评测范围更正**　请先读[复核与下一轮交接](exp009/README.md)。原离线总分只取前 256 个窗口，不能代表完整 512 场景。闭环另用 12 个 S1 场景。原报告与图表按历史记录保留。

## 2026-12-22 · Exp009 A6000 12h Scaling 归档（分支 `research/exp009-a6000-scaling`）

[完整报告](exp009/REPORT_EXP009.md) · [状态总表](exp009/STATE.json) · [运行日志](exp009/RUNLOG.md) · [逐检查点结果 CSV](exp009/scaling_results.csv) · [性能基准](exp009/benchmark_results.json) · [SHA-256 清单](exp009/SHA256SUMS.txt)

- **运行状态**: 实验室单卡 `NVIDIA RTX A6000` 全部任务已完成并清零退出（`AFTER_CLEAN_PROCS=0`，显存空闲 `47,100 MiB`，利用率 `2%`）；**本轮未申请任何 Colab GPU**。历史 `exp008/` 与 `experiments/exp_001*..exp_007*` 未修改。
- **区分设备检查 / 训练 / 任务评测**:
  - **设备检查**: `exp009/evidence/a6000_env_and_restore_audit.json`、`exp009/benchmark_results.json`（`PrestackedPoolTensorCache` 与 `_collate` `max_abs_diff = 0.0`）、`exp009/evidence/exp009_ckpt_restore_proof.json`（`97.3M` `C` 权重严格加载 `eval_pred_max_abs_diff = 0.0`、BF16 反向有限）、远程 `pytest -q tests -k "not robomimic"`（`28 passed`）、本地 `exp008/scripts/verify_release.py`（`PASS`）。
  - **训练（共 `161,850` GPU 优化步）**: P0 `big_gpu_job.py`（`17,100` 步，`scale_to_100m_decision` 通过）+ Step 5 四规模 × `B/B_iso/C/D` × 3 模式（`172` 单元 + `14` 预训练，`112,350` 步）+ Step 6A 数据 Scaling（`8,221` 独立 S1 场景 + 等总窗口控制，`23,760` 步）+ Step 6B 100 Hz 反射融合 `F0..F3`（`24` 单元，`8,640` 步）。
  - **任务评测（共 `23,980` 回合三维 MuJoCo 闭环）**: 含严格事前锁定、单次开封的 `exp009_sealed_test_512`（`manifest_sha256=65eff92c8cc80c28aef4be0999ed96b4fdcd2596bb42917b6b9b88e14c534eb1`，`172` 检查点全量 512 场景离线 + 5 条件闭环 `5,100` 回合，证据见 `exp009/evidence/sealed_512_confirmation.json`）。
- **核心发现与诚实局限**:
  - **Q1 (`C` vs `B/D`)**: `Sealed-512` 离线动作误差上，`C` 在 `2.08M`、`17.3M`、`97.3M` 均显著优于 `B` 和 `D`（Holm `p ≤ 0.046`）；闭环 `240ms` 上 `medium C` 大幅击败 `B`（`-1.886 N, p_h=0.0121`）与 `D`（`-1.735 N, p_h=0.0029`），`xxl_100m C` 击败 `B`（`-1.124 N, 3/3`）。**诚实反例**：`xl_30m` `200Hz` 闭环中 `D` 显著优于 `C`（`C-D=+0.606 N, p_h=0.0477`），且 `3×` 步数 `B_iso` 在 `17.3M/32.7M` 离线误差上优于 `1× C`。
  - **Q2 (因果 SSL)**: `Sealed-512` 全部 `12/12` 单元受益，`xxl_100m C` 最大（`-0.0156, p=0.0226`）。
  - **Q3/Q5 (追赶 PI 与 100 Hz 反射融合)**: 独立场景多样性优于重复窗口（最高 `-0.98 N`）；纯 20 Hz 外环 `unresponsive_rate` 被锁死在 `0.62–0.74`。接入 100 Hz 创新门控融合（`xl_30m F3`）后过载率降 `7×–40×`，`delay_240ms` 降至 **`3.0655 N`**，正面击败 `PI_20hz`（`3.0796 N`），距 `PI_spinal_10ms`（`1.48–2.00 N`）仍差 `1.2–1.5 N`。
  - **Q4 (多时间尺度探针)**: 有效秩随规模单调增 `3.8×`（`force_tokens: 31.1 → 118.4`），但短预算下 `32.7M/97.3M` 的 `sensor staleness` 可解码度衰减至 `0.158/0.072`。
- **实际跑过的核心验证命令**:
  - `.\.venv\Scripts\python.exe exp008/scripts/verify_release.py`（`PASS`）
  - `.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp009`（`All checks passed!`）
  - 远程 `C:\opengen_exp009\venv\python.exe -m pytest -q tests -k "not robomimic"`（`28 passed`）
- **证据位置**: `exp009/evidence/`（含 `arch_scaling_main_results.json`、`data_scaling_results.json`、`reflex_fusion_results.json`、`sealed_512_confirmation.json`、`drive_backup_manifest.json` 等）、`exp009/figures/fig1..fig6*.png`、Google Drive 20TB `OpenGen-Research/Exp009_A6000/`。
- **未完成项（留给下一轮 H100/G4 重卡）**: `97.3M+` 充分收敛训练（`bs=64–128, lr=1e-4, 5k–15k` SSL 步 + 闭环早停/EMA）、带包龄/`|dF/dt|` 辅助头的 SSL、`F3` 双任务（S1+S2）DAgger/残差 RL、`32k–100k` 场景扩展、真机验证与可选 14-token 异步 `E` 基线。
- **下一条可执行命令（接手 H100/G4 或复核本轮归档前运行）**:
  ```bash
  python exp008/scripts/verify_release.py && python -m ruff check --select F,I,E9 exp009
  ```

---

## 2026-12-21 · Exp008 云端归档

[完整报告](exp008/REPORT_EXP008.md) · [Colab 与 Tailscale A6000 执行方案](exp008/COMPUTE.md) · [逐种子汇总](exp008/evidence/l4_results/exp008_mujoco3d_trials.csv)

云端已停。L4 第五次申请后完成 Draw2D 14,400 步、三维仿真 21,000 步，共 35,400 步，另有恢复测试。三维闭环 10,920 试次。五个确认种子上原生异步 C 的四组均值均排学习策略第一，但相对 B、D 的主要比较未通过 Holm 校正，PI 仍更好。不可推断已解决真机迁移。大卡四次 503，预训练尚未开展。

先执行 `python exp008/scripts/verify_release.py`。历史执行命令见 [RUNLOG](exp008/RUNLOG.md)，原始提交中 97 项 SHA-256 已核对。公开版移除私有 Drive ID，新增恢复凭证 v2、跨平台路径和离线检查；云端快照不能直接当活跃队列。下一步在获准空闲的 RTX A6000 或单个 Colab 大卡上，准备数据并执行 `EXP008_BIG_STAGE=1_bench200 python -u -m exp008.scripts.big_gpu_job`。未运行新 GPU 作业。

## 以下为 007 历史交接

> 下轮按 [PLAN_96H.md](PLAN_96H.md) 分阶段推进，最多 96 小时。007 已归档，008 尚未启动。本地提交号对应归档源版本。

**2026-12-20 · 分支 `research/exp007-colab-results` · `007A`、`007B`、`exp_007_timing` 已完成验收，下一步 `exp_008` 待实施**

> **给下一位 Agent 的指令**　本轮 8 小时研究已完成 `007A` 三个评分反例修复与门禁、`007B` 四任务 GPU 训练与 `20 vs 10+10` 比特一致子进程恢复（`max_final_param_abs_diff=0.0`），以及 `exp_007_timing` 21 个运行目录（`390,000` 优化步，最高 10 配对种子）的原生多速率接触时序专项研究。详见中文总报告 [REPORT.md](REPORT.md)、[exp_007_eval_gpu/README.md](experiments/exp_007_eval_gpu/README.md) 与 [exp_007_timing/README.md](experiments/exp_007_timing/README.md)。下一步从 `008`（跨夹爪与画图掉点定位）接手。

长期目标是让冻结权重的策略仅凭一条含观测和动作的示范完成留出任务。相同现场换示范，目标应随之切换。保持示范、改变布局或接触条件，策略应调整动作并实现原目标。当前证据限于二维合成仿真，尚未验证真机或 GEN 同等能力。

| 顺序 | 本轮要回答的问题 | 状态 |
| --- | --- | --- |
| 007A | 策略能否绕过示范、松爪或实际擦拭而得分？ | **已完成**（`ca265dd`，`pytest` 与 `--gate` 均返回 `0`，`counterexamples: []`，原/新种子均验证） |
| 007B | GPU 能否用四任务数据训练、恢复并执行开发集评测？ | **已完成**（`792c8b3`/`c67bea6`/`1ace0c8`，L4 上 `20 vs 10+10` 恢复 `max_diff=0.0`，`dev_eval` 无报错） |
| `exp_007_timing` | 异步传感器原生时间戳在短接触中是否优于统一采样/窗口聚合/抹去间隔？ | **已完成**（21 次运行 `390,000` 步；10 种子抖动丢包 `C-D=-0.487±0.219N`、`40ms` 矩阵 `20/20`；完整保留 `240ms`/`hz200`/`ReflexHead`/`small` 边界与负结果） |
| 008 | 统一模型画图掉点和换夹爪失败，问题出在何处？ | **下一步**（待在 GPU 做配对对照） |
| 009 | 连续经历能否带来超出同任务重复的单次示范能力？ | 待 008 确定稳定基线 |

## 先运行现有检查

新环境先取研究分支。已有工作区先用 `git status -sb` 和 `git rev-parse HEAD` 核对分支与本地修改，无需重新克隆。

```bash
git clone --branch research/exp007-colab-results --single-branch https://github.com/Marco6-3/Open-Gen.git
cd Open-Gen
```

在仓库根目录使用 Python 3.10+、PyTorch 2.1+ 和 pytest 8+。GPU 环境保留匹配驱动的 CUDA 版 PyTorch。完整项目依赖见 [pyproject.toml](pyproject.toml)。以下检查无需下载权重。

```bash
python -m pytest -q
python -B -X utf8 scripts/check_evidence.py
python -B -X utf8 scripts/check_evidence.py --cuda-smoke
```

- 本版 28 项测试通过。第二条查反例，第三条仅验证设备和计算路径。无 GPU 时跳过第三条。
- 已用单卡对 4 条 PickPlace2D 样本执行 FP32 前向、反向和动作预测，动作形状为 `[4, 3, 4, 8]`，优化器更新 0 次。它只验证这一路径可用，不能据此估算完整训练显存。
- [检查脚本](scripts/check_evidence.py) 的 CPU 输出还包括推块输入、换位计数和适配器梯度。历史生成器可重建旧样本，输出只含诊断信息。本轮只在新开发集上改方法，最终确认另封存独立数据。
- 暂不运行 [历史全量复现脚本](scripts/reproduce_all.sh)，它会训练并写入原实验目录。[旧 Colab 脚本](scripts/colab_gpu_scaleup.py)重复使用 `make_dummy_batch`，只能用来检查占位批次的计算，不能衡量任务能力。

## 007 已完成的检查

发布前在独立导出目录重跑 python -m pytest -q（28 项通过）和 python -B -X utf8 scripts/check_evidence.py --gate（返回 0，无残留反例）。GPU 恢复结果来自原始 L4 报告。可用 python scripts/audit_exp007_csv.py <解压目录> 重算主表。下一步先验证 Drive 跨进程恢复。

### 相关结果重新引用前，还要完成的检查

- **绕障推块**　`_eval_heldout_obstacle_push_family` 中目标横移 98 mm 后旧输入不变。验证当前目标、物体、障碍都可见，参考控制器能到达，整段运动路径均检查碰撞。
- **复合任务**　`evaluate_sealed_blind_task_select_and_wipe` 旧样本前 32 条仅 9 条实际换位。按布局分层，记录真实换位数。两次独立调用只能报告联合成功率。要证明自主衔接，须传递实际物理状态，并排除脚本指定下一阶段。
- **接触与延迟**　PI 与学习策略共享横向跟踪、观测、限幅和保护，随机化凹槽。对 `evaluate_latency_sweep_and_hardware_timing` 使用带时间戳的缓冲，按 10 ms 仿真步核验 0/40/80/160/240 ms 延迟，避免 40 ms 被取整为零。记录实际执行的动作块、反馈频率和 `model.reflex` 调用，单列手写反馈。

## 008　GPU 上先定位跨夹爪失败

历史 Draw2D 统一模型 2/16，专家 14/16。配置、夹爪与抽样不同，不能归因于容量。先在 [HypernetActionAdapter](open_gen/gen_model.py) 及动作转换路径验证六种夹爪、坐标往返、示范前缀和实际输入的夹爪参数。旧初始化下两个乘性分支梯度都为零，单侧随机化能打开梯度。用连续两次优化更新确认两侧都可学习。

- **主对照**　先固定 2.08M，比较双零与仅 `to_down` 小随机初始化。每个训练出的检查点都用原学习映射和已知夹爪的解析逆映射各评一次。解析映射直接从通用动作计算执行器指令，绕过学习适配器。若发现坐标错误，先单独修复并保留修前对照。
- **配对条件**　建议训练种子 501、502、503。固定数据、批次顺序、优化预算和评测场景。有效批量 32，沿用统一模型 3,000 次更新，其中画图 600 次。增加同规模、同画图预算专家和固定默认夹爪统一模型。每组共用 48 条正反笔顺开发样本，固定每条样本的画板姿态，分别报告默认及新夹爪。分开改变旋转、增益、极性，极性另用实际开合任务检验。
- **判断**　解析映射恢复则优先查执行器映射。仅改变初始化即可稳定改善则复核梯度路径。默认夹爪仍落后同规模专家则查多任务干扰。报告完成率、笔顺、路径误差及配对差异。冻结零步与从相同起点做 1/5/10 步适配分表。先用实测开销估算预算。若需放大，从同系列 `large` 开始，单独检验模型规模的影响，保留 0.3B 作为后续选项。

## 009　检验连续训练经历的贡献

复用 [build_abcd_datasets](opengen_lab/task03_experiences.py)。A 为显式配对参照，B 为连续流，C 为换成其他任务的前缀，D 为拼接同任务的独立前缀。B/C/D 保持后缀、监督、时钟与预算相同，检查拼接边界。比较 B 与 D 检验连续性，D 与 C 检验同任务关联。至少三个配对训练种子，加入 GRU、无示范和换示范对照。分别改变多样性、上下文和规模。若 B 与 D 持平，仅凭 B 优于 C 不能主张连续性带来增益。

## 本轮结束更新（2026-12-20）

- **已完成项**: `007A`（[README](experiments/exp_007_eval_gpu/README.md)）、`007B`（`resume_diff_report.json` `max_final_param_abs_diff=0.0`）、`exp_007_timing`（[README](experiments/exp_007_timing/README.md)、[数据与复算](experiments/exp_007_timing/ARCHIVE.md)、[REPORT.md](REPORT.md)）。
- **Colab 状态**: 会话 `<run-id>` 已于 `2026-12-20T13:30:01Z` 停止并核验释放（`Active assignments: 0`, `Usage rate: 0.00/hr`, 见 [colab_lifecycle.json](experiments/exp_007_timing/colab_lifecycle.json)）。
- **剩余未验证项**: `008` 跨夹爪适配器与画图掉点、`009` 连续经历 `A/B/C/D`、绕障推块与复合任务重新引用前检查、三维接触与真机验证。
- **下一条可执行命令（接手 008 前确认基线与门禁）**:
  ```bash
  git status -sb && python -m pytest -q && python -B -X utf8 scripts/check_evidence.py --gate
  ```

[原始目标](experiments/GEN-Research-Mission.md) · [历史交接](experiments/MASTER_HANDOVER.md) · [证据审查](experiments/EVIDENCE_AUDIT_BRIEF.md) · [评测审阅](experiments/ASTRA-EVIDENCE-REVIEW.zh.md) · [架构审阅](experiments/ASTRA-ARCHITECTURE-REVIEW.zh.md)
