# Exp016 补充诊断一页中文结论（`exp016_diag/`，零新训练）

> **隔离与卫生声明**：所有分析均复用冻结权重与已有轨迹，独立落盘于 `exp016_diag/`（远端 `C:\opengen_exp016_diag\`，云盘 `H:\我的云端硬盘\OpenGen-Research\Exp016_PostDiag_A6000\`），**零覆盖 `exp013`–`exp016`、零新训练、零扩模、零新依赖、零新云资源**。`Exp016` 并发校准（`calib_w4/w8/w12`）曾为计时访问 `test_confirm_016` 的 `4` 个 `push` 回合（未参与任何模型/权重/超参选择），原报告与判据保持不变。

## 一、已验证（Verified）

1. **180 ms 历史复核与 Step 1B 内部一致性**（[diag1](evidence/diag1_exp015_180ms_replay.json)）
   - 在 `OCG-BilinearJ-CT / push / s303` 上严格使用 Exp015 原队列种子（`ep_seed*13+7`）与原两组 6 条件分批：`exp015_exact_6mix__fp32_fixed108`、`isolated_b48__fp32_fixed108`、`isolated_b1__fp32_fixed108` 三者**严格零差异**（`max_abs_action_diff == 0.0`，`8/48` vs `8/48`，0 回合不一致）。
   - 而 `exp015_exact_6mix__bf16_tf32_dyn` 在 step 2 分叉（`max_abs=1.7734`，step 25 轨迹差 `>=1 mm`，`6/48` 逐回合成败翻转）；`fp32_dyn` 在 step 1 分叉（`max_abs=0.6464`，`>1e-6` 始于 step 14）。说明 **BF16/TF32 + 动态填充宽度** 足以造成单权重在混批下的显著分叉。
2. **Push 接触力通道全部失效与停推物理重算**（[diag2](evidence/diag2_push_contact_and_braking_v2.json)）
   - 双独立 workcell 无污染核验：不调用 `mj_rnePostConstraint` 时 **`raw_cfrc_ext_max_N_without_rne = 0.0 N`**、**`touch_force_max_N = 0.0 N`**（`ARM_WORKCELL_MJCF` 无 body-force `<sensor>`，`mj_step` 不会更新 `cfrc_ext`）；仅诊断用 `mj_rnePostConstraint` 后 `cfrc_ext = 65.86 N`（含桌面反力），严格过滤 `ee_tip <-> puck_geom` 的 `mj_contactForce = 45.27 N`。**这意味着 Exp013–016 的 Push 策略完全没有收到任何真实接触力信号。**
   - 物理停推 v2（`0` 回合无接触，`1` 回合未检出抬手）：`OCG` 抬手时刻 `t_lift ≈ 0.73–0.92 s` 时冰球速度已达 **`+0.12–0.19 m/s`**，直到 `t_rel ≈ 2.40–3.37 s` 才解除接触（释放时仍有正向指令增量 `+0.0005–0.0016 m/step`），证实策略持续前推而非提前刹车。
3. **同接触快照因果分叉 `F1–F5` 锁定过冲双主因**（[diag3](evidence/diag3_contact_snapshot_fork.json)，3 种子均值）
   - **`F5` 立刻抬手回撤**：过冲全部 **`0.0 mm`** → 排除被动滑行惯性无法刹住。
   - **`F4` 专家接管**：`SR = 87.5%–95.8%`，过冲 `30.1–34.9 mm`，误差 `12.1–24.4 mm` → **执行器与物理臂完全来得及刹停**。
   - **`F2` 仅改最新视觉 `obj_pos`（保留旧历史帧）**：`180/400 ms` 下反暴跌至 **`1.4%–4.2%`**、过冲飙升至 `156–199 mm`（因两帧差分放大为虚假高速尖峰）。
   - **`F3` 同时修正当前 `obj_pos` 与 `obj_vel`**：`400 ms` 下 `BilinearJ` 从 **`11.1% → 65.3%`**（过冲 `114.6 → 40.3 mm`），`EntityGraph` 从 **`15.3% → 69.4%`**（过冲 `104.6 → 65.9 mm`）；但在 `10 ms` 下 `F3`（`51.4%–55.6%`）仍大幅落后 `F4`（`93.1%–94.4%`）。
   - **结论**：**长延迟（`180–400 ms`）过冲主要由过期/失真的物体位置与速度估计主导；标称短延迟（`10 ms`）剩余约 `39–43 pp` 差距则源于策略自身接触后动作切换/刹车控制不足。**
4. **Grasp `s303 / 400 ms` 35 例未分类失败分解**（[offline](evidence/offline_diag_summary.json)）
   - **`35/35`（100%）为纯 Z 轴抬升过高**：`dz_mean = +77.49 mm`（`final_obj_z = 208.13 mm`），水平误差仅 `14.27 mm`（`0/35` 超 `38 mm`），`0/35` 低于 `85 mm`、`grip_w = 16.39 mm`、`v_end = 0.019 m/s`。
5. **Step 2/3 配对明细、帧间扰动方向与独占 `B=1` 延迟**（[diag0](evidence/diag0_runtime_and_latency.json)、[diag4](evidence/diag4_interframe_direction_audit.json)）
   - 独占 A6000 `B=1` P99 延迟全部满足 **`50 Hz (<20 ms)`**：`R` `6.38–6.74 ms`，`B_Sync_Geo` `13.21–14.74 ms`，`D_Async_Geo` `16.50–17.87 ms`（Exp016 表内 `41–108 ms` 系 `w=12` 并发争抢所致）。
   - 帧间扰动窗口内 `max_abs_latest_vis_diff == 0.0`：在 **Grasp**（腕部/本体可观）上 `D_Async_Geo` 纠偏方向余弦为正（**`+0.116, signAgree=58.1%`** > `B: +0.068` > `R: -0.040`），与其 `2M/8M` 胜出一致；在 **Push**（接触力通道为 0，横向冰球冲量几乎不可观：`dProp=0.004–0.012, dWrist=0.002–0.006` vs `dOrc=0.57–0.60`）上，三模型余弦均为负（`-0.247 至 -0.322`）。
   - *混杂注记*：`D−B` 衡量的是整套异步时序方案（原始事件流 + CT-RoPE + 测度偏置 + 交叉注意力查询）vs 同步方案（ZOH 网格 + 位置编码 + 末帧读出）的整体差异。

## 二、仍不确定与复现限制

- **跨平台历史计数未精确逐回合对齐**：Exp015 原运行于 Colab A100（`PyTorch 2.14.1+cu130`, `MuJoCo 4.2.0`, Linux, cc `8.0`），本轮 A6000 为 `Windows 10, PyTorch 2.4.1+cu124, MuJoCo 4.0.1, cc 8.6`；因此在相同种子下复现到 `8/48 vs 8/48` 而非历史 `3/48 vs 10/48`，不能把全部跨平台差异归于单一算子。
- **Push `D_Async_Geo` 长延迟低于无几何 `C_Async_Base` 及无历史 `R`** 的训练期机理（是否因显式几何让网络过度捷径拟合低延迟 `obj_vis`）仍需单独受控验证。

## 三、证据路径

- 远端指纹与独占延迟：[diag0_runtime_and_latency.json](evidence/diag0_runtime_and_latency.json)
- Exp015 原种子 180 ms 复现：[diag1_exp015_180ms_replay.json](evidence/diag1_exp015_180ms_replay.json)
- 真实接触力与停推指标 v2：[diag2_push_contact_and_braking_v2.json](evidence/diag2_push_contact_and_braking_v2.json)
- 同快照因果分叉 `F1–F5`：[diag3_contact_snapshot_fork.json](evidence/diag3_contact_snapshot_fork.json)
- 帧间扰动纠偏方向余弦：[diag4_interframe_direction_audit.json](evidence/diag4_interframe_direction_audit.json)
- Step 1C `s303` 35 例分解与 Step 1E/2/3 明细：[offline_diag_summary.json](evidence/offline_diag_summary.json)
- 原 Exp016 报告：[REPORT_EXP016.md](../exp016/REPORT_EXP016.md)

## 四、下一项最小实验与工具取舍（暂不执行）

- **最能区分原因的下一项最小实验**：在 `ARM_WORKCELL_MJCF` 中补齐真实接触/力传感器（或通过 `mj_contactForce` 输出受控腕部触觉，严禁混入物理真值状态），并在 Push 异步/同步模型上做**“接触力开关 × 接触后刹车纠错示范（仅补 `F1→F4` 分叉态）”**的 2×2 最小对照，直接分离“可观接触信号缺失”与“接触后刹车策略失配”。
- **工具/路线取舍（基于证据，暂不启动）**：
  - **DAgger 纠错示范 — 值得优先考虑**：`10 ms` 下 `F4` 达 `93%–94%` 而 `F3` 仅 `51%–56%`，证实策略在接触后状态分布存在显著失配，少量专家纠错示范直击主矛盾。
  - **MJPC 状态估计对照 — 延后**：当前 Push 接触力通道为 `0.0`，应先修复传感器观测定义后再用 MJPC/EKF 做估计器上限对照。
  - **Rerun 多时间轴回放 — 暂不必需**：当前定量诊断（`dx/dy/dz`、`F1–F5`、`mj_contactForce`、`cos`）已能直接判定根因；仅当后续引入真机异步日志时再启用多时间轴可视化排查。
