# Exp012 立项说明（按 `NEXT.md` 4a51dd4 立项准则事前锁定）

## 1. 对应核心问题
> 如何设计一种神经网络，使其能够直接接收具有不同采样频率和物理时间戳的多源异步 Token，并在采样条件变化时保持稳定的状态估计与控制能力？

`Exp011` 与 `Exp011B` 暴露出单家族架构的结构性两难：
- **纯注意力族（`MW-CTAttn`、`Trans-CTRoPE`）**对到达序完全置换不变（$\Delta_{\text{pure\_ooo}} = 0$），且 `MW-CTAttn` 能消除高频冗余密度偏差，但在传感器长时中断（黑障外推 $t_q > t_{\text{now}}$）时缺乏连续动力系统状态演化算子，长跨度预测误差与有效预测时长（`VPT`）显著弱于选择性连续 SSM `Mamba-Dt`。
- **流式连续 SSM（`S5-VarDt`、`Mamba-Dt`）及既有 `Hybrid-S5-Attn`** 直接在到达序原始 Token 流上执行状态递推：一旦多传感器存在异构传输延迟导致乱序到达，流式状态即发生纯顺序退化（`S5-VarDt` `3.96×`、`Mamba-Dt` `1.16×`），且对单通道重复高频爆发敏感。

## 2. 实验变量与信息控制
- **自变量（6 种严格对齐 `2.00M ± 5%` 参数量、FP32 时间运算的架构）**：
  1. `Trans-IndexPE`：离散到达序号位置编码 Transformer（不读取传感器物理采样时间戳，物理时间盲基线）；
  2. `Trans-CTRoPE`：连续物理时间旋转位置编码 Transformer；
  3. `MW-CTAttn`：局部时间测度加权连续时间注意力 Transformer；
  4. `Mamba-Dt`：物理时间步长调制的选择性连续状态空间模型（在线到达流）；
  5. `Hybrid-S5-Attn`：Exp011 既有混合基线（`2 × S5-VarDt` 前置 + `2 × MW-CTAttn` 后置）；
  6. **`LMW-Mamba`（本轮候选解耦混合架构）**：**前置 2 层因果局部测度加权 CT-RoPE 锚点交叉注意力**（将任意乱序、异频多源事件置换不变地投影至相对于 $t_{\text{now}}$ 的 $R=64$ 个严格单调正步长因果时间锚点，含零事件安全先验键 `null_kv`）+ **中置 2 层选择性连续 `Mamba-Dt`**（在无乱序正步长锚点轨迹上积分隐状态至 $h(t_{\text{now}})$）+ **后置 8 子步自治选择性指数积分外推头**（针对 $t_q > t_{\text{now}}$ 无观测黑障推演）。
- **固定不变量**：
  - 统一采用 `Exp011B` 裁决胜出的 **`T3a` 双视图多频异步监督（对齐权重 `0.0`，不加 SIRA）**；
  - 同一套 `Data001` 4D 非线性耦合振子 + Lorenz-63 混沌混合轨迹集（按 `trajectory_id` 严格划分 `train=3000 / val=384 / test=384`）；
  - 相同 3 个随机种子（`101, 202, 303`）、相同优化器步数（`3,000` 步）、相同批次顺序。

## 3. 标准评测套件（原 D）与判定指标
1. **状态估计与黑障外推**：当前状态估计误差 `state_est_nrmse`（$t_q = t_{\text{now}}$）、短跨度预测误差 `short_forecast_nrmse`（$0.1\text{–}1.0\text{s}$）、长黑障外推误差 `long_blackout_nrmse`（$1.0\text{–}4.0\text{s}$）及无观测有效预测时长 `blackout_vpt_s`（NRMSE $\le 0.30$ 的持续秒数，上限 `4.0s`）。
2. **乱序与缺失分离（复用 `Exp011B` 协议）**：同一可见事件集（$t_{\text{arrival}} \le t_{\text{now}}$）配对比较 `capture` 序与 `arrival` 序，报告纯乱序损失 $\Delta_{\text{pure\_ooo}}$ 与缺失损失 $\Delta_{\text{miss}}$。
3. **采样密度变化双对照（区分重复观测与新增物理信息）**：
   - `dup_burst_8x`：仅对已到达的源 0/1 观测做 $8\times$ 微抖动重复复制（**零新增物理信息**），检验抗冗余密度偏差能力 $\Delta_{\text{dup\_8x}}$；
   - `true_oversample_5x`：在真值轨迹上以 $5\times$ 采样率获取**真实新增中间物理观测**，检验有效信息利用增益 $\Delta_{\text{oversample\_5x}}$。
4. **物理时间反事实（复用 `Exp010` 协议）**：全局时钟平移 `t -> t + 1000s` 不变性误差与抹除物理时间戳改为均匀网格的敏感度 $\Delta_{\text{erase\_ts}}$。
5. **计算开销**：A6000 推理延迟（`ms/batch`）与峰值显存（`MiB`）。

## 4. 事前锁定决策准则（影响 `Exp013-C` 机械臂闭环架构选型）
- 若 `LMW-Mamba` 在 3 种子上**同时满足**：① 纯乱序退化 $\Delta_{\text{pure\_ooo}} \approx 0$（击败 `Mamba-Dt` 与 `Hybrid-S5-Attn`），② 重复观测 `dup_burst_8x` 退化显著低于 `Trans-CTRoPE` 与 `Mamba-Dt`，且 ③ 黑障外推 `long_blackout_nrmse` / `blackout_vpt_s` 在 `3/3` 种子上稳定优于单模型 `MW-CTAttn`，则将 `LMW-Mamba` 纳入 `Exp013-C` 机械臂多传感器闭环主力候选；
- **若混合模型无上述跨维度稳定收益，则按 `NEXT.md` 规定保留单模型（`MW-CTAttn` 与 `Mamba-Dt`）进入 `Exp013-C`。**
