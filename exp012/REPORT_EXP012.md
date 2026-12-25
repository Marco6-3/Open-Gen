# Exp012 实验报告：~2M 参数规模下多源异步物理时间机制验证与标准评测集（D）裁决

- **分支与提交基线**：`research/exp010-physical-time` @ `4a51dd4c36eacde2cf8a4aab106c3dd0046d0f97`
- **立项文件**：[CHARTER_EXP012.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/CHARTER_EXP012.md)（跑实验前按 [NEXT.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/NEXT.md) 立项准则事前锁定）
- **运行硬件**：实验室 `NVIDIA RTX A6000`（`49140 MiB`，UUID `GPU-e75c3efa-c23b-39aa-778f-a09074e72eee`），完成全部 **18 / 18** 个 GPU 训练与评测单元（6 种架构 × 3 随机种子 `101, 202, 303`）
- **证据文件**：
  - [summary_exp012.json](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/evidence/summary_exp012.json)
  - [ledger_exp012.jsonl](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/evidence/ledger_exp012.jsonl)
  - [remote_checkpoint_manifest.json](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/evidence/remote_checkpoint_manifest.json)（远端 `a6000:C:\opengen_exp012\work_full\checkpoints` 18 个最优权重 `.pt` SHA-256 清单）

---

## 1. 实验目标与协议控制

围绕核心研究问题——**如何设计直接接收异频多源物理时间戳 Token、并在采样条件变化时保持稳定状态估计与外推能力的神经网络**，`Exp012` 在严格控制条件下统一比较 6 类架构：

1. **参数量严格对齐 `2.00M ± 5%`**（`1,915,558` 至 `2,014,514`），所有时间差分、RoPE 旋转、局部时间测度与状态转移积分均强制在 **FP32** 执行；
2. **统一训练协议**：依据 [REPORT_EXP011B.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011b/REPORT_EXP011B.md) 因果裁决，全部模型统一使用 **`T3a` 双视图多频异步监督（SIRA 表征对齐权重固定为 `0.0`）**，消除不同监督预算或对齐损失混杂；
3. **无泄漏轨迹划分**：4D 非线性耦合 Duffing 振子链 + 4D Lorenz-63 混沌吸引子 1:1 混合动力学，按轨迹严格隔离 `train = 3,200 / val = 384 / test = 384`；观测窗 $t \in [0, 6.0\text{s}]$（严格因果可见性 $t_{\text{arrival}} \le t_{\text{now}}$，零未来填充），查询网格覆盖当前状态估计（$t_q = 6.0\text{s}$）、短跨度预测（$+0.10\text{s}\dots+1.00\text{s}$）与长黑障自治外推（$+1.25\text{s}\dots+4.00\text{s}$）。

---

## 2. 标准评测集（D）七轴完整结果（3 种子 `101, 202, 303`）

### 2.1 主指标汇总（Mean ± Std）

| 架构 | 参数量 | 状态估计 NRMSE $\downarrow$ | 短跨预测 NRMSE $\downarrow$ | 长黑障外推 NRMSE $\downarrow$ | 总体 NRMSE $\downarrow$ | 黑障 VPT (s) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Trans-IndexPE`（离散序号盲基线） | 2,014,484 | 0.4144 ± 0.0182 | 0.4090 ± 0.0148 | 0.5683 ± 0.0233 | 0.5159 ± 0.0117 | 0.00 ± 0.00 |
| `Mamba-Dt`（到达流连续 SSM） | 1,999,636 | 0.3107 ± 0.0091 | 0.3217 ± 0.0137 | 0.4344 ± 0.0066 | 0.3961 ± 0.0085 | 0.58 ± 0.42 |
| `Trans-CTRoPE`（纯物理时间 RoPE） | 2,014,484 | 0.1201 ± 0.0125 | 0.1134 ± 0.0063 | 0.2834 ± 0.0076 | 0.2358 ± 0.0061 | 2.27 ± 0.19 |
| **`MW-CTAttn`（局部测度加权单族）** | **2,014,514** | **0.0982 ± 0.0074** | **0.0955 ± 0.0041** | 0.2680 ± 0.0046 | 0.2209 ± 0.0042 | **2.40 ± 0.00** |
| `Hybrid-S5-Attn`（前置 S5 混合基线） | 1,915,558 | 0.1032 ± 0.0014 | 0.1038 ± 0.0017 | **0.2572 ± 0.0060** | **0.2139 ± 0.0044** | **2.40 ± 0.00** |
| `LMW-Mamba`（前置测度锚点+Mamba） | 2,000,496 | 0.1096 ± 0.0168 | 0.1160 ± 0.0164 | 0.3011 ± 0.0057 | 0.2495 ± 0.0071 | 2.00 ± 0.00 |

### 2.2 机制扰动、反事实与计算开销汇总

| 架构 | 重度乱序到达 NRMSE $\downarrow$ | 纯到达序损失 $\Delta_{\text{pure\_ooo}}$ | $8\times$ 重复爆发退化（零新信息） | $5\times$ 真实过采样增益（真新信息） | $+1000\text{s}$ 平移最大差 | 抹除时间戳损失 $\Delta_{\text{erase\_ts}}$ | 推理延迟 (`ms/batch`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Trans-IndexPE` | 0.6861 | +0.0052 (`undecided`) | **+60.11%** | **+0.2818（反向恶化）** | 0.0014 | +0.0000 | 23.9 |
| `Mamba-Dt` | 0.5336 | **+0.0924** (`3/3 > 0`) | +0.63% | -0.0897 | 0.0019 | +0.0147 | 74.8 |
| `Trans-CTRoPE` | **0.2936** | -0.0000 (`0`) | **+9.19%** | -0.0816 | 0.0120 | +0.1838 | **22.8** |
| **`MW-CTAttn`** | 0.2968 | **+0.0000 (`0`)** | **+0.30%** | -0.0739 | 0.0087 | **+0.2117** | 23.5 |
| `Hybrid-S5-Attn` | 0.3008 | +0.0022 (`3/3 > 0`) | -0.46%（跨种子波动 `-3.9%~+2.0%`） | -0.0542 | 0.0065 | +0.2153 | 26.7 |
| `LMW-Mamba` | 0.2992 | **+0.0000 (`0`)** | **-0.05%**（`-0.20%~+0.14%`） | -0.0617 | 0.0193 | +0.2023 | 47.3 |

---

## 3. 核心机制发现与逐种子配对分析

### 发现 1：离散序号位置编码在两类密度变化下同时失效（双对照因果证据）
- **零新增信息的 $8\times$ 重复爆发（`dup_burst_8x`）**：`Trans-IndexPE` 误差全线暴增 **`+60.11%`**（逐种子：`+56.91%, +59.09%, +64.33%`）；无测度权重的 `Trans-CTRoPE` 仍退化 **`+9.19%`**（`+8.17%, +11.45%, +7.95%`）；而引入局部时间测度偏置 $\alpha_h \log w_j$ 的 **`MW-CTAttn` 仅变化 `+0.30%`**（`+0.41%, +0.22%, +0.26%`），将密度偏差压低 **31 倍**。
- **包含真实中间状态的 $5\times$ 物理过采样（`true_oversample_5x`）**：当传感器提供 5 倍真实高频采样时，所有物理时间模型误差显著**下降**（`MW-CTAttn` `-0.0739`、`Trans-CTRoPE` `-0.0816`、`Mamba-Dt` `-0.0897`、`LMW-Mamba` `-0.0617`）；唯独 `Trans-IndexPE` 误差反而**恶化 `+0.2818`**（`0.5159 → 0.7977`），证明离散序号把采样密度变化误读为物理时间尺度拉伸。

### 发现 2：前置局部测度锚点彻底修复了连续 SSM 的乱序退化，但固定锚点瓶颈损失了高频相位精度
- 在相同可见事件集（`vis_sorted` vs `vis_arrival`）上，直接在到达流上递推的 `Mamba-Dt` 承受 **`+0.0924 ± 0.0073` 纯顺序退化**（逐种子：`+0.1026, +0.0865, +0.0880`），`Hybrid-S5-Attn` 因前置 2 层流式 `S5-VarDt` 亦存在一致正退化（`+0.0031, +0.0024, +0.0012`）。
- 候选架构 **`LMW-Mamba`** 将局部测度加权 CT-RoPE 交叉注意力置于 `Mamba-Dt` 之前，实现了严格 FP32 置换不变性（$\Delta_{\text{pure\_ooo}} = 3.5 \times 10^{-7}$），在乱序到达流上较 `Mamba-Dt` 降低误差 **`-0.2344`**（逐种子：`-0.2413, -0.2290, -0.2329`，`3/3` 一致），在 $8\times$ 重复爆发上较 `Mamba-Dt` 降低误差 **`-0.1493`**（`-0.1229, -0.1556, -0.1695`，`3/3` 一致），且训练耗时缩短 **`3.6×`**（`~725s` vs `~2592s`）。
- **诚实反例与瓶颈暴露**：尽管 `LMW-Mamba` 完全修复了 SSM 的乱序与密度弱点，但在长黑障外推指标 `long_blackout_nrmse` 上，`LMW-Mamba`（`0.3011 ± 0.0057`, `VPT=2.00s`）在 **3/3 种子上均劣于单族模型 `MW-CTAttn`（`0.2680 ± 0.0046`, `VPT=2.40s`）**，逐种子差值 `LMW - MW-CTAttn` 为 **`[+0.0435, +0.0300, +0.0259]`**。原因在于将多频原始连续事件压缩至 $R=64$ 个固定时间锚点（间隔 `95ms`）引入了相位量化瓶颈，不如 `MW-CTAttn` 直接在原始连续事件时间戳上做全分辨率积分精确。

### 发现 3：`Hybrid-S5-Attn` 相对单族 `MW-CTAttn` 无跨种子一致优势（存在反例种子 `s202`）
- 逐种子比较 `Hybrid-S5-Attn - MW-CTAttn`：
  - `long_blackout_nrmse`：`s101: -0.0079`、**`s202: +0.00004`（反例种子，未改善）**、`s303: -0.0246` → 跨种子方向不一致（**未决 `undecided`**）；
  - `overall_nrmse`：`s101: -0.0051`、**`s202: +0.0022`（反例种子，`Hybrid-S5-Attn` 劣于 `MW-CTAttn`）**、`s303: -0.0179` → **未决 `undecided`**；
  - `state_est_nrmse` 与 `short_forecast_nrmse`：单族 `MW-CTAttn` 均值（`0.0982`、`0.0955`）均优于 `Hybrid-S5-Attn`（`0.1032`、`0.1038`），且 `MW-CTAttn` 严格保持 $\Delta_{\text{pure\_ooo}} = 0$ 与更低推理延迟（`23.5 ms` vs `26.7 ms`）。

---

## 4. 事前锁定架构决策裁决（指向 `Exp013`）

按 [CHARTER_EXP012.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/CHARTER_EXP012.md) 第 4 节与 [NEXT.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/NEXT.md) 简洁性原则（*“只有混合结构带来稳定跨种子收益时才保留，否则保留单族模型，不增加结构复杂度”*）：
- **机器裁决字段**：`hybrid_decision_verdict.retain_hybrid_for_exp013 = false`。
- **架构选型结论**：**单族模型 `MW-CTAttn` 为当前最优主力异步架构**（兼顾最低状态估计误差 `0.0982`、零乱序退化、`+0.30%` 极端重复爆发不变性、`2.40s` 黑障有效预测时长与 `23.5 ms/batch` 高速推理）。在 `Exp013`（MuJoCo 三维机械臂三阶段闭环频率泛化 + `dysts` 10 系统族外部验证）中，以单族 `MW-CTAttn` 与 `Mamba-Dt` 对照工业界同步重采样基线 `Sync-ZOH-Grid` 及离散序号基线 `Trans-IndexPE`（同时附带 `LMW-Mamba` 作为解耦混合对照锚点以检验该结论在闭环控制中的外部一致性）。

---

## 5. 复现命令区分（设备检查 / 训练与标准评测集 D）

1. **本地静态检查与单元测试（含 `FastExactMambaScanFn` 解析伴随算子 `< 1e-5` 等价性测试）**：
   ```powershell
   .\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp012
   python -m pytest -v exp012/tests
   ```
2. **远端 RTX A6000 设备检查**：
   ```powershell
   ssh -o BatchMode=yes a6000 "nvidia-smi --query-gpu=name,uuid,memory.total,memory.used --format=csv"
   ```
3. **远端 RTX A6000 `Exp012` 全量 3 种子训练 + 标准评测集 D 七轴评测**：
   ```powershell
   ssh a6000 "set PYTHONPATH=C:\opengen_exp012\repo&& C:\opengen_exp009\venv\python.exe -u -m exp012.runner --repo-root C:\opengen_exp012\repo --work-dir C:\opengen_exp012\work_full --evidence-dir C:\opengen_exp012\evidence_full --mode full"
   ```
