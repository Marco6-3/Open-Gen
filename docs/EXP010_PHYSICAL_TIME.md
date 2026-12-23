# Exp010 研究方案：When Does Physical Time Matter? Investigating Temporal Information in Asynchronous Robot Policies

- **研究分支**: `research/exp010-physical-time`（基于远端已核验 Exp009 归档 `4ac29ea`，含 `exp009/README.md` 复核更正）
- **状态**: **研究设计、仓库审计与文献核验已完成；尚未启动任何代码大改或 GPU 训练**
- **定位**: Open-Gen 大研究项目 · 子课题 1（目标产出：一篇聚焦异步物理时间策略机制与边界的完整研究论文）
- **关联文档**:
  - 总路线图：[OPEN_GEN_RESEARCH_ROADMAP.md](OPEN_GEN_RESEARCH_ROADMAP.md)
  - 可证伪假说矩阵：[EXP010_HYPOTHESIS_MATRIX.md](EXP010_HYPOTHESIS_MATRIX.md)
  - 基准与反事实/探针规格：[EXP010_BENCHMARK_SPEC.md](EXP010_BENCHMARK_SPEC.md)

---

## 1. 核心研究问题

> **When Does Physical Time Matter? Investigating Temporal Information in Asynchronous Robot Policies**

在真实机器人系统中，摄像头、本体感知、力/力矩传感器以不同速率异步采样，通信存在抖动、丢包与突发黑障，模型推理与底层执行也存在时变延迟。近年来，Generalist AI（GEN-0/1/1.5）与 Stanford（Chronos Policy, 2026）均提出将物理时间戳显式引入策略网络。

但现有研究仍有四个根本问题未被严格拆清：

1. **收益来源归因（首要核心问题）**：当原生异步带时间戳策略（如 `C` 或 Chronos Policy）优于定频离散基线时，其收益究竟来自哪一个（或哪几个）因果因子？
   - **因子 F1（数据包数量 / 高频密度）**：输入包含更多原始高频包（例如 114 tokens vs 14 tokens）及随之而来的更高单步计算量；
   - **因子 F2（最新观测包龄 / Freshness）**：最近一帧（以及各模态各自最近一帧）距离决策时刻 $t_{\text{decide}}$ 的陈旧度 $\text{age}_m = t_{\text{decide}} - t_{\text{last}, m}$；
   - **因子 F3（历史真实采样间隔）**：观测序列内部非均匀时间间距 $\Delta t_k = t_k - t_{k-1}$（决定速度、加速度与瞬态斜率估计）；
   - **因子 F4（动作执行时间信息）**：查询动作块的起始执行延迟 $d_t$ 与每步执行时刻 $t_{a,j} = t_{\text{decide}} + d_t + j\Delta t_a$。
2. **架构接口证伪**：将第三方重构 `open_gen/gen_model.py`（`Hypothesis v0`：单点 `action_hidden` + 标量 `delta` 加法嵌入 + 全维 `0.01–60 s` RoPE）与 Chronos 风格设计（动作步级 $t_{a,j}$ 联合 time-aware RoPE + 局部旋转 `0.1–2.0 s` + 训练期时间随机化）置于同一控制条件下，哪些设计差异真正影响闭环时间推理能力？
3. **时间信息利用退化的真实性检验（重审 Exp009 Q4）**：Exp009 观测到随着参数从 `2.08M` 增至 `97.3M`，`med_staleness_ms` 线性探针 $R^2$ 从 `0.635` 降至 `0.072`。这究竟是真实的大模型时间利用退化，还是由**探针高维过拟合（$d > n_{\text{train}}$ + 固定 $\alpha$）、非线性表征、训练预算不足、任务捷径、假目标构造**等混杂因素造成的假象？
4. **高频接触控制的三频率边界**：在严格区分**动作轨迹频率 $f_{\text{traj}}$、策略推理频率 $f_{\text{inf}}$、闭环反馈频率 $f_{\text{fb}}$** 并控制传感器包龄、执行延迟与计算预算的条件下，异步物理时间策略相对经典控制强基线（外环 PI、延迟补偿控制、同通道脊髓反射 PI）的真实能力边界在哪里？

---

## 2. 文献核验：重新审查 *Chronos Policy*（arXiv:2610.13929v1）

本节严格依据对论文全文（18 页，Wang, Clark, & Song, Stanford, Oct 2026）的直接核验与数值相位分析，区分论文已证实事实、理论性质与待检验假说。

### 2.1 论文核实事实（`[官方公开事实]`）

- **策略形式化（Eq. 1–6）**：$\mathbf{A}_{\mathbf{t}_a} \sim \pi_\theta(\cdot \mid \mathbf{O}_{\mathbf{t}_o}, \mathbf{t}_o, \mathbf{t}_a)$，查询时刻 $t_{a,j} = t + d_t + j\Delta t_a$；所有时间戳相对于策略请求时刻 $t$ 表达为 $\tilde{t}_i = t_i - t$，使注意力内积 $\tilde{q}_i^\top \tilde{k}_j = q_i^\top R(t_j - t_i) k_j$ 仅依赖物理时间差且对时钟原点平移不变。
- **网络与时间编码细节（Appendix A.1–A.2）**：
  - 统一主干：16 层 Diffusion Transformer，宽度 512，8 注意力头（$d_h = 64$）；图像采用预训练 SigLIP2 base（$256 \times 256 \to 768$ 维），非图像 token（本体、力/力矩、噪声动作块）做 self-attention，再对图像 patch 做 cross-attention；clean-action 预测 + $\ell_1$ 损失 + DDIM（仿真 24/8 步，真机 50/16 步）；所有任务预测 $H=16$ 步 @ 20 Hz 动作块，异步重叠执行（丢弃已过期的查询动作）。
  - **Time-aware RoPE**：仅旋转 **16 对** query-key 坐标（即每个 64 维注意力头中旋转 32 维、保留 32 维不旋转），周期在 **`0.1 s ~ 2.0 s`** 之间按对数均匀分布。
  - **Chronos-AddTime 对照**：用同一时间戳的 16 sin + 16 cos 特征经 `32 -> 512 -> 512` GELU MLP 加到各 token（动作 token 在每个去噪步均加）。
  - **训练期时间随机化（Appendix B.2）**：独立随机采样各模态观测频率（图像/位姿 12.5–33.33 Hz，Pivoting 力/力矩 1–100 Hz）与到达延迟（0–50 ms 或 0–100 ms），并对一半样本采样动作起始延迟 $d_t \in [0, 100]\text{ ms}$。
- **基准与主要实证结果（§4, Table 3–9）**：
  - 三类任务：动态任务（仿真 `Conveyor`、真机 `Dynamic Cup`）、多传感接触任务（仿真/真机 `Pivoting`——使用 **19 维自适应柔顺动作**：名义位姿 + 虚拟目标位姿 + 刚度，以及真机 `Peg Insertion`，配 32 个 6D 力/力矩样本）、以及 6 个 DexMimicGen 准静态任务。
  - 关键结果：在扰动条件下，`Chronos-RoPE` 一致优于 `DP` 与 `Chronos-AddTime`（Conveyor 扰动均值 `63.1%` vs `51.5%`；Pivoting `55.3%` vs `33.5%`）；在多传感 `Pivoting` 上，**没有时间戳的单纯时间随机化反而大幅降低性能**（扰动均值 `48.4% -> 21.6%`，名义 `61.6% -> 29.8%`），只有与显式时间戳结合才带来大幅收益（`33.3% -> 55.3%`）。
- **Chronos Policy 未覆盖的研究空白**：
  1. 未分离数据包数量、最新包龄（及各模态独立包龄）、历史采样间隔与动作执行时间四者的各自贡献（无 `D / D2 / D2_mod / E` 因果对照）；
  2. 仅在单一固定模型尺寸（16L/512W）评测，未研究模型参数缩放、等 FLOPs 算力对比、因果 SSL 预训练与内部时间表征探针；
  3. 未测试突发多传感黑障（Gilbert-Elliott burst blackout）与高频流压缩；
  4. 动作频率固定为 20 Hz，明确将变控制频率与时间缩放留作 Future Work（§5）。

### 2.2 对 `0.1–2.0 s` RoPE 与 `0.01–60 s` RoPE 的严格数学核查（纠偏说明）

此前讨论中存在两处未经证明的直觉断言（“0.1–2 s RoPE 无法区分 10 ms”与“超过 2 s 必然混叠”）。经对精确频率公式 $T_k = T_{\min}(T_{\max}/T_{\min})^{k/(P-1)}$、$\omega_k = 2\pi/T_k$ 的数值核验，**这两处直觉断言均不成立，必须修正如下**：

| 时间编码配置 | $\Delta t = 5\text{ ms}$ 最大相移 / RMS 旋转距离 | $\Delta t = 10\text{ ms}$ 最大相移 / RMS 旋转距离 | $\Delta t = 40\text{ ms}$ 最快对圈数 | $\Delta t \in [0.05, 2.0]\text{ s}$ 最大非零余弦核 | $\Delta t \in [0.5, 30.0]\text{ s}$ 最大非零余弦核 |
| --- | --- | --- | --- | --- | --- |
| **Chronos (`0.1–2.0 s`, 16 pairs, partial 32/64)** | `0.31 rad (18°)` / `0.1364` | `0.63 rad (36°)` / `0.2708` | `0.40 cyc`（单调无折返） | `0.423`（在 `0.05 s`） | `0.669`（在 `13.3 s`，**非 1.0 完全混叠**） |
| **OpenGen-v0 medium (`0.01–60 s`, 12 pairs, full)** | `3.14 rad (180°)` / `0.7199` | `6.28 rad (360°)` / `0.6944` | `4.00 cyc`（高频快速折返） | `0.715`（在 `0.09 s`） | `0.706`（在 `10.41 s`） |
| **OpenGen-v0 xl_30m/xxl (`0.01–60 s`, 32 pairs, full)** | `3.14 rad (180°)` / `0.6555` | `6.28 rad (360°)` / `0.7366` | `4.00 cyc`（高频快速折返） | `0.605`（在 `0.051 s`） | `0.561`（在 `0.86 s`） |

*注：余弦核定义为 $K(\Delta t) = \frac{1}{P}\sum_{k=0}^{P-1} \cos(\omega_k \Delta t)$，RMS 旋转距离定义为 $\sqrt{\frac{1}{P}\sum_{k=0}^{P-1} (2 - 2\cos(\omega_k \Delta t))}$。*

**严格的理论结论（不作超前预设）**：
1. **`0.1–2.0 s` RoPE 完全有能力区分 5–10 ms 时间差**：在 $10\text{ ms}$ 处最快频率对已旋转 $36^\circ$（$0.628\text{ rad}$），且在 $[0, 50\text{ ms}]$ 内保持平滑、无相位折返的单峰响应；相反，`OpenGen-v0` 的 `0.01–60 s` 在 $10\text{ ms}$ 即已旋转整整 1 圈（$2\pi$），在 $5\text{ ms}$ 与 $10\text{ ms}$ 之间 RMS 旋转距离反而出现局部非单调（`0.7199 -> 0.6944` at `medium`），在 $40\text{ ms}$ 已折返 4 圈、在 $240\text{ ms}$ 已折返 24 圈。
2. **超过 $2.0\text{ s}$ 并非精确周期混叠（exact aliasing）**：由于对数等距周期比值为无理数，16 个旋转平面在 16 维环面上的轨迹为准周期轨道，在 $[0.5, 30]\text{ s}$ 内最大核相似度为 `0.669` 而非 `1.0`。超过 $T_{\max} = 2.0\text{ s}$ 时真正发生变化的是**所有频率对均完成至少 1 次完整周期，不再存在单调编码粗粒度相对距离的低频基底，从而可能产生更高旁瓣与优化/外推难度变化**。
3. **因此，多尺度或更宽频段 RoPE（以及局部旋转 vs 全维旋转）是否优于 Chronos `0.1–2.0 s`，绝不可事先假定，必须通过理论核/Fisher 信息分析与受控实验（见假说 H4）进行证伪检验。**

---

## 3. 仓库与 Exp009 深度代码审计（必须优先修复的问题）

在对 `open_gen/gen_model.py`、`exp008/`、`exp009/` 及根目录 `README.md` 完成逐文件源码核查后，共定位出 **6 类实质性缺陷**。这些发现不修改历史归档，而是作为 **Exp010 Stage 0 必须先修好的前置门禁**：

### 3.1 `probe_timescales.py` 的反事实定义与探针统计混杂（直接影响 Exp009 Q4 结论）

| 审计编号 | 代码位置 | 实际行为（经源码核实） | 科学后果 |
| --- | --- | --- | --- |
| **A1** | `exp009/scripts/probe_timescales.py:298-306` | `timestamp_erased_uniform_D` 使用 `linspace(ts[valid].min(), ts[valid].max(), n_v)`，**同时锁定了最早与最新观测时间戳两端**。 | 与 Exp008 `D`（在 `[t_cutoff, t_anchor]` 均匀铺开、同时抹除间隔与最新包龄，见 `exp008/timing_3d.py:341-347`）**不一致**；它实际上比 `D2` 更严格，并未破坏最新包龄，导致反事实增幅被低估且归因错位。 |
| **A2** | `exp009/scripts/probe_timescales.py:307-316` | `timestamp_scrambled_dt` 打乱 `dts` 后从 `t_sub[0]` 累加，因总和守恒故 `new_t[-1] == t_sub[-1]`。 | 同样保留了两端点与最新观测包龄，仅扰动内部间隔。 |
| **A3** | `exp009/scripts/probe_timescales.py:328` | 反事实前向推理硬编码 `delta_s=0.04`，且未修改 `query_times`、`frame_timestamps`，也未按模态（force/proprio/pos）分别干预最新包龄。 | 无法测试动作执行时间 $t_a$ / $d_t$ 敏感度，也无法分离各模态包龄效应。 |
| **A4** | `exp009/scripts/probe_timescales.py:150-178` | `_extract_timescale_targets` 从**模型输入 `cache.times_s`**（而非原始真实物理包时刻）计算 `med_staleness_ms`。 | 在 `D` 组（擦除时间戳）上，`med_staleness_ms` 退化为序列末尾 token 位置的确定性函数，导致 `D` 的线性 $R^2$（`0.837 / 0.685 / 0.817 / 0.601`）全面高于 `C`（`0.635 / 0.532 / 0.158 / 0.072`）——**直接证明跨表征直接比较该探针目标无效**！ |
| **A5** | `exp009/scripts/probe_timescales.py:117-145, 253` | 固定 `n_samples <= 512`（每折训练集约 410 条）、固定正则 `alpha=10.0`，跨 `d_model = 96, 256, 384, 576` 直接拟合 5 折线性 Ridge，且只跑单种子 `s501`、按顺序切折未做显式按 episode 分组。 | 到 `32.7M (d=384)` 接近插值阈值，到 `97.3M (d=576 > 410)` 进入欠定高维区，导致 `xxl_100m` 出现严重负 $R^2$（`fast_abs_dF_dt = -0.323` on `C`、`-0.911` on `D L0`）。**Exp009 Q4 的线性 $R^2$ 下降存在极强的高维探针过拟合混杂！** |

### 3.2 Exp009 评测范围、场景覆盖、动作维度与封存评测问题（Requirement 6）

| 审计编号 | 代码/文档位置 | 核实问题 | Exp010 修复要求 |
| --- | --- | --- | --- |
| **B1 评测范围与文档脱节** | `README.md`；`exp009/scripts/exp009_arch_scaling_and_dynamics.py` | 根目录 `README.md` 仍停留在 Exp007 快照且远端默认分支 `main` 为未改动的上游 `394e12e`；Exp009 用 `4000 S1 + 2000 S2` 混合训练，但闭环只测 S1、完全不测 S2，视觉通路为 8×8 占位。 | 严格界定评测覆盖面；Exp010 闭环覆盖解析孪生、3D 动态、3D 接触 S1-v2 与 S2-v2；后续按分支整理公开说明。 |
| **B2 封存离线截断与通道覆写** | `exp009/README.md §04`；`exp009/scripts/exp009_arch_scaling_and_dynamics.py:293,302`；`exp009/scripts/eval_sealed_512.py:435-450` | ① `_eval_action_val` 将评估上限截断为 `min(256, cache.n)` 且从索引 `0` 开始；`eval_sealed_512.py` 按 S1 在前、S2 在后每场景抽 4 窗口，且 `dataset_scale_builder.py` 先生成 96 个 `nominal_async` 场景，导致**原离线总分实际仅覆盖前 64 个常规 S1 场景（256 窗口）**，不可外推至全部 512 场景；② `build_paired_pools` 又用默认 `40ms/35ms/35%` 覆写了各分层原生 `t_arrive_ns`，且 `_eval_action_val` 硬编码 `delta_s=0.04`；③ 另有 `97.3M` 单样本中位延迟 `53.42 ms` 超出 20 Hz 周期（`50 ms`），Drive 备份中仅 `18/172` 个权重文件名与 172 行评测直接匹配。 | ① 移除 `min(256, cache.n)` 截断，增加 `257` 与 `2,048` 窗口覆盖率单测，强制输出唯一场景 ID 数、每层窗口数与排除原因；② 封存加载器严格只读 `.npz` 原生 `t_arrive_ns` 与真实 `delay_s`；③ 已开封旧数据上的修正复算标为“更正分析”，新假说另建独立封存集 `exp010_sealed_v2`；④ 重评前先核对实验室原始检查点清单与 SHA-256。 |
| **B3 封存闭环场景覆盖不足** | `exp009/scripts/eval_sealed_512.py:452-454`；`sealed_512_confirmation.json:6` | 所谓“Sealed-512 闭环”实际只现场采样了 **`n_cl_scenes = 12`** 个 Exp008 默认固定刚度（`900 N/m`）的 S1 场景，**未加载封存 512 manifest 中的真实变刚度（`450–1800 N/m`）、多脉冲与 S2 场景**；且 `cl_tier="tiered"` 在次要条件只跑 3 种子。 | 新封存测试集 `exp010_sealed_v2` 的闭环评测必须直接按封存 manifest 里的全部场景参数（含变刚度、多脉冲、S2）运行，每分层 $\ge 32$ 闭环场景且全种子一致评测。 |
| **B4 S1 专家漏记高频内环 & 单标量评测** | `exp008/mujoco_envs.py:505-532`；`exp009/scripts/dataset_scale_builder.py:380-397`；`exp008/mujoco_3d_closed_loop.py:379-383`；`exp009_arch_scaling_and_dynamics.py:305` | ① S1 专家在 20 Hz 动作间隙偷偷执行 4 次未写入 `ac_cmd` 的 100 Hz 内环 P 调节，导致 20 Hz 训练标签系统性偏小；② 闭环只取模型输出 chunk 的单标量 `pred[:, 0, 0, 2]`（`dz`），丢弃其余 4 步 chunk、写死切向进度 `ds`；③ 离线误差 `_eval_action_val` 同样只评第 2 维，忽略 S2 的 `dx/dy/gripper` 且混用 S1/S2 不同量纲归一化。 | 取消未记录内环（或显式记录完整高频轨迹）；闭环执行完整异步多步动作块并控制全部有效动作维度；离线误差分任务、分维度与全向量报告。 |
| **B5 Q5 反射融合通道不对称** | `exp009/scripts/exp009_reflex_fusion.py:140-146, 265-296` | `F1/F2/F3` 在 100 Hz 快环接入了 10 ms 陈旧度本地力觉并直接以比例控制公式做监督，与 240 ms 外环 `PI_20hz` 比较存在信息通道不对称；且 `xl_30m d240` 上无条件 `F1 (2.994 N)` 略优于 `F3 (3.066 N)`，同通道 `PI_spinal_10ms (1.617 N)` 仍大幅领先。 | 严格实行**三频率分离**与**同通道对照**：含 10 ms 本地力觉的方案只能与同通道 `PI_spinal_10ms` 及 `F1` 比较，禁止拿跨通道差异宣称击败外环 PI。 |

---

## 4. 最小可替换组件设计（不提前建设大平台）

Exp010 严守“最小必要模块化”原则，**不重构整个 Open-Gen 平台，不提前接入 30 s KV cache、跨夹爪适配器、Physical Prompting 或 RL**。仅在未来 `exp010/` 目录下定义 **4 个轻量级协议接口**：

```text
exp010/ (下一实现阶段创建，本阶段仅冻结设计)
├── contracts.py             # 统一四时钟 int64 ns Batch (t_sample, t_arrive, t_decide, t_action)
├── encoders/                # 【可替换接口 1】TimeEncoder
│   ├── index_pos            #   纯序列位置编码（时间戳盲基线）
│   ├── add_time_fourier     #   Chronos-AddTime（Fourier + MLP 加法时间嵌入）
│   ├── rope_opengen_v0      #   0.01-60s 全维旋转（复现 gen_model.py 设定）
│   ├── rope_chronos         #   0.1-2.0s 16-pair 局部旋转（复现 Chronos Policy）
│   └── rope_band_ablation   #   受控频段与局部/全维比例消融（仅用于 H4 检验）
├── formatters/              # 【可替换接口 2】ObsStreamFormatter（严格因果、共享物理时长）
│   └── A / B / C / D / D2 / D2_mod / E
├── policies/                # 【可替换接口 3】PolicyBackbone（共享相同参数预算档位）
│   ├── opengen_v0_wrapper   #   零改动封装原 open_gen/gen_model.py（Hypothesis v0）
│   ├── chronos_joint_dit    #   动作步级 t_{a,j} 联合 RoPE DiT（Flow/Diffusion 可选）
│   └── decoupled_ablation   #   用于隔离“单点查询瓶颈”与“标量 delta 嵌入”的中间对照
└── eval/                    # 【可替换接口 4】Benchmark + Counterfactual + Multi-Probe 套件
    ├── twins_analytic.py    #   时间必要配对基准（Tier 1 解析动力学）
    ├── twins_mujoco.py      #   时间必要配对基准（Tier 2 3D Panda MuJoCo）
    ├── contact_3d_v2.py     #   修复版 S1-v2 / S2-v2 + 三频率与经典控制基线
    ├── counterfactuals.py   #   正交反事实套件 CF-0..CF-5 + 自动化正确性门禁
    └── probes_v2.py         #   分组 K 折 + 嵌套 CV Ridge + PCA 等维 + 非线性 MLP 探针
```

**关键控制约定**：
- `opengen_v0_wrapper` 与 `chronos_joint_dit` 在 `2.08M`、`32.7M`、`97.3M` 三档下严格对齐总参数量（偏差 `< 3%`），共享完全相同的训练数据流、时间随机化、优化器、学习率调度和闭环执行器，从而使两者差异可精确归因到架构组件而非工程实现差异。

---

## 5. 模型规模分工、双算力对照与分阶段停止条件

### 5.1 三档规模与算力口径

| 规模档位 | 近似参数量 | 主干宽度参考 | 在 Exp010 中的明确角色 | 种子与统计口径 |
| --- | ---: | ---: | --- | --- |
| **`2M` (`medium`)** | `~2.08M` | `d=96` | **快速验证与排错**：单元测试、反事实门禁校验、Tier 1 解析动力学孪生基准全量快速扫参、探针维度敏感性验证 | `n = 5` 配对种子 |
| **`32.7M` (`xl_30m`)** | `~32.7M` | `d=384` | **实验主力**：承载所有核心假说（H1–H7）的主对比、Tier 2 3D MuJoCo 孪生与高频接触基准、Q4 竞争解释拆解、等步数 + 等 FLOPs 双对照 | `n = 5` 配对种子（95% $t$-CI + Holm 校正） |
| **`97.3M` (`xxl_100m`)** | `~97.3M` | `d=576` | **关键结论确认（条件触发）**：仅在 `32.7M` 通过所有前置门禁且确立充分收敛优化配方（`bs >= 64`、warmup + cosine、收敛步数由开发集早停核定）后，用于确认关键结论与 Q4 随规模演变规律 | `n = 3` 配对种子（必要时扩至 5） |

**强制双算力对照**：
- **等训练步数（Iso-Step）**：相同优化步数、相同 batch 大小、相同样本顺序（隔离表示本身在单位梯度步上的学习效率）；
- **等计算量（Iso-FLOPs）**：精确计算并对齐各表征（如 14-token `B`/`E` vs 114-token `C`/`D`）的前向+反向总 FLOPs（按精确实测 MACs 比调整步数或批大小，而非 Exp009 的任意 `3×` 近似），同时单列 `bs=1` 推理延迟 `p50/p95`（ms）与总墙钟耗时。

### 5.2 五阶段执行路线与明确停止条件（Stage Gates）

| 阶段 | 目标与交付物 | 预计主力规模 | 通过门禁（Proceed） | 停止 / 转向条件（Stop / Pivot） |
| --- | --- | --- | --- | --- |
| **Stage 0 · 审计修复与门禁验证** | 修复 B1–B5 与 A1–A5 全部代码缺陷；实现 `CF-0..CF-5` 与 `probes_v2` 单元测试；验证修复版 S1-v2 专家无未记录内环且在 dev-50 上 $\ge 45/50$ 可解 | CPU + `2M` 冒烟 | 所有单测、因果不变量（`0.0` 差值）、时钟平移不变性（`<1e-5`）、反事实端点/模态断言 100% 通过 | 任一因果/反事实/物理一致性断言失败，**立即停止**，不进入任何训练阶段 |
| **Stage 1 · 解析动力学时间必要孪生基准（Tier 1）** | 在 `T1`（间隔必要）、`T2a/T2b`（包龄/跨模态偏移必要）、`T3`（动作执行时间必要）解析基准上评测 `IndexPos / AddTime / OpenGen-v0 / Chronos-RoPE` 与 `CF-0..CF-5` | `2M` 快速扫参 + `32.7M` 主对照 | ① 时间戳盲基线误差吻合理论 Bayes 下界；② 至少一种物理时间架构显著突破该下界（误差降 $\ge 50\%$）；③ 明确拆出 F1–F4 各自贡献 | 若连零噪声解析孪生任务上物理时间模型都无法稳定突破时间戳盲下界，**停止向 3D 扩展**，直接排查时间编码、梯度流与优化配方 bug |
| **Stage 2 · Q4 竞争解释裁决（探针与训练动力学）** | 在 `2M` 与 `32.7M`（先于 97.3M）上同步运行：`probes_v2`（真物理目标 + 分组 CV + 嵌套 $\alpha$ 网格 + PCA 等维 + 非线性 MLP）× 不同训练步数（短预算 vs 收敛）× 任务类型（S1-v2 vs 时间必要任务 `T1–T3`） | `2M` + `32.7M` | 明确区分 Q4 现象究竟由“探针高维过拟合 / 非线性表征 / 欠训练 / S1 捷径”还是“真实规模时间利用退化”主导 | 若修正探针与收敛预算后退化完全消失，则正式**证伪“大模型固有时间坍缩”假说**，将其作为方法学警示结论记录，不再开发多余的反坍缩辅助头；仅当真实退化在控住全部混杂后依然存在，才进入干预验证 |
| **Stage 3 · 3D MuJoCo 孪生与高频接触主实验** | 在 `T1–T3 (3D MuJoCo)` 与 `T4 (S1-v2 + S2-v2)` 上以 `32.7M` 跑满 `n=5` 配对种子，完成 `H1–H4, H6, H7` 的等步数 + 等 FLOPs 双对照，并与严格同通道经典控制（`PI_outer`、`DelayComp_PI`、`PI_spinal`）对比 | **`32.7M` 主力** | 完成全部主假说裁决（无论正负均记录）；筛选出 1–2 个在 `32.7M` 上机制清晰的优胜/对照方案进入最终确认 | 若 `E` 在等 FLOPs 下无优势且退化超出阈值，停止 `E` 路线；若纯 20 Hz 外环在修复专家标签与动作块后仍无法在任意非线性/大延迟子集超越 `DelayComp_PI`，诚实界定其边界，转而以双时间尺度同通道协同作为高频接触结论 |
| **Stage 4 · 97.3M 确认与单次开封封存评测** | 锁定全部代码、超参与检查点；仅对 Stage 3 选定的关键对比在 `97.3M`（`n=3`）执行充分收敛确认，并**一次性开封** `exp010_sealed_v2`（全分层离线全维 + 全分层真场景 3D 闭环含 S2） | **`97.3M` 确认** | `exp010_sealed_v2` SHA-256 核验通过、单次开封完成、全部统计表与负结果归档 | 若预跑 200 步吞吐/显存/梯度检查显示 `97.3M` 在单卡预算内无法达到 Stage 2 确认的收敛步数，**立即停止 `97.3M` 欠训练运行**（绝不重复 Exp009 的高方差欠训练数据点），改用 `32.7M` 完成全部确认并清晰声明规模边界 |
