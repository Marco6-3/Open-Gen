# OpenGen-Lab 研究交接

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
