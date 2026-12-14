# Open-Gen 长期研究交接总报告 (`MASTER_HANDOVER.md`)

**交接日期**：2026-12-13（UTC 2026-12-14）  
**研究任务书**：[GEN-Research-Mission.md](GEN-Research-Mission.md)（v1.0）  
**基线代码仓库**：`.`（上游基线 [open_gen/gen_model.py](../open_gen/gen_model.py) 未做任何修改，`git diff open_gen/` 为空）  
**运行环境**：云端 VM `2x Intel Xeon CPU @ 2.30 GHz`，`7.8 GiB RAM`，`0 GPU`（无 CUDA）。关于个人 Google Colab GPU 账号问题：当前云端远程浏览预览不支持交互式 Google 2FA/SSO 登录且未接入 Colab OAuth 插件，因此所有受控基准 `exp_001`–`exp_006` 均已在持久化云端 VM 上使用真实 [`GenModel`](../open_gen/gen_model.py#L2700-L2800) 小配置完成训练与评测；同时已交付 [colab_gpu_scaleup.py](../scripts/colab_gpu_scaleup.py) 供您在 Colab GPU（T4 / L4 / A100）一键放大至 `og_0p3b` / `og_1b` / `og_7b`。

---

## 一、核心工程校验与独立复现入口

| 检查项 | 命令 | 最新结果 |
|---|---|---|
| 上游核心只读保护 | `git diff open_gen/` | 空输出（`open_gen/` 零改动） |
| 上游自检 (`og-debug`) | `python3 -m open_gen.gen_model` | `total=3,360,840`，`tensors receiving gradient: 148`，`all checks passed.` |
| 全量自动化测试 | `PYTHONPATH=. pytest -v` | **15 passed in 6.88s**（0 失败，0 跳过） |
| 密封 `holdout` 盲测 | `exp_006 --stage eval` | **严格仅运行 1 次**，无超参重调或二次泄露 |
| 全流程分段复现脚本 | `bash scripts/reproduce_all.sh` | [reproduce_all.sh](../scripts/reproduce_all.sh)（每段均控制在 `<410s`） |

核心共享封装与关键工程发现：
- **阻止 SwiGLU 非注意力记忆捷径**：在 [gen_core.py](../opengen_lab/gen_core.py) 中，[`LinearDriftFlowExpert`](../opengen_lab/gen_core.py) 将条件分支上的 `c_geom[:, -32:-16]` 置零，阻断 SwiGLU 仅凭当前帧图像 `[0..15]` 通道记忆答案而不经视觉-示范注意力链路的旁路，同时保留线性 `mean_proj(cond)` 对齐信号。
- **通道增强对称性约束**：PickPlace2D 与 Task 03 中随机全通道置换 $S_6$ 会破坏物体坐标对齐语义；移除错误置换并将中心对称反射 $(\mathbb{Z}_2)^6$ 与 `render_topdown_rgb_8x8` 同步后，PickPlace2D 成功率由失败区恢复至 `1.000`，Task 03 连续经历表现显著提升。
- **任务 04 谐波进度非遮罩通道**：在 [task04_contact.py](../opengen_lab/task04_contact.py) 中，将 $\cos(\pi s)$ 与 $\sin(\pi s)$ 置于未遮罩通道 `[20, 21]`，同时消除采样 `dx` 下偏，保留纯正的力-位映射解耦验证。

---

## 二、验收总表（对应任务书第 一 节六大能力）

> **口径声明**：本地所有基准均处于 **OpenGen-Lab 2D 仿真与合成多任务环境**（非 3D MuJoCo/真机硬件），不与 Generalist GEN-1.5 / GEN-1.6 / BPP / CTP 官方硬件数字做跨平台等价比较。正面成果与负面/边界失败如实并列。

| 能力维度 | 评测允许资源 | 关键实测证据（含正/反例） | 实验索引与状态 |
|---|---|---|---|
| **1. 单次示范** | 1 条含观测与动作示范 + 实时输入，**权重冻结** | Task 01 Dev：`match_touched_object=1.000`；`lightweight_demo=0.9854±0.0326`；`opengen_small=0.6927±0.2642`（2/5 种子 `0.9635–1.0`，揭示诱导头鞍点分化）；统一冻结模型在 **密封 Holdout 盲测** 达 **`0.9805`**（同布局 `0.9688`，换布局 `0.9922`），无示范消融维持机会水平 `0.500`。 | `exp_001`, `exp_002`, `exp_006`（通过） |
| **2. 未见技能与组合** | 预先留出整类实例/组合/任务族 | **Draw2D-Rotated**（`opengen_full_demo`, n=48）：`path_rmse=0.0266±0.0069 m`，`stroke_order_acc=1.000`，`completion=0.9653±0.0602`，正反笔顺配对全对率 `1.000`（终态图基线与无示范基线均 `0.000`）；**PickPlace2D 未见组合**：`1.000±0.000`（无示范 `0.0278`）；**边界负例**：整族留出 `ObstacleDetourPush` 路线方向 `0.3055`，完整非抓握推块 `0.000`；**多任务干涉**：统一模型在 Draw2D 完成率降至 `0.125`（专才 `0.875`）。 | `exp_003`, `exp_006`（含边界限制） |
| **3. 组合与记忆** | 两段独立示范 + 0/5/18/32s 干扰片段 | **双提示串联（n=24）**：Stage1 `1.000`，缺省衔接恢复 `1.000`，全两步串联 `1.000`；**PagedKVCache 抗干扰**：`0s` `0.875 vs 0.7917`，`5s` `0.7083 vs 0.5417`，`18s` `0.4583 vs 0.4583`，`32s` `0.625 vs 0.5417`（锁定缓存总体占优但在 18s+ 出现明显退化）。 | `exp_006`（正面+边界） |
| **4. 少量微调** | 复制同一冻结检查点，允许梯度更新 | 未见夹爪 `unseen_skewed_32deg_soft` 与 `unseen_extreme_inv_rot65deg` 各使用 `8` 条示范（6.4s 数据）：`0/1/5/10` 步微调耗时 `0 / 87–106ms / 421–424ms / 825–849ms`，参数 L2 相对变化 `0% → 1.3% → 2.8% → 4.2–4.4%`，但 **任务成功率均为 `0.000`**（2M CPU 模型与 10 步预算不足以跨越 32°/65° 几何与柔性偏移）。 | `exp_006`（真实负例） |
| **5. 稳定性和效率** | 固定成功定义、闭环延迟扫描、实测计时 | **VM 2-CPU 实测延时**：Trunk+Flow `p50=18.275 ms`（最高 `54.7 Hz`），ReflexHead `p50=0.345 ms`（最高 `2898.4 Hz`），端到端 `p50=18.611 ms` / `p95=21.002 ms`，动作步间 `25.0 ms`（10 Hz trunk × chunk 4）；**延迟扫描**：chunking 在 `0/40 ms` 达 `1.0/1.0`，`latency_masked/full` 在 `0/40 ms` 为 `0.5/0.4`，**全部策略在 `>=80 ms` 降至 `0.0`**。 | `exp_006`（精确计时+延迟边界） |
| **6. 跨夹爪或工具** | 明示是否用 hand card、标定或再训练 | `unseen_skewed_32deg_soft` 与 `unseen_extreme_inv_rot65deg` 在无标定、零样本 `EmbodimentSpec` hand card、以及 `1/5/10` 步适配器微调下均录得 **`0.000`** 成功率，证实剧烈夹爪几何突变需更大规模跨构型预训练或物理标定。 | `exp_006`（真实负例） |

---

## 三、分实验六要素交付摘要（任务书第 五 节）

### Experiment 001：OPTIC 因果网格与四类手写基线
- **产物路径**：[audit_and_scores.json](exp_001_task01_optic_grid/audit_and_scores.json)、[task01](../opengen_lab/task01)
1. **上轮判断**：两物体选择若存在位置与物体身份共线，模型会通过“抄方向”拿到高分，需要 8 格穷举反事实并先用确定性策略校验判分器。
2. **本轮变更**：构建不相交物体对划分（`train=10` 对 / `320` 例，`dev=6` 对 / `192` 例，`holdout=8` 对 / `256` 例，共 `768` 例），锁定坐标、打乱验证、近重复距离检查（`min_kinematic_sep_cross_split_m=0.022154 m`）与零参数手写策略（`seed=20261213`，CPU `6.43s`，总耗时 `10.51s`）。
3. **结果（Dev, n=192）**：`always_left=0.5`（4/8），`copy_demo_direction` 同布局 `1.0` / 换布局 `0.0` / 总 `0.5`（最小反例 `dev:DV_O01_O05:b00:TA_DAB_CBA`），`reverse_demo_direction` 同布局 `0.0` / 换布局 `1.0` / 总 `0.5`（最小反例 `dev:DV_O01_O05:b00:TA_DAB_CAB`），`match_touched_object=1.0`（同/换布局均 `96/96`，新组合 `1.0`，新物体 `1.0`，双向反事实配对全对率 `1.0`）。无示范 oracle=`0.5`，仅示范 oracle=`0.5`。
4. **结论边界**：所有泄漏与背景扰动测试通过，证明评测器无位置捷径或索引泄漏；仅在 2D 符号状态层面成立，且仅作 Task 01 基准校验。
5. **复现**：`PYTHONPATH=. python3 -m opengen_lab.task01 --out-dir experiments/exp_001_task01_optic_grid`；单测记录见 [unittest_run.log](exp_001_task01_optic_grid/unittest_run.log)。
6. **下一单**：固定同一批 8 格平衡/混淆样本，训练无示范 MLP、轻量示范网络与 `opengen_small`，对比其能否脱离“抄方向”。

### Experiment 002：神经策略与 Open-Gen 机制定位
- **产物路径**：[exp002_summary.json](exp_002_task01_neural_vs_opengen/exp002_summary.json)、[task01_neural.py](../opengen_lab/task01_neural.py)
1. **上轮判断**：初期若直接将两物体和末端打包进单 Token，三阶奇偶项一/二阶相关为零，且深层 zero-init flow head 梯度衰减会令 `opengen_small` 卡在 `0.5`；预期改用空间实体 Patch Token 与 `LinearDriftFlowExpert` 可打通信号。
2. **本轮变更**：5 个独立种子 `[101..105]`，在 `balanced(1600)` 与 `confounded(800)` 数据上训练 `no_demo_mlp (8,450)`、`lightweight_demo (12,578)` 与 `opengen_small (835,544)`，并附加目标特征直喂诊断 Oracle（总耗时 `447.18s`）。
3. **结果**：
   - `oracle_target_feature_executor`: `0.9271`（证实执行器无故障）。
   - `no_demo_mlp`: `0.5000±0.0000`；`lightweight_confounded`: 同 `1.0` / 换 `0.0` / 总 `0.5`；`opengen_small_confounded`: 同 `1.0` / 换 `0.0` / 总 `0.5`。
   - `lightweight_balanced`: `0.9854±0.0326`（`[1.0, 1.0, 1.0, 1.0, 0.9271]`），`novel_combination=1.0`，`novel_objects=0.9708±0.0652`。
   - `opengen_small_balanced`: `0.6927±0.2642`（per-seed `[0.5, 0.5, 0.9635, 1.0, 0.5]`），其中 2/5 种子收敛至 `~1.0` 而 3/5 种子留在 `0.5` 诱导头鞍点。
4. **结论边界**：验证了混淆数据必然诱导方向捷径；遵循任务书第 三 节，简单的 12.6k 轻量策略在本关已足够可靠，仅在进入复杂连续轨迹与高维特征时启用 Open-Gen 大结构（并在 Task 03 证明规模放大至 `opengen_large` 可彻底消除种子分化）。
5. **复现**：`PYTHONPATH=. python3 -u -m opengen_lab.task01_neural --out-dir experiments/exp_002_task01_neural_vs_opengen`
6. **下一单**：审计 BPP 代码许可与资源约束，进入未见连续曲线 `Draw2D-Rotated`、逆笔顺反事实与 `PickPlace2D` 组合泛化。

### Experiment 003：未见轨迹、逆笔顺诊断与 BPP 对比审计
- **产物路径**：[exp003_summary.json](exp_003_task02_unseen_trajectories/exp003_summary.json)、[bpp_audit_and_differences.json](exp_003_task02_unseen_trajectories/bpp_audit_and_differences.json)、[task02_trajectories.py](../opengen_lab/task02_trajectories.py)
1. **上轮判断**：若视觉分支仅靠末尾帧匹配或 SwiGLU 跳过示范记忆路径，策略会在“同终态、相反笔顺”诊断题中退化到 `0.5` 或 `0.0`；预期 `c_geom[:, -32:-16] = 0.0` 遮罩视觉短路可恢复真时序条件化。
2. **本轮变更**：
   - 审计 `real-stanford/behavior_prompting`（commit `58125e6`，MIT）：训练需 `46 GB VRAM`（Diffusion-UNet）或 `24 GB VRAM`（goal-image/ICRT）+ MuJoCo/robosuite/LIBERO，明确单列与本地 0-GPU 环境的差异边界。
   - 3 个种子 `[201, 202, 203]`，覆盖 `Draw2D-Rotated`（n=48/seed）、`PickPlace2D`（12 见 / 4 未见组合）、`ObstacleDetourPush`（零训练整族留出）与 Task 01 回归（最终 stage 耗时 `299.48s`）。
3. **结果**：
   - `Draw2D-Rotated`：`raw_world_replay` RMSE=`0.29718m` / 完成=`0.0`；`goal_image_only_policy` RMSE=`0.1221±0.0005m` / order=`0.0903` / 完成=`0.0`；`no_demo_policy` RMSE=`0.1219m` / order=`0.0556` / 完成=`0.0`；**`opengen_full_demo`** **`path_rmse=0.0266±0.0069 m`**（`[0.0344, 0.0243, 0.0211]`），**`chamfer=0.0232±0.0056 m`**，**`stroke_order_acc=1.000±0.000`**，**`completion=0.9653±0.0602`**（`[0.8958, 1.0, 1.0]`），正反笔顺配对全对率 **`1.000±0.000`**。几何对齐开环参考：`0.02125 m` / `1.000`。
   - `PickPlace2D`：见组合 **`1.000±0.000`**，未见组合 **`1.000±0.000`**，无示范消融 **`0.0278±0.0481`**。
   - 边界负例 `ObstacleDetourPush`：绕行侧选择 `0.3055±0.0867`，完整非抓握推块 **`0.000±0.000`**。
   - Task 01 回归：`1.000±0.000`（`[1.0, 1.0, 1.0]`）。
4. **结论边界**：Open-Gen 在未见旋转曲线与相反笔顺、未见抓放组合上显著优于仅末帧/无示范对比，但对零训练非抓握推动整任务族无法零样本成功。本地 2D 结果不冒充 BPP 3D MuJoCo 结果。
5. **复现**：分种子命令 `--train-seeds 201`、`--train-seeds 202`、`--train-seeds 203 --resume`（见 [reproduce_all.sh](../scripts/reproduce_all.sh)）。
6. **下一单**：检验无显式配对的自然连续流窗口（A/B/C/D）、任务多样性与模型参数规模对单次示范涌现的因果贡献。

### Experiment 004：连续训练经历（A/B/C/D）、多样性、规模与第二架构复核
- **产物路径**：[exp004_summary.json](exp_004_task03_training_experiences/exp004_summary.json)、[task03_experiences.py](../opengen_lab/task03_experiences.py)
1. **上轮判断**：若单次示范能力主要依赖人工跨回合配对，则连续无标签窗口 `B` 应失败；而若由窗口早期同任务关联驱动，则 `B > C`（断掉早期相关）且 `D`（同任务历史拼接尽管存在边界跳变）也应高于 `C`。
2. **本轮变更**：
   - 生成连续 8 盘传送带流并切片 4 盘窗口（`1,408` 窗口/组，断点索引 `2`，共享近端臂状态 `recent_ee_norm=0.0519`，边界跳变 `B=1.0121`, `C=1.4521`, `D=1.3211`），3 种子 `[301..303]`。
   - 运行 A/B/C/D、固定 `1,200` 窗口预算多样性对照（`4x300`, `16x75`, `48x25`，关闭增强）、B 组参数缩放（Tiny `747,624` / Small `1,165,736` / Large `3,469,224`）及第二架构 `CausalSensorimotorGRU`（`132,232` 参数），6 个子阶段总计 `1702.00s`。
3. **结果**：
   - **A/B/C/D 8 格总准确率**：`A_explicit_paired=0.8203±0.2653`（ContigClock `0.7318`），**`B_continuous_window=0.8307±0.2865`**（`[0.9922, 1.0, 0.5]`，双向切换 `0.6667`），`C_broken_early_corr=0.6667±0.2887`（切换 `0.3333`），**`D_spliced_same_task=0.9896±0.0090`**（`[1.0, 0.9844, 0.9844]`，切换 `0.9792`）。各组无示范基线均严格为 `0.500`。`D` 跳变更大（`1.3211 > B 1.0121`）却高达 `0.9896`，排除了“仅因拼接突变导致 C 下降”的解释。
   - **多样性对照（~1.17M 规模）**：`low_4x300=0.8854±0.0393` < **`mid_16x75=0.9323±0.0316`**（切换 `0.8646`） > `high_48x25=0.8281±0.2384`（样本不足导致小模型高方差）。
   - **规模缩放效应（在艰难 `48x25` Group B 上）**：`Tiny=0.4870±0.0119`（跨族未见弧 `0.6736`） → `Small=0.8333±0.2887`（弧 `0.8542`） → **`Large (3.47M)=1.0000±0.0000`**（切换 **`1.000`**, 跨族未见弧 **`1.000±0.000`**）。
   - **第二架构 `CausalSensorimotorGRU`**：`Group B=0.6771±0.2797`（弧 `0.8264`） vs `Group C=0.4948±0.0090`（弧 `0.8194`），独立架构复现 B > C。
4. **结论边界**：数据源为“受控仿真多盘连续传送带流”，非真实可穿戴人类视频；结论严谨限于该受控流分布，说明无需显式任务标签的自然连续经历配合足够模型容量（3.47M）可稳定涌现单次示范能力。
5. **复现**：`task03_experiences --stage {abcd_ab,abcd_cd,diversity,scale_ts,scale_large,scale_gru}`
6. **下一单**：在准静态线性接触软垫任务中解耦“法向力变化率曲线”与“示范压入位移”，评估接触力迁移与强扰动恢复。

### Experiment 005：接触力-位解耦、CTP 对照与凹槽强扰动恢复
- **产物路径**：[exp005_summary.json](exp_005_task04_contact_force/exp005_summary.json)、[task04_contact.py](../opengen_lab/task04_contact.py)
1. **上轮判断**：初版若目标进度特征放在被掩码通道、或采样存在向下位移偏差，策略会坍塌到零成功或死记位移。预期将 $\cos(\pi s)/\sin(\pi s)$ 放入未遮罩通道 `[20, 21]` 并平衡 A/B 均值，能学出沿路径对齐的闭环力追踪。
2. **本轮变更**：
   - 验证 `demo_a_path_mean_n == demo_b_path_mean_n == 6.197802 N`（A 先轻后重，B 先重后轻，路径均值完全相等）。
   - 3 种子 `[401, 402, 403]`，3 个分阶段总计 `1135.74s`，对比 `motion_replay`、`classical_progress_pi_controller`、`oracle_true_stiffness_diagnostic` 与两个消融（`demo_motion_only_policy`、`no_online_contact_policy`）及完整版 `opengen_contact_policy`。
3. **结果（`Succ` / `F_RMSE` / `PeakViol`）**：
   - **`iso_displacement_diagnostic`（示范压入位移完全相同、力曲线不同）**：`motion_replay=0.000`，`demo_motion_only=0.167±0.289 (2.43N)`，`no_online=0.333±0.289 (2.43N)`，**`opengen_contact_policy=1.000±0.000`（`0.7668N`, `PeakViol=0.000`）** —— 明确排除位移泄漏捷径。
   - **`cond1_swap_demo_A_and_B`**：`motion_replay=0.000 (2.57N)`，`classical_pi=1.000 (0.82N)`，`opengen=0.8333±0.2887 (0.6475N, PV=0.0)`。
   - **`cond2_stiffness_transfer`**：`motion_replay=0.250 (4.85N, PV=0.500)`，`classical_pi=0.375 (1.6544N)`，**`opengen=0.5625±0.1624`（`1.1371N`, `PV=0.000`）**（优于经典 PI 及两消融）。
   - **`cond3_speed_and_local_pause`**：`motion_replay=0.000 (5.52N, PV=1.0)`，`demo_motion_only=0.500`，`no_online=0.222`，`opengen=0.6667±0.1667 (1.0217N, PV=0.0)`。
   - **`cond4_unseen_continuous_curves`**：`demo_motion_only=0.208`，`no_online=0.000 (PV=0.292)`，`classical_pi=0.500 (1.8221N)`，`opengen=0.4375±0.0827 (1.5316N, PV=0.0)`。
   - **`hard_2d_curved_recess_recovery`（深度曲面凹槽强扰动）**：`motion_replay=0.000 (PV=1.0)`，**`classical_pi=0.000 (2.7765N, PV=0.500)`**，`no_online=0.000 (PV=0.667)`，`demo_motion_only=0.403`，**`opengen=0.625±0.375`（`[1.0, 0.625, 0.25]`, `RMSE=1.2827N`, `PeakViol=0.000`）**。
4. **结论边界**：已完整复核 CTP (IV-C–E) 设计思想不主张首创；力律局限为准静态线性近似 $F_n = k \max(0, z_{\text{surf}} - z_{\text{ee}}) + \mathcal{N}(0, 0.08^2)$ N，真机仍需标定阻尼、迟滞与侧向摩擦耦合。
5. **复现**：`task04_contact --stage {ablation_demo_only,ablation_no_online,full}`
6. **下一单**：将 Task 01/02/04 全部统一到一个冻结 Open-Gen 模型检查点，一次运行密封 holdout 并实施三大压力测试。

### Experiment 006：单一冻结通用模型与极限压力测试（密封 Holdout 单次运行）
- **产物路径**：[exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json)、[unified_opengen_frozen.pt](exp_006_task05_unified_opengen/checkpoints/unified_opengen_frozen.pt)、[task05_unified.py](../opengen_lab/task05_unified.py)
1. **上轮判断**：单一 `2.08M` 参数统一模型在不加 `task_id` 的约束下有望同时保留 Task 01/PickPlace/Contact 能力并完成两步串联与复合盲测，但在 4 任务共同训练及大延迟、大幅未见夹爪旋转下可能暴露容量竞争与微调边界。
2. **本轮变更**：
   - 模型 `total=2,077,960`（sensing `29.2%`, reasoning `21.4%`, actuation `48.4%`），无任何每任务调参或模式 Token，通过 `PhysicalPrompt` 进 `PagedKVCache`、`EmbodimentSpec` 驱动 `HypernetActionAdapter`、100 Hz 局部 `ReflexHead`。
   - 阶段 `train_unified_p1 (228.90s)` + `train_unified_p2 (221.76s)` + `train_baselines (288.72s)` + **仅一次** `eval (198.95s)`，总 `wall_seconds=938.33s`。
3. **结果**：
   - **旧任务回归与单次盲测**：Task 01 Dev `unified=0.9948 == specialist=0.9948`；**Task 01 密封 Holdout 盲测总准确率 `0.9805`**（同布局 `0.9688`，换布局 `0.9922`）；PickPlace 未见组合 **`1.000`**；Wipe 刚度迁移 `0.500` vs 专才 `0.5833`；**复合盲测 `SelectAndWipeSwappedStiffnessPad`**：选垫 **`0.9688`**，全流程选垫+恒力擦拭 **`0.5938`**；**任务干扰负面结果**：`Draw2D` 完成率 `unified=0.125` vs 专才 `0.875`。
   - **压力测试 1（串联与记忆）**：24 组双提示 PickPlace 串联全部三项 **`1.000`**；`PagedKVCache` 干扰检索在 `0s`（`0.875 vs 0.7917`）、`5s`（`0.7083 vs 0.5417`）、`32s`（`0.625 vs 0.5417`）均优于可驱逐缓存，但在 `18s` 处同落至 `0.4583`。
   - **压力测试 2（延迟扫描与 VM 实测计时）**：Chunk-only 在 `0/40 ms` 达 `1.0/1.0`，而 `latency_masked`/`full` 在 `0/40 ms` 为 `0.5/0.4`，所有方法在 **`>=80 ms` 彻底崩溃至 `0.0`**。VM 2-CPU 实测：Trunk `p50=18.275 ms` (`54.7 Hz`)，Reflex `p50=0.345 ms` (`2898.4 Hz`)，端到端 `p50=18.611 ms` / `p95=21.002 ms`，子步间隔 `25.0 ms`。
   - **压力测试 3（未见夹爪零样本与 1/5/10 步微调）**：`unseen_skewed_32deg_soft` 与 `unseen_extreme_inv_rot65deg`（8 条示范，6.4s）在 0 步及 1/5/10 步微调下成功率均为 **`0.000`**（权重 L2 变化至 `4.36%` / `4.17%`，耗时 `~825–849 ms`）。
4. **结论边界**：本交接报告完备呈现 2M CPU 原型的统一推理收益以及三项真实边界（Draw2D 多任务干涉、`>=80 ms` 延迟断崖、1–10 步大幅夹爪自适应失败），不作虚假修饰；密封 Holdout 仅此一跑，不二次重跑。
5. **复现**：`task05_unified --stage {train_unified_p1,train_unified_p2,train_baselines,eval}`
6. **下一步指令（待科研负责人批复）**：移至 Google Colab A100 / L4 GPU 运行 [colab_gpu_scaleup.py](../scripts/colab_gpu_scaleup.py)（`og_0p3b`/`og_1b`），在更大参数容量上复测：（a）是否消除 4 任务共训时的 Draw2D 完成率干涉；（b）引入更多样化已知夹爪分布后再做 200+ 步或元适配微调是否攻克 `32°`/`65°` 夹爪外推。

---

## 四、Google Colab GPU 扩展执行指南

因当前远程环境无个人账号交互认证通路，请在您本机浏览器打开 Google Colab（选择 T4 / L4 / A100 运行时）运行以下命令，将工作直接衔接放大：

```bash
!git clone https://github.com/Marco6-3/Open-Gen.git
%cd Open-Gen
# 若尚未将 opengen_lab 推送至远端，请先将本地 Open-Gen 目录打包或 push 至您的分支
!pip install -q torch numpy pytest
!PYTHONPATH=. pytest -v
!python3 scripts/colab_gpu_scaleup.py --preset og_0p3b --steps 2000 --batch-size 4
```

可选 BPP 上游真权重验证（需 24–46 GB VRAM，如 Colab A100）：按 [bpp_audit_and_differences.json](exp_003_task02_unseen_trajectories/bpp_audit_and_differences.json) 中 MIT 许可指引克隆 `real-stanford/behavior_prompting` 并加载 `draw_policy_dunetp` 与 `liberogen_goal_chain_behavior_prompting.ckpt`。
