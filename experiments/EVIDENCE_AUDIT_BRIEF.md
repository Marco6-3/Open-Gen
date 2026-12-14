# Open-Gen（`exp_001`–`exp_006`）独立审阅只读证据审查简报

**审查基准**：[GEN-Research-Mission.md](GEN-Research-Mission.md)（v1.0）  
**核心目标核对**：检验策略能否在**权重冻结（零参数更新）**条件下，仅凭**一次含观测与动作的示范**完成留出任务，并在场景布局或物理参数（画板旋转、软垫刚度、速度/停顿）改变时自适应调整动作。  
**严格范围声明**：本会话全部结果均产生于 **OpenGen-Lab 2D 合成运动学与准静态线性弹簧接触仿真**（CPU，模型参数量 `0.75M`–`3.47M`，基于第三方独立重构仓库 [gen_model.py](../open_gen/gen_model.py)）。**以下任何结果均不代表已复现 Generalist GEN-1/1.5/1.6、不代表已复现 BPP 3D MuJoCo 论文结果，亦不构成真机物理验证。** 本次审查纯只读，未改动任何代码、未启动新训练、未调用外部 GPU。

---

## 一、任务书验收项逐项核查总表

按结论严格划分为：**通过（仅限 2D 合成受控环境）**、**部分通过（存在混杂变量、高方差或协议折衷）**、**未通过 / 未验证**。

| 验收维度（对应任务书章节） | 判定 | 原始结果文件与代码入口 | 核心指标、样本量 `n` 与独立种子数 | 审阅关键备注与局限 |
|---|---|---|---|---|
| **Task 01a：2D 符号 8 格反抄袭判分器与手写基线**（第二节） | **通过**（2D 符号态） | [audit_and_scores.json](exp_001_task01_optic_grid/audit_and_scores.json) · [minimal_counterexamples.json](exp_001_task01_optic_grid/minimal_counterexamples.json) · [pytest 15/15](../tests/test_task01_optic_grid.py) | `seed=20261213`；`train n=320`（10 对）、`dev n=192`（6 对）、`holdout n=256`（8 对）。Dev：`always_left=0.500`，`copy_demo_direction=0.500`（同 `1.0`/换 `0.0`），`reverse_demo_direction=0.500`（同 `0.0`/换 `1.0`），`match_touched_object=1.000`（`192/192`）；无示范/仅示范最优贝叶斯分类器均 `0.500`。 | 穷举应得值、近重复检查（跨集最小 RMS 间距 `0.022154 m`）与防泄漏单测全部闭环。 |
| **能力 1 / Task 01b：单次示范目标跟随（冻结权重）**（第一节行 1、第三节） | **部分通过** | [exp002_summary.json](exp_002_task01_neural_vs_opengen/exp002_summary.json) · [exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json) | `exp_002`（5 种子 `101..105`，`dev n=192`）：`no_demo_mlp=0.500±0.000`；`lightweight_balanced=0.9854±0.0326`（同场换示范双对率 `0.9708±0.0652`）；`opengen_small_balanced=0.6927±0.2642`（`[0.5, 0.5, 0.9635, 1.0, 0.5]`，3/5 种子卡在 `0.5` 鞍点）。`exp_006` 统一冻结模型（1 种子 `501`）：`dev=0.9948`（`191/192`），**密封 `holdout=0.9805`**（`251/256`）。 | **未验证项**：任务书要求“后续再用图像复测”；当前 [`pack_sensorimotor_batch`](../opengen_lab/gen_core.py#L391-L399) 虽渲染 `8×8` RGB 图像，但同时传入含 6D 外观与 2D 坐标的符号 `proprio_features`，**未做屏蔽符号特征的纯像素视觉复测**。 |
| **Task 02a：上游 BPP 审计与已有检查点评测**（第四节任务 02） | **审计通过 / 上游权重未测** | [bpp_audit_and_differences.json](exp_003_task02_unseen_trajectories/bpp_audit_and_differences.json) | 审计 `real-stanford/behavior_prompting`（`58125e6`，MIT），核实训练需 `24–46 GB` CUDA 显存与 MuJoCo/LIBERO 栈，单列 5 项本地差异。 | 因云端 VM `0 GPU / 7.8 GiB RAM`，**上游 BPP 预训练检查点未在本地运行评估**。 |
| **能力 2：未见实例、未见组合与整族留出**（第一节行 2、任务 02） | **部分通过**（新实例在统一模型掉点；物理整族留出失败） | [exp003_summary.json](exp_003_task02_unseen_trajectories/exp003_summary.json) · [exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json) | ① **新实例 `Draw2D-Rotated`**：`exp_003`（3 种子 `201..203`，`n=48`/seed）完成率 `0.9653±0.0602`、正反笔顺配对双对率 `1.000±0.000`（`goal_image_only` 与 `no_demo` 完成率均 `0.000`）；但 **`exp_006` 统一模型（1 种子，`n=16`）跌至 `0.125`（`2/16`）**。<br>② **新组合 `PickPlace2D`**：`exp_003`（`n=48`/seed）`1.000±0.000`（无示范 `0.0278`）；`exp_006`（`n=32`）`1.000`。<br>③ **整族留出**：`exp_003` 非抓握绕障推块 `ObstacleDetourPush`（`n=24`/seed）路线选侧 `0.3055±0.0867`、**完整推块成功率 `0.000±0.000`（未通过）**；`exp_006` 复合盲测 `SelectAndWipe`（`n=32`）`0.5938`（见审查 ②）。 | [`_encode_draw_obs32`](../opengen_lab/task02_trajectories.py#L218-L258) 虽无目标曲线泄漏，但将可见画板基准点预先旋转为了画板局部笔尖坐标 `(u_pen, v_pen)` 并提供步进时钟 `[0..8]`，降低了纯视觉几何变换难度。 |
| **Task 03：连续训练经历 A/B/C/D、多样性、规模与第二架构**（第四节任务 03） | **通过**（受控合成传送带流范围） | [exp004_summary.json](exp_004_task03_training_experiences/exp004_summary.json) · [task03_experiences.py](../opengen_lab/task03_experiences.py) | 3 种子 `301..303`，`1,408` 窗口/组，留出评测 `n=128`（另跨族圆弧 `n=48`）：`A=0.8203±0.2653`，`B_continuous=0.8307±0.2865`，`C_broken=0.6667±0.2887`，`D_spliced=0.9896±0.0090`（边界跳变 L2：`D=1.3211 > B=1.0121`，排除突变伪影）；`no_demo=0.500`。多样性（`1,200` 窗）：`4×300 (0.8854)` < `16×75 (0.9323)` > `48×25 (0.8281)`。`48×25` B 组缩放：`Tiny 0.75M (0.4870)` → `Small 1.17M (0.8333)` → `Large 3.47M (1.0000±0.0000)`。第二架构 `CausalSensorimotorGRU`：`B=0.6771 > C=0.4948`。 | 严格声明为合成 8 盘连续传送带流，不外推至自然无标注人类/机器人长视频。 |
| **Task 04：接触力目标与动作复制解耦**（第四节任务 04） | **部分通过**（等位移诊断通过；凹槽与经典 PI 对比存在输入/先验不对称） | [exp005_summary.json](exp_005_task04_contact_force/exp005_summary.json) · [task04_contact.py](../opengen_lab/task04_contact.py) | 3 种子 `401..403`：A/B 平均力严格相等（`6.197802 N`）。`opengen_contact_policy`：`cond1=0.8333±0.2887`（`n=32`），`cond2=0.5625±0.1624`（`n=32`, PI `0.375`），`cond3=0.6667±0.1667`（`n=30`, PI `1.000`），`cond4=0.4375±0.0827`（`n=32`, PI `0.500`），`iso_displacement=1.000±0.000`（`n=24`），`hard_recess=0.625±0.375`（`n=24`, PI `0.000`）。 | `cond3`（速度/停顿）与 `cond4`（未见连续力曲线）上学习策略均值仍低于 1D 经典 PI；凹槽对比不对称详见下文 **重点审查 ①**。 |
| **能力 3：组合与记忆（两段示范串联 + 干扰检索）**（第一节行 3、任务 05） | **部分通过** | [exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json) · [task05_unified.py](../opengen_lab/task05_unified.py#L404-L642) | 1 种子 `501`：① 双提示抓放串联（`n=24`）：Stage1、±`0.025m`（欧氏 `0.0354m`）交接偏差恢复、全两步成功率均为 `1.000`（`24/24`）。② `PagedKVCache` 干扰记忆（`n=24`/档）：`0s` `0.875 vs 0.7917`，`5s` `0.7083 vs 0.5417`，**`18s` `0.4583 vs 0.4583`（跌至随机猜测）**，`32s` `0.625 vs 0.5417`。 | **代码核查折衷点**：[`evaluate_two_prompt_composition_and_memory`](../opengen_lab/task05_unified.py#L529-L558) 在 Stage 1 结束后由评测脚本显式将上下文从 Prompt A 切换为 Prompt B 执行 Stage 2（验证了缺省交接位姿闭环恢复，但**未验证两段示范同时驻留同一 KV 缓存时的自主阶段切换**）。 |
| **能力 4：少量微调（`0/1/5/10` 步）**（第一节行 4、任务 05） | **未通过**（协议合规，成功率 `0.000`） | [exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json#L125-L196) | 1 种子 `501`，独立克隆同一冻结权重，2 款未见夹爪各 `8` 条示范（`6.4s`）、`n=18` 评测：`0, 1, 5, 10` 步微调耗时 `0 / 87–106 / 421–424 / 825–849 ms`，权重 L2 变化 `0% → 1.3% → 2.7–2.8% → 4.2–4.4%`，**成功率全部为 `0.000`（`0/18`）**。 | 根因已由权重检查证实（`HypernetActionAdapter` 双零双线性鞍点 + 基础任务混杂），详见 **重点审查 ② & ③**。 |
| **能力 5：稳定性和效率（延迟扫描 + 实测频率）**（第一节行 5、任务 05） | **部分通过** | [exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json#L82-L124) · [task05_unified.py](../opengen_lab/task05_unified.py#L646-L784) | ① 2-CPU 实测（35 次采样）：Trunk+Flow `p50=18.275 ms`（`54.7 Hz`），ReflexHead `p50=0.345 ms`（`2898.4 Hz`），端到端 `p50=18.611 ms / p95=21.002 ms`，`10 Hz × chunk 4` 子步间隔 `25.0 ms`。② 闭环延迟扫描（`n=20`/格）：`chunking_only` 在 `0/40 ms` 为 `1.0/1.0`，`latency_masked` 与 `full_opengen` 均为 `0.5/0.4`，**所有方法在 `≥80 ms` 全跌至 `0.0`**。 | **代码审查缺陷**：[`_delayed_ctrl`](../opengen_lab/task05_unified.py#L687-L723) 每步仅取 chunk 第 0 步，且外加了手写增益缩放（`1/(1+3.2*_adv)` 与 `1+0.42*_lag`）及手写阈值反射式（未使用 `model.reflex` 网络输出），**不能据此宣称 `LatencySchedule` 或 `ReflexHead` 在闭环延迟下有效**。 |
| **能力 6：跨夹爪或工具迁移**（第一节行 6、任务 05） | **未通过**（`0.000`） | [exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json#L125-L196) | `unseen_skewed_32deg_soft`（`+32°`）与 `unseen_extreme_inv_rot65deg`（`-65°`，极性反转）：无 hand card 零更新、有 `EmbodimentSpec` hand card 零更新、以及 `1/5/10` 步适配，**成功率均为 `0.000`（`0/18`）**。 | 实际在 **`Draw2D-Rotated` 未见曲线**（非擦拭任务）上评测跨夹爪迁移。 |
| **真机验证、独立接触力物理标定、失败视频**（任务 04/05 末段） | **未验证** | 无真机与视频产物 | 真机试次 `0`；物理力传感器标定 `0`；失败回放视频文件 `0`（仅 JSON 统计与模型检查点）。 | 符合任务书启动指令“未经单独授权不连接真机”，但作为任务 05 最终交付清单项须明确列为**未生成/未验证**。 |

---

## 二、重点审查 ①：`exp_005` 等位移诊断与曲面凹槽恢复

审查源码：[task04_contact.py](../opengen_lab/task04_contact.py)；原始数据：[exp005_summary.json](exp_005_task04_contact_force/exp005_summary.json)（3 个独立训练种子 `401, 402, 403`）。

### 1. 学习策略（`opengen_contact_policy`）与经典 PI（`classical_progress_pi_controller`）输入对称性核查

| 信息维度 | 学习策略 `opengen_contact_policy` | 经典基线 `classical_progress_pi_controller` | 对称性审阅结论 |
|---|---|---|---|
| **示范力** | 接收 `record_clean_demonstration` 生成的 13 帧观测 `d_obs`，其中 `row[26] = f_meas / 15.0`、`row[29] = 1(f_meas > 0.2)`，外加示范位移 `(x, y, z)` 与动作前缀 `(dx, dy, dz)`（[L565-L576](../opengen_lab/task04_contact.py#L565-L576)）。 | 接收**同一条示范**采样的 13 个 `(s_i, f_meas_i)` 点对 `d_pairs`，按 `s_nxt` 线性插值参考力 `F_ref(s_nxt)`（[L235-L243](../opengen_lab/task04_contact.py#L235-L243), [L797](../opengen_lab/task04_contact.py#L797)），不读示范位移。 | **示范力源完全一致**。在 `iso_displacement_diagnostic` 中两组的示范压入位移完全恒等（`10→20 mm`）且 `noise_sigma_n=0.0`，排除了学习策略靠示范位移偷看力度的可能。 |
| **在线力** | 每步接收含噪法向力 `f_meas = max(0, f_true + N(0, 0.08^2))`（归一化入 `row[26]` 与接触标志 `row[29]`）；**另在 [L631-L632](../opengen_lab/task04_contact.py#L631-L632) 含有手写安全保护** `if f_meas > 13.0: dz_ref = max(dz_ref, (f_meas - 12.5)/700.0)`。 | 每步接收**完全相同**的 `f_meas` 计算比例-积分误差 `err = f_ref - f_meas`（[L798-L800](../opengen_lab/task04_contact.py#L798-L800)）；**无** `>13 N` 硬编码回退，也**无**失接触（`f_meas < 0.25 N`）积分抗饱和冻结。 | 10 Hz 传感源相同，均不观测真实刚度 `k` 与表面高度；但学习控制器多了 `>13 N` 手写顺应钳位，且 PI 未加标准的失接触积分保持。 |
| **1D 轴向相位 `s`** | 由 `ee_x` 算出 `progress_s = (ee_x - PAD_X0)/PAD_LEN`（夹断在 `[-0.2, 1.2]`），编码为 `progress_s` 及 `cos/sin(k*pi*s)`（`row[0..5, 18, 20, 21]`，[L143-L163](../opengen_lab/task04_contact.py#L143-L163)）。 | 由**同一公式**从 `ee_x` 算出 `s_hat = clip((ee_x - PAD_X0)/PAD_LEN, 0, 1)` 并前瞻一步 `s_nxt`（[L795-L796](../opengen_lab/task04_contact.py#L795-L796)）。 | **轴向相位信息完全等价**。 |
| **2D 横向曲率与凹槽先验** | `row[19]` **显式输入了横向曲线振幅 `pad_y_curve_amp`**（`±0.045 m`，[L161](../opengen_lab/task04_contact.py#L161)）且拥有示范 `(x, y)` 轨迹；同时训练集 900 条中有 **1/3（`ep_i % 3 == 1`）固定在同一相位区间 `s ∈ [0.42, 0.56]` 出现 12 mm 凹槽**，且教师信号 `ideal_z = z_off - f_want / k_c`（[L379, L422](../opengen_lab/task04_contact.py#L379)）直接监督策略在凹槽上方平飞不扎入。 | [`_classical_pi_builder`](../opengen_lab/task04_contact.py#L789-L804) 忽略了 `_d_act`、`_ee_y` 与 `_c_amp`，**硬编码输出 `dy = 0.0`**（`return dx, 0.0, dz, 0.0`）。 | **在 `iso_displacement`（直线平垫 `c_amp=0`）中完全公平；但在 `hard_2d_curved_recess_recovery` 中严重不对称**：① `c_amp = ±0.045 m` 而成功阈值要求横向误差 `max_path_err ≤ 0.022 m`（[L320](../opengen_lab/task04_contact.py#L320)），`dy = 0.0` 使经典 PI **仅因横向脱轨就注定 `24/24` 失败**；② 学习策略对固定相位 `[0.42, 0.56]` 的凹槽享有训练分布内先验（连屏蔽示范力的 `demo_motion_only` 也拿到了 `0.4028`）。 |

### 2. 按相位力误差口径、未测项与精确失败数

- **按相位力误差口径与未测声明**：
  - [`evaluate_wipe_trial`](../opengen_lab/task04_contact.py#L282-L317) 在每个控制步按实时空间相位 `s_now = (ee_x - PAD_X0)/PAD_LEN` 计算真实法向力与目标力曲线在对应相位处的平方误差 `(f_true - profile_fn(s_now))^2`，汇总为单回合标量 **按相位对齐均方根力误差 `force_rmse_n`**（成功阈值 `≤ 1.45 N`，峰值力上限 `≤ 15.5 N`）。
  - 在 `iso_displacement_diagnostic` 中，`force_rmse_n` 覆盖**完整行程** `s ∈ [0, 1]`（全部 12 步）。
  - 在 `hard_2d_curved_recess_recovery` 中，代码 `if not in_recess and 0.0 <= s_now <= 1.0`（[L282-L286](../opengen_lab/task04_contact.py#L282-L286)）**排除了凹槽悬空段 `s ∈ [0.42, 0.56]`**，仅统计前后有接触表面的相位段 `s ∈ [0, 0.42) ∪ (0.56, 1.0]`（但重接触瞬间的冲击峰值被 `peak_force` 捕获）。
  - **未测项（`未测`）**：① **沿行程相位 `s` 展开的分段/逐相位点误差曲线 `e(s)` 未测（未落盘保存）**；② **凹槽悬空段 `s ∈ [0.42, 0.56]` 内的力误差未计入 `force_rmse_n`**；③ 当某回合 `peak_violation=0` 且 `incomplete=0` 但仍判定失败时，**究竟是 `force_rmse > 1.45 N` 还是 `max_path_err > 0.022 m` 导致的逐试次失败归因未分列保存（`未测`）**。
- **完整试次样本量与失败数明细**（每项每次评测固定 **`N = 24` 试次**；学习策略 3 种子合计 **`72` 试次**）：

| 策略 / 基线 | `iso_displacement_diagnostic`（全行程 `s∈[0,1]`, `N=24`/seed）<br>按相位 `F_RMSE (N)` ｜ 失败数（逐种子 / 总计） | `hard_2d_curved_recess_recovery`（接触段 `s∉[0.42,0.56]`, `N=24`/seed）<br>按相位 `F_RMSE (N)` ｜ 失败数（逐种子 / 总计） ｜ 峰值越限数（`>15.5N`） |
|---|---|---|
| `motion_replay`（确定性回放） | `2.3152 N` ｜ **`24/24`** 失败 | `6.9745 N` ｜ **`24/24`** 失败 ｜ `24/24` 越限 |
| `classical_progress_pi_controller` | `0.7083 N` ｜ **`0/24`** 失败 | `2.7765 N` ｜ **`24/24`** 失败（含 `dy=0` 必败 + 积分饱和） ｜ `12/24` 越限 |
| `oracle_true_stiffness_diagnostic` | `0.4330 N` ｜ **`0/24`** 失败 | `1.0868 N` ｜ **`0/24`** 失败 ｜ `0/24` 越限 |
| `demo_motion_only_policy`（屏蔽示范力） | `2.4275 ± 0.1147 N`（`[2.5130, 2.2972, 2.4724]`）<br>失败：**`12/24, 24/24, 24/24`**（总计 **`60/72`**） | `1.3940 ± 0.0689 N`（`[1.3758, 1.3361, 1.4702]`）<br>失败：**`7/24, 18/24, 18/24`**（总计 **`43/72`**） ｜ `0/72` 越限 |
| `no_online_contact_policy`（屏蔽在线力） | `2.4260 ± 0.6965 N`（`[2.2483, 3.1942, 1.8356]`）<br>失败：**`12/24, 24/24, 12/24`**（总计 **`48/72`**） | `6.0077 ± 2.4311 N`（`[3.3111, 8.0316, 6.6804]`）<br>失败：**`24/24, 24/24, 24/24`**（总计 **`72/72`**） ｜ `0/24, 24/24, 24/24`（`48/72`）越限 |
| **`opengen_contact_policy`（完整版）** | **`0.7668 ± 0.1750 N`**（`[0.9605, 0.7200, 0.6200]`）<br>失败：**`0/24, 0/24, 0/24`**（总计 **`0/72`**） | **`1.2827 ± 0.0228 N`**（`[1.3089, 1.2678, 1.2713]`）<br>失败：**`0/24, 9/24, 18/24`**（总计 **`27/72`**，成功率 `0.625±0.375`） ｜ **`0/72`** 越限（注：接触丢失与未完成均为 `0/72`） |

---

## 三、重点审查 ②：`exp_006` 密封盲测划分、统一模型 vs 单任务专家差距与跨夹爪失败

审查源码：[task05_unified.py](../opengen_lab/task05_unified.py)、[task01/schema.py](../opengen_lab/task01/schema.py)；原始数据：[exp006_summary.json](exp_006_task05_unified_opengen/exp006_summary.json)、[split_manifest.json](exp_001_task01_optic_grid/split_manifest.json)。

### 1. 密封盲测（Sealed Blind Test）的划分与构造审查

1. **Task 01 密封 Holdout 集（``holdout_sealed.json`` (raw examples not included)，SHA-256 `53ffcf9e...`）**：
   - 物体总表共 13 个 6D 视觉原型 `O01..O13`（两两 L2 距离 `> 0.42`，[schema.py L161-L236](../opengen_lab/task01/schema.py#L161-L236)）：
     - `train`（10 对，全部取自 `O01..O06`）；
     - `dev`（6 对：3 对 `O01..O06` 的留出新组合 + 3 对仅开发集可见新物体 `O07..O09`）；
     - **`holdout`（8 对，4 块/对 × 8 格 = `256` 样本）**：含 **2 对已知物体的未见组合**（`HO_O01_O06`, `HO_O03_O05`，`64` 样本）+ **6 对完全未见新物体 `O10..O13` 的配对**（`192` 样本）。
   - 三集无序物体对交集严格为空；跨集轨迹最小运动学 RMS 距离 `0.022154 m`；在 `exp_001`–`exp_005` 及 `exp_006` 训练阶段从未读取，仅在 `exp_006 --stage eval` 运行过 **唯一 1 次**。
   - *记录缺口*：`exp006_summary.json` 仅输出了同布局（`0.9688` = `124/128`）、换布局（`0.9922` = `127/128`）和总准确率（`0.9805` = `251/256`），未分列 `novel_combination (64)` 与 `novel_objects (192)` 的各自命中数（由总错 5 题可推知 `novel_objects` 至少命中 `187/192 = 97.4%`）。
2. **预封存复合盲测 `SelectAndWipeSwappedStiffnessPad`（[task05_unified.py L347-L400](../opengen_lab/task05_unified.py#L347-L400)，`n = 32`）**：
   - 取密封 `holdout` 的前 `32` 个样本做阶段 1 左右选垫，再交替抽取 `Demo A / Demo B`（`k_demo = 420 N/m`）在未知刚度 `k_test ∈ {240, 880} N/m` 上做阶段 2 闭环擦拭。
   - **独立审阅须知的两项局限**：① 该复合题由同一实现脚本在仓库内编写，并非外部独立第三方题库，且两子阶段各自属于训练见过的任务族；② 代码中阶段 1 与阶段 2 是对同一冻结模型发起的**两次独立前向闭环调用**并取布尔与（`s_correct and w_res["success"]`），**并非在一个共享连续三维工作空间内从起点一气呵成移动到垫子再下压擦拭的连续物理轨迹**。

### 2. 统一冻结模型与单任务专家的逐项对比表（均仅 1 个训练种子）

- **配置差异（非严格等条件）**：`unified_frozen` 为 `medium`（**`2,077,960` 参数**，`d_model=96, 4 层`，`seed=501`，总计 `3,000` 步按 `(0,1,2,2,3)` 分配即 Task01 `600` / Draw2D `600` / PickPlace `1,200` / Wipe `600` 步，且开启 **`multi_gripper=True`** 跨 4 种夹爪采样）；所有单任务专家均为 `small`（**`~0.84M–1.17M` 参数**，`d_model=64, 3 层`，**`multi_gripper=False`** 仅默认夹爪，训练步数分别为 `720 / 600 / 420` 步）。

| 评测项目 | 样本量 `n` | `unified_frozen`（2.08M, 冻结单模型） | 单任务专家 `specialist_*`（Small, 单夹爪） | 绝对差距（`unified - specialist`） |
|---|---:|---|---|---|
| `task01_dev_8cell_acc` | `192` | **`0.9948`**（`191/192`） | **`0.9948`**（`191/192`, `spec_t01` 720 步） | **`0.0000`**（持平） |
| `task01_sealed_holdout_final_blind_8cell_acc` | `256` | **`0.9805`**（`251/256`；同 `124/128`，换 `127/128`） | **未测**（代码未在 holdout 上跑 `spec_t01`） | `未测` |
| `task02_unseen_rotated_curves_completion` | `16`（8 曲线×2） | **`0.1250`**（`2/16`） | **`0.8750`**（`14/16`, `spec_draw` 600 步） | **`-0.7500`（`-12/16`，严重退化）** |
| `task02_unseen_pick_place_combinations_success` | `32`（4 组合×8） | **`1.0000`**（`32/32`） | **未在 `exp_006` 单训专家**（参照 `exp_003` 3 技能模型为 `1.000±0.000`） | 与 `exp_003` 持平（`0.0000`） |
| `task04_stiffness_transfer_wipe_success` | `24`（2 刚度×12） | **`0.5000`**（`12/24`） | **`0.5833`**（`14/24`, `spec_wipe` 420 步） | **`-0.0833`**（`-2/24`） |
| `sealed_compound_blind_task_select_and_wipe` | `32` | 选垫 **`0.9688`**（`31/32`）；全复合 **`0.5938`**（`19/32`） | 单任务专家无法跨两阶段执行 | N/A |

*(注：`exp_006` 的 `Draw2D` 评测未重测逆笔顺配对，且未将 `_score_curve_rollout` 算出的 `path_rmse_m`、`chamfer_m`、`stroke_order_acc` 写入 JSON。)*

### 3. `32°` / `65°` 跨夹爪零更新迁移与少步微调失败的原始结果

评测任务为 `Draw2D-Rotated` 前 6 条未见曲线 × 3 次随机画板位姿 = **`n = 18` 次闭环试次/条件**（容差 `tol_m = 0.052 m`），微调使用 `draw_pool` 前 `8` 条示范（`6.4 s` 数据），每次从同一 `unified_opengen_frozen.pt` 独立克隆并用 `AdamW(lr=8e-4)` 更新全模型参数（[exp006_summary.json L125-L196](exp_006_task05_unified_opengen/exp006_summary.json#L125-L196)）：

| 未见夹爪配置（对比训练见过的 `0°, ±25°`） | 条件 / 微调步数 | 成功率（命中/总数） | 使用示范数（时长） | 微调耗时 `wall_ms` | 相对初始权重 L2 变化 |
|---|---|---|---:|---:|---:|
| **`unseen_skewed_32deg_soft`**<br>（`ee_type_id=8`, 安装角 `+32.0° [0.558 rad]`,<br>增益 `0.78/0.82/0.85`, 极性 `+1`） | `0` 步（无标定、无 hand card） | **`0.0000`**（`0/18`） | `0`（`0.0 s`） | `0.00 ms` | `0.0000%` |
| 〃 | `0` 步（传入真实 `EmbodimentSpec` hand card） | **`0.0000`**（`0/18`） | `0`（`0.0 s`） | `0.00 ms` | `0.0000%` |
| 〃 | `1` 步微调 | **`0.0000`**（`0/18`） | `8`（`6.4 s`） | `106.23 ms` | `1.3001%` |
| 〃 | `5` 步微调 | **`0.0000`**（`0/18`） | `8`（`6.4 s`） | `423.51 ms` | `2.7144%` |
| 〃 | `10` 步微调 | **`0.0000`**（`0/18`） | `8`（`6.4 s`） | `849.05 ms` | `4.3590%` |
| **`unseen_extreme_inv_rot65deg`**<br>（`ee_type_id=9`, 安装角 `-65.0° [-1.134 rad]`,<br>增益 `0.62/1.28/0.75`, 极性 `-1` 反转） | `0` 步（无标定、无 hand card） | **`0.0000`**（`0/18`） | `0`（`0.0 s`） | `0.00 ms` | `0.0000%` |
| 〃 | `0` 步（传入真实 `EmbodimentSpec` hand card） | **`0.0000`**（`0/18`） | `0`（`0.0 s`） | `0.00 ms` | `0.0000%` |
| 〃 | `1` 步微调 | **`0.0000`**（`0/18`） | `8`（`6.4 s`） | `87.27 ms` | `1.3089%` |
| 〃 | `5` 步微调 | **`0.0000`**（`0/18`） | `8`（`6.4 s`） | `421.45 ms` | `2.8419%` |
| 〃 | `10` 步微调 | **`0.0000`**（`0/18`） | `8`（`6.4 s`） | `825.12 ms` | `4.1677%` |

---

## 四、`Draw2D` 掉点（`0.875 → 0.125`）能否归因于模型容量？及扩大到 `0.3B` 前最值得补的对照

### 结论：**现有证据完全不能将 `Draw2D` 掉点归因于模型容量不足。**

本次只读审查对已保存的冻结权重 [unified_opengen_frozen.pt](exp_006_task05_unified_opengen/checkpoints/unified_opengen_frozen.pt) 进行了张量范数核验，结合源码定位到了确凿的**训练目标污染与双线性零初始化死锁 Bug**。严格区分已验证事实与待验证推测如下：

#### 【已验证结论（100% 源码与落盘检查点实证）】
1. **容量方向相反，且更小模型已跑通多任务 `Draw2D`**：
   - `exp_006` 中得 `0.875` 的 `specialist_draw` 是 **`small`（~1.17M 参数，`600` 步）**，而掉到 `0.125` 的 `unified_frozen` 是 **`medium`（`2,077,960` 参数，容量大近一倍，`Draw2D` 同样更新 `3000 × 1/5 = 600` 步）**。
   - 在 `exp_003`（[exp003_summary.json](exp_003_task02_unseen_trajectories/exp003_summary.json)）中，更小的 **`small`（~1.17M）模型**同时联合训练 3 项任务（`Draw2D + PickPlace2D + Task 01`），`Draw2D` 完成率仍达 **`0.9653 ± 0.0602`**。因此“2M 参数装不下 `Draw2D`”与已有证据直接冲突。
2. **直接实锤：`HypernetActionAdapter` 处于精确双零鞍点死锁，导致 `multi_gripper=True` 反向污染主干动作头**：
   - 上游 [`HypernetActionAdapter.__init__`](../open_gen/gen_model.py#L2407-L2412) 将 `to_down` 与 `to_up` 的权重和偏置**同时初始化为全零**。对于双线性项 `residual = (flat @ down) @ up + bias`，在 `(down=0, up=0)` 处对 `to_down` 和 `to_up` 的一阶梯度恒等于 **0**。
   - 只读读取 `unified_opengen_frozen.pt` 实测确认：经过 3,000 步训练后，**`adapter.to_down.weight`、`adapter.to_down.bias`、`adapter.to_up.weight`、`adapter.to_up.bias` 的 L2 范数与最大绝对值全部精确等于 `0.00000000`**（仅平移偏置 `adapter.bias.weight` 范数为 `0.1901`）。
   - 这意味着 `HypernetActionAdapter` 在整个训练和 10 步微调中退化为恒等映射加常数偏置 `u + bias(emb)`，**在数学上根本无法表达任何二维旋转 `R(±25°/32°/65°)` 或乘法增益缩放**！
   - 更致命的是，`specialist_draw` 使用了 `multi_gripper=False`，而 `unified_frozen` 开启了 `multi_gripper=True`（[task05_unified.py L989, L1045](../opengen_lab/task05_unified.py#L989)）：在适配器矩阵锁死为 `0` 的情况下，[`compute_opengen_training_loss`](../opengen_lab/gen_core.py#L501-L507) 中的 `0.5 * adapter_mse` 把 4 种旋转/缩放夹爪（`0°`, `0.72x`, `+25°`, `-25°`）互相冲突的执行器目标梯度**直接回传给了通用空间的 `ActionExpert` 与 `HarmonicTrunk`**（且示范 `action_prefixes` 保持通用坐标而 `action_targets` 变为执行器坐标）。粗粒度方向任务（`Task 01` 左右符号、`PickPlace2D` 闭环吸引域）对 `±25°` 平均扰动不敏感，而需要 8 步连续积分误差 `≤ 0.048 m` 的 `Draw2D` 轨迹精度被直接破坏；同时跨夹爪迁移在基础任务仅 `0.125` 且适配器低秩矩阵全零的双重锁死下必然得到 `0.000`。
3. **混杂变量未隔离且单种子样本过小**：`exp_006` 在 `unified_frozen` 与 `specialist_draw` 之间同时改变了 4 个变量（① `multi_gripper: True vs False`；② 加入第 4 项任务 `task04_wipe` 及其 `reflex` 损失；③ `scale: medium vs small`；④ `1` 个训练种子、`n=16` 试次评测）。

#### 【待验证推测（尚未由对照实验单独剥离）】
1. 除去 `multi_gripper=True` + 适配器双零鞍点造成的梯度冲突外，加入第 4 项任务 `task04_wipe` 是否还会通过**特征通道复用冲突**造成次生干扰（例如 `Draw2D` 在未遮罩通道 `row[20, 21]` 存放画板笔尖坐标 `(u_pen, v_pen)`，而 `task04_wipe` 在同一 `row[20, 21]` 存放路径相位谐波 `(cos πs, sin πs)`）。
2. 在修复双零鞍点（如对 `to_down` 使用非零小随机初始化、仅将 `to_up` 置零，仿照 LoRA）并对齐示范动作前缀坐标系后，2.08M 模型配合 `HypernetActionAdapter` 究竟能在多大角度范围内实现跨夹爪内插/外推，以及更大规模（`0.3B`）是否能进一步提升多任务与跨构型泛化。

#### 【扩大到 `0.3B`（Colab GPU）前最值得补的一项最小 CPU 对照实验】
> **为什么必须在上 `0.3B` 前先补这一组对照**：双线性全零鞍点 `(down=0, up=0)` 的梯度在**任何参数规模（包括 `0.3B` 和 `7B`）下都恒等于零**——不先排除该混杂项就直接盲目上 GPU 放大模型，既无法唤醒死锁的 `HypernetActionAdapter`，也会错误地把梯度目标冲突当成容量问题。

- **推荐唯一对照（仅用本地 CPU、固定现有 `medium = 2.08M` 规模、3 个独立种子、`n=48` 正反笔顺评测、严禁触碰密封 `holdout`）**：
  在**完全相同的 4 任务联合数据池与 `3,000` 步预算**下，只跑一组三分支对照（控制单一变量）：
  1. **`Control-A`（剥离多夹爪混杂）**：4 任务联合 `medium`，仅将 `multi_gripper` 设为 `False`（与 `specialist_draw` 对齐，单任务专家也补齐同为 `medium` 规模的 `spec_draw_medium`）；
  2. **`Control-B`（验证适配器鞍点修复）**：4 任务联合 `medium` + `multi_gripper=True`，仅在 `opengen_lab/gen_core.py` 的 `build_lab_gen_model` 中打破 `adapter.to_down` 的零初始化对称性（`nn.init.normal_(model.adapter.to_down.weight, std=0.02)`，保留 `to_up = 0` 使初始映射仍严格为恒等映射，且不修改上游 `open_gen/gen_model.py`），并将多夹爪示范的 `action_prefixes` 与 `action_targets` 统一到同一执行器坐标系。
- **决策判据**：
  - 若 `Control-A`（及 `Control-B`）在 `2.08M` 规模下即将 4 任务统一模型的 `Draw2D` 完成率从 `0.125` 恢复至 `≥ 0.85`：证实掉点主因是**多夹爪适配器鞍点死锁与坐标系不一致**而非容量不足，修复后再在干净目标上决定是否需要 GPU 扩展；
  - 若 `Control-A`（`multi_gripper=False`）仍显著低于同规模 `spec_draw_medium`（例如差距 `> 20%`）：则实锤**4 任务共享表征/通道冲突（容量或通道编码瓶颈）**，此时再在 Colab GPU 上启动 `og_0p3b` 容量放大实验才具备清晰的因果依据。
