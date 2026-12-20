# exp_007A 评测判分修复预注册协议 (`protocol.md`)

**日期**: 2026-12-20 (`research/exp007-colab-results`, 基线 `e8a09c44b6887f13add777fdc4c6dc9d537d9a3f`)

## 1. 目标与边界
本协议在修改任何评分代码前预注册三个反例的修复标准、种子、阈值、步数上限与停止条件。所有修复针对真实报告入口函数，禁止放宽既有物理阈值、禁止硬编码特判，禁止修改 `open_gen/gen_model.py` 对外接口。

## 2. 种子与验证划分
- **原复现开发种子（与 `NEXT.md` / `scripts/check_evidence.py` 一致）**:
  - 连续目标 (`evaluate_second_task_family_continuous_target`): `66001, 66002, 66003` (`n_trials=48` = 24 对反向示范同场景)
  - 抓放 (`_eval_pick_place_combos` / `_run_pp_stage`): `77111` (4 组留出组合 × 8 试次 = 32 试次) / 双提示 chaining `80808` (24 试次)
  - 擦拭 (`evaluate_wipe_trial`): `314159` (`cond1_swap_demo_A_and_B`, 16 对 = 32 试次)
- **独立新验证种子（修后复核）**:
  - 连续目标: `66101, 66102, 66103`
  - 抓放: `77222`
  - 擦拭: `314260`

## 3. 预注册判定阈值与步数上限

### 3.1 连续目标 (`opengen_lab/task03_experiences.py`)
- 样本构造: `n_trials` 必须为偶数，共 `n_trials // 2` 对（24 对）。每对采样同一份 `c_arr`（两个物体左右随机分配，`|x|` 独立同分布 `uniform(0.12, 0.35)`，彻底消除 `|x_target| >= |x_distractor|` 偏置），分别配指向物体 A 与物体 B 的两条相反示范。
- 分项指标:
  - `first_step_direction_rate`（兼保留兼容键 `swapped_continuous_arc_follow_rate`）
  - `counter_demo_pair_switch_rate`（同一场景两条反向示范均判对的比例）
  - `full_trajectory_reach_rate`（支持可选 `predict_xy_fn` 滚动执行完整轨迹并核验终点到目标距离 `<= 0.06 m`，未传轨迹策略时显式标为 `None` 而非伪造）
- 通过准则:
  - 仅看当前几何的固定策略（`farther_x`、`nearer_x`、`always_left`、`always_right`）: 每个种子恰好 `24/48` (`0.5000`)，`counter_demo_pair_switch_rate == 0.0`。
  - 正确读取示范的参照策略: 每个种子 `48/48` (`1.0000`)，`counter_demo_pair_switch_rate == 1.0`。

### 3.2 抓放 (`opengen_lab/task02_trajectories.py` 与 `opengen_lab/task05_unified.py`)
- 两处共用 `run_pick_place_rollout` 状态机与成功判定。
- 步数上限: `max_steps = PP_STEPS + POST_RELEASE_OBSERVE_STEPS = 6 + 2 = 8`，松爪后**不提前 break**，预留至少 `min_dwell_steps = 2` 个观察步。
- 阈值（沿用原几何容差）:
  - 抓取半径: `0.065 m`（抓到干扰物置 `touched_wrong_obj = True`）
  - 目标垫松爪半径: `0.070 m`（抓持中在目标垫外松爪置 `early_drop = True`，永久失败）
  - 释放后稳定停留: `>= 2` 观察步内未再次抓取扰动（`disturbed_after_release == False`）且物体仍处于目标垫 `0.070 m` 内且夹爪处于打开态（`not grasped`）。
- 通过准则:
  - 全程闭爪不放 / 仅搬到目标: `0/32`（双提示 `0/24`）
  - 抓错物体 / 提前掉落 / 释放后再抓取扰动: `0/32`
  - 合法抓取→搬运→目标区松爪→稳定停留参照策略: `32/32` (`1.0000`)

### 3.3 擦拭 (`opengen_lab/task04_contact.py`)
- 保留原物理阈值不放宽:
  - `force_rmse_thresh_n = 1.45 N`（逐 tick 与等距分箱双均要求 `<= 1.45 N`）
  - `peak_force_limit_n = 15.5 N`
  - `contact_loss_rate <= 0.15`
  - `max_path_err <= 0.022 m`
- 新增反跳步与真实覆盖约束（零插值）:
  - 单步位移上限: `step_ds = |dx| / PAD_LEN <= 0.18` 且 `hypot(dx, dy) <= 0.18 * PAD_LEN + 0.012` (`~0.0552 m`，远高于 `1.33x` 速度模式正常单步位移 `~0.0295 m`)
  - 双向终点与界内约束: `min_s >= -0.05`、`max_s <= 1.06` 且 `|final_progress - 1.0| <= 0.06` (`0.94 <= final_progress <= 1.06`)
  - 等距空间分箱 (`n_bins = 8`, `[b/8, (b+1)/8)`): 仅记录真实离散采样时刻（含末步执行后状态），**禁止插值补分**。要求 `unobserved_bins == 0`、非凹槽期望接触分箱覆盖率 `contact_bin_coverage >= 0.875` (`>= 7/8`)、且各非凹槽有效分箱均满足峰值力约束与等权力 RMSE `<= 1.45 N`。
- 通过准则:
  - 一步跳 `1.01 * PAD_LEN`: `0/32`
  - 跳擦 / 抬爪漏擦中间分箱: `0/32`
  - 越界 (`s_end = 1.12`): `0/32`
  - 超峰 (`> 15.5 N`): `0/32`
  - 正常闭环参照 / Classical PI / Oracle: `cond1` `32/32` (`1.0000`)

## 4. 预算与停止条件
- 计算预算: 纯 CPU 单元测试与 `check_evidence.py`，预计 `< 15 min`。
- 停止条件: `python -m pytest -q` 全绿、`scripts/check_evidence.py --gate` 返回 `0` 且 `counterexamples: []`、原种子与新种子正反例均满足上表。若修改破坏既有基线测试或需改动 `open_gen/gen_model.py` 公开接口，立即暂停交回规划审查。
