# exp_007_timing — 异步多速率接触时序专项实验说明

**分支**: `research/exp007-colab-results`（基线 `e8a09c44b6887f13add777fdc4c6dc9d537d9a3f`）
**主报告**: [../../REPORT.md](../../REPORT.md)
**聚合结果**: [数据与复算](ARCHIVE.md)（21 个运行目录，含 2 个 10 种子合并基准，共 `390,000` 个优化步）
**Colab 生命周期**: [colab_lifecycle.json](colab_lifecycle.json)

---

## 模块与核验

| 文件 | 作用 |
| --- | --- |
| [audit_observations_and_rules.md](audit_observations_and_rules.md) | 审计 `gen_core.py`、`task04_contact.py`、`task05_unified.py` 中的观测复制、`int(round(40/80))==0`、`proprio_fast` 直通路径与手写规则 |
| [protocol.md](protocol.md) | 预注册实验协议（四时钟、因果延迟、四种表征与 `Classical_PI`、有效纠正定义与归因准则） |
| [physics_refinement_and_audit.json](physics_refinement_and_audit.json) | `100 Hz (10 ms)` vs `200 Hz (5 ms)` 动力学一致性（`progress` 差 `0.0`, `force_rmse` 差 `0.0185 N`, `peak_force` 差 `0.0 N`）与延迟步数映射核验 |
| `opengen_lab/async_contact_sim.py` | 同源四时钟异步仿真器（`t_sample`, `t_arrive`, `t_decide`, `t_execute`；`100 Hz` 力、`50 Hz` 本体、`20 Hz` 低频位置，绝无复制凑频，低频位置不冒充图像） |
| `scripts/run_exp007_timing.py` | 配对多种子 GPU 训练与批量评测入口（v3.1：支持统一物理回看时长 `--history-horizon-s`、精确 `200 Hz` `H=10` 动作块、无泄露 `100 Hz` `model.reflex` 残差训练与 `--clean-periodic-train`） |
| `scripts/summarize_exp007_timing.py` | 跨运行目录汇总脚本，计算配对差均值、标准差、95% Student-t 置信区间、胜率及算力账本 |
| `tests/test_exp007_timing_causality.py` | 覆盖 `40 ms = 4` 步、未来到达变异零输出差异、无观测复制与无年龄泄漏、20 ms 短脉冲 A 漏 B/C 捕获、100/200 Hz 一致性、分数相位无盲区、统一物理时长及 v3.1 `hz200`/无泄露 `ReflexHead` |

---

## 运行目录清单（`runs/`，均含 `summary.json` 与 `trials_raw.csv`）

| 目录 | 种子 | 步数 | 说明 |
| --- | --- | --- | --- |
| `pilot_s501_v1_diagnostic` | `501` | `1200` | 保留的 v1 诊断记录（含 [DIAGNOSTIC_NOTE.md](runs/pilot_s501_v1_diagnostic/DIAGNOSTIC_NOTE.md)） |
| `pilot_v2_s501` | `501` | `1500` | v2 修复后单种子测速与冒烟 |
| `core_5seeds_1800` | `501–505` | `1800` | 固定 token 上限（`A/B=24` vs `C/D=64`）核心 15 条件基准 |
| `regime_matrix_5seeds` / `regime_d160_5seeds` | `501–505` | ckpt | 固定上限 `40 ms` 5×4 矩阵（`C` 20/20）与 `160 ms` 3×3 边界矩阵 |
| `matched_dur060s_5seeds` + `matched_dur060s_seeds506_510` | `501–510` | `1800` | **主基准**：统一物理回看时长 `0.60 s`（10 配对种子，`A/B` 23 tok vs `C/D` 163 tok） |
| `clean_periodic_dur060s_5seeds` | `501–505` | `1800` | 洁净周期训练（无抖动/无丢包/零相移），测零样本 OOD 泛化 |
| `delay_curve_9pt_dur060s_5seeds` | `501–505` | ckpt | `0,20,40,60,80,120,160,200,240 ms` 九点精细延迟曲线（无反射） |
| `regime_matrix_dur060s_5seeds` + `regime_matrix_dur060s_seeds506_510` | `501–510` | ckpt | 统一 `0.60 s` `40 ms` 5×4 脉宽×丢包矩阵（10 配对种子，`C` 20/20） |
| `regime_d160_dur060s_5seeds` | `501–505` | ckpt | 统一 `0.60 s` `160 ms` 3×3 边界矩阵 |
| `regime_matrix_clean_5seeds` | `501–505` | ckpt | **关键因果对照**：洁净训练零样本测 `0%/15%/30%/45%` 丢包 |
| `hz200_dur060s_5seeds` | `501–505` | `1800` | `200 Hz (5 ms)` 触觉微脉冲（`H=10`，`C/D` 211 tok）负结果/边界 |
| `reflex_spinal_dur060s_5seeds` + `delay_curve_9pt_reflex_5seeds` | `501–505` | `1800`/ckpt | 纯学习无泄露 `100 Hz 0 ms` 脊髓 `model.reflex` 双时间尺度消融 |
| `matched_dur120s_5seeds` | `501–505` | `1800` | 统一物理时长 `1.20 s`（`A/B` 35 tok vs `C/D` 301 tok） |
| `budget_600_dur060s_5seeds` / `budget_3600_dur060s_5seeds` | `501–505` | `600`/`3600` | 优化预算缩放（与 `matched_dur060s_5seeds` `1800` 步配对） |
| `scale_small_dur060s_3seeds` / `scale_large_dur060s_3seeds` | `501–503` | `1800` | 骨干规模缩放（`1.18M` vs `2.08M` vs `3.49M`） |

---

## 可直接复制的复现命令

```bash
# 1. 本地单元/因果测试与判分门禁
python -m pytest -q
python -B -X utf8 scripts/check_evidence.py --gate

# 2. 主基准（统一 0.60s 物理回看时长，10 种子分两批）
python -B -X utf8 scripts/run_exp007_timing.py --device cuda --tag matched_dur060s_5seeds --mode core --history-horizon-s 0.60 --seeds 501,502,503,504,505 --train-episodes 260 --steps 1800 --batch-size 16 --eval-trials 24 --save-ckpt-dir ckpt_scratch/matched_dur060s_5seeds

# 3. 洁净周期训练零样本丢包对照
python -B -X utf8 scripts/run_exp007_timing.py --device cuda --tag clean_periodic_dur060s_5seeds --mode core --clean-periodic-train --history-horizon-s 0.60 --seeds 501,502,503,504,505 --train-episodes 260 --steps 1800 --batch-size 16 --eval-trials 24 --save-ckpt-dir ckpt_scratch/clean_periodic_dur060s_5seeds

# 4. 纯学习 100 Hz 脊髓 ReflexHead 消融
python -B -X utf8 scripts/run_exp007_timing.py --device cuda --tag reflex_spinal_dur060s_5seeds --mode core --enable-reflex --history-horizon-s 0.60 --seeds 501,502,503,504,505 --train-episodes 260 --steps 1800 --batch-size 16 --eval-trials 24

# 5. 重新汇总全部运行目录
python -B -X utf8 scripts/summarize_exp007_timing.py
```
