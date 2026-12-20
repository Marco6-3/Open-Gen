# exp_007_eval_gpu — 007A 判分可信修复与 007B 四任务 GPU 训练恢复验证

**分支**: `research/exp007-colab-results`（基线 `e8a09c44b6887f13add777fdc4c6dc9d537d9a3f`）
**设备**: Google Colab `<run-id>` — `NVIDIA L4` (23034 MiB, CUDA 13.0, PyTorch `2.14.1+cu130`)

> **范围声明**: 本目录仅验证评测可靠性（007A）与单卡训练/子进程断点恢复链路（007B）。20 步开发集闭环评测**仅验证执行路径可用，不用于宣称策略学习效果**。

---

## 007A：三个评分反例复现、修复与门禁

- **预注册协议**: [protocol.md](protocol.md)
- **修前证据**: [check_evidence_before.json](check_evidence_before.json)（3 个反例均复现，退出码 `1`）
- **修后证据**: [check_evidence_after.json](check_evidence_after.json)（`counterexamples: []`，退出码 `0`）
- **新种子复核**: [exp007a_fresh_seeds_verification.json](exp007a_fresh_seeds_verification.json)（种子 `66101–66103`, `77222`, `314260`）
- **回归测试**: `tests/test_exp007a_scoring_integrity.py`

| 反例与修复位置 | 修前 | 修后门禁结果 | 关键修复内容 |
| --- | --- | --- | --- |
| 连续目标仅选横坐标绝对值更大物体 (`opengen_lab/task03_experiences.py`) | 三个种子各 `48/48` | 固定几何规则各 `24/48`（`66001–66003`），正确读取示范参照 `48/48` | 构造 24 对完全相同的当前输入配反向示范，对称采样 `\|x\|`，分开统计首步方向、切换与完整轨迹 |
| 抓放一直闭爪 (`opengen_lab/task02_trajectories.py`, `opengen_lab/task05_unified.py`) | 单段 `32/32` | 闭爪策略 `0/32`（`77111`），合法放置通过 | 两处共用 `run_pick_place_rollout`，强制验证正确抓取、无提前掉落、目标区松爪、释放后 `>=2` 步停留且不提前 `break` |
| 擦拭第一步走完 `101%` 后静止 (`opengen_lab/task04_contact.py`) | `32/32` | 跳步策略 `0/32`（`314159`），正常擦拭通过 | 限制 `max_step_ds <= 0.18`、双向终点误差 `\|s_end - 1.0\| <= 0.06`、边界 `[-0.05, 1.06]`，8 等距区间无插值真实接触覆盖与等距 RMSE |

---

## 007B：四任务真实 GPU 训练与 20 vs 10+10 子进程断点恢复

- **实现**: `opengen_lab/train_007b.py`、`scripts/train_007b_multitask.py`、`tests/test_exp007b_train_resume.py`
- **环境与冒烟**: [gpu_env.json](gpu_env.json)、[cuda_smoke.json](cuda_smoke.json)（FP32，峰值显存 `83.24 MiB`，无静默回落 CPU）
- **断点一致性报告**: [run_007b/resume_diff_report.json](run_007b/resume_diff_report.json)
- **刷新后开发集路径评测**: [run_007b/dev_eval_20step.json](run_007b/dev_eval_20step.json)（修复 `c67bea6` 的 `task02_draw` `'completed'` 键名后零报错）
- **逐步骤日志**: `run_007b/steps_continuous_20.jsonl`、`steps_part1_10.jsonl`、`steps_part2_10.jsonl`
- **BF16 单测**: [run_007b_bf16/summary_bf16.json](run_007b_bf16/summary_bf16.json)

关键指标（`medium` `2,077,960` 参数，FP32，`horizon=4`，`seed=501`，`batch=4`，轮换 `task01 → task02_draw → task02_pp → task02_pp → task04_wipe`）：

| 指标 | 结果 |
| --- | --- |
| 各任务更新次数 (`20` 步) | `task01: 4`, `task02_draw: 4`, `task02_pp: 8`, `task04_wipe: 4` |
| 样本顺序 / 夹爪顺序完全一致 | `sample_order_exact: true`, `gripper_order_exact: true` |
| `max_lr_abs_diff` / `max_loss_abs_diff` / `max_grad_norm_abs_diff` | `0.0` / `0.0` / `0.0` |
| `max_final_param_abs_diff` (全部 `2,077,960` 参数) | **`0.0`**（容差 `1e-5`） |
| 损失 / 梯度全部有限 | `true` / `true`（末步损失 `0.168598`，梯度范数 `2.891845`） |
| 峰值显存（allocated / reserved） | `113.401 MiB` / `128.0 MiB` |
| 预热后同步吞吐 | `18.064 steps/s`（`72.256 samples/s`，`0.055359 s/step`） |
| 20 步开发集路径检查（非学习结论） | `task01: 5/8`, `task02_draw: 0/4`（CPU helper 无报错）, `task02_pp: 0/8`, `task04_wipe: 0/4` |

---

## 可直接复制的复现命令

```bash
python -m pytest -q
python -B -X utf8 scripts/check_evidence.py
python -B -X utf8 scripts/check_evidence.py --gate
python -B -X utf8 scripts/check_evidence.py --cuda-smoke
python -B -X utf8 scripts/train_007b_multitask.py --device cuda --compare-resume --run-eval --steps 20 --batch-size 4 --seed 501 --out-dir experiments/exp_007_eval_gpu/run_007b
```
