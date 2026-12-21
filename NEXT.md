# OpenGen-Lab 研究交接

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
