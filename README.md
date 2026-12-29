# OpenGen-Lab · Open-Gen 可证伪具身基础模型架构研究

默认研究分支为 `research/exp010-physical-time`，包含 Exp001–015 的代码和已归档结果。`main` 保留上游原版，供复现和比较。下一步工作见[研究交接](NEXT.md)。

| 最近实验 | 已完成的工作 | 证据 |
|---|---|---|
| [Exp015](exp015/NEXT.md) | A100 完成 17 种架构的初筛和 8 种架构的确认实验。Phase 2 完成后暂停，尚未开始扩模和反事实消融。 | [实验账本](exp015/evidence/ledger_exp015.jsonl) · [阶段状态](exp015/evidence/campaign_status.json) |
| [Exp014](exp014/reports/MORNING_DIGEST_EXP014.md) | A6000 完成首轮评分复核、运动学诊断、估计与控制解耦、同步基线对照。 | [实验章程](exp014/CHARTER_EXP014.md) · [证据目录](exp014/evidence/) |
| [Exp013](exp013/REPORT_EXP013.md) | 完成 60 个训练单元，覆盖机械臂闭环控制和跨动力学系统验证。 | [汇总](exp013/evidence/summary_exp013.json) |

[长期研究路线图](docs/OPEN_GEN_RESEARCH_ROADMAP.md) · [Exp012](exp012/REPORT_EXP012.md) · [Exp011B](exp011b/REPORT_EXP011B.md) · [Exp011](exp011_mve/REPORT_EXP011_MVE.md) · [Exp010](exp010/REPORT_EXP010_STAGE1.md) · [Exp009](exp009/README.md) · [Exp008](exp008/REPORT_EXP008.md) · [Exp007](REPORT.md)

---

## 一、项目定位与认知边界

本仓库基于开源社区的 [`kyegomez/Open-Gen`](https://github.com/kyegomez/Open-Gen)（上游初始提交 `394e12e`，完整保留于本仓库 `main` 分支），面向 Generalist AI 公开的 GEN 系列具身能力边界（GEN-0 / GEN-1 / GEN-1.5），开展**以可证伪对照实验为核心的长期底层架构研究**。

为保证科研严谨性，本项目严格区分四类认知状态（详见 [OPEN_GEN_RESEARCH_ROADMAP.md](docs/OPEN_GEN_RESEARCH_ROADMAP.md)）：

1. **`[官方公开事实]`**：Generalist AI 官方博客公开声明，及同行评议/预印本论文（如 *Chronos Policy*, arXiv:2610.13929v1）中明文给出的方法与数据。
2. **`[第三方架构推测]`**：上游 [open_gen/gen_model.py](open_gen/gen_model.py) 与 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 属于第三方反推重构，在本项目中明确作为 **`Hypothesis v0`**（待证伪假说集合），**不代表 Generalist AI 官方实现**。
3. **`[我方已有实测]`**：`Exp001–Exp015` 各已完成阶段实际运行并留存原始证据、哈希清单与审计局限的仿真实验结果（含负结果与评测更正）。
4. **`[待验证假说]`**：在 `Exp010` 及后续子课题中预注册、等待实验证伪的研究假说。

> **免责与范围声明**：本项目与 Generalist AI 无任何隶属关系。当前全部闭环结果均来自 2D/3D 仿真环境（含 MuJoCo Franka Emika Panda），**尚未验证真实视觉大规模迁移或物理真机部署**。原始 `open_gen/gen_model.py` 与 `Exp001–Exp009` 历史归档均保持零修改只读保护。

---

## 二、物理时间研究起点（Exp010，Stage 0–2）

> **When Does Physical Time Matter? Investigating Temporal Information in Asynchronous Robot Policies**
> Exp010 在 `research/exp010-physical-time` 上完成 Stage 0 纯 CPU 门禁、Exp009 全量 512 场景零训练复审与 H5 三重分离裁决，以及 Tier 1 全部 9 项解析孪生 `2M`/`32.7M` 417 runs 主实验，详见 [REPORT_EXP010_STAGE1.md](exp010/REPORT_EXP010_STAGE1.md)。后续机械臂闭环实验见 [Exp013](exp013/REPORT_EXP013.md)。

- **核心问题**：首先严格拆解原生异步多速率输入的收益究竟来自 **① 更多数据包密度**、**② 最新观测包龄（含各模态独立包龄）**、**③ 真实历史采样间隔**，还是 **④ 查询动作执行时间信息**。
- **关键设计**：
  - 优先修复 [exp009/README.md](exp009/README.md) 与源码审计查实的 6 项评测与探针缺陷（离线 256 窗口截断、封存到达通道覆写、S1 专家未记录 100 Hz 内环、闭环单标量执行、反事实端点保留与高维探针过拟合）；
  - 构造**时间必要配对孪生基准**（观测内容、顺序、token 数量完全相同，仅时间戳不同且最优动作必不同；先解析动力学、后 3D MuJoCo）；
  - 对标 *Chronos Policy*（不预判 `0.1–2.0 s` RoPE 优劣，纳入理论核分析与假说 H4 实证验证），以 **`32.7M` 为主力、`2M` 快速验证、`97.3M` 关键确认**，强制等步数与等 FLOPs 双算力对照；
  - 将 Exp009 Q4 界定为**待验证的时间信息利用退化现象**（假说 H5），逐一排查探针维度、非线性表征、欠训练与任务捷径等 6 个竞争解释；
  - 保留高频接触任务与同通道经典控制强基线，严格区分**动作轨迹频率 $f_{\text{traj}}$、策略推理频率 $f_{\text{inf}}$ 与闭环反馈频率 $f_{\text{fb}}$**。

详细方案见 [EXP010_PHYSICAL_TIME.md](docs/EXP010_PHYSICAL_TIME.md)、[EXP010_HYPOTHESIS_MATRIX.md](docs/EXP010_HYPOTHESIS_MATRIX.md) 与 [EXP010_BENCHMARK_SPEC.md](docs/EXP010_BENCHMARK_SPEC.md)。

---

## 三、研究演进归档（Exp001 → Exp010）

| 阶段 | 分支 | 核心实验内容 | 关键实测结论与诚实边界 | 入口文档 |
| --- | --- | --- | --- | --- |
| **Exp001–006** | `research/opengen-cpu-baseline` | 2D 符号选物、轨迹复现、连续经历原型、2D 接触力与统一模型基线 + Astra 架构/证据双审阅 | 建立 2D 反捷径基线；暴露评分漏洞、跨夹爪归因不清与统一模型画图掉点问题 | [experiments/README.md](experiments/README.md) · [Astra 审阅](experiments/ASTRA-EVIDENCE-REVIEW.zh.md) |
| **Exp007** | `research/exp007-colab-results` | `007A` 3 项评分反例修复；`007B` L4 `20 vs 10+10` 比特一致断点恢复；`390,000` 步 2D 多速率接触时序对照 | 10 配对种子下原生时间戳 `C` 在 14/15 条件均值最优（35 ms 抖动 + 35% 丢包 `C-D = -0.487 N`）；**边界**：`240 ms` 延迟反超（`+0.793 N`），接入 0 ms 脊髓反射后 `C` 相对 `A/B` 优势反转 | [REPORT.md](REPORT.md) · [ARCHIVE.md](experiments/exp_007_timing/ARCHIVE.md) |
| **Exp008** | `research/exp008-results` | `008A` L4 跨夹爪双零梯度诊断；Franka Panda 3D MuJoCo 资产与 `int64 ns` 四时钟数据（2,048 场景）；`10,920` 回合 3D 闭环 | 证实 `HypernetActionAdapter` 双零梯度死锁（未见 `-65°` 旋转完成率仍 `0%`，解析映射 `52.1%`）；3D 封存 5 种子上 `C` 在 4 组条件均排学习策略第一，但相对 `B/D` 未通过 Holm 校正，经典 PI 仍更好 | [exp008/REPORT_EXP008.md](exp008/REPORT_EXP008.md) · [exp008/COMPUTE.md](exp008/COMPUTE.md) |
| **Exp009** | `research/exp009-a6000-scaling` | 单卡 RTX A6000 12h Scaling（`2.08M / 17.3M / 32.7M / 97.3M`），累计 `161,850` 优化步、`23,980` 3D 闭环回合、`16,384` 独立场景 + 100 Hz 反射融合与 Q4 探针 | `240 ms` 下 `C` 跨四规模优于 `B`；`32.7M` 200 Hz 下 `D` 反超 `C`（`-0.606 N`）；100 Hz 快环显著降过载，但同通道快速 PI（`1.48–2.00 N`）仍领先。**重要更正**：见 [exp009/README.md](exp009/README.md)（原离线总分因 `min(256, cache.n)` 截断仅覆前 64 个常规 S1 场景；闭环另采 12 场景；`97.3M` 单步延迟 `53.42 ms` 超出 20 Hz 周期） | [exp009/README.md](exp009/README.md) · [exp009/REPORT_EXP009.md](exp009/REPORT_EXP009.md) |
| **Exp010** | `research/exp010-physical-time` *(当前默认)* | Stage 0 可替换框架 + Exp009 全量 512 场景零训练复审（172 检查点）+ H5 补测 + Tier 1 9 项解析孪生 `2M/32.7M` 417 runs（`523,600` A6000 步） | **Stage 0–2 全部收口**：① H1 9/9 任务 $p_{\text{holm}}<0.0001$（`0.02–0.16x` vs `index_pos` `1.07–1.15x`）；② H2 证伪 `OpenGen-v0` 主干读出瓶颈（`T3a` `0.08x` vs `2.48x`，`T3b` `CF-5b=0.0000`）；③ H4 证实 Chronos `0.1–2.0 s` RoPE 在 `5–25 ms (100%)` 与 `1–5 s (98%)` 均有效且与宽频带无显著差；④ H5 证伪大模型固有时间坍缩（时间必要任务 `32.7M` 探针 `0.98–1.00`，Exp009 Q4 源于 40 ms 冗余捷径×短预算） | [REPORT_EXP010_STAGE1.md](exp010/REPORT_EXP010_STAGE1.md) · [EXP010_PHYSICAL_TIME.md](docs/EXP010_PHYSICAL_TIME.md) |

---

## 四、Exp009 阶段性关键图表（含口径注记）

> **口径提示**：以下图表为 Exp009 原始归档产物（按历史记录保留）。其中离线子图受 `min(256, cache.n)` 截断限制，不能外推至全部 512 场景；快环对比存在通道差异。详细复核见 [exp009/README.md](exp009/README.md)。

| 同步 (`B`/`B_iso`) vs 异步 (`C`) vs 抹除间隔 (`D`) | 20 Hz 瓶颈归因与 100 Hz 快环融合 |
| :---: | :---: |
| ![Exp009 Figure 3](exp009/figures/fig3_sync_vs_async_architecture.png) | ![Exp009 Figure 6](exp009/figures/fig6_failure_analysis_and_reflex_fusion.png) |

---

## 五、仓库结构与分支说明

```text
Open-Gen/
├── open_gen/                  # [只读] 上游 kyegomez/Open-Gen 实现（本项目中视为 Hypothesis v0）
├── docs/                      # 上游架构分析 + 本项目长期路线图与 Exp010 设计文档
│   ├── ARCHITECTURE.md        #   上游架构推测与 §14 潜在错误清单
│   ├── OPEN_GEN_RESEARCH_ROADMAP.md
│   ├── EXP010_PHYSICAL_TIME.md
│   ├── EXP010_HYPOTHESIS_MATRIX.md
│   └── EXP010_BENCHMARK_SPEC.md
├── opengen_lab/               # Exp001–007 二维物理仿真、桥接层与异步接触仿真
├── experiments/               # [只读] Exp001–007 实验证据、CSV 与 Astra 审阅
├── exp008/                    # [只读] Exp008 Franka Panda 3D MuJoCo 资产、L4 证据与门禁脚本
├── exp009/                    # [只读] Exp009 RTX A6000 Scaling 证据、图表与 README.md 复核
├── exp010/                    # Exp010 物理时间可证伪研究框架（Stage 0 代码、单测与门禁证据）
├── exp011_mve/                # Exp011 最小验证实验
├── exp011b/                   # Exp011B 因果复核
├── data001/                   # 数据生成与评测支持
├── exp012/                    # 机制验证
├── exp013/                    # 机械臂闭环与跨系统验证
├── exp014/                    # A6000 诊断实验和首轮结果
├── exp015/                    # A100 架构筛选和多种子确认
├── tests/                     # Exp007 回归与防作弊单元测试
└── NEXT.md                    # 按时间顺序维护的跨轮研究交接
```

**分支与归档**

- `main`：与上游 `kyegomez/Open-Gen` (`394e12e`) 保持完全一致，不改写；
- `research/opengen-cpu-baseline` → `research/exp007-colab-results` → `research/exp008-3d-timing` → `research/exp008-results` → `research/exp009-a6000-scaling` → `research/exp010-physical-time`（默认研究分支）。
- `research/exp014-diagnosis` 和 `research/exp015-a100-architecture-swarm` 从 Exp013 的 `a362867` 分出，现已合回默认研究分支。`research/capability-codesign` 的设计记录保留在 [NEXT.md](NEXT.md) 中。

---

## 六、离线复核与回归测试（无需 GPU）

```bash
# 1. 核验 Exp008 公开交付与 SHA-256 清单（97 项哈希 + 确认集聚合断言）
python exp008/scripts/verify_release.py

# 2. 核验 Exp009 本地归档 SHA-256（44 项）
python -c "import hashlib, pathlib; bad=[n for l in pathlib.Path('exp009/SHA256SUMS.txt').read_text().splitlines() if l.strip() for s,n in [l.split(maxsplit=1)] if hashlib.sha256(pathlib.Path(n).read_bytes()).hexdigest()!=s]; assert not bad, bad; print('PASS: 44/44 Exp009 SHA-256 verified')"

# 3. 运行 Exp010 Stage 0 单元测试与纯 CPU 门禁（31 项单测 + Oracle/CF/探针校准）
python -m pytest -v exp010/tests
python exp010/scripts/stage0_gate.py

# 4. 运行 Exp007 防作弊门禁与单元测试（需 PyTorch >= 2.1, pytest >= 8.0）
python -m pytest -q tests
python -B -X utf8 scripts/check_evidence.py --gate
```

---

## 七、上游基准说明（Upstream `kyegomez/Open-Gen` · `Hypothesis v0`）

原始 `open_gen` 包来自 [`kyegomez/Open-Gen`](https://github.com/kyegomez/Open-Gen)（Apache-2.0），仅依赖 PyTorch，可用于快速构造对比基准：

```python
import torch
from open_gen.gen_model import GenConfig, GenModel, make_dummy_batch

model = GenModel(GenConfig.debug())
batch = make_dummy_batch(model.cfg, batch_size=2)
out = model(batch)
losses = model.compute_loss(batch, out)
losses.total.backward()
```

完整上游设计推理与参考文献列表请见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) 与 `main` 分支原始 `README.md`。

### 核心参考文献

- Generalist Team. *GEN-0 / GEN-1 / GEN-1.5 / Towards Machines with a Thousand Hands*. Generalist AI Blog, 2025–2026.
- Changhao Wang, Jaden Clark, Shuran Song. *Chronos Policy: Learning Robot Policies on Physical Time*. arXiv:2610.13929, 2026.
- Kevin Black, Manuel Y. Galliker, Sergey Levine. *Real-Time Execution of Action Chunking Flow Policies (RTC)*. NeurIPS 2026 / arXiv:2506.07339.
- Yaron Lipman et al. *Flow Matching for Generative Modeling*. ICLR 2023.
- Jianlin Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. Neurocomputing, 2024.
