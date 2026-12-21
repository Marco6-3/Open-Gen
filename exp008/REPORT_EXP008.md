> 云端历史快照。700 CU 是当时脚本的配置值，不能作为后续消费授权。所有 Panda 结果均来自 MuJoCo 仿真。私有 ID 已移除。

# Open-Gen Exp008 执行总报告（三维接触、异步多速率数据、L4 实测与跨夹爪迁移）

- **代码基线**：`0c4bf2b04b3dbe06163438cbd128b93260e23f0e`（`research/exp007-colab-results`）
- **补充任务书**：`a60d6750380a94a352be20d500436e8607977d1c`（`research/exp008-3d-timing`，新增 `EXP008.md`）
- **工作分支**：`research/exp008-3d-timing-cpu`（仅在 `exp008/` 新增代码与证据；`001–007`、`open_gen/gen_model.py` 与 `opengen_lab/` 零改动；未执行公开 `git push`）
- **截止时间**：北京时间 `2026-12-24 21:48`（UTC `2026-12-24T13:48:00Z`；第 88 小时停止申请新卡：`2026-12-24T05:48:00Z`）
- **预算与云端队列实时状态**（`2026-12-21T12:05:00Z`，**云端已安全收尾移交本地桌面端**）：
  - 总预算上限 **`700 CU`**（预留 10% = `70 CU` 收尾，可用 `630 CU`），云端实际估算消耗 **`5.6833 CU`**（剩余可用约 `624.32 CU`；按隐私规范不披露私有账户余额与会话明细）。
  - 当前 **`Active assignments: 0`**、消耗率 **`0.00/hr`**、`No active sessions found on server`。
  - **独立调度进程**（`tmux -L exp008`）：`gpu`（L4）与 `big_watcher`（大卡队列）均已干净停止（`no server running`），`queue/state.json` 已加锁封存为 `stopped_handed_to_local_desktop`。第 6–9 次大卡单卡尝试（`H100` / `A100` / `G4` / `H100`）均返回 `HTTP 503` 后，按用户决定停止云端排队，改由用户本地桌面端 `Colab-GPU`（`agy-colab`）抢卡并直接执行下方打包好的 4 阶段脚本。

---

## 一、核心结论摘要（严格基于实测证据，完整保留负结果）

1. **基线回归与工程门禁全部通过**：`007` 基线 `28/28` 测试通过、`scripts/check_evidence.py --gate` 返回 `0`（`counterexamples: []`）；`exp008/tests` 全部 **`30/30`** 测试通过（MJCF 物理校准 `5`、`robomimic` 防伪造 `2`、严格因果/`D2`/`E` `4`、模拟 CLI 编排器 `7`、`queue_l4` `1`、`drive_backup`+`queue_big`+真实 `.pt` 恢复+`xxl_100m` 双优化器因果预训练恢复 `11`）；`ruff check --select F,I,E9`（排除未改动的 `test_queue_l4.py`）零错误。
2. **GPU & CPU 断点恢复达比特级一致 + 真实 `.pt` 权重跨设备恢复验收**：
   - `CPU` 与 `NVIDIA L4`（`22563.1 MiB`, `torch 2.14.1+cu130`, `cuda 13.0`）上的 `2.08M`（`medium`）`20 vs 10+10` 子进程断点恢复均达成 `max_final_param_abs_diff = 0.0`、`max_step_loss_abs_diff = 0.0`、`bit_exact = true`（[resume_20_vs_10plus10_gpu.json](evidence/l4_results/resume_20_vs_10plus10_gpu.json)）。
   - 三份真实 `2.08M` 训练权重（`model_state_dict` + `AdamW` 动量）已持久化至 Drive `OpenGen-Research/Exp008_20261220`（`[private]`）并经独立下载 SHA-256 复核；两份主权重在全新 CPU 子进程从 Drive 下载件完成恢复与续训 1 步验收（详见第三节）。
3. **三维 MuJoCo Franka Emika Panda 资产、物理校准与数据集**：
   - 固定 `mujoco_menagerie/franka_emika_panda` 提交 `c78175e250ba36b0c131b8886bdce64eb77bb22a`（Apache-2.0，80 文件哈希归档）。**声明**：`8/14/17/25 mm` 参数化指垫为合成几何敏感性基准（保持滑移行程、`tendon split`、`actuator8` 和 `y_inner=0.0` 严格不变），不声称复现特定商用实体夹爪。
   - `S1` dev-50 **`50 / 50`**，`S2` dev-50 **`45 / 50`**（5 例困难失败保留于 `exp008/cloud_s2/s2_failed_scenes.json` 及 `replays/*.gif|*.png`）；防作弊 `S1` 跳过 / `S2` 不松爪均为 **`0 / 5`**；`1 ms vs 0.5 ms` `|ΔRMSE|` 为 `S1 = 0.1127 N`、`S2 = 0.0036 N`。
   - `stage1_256`（`256/256`, `12.37 min`, `issues: []`）→ `stage2_2048`（`2,048` 独立场景, `98.99 min`, `1,976` 监督可用 / `72` 失败保留, `issues: []`, `S1=100.0%`, `S2 pad_8mm=87.56% < pad_14mm_heldout=95.93% < pad_25mm=97.56%`）+ `hz200_eval`（`32` 条）+ EGL `64×64×3` RGB（`24` 帧，延迟 `55.0 ms`）。
   - `robomimic` Lift-PH `low_dim`（MIT, 200 demos / 9,666 steps, 20 Hz）严守 `force_valid=False, native_clock_present=False`（单测验证伪造力觉或混池抛出 `ValueError`）；`tiny` BC 损失 `0.1393 -> 0.0134`。
4. **L4 实测 `008A`：`2.08M` Draw2D `48` 样本正反笔顺 + 跨夹爪迁移**（`exp008/evidence/l4_results/exp008a_draw2d_48.json/.csv`，实测 **`14,400` GPU 训练步**，`2034.2s`，配对种子 `501–503`）：
   - 双步梯度实证：`double_zero` 下 `to_down/to_up` 梯度持续为 `0.0`（分支死锁），单侧 `to_down_random_0p02` 第 0 步恒等（`0.0`），第 1/2 步激活（`to_up=1.6326`, `to_down=0.0586`）。
   - 48 样本配对均值（完成率 / 笔顺准确率 / 路径 RMSE m）：

| 变体 | `default` (`learned`) | `default` (`analytic`) | `unseen_skew32` (`learned`) | `unseen_skew32` (`analytic`) | `unseen_ext_inv65` (`learned`) | `unseen_ext_inv65` (`analytic`) |
| --- | --- | --- | --- | --- | --- | --- |
| `specialist_default` | `51.39% / 98.61% / 0.0501` | `52.08% / 98.61% / 0.0499` | `2.78% / 79.17% / 0.0946` | `52.08% / 98.61% / 0.0499` | `0.00% / 6.94% / 0.2370` | **`52.08% / 98.61% / 0.0502`** |
| `unified_default_only` | `4.86% / 51.39% / 0.1151` | `4.86% / 51.39% / 0.1136` | `1.39% / 36.11% / 0.1375` | `4.86% / 51.39% / 0.1139` | `0.00% / 11.11% / 0.2389` | `4.86% / 52.08% / 0.1134` |
| `unified_double_zero` | `1.39% / 51.39% / 0.1304` | `1.39% / 51.39% / 0.1262` | `0.00% / 37.50% / 0.1446` | `0.69% / 50.00% / 0.1288` | `0.00% / 15.97% / 0.1906` | `1.39% / 59.72% / 0.1198` |
| `unified_to_down_rand` | **`4.17% / 59.03% / 0.1078`** | `4.17% / 59.03% / 0.1075` | **`2.08% / 36.81% / 0.1246`** | `2.08% / 59.03% / 0.1083` | **`0.00% / 37.50% / 0.1323`** | `2.78% / 60.42% / 0.1054` |

   - **核心发现**：`unified_to_down_rand` 在部分指标上优于死锁基线 `unified_double_zero`（未见 `-65°` 反向夹爪笔顺 `15.97% -> 37.50%`，RMSE `0.1906 -> 0.1323 m`）；但在极端未见旋转下，已知参数 `analytic_inverse` 仍大幅领先学习适配（`52.08% / 98.61%` vs `0.00% / 6.94%`）。
5. **L4 实测 `008C/D/E`：`2.08M` 三维仿真 Panda MuJoCo `5+5` 种子主实验**（`exp008/evidence/l4_results/exp008_mujoco3d_summary.json` & `.csv`，实测 **`21,000` GPU 训练步**、`stage2_2048` 训练集严格隔离、**`10,920` 条三维仿真闭环试次**，`200 Hz` IK / `1 ms` 物理）：
   - **算力与 L4 CUDA 单查询延迟**：`14-tok`（`A/B/E`）**`10.030M MACs`**（trunk `6.344M`）, `p50=24.109 ms / p95=25.476 ms` vs `114-tok`（`C/D/D2`）**`64.097M MACs`**（trunk `60.411M`）, `p50=24.125 ms / p95=24.374 ms`（**总 MACs 降 `6.4×`、主干 MACs 降 `9.5×`**；`bs=1` 下 4 步 Euler 核启动占主导故端到端延迟接近）。
   - **开发集 `501–505`（`dev_seen`）核心结果（N，越低越好）**：
     - 主异步 `delay_40ms_jitter35ms_drop35pct`：`PI=2.2278`, **`E=4.6452`**, `B=4.7035`, `A=4.8107`, `C=4.9280`, `D2=5.0029`, `D=5.0059`（`C-D=-0.0780, 3/5, p_holm=0.913`；`C-B=+0.2245, 2/5, p_holm=0.913`；`C-D2=-0.0750, 3/5`；`E-C=-0.2828, 4/5`）。
     - `delay_240ms`：`PI=2.6426`, `C=4.3894`, `D=4.4733`, `A=4.5127`, `E=4.5194`, `D2=4.5229`, `B=4.6138`（`C-D=-0.0839, 4/5, p_holm=0.756`；`C-B=-0.2244, 3/5, p_holm=0.756`）。
   - **封存确认集 `601–605`（`heldout_extrap`，冻结后一次性打开）**：

| 条件 | `PI` | `A` | `B` | **`C`** | `D` | `D2` | `E` | `C-D`（胜率 / `p_holm`） | `C-B`（胜率 / `p_holm`） | `C-D2`（探索） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `delay_40ms` | `2.4661` | `5.2290` | `4.8247` | **`4.7456`** | `4.9910` | `4.8433` | `4.8634` | `-0.2454` (`4/5`, `0.404`) | `-0.0791` (`2/5`, `0.853`) | `-0.0976` (`4/5`) |
| `delay_40ms_jitter35ms_drop35pct` | `2.6691` | `5.2221` | `4.8931` | **`4.8521`** | `5.0503` | `5.0298` | `4.9102` | `-0.1982` (`4/5`, `0.633`) | `-0.0410` (`3/5`, `0.909`) | `-0.1777` (`4/5`) |
| `delay_240ms` | `3.0341` | `5.1875` | `5.4323` | **`4.5570`** | `4.6916` | `4.6613` | `4.9273` | `-0.1346` (`4/5`, `0.496`) | `-0.8753` (`4/5`, `0.097`) | `-0.1043` (`3/5`) |
| `hz200_delay40ms_j25_d25` | `2.5479` | `5.2248` | `4.8522` | **`4.7227`** | `5.0095` | `4.9448` | `4.8494` | `-0.2868` (`4/5`, `0.152`) | `-0.1295` (`2/5`, `0.787`) | `-0.2221` (`4/5`) |

   - **诚实统计判定**：在预注册 `n=5` Holm 校正阈值（`p_holm < 0.05`）下，**`C-D` 与 `C-B` 均未达到统计显著性**，且经典 `PI`（`2.47–3.03 N`）仍远优于全部学习策略；但值得关注的是在封存外推集的全部 4 组条件下，**`C` 均在 6 种学习策略中排名第一，且对 `D` 和 `D2` 呈一致方向优势（`4/5` 胜，`C-D` 差值 `-0.135` 至 `-0.287 N`；`240 ms` 下 `C-B = -0.8753 N, p_raw = 0.048, p_holm = 0.097`）**。
   - **解耦高频脊髓反射延迟因子（严禁混入主干收益，`n=12`）**：`0 ms -> 1.2855 N (unresp=11.25%, p50=150ms, p95=350ms)` | `10 ms -> 1.4451 N (18.61%, 150ms, 352.5ms)` | `20 ms -> 1.4487 N (21.81%, 175ms, 412.5ms)`。
   - **S2 异步几何迁移矩阵（`n=6`/格，`delay_40ms_jitter35ms_drop35pct`）**：`seen 8mm 83.33% (31.45 mm)` / `heldout 14mm 100.0% (19.82 mm)` / `seen 25mm 100.0% (16.61 mm)` / `heldout_extrap 8mm 66.67% (38.95 mm)` / `heldout_extrap 25mm 100.0% (20.59 mm)`。
6. **CPU 前期 `15,120` 条校准闭环负结果对照**：`small`（`1.18M`, `100` 步）下未出现 `C` 优势（确认集 `C-D=+0.054 N, p_holm=0.806`；详见 `exp008/evidence/exp008_cpu_full_summary.json`）。

---

## 二、故障根因与修复记录

| 阶段 | 故障 | 根因与修复 |
| --- | --- | --- |
| L4 Attempt 1–3 | `HTTP 503` 容量短缺 | 严格按 `15 -> 30 -> 60 min` 退避至 `16:17:34Z`，零空占 |
| L4 Attempt 4 | 内核静默 30s `TimeoutError`（`88.8s` 后自动释放） | `colab exec` 默认 `--timeout 30`；改为全部 `exec` 显式 `--timeout 600` 并拆分为 14 个增量回传阶段（提交 `dca1a13`） |
| 代码审计 | `xl_15m` 构造 `TypeError`、`GenBatch` 属性缺失 | 改用 `dataclasses.replace` 修复 `xl_15m = 17,302,968` / `xl_30m = 32,684,856` 参数；改按 `dataclasses.fields(GenBatch)` 无损序列化 |
| Drive 收尾 | 共享项目 `403 RATE_LIMIT_EXCEEDED` | 安全闸门拦截 `l4_backup_or_restore_failed`（未开大卡）；新增非整分钟 `73s` 二次重试并通过下载 SHA-256 复核解锁 |
| Big-GPU Attempt 6–9 | 单卡 `H100` / `A100` / `G4` / `H100` 返回 `HTTP 503` | 遵守单卡纪律并退避 `7200s`（至 `12:01:09Z`）；按用户决策停止云端排队，改由本地桌面端 `Colab-GPU` 抢卡并执行打包好的 4 阶段脚本 |

---

## 三、Google Drive 持久备份与真实 `.pt` 权重恢复凭证

目标目录：`OpenGen-Research/Exp008_20261220`（ID **`[private]`**；未触碰用户并发备份的 `exp008_evidence_bundle.tar.gz` 与 `resume_20_vs_10plus10_gpu.json`；未改动共享权限）。

| 文件名 | 大小 | Drive 文件 ID | SHA-256（下载复核通过） | 新子进程恢复验收 |
| --- | --- | --- | --- | --- |
| `exp008_report_l4_verified_v1.md` | `12,750 B` | `[private]` | `2ed67b67b6881727c7fff82b05348b77e95ab6ae26b7121a0abd0b122223892e` | L4 阶段总报告存档（SHA-256 复核） |
| `l4_real_ckpt_008a_todown_seed501_v1.pt` | `25,163,208 B` | `[private]` | `cc5826477e7e99f9b60e77d5d42bc8fe5e564e02cf235c4027fa21603bf075e8` | `1500->1501` (`diff=1e-06`, `loss=0.077871`, `upd_l2=0.23946`) |
| `l4_real_ckpt_mujoco3d_C_seed501_step0175_v1.pt` | `25,352,144 B` | `[private]` | `66ef5f53c7a5e2bfa34ee11d3b4d769adcf9e2a79660b8bc7a090a8f8ab2cb8a` | 里程碑权重已核验存档 |
| `l4_real_ckpt_mujoco3d_C_seed501_step0350_v1.pt` | `25,352,144 B` | `[private]` | `91ef456142688cbfcb167e627440a6ce716bb6d23573218bf2614d217920ba95` | **`350->351` (`diff=0.0`, `loss=0.001498`, `upd_l2=0.101249`)** |
| `l4_results_report_v1.tar.gz` | `30,246 B` | `[private]` | `0103c63eb71531dd112d395be515b4a76b76015ae186c714c7fd3d595cad247b` | 下载校验一致（`deduplicated=true`） |
| `real_ckpt_drive_restore_proof_v1.json` | `747 B` | `[private]` | `921ac89c6a2dbd2b2677808effec040deec16e730f3c3aa76ae70876f42508f7` | 恢复门禁凭证 |


## 四、后续执行

见 [双平台执行方案](COMPUTE.md)。原始交付包校验值见 [PRIVATE_SHA256SUMS.txt](PRIVATE_SHA256SUMS.txt)。
