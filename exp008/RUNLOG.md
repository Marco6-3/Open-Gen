# Open-Gen Exp008 运行日志（RUNLOG）

## 2026-12-20T14:03:00Z | 初始化与资产准备
- **基线校验**：克隆 `Marco6-3/Open-Gen`，校验 `origin/research/exp007-colab-results = 0c4bf2b04b3dbe06163438cbd128b93260e23f0e`，`origin/research/exp008-3d-timing = a60d6750380a94a352be20d500436e8607977d1c`（含 `EXP008.md`），创建本地分支 `research/exp008-3d-timing-cpu`（不推送）。
- **环境锁定**：`/home/antigravity/.venv`（`torch==2.16.0+cpu`, `mujoco==4.2.0`, `open-moonvit==0.2.0`, `h5py==3.16.0`, `scipy==1.18.1`, `numpy==2.5.5`, `pytest==9.2.0`, `ruff==0.17.8`），验证 `MUJOCO_GL=egl` 离屏渲染正常。
- **外部资产**：
  - `google-deepmind/mujoco_menagerie/franka_emika_panda` 固定提交 `c78175e250ba36b0c131b8886bdce64eb77bb22a`（80 个文件 SHA-256 记录于 `exp008/assets/menagerie_manifest.json`）。
  - `robomimic` 官方 `v1.5/lift/ph/low_dim_v15.hdf5`（21 MB, SHA-256 `2067777cb8b532e9263dd09fd6448c41cc31224bb27be4a3b734010ae13eb540`, MIT, 200 demos / 9,666 steps, 20 Hz, 无力觉、无原生时间戳）。
- **007 基线回归**：`pytest -q` `28 passed`（102.19s），`check_evidence.py --gate` 返回 `0`（`counterexamples: []`）。

## 2026-12-20T14:27:45Z | 授权核验、3D 准入门禁通过与 L4 首次 503 退避
- **授权与 GPU**：`~/exp008-auth/colab8` 已核验无警告（`Version: 0.8.1`，余额充足覆盖 `400 CU` 上限，按隐私约定不在仓库公开余额与会话明细）；首次 `exp008-l4` 申请返回 `HTTP 503` 容量短缺，按协议退避 `15 分钟`（下次最早申请 `2026-12-20T14:39:02Z`），当前活动会话 `0`、消耗 `0.0 CU`。注：`create_trigger` 在当前会话权限下返回 `unauthorized_client`，已如实记录，不伪造无人值守长驻。
- **已完成门禁与测试**：
  - `S1` dev-50：`50 / 50` 可解；`S2` dev-50：`45 / 50` 可解（5 个失败例保留于 `exp008/cloud_s2/s2_failed_scenes.json`，其中 `pad_8mm` 4 例、`pad_25mm` 1 例）；
  - 防作弊门禁：`S1` 跳过擦拭 `0 / 5`，`S2` 全程不松爪 `0 / 5`；
  - 步长一致性：`1ms vs 0.5ms` 平均 `|ΔRMSE|` 在 `S1` 为 `0.1127 N`，`S2` 为 `0.0036 N`；
  - `robomimic` Lift-PH `low_dim`：缺失力觉与时钟保持掩码（`force_valid=False, native_clock_present=False`），`tiny` BC 损失 `0.1393 -> 0.0134`；
  - `2.08M` 子进程断点恢复（CPU）：`20 vs 10+10` 达成 `max_final_param_abs_diff = 0.0`、`bit_exact = true`；
  - `exp008/tests` 全部 `18 / 18` 通过；`ruff check --select F,I,E9 exp008` 零错误。
- **已完成**：
  - `stage1_256`（`256/256`, `12.37 min`, `issues: []`）→ `stage2_2048`（`2,048` 场景, `98.99 min`, `1,976` 监督可用, `72` 失败例保留, `issues: []`, `S1=100.0%`, `S2 pad_8mm=87.56% < pad_14mm_heldout=95.93% < pad_25mm=97.56%`）+ `hz200_eval`（`32` 条）+ EGL `64x64x3` RGB 流（`24` 帧）。
  - 对齐柔顺头 `finger_grasped_tool` 对比：`flange` `0.76–1.09 N (3/3)` vs `grasped` `1.96–2.50 N`。
  - `S2` 三维几何迁移矩阵（`n=12`/格）：`seen 8mm 83.3% (31.07 mm)` / `heldout 14mm 100.0% (21.60 mm)` / `seen 25mm 91.7% (19.71 mm)`；`heldout_extrap` 低摩擦+大偏航下 `8mm 66.7% (44.77 mm)` vs `25mm 100.0% (24.32 mm)`。
  - `008A` `2.08M` 双步梯度与极性实证：`double_zero` 梯度死锁、`to_down_random_0p02` 双分支激活、`pad_25mm` 极性 `+1` 成功 vs `-1` 失败。
  - `5+5` 种子 `15,120` 条校准闭环（`small`, `100` 步）：开发集/确认集均由 `PI` 最强（`2.13/2.06 N`），`C` 未显著优于 `D/B`（负结果已如实报告）；真实三维 Panda MuJoCo `stage2_2048` 外推闭环（`90` 步）：`E`（`14-tok`, `6.2x` 更低 MACs）在三组条件均列学习策略最优（`4.599 N` on primary）。
  - L4 第 2/3 次申请（`14:43:00Z`, `15:17:34Z`）均返回 `HTTP 503`，已按 `30 -> 60 min` 退避至 `2026-12-20T16:17:34Z` 并核验 `Active assignments: 0`, `Usage rate: 0.00/hr`。
  - 最终门禁：`007` 基线 `28 passed` + `check_evidence.py --gate` 返回 `0`（`counterexamples: []`），`exp008/tests` `18 passed`，`ruff check --select F,I,E9 exp008` 零错误。
- **2026-12-20T15:38:40Z | 快速 `008A` Draw2D `48` 样本并行分片完成**：`task-344` 默认多线程超时后，改为 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` 3 种子（`501–503`）并行分片（`task-391`）约 4 分钟完成，落盘 `exp008/evidence/exp008a_draw2d_48.json/.csv`。轻量欠训练预算（`small`, `bs=8`, `unified=40/draw=20`）下全部变体完成率 `0.0`、`stroke_order_acc` `0.0000–0.0347`；`learned_adapter` 路径 RMSE 上 `unified_to_down_rand` 为 `0.2101–0.2331 m`，低于 `unified_double_zero`（`0.2474–0.2880 m`）。完整 `2.08M` `3,000/600` 步已就绪待 L4 恢复后执行。
- **收尾与归档**：生成 `exp008/SHA256SUMS.txt`，本地提交分支 `research/exp008-3d-timing-cpu`（`ca5544005ccd6a37fe8e3e72b01461560c886b0a`，不推送），并导出经双基线 `git apply --check` 验证的补丁与证据包至 `/home/antigravity/exp008_deliverables/`。

## 2026-12-21T01:51:15Z | L4 故障修复、Drive 核验与 Attempt 5 实时进展
- **Attempt 4 根因与修复**：第 4 次申请拿到 `NVIDIA L4`（`22563.1 MiB`, `torch 2.14.1+cu130`, `cuda 13.0`）并通过 CUDA smoke 与 GPU `20 vs 10+10` 断点恢复（`max_diff = 0.0`），随后因 `colab exec` 默认 `--timeout 30` 内核静默超时中止，会话已自动释放（`88.8s`, `usage_rate_zero: true`）。
- **代码升级与验证（本地提交 `dca1a13c1c5b95653692f22e3fe8b3378437a5ff`，未推送）**：
  - 新增 `exp008/drive_backup.py`（限定 `[private]`、跳过用户并发上传文件、查重、`60/120/240s` HTTP 403 退避、下载 SHA-256 复核、新子进程真实 `.pt` 权重恢复并拒收 JSON 报告）；
  - 修复 `gpu_runner.py` 中 `xl_15m`（`17,302,968` 参数）/`xl_30m`（`32,684,856` 参数）过期配置 Bug 与 `GenBatch` 无损序列化；
  - 全部 `colab8 exec` 显式传入 `--timeout 600`；模块化 L4/大卡阶段并按阶段增量回传与保存真实 `.pt` checkpoint；
  - 新增独立单卡大卡衔接守护 `exp008/scripts/queue_big.py`（共享 `queue/lock`、一次一张、`7200s` 503 退避、12 次总上限、88h 截止、400 CU 含 10% 保留）；
  - `ruff check` 零错误、`exp008/tests` `29 passed`、`007` 基线 `28 passed` + `check_evidence.py --gate` 返回 `0`。
- **Drive 状态**：`gdrive readonly ls [private]` 实测连通（初始为空）；额外轮询时观察到共享项目 `403 RATE_LIMIT_EXCEEDED`，已停止空轮询，仅在产物就绪后走退避上传。
- **实时队列**（`tmux -L exp008`：`gpu` 与 `big_watcher` 在线）：`queue_l4.py` 安全恢复陈旧 `attempt=4 running` 后发起 `attempt=5` 并再次拿到 `NVIDIA L4`（`01:26:27Z`）；`1_env_and_smoke` 与 `2_resume_proof`（`bit_exact=true`）已回传落盘；`3_008a`（`2.08M` `1500/300` 步 × 3 种子 × 4 变体）自 `01:27:49Z` 持续运行已超 23 分钟（顺利越过原 30s 超时），`big_watcher` 被动等待 `l4_complete_released`。

## 2026-12-21T02:14:30Z | `3_008a` 与 `dev seed 501` 完成 + 三份真实 `.pt` 权重 Drive 备份验收
- **`3_008a` 完成**（`2034.2s`, `14,400` GPU 步）：`specialist_default` 在未见 `-65°` 反向夹爪上 `learned_adapter=0.0% / 6.94%` vs `analytic_inverse=52.08% / 98.61%`；`unified_to_down_rand` 全面优于 `unified_double_zero`（`default` `4.17% / 59.03% / 0.10775 m` vs `1.39% / 51.39% / 0.13040 m`；`-65°` 笔顺 `37.50%` vs `15.97%`、RMSE `0.13225` vs `0.19058 m`）。
- **`4_mujoco3d_dev_501_505_501` 完成**（`652.5s`, `2,100` GPU 步, `1,512` 条真实三维 Panda MuJoCo 闭环，累计 `16,500` 步）：已自动进入种子 `502`（预估剩余 4 dev + 5 confirm + finalize ≈ 75 min）。
- **Drive `[private]` 实测备份与新子进程恢复验收（全部 SHA-256 复核通过）**：
  - `l4_real_ckpt_008a_todown_seed501_v1.pt`（`25,163,208 B`）：ID `[private]`，SHA-256 `cc5826477e7e99f9b60e77d5d42bc8fe5e564e02cf235c4027fa21603bf075e8`；续训 `1500->1501`（`probe_max_abs_diff=1e-06`, `resumed_loss=0.077871`, `param_update_l2=0.23946`）。
  - `l4_real_ckpt_mujoco3d_C_seed501_step0175_v1.pt`（`25,352,144 B`）：ID `[private]`，SHA-256 `66ef5f53c7a5e2bfa34ee11d3b4d769adcf9e2a79660b8bc7a090a8f8ab2cb8a`。
  - `l4_real_ckpt_mujoco3d_C_seed501_step0350_v1.pt`（`25,352,144 B`）：ID `[private]`，SHA-256 `91ef456142688cbfcb167e627440a6ce716bb6d23573218bf2614d217920ba95`；续训 `350->351`（`probe_max_abs_diff=0.0`, `resumed_loss=0.001498`, `param_update_l2=0.101249`）。

## 2026-12-21T02:44:15Z | 30 分钟状态同步（L4 开发集种子 `502`、`503` 完成）
- **`dev seed 502` 完成**（`646.8s`, `2,100` 训练步, `1,512` 闭环试次）；**`dev seed 503` 完成**（`651.0s`, `2,100` 训练步, `1,512` 闭环试次）。
- **累计实测**：**`20,700` GPU 训练步**、**`4,536` 条真实三维 Panda MuJoCo 闭环试次**，估算消耗约 `3.65 / 400 CU`；`dev seed 504` 已运行约 `523s`（预计 ~`130s` 完成），`big_watcher` 在 `tmux -L exp008` 被动等待中。

## 2026-12-21T03:13:00Z | 30 分钟状态同步（L4 开发集全 5 种子与确认集 `601–602` 完成）
- **`dev seed 504/505` 完成**（`664.7s` / `649.3s`），开发集 `501–505` 全部 5 种子齐备（`10,500` 训练步 / `7,560` 闭环试次）。
- **封存确认集 `601/602` 完成**（`361.4s` / `361.9s`，未提前拆阅）；累计实测 **`29,100` GPU 训练步**、**`8,904` 条真实三维闭环试次**，估算消耗约 `4.95 / 400 CU`；`confirm seed 603` 运行中（预计剩余 `603–605` + `5_finalize` ≈ `18–20 min`）。

## 2026-12-21T03:54:30Z | L4 全 14 步完成释放、Drive 复核解锁与大卡 `attempt=6` 退避
- **L4 Attempt 5 全量收官**（`7415.6s`, 实测 **`35,400` GPU 主训练步** + `40` 步断点恢复证明、`10,920` 条真实三维 Panda MuJoCo 闭环试次、`21` 文件 SHA-256 核验通过、`released_verified=true`、`usage_rate_zero=true`、`cu_spent_est=5.6833 CU`）：
  - 封存确认集 `601–605`：`C` 在全部 4 条件学习策略中均列第一且对 `D`/`D2` 均 `4/5` 胜（主异步 `C-D=-0.1982 N, p_holm=0.633`；`200 Hz` `C-D=-0.2868 N, p_holm=0.152`；`240 ms` `C-B=-0.8753 N, p_holm=0.097`），均未越 `p_holm < 0.05` 显著阈值；`PI`（`2.47–3.03 N`）仍最强。
- **Drive 403 退避与复核解锁**：`queue_l4.py` 上传 `l4_results_report_v1.tar.gz`（`[private]`）后下载复核遭遇共享项目 `403 RATE_LIMIT_EXCEEDED`，安全停在 `l4_backup_or_restore_failed`（未开大卡）；经非整分钟 `73s` 重试完成 SHA-256 复核（`0103c63eb71531dd112d395be515b4a76b76015ae186c714c7fd3d595cad247b`），上传 `real_ckpt_drive_restore_proof_v1.json`（`[private]`, `921ac89c6a2dbd2b2677808effec040deec16e730f3c3aa76ae70876f42508f7`），已将 `queue_l4.py`/`queue_big.py` 加固 `73s` 二次重试。
- **大卡自动衔接（`tmux -L exp008` `big_watcher` 在线）**：状态置为 `l4_complete_released` 后，`queue_big.py` 自动接管 `queue/lock`、通过全部前置门禁并仅申请单卡 `H100`（`attempt=6 / 12`），返回 `HTTP 503` 后严格退避 `7200s` 至 **`2026-12-21T05:54:01Z`**（下轮轮换 `A100`），实测 `No active sessions found on server`、`Active assignments: 0`、`Usage rate: 0.00/hr`。

## 2026-12-21T08:06:00Z | 预算提至 `700 CU`、Attempt 7（`A100` `503`）与 4 阶段缩放管道升级
- **用户指令与实时队列核验**：允许 `A100`/`H100`/`G4` 任一卡型，总预算上限从 `400 CU` 上调至 **`700.0 CU`**（保留 `10% = 70.0 CU` 收尾，可用 `630.0 CU`；L4 已耗 `5.6833 CU`，余约 `624.32 CU`；已核验 `bal_ge_700=True`，不公开私有余额）。`big_watcher` 在 `07:50:50Z–07:54:12Z` 自动执行 **`attempt=7 / 12`（单卡 `A100`）** 返回 `HTTP 503`，轮换 `big_gpu_idx=2`（下轮单卡 **`G4`**），安全退避 `7200s` 至 **`2026-12-21T09:54:12.318716+00:00`**。
- **管道与测试升级（严格限 `exp008/`）**：
  - `queue_big.py` / `queue_l4.py` / `colab_orchestrator.py`：`BUDGET_CU_CAP=700.0`、`rate_val <= 80.0`、补充可选 `xl_30m` Drive 备份与 `big_measured_gpu_steps` 落盘。
  - `gpu_runner.py` / `drive_backup.py`：新增 `xxl_100m`（`97,320,184` 参数），保留 `xl_15m`（`17,302,968`）、`xl_30m`（`32,684,856`）。
  - `mujoco_3d_closed_loop.py`：`build_real_mujoco_training_pools` 支持 `reps`/`split_name` 并输出严格隔离的未来法向力目标 `future_contact_tgt`（严禁进入输入）。
  - `run_colab_lifecycle.py` / `big_gpu_job.py`：新增 `48 MB` 分块校验下载 `_download_large_file` 与 4 阶段流水线（`1_bench200` 全量 `768 S1 + 658 S2 x 12 = 17,112` 训练窗 + `576` `dev_seen` 窗 → `2_pretrain_and_eval xl_15m` 1500+3×3×500 步 → `3_xl30m_scaling xl_30m` 1500+3×3×500 步与显式 `scale_to_100m_decision` 门控 → `4_xxl100m_or_diagnostics` 门控 `97.3M` + `0/10/20 ms` 脊髓反射 + S2 失败归因）；双优化器（`opt_model`/`opt_aux`）保证 `.pt` 无损恢复。
  - 门禁验证：`ruff check --select F,I,E9` 零错误、`exp008/tests` **`30 passed`**（含 `xxl_100m` 与双优化器恢复单测）、`007` 基线 **`28 passed`**、`check_evidence.py --gate` 通过、隐私扫描 `CLEAN_ZERO_MATCHES`。

## 2026-12-21T09:58:00Z | Attempt 8（单卡 `G4`）`HTTP 503`，退避至 `11:57:41Z`（下轮 `H100`）
- `big_watcher`（`tmux -L exp008`，本地提交 `395a1e6`）按计划于 `09:54:19Z` 发起 **`attempt=8 / 12`（单卡 `G4`）**，`09:57:41Z` 确认 `HTTP 503`（`reason="503_2h_backoff"`、`cu_spent_est=5.6833 CU`、`big_gpu_idx=3`），按单卡纪律退避 `7200s` 至 **`2026-12-21T11:57:41.700513+00:00`**（下轮轮换单卡 **`H100`**，`attempt=9 / 12`）。

## 2026-12-21T12:05:00Z | Attempt 9（`H100`）`503` 结束、云端排队安全收尾并移交本地桌面端 `Colab-GPU`
- **Attempt 9 结算**：`big_watcher` 于 `11:57:48Z` 发起单卡 `H100`，`12:01:09Z` 确认 **`HTTP 503`**（累计 `6–9` 共 4 次大卡尝试 `H100/A100/G4/H100` 均遇容量短缺）。
- **合规审阅与用户决策**：已只读审阅 `Gruu6y/Colab-GPU`（需独立明文凭据或本地 `127.0.0.1` OAuth，含 `450–900ms` 多并发直连抢卡与常驻保活，未在云端沙箱安装或运行，已清理临时克隆目录）。用户选择：**云端停止大卡排队并以已完成的 L4 实测成果与补丁收尾，由用户本地桌面端自行用 `Colab-GPU` 跑大卡**。
- **零残留收尾核验**（`12:04:48Z`）：已停止 `tmux -L exp008` 的 `big_watcher`（`no server running`）；核验官方 `colab8` → `no_active_sessions=true`、`active_assignments=0`、`rate_zero=true`；在 `queue/lock` 排他锁下将 `state.json` 封存为 `phase="stopped_handed_to_local_desktop"`、`big_next_utc=null`、`big_due=null`。云端总估算消耗 **`5.6833 / 700.0 CU`**。
- **本地交付与 Drive 上传**：刷新 `exp008_full_suite.patch`（`--binary` + 分离 worktree `git apply --check`）并打包纯净 `exp008_gpu_payload.tar.gz`（含新版 4 阶段 `big_gpu_job.py`、`open_gen`/`opengen_lab`/`exp008` 代码、`s2_failed_scenes.json`、Menagerie Panda 与 `stage2_2048`，零凭据零 `.pt`），连同最终报告 `exp008_report_cloud_final_v2.md` 上传至 Drive `[private]` 并复核 SHA-256。
