# Exp008 后续算力与复现实验

截至 2026-12-21，云端封存到 L4。下一项是 **1_bench200**。没有 H100、A100、G4 或实验室 RTX A6000 的预训练结果。旧 STATE、RUNLOG、队列脚本及其日期和 700 CU 配置仅供审计。下一轮未分配消费预算，先定义本轮 CU、截止时间、预留、操作者和唯一运行编号，再启用付费资源。下述步骤由本地桌面发起，不启动旧队列。

## 分配原则

| 条件 | 执行 |
|---|---|
| 实验室节点在线且获准独占空闲卡 | 优先 A6000 做可中断基准和 17.3M 配对实验；利用实测空闲显存与吞吐决定 32.7M。 |
| 节点不可用或预计完不成下一阶段 | 在单一已授权 Colab 账号上串行请求 H100、A100 或 G4。优先满足显存，再比较有效步数/CU 和剩余时间。不得同时挂多个申请器。 |
| 大卡已到，A6000 正在跑 | 不复制同一实验。完成当前阶段并验证归档后交接，无法马上使用的卡及时释放。 |
| 只有 L4 或容量持续不足 | 做数据检查、基线和误差归因。L4 不承担扩容预训练。 |

[Colab-GPU](https://github.com/Gruu6y/Colab-GPU) 仅作为候选桌面适配器，本仓库未安装或绑定。先固定版本并审查登录、自更新、凭据保存和释放行为。只在能关闭多账号竞速、并行占位、自动续占和伪造保活时使用其单任务功能，否则用官方 Colab 界面或 CLI。遵守 [Colab 使用条件](https://research.google.com/colaboratory/faq.html)。不向第三方上传账号令牌。

建议每轮最多 12 个申请请求，含换型号。503 时依次等待 15、30、60 分钟，此后每 2 小时一次，遵从更长 Retry-After。429 暂停并核查，权限、余额、并发或政策拒绝立即停止。超时先查会话，再决定能否重发。请求前持久记录 run_id、尝试次数、下一时刻、剩余预算和归属。单一调度者持有锁，不依赖聊天唤醒。预计消耗按实测每小时 CU 乘预计时长，保留 10% 收尾。断连不自动判为释放。

## A6000 预检与工作目录

仅针对已授权的实验室节点。将环境变量 TS_HOST 和 SSH_TARGET 设为本人已有的 Tailscale 名称与 SSH 别名。先核对主机指纹。以下是客户端检查，运行训练需在 Linux 远端执行。

```bash
tailscale status
tailscale ping "$TS_HOST"
ssh -o BatchMode=yes -o ConnectTimeout=8 "$SSH_TARGET" 'hostname; nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid,used_memory --format=csv; df -h "$HOME"'
```

若 Tailscale 服务不可读、SSH 超时或节点有其他用户作业，记录阻塞并退出。禁止抢占、结束他人进程或更改网络策略。通过已有 SSH 连接用 scp 传输私有 v2 数据包，核对摘要。在实验室机器本地磁盘读写，tmux 运行，掉线后用同一会话复查。Colab 在其自身运行时使用相同步骤，无需将实验室节点接入 Colab。

## 两个平台共用入口

使用全新工作目录和与驱动兼容的 CUDA PyTorch，参考 [L4 环境](evidence/l4_results/l4_gpu_env.json) 和 [CPU 依赖记录](env_lock.json)。在独立检出中运行，生成 MJCF 会写入机器相关的网格路径。不复用旧云端绝对路径。私有数据包来自项目归档，校验见 [清单](PRIVATE_SHA256SUMS.txt)。仅提取 cache 子树，代码使用 Git 版本。

```bash
git clone --single-branch -b research/exp008-results https://github.com/Marco6-3/Open-Gen.git
cd Open-Gen
git rev-parse HEAD
python exp008/scripts/verify_release.py
python -m pip install "open-moonvit>=0.2.0" scipy mujoco imageio pillow h5py
export EXP008_CACHE_DIR="$PWD/../cache008"
export EXP008_BIG_OUT="$PWD/../out008-run01"
python exp008/scripts/prepare_compute.py ../exp008_gpu_payload_v2.tar.gz "$EXP008_CACHE_DIR"
python -m exp008.mjcf_assets --panda-dir "$EXP008_CACHE_DIR/mujoco_menagerie/franka_emika_panda" --out-dir exp008/assets/generated
nvidia-smi
python -c 'import torch; print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())'
EXP008_BIG_STAGE=1_bench200 python -u -m exp008.scripts.big_gpu_job
```

只在已有分配内执行。先将 CUDA_VISIBLE_DEVICES 限定为获准的物理卡。A6000 上可在 tmux 里运行整段远端命令；Colab 需确保代码执行超时覆盖当前阶段，避免此前 30 秒无内核输出即失败。默认只运行基准。输出目录需独立且可信，不加载他人提供的缓存或权重。

| 阶段 | 进入下一阶段的条件 |
|---|---|
| 1_bench200 | 17.3M 实测 200 步，32.7M 另探测 50 步，显存条件满足时 97.3M 另探测 50 步。核对 big_bench200.json、峰值、吞吐、失败项及预计费用。探测不计入预训练。 |
| 2_pretrain_and_eval | 17.3M 预训练 1500 步，3 种子比较随机初始化、预训练微调、冻结主干。保留第 1000 步权重，比较闭环力误差、过载和未响应率。 |
| 3_xl30m_scaling | 32.7M 同预算对照，保存第 1500 步权重。检查 scale_to_100m_decision。 |
| 4_xxl100m_or_diagnostics | 仅当显存至少 22000 MiB、探测吞吐高于 0.2 步/秒、留出重建改善且未来力预测不退化、主条件平均改善且至少 2/3 种子胜出并满足时长费用条件，才做 97.3M。否则只做诊断。 |

每次替换 EXP008_BIG_STAGE 后使用相同模块命令。保留阶段报告、种子、模型、优化器、数据哈希、代码版本和实际 GPU。跨机器切换先复制可信产物，重新测目标卡，勿把不同设备的吞吐或不同训练预算合并。现有入口支持按阶段执行，未验证任意步自动续训。中断后先核对最后完整产物，必要时从阶段开头重跑。

每阶段上传至私有 Drive 新版本目录，下载校验 SHA-256，独立进程恢复并验证下一步有限损失后再释放本轮资源。保留旧版本，发布时只带报告和摘要。旧云端备份工具需要显式配置 EXP008_DRIVE_FOLDER_ID，不向仓库写入文件夹 ID、凭据或私有网络地址。
