# 现有代码重复观测与手写反馈规则审计 (`audit_observations_and_rules.md`)

**分支**: `research/exp007-colab-results` | **基线 SHA**: `e8a09c44b6887f13add777fdc4c6dc9d537d9a3f` | **日期**: `2026-12-20`

本审计逐行检查 `opengen_lab/gen_core.py`、`opengen_lab/task04_contact.py`、`opengen_lab/task05_unified.py` 与 `open_gen/gen_model.py`，严格区分**重复复制观测**、**手写反馈规则**与**时钟/延迟缺陷**。

## 1. 重复复制观测与非真实图像

| 文件与行号 | 实际代码行为 | 问题定性 | `exp_007_timing` 处置 |
| --- | --- | --- | --- |
| `opengen_lab/gen_core.py:421-425` | `proprio_fast = proprio_At_queries.unsqueeze(2).expand(b, k, a.execute_steps, p.fast_dim).contiguous()` | **复制观测**：把单一时刻 `proprio_At_queries` 复制填充到整个 `execute_steps` 维 | 在新仿真流中严禁复制；`proprio_fast` 仅填入决策时刻 `t_arrive <= t_decide` 已到达的真实观测包，无新包时保持缺省零+掩码 |
| `opengen_lab/gen_core.py:398-403` | `pick_idx = [0, min(1, t_p - 1)]; frame_seq = render_topdown_rgb_8x8(picked_obs)` | **伪视觉/重复低维投影**：用本体向量合成 8x8 像素图，非真实相机图像 | 本轮 `pos_20hz` 严格命名为“低频位置观测”；A/B/C/D 均传入同一恒定中性占位帧避免合成视觉泄漏 |
| `opengen_lab/task04_contact.py:1732-1752` | `_encode_wipe_obs32` 在 10 Hz 单一节拍同步打包 `progress_s` 的傅里叶基、`ee_x/y/z`、`f_obs`、`vel_x/z`、`in_contact` | **单时钟同步绑定**：力、本体、位置混在同一 token 与同一时间戳 | 拆分为独立采样的三个异步流：`force_100hz` (10 ms)、`proprio_50hz` (20 ms)、`pos_20hz` (50 ms)，未采样模态置零且附带 one-hot 模态标志 |
| `open_gen/gen_model.py:2918` | `proprio_now = batch.proprio_fast[:, :, 0]` | **绕过主干因果掩码的风险点**：`proprio_now` 直接拼进 `ActionExpert` 的 `cond`，不经过 `HarmonicTrunk` 的 `build_time_causal_mask` | 在 `async_contact_sim.py` 中强制保证构造 `batch.proprio_fast` 前已完成 `t_arrive <= t_decide` 因果过滤，并由单元测试验证突变未到达数据输出零变化 (`max_abs_diff == 0.0`) |

## 2. 手写反馈规则与 `model.reflex` 调用审计

| 文件与行号 | 实际代码行为 | 问题定性 | `exp_007_timing` 处置 |
| --- | --- | --- | --- |
| `opengen_lab/task05_unified.py:2318` | `delay_ticks = int(round(d_ms / 80.0))` | **严重延迟取整 Bug**：`40 ms` 被取整为 `round(0.5) = 0` 步！`80/160/240 ms` 仅按粗略 80 ms 格点取整 | 统一采用 `10 ms` (`dt=0.010 s`) 物理步：`0/40/80/160/240 ms` 精确对应 `0/4/8/16/24` 步（并支持 `5 ms` 200 Hz 验证） |
| `opengen_lab/task05_unified.py:2360-2366` | `if _adv > 0.0: damp = 1/(1+3.2*_adv); dz_tr *= damp else: dz_tr *= (1+0.42*_lag)` | **手写增益缩放 / 人为放大延迟振荡**：非学习策略自身抗延迟能力 | 彻底移除！A/B/C/D 输出直接经共享物理限幅送入仿真器，无任何人工阻尼或放大 |
| `opengen_lab/task05_unified.py:2368-2376` | `_uref` 分支直接写 `if f_meas > 12.2: dz_ref = min(...) elif abs(f_meas - sf) > 2.2: ...`，**`model.reflex` 实际调用次数为 0** | **手写脊髓规则冒充 ReflexHead**：使用未延迟 `f_meas` 的 if-else 替代学习到的 `model.reflex` | 彻底分离！手写 PI 单独成列 (`Classical_PI`) 且遵守同样因果到达缓冲与物理限幅；学习策略消融若启用 `model.reflex` 则必须真实调用 `model.reflex` 并记录调用次数与输入信息年龄，零手写规则覆盖 |
| `opengen_lab/task04_contact.py:2214-2215` | `if f_meas > 13.0: dz_ref = max(dz_ref, (f_meas - 12.5) / 700.0)` | **混合手写安全覆盖**：在 `model.reflex` 输出后叠加上手写力限幅推回规则 | 在 `exp_007_timing`（以及 007B dev eval 的纯学习控制器）中移除该覆盖，仅保留所有策略共享的物理执行器速率限幅 |

## 3. 四个显式时钟定义（用于 `exp_007_timing`）

1. **`t_sample`**: 物理世界状态被某一路独立传感器真实采样的时刻（如 `force` 0.00/0.01/0.02s，`proprio` 0.00/0.02/0.04s，`pos` 0.00/0.05/0.10s）。
2. **`t_arrive`**: 该传感器包经因果通信/处理延迟与抖动后到达决策端缓冲区的时刻 (`t_arrive = t_sample + delay_s + jitter_s`)；丢包则不进入缓冲区。
3. **`t_decide`**: 学习策略/PI 控制器做出一次决策的时刻（固定 `20 Hz`, 每 `50 ms` 一次）；**只能读取 `t_arrive <= t_decide + 1e-9` 的包**，严格零未来信息。
4. **`t_execute`**: 预测出的 `H=5` 个 `10 ms` 子动作真正施加到物理仿真器的时刻（`t_decide + h * 0.010 s`, `h=0..4`）。
- 显式区分两类延迟指标：**模拟物理延迟 (`0..240 ms`)** 与 **GPU/CPU 墙钟推理耗时 (`ms`)**。
