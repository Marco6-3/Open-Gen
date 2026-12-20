# pilot_s501 v1 诊断保留说明

本目录保留 `pilot_s501`（v1，`elapsed=1088.14s`, NVIDIA L4, `seed=501`）原始输出作为失败/诊断证据。审查发现 4 个关键代码缺陷，已在 v2 修复并重新运行：

1. **相位盲区 bug (`_due_to_sample`)**：原条件 `abs(t_now - t_hit) < 0.45 * dt_s` 在 `phase_s = (k + 0.5) * dt_s`（如 `phase_10ms` 中的 `proprio_phase_s = 5 ms` 与 `phase_30ms` 中的 `15 ms`）时全集返回 `False`，导致 `proprio_50hz` 100% 丢失、`75 Hz` 丢拍以及约 20% 训练试次丢失本体流。v2 改为精确 floor-crossing 周期检测并新增回归测试 `test_fractional_phase_and_nonharmonic_rate_no_blackout`。
2. **`action_prefix` 训练/评测失配**：v1 训练时固定传入全零 `action_prefix`，而评测时传入前一步非零动作，导致 `160/240 ms` 自回归外推发散（尤其 `C` 达到 `8.67 N`）。v2 在训练和评测中统一使用真实的 `prev_action`。
3. **未共享平面跟踪导致 `speed_sweep` 失效**：v1 中 `Classical_PI` 按 `speed_scale` 运行 (`final_progress = 1.00`)，而 `A/B/C/D` 自由输出 `dx/dy` 停留在 `~0.93` 且几乎不受 `speed_scale` 影响。v2 抽离共享因果平面跟踪器 `shared_planar_step`，确保所有策略在完全相同的 `(dx, dy)` 速度和横向跟踪下公平比较法向接触控制 `dz`。
4. **`D` 人工时间间隔未对齐与 `B=1` 评测慢**：v1 中 `D` 用 `dt_uniform = 0.010 s` 将 64 包拉长至 `0.64 s`（大于 `C` 的 `64/170 = 0.376 s`）。v2 改为 `1/170 Hz` 并实现 GPU 批量评测（`B = n_trials`）。
