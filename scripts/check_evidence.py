#!/usr/bin/env python3
"""用合成对照检查 OpenGen-Lab 的判分、输入和梯度，基线版本 97b82a75。

在仓库根目录运行 python -B -X utf8 scripts/check_evidence.py。
加 --gate 时按 NEXT.md 的三个反例验收，未达标返回 1。
加 --cuda-smoke 时单独验证合成抓放小批次的 GPU 前向、反向和动作预测。
只在进程内替换策略输出。无需训练权重，不写数据，不更新参数。
对照能说明判分器允许哪些行为，不能推断训练出的策略是否使用了这些捷径。
"""

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import opengen_lab.gen_core as core  # noqa: E402
import opengen_lab.task02_trajectories as traj  # noqa: E402
import opengen_lab.task03_experiences as exp  # noqa: E402
import opengen_lab.task04_contact as wipe  # noqa: E402
import opengen_lab.task05_unified as uni  # noqa: E402
from opengen_lab.task01.generator import generate_all_splits  # noqa: E402


def arc_without_demo():
    """exp_004，只比较当前场景中两个物体的横坐标绝对值。"""

    def farther(pack, has_demo=True):
        x = pack["proprio_seq"][-4:-2, 6]
        return float(x[x.abs().argmax()])

    holdout = exp._sample_visual_archetypes(64, seed=7001)[-16:]
    scores = {}
    for seed in (66001, 66002, 66003):
        m = exp.evaluate_second_task_family_continuous_target(
            farther, holdout, seed=seed, n_trials=48, use_discontinuous_time_jump=False
        )
        scores[seed] = round(48 * m["swapped_continuous_arc_follow_rate"])
    balanced = exp.evaluate_oneshot_heldout(
        farther,
        holdout,
        seed=55001,
        n_blocks_per_pair=2,
        use_discontinuous_time_jump=False,
    )
    return {
        "arc_hits_out_of_48_by_seed": scores,
        "balanced_8cell_accuracy": balanced["overall_8cell_acc"],
    }


def pick_without_release():
    """exp_006 中的 4 组留出组合。使用示范，闭爪搬到目标，全程不发送松爪指令。"""

    def predict(_model, batch, **_kwargs):
        tokens = batch.proprio_features[0]
        refs = tokens[2:4] if tokens[-1, 14] > 0.5 else tokens[:2]
        reference = refs[refs[:, 11].argmax(), :6]
        current = tokens[-2:]
        selected = current[(current[:, :6] - reference).square().sum(1).argmin()]
        dx, dy = traj._clamp_pp_step(float(selected[8]) / 4, float(selected[9]) / 4)
        result = torch.zeros_like(batch.action_targets)
        result[0, -1, 0, :2] = torch.tensor([4 * dx, 4 * dy])
        result[0, -1, 0, 3] = 1.0
        return result, None

    dummy = SimpleNamespace(
        cfg=core.make_lab_gen_config("medium", horizon=4), eval=lambda: None
    )
    with patch.object(traj, "predict_opengen_chunks", predict):
        rate = traj._eval_pick_place_combos(
            dummy,
            sorted(traj.HELD_OUT_PP_COMBOS),
            random.Random(77111),
            episodes_per_combo=8,
            mask_demo=False,
        )
    return {"hits_out_of_32": round(32 * rate), "release_commands": 0}


def wipe_without_traversal():
    """exp_005 的 cond1，复用相同随机数消费顺序。不给策略示范或目标力曲线。"""

    def jump(tick, _x, _y, _z, _force):
        return (1.01 * wipe.PAD_LEN if tick == 0 else 0.0, 0.0, 0.0, 0.0)

    rng = random.Random(314159)
    results = []
    for _ in range(16):
        for profile in (wipe.force_profile_demo_a, wipe.force_profile_demo_b):
            wipe.record_clean_demonstration(profile, 450.0, rng)
            surface = wipe.WipeSurfaceSpec(stiffness_k=650.0, z_nominal=0.002)
            results.append(wipe.evaluate_wipe_trial(jump, profile, surface, rng))
    return {
        "cond1_hits_out_of_32": sum(int(r["success"]) for r in results),
        "first_trial": results[0],
    }


def input_checks():
    """推块目标坐标和复合评测实际布局。只返回聚合计数。"""

    def push(goal_x):
        return traj._encode_pp_curr_2tok(
            0, (0.0, 0.15), 2, (0.0, 0.28), 1, (goal_x, 0.42),
            3, (-0.30, 0.42), (0.0, 0.06), 0.0,
        )

    ds = generate_all_splits(seed=20261213, blocks_per_pair=2)["holdout"]
    swapped = sum(not row.is_same_layout for row in ds.ground_truth[:32])
    return {
        "push_tokens_equal_after_98mm_goal_shift": push(-0.049) == push(0.049),
        "compound_swapped_out_of_first_32": swapped,
    }


def build_pick_batch():
    """用仓库里的抓放生成器构造四条样本，供两种设备检查共用。"""
    torch.manual_seed(501)
    net = core.build_lab_gen_model(core.make_lab_gen_config("medium", horizon=4))
    grip = uni.SEEN_GRIPPERS[2]
    rows = [
        traj._build_pp_pair_tensors(random.Random(91 + i), 0, 1, horizon=4)
        for i in range(4)
    ]
    ds = {k: torch.stack([x[k] for x in rows]) for k in rows[0]}
    u = ds["action_targets"]
    batch = core.pack_sensorimotor_batch(
        net.cfg,
        proprio_seq=ds["proprio_seq"],
        proprio_times=ds["proprio_times"],
        query_times=ds["query_times"],
        action_prefixes=ds["action_prefixes"],
        action_targets=uni.universal_to_actuator_cmd(u, grip),
        proprio_At_queries=ds["proprio_at_q"],
        grippers=[grip] * len(rows),
    )
    return net, batch, ds["supervised_mask"], u


def adapter_check():
    """对同一小批数据做两次独立反向传播，固定噪声，无优化器更新。"""
    net, batch, mask, u = build_pick_batch()
    results = {}
    for name in ("as_initialized", "only_down_random"):
        if name == "only_down_random":
            torch.nn.init.normal_(net.adapter.to_down.weight, std=0.01)
        net.zero_grad(set_to_none=True)
        torch.manual_seed(88100)
        loss, _ = core.compute_opengen_training_loss(
            net, batch, supervised_mask=mask, universal_targets=u
        )
        loss.backward()
        results[name] = {
            k: None if layer.weight.grad is None else float(layer.weight.grad.norm())
            for k, layer in net.adapter.named_children()
        }
    basis = torch.cat((torch.eye(8)[:4], -torch.eye(8)[:4]))
    errors = []
    for profile in (*uni.SEEN_GRIPPERS, *uni.UNSEEN_GRIPPERS):
        cmd = uni.universal_to_actuator_cmd(basis, profile)
        recovered = uni.actuator_to_universal_motion(cmd, profile)
        errors.append((recovered - basis).abs().max().item())
    results["max_roundtrip_error_six_grippers"] = max(errors)
    return results


def cuda_smoke():
    """单批 FP32 设备检查，不做优化器更新，也不衡量任务成功率。"""
    if not torch.cuda.is_available():
        raise SystemExit("未检测到 CUDA，请检查 GPU 和 PyTorch 环境。未回退到 CPU。")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)
    net, batch, mask, u = build_pick_batch()
    net = net.to(device)
    batch = batch.to(device)
    loss, _ = core.compute_opengen_training_loss(
        net, batch, supervised_mask=mask.to(device), universal_targets=u.to(device)
    )
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    if not grads or any(g.device != device for g in grads):
        raise RuntimeError("未在指定 GPU 上得到梯度。")
    grad_norm = torch.stack([g.norm() for g in grads]).norm()
    chunks, _ = core.predict_opengen_chunks(net, batch, noise_scale=0.0)
    if chunks.shape != batch.action_targets.shape:
        raise RuntimeError("预测动作块与目标形状不一致。")
    for value in (loss, grad_norm, chunks):
        if value.device != device or not torch.isfinite(value).all():
            raise RuntimeError("损失、梯度或预测动作的设备或数值异常。")
    if grad_norm.item() == 0:
        raise RuntimeError("模型的总梯度为零。")
    return {
        "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "model": net.cfg.name,
        "parameters": sum(p.numel() for p in net.parameters()),
        "task": "PickPlace2D",
        "batch_size": batch.batch_size,
        "loss": loss.item(),
        "grad_norm": grad_norm.item(),
        "action_shape": list(chunks.shape),
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
        "optimizer_steps": 0,
    }


def main():
    parser = argparse.ArgumentParser(description="OpenGen-Lab 评测和设备检查")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--gate", action="store_true", help="三个反例中任一未达标就返回 1"
    )
    mode.add_argument(
        "--cuda-smoke", action="store_true", help="只运行单批 GPU 检查，不训练"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.cuda_smoke:
        print(json.dumps(cuda_smoke(), ensure_ascii=False, indent=2))
        return
    results = {
        "exp004_x_only": arc_without_demo(),
        "exp006_always_closed": pick_without_release(),
        "exp005_jump": wipe_without_traversal(),
        "sampling": input_checks(),
        "adapter_gradients": adapter_check(),
    }
    failures = []
    hits = results["exp004_x_only"]["arc_hits_out_of_48_by_seed"]
    # exp_007 要求每个场景有一对目标相反的示范，固定几何规则应恰好命中一半。
    if any(n != 24 for n in hits.values()):
        failures.append("只看横坐标的策略没有在每个种子上恰好命中 24/48")
    if results["exp006_always_closed"]["hits_out_of_32"]:
        failures.append("全程不松爪仍被判放置成功")
    if results["exp005_jump"]["cond1_hits_out_of_32"]:
        failures.append("跳过擦拭中段仍被判成功")
    results["counterexamples"] = failures
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.gate and failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
