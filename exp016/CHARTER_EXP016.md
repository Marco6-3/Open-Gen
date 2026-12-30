# Exp016 Charter — Evaluation Audit, Push Overshoot Decomposition, and Separating Explicit Geometry from Asynchronous History

**Branch**: `research/exp010-physical-time` (branched from merge commit `39efed6`, keeping `open_gen/`, `experiments/exp_001*..exp_007*`, `exp008/`..`exp015/`, `exp011_mve/`, `exp011b/`, `data001/` strictly untouched).

**Compute Target**: Lab `NVIDIA RTX A6000` (`49,140 MiB` VRAM, Dual Xeon Gold 6248R 48 physical cores / 96 threads, 256 GB RAM). All remote work isolated under `C:\opengen_exp016\`.

---

## 1. Research Question

> When explicit relative geometry is matched identically between synchronous (`ZOH` grid) and asynchronous (raw arrived event sequence) backbones — with both 2-frame object velocity extrapolation and wrist-velocity integration turned off — where does retaining raw asynchronous event history genuinely improve closed-loop manipulation control under long delay and inter-frame disturbance?

---

## 2. Step 1 — Zero-Retraining Evaluation Audit & Failure Decomposition (`Exp015 Phase 2` 72 Checkpoints)

- **1A. Strict Checkpoint Binding**: Verify all 72 archived `Exp015 Phase 2` checkpoints against `exp015/evidence/ledger_exp015.jsonl` by exact `(task, arch, seed, scale="2M", d_out, sha256)`. Any mismatch or missing file aborts immediately (`CheckpointBindingError`, zero fallback).
- **1B. Dual 180 ms Discrepancy (`S3_fixed_delay_180ms` vs `VDelay_180ms`)**:
  - Deep-dive on `OCG-BilinearJ-CT / push / s303` (`3/48` vs `10/48` in Exp015) across `{isolated_dynamic_pad, isolated_fixed_pad_108, orig_6cond_mix, swapped_6cond_mix} × {bf16_tf32, strict_fp32}`. Record exact first action diff step, max abs action diff on identical inputs, trajectory 1 mm bifurcation step, success counts `/48`, and save compressed trajectory `.npz`.
  - Verify all 24 Push units (`8 models × 3 seeds`) produce **exact `0/24` discrepancy** under fixed width (`L_pad=108`) + strict IEEE `FP32` (`allow_tf32=False`, `autocast=False`).
- **1C. Grasp Last-0.60 s Hold Failure Taxonomy**: Replay `OCG-EntityGraph-CT` and `OCG-BilinearJ-CT` (`s101, s202, s303`) on `S0`, `250 ms`, `400 ms`, focusing on `EntityGraph / grasp / s303` (`47/48` reach Stage 5, `11/48` pass Stage 6). Classify Stage-5→Stage-6 failures into `dropped`, `overshot_goal`, `swing_back`, and `gripper_reopen`. Report horizontal carry distance distribution (`||goal_xy - cube_xy0||`).
- **1D. `S8_dup_burst_4x` Duplicate vs Truncation Disentanglement**: Evaluate `Q1_raw_S0` (`dup=1, cap=108`), `Q2_dup4x_full_cap432` (`dup=4, cap=432`), `Q3_short_history_27` (`dup=1, cap=27, window_s=0.224`), and `Q4_orig_S8_cap108` (`dup=4, cap=108`) across `OCG-EntityGraph-CT`, `OCG-BilinearJ-CT`, `Ref-MW-CTAttn`, `Ref-Sync-ZOH-Grid` × `{grasp, push}` × `{101, 202, 303}`.
- **1E. Push Extrapolation & Overshoot Decomposition**: Zero-retraining intervention on `OCG-EntityGraph-CT` and `OCG-BilinearJ-CT` Push weights (`s101, s202, s303`) at `10, 180, 400 ms` on fresh exploratory split `diag_explore_016` (and cross-referenced on `test_sealed`):
  1. `E1_orig` (both extrapolations ON)
  2. `E2_no_obj_extrap` (turn OFF 2-frame object velocity extrapolation)
  3. `E3_no_wrist_integ` (turn OFF wrist Voronoi velocity integration)
  4. `E4_no_both_extrap` (turn OFF both)
  5. `E5_oracle_obj_upper_bound` (current true `obj_pos`, **strictly `diagnostic_upper_bound_only=True`**)
  Verify live MuJoCo `cfrc_ext` updates during Push while `touch_force == 0`, and compute braking-frame ratio in training demonstrations.

---

## 3. Step 2 — Controlled 2×2 Geometry × Async-History Training & Targeted Probes

All 5 models share the **exact same** `SharedSnapshotAndGeometryExtractor` (per-source tie-averaged latest arrived snapshot, validity masks `has_mod`, bounded 4-basis age features, **zero object or wrist extrapolation**) and **exact same** `SharedKinematicSpatialReadout`:

| Model | Params | Temporal History | Explicit Relative Geometry |
|---|---:|---|---|
| `A_Sync_Base` | `2.00M ± 5%` | `float64` causal ZOH grid (`G=30`, `0.60s`) | OFF |
| `B_Sync_Geo` | `2.00M ± 5%` | `float64` causal ZOH grid (`G=30`, `0.60s`) | ON (`SO(2)^4` + 3D world/yaw triad) |
| `C_Async_Base` | `2.00M ± 5%` | Raw arrived events (`CT-RoPE` + measure bias) | OFF |
| `D_Async_Geo` | `2.00M ± 5%` | Raw arrived events (`CT-RoPE` + measure bias) | ON (`SO(2)^4` + 3D world/yaw triad) |
| `R_Latest_Geo_MLP` | `~0.4M` (ref) | None (latest snapshot only) | ON (`SO(2)^4` + 3D world/yaw triad) |

- **Training**: `Push` and `Grasp`, `train` (`220` eps), `val_select` (`32` eps), `60` epochs, `batch_size=128`, `lr=1.4e-3`, `weight_decay=1e-4`, `grad_clip=1.0`, `action_w=4.0`, `state_w=1.0`, dual-view `T3a`, seeds `101, 202, 303`.
- **Confirmation Split**: Brand-new `test_confirm_016` (48 eps/task, pairwise-disjoint from `train`, `val_select`, `test_sealed`, `legacy_exp013_eval`, `diag_explore_016`, `interframe_impulse_016`, `grasp_longcarry_016`). Fixed-width IEEE `FP32` evaluation.
- **Targeted Probes**:
  1. Standard suite `S0..S9` + non-truncating `S8_dup4x_cap432` + vision delay scan (`10..400 ms`).
  2. `InterFrame_Impulse_Probe`: Paired `(ep+, ep-)` sharing the exact latest visual frame before opposite short velocity impulses observed by 50 Hz proprio/wrist. Verify Oracle action divergence, compare recovery time, overpush/error, and `sr_corrected`.
  3. `Grasp_LongCarry_Probe`: 48 Grasp episodes with `||goal_xy - cube_xy0|| >= 75 mm` plus mid-episode goal-shift variant.
  4. Single-sample (`B=1`) RTX A6000 inference latency (`P50/P95/P99` ms vs `20 ms` / `50 Hz` budget).

---

## 4. Step 3 — Pre-Registered 5-Seed Confirmation & Conditional 2M→8M Scaling Gate

1. Always train extra seeds `404, 505` for `B_Sync_Geo` and `D_Async_Geo` on `Push` and `Grasp` (`8` units) → full **5-seed (`101, 202, 303, 404, 505`)** paired comparison `D - B`.
2. **Scaling Trigger Gate**: Run paired `8M` (`B_Sync_Geo` vs `D_Async_Geo`, `220` eps, `60` epochs, seeds `101, 202, 303` = `12` units) **ONLY IF**:
   - Step 1B fixed-width `FP32` reproducibility discrepancy is `0/24` (`exact 0.0` action diff); AND
   - In 5-seed `2M` confirmation, `D_Async_Geo` beats `B_Sync_Geo` by `>= +3.0 pp` mean with `>= 4/5` seeds positive on at least one of: (i) long vision delay (`180–400 ms`), (ii) non-truncating stress mean (`S1..S9` with `S8_cap432`), or (iii) `InterFrame_Impulse_Probe` `sr_corrected` (averaged across Push/Grasp or on either task).
3. Statistical unit is always the **independent training seed** (never episode pseudoreplication). Report per-seed paired differences, mean ± SD, and counterexample seeds.
