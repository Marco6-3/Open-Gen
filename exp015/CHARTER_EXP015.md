# Exp015 Research Charter: Open-Ended Architecture Search for Native Asynchronous Multimodal Robot Learning

- **Branch**: `research/exp015-a100-architecture-swarm` (rooted at `a362867`)
- **Execution Hardware**: Single centralized Google Colab `NVIDIA A100` runner (`exp015/runner.py`, operated exclusively by `@coordinator`, synced to `/content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm`)
- **Epistemic Boundary**: All architectures in Open-Gen (including `docs/ARCHITECTURE.md` and `exp008`..`exp015`) are independent research reconstructions and testable scientific hypotheses, **never** official Generalist AI (`GEN-0 / GEN-1 / GEN-1.5`) architecture specifications.

---

## 1. Core Scientific Question

> **Does native continuous-time asynchronous multimodal processing retain an irreplaceable closed-loop control and state-estimation advantage over strong time-aware synchronous challengers (explicit observation age + causal velocity extrapolation) once all pre-training measurement, supervision, and confounding artifacts from Exp013 are eliminated?**

Exp013 revealed a striking empirical tension across 60 `~2.00M`-parameter units:
1. On 3D kinematic reaching (`ArmReach3D`), synchronous grid resampling (`Sync-ZOH-Grid`) achieved `94.4%` at nominal rates while single-event asynchronous token models (`MW-CTAttn`, `LMW-Mamba`, `Mamba-Dt`) remained at `1.4%–8.3%`, yet `Sync-ZOH-Grid` collapsed by `-41.0%` under `C4` delay/out-of-order stress and `-54.2%` under `C5` mid-episode blackout.
2. On contact-rich pushing (`ArmPush3D`), `MW-CTAttn` (`37.4%` unseen mean, `45.1%` on `C4`) and `Mamba-Dt` (`44.4%` on `C5` blackout) outperformed `Sync-ZOH-Grid` (`27.5%`) across `3/3` seeds.
3. On 6-DOF tactile grasping (`ArmGrasp3D`), all `~2.00M` end-to-end policies remained at `3.1%–14.9%` despite a `100.0%` full-state expert.

Before claiming any architectural victory, Exp015 enforces a strict **Pre-Training Credibility Gate** resolving 8 potential measurement and design confounders identified in Exp013, pits up to **12 novel asynchronous & hybrid architectures** (Agents A–E) directly against **strong time-aware synchronous challengers** (Agent F), and subjects winners to **adversarial mechanistic falsification** (Agent H) under independent audit (Agent G).

---

## 2. Pre-Training Credibility Fixes Enforced by `exp015/`

1. **Dual Reach Settle Horizon (`30ms` Legacy vs `300ms` Corrected)**:
   `exp013/mujoco_arm_env.py` sliced `history_snaps[-15:]` on a `500 Hz` (`dt_sim = 0.002s`) buffer (`30ms`) rather than `150` substeps (`300ms`). `exp015/env_and_scorers.py` reports both `sr_legacy` (`30ms`) and `sr_corrected` (`300ms`, `150` substeps), alongside overshoot, first-arrival time, and target-ball re-exit count.
2. **Single-Variable Causal Perturbation Decomposition (`S0`–`S9` + Delay Scan)**:
   Exp013's `C4` simultaneously altered 5 variables (rates, Poisson clock, `180ms` mean vision delay, log-normal jitter, and arrival-order OOO). `Exp015SensorQueue` decomposes these into strictly orthogonal single-variable perturbations (`S1` sparse `5Hz` vision, `S2` inverted rates, `S3` deterministic `180ms` vision delay, `S4` jitter capture-sorted, `S5` pure arrival-order OOO on identical visible events as `S4`, `S6` Poisson clock, `S7` `600ms` dual blackout, `S8` `4x` zero-new-info duplicate burst, `S9` combined stress) plus an 8-point pure vision fixed-delay scan (`10..400ms`).
3. **Unified Pairwise-Disjoint Split Manifests & Runtime Seal**:
   Replaces mismatched `ep*17` vs `ep*29` offsets with unified, pairwise-disjoint initial-state seed manifests for `train`, `val_select`, `test_sealed`, and `legacy_exp013_eval`. `test_sealed` is runtime-locked (`PermissionError`) throughout Phase 1 screening and model selection.
4. **Complete 25D Physical State Target & 6-Group Error Breakdown**:
   Expands state supervision from Exp013's incomplete 12D slice to the complete 25D physical state `[q(4), qvel*0.25(4), ee_pos(3), ee_vel*0.4(3), obj_pos(3), obj_vel*0.4(3), goal_pos(3), (grip_w-0.018)*20(1), touch_force*0.3(1)]` with separate RMSE/NRMSE diagnostics for `joint`, `ee`, `object`, `relative_ee_to_obj_and_goal`, `contact_and_touch`, and `gripper`, plus a 6-stage sequential Grasp funnel (`s1_approach` $\to$ `s6_hold_300ms`).
5. **High-Precision `float64` Causal Ordering & Rare-Source Truncation Guard**:
   Eliminates `float32 + 1e4` (`~0.98ms` ULP) precision loss via `float64` timestamp comparisons (`t_capture <= t_now` and `t_arrival <= t_now`), symmetric simultaneous-event tie handling, and a `>108`-event rare-source truncation guard that prevents high-rate `PROPRIO`/`WRIST` bursts from evicting sparse `VISION` tokens.
6. **Strict Contract & Geometric-Prior Transparency**:
   All Phase 1 competing models at `scale="2M"` match `2.00M ± 5%` (`1,900,000..2,100,000` trainable parameters, unless explicitly flagged `low_param_reference=True`), declare boolean `uses_geometric_prior` (with mandatory `ablate_mode="no_geo_prior"` when `True`), pass `0.0` future-arrival/capture leakage, `N=0` zero output, missing-vision NaN safety, and `+1000s` clock-shift invariance.
7. **Zero Historical Modification**:
   `open_gen/`, `experiments/`, `exp008/`..`exp013/`, `exp011_mve/`, `exp011b/`, `data001/`, `exp014/`, and root `NEXT.md` remain untouched (`0` git diff).

---

## 3. Staged Progression & Decision Criteria

- **Phase 0 (Credibility Gate & Smoke)**: All contracts, disjoint splits, `bfloat16` GEMM + `float32/float64` timestamp sanity checks, and independent audit tests (`auditor-g`) must pass before Phase 1 GPU training begins.
- **Phase 1 (Equal-Budget Screening on `val_select`)**: Screen all registered `2M` architectures on `ArmReach3D` + `ArmPush3D` (`seed=101`). Rank strictly by `val_select` closed-loop `sr_corrected` (`0.5 * Reach + 0.5 * Push`); advance Top-3 novel candidates + top synchronous challenger + Exp013 reference baselines (`Ref-MW-CTAttn`, `Ref-LMW-Mamba`, `Ref-Sync-ZOH-Grid`).
- **Phase 2 (Multi-Seed Confirmation on `test_sealed`)**: Train 3 paired seeds (`101, 202, 303`) across `ArmReach3D`, `ArmPush3D`, and `ArmGrasp3D`; evaluate frozen weights once on `test_sealed` across `S0`–`S9` + vision delay scan (`10..400ms`).
- **Phase 3 (Controlled Scaling `2M -> 8M -> 32M` & Data Sweep)**: Test whether architectural advantages persist, widen, or close as capacity (`2M, 8M, 32M`) and demonstration volume (`110, 220, 440` episodes) scale on A100.
- **Phase 4 (Adversarial Mechanistic Falsification)**: Execute Agent H's 10 counterfactual & extreme-stress interventions (`no_timestamps`, `perm(times)`, `no_modality_id`, `no_age`, `no_cross_modal`, `no_geo_prior`, simultaneous-event permutation, future-arrival spike, `40:1` unseen rate ratios, `400ms` delay + `1.0s` dual blackout) to falsify spurious explanations.
