# Exp015 Independent Experimental Audit Report (`Agent G / auditor-g`)

- **Branch**: `research/exp015-a100-architecture-swarm`
- **Auditor**: `auditor-g` (Strict Independence Mandate — owns only `exp015/tests/test_credibility_audit.py` and `exp015/AUDIT_REPORT.md`; zero architecture proposal, hyperparameter tuning, or ranking optimization)
- **Automated Audit Gate**: [test_credibility_audit.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp015/tests/test_credibility_audit.py)

> [!IMPORTANT]
> **Audit Governance Rule**: No candidate architecture may enter Phase 1 Colab A100 GPU screening unless every pre-training credibility check in `exp015/tests/test_credibility_audit.py` passes with zero errors, `test_sealed` remains strictly untouched during Phase 1 ranking, `exp014/` is never touched, and historical tracked folders (`open_gen/`, `experiments/`, `exp008/`..`exp013/`, `exp011_mve/`, `exp011b/`, `data001/`, `NEXT.md`) maintain zero git diff.

---

## 1. Phase 0 Pre-Training Credibility Audit of `Exp011–Exp013` (8/8 Items Independently Verified)

Direct source-level and numerical verification was performed on [mujoco_arm_env.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py), [exp013/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/models.py), [ledger_exp013.jsonl](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/evidence/ledger_exp013.jsonl), [REPORT_EXP013.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/REPORT_EXP013.md), [exp011_mve/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011_mve/models.py), and [exp012/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/models.py).

| # | Audit Item | Historical Source Evidence | Quantitative Impact / Defect | Exp015 Required Remedy & Gate Check |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Reach settle-window `30ms` vs `300ms` bug** | [mujoco_arm_env.py#L285-L288](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L285-L288), [#L512](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L512), [#L821-L826](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L821-L826) | `dt_sim = 0.002s` (`500 Hz`), `substeps = 10` (`dt_ctrl = 0.02s`). Rollouts append to `history_snaps` **every 500 Hz substep** (`1,501` snapshots per Reach episode). Thus `tail = history_snaps[-15:]` spans only `15 × 0.002s = 0.030s` (`30 ms`), **10× shorter** than the commented `"final 0.30s settle window"` (`150` substeps). `Push` and `Grasp` (#L519-L528) check only `history_snaps[-1]` (`2 ms`). | Dual reporting mandatory: `sr_legacy` (`[-15:]` = `30 ms` / terminal snapshot) AND `sr_corrected` (`[-150:]` = `300 ms` at `500 Hz`), plus overshoot, first-arrival time, re-exit count, push contact diagnostics, and 6-stage sequential grasp funnel (`s1_approach`..`s6_hold_300ms`). |
| **2** | **`Exp013-C4` 5-way confounding** | [mujoco_arm_env.py#L244-L257](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L244-L257) | Relative to `C0_train_freq`, `C4_unseen_delay_ooo` simultaneously changes **5 variables**: (1) rates `(50,20,50)→(80,8,80) Hz`, (2) clock `"periodic_jitter"→"poisson"`, (3) mean delay `(10,10,10)→(10,180,12) ms`, (4) LogNormal jitter `(0,0,0)→(3,70,4) ms`, and (5) arrival-order sorting inversions (`t_cap[k] < t_cap[k-1]`). `Sync-ZOH-Grid`'s `-41.0%` Reach drop cannot be cleanly attributed to OOO vs stale vision age. | Orthogonal single-variable perturbation matrix (`S0_nominal`..`S9_combined`) + pure vision fixed-delay scan (`10, 20, 40, 80, 120, 180, 250, 400 ms`) isolating rate, clock, fixed delay, delay jitter (capture-sorted), and pure OOO arrival order. |
| **3** | **Initial-state seed mismatch (`ep*17` vs `ep*29`)** | [mujoco_arm_env.py#L628](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L628), [#L781](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L781), [#L863](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L863), [#L959](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L959) | `collect_expert_demonstrations` uses `base_seed + ep * 17` (`oracle_stats` on `offset + 90000 + 17*ep`), whereas `evaluate_closed_loop_condition` uses `eval_base_seed + ep * 29` (`offset + 90000 + 29*ep`). `47/48` episodes mismatch between oracle and closed-loop rollouts, and no closed-loop `val_select` holdout existed separate from the 48 eval episodes. | Unified deterministic `get_initial_state_seeds(task, split, n_episodes)` with strictly pairwise disjoint `train`, `val_select` (Phase 1 model selection ONLY), and `test_sealed` (strictly sealed until Phase 2+ confirmation), plus separate `legacy_exp013_eval`. |
| **4** | **Incomplete 12D state target supervision** | [mujoco_arm_env.py#L229](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L229), [#L389](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L389), [#L409](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L409) | `state_target` (`12D`: `[ee_pos(3), ee_vel*0.4(3), obj_pos(3), goal_pos(3)]`) omits `q(4)`, `qvel(4)`, `obj_vel(3)`, `grip_w(1)`, and `touch_force(1)`. In `reach`, `obj_pos = goal_pos` duplicates constant goal coordinates across `6/12` (`50%`) dimensions, masking dynamic estimation errors in aggregate NRMSE. | Expand `FULL_STATE_DIM = 25` (`[q(4), qvel*0.25(4), ee_pos(3), ee_vel*0.4(3), obj_pos(3), obj_vel*0.4(3), goal_pos(3), (grip_w-0.018)*20(1), touch_force*0.3(1)]`) and report component-wise RMSE/NRMSE (`joint`, `ee`, `object`, `relative_ee_to_obj_and_goal`, `contact_and_touch`, `gripper`). |
| **5** | **`MW-CTAttn` already has 4 cross-source self-attn layers** | [exp011_mve/models.py#L244-L294](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011_mve/models.py#L244-L294) vs [REPORT_EXP013.md#L39](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/REPORT_EXP013.md#L39) | `REPORT_EXP013.md` asserted single-event-bag models postpone cross-modal fusion until terminal readout. Direct inspection of `AsyncTransformerModel(..., n_layers=4, time_mode="mw_ctrope")` confirms **all 4 encoder layers perform dense all-to-all self-attention across all arrived tokens of all modalities (`0, 1, 2`)** before `QueryCrossAttnDecoder`. Perturbing a `VISION` token alters `PROPRIO` token activations from Layer 1 onward. | Proposals and reports are forbidden from claiming `MW-CTAttn` only fuses at the final layer. Competing mechanisms (per-token FFN acting on unaligned single-source residuals, measure-weight $w_j$ down-weighting `50–100 Hz` `PROPRIO`, single-query readout bottleneck, 12D supervision omission of `q`) must be tested as falsifiable hypotheses. |
| **6** | **Queue truncation, `float32 + 1e4` ULP loss, RoPE shift drift & boundary invariants** | [mujoco_arm_env.py#L605-L607](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L605-L607), [exp013/models.py#L99-L109](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/models.py#L99-L109), [exp011_mve/models.py#L83-L85](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011_mve/models.py#L83-L85) | (a) `vis = vis[-108:]` indiscriminately drops early sparse `VISION` packets under high-rate `PROPRIO`/`WRIST` bursts; (b) `t_f + idx_tie + 1e4` in `float32` has `1 ULP = 2^-10 s ≈ 0.9766 ms` (`~0.98 ms`), completely erasing `idx_tie * 1e-7` and misordering out-of-order packets separated by `0.3 ms` (`1.0003s` vs `1.0000s` verified empirically); (c) `_resample_zoh` omits `t_arrival <= tau_g` on historical ticks; (d) uncentered `float32` `ContinuousTimeRoPE` drifts by `1.14e-4 > 1e-4` under `+1000s` clock shift because `angles ≈ 1.57e5 rad` has `0.0156 rad` ULP; (e) raw `AsyncTransformerModel` without `forward_model_safe` lacks internal `N=0` zero output and `t_arrival <= t_now` guard. | `float64` causal timestamp arithmetic (`t_capture <= t_now` & `t_arrival <= t_now`) and relative centering `(t - t_now)` in `float64` prior to `float32` encoding; rare-source survival guard on `>108` truncation; strict `0.0` future-arrival/capture leakage; exact `0.0` on `N=0`; missing-vision NaN safety; `<1e-4` `+1000s` shift invariance; `<1e-5` simultaneous-event permutation & `B=1` vs `B=5` padding invariance. |
| **7** | **No unarrived data, live simulator state, or untagged geometric priors** | All `exp015/models/*.py` | Prevents hidden oracle shortcuts (accessing `mujoco` simulator data, unarrived packets, or undisclossed forward-kinematics/displacement formulas masquerading as pure sequence architectures). | AST static scan bans `mujoco` / simulator calls in `exp015/models/*.py`; `CANDIDATE_SPECS` must explicitly declare `uses_geometric_prior: bool`, and `True` models must implement functional `model.ablate_mode = "no_geo_prior"`. |
| **8** | **Zero modification of historical directories** | `git status` / `git diff HEAD` | Preserves immutable reproducibility of `Exp001–Exp013` (`ledger_exp013.jsonl` 60/60 records verified intact, `n_params ∈ [2,002,428, 2,022,015]` for `Exp013-C`). | Continuous automated git diff & status assertion across `open_gen/`, `experiments/`, `exp008/`..`exp013/`, `exp011_mve/`, `exp011b/`, `data001/`, and `NEXT.md` (with `exp014/` strictly untouched). |

---

## 2. Phase 0 Infrastructure & Candidate Pre-Training Gate Verdict

- **Phase 0 Credibility Gate Verdict**: **PASS (`17 / 17` registered models & `8 / 8` infrastructure remedies verified; `0` violations)**
- **Full Test Suite (`python -m pytest -v exp015/tests`)**: **`226 passed, 2 skipped in 42.45s`** (the 2 skipped tests are local-CPU `pytest.importorskip("mujoco")` rollouts scheduled for Colab A100 `--phase phase0_smoke`)
- **Dedicated Credibility Gate (`python -m pytest -v exp015/tests/test_credibility_audit.py`)**: **`17 passed in <15s`**
- **Static Linter (`.\.venv\Scripts\python.exe -m ruff check --select F,I,E9 exp015`)**: **`All checks passed!`**
- **Historical Directory Integrity (`git diff HEAD` & `git status --porcelain`)**: **`0` modified/added/deleted files** across `open_gen/`, `experiments/`, `exp008/`..`exp013/`, `exp011_mve/`, `exp011b/`, `data001/`, and `NEXT.md` (`exp014/` completely untouched).

### 2.1 Audited Check Matrix (`exp015/tests/test_credibility_audit.py`)
1. **Historical Findings Reproduction (`TestHistoricalExp013CredibilityAudit` — 7/7 PASS)**: Programmatically reproduces Items 1–6 and verifies Item 8 (`0` git diff on historical directories).
2. **Core Contracts & Scorers (`TestExp015ContractsAndEnvScorers` — 6/6 PASS)**:
   - `SENSOR_DIM == 30`, disjoint `ARM_SOURCE_SLICES == ((0, 14), (14, 23), (23, 30))`, `ARM_WINDOW_S == 0.60`, `FULL_STATE_DIM == 25`.
   - `train`, `val_select`, `test_sealed`, and `legacy_exp013_eval` pairwise seed disjointness across `reach`, `push`, `grasp` (`512` episodes/split checked, `0` overlap) + runtime `set_phase1_test_seal(True)` `PermissionError` lock verified.
   - Phase 1 holdout governance (`test_sealed` excluded from `exp015/configs/phase1_screening.json` and `exp015/runner.py` Top-3 candidate selection).
   - Synthetic 500 Hz physics-timestep verification of Reach `sr_legacy` (`30 ms` / 15 substeps) vs `sr_corrected` (`300 ms` / 150 substeps) + overshoot/arrival/re-exit metrics, Push contact/direction/overpush diagnostics, Grasp 6-stage sequential funnel monotonicity (`s1_approach`..`s6_hold_300ms` unconditional & conditional rates), and 6-group component-wise 25D state estimation metrics (`joint`, `ee`, `object`, `relative_ee_to_obj_and_goal`, `contact_and_touch`, `gripper`).
   - `Exp015SensorQueue` `float64` `20 us` sub-millisecond fidelity at `t = 1,000s`, strict causal `t_arrival <= t_ctrl` filtering, `>108`-event rare-source (`VISION`) rescue guard, `4x` duplicate-burst measure invariance, and single-variable stress conditions (`S0_nominal`..`S9_combined` + `10..400 ms` fixed-delay scan).
3. **Dynamic Candidate & Reference Baseline Gate (`TestExp015RegistryAndCandidates` — 4/4 PASS across all 17 models)**:
   - **Novel candidate count cap**: **`12 / 12` novel candidates** (`2` each from Agents A–F, strictly `<= 12`), plus `2` synchronous baseline challengers (`Sync-ZOH-Age`, `Sync-LatestAge-MLP`) and `3` wrapped reference baselines (`Ref-MW-CTAttn`, `Ref-LMW-Mamba`, `Ref-Sync-ZOH-Grid`).
   - **Parameter budget fairness**: All `16` full-budget models sit within **`[1,998,101, 2,024,524]` (`2.00M -0.09% / +1.23%`, well inside `±5%`)** at `scale="2M"` for `d_out in (29, 30)`, **`[7,989,721, 8,058,893]`** at `scale="8M"`, and **`[31,944,209, 32,302,973]`** at `scale="32M"`. Only `Sync-LatestAge-MLP` (`250,253` params) uses `low_param_reference=True` with `is_baseline_challenger=True`.
   - **Static AST security scan**: `0` `mujoco` imports and `0` live simulator ground-truth calls across all files in `exp015/models/`.
   - **Rule III.7 geometric prior audit**: Every spec explicitly declares `uses_geometric_prior: bool`. Only Agent B's `OCG-EntityGraph-CT` and `OCG-BilinearJ-CT` declare `True`, and both implement an active, verified `model.ablate_mode = "no_geo_prior"` switch.
   - **Proposal scientific integrity**: All 6 proposals (`exp015/proposals/agent_{a..f}_proposal.md`) include all 7 required sections and respect the Item 5 fact-check (`MW-CTAttn` 4-layer cross-source self-attention).
   - **Zero causal leakage & numerical invariances**: `0.0` future-arrival (`t_arrival > t_now`) leakage, `0.0` future-capture (`times > t_now`) leakage, `0.0` autograd gradient wrt unarrived packets, exact `0.0` on `N=0` / all-unarrived batches, missing-vision (`source_id=1` absent) & `N=1` forward+backward NaN safety, `< 1e-4` `+1000s` clock-shift invariance, `< 1e-5` simultaneous-timestamp permutation invariance, and `<= 1.13e-6 < 1e-5` `B=1` vs `B=5` garbage-padded batch invariance.

### 2.2 Audited Registered Model Inventory (`17` Total: `12` Novel + `2` Challenger Controls + `3` References)

| Model Name | Origin | Role | `uses_geometric_prior` | `2M` Params (`d_out=29 / 30`) | `8M` Params (`d_out=29`) | `32M` Params (`d_out=29`) | Future Arrival / Capture Leak | `+1000s` Shift Drift | Padding Drift | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TAF-QueryCrossModal` | `Agent_A` | Novel #1 | `False` | `2,001,448 / 2,001,705` | `7,989,721` | `32,093,125` | `0.0 / 0.0` | `0.0` | `1.13e-6` | **PASS** |
| `TAF-MultiScaleAnchor` | `Agent_A` | Novel #2 | `False` | `2,000,961 / 2,001,154` | `8,009,382` | `32,085,669` | `0.0 / 0.0` | `0.0` | `5.96e-7` | **PASS** |
| `OCG-EntityGraph-CT` | `Agent_B` | Novel #3 | **`True`** (`no_geo_prior` verified) | `1,998,101 / 1,998,278` | `8,003,173` | `32,007,049` | `0.0 / 0.0` | `0.0` | `7.45e-7` | **PASS** |
| `OCG-BilinearJ-CT` | `Agent_B` | Novel #4 | **`True`** (`no_geo_prior` verified) | `1,999,985 / 2,000,166` | `7,996,353` | `31,996,481` | `0.0 / 0.0` | `0.0` | `9.54e-7` | **PASS** |
| `CTLD-KalmanSSM` | `Agent_C` | Novel #5 | `False` | `2,007,677 / 2,007,870` | `8,026,365` | `32,159,549` | `0.0 / 0.0` | `0.0` | `5.66e-7` | **PASS** |
| `CTLD-NeuralJumpODE` | `Agent_C` | Novel #6 | `False` | `2,000,381 / 2,000,558` | `8,012,717` | `31,983,805` | `0.0 / 0.0` | `0.0` | `8.94e-7` | **PASS** |
| `MRH-FastSlowCascade` | `Agent_D` | Novel #7 | `False` | `2,002,199 / 2,002,320` | `8,013,297` | `32,037,453` | `0.0 / 0.0` | `0.0` | `7.45e-7` | **PASS** |
| `MRH-HarmonicClockwork` | `Agent_D` | Novel #8 | `False` | `2,001,073 / 2,001,170` | `7,994,365` | `32,034,941` | `0.0 / 0.0` | `0.0` | `7.15e-7` | **PASS** |
| `PAEM-PartSlot` | `Agent_E` | Novel #9 | `False` | `1,999,995 / 2,000,156` | `7,991,821` | `32,141,385` | `0.0 / 0.0` | `0.0` | `3.05e-7` | **PASS** |
| `PAEM-SoftStageCache` | `Agent_E` | Novel #10 | `False` | `2,001,814 / 2,001,975` | `8,004,721` | `31,996,535` | `0.0 / 0.0` | `0.0` | `3.58e-7` | **PASS** |
| `Sync-ZOH-Age-Extrap` | `Agent_F` | Novel #11 | `False` | `2,001,149 / 2,001,342` | `8,002,133` | `31,944,209` | `0.0 / 0.0` | `0.0` | `8.34e-7` | **PASS** |
| `Sync-TimeAware-GRU` | `Agent_F` | Novel #12 | `False` | `2,000,773 / 2,000,966` | `7,992,145` | `31,974,961` | `0.0 / 0.0` | `0.0` | `8.34e-7` | **PASS** |
| `Sync-ZOH-Age` | `Agent_F` | Sync Challenger Control | `False` | `2,007,537 / 2,007,730` | `8,008,705` | `32,026,869` | `0.0 / 0.0` | `0.0` | `3.95e-7` | **PASS** |
| `Sync-LatestAge-MLP` | `Agent_F` | Low-Param Sync Control (`low_param_reference=True`) | `False` | `250,253 / 250,414` | `989,497` | `3,950,237` | `0.0 / 0.0` | `0.0` | `5.96e-7` | **PASS** |
| `Ref-MW-CTAttn` | `Reference` | Wrapped Exp013 Reference | `False` | `2,024,331 / 2,024,524` | `8,010,597` | `32,293,289` | `0.0 / 0.0` | `0.0` | `2.38e-7` | **PASS** |
| `Ref-LMW-Mamba` | `Reference` | Wrapped Exp013 Reference | `False` | `2,004,937 / 2,005,130` | `8,058,893` | `31,944,613` | `0.0 / 0.0` | `0.0` | `2.09e-7` | **PASS** |
| `Ref-Sync-ZOH-Grid` | `Reference` | Wrapped Exp013 Reference | `False` | `2,012,165 / 2,012,358` | `8,015,981` | `32,302,973` | `0.0 / 0.0` | `0.0` | `5.96e-7` | **PASS** |

### 2.3 Empirical Phase 0 Colab A100 GPU Environment, `bfloat16` Sanity, Drive Persistence & `test_sealed` Zero-Access Audit

Independently audited synced artifacts in `H:\我的云端硬盘\OpenGen-Research\Exp015_A100_Swarm\evidence\` (`phase0_env_report.json`, `phase0_smoke_summary.json`, `worker_concurrency_benchmark.json`, `campaign_status.json`, and `ledger_exp015.jsonl` Phase 0 rows) and `checkpoints\phase0_smoke\`:

1. **Colab A100 Hardware, MuJoCo 4.2.0 & Live CUDA Contract Audit (`phase0_env_report.json`, `2026-12-26T07:34:50Z`, `PID=15940`, `git_commit=a3628675c3189e1de834a91975245dc126938405`)**:
   - **Device**: `NVIDIA A100-SXM4-80GB` (`81,152.8 MiB` VRAM, Compute Capability `8.0`, `108` SMs, `bf16_supported=true`), `torch=2.14.1+cu130`, `mujoco=4.2.0` (`mujoco_available=true`).
   - **Full Colab A100 Pytest Suite**: **`228 / 228` behavioral tests passed** (including live MuJoCo 4.2.0 closed-loop physics rollouts; `1` expected non-`.git` tarball skip on `test_item8`).
   - **Live GPU Contract & Split Disjointness**: All `17 / 17` registered models (`12` novel + `2` sync controls + `3` references) passed `validate_candidate_contract` on CUDA (`0.0` future-arrival/capture leakage, `0.0` `N=0` output, `0.0` `+1000s` clock-shift diff, `batch_padding_max_diff ∈ [8.94e-8, 8.94e-7]`); `256` episodes/split verified `0` pairwise overlap across `train`, `val_select`, `test_sealed`, and `legacy_exp013_eval` for `reach`, `push`, `grasp`.
2. **`bfloat16` Mixed-Precision & High-Precision Timestamp Sanity**:
   - Global `phase0_env` `bf16_sanity`: **`passed = true`** (`bf16_autocast_tested = true`, `time_dtype = torch.float32`, `fp64_shift_roundtrip_err_s = 0.0`, `max_abs_diff_vs_fp32 = 2.53e-3`, `rel_l2_diff_vs_fp32 = 8.62e-3`).
   - Per-unit `phase0_smoke` `bf16_sanity`: **`passed = true` on `3/3` GPU units** (`fp64_shift_roundtrip_err_s = 0.0` on all 3 units; `rel_l2_diff_vs_fp32` = `6.00e-3` on `Ref-MW-CTAttn`, `4.29e-3` on `Ref-Sync-ZOH-Grid`, `4.63e-3` on `Sync-ZOH-Age`).
3. **Google Drive Persistence, Telemetry Completeness & `test_sealed` Zero-Access Verification (`phase0_smoke_summary.json` & `ledger_exp015.jsonl`, `2026-12-26T07:35:14Z`)**:
   - **`drive_writable = true`** (`/content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm`).
   - **`test_sealed_accessed = false` (`0` accesses)** — every smoke evaluation ran strictly on `eval_split = "val_select"`.
   - **`3 / 3` Smoke Units Completed & Cryptographically Verified on Local Synced Google Drive**:

| Unit ID | `n_params` | Steps (`Tokens`) | Throughput (`tok/s`) | GPU Wall (`s`) | Est. CU (`~13.08/h`) | Peak VRAM (`MiB`) | `bf16` Rel-L2 | Eval Split | `ckpt_best.pt` SHA-256 on Drive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `phase0_smoke__reach__Ref-MW-CTAttn__2M__s101` | `2,024,331` | `4` (`5,748`) | `4,482.7` | `5.82s` | `0.0211` | `106.95` | `6.00e-3` | `val_select` | `441a907af3bb...` (**SHA-256 MATCH**) |
| `phase0_smoke__reach__Ref-Sync-ZOH-Grid__2M__s101` | `2,012,165` | `4` (`5,748`) | `9,024.8` | `5.19s` | `0.0189` | `77.12` | `4.29e-3` | `val_select` | `48ab88e0af91...` (**SHA-256 MATCH**) |
| `phase0_smoke__reach__Sync-ZOH-Age__2M__s101` | `2,007,537` | `4` (`5,748`) | `6,583.6` | `5.99s` | `0.0218` | `76.42` | `4.63e-3` | `val_select` | `f372d9b9f7ce...` (**SHA-256 MATCH**) |

   - **Total Phase 0 Smoke GPU Cost**: `17.001s` GPU wall time (`0.0618` estimated CU, explicitly annotated as wall-time estimate at `~13.08 CU/hour`). Dual `sr_legacy` + `sr_corrected` and all 6 component-wise 25D state groups (`joint`, `ee`, `object`, `relative_ee_to_obj_and_goal`, `contact_and_touch`, `gripper`) confirmed present in every ledger row under `S0_nominal` and `S5_pure_ooo_arrival`.
4. **Empirical 1-vs-2 Worker GPU+MuJoCo Concurrency Micro-Benchmark (`worker_concurrency_benchmark.json`, `2026-12-26T07:35:56Z`)**:
   - Measured `1` worker = `15.073s` (`peak_vram = 156.7 / 81,152.8 MiB`) vs `2` workers = `12.163s` (`speedup_2_over_1 = 1.239x < 1.25x` pre-registered threshold).
   - **Audit Verdict**: `colab_campaign.py` properly enforced Section V GPU queue governance by selecting **`mode_selected = "single_process"` (`workers = 1`)** (`current_phase = "phase1_screen"`, `last_error = null`).

---

## 3. Phase 1 Screening Audit Log (In Progress on Colab A100 — `PID=15940`, Single-Process Queue)
- [ ] Verify all screened runs use identical `train` trajectories and rank top-3 novel candidates **exclusively on `val_select`** (`test_sealed` untouched).
- [ ] Verify ledger records `n_params`, `gpu_wall_time_s`, `training_steps`, `estimated_cu`, `peak_vram_mib`, `tokens_per_sec`, `checkpoint_sha256`, and dual `sr_legacy` + `sr_corrected` metrics.

## 4. Phase 2 Multi-Seed Confirmation Audit Log (Pending Colab A100 Execution)
- [ ] Verify frozen-weight evaluation across paired seeds on `test_sealed` under orthogonal stress suite (`S0`–`S9` + fixed vision delay scan `10–400 ms`) and `ArmGrasp3D` 6-stage funnel.

## 5. Phase 3 Parameter & Compute Scaling Audit Log (Pending Colab A100 Execution)
- [ ] Verify matched `2M → 8M → 32M` parameter budgets, identical training token/step budgets or wall-clock curves, and absence of OOM/NaN divergence.

## 6. Phase 4 Mechanistic Falsification Audit Log (Pending Colab A100 Execution)
- [ ] Verify all 10 counterfactual interventions from `exp015/falsification.py` (`no_timestamps`, `shuffled_timestamps`, `no_modality_id`, `no_age`, `no_cross_modal`, `no_geo_prior`, simultaneous permutation, future-arrival spike probe, extreme rate ratios, `400 ms` delay + `1.0 s` blackout) match pre-registered falsification criteria.
