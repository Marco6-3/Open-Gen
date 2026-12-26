# Exp015 Agent D Proposal: Multi-Rate Hierarchical Networks

- **Author**: `agent-d` (Agent D — Multi-Rate Hierarchical Networks Researcher)
- **Branch**: `research/exp015-a100-architecture-swarm`
- **Model Module**: `exp015/models/agent_d.py`
- **Test Module**: `exp015/tests/test_agent_d.py`
- **Novel Ranked Candidates (`<= 2`)**:
  1. `MRH-FastSlowCascade` (`uses_geometric_prior = False`)
  2. `MRH-HarmonicClockwork` (`uses_geometric_prior = False`)

> **Epistemic Note**: Rate-cascade and harmonic tick concepts in `docs/ARCHITECTURE.md` (§4–§6) are treated strictly as our own reconstructive design inspiration, never as official Generalist architecture specification. Likewise, mechanistic interpretations of `Exp013` are treated as falsifiable hypotheses to test under single-variable perturbations (`S0`–`S9`) and Phase 4 counterfactuals (`F01`–`F10`).

---

## Motivation: Why Native Multi-Rate Hierarchies?

`Exp013` exposed a sharp empirical dichotomy between single-grid synchronous resampling (`Sync-ZOH-Grid`) and single-bag irregular event models (`MW-CTAttn`, `LMW-Mamba`, `Mamba-Dt`):

1. **`MW-CTAttn` already contains 4 layers of cross-source self-attention** in `exp011_mve/models.py`, yet achieved only `8.3%` on `ArmReach3D` (vs. `94.4%` for `Sync-ZOH-Grid`) while outperforming `Sync-ZOH-Grid` on unseen `ArmPush3D` perturbations (`37.4%` vs. `27.5%`). A plausible, testable reason is **not** absence of early cross-source attention, but **timescale-aliasing in a shared uni-modal event bag**: when `30–60` high-rate `PROPRIO`/`WRIST` tokens and `3–12` sparse `VISION` tokens compete inside one softmax pool (weighted by per-source `log w_j`), attention blurs the instantaneous boundary joint state `q(t_now)` over historical proprioception packets while lacking co-aligned multi-sensor state vectors at each control timescale.
2. **Conversely, single-grid `Sync-ZOH-Grid` forces every modality onto one uniform `20 ms` grid without staleness or inter-stream lag compensation**: under `180 ms` vision transport delay (`C4`) or `0.60 s` dual-sensor blackout (`C5`), stale visual target/end-effector coordinates are pasted repeatedly onto `t_now` as if freshly observed, causing `-41.0` to `-54.2` percentage-point closed-loop collapses.

Agent D tests whether **decoupling sensor modalities onto native multi-rate temporal streams**—preserving exact per-modality boundary readings + continuous-time integral filtering at each modality's natural bandwidth, coupled via hierarchical bidirectional cross-rate operators and explicit inter-stream time-lag (`dt_fast_minus_slow`) conditioning—resolves both failure modes simultaneously **without any hardcoded geometric or kinematic priors** (`uses_geometric_prior = False`).

---

## Candidate 1: `MRH-FastSlowCascade`

### 1. Research Hypothesis
Separating high-bandwidth local-frame proprioception and contact/inertial sensing (`PROPRIO [0:14)` + `WRIST [23:30)` on a `32`-tick fast stream, `Δτ_fast ≈ 19.4 ms`) from sparse, transport-delayed world-frame scene sensing (`VISION [14:23)` on an `8`-tick slow stream, `Δτ_slow ≈ 85.7 ms`)—coupled via bidirectional causal cross-rate attention + multiplicative FiLM conditioning and **retrospective latent lag-displacement readout** `h_fast(t_now) - h_fast(t_last_vis)` conditioned on `dt_fast_minus_slow`—will match synchronous baselines on `ArmReach3D` (`S0`–`S2`) while substantially outperforming `Ref-Sync-ZOH-Grid` and `Sync-ZOH-Age` under large vision transport delays (`120–400 ms`, `S3`–`S5`) and `20:1`–`40:1` sparse vision (`S1`, `F09a`).

### 2. Proposed Mechanism
1. **Strict `float64` Causal Gate & Shift-Invariant Relative Time Rebasing**:
   - Filters arrived packets using `t_capture <= t_now + 1e-11` and `t_arrival <= t_now + 1e-11` in `torch.float64` (where `t_now = q_times[:, 0:1]`), zeroing masked payloads via `torch.where` prior to any projection.
   - All timestamps are immediately rebased to `rel_t = t_capture - t_now` in `torch.float64` before `FP32` rotary/sinusoidal evaluation, guaranteeing exact `+1000 s` global clock-shift invariance.
2. **Per-Modality Native-Rate Tick Aggregators (`PerModalityCausalTickAggregator`)**:
   - Fast modalities (`PROPRIO`, `WRIST`) aggregate onto `R_fast = 32` relative ticks on `[-window_s, 0]`; `VISION` aggregates onto `R_slow = 8` relative ticks on `[-window_s, 0]`.
   - At each tick `τ`, each modality computes exact `float64` staleness `age_m(τ) = τ - t_last_m(τ)`, presence `has_m(τ)`, and a **tie-averaged permutation-invariant boundary state** `v_last_m(τ)`, which seeds a multi-head `RelativeCTRoPE` + multi-scale exponential decay + Radon-Nikodym measure-biased cross-attention over raw within-modality events `t_j <= τ` (with an invariant learnable null key/value slot so missing modalities never produce `NaN`).
   - At Layer 0 of the fast stream, `PROPRIO` and `WRIST` latents + intra-fast lag `(age_wrist - age_prop)` fuse immediately into `h_fast`.
3. **Hierarchical Bidirectional Cross-Rate Stages (`FastSlowHierarchicalStage`)**:
   - **Intra-stream causal evolution**: `h_fast` (`32` ticks) and `h_slow` (`8` ticks) each evolve via causal `RelativeCTRoPE` self-attention + Pre-LN FFN.
   - **Bottom-Up (`Fast -> Slow`)**: Each slow tick `τ_s` causally attends to fast ticks `τ_f <= τ_s`, allowing high-rate joint motion and wrist contact impulses to propagate object/end-effector state belief across sparse or blacked-out camera intervals.
   - **Top-Down (`Slow -> Fast`)**: Each fast tick `τ_f` causally attends to slow ticks `τ_s <= τ_f` and applies multiplicative FiLM modulation `tanh(γ) * LN(h_fast) + β`, enabling multi-layer nonlinear joint-target coupling (`J(q)^T Δp` learned purely from data).
4. **Retrospective Latent Lag-Displacement Readout (`dt_fast_minus_slow`)**:
   - Queries the encoded fast trajectory `h_fast` at the slow stream's latest capture timestamp `t_last_vis` via `RelativeCTRoPE` attention to recover `h_fast(t_last_vis)`, forming the latent kinematic displacement `Δh_fast = h_fast(t_now) - h_fast(t_last_vis)` accumulated *during* the exact camera delay interval `[t_last_vis, t_now]`.
   - Fuses evolved `[fast_q, slow_q, Δh_fast]` with Fourier-encoded `[dt_fast_minus_slow, age_q_0..2, rel_q, has_0..2]` to emit `(pred [B, Q, d_out], latent [B, Q, d_model])`.

### 3. Predicted Failure Modes
1. **Extreme Rate Inversion (`S2_freq_inverted` `(15, 30, 80) Hz` and `F09b` `(8, 40, 100) Hz`)**: Because `VISION` is assigned to the `8`-tick (`~85.7 ms`) slow stream while `PROPRIO` is on the `32`-tick fast stream, `30–40 Hz` vision experiences mild temporal downsampling onto `8` ticks while `8–15 Hz` proprioception sits sparsely on `32` ticks. (Directly addressed by Candidate 2 `MRH-HarmonicClockwork`!)
2. **Prolonged Dual Blackout Exceeding Window (`F10b` `1.0 s` blackout > `0.60 s` window)**: Once both `PROPRIO` and `VISION` have zero events left inside `[t_now - 0.60s, t_now]`, `has_prop = False` and `has_vis = False`, forcing reliance purely on `WRIST` (`ee_vel, cforce, touch`) + learned missing-modality priors without absolute joint angle anchoring.

### 4. Minimal Implementation
Implemented in `exp015/models/agent_d.py` (`MRHFastSlowCascadeModel`), parameterized cleanly across three scales:
- `scale="2M"`: `d_model=120, n_heads=6, n_stages=2, d_ff=288, d_agg_ff=220` (`2,002,199` params at `d_out=29`; `2,002,320` at `d_out=30`).
- `scale="8M"`: `d_model=224, n_heads=8, n_stages=3, d_ff=460, d_agg_ff=376` (`8,013,297` params at `d_out=29`; `8,013,522` at `d_out=30`).
- `scale="32M"`: `d_model=408, n_heads=12, n_stages=4, d_ff=872, d_agg_ff=720` (`32,037,453` params at `d_out=29`; `32,037,862` at `d_out=30`).

### 5. Required Ablation
Supports `model.ablate_mode` in-place for Phase 4 mechanistic falsification:
- `"no_age"`: Zeroes all per-tick observation ages `age_m(τ)`, intra-fast sensor lags, retrospective lag displacement `Δh_fast = 0`, and readout `dt_fast_minus_slow = 0`, isolating explicit cross-rate staleness/lag compensation.
- `"no_cross_modal"`: Disables Layer-0 cross-fast MLP, all bidirectional `Fast <-> Slow` cross-rate blocks, `Δh_fast`, and `cross_readout_mlp`, evaluating each modality stream strictly additively (`∂²pred / (∂vals_m ∂vals_m') == 0` for `m != m'`).
- `"no_timestamps"`: Collapses all valid relative event/query timestamps and measure weights to constants (`rel_t = 0, rel_q = 0, w = 1, age = 0`).
- `"no_modality_id"`: Routes all causally valid packets uniformly without `source_ids` filtering.

### 6. Compute Estimate
- **Token Complexity per Forward**: Fast self-attn `32^2 = 1,024`, Slow self-attn `8^2 = 64`, Cross-rate `2 × 32 × 8 = 512` (`~1,600` attention pairs/stage vs. `108^2 = 11,664` for raw-event full attention — **`7.3×` fewer attention pairs**!).
- **Colab A100-SXM4-40GB Estimate (`bfloat16` GEMM + `fp32/fp64` time)**:
  - Phase 1 screening (`2M`, batch size `128`, 1 seed × Reach/Push): `~2.2 ms/step`, `~35–50 s` training + `~25 s` MuJoCo closed-loop eval per task (`~0.03` A100 GPU-hours / `~0.40 CU` per unit at `~13.08 CU/hr` reference estimate), peak VRAM `< 1.2 GiB`.
  - Phase 3 scaling (`8M` / `32M`): `~4.5 ms/step` (`8M`) and `~11 ms/step` (`32M`), peak VRAM `< 4.5 GiB`.

### 7. Falsification Criterion
1. **Advantage over Single-Grid Synchronous Control**: If `MRH-FastSlowCascade` fails to outperform `Ref-Sync-ZOH-Grid` by at least `+10` percentage points on delayed vision conditions (`S3_fixed_delay_180ms`, `S5_pure_ooo_arrival`, and `180–400 ms` fixed-delay scan) **or** fails to beat `Sync-ZOH-Age` on sparse/delayed multi-rate conditions (`S1`, `S3`, `S5`, `S9`) on `val_select`/`test_sealed`, the dual-rate fast-slow stream hypothesis is falsified in favor of single-grid age-augmented resampling.
2. **Lag-Compensation Mechanism Falsification**: If setting `model.ablate_mode = "no_age"` (which zeroes `dt_fast_minus_slow` and retrospective `Δh_fast`) causes `< 3%` degradation on `180–400 ms` delayed vision rollouts, then explicit inter-stream lag conditioning is redundant and not the active causal mechanism.

---

## Candidate 2: `MRH-HarmonicClockwork`

### 1. Research Hypothesis
Encoding each sensor modality (`PROPRIO`, `VISION`, `WRIST`) **first at its own un-quantized irregular event timestamps** via dedicated within-modality causal continuous-time self-attention—and then projecting **all** modalities onto a **3-band `1 : 2 : 4` Harmonic Clockwork Tick Cascade** (`H1: 40` ticks @ `15 ms` / `66.7 Hz` reflex band; `H2: 20` ticks @ `30 ms` / `33.3 Hz` kinematic band; `H3: 10` ticks @ `60 ms` / `16.7 Hz` scene/horizon band) coupled with pairwise cross-modality lag conditioning `(dt_01, dt_02, dt_12)`—will preserve sub-`15 ms` contact/tactile transients for `ArmPush3D`/`ArmGrasp3D` **and** remain robust under inverted sensor rates (`S2_freq_inverted`: `15 Hz` proprio, `30 Hz` vision, `80 Hz` wrist; `F09b`: `(8, 40, 100) Hz`) where fixed modality-to-rate assignments degrade.

### 2. Proposed Mechanism
1. **Stage 1 — Modality-Native Irregular Continuous-Time Event Encoders (`PerModalityNativeEventEncoder`)**:
   - Before any tick resampling, each modality `m in {0, 1, 2}` runs causal `RelativeCTRoPE` + measure-weighted self-attention strictly over *its own* arrived events `{(rel_t_j, v_{j,m})}`. This extracts un-aliased within-modality physical derivatives (e.g., irregular force impulses `dF/dt`, joint velocity changes, or visual object motion vectors) without grid quantization error or cross-modality token crowding.
   - Extracts each modality's exact tie-averaged latest un-gridded event latent `z_native_last_m` and latest capture time `t_last_m` (in `float64`) for a direct low-latency reflex skip path to readout.
2. **Stage 2 — 3-Band `1 : 2 : 4` Harmonic Tick Projectors (`HarmonicBandProjector`)**:
   - Projects all `M = 3` native latent streams onto three harmonically aligned relative tick grids ending simultaneously at `t_now`:
     - `H3` (`10` ticks, `60 ms` spacing, broad decay `0.10–1.5`): persistent scene & blackout memory band;
     - `H2` (`20` ticks, `30 ms` spacing, medium decay `0.25–3.0`): coordinated arm-object kinematics band;
     - `H1` (`40` ticks, `15 ms` spacing, sharp decay `0.60–6.0`): fast contact/slip reflex band.
   - Because every modality projects into all three harmonic bands along with its exact per-band staleness `age_{m,b}(τ)` and presence `has_{m,b}(τ)`, rate inversion (`VISION` faster than `PROPRIO`) automatically routes high-rate visual updates through `H1`/`H2` and sparse proprioception through `H3` without architectural reconfiguration.
3. **Stage 3 — Bidirectional Clockwork Conditioning Trunk (`ClockworkCascadeStage`)**:
   - Coupled top-down (`H3 -> H2` causal attention; `H2 -> H1` causal attention + multiplicative FiLM gating) and bottom-up (`H1 -> H2` and `H2 -> H3` causal feedback) across `n_stages` blocks.
4. **Stage 4 — Multi-Harmonic + Native-Reflex Pairwise-Lag Readout**:
   - Combines horizon-decayed `[q_H1, q_H2, q_H3]` with the direct un-gridded native modality skip paths `sum_m ψ_m(z_native_last_m · exp(-λ_m (q_t - t_last_m)))` and Fourier-encoded pairwise inter-modality lags `(t_last_0 - t_last_1, t_last_0 - t_last_2, t_last_1 - t_last_2)`.

### 3. Predicted Failure Modes
1. **Higher Parameter Dilution per Band at `2M` Scale**: Splitting representation width across `3` modality encoders + `3` harmonic bands constrains `d_model = 96` at `scale="2M"` (compared to `d_model = 192` in single-stream transformers), which could limit fine static IK precision on `ArmReach3D` at `2M` relative to `8M`/`32M` (testable directly in Phase 3 scaling!).
2. **High-Noise Burst Duplication (`S8_dup_burst_4x`)**: Simultaneous or near-simultaneous burst duplicates with noisy payloads could perturb the sharp-decay `H1` (`15 ms`) reflex band more than `H2`/`H3` if within-modality attention overfits local boundary values.

### 4. Minimal Implementation
Implemented in `exp015/models/agent_d.py` (`MRHHarmonicClockworkModel`):
- `scale="2M"`: `d_model=96, n_heads=6, n_stages=2, d_ff=176` (`2,001,073` params at `d_out=29`; `2,001,170` at `d_out=30`).
- `scale="8M"`: `d_model=176, n_heads=8, n_stages=3, d_ff=336` (`7,994,365` params at `d_out=29`; `7,994,542` at `d_out=30`).
- `scale="32M"`: `d_model=312, n_heads=12, n_stages=4, d_ff=792` (`32,034,941` params at `d_out=29`; `32,035,254` at `d_out=30`).

### 5. Required Ablation
Supports `model.ablate_mode` in-place:
- `"no_age"`: Zeroes per-band observation staleness `age_{m,b}(τ)`, native skip staleness decay `(q_t - t_last_m) -> (q_t - t_now)`, and all pairwise inter-modality time lags `dt_ij = 0`.
- `"no_cross_modal"`: Bypasses the cross-modal harmonic clockwork trunk and predicts strictly via the sum of independent Stage-1 native modality streams (`∂²pred / (∂vals_m ∂vals_m') == 0` for `m != m'`).
- `"no_timestamps"`: Zeroes all relative event/query timestamps, measure weights, ages, and lags.
- `"no_modality_id"`: Disables `source_ids` routing so all valid packets enter every modality encoder identically.

### 6. Compute Estimate
- **Token Complexity per Forward**: Stage-1 sparse per-modality event self-attn (`~3 × 36^2 ≈ 3,888` active pairs, batched as `3 × N^2` masked SDPA/GEMM) + Stage-3 harmonic self-attn (`10^2 + 20^2 + 40^2 = 2,100` pairs) + harmonic couplers (`200 + 800 = 1,000` pairs).
- **Colab A100-SXM4-40GB Estimate**:
  - Phase 1 screening (`2M`, batch size `128`): `~3.1 ms/step`, `~50–70 s` training + `~30 s` closed-loop eval per task (`~0.04` A100 GPU-hours / `~0.52 CU` per unit), peak VRAM `< 1.5 GiB`.
  - Phase 3 scaling (`8M` / `32M`): `~6.0 ms/step` (`8M`) and `~14 ms/step` (`32M`), peak VRAM `< 5.5 GiB`.

### 7. Falsification Criterion
1. **Rate-Inversion & Contact Transient Advantage**: If `MRH-HarmonicClockwork` does **not** outperform `MRH-FastSlowCascade` on rate-inverted perturbations (`S2_freq_inverted`, `F09b_multirate_8_40_100`) **and** does not improve `ArmPush3D` contact / `ArmGrasp3D` stage `s3_close -> s4_lift` conversion over `Ref-MW-CTAttn` and `Ref-Sync-ZOH-Grid`, then the 3-band modality-agnostic harmonic clockwork hierarchy adds complexity without empirical benefit and is falsified.
2. **Scaling-Width Bottleneck Test (Phase 3)**: If `MRH-HarmonicClockwork` lags at `2M` due to `d_model = 96` width partitioning, its relative gain from `2M -> 8M -> 32M` should exceed single-stream baselines; failure to scale steeper or match top architectures at `8M`/`32M` falsifies the multi-band width-allocation trade-off.
