# Exp015 Pre-Registered Mechanistic Failure Analysis & Adversarial Falsification Protocol

- **Author**: `falsifier-h` (Agent H: Mechanistic Analysis & Falsification Researcher)
- **Branch**: `research/exp015-a100-architecture-swarm`
- **Registration Status**: **Locked Prior to Colab A100 Phase 1–4 Training** (Zero post-hoc threshold tuning permitted)
- **Companion Executable Battery**: [falsification.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp015/falsification.py) · [test_falsification.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp015/tests/test_falsification.py)

> **Epistemic Hygiene Rule.** Third-party reconstruction notes in [docs/ARCHITECTURE.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/docs/ARCHITECTURE.md) are design inferences, **not** official Generalist AI architecture specifications. Likewise, all narrative explanations stated in [REPORT_EXP012.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/REPORT_EXP012.md) and [REPORT_EXP013.md](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/REPORT_EXP013.md) are treated here strictly as **competing, falsifiable mechanistic hypotheses**.

---

## 1. Competing Mechanistic Hypotheses for Exp013's Six Core Empirical Observations

A rigorous architecture search must not anchor on a single post-hoc story for why previous models succeeded or failed. Direct code audit of [exp011_mve/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011_mve/models.py), [exp011b/mve3_causal.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011b/mve3_causal.py), [exp012/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/models.py), [exp013/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/models.py), [exp013/mujoco_arm_env.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py), and [summary_exp013.json](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/evidence/summary_exp013.json) reveals substantial counter-evidence against single-cause explanations across all 6 empirical observations of `Exp013`.

### Observation 1: `ArmReach3D` Dichotomy (`Sync-ZOH-Grid` `94.4%` vs Native Async `0.8%–8.3%`, while `Trans-IndexPE` hits `16.0% ± 9.7%` and `29.2%` on `s202`)

- **Prior Narrative (`H1.0` — "Late Cross-Modal Fusion Only at Final Cross-Attention Readout")**:
  `REPORT_EXP013.md` §2.1 attributed `MW-CTAttn`'s `8.3%` Reach success rate to *"single-modality event bags postponing cross-modal fusion until the final cross-attention readout"*, preventing early computation of damped Jacobian inverse kinematics $\Delta q = J(q)^\top (p_{\text{goal}} - p_{\text{ee}})$.
- **Direct Code & Empirical Counter-Evidence Refuting `H1.0` as Sufficient**:
  1. In `AsyncTransformerModel` ([exp011_mve/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011_mve/models.py#L253-L296)), `MW-CTAttn` executes **4 full layers of all-to-all multi-source self-attention** (`self.layers`) over the joint `PROPRIO + VISION + WRIST` event stream *before* `QueryCrossAttnDecoder`. Cross-modal attention already occurs at Layer 0.
  2. `Trans-IndexPE` ([exp012/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp012/models.py#L37-L115)) uses the **exact same** single-modality event tokenization (`val_proj(vals) + src_emb(source_ids)`), **exact same** 4-layer Transformer encoder width/depth (`d_model=192, n_heads=6, n_layers=4, d_ff=704`), and **exact same** 1-layer query cross-attention readout—yet on `ArmReach3D` `C0` seed `202`, `Trans-IndexPE` achieved **`29.17%` SR (`NRMSE = 0.1361`)**, `3.5×` higher than `MW-CTAttn`'s `8.33%` mean!
- **Competing Mechanistic Hypotheses**:
  - **`H1.1` (Per-Source Trapezoidal Measure-Weight Suppression of `50–100 Hz` Proprioception + Half-Weight Recency Penalty + Long-Horizon RoPE Mismatch)**:
    In `compute_local_measure_dt_safe` ([exp011b/mve3_causal.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp011b/mve3_causal.py#L53-L74)), trapezoidal quadrature weights $w_j$ are computed *independently per source $m$* so $\sum_{j \in m} w_j \approx W = 0.60\text{s}$ for each modality. At `(50, 20, 50) Hz` (`C0`) and `(100, 5, 100) Hz` (`C1`), `w_vis / w_prop` equals `2.5×` (`+0.92` logits) to `20×` (`+3.00` logits) inside a single shared softmax (`attn_bias += alpha_h * log(w_j)`), systematically suppressing high-rate `50–100 Hz` joint-angle `PROPRIO` tokens relative to sparse `VISION` tokens. Worse, the boundary rule `wm[-1] = 0.5 * (tm[-1] - tm[-2]) + 0.5 * max(t_end - tm[-1], 0)` assigns the **freshest reading at $t_{\text{now}}$ half the measure weight (`-0.693` logits)** of interior historical readings, while `MultiHeadTimeAttention` has **zero exponential recency decay** $-\gamma(t_{\text{now}} - t_j)$ and `ContinuousTimeRoPE` uses `min_period=0.05s, max_period=20.0s` (`11/16` frequency pairs exceed the `0.60s` window). Uniform quadrature over `0.60s` during `0.55 m/s` arm motion smears $q(t)$ and $p_{\text{ee}}(t)$ across `15–30 cm`, exceeding the `2.8 cm` Reach settle ball.
  - **`H1.2` (Single-Query Cross-Attention Rank Bottleneck & Post-Alignment FFN Depth Starvation)**:
    Even with 4 encoder self-attention layers, each encoder token $j$ remains anchored at its own historical capture time $t_j$ and single-modality residual stream (`PROPRIO` tokens exist at `20 ms` ticks while `VISION` tokens exist at asynchronous timestamps). At readout, `QueryCrossAttnDecoder` uses **one static `192D` query vector** (`6` heads $\times 32\text{D}$) to linearly superpose `q(t_now)`, `ee_pos`, `goal_pos`, and `ee_vel`, leaving **only 1 FFN block** (`192 -> 704 -> 192`) to compute the nonlinear bilinear product $J(q)^\top \Delta p$. By contrast, `Sync-ZOH-Grid` concatenates `[PROPRIO, VISION, WRIST]` into one co-temporal frame vector *before* Layer 0 (`frame_proj`) and passes that joint vector through **5 sequential FFN blocks** at $\tau_{G-1} = t_{\text{now}}$.
  - **`H1.3` (12D State Supervision Mismatch — Omission of Joint Angles `q(4)` Under Large `±0.85 rad` Yaw Randomization + Action Target Saturation Scaling)**:
    In `Exp013`, `STATE_TARGET_DIM = 12` supervised only Cartesian `[ee_pos(3), ee_vel*0.4(3), obj_pos(3), goal_pos(3)]`, **completely omitting joint configuration `q(4)` and `qvel(4)`** ([exp013/mujoco_arm_env.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L378)). In `ArmReach3D`, initial base yaw `j_yaw` spans `[-0.85, +0.85] rad` (`~97°`), rotating $J(q)$ by nearly `90°` across episodes so identical Cartesian vectors $\Delta p$ map to orthogonal $\Delta q$ directions depending on $q$. Auxiliary state MSE pressured the shared `192D` query readout `h_q` to encode Cartesian positions while discarding `q`. Simultaneously, `act = clip(dq * 0.02 / 0.04, -1, 1)` saturates at `±1.0` during ballistic approach (`||Δp|| >= 14 cm`) and shrinks below `0.05` inside the `2.8 cm` settle radius, causing global L2 action MSE to under-weight fine terminal damping.
  - **`H1.4` (Evaluator Settle-Window Substep Bug `30ms` vs `300ms` & Seed Offset Mismatch `ep*17` vs `ep*29`)**:
    `check_episode_success` sliced `history_snaps[-15:]` on `500 Hz` physics substeps (`15 * 0.002s = 30 ms` instead of `0.30s = 150` substeps), rewarding trajectories that only grazed the goal at `t = 2.97s`, while closed-loop evaluation (`ep*29`) and oracle demonstrations (`ep*17`) sampled disjoint initial states for `ep = 1..47`.

---

### Observation 2: `Sync-ZOH-Grid` Collapse on `ArmReach3D` Under `C4` Delay+OOO (`-41.0%`: `94.4% -> 53.5%`) and `C5` Blackout (`-54.2%`: `94.4% -> 40.3%`)

- **Prior Narrative (`H2.0` — "Structural Failure of Synchronous Grid Resampling")**:
  Synchronous fixed-grid ZOH smears asynchronous trajectories into staleness-blind steps and therefore requires replacement by native continuous-time token models.
- **Competing Mechanistic Hypotheses**:
  - **`H2.1` (Staleness Blindness Without Explicit Observation Age $\Delta \tau_m$, Not Synchronous Framing Itself)**:
    `Sync-ZOH-Grid` fed `[gathered_vals_m, has_m]` without observation age $\Delta \tau_m = \tau_g - t_{\text{cap},m}$. Under `180 ms` vision delay (`9` control ticks at `0.55 m/s` $\approx 10\text{ cm}$ perceived EE lag) while training only saw `6–22 ms` delay, an age-blind feedback controller treats `180 ms`-old `ee_pos` as current `ee_pos` and continues driving past the goal (limit-cycle overshoot). If appending scalar age $\Delta \tau_m$ and causal 2-packet finite-difference velocity on the *exact same* synchronous grid (`Agent F`) eliminates the `-41%` drop, then **synchronous framing was never the bottleneck**.
  - **`H2.2` (`Exp013-C4` Five-Way Confound)**:
    `C4` simultaneously altered rates `(50,20,50) -> (80,8,80)`, clock (`periodic -> poisson`), mean vision delay (`18ms -> 180ms`), delay jitter (`0 -> 70ms LogNormal`), and arrival out-of-orderness. Without single-variable decomposition (`S1..S8` in `Exp015`), `C4` cannot separate pure mean-delay lag (`S3`) from jitter (`S4`), arrival permutation (`S5`), or sparse vision (`S1`).
  - **`H2.3` (`float32 + 1e4` ULP Precision Loss in `SyncZOHResampleModel._resample_zoh`)**:
    Line 109 of [exp013/models.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/models.py#L109) computed `t_f + idx_tie + 1e4` in `float32`, where `ULP(10000.0) = 2^-10 ≈ 0.977 ms`, completely rounding away `idx_tie = 1e-7 * k` and corrupting sub-millisecond tie resolution.

---

### Observation 3: Complete Architecture Rank Reversal on `ArmPush3D` (`MW-CTAttn` `#1` on `C1–C5` at `37.4%` & `45.1%` on `C4`, While `Sync-ZOH-Grid` Drops to `27.5%` Despite `#1` 12D State EstNRMSE `0.1461`)

- **Two Quantitative Anomalies in `summary_exp013.json` Requiring Mechanistic Explanation**:
  1. **Non-Monotonic Information Paradox in `MW-CTAttn` (`H3.1`)**: On `ArmPush3D`, `MW-CTAttn` ranked **last (`5th/5`) at training frequency `C0` (`28.5%`)**, behind `Trans-IndexPE` (`44.4%`), `Mamba-Dt` (`41.7%`), `Sync-ZOH-Grid` (`32.6%`), and `LMW-Mamba` (`29.9%`). Yet when `75%` of vision frames were **deleted** (`C1` `5 Hz` vision), `MW-CTAttn` SR **jumped `+10.4%` (`28.5% -> 38.9%`)**; when vision was both thinned to `8 Hz` and **delayed by `180 ms`** (`C4`), SR **jumped `+16.7%` (`28.5% -> 45.1%`)**! Deleting and delaying sensor observations cannot improve a Bayes-optimal causal estimator. This strongly supports **`H1.1` (Historical Vision Token Dilution)**: at `20 Hz` (`12` vision tokens in `0.60s`), measure-weighted quadrature blurred puck/tip positions over `0.60s`, whereas thinning vision to `2–3` arrived tokens accidentally sharpened attention onto fewer vision keys!
  2. **Pooled 12D NRMSE vs Closed-Loop Contact Control Decoupling (`H3.2` & `H3.3`)**:
     - Why did `MW-CTAttn` (`8.3%` Reach) and `Mamba-Dt` (`1.4%` Reach) work at all on `ArmPush3D` (`37.4%` and `41.7%`)? Because `ArmPush3D` (`reset_episode` lines 321–336) initializes the arm in a **narrow radial corridor** (`j_shoulder=-1.05, j_elbow=1.65, j_wrist=-0.60` fixed, `puck_th ∈ [-0.40, +0.40]`), removing `ArmReach3D`'s global `97°` yaw Jacobian rotation ambiguity!
     - Why did `Sync-ZOH-Grid` lose closed-loop Push (`27.5%`) despite having the **lowest 12D `online_state_est_nrmse` (`0.1461` vs `MW-CTAttn`'s `0.2059`)**? Pooled 12D NRMSE is dominated by cross-episode variance of global coordinates `(ee_pos, obj_pos, goal_pos)`, while omitting `obj_vel` and `contact_force`. ZOH step-holding turns continuous sliding motion into `0`-velocity plateaus punctuated by sudden step discontinuities upon delayed packet arrival, causing lateral micro-corrections to chatter off the `3.4 cm`-radius cylindrical puck inside the `2.8 cm` push alignment corridor.

---

### Observation 4: `Trans-IndexPE` Training-Rate Illusion (`#1` on Push `C0` at `44.4%`, Collapsing `-27.8%` on `C1`, `-29.2%` on `C3`, and `0.0%` `3/3` Seeds on Grasp `C1`)

- **Mechanism (`H4.1` — Affine Index-to-Age Shortcut Under Stationary Clocks)**:
  Under quasi-periodic `(50, 20, 50) Hz` (`~120 Hz` aggregate), discrete arrival rank $N - 1 - k$ correlates tightly with physical age $t_{\text{now}} - t_k$ *and* provides unpenalized sharp addressing of the newest tokens `N-1, N-2, N-3`, explaining why `Trans-IndexPE` beat `MW-CTAttn` on both Reach `C0` (`16.0% vs 8.3%`) and Push `C0` (`44.4% vs 28.5%`). When rates shift to `(100, 5, 100) Hz` (`205 Hz`) or Poisson clocks (`C3`), fixed index offsets map to distorted physical $\Delta t$, turning learned finite-difference weights into catastrophic phase/gain errors.
- **Adversarial Lesson for Exp015**: Any candidate in Agents A–F that leaks discrete sequence order (e.g., arrival-order convolutions, non-time-indexed positional biases, or `108`-token arrival-truncation artifacts) will overfit `S0_nominal` and fail `F01/F02/F07` and `F09`.

---

### Observation 5: `Mamba-Dt` Streaming Asymmetry (`#1` on Push `C5` `0.60s` Blackout at `44.4%`, vs `-22.2%` OOO Collapse on `C4` and `0.9018` Zero-Step Collapse on `dysts S0_sync_20hz`)

- **Mechanistic Decomposition**:
  - **`H5.1` (Non-Commutative Arrival-Order Overwrite & $\Delta t = 0$ Gate Saturation)**: Raw streaming `Mamba-Dt` advances hidden state in arrival order (`dt = clamp(t[k] - t[k-1], min=1e-5)`). When a `180 ms`-delayed vision packet arrives after fresh proprioception (`t_cap[k] < t_cap[k-1]`), `dt` clamps to `1e-5` and overwrites current state beliefs with `180 ms`-stale positions. Conversely, under strictly synchronous multi-sensor arrival (`S0_sync_20hz`), consecutive events with $\Delta t = 0$ trigger repeated zero-step selective input injections in fixed source order, saturating recurrent gates (`NRMSE = 0.9018`).
  - **`H5.2` (Hidden Confound in `Exp013-C5` Blackout — Active `50 Hz` `WRIST` Stream + Exact `0.60s == Window` Alignment)**:
    In [exp013/mujoco_arm_env.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L500), `C5` blacked out only `m in (0, 1)` (`PROPRIO` and `VISION`) over `[0.80s, 1.40s]` (`0.60s` duration), leaving **`WRIST` (`m = 2`: `ee_vel`, `contact_force`, `touch`) active at `50 Hz`**, AND because the blackout duration (`0.60s`) equaled `ARM_WINDOW_S = 0.60s`, pre-blackout `t = 0.80s` `PROPRIO/VISION` tokens remained inside `[t_ctrl - 0.60s, t_ctrl]` until the exact end of the blackout (`t = 1.40s`)! Thus `C5` **never tested complete eviction of pre-blackout `PROPRIO` and `VISION` tokens from the `0.60s` sliding window**. Phase 4 **Intervention `F10` (`[0.60s, 1.60s]` `1.0s` blackout + `400 ms` vision delay)** closes this loophole by creating a `0.40s–0.80s` sub-interval where **zero** `PROPRIO` or `VISION` tokens exist in the window.

---

### Observation 6: Universal `ArmGrasp3D` Bottleneck (`3.1%–15.3%` Across All Models; `Sync-ZOH-Grid` `s303 = 0.0%`) & `LMW-Mamba` Anchor Phase Bottleneck

- **Competing Hypotheses for `ArmGrasp3D`**:
  - **`H6.1` (Bimodal/Discontinuous Expert Phase Switching Under Unimodal L2 Imitation)**: `expert_action_delta_q` for `grasp` ([exp013/mujoco_arm_env.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp013/mujoco_arm_env.py#L404-L429)) jumps discontinuously in both vertical target (`cube_z + 6.5 cm` $\to$ `cube_z + 0.2 cm` $\to$ `goal_z`) and jaw command (`grip_act: +1.0 -> -1.0`) across `1.4 cm` spatial and `1.2 N` tactile thresholds. Unimodal MSE regression averages across phase boundaries (`grip_act ≈ 0`), causing premature jaw closure before cube entry or upward lift before force closure.
  - **`H6.2` (Unsupervised Gripper/Tactile/Joint State & `6%` Window Subsampling)**: `Exp013` sampled only `12` random control ticks out of `200` per episode (`< 1` sample near the `2–3` tick grasp-closure instant!), omitted `q(4), grip_w(1), touch_force(1), obj_vel(3)` from `STATE_TARGET_DIM = 12`, and applied `DART` perturbation (`0.14`) only to arm joints `act[:4]`, never teaching jaw re-opening recovery.
  - **`H6.3` (Anchor Grid Phase Quantization in `LMW-Mamba` & Zero-Shot Chaos Boundary in `Exp013-A3`)**: Compressing irregular events onto `R = 36` (`16.7 ms`) or `R = 64` (`95 ms`) fixed anchors gave `LMW-Mamba` the best Grasp state NRMSE (`0.3114`) and `0.0` OOO drift, yet degraded fine phase extrapolation (`Exp012` long blackout `0.3011 vs 0.2680`), while `Exp013-A3` (`NRMSE ≈ 0.92–1.13`) reflects an identifiability limit of `1.5s` open-loop forecasting on unseen chaotic vector fields without online vector-field system identification.

---

## 2. Phase 4 Counterfactual & Stress Battery (`F01`–`F10`) Mapping

All 10 pre-registered interventions are implemented in [falsification.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp015/falsification.py) for **both** offline batch sensitivity diagnostics and closed-loop MuJoCo perturbation rollouts (`exp015/runner.py --phase phase4_falsify`):

| ID | Intervention | Implementation Hook | Primary Hypothesis / Shortcut Tested |
| :--- | :--- | :--- | :--- |
| **`F01`** | Remove physical timestamps | `times = 0` (clock-aligned `t_now = 0`, uniform weights) + `ablate_mode="no_timestamps"` | Verifies genuine physical-time reliance vs bag-of-values / index shortcuts (`H1.1, H4.1`) |
| **`F02`** | Shuffle physical timestamps | `perm(times)` across valid arrived tokens per sample | Breaks `(timestamp, payload)` pairing while preserving marginal timestamp distribution |
| **`F03`** | Remove modality tags | `source_ids = 0` and `model.ablate_mode = "no_modality_id"` | Tests explicit stream routing vs implicit 30D disjoint-slot linear shortcut |
| **`F04`** | Remove explicit observation age | `model.ablate_mode = "no_age"` | Tests whether explicit age $\Delta \tau_m = t_{\text{now}} - t_{\text{cap},m}$ causally drives delay compensation (`H2.1`) |
| **`F05`** | Disable cross-modal fusion | `model.ablate_mode = "no_cross_modal"` + modality-isolated additivity probe | Quantifies non-additive cross-modal synergy required for $J(q)^\top \Delta p$ (`H1.0, H1.2`) |
| **`F06`** | Remove explicit geometric priors | `model.ablate_mode = "no_geo_prior"` (`uses_geometric_prior=True`) | Separates general temporal representation gains from hardcoded coordinate engineering |
| **`F07`** | Simultaneous-timestamp permutation | Exact `dt = 0` multi-sensor tie injection + random valid-tie permutations | Exposes hidden arrival-index tie-breakers, `float32 + 1e4` ULP bugs, and `dt=0` SSM saturation (`H2.3, H5.1`) |
| **`F08`** | Future-arrival / future-capture leakage | Spike `vals = ±1000` on events with `t_arrival > t_now` (`+150ms` & `+0.3ms`) or `t_capture > t_now` | Zero-tolerance audit (`max_abs_diff <= 1e-6`) for causal and sub-ms precision leakage |
| **`F09`** | Extreme unseen multi-rate ratios | `F09a`: `(120, 3, 120) Hz` (`40:1`, `~146` events/window); `F09b`: `(8, 40, 100) Hz` (starved `8 Hz` proprio) | Tests `>108` truncation bias, `40:1` softmax density starvation (`H1.1`), and fast/slow hierarchy inversion |
| **`F10`** | Extreme vision delay + prolonged blackout | `F10a`: `400ms` vision delay; `F10b`: `[0.60s, 1.60s]` (`1.0s`) `PROPRIO+VISION` blackout; `F10c`: combined `400ms + 1.0s` blackout | Forces `100%` eviction of `PROPRIO+VISION` from the `0.60s` window (`[1.20s, 2.00s]` effective vision blind spot; `H5.2`) |

---

## 3. Pre-Registered Falsification Criteria for Agents A–F (Locked Before GPU Training)

### 3.1 Global Hard Disqualifiers (Applicable to Every Candidate in Agents A–F)

1. **Causal Leakage Disqualifier (`F08`)**: Any candidate exhibiting `max_abs_leakage > 1e-5` under `future_arrival` (`t_capture <= t_now < t_arrival`), `future_capture` (`t_capture > t_now`), or sub-millisecond future arrival (`t_arrival = t_now + 3e-4`) is **immediately disqualified**.
2. **Simultaneous-Event Symmetry Disqualifier (`F07`)**: Any candidate claiming arrival-order / set / simultaneous-timestamp invariance whose prediction drifts by `max_perm_abs_diff > 1e-4` under permutation of co-temporal (`dt = 0`) events has its symmetry claim **falsified**.
3. **Inert Ablation Switch Disqualifier (`F03–F06`)**: Any candidate declaring an ablation switch in `CANDIDATE_SPECS["ablation_switches"]` (or `uses_geometric_prior=True` requiring `"no_geo_prior"`) whose outputs change by `output_rms_shift < 1e-7` when that `ablate_mode` is activated is flagged for **dead/unwired mechanism fraud**.
4. **Parsimony & Synchronous Challenger Hurdle ("No Unjustified Async Complexity")**:
   Every native asynchronous architecture (`Agents A–E`) is tested against `Agent F`'s age-augmented synchronous baselines (`Sync-ZOH-Age`, `Sync-ZOH-Age-Extrap`). Any native async candidate that fails to achieve a consistent paired-seed advantage (`3/3` seeds or positive mean with non-overlapping degradation advantage) over `Sync-ZOH-Age` on unseen temporal perturbations (`S1–S9`, `F09`, `F10`) without sacrificing `S0_nominal` Reach+Push is **falsified on architectural necessity**.

---

### 3.2 Family-Specific Pre-Registered Falsification Criteria

#### Agent A — Temporal Anchor Fusion (`TAF-QueryCrossModal`, `TAF-MultiScaleAnchor` · `uses_geometric_prior=False`)
- **Core Claim Under Test**:
  - `TAF-QueryCrossModal`: Modality-partitioned multi-scale recency kernels (`12 ms..600 ms`, symmetric crowding $w_j$ on slow heads, zero crowding suppression on fast heads), explicit per-modality staleness $a_m(t_q)$, and deep co-temporal `SwiGLU` fusion at $t_{\text{query}}$ close `MW-CTAttn`'s `ArmReach3D` gap (`8.3%`) while defeating `Sync-ZOH` under delay/OOO.
  - `TAF-MultiScaleAnchor`: Log-concentrated causal anchor lattice ($R = 16..24$, `~10–14 ms` near $t_{\text{now}}$) + causal CT-RoPE anchor Transformer captures multi-step contact/blackout hysteresis missed by single-point query pooling.
- **Adversarial Shortcut / Failure Risks**:
  1. `TAF-QueryCrossModal` collapsing fast heads ($\tau \approx 12\text{ ms}$) into a 1-packet latest-reading lookup equivalent to `Sync-LatestAge-MLP` (`0.25M`), discarding multi-packet velocity/acceleration filtering;
  2. `TAF-MultiScaleAnchor` ($d_{\text{anchor}} = 192$, $R = 16$) reproducing `LMW-Mamba`'s fixed-anchor phase quantization or losing point-wise IK width at `2M` relative to `TAF-QueryCrossModal` ($d_{\text{fusion}} = 256$).
- **Pre-Registered Falsification Criteria**:
  1. **`ArmReach3D` Recovery Gate**: Both `TAF` candidates must surpass `Ref-MW-CTAttn` on `S0_nominal` `ArmReach3D` (`sr_corrected`) by at least **`+45.0` percentage points** (exceeding their self-proposed `+35 pp` floor). Failure falsifies the claim that partitioned query-time cross-modal fusion resolves the $J(q)^\top \Delta p$ bottleneck.
  2. **Synchronous & Memoryless Challenger Gate**: If `TAF-QueryCrossModal` fails to beat `Sync-ZOH-Age` and `Sync-LatestAge-MLP` across `{S1, S3, S4, S5, S6, S8, F09, F10}`, multi-scale continuous kernel pooling adds no empirical value over simple latest-packet + age resampling (**falsified**). If `TAF-MultiScaleAnchor` fails to beat `TAF-QueryCrossModal` on `S7_blackout_600ms`, `F10b/c`, or `ArmPush3D`/`ArmGrasp3D`, the $R$-step log-anchor Transformer is **falsified as unnecessary complexity**.
  3. **Mechanistic Load-Bearing Gate (`F04`, `F05`)**: Activating `ablate_mode = "no_cross_modal"` (`F05`) must degrade `ArmReach3D` `sr_corrected` by `>= 25 pp`, and `ablate_mode = "no_age"` (`F04`) must degrade `S3_fixed_delay_180ms` / `F10a` (`400ms` vision delay) by `>= 5 pp` (or `>= 10%` relative NRMSE). Otherwise the claimed mechanism is epiphenomenal (**falsified**).

#### Agent B — Object-Centric Geometric Representation (`OCG-EntityGraph-CT`, `OCG-BilinearJ-CT` · `uses_geometric_prior=True`)
- **Core Claim Under Test**:
  - `OCG-EntityGraph-CT`: Factorizing streams into 4 entities (`ARM_KIN, END_EFFECTOR, OBJECT, GOAL`) with `float64` Voronoi Wrist-velocity Riemann integration over $(t_{\text{vis}}, t_{\text{now}}]$, $SO(2)^4$ joint harmonics, and yaw-frame $R_z(-\hat{q}_0)\Delta\hat{p}_{uv}$ relational graph edges resolves both `20:1` token dilution and `180 ms` vision lag.
  - `OCG-BilinearJ-CT`: Injecting 3 Layer-0 delay-compensated modality anchors into a 4-layer calibrated-measure CT-RoPE event trunk with a low-rank Jacobian-transpose bilinear readout $(U_{\text{kin}} z_{\text{kin}}) \odot (U_{\text{sp}} z_{\text{sp}})$ solves wide-yaw `ArmReach3D` while preserving sliding-contact fidelity.
- **Adversarial Shortcut / Failure Risks**:
  1. **Workcell-Specific Coordinate Engineering Masquerading as General Architecture**: Both models explicitly slice known simulator semantics (`q = vals[0:4]`, `ee_pos = vals[14:17]`, `obj_pos = vals[17:20]`, `goal_pos = vals[20:23]`, `ee_vel = vals[23:26]` scaled by `2.0` to undo `0.5` sensor scaling!), hand-computing $R_z(-q_0)(p_{\text{goal}} - p_{\text{ee}})$ and $\sin(q_1+q_2+q_3)$! Any network handed exact planar serial-link harmonics and yaw-aligned target errors receives the analytical forward kinematics basis of this specific 4-DOF MuJoCo arm by construction.
  2. **Contact-Discontinuity & Friction Deceleration Overshoot**: Linear 2-frame visual object velocity extrapolation $\hat{v}_{\text{obj}}$ and Voronoi EE integration across `250–400 ms` delay (`F10a`) assume smooth velocity; during abrupt Coulomb puck deceleration (`ArmPush3D`) or cube collision (`ArmGrasp3D`), linear extrapolation overshoots post-impact object rest positions.
- **Pre-Registered Falsification Criteria**:
  1. **Mandatory Rule III.7 `F06` (`ablate_mode = "no_geo_prior"`) Attribution Audit**: Let $\Delta_{\text{geo}} = \text{SR}(\text{full}) - \text{SR}(\text{no\_geo\_prior})$.
     - If `SR(no_geo_prior)` drops below `Sync-ZOH-Age` AND below the best `uses_geometric_prior=False` candidate (`Agents A/C/D/E`), so `> 75%` of Agent B's gain over `Ref-MW-CTAttn` disappears when hand-coded coordinate geometry is disabled, then **general temporal architecture credit is falsified** (credit belongs strictly to domain-specific kinematic feature engineering).
     - Conversely, if `Δ_geo < 3.0 pp` on wide-yaw `ArmReach3D` and `ArmGrasp3D`, the explicit geometric/bilinear prior itself is **falsified as redundant**.
  2. **Non-Geometric Advantage Hurdle**: Because `uses_geometric_prior=True` enjoys privileged coordinate semantics, `OCG-EntityGraph-CT` and `OCG-BilinearJ-CT` MUST outperform domain-agnostic `Sync-ZOH-Age-Extrap` and `TAF-QueryCrossModal` (`uses_geometric_prior=False`) by `>= +5.0 pp` composite SR; merely tying non-geometric models **falsifies** the value of hardcoding embodiment geometry.
  3. **High-Delay Contact Overshoot Audit (`F10a` `400ms` delay on `ArmPush3D` / `ArmGrasp3D`)**: If object/relative state NRMSE or contact error degrades more steeply from `10 ms -> 400 ms` delay than non-extrapolative `Agent A` or `Agent C`, 2-frame visual linear extrapolation is **falsified for frictional contact**.

#### Agent C — Continuous-Time Latent Dynamics (`CTLD-KalmanSSM`, `CTLD-NeuralJumpODE` · `uses_geometric_prior=False`)
- **Core Claim Under Test**:
  - `CTLD-KalmanSSM`: `float64` `t_capture` chronological re-sorting + natural-parameter co-temporal collapse (`|dt| <= 1e-9`) + $O(\log M)$ parallel Möbius-Riccati 2D damped-oscillator Kalman-SDE scan + per-instant SwiGLU mixing achieves `0.0` OOO/`dt=0` drift while preserving sparse target beliefs.
  - `CTLD-NeuralJumpODE`: Two-level $O(\log M)$ exponential backbone + $K = 8$ chunked nonlinear Exponential-Euler Jump-ODE + 6-substep autonomous ODE rollout captures nonsmooth dissipative contact dynamics better than linear oscillatory SSMs.
- **Adversarial Shortcut / Failure Risks**:
  1. **`K = 8` Chunk-Boundary Nonlinear Reset (`CTLD-NeuralJumpODE`)**: Resetting the nonlinear ODE state every `8` unique timestamps (`~65–130 ms` at `120 Hz` in `F09a`) to a linear exponential scan summary truncates multi-step nonlinear trajectory curvature under high-rate bursts (`F09a`, `S8`).
  2. **Underdamped Linear Harmonic Overshoot (`CTLD-KalmanSSM`) & Window Truncation**: Superpositions of linear complex oscillators $e^{(-\gamma + i\omega)\Delta t}$ can ring/overshoot when a pushed puck stops abruptly via Coulomb stick-slip during a `0.60s–1.00s` blackout (`S7`, `F10b/c`).
- **Pre-Registered Falsification Criteria**:
  1. **Exact Symmetry Gate (`F07` & `S5_pure_ooo_arrival` vs `S4_delay_jitter_sorted`)**: Offline discrepancy between arrival-order (`S5`) and capture-sorted (`S4`) views AND `F07` simultaneous-timestamp permutation drift MUST both be `< 1e-4` (`target < 1e-5`). Any systematic positive OOO penalty (`3/3` seeds) **falsifies** Agent C's capture-time re-filtering claim.
  2. **Prolonged Blackout Superiority Gate (`S7_blackout_600ms` & `F10b/c` `1.0s` blackout)**: Because continuous latent dynamics are specifically justified by autonomous evolution across blackouts, `CTLD-KalmanSSM` / `CTLD-NeuralJumpODE` MUST beat `Ref-Sync-ZOH-Grid` and `Sync-ZOH-Age` on `S7` and `F10b/c`. Losing to `Sync-ZOH-Age` across `S3–S7` and `F10b/c` **falsifies** continuous-time ODE/Kalman-SSM necessity on `0.60s` robot control windows.
  3. **Continuous Decay Necessity (`F01` & `ablate_mode = "no_decay"`)**: Disabling continuous decay (`no_decay` / `no_timestamps`) must degrade `S3_fixed_delay_180ms` or `S7_blackout_600ms` (`ΔSR >= 3 pp` or `ΔEstNRMSE >= 5%–15%`); otherwise the SDE/ODE dynamics are unused capacity (**falsified**).

#### Agent D — Multi-Rate Hierarchical Networks (`MRH-FastSlowCascade`, `MRH-HarmonicClockwork` · `uses_geometric_prior=False`)
- **Core Claim Under Test**:
  - `MRH-FastSlowCascade`: Dual-rate hierarchy (`32`-tick fast `PROPRIO+WRIST` stream + `8`-tick slow `VISION` stream) with bidirectional causal cross-rate FiLM/attention and retrospective latent lag displacement `h_fast(t_now) - h_fast(t_last_vis)` conditioned on `dt_fast_minus_slow`.
  - `MRH-HarmonicClockwork`: Per-modality un-quantized native event encoders projected onto a modality-agnostic 3-band `1:2:4` harmonic tick cascade (`40 / 20 / 10` ticks at `66.7 / 33.3 / 16.7 Hz`) + native reflex skip path and pairwise lag `(dt_01, dt_02, dt_12)`.
- **Adversarial Shortcut / Failure Risks**:
  1. **Hardcoded Modality-to-Rate Assignment in `MRH-FastSlowCascade`**: Forcing `VISION` onto an `8`-tick (`~85.7 ms`, `11.7 Hz` Nyquist!) slow grid downsamples `30–40 Hz` vision by `3.5×` under inverted rates (`S2_freq_inverted` `(15, 30, 80) Hz` and `F09b` `(8, 40, 100) Hz`) while wasting `32` fast ticks on `8 Hz` proprioception!
  2. **Representation Width Dilution in `MRH-HarmonicClockwork`**: Splitting `2.00M` parameters across 3 native encoders + 3 harmonic bands shrinks `d_model` to `96` (`head_dim = 16`), risking underfitting wide-yaw `ArmReach3D` nonlinear IK at `2M` scale.
- **Pre-Registered Falsification Criteria**:
  1. **Rate-Inversion Asymmetry Audit (`F09a` `(120, 3, 120) Hz` vs `F09b` `(8, 40, 100) Hz` & `S2`)**:
     - If `MRH-FastSlowCascade` drops disproportionately (`> 20 pp` worse drop than `Sync-ZOH-Age` or `TAF-QueryCrossModal`) on `F09b` / `S2`, hardcoded fast-proprio/slow-vision hierarchy is **falsified** as non-general.
     - If `MRH-HarmonicClockwork` fails to outperform `MRH-FastSlowCascade` on `S2` and `F09b` AND fails to beat `Sync-ZOH-Age` on contact tasks (`ArmPush3D` / `ArmGrasp3D`), the 3-band `1:2:4` clockwork hierarchy is **falsified**.
  2. **Lag-Displacement Causal Check (`F04` `ablate_mode = "no_age"`)**: Zeroing `dt_fast_minus_slow` and retrospective `Δh_fast` under `no_age` must degrade `180–400 ms` delayed-vision SR by `>= 3–5 pp`; otherwise retrospective lag subtraction is **falsified as inactive**.

#### Agent E — Persistent Asynchronous Event Memory (`PAEM-PartSlot`, `PAEM-SoftStageCache` · `uses_geometric_prior=False`)
- **Core Claim Under Test**:
  - `PAEM-PartSlot`: Partitioned $K = 24$ Perceiver register bank (`12` modality-dedicated multi-horizon slots + `12` shared cross-modal slots) with Age-FiLM event tokens, slot staleness moments, mid-stack event re-read, and $L = 6$ `O(K^2)` SwiGLU refinement blocks.
  - `PAEM-SoftStageCache`: $K = 16$ registers evolving across $S = 6$ smooth Gaussian age stages with inter-stage exponential-Euler drift and observation-mass-gated erase/write transitions.
- **Adversarial Code-vs-Proposal Catch ("Pre-Window Persistence Illusion" in `agent_e_proposal.md` §Candidate 2)**:
  1. **Direct Pre-Training Falsification Catch**: `agent_e_proposal.md` claims Stage 0's flat plateau ($\log w_0(u) = 0$ for $u \ge 1.0$) *"captures pre-blackout events older than `window_s = 0.60s` (e.g., during a `1.0s` blackout in `F10`) at full strength without grid truncation"*. **Code inspection of `Exp015SensorQueue.query_causal_window` ([exp015/env_and_scorers.py](file:///c:/Users/mingzhe%20Liu/OneDrive/Desktop/Open-Gen/exp015/env_and_scorers.py#L900-L906)) refutes this premise**: the environment queue enforces `ev[0] >= t_ctrl - window_s` (`0.60s`), evicting all events with $u > 1.0$ *before* `model.forward` is called, and `PAEMSoftStageCacheModel` re-initializes registers from static parameters at every control step! Therefore, for $t \in (1.20\text{s}, 1.60\text{s}]$ in `F10b/c`, **zero** pre-blackout `PROPRIO` or `VISION` tokens reach Stage 0!
  2. **Coarse Stage Quantization (`120 ms` stage centers in `PAEM-SoftStageCache`) & `K`-Slot Bottleneck**: `S = 6` stages over `0.60s` spaces stage centers `120 ms` apart (`6×` coarser than `Sync-ZOH`), risking smearing rapid contact reversals.
- **Pre-Registered Falsification Criteria**:
  1. **Beyond-Window Blackout Audit (`F10b` `[0.60s, 1.60s]` `1.0s` Dual Blackout vs `S7` `0.60s` Blackout)**: If `PAEM-SoftStageCache` and `PAEM-PartSlot` exhibit the exact same post-`1.20s` `(joint, object)` state-NRMSE jump (`>= 0.85`) as stateless `Sync-ZOH-Age` once `PROPRIO+VISION` age out of the `0.60s` queue, any claim of **true cross-window persistent memory** (as opposed to within-window Perceiver pooling + `WRIST` velocity drift) is **strictly falsified**.
  2. **Reach & High-Rate Density Gate (`ArmReach3D` `S0` & `F09a` `(120, 3, 120) Hz`)**: Must beat `Ref-MW-CTAttn` by `>= +35 pp` on `ArmReach3D` `sr_corrected` (with `>= 25 pp` drop under `F05` `no_cross_modal`) and suffer `< 15 pp` drop under `F09a` / `S8_dup_burst_4x`; otherwise Perceiver slot compression is **falsified**.

#### Agent F — Strong Synchronous Challengers (`Sync-ZOH-Age-Extrap`, `Sync-TimeAware-GRU`, `Sync-ZOH-Age`, `Sync-LatestAge-MLP` · `uses_geometric_prior=False`)
- **Core Claim Under Test (The Null Hypothesis $H_0^{\text{sync}}$ Against Native Async Models)**:
  Fixing `exp013/models.py:109`'s `float32 + 1e4` (`~0.98 ms` ULP) bug via `float64` relative-clock causal resampling (`CausalSyncResampler`) and equipping `30`-step synchronous `50 Hz` frames with multi-scale observation age $\phi(\Delta\tau_{g,m})$ (`Sync-ZOH-Age`), damped 2-packet finite-difference velocity + clamped linear extrapolation (`Sync-ZOH-Age-Extrap`), or multi-layer synchronous residual GRU dynamics (`Sync-TimeAware-GRU`)—plus single-tick `~0.25M` memoryless control (`Sync-LatestAge-MLP`)—eliminates any need for native asynchronous event architectures.
- **Predicted Failure Modes & Falsification Criteria for Synchronous Challengers**:
  1. **Memoryless Sufficiency Test (`Sync-LatestAge-MLP` `~0.25M` vs All `2.00M` Sequence Models)**: If `Sync-LatestAge-MLP` ($G = 1$ at $t_{\text{now}}$, `~250k` params) comes within `3.0 pp` of `2.00M` multi-step models on `ArmReach3D` and `ArmPush3D` across `S0–S6`, then **`87.5%` of parameter budget and multi-step sequence attention in `2.00M` policies are redundant on Markovian/quasi-Markovian state slices** (a crucial parsimony check across the entire benchmark!).
  2. **Sub-Grid High-Rate Aliasing & Burst/Poisson Velocity Noise (`S6_poisson_clock`, `S8_dup_burst_4x`, `F09a` `(120, 3, 120) Hz`, `F09b` `(8, 40, 100) Hz`)**: `CausalSyncResampler` retains only the latest and second-latest packets per `20 ms` grid tick, discarding intermediate `100–120 Hz` wrist force impulses (`> 50%` packet drop at `120 Hz`) and computing 2-point finite differences $\hat{v}_{g,m}$ sensitive to noisy close-in-time Poisson arrivals (`Δt_min = 0.1 ms`, damped only by `τ_damp = 15 ms`). If native multi-packet integrators (`Agents A/C/D/E`) consistently beat both `Sync-ZOH-Age-Extrap` and `Sync-TimeAware-GRU` on `{S6, F09a, F09b, F10c}`, **$H_0^{\text{sync}}$ is falsified**, pinpointing sub-grid high-rate integration and multi-packet noise filtering as the true domain of native async models.
  3. **Causal Attribution Check (`F04` `ablate_mode = "no_age"`)**: Under `F04`, `Sync-ZOH-Age` and `Sync-ZOH-Age-Extrap` MUST revert toward `Ref-Sync-ZOH-Grid`'s steep high-delay collapse on `S3_fixed_delay_180ms` and `F10a` (`400ms` vision delay), proving causally that observation age drives synchronous delay recovery.

---

## 4. Phase 4 Execution & Verdict Protocol (To Be Populated Only From Sealed Colab A100 Logs)

During `python -m exp015.runner --phase phase4_falsify`:
1. All top Phase 2/3 promoted candidates plus reference baselines (`Ref-MW-CTAttn`, `Ref-LMW-Mamba`, `Ref-Sync-ZOH-Grid`, `Sync-ZOH-Age`) are evaluated frozen (zero fine-tuning) across `F01–F10` on `test_sealed`.
2. Every falsification verdict is emitted mechanically by `exp015/falsification.py` against the pre-registered thresholds in §3 above, recording paired per-seed deltas, `output_rms_shift`, `max_abs_leakage`, `max_perm_abs_diff`, component-wise 25D state RMSE/NRMSE (`joint`, `ee`, `object`, `relative`, `contact_touch`, `gripper`), dual Reach/Push SR (`sr_legacy` + `sr_corrected`), and the 6-stage Grasp conditional funnel.
