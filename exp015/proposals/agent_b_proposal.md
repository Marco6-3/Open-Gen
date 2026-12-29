# Agent B Research Proposal: Object-Centric Geometric Representation for Native Asynchronous Multimodal Control

- **Agent**: `Agent_B` (`Object-Centric Geometric Representation Researcher`)
- **Branch**: `research/exp015-a100-architecture-swarm`
- **Owned Implementation**: [`agent_b.py`](../models/agent_b.py) · [`test_agent_b.py`](../tests/test_agent_b.py)
- **Registered Candidates**:
  1. `OCG-EntityGraph-CT` (`"uses_geometric_prior": True`, `2M` = `1,998,101` params @ `d_out=29`, `1,998,278` @ `d_out=30`)
  2. `OCG-BilinearJ-CT` (`"uses_geometric_prior": True`, `2M` = `1,999,985` params @ `d_out=29`, `2,000,166` @ `d_out=30`)

> **Epistemic & Rule III.7 Statement.** Third-party `docs/ARCHITECTURE.md` is treated strictly as an internal reconstruction study, never as official Generalist architecture. Furthermore, inspecting [`exp011_mve/models.py`](../../exp011_mve/models.py) confirms that `MW-CTAttn` *already* performs 4 layers of cross-source self-attention over arrived tokens; therefore we reject the inaccurate claim that `MW-CTAttn` defers cross-modal fusion solely to its readout head. Instead, our hypotheses isolate two concrete mathematical bottlenecks in `Exp013`: (i) **stale-coordinate phase lag** under `180 ms` Vision delay (`C4`, where `Sync-ZOH-Grid` dropped `-41.0%` on `ArmReach3D` because an arm moving at `0.5 m/s` shifts `9.0 cm` during `180 ms`—over `3x` the `2.8 cm` Reach threshold and `6x` the `1.4 cm` Grasp jaw-closure threshold), and (ii) **multiplicative coordinate-frame conditioning** across 20:1 rate-imbalanced streams (`100 Hz` `PROPRIO`/`WRIST` vs `5 Hz` `VISION`), where convex value-vector averaging in standard dot-product attention struggles to represent $SO(2)^4 \times \mathbb{R}^3$ body-frame displacements $R_z(-q_0)\Delta p$ and Jacobian-transpose actions $J(q)^\top \Delta p$ within a `~2.0M` budget.
>
> Per **Rule III.7**, both candidates explicitly set `"uses_geometric_prior": True`, use **zero** simulator APIs, link lengths, or unarrived packets (`times <= t_now` and `arrival_times <= t_now` enforced in `torch.float64`), and implement `model.ablate_mode = "no_geo_prior"` to cleanly disable all geometric/kinematic features while keeping the entire continuous-time backbone active.

---

## Candidate 1: `OCG-EntityGraph-CT` (Asynchronous Object-Centric Entity Graph with Voronoi Kinematic Extrapolation)

### (1) Research Hypothesis
Factorizing an irregular multi-rate sensor window (`PROPRIO [0:14)`, `VISION [14:23)`, `WRIST [23:30)`) into **four persistent physical entity tokens** (`ARM_KIN`, `END_EFFECTOR`, `OBJECT`, `GOAL`) seeded by **causal Wrist-velocity Riemann integration** over the camera delay gap $(t_{\text{vis}}, t_{\text{now}}]$ and updated via asynchronous CT-RoPE cross-attention + directed yaw-frame 3D relational edge message passing will:
1. Eliminate the `20:1` high-frequency token-dilution bottleneck (`C1`: `100 Hz` Proprio/Wrist vs `5 Hz` Vision) because `OBJECT` and `GOAL` entities query arrived `VISION` events directly rather than competing with 100 Proprio tokens in a uniform measure sum;
2. Overcome `Sync-ZOH-Grid`'s `-41.0%` collapse under `180 ms` delayed out-of-order Vision (`S3`/`S5`/`S9`) by integrating fresh causal `WRIST` linear velocities $\int_{t_{\text{vis}}}^{t_{\text{now}}} v_{\text{ee}}(\tau)\,d\tau$ onto the last arrived visual `ee_pos(t_vis)`; and
3. Improve multi-stage `ArmPush3D` staging and `ArmGrasp3D` `1.4 cm` jaw-alignment funnels via explicit directed entity-pair displacement edges $(\Delta \hat{p}_{uv}, R_z(-\hat{q}_0)\Delta \hat{p}_{uv}, \|\Delta \hat{p}_{uv}\|_2, \text{RBF}_{\sigma}(\|\Delta \hat{p}_{uv}\|))$.

### (2) Proposed Mechanism
1. **Strict `float64` Causal Filtering & Tie-Averaged Snapshot Extraction**:
   - At decision timestamp $t_{\text{now}} = t_{q,0}$, events with $t_{\text{capture}} > t_{\text{now}} + 10^{-11}$ or $t_{\text{arrival}} > t_{\text{now}} + 10^{-11}$ are masked via `torch.where` before any neural projection (`0.0` value and gradient leakage, even against `NaN`/`1e12` future spikes).
   - Relative timestamps $\tilde{t}_i = (t_{\text{cap},i} - t_{\text{now}})$ and $\tilde{t}_q = (t_q - t_{\text{now}})$ are computed in `torch.float64` prior to `float32` conversion, guaranteeing exact `+1000 s` global clock-shift invariance and `20 us` sub-millisecond ordering resolution.
   - Latest and second-latest readings per modality $m \in \{0,1,2\}$ average symmetrically over simultaneous ties ($|t_j - t_{\max,m}| \le 10^{-11}$), ensuring strict permutation invariance.
2. **Permutation-Invariant Voronoi Wrist-Velocity Riemann Integral**:
   - Given the latest arrived Vision capture time $t_{\text{vis}}$ and all arrived Wrist velocity samples $\{t_i, v_{\text{ee},i}\}$ inside $(t_{\text{vis}}, t_{\text{now}}]$, each sample receives its exact `float64` Voronoi interval cell width $w_i$ partitioning $[t_{\text{vis}}, t_{\text{now}}]$ (divided by tie multiplicity $c_i$ so $\sum_i w_i = t_{\text{now}} - t_{\text{vis}}$ identically under arbitrary rate jitter or `4x` duplicate bursts):
     $$\hat{p}_{\text{ee}}(t_{\text{now}}) = p_{\text{ee}}(t_{\text{vis}}) + \text{clamp}\!\left(\sum_{i \in \mathcal{W}_{(t_{\text{vis}}, t_{\text{now}}]}} w_i v_{\text{ee},i},\; -0.35,\; 0.35\right)$$
   - Object position is extrapolated with clamped causal 2-frame visual finite-difference velocity $\hat{v}_{\text{obj}} = \text{clamp}\!\left(\frac{p_{\text{obj}}(t_{\text{vis},1}) - p_{\text{obj}}(t_{\text{vis},0})}{t_{\text{vis},1} - t_{\text{vis},0}}, -1.5, 1.5\right)$, and joint angles via $\hat{q}(t_q) = q(t_p) + \dot{q}(t_p)\,\text{clamp}(\Delta\tau_p, -0.15, 0.15)$.
3. **Universal $SO(2)^4$ Joint Harmonics & Asynchronous Entity Graph**:
   - Without any link-length constants, joint angles map to 12D serial-chain harmonics $\Phi_{\text{trig}}(\hat{q}) = [\sin\hat{q}_{0..3}, \cos\hat{q}_{0..3}, \sin(\hat{q}_1+\hat{q}_2), \cos(\hat{q}_1+\hat{q}_2), \sin(\hat{q}_1+\hat{q}_2+\hat{q}_3), \cos(\hat{q}_1+\hat{q}_2+\hat{q}_3)]$.
   - Arrived events pass through a 2-layer CT-RoPE encoder with per-source calibrated log-measure bias, then update the 4 entity tokens (`ARM`, `EE`, `OBJ`, `GOAL`, conditioned on Fourier observation-age features) via CT-RoPE cross-attention.
   - Two `RelationalEntityGraphBlock` layers perform edge-conditioned attention over the $4 \times 4$ directed graph using 18D pairwise geometric edges (world $\Delta \hat{p}_{uv}$, arm-yaw rotated $R_z(-\hat{q}_0)\Delta \hat{p}_{uv}$, smooth norm, `{1.8 cm, 4.5 cm, 14.0 cm}` Gaussian proximity kernels, unit direction, relative velocity, and validity masks), followed by a rank-$R$ `LowRankBilinearField` coupling `h_arm` with `[h_ee, h_obj, h_goal]`.

### (3) Predicted Failure Modes
1. **Unmodeled Mid-Flight Contact Impulse During Prolonged Vision Blackout (`S7` / Phase 4 `1.0 s` blackout)**: While Wrist velocity integration tracks `ee_pos` accurately during Vision drop, an unmeasured puck/cube sliding away *after* losing contact cannot be tracked by Wrist velocity alone; causal 2-frame visual velocity $\hat{v}_{\text{obj}}$ decays under table friction, potentially over-extrapolating object drift if unclamped beyond `0.25 s`.
2. **4-Entity Bottleneck on High-Frequency Multi-Contact Chatter**: Compressing the event history into 4 entity vectors before graph reasoning could lose subtle multi-bounce tactile oscillations compared to full-sequence token attention.
3. **Coordinate-Slot Dependence**: The explicit geometric frontend assumes `PROPRIO/VISION/WRIST` physical semantics on slots `[0:14)`, `[14:23)`, `[23:30)`; on non-spatial tasks (or under `"no_geo_prior"`), those dedicated projection weights carry no geometric advantage.

### (4) Minimal Implementation
Implemented in [`exp015/models/agent_b.py`](../models/agent_b.py) as `OCGEntityGraphCTModel`:
- `2M` scale: `d_model=176, n_heads=8, n_event_layers=2, n_graph_layers=2, d_ff=384, bilinear_rank=128` $\to$ **`1,998,101` params** (`d_out=29`) / **`1,998,278` params** (`d_out=30`).
- `8M` scale: `d_model=352, n_heads=8, d_ff=816, bilinear_rank=256` $\to$ **`8,003,173` params** (`d_out=29`).
- `32M` scale: `d_model=704, n_heads=16, d_ff=1676, bilinear_rank=512` $\to$ **`32,007,049` params** (`d_out=29`).

### (5) Required Ablation
1. **Rule III.7 Geometric Prior Ablation (`model.ablate_mode = "no_geo_prior"`)**: Zeroes `arm_feat`, `ee_feat`, `obj_feat`, `goal_feat`, `event_geo`, `rel_triad_feat`, pairwise 3D geometric edge vectors, Voronoi velocity integration, and the `LowRankBilinearField`, isolating whether gains come from explicit $SO(2)^4/\mathbb{R}^3$ geometry vs. the 4-slot asynchronous entity Perceiver/graph topology itself.
2. **Observation Age & Extrapolation Ablation (`model.ablate_mode = "no_age"`)**: Retains static relative displacements $\Delta p(t_{\text{vis}})$ and joint harmonics $\Phi_{\text{trig}}(q(t_p))$ while disabling explicit age embeddings and Wrist-velocity delay integration, directly isolating the contribution of kinematic age compensation under `180–400 ms` Vision delay.
3. **Cross-Modal Isolation (`model.ablate_mode = "no_cross_modal"`)**: Restricts each entity and event layer strictly to its own sensor source and diagonal graph self-loops.

### (6) Compute Estimate
- **Complexity**: Event trunk is $\mathcal{O}(N^2 d)$ for $N \le 108$; Voronoi integral is vectorized `[B, N, N]` boolean/float64 comparison (`< 0.08 ms` per batch); 4-node entity graph is $\mathcal{O}(4^2 d) = \mathcal{O}(16 d)$, negligible overhead.
- **Colab A100 (`bfloat16` GEMM + `float32/float64` timestamps, `B=128`, `N=108`)**:
  - `2M` Phase 1 screening unit: `~18–25 s` wall time per task-seed (`peak VRAM < 0.9 GiB`, `~0.08–0.10 CU` estimated at `13.08 CU/hr` A100 reference).
  - `8M` / `32M` Phase 3 scaling unit: `~35 s` / `~85 s` per unit (`peak VRAM < 2.8 GiB`).

### (7) Falsification Criterion
`OCG-EntityGraph-CT` is **scientifically falsified** if ANY of the following hold on `val_select` / `test_sealed`:
1. **No advantage over non-geometric synchronous age challenger**: Its Reach + Push closed-loop `sr_corrected` under `S1` (`5 Hz` sparse vision) and `S3/S5` (`180 ms` vision delay / OOO) fails to exceed `Sync-ZOH-Age` (`uses_geometric_prior=False`) by at least `+5.0` percentage points despite using explicit geometric priors; OR
2. **Geometric prior is redundant**: Setting `model.ablate_mode = "no_geo_prior"` (or retraining the `no_geo_prior` variant at matched `2.00M` params) degrades wide-yaw `ArmReach3D` (`sr_corrected`) and `ArmGrasp3D` (`s2_align -> s4_lift`) by `< 3.0` percentage points; OR
3. **Extrapolation hurts under jitter/delay**: On the pure Vision fixed-delay scan (`10 ms -> 400 ms`), `online_state_est_nrmse` on `ee_pos` and `relative_ee_to_obj_and_goal` degrades faster with delay than unextrapolated `Ref-MW-CTAttn`.

---

## Candidate 2: `OCG-BilinearJ-CT` (Continuous-Time Event Stream with Layer-0 Modality Anchors & Low-Rank Jacobian-Transpose Field)

### (1) Research Hypothesis
Full-sequence continuous-time event self-attention (`MW-CTAttn`) failed wide-yaw `ArmReach3D` (`8.3%`) and `ArmGrasp3D` (`5.0%`) not because continuous-time event attention is flawed (it won unseen `ArmPush3D` at `37.4%` and `dysts A1/A2`), but because:
1. High-rate `PROPRIO`/`WRIST` tokens (`50–100 Hz`) and sparse delayed `VISION` tokens (`5–20 Hz`) lack **Layer-0 co-temporal cross-modal summary anchors** stamped at $t_{\text{now}}$, and
2. Standard additive MLP readout heads (`Linear([h_q])`) are sample-inefficient at approximating the multiplicative bilinear inverse-kinematics operator $\Delta q \approx J(q)^\top K_p (\hat{p}_{\text{des}} - \hat{p}_{\text{ee}})$ across `j_yaw` $\in [-0.85, +0.85]$.

Injecting **three Layer-0 delay-compensated modality anchor tokens** (`ANCHOR_PROPRIO`, `ANCHOR_VISION`, `ANCHOR_WRIST` at $\tilde{t}=0$) into a 4-layer calibrated-measure CT-RoPE trunk and decoding through an explicit **Factorized Low-Rank Bilinear Field** $(U_{\text{kin}} z_{\text{kin}}) \odot (U_{\text{sp}} z_{\text{sp}})$ will preserve full event-trajectory fidelity on sliding-contact dynamics (`ArmPush3D`) while unlocking `> 85%` wide-yaw `ArmReach3D` and higher `ArmGrasp3D` lift rates.

### (2) Proposed Mechanism
1. **Per-Event Geometric Invariant Enrichment + Calibrated Per-Source Log-Measure**:
   - Each causal arrived event token receives source-specific local invariants (`PROPRIO`: $\Phi_{\text{trig}}(q_i)$ and PD torque proxy $u_{\text{ctrl},i} - q_i$; `VISION`: intra-frame $\Delta p_{\text{obj-ee}}, \Delta p_{\text{goal-ee}}, \Delta p_{\text{goal-obj}}$ norms and directions; `WRIST`: speed/force magnitudes and unit vectors + contact gate).
   - Attention logits combine continuous-time RoPE (`ShiftInvariantCTRoPE` on `float64`-derived $\tilde{t}_i$) with a **per-source calibrated measure bias** $\alpha_h \log w_i + \beta_{s_i, h}$, preventing `100 Hz` streams from suppressing `5 Hz` streams when quadrature weights $w_i \propto \Delta t_i$ vary across `20:1` rate ratios.
2. **Layer-0 Delay-Compensated Modality Anchors**:
   - Three persistent anchor tokens `[ANCHOR_PROPRIO, ANCHOR_VISION, ANCHOR_WRIST]` are initialized at $\tilde{t} = 0$ (`t_now`) from causal Voronoi-extrapolated modality states, Fourier age encodings $\psi(\Delta\tau_m)$, and binary availability flags `has_mod`, then co-evolve bidirectionally with all $N$ arrived event tokens across all **4 CT-RoPE Transformer layers** from Layer 0 onward.
3. **Factorized Low-Rank Jacobian-Transpose Bilinear Field ($J(q)^\top \Delta p$ Inductive Bias)**:
   - At readout query $\tilde{t}_q$, a kinematic configuration representation $z_{\text{kin}} \in \mathbb{R}^D$ (from `ANCHOR_PROPRIO` + $\hat{q}, \dot{q}, u_{\text{ctrl}}-q, \Phi_{\text{trig}}(\hat{q})$) and a spatial task-error representation $z_{\text{sp}} \in \mathbb{R}^D$ (from `ANCHOR_VISION`, `ANCHOR_WRIST`, delay-compensated yaw-frame displacements, and contact wrench) interact multiplicatively via rank-$R$ projections:
     $$z_{\text{bi}} = W_{\text{bi}}\Big(\tanh(U_{\text{kin}}\,\text{LN}(z_{\text{kin}})) \odot (U_{\text{sp}}\,\text{LN}(z_{\text{sp}}))\Big)$$
     which directly spans rank-$R$ approximations of $\hat{J}(q)^\top K_p \Delta \hat{p} + N(q)(q_{\text{nom}} - q)$ alongside the continuous-time query cross-attention residual $q_{\text{tok}}$.

### (3) Predicted Failure Modes
1. **Quadratic Event-Attention Cost at Very Long Windows**: Maintaining full `[3 + N]` token self-attention across 4 layers preserves fine contact trajectories at $N \le 108$ (`0.60 s` window) but scales as $\mathcal{O}((3+N)^2)$ if context length grows to thousands of tokens without hierarchical pooling.
2. **Multiplicative Bilinear Sensitivity to Extreme Out-of-Range Visual Outliers**: Because $z_{\text{bi}}$ multiplies $\tanh(U_{\text{kin}} z_{\text{kin}})$ by unbounded linear $U_{\text{sp}} z_{\text{sp}}$, severe unclipped visual coordinate corruption could amplify action variance relative to bounded tanh/additive heads (mitigated in implementation by `LayerNorm` before $U_{\text{sp}}$ and `[-0.35, 0.35] m` extrapolation clamping).
3. **Anchor Over-Reliance Under Sudden Velocity Reversals**: If the network relies too heavily on the 3 summary anchors rather than attending to recent high-frequency force transients in the $N$ event tokens, slip detection during `ArmGrasp3D` lift (`s4_lift -> s5_carry`) could lag by 1 control tick.

### (4) Minimal Implementation
Implemented in [`exp015/models/agent_b.py`](../models/agent_b.py) as `OCGBilinearJCTModel`:
- `2M` scale: `d_model=180, n_heads=6, n_layers=4, d_ff=454, bilinear_rank=128` $\to$ **`1,999,985` params** (`d_out=29`) / **`2,000,166` params** (`d_out=30`).
- `8M` scale: `d_model=368, n_heads=8, n_layers=4, d_ff=876, bilinear_rank=256` $\to$ **`7,996,353` params** (`d_out=29`).
- `32M` scale: `d_model=736, n_heads=16, n_layers=4, d_ff=1796, bilinear_rank=512` $\to$ **`31,996,481` params** (`d_out=29`).

### (5) Required Ablation
1. **Rule III.7 Geometric & Bilinear Prior Ablation (`model.ablate_mode = "no_geo_prior"`)**: Disables all trigonometric harmonics, relative 3D displacements, Voronoi Wrist-velocity integration, per-event geometric invariants, and the `LowRankBilinearField` ($z_{\text{bi}} = 0$), reducing `OCG-BilinearJ-CT` cleanly to a 4-layer Modality-Anchored CT-RoPE Transformer. Comparing `OCG-BilinearJ-CT (no_geo_prior)` against Agent A's non-geometric Temporal Anchor Fusion directly isolates the causal value of explicit kinematic/bilinear geometry!
2. **Head-to-Head vs. `OCG-EntityGraph-CT`**: Tests whether full 4-layer event-token trajectory attention + multiplicative bilinear readout (`OCG-BilinearJ-CT`) outperforms 4-node discrete entity compression + relational graph edges (`OCG-EntityGraph-CT`) on contact-rich `ArmPush3D` and `ArmGrasp3D`.
3. **Timestamp, Age, Modality-ID, and Cross-Modal Ablations (`"no_timestamps"`, `"no_age"`, `"no_modality_id"`, `"no_cross_modal"`)**: Supported natively via `model.ablate_mode` for Phase 4 mechanistic counterfactuals.

### (6) Compute Estimate
- **Complexity**: 4-layer SDPA self-attention over $L = N + 3 \le 111$ tokens + 1 query cross-attention + $\mathcal{O}(D \cdot R)$ low-rank bilinear readout (`< 4%` FLOP overhead vs `Ref-MW-CTAttn`).
- **Colab A100 (`bfloat16` GEMM + `float32/float64` timestamps, `B=128`, `N=108`)**:
  - `2M` Phase 1 screening unit: `~20–28 s` wall time per task-seed (`peak VRAM < 1.0 GiB`, `~0.09–0.11 CU` estimated).
  - `8M` / `32M` Phase 3 scaling unit: `~40 s` / `~95 s` per unit (`peak VRAM < 3.2 GiB`).

### (7) Falsification Criterion
`OCG-BilinearJ-CT` is **scientifically falsified** if ANY of the following hold:
1. **Fails to solve wide-yaw `ArmReach3D` bottleneck**: Its `ArmReach3D` `sr_corrected` under nominal (`S0`) and rate-shifted (`S1`, `S2`) conditions fails to exceed `75.0%` (versus `Ref-MW-CTAttn`'s `8.3%` legacy Reach SR), refuting the hypothesis that Layer-0 cross-modal anchors + $J(q)^\top \Delta p$ bilinear coupling were the missing inductive bias in continuous-time event Transformers; OR
2. **Bilinear/geometric prior adds no value over pure anchor fusion**: Under `model.ablate_mode = "no_geo_prior"` (or compared against non-geometric Temporal Anchor Fusion from Agent A at `2.00M` params), `OCG-BilinearJ-CT` shows `< 3.0%` advantage on Reach/Grasp closed-loop success AND `< 5%` relative improvement in `joint` / `relative_ee_to_obj_and_goal` state estimation NRMSE; OR
3. **Loses asynchronous robustness vs `Ref-MW-CTAttn`**: Its unseen `ArmPush3D` closed-loop success under `S5_pure_ooo_arrival` or `S6_poisson_clock` drops below `Ref-MW-CTAttn`.
