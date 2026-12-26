# Exp015 Agent A Proposal — Temporal Anchor Fusion (`TAF`)

- **Author**: `agent-a` (Temporal Anchor Fusion Researcher)
- **Branch**: `research/exp015-a100-architecture-swarm`
- **Candidate Family**: `Temporal_Anchor_Fusion` (2 novel candidates, `uses_geometric_prior = False`)
- **Epistemic Note**: All architectures and analyses below are independent research hypotheses within the Open-Gen experimental study. Third-party reconstruction notes in `docs/ARCHITECTURE.md` are treated strictly as design inspiration, never as official Generalist AI specifications.

---

## 0. Mechanistic Re-Examination of Exp011–Exp013 Empirical Evidence

Prior commentary in `exp013/REPORT_EXP013.md` hypothesized that `MW-CTAttn` failed `ArmReach3D` (`8.3%` C0 success vs `Sync-ZOH-Grid` `94.4%`) because single-modality event tokens allegedly delayed cross-modal fusion until the final readout layer. **Direct code inspection of `exp011_mve/models.py` (`AsyncTransformerModel`, lines 250–310) falsifies that naive claim**: `MW-CTAttn` already executes **4 layers of full cross-source self-attention** prior to `QueryCrossAttnDecoder`, and `LMW-Mamba` (`exp012/models.py`, lines 318–404) already fuses events onto `36` continuous-time anchors (`4.2%` on Reach).

Why, then, did `MW-CTAttn` and `LMW-Mamba` collapse on large-workspace `ArmReach3D` (`j_yaw in [-0.85, +0.85]` rad) while beating `Sync-ZOH-Grid` on contact-rich `ArmPush3D` (`37.4%` vs `27.5%` unseen mean; `45.1%` vs `28.5%` on `C4` delay/OOO) and `dysts` chaotic state estimation? Inspecting `exp011_mve/models.py`, `exp011b/mve3_causal.py`, and `exp013/models.py` exposes **three concrete, testable structural mechanisms**:

1. **Cross-Modality Softmax Competition & Trapezoidal Measure-Weight Distortion**:
   - In `MW-CTAttn` and `LMW-Mamba`, all $M=3$ sensors (`PROPRIO [0:14)`, `VISION [14:23)`, `WRIST [23:30)`) compete inside a **single shared softmax denominator** biased by `alpha * log(w_j)` where `w_j` comes from `compute_local_measure_dt_safe`.
   - When `PROPRIO` runs at `50–100 Hz` (`w_j ≈ 0.01–0.02 s`) and `VISION` at `5–20 Hz` (`w_j ≈ 0.05–0.20 s`), `+1.0 * log(w_j)` suppresses high-rate proprioception by `-0.9` to `-3.0` logits. Worse, at blackout boundaries (`C5`, `[0.80s, 1.40s]`), trapezoidal quadrature assigns `w_j ≈ 0.31 s` to the **stale pre-blackout boundary packet** vs `0.01 s` to a fresh packet at `t_now`, boosting stale state by `+3.43` logits (`MW-CTAttn` dropped to `0.7%` on Reach `C5`).
   - Furthermore, `MW-CTAttn` has **zero recency decay** `-gamma * (t_q - t_j)` at `QueryCrossAttnDecoder`, smearing `0.60 s` of fast joint motion (`> 0.8 rad` yaw sweep) instead of locking onto instantaneous `(q(t_now), p_ee(t_now), p_goal)`.
2. **Co-Temporal Joint Vector Alignment vs Residual Single-Query Bottleneck**:
   - In `Sync-ZOH-Grid` (`exp013/models.py`), `_resample_zoh` explicitly **concatenates** `[vals_proprio, has_0, vals_vision, has_1, vals_wrist, has_2]` into a single co-temporal vector at Layer 0, dedicating **4 full FFN layers** to joint nonlinear mixing over simultaneously aligned `(q, ee_pos, goal_pos)` coordinates.
   - By contrast, in `MW-CTAttn`, each token's input projection contains only one sensor's non-zero slice, and `QueryCrossAttnDecoder` uses a **single static query vector** followed by **only 1 FFN layer** to approximate nonlinear 3D inverse kinematics across `[-0.85, +0.85]` rad yaw.
3. **Why `Sync-ZOH-Grid` Collapses Under Delay/OOO (`C4`: `-41.0%`) and Blackout (`C5`: `-54.2%`)**:
   - Under `180 ms` vision transport delay, `Sync-ZOH-Grid` pastes `p_ee(t_now - 0.18s)` alongside `q(t_now)` with `has_vision = 1.0` and **zero observation-age representation** (`dt_age = t_now - t_cap`), repeating the stale vision reading across the final 9 grid ticks as an artificial zero-velocity plateau and using fragile `float32` `t_f + idx_tie + 1e4` (`~0.98 ms` ULP loss) point selection that discards multi-packet velocity/noise filtering.

Agent A tests two distinct **Temporal Anchor Fusion** architectures (`uses_geometric_prior = False`) designed to unite co-temporal cross-modal nonlinear coupling with continuous-time multi-scale kernel aggregation and explicit per-modality staleness.

---

## Candidate 1: `TAF-QueryCrossModal`

### (1) Research Hypothesis
**Hypothesis H-A1 (Query-Anchored Per-Modality Multi-Scale Aggregation + Deep Co-Temporal Cross-Modal Fusion)**:
Closed-loop multi-rate manipulation does *not* require resampling history onto a dense synchronous time grid if, at query time $t_q$:
1. Each sensor modality $m \in \{0, \dots, M-1\}$ is aggregated **within its own partitioned continuous-time softmax** across logarithmically spaced recency bandwidths $\gamma_{m,h}$ (`~12 ms` instantaneous lock-on heads with zero measure-weight suppression up to `~600 ms` trend/filtering heads with symmetric crowding normalization); and
2. The resulting per-modality multi-scale representations $z_m(t_q)$ and explicit staleness descriptors $a_m(t_q) = f(t_q - t_{\text{latest},m})$ are **concatenated into a single co-temporal joint representation at $t_q$** and processed by a deep multiplicative (`SwiGLU`) cross-modal fusion trunk.

We predict `TAF-QueryCrossModal` will close the `ArmReach3D` kinematic gap with `Sync-ZOH-Grid` on nominal rates while significantly outperforming `Sync-ZOH-Grid` under `180–400 ms` vision delay (`S3`), delay jitter (`S4`), pure out-of-order arrival (`S5`), and `20:1` rate skew (`S1`).

### (2) Proposed Mechanism
1. **Strict `float64` Causal Sanitization & `t_now` Re-Centering**:
   - Events with `t_capture > t_now + 1e-11` or `t_arrival > t_now + 1e-11` (where $t_{\text{now}} = q\_times[:, 0]$) are masked in `torch.float64` and zero-filled *prior* to any linear projection or normalization, guaranteeing `0.0` forward/backward future leakage even under extreme payload spikes.
   - Timestamps are re-centered in `float64` ($\tilde{t}_j = \text{float32}(t_j - t_{\text{now}}) \in [-W, 0]$) before `RelativeCTRoPE`, eliminating large-angle `float32` phase ULP drift under arbitrary clock offsets (`+1000 s`).
2. **Symmetric Kernel Crowding Measure (`compute_symmetric_crowding_weights`)**:
   - Replaces `argsort`-based trapezoidal differences with $w_j = \big(\sum_{k \in \mathcal{V}_{m_j}} \exp(-|\tilde{t}_j - \tilde{t}_k| / \sigma_{\text{dens}})\big)^{-1}$ ($\sigma_{\text{dens}} = 25\text{ ms}$). Co-temporal packets receive identical weights (exact simultaneous-event permutation invariance), `4x` duplicate bursts (`S8`) automatically receive $w_j = 1/4$, and blackout-boundary packets are never artificially inflated.
3. **Lightweight Event Contextualization + `ModalityMultiScaleQueryPool`**:
   - Two `EventContextLayer` blocks allow local packet-to-packet derivative extraction in continuous time.
   - `ModalityMultiScaleQueryPool` runs $H$ multi-scale recency kernels per modality $m$ at $t_q$ (fast half initialized with $\alpha_{\text{crowd}} = 0$ and $\tau \in [12, 60]\text{ ms}$; slow half with $\alpha_{\text{crowd}} > 0$ and $\tau \in [100, 600]\text{ ms}$), backed by learnable modality-specific null slots (`null_logit`, `null_v`) for missing-sensor safety.
4. **Explicit Staleness Conditioning & Deep `SwiGLU` Co-Temporal Trunk**:
   - Concatenates $[z_0(t_q), \dots, z_{M-1}(t_q), a_0(t_q), \dots, a_{M-1}(t_q), \psi(t_q - t_{\text{now}})]$ where $a_m(t_q) \in \mathbb{R}^8$ encodes presence `has_m`, packet density, normalized age, $\log(1 + \Delta\tau_m / 20\text{ ms})$, and multi-timescale exponential freshness decays, feeding 4–6 `GatedCrossModalResBlock` (`SwiGLU`) layers directly at $t_q$.

### (3) Predicted Failure Modes
1. **Prolonged Multi-Sensor Blackout (`0.60 s – 1.00 s` dual Vision+Proprio blackout)**: Because history is compressed directly into $M$ multi-scale vectors at $t_q$ rather than evolving a multi-step chronological latent state across intermediate blackout sub-intervals, integrating acceleration/contact force impulses from `WRIST` alone over a `> 0.60 s` blackout may lose path-dependent hysteresis compared to `TAF-MultiScaleAnchor` or ODE/SSM models.
2. **Non-Stationary Oscillation Faster Than Kernel Half-Width**: If a chaotic trajectory (`dysts`) undergoes multiple full sign reversals inside `[t_now - 0.60s, t_now]` under sparse Poisson sampling, exponential kernel pooling at $t_q$ without intermediate anchor nodes may underfit multi-cycle phase curvature over long forecast horizons ($t_q > t_{\text{now}} + 0.5\text{ s}$).

### (4) Minimal Implementation
Implemented in `exp015/models/agent_a.py` as `TAFQueryCrossModalModel` via `build_candidate("TAF-QueryCrossModal", ...)`:
- **`2M` scale** (`2,001,448` params at `d_out=29`; `2,001,705` at `d_out=30`): `d_model=160, n_heads=5, n_event_layers=2, d_ff_event=320, d_fusion=256, n_fusion_layers=4, d_ff_fusion=384`.
- **`8M` scale** (`7,989,721` params at `d_out=29`): `d_model=288, n_heads=6, n_event_layers=3, d_ff_event=576, d_fusion=448, n_fusion_layers=5, d_ff_fusion=680`.
- **`32M` scale** (`32,093,125` params at `d_out=29`): `d_model=512, n_heads=8, n_event_layers=4, d_ff_event=1024, d_fusion=832, n_fusion_layers=6, d_ff_fusion=1248`.

### (5) Required Ablation
All four mechanistic switches are natively wired via `model.ablate_mode`:
1. `ablate_mode = "no_timestamps"`: Zeros all relative timestamps, disables CT-RoPE rotations, and disables recency kernels/staleness features (reduces per-modality pooling to uniform content attention).
2. `ablate_mode = "no_age"`: Retains CT-RoPE event phase encoding while zeroing explicit modality staleness descriptors $a_m(t_q)$ and query recency decay $-\gamma_{m,h} \Delta t_{q,j}$ (isolates the causal contribution of explicit observation age under `180–400 ms` delay).
3. `ablate_mode = "no_modality_id"`: Zeros `src_emb`, collapses modality query embeddings, and removes modality partitioning (`source_ids == m`) so all streams pool modality-blindly across all arrived events.
4. `ablate_mode = "no_cross_modal"`: Restricts event attention to intra-modality pairs and evaluates the fusion trunk additively per isolated modality $\frac{1}{M}\sum_m f(0, \dots, z_m, \dots, 0)$, mathematically eliminating all multiplicative cross-modal terms.

### (6) Compute Estimate
- **Complexity**: Event encoder runs $L_{\text{ev}}=2$ thin layers at $d=160$ over $N \le 108$ tokens, while the heavy $d_{\text{fusion}}=256$ 4-layer SwiGLU trunk executes **only over $Q=1$ query slot** (`1/30th` the token count of `Sync-ZOH-Grid`'s 30-frame trunk and `1/108th` of a flat event trunk!).
- **FLOPs per forward (`B=128, N=108, Q=1`)**: `~9.1 GFLOPs` at `2M` (`< 0.5 ms` per batch on Colab NVIDIA A100 in `bfloat16` mixed precision with `float64/float32` timestamps); `~38 GFLOPs` at `8M`; `~155 GFLOPs` at `32M`.
- **Peak Training VRAM (`B=128, N=108`)**: `< 0.9 GiB` at `2M`, `< 2.1 GiB` at `8M`, `< 5.4 GiB` at `32M` (comfortably under A100 40 GB / 80 GB limits).
- **Estimated Phase 1 Screening Cost (`2M`, 1 seed × Reach & Push)**: `~2.5–3.5 min` wall-clock on A100 (`~0.6–0.8` Colab CU at reference `~13.08 CU/hr`).

### (7) Falsification Criterion
1. **Primary Capability Falsification**: H-A1 is **falsified** if `TAF-QueryCrossModal` (`2M`) fails to exceed `Ref-MW-CTAttn` by at least `+35` percentage points on `ArmReach3D` (`val_select` `S0_nominal` corrected SR) OR fails to outperform `Ref-Sync-ZOH-Grid` on delayed vision (`S3_fixed_delay_180ms` and `250 ms` delay scan) across paired seeds.
2. **Synchronous Challenger Falsification**: H-A1's claim of native multi-packet kernel advantage over single-packet ZOH is **falsified** if Agent F's `Sync-ZOH-Age` matches or beats `TAF-QueryCrossModal` across all asynchronous stress conditions (`S1` sparse vision, `S4` delay jitter, `S5` OOO, `S6` Poisson, `S8` burst) without statistical disadvantage.
3. **Mechanistic Counterfactual Falsification (Phase 4)**:
   - If `ablate_mode = "no_cross_modal"` degrades `ArmReach3D` success rate by `< 25` percentage points, the co-temporal cross-modal multiplicative coupling sub-hypothesis is falsified.
   - If `ablate_mode = "no_age"` degrades `180 ms / 400 ms` delayed-vision closed-loop performance by `< 5` percentage points (or `< 10%` relative state NRMSE worsening), explicit staleness utilization is falsified (indicating shortcut reliance).

---

## Candidate 2: `TAF-MultiScaleAnchor`

### (1) Research Hypothesis
**Hypothesis H-A2 (Log-Concentrated Multi-Scale Temporal Anchor Lattice + Causal Cross-Modal Anchor Sequence Modeling)**:
Uniform synchronous grids (`Sync-ZOH-Grid` with 30 steps = `20 ms` uniform ticks) face an inherent resolution-horizon trade-off, while single-time query pooling (`TAF-QueryCrossModal`) discards chronological multi-step cross-modal trajectory evolution. By placing $R$ causal temporal anchors $\tau_1 < \dots < \tau_R = t_{\text{now}}$ on a **logarithmically concentrated relative schedule** (ultra-fine `~10–14 ms` spacing near $t_{\text{now}}$ and geometrically expanding spacing back to $t_{\text{now}} - W$), performing **strictly causal per-modality kernel aggregation + staleness tagging at every anchor $\tau_r$**, and running a **causal CT-RoPE Transformer across the $R$ fused multimodal anchor tokens**, the network can simultaneously resolve:
1. Sub-20ms instantaneous kinematics near $t_{\text{now}}$ (required for `ArmReach3D` settling and `ArmGrasp3D` jaw closure), AND
2. Historical multi-step cross-modal dynamics across `0.60 s – 1.00 s` blackouts and frictional contact phases (where delayed vision packets arrived by $t_{\text{now}}$ retroactively populate their true historical capture anchors $\tau_r \ge t_{\text{cap}}$, while later anchors $\tau_r > t_{\text{cap}}$ track the exact growing observation staleness $\Delta\tau_{r,m}$ along the trajectory).

### (2) Proposed Mechanism
1. **Log-Concentrated Relative Anchor Lattice (`build_log_concentrated_anchor_offsets`)**:
   - Defines $R$ relative offsets (`R=16` at `2M`, `20` at `8M`, `24` at `32M`) in `float64`:
     $$\tau_r = t_{\text{now}} - W \frac{(1 + \kappa)^{(R - 1 - r)/(R - 1)} - 1}{\kappa}, \qquad \kappa = 7.0$$
     Because $\tau_r - t_{\text{now}}$ is purely relative, global clock shifts (`+1000 s`) leave all anchor intervals invariant (`0.0` drift).
2. **Double-Causal Per-Anchor Per-Modality Kernel Pooling (`AnchorModalityPool`)**:
   - At each anchor $\tau_r$ and modality $m$, an event $j$ is visible iff it has **both** arrived by decision time ($t_{\text{arr},j} \le t_{\text{now}} + 10^{-11}$, $t_{\text{cap},j} \le t_{\text{now}} + 10^{-11}$) **and** occurred by anchor time ($t_{\text{cap},j} \le \tau_r + 10^{-11}$) in `float64`.
   - Kernel decay bandwidths scale adaptively with local anchor spacing $s_r = 2(\tau_r - \tau_{r-1})$, paired with symmetric crowding weights and modality-specific null priors when $\mathcal{V}_{r,m} = \emptyset$.
   - Computes exact per-anchor per-modality staleness $a_{r,m} \in \mathbb{R}^8$ from $\Delta\tau_{r,m} = \tau_r - \max_{j \in \mathcal{V}_{r,m}} t_j$.
3. **Anchor-Level Co-Temporal Fusion + Causal CT-RoPE Anchor Transformer + Horizon Readout**:
   - Every anchor $r$ immediately fuses $[z_{r,0}, \dots, z_{r,M-1}, a_{r,0}, \dots, a_{r,M-1}]$ through `anchor_fuse_proj` + `GatedCrossModalResBlock`, then attends causally ($\tau_s \le \tau_r$) across the $R$-token chronological lattice via `CausalAnchorTransformerBlock` (`RelativeCTRoPE` + `SwiGLU`), and decodes at `q_times` via `AnchorHorizonReadout` seeded by terminal state $h_R(t_{\text{now}})$.

### (3) Predicted Failure Modes
1. **Capacity Split Between Per-Anchor Trunk and Sequence Attention at Fixed `2M` Budget**: Because parameters are shared between event encoding, anchor pooling, $L=3$ anchor self-attention layers (`O(R^2)`), and horizon readout (`d_anchor=192` vs `TAF-QueryCrossModal`'s `d_fusion=256`), `TAF-MultiScaleAnchor` has slightly lower pure point-wise MLP width at $t_{\text{now}}$ at `2M` scale, though this constraint relaxes at `8M` and `32M`.
2. **Events Older Than Window Horizon $W$**: Events captured prior to $t_{\text{now}} - W$ are only visible to $\tau_1 = t_{\text{now}} - W$ via exponential tail decay; blackouts substantially exceeding $2W$ without recurrent state persistence across windows will eventually decay toward the null prior.

### (4) Minimal Implementation
Implemented in `exp015/models/agent_a.py` as `TAFMultiScaleAnchorModel` via `build_candidate("TAF-MultiScaleAnchor", ...)`:
- **`2M` scale** (`2,000,961` params at `d_out=29`; `2,001,154` at `d_out=30`): `n_anchors=16, d_model=128, n_heads_event=4, n_event_layers=1, d_ff_event=256, d_anchor=192, n_heads_anchor=6, n_anchor_layers=3, d_ff_anchor=370`.
- **`8M` scale** (`8,009,382` params at `d_out=29`): `n_anchors=20, d_model=224, n_heads_event=7, n_event_layers=2, d_ff_event=448, d_anchor=352, n_heads_anchor=8, n_anchor_layers=4, d_ff_anchor=632`.
- **`32M` scale** (`32,085,669` params at `d_out=29`): `n_anchors=24, d_model=384, n_heads_event=8, n_event_layers=3, d_ff_event=768, d_anchor=600, n_heads_anchor=10, n_anchor_layers=6, d_ff_anchor=1120`.

### (5) Required Ablation
1. `ablate_mode = "no_timestamps"`: Collapses anchor causality, CT-RoPE rotations, and local scale-matched recency decay so all anchors pool uniformly over arrived tokens without temporal ordering.
2. `ablate_mode = "no_age"`: Retains chronological anchor ordering and CT-RoPE while zeroing per-anchor modality staleness descriptors $a_{r,m}$ and recency decay biases.
3. `ablate_mode = "no_modality_id"`: Zeros `src_emb` and removes per-modality partitioning across all $R$ anchors.
4. `ablate_mode = "no_cross_modal"`: Evaluates the entire anchor lattice and causal anchor Transformer independently per isolated modality $m$ and averages predictions, removing all cross-modal anchor interactions.
5. **Head-to-Head Structural Comparison vs `TAF-QueryCrossModal`**: Directly isolates the value of an explicit $R$-step multi-scale chronological anchor lattice (`TAF-MultiScaleAnchor`) against direct single-time multi-scale query aggregation (`TAF-QueryCrossModal`) at matched `2.001M` parameters.

### (6) Compute Estimate
- **Complexity**: Compresses $N \le 108$ irregular tokens to $R = 16$ log-spaced anchors ($16^2 = 256$ anchor-pair interactions vs $30^2 = 900$ in `Sync-ZOH-Grid` and $108^2 = 11,664$ in `MW-CTAttn`).
- **FLOPs per forward (`B=128, N=108, Q=1`)**: `~12.8 GFLOPs` at `2M` (`< 0.7 ms` per batch on Colab A100 `bf16`); `~58 GFLOPs` at `8M`; `~265 GFLOPs` at `32M`.
- **Peak Training VRAM (`B=128, N=108`)**: `< 1.1 GiB` at `2M`, `< 2.8 GiB` at `8M`, `< 7.2 GiB` at `32M`.
- **Estimated Phase 1 Screening Cost (`2M`, 1 seed × Reach & Push)**: `~3.0–4.0 min` wall-clock on A100 (`~0.7–0.9` Colab CU).

### (7) Falsification Criterion
1. **Lattice Utility Falsification (vs Candidate 1)**: H-A2's claim that multi-step chronological anchor sequence modeling improves contact/blackout dynamics is **falsified** if `TAF-MultiScaleAnchor` fails to outperform `TAF-QueryCrossModal` on **both** `S7_blackout_600ms` (and Phase 4 `1.0 s` blackout) **and** contact manipulation (`ArmPush3D` / `ArmGrasp3D` stage progression) across paired seeds.
2. **Baseline & Anchor Prior Falsification (vs `Ref-LMW-Mamba` and `Ref-Sync-ZOH-Grid`)**: H-A2 is **falsified** if `TAF-MultiScaleAnchor` fails to beat `Ref-LMW-Mamba` by `>= +35` percentage points on `ArmReach3D` OR fails to beat `Ref-Sync-ZOH-Grid` under `S3_fixed_delay_180ms` and `S5_pure_ooo_arrival`.
3. **Mechanistic Timestamp Falsification (Phase 4)**: H-A2 is **falsified** (indicating spurious non-temporal shortcutting) if shuffling physical timestamps or setting `ablate_mode = "no_timestamps"` fails to significantly degrade state estimation and closed-loop success under asynchronous stress (`S1`, `S3`, `S7`).
