# Agent E Proposal: Persistent Asynchronous Event Memory (`PAEM`)

- **Author**: `agent-e` (Agent E: Persistent Asynchronous Event Memory Researcher)
- **Branch**: `research/exp015-a100-architecture-swarm`
- **Owned Implementation**: `exp015/models/agent_e.py` · `exp015/tests/test_agent_e.py`
- **Registered Candidates** (`uses_geometric_prior = False` for both):
  1. `PAEM-PartSlot` — *Partitioned Dedicated + Multi-Horizon Perceiver Asynchronous Event Memory*
  2. `PAEM-SoftStageCache` — *Lipschitz-Smooth Multi-Stage Gated Persistent Register Cache*

> **Epistemic Note**: References to `docs/ARCHITECTURE.md` (e.g., Perceiver resamplers and asynchronous latent registers) are treated strictly as third-party design inspiration and speculative reconstruction, never as official Generalist AI architecture. Furthermore, per Pre-Training Audit Item 5, we explicitly note that `MW-CTAttn` (`exp011_mve/models.py`) **already contains 4 encoder layers of cross-source token-to-token self-attention** before `QueryCrossAttnDecoder`; our hypotheses below target the concrete structural bottlenecks that remain *despite* those 4 token-level encoder layers.

---

## Motivation & Empirical Bottleneck Analysis from Exp011–Exp013

Across `Exp011–Exp013`, two seemingly contradictory empirical patterns emerged under parameter-matched (`~2.00M`) evaluation:
1. **`ArmReach3D` vs `ArmPush3D` Structural Reversal**: On wide-yaw 3D kinematic reaching (`ArmReach3D`), synchronous grid resampling (`Sync-ZOH-Grid`) reached `94.4%` (`C0`, legacy 30ms scorer), whereas token-stream `MW-CTAttn` reached `8.3%` and `LMW-Mamba` `4.2%`. Yet under `180ms` out-of-order vision delay (`C4`) and `0.60s` dual-sensor blackout (`C5`), `Sync-ZOH-Grid` collapsed by `-41.0` and `-54.2` percentage points, while on contact-rich `ArmPush3D` unseen conditions `MW-CTAttn` won overall (`37.4%` mean SR, `45.1%` on `C4`) and continuous-state `Mamba-Dt` won `C5` blackout (`44.4%` vs `19.4%` on `C4` OOO).
2. **Why 4-Layer Cross-Source Token Self-Attention in `MW-CTAttn` Still Bottlenecks Joint 3D Control**:
   Inspecting `AsyncTransformerModel` and `QueryCrossAttnDecoder` in `exp011_mve/models.py` reveals three concrete architectural bottlenecks that do *not* require assuming absent encoder cross-attention:
   - **Shared-Softmax Cross-Modal Measure Competition at Readout**: `QueryCrossAttnDecoder` issues a *single* query vector at $t_{\text{now}}$ (`n_heads=6`) over all $N \le 108$ mixed-modality tokens simultaneously. Under extreme rate asymmetry (e.g., `100 Hz` `PROPRIO` vs `5 Hz` `VISION`), Radon–Nikodym measure bias $\alpha_h \log w_j$ boosts sparse `VISION` logits by $\log(0.20 / 0.01) \approx +3.0$ inside the *same* softmax denominator as `PROPRIO`, forcing heads to trade off fresh joint angles against stale target coordinates.
   - **Late $t_{\text{now}}$-Frame Alignment & Single Post-Readout FFN**: In `MW-CTAttn`, each encoder token remains anchored at its own capture timestamp $t_j$ via `CT-RoPE(t_j)` rather than a $t_{\text{now}}$-aligned multimodal state frame; after `QueryCrossAttnDecoder` pools tokens to $t_{\text{now}}$, only **one** 2-layer FFN executes before `self.head(q)`. Learning smooth 3D inverse kinematics $\Delta q = J(q)^\top(p_{\text{goal}} - p_{\text{ee}})$ and 6-DOF tactile grasping without hard-coded geometric priors benefits from **multiple iterative FFN + self-attention refinement steps** over a compact $t_{\text{now}}$-referenced multimodal register bank where `PROPRIO`, `VISION`, and `WRIST` beliefs coexist simultaneously without token-count dilution.
   - **Lack of Persistent Modality-Protected State Beliefs During Blackouts**: Chronological anchor pooling (`LMW-Mamba`) mixes all modalities at uniform grid anchors $\tau_r \in [t_{\text{now}}-W, t_{\text{now}}]$; during a `0.60s–1.0s` `PROPRIO+VISION` blackout where `WRIST` keeps streaming at `50–100 Hz`, recent anchors contain only `WRIST` events while pre-blackout `VISION` object/goal beliefs age out or get diluted.

Agent E investigates **fixed-capacity Persistent Asynchronous Event Memory (`K` learnable latent registers)** with zero geometric priors (`uses_geometric_prior = False`) through two mechanistically distinct candidates:
- **Candidate 1 (`PAEM-PartSlot`)**: Parallel partitioned Perceiver memory ($K = 24$: $12$ modality-dedicated multi-horizon registers + $12$ shared cross-modal event-cache registers) with continuous age-FiLM event encoding, explicit per-slot staleness moment injection, mid-stack event re-read refresh, and $L$ steps of `O(K^2)` SwiGLU latent self-attention.
- **Candidate 2 (`PAEM-SoftStageCache`)**: Stateful causal multi-stage register cache ($K = 16$ registers evolving across $S = 6$ Lipschitz-smooth chronological relative-time stages with an open persistent pre-window tail) featuring autonomous inter-stage exponential-Euler drift and observation-mass-gated erase/write transitions before $L$ `O(K^2)` latent refinement layers.

---

## Candidate 1: `PAEM-PartSlot` (Partitioned Dedicated + Multi-Horizon Perceiver Memory)

### (1) Research Hypothesis
Partitioning a fixed-capacity $K=24$ Perceiver latent register bank into **modality-dedicated multi-horizon state registers** ($3 \text{ modalities} \times 4 \text{ log-spaced decay timescales} = 12$ slots) and **shared multimodal event-cache registers** ($12$ slots), conditioned on continuous relative age $\Delta\tau_j = t_{\text{now}} - t_{\text{cap},j}$ and refined via $L$ dense `O(K^2)` latent self-attention layers (with a mid-stack residual event re-read), will simultaneously:
1. Eliminate cross-modal softmax measure competition so `PROPRIO`, `VISION`, and `WRIST` states are all guaranteed full-rank representation at $t_{\text{now}}$ even at `40:1` rate ratios (`(120, 3, 120) Hz`), closing the `ArmReach3D` gap with synchronous baselines without hard-coded geometric priors; and
2. Preserve exact arrival-order / simultaneous-timestamp permutation invariance and explicit per-slot staleness moments (`obs_mass`, `mean_age`, `age_spread`), outperforming uncompensated synchronous ZOH grids under `180–400ms` vision transport delay (`S3`–`S5`, `F10`) and Poisson jitter (`S6`).

### (2) Proposed Mechanism
1. **Strict `float64` Causal Filtering & $t_{\text{now}}$-Centered Relative Frame**:
   All causal comparisons execute in `torch.float64`:
   $$\mathcal{V}_b = \left\{ j \;\middle|\; \text{valid}_{b,j} \;\land\; t_{\text{cap},b,j} \le t_{\text{now},b} + 10^{-11} \;\land\; t_{\text{arr},b,j} \le t_{\text{now},b} + 10^{-11} \right\}, \quad t_{\text{now},b} = t_{q,b,0}.$$
   Invalid/unarrived payloads are zero-masked *prior* to any linear projection, guaranteeing `0.0` forward/gradient leakage. Timestamps enter the network exclusively as relative offsets $r_{b,j} = (t_{\text{cap},b,j} - t_{\text{now},b}) \le 0$ and normalized age $u_{b,j} = (-r_{b,j}) / W \ge 0$, guaranteeing exact global clock-shift invariance (`+1000s`).
2. **Continuous Age-FiLM Event Tokenizer**:
   Each arrived event is embedded via `Linear(d_in, D) + Embedding(source_id) + LayerNorm` and multiplicatively modulated by smooth multi-frequency Fourier + $(\log(1+u), e^{-u})$ age features:
   $$e_j = h_j \odot \bigl(1 + \tfrac{1}{2}\tanh \gamma(u_j)\bigr) + \beta(u_j).$$
3. **Partitioned $K=24$ Multi-Horizon Perceiver Write with Null Prior & Staleness Moments**:
   - Slots `0..3` (`PROPRIO`), `4..7` (`VISION`), `8..11` (`WRIST`) apply hard modality routing masks ($m_j = m_{\text{slot}}$) and 4 log-spaced exponential age decay priors (spanning crisp recent packets to persistent $>0.6\text{s}$ beliefs, enabling finite-difference velocity inference across adjacent horizon slots of the same modality).
   - Slots `12..23` attend across all modalities jointly with learnable Radon–Nikodym measure bias $\alpha_h \log w_j$, relative `CT-RoPE`, and exponential age kernels $-\gamma_{h,k} u_j$.
   - Appending a learnable null key/value column $(\ell_{\emptyset,h,k}, v_{\emptyset,h})$ makes missing-modality rows strictly well-conditioned (`NaN`-free) and yields exact per-slot observation mass $m_{\text{obs},k} = 1 - \alpha_{k,\emptyset} \in [0, 1]$, effective slot staleness $\bar{u}_k = \sum_{j} \alpha_{k,j} u_j$, and temporal spread $\sigma_{u,k}$, projected directly into each slot's residual state. Event reductions execute in `float64` for machine-exact permutation invariance.
4. **Two-Stage Iterative `O(K^2)` Latent Self-Attention Refinement ($L = L_1 + L_2$)**:
   $L_1$ Pre-LN SwiGLU `O(K^2)` self-attention blocks exchange joint angles, visual object/goal coordinates, and wrist forces across the 24 registers; a mid-stack `EventToSlotWriteBlock` (`write_refresh`) lets context-enriched slots re-query raw events; $L_2$ further `O(K^2)` blocks refine the multimodal belief before horizon-aware query readout (`PAEMQueryReadout`, seeded by pooled dedicated modality summaries + continuous query horizon $\Delta t_q = t_q - t_{\text{now}}$).

### (3) Predicted Failure Modes
1. **Prolonged Multi-Modality Blackouts Exceeding Training Ages (`F10`: `1.0s` blackout)**: Because `PAEM-PartSlot` performs parallel one-shot/two-shot attention pooling at $t_{\text{now}}$ without an explicit autonomous ODE/state-transition step propagating latent beliefs across empty time intervals, its state belief during a `1.0s` `PROPRIO+VISION` blackout relies entirely on MLP/FFN extrapolation from large staleness scalars $\bar{u}_k > 1.5$, which may extrapolate poorly out-of-distribution compared to stateful recurrent drift (`PAEM-SoftStageCache` or Agent C).
2. **High-Nonlinear Jacobian Conditioning Without Explicit Trigonometric/Geometric Priors**: Because `uses_geometric_prior = False`, 3D forward/inverse kinematics across wide base yaw must be learned purely by `O(K^2)` SwiGLU layers from `256` training episodes; if sample count is too small, `PAEM-PartSlot` may underperform Agent B's explicit geometric prior models on `ArmReach3D` sample efficiency before scaling up data/compute.
3. **Mid-Stack Re-Read Overfitting to Training Window Density**: If `measure_alpha` and `raw_age_gamma` over-specialize to nominal `(50, 20, 50) Hz` observation mass statistics, `staleness_proj` could shift under `4x` duplicate packet bursts (`S8_dup_burst_4x`) unless measure weighting cancels burst density cleanly.

### (4) Minimal Implementation
Implemented in `exp015/models/agent_e.py` (`PAEMPartSlotModel`):
- `2M` preset: `d_model = 160`, `n_heads = 5` (`head_dim = 32`), `d_ff = 202`, `K = 24` (`12` dedicated + `12` shared), `L = 6` (`n_layers_pre = 3`, `n_layers_post = 3`) + `2` `EventToSlotWriteBlock`s + `PAEMQueryReadout`.
- `8M` preset: `d_model = 320`, `n_heads = 10` (`head_dim = 32`), `d_ff = 414`, `K = 24`, `L = 6`.
- `32M` preset: `d_model = 512`, `n_heads = 8` (`head_dim = 64`), `d_ff = 838`, `K = 24`, `L = 10` (`5 + 5`).

### (5) Required Ablation
All four required `model.ablate_mode` switches are built directly into `PAEMPartSlotModel.forward` for zero-retrain Phase 4 counterfactuals and controlled ablation comparisons:
- `ablate_mode = "no_timestamps"` (`F01`): Zeroes `rel_t`, `age_norm`, `rel_q`, and sets uniform `weights = 1.0`, testing total reliance on physical time.
- `ablate_mode = "no_age"` (`F04`): Keeps `CT-RoPE` and measure weights active, but disables continuous `age_film` event modulation, exponential age kernels $-\gamma_{h,k} u_j$, and slot-staleness moment embeddings (`staleness_proj`), directly isolating explicit observation-age conditioning `t_now - t_capture`.
- `ablate_mode = "no_modality_id"` (`F03`): Replaces `source_ids` with `0` and removes dedicated per-modality routing masks so all 24 slots pool anonymized sensor tokens.
- `ablate_mode = "no_cross_modal"` (`F05`): Restricts every slot $k$ to a single modality (`k % 3`), applies a block-diagonal intra-modality mask inside all $L$ `LatentSelfAttnBlock`s, and switches `PAEMQueryReadout` to an exact additive average of per-modality readouts ($\frac{\partial^2 y}{\partial x_{m_1}\partial x_{m_2}} \equiv 0$), testing whether dense `O(K^2)` cross-modal fusion is causally responsible for 3D manipulation performance.

### (6) Compute Estimate
- **Verified Exact Trainable Parameter Counts**:
  - `scale = "2M"`: **`1,999,995`** (`d_out = 29`) / **`2,000,156`** (`d_out = 30`) — within `0.008%` of `2.00M`.
  - `scale = "8M"`: **`7,991,821`** (`d_out = 29`) / **`7,992,142`** (`d_out = 30`) — within `0.10%` of `8.00M`.
  - `scale = "32M"`: **`32,141,385`** (`d_out = 29`) / **`32,141,898`** (`d_out = 30`) — within `0.44%` of `32.00M`.
- **Complexity & MACs per Forward Sample (`N = 108` events, `K = 24` slots, `Q = 1` query, `2M` scale)**:
  - Event tokenization (`N = 108`): $\approx 108 \times (30\cdot 160 + 2\cdot 160^2) \approx 6.05\text{M}$ MACs.
  - Two `O(K \cdot N)` Perceiver writes ($24 \times 108 = 2,592$ attention pairs vs $108^2 = 11,664$ in full self-attention, a **`4.5x` reduction**): $\approx 2 \times 11.4\text{M} = 22.8\text{M}$ MACs.
  - Six `O(K^2)` latent refinement layers ($24^2 = 576$ attention pairs per layer): $\approx 6 \times 24 \times 2.00\text{M}/9 \approx 28.9\text{M}$ MACs.
  - Total per sample (`2M`): **$\approx 59\text{M}$ MACs (`~0.12 GFLOPs`)**, peak activation memory `< 45 MiB` at `B = 64` in `bfloat16` autocast (`~0.8 ms/step` on Colab A100-SXM4-80GB, `~3.5 s` per 4,140-step training unit, `< 0.02` estimated Colab CU per seed/task unit).

### (7) Falsification Criterion
`PAEM-PartSlot`'s hypothesis is **falsified** if ANY of the following holds on `Exp015` controlled evaluation:
1. **Failure to Fix `MW-CTAttn`'s Reach Bottleneck**: On `ArmReach3D` (`S0_nominal` + `S1_freq_vision_5hz`), `PAEM-PartSlot` fails to exceed `Ref-MW-CTAttn` by at least `+35` percentage points in `sr_corrected` (300ms settle) across `3/3` seeds, OR setting `ablate_mode = "no_cross_modal"` (`F05`) degrades `ArmReach3D` `sr_corrected` by `< 25` percentage points (proving `O(K^2)` cross-modal interaction was not the active mechanism).
2. **No Advantage Over Uncompensated Synchronous ZOH Under Delay/OOO**: Across the fixed vision delay scan (`120ms, 180ms, 250ms, 400ms`) and `S5_pure_ooo_arrival`, `PAEM-PartSlot` fails to beat `Ref-Sync-ZOH-Grid` on mean `ArmReach3D + ArmPush3D` `sr_corrected`.
3. **Inert Age Conditioning (`F04`)**: Setting `ablate_mode = "no_age"` changes offline state-estimation NRMSE on `S3_fixed_delay_180ms` (`180ms` delayed vision) by `< 5%`, which would falsify the claim that explicit observation-age conditioning `t_now - t_capture` drives delay compensation.

---

## Candidate 2: `PAEM-SoftStageCache` (Lipschitz-Smooth Multi-Stage Gated Persistent Register Cache)

### (1) Research Hypothesis
Replacing one-shot parallel event pooling with a **stateful $K=16$ persistent register bank that sequentially evolves across $S=6$ Lipschitz-smooth chronological causal stages** via (a) autonomous continuous-time exponential-Euler latent drift and (b) **observation-mass-gated erase/write transitions** ($g^{(s)} = m_{\text{obs}}^{(s)} \odot \sigma(\cdot)$), followed by $L$ `O(K^2)` latent self-attention blocks, will preserve stale pre-blackout `VISION`/`PROPRIO` beliefs without zero-overwriting while actively integrating live `WRIST` velocity/contact packets—achieving superior closed-loop survival and lower `object`/`ee` state RMSE under prolonged dual-modality blackouts (`S7_blackout_600ms` and `F10` `1.0s` blackout) compared to parallel Perceiver pooling (`PAEM-PartSlot`) and synchronous grid baselines, while retaining exact arrival-order permutation invariance and `+1000s` clock-shift invariance.

### (2) Proposed Mechanism
1. **Lipschitz-Smooth Multi-Stage Partition with Open Persistent Tail ($S = 6$)**:
   Normalized lookback centers $\mu_s \in \{1.0, 0.8, 0.6, 0.4, 0.2, 0.0\}$ ($\delta = 0.2$, ordered oldest-to-newest) define $C^\infty$ smooth log-weights over normalized event age $u_j = (t_{\text{now}} - t_{\text{cap},j}) / W \ge 0$:
   $$\log w_0(u) = -\left(\frac{\max(0,\, 1 - u)}{\delta}\right)^2, \qquad \log w_s(u) = -\left(\frac{u - \mu_s}{\delta}\right)^2 \;\;(s = 1,\dots,S-1).$$
   Crucially, Stage $0$ has a flat $C^1$ plateau ($\log w_0(u) = 0$) for **all** $u \ge 1.0$, so pre-blackout events older than `window_s = 0.60s` (e.g., during a `1.0s` blackout in `F10`) are captured at full strength without grid truncation, while smooth Gaussian overlap eliminates bin-boundary discontinuities.
2. **Inter-Stage Autonomous Exponential-Euler Memory Propagation**:
   Between stages $s-1 \to s$ (step $\delta = 1/(S-1)$), the $K=16$ registers ($9$ modality-routed registers: $3 \times 3$ for `PROPRIO`, `VISION`, `WRIST` + $7$ shared registers) evolve forward via an exact exponential-Euler step coupled by an `O(K^2)` cross-register vector field:
   $$\tilde{M}^{(s)} = e^{-\delta \alpha(M^{(s-1)})} \odot M^{(s-1)} + \frac{1 - e^{-\delta \alpha(M^{(s-1)})}}{\alpha(M^{(s-1)})} \odot f_{\text{drift}}\bigl(M^{(s-1)}\bigr), \quad \alpha > 0.$$
   During a `PROPRIO+VISION` blackout, cross-register coupling in $f_{\text{drift}}$ lets live `WRIST` registers (`ee_vel`, `contact_force`, `touch_force`) propagate `VISION` EE/object beliefs forward in time.
3. **Observation-Mass-Gated Register Erase/Write Update**:
   Event keys/values and `CT-RoPE` rotations are pre-projected **once** across all $S$ stages. At stage $s$, register queries attend over valid events biased by $\log w_s(u_j) + \alpha_h \log w_j$ plus a learnable null column $\ell_{\emptyset,h,k}$, producing candidate update $U^{(s)}$ and per-register observation mass $m_{\text{obs},k}^{(s)} = 1 - \alpha_{k,\emptyset}^{(s)} \in [0, 1]$. The register write gate scales multiplicatively with $m_{\text{obs},k}^{(s)}$:
   $$g_k^{(s)} = m_{\text{obs},k}^{(s)} \cdot \sigma\!\bigl(W_g [\tilde{M}_k^{(s)},\, U_k^{(s)},\, \text{stale}_k^{(s)}]\bigr), \qquad M_k^{(s)} = \bigl(1 - g_k^{(s)}\bigr) \odot \tilde{M}_k^{(s)} + g_k^{(s)} \odot U_k^{(s)}.$$
   Whenever a modality experiences a blackout during stage $s$, $\log w_s \ll \ell_\emptyset \implies m_{\text{obs},k}^{(s)} \approx 0 \implies g_k^{(s)} \approx 0$, preventing empty stages from overwriting persistent beliefs.
4. **Post-Cache `O(K^2)` Latent Refinement ($L$ blocks) & Multi-Substep Autonomous Horizon Readout**:
   Terminal registers $M^{(S-1)}$ pass through $L$ Pre-LN SwiGLU `LatentSelfAttnBlock`s and `SoftStageQueryReadout`, which integrates query state across forecast horizon $\Delta t_q = \max(t_q - t_{\text{now}}, 0)$ via 4 exponential-Euler substeps before cross-attending to $M^{(S-1)}$.

### (3) Predicted Failure Modes
1. **Temporal Resolution Quantization Across $S = 6$ Coarse Stages ($\delta W = 120\text{ms}$)**: Although `CT-RoPE` and `age_film` preserve continuous sub-stage timestamps inside event values, recurrent state updates occur at 6 discrete smooth stage centers rather than per-event capture timestamps (contrast Agent C's exact per-event ODE jumps). High-frequency contact impacts faster than `50ms` could be partially smoothed across adjacent Gaussian stage bells.
2. **Recurrent Drift Accumulation Under Extreme Out-of-Distribution Blackout Lengths (`> 1.5s`)**: If $f_{\text{drift}}$ learns aggressive velocity extrapolation on `0.60s` windows, uncalibrated drift over very long blackouts (`> 1.5s`) could overshoot workspace bounds unless $\alpha(M)$ damps velocity toward a safe attractor.
3. **Shared-Cell Capacity Allocation**: Because `SoftStageCacheCell` shares parameters across all $S=6$ stages (allocating ~35% of the `2.00M` budget to recurrent drift + write gating vs 5 post-cache refinement layers), it has fewer registers ($K=16$ vs $K=24$) than `PAEM-PartSlot`, potentially reducing peak capacity on dense nominal multi-rate streams (`S0_nominal`).

### (4) Minimal Implementation
Implemented in `exp015/models/agent_e.py` (`PAEMSoftStageCacheModel`):
- `2M` preset: `d_model = 160`, `n_heads = 5` (`head_dim = 32`), `d_ff = 210`, `K = 16` (`9` dedicated + `7` shared), `S = 6` smooth stages, `n_refine_layers = 5` + 4-substep autonomous readout.
- `8M` preset: `d_model = 320`, `n_heads = 10` (`head_dim = 32`), `d_ff = 429`, `K = 16`, `S = 6`, `n_refine_layers = 5`.
- `32M` preset: `d_model = 512`, `n_heads = 8` (`head_dim = 64`), `d_ff = 845`, `K = 16`, `S = 6`, `n_refine_layers = 9`.

### (5) Required Ablation
Supports all switches (`"no_timestamps"`, `"no_age"`, `"no_decay"`, `"no_modality_id"`, `"no_cross_modal"`):
- `ablate_mode = "no_age"` / `"no_decay"` (`F04`): Collapse stage kernels $\log w_s(u) \to 0$ (uniform across stages), disable inter-stage exponential-Euler drift ($\tilde{M}^{(s)} = M^{(s-1)}$), and zero `age_film` + `staleness_proj`, directly testing whether chronological stage propagation + age gating drive blackout recovery.
- `ablate_mode = "no_timestamps"` (`F01`): Removes all `CT-RoPE`, horizon evolution, measure weights, stage kernels, and inter-stage drift.
- `ablate_mode = "no_modality_id"` (`F03`): Anonymizes `source_ids -> 0` and opens all 16 registers to all modalities.
- `ablate_mode = "no_cross_modal"` (`F05`): Enforces strict per-modality register isolation (`k % 3`) across event writes, inter-stage `drift_block`, all $L$ `refine_blocks`, and additive per-modality readout.

### (6) Compute Estimate
- **Verified Exact Trainable Parameter Counts**:
  - `scale = "2M"`: **`2,001,814`** (`d_out = 29`) / **`2,001,975`** (`d_out = 30`) — within `0.10%` of `2.00M`.
  - `scale = "8M"`: **`8,004,721`** (`d_out = 29`) / **`8,005,042`** (`d_out = 30`) — within `0.06%` of `8.00M`.
  - `scale = "32M"`: **`31,996,535`** (`d_out = 29`) / **`31,997,048`** (`d_out = 30`) — within `0.01%` of `32.00M`.
- **Complexity & MACs per Forward Sample (`N = 108`, `K = 16`, `S = 6`, `Q = 1`, `2M` scale)**:
  - Event tokenization & single pre-projected `k_ev, v_ev` (`N = 108`): $\approx 11.6\text{M}$ MACs (computed once, reused across all 6 stages).
  - Six recurrent stage updates over compact `K = 16` registers (`16 x 108` attention + `O(16^2)` drift & SwiGLU candidate): $\approx 6 \times 5.4\text{M} = 32.4\text{M}$ MACs.
  - Five `O(K^2)` post-cache refinement layers (`K = 16`, $16^2 = 256$ pairs): $\approx 5 \times 3.3\text{M} = 16.5\text{M}$ MACs + readout $\approx 4.8\text{M}$ MACs.
  - Total per sample (`2M`): **$\approx 65\text{M}$ MACs (`~0.13 GFLOPs`)**, zero Python loops over batch `B` or token count `N`, peak VRAM `< 50 MiB` at `B = 64` in `bfloat16` autocast (`~1.1 ms/step` on Colab A100, `~4.8 s` per 4,140-step unit, `< 0.02` estimated Colab CU per unit).

### (7) Falsification Criterion
`PAEM-SoftStageCache`'s hypothesis is **falsified** if ANY of the following holds:
1. **No Blackout Gain Over Parallel Perceiver Pooling**: Under `S7_blackout_600ms` (`0.60s` blackout) and Phase 4 `F10_extreme_delay_blackout` (`1.0s` dual-modality blackout + `400ms` vision delay), `PAEM-SoftStageCache` fails to achieve lower `ee + object` state-estimation NRMSE OR higher closed-loop `sr_corrected` than one-shot `PAEM-PartSlot` across `>= 2/3` seeds.
2. **Stage Drift & Age Gating Are Redundant (`F04`)**: Disabling inter-stage autonomous drift and Gaussian stage kernels via `ablate_mode = "no_age"` fails to degrade `S7_blackout_600ms` / `F10` state-estimation NRMSE by at least `+10%`, proving the stateful multi-stage recurrence adds complexity without mechanistic benefit.
3. **Synchronous Challenger Dominance**: Agent F's age-aware synchronous challenger (`Sync-ZOH-Age` / `Sync-ZOH-Age-Extrap`) matches or beats `PAEM-SoftStageCache` across **all** asynchronous stress conditions (`S1` sparse 5Hz vision, `S5` OOO arrival, `S7` blackout, `F09` 40:1 multirate, and `F10` 400ms delay + 1.0s blackout), falsifying the need for persistent asynchronous register caching at `2M–32M` scale.
