# Agent F Proposal: Precision-Fixed Causal Synchronous Challengers with Explicit Observation Age & Velocity Extrapolation

- **Agent**: `agent-f` (Strong Synchronous Challenger Researcher)
- **Branch**: `research/exp015-a100-architecture-swarm`
- **Owned Candidates**:
  1. `Sync-ZOH-Age-Extrap` — **Primary Novel Ranked Challenger #1** (`~2.00M` at `2M`, `is_baseline_challenger: False`, `uses_geometric_prior: False`)
  2. `Sync-TimeAware-GRU` — **Primary Novel Ranked Challenger #2** (`~2.00M` at `2M`, `is_baseline_challenger: False`, `uses_geometric_prior: False`)
  3. `Sync-ZOH-Age` — **Controlled Synchronous Baseline Challenger** (`~2.00M` at `2M`, `is_baseline_challenger: True`, `uses_geometric_prior: False`)
  4. `Sync-LatestAge-MLP` — **Lightweight Memoryless Synchronous Challenger** (`~0.25M` at `2M`, `is_baseline_challenger: True`, `low_param_reference: True`, `uses_geometric_prior: False`)

---

## 1. Research Hypothesis

In `Exp013`, industry-standard synchronous resampling (`Sync-ZOH-Grid`) dominated 3D articulated kinematic reaching (`ArmReach3D`: `94.4%` vs `8.3%` for `MW-CTAttn` and `4.2%` for `LMW-Mamba`), because concatenating all sensor modalities onto a common synchronous frame $\tau_g$ enables Layer-0 nonlinear cross-modal coupling (such as implicit Jacobian-transpose products $\Delta q \approx J(q)^\top (p_{\text{goal}} - p_{\text{ee}})$ across randomized base yaw $q_0 \in [-0.85, 0.85]$). However, `Sync-ZOH-Grid` collapsed under `180 ms` vision delay (`C4`: `94.4% \to 53.5%`, `-41.0` pp on Reach; `28.5%` vs `45.1%` for `MW-CTAttn` on Push) and `0.60 s` dual-sensor blackouts (`C5`: `-54.2` pp on Reach; `27.8%` vs `44.4%` for `Mamba-Dt` on Push), while also containing an undocumented numerical bug in `exp013/models.py:109` (`t_f.unsqueeze(1) + idx_tie + 1e4` in `float32`, where `1 ULP` at `1e4` is $2^{-10} \approx 0.98\text{ ms}$, erasing sub-millisecond ordering and breaking simultaneous-event permutation invariance).

**Core Falsifiable Null Hypothesis ($H_0^{\text{sync}}$, Strong Synchronous Challenger Hypothesis)**:
> *Native asynchronous token-stream architectures (`MW-CTAttn`, `LMW-Mamba`, and Agents A–E's native async designs) possess **no irreplaceable architectural advantage** over fixed-grid synchronous control once synchronous grid frames are equipped with:*
> 1. *Sub-millisecond-exact `torch.float64` causal arrival-and-capture filtering ($t_{\text{capture}} \le \tau_g$ AND $t_{\text{arrival}} \le \tau_g$) with permutation-invariant simultaneous-event averaging;*
> 2. *Explicit multi-scale observation age $\Delta\tau_{g,m} = \tau_g - t_{\text{cap},m}^*(\tau_g)$ and intra-modality age-conditioned gating to down-weight stale readings; and*
> 3. *Causal 2-packet damped finite-difference velocity $\hat{v}_{g,m}$ and clamped linear extrapolation $\hat{y}_{g,m}(\tau_g) = y_{g,m} + \hat{v}_{g,m}\min(\Delta\tau_{g,m}, \Delta\tau_{\max})$ (`Sync-ZOH-Age-Extrap`) or synchronous recurrent dynamical state integration (`Sync-TimeAware-GRU`).*

By pairing `Sync-ZOH-Age-Extrap` and `Sync-TimeAware-GRU` with the clean ablation ladder `Ref-Sync-ZOH-Grid` (ZOH only) $\to$ `Sync-ZOH-Age` (+ age only) $\to$ `Sync-LatestAge-MLP` (single-tick `t_now` with age + velocity, zero sequence memory), Agent F subjects every native asynchronous architecture in `Exp015` to the strongest domain-agnostic (`uses_geometric_prior = False`) synchronous control benchmark possible.

---

## 2. Proposed Mechanism

### 2.1 Shared `float64` Causal Synchronous Grid Resampler (`CausalSyncResampler`)
First, we fix the `exp013/models.py:109` `float32 + 1e4` precision loss (`~0.98 ms` ULP) and index tie-breaking bias:
1. **Relative `float64` clock normalization**: Given query anchor $t_{\text{now}} = t_{q,0}$, we immediately compute in `torch.float64`:
   $$\tilde{t}^{\text{cap}}_i = t^{\text{cap}}_i - t_{\text{now}}, \qquad \tilde{t}^{\text{arr}}_i = t^{\text{arr}}_i - t_{\text{now}},$$
   preserving $\sim 10^{-16}\text{ s}$ relative precision around $t_{\text{now}}$ and guaranteeing exact global clock-shift invariance ($t \mapsto t + 1000\text{ s}$).
2. **Dual capture-and-arrival causal grid gate**: Over synchronous grid offsets $\delta_0 < \delta_1 < \dots < \delta_{G-1} = 0$ ($\tau_g = t_{\text{now}} + \delta_g$, $G = 30$, $W = 0.60\text{ s}$), event $i$ of modality $m$ is eligible at grid tick $g$ if and only if:
   $$\mathcal{E}_{g,m}(i) = \text{valid}(i) \;\wedge\; (s_i = m) \;\wedge\; (\tilde{t}^{\text{cap}}_i \le \delta_g + \epsilon) \;\wedge\; (\tilde{t}^{\text{arr}}_i \le \delta_g + \epsilon), \quad \epsilon = 10^{-11}\text{ s}.$$
   Invalid or unarrived payloads ($\tilde{t}^{\text{cap}}_i > \epsilon$ or $\tilde{t}^{\text{arr}}_i > \epsilon$) are zeroed *prior* to `float64` matrix multiplication so even adversarial `NaN`/`Inf` payload spikes on unarrived packets have exact `0.0` effect.
3. **Permutation-invariant simultaneous-event averaging**: For each active modality $m$ and tick $g$, let $\tilde{t}^*_{g,m} = \max_{i \in \mathcal{E}_{g,m}} \tilde{t}^{\text{cap}}_i$. All simultaneous latest packets within $|\tilde{t}^{\text{cap}}_i - \tilde{t}^*_{g,m}| \le 10^{-11}\text{ s}$ are averaged uniformly in `torch.float64`:
   $$y^{(1)}_{g,m} = \frac{1}{|\mathcal{L}_{g,m}|} \sum_{i \in \mathcal{L}_{g,m}} x_{i, \text{slice}(m)}, \qquad \Delta\tau_{g,m} = \operatorname{clamp}(\delta_g - \tilde{t}^*_{g,m},\, 0,\, 10.0).$$
   This resolves `20 us` ($2 \times 10^{-5}\text{ s}$) ordering differences cleanly while ensuring exact (`0.0` drift) permutation invariance across simultaneous or out-of-order packets.
4. **Damped 2-packet causal finite-difference velocity & clamped linear extrapolation**: Among strictly older causal packets $\tilde{t}^{\text{cap}}_i < \tilde{t}^*_{g,m} - \Delta t_{\min}$ ($\Delta t_{\min} = 10^{-4}\text{ s}$, preventing duplicate-burst noise explosion), we similarly average the second-latest capture level $\tilde{t}^{(2)}_{g,m}$ to obtain $y^{(2)}_{g,m}$ and compute:
   $$\hat{v}_{g,m} = 10 \tanh\!\left(\frac{y^{(1)}_{g,m} - y^{(2)}_{g,m}}{10\,(\tilde{t}^*_{g,m} - \tilde{t}^{(2)}_{g,m} + \tau_{\text{damp}})}\right), \qquad \hat{y}^{\text{ext}}_{g,m} = y^{(1)}_{g,m} + \hat{v}_{g,m}\min(\Delta\tau_{g,m}, \tau_{\text{clip}}),$$
   with $\tau_{\text{damp}} = 0.015\text{ s}$ and $\tau_{\text{clip}} = 0.25\text{ s}$, alongside a 4D multi-scale age basis $\phi(\Delta\tau_{g,m}) = [\Delta\tau,\, \log(1 + 20\Delta\tau),\, 1 - e^{-5\Delta\tau},\, 1 - e^{-25\Delta\tau}]$ (all identically `0` at $\Delta\tau = 0$ or when `ablate_mode in ("no_age", "no_timestamps")`).

### 2.2 Architecture 1: `Sync-ZOH-Age-Extrap` (Primary Novel Challenger #1, `~2.00M`)
- **Intra-Modality Age-Gated Stem**: Each modality $m$ maps $[y^{(1)}_{g,m},\, \hat{y}^{\text{ext}}_{g,m},\, \hat{v}_{g,m},\, \phi(\Delta\tau_{g,m}),\, \mathbb{1}_{\text{has}},\, \mathbb{1}_{\text{prev}}] \in \mathbb{R}^{3 D_m + 6}$ through its own Pre-LN Gated Linear Unit (`Linear -> LayerNorm -> SiLU * Sigmoid`), allowing modality $m$ to multiplicatively blend ZOH vs extrapolated values and attenuate stale channels *before* cross-modal summation $h^{(0)}_g = \sum_{m=0}^{M-1} \text{Stem}_m(f_{g,m})$.
- **Causal Relative-Time Synchronous Transformer**: $L$-layer Pre-LN Transformer over $g = 0 \dots G-1$ with lower-triangular causal grid masking ($g_i \ge g_j$) and `ContinuousTimeRoPE` parameterized strictly by relative grid offsets $\delta_g \in [-W, 0]$.
- **Latest-Tick Anchored Continuous-Query Decoder**: Anchors query representations on the current causal filter state $h^{(L)}_{G-1}$ (at $\tau_{G-1} = t_{\text{now}}$) concatenated with continuous sinusoidal horizon features of $t_q - t_{\text{now}}$, cross-attending over the full $G$-step synchronous trajectory via relative-time CT-RoPE.

### 2.3 Architecture 2: `Sync-TimeAware-GRU` (Primary Novel Challenger #2, `~2.00M`)
- **Innovation-Aware Synchronous Frame Stem**: Augments each modality's $[y^{(1)}_{g,m},\, \hat{y}^{\text{ext}}_{g,m},\, \hat{v}_{g,m},\, \phi(\Delta\tau_{g,m}),\, \mathbb{1}_{\text{has}},\, \mathbb{1}_{\text{prev}}]$ with a fresh-innovation indicator $\mathbb{1}_{\text{fresh},g,m} = \mathbb{1}[\Delta\tau_{g,m} \le \Delta\delta_g + 10^{-6}]$ so recurrent update gates explicitly distinguish newly arrived sensor packets from held intervals, summed across modalities plus an explicit grid step-interval embedding $\psi(\Delta\delta_g)$.
- **Multi-Layer Pre-LN Residual GRU + FFN Backbone**: $L$ stacked blocks of `h <- h + GRU(LN(h))` followed by `h <- h + FFN(LN(h))`. Unlike event-stream `Mamba-Dt` (which suffers $\Delta t = 0$ gate saturation on simultaneous events and causal inversions under OOO arrival), `Sync-TimeAware-GRU` steps over canonicalized positive grid increments $\Delta\delta_g > 0$ while retaining recurrent dynamical memory across `0.60 s–1.00 s` blackouts.
- **Anchored Horizon Cross-Attention Readout**: Combines final recurrent state $h^{(L)}_{G-1}$ with query horizon features $t_q - t_{\text{now}}$ and cross-attends over $\{h^{(L)}_g\}_{g=0}^{G-1}$.

### 2.4 Controlled Baselines (`is_baseline_challenger: True`)
- **`Sync-ZOH-Age` (`~2.00M`)**: Direct precision-fixed upgrade of `Ref-Sync-ZOH-Grid` adding *only* `[y^{(1)}_{g,m}, \phi(\Delta\tau_{g,m}), \mathbb{1}_{\text{has}}]` (no finite-difference velocity or extrapolation) to isolate the exact marginal value of observation age vs causal velocity extrapolation.
- **`Sync-LatestAge-MLP` (`~0.25M`, `low_param_reference: True`)**: Single-tick ($G = 1$, $\tau_0 = t_{\text{now}}$) 3-block Residual LayerNorm-SiLU MLP operating on $[y^{(1)},\, \hat{y}^{\text{ext}},\, \hat{v},\, \phi(\Delta\tau),\, \mathbb{1}_{\text{has}},\, \mathbb{1}_{\text{prev}}]$ at $t_{\text{now}}$, testing how much closed-loop performance is already achievable without any multi-step sequence backbone.

---

## 3. Predicted Failure Modes

1. **Aliasing of Intra-Tick High-Frequency Transient Impulses ($f > 1 / (2\Delta\delta_g) \approx 25\text{ Hz}$)**:
   Because `CausalSyncResampler` retains only the latest and second-latest causal packets per modality at each `~20 ms` grid tick, a brief `4 ms` contact-force spike (`100 Hz` wrist force in `S1` / `120 Hz` in Phase 4) occurring and subsiding *between* two grid ticks can be overwritten by the subsequent post-spike packet before the next grid tick $\tau_g$. Native per-event measure-weighted architectures integrate over all intermediate tokens.
2. **Constant-Velocity Extrapolation Error During Abrupt Contact Transitions**:
   In `ArmPush3D` and `ArmGrasp3D`, object velocity changes discontinuously at impact or jaw closure. Under `250–400 ms` extreme vision delay, linear 2-packet extrapolation $\hat{y}^{\text{ext}}$ before/after impact will overshoot the true post-contact position until a post-impact vision frame arrives, forcing the gated stem to rely on learned age attenuation + wrist tactile cues.
3. **Window-Horizon Amnesia Under Extended Blackouts (`> 0.60 s`)**:
   During Phase 4's prolonged `1.00 s` dual-modality blackout (`[0.60 s, 1.60 s]`), once blackout duration exceeds the `0.60 s` causal event buffer (`Exp015SensorQueue` window $W = 0.60\text{ s}$), historical vision/proprio events drop out of the $0.60\text{ s}$ window (`has_m -> 0` across all $G = 30$ ticks), degrading both `Sync-ZOH-Age-Extrap` and `Sync-TimeAware-GRU` (because the GRU re-runs over the `[t_now - W, t_now]` window rather than maintaining an episode-persistent hidden state across control steps).

---

## 4. Minimal Implementation

- **Module**: `exp015/models/agent_f.py` (zero modifications outside Agent F's 3 owned files; zero geometric/kinematic coordinate hardcoding; `uses_geometric_prior = False` for all 4 models).
- **Scale Configurations (`d_in = 30`, `d_out in {29, 30}`)**:
  - `Sync-ZOH-Age-Extrap`:
    - `2M`: `d_model=192, n_heads=6, n_layers=4, d_ff=480` (`~2,001k` params)
    - `8M`: `d_model=384, n_heads=8, n_layers=4, d_ff=984` (`~8,001k` params)
    - `32M`: `d_model=640, n_heads=10, n_layers=6, d_ff=1900` (`~31,943k` params)
  - `Sync-TimeAware-GRU`:
    - `2M`: `d_model=192, n_heads=6, n_layers=4, d_ff=328` (`~1,998k` params)
    - `8M`: `d_model=384, n_heads=8, n_layers=4, d_ff=676` (`~7,992k` params)
    - `32M`: `d_model=640, n_heads=10, n_layers=6, d_ff=1356` (`~31,967k` params)
  - `Sync-ZOH-Age` (`is_baseline_challenger: True`):
    - `2M`: `d_model=192, n_heads=6, n_layers=4, d_ff=644` (`~2,007k` params)
    - `8M`: `d_model=384, n_heads=8, n_layers=4, d_ff=1300` (`~8,008k` params)
    - `32M`: `d_model=640, n_heads=10, n_layers=6, d_ff=2280` (`~32,021k` params)
  - `Sync-LatestAge-MLP` (`is_baseline_challenger: True`, `low_param_reference: True`):
    - `2M`: `d_model=160, n_layers=3, d_ff=208` (`~250k` params)
    - `8M`: `d_model=320, n_layers=3, d_ff=436` (`~1,000k` params)
    - `32M`: `d_model=640, n_layers=3, d_ff=896` (`~4,032k` params)

---

## 5. Required Ablation

Both architectural rungs and runtime `model.ablate_mode` counterfactual hooks are built directly into `exp015/models/agent_f.py`:

1. **Structural 4-Rung Ladder (trained independently under identical budgets/seeds)**:
   - `Ref-Sync-ZOH-Grid` (ZOH only) vs `Sync-ZOH-Age` (+ explicit age $\phi(\Delta\tau)$) vs `Sync-ZOH-Age-Extrap` (+ causal finite-difference velocity $\hat{v}$ + clamped extrapolation + gated stem + causal anchored readout) vs `Sync-LatestAge-MLP` ($G=1$ memoryless control) vs `Sync-TimeAware-GRU` (recurrent vs attention trunk on the identical synchronous features).
2. **Runtime Counterfactual Switches (`model.ablate_mode`)**:
   - `"no_age"`: Zeros $\Delta\tau_{g,m}$, $\phi(\Delta\tau_{g,m})$, $\mathbb{1}_{\text{fresh},g,m}$, and sets $\hat{y}^{\text{ext}}_{g,m} \leftarrow y^{(1)}_{g,m}$ (collapsing extrapolation back to uncompensated ZOH while keeping finite-difference velocity active).
   - `"no_timestamps"`: Enforces strict causal arrival/capture masking first ($0.0$ future leakage), then collapses all arrived relative timestamps to $0.0$ (uniform per-source packet average, $\Delta\tau = 0$, $\hat{v} = 0$).
   - `"no_modality_id"`: Collapses all valid event `source_ids` to `0` prior to slice extraction.
   - `"no_cross_modal"`: Evaluates the entire trunk and query decoder *separately per modality $m \in \{0, \dots, M-1\}$* (feeding only modality $m$'s stem output in isolation) and averages the unimodal latent vectors before the linear readout head, reducing the model to an exact additive GAM $f(x) = \frac{1}{M}\sum_m f_m(x_m)$ with zero cross-modal multiplicative coupling.
   - `"no_decay"`: Zeros the exponential decay channels $[1 - e^{-5\Delta\tau},\, 1 - e^{-25\Delta\tau}]$ in $\phi(\Delta\tau)$.

---

## 6. Compute Estimate

On a single **NVIDIA A100-SXM4-40GB/80GB** (`bfloat16` GEMM autocast with strict `float64` resampling and `float32` relative-time RoPE, sequence length fixed at $G = 30 \ll N = 108$):
- **Attention/Recurrent FLOP advantage**: Because $G = 30$ is $3.6\times$ shorter than $N = 108$ raw event tokens, self-attention complexity $O(G^2)$ is **$13\times$ smaller** than $O(N^2)$ raw event attention, and `Sync-LatestAge-MLP` ($G = 1$) is $> 40\times$ cheaper.
- **Peak VRAM (`batch_size = 64`, `scale = "2M"`)**:
  - Resampler `float64` workspace `[B, G, N] = [64, 30, 108]`: `< 5 MiB`.
  - Total training VRAM per `2M` unit: `~320–450 MiB` (`~1.1 GiB` at `8M`, `~3.4 GiB` at `32M`).
- **Wall-Clock Estimate on Colab A100** (using reference `~13.08 CU/hour` estimate):
  - **Phase 1 Screening** (1 seed $\times$ Reach + Push training + `val_select` closed-loop rollouts):
    - `Sync-ZOH-Age-Extrap` (`2M`): `~3.2 min` (`~0.70 CU`)
    - `Sync-TimeAware-GRU` (`2M`): `~3.5 min` (`~0.76 CU`)
    - `Sync-ZOH-Age` (`2M`): `~3.0 min` (`~0.65 CU`)
    - `Sync-LatestAge-MLP` (`0.25M`): `~1.8 min` (`~0.39 CU`)
    - **Agent F Phase 1 Total**: `~11.5 min` A100 wall time (`~2.5 CU`).
  - **Phase 2 Confirmation** (if promoted, 3 seeds $\times$ Reach/Push/Grasp + full orthogonal stress suite `S0–S9` + delay scan): `~18 min` per promoted candidate (`~3.9 CU`).
  - **Phase 3 Scaling** (`8M` and `32M`, if promoted): `~26 min` (`~5.7 CU`).

---

## 7. Falsification Criterion

Pre-registered quantitative criteria under which Agent F's hypotheses are **falsified** on `test_sealed` (3 paired seeds):

1. **Falsification of $H_0^{\text{sync}}$ (Synchronous Sufficiency Hypothesis)**:
   $H_0^{\text{sync}}$ is **falsified** if at least one parameter-matched (`2.00M ± 5%`, `uses_geometric_prior == False`) native asynchronous candidate from Agents A–E beats **both** `Sync-ZOH-Age-Extrap` and `Sync-TimeAware-GRU` simultaneously on `3/3` paired seeds in:
   - Unseen single-variable asynchronous stress mean closed-loop success rate (`S1–S9` across `Reach + Push + Grasp`) by **$\ge +3.0$ percentage points**, **without** losing on nominal `S0` `ArmReach3D` (`sr_corrected`), **or**
   - Unseen high-ratio / Poisson / pure-OOO state estimation (`S1, S5, S6, S8`) component-wise NRMSE by **$\ge 10\%$ relative** across `3/3` seeds.
2. **Falsification of the Explicit Age & Extrapolation Mechanism (`Sync-ZOH-Age-Extrap` vs `Ref-Sync-ZOH-Grid`)**:
   Our proposed age + velocity extrapolation mechanism is **falsified** if:
   - On fixed-delay `180 ms` (`S3_fixed_delay_180ms`) and combined delay/OOO (`S9_combined`), `Sync-ZOH-Age-Extrap` fails to improve closed-loop `ArmReach3D` + `ArmPush3D` `sr_corrected` over `Ref-Sync-ZOH-Grid` by at least **`+10.0` percentage points** (`3/3` seeds), **or**
   - Setting `model.ablate_mode = "no_age"` at test time on `S3_fixed_delay_180ms` (`180 ms` vision delay) degrades `Sync-ZOH-Age-Extrap` state-estimation NRMSE by **`< 5%` relative** (which would prove the network ignored observation age via a shortcut).
3. **Falsification of Multi-Step Sequence Necessity (via `Sync-LatestAge-MLP`)**:
   For any task/condition where `Sync-ZOH-Age-Extrap` or `Sync-TimeAware-GRU` fails to beat the `0.25M` memoryless `Sync-LatestAge-MLP` by at least **`+3.0` percentage points** in closed-loop success rate (or **`5%` relative** in state NRMSE) across `3/3` seeds, any claim that multi-step `G = 30` sequence modeling is required for that regime is falsified.
