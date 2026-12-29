# Agent C Proposal: Continuous-Time Latent Dynamics (`CTLD-KalmanSSM` & `CTLD-NeuralJumpODE`)

- **Author**: Agent C (Continuous-Time Latent Dynamics Researcher, Exp015 Swarm)
- **Implementation**: [`exp015/models/agent_c.py`](../models/agent_c.py) · **Verification**: [`exp015/tests/test_agent_c.py`](../tests/test_agent_c.py)
- **Geometric Prior Declaration**: `"uses_geometric_prior": False` for both candidates (zero hardcoded robot kinematics, coordinate differences, or joint trigonometry).
- **Epistemic Note**: Architectural concepts in [`docs/ARCHITECTURE.md`](../../docs/ARCHITECTURE.md) are treated strictly as third-party design hypotheses/reconstructions, not official Generalist AI disclosures. All empirical design choices below are anchored in verified [`exp011_mve/models.py`](../../exp011_mve/models.py), [`exp012/models.py`](../../exp012/models.py), and [`exp013/REPORT_EXP013.md`](../../exp013/REPORT_EXP013.md) measurements.

---

## Mechanistic Diagnosis of `Mamba-Dt` in Exp013

In Exp013 (`60/60` matched `~2.00M` GPU units), `Mamba-Dt` achieved the highest mid-episode `0.60s` dual-sensor blackout success rate on `ArmPush3D` (`C5 = 44.4% ± 5.2%`, beating `Sync-ZOH-Grid` `27.8%` and `Trans-IndexPE` `24.3%` on `3/3` seeds), confirming that continuous-time latent state evolution can bridge prolonged observation blackouts without discrete grid staleness. However, `Mamba-Dt` suffered **three severe, mechanistically traceable failures**:

1. **Arrival-Order Streaming Corruption under Out-of-Order Delays (`Exp013-C4`: `41.7% → 19.4%`, `-22.2%`; `ArmGrasp3D C4`: `1.4%`)**:
   `OnlineCausalSensorBuffer` emits causally arrived packets (`t_arrival <= t_now`) ordered by arrival time. When `VISION` experiences `180ms` LogNormal transport delay while `PROPRIO`/`WRIST` have `~10ms` delay, a delayed camera frame captured at $t_{\text{cap}} = 0.82\text{ s}$ arrives at $t_{\text{arr}} = 1.00\text{ s}$ *after* proprioceptive frames from $0.84\text{--}0.99\text{ s}$. Streaming `Mamba-Dt` computed $\Delta t_k = \max(t_k - t_{k-1}, 0)$ in *arrival order*, both injecting the stale $0.82\text{ s}$ camera reading at $t = 0.99\text{ s}$ ($\Delta t = 0$) and subsequently decaying the fresh $0.99\text{ s}$ proprioceptive belief by $\Delta t = 1.00 - 0.82 = 0.18\text{ s}$ on the next step.
2. **Simultaneous-Event Zero-Step Gate Saturation (`Exp013-A S0_sync_20hz`: `NRMSE = 0.9018` vs `S1_multirate_async = 0.3622`)**:
   `MambaDtLayer` clamped `dt_phys = clamp(dt, min=1e-5)` with `dt[:, 0] = 0.05` and processed co-temporal multi-sensor packets ($t_{k} = t_{k-1}$, $\Delta t = 0$) sequentially. Co-temporal packets suffered artificial sequential ordering bias, multi-step double-decay, and gate saturation.
3. **Cross-Modal State Overwriting & Missing Channel-Mixing FFN (`Exp013-C ArmReach3D`: `1.4%` vs `Sync-ZOH-Grid` `94.4%`)**:
   Unlike `TransformerBlock` and `S5VarDtLayer`, `MambaDtLayer` lacked a post-scan channel-mixing FFN (`ff`), and its readout gathered only `h_last` (almost always a `50–100 Hz` `PROPRIO`/`WRIST` token whose skip connection `u * d_skip` overwrote low-rate `VISION` target coordinates) without tracking per-channel observation uncertainty or per-modality staleness. *(Note: we treat this alongside competing hypotheses such as 12D state-supervision incompleteness in Exp013, now controlled by Exp015's unified 25D state target).*

Both Agent C candidates share a **strict `float64` Causal Capture-Time Re-Filtering & Natural-Parameter Co-Temporal Collapse** frontend that eliminates failures (1) and (2) by construction, while testing **two distinct continuous-time dynamical hypotheses** (exact parallel linear-oscillatory Bayesian Riccati filtering vs. chunked nonlinear Exponential-Euler Neural Jump-ODEs):

```mermaid
flowchart LR
    RAW["Arrived Async Stream<br/>(t_cap, t_arr <= t_now, v, src)"] --> SORT["Float64 Causal Filter<br/>& t_cap Chronological Sort"]
    SORT --> COLLAPSE["Co-Temporal (|dt| <= 1e-9)<br/>Float64 Natural-Param Sum<br/>(I_m = sum beta*y, P_m = sum beta)"]
    COLLAPSE --> AGE["Parallel Float64 cummax<br/>Per-Modality Staleness"]
    AGE --> C1["Candidate 1: CTLD-KalmanSSM<br/>O(log M) Mobius-Riccati 2D SDE<br/>+ SwiGLU FFN + SDE Query Evol"]
    AGE --> C2["Candidate 2: CTLD-NeuralJumpODE<br/>O(log M) Jump Backbone + K=8 Chunked<br/>Exp-Euler Jump-ODE + 6-Step ODE Rollout"]
```

---

## Candidate 1: `CTLD-KalmanSSM` (Causal Capture-Sorted Parallel Möbius-Riccati Kalman-SDE Filter)

### 1. Research Hypothesis
If causally arrived asynchronous observations (`t_arrival <= t_now`) are chronologically re-filtered by true physical capture time `t_capture` in `float64`, collapsed at co-temporal instants (`|dt| <= 1e-9`) via commutative natural-parameter addition, and evolved through stacked **2D damped-oscillatory continuous-time linear SDEs with exact Bayesian Riccati variance tracking** and **per-instant SwiGLU cross-modal channel mixing**, then the resulting filter (`CTLD-KalmanSSM`) will:
1. Achieve **exact (`0.0`) invariance** to pure out-of-order packet arrival (`S5_pure_ooo_arrival`) and simultaneous-event permutations (`S0` / `S8_dup_burst_4x`), eliminating `Mamba-Dt`'s `-22.2%` OOO collapse and `0.9018` `S0` collapse;
2. Preserve sparse/delayed `VISION` workspace targets in low-decay high-precision latent channels without high-rate `PROPRIO` overwriting, closing the `ArmReach3D` kinematic coupling gap via per-instant SwiGLU multiplicative mixing while outperforming fixed-grid `Sync-ZOH-Grid` under delay (`S3–S5`) and mid-episode blackout (`S7`).

### 2. Proposed Mechanism
1. **Strict `float64` Causal Capture-Time Sorting & Natural-Parameter Co-Temporal Collapse**:
   - Let $t_{\text{now}} = q_{\text{times}}[:, 0] \in \mathbb{R}$ (`float64`). Events violating `valid_mask`, $t_{\text{cap}} \le t_{\text{now}} + 10^{-11}$, or $t_{\text{arr}} \le t_{\text{now}} + 10^{-11}$ are zero-masked *prior* to any linear/embedding layer (`0.0` forward/gradient leakage) and shifted to $\tilde{t}_j = t_{\text{cap},j} - t_{\text{now}} \le 0$ (`+1000s` clock-shift exactness).
   - Valid arrived events are sorted chronologically by $\tilde{t}_j$ in `float64`. Each event is mapped by a modality-conditioned MLP to natural observation precision $\beta_j = \text{softplus}(r_j) + 10^{-3} \in \mathbb{R}_+^D$ and information $\eta_j = \beta_j \odot y_j \in \mathbb{R}^D$.
   - Consecutive sorted events within $|\Delta \tilde{t}| \le 10^{-9}\text{ s}$ are collapsed via `float64` `scatter_add_` into $M_b \le N$ strictly distinct physical instants $\tau_0 < \tau_1 < \dots < \tau_{M_b - 1} \le 0$ ($\Delta \tau_m = \tau_m - \tau_{m-1} > 10^{-9}\text{ s}$ for $m \ge 1$, $\Delta \tau_0 = 0$):
     $$P_m = \sum_{j \in \mathcal{G}_m} \beta_j, \qquad I_m = \sum_{j \in \mathcal{G}_m} \beta_j \odot y_j$$
   - Exact causal per-modality staleness $\text{age}_{m, s} = \tau_m - \max\{\tau_r \le \tau_m : s \in \mathcal{G}_r\}$ is computed in one parallel `float64` `torch.cummax`.
2. **Exact $O(\log M)$ Parallel Möbius-Riccati 2D Damped-Oscillator Kalman-SDE Scan**:
   - Latent channels are paired into $H = D/2$ isotropic 2D rotational damped-oscillator SDE modes $dz = (-\gamma_h + i\omega_h) z\,dt + \sqrt{2\gamma_h \sigma_h^2}\,dW_t$ ($\gamma_h > 0$). Because isotropic $2 \times 2$ covariance $\Sigma_h I_2$ commutes exactly with planar rotation $R(\omega_h \Delta \tau_m)$, the continuous-discrete Riccati variance update
     $$\Sigma_m^- = a_m^2 \Sigma_{m-1}^+ + \sigma^2 (1 - a_m^2), \qquad \Sigma_m^+ = \frac{\Sigma_m^-}{1 + p_m \Sigma_m^-}, \qquad a_m = e^{-\gamma \Delta \tau_m}$$
     is a **projective $2 \times 2$ Möbius transformation**:
     $$\begin{pmatrix} u_m \\ v_m \end{pmatrix} = \begin{pmatrix} a_m^2 & q_m \\ p_m a_m^2 & 1 + p_m q_m \end{pmatrix} \begin{pmatrix} u_{m-1} \\ v_{m-1} \end{pmatrix}, \qquad \Sigma_m^+ = \frac{u_m}{v_m}$$
     We compose these $2 \times 2$ matrices in **$O(\log M)$ parallel associative scan** (projectively normalized by $T_{11} \ge 1$ at every tree level), matching sequential Riccati recursion to `< 1.2e-7` (`1 ULP` in FP32) with zero sequential Python loops over $M$!
   - Given $(\Sigma_m^-, \Sigma_m^+)$, the complex posterior mean recurrence
     $$\mu_m^+ = \left(\frac{a_m e^{i\omega \Delta \tau_m}}{1 + p_m \Sigma_m^-}\right) \mu_{m-1}^+ + \Sigma_m^+ (p_m z_m)$$
     is solved in one `complex64` $O(\log M)$ `parallel_linear_scan`, uncertainty-gated by $\log \Sigma_m^+$, and followed by a **Pre-LN SwiGLU Cross-Modal FFN** at every instant $\tau_m$.
3. **Closed-Form SDE Query Readout**:
   - At each query time $t_{q, r}$, the latest causal belief $(\mu_{m^*(r)}^+, \Sigma_{m^*(r)}^+)$ ($\tau_{m^*(r)} \le t_{q, r}$) is analytically evolved across $\Delta t_q = \max(t_{q, r} - \tau_{m^*(r)}, 0)$ via $e^{(-\gamma_q + i\omega_q)\Delta t_q}$, fused with per-modality query staleness, and passed through a SwiGLU readout head.

### 3. Predicted Failure Modes
1. **Piecewise-Nonsmooth Stick-Slip Contact Transitions under Prolonged Blackouts (`> 0.8s`)**: Because inter-event propagation within each layer is governed by linear damped harmonic modes $e^{(-\gamma + i\omega)\Delta t}$, sharp nonsmooth transitions during unobservability (e.g., a sliding puck coming to an abrupt Coulomb-friction stop mid-blackout, or jaw contact saturation) must be approximated by superpositions of damped sinusoids, potentially causing slight phase overshoot on `S7_blackout_600ms` / Phase 4 `1.0s` blackout compared to a nonlinear dissipative ODE (`CTLD-NeuralJumpODE`).
2. **Timestamp Noise / Clock Miscalibration**: Because historical sorting trusts $t_{\text{cap}}$ ordering, severe unmodeled inter-sensor clock skew (e.g., $> 50\text{ ms}$ systematic timestamp bias where $t_{\text{cap}}$ itself lies about physical capture order) will misorder the Kalman innovations.

### 4. Minimal Implementation
Implemented in [`exp015/models/agent_c.py`](../models/agent_c.py) (`CTLDKalmanSSMModel`, `KalmanSSMBlock`, `parallel_mobius_riccati_scan`):
- **`scale="2M"`**: `d_model=192` (`96` complex oscillator modes), `n_layers=4`, `d_ff=384` → **`2,007,677` params** (`d_out=29`) / **`2,007,870` params** (`d_out=30`), within `+0.39%` of `2.00M`.
- **`scale="8M"`**: `d_model=320`, `n_layers=6`, `d_ff=704` → **`8,026,365` params** (`d_out=29`) / **`8,026,686` params** (`d_out=30`).
- **`scale="32M"`**: `d_model=576`, `n_layers=8`, `d_ff=1216` → **`32,159,549` params** (`d_out=29`) / **`32,160,126` params** (`d_out=30`).

### 5. Required Ablation
All 5 counterfactual switches are wired directly onto `model.ablate_mode`:
- `"no_timestamps"`: collapses $\tilde{t}_j \to 0, \tilde{t}_q \to 0$ (after causal arrival masking), reducing the trajectory to a single unordered co-temporal precision bag and testing whether temporal ordering & $\Delta \tau$ dynamics drive control performance.
- `"no_decay"`: forces $\Delta \tau_{\text{dyn}} = 0$ and $\Delta t_{q,\text{dyn}} = 0$ ($a_m = 1$, $\omega \Delta \tau = 0$), preserving historical capture-time order while disabling continuous-time exponential decay, rotation, and Riccati process-noise growth.
- `"no_age"`: zeros explicit per-modality staleness $\text{age}_{m,s}$ and query horizon $\Delta t_q$ features while retaining internal SSM decay, isolating implicit Riccati variance $\log \Sigma(t)$ vs. explicit staleness conditioning.
- `"no_modality_id"`: zeros `source_ids` and per-modality staleness breakdown, testing reliance on explicit sensor identity tags.
- `"no_cross_modal"`: filters each modality (`PROPRIO`, `VISION`, `WRIST`) in strict isolation and averages final predictions, testing whether intermediate cross-modal SwiGLU coupling is required for 3D Reach/Push/Grasp.

### 6. Compute Estimate
- **Complexity**: $O(N \log N)$ `float64` sort + $O(M \log M)$ parallel associative scans ($\lceil \log_2 108 \rceil = 7$ vector scan stages, **zero** $O(M)$ Python loops and **zero** $O(N^2)$ attention matrices).
- **Throughput & VRAM (Colab A100, `B=64`, `N=108`, `bfloat16` AMP + `float32/float64` time)**:
  - `2M`: `~1.6 ms` fwd+bwd/batch, `< 0.45 GiB` peak VRAM (`~55–75 s` per 3,000-step Phase 1 training unit, `~0.25 CU`).
  - `8M`: `~2.8 ms` fwd+bwd/batch, `< 0.90 GiB` peak VRAM (`~0.45 CU` per unit).
  - `32M`: `~6.5 ms` fwd+bwd/batch, `< 2.20 GiB` peak VRAM (`~1.05 CU` per unit).

### 7. Falsification Criterion
`CTLD-KalmanSSM`'s hypothesis is **falsified** if any of the following holds under frozen-weight evaluation:
1. **OOO & Co-Temporal Equivalence Falsification**: Pure arrival-order shuffling (`S5_pure_ooo_arrival` vs. `S4_delay_jitter_sorted` at identical arrival/capture realizations) degrades closed-loop SR or state NRMSE by $> 0.1\%$ (must be mathematically $0.0$ drift up to floating-point tolerance), OR `S8_dup_burst_4x` degrades NRMSE by $> 10\%$ relative to `S0_nominal`.
2. **Continuous-Time Decay Falsification**: Setting `model.ablate_mode = "no_decay"` fails to degrade performance on `S7_blackout_600ms` or `S3_fixed_delay_180ms` ($\Delta \text{SR} < 3\%$ and $\Delta \text{EstNRMSE} < 5\%$), proving the continuous-time oscillatory Riccati decay is unused shortcut capacity.
3. **Synchronous Challenger Falsification**: `CTLD-KalmanSSM` fails to outperform fixed-grid `Ref-Sync-ZOH-Grid` on delayed/aperiodic/blackout conditions (`S3–S7` mean SR & state NRMSE) OR loses to `Sync-ZOH-Age` across *all* delay and blackout regimes (`S3–S7` and `180–400 ms` delay scan) despite exact continuous-time capture re-filtering.

---

## Candidate 2: `CTLD-NeuralJumpODE` (Causal Capture-Sorted Chunked Nonlinear Neural Jump-ODE)

### 1. Research Hypothesis
Linear continuous-time state-space filters (`S5-VarDt`, `CTLD-KalmanSSM`) constrain inter-event latent drift to state-independent linear exponentials $e^{\Lambda \Delta t}$, whereas rigid-body tabletop manipulation involves **state-dependent nonlinear dissipative dynamics** (Coulomb sliding deceleration in `ArmPush3D`, contact compliance saturation in `ArmGrasp3D`) and **nonlinear prediction-error innovations** when delayed `VISION` packets arrive. We hypothesize that evolving latent beliefs via a **nonlinear dissipative continuous-time ODE** $\frac{dz}{dt} = -\alpha_\theta(z) \odot z + f_\theta(z)$ across irregular $\Delta \tau > 0$ with **precision-weighted residual innovation jumps** at sorted physical capture instants $\tau_m$—accelerated via a two-level $O(\log M)$ exponential backbone + $K=8$ chunk-parallel Exponential-Euler solver and 6-substep autonomous ODE query rollout—will outperform linear-oscillatory SSMs on contact-rich `ArmPush3D`/`ArmGrasp3D` and prolonged blackouts (`S7_blackout_600ms`, Phase 4 `1.0s` blackout) without sacrificing GPU training speed or OOO permutation invariance.

### 2. Proposed Mechanism
1. **Shared Causal `float64` Capture-Time Sorting & Co-Temporal Collapse**:
   Identical to Candidate 1: filters `t_capture <= t_now` and `t_arrival <= t_now` in `float64`, shifts timestamps relative to $t_{\text{now}}$, sorts chronologically by $\tilde{t}_j$, collapses co-temporal events ($|\Delta \tilde{t}| \le 10^{-9}$) via `float64` `scatter_add_` into $(I_m, P_m)$ at unique instants $\tau_0 < \dots < \tau_{M_b-1} \le 0$, and computes observation confidence $c_m = \frac{P_m}{P_m + \pi_0} \in [0, 1)^D$.
2. **Two-Level Chunk-Parallel Nonlinear Neural Jump-ODE (`K = 8`)**:
   Naively integrating a nonlinear neural ODE sequentially across $M = 108$ irregular events requires $108$ serial GEMM launches per layer (`~660 ms`/batch on CPU). `CTLD-NeuralJumpODE` eliminates serial depth bottlenecks via a strictly causal, padding-invariant two-level solver:
   - **Pass 1 (Global $O(\log M)$ Continuous-Time Exponential Jump Backbone)**: Computes exact causal multi-timescale exponential summary states $s_m = (1 - g_m) e^{-\lambda_m \Delta \tau_m} \odot s_{m-1} + g_m \odot d_m$ across all $M$ instants in one $O(\log M)$ `parallel_linear_scan`, supplying exact causal boundary initial conditions $z_{c, 0}^{\text{init}} = s_{c K - 1}$ ($s_{-1} = 0$) to every chronological chunk $c \in \{0, \dots, \lceil M/K \rceil - 1\}$.
   - **Pass 2 (Batched Intra-Chunk Nonlinear Exponential-Euler Flow & Residual Jump, `K = 8` steps across all `B * n_chunks` simultaneously)**:
     For local step $j = 0, \dots, 7$:
     - *Continuous-time nonlinear ODE drift over $\Delta \tau_{c, j} \ge 0$*:
       $$\alpha = \text{softplus}(W_\alpha \text{LN}(z)) + 10^{-3}, \qquad r = \tanh(W_v \text{LN}(z)) \odot \text{silu}(W_g \text{LN}(z))$$
       $$z^- = e^{-\alpha \Delta \tau_{c, j}} \odot z + \phi_1(\alpha \Delta \tau_{c, j}) \odot r, \qquad \phi_1(u) = \frac{1 - e^{-u}}{u}$$
       (Using 2nd-order Taylor fallback $\Delta \tau (1 - \tfrac{1}{2}\alpha \Delta \tau)$ for $u \le 10^{-4}$; at $\Delta \tau = 0$, $z^- = z$ identically).
     - *Precision-weighted innovation residual jump at $\tau_{c, j}$*:
       $$\delta_{c, j} = c_{c, j} \odot (x_{c, j} - z^-), \qquad z^+ = z^- + \sigma(G_\theta(z^-, \delta_{c, j}, c_{c, j} \odot x_{c, j})) \odot U_\theta(z^-, \delta_{c, j}, c_{c, j} \odot x_{c, j})$$
     - Followed by a batched `[B, M, D]` SwiGLU cross-modal FFN.
3. **6-Substep Autonomous Continuous-Time ODE Query Rollout**:
   From the last causal Jump-ODE state $z(\tau_{m^*(q)}^+)$, integrates a dedicated autonomous nonlinear vector field $\frac{dz}{dt} = -\alpha_{\text{ro}}(z) \odot z + f_{\text{ro}}(z)$ forward across $\Delta t_q = \max(t_q - \tau_{m^*(q)}, 0)$ in $S = 6$ exact Exponential-Euler substeps $\delta t = \Delta t_q / 6$, fused with per-modality query staleness features into the SwiGLU readout head.

### 3. Predicted Failure Modes
1. **Chunk-Boundary Nonlinear State Reset (`K = 8` Horizon Truncation)**: While Pass 1 propagates exact long-range exponential state across the full window, the *nonlinear* ODE state resets to the Pass 1 summary at every `K = 8`-instant boundary (`~80–160 ms` at training rates). Phenomena requiring $> 8$ consecutive purely nonlinear state transitions without linear-exponential summary compressibility could lose higher-order curvature across chunk boundaries.
2. **Autonomous Vector-Field Drift under Distribution-Shifted Extreme Horizons (`> 1.5s`)**: Unlike `CTLD-KalmanSSM`'s strictly contractive linear-SDE modes ($\text{Re}(-\gamma + i\omega) < 0$), learned nonlinear forcing $f_{\text{ro}}(z)$ in the autonomous rollout head can converge to a spurious non-zero fixed point $\alpha_{\text{ro}}(z^*)^{-1} f_{\text{ro}}(z^*)$ when extrapolated far beyond training blackout horizons.

### 4. Minimal Implementation
Implemented in [`exp015/models/agent_c.py`](../models/agent_c.py) (`CTLDNeuralJumpODEModel`, `ChunkedJumpODEBlock`):
- **`scale="2M"`**: `d_model=176`, `n_layers=3`, `d_ff=212`, `chunk_size=8`, `rollout_steps=6` → **`2,000,381` params** (`d_out=29`) / **`2,000,558` params** (`d_out=30`), within `+0.03%` of `2.00M`.
- **`scale="8M"`**: `d_model=288`, `n_layers=5`, `d_ff=332`, `chunk_size=8`, `rollout_steps=6` → **`8,012,717` params** (`d_out=29`) / **`8,013,006` params** (`d_out=30`), within `+0.16%` of `8.00M`.
- **`scale="32M"`**: `d_model=512`, `n_layers=6`, `d_ff=816`, `chunk_size=8`, `rollout_steps=6` → **`31,983,805` params** (`d_out=29`) / **`31,984,318` params** (`d_out=30`), within `-0.05%` of `32.00M`.

### 5. Required Ablation
Supports the identical 5 `model.ablate_mode` hooks (`"no_timestamps"`, `"no_decay"`, `"no_age"`, `"no_modality_id"`, `"no_cross_modal"`):
- Specifically, `"no_decay"` sets $\Delta \tau_{\text{dyn}} = 0$ and $\Delta t_{q,\text{dyn}} = 0$, reducing *both* the intra-chunk Exponential-Euler ODE drift ($z^- = z$) and the 6-substep autonomous ODE rollout ($z_{\text{ro}} = z_{\text{anchor}}$) to exact identity maps while keeping all discrete residual jumps active—cleanly isolating continuous-time ODE flow from discrete event updates.
- Direct paired comparison against `CTLD-KalmanSSM` at matched `2.00M` parameters isolates **nonlinear Jump-ODE drift + residual innovation** against **exact linear-oscillatory Bayesian Riccati filtering** on the identical co-temporal frontend.

### 6. Compute Estimate
- **Complexity**: Only `K = 8` chunked GEMM steps per layer (`3 * 8 + 6 = 30` small GEMM launches total at `2M`, independent of sequence length $N$, `~8x` fewer launches than an unchunked $N=108$ Jump-ODE!).
- **Throughput & VRAM (Colab A100, `B=64`, `N=108`, `bfloat16` AMP + `float32/float64` time)**:
  - `2M`: `~2.4 ms` fwd+bwd/batch, `< 0.55 GiB` peak VRAM (`~75–95 s` per Phase 1 unit, `~0.32 CU`).
  - `8M`: `~4.2 ms` fwd+bwd/batch, `< 1.15 GiB` peak VRAM (`~0.60 CU` per unit).
  - `32M`: `~8.8 ms` fwd+bwd/batch, `< 2.70 GiB` peak VRAM (`~1.35 CU` per unit).

### 7. Falsification Criterion
`CTLD-NeuralJumpODE`'s nonlinear ODE-Jump hypothesis is **falsified** if:
1. **Nonlinear Flow Redundancy Falsification**: At matched `2.00M` budget and seeds, `CTLD-NeuralJumpODE` fails to improve over linear-oscillatory `CTLD-KalmanSSM` on contact-rich `ArmPush3D` / `ArmGrasp3D` OR blackout conditions (`S7_blackout_600ms` and Phase 4 `1.0s` blackout) by any consistent positive margin across seeds, indicating linear damped-oscillator SDEs + SwiGLU readout already capture the controllable dynamics at lower latency.
2. **Autonomous ODE Rollout Falsification**: Setting `model.ablate_mode = "no_decay"` fails to degrade `S7_blackout_600ms` and `S3_fixed_delay_180ms` closed-loop SR / state estimation error, proving the nonlinear Exponential-Euler drift and 6-substep autonomous ODE rollout do not learn physically predictive vector fields.
3. **Synchronous Extrapolation Challenger Falsification**: `CTLD-NeuralJumpODE` fails to beat `Sync-ZOH-Age-Extrap` (explicit finite-difference linear extrapolation on a synchronous grid) under nonlinear contact/friction blackouts (`ArmPush3D S7_blackout_600ms` and `180–400 ms` vision delay scan).
