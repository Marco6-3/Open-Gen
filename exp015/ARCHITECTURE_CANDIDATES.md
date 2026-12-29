# Exp015 Registered Architecture Candidates & Complete Registry Specification

- **Branch**: `research/exp015-a100-architecture-swarm`
- **Dynamic Registry Source**: [`exp015/models/registry.py`](models/registry.py) · **Contract Validator**: [`exp015/contracts.py`](contracts.py)
- **Independent Audit Verdict**: **17 / 17 Models Passed Phase 0 Pre-Training Credibility Gate** ([`AUDIT_REPORT.md`](AUDIT_REPORT.md))
  - **`12` Novel Competing Candidates** (`2` each from Agents A–F; strictly `<= MAX_NOVEL_CANDIDATES = 12`)
  - **`2` Synchronous Baseline Controls** (`Sync-ZOH-Age` @ `2.01M`, `Sync-LatestAge-MLP` @ `0.25M` `low_param_reference=True`)
  - **`3` Precision-Wrapped Exp013 Reference Baselines** (`Ref-MW-CTAttn`, `Ref-LMW-Mamba`, `Ref-Sync-ZOH-Grid`)

---

## 1. Master Registry Table (Exact Live-Verified Parameter Counts & Flags)

All trainable parameter counts below were queried directly from `exp015.models.registry.build_registered_model(name, d_in=30, d_out=d_out, scale=scale)` for `d_out = 29` (`ArmReach3D` / `ArmPush3D`: `25D` state + `4D` action) and `d_out = 30` (`ArmGrasp3D`: `25D` state + `5D` action).

| # | Model Name | Agent | Role | Family | `uses_geometric_prior` | `low_param_reference` | `2M` Params (`d_out=29 / 30`) | `8M` Params (`d_out=29 / 30`) | `32M` Params (`d_out=29 / 30`) | Supported `ablate_mode` Switches |
| :-: | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | **`TAF-QueryCrossModal`** | `Agent_A` | Novel | `Temporal_Anchor_Fusion` | `False` | `False` | `2,001,448` / `2,001,705` | `7,989,721` / `7,990,170` | `32,093,125` / `32,093,958` | `no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 2 | **`TAF-MultiScaleAnchor`** | `Agent_A` | Novel | `Temporal_Anchor_Fusion` | `False` | `False` | `2,000,961` / `2,001,154` | `8,009,382` / `8,009,735` | `32,085,669` / `32,086,270` | `no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 3 | **`OCG-EntityGraph-CT`** | `Agent_B` | Novel | `Object_Centric_Geometric` | **`True`** | `False` | `1,998,101` / `1,998,278` | `8,003,173` / `8,003,526` | `32,007,049` / `32,007,754` | `no_geo_prior`, `no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 4 | **`OCG-BilinearJ-CT`** | `Agent_B` | Novel | `Object_Centric_Geometric` | **`True`** | `False` | `1,999,985` / `2,000,166` | `7,996,353` / `7,996,722` | `31,996,481` / `31,997,218` | `no_geo_prior`, `no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 5 | **`CTLD-KalmanSSM`** | `Agent_C` | Novel | `Continuous_Time_Latent_Dynamics` | `False` | `False` | `2,007,677` / `2,007,870` | `8,026,365` / `8,026,686` | `32,159,549` / `32,160,126` | `no_timestamps`, `no_decay`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 6 | **`CTLD-NeuralJumpODE`** | `Agent_C` | Novel | `Continuous_Time_Latent_Dynamics` | `False` | `False` | `2,000,381` / `2,000,558` | `8,012,717` / `8,013,006` | `31,983,805` / `31,984,318` | `no_timestamps`, `no_decay`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 7 | **`MRH-FastSlowCascade`** | `Agent_D` | Novel | `Multi_Rate_Hierarchical` | `False` | `False` | `2,002,199` / `2,002,320` | `8,013,297` / `8,013,522` | `32,037,453` / `32,037,862` | `no_timestamps`, `no_age`, `no_cross_modal`, `no_modality_id` |
| 8 | **`MRH-HarmonicClockwork`** | `Agent_D` | Novel | `Multi_Rate_Hierarchical` | `False` | `False` | `2,001,073` / `2,001,170` | `7,994,365` / `7,994,542` | `32,034,941` / `32,035,254` | `no_timestamps`, `no_age`, `no_cross_modal`, `no_modality_id` |
| 9 | **`PAEM-PartSlot`** | `Agent_E` | Novel | `Persistent_Async_Event_Memory` | `False` | `False` | `1,999,995` / `2,000,156` | `7,991,821` / `7,992,142` | `32,141,385` / `32,141,898` | `no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 10 | **`PAEM-SoftStageCache`** | `Agent_E` | Novel | `Persistent_Async_Event_Memory` | `False` | `False` | `2,001,814` / `2,001,975` | `8,004,721` / `8,005,042` | `31,996,535` / `31,997,048` | `no_timestamps`, `no_age`, `no_modality_id`, `no_cross_modal` |
| 11 | **`Sync-ZOH-Age-Extrap`** | `Agent_F` | Novel | `Synchronous_Challenger` | `False` | `False` | `2,001,149` / `2,001,342` | `8,002,133` / `8,002,518` | `31,944,209` / `31,944,850` | `no_age`, `no_timestamps`, `no_modality_id`, `no_cross_modal`, `no_decay` |
| 12 | **`Sync-TimeAware-GRU`** | `Agent_F` | Novel | `Synchronous_Challenger` | `False` | `False` | `2,000,773` / `2,000,966` | `7,992,145` / `7,992,530` | `31,974,961` / `31,975,602` | `no_age`, `no_timestamps`, `no_modality_id`, `no_cross_modal`, `no_decay` |
| 13 | **`Sync-ZOH-Age`** | `Agent_F` | Sync Control | `Synchronous_Baseline_Challenger` | `False` | `False` | `2,007,537` / `2,007,730` | `8,008,705` / `8,009,090` | `32,026,869` / `32,027,510` | `no_age`, `no_timestamps`, `no_modality_id`, `no_cross_modal`, `no_decay` |
| 14 | **`Sync-LatestAge-MLP`** | `Agent_F` | Low-Param Control | `Synchronous_Baseline_Challenger` | `False` | **`True`** | `250,253` / `250,414` | `989,497` / `989,818` | `3,950,237` / `3,950,878` | `no_age`, `no_timestamps`, `no_modality_id`, `no_cross_modal`, `no_decay` |
| 15 | **`Ref-MW-CTAttn`** | `Reference` | Exp013 Ref | `Measure_Weighted_CT_Attention` | `False` | `False` | `2,024,331` / `2,024,524` | `8,010,597` / `8,010,918` | `32,293,289` / `32,293,866` | `no_timestamps`, `no_modality_id`, `no_cross_modal` |
| 16 | **`Ref-LMW-Mamba`** | `Reference` | Exp013 Ref | `Local_Measure_Anchor_Mamba_Dt` | `False` | `False` | `2,004,937` / `2,005,130` | `8,058,893` / `8,059,278` | `31,944,613` / `31,945,382` | `no_timestamps`, `no_modality_id`, `no_cross_modal` |
| 17 | **`Ref-Sync-ZOH-Grid`** | `Reference` | Exp013 Ref | `Synchronous_ZOH_Grid_Transformer` | `False` | `False` | `2,012,165` / `2,012,358` | `8,015,981` / `8,016,302` | `32,302,973` / `32,303,550` | `no_timestamps`, `no_cross_modal` |

**Budget Fairness Summary**:
- Across all **12 novel candidates**, `2M` trainable parameters lie tightly within **`[1,998,101, 2,007,870]` (`2.00M -0.09% / +0.39%`)**, well inside the pre-registered `[1.90M, 2.10M]` (`±5%`) gate; `8M` lies within **`[7,989,721, 8,026,686]` (`8.00M -0.13% / +0.33%`)**; `32M` lies within **`[31,944,209, 32,160,126]` (`32.00M -0.17% / +0.50%`)**.
- All **17 / 17** models satisfy `0.0` future-arrival & future-capture leakage (`float64` boundary `t <= t_now + 1e-11`), exact `0.0` output on `N = 0`, NaN-free missing-`VISION` forward/backward execution, `< 1e-4` `+1000 s` global clock-shift invariance, `< 1e-5` simultaneous-timestamp permutation invariance, and `<= 1.15e-6` `B=1` vs `B=5` padding invariance.

---

## 2. Per-Family Architecture Cards, Mechanisms & Pre-Registered Falsification Criteria

### 2.1 Agent A — Temporal Anchor Fusion ([`exp015/models/agent_a.py`](models/agent_a.py))

1. **`TAF-QueryCrossModal`** (`uses_geometric_prior=False`, `2M: 2,001,448`)
   - **Core Mechanism**: Re-centers causal timestamps in `float64` ($\tilde{t}_j = t_j - t_{\text{now}}$), runs 2–4 lightweight `RelativeCTRoPE` event-context layers weighted by symmetric kernel crowding $w_j = (\sum_{k \in \mathcal{V}_{m_j}} e^{-|\tilde{t}_j - \tilde{t}_k| / 25\text{ms}})^{-1}$, aggregates each modality $m \in \{0,1,2\}$ **independently** at $t_q$ across multi-scale exponential recency heads (`12 ms` zero-crowding sharp heads to `600 ms` trend heads + modality null priors), concatenates $[z_{0..2}(t_q), a_{0..2}(t_q), \psi(t_q - t_{\text{now}})]$ with 8D per-modality staleness descriptors, and applies a 4–6 block `SwiGLU` co-temporal cross-modal trunk directly at $t_q$.
   - **Falsification Criterion**: Falsified if Reach `S0` `sr_corrected` fails to exceed `Ref-MW-CTAttn` by `>= +45.0 pp`, if it fails to beat `Sync-ZOH-Age` and `Sync-LatestAge-MLP` across `{S1, S3, S4, S5, S6, S8, F09, F10}`, if `F05` (`no_cross_modal`) drops Reach SR by `< 25 pp`, or if `F04` (`no_age`) degrades `180–400 ms` delayed-vision SR by `< 5 pp` (`< 10%` relative NRMSE).

2. **`TAF-MultiScaleAnchor`** (`uses_geometric_prior=False`, `2M: 2,000,961`)
   - **Core Mechanism**: Constructs $R \in \{16, 20, 24\}$ log-concentrated relative causal anchors $\tau_1 < \dots < \tau_R = t_{\text{now}}$ ($\kappa = 7.0$: `~10–14 ms` spacing near $t_{\text{now}}$, geometrically coarser toward $t_{\text{now}} - W$). Enforces double causality ($t_{\text{arr}} \le t_{\text{now}}$ and $t_{\text{cap}} \le \tau_r$) per modality at every anchor with scale-matched recency kernels and 8D per-anchor staleness $a_{r,m}$, fuses all modalities co-temporally at each anchor, runs 3–6 causal CT-RoPE anchor Transformer layers, and decodes at $t_q$ from $h_R(t_{\text{now}})$ + anchor cross-attention.
   - **Falsification Criterion**: Falsified if it fails to beat `Ref-LMW-Mamba` by `>= +35–45 pp` on Reach `S0`, fails to beat `Ref-Sync-ZOH-Grid` on `S3/S5`, or fails to outperform single-point `TAF-QueryCrossModal` on `S7_blackout_600ms`, `F10b/c` (`1.0 s` blackout), or contact manipulation (`ArmPush3D` / `ArmGrasp3D`).

---

### 2.2 Agent B — Object-Centric Geometric Representation ([`exp015/models/agent_b.py`](models/agent_b.py))

3. **`OCG-EntityGraph-CT`** (`uses_geometric_prior=True`, `2M: 1,998,101`)
   - **Core Mechanism**: Extracts `float64` tie-averaged modality snapshots and integrates arrived `WRIST` linear velocities across the camera delay gap $(t_{\text{vis}}, t_{\text{now}}]$ via permutation-invariant Voronoi cell quadrature ($\hat{p}_{\text{ee}}(t_{\text{now}}) = p_{\text{ee}}(t_{\text{vis}}) + \sum w_i v_{\text{ee},i}$), computes 12D $SO(2)^4$ serial-chain joint harmonics $\Phi_{\text{trig}}(\hat{q})$, updates 4 entity tokens (`ARM_KIN`, `END_EFFECTOR`, `OBJECT`, `GOAL`) via CT-RoPE event cross-attention, and passes messages over 18D directed yaw-frame $R_z(-\hat{q}_0)\Delta\hat{p}_{uv}$ relational edges + low-rank bilinear readout. All geometric operations zero cleanly under `ablate_mode="no_geo_prior"`.
   - **Falsification Criterion**: Falsified as general temporal architecture if `F06` (`no_geo_prior`) erases `> 75%` of its gain over `Ref-MW-CTAttn` (dropping below `Sync-ZOH-Age` and best non-geometric async candidate); conversely, geometric prior is falsified as redundant if `Δ_geo < 3.0 pp` on Reach/Grasp or if full `OCG-EntityGraph-CT` fails to beat non-geometric `Sync-ZOH-Age-Extrap` / `TAF-QueryCrossModal` by `>= +5.0 pp`.

4. **`OCG-BilinearJ-CT`** (`uses_geometric_prior=True`, `2M: 1,999,985`)
   - **Core Mechanism**: Enriches individual sensor events with intra-sensor geometric invariants, prepends 3 Layer-0 Voronoi-extrapolated modality anchor tokens (`ANCHOR_PROPRIO`, `ANCHOR_VISION`, `ANCHOR_WRIST` at $\tilde{t}=0$) into a 4-layer per-source-calibrated log-measure CT-RoPE Transformer over `[3 + N]` tokens, and decodes via an explicit factorized low-rank Jacobian-transpose bilinear field $W_{\text{bi}}(\tanh(U_{\text{kin}}\text{LN}(z_{\text{kin}})) \odot (U_{\text{sp}}\text{LN}(z_{\text{sp}})))$.
   - **Falsification Criterion**: Falsified if Reach `S0/S1/S2` `sr_corrected` `< 75.0%`, if `F06` (`no_geo_prior`) yields `< 3.0 pp` difference (or reveals `< 5.0 pp` margin over domain-agnostic models), or if `400 ms` delay (`F10a`) causes steeper contact/object NRMSE degradation than non-extrapolative `Agent A/C`.

---

### 2.3 Agent C — Continuous-Time Latent Dynamics ([`exp015/models/agent_c.py`](models/agent_c.py))

5. **`CTLD-KalmanSSM`** (`uses_geometric_prior=False`, `2M: 2,007,677`)
   - **Core Mechanism**: Chronologically re-sorts causally arrived events by `float64` capture offset $\tilde{t}_j = t_{\text{cap},j} - t_{\text{now}} \le 0$, collapses co-temporal events ($|\Delta\tilde{t}| \le 10^{-9}\text{ s}$) via commutative `float64` `scatter_add_` in natural parameters $(P_m = \sum \beta_j, I_m = \sum \beta_j \odot y_j)$, tracks exact causal staleness via parallel `float64` `cummax`, solves continuous-discrete 2D damped-oscillator Bayesian Riccati variance + complex posterior mean filtering in **$O(\log M)$ parallel projective $2\times 2$ Möbius-Riccati & linear scans** + per-instant `SwiGLU` mixing, and analytically evolves belief to $t_q$.
   - **Falsification Criterion**: Falsified if `S5_pure_ooo_arrival` vs `S4_delay_jitter_sorted` or `F07` simultaneous-event drift exceeds `1e-4`, if `ablate_mode="no_decay"` degrades `S7`/`S3` by `< 3 pp` SR (`< 5%` NRMSE), or if it loses to `Ref-Sync-ZOH-Grid` and `Sync-ZOH-Age` across delay/blackout conditions (`S3–S7`, `F10b/c`).

6. **`CTLD-NeuralJumpODE`** (`uses_geometric_prior=False`, `2M: 2,000,381`)
   - **Core Mechanism**: Shares the exact `float64` capture-sorted co-temporal natural-parameter frontend, then pairs a global $O(\log M)$ continuous-time exponential jump scan (supplying exact chunk-boundary states) with a **$K = 8$ chunk-parallel nonlinear dissipative Exponential-Euler Neural Jump-ODE** ($dz/dt = -\alpha_\theta(z)\odot z + f_\theta(z)$ + precision-weighted innovation residual jumps at $\tau_m$ + `SwiGLU` FFN) and a 6-substep autonomous Exponential-Euler ODE query rollout.
   - **Falsification Criterion**: Falsified if it fails to consistently outperform linear-oscillatory `CTLD-KalmanSSM` on contact/blackout regimes (`ArmPush3D`, `ArmGrasp3D`, `S7`, `F10b/c`), if `ablate_mode="no_decay"` fails to degrade `S3`/`S7`, or if it fails to beat `Sync-ZOH-Age-Extrap` on `ArmPush3D S7` and `180–400 ms` delay scan.

---

### 2.4 Agent D — Multi-Rate Hierarchical Networks ([`exp015/models/agent_d.py`](models/agent_d.py))

7. **`MRH-FastSlowCascade`** (`uses_geometric_prior=False`, `2M: 2,002,199`)
   - **Core Mechanism**: Aggregates high-rate `PROPRIO` + `WRIST` onto `R_fast = 32` relative ticks (`~19.4 ms`) and sparse/delayed `VISION` onto `R_slow = 8` relative ticks (`~85.7 ms`) using `float64` tie-averaged boundary readings + CT-RoPE decay attention, couples streams via 2–4 bidirectional causal cross-rate attention + multiplicative FiLM stages, and decodes via **retrospective latent lag displacement** $\Delta h_{\text{fast}} = h_{\text{fast}}(t_{\text{now}}) - h_{\text{fast}}(t_{\text{last\_vis}})$ conditioned on `dt_fast_minus_slow`.
   - **Falsification Criterion**: Falsified if it fails to beat `Ref-Sync-ZOH-Grid` by `>= +10 pp` on `S3/S5` and `Sync-ZOH-Age` on `{S1, S3, S5, S9}`, if `F04` (`no_age`, zeroing `Δh_fast` and `dt_fast_minus_slow`) causes `< 3 pp` drop under `180–400 ms` delay, or if `F09b` / `S2` rate inversion causes `> 20 pp` disproportionate collapse.

8. **`MRH-HarmonicClockwork`** (`uses_geometric_prior=False`, `2M: 2,001,073`)
   - **Core Mechanism**: Encodes each modality first at its native irregular timestamps via dedicated within-modality causal CT-RoPE self-attention, then projects **all 3 modalities** onto a modality-agnostic 3-band `1:2:4` Harmonic Clockwork Tick Cascade (`H1: 40` ticks @ `15 ms`, `H2: 20` ticks @ `30 ms`, `H3: 10` ticks @ `60 ms`) with top-down FiLM + bottom-up causal coupling, direct un-gridded native reflex skip paths, and pairwise lag `(dt_01, dt_02, dt_12)` readout.
   - **Falsification Criterion**: Falsified if it fails to beat `MRH-FastSlowCascade` on rate-inverted `S2` and `F09b` (`(8, 40, 100) Hz`) **and** fails to improve `ArmPush3D` / `ArmGrasp3D` (`s3_close -> s4_lift`) over `Sync-ZOH-Age` (or fails to exhibit steeper `2M -> 8M -> 32M` scaling in Phase 3).

---

### 2.5 Agent E — Persistent Asynchronous Event Memory ([`exp015/models/agent_e.py`](models/agent_e.py))

9. **`PAEM-PartSlot`** (`uses_geometric_prior=False`, `2M: 1,999,995`)
   - **Core Mechanism**: Tokenizes arrived events with continuous Age-FiLM modulation, writes in `float64`-reduced Perceiver cross-attention into $K = 24$ latent registers (`12` modality-dedicated multi-horizon decay slots `3 x 4` + `12` shared cross-modal slots) with null-column observation mass & staleness moments (`obs_mass`, `mean_age`, `age_spread`), refines across $L \in \{6, 6, 10\}$ `O(K^2)` SwiGLU self-attention blocks with a mid-stack raw-event refresh write, and decodes at $t_q$.
   - **Falsification Criterion**: Falsified if Reach `S0+S1` `sr_corrected` fails to beat `Ref-MW-CTAttn` by `>= +35 pp` (or `F05` `no_cross_modal` drops `< 25 pp`), if it fails to beat `Ref-Sync-ZOH-Grid` across `120–400 ms` vision delay & `S5`, if `F04` (`no_age`) shifts `S3` state NRMSE by `< 5%`, or if `F09a` / `S8` drops `>= 15 pp`.

10. **`PAEM-SoftStageCache`** (`uses_geometric_prior=False`, `2M: 2,001,814`)
    - **Core Mechanism**: Evolves $K = 16$ persistent registers (`9` modality-dedicated + `7` shared) across $S = 6$ Lipschitz-smooth Gaussian age stages ($\mu_s \in \{1.0, 0.8, \dots, 0.0\}$) via autonomous `O(K^2)` exponential-Euler inter-stage drift and observation-mass-gated erase/write transitions ($g_k^{(s)} = m_{\text{obs},k}^{(s)} \sigma(\cdot)$), followed by 5–9 `O(K^2)` SwiGLU refinement blocks and 4-substep exponential-Euler horizon readout.
    - **Falsification Criterion**: Falsified if it fails to outperform parallel `PAEM-PartSlot` on `S7_blackout_600ms` / `F10`, if `F04` (`no_age`) degrades `S7`/`F10` NRMSE by `< 10%`, or if `F10b` (`1.0 s` blackout > `0.60 s` queue window) exhibits the identical post-`1.20 s` state-NRMSE jump (`>= 0.85`) as stateless `Sync-ZOH-Age` (confirming `falsifier-h`'s pre-window queue-eviction analysis).

---

### 2.6 Agent F — Strong Synchronous Challengers & Baseline Controls ([`exp015/models/agent_f.py`](models/agent_f.py))

11. **`Sync-ZOH-Age-Extrap`** (*Novel Challenger #1*, `uses_geometric_prior=False`, `2M: 2,001,149`)
    - **Core Mechanism**: `float64` relative-clock `CausalSyncResampler` ($G = 30$ ticks over `0.60 s`, dual capture+arrival causality, symmetric tie averaging, 4D multi-scale age $\phi(\Delta\tau_{g,m})$, damped 2-packet finite-difference velocity $\hat{v}_{g,m}$, and clamped `0.25 s` linear extrapolation $\hat{y}^{\text{ext}}_{g,m}$) $\to$ per-modality Pre-LN GLU age-gating stem $\to$ 4–6 layer causal relative-time CT-RoPE synchronous Transformer $\to$ $t_{\text{now}}$-anchored horizon cross-attention readout.
    - **Falsification Criterion**: $H_0^{\text{sync}}$ is falsified if a non-geometric native async candidate beats **both** `Sync-ZOH-Age-Extrap` and `Sync-TimeAware-GRU` on `3/3` seeds across `S1–S9` (`>= +3.0 pp` mean SR without `S0` Reach loss, or `>= 10%` relative NRMSE gain on `{S1, S5, S6, S8}` / `{F09, F10}`); mechanism falsified if it fails to beat `Ref-Sync-ZOH-Grid` by `>= +10.0 pp` on `S3/S9` or `< 5%` NRMSE drop under `F04` (`no_age`).

12. **`Sync-TimeAware-GRU`** (*Novel Challenger #2*, `uses_geometric_prior=False`, `2M: 2,000,773`)
    - **Core Mechanism**: Feeds identical `float64` `CausalSyncResampler` features + binary fresh-packet innovation flags $\mathbb{1}_{\text{fresh},g,m}$ and grid step embeddings $\psi(\Delta\delta_g)$ into 4–6 Pre-LN residual `GRU + FFN` blocks over canonical positive synchronous increments $\Delta\delta_g = 20\text{ ms} > 0$, avoiding event-stream `dt = 0` saturation and OOO inversions, with anchored horizon cross-attention readout.
    - **Falsification Criterion**: Same $H_0^{\text{sync}}$ competitive hurdle as #11, plus falsified on sequence necessity whenever `0.25M` `Sync-LatestAge-MLP` comes within `< 3.0 pp` SR (`< 5%` relative NRMSE) across `3/3` seeds.

13. **`Sync-ZOH-Age`** (*Controlled Synchronous Baseline*, `is_baseline_challenger=True`, `2M: 2,007,537`)
    - **Core Mechanism**: Precision-fixed `float64` synchronous `30`-tick ZOH resampler + explicit 4D observation age $\phi(\Delta\tau_{g,m})$ + `has_m` (zero velocity/extrapolation features) + 4–6 layer causal CT-RoPE synchronous Transformer. Isolates pure staleness awareness from velocity extrapolation (`Sync-ZOH-Age-Extrap`) and from native async architectures (`Agents A–E`).

14. **`Sync-LatestAge-MLP`** (*Low-Parameter Memoryless Control*, `is_baseline_challenger=True`, `low_param_reference=True`, `2M preset: 250,253`)
    - **Core Mechanism**: Single-tick ($G = 1$ at $\tau_0 = t_{\text{now}}$) `float64` causal resampler (`[y^(1), y_ext, v_hat, phi(dt_age), has_m, has_prev]`) fed into a 3-block Pre-LN Residual SiLU MLP (`~0.25M` at `2M`, `~0.99M` at `8M`, `~3.95M` at `32M`). Establishes the exact Markovian memoryless performance floor across all tasks and perturbations.

---

### 2.7 Wrapped Exp013 Reference Baselines ([`exp015/models/registry.py`](models/registry.py))

15. **`Ref-MW-CTAttn`** (`is_reference_baseline=True`, `2M: 2,024,331`)
    - Wraps `exp011_mve.models.AsyncTransformerModel(..., time_mode="mw_ctrope")` (`4`-layer cross-source measure-weighted CT-RoPE Transformer + `QueryCrossAttnDecoder`) inside `ReferenceModelWrapper` enforcing `float64` `t_arrival <= t_now` & `t_capture <= t_now` filtering, `t_now`-relative clock shift invariance, `N = 0` exact zero fallback, row compaction for `B=1` vs `B=5` padding invariance, and `ablate_mode` hooks (`no_timestamps`, `no_modality_id`, `no_cross_modal`).

16. **`Ref-LMW-Mamba`** (`is_reference_baseline=True`, `2M: 2,004,937`)
    - Wraps `exp012.models.LMWMambaModel` (`2` Local Measure-Weighted CT-RoPE Anchor Cross-Attention blocks onto `36` uniform anchors + `2` chunked analytic-adjoint `Mamba-Dt` layers + 8-substep `AutonomousSelectiveRolloutHead`) inside `ReferenceModelWrapper` with identical `float64` causal and `ablate_mode` guarantees.

17. **`Ref-Sync-ZOH-Grid`** (`is_reference_baseline=True`, `2M: 2,012,165`)
    - Wraps `exp013.models.SyncZOHResampleModel` (`30`-step uniform ZOH grid + `4`-layer Pre-LN Transformer + query cross-attention) upgraded with `_resample_zoh_float64_safe` (eliminating `exp013/models.py:109` `float32 + 1e4` `0.98 ms` ULP precision loss via `float64` tie-averaging while preserving pure staleness-blind ZOH semantics as the exact Exp013 synchronous control reference).
