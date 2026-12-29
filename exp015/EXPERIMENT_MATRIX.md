# Exp015 Experimental Matrix, Single-Variable Perturbations, and Colab A100 Execution Plan

---

## 1. Unified Disjoint Initial-State Split Manifest (`get_initial_state_seeds`)

| Split Name | Role | Allowed in Phase 1 Selection? | Episode Seed Formula (`tid in {1,2,3}`) |
| :--- | :--- | :---: | :--- |
| `train` | Expert `T3a` paired multi-rate demonstration collection (`dart_noise_std=0.14`) | Training only | `tid * 10_000_000 + 1_000_000 + ep * 37` |
| `val_select` | Checkpoint validation MSE **AND** Phase 1 closed-loop candidate selection | **YES (Exclusive)** | `tid * 10_000_000 + 2_000_000 + ep * 41` |
| `test_sealed` | Sealed final closed-loop confirmation (Phase 2, Phase 3, Phase 4) | **FORBIDDEN (`PermissionError` lock)** | `tid * 10_000_000 + 3_000_000 + ep * 43` |
| `legacy_exp013_eval` | Historical backward-compatibility verification (`offset + 90000 + ep * 29`) | No | `legacy_offset[task] + 90_000 + ep * 29` |

---

## 2. Single-Variable Causal Sensor Perturbation Suite (`Exp015SensorQueue`)

Unlike Exp013's confounded `C4`, every perturbation `S1`–`S8` modifies **exactly one causal factor** against its paired control:

| Condition ID | Rates `(Proprio, Vision, Wrist)` Hz | Clock | Mean Delay `(P, V, W)` ms | Delay Std `(P, V, W)` ms | Stream Order | Blackout / Burst | Isolated Causal Variable |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `S0_nominal` | `(50, 20, 50)` | Periodic jitter | `(10, 10, 10)` | `(0, 0, 0)` | Arrival (=Capture) | None | Nominal ID reference |
| `S1_freq_vision_5hz` | **`(100, 5, 100)`** | Periodic jitter | `(10, 10, 10)` | `(0, 0, 0)` | Arrival | None | Pure `20:1` sparse vision frequency |
| `S2_freq_inverted` | **`(15, 30, 80)`** | Periodic jitter | `(10, 10, 10)` | `(0, 0, 0)` | Arrival | None | Pure inverted slow-proprio / fast-vision-wrist |
| `S3_fixed_delay_180ms` | `(50, 20, 50)` | Periodic jitter | **`(10, 180, 10)`** | `(0, 0, 0)` | Capture-sorted | None | Pure deterministic `180ms` vision staleness |
| `S4_delay_jitter_sorted` | `(50, 20, 50)` | Periodic jitter | `(10, 180, 10)` | **`(3, 90, 4)`** | Capture-sorted | None | Pure stochastic delay jitter (vs `S3`) |
| `S5_pure_ooo_arrival` | `(50, 20, 50)` | Periodic jitter | `(10, 180, 10)` | `(3, 90, 4)` | **Arrival** | None | Pure out-of-order arrival permutation (exact same visible events as `S4`) |
| `S6_poisson_clock` | `(50, 20, 50)` | **Poisson** | `(10, 10, 10)` | `(0, 0, 0)` | Arrival | None | Pure aperiodic Poisson sampling clock |
| `S7_blackout_600ms` | `(50, 20, 50)` | Periodic jitter | `(10, 10, 10)` | `(0, 0, 0)` | Arrival | **`[0.80, 1.40]s` P+V** | Pure `600ms` mid-episode dual blackout |
| `S8_dup_burst_4x` | `(50, 20, 50)` | Periodic jitter | `(10, 10, 10)` | `(0, 0, 0)` | Arrival | **`4x` zero-info burst** | Pure redundant token density burst |
| `S9_combined` | `(80, 8, 80)` | Poisson | `(10, 180, 12)` | `(3, 70, 4)` | Arrival | None | Combined multi-factor stress (legacy `C4` bridge) |
| `VDelay_010ms`..`400ms` | `(50, 20, 50)` | Periodic jitter | `(10, D, 10)` | `(0, 0, 0)` | Capture-sorted | None | 8-point vision fixed-delay curve (`10, 20, 40, 80, 120, 180, 250, 400 ms`) |

---

## 3. Centralized Colab A100 Phase Execution Matrix

All runs execute single-process with `bfloat16` GEMM autocast, strict `float32/float64` timestamps, `<= 4 min` (`240s`) rotating atomic resumable checkpoints, and immediate Google Drive sync (`--drive-dir /content/drive/MyDrive/OpenGen-Research/Exp015_A100_Swarm`). Compute units are tracked in `ledger_exp015.jsonl` at the `~13.08 CU/hour` Colab A100 reference estimate.

| Phase | CLI Command | Models | Tasks & Seeds | Eval Split & Suite | Est. A100 Wall Time / Est. CU |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Phase 0 Env** | `python -m exp015.runner --phase phase0_env --drive-dir ...` | All registered (`<=12` novel + refs) | Contract + `bf16` + split audit | Synthetic contract check | `~1 min` (`~0.2 CU`) |
| **Phase 0 Smoke** | `python -m exp015.runner --phase phase0_smoke --drive-dir ...` | Subset / all registered (`2M`) | `reach`, `s101` (`2` epochs) | `val_select` (`S0, S5`) | `~4 min` (`~0.9 CU`) |
| **Phase 1 Screen** | `python -m exp015.runner --phase phase1_screen --drive-dir ...` | All registered (`2M`) | `reach, push` × `s101` (`45` epochs) | **`val_select` ONLY** (`S0,S1,S2,S3,S5,S7`) $\to$ selects Top-3 novel | `~35–50 min` (`~8–11 CU`) |
| **Phase 2 Confirm** | `python -m exp015.runner --phase phase2_confirm --drive-dir ...` | Top-3 novel + top sync challenger + 3 refs (`2M`) | `reach, push, grasp` × `s101,202,303` (`60` epochs) | **`test_sealed`** (`S0..S9` + `10..400ms` delay scan) | `~90–120 min` (`~20–26 CU`) |
| **Phase 3 Scale** | `python -m exp015.runner --phase phase3_scale --drive-dir ...` | #1 async vs #1 sync challenger | `2M, 8M, 32M` + data sweep `110/220/440` × `s101,202` | **`test_sealed`** (`S0,S1,S3,S5,S7,S9`) | `~60–85 min` (`~13–19 CU`) |
| **Phase 4 Falsify** | `python -m exp015.runner --phase phase4_falsify --drive-dir ...` | Confirmed Phase 2/3 checkpoints | 10 counterfactual & extreme stress probes | Offline + **`test_sealed`** rollouts | `~25–35 min` (`~5–8 CU`) |
