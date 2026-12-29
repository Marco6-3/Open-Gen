# Exp015 Swarm Ownership & Architecture Research Roster

All swarm workers operate on branch `research/exp015-a100-architecture-swarm` under strict file isolation (no two workers edit the same file; historical directories `open_gen/`, `experiments/`, `exp008/`..`exp014/`, and root `NEXT.md` are read-only; Colab A100 execution belongs exclusively to `@coordinator` via `exp015/runner.py`).

---

## Roster & File Ownership Matrix

| Swarm Role | Research Focus | Owned Files | Novel Candidate Cap |
| :--- | :--- | :--- | :---: |
| **`coordinator`** | Swarm orchestration, Colab A100 GPU execution, Drive sync, final synthesis | Colab runtime & final synthesis | — |
| **`harness`** | Phase 0 shared contracts, disjoint manifests, dual/funnel scorers, `Exp015SensorQueue`, dynamic registry, centralized A100 runner | `exp015/__init__.py`, `exp015/CHARTER_EXP015.md`, `exp015/SWARM_TASKS.md`, `exp015/EXPERIMENT_MATRIX.md`, `exp015/contracts.py`, `exp015/env_and_scorers.py`, `exp015/models/__init__.py`, `exp015/models/registry.py`, `exp015/configs/phase{1,2,3}_*.json`, `exp015/runner.py`, `exp015/tests/test_harness_phase0.py` | `3` wrapped Exp013 references |
| **`agent-a`** | **Temporal Anchor Fusion**: query-time per-modality aggregation, multi-scale local time attention, explicit cross-modal joint representations at `t_query` | `exp015/proposals/agent_a_proposal.md`, `exp015/models/agent_a.py`, `exp015/tests/test_agent_a.py` | $\le 2$ |
| **`agent-b`** | **Object-Centric Geometric Representation**: relative spatial displacements, age-compensated velocity extrapolation, entity tokens (`uses_geometric_prior` tagged + `no_geo_prior` switch) | `exp015/proposals/agent_b_proposal.md`, `exp015/models/agent_b.py`, `exp015/tests/test_agent_b.py` | $\le 2$ |
| **`agent-c`** | **Continuous-Time Latent Dynamics**: capture-time causal sorting/re-filtering, simultaneous-event (`dt=0`) symmetric Kalman/precision fusion, continuous decay dynamics | `exp015/proposals/agent_c_proposal.md`, `exp015/models/agent_c.py`, `exp015/tests/test_agent_c.py` | $\le 2$ |
| **`agent-d`** | **Multi-Rate Hierarchical Networks**: native-timescale fast/slow modality streams, bidirectional cross-rate interaction, explicit inter-stream lag conditioning | `exp015/proposals/agent_d_proposal.md`, `exp015/models/agent_d.py`, `exp015/tests/test_agent_d.py` | $\le 2$ |
| **`agent-e`** | **Persistent Asynchronous Event Memory**: fixed-capacity `K`-slot latent state registers, age-conditioned event read/write, iterative `O(K^2)` multimodal self-attention | `exp015/proposals/agent_e_proposal.md`, `exp015/models/agent_e.py`, `exp015/tests/test_agent_e.py` | $\le 2$ |
| **`agent-f`** | **Strong Synchronous Challengers**: `float64` causal ZOH + explicit observation age + finite-difference velocity extrapolation (`Sync-ZOH-Age`, `Sync-LatestAge-MLP` controls + $\le 2$ primary ~2M challengers) | `exp015/proposals/agent_f_proposal.md`, `exp015/models/agent_f.py`, `exp015/tests/test_agent_f.py` | $\le 2$ (+ baseline controls) |
| **`auditor-g`** | **Independent Experimental Auditor**: strictly independent pre-training credibility audit, parameter/causality/leakage test suite, ongoing GPU log audit | `exp015/tests/test_credibility_audit.py`, `exp015/AUDIT_REPORT.md` | `0` (strictly independent) |
| **`falsifier-h`** | **Mechanistic Analysis & Falsification**: 10 Phase 4 counterfactual & extreme-stress interventions, competing-hypothesis failure analysis | `exp015/falsification.py`, `exp015/tests/test_falsification.py`, `exp015/FAILURE_ANALYSIS.md` | `0` (adversarial falsifier) |

---

## Shared Model Discovery Interface

Every `exp015/models/agent_{a..f}.py` module is auto-discovered by `exp015.models.registry.discover_registry()` and exports:
1. `CANDIDATE_SPECS: dict[str, dict[str, Any]]` declaring `"agent"`, `"family"`, `"uses_geometric_prior"` (`bool`), `"low_param_reference"` (`bool`), and `"ablation_switches"`.
2. `build_candidate(name, d_in=30, d_out=29, source_slices=((0,14),(14,23),(23,30)), window_s=0.60, scale="2M") -> nn.Module` supporting `scale in ("2M", "8M", "32M")`.
3. `forward(self, times, vals, source_ids, weights, valid_mask, q_times, return_attn=False, arrival_times=None) -> (pred [B, Q, d_out], latent [B, Q, D], aux_dict)` validated by `exp015.contracts.validate_candidate_contract`.
