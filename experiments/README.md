# OpenGen-Lab: December 2026 simulation baseline

> **继续研究请先读 [NEXT.md](../NEXT.md)**。本页记录 exp_001–006。下方全量复现脚本会重写历史实验目录。

This snapshot records exp_001–exp_006 from a CPU-only 2D synthetic kinematics and quasi-static contact simulator, built on a third-party Open-Gen implementation. It is not a replication of Generalist AI's GEN models or of a real-robot result. Positive and negative outcomes are retained.

- [Original research mission](GEN-Research-Mission.md)
- [Experiment handover and reproduction notes](MASTER_HANDOVER.md)
- [AGY evidence audit](EVIDENCE_AUDIT_BRIEF.md)
- [Astra Max: Architecture and novelty review](ASTRA-ARCHITECTURE-REVIEW.zh.md)
- [Astra Max: Experimental evidence review](ASTRA-EVIDENCE-REVIEW.zh.md)
- [Reproduction script](../scripts/reproduce_all.sh)

Run the reproduction script from a clean working copy when you intend to regenerate results. It includes CPU training and historical evaluation, not just a quick test. The uploaded snapshot includes code, tests, manifests, and result records; generated input datasets (including raw sealed examples), training checkpoints, and shell logs are intentionally omitted. The existing seeded generator can reconstruct the historical split. Use a fresh independently sequestered split for any new confirmation. The public notes use relative paths instead of cloud-local paths.

Base: `394e12e72f35d1ea8fa6bed4f92cd9a3e38062dd`. Original input archive SHA-256: `4bc8d91090c233c77aee636d5c5d499661a606135352810b4a996184f587a38c`.
