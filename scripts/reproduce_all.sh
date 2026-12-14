#!/usr/bin/env bash
# End-to-end deterministic reproduction script for OpenGen-Lab (Mission Tasks 01--05).
# Runs automated anti-leakage & invariant unit tests, followed by Experiments 001--006.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}"

echo "=== [0/6] Upstream Open-Gen self-check & Pytest invariant suite ==="
python3 -m open_gen.gen_model
pytest -q

echo "=== [1/6] Experiment 001: Task 01 8-Cell Anti-Shortcut Benchmark & Validator ==="
python3 -u -m opengen_lab.task01 --out-dir experiments/exp_001_task01_optic_grid --seed 20261213 --blocks-per-pair 4

echo "=== [2/6] Experiment 002: Task 01 Neural Baselines vs Open-Gen (5 seeds) ==="
python3 -u -m opengen_lab.task01_neural --out-dir experiments/exp_002_task01_neural_vs_opengen

echo "=== [3/6] Experiment 003: Task 02 Unseen Trajectories, Stroke Order & Pick-Place ==="
python3 -u -m opengen_lab.task02_trajectories --out-dir experiments/exp_003_task02_unseen_trajectories --train-seeds 201
python3 -u -m opengen_lab.task02_trajectories --out-dir experiments/exp_003_task02_unseen_trajectories --train-seeds 202
python3 -u -m opengen_lab.task02_trajectories --out-dir experiments/exp_003_task02_unseen_trajectories --resume

echo "=== [4/6] Experiment 004: Task 03 Training Experiences A/B/C/D, Diversity & Scale ==="
python3 -u -m opengen_lab.task03_experiences --out-dir experiments/exp_004_task03_training_experiences --stage abcd_ab
python3 -u -m opengen_lab.task03_experiences --out-dir experiments/exp_004_task03_training_experiences --stage abcd_cd
python3 -u -m opengen_lab.task03_experiences --out-dir experiments/exp_004_task03_training_experiences --stage diversity
python3 -u -m opengen_lab.task03_experiences --out-dir experiments/exp_004_task03_training_experiences --stage scale_ts
python3 -u -m opengen_lab.task03_experiences --out-dir experiments/exp_004_task03_training_experiences --stage scale_large
python3 -u -m opengen_lab.task03_experiences --out-dir experiments/exp_004_task03_training_experiences --stage scale_gru

echo "=== [5/6] Experiment 005: Task 04 Contact Force Transfer & 100Hz Reflex Compliance ==="
python3 -u -m opengen_lab.task04_contact --out-dir experiments/exp_005_task04_contact_force --stage ablation_demo_only
python3 -u -m opengen_lab.task04_contact --out-dir experiments/exp_005_task04_contact_force --stage ablation_no_online
python3 -u -m opengen_lab.task04_contact --out-dir experiments/exp_005_task04_contact_force --stage full

echo "=== [6/6] Experiment 006: Task 05 Unified Frozen Open-Gen, Blind Task & Stress Tests ==="
python3 -u -m opengen_lab.task05_unified --out-dir experiments/exp_006_task05_unified_opengen --stage train_unified_p1
python3 -u -m opengen_lab.task05_unified --out-dir experiments/exp_006_task05_unified_opengen --stage train_unified_p2
python3 -u -m opengen_lab.task05_unified --out-dir experiments/exp_006_task05_unified_opengen --stage train_baselines
python3 -u -m opengen_lab.task05_unified --out-dir experiments/exp_006_task05_unified_opengen --stage eval

echo "=== All OpenGen-Lab benchmarks and experiments completed successfully! ==="
