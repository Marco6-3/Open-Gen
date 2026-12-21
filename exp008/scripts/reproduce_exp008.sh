#!/usr/bin/env bash
set -euo pipefail

# One-command reproduction entrypoint for Open-Gen Exp008 (CPU/physics/tests).
# NOTE: GPU steps require a pre-verified official colab8 wrapper (never bundled).
PY="${PYTHON:-/home/antigravity/.venv/bin/python}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

"$PY" -m pytest -q
"$PY" -B -X utf8 scripts/check_evidence.py --gate
"$PY" -m exp008.mjcf_assets
"$PY" -m pytest -q exp008/tests
"$PY" -m exp008.robomimic_bridge --steps 120 --scale tiny
"$PY" -m exp008.resume_checkpoint --device cpu --scale medium
"$PY" -m exp008.cloud_s2.s2_eval --n-per-cell 8
echo "Exp008 CPU suite reproduction complete."
