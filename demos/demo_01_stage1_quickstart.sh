#!/usr/bin/env bash
set -euo pipefail
# Demo 01: Stage 1 simple elliptical parametric right lower leg
# Builds geometry, STEP/STL exports, conformal tet mesh, QA, 100 Hz solve, and 4-level convergence.
python run_stage1.py --out-dir outputs/demo_01_stage1
