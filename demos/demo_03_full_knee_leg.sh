#!/usr/bin/env bash
set -euo pipefail
# Demo 03: Full right leg around the knee (575 mm: ankle -> knee joint -> mid-thigh)
# 4 bones (tibia, fibula, femur, patella) + 19 separate muscles + connective tissue + fat + 1.5 mm skin + strip.
python run_stage2.py \
  --config config/stage2_full_knee_params.yaml \
  --out-dir outputs/demo_03_full_knee \
  --skip-convergence
