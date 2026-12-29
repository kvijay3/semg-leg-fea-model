#!/usr/bin/env bash
set -euo pipefail
# Demo 02: Reposition electrode strip over tibialis anterior, swap to rectangular pads, thicken fat to 10 mm
python run_stage2.py \
  --config config/stage2_params.yaml \
  --z-m 0.165 \
  --theta-deg -35 \
  --shape rectangular \
  --width-m 0.010 \
  --length-m 0.018 \
  --pitch-m 0.024 \
  --fat-m 0.010 \
  --out-dir outputs/demo_02_ta_rect_thick_fat \
  --skip-convergence
