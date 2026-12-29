#!/usr/bin/env bash
set -euo pipefail

# One-command environment setup for the Right-Leg FEA Starter Model
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo "Creating virtual environment in ${VENV_DIR} using ${PYTHON_BIN}..."
"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "Setup complete! Activate with:"
echo "  source ${VENV_DIR}/bin/activate"
echo ""
echo "Quick test run (Stage 1 simple model):"
echo "  python run_stage1.py --out-dir outputs/test_stage1 --skip-convergence"
echo ""
echo "Full leg around knee (Stage 2 BodyParts3D):"
echo "  python run_stage2.py --config config/stage2_full_knee_params.yaml --out-dir outputs/stage2_full_knee --skip-convergence"
