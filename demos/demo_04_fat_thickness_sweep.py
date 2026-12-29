#!/usr/bin/env python3
"""Demo 04: Automated subcutaneous fat thickness sweep (thin vs medium vs thick leg).

Runs the Stage 2 anatomical lower-leg model at 2.5 mm, 6.0 mm, and 12.0 mm fat thickness
and prints a clean comparison of pair resistance and subsurface muscle current density.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_BASE = ROOT / "outputs" / "demo_04_fat_sweep"
FAT_THICKNESSES_MM = [2.5, 6.0, 12.0]


def main() -> None:
    rows = []
    for fat_mm in FAT_THICKNESSES_MM:
        out_dir = OUT_BASE / f"fat_{fat_mm:.1f}mm"
        cmd = [
            sys.executable,
            str(ROOT / "run_stage2.py"),
            "--config", str(ROOT / "config" / "stage2_params.yaml"),
            "--fat-m", f"{fat_mm * 1e-3:.4f}",
            "--res-scale", "0.80",
            "--out-dir", str(out_dir),
            "--skip-convergence",
        ]
        print(f"\n=== Running fat thickness = {fat_mm:.1f} mm -> {out_dir} ===")
        subprocess.run(cmd, cwd=ROOT, check=True)
        res = json.loads((out_dir / "solve" / "example_solve_results.json").read_text())
        rows.append((
            fat_mm,
            res["bipolar_resistance_ohm"],
            res["muscle_roi_mean_J_A_per_m2"],
            res["muscle_max_J_A_per_m2"],
            res["power_balance_rel_error"],
        ))

    print("\n=== Fat Thickness Sweep Summary (100 Hz, 1.0 mA, pads 2 <-> 3) ===")
    print(f"{'Fat (mm)':>10} | {'R (ohm)':>10} | {'Muscle ROI |J|':>15} | {'Peak Muscle |J|':>16} | {'Power Err':>10}")
    print("-" * 74)
    for fat_mm, r_ohm, j_roi, j_max, p_err in rows:
        print(f"{fat_mm:10.1f} | {r_ohm:10.1f} | {j_roi:12.3f} A/m² | {j_max:13.3f} A/m² | {p_err:10.2e}")


if __name__ == "__main__":
    main()
