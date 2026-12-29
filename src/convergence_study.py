"""Mesh convergence study on one bipolar electrode pair for Stage 1 lower leg."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.mesh_stage1 import generate_stage1_mesh
from src.solve_example import run_example_solve


def run_convergence_study(
    cfg: dict[str, Any],
    materials_cfg: dict[str, Any],
    qa_dir: str | Path,
    scales: list[float] | None = None,
) -> dict[str, Any]:
    """Sweep global mesh size multiplier and record resistance, muscle ROI |J|, and max |J|."""
    qa_dir = Path(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    scales = scales or [1.55, 1.20, 0.95, 0.78]

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="leg_conv_") as tmp_root:
        for s in scales:
            sub = Path(tmp_root) / f"s_{s:.2f}"
            mres = generate_stage1_mesh(cfg, sub, size_scale=s, export_cad=False, verbose=False)
            sres = run_example_solve(mres, cfg, materials_cfg, sub / "solve", make_plots=False)
            man = mres["manifest"]
            skin_tets = int(np.sum(mres["cell_regions"] == man["volume_physical_tags"]["skin"]))
            records.append(
                {
                    "size_scale": float(s),
                    "n_nodes": int(man["n_nodes"]),
                    "n_tets": int(man["n_tets"]),
                    "skin_tets": skin_tets,
                    "bipolar_resistance_ohm": float(sres["bipolar_resistance_ohm"]),
                    "delta_V": float(sres["delta_V"]),
                    "muscle_roi_mean_J_A_per_m2": float(sres["muscle_roi_mean_J_A_per_m2"]),
                    "muscle_max_J_A_per_m2": float(sres["muscle_max_J_A_per_m2"]),
                    "power_balance_rel_error": float(sres["power_balance_rel_error"]),
                    "min_sicn": float(man["gmsh_quality_summary"]["min_sicn"]),
                    "mean_sicn": float(man["gmsh_quality_summary"]["mean_sicn"]),
                }
            )

    # Sort coarse -> fine by n_tets
    records.sort(key=lambda r: r["n_tets"])
    ref_r = records[-1]["bipolar_resistance_ohm"]
    ref_jroi = records[-1]["muscle_roi_mean_J_A_per_m2"]
    for r in records:
        r["rel_diff_R_vs_finest_pct"] = float(100.0 * (r["bipolar_resistance_ohm"] - ref_r) / ref_r)
        r["rel_diff_Jroi_vs_finest_pct"] = float(
            100.0 * (r["muscle_roi_mean_J_A_per_m2"] - ref_jroi) / max(ref_jroi, 1e-12)
        )

    # Estimate relative change between last two meshes
    last_two_R_change_pct = abs(records[-1]["bipolar_resistance_ohm"] - records[-2]["bipolar_resistance_ohm"]) / ref_r * 100.0
    last_two_J_change_pct = abs(records[-1]["muscle_roi_mean_J_A_per_m2"] - records[-2]["muscle_roi_mean_J_A_per_m2"]) / max(ref_jroi, 1e-12) * 100.0

    report = {
        "levels": records,
        "finest_step_change_R_pct": float(last_two_R_change_pct),
        "finest_step_change_muscle_Jroi_pct": float(last_two_J_change_pct),
        "converged_under_5pct": bool(last_two_R_change_pct < 5.0 and last_two_J_change_pct < 5.0),
        "metric_notes": {
            "bipolar_resistance_ohm": "Global electrode-pair impedance delta_V / I_inj (insensitive to local corner singularity).",
            "muscle_roi_mean_J_A_per_m2": "Volume-averaged |J| in a 6 mm sphere centered 5 mm into muscle below the pair midpoint.",
            "muscle_max_J_A_per_m2": "Peak element |J| in muscle (more sensitive to local edge refinement under electrodes).",
        },
    }

    with open(qa_dir / "convergence_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    _plot_convergence(records, qa_dir / "qa_convergence.png")
    return report


def _plot_convergence(records: list[dict[str, Any]], out_png: Path) -> None:
    dofs = [r["n_nodes"] for r in records]
    R = [r["bipolar_resistance_ohm"] for r in records]
    Jroi = [r["muscle_roi_mean_J_A_per_m2"] for r in records]
    Jmax = [r["muscle_max_J_A_per_m2"] for r in records]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)
    axes[0].plot(dofs, R, "o-", lw=2, color="#1f77b4")
    axes[0].set_title("Pair Resistance R (Ω)")
    axes[0].set_xlabel("Nodes (DOFs)")
    axes[0].set_ylabel("Resistance (Ω)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(dofs, Jroi, "s-", lw=2, color="#2ca02c")
    axes[1].set_title("Muscle ROI Mean |J| (5 mm deep)")
    axes[1].set_xlabel("Nodes (DOFs)")
    axes[1].set_ylabel("Mean |J| (A/m²)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(dofs, Jmax, "^-", lw=2, color="#d62728")
    axes[2].set_title("Peak Muscle |J| (A/m²)")
    axes[2].set_xlabel("Nodes (DOFs)")
    axes[2].set_ylabel("Max |J| (A/m²)")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Stage 1 Mesh Convergence Study (Bipolar Electrode Pair)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
