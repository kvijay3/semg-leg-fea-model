#!/usr/bin/env python3
"""Demo 05: Inspect any completed Stage 1 or Stage 2 run directory (mesh tags, volumes, solve stats)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python demos/demo_05_inspect_results.py <outputs/run_dir>")
        print("Example: python demos/demo_05_inspect_results.py outputs/demo_03_full_knee")
        sys.exit(1)

    run_dir = Path(sys.argv[1])
    man_path = run_dir / "mesh" / "mesh_manifest.json"
    sol_path = run_dir / "solve" / "example_solve_results.json"

    man = json.loads(man_path.read_text())
    print(f"=== Mesh Summary: {run_dir} ===")
    print(f"  Nodes: {man['n_nodes']:,} | Tets: {man['n_tets']:,}")
    print(f"  Inverted tets: {man['quality_summary']['n_inverted_tets']}")
    print(f"  Non-manifold faces: {man['conformal_interfaces']['n_non_manifold_faces']}")
    print(f"  Mean quality (mean-ratio): {man['quality_summary']['mean_mean_ratio']:.3f}")

    print("\n=== Regions (sorted by physical tag) ===")
    print(f"  {'Tag':>4} | {'Region':<28} | {'Tets':>8} | {'Vol (cm³)':>10}")
    print("  " + "-" * 60)
    for name, info in sorted(man["per_region"].items(), key=lambda kv: kv[1]["physical_tag"]):
        vol_cm3 = info.get("volume_mesh_cm3", info.get("volume_m3", 0.0) * 1e6)
        print(f"  {info['physical_tag']:>4} | {name:<28} | {info['n_tets']:>8,} | {vol_cm3:>10.2f}")

    if sol_path.exists():
        sol = json.loads(sol_path.read_text())
        print("\n=== Bipolar Solve Summary ===")
        print(f"  Freq: {sol['frequency_hz']} Hz | Skin: {sol['active_skin_model']} (σ={sol['active_skin_sigma_S_per_m']:.4g} S/m)")
        print(f"  Muscle: {sol['active_muscle_model']} | Pair: {sol['source_electrode']} -> {sol['sink_electrode']} @ {sol['injected_current_A']*1e3:.2f} mA")
        print(f"  Resistance: {sol['bipolar_resistance_ohm']:.1f} Ω (ΔV = {sol['delta_V']:.2f} V)")
        print(f"  Power balance rel. error: {sol['power_balance_rel_error']:.2e}")
        print(f"  Muscle ROI mean |J|: {sol['muscle_roi_mean_J_A_per_m2']:.3f} A/m² | Max muscle |J|: {sol['muscle_max_J_A_per_m2']:.3f} A/m²")

    # Optional VTU check for muscle_fibre vector normalization
    vtu_candidates = list((run_dir / "mesh").glob("*.vtu"))
    if vtu_candidates:
        try:
            import meshio
            m = meshio.read(str(vtu_candidates[0]))
            if "muscle_fibre" in m.cell_data:
                f = m.cell_data["muscle_fibre"][0]
                norms = np.linalg.norm(f, axis=1)
                nz = norms[norms > 0.1]
                print(f"\n=== Fibre Vectors ({vtu_candidates[0].name}) ===")
                print(f"  Assigned elements: {len(nz):,} | Mean norm: {nz.mean():.4f} | Min/Max: {nz.min():.4f}/{nz.max():.4f}")
        except Exception as exc:
            print(f"\n  (Skipped VTU vector check: {exc})")

    print("\n=== Ready-to-Use Solver Snippets ===")
    msh_v41 = next((run_dir / "mesh").glob("*v41.msh"), None)
    msh_v22 = next((run_dir / "mesh").glob("*v22.msh"), None)
    if msh_v41:
        print(f"  FEniCSx: domain, cell_tags, facet_tags = gmshio.read_from_msh('{msh_v41}', MPI.COMM_WORLD, gdim=3)")
    if msh_v22:
        print(f"  Elmer:   ElmerGrid 14 2 {msh_v22} -out elmer_mesh")


if __name__ == "__main__":
    main()
