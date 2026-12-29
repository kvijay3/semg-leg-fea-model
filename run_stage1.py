#!/usr/bin/env python3
"""Single-command reproducible pipeline for Stage 1 lower-leg FEA model.

Examples:
  # Default Stage 1 build + QA + example solve + convergence study
  python run_stage1.py

  # Move electrode strip to anterior tibialis anterior & swap to rectangular electrodes
  python run_stage1.py --z-m 0.175 --theta-deg -35 --shape rectangular --width-m 0.010 --length-m 0.018

  # Quick thin/thick subcutaneous fat comparison
  python run_stage1.py --fat-m 0.003 --out-dir outputs/stage1_thin_fat --skip-convergence
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config_loader import export_materials_table_csv, load_yaml
from src.convergence_study import run_convergence_study
from src.mesh_stage1 import generate_stage1_mesh
from src.plots_qa import plot_mesh_cross_sections, plot_mesh_quality
from src.qa_checks import run_qa_checks
from src.solve_example import run_example_solve


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build, mesh, QA, and solve Stage 1 lower-leg FEA model.")
    p.add_argument("--config", default=str(ROOT / "config" / "stage1_params.yaml"))
    p.add_argument("--materials", default=str(ROOT / "config" / "materials.yaml"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "stage1"))

    # Quick CLI overrides for zero-manual-edit strip repositioning / swapping
    p.add_argument("--z-m", type=float, default=None, help="Override strip z_offset_m from distal_cut_ankle_ref")
    p.add_argument("--theta-deg", type=float, default=None, help="Override strip theta_offset_deg from anterior_tibial_crest")
    p.add_argument("--orient-deg", type=float, default=None, help="Override strip_orientation_deg (0=axial, 90=circumferential)")
    p.add_argument("--shape", type=str, default=None, choices=["circular", "rectangular", "rounded_rect", "oval"])
    p.add_argument("--count", type=int, default=None, help="Override electrode count")
    p.add_argument("--pitch-m", type=float, default=None, help="Override electrode pitch (m)")
    p.add_argument("--diameter-m", type=float, default=None, help="Override circular electrode diameter (m)")
    p.add_argument("--width-m", type=float, default=None, help="Override rect/oval along-strip width (m)")
    p.add_argument("--length-m", type=float, default=None, help="Override rect/oval across-strip length (m)")
    p.add_argument("--fat-m", type=float, default=None, help="Override subcutaneous fat thickness (m)")
    p.add_argument("--skin-m", type=float, default=None, help="Override skin thickness (m)")
    p.add_argument("--element-order", type=int, default=None, choices=[1, 2])
    p.add_argument("--skip-convergence", action="store_true")
    p.add_argument("--verbose-gmsh", action="store_true")
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    cfg = load_yaml(args.config)
    materials_cfg = load_yaml(args.materials)
    out_dir = Path(args.out_dir)

    # Apply CLI overrides
    if args.z_m is not None:
        cfg["electrode_strip"]["placement"]["z_landmark"] = "distal_cut_ankle_ref"
        cfg["electrode_strip"]["placement"]["z_offset_m"] = args.z_m
    if args.theta_deg is not None:
        cfg["electrode_strip"]["placement"]["theta_landmark"] = "anterior_tibial_crest"
        cfg["electrode_strip"]["placement"]["theta_offset_deg"] = args.theta_deg
    if args.orient_deg is not None:
        cfg["electrode_strip"]["placement"]["strip_orientation_deg"] = args.orient_deg
    if args.shape is not None:
        cfg["electrode_strip"]["shape"] = args.shape
    if args.count is not None:
        cfg["electrode_strip"]["count"] = args.count
    if args.pitch_m is not None:
        cfg["electrode_strip"]["pitch_m"] = args.pitch_m
    if args.diameter_m is not None:
        cfg["electrode_strip"]["diameter_m"] = args.diameter_m
    if args.width_m is not None:
        cfg["electrode_strip"]["width_m"] = args.width_m
    if args.length_m is not None:
        cfg["electrode_strip"]["length_m"] = args.length_m
    if args.fat_m is not None:
        cfg["leg"]["fat_thickness_m"] = args.fat_m
    if args.skin_m is not None:
        cfg["leg"]["skin_thickness_m"] = args.skin_m
    if args.element_order is not None:
        cfg["mesh"]["element_order"] = args.element_order

    # 1. Export computed materials table CSV across target sEMG frequencies
    csv_path = ROOT / "docs" / "materials_table_semg.csv"
    export_materials_table_csv(materials_cfg, csv_path)
    print(f"[1/5] Exported materials table -> {csv_path}")

    # 2. Generate geometry, conformal mesh, STEP, STLs, .msh v4.1/v2.2, .vtu
    print(f"[2/5] Generating Stage 1 geometry & conformal mesh -> {out_dir}")
    mesh_res = generate_stage1_mesh(cfg, out_dir, verbose=args.verbose_gmsh)
    man = mesh_res["manifest"]
    print(
        f"      Nodes={man['n_nodes']:,}, Tets={man['n_tets']:,}, "
        f"minSICN={man['gmsh_quality_summary']['min_sicn']:.3f}, "
        f"negJac={man['gmsh_quality_summary']['n_negative_jac']}"
    )

    # 3. Run automated QA checks & overlap verification
    print("[3/5] Running mesh quality, conformal interface, watertight STL & overlap checks...")
    qa_dir = out_dir / "qa"
    qa_res = run_qa_checks(mesh_res, qa_dir)
    plot_mesh_cross_sections(mesh_res, qa_dir / "qa_mesh_cross_section.png")
    plot_mesh_quality(qa_res, mesh_res["sicn"], mesh_res["gamma"], qa_dir / "qa_mesh_quality.png")
    qr = qa_res["quality_report"]
    ov = qa_res["overlap_report"]
    print(
        f"      Conformal non-manifold faces={qr['conformal_interfaces']['n_non_manifold_faces']}, "
        f"all STLs watertight={ov.get('all_watertight')}, "
        f"overlapping pairs={ov.get('n_overlapping_pairs')}"
    )

    # 4. Run example quasi-static anisotropic volume conduction solve + analytical validation
    print("[4/5] Running example bipolar volume conduction solve & analytical checks...")
    solve_dir = out_dir / "solve"
    sres = run_example_solve(mesh_res, cfg, materials_cfg, solve_dir, make_plots=True)
    print(
        f"      R={sres['bipolar_resistance_ohm']:.2f} ohm, "
        f"power balance err={sres['power_balance_rel_error']:.2e}, "
        f"axial check err={sres['analytical_axial_check']['rel_l2_potential_err']:.2e}, "
        f"slab corr (muscle +5mm)={sres['analytical_layered_slab_comparison']['muscle_5mm_profile_pearson_r']:.4f}"
    )

    # 5. Optional mesh convergence study
    if not args.skip_convergence:
        print("[5/5] Running mesh convergence study on bipolar electrode pair...")
        crep = run_convergence_study(cfg, materials_cfg, qa_dir)
        print(
            f"      Finest step change: R={crep['finest_step_change_R_pct']:.2f}%, "
            f"muscle ROI |J|={crep['finest_step_change_muscle_Jroi_pct']:.2f}% "
            f"(converged<5%: {crep['converged_under_5pct']})"
        )
    else:
        print("[5/5] Convergence study skipped (--skip-convergence).")

    print(f"Complete in {time.time() - t0:.1f} s.")


if __name__ == "__main__":
    main()
