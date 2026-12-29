#!/usr/bin/env python3
"""Single-command reproducible pipeline for Stage 2 BodyParts3D anatomical lower-leg FEA model.

Examples:
  # Default Stage 2 anatomical build + QA + overlap log + example solve + convergence
  python run_stage2.py

  # Move strip over tibialis anterior with rectangular electrodes & thicker subcutaneous fat
  python run_stage2.py --z-m 0.165 --theta-deg -35 --shape rectangular --width-m 0.010 --length-m 0.018 --pitch-m 0.024 --fat-m 0.010 --out-dir outputs/stage2_ta_rect --skip-convergence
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
from src.qa_checks import check_stl_watertight_and_overlap
from src.stage2_anatomy import prepare_stage2_anatomy
from src.stage2_mesh import generate_stage2_mesh
from src.stage2_plots import (
    plot_stage2_3d_overview,
    plot_stage2_cross_sections,
    plot_stage2_quality_and_overlaps,
)
from src.stage2_solve import run_stage2_convergence, run_stage2_solve


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build, mesh, QA, and solve Stage 2 anatomical lower-leg FEA model.")
    p.add_argument("--config", default=str(ROOT / "config" / "stage2_params.yaml"))
    p.add_argument("--materials", default=str(ROOT / "config" / "materials.yaml"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "stage2"))
    p.add_argument("--z-m", type=float, default=None)
    p.add_argument("--theta-deg", type=float, default=None)
    p.add_argument("--orient-deg", type=float, default=None)
    p.add_argument("--shape", type=str, default=None, choices=["circular", "rectangular", "rounded_rect", "oval"])
    p.add_argument("--count", type=int, default=None)
    p.add_argument("--pitch-m", type=float, default=None)
    p.add_argument("--diameter-m", type=float, default=None)
    p.add_argument("--width-m", type=float, default=None)
    p.add_argument("--length-m", type=float, default=None)
    p.add_argument("--fat-m", type=float, default=None)
    p.add_argument("--skin-m", type=float, default=None)
    p.add_argument("--res-scale", type=float, default=1.0)
    p.add_argument("--skip-convergence", action="store_true")
    return p.parse_args()


def main() -> None:
    t0 = time.time()
    args = parse_args()
    cfg = load_yaml(args.config)
    materials_cfg = load_yaml(args.materials)
    out_dir = Path(args.out_dir)
    qa_dir = out_dir / "qa"
    qa_dir.mkdir(parents=True, exist_ok=True)

    # CLI overrides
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
        cfg["envelopes"]["fat_thickness_m"] = args.fat_m
    if args.skin_m is not None:
        cfg["envelopes"]["skin_thickness_m"] = args.skin_m

    export_materials_table_csv(materials_cfg, ROOT / "docs" / "materials_table_semg.csv")
    model_name = cfg.get("model", {}).get("name", "lower_leg_right_stage2_anatomical")
    ov_md = "stage2_overlap_alterations.md" if model_name == "lower_leg_right_stage2_anatomical" else f"{model_name}_overlap_alterations.md"
    print(f"[1/5] Extracting BodyParts3D anatomy ({model_name}) & resolving overlaps...")
    anat = prepare_stage2_anatomy(cfg, ROOT, qa_dir, ROOT / "docs", overlap_md_name=ov_md)
    log = anat["alterations_log"]
    print(f"      Resolved {log['n_raw_overlapping_pairs']} raw overlapping pairs; connective fill = {log['connective_tissue_fill_cm3']:.2f} cm³")

    print(f"[2/5] Generating conformal Stage 2 tetrahedral mesh -> {out_dir}")
    mres = generate_stage2_mesh(cfg, anat, out_dir, res_scale=args.res_scale, export_cad=True)
    man = mres["manifest"]
    print(
        f"      Nodes={man['n_nodes']:,}, Tets={man['n_tets']:,}, "
        f"non-manifold={man['conformal_interfaces']['n_non_manifold_faces']}, "
        f"inverted={man['quality_summary']['n_inverted_tets']}, "
        f"mean_q={man['quality_summary']['mean_mean_ratio']:.3f}"
    )

    print("[3/5] Running watertight STL / overlap check & generating QA plots...")
    with open(qa_dir / "quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_nodes": man["n_nodes"],
                "n_tets": man["n_tets"],
                "quality_summary": man["quality_summary"],
                "conformal_interfaces": man["conformal_interfaces"],
                "per_region": man["per_region"],
            },
            fh,
            indent=2,
        )
    stl_ov = check_stl_watertight_and_overlap(man["exports"]["stl"])
    with open(qa_dir / "overlap_check.json", "w", encoding="utf-8") as fh:
        json.dump(stl_ov, fh, indent=2)
    print(
        f"      All STLs watertight={stl_ov['all_watertight']}, "
        f"winding ok={stl_ov['all_winding_consistent']}, "
        f"overlapping pairs={stl_ov['n_overlapping_pairs']}"
    )
    plot_stage2_cross_sections(mres, qa_dir / "qa_mesh_cross_section.png")
    plot_stage2_quality_and_overlaps(mres, anat, qa_dir)
    plot_stage2_3d_overview(anat, mres, qa_dir / "stage2_3d_overview.png")

    print("[4/5] Running Stage 2 anisotropic bipolar solve & analytical 3-layer slab comparison...")
    sres = run_stage2_solve(mres, cfg, materials_cfg, out_dir / "solve", make_plots=True)
    print(
        f"      R={sres['bipolar_resistance_ohm']:.1f} ohm, "
        f"power err={sres['power_balance_rel_error']:.2e}, "
        f"skin r={sres['analytical_layered_slab_comparison']['skin_profile_pearson_r']:.4f}, "
        f"muscle +5mm r={sres['analytical_layered_slab_comparison']['muscle_5mm_profile_pearson_r']:.4f}"
    )

    if not args.skip_convergence:
        print("[5/5] Running Stage 2 mesh convergence study...")
        crep = run_stage2_convergence(cfg, anat, materials_cfg, qa_dir, scales=[0.78, 1.0, 1.22])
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
