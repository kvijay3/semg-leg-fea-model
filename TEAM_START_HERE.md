# TEAM START HERE — Right-Leg & Full-Knee FEA Starter Kit

> **Disclaimer:** Generic research starter model for comparing electrode strip positions, pad shapes, sizes, and spacings. **Not patient-specific** and **not validated for clinical, diagnostic, or electrical safety claims**.

This kit contains **both**:
1. **Ready-to-open baseline outputs** (`baseline_outputs/stage2_full_knee/`) — open the `.msh`, `.vtu`, `.stl`, and `.step` files immediately in FEniCSx, Elmer, ParaView, or CAD.
2. **The full editable source project** (`config/`, `src/`, `data/bodyparts3d/`, `run_stage1.py`, `run_stage2.py`) — edit one YAML config or pass CLI flags to move electrodes, change pad shape/size/spacing, adjust fat/skin thickness, change tissue properties, switch to quadratic `tet10`, or extend the leg crop, and re-mesh automatically with **zero manual CAD editing**.

---

## 1. Folder Layout

```text
right_leg_fea_team_starter_kit/
├── TEAM_START_HERE.md           # This onboarding & editing playbook
├── README.md                    # Technical overview & Stage 1/2 notes
├── requirements.txt             # Pinned Python dependencies
├── setup_env.sh                 # 1-command venv setup (Linux/macOS)
├── run_stage1.py                # Stage 1 simple elliptical parametric pipeline
├── run_stage2.py                # Stage 2 BodyParts3D anatomical pipeline (+ full knee)
├── config/
│   ├── stage1_params.yaml             # Stage 1 dimensions, layers, strip, mesh, solve
│   ├── stage2_params.yaml             # Stage 2 lower leg (280 mm, 8 muscles, 2 bones)
│   ├── stage2_full_knee_params.yaml   # Stage 2 full leg around knee (575 mm, 19 muscles, 4 bones)
│   └── materials.yaml                 # Editable conductivity/permittivity table + citations
├── src/                         # Geometry, O-grid conformal mesher, fibres, QA, solver, plots
├── data/bodyparts3d/            # human-muscle-rig v1.2.0 GLB + metadata + CC BY 4.0 licence/NOTICE
├── docs/                        # Material CSV/sources, attribution, overlap alteration logs
└── baseline_outputs/
    └── stage2_full_knee/        # Pre-built full-knee model (ready to open immediately!)
        ├── mesh/                # stage2_v41.msh, stage2_v22.msh, stage2.vtu, mesh_manifest.json
        ├── cad/                 # stage2_electrode_strip.step + stl/ (all 35 region STLs)
        ├── solve/               # stage2_solution.vtu, example_solve_results.json, plot PNG
        └── qa/                  # layer cutaway, cross-sections, 3D overview, quality & overlap JSONs
```

---

## 2. Quick Setup (2–3 Minutes)

```bash
# Linux / macOS (requires Python 3.12+)
bash setup_env.sh
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Note: on minimal Linux containers, Gmsh/VTK may need `libglu1-mesa` or `libxrender1` if running graphical previews.)*

---

## 3. Open the Pre-Built Full-Knee Model Immediately

All **35 regions** (including **skin**, **subcutaneous fat**, **connective tissue**, **4 bones**, **19 separate muscles**, and **electrode strip**) are inside one conformal volume mesh AND exported individually as STLs in `baseline_outputs/stage2_full_knee/cad/stl/`.

Visual guide to the nested layers: `baseline_outputs/stage2_full_knee/qa/full_knee_layers_cutaway.png`.

### Key Physical Tags (Units: Metres, Right-Handed Frame)
- **Coordinate System:** `+Z` proximal (up), `+X` anterior (shin/patella, `θ = 0°`), `+Y` medial (`θ = +90°`), `-X` posterior, `-Y` lateral (`θ = -90°`).
- **Key Regions:**

| Tag(s) | Region Name | Notes |
|---:|---|---|
| `1` | `skin` | Conformal `1.5 mm` outer envelope (`cad/stl/skin.stl`) |
| `2` | `subcutaneous_fat` | Adjustable adipose layer, default `6.0 mm` (`cad/stl/subcutaneous_fat.stl`) |
| `4, 5, 7, 8` | `tibia`, `fibula`, `femur`, `patella` | Cortical bone (priority 1 during overlap resolution) |
| `6` | `connective_tissue` | Intermuscular gap fill inside deep fascia |
| `10` | `strip_backing` | Insulating backing substrate |
| `11–18` | Lower-leg muscles (8) | `gastrocnemius_medial/lateral`, `soleus`, `tibialis_anterior`, `extensor_digitorum_longus`, `fibularis_longus/brevis`, `tibialis_posterior` |
| `19–29` | Knee & thigh muscles (11) | `popliteus`, `sartorius`, `gracilis`, `rectus_femoris`, `vastus_lateralis/medialis/intermedius`, `biceps_femoris_long/short`, `semitendinosus`, `semimembranosus` |
| `101..100+N` | `electrode_gel_1..N` | Conductive hydrogel contacting skin |
| `201..200+N` | `electrode_metal_1..N` | Metallic electrode plate |

### Load in Your Solver

**FEniCSx / DOLFINx (`.msh` v4.1):**
```python
from mpi4py import MPI
from dolfinx.io import gmshio

domain, cell_tags, facet_tags = gmshio.read_from_msh(
    "baseline_outputs/stage2_full_knee/mesh/stage2_v41.msh",
    MPI.COMM_WORLD,
    gdim=3,
)
```

**Elmer FEM (`.msh` v2.2):**
```bash
ElmerGrid 14 2 baseline_outputs/stage2_full_knee/mesh/stage2_v22.msh -out elmer_mesh
```

**ParaView / PyVista (`.vtu`):**
- Open `baseline_outputs/stage2_full_knee/mesh/stage2.vtu` to inspect `region_id` and per-muscle `muscle_fibre` unit tangent vectors.
- Open `baseline_outputs/stage2_full_knee/solve/stage2_solution.vtu` to inspect `potential_V`, `E_field_Vm`, `J_density_Am2`, `J_mag_Am2`, and `power_density_Wm3`.

---

## 4. Common Editing Recipes (Zero Manual CAD Editing)

### A. Move the Electrode Strip & Change Pad Shape/Size/Spacing (CLI)
```bash
# Move over tibialis anterior with rectangular 10x18 mm pads, 24 mm pitch, and 10 mm thick fat
python run_stage2.py \
  --config config/stage2_full_knee_params.yaml \
  --z-m 0.165 --theta-deg -35 \
  --shape rectangular --width-m 0.010 --length-m 0.018 --pitch-m 0.024 \
  --fat-m 0.010 \
  --out-dir outputs/run_ta_rect_thick_fat --skip-convergence

# Move strip circumferentially across posterior knee / popliteal fossa (orientation 90 deg)
python run_stage2.py \
  --config config/stage2_full_knee_params.yaml \
  --z-m 0.325 --theta-deg 180 --orient-deg 90 \
  --shape oval --width-m 0.012 --length-m 0.018 --count 4 --pitch-m 0.022 \
  --out-dir outputs/run_knee_posterior --skip-convergence

# Quick thin-leg vs thick-leg sweep (2.5 mm vs 12 mm subcutaneous fat)
python run_stage2.py --config config/stage2_full_knee_params.yaml --fat-m 0.0025 --out-dir outputs/run_thin_leg --skip-convergence
python run_stage2.py --config config/stage2_full_knee_params.yaml --fat-m 0.0120 --out-dir outputs/run_thick_leg --skip-convergence
```
*(Note: `--z-m` is measured from `distal_cut_ankle_ref` `z = 0.000 m`; knee joint line is `z ≈ 0.325 m`; mid-thigh cut is `z = 0.575 m`. `--theta-deg` is measured from anterior midline `0°`, `+90°` medial, `180°` posterior, `-90°` lateral.)*

### B. Edit Config Files Directly (`config/*.yaml`)
All geometry, meshing, and solve parameters live in one YAML per model:
- **Strip thickness & margins:** `electrode_strip.gel_thickness_m`, `electrode_thickness_m`, `backing_thickness_m`, `backing_margin_along_m`, `backing_margin_across_m`, `backing_touches_skin`
- **Supported pad shapes:** `"circular"`, `"rectangular"`, `"rounded_rect"`, `"oval"`
- **Fat & skin envelopes:** `envelopes.fat_thickness_m`, `envelopes.skin_thickness_m`
- **Crop window (extend up/down the leg):** `crop.z_glb_min_m`, `crop.z_glb_max_m`, `crop.voxel_size_m`
  - Knee joint line is `z_glb ≈ 0.370 m`; ankle `≈ 0.00 m`; hip/pelvis `≈ 0.83 m`.
  - If adding more structures from `data/bodyparts3d/human-muscle-rig.json`, add an entry under `structures:` with its `cell`, unique `tag` (avoid `1, 2, 3, 6, 10, >=100`), `kind` (`"bone"` or `"muscle"`), and `fma` list.
- **Element order:** set `mesh.element_order: 2` for quadratic `tet10` (note: check memory on full 575 mm leg).
- **Mesh refinement:** adjust `core_grid_n`, `radial_muscle_layers`, `radial_fat_layers`, `radial_skin_layers`, `n_z_far`, `n_z_strip_step_m`, `n_ang_strip_step_m`.
- **Stage 1 simple concentric model:** edit `config/stage1_params.yaml` and run `python run_stage1.py`.

### C. Edit Tissue Material Properties (`config/materials.yaml`)
- Contains conductivity ($\sigma$) and relative permittivity ($\varepsilon_r$) from **10 Hz to 1000 Hz** (default solve: `100 Hz`).
- Every entry includes its verified source citation (Gabriel et al. 1996 4-Cole-Cole, IT'IS v4.2, PMC11742663 in vivo muscle anisotropy, etc.) and flags estimates with `is_estimate: true`.
- Full exported table: `docs/materials_table_semg.csv` and `docs/materials_sources.md`.
- Switch skin model (`"skin_wet"`, `"skin_dry"`, etc.) or muscle model (`"muscle_anisotropic_in_vivo"`, `"muscle_isotropic"`) in `example_solve:` with **no remeshing needed**.

### D. Using the Model for Mechanics Later
All tissue layers and electrode components are separate conformal solid volumes sharing conforming nodes across interfaces (`skin ↔ fat`, `skin ↔ gel`, `gel ↔ metal`, `metal ↔ backing`). You can assign hyperelastic/linear-elastic material cards by physical tag and add tie/cohesive/contact laws on those shared interfaces directly in Elmer, FEniCSx, Abaqus, or ANSYS (via `.vtu`/`.msh` or exported STLs/STEP).

---

## 5. Run Full QA & Convergence Checks After Any Edit

After running a new configuration, check:
1. `outputs/<run>/qa/quality_report.json` — verify `n_inverted_tets == 0` and `n_non_manifold_faces == 0`.
2. `outputs/<run>/qa/overlap_check.json` — verify `n_overlapping_pairs == 0`.
3. `outputs/<run>/qa/overlap_alterations_log.json` (and `docs/<model>_overlap_alterations.md`) — inspect any volume trimmed by bone priority or muscle-muscle SDF tie-breaking.
4. `outputs/<run>/solve/example_solve_results.json` — verify `power_balance_rel_error` (`< 1e-6`), pad cap areas (`source_top_area_m2`, `sink_top_area_m2`), and analytical 3-layer slab Pearson `r`.
5. Omit `--skip-convergence` to run the built-in 3-level mesh convergence test (`qa_convergence.png`, `convergence_report.json`).

---

## 6. Known Limitations & Disclosures

1. **Generic research model:** Not patient-specific; not validated for clinical, diagnostic, or electrical safety claims.
2. **Overlap resolution:** In the full-knee model (`2.5 mm` voxel audit grid), **66 raw pairwise overlaps** in BodyParts3D were resolved with bone priority and symmetric inward-SDF muscle splitting (`tibia`, `fibula`, `femur` unaltered; `patella` 0.14% / 1 voxel; `fibularis_brevis` 13.96%; `biceps_femoris_short` 5.72% with 17.5 mm max shift at a thin distal tendon tip). Full table in `docs/full_leg_right_knee_stage2_overlap_alterations.md`.
3. **Source merges:** `human-muscle-rig` merges *plantaris* into `soleus` and *fibularis tertius* into `extensor_digitorum_longus`.
4. **STL pinch edges vs open holes:** All 35/35 STLs have **0 open boundary holes** and the 3D tet mesh has **0 non-manifold faces**. The 11 outer/strip STLs are strictly edge-manifold `watertight=True`; the 24 inner anatomical STLs have voxel-label pinch edges (`>= 3` faces sharing an edge).
5. **Circular pad area quantization:** Because the conforming strip extrudes off the structured O-grid skin quads (`~1.6 mm`), circular `∅10 mm` pads discretize as slightly polygonal (`0.880 / 0.872 cm²` vs `0.785 cm²` ideal). The exported `stage2_electrode_strip.step` keeps exact smooth circles. Use `rectangular` pads or smaller `n_z_strip_step_m` / `n_ang_strip_step_m` for tighter area matching.
6. **Solver contrast cap & quasi-static assumption:** `electrode_metal` (`1e4 S/m`) and `strip_backing` (`1e-8 S/m`) are capped for CG conditioning. Starter solves use $\nabla\cdot(\boldsymbol{\sigma}\nabla\phi)=0$; $\varepsilon_r$ is included in `materials.yaml` for complex-admittivity frequency-domain solves.

---

## 7. Required Attribution (`CC BY 4.0`)

Keep this notice when redistributing or publishing derivatives:

> human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/).
