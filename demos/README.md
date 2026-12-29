# Runnable Demos

Activate the environment first (from repo root):
```bash
bash setup_env.sh
source .venv/bin/activate
```

| Demo | Command | What It Shows | Runtime |
|---|---|---|---|
| **01 — Stage 1 Simple Model** | `bash demos/demo_01_stage1_quickstart.sh` | Concentric/elliptical lower leg + conforming 4-pad strip + QA + 100 Hz solve + convergence | ~35 s |
| **02 — Move Strip & Swap Shape** | `bash demos/demo_02_move_strip_and_pad_shape.sh` | Reposition over tibialis anterior (`θ = -35°`), rectangular `10×18 mm` pads, `10 mm` fat — zero manual editing | ~60 s |
| **03 — Full Leg Around Knee** | `bash demos/demo_03_full_knee_leg.sh` | 575 mm ankle → knee → mid-thigh (`4` bones, `19` muscles, `connective_tissue`, `fat`, `skin`, strip) | ~3 min |
| **04 — Fat Thickness Sweep** | `python demos/demo_04_fat_thickness_sweep.py` | Thin (`2.5 mm`) vs medium (`6.0 mm`) vs thick (`12.0 mm`) fat comparison table (`R`, muscle `|J|`) | ~2–4 min |
| **05 — Inspect Meshes & Solves** | `python demos/demo_05_inspect_results.py <run_dir>` | Prints region volumes, fibre vector norms, skin/fat/muscle breakdown, peak `|J|`, and solver load snippets | < 5 s |
| **06 — Materials Table Explorer** | `python demos/demo_06_custom_materials_check.py` | Prints verified conductivities & permittivities across `10–1000 Hz`, flags estimates, shows anisotropy ratio | < 2 s |

## Using FEniCSx / Elmer FEM / ParaView

After any demo finishes, its outputs live in `outputs/<demo_name>/`:
- `mesh/stage2_v41.msh` — **FEniCSx / DOLFINx** (`gmshio.read_from_msh(...)`)
- `mesh/stage2_v22.msh` — **Elmer FEM** (`ElmerGrid 14 2 ... -out elmer_mesh`)
- `mesh/stage2.vtu` & `solve/stage2_solution.vtu` — **ParaView / PyVista**
- `cad/stage2_electrode_strip.step` — smooth **CAD solid** of the conforming strip
- `cad/stl/*.stl` — individual STL per tissue & electrode region
- `qa/*.json` & `qa/*.png` — mesh quality, overlap audit, cross-sections, 3D renders
