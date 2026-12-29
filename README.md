# Right-Leg & Full-Knee Finite Element Model (`semg-leg-fea-model`)

Parametric finite element starter model of a human **right leg** — from a simple elliptical lower leg (**Stage 1**) to an anatomical **BodyParts3D** model spanning **above the ankle through the entire knee joint to mid-thigh** (**Stage 2 Full Knee**) — designed for comparing skin electrode strip positions, pad shapes, sizes, spacings, and tissue layers in **electrical stimulation** and **surface EMG** volume conduction.

> **Disclaimer:** This is a **generic research starter model**. It is **not patient-specific** and **not validated for clinical, diagnostic, or electrical safety claims**.

![Right leg skin, fat, and muscle layout](docs/images/skin_fat_muscle_layout.png)

---

## Highlights

- **100% terminal-driven & open-source** — runs with Python 3.12 + `pip` (headless Gmsh, NumPy/SciPy CG solver, Matplotlib PNG QA). No paid CAD or FEA software required.
- **Zero manual editing** — move the electrode strip (`--z-m`, `--theta-deg`, `--orient-deg`), swap pad shape (`circular`, `rectangular`, `rounded_rect`, `oval`), resize pads/pitch, or adjust fat & skin thickness (`--fat-m`, `--skin-m`) from one YAML config or CLI flags.
- **Conformal, mechanics-ready tetrahedral meshes** — 0 inverted tets, 0 non-manifold faces, 0 open holes across exported STLs, 0 overlapping pairs. Exported as:
  - `.msh` v4.1 (**FEniCSx / DOLFINx**)
  - `.msh` v2.2 (**Elmer FEM**)
  - `.vtu` (**ParaView / PyVista**, includes `muscle_fibre` vectors & solved fields)
  - `.stl` per tissue & electrode surface
  - `.step` CAD solid for Stage 1 and conforming electrode strips
- **Verified materials table (`10–1000 Hz`)** — conductivity and permittivity with citations (Gabriel et al. 1996, IT'IS v4.2, in vivo muscle anisotropy `0.56 / 0.13 S/m`), estimates explicitly flagged.
- **Transparent anatomical disclosures** — every raw BodyParts3D overlap resolved is logged with exact volume (`cm³`), `%` removed, and boundary shift (`mm`).

---

## Visual Tour

### Nested Tissue Layers (`Bones → Muscles → Fat → Skin + Strip`)
![Full right leg around knee nested layers cutaway](docs/images/full_knee_layers_cutaway.png)

### 3D Anatomy & Knee Cross-Sections
![Full right leg around knee 3D overview](docs/images/full_knee_3d_overview.png)
![Full right leg cross-sections including knee joint](docs/images/full_knee_cross_sections.png)

### Example Bipolar Electrical Stimulation Solve (`100 Hz`, `1.0 mA`)
![Full right leg bipolar solve](docs/images/full_knee_solve.png)

| Stage 1 Simple Elliptical Model | Stage 2 Lower Leg (`280 mm`) |
| :---: | :---: |
| ![Stage 1 3D](docs/images/stage1_3d_overview.png) | ![Stage 2 3D](docs/images/stage2_3d_overview.png) |

---

## 2-Minute Quickstart

```bash
git clone https://github.com/kvijay3/semg-leg-fea-model.git
cd semg-leg-fea-model

bash setup_env.sh
source .venv/bin/activate

# Build the full right leg around the knee (575 mm, 4 bones, 19 muscles, skin, fat, strip)
python run_stage2.py \
  --config config/stage2_full_knee_params.yaml \
  --out-dir outputs/stage2_full_knee \
  --skip-convergence
```

*(Windows PowerShell: `python -m venv .venv`, `.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`, then run the same `python run_stage2.py ...` command.)*

For full onboarding, editing recipes, and customization instructions, read **[`TEAM_START_HERE.md`](TEAM_START_HERE.md)**.

---

## Runnable Demos ([`demos/`](demos/README.md))

```bash
bash demos/demo_01_stage1_quickstart.sh           # Simple elliptical model + solve + convergence
bash demos/demo_02_move_strip_and_pad_shape.sh    # Reposition strip + rect pads + 10 mm fat
bash demos/demo_03_full_knee_leg.sh               # Full 575 mm ankle -> knee -> mid-thigh build
python demos/demo_04_fat_thickness_sweep.py       # Automated 2.5 / 6.0 / 12.0 mm fat sweep
python demos/demo_05_inspect_results.py outputs/demo_03_full_knee
python demos/demo_06_custom_materials_check.py    # Explore conductivities & permittivities
```

---

## Model Configurations

| Model | Config | Length | Bones | Muscles | Default Strip | Mesh Size (linear `tet4`) |
|---|---|---:|---:|---:|---|---|
| **Stage 1 (Simple)** | [`config/stage1_params.yaml`](config/stage1_params.yaml) | `280 mm` | 2 (`tibia`, `fibula`) | 1 unified | 4 circular `∅10 mm` | 46,843 nodes / 254,221 tets |
| **Stage 2 (Lower Leg)** | [`config/stage2_params.yaml`](config/stage2_params.yaml) | `280 mm` | 2 (`tibia`, `fibula`) | 8 separate | Gastroc medial (`z=185 mm, θ=155°`) | 78,906 nodes / 450,840 tets |
| **Stage 2 (Full Knee)** | [`config/stage2_full_knee_params.yaml`](config/stage2_full_knee_params.yaml) | `575 mm` | 4 (`tibia`, `fibula`, `femur`, `patella`) | 19 separate | Vastus medialis (`z=440 mm, θ=35°`) | 115,474 nodes / 662,568 tets |

---

## Coordinate System & Physical Volume Tags

- **Units:** **Metres (m)** everywhere (CAD, STLs, `.msh`, `.vtu`, JSON).
- **Frame (right-handed, right leg):** `+Z` proximal (up), `+X` anterior (shin/patella, `θ = 0°`), `+Y` medial (`θ = +90°`), `-X` posterior, `-Y` lateral (`θ = -90°`).

| Tag(s) | Region | Description |
|---:|---|---|
| `1` | `skin` | Outer conformal envelope (default `1.5 mm`, adjustable) |
| `2` | `subcutaneous_fat` | Adipose layer (default `6.0 mm`, adjustable) |
| `3` | `muscle` | Unified muscle compartment (Stage 1 only) |
| `4, 5, 7, 8` | `tibia`, `fibula`, `femur`, `patella` | Cortical bone (`7, 8` in Full Knee) |
| `6` | `connective_tissue` | Intermuscular gap fill inside deep fascia (Stage 2) |
| `10` | `strip_backing` | Insulating backing substrate |
| `11–18` | Lower-leg muscles (8) | `gastrocnemius_medial/lateral`, `soleus`, `tibialis_anterior`, `extensor_digitorum_longus`, `fibularis_longus/brevis`, `tibialis_posterior` |
| `19–29` | Knee & thigh muscles (11) | `popliteus`, `sartorius`, `gracilis`, `rectus_femoris`, `vastus_lateralis/medialis/intermedius`, `biceps_femoris_long/short`, `semitendinosus`, `semimembranosus` |
| `101..100+N` | `electrode_gel_1..N` | Conductive hydrogel pad contacting skin |
| `201..200+N` | `electrode_metal_1..N` | Metallic electrode pad |

---

## How Electrical Stimulation Is Emulated

The built-in solver (`src/solve_example.py`, `src/stage2_solve.py`) solves quasi-static bipolar volume conduction:

$$-\nabla \cdot (\boldsymbol{\sigma} \nabla \phi) = 0, \qquad \mathbf{E} = -\nabla \phi, \qquad \mathbf{J} = \boldsymbol{\sigma} \mathbf{E}$$

- Uniform inward/outward current flux `±I / A` on the outer caps of pads `2` and `3` (`1.0 mA` default @ `100 Hz`), insulated everywhere else, 1 reference gauge node at distal cut (`min z`).
- Anisotropic muscle conductivity tensor along per-muscle centreline tangents: $\boldsymbol{\sigma} = \sigma_\perp \mathbf{I} + (\sigma_\parallel - \sigma_\perp)\mathbf{f}\mathbf{f}^\top$ (`0.56 / 0.13 S/m`, ratio `4.31:1`).
- **Full-knee example result:** `R = 43,930.2 Ω` (`ΔV = 43.93 V`), power balance error `6.82e-8`, muscle ROI mean `|J| = 1.55 A/m²` (peak `5.16 A/m²`), analytical 3-layer slab correlation **`r = 0.9703`** (skin) and **`r = 0.9577`** (muscle +5 mm).
- *Not included yet in starter solve:* displacement current (`εᵣ` is provided for complex-admittivity runs), time-domain biphasic pulse waveforms, electrode–skin double-layer impedance (CPE/Warburg), and nerve/muscle activation kinetics.

---

## Loading into External Solvers (Optional)

**FEniCSx / DOLFINx:**
```python
from mpi4py import MPI
from dolfinx.io import gmshio

domain, cell_tags, facet_tags = gmshio.read_from_msh(
    "outputs/stage2_full_knee/mesh/stage2_v41.msh", MPI.COMM_WORLD, gdim=3
)
```

**Elmer FEM:**
```bash
ElmerGrid 14 2 outputs/stage2_full_knee/mesh/stage2_v22.msh -out elmer_mesh
```

**ParaView / PyVista:** Open `outputs/<run>/mesh/stage2.vtu` or `outputs/<run>/solve/stage2_solution.vtu`.

---

## Key Docs

- Onboarding & editing guide: [`TEAM_START_HERE.md`](TEAM_START_HERE.md)
- Materials table & citations: [`config/materials.yaml`](config/materials.yaml), [`docs/materials_table_semg.csv`](docs/materials_table_semg.csv), [`docs/materials_sources.md`](docs/materials_sources.md)
- Stage 2 licence & attribution: [`docs/stage2_attribution.md`](docs/stage2_attribution.md)
- Overlap alteration logs: [`docs/stage2_overlap_alterations.md`](docs/stage2_overlap_alterations.md) (lower leg), [`docs/full_leg_right_knee_stage2_overlap_alterations.md`](docs/full_leg_right_knee_stage2_overlap_alterations.md) (full knee)

---

## Licences & Required Attribution

- Repository code, configs, and docs: **MIT License** ([`LICENSE`](LICENSE)).
- Anatomical meshes in [`data/bodyparts3d/`](data/bodyparts3d/): **CC BY 4.0** (not MIT).
  > human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/).
