# Stage 2 Anatomical Data Source, Licence Verification & Attribution

## 1. Verified Source & Licence

- **Repository:** `https://github.com/robin38n/human-muscle-rig`
- **Release used:** `v1.2.0` (`human-muscle-rig.male.glb`, downloaded with `human-muscle-rig.male.SHA256SUMS`, `human-muscle-rig.json`, `NOTICE.md`, and `LICENSES/CC-BY-4.0.txt`)
- **Licence structure (verified from `NOTICE.md` on 2026-12-28):**
  - Repository scripts/docs/catalog: **MIT License**
  - Release 3D model files (`.glb`, `.usdz`, metadata JSON — including all geometry used in Stage 2): **Creative Commons Attribution 4.0 International (CC BY 4.0)** (`https://creativecommons.org/licenses/by/4.0/`)
  - Underlying anatomical source meshes: **BodyParts3D** releases 4.0 (`doi:10.18908/lsdba.nbdc00837-000`) and 3.0, © The Database Center for Life Science (**CC BY 4.0**)

## 2. Required Attribution Text (reproduced verbatim from `NOTICE.md`)

> human-muscle-rig © 2026 Robin Neubauer, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Adapted from BodyParts3D, © The Database Center for Life Science licensed under CC Attribution 4.0 International (https://dbarchive.biosciencedbc.jp/en/bodyparts3d/).

Local copies of the source licence and notice are preserved in [`data/bodyparts3d/NOTICE.md`](../data/bodyparts3d/NOTICE.md) and [`data/bodyparts3d/LICENSE-CC-BY`](../data/bodyparts3d/LICENSE-CC-BY).

## 3. Extracted Right Lower-Leg Structures & Anatomical Notes

| FEA Region Name | Physical Tag | GLB `id` | Cell | Layer | BodyParts3D / FMA IDs | Notes |
|---|---:|---|---:|---|---|---|
| `tibia` | `4` | `tibia_r` | `30` | `bones` | `FJ3387` / `FMA24477` | Solid cortical bone region (cropped to `z_glb ∈ [0.045, 0.325] m`) |
| `fibula` | `5` | `fibula_r` | `32` | `bones` | `FJ3366` / `FMA24480` | Solid cortical bone region |
| `gastrocnemius_medial` | `11` | `gastrocnemius_medial_r` | `284` | `muscles` | `FJ1397` / `FMA45957` | Medial head |
| `gastrocnemius_lateral` | `12` | `gastrocnemius_lateral_r` | `286` | `muscles` | `FJ1394` / `FMA45960` | Lateral head |
| `soleus` | `13` | `soleus_r` | `288` | `muscles` | `FJ1437`, `FJ1429` / `FMA22558`, `FMA22560` | Note: `human-muscle-rig` merges plantaris (`FJ1429`) with soleus |
| `tibialis_anterior` | `14` | `tibialis_anterior_r` | `298` | `muscles` | `FJ1439` / `FMA22544` | Anterior compartment |
| `extensor_digitorum_longus` | `15` | `extensor_digitorum_longus_r` | `300` | `muscles` | `FJ1406`, `FJ1411` / `FMA22548`, `FMA22550` | Note: `human-muscle-rig` merges fibularis tertius (`FJ1411`) with EDL |
| `fibularis_longus` | `16` | `fibularis_longus_r` | `304` | `muscles` | `FJ1410` / `FMA22552` | Lateral compartment |
| `fibularis_brevis` | `17` | `fibularis_brevis_r` | `306` | `muscles` | `FJ1409` / `FMA22554` | Lateral compartment |
| `tibialis_posterior` | `18` | `tibialis_posterior_r` | `292` | `muscles` | `FJ1440` / `FMA65018` | Deep posterior compartment |

### Structures Intentionally Grouped into `connective_tissue` (tag `6`)
To match the requested 8-muscle + 2-bone segmentation cleanly without leaving unmodelled voids, gaps inside the closed deep-fascia envelope—including the interosseous membrane, intermuscular septa, neurovascular bundles, and minor adjacent deep muscles not requested separately (`popliteus_r`, `flexor_digitorum_longus_r`, `flexor_hallucis_longus_r`, `extensor_hallucis_longus_r`)—are assigned to the labelled `connective_tissue` domain.

### Modifications Made to Source Geometry (CC BY 4.0 requirement)
1. **Proper right-handed axis rotation** from glTF (`+Y` up, `+Z` front, `+X` left) to FEA frame (`+Z` proximal, `+X` anterior, `+Y` medial for right leg) via `(X, Y, Z)_FEA = (Z, X, Y)_GLB` (`det = +1`, no mirroring).
2. **Transverse cropping** to `z_glb ∈ [0.045, 0.325] m` (`280 mm` segment length, just below knee to just above ankle) and XY centering on mid-calf centroid.
3. **Symmetric SDF overlap resolution** (bones preserved with priority over muscles; muscle–muscle interpenetrations split by deepest signed distance). Full quantitative log of every altered shape: [`stage2_overlap_alterations.md`](stage2_overlap_alterations.md).
4. **Generated envelopes** (`origin: generated`): closed deep-fascia `connective_tissue` fill, adjustable radial `subcutaneous_fat` envelope, adjustable uniform `skin` envelope, and conforming parametric electrode strip.
