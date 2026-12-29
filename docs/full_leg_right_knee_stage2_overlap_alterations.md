# Stage 2 Overlap Resolution & Anatomical Alteration Log

All raw shapes come from `human-muscle-rig` v1.2.0 (`CC BY 4.0`, adapted from BodyParts3D).
Overlap audit performed on an isotropic **2.50 mm** voxel grid over cropped segment length **575.0 mm** (`z_glb ∈ [0.045, 0.62] m`).

## Resolution Rule

Bones take priority over muscles; overlapping muscle-muscle voxels assigned symmetrically to the muscle with the largest inward Euclidean signed distance.

## Per-Shape Alterations

| Shape | Type | Raw Vol (cm³) | Final Vol (cm³) | Removed (cm³) | Removed (%) | Max Shift (mm) | Mean Shift (mm) | Rule |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tibia` | bone | 250.69 | 250.69 | 0.00 | 0.00% | 0.00 | 0.00 | Unaltered (bone priority) |
| `fibula` | bone | 40.78 | 40.78 | 0.00 | 0.00% | 0.00 | 0.00 | Unaltered (bone priority) |
| `femur` | bone | 286.45 | 286.45 | 0.00 | 0.00% | 0.00 | 0.00 | Unaltered (bone priority) |
| `patella` | bone | 10.86 | 10.84 | 0.02 | 0.14% | 2.50 | 2.50 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `gastrocnemius_medial` | muscle | 325.33 | 325.06 | 0.27 | 0.08% | 2.50 | 2.50 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `gastrocnemius_lateral` | muscle | 247.45 | 245.48 | 1.97 | 0.80% | 3.54 | 2.51 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `soleus` | muscle | 391.36 | 382.98 | 8.38 | 2.14% | 2.50 | 2.50 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `tibialis_anterior` | muscle | 126.25 | 124.36 | 1.89 | 1.50% | 3.54 | 2.53 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `extensor_digitorum_longus` | muscle | 44.33 | 42.58 | 1.75 | 3.95% | 3.54 | 2.52 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `fibularis_longus` | muscle | 73.38 | 71.20 | 2.17 | 2.96% | 3.54 | 2.52 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `fibularis_brevis` | muscle | 12.98 | 11.17 | 1.81 | 13.96% | 2.50 | 2.50 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `tibialis_posterior` | muscle | 54.97 | 54.27 | 0.70 | 1.28% | 2.50 | 2.50 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `popliteus` | muscle | 27.14 | 25.25 | 1.89 | 6.97% | 6.12 | 2.71 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `sartorius` | muscle | 55.81 | 55.81 | 0.00 | 0.00% | 0.00 | 0.00 | Unaltered |
| `gracilis` | muscle | 75.22 | 73.84 | 1.38 | 1.83% | 3.54 | 2.56 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `rectus_femoris` | muscle | 37.22 | 36.98 | 0.23 | 0.63% | 3.54 | 2.57 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `vastus_lateralis` | muscle | 162.00 | 161.03 | 0.97 | 0.60% | 4.33 | 2.53 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `vastus_medialis` | muscle | 257.00 | 254.19 | 2.81 | 1.09% | 7.50 | 2.62 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `vastus_intermedius` | muscle | 188.38 | 177.38 | 11.00 | 5.84% | 4.33 | 2.52 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `biceps_femoris_long` | muscle | 363.84 | 362.67 | 1.17 | 0.32% | 5.59 | 2.63 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `biceps_femoris_short` | muscle | 67.97 | 64.08 | 3.89 | 5.72% | 17.50 | 2.72 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `semitendinosus` | muscle | 93.75 | 92.86 | 0.89 | 0.95% | 5.59 | 2.61 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `semimembranosus` | muscle | 291.16 | 283.92 | 7.23 | 2.48% | 7.50 | 2.56 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |

## Intermuscular Connective Tissue Fill

- **`connective_tissue` (tag `6`):** **406.62 cm³** filling gaps inside the closed deep-fascia compartment, including interosseous membrane, intermuscular septa, neurovascular space, and minor unrequested deep muscles (`flexor_digitorum_longus_r, flexor_hallucis_longus_r, extensor_hallucis_longus_r`).

## Raw Pairwise Overlaps Detected (66 pairs)

| Shape A | Shape B | Overlap (cm³) | % of A | % of B |
|---|---|---:|---:|---:|
| `gastrocnemius_medial` | `soleus` | 4.02 | 1.2% | 1.0% |
| `gastrocnemius_lateral` | `soleus` | 3.81 | 1.5% | 1.0% |
| `vastus_lateralis` | `vastus_intermedius` | 3.81 | 2.4% | 2.0% |
| `rectus_femoris` | `vastus_intermedius` | 3.34 | 9.0% | 1.8% |
| `semitendinosus` | `semimembranosus` | 2.75 | 2.9% | 0.9% |
| `gracilis` | `semimembranosus` | 2.08 | 2.8% | 0.7% |
| `vastus_medialis` | `vastus_intermedius` | 1.98 | 0.8% | 1.1% |
| `tibia` | `tibialis_anterior` | 1.89 | 0.8% | 1.5% |
| `femur` | `vastus_intermedius` | 1.70 | 0.6% | 0.9% |
| `gastrocnemius_medial` | `gastrocnemius_lateral` | 1.45 | 0.5% | 0.6% |
| `vastus_lateralis` | `biceps_femoris_short` | 1.39 | 0.9% | 2.0% |
| `biceps_femoris_long` | `biceps_femoris_short` | 1.30 | 0.4% | 1.9% |
| `soleus` | `fibularis_longus` | 1.17 | 0.3% | 1.6% |
| `sartorius` | `vastus_medialis` | 1.12 | 2.0% | 0.4% |
| `biceps_femoris_long` | `semimembranosus` | 1.12 | 0.3% | 0.4% |
| `tibia` | `semimembranosus` | 1.03 | 0.4% | 0.3% |
| `tibia` | `gracilis` | 0.95 | 0.4% | 1.3% |
| `tibialis_anterior` | `extensor_digitorum_longus` | 0.94 | 0.7% | 2.1% |
| `fibularis_longus` | `fibularis_brevis` | 0.94 | 1.3% | 7.2% |
| `soleus` | `popliteus` | 0.91 | 0.2% | 3.3% |
| `fibula` | `fibularis_brevis` | 0.88 | 2.1% | 6.7% |
| `rectus_femoris` | `vastus_medialis` | 0.80 | 2.1% | 0.3% |
| `fibula` | `extensor_digitorum_longus` | 0.77 | 1.9% | 1.7% |
| `vastus_lateralis` | `biceps_femoris_long` | 0.77 | 0.5% | 0.2% |
| `femur` | `vastus_medialis` | 0.75 | 0.3% | 0.3% |
| `extensor_digitorum_longus` | `fibularis_longus` | 0.66 | 1.5% | 0.9% |
| `tibia` | `popliteus` | 0.62 | 0.2% | 2.3% |
| `biceps_femoris_long` | `semitendinosus` | 0.62 | 0.2% | 0.7% |
| `femur` | `biceps_femoris_short` | 0.52 | 0.2% | 0.8% |
| `femur` | `gastrocnemius_lateral` | 0.47 | 0.2% | 0.2% |
| `femur` | `vastus_lateralis` | 0.45 | 0.2% | 0.3% |
| `gastrocnemius_lateral` | `biceps_femoris_short` | 0.45 | 0.2% | 0.7% |
| `sartorius` | `gracilis` | 0.42 | 0.8% | 0.6% |
| `rectus_femoris` | `vastus_lateralis` | 0.41 | 1.1% | 0.2% |
| `femur` | `popliteus` | 0.33 | 0.1% | 1.2% |
| `fibula` | `fibularis_longus` | 0.30 | 0.7% | 0.4% |
| `fibula` | `biceps_femoris_long` | 0.30 | 0.7% | 0.1% |
| `tibia` | `tibialis_posterior` | 0.28 | 0.1% | 0.5% |
| `femur` | `gastrocnemius_medial` | 0.27 | 0.1% | 0.1% |
| `femur` | `soleus` | 0.27 | 0.1% | 0.1% |
| `femur` | `semimembranosus` | 0.27 | 0.1% | 0.1% |
| `soleus` | `tibialis_posterior` | 0.25 | 0.1% | 0.5% |
| `tibia` | `vastus_intermedius` | 0.23 | 0.1% | 0.1% |
| `tibia` | `semitendinosus` | 0.23 | 0.1% | 0.2% |
| `fibula` | `soleus` | 0.22 | 0.5% | 0.1% |
| `tibia` | `vastus_medialis` | 0.19 | 0.1% | 0.1% |
| `patella` | `rectus_femoris` | 0.12 | 1.1% | 0.3% |
| `tibia` | `soleus` | 0.11 | 0.0% | 0.0% |
| `femur` | `rectus_femoris` | 0.11 | 0.0% | 0.3% |
| `popliteus` | `biceps_femoris_short` | 0.11 | 0.4% | 0.2% |
| `gastrocnemius_lateral` | `biceps_femoris_long` | 0.09 | 0.0% | 0.0% |
| `tibia` | `vastus_lateralis` | 0.08 | 0.0% | 0.1% |
| `fibula` | `tibialis_posterior` | 0.08 | 0.2% | 0.1% |
| `gastrocnemius_lateral` | `popliteus` | 0.08 | 0.0% | 0.3% |
| `soleus` | `biceps_femoris_short` | 0.08 | 0.0% | 0.1% |
| `fibularis_longus` | `biceps_femoris_long` | 0.08 | 0.1% | 0.0% |
| `tibialis_anterior` | `tibialis_posterior` | 0.06 | 0.1% | 0.1% |
| `tibia` | `extensor_digitorum_longus` | 0.05 | 0.0% | 0.1% |
| `fibula` | `biceps_femoris_short` | 0.05 | 0.1% | 0.1% |
| `soleus` | `fibularis_brevis` | 0.05 | 0.0% | 0.4% |
| `extensor_digitorum_longus` | `tibialis_posterior` | 0.03 | 0.1% | 0.1% |
| `tibia` | `patella` | 0.02 | 0.0% | 0.1% |
| `patella` | `vastus_lateralis` | 0.02 | 0.1% | 0.0% |
| `patella` | `vastus_intermedius` | 0.02 | 0.1% | 0.0% |
| `popliteus` | `semitendinosus` | 0.02 | 0.1% | 0.0% |
| `gracilis` | `semitendinosus` | 0.02 | 0.0% | 0.0% |
