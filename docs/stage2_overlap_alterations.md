# Stage 2 Overlap Resolution & Anatomical Alteration Log

All raw shapes come from `human-muscle-rig` v1.2.0 (`CC BY 4.0`, adapted from BodyParts3D).
Overlap audit performed on an isotropic **1.80 mm** voxel grid over cropped segment length **280.0 mm** (`z_glb ∈ [0.045, 0.325] m`).

## Resolution Rule

Bones take priority over muscles; overlapping muscle-muscle voxels assigned symmetrically to the muscle with the largest inward Euclidean signed distance.

## Per-Shape Alterations

| Shape | Type | Raw Vol (cm³) | Final Vol (cm³) | Removed (cm³) | Removed (%) | Max Shift (mm) | Mean Shift (mm) | Rule |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `tibia` | bone | 150.28 | 150.28 | 0.00 | 0.00% | 0.00 | 0.00 | Unaltered (bone priority) |
| `fibula` | bone | 31.59 | 31.59 | 0.00 | 0.00% | 0.00 | 0.00 | Unaltered (bone priority) |
| `gastrocnemius_medial` | muscle | 262.40 | 262.33 | 0.06 | 0.02% | 1.80 | 1.80 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `gastrocnemius_lateral` | muscle | 194.62 | 193.50 | 1.12 | 0.58% | 1.80 | 1.80 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `soleus` | muscle | 356.21 | 348.70 | 7.51 | 2.11% | 2.55 | 1.80 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `tibialis_anterior` | muscle | 124.05 | 121.78 | 2.27 | 1.83% | 2.55 | 1.81 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `extensor_digitorum_longus` | muscle | 42.99 | 41.18 | 1.81 | 4.22% | 2.55 | 1.81 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `fibularis_longus` | muscle | 70.24 | 68.51 | 1.73 | 2.46% | 1.80 | 1.80 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `fibularis_brevis` | muscle | 13.38 | 11.51 | 1.87 | 13.99% | 3.60 | 1.88 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |
| `tibialis_posterior` | muscle | 55.36 | 54.42 | 0.94 | 1.71% | 1.80 | 1.80 | Trimmed where penetrating bone and/or deeper-SDF neighbor muscle |

## Intermuscular Connective Tissue Fill

- **`connective_tissue` (tag `6`):** **113.73 cm³** filling gaps inside the closed deep-fascia compartment, including interosseous membrane, intermuscular septa, neurovascular space, and minor unrequested deep muscles (`popliteus_r, flexor_digitorum_longus_r, flexor_hallucis_longus_r, extensor_hallucis_longus_r`).

## Raw Pairwise Overlaps Detected (18 pairs)

| Shape A | Shape B | Overlap (cm³) | % of A | % of B |
|---|---|---:|---:|---:|
| `gastrocnemius_medial` | `soleus` | 4.17 | 1.6% | 1.2% |
| `gastrocnemius_lateral` | `soleus` | 3.07 | 1.6% | 0.9% |
| `tibia` | `tibialis_anterior` | 2.27 | 1.5% | 1.8% |
| `soleus` | `fibularis_longus` | 1.17 | 0.3% | 1.7% |
| `gastrocnemius_medial` | `gastrocnemius_lateral` | 1.12 | 0.4% | 0.6% |
| `fibularis_longus` | `fibularis_brevis` | 1.01 | 1.4% | 7.6% |
| `tibialis_anterior` | `extensor_digitorum_longus` | 0.98 | 0.8% | 2.3% |
| `fibula` | `fibularis_brevis` | 0.86 | 2.7% | 6.5% |
| `fibula` | `extensor_digitorum_longus` | 0.83 | 2.6% | 1.9% |
| `extensor_digitorum_longus` | `fibularis_longus` | 0.48 | 1.1% | 0.7% |
| `tibia` | `tibialis_posterior` | 0.45 | 0.3% | 0.8% |
| `soleus` | `tibialis_posterior` | 0.23 | 0.1% | 0.4% |
| `fibula` | `soleus` | 0.22 | 0.7% | 0.1% |
| `fibula` | `tibialis_posterior` | 0.19 | 0.6% | 0.3% |
| `tibialis_anterior` | `tibialis_posterior` | 0.09 | 0.1% | 0.2% |
| `tibia` | `soleus` | 0.09 | 0.1% | 0.0% |
| `soleus` | `fibularis_brevis` | 0.06 | 0.0% | 0.4% |
| `extensor_digitorum_longus` | `fibularis_brevis` | 0.02 | 0.0% | 0.1% |
