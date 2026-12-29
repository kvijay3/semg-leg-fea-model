# Material Properties, Citations, and Fibre Direction Assignment

This document accompanies [`config/materials.yaml`](../config/materials.yaml) and the computed multi-frequency lookup table [`materials_table_semg.csv`](materials_table_semg.csv).

## 1. Primary Verified Sources

| Ref | Citation | Scope / Notes |
|---|---|---|
| `[G96]` | S. Gabriel, R. W. Lau, and C. Gabriel (1996). *"The dielectric properties of biological tissues: III. Parametric models for the dielectric spectrum of tissues."* Phys. Med. Biol. 41(11):2271–2293. Table 1 (p. 2291). | Exact 4-Cole-Cole parameters for `skin_dry`, `skin_wet`, `fat_infiltrated`, `fat_not_infiltrated`, `muscle`, `bone_cortical`, `bone_cancellous`, and `tendon`. |
| `[ITIS]` | IT'IS Foundation *Database for Thermal and Electromagnetic Parameters of Biological Tissues*, v4.2 (2023). Reference list refs [106–109, 140–143]. | Mirrors `[G96]` for frequency-dependent dielectric properties and cites `[G96]` + Gabriel et al. (2009) for low-frequency conductivity. |
| `[K25]` | *Estimating Human Fat and Muscle Conductivity From 100 Hz to 1 MHz Using Measurements and Modelling*, PMC11742663 (2025). | In vivo human forearm inverse FEA estimate of anisotropic skeletal muscle (< 10 kHz): $\sigma_\perp = 0.13$ S/m (95% CrI: 0.10–0.16), $\sigma_\parallel = 0.56$ S/m (95% CrI: 0.52–0.60). Fat estimate ~0.21 S/m at 10 kHz (wide CrI 0.12–0.31). |
| `[F04]` | Farina et al. analytical 4-layer cylinder parameters as reproduced in Halatsis et al. (2026), *emgforge*, arXiv:2609.17216v1, Table 2. | Classic sEMG analytical cylinder benchmark: $\sigma_{\text{skin}} = 1.0$ S/m (prepared/hydrated thin layer), $\sigma_{\text{fat}} = 0.04$ S/m, $\sigma_{m,\perp} = 0.10$ S/m, $\sigma_{m,\parallel} = 0.50$ S/m (5:1 ratio), $\sigma_{\text{bone}} = 0.02$ S/m. |
| `[P23]` | *JANUS: an open-source 3D printable perfusion bioreactor*, PMC10757336 (2023), Table 1. | Representative metallic/ITO electrode conductivity ($1.0 \times 10^6$ S/m) and insulating polymer backing (PET $\varepsilon_r = 3$; silicone/PDMS range ~2.7–3.0). |
| `[H25]` | Published ionic sEMG hydrogel electrode studies (e.g., ACS Biomater. Sci. Eng. 2023: 0.1–1.0 S/m; RSC Mater. Horiz. 2025/2026: 0.145–2.3 S/m). | Used to bracket the representative midpoint estimate ($\sigma_{\text{gel}} = 1.0$ S/m). **Replace with your vendor hydrogel datasheet value.** |

## 2. 4-Cole-Cole Model Evaluation

All `[G96]` tissue values in `materials_table_semg.csv` are evaluated programmatically by [`src/config_loader.py`](../src/config_loader.py) using Equation (4) of Gabriel et al. (1996):

$$\hat{\varepsilon}(\omega) = \varepsilon_\infty + \sum_{n=1}^{4} \frac{\Delta\varepsilon_n}{1 + (j\omega\tau_n)^{1-\alpha_n}} + \frac{\sigma_i}{j\omega\varepsilon_0}, \qquad \omega = 2\pi f, \quad \varepsilon_0 = 8.854187817 \times 10^{-12}\text{ F/m}$$

$$\varepsilon_r(f) = \operatorname{Re}\!\left[\hat{\varepsilon}(\omega)\right], \qquad \sigma(f) = -\omega\varepsilon_0 \operatorname{Im}\!\left[\hat{\varepsilon}(\omega)\right]$$

> **Important Low-Frequency Caveat (`[G96]` p. 2292):** Gabriel et al. explicitly note that predictions are high-confidence above 1 MHz, whereas below 1 MHz (and especially below 1 kHz, which covers the sEMG band of 10–500 Hz) the model represents a *"best estimate"* with uncertainty up to a factor of ~2 due to electrode polarization corrections and scarce human in vivo data.

## 3. Critical Sensitivity: Skin Conductivity (~2000× Literature Spread)

As documented in `emgforge` (`[F04]`, Table 2), **skin conductivity has the largest disagreement in the sEMG modelling literature**:
- Gabriel dry skin at 100 Hz: $\sigma = 2.00 \times 10^{-4}$ S/m
- Gabriel wet skin at 100 Hz: $\sigma = 4.61 \times 10^{-4}$ S/m
- Analytical prepared/hydrated thin-layer sEMG convention (`[F04]`): $\sigma = 1.0$ S/m

Because **skin is a separate conformal solid volume** in this model, the team can switch between `skin_dry`, `skin_wet`, and `skin_prepared_analytical` in `config/stage1_params.yaml` with **zero re-meshing**.

## 4. Quasi-Static Conductive vs. Displacement Current at sEMG Frequencies

At $f = 100$ Hz, the ratio of displacement admittivity $\omega\varepsilon_0\varepsilon_r$ to ionic conductivity $\sigma$ is:
- `muscle_isotropic_gabriel`: $\omega\varepsilon_0\varepsilon_r / \sigma \approx 0.052 / 0.267 \approx 0.19$ (~19% reactive)
- `skin_wet`: $\omega\varepsilon_0\varepsilon_r / \sigma \approx 2.52 \times 10^{-4} / 4.61 \times 10^{-4} \approx 0.55$ (~55% reactive)
- `fat_infiltrated`: $\omega\varepsilon_0\varepsilon_r / \sigma \approx 8.5 \times 10^{-4} / 0.0406 \approx 0.02$ (~2% reactive)

The starter example solver in `src/solve_example.py` solves the **purely conductive quasi-static Laplace problem** $\nabla\cdot(\boldsymbol{\sigma}\nabla\phi) = 0$ for clean comparison with DC/low-frequency analytical solutions. Both $\sigma$ and $\varepsilon_r$ are provided in `config/materials.yaml` and `materials_table_semg.csv` so FEniCSx / Elmer users can directly run complex-admittivity ($\boldsymbol{\sigma}^* = \boldsymbol{\sigma} + j\omega\varepsilon_0\varepsilon_r$) frequency-domain solves across 10–1000 Hz.

## 5. Items Explicitly Marked as Estimates (`is_estimate: true`)

1. **`connective_tissue_tendon`**: Gabriel's `Tendon` parameters are used as a proxy for Stage 2 intermuscular connective tissue / fascia (no separate intermuscular septum entry in `[G96]`).
2. **`muscle_anisotropic_in_vivo` and `muscle_anisotropic_farina` permittivity**: `[G96]` does not separate longitudinal vs. transverse $\varepsilon_r$ below 1 kHz; the isotropic `[G96]` muscle $\varepsilon_r$ is supplied as an estimate.
3. **`skin_prepared_analytical` permittivity**: $\varepsilon_r = 1000$ is an order-of-magnitude estimate accompanying the Farina $\sigma = 1.0$ S/m convention.
4. **`electrode_gel`**: $\sigma = 1.0$ S/m (midpoint of published sEMG hydrogels 0.027–2.3 S/m) and $\varepsilon_r = 80$ (aqueous estimate).
5. **`electrode_metal`**: $\sigma = 1.0 \times 10^6$ S/m (effectively equipotential relative to tissue).
6. **`strip_backing`**: $\sigma = 1.0 \times 10^{-12}$ S/m (numerically safe insulating polymer floor; real bulk PET/PDMS is lower) and $\varepsilon_r = 3.0$.

## 6. Muscle Fibre Direction Assignment

For every tetrahedron centroid in the `muscle` volume, [`src/fibre_directions.py`](../src/fibre_directions.py) assigns a unit fibre vector $\mathbf{f}_e$ and builds the symmetric $3\times 3$ transversely isotropic conductivity tensor:

$$\boldsymbol{\sigma}_e = \sigma_\perp \mathbf{I} + (\sigma_\parallel - \sigma_\perp)\,\mathbf{f}_e \mathbf{f}_e^\top$$

- **Stage 1 default (`azimuth_mode: "axial"`, `pennation_angle_deg: 0.0`)**: $\mathbf{f}_e = (0, 0, +1)^\top$, aligned with the proximal tibial shaft axis (`+Z`).
- **Stage 1 optional (`azimuth_mode: "radial_pennate"`)**: tilts $\mathbf{f}_e$ radially by `pennation_angle_deg` to test pennation sensitivity before Stage 2.
- **Stage 2 planned upgrade**: per-muscle fibre vector fields computed from each individual segmented muscle's centreline tangent spline or masked harmonic Laplace gradient $\nabla u / \|\nabla u\|$ (proximal tendon = 0, distal tendon = 1).

The cell-wise vector field `muscle_fibre` is stored directly inside `stage1.vtu` and `stage1_solution.vtu`.
