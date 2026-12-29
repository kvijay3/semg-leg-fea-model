"""Muscle fibre direction assignment for anisotropic conductivity tensors.

Stage 1: assigns a unit fibre direction vector f at every muscle tetrahedron centroid.
  - Default mode ("axial"): f = (0, 0, +1) aligned with the proximal leg shaft (+Z).
  - Optional mode ("radial_pennate"): tilts f radially outward by pennation_angle_deg
    around the local circumferential tangent, enabling preliminary pennation sensitivity studies.

Stage 2 extension point: replace/override with per-muscle centreline tangent splines or
masked Laplace harmonic gradient fields inside each segmented muscle volume.
"""

from __future__ import annotations

import math
import numpy as np


def compute_muscle_fibre_vectors(
    centroids: np.ndarray,
    muscle_mask: np.ndarray,
    fibre_cfg: dict | None = None,
) -> np.ndarray:
    """Compute (N_cells, 3) unit fibre vectors (zero for non-muscle cells)."""
    n_cells = centroids.shape[0]
    fibres = np.zeros((n_cells, 3), dtype=np.float64)
    if not np.any(muscle_mask):
        return fibres

    cfg = fibre_cfg or {}
    mode = str(cfg.get("azimuth_mode", "axial")).lower()
    penn_deg = float(cfg.get("pennation_angle_deg", 0.0))
    penn_rad = math.radians(penn_deg)

    if mode == "axial" or abs(penn_deg) < 1e-12:
        fibres[muscle_mask, 2] = 1.0
    elif mode == "radial_pennate":
        mc = centroids[muscle_mask]
        r_xy = np.hypot(mc[:, 0], mc[:, 1])
        ux = np.where(r_xy > 1e-9, mc[:, 0] / r_xy, 1.0)
        uy = np.where(r_xy > 1e-9, mc[:, 1] / r_xy, 0.0)
        fibres[muscle_mask, 0] = math.sin(penn_rad) * ux
        fibres[muscle_mask, 1] = math.sin(penn_rad) * uy
        fibres[muscle_mask, 2] = math.cos(penn_rad)
    else:
        raise ValueError(f"Unknown muscle_fibres.azimuth_mode: '{mode}'")

    # Renormalize strictly on muscle cells
    norms = np.linalg.norm(fibres[muscle_mask], axis=1, keepdims=True)
    fibres[muscle_mask] = fibres[muscle_mask] / np.where(norms > 0, norms, 1.0)
    return fibres


def build_anisotropic_tensor(
    fibre_unit: np.ndarray,
    sigma_par: float,
    sigma_perp: float,
) -> np.ndarray:
    """Build symmetric 3x3 transversely isotropic conductivity tensor:
    sigma = sigma_perp * I + (sigma_par - sigma_perp) * (f outer f)
    """
    f = fibre_unit / np.linalg.norm(fibre_unit)
    return sigma_perp * np.eye(3, dtype=np.float64) + (sigma_par - sigma_perp) * np.outer(f, f)
