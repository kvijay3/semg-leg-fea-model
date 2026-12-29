"""Diagnostic QA figures for Stage 1 geometry & tetrahedral mesh inspection."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


REGION_COLORS = {
    "skin": "#f4c29f",
    "subcutaneous_fat": "#f7dc6f",
    "muscle": "#c0392b",
    "tibia": "#d5dbdb",
    "fibula": "#aab7b8",
    "strip_backing": "#34495e",
    "electrode_gel": "#3498db",
    "electrode_metal": "#95a5a6",
}


def _color_for_region(name: str) -> str:
    if name in REGION_COLORS:
        return REGION_COLORS[name]
    if name.startswith("electrode_gel_"):
        return REGION_COLORS["electrode_gel"]
    if name.startswith("electrode_metal_"):
        return REGION_COLORS["electrode_metal"]
    return "#7f8c8d"


def plot_mesh_cross_sections(mesh_result: dict[str, Any], out_png: str | Path) -> None:
    """Plot transverse cross-section (with bones & layers), zoomed electrode strip, and axial view."""
    pts = mesh_result["points"]
    tets = mesh_result["tets"][:, :4]
    cell_regions = mesh_result["cell_regions"]
    man = mesh_result["manifest"]
    vol_tags = man["volume_physical_tags"]
    reg_by_id = {v: k for k, v in vol_tags.items()}
    centroids = pts[tets].mean(axis=1)

    z_strip = man["strip_placement"]["z_center_m"]
    th_deg = man["strip_placement"]["theta_deg"]
    e2 = man["electrodes"][min(1, len(man["electrodes"]) - 1)]
    z_slice = e2["z_center_m"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=160)

    # Panel 1: Full transverse XY cross-section through electrode 2
    ax = axes[0]
    xy_mask = np.abs(centroids[:, 2] - z_slice) < 0.004
    for name, pg_tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
        m = xy_mask & (cell_regions == pg_tag)
        if not np.any(m):
            continue
        ax.scatter(
            centroids[m, 0] * 1e3,
            centroids[m, 1] * 1e3,
            s=4,
            c=_color_for_region(name),
            linewidths=0,
            alpha=0.9,
        )
    ax.set_aspect("equal")
    ax.set_xlabel("X — Anterior (+X) / Posterior (-X) [mm]")
    ax.set_ylabel("Y — Medial (+Y) / Lateral (-Y) [mm]")
    ax.set_title(f"Transverse Cross-Section @ z = {z_slice*1e3:.1f} mm\n(Right leg, looking down from knee)")
    ax.axhline(0, color="gray", lw=0.4, alpha=0.4)
    ax.axvline(0, color="gray", lw=0.4, alpha=0.4)
    ax.grid(True, alpha=0.2)

    # Panel 2: Zoomed transverse view of conformal electrode strip on skin
    ax = axes[1]
    ex, ey = e2["skin_center_xyz_m"][0] * 1e3, e2["skin_center_xyz_m"][1] * 1e3
    zoom = 20.0
    xy_zoom = (
        (np.abs(centroids[:, 2] - z_slice) < 0.0025)
        & (np.abs(centroids[:, 0] * 1e3 - ex) < zoom)
        & (np.abs(centroids[:, 1] * 1e3 - ey) < zoom)
    )
    for name, pg_tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
        m = xy_zoom & (cell_regions == pg_tag)
        if not np.any(m):
            continue
        ax.scatter(
            centroids[m, 0] * 1e3,
            centroids[m, 1] * 1e3,
            s=10,
            c=_color_for_region(name),
            edgecolors="k",
            linewidths=0.1,
        )
    ax.set_aspect("equal")
    ax.set_xlim(ex - zoom, ex + zoom)
    ax.set_ylim(ey - zoom, ey + zoom)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax.set_title(f"Zoom: Conformal Strip @ θ = {e2['theta_deg']:.1f}°\n(Refined skin, gel, metal & backing)")
    ax.grid(True, alpha=0.2)

    # Panel 3: Longitudinal radial-Z slice through strip centerline showing all 4 electrodes
    ax = axes[2]
    ang = math.radians(th_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    u = centroids[:, 0] * ca + centroids[:, 1] * sa
    v = -centroids[:, 0] * sa + centroids[:, 1] * ca
    rz_mask = (np.abs(v) < 0.0025) & (u > 0.015) & (centroids[:, 2] > z_strip - 0.060) & (centroids[:, 2] < z_strip + 0.060)
    for name, pg_tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
        m = rz_mask & (cell_regions == pg_tag)
        if not np.any(m):
            continue
        ax.scatter(
            u[m] * 1e3,
            centroids[m, 2] * 1e3,
            s=9,
            c=_color_for_region(name),
            edgecolors="k",
            linewidths=0.08,
        )
    ax.set_xlabel("Radial distance along strip meridian (mm)")
    ax.set_ylabel("Proximal axis Z (mm)")
    ax.set_title(f"Longitudinal Strip Slice (z = {z_strip*1e3:.0f} mm, θ = {th_deg:.0f}°)\n({len(man['electrodes'])} conformal electrodes + backing)")
    ax.set_xlim(35, 62)
    ax.set_ylim((z_strip - 0.055) * 1e3, (z_strip + 0.055) * 1e3)
    ax.grid(True, alpha=0.2)

    legend_items = [
        Patch(facecolor=REGION_COLORS["skin"], edgecolor="k", lw=0.3, label="Skin"),
        Patch(facecolor=REGION_COLORS["subcutaneous_fat"], edgecolor="k", lw=0.3, label="Subcutaneous fat"),
        Patch(facecolor=REGION_COLORS["muscle"], edgecolor="k", lw=0.3, label="Muscle (anisotropic)"),
        Patch(facecolor=REGION_COLORS["tibia"], edgecolor="k", lw=0.3, label="Tibia"),
        Patch(facecolor=REGION_COLORS["fibula"], edgecolor="k", lw=0.3, label="Fibula"),
        Patch(facecolor=REGION_COLORS["electrode_gel"], edgecolor="k", lw=0.3, label="Electrode gel"),
        Patch(facecolor=REGION_COLORS["electrode_metal"], edgecolor="k", lw=0.3, label="Electrode metal"),
        Patch(facecolor=REGION_COLORS["strip_backing"], edgecolor="k", lw=0.3, label="Strip backing"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=8, fontsize=8.5, frameon=True)
    fig.suptitle(
        f"Stage 1 Conformal Tetrahedral Mesh — {man['n_nodes']:,} nodes, {man['n_tets']:,} tets (units: metres)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_mesh_quality(qa_result: dict[str, Any], sicn: np.ndarray, gamma: np.ndarray, out_png: str | Path) -> None:
    """Plot element quality histograms (SICN, gamma) and per-region element counts."""
    qr = qa_result["quality_report"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=160)

    axes[0].hist(sicn, bins=50, color="#2980b9", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].axvline(qr["sicn"]["min"], color="#c0392b", ls="--", lw=1.4, label=f"min={qr['sicn']['min']:.3f}")
    axes[0].axvline(qr["sicn"]["mean"], color="#27ae60", ls="--", lw=1.4, label=f"mean={qr['sicn']['mean']:.3f}")
    axes[0].set_title("Signed Inverse Condition Number (SICN)")
    axes[0].set_xlabel("SICN (1.0 = ideal equilateral tet)")
    axes[0].set_ylabel("Tetrahedra count")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    axes[1].hist(gamma, bins=50, color="#8e44ad", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].axvline(qr["gamma"]["min"], color="#c0392b", ls="--", lw=1.4, label=f"min={qr['gamma']['min']:.3f}")
    axes[1].axvline(qr["gamma"]["mean"], color="#27ae60", ls="--", lw=1.4, label=f"mean={qr['gamma']['mean']:.3f}")
    axes[1].set_title("Gmsh Gamma Shape Quality")
    axes[1].set_xlabel("gamma (r_in / r_circ normalized)")
    axes[1].set_ylabel("Tetrahedra count")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    # Bar chart of tetrahedra per region (group gel/metal counts nicely or show all)
    regs = list(qr["per_region"].keys())
    counts = [qr["per_region"][r]["n_tets"] for r in regs]
    colors = [_color_for_region(r) for r in regs]
    y_pos = np.arange(len(regs))
    axes[2].barh(y_pos, counts, color=colors, edgecolor="k", linewidth=0.3)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(regs, fontsize=7.5)
    axes[2].invert_yaxis()
    axes[2].set_xlabel("Tetrahedra count")
    axes[2].set_title("Element Distribution by Region")
    axes[2].grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        f"Stage 1 Mesh Quality Report — {qr['n_tets']:,} tets | {qr['n_inverted_tets_signed_vol']} inverted | "
        f"{qr['conformal_interfaces']['n_non_manifold_faces']} non-manifold faces",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
