"""Diagnostic visualization plots for Stage 2 anatomical lower-leg FEA model."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh


STAGE2_COLORS = {
    "skin": "#f0b892",
    "subcutaneous_fat": "#f4d03f",
    "connective_tissue": "#d2b4de",
    "tibia": "#e5e8e8",
    "fibula": "#99a3a4",
    "femur": "#f2f4f4",
    "patella": "#d5dbdb",
    "gastrocnemius_medial": "#c0392b",
    "gastrocnemius_lateral": "#e74c3c",
    "soleus": "#922b21",
    "tibialis_anterior": "#2e86c1",
    "extensor_digitorum_longus": "#5dade2",
    "fibularis_longus": "#27ae60",
    "fibularis_brevis": "#7dcea0",
    "tibialis_posterior": "#d35400",
    "rectus_femoris": "#1f618d",
    "vastus_lateralis": "#2980b9",
    "vastus_medialis": "#5499c7",
    "vastus_intermedius": "#7fb3d5",
    "biceps_femoris_long": "#a93226",
    "biceps_femoris_short": "#cb4335",
    "semitendinosus": "#ec7063",
    "semimembranosus": "#7b241c",
    "sartorius": "#8e44ad",
    "gracilis": "#af7ac5",
    "popliteus": "#e67e22",
    "strip_backing": "#2c3e50",
    "electrode_gel": "#3498db",
    "electrode_metal": "#cfd8dc",
}


def _color(name: str) -> str:
    if name in STAGE2_COLORS:
        return STAGE2_COLORS[name]
    if name.startswith("electrode_gel_"):
        return STAGE2_COLORS["electrode_gel"]
    if name.startswith("electrode_metal_"):
        return STAGE2_COLORS["electrode_metal"]
    return "#7f8c8d"


def plot_stage2_cross_sections(mesh_result: dict[str, Any], out_png: str | Path) -> None:
    """Plot transverse slices (adapts for lower leg vs full leg around knee) + strip zoom."""
    pts = mesh_result["points"]
    tets = mesh_result["tets"][:, :4]
    regs = mesh_result["cell_regions"]
    man = mesh_result["manifest"]
    vol_tags = man["volume_physical_tags"]
    centroids = pts[tets].mean(axis=1)

    z_strip = man["strip_placement"]["z_center_m"]
    th_deg = man["strip_placement"]["theta_deg"]
    z_max = float(pts[:, 2].max())
    is_full_knee = z_max > 0.40

    if is_full_knee:
        slice_zs = [0.060, 0.180, 0.325, 0.500]
        titles = [
            "Distal Calf (z = 60 mm)",
            "Mid-Calf (z = 180 mm)",
            "Knee Joint (z = 325 mm)",
            "Mid-Thigh (z = 500 mm)",
        ]
        n_trans = 4
        xy_lim = float(np.ceil(max(np.abs(pts[:, 0]).max(), np.abs(pts[:, 1]).max()) * 1e3 / 5.0) * 5.0) + 5.0
        fig, axes = plt.subplots(1, 5, figsize=(23.0, 5.6), dpi=160)
    else:
        slice_zs = [0.060, 0.145, z_strip]
        titles = ["Distal (z = 60 mm)", "Mid-calf (z = 145 mm)", f"Strip level (z = {z_strip*1e3:.0f} mm)"]
        n_trans = 3
        xy_lim = 78.0
        fig, axes = plt.subplots(1, 4, figsize=(19.5, 5.4), dpi=160)

    for ax, zs, ttl in zip(axes[:n_trans], slice_zs, titles):
        mask = np.abs(centroids[:, 2] - zs) < 0.0045
        for name, tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
            m = mask & (regs == tag)
            if not np.any(m):
                continue
            ax.scatter(centroids[m, 0] * 1e3, centroids[m, 1] * 1e3, s=4.5, c=_color(name), linewidths=0)
        ax.set_aspect("equal")
        ax.set_xlim(-xy_lim, xy_lim); ax.set_ylim(-xy_lim, xy_lim)
        ax.set_xlabel("X Ant (+)/Post (−) [mm]", fontsize=8)
        ax.set_ylabel("Y Med (+)/Lat (−) [mm]", fontsize=8)
        ax.set_title(ttl, fontsize=9.5, fontweight="bold")
        ax.axhline(0, color="gray", lw=0.4, alpha=0.35)
        ax.axvline(0, color="gray", lw=0.4, alpha=0.35)
        ax.grid(True, alpha=0.18)

    # Final panel: Longitudinal radial-Z slice through electrode strip centerline
    ax = axes[n_trans]
    ang = math.radians(th_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    u = centroids[:, 0] * ca + centroids[:, 1] * sa
    v = -centroids[:, 0] * sa + centroids[:, 1] * ca
    rz = (np.abs(v) < 0.004) & (u > 0.020) & (centroids[:, 2] > z_strip - 0.060) & (centroids[:, 2] < z_strip + 0.060)
    if np.any(rz):
        u_max = float(u[rz].max()) * 1e3
        u_lo = max(15.0, u_max - 50.0)
        u_hi = u_max + 4.0
    else:
        u_lo, u_hi = 20.0, 80.0
    for name, tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
        m = rz & (regs == tag)
        if not np.any(m):
            continue
        ax.scatter(u[m] * 1e3, centroids[m, 2] * 1e3, s=9, c=_color(name), edgecolors="k", linewidths=0.06)
    ax.set_xlabel("Radial axis along strip meridian (mm)", fontsize=8)
    ax.set_ylabel("Proximal Z (mm)", fontsize=8)
    ax.set_title(f"Strip Zoom (z = {z_strip*1e3:.0f} mm, θ = {th_deg:.0f}°)\nSkin + Gel + Metal + Backing", fontsize=9.5, fontweight="bold")
    ax.set_xlim(u_lo, u_hi)
    ax.set_ylim((z_strip - 0.056) * 1e3, (z_strip + 0.056) * 1e3)
    ax.grid(True, alpha=0.2)

    legend_candidates = [
        ("skin", "Skin"), ("subcutaneous_fat", "Fat"), ("connective_tissue", "Connective"),
        ("tibia", "Tibia"), ("fibula", "Fibula"), ("femur", "Femur"), ("patella", "Patella"),
        ("gastrocnemius_medial", "Gastroc Med"), ("gastrocnemius_lateral", "Gastroc Lat"),
        ("soleus", "Soleus"), ("tibialis_anterior", "Tibialis Ant"),
        ("extensor_digitorum_longus", "EDL"), ("fibularis_longus", "Fibularis Long"),
        ("fibularis_brevis", "Fibularis Brev"), ("tibialis_posterior", "Tibialis Post"),
        ("popliteus", "Popliteus"), ("rectus_femoris", "Rectus Fem"),
        ("vastus_lateralis", "Vastus Lat"), ("vastus_medialis", "Vastus Med"),
        ("vastus_intermedius", "Vastus Int"), ("biceps_femoris_long", "Biceps Fem L"),
        ("biceps_femoris_short", "Biceps Fem S"), ("semitendinosus", "Semitend"),
        ("semimembranosus", "Semimemb"), ("sartorius", "Sartorius"), ("gracilis", "Gracilis"),
        ("electrode_gel", "Gel"), ("electrode_metal", "Metal"), ("strip_backing", "Backing"),
    ]
    present = set(vol_tags.keys())
    legend_keys = [
        (k, lbl) for k, lbl in legend_candidates
        if k in present or (k == "electrode_gel" and any(p.startswith("electrode_gel_") for p in present))
        or (k == "electrode_metal" and any(p.startswith("electrode_metal_") for p in present))
    ]
    handles = [Patch(facecolor=STAGE2_COLORS[k], edgecolor="k", lw=0.3, label=lbl) for k, lbl in legend_keys]
    ncol = 10 if len(handles) > 18 else 8
    bot = 0.13 if len(handles) > 18 else 0.09
    fig.legend(handles=handles, loc="lower center", ncol=ncol, fontsize=7.3, frameon=True)
    title_lbl = "Full Right Leg Around Knee" if is_full_knee else "Right Lower Leg"
    fig.suptitle(
        f"Stage 2 BodyParts3D {title_lbl} Conformal Mesh — {man['n_nodes']:,} nodes, {man['n_tets']:,} tets (units: m)",
        fontsize=11.8, fontweight="bold",
    )
    fig.tight_layout(rect=[0, bot, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_stage2_3d_overview(
    anat: dict[str, Any],
    mesh_result: dict[str, Any],
    out_png: str | Path,
) -> None:
    """Render 3D anatomical overview: all extracted muscles + bones + real strip STLs."""
    L_m = float(anat["length_m"])
    is_full_knee = L_m > 0.40
    fig = plt.figure(figsize=(16.5, 7.6) if is_full_knee else (15.5, 6.4), dpi=160)
    man = mesh_result["manifest"]
    stl_dir = Path(man["exports"]["stl"]["skin"]).parent if "skin" in man["exports"]["stl"] else None
    light = np.array([0.4, 0.25, 0.85]); light /= np.linalg.norm(light)

    def _add_mesh(ax, tm: trimesh.Trimesh, col: str, alpha: float, zo: int, clip_z: tuple[float, float] | None = None) -> np.ndarray | None:
        tris = tm.triangles
        norms = tm.face_normals
        if clip_z is not None:
            zc = tm.triangles_center[:, 2]
            keep = (zc >= clip_z[0]) & (zc <= clip_z[1])
            tris = tris[keep]; norms = norms[keep]
        if len(tris) == 0:
            return None
        tris_mm = tris * 1e3
        base = np.array(matplotlib.colors.to_rgb(col))
        intensity = 0.58 + 0.42 * np.clip(np.abs(norms @ light), 0, 1)
        fcols = np.clip(base[None, :] * intensity[:, None], 0, 1)
        ax.add_collection3d(Poly3DCollection(tris_mm, facecolors=fcols, edgecolor="none", alpha=alpha, zorder=zo))
        return tris_mm.reshape(-1, 3)

    def _add_stl(ax, path: Path, col: str, alpha: float, zo: int) -> np.ndarray | None:
        if not path.exists():
            return None
        return _add_mesh(ax, trimesh.load_mesh(str(path), force="mesh"), col, alpha, zo)

    aligned = anat["aligned_meshes"]
    z_lim = (0.0, L_m)
    bones = {"tibia", "fibula", "femur", "patella"}
    anat_parts = [(n, 1.0 if n in bones else 0.95, 4 if n in bones else 5) for n in aligned.keys()]

    # Compute tight 3D bounds from clipped vertices
    all_xy = []
    for name in aligned:
        tm = aligned[name]
        zc = tm.triangles_center[:, 2]
        keep = (zc >= z_lim[0]) & (zc <= z_lim[1])
        if np.any(keep):
            all_xy.append(tm.triangles[keep].reshape(-1, 3)[:, :2] * 1e3)
    if all_xy:
        p_xy = np.vstack(all_xy)
        xy_span = float(max(np.abs(p_xy[:, 0]).max(), np.abs(p_xy[:, 1]).max())) + 12.0
    else:
        xy_span = 80.0
    z_top_mm = float(np.ceil(L_m * 1e3 / 10.0) * 10.0) + 10.0

    # Panel 1: Posterior-medial view
    ax1 = fig.add_subplot(131, projection="3d", computed_zorder=False)
    for name, alpha, zo in anat_parts:
        _add_mesh(ax1, aligned[name], _color(name), alpha, zo, clip_z=z_lim)
    if stl_dir:
        _add_stl(ax1, stl_dir / "strip_backing.stl", "#2c3e50", 1.0, 10)
        for ei in range(1, 10):
            p = stl_dir / f"electrode_metal_{ei}.stl"
            if p.exists():
                _add_stl(ax1, p, "#cfd8dc", 1.0, 12)
    ax1.set_xlim(-xy_span, xy_span); ax1.set_ylim(-xy_span, xy_span); ax1.set_zlim(0, z_top_mm)
    ax1.set_box_aspect((2 * xy_span, 2 * xy_span, z_top_mm))
    ax1.view_init(elev=14, azim=150)
    p1_ttl = "Posterior-Medial View\n(Hamstrings, Gastroc, Soleus + Strip)" if is_full_knee else "Posterior-Medial View\n(Gastroc, Soleus + Conforming Strip)"
    ax1.set_title(p1_ttl, fontsize=9.5, fontweight="bold")
    ax1.set_xlabel("X (mm)", fontsize=7.5); ax1.set_ylabel("Y (mm)", fontsize=7.5); ax1.set_zlabel("Z (mm)", fontsize=7.5)
    ax1.tick_params(labelsize=6.5)

    # Panel 2: Anterior-lateral view
    ax2 = fig.add_subplot(132, projection="3d", computed_zorder=False)
    for name, alpha, zo in anat_parts:
        _add_mesh(ax2, aligned[name], _color(name), alpha, zo, clip_z=z_lim)
    if stl_dir:
        _add_stl(ax2, stl_dir / "strip_backing.stl", "#2c3e50", 1.0, 10)
        for ei in range(1, 10):
            p = stl_dir / f"electrode_metal_{ei}.stl"
            if p.exists():
                _add_stl(ax2, p, "#cfd8dc", 1.0, 12)
    ax2.set_xlim(-xy_span, xy_span); ax2.set_ylim(-xy_span, xy_span); ax2.set_zlim(0, z_top_mm)
    ax2.set_box_aspect((2 * xy_span, 2 * xy_span, z_top_mm))
    ax2.view_init(elev=14, azim=-35)
    p2_ttl = "Anterior-Lateral View\n(Femur, Patella, Tibia, Fibula, Quads, TA)" if is_full_knee else "Anterior-Lateral View\n(Tibia, Fibula, TA, EDL, Fibularis L/B)"
    ax2.set_title(p2_ttl, fontsize=9.5, fontweight="bold")
    ax2.set_xlabel("X (mm)", fontsize=7.5); ax2.set_ylabel("Y (mm)", fontsize=7.5); ax2.set_zlabel("Z (mm)", fontsize=7.5)
    ax2.tick_params(labelsize=6.5)

    # Panel 3: Close-up of conforming electrode strip STL (or knee zoom if full-knee? Keep strip STL!)
    ax3 = fig.add_subplot(133, projection="3d", computed_zorder=False)
    pts_s = []
    if stl_dir:
        ps = _add_stl(ax3, stl_dir / "strip_backing.stl", "#2c3e50", 1.0, 10)
        if ps is not None: pts_s.append(ps)
        for ei in range(1, 10):
            pg = stl_dir / f"electrode_gel_{ei}.stl"
            if pg.exists():
                p = _add_stl(ax3, pg, "#3498db", 1.0, 12)
                if p is not None: pts_s.append(p)
    if pts_s:
        allp = np.vstack(pts_s)
        lo, hi = allp.min(axis=0), allp.max(axis=0)
        c = 0.5 * (lo + hi); sp = max(hi - lo) * 0.55
        ax3.set_xlim(c[0] - sp, c[0] + sp); ax3.set_ylim(c[1] - sp, c[1] + sp); ax3.set_zlim(c[2] - sp, c[2] + sp)
        ax3.set_box_aspect((1, 1, 1))
    th_deg = man["strip_placement"]["theta_deg"]
    ax3.view_init(elev=14, azim=(th_deg + 180.0) % 360.0)
    ax3.set_title(f"Conforming Strip STL (Gel Side)\n(z = {man['strip_placement']['z_center_m']*1e3:.0f} mm, θ = {th_deg:.0f}°)", fontsize=9.5, fontweight="bold")
    ax3.set_xlabel("X (mm)", fontsize=7.5); ax3.set_ylabel("Y (mm)", fontsize=7.5); ax3.set_zlabel("Z (mm)", fontsize=7.5)
    ax3.tick_params(labelsize=6.5)

    legend_candidates = [
        ("tibia", "Tibia"), ("fibula", "Fibula"), ("femur", "Femur"), ("patella", "Patella"),
        ("gastrocnemius_medial", "Gastroc Med"), ("gastrocnemius_lateral", "Gastroc Lat"),
        ("soleus", "Soleus"), ("tibialis_anterior", "Tibialis Ant"),
        ("extensor_digitorum_longus", "EDL"), ("fibularis_longus", "Fibularis Long"),
        ("fibularis_brevis", "Fibularis Brev"), ("tibialis_posterior", "Tibialis Post"),
        ("popliteus", "Popliteus"), ("rectus_femoris", "Rectus Fem"),
        ("vastus_lateralis", "Vastus Lat"), ("vastus_medialis", "Vastus Med"),
        ("vastus_intermedius", "Vastus Int"), ("biceps_femoris_long", "Biceps Fem L"),
        ("biceps_femoris_short", "Biceps Fem S"), ("semitendinosus", "Semitend"),
        ("semimembranosus", "Semimemb"), ("sartorius", "Sartorius"), ("gracilis", "Gracilis"),
        ("electrode_gel", "Gel"), ("strip_backing", "Backing"),
    ]
    legend_keys = [(k, l) for k, l in legend_candidates if k in aligned or k in ("electrode_gel", "strip_backing")]
    ncol = 9 if len(legend_keys) > 14 else 6
    bot = 0.11 if len(legend_keys) > 14 else 0.08
    fig.legend(handles=[Patch(facecolor=STAGE2_COLORS[k], edgecolor="k", lw=0.3, label=l) for k, l in legend_keys],
               loc="lower center", ncol=ncol, fontsize=7.5, frameon=True)
    title_lbl = "Full Right Leg Around Knee (575 mm)" if is_full_knee else "Right Lower Leg"
    fig.suptitle(f"Stage 2 BodyParts3D {title_lbl} — 3D Anatomical Geometry & Strip (CC BY 4.0)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, bot, 1, 0.94])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def plot_stage2_quality_and_overlaps(
    mesh_result: dict[str, Any],
    anat: dict[str, Any],
    qa_dir: str | Path,
) -> None:
    qa_dir = Path(qa_dir)
    man = mesh_result["manifest"]
    mr = mesh_result["mean_ratio"]
    qs = man["quality_summary"]
    regs = list(man["per_region"].keys())
    h_q = max(4.8, 0.21 * len(regs))

    # Quality histogram + region tet counts
    fig, axes = plt.subplots(1, 2, figsize=(13.8, h_q), dpi=160)
    axes[0].hist(mr, bins=50, color="#2980b9", alpha=0.85, edgecolor="white", lw=0.3)
    axes[0].axvline(qs["min_mean_ratio"], color="#c0392b", ls="--", lw=1.4, label=f"min={qs['min_mean_ratio']:.3f}")
    axes[0].axvline(qs["mean_mean_ratio"], color="#27ae60", ls="--", lw=1.4, label=f"mean={qs['mean_mean_ratio']:.3f}")
    axes[0].set_title("Tetrahedral Mean-Ratio Quality")
    axes[0].set_xlabel("Mean-ratio quality (1.0 = ideal equilateral tet)")
    axes[0].set_ylabel("Tetrahedra count"); axes[0].legend(); axes[0].grid(True, alpha=0.25)

    counts = [man["per_region"][r]["n_tets"] for r in regs]
    axes[1].barh(np.arange(len(regs)), counts, color=[_color(r) for r in regs], edgecolor="k", lw=0.25)
    axes[1].set_yticks(np.arange(len(regs))); axes[1].set_yticklabels(regs, fontsize=6.8)
    axes[1].invert_yaxis(); axes[1].set_xlabel("Tetrahedra count"); axes[1].set_title("Elements per Region")
    axes[1].grid(True, axis="x", alpha=0.25)

    fig.suptitle(
        f"Stage 2 Mesh Quality — {man['n_tets']:,} tets | {qs['n_inverted_tets']} inverted | "
        f"{man['conformal_interfaces']['n_non_manifold_faces']} non-manifold faces",
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(qa_dir / "qa_mesh_quality.png", dpi=160)
    plt.close(fig)

    # Overlap alteration log visual bar chart
    alts = anat["alterations_log"]["per_shape_alterations"]
    n_pairs = anat["alterations_log"]["n_raw_overlapping_pairs"]
    snames = list(alts.keys())
    rem_pct = [alts[n]["removed_pct"] for n in snames]
    max_sh = [alts[n]["max_boundary_shift_mm"] for n in snames]
    h_ov = max(4.6, 0.27 * len(snames))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, h_ov), dpi=160)
    y = np.arange(len(snames))
    axes[0].barh(y, rem_pct, color=[_color(n) for n in snames], edgecolor="k", lw=0.3)
    axes[0].set_yticks(y); axes[0].set_yticklabels(snames, fontsize=7.6); axes[0].invert_yaxis()
    axes[0].set_xlabel("Removed overlap volume (% of raw shape)")
    axes[0].set_title("Volume Altered to Remove Overlaps (%)")
    axes[0].grid(True, axis="x", alpha=0.25)

    axes[1].barh(y, max_sh, color=[_color(n) for n in snames], edgecolor="k", lw=0.3)
    axes[1].set_yticks(y); axes[1].set_yticklabels(snames, fontsize=7.6); axes[1].invert_yaxis()
    axes[1].set_xlabel("Max boundary shift inward (mm)")
    axes[1].set_title("Maximum Surface Alteration (mm)")
    axes[1].grid(True, axis="x", alpha=0.25)

    fig.suptitle(f"Stage 2 Anatomical Overlap Resolution — Full Alteration Summary ({n_pairs} raw pairs resolved)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(qa_dir / "qa_overlap_alterations.png", dpi=160)
    plt.close(fig)
