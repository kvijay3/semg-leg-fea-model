"""Stage 2 3D anisotropic volume conduction solver (per-muscle fibre tensors) & convergence."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meshio
import numpy as np

from src.config_loader import get_material_properties_at_freq
from src.solve_example import (
    _extract_electrode_top_faces,
    _tet_gradients_and_volumes,
    analytical_layered_slab_bipolar,
    assemble_stiffness_matrix,
    solve_dirichlet_neumann_cg,
)
from src.stage2_mesh import generate_stage2_mesh


def _build_stage2_conductivity_tensors(
    cell_regions: np.ndarray,
    fibres: np.ndarray,
    vol_tags: dict[str, int],
    mat_props: dict[str, dict[str, Any]],
    active_skin_model: str,
    active_muscle_model: str,
    muscle_names: set[str],
) -> np.ndarray:
    n_tet = len(cell_regions)
    eye = np.eye(3, dtype=np.float64)
    sigma_t = np.zeros((n_tet, 3, 3), dtype=np.float64)

    skin_s = float(mat_props[active_skin_model]["sigma_s_per_m"])
    fat_s = float(mat_props["fat_infiltrated"]["sigma_s_per_m"])
    conn_s = float(mat_props["connective_tissue_tendon"]["sigma_s_per_m"])
    bone_s = float(mat_props["bone_cortical"]["sigma_s_per_m"])
    gel_s = float(mat_props["electrode_gel"]["sigma_s_per_m"])
    metal_s = float(mat_props["electrode_metal"]["sigma_s_per_m"])
    back_s = float(mat_props["strip_backing"]["sigma_s_per_m"])
    m_info = mat_props[active_muscle_model]

    for name, tag in vol_tags.items():
        mask = cell_regions == tag
        if not np.any(mask):
            continue
        if name == "skin":
            sigma_t[mask] = skin_s * eye
        elif name == "subcutaneous_fat":
            sigma_t[mask] = fat_s * eye
        elif name == "connective_tissue":
            sigma_t[mask] = conn_s * eye
        elif name in ("tibia", "fibula", "femur", "patella"):
            sigma_t[mask] = bone_s * eye
        elif name == "strip_backing":
            sigma_t[mask] = back_s * eye
        elif name.startswith("electrode_gel_"):
            sigma_t[mask] = gel_s * eye
        elif name.startswith("electrode_metal_"):
            sigma_t[mask] = metal_s * eye
        elif name in muscle_names:
            if m_info["anisotropic"]:
                s_par = float(m_info["sigma_parallel_s_per_m"])
                s_perp = float(m_info["sigma_transverse_s_per_m"])
                fm = fibres[mask]
                # Defensive normalization
                fn = np.linalg.norm(fm, axis=1, keepdims=True)
                fm = np.where(fn > 1e-6, fm / np.where(fn > 1e-6, fn, 1.0), np.array([0.0, 0.0, 1.0]))
                ff = fm[:, :, None] * fm[:, None, :]
                sigma_t[mask] = s_perp * eye[None, :, :] + (s_par - s_perp) * ff
            else:
                sigma_t[mask] = float(m_info["sigma_s_per_m"]) * eye
        else:
            raise ValueError(f"Unmapped Stage 2 region '{name}'")
    return sigma_t


def _extract_metal_cap_faces(
    points: np.ndarray,
    tets: np.ndarray,
    cell_regions: np.ndarray,
    metal_tag: int,
    backing_tag: int | None,
    electrode_normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract the exact outer cap triangles of electrode_metal_i (shared with strip_backing
    and facing outward along electrode_normal)."""
    c4 = tets[:, :4]
    f_local = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]], dtype=np.int64)
    m_mask = cell_regions == metal_tag
    if not np.any(m_mask):
        raise ValueError(f"No tetrahedra for metal_tag={metal_tag}")

    m_faces = c4[m_mask][:, f_local].reshape(-1, 3)
    m_keys = np.sort(m_faces, axis=1)

    if backing_tag is not None and np.any(cell_regions == backing_tag):
        b_faces = c4[cell_regions == backing_tag][:, f_local].reshape(-1, 3)
        b_keys = np.sort(b_faces, axis=1)
        # Fast 64-bit hash key matching (nodes < 2^21)
        stride = np.int64(2_000_000)
        b_hash = b_keys[:, 0] * (stride * stride) + b_keys[:, 1] * stride + b_keys[:, 2]
        m_hash = m_keys[:, 0] * (stride * stride) + m_keys[:, 1] * stride + m_keys[:, 2]
        shared = np.isin(m_hash, b_hash)
        cand_faces = m_faces[shared]
    else:
        # Fallback: boundary faces of metal
        order = np.lexsort((m_keys[:, 2], m_keys[:, 1], m_keys[:, 0]))
        sk = m_keys[order]
        same = np.all(sk[1:] == sk[:-1], axis=1)
        starts = np.concatenate([[0], np.nonzero(~same)[0] + 1])
        ends = np.concatenate([np.nonzero(~same)[0] + 1, [len(sk)]])
        cand_faces = m_faces[order[starts[(ends - starts) == 1]]]

    p0, p1, p2 = points[cand_faces[:, 0]], points[cand_faces[:, 1]], points[cand_faces[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.where(areas[:, None] > 0, (2.0 * areas)[:, None], 1.0)
    # Keep ONLY outward cap faces (excludes side skirt touching backing!)
    cap_mask = (normals @ electrode_normal) > 0.55
    cap_tris = cand_faces[cap_mask]
    cap_areas = areas[cap_mask]
    if len(cap_tris) == 0:
        raise RuntimeError(f"Empty outer cap extracted for metal_tag={metal_tag}")
    return cap_tris, cap_areas, float(cap_areas.sum())


def run_stage2_solve(
    mesh_result: dict[str, Any],
    cfg: dict[str, Any],
    materials_cfg: dict[str, Any],
    solve_dir: str | Path,
    make_plots: bool = True,
) -> dict[str, Any]:
    solve_dir = Path(solve_dir)
    solve_dir.mkdir(parents=True, exist_ok=True)

    man = mesh_result["manifest"]
    pts = mesh_result["points"]
    tets = mesh_result["tets"]
    cell_regions = mesh_result["cell_regions"]
    fibres = mesh_result["fibres"]
    vol_tags = man["volume_physical_tags"]

    scfg = cfg["example_solve"]
    freq_hz = float(scfg["frequency_hz"])
    skin_model = str(scfg["active_skin_model"])
    muscle_model = str(scfg["active_muscle_model"])
    src_idx = int(scfg["source_electrode_index"])
    snk_idx = int(scfg["sink_electrode_index"])
    I_inj = float(scfg["injected_current_a"])

    mat_props = get_material_properties_at_freq(materials_cfg, freq_hz)
    muscle_names = {n for n, d in cfg["structures"].items() if d["kind"] == "muscle"}
    muscle_tags = [vol_tags[n] for n in muscle_names if n in vol_tags]

    grad_n, vols = _tet_gradients_and_volumes(pts, tets)
    sigma_t = _build_stage2_conductivity_tensors(
        cell_regions, fibres, vol_tags, mat_props, skin_model, muscle_model, muscle_names
    )
    K = assemble_stiffness_matrix(len(pts), tets, grad_n, vols, sigma_t)

    electrodes = {e["index"]: e for e in man["electrodes"]}
    e_src = electrodes[src_idx]
    e_snk = electrodes[snk_idx]
    back_tag = vol_tags.get("strip_backing")

    tris_src, areas_src, area_src = _extract_metal_cap_faces(
        pts, tets, cell_regions,
        vol_tags[f"electrode_metal_{src_idx}"], back_tag,
        np.array(e_src["normal_xyz"]),
    )
    tris_snk, areas_snk, area_snk = _extract_metal_cap_faces(
        pts, tets, cell_regions,
        vol_tags[f"electrode_metal_{snk_idx}"], back_tag,
        np.array(e_snk["normal_xyz"]),
    )

    rhs = np.zeros(len(pts), dtype=np.float64)
    for tri, a in zip(tris_src, areas_src):
        rhs[tri] += (I_inj / area_src) * (a / 3.0)
    for tri, a in zip(tris_snk, areas_snk):
        rhs[tri] += (-I_inj / area_snk) * (a / 3.0)

    far_idx = int(np.argmin(pts[:, 2]))
    phi, iters, rel_res = solve_dirichlet_neumann_cg(
        K, rhs,
        dirichlet_nodes=np.array([far_idx], dtype=np.int64),
        dirichlet_vals=np.array([0.0], dtype=np.float64),
        tol=float(scfg.get("cg_tol", 1e-9)),
        max_iter=int(scfg.get("cg_max_iter", 4000)),
    )

    src_nodes = np.unique(tris_src)
    snk_nodes = np.unique(tris_snk)
    v_mid = 0.5 * (float(np.mean(phi[src_nodes])) + float(np.mean(phi[snk_nodes])))
    phi -= v_mid
    v_src = float(np.mean(phi[src_nodes]))
    v_snk = float(np.mean(phi[snk_nodes]))
    delta_v = v_src - v_snk
    resistance_ohm = delta_v / I_inj

    c4 = tets[:, :4]
    E_field = -np.einsum("ei,eia->ea", phi[c4], grad_n)
    J_field = np.einsum("eab,eb->ea", sigma_t, E_field)
    J_mag = np.linalg.norm(J_field, axis=1)
    E_mag = np.linalg.norm(E_field, axis=1)
    p_dens = np.einsum("ea,ea->e", E_field, J_field)
    p_vol = float(np.sum(p_dens * vols))
    p_in = float(I_inj * delta_v)
    p_err = abs(p_vol - p_in) / max(p_in, 1e-18)

    centroids = pts[c4].mean(axis=1)
    per_region_stats = {}
    for name, tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
        mask = cell_regions == tag
        if not np.any(mask):
            continue
        rp = float(np.sum(p_dens[mask] * vols[mask]))
        per_region_stats[name] = {
            "max_J_A_per_m2": float(J_mag[mask].max()),
            "mean_J_A_per_m2": float(np.sum(J_mag[mask] * vols[mask]) / np.sum(vols[mask])),
            "max_E_V_per_m": float(E_mag[mask].max()),
            "power_W": rp,
            "power_fraction_pct": float(100.0 * rp / max(p_vol, 1e-18)),
        }

    # Subsurface ROI inside all muscles beneath electrode pair midpoint
    mid_skin = 0.5 * (np.array(e_src["skin_center_xyz_m"]) + np.array(e_snk["skin_center_xyz_m"]))
    mid_n = 0.5 * (np.array(e_src["normal_xyz"]) + np.array(e_snk["normal_xyz"]))
    mid_n /= np.linalg.norm(mid_n)
    t_skin = float(cfg["envelopes"]["skin_thickness_m"])
    t_fat = float(cfg["envelopes"]["fat_thickness_m"])
    roi_pt = mid_skin - (t_skin + t_fat + 0.006) * mid_n
    all_musc_mask = np.isin(cell_regions, muscle_tags)
    roi_mask = all_musc_mask & (np.linalg.norm(centroids - roi_pt[None, :], axis=1) <= 0.008)
    roi_mean_J = float(np.sum(J_mag[roi_mask] * vols[roi_mask]) / np.sum(vols[roi_mask])) if np.any(roi_mask) else 0.0

    # Analytical 3-layer slab comparison along strip axis
    skin_s = float(mat_props[skin_model]["sigma_s_per_m"])
    fat_s = float(mat_props["fat_infiltrated"]["sigma_s_per_m"])
    m_info = mat_props[muscle_model]
    sm_perp = float(m_info["sigma_transverse_s_per_m"]) if m_info["anisotropic"] else float(m_info["sigma_s_per_m"])
    sm_par = float(m_info["sigma_parallel_s_per_m"]) if m_info["anisotropic"] else float(m_info["sigma_s_per_m"])
    pitch = float(cfg["electrode_strip"]["pitch_m"])
    e_rad = math.sqrt(0.5 * (area_src + area_snk) / math.pi)
    d_line = np.linspace(-0.045, 0.045, 37)
    axis_vec = np.array(e_snk["skin_center_xyz_m"]) - np.array(e_src["skin_center_xyz_m"])
    axis_vec /= np.linalg.norm(axis_vec)

    def _sample_phi(qpts: np.ndarray) -> np.ndarray:
        out = np.zeros(len(qpts))
        for i, q in enumerate(qpts):
            out[i] = phi[int(np.argmin(np.sum((pts - q[None, :]) ** 2, axis=1)))]
        return out

    phi_fem_skin = _sample_phi(mid_skin[None, :] + d_line[:, None] * axis_vec[None, :] - 0.0002 * mid_n[None, :])
    phi_fem_musc = _sample_phi(mid_skin[None, :] + d_line[:, None] * axis_vec[None, :] - (t_skin + t_fat + 0.005) * mid_n[None, :])
    phi_ana_skin = analytical_layered_slab_bipolar(d_line, 0.0002, t_skin, t_fat, skin_s, fat_s, sm_perp, sm_par, e_rad, pitch, I_inj)
    phi_ana_musc = analytical_layered_slab_bipolar(d_line, t_skin + t_fat + 0.005, t_skin, t_fat, skin_s, fat_s, sm_perp, sm_par, e_rad, pitch, I_inj)

    corr_skin = float(np.corrcoef(phi_fem_skin, phi_ana_skin)[0, 1])
    corr_musc = float(np.corrcoef(phi_fem_musc, phi_ana_musc)[0, 1])

    sol_vtu = solve_dir / "stage2_solution.vtu"
    meshio.write(
        str(sol_vtu),
        meshio.Mesh(
            points=pts,
            cells=[("tetra", c4)],
            point_data={"potential_V": phi},
            cell_data={
                "region_id": [cell_regions],
                "muscle_fibre": [fibres],
                "E_field_Vm": [E_field],
                "J_density_Am2": [J_field],
                "J_mag_Am2": [J_mag],
                "power_density_Wm3": [p_dens],
            },
        ),
        file_format="vtu",
    )

    results = {
        "frequency_hz": freq_hz,
        "active_skin_model": skin_model,
        "active_skin_sigma_S_per_m": skin_s,
        "active_muscle_model": muscle_model,
        "source_electrode": src_idx,
        "sink_electrode": snk_idx,
        "injected_current_A": I_inj,
        "source_top_area_m2": area_src,
        "sink_top_area_m2": area_snk,
        "delta_V": delta_v,
        "bipolar_resistance_ohm": resistance_ohm,
        "cg_iterations": iters,
        "cg_rel_residual": rel_res,
        "power_balance_rel_error": float(p_err),
        "muscle_roi_mean_J_A_per_m2": roi_mean_J,
        "muscle_max_J_A_per_m2": float(J_mag[all_musc_mask].max()),
        "analytical_layered_slab_comparison": {
            "skin_profile_pearson_r": corr_skin,
            "muscle_5mm_profile_pearson_r": corr_musc,
            "d_line_m": d_line.tolist(),
            "phi_fem_skin_V": phi_fem_skin.tolist(),
            "phi_ana_skin_V": phi_ana_skin.tolist(),
            "phi_fem_muscle_5mm_V": phi_fem_musc.tolist(),
            "phi_ana_muscle_5mm_V": phi_ana_musc.tolist(),
        },
        "per_region_summary": per_region_stats,
        "solution_vtu": str(sol_vtu),
    }

    with open(solve_dir / "example_solve_results.json", "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    if make_plots:
        _plot_stage2_solve(pts, c4, centroids, phi, J_mag, results, man, solve_dir / "solve_potential_and_current.png")
    return results


def _plot_stage2_solve(
    pts: np.ndarray,
    c4: np.ndarray,
    centroids: np.ndarray,
    phi: np.ndarray,
    J_mag: np.ndarray,
    results: dict[str, Any],
    man: dict[str, Any],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    comp = results["analytical_layered_slab_comparison"]
    d_line = np.array(comp["d_line_m"]) * 1e3
    th_deg = man["strip_placement"]["theta_deg"]
    z_strip = man["strip_placement"]["z_center_m"] * 1e3
    ang = math.radians(th_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    uc = centroids[:, 0] * ca + centroids[:, 1] * sa
    vc = -centroids[:, 0] * sa + centroids[:, 1] * ca
    zc = centroids[:, 2] * 1e3
    slab = np.abs(vc) < 0.004

    u_slab = uc[slab] * 1e3
    z_win = (zc[slab] >= z_strip - 58) & (zc[slab] <= z_strip + 58)
    u_max = float(np.max(u_slab[z_win])) if np.any(z_win) else 72.0
    u_lo = max(0.0, u_max - 58.0)
    u_hi = u_max + 4.0

    phi_c = phi[c4].mean(axis=1)
    vmax = float(np.percentile(np.abs(phi_c[slab][z_win]), 99.5)) if np.any(z_win) else float(np.percentile(np.abs(phi_c[slab]), 99.5))
    ax = axes[0, 0]
    sc1 = ax.scatter(u_slab, zc[slab], c=phi_c[slab], s=7, cmap="coolwarm", vmin=-vmax, vmax=vmax, linewidths=0)
    ax.set_title(f"Potential $\\phi$ (V) — ΔV = {results['delta_V']:.2f} V\n(R = {results['bipolar_resistance_ohm']:.0f} Ω @ I = {results['injected_current_A']*1e3:.1f} mA)")
    ax.set_xlabel("Radial axis toward strip (mm)"); ax.set_ylabel("Proximal axis z (mm)")
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(z_strip - 58, z_strip + 58)
    plt.colorbar(sc1, ax=ax, label="Potential (V)")

    ax = axes[0, 1]
    sc2 = ax.scatter(u_slab, zc[slab], c=np.log10(np.maximum(J_mag[slab], 1e-4)), s=7, cmap="inferno", vmin=-2.0, vmax=1.5, linewidths=0)
    ax.set_title(f"Current density $\\log_{{10}}|J|$ (A/m²)\nMax in muscle: {results['muscle_max_J_A_per_m2']:.2f} A/m² | ROI mean: {results['muscle_roi_mean_J_A_per_m2']:.2f} A/m²")
    ax.set_xlabel("Radial axis toward strip (mm)"); ax.set_ylabel("Proximal axis z (mm)")
    ax.set_xlim(u_lo, u_hi); ax.set_ylim(z_strip - 58, z_strip + 58)
    plt.colorbar(sc2, ax=ax, label="log₁₀ |J| (A/m²)")

    ax = axes[1, 0]
    ax.plot(d_line, comp["phi_ana_skin_V"], "k--", lw=1.8, label="Analytical 3-layer slab (uniform flux)")
    ax.plot(d_line, comp["phi_fem_skin_V"], "o-", ms=3.5, lw=1.5, color="#d62728", label="Stage 2 Anatomical FEM (skin 0.2 mm)")
    ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
    ax.set_xlabel("Distance along strip from pair midpoint (mm)"); ax.set_ylabel("Potential (V)")
    ax.set_title(f"Skin Surface Potential (0.2 mm depth)\nPearson r = {comp['skin_profile_pearson_r']:.4f}")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.5)

    ax = axes[1, 1]
    fm = np.array(comp["phi_fem_muscle_5mm_V"]) * 1e3
    am = np.array(comp["phi_ana_muscle_5mm_V"]) * 1e3
    mid_i = len(d_line) // 2
    ax.plot(d_line, am - am[mid_i], "k--", lw=1.8, label="Analytical 3-layer slab (isotropic-eq.)")
    ax.plot(d_line, fm - fm[mid_i], "s-", ms=3.5, lw=1.5, color="#1f77b4", label="Stage 2 Anatomical FEM (per-muscle fibres)")
    ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
    ax.set_xlabel("Distance along strip from pair midpoint (mm)"); ax.set_ylabel("Potential rel. to midpoint (mV)")
    ax.set_title(f"Subsurface Muscle Potential (+5 mm into muscle)\nPearson r = {comp['muscle_5mm_profile_pearson_r']:.4f} | Offset = {fm[mid_i]:.2f} mV")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8.5)

    fig.suptitle(
        f"Stage 2 Anatomical Bipolar Solve ({man.get('model_name', 'right_leg')}) — {results['active_skin_model']} (σ={results['active_skin_sigma_S_per_m']:.4g} S/m), "
        f"{results['active_muscle_model']} @ {results['frequency_hz']:g} Hz",
        fontsize=11.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def run_stage2_convergence(
    cfg: dict[str, Any],
    anat: dict[str, Any],
    materials_cfg: dict[str, Any],
    qa_dir: str | Path,
    scales: list[float] | None = None,
) -> dict[str, Any]:
    qa_dir = Path(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    scales = scales or [0.75, 1.0, 1.25]

    levels = []
    with tempfile.TemporaryDirectory(prefix="leg2_conv_") as td:
        for s in scales:
            sub = Path(td) / f"s_{s:.2f}"
            mres = generate_stage2_mesh(cfg, anat, sub, res_scale=s, export_cad=False)
            sres = run_stage2_solve(mres, cfg, materials_cfg, sub / "solve", make_plots=False)
            man = mres["manifest"]
            levels.append({
                "res_scale": float(s),
                "n_nodes": int(man["n_nodes"]),
                "n_tets": int(man["n_tets"]),
                "bipolar_resistance_ohm": float(sres["bipolar_resistance_ohm"]),
                "muscle_roi_mean_J_A_per_m2": float(sres["muscle_roi_mean_J_A_per_m2"]),
                "muscle_max_J_A_per_m2": float(sres["muscle_max_J_A_per_m2"]),
                "power_balance_rel_error": float(sres["power_balance_rel_error"]),
                "mean_mean_ratio": float(man["quality_summary"]["mean_mean_ratio"]),
            })

    levels.sort(key=lambda r: r["n_tets"])
    ref_r = levels[-1]["bipolar_resistance_ohm"]
    ref_j = levels[-1]["muscle_roi_mean_J_A_per_m2"]
    for r in levels:
        r["rel_diff_R_vs_finest_pct"] = float(100.0 * (r["bipolar_resistance_ohm"] - ref_r) / ref_r)
        r["rel_diff_Jroi_vs_finest_pct"] = float(100.0 * (r["muscle_roi_mean_J_A_per_m2"] - ref_j) / max(ref_j, 1e-12))

    dr = abs(levels[-1]["bipolar_resistance_ohm"] - levels[-2]["bipolar_resistance_ohm"]) / ref_r * 100.0
    dj = abs(levels[-1]["muscle_roi_mean_J_A_per_m2"] - levels[-2]["muscle_roi_mean_J_A_per_m2"]) / max(ref_j, 1e-12) * 100.0
    rep = {
        "levels": levels,
        "finest_step_change_R_pct": float(dr),
        "finest_step_change_muscle_Jroi_pct": float(dj),
        "converged_under_5pct": bool(dr < 5.0 and dj < 5.0),
    }
    with open(qa_dir / "convergence_report.json", "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=2)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=160)
    dofs = [r["n_nodes"] for r in levels]
    axes[0].plot(dofs, [r["bipolar_resistance_ohm"] for r in levels], "o-", lw=2, color="#1f77b4")
    axes[0].set_title("Pair Resistance R (Ω)"); axes[0].set_xlabel("Nodes (DOFs)"); axes[0].grid(True, alpha=0.3)
    axes[1].plot(dofs, [r["muscle_roi_mean_J_A_per_m2"] for r in levels], "s-", lw=2, color="#2ca02c")
    axes[1].set_title("Muscle ROI Mean |J| (6 mm deep)"); axes[1].set_xlabel("Nodes (DOFs)"); axes[1].grid(True, alpha=0.3)
    axes[2].plot(dofs, [r["muscle_max_J_A_per_m2"] for r in levels], "^-", lw=2, color="#d62728")
    axes[2].set_title("Peak Muscle |J| (A/m²)"); axes[2].set_xlabel("Nodes (DOFs)"); axes[2].grid(True, alpha=0.3)
    fig.suptitle("Stage 2 Anatomical Mesh Convergence (Bipolar Electrode Pair)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(qa_dir / "qa_convergence.png", dpi=160)
    plt.close(fig)
    return rep
