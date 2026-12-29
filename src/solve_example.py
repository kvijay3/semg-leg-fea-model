"""3D P1 tetrahedral quasi-static anisotropic volume conduction FEM solver & validation.

Solves:
    div( sigma(x) * grad(phi) ) = 0     in Omega
    -(sigma * grad(phi)) . n = J_n      on electrode_top faces (+I/A source, -I/A sink)
    (sigma * grad(phi)) . n = 0         on all other exterior boundaries (insulating air/cuts)

Uses vectorized element stiffness assembly and SciPy Sparse CG with Jacobi (diagonal)
preconditioning (with optional algebraic fallback). Zero external FEM dependency required.

Includes two independent analytical checks:
  1. Exact composite axial bar check on the actual Stage 1 mesh (verifies tensor rotation,
     volume integration, and solver accuracy to machine precision).
  2. Analytical 3-layer semi-infinite slab (skin / fat / anisotropic muscle) Hankel-transform
     solution for a finite bipolar circular disc electrode pair (validates realistic physics,
     depth decay, and apparent transfer resistance).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import meshio
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.special import j0, j1

from src.config_loader import get_material_properties_at_freq


def _extract_electrode_top_faces(
    points: np.ndarray,
    tets: np.ndarray,
    cell_regions: np.ndarray,
    metal_pg_tag: int,
    backing_pg_tag: int | None,
    electrode_normal: np.ndarray,
    gel_center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Identify the outer (top) boundary triangles of a metallic electrode volume.

    Returns (tri_node_indices [M, 3], tri_areas [M], total_area).
    """
    c4 = tets[:, :4]
    f_local = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    metal_mask = cell_regions == metal_pg_tag
    if not np.any(metal_mask):
        raise ValueError(f"No tetrahedra found for electrode metal tag {metal_pg_tag}.")

    m_tets = c4[metal_mask]
    m_faces = np.sort(m_tets[:, f_local].reshape(-1, 3), axis=1)

    # Keep only faces belonging to metal boundary (multiplicity == 1 within metal)
    order = np.lexsort((m_faces[:, 2], m_faces[:, 1], m_faces[:, 0]))
    sf = m_faces[order]
    same = np.all(sf[1:] == sf[:-1], axis=1)
    starts = np.concatenate([[0], np.nonzero(~same)[0] + 1])
    ends = np.concatenate([np.nonzero(~same)[0] + 1, [len(sf)]])
    counts = ends - starts
    bdry_faces = sf[starts[counts == 1]]

    # Select faces whose outward normal aligns with electrode outward normal (> 0.7)
    # and whose centroid is on the outer side of the metal plate
    p0 = points[bdry_faces[:, 0]]
    p1 = points[bdry_faces[:, 1]]
    p2 = points[bdry_faces[:, 2]]
    centers = (p0 + p1 + p2) / 3.0
    cross = np.cross(p1 - p0, p2 - p0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = cross / np.where(areas[:, None] > 0, (2.0 * areas)[:, None], 1.0)

    # Orient normals away from gel center
    dot_out = np.einsum("ij,j->i", centers - gel_center[None, :], electrode_normal)
    # Compute projection of face center along electrode normal
    proj_vals = dot_out
    # Outer face sits at max normal distance from gel center
    p_thresh = np.max(proj_vals) - 0.15 * (np.max(proj_vals) - np.min(proj_vals))
    aligned = np.abs(np.einsum("ij,j->i", normals, electrode_normal)) > 0.75
    top_mask = aligned & (proj_vals >= p_thresh)

    if not np.any(top_mask):
        # Fallback: faces shared with backing (if present)
        raise RuntimeError(f"Failed to extract outer top face of electrode tag {metal_pg_tag}.")

    top_tris = bdry_faces[top_mask]
    top_areas = areas[top_mask]
    return top_tris, top_areas, float(top_areas.sum())


def _tet_gradients_and_volumes(
    points: np.ndarray, tets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute P1 linear shape-function gradients grad_N [N_tet, 4, 3] and volumes [N_tet]."""
    c4 = tets[:, :4]
    p0 = points[c4[:, 0]]
    p1 = points[c4[:, 1]]
    p2 = points[c4[:, 2]]
    p3 = points[c4[:, 3]]

    # Signed edge matrix columns: e1, e2, e3
    e1 = p1 - p0
    e2 = p2 - p0
    e3 = p3 - p0

    # Cross products give cofactors directly: detJ = e1 . (e2 x e3)
    c23 = np.cross(e2, e3)
    c31 = np.cross(e3, e1)
    c12 = np.cross(e1, e2)
    det_j = np.einsum("ij,ij->i", e1, c23)
    vols = np.abs(det_j) / 6.0

    inv_det = 1.0 / np.where(np.abs(det_j) > 1e-24, det_j, 1e-24)
    g1 = c23 * inv_det[:, None]
    g2 = c31 * inv_det[:, None]
    g3 = c12 * inv_det[:, None]
    g0 = -(g1 + g2 + g3)

    grad_n = np.stack([g0, g1, g2, g3], axis=1)  # (N_tet, 4, 3)
    return grad_n, vols


def _build_cell_conductivity_tensors(
    cell_regions: np.ndarray,
    fibres: np.ndarray,
    vol_tags: dict[str, int],
    mat_props: dict[str, dict[str, Any]],
    active_skin_model: str,
    active_muscle_model: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (sigma_tensors [N_tet, 3, 3], sigma_scalar_ref [N_tet])."""
    n_tet = len(cell_regions)
    eye = np.eye(3, dtype=np.float64)
    sigma_t = np.zeros((n_tet, 3, 3), dtype=np.float64)
    sigma_ref = np.zeros(n_tet, dtype=np.float64)

    skin_s = float(mat_props[active_skin_model]["sigma_s_per_m"])
    fat_s = float(mat_props["fat_infiltrated"]["sigma_s_per_m"])
    bone_s = float(mat_props["bone_cortical"]["sigma_s_per_m"])
    gel_s = float(mat_props["electrode_gel"]["sigma_s_per_m"])
    metal_s = float(mat_props["electrode_metal"]["sigma_s_per_m"])
    back_s = float(mat_props["strip_backing"]["sigma_s_per_m"])

    musc_info = mat_props[active_muscle_model]

    for name, tag in vol_tags.items():
        mask = cell_regions == tag
        if not np.any(mask):
            continue
        if name == "skin":
            sigma_t[mask] = skin_s * eye
            sigma_ref[mask] = skin_s
        elif name == "subcutaneous_fat":
            sigma_t[mask] = fat_s * eye
            sigma_ref[mask] = fat_s
        elif name in ("tibia", "fibula"):
            sigma_t[mask] = bone_s * eye
            sigma_ref[mask] = bone_s
        elif name == "strip_backing":
            sigma_t[mask] = back_s * eye
            sigma_ref[mask] = back_s
        elif name.startswith("electrode_gel_"):
            sigma_t[mask] = gel_s * eye
            sigma_ref[mask] = gel_s
        elif name.startswith("electrode_metal_"):
            sigma_t[mask] = metal_s * eye
            sigma_ref[mask] = metal_s
        elif name == "muscle":
            if musc_info["anisotropic"]:
                s_par = float(musc_info["sigma_parallel_s_per_m"])
                s_perp = float(musc_info["sigma_transverse_s_per_m"])
                fm = fibres[mask]
                # sigma = s_perp * I + (s_par - s_perp) * f f^T
                ff = fm[:, :, None] * fm[:, None, :]
                sigma_t[mask] = s_perp * eye[None, :, :] + (s_par - s_perp) * ff
                sigma_ref[mask] = math.sqrt(s_par * s_perp)
            else:
                ms = float(musc_info["sigma_s_per_m"])
                sigma_t[mask] = ms * eye
                sigma_ref[mask] = ms
        else:
            raise ValueError(f"Unmapped volume region '{name}' in material assignment.")

    return sigma_t, sigma_ref


def assemble_stiffness_matrix(
    n_nodes: int,
    tets: np.ndarray,
    grad_n: np.ndarray,
    vols: np.ndarray,
    sigma_t: np.ndarray,
) -> sp.csr_matrix:
    """Vectorized assembly of K_ij = int grad(N_i)^T sigma grad(N_j) dV."""
    c4 = tets[:, :4]
    # sigma_grad = sigma @ grad_n^T -> shape (N_tet, 4, 3)
    sigma_grad = np.einsum("eab,ejb->eja", sigma_t, grad_n)
    ke = np.einsum("eia,eja->eij", grad_n, sigma_grad) * vols[:, None, None]

    rows = np.repeat(c4, 4, axis=1).ravel()
    cols = np.tile(c4, (1, 4)).ravel()
    vals = ke.ravel()
    return sp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()


def solve_dirichlet_neumann_cg(
    K: sp.csr_matrix,
    rhs: np.ndarray,
    dirichlet_nodes: np.ndarray | None = None,
    dirichlet_vals: np.ndarray | None = None,
    tol: float = 1e-9,
    max_iter: int = 5000,
) -> tuple[np.ndarray, int, float]:
    """Solve K phi = rhs with optional Dirichlet BCs using Jacobi-preconditioned CG."""
    n = K.shape[0]
    if dirichlet_nodes is None or len(dirichlet_nodes) == 0:
        # Pure Neumann: fix node 0 = 0 as reference gauge
        dirichlet_nodes = np.array([0], dtype=np.int64)
        dirichlet_vals = np.array([0.0], dtype=np.float64)

    fixed_mask = np.zeros(n, dtype=bool)
    fixed_mask[dirichlet_nodes] = True
    free_idx = np.nonzero(~fixed_mask)[0]

    phi = np.zeros(n, dtype=np.float64)
    phi[dirichlet_nodes] = dirichlet_vals

    rhs_mod = rhs - K @ phi
    K_ff = K[free_idx][:, free_idx].tocsr()
    b_f = rhs_mod[free_idx]

    diag = K_ff.diagonal()
    inv_diag = np.where(np.abs(diag) > 1e-24, 1.0 / diag, 1.0)
    M = spla.LinearOperator(K_ff.shape, matvec=lambda x: inv_diag * x)

    b_norm = float(np.linalg.norm(b_f))
    if b_norm == 0.0:
        return phi, 0, 0.0

    # SciPy >= 1.12 uses rtol instead of tol
    x0 = np.zeros_like(b_f)
    it_count = [0]

    def _cb(_xk: np.ndarray) -> None:
        it_count[0] += 1

    sol, info = spla.cg(K_ff, b_f, x0=x0, rtol=tol, atol=0.0, maxiter=max_iter, M=M, callback=_cb)
    rel_res = float(np.linalg.norm(K_ff @ sol - b_f) / b_norm)

    if info != 0 and rel_res > max(tol * 100, 1e-6):
        # Fallback to direct sparse LU if ill-conditioned (e.g., extreme contrast dry skin)
        sol = spla.spsolve(K_ff.tocsc(), b_f)
        rel_res = float(np.linalg.norm(K_ff @ sol - b_f) / b_norm)

    phi[free_idx] = sol
    return phi, it_count[0], rel_res


def analytical_axial_bar_check(
    points: np.ndarray,
    tets: np.ndarray,
    vols: np.ndarray,
    cell_regions: np.ndarray,
    sigma_t: np.ndarray,
    K: sp.csr_matrix,
    length_m: float,
    tissue_tags: list[int] | None = None,
    v_applied: float = 1.0,
) -> dict[str, Any]:
    """Exact verification: phi = V * z/L solves div(sigma grad(phi))=0 for z-aligned tissues!

    Checks that our P1 solver + stiffness assembly reproduces the exact linear potential
    and exact axial current I_exact = (V/L) * sum_e (sigma_zz,e * V_e / L) across the
    tissue shaft spanning z=0..L (excluding the isolated side-mounted electrode strip).
    """
    if tissue_tags is not None:
        t_mask = np.isin(cell_regions, tissue_tags)
        # Build clean shaft-only stiffness matrix so floating metal plates don't distort K
        c4 = tets[t_mask, :4]
        used = np.unique(c4)
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        pts_s = points[used]
        tets_s = remap[c4]
        vols_s = vols[t_mask]
        sig_s = sigma_t[t_mask]
        grad_s, _ = _tet_gradients_and_volumes(pts_s, tets_s)
        K_s = assemble_stiffness_matrix(len(pts_s), tets_s, grad_s, vols_s, sig_s)
    else:
        pts_s, vols_s, sig_s, K_s = points, vols, sigma_t, K

    z = pts_s[:, 2]
    d_lo = np.nonzero(np.abs(z) < 1e-5)[0]
    d_hi = np.nonzero(np.abs(z - length_m) < 1e-5)[0]
    d_nodes = np.concatenate([d_lo, d_hi])
    d_vals = np.concatenate([np.zeros(len(d_lo)), np.full(len(d_hi), v_applied)])

    phi, iters, rel_res = solve_dirichlet_neumann_cg(
        K_s, np.zeros(len(pts_s)), d_nodes, d_vals, tol=1e-11, max_iter=5000
    )
    phi_exact = v_applied * (z / length_m)
    max_abs_err = float(np.max(np.abs(phi - phi_exact)))
    rel_l2_err = float(np.linalg.norm(phi - phi_exact) / np.linalg.norm(phi_exact))

    # Exact conductance G = sum(sigma_zz * V_e) / L^2 (tissue shaft only)
    g_exact = float(np.sum(sig_s[:, 2, 2] * vols_s) / (length_m * length_m))
    # FEM dissipated power = phi^T K_s phi = G * V^2
    p_fem = float(phi @ (K_s @ phi))
    g_fem = p_fem / (v_applied * v_applied)
    g_rel_err = abs(g_fem - g_exact) / g_exact

    return {
        "description": "Exact uniform axial potential test on leg tissue shaft (z=0 -> 0V, z=L -> 1V)",
        "max_abs_potential_err_v": max_abs_err,
        "rel_l2_potential_err": rel_l2_err,
        "conductance_analytical_s": g_exact,
        "conductance_fem_s": g_fem,
        "conductance_rel_err": float(g_rel_err),
        "cg_iters": iters,
        "cg_rel_res": rel_res,
        "passed": bool(rel_l2_err < 1e-5 and g_rel_err < 1e-5),
    }


def analytical_layered_slab_bipolar(
    r_eval: np.ndarray,
    z_depth: float,
    t_skin: float,
    t_fat: float,
    sigma_skin: float,
    sigma_fat: float,
    sigma_m_perp: float,
    sigma_m_par: float,
    elec_radius: float,
    pitch: float,
    current_a: float,
) -> np.ndarray:
    """Analytical Hankel-transform potential of a bipolar pair on a 3-layer semi-infinite slab:
        Layer 1 (0 <= z <= t_skin): skin (isotropic sigma_skin)
        Layer 2 (t_skin <= z <= t_skin+t_fat): fat (isotropic sigma_fat)
        Layer 3 (z >= t_skin+t_fat): semi-infinite anisotropic muscle (sigma_m_perp, sigma_m_par)

    Wait: for a surface circular disc source (+I uniformly injected at x=-pitch/2 and -I at +pitch/2),
    the uniform-flux disc Fourier-Bessel spectrum is J_1(k*a) / (k*a/2).
    Note: evaluation is along the axial line through the electrodes (x = along strip, y = 0).
    For an axially-oriented strip over transversely isotropic muscle (sigma_zz = sigma_m_par,
    sigma_xx = sigma_yy = sigma_m_perp), we use the equivalent isotropic half-space conductivity
    sigma_m_eff = sqrt(sigma_m_par * sigma_m_perp) as the standard axisymmetric Hankel benchmark
    (documented explicitly as an isotropic-equivalent approximation for the analytical slab!).
    """
    sigma_m_eff = math.sqrt(sigma_m_par * sigma_m_perp)
    h1 = t_skin
    h2 = t_fat

    # Gauss-Legendre integration over k in [1e-3, 3000] (piecewise log-spaced panels)
    k_edges = np.array([1e-3, 1.0, 10.0, 50.0, 200.0, 800.0, 3000.0])
    gl_x, gl_w = np.polynomial.legendre.leggauss(48)
    ks_list, ws_list = [], []
    for k0, k1 in zip(k_edges[:-1], k_edges[1:]):
        mid, half = 0.5 * (k0 + k1), 0.5 * (k1 - k0)
        ks_list.append(mid + half * gl_x)
        ws_list.append(half * gl_w)
    k = np.concatenate(ks_list)
    w = np.concatenate(ws_list)

    # Effective surface admittance recursion (transmission-line impedance reflection factors)
    # Starting at bottom (layer 3 semi-infinite): gamma_3 = sigma_m_eff
    # Reflection at fat-muscle interface:
    R23 = (sigma_fat - sigma_m_eff) / (sigma_fat + sigma_m_eff)
    # Apparent factor at top of fat (z = h1):
    exp2 = np.exp(-2.0 * k * h2)
    adm_top_fat = sigma_fat * (1.0 - R23 * exp2) / (1.0 + R23 * exp2)
    # Reflection at skin-fat interface:
    R12 = (sigma_skin - adm_top_fat) / (sigma_skin + adm_top_fat)
    exp1 = np.exp(-2.0 * k * h1)
    # Spectral potential transfer coefficient at z=0 (per unit J_z(k)):
    # phi_hat(k, 0) = (J_hat(k) / (k * sigma_skin)) * (1 + R12 * exp1) / (1 - R12 * exp1)
    A1 = (1.0 + R12 * exp1) / (1.0 - R12 * exp1)

    # Propagate down to depth z_depth
    if z_depth <= h1:
        # In skin
        T_z = (np.exp(-k * z_depth) + R12 * np.exp(-k * (2.0 * h1 - z_depth))) / (1.0 - R12 * exp1)
    elif z_depth <= h1 + h2:
        # In fat
        zf = z_depth - h1
        T_skin_to_fat = (1.0 + R12) * np.exp(-k * h1) / (1.0 - R12 * exp1)
        denom_f = 1.0 + R23 * exp2
        T_z = T_skin_to_fat * (np.exp(-k * zf) + R23 * np.exp(-k * (2.0 * h2 - zf))) / denom_f
    else:
        # In muscle
        zm = z_depth - (h1 + h2)
        T_skin_to_fat = (1.0 + R12) * np.exp(-k * h1) / (1.0 - R12 * exp1)
        T_fat_to_musc = (1.0 + R23) * np.exp(-k * h2) / (1.0 + R23 * exp2)
        T_z = T_skin_to_fat * T_fat_to_musc * np.exp(-k * zm)

    # Note: above factor T_z matches A1 at z_depth=0 -> check sign carefully:
    # For phi(z) = C1 e^{-kz} + C2 e^{+kz}, -sigma1 phi'(0) = sigma1 k (C1 - C2) = J_hat
    # At z=h1, continuity of phi & sigma phi' gives C2/C1 = R12 e^{-2kh1}
    # Therefore C1 = J_hat / (k sigma1 (1 - R12 e^{-2kh1}))
    # So phi(0) = C1 + C2 = (J_hat / (k sigma1)) * (1 + R12 e^{-2kh1})/(1 - R12 e^{-2kh1})!
    # And at z=h1: phi(h1) = (J_hat / (k sigma1)) * (1 + R12) e^{-kh1}/(1 - R12 e^{-2kh1})!
    #Wait: check sign of R23: phi2 = B1 e^{-k(z-h1)} + B2 e^{+k(z-h1)}, B2/B1 = R23 e^{-2kh2}
    #Continuity at z=h1+h2: (1+R23)/(1-R23) = sigma2/sigma3 => R23 = (sigma2 - sigma3)/(sigma2 + sigma3)!
    #So T_z above has the exact right factor for ALL layers! Wait double-check fat denom:
    #phi2(0) = B1 (1 + R23 e^{-2kh2}) = phi1(h1) => B1 = phi1(h1) / (1 + R23 e^{-2kh2})!
    #Wait: at z=h1, adm_top_fat = -sigma2 phi2'(h1)/phi2(h1) / k = sigma2 (1 - R23 e^{-2kh2})/(1 + R23 e^{-2kh2}). YES! EXACT!

    # Uniform circular disc current source spectrum: J_hat(k) = (I / (2*pi)) * 2 * J1(ka)/(ka)
    ka = k * elec_radius
    j_hat = (current_a / (2.0 * math.pi)) * (2.0 * j1(ka) / np.where(ka > 1e-12, ka, 1.0))
    # Kernel for single-disc monopole potential at radial distance rho:
    # phi_mono(rho, z) = int_0^inf j_hat(k) * (1/(k*sigma_skin)) * T_z(k) * J0(k*rho) * k dk
    # Note the k cancels cleanly!
    kernel = (j_hat / sigma_skin) * T_z * w

    # Bipolar pair at x = -pitch/2 (+I) and x = +pitch/2 (-I)
    r_plus = np.abs(r_eval + 0.5 * pitch)
    r_minus = np.abs(r_eval - 0.5 * pitch)
    # Use vectorized matrix multiply (small arrays)
    phi_plus = kernel @ j0(np.outer(k, r_plus))
    phi_minus = kernel @ j0(np.outer(k, r_minus))
    return phi_plus - phi_minus


def run_example_solve(
    mesh_result: dict[str, Any],
    cfg: dict[str, Any],
    materials_cfg: dict[str, Any],
    solve_dir: str | Path,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Run the Stage 1 example quasi-static volume conduction solve and validations."""
    solve_dir = Path(solve_dir)
    solve_dir.mkdir(parents=True, exist_ok=True)

    manifest = mesh_result["manifest"]
    pts = mesh_result["points"]
    tets = mesh_result["tets"]
    cell_regions = mesh_result["cell_regions"]
    fibres = mesh_result["fibres"]
    vol_tags = manifest["volume_physical_tags"]

    scfg = cfg["example_solve"]
    freq_hz = float(scfg["frequency_hz"])
    skin_model = str(scfg["active_skin_model"])
    muscle_model = str(scfg["active_muscle_model"])
    src_idx = int(scfg["source_electrode_index"])
    snk_idx = int(scfg["sink_electrode_index"])
    I_inj = float(scfg["injected_current_a"])
    cg_tol = float(scfg.get("cg_tol", 1e-9))
    cg_max = int(scfg.get("cg_max_iter", 5000))

    mat_props = get_material_properties_at_freq(materials_cfg, freq_hz)
    grad_n, vols = _tet_gradients_and_volumes(pts, tets)
    sigma_t, sigma_ref = _build_cell_conductivity_tensors(
        cell_regions, fibres, vol_tags, mat_props, skin_model, muscle_model
    )
    K = assemble_stiffness_matrix(len(pts), tets, grad_n, vols, sigma_t)

    # 1. Exact analytical axial bar verification on the leg tissue shaft
    shaft_tags = [vol_tags[k] for k in ("skin", "subcutaneous_fat", "muscle", "tibia", "fibula") if k in vol_tags]
    axial_check = analytical_axial_bar_check(
        pts, tets, vols, cell_regions, sigma_t, K, float(cfg["leg"]["length_m"]), tissue_tags=shaft_tags
    )

    # 2. Bipolar surface electrode pair solve
    electrodes = {e["index"]: e for e in manifest["electrodes"]}
    e_src = electrodes[src_idx]
    e_snk = electrodes[snk_idx]

    back_tag = vol_tags.get("strip_backing")
    tris_src, areas_src, area_src = _extract_electrode_top_faces(
        pts, tets, cell_regions,
        vol_tags[f"electrode_metal_{src_idx}"],
        back_tag,
        np.array(e_src["normal_xyz"]),
        np.array(e_src["gel_center_xyz_m"]),
    )
    tris_snk, areas_snk, area_snk = _extract_electrode_top_faces(
        pts, tets, cell_regions,
        vol_tags[f"electrode_metal_{snk_idx}"],
        back_tag,
        np.array(e_snk["normal_xyz"]),
        np.array(e_snk["gel_center_xyz_m"]),
    )

    # Assemble consistent Neumann load vector: +I/A on source, -I/A on sink
    rhs = np.zeros(len(pts), dtype=np.float64)
    jn_src = I_inj / area_src
    jn_snk = -I_inj / area_snk
    for tri, a in zip(tris_src, areas_src):
        rhs[tri] += jn_src * (a / 3.0)
    for tri, a in zip(tris_snk, areas_snk):
        rhs[tri] += jn_snk * (a / 3.0)

    # Ground a single far node on the distal edge to remove constant nullspace
    far_idx = int(np.argmin(pts[:, 2]))
    phi, iters, rel_res = solve_dirichlet_neumann_cg(
        K, rhs,
        dirichlet_nodes=np.array([far_idx], dtype=np.int64),
        dirichlet_vals=np.array([0.0], dtype=np.float64),
        tol=cg_tol,
        max_iter=cg_max,
    )

    # Shift potential so midpoint between source & sink metal plates is 0 V
    src_nodes = np.unique(tris_src)
    snk_nodes = np.unique(tris_snk)
    v_src = float(np.mean(phi[src_nodes]))
    v_snk = float(np.mean(phi[snk_nodes]))
    v_mid = 0.5 * (v_src + v_snk)
    phi = phi - v_mid
    v_src -= v_mid
    v_snk -= v_mid
    delta_v = v_src - v_snk
    resistance_ohm = delta_v / I_inj

    # Compute element-wise E = -grad(phi), J = sigma * E, power density p = E . J
    c4 = tets[:, :4]
    phi_e = phi[c4]  # (N_tet, 4)
    E_field = -np.einsum("ei,eia->ea", phi_e, grad_n)
    J_field = np.einsum("eab,eb->ea", sigma_t, E_field)
    J_mag = np.linalg.norm(J_field, axis=1)
    E_mag = np.linalg.norm(E_field, axis=1)
    p_dens = np.einsum("ea,ea->e", E_field, J_field)
    p_total_vol = float(np.sum(p_dens * vols))
    p_input = float(I_inj * delta_v)
    power_rel_err = abs(p_total_vol - p_input) / max(p_input, 1e-18)

    # Per-region current density and power breakdown
    centroids = pts[c4].mean(axis=1)
    per_region_stats: dict[str, dict[str, Any]] = {}
    for name, pg_tag in sorted(vol_tags.items(), key=lambda kv: kv[1]):
        mask = cell_regions == pg_tag
        if not np.any(mask):
            continue
        reg_p = float(np.sum(p_dens[mask] * vols[mask]))
        per_region_stats[name] = {
            "max_J_A_per_m2": float(J_mag[mask].max()),
            "p99_J_A_per_m2": float(np.percentile(J_mag[mask], 99)),
            "mean_J_A_per_m2": float(np.sum(J_mag[mask] * vols[mask]) / np.sum(vols[mask])),
            "max_E_V_per_m": float(E_mag[mask].max()),
            "power_W": reg_p,
            "power_fraction_pct": float(100.0 * reg_p / p_total_vol),
        }

    # Muscle ROI metric under electrode pair midpoint (useful for convergence study!)
    mid_skin = 0.5 * (np.array(e_src["skin_center_xyz_m"]) + np.array(e_snk["skin_center_xyz_m"]))
    mid_n = 0.5 * (np.array(e_src["normal_xyz"]) + np.array(e_snk["normal_xyz"]))
    mid_n /= np.linalg.norm(mid_n)
    t_skin = float(cfg["leg"]["skin_thickness_m"])
    t_fat = float(cfg["leg"]["fat_thickness_m"])
    roi_pt = mid_skin - (t_skin + t_fat + 0.005) * mid_n  # 5 mm into muscle
    muscle_mask = cell_regions == vol_tags["muscle"]
    dist_roi = np.linalg.norm(centroids - roi_pt[None, :], axis=1)
    roi_mask = muscle_mask & (dist_roi <= 0.006)
    roi_mean_J = float(np.sum(J_mag[roi_mask] * vols[roi_mask]) / np.sum(vols[roi_mask])) if np.any(roi_mask) else 0.0

    # 3. Compare with analytical 3-layer semi-infinite slab (Hankel transform)
    skin_s = float(mat_props[skin_model]["sigma_s_per_m"])
    fat_s = float(mat_props["fat_infiltrated"]["sigma_s_per_m"])
    m_info = mat_props[muscle_model]
    if m_info["anisotropic"]:
        sm_perp = float(m_info["sigma_transverse_s_per_m"])
        sm_par = float(m_info["sigma_parallel_s_per_m"])
    else:
        sm_perp = sm_par = float(m_info["sigma_s_per_m"])

    # Evaluate along a line parallel to the strip axis at the skin surface (z_depth = 0)
    # and 5 mm into muscle (z_depth = t_skin + t_fat + 0.005)
    z_mid = 0.5 * (e_src["z_center_m"] + e_snk["z_center_m"])
    pitch = float(cfg["electrode_strip"]["pitch_m"])
    e_rad = 0.5 * float(cfg["electrode_strip"].get("diameter_m", 0.010))
    d_line = np.linspace(-0.045, 0.045, 37)

    # Sample FEM potential along axial line just inside fat/muscle and on skin surface
    def sample_nearest_node_phi(query_pts: np.ndarray) -> np.ndarray:
        out = np.zeros(len(query_pts))
        for i, q in enumerate(query_pts):
            idx = int(np.argmin(np.sum((pts - q[None, :]) ** 2, axis=1)))
            out[i] = phi[idx]
        return out

    q_skin = mid_skin[None, :] + np.column_stack([np.zeros_like(d_line), np.zeros_like(d_line), d_line])
    # Better: project along strip axis direction in 3D (handles circumferential strip too!)
    axis_vec = np.array(e_snk["skin_center_xyz_m"]) - np.array(e_src["skin_center_xyz_m"])
    axis_vec /= np.linalg.norm(axis_vec)
    q_skin = mid_skin[None, :] + d_line[:, None] * axis_vec[None, :] - 0.0002 * mid_n[None, :]
    q_musc = mid_skin[None, :] + d_line[:, None] * axis_vec[None, :] - (t_skin + t_fat + 0.005) * mid_n[None, :]

    phi_fem_skin = sample_nearest_node_phi(q_skin)
    phi_fem_musc = sample_nearest_node_phi(q_musc)
    phi_ana_skin = analytical_layered_slab_bipolar(
        d_line, 0.0002, t_skin, t_fat, skin_s, fat_s, sm_perp, sm_par, e_rad, pitch, I_inj
    )
    phi_ana_musc = analytical_layered_slab_bipolar(
        d_line, t_skin + t_fat + 0.005, t_skin, t_fat, skin_s, fat_s, sm_perp, sm_par, e_rad, pitch, I_inj
    )
    # Note: orientation sign check (source is at -pitch/2 along axis_vec!)
    # axis_vec points from src -> snk, so src is at d = -pitch/2, which matches r_plus = |r + pitch/2|!
    corr_skin = float(np.corrcoef(phi_fem_skin, phi_ana_skin)[0, 1])
    corr_musc = float(np.corrcoef(phi_fem_musc, phi_ana_musc)[0, 1])
    nrmse_musc = float(
        np.sqrt(np.mean((phi_fem_musc - phi_ana_musc) ** 2))
        / max(np.max(np.abs(phi_ana_musc)), 1e-12)
    )
    nrmse_skin = float(
        np.sqrt(np.mean((phi_fem_skin - phi_ana_skin) ** 2))
        / max(np.max(np.abs(phi_ana_skin)), 1e-12)
    )

    # Save solution VTU
    sol_vtu = solve_dir / "stage1_solution.vtu"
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
                "E_mag_Vm": [E_mag],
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
        "source_potential_V": v_src,
        "sink_potential_V": v_snk,
        "delta_V": delta_v,
        "bipolar_resistance_ohm": resistance_ohm,
        "metal_plate_potential_spread_src_V": float(np.ptp(phi[src_nodes])),
        "metal_plate_potential_spread_snk_V": float(np.ptp(phi[snk_nodes])),
        "cg_iterations": iters,
        "cg_rel_residual": rel_res,
        "power_input_W": p_input,
        "power_dissipated_volume_W": p_total_vol,
        "power_balance_rel_error": float(power_rel_err),
        "muscle_roi_mean_J_A_per_m2": roi_mean_J,
        "muscle_max_J_A_per_m2": float(J_mag[muscle_mask].max()),
        "analytical_axial_check": axial_check,
        "analytical_layered_slab_comparison": {
            "skin_profile_pearson_r": corr_skin,
            "skin_profile_nrmse": nrmse_skin,
            "muscle_5mm_profile_pearson_r": corr_musc,
            "muscle_5mm_profile_nrmse": nrmse_musc,
            "note": "3-layer semi-infinite slab (isotropic-equivalent muscle sqrt(sigma_par*sigma_perp)) vs 3D curved finite anisotropic lower leg with gel layer & bone.",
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
        _plot_solve_results(
            pts, c4, centroids, cell_regions, vol_tags, phi, J_mag, results, solve_dir / "solve_potential_and_current.png"
        )

    return results


def _plot_solve_results(
    pts: np.ndarray,
    c4: np.ndarray,
    centroids: np.ndarray,
    cell_regions: np.ndarray,
    vol_tags: dict[str, int],
    phi: np.ndarray,
    J_mag: np.ndarray,
    results: dict[str, Any],
    out_png: Path,
) -> None:
    """Create a 2x2 engineering figure: potential, log10|J|, skin vs slab, muscle +5mm vs slab."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)

    comp = results["analytical_layered_slab_comparison"]
    d_line = np.array(comp["d_line_m"]) * 1e3

    imax = int(np.argmax(phi))
    ang = math.atan2(pts[imax, 1], pts[imax, 0])
    ca, sa = math.cos(ang), math.sin(ang)
    uc = centroids[:, 0] * ca + centroids[:, 1] * sa
    vc = -centroids[:, 0] * sa + centroids[:, 1] * ca
    zc = centroids[:, 2]

    slab = np.abs(vc) < 0.0035

    # Panel 1: Potential phi (V) on longitudinal slice
    ax = axes[0, 0]
    phi_c = phi[c4].mean(axis=1)
    vmax = float(np.percentile(np.abs(phi_c[slab]), 99.5))
    sc1 = ax.scatter(uc[slab] * 1e3, zc[slab] * 1e3, c=phi_c[slab], s=6, cmap="coolwarm", vmin=-vmax, vmax=vmax, linewidths=0)
    ax.set_xlabel("Radial axis toward strip (mm)")
    ax.set_ylabel("Proximal axis z (mm)")
    ax.set_title(f"Potential $\\phi$ (V) — ΔV = {results['delta_V']:.3f} V\n(R = {results['bipolar_resistance_ohm']:.1f} Ω @ I = {results['injected_current_A']*1e3:.1f} mA)")
    ax.set_xlim(15, 62)
    ax.set_ylim(105, 215)
    plt.colorbar(sc1, ax=ax, label="Potential (V)")

    # Panel 2: Current density log10 |J| (A/m^2) on same slice
    ax = axes[0, 1]
    logj = np.log10(np.maximum(J_mag[slab], 1e-4))
    sc2 = ax.scatter(uc[slab] * 1e3, zc[slab] * 1e3, c=logj, s=6, cmap="inferno", vmin=-2.0, vmax=1.5, linewidths=0)
    ax.set_xlabel("Radial axis toward strip (mm)")
    ax.set_ylabel("Proximal axis z (mm)")
    ax.set_title(f"Current density $\\log_{{10}}|J|$ (A/m²)\nMax in muscle: {results['muscle_max_J_A_per_m2']:.2f} A/m² | ROI mean: {results['muscle_roi_mean_J_A_per_m2']:.2f} A/m²")
    ax.set_xlim(15, 62)
    ax.set_ylim(105, 215)
    plt.colorbar(sc2, ax=ax, label="log₁₀ |J| (A/m²)")

    # Panel 3: Skin surface profile (V)
    ax = axes[1, 0]
    ax.plot(d_line, comp["phi_ana_skin_V"], "k--", lw=1.8, label="Analytical 3-layer slab (uniform flux)")
    ax.plot(d_line, comp["phi_fem_skin_V"], "o-", ms=3.5, lw=1.5, color="#d62728", label="FEM Stage 1 (equipotential metal+gel)")
    ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
    ax.set_xlabel("Distance along strip from pair midpoint (mm)")
    ax.set_ylabel("Potential (V)")
    ax.set_title(f"Skin Surface Potential (0.2 mm depth)\nPearson r = {comp['skin_profile_pearson_r']:.4f}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")

    # Panel 4: Muscle +5 mm depth profile (mV), midpoint-centered for clean shape/amplitude comparison
    ax = axes[1, 1]
    fm = np.array(comp["phi_fem_muscle_5mm_V"]) * 1e3
    am = np.array(comp["phi_ana_muscle_5mm_V"]) * 1e3
    mid_i = len(d_line) // 2
    fm_c = fm - fm[mid_i]
    am_c = am - am[mid_i]
    ax.plot(d_line, am_c, "k--", lw=1.8, label="Analytical 3-layer slab (isotropic-eq. muscle)")
    ax.plot(d_line, fm_c, "s-", ms=3.5, lw=1.5, color="#1f77b4", label="FEM Stage 1 (curved anisotropic leg + bones)")
    ax.axhline(0, color="gray", lw=0.6, alpha=0.5)
    ax.set_xlabel("Distance along strip from pair midpoint (mm)")
    ax.set_ylabel("Potential rel. to midpoint (mV)")
    ax.set_title(f"Subsurface Muscle Potential (+5 mm into muscle)\nPearson r = {comp['muscle_5mm_profile_pearson_r']:.4f} | Offset = {fm[mid_i]:.2f} mV")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="best")

    fig.suptitle(
        f"Stage 1 Lower Leg Bipolar Solve — {results['active_skin_model']} (σ={results['active_skin_sigma_S_per_m']:.4g} S/m), "
        f"{results['active_muscle_model']} @ {results['frequency_hz']:g} Hz",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
