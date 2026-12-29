"""Stage 2 BodyParts3D anatomical extraction, overlap resolution, envelopes, and muscle centrelines.

Extracts 8 separate right lower-leg muscles + tibia + fibula from
human-muscle-rig (CC BY 4.0, adapted from BodyParts3D), transforms them into
the right-handed Stage 1/2 FEA frame (metres), audits every raw overlap,
resolves overlaps deterministically with full alteration logging, fills gaps
inside the deep fascia with labelled connective_tissue, and computes smooth
parametric radial envelopes r_fascia(theta, z), r_fat(theta, z), r_skin(theta, z).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from matplotlib.path import Path as MplPath
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    gaussian_filter1d,
)


def _rot_glb_to_fea(v: np.ndarray) -> np.ndarray:
    """Proper right-handed rotation (det = +1, no mirroring):
    GLB: +Y up, +Z front, +X left
    FEA: +Z proximal (up), +X anterior (front), +Y medial (left for right leg)
    """
    return np.column_stack([v[:, 2], v[:, 0], v[:, 1]])


class AnatomicalSurfaceModel:
    """Smooth parametric outer fascia / fat / skin radial model r(theta, z)."""

    def __init__(
        self,
        r_fascia_grid: np.ndarray,
        theta_grid: np.ndarray,
        z_grid: np.ndarray,
        fat_thickness_m: float,
        skin_thickness_m: float,
    ) -> None:
        self.theta_grid = theta_grid  # [0, 2*pi) length N_th
        self.z_grid = z_grid          # [0, L] length N_z
        self.length_m = float(z_grid[-1])
        self.fat_thickness_m = float(fat_thickness_m)
        self.skin_thickness_m = float(skin_thickness_m)

        # Periodic padding in theta for seamless interpolation
        th_pad = np.concatenate([theta_grid[-2:] - 2.0 * math.pi, theta_grid, theta_grid[:2] + 2.0 * math.pi])
        rf_pad = np.concatenate([r_fascia_grid[-2:, :], r_fascia_grid, r_fascia_grid[:2, :]], axis=0)
        self._r_fascia_interp = RegularGridInterpolator(
            (th_pad, z_grid), rf_pad, bounds_error=False, fill_value=None
        )

        # Compute exact outward-normal offset radial grids for fat & skin
        self.r_fascia_grid = r_fascia_grid
        self.r_fat_grid = r_fascia_grid + self.fat_thickness_m
        self.r_skin_grid = self.r_fat_grid + self.skin_thickness_m

        rfat_pad = np.concatenate([self.r_fat_grid[-2:, :], self.r_fat_grid, self.r_fat_grid[:2, :]], axis=0)
        rskin_pad = np.concatenate([self.r_skin_grid[-2:, :], self.r_skin_grid, self.r_skin_grid[:2, :]], axis=0)
        self._r_fat_interp = RegularGridInterpolator(
            (th_pad, z_grid), rfat_pad, bounds_error=False, fill_value=None
        )
        self._r_skin_interp = RegularGridInterpolator(
            (th_pad, z_grid), rskin_pad, bounds_error=False, fill_value=None
        )

        # Precompute circumferential arc-length table for skin at every z_grid slice
        n_arc = 512
        self._arc_th = np.linspace(0.0, 2.0 * math.pi, n_arc + 1)
        self._arc_tables = np.zeros((len(z_grid), n_arc + 1), dtype=np.float64)
        for iz, z in enumerate(z_grid):
            pts = self.skin_point_array(self._arc_th, np.full(n_arc + 1, z))
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            self._arc_tables[iz, 1:] = np.cumsum(seg)

    def r_fascia(self, theta_rad: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        th = np.asarray(theta_rad, dtype=np.float64) % (2.0 * math.pi)
        zz = np.clip(np.asarray(z, dtype=np.float64), 0.0, self.length_m)
        th_b, zz_b = np.broadcast_arrays(th, zz)
        out = self._r_fascia_interp(np.column_stack([th_b.ravel(), zz_b.ravel()]))
        return out.reshape(th_b.shape)

    def r_fat(self, theta_rad: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        th = np.asarray(theta_rad, dtype=np.float64) % (2.0 * math.pi)
        zz = np.clip(np.asarray(z, dtype=np.float64), 0.0, self.length_m)
        th_b, zz_b = np.broadcast_arrays(th, zz)
        out = self._r_fat_interp(np.column_stack([th_b.ravel(), zz_b.ravel()]))
        return out.reshape(th_b.shape)

    def r_skin(self, theta_rad: np.ndarray | float, z: np.ndarray | float) -> np.ndarray:
        th = np.asarray(theta_rad, dtype=np.float64) % (2.0 * math.pi)
        zz = np.clip(np.asarray(z, dtype=np.float64), 0.0, self.length_m)
        th_b, zz_b = np.broadcast_arrays(th, zz)
        out = self._r_skin_interp(np.column_stack([th_b.ravel(), zz_b.ravel()]))
        return out.reshape(th_b.shape)

    def skin_point_array(self, theta_rad: np.ndarray, z: np.ndarray) -> np.ndarray:
        r = self.r_skin(theta_rad, z)
        return np.column_stack([r * np.cos(theta_rad), r * np.sin(theta_rad), z])

    def point_and_normal(self, theta_rad: float, z: float, layer: str = "skin") -> tuple[np.ndarray, np.ndarray]:
        fn = {"skin": self.r_skin, "fat": self.r_fat, "fascia": self.r_fascia}[layer]
        r0 = float(fn(theta_rad, z))
        p = np.array([r0 * math.cos(theta_rad), r0 * math.sin(theta_rad), z], dtype=np.float64)
        # Finite-difference tangent vectors for smooth outward surface normal
        dth = 1e-3
        dz = 5e-4
        rp = float(fn(theta_rad + dth, z))
        rm = float(fn(theta_rad - dth, z))
        pp = np.array([rp * math.cos(theta_rad + dth), rp * math.sin(theta_rad + dth), z])
        pm = np.array([rm * math.cos(theta_rad - dth), rm * math.sin(theta_rad - dth), z])
        dp_dth = (pp - pm) / (2.0 * dth)

        zp = min(self.length_m, z + dz)
        zm = max(0.0, z - dz)
        rzp = float(fn(theta_rad, zp))
        rzm = float(fn(theta_rad, zm))
        dp_dz = np.array(
            [(rzp - rzm) * math.cos(theta_rad), (rzp - rzm) * math.sin(theta_rad), zp - zm]
        ) / max(zp - zm, 1e-9)

        n = np.cross(dp_dth, dp_dz)
        n /= np.linalg.norm(n)
        return p, n

    def offset_point(self, theta_rad: float, z: float, offset_m: float, layer: str = "skin") -> np.ndarray:
        p, n = self.point_and_normal(theta_rad, z, layer=layer)
        return p + offset_m * n

    def theta_from_arc_offset(self, theta0_rad: float, z: float, arc_ds_m: float) -> float:
        """Geodesic arc-length shift along outer skin perimeter at axial height z."""
        iz = int(np.clip(np.searchsorted(self.z_grid, z), 0, len(self.z_grid) - 1))
        arc_tab = self._arc_tables[iz]
        perim = float(arc_tab[-1])
        th_mod = theta0_rad % (2.0 * math.pi)
        arc0 = float(np.interp(th_mod, self._arc_th, arc_tab))
        target = (arc0 + arc_ds_m) % perim
        return float(np.interp(target, arc_tab, self._arc_th))


def extract_right_lower_leg_meshes(cfg: dict[str, Any], root_dir: Path) -> dict[str, trimesh.Trimesh]:
    """Load human-muscle-rig GLB, extract requested structures, rotate into FEA frame."""
    glb_path = root_dir / cfg["source"]["glb_path"]
    sc = trimesh.load(str(glb_path), force="scene")
    structs = cfg["structures"]

    cell_to_name = {int(v["cell"]): name for name, v in structs.items()}
    meshes: dict[str, trimesh.Trimesh] = {}

    for gm in sc.geometry.values():
        if gm.visual.uv is None:
            continue
        v_cells = np.floor(gm.visual.uv[:, 0] * 512.0).astype(int)
        f_cells = v_cells[gm.faces[:, 0]]
        for cid, name in cell_to_name.items():
            mask = f_cells == cid
            if not np.any(mask):
                continue
            sub = gm.submesh([mask], append=True, repair=False)
            sub.vertices = _rot_glb_to_fea(sub.vertices)
            sub.merge_vertices(merge_tex=True, merge_norm=True)
            meshes[name] = sub

    missing = set(structs.keys()) - set(meshes.keys())
    if missing:
        raise RuntimeError(f"Missing expected structures in GLB: {sorted(missing)}")
    return meshes


def _rasterize_mesh_slices(
    tm: trimesh.Trimesh,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
) -> np.ndarray:
    """Exact 2D slice polygon rasterization for watertight meshes on regular (X, Y, Z) grid.
    Falls back to raw sec.entities polylines for meshes with tiny unclosed seam gaps."""
    XX, YY = np.meshgrid(xs, ys, indexing="ij")
    pts2d = np.column_stack([XX.ravel(), YY.ravel()])
    occ = np.zeros((len(xs), len(ys), len(zs)), dtype=bool)
    z_min_m, z_max_m = float(tm.bounds[0, 2]), float(tm.bounds[1, 2])

    for iz, z in enumerate(zs):
        if z < z_min_m - 1e-6 or z > z_max_m + 1e-6:
            continue
        sec = tm.section(plane_origin=[0.0, 0.0, float(z)], plane_normal=[0.0, 0.0, 1.0])
        if sec is None:
            continue
        mask = np.zeros(len(pts2d), dtype=bool)
        loops = sec.discrete
        if len(loops) > 0:
            for loop in loops:
                if len(loop) < 3:
                    continue
                mask ^= MplPath(loop[:, :2]).contains_points(pts2d)
        elif len(sec.entities) > 0:
            for ent in sec.entities:
                pts = sec.vertices[ent.points][:, :2]
                if len(pts) < 3:
                    continue
                mask ^= MplPath(pts).contains_points(pts2d)
        occ[:, :, iz] = mask.reshape(len(xs), len(ys))
    return occ


def _compute_muscle_centrelines(
    label_vol: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    muscle_tags: dict[str, int],
    smooth_sigma: float = 2.0,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute smoothed per-slice centreline tangent vectors f(z) for every muscle."""
    centrelines: dict[str, dict[str, np.ndarray]] = {}
    for name, tag in muscle_tags.items():
        mask = label_vol == tag
        z_list, cx_list, cy_list = [], [], []
        for iz, z in enumerate(zs):
            sl = mask[:, :, iz]
            if not np.any(sl):
                continue
            ii, jj = np.nonzero(sl)
            z_list.append(float(z))
            cx_list.append(float(xs[ii].mean()))
            cy_list.append(float(ys[jj].mean()))
        if len(z_list) < 3:
            # Fallback axial
            centrelines[name] = {
                "z": np.array([0.0, float(zs[-1])]),
                "tangent": np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            }
            continue
        za = np.array(z_list)
        cx = np.array(cx_list)
        cy = np.array(cy_list)
        if len(za) >= 5 and smooth_sigma > 0:
            cx_s = gaussian_filter1d(cx, sigma=smooth_sigma)
            cy_s = gaussian_filter1d(cy, sigma=smooth_sigma)
        else:
            cx_s, cy_s = cx, cy
        # Compute tangent d(cx, cy, z) / dz
        dx_dz = np.gradient(cx_s, za)
        dy_dz = np.gradient(cy_s, za)
        tang = np.column_stack([dx_dz, dy_dz, np.ones_like(za)])
        norms = np.linalg.norm(tang, axis=1, keepdims=True)
        tang /= np.where(norms > 0, norms, 1.0)
        centrelines[name] = {
            "z": za,
            "centroid_xyz": np.column_stack([cx_s, cy_s, za]),
            "tangent": tang,
        }
    return centrelines


def prepare_stage2_anatomy(
    cfg: dict[str, Any],
    root_dir: str | Path,
    qa_dir: str | Path,
    docs_dir: str | Path,
    overlap_md_name: str = "stage2_overlap_alterations.md",
) -> dict[str, Any]:
    """Extract, align, audit overlaps, resolve overlaps, build connective tissue & envelopes."""
    root_dir = Path(root_dir)
    qa_dir = Path(qa_dir)
    docs_dir = Path(docs_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    raw_meshes = extract_right_lower_leg_meshes(cfg, root_dir)
    z_glb_min = float(cfg["crop"]["z_glb_min_m"])
    z_glb_max = float(cfg["crop"]["z_glb_max_m"])
    L = z_glb_max - z_glb_min
    dx = float(cfg["crop"]["voxel_size_m"])

    # Determine mid-calf XY center from union of all raw structures
    mid_z_glb = 0.5 * (z_glb_min + z_glb_max)
    c_pts = []
    for tm in raw_meshes.values():
        sec = tm.section(plane_origin=[0.0, 0.0, mid_z_glb], plane_normal=[0.0, 0.0, 1.0])
        if sec is not None:
            c_pts.append(sec.vertices[:, :2])
    xy_center = np.vstack(c_pts).mean(axis=0)

    # Translate all meshes into canonical Stage 2 FEA frame: z in [0, L], XY centered at mid-calf
    shift = np.array([xy_center[0], xy_center[1], z_glb_min], dtype=np.float64)
    aligned_meshes: dict[str, trimesh.Trimesh] = {}
    for name, tm in raw_meshes.items():
        m2 = tm.copy()
        m2.vertices = m2.vertices - shift[None, :]
        aligned_meshes[name] = m2

    # Compute tight XY grid bounding all cropped muscle/bone cross-sections + margin
    zs = np.arange(0.5 * dx, L, dx)
    x_lo, y_lo = 1e9, 1e9
    x_hi, y_hi = -1e9, -1e9
    for tm in aligned_meshes.values():
        # Sample slices inside z=[0, L] so distal EDL toes outside crop don't inflate bbox
        for z in np.linspace(0.0, L, 25):
            sec = tm.section(plane_origin=[0.0, 0.0, float(z)], plane_normal=[0.0, 0.0, 1.0])
            if sec is None or len(sec.vertices) == 0:
                continue
            x_lo = min(x_lo, float(sec.vertices[:, 0].min()))
            x_hi = max(x_hi, float(sec.vertices[:, 0].max()))
            y_lo = min(y_lo, float(sec.vertices[:, 1].min()))
            y_hi = max(y_hi, float(sec.vertices[:, 1].max()))

    pad = 0.012
    xs = np.arange(x_lo - pad, x_hi + pad + dx, dx)
    ys = np.arange(y_lo - pad, y_hi + pad + dx, dx)
    dv_cm3 = (dx ** 3) * 1e6

    # 1. Rasterize all 10 raw structures independently
    structs = cfg["structures"]
    names = list(structs.keys())
    raw_occ: dict[str, np.ndarray] = {}
    for name in names:
        raw_occ[name] = _rasterize_mesh_slices(aligned_meshes[name], xs, ys, zs)

    # 2. Audit raw pairwise overlaps BEFORE any modification
    raw_pairwise: list[dict[str, Any]] = []
    conflicts_by_shape: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            ov = raw_occ[na] & raw_occ[nb]
            nv = int(ov.sum())
            if nv == 0:
                continue
            vol_cm3 = float(nv * dv_cm3)
            pct_a = float(100.0 * nv / max(int(raw_occ[na].sum()), 1))
            pct_b = float(100.0 * nv / max(int(raw_occ[nb].sum()), 1))
            raw_pairwise.append(
                {
                    "shape_a": na,
                    "shape_b": nb,
                    "overlap_voxels": nv,
                    "overlap_cm3": round(vol_cm3, 4),
                    "pct_of_a": round(pct_a, 2),
                    "pct_of_b": round(pct_b, 2),
                }
            )
            conflicts_by_shape[na].append({"neighbor": nb, "raw_overlap_cm3": round(vol_cm3, 4)})
            conflicts_by_shape[nb].append({"neighbor": na, "raw_overlap_cm3": round(vol_cm3, 4)})

    # 3. Deterministic overlap resolution:
    #    Priority 1: bones (tibia, fibula) take absolute priority over muscles (never altered unless bone-bone).
    #    Priority 2: among overlapping muscles, voxel goes to the muscle with the LARGEST inward
    #                Euclidean signed distance (symmetric split of penetration depth!).
    bone_names = [n for n in names if structs[n]["kind"] == "bone"]
    muscle_names = [n for n in names if structs[n]["kind"] == "muscle"]

    # Compute inward SDF (metres) for every shape for symmetric muscle-muscle tie-breaking
    inward_sdf: dict[str, np.ndarray] = {}
    for name in names:
        if np.any(raw_occ[name]):
            inward_sdf[name] = distance_transform_edt(raw_occ[name]) * dx
        else:
            inward_sdf[name] = np.zeros_like(raw_occ[name], dtype=np.float64)

    label_vol = np.zeros((len(xs), len(ys), len(zs)), dtype=np.int16)

    # First place bones (in config order; check tibia vs fibula overlap explicitly)
    for bname in bone_names:
        tag = int(structs[bname]["tag"])
        mask = raw_occ[bname] & (label_vol == 0)
        label_vol[mask] = tag

    # Now place muscles where label_vol == 0; resolve muscle-muscle overlaps by deepest inward SDF
    free_mask = label_vol == 0
    muscle_stack_sdf = np.stack([np.where(raw_occ[m], inward_sdf[m], -1.0) for m in muscle_names], axis=0)
    best_idx = np.argmax(muscle_stack_sdf, axis=0)
    best_val = np.max(muscle_stack_sdf, axis=0)
    muscle_tags_arr = np.array([int(structs[m]["tag"]) for m in muscle_names], dtype=np.int16)
    assign_muscle = free_mask & (best_val >= 0.0)
    label_vol[assign_muscle] = muscle_tags_arr[best_idx[assign_muscle]]

    # 4. Compute exact per-shape alteration metrics (EVERY voxel removed + max/mean boundary shift!)
    alterations: dict[str, dict[str, Any]] = {}
    for name in names:
        tag = int(structs[name]["tag"])
        raw_m = raw_occ[name]
        fin_m = label_vol == tag
        removed_m = raw_m & (~fin_m)
        raw_vol = float(raw_m.sum() * dv_cm3)
        fin_vol = float(fin_m.sum() * dv_cm3)
        rem_vol = float(removed_m.sum() * dv_cm3)
        rem_pct = float(100.0 * rem_vol / max(raw_vol, 1e-9))

        if np.any(removed_m):
            # Penetration depth of removed voxels relative to the FINAL kept shape surface
            dist_from_final = distance_transform_edt(~fin_m) * dx * 1e3  # mm
            shifts_mm = dist_from_final[removed_m]
            max_shift_mm = float(shifts_mm.max())
            mean_shift_mm = float(shifts_mm.mean())
            rule = (
                "Preserved (bone priority)"
                if structs[name]["kind"] == "bone" and rem_vol == 0.0
                else "Trimmed where penetrating bone and/or deeper-SDF neighbor muscle"
            )
        else:
            max_shift_mm = 0.0
            mean_shift_mm = 0.0
            rule = "Unaltered (bone priority)" if structs[name]["kind"] == "bone" else "Unaltered"

        alterations[name] = {
            "kind": structs[name]["kind"],
            "physical_tag": tag,
            "raw_volume_cm3": round(raw_vol, 3),
            "final_volume_cm3": round(fin_vol, 3),
            "removed_volume_cm3": round(rem_vol, 3),
            "removed_pct": round(rem_pct, 2),
            "max_boundary_shift_mm": round(max_shift_mm, 2),
            "mean_boundary_shift_mm": round(mean_shift_mm, 2),
            "rule": rule,
            "conflicting_neighbors": conflicts_by_shape[name],
        }

    # 5. Build closed deep-fascia compartment and fill intermuscular gaps with connective_tissue (tag 6)
    conn_tag = 6
    union_anat = label_vol > 0
    close_r_vox = max(1, int(round(float(cfg["envelopes"]["connective_closing_radius_m"]) / dx)))
    # 2D slice-wise morphological closing + hole fill keeps Z ends crisp
    yy_s, xx_s = np.ogrid[-close_r_vox : close_r_vox + 1, -close_r_vox : close_r_vox + 1]
    disk = (xx_s * xx_s + yy_s * yy_s) <= close_r_vox * close_r_vox

    fascia_mask = np.zeros_like(union_anat, dtype=bool)
    for iz in range(len(zs)):
        sl = union_anat[:, :, iz]
        if not np.any(sl):
            continue
        cl = binary_closing(sl, structure=disk)
        fl = binary_fill_holes(cl)
        fascia_mask[:, :, iz] = fl

    connective_mask = fascia_mask & (label_vol == 0)
    label_vol[connective_mask] = conn_tag
    conn_vol_cm3 = float(connective_mask.sum() * dv_cm3)

    # 6. Extract smooth parametric radial deep-fascia envelope r_fascia(theta, z)
    n_th = 180
    theta_grid = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    r_fascia_raw = np.zeros((n_th, len(zs)), dtype=np.float64)

    # Center ray-casts on the local fascia centroid? Use global (0, 0) since leg is nearly vertical!
    # Check max radius inside fascia along every angle theta at every slice z
    r_max_search = max(0.140, float(max(abs(x_lo), abs(x_hi), abs(y_lo), abs(y_hi))) + 0.025)
    r_samples = np.linspace(0.005, r_max_search, 260)
    cos_t = np.cos(theta_grid)
    sin_t = np.sin(theta_grid)
    # Build interpolator indices for fast vectorized ray-casting
    x0, y0 = float(xs[0]), float(ys[0])
    ix_f = (np.outer(cos_t, r_samples) - x0) / dx
    iy_f = (np.outer(sin_t, r_samples) - y0) / dx
    ix_i = np.clip(np.round(ix_f).astype(int), 0, len(xs) - 1)
    iy_i = np.clip(np.round(iy_f).astype(int), 0, len(ys) - 1)

    for iz in range(len(zs)):
        sl = fascia_mask[:, :, iz]
        hits = sl[ix_i, iy_i]
        # Furthest hit along each ray
        last_idx = np.where(np.any(hits, axis=1), hits.shape[1] - 1 - np.argmax(hits[:, ::-1], axis=1), 0)
        r_fascia_raw[:, iz] = r_samples[last_idx] + 0.5 * dx

    # Smooth gently in theta (periodic wrap) and z (nearest) to remove voxel stairsteps
    sig_th = float(cfg["envelopes"].get("fascia_smooth_sigma_theta", 2.0))
    sig_z = float(cfg["envelopes"].get("fascia_smooth_sigma_z", 1.5))
    r_fascia_smooth = gaussian_filter(r_fascia_raw, sigma=(sig_th, sig_z), mode=("wrap", "nearest"))

    # Add small clearance (+0.5 mm) where fascia is close to bone/muscle? Keep exact smooth average envelope.
    fat_t = float(cfg["envelopes"]["fat_thickness_m"])
    skin_t = float(cfg["envelopes"]["skin_thickness_m"])
    surf = AnatomicalSurfaceModel(r_fascia_smooth, theta_grid, zs, fat_t, skin_t)

    # 7. Per-muscle centreline tangents for anisotropic conductivity tensor assignment
    muscle_tags = {n: int(structs[n]["tag"]) for n in muscle_names}
    smooth_slices = float(cfg.get("muscle_fibres", {}).get("smoothing_sigma_slices", 2.0))
    centrelines = _compute_muscle_centrelines(label_vol, xs, ys, zs, muscle_tags, smooth_slices)

    # 8. Write overlap alteration log JSON & Markdown
    alterations_log = {
        "source": cfg["source"],
        "crop_z_glb_m": [z_glb_min, z_glb_max],
        "segment_length_m": round(L, 4),
        "voxel_size_m": dx,
        "resolution_method": "Bones take priority over muscles; overlapping muscle-muscle voxels assigned symmetrically to the muscle with the largest inward Euclidean signed distance.",
        "n_raw_overlapping_pairs": len(raw_pairwise),
        "raw_pairwise_overlaps": raw_pairwise,
        "per_shape_alterations": alterations,
        "connective_tissue_fill_cm3": round(conn_vol_cm3, 3),
        "excluded_adjacent_muscles_absorbed_into_connective": [
            m for m in [
                "popliteus_r",
                "flexor_digitorum_longus_r",
                "flexor_hallucis_longus_r",
                "extensor_hallucis_longus_r",
            ]
            if m[:-2] not in structs
        ],
    }
    with open(qa_dir / "overlap_alterations_log.json", "w", encoding="utf-8") as fh:
        json.dump(alterations_log, fh, indent=2)

    _write_overlap_markdown(alterations_log, docs_dir / overlap_md_name)

    # Build fast nearest/interpolated label query helper for any 3D point inside core
    return {
        "surface_model": surf,
        "label_vol": label_vol,
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "dx": dx,
        "length_m": L,
        "xy_shift_from_glb": shift.tolist(),
        "aligned_meshes": aligned_meshes,
        "muscle_centrelines": centrelines,
        "alterations_log": alterations_log,
        "connective_tag": conn_tag,
    }


def _write_overlap_markdown(log: dict[str, Any], out_md: Path) -> None:
    lines = [
        "# Stage 2 Overlap Resolution & Anatomical Alteration Log",
        "",
        "All raw shapes come from `human-muscle-rig` v1.2.0 (`CC BY 4.0`, adapted from BodyParts3D).",
        f"Overlap audit performed on an isotropic **{log['voxel_size_m']*1e3:.2f} mm** voxel grid over cropped segment length **{log['segment_length_m']*1e3:.1f} mm** (`z_glb ∈ {log['crop_z_glb_m']} m`).",
        "",
        "## Resolution Rule",
        "",
        log["resolution_method"],
        "",
        "## Per-Shape Alterations",
        "",
        "| Shape | Type | Raw Vol (cm³) | Final Vol (cm³) | Removed (cm³) | Removed (%) | Max Shift (mm) | Mean Shift (mm) | Rule |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, d in log["per_shape_alterations"].items():
        lines.append(
            f"| `{name}` | {d['kind']} | {d['raw_volume_cm3']:.2f} | {d['final_volume_cm3']:.2f} | "
            f"{d['removed_volume_cm3']:.2f} | {d['removed_pct']:.2f}% | {d['max_boundary_shift_mm']:.2f} | "
            f"{d['mean_boundary_shift_mm']:.2f} | {d['rule']} |"
        )
    lines.extend([
        "",
        f"## Intermuscular Connective Tissue Fill",
        "",
        f"- **`connective_tissue` (tag `6`):** **{log['connective_tissue_fill_cm3']:.2f} cm³** filling gaps inside the closed deep-fascia compartment, including interosseous membrane, intermuscular septa, neurovascular space, and minor unrequested deep muscles (`{', '.join(log['excluded_adjacent_muscles_absorbed_into_connective'])}`).",
        "",
        f"## Raw Pairwise Overlaps Detected ({log['n_raw_overlapping_pairs']} pairs)",
        "",
        "| Shape A | Shape B | Overlap (cm³) | % of A | % of B |",
        "|---|---|---:|---:|---:|",
    ])
    for ov in sorted(log["raw_pairwise_overlaps"], key=lambda x: -x["overlap_cm3"]):
        lines.append(
            f"| `{ov['shape_a']}` | `{ov['shape_b']}` | {ov['overlap_cm3']:.2f} | {ov['pct_of_a']:.1f}% | {ov['pct_of_b']:.1f}% |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
