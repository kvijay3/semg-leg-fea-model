"""Parametric Stage 1 lower-leg + conforming electrode strip CAD builder (Gmsh OCC).

Constructs a watertight, manifold, non-overlapping assembly of:
  - skin (conformal outer envelope)
  - subcutaneous_fat
  - muscle
  - tibia (cortical bone)
  - fibula (cortical bone)
  - electrode_gel_1..N (conformal to outer skin surface)
  - electrode_metal_1..N (flush atop each gel pad)
  - strip_backing (conformal insulating substrate; optional adhesive skirt to skin)

All lengths in metres (SI). Right-handed Cartesian:
  +Z proximal, +X anterior, +Y medial (right leg), -Y lateral.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import gmsh
import numpy as np

from src.config_loader import resolve_landmark_placement


@dataclass
class ElectrodeMeta:
    index: int                  # 1-based
    z_center_m: float
    theta_deg: float
    skin_center_xyz: list[float]
    normal_xyz: list[float]
    gel_center_xyz: list[float]
    metal_center_xyz: list[float]
    area_target_m2: float
    shape: str


class LegSurfaceModel:
    """Analytical parametric outer-skin surface and normal-offset evaluator."""

    def __init__(self, leg_cfg: dict[str, Any]) -> None:
        self.length_m = float(leg_cfg["length_m"])
        self.rx0 = float(leg_cfg["skin_radius_ap_m"])
        self.ry0 = float(leg_cfg["skin_radius_ml_m"])
        self.distal_scale = float(leg_cfg.get("distal_scale", 1.0))
        self.proximal_scale = float(leg_cfg.get("proximal_scale", 1.0))
        self.t_skin = float(leg_cfg["skin_thickness_m"])
        self.t_fat = float(leg_cfg["fat_thickness_m"])
        self.is_uniform = abs(self.distal_scale - self.proximal_scale) < 1e-12

        # Precompute unit-ellipse cumulative arc-length table for accurate geodesic spacing
        n_arc = 2048
        self._th_grid = np.linspace(0.0, 2.0 * math.pi, n_arc + 1)
        dx = -self.rx0 * np.sin(self._th_grid)
        dy = self.ry0 * np.cos(self._th_grid)
        ds = np.hypot(dx, dy)
        cum = np.zeros(n_arc + 1, dtype=np.float64)
        cum[1:] = np.cumsum(0.5 * (ds[:-1] + ds[1:]) * (2.0 * math.pi / n_arc))
        self._arc_grid = cum
        self._perimeter0 = float(cum[-1])

    def scale(self, z: float) -> float:
        t = max(0.0, min(1.0, z / self.length_m))
        return self.distal_scale + (self.proximal_scale - self.distal_scale) * t

    def semi_axes(self, z: float) -> tuple[float, float]:
        s = self.scale(z)
        return self.rx0 * s, self.ry0 * s

    def point_and_normal(self, theta_rad: float, z: float) -> tuple[np.ndarray, np.ndarray]:
        s = self.scale(z)
        a = self.rx0 * s
        b = self.ry0 * s
        ct, st = math.cos(theta_rad), math.sin(theta_rad)
        p = np.array([a * ct, b * st, z], dtype=np.float64)
        # Tangent vectors d p / d theta and d p / d z
        dp_dth = np.array([-a * st, b * ct, 0.0], dtype=np.float64)
        ds_dz = (self.proximal_scale - self.distal_scale) / self.length_m
        dp_dz = np.array([self.rx0 * ds_dz * ct, self.ry0 * ds_dz * st, 1.0], dtype=np.float64)
        n = np.cross(dp_dth, dp_dz)
        n /= np.linalg.norm(n)
        return p, n

    def offset_point(self, theta_rad: float, z: float, offset_m: float) -> np.ndarray:
        p, n = self.point_and_normal(theta_rad, z)
        return p + offset_m * n

    def theta_from_arc_offset(self, theta0_rad: float, z: float, arc_ds_m: float) -> float:
        """Return theta_rad shifted by physical arc length arc_ds_m at height z."""
        s = self.scale(z)
        th_mod = theta0_rad % (2.0 * math.pi)
        arc0 = float(np.interp(th_mod, self._th_grid, self._arc_grid)) * s
        target = (arc0 + arc_ds_m) % (self._perimeter0 * s)
        return float(np.interp(target / s, self._arc_grid, self._th_grid))

    def signed_distance_to_skin_xy(self, x: float, y: float, z: float) -> float:
        """Approximate signed normal offset from outer skin surface (positive outside)."""
        a, b = self.semi_axes(z)
        th = math.atan2(y / b, x / a)
        p, n = self.point_and_normal(th, z)
        # One Newton refinement for closest point on ellipse in XY
        for _ in range(3):
            ct, st = math.cos(th), math.sin(th)
            ex, ey = a * ct - x, b * st - y
            tx, ty = -a * st, b * ct
            ddx, ddy = -a * ct, -b * st
            f = ex * tx + ey * ty
            fp = tx * tx + ty * ty + ex * ddx + ey * ddy
            if abs(fp) > 1e-12:
                th -= f / fp
        p, n = self.point_and_normal(th, z)
        return float(np.dot(np.array([x, y, z]) - p, n))


def _make_closed_loop_from_points(pts: np.ndarray, smooth: bool = True) -> int:
    """Create a closed OCC curve loop from an (M, 3) ordered point array."""
    pt_tags = [gmsh.model.occ.addPoint(float(p[0]), float(p[1]), float(p[2])) for p in pts]
    if smooth:
        # Periodic/closed spline by repeating start point at end
        c_tag = gmsh.model.occ.addBSpline(pt_tags + [pt_tags[0]])
        return gmsh.model.occ.addCurveLoop([c_tag])
    lines = []
    m = len(pt_tags)
    for i in range(m):
        lines.append(gmsh.model.occ.addLine(pt_tags[i], pt_tags[(i + 1) % m]))
    return gmsh.model.occ.addCurveLoop(lines)


def _make_ellipse_solid(
    rx: float,
    ry: float,
    length_m: float,
    cx: float = 0.0,
    cy: float = 0.0,
    rot_rad: float = 0.0,
) -> int:
    """Create an exact analytic extruded elliptical solid (for uniform cross-sections)."""
    r_maj = max(rx, ry)
    r_min = min(rx, ry)
    if rx >= ry:
        d = gmsh.model.occ.addDisk(cx, cy, 0.0, r_maj, r_min)
        if abs(rot_rad) > 1e-12:
            gmsh.model.occ.rotate([(2, d)], cx, cy, 0.0, 0.0, 0.0, 1.0, rot_rad)
    else:
        d = gmsh.model.occ.addDisk(cx, cy, 0.0, r_maj, r_min)
        gmsh.model.occ.rotate([(2, d)], cx, cy, 0.0, 0.0, 0.0, 1.0, math.pi * 0.5 + rot_rad)
    ext = gmsh.model.occ.extrude([(2, d)], 0.0, 0.0, length_m)
    vols = [tag for dim, tag in ext if dim == 3]
    assert len(vols) == 1
    return vols[0]


def _make_offset_leg_solid(
    surf: LegSurfaceModel,
    offset_m: float,
    n_theta: int = 96,
    n_z: int = 9,
) -> int:
    """Create a solid bounded by the exact normal-offset surface of the outer skin."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    if surf.is_uniform:
        pts = np.array([surf.offset_point(th, 0.0, offset_m) for th in thetas])
        cl = _make_closed_loop_from_points(pts, smooth=True)
        face = gmsh.model.occ.addPlaneSurface([cl])
        ext = gmsh.model.occ.extrude([(2, face)], 0.0, 0.0, surf.length_m)
        vols = [tag for dim, tag in ext if dim == 3]
        assert len(vols) == 1
        return vols[0]

    zs = np.linspace(0.0, surf.length_m, n_z)
    loops = []
    for z in zs:
        pts = np.array([surf.offset_point(th, float(z), offset_m) for th in thetas])
        loops.append(_make_closed_loop_from_points(pts, smooth=True))
    res = gmsh.model.occ.addThruSections(loops, makeSolid=True, makeRuled=False)
    vols = [tag for dim, tag in res if dim == 3]
    assert len(vols) == 1
    return vols[0]


def _footprint_points_2d(
    shape: str,
    width_along: float,
    length_across: float,
    corner_radius: float = 0.0,
    n_smooth: int = 48,
) -> tuple[np.ndarray, bool]:
    """Return ordered (M, 2) local (u_along, v_across) footprint loop and smooth flag."""
    shape = shape.lower()
    hw = 0.5 * width_along
    hl = 0.5 * length_across

    if shape == "circular":
        r = hw
        ang = np.linspace(0.0, 2.0 * math.pi, n_smooth, endpoint=False)
        return np.column_stack([r * np.cos(ang), r * np.sin(ang)]), True

    if shape == "oval":
        ang = np.linspace(0.0, 2.0 * math.pi, n_smooth, endpoint=False)
        return np.column_stack([hw * np.cos(ang), hl * np.sin(ang)]), True

    if shape == "rectangular":
        # Subdivide edges slightly so curved mapping onto skin surface is accurate
        n_edge = 12
        pts = []
        for t in np.linspace(-hw, hw, n_edge, endpoint=False):
            pts.append([t, -hl])
        for t in np.linspace(-hl, hl, n_edge, endpoint=False):
            pts.append([hw, t])
        for t in np.linspace(hw, -hw, n_edge, endpoint=False):
            pts.append([t, hl])
        for t in np.linspace(hl, -hl, n_edge, endpoint=False):
            pts.append([-hw, t])
        return np.array(pts, dtype=np.float64), False

    if shape == "rounded_rect":
        rc = min(max(corner_radius, 1e-5), 0.95 * min(hw, hl))
        n_arc = 10
        corners = [
            (hw - rc, -hl + rc, -math.pi * 0.5, 0.0),
            (hw - rc, hl - rc, 0.0, math.pi * 0.5),
            (-hw + rc, hl - rc, math.pi * 0.5, math.pi),
            (-hw + rc, -hl + rc, math.pi, 1.5 * math.pi),
        ]
        pts = []
        for cx, cy, a0, a1 in corners:
            for a in np.linspace(a0, a1, n_arc, endpoint=True):
                pts.append([cx + rc * math.cos(a), cy + rc * math.sin(a)])
        return np.array(pts, dtype=np.float64), False

    raise ValueError(f"Unsupported footprint shape: '{shape}'")


def _make_conformal_mask(
    surf: LegSurfaceModel,
    u_offset: float,
    v_offset: float,
    uv_pts: np.ndarray,
    smooth: bool,
    z_center: float,
    theta_center_rad: float,
    orient_rad: float,
    d_in: float,
    d_out: float,
) -> int:
    """Create a conformal 3D prism mask sweeping normally through [d_in, d_out]."""
    ca, sa = math.cos(orient_rad), math.sin(orient_rad)

    def map_pt(u: float, v: float, d: float) -> np.ndarray:
        uu = u + u_offset
        vv = v + v_offset
        # Strip along-axis (u): cos(orient) along +Z, sin(orient) along +theta arc
        dz = uu * ca - vv * sa
        ds = uu * sa + vv * ca
        z = z_center + dz
        th = surf.theta_from_arc_offset(theta_center_rad, z, ds)
        return surf.offset_point(th, z, d)

    pts_in = np.array([map_pt(u, v, d_in) for u, v in uv_pts])
    pts_out = np.array([map_pt(u, v, d_out) for u, v in uv_pts])

    if smooth:
        cl_in = _make_closed_loop_from_points(pts_in, smooth=True)
        cl_out = _make_closed_loop_from_points(pts_out, smooth=True)
    else:
        cl_in = _make_closed_loop_from_points(pts_in, smooth=False)
        cl_out = _make_closed_loop_from_points(pts_out, smooth=False)

    res = gmsh.model.occ.addThruSections([cl_out, cl_in], makeSolid=True, makeRuled=True)
    vols = [tag for dim, tag in res if dim == 3]
    if len(vols) != 1:
        raise RuntimeError(f"Expected 1 solid from addThruSections, got {len(vols)}.")
    gmsh.model.occ.synchronize()
    mass = gmsh.model.occ.getMass(3, vols[0])
    if mass < 0:
        # Reverse boundary orientation so Boolean ops always see outward normals
        res_b = gmsh.model.getBoundary([(3, vols[0])], oriented=False, recursive=False)
        gmsh.model.occ.remove([(3, vols[0])], recursive=False)
        s_tags = [t for d, t in res_b if d == 2]
        gmsh.model.occ.remove([(2, t) for t in s_tags], recursive=True)
        cl_in2 = _make_closed_loop_from_points(pts_in[::-1], smooth=smooth)
        cl_out2 = _make_closed_loop_from_points(pts_out[::-1], smooth=smooth)
        res2 = gmsh.model.occ.addThruSections([cl_in2, cl_out2], makeSolid=True, makeRuled=True)
        vols = [tag for dim, tag in res2 if dim == 3]
        gmsh.model.occ.synchronize()
        mass = gmsh.model.occ.getMass(3, vols[0])
    if mass <= 0:
        raise RuntimeError(f"Conformal mask solid has non-positive volume: {mass}")
    return vols[0]


def _bool_cut(obj_tags: list[int], tool_tags: list[int], remove_tool: bool = False) -> list[int]:
    out, _ = gmsh.model.occ.cut(
        [(3, t) for t in obj_tags],
        [(3, t) for t in tool_tags],
        removeObject=True,
        removeTool=remove_tool,
    )
    return [t for d, t in out if d == 3]


def _bool_intersect(obj_tags: list[int], tool_tags: list[int], remove_tool: bool = True) -> list[int]:
    out, _ = gmsh.model.occ.intersect(
        [(3, t) for t in obj_tags],
        [(3, t) for t in tool_tags],
        removeObject=True,
        removeTool=remove_tool,
    )
    return [t for d, t in out if d == 3]


def build_stage1_geometry(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build Stage 1 Gmsh OCC geometry, fragment conformally, and tag physical groups.

    Assumes gmsh is already initialized. Clears any previous model and creates a fresh one.
    Returns metadata dict with physical tags, electrode descriptors, and expected volumes.
    """
    model_name = cfg["model"]["name"]
    gmsh.model.add(model_name)

    leg = cfg["leg"]
    strip = cfg["electrode_strip"]
    surf = LegSurfaceModel(leg)
    L = surf.length_m
    t_skin = surf.t_skin
    t_fat = surf.t_fat

    # 1. Core tissue nested solids
    # Bones (exact analytic elliptical cylinders)
    bone_vols: dict[str, int] = {}
    for bname in ("tibia", "fibula"):
        b = leg[bname]
        bone_vols[bname] = _make_ellipse_solid(
            rx=float(b["radius_ap_m"]),
            ry=float(b["radius_ml_m"]),
            length_m=L,
            cx=float(b["center_x_m"]),
            cy=float(b["center_y_m"]),
            rot_rad=math.radians(float(b.get("rotation_deg", 0.0))),
        )

    # Outer boundaries of muscle, fat, skin
    if surf.is_uniform:
        s_skin_outer = _make_ellipse_solid(surf.rx0 * surf.distal_scale, surf.ry0 * surf.distal_scale, L)
        s_fat_outer = _make_offset_leg_solid(surf, -t_skin, n_theta=96)
        s_muscle_outer = _make_offset_leg_solid(surf, -(t_skin + t_fat), n_theta=96)
    else:
        n_z = int(leg.get("loft_sections", 9))
        s_skin_outer = _make_offset_leg_solid(surf, 0.0, n_theta=96, n_z=n_z)
        s_fat_outer = _make_offset_leg_solid(surf, -t_skin, n_theta=96, n_z=n_z)
        s_muscle_outer = _make_offset_leg_solid(surf, -(t_skin + t_fat), n_theta=96, n_z=n_z)

    # Cut nested layers cleanly (keeping tools for reuse where needed)
    skin_vol = _bool_cut([s_skin_outer], [s_fat_outer], remove_tool=False)
    fat_vol = _bool_cut([s_fat_outer], [s_muscle_outer], remove_tool=False)
    muscle_vol = _bool_cut([s_muscle_outer], [bone_vols["tibia"], bone_vols["fibula"]], remove_tool=False)

    assert len(skin_vol) == 1 and len(fat_vol) == 1 and len(muscle_vol) == 1
    tissue_vols = {
        "skin": skin_vol[0],
        "subcutaneous_fat": fat_vol[0],
        "muscle": muscle_vol[0],
        "tibia": bone_vols["tibia"],
        "fibula": bone_vols["fibula"],
    }

    # 2. Parametric conforming electrode strip
    electrodes_meta: list[ElectrodeMeta] = []
    gel_vols: dict[int, int] = {}
    metal_vols: dict[int, int] = {}
    backing_vol: int | None = None
    strip_z_center = None
    strip_theta_deg = None
    strip_orient_deg = None

    if strip.get("enabled", True):
        strip_z_center, strip_theta_deg, strip_orient_deg = resolve_landmark_placement(cfg)
        theta_c_rad = math.radians(strip_theta_deg)
        orient_rad = math.radians(strip_orient_deg)

        n_elec = int(strip["count"])
        shape = str(strip["shape"]).lower()
        pitch = float(strip["pitch_m"])
        if shape == "circular":
            ew = el = float(strip["diameter_m"])
            e_area = math.pi * (0.5 * ew) ** 2
        elif shape == "oval":
            ew = float(strip["width_m"])
            el = float(strip["length_m"])
            e_area = math.pi * (0.5 * ew) * (0.5 * el)
        elif shape == "rectangular":
            ew = float(strip["width_m"])
            el = float(strip["length_m"])
            e_area = ew * el
        else:  # rounded_rect
            ew = float(strip["width_m"])
            el = float(strip["length_m"])
            rc = min(float(strip["corner_radius_m"]), 0.49 * min(ew, el))
            e_area = ew * el - (4.0 - math.pi) * rc * rc

        t_gel = float(strip["gel_thickness_m"])
        t_elec = float(strip["electrode_thickness_m"])
        t_back = float(strip["backing_thickness_m"])
        backing_touches_skin = bool(strip.get("backing_touches_skin", True))

        d_gel_top = t_gel
        d_elec_top = t_gel + t_elec
        d_back_top = t_gel + t_elec + t_back

        # Build exact offset shells covering the full leg (or strip region)
        n_z_shell = 9 if not surf.is_uniform else 2
        if backing_touches_skin:
            s_ref_skin = (
                _make_ellipse_solid(surf.rx0 * surf.distal_scale, surf.ry0 * surf.distal_scale, L)
                if surf.is_uniform
                else _make_offset_leg_solid(surf, 0.0, n_theta=96, n_z=n_z_shell)
            )
            s_back_outer = _make_offset_leg_solid(surf, d_back_top, n_theta=96, n_z=n_z_shell)
            back_slab_raw = _bool_cut([s_back_outer], [s_ref_skin], remove_tool=True)
            assert len(back_slab_raw) == 1
            s_elec_outer = None
        else:
            s_elec_outer = _make_offset_leg_solid(surf, d_elec_top, n_theta=96, n_z=n_z_shell)
            s_back_outer = _make_offset_leg_solid(surf, d_back_top, n_theta=96, n_z=n_z_shell)
            back_slab_raw = []

        # Create clean electrode footprints
        uv_elec, smooth_elec = _footprint_points_2d(
            shape, ew, el, float(strip.get("corner_radius_m", 0.002))
        )

        # Backing footprint
        back_w = (n_elec - 1) * pitch + ew + 2.0 * float(strip["backing_margin_along_m"])
        back_l = el + 2.0 * float(strip["backing_margin_across_m"])
        uv_back, smooth_back = _footprint_points_2d(
            "rounded_rect", back_w, back_l, float(strip.get("backing_corner_radius_m", 0.004))
        )

        # Intersect backing mask with backing slab first (one solid covering the whole strip)
        d_mask_in = -0.0025
        d_mask_out = d_back_top + 0.0020
        mask_back = _make_conformal_mask(
            surf, 0.0, 0.0, uv_back, smooth_back,
            strip_z_center, theta_c_rad, orient_rad, d_mask_in, d_mask_out
        )

        # Intersect strip_full_region with [s_skin, s_back_outer]
        if backing_touches_skin:
            strip_full = _bool_intersect(back_slab_raw, [mask_back], remove_tool=True)
            assert len(strip_full) == 1
        else:
            # Keep separate gel + elec + top backing
            gmsh.model.occ.remove([(3, mask_back)], recursive=True)
            mask_back = _make_conformal_mask(
                surf, 0.0, 0.0, uv_back, smooth_back,
                strip_z_center, theta_c_rad, orient_rad, d_elec_top - 0.001, d_mask_out
            )
            top_slab = _bool_cut([s_back_outer], [s_elec_outer], remove_tool=False)
            b_vols = _bool_intersect(top_slab, [mask_back], remove_tool=True)
            assert len(b_vols) == 1
            backing_vol = b_vols[0]
            strip_full = []

        # Create gel and metal discs for each electrode
        u_centers = [(i - 0.5 * (n_elec - 1)) * pitch for i in range(n_elec)]
        all_elec_cut_tools: list[int] = []

        # Helper fresh offset references for exact cutting
        def fresh_ref(offset_val: float) -> int:
            if offset_val == 0.0 and surf.is_uniform:
                return _make_ellipse_solid(
                    surf.rx0 * surf.distal_scale, surf.ry0 * surf.distal_scale, L
                )
            return _make_offset_leg_solid(surf, offset_val, n_theta=96, n_z=n_z_shell)

        for i, uc in enumerate(u_centers, start=1):
            # Center coordinates on skin
            dz_c = uc * math.cos(orient_rad)
            ds_c = uc * math.sin(orient_rad)
            z_i = strip_z_center + dz_c
            th_i = surf.theta_from_arc_offset(theta_c_rad, z_i, ds_c)
            p_skin, n_skin = surf.point_and_normal(th_i, z_i)
            p_gel = p_skin + 0.5 * t_gel * n_skin
            p_metal = p_skin + (t_gel + 0.5 * t_elec) * n_skin

            electrodes_meta.append(
                ElectrodeMeta(
                    index=i,
                    z_center_m=float(z_i),
                    theta_deg=float(math.degrees(th_i) % 360.0),
                    skin_center_xyz=p_skin.tolist(),
                    normal_xyz=n_skin.tolist(),
                    gel_center_xyz=p_gel.tolist(),
                    metal_center_xyz=p_metal.tolist(),
                    area_target_m2=float(e_area),
                    shape=shape,
                )
            )

            # Build gel pad i: [0, t_gel]
            mask_g = _make_conformal_mask(
                surf, uc, 0.0, uv_elec, smooth_elec,
                strip_z_center, theta_c_rad, orient_rad, d_mask_in, d_gel_top + 0.001
            )
            r0 = fresh_ref(0.0)
            r1 = fresh_ref(d_gel_top)
            g_slab = _bool_cut([r1], [r0], remove_tool=True)
            g_res = _bool_intersect(g_slab, [mask_g], remove_tool=True)
            assert len(g_res) == 1
            gel_vols[i] = g_res[0]

            # Build electrode metal plate i: [t_gel, t_gel + t_elec]
            mask_m = _make_conformal_mask(
                surf, uc, 0.0, uv_elec, smooth_elec,
                strip_z_center, theta_c_rad, orient_rad, d_gel_top - 0.0005, d_elec_top + 0.001
            )
            r1m = fresh_ref(d_gel_top)
            r2m = fresh_ref(d_elec_top)
            m_slab = _bool_cut([r2m], [r1m], remove_tool=True)
            m_res = _bool_intersect(m_slab, [mask_m], remove_tool=True)
            assert len(m_res) == 1
            metal_vols[i] = m_res[0]

            if backing_touches_skin:
                # Copy tool volume to subtract from strip_full
                g_copy = gmsh.model.occ.copy([(3, gel_vols[i])])[0][1]
                m_copy = gmsh.model.occ.copy([(3, metal_vols[i])])[0][1]
                all_elec_cut_tools.extend([g_copy, m_copy])

        if s_elec_outer is not None:
            try:
                gmsh.model.occ.remove([(3, s_elec_outer)], recursive=True)
            except Exception:
                pass

        if backing_touches_skin:
            b_res = _bool_cut(strip_full, all_elec_cut_tools, remove_tool=True)
            assert len(b_res) == 1
            backing_vol = b_res[0]

    # 3. Single global conformal Boolean fragment across ALL solids
    all_input_vols = [
        ("skin", tissue_vols["skin"]),
        ("subcutaneous_fat", tissue_vols["subcutaneous_fat"]),
        ("muscle", tissue_vols["muscle"]),
        ("tibia", tissue_vols["tibia"]),
        ("fibula", tissue_vols["fibula"]),
    ]
    for i in sorted(gel_vols):
        all_input_vols.append((f"electrode_gel_{i}", gel_vols[i]))
    for i in sorted(metal_vols):
        all_input_vols.append((f"electrode_metal_{i}", metal_vols[i]))
    if backing_vol is not None:
        all_input_vols.append(("strip_backing", backing_vol))

    # Map original volume tags -> semantic name before fragment
    in_dimtags = [(3, tag) for _, tag in all_input_vols]
    out_dimtags, out_map = gmsh.model.occ.fragment(in_dimtags, [])
    gmsh.model.occ.synchronize()

    # Check exact 1-to-1 volume mapping (zero unexpected slivers/splits)
    named_vols: dict[str, list[int]] = {}
    for (name, _), mapped in zip(all_input_vols, out_map):
        vtags = [tag for dim, tag in mapped if dim == 3]
        if len(vtags) != 1:
            raise RuntimeError(
                f"Conformal fragment split region '{name}' into {len(vtags)} volumes: {vtags}"
            )
        named_vols[name] = vtags

    unique_vols = {v[0] for v in named_vols.values()}
    if len(unique_vols) != len(all_input_vols):
        raise RuntimeError(
            f"Duplicate/collapsed volumes after fragment: {len(unique_vols)} unique vs {len(all_input_vols)} expected."
        )

    # 4. Physical Volume Groups
    vol_tags_map: dict[str, int] = {
        "skin": 1,
        "subcutaneous_fat": 2,
        "muscle": 3,
        "tibia": 4,
        "fibula": 5,
    }
    if backing_vol is not None:
        vol_tags_map["strip_backing"] = 10
    for i in sorted(gel_vols):
        vol_tags_map[f"electrode_gel_{i}"] = 100 + i
    for i in sorted(metal_vols):
        vol_tags_map[f"electrode_metal_{i}"] = 200 + i

    for name, pg_tag in vol_tags_map.items():
        gmsh.model.addPhysicalGroup(3, named_vols[name], pg_tag, name=name)

    # 5. Physical Surface Groups (interfaces & boundaries for solver BCs)
    def bdry_surfs(name: str) -> set[int]:
        b = gmsh.model.getBoundary([(3, named_vols[name][0])], oriented=False, recursive=False)
        return {tag for dim, tag in b if dim == 2}

    s_skin = bdry_surfs("skin")
    s_fat = bdry_surfs("subcutaneous_fat")
    s_muscle = bdry_surfs("muscle")
    s_tibia = bdry_surfs("tibia")
    s_fibula = bdry_surfs("fibula")

    # Classify cut planes z=0 and z=L by surface centroid z
    surf_distal: set[int] = set()
    surf_proximal: set[int] = set()
    all_surfs = {tag for _, tag in gmsh.model.getEntities(2)}
    for st in all_surfs:
        com = gmsh.model.occ.getCenterOfMass(2, st)
        if abs(com[2]) < 1e-5:
            surf_distal.add(st)
        elif abs(com[2] - L) < 1e-5:
            surf_proximal.add(st)

    s_skin_fat = s_skin & s_fat
    s_fat_muscle = s_fat & s_muscle
    s_muscle_tibia = s_muscle & s_tibia
    s_muscle_fibula = s_muscle & s_fibula

    s_backing = bdry_surfs("strip_backing") if backing_vol is not None else set()
    s_all_gel: set[int] = set()
    surf_tags_map: dict[str, tuple[int, list[int]]] = {}

    for i in sorted(gel_vols):
        sg = bdry_surfs(f"electrode_gel_{i}")
        sm = bdry_surfs(f"electrode_metal_{i}")
        s_all_gel |= sg
        s_sg = sorted(sg & s_skin)
        s_gm = sorted(sg & sm)
        if backing_vol is not None:
            s_mtop = sorted(sm & s_backing)
            # If backing does not cover sides or top, include exposed faces
            if not s_mtop:
                s_mtop = sorted(sm - sg)
        else:
            # Outer metal face furthest from skin
            s_mtop = sorted(sm - sg)
        if s_sg:
            surf_tags_map[f"surf_skin_gel_{i}"] = (1100 + i, s_sg)
        if s_gm:
            surf_tags_map[f"surf_gel_electrode_{i}"] = (1200 + i, s_gm)
        if s_mtop:
            surf_tags_map[f"surf_electrode_top_{i}"] = (1300 + i, s_mtop)

    s_skin_exposed = sorted(
        s_skin - s_skin_fat - s_all_gel - s_backing - surf_distal - surf_proximal
    )

    if s_skin_exposed:
        surf_tags_map["surf_skin_outer_exposed"] = (1001, s_skin_exposed)
    if surf_distal:
        surf_tags_map["surf_distal_cut"] = (1002, sorted(surf_distal))
    if surf_proximal:
        surf_tags_map["surf_proximal_cut"] = (1003, sorted(surf_proximal))
    if s_skin_fat:
        surf_tags_map["surf_skin_fat_interface"] = (1010, sorted(s_skin_fat))
    if s_fat_muscle:
        surf_tags_map["surf_fat_muscle_interface"] = (1011, sorted(s_fat_muscle))
    if s_muscle_tibia:
        surf_tags_map["surf_muscle_tibia_interface"] = (1012, sorted(s_muscle_tibia))
    if s_muscle_fibula:
        surf_tags_map["surf_muscle_fibula_interface"] = (1013, sorted(s_muscle_fibula))
    if backing_vol is not None and (s_skin & s_backing):
        surf_tags_map["surf_skin_backing_interface"] = (1014, sorted(s_skin & s_backing))

    for name, (pg_tag, stags) in surf_tags_map.items():
        gmsh.model.addPhysicalGroup(2, stags, pg_tag, name=name)

    # Record exact CAD volumes (m^3) for QA verification
    cad_volumes_m3 = {
        name: float(gmsh.model.occ.getMass(3, vtags[0]))
        for name, vtags in named_vols.items()
    }

    return {
        "model_name": model_name,
        "surface_model": surf,
        "volume_entities": {k: v[0] for k, v in named_vols.items()},
        "volume_physical_tags": vol_tags_map,
        "surface_physical_tags": {k: v[0] for k, v in surf_tags_map.items()},
        "surface_entities": {k: v[1] for k, v in surf_tags_map.items()},
        "cad_volumes_m3": cad_volumes_m3,
        "electrodes": electrodes_meta,
        "strip_placement": {
            "z_center_m": strip_z_center,
            "theta_deg": strip_theta_deg,
            "strip_orientation_deg": strip_orient_deg,
        },
        "backing_included": backing_vol is not None,
    }
