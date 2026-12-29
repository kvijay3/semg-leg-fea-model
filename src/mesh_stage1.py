"""Conformal tetrahedral meshing, local refinement, and CAD/mesh export for Stage 1."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import gmsh
import meshio
import numpy as np

from src.config_loader import validate_stage1_config
from src.fibre_directions import compute_muscle_fibre_vectors
from src.geometry_stage1 import build_stage1_geometry


def _setup_mesh_refinement(geo_info: dict[str, Any], mesh_cfg: dict[str, Any]) -> None:
    """Configure smooth mesh size fields: refined under electrodes and through skin."""
    sz_max = float(mesh_cfg["size_global_max_m"])
    sz_min = float(mesh_cfg["size_global_min_m"])
    sz_skin = float(mesh_cfg["size_skin_m"])
    sz_skin_strip = float(mesh_cfg["size_skin_under_strip_m"])
    sz_fat_strip = float(mesh_cfg["size_fat_under_strip_m"])
    sz_elec = float(mesh_cfg["size_electrode_m"])
    sz_back = float(mesh_cfg["size_backing_m"])
    sz_bone = float(mesh_cfg["size_bone_m"])
    d_min = float(mesh_cfg["refine_dist_min_m"])
    d_max = float(mesh_cfg["refine_dist_max_m"])

    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", sz_min)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", sz_max)
    gmsh.option.setNumber("Mesh.CharacteristicLengthExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromPoints", 0)
    gmsh.option.setNumber("Mesh.CharacteristicLengthFromCurvature", 0)

    vol_entities = geo_info["volume_entities"]
    surf_entities = geo_info["surface_entities"]

    field_ids: list[int] = []

    # 1. Baseline size on bones
    bone_vols = [vol_entities["tibia"], vol_entities["fibula"]]
    f_bone = gmsh.model.mesh.field.add("Constant")
    gmsh.model.mesh.field.setNumbers(f_bone, "VolumesList", bone_vols)
    gmsh.model.mesh.field.setNumber(f_bone, "VIn", sz_bone)
    gmsh.model.mesh.field.setNumber(f_bone, "VOut", sz_max)
    field_ids.append(f_bone)

    # 2. Baseline size through skin globally (moderate, refined near electrodes below)
    f_skin = gmsh.model.mesh.field.add("Constant")
    gmsh.model.mesh.field.setNumbers(f_skin, "VolumesList", [vol_entities["skin"]])
    gmsh.model.mesh.field.setNumber(f_skin, "VIn", sz_skin)
    gmsh.model.mesh.field.setNumber(f_skin, "VOut", sz_max)
    field_ids.append(f_skin)

    # 3. Backing substrate size
    if geo_info["backing_included"]:
        f_back = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumbers(f_back, "VolumesList", [vol_entities["strip_backing"]])
        gmsh.model.mesh.field.setNumber(f_back, "VIn", sz_back)
        gmsh.model.mesh.field.setNumber(f_back, "VOut", sz_max)
        field_ids.append(f_back)

    # 4. Electrode gel & metal volume sizes + proximity refinement into skin/fat/muscle
    elec_vols = [
        tag for name, tag in vol_entities.items()
        if name.startswith("electrode_gel_") or name.startswith("electrode_metal_")
    ]
    if elec_vols:
        f_elec = gmsh.model.mesh.field.add("Constant")
        gmsh.model.mesh.field.setNumbers(f_elec, "VolumesList", elec_vols)
        gmsh.model.mesh.field.setNumber(f_elec, "VIn", sz_elec)
        gmsh.model.mesh.field.setNumber(f_elec, "VOut", sz_max)
        field_ids.append(f_elec)

        # Skin-gel contact faces drive smooth radial refinement into skin, fat, muscle
        contact_surfs: list[int] = []
        for sname, stags in surf_entities.items():
            if sname.startswith("surf_skin_gel_"):
                contact_surfs.extend(stags)
        if contact_surfs:
            f_dist = gmsh.model.mesh.field.add("Distance")
            gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", contact_surfs)
            gmsh.model.mesh.field.setNumber(f_dist, "Sampling", 40)

            f_th = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
            gmsh.model.mesh.field.setNumber(f_th, "SizeMin", sz_skin_strip)
            gmsh.model.mesh.field.setNumber(f_th, "SizeMax", sz_max)
            gmsh.model.mesh.field.setNumber(f_th, "DistMin", d_min)
            gmsh.model.mesh.field.setNumber(f_th, "DistMax", d_max)
            field_ids.append(f_th)

            # Cap refinement smoothly in subcutaneous fat under strip
            f_th_fat = gmsh.model.mesh.field.add("Threshold")
            gmsh.model.mesh.field.setNumber(f_th_fat, "InField", f_dist)
            gmsh.model.mesh.field.setNumber(f_th_fat, "SizeMin", sz_fat_strip)
            gmsh.model.mesh.field.setNumber(f_th_fat, "SizeMax", sz_max)
            gmsh.model.mesh.field.setNumber(f_th_fat, "DistMin", 0.004)
            gmsh.model.mesh.field.setNumber(f_th_fat, "DistMax", d_max)
            field_ids.append(f_th_fat)

    f_min = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", field_ids)
    gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

    gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay 2D
    gmsh.option.setNumber("Mesh.Algorithm3D", int(mesh_cfg.get("algorithm_3d", 1)))
    gmsh.option.setNumber("Mesh.ElementOrder", int(mesh_cfg.get("element_order", 1)))
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.option.setNumber("Mesh.SaveAll", 0)  # Save only physical groups for clean FEniCSx/Elmer import


def _export_step_files(geo_info: dict[str, Any], cad_dir: Path) -> dict[str, str]:
    """Export full Stage 1 assembly STEP and isolated electrode strip STEP."""
    cad_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    full_step = cad_dir / "stage1_assembly.step"
    gmsh.write(str(full_step))
    exported["assembly_step"] = str(full_step)

    # Export isolated strip volumes via temporary save of selected entities
    strip_tags = [
        tag for name, tag in geo_info["volume_entities"].items()
        if name.startswith("electrode_") or name == "strip_backing"
    ]
    if strip_tags:
        strip_step = cad_dir / "stage1_electrode_strip.step"
        # Build a clean copy into a temporary model so the active mesh model is untouched
        active_name = gmsh.model.getCurrent()
        tmp_brep = cad_dir / "_tmp_strip.brep"
        gmsh.model.occ.synchronize()
        # Export only strip solids using gmsh BREP/STEP via visibility? Safer: copy model
        gmsh.model.add("strip_only_export")
        gmsh.model.setCurrent(active_name)
        # Collect boundary curves/surfaces? Easiest reliable method: re-write with saveAll=0
        # Actually Gmsh can write a STEP of only selected entities by temporarily removing others
        # inside a cloned .brep! Let's write full brep -> load in temp model -> keep strip -> write STEP.
        full_brep = cad_dir / "_tmp_full.brep"
        gmsh.write(str(full_brep))
        gmsh.model.setCurrent("strip_only_export")
        gmsh.merge(str(full_brep))
        gmsh.model.occ.synchronize()
        # Map volumes by matching center of mass to original strip volumes
        gmsh.model.setCurrent(active_name)
        strip_coms = [gmsh.model.occ.getCenterOfMass(3, t) for t in strip_tags]
        gmsh.model.setCurrent("strip_only_export")
        all_tmp_vols = [t for _, t in gmsh.model.getEntities(3)]
        to_remove = []
        for tv in all_tmp_vols:
            com = gmsh.model.occ.getCenterOfMass(3, tv)
            is_strip = any(
                math.dist(com, sc) < 1e-6 for sc in strip_coms
            )
            if not is_strip:
                to_remove.append((3, tv))
        if to_remove:
            gmsh.model.occ.remove(to_remove, recursive=True)
            gmsh.model.occ.synchronize()
        gmsh.write(str(strip_step))
        gmsh.model.remove()
        gmsh.model.setCurrent(active_name)
        full_brep.unlink(missing_ok=True)
        tmp_brep.unlink(missing_ok=True)
        exported["strip_step"] = str(strip_step)

    return exported


def _export_stls_per_region(geo_info: dict[str, Any], stl_dir: Path) -> dict[str, str]:
    """Export one watertight binary STL per volume region from the conformal surface mesh."""
    stl_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    nodes = node_coords.reshape(-1, 3)
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

    for name, vtag in geo_info["volume_entities"].items():
        b_surfs = gmsh.model.getBoundary([(3, vtag)], oriented=True, recursive=False)
        tris_all: list[np.ndarray] = []
        for dim, signed_stag in b_surfs:
            if dim != 2:
                continue
            stag = abs(signed_stag)
            elem_types, _, elem_nodes = gmsh.model.mesh.getElements(2, stag)
            for et, en in zip(elem_types, elem_nodes):
                if et == 2:  # linear triangle (3 nodes)
                    arr = en.reshape(-1, 3)
                elif et == 9:  # quadratic triangle (6 nodes -> corner tris)
                    arr = en.reshape(-1, 6)[:, :3]
                else:
                    continue
                idx = np.vectorize(tag_to_idx.__getitem__)(arr.astype(np.int64))
                if signed_stag < 0:
                    idx = idx[:, [0, 2, 1]]
                tris_all.append(idx)
        if not tris_all:
            continue
        tris = np.vstack(tris_all)
        used = np.unique(tris)
        remap = np.full(len(nodes), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        local_pts = nodes[used]
        local_tris = remap[tris]

        out_path = stl_dir / f"{name}.stl"
        meshio.write(
            str(out_path),
            meshio.Mesh(points=local_pts, cells=[("triangle", local_tris)]),
            file_format="stl",
        )
        exported[name] = str(out_path)

    return exported


def _export_vtu_with_metadata(
    geo_info: dict[str, Any],
    cfg: dict[str, Any],
    vtu_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Export conformal tetrahedral volume mesh to .vtu with region tags & muscle fibres.

    Returns (points, tets, cell_region_tags, fibre_vectors).
    """
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    points = node_coords.reshape(-1, 3)
    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

    # Collect tetrahedra per physical volume group
    tet_list: list[np.ndarray] = []
    region_list: list[np.ndarray] = []
    cell_type_name = "tetra"

    for name, pg_tag in sorted(geo_info["volume_physical_tags"].items(), key=lambda kv: kv[1]):
        vtag = geo_info["volume_entities"][name]
        elem_types, _, elem_nodes = gmsh.model.mesh.getElements(3, vtag)
        for et, en in zip(elem_types, elem_nodes):
            if et == 4:  # 4-node linear tet
                arr = en.reshape(-1, 4).astype(np.int64)
                cell_type_name = "tetra"
            elif et == 11:  # 10-node quadratic tet
                arr = en.reshape(-1, 10).astype(np.int64)
                cell_type_name = "tetra10"
            else:
                continue
            idx = np.vectorize(tag_to_idx.__getitem__)(arr)
            tet_list.append(idx)
            region_list.append(np.full(len(idx), pg_tag, dtype=np.int32))

    tets = np.vstack(tet_list)
    cell_regions = np.concatenate(region_list)

    # Compact to only nodes referenced by volume elements (clean mesh)
    used_nodes = np.unique(tets)
    remap = np.full(len(points), -1, dtype=np.int64)
    remap[used_nodes] = np.arange(len(used_nodes))
    pts_used = points[used_nodes]
    tets_used = remap[tets]

    # Compute centroids on corner vertices for fibre assignment
    centroids = pts_used[tets_used[:, :4]].mean(axis=1)
    muscle_tag = geo_info["volume_physical_tags"]["muscle"]
    fibres = compute_muscle_fibre_vectors(
        centroids, cell_regions == muscle_tag, cfg.get("muscle_fibres")
    )

    # Build VTU meshio object
    vtu_path.parent.mkdir(parents=True, exist_ok=True)
    m = meshio.Mesh(
        points=pts_used,
        cells=[(cell_type_name, tets_used)],
        cell_data={
            "region_id": [cell_regions],
            "muscle_fibre": [fibres],
        },
    )
    meshio.write(str(vtu_path), m, file_format="vtu")
    return pts_used, tets_used, cell_regions, fibres


def generate_stage1_mesh(
    cfg: dict[str, Any],
    out_dir: str | Path,
    size_scale: float = 1.0,
    export_cad: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Build Stage 1 geometry, generate conformal mesh, export STEP/STL/.msh/.vtu + manifest.

    Args:
        size_scale: multiplies all mesh sizes (e.g., 0.7 for finer mesh in convergence study).
    """
    warnings = validate_stage1_config(cfg)
    out_dir = Path(out_dir)
    cad_dir = out_dir / "cad"
    stl_dir = cad_dir / "stl"
    mesh_dir = out_dir / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # Clone mesh config with size_scale applied
    mesh_cfg = dict(cfg["mesh"])
    if abs(size_scale - 1.0) > 1e-12:
        for k in (
            "size_global_max_m",
            "size_global_min_m",
            "size_skin_m",
            "size_skin_under_strip_m",
            "size_fat_under_strip_m",
            "size_electrode_m",
            "size_backing_m",
            "size_bone_m",
        ):
            mesh_cfg[k] = float(mesh_cfg[k]) * size_scale

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        geo_info = build_stage1_geometry(cfg)

        step_exports: dict[str, str] = {}
        if export_cad and mesh_cfg.get("export_step", True):
            step_exports = _export_step_files(geo_info, cad_dir)

        _setup_mesh_refinement(geo_info, mesh_cfg)
        gmsh.model.mesh.generate(3)

        n_opt = int(mesh_cfg.get("optimize_iterations", 5))
        if n_opt > 0:
            gmsh.model.mesh.optimize("Gmsh", niter=n_opt)
        if mesh_cfg.get("optimize_netgen", True):
            try:
                gmsh.model.mesh.optimize("Netgen", niter=3)
            except Exception:
                pass

        # Re-ensure element order after optimization
        order = int(mesh_cfg.get("element_order", 1))
        if order > 1:
            gmsh.model.mesh.setOrder(order)

        # Export .msh v4.1 (FEniCSx / DOLFINx)
        mesh_exports: dict[str, str] = {}
        if mesh_cfg.get("export_msh_v41", True):
            p_v41 = mesh_dir / "stage1_v41.msh"
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.write(str(p_v41))
            mesh_exports["msh_v41"] = str(p_v41)

        # Export .msh v2.2 (ElmerGrid / legacy)
        if mesh_cfg.get("export_msh_v22", True):
            p_v22 = mesh_dir / "stage1_v22.msh"
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.write(str(p_v22))
            mesh_exports["msh_v22"] = str(p_v22)

        # Export per-region watertight STLs
        stl_exports: dict[str, str] = {}
        if export_cad and mesh_cfg.get("export_stl_per_surface", True):
            stl_exports = _export_stls_per_region(geo_info, stl_dir)

        # Export .vtu with region_id and muscle_fibre
        vtu_path = mesh_dir / "stage1.vtu"
        pts, tets, cell_regions, fibres = _export_vtu_with_metadata(geo_info, cfg, vtu_path)
        mesh_exports["vtu"] = str(vtu_path)

        # Collect element quality metrics directly from Gmsh
        tet_type = 4 if order == 1 else 11
        tet_tags, _ = gmsh.model.mesh.getElementsByType(tet_type)
        sicn = gmsh.model.mesh.getElementQualities(tet_tags, "minSICN")
        gamma = gmsh.model.mesh.getElementQualities(tet_tags, "gamma")
        det_j = gmsh.model.mesh.getElementQualities(tet_tags, "minDetJac")

        # Bounding box
        bb_min = pts.min(axis=0).tolist()
        bb_max = pts.max(axis=0).tolist()

        # Save manifest JSON
        manifest = {
            "model_name": cfg["model"]["name"],
            "units": "m",
            "coordinate_system": {
                "handedness": "right-handed",
                "origin": "center of distal cut plane (just above ankle malleoli)",
                "+X": "anterior (tibial crest, theta=0 deg)",
                "+Y": "medial (right leg inner aspect, theta=+90 deg)",
                "-Y": "lateral (right leg outer aspect / fibula side, theta=-90/270 deg)",
                "+Z": "proximal (toward knee)",
            },
            "solver_target": "FEniCSx / DOLFINx (.msh v4.1) and Elmer FEM (.msh v2.2) + ParaView (.vtu)",
            "element_order": order,
            "size_scale": size_scale,
            "n_nodes": int(pts.shape[0]),
            "n_tets": int(tets.shape[0]),
            "bbox_min_m": bb_min,
            "bbox_max_m": bb_max,
            "volume_physical_tags": geo_info["volume_physical_tags"],
            "surface_physical_tags": geo_info["surface_physical_tags"],
            "cad_volumes_m3": geo_info["cad_volumes_m3"],
            "strip_placement": geo_info["strip_placement"],
            "electrodes": [
                {
                    "index": e.index,
                    "z_center_m": e.z_center_m,
                    "theta_deg": e.theta_deg,
                    "skin_center_xyz_m": e.skin_center_xyz,
                    "normal_xyz": e.normal_xyz,
                    "gel_center_xyz_m": e.gel_center_xyz,
                    "metal_center_xyz_m": e.metal_center_xyz,
                    "area_target_m2": e.area_target_m2,
                    "shape": e.shape,
                }
                for e in geo_info["electrodes"]
            ],
            "gmsh_quality_summary": {
                "min_sicn": float(np.min(sicn)),
                "p01_sicn": float(np.percentile(sicn, 1)),
                "mean_sicn": float(np.mean(sicn)),
                "min_gamma": float(np.min(gamma)),
                "p01_gamma": float(np.percentile(gamma, 1)),
                "mean_gamma": float(np.mean(gamma)),
                "min_det_jac": float(np.min(det_j)),
                "n_negative_jac": int(np.sum(det_j <= 0.0)),
            },
            "exports": {
                "mesh": mesh_exports,
                "step": step_exports,
                "stl": stl_exports,
            },
            "config_warnings": warnings,
        }
        manifest_path = mesh_dir / "mesh_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)

        return {
            "manifest": manifest,
            "manifest_path": str(manifest_path),
            "points": pts,
            "tets": tets,
            "cell_regions": cell_regions,
            "fibres": fibres,
            "sicn": sicn,
            "gamma": gamma,
            "det_j": det_j,
        }
    finally:
        gmsh.finalize()
