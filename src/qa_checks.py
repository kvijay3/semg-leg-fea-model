"""Automated QA checks: mesh quality, conformal interfaces, watertight STLs, and overlap checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import trimesh


def tet_volumes(points: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Compute signed tetrahedral volumes using corner vertices (supports tet4 & tet10)."""
    p0 = points[tets[:, 0]]
    p1 = points[tets[:, 1]]
    p2 = points[tets[:, 2]]
    p3 = points[tets[:, 3]]
    return np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0


def tet_edge_stats(points: np.ndarray, tets: np.ndarray) -> dict[str, float]:
    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    edges = np.stack([np.linalg.norm(points[tets[:, i]] - points[tets[:, j]], axis=1) for i, j in pairs], axis=1)
    min_e = edges.min(axis=1)
    max_e = edges.max(axis=1)
    aspect = max_e / np.where(min_e > 0, min_e, 1e-18)
    return {
        "min_edge_m": float(min_e.min()),
        "p01_edge_m": float(np.percentile(min_e, 1)),
        "median_edge_m": float(np.median(edges)),
        "max_edge_m": float(max_e.max()),
        "mean_edge_aspect": float(aspect.mean()),
        "p99_edge_aspect": float(np.percentile(aspect, 99)),
        "max_edge_aspect": float(aspect.max()),
    }


def check_conformal_interfaces(
    tets: np.ndarray,
    cell_regions: np.ndarray,
    region_names_by_id: dict[int, str],
) -> dict[str, Any]:
    """Verify every internal triangular face is shared conformally by exactly 2 tets."""
    c4 = tets[:, :4]
    # All 4 faces per tet sorted by node index
    f_idx = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    all_faces = np.sort(c4[:, f_idx].reshape(-1, 3), axis=1)
    tet_reg = np.repeat(cell_regions, 4)

    # Sort lexicographically to find matching face pairs
    order = np.lexsort((all_faces[:, 2], all_faces[:, 1], all_faces[:, 0]))
    sf = all_faces[order]
    sr = tet_reg[order]

    same_next = np.all(sf[1:] == sf[:-1], axis=1)
    # Count multiplicities via run-length encoding
    starts = np.concatenate([[0], np.nonzero(~same_next)[0] + 1])
    ends = np.concatenate([np.nonzero(~same_next)[0] + 1, [len(sf)]])
    counts = ends - starts

    n_boundary = int(np.sum(counts == 1))
    n_internal = int(np.sum(counts == 2))
    n_non_manifold = int(np.sum(counts > 2))

    # Count shared conformal faces per region pair
    pair_starts = starts[counts == 2]
    r_a = sr[pair_starts]
    r_b = sr[pair_starts + 1]
    diff_mask = r_a != r_b
    interface_counts: dict[str, int] = {}
    if np.any(diff_mask):
        lo = np.minimum(r_a[diff_mask], r_b[diff_mask])
        hi = np.maximum(r_a[diff_mask], r_b[diff_mask])
        pairs = np.column_stack([lo, hi])
        uniq_pairs, p_counts = np.unique(pairs, axis=0, return_counts=True)
        for (ra, rb), cnt in zip(uniq_pairs, p_counts):
            key = f"{region_names_by_id.get(int(ra), str(ra))}__{region_names_by_id.get(int(rb), str(rb))}"
            interface_counts[key] = int(cnt)

    return {
        "n_unique_faces": int(len(counts)),
        "n_boundary_faces": n_boundary,
        "n_internal_conformal_faces": n_internal,
        "n_non_manifold_faces": n_non_manifold,
        "is_manifold_conformal": (n_non_manifold == 0),
        "shared_interface_tri_counts": interface_counts,
    }


def check_stl_watertight_and_overlap(stl_exports: dict[str, str]) -> dict[str, Any]:
    """Independent trimesh check of watertightness, winding, volume, and pairwise overlaps."""
    per_part: dict[str, dict[str, Any]] = {}
    meshes: dict[str, trimesh.Trimesh] = {}

    for name, path in stl_exports.items():
        tm = trimesh.load_mesh(path, force="mesh")
        meshes[name] = tm
        per_part[name] = {
            "n_vertices": int(len(tm.vertices)),
            "n_faces": int(len(tm.faces)),
            "is_watertight": bool(tm.is_watertight),
            "is_winding_consistent": bool(tm.is_winding_consistent),
            "is_volume": bool(tm.is_volume),
            "volume_m3": float(abs(tm.volume)),
            "euler_number": int(tm.euler_number),
            "degenerate_faces": int(np.sum(tm.area_faces <= 1e-18)),
        }

    # Check interior centroid non-overlap using bbox-filtered signed containment on sampled centroids
    names = sorted(meshes.keys())
    bboxes = {n: meshes[n].bounds for n in names}

    overlap_pairs: list[dict[str, Any]] = []
    # Check strictly pairwise using face-centroid inward nudged points for touching-solid safety
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            na, nb = names[i], names[j]
            ba, bb = bboxes[na], bboxes[nb]
            # Fast AABB rejection
            if np.any(ba[1] < bb[0] - 1e-9) or np.any(bb[1] < ba[0] - 1e-9):
                continue
            # Also confirm zero volume penetration between non-nested solids via coarse interior sampling
            # Sample strictly inside mesh A by nudging triangle centroids inward along -normal
            ta = meshes[na]
            tb = meshes[nb]
            rng = np.random.default_rng(42)
            n_sample = min(60, len(ta.faces))
            idx = rng.choice(len(ta.faces), size=n_sample, replace=False)
            # Adaptive inward nudge = 2% of minimum bbox extent, capped at 0.08 mm
            min_ext = float(np.min(ba[1] - ba[0]))
            eps = min(8.0e-5, 0.02 * min_ext)
            sample_pts = ta.triangles_center[idx] - eps * ta.face_normals[idx]
            # Only test points inside tb's bounding box
            in_bb = np.all((sample_pts > bb[0]) & (sample_pts < bb[1]), axis=1)
            if not np.any(in_bb):
                continue
            cand = sample_pts[in_bb]
            # Keep only points strictly inside A to prevent grazing outside thin curved shells
            inside_a = ta.contains(cand)
            if not np.any(inside_a):
                continue
            inside_b = tb.contains(cand[inside_a])
            n_overlap = int(np.sum(inside_b))
            if n_overlap > 0:
                overlap_pairs.append(
                    {
                        "part_a": na,
                        "part_b": nb,
                        "n_overlapping_interior_samples": n_overlap,
                        "n_tested_samples": int(np.sum(inside_a)),
                    }
                )

    all_watertight = all(v["is_watertight"] for v in per_part.values())
    all_winding_ok = all(v["is_winding_consistent"] for v in per_part.values())

    return {
        "all_watertight": all_watertight,
        "all_winding_consistent": all_winding_ok,
        "n_overlapping_pairs": len(overlap_pairs),
        "overlapping_pairs": overlap_pairs,
        "per_part": per_part,
    }


def run_qa_checks(mesh_result: dict[str, Any], qa_dir: str | Path) -> dict[str, Any]:
    """Run all QA checks and save quality_report.json and overlap_check.json."""
    qa_dir = Path(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)

    manifest = mesh_result["manifest"]
    pts = mesh_result["points"]
    tets = mesh_result["tets"]
    cell_regions = mesh_result["cell_regions"]
    sicn = mesh_result["sicn"]
    gamma = mesh_result["gamma"]
    det_j = mesh_result["det_j"]

    reg_by_id = {v: k for k, v in manifest["volume_physical_tags"].items()}

    # 1. Volume conservation: mesh volume vs exact CAD volume per region
    signed_vols = tet_volumes(pts, tets)
    abs_vols = np.abs(signed_vols)
    n_inverted_tets = int(np.sum(signed_vols <= 0.0))

    region_vol_report: dict[str, dict[str, Any]] = {}
    for name, pg_tag in manifest["volume_physical_tags"].items():
        mask = cell_regions == pg_tag
        v_mesh = float(abs_vols[mask].sum())
        v_cad = float(manifest["cad_volumes_m3"][name])
        rel_err = abs(v_mesh - v_cad) / v_cad if v_cad > 0 else 0.0
        region_vol_report[name] = {
            "physical_tag": pg_tag,
            "n_tets": int(mask.sum()),
            "volume_cad_m3": v_cad,
            "volume_mesh_m3": v_mesh,
            "rel_volume_error_pct": float(100.0 * rel_err),
            "min_sicn": float(sicn[mask].min()) if np.any(mask) else None,
            "mean_sicn": float(sicn[mask].mean()) if np.any(mask) else None,
            "min_gamma": float(gamma[mask].min()) if np.any(mask) else None,
        }

    # Check non-duplicate tet connectivities (exact tet overlap check)
    sorted_tets = np.sort(tets[:, :4], axis=1)
    _, tet_counts = np.unique(sorted_tets, axis=0, return_counts=True)
    n_duplicate_tets = int(np.sum(tet_counts > 1))

    # 2. Conformal shared interface check
    conformal_report = check_conformal_interfaces(tets, cell_regions, reg_by_id)

    # 3. Edge / aspect stats
    edge_stats = tet_edge_stats(pts, tets)

    # 4. Quality report summary
    quality_report = {
        "model_name": manifest["model_name"],
        "n_nodes": manifest["n_nodes"],
        "n_tets": manifest["n_tets"],
        "element_order": manifest["element_order"],
        "n_inverted_tets_signed_vol": n_inverted_tets,
        "n_negative_det_jac_gmsh": int(np.sum(det_j <= 0.0)),
        "n_duplicate_tets": n_duplicate_tets,
        "sicn": {
            "min": float(sicn.min()),
            "p01": float(np.percentile(sicn, 1)),
            "p05": float(np.percentile(sicn, 5)),
            "median": float(np.median(sicn)),
            "mean": float(sicn.mean()),
            "max": float(sicn.max()),
        },
        "gamma": {
            "min": float(gamma.min()),
            "p01": float(np.percentile(gamma, 1)),
            "median": float(np.median(gamma)),
            "mean": float(gamma.mean()),
            "max": float(gamma.max()),
        },
        "det_jac": {
            "min": float(det_j.min()),
            "p01": float(np.percentile(det_j, 1)),
            "mean": float(det_j.mean()),
        },
        "edges": edge_stats,
        "conformal_interfaces": conformal_report,
        "per_region": region_vol_report,
        "total_cad_volume_m3": float(sum(manifest["cad_volumes_m3"].values())),
        "total_mesh_volume_m3": float(abs_vols.sum()),
        "total_rel_volume_error_pct": float(
            100.0 * abs(abs_vols.sum() - sum(manifest["cad_volumes_m3"].values()))
            / sum(manifest["cad_volumes_m3"].values())
        ),
    }

    with open(qa_dir / "quality_report.json", "w", encoding="utf-8") as fh:
        json.dump(quality_report, fh, indent=2)

    # 5. STL watertight + overlap check (if STLs were exported)
    overlap_report: dict[str, Any] = {"skipped": True}
    stl_exports = manifest["exports"].get("stl", {})
    if stl_exports:
        overlap_report = check_stl_watertight_and_overlap(stl_exports)
        overlap_report["n_duplicate_tets"] = n_duplicate_tets
        overlap_report["conformal_non_manifold_faces"] = conformal_report["n_non_manifold_faces"]
        with open(qa_dir / "overlap_check.json", "w", encoding="utf-8") as fh:
            json.dump(overlap_report, fh, indent=2)

    return {"quality_report": quality_report, "overlap_report": overlap_report}
