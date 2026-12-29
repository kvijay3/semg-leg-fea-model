"""Configuration loader, parameter validator, and Gabriel 1996 4-Cole-Cole evaluator."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_landmark_placement(cfg: dict[str, Any]) -> tuple[float, float, float]:
    """Return (z_center_m, theta_deg, strip_orientation_deg) from named landmarks."""
    landmarks = cfg["landmarks"]
    pl = cfg["electrode_strip"]["placement"]

    z_lm = pl["z_landmark"]
    if z_lm not in landmarks or "z_m" not in landmarks[z_lm]:
        raise ValueError(f"Unknown axial landmark '{z_lm}'. Available: {[k for k, v in landmarks.items() if 'z_m' in v]}")
    z_center = float(landmarks[z_lm]["z_m"]) + float(pl["z_offset_m"])

    t_lm = pl["theta_landmark"]
    if t_lm not in landmarks or "theta_deg" not in landmarks[t_lm]:
        raise ValueError(
            f"Unknown angular landmark '{t_lm}'. Available: {[k for k, v in landmarks.items() if 'theta_deg' in v]}"
        )
    theta_deg = (float(landmarks[t_lm]["theta_deg"]) + float(pl["theta_offset_deg"])) % 360.0
    orient_deg = float(pl.get("strip_orientation_deg", 0.0))
    return z_center, theta_deg, orient_deg


def validate_stage1_config(cfg: dict[str, Any]) -> list[str]:
    """Validate geometric sanity, bone clearances, and strip bounds. Returns warnings."""
    warnings: list[str] = []
    leg = cfg["leg"]
    strip = cfg["electrode_strip"]

    L = float(leg["length_m"])
    rx = float(leg["skin_radius_ap_m"])
    ry = float(leg["skin_radius_ml_m"])
    t_skin = float(leg["skin_thickness_m"])
    t_fat = float(leg["fat_thickness_m"])
    d_scale = float(leg.get("distal_scale", 1.0))
    p_scale = float(leg.get("proximal_scale", 1.0))

    if L <= 0 or rx <= 0 or ry <= 0:
        raise ValueError("Leg length and skin radii must be positive.")
    if t_skin <= 0 or t_fat <= 0:
        raise ValueError("Skin and fat thicknesses must be positive.")

    min_scale = min(d_scale, p_scale)
    m_rx = rx * min_scale - t_skin - t_fat
    m_ry = ry * min_scale - t_skin - t_fat
    if m_rx <= 0.015 or m_ry <= 0.015:
        raise ValueError(
            f"Muscle cross-section too small after skin+fat offsets: ({m_rx:.4f}, {m_ry:.4f}) m."
        )

    # Check tibia & fibula sit strictly inside muscle with clearance (sample boundary)
    min_clr_req = float(leg.get("min_bone_clearance_m", 0.002))
    ang = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    bone_pts = {}
    for bname in ("tibia", "fibula"):
        b = leg[bname]
        rot = math.radians(float(b.get("rotation_deg", 0.0)))
        brx, bry = float(b["radius_ap_m"]), float(b["radius_ml_m"])
        cx, cy = float(b["center_x_m"]), float(b["center_y_m"])
        lx, ly = brx * np.cos(ang), bry * np.sin(ang)
        bx = cx + lx * math.cos(rot) - ly * math.sin(rot)
        by = cy + lx * math.sin(rot) + ly * math.cos(rot)
        bone_pts[bname] = np.column_stack([bx, by])

        # Normalized ellipse radius in muscle cross-section
        rn = np.sqrt((bx / m_rx) ** 2 + (by / m_ry) ** 2)
        if np.max(rn) >= 1.0:
            raise ValueError(f"{bname} protrudes outside the muscle boundary (max r_norm={np.max(rn):.3f}).")
        approx_clr = np.min((1.0 - rn) * min(m_rx, m_ry))
        if approx_clr < min_clr_req:
            warnings.append(
                f"{bname} clearance to muscle wall (~{approx_clr*1e3:.2f} mm) is below min_bone_clearance_m "
                f"({min_clr_req*1e3:.2f} mm)."
            )

    # Check bone-to-bone minimum distance
    d_mat = np.linalg.norm(
        bone_pts["tibia"][:, None, :] - bone_pts["fibula"][None, :, :], axis=2
    )
    min_b2b = float(np.min(d_mat))
    if min_b2b <= 0.001:
        raise ValueError(f"Tibia and fibula overlap or are closer than 1 mm (min dist={min_b2b*1e3:.2f} mm).")
    if min_b2b < min_clr_req:
        warnings.append(f"Interosseous tibia-fibula gap (~{min_b2b*1e3:.2f} mm) < {min_clr_req*1e3:.2f} mm.")

    # Check electrode strip geometry
    if strip.get("enabled", True):
        n = int(strip["count"])
        shape = str(strip["shape"]).lower()
        if n < 1:
            raise ValueError("electrode_strip.count must be >= 1.")
        if shape not in {"circular", "rectangular", "rounded_rect", "oval"}:
            raise ValueError(f"Unsupported electrode shape '{shape}'.")
        pitch = float(strip["pitch_m"])
        if shape == "circular":
            ew = el = float(strip["diameter_m"])
        else:
            ew = float(strip["width_m"])
            el = float(strip["length_m"])
        if n > 1 and pitch <= ew * 1.05:
            raise ValueError(
                f"Electrode pitch ({pitch*1e3:.2f} mm) must exceed electrode along-strip width ({ew*1e3:.2f} mm) by >= 5%."
            )
        if float(strip["gel_thickness_m"]) <= 0:
            raise ValueError("gel_thickness_m must be > 0.")
        if float(strip["electrode_thickness_m"]) <= 0:
            raise ValueError("electrode_thickness_m must be > 0.")
        if float(strip["backing_thickness_m"]) <= 0:
            raise ValueError("backing_thickness_m must be > 0.")

        z_center, _, orient_deg = resolve_landmark_placement(cfg)
        half_along = 0.5 * ((n - 1) * pitch + ew) + float(strip["backing_margin_along_m"])
        half_across = 0.5 * el + float(strip["backing_margin_across_m"])
        ca = abs(math.cos(math.radians(orient_deg)))
        sa = abs(math.sin(math.radians(orient_deg)))
        z_half_extent = half_along * ca + half_across * sa
        if z_center - z_half_extent <= 0.002 or z_center + z_half_extent >= L - 0.002:
            raise ValueError(
                f"Electrode strip extends past leg cut planes: z in [{z_center - z_half_extent:.4f}, "
                f"{z_center + z_half_extent:.4f}] m vs leg [0.0, {L:.4f}] m."
            )

    return warnings


def eval_cole_cole(model: dict[str, Any], freq_hz: float, eps0: float) -> tuple[float, float]:
    """Evaluate Gabriel et al. (1996) 4-Cole-Cole complex permittivity at freq_hz.

    Returns:
        (sigma_s_per_m, epsilon_r)
    """
    omega = 2.0 * math.pi * float(freq_hz)
    eps_hat = complex(float(model["eps_inf"]), 0.0)
    for pole in model["poles"]:
        d_eps = float(pole["delta_eps"])
        if d_eps == 0.0:
            continue
        tau = float(pole["tau_s"])
        alpha = float(pole["alpha"])
        eps_hat += d_eps / (1.0 + (1j * omega * tau) ** (1.0 - alpha))
    sigma_i = float(model["sigma_i"])
    eps_hat += sigma_i / (1j * omega * eps0)

    eps_r = float(eps_hat.real)
    sigma = float(-omega * eps0 * eps_hat.imag)
    return sigma, eps_r


def get_material_properties_at_freq(
    materials_cfg: dict[str, Any], freq_hz: float
) -> dict[str, dict[str, Any]]:
    """Evaluate all biological and device materials at the specified frequency (Hz)."""
    eps0 = float(materials_cfg["constants"]["epsilon_0_f_per_m"])
    out: dict[str, dict[str, Any]] = {}

    for key, m in materials_cfg["cole_cole_models"].items():
        sigma, eps_r = eval_cole_cole(m, freq_hz, eps0)
        out[key] = {
            "label": m["label"],
            "sigma_s_per_m": sigma,
            "epsilon_r": eps_r,
            "anisotropic": False,
            "source": m["source"],
            "is_estimate": bool(m["is_estimate"]),
            "notes": m["notes"],
        }

    for key, m in materials_cfg["direct_models"].items():
        if "sigma_parallel_s_per_m" in m:
            eps_ref = m["epsilon_r_source_cole_cole"]
            _, eps_r = eval_cole_cole(materials_cfg["cole_cole_models"][eps_ref], freq_hz, eps0)
            out[key] = {
                "label": m["label"],
                "sigma_parallel_s_per_m": float(m["sigma_parallel_s_per_m"]),
                "sigma_transverse_s_per_m": float(m["sigma_transverse_s_per_m"]),
                "anisotropy_ratio": float(m["anisotropy_ratio"]),
                "epsilon_r": eps_r,
                "anisotropic": True,
                "source": m["source"],
                "is_estimate": bool(m["is_estimate"]),
                "notes": m["notes"],
            }
        else:
            out[key] = {
                "label": m["label"],
                "sigma_s_per_m": float(m["sigma_s_per_m"]),
                "epsilon_r": float(m["epsilon_r"]),
                "anisotropic": False,
                "source": m["source"],
                "is_estimate": bool(m["is_estimate"]),
                "notes": m["notes"],
            }

    return out


def export_materials_table_csv(
    materials_cfg: dict[str, Any], out_csv: str | Path
) -> list[dict[str, Any]]:
    """Compute and write editable CSV lookup table across all target sEMG frequencies."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    freqs = [float(f) for f in materials_cfg["target_frequencies_hz"]]
    rows: list[dict[str, Any]] = []

    for f in freqs:
        props = get_material_properties_at_freq(materials_cfg, f)
        for key, p in props.items():
            if p["anisotropic"]:
                rows.append(
                    {
                        "material_id": key,
                        "label": p["label"],
                        "frequency_hz": f,
                        "sigma_iso_or_perp_s_per_m": round(p["sigma_transverse_s_per_m"], 6),
                        "sigma_parallel_s_per_m": round(p["sigma_parallel_s_per_m"], 6),
                        "epsilon_r": round(p["epsilon_r"], 2),
                        "is_estimate": p["is_estimate"],
                        "source": p["source"],
                        "notes": p["notes"],
                    }
                )
            else:
                rows.append(
                    {
                        "material_id": key,
                        "label": p["label"],
                        "frequency_hz": f,
                        "sigma_iso_or_perp_s_per_m": round(p["sigma_s_per_m"], 8),
                        "sigma_parallel_s_per_m": "",
                        "epsilon_r": round(p["epsilon_r"], 2),
                        "is_estimate": p["is_estimate"],
                        "source": p["source"],
                        "notes": p["notes"],
                    }
                )

    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows
