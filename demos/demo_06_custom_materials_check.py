#!/usr/bin/env python3
"""Demo 06: Explore the verified tissue conductivity & permittivity table across sEMG frequencies."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import get_material_properties_at_freq, load_yaml


def main() -> None:
    mat_cfg = load_yaml(ROOT / "config" / "materials.yaml")
    freqs = [10.0, 50.0, 100.0, 200.0, 500.0, 1000.0]

    for freq in [100.0, 500.0]:
        props = get_material_properties_at_freq(mat_cfg, freq)
        print(f"\n=== Tissue Properties @ {freq:.0f} Hz (from config/materials.yaml) ===")
        print(f"  {'Material':<30} | {'σ (S/m)':<20} | {'εᵣ':>12} | {'Estimate?'}")
        print("  " + "-" * 78)
        for name, d in props.items():
            if d.get("anisotropic"):
                sig = f"{d['sigma_parallel_s_per_m']:.3g} ∥ / {d['sigma_transverse_s_per_m']:.3g} ⊥"
            else:
                sig = f"{d['sigma_s_per_m']:.4g}"
            eps = d.get("epsilon_r", float("nan"))
            eps_s = f"{eps:.3g}" if isinstance(eps, (int, float)) else "—"
            est = "YES (estimate)" if d.get("is_estimate") else "no"
            print(f"  {name:<30} | {sig:<20} | {eps_s:>12} | {est}")

    print("\nSupported sweep frequencies in materials table:", freqs)
    print("Full CSV + citations: docs/materials_table_semg.csv & docs/materials_sources.md")


if __name__ == "__main__":
    main()
