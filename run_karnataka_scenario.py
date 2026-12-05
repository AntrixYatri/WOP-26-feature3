"""Realistic India / Karnataka Feature 3 scenario verification script.

Models a 1.2 km x 1.2 km (10 m resolution, EPSG:32643 UTM Zone 43N) corridor
spanning arid dryland plains (Pavagada / Tumakuru) through irrigated cropland,
areca/coffee plantations, peri-urban settlements, and Western Ghats forest edge:

  * Solar & Utility Site Screening:
      - pass:       pavagada_dryland_parcel (flat barren, high GHI 6.0, near 220 kV substation)
      - soft_flag:  mandya_irrigated_paddy (prime multi-season irrigated cropland, NDVI ~0.67)
      - soft_flag:  chikmagalur_areca_plantation (tree-crop plantation)
      - fail:       bhadra_reserve_forest_overlap (protected reserve forest overlap)
      - fail:       kaveri_tank_wetland (water/tank wetland cover)
      - fail:       tumakuru_periurban_settlement (dense built-up)
      - fail:       ghat_steep_ridge (steep ~18.5 deg slope > 8 deg threshold)
  * Transmission Corridor Encroachment:
      - 220 kV KPTCL/BESCOM multi-span corridor (RoW 35 m + 10 m safety margin)
        with before/after encroachment change and 25 m Western Ghats canopy height.
  * Telecom RF Clutter & Attenuation:
      - Candidate links across Pavagada open dryland, Tumakuru suburban fringe,
        low 3 m scrub vs. tall 25 m Malnad dense forest (confirming tall dense
        forest incurs strictly higher attenuation and tower height than low scrub).

Outputs are written to ``outputs/karnataka_scenario/`` without touching
``outputs/feature3_demo/`` or test fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon

from site_feasibility import (
    EXTENDED_CLASS_NAMES,
    EXTENDED_CLASS_SCHEME,
    LandCoverMap,
    ProvenanceMetadata,
    SolarScreeningConfig,
    TelecomRFConfig,
    TransmissionCorridorConfig,
    evaluate_telecom_links,
    run_site_feasibility_pipeline,
)


def _build_karnataka_land_cover(
    labels: np.ndarray,
    suburban_mask: np.ndarray | None = None,
    scene_label: str = "karnataka_s2_2026_postmonsoon",
) -> LandCoverMap:
    h, w = labels.shape
    probs = np.full((len(EXTENDED_CLASS_NAMES), h, w), 0.02, dtype=np.float32)
    for cls_idx in range(len(EXTENDED_CLASS_NAMES)):
        probs[cls_idx, labels == cls_idx] = 0.88
    if suburban_mask is not None:
        # Mixed urban + open probabilities (< 0.70 urban prob -> suburban clutter)
        probs[1, suburban_mask] = 0.50
        probs[4, suburban_mask] = 0.40
    probs = probs / probs.sum(axis=0, keepdims=True)
    return LandCoverMap(
        labels=labels.astype(np.int32),
        probabilities=probs,
        confidence=probs.max(axis=0),
        class_names=EXTENDED_CLASS_NAMES,
        scheme=EXTENDED_CLASS_SCHEME,
        transform=from_origin(700000.0, 1550000.0, 10.0, 10.0),  # EPSG:32643 (Karnataka UTM 43N)
        crs="EPSG:32643",
        provenance=ProvenanceMetadata(
            prediction_source="fitted_model",
            is_fallback=False,
            scheme=EXTENDED_CLASS_SCHEME,
            model_backend="numpy",
            weights_path="outputs/demo_weights/land_cover_head_extended.npz",
            backbone_model="terramind_v1_base",
            input_scene=scene_label,
        ),
    )


def run_karnataka_scenario(output_dir: str | Path = "outputs/karnataka_scenario") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 120x120 grid (1200 m x 1200 m at 10 m):
    # Origin: x in [700000, 701200], y in [1548800, 1550000]
    ox, oy_top = 700000.0, 1550000.0
    h, w = 120, 120
    # Extended class IDs: 0=water, 1=urban, 2=forest, 3=agriculture, 4=barren, 5=plantation
    labels_after = np.full((h, w), 4, dtype=np.int32)  # default arid barren

    # Row 0..39 (y=1549600..1550000):
    #   col 0..39:   barren (4)      -> Pavagada dryland solar zone
    #   col 40..79:  agriculture (3) -> Mandya irrigated paddy
    #   col 80..119: plantation (5)  -> Chikmagalur areca/coffee plantation
    labels_after[0:40, 40:80] = 3
    labels_after[0:40, 80:120] = 5

    # Row 40..79 (y=1549200..1549600):
    #   col 0..39:   water (0)       -> Kaveri tank / wetland
    #   col 40..79:  urban (1)       -> Tumakuru peri-urban (left half dense urban, right half suburban)
    #   col 80..119: forest (2)      -> Western Ghats / Malnad tall dense forest
    labels_after[40:80, 0:40] = 0
    labels_after[40:80, 40:80] = 1
    labels_after[40:80, 80:120] = 2

    suburban_mask = np.zeros((h, w), dtype=bool)
    suburban_mask[40:80, 60:80] = True

    # Row 80..119 (y=1548800..1549200):
    #   col 0..59:   barren (4) overlapping Bhadra Reserve Forest boundary
    #   col 60..119: barren (4) on steep Western Ghats escarpment (~18.5 deg slope)

    # Multi-date before map: Western Ghats forest edge (cols 80..119, rows 40..79) was previously 50% open scrub
    labels_before = labels_after.copy()
    labels_before[40:80, 80:105] = 4

    lc_after = _build_karnataka_land_cover(labels_after, suburban_mask=suburban_mask)
    lc_before = _build_karnataka_land_cover(labels_before, suburban_mask=suburban_mask, scene_label="karnataka_s2_2025_premonsoon")

    # DEM: flat Deccan plateau (~650 m) except steep Ghat ridge in rows 80..119, cols 60..119
    dem = np.full((h, w), 650.0, dtype=np.float32)
    for col in range(60, 120):
        dem[80:120, col] = 650.0 + (col - 60) * 3.35  # arctan(0.335) ~= 18.5 deg

    # Canopy height raster (meters)
    canopy_tall = np.full((h, w), 0.6, dtype=np.float32)
    canopy_tall[0:40, 40:80] = 1.2     # paddy
    canopy_tall[0:40, 80:120] = 11.5   # areca plantation
    canopy_tall[40:80, 40:80] = 11.0   # peri-urban buildings
    canopy_tall[40:80, 80:120] = 25.0  # tall Malnad dense forest

    # Low scrub contrast canopy height (3 m) for Telecom RF sensitivity verification
    canopy_low_scrub = canopy_tall.copy()
    canopy_low_scrub[40:80, 80:120] = 3.0

    # Multi-season NDVI (Kharif + Rabi double-cropped irrigated paddy)
    ndvi_kharif = np.full((h, w), 0.16, dtype=np.float32)
    ndvi_rabi = np.full((h, w), 0.13, dtype=np.float32)
    ndvi_kharif[0:40, 40:80] = 0.70
    ndvi_rabi[0:40, 40:80] = 0.64
    ndvi_kharif[40:80, 80:120] = 0.80
    ndvi_rabi[40:80, 80:120] = 0.76

    # Solar irradiance (GHI kWh/m2/day): Pavagada dryland ~6.0, Western Ghats ~5.2
    irradiance = np.full((h, w), 5.6, dtype=np.float32)
    irradiance[:, 0:45] = 6.0
    irradiance[:, 80:120] = 5.2

    def box(x0: float, y0: float, x1: float, y1: float) -> Polygon:
        return Polygon([(ox + x0, oy_top - y1), (ox + x1, oy_top - y1), (ox + x1, oy_top - y0), (ox + x0, oy_top - y0)])

    protected_areas = [box(0, 800, 580, 1200)]  # Bhadra Reserve Forest buffer
    roads = [LineString([(ox, oy_top - 200), (ox + 1200, oy_top - 200)])]  # State Highway
    substations = [Point(ox + 200, oy_top - 200)]  # Pavagada 220 kV Pooling Substation

    parcels = [
        ("pavagada_dryland_parcel", box(40, 40, 360, 360)),
        ("mandya_irrigated_paddy", box(440, 40, 760, 360)),
        ("chikmagalur_areca_plantation", box(840, 40, 1160, 360)),
        ("kaveri_tank_wetland", box(40, 440, 360, 760)),
        ("tumakuru_periurban_settlement", box(420, 440, 580, 760)),
        ("bhadra_reserve_forest_overlap", box(40, 840, 360, 1160)),
        ("ghat_steep_ridge", box(660, 840, 1140, 1160)),
    ]

    # 220 kV KPTCL corridor crossing open/urban/plantation -> tall encroaching Malnad forest
    corridors = [
        ("kptcl_220kv_line", LineString([(ox + 40, oy_top - 600), (ox + 1160, oy_top - 600)])),
    ]

    links = [
        {"link_id": "rf_pavagada_open", "site_id": "tower_pavagada_open", "tx": (ox + 40, oy_top - 200), "rx": (ox + 360, oy_top - 200)},
        {"link_id": "rf_tumakuru_suburban", "site_id": "tower_tumakuru_suburban", "tx": (ox + 620, oy_top - 450), "rx": (ox + 780, oy_top - 750)},
        {"link_id": "rf_malnad_forest", "site_id": "tower_malnad_forest", "tx": (ox + 840, oy_top - 600), "rx": (ox + 1160, oy_top - 600)},
    ]

    # Run main scenario twice to verify deterministic SHA-256 manifest hash
    common = dict(
        land_cover_map=lc_after,
        before_land_cover_map=lc_before,
        links=links,
        corridors=corridors,
        parcels=parcels,
        canopy_height_raster=canopy_tall,
        dem_raster=dem,
        protected_areas=protected_areas,
        multi_season_ndvi_rasters=[ndvi_kharif, ndvi_rabi],
        irradiance_raster=irradiance,
        roads=roads,
        substations=substations,
        telecom_config=TelecomRFConfig(frequency_ghz=3.5),
        transmission_config=TransmissionCorridorConfig(row_width_m=35.0, safety_margin_m=10.0, span_length_m=360.0),
        solar_config=SolarScreeningConfig(max_slope_deg=8.0),
        export_land_cover_geojson=True,
    )
    res1 = run_site_feasibility_pipeline(output_dir=out, **common)
    res2 = run_site_feasibility_pipeline(**common)
    assert res1.manifest["manifest_hash"] == res2.manifest["manifest_hash"]

    # Contrast tall Malnad forest (25 m) vs low scrub (3 m) on the exact same link
    rf_low = evaluate_telecom_links(lc_after, [links[2]], canopy_height_raster=canopy_low_scrub, config=TelecomRFConfig(frequency_ghz=3.5))
    tall_link = next(l for l in res1.telecom_report.links if l.link_id == "rf_malnad_forest")
    low_link = rf_low.links[0]
    assert tall_link.estimated_attenuation_db > low_link.estimated_attenuation_db
    assert tall_link.recommended_tower_height_m > low_link.recommended_tower_height_m

    summary = {
        "scenario": "India / Karnataka (Pavagada - Tumakuru - Malnad Western Ghats Fringe, EPSG:32643)",
        "manifest_hash": res1.manifest["manifest_hash"],
        "deterministic_verified": True,
        "provenance": res1.land_cover_map.provenance.to_dict(),
        "solar_parcels": [
            {
                "rank": p.rank,
                "parcel_id": p.parcel_id,
                "status": p.status,
                "final_score": round(p.final_score, 2),
                "hard_exclusion_reasons": p.hard_exclusion_reasons,
                "soft_exclusion_reasons": p.soft_exclusion_reasons,
            }
            for p in res1.solar_report.parcels
        ],
        "transmission_spans": [
            {
                "priority_rank": s.priority_rank,
                "span_id": s.span_id,
                "risk_tier": s.risk_tier,
                "encroachment_risk_score": round(s.encroachment_risk_score, 2),
                "tree_canopy_fraction": round(s.tree_canopy_fraction, 3),
                "canopy_fraction_delta": round(s.canopy_fraction_delta, 3) if s.canopy_fraction_delta is not None else None,
                "max_canopy_height_m": round(s.max_canopy_height_m, 1),
                "encroachment_growth_flag": s.encroachment_growth_flag,
            }
            for s in res1.transmission_report.spans
        ],
        "telecom_ranking": res1.telecom_report.alternate_site_ranking,
        "canopy_height_sensitivity_check": {
            "malnad_25m_forest_loss_db": round(tall_link.estimated_attenuation_db, 2),
            "malnad_3m_scrub_loss_db": round(low_link.estimated_attenuation_db, 2),
            "malnad_25m_tower_height_m": tall_link.recommended_tower_height_m,
            "malnad_3m_tower_height_m": low_link.recommended_tower_height_m,
        },
        "saved_files": res1.saved_files,
    }
    report_path = out / "karnataka_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    summary["karnataka_report_json"] = str(report_path)
    return summary


if __name__ == "__main__":
    data = run_karnataka_scenario()
    print(json.dumps(data, indent=2))
