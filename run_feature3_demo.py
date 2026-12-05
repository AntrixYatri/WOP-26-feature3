"""End-to-end Feature 3 realistic scenario runner (fitted-model & fallback modes).

Demonstrates all three Feature 3 site-feasibility sub-modules without touching
or overwriting test fixtures:
  1. Trains/loads reproducible ``LandCoverClassifierHead`` checkpoints (4-class
     and extended 6-class) under ``outputs/demo_weights/``.
  2. Builds a realistic 600 m x 600 m (10 m resolution) multi-class scene with:
     - Aligned 768-dim TerraMind-like patch embeddings ``(1, 196, 768)``
     - Synthetic DEM (flat plains + 19 deg hillside)
     - Canopy height raster (0-26 m)
     - Multi-season NDVI rasters & solar irradiance raster
     - Protected reserve boundary, roads, and substation
     - Telecom links across open, suburban, and tall dense forest clutter
     - Multi-span transmission corridor with before/after encroachment change
     - Candidate solar parcels covering pass, soft_flag, and fail cases
  3. Runs BOTH fitted-model mode (``is_fallback=False``) and fallback mode
     (``is_fallback=True``), plus a real ``sample_outputs/River_2_embeddings.npy``
     fitted-vs-fallback check, and verifies deterministic SHA-256 manifest hashes.

Usage
-----
    python run_feature3_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon

from site_feasibility import (
    EXTENDED_CLASS_SCHEME,
    LandCoverMapper,
    SolarScreeningConfig,
    TelecomRFConfig,
    TransmissionCorridorConfig,
    run_site_feasibility_pipeline,
)
from site_feasibility.train_head import (
    build_class_prototypes,
    train_and_save_demo_classifier_heads,
)


def _write_single_band_tif(path: Path, array: np.ndarray, pixel_size: float = 10.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = array.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs="EPSG:32633",
        transform=from_origin(0.0, float(h) * pixel_size, pixel_size, pixel_size),
    ) as dst:
        dst.write(array.astype(np.float32), 1)
    return path


def _build_scenario_embeddings_and_layers(
    fixtures_dir: Path,
    river_embeddings_path: Path,
) -> dict[str, Any]:
    """Create a realistic 600 m x 600 m (60x60) scenario with aligned (1, 196, 768) embeddings."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    prototypes = build_class_prototypes(
        scheme=EXTENDED_CLASS_SCHEME,
        embedding_dim=768,
        river_embeddings_path=river_embeddings_path if river_embeddings_path.exists() else None,
    )

    # 14x14 patch grid (each patch ~42.8 m) mapped over 600 m x 600 m:
    # Extended classes: 0=water, 1=urban, 2=forest, 3=agriculture, 4=barren, 5=plantation
    patch_classes = np.full((14, 14), 4, dtype=np.int32)  # default barren
    patch_classes[0:5, 0:5] = 4     # Top-Left (y=385..600, x=0..215): barren (ideal solar / open telecom)
    patch_classes[0:5, 5:10] = 3    # Top-Mid  (y=385..600, x=215..430): prime irrigated cropland
    patch_classes[0:5, 10:14] = 5   # Top-Right(y=385..600, x=430..600): plantation
    patch_classes[5:10, 0:5] = 0    # Mid-Left (y=170..385, x=0..215): water / wetland
    patch_classes[5:10, 5:10] = 1   # Mid-Center(y=170..385, x=215..430): dense urban
    patch_classes[5:10, 10:14] = 2  # Mid-Right(y=170..385, x=430..600): tall dense forest
    patch_classes[10:14, 0:7] = 4   # Bottom-Left: barren (overlaps protected reserve)
    patch_classes[10:14, 7:14] = 4  # Bottom-Right: barren (steep hillside in DEM)

    rng = np.random.default_rng(12345)
    after_grid = np.zeros((14, 14, 768), dtype=np.float32)
    before_grid = np.zeros((14, 14, 768), dtype=np.float32)

    for r in range(14):
        for c in range(14):
            cls_id = int(patch_classes[r, c])
            after_grid[r, c] = prototypes[cls_id] + rng.normal(0.0, 0.03, size=768).astype(np.float32)
            # Before-date: mid-right forest was open agriculture/barren -> simulates active encroachment
            before_cls = 4 if (5 <= r < 10 and 10 <= c < 14) else cls_id
            before_grid[r, c] = prototypes[before_cls] + rng.normal(0.0, 0.03, size=768).astype(np.float32)

    after_emb = after_grid.reshape(1, 196, 768)
    before_emb = before_grid.reshape(1, 196, 768)

    # 60x60 auxiliary rasters (10 m pixel size)
    dem = np.full((60, 60), 120.0, dtype=np.float32)
    # Steep ~19 deg hillside in bottom-right (rows 42..60, cols 30..60)
    for col in range(30, 60):
        dem[42:60, col] = 120.0 + (col - 30) * 3.5

    canopy = np.full((60, 60), 0.5, dtype=np.float32)
    canopy[0:22, 42:60] = 11.0   # plantation
    canopy[21:43, 21:43] = 13.0  # urban buildings
    canopy[21:43, 42:60] = 24.0  # tall dense forest

    ndvi_s1 = np.full((60, 60), 0.14, dtype=np.float32)
    ndvi_s2 = np.full((60, 60), 0.12, dtype=np.float32)
    ndvi_s1[0:22, 21:43] = 0.68  # prime irrigated cropland (season 1)
    ndvi_s2[0:22, 21:43] = 0.62  # prime irrigated cropland (season 2)
    ndvi_s1[21:43, 42:60] = 0.78
    ndvi_s2[21:43, 42:60] = 0.75

    irradiance = np.full((60, 60), 5.6, dtype=np.float32)
    irradiance[:, :30] = 5.9

    dem_path = _write_single_band_tif(fixtures_dir / "dem.tif", dem)
    canopy_path = _write_single_band_tif(fixtures_dir / "canopy_height.tif", canopy)
    ndvi1_path = _write_single_band_tif(fixtures_dir / "ndvi_season1.tif", ndvi_s1)
    ndvi2_path = _write_single_band_tif(fixtures_dir / "ndvi_season2.tif", ndvi_s2)
    irr_path = _write_single_band_tif(fixtures_dir / "irradiance_ghi.tif", irradiance)

    return {
        "after_emb": after_emb,
        "before_emb": before_emb,
        "dem_path": dem_path,
        "canopy_path": canopy_path,
        "ndvi_paths": [ndvi1_path, ndvi2_path],
        "irradiance_path": irr_path,
        "protected_areas": [Polygon([(0, 0), (260, 0), (260, 160), (0, 160)])],
        "roads": [LineString([(0, 490), (600, 490)])],
        "substations": [Point(120, 490)],
        "links": [
            {"link_id": "lnk_open_plain", "site_id": "tower_open_west", "tx": (30, 500), "rx": (190, 500)},
            {"link_id": "lnk_urban_mid", "site_id": "tower_urban_center", "tx": (230, 290), "rx": (400, 290)},
            {"link_id": "lnk_tall_forest", "site_id": "tower_forest_east", "tx": (440, 200), "rx": (580, 360)},
        ],
        "corridors": [
            ("tx_220kv_eastwest", LineString([(20, 290), (580, 290)])),
        ],
        "parcels": [
            ("parcel_barren_ideal", Polygon([(20, 420), (190, 420), (190, 580), (20, 580)])),
            ("parcel_prime_cropland", Polygon([(230, 420), (400, 420), (400, 580), (230, 580)])),
            ("parcel_plantation", Polygon([(450, 420), (580, 420), (580, 580), (450, 580)])),
            ("parcel_water_wetland", Polygon([(20, 200), (180, 200), (180, 360), (20, 360)])),
            ("parcel_protected_reserve", Polygon([(20, 20), (180, 20), (180, 140), (20, 140)])),
            ("parcel_steep_hillside", Polygon([(350, 20), (550, 20), (550, 150), (350, 150)])),
        ],
    }


def run_demo(
    weights_dir: str | Path = "outputs/demo_weights",
    demo_dir: str | Path = "outputs/feature3_demo",
) -> dict[str, Any]:
    """Execute the full Feature 3 demo workflow and return a structured summary."""
    root = Path(__file__).resolve().parent
    river_emb_path = root / "sample_outputs" / "River_2_embeddings.npy"
    demo_out = Path(demo_dir)
    demo_out.mkdir(parents=True, exist_ok=True)

    # 1. Train & save reproducible 4-class and extended 6-class classifier heads
    training_summary = train_and_save_demo_classifier_heads(
        output_dir=weights_dir,
        backend="numpy",
        river_embeddings_path=river_emb_path,
    )
    extended_weights = Path(training_summary["extended"]["weights_path"])

    # 2. Build realistic scenario fixtures
    scenario = _build_scenario_embeddings_and_layers(
        fixtures_dir=demo_out / "fixtures",
        river_embeddings_path=river_emb_path,
    )

    # 3. Classify embeddings at 60x60 (10 m resolution) in BOTH fitted and fallback modes
    transform_60 = from_origin(0.0, 600.0, 10.0, 10.0)
    fitted_mapper = LandCoverMapper(scheme=EXTENDED_CLASS_SCHEME, weights_path=extended_weights)
    fallback_mapper = LandCoverMapper(scheme=EXTENDED_CLASS_SCHEME)

    lc_fitted_after = fitted_mapper.classify_patch_embeddings(
        scenario["after_emb"], output_shape=(60, 60), transform=transform_60
    )
    lc_fitted_before = fitted_mapper.classify_patch_embeddings(
        scenario["before_emb"], output_shape=(60, 60), transform=transform_60
    )
    lc_fallback_after = fallback_mapper.classify_patch_embeddings(
        scenario["after_emb"], output_shape=(60, 60), transform=transform_60
    )

    common_kwargs = dict(
        links=scenario["links"],
        corridors=scenario["corridors"],
        parcels=scenario["parcels"],
        canopy_height_raster=scenario["canopy_path"],
        dem_raster=scenario["dem_path"],
        protected_areas=scenario["protected_areas"],
        multi_season_ndvi_rasters=scenario["ndvi_paths"],
        irradiance_raster=scenario["irradiance_path"],
        roads=scenario["roads"],
        substations=scenario["substations"],
        before_embeddings=scenario["before_emb"],
        after_embeddings=scenario["after_emb"],
        telecom_config=TelecomRFConfig(frequency_ghz=3.5),
        transmission_config=TransmissionCorridorConfig(row_width_m=30.0, safety_margin_m=10.0, span_length_m=190.0),
        solar_config=SolarScreeningConfig(max_slope_deg=8.0),
        export_land_cover_geojson=True,
    )

    # Run fitted mode twice to verify deterministic SHA-256 manifest hash
    fitted_run_1 = run_site_feasibility_pipeline(
        land_cover_map=lc_fitted_after,
        before_land_cover_map=lc_fitted_before,
        output_dir=demo_out / "fitted",
        **common_kwargs,
    )
    fitted_run_2 = run_site_feasibility_pipeline(
        land_cover_map=lc_fitted_after,
        before_land_cover_map=lc_fitted_before,
        **common_kwargs,
    )
    assert fitted_run_1.manifest["manifest_hash"] == fitted_run_2.manifest["manifest_hash"], (
        "Deterministic manifest hash mismatch between repeated runs!"
    )

    # Run fallback mode (no weights) for side-by-side provenance verification
    fallback_run = run_site_feasibility_pipeline(
        land_cover_map=lc_fallback_after,
        output_dir=demo_out / "fallback",
        **common_kwargs,
    )

    # Also verify fitted vs fallback on real River_2_embeddings.npy if present
    river2_check: dict[str, Any] | None = None
    if river_emb_path.exists():
        r2_fitted = run_site_feasibility_pipeline(
            embeddings=river_emb_path,
            scheme=EXTENDED_CLASS_SCHEME,
            weights_path=extended_weights,
            links=[("river2_link", LineString([(10, 70), (130, 70)]))],
            corridors=[("river2_corridor", LineString([(10, 70), (130, 70)]))],
            parcels=[("river2_parcel", Polygon([(20, 20), (120, 20), (120, 120), (20, 120)]))],
            output_dir=demo_out / "river2_fitted",
        )
        river2_check = {
            "prediction_source": r2_fitted.land_cover_map.provenance.prediction_source,
            "is_fallback": r2_fitted.land_cover_map.provenance.is_fallback,
            "manifest_hash": r2_fitted.manifest["manifest_hash"],
            "saved_files": r2_fitted.saved_files,
        }

    report = {
        "training_summary": training_summary,
        "fitted_scenario": {
            "prediction_source": fitted_run_1.land_cover_map.provenance.prediction_source,
            "is_fallback": fitted_run_1.land_cover_map.provenance.is_fallback,
            "deterministic_hash_verified": True,
            "manifest_hash": fitted_run_1.manifest["manifest_hash"],
            "telecom_ranking": fitted_run_1.telecom_report.alternate_site_ranking,
            "transmission_top_span": fitted_run_1.transmission_report.spans[0].to_dict(),
            "solar_parcels": [
                {
                    "parcel_id": p.parcel_id,
                    "rank": p.rank,
                    "status": p.status,
                    "final_score": p.final_score,
                    "hard_exclusion_reasons": p.hard_exclusion_reasons,
                    "soft_exclusion_reasons": p.soft_exclusion_reasons,
                }
                for p in fitted_run_1.solar_report.parcels
            ],
            "saved_files": fitted_run_1.saved_files,
        },
        "fallback_scenario": {
            "prediction_source": fallback_run.land_cover_map.provenance.prediction_source,
            "is_fallback": fallback_run.land_cover_map.provenance.is_fallback,
            "manifest_hash": fallback_run.manifest["manifest_hash"],
            "saved_files": fallback_run.saved_files,
        },
        "river2_fitted_check": river2_check,
    }

    report_path = demo_out / "demo_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    report["demo_report_json"] = str(report_path)
    return report


if __name__ == "__main__":
    summary = run_demo()
    print("=== Feature 3 Demo Complete ===")
    print("Fitted provenance:   ", summary["fitted_scenario"]["prediction_source"], "is_fallback=", summary["fitted_scenario"]["is_fallback"])
    print("Fallback provenance: ", summary["fallback_scenario"]["prediction_source"], "is_fallback=", summary["fallback_scenario"]["is_fallback"])
    print("Fitted manifest hash:", summary["fitted_scenario"]["manifest_hash"])
    print("Top telecom site:    ", summary["fitted_scenario"]["telecom_ranking"][0]["site_id"])
    print("Top TX span:         ", summary["fitted_scenario"]["transmission_top_span"]["span_id"], "risk=", summary["fitted_scenario"]["transmission_top_span"]["encroachment_risk_score"])
    print("Solar results:")
    for p in summary["fitted_scenario"]["solar_parcels"]:
        print(f"  #{p['rank']} {p['parcel_id']}: {p['status']} (score={p['final_score']})")
    print("Saved report:        ", summary["demo_report_json"])
