"""Unit tests for Sub-module C: Solar & Utility Site Screening."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from site_feasibility.land_cover import LandCoverMap  # noqa: E402
from site_feasibility.schemas import (  # noqa: E402
    EXTENDED_CLASS_NAMES,
    EXTENDED_CLASS_SCHEME,
    ProvenanceMetadata,
)
from site_feasibility.solar_screening import (  # noqa: E402
    SolarScreeningConfig,
    screen_solar_sites,
)


def _make_extended_lc_map(height: int = 60, width: int = 60, pixel_size: float = 10.0) -> LandCoverMap:
    """60x60 (600m x 600m) extended 6-class map:
    Row 0..19 (y=400..600):
        col 0..19 (x=0..200):   barren (4)      -> ideal solar parcel
        col 20..39 (x=200..400): agriculture (3) -> prime cropland soft flag
        col 40..59 (x=400..600): plantation (5)  -> plantation soft flag
    Row 20..39 (y=200..400):
        col 0..19 (x=0..200):   water (0)       -> hard exclude
        col 20..39 (x=200..400): urban (1)       -> hard exclude
        col 40..59 (x=400..600): barren (4)      -> steep slope / protected test zone
    Row 40..59 (y=0..200):
        all barren (4)
    """
    labels = np.full((height, width), 4, dtype=np.int32)  # barren
    labels[0:20, 20:40] = 3   # agriculture
    labels[0:20, 40:60] = 5   # plantation
    labels[20:40, 0:20] = 0   # water
    labels[20:40, 20:40] = 1  # urban

    probs = np.full((6, height, width), 0.02, dtype=np.float32)
    for c in range(6):
        probs[c, labels == c] = 0.90
    probs = probs / probs.sum(axis=0, keepdims=True)

    return LandCoverMap(
        labels=labels,
        probabilities=probs,
        confidence=probs.max(axis=0),
        class_names=EXTENDED_CLASS_NAMES,
        scheme=EXTENDED_CLASS_SCHEME,
        transform=from_origin(0.0, float(height) * pixel_size, pixel_size, pixel_size),
        crs="EPSG:32633",
        provenance=ProvenanceMetadata(
            prediction_source="fitted_model",
            is_fallback=False,
            scheme=EXTENDED_CLASS_SCHEME,
        ),
    )


class SolarScreeningTests(unittest.TestCase):
    def test_hard_exclusions_soft_exclusions_and_explainable_ranking(self):
        lc = _make_extended_lc_map()

        # Build DEM: flat (0 deg) everywhere except col 40..59, row 20..39 where slope ~ 20 deg
        dem = np.full((60, 60), 100.0, dtype=np.float32)
        # 3.6 m rise per 10 m pixel -> arctan(0.36) ~= 19.8 deg (> 8 deg threshold)
        for col in range(40, 60):
            dem[20:40, col] = 100.0 + (col - 40) * 3.6

        # Multi-season NDVI: high greenness (0.65) over agriculture zone
        ndvi_s1 = np.full((60, 60), 0.15, dtype=np.float32)
        ndvi_s2 = np.full((60, 60), 0.12, dtype=np.float32)
        ndvi_s1[0:20, 20:40] = 0.68
        ndvi_s2[0:20, 20:40] = 0.62

        # Protected reserve in bottom-left barren area (x=0..200, y=0..200)
        protected = [Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])]
        roads = [LineString([(0, 500), (600, 500)])]
        substations = [Point(100, 500)]
        irradiance = np.full((60, 60), 5.8, dtype=np.float32)

        parcels = [
            ("p_barren_ideal", Polygon([(20, 420), (180, 420), (180, 580), (20, 580)])),
            ("p_prime_crop", Polygon([(220, 420), (380, 420), (380, 580), (220, 580)])),
            ("p_plantation", Polygon([(420, 420), (580, 420), (580, 580), (420, 580)])),
            ("p_water", Polygon([(20, 220), (180, 220), (180, 380), (20, 380)])),
            ("p_urban", Polygon([(220, 220), (380, 220), (380, 380), (220, 380)])),
            ("p_steep", Polygon([(420, 220), (580, 220), (580, 380), (420, 380)])),
            ("p_protected", Polygon([(20, 20), (180, 20), (180, 180), (20, 180)])),
        ]

        cfg = SolarScreeningConfig(max_slope_deg=8.0)
        report = screen_solar_sites(
            lc,
            parcels,
            dem_raster=dem,
            protected_areas=protected,
            multi_season_ndvi_rasters=[ndvi_s1, ndvi_s2],
            irradiance_raster=irradiance,
            roads=roads,
            substations=substations,
            config=cfg,
        )

        by_id = {p.parcel_id: p for p in report.parcels}
        self.assertEqual(by_id["p_barren_ideal"].status, "pass")
        self.assertEqual(by_id["p_barren_ideal"].rank, 1)
        self.assertGreater(by_id["p_barren_ideal"].final_score, 70.0)
        self.assertEqual(len(by_id["p_barren_ideal"].score_breakdown), 5)

        self.assertEqual(by_id["p_prime_crop"].status, "soft_flag")
        self.assertTrue(any("Prime irrigated cropland" in r for r in by_id["p_prime_crop"].soft_exclusion_reasons))
        self.assertGreater(by_id["p_prime_crop"].soft_exclusion_penalty, 0.0)

        self.assertEqual(by_id["p_plantation"].status, "soft_flag")
        self.assertTrue(any("Plantation" in r for r in by_id["p_plantation"].soft_exclusion_reasons))

        for fail_id, keyword in [
            ("p_water", "Water"),
            ("p_urban", "built-up"),
            ("p_steep", "slope"),
            ("p_protected", "protected"),
        ]:
            self.assertEqual(by_id[fail_id].status, "fail", f"{fail_id} should fail")
            self.assertEqual(by_id[fail_id].final_score, 0.0)
            self.assertTrue(
                any(keyword.lower() in r.lower() for r in by_id[fail_id].hard_exclusion_reasons),
                f"Expected '{keyword}' in {by_id[fail_id].hard_exclusion_reasons}",
            )

        fc = report.to_geojson()
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertEqual(len(fc["features"]), len(parcels))

    def test_missing_optional_layers_and_invalid_geometries(self):
        lc = _make_extended_lc_map()

        # Self-intersecting bowtie polygon (repaired cleanly) + empty + NaN GeoJSON coordinates
        bowtie = Polygon([(20, 420), (180, 580), (180, 420), (20, 580)])
        empty_poly = Polygon()
        nan_poly = {
            "type": "Polygon",
            "coordinates": [[[float("nan"), 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0], [float("nan"), 0.0]]],
        }
        valid_poly = Polygon([(20, 420), (180, 420), (180, 580), (20, 580)])

        report = screen_solar_sites(
            lc,
            [
                ("p_valid", valid_poly),
                ("p_bowtie", bowtie),
                ("p_empty", empty_poly),
                ("p_nan", nan_poly),
            ],
            # Omit DEM, protected areas, NDVI, irradiance, roads, substations
        )

        self.assertFalse(report.layer_availability["dem"])
        self.assertFalse(report.layer_availability["protected_areas"])
        self.assertFalse(report.layer_availability["roads"])
        self.assertFalse(report.layer_availability["substations"])

        by_id = {p.parcel_id: p for p in report.parcels}
        self.assertEqual(by_id["p_valid"].status, "pass")
        self.assertIsNone(by_id["p_valid"].mean_slope_deg)
        self.assertEqual(by_id["p_empty"].status, "fail")
        self.assertFalse(by_id["p_empty"].valid_geometry)
        self.assertEqual(by_id["p_nan"].status, "fail")
        self.assertFalse(by_id["p_nan"].valid_geometry)
        # Repaired bowtie should either pass with a repair warning or fail cleanly without crashing
        self.assertIn(by_id["p_bowtie"].status, ("pass", "soft_flag", "fail"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
