"""Unit tests for Sub-module A: Telecom RF Clutter & Attenuation."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from site_feasibility.land_cover import LandCoverMap  # noqa: E402
from site_feasibility.schemas import FOUR_CLASS_NAMES, FOUR_CLASS_SCHEME, ProvenanceMetadata  # noqa: E402
from site_feasibility.telecom_rf import (  # noqa: E402
    CLUTTER_CATEGORIES,
    PRE_SCREENING_DISCLAIMER,
    TelecomRFConfig,
    evaluate_telecom_links,
    map_land_cover_to_clutter,
)


def _build_synthetic_lc_map(height: int = 40, width: int = 40, pixel_size: float = 10.0) -> LandCoverMap:
    """Create a 40x40 land cover map:
    Rows 0..9:   water (0)
    Rows 10..19: agriculture / open (3)
    Rows 20..29: forest / dense_vegetation (2)
    Rows 30..39: urban (1) — left half moderate prob (suburban), right half high prob (dense_urban)
    """
    labels = np.zeros((height, width), dtype=np.int32)
    probs = np.full((4, height, width), 0.05, dtype=np.float32)

    labels[0:10, :] = 0    # water
    probs[0, 0:10, :] = 0.85

    labels[10:20, :] = 3   # agriculture
    probs[3, 10:20, :] = 0.85

    labels[20:30, :] = 2   # forest
    probs[2, 20:30, :] = 0.85

    labels[30:40, :] = 1   # urban
    # Mixed urban + open on left half -> normalized urban prob = 0.50 (< 0.70 -> suburban)
    probs[1, 30:40, :20] = 0.50
    probs[3, 30:40, :20] = 0.40
    # High-confidence urban on right half -> normalized urban prob ~= 0.86 (>= 0.70 -> dense_urban)
    probs[1, 30:40, 20:] = 0.90

    probs = probs / probs.sum(axis=0, keepdims=True)
    conf = probs.max(axis=0)

    return LandCoverMap(
        labels=labels,
        probabilities=probs,
        confidence=conf,
        class_names=FOUR_CLASS_NAMES,
        scheme=FOUR_CLASS_SCHEME,
        transform=from_origin(0.0, float(height) * pixel_size, pixel_size, pixel_size),
        crs="EPSG:32633",
        provenance=ProvenanceMetadata(
            prediction_source="fitted_model",
            is_fallback=False,
            scheme=FOUR_CLASS_SCHEME,
        ),
    )


class TelecomRFTests(unittest.TestCase):
    def test_clutter_mapping_produces_all_five_categories(self):
        lc = _build_synthetic_lc_map()
        clutter_grid, names = map_land_cover_to_clutter(lc)
        self.assertEqual(names, CLUTTER_CATEGORIES)
        present = {names[int(i)] for i in np.unique(clutter_grid)}
        self.assertEqual(present, set(CLUTTER_CATEGORIES))

    def test_tall_forest_incurs_higher_loss_than_low_scrub_and_open(self):
        lc = _build_synthetic_lc_map()
        # y=250 is rows 15 (agriculture/open); y=150 is rows 25 (forest/dense_vegetation)
        open_link = {"link_id": "open_link", "site_id": "site_open", "geometry": LineString([(20, 250), (380, 250)])}
        forest_link = {"link_id": "forest_link", "site_id": "site_forest", "geometry": LineString([(20, 150), (380, 150)])}

        # Low scrub canopy height (3 m) vs tall forest canopy height (28 m)
        low_canopy = np.full(lc.shape, 3.0, dtype=np.float32)
        tall_canopy = np.full(lc.shape, 28.0, dtype=np.float32)

        report_low = evaluate_telecom_links(lc, [open_link, forest_link], canopy_height_raster=low_canopy)
        report_tall = evaluate_telecom_links(lc, [open_link, forest_link], canopy_height_raster=tall_canopy)

        self.assertEqual(report_tall.canopy_height_source, "canopy_height_raster")
        self.assertEqual(report_tall.pre_screening_note, PRE_SCREENING_DISCLAIMER)

        low_forest = next(l for l in report_low.links if l.link_id == "forest_link")
        tall_forest = next(l for l in report_tall.links if l.link_id == "forest_link")
        tall_open = next(l for l in report_tall.links if l.link_id == "open_link")

        self.assertGreater(tall_forest.estimated_attenuation_db, low_forest.estimated_attenuation_db)
        self.assertGreater(tall_forest.estimated_attenuation_db, tall_open.estimated_attenuation_db)
        self.assertGreater(tall_forest.recommended_tower_height_m, low_forest.recommended_tower_height_m)
        # Open site should rank #1 over forest site
        self.assertEqual(report_tall.alternate_site_ranking[0]["site_id"], "site_open")
        self.assertEqual(report_tall.alternate_site_ranking[0]["rank"], 1)

    def test_class_based_canopy_fallback_and_invalid_geometry(self):
        lc = _build_synthetic_lc_map()
        valid_link = {"link_id": "l_ok", "site_id": "s_ok", "tx": (20, 250), "rx": (380, 250)}
        zero_link = {"link_id": "l_bad", "site_id": "s_bad", "geometry": LineString([(50, 50), (50, 50)])}

        report = evaluate_telecom_links(lc, [valid_link, zero_link], canopy_height_raster=None)
        self.assertEqual(report.canopy_height_source, "class_fallback")

        ok = next(l for l in report.links if l.link_id == "l_ok")
        bad = next(l for l in report.links if l.link_id == "l_bad")
        self.assertTrue(ok.valid_geometry)
        self.assertFalse(bad.valid_geometry)
        self.assertEqual(bad.coverage_risk, "invalid")
        self.assertEqual(report.alternate_site_ranking[0]["site_id"], "s_ok")
        self.assertIn("manifest_hash", report.manifest)


if __name__ == "__main__":
    unittest.main(verbosity=2)
