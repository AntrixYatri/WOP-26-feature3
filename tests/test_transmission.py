"""Unit tests for Sub-module B: Transmission Corridor Vegetation Encroachment."""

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
from site_feasibility.transmission import (  # noqa: E402
    SCREENING_SCOPE_NOTE,
    TransmissionCorridorConfig,
    evaluate_transmission_corridors,
)


def _lc_from_labels(labels: np.ndarray, pixel_size: float = 10.0) -> LandCoverMap:
    h, w = labels.shape
    probs = np.full((4, h, w), 0.05, dtype=np.float32)
    for c in range(4):
        probs[c, labels == c] = 0.85
    probs = probs / probs.sum(axis=0, keepdims=True)
    return LandCoverMap(
        labels=labels.astype(np.int32),
        probabilities=probs,
        confidence=probs.max(axis=0),
        class_names=FOUR_CLASS_NAMES,
        scheme=FOUR_CLASS_SCHEME,
        transform=from_origin(0.0, float(h) * pixel_size, pixel_size, pixel_size),
        crs="EPSG:32633",
        provenance=ProvenanceMetadata(
            prediction_source="fitted_model",
            is_fallback=False,
            scheme=FOUR_CLASS_SCHEME,
        ),
    )


class TransmissionCorridorTests(unittest.TestCase):
    def test_span_ranking_and_clearance_risk(self):
        # 40x60 grid (600 m wide, 400 m tall). Left half agriculture (3), right half forest (2).
        labels = np.full((40, 60), 3, dtype=np.int32)
        labels[:, 30:] = 2
        lc = _lc_from_labels(labels)

        canopy = np.full((40, 60), 2.0, dtype=np.float32)
        canopy[:, 30:] = 18.0  # exceeds max safe canopy height (15 - 4 = 11 m)

        corridor = LineString([(20, 200), (580, 200)])
        cfg = TransmissionCorridorConfig(row_width_m=30.0, safety_margin_m=10.0, span_length_m=280.0)
        report = evaluate_transmission_corridors(
            lc,
            [("line_A", corridor)],
            canopy_height_raster=canopy,
            config=cfg,
        )

        self.assertEqual(report.screening_note, SCREENING_SCOPE_NOTE)
        self.assertEqual(report.canopy_height_source, "canopy_height_raster")
        self.assertFalse(report.multi_date_available)
        self.assertEqual(len(report.spans), 2)

        # Forest span (span_1, right half) must rank priority #1 ahead of agriculture span (span_0)
        top = report.spans[0]
        second = report.spans[1]
        self.assertEqual(top.span_id, "line_A_span_1")
        self.assertEqual(top.priority_rank, 1)
        self.assertGreater(top.tree_canopy_fraction, 0.9)
        self.assertGreater(top.clearance_violation_fraction, 0.9)
        self.assertGreater(top.encroachment_risk_score, second.encroachment_risk_score)
        self.assertIn(top.risk_tier, ("high", "critical"))

        fc = report.to_geojson()
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertEqual(len(fc["features"]), 2)

    def test_multi_date_change_land_cover_and_embeddings(self):
        before_labels = np.full((40, 40), 3, dtype=np.int32)  # open agriculture
        after_labels = np.full((40, 40), 3, dtype=np.int32)
        after_labels[:, 20:] = 2  # forest encroachment on right half

        lc_before = _lc_from_labels(before_labels)
        lc_after = _lc_from_labels(after_labels)

        before_emb = np.ones((1, 196, 32), dtype=np.float32)
        after_emb = before_emb.copy()
        # Flip sign on right half of 14x14 patch grid to simulate strong embedding change
        after_grid = after_emb.reshape(14, 14, 32)
        after_grid[:, 7:, :] = -1.0
        after_emb = after_grid.reshape(1, 196, 32)

        corridor = LineString([(20, 200), (380, 200)])
        cfg = TransmissionCorridorConfig(span_length_m=180.0)
        report = evaluate_transmission_corridors(
            lc_after,
            [("corridor_md", corridor)],
            before_land_cover_map=lc_before,
            before_embeddings=before_emb,
            after_embeddings=after_emb,
            config=cfg,
        )

        self.assertTrue(report.multi_date_available)
        self.assertEqual(report.canopy_height_source, "class_fallback")
        top = report.spans[0]
        self.assertEqual(top.span_id, "corridor_md_span_1")
        self.assertTrue(top.encroachment_growth_flag)
        self.assertGreater(top.canopy_fraction_delta, 0.8)
        self.assertGreater(top.embedding_change_score, 0.8)

    def test_invalid_corridor_geometry_handled_gracefully(self):
        lc = _lc_from_labels(np.full((20, 20), 3, dtype=np.int32))
        bad_line = LineString([(10, 10), (10, 10)])  # zero length
        report = evaluate_transmission_corridors(lc, [("bad_line", bad_line)])
        self.assertEqual(len(report.spans), 1)
        self.assertFalse(report.spans[0].valid_geometry)
        self.assertEqual(report.spans[0].risk_tier, "invalid")


if __name__ == "__main__":
    unittest.main(verbosity=2)
