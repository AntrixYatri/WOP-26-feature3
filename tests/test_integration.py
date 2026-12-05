"""Integration & deterministic reproducibility tests for Feature 3 site feasibility."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from site_feasibility import (  # noqa: E402
    EXTENDED_CLASS_SCHEME,
    FOUR_CLASS_SCHEME,
    SolarScreeningConfig,
    TelecomRFConfig,
    TransmissionCorridorConfig,
    run_site_feasibility_pipeline,
)
from tests.test_land_cover import _make_synthetic_s2_cube, _write_geotiff  # noqa: E402


class Feature3IntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_end_to_end_pipeline_exports_and_deterministic_manifest_hash(self):
        cube = _make_synthetic_s2_cube(40, 40, bands=13)
        s2_path = _write_geotiff(self.tmpdir / "scene.tif", cube)

        dem = np.full((40, 40), 50.0, dtype=np.float32)
        canopy = np.full((40, 40), 1.5, dtype=np.float32)
        canopy[20:, :20] = 22.0  # tall forest in bottom-left quadrant

        links = [
            {"link_id": "lnk_open", "site_id": "site_A", "tx": (220, 50), "rx": (380, 150)},
            {"link_id": "lnk_forest", "site_id": "site_B", "tx": (20, 50), "rx": (180, 150)},
        ]
        corridors = [
            ("tx_line_1", LineString([(20, 100), (380, 100)])),
        ]
        parcels = [
            ("parcel_agri", Polygon([(220, 20), (380, 20), (380, 180), (220, 180)])),
            ("parcel_water", Polygon([(20, 220), (180, 220), (180, 380), (20, 380)])),
            ("parcel_urban", Polygon([(220, 220), (380, 220), (380, 380), (220, 380)])),
        ]

        out1 = self.tmpdir / "run1"
        out2 = self.tmpdir / "run2"

        kwargs = dict(
            raster_path=s2_path,
            scheme=EXTENDED_CLASS_SCHEME,
            links=links,
            corridors=corridors,
            parcels=parcels,
            canopy_height_raster=canopy,
            dem_raster=dem,
            roads=[LineString([(0, 100), (400, 100)])],
            substations=[Point(300, 100)],
            telecom_config=TelecomRFConfig(frequency_ghz=3.5),
            transmission_config=TransmissionCorridorConfig(row_width_m=30.0, safety_margin_m=10.0, span_length_m=180.0),
            solar_config=SolarScreeningConfig(max_slope_deg=8.0),
            export_land_cover_geojson=True,
        )

        res1 = run_site_feasibility_pipeline(output_dir=out1, **kwargs)
        res2 = run_site_feasibility_pipeline(output_dir=out2, **kwargs)

        # Deterministic reproducibility: identical manifest hashes & serialized outputs
        self.assertEqual(res1.manifest["manifest_hash"], res2.manifest["manifest_hash"])
        self.assertEqual(
            res1.telecom_report.manifest["manifest_hash"],
            res2.telecom_report.manifest["manifest_hash"],
        )
        self.assertEqual(
            res1.transmission_report.manifest["manifest_hash"],
            res2.transmission_report.manifest["manifest_hash"],
        )
        self.assertEqual(
            res1.solar_report.manifest["manifest_hash"],
            res2.solar_report.manifest["manifest_hash"],
        )
        self.assertEqual(res1.telecom_report.to_dict(), res2.telecom_report.to_dict())
        self.assertEqual(res1.transmission_report.to_dict(), res2.transmission_report.to_dict())
        self.assertEqual(res1.solar_report.to_dict(), res2.solar_report.to_dict())

        # Verify all expected output files exist and are valid JSON
        for key in ("land_cover_geojson", "telecom_geojson", "transmission_geojson", "solar_geojson", "summary_json"):
            self.assertIn(key, res1.saved_files)
            p = Path(res1.saved_files[key])
            self.assertTrue(p.exists(), f"Missing exported file {p}")
            with p.open("r", encoding="utf-8") as f:
                parsed = json.load(f)
            self.assertIsInstance(parsed, dict)

    def test_sample_river2_geotiff_or_embeddings_end_to_end(self):
        river_tif = ROOT / "sample_data" / "River_2.tif"
        river_emb = ROOT / "sample_outputs" / "River_2_embeddings.npy"

        if river_tif.exists():
            with rasterio.open(river_tif) as src:
                minx, miny, maxx, maxy = src.bounds
            cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
            dx, dy = (maxx - minx) * 0.25, (maxy - miny) * 0.25
            res = run_site_feasibility_pipeline(
                raster_path=river_tif,
                scheme=FOUR_CLASS_SCHEME,
                links=[("river_link", LineString([(cx - dx, cy), (cx + dx, cy)]))],
                corridors=[("river_corridor", LineString([(cx - dx, cy), (cx + dx, cy)]))],
                parcels=[("river_parcel", Polygon([(cx - dx, cy - dy), (cx + dx, cy - dy), (cx + dx, cy + dy), (cx - dx, cy + dy)]))],
            )
            self.assertIsNotNone(res.telecom_report)
            self.assertIsNotNone(res.transmission_report)
            self.assertIsNotNone(res.solar_report)
            self.assertTrue(res.land_cover_map.provenance.is_fallback)
        elif river_emb.exists():
            # Fallback to the bundled River_2_embeddings.npy (1, 196, 768) -> 14x14 grid (140m x 140m)
            res = run_site_feasibility_pipeline(
                embeddings=river_emb,
                scheme=FOUR_CLASS_SCHEME,
                links=[("river_emb_link", LineString([(10, 70), (130, 70)]))],
                corridors=[("river_emb_corr", LineString([(10, 70), (130, 70)]))],
                parcels=[("river_emb_parcel", Polygon([(20, 20), (120, 20), (120, 120), (20, 120)]))],
            )
            self.assertEqual(res.land_cover_map.shape, (14, 14))
            self.assertTrue(res.land_cover_map.provenance.is_fallback)
            self.assertEqual(
                res.land_cover_map.provenance.prediction_source,
                "embedding_prototype_fallback",
            )
            self.assertEqual(len(res.telecom_report.links), 1)
            self.assertGreaterEqual(len(res.transmission_report.spans), 1)
            self.assertEqual(len(res.solar_report.parcels), 1)
        else:
            self.skipTest("Neither sample_data/River_2.tif nor sample_outputs/River_2_embeddings.npy is present")


if __name__ == "__main__":
    unittest.main(verbosity=2)
