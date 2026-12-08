"""Tests for Module 1: Standalone Land Cover Classification (`/v1/classify`)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import app  # noqa: E402
from tests.test_land_cover import _make_synthetic_s2_cube, _write_geotiff  # noqa: E402


class LandCoverClassificationModuleTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.client = TestClient(app)
        # 60x60 pixels at 10 m = 36 ha total so 0.5 ha MMU filter retains class zones
        self.tif = _write_geotiff(
            self.tmpdir / "Upload_Scene.tif",
            _make_synthetic_s2_cube(60, 60, bands=13),
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_module_registered_connected_and_frontend_served(self):
        health = self.client.get("/health").json()
        self.assertTrue(health["modules"]["classification"])

        mods = {m["id"]: m for m in self.client.get("/v1/modules").json()["modules"]}
        self.assertTrue(mods["classification"]["connected"])
        self.assertEqual(mods["classification"]["prefix"], "/v1/classify")
        self.assertEqual(mods["classification"]["url"], "/classify")

        page = self.client.get("/classify")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Land Cover Classification", page.text)
        self.assertIn("/static/theme.css", page.text)
        self.assertIn("/static/classify.js", page.text)

        js = self.client.get("/static/classify.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("CLASSIFY_LAYER_DEFS", js.text)
        self.assertIn("renderModuleStatusPanel", js.text)

    def test_cached_classify_demo_ps4_and_full_wgs84(self):
        for scheme, expected_internal in (("full", "extended"), ("ps4", "4class")):
            r1 = self.client.get(f"/v1/classify/demo?scheme={scheme}&export_wgs84=true")
            r2 = self.client.get(f"/v1/classify/demo?scheme={scheme}&export_wgs84=true")
            self.assertEqual(r1.status_code, 200, r1.text)
            body = r1.json()
            self.assertTrue(body["cached"])
            self.assertEqual(body["scheme"], scheme)
            self.assertEqual(body["internal_scheme"], expected_internal)
            self.assertEqual(body["output_crs"], "EPSG:4326")
            self.assertEqual(len(body["manifest_hash"]), 64)
            self.assertEqual(body["manifest_hash"], r2.json()["manifest_hash"])

            fc = body["geojson"]
            self.assertEqual(fc["type"], "FeatureCollection")
            self.assertEqual(fc["crs"]["properties"]["name"], "EPSG:4326")
            self.assertGreater(len(fc["features"]), 0)

            props = fc["features"][0]["properties"]
            for required_attr in (
                "class",
                "area_ha",
                "mean_confidence",
                "source_scene_ids",
                "model_version",
                "acquisition_date",
            ):
                self.assertIn(required_attr, props)
            self.assertGreaterEqual(props["area_ha"], 0.5)

    def test_post_classify_multipart_geotiff_upload_and_determinism(self):
        tif_bytes = self.tif.read_bytes()
        r1 = self.client.post(
            "/v1/classify?scheme=ps4&mmu_ha=0.5&export_wgs84=true",
            files={"file": ("Upload_Scene.tif", tif_bytes, "image/tiff")},
        )
        r2 = self.client.post(
            "/v1/classify?scheme=ps4&mmu_ha=0.5&export_wgs84=true",
            files={"file": ("Upload_Scene.tif", tif_bytes, "image/tiff")},
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        d1, d2 = r1.json(), r2.json()
        self.assertEqual(d1["scheme"], "ps4")
        self.assertEqual(d1["provenance"]["input_scene"], "Upload_Scene.tif")
        self.assertEqual(d1["manifest_hash"], d2["manifest_hash"])
        self.assertEqual(d1["geojson"]["type"], "FeatureCollection")
        self.assertEqual(d1["output_crs"], "EPSG:4326")
        self.assertGreater(len(d1["geojson"]["features"]), 0)
        for feat in d1["geojson"]["features"]:
            self.assertGreaterEqual(feat["properties"]["area_ha"], 0.5)
            self.assertIn(feat["properties"]["class"], ("water", "urban", "forest", "agriculture", "uncertain"))

    def test_post_classify_aoi_polygon_and_date_range(self):
        payload = {
            "aoi": {
                "type": "Polygon",
                "coordinates": [
                    [
                        [76.851, 14.008],
                        [76.862, 14.008],
                        [76.862, 14.017],
                        [76.851, 14.017],
                        [76.851, 14.008],
                    ]
                ],
            },
            "aoi_crs": "EPSG:4326",
            "start_date": "2025-01-15",
            "end_date": "2025-02-14",
            "mmu_ha": 0.5,
            "simplify_tolerance_m": 10.0,
            "export_wgs84": True,
        }
        r1 = self.client.post("/v1/classify?scheme=full", json=payload)
        r2 = self.client.post("/v1/classify?scheme=full", json=payload)
        self.assertEqual(r1.status_code, 200, r1.text)
        d1, d2 = r1.json(), r2.json()
        self.assertEqual(d1["manifest_hash"], d2["manifest_hash"])
        self.assertEqual(d1["summary"]["acquisition_date"], "2025-02-14")
        self.assertEqual(d1["summary"]["mmu_ha"], 0.5)
        self.assertGreater(d1["summary"]["polygon_count"], 0)
        self.assertFalse(d1["provenance"]["is_fallback"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
