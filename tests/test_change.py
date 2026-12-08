"""Tests for Module 2: Multi-Date Change Detection (`/v1/change`)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import app  # noqa: E402
from change_detection import ChangeDetectionConfig, compute_multi_date_changes  # noqa: E402
from site_feasibility.geometry_utils import default_transform  # noqa: E402
from site_feasibility.land_cover import LandCoverMap  # noqa: E402
from site_feasibility.schemas import EXTENDED_CLASS_SCHEME  # noqa: E402


def _make_lc_from_labels(labels: np.ndarray) -> LandCoverMap:
    return LandCoverMap.from_classified_raster(
        labels,
        scheme=EXTENDED_CLASS_SCHEME,
        transform=default_transform(labels.shape[0], labels.shape[1], pixel_size_m=10.0),
        crs="EPSG:32643",
    )


class MultiDateChangeDetectionModuleTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_module_registered_connected_and_frontend_served(self):
        health = self.client.get("/health").json()
        self.assertTrue(health["modules"]["change_detection"])

        mods = {m["id"]: m for m in self.client.get("/v1/modules").json()["modules"]}
        self.assertTrue(mods["change_detection"]["connected"])
        self.assertEqual(mods["change_detection"]["prefix"], "/v1/change")
        self.assertEqual(mods["change_detection"]["url"], "/change")

        page = self.client.get("/change")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Multi-Date Change Detection", page.text)
        self.assertIn("/static/theme.css", page.text)
        self.assertIn("/static/change.js", page.text)

        js = self.client.get("/static/change.js")
        self.assertEqual(js.status_code, 200)
        self.assertIn("CHANGE_LAYER_DEFS", js.text)
        self.assertIn("renderModuleStatusPanel", js.text)

    def test_cached_change_demo_and_bfast_limitation_note(self):
        for scheme in ("full", "ps4"):
            r1 = self.client.get(f"/v1/change/demo?scheme={scheme}&export_wgs84=true")
            r2 = self.client.get(f"/v1/change/demo?scheme={scheme}&export_wgs84=true")
            self.assertEqual(r1.status_code, 200, r1.text)
            d1 = r1.json()
            self.assertTrue(d1["cached"])
            self.assertEqual(d1["output_crs"], "EPSG:4326")
            self.assertEqual(d1["manifest_hash"], r2.json()["manifest_hash"])
            self.assertIn("BFAST", d1["methodology_note"])

            tm = d1["transition_matrix"]
            n_cls = len(tm["classes"])
            self.assertEqual(len(tm["matrix_ha"]), n_cls)
            self.assertGreater(tm["changed_area_ha"], 0.0)
            self.assertTrue(d1["persistence_summary"]["persistence_verified"])
            self.assertGreater(d1["persistence_summary"]["suppressed_spike_area_ha"], 0.0)

            for layer_key in ("change_polygons", "before_land_cover", "after_land_cover", "aoi_boundary"):
                fc = d1["layers"][layer_key]
                self.assertEqual(fc["type"], "FeatureCollection")
                self.assertEqual(fc["crs"]["properties"]["name"], "EPSG:4326")

    def test_persistence_filter_suppresses_single_date_spike(self):
        # Extended indices: 0=water, 1=urban, 2=forest, 3=agriculture, 4=barren, 5=plantation
        t0 = np.full((40, 40), 3, dtype=np.int32)
        t0[0:20, 0:20] = 2  # 4.0 ha forest block in NW

        t1 = t0.copy()
        t1[0:20, 0:20] = 4   # Persistent deforestation: forest (2) -> barren (4) (4.0 ha)
        t1[20:35, 20:35] = 4 # Transient seasonal spike: agriculture (3) -> barren (4) (2.25 ha)

        t2 = t0.copy()
        t2[0:20, 0:20] = 4   # Deforestation persists at T2
        # Transient spike in [20:35, 20:35] reverts back to agriculture (3) at T2

        dated = [
            ("2024-02-01", _make_lc_from_labels(t0)),
            ("2024-09-01", _make_lc_from_labels(t1)),
            ("2025-02-01", _make_lc_from_labels(t2)),
        ]
        res = compute_multi_date_changes(
            dated,
            ChangeDetectionConfig(scheme="full", mmu_ha=0.25, min_persistence_observations=2),
        )
        self.assertTrue(res["persistence_summary"]["persistence_verified"])
        self.assertAlmostEqual(res["persistence_summary"]["suppressed_spike_area_ha"], 2.25, places=3)
        self.assertEqual(len(res["significant_changes"]), 1)
        chg = res["significant_changes"][0]
        self.assertEqual(chg["from_class"], "forest")
        self.assertEqual(chg["to_class"], "barren")
        self.assertEqual(chg["severity"], "critical")
        self.assertTrue(chg["is_persistent"])
        self.assertAlmostEqual(chg["area_ha"], 4.0, delta=0.15)

        # Two-date call without confirmation marks persistence_verified=False
        res_2date = compute_multi_date_changes(
            dated[:2],
            ChangeDetectionConfig(scheme="full", mmu_ha=0.25, min_persistence_observations=2),
        )
        self.assertFalse(res_2date["persistence_summary"]["persistence_verified"])
        self.assertEqual(res_2date["change_polygons"][0]["persistence_status"], "two_date_unverified")

    def test_post_change_openapi_example_and_cross_module_reuse(self):
        openapi = self.client.get("/openapi.json").json()
        example = openapi["components"]["schemas"]["ChangeDetectionRequest"]["example"]

        r1 = self.client.post("/v1/change", json=example)
        r2 = self.client.post("/v1/change", json=example)
        self.assertEqual(r1.status_code, 200, r1.text)
        d1, d2 = r1.json(), r2.json()
        self.assertEqual(d1["manifest_hash"], d2["manifest_hash"])
        self.assertEqual(d1["output_crs"], "EPSG:4326")
        self.assertGreater(len(d1["significant_changes"]), 0)

        # Cross-module reuse: feed Module 1 (/v1/classify) GeoJSON outputs directly into /v1/change
        demo_before = self.client.get("/v1/classify/demo?scheme=full").json()["geojson"]
        # Flip one forest polygon to barren to simulate downstream change ingestion
        modified_after = {
            **demo_before,
            "features": [
                {
                    **f,
                    "properties": {
                        **f["properties"],
                        "class_name": "barren" if f["properties"]["class_name"] == "forest" else f["properties"]["class_name"],
                    },
                }
                for f in demo_before["features"]
            ],
        }
        r_reuse = self.client.post(
            "/v1/change",
            json={
                "scheme": "full",
                "observations": [
                    {"date": "2024-02-10", "classified_geojson": demo_before, "crs": "EPSG:32643"},
                    {"date": "2025-02-14", "classified_geojson": modified_after, "crs": "EPSG:32643"},
                ],
                "export_wgs84": True,
            },
        )
        self.assertEqual(r_reuse.status_code, 200, r_reuse.text)
        d_reuse = r_reuse.json()
        self.assertGreater(d_reuse["transition_matrix"]["changed_area_ha"], 0.0)
        self.assertTrue(
            any(c["from_class"] == "forest" and c["to_class"] == "barren" for c in d_reuse["significant_changes"])
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
