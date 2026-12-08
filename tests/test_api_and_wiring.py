"""Tests for TerraMind backbone wiring and the FastAPI service layer."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from shapely.geometry import LineString, Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import app  # noqa: E402
from site_feasibility import (  # noqa: E402
    FOUR_CLASS_SCHEME,
    LandCoverClassifierHead,
    run_site_feasibility_pipeline,
)
from tests.test_land_cover import _make_synthetic_s2_cube, _write_geotiff  # noqa: E402


class TerraMindWiringAndAPITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.client = TestClient(app)

    def tearDown(self):
        self._tmp.cleanup()

    def test_backbone_wiring_with_fitted_head_and_fallback(self):
        cube = _make_synthetic_s2_cube(40, 40, bands=13)
        s2_path = _write_geotiff(self.tmpdir / "s2_live.tif", cube)

        rng = np.random.default_rng(99)
        fake_patch = rng.standard_normal((1, 196, 768)).astype(np.float32)
        fake_pooled = fake_patch.mean(axis=1)
        calls = []

        def mock_extract(path):
            calls.append(str(path))
            return fake_patch, fake_pooled

        # Fit a tiny head
        X = rng.standard_normal((24, 768)).astype(np.float32)
        y = np.tile(np.arange(4), 6)
        head = LandCoverClassifierHead(scheme=FOUR_CLASS_SCHEME, backend="numpy", embedding_dim=768).fit(X, y)

        # 1. Live backbone + fitted head
        res_fitted = run_site_feasibility_pipeline(
            raster_path=s2_path,
            scheme=FOUR_CLASS_SCHEME,
            classifier=head,
            use_terramind_backbone=True,
            extract_fn=mock_extract,
            links=[("l1", LineString([(20, 200), (380, 200)]))],
        )
        self.assertEqual(len(calls), 1)
        prov = res_fitted.land_cover_map.provenance
        self.assertFalse(prov.is_fallback)
        self.assertEqual(prov.prediction_source, "fitted_model")
        self.assertEqual(prov.backbone_model, "terramind_v1_base")
        self.assertEqual(prov.input_scene, "s2_live.tif")
        self.assertIn("manifest_hash", res_fitted.manifest)

        # 2. Live backbone without fitted weights -> embedding fallback with backbone recorded
        res_fb = run_site_feasibility_pipeline(
            raster_path=s2_path,
            scheme=FOUR_CLASS_SCHEME,
            use_terramind_backbone=True,
            extract_fn=mock_extract,
            links=[("l1", LineString([(20, 200), (380, 200)]))],
        )
        self.assertTrue(res_fb.land_cover_map.provenance.is_fallback)
        self.assertEqual(res_fb.land_cover_map.provenance.prediction_source, "embedding_prototype_fallback")
        self.assertEqual(res_fb.land_cover_map.provenance.backbone_model, "terramind_v1_base")
        self.assertEqual(res_fb.land_cover_map.provenance.input_scene, "s2_live.tif")

        # 3. Offline mode (use_terramind_backbone=False, no extract_fn) -> spectral heuristic fallback
        res_offline = run_site_feasibility_pipeline(
            raster_path=s2_path,
            scheme=FOUR_CLASS_SCHEME,
            use_terramind_backbone=False,
            links=[("l1", LineString([(20, 200), (380, 200)]))],
        )
        self.assertTrue(res_offline.land_cover_map.provenance.is_fallback)
        self.assertEqual(res_offline.land_cover_map.provenance.prediction_source, "heuristic_spectral_fallback")
        self.assertIsNone(res_offline.land_cover_map.provenance.backbone_model)
        self.assertEqual(res_offline.land_cover_map.provenance.input_scene, "s2_live.tif")

    def test_api_health_and_viewer(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["viewer_ready"])
        self.assertTrue(data["sample_embeddings_ready"])

        viewer_resp = self.client.get("/")
        self.assertEqual(viewer_resp.status_code, 200)
        self.assertIn("Feature 3 Site Feasibility Viewer", viewer_resp.text)

    def test_api_cached_demo_endpoint(self):
        demo_report = ROOT / "outputs" / "feature3_demo" / "demo_report.json"
        if not demo_report.exists():
            self.skipTest("outputs/feature3_demo/demo_report.json not generated")

        resp_fitted = self.client.get("/v1/feasibility/demo?mode=fitted")
        self.assertEqual(resp_fitted.status_code, 200)
        body = resp_fitted.json()
        self.assertTrue(body["cached"])
        self.assertEqual(body["mode"], "fitted")
        for layer_key in ("land_cover", "telecom_links", "transmission_spans", "solar_parcels"):
            self.assertEqual(body["layers"][layer_key]["type"], "FeatureCollection")
        self.assertFalse(body["summary"]["land_cover_provenance"]["is_fallback"])

        resp_fb = self.client.get("/v1/feasibility/demo?mode=fallback")
        self.assertEqual(resp_fb.status_code, 200)
        self.assertTrue(resp_fb.json()["summary"]["land_cover_provenance"]["is_fallback"])
        # Confirm default fitted demo manifest hash remains intact
        self.assertEqual(
            body["summary"]["manifest"]["manifest_hash"],
            "6f0513275ab60fc5a36b7359b95ecc8fed0dae9739fcd257c047356d4a66a2a5",
        )

    def test_api_karnataka_scenario_and_viewer_controls(self):
        k_report = ROOT / "outputs" / "karnataka_scenario" / "karnataka_report.json"
        if not k_report.exists():
            self.skipTest("outputs/karnataka_scenario/karnataka_report.json not generated")

        health = self.client.get("/health").json()
        self.assertTrue(health["karnataka_scenario_ready"])

        resp = self.client.get("/v1/feasibility/demo?scenario=karnataka")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["scenario"], "karnataka")
        self.assertTrue(body["cached"])
        import json as _json

        expected_hash = _json.loads(k_report.read_text(encoding="utf-8"))["manifest_hash"]
        self.assertEqual(len(expected_hash), 64)
        self.assertEqual(body["summary"]["manifest"]["manifest_hash"], expected_hash)
        for layer_key in ("land_cover", "telecom_links", "transmission_spans", "solar_parcels"):
            self.assertEqual(body["layers"][layer_key]["type"], "FeatureCollection")

        top_parcel = body["layers"]["solar_parcels"]["features"][0]["properties"]
        self.assertEqual(top_parcel["parcel_id"], "pavagada_dryland_parcel")
        self.assertEqual(top_parcel["status"], "pass")

        sens = body["canopy_height_sensitivity_check"]
        self.assertGreater(sens["malnad_25m_forest_loss_db"], sens["malnad_3m_scrub_loss_db"])

        viewer_html = self.client.get("/").text
        self.assertIn('id="scenarioSelect"', viewer_html)
        self.assertIn("Karnataka Scenario", viewer_html)
        self.assertIn('id="btnLivePost"', viewer_html)

    def test_api_post_corridor_feasibility_and_determinism(self):
        payload = {
            "scheme": "extended",
            "offline": True,
            "use_demo_weights": False,
            "links": [
                {"link_id": "lnk_1", "site_id": "site_alpha", "tx": [10, 70], "rx": [130, 70]},
            ],
            "corridors": [
                {
                    "corridor_id": "corr_1",
                    "geometry": {"type": "LineString", "coordinates": [[10, 70], [130, 70]]},
                }
            ],
            "parcels": [
                {
                    "parcel_id": "parcel_1",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[20, 20], [120, 20], [120, 120], [20, 120], [20, 20]]],
                    },
                }
            ],
        }

        r1 = self.client.post("/v1/feasibility/corridor", json=payload)
        r2 = self.client.post("/v1/feasibility/corridor", json=payload)
        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)

        d1, d2 = r1.json(), r2.json()
        self.assertTrue(d1["provenance"]["is_fallback"])
        self.assertEqual(d1["provenance"]["prediction_source"], "embedding_prototype_fallback")
        self.assertEqual(d1["manifest"]["manifest_hash"], d2["manifest"]["manifest_hash"])
        self.assertEqual(d1["telecom"]["geojson"]["type"], "FeatureCollection")
        self.assertEqual(d1["transmission"]["geojson"]["type"], "FeatureCollection")
        self.assertEqual(d1["solar"]["geojson"]["type"], "FeatureCollection")

        # Now request with demo fitted weights -> is_fallback becomes False
        if (ROOT / "outputs" / "demo_weights" / "land_cover_head_extended.npz").exists():
            payload_fitted = {**payload, "use_demo_weights": True}
            rf = self.client.post("/v1/feasibility/corridor", json=payload_fitted)
            self.assertEqual(rf.status_code, 200)
            df = rf.json()
            self.assertFalse(df["provenance"]["is_fallback"])
            self.assertEqual(df["provenance"]["prediction_source"], "fitted_model")

    def test_api_validation_errors(self):
        # Empty request (no links, corridors, or parcels) -> 400
        r_bad = self.client.post("/v1/feasibility/corridor", json={"scheme": "4class"})
        self.assertEqual(r_bad.status_code, 400)

        # Missing raster file -> 404
        r_missing = self.client.post(
            "/v1/feasibility/corridor",
            json={
                "raster_path": "sample_data/does_not_exist.tif",
                "links": [{"link_id": "l1", "tx": [0, 0], "rx": [10, 10]}],
            },
        )
        self.assertEqual(r_missing.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
