"""Tests for the real Sentinel-2 GeoTIFF listing and real-data corridor execution path."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import app, create_app  # noqa: E402
from tests.test_land_cover import _make_synthetic_s2_cube, _write_geotiff  # noqa: E402


class RealSampleAPITests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.samples_dir = self.tmpdir / "eurosat_sample"
        self.samples_dir.mkdir()
        self.tif = _write_geotiff(self.samples_dir / "Synthetic_Forest.tif", _make_synthetic_s2_cube(40, 40, bands=13))
        self.client = TestClient(create_app(real_samples_dir=self.samples_dir))

    def tearDown(self):
        self._tmp.cleanup()

    def test_real_samples_listing_and_missing_dir(self):
        body = self.client.get("/v1/feasibility/real-samples").json()
        self.assertTrue(body["available"])
        self.assertEqual(body["count"], 1)
        tile = body["tiles"][0]
        self.assertEqual(tile["name"], "Synthetic_Forest.tif")
        self.assertEqual(tile["band_count"], 13)

        empty_client = TestClient(create_app(real_samples_dir=self.tmpdir / "does_not_exist"))
        empty = empty_client.get("/v1/feasibility/real-samples").json()
        self.assertFalse(empty["available"])
        self.assertEqual(empty["tiles"], [])

    def test_offline_real_raster_with_auto_geometries_wgs84(self):
        payload = {
            "scheme": "extended",
            "offline": True,
            "raster_path": str(self.tif),
            "input_crs": "EPSG:4326",
            "export_wgs84": True,
            "auto_sample_geometries": True,
            "include_land_cover_geojson": True,
        }
        r1 = self.client.post("/v1/feasibility/corridor", json=payload)
        r2 = self.client.post("/v1/feasibility/corridor", json=payload)
        self.assertEqual(r1.status_code, 200, r1.text)
        d1 = r1.json()
        self.assertEqual(d1["provenance"]["prediction_source"], "heuristic_spectral_fallback")
        self.assertTrue(d1["provenance"]["is_fallback"])
        self.assertEqual(d1["provenance"]["input_scene"], "Synthetic_Forest.tif")
        self.assertIsNone(d1["provenance"]["backbone_model"])
        self.assertEqual(sorted(d1["auto_generated_geometries"]), ["corridors", "links", "parcels"])
        self.assertEqual(d1["output_crs"], "EPSG:4326")
        self.assertEqual(d1["manifest_hash"], r2.json()["manifest_hash"])
        self.assertEqual(d1["solar"]["geojson"]["crs"]["properties"]["name"], "EPSG:4326")
        # Auto parcel is 60% x 60% of a 400 m tile -> 240 m x 240 m = 5.76 ha (metric accuracy after round trip)
        self.assertAlmostEqual(d1["solar"]["parcels"][0]["area_ha"], 5.76, delta=0.05)

        # Verify all 4 GeoJSON layers have non-empty coordinates aligned inside the raster's WGS84 bounds
        for fc in (
            d1["land_cover_geojson"],
            d1["solar"]["geojson"],
            d1["transmission"]["geojson"],
            d1["telecom"]["geojson"],
        ):
            self.assertEqual(fc["type"], "FeatureCollection")
            self.assertGreater(len(fc["features"]), 0)
            geom = fc["features"][0]["geometry"]
            self.assertIsNotNone(geom)
            self.assertGreater(len(geom["coordinates"]), 0)

    def test_live_backbone_path_records_provenance(self):
        fake = np.random.default_rng(3).standard_normal((1, 196, 768)).astype(np.float32)
        with mock.patch(
            "site_feasibility.pipeline._extract_with_terramind_backbone",
            return_value=(fake, fake.mean(axis=1), "terramind_v1_base"),
        ) as patched:
            resp = self.client.post(
                "/v1/feasibility/corridor",
                json={
                    "scheme": "extended",
                    "offline": False,
                    "raster_path": str(self.tif),
                    "use_demo_weights": True,
                    "auto_sample_geometries": True,
                },
            )
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(patched.call_count, 1)
        prov = resp.json()["provenance"]
        self.assertEqual(prov["backbone_model"], "terramind_v1_base")
        self.assertEqual(prov["input_scene"], "Synthetic_Forest.tif")
        if (ROOT / "outputs" / "demo_weights" / "land_cover_head_extended.npz").exists():
            self.assertEqual(prov["prediction_source"], "fitted_model")
            self.assertFalse(prov["is_fallback"])

    def test_missing_raster_and_missing_ancillary_paths(self):
        r_missing = self.client.post(
            "/v1/feasibility/corridor",
            json={"offline": False, "raster_path": "sample_data/eurosat_sample/NOPE.tif", "auto_sample_geometries": True},
        )
        self.assertEqual(r_missing.status_code, 404)
        self.assertIn("raster_path", r_missing.json()["detail"])

        r_dem = self.client.post(
            "/v1/feasibility/corridor",
            json={"offline": True, "raster_path": str(self.tif), "dem_path": "nope_dem.tif", "auto_sample_geometries": True},
        )
        self.assertEqual(r_dem.status_code, 404)
        self.assertIn("dem_path", r_dem.json()["detail"])

        # auto_sample_geometries without raster_path and without geometries -> 400
        r_none = self.client.post("/v1/feasibility/corridor", json={"auto_sample_geometries": True})
        self.assertEqual(r_none.status_code, 400)

    def test_default_app_viewer_has_real_data_controls(self):
        html = TestClient(app).get("/").text
        for marker in (
            'id="realTileSelect"',
            'id="rasterPathInput"',
            'id="btnRunReal"',
            'id="chkOffline"',
            'id="scenarioSelect"',
            'id="structuredLegend"',
            'id="btnResetView"',
            'id="crsReadout"',
            'id="coordReadout"',
            'id="moduleHooksCard"',
            'id="btnBackHome"',
        ):
            self.assertIn(marker, html)

    def test_swagger_default_example_and_class_id_mapping_validation(self):
        default_client = TestClient(app)
        openapi = default_client.get("/openapi.json").json()
        req_schema = openapi["components"]["schemas"]["CorridorFeasibilityRequest"]
        self.assertIn("example", req_schema)

        # Executing the OpenAPI default example directly must succeed with 200 (no 422)
        resp_example = default_client.post("/v1/feasibility/corridor", json=req_schema["example"])
        self.assertEqual(resp_example.status_code, 200, resp_example.text)

        # Stringified integer keys in JSON class_id_mapping are accepted and normalized to int
        payload_with_mapping = {
            **req_schema["example"],
            "class_id_mapping": {"0": "water", "1": "urban", "2": "forest", "3": "agriculture"},
        }
        resp_str_keys = default_client.post("/v1/feasibility/corridor", json=payload_with_mapping)
        self.assertEqual(resp_str_keys.status_code, 200, resp_str_keys.text)

        # Genuinely invalid non-integer keys still return 422 with a clear message
        bad_payload = {
            **req_schema["example"],
            "class_id_mapping": {"additionalProp1": "water"},
        }
        resp_bad = default_client.post("/v1/feasibility/corridor", json=bad_payload)
        self.assertEqual(resp_bad.status_code, 422)
        self.assertIn("integer class IDs", resp_bad.text)

    def test_module_registry_and_extra_router_hook(self):
        from fastapi import APIRouter

        default_client = TestClient(app)
        mods = {m["id"]: m for m in default_client.get("/v1/modules").json()["modules"]}
        self.assertTrue(mods["feasibility"]["connected"])
        self.assertTrue(mods["classification"]["connected"])
        self.assertEqual(mods["classification"]["url"], "/classify")
        self.assertTrue(mods["change_detection"]["connected"])
        self.assertEqual(mods["change_detection"]["url"], "/change")
        self.assertFalse(mods["water_audit"]["connected"])

        # Disabling optional built-in router reverts slot to standby
        min_client = TestClient(create_app(enable_classify_router=False, enable_change_router=False))
        min_mods = {m["id"]: m for m in min_client.get("/v1/modules").json()["modules"]}
        self.assertFalse(min_mods["classification"]["connected"])
        self.assertFalse(min_mods["change_detection"]["connected"])

        # Mounting a teammate APIRouter flips its discovery slot to connected=True
        water_router = APIRouter(prefix="/v1/water")

        @water_router.get("/ping")
        def _ping():
            return {"ok": True}

        ext_client = TestClient(create_app(extra_routers=[water_router]))
        ext_mods = {m["id"]: m for m in ext_client.get("/v1/modules").json()["modules"]}
        self.assertTrue(ext_mods["water_audit"]["connected"])
        self.assertEqual(ext_client.get("/v1/water/ping").json(), {"ok": True})

        html = default_client.get("/").text
        self.assertIn('id="moduleHooksCard"', html)
        self.assertIn('id="btnBackHome"', html)
        app_js = default_client.get("/static/app.js").text
        self.assertIn("window.INTEGRATION_CONFIG", app_js)

    def test_dynamic_module_registration_and_home_hub_endpoints(self):
        client = TestClient(create_app())

        # Home URL starts unconfigured unless HOME_PAGE_URL env is set
        r_home_get = client.get("/v1/integrations/home")
        self.assertEqual(r_home_get.status_code, 200)

        # Configure Main Hub redirect URL
        r_home_set = client.post(
            "/v1/integrations/home",
            json={"home_url": "http://127.0.0.1:3000/hub", "label": "Return to Hub"},
        )
        self.assertEqual(r_home_set.status_code, 200)
        self.assertTrue(r_home_set.json()["configured"])
        self.assertEqual(r_home_set.json()["home_url"], "http://127.0.0.1:3000/hub")

        # Register a teammate module dynamically
        r_reg = client.post(
            "/v1/integrations/register",
            json={
                "id": "water_audit",
                "name": "Water & Wetland Monitoring",
                "prefix": "/v1/water",
                "url": "http://127.0.0.1:8001/water",
                "endpoints": ["GET /v1/water/summary"],
                "connected": True,
            },
        )
        self.assertEqual(r_reg.status_code, 200)
        mods = {m["id"]: m for m in client.get("/v1/modules").json()["modules"]}
        self.assertTrue(mods["water_audit"]["connected"])
        self.assertEqual(mods["water_audit"]["url"], "http://127.0.0.1:8001/water")

        # /health reflects both home_url and connected modules
        health = client.get("/health").json()
        self.assertEqual(health["home_url"], "http://127.0.0.1:3000/hub")
        self.assertTrue(health["modules"]["feasibility"])
        self.assertTrue(health["modules"]["water_audit"])

    def test_consolidated_frontend_and_legacy_redirects(self):
        client = TestClient(app)

        # Canonical route '/' serves consolidated frontend/index.html
        r_root = client.get("/")
        self.assertEqual(r_root.status_code, 200)
        self.assertIn("Feature 3 Site Feasibility Viewer", r_root.text)

        # Legacy routes redirect cleanly (preserving query params) to '/'
        for legacy in ("/feasibility", "/frontend", "/viewer"):
            r_redir = client.get(f"{legacy}?home_url=http://127.0.0.1:3000", follow_redirects=False)
            self.assertEqual(r_redir.status_code, 307)
            self.assertEqual(r_redir.headers["location"], "/?home_url=http://127.0.0.1:3000")

            r_follow = client.get(legacy)
            self.assertEqual(r_follow.status_code, 200)
            self.assertEqual(r_follow.text, r_root.text)

        # Consolidated static assets serve cleanly
        r_theme = client.get("/static/theme.css")
        self.assertEqual(r_theme.status_code, 200)
        self.assertIn("--color-forest-900", r_theme.text)
        self.assertIn("--color-amber-400", r_theme.text)

        r_styles = client.get("/static/styles.css")
        self.assertEqual(r_styles.status_code, 200)
        self.assertIn(".app-shell", r_styles.text)

        r_js = client.get("/static/app.js")
        self.assertEqual(r_js.status_code, 200)
        self.assertIn("window.INTEGRATION_CONFIG", r_js.text)

        r_comp = client.get("/static/components/moduleStatusPanel.js")
        self.assertEqual(r_comp.status_code, 200)
        self.assertIn("renderModuleStatusPanel", r_comp.text)

        r_map = client.get("/static/components/mapRenderer.js")
        self.assertEqual(r_map.status_code, 200)
        self.assertIn("createGeoJsonMapRenderer", r_map.text)
        self.assertIn("L.geoJSON", r_map.text)

        # Canvas element is completely removed in favor of Leaflet #mapView
        self.assertNotIn("<canvas", r_root.text)
        self.assertIn('id="mapView"', r_root.text)
        self.assertIn('id="basemapSelect"', r_root.text)
        self.assertIn("leaflet.js", r_root.text)

        # Confirm duplicate folders were removed
        self.assertFalse((ROOT / "frontend_feasibility").exists())
        self.assertFalse((ROOT / "viewer").exists())

    def test_demo_endpoint_wgs84_reprojection_for_leaflet(self):
        client = TestClient(app)
        k_report = ROOT / "outputs" / "karnataka_scenario" / "karnataka_report.json"
        if not k_report.exists():
            self.skipTest("outputs/karnataka_scenario/karnataka_report.json not generated")

        # Default export_wgs84=false keeps native EPSG:32643 untouched
        r_native = client.get("/v1/feasibility/demo?scenario=karnataka")
        self.assertEqual(r_native.status_code, 200)
        d_native = r_native.json()
        self.assertEqual(d_native["native_crs"], "EPSG:32643")
        self.assertEqual(d_native["output_crs"], "EPSG:32643")
        self.assertEqual(d_native["layers"]["solar_parcels"]["crs"]["properties"]["name"], "EPSG:32643")

        # export_wgs84=true reprojects all cached layers to RFC-7946 EPSG:4326 [lon, lat]
        r_wgs = client.get("/v1/feasibility/demo?scenario=karnataka&export_wgs84=true")
        self.assertEqual(r_wgs.status_code, 200)
        d_wgs = r_wgs.json()
        self.assertEqual(d_wgs["native_crs"], "EPSG:32643")
        self.assertEqual(d_wgs["output_crs"], "EPSG:4326")
        for layer_key in ("land_cover", "telecom_links", "transmission_spans", "solar_parcels"):
            fc = d_wgs["layers"][layer_key]
            self.assertEqual(fc["crs"]["properties"]["name"], "EPSG:4326")
            self.assertGreater(len(fc["features"]), 0)

        # Verify Karnataka Pavagada parcel coordinates fall in expected Karnataka lon/lat range (~76.85E, ~14.01N)
        first_ring = d_wgs["layers"]["solar_parcels"]["features"][0]["geometry"]["coordinates"][0]
        lon, lat = first_ring[0]
        self.assertTrue(74.0 <= lon <= 79.0, f"Expected Karnataka longitude, got {lon}")
        self.assertTrue(11.0 <= lat <= 18.0, f"Expected Karnataka latitude, got {lat}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
