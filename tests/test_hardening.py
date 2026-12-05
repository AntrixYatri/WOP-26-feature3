"""Hardening tests for CRS reprojection, nodata/NaN/Inf guardrails, pre-classified
inputs, ps4 vs. extended mappings, uncertain cover handling, and extensible provenance.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from fastapi.testclient import TestClient
from pyproj import Transformer
from rasterio.transform import from_origin
from shapely.geometry import LineString, Polygon, mapping

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import app  # noqa: E402
from site_feasibility import (  # noqa: E402
    EXTENDED_CLASS_SCHEME,
    LandCoverMap,
    compute_slope_degrees,
    evaluate_telecom_links,
    evaluate_transmission_corridors,
    run_site_feasibility_pipeline,
    screen_solar_sites,
)
from site_feasibility.geometry_utils import reproject_geometry  # noqa: E402
from site_feasibility.schemas import FOUR_CLASS_NAMES, normalize_scheme_name  # noqa: E402
from site_feasibility.telecom_rf import resolve_canopy_height_grid  # noqa: E402


class GeospatialHardeningTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)
        self.client = TestClient(app)

    def tearDown(self):
        self._tmp.cleanup()

    def test_crs_reprojection_input_wgs84_and_export_wgs84_geojson(self):
        # 40x40 grid in EPSG:32643 (Karnataka UTM 43N), 10 m pixels -> 400 m x 400 m
        ox, oy_top = 700000.0, 1550000.0
        labels = np.full((40, 40), 4, dtype=np.int32)  # barren
        lc = LandCoverMap.from_classified_raster(
            labels,
            scheme=EXTENDED_CLASS_SCHEME,
            transform=from_origin(ox, oy_top, 10.0, 10.0),
            crs="EPSG:32643",
        )

        # Build geometries in EPSG:32643 and convert them to EPSG:4326 to simulate frontend/GeoJSON inputs
        utm_poly = Polygon([(ox + 50, oy_top - 350), (ox + 350, oy_top - 350), (ox + 350, oy_top - 50), (ox + 50, oy_top - 50)])
        utm_line = LineString([(ox + 50, oy_top - 200), (ox + 350, oy_top - 200)])
        wgs_poly = reproject_geometry(utm_poly, "EPSG:32643", "EPSG:4326")
        wgs_line = reproject_geometry(utm_line, "EPSG:32643", "EPSG:4326")

        res = run_site_feasibility_pipeline(
            land_cover_map=lc,
            input_crs="EPSG:4326",
            export_wgs84=True,
            links=[("lnk_wgs", wgs_line)],
            corridors=[("corr_wgs", wgs_line)],
            parcels=[("parcel_wgs", wgs_poly)],
            output_dir=self.tmpdir / "wgs_out",
            export_land_cover_geojson=True,
        )

        # Meter-accurate area (~9 ha) & link length (~300 m) computed in projected UTM
        parcel = res.solar_report.parcels[0]
        self.assertEqual(parcel.status, "pass")
        self.assertAlmostEqual(parcel.area_ha, 9.0, delta=0.2)
        link = res.telecom_report.links[0]
        self.assertAlmostEqual(link.path_length_m, 300.0, delta=3.0)

        # Exported GeoJSON is valid EPSG:4326 lon/lat
        solar_fc = res.solar_report.to_geojson(crs_name=str(lc.crs), to_wgs84=True)
        self.assertEqual(solar_fc["crs"]["properties"]["name"], "EPSG:4326")
        first_coord = solar_fc["features"][0]["geometry"]["coordinates"][0][0]
        # Karnataka longitude ~76.8, latitude ~14.0
        self.assertTrue(70.0 < first_coord[0] < 85.0, f"Expected lon in India range, got {first_coord}")
        self.assertTrue(8.0 < first_coord[1] < 20.0, f"Expected lat in India range, got {first_coord}")

    def test_nodata_nan_inf_guardrails_across_layers(self):
        # Land cover raster with nodata=255 in half of the parcel
        raw_lc = np.full((40, 40), 4, dtype=np.uint8)  # barren
        raw_lc[:, :20] = 255  # nodata
        lc_path = self.tmpdir / "lc_nodata.tif"
        transform = from_origin(0.0, 400.0, 10.0, 10.0)
        with rasterio.open(
            lc_path, "w", driver="GTiff", height=40, width=40, count=1,
            dtype="uint8", crs="EPSG:32633", transform=transform, nodata=255,
        ) as dst:
            dst.write(raw_lc, 1)

        lc = LandCoverMap.from_classified_raster(lc_path, scheme=EXTENDED_CLASS_SCHEME)
        parcel = Polygon([(100, 100), (300, 100), (300, 300), (100, 300)])
        summary = lc.summarize_geometry(parcel, feature_id="p_half_nodata")
        # Valid half is 100% barren (nodata pixels excluded from denominator!)
        self.assertAlmostEqual(summary.class_fractions["barren"], 1.0, places=5)
        self.assertTrue(any("nodata" in w.lower() for w in summary.warnings))

        # DEM with NaN, Inf, and -9999 nodata on a flat 100 m surface
        dem = np.full((40, 40), 100.0, dtype=np.float32)
        dem[0:5, 0:5] = np.nan
        dem[5:10, 5:10] = np.inf
        slope = compute_slope_degrees(dem, transform=transform)
        self.assertTrue(np.isnan(slope[0, 0]))
        self.assertTrue(np.isnan(slope[6, 6]))
        # Interior finite cells remain ~0 deg, not corrupted by NaN/Inf
        self.assertAlmostEqual(float(slope[25, 25]), 0.0, places=4)

        # Canopy height with NaN cells falls back to class height (forest=18m) instead of 0m
        forest_lc = LandCoverMap.from_classified_raster(
            np.full((20, 20), 2, dtype=np.int32),  # forest
            scheme=EXTENDED_CLASS_SCHEME,
            transform=from_origin(0.0, 200.0, 10.0, 10.0),
            crs="EPSG:32633",
        )
        canopy = np.full((20, 20), 22.0, dtype=np.float32)
        canopy[0:5, 0:5] = np.nan
        resolved, src = resolve_canopy_height_grid(forest_lc, canopy_height_raster=canopy)
        self.assertEqual(src, "canopy_height_raster")
        self.assertAlmostEqual(float(resolved[0, 0]), 18.0, places=4)
        self.assertAlmostEqual(float(resolved[10, 10]), 22.0, places=4)

        # Multi-season NDVI with all-NaN region does not warn or crash
        ndvi1 = np.full((40, 40), np.nan, dtype=np.float32)
        ndvi2 = np.full((40, 40), np.nan, dtype=np.float32)
        solar_rep = screen_solar_sites(
            lc,
            [("p_ndvi_nan", parcel)],
            dem_raster=dem,
            multi_season_ndvi_rasters=[ndvi1, ndvi2],
        )
        self.assertEqual(solar_rep.parcels[0].status, "pass")
        self.assertAlmostEqual(solar_rep.parcels[0].mean_slope_deg, 0.0, places=3)

    def test_ps4_scheme_preclassified_geojson_uncertain_class_and_extensible_provenance(self):
        # Verify ps4 alias maps cleanly to 4class
        self.assertEqual(normalize_scheme_name("ps4"), "4class")

        # Custom teammate ps4 raster mapping (1..4 + 5="type uncertain", 0=nodata)
        raw = np.full((30, 30), 4, dtype=np.uint8)  # agriculture
        raw[:, 15:] = 5  # type uncertain
        lc_ps4 = LandCoverMap.from_classified_raster(
            raw,
            scheme="ps4",
            class_id_mapping={1: "water", 2: "urban", 3: "forest", 4: "agriculture", 5: "type uncertain"},
            nodata_value=0,
            transform=from_origin(0.0, 300.0, 10.0, 10.0),
            crs="EPSG:32633",
        )
        self.assertEqual(lc_ps4.scheme, "4class")
        self.assertEqual(lc_ps4.class_names[:4], FOUR_CLASS_NAMES)
        self.assertIn("uncertain", lc_ps4.class_names)

        # Test uncertain cover handling across Telecom, Transmission, and Solar
        uncertain_poly = Polygon([(160, 20), (280, 20), (280, 280), (160, 280)])
        uncertain_line = LineString([(160, 150), (280, 150)])

        rf_rep = evaluate_telecom_links(lc_ps4, [("lnk_unc", uncertain_line)])
        self.assertGreater(rf_rep.links[0].segment_lengths_m["dense_vegetation"], 0.0)

        tx_rep = evaluate_transmission_corridors(lc_ps4, [("corr_unc", uncertain_line)])
        self.assertTrue(any("uncertain" in w.lower() for w in tx_rep.spans[0].warnings))

        solar_rep = screen_solar_sites(lc_ps4, [("p_unc", uncertain_poly)])
        self.assertEqual(solar_rep.parcels[0].status, "soft_flag")
        self.assertTrue(any("uncertain" in r.lower() for r in solar_rep.parcels[0].soft_exclusion_reasons))

        # Pre-classified GeoJSON ingestion + extensible teammate provenance via FastAPI
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": mapping(Polygon([(0, 0), (200, 0), (200, 200), (0, 200)])),
                    "properties": {"class_name": "barren"},
                }
            ],
        }
        resp = self.client.post(
            "/v1/feasibility/corridor",
            json={
                "scheme": "extended",
                "classified_geojson": fc,
                "scene_ids": ["S2A_MSIL2A_20260215T050911"],
                "model_version": "classify-v1.2.0",
                "input_hashes": {"boundary_sha256": "abc123"},
                "upstream_provenance": {"module": "classify"},
                "parcels": [
                    {
                        "parcel_id": "p_precls",
                        "geometry": mapping(Polygon([(20, 20), (180, 20), (180, 180), (20, 180)])),
                    }
                ],
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["provenance"]["prediction_source"], "preclassified_input")
        self.assertEqual(body["provenance"]["scene_ids"], ["S2A_MSIL2A_20260215T050911"])
        self.assertEqual(body["provenance"]["model_version"], "classify-v1.2.0")
        self.assertEqual(body["provenance"]["input_hashes"], {"boundary_sha256": "abc123"})
        self.assertEqual(body["solar"]["parcels"][0]["status"], "pass")


if __name__ == "__main__":
    unittest.main(verbosity=2)
