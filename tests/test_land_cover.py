"""Unit tests for the downstream land cover layer (embeddings -> classes/polygons)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from site_feasibility.land_cover import (  # noqa: E402
    LandCoverClassifierHead,
    LandCoverMapper,
    compute_ndvi_from_sentinel2,
)
from site_feasibility.schemas import (  # noqa: E402
    EXTENDED_CLASS_NAMES,
    EXTENDED_CLASS_SCHEME,
    FOUR_CLASS_NAMES,
    FOUR_CLASS_SCHEME,
)


def _make_synthetic_s2_cube(height: int = 40, width: int = 40, bands: int = 13) -> np.ndarray:
    """Create a synthetic 12- or 13-band Sentinel-2 cube with 4 distinct quadrants:
    Top-Left: Water, Top-Right: Urban, Bottom-Left: Forest, Bottom-Right: Agriculture.
    """
    arr = np.full((bands, height, width), 1000, dtype=np.uint16)
    h2, w2 = height // 2, width // 2

    # Band indices in 13-band layout (B11=11, B12=12); in 12-band layout (B11=10, B12=11)
    swir1 = 11 if bands == 13 else 10
    swir2 = 12 if bands == 13 else 11

    # Quadrant 1 (Top-Left): Water -> high green (B3=2), very low NIR (B8=7) & SWIR
    arr[1, :h2, :w2] = 900    # B2 blue
    arr[2, :h2, :w2] = 1400   # B3 green
    arr[3, :h2, :w2] = 600    # B4 red
    arr[7, :h2, :w2] = 200    # B8 nir
    arr[swir1, :h2, :w2] = 150
    arr[swir2, :h2, :w2] = 100

    # Quadrant 2 (Top-Right): Urban -> low NDVI, high SWIR1 & SWIR2 (positive NDBI)
    arr[1, :h2, w2:] = 1800
    arr[2, :h2, w2:] = 1900
    arr[3, :h2, w2:] = 2100
    arr[7, :h2, w2:] = 1900
    arr[swir1, :h2, w2:] = 3400
    arr[swir2, :h2, w2:] = 3100

    # Quadrant 3 (Bottom-Left): Dense Forest -> very high NDVI, dark visible & low SWIR
    arr[1, h2:, :w2] = 300
    arr[2, h2:, :w2] = 450
    arr[3, h2:, :w2] = 350
    arr[7, h2:, :w2] = 3800
    arr[swir1, h2:, :w2] = 800
    arr[swir2, h2:, :w2] = 400

    # Quadrant 4 (Bottom-Right): Agriculture -> moderate NDVI, brighter visible/SWIR
    arr[1, h2:, w2:] = 1100
    arr[2, h2:, w2:] = 1400
    arr[3, h2:, w2:] = 1400
    arr[7, h2:, w2:] = 3300
    arr[swir1, h2:, w2:] = 2200
    arr[swir2, h2:, w2:] = 1500

    return arr


def _write_geotiff(path: Path, array: np.ndarray, pixel_size: float = 10.0) -> Path:
    bands, h, w = array.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=bands,
        dtype=array.dtype,
        crs="EPSG:32633",
        transform=from_origin(0.0, float(h) * pixel_size, pixel_size, pixel_size),
    ) as dst:
        dst.write(array)
    return path


class LandCoverLayerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_numpy_head_fit_predict_save_load(self):
        rng = np.random.default_rng(7)
        n_per_class = 20
        dim = 32
        centers = rng.standard_normal((4, dim)).astype(np.float32) * 3.0
        X = np.vstack([centers[c] + rng.standard_normal((n_per_class, dim)) * 0.25 for c in range(4)]).astype(np.float32)
        y = np.repeat(np.arange(4), n_per_class)

        head = LandCoverClassifierHead(scheme=FOUR_CLASS_SCHEME, backend="numpy", embedding_dim=dim)
        head.fit(X, y, epochs=150, lr=0.1)
        preds = head.predict(X)
        acc = float((preds == y).mean())
        self.assertGreater(acc, 0.95)

        weights_path = self.tmpdir / "head.npz"
        head.save(weights_path)
        loaded = LandCoverClassifierHead.load(weights_path)
        np.testing.assert_allclose(head.predict_proba(X), loaded.predict_proba(X), atol=1e-6)

    def test_missing_weights_falls_back_cleanly(self):
        mapper = LandCoverMapper(
            scheme=FOUR_CLASS_SCHEME,
            weights_path=self.tmpdir / "does_not_exist.npz",
        )
        self.assertFalse(mapper.has_fitted_classifier)

        emb = np.ones((1, 196, 768), dtype=np.float32)
        lc_map = mapper.classify_patch_embeddings(emb, output_shape=(28, 28))
        self.assertEqual(lc_map.shape, (28, 28))
        self.assertEqual(lc_map.probabilities.shape, (4, 28, 28))
        self.assertTrue(lc_map.provenance.is_fallback)
        self.assertEqual(lc_map.provenance.prediction_source, "embedding_prototype_fallback")
        np.testing.assert_allclose(lc_map.probabilities.sum(axis=0), 1.0, atol=1e-5)

    def test_fitted_head_marks_non_fallback_provenance(self):
        rng = np.random.default_rng(11)
        X = rng.standard_normal((40, 768)).astype(np.float32)
        y = np.tile(np.arange(4), 10)
        head = LandCoverClassifierHead(scheme=FOUR_CLASS_SCHEME, backend="numpy", embedding_dim=768).fit(X, y)

        mapper = LandCoverMapper(scheme=FOUR_CLASS_SCHEME, classifier=head)
        self.assertTrue(mapper.has_fitted_classifier)

        patch_emb = rng.standard_normal((1, 196, 768)).astype(np.float32)
        lc_map = mapper.classify_patch_embeddings(patch_emb, output_shape=(28, 28))
        self.assertFalse(lc_map.provenance.is_fallback)
        self.assertEqual(lc_map.provenance.prediction_source, "fitted_model")
        self.assertEqual(lc_map.provenance.model_backend, "numpy")

        pooled_out = mapper.classify_pooled_embeddings(patch_emb.mean(axis=1))
        self.assertFalse(pooled_out["provenance"].is_fallback)
        self.assertEqual(pooled_out["probabilities"].shape, (1, 4))

    def test_spectral_fallback_on_synthetic_geotiff_4class_and_extended(self):
        cube = _make_synthetic_s2_cube(40, 40, bands=13)
        tif_path = _write_geotiff(self.tmpdir / "s2_quadrants.tif", cube)

        mapper4 = LandCoverMapper(scheme=FOUR_CLASS_SCHEME)
        lc4 = mapper4.classify_sentinel2_raster(tif_path)
        self.assertTrue(lc4.provenance.is_fallback)
        self.assertEqual(lc4.provenance.prediction_source, "heuristic_spectral_fallback")
        self.assertEqual(lc4.class_names, FOUR_CLASS_NAMES)
        # Check dominant class in each quadrant
        self.assertEqual(lc4.class_names[int(lc4.labels[5, 5])], "water")
        self.assertEqual(lc4.class_names[int(lc4.labels[5, 35])], "urban")
        self.assertEqual(lc4.class_names[int(lc4.labels[35, 5])], "forest")
        self.assertEqual(lc4.class_names[int(lc4.labels[35, 35])], "agriculture")

        mapper6 = LandCoverMapper(scheme=EXTENDED_CLASS_SCHEME)
        lc6 = mapper6.classify_sentinel2_raster(tif_path)
        self.assertEqual(lc6.class_names, EXTENDED_CLASS_NAMES)
        self.assertEqual(lc6.probabilities.shape, (6, 40, 40))

        ndvi, _, _ = compute_ndvi_from_sentinel2(tif_path)
        self.assertGreater(float(ndvi[35, 5]), 0.6)   # forest high NDVI
        self.assertLess(float(ndvi[5, 5]), 0.0)       # water negative NDVI

    def test_vectorization_raster_export_and_parcel_summary(self):
        cube = _make_synthetic_s2_cube(40, 40, bands=12)
        tif_path = _write_geotiff(self.tmpdir / "s2_12.tif", cube)
        lc = LandCoverMapper(scheme=FOUR_CLASS_SCHEME).classify_sentinel2_raster(tif_path)

        fc = lc.to_geojson(min_area_m2=100.0)
        self.assertEqual(fc["type"], "FeatureCollection")
        self.assertGreaterEqual(len(fc["features"]), 4)
        self.assertIn("provenance", fc["metadata"])

        out_tif = lc.save_raster(self.tmpdir / "lc_out.tif", include_probabilities=True)
        with rasterio.open(out_tif) as src:
            self.assertEqual(src.count, 5)  # labels + 4 class probs

        # Forest quadrant is bottom-left: x in [0, 200], y in [0, 200]
        forest_parcel = Polygon([(20, 20), (180, 20), (180, 180), (20, 180)])
        summary = lc.summarize_geometry(forest_parcel, feature_id="p_forest")
        self.assertTrue(summary.valid_geometry)
        self.assertEqual(summary.dominant_class, "forest")
        self.assertGreater(summary.class_fractions["forest"], 0.95)
        self.assertGreater(summary.mean_confidence, 0.5)

        # Invalid empty geometry handled cleanly
        empty_summary = lc.summarize_geometry(Polygon(), feature_id="p_empty")
        self.assertFalse(empty_summary.valid_geometry)
        self.assertEqual(empty_summary.pixel_count, 0)

    def test_sample_outputs_river2_embeddings_if_present(self):
        emb_path = ROOT / "sample_outputs" / "River_2_embeddings.npy"
        pooled_path = ROOT / "sample_outputs" / "River_2_pooled_features.npy"
        if not emb_path.exists() or not pooled_path.exists():
            self.skipTest("sample_outputs/River_2_*.npy not present")

        emb = np.load(emb_path)
        pooled = np.load(pooled_path)
        mapper = LandCoverMapper(scheme=FOUR_CLASS_SCHEME)
        lc = mapper.classify_patch_embeddings(emb, output_shape=(64, 64))
        self.assertEqual(lc.shape, (64, 64))
        self.assertTrue(lc.provenance.is_fallback)

        pooled_res = mapper.classify_pooled_embeddings(pooled)
        self.assertEqual(len(pooled_res["predicted_classes"]), 1)
        self.assertIn(pooled_res["predicted_classes"][0], FOUR_CLASS_NAMES)

    def test_train_and_save_demo_classifier_heads_switches_provenance(self):
        from site_feasibility.train_head import train_and_save_demo_classifier_heads

        weights_dir = self.tmpdir / "demo_weights"
        summary = train_and_save_demo_classifier_heads(
            output_dir=weights_dir,
            backend="numpy",
            river_embeddings_path=ROOT / "sample_outputs" / "River_2_embeddings.npy",
        )
        self.assertGreater(summary["4class"]["val_accuracy"], 0.90)
        self.assertGreater(summary["extended"]["val_accuracy"], 0.90)

        emb = np.ones((1, 196, 768), dtype=np.float32)
        fitted_mapper = LandCoverMapper(
            scheme=EXTENDED_CLASS_SCHEME,
            weights_path=summary["extended"]["weights_path"],
        )
        fallback_mapper = LandCoverMapper(scheme=EXTENDED_CLASS_SCHEME)

        lc_fitted = fitted_mapper.classify_patch_embeddings(emb)
        lc_fallback = fallback_mapper.classify_patch_embeddings(emb)

        self.assertFalse(lc_fitted.provenance.is_fallback)
        self.assertEqual(lc_fitted.provenance.prediction_source, "fitted_model")
        self.assertTrue(lc_fallback.provenance.is_fallback)
        self.assertEqual(lc_fallback.provenance.prediction_source, "embedding_prototype_fallback")


if __name__ == "__main__":
    unittest.main(verbosity=2)
