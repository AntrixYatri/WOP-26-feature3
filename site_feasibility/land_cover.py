"""Downstream Land Cover Layer bridging TerraMind embeddings to land cover maps.

TerraMind (``terramind_v1_base``, ``S2L2A``) outputs patch embeddings of shape
``(1, 196, 768)`` and pooled features of shape ``(1, 768)`` without a built-in
classifier. This module provides:

1. ``LandCoverClassifierHead`` — a trainable and serializable classifier head
   supporting ``"sklearn"``, ``"torch"``, and zero-dependency ``"numpy"``
   backends.
2. Deterministic fallback modes when no trained weights exist:
   - Spectral-index heuristic fallback on Sentinel-2 GeoTIFFs (NDVI, NDWI,
     NDBI, SWIR/brightness) producing calibrated class probabilities.
   - Deterministic fixed-prototype projection fallback when only embeddings
     are supplied without weights.
   Every output carries explicit ``ProvenanceMetadata`` indicating whether
   predictions came from a fitted model or a fallback.
3. ``LandCoverMap`` — raster/probability container with polygon vectorization
   (GeoJSON), GeoTIFF export, and parcel/corridor zonal summarization.
"""

from __future__ import annotations

import json
import math
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import rasterio
from rasterio.features import rasterize as rasterio_rasterize
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine, from_origin
from shapely.geometry import mapping as shapely_mapping
from shapely.geometry import shape as shapely_shape

from .geometry_utils import (
    build_geojson_feature_collection,
    crs_equal,
    default_transform,
    pixel_area_from_transform,
    rasterize_geometry_mask,
    reproject_geometry,
    validate_and_repair_geometry,
)
from .schemas import (
    EXTENDED_CLASS_SCHEME,
    FOUR_CLASS_SCHEME,
    UNCERTAIN_CLASS_NAME,
    ProvenanceMetadata,
    canonicalize,
    get_class_names,
    get_class_to_index,
    normalize_class_label,
    normalize_scheme_name,
)

# ---------------------------------------------------------------------------
# Band index helpers for standard Sentinel-2 L2A layouts
# ---------------------------------------------------------------------------
# 13-band S2 layout: B1(0), B2(1), B3(2), B4(3), B5(4), B6(5), B7(6),
#                    B8(7), B8A(8), B9(9), B10(10), B11(11), B12(12)
# 12-band TerraMind S2L2A layout (B10 removed):
#                    B1(0), B2(1), B3(2), B4(3), B5(4), B6(5), B7(6),
#                    B8(7), B8A(8), B9(9), B11(10), B12(11)

_S2_12_IDX = {
    "blue": 1,   # B2
    "green": 2,  # B3
    "red": 3,    # B4
    "nir": 7,    # B8
    "swir1": 10, # B11
    "swir2": 11, # B12
}


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=axis, keepdims=True)).astype(np.float32)


def _bilinear_resize_chw(probs: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Pure-NumPy bilinear resize for a ``(C, H, W)`` float array."""
    c, sh, sw = probs.shape
    th, tw = target_shape
    if (sh, sw) == (th, tw):
        return probs.astype(np.float32, copy=False)
    if sh == 1 and sw == 1:
        return np.broadcast_to(probs, (c, th, tw)).astype(np.float32).copy()

    y_coords = np.linspace(0.0, sh - 1.0, th, dtype=np.float64) if th > 1 else np.array([0.0])
    x_coords = np.linspace(0.0, sw - 1.0, tw, dtype=np.float64) if tw > 1 else np.array([0.0])

    y0 = np.floor(y_coords).astype(int)
    x0 = np.floor(x_coords).astype(int)
    y1 = np.minimum(y0 + 1, sh - 1)
    x1 = np.minimum(x0 + 1, sw - 1)

    wy = (y_coords - y0)[:, None]  # (th, 1)
    wx = (x_coords - x0)[None, :]  # (1, tw)

    out = np.empty((c, th, tw), dtype=np.float32)
    for ch in range(c):
        plane = probs[ch]
        top = (1.0 - wx) * plane[y0[:, None], x0[None, :]] + wx * plane[y0[:, None], x1[None, :]]
        bot = (1.0 - wx) * plane[y1[:, None], x0[None, :]] + wx * plane[y1[:, None], x1[None, :]]
        out[ch] = ((1.0 - wy) * top + wy * bot).astype(np.float32)

    # Re-normalize probabilities across channels
    denom = np.clip(out.sum(axis=0, keepdims=True), 1e-8, None)
    return (out / denom).astype(np.float32)


def _read_s2_bands_12(
    raster_source: str | Path | np.ndarray,
    drop_band_index: int | None = 10,
    transform: Affine | None = None,
    crs: Any = None,
) -> tuple[np.ndarray, Affine, Any]:
    """Read a Sentinel-2 GeoTIFF or array into a 12-band float32 reflectance cube."""
    if isinstance(raster_source, np.ndarray):
        arr = np.asarray(raster_source, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D raster (C, H, W), got shape {arr.shape}.")
        used_transform = transform if transform is not None else default_transform(arr.shape[1], arr.shape[2])
        used_crs = crs if crs is not None else "EPSG:32633"
    else:
        path = Path(raster_source)
        if not path.exists():
            raise FileNotFoundError(f"Sentinel-2 raster not found: {path}")
        with rasterio.open(path) as src:
            arr = src.read().astype(np.float32)
            used_transform = transform if transform is not None else src.transform
            used_crs = crs if crs is not None else src.crs

    if arr.shape[0] == 13 and drop_band_index is not None:
        arr = np.delete(arr, drop_band_index, axis=0)
    elif arr.shape[0] != 12:
        raise ValueError(
            f"Expected 13-band or 12-band Sentinel-2 raster, got {arr.shape[0]} bands."
        )

    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    if float(arr.max()) > 2.0:
        arr = arr / 10000.0

    return arr, used_transform, used_crs


def compute_ndvi_from_sentinel2(
    raster_source: str | Path | np.ndarray,
    drop_band_index: int | None = 10,
) -> tuple[np.ndarray, Affine, Any]:
    """Compute NDVI ``(B8 - B4) / (B8 + B4)`` from a 12- or 13-band Sentinel-2 input."""
    cube, transform, crs = _read_s2_bands_12(raster_source, drop_band_index=drop_band_index)
    red = cube[_S2_12_IDX["red"]].astype(np.float64)
    nir = cube[_S2_12_IDX["nir"]].astype(np.float64)
    ndvi = (nir - red) / np.clip(nir + red, 1e-6, None)
    return np.clip(ndvi, -1.0, 1.0).astype(np.float32), transform, crs


# ---------------------------------------------------------------------------
# Summary & LandCoverMap containers
# ---------------------------------------------------------------------------

@dataclass
class LandCoverSummary:
    """Zonal land cover summary over a candidate parcel or corridor buffer."""

    feature_id: str | None
    valid_geometry: bool
    total_area_m2: float
    pixel_count: int
    class_fractions: dict[str, float]
    class_areas_m2: dict[str, float]
    dominant_class: str | None
    mean_confidence: float
    provenance: ProvenanceMetadata
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "feature_id": self.feature_id,
                "valid_geometry": self.valid_geometry,
                "total_area_m2": self.total_area_m2,
                "pixel_count": self.pixel_count,
                "class_fractions": self.class_fractions,
                "class_areas_m2": self.class_areas_m2,
                "dominant_class": self.dominant_class,
                "mean_confidence": self.mean_confidence,
                "provenance": self.provenance.to_dict(),
                "warnings": list(self.warnings),
            }
        )


@dataclass
class LandCoverMap:
    """Spatial land cover classification output with raster/vector helpers."""

    labels: np.ndarray          # (H, W) int32
    probabilities: np.ndarray   # (C, H, W) float32
    confidence: np.ndarray      # (H, W) float32
    class_names: tuple[str, ...]
    scheme: str
    transform: Affine
    crs: Any
    provenance: ProvenanceMetadata

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.labels.shape[0]), int(self.labels.shape[1])

    @property
    def class_to_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.class_names)}

    def class_mask(self, class_name: str) -> np.ndarray:
        """Return boolean 2D mask where pixels equal *class_name*."""
        if class_name not in self.class_to_index:
            return np.zeros(self.shape, dtype=bool)
        return self.labels == self.class_to_index[class_name]

    def summarize_geometry(
        self,
        raw_geom: Any,
        feature_id: str | None = None,
        all_touched: bool = True,
        geom_crs: Any = None,
    ) -> LandCoverSummary:
        """Summarize land cover fractions, area, and confidence inside *raw_geom*."""
        validated = validate_and_repair_geometry(
            raw_geom,
            expected_types=("Polygon", "MultiPolygon"),
            allow_repair=True,
        )
        zero_map = {name: 0.0 for name in self.class_names}

        if not validated.is_valid or validated.geometry is None:
            return LandCoverSummary(
                feature_id=feature_id,
                valid_geometry=False,
                total_area_m2=0.0,
                pixel_count=0,
                class_fractions=dict(zero_map),
                class_areas_m2=dict(zero_map),
                dominant_class=None,
                mean_confidence=0.0,
                provenance=self.provenance,
                warnings=validated.warnings,
            )

        geom = validated.geometry
        if geom_crs is not None and self.crs is not None and not crs_equal(geom_crs, self.crs):
            geom = reproject_geometry(geom, geom_crs, self.crs)

        mask = rasterize_geometry_mask(
            geom,
            out_shape=self.shape,
            transform=self.transform,
            all_touched=all_touched,
        )
        raw_pixel_count = int(mask.sum())
        geom_area_m2 = float(geom.area)
        warnings = list(validated.warnings)

        if raw_pixel_count == 0:
            warnings.append("Geometry does not intersect the land cover raster extent.")
            return LandCoverSummary(
                feature_id=feature_id,
                valid_geometry=True,
                total_area_m2=geom_area_m2,
                pixel_count=0,
                class_fractions=dict(zero_map),
                class_areas_m2=dict(zero_map),
                dominant_class=None,
                mean_confidence=0.0,
                provenance=self.provenance,
                warnings=warnings,
            )

        # Exclude nodata pixels (labels < 0 or >= num_classes) from valid fractions
        masked_labels_all = self.labels[mask]
        valid_px = (masked_labels_all >= 0) & (masked_labels_all < len(self.class_names))
        pixel_count = int(valid_px.sum())
        nodata_count = raw_pixel_count - pixel_count
        if nodata_count > 0:
            warnings.append(
                f"Excluded {nodata_count}/{raw_pixel_count} nodata pixels from land cover summary."
            )

        if pixel_count == 0:
            return LandCoverSummary(
                feature_id=feature_id,
                valid_geometry=True,
                total_area_m2=geom_area_m2,
                pixel_count=0,
                class_fractions=dict(zero_map),
                class_areas_m2=dict(zero_map),
                dominant_class=None,
                mean_confidence=0.0,
                provenance=self.provenance,
                warnings=warnings,
            )

        masked_labels = masked_labels_all[valid_px]
        masked_conf = self.confidence[mask][valid_px]
        finite_conf = masked_conf[np.isfinite(masked_conf)]
        px_area = pixel_area_from_transform(self.transform)
        raster_area_m2 = float(pixel_count) * px_area

        fractions: dict[str, float] = {}
        areas: dict[str, float] = {}
        for idx, name in enumerate(self.class_names):
            cnt = int((masked_labels == idx).sum())
            frac = float(cnt) / float(pixel_count)
            fractions[name] = frac
            # Scale class areas to match the exact geometry area when non-zero
            areas[name] = frac * (geom_area_m2 if geom_area_m2 > 0 else raster_area_m2)

        dominant_class = max(
            self.class_names,
            key=lambda n: (fractions[n], -self.class_to_index[n]),
        )

        return LandCoverSummary(
            feature_id=feature_id,
            valid_geometry=True,
            total_area_m2=geom_area_m2 if geom_area_m2 > 0 else raster_area_m2,
            pixel_count=pixel_count,
            class_fractions=fractions,
            class_areas_m2=areas,
            dominant_class=dominant_class,
            mean_confidence=float(np.mean(finite_conf)) if finite_conf.size > 0 else 0.0,
            provenance=self.provenance,
            warnings=warnings,
        )

    def summarize_geometries(
        self,
        geometries: Sequence[Any],
        ids: Sequence[str] | None = None,
        all_touched: bool = True,
        geom_crs: Any = None,
    ) -> list[LandCoverSummary]:
        """Summarize land cover over a sequence of candidate parcels or buffers."""
        results = []
        for idx, geom in enumerate(geometries):
            fid = ids[idx] if ids is not None and idx < len(ids) else f"feature_{idx}"
            results.append(
                self.summarize_geometry(geom, feature_id=fid, all_touched=all_touched, geom_crs=geom_crs)
            )
        return results

    def to_geojson(self, min_area_m2: float = 0.0, to_wgs84: bool = False) -> dict[str, Any]:
        """Vectorize the land cover raster into a GeoJSON FeatureCollection."""
        features = []
        label_int32 = self.labels.astype(np.int32)
        valid_mask = (label_int32 >= 0) & (label_int32 < len(self.class_names))
        for geom_dict, val in rasterio_shapes(label_int32, mask=valid_mask, transform=self.transform):
            class_idx = int(val)
            if not (0 <= class_idx < len(self.class_names)):
                continue
            geom = shapely_shape(geom_dict)
            if geom.is_empty or geom.area < min_area_m2:
                continue
            mask = rasterize_geometry_mask(geom, self.shape, self.transform, all_touched=False)
            mean_conf = float(self.confidence[mask].mean()) if mask.any() else float(self.confidence.mean())
            props = canonicalize(
                {
                    "class_id": class_idx,
                    "class_name": self.class_names[class_idx],
                    "area_m2": float(geom.area),
                    "mean_confidence": mean_conf,
                    "prediction_source": self.provenance.prediction_source,
                    "is_fallback": self.provenance.is_fallback,
                    "scheme": self.scheme,
                }
            )
            features.append((geom, props))

        # Sort deterministically by class_id then descending area
        features.sort(key=lambda item: (item[1]["class_id"], -item[1]["area_m2"]))
        crs_str = str(self.crs) if self.crs is not None else None
        fc = build_geojson_feature_collection(features, crs_name=crs_str, to_wgs84=to_wgs84)
        fc["metadata"] = {"provenance": self.provenance.to_dict()}
        return fc

    @classmethod
    def from_classified_raster(
        cls,
        raster_source: str | Path | np.ndarray,
        *,
        scheme: str = FOUR_CLASS_SCHEME,
        class_id_mapping: dict[int, str] | None = None,
        nodata_value: int | float | None = None,
        include_uncertain: bool = False,
        transform: Affine | None = None,
        crs: Any = None,
        provenance: ProvenanceMetadata | None = None,
    ) -> "LandCoverMap":
        """Ingest a pre-classified land cover GeoTIFF or 2D integer array directly.

        Supports teammate ``ps4`` / ``4class`` and ``extended`` schemes, custom
        integer-to-class-name mappings (including ``"uncertain"`` / ``"type uncertain"``),
        and masks nodata / unmapped pixels as ``-1``.
        """
        normalized = normalize_scheme_name(scheme)
        base_names = list(get_class_names(normalized))
        scene_name: str | None = None
        detected_nodata = nodata_value

        if isinstance(raster_source, np.ndarray):
            raw = np.asarray(raster_source)
            if raw.ndim == 3:
                raw = raw[0]
            if raw.ndim != 2:
                raise ValueError(f"Expected 2D classified array, got shape {raw.shape}.")
            used_transform = transform if transform is not None else default_transform(raw.shape[0], raw.shape[1])
            used_crs = crs if crs is not None else "EPSG:32633"
        else:
            path = Path(raster_source)
            if not path.exists():
                raise FileNotFoundError(f"Classified raster not found: {path}")
            scene_name = path.name
            with rasterio.open(path) as src:
                raw = src.read(1)
                used_transform = transform if transform is not None else src.transform
                used_crs = crs if crs is not None else src.crs
                if detected_nodata is None:
                    detected_nodata = src.nodata

        # Determine if uncertain class is needed
        norm_mapping: dict[int, str] | None = None
        if class_id_mapping is not None:
            norm_mapping = {int(k): normalize_class_label(v) for k, v in class_id_mapping.items()}
            if UNCERTAIN_CLASS_NAME in norm_mapping.values():
                include_uncertain = True

        class_names = tuple(base_names + ([UNCERTAIN_CLASS_NAME] if include_uncertain and UNCERTAIN_CLASS_NAME not in base_names else []))
        name_to_idx = {name: i for i, name in enumerate(class_names)}

        h, w = raw.shape
        labels = np.full((h, w), -1, dtype=np.int32)
        raw_f = raw.astype(np.float64)
        finite_mask = np.isfinite(raw_f)
        valid_raw = finite_mask.copy()
        if detected_nodata is not None and math.isfinite(float(detected_nodata)):
            valid_raw &= (raw_f != float(detected_nodata))

        raw_int = np.where(valid_raw, raw_f, -9999.0).astype(np.int64)
        if norm_mapping is not None:
            for src_id, target_name in norm_mapping.items():
                if target_name in name_to_idx:
                    labels[valid_raw & (raw_int == src_id)] = name_to_idx[target_name]
        else:
            for idx in range(len(class_names)):
                labels[valid_raw & (raw_int == idx)] = idx

        probs = np.zeros((len(class_names), h, w), dtype=np.float32)
        conf = np.zeros((h, w), dtype=np.float32)
        for idx in range(len(class_names)):
            m = labels == idx
            probs[idx, m] = 1.0
            conf[m] = 0.5 if class_names[idx] == UNCERTAIN_CLASS_NAME else 1.0

        used_prov = provenance or ProvenanceMetadata(
            prediction_source="preclassified_input",
            is_fallback=False,
            scheme=normalized,
            input_scene=scene_name,
            notes=["Loaded from pre-classified land cover raster."],
        )

        return cls(
            labels=labels,
            probabilities=probs,
            confidence=conf,
            class_names=class_names,
            scheme=normalized,
            transform=used_transform,
            crs=used_crs,
            provenance=used_prov,
        )

    @classmethod
    def from_geojson(
        cls,
        geojson_source: dict[str, Any] | Sequence[dict[str, Any]] | str | Path,
        *,
        out_shape: tuple[int, int] | None = None,
        transform: Affine | None = None,
        crs: Any = "EPSG:32633",
        pixel_size_m: float = 10.0,
        scheme: str = FOUR_CLASS_SCHEME,
        class_property: str = "class_name",
        class_id_mapping: dict[int, str] | None = None,
        provenance: ProvenanceMetadata | None = None,
    ) -> "LandCoverMap":
        """Rasterize pre-classified GeoJSON polygon features into a ``LandCoverMap``."""
        scene_name: str | None = None
        if isinstance(geojson_source, (str, Path)):
            path = Path(geojson_source)
            scene_name = path.name
            with path.open("r", encoding="utf-8") as f:
                raw_data = json.load(f)
        else:
            raw_data = geojson_source

        if isinstance(raw_data, dict) and raw_data.get("type") == "FeatureCollection":
            features = list(raw_data.get("features", []))
        elif isinstance(raw_data, list):
            features = list(raw_data)
        else:
            raise ValueError("Expected a GeoJSON FeatureCollection or list of Features.")

        normalized = normalize_scheme_name(scheme)
        base_names = list(get_class_names(normalized))
        norm_id_map = (
            {int(k): normalize_class_label(v) for k, v in class_id_mapping.items()}
            if class_id_mapping is not None
            else None
        )

        parsed_shapes: list[tuple[Any, str]] = []
        has_uncertain = False
        minx = miny = float("inf")
        maxx = maxy = float("-inf")

        for feat in features:
            props = feat.get("properties") or {}
            raw_cls = props.get(class_property)
            if raw_cls is None:
                raw_cls = props.get("class_id")
            if raw_cls is None:
                continue
            if isinstance(raw_cls, (int, np.integer)):
                cls_name = (
                    norm_id_map.get(int(raw_cls))
                    if norm_id_map is not None
                    else (base_names[int(raw_cls)] if 0 <= int(raw_cls) < len(base_names) else None)
                )
            else:
                cls_name = normalize_class_label(str(raw_cls))
            if not cls_name:
                continue
            if cls_name == UNCERTAIN_CLASS_NAME:
                has_uncertain = True

            val = validate_and_repair_geometry(feat, expected_types=("Polygon", "MultiPolygon"), allow_repair=True)
            if not val.is_valid or val.geometry is None:
                continue
            b = val.geometry.bounds
            minx, miny = min(minx, b[0]), min(miny, b[1])
            maxx, maxy = max(maxx, b[2]), max(maxy, b[3])
            parsed_shapes.append((val.geometry, cls_name))

        class_names = tuple(base_names + ([UNCERTAIN_CLASS_NAME] if has_uncertain and UNCERTAIN_CLASS_NAME not in base_names else []))
        name_to_idx = {name: i for i, name in enumerate(class_names)}

        if transform is None or out_shape is None:
            if not parsed_shapes:
                out_shape = out_shape or (10, 10)
                transform = transform or default_transform(out_shape[0], out_shape[1], pixel_size_m=pixel_size_m)
            else:
                w = max(1, int(math.ceil((maxx - minx) / pixel_size_m)))
                h = max(1, int(math.ceil((maxy - miny) / pixel_size_m)))
                out_shape = out_shape or (h, w)
                transform = transform or from_origin(minx, maxy, pixel_size_m, pixel_size_m)

        burn_pairs = [
            (shapely_mapping(g), name_to_idx[c_name])
            for g, c_name in parsed_shapes
            if c_name in name_to_idx
        ]
        if burn_pairs:
            labels = rasterio_rasterize(
                burn_pairs,
                out_shape=out_shape,
                transform=transform,
                fill=-1,
                dtype=np.int32,
                all_touched=True,
            )
        else:
            labels = np.full(out_shape, -1, dtype=np.int32)

        probs = np.zeros((len(class_names), out_shape[0], out_shape[1]), dtype=np.float32)
        conf = np.zeros(out_shape, dtype=np.float32)
        for idx in range(len(class_names)):
            m = labels == idx
            probs[idx, m] = 1.0
            conf[m] = 0.5 if class_names[idx] == UNCERTAIN_CLASS_NAME else 1.0

        used_prov = provenance or ProvenanceMetadata(
            prediction_source="preclassified_input",
            is_fallback=False,
            scheme=normalized,
            input_scene=scene_name,
            notes=["Rasterized from pre-classified GeoJSON polygons."],
        )

        return cls(
            labels=labels,
            probabilities=probs,
            confidence=conf,
            class_names=class_names,
            scheme=normalized,
            transform=transform,
            crs=crs,
            provenance=used_prov,
        )

    def save_raster(self, path: str | Path, include_probabilities: bool = False) -> Path:
        """Save land cover class labels (and optionally probabilities) as a GeoTIFF."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = self.shape

        if include_probabilities:
            n_bands = 1 + len(self.class_names)
            with rasterio.open(
                out_path,
                "w",
                driver="GTiff",
                height=h,
                width=w,
                count=n_bands,
                dtype="float32",
                crs=self.crs,
                transform=self.transform,
            ) as dst:
                dst.write(self.labels.astype(np.float32), 1)
                dst.set_band_description(1, "land_cover_class_id")
                for idx, name in enumerate(self.class_names, start=2):
                    dst.write(self.probabilities[idx - 2].astype(np.float32), idx)
                    dst.set_band_description(idx, f"prob_{name}")
                dst.update_tags(
                    scheme=self.scheme,
                    prediction_source=self.provenance.prediction_source,
                    is_fallback=str(self.provenance.is_fallback),
                )
        else:
            with rasterio.open(
                out_path,
                "w",
                driver="GTiff",
                height=h,
                width=w,
                count=1,
                dtype="uint8",
                crs=self.crs,
                transform=self.transform,
            ) as dst:
                dst.write(self.labels.astype(np.uint8), 1)
                dst.set_band_description(1, "land_cover_class_id")
                dst.update_tags(
                    scheme=self.scheme,
                    prediction_source=self.provenance.prediction_source,
                    is_fallback=str(self.provenance.is_fallback),
                )
        return out_path


# ---------------------------------------------------------------------------
# Trainable / loadable classifier head
# ---------------------------------------------------------------------------

class LandCoverClassifierHead:
    """Trainable/loadable classifier head over TerraMind embeddings.

    Supports three backends:
    - ``"sklearn"``: standardized ``LogisticRegression`` (if scikit-learn is installed)
    - ``"torch"``: linear / 2-layer MLP head in PyTorch (if torch is installed)
    - ``"numpy"``: pure-NumPy L2-regularized multinomial logistic regression
      (always available, zero extra dependencies, fully deterministic)
    """

    def __init__(
        self,
        scheme: str = FOUR_CLASS_SCHEME,
        backend: str = "auto",
        embedding_dim: int = 768,
        random_state: int = 42,
    ) -> None:
        self.scheme = normalize_scheme_name(scheme)
        self.class_names = get_class_names(self.scheme)
        self.num_classes = len(self.class_names)
        self.embedding_dim = int(embedding_dim)
        self.random_state = int(random_state)
        self.backend = self._resolve_backend(backend)
        self.is_fitted = False
        self._model: Any = None
        # For numpy backend
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._weights: np.ndarray | None = None
        self._bias: np.ndarray | None = None

    @staticmethod
    def _resolve_backend(backend: str) -> str:
        name = str(backend).strip().lower()
        if name == "auto":
            try:
                import sklearn  # noqa: F401
                return "sklearn"
            except ImportError:
                return "numpy"
        if name not in ("sklearn", "torch", "numpy"):
            raise ValueError(f"Unsupported backend {backend!r}. Use 'auto', 'sklearn', 'torch', or 'numpy'.")
        return name

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 120,
        lr: float = 0.05,
        l2_reg: float = 1e-3,
    ) -> "LandCoverClassifierHead":
        """Fit the classifier head on embedding vectors ``X`` of shape ``(N, D)``."""
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D feature matrix (N, D), got shape {X_arr.shape}.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(f"Labels y must have shape ({X_arr.shape[0]},), got {y_arr.shape}.")
        if X_arr.shape[0] < 2:
            raise ValueError("At least 2 training samples are required to fit the classifier head.")
        if int(y_arr.min()) < 0 or int(y_arr.max()) >= self.num_classes:
            raise ValueError(
                f"Label values must be in [0, {self.num_classes - 1}] for scheme {self.scheme!r}."
            )

        self.embedding_dim = int(X_arr.shape[1])

        if self.backend == "sklearn":
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            pipe = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    max_iter=500,
                    random_state=self.random_state,
                ),
            )
            pipe.fit(X_arr, y_arr)
            self._model = pipe
            self.is_fitted = True
            return self

        if self.backend == "torch":
            import torch
            import torch.nn as nn

            torch.manual_seed(self.random_state)
            mean = X_arr.mean(axis=0, keepdims=True)
            std = np.clip(X_arr.std(axis=0, keepdims=True), 1e-6, None)
            self._mean = mean.astype(np.float32)
            self._std = std.astype(np.float32)

            X_norm = torch.from_numpy((X_arr - self._mean) / self._std)
            y_t = torch.from_numpy(y_arr)

            net = nn.Linear(self.embedding_dim, self.num_classes)
            optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=l2_reg)
            criterion = nn.CrossEntropyLoss()

            net.train()
            for _ in range(int(epochs)):
                optimizer.zero_grad()
                logits = net(X_norm)
                loss = criterion(logits, y_t)
                loss.backward()
                optimizer.step()
            net.eval()
            self._model = net
            self.is_fitted = True
            return self

        # Pure-NumPy multinomial logistic regression
        mean = X_arr.mean(axis=0, keepdims=True)
        std = np.clip(X_arr.std(axis=0, keepdims=True), 1e-6, None)
        X_norm = ((X_arr - mean) / std).astype(np.float64)

        n_samples, dim = X_norm.shape
        W = np.zeros((dim, self.num_classes), dtype=np.float64)
        b = np.zeros((1, self.num_classes), dtype=np.float64)
        y_onehot = np.eye(self.num_classes, dtype=np.float64)[y_arr]

        for _ in range(int(epochs)):
            logits = X_norm @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)
            diff = (probs - y_onehot) / float(n_samples)
            grad_W = X_norm.T @ diff + l2_reg * W
            grad_b = diff.sum(axis=0, keepdims=True)
            W -= lr * grad_W
            b -= lr * grad_b

        self._mean = mean.astype(np.float32)
        self._std = std.astype(np.float32)
        self._weights = W.astype(np.float32)
        self._bias = b.astype(np.float32)
        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probabilities of shape ``(N, num_classes)``."""
        if not self.is_fitted:
            raise RuntimeError("LandCoverClassifierHead is not fitted yet.")
        X_arr = np.asarray(X, dtype=np.float32)
        if X_arr.ndim == 1:
            X_arr = X_arr[None, :]
        if X_arr.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, got {X_arr.shape[1]}."
            )

        if self.backend == "sklearn":
            raw_probs = self._model.predict_proba(X_arr)
            fitted_classes = self._model.classes_
            if len(fitted_classes) == self.num_classes:
                return raw_probs.astype(np.float32)
            # Align if training set only contained a subset of classes
            full = np.zeros((X_arr.shape[0], self.num_classes), dtype=np.float32)
            for col_i, cls_id in enumerate(fitted_classes):
                full[:, int(cls_id)] = raw_probs[:, col_i]
            return full

        if self.backend == "torch":
            import torch

            X_norm = torch.from_numpy((X_arr - self._mean) / self._std)
            with torch.inference_mode():
                logits = self._model(X_norm).detach().cpu().numpy()
            return _softmax(logits, axis=-1)

        X_norm = (X_arr - self._mean) / self._std
        logits = X_norm @ self._weights + self._bias
        return _softmax(logits, axis=-1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return integer class labels of shape ``(N,)``."""
        return np.argmax(self.predict_proba(X), axis=-1).astype(np.int32)

    def save(self, path: str | Path) -> Path:
        """Persist the fitted classifier head to disk."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save an unfitted LandCoverClassifierHead.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        metadata = {
            "scheme": self.scheme,
            "backend": self.backend,
            "embedding_dim": self.embedding_dim,
            "random_state": self.random_state,
            "class_names": list(self.class_names),
        }

        if self.backend == "numpy":
            np.savez(
                out_path,
                metadata_json=np.array(json.dumps(metadata)),
                mean=self._mean,
                std=self._std,
                weights=self._weights,
                bias=self._bias,
            )
            return out_path

        if self.backend == "torch":
            import torch

            torch.save(
                {
                    "metadata": metadata,
                    "mean": self._mean,
                    "std": self._std,
                    "state_dict": self._model.state_dict(),
                },
                out_path,
            )
            return out_path

        with out_path.open("wb") as f:
            pickle.dump({"metadata": metadata, "model": self._model}, f)
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "LandCoverClassifierHead":
        """Load a previously saved ``LandCoverClassifierHead``."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Classifier weights file not found: {in_path}")

        if in_path.suffix == ".npz":
            data = np.load(in_path, allow_pickle=False)
            meta = json.loads(str(data["metadata_json"]))
            head = cls(
                scheme=meta["scheme"],
                backend="numpy",
                embedding_dim=meta["embedding_dim"],
                random_state=meta.get("random_state", 42),
            )
            head._mean = data["mean"].astype(np.float32)
            head._std = data["std"].astype(np.float32)
            head._weights = data["weights"].astype(np.float32)
            head._bias = data["bias"].astype(np.float32)
            head.is_fitted = True
            return head

        if in_path.suffix in (".pt", ".pth"):
            import torch
            import torch.nn as nn

            payload = torch.load(in_path, map_location="cpu", weights_only=False)
            meta = payload["metadata"]
            head = cls(
                scheme=meta["scheme"],
                backend="torch",
                embedding_dim=meta["embedding_dim"],
                random_state=meta.get("random_state", 42),
            )
            head._mean = payload["mean"].astype(np.float32)
            head._std = payload["std"].astype(np.float32)
            net = nn.Linear(head.embedding_dim, head.num_classes)
            net.load_state_dict(payload["state_dict"])
            net.eval()
            head._model = net
            head.is_fitted = True
            return head

        with in_path.open("rb") as f:
            payload = pickle.load(f)
        meta = payload["metadata"]
        head = cls(
            scheme=meta["scheme"],
            backend=meta["backend"],
            embedding_dim=meta["embedding_dim"],
            random_state=meta.get("random_state", 42),
        )
        head._model = payload["model"]
        head.is_fitted = True
        return head


# ---------------------------------------------------------------------------
# Deterministic fallback classifiers
# ---------------------------------------------------------------------------

def _deterministic_embedding_prototypes(embedding_dim: int, num_classes: int) -> np.ndarray:
    """Create deterministic unit-norm class prototypes for embedding fallback."""
    rng = np.random.default_rng(seed=20260401 + 31 * num_classes + embedding_dim)
    protos = rng.standard_normal((num_classes, embedding_dim)).astype(np.float64)
    norms = np.clip(np.linalg.norm(protos, axis=1, keepdims=True), 1e-8, None)
    return (protos / norms).astype(np.float32)


def _fallback_classify_embeddings(
    flat_embeddings: np.ndarray,
    num_classes: int,
    temperature: float = 0.25,
) -> np.ndarray:
    """Deterministically project embeddings onto fixed class prototypes."""
    emb = np.asarray(flat_embeddings, dtype=np.float32)
    norms = np.clip(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8, None)
    emb_unit = emb / norms
    protos = _deterministic_embedding_prototypes(emb.shape[-1], num_classes)
    sims = (emb_unit @ protos.T) / max(float(temperature), 1e-4)
    return _softmax(sims, axis=-1)


def _fallback_classify_sentinel2_spectral(
    cube_12: np.ndarray,
    scheme: str,
) -> np.ndarray:
    """Deterministic spectral-index heuristic classifier on 12-band S2L2A reflectance.

    Computes NDWI, NDVI, NDBI, and brightness/SWIR scores to produce calibrated
    softmax probabilities for the 4-class or extended 6-class scheme.
    """
    blue = cube_12[_S2_12_IDX["blue"]].astype(np.float64)
    green = cube_12[_S2_12_IDX["green"]].astype(np.float64)
    red = cube_12[_S2_12_IDX["red"]].astype(np.float64)
    nir = cube_12[_S2_12_IDX["nir"]].astype(np.float64)
    swir1 = cube_12[_S2_12_IDX["swir1"]].astype(np.float64)
    swir2 = cube_12[_S2_12_IDX["swir2"]].astype(np.float64)

    eps = 1e-6
    ndwi = (green - nir) / np.clip(green + nir, eps, None)
    ndvi = (nir - red) / np.clip(nir + red, eps, None)
    ndbi = (swir1 - nir) / np.clip(swir1 + nir, eps, None)
    brightness = (blue + green + red) / 3.0

    # Heuristic logits tuned to standard Sentinel-2 L2A reflectance signatures:
    # Water: high NDWI (> 0.05), low NIR and low SWIR1
    logit_water = 5.5 * (ndwi - 0.05) - 3.0 * np.maximum(nir - 0.15, 0.0) - 2.5 * swir1

    # Urban / built-up: positive NDBI, low NDVI, moderate-to-high visible/SWIR2
    logit_urban = 4.5 * (ndbi + 0.05) - 3.5 * np.maximum(ndvi - 0.15, 0.0) + 1.5 * swir2 - 2.0 * np.maximum(ndwi, 0.0)

    # Forest: high NDVI (> 0.55) with relatively darker visible reflectance and low SWIR1
    logit_forest = 5.5 * (ndvi - 0.50) - 2.5 * np.maximum(brightness - 0.12, 0.0) - 2.0 * swir1

    # Agriculture / cropland: moderate-to-high NDVI (0.25..0.60), higher visible/SWIR than dense forest
    logit_agri = 4.5 * (1.0 - np.abs(ndvi - 0.40) / 0.35) + 1.2 * brightness - 2.5 * np.maximum(ndwi - 0.05, 0.0) - 1.5 * np.maximum(ndbi - 0.10, 0.0)

    normalized = normalize_scheme_name(scheme)
    if normalized == FOUR_CLASS_SCHEME:
        logits = np.stack([logit_water, logit_urban, logit_forest, logit_agri], axis=0)
    else:
        # Barren / bare soil: low NDVI (< 0.18), high brightness/SWIR1, low NDWI, lower NDBI-to-brightness ratio than dense urban
        bsi = ((swir1 + red) - (nir + blue)) / np.clip((swir1 + red) + (nir + blue), eps, None)
        logit_barren = 4.5 * (0.18 - ndvi) + 2.5 * bsi + 2.0 * brightness - 3.0 * np.maximum(ndwi, 0.0) - 1.0 * swir2

        # Plantation / tree crop: high-moderate NDVI (0.45..0.68) with brighter canopy/SWIR than closed natural forest
        logit_plantation = 4.8 * (1.0 - np.abs(ndvi - 0.56) / 0.25) + 1.5 * swir1 - 2.5 * np.maximum(ndwi, 0.0) - 1.5 * np.maximum(ndbi - 0.05, 0.0)

        logits = np.stack(
            [logit_water, logit_urban, logit_forest, logit_agri, logit_barren, logit_plantation],
            axis=0,
        )

    return _softmax(logits, axis=0)


# ---------------------------------------------------------------------------
# Main LandCoverMapper bridge
# ---------------------------------------------------------------------------

class LandCoverMapper:
    """Bridge TerraMind embeddings or Sentinel-2 rasters to land cover maps.

    When a fitted ``LandCoverClassifierHead`` (or valid ``weights_path``) is
    provided, predictions use the fitted head and record
    ``prediction_source="fitted_model"``, ``is_fallback=False``.

    When weights are absent or missing on disk, the mapper never crashes: it
    automatically switches to a deterministic fallback mode and explicitly flags
    ``is_fallback=True`` in the returned ``ProvenanceMetadata``.
    """

    def __init__(
        self,
        scheme: str = FOUR_CLASS_SCHEME,
        classifier: LandCoverClassifierHead | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        self.scheme = normalize_scheme_name(scheme)
        self.class_names = get_class_names(self.scheme)
        self.classifier: LandCoverClassifierHead | None = None
        self.weights_path: str | None = None
        self._init_notes: list[str] = []

        if classifier is not None:
            if not classifier.is_fitted:
                self._init_notes.append(
                    "Provided classifier head is not fitted; falling back to deterministic mode."
                )
            elif classifier.scheme != self.scheme:
                raise ValueError(
                    f"Classifier scheme {classifier.scheme!r} does not match mapper scheme {self.scheme!r}."
                )
            else:
                self.classifier = classifier
        elif weights_path is not None:
            wpath = Path(weights_path)
            if wpath.exists():
                loaded = LandCoverClassifierHead.load(wpath)
                if loaded.scheme != self.scheme:
                    raise ValueError(
                        f"Loaded weights scheme {loaded.scheme!r} does not match mapper scheme {self.scheme!r}."
                    )
                self.classifier = loaded
                self.weights_path = str(wpath)
            else:
                self._init_notes.append(
                    f"Classifier weights not found at {wpath}; using deterministic fallback."
                )

    @property
    def has_fitted_classifier(self) -> bool:
        return self.classifier is not None and self.classifier.is_fitted

    def classify_pooled_embeddings(self, pooled_features: np.ndarray) -> dict[str, Any]:
        """Classify scene-level pooled embeddings of shape ``(1, 768)``, ``(768,)``, or ``(N, 768)``."""
        arr = np.asarray(pooled_features, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected pooled embeddings of shape (N, D) or (D,), got {arr.shape}.")

        if self.has_fitted_classifier:
            probs = self.classifier.predict_proba(arr)
            provenance = ProvenanceMetadata(
                prediction_source="fitted_model",
                is_fallback=False,
                scheme=self.scheme,
                model_backend=self.classifier.backend,
                weights_path=self.weights_path,
                notes=list(self._init_notes),
            )
        else:
            probs = _fallback_classify_embeddings(arr, len(self.class_names))
            provenance = ProvenanceMetadata(
                prediction_source="embedding_prototype_fallback",
                is_fallback=True,
                scheme=self.scheme,
                model_backend=None,
                weights_path=None,
                notes=list(self._init_notes) + [
                    "No fitted classifier weights supplied; using deterministic fixed-prototype embedding projection."
                ],
            )

        labels = np.argmax(probs, axis=-1).astype(np.int32)
        confidences = np.max(probs, axis=-1).astype(np.float32)
        return {
            "labels": labels,
            "predicted_classes": [self.class_names[int(i)] for i in labels],
            "probabilities": probs,
            "confidence": confidences,
            "class_names": self.class_names,
            "provenance": provenance,
        }

    def classify_patch_embeddings(
        self,
        patch_embeddings: np.ndarray,
        output_shape: tuple[int, int] | None = None,
        transform: Affine | None = None,
        crs: Any = "EPSG:32633",
        pixel_size_m: float = 10.0,
    ) -> LandCoverMap:
        """Convert TerraMind patch embeddings ``(1, 196, 768)`` into a spatial ``LandCoverMap``."""
        arr = np.asarray(patch_embeddings, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]  # (N_patches, D)
        if arr.ndim == 2:
            n_patches, emb_dim = arr.shape
            grid_side = int(round(math.sqrt(n_patches)))
            if grid_side * grid_side != n_patches:
                raise ValueError(
                    f"Patch count {n_patches} is not a perfect square; supply a 3D (H_p, W_p, D) array instead."
                )
            hp, wp = grid_side, grid_side
            flat = arr
        elif arr.ndim == 3:
            hp, wp, emb_dim = arr.shape
            flat = arr.reshape(hp * wp, emb_dim)
        else:
            raise ValueError(
                f"Expected patch embeddings of shape (1, N, D), (N, D), or (H_p, W_p, D), got {arr.shape}."
            )

        if self.has_fitted_classifier:
            probs_flat = self.classifier.predict_proba(flat)
            provenance = ProvenanceMetadata(
                prediction_source="fitted_model",
                is_fallback=False,
                scheme=self.scheme,
                model_backend=self.classifier.backend,
                weights_path=self.weights_path,
                notes=list(self._init_notes),
            )
        else:
            probs_flat = _fallback_classify_embeddings(flat, len(self.class_names))
            provenance = ProvenanceMetadata(
                prediction_source="embedding_prototype_fallback",
                is_fallback=True,
                scheme=self.scheme,
                model_backend=None,
                weights_path=None,
                notes=list(self._init_notes) + [
                    "No fitted classifier weights supplied; using deterministic fixed-prototype embedding projection."
                ],
            )

        probs_grid = probs_flat.reshape(hp, wp, len(self.class_names)).transpose(2, 0, 1)  # (C, hp, wp)
        target_shape = output_shape if output_shape is not None else (hp, wp)
        probs_out = _bilinear_resize_chw(probs_grid, target_shape)
        labels = np.argmax(probs_out, axis=0).astype(np.int32)
        confidence = np.max(probs_out, axis=0).astype(np.float32)

        used_transform = (
            transform
            if transform is not None
            else default_transform(target_shape[0], target_shape[1], pixel_size_m=pixel_size_m)
        )

        return LandCoverMap(
            labels=labels,
            probabilities=probs_out,
            confidence=confidence,
            class_names=self.class_names,
            scheme=self.scheme,
            transform=used_transform,
            crs=crs,
            provenance=provenance,
        )

    def classify_sentinel2_raster(
        self,
        raster_source: str | Path | np.ndarray,
        embeddings: np.ndarray | None = None,
        extract_fn: Callable[[Any], tuple[np.ndarray, np.ndarray]] | None = None,
        transform: Affine | None = None,
        crs: Any = None,
        drop_band_index: int | None = 10,
        backbone_model: str | None = None,
    ) -> LandCoverMap:
        """Produce a ``LandCoverMap`` from a Sentinel-2 GeoTIFF or array.

        Priority:
        1. If *embeddings* are provided (or extracted via *extract_fn*), classify
           the TerraMind patch embeddings (using the fitted classifier head when
           loaded, or the deterministic embedding fallback if no weights exist)
           and upsample to the raster grid.
        2. Otherwise, run the deterministic Sentinel-2 spectral-index heuristic
           fallback directly on the 12-band reflectance cube and flag
           ``is_fallback=True``.
        """
        cube_12, used_transform, used_crs = _read_s2_bands_12(
            raster_source,
            drop_band_index=drop_band_index,
            transform=transform,
            crs=crs,
        )
        h, w = int(cube_12.shape[1]), int(cube_12.shape[2])
        scene_name = Path(raster_source).name if isinstance(raster_source, (str, Path)) else None

        if embeddings is None and extract_fn is not None:
            embeddings, _ = extract_fn(raster_source)

        if embeddings is not None:
            lc_map = self.classify_patch_embeddings(
                embeddings,
                output_shape=(h, w),
                transform=used_transform,
                crs=used_crs,
            )
            lc_map.provenance.backbone_model = backbone_model
            lc_map.provenance.input_scene = scene_name
            return lc_map

        probs = _fallback_classify_sentinel2_spectral(cube_12, self.scheme)
        labels = np.argmax(probs, axis=0).astype(np.int32)
        confidence = np.max(probs, axis=0).astype(np.float32)

        notes = list(self._init_notes)
        if not self.has_fitted_classifier:
            notes.append(
                "No fitted classifier weights supplied; using deterministic Sentinel-2 spectral-index heuristic fallback."
            )
        else:
            notes.append(
                "Fitted classifier head available, but no embeddings or extract_fn were provided; used spectral heuristic fallback."
            )

        provenance = ProvenanceMetadata(
            prediction_source="heuristic_spectral_fallback",
            is_fallback=True,
            scheme=self.scheme,
            model_backend=None,
            weights_path=None,
            backbone_model=backbone_model,
            input_scene=scene_name,
            notes=notes,
        )

        return LandCoverMap(
            labels=labels,
            probabilities=probs,
            confidence=confidence,
            class_names=self.class_names,
            scheme=self.scheme,
            transform=used_transform,
            crs=used_crs,
            provenance=provenance,
        )
