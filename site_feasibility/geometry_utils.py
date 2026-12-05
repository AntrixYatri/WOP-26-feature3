"""Geometry validation, raster-vector alignment, DEM slope, and GeoJSON helpers.

All spatial helpers operate on projected planar coordinates (meters, e.g. UTM)
by default so area, buffer width, and segment length computations are exact and
deterministic without requiring heavy external dependencies like GeoPandas.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import rasterio
import shapely
from pyproj import CRS, Transformer
from rasterio.features import geometry_mask
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry

try:
    from shapely.validation import make_valid as _shapely_make_valid
except ImportError:  # pragma: no cover - Shapely < 1.8
    _shapely_make_valid = None


# ---------------------------------------------------------------------------
# Geometry parsing & validation
# ---------------------------------------------------------------------------

@dataclass
class ValidatedGeometry:
    """Result of validating and optionally repairing an input geometry."""

    geometry: BaseGeometry | None
    is_valid: bool
    was_repaired: bool = False
    warnings: list[str] = field(default_factory=list)


def _has_non_finite_coords(geom: BaseGeometry) -> bool:
    """Return True if any coordinate in *geom* is NaN or Inf."""
    if geom.is_empty:
        return False
    bounds = geom.bounds
    if len(bounds) == 4 and any(not math.isfinite(v) for v in bounds):
        return True
    geom_type = geom.geom_type
    if geom_type == "Point":
        return not (math.isfinite(geom.x) and math.isfinite(geom.y))
    if geom_type in ("LineString", "LinearRing"):
        return any(
            not (math.isfinite(c[0]) and math.isfinite(c[1]))
            for c in geom.coords
        )
    if geom_type == "Polygon":
        if any(not (math.isfinite(c[0]) and math.isfinite(c[1])) for c in geom.exterior.coords):
            return True
        for ring in geom.interiors:
            if any(not (math.isfinite(c[0]) and math.isfinite(c[1])) for c in ring.coords):
                return True
        return False
    if hasattr(geom, "geoms"):
        return any(_has_non_finite_coords(sub) for sub in geom.geoms)
    return False


def parse_geometry(raw: Any) -> BaseGeometry:
    """Parse a Shapely geometry, GeoJSON geometry dict, or GeoJSON Feature."""
    if isinstance(raw, BaseGeometry):
        return raw
    if isinstance(raw, dict):
        if raw.get("type") == "Feature":
            geom_dict = raw.get("geometry")
            if geom_dict is None:
                raise ValueError("GeoJSON Feature has null 'geometry'.")
            return shape(geom_dict)
        if "type" in raw and "coordinates" in raw or raw.get("type") == "GeometryCollection":
            return shape(raw)
    raise TypeError(
        f"Expected a Shapely geometry or GeoJSON dict/Feature, got {type(raw)!r}."
    )


def validate_and_repair_geometry(
    raw: Any,
    expected_types: tuple[str, ...] | None = None,
    allow_repair: bool = True,
    min_area: float = 0.0,
    min_length: float = 0.0,
) -> ValidatedGeometry:
    """Validate and optionally repair a geometry, never crashing on degenerate input."""
    warnings: list[str] = []
    try:
        geom = parse_geometry(raw)
    except Exception as exc:
        return ValidatedGeometry(
            geometry=None,
            is_valid=False,
            warnings=[f"Failed to parse geometry: {exc}"],
        )

    if geom is None or geom.is_empty:
        return ValidatedGeometry(
            geometry=geom,
            is_valid=False,
            warnings=["Geometry is empty."],
        )

    if _has_non_finite_coords(geom):
        return ValidatedGeometry(
            geometry=None,
            is_valid=False,
            warnings=["Geometry contains non-finite (NaN/Inf) coordinates."],
        )

    was_repaired = False
    if not geom.is_valid:
        if not allow_repair:
            return ValidatedGeometry(
                geometry=geom,
                is_valid=False,
                warnings=["Geometry is topologically invalid and repair is disabled."],
            )
        repaired = None
        if _shapely_make_valid is not None:
            try:
                repaired = _shapely_make_valid(geom)
            except Exception:
                repaired = None
        if repaired is None or not repaired.is_valid:
            try:
                repaired = geom.buffer(0)
            except Exception:
                repaired = None

        if repaired is None or repaired.is_empty or not repaired.is_valid:
            return ValidatedGeometry(
                geometry=geom,
                is_valid=False,
                warnings=["Geometry is invalid and could not be repaired."],
            )
        warnings.append("Repaired topologically invalid geometry.")
        geom = repaired
        was_repaired = True

    # If make_valid produced a GeometryCollection, extract matching components
    if geom.geom_type == "GeometryCollection" and expected_types is not None:
        matching = [g for g in geom.geoms if g.geom_type in expected_types and not g.is_empty]
        if not matching:
            return ValidatedGeometry(
                geometry=geom,
                is_valid=False,
                was_repaired=was_repaired,
                warnings=warnings + [
                    f"Repaired geometry has no components matching {expected_types}."
                ],
            )
        if all(g.geom_type == "Polygon" for g in matching):
            geom = matching[0] if len(matching) == 1 else MultiPolygon(matching)
        elif all(g.geom_type == "LineString" for g in matching):
            geom = matching[0] if len(matching) == 1 else MultiLineString(matching)
        else:
            geom = matching[0]

    if expected_types is not None and geom.geom_type not in expected_types:
        return ValidatedGeometry(
            geometry=geom,
            is_valid=False,
            was_repaired=was_repaired,
            warnings=warnings + [
                f"Expected geometry type in {expected_types}, got {geom.geom_type!r}."
            ],
        )

    if min_area > 0.0 and geom.area < min_area:
        return ValidatedGeometry(
            geometry=geom,
            is_valid=False,
            was_repaired=was_repaired,
            warnings=warnings + [
                f"Geometry area ({geom.area:.4f}) is below minimum threshold ({min_area})."
            ],
        )

    if min_length > 0.0 and geom.length < min_length:
        return ValidatedGeometry(
            geometry=geom,
            is_valid=False,
            was_repaired=was_repaired,
            warnings=warnings + [
                f"Geometry length ({geom.length:.4f}) is below minimum threshold ({min_length})."
            ],
        )

    # Reject zero-area polygons and zero-length lines even when min_* == 0
    if geom.geom_type in ("Polygon", "MultiPolygon") and geom.area <= 0.0:
        return ValidatedGeometry(
            geometry=geom,
            is_valid=False,
            was_repaired=was_repaired,
            warnings=warnings + ["Polygon has zero area."],
        )
    if geom.geom_type in ("LineString", "MultiLineString") and geom.length <= 0.0:
        return ValidatedGeometry(
            geometry=geom,
            is_valid=False,
            was_repaired=was_repaired,
            warnings=warnings + ["LineString has zero length."],
        )

    return ValidatedGeometry(
        geometry=geom,
        is_valid=True,
        was_repaired=was_repaired,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Raster I/O & coordinate helpers
# ---------------------------------------------------------------------------

def pixel_size_from_transform(transform: Affine) -> tuple[float, float]:
    """Return ``(pixel_width, pixel_height)`` in CRS units (always positive)."""
    return abs(float(transform.a)), abs(float(transform.e))


def pixel_area_from_transform(transform: Affine) -> float:
    """Return single pixel area in squared CRS units."""
    pw, ph = pixel_size_from_transform(transform)
    return pw * ph


def default_transform(height: int, width: int, pixel_size_m: float = 10.0) -> Affine:
    """Create a standard top-left origin affine transform for synthetic grids."""
    return from_origin(0.0, float(height) * pixel_size_m, pixel_size_m, pixel_size_m)


def rasterize_geometry_mask(
    geom: BaseGeometry,
    out_shape: tuple[int, int],
    transform: Affine,
    all_touched: bool = True,
) -> np.ndarray:
    """Return a boolean 2D mask of pixels intersecting *geom* (True = inside)."""
    if geom is None or geom.is_empty:
        return np.zeros(out_shape, dtype=bool)
    mask = geometry_mask(
        [mapping(geom)],
        out_shape=out_shape,
        transform=transform,
        invert=True,
        all_touched=all_touched,
    )
    return np.asarray(mask, dtype=bool)


def sample_raster_at_point(
    array: np.ndarray,
    transform: Affine,
    x: float,
    y: float,
) -> tuple[int, int] | None:
    """Map world coordinate ``(x, y)`` to ``(row, col)`` inside *array*, or None."""
    inv = ~transform
    col_f, row_f = inv @ (x, y)
    row = int(math.floor(row_f))
    col = int(math.floor(col_f))
    height, width = array.shape[-2], array.shape[-1]
    if 0 <= row < height and 0 <= col < width:
        return row, col
    return None


def load_single_band_raster(
    raster_source: str | Path | np.ndarray,
    transform: Affine | None = None,
    crs: Any = None,
) -> tuple[np.ndarray, Affine | None, Any]:
    """Load a 2D single-band raster from a GeoTIFF path or NumPy array.

    Converts raster ``nodata`` values and any ``Inf`` / ``-Inf`` values to
    ``np.nan`` so downstream statistics and slopes are never corrupted.
    """
    if isinstance(raster_source, np.ndarray):
        arr = np.asarray(raster_source, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D raster array, got shape {arr.shape}.")
        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        return arr, transform, crs

    path = Path(raster_source)
    if not path.exists():
        raise FileNotFoundError(f"Raster file not found: {path}")
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
        nodata = src.nodata
        if nodata is not None and math.isfinite(float(nodata)):
            arr = np.where(arr == float(nodata), np.nan, arr)
        arr = np.where(np.isfinite(arr), arr, np.nan).astype(np.float32)
        return arr, src.transform, src.crs


def crs_equal(crs_a: Any, crs_b: Any) -> bool:
    """Return True if two CRS specifications are equivalent (or either is None)."""
    if crs_a is None or crs_b is None:
        return True
    try:
        return CRS.from_user_input(crs_a) == CRS.from_user_input(crs_b)
    except Exception:
        return str(crs_a) == str(crs_b)


def is_geographic_crs(crs: Any) -> bool:
    """Return True if *crs* uses geographic (degree) units such as EPSG:4326."""
    if crs is None:
        return False
    try:
        return bool(CRS.from_user_input(crs).is_geographic)
    except Exception:
        return str(crs).upper() in ("EPSG:4326", "WGS84")


def reproject_geometry(
    geom: BaseGeometry,
    src_crs: Any,
    dst_crs: Any,
) -> BaseGeometry:
    """Reproject a Shapely geometry from *src_crs* to *dst_crs* (no-op if equal)."""
    if geom is None or geom.is_empty or crs_equal(src_crs, dst_crs):
        return geom
    transformer = Transformer.from_crs(
        CRS.from_user_input(src_crs),
        CRS.from_user_input(dst_crs),
        always_xy=True,
    )

    def _transform_coords(coords: np.ndarray) -> np.ndarray:
        xs, ys = transformer.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([xs, ys])

    return shapely.transform(geom, _transform_coords)


def align_raster_to_grid(
    src_array: np.ndarray,
    src_transform: Affine | None,
    src_crs: Any,
    dst_shape: tuple[int, int],
    dst_transform: Affine,
    dst_crs: Any,
    resampling: Resampling = Resampling.bilinear,
    dst_nodata: float = float("nan"),
) -> np.ndarray:
    """Align a 2D raster array to ``(dst_shape, dst_transform, dst_crs)``.

    Uses ``rasterio.warp.reproject`` whenever CRS or affine transform differs
    (and both CRS/transforms are known); falls back to nearest-neighbor shape
    resampling for raw unreferenced NumPy arrays.
    """
    arr = np.asarray(src_array, dtype=np.float32)
    needs_warp = (
        src_transform is not None
        and src_crs is not None
        and dst_crs is not None
        and (not crs_equal(src_crs, dst_crs) or src_transform != dst_transform or arr.shape != dst_shape)
    )
    if needs_warp:
        dst = np.full(dst_shape, dst_nodata, dtype=np.float32)
        reproject(
            source=arr,
            destination=dst,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=dst_nodata,
            resampling=resampling,
        )
        return np.where(np.isfinite(dst), dst, np.nan).astype(np.float32)
    return resample_array_nearest(arr, dst_shape).astype(np.float32)


def resample_array_nearest(array: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Resample a 2D or 3D ``(C, H, W)`` array to *target_shape* using nearest neighbor."""
    th, tw = target_shape
    if array.ndim == 2:
        sh, sw = array.shape
        if (sh, sw) == (th, tw):
            return array
        row_idx = np.clip(np.floor(np.linspace(0, sh - 1e-6, th)).astype(int), 0, sh - 1)
        col_idx = np.clip(np.floor(np.linspace(0, sw - 1e-6, tw)).astype(int), 0, sw - 1)
        return array[np.ix_(row_idx, col_idx)]
    if array.ndim == 3:
        c, sh, sw = array.shape
        if (sh, sw) == (th, tw):
            return array
        row_idx = np.clip(np.floor(np.linspace(0, sh - 1e-6, th)).astype(int), 0, sh - 1)
        col_idx = np.clip(np.floor(np.linspace(0, sw - 1e-6, tw)).astype(int), 0, sw - 1)
        return array[:, row_idx[:, None], col_idx[None, :]]
    raise ValueError(f"Expected 2D or 3D array for resampling, got shape {array.shape}.")


# ---------------------------------------------------------------------------
# DEM slope & aspect
# ---------------------------------------------------------------------------

def compute_slope_degrees(
    dem: np.ndarray,
    transform: Affine | None = None,
    pixel_size_m: float | None = None,
) -> np.ndarray:
    """Compute terrain slope in degrees from a 2D elevation raster (meters).

    Uses centered finite differences (``np.gradient``) scaled by pixel spacing.
    Non-finite (``NaN`` / ``Inf``) cells are masked and propagated cleanly as
    ``NaN`` without corrupting neighboring valid cells when possible.
    """
    arr = np.asarray(dem, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"DEM must be a 2D array, got shape {arr.shape}.")
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        return np.zeros_like(arr, dtype=np.float32)

    if pixel_size_m is not None:
        dx = dy = float(pixel_size_m)
    elif transform is not None:
        dx, dy = pixel_size_from_transform(transform)
    else:
        dx = dy = 10.0

    if dx <= 0 or dy <= 0:
        raise ValueError(f"Pixel size must be positive, got dx={dx}, dy={dy}.")

    valid_mask = np.isfinite(arr)
    if not valid_mask.any():
        return np.full(arr.shape, np.nan, dtype=np.float32)

    # Fill non-finite cells temporarily with the median valid elevation so a
    # single nodata cell does not poison adjacent finite cells via np.gradient,
    # then restore NaN on the original nodata mask.
    work = arr.copy()
    if not valid_mask.all():
        work[~valid_mask] = float(np.median(arr[valid_mask]))

    dz_dy, dz_dx = np.gradient(work, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
    slope_deg[~valid_mask] = np.nan
    return slope_deg


# ---------------------------------------------------------------------------
# Line segmentation & GeoJSON export
# ---------------------------------------------------------------------------

def split_linestring_into_spans(
    line: LineString | MultiLineString,
    span_length_m: float,
) -> list[LineString]:
    """Split a LineString or MultiLineString into contiguous spans of up to *span_length_m*."""
    if span_length_m <= 0:
        raise ValueError(f"span_length_m must be positive, got {span_length_m}.")

    lines: list[LineString] = []
    if isinstance(line, MultiLineString):
        lines = [g for g in line.geoms if not g.is_empty and g.length > 0]
    elif isinstance(line, LineString):
        if not line.is_empty and line.length > 0:
            lines = [line]
    else:
        raise TypeError(f"Expected LineString or MultiLineString, got {type(line)!r}.")

    spans: list[LineString] = []
    for sub in lines:
        total_len = sub.length
        if total_len <= span_length_m:
            spans.append(sub)
            continue
        n_spans = int(math.ceil(total_len / span_length_m))
        for i in range(n_spans):
            start_d = i * span_length_m
            end_d = min((i + 1) * span_length_m, total_len)
            if end_d - start_d <= 1e-9:
                continue
            # Sample vertices along the sub-span preserving interior vertices
            n_samples = max(2, int(math.ceil((end_d - start_d) / max(span_length_m / 10.0, 1.0))) + 1)
            dists = np.linspace(start_d, end_d, n_samples)
            pts = [sub.interpolate(float(d)) for d in dists]
            spans.append(LineString([(p.x, p.y) for p in pts]))
    return spans


def build_geojson_feature_collection(
    features: Sequence[tuple[BaseGeometry | None, dict[str, Any]]],
    crs_name: str | None = None,
    to_wgs84: bool = False,
) -> dict[str, Any]:
    """Build a GeoJSON FeatureCollection dict from ``(geometry, properties)`` pairs.

    When *to_wgs84* is True and *crs_name* is provided (and not already EPSG:4326),
    geometries are reprojected to RFC-7946 compliant ``EPSG:4326`` coordinates.
    """
    fc_features = []
    effective_crs = crs_name
    for geom, props in features:
        out_geom = geom
        if to_wgs84 and out_geom is not None and not out_geom.is_empty and crs_name is not None:
            out_geom = reproject_geometry(out_geom, crs_name, "EPSG:4326")
            effective_crs = "EPSG:4326"
        geom_json = mapping(out_geom) if out_geom is not None and not out_geom.is_empty else None
        fc_features.append(
            {
                "type": "Feature",
                "geometry": geom_json,
                "properties": dict(props),
            }
        )
    result: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": fc_features,
    }
    if effective_crs is not None:
        result["crs"] = {"type": "name", "properties": {"name": str(effective_crs)}}
    return result


def save_geojson(feature_collection: dict[str, Any], path: str | Path) -> Path:
    """Write a GeoJSON dict to *path* with deterministic formatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(feature_collection, f, indent=2, sort_keys=True)
    return out_path
