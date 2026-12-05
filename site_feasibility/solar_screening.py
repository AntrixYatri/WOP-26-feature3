"""Sub-module C: Solar & Utility Site Screening.

Screens candidate land parcels for utility-scale solar or infrastructure siting:
1. Configurable hard exclusions: protected areas / reserve forests, water bodies
   or wetlands, dense built-up / settlements, and terrain slope above a
   configurable threshold (e.g. 5–10 degrees) derived from an optional DEM.
2. Configurable soft exclusions: prime irrigated cropland (cropland class plus
   multi-season greenness / NDVI when available) and plantations.
3. Explainable multi-factor scoring: solar irradiance (raster/attribute or
   flagged proxy), distance to road/substation, parcel size & contiguity, land
   cover compatibility, and slope/shading penalties.
4. Outputs ranked candidate parcels with ``pass`` / ``soft_flag`` / ``fail``
   status, human-readable reasons, GeoJSON FeatureCollection, summary, and
   deterministic reproducibility manifest.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .geometry_utils import (
    align_raster_to_grid,
    build_geojson_feature_collection,
    compute_slope_degrees,
    crs_equal,
    load_single_band_raster,
    rasterize_geometry_mask,
    reproject_geometry,
    validate_and_repair_geometry,
)
from .land_cover import LandCoverMap
from .schemas import build_reproducibility_manifest, canonicalize

DEFAULT_LANDCOVER_COMPATIBILITY: dict[str, float] = {
    "barren": 100.0,
    "agriculture": 55.0,
    "uncertain": 40.0,
    "plantation": 35.0,
    "forest": 20.0,
    "urban": 10.0,
    "water": 0.0,
}


@dataclass
class SolarScreeningConfig:
    """Configuration for Solar & Utility Site Screening."""

    # Hard exclusion thresholds
    max_protected_overlap_fraction: float = 0.0
    max_water_fraction: float = 0.05
    max_urban_fraction: float = 0.15
    max_slope_deg: float = 8.0
    min_parcel_area_ha: float = 0.25

    # Soft exclusion thresholds & penalties
    cropland_soft_threshold: float = 0.25
    prime_cropland_ndvi_threshold: float = 0.45
    cropland_soft_penalty: float = 12.0
    plantation_soft_threshold: float = 0.20
    plantation_soft_penalty: float = 8.0

    # Scoring parameters & weights (normalized internally to sum to 1.0)
    weight_irradiance: float = 0.25
    weight_infrastructure: float = 0.20
    weight_size_contiguity: float = 0.20
    weight_land_cover: float = 0.20
    weight_slope_shading: float = 0.15

    # Irradiance & infrastructure scaling
    default_ghi_kwh_m2_day: float = 5.0
    min_ghi_kwh_m2_day: float = 3.0
    max_ghi_kwh_m2_day: float = 6.5
    max_infra_distance_m: float = 10000.0
    target_parcel_area_ha: float = 5.0

    land_cover_compatibility: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_LANDCOVER_COMPATIBILITY)
    )

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(asdict(self))


@dataclass
class FactorScore:
    """Single explainable factor contributing to a parcel's suitability score."""

    name: str
    weight: float
    raw_value: Any
    score_0_100: float
    weighted_contribution: float
    is_proxy: bool
    explanation: str

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(asdict(self))


@dataclass
class SolarParcelAssessment:
    """Screening decision, reasons, and explainable score for one candidate parcel."""

    parcel_id: str
    rank: int
    status: str  # "pass" | "soft_flag" | "fail"
    valid_geometry: bool
    area_ha: float
    contiguity_score: float
    pixel_count: int
    class_fractions: dict[str, float]
    mean_slope_deg: float | None
    max_slope_deg: float | None
    mean_ndvi: float | None
    protected_overlap_fraction: float
    distance_to_road_m: float | None
    distance_to_substation_m: float | None
    ghi_kwh_m2_day: float
    base_score: float
    soft_exclusion_penalty: float
    final_score: float
    hard_exclusion_reasons: list[str]
    soft_exclusion_reasons: list[str]
    score_breakdown: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(asdict(self))


@dataclass
class SolarScreeningReport:
    """Ranked solar & utility site screening report with GeoJSON & manifest."""

    parcels: list[SolarParcelAssessment]
    summary: dict[str, Any]
    layer_availability: dict[str, bool]
    land_cover_provenance: dict[str, Any]
    manifest: dict[str, Any]
    _parcel_geometries: dict[str, BaseGeometry | None] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "parcels": [p.to_dict() for p in self.parcels],
                "summary": self.summary,
                "layer_availability": self.layer_availability,
                "land_cover_provenance": self.land_cover_provenance,
                "manifest": self.manifest,
            }
        )

    def to_geojson(self, crs_name: str | None = None, to_wgs84: bool = False) -> dict[str, Any]:
        features = []
        for p in self.parcels:
            geom = self._parcel_geometries.get(p.parcel_id)
            features.append((geom, p.to_dict()))
        fc = build_geojson_feature_collection(features, crs_name=crs_name, to_wgs84=to_wgs84)
        fc["metadata"] = {
            "layer_availability": self.layer_availability,
            "manifest_hash": self.manifest.get("manifest_hash"),
        }
        return fc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_parcel_item(item: Any, index: int) -> tuple[str, Any, dict[str, Any]]:
    """Normalize parcel input into ``(parcel_id, raw_geometry, attributes)``."""
    if isinstance(item, dict):
        if item.get("type") == "Feature":
            props = dict(item.get("properties") or {})
            pid = str(props.get("parcel_id") or props.get("id") or f"parcel_{index}")
            return pid, item, props
        pid = str(item.get("parcel_id") or item.get("id") or f"parcel_{index}")
        attrs = {k: v for k, v in item.items() if k != "geometry"}
        if "geometry" in item:
            return pid, item["geometry"], attrs
    if isinstance(item, tuple) and len(item) == 2:
        return str(item[0]), item[1], {}
    return f"parcel_{index}", item, {}


def _build_union(
    geoms: Sequence[Any] | None,
    expected_types: tuple[str, ...] | None = None,
    src_crs: Any = None,
    dst_crs: Any = None,
) -> BaseGeometry | None:
    if not geoms:
        return None
    valid_list: list[BaseGeometry] = []
    for g in geoms:
        res = validate_and_repair_geometry(g, expected_types=expected_types, allow_repair=True)
        if res.is_valid and res.geometry is not None and not res.geometry.is_empty:
            geom = res.geometry
            if src_crs is not None and dst_crs is not None and not crs_equal(src_crs, dst_crs):
                geom = reproject_geometry(geom, src_crs, dst_crs)
            valid_list.append(geom)
    if not valid_list:
        return None
    return unary_union(valid_list)


def _compute_contiguity(geom: BaseGeometry) -> float:
    """Compute compactness & contiguity score in ``[0, 1]`` for a polygon."""
    if geom.is_empty or geom.area <= 0.0 or geom.length <= 0.0:
        return 0.0
    if isinstance(geom, MultiPolygon):
        parts = [p for p in geom.geoms if p.area > 0.0]
        if not parts:
            return 0.0
        largest = max(parts, key=lambda p: p.area)
        largest_frac = largest.area / geom.area
        pp = (4.0 * math.pi * largest.area) / max(largest.length ** 2, 1e-9)
    else:
        largest_frac = 1.0
        pp = (4.0 * math.pi * geom.area) / max(geom.length ** 2, 1e-9)
    # Normalize Polsby-Popper relative to a square (~0.7854)
    compactness = min(1.0, pp / 0.785398)
    return float(max(0.0, min(1.0, 0.55 * largest_frac + 0.45 * compactness)))


def _load_optional_grid(
    source: str | Path | np.ndarray | None,
    land_cover_map: LandCoverMap,
) -> np.ndarray | None:
    if source is None:
        return None
    arr, src_transform, src_crs = load_single_band_raster(source)
    return align_raster_to_grid(
        arr,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_shape=land_cover_map.shape,
        dst_transform=land_cover_map.transform,
        dst_crs=land_cover_map.crs,
    )


def _load_ndvi_grid(
    ndvi_raster: str | Path | np.ndarray | None,
    multi_season_ndvi_rasters: Sequence[str | Path | np.ndarray] | None,
    land_cover_map: LandCoverMap,
) -> tuple[np.ndarray | None, bool]:
    """Return ``(ndvi_2d, is_multi_season)`` aligned to *land_cover_map*."""
    if multi_season_ndvi_rasters:
        grids = []
        for src in multi_season_ndvi_rasters:
            g = _load_optional_grid(src, land_cover_map)
            if g is not None:
                grids.append(g)
        if grids:
            stacked = np.stack(grids, axis=0)
            valid_any = np.any(np.isfinite(stacked), axis=0)
            combined = np.full(land_cover_map.shape, np.nan, dtype=np.float32)
            if valid_any.any():
                # Avoid RuntimeWarning on all-NaN pixels
                safe_stack = stacked[:, valid_any]
                mean_v = np.nanmean(safe_stack, axis=0)
                peak_v = np.nanmax(safe_stack, axis=0)
                combined[valid_any] = (0.60 * mean_v + 0.40 * peak_v).astype(np.float32)
            return combined, len(grids) >= 2
    if ndvi_raster is not None:
        return _load_optional_grid(ndvi_raster, land_cover_map), False
    return None, False


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def screen_solar_sites(
    land_cover_map: LandCoverMap,
    parcels: Sequence[Any],
    dem_raster: str | Path | np.ndarray | None = None,
    protected_areas: Sequence[Any] | None = None,
    water_bodies: Sequence[Any] | None = None,
    ndvi_raster: str | Path | np.ndarray | None = None,
    multi_season_ndvi_rasters: Sequence[str | Path | np.ndarray] | None = None,
    irradiance_raster: str | Path | np.ndarray | None = None,
    roads: Sequence[Any] | None = None,
    substations: Sequence[Any] | None = None,
    config: SolarScreeningConfig | None = None,
    input_crs: Any = None,
) -> SolarScreeningReport:
    """Screen and rank candidate parcels for utility-scale solar siting."""
    cfg = config or SolarScreeningConfig()
    shape = land_cover_map.shape

    # Optional DEM -> align to projected land cover grid first, then compute slope in degrees
    slope_grid: np.ndarray | None = None
    if dem_raster is not None:
        dem_arr, dem_transform, dem_crs = load_single_band_raster(
            dem_raster, transform=land_cover_map.transform, crs=land_cover_map.crs
        )
        dem_aligned = align_raster_to_grid(
            dem_arr,
            src_transform=dem_transform,
            src_crs=dem_crs,
            dst_shape=shape,
            dst_transform=land_cover_map.transform,
            dst_crs=land_cover_map.crs,
        )
        slope_grid = compute_slope_degrees(dem_aligned, transform=land_cover_map.transform)

    ndvi_grid, is_multi_season_ndvi = _load_ndvi_grid(
        ndvi_raster, multi_season_ndvi_rasters, land_cover_map
    )
    irradiance_grid = _load_optional_grid(irradiance_raster, land_cover_map)

    protected_union = _build_union(
        protected_areas, expected_types=("Polygon", "MultiPolygon"), src_crs=input_crs, dst_crs=land_cover_map.crs
    )
    water_union = _build_union(
        water_bodies, expected_types=("Polygon", "MultiPolygon"), src_crs=input_crs, dst_crs=land_cover_map.crs
    )
    roads_union = _build_union(
        roads,
        expected_types=("LineString", "MultiLineString", "Point", "Polygon", "MultiPolygon"),
        src_crs=input_crs,
        dst_crs=land_cover_map.crs,
    )
    substations_union = _build_union(
        substations,
        expected_types=("Point", "MultiPoint", "Polygon", "MultiPolygon"),
        src_crs=input_crs,
        dst_crs=land_cover_map.crs,
    )

    layer_availability = {
        "dem": slope_grid is not None,
        "protected_areas": protected_union is not None,
        "water_bodies": water_union is not None,
        "ndvi": ndvi_grid is not None,
        "multi_season_ndvi": is_multi_season_ndvi,
        "irradiance": irradiance_grid is not None,
        "roads": roads_union is not None,
        "substations": substations_union is not None,
    }

    # Normalize scoring weights
    raw_weights = {
        "solar_irradiance": max(0.0, float(cfg.weight_irradiance)),
        "infrastructure_proximity": max(0.0, float(cfg.weight_infrastructure)),
        "parcel_size_contiguity": max(0.0, float(cfg.weight_size_contiguity)),
        "land_cover_compatibility": max(0.0, float(cfg.weight_land_cover)),
        "slope_shading": max(0.0, float(cfg.weight_slope_shading)),
    }
    w_sum = sum(raw_weights.values())
    if w_sum <= 0.0:
        raise ValueError("At least one scoring factor weight must be positive.")
    weights = {k: v / w_sum for k, v in raw_weights.items()}

    assessments: list[SolarParcelAssessment] = []
    parcel_geoms: dict[str, BaseGeometry | None] = {}

    for idx, item in enumerate(parcels):
        parcel_id, raw_geom, attrs = _parse_parcel_item(item, idx)
        validated = validate_and_repair_geometry(
            raw_geom,
            expected_types=("Polygon", "MultiPolygon"),
            allow_repair=True,
        )
        zero_fracs = {name: 0.0 for name in land_cover_map.class_names}

        if not validated.is_valid or validated.geometry is None:
            parcel_geoms[parcel_id] = None
            assessments.append(
                SolarParcelAssessment(
                    parcel_id=parcel_id,
                    rank=0,
                    status="fail",
                    valid_geometry=False,
                    area_ha=0.0,
                    contiguity_score=0.0,
                    pixel_count=0,
                    class_fractions=zero_fracs,
                    mean_slope_deg=None,
                    max_slope_deg=None,
                    mean_ndvi=None,
                    protected_overlap_fraction=0.0,
                    distance_to_road_m=None,
                    distance_to_substation_m=None,
                    ghi_kwh_m2_day=cfg.default_ghi_kwh_m2_day,
                    base_score=0.0,
                    soft_exclusion_penalty=0.0,
                    final_score=0.0,
                    hard_exclusion_reasons=[
                        "Invalid or degenerate parcel geometry: " + "; ".join(validated.warnings)
                    ],
                    soft_exclusion_reasons=[],
                    score_breakdown=[],
                    warnings=validated.warnings,
                )
            )
            continue

        geom = validated.geometry
        if input_crs is not None and land_cover_map.crs is not None and not crs_equal(input_crs, land_cover_map.crs):
            geom = reproject_geometry(geom, input_crs, land_cover_map.crs)
        parcel_geoms[parcel_id] = geom
        area_m2 = float(geom.area)
        area_ha = area_m2 / 10000.0
        contiguity = _compute_contiguity(geom)

        lc_summary = land_cover_map.summarize_geometry(geom, feature_id=parcel_id, all_touched=True)
        mask = rasterize_geometry_mask(geom, out_shape=shape, transform=land_cover_map.transform, all_touched=True)
        pixel_count = int(mask.sum())

        warnings = list(validated.warnings)
        for w_msg in lc_summary.warnings:
            if w_msg not in warnings:
                warnings.append(w_msg)
        if slope_grid is None:
            warnings.append("DEM not provided; terrain slope exclusion and slope score used neutral fallback.")

        hard_reasons: list[str] = []
        soft_reasons: list[str] = []
        soft_penalty = 0.0

        # ---- Hard Exclusions ----
        if pixel_count == 0:
            hard_reasons.append("Parcel does not intersect the land cover raster extent.")

        if area_ha < cfg.min_parcel_area_ha:
            hard_reasons.append(
                f"Parcel area ({area_ha:.2f} ha) is below minimum viable threshold ({cfg.min_parcel_area_ha:.2f} ha)."
            )

        protected_overlap_frac = 0.0
        if protected_union is not None and area_m2 > 0.0:
            inter_area = float(geom.intersection(protected_union).area)
            protected_overlap_frac = inter_area / area_m2
            if protected_overlap_frac > cfg.max_protected_overlap_fraction + 1e-9:
                hard_reasons.append(
                    f"Overlaps protected area / reserve forest ({protected_overlap_frac * 100.0:.1f}% > "
                    f"{cfg.max_protected_overlap_fraction * 100.0:.1f}% allowed)."
                )

        water_frac = lc_summary.class_fractions.get("water", 0.0)
        if water_frac > cfg.max_water_fraction:
            hard_reasons.append(
                f"Water / wetland land cover fraction ({water_frac * 100.0:.1f}%) exceeds "
                f"maximum allowed ({cfg.max_water_fraction * 100.0:.1f}%)."
            )
        if water_union is not None and area_m2 > 0.0:
            w_overlap = float(geom.intersection(water_union).area) / area_m2
            if w_overlap > cfg.max_water_fraction:
                hard_reasons.append(
                    f"Overlaps mapped water body / wetland boundary ({w_overlap * 100.0:.1f}%)."
                )

        urban_frac = lc_summary.class_fractions.get("urban", 0.0)
        if urban_frac > cfg.max_urban_fraction:
            hard_reasons.append(
                f"Dense built-up / settlement fraction ({urban_frac * 100.0:.1f}%) exceeds "
                f"maximum allowed ({cfg.max_urban_fraction * 100.0:.1f}%)."
            )

        mean_slope: float | None = None
        max_slope: float | None = None
        if slope_grid is not None and pixel_count > 0:
            slope_vals = slope_grid[mask]
            finite_slopes = slope_vals[np.isfinite(slope_vals)]
            if finite_slopes.size > 0:
                mean_slope = float(np.mean(finite_slopes))
                max_slope = float(np.max(finite_slopes))
                if mean_slope > cfg.max_slope_deg:
                    hard_reasons.append(
                        f"Mean terrain slope ({mean_slope:.2f} deg) exceeds threshold ({cfg.max_slope_deg:.2f} deg)."
                    )

        # ---- Soft Exclusions ----
        mean_ndvi: float | None = None
        if ndvi_grid is not None and pixel_count > 0:
            ndvi_vals = ndvi_grid[mask]
            finite_ndvi = ndvi_vals[np.isfinite(ndvi_vals)]
            if finite_ndvi.size > 0:
                mean_ndvi = float(np.mean(finite_ndvi))

        agri_frac = lc_summary.class_fractions.get("agriculture", 0.0)
        if agri_frac >= cfg.cropland_soft_threshold:
            if mean_ndvi is not None:
                if mean_ndvi >= cfg.prime_cropland_ndvi_threshold:
                    season_label = "multi-season NDVI" if is_multi_season_ndvi else "NDVI"
                    soft_reasons.append(
                        f"Prime irrigated cropland detected (agriculture={agri_frac * 100.0:.1f}%, "
                        f"{season_label}={mean_ndvi:.2f} >= {cfg.prime_cropland_ndvi_threshold:.2f})."
                    )
                    soft_penalty += cfg.cropland_soft_penalty
            else:
                soft_reasons.append(
                    f"Cropland fraction ({agri_frac * 100.0:.1f}%) exceeds soft threshold "
                    f"({cfg.cropland_soft_threshold * 100.0:.1f}%); multi-season NDVI not supplied "
                    "(conservative soft flag)."
                )
                soft_penalty += cfg.cropland_soft_penalty * 0.75

        plantation_frac = lc_summary.class_fractions.get("plantation", 0.0)
        if plantation_frac >= cfg.plantation_soft_threshold:
            soft_reasons.append(
                f"Plantation cover ({plantation_frac * 100.0:.1f}%) exceeds soft threshold "
                f"({cfg.plantation_soft_threshold * 100.0:.1f}%)."
            )
            soft_penalty += cfg.plantation_soft_penalty

        uncertain_frac = lc_summary.class_fractions.get("uncertain", 0.0)
        if uncertain_frac >= 0.20:
            soft_reasons.append(
                f"Uncertain land/tree cover ({uncertain_frac * 100.0:.1f}%) requires field or "
                "high-resolution verification before final siting."
            )
            soft_penalty += 6.0

        # ---- Explainable Multi-Factor Scoring ----
        factors: list[FactorScore] = []

        # 1. Solar irradiance
        ghi_val: float
        ghi_is_proxy = False
        if irradiance_grid is not None and pixel_count > 0:
            irr_vals = irradiance_grid[mask]
            finite_irr = irr_vals[np.isfinite(irr_vals)]
            if finite_irr.size > 0:
                ghi_val = float(np.mean(finite_irr))
                ghi_expl = f"Mean raster GHI {ghi_val:.2f} kWh/m2/day."
            else:
                ghi_val = float(cfg.default_ghi_kwh_m2_day)
                ghi_is_proxy = True
                ghi_expl = f"Irradiance raster had no finite pixels; used default proxy {ghi_val:.2f} kWh/m2/day."
        elif "ghi_kwh_m2_day" in attrs and attrs["ghi_kwh_m2_day"] is not None:
            ghi_val = float(attrs["ghi_kwh_m2_day"])
            ghi_expl = f"Parcel attribute GHI {ghi_val:.2f} kWh/m2/day."
        else:
            ghi_val = float(cfg.default_ghi_kwh_m2_day)
            ghi_is_proxy = True
            ghi_expl = f"Irradiance layer not provided; used regional proxy {ghi_val:.2f} kWh/m2/day."

        ghi_span = max(cfg.max_ghi_kwh_m2_day - cfg.min_ghi_kwh_m2_day, 1e-6)
        ghi_score = float(min(max((ghi_val - cfg.min_ghi_kwh_m2_day) / ghi_span * 100.0, 0.0), 100.0))
        factors.append(
            FactorScore(
                name="solar_irradiance",
                weight=weights["solar_irradiance"],
                raw_value=ghi_val,
                score_0_100=ghi_score,
                weighted_contribution=weights["solar_irradiance"] * ghi_score,
                is_proxy=ghi_is_proxy,
                explanation=ghi_expl,
            )
        )

        # 2. Infrastructure proximity (road / substation)
        dist_road = float(geom.distance(roads_union)) if roads_union is not None else None
        dist_sub = float(geom.distance(substations_union)) if substations_union is not None else None
        max_d = max(float(cfg.max_infra_distance_m), 1.0)
        infra_is_proxy = False
        if dist_road is not None and dist_sub is not None:
            s_road = max(0.0, 1.0 - dist_road / max_d) * 100.0
            s_sub = max(0.0, 1.0 - dist_sub / max_d) * 100.0
            infra_score = 0.40 * s_road + 0.60 * s_sub
            infra_expl = f"Road distance {dist_road:.0f} m, substation distance {dist_sub:.0f} m."
        elif dist_sub is not None:
            infra_score = max(0.0, 1.0 - dist_sub / max_d) * 100.0
            infra_expl = f"Substation distance {dist_sub:.0f} m (road layer not provided)."
        elif dist_road is not None:
            infra_score = max(0.0, 1.0 - dist_road / max_d) * 100.0
            infra_expl = f"Road distance {dist_road:.0f} m (substation layer not provided)."
        else:
            infra_score = 50.0
            infra_is_proxy = True
            infra_expl = "Road and substation layers not provided; assigned neutral proxy score (50/100)."

        factors.append(
            FactorScore(
                name="infrastructure_proximity",
                weight=weights["infrastructure_proximity"],
                raw_value={"road_m": dist_road, "substation_m": dist_sub},
                score_0_100=infra_score,
                weighted_contribution=weights["infrastructure_proximity"] * infra_score,
                is_proxy=infra_is_proxy,
                explanation=infra_expl,
            )
        )

        # 3. Parcel size & contiguity
        area_ratio = min(1.0, area_ha / max(float(cfg.target_parcel_area_ha), 0.1))
        size_contig_score = (0.65 * area_ratio + 0.35 * contiguity) * 100.0
        factors.append(
            FactorScore(
                name="parcel_size_contiguity",
                weight=weights["parcel_size_contiguity"],
                raw_value={"area_ha": area_ha, "contiguity": contiguity},
                score_0_100=size_contig_score,
                weighted_contribution=weights["parcel_size_contiguity"] * size_contig_score,
                is_proxy=False,
                explanation=(
                    f"Area {area_ha:.2f} ha (target {cfg.target_parcel_area_ha:.1f} ha), "
                    f"contiguity/compactness {contiguity:.2f}."
                ),
            )
        )

        # 4. Land cover compatibility
        lc_compat = 0.0
        for cls_name, frac in lc_summary.class_fractions.items():
            lc_compat += frac * float(cfg.land_cover_compatibility.get(cls_name, 50.0))
        lc_compat = float(min(max(lc_compat, 0.0), 100.0))
        factors.append(
            FactorScore(
                name="land_cover_compatibility",
                weight=weights["land_cover_compatibility"],
                raw_value=lc_summary.dominant_class,
                score_0_100=lc_compat,
                weighted_contribution=weights["land_cover_compatibility"] * lc_compat,
                is_proxy=False,
                explanation=(
                    f"Dominant class '{lc_summary.dominant_class}'; compatibility score {lc_compat:.1f}/100."
                ),
            )
        )

        # 5. Slope & vegetation shading penalty
        tree_shade_frac = (
            lc_summary.class_fractions.get("forest", 0.0)
            + 0.7 * lc_summary.class_fractions.get("plantation", 0.0)
        )
        shading_penalty = min(35.0, tree_shade_frac * 45.0)
        if mean_slope is not None:
            slope_base = max(0.0, 100.0 * (1.0 - mean_slope / max(cfg.max_slope_deg * 1.25, 1.0)))
            slope_score = max(0.0, slope_base - shading_penalty)
            slope_is_proxy = False
            slope_expl = (
                f"Mean slope {mean_slope:.2f} deg (threshold {cfg.max_slope_deg:.1f} deg); "
                f"tree shading penalty -{shading_penalty:.1f} pts."
            )
        else:
            slope_score = max(0.0, 65.0 - shading_penalty)
            slope_is_proxy = True
            slope_expl = (
                f"DEM not provided (neutral terrain proxy 65.0); "
                f"tree shading penalty -{shading_penalty:.1f} pts."
            )

        factors.append(
            FactorScore(
                name="slope_shading",
                weight=weights["slope_shading"],
                raw_value={"mean_slope_deg": mean_slope, "tree_shade_fraction": tree_shade_frac},
                score_0_100=slope_score,
                weighted_contribution=weights["slope_shading"] * slope_score,
                is_proxy=slope_is_proxy,
                explanation=slope_expl,
            )
        )

        base_score = float(sum(f.weighted_contribution for f in factors))
        if hard_reasons:
            status = "fail"
            final_score = 0.0
        elif soft_reasons:
            status = "soft_flag"
            final_score = float(max(0.0, min(100.0, base_score - soft_penalty)))
        else:
            status = "pass"
            final_score = float(max(0.0, min(100.0, base_score)))

        assessments.append(
            SolarParcelAssessment(
                parcel_id=parcel_id,
                rank=0,
                status=status,
                valid_geometry=True,
                area_ha=area_ha,
                contiguity_score=contiguity,
                pixel_count=pixel_count,
                class_fractions=lc_summary.class_fractions,
                mean_slope_deg=mean_slope,
                max_slope_deg=max_slope,
                mean_ndvi=mean_ndvi,
                protected_overlap_fraction=protected_overlap_frac,
                distance_to_road_m=dist_road,
                distance_to_substation_m=dist_sub,
                ghi_kwh_m2_day=ghi_val,
                base_score=base_score,
                soft_exclusion_penalty=soft_penalty,
                final_score=final_score,
                hard_exclusion_reasons=hard_reasons,
                soft_exclusion_reasons=soft_reasons,
                score_breakdown=[f.to_dict() for f in factors],
                warnings=warnings,
            )
        )

    # Rank deterministically: pass (0) < soft_flag (1) < fail (2), then descending final_score, then parcel_id
    status_order = {"pass": 0, "soft_flag": 1, "fail": 2}
    assessments.sort(
        key=lambda p: (
            status_order.get(p.status, 3),
            -p.final_score,
            -p.base_score,
            p.parcel_id,
        )
    )
    for rank, p in enumerate(assessments, start=1):
        p.rank = rank

    status_counts = {
        s: sum(1 for p in assessments if p.status == s)
        for s in ("pass", "soft_flag", "fail")
    }
    viable = [p for p in assessments if p.status in ("pass", "soft_flag")]
    summary = {
        "total_parcels": len(assessments),
        "status_counts": status_counts,
        "top_recommended_parcel": viable[0].parcel_id if viable else None,
        "top_score": viable[0].final_score if viable else 0.0,
        "mean_viable_score": float(np.mean([p.final_score for p in viable])) if viable else 0.0,
        "layer_availability": layer_availability,
    }

    manifest = build_reproducibility_manifest(
        module_name="solar_site_screening",
        config=cfg.to_dict(),
        inputs_summary={
            "num_parcels": len(parcels),
            "raster_shape": list(land_cover_map.shape),
            "land_cover_scheme": land_cover_map.scheme,
            "land_cover_provenance": land_cover_map.provenance.to_dict(),
            "layer_availability": layer_availability,
        },
        outputs_summary={
            "parcels": [p.to_dict() for p in assessments],
        },
    )

    return SolarScreeningReport(
        parcels=assessments,
        summary=canonicalize(summary),
        layer_availability=layer_availability,
        land_cover_provenance=land_cover_map.provenance.to_dict(),
        manifest=manifest,
        _parcel_geometries=parcel_geoms,
    )
