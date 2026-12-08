"""Vectorization, MMU filtering, Douglas-Peucker simplification, and AOI scene synthesis.

Reuses ``LandCoverMap`` and ``LandCoverMapper`` from ``site_feasibility.land_cover``
and CRS/geometry utilities from ``site_feasibility.geometry_utils`` without
duplicating classification or projection math.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine, from_origin
from shapely.geometry import Polygon, shape as shapely_shape
from shapely.geometry.base import BaseGeometry

from site_feasibility.geometry_utils import (
    build_geojson_feature_collection,
    crs_equal,
    is_geographic_crs,
    rasterize_geometry_mask,
    reproject_geometry,
    validate_and_repair_geometry,
)
from site_feasibility.land_cover import LandCoverMap, LandCoverMapper
from site_feasibility.train_head import build_class_prototypes

from .schemas import (
    UNCERTAIN_CLASS_NAME,
    ClassificationConfig,
    ClassificationSummary,
    ClassifiedPolygonRecord,
     canonicalize,
    confidence_to_status_tier,
    normalize_classify_scheme,
)


def choose_utm_crs_for_lonlat(lon: float, lat: float) -> str:
    """Determine the WGS84 UTM EPSG code covering ``(lon, lat)``."""
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    epsg = (32600 if lat >= 0.0 else 32700) + zone
    return f"EPSG:{epsg}"


def resolve_planar_aoi(
    raw_aoi: Any,
    aoi_crs: str = "EPSG:4326",
    target_crs: str | None = None,
) -> tuple[BaseGeometry, str]:
    """Validate *raw_aoi* and reproject it into a metric planar UTM CRS."""
    val = validate_and_repair_geometry(
        raw_aoi,
        expected_types=("Polygon", "MultiPolygon"),
        allow_repair=True,
    )
    if not val.is_valid or val.geometry is None or val.geometry.is_empty:
        msg = "; ".join(val.warnings) or "Invalid AOI polygon geometry."
        raise ValueError(f"Invalid AOI geometry: {msg}")

    geom = val.geometry
    if target_crs is not None:
        dst_crs = str(target_crs)
    elif is_geographic_crs(aoi_crs):
        centroid = geom.centroid
        dst_crs = choose_utm_crs_for_lonlat(float(centroid.x), float(centroid.y))
    else:
        dst_crs = str(aoi_crs)

    if not crs_equal(aoi_crs, dst_crs):
        geom = reproject_geometry(geom, aoi_crs, dst_crs)
    return geom, dst_crs


def synthesize_aoi_land_cover_map(
    aoi_geom_planar: BaseGeometry,
    planar_crs: str,
    *,
    internal_scheme: str,
    weights_path: str | Path | None = None,
    date_seed_token: str = "2025-02-14",
    scene_id: str | None = None,
    river_embeddings_path: Path | None = None,
    transition_profile: str = "baseline",
) -> LandCoverMap:
    """Deterministically generate a classified ``LandCoverMap`` for an AOI + date window.

    Used as the offline-safe auto-fetch fallback when ``POST /v1/classify`` or
    ``POST /v1/change`` is invoked with an AOI polygon + date range in an offline
    demo environment without external Sentinel Hub / STAC network access.
    """
    minx, miny, maxx, maxy = aoi_geom_planar.bounds
    span_x = max(float(maxx - minx), 140.0)
    span_y = max(float(maxy - miny), 140.0)

    # Choose pixel size so grid stays fast & ~10 m resolution (between 28x28 and 120x120)
    max_span = max(span_x, span_y)
    pixel_size_m = max(10.0, round(max_span / 84.0, 2))
    width = max(28, int(math.ceil(span_x / pixel_size_m)))
    height = max(28, int(math.ceil(span_y / pixel_size_m)))
    transform: Affine = from_origin(minx, maxy, pixel_size_m, pixel_size_m)

    # Seed deterministically from rounded AOI bounds (NOT date_seed_token) so
    # multi-date scenes over the same AOI share identical baseline geography, while
    # `transition_profile` drives realistic temporal transitions.
    bounds_key = f"{round(minx, 1)}:{round(miny, 1)}:{round(maxx, 1)}:{round(maxy, 1)}:{internal_scheme}"
    seed_int = int(hashlib.sha256(bounds_key.encode("utf-8")).hexdigest()[:8], 16)
    noise_key = f"{bounds_key}:{date_seed_token}:{transition_profile}"
    noise_seed = int(hashlib.sha256(noise_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(noise_seed)

    prototypes = build_class_prototypes(
        scheme=internal_scheme,
        embedding_dim=768,
        river_embeddings_path=(
            river_embeddings_path if river_embeddings_path and river_embeddings_path.exists() else None
        ),
    )
    n_classes = prototypes.shape[0]

    # Build a structured 14x14 TerraMind patch layout representing realistic zones
    patch_classes = np.zeros((14, 14), dtype=np.int32)
    rot = seed_int % 4
    if n_classes >= 6:
        # 0=water, 1=urban, 2=forest, 3=agriculture, 4=barren, 5=plantation
        patch_classes[0:5, 0:6] = 2     # North-West forest block
        patch_classes[0:5, 6:11] = 3    # North-Central cropland
        patch_classes[0:5, 11:14] = 5   # North-East plantation
        patch_classes[5:9, 0:4] = 0     # West lake / river corridor
        patch_classes[5:10, 4:9] = 3    # Central cropland
        patch_classes[5:10, 9:14] = 2   # East dense forest
        patch_classes[9:14, 0:5] = 1    # South-West settlement / built-up
        patch_classes[10:14, 5:10] = 4  # South-Central dryland / barren
        patch_classes[10:14, 10:14] = 5 # South-East plantation
    else:
        # 4-class ps4: 0=water, 1=urban, 2=forest, 3=agriculture
        patch_classes[0:6, 0:7] = 2
        patch_classes[0:6, 7:14] = 3
        patch_classes[6:10, 0:5] = 0
        patch_classes[6:14, 5:10] = 3
        patch_classes[10:14, 0:5] = 1
        patch_classes[6:14, 10:14] = 2

    if rot:
        patch_classes = np.rot90(patch_classes, k=rot)

    # Optional temporal evolution profiles reused by Multi-Date Change Detection
    if transition_profile == "mid_spike":
        # Persistent shifts + one transient single-date phenology spike in central cropland
        if n_classes >= 6:
            patch_classes[6:9, 10:13] = 4   # East forest -> barren (deforestation/mining)
            patch_classes[1:3, 3:6] = 3     # NW forest edge -> agriculture encroachment
            patch_classes[11:13, 11:13] = 4 # SE plantation -> barren clearing
            patch_classes[7:9, 2:4] = 4     # Lake margin shrinkage (water -> barren)
            patch_classes[11:13, 6:8] = 2   # CAMPA sapling canopy established & persisting
            patch_classes[6:8, 5:7] = 4     # Transient harvest/cloud spike (reverts in 'after')
        else:
            patch_classes[7:10, 10:13] = 3  # East forest -> agriculture
            patch_classes[8:10, 5:7] = 1    # Agriculture -> urban expansion
            patch_classes[2:4, 8:10] = 1    # Transient spike (reverts in 'after')
    elif transition_profile == "after":
        if n_classes >= 6:
            patch_classes[6:9, 10:13] = 4   # Persistent: East forest -> barren
            patch_classes[1:3, 3:6] = 3     # Persistent: NW forest -> agriculture
            patch_classes[11:13, 11:13] = 4 # Persistent: SE plantation -> barren
            patch_classes[7:9, 2:4] = 4     # Persistent: Lake margin shrinkage
            patch_classes[11:13, 6:8] = 2   # Persistent CAMPA gain: barren -> forest
        else:
            patch_classes[7:10, 10:13] = 3  # Persistent: East forest -> agriculture
            patch_classes[8:10, 5:7] = 1    # Persistent: Agriculture -> urban

    emb_grid = np.zeros((14, 14, 768), dtype=np.float32)
    for r in range(14):
        for c in range(14):
            cid = int(patch_classes[r, c])
            emb_grid[r, c] = prototypes[cid] + rng.normal(0.0, 0.035, size=768).astype(np.float32)

    mapper = LandCoverMapper(
        scheme=internal_scheme,
        weights_path=weights_path,
    )
    lc_map = mapper.classify_patch_embeddings(
        emb_grid.reshape(1, 196, 768),
        output_shape=(height, width),
        transform=transform,
        crs=planar_crs,
        pixel_size_m=pixel_size_m,
    )

    # Mask pixels outside the exact AOI polygon
    aoi_mask = rasterize_geometry_mask(aoi_geom_planar, (height, width), transform, all_touched=True)
    if aoi_mask.any() and not aoi_mask.all():
        lc_map.labels = np.where(aoi_mask, lc_map.labels, -1).astype(np.int32)

    effective_scene = scene_id or f"S2L2A_AOI_{date_seed_token.replace('-', '')}"
    lc_map.provenance.input_scene = effective_scene
    lc_map.provenance.backbone_model = "terramind_v1_base"
    lc_map.provenance.notes.append(
        f"Offline-safe deterministic AOI auto-fetch synthesis for date token '{date_seed_token}'."
    )
    return lc_map


def clip_land_cover_map_to_aoi(
    lc_map: LandCoverMap,
    raw_aoi: Any,
    aoi_crs: str = "EPSG:4326",
) -> LandCoverMap:
    """Mask *lc_map* pixels outside *raw_aoi* (reprojecting AOI to *lc_map.crs* first)."""
    aoi_planar, _ = resolve_planar_aoi(raw_aoi, aoi_crs=aoi_crs, target_crs=str(lc_map.crs))
    mask = rasterize_geometry_mask(aoi_planar, lc_map.shape, lc_map.transform, all_touched=True)
    if not mask.any():
        raise ValueError("AOI polygon does not intersect the supplied Sentinel-2 raster extent.")
    clipped_labels = np.where(mask, lc_map.labels, -1).astype(np.int32)
    return LandCoverMap(
        labels=clipped_labels,
        probabilities=lc_map.probabilities,
        confidence=lc_map.confidence,
        class_names=lc_map.class_names,
        scheme=lc_map.scheme,
        transform=lc_map.transform,
        crs=lc_map.crs,
        provenance=lc_map.provenance,
    )


def vectorize_land_cover_map(
    lc_map: LandCoverMap,
    config: ClassificationConfig,
    *,
    export_wgs84: bool = False,
) -> tuple[dict[str, Any], ClassificationSummary, list[ClassifiedPolygonRecord]]:
    """Vectorize *lc_map* with MMU filtering and Douglas-Peucker simplification."""
    public_scheme, internal_scheme = normalize_classify_scheme(config.scheme)
    mmu_m2 = max(0.0, float(config.mmu_ha) * 10_000.0)
    simplify_tol = max(0.0, float(config.simplify_tolerance_m))

    scene_ids = (
        list(config.source_scene_ids)
        if config.source_scene_ids
        else ([lc_map.provenance.input_scene] if lc_map.provenance.input_scene else ["S2L2A_SCENE"])
    )

    label_int32 = lc_map.labels.astype(np.int32)
    valid_mask = (label_int32 >= 0) & (label_int32 < len(lc_map.class_names))

    raw_candidates: list[tuple[BaseGeometry, int, float]] = []
    mmu_filtered_count = 0
    mmu_filtered_area_m2 = 0.0

    for geom_dict, val in rasterio_shapes(label_int32, mask=valid_mask, transform=lc_map.transform):
        class_idx = int(val)
        if not (0 <= class_idx < len(lc_map.class_names)):
            continue
        geom = shapely_shape(geom_dict)
        if geom.is_empty:
            continue
        area_m2 = float(geom.area)
        if area_m2 < mmu_m2:
            mmu_filtered_count += 1
            mmu_filtered_area_m2 += area_m2
            continue

        if simplify_tol > 0.0:
            simplified = geom.simplify(simplify_tol, preserve_topology=True)
            if not simplified.is_empty and simplified.is_valid:
                geom = simplified

        px_mask = rasterize_geometry_mask(geom, lc_map.shape, lc_map.transform, all_touched=False)
        if not px_mask.any():
            px_mask = rasterize_geometry_mask(geom, lc_map.shape, lc_map.transform, all_touched=True)
        mean_conf = (
            float(np.nanmean(lc_map.confidence[px_mask]))
            if px_mask.any()
            else float(np.nanmean(lc_map.confidence))
        )
        raw_candidates.append((geom, class_idx, mean_conf))

    # Deterministic sort: class_id ascending, then area descending
    raw_candidates.sort(key=lambda item: (item[1], -float(item[0].area)))

    records: list[ClassifiedPolygonRecord] = []
    feature_pairs: list[tuple[BaseGeometry, dict[str, Any]]] = []

    class_stats: dict[str, dict[str, Any]] = {
        cname: {"area_ha": 0.0, "polygon_count": 0, "conf_weighted_sum": 0.0}
        for cname in lc_map.class_names
    }

    for idx, (geom, class_idx, mean_conf) in enumerate(raw_candidates, start=1):
        base_name = lc_map.class_names[class_idx]
        if mean_conf < float(config.uncertainty_threshold):
            cls_name = UNCERTAIN_CLASS_NAME
            if cls_name not in class_stats:
                class_stats[cls_name] = {"area_ha": 0.0, "polygon_count": 0, "conf_weighted_sum": 0.0}
        else:
            cls_name = base_name

        area_m2 = float(geom.area)
        area_ha = area_m2 / 10_000.0
        rec = ClassifiedPolygonRecord(
            polygon_id=f"lc_poly_{idx:03d}",
            class_id=class_idx,
            class_name=cls_name,
            area_ha=area_ha,
            area_m2=area_m2,
            mean_confidence=mean_conf,
            confidence_tier=confidence_to_status_tier(mean_conf, lc_map.provenance.is_fallback),
            source_scene_ids=scene_ids,
            model_version=config.model_version,
            acquisition_date=config.acquisition_date,
            scheme=public_scheme,
            prediction_source=lc_map.provenance.prediction_source,
            is_fallback=lc_map.provenance.is_fallback,
        )
        records.append(rec)
        feature_pairs.append((geom, rec.to_properties()))

        stat = class_stats[cls_name]
        stat["area_ha"] += area_ha
        stat["polygon_count"] += 1
        stat["conf_weighted_sum"] += mean_conf * area_ha

    total_area_ha = sum(r.area_ha for r in records)
    weighted_conf = (
        sum(r.mean_confidence * r.area_ha for r in records) / total_area_ha
        if total_area_ha > 0.0
        else 0.0
    )

    breakdown: list[dict[str, Any]] = []
    dominant_class: str | None = None
    best_area = 0.0
    for cname, st in class_stats.items():
        a_ha = float(st["area_ha"])
        p_cnt = int(st["polygon_count"])
        share = (a_ha / total_area_ha) if total_area_ha > 0.0 else 0.0
        c_mean = (float(st["conf_weighted_sum"]) / a_ha) if a_ha > 0.0 else 0.0
        if a_ha > best_area:
            best_area = a_ha
            dominant_class = cname
        breakdown.append(
            {
                "class": cname,
                "area_ha": a_ha,
                "share": share,
                "polygon_count": p_cnt,
                "mean_confidence": c_mean,
            }
        )

    crs_str = str(lc_map.crs) if lc_map.crs is not None else "EPSG:32633"
    fc = build_geojson_feature_collection(feature_pairs, crs_name=crs_str, to_wgs84=export_wgs84)
    summary = ClassificationSummary(
        scheme=public_scheme,
        internal_scheme=internal_scheme,
        class_names=lc_map.class_names,
        total_area_ha=total_area_ha,
        polygon_count=len(records),
        mmu_ha=float(config.mmu_ha),
        mmu_filtered_count=mmu_filtered_count,
        mmu_filtered_area_ha=mmu_filtered_area_m2 / 10_000.0,
        simplify_tolerance_m=simplify_tol,
        mean_confidence=weighted_conf,
        dominant_class=dominant_class,
        class_breakdown=breakdown,
        acquisition_date=config.acquisition_date,
        source_scene_ids=scene_ids,
        model_version=config.model_version,
    )
    fc["metadata"] = canonicalize(
        {
            "provenance": lc_map.provenance.to_dict(),
            "mmu_ha": float(config.mmu_ha),
            "simplify_tolerance_m": simplify_tol,
            "acquisition_date": config.acquisition_date,
            "source_scene_ids": scene_ids,
            "model_version": config.model_version,
        }
    )
    return canonicalize(fc), summary, records
