"""Sub-module B: Transmission Corridor Vegetation Encroachment Screening.

Buffers power-line corridor polylines by right-of-way (RoW) width plus a
configurable safety margin, evaluates tree/canopy cover fraction, multi-date
encroachment change (from before/after land cover maps or TerraMind embeddings),
and canopy height clearance risk inside each span, and outputs priority-ranked
spans for field crew inspection.

Note: 10 m Sentinel-2 screening flags priority spans for drone/LiDAR inspection
rather than single-branch or individual-tree clearance detection.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from shapely.geometry import LineString, MultiLineString
from shapely.geometry.base import BaseGeometry

from .geometry_utils import (
    build_geojson_feature_collection,
    crs_equal,
    rasterize_geometry_mask,
    reproject_geometry,
    resample_array_nearest,
    split_linestring_into_spans,
    validate_and_repair_geometry,
)
from .land_cover import LandCoverMap
from .schemas import (
    DEFAULT_CLASS_CANOPY_HEIGHT_M,
    build_reproducibility_manifest,
    canonicalize,
)
from .telecom_rf import resolve_canopy_height_grid

SCREENING_SCOPE_NOTE = (
    "10 m Sentinel-2 screening flags priority corridor spans for drone/LiDAR "
    "inspection; it does not perform single-branch or individual-tree clearance "
    "detection."
)

DEFAULT_TREE_CLASSES: tuple[str, ...] = ("forest", "plantation")


@dataclass
class TransmissionCorridorConfig:
    """Configuration for transmission corridor vegetation encroachment screening."""

    row_width_m: float = 30.0
    safety_margin_m: float = 10.0
    span_length_m: float | None = 250.0  # None = keep each input polyline as a single span
    conductor_height_m: float = 15.0
    min_clearance_m: float = 4.0
    growth_alert_threshold: float = 0.05
    embedding_change_alert_threshold: float = 0.20
    tree_classes: tuple[str, ...] = DEFAULT_TREE_CLASSES
    # Risk tier thresholds (0..100 composite encroachment risk score)
    moderate_risk_score: float = 30.0
    high_risk_score: float = 55.0
    critical_risk_score: float = 75.0
    class_canopy_height_m: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_CANOPY_HEIGHT_M)
    )

    @property
    def buffer_half_width_m(self) -> float:
        return (float(self.row_width_m) / 2.0) + float(self.safety_margin_m)

    @property
    def max_safe_canopy_height_m(self) -> float:
        return max(0.0, float(self.conductor_height_m) - float(self.min_clearance_m))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["buffer_half_width_m"] = self.buffer_half_width_m
        d["max_safe_canopy_height_m"] = self.max_safe_canopy_height_m
        return canonicalize(d)


@dataclass
class CorridorSpanAssessment:
    """Encroachment assessment for a single transmission corridor span."""

    span_id: str
    corridor_id: str
    priority_rank: int
    valid_geometry: bool
    span_length_m: float
    buffer_area_m2: float
    pixel_count: int
    tree_canopy_fraction: float
    before_canopy_fraction: float | None
    canopy_fraction_delta: float | None
    embedding_change_score: float | None
    multi_date_available: bool
    encroachment_growth_flag: bool
    mean_canopy_height_m: float
    p90_canopy_height_m: float
    max_canopy_height_m: float
    min_clearance_margin_m: float
    clearance_violation_fraction: float
    clearance_risk_score: float
    canopy_height_source: str
    encroachment_risk_score: float
    risk_tier: str
    recommended_action: str
    warnings: list[str] = field(default_factory=list)
    screening_note: str = SCREENING_SCOPE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(asdict(self))


@dataclass
class TransmissionScreeningReport:
    """Priority-ranked transmission corridor encroachment screening report."""

    spans: list[CorridorSpanAssessment]
    summary: dict[str, Any]
    canopy_height_source: str
    multi_date_available: bool
    screening_note: str
    land_cover_provenance: dict[str, Any]
    manifest: dict[str, Any]
    _span_buffers: dict[str, BaseGeometry | None] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "spans": [s.to_dict() for s in self.spans],
                "summary": self.summary,
                "canopy_height_source": self.canopy_height_source,
                "multi_date_available": self.multi_date_available,
                "screening_note": self.screening_note,
                "land_cover_provenance": self.land_cover_provenance,
                "manifest": self.manifest,
            }
        )

    def to_geojson(self, crs_name: str | None = None, to_wgs84: bool = False) -> dict[str, Any]:
        features = []
        for s in self.spans:
            geom = self._span_buffers.get(s.span_id)
            features.append((geom, s.to_dict()))
        fc = build_geojson_feature_collection(features, crs_name=crs_name, to_wgs84=to_wgs84)
        fc["metadata"] = {
            "screening_note": self.screening_note,
            "canopy_height_source": self.canopy_height_source,
            "multi_date_available": self.multi_date_available,
            "manifest_hash": self.manifest.get("manifest_hash"),
        }
        return fc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _compute_embedding_change_grid(
    before_embeddings: np.ndarray,
    after_embeddings: np.ndarray,
    target_shape: tuple[int, int],
) -> np.ndarray:
    """Compute a 2D cosine-distance change map in ``[0, 1]`` from before/after embeddings."""
    b = np.asarray(before_embeddings, dtype=np.float32)
    a = np.asarray(after_embeddings, dtype=np.float32)
    if b.shape != a.shape:
        raise ValueError(
            f"before_embeddings shape {b.shape} does not match after_embeddings shape {a.shape}."
        )
    if b.ndim == 3 and b.shape[0] == 1:
        b = b[0]
        a = a[0]
    if b.ndim == 2:
        n_patches, dim = b.shape
        side = int(round(math.sqrt(n_patches)))
        if side * side != n_patches:
            raise ValueError(f"Patch count {n_patches} is not a perfect square.")
        b_grid = b.reshape(side, side, dim)
        a_grid = a.reshape(side, side, dim)
    elif b.ndim == 3:
        b_grid, a_grid = b, a
    else:
        raise ValueError(f"Unsupported embedding shape for change detection: {b.shape}.")

    dot = np.sum(b_grid * a_grid, axis=-1)
    norm_b = np.clip(np.linalg.norm(b_grid, axis=-1), 1e-8, None)
    norm_a = np.clip(np.linalg.norm(a_grid, axis=-1), 1e-8, None)
    cos_sim = np.clip(dot / (norm_b * norm_a), -1.0, 1.0)
    # Map cosine distance [0, 2] -> [0, 1]
    change_grid = np.clip((1.0 - cos_sim) / 2.0, 0.0, 1.0).astype(np.float32)
    return resample_array_nearest(change_grid, target_shape)


def _tree_mask(lc_map: LandCoverMap, tree_classes: Sequence[str]) -> np.ndarray:
    mask = np.zeros(lc_map.shape, dtype=bool)
    for cls_name in tree_classes:
        mask |= lc_map.class_mask(cls_name)
    return mask


def _classify_risk_tier(score: float, cfg: TransmissionCorridorConfig) -> tuple[str, str]:
    if score >= cfg.critical_risk_score:
        return "critical", "Dispatch priority drone/LiDAR survey and immediate vegetation trimming."
    if score >= cfg.high_risk_score:
        return "high", "Schedule drone/LiDAR clearance inspection in next maintenance cycle."
    if score >= cfg.moderate_risk_score:
        return "moderate", "Monitor encroachment trend; include in routine corridor patrol."
    return "low", "No immediate encroachment intervention required."


def _parse_corridor_item(item: Any, index: int) -> tuple[str, Any]:
    if isinstance(item, dict):
        cid = str(item.get("corridor_id") or item.get("id") or f"corridor_{index}")
        if "geometry" in item:
            return cid, item["geometry"]
        if item.get("type") == "Feature":
            props = item.get("properties") or {}
            cid = str(props.get("corridor_id") or props.get("id") or cid)
            return cid, item
    if isinstance(item, tuple) and len(item) == 2:
        return str(item[0]), item[1]
    return f"corridor_{index}", item


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def evaluate_transmission_corridors(
    land_cover_map: LandCoverMap,
    corridors: Sequence[Any],
    canopy_height_raster: str | Path | np.ndarray | None = None,
    before_land_cover_map: LandCoverMap | None = None,
    before_embeddings: np.ndarray | None = None,
    after_embeddings: np.ndarray | None = None,
    config: TransmissionCorridorConfig | None = None,
    input_crs: Any = None,
) -> TransmissionScreeningReport:
    """Assess and rank transmission corridor spans by vegetation encroachment risk."""
    cfg = config or TransmissionCorridorConfig()
    if cfg.row_width_m <= 0:
        raise ValueError(f"row_width_m must be positive, got {cfg.row_width_m}.")
    if cfg.safety_margin_m < 0:
        raise ValueError(f"safety_margin_m cannot be negative, got {cfg.safety_margin_m}.")

    canopy_grid, canopy_source = resolve_canopy_height_grid(
        land_cover_map,
        canopy_height_raster=canopy_height_raster,
        class_canopy_height_m=cfg.class_canopy_height_m,
    )
    after_tree_mask = _tree_mask(land_cover_map, cfg.tree_classes)
    valid_lc_mask = (land_cover_map.labels >= 0) & (land_cover_map.labels < len(land_cover_map.class_names))
    uncertain_lc_mask = land_cover_map.class_mask("uncertain")

    before_tree_mask: np.ndarray | None = None
    if before_land_cover_map is not None:
        raw_before_mask = _tree_mask(before_land_cover_map, cfg.tree_classes)
        if raw_before_mask.shape != land_cover_map.shape:
            before_tree_mask = resample_array_nearest(
                raw_before_mask.astype(np.uint8), land_cover_map.shape
            ).astype(bool)
        else:
            before_tree_mask = raw_before_mask

    emb_change_grid: np.ndarray | None = None
    if before_embeddings is not None and after_embeddings is not None:
        emb_change_grid = _compute_embedding_change_grid(
            before_embeddings, after_embeddings, land_cover_map.shape
        )

    multi_date_available = (before_tree_mask is not None) or (emb_change_grid is not None)
    buffer_dist = cfg.buffer_half_width_m
    max_safe_h = cfg.max_safe_canopy_height_m

    assessments: list[CorridorSpanAssessment] = []
    span_buffers: dict[str, BaseGeometry | None] = {}

    for idx, item in enumerate(corridors):
        corridor_id, raw_geom = _parse_corridor_item(item, idx)
        validated = validate_and_repair_geometry(
            raw_geom,
            expected_types=("LineString", "MultiLineString"),
            allow_repair=True,
        )

        if not validated.is_valid or validated.geometry is None:
            span_id = f"{corridor_id}_span_0"
            span_buffers[span_id] = None
            assessments.append(
                CorridorSpanAssessment(
                    span_id=span_id,
                    corridor_id=corridor_id,
                    priority_rank=0,
                    valid_geometry=False,
                    span_length_m=0.0,
                    buffer_area_m2=0.0,
                    pixel_count=0,
                    tree_canopy_fraction=0.0,
                    before_canopy_fraction=None,
                    canopy_fraction_delta=None,
                    embedding_change_score=None,
                    multi_date_available=multi_date_available,
                    encroachment_growth_flag=False,
                    mean_canopy_height_m=0.0,
                    p90_canopy_height_m=0.0,
                    max_canopy_height_m=0.0,
                    min_clearance_margin_m=cfg.conductor_height_m,
                    clearance_violation_fraction=0.0,
                    clearance_risk_score=0.0,
                    canopy_height_source=canopy_source,
                    encroachment_risk_score=0.0,
                    risk_tier="invalid",
                    recommended_action="Repair invalid corridor geometry before screening.",
                    warnings=validated.warnings,
                )
            )
            continue

        line_geom: LineString | MultiLineString = validated.geometry  # type: ignore[assignment]
        if input_crs is not None and land_cover_map.crs is not None and not crs_equal(input_crs, land_cover_map.crs):
            line_geom = reproject_geometry(line_geom, input_crs, land_cover_map.crs)  # type: ignore[assignment]
        if cfg.span_length_m is not None:
            sub_spans = split_linestring_into_spans(line_geom, cfg.span_length_m)
        else:
            sub_spans = (
                list(line_geom.geoms)
                if isinstance(line_geom, MultiLineString)
                else [line_geom]
            )

        for s_idx, span_line in enumerate(sub_spans):
            span_id = f"{corridor_id}_span_{s_idx}"
            buf_poly = span_line.buffer(buffer_dist, cap_style=2)
            span_buffers[span_id] = buf_poly

            mask = rasterize_geometry_mask(
                buf_poly,
                out_shape=land_cover_map.shape,
                transform=land_cover_map.transform,
                all_touched=True,
            )
            pixel_count = int(mask.sum())
            warnings = list(validated.warnings)
            if canopy_source == "class_fallback":
                warnings.append(
                    "Canopy height raster not provided; using class-based canopy height fallback."
                )

            if pixel_count == 0:
                warnings.append("Span buffer does not intersect the land cover raster extent.")
                assessments.append(
                    CorridorSpanAssessment(
                        span_id=span_id,
                        corridor_id=corridor_id,
                        priority_rank=0,
                        valid_geometry=True,
                        span_length_m=float(span_line.length),
                        buffer_area_m2=float(buf_poly.area),
                        pixel_count=0,
                        tree_canopy_fraction=0.0,
                        before_canopy_fraction=0.0 if before_tree_mask is not None else None,
                        canopy_fraction_delta=0.0 if before_tree_mask is not None else None,
                        embedding_change_score=0.0 if emb_change_grid is not None else None,
                        multi_date_available=multi_date_available,
                        encroachment_growth_flag=False,
                        mean_canopy_height_m=0.0,
                        p90_canopy_height_m=0.0,
                        max_canopy_height_m=0.0,
                        min_clearance_margin_m=cfg.conductor_height_m,
                        clearance_violation_fraction=0.0,
                        clearance_risk_score=0.0,
                        canopy_height_source=canopy_source,
                        encroachment_risk_score=0.0,
                        risk_tier="low",
                        recommended_action="Span lies outside raster coverage; acquire imagery before scheduling.",
                        warnings=warnings,
                    )
                )
                continue

            valid_span_mask = mask & valid_lc_mask
            valid_px_count = int(valid_span_mask.sum())
            if valid_px_count < pixel_count:
                warnings.append(
                    f"Excluded {pixel_count - valid_px_count}/{pixel_count} nodata pixels inside span buffer."
                )
            eval_mask = valid_span_mask if valid_px_count > 0 else mask
            tree_frac = float(after_tree_mask[eval_mask].mean()) if valid_px_count > 0 else 0.0

            uncertain_frac = float(uncertain_lc_mask[eval_mask].mean()) if valid_px_count > 0 else 0.0
            if uncertain_frac > 0.0:
                warnings.append(
                    f"Span buffer contains {uncertain_frac * 100.0:.1f}% 'uncertain' cover; "
                    "prioritize drone/LiDAR verification."
                )

            before_frac: float | None = None
            delta_frac: float | None = None
            if before_tree_mask is not None:
                before_frac = float(before_tree_mask[mask].mean())
                delta_frac = tree_frac - before_frac

            emb_change: float | None = None
            if emb_change_grid is not None:
                emb_change = float(emb_change_grid[mask].mean())

            growth_flag = False
            growth_component = 0.0
            if delta_frac is not None:
                if delta_frac >= cfg.growth_alert_threshold:
                    growth_flag = True
                # Positive delta of 0.30 saturates growth component to 1.0
                growth_component = max(growth_component, min(max(delta_frac / 0.30, 0.0), 1.0))
            if emb_change is not None:
                if emb_change >= cfg.embedding_change_alert_threshold:
                    growth_flag = True
                growth_component = max(growth_component, min(max(emb_change / 0.50, 0.0), 1.0))

            heights = canopy_grid[mask]
            mean_h = float(np.mean(heights))
            p90_h = float(np.percentile(heights, 90))
            max_h = float(np.max(heights))
            min_margin = float(cfg.conductor_height_m - max_h)
            violation_frac = float(np.mean(heights > max_safe_h))

            # Clearance risk combines fraction of violating pixels and p90/max height severity
            height_ratio = (
                min(max(p90_h / max(max_safe_h, 1.0), 0.0), 1.5) / 1.5
                if max_safe_h > 0
                else (1.0 if p90_h > 0 else 0.0)
            )
            clearance_risk = min(1.0, 0.60 * violation_frac + 0.40 * height_ratio)

            if multi_date_available:
                composite_01 = 0.40 * tree_frac + 0.40 * clearance_risk + 0.20 * growth_component
            else:
                composite_01 = 0.50 * tree_frac + 0.50 * clearance_risk

            risk_score = float(min(max(composite_01 * 100.0, 0.0), 100.0))
            risk_tier, action = _classify_risk_tier(risk_score, cfg)

            assessments.append(
                CorridorSpanAssessment(
                    span_id=span_id,
                    corridor_id=corridor_id,
                    priority_rank=0,
                    valid_geometry=True,
                    span_length_m=float(span_line.length),
                    buffer_area_m2=float(buf_poly.area),
                    pixel_count=pixel_count,
                    tree_canopy_fraction=tree_frac,
                    before_canopy_fraction=before_frac,
                    canopy_fraction_delta=delta_frac,
                    embedding_change_score=emb_change,
                    multi_date_available=multi_date_available,
                    encroachment_growth_flag=growth_flag,
                    mean_canopy_height_m=mean_h,
                    p90_canopy_height_m=p90_h,
                    max_canopy_height_m=max_h,
                    min_clearance_margin_m=min_margin,
                    clearance_violation_fraction=violation_frac,
                    clearance_risk_score=clearance_risk,
                    canopy_height_source=canopy_source,
                    encroachment_risk_score=risk_score,
                    risk_tier=risk_tier,
                    recommended_action=action,
                    warnings=warnings,
                )
            )

    # Sort descending by encroachment risk (valid spans first, deterministic tie-breaker by span_id)
    assessments.sort(
        key=lambda s: (
            0 if s.valid_geometry else 1,
            -s.encroachment_risk_score,
            s.span_id,
        )
    )
    for rank, span in enumerate(assessments, start=1):
        span.priority_rank = rank

    valid_spans = [s for s in assessments if s.valid_geometry]
    tier_counts = {
        tier: sum(1 for s in assessments if s.risk_tier == tier)
        for tier in ("critical", "high", "moderate", "low", "invalid")
    }
    summary = {
        "total_spans": len(assessments),
        "valid_spans": len(valid_spans),
        "risk_tier_counts": tier_counts,
        "top_priority_span": valid_spans[0].span_id if valid_spans else None,
        "max_encroachment_risk_score": valid_spans[0].encroachment_risk_score if valid_spans else 0.0,
        "mean_tree_canopy_fraction": (
            float(np.mean([s.tree_canopy_fraction for s in valid_spans])) if valid_spans else 0.0
        ),
        "growth_flagged_spans": sum(1 for s in valid_spans if s.encroachment_growth_flag),
        "buffer_half_width_m": buffer_dist,
        "canopy_height_source": canopy_source,
        "multi_date_available": multi_date_available,
        "screening_note": SCREENING_SCOPE_NOTE,
    }

    manifest = build_reproducibility_manifest(
        module_name="transmission_corridor",
        config=cfg.to_dict(),
        inputs_summary={
            "num_corridors": len(corridors),
            "num_spans": len(assessments),
            "raster_shape": list(land_cover_map.shape),
            "land_cover_scheme": land_cover_map.scheme,
            "land_cover_provenance": land_cover_map.provenance.to_dict(),
            "canopy_height_source": canopy_source,
            "multi_date_available": multi_date_available,
        },
        outputs_summary={
            "spans": [s.to_dict() for s in assessments],
        },
    )

    return TransmissionScreeningReport(
        spans=assessments,
        summary=canonicalize(summary),
        canopy_height_source=canopy_source,
        multi_date_available=multi_date_available,
        screening_note=SCREENING_SCOPE_NOTE,
        land_cover_provenance=land_cover_map.provenance.to_dict(),
        manifest=manifest,
        _span_buffers=span_buffers,
    )
