"""Sub-module A: Telecom RF Clutter & Attenuation Pre-Screening.

Maps land cover classes to telecom clutter categories, computes link segment
lengths across clutter zones, estimates ITU-R P.833-style vegetation loss plus
per-km clutter attenuation incorporating canopy height (from an optional canopy
height raster or a clearly flagged class-based height fallback), and ranks
candidate tower sites / links.

Note: This module provides coarse satellite-based RF pre-screening only. It is
NOT a ray-tracing or full-wave RF propagation tool.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from shapely.geometry import LineString

from .geometry_utils import (
    align_raster_to_grid,
    build_geojson_feature_collection,
    crs_equal,
    load_single_band_raster,
    reproject_geometry,
    sample_raster_at_point,
    validate_and_repair_geometry,
)
from .land_cover import LandCoverMap
from .schemas import (
    DEFAULT_CLASS_CANOPY_HEIGHT_M,
    build_reproducibility_manifest,
    canonicalize,
)

PRE_SCREENING_DISCLAIMER = (
    "Pre-screening RF clutter estimate only; not a ray-tracing or full-wave "
    "RF propagation tool. Field line-of-sight survey and dedicated RF planning "
    "software are required before final tower siting."
)

CLUTTER_CATEGORIES: tuple[str, ...] = (
    "dense_vegetation",
    "open",
    "suburban",
    "dense_urban",
    "water",
)

DEFAULT_LANDCOVER_TO_CLUTTER: dict[str, str] = {
    "forest": "dense_vegetation",
    "plantation": "dense_vegetation",
    "uncertain": "dense_vegetation",
    "agriculture": "open",
    "barren": "open",
    "urban": "dense_urban",
    "water": "water",
}

# Baseline per-km clutter attenuation parameters (dB/km at 1.8 GHz reference)
DEFAULT_CLUTTER_LOSS_DB_PER_KM: dict[str, float] = {
    "water": 0.5,
    "open": 1.5,
    "suburban": 8.0,
    "dense_vegetation": 6.0,
    "dense_urban": 18.0,
}


@dataclass
class TelecomRFConfig:
    """Configuration for Telecom RF clutter & attenuation pre-screening."""

    frequency_ghz: float = 3.5
    sample_step_m: float = 10.0
    suburban_urban_prob_threshold: float = 0.70
    # ITU-R P.833-style baseline parameters (at 1.0 GHz, reference canopy height 10 m)
    itu_gamma_0_db_per_m: float = 0.20
    itu_max_excess_db_0: float = 22.0
    reference_canopy_height_m: float = 10.0
    canopy_height_exponent: float = 0.55
    # Tower height recommendation parameters
    min_tower_height_m: float = 15.0
    fresnel_clearance_margin_m: float = 8.0
    # Risk thresholds (total estimated excess attenuation in dB)
    moderate_risk_db: float = 15.0
    high_risk_db: float = 30.0
    critical_risk_db: float = 45.0
    clutter_loss_db_per_km: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CLUTTER_LOSS_DB_PER_KM)
    )
    landcover_to_clutter: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_LANDCOVER_TO_CLUTTER)
    )
    class_canopy_height_m: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_CLASS_CANOPY_HEIGHT_M)
    )

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(asdict(self))


@dataclass
class TelecomLinkAssessment:
    """Pre-screening RF attenuation assessment for a single telecom link."""

    link_id: str
    site_id: str
    valid_geometry: bool
    path_length_m: float
    segment_lengths_m: dict[str, float]
    itu_p833_vegetation_loss_db: float
    clutter_loss_db: float
    estimated_attenuation_db: float
    mean_canopy_height_m: float
    max_canopy_height_m: float
    canopy_height_source: str
    recommended_tower_height_m: float
    coverage_risk: str
    feasibility_score: float
    warnings: list[str] = field(default_factory=list)
    disclaimer: str = PRE_SCREENING_DISCLAIMER

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(asdict(self))


@dataclass
class TelecomScreeningReport:
    """Aggregated Telecom RF pre-screening report across candidate links/sites."""

    links: list[TelecomLinkAssessment]
    alternate_site_ranking: list[dict[str, Any]]
    coverage_risk_summary: dict[str, Any]
    canopy_height_source: str
    pre_screening_note: str
    land_cover_provenance: dict[str, Any]
    manifest: dict[str, Any]
    _link_geometries: dict[str, LineString | None] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "links": [lnk.to_dict() for lnk in self.links],
                "alternate_site_ranking": self.alternate_site_ranking,
                "coverage_risk_summary": self.coverage_risk_summary,
                "canopy_height_source": self.canopy_height_source,
                "pre_screening_note": self.pre_screening_note,
                "land_cover_provenance": self.land_cover_provenance,
                "manifest": self.manifest,
            }
        )

    def to_geojson(self, crs_name: str | None = None, to_wgs84: bool = False) -> dict[str, Any]:
        features = []
        for lnk in self.links:
            geom = self._link_geometries.get(lnk.link_id)
            features.append((geom, lnk.to_dict()))
        fc = build_geojson_feature_collection(features, crs_name=crs_name, to_wgs84=to_wgs84)
        fc["metadata"] = {
            "pre_screening_note": self.pre_screening_note,
            "canopy_height_source": self.canopy_height_source,
            "manifest_hash": self.manifest.get("manifest_hash"),
        }
        return fc


# ---------------------------------------------------------------------------
# Clutter mapping & attenuation equations
# ---------------------------------------------------------------------------

def map_land_cover_to_clutter(
    land_cover_map: LandCoverMap,
    config: TelecomRFConfig | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Map a ``LandCoverMap`` to a 2D integer clutter raster.

    Returns ``(clutter_indices, CLUTTER_CATEGORIES)``.
    Urban pixels whose urban class probability is below
    ``config.suburban_urban_prob_threshold`` are mapped to ``"suburban"`` so
    mixed/moderate-density urban areas are distinguished from ``"dense_urban"``.
    """
    cfg = config or TelecomRFConfig()
    clutter_to_idx = {name: i for i, name in enumerate(CLUTTER_CATEGORIES)}
    h, w = land_cover_map.shape
    out = np.full((h, w), clutter_to_idx["open"], dtype=np.int32)

    for lc_idx, lc_name in enumerate(land_cover_map.class_names):
        clutter_name = cfg.landcover_to_clutter.get(lc_name, "open")
        if clutter_name not in clutter_to_idx:
            clutter_name = "open"
        mask = land_cover_map.labels == lc_idx
        if lc_name == "urban" and clutter_name == "dense_urban":
            urban_probs = land_cover_map.probabilities[lc_idx]
            suburban_mask = mask & (urban_probs < cfg.suburban_urban_prob_threshold)
            dense_mask = mask & (urban_probs >= cfg.suburban_urban_prob_threshold)
            out[suburban_mask] = clutter_to_idx["suburban"]
            out[dense_mask] = clutter_to_idx["dense_urban"]
        else:
            out[mask] = clutter_to_idx[clutter_name]

    return out, CLUTTER_CATEGORIES


def resolve_canopy_height_grid(
    land_cover_map: LandCoverMap,
    canopy_height_raster: str | Path | np.ndarray | None = None,
    class_canopy_height_m: dict[str, float] | None = None,
) -> tuple[np.ndarray, str]:
    """Return ``(canopy_height_m_2d, source_flag)`` aligned to *land_cover_map*.

    Reprojects the canopy height raster if its CRS or transform differs from
    *land_cover_map*, and fills any ``NaN``/nodata pixels with the class-based
    canopy height fallback rather than zeroing them out.
    """
    height_lookup = class_canopy_height_m or DEFAULT_CLASS_CANOPY_HEIGHT_M
    h, w = land_cover_map.shape
    fallback = np.zeros((h, w), dtype=np.float32)
    for lc_idx, lc_name in enumerate(land_cover_map.class_names):
        fallback[land_cover_map.labels == lc_idx] = float(height_lookup.get(lc_name, 1.0))

    if canopy_height_raster is not None:
        arr, src_transform, src_crs = load_single_band_raster(canopy_height_raster)
        aligned = align_raster_to_grid(
            arr,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_shape=land_cover_map.shape,
            dst_transform=land_cover_map.transform,
            dst_crs=land_cover_map.crs,
        )
        valid = np.isfinite(aligned)
        filled = np.where(valid, aligned, fallback)
        filled = np.clip(filled, 0.0, 100.0).astype(np.float32)
        return filled, "canopy_height_raster"

    return fallback, "class_fallback"


def estimate_itu_p833_vegetation_loss_db(
    vegetation_depth_m: float,
    mean_canopy_height_m: float,
    config: TelecomRFConfig,
) -> float:
    """Estimate excess vegetation attenuation (dB) via an ITU-R P.833-style model.

    ``L_veg(d) = A_m * (1 - exp(-d * gamma / A_m))`` where both specific
    attenuation ``gamma`` and saturation ceiling ``A_m`` scale with frequency
    and canopy height so tall dense forest incurs higher loss than low scrub.
    """
    if vegetation_depth_m <= 0.0:
        return 0.0

    freq_ghz = max(float(config.frequency_ghz), 0.1)
    h_ref = max(float(config.reference_canopy_height_m), 1.0)
    h_eff = max(float(mean_canopy_height_m), 0.5)
    height_factor = min(max((h_eff / h_ref) ** config.canopy_height_exponent, 0.25), 2.5)

    gamma = config.itu_gamma_0_db_per_m * (freq_ghz ** 0.39) * height_factor
    a_m = config.itu_max_excess_db_0 * (freq_ghz ** 0.25) * height_factor
    if a_m <= 1e-6:
        return 0.0

    loss_db = a_m * (1.0 - math.exp(-(vegetation_depth_m * gamma) / a_m))
    return float(max(0.0, loss_db))


def _classify_coverage_risk(attenuation_db: float, config: TelecomRFConfig) -> str:
    if attenuation_db >= config.critical_risk_db:
        return "critical"
    if attenuation_db >= config.high_risk_db:
        return "high"
    if attenuation_db >= config.moderate_risk_db:
        return "moderate"
    return "low"


def _parse_link_item(item: Any, index: int) -> tuple[str, str, Any]:
    """Normalize link input into ``(link_id, site_id, raw_geometry)``."""
    if isinstance(item, dict):
        link_id = str(item.get("link_id") or item.get("id") or f"link_{index}")
        site_id = str(item.get("site_id") or link_id)
        if "geometry" in item:
            return link_id, site_id, item["geometry"]
        if "tx" in item and "rx" in item:
            return link_id, site_id, LineString([item["tx"], item["rx"]])
        if item.get("type") == "Feature":
            props = item.get("properties") or {}
            link_id = str(props.get("link_id") or props.get("id") or link_id)
            site_id = str(props.get("site_id") or link_id)
            return link_id, site_id, item
    if isinstance(item, tuple) and len(item) == 2:
        link_id = str(item[0])
        return link_id, link_id, item[1]
    return f"link_{index}", f"site_{index}", item


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def evaluate_telecom_links(
    land_cover_map: LandCoverMap,
    links: Sequence[Any],
    canopy_height_raster: str | Path | np.ndarray | None = None,
    config: TelecomRFConfig | None = None,
    input_crs: Any = None,
) -> TelecomScreeningReport:
    """Evaluate telecom RF clutter & attenuation for candidate links/sites."""
    cfg = config or TelecomRFConfig()
    clutter_grid, clutter_names = map_land_cover_to_clutter(land_cover_map, cfg)
    canopy_grid, canopy_source = resolve_canopy_height_grid(
        land_cover_map,
        canopy_height_raster=canopy_height_raster,
        class_canopy_height_m=cfg.class_canopy_height_m,
    )

    freq_scale = (max(float(cfg.frequency_ghz), 0.1) / 1.8) ** 0.30
    assessments: list[TelecomLinkAssessment] = []
    link_geoms: dict[str, LineString | None] = {}

    for idx, item in enumerate(links):
        link_id, site_id, raw_geom = _parse_link_item(item, idx)
        validated = validate_and_repair_geometry(
            raw_geom,
            expected_types=("LineString",),
            allow_repair=True,
        )
        zero_segs = {cat: 0.0 for cat in clutter_names}

        if not validated.is_valid or validated.geometry is None:
            link_geoms[link_id] = None
            assessments.append(
                TelecomLinkAssessment(
                    link_id=link_id,
                    site_id=site_id,
                    valid_geometry=False,
                    path_length_m=0.0,
                    segment_lengths_m=zero_segs,
                    itu_p833_vegetation_loss_db=0.0,
                    clutter_loss_db=0.0,
                    estimated_attenuation_db=0.0,
                    mean_canopy_height_m=0.0,
                    max_canopy_height_m=0.0,
                    canopy_height_source=canopy_source,
                    recommended_tower_height_m=cfg.min_tower_height_m,
                    coverage_risk="invalid",
                    feasibility_score=0.0,
                    warnings=validated.warnings,
                )
            )
            continue

        line: LineString = validated.geometry  # type: ignore[assignment]
        if input_crs is not None and land_cover_map.crs is not None and not crs_equal(input_crs, land_cover_map.crs):
            line = reproject_geometry(line, input_crs, land_cover_map.crs)  # type: ignore[assignment]
        link_geoms[link_id] = line
        total_length_m = float(line.length)
        step = max(float(cfg.sample_step_m), 0.5)
        n_steps = max(1, int(math.ceil(total_length_m / step)))
        seg_len = total_length_m / float(n_steps)

        seg_lengths = {cat: 0.0 for cat in clutter_names}
        canopy_heights: list[float] = []
        veg_heights: list[float] = []
        oob_count = 0

        for s in range(n_steps):
            mid_dist = (s + 0.5) * seg_len
            pt = line.interpolate(mid_dist)
            rc = sample_raster_at_point(clutter_grid, land_cover_map.transform, pt.x, pt.y)
            if rc is None:
                oob_count += 1
                continue
            r, c = rc
            cat = clutter_names[int(clutter_grid[r, c])]
            h_val = float(canopy_grid[r, c])
            seg_lengths[cat] += seg_len
            canopy_heights.append(h_val)
            if cat == "dense_vegetation":
                veg_heights.append(h_val)

        warnings = list(validated.warnings)
        if oob_count > 0:
            warnings.append(
                f"{oob_count}/{n_steps} link samples fell outside the land cover raster extent."
            )
        if canopy_source == "class_fallback":
            warnings.append(
                "Canopy height raster not provided; using class-based canopy height fallback."
            )

        mean_h = float(np.mean(canopy_heights)) if canopy_heights else 0.0
        max_h = float(np.max(canopy_heights)) if canopy_heights else 0.0
        veg_mean_h = float(np.mean(veg_heights)) if veg_heights else mean_h

        # ITU-R P.833 vegetation loss over dense_vegetation depth
        veg_depth_m = seg_lengths["dense_vegetation"]
        itu_veg_loss = estimate_itu_p833_vegetation_loss_db(veg_depth_m, veg_mean_h, cfg)

        # Per-km clutter loss across all categories
        clutter_loss = 0.0
        for cat, length_m in seg_lengths.items():
            if length_m <= 0.0:
                continue
            base_rate = float(cfg.clutter_loss_db_per_km.get(cat, 1.5))
            cat_factor = 1.0
            if cat == "dense_vegetation":
                h_ref = max(float(cfg.reference_canopy_height_m), 1.0)
                cat_factor = min(max((max(veg_mean_h, 0.5) / h_ref) ** 0.4, 0.4), 2.2)
            clutter_loss += (length_m / 1000.0) * base_rate * freq_scale * cat_factor

        total_loss_db = itu_veg_loss + clutter_loss
        rec_tower_h = max(
            float(cfg.min_tower_height_m),
            float(math.ceil(max_h + cfg.fresnel_clearance_margin_m)),
        )
        risk = _classify_coverage_risk(total_loss_db, cfg)

        # Feasibility score in [0, 100]: 100 at 0 dB loss, 0 at >= 60 dB loss
        feasibility = max(0.0, min(100.0, 100.0 * (1.0 - total_loss_db / 60.0)))

        assessments.append(
            TelecomLinkAssessment(
                link_id=link_id,
                site_id=site_id,
                valid_geometry=True,
                path_length_m=total_length_m,
                segment_lengths_m=seg_lengths,
                itu_p833_vegetation_loss_db=itu_veg_loss,
                clutter_loss_db=clutter_loss,
                estimated_attenuation_db=total_loss_db,
                mean_canopy_height_m=mean_h,
                max_canopy_height_m=max_h,
                canopy_height_source=canopy_source,
                recommended_tower_height_m=rec_tower_h,
                coverage_risk=risk,
                feasibility_score=feasibility,
                warnings=warnings,
            )
        )

    # Aggregate & rank candidate sites (lowest mean attenuation / highest feasibility first)
    by_site: dict[str, list[TelecomLinkAssessment]] = {}
    for a in assessments:
        by_site.setdefault(a.site_id, []).append(a)

    ranking: list[dict[str, Any]] = []
    for sid, site_links in by_site.items():
        valid_links = [lnk for lnk in site_links if lnk.valid_geometry]
        if not valid_links:
            ranking.append(
                {
                    "site_id": sid,
                    "valid_link_count": 0,
                    "mean_attenuation_db": None,
                    "max_attenuation_db": None,
                    "recommended_tower_height_m": cfg.min_tower_height_m,
                    "feasibility_score": 0.0,
                    "coverage_risk": "invalid",
                }
            )
            continue
        mean_att = float(np.mean([lnk.estimated_attenuation_db for lnk in valid_links]))
        max_att = float(np.max([lnk.estimated_attenuation_db for lnk in valid_links]))
        mean_feas = float(np.mean([lnk.feasibility_score for lnk in valid_links]))
        rec_h = float(np.max([lnk.recommended_tower_height_m for lnk in valid_links]))
        ranking.append(
            {
                "site_id": sid,
                "valid_link_count": len(valid_links),
                "mean_attenuation_db": mean_att,
                "max_attenuation_db": max_att,
                "recommended_tower_height_m": rec_h,
                "feasibility_score": mean_feas,
                "coverage_risk": _classify_coverage_risk(mean_att, cfg),
            }
        )

    # Deterministic ranking: valid sites first, higher feasibility / lower attenuation, tie-break by site_id
    ranking.sort(
        key=lambda r: (
            0 if r["valid_link_count"] > 0 else 1,
            -float(r["feasibility_score"]),
            float(r["mean_attenuation_db"]) if r["mean_attenuation_db"] is not None else 1e9,
            str(r["site_id"]),
        )
    )
    for rank_idx, entry in enumerate(ranking, start=1):
        entry["rank"] = rank_idx

    valid_assessments = [a for a in assessments if a.valid_geometry]
    risk_counts = {
        tier: sum(1 for a in assessments if a.coverage_risk == tier)
        for tier in ("low", "moderate", "high", "critical", "invalid")
    }
    summary = {
        "total_links": len(assessments),
        "valid_links": len(valid_assessments),
        "risk_counts": risk_counts,
        "mean_attenuation_db": (
            float(np.mean([a.estimated_attenuation_db for a in valid_assessments]))
            if valid_assessments
            else 0.0
        ),
        "max_attenuation_db": (
            float(np.max([a.estimated_attenuation_db for a in valid_assessments]))
            if valid_assessments
            else 0.0
        ),
        "top_recommended_site": ranking[0]["site_id"] if ranking and ranking[0]["valid_link_count"] > 0 else None,
        "canopy_height_source": canopy_source,
        "pre_screening_note": PRE_SCREENING_DISCLAIMER,
    }

    manifest = build_reproducibility_manifest(
        module_name="telecom_rf",
        config=cfg.to_dict(),
        inputs_summary={
            "num_links": len(links),
            "raster_shape": list(land_cover_map.shape),
            "land_cover_scheme": land_cover_map.scheme,
            "land_cover_provenance": land_cover_map.provenance.to_dict(),
            "canopy_height_source": canopy_source,
        },
        outputs_summary={
            "links": [a.to_dict() for a in assessments],
            "alternate_site_ranking": ranking,
        },
    )

    return TelecomScreeningReport(
        links=assessments,
        alternate_site_ranking=canonicalize(ranking),
        coverage_risk_summary=canonicalize(summary),
        canopy_height_source=canopy_source,
        pre_screening_note=PRE_SCREENING_DISCLAIMER,
        land_cover_provenance=land_cover_map.provenance.to_dict(),
        manifest=manifest,
        _link_geometries=link_geoms,
    )
