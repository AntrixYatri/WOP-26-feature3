"""Schemas, configuration, and playbook scheme helpers for Module 1 (`/v1/classify`).

Reuses ``ProvenanceMetadata``, ``canonicalize``, and ``build_reproducibility_manifest``
from ``site_feasibility.schemas`` so provenance blocks and SHA-256 manifest hashes
remain uniform across all TerraLedger modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from site_feasibility.schemas import (
    EXTENDED_CLASS_SCHEME,
    FOUR_CLASS_SCHEME,
    UNCERTAIN_CLASS_NAME,
    ProvenanceMetadata,
    build_reproducibility_manifest,
    canonicalize,
    compute_manifest_hash,
    get_class_names,
    normalize_class_label,
)

PS4_SCHEME_LABEL = "ps4"
FULL_SCHEME_LABEL = "full"

DEFAULT_MMU_HA = 0.5  # 0.5 ha = 5,000 m^2 (~50 pixels at 10 m Sentinel-2 GSD)
DEFAULT_SIMPLIFY_TOLERANCE_M = 10.0  # 10 m (~1 Sentinel-2 pixel) Douglas-Peucker tolerance
DEFAULT_MODEL_VERSION = "terramind_v1_base+lc_head_v0.1"


def normalize_classify_scheme(scheme: str | None) -> tuple[str, str]:
    """Normalize a playbook or internal scheme string to ``(public_label, internal_scheme)``.

    Returns
    -------
    tuple[str, str]
        ``("ps4", "4class")`` for 4-class requests (``ps4``, ``4class``, ``4``) or
        ``("full", "extended")`` for 6-class requests (``full``, ``extended``, ``6class``, ``6``).
    """
    raw = str(scheme or FULL_SCHEME_LABEL).strip().lower()
    if raw in ("ps4", FOUR_CLASS_SCHEME, "4"):
        return PS4_SCHEME_LABEL, FOUR_CLASS_SCHEME
    if raw in ("full", EXTENDED_CLASS_SCHEME, "6class", "6"):
        return FULL_SCHEME_LABEL, EXTENDED_CLASS_SCHEME
    raise ValueError(
        f"Unsupported classification scheme {scheme!r}. Expected 'ps4' or 'full' "
        f"(aliases '4class', 'extended')."
    )


def confidence_to_status_tier(mean_confidence: float, is_fallback: bool = False) -> str:
    """Map polygon confidence and fallback state to shared UI badge status tiers."""
    if mean_confidence < 0.50:
        return "fail"
    if is_fallback or mean_confidence < 0.72:
        return "soft_flag"
    return "pass"


@dataclass
class ClassificationConfig:
    """Configuration parameters for standalone land cover vector classification."""

    scheme: str = FULL_SCHEME_LABEL
    mmu_ha: float = DEFAULT_MMU_HA
    simplify_tolerance_m: float = DEFAULT_SIMPLIFY_TOLERANCE_M
    uncertainty_threshold: float = 0.35
    model_version: str = DEFAULT_MODEL_VERSION
    acquisition_date: str = "2025-02-14"
    source_scene_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        public_scheme, internal_scheme = normalize_classify_scheme(self.scheme)
        return canonicalize(
            {
                "scheme": public_scheme,
                "internal_scheme": internal_scheme,
                "mmu_ha": float(self.mmu_ha),
                "mmu_m2": float(self.mmu_ha) * 10_000.0,
                "mmu_approx_pixels_10m": int(round(float(self.mmu_ha) * 100.0)),
                "simplify_tolerance_m": float(self.simplify_tolerance_m),
                "uncertainty_threshold": float(self.uncertainty_threshold),
                "model_version": self.model_version,
                "acquisition_date": self.acquisition_date,
                "source_scene_ids": list(self.source_scene_ids),
            }
        )


@dataclass
class ClassifiedPolygonRecord:
    """Metadata record for a single MMU-filtered, simplified land cover polygon."""

    polygon_id: str
    class_id: int
    class_name: str
    area_ha: float
    area_m2: float
    mean_confidence: float
    confidence_tier: str
    source_scene_ids: list[str]
    model_version: str
    acquisition_date: str
    scheme: str
    prediction_source: str
    is_fallback: bool

    def to_properties(self) -> dict[str, Any]:
        return canonicalize(
            {
                "polygon_id": self.polygon_id,
                "class_id": self.class_id,
                "class": self.class_name,
                "class_name": self.class_name,
                "area_ha": self.area_ha,
                "area_m2": self.area_m2,
                "mean_confidence": self.mean_confidence,
                "confidence_tier": self.confidence_tier,
                "source_scene_ids": list(self.source_scene_ids),
                "model_version": self.model_version,
                "acquisition_date": self.acquisition_date,
                "scheme": self.scheme,
                "prediction_source": self.prediction_source,
                "is_fallback": self.is_fallback,
            }
        )


@dataclass
class ClassificationSummary:
    """Aggregated statistics across a classified GeoJSON vector output."""

    scheme: str
    internal_scheme: str
    class_names: tuple[str, ...]
    total_area_ha: float
    polygon_count: int
    mmu_ha: float
    mmu_filtered_count: int
    mmu_filtered_area_ha: float
    simplify_tolerance_m: float
    mean_confidence: float
    dominant_class: str | None
    class_breakdown: list[dict[str, Any]]
    acquisition_date: str
    source_scene_ids: list[str]
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "scheme": self.scheme,
                "internal_scheme": self.internal_scheme,
                "class_names": list(self.class_names),
                "total_area_ha": self.total_area_ha,
                "polygon_count": self.polygon_count,
                "mmu_ha": self.mmu_ha,
                "mmu_approx_pixels_10m": int(round(self.mmu_ha * 100.0)),
                "mmu_filtered_count": self.mmu_filtered_count,
                "mmu_filtered_area_ha": self.mmu_filtered_area_ha,
                "simplify_tolerance_m": self.simplify_tolerance_m,
                "mean_confidence": self.mean_confidence,
                "dominant_class": self.dominant_class,
                "class_breakdown": self.class_breakdown,
                "acquisition_date": self.acquisition_date,
                "source_scene_ids": list(self.source_scene_ids),
                "model_version": self.model_version,
            }
        )


__all__ = [
    "ClassificationConfig",
    "ClassificationSummary",
    "ClassifiedPolygonRecord",
    "DEFAULT_MMU_HA",
    "DEFAULT_MODEL_VERSION",
    "DEFAULT_SIMPLIFY_TOLERANCE_M",
    "EXTENDED_CLASS_SCHEME",
    "FOUR_CLASS_SCHEME",
    "FULL_SCHEME_LABEL",
    "PS4_SCHEME_LABEL",
    "ProvenanceMetadata",
    "UNCERTAIN_CLASS_NAME",
    "build_reproducibility_manifest",
    "canonicalize",
    "compute_manifest_hash",
    "confidence_to_status_tier",
    "get_class_names",
    "normalize_class_label",
    "normalize_classify_scheme",
]
