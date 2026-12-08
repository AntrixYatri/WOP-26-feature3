"""Schemas, transition taxonomy, and persistence notes for Module 2 (`/v1/change`).

Designed as the shared multi-date change engine referenced in the TerraLedger
playbook (reusable across deforestation/mining alerts, CAMPA afforestation
audits, peri-urban expansion, and lake/wetland shrinkage monitoring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from land_cover_classification.schemas import (
    FULL_SCHEME_LABEL,
    PS4_SCHEME_LABEL,
    ProvenanceMetadata,
    build_reproducibility_manifest,
    canonicalize,
    normalize_classify_scheme,
)

DEFAULT_CHANGE_MMU_HA = 0.25  # 0.25 ha (~25 pixels at 10 m GSD) for localized encroachments
DEFAULT_CHANGE_SIMPLIFY_M = 10.0
DEFAULT_MIN_PERSISTENCE_OBS = 2

BFAST_PERSISTENCE_LIMITATION = (
    "Simplified multi-observation persistence check inspired by the playbook's BFAST/breakpoint "
    "guidance: flags a transition as confirmed_persistent only when it holds across >=2 "
    "post-baseline observations (suppressing single-date cloud or seasonal phenology spikes). "
    "Limitation: discrete multi-date state persistence only, not a full harmonic BFAST "
    "seasonal-trend decomposition."
)

# Curated transition taxonomy: (from_class, to_class) -> (category, severity, is_significant)
TRANSITION_RULES: dict[tuple[str, str], tuple[str, str, bool]] = {
    ("forest", "barren"): ("deforestation_or_mining", "critical", True),
    ("forest", "urban"): ("forest_to_builtup", "critical", True),
    ("forest", "agriculture"): ("forest_to_cropland", "critical", True),
    ("plantation", "barren"): ("plantation_clearing", "high", True),
    ("plantation", "urban"): ("plantation_to_builtup", "high", True),
    ("water", "barren"): ("lake_or_wetland_shrinkage", "high", True),
    ("water", "urban"): ("wetland_encroachment", "critical", True),
    ("water", "agriculture"): ("wetland_to_cropland", "high", True),
    ("agriculture", "urban"): ("peri_urban_conversion", "moderate", True),
    ("agriculture", "barren"): ("cropland_degradation_or_fallow", "soft_flag", True),
    ("barren", "urban"): ("greenfield_builtup", "moderate", False),
    ("barren", "forest"): ("campa_afforestation_gain", "pass", True),
    ("barren", "plantation"): ("campa_plantation_gain", "pass", True),
    ("agriculture", "forest"): ("agroforestry_regrowth", "pass", True),
    ("agriculture", "plantation"): ("orchard_or_plantation_shift", "pass", False),
}


def classify_transition(from_cls: str, to_cls: str) -> tuple[str, str, bool]:
    """Return ``(change_category, severity_badge, is_significant)`` for ``from_cls -> to_cls``."""
    rule = TRANSITION_RULES.get((from_cls, to_cls))
    if rule is not None:
        return rule
    if from_cls == to_cls:
        return ("unchanged", "info", False)
    return (f"{from_cls}_to_{to_cls}", "soft_flag", True)


@dataclass
class ChangeDetectionConfig:
    """Configuration for multi-date land cover transition & persistence analysis."""

    scheme: str = FULL_SCHEME_LABEL
    mmu_ha: float = DEFAULT_CHANGE_MMU_HA
    simplify_tolerance_m: float = DEFAULT_CHANGE_SIMPLIFY_M
    min_persistence_observations: int = DEFAULT_MIN_PERSISTENCE_OBS
    suppress_transient_spikes: bool = True

    def to_dict(self) -> dict[str, Any]:
        public_scheme, internal_scheme = normalize_classify_scheme(self.scheme)
        return canonicalize(
            {
                "scheme": public_scheme,
                "internal_scheme": internal_scheme,
                "mmu_ha": float(self.mmu_ha),
                "mmu_m2": float(self.mmu_ha) * 10_000.0,
                "simplify_tolerance_m": float(self.simplify_tolerance_m),
                "min_persistence_observations": int(self.min_persistence_observations),
                "suppress_transient_spikes": bool(self.suppress_transient_spikes),
            }
        )


@dataclass
class ChangePolygonRecord:
    """Single vectorized multi-date land cover transition polygon."""

    change_id: str
    from_class: str
    to_class: str
    transition: str
    transition_label: str
    change_category: str
    severity: str
    is_significant: bool
    area_ha: float
    area_m2: float
    mean_confidence: float
    before_date: str
    after_date: str
    persistence_status: str
    is_persistent: bool
    confirming_observations: int
    post_observations_evaluated: int

    def to_properties(self) -> dict[str, Any]:
        return canonicalize(
            {
                "change_id": self.change_id,
                "from_class": self.from_class,
                "to_class": self.to_class,
                "transition": self.transition,
                "transition_label": self.transition_label,
                "change_category": self.change_category,
                "severity": self.severity,
                "is_significant": self.is_significant,
                "area_ha": self.area_ha,
                "area_m2": self.area_m2,
                "mean_confidence": self.mean_confidence,
                "before_date": self.before_date,
                "after_date": self.after_date,
                "persistence_status": self.persistence_status,
                "is_persistent": self.is_persistent,
                "confirming_observations": self.confirming_observations,
                "post_observations_evaluated": self.post_observations_evaluated,
            }
        )


__all__ = [
    "BFAST_PERSISTENCE_LIMITATION",
    "ChangeDetectionConfig",
    "ChangePolygonRecord",
    "DEFAULT_CHANGE_MMU_HA",
    "DEFAULT_CHANGE_SIMPLIFY_M",
    "DEFAULT_MIN_PERSISTENCE_OBS",
    "FULL_SCHEME_LABEL",
    "PS4_SCHEME_LABEL",
    "ProvenanceMetadata",
    "TRANSITION_RULES",
    "build_reproducibility_manifest",
    "canonicalize",
    "classify_transition",
    "normalize_classify_scheme",
]
