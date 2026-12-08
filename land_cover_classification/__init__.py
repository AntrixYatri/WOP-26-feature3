"""Module 1: Standalone Sentinel-2 Land Cover Classification (`/v1/classify`)."""

from .pipeline import (
    ClassificationPipelineResult,
    build_classify_demo_cache,
    run_classification_pipeline,
)
from .schemas import (
    DEFAULT_MMU_HA,
    DEFAULT_MODEL_VERSION,
    DEFAULT_SIMPLIFY_TOLERANCE_M,
    FULL_SCHEME_LABEL,
    PS4_SCHEME_LABEL,
    ClassificationConfig,
    ClassificationSummary,
    ClassifiedPolygonRecord,
    normalize_classify_scheme,
)
from .vectorizer import vectorize_land_cover_map

__all__ = [
    "ClassificationConfig",
    "ClassificationPipelineResult",
    "ClassificationSummary",
    "ClassifiedPolygonRecord",
    "DEFAULT_MMU_HA",
    "DEFAULT_MODEL_VERSION",
    "DEFAULT_SIMPLIFY_TOLERANCE_M",
    "FULL_SCHEME_LABEL",
    "PS4_SCHEME_LABEL",
    "build_classify_demo_cache",
    "normalize_classify_scheme",
    "run_classification_pipeline",
    "vectorize_land_cover_map",
]
