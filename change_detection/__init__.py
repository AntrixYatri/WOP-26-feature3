"""Module 2: Multi-Date Land Cover Change Detection (`/v1/change`)."""

from .detector import compute_multi_date_changes
from .pipeline import (
    ChangeDetectionPipelineResult,
    build_change_demo_cache,
    run_change_detection_pipeline,
)
from .schemas import (
    BFAST_PERSISTENCE_LIMITATION,
    DEFAULT_CHANGE_MMU_HA,
    DEFAULT_CHANGE_SIMPLIFY_M,
    DEFAULT_MIN_PERSISTENCE_OBS,
    ChangeDetectionConfig,
    ChangePolygonRecord,
    classify_transition,
)

__all__ = [
    "BFAST_PERSISTENCE_LIMITATION",
    "ChangeDetectionConfig",
    "ChangeDetectionPipelineResult",
    "ChangePolygonRecord",
    "DEFAULT_CHANGE_MMU_HA",
    "DEFAULT_CHANGE_SIMPLIFY_M",
    "DEFAULT_MIN_PERSISTENCE_OBS",
    "build_change_demo_cache",
    "classify_transition",
    "compute_multi_date_changes",
    "run_change_detection_pipeline",
]
