"""Feature 3: Telecom, Power Grid & Renewable Site Feasibility for TerraMind-Sentinel2.

Public API
----------
Land Cover Layer:
    LandCoverClassifierHead, LandCoverMap, LandCoverMapper, LandCoverSummary,
    compute_ndvi_from_sentinel2

Sub-module A (Telecom RF Clutter & Attenuation):
    TelecomRFConfig, TelecomLinkAssessment, TelecomScreeningReport,
    evaluate_telecom_links, map_land_cover_to_clutter,
    estimate_itu_p833_vegetation_loss_db

Sub-module B (Transmission Corridor Vegetation Encroachment):
    TransmissionCorridorConfig, CorridorSpanAssessment, TransmissionScreeningReport,
    evaluate_transmission_corridors

Sub-module C (Solar & Utility Site Screening):
    SolarScreeningConfig, SolarParcelAssessment, SolarScreeningReport,
    screen_solar_sites

Unified Pipeline & Determinism:
    run_site_feasibility_pipeline, SiteFeasibilityPipelineResult,
    compute_manifest_hash, build_reproducibility_manifest
"""

from .geometry_utils import (
    ValidatedGeometry,
    compute_slope_degrees,
    save_geojson,
    validate_and_repair_geometry,
)
from .land_cover import (
    LandCoverClassifierHead,
    LandCoverMap,
    LandCoverMapper,
    LandCoverSummary,
    compute_ndvi_from_sentinel2,
)
from .pipeline import (
    SiteFeasibilityPipelineResult,
    run_site_feasibility_pipeline,
)
from .schemas import (
    DEFAULT_CLASS_CANOPY_HEIGHT_M,
    EXTENDED_CLASS_NAMES,
    EXTENDED_CLASS_SCHEME,
    FOUR_CLASS_NAMES,
    FOUR_CLASS_SCHEME,
    ProvenanceMetadata,
    build_reproducibility_manifest,
    compute_manifest_hash,
    get_class_names,
)
from .solar_screening import (
    FactorScore,
    SolarParcelAssessment,
    SolarScreeningConfig,
    SolarScreeningReport,
    screen_solar_sites,
)
from .telecom_rf import (
    CLUTTER_CATEGORIES,
    PRE_SCREENING_DISCLAIMER,
    TelecomLinkAssessment,
    TelecomRFConfig,
    TelecomScreeningReport,
    estimate_itu_p833_vegetation_loss_db,
    evaluate_telecom_links,
    map_land_cover_to_clutter,
)
from .transmission import (
    SCREENING_SCOPE_NOTE,
    CorridorSpanAssessment,
    TransmissionCorridorConfig,
    TransmissionScreeningReport,
    evaluate_transmission_corridors,
)

__all__ = [
    # Schemas & determinism
    "FOUR_CLASS_SCHEME",
    "EXTENDED_CLASS_SCHEME",
    "FOUR_CLASS_NAMES",
    "EXTENDED_CLASS_NAMES",
    "DEFAULT_CLASS_CANOPY_HEIGHT_M",
    "ProvenanceMetadata",
    "get_class_names",
    "compute_manifest_hash",
    "build_reproducibility_manifest",
    # Geometry
    "ValidatedGeometry",
    "validate_and_repair_geometry",
    "compute_slope_degrees",
    "save_geojson",
    # Land cover layer
    "LandCoverClassifierHead",
    "LandCoverMap",
    "LandCoverMapper",
    "LandCoverSummary",
    "compute_ndvi_from_sentinel2",
    # Telecom RF
    "CLUTTER_CATEGORIES",
    "PRE_SCREENING_DISCLAIMER",
    "TelecomRFConfig",
    "TelecomLinkAssessment",
    "TelecomScreeningReport",
    "map_land_cover_to_clutter",
    "estimate_itu_p833_vegetation_loss_db",
    "evaluate_telecom_links",
    # Transmission corridor
    "SCREENING_SCOPE_NOTE",
    "TransmissionCorridorConfig",
    "CorridorSpanAssessment",
    "TransmissionScreeningReport",
    "evaluate_transmission_corridors",
    # Solar site screening
    "FactorScore",
    "SolarScreeningConfig",
    "SolarParcelAssessment",
    "SolarScreeningReport",
    "screen_solar_sites",
    # Pipeline
    "SiteFeasibilityPipelineResult",
    "run_site_feasibility_pipeline",
]
