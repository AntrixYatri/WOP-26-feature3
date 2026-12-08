"""FastAPI router for Module 2: Multi-Date Change Detection (`/v1/change`).

Endpoints
---------
GET  /v1/change/demo   Instantaneous pre-cached multi-date transitions, persistence stats & GeoJSON
POST /v1/change        Evaluate land cover transitions, persistence, and significant change polygons
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field

from change_detection import (
    BFAST_PERSISTENCE_LIMITATION,
    DEFAULT_CHANGE_MMU_HA,
    DEFAULT_CHANGE_SIMPLIFY_M,
    DEFAULT_MIN_PERSISTENCE_OBS,
    build_change_demo_cache,
    run_change_detection_pipeline,
)
from land_cover_classification import normalize_classify_scheme
from site_feasibility.geometry_utils import build_geojson_feature_collection, parse_geometry
from site_feasibility.schemas import canonicalize


class DateRangeSpec(BaseModel):
    """Date range window ``[start_date, end_date]`` for multi-date scene selection."""

    start_date: str = Field(..., description="ISO-8601 start date (YYYY-MM-DD).")
    end_date: str = Field(..., description="ISO-8601 end date (YYYY-MM-DD).")


class ObservationSceneSpec(BaseModel):
    """Explicit dated scene input (Sentinel-2 GeoTIFF path or pre-classified GeoJSON)."""

    date: str = Field(..., description="ISO-8601 observation date (YYYY-MM-DD).")
    raster_path: str | None = Field(default=None, description="Optional path to a Sentinel-2 GeoTIFF.")
    classified_raster_path: str | None = Field(default=None, description="Optional pre-classified land cover GeoTIFF.")
    classified_geojson: dict[str, Any] | list[Any] | None = Field(
        default=None,
        description="Optional pre-classified GeoJSON output from Module 1 (/v1/classify).",
    )
    crs: str | None = Field(default=None, description="Optional CRS when supplying classified_geojson.")
    scene_ids: list[str] | None = Field(default=None, description="Optional Sentinel-2 scene IDs.")


class ChangeDetectionRequest(BaseModel):
    """Request payload for ``POST /v1/change``."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "scheme": "full",
                "boundary": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [76.851, 14.008],
                            [76.862, 14.008],
                            [76.862, 14.017],
                            [76.851, 14.017],
                            [76.851, 14.008],
                        ]
                    ],
                },
                "boundary_crs": "EPSG:4326",
                "before_date_range": {"start_date": "2024-01-15", "end_date": "2024-02-10"},
                "after_date_range": {"start_date": "2025-01-20", "end_date": "2025-02-14"},
                "confirmation_date_range": {"start_date": "2024-09-01", "end_date": "2024-09-18"},
                "mmu_ha": 0.25,
                "simplify_tolerance_m": 10.0,
                "min_persistence_observations": 2,
                "suppress_transient_spikes": True,
                "use_demo_weights": True,
                "export_wgs84": True,
            }
        }
    )

    scheme: str = Field(default="full", description="Class scheme: 'ps4' (4-class) or 'full' (6-class extended).")
    boundary: dict[str, Any] | None = Field(
        default=None,
        description="AOI boundary GeoJSON Polygon or Feature.",
    )
    boundary_crs: str = Field(default="EPSG:4326", description="CRS of boundary geometry (default EPSG:4326).")
    before_date_range: DateRangeSpec | None = Field(default=None, description="Baseline T0 date range.")
    after_date_range: DateRangeSpec | None = Field(default=None, description="Target Tk date range.")
    confirmation_date_range: DateRangeSpec | None = Field(
        default=None,
        description="Optional intermediate/confirmation date window for >=2 post-baseline persistence verification.",
    )
    observations: list[ObservationSceneSpec] | None = Field(
        default=None,
        description="Optional explicit sequence of >=2 dated observations (GeoTIFFs or /v1/classify GeoJSONs).",
    )
    auto_midpoint_persistence_check: bool = Field(
        default=True,
        description="When True in AOI date-range mode, includes a midpoint observation to suppress single-date spikes.",
    )
    mmu_ha: float = Field(default=DEFAULT_CHANGE_MMU_HA, ge=0.0, description="Minimum Mapping Unit in hectares.")
    simplify_tolerance_m: float = Field(
        default=DEFAULT_CHANGE_SIMPLIFY_M,
        ge=0.0,
        description="Douglas-Peucker simplification tolerance in meters.",
    )
    min_persistence_observations: int = Field(
        default=DEFAULT_MIN_PERSISTENCE_OBS,
        ge=1,
        description="Minimum post-baseline observations required to confirm a persistent transition.",
    )
    suppress_transient_spikes: bool = Field(
        default=True,
        description="Suppress single-date transient spikes when >=3 total observations are evaluated.",
    )
    offline: bool = Field(default=True, description="Run deterministic offline classification when True.")
    use_demo_weights: bool = Field(default=True, description="Use fitted demo classifier weights when available.")
    export_wgs84: bool = Field(default=False, description="Reproject output GeoJSON layers to EPSG:4326.")


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _reproject_fc_wgs84(fc: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(fc, dict) or fc.get("type") != "FeatureCollection":
        return fc
    src_crs = fc.get("crs", {}).get("properties", {}).get("name")
    if not src_crs or str(src_crs).upper() == "EPSG:4326":
        return fc
    pairs = [
        (parse_geometry(f["geometry"]) if f.get("geometry") else None, dict(f.get("properties") or {}))
        for f in fc.get("features", [])
    ]
    out_fc = build_geojson_feature_collection(pairs, crs_name=str(src_crs), to_wgs84=True)
    if "metadata" in fc:
        out_fc["metadata"] = fc["metadata"]
    return canonicalize(out_fc)


def create_change_router(
    *,
    repo_root: Path,
    change_demo_dir: Path,
    weights_dir: Path,
    samples_dir: Path,
    river_embeddings_path: Path,
) -> APIRouter:
    """Create the ``/v1/change`` router for Module 2."""
    router = APIRouter(prefix="/v1/change", tags=["Module 2: Multi-Date Change Detection"])

    def _resolve_repo_path(raw: str | None) -> Path | None:
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_absolute() else (repo_root / p).resolve()

    @router.get("/demo")
    def get_change_demo(
        scheme: str = Query(default="full", description="Class scheme: 'ps4' (4-class) or 'full' (6-class)."),
        export_wgs84: bool = Query(default=False, description="Reproject GeoJSON layers to EPSG:4326."),
    ) -> dict[str, Any]:
        try:
            public_scheme, _ = normalize_classify_scheme(scheme)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        scen_dir = change_demo_dir / f"karnataka_{public_scheme}"
        if not (scen_dir / "summary.json").exists():
            build_change_demo_cache(output_dir=change_demo_dir, weights_dir=weights_dir)

        summary_doc = _load_json(scen_dir / "summary.json")
        raw_layers = {
            "change_polygons": _load_json(scen_dir / "change_polygons.geojson"),
            "before_land_cover": _load_json(scen_dir / "before_land_cover.geojson"),
            "after_land_cover": _load_json(scen_dir / "after_land_cover.geojson"),
            "aoi_boundary": _load_json(scen_dir / "aoi_boundary.geojson"),
        }
        if summary_doc is None or raw_layers["change_polygons"] is None:
            raise HTTPException(
                status_code=404,
                detail="Change detection demo cache not found. Run 'python -m change_detection.pipeline'.",
            )

        native_crs = (
            summary_doc.get("native_crs")
            or raw_layers["change_polygons"].get("crs", {}).get("properties", {}).get("name")
        )
        layers = (
            {k: _reproject_fc_wgs84(v) for k, v in raw_layers.items()}
            if export_wgs84
            else raw_layers
        )
        return {
            **summary_doc,
            "cached": True,
            "methodology_note": BFAST_PERSISTENCE_LIMITATION,
            "native_crs": native_crs,
            "output_crs": "EPSG:4326" if export_wgs84 else native_crs,
            "layers": layers,
        }

    @router.post("")
    def detect_multi_date_change(
        req: ChangeDetectionRequest,
        scheme: str | None = Query(
            default=None,
            description="Optional query override for scheme ('ps4' or 'full').",
        ),
    ) -> dict[str, Any]:
        eff_scheme = scheme or req.scheme
        try:
            public_scheme, _ = normalize_classify_scheme(eff_scheme)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.observations is None and req.boundary is None:
            raise HTTPException(
                status_code=400,
                detail="Provide either 'boundary' (+ before_date_range / after_date_range) or 'observations' (>=2 scenes).",
            )
        if req.observations is not None and len(req.observations) < 2:
            raise HTTPException(status_code=400, detail="Provide at least 2 dated items in 'observations'.")

        resolved_obs: list[dict[str, Any]] | None = None
        if req.observations is not None:
            resolved_obs = []
            for item in req.observations:
                entry = item.model_dump()
                for path_key in ("raster_path", "classified_raster_path"):
                    if entry.get(path_key):
                        rp = _resolve_repo_path(entry[path_key])
                        if rp is not None and not rp.exists():
                            raise HTTPException(status_code=404, detail=f"{path_key} not found: {rp}")
                        entry[path_key] = rp
                resolved_obs.append(entry)

        try:
            result = run_change_detection_pipeline(
                boundary=req.boundary,
                boundary_crs=req.boundary_crs,
                before_date_range=req.before_date_range.model_dump() if req.before_date_range else None,
                after_date_range=req.after_date_range.model_dump() if req.after_date_range else None,
                confirmation_date_range=(
                    req.confirmation_date_range.model_dump() if req.confirmation_date_range else None
                ),
                observations=resolved_obs,
                auto_midpoint_persistence_check=req.auto_midpoint_persistence_check,
                scheme=public_scheme,
                mmu_ha=req.mmu_ha,
                simplify_tolerance_m=req.simplify_tolerance_m,
                min_persistence_observations=req.min_persistence_observations,
                suppress_transient_spikes=req.suppress_transient_spikes,
                use_demo_weights=req.use_demo_weights,
                weights_dir=weights_dir,
                samples_dir=samples_dir,
                river_embeddings_path=river_embeddings_path,
                use_terramind_backbone=(not req.offline),
                export_wgs84=req.export_wgs84,
            )
            return result.to_api_response()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Change detection failed: {exc}") from exc

    return router
