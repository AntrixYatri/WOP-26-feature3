"""Lightweight FastAPI service layer for Feature 3 site-feasibility screening.

Endpoints
---------
GET  /                         Minimal self-contained Feature 3 map & report viewer
GET  /health                   Environment & pre-cached demo readiness check
GET  /v1/feasibility/demo      Instantaneous pre-computed outputs from outputs/feature3_demo/
POST /v1/feasibility/corridor  Run Telecom RF, Transmission Corridor, and/or Solar screening

Start locally
-------------
    .venv\\Scripts\\python.exe -m uvicorn api.app:app --reload --port 8000
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from site_feasibility import (
    EXTENDED_CLASS_SCHEME,
    SolarScreeningConfig,
    TelecomRFConfig,
    TransmissionCorridorConfig,
    run_site_feasibility_pipeline,
)
from site_feasibility.schemas import canonicalize, normalize_scheme_name

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEMO_DIR = REPO_ROOT / "outputs" / "feature3_demo"
DEFAULT_KARNATAKA_DIR = REPO_ROOT / "outputs" / "karnataka_scenario"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "outputs" / "demo_weights"
DEFAULT_SAMPLE_EMBEDDINGS = REPO_ROOT / "sample_outputs" / "River_2_embeddings.npy"
VIEWER_HTML_PATH = REPO_ROOT / "viewer" / "index.html"


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class CorridorFeasibilityRequest(BaseModel):
    """Request payload for ``POST /v1/feasibility/corridor``."""

    scheme: str = Field(default=EXTENDED_CLASS_SCHEME, description="Land cover scheme: '4class' or 'extended'.")
    offline: bool = Field(
        default=True,
        description="When True (default), avoids live TerraMind backbone loading and runs fast deterministic mode.",
    )
    backbone_device: str | None = Field(
        default=None,
        description="Compute device ('auto', 'cuda', 'cpu') when offline=False and raster_path is set.",
    )
    raster_path: str | None = Field(default=None, description="Optional path to a Sentinel-2 GeoTIFF.")
    embeddings_path: str | None = Field(
        default=None,
        description="Optional path to TerraMind patch embeddings .npy file.",
    )
    classified_raster_path: str | None = Field(
        default=None,
        description="Optional path to a pre-classified land cover GeoTIFF from an upstream classify module.",
    )
    classified_geojson: dict[str, Any] | list[Any] | None = Field(
        default=None,
        description="Optional pre-classified GeoJSON FeatureCollection/Features.",
    )
    class_id_mapping: dict[int, str] | None = Field(
        default=None,
        description="Optional integer-to-class-name mapping for pre-classified inputs (supports 'ps4', 'extended', 'uncertain').",
    )
    input_crs: str | None = Field(
        default=None,
        description="Optional CRS of input vector geometries (e.g. 'EPSG:4326'); auto-reprojected to raster CRS.",
    )
    export_wgs84: bool = Field(
        default=False,
        description="When True, reprojects output GeoJSON layers to RFC-7946 EPSG:4326.",
    )
    scene_ids: list[str] | None = Field(default=None, description="Optional upstream Sentinel-2 scene IDs for provenance.")
    model_version: str | None = Field(default=None, description="Optional upstream classifier/model version.")
    input_hashes: dict[str, str] | None = Field(default=None, description="Optional upstream input/boundary hashes.")
    upstream_provenance: dict[str, Any] | None = Field(default=None, description="Optional upstream provenance dict.")
    weights_path: str | None = Field(
        default=None,
        description="Optional path to saved LandCoverClassifierHead weights (.npz/.pkl/.pt).",
    )
    use_demo_weights: bool = Field(
        default=False,
        description="If True and weights_path is omitted, load outputs/demo_weights/land_cover_head_<scheme>.npz if present.",
    )
    canopy_height_path: str | None = Field(default=None, description="Optional canopy height GeoTIFF.")
    dem_path: str | None = Field(default=None, description="Optional DEM GeoTIFF for terrain slope.")
    irradiance_path: str | None = Field(default=None, description="Optional solar irradiance (GHI) GeoTIFF.")
    links: list[Any] | None = Field(default=None, description="Candidate telecom links (GeoJSON Features or {link_id, site_id, tx, rx}).")
    corridors: list[Any] | None = Field(default=None, description="Transmission corridor polylines (GeoJSON Features or {corridor_id, geometry}).")
    parcels: list[Any] | None = Field(default=None, description="Candidate solar parcels (GeoJSON Features or {parcel_id, geometry}).")
    protected_areas: list[Any] | None = Field(default=None, description="Optional protected area GeoJSON polygons.")
    water_bodies: list[Any] | None = Field(default=None, description="Optional water body GeoJSON polygons.")
    roads: list[Any] | None = Field(default=None, description="Optional road GeoJSON geometries.")
    substations: list[Any] | None = Field(default=None, description="Optional substation GeoJSON geometries.")
    telecom_config: dict[str, Any] | None = Field(default=None, description="Optional TelecomRFConfig overrides.")
    transmission_config: dict[str, Any] | None = Field(default=None, description="Optional TransmissionCorridorConfig overrides.")
    solar_config: dict[str, Any] | None = Field(default=None, description="Optional SolarScreeningConfig overrides.")
    include_land_cover_geojson: bool = Field(default=False, description="Include vectorized land cover GeoJSON in response.")


def _resolve_path(raw: str | None) -> Path | None:
    if raw is None:
        return None
    p = Path(raw)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def create_app(
    demo_dir: Path = DEFAULT_DEMO_DIR,
    karnataka_dir: Path = DEFAULT_KARNATAKA_DIR,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    sample_embeddings: Path = DEFAULT_SAMPLE_EMBEDDINGS,
    viewer_path: Path = VIEWER_HTML_PATH,
) -> FastAPI:
    """Create and configure the Feature 3 FastAPI application."""
    application = FastAPI(
        title="TerraMind-Sentinel2 Feature 3 Site Feasibility API",
        version="0.1.0",
        description=(
            "Pre-screening API for Telecom RF clutter/attenuation, Transmission "
            "Corridor vegetation encroachment, and Solar & Utility site screening."
        ),
    )

    @application.get("/", include_in_schema=False)
    def serve_viewer():
        if not viewer_path.exists():
            raise HTTPException(status_code=404, detail="Demo viewer HTML not found.")
        return FileResponse(viewer_path, media_type="text/html")

    @application.get("/health")
    def health() -> dict[str, Any]:
        demo_report = demo_dir / "demo_report.json"
        fitted_dir = demo_dir / "fitted"
        demo_geojsons_ok = all(
            (fitted_dir / name).exists()
            for name in (
                "land_cover.geojson",
                "telecom_links.geojson",
                "transmission_spans.geojson",
                "solar_parcels.geojson",
            )
        )
        karnataka_ok = (karnataka_dir / "karnataka_report.json").exists() and all(
            (karnataka_dir / name).exists()
            for name in (
                "land_cover.geojson",
                "telecom_links.geojson",
                "transmission_spans.geojson",
                "solar_parcels.geojson",
            )
        )
        demo_weights_ok = (weights_dir / "land_cover_head_extended.npz").exists()
        return {
            "status": "ok",
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
            "demo_cache_ready": demo_report.exists() and demo_geojsons_ok,
            "karnataka_scenario_ready": karnataka_ok,
            "demo_weights_ready": demo_weights_ok,
            "sample_embeddings_ready": sample_embeddings.exists(),
            "terramind_available": importlib.util.find_spec("terratorch") is not None,
            "viewer_ready": viewer_path.exists(),
        }

    @application.get("/v1/feasibility/demo")
    def get_cached_demo(
        scenario: str = Query(default="default", pattern="^(default|karnataka)$"),
        mode: str = Query(default="fitted", pattern="^(fitted|fallback)$"),
    ) -> dict[str, Any]:
        if scenario == "karnataka":
            k_report_path = karnataka_dir / "karnataka_report.json"
            if not k_report_path.exists():
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Karnataka scenario artifacts not found. Run 'python run_karnataka_scenario.py' "
                        "to generate outputs/karnataka_scenario/."
                    ),
                )
            k_report = _load_json_if_exists(k_report_path) or {}
            return {
                "scenario": "karnataka",
                "mode": "fitted",
                "cached": True,
                "demo_report": k_report,
                "summary": _load_json_if_exists(karnataka_dir / "summary.json"),
                "canopy_height_sensitivity_check": k_report.get("canopy_height_sensitivity_check"),
                "layers": {
                    "land_cover": _load_json_if_exists(karnataka_dir / "land_cover.geojson"),
                    "telecom_links": _load_json_if_exists(karnataka_dir / "telecom_links.geojson"),
                    "transmission_spans": _load_json_if_exists(karnataka_dir / "transmission_spans.geojson"),
                    "solar_parcels": _load_json_if_exists(karnataka_dir / "solar_parcels.geojson"),
                },
            }

        report_path = demo_dir / "demo_report.json"
        if not report_path.exists():
            raise HTTPException(
                status_code=404,
                detail=(
                    "Cached demo artifacts not found. Run 'python run_feature3_demo.py' "
                    "to generate outputs/feature3_demo/."
                ),
            )
        report = _load_json_if_exists(report_path) or {}
        mode_dir = demo_dir / mode
        return {
            "scenario": "default",
            "mode": mode,
            "cached": True,
            "demo_report": report,
            "summary": _load_json_if_exists(mode_dir / "summary.json"),
            "layers": {
                "land_cover": _load_json_if_exists(mode_dir / "land_cover.geojson"),
                "telecom_links": _load_json_if_exists(mode_dir / "telecom_links.geojson"),
                "transmission_spans": _load_json_if_exists(mode_dir / "transmission_spans.geojson"),
                "solar_parcels": _load_json_if_exists(mode_dir / "solar_parcels.geojson"),
            },
        }

    @application.post("/v1/feasibility/corridor")
    def run_corridor_feasibility(req: CorridorFeasibilityRequest) -> dict[str, Any]:
        try:
            scheme = normalize_scheme_name(req.scheme)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.links is None and req.corridors is None and req.parcels is None:
            raise HTTPException(
                status_code=400,
                detail="Provide at least one of 'links', 'corridors', or 'parcels'.",
            )

        raster_path = _resolve_path(req.raster_path)
        embeddings_path = _resolve_path(req.embeddings_path)
        classified_raster_path = _resolve_path(req.classified_raster_path)
        weights_path = _resolve_path(req.weights_path)
        canopy_path = _resolve_path(req.canopy_height_path)
        dem_path = _resolve_path(req.dem_path)
        irradiance_path = _resolve_path(req.irradiance_path)

        # Validate explicitly supplied file paths
        for label, path in (
            ("raster_path", raster_path),
            ("embeddings_path", embeddings_path),
            ("classified_raster_path", classified_raster_path),
            ("canopy_height_path", canopy_path),
            ("dem_path", dem_path),
            ("irradiance_path", irradiance_path),
        ):
            if path is not None and not path.exists():
                raise HTTPException(status_code=404, detail=f"{label} not found: {path}")

        # Default to bundled River_2 embeddings if no land-cover input source was specified
        if (
            raster_path is None
            and embeddings_path is None
            and classified_raster_path is None
            and req.classified_geojson is None
        ):
            if sample_embeddings.exists():
                embeddings_path = sample_embeddings
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Provide 'raster_path', 'embeddings_path', 'classified_raster_path', or 'classified_geojson'.",
                )

        if weights_path is None and req.use_demo_weights:
            candidate = weights_dir / f"land_cover_head_{scheme}.npz"
            if candidate.exists():
                weights_path = candidate

        try:
            telecom_cfg = TelecomRFConfig(**req.telecom_config) if req.telecom_config else None
            tx_cfg = TransmissionCorridorConfig(**req.transmission_config) if req.transmission_config else None
            solar_cfg = SolarScreeningConfig(**req.solar_config) if req.solar_config else None
        except TypeError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid config parameter: {exc}") from exc

        try:
            result = run_site_feasibility_pipeline(
                raster_path=raster_path,
                embeddings=embeddings_path,
                classified_raster=classified_raster_path,
                classified_geojson=req.classified_geojson,
                class_id_mapping=req.class_id_mapping,
                scheme=scheme,
                weights_path=weights_path,
                use_terramind_backbone=(not req.offline and raster_path is not None),
                backbone_device=req.backbone_device,
                input_crs=req.input_crs,
                export_wgs84=req.export_wgs84,
                scene_ids=req.scene_ids,
                model_version=req.model_version,
                input_hashes=req.input_hashes,
                upstream_provenance=req.upstream_provenance,
                links=req.links,
                corridors=req.corridors,
                parcels=req.parcels,
                canopy_height_raster=canopy_path,
                dem_raster=dem_path,
                protected_areas=req.protected_areas,
                water_bodies=req.water_bodies,
                irradiance_raster=irradiance_path,
                roads=req.roads,
                substations=req.substations,
                telecom_config=telecom_cfg,
                transmission_config=tx_cfg,
                solar_config=solar_cfg,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Feasibility screening failed: {exc}") from exc

        crs_str = str(result.land_cover_map.crs) if result.land_cover_map.crs is not None else None
        response: dict[str, Any] = {
            "provenance": result.land_cover_map.provenance.to_dict(),
            "manifest": result.manifest,
            "telecom": (
                {
                    "summary": result.telecom_report.coverage_risk_summary,
                    "alternate_site_ranking": result.telecom_report.alternate_site_ranking,
                    "links": [lnk.to_dict() for lnk in result.telecom_report.links],
                    "geojson": result.telecom_report.to_geojson(crs_name=crs_str, to_wgs84=req.export_wgs84),
                }
                if result.telecom_report is not None
                else None
            ),
            "transmission": (
                {
                    "summary": result.transmission_report.summary,
                    "spans": [s.to_dict() for s in result.transmission_report.spans],
                    "geojson": result.transmission_report.to_geojson(crs_name=crs_str, to_wgs84=req.export_wgs84),
                }
                if result.transmission_report is not None
                else None
            ),
            "solar": (
                {
                    "summary": result.solar_report.summary,
                    "parcels": [p.to_dict() for p in result.solar_report.parcels],
                    "geojson": result.solar_report.to_geojson(crs_name=crs_str, to_wgs84=req.export_wgs84),
                }
                if result.solar_report is not None
                else None
            ),
            "land_cover_geojson": (
                result.land_cover_map.to_geojson(to_wgs84=req.export_wgs84) if req.include_land_cover_geojson else None
            ),
        }
        return canonicalize(response)

    return application


app = create_app()
