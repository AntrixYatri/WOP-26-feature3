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

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from api.routers.change import create_change_router
from api.routers.classify import create_classify_router
from api.routers.integrations import IntegrationRegistry, create_integrations_router
from site_feasibility import (
    EXTENDED_CLASS_SCHEME,
    SolarScreeningConfig,
    TelecomRFConfig,
    TransmissionCorridorConfig,
    run_site_feasibility_pipeline,
)
from site_feasibility.geometry_utils import build_geojson_feature_collection, parse_geometry
from site_feasibility.schemas import canonicalize, normalize_scheme_name

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEMO_DIR = REPO_ROOT / "outputs" / "feature3_demo"
DEFAULT_KARNATAKA_DIR = REPO_ROOT / "outputs" / "karnataka_scenario"
DEFAULT_CLASSIFY_DEMO_DIR = REPO_ROOT / "outputs" / "classify_demo"
DEFAULT_CHANGE_DEMO_DIR = REPO_ROOT / "outputs" / "change_demo"
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "outputs" / "demo_weights"
DEFAULT_SAMPLE_EMBEDDINGS = REPO_ROOT / "sample_outputs" / "River_2_embeddings.npy"
FRONTEND_DIR = REPO_ROOT / "frontend"
DEFAULT_REAL_SAMPLES_DIR = REPO_ROOT / "sample_data" / "eurosat_sample"


def list_real_sample_tiles(samples_dir: Path) -> list[dict[str, Any]]:
    """List .tif tiles in *samples_dir* with basic metadata (empty list if absent)."""
    if not samples_dir.exists() or not samples_dir.is_dir():
        return []
    import rasterio

    tiles: list[dict[str, Any]] = []
    for p in sorted(samples_dir.glob("*.tif")) + sorted(samples_dir.glob("*.tiff")):
        entry: dict[str, Any] = {
            "name": p.name,
            "raster_path": p.relative_to(REPO_ROOT).as_posix() if p.is_relative_to(REPO_ROOT) else str(p),
            "size_kb": round(p.stat().st_size / 1024.0, 1),
        }
        try:
            with rasterio.open(p) as src:
                entry.update({"band_count": src.count, "width": src.width, "height": src.height, "crs": str(src.crs) if src.crs else None})
        except Exception as exc:  # unreadable file: still list it, flagged
            entry["error"] = f"Unreadable raster: {exc}"
        tiles.append(entry)
    return tiles


def build_auto_sample_geometries(raster_path: Path) -> dict[str, Any]:
    """Build one telecom link, corridor, and parcel centered within *raster_path* bounds (raster CRS)."""
    import rasterio
    from shapely.geometry import LineString, Polygon, mapping

    with rasterio.open(raster_path) as src:
        minx, miny, maxx, maxy = src.bounds
    cx, cy = (minx + maxx) / 2.0, (miny + maxy) / 2.0
    dx, dy = (maxx - minx) * 0.30, (maxy - miny) * 0.30
    line = mapping(LineString([(cx - dx, cy), (cx + dx, cy)]))
    poly = mapping(Polygon([(cx - dx, cy - dy), (cx + dx, cy - dy), (cx + dx, cy + dy), (cx - dx, cy + dy)]))
    stem = raster_path.stem
    return {
        "links": [{"link_id": f"{stem}_link", "site_id": f"{stem}_site", "geometry": line}],
        "corridors": [{"corridor_id": f"{stem}_corridor", "geometry": line}],
        "parcels": [{"parcel_id": f"{stem}_parcel", "geometry": poly}],
    }


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------

class CorridorFeasibilityRequest(BaseModel):
    """Request payload for ``POST /v1/feasibility/corridor``."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "scheme": "extended",
                "offline": True,
                "use_demo_weights": True,
                "include_land_cover_geojson": False,
                "links": [
                    {"link_id": "lnk_1", "site_id": "site_alpha", "tx": [10, 70], "rx": [130, 70]}
                ],
                "corridors": [
                    {
                        "corridor_id": "corr_1",
                        "geometry": {"type": "LineString", "coordinates": [[10, 70], [130, 70]]},
                    }
                ],
                "parcels": [
                    {
                        "parcel_id": "parcel_1",
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[20, 20], [120, 20], [120, 120], [20, 120], [20, 20]]],
                        },
                    }
                ],
            }
        }
    )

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
        examples=[{"0": "water", "1": "urban", "2": "forest", "3": "agriculture"}],
    )

    @field_validator("class_id_mapping", mode="before")
    @classmethod
    def _normalize_class_id_mapping(cls, value: Any) -> dict[int, str] | None:
        if value is None or value == {}:
            return None
        if not isinstance(value, dict):
            raise ValueError("class_id_mapping must be a JSON object mapping integer class IDs to class names.")
        normalized: dict[int, str] = {}
        for k, v in value.items():
            try:
                int_key = int(str(k).strip())
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"class_id_mapping keys must be integer class IDs (e.g. {{'0': 'water', '1': 'urban'}}), got {k!r}."
                ) from exc
            normalized[int_key] = str(v)
        return normalized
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
    auto_sample_geometries: bool = Field(
        default=False,
        description=(
            "If True and raster_path is set, any missing links/corridors/parcels are auto-generated "
            "inside the raster bounds (in raster CRS; input_crs is ignored for these)."
        ),
    )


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


def _detect_fc_crs(layers: dict[str, dict[str, Any] | None]) -> str | None:
    for fc in layers.values():
        if isinstance(fc, dict):
            crs_name = fc.get("crs", {}).get("properties", {}).get("name")
            if crs_name:
                return str(crs_name)
    return None


def _reproject_fc_to_wgs84(fc: dict[str, Any] | None) -> dict[str, Any] | None:
    """Reproject a cached GeoJSON FeatureCollection to RFC-7946 EPSG:4326 using geometry_utils."""
    if not isinstance(fc, dict) or fc.get("type") != "FeatureCollection":
        return fc
    src_crs = fc.get("crs", {}).get("properties", {}).get("name")
    if not src_crs or str(src_crs).upper() == "EPSG:4326":
        return fc
    pairs: list[tuple[Any, dict[str, Any]]] = []
    for feat in fc.get("features", []):
        geom_raw = feat.get("geometry")
        geom = parse_geometry(geom_raw) if geom_raw is not None else None
        pairs.append((geom, dict(feat.get("properties") or {})))
    out_fc = build_geojson_feature_collection(pairs, crs_name=str(src_crs), to_wgs84=True)
    if "metadata" in fc:
        out_fc["metadata"] = fc["metadata"]
    return canonicalize(out_fc)


def create_app(
    demo_dir: Path = DEFAULT_DEMO_DIR,
    karnataka_dir: Path = DEFAULT_KARNATAKA_DIR,
    classify_demo_dir: Path = DEFAULT_CLASSIFY_DEMO_DIR,
    change_demo_dir: Path = DEFAULT_CHANGE_DEMO_DIR,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    sample_embeddings: Path = DEFAULT_SAMPLE_EMBEDDINGS,
    real_samples_dir: Path = DEFAULT_REAL_SAMPLES_DIR,
    frontend_dir: Path = FRONTEND_DIR,
    enable_classify_router: bool = True,
    enable_change_router: bool = True,
    extra_routers: list[APIRouter] | None = None,
    home_url: str | None = None,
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
    integration_registry = IntegrationRegistry()
    if home_url is not None:
        integration_registry.home_url = home_url.strip()

    if frontend_dir.exists() and frontend_dir.is_dir():
        application.mount(
            "/static",
            StaticFiles(directory=str(frontend_dir)),
            name="static",
        )

    @application.get("/", include_in_schema=False)
    def serve_frontend():
        idx = frontend_dir / "index.html"
        if not idx.exists():
            raise HTTPException(status_code=404, detail="frontend/index.html not found.")
        return FileResponse(idx, media_type="text/html")

    @application.get("/classify", include_in_schema=False)
    def serve_classify_frontend():
        page = frontend_dir / "classify.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="frontend/classify.html not found.")
        return FileResponse(page, media_type="text/html")

    @application.get("/change", include_in_schema=False)
    def serve_change_frontend():
        page = frontend_dir / "change.html"
        if not page.exists():
            raise HTTPException(status_code=404, detail="frontend/change.html not found.")
        return FileResponse(page, media_type="text/html")

    @application.get("/feasibility", include_in_schema=False)
    @application.get("/frontend", include_in_schema=False)
    @application.get("/viewer", include_in_schema=False)
    def redirect_legacy_frontend_routes(request: Request):
        target = f"/?{request.url.query}" if request.url.query else "/"
        return RedirectResponse(url=target, status_code=307)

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
            "classify_demo_ready": (classify_demo_dir / "classify_demo_report.json").exists(),
            "change_demo_ready": (change_demo_dir / "change_demo_report.json").exists(),
            "demo_weights_ready": demo_weights_ok,
            "sample_embeddings_ready": sample_embeddings.exists(),
            "terramind_available": importlib.util.find_spec("terratorch") is not None,
            "viewer_ready": (frontend_dir / "index.html").exists(),
            "home_url": integration_registry.home_url or None,
            "modules": {
                m["id"]: m["connected"]
                for m in integration_registry.build_modules_list(
                    set(application.openapi().get("paths", {}).keys())
                )
            },
        }

    @application.get("/v1/feasibility/demo")
    def get_cached_demo(
        scenario: str = Query(default="default", pattern="^(default|karnataka)$"),
        mode: str = Query(default="fitted", pattern="^(fitted|fallback)$"),
        export_wgs84: bool = Query(
            default=False,
            description="When True, reprojects cached GeoJSON layers to RFC-7946 EPSG:4326.",
        ),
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
            raw_layers = {
                "land_cover": _load_json_if_exists(karnataka_dir / "land_cover.geojson"),
                "telecom_links": _load_json_if_exists(karnataka_dir / "telecom_links.geojson"),
                "transmission_spans": _load_json_if_exists(karnataka_dir / "transmission_spans.geojson"),
                "solar_parcels": _load_json_if_exists(karnataka_dir / "solar_parcels.geojson"),
            }
            native_crs = _detect_fc_crs(raw_layers)
            layers = (
                {k: _reproject_fc_to_wgs84(v) for k, v in raw_layers.items()}
                if export_wgs84
                else raw_layers
            )
            return {
                "scenario": "karnataka",
                "mode": "fitted",
                "cached": True,
                "native_crs": native_crs,
                "output_crs": "EPSG:4326" if export_wgs84 else native_crs,
                "demo_report": k_report,
                "summary": _load_json_if_exists(karnataka_dir / "summary.json"),
                "canopy_height_sensitivity_check": k_report.get("canopy_height_sensitivity_check"),
                "layers": layers,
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
        raw_layers = {
            "land_cover": _load_json_if_exists(mode_dir / "land_cover.geojson"),
            "telecom_links": _load_json_if_exists(mode_dir / "telecom_links.geojson"),
            "transmission_spans": _load_json_if_exists(mode_dir / "transmission_spans.geojson"),
            "solar_parcels": _load_json_if_exists(mode_dir / "solar_parcels.geojson"),
        }
        native_crs = _detect_fc_crs(raw_layers)
        layers = (
            {k: _reproject_fc_to_wgs84(v) for k, v in raw_layers.items()}
            if export_wgs84
            else raw_layers
        )
        return {
            "scenario": "default",
            "mode": mode,
            "cached": True,
            "native_crs": native_crs,
            "output_crs": "EPSG:4326" if export_wgs84 else native_crs,
            "demo_report": report,
            "summary": _load_json_if_exists(mode_dir / "summary.json"),
            "layers": layers,
        }

    @application.get("/v1/feasibility/real-samples")
    def get_real_samples() -> dict[str, Any]:
        tiles = list_real_sample_tiles(real_samples_dir)
        return {
            "samples_dir": str(real_samples_dir),
            "available": bool(tiles),
            "count": len(tiles),
            "tiles": tiles,
        }

    @application.post("/v1/feasibility/corridor")
    def run_corridor_feasibility(req: CorridorFeasibilityRequest) -> dict[str, Any]:
        try:
            scheme = normalize_scheme_name(req.scheme)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        wants_auto = req.auto_sample_geometries and req.raster_path is not None
        if req.links is None and req.corridors is None and req.parcels is None and not wants_auto:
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

        links_in, corridors_in, parcels_in = req.links, req.corridors, req.parcels
        auto_generated: list[str] = []
        if wants_auto and raster_path is not None:
            try:
                auto = build_auto_sample_geometries(raster_path)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Could not read raster bounds for auto geometries: {exc}") from exc
            if req.input_crs:
                # Auto geometries are built in raster CRS; convert to the declared input CRS
                import rasterio
                from shapely.geometry import mapping, shape
                from site_feasibility.geometry_utils import reproject_geometry

                with rasterio.open(raster_path) as src:
                    r_crs = src.crs
                for key in auto:
                    for item in auto[key]:
                        item["geometry"] = mapping(reproject_geometry(shape(item["geometry"]), r_crs, req.input_crs))
            if links_in is None:
                links_in = auto["links"]
                auto_generated.append("links")
            if corridors_in is None:
                corridors_in = auto["corridors"]
                auto_generated.append("corridors")
            if parcels_in is None:
                parcels_in = auto["parcels"]
                auto_generated.append("parcels")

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
                links=links_in,
                corridors=corridors_in,
                parcels=parcels_in,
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
            "manifest_hash": result.manifest.get("manifest_hash"),
            "auto_generated_geometries": auto_generated,
            "native_crs": crs_str,
            "output_crs": "EPSG:4326" if req.export_wgs84 else crs_str,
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

    # Mount Module 1 (/v1/classify) and Module 2 (/v1/change) routers
    if enable_classify_router:
        application.include_router(
            create_classify_router(
                repo_root=REPO_ROOT,
                classify_demo_dir=classify_demo_dir,
                weights_dir=weights_dir,
                samples_dir=real_samples_dir,
                river_embeddings_path=sample_embeddings,
            )
        )
    if enable_change_router:
        application.include_router(
            create_change_router(
                repo_root=REPO_ROOT,
                change_demo_dir=change_demo_dir,
                weights_dir=weights_dir,
                samples_dir=real_samples_dir,
                river_embeddings_path=sample_embeddings,
            )
        )

    # Mount any teammate APIRouters cleanly without altering core routes
    if extra_routers:
        for router in extra_routers:
            application.include_router(router)

    # Mount /v1/modules and /v1/integrations/* discovery & Main Hub hooks
    application.include_router(create_integrations_router(application, integration_registry))

    return application


app = create_app()
