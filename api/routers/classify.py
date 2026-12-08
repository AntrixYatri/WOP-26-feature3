"""FastAPI router for Module 1: Standalone Land Cover Classification (`/v1/classify`).

Endpoints
---------
GET  /v1/classify/demo   Instantaneous pre-cached classification polygons & SHA-256 manifest
POST /v1/classify        Classify an uploaded Sentinel-2 GeoTIFF OR an AOI polygon + date range
"""

from __future__ import annotations

import base64
import json
import tempfile
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from land_cover_classification import (
    DEFAULT_MMU_HA,
    DEFAULT_MODEL_VERSION,
    DEFAULT_SIMPLIFY_TOLERANCE_M,
    build_classify_demo_cache,
    normalize_classify_scheme,
    run_classification_pipeline,
)
from site_feasibility.geometry_utils import build_geojson_feature_collection, parse_geometry
from site_feasibility.schemas import canonicalize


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


def _parse_multipart_upload(raw_body: bytes, content_type: str) -> tuple[bytes | None, str | None, dict[str, str]]:
    """Parse ``multipart/form-data`` using Python stdlib ``email.parser`` (zero extra deps)."""
    header_bytes = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_bytes + raw_body)
    if not msg.is_multipart():
        raise ValueError("Invalid multipart/form-data payload.")

    file_bytes: bytes | None = None
    file_name: str | None = None
    fields: dict[str, str] = {}

    for part in msg.iter_parts():
        disp = part.get_content_disposition()
        if disp != "form-data":
            continue
        field_name = part.get_param("name", header="content-disposition")
        part_filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if part_filename or field_name in ("file", "geotiff", "raster"):
            if len(payload) > 0:
                file_bytes = payload
                file_name = part_filename or "uploaded_scene.tif"
        elif field_name:
            fields[str(field_name)] = payload.decode("utf-8", errors="replace").strip()

    return file_bytes, file_name, fields


def _to_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def create_classify_router(
    *,
    repo_root: Path,
    classify_demo_dir: Path,
    weights_dir: Path,
    samples_dir: Path,
    river_embeddings_path: Path,
) -> APIRouter:
    """Create the ``/v1/classify`` router for Module 1."""
    router = APIRouter(prefix="/v1/classify", tags=["Module 1: Land Cover Classification"])

    def _resolve_repo_path(raw: str | None) -> Path | None:
        if not raw:
            return None
        p = Path(raw)
        return p if p.is_absolute() else (repo_root / p).resolve()

    @router.get("/demo")
    def get_classify_demo(
        scheme: str = Query(default="full", description="Class scheme: 'ps4' (4-class) or 'full' (6-class)."),
        scenario: str = Query(default="karnataka", pattern="^(karnataka|eurosat)$"),
        export_wgs84: bool = Query(default=False, description="Reproject output GeoJSON polygons to EPSG:4326."),
    ) -> dict[str, Any]:
        try:
            public_scheme, _ = normalize_classify_scheme(scheme)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        scen_dir = classify_demo_dir / f"{scenario}_{public_scheme}"
        if not (scen_dir / "summary.json").exists() and scenario == "eurosat":
            # Fall back to karnataka fixture if no staged eurosat tiles exist
            scen_dir = classify_demo_dir / f"karnataka_{public_scheme}"

        if not (scen_dir / "summary.json").exists():
            build_classify_demo_cache(
                output_dir=classify_demo_dir,
                weights_dir=weights_dir,
                samples_dir=samples_dir,
            )

        summary_doc = _load_json(scen_dir / "summary.json")
        fc = _load_json(scen_dir / "classified_polygons.geojson")
        if summary_doc is None or fc is None:
            raise HTTPException(
                status_code=404,
                detail="Classification demo cache not found. Run 'python -m land_cover_classification.pipeline'.",
            )

        native_crs = summary_doc.get("native_crs") or fc.get("crs", {}).get("properties", {}).get("name")
        out_fc = _reproject_fc_wgs84(fc) if export_wgs84 else fc
        return {
            **summary_doc,
            "scenario": scenario,
            "cached": True,
            "native_crs": native_crs,
            "output_crs": "EPSG:4326" if export_wgs84 else native_crs,
            "geojson": out_fc,
        }

    @router.post(
        "",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "aoi": {
                                    "type": "object",
                                    "description": "GeoJSON Polygon or Feature for AOI auto-fetch / clipping.",
                                },
                                "aoi_crs": {"type": "string", "default": "EPSG:4326"},
                                "start_date": {"type": "string", "example": "2025-01-15"},
                                "end_date": {"type": "string", "example": "2025-02-14"},
                                "raster_path": {
                                    "type": "string",
                                    "description": "Optional staged Sentinel-2 GeoTIFF path.",
                                },
                                "mmu_ha": {"type": "number", "default": 0.5},
                                "simplify_tolerance_m": {"type": "number", "default": 10.0},
                                "offline": {"type": "boolean", "default": True},
                                "use_demo_weights": {"type": "boolean", "default": True},
                                "export_wgs84": {"type": "boolean", "default": True},
                            },
                            "example": {
                                "aoi": {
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
                                "aoi_crs": "EPSG:4326",
                                "start_date": "2025-01-15",
                                "end_date": "2025-02-14",
                                "mmu_ha": 0.5,
                                "simplify_tolerance_m": 10.0,
                                "offline": True,
                                "use_demo_weights": True,
                                "export_wgs84": True,
                            },
                        }
                    },
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "properties": {
                                "file": {
                                    "type": "string",
                                    "format": "binary",
                                    "description": "12-band or 13-band Sentinel-2 GeoTIFF (.tif).",
                                },
                                "acquisition_date": {"type": "string", "default": "2025-02-14"},
                                "mmu_ha": {"type": "number", "default": 0.5},
                                "simplify_tolerance_m": {"type": "number", "default": 10.0},
                                "export_wgs84": {"type": "boolean", "default": True},
                            },
                        }
                    },
                },
            }
        },
    )
    async def classify_land_cover(
        request: Request,
        scheme: str | None = Query(
            default=None,
            description="Classification scheme: 'ps4' (4-class) or 'full' (6-class extended).",
        ),
        mmu_ha: float | None = Query(
            default=None,
            ge=0.0,
            description="Minimum Mapping Unit threshold in hectares (default 0.5 ha / ~50 pixels at 10 m).",
        ),
        simplify_tolerance_m: float | None = Query(
            default=None,
            ge=0.0,
            description="Douglas-Peucker simplification tolerance in meters (default 10.0 m).",
        ),
        export_wgs84: bool | None = Query(
            default=None,
            description="When True, reprojects output GeoJSON polygons to RFC-7946 EPSG:4326.",
        ),
        offline: bool | None = Query(
            default=None,
            description="When True (default), runs fast deterministic classification without loading live backbone.",
        ),
        use_demo_weights: bool | None = Query(
            default=None,
            description="When True (default), uses fitted demo classifier head weights when available.",
        ),
    ) -> dict[str, Any]:
        content_type = (request.headers.get("content-type") or "").lower()
        temp_tif_path: Path | None = None

        try:
            body_dict: dict[str, Any] = {}
            uploaded_name: str | None = None

            if "multipart/form-data" in content_type:
                raw_bytes = await request.body()
                file_bytes, file_name, fields = _parse_multipart_upload(raw_bytes, request.headers.get("content-type", ""))
                body_dict.update(fields)
                if "aoi" in fields and fields["aoi"]:
                    try:
                        body_dict["aoi"] = json.loads(fields["aoi"])
                    except json.JSONDecodeError as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid JSON in 'aoi' form field: {exc}") from exc
                if file_bytes:
                    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                    tmp.write(file_bytes)
                    tmp.close()
                    temp_tif_path = Path(tmp.name)
                    uploaded_name = file_name
            elif "image/tiff" in content_type or "application/octet-stream" in content_type:
                raw_bytes = await request.body()
                if not raw_bytes:
                    raise HTTPException(status_code=400, detail="Empty binary GeoTIFF upload body.")
                tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                tmp.write(raw_bytes)
                tmp.close()
                temp_tif_path = Path(tmp.name)
                uploaded_name = request.headers.get("x-filename") or "uploaded_scene.tif"
            else:
                raw_bytes = await request.body()
                if raw_bytes.strip():
                    try:
                        parsed = json.loads(raw_bytes.decode("utf-8"))
                    except json.JSONDecodeError as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid JSON body: {exc}") from exc
                    if not isinstance(parsed, dict):
                        raise HTTPException(status_code=400, detail="JSON body must be an object.")
                    body_dict = parsed

                if body_dict.get("base64_geotiff"):
                    try:
                        decoded = base64.b64decode(body_dict["base64_geotiff"])
                    except Exception as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid base64_geotiff: {exc}") from exc
                    tmp = tempfile.NamedTemporaryFile(suffix=".tif", delete=False)
                    tmp.write(decoded)
                    tmp.close()
                    temp_tif_path = Path(tmp.name)
                    uploaded_name = str(body_dict.get("filename") or "uploaded_base64.tif")

            eff_scheme = scheme or body_dict.get("scheme") or "full"
            try:
                public_scheme, _ = normalize_classify_scheme(str(eff_scheme))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            eff_mmu = float(mmu_ha if mmu_ha is not None else body_dict.get("mmu_ha", DEFAULT_MMU_HA))
            eff_simp = float(
                simplify_tolerance_m
                if simplify_tolerance_m is not None
                else body_dict.get("simplify_tolerance_m", DEFAULT_SIMPLIFY_TOLERANCE_M)
            )
            eff_wgs84 = (
                export_wgs84
                if export_wgs84 is not None
                else _to_bool(body_dict.get("export_wgs84"), False)
            )
            eff_offline = (
                offline
                if offline is not None
                else _to_bool(body_dict.get("offline"), True)
            )
            eff_demo_weights = (
                use_demo_weights
                if use_demo_weights is not None
                else _to_bool(body_dict.get("use_demo_weights"), True)
            )

            raster_target: Path | None = temp_tif_path
            if raster_target is None and body_dict.get("raster_path"):
                raster_target = _resolve_repo_path(str(body_dict["raster_path"]))
                if raster_target is not None and not raster_target.exists():
                    raise HTTPException(status_code=404, detail=f"raster_path not found: {raster_target}")

            aoi_in = body_dict.get("aoi")
            if raster_target is None and aoi_in is None:
                raise HTTPException(
                    status_code=400,
                    detail="Provide either a GeoTIFF upload ('file' / 'raster_path') or an 'aoi' polygon (+ optional date range).",
                )

            raw_scenes = body_dict.get("source_scene_ids")
            if isinstance(raw_scenes, str):
                scene_ids = [s.strip() for s in raw_scenes.split(",") if s.strip()]
            elif isinstance(raw_scenes, list):
                scene_ids = [str(s) for s in raw_scenes]
            else:
                scene_ids = None

            result = run_classification_pipeline(
                raster_path=raster_target,
                input_scene_override=uploaded_name,
                aoi=aoi_in,
                aoi_crs=str(body_dict.get("aoi_crs") or "EPSG:4326"),
                start_date=body_dict.get("start_date"),
                end_date=body_dict.get("end_date"),
                acquisition_date=body_dict.get("acquisition_date"),
                source_scene_ids=scene_ids,
                scheme=public_scheme,
                mmu_ha=eff_mmu,
                simplify_tolerance_m=eff_simp,
                model_version=str(body_dict.get("model_version") or DEFAULT_MODEL_VERSION),
                use_demo_weights=eff_demo_weights,
                weights_dir=weights_dir,
                samples_dir=samples_dir,
                river_embeddings_path=river_embeddings_path,
                use_terramind_backbone=(not eff_offline and raster_target is not None),
                export_wgs84=eff_wgs84,
            )
            return result.to_api_response()
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Land cover classification failed: {exc}") from exc
        finally:
            if temp_tif_path is not None and temp_tif_path.exists():
                try:
                    temp_tif_path.unlink()
                except OSError:
                    pass

    return router
