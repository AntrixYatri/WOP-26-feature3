"""Unified Feature 3 site-feasibility pipeline and command-line interface.

Connects TerraMind Sentinel-2 embeddings / GeoTIFFs through the downstream land
cover layer to all three site-feasibility sub-modules (Telecom RF, Transmission
Corridor, and Solar Site Screening), exporting deterministic GeoJSON, summary
JSON, and SHA-256 reproducibility manifests.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from .geometry_utils import save_geojson
from .land_cover import (
    LandCoverClassifierHead,
    LandCoverMap,
    LandCoverMapper,
    compute_ndvi_from_sentinel2,
)
from .schemas import (
    FOUR_CLASS_SCHEME,
    build_reproducibility_manifest,
    canonicalize,
)
from .solar_screening import (
    SolarScreeningConfig,
    SolarScreeningReport,
    screen_solar_sites,
)
from .telecom_rf import (
    TelecomRFConfig,
    TelecomScreeningReport,
    evaluate_telecom_links,
)
from .transmission import (
    TransmissionCorridorConfig,
    TransmissionScreeningReport,
    evaluate_transmission_corridors,
)


@dataclass
class SiteFeasibilityPipelineResult:
    """Container for end-to-end Feature 3 screening results."""

    land_cover_map: LandCoverMap
    telecom_report: TelecomScreeningReport | None
    transmission_report: TransmissionScreeningReport | None
    solar_report: SolarScreeningReport | None
    manifest: dict[str, Any]
    saved_files: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return canonicalize(
            {
                "land_cover_provenance": self.land_cover_map.provenance.to_dict(),
                "telecom": self.telecom_report.to_dict() if self.telecom_report else None,
                "transmission": self.transmission_report.to_dict() if self.transmission_report else None,
                "solar": self.solar_report.to_dict() if self.solar_report else None,
                "manifest": self.manifest,
                "saved_files": self.saved_files,
            }
        )


def _load_geojson_features(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        return list(data.get("features", []))
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError(f"Unsupported GeoJSON structure in {path}.")


def _extract_with_terramind_backbone(
    raster_path: str | Path,
    *,
    backbone_model: Any = None,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run ``inference_sentinel2`` TerraMind backbone extraction on *raster_path*."""
    from inference_sentinel2 import MODEL_NAME, extract_features, load_model

    model = backbone_model if backbone_model is not None else load_model(device=device)
    patch_embeddings, pooled_features = extract_features(
        str(raster_path),
        model=model,
        device=device,
    )
    return patch_embeddings, pooled_features, MODEL_NAME


def run_site_feasibility_pipeline(
    *,
    raster_path: str | Path | None = None,
    embeddings: np.ndarray | str | Path | None = None,
    land_cover_map: LandCoverMap | None = None,
    classified_raster: str | Path | np.ndarray | None = None,
    classified_geojson: dict[str, Any] | Sequence[dict[str, Any]] | str | Path | None = None,
    class_id_mapping: dict[int, str] | None = None,
    nodata_value: int | float | None = None,
    scheme: str = FOUR_CLASS_SCHEME,
    classifier: LandCoverClassifierHead | None = None,
    weights_path: str | Path | None = None,
    # Live TerraMind backbone controls (default False for fast deterministic offline execution)
    use_terramind_backbone: bool = False,
    backbone_device: str | None = None,
    backbone_model: Any = None,
    extract_fn: Callable[[Any], tuple[np.ndarray, np.ndarray]] | None = None,
    # CRS & teammate provenance controls
    input_crs: Any = None,
    export_wgs84: bool = False,
    scene_ids: list[str] | None = None,
    model_version: str | None = None,
    input_hashes: dict[str, str] | None = None,
    upstream_provenance: dict[str, Any] | None = None,
    # Sub-module inputs
    links: Sequence[Any] | None = None,
    corridors: Sequence[Any] | None = None,
    parcels: Sequence[Any] | None = None,
    # Optional auxiliary layers
    canopy_height_raster: str | Path | np.ndarray | None = None,
    dem_raster: str | Path | np.ndarray | None = None,
    protected_areas: Sequence[Any] | None = None,
    water_bodies: Sequence[Any] | None = None,
    ndvi_raster: str | Path | np.ndarray | None = None,
    multi_season_ndvi_rasters: Sequence[str | Path | np.ndarray] | None = None,
    irradiance_raster: str | Path | np.ndarray | None = None,
    roads: Sequence[Any] | None = None,
    substations: Sequence[Any] | None = None,
    before_land_cover_map: LandCoverMap | None = None,
    before_embeddings: np.ndarray | None = None,
    after_embeddings: np.ndarray | None = None,
    # Optional configs
    telecom_config: TelecomRFConfig | None = None,
    transmission_config: TransmissionCorridorConfig | None = None,
    solar_config: SolarScreeningConfig | None = None,
    # Optional export directory
    output_dir: str | Path | None = None,
    export_land_cover_geojson: bool = False,
) -> SiteFeasibilityPipelineResult:
    """Run the downstream land cover mapper and requested Feature 3 sub-modules."""
    loaded_embeddings: np.ndarray | None = None
    input_scene_name: str | None = None
    used_backbone_id: str | None = None

    if isinstance(embeddings, (str, Path)):
        input_scene_name = Path(embeddings).name
        loaded_embeddings = np.load(embeddings)
    elif embeddings is not None:
        loaded_embeddings = np.asarray(embeddings)

    if raster_path is not None:
        input_scene_name = Path(raster_path).name

    mapper = LandCoverMapper(
        scheme=scheme,
        classifier=classifier,
        weights_path=weights_path,
    )

    if land_cover_map is not None:
        lc_map = land_cover_map
    elif classified_raster is not None:
        lc_map = LandCoverMap.from_classified_raster(
            classified_raster,
            scheme=scheme,
            class_id_mapping=class_id_mapping,
            nodata_value=nodata_value,
        )
    elif classified_geojson is not None:
        lc_map = LandCoverMap.from_geojson(
            classified_geojson,
            scheme=scheme,
            class_id_mapping=class_id_mapping,
        )
    elif raster_path is not None:
        if loaded_embeddings is None and (use_terramind_backbone or extract_fn is not None):
            if extract_fn is not None:
                loaded_embeddings, _ = extract_fn(raster_path)
                used_backbone_id = "terramind_v1_base"
            else:
                loaded_embeddings, _, used_backbone_id = _extract_with_terramind_backbone(
                    raster_path,
                    backbone_model=backbone_model,
                    device=backbone_device,
                )
        lc_map = mapper.classify_sentinel2_raster(
            raster_path,
            embeddings=loaded_embeddings,
            backbone_model=used_backbone_id,
        )
    elif loaded_embeddings is not None:
        lc_map = mapper.classify_patch_embeddings(loaded_embeddings)
        lc_map.provenance.input_scene = input_scene_name
        lc_map.provenance.backbone_model = used_backbone_id
    else:
        raise ValueError(
            "Provide at least one of 'land_cover_map', 'classified_raster', "
            "'classified_geojson', 'raster_path', or 'embeddings'."
        )

    # Attach optional teammate provenance fields only when provided
    if scene_ids is not None:
        lc_map.provenance.scene_ids = list(scene_ids)
    if model_version is not None:
        lc_map.provenance.model_version = model_version
    if input_hashes is not None:
        lc_map.provenance.input_hashes = dict(input_hashes)
    if upstream_provenance is not None:
        lc_map.provenance.upstream_provenance = dict(upstream_provenance)

    # Auto-derive NDVI from Sentinel-2 raster for solar cropland screening if not explicitly passed
    effective_ndvi = ndvi_raster
    if effective_ndvi is None and not multi_season_ndvi_rasters and raster_path is not None:
        effective_ndvi, _, _ = compute_ndvi_from_sentinel2(raster_path)

    telecom_report = (
        evaluate_telecom_links(
            lc_map,
            links,
            canopy_height_raster=canopy_height_raster,
            config=telecom_config,
            input_crs=input_crs,
        )
        if links is not None
        else None
    )

    transmission_report = (
        evaluate_transmission_corridors(
            lc_map,
            corridors,
            canopy_height_raster=canopy_height_raster,
            before_land_cover_map=before_land_cover_map,
            before_embeddings=before_embeddings,
            after_embeddings=after_embeddings if after_embeddings is not None else loaded_embeddings,
            config=transmission_config,
            input_crs=input_crs,
        )
        if corridors is not None
        else None
    )

    solar_report = (
        screen_solar_sites(
            lc_map,
            parcels,
            dem_raster=dem_raster,
            protected_areas=protected_areas,
            water_bodies=water_bodies,
            ndvi_raster=effective_ndvi,
            multi_season_ndvi_rasters=multi_season_ndvi_rasters,
            irradiance_raster=irradiance_raster,
            roads=roads,
            substations=substations,
            config=solar_config,
            input_crs=input_crs,
        )
        if parcels is not None
        else None
    )

    manifest = build_reproducibility_manifest(
        module_name="feature3_site_feasibility_pipeline",
        config={
            "scheme": lc_map.scheme,
            "telecom": telecom_config.to_dict() if telecom_config else None,
            "transmission": transmission_config.to_dict() if transmission_config else None,
            "solar": solar_config.to_dict() if solar_config else None,
        },
        inputs_summary={
            "raster_shape": list(lc_map.shape),
            "land_cover_provenance": lc_map.provenance.to_dict(),
            "has_links": links is not None,
            "has_corridors": corridors is not None,
            "has_parcels": parcels is not None,
        },
        outputs_summary={
            "telecom_hash": telecom_report.manifest["manifest_hash"] if telecom_report else None,
            "transmission_hash": transmission_report.manifest["manifest_hash"] if transmission_report else None,
            "solar_hash": solar_report.manifest["manifest_hash"] if solar_report else None,
        },
    )

    saved_files: dict[str, str] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        crs_str = str(lc_map.crs) if lc_map.crs is not None else None

        if export_land_cover_geojson:
            lc_path = save_geojson(lc_map.to_geojson(to_wgs84=export_wgs84), out / "land_cover.geojson")
            saved_files["land_cover_geojson"] = str(lc_path)

        if telecom_report is not None:
            p = save_geojson(telecom_report.to_geojson(crs_name=crs_str, to_wgs84=export_wgs84), out / "telecom_links.geojson")
            saved_files["telecom_geojson"] = str(p)

        if transmission_report is not None:
            p = save_geojson(transmission_report.to_geojson(crs_name=crs_str, to_wgs84=export_wgs84), out / "transmission_spans.geojson")
            saved_files["transmission_geojson"] = str(p)

        if solar_report is not None:
            p = save_geojson(solar_report.to_geojson(crs_name=crs_str, to_wgs84=export_wgs84), out / "solar_parcels.geojson")
            saved_files["solar_geojson"] = str(p)

        summary_payload = canonicalize(
            {
                "land_cover_provenance": lc_map.provenance.to_dict(),
                "telecom_summary": telecom_report.coverage_risk_summary if telecom_report else None,
                "transmission_summary": transmission_report.summary if transmission_report else None,
                "solar_summary": solar_report.summary if solar_report else None,
                "manifest": manifest,
            }
        )
        summary_path = out / "summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, sort_keys=True)
        saved_files["summary_json"] = str(summary_path)

    return SiteFeasibilityPipelineResult(
        land_cover_map=lc_map,
        telecom_report=telecom_report,
        transmission_report=transmission_report,
        solar_report=solar_report,
        manifest=manifest,
        saved_files=saved_files,
    )


# ---------------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Feature 3 site feasibility screening (Telecom, Transmission, Solar)."
    )
    parser.add_argument("--raster", help="Path to Sentinel-2 GeoTIFF (12 or 13 bands).")
    parser.add_argument("--embeddings", help="Path to TerraMind patch embeddings .npy file.")
    parser.add_argument("--weights", help="Optional path to fitted LandCoverClassifierHead weights.")
    parser.add_argument(
        "--use-backbone",
        action="store_true",
        help="Run live TerraMind backbone (inference_sentinel2) on --raster to extract patch embeddings.",
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Compute device when --use-backbone is enabled.",
    )
    parser.add_argument(
        "--scheme",
        default=FOUR_CLASS_SCHEME,
        choices=["4class", "extended"],
        help="Land cover scheme (default: 4class).",
    )
    parser.add_argument("--links", help="Optional GeoJSON of telecom LineString links.")
    parser.add_argument("--corridors", help="Optional GeoJSON of transmission corridor polylines.")
    parser.add_argument("--parcels", help="Optional GeoJSON of candidate solar site polygons.")
    parser.add_argument("--canopy-height", help="Optional canopy height GeoTIFF (meters).")
    parser.add_argument("--dem", help="Optional DEM GeoTIFF (meters) for slope computation.")
    parser.add_argument("--protected-areas", help="Optional GeoJSON of protected area polygons.")
    parser.add_argument("--roads", help="Optional GeoJSON of roads.")
    parser.add_argument("--substations", help="Optional GeoJSON of substations.")
    parser.add_argument("--irradiance", help="Optional solar irradiance (GHI) GeoTIFF.")
    parser.add_argument("--output-dir", default="outputs/site_feasibility", help="Output directory.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_site_feasibility_pipeline(
        raster_path=args.raster,
        embeddings=args.embeddings,
        weights_path=args.weights,
        use_terramind_backbone=args.use_backbone,
        backbone_device=args.device,
        scheme=args.scheme,
        links=_load_geojson_features(args.links) if args.links else None,
        corridors=_load_geojson_features(args.corridors) if args.corridors else None,
        parcels=_load_geojson_features(args.parcels) if args.parcels else None,
        canopy_height_raster=args.canopy_height,
        dem_raster=args.dem,
        protected_areas=_load_geojson_features(args.protected_areas) if args.protected_areas else None,
        roads=_load_geojson_features(args.roads) if args.roads else None,
        substations=_load_geojson_features(args.substations) if args.substations else None,
        irradiance_raster=args.irradiance,
        output_dir=args.output_dir,
        export_land_cover_geojson=True,
    )
    print(f"Land cover source: {result.land_cover_map.provenance.prediction_source}")
    print(f"Manifest hash:     {result.manifest['manifest_hash']}")
    for k, v in result.saved_files.items():
        print(f"Saved {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
