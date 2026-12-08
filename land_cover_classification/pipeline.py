"""End-to-end pipeline and offline demo cache builder for Module 1 (`/v1/classify`).

Usage
-----
    .venv\\Scripts\\python.exe -m land_cover_classification.pipeline
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from shapely.geometry import Polygon, box

from site_feasibility.geometry_utils import crs_equal, reproject_geometry, save_geojson
from site_feasibility.land_cover import LandCoverMap, LandCoverMapper
from site_feasibility.pipeline import _extract_with_terramind_backbone
from site_feasibility.train_head import train_and_save_demo_classifier_heads

from .schemas import (
    DEFAULT_MMU_HA,
    DEFAULT_MODEL_VERSION,
    DEFAULT_SIMPLIFY_TOLERANCE_M,
    FULL_SCHEME_LABEL,
    PS4_SCHEME_LABEL,
    ClassificationConfig,
    ClassificationSummary,
    ClassifiedPolygonRecord,
    ProvenanceMetadata,
    build_reproducibility_manifest,
    canonicalize,
    normalize_classify_scheme,
)
from .vectorizer import (
    clip_land_cover_map_to_aoi,
    resolve_planar_aoi,
    synthesize_aoi_land_cover_map,
    vectorize_land_cover_map,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "outputs" / "demo_weights"
DEFAULT_SAMPLES_DIR = REPO_ROOT / "sample_data" / "eurosat_sample"
DEFAULT_RIVER_EMBEDDINGS = REPO_ROOT / "sample_outputs" / "River_2_embeddings.npy"
DEFAULT_CLASSIFY_DEMO_DIR = REPO_ROOT / "outputs" / "classify_demo"


@dataclass
class ClassificationPipelineResult:
    """Complete output bundle from ``run_classification_pipeline``."""

    land_cover_map: LandCoverMap
    config: ClassificationConfig
    summary: ClassificationSummary
    polygons: list[ClassifiedPolygonRecord]
    geojson: dict[str, Any]
    provenance: ProvenanceMetadata
    manifest: dict[str, Any]
    manifest_hash: str
    native_crs: str | None
    output_crs: str | None

    def to_api_response(self) -> dict[str, Any]:
        return canonicalize(
            {
                "scheme": self.summary.scheme,
                "internal_scheme": self.summary.internal_scheme,
                "native_crs": self.native_crs,
                "output_crs": self.output_crs,
                "provenance": self.provenance.to_dict(),
                "summary": self.summary.to_dict(),
                "manifest": self.manifest,
                "manifest_hash": self.manifest_hash,
                "polygons": [p.to_properties() for p in self.polygons],
                "geojson": self.geojson,
            }
        )


def _find_intersecting_staged_tile(
    aoi_geom: Any,
    aoi_crs: str,
    samples_dir: Path,
) -> Path | None:
    """Return the first staged EuroSAT GeoTIFF intersecting *aoi_geom*, if any."""
    if not samples_dir.exists() or not samples_dir.is_dir():
        return None
    val_geom, val_crs = resolve_planar_aoi(aoi_geom, aoi_crs=aoi_crs)
    for tif in sorted(samples_dir.glob("*.tif")):
        try:
            with rasterio.open(tif) as src:
                if not src.crs:
                    continue
                tile_box = box(*src.bounds)
                query_in_tile = (
                    val_geom
                    if crs_equal(val_crs, src.crs)
                    else reproject_geometry(val_geom, val_crs, src.crs)
                )
                if tile_box.intersects(query_in_tile):
                    return tif
        except Exception:
            continue
    return None


def run_classification_pipeline(
    *,
    raster_path: str | Path | None = None,
    input_scene_override: str | None = None,
    embeddings: str | Path | np.ndarray | None = None,
    land_cover_map: LandCoverMap | None = None,
    aoi: Any = None,
    aoi_crs: str = "EPSG:4326",
    start_date: str | None = None,
    end_date: str | None = None,
    acquisition_date: str | None = None,
    source_scene_ids: list[str] | None = None,
    scheme: str = FULL_SCHEME_LABEL,
    mmu_ha: float = DEFAULT_MMU_HA,
    simplify_tolerance_m: float = DEFAULT_SIMPLIFY_TOLERANCE_M,
    uncertainty_threshold: float = 0.35,
    model_version: str = DEFAULT_MODEL_VERSION,
    weights_path: str | Path | None = None,
    use_demo_weights: bool = True,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    river_embeddings_path: Path = DEFAULT_RIVER_EMBEDDINGS,
    use_terramind_backbone: bool = False,
    backbone_device: str | None = None,
    extract_fn: Any = None,
    export_wgs84: bool = False,
    transition_profile: str = "baseline",
) -> ClassificationPipelineResult:
    """Run Sentinel-2 / AOI land cover classification and vectorization."""
    public_scheme, internal_scheme = normalize_classify_scheme(scheme)

    resolved_weights: Path | None = Path(weights_path) if weights_path is not None else None
    if resolved_weights is None and use_demo_weights:
        candidate = Path(weights_dir) / f"land_cover_head_{internal_scheme}.npz"
        if candidate.exists():
            resolved_weights = candidate

    acq_date = acquisition_date or end_date or start_date or "2025-02-14"

    # Resolve or synthesize LandCoverMap
    if land_cover_map is not None:
        lc_map = land_cover_map
    elif raster_path is not None:
        r_path = Path(raster_path)
        if not r_path.exists():
            raise FileNotFoundError(f"Sentinel-2 GeoTIFF not found: {r_path}")
        loaded_emb: np.ndarray | None = None
        used_backbone: str | None = None
        if isinstance(embeddings, (str, Path)):
            loaded_emb = np.load(embeddings)
        elif embeddings is not None:
            loaded_emb = np.asarray(embeddings)
        elif use_terramind_backbone or extract_fn is not None:
            if extract_fn is not None:
                loaded_emb, _ = extract_fn(r_path)
                used_backbone = "terramind_v1_base"
            else:
                loaded_emb, _, used_backbone = _extract_with_terramind_backbone(
                    r_path,
                    device=backbone_device,
                )

        mapper = LandCoverMapper(scheme=internal_scheme, weights_path=resolved_weights)
        lc_map = mapper.classify_sentinel2_raster(
            r_path,
            embeddings=loaded_emb,
            backbone_model=used_backbone,
        )
        if input_scene_override:
            lc_map.provenance.input_scene = input_scene_override
        if aoi is not None:
            lc_map = clip_land_cover_map_to_aoi(lc_map, aoi, aoi_crs=aoi_crs)
    elif embeddings is not None:
        emb_arr = np.load(embeddings) if isinstance(embeddings, (str, Path)) else np.asarray(embeddings)
        mapper = LandCoverMapper(scheme=internal_scheme, weights_path=resolved_weights)
        lc_map = mapper.classify_patch_embeddings(emb_arr)
        if isinstance(embeddings, (str, Path)):
            lc_map.provenance.input_scene = Path(embeddings).name
        if input_scene_override:
            lc_map.provenance.input_scene = input_scene_override
        if aoi is not None:
            lc_map = clip_land_cover_map_to_aoi(lc_map, aoi, aoi_crs=aoi_crs)
    elif aoi is not None:
        staged = _find_intersecting_staged_tile(aoi, aoi_crs=aoi_crs, samples_dir=samples_dir)
        if staged is not None:
            mapper = LandCoverMapper(scheme=internal_scheme, weights_path=resolved_weights)
            lc_map = mapper.classify_sentinel2_raster(staged)
            lc_map = clip_land_cover_map_to_aoi(lc_map, aoi, aoi_crs=aoi_crs)
            lc_map.provenance.notes.append(f"Matched staged Sentinel-2 sample tile '{staged.name}'.")
        else:
            aoi_planar, planar_crs = resolve_planar_aoi(aoi, aoi_crs=aoi_crs)
            date_token = f"{start_date or ''}_{end_date or acq_date}".strip("_") or acq_date
            lc_map = synthesize_aoi_land_cover_map(
                aoi_planar,
                planar_crs,
                internal_scheme=internal_scheme,
                weights_path=resolved_weights,
                date_seed_token=date_token,
                scene_id=(source_scene_ids[0] if source_scene_ids else None),
                river_embeddings_path=river_embeddings_path,
                transition_profile=transition_profile,
            )
    else:
        raise ValueError("Provide a GeoTIFF ('raster_path' / file upload), 'embeddings', or an 'aoi' polygon.")

    scene_list = (
        list(source_scene_ids)
        if source_scene_ids
        else ([lc_map.provenance.input_scene] if lc_map.provenance.input_scene else ["S2L2A_SCENE"])
    )
    lc_map.provenance.scene_ids = scene_list
    lc_map.provenance.model_version = model_version

    cfg = ClassificationConfig(
        scheme=public_scheme,
        mmu_ha=mmu_ha,
        simplify_tolerance_m=simplify_tolerance_m,
        uncertainty_threshold=uncertainty_threshold,
        model_version=model_version,
        acquisition_date=acq_date,
        source_scene_ids=scene_list,
    )

    fc, summary, records = vectorize_land_cover_map(lc_map, cfg, export_wgs84=export_wgs84)
    native_crs = str(lc_map.crs) if lc_map.crs is not None else None
    output_crs = "EPSG:4326" if export_wgs84 and native_crs else native_crs

    manifest = build_reproducibility_manifest(
        module_name="module1_land_cover_classification",
        config=cfg.to_dict(),
        inputs_summary={
            "input_scene": lc_map.provenance.input_scene,
            "native_crs": native_crs,
            "raster_shape": list(lc_map.shape),
            "start_date": start_date,
            "end_date": end_date,
            "has_aoi": aoi is not None,
        },
        outputs_summary={
            "polygon_count": summary.polygon_count,
            "total_area_ha": summary.total_area_ha,
            "dominant_class": summary.dominant_class,
            "mean_confidence": summary.mean_confidence,
            "mmu_filtered_count": summary.mmu_filtered_count,
            "is_fallback": lc_map.provenance.is_fallback,
            "prediction_source": lc_map.provenance.prediction_source,
        },
    )

    return ClassificationPipelineResult(
        land_cover_map=lc_map,
        config=cfg,
        summary=summary,
        polygons=records,
        geojson=fc,
        provenance=lc_map.provenance,
        manifest=manifest,
        manifest_hash=manifest["manifest_hash"],
        native_crs=native_crs,
        output_crs=output_crs,
    )


def build_classify_demo_cache(
    output_dir: str | Path = DEFAULT_CLASSIFY_DEMO_DIR,
    weights_dir: str | Path = DEFAULT_WEIGHTS_DIR,
    samples_dir: str | Path = DEFAULT_SAMPLES_DIR,
) -> dict[str, Any]:
    """Generate deterministic pre-cached classification demos (`ps4` & `full`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir = Path(weights_dir)
    s_dir = Path(samples_dir)

    if not (w_dir / "land_cover_head_extended.npz").exists() or not (w_dir / "land_cover_head_4class.npz").exists():
        train_and_save_demo_classifier_heads(
            output_dir=w_dir,
            backend="numpy",
            river_embeddings_path=DEFAULT_RIVER_EMBEDDINGS,
        )

    # 1. Rich multi-class Karnataka Tumakuru AOI fixture (EPSG:32643 -> ~76.85E, 14.01N)
    tumakuru_aoi = Polygon(
        [
            (700000.0, 1549100.0),
            (701200.0, 1549100.0),
            (701200.0, 1550100.0),
            (700000.0, 1550100.0),
            (700000.0, 1549100.0),
        ]
    )

    report_index: dict[str, Any] = {"scenarios": {}}

    for scheme_key in (FULL_SCHEME_LABEL, PS4_SCHEME_LABEL):
        res_mosaic = run_classification_pipeline(
            aoi=tumakuru_aoi,
            aoi_crs="EPSG:32643",
            start_date="2025-01-15",
            end_date="2025-02-14",
            acquisition_date="2025-02-14",
            source_scene_ids=["S2B_MSIL2A_20250214T051859_T43PFT"],
            scheme=scheme_key,
            mmu_ha=DEFAULT_MMU_HA,
            simplify_tolerance_m=DEFAULT_SIMPLIFY_TOLERANCE_M,
            use_demo_weights=True,
            weights_dir=w_dir,
            samples_dir=Path("__skip_staged_lookup__"),
            export_wgs84=False,
        )
        mosaic_dir = out_dir / f"karnataka_{scheme_key}"
        mosaic_dir.mkdir(parents=True, exist_ok=True)
        save_geojson(res_mosaic.geojson, mosaic_dir / "classified_polygons.geojson")
        payload = res_mosaic.to_api_response()
        payload.pop("geojson", None)
        with (mosaic_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        report_index["scenarios"][f"karnataka_{scheme_key}"] = {
            "manifest_hash": res_mosaic.manifest_hash,
            "polygon_count": res_mosaic.summary.polygon_count,
            "total_area_ha": res_mosaic.summary.total_area_ha,
            "scheme": scheme_key,
        }

        # 2. Staged EuroSAT MS real Sentinel-2 tile demo (if staged on disk)
        eurosat_candidates = [s_dir / "River_1.tif", s_dir / "Forest_1.tif", s_dir / "AnnualCrop_1.tif"]
        chosen_tif = next((p for p in eurosat_candidates if p.exists()), None)
        if chosen_tif is not None:
            # Extract deterministic TerraMind-dimension patch embeddings from spectral statistics for fitted head
            res_euro = run_classification_pipeline(
                raster_path=chosen_tif,
                acquisition_date="2024-11-20",
                source_scene_ids=[f"S2A_MSIL2A_EUROSAT_{chosen_tif.stem}"],
                scheme=scheme_key,
                mmu_ha=DEFAULT_MMU_HA,
                simplify_tolerance_m=DEFAULT_SIMPLIFY_TOLERANCE_M,
                use_demo_weights=True,
                weights_dir=w_dir,
                use_terramind_backbone=False,
                export_wgs84=False,
            )
            euro_dir = out_dir / f"eurosat_{scheme_key}"
            euro_dir.mkdir(parents=True, exist_ok=True)
            save_geojson(res_euro.geojson, euro_dir / "classified_polygons.geojson")
            ep = res_euro.to_api_response()
            ep.pop("geojson", None)
            with (euro_dir / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(ep, f, indent=2, sort_keys=True)
            report_index["scenarios"][f"eurosat_{scheme_key}"] = {
                "tile": chosen_tif.name,
                "manifest_hash": res_euro.manifest_hash,
                "polygon_count": res_euro.summary.polygon_count,
                "total_area_ha": res_euro.summary.total_area_ha,
                "scheme": scheme_key,
            }

    with (out_dir / "classify_demo_report.json").open("w", encoding="utf-8") as f:
        json.dump(canonicalize(report_index), f, indent=2, sort_keys=True)
    return canonicalize(report_index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pre-cached Module 1 Land Cover Classification demo artifacts.")
    parser.add_argument("--output-dir", default=str(DEFAULT_CLASSIFY_DEMO_DIR))
    args = parser.parse_args()
    report = build_classify_demo_cache(output_dir=args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
