"""End-to-end pipeline and offline demo cache builder for Module 2 (`/v1/change`).

Usage
-----
    .venv\\Scripts\\python.exe -m change_detection.pipeline
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from shapely.geometry import Polygon

from land_cover_classification import (
    DEFAULT_MODEL_VERSION,
    ClassificationConfig,
    run_classification_pipeline,
    vectorize_land_cover_map,
)
from land_cover_classification.pipeline import (
    DEFAULT_RIVER_EMBEDDINGS,
    DEFAULT_SAMPLES_DIR,
    DEFAULT_WEIGHTS_DIR,
)
from land_cover_classification.vectorizer import clip_land_cover_map_to_aoi, resolve_planar_aoi
from site_feasibility.geometry_utils import build_geojson_feature_collection, save_geojson
from site_feasibility.land_cover import LandCoverMap
from site_feasibility.train_head import train_and_save_demo_classifier_heads

from .detector import compute_multi_date_changes
from .schemas import (
    BFAST_PERSISTENCE_LIMITATION,
    DEFAULT_CHANGE_MMU_HA,
    DEFAULT_CHANGE_SIMPLIFY_M,
    DEFAULT_MIN_PERSISTENCE_OBS,
    FULL_SCHEME_LABEL,
    PS4_SCHEME_LABEL,
    ChangeDetectionConfig,
    ProvenanceMetadata,
    build_reproducibility_manifest,
    canonicalize,
    normalize_classify_scheme,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHANGE_DEMO_DIR = REPO_ROOT / "outputs" / "change_demo"


@dataclass
class ChangeDetectionPipelineResult:
    """Complete output bundle from ``run_change_detection_pipeline``."""

    config: ChangeDetectionConfig
    observation_dates: list[str]
    change_geojson: dict[str, Any]
    before_geojson: dict[str, Any]
    after_geojson: dict[str, Any]
    boundary_geojson: dict[str, Any] | None
    change_polygons: list[dict[str, Any]]
    significant_changes: list[dict[str, Any]]
    transition_matrix: dict[str, Any]
    persistence_summary: dict[str, Any]
    provenance: ProvenanceMetadata
    manifest: dict[str, Any]
    manifest_hash: str
    native_crs: str | None
    output_crs: str | None

    def to_api_response(self) -> dict[str, Any]:
        public_scheme, internal_scheme = normalize_classify_scheme(self.config.scheme)
        return canonicalize(
            {
                "scheme": public_scheme,
                "internal_scheme": internal_scheme,
                "native_crs": self.native_crs,
                "output_crs": self.output_crs,
                "observation_dates": self.observation_dates,
                "methodology_note": BFAST_PERSISTENCE_LIMITATION,
                "provenance": self.provenance.to_dict(),
                "manifest": self.manifest,
                "manifest_hash": self.manifest_hash,
                "transition_matrix": self.transition_matrix,
                "persistence_summary": self.persistence_summary,
                "significant_changes": self.significant_changes,
                "change_polygons": self.change_polygons,
                "layers": {
                    "change_polygons": self.change_geojson,
                    "before_land_cover": self.before_geojson,
                    "after_land_cover": self.after_geojson,
                    "aoi_boundary": self.boundary_geojson,
                },
            }
        )


def _resolve_single_observation(
    obs: dict[str, Any],
    *,
    scheme: str,
    boundary: Any,
    boundary_crs: str,
    weights_path: str | Path | None,
    use_demo_weights: bool,
    weights_dir: Path,
    samples_dir: Path,
    river_embeddings_path: Path,
    use_terramind_backbone: bool,
    transition_profile: str,
) -> tuple[str, LandCoverMap]:
    """Convert one observation specification into ``(obs_date, LandCoverMap)``, reusing Module 1."""
    obs_date = str(
        obs.get("date")
        or obs.get("end_date")
        or obs.get("start_date")
        or "2025-01-01"
    )
    _, internal_scheme = normalize_classify_scheme(scheme)

    if isinstance(obs.get("land_cover_map"), LandCoverMap):
        lcm: LandCoverMap = obs["land_cover_map"]
        if boundary is not None:
            lcm = clip_land_cover_map_to_aoi(lcm, boundary, aoi_crs=boundary_crs)
        return obs_date, lcm

    if obs.get("classified_geojson") is not None:
        crs_in = obs.get("crs") or "EPSG:32633"
        lcm = LandCoverMap.from_geojson(
            obs["classified_geojson"],
            scheme=internal_scheme,
            crs=crs_in,
        )
        if boundary is not None:
            lcm = clip_land_cover_map_to_aoi(lcm, boundary, aoi_crs=boundary_crs)
        return obs_date, lcm

    if obs.get("classified_raster_path") is not None:
        lcm = LandCoverMap.from_classified_raster(
            obs["classified_raster_path"],
            scheme=internal_scheme,
        )
        if boundary is not None:
            lcm = clip_land_cover_map_to_aoi(lcm, boundary, aoi_crs=boundary_crs)
        return obs_date, lcm

    res = run_classification_pipeline(
        raster_path=obs.get("raster_path"),
        embeddings=obs.get("embeddings"),
        aoi=boundary,
        aoi_crs=boundary_crs,
        start_date=obs.get("start_date"),
        end_date=obs.get("end_date") or obs_date,
        acquisition_date=obs_date,
        source_scene_ids=obs.get("scene_ids"),
        scheme=scheme,
        mmu_ha=0.0,
        simplify_tolerance_m=0.0,
        weights_path=weights_path,
        use_demo_weights=use_demo_weights,
        weights_dir=weights_dir,
        samples_dir=samples_dir,
        river_embeddings_path=river_embeddings_path,
        use_terramind_backbone=use_terramind_backbone,
        export_wgs84=False,
        transition_profile=obs.get("transition_profile", transition_profile),
    )
    return obs_date, res.land_cover_map


def run_change_detection_pipeline(
    *,
    boundary: Any = None,
    boundary_crs: str = "EPSG:4326",
    before_date_range: dict[str, str] | None = None,
    after_date_range: dict[str, str] | None = None,
    confirmation_date_range: dict[str, str] | None = None,
    observations: Sequence[dict[str, Any]] | None = None,
    auto_midpoint_persistence_check: bool = True,
    scheme: str = FULL_SCHEME_LABEL,
    mmu_ha: float = DEFAULT_CHANGE_MMU_HA,
    simplify_tolerance_m: float = DEFAULT_CHANGE_SIMPLIFY_M,
    min_persistence_observations: int = DEFAULT_MIN_PERSISTENCE_OBS,
    suppress_transient_spikes: bool = True,
    weights_path: str | Path | None = None,
    use_demo_weights: bool = True,
    weights_dir: Path = DEFAULT_WEIGHTS_DIR,
    samples_dir: Path = DEFAULT_SAMPLES_DIR,
    river_embeddings_path: Path = DEFAULT_RIVER_EMBEDDINGS,
    use_terramind_backbone: bool = False,
    export_wgs84: bool = False,
) -> ChangeDetectionPipelineResult:
    """Run multi-date land cover change detection and persistence verification."""
    public_scheme, internal_scheme = normalize_classify_scheme(scheme)

    obs_specs: list[dict[str, Any]] = []
    if observations is not None and len(observations) >= 2:
        total_obs = len(observations)
        for idx, item in enumerate(observations):
            prof = "baseline" if idx == 0 else ("after" if idx == total_obs - 1 else "mid_spike")
            obs_specs.append({"transition_profile": prof, **dict(item)})
    else:
        if boundary is None:
            raise ValueError("Provide either 'observations' (>=2 scenes) or 'boundary' + date ranges.")
        b_range = before_date_range or {"start_date": "2024-01-15", "end_date": "2024-02-15"}
        a_range = after_date_range or {"start_date": "2025-01-15", "end_date": "2025-02-15"}
        b_date = b_range.get("end_date") or b_range.get("start_date") or "2024-02-15"
        a_date = a_range.get("end_date") or a_range.get("start_date") or "2025-02-15"

        obs_specs.append(
            {
                "date": b_date,
                "start_date": b_range.get("start_date"),
                "end_date": b_date,
                "transition_profile": "baseline",
            }
        )
        if confirmation_date_range is not None:
            m_date = (
                confirmation_date_range.get("end_date")
                or confirmation_date_range.get("start_date")
                or "2024-09-18"
            )
            obs_specs.append(
                {
                    "date": m_date,
                    "start_date": confirmation_date_range.get("start_date"),
                    "end_date": m_date,
                    "transition_profile": "mid_spike",
                }
            )
        elif auto_midpoint_persistence_check:
            obs_specs.append(
                {
                    "date": f"mid_{b_date}_{a_date}",
                    "start_date": b_date,
                    "end_date": a_date,
                    "transition_profile": "mid_spike",
                }
            )
        obs_specs.append(
            {
                "date": a_date,
                "start_date": a_range.get("start_date"),
                "end_date": a_date,
                "transition_profile": "after",
            }
        )

    dated_maps: list[tuple[str, LandCoverMap]] = []
    for idx, spec in enumerate(obs_specs):
        default_prof = "baseline" if idx == 0 else ("after" if idx == len(obs_specs) - 1 else "mid_spike")
        dated_maps.append(
            _resolve_single_observation(
                spec,
                scheme=public_scheme,
                boundary=boundary,
                boundary_crs=boundary_crs,
                weights_path=weights_path,
                use_demo_weights=use_demo_weights,
                weights_dir=weights_dir,
                samples_dir=samples_dir,
                river_embeddings_path=river_embeddings_path,
                use_terramind_backbone=use_terramind_backbone,
                transition_profile=default_prof,
            )
        )

    cfg = ChangeDetectionConfig(
        scheme=public_scheme,
        mmu_ha=mmu_ha,
        simplify_tolerance_m=simplify_tolerance_m,
        min_persistence_observations=min_persistence_observations,
        suppress_transient_spikes=suppress_transient_spikes,
    )

    change_bundle = compute_multi_date_changes(dated_maps, cfg, export_wgs84=export_wgs84)

    base_date, base_map = dated_maps[0]
    final_date, final_map = dated_maps[-1]
    native_crs = str(base_map.crs) if base_map.crs is not None else None
    output_crs = "EPSG:4326" if export_wgs84 and native_crs else native_crs

    # Vectorize Before and After land-cover layers using Module 1's vectorizer for before/after UI toggle
    vec_cfg_before = ClassificationConfig(
        scheme=public_scheme,
        mmu_ha=mmu_ha,
        simplify_tolerance_m=simplify_tolerance_m,
        acquisition_date=base_date,
    )
    vec_cfg_after = ClassificationConfig(
        scheme=public_scheme,
        mmu_ha=mmu_ha,
        simplify_tolerance_m=simplify_tolerance_m,
        acquisition_date=final_date,
    )
    before_fc, _, _ = vectorize_land_cover_map(base_map, vec_cfg_before, export_wgs84=export_wgs84)
    after_fc, _, _ = vectorize_land_cover_map(final_map, vec_cfg_after, export_wgs84=export_wgs84)

    boundary_fc: dict[str, Any] | None = None
    if boundary is not None:
        b_geom, b_crs = resolve_planar_aoi(
            boundary,
            aoi_crs=boundary_crs,
            target_crs=native_crs,
        )
        boundary_fc = canonicalize(
            build_geojson_feature_collection(
                [(b_geom, {"feature_type": "aoi_boundary", "area_ha": float(b_geom.area) / 10_000.0})],
                crs_name=b_crs,
                to_wgs84=export_wgs84,
            )
        )

    all_scenes = [
        m.provenance.input_scene or f"obs_{d}"
        for d, m in dated_maps
    ]
    any_fallback = any(m.provenance.is_fallback for _, m in dated_maps)
    prov = ProvenanceMetadata(
        prediction_source=base_map.provenance.prediction_source,
        is_fallback=any_fallback,
        scheme=internal_scheme,
        model_backend=base_map.provenance.model_backend,
        weights_path=base_map.provenance.weights_path,
        backbone_model=base_map.provenance.backbone_model or "terramind_v1_base",
        input_scene=" -> ".join(all_scenes),
        notes=[BFAST_PERSISTENCE_LIMITATION],
        scene_ids=all_scenes,
        model_version=DEFAULT_MODEL_VERSION,
    )

    obs_dates = [d for d, _ in dated_maps]
    manifest = build_reproducibility_manifest(
        module_name="module2_multi_date_change_detection",
        config=cfg.to_dict(),
        inputs_summary={
            "observation_dates": obs_dates,
            "scene_ids": all_scenes,
            "native_crs": native_crs,
            "grid_shape": list(base_map.shape),
            "has_boundary": boundary is not None,
        },
        outputs_summary={
            "total_area_ha": change_bundle["transition_matrix"]["total_area_ha"],
            "changed_area_ha": change_bundle["transition_matrix"]["changed_area_ha"],
            "change_polygon_count": len(change_bundle["change_polygons"]),
            "significant_change_count": len(change_bundle["significant_changes"]),
            "suppressed_spike_area_ha": change_bundle["persistence_summary"]["suppressed_spike_area_ha"],
            "persistence_verified": change_bundle["persistence_summary"]["persistence_verified"],
            "is_fallback": any_fallback,
        },
    )

    return ChangeDetectionPipelineResult(
        config=cfg,
        observation_dates=obs_dates,
        change_geojson=change_bundle["change_geojson"],
        before_geojson=before_fc,
        after_geojson=after_fc,
        boundary_geojson=boundary_fc,
        change_polygons=change_bundle["change_polygons"],
        significant_changes=change_bundle["significant_changes"],
        transition_matrix=change_bundle["transition_matrix"],
        persistence_summary=change_bundle["persistence_summary"],
        provenance=prov,
        manifest=manifest,
        manifest_hash=manifest["manifest_hash"],
        native_crs=native_crs,
        output_crs=output_crs,
    )


def build_change_demo_cache(
    output_dir: str | Path = DEFAULT_CHANGE_DEMO_DIR,
    weights_dir: str | Path = DEFAULT_WEIGHTS_DIR,
) -> dict[str, Any]:
    """Generate deterministic pre-cached multi-date change detection demos (`full` & `ps4`)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w_dir = Path(weights_dir)

    if not (w_dir / "land_cover_head_extended.npz").exists() or not (w_dir / "land_cover_head_4class.npz").exists():
        train_and_save_demo_classifier_heads(
            output_dir=w_dir,
            backend="numpy",
            river_embeddings_path=DEFAULT_RIVER_EMBEDDINGS,
        )

    # Karnataka Tumakuru-Malnad corridor boundary (EPSG:32643 -> ~76.85E, 14.01N)
    demo_boundary = Polygon(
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
        res = run_change_detection_pipeline(
            boundary=demo_boundary,
            boundary_crs="EPSG:32643",
            observations=[
                {
                    "date": "2024-02-10",
                    "start_date": "2024-01-15",
                    "end_date": "2024-02-10",
                    "scene_ids": ["S2A_MSIL2A_20240210_T43PFT"],
                    "transition_profile": "baseline",
                },
                {
                    "date": "2024-09-18",
                    "start_date": "2024-09-01",
                    "end_date": "2024-09-18",
                    "scene_ids": ["S2B_MSIL2A_20240918_T43PFT"],
                    "transition_profile": "mid_spike",
                },
                {
                    "date": "2025-02-14",
                    "start_date": "2025-01-20",
                    "end_date": "2025-02-14",
                    "scene_ids": ["S2A_MSIL2A_20250214_T43PFT"],
                    "transition_profile": "after",
                },
            ],
            scheme=scheme_key,
            mmu_ha=DEFAULT_CHANGE_MMU_HA,
            simplify_tolerance_m=DEFAULT_CHANGE_SIMPLIFY_M,
            min_persistence_observations=2,
            suppress_transient_spikes=True,
            use_demo_weights=True,
            weights_dir=w_dir,
            samples_dir=Path("__skip_staged_lookup__"),
            export_wgs84=False,
        )

        scen_dir = out_dir / f"karnataka_{scheme_key}"
        scen_dir.mkdir(parents=True, exist_ok=True)
        save_geojson(res.change_geojson, scen_dir / "change_polygons.geojson")
        save_geojson(res.before_geojson, scen_dir / "before_land_cover.geojson")
        save_geojson(res.after_geojson, scen_dir / "after_land_cover.geojson")
        if res.boundary_geojson is not None:
            save_geojson(res.boundary_geojson, scen_dir / "aoi_boundary.geojson")

        summary_payload = res.to_api_response()
        summary_payload.pop("layers", None)
        with (scen_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, sort_keys=True)

        report_index["scenarios"][f"karnataka_{scheme_key}"] = {
            "manifest_hash": res.manifest_hash,
            "changed_area_ha": res.transition_matrix["changed_area_ha"],
            "significant_change_count": len(res.significant_changes),
            "suppressed_spike_area_ha": res.persistence_summary["suppressed_spike_area_ha"],
            "scheme": scheme_key,
        }

    with (out_dir / "change_demo_report.json").open("w", encoding="utf-8") as f:
        json.dump(canonicalize(report_index), f, indent=2, sort_keys=True)
    return canonicalize(report_index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build pre-cached Module 2 Multi-Date Change Detection demo artifacts.")
    parser.add_argument("--output-dir", default=str(DEFAULT_CHANGE_DEMO_DIR))
    args = parser.parse_args()
    report = build_change_demo_cache(output_dir=args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
