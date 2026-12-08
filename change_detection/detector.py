"""Core multi-date transition matrix, persistence filter, and change polygon vectorizer.

Consumes ``LandCoverMap`` instances produced by ``land_cover_classification`` so
both modules share identical class taxonomies, confidence calibration, and CRS
alignment logic from ``site_feasibility.geometry_utils``.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from rasterio.features import shapes as rasterio_shapes
from rasterio.warp import Resampling
from shapely.geometry import shape as shapely_shape
from shapely.geometry.base import BaseGeometry

from site_feasibility.geometry_utils import (
    align_raster_to_grid,
    build_geojson_feature_collection,
    pixel_area_from_transform,
    rasterize_geometry_mask,
)
from site_feasibility.land_cover import LandCoverMap

from .schemas import (
    BFAST_PERSISTENCE_LIMITATION,
    ChangeDetectionConfig,
    ChangePolygonRecord,
    canonicalize,
    classify_transition,
)


def _align_land_cover_to_reference(ref: LandCoverMap, target: LandCoverMap) -> tuple[np.ndarray, np.ndarray]:
    """Align *target* labels and confidence onto *ref*'s exact grid using nearest-neighbor warp."""
    if (
        target.shape == ref.shape
        and target.transform == ref.transform
        and str(target.crs) == str(ref.crs)
    ):
        return target.labels.astype(np.int32), target.confidence.astype(np.float32)

    warped_labels_f = align_raster_to_grid(
        target.labels.astype(np.float32),
        target.transform,
        target.crs,
        ref.shape,
        ref.transform,
        ref.crs,
        resampling=Resampling.nearest,
        dst_nodata=float("nan"),
    )
    warped_labels = np.where(np.isfinite(warped_labels_f), np.rint(warped_labels_f), -1).astype(np.int32)
    warped_conf = align_raster_to_grid(
        target.confidence.astype(np.float32),
        target.transform,
        target.crs,
        ref.shape,
        ref.transform,
        ref.crs,
        resampling=Resampling.bilinear,
        dst_nodata=0.0,
    )
    return warped_labels, np.nan_to_num(warped_conf, nan=0.0).astype(np.float32)


def compute_multi_date_changes(
    dated_maps: Sequence[tuple[str, LandCoverMap]],
    config: ChangeDetectionConfig,
    *,
    export_wgs84: bool = False,
) -> dict[str, Any]:
    """Compute transition matrix, persistence summary, and vectorized change polygons."""
    if len(dated_maps) < 2:
        raise ValueError("Change detection requires at least 2 dated land cover observations.")

    baseline_date, base_map = dated_maps[0]
    final_date, _ = dated_maps[-1]
    class_names = list(base_map.class_names)
    n_classes = len(class_names)
    px_area_m2 = pixel_area_from_transform(base_map.transform)
    px_area_ha = px_area_m2 / 10_000.0

    aligned_labels: list[np.ndarray] = [base_map.labels.astype(np.int32)]
    aligned_confs: list[np.ndarray] = [base_map.confidence.astype(np.float32)]
    obs_dates: list[str] = [baseline_date]

    for obs_date, obs_map in dated_maps[1:]:
        if list(obs_map.class_names) != class_names:
            raise ValueError(
                f"Observation '{obs_date}' class scheme {obs_map.class_names} "
                f"does not match baseline scheme {tuple(class_names)}."
            )
        lbl, cnf = _align_land_cover_to_reference(base_map, obs_map)
        aligned_labels.append(lbl)
        aligned_confs.append(cnf)
        obs_dates.append(obs_date)

    base_lbl = aligned_labels[0]
    final_lbl = aligned_labels[-1]
    post_labels = aligned_labels[1:]
    n_post = len(post_labels)

    valid_mask = (base_lbl >= 0) & (base_lbl < n_classes) & (final_lbl >= 0) & (final_lbl < n_classes)
    for pl in post_labels:
        valid_mask &= (pl >= 0) & (pl < n_classes)

    # Count how many post-baseline observations match the final state AND differ from baseline
    raw_change_mask = valid_mask & (final_lbl != base_lbl)
    confirming_counts = np.zeros(base_map.shape, dtype=np.int32)
    any_intermediate_spike = np.zeros(base_map.shape, dtype=bool)

    for pl in post_labels:
        confirming_counts += (valid_mask & (pl == final_lbl) & (final_lbl != base_lbl)).astype(np.int32)
        any_intermediate_spike |= valid_mask & (pl != base_lbl)

    required_obs = min(max(1, int(config.min_persistence_observations)), n_post)
    persistence_verified = n_post >= int(config.min_persistence_observations)

    if persistence_verified and config.suppress_transient_spikes:
        effective_change_mask = raw_change_mask & (confirming_counts >= required_obs)
        # Transient spikes include intermediate changes that reverted by final_date
        # OR final changes not confirmed across required_obs observations
        suppressed_spike_mask = (any_intermediate_spike & ~effective_change_mask)
    else:
        effective_change_mask = raw_change_mask
        suppressed_spike_mask = (any_intermediate_spike & (final_lbl == base_lbl)) if n_post >= 2 else np.zeros(base_map.shape, dtype=bool)

    # Build effective final labels (reverting unconfirmed transient spikes to baseline when suppressed)
    effective_final_lbl = np.where(effective_change_mask, final_lbl, base_lbl)
    effective_final_lbl = np.where(valid_mask, effective_final_lbl, -1).astype(np.int32)

    # 1. C x C Transition Matrix (in hectares, pixels, and row/total shares)
    matrix_px = np.zeros((n_classes, n_classes), dtype=np.int64)
    if valid_mask.any():
        b_valid = base_lbl[valid_mask]
        f_valid = effective_final_lbl[valid_mask]
        np.add.at(matrix_px, (b_valid, f_valid), 1)

    matrix_ha = (matrix_px.astype(np.float64) * px_area_ha)
    total_valid_ha = float(matrix_ha.sum())
    unchanged_ha = float(np.trace(matrix_ha))
    changed_ha = max(0.0, total_valid_ha - unchanged_ha)

    net_by_class: list[dict[str, Any]] = []
    for idx, cname in enumerate(class_names):
        before_ha = float(matrix_ha[idx, :].sum())
        after_ha = float(matrix_ha[:, idx].sum())
        delta_ha = after_ha - before_ha
        net_by_class.append(
            {
                "class": cname,
                "before_ha": before_ha,
                "after_ha": after_ha,
                "net_delta_ha": delta_ha,
                "pct_change": ((delta_ha / before_ha) * 100.0) if before_ha > 0.0 else None,
            }
        )

    transition_matrix = canonicalize(
        {
            "classes": class_names,
            "before_date": baseline_date,
            "after_date": final_date,
            "observation_dates": obs_dates,
            "matrix_ha": matrix_ha.tolist(),
            "matrix_pixels": matrix_px.tolist(),
            "total_area_ha": total_valid_ha,
            "unchanged_area_ha": unchanged_ha,
            "changed_area_ha": changed_ha,
            "change_fraction": (changed_ha / total_valid_ha) if total_valid_ha > 0.0 else 0.0,
            "net_change_by_class": net_by_class,
        }
    )

    # 2. Vectorize Change Polygons encoded by transition code = from_idx * n_classes + to_idx + 1
    transition_code = np.zeros(base_map.shape, dtype=np.int32)
    transition_code[effective_change_mask] = (
        base_lbl[effective_change_mask] * n_classes + effective_final_lbl[effective_change_mask] + 1
    )

    joint_conf = np.minimum(aligned_confs[0], aligned_confs[-1])
    mmu_m2 = max(0.0, float(config.mmu_ha) * 10_000.0)
    simplify_tol = max(0.0, float(config.simplify_tolerance_m))

    candidates: list[tuple[BaseGeometry, int, int, float, int]] = []
    mmu_filtered_count = 0

    for geom_dict, raw_code in rasterio_shapes(
        transition_code,
        mask=(transition_code > 0),
        transform=base_map.transform,
    ):
        code = int(raw_code) - 1
        if code < 0:
            continue
        from_idx = code // n_classes
        to_idx = code % n_classes
        geom = shapely_shape(geom_dict)
        if geom.is_empty:
            continue
        if float(geom.area) < mmu_m2:
            mmu_filtered_count += 1
            continue
        if simplify_tol > 0.0:
            simp = geom.simplify(simplify_tol, preserve_topology=True)
            if not simp.is_empty and simp.is_valid:
                geom = simp

        pmask = rasterize_geometry_mask(geom, base_map.shape, base_map.transform, all_touched=False)
        if not pmask.any():
            pmask = rasterize_geometry_mask(geom, base_map.shape, base_map.transform, all_touched=True)
        m_conf = float(np.nanmean(joint_conf[pmask])) if pmask.any() else float(np.nanmean(joint_conf))
        med_confirm = int(np.median(confirming_counts[pmask])) if pmask.any() else required_obs
        candidates.append((geom, from_idx, to_idx, m_conf, med_confirm))

    # Sort deterministically: critical/high severity first, then area descending
    severity_rank = {"critical": 0, "high": 1, "moderate": 2, "soft_flag": 3, "pass": 4, "info": 5}
    candidates.sort(
        key=lambda item: (
            severity_rank.get(
                classify_transition(class_names[item[1]], class_names[item[2]])[1],
                9,
            ),
            -float(item[0].area),
        )
    )

    records: list[ChangePolygonRecord] = []
    feature_pairs: list[tuple[BaseGeometry, dict[str, Any]]] = []

    for idx, (geom, from_idx, to_idx, m_conf, confirm_cnt) in enumerate(candidates, start=1):
        from_cls = class_names[from_idx]
        to_cls = class_names[to_idx]
        category, severity, is_sig = classify_transition(from_cls, to_cls)
        area_m2 = float(geom.area)
        area_ha = area_m2 / 10_000.0
        is_pers = bool(persistence_verified and confirm_cnt >= required_obs)
        p_status = (
            "confirmed_persistent"
            if is_pers
            else ("two_date_unverified" if n_post < 2 else "single_observation_spike")
        )
        rec = ChangePolygonRecord(
            change_id=f"chg_{idx:03d}",
            from_class=from_cls,
            to_class=to_cls,
            transition=f"{from_cls}->{to_cls}",
            transition_label=f"{from_cls} -> {to_cls}",
            change_category=category,
            severity=severity,
            is_significant=is_sig,
            area_ha=area_ha,
            area_m2=area_m2,
            mean_confidence=m_conf,
            before_date=baseline_date,
            after_date=final_date,
            persistence_status=p_status,
            is_persistent=is_pers,
            confirming_observations=int(confirm_cnt),
            post_observations_evaluated=n_post,
        )
        records.append(rec)
        feature_pairs.append((geom, rec.to_properties()))

    crs_str = str(base_map.crs) if base_map.crs is not None else "EPSG:32633"
    change_fc = build_geojson_feature_collection(feature_pairs, crs_name=crs_str, to_wgs84=export_wgs84)
    suppressed_px = int(suppressed_spike_mask.sum())
    suppressed_ha = float(suppressed_px) * px_area_ha

    persistence_summary = canonicalize(
        {
            "observations_evaluated": len(dated_maps),
            "post_baseline_observations": n_post,
            "min_persistence_observations_required": int(config.min_persistence_observations),
            "persistence_verified": persistence_verified,
            "suppress_transient_spikes": bool(config.suppress_transient_spikes),
            "suppressed_spike_pixels": suppressed_px,
            "suppressed_spike_area_ha": suppressed_ha,
            "mmu_filtered_polygons": mmu_filtered_count,
            "methodology_note": BFAST_PERSISTENCE_LIMITATION,
        }
    )

    change_fc["metadata"] = canonicalize(
        {
            "before_date": baseline_date,
            "after_date": final_date,
            "observation_dates": obs_dates,
            "persistence": persistence_summary,
        }
    )

    return {
        "change_geojson": canonicalize(change_fc),
        "change_polygons": [r.to_properties() for r in records],
        "significant_changes": [r.to_properties() for r in records if r.is_significant],
        "transition_matrix": transition_matrix,
        "persistence_summary": persistence_summary,
    }
