"""Shared schemas, land cover taxonomies, and deterministic manifest utilities.

This module defines the land cover class schemes, provenance metadata structures,
and canonical JSON / SHA-256 hashing helpers used across all Feature 3
site-feasibility sub-modules to guarantee reproducible outputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Land cover schemes
# ---------------------------------------------------------------------------

FOUR_CLASS_SCHEME = "4class"
EXTENDED_CLASS_SCHEME = "extended"
UNCERTAIN_CLASS_NAME = "uncertain"

FOUR_CLASS_NAMES: tuple[str, ...] = (
    "water",
    "urban",
    "forest",
    "agriculture",
)

EXTENDED_CLASS_NAMES: tuple[str, ...] = (
    "water",
    "urban",
    "forest",
    "agriculture",
    "barren",
    "plantation",
)

SCHEME_TO_CLASSES: dict[str, tuple[str, ...]] = {
    FOUR_CLASS_SCHEME: FOUR_CLASS_NAMES,
    "4": FOUR_CLASS_NAMES,
    "ps4": FOUR_CLASS_NAMES,
    EXTENDED_CLASS_SCHEME: EXTENDED_CLASS_NAMES,
    "6class": EXTENDED_CLASS_NAMES,
    "6": EXTENDED_CLASS_NAMES,
}

# Deterministic class-based canopy / structure height fallback (meters)
# Used when an optional canopy height raster is not provided.
DEFAULT_CLASS_CANOPY_HEIGHT_M: dict[str, float] = {
    "water": 0.0,
    "barren": 0.2,
    "agriculture": 1.2,
    "uncertain": 8.0,
    "plantation": 10.0,
    "urban": 12.0,
    "forest": 18.0,
}


def normalize_scheme_name(scheme: str) -> str:
    """Normalize a scheme alias to ``'4class'`` or ``'extended'``."""
    key = str(scheme).strip().lower()
    if key in (FOUR_CLASS_SCHEME, "4", "ps4"):
        return FOUR_CLASS_SCHEME
    if key in (EXTENDED_CLASS_SCHEME, "6class", "6"):
        return EXTENDED_CLASS_SCHEME
    raise ValueError(
        f"Unsupported land cover scheme {scheme!r}. "
        f"Expected one of {sorted(SCHEME_TO_CLASSES)}."
    )


def normalize_class_label(label: str) -> str:
    """Normalize teammate class label aliases (e.g. 'type uncertain' -> 'uncertain')."""
    key = str(label).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "built_up": "urban",
        "builtup": "urban",
        "settlement": "urban",
        "cropland": "agriculture",
        "crop": "agriculture",
        "tree": "forest",
        "trees": "forest",
        "bare": "barren",
        "bare_soil": "barren",
        "type_uncertain": UNCERTAIN_CLASS_NAME,
        "tree_uncertain": UNCERTAIN_CLASS_NAME,
        "uncertain_tree": UNCERTAIN_CLASS_NAME,
        "unknown": UNCERTAIN_CLASS_NAME,
    }
    return aliases.get(key, key)


def get_class_names(scheme: str = FOUR_CLASS_SCHEME) -> tuple[str, ...]:
    """Return the ordered tuple of land cover class names for *scheme*."""
    normalized = normalize_scheme_name(scheme)
    return SCHEME_TO_CLASSES[normalized]


def get_class_to_index(scheme: str = FOUR_CLASS_SCHEME) -> dict[str, int]:
    """Return mapping ``{class_name: class_index}`` for *scheme*."""
    return {name: idx for idx, name in enumerate(get_class_names(scheme))}


# ---------------------------------------------------------------------------
# Provenance & reproducibility
# ---------------------------------------------------------------------------

@dataclass
class ProvenanceMetadata:
    """Explicit provenance record for land cover predictions and derived layers.

    Optional teammate-integration fields (``scene_ids``, ``model_version``,
    ``input_hashes``, ``upstream_provenance``) are omitted from ``to_dict()``
    when ``None`` so existing deterministic manifest hashes stay unchanged.
    """

    prediction_source: str  # "fitted_model" | "preclassified_input" | "heuristic_spectral_fallback" | "embedding_prototype_fallback"
    is_fallback: bool
    scheme: str
    model_backend: str | None = None
    weights_path: str | None = None
    backbone_model: str | None = None
    input_scene: str | None = None
    notes: list[str] = field(default_factory=list)
    scene_ids: list[str] | None = None
    model_version: str | None = None
    input_hashes: dict[str, str] | None = None
    upstream_provenance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        base = {
            "prediction_source": self.prediction_source,
            "is_fallback": self.is_fallback,
            "scheme": self.scheme,
            "model_backend": self.model_backend,
            "weights_path": self.weights_path,
            "backbone_model": self.backbone_model,
            "input_scene": self.input_scene,
            "notes": list(self.notes),
        }
        if self.scene_ids is not None:
            base["scene_ids"] = list(self.scene_ids)
        if self.model_version is not None:
            base["model_version"] = self.model_version
        if self.input_hashes is not None:
            base["input_hashes"] = dict(self.input_hashes)
        if self.upstream_provenance is not None:
            base["upstream_provenance"] = dict(self.upstream_provenance)
        return base


def canonicalize(obj: Any, ndigits: int = 6) -> Any:
    """Convert *obj* into a deterministic, JSON-serializable structure.

    * Floats (and NumPy floats) are rounded to *ndigits* decimal places.
      Non-finite floats become ``None``.
    * NumPy integers / booleans become native Python ``int`` / ``bool``.
    * NumPy arrays become nested lists.
    * ``Path`` objects become POSIX strings.
    * Dictionaries have string keys sorted deterministically during serialization.
    """
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        rounded = round(val, ndigits)
        # Avoid negative zero (-0.0) differences across platforms
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, np.ndarray):
        return canonicalize(obj.tolist(), ndigits=ndigits)
    if isinstance(obj, dict):
        return {str(k): canonicalize(v, ndigits=ndigits) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [canonicalize(item, ndigits=ndigits) for item in obj]
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return canonicalize(obj.to_dict(), ndigits=ndigits)
    return str(obj)


def canonical_json(obj: Any, ndigits: int = 6) -> str:
    """Serialize *obj* to a canonical compact JSON string."""
    return json.dumps(
        canonicalize(obj, ndigits=ndigits),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def compute_manifest_hash(payload: Any, ndigits: int = 6) -> str:
    """Compute a deterministic SHA-256 hex digest over *payload*."""
    encoded = canonical_json(payload, ndigits=ndigits).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_reproducibility_manifest(
    module_name: str,
    config: dict[str, Any],
    inputs_summary: dict[str, Any],
    outputs_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build a standardized reproducibility manifest with SHA-256 digest."""
    body = {
        "module": module_name,
        "config": canonicalize(config),
        "inputs": canonicalize(inputs_summary),
        "outputs": canonicalize(outputs_summary),
    }
    manifest_hash = compute_manifest_hash(body)
    return {
        **body,
        "manifest_hash": manifest_hash,
    }
