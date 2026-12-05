"""Reproducible training & checkpoint workflow for ``LandCoverClassifierHead``.

Fits and saves deterministic ``LandCoverClassifierHead`` checkpoints for both
the 4-class (``water``, ``urban``, ``forest``, ``agriculture``) and extended
6-class (``+ barren``, ``plantation``) schemes over 768-dim TerraMind embeddings.

When ``sample_outputs/River_2_embeddings.npy`` is present, its real TerraMind
patch embeddings anchor the ``water`` class distribution while deterministic
orthogonal class prototypes generate separated synthetic training manifolds for
the remaining classes. Note that these checkpoints are intended for workflow
verification and demos; production accuracy requires labeled regional TerraMind
embeddings.

Usage
-----
    python -m site_feasibility.train_head --output-dir outputs/demo_weights
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .land_cover import LandCoverClassifierHead
from .schemas import (
    EXTENDED_CLASS_SCHEME,
    FOUR_CLASS_SCHEME,
    canonicalize,
    get_class_names,
    normalize_scheme_name,
)


def build_class_prototypes(
    scheme: str = FOUR_CLASS_SCHEME,
    embedding_dim: int = 768,
    seed: int = 20260415,
    river_embeddings_path: str | Path | None = None,
) -> np.ndarray:
    """Build deterministic unit-norm class prototype vectors of shape ``(C, D)``."""
    normalized = normalize_scheme_name(scheme)
    class_names = get_class_names(normalized)
    num_classes = len(class_names)

    rng = np.random.default_rng(seed + 17 * num_classes + embedding_dim)
    # Orthogonal QR basis so classes are cleanly separated in 768-dim space
    mat = rng.standard_normal((embedding_dim, num_classes)).astype(np.float64)
    q, _ = np.linalg.qr(mat)
    prototypes = q.T.astype(np.float32)  # (C, D)

    # If real River_2 TerraMind patch embeddings exist, anchor the 'water' prototype
    if river_embeddings_path is not None:
        rpath = Path(river_embeddings_path)
        if rpath.exists():
            arr = np.load(rpath).astype(np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 2 and arr.shape[1] == embedding_dim:
                mean_vec = arr.mean(axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-6:
                    prototypes[0] = (mean_vec / norm).astype(np.float32)

    # Normalize all prototypes to unit length
    norms = np.clip(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-8, None)
    return (prototypes / norms).astype(np.float32)


def generate_training_embeddings(
    scheme: str = FOUR_CLASS_SCHEME,
    samples_per_class: int = 60,
    embedding_dim: int = 768,
    noise_std: float = 0.08,
    seed: int = 20260415,
    river_embeddings_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic ``(X, y, prototypes)`` for fitting a classifier head."""
    prototypes = build_class_prototypes(
        scheme=scheme,
        embedding_dim=embedding_dim,
        seed=seed,
        river_embeddings_path=river_embeddings_path,
    )
    num_classes = prototypes.shape[0]
    rng = np.random.default_rng(seed + 101 * num_classes)

    X_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []

    # Include real River_2 patch samples in the water class if available
    real_water: np.ndarray | None = None
    if river_embeddings_path is not None and Path(river_embeddings_path).exists():
        arr = np.load(river_embeddings_path).astype(np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 2 and arr.shape[1] == embedding_dim:
            norms = np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8, None)
            real_water = (arr / norms).astype(np.float32)

    for cls_idx in range(num_classes):
        if cls_idx == 0 and real_water is not None and real_water.shape[0] >= samples_per_class:
            # Deterministic evenly spaced slice of real River_2 patches
            idx = np.linspace(0, real_water.shape[0] - 1, samples_per_class, dtype=int)
            samples = real_water[idx]
        else:
            noise = rng.normal(0.0, noise_std, size=(samples_per_class, embedding_dim)).astype(np.float32)
            samples = prototypes[cls_idx][None, :] + noise
        X_parts.append(samples)
        y_parts.append(np.full(samples_per_class, cls_idx, dtype=np.int64))

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts)
    return X, y, prototypes


def train_and_save_classifier_head(
    output_path: str | Path,
    scheme: str = FOUR_CLASS_SCHEME,
    backend: str = "numpy",
    samples_per_class: int = 60,
    embedding_dim: int = 768,
    river_embeddings_path: str | Path | None = "sample_outputs/River_2_embeddings.npy",
    seed: int = 20260415,
) -> dict[str, Any]:
    """Train a ``LandCoverClassifierHead`` and persist its weights to *output_path*."""
    normalized = normalize_scheme_name(scheme)
    X, y, _ = generate_training_embeddings(
        scheme=normalized,
        samples_per_class=samples_per_class,
        embedding_dim=embedding_dim,
        seed=seed,
        river_embeddings_path=river_embeddings_path,
    )

    # Deterministic 80/20 stratified split for validation accuracy check
    train_idx: list[int] = []
    val_idx: list[int] = []
    n_classes = len(get_class_names(normalized))
    for c in range(n_classes):
        start = c * samples_per_class
        split = start + int(samples_per_class * 0.8)
        train_idx.extend(range(start, split))
        val_idx.extend(range(split, start + samples_per_class))

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    head = LandCoverClassifierHead(
        scheme=normalized,
        backend=backend,
        embedding_dim=embedding_dim,
        random_state=42,
    )
    head.fit(X_train, y_train, epochs=180, lr=0.1)

    train_acc = float((head.predict(X_train) == y_train).mean())
    val_acc = float((head.predict(X_val) == y_val).mean())
    saved_path = head.save(output_path)

    return canonicalize(
        {
            "scheme": normalized,
            "class_names": list(head.class_names),
            "backend": head.backend,
            "embedding_dim": head.embedding_dim,
            "samples_per_class": samples_per_class,
            "anchored_with_river2_embeddings": bool(
                river_embeddings_path is not None and Path(river_embeddings_path).exists()
            ),
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "weights_path": str(saved_path),
            "note": (
                "Starter demo weights anchored on River_2 embeddings + synthetic class "
                "manifolds. Retrain on labeled regional TerraMind embeddings for production."
            ),
        }
    )


def train_and_save_demo_classifier_heads(
    output_dir: str | Path = "outputs/demo_weights",
    backend: str = "numpy",
    river_embeddings_path: str | Path | None = "sample_outputs/River_2_embeddings.npy",
) -> dict[str, Any]:
    """Train and save both 4-class and extended 6-class classifier head checkpoints."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ext = ".npz" if backend == "numpy" else (".pt" if backend == "torch" else ".pkl")

    summary_4 = train_and_save_classifier_head(
        out / f"land_cover_head_4class{ext}",
        scheme=FOUR_CLASS_SCHEME,
        backend=backend,
        river_embeddings_path=river_embeddings_path,
    )
    summary_6 = train_and_save_classifier_head(
        out / f"land_cover_head_extended{ext}",
        scheme=EXTENDED_CLASS_SCHEME,
        backend=backend,
        river_embeddings_path=river_embeddings_path,
    )

    manifest = canonicalize({"4class": summary_4, "extended": summary_6})
    meta_path = out / "training_summary.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
    manifest["training_summary_json"] = str(meta_path)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and save starter LandCoverClassifierHead checkpoints (4-class & extended)."
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/demo_weights",
        help="Directory to write saved classifier weights (default: outputs/demo_weights).",
    )
    parser.add_argument(
        "--backend",
        default="numpy",
        choices=["numpy", "sklearn", "torch"],
        help="Classifier head backend (default: numpy).",
    )
    parser.add_argument(
        "--river-embeddings",
        default="sample_outputs/River_2_embeddings.npy",
        help="Optional River_2 TerraMind patch embeddings .npy to anchor the water class.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = train_and_save_demo_classifier_heads(
        output_dir=args.output_dir,
        backend=args.backend,
        river_embeddings_path=args.river_embeddings,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
