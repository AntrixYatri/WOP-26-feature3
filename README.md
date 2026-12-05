# TerraMind Sentinel-2 Inference Package

A small, reusable Python package for extracting feature embeddings from
Sentinel-2 Level-2A GeoTIFFs using IBM-ESA **TerraMind 1.0 Base** through
**TerraTorch**.

The original workspace was a set of one-off experimental scripts. This package
turns the working pipeline into reusable functions plus a command-line
interface so a model can be loaded once and applied to many images.

---

## 1. Project Overview

- **Goal:** turn a Sentinel-2 GeoTIFF into numeric feature vectors.
- **Input:** one Sentinel-2 L2A GeoTIFF (13-band, B10 removed internally → 12).
- **Output:** two NumPy arrays per image:
  - patch embeddings, shape `(1, 196, 768)`
  - pooled features, shape `(1, 768)`
- **Not included:** training, fine-tuning, or a classifier. This package only
  produces embeddings. A downstream task (classification, clustering,
  retrieval, regression) needs its own labelled training data and model.

## 2. What is TerraMind?

TerraMind is a family of geospatial foundation models from IBM and ESA. It is a
multi-modal transformer backbone pretrained on large amounts of Earth
observation data. Here it is used purely as a **frozen feature extractor**: we
load pretrained weights, run a forward pass, and keep the embeddings. We do not
train the foundation model.

## 3. What are we using it for?

Given a Sentinel-2 L2A image, TerraMind converts it into:

- **Patch embeddings** — one 768-dim vector per spatial patch (196 patches for
  a 224×224 input).
- **Pooled features** — a single 768-dim vector summarizing the whole image
  (mean over the 196 patches).

These vectors can be stored and later fed to any downstream model.

## 4. Model Details

| Item | Value |
|---|---|
| Model | IBM-ESA TerraMind 1.0 Base |
| Identifier | `terramind_v1_base` |
| Framework | TerraTorch (`terratorch.registry.BACKBONE_REGISTRY`) |
| Modality | `S2L2A` (Sentinel-2 Level-2A) |
| Input channels | 12 |
| Input resolution | 224 × 224 |
| Pretrained | Yes (`pretrained=True`) |
| Checkpoint size | ~1.52 GB (downloaded and cached automatically) |

## 5. Architecture and Feature Extraction Workflow

```
GeoTIFF (13 bands, H×W)
        │
        ▼
Remove B10 (index 10)  → 12 bands
        │
        ▼
float32, divide by 10000 if max > 2.0
        │
        ▼
Bilinear resize to 224×224, add batch dim  → (1, 12, 224, 224)
        │
        ▼
TerraMind backbone forward pass
        │
        ▼
Output is a list of 12 tensors, each (1, 196, 768)
        │
        ▼
Take final layer: output[-1]  → (1, 196, 768)   [patch embeddings]
        │
        ▼
Mean over patch axis (axis=1)  → (1, 768)       [pooled features]
```

The model returns a **list of 12 tensors** (one per transformer layer). The
existing pipeline uses the **last element** (`output[-1]`) as the final-layer
features. This behavior is preserved exactly.

## 6. Repository Structure

```
TerraMind-Sentinel2/
├── README.md
├── requirements.txt
├── .gitignore
├── inference_sentinel2.py      # reusable functions + CLI
├── verify_install.py           # environment checks
├── test_model.py               # pretrained model smoke test
├── sample_data/
│   ├── .gitkeep
│   └── River_2.tif             # optional small sample (107 KB)
├── sample_outputs/
│   ├── .gitkeep
│   ├── README.md
│   ├── River_2_embeddings.npy          # example output from a previous run
│   └── River_2_pooled_features.npy     # example output from a previous run
├── outputs/
│   └── .gitkeep
└── tests/
    ├── __init__.py
    └── test_preprocessing.py
```

## 7. Hardware Requirements

- **GPU:** optional but strongly recommended. CUDA-capable NVIDIA GPU.
  Tested on an NVIDIA GeForce RTX 3050 6 GB Laptop GPU.
- **CPU:** works, but inference is slower.
- **Disk:** ~2 GB free for the pretrained checkpoint cache.

## 8. Software Requirements

- Python 3.9 or newer.
- PyTorch (CUDA build recommended).
- TerraTorch.
- Rasterio.
- NumPy.

## 9. Tested Environment

This package was built and tested on the following environment:

| Component | Version |
|---|---|
| OS | Windows 11 |
| Python | 3.14.7 |
| torch | 2.14.1+cu126 |
| torchvision | 0.29.1+cu126 |
| terratorch | 1.2.14 |
| rasterio | 1.5.2 |
| numpy | 2.5.4 |
| timm | 1.0.31 |
| GPU | NVIDIA RTX 3050 6 GB (CUDA available) |

Other versions may work; these are the versions actually used here.

## 10. Installation on Windows

Open **PowerShell** in the `TerraMind-Sentinel2` directory.

## 11. Virtual Environment Setup

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

## 12. PyTorch CUDA Installation

Install PyTorch first, choosing the CUDA build that matches your driver. For
the CUDA 12.6 build used in testing:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

For CPU-only:

```powershell
pip install torch torchvision
```

Check the official PyTorch install selector if you need a different CUDA
version.

## 13. TerraTorch Installation

```powershell
pip install terratorch
```

TerraTorch pulls in supporting packages such as `timm`. Installing PyTorch
first (step 12) avoids pip replacing your CUDA build.

## 14. Dependency Installation

```powershell
pip install -r requirements.txt
```

## 15. Environment Verification

```powershell
python verify_install.py
```

This prints `PASS`/`FAIL` for Python, PyTorch, CUDA, GPU name, Rasterio,
NumPy, TerraTorch, and the TerraMind registry entry. It does **not** install
anything. If CUDA is unavailable, CPU inference is still possible.

To run the preprocessing unit tests (no model download required):

```powershell
python -m unittest discover -s tests -v
```

Alternatively:

```powershell
python tests/test_preprocessing.py
```

## 16. Model Loading

The model is built with:

```python
from terratorch.registry import BACKBONE_REGISTRY

model = BACKBONE_REGISTRY.build(
    "terramind_v1_base",
    pretrained=True,
    modalities=["S2L2A"],
)
```

In this package, use `load_model()` instead. It resolves the device, builds the
model, moves it to the device, sets `eval()`, and caches it per device so it is
not rebuilt for every image:

```python
from inference_sentinel2 import load_model

model = load_model()              # auto: CUDA if available, else CPU
model = load_model(device="cpu")  # force CPU
```

Pretrained weights are downloaded automatically on first use and cached by the
Hugging Face hub (`~/.cache/huggingface`). Teammates do **not** need to train
the foundation model.

## 17. Sentinel-2 Input Requirements

- A GeoTIFF readable by Rasterio.
- Standard Sentinel-2 L2A band layout with **13 bands** (B10 removed
  internally), or an already-reduced **12-band** file.
- Non-empty spatial dimensions.
- Finite pixel values (no NaN/Inf).
- Integer reflectance scaled by 10000 is supported (auto-detected).

## 18. Sentinel-2 Band Information

Standard Sentinel-2 L2A has 13 bands:

`B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12`

TerraMind S2L2A expects **12 bands**, so `B10` (the cirrus band) is removed.
In 0-based Python indexing, B10 is **index 10**.

> **Assumption:** removing index 10 equals removing B10 only if the GeoTIFF
> follows the standard Sentinel-2 band order. Always verify band ordering
> against the raster metadata (`inspect_bands.py` in the original workspace
> prints band descriptions/tags). The removal index is configurable via the
> `drop_band_index` argument to `preprocess_sentinel2()`.

## 19. Preprocessing Pipeline

Implemented in `preprocess_sentinel2()`:

1. Read the GeoTIFF with Rasterio → `(bands, height, width)`.
2. Validate the file exists, is readable, is 3D, and has valid dimensions.
3. If 13 bands, remove band index 10 (B10). If 12 bands, leave unchanged.
4. Validate the result has 12 bands.
5. Convert to `float32`.
6. Reject non-finite values.
7. If `max > 2.0`, divide by 10000 (integer reflectance scaling).
8. Convert to a tensor and add a batch dimension → `(1, C, H, W)`.
9. Bilinear resize to `output_size × output_size` (`align_corners=False`).
10. Validate 12 channels and return the tensor.

No additional normalization is applied. Scaling, interpolation, channel
ordering, and output extraction match the original experiment.

## 20. Running Inference

```powershell
python inference_sentinel2.py --input sample_data/River_2.tif
```

With options:

```powershell
python inference_sentinel2.py --input sample_data/River_2.tif --output-dir outputs --device auto --image-size 224
```

Outputs are written to `outputs/`:

```
outputs/River_2_embeddings.npy
outputs/River_2_pooled_features.npy
```

If a file already exists, a numeric suffix is added instead of overwriting.

## 21. CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--input` | (required) | Path to a Sentinel-2 GeoTIFF. |
| `--output-dir` | `outputs` | Directory for `.npy` outputs. |
| `--device` | `auto` | `auto`, `cuda`, or `cpu`. |
| `--image-size` | `224` | Square resize size. |
| `--help` | — | Show usage. |

## 22. Python API Usage

```python
from inference_sentinel2 import load_model, extract_features, save_embeddings

model = load_model()

embeddings, pooled_features = extract_features(
    "sample_data/River_2.tif",
    model=model,
)

save_embeddings(
    embeddings,
    pooled_features,
    output_dir="outputs",
    image_name="River_2",
)
```

Reuse the same `model` object across images — do not call `load_model()` for
every request.

## 23. Loading Generated `.npy` Files

```python
import numpy as np

embeddings = np.load("outputs/River_2_embeddings.npy")
pooled = np.load("outputs/River_2_pooled_features.npy")

print(embeddings.shape)  # (1, 196, 768)
print(pooled.shape)      # (1, 768)
print(embeddings.dtype)  # float32
```

## 24. Understanding Patch Embeddings

Shape: `(1, 196, 768)`

- **1** — batch size (one image).
- **196** — number of spatial patches. A 224×224 input with 16×16 patches gives
  `14 × 14 = 196` patches.
- **768** — feature dimension per patch.

Each patch vector describes one 16×16 region of the image. Use patch embeddings
when spatial layout matters (segmentation, localization, dense tasks).

## 25. Understanding Pooled Embeddings

Shape: `(1, 768)`

Produced by **mean pooling**: averaging the 196 patch vectors along the patch
axis (`axis=1`). It is one compact vector per image. Use pooled embeddings for
image-level tasks (scene classification, similarity search, retrieval).

## 26. Integrating Embeddings into Downstream Applications

Example loop that processes many images with a single loaded model:

```python
from pathlib import Path
from inference_sentinel2 import load_model, extract_features, save_embeddings

model = load_model()

for image_path in Path("sample_data").glob("*.tif"):
    embeddings, pooled = extract_features(str(image_path), model=model)
    save_embeddings(embeddings, pooled, output_dir="outputs", image_name=image_path.stem)
```

Passing features to a downstream classifier (illustrative — the classifier
must be trained on your own labelled data):

```python
import numpy as np

# X: (n_images, 768) pooled features collected from many images
# y: (n_images,) task labels
# from sklearn.linear_model import LogisticRegression
# clf = LogisticRegression(max_iter=1000).fit(X, y)
```

When to use which:

- **Pooled embeddings** — one label per image (scene classification).
- **Patch embeddings** — per-region predictions (segmentation, detection).

Load the model once per process. Rebuilding the 1.5 GB model per request is
slow and unnecessary. A downstream classifier needs its own task-specific
training data; this package does not include one.

## 27. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA was requested but is not available` | Use `--device cpu` or `--device auto`. |
| `Input image not found` | Check the `--input` path. |
| `Expected 13 ... got N` | Verify the GeoTIFF band count/order. |
| `Raster contains non-finite pixel values` | Clean or mask NaN/Inf in the source raster. |
| Slow first run | First run downloads the ~1.52 GB checkpoint. |
| Out of memory on GPU | Use `--device cpu`, or free GPU memory. |
| `terratorch` import error | Reinstall with `pip install terratorch`. |

## 28. Frequently Asked Questions

**Do I need to train TerraMind?** No. Pretrained weights are used as-is.

**Do teammates need the dataset?** No. Only a GeoTIFF to run inference on.

**Are the weights downloaded again?** No, after the first download they are
cached in `~/.cache/huggingface`.

**Can I run on CPU?** Yes. It is slower but produces the same shapes.

**Are the numbers in `sample_outputs/` from this exact run?** They are example
outputs copied from a previous run of the original pipeline on
`sample_data/River_2.tif`.

**Does this classify land cover?** No. It only produces embeddings. Any
classification accuracy would depend on a separate downstream model and data.

## 29. Feature 3: Telecom, Power Grid & Renewable Site Feasibility

The `site_feasibility/` package bridges TerraMind embeddings (or Sentinel-2
GeoTIFFs) into land cover classes/polygons and three site-screening sub-modules:

- **Downstream Land Cover Layer** (`site_feasibility/land_cover.py`): supports
  both 4-class (`water`, `urban`, `forest`, `agriculture`) and extended 6-class
  (`+ barren`, `plantation`) schemes, a trainable/loadable classifier head
  (`numpy`, `sklearn`, or `torch` backend), deterministic fallbacks when weights
  are absent (clearly flagged in `provenance`), GeoJSON vectorization, and
  parcel/corridor zonal summaries.
- **Sub-module A — Telecom RF Clutter & Attenuation**
  (`site_feasibility/telecom_rf.py`): maps land cover to clutter categories
  (`dense_vegetation`, `open`, `suburban`, `dense_urban`, `water`), computes
  segment lengths, estimates ITU-R P.833-style vegetation loss + per-km clutter
  loss with canopy height (raster or flagged class-based fallback), and outputs
  recommended tower height, coverage risk, and alternate site rankings
  (pre-screening only; not a ray-tracing RF tool).
- **Sub-module B — Transmission Corridor Vegetation Encroachment**
  (`site_feasibility/transmission.py`): buffers corridor polylines by
  RoW half-width + safety margin, computes tree canopy fraction, multi-date
  change (before/after land cover or TerraMind embeddings), and canopy height
  clearance risk, ranking spans for drone/LiDAR inspection.
- **Sub-module C — Solar & Utility Site Screening**
  (`site_feasibility/solar_screening.py`): applies configurable hard exclusions
  (protected areas, water/wetlands, dense urban, DEM slope threshold), soft
  exclusions (prime irrigated cropland with NDVI/multi-season greenness,
  plantations), and explainable multi-factor scoring with GeoJSON + summary
  outputs and deterministic SHA-256 manifest hashes.

### Running Feature 3 via CLI

```powershell
python -m site_feasibility `
  --raster sample_data/River_2.tif `
  --scheme extended `
  --links links.geojson `
  --corridors corridors.geojson `
  --parcels parcels.geojson `
  --output-dir outputs/site_feasibility
```

### Running All Unit & Integration Tests

```powershell
python -m unittest discover -s tests -v
```

---

## 30. References

- IBM-ESA TerraMind 1.0 Base model card:
  `ibm-esa-geospatial/TerraMind-1.0-base` on Hugging Face.
- TerraTorch: IBM's geospatial fine-tuning toolkit for foundation models
  (GitHub: `IBM/terratorch`).
- TerraMind paper: "TerraMind: Large-Scale Generative Multimodality for Earth
  Observation" (IBM-ESA).
- Rasterio documentation for GeoTIFF reading.
