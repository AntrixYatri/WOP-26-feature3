# Feature 3 Demo Cheat-Sheet — TerraMind-Sentinel2

Quick reference for live demos, API calls, verified SHA-256 manifest hashes, Karnataka scenario numbers, and judge Q&A.

---

## 1. Startup Command & Live URLs

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.app:app --reload --port 8000
```

| Purpose | URL |
|---|---|
| Interactive Map & Report Viewer | `http://127.0.0.1:8000/` |
| Health & Readiness Check | `http://127.0.0.1:8000/health` |
| Cached Karnataka Scenario | `http://127.0.0.1:8000/v1/feasibility/demo?scenario=karnataka` |
| Cached Default Demo (Fitted) | `http://127.0.0.1:8000/v1/feasibility/demo?scenario=default&mode=fitted` |
| Cached Default Demo (Fallback) | `http://127.0.0.1:8000/v1/feasibility/demo?scenario=default&mode=fallback` |
| Live Screening Endpoint (`POST`) | `http://127.0.0.1:8000/v1/feasibility/corridor` |
| Swagger / OpenAPI Docs | `http://127.0.0.1:8000/docs` |

In the viewer (`/`), use the **Scenario** dropdown to switch instantaneously between **Karnataka Scenario**, **Default Demo (Fitted)**, and **Default Demo (Fallback)**, or click **Run Live POST** to trigger `POST /v1/feasibility/corridor` (`offline: true`, `use_demo_weights: true`).

---

## 2. Verified Deterministic SHA-256 Manifest Hashes

| Scenario / Endpoint | Provenance | Verified Manifest SHA-256 |
|---|---|---|
| Karnataka Scenario (`outputs/karnataka_scenario/`) | `fitted_model`, `is_fallback=false` | `e5d735972fe9d274354c928e54e1def2c902183a2041ac657dfbe3cd0b644872` |
| Default Demo — Fitted (`outputs/feature3_demo/fitted/`) | `fitted_model`, `is_fallback=false` | `6f0513275ab60fc5a36b7359b95ecc8fed0dae9739fcd257c047356d4a66a2a5` |
| Live `POST /v1/feasibility/corridor` (`River_2_embeddings.npy`, `use_demo_weights=true`) | `fitted_model`, `is_fallback=false` | `3475b133a10d1e55d199dad171de7e621c2a04c19f683514662003e9543a4e3d` |

---

## 3. Karnataka Scenario Highlights (`EPSG:32643`, Pavagada–Tumakuru–Malnad Fringe)

### Solar & Utility Site Screening (7 Candidate Parcels)
- **#1 `pavagada_dryland_parcel`** — **`pass` (`96.43`)**: Flat arid barren land, high GHI (`6.0 kWh/m²/day`), close to state highway & 220 kV substation.
- **#2 `mandya_irrigated_paddy`** — **`soft_flag` (`72.37`)**: Prime double-cropped irrigated cropland (`agriculture=100%`, multi-season NDVI `0.68 >= 0.45`).
- **#3 `chikmagalur_areca_plantation`** — **`soft_flag` (`64.22`)**: Plantation cover (`100% >= 20%` soft threshold).
- **#4 `bhadra_reserve_forest_overlap`** — **`fail` (`0.0`)**: Hard exclusion — 100% overlap with Reserve Forest boundary.
- **#5 `kaveri_tank_wetland`** — **`fail` (`0.0`)**: Hard exclusion — 100% water/wetland cover (`> 5%`).
- **#6 `tumakuru_periurban_settlement`** — **`fail` (`0.0`)**: Hard exclusion — 100% dense built-up (`> 15%`).
- **#7 `ghat_steep_ridge`** — **`fail` (`0.0`)**: Hard exclusion — mean terrain slope `18.52°` (`> 8.00°` threshold).

### Transmission Corridor Encroachment (`kptcl_220kv_line`, RoW 35 m + 10 m Safety Margin)
- **Priority #1 `kptcl_220kv_line_span_2`** — **`critical` (`risk = 92.89`)**: `88.9%` tree canopy, `+69.4%` multi-date encroachment growth (`GROWTH` flag), `25.0 m` max canopy height.
- **Priority #2 `kptcl_220kv_line_span_3`** — **`critical` (`risk = 80.00`)**: `100%` steady forest canopy, `25.0 m` max canopy height.
- **Spans `1` & `0`** — **`low`** (`10.67` and `0.58`).

### Telecom RF Clutter & Attenuation (3.5 GHz)
- **#1 `tower_pavagada_open`**: `0.59 dB` loss, `15 m` recommended tower (`low`).
- **#2 `tower_tumakuru_suburban`**: `3.32 dB` loss, `19 m` recommended tower (`low`).
- **#3 `tower_malnad_forest`**: `51.64 dB` loss, `33 m` recommended tower (`critical`).
- **Canopy Height Sensitivity (same Malnad link)**: **25 m dense forest = `51.64 dB` (`33 m` tower)** vs. **3 m low scrub = `16.48 dB` (`15 m` tower)**.

---

## 4. Judge-Defense Q&A (Core Screening Caveats)

1. **"Is your Telecom RF module replacing ray-tracing RF planning tools?"**
   No — it is explicitly a **coarse satellite pre-screening filter** (ITU-R P.833 woodland loss + per-km clutter loss + canopy height) designed to shortlist candidate tower sites and budget tower heights before field line-of-sight surveys and full-wave/ray-tracing RF tools.
2. **"Can 10 m Sentinel-2 imagery detect individual tree branches touching a power line?"**
   No — 10 m Sentinel-2 screening cannot measure single-branch clearance. Its value is **corridor-scale triage**: flagging the top high-risk/growing spans (`kptcl_220kv_line_span_2`) so utilities dispatch **drone/LiDAR inspection crews** where encroachment risk is highest instead of patrolling hundreds of low-risk kilometers blindly.
3. **"How do you prevent uncalibrated fallback predictions from being mistaken for a trained production model?"**
   Every API response, GeoJSON file, and UI panel surfaces explicit provenance: `prediction_source` (`fitted_model` vs. `embedding_prototype_fallback` / `heuristic_spectral_fallback`), `is_fallback` (`false`/`true`), `weights_path`, `backbone_model`, and the deterministic SHA-256 `manifest_hash`. The bundled `outputs/demo_weights/` checkpoints prove the end-to-end head-loading workflow; production accuracy requires fitting `LandCoverClassifierHead` on labeled regional TerraMind embeddings.
