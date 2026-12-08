/**
 * TerraLedger — Module 1: Land Cover Classification Controller (`frontend/classify.js`)
 *
 * Reuses shared `theme.css`, `components/mapRenderer.js`, and
 * `components/moduleStatusPanel.js`.
 */

import { renderModuleStatusPanel } from "./components/moduleStatusPanel.js";
import {
  CLASSIFY_LAYER_DEFS,
  LAND_COVER_PALETTE,
  createGeoJsonMapRenderer,
  formatStatusBadge,
  renderClassifyInspectorHtml,
} from "./components/mapRenderer.js";

window.INTEGRATION_CONFIG = Object.assign(
  {
    apiBaseUrl: "",
    moduleId: "classification",
    moduleName: "Land Cover Classification",
    moduleSubtitle: "Module 1: Sentinel-2 Land Cover Classification & Vectorization",
    routePrefix: "/v1/classify",
    homeUrl: null,
    defaultBasemap: "offline",
    endpoints: {
      health: "/health",
      demo: "/v1/classify/demo",
      classify: "/v1/classify",
      realSamples: "/v1/feasibility/real-samples",
      modules: "/v1/modules",
      home: "/v1/integrations/home",
    },
  },
  window.INTEGRATION_CONFIG || {}
);

function apiUrl(path) {
  const base = (window.INTEGRATION_CONFIG.apiBaseUrl || "").replace(/\/$/, "");
  return `${base}${path}`;
}

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

let selectedPolyId = null;
const mapViewEl = document.getElementById("mapView");
const mapRenderer = createGeoJsonMapRenderer(mapViewEl, {
  layerDefs: CLASSIFY_LAYER_DEFS,
  defaultBasemap: window.INTEGRATION_CONFIG.defaultBasemap || "offline",
  inspectorEl: document.getElementById("inspectorBox"),
  inspectorTitleEl: document.getElementById("inspectorTitle"),
  clearSelectionBtn: document.getElementById("btnClearSelection"),
  crsReadoutEl: document.getElementById("crsReadout"),
  coordReadoutEl: document.getElementById("coordReadout"),
  basemapStatusEl: document.getElementById("basemapNotice"),
  renderInspectorHtml: renderClassifyInspectorHtml,
  onSelectFeature: (selection) => {
    selectedPolyId = selection ? String(selection.id) : null;
    document.querySelectorAll("#polygonsTable tr[data-id]").forEach((tr) => {
      tr.classList.toggle("is-selected", tr.getAttribute("data-id") === selectedPolyId);
    });
  },
});

async function initHealthAndModules() {
  const dot = document.getElementById("apiStatusDot");
  const txt = document.getElementById("apiStatusText");
  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.health));
    dot.className = resp.ok ? "status-dot online" : "status-dot offline";
    txt.textContent = resp.ok ? "API Online" : `HTTP ${resp.status}`;
  } catch (_) {
    dot.className = "status-dot offline";
    txt.textContent = "Offline";
  }

  const moduleContainer = document.getElementById("moduleList");
  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.modules));
    const data = await resp.json();
    configureHomeLink(data.home_url, data.home_label);
    renderModuleStatusPanel(moduleContainer, data.modules || [], {
      activeModuleId: window.INTEGRATION_CONFIG.moduleId,
      onSelectModule: (mod) => {
        if (mod.id === window.INTEGRATION_CONFIG.moduleId) {
          mapViewEl.scrollIntoView({ behavior: "smooth", block: "center" });
        } else if (mod.url) {
          const qs = window.location.search || "";
          window.location.href = qs && !mod.url.includes("?") ? `${mod.url}${qs}` : mod.url;
        }
      },
    });
  } catch (_) {
    configureHomeLink(null, "Back to Main Hub");
    moduleContainer.innerHTML = `<div class="inline-status">Modules unavailable.</div>`;
  }
}

function configureHomeLink(serverHomeUrl, serverLabel) {
  const link = document.getElementById("btnBackHome");
  const labelEl = document.getElementById("backHomeLabel");
  const queryHome = new URLSearchParams(window.location.search).get("home_url");
  const target = (queryHome || window.INTEGRATION_CONFIG.homeUrl || serverHomeUrl || "").trim();
  labelEl.textContent = serverLabel || "Back to Main Hub";
  if (target) {
    link.href = target;
    link.onclick = null;
  } else {
    link.href = "/";
    link.title = "Return to Feature 3 / Main Hub";
  }
}

async function loadStagedTiles() {
  const sel = document.getElementById("stagedTileSelect");
  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.realSamples));
    const data = await resp.json();
    if (!data.tiles || data.tiles.length === 0) {
      sel.innerHTML = `<option value="">No staged tiles found</option>`;
      return;
    }
    sel.innerHTML =
      `<option value="">Select a staged Sentinel-2 .tif...</option>` +
      data.tiles
        .map(
          (t) =>
            `<option value="${escapeHtml(t.raster_path)}">${escapeHtml(t.name)} (${t.band_count ?? "?"}b &middot; ${escapeHtml(t.crs ?? "UTM")})</option>`
        )
        .join("");
  } catch (_) {
    sel.innerHTML = `<option value="">Could not load sample tiles</option>`;
  }
}

function applyClassificationPayload(payload, headingLabel) {
  const summary = payload.summary || {};
  const prov = payload.provenance || {};
  const hash = payload.manifest_hash || payload.manifest?.manifest_hash || "n/a";

  document.getElementById("activeScenarioHeading").textContent =
    headingLabel || "Land Cover Classification";

  const schemeBadge = document.getElementById("schemeBadge");
  schemeBadge.textContent = `SCHEME: ${String(payload.scheme || summary.scheme || "full").toUpperCase()}`;

  const modeBadge = document.getElementById("modeBadge");
  if (prov.is_fallback) {
    modeBadge.className = "badge b-soft_flag";
    modeBadge.textContent = `Fallback (${prov.prediction_source || "spectral"})`;
  } else {
    modeBadge.className = "badge b-pass";
    modeBadge.textContent = payload.cached ? "Cached · Fitted Model" : "Fitted Model";
  }

  // KPI cards
  document.getElementById("kpiArea").textContent = `${Number(summary.total_area_ha ?? 0).toFixed(2)} ha`;
  document.getElementById("kpiDominant").textContent = `Dominant: ${summary.dominant_class || "—"}`;
  document.getElementById("kpiPolygons").textContent = String(summary.polygon_count ?? 0);
  document.getElementById("kpiMmu").textContent = `MMU: ${Number(summary.mmu_ha ?? 0.5).toFixed(2)} ha (${summary.mmu_filtered_count ?? 0} filtered)`;
  document.getElementById("kpiConfidence").textContent = `${(Number(summary.mean_confidence ?? 0) * 100).toFixed(1)}%`;
  document.getElementById("kpiFallbackSub").textContent = prov.is_fallback ? "Heuristic fallback active" : "Calibrated classifier head";
  document.getElementById("kpiSimplify").textContent = `${Number(summary.simplify_tolerance_m ?? 10).toFixed(1)} m`;

  // Provenance panel
  document.getElementById("provenanceBox").innerHTML = `
    <span class="k">Backbone</span><span class="v">${escapeHtml(prov.backbone_model || "terramind_v1_base (offline / spectral)")}</span>
    <span class="k">Input Scene</span><span class="v">${escapeHtml(prov.input_scene || "AOI synthesis")}</span>
    <span class="k">Source</span><span class="v">${escapeHtml(prov.prediction_source || "n/a")}</span>
    <span class="k">Fallback</span><span class="v">${formatStatusBadge(prov.is_fallback ? "soft_flag" : "pass")} (${String(Boolean(prov.is_fallback))})</span>
    <span class="k">Scheme</span><span class="v">${escapeHtml(payload.scheme || "full")} (${escapeHtml(prov.scheme || "")})</span>
    <span class="k">Model Ver</span><span class="v mono">${escapeHtml(summary.model_version || prov.model_version || "n/a")}</span>
    <span class="k">SHA-256</span><span class="v mono">${escapeHtml(hash)}</span>
  `;

  // Class breakdown table
  const breakdown = (summary.class_breakdown || []).filter((b) => Number(b.polygon_count) > 0 || Number(b.area_ha) > 0);
  document.getElementById("classCount").textContent = `${breakdown.length} active classes`;
  document.getElementById("classBreakdownTable").innerHTML =
    breakdown
      .map((b) => {
        const swatch = LAND_COVER_PALETTE[b.class] || "#6B7C6E";
        return `<tr>
          <td><span class="legend-item"><i class="swatch" style="background:${swatch}"></i><strong>${escapeHtml(b.class)}</strong></span></td>
          <td>${Number(b.area_ha).toFixed(2)}</td>
          <td>${(Number(b.share) * 100).toFixed(1)}%</td>
          <td>${b.polygon_count}</td>
          <td>${(Number(b.mean_confidence) * 100).toFixed(1)}%</td>
        </tr>`;
      })
      .join("") || "<tr><td colspan='5'>No classified polygons above MMU threshold</td></tr>";

  // Vectorized polygons table
  const feats = payload.geojson?.features || [];
  document.getElementById("polyCount").textContent = `${feats.length} polygons`;
  document.getElementById("polygonsTable").innerHTML =
    feats
      .map((f) => {
        const p = f.properties || {};
        const cls = p.class || p.class_name || "unknown";
        const swatch = LAND_COVER_PALETTE[cls] || "#6B7C6E";
        return `<tr data-id="${escapeHtml(p.polygon_id)}">
          <td class="mono">${escapeHtml(p.polygon_id)}</td>
          <td><span class="legend-item"><i class="swatch" style="background:${swatch}"></i><strong>${escapeHtml(cls)}</strong></span></td>
          <td>${Number(p.area_ha ?? 0).toFixed(2)}</td>
          <td>${(Number(p.mean_confidence ?? 0) * 100).toFixed(1)}%</td>
          <td>${formatStatusBadge(p.confidence_tier || "pass")}</td>
          <td>${escapeHtml(p.acquisition_date || "—")}</td>
        </tr>`;
      })
      .join("") || "<tr><td colspan='6'>No polygons</td></tr>";

  document.querySelectorAll("#polygonsTable tr[data-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const id = tr.getAttribute("data-id");
      mapRenderer.selectFeature("classified_polygon", id, { panTo: true });
    });
  });

  mapRenderer.setGeoJsonLayers(
    { classified_polygons: payload.geojson },
    {
      outputCrs: payload.output_crs || "EPSG:4326",
      nativeCrs: payload.native_crs || null,
      autoFit: true,
    }
  );
}

async function loadDemo() {
  const scheme = document.getElementById("schemeSelect").value;
  const scenario = document.getElementById("demoScenarioSelect").value;
  const url = `${apiUrl(window.INTEGRATION_CONFIG.endpoints.demo)}?scheme=${encodeURIComponent(
    scheme
  )}&scenario=${encodeURIComponent(scenario)}&export_wgs84=true`;

  const resp = await fetch(url);
  if (!resp.ok) {
    document.getElementById("provenanceBox").innerHTML = `<span class="k">Error</span><span class="v">HTTP ${resp.status} loading demo.</span>`;
    return;
  }
  const data = await resp.json();
  const label =
    scenario === "eurosat"
      ? `EuroSAT Sentinel-2 Demo (${data.provenance?.input_scene || "Tile"})`
      : "Karnataka Tumakuru Classification Mosaic";
  applyClassificationPayload(data, label);
}

async function runGeoTiffClassification() {
  const status = document.getElementById("classifyStatus");
  const btn = document.getElementById("btnRunUpload");
  const fileInput = document.getElementById("geotiffFileInput");
  const stagedPath = document.getElementById("stagedTileSelect").value;
  const scheme = document.getElementById("schemeSelect").value;
  const mmu = Number(document.getElementById("mmuInput").value || 0.5);
  const simp = Number(document.getElementById("simplifyInput").value || 10);
  const offline = document.getElementById("chkOffline").checked;
  const useWeights = document.getElementById("chkDemoWeights").checked;

  const hasFile = fileInput.files && fileInput.files.length > 0;
  if (!hasFile && !stagedPath) {
    status.style.color = "#FCA5A5";
    status.textContent = "Choose a .tif file to upload or select a staged EuroSAT tile.";
    return;
  }

  btn.disabled = true;
  status.style.color = "#FDE047";
  status.textContent = hasFile ? `Uploading ${fileInput.files[0].name}...` : `Classifying ${stagedPath}...`;

  try {
    const qs = new URLSearchParams({
      scheme,
      mmu_ha: String(mmu),
      simplify_tolerance_m: String(simp),
      export_wgs84: "true",
      offline: String(offline),
      use_demo_weights: String(useWeights),
    });

    let resp;
    if (hasFile) {
      const formData = new FormData();
      formData.append("file", fileInput.files[0]);
      resp = await fetch(`${apiUrl(window.INTEGRATION_CONFIG.endpoints.classify)}?${qs}`, {
        method: "POST",
        body: formData,
      });
    } else {
      resp = await fetch(`${apiUrl(window.INTEGRATION_CONFIG.endpoints.classify)}?${qs}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raster_path: stagedPath,
          mmu_ha: mmu,
          simplify_tolerance_m: simp,
          offline,
          use_demo_weights: useWeights,
          export_wgs84: true,
        }),
      });
    }

    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      status.style.color = "#FCA5A5";
      status.textContent = `Error ${resp.status}: ${data.detail || "Classification failed"}`;
      return;
    }
    status.style.color = "#86EFAC";
    status.textContent = `Classified ${data.summary?.polygon_count ?? 0} polygons (${Number(
      data.summary?.total_area_ha ?? 0
    ).toFixed(1)} ha).`;
    applyClassificationPayload(
      data,
      `Live GeoTIFF · ${data.provenance?.input_scene || "Uploaded Scene"}`
    );
  } catch (err) {
    status.style.color = "#FCA5A5";
    status.textContent = `Request error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function runAoiClassification() {
  const status = document.getElementById("classifyStatus");
  const btn = document.getElementById("btnRunAoi");
  const scheme = document.getElementById("schemeSelect").value;
  const mmu = Number(document.getElementById("mmuInput").value || 0.5);
  const simp = Number(document.getElementById("simplifyInput").value || 10);

  let aoiObj;
  try {
    aoiObj = JSON.parse(document.getElementById("aoiInput").value);
  } catch (err) {
    status.style.color = "#FCA5A5";
    status.textContent = `Invalid AOI GeoJSON: ${err.message}`;
    return;
  }

  btn.disabled = true;
  status.style.color = "#FDE047";
  status.textContent = "Running AOI + date-range classification...";

  try {
    const resp = await fetch(
      `${apiUrl(window.INTEGRATION_CONFIG.endpoints.classify)}?scheme=${encodeURIComponent(scheme)}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          aoi: aoiObj,
          aoi_crs: "EPSG:4326",
          start_date: document.getElementById("startDateInput").value,
          end_date: document.getElementById("endDateInput").value,
          mmu_ha: mmu,
          simplify_tolerance_m: simp,
          use_demo_weights: document.getElementById("chkDemoWeights").checked,
          export_wgs84: true,
        }),
      }
    );
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      status.style.color = "#FCA5A5";
      status.textContent = `Error ${resp.status}: ${data.detail || "AOI classification failed"}`;
      return;
    }
    status.style.color = "#86EFAC";
    status.textContent = `AOI classified: ${data.summary?.polygon_count ?? 0} polygons.`;
    applyClassificationPayload(data, `AOI Auto-Fetch (${data.summary?.acquisition_date || ""})`);
  } catch (err) {
    status.style.color = "#FCA5A5";
    status.textContent = `AOI error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("schemeSelect").addEventListener("change", loadDemo);
document.getElementById("demoScenarioSelect").addEventListener("change", loadDemo);
document.getElementById("btnLoadDemo").addEventListener("click", loadDemo);
document.getElementById("btnRunUpload").addEventListener("click", runGeoTiffClassification);
document.getElementById("btnRunAoi").addEventListener("click", runAoiClassification);

document.getElementById("chkClassifiedPolygons").addEventListener("change", (e) => {
  mapRenderer.setLayerVisible("classified_polygons", e.target.checked);
});
document.getElementById("basemapSelect").addEventListener("change", (e) => {
  mapRenderer.setBasemap(e.target.value);
});
document.getElementById("btnZoomIn").addEventListener("click", () => mapRenderer.zoomIn());
document.getElementById("btnZoomOut").addEventListener("click", () => mapRenderer.zoomOut());
document.getElementById("btnResetView").addEventListener("click", () => mapRenderer.fitToData());

initHealthAndModules();
loadStagedTiles();
loadDemo();
