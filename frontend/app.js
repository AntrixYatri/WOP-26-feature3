/**
 * TerraLedger — Unified Feature 3 Dashboard Controller (`frontend/app.js`)
 *
 * Single source of truth for Main Hub & teammate integration configuration is
 * exposed on `window.INTEGRATION_CONFIG`. Other feature modules reusing this
 * dashboard shell should override `moduleId`, `moduleName`, `moduleSubtitle`,
 * and `routePrefix` rather than hardcoding module labels.
 */

import { renderModuleStatusPanel } from "./components/moduleStatusPanel.js";
import {
  createGeoJsonMapRenderer,
  formatStatusBadge,
} from "./components/mapRenderer.js";

// ============================================================================
// Shared Platform & Main Hub Integration Config (read by Hub & peer modules)
// ============================================================================
window.INTEGRATION_CONFIG = Object.assign(
  {
    apiBaseUrl: "",
    // TODO(hub-shell): Swap moduleId / moduleName / moduleSubtitle / routePrefix when reusing shell for another module
    moduleId: "feasibility",
    moduleName: "Feature 3: Site Feasibility",
    moduleSubtitle: "Feature 3: Telecom, Power Grid & Renewable Site Feasibility",
    routePrefix: "/v1/feasibility",
    homeUrl: null,
    defaultBasemap: "offline",
    endpoints: {
      health: "/health",
      demo: "/v1/feasibility/demo",
      realSamples: "/v1/feasibility/real-samples",
      corridor: "/v1/feasibility/corridor",
      modules: "/v1/modules",
      home: "/v1/integrations/home",
      register: "/v1/integrations/register",
    },
  },
  window.INTEGRATION_CONFIG || {}
);

// Legacy alias preserved so external callers inspecting INTEGRATION_ENDPOINTS keep working
window.INTEGRATION_ENDPOINTS = window.INTEGRATION_CONFIG.endpoints;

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

function getFeatureId(layer, feature) {
  const p = feature?.properties || {};
  if (layer === "solar_parcel") return p.parcel_id;
  if (layer === "transmission_span") return p.span_id;
  if (layer === "telecom_link") return p.link_id || p.site_id;
  return null;
}

// ============================================================================
// Dashboard State & Reusable Leaflet Map Renderer Instance
// ============================================================================
let currentPayload = null;
let selectedTableTarget = null; // { layer, id }

const mapViewEl = document.getElementById("mapView");
const mapRenderer = createGeoJsonMapRenderer(mapViewEl, {
  defaultBasemap: window.INTEGRATION_CONFIG.defaultBasemap || "offline",
  inspectorEl: document.getElementById("inspectorBox"),
  inspectorTitleEl: document.getElementById("inspectorTitle"),
  clearSelectionBtn: document.getElementById("btnClearSelection"),
  crsReadoutEl: document.getElementById("crsReadout"),
  coordReadoutEl: document.getElementById("coordReadout"),
  basemapStatusEl: document.getElementById("basemapNotice"),
  onSelectFeature: (selection) => {
    selectedTableTarget = selection
      ? { layer: selection.layer, id: String(selection.id) }
      : null;
    highlightSelectedRow();
  },
});

function highlightSelectedRow() {
  document.querySelectorAll("tbody tr[data-layer]").forEach((tr) => {
    const match =
      selectedTableTarget &&
      tr.getAttribute("data-layer") === selectedTableTarget.layer &&
      tr.getAttribute("data-id") === selectedTableTarget.id;
    tr.classList.toggle("is-selected", Boolean(match));
  });
}

// ============================================================================
// Connectivity, Main Hub Link & Reusable Module Panel
// ============================================================================
async function initHealthAndModules() {
  if (window.INTEGRATION_CONFIG.moduleName) {
    document.title = `TerraMind-Sentinel2 — ${window.INTEGRATION_CONFIG.moduleName} Viewer`;
  }
  const subtitleEl = document.getElementById("shellModuleSubtitle");
  if (subtitleEl && window.INTEGRATION_CONFIG.moduleSubtitle) {
    subtitleEl.textContent = window.INTEGRATION_CONFIG.moduleSubtitle;
  }

  // 1. Health check
  const dot = document.getElementById("apiStatusDot");
  const txt = document.getElementById("apiStatusText");
  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.health));
    if (resp.ok) {
      dot.className = "status-dot online";
      txt.textContent = "API Online";
    } else {
      dot.className = "status-dot offline";
      txt.textContent = `HTTP ${resp.status}`;
    }
  } catch (_) {
    dot.className = "status-dot offline";
    txt.textContent = "Offline";
  }

  // 2. Modules registry & Main Hub back-link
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
    link.title = `Return to Main Hub (${target})`;
    link.onclick = null;
  } else {
    link.href = "#";
    link.title = "Configure via ?home_url=..., HOME_PAGE_URL env, or POST /v1/integrations/home";
    link.onclick = (e) => {
      e.preventDefault();
      const status = document.getElementById("realStatus");
      if (status) {
        status.textContent = "Main Hub URL not configured yet (?home_url=... or POST /v1/integrations/home).";
      }
    };
  }
}

async function loadRealSamples() {
  const sel = document.getElementById("realTileSelect");
  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.realSamples));
    const data = await resp.json();
    if (!data.tiles || data.tiles.length === 0) {
      sel.innerHTML = `<option value="">No sample tiles staged — enter path below</option>`;
      return;
    }
    sel.innerHTML =
      `<option value="">Select a staged Sentinel-2 tile...</option>` +
      data.tiles
        .map(
          (t) =>
            `<option value="${escapeHtml(t.raster_path)}">${escapeHtml(t.name)} (${t.band_count ?? "?"}b &middot; ${escapeHtml(t.crs ?? "UTM")})</option>`
        )
        .join("");
  } catch (_) {
    sel.innerHTML = `<option value="">Could not load sample list</option>`;
  }
}

// ============================================================================
// Provenance & Ranked Result Tables
// ============================================================================
function renderTablesAndProvenance() {
  const summary = currentPayload.summary || {};
  const prov = summary.land_cover_provenance || currentPayload.provenance || {};
  const manifest = summary.manifest || currentPayload.manifest || {};
  const hash = currentPayload.manifest_hash || manifest.manifest_hash || "n/a";

  document.getElementById("activeScenarioHeading").textContent =
    currentPayload.scenario_label || window.INTEGRATION_CONFIG.moduleName || "Site Feasibility Analysis";

  const modeBadge = document.getElementById("modeBadge");
  if (prov.backbone_model && !currentPayload.cached) {
    modeBadge.className = "badge b-pass";
    modeBadge.textContent = `Live ${prov.backbone_model}`;
  } else if (prov.is_fallback) {
    modeBadge.className = "badge b-soft_flag";
    modeBadge.textContent = `Fallback (${prov.prediction_source || "heuristic"})`;
  } else {
    modeBadge.className = "badge b-pass";
    modeBadge.textContent = currentPayload.cached ? "Cached · Fitted Model" : "Fitted Model";
  }

  document.getElementById("provenanceBox").innerHTML = `
    <span class="k">Backbone</span><span class="v">${escapeHtml(prov.backbone_model || "terramind_v1_base (pre-extracted / offline)")}</span>
    <span class="k">Input Scene</span><span class="v">${escapeHtml(prov.input_scene || "Scenario fixture")}</span>
    <span class="k">Source</span><span class="v">${escapeHtml(prov.prediction_source || "n/a")}</span>
    <span class="k">Fallback</span><span class="v">${formatStatusBadge(prov.is_fallback ? "soft_flag" : "pass")} (${String(Boolean(prov.is_fallback))})</span>
    <span class="k">Scheme</span><span class="v">${escapeHtml(prov.scheme || "n/a")}</span>
    <span class="k">SHA-256</span><span class="v mono">${escapeHtml(hash)}</span>
  `;

  const layers = currentPayload.layers || {};

  // 1. Solar Table
  const solarFeats = layers.solar_parcels?.features || [];
  document.getElementById("solarCount").textContent = `${solarFeats.length} parcels`;
  document.getElementById("solarTable").innerHTML =
    solarFeats
      .map((f) => {
        const p = f.properties || {};
        const fid = getFeatureId("solar_parcel", f);
        const reason =
          [...(p.hard_exclusion_reasons || []), ...(p.soft_exclusion_reasons || [])][0] ||
          "Cleared";
        return `<tr data-layer="solar_parcel" data-id="${escapeHtml(fid)}">
          <td>${escapeHtml(p.rank)}</td>
          <td><strong>${escapeHtml(p.parcel_id)}</strong></td>
          <td>${formatStatusBadge(p.status)}</td>
          <td>${Number(p.final_score ?? 0).toFixed(1)}</td>
          <td>${escapeHtml(reason)}</td>
        </tr>`;
      })
      .join("") || "<tr><td colspan='5'>No solar parcels</td></tr>";

  // 2. Transmission Spans Table
  const txFeats = layers.transmission_spans?.features || [];
  document.getElementById("txCount").textContent = `${txFeats.length} spans`;
  document.getElementById("txTable").innerHTML =
    txFeats
      .map((f) => {
        const p = f.properties || {};
        const fid = getFeatureId("transmission_span", f);
        const deltaStr =
          p.canopy_fraction_delta != null
            ? ` (${Number(p.canopy_fraction_delta) >= 0 ? "+" : ""}${(
                Number(p.canopy_fraction_delta) * 100
              ).toFixed(0)}%)`
            : "";
        return `<tr data-layer="transmission_span" data-id="${escapeHtml(fid)}">
          <td>${escapeHtml(p.priority_rank)}</td>
          <td><strong>${escapeHtml(p.span_id)}</strong></td>
          <td>${formatStatusBadge(p.risk_tier)}</td>
          <td>${Number(p.encroachment_risk_score ?? 0).toFixed(1)}</td>
          <td>${(Number(p.tree_canopy_fraction ?? 0) * 100).toFixed(0)}% &middot; ${Number(
            p.max_canopy_height_m ?? 0
          ).toFixed(0)}m${escapeHtml(deltaStr)}</td>
        </tr>`;
      })
      .join("") || "<tr><td colspan='5'>No corridor spans</td></tr>";

  // 3. Telecom RF Table + Canopy Sensitivity Banner
  const sens = currentPayload.canopy_height_sensitivity_check;
  document.getElementById("canopySensitivityBox").innerHTML = sens
    ? `<div class="callout-banner"><strong>Canopy Sensitivity:</strong> 25 m forest = <strong>${escapeHtml(
        sens.malnad_25m_forest_loss_db
      )} dB</strong> (${escapeHtml(sens.malnad_25m_tower_height_m)}m tower) vs. 3 m scrub = <strong>${escapeHtml(
        sens.malnad_3m_scrub_loss_db
      )} dB</strong> (${escapeHtml(sens.malnad_3m_tower_height_m)}m tower).</div>`
    : "";

  const telecomFeats = (layers.telecom_links?.features || [])
    .slice()
    .sort(
      (a, b) =>
        Number(a.properties?.estimated_attenuation_db ?? 0) -
        Number(b.properties?.estimated_attenuation_db ?? 0)
    );
  document.getElementById("telecomCount").textContent = `${telecomFeats.length} sites`;
  document.getElementById("telecomTable").innerHTML =
    telecomFeats
      .map((f, idx) => {
        const p = f.properties || {};
        const fid = getFeatureId("telecom_link", f);
        return `<tr data-layer="telecom_link" data-id="${escapeHtml(fid)}">
          <td>${idx + 1}</td>
          <td><strong>${escapeHtml(p.site_id || p.link_id)}</strong></td>
          <td>${formatStatusBadge(p.coverage_risk)}</td>
          <td>${Number(p.estimated_attenuation_db ?? 0).toFixed(1)}</td>
          <td>${Number(p.recommended_tower_height_m ?? 0).toFixed(0)} m</td>
        </tr>`;
      })
      .join("") || "<tr><td colspan='5'>No telecom links</td></tr>";

  // Bind table row clicks -> select real Leaflet feature & inspect
  document.querySelectorAll("tbody tr[data-layer]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const layer = tr.getAttribute("data-layer");
      const id = tr.getAttribute("data-id");
      mapRenderer.selectFeature(layer, id, { panTo: true });
    });
  });
}

function detectLayerCrs(layers) {
  for (const fc of Object.values(layers || {})) {
    const name = fc?.crs?.properties?.name;
    if (name) return name;
  }
  return "EPSG:4326";
}

function applyPayload(payload) {
  currentPayload = payload;
  selectedTableTarget = null;
  renderTablesAndProvenance();

  const outputCrs = payload.output_crs || detectLayerCrs(payload.layers);
  const nativeCrs = payload.native_crs || null;

  mapRenderer.setGeoJsonLayers(payload.layers || {}, {
    outputCrs,
    nativeCrs,
    autoFit: true,
  });
}

// ============================================================================
// Data Fetching Actions (Cached Demos, Live POST, Real GeoTIFF Runner)
// ============================================================================
async function loadDemoScenario() {
  const sel = document.getElementById("scenarioSelect").value;
  const base = apiUrl(window.INTEGRATION_CONFIG.endpoints.demo);
  const url =
    sel === "karnataka"
      ? `${base}?scenario=karnataka&export_wgs84=true`
      : `${base}?scenario=default&mode=${encodeURIComponent(
          sel.split(":")[1] || "fitted"
        )}&export_wgs84=true`;

  const resp = await fetch(url);
  if (!resp.ok) {
    document.getElementById("provenanceBox").innerHTML = `<span class="k">Error</span><span class="v">HTTP ${resp.status} loading demo.</span>`;
    return;
  }
  const data = await resp.json();
  data.scenario_label =
    sel === "karnataka"
      ? "Karnataka Scenario (Pavagada–Malnad)"
      : `Default Demo (${data.mode === "fallback" ? "Fallback Mode" : "Fitted Model"})`;
  applyPayload(data);
}

async function runLivePost() {
  const btn = document.getElementById("btnLivePost");
  btn.disabled = true;
  try {
    const body = {
      scheme: "extended",
      offline: true,
      use_demo_weights: true,
      export_wgs84: true,
      include_land_cover_geojson: true,
      links: [
        { link_id: "lnk_live_1", site_id: "site_live_1", tx: [10, 70], rx: [130, 70] },
      ],
      corridors: [
        {
          corridor_id: "corr_live_1",
          geometry: { type: "LineString", coordinates: [[10, 70], [130, 70]] },
        },
      ],
      parcels: [
        {
          parcel_id: "parcel_live_1",
          geometry: {
            type: "Polygon",
            coordinates: [[[20, 20], [120, 20], [120, 120], [20, 120], [20, 20]]],
          },
        },
      ],
    };
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.corridor), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const live = await resp.json();
    applyPayload({
      scenario_label: "Live POST /v1/feasibility/corridor",
      cached: false,
      native_crs: live.native_crs,
      output_crs: live.output_crs,
      provenance: live.provenance,
      manifest: live.manifest,
      manifest_hash: live.manifest_hash,
      layers: {
        land_cover: live.land_cover_geojson,
        telecom_links: live.telecom?.geojson,
        transmission_spans: live.transmission?.geojson,
        solar_parcels: live.solar?.geojson,
      },
    });
  } catch (err) {
    document.getElementById("provenanceBox").innerHTML = `<span class="k">Error</span><span class="v">Live POST failed: ${escapeHtml(err.message)}</span>`;
  } finally {
    btn.disabled = false;
  }
}

async function runRealGeoTiff() {
  const status = document.getElementById("realStatus");
  const btn = document.getElementById("btnRunReal");
  const rasterPath =
    document.getElementById("rasterPathInput").value.trim() ||
    document.getElementById("realTileSelect").value;

  if (!rasterPath) {
    status.textContent = "Select a sample tile or enter a raster path.";
    status.style.color = "#FCA5A5";
    return;
  }

  const offline = document.getElementById("chkOffline").checked;
  const body = {
    scheme: "extended",
    offline,
    raster_path: rasterPath,
    use_demo_weights: document.getElementById("chkDemoWeights").checked,
    input_crs: "EPSG:4326",
    export_wgs84: true,
    auto_sample_geometries: true,
    include_land_cover_geojson: true,
  };
  const dem = document.getElementById("demPathInput").value.trim();
  const canopy = document.getElementById("canopyPathInput").value.trim();
  if (dem) body.dem_path = dem;
  if (canopy) body.canopy_height_path = canopy;

  btn.disabled = true;
  status.style.color = "#FDE047";
  status.textContent = offline ? "Running spectral mode..." : "Running TerraMind backbone...";

  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.corridor), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      status.style.color = "#FCA5A5";
      status.textContent = `Error ${resp.status}: ${data.detail || "Request failed"}`;
      return;
    }
    status.style.color = "#86EFAC";
    status.textContent = `Completed: ${data.provenance?.input_scene || rasterPath}`;
    applyPayload({
      scenario_label: `Real Sentinel-2 · ${data.provenance?.input_scene || rasterPath}`,
      cached: false,
      native_crs: data.native_crs,
      output_crs: data.output_crs,
      provenance: data.provenance,
      manifest: data.manifest,
      manifest_hash: data.manifest_hash,
      layers: {
        land_cover: data.land_cover_geojson,
        telecom_links: data.telecom?.geojson,
        transmission_spans: data.transmission?.geojson,
        solar_parcels: data.solar?.geojson,
      },
    });
  } catch (err) {
    status.style.color = "#FCA5A5";
    status.textContent = `Request failed: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

// ============================================================================
// Event Bindings & Bootstrap
// ============================================================================
document.getElementById("scenarioSelect").addEventListener("change", loadDemoScenario);
document.getElementById("btnReload").addEventListener("click", loadDemoScenario);
document.getElementById("btnLivePost").addEventListener("click", runLivePost);
document.getElementById("btnRunReal").addEventListener("click", runRealGeoTiff);

document.getElementById("realTileSelect").addEventListener("change", (e) => {
  if (e.target.value) {
    document.getElementById("rasterPathInput").value = e.target.value;
  }
});

// Layer visibility filter chips -> Leaflet layer group toggles
const layerToggleMap = [
  ["chkLandCover", "land_cover"],
  ["chkSolar", "solar_parcels"],
  ["chkTx", "transmission_spans"],
  ["chkTelecom", "telecom_links"],
];
layerToggleMap.forEach(([checkboxId, layerKey]) => {
  const el = document.getElementById(checkboxId);
  if (el) {
    el.addEventListener("change", () => {
      mapRenderer.setLayerVisible(layerKey, el.checked);
    });
  }
});

// Basemap switcher & native Leaflet zoom / fitBounds controls
document.getElementById("basemapSelect").addEventListener("change", (e) => {
  mapRenderer.setBasemap(e.target.value);
});
document.getElementById("btnZoomIn").addEventListener("click", () => mapRenderer.zoomIn());
document.getElementById("btnZoomOut").addEventListener("click", () => mapRenderer.zoomOut());
document.getElementById("btnResetView").addEventListener("click", () => mapRenderer.fitToData());

initHealthAndModules();
loadRealSamples();
loadDemoScenario();
