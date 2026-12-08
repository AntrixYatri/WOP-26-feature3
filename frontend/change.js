/**
 * TerraLedger — Module 2: Multi-Date Change Detection Controller (`frontend/change.js`)
 *
 * Reuses shared `theme.css`, `components/mapRenderer.js`, and
 * `components/moduleStatusPanel.js`.
 */

import { renderModuleStatusPanel } from "./components/moduleStatusPanel.js";
import {
  CHANGE_LAYER_DEFS,
  createGeoJsonMapRenderer,
  formatStatusBadge,
  renderChangeInspectorHtml,
} from "./components/mapRenderer.js";

window.INTEGRATION_CONFIG = Object.assign(
  {
    apiBaseUrl: "",
    moduleId: "change_detection",
    moduleName: "Multi-Date Change Detection",
    moduleSubtitle: "Module 2: Multi-Date Change Detection & Persistence Engine",
    routePrefix: "/v1/change",
    homeUrl: null,
    defaultBasemap: "offline",
    endpoints: {
      health: "/health",
      demo: "/v1/change/demo",
      change: "/v1/change",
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

let selectedChangeId = null;
const mapViewEl = document.getElementById("mapView");
const mapRenderer = createGeoJsonMapRenderer(mapViewEl, {
  layerDefs: CHANGE_LAYER_DEFS,
  initialVisibility: {
    change_polygons: true,
    before_land_cover: false,
    after_land_cover: false,
    aoi_boundary: true,
  },
  defaultBasemap: window.INTEGRATION_CONFIG.defaultBasemap || "offline",
  inspectorEl: document.getElementById("inspectorBox"),
  inspectorTitleEl: document.getElementById("inspectorTitle"),
  clearSelectionBtn: document.getElementById("btnClearSelection"),
  crsReadoutEl: document.getElementById("crsReadout"),
  coordReadoutEl: document.getElementById("coordReadout"),
  basemapStatusEl: document.getElementById("basemapNotice"),
  renderInspectorHtml: renderChangeInspectorHtml,
  onSelectFeature: (selection) => {
    selectedChangeId =
      selection && selection.layer === "change_polygon" ? String(selection.id) : null;
    document.querySelectorAll("#changesTable tr[data-id]").forEach((tr) => {
      tr.classList.toggle("is-selected", tr.getAttribute("data-id") === selectedChangeId);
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

function renderTransitionMatrix(tm) {
  const classes = tm?.classes || [];
  const matrixHa = tm?.matrix_ha || [];
  const headEl = document.getElementById("matrixHead");
  const bodyEl = document.getElementById("matrixBody");

  document.getElementById("matrixWindowLabel").textContent = tm
    ? `${tm.before_date || "T0"} → ${tm.after_date || "Tk"}`
    : "";

  if (!classes.length) {
    headEl.innerHTML = "";
    bodyEl.innerHTML = "<tr><td>No transition data</td></tr>";
    return;
  }

  headEl.innerHTML = `<tr>
    <th>From \\ To</th>
    ${classes.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}
    <th>Before (ha)</th>
  </tr>`;

  const rowsHtml = classes
    .map((fromCls, rIdx) => {
      const row = matrixHa[rIdx] || [];
      const rowTotal = row.reduce((acc, v) => acc + Number(v || 0), 0);
      const cells = classes
        .map((_, cIdx) => {
          const val = Number(row[cIdx] ?? 0);
          const clsAttr =
            rIdx === cIdx
              ? "matrix-diag"
              : val > 0.005
              ? "matrix-shift"
              : "matrix-zero";
          return `<td class="${clsAttr}">${val.toFixed(2)}</td>`;
        })
        .join("");
      return `<tr>
        <td>${escapeHtml(fromCls)}</td>
        ${cells}
        <td><strong>${rowTotal.toFixed(2)}</strong></td>
      </tr>`;
    })
    .join("");

  // Net delta footer row
  const netByClass = {};
  (tm.net_change_by_class || []).forEach((item) => {
    netByClass[item.class] = Number(item.net_delta_ha ?? 0);
  });
  const netRow = `<tr style="background:var(--bg-surface-subtle);">
    <td>Net &Delta; (ha)</td>
    ${classes
      .map((c) => {
        const d = netByClass[c] ?? 0;
        const sign = d > 0.005 ? "+" : "";
        return `<td><strong>${sign}${d.toFixed(2)}</strong></td>`;
      })
      .join("")}
    <td><strong>${Number(tm.total_area_ha ?? 0).toFixed(1)}</strong></td>
  </tr>`;

  bodyEl.innerHTML = rowsHtml + netRow;
}

function applyChangePayload(payload, headingLabel) {
  const tm = payload.transition_matrix || {};
  const pers = payload.persistence_summary || {};
  const prov = payload.provenance || {};
  const hash = payload.manifest_hash || payload.manifest?.manifest_hash || "n/a";

  document.getElementById("activeScenarioHeading").textContent =
    headingLabel || "Multi-Date Change Detection";
  document.getElementById("schemeBadge").textContent = `SCHEME: ${String(
    payload.scheme || "full"
  ).toUpperCase()}`;

  const persBadge = document.getElementById("persistenceBadge");
  if (pers.persistence_verified) {
    persBadge.className = "badge b-pass";
    persBadge.textContent = `Persistence Verified (${pers.observations_evaluated} dates)`;
  } else {
    persBadge.className = "badge b-soft_flag";
    persBadge.textContent = `2-Date Unverified`;
  }

  if (payload.methodology_note) {
    document.getElementById("methodologyNoteText").textContent = payload.methodology_note;
  }

  // KPIs
  document.getElementById("kpiChangedHa").textContent = `${Number(tm.changed_area_ha ?? 0).toFixed(2)} ha`;
  document.getElementById("kpiChangePct").textContent = `${(Number(tm.change_fraction ?? 0) * 100).toFixed(1)}% of ${Number(
    tm.total_area_ha ?? 0
  ).toFixed(1)} ha AOI`;

  const sigList = payload.significant_changes || [];
  const allList = payload.change_polygons || [];
  document.getElementById("kpiSigCount").textContent = String(sigList.length);
  document.getElementById("kpiPolyTotal").textContent = `${allList.length} total change polygons (MMU filtered)`;

  document.getElementById("kpiSuppressed").textContent = `${Number(
    pers.suppressed_spike_area_ha ?? 0
  ).toFixed(2)} ha`;
  document.getElementById("kpiObsCount").textContent = pers.persistence_verified
    ? `Rejected single-date spikes (${pers.observations_evaluated} obs)`
    : "Add >=3 dates to filter spikes";

  document.getElementById("kpiWindow").textContent = `${tm.before_date || "T0"} → ${tm.after_date || "Tk"}`;
  document.getElementById("kpiDatesList").textContent = (payload.observation_dates || []).join(" · ");

  // Provenance
  document.getElementById("provenanceBox").innerHTML = `
    <span class="k">Backbone</span><span class="v">${escapeHtml(prov.backbone_model || "terramind_v1_base")}</span>
    <span class="k">Scenes</span><span class="v">${escapeHtml(prov.input_scene || "Multi-date stack")}</span>
    <span class="k">Source</span><span class="v">${escapeHtml(prov.prediction_source || "n/a")}</span>
    <span class="k">Fallback</span><span class="v">${formatStatusBadge(prov.is_fallback ? "soft_flag" : "pass")} (${String(Boolean(prov.is_fallback))})</span>
    <span class="k">Persistence</span><span class="v">${pers.persistence_verified ? "Confirmed (&ge;2 post obs)" : "Single pair (unverified)"}</span>
    <span class="k">SHA-256</span><span class="v mono">${escapeHtml(hash)}</span>
  `;

  // Transition Matrix
  renderTransitionMatrix(tm);

  // Significant Changes Table
  const rows = sigList.length > 0 ? sigList : allList;
  document.getElementById("changeCount").textContent = `${rows.length} flagged polygons`;
  document.getElementById("changesTable").innerHTML =
    rows
      .map((r) => {
        const pBadge = r.is_persistent
          ? `<span class="badge b-pass">confirmed (${r.confirming_observations}/${r.post_observations_evaluated})</span>`
          : `<span class="badge b-soft_flag">${escapeHtml(r.persistence_status)}</span>`;
        return `<tr data-id="${escapeHtml(r.change_id)}">
          <td class="mono">${escapeHtml(r.change_id)}</td>
          <td><strong>${escapeHtml(r.from_class)} &rarr; ${escapeHtml(r.to_class)}</strong></td>
          <td>${escapeHtml(String(r.change_category || "").replace(/_/g, " "))}</td>
          <td>${formatStatusBadge(r.severity)}</td>
          <td>${Number(r.area_ha ?? 0).toFixed(2)}</td>
          <td>${pBadge}</td>
        </tr>`;
      })
      .join("") || "<tr><td colspan='6'>No significant transitions detected</td></tr>";

  document.querySelectorAll("#changesTable tr[data-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      const id = tr.getAttribute("data-id");
      // Ensure diff layer is visible when selecting a change row
      const diffChk = document.getElementById("chkChangePolygons");
      if (!diffChk.checked) {
        diffChk.checked = true;
        mapRenderer.setLayerVisible("change_polygons", true);
      }
      mapRenderer.selectFeature("change_polygon", id, { panTo: true });
    });
  });

  mapRenderer.setGeoJsonLayers(payload.layers || {}, {
    outputCrs: payload.output_crs || "EPSG:4326",
    nativeCrs: payload.native_crs || null,
    autoFit: true,
  });
}

async function loadDemo() {
  const scheme = document.getElementById("schemeSelect").value;
  const url = `${apiUrl(window.INTEGRATION_CONFIG.endpoints.demo)}?scheme=${encodeURIComponent(
    scheme
  )}&export_wgs84=true`;
  const resp = await fetch(url);
  if (!resp.ok) {
    document.getElementById("provenanceBox").innerHTML = `<span class="k">Error</span><span class="v">HTTP ${resp.status} loading change demo.</span>`;
    return;
  }
  const data = await resp.json();
  applyChangePayload(data, "Karnataka Tumakuru–Malnad Multi-Date Audit");
}

async function runLiveChangeDetection() {
  const status = document.getElementById("changeStatus");
  const btn = document.getElementById("btnRunChange");
  const scheme = document.getElementById("schemeSelect").value;

  let boundaryObj;
  try {
    boundaryObj = JSON.parse(document.getElementById("boundaryInput").value);
  } catch (err) {
    status.style.color = "#FCA5A5";
    status.textContent = `Invalid Boundary GeoJSON: ${err.message}`;
    return;
  }

  const body = {
    scheme,
    boundary: boundaryObj,
    boundary_crs: "EPSG:4326",
    before_date_range: {
      start_date: document.getElementById("beforeStart").value,
      end_date: document.getElementById("beforeEnd").value,
    },
    after_date_range: {
      start_date: document.getElementById("afterStart").value,
      end_date: document.getElementById("afterEnd").value,
    },
    auto_midpoint_persistence_check: document.getElementById("chkMidpointObs").checked,
    suppress_transient_spikes: document.getElementById("chkSuppressSpikes").checked,
    min_persistence_observations: Number(document.getElementById("minObsInput").value || 2),
    mmu_ha: Number(document.getElementById("mmuInput").value || 0.25),
    use_demo_weights: true,
    export_wgs84: true,
  };

  btn.disabled = true;
  status.style.color = "#FDE047";
  status.textContent = "Computing multi-date transitions & persistence...";

  try {
    const resp = await fetch(apiUrl(window.INTEGRATION_CONFIG.endpoints.change), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      status.style.color = "#FCA5A5";
      status.textContent = `Error ${resp.status}: ${data.detail || "Change detection failed"}`;
      return;
    }
    status.style.color = "#86EFAC";
    status.textContent = `Detected ${data.significant_changes?.length ?? 0} significant changes (${Number(
      data.transition_matrix?.changed_area_ha ?? 0
    ).toFixed(2)} ha).`;
    applyChangePayload(data, `Live Multi-Date Audit (${body.before_date_range.end_date} → ${body.after_date_range.end_date})`);
  } catch (err) {
    status.style.color = "#FCA5A5";
    status.textContent = `Request error: ${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

document.getElementById("schemeSelect").addEventListener("change", loadDemo);
document.getElementById("btnLoadDemo").addEventListener("click", loadDemo);
document.getElementById("btnRunChange").addEventListener("click", runLiveChangeDetection);

const togglePairs = [
  ["chkChangePolygons", "change_polygons"],
  ["chkBeforeLc", "before_land_cover"],
  ["chkAfterLc", "after_land_cover"],
  ["chkAoiBoundary", "aoi_boundary"],
];
togglePairs.forEach(([chkId, layerKey]) => {
  document.getElementById(chkId).addEventListener("change", (e) => {
    mapRenderer.setLayerVisible(layerKey, e.target.checked);
  });
});

document.getElementById("basemapSelect").addEventListener("change", (e) => {
  mapRenderer.setBasemap(e.target.value);
});
document.getElementById("btnZoomIn").addEventListener("click", () => mapRenderer.zoomIn());
document.getElementById("btnZoomOut").addEventListener("click", () => mapRenderer.zoomOut());
document.getElementById("btnResetView").addEventListener("click", () => mapRenderer.fitToData());

initHealthAndModules();
loadDemo();
