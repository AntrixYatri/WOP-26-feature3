/**
 * Reusable Leaflet GeoJSON Map Renderer & Feature Inspector Wiring
 * (`frontend/components/mapRenderer.js`)
 *
 * Designed for reuse across TerraLedger modules that return GeoJSON
 * FeatureCollections (Site Feasibility, Water & Wetland Monitoring,
 * Multi-Date Change Detection, Land Cover Classification, CAMPA Audit).
 *
 * Teammates can import `createGeoJsonMapRenderer` and pass custom `layerDefs`
 * and `renderInspectorHtml` callbacks while sharing the same offline-safe
 * basemap switcher, native pan/zoom/fitBounds controls, scale bar, and
 * coordinate readouts.
 */

export const LAND_COVER_PALETTE = {
  water: "#2A8C82",
  urban: "#7A8278",
  forest: "#246B38",
  agriculture: "#E5B82E",
  barren: "#D8CFA8",
  plantation: "#659B38",
  uncertain: "#A39E52",
};

export const BASEMAP_PRESETS = {
  offline: {
    id: "offline",
    label: "Offline Grid (Default)",
    url: null,
  },
  carto_dark: {
    id: "carto_dark",
    label: "CARTO Dark (Online)",
    url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png",
    options: {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      subdomains: "abcd",
      maxNativeZoom: 19,
      maxZoom: 21,
    },
  },
  osm: {
    id: "osm",
    label: "OpenStreetMap (Online)",
    url: "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
    options: {
      attribution: "&copy; OpenStreetMap contributors",
      maxNativeZoom: 19,
      maxZoom: 21,
    },
  },
  satellite: {
    id: "satellite",
    label: "Esri Satellite (Online)",
    url: "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    options: {
      attribution: "Tiles &copy; Esri",
      maxNativeZoom: 18,
      maxZoom: 21,
    },
  },
};

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function formatStatusBadge(rawStatus) {
  const s = String(rawStatus || "n/a").toLowerCase();
  return `<span class="badge b-${escapeHtml(s)}">${escapeHtml(s.replace(/_/g, " "))}</span>`;
}

function getAttenuationVisuals(props = {}) {
  const db = Number(props.estimated_attenuation_db ?? 0);
  const risk = String(props.coverage_risk || "").toLowerCase();
  if (risk === "critical" || risk === "high" || db >= 25) {
    return { color: "#F87171", weight: 5.2, dashArray: "8 5" };
  }
  if (risk === "moderate" || db >= 10) {
    return { color: "#FB923C", weight: 4.4, dashArray: null };
  }
  return { color: "#FDE047", weight: 3.8, dashArray: null };
}

/**
 * Default layer configuration for Feature 3: Site Feasibility.
 * Teammates can pass their own `layerDefs` array to `createGeoJsonMapRenderer`.
 *
 * NOTE / TODO(scenario-geometries):
 * `L.geoJSON` renders the exact polygon ring & linestring vertices returned by
 * the FastAPI backend (`smoothFactor: 0`, zero bounding-box substitution).
 * In `outputs/karnataka_scenario/*.geojson` (built by `run_karnataka_scenario.py`),
 * the synthetic fixture defines land-cover blocks as 40x40 grid slices and solar
 * parcels via 4-corner `box(x0, y0, x1, y1)` rectangles anchored at UTM
 * `EPSG:32643 (700000E, 1550000N)`. To align parcel & land-cover boundaries with
 * real-world roads and water bodies on OSM/Satellite tiles, swap those synthetic
 * `box(...)` fixtures in `run_karnataka_scenario.py` for real cadastral / WDPA /
 * Bharatlas / OSM parcel polygons and a real Sentinel-2 L2A scene over the AOI.
 */
export const FEATURE3_LAYER_DEFS = [
  {
    key: "land_cover",
    selectionType: "land_cover",
    pane: "landCoverPane",
    zIndex: 320,
    getFeatureId: (feature, idx) =>
      `lc_${feature?.properties?.class_name || "cls"}_${idx}`,
    getStyle: (feature) => {
      const cls = String(feature?.properties?.class_name || "").toLowerCase();
      const col = LAND_COVER_PALETTE[cls] || "#6B7C6E";
      return {
        fillColor: col,
        fillOpacity: cls === "forest" ? 0.34 : cls === "water" ? 0.32 : 0.28,
        color: col,
        opacity: 0.72,
        weight: 1.2,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getSelectedStyle: (feature) => {
      const cls = String(feature?.properties?.class_name || "").toLowerCase();
      return {
        fillColor: LAND_COVER_PALETTE[cls] || "#6B7C6E",
        fillOpacity: 0.48,
        color: "#FFFFFF",
        opacity: 1.0,
        weight: 2.8,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      const conf =
        p.mean_confidence != null
          ? ` &middot; ${(Number(p.mean_confidence) * 100).toFixed(0)}% conf`
          : "";
      return `<strong>Land Cover:</strong> ${escapeHtml(p.class_name || "unknown")}${conf}`;
    },
  },
  {
    key: "transmission_spans",
    selectionType: "transmission_span",
    pane: "txSpansPane",
    zIndex: 420,
    getFeatureId: (feature) => feature?.properties?.span_id,
    getStyle: (feature) => {
      const tier = String(feature?.properties?.risk_tier || "low").toLowerCase();
      if (tier === "critical" || tier === "high") {
        return {
          color: "#EF4444",
          opacity: 0.95,
          fillColor: "#EF4444",
          fillOpacity: 0.26,
          weight: 2.5,
          lineJoin: "round",
          smoothFactor: 0,
        };
      }
      if (tier === "moderate") {
        return {
          color: "#FACC15",
          opacity: 0.94,
          fillColor: "#FACC15",
          fillOpacity: 0.22,
          weight: 2.3,
          lineJoin: "round",
          smoothFactor: 0,
        };
      }
      return {
        color: "#4ADE80",
        opacity: 0.90,
        fillColor: "#4ADE80",
        fillOpacity: 0.16,
        weight: 2.1,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getSelectedStyle: (feature) => {
      const base = FEATURE3_LAYER_DEFS[1].getStyle(feature);
      return {
        ...base,
        color: "#FFFFFF",
        opacity: 1.0,
        weight: 4.0,
        fillOpacity: Math.min(0.46, (base.fillOpacity || 0.22) + 0.16),
      };
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      return `<strong>TX Span:</strong> ${escapeHtml(p.span_id)}<br/>Risk: ${escapeHtml(
        String(p.risk_tier || "").toUpperCase()
      )} (${Number(p.encroachment_risk_score ?? 0).toFixed(1)}/100) &middot; Canopy ${Number(
        p.max_canopy_height_m ?? 0
      ).toFixed(1)} m`;
    },
  },
  {
    key: "solar_parcels",
    selectionType: "solar_parcel",
    pane: "solarParcelsPane",
    zIndex: 450,
    getFeatureId: (feature) => feature?.properties?.parcel_id,
    getStyle: (feature) => {
      const st = String(feature?.properties?.status || "").toLowerCase();
      if (st === "pass") {
        return {
          color: "#22C55E",
          opacity: 0.96,
          fillColor: "#22C55E",
          fillOpacity: 0.15,
          weight: 2.9,
          dashArray: null,
          lineJoin: "round",
          smoothFactor: 0,
        };
      }
      if (st === "soft_flag") {
        return {
          color: "#FACC15",
          opacity: 0.96,
          fillColor: "#FACC15",
          fillOpacity: 0.14,
          weight: 2.9,
          dashArray: "7 4",
          lineJoin: "round",
          smoothFactor: 0,
        };
      }
      return {
        color: "#EF4444",
        opacity: 0.96,
        fillColor: "#EF4444",
        fillOpacity: 0.12,
        weight: 2.7,
        dashArray: null,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getSelectedStyle: (feature) => {
      const base = FEATURE3_LAYER_DEFS[2].getStyle(feature);
      return {
        ...base,
        color: "#FFFFFF",
        opacity: 1.0,
        weight: 4.2,
        dashArray: null,
        fillOpacity: 0.28,
      };
    },
    getPermanentLabel: (feature) => {
      const p = feature?.properties || {};
      if (!p.parcel_id) return null;
      const prefix = p.rank != null ? `#${p.rank} ` : "";
      return `${escapeHtml(prefix)}${escapeHtml(p.parcel_id)}`;
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      return `<strong>Solar Parcel:</strong> ${escapeHtml(p.parcel_id)}<br/>Status: ${escapeHtml(
        String(p.status || "").toUpperCase()
      )} &middot; Score: ${Number(p.final_score ?? 0).toFixed(1)}/100`;
    },
  },
  {
    key: "telecom_links",
    selectionType: "telecom_link",
    pane: "telecomLinksPane",
    zIndex: 480,
    getFeatureId: (feature) =>
      feature?.properties?.link_id || feature?.properties?.site_id,
    getStyle: (feature) => {
      const vis = getAttenuationVisuals(feature?.properties);
      return {
        color: vis.color,
        weight: vis.weight,
        opacity: 0.96,
        dashArray: vis.dashArray,
        lineCap: "round",
        smoothFactor: 0,
      };
    },
    getSelectedStyle: (feature) => {
      const vis = getAttenuationVisuals(feature?.properties);
      return {
        color: "#FFFFFF",
        weight: vis.weight + 2.0,
        opacity: 1.0,
        dashArray: null,
        lineCap: "round",
      };
    },
    getPermanentLabel: (feature) => {
      const p = feature?.properties || {};
      const label = p.site_id || p.link_id;
      if (!label) return null;
      return `${escapeHtml(label)} (${Number(p.estimated_attenuation_db ?? 0).toFixed(1)} dB)`;
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      return `<strong>Telecom Link:</strong> ${escapeHtml(
        p.site_id || p.link_id
      )}<br/>Loss: ${Number(p.estimated_attenuation_db ?? 0).toFixed(
        2
      )} dB &middot; Tower: ${Number(p.recommended_tower_height_m ?? 0).toFixed(0)} m`;
    },
    decorateFeature: (L, feature, group, paneName, onClick) => {
      const coords = feature?.geometry?.coordinates;
      if (feature?.geometry?.type !== "LineString" || !Array.isArray(coords) || coords.length < 2) {
        return [];
      }
      const vis = getAttenuationVisuals(feature.properties);
      const latLngs = coords.map((c) => [c[1], c[0]]);
      const casing = L.polyline(latLngs, {
        pane: paneName,
        color: "#09130D",
        weight: vis.weight + 3.2,
        opacity: 0.85,
        interactive: false,
      }).addTo(group);

      const endpoints = [latLngs[0], latLngs[latLngs.length - 1]].map((ll, idx) => {
        const marker = L.circleMarker(ll, {
          pane: paneName,
          radius: 4.8,
          color: "#09130D",
          weight: 1.8,
          fillColor: vis.color,
          fillOpacity: 1.0,
        }).addTo(group);
        marker.bindTooltip(idx === 0 ? "TX Endpoint" : "RX Endpoint", {
          direction: "top",
          className: "tm-map-tooltip",
        });
        marker.on("click", (ev) => {
          L.DomEvent.stopPropagation(ev);
          onClick();
        });
        return marker;
      });

      return { back: [casing], front: endpoints };
    },
  },
];

/**
 * Default Feature 3 inspector HTML renderer using real GeoJSON properties.
 */
export function renderFeature3InspectorHtml(selection) {
  if (!selection || !selection.feature) {
    return {
      title: "Feature Inspector",
      html: `
        <div class="inspector-placeholder">
          Click any solar parcel, transmission span, telecom link, or land-cover polygon on the map — or select a row in the ranked tables below — to inspect its real GeoJSON properties.
        </div>
      `,
    };
  }

  const { layer, feature } = selection;
  const p = feature.properties || {};

  if (layer === "solar_parcel") {
    const reasons = [
      ...(p.hard_exclusion_reasons || []),
      ...(p.soft_exclusion_reasons || []),
    ];
    const classMix = Object.entries(p.class_fractions || {})
      .filter(([, frac]) => Number(frac) > 0.005)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .map(([k, frac]) => `${k}: ${(Number(frac) * 100).toFixed(0)}%`)
      .join(", ");

    const factors = (p.score_breakdown || [])
      .map(
        (f) => `
        <div class="factor-row">
          <div class="factor-head">
            <span>${escapeHtml(String(f.name || "").replace(/_/g, " "))}</span>
            <span>${Number(f.score_0_100 ?? 0).toFixed(1)} / 100</span>
          </div>
          <div class="factor-bar"><div class="factor-fill" style="width:${Math.min(
            100,
            Math.max(0, Number(f.score_0_100 ?? 0))
          )}%"></div></div>
        </div>`
      )
      .join("");

    return {
      title: `Solar Parcel · ${p.parcel_id || selection.id}`,
      html: `
        <div class="kv-list">
          <span class="k">Status</span><span class="v">#${escapeHtml(p.rank ?? "—")} &nbsp; ${formatStatusBadge(p.status)}</span>
          <span class="k">Final Score</span><span class="v"><strong>${Number(p.final_score ?? 0).toFixed(1)} / 100</strong></span>
          <span class="k">Area</span><span class="v">${Number(p.area_ha ?? 0).toFixed(2)} ha (contiguity ${Number(p.contiguity_score ?? 0).toFixed(2)})</span>
          <span class="k">Land Cover</span><span class="v">${escapeHtml(classMix || "N/A")}</span>
          <span class="k">Mean Slope</span><span class="v">${p.mean_slope_deg != null ? `${Number(p.mean_slope_deg).toFixed(2)}°` : "N/A"}</span>
          <span class="k">Mean NDVI</span><span class="v">${p.mean_ndvi != null ? Number(p.mean_ndvi).toFixed(3) : "N/A"}</span>
          <span class="k">GHI</span><span class="v">${Number(p.ghi_kwh_m2_day ?? 0).toFixed(2)} kWh/m²/day</span>
          <span class="k">Reasons</span><span class="v">${reasons.length ? escapeHtml(reasons.join("; ")) : "Cleared all exclusions"}</span>
        </div>
        ${
          factors
            ? `<div style="margin-top:12px; padding-top:10px; border-top:1px solid var(--border-subtle);">${factors}</div>`
            : ""
        }
      `,
    };
  }

  if (layer === "transmission_span") {
    const delta =
      p.canopy_fraction_delta != null
        ? `${Number(p.canopy_fraction_delta) >= 0 ? "+" : ""}${(
            Number(p.canopy_fraction_delta) * 100
          ).toFixed(1)}%`
        : "Single-date";
    return {
      title: `Corridor Span · ${p.span_id || selection.id}`,
      html: `
        <div class="kv-list">
          <span class="k">Priority</span><span class="v">#${escapeHtml(p.priority_rank ?? "—")} &nbsp; ${formatStatusBadge(p.risk_tier)}</span>
          <span class="k">Corridor</span><span class="v mono">${escapeHtml(p.corridor_id || "N/A")}</span>
          <span class="k">Risk Score</span><span class="v"><strong>${Number(p.encroachment_risk_score ?? 0).toFixed(1)} / 100</strong></span>
          <span class="k">Span Length</span><span class="v">${Number(p.span_length_m ?? 0).toFixed(0)} m (${Number(p.buffer_area_m2 ?? 0).toFixed(0)} m² buffer)</span>
          <span class="k">Canopy Cover</span><span class="v">${(Number(p.tree_canopy_fraction ?? 0) * 100).toFixed(1)}% (&Delta; ${escapeHtml(delta)})</span>
          <span class="k">Max Canopy</span><span class="v">${Number(p.max_canopy_height_m ?? 0).toFixed(1)} m (${escapeHtml(p.canopy_height_source || "proxy")})</span>
          <span class="k">Clearance</span><span class="v">${Number(p.min_clearance_margin_m ?? 0).toFixed(1)} m margin</span>
          <span class="k">Action</span><span class="v">${escapeHtml(p.recommended_action || "N/A")}</span>
        </div>
      `,
    };
  }

  if (layer === "telecom_link") {
    const segs = Object.entries(p.segment_lengths_m || {})
      .filter(([, v]) => Number(v) > 0)
      .map(([k, v]) => `${k.replace(/_/g, " ")}: ${Number(v).toFixed(0)} m`)
      .join(", ");
    return {
      title: `Telecom Site · ${p.site_id || p.link_id || selection.id}`,
      html: `
        <div class="kv-list">
          <span class="k">Link ID</span><span class="v mono">${escapeHtml(p.link_id || "N/A")}</span>
          <span class="k">Coverage Risk</span><span class="v">${formatStatusBadge(p.coverage_risk)}</span>
          <span class="k">Total Loss</span><span class="v"><strong>${Number(p.estimated_attenuation_db ?? 0).toFixed(2)} dB</strong></span>
          <span class="k">ITU-R P.833</span><span class="v">${Number(p.itu_p833_vegetation_loss_db ?? 0).toFixed(2)} dB veg &middot; ${Number(p.clutter_loss_db ?? 0).toFixed(2)} dB clutter</span>
          <span class="k">Path Length</span><span class="v">${Number(p.path_length_m ?? 0).toFixed(0)} m</span>
          <span class="k">Rec. Tower</span><span class="v"><strong>${Number(p.recommended_tower_height_m ?? 0).toFixed(0)} m</strong></span>
          <span class="k">Max Canopy</span><span class="v">${Number(p.max_canopy_height_m ?? 0).toFixed(1)} m (${escapeHtml(p.canopy_height_source || "proxy")})</span>
          <span class="k">Segments</span><span class="v">${escapeHtml(segs || "N/A")}</span>
        </div>
      `,
    };
  }

  // Fallback generic GeoJSON feature inspector (land_cover or teammate custom layers)
  const areaHa = p.area_m2 != null ? `${(Number(p.area_m2) / 10000).toFixed(2)} ha` : null;
  if (layer === "land_cover") {
    return {
      title: `Land Cover · ${p.class_name || "Polygon"}`,
      html: `
        <div class="kv-list">
          <span class="k">Class</span><span class="v"><strong>${escapeHtml(p.class_name || "unknown")}</strong> (ID ${escapeHtml(p.class_id ?? "—")})</span>
          ${areaHa ? `<span class="k">Area</span><span class="v">${escapeHtml(areaHa)}</span>` : ""}
          <span class="k">Confidence</span><span class="v">${p.mean_confidence != null ? `${(Number(p.mean_confidence) * 100).toFixed(1)}%` : "N/A"}</span>
          <span class="k">Source</span><span class="v">${escapeHtml(p.prediction_source || "N/A")}</span>
          <span class="k">Scheme</span><span class="v">${escapeHtml(p.scheme || "N/A")}</span>
        </div>
      `,
    };
  }

  const genericRows = Object.entries(p)
    .slice(0, 12)
    .map(
      ([k, v]) =>
        `<span class="k">${escapeHtml(k)}</span><span class="v">${escapeHtml(
          typeof v === "object" ? JSON.stringify(v) : v
        )}</span>`
    )
    .join("");
  return {
    title: `${layer} · ${selection.id || "Feature"}`,
    html: `<div class="kv-list">${genericRows || "<span class='v'>No properties</span>"}</div>`,
  };
}

/**
 * Create a reusable Leaflet GeoJSON map renderer.
 */
export function createGeoJsonMapRenderer(containerEl, options = {}) {
  const {
    layerDefs = FEATURE3_LAYER_DEFS,
    initialVisibility = {},
    defaultBasemap = "offline",
    inspectorEl = null,
    inspectorTitleEl = null,
    clearSelectionBtn = null,
    crsReadoutEl = null,
    coordReadoutEl = null,
    basemapStatusEl = null,
    renderInspectorHtml = renderFeature3InspectorHtml,
    onSelectFeature = null,
  } = options;

  const L = typeof window !== "undefined" ? window.L : null;
  let map = null;
  let activeTileLayer = null;
  let activeBasemapId = defaultBasemap;
  let currentLayersData = {};
  let visibility = {};
  let layerGroups = new Map();
  let featureRegistry = new Map(); // `${selectionType}::${id}` -> { leafletLayer, def, feature, selectionType, id }
  let selectedKey = null;
  let combinedBounds = null;

  layerDefs.forEach((d) => {
    if (Object.prototype.hasOwnProperty.call(initialVisibility, d.key)) {
      visibility[d.key] = Boolean(initialVisibility[d.key]);
    } else {
      visibility[d.key] = d.defaultVisible !== false;
    }
  });

  function updateInspectorDom(selection) {
    if (!inspectorEl) return;
    const rendered = renderInspectorHtml(selection);
    if (inspectorTitleEl) inspectorTitleEl.textContent = rendered.title;
    if (clearSelectionBtn) {
      clearSelectionBtn.style.display = selection ? "inline-flex" : "none";
    }
    inspectorEl.innerHTML = rendered.html;
  }

  if (!L || !containerEl) {
    if (containerEl) {
      containerEl.innerHTML = `
        <div class="map-offline-notice">
          Leaflet library could not be loaded from CDN. Connect to the internet once to cache Leaflet, or vendor leaflet.js locally.
        </div>
      `;
    }
    updateInspectorDom(null);
    return {
      isReady: () => false,
      setGeoJsonLayers: () => {},
      setLayerVisible: () => {},
      setBasemap: () => {},
      selectFeature: () => {},
      clearSelection: () => {},
      zoomIn: () => {},
      zoomOut: () => {},
      fitToData: () => {},
    };
  }

  map = L.map(containerEl, {
    zoomControl: false,
    attributionControl: true,
    zoomSnap: 0.25,
    zoomDelta: 0.5,
    minZoom: 2,
    maxZoom: 21,
    preferCanvas: false,
  });

  L.control.scale({ metric: true, imperial: false, position: "bottomleft" }).addTo(map);

  // Dedicated non-interactive label pane above all vector strokes
  if (!map.getPane("mapLabelsPane")) {
    const labelPane = map.createPane("mapLabelsPane");
    labelPane.style.zIndex = "520";
    labelPane.style.pointerEvents = "none";
  }

  // Register dedicated panes so foreground vectors always receive clicks above land cover
  layerDefs.forEach((def) => {
    if (!map.getPane(def.pane)) {
      const pane = map.createPane(def.pane);
      pane.style.zIndex = String(def.zIndex || 400);
    }
    layerGroups.set(def.key, L.featureGroup());
  });

  // Clicking empty map space clears feature selection
  map.on("click", () => {
    clearSelection();
  });

  // Live cursor coordinate readout in geographic WGS84 degrees
  map.on("mousemove", (ev) => {
    if (!coordReadoutEl) return;
    const { lat, lng } = ev.latlng;
    const ns = lat >= 0 ? "N" : "S";
    const ew = lng >= 0 ? "E" : "W";
    coordReadoutEl.textContent = `Cursor: ${Math.abs(lat).toFixed(5)}° ${ns}, ${Math.abs(
      lng
    ).toFixed(5)}° ${ew}`;
  });

  map.on("mouseout", () => {
    if (coordReadoutEl) coordReadoutEl.textContent = "Cursor: —";
  });

  if (clearSelectionBtn) {
    clearSelectionBtn.addEventListener("click", () => clearSelection());
  }

  // Keep map sized cleanly on container resize
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      map.invalidateSize({ pan: false });
    });
    ro.observe(containerEl);
  }

  function setBasemap(basemapId) {
    const preset = BASEMAP_PRESETS[basemapId] || BASEMAP_PRESETS.offline;
    activeBasemapId = preset.id;

    if (activeTileLayer) {
      map.removeLayer(activeTileLayer);
      activeTileLayer = null;
    }

    containerEl.classList.toggle("is-offline-grid", !preset.url);
    if (basemapStatusEl) basemapStatusEl.textContent = "";

    if (preset.url) {
      activeTileLayer = L.tileLayer(preset.url, preset.options || {});
      activeTileLayer.on("tileerror", () => {
        if (basemapStatusEl) {
          basemapStatusEl.textContent = "Tile server unreachable (offline grid visible)";
        }
        containerEl.classList.add("is-offline-grid");
      });
      activeTileLayer.addTo(map);
    }
  }

  function applySelectionVisuals(nextKey) {
    if (selectedKey && featureRegistry.has(selectedKey)) {
      const prev = featureRegistry.get(selectedKey);
      prev.leafletLayer.setStyle(prev.def.getStyle(prev.feature));
    }
    selectedKey = nextKey;
    if (selectedKey && featureRegistry.has(selectedKey)) {
      const curr = featureRegistry.get(selectedKey);
      const selStyle = curr.def.getSelectedStyle
        ? curr.def.getSelectedStyle(curr.feature)
        : curr.def.getStyle(curr.feature);
      curr.leafletLayer.setStyle(selStyle);
      if (typeof curr.leafletLayer.bringToFront === "function") {
        curr.leafletLayer.bringToFront();
      }
    }
  }

  function selectFeature(selectionType, id, options = {}) {
    const key = `${selectionType}::${id}`;
    const entry = featureRegistry.get(key);
    if (!entry) return;

    applySelectionVisuals(key);
    const payload = {
      layer: entry.selectionType,
      id: entry.id,
      feature: entry.feature,
    };
    updateInspectorDom(payload);

    if (options.panTo && entry.leafletLayer.getBounds) {
      const b = entry.leafletLayer.getBounds();
      if (b && b.isValid()) {
        map.panInsideBounds(b, { animate: true });
      }
    }

    if (typeof onSelectFeature === "function") {
      onSelectFeature(payload);
    }
  }

  function clearSelection() {
    applySelectionVisuals(null);
    updateInspectorDom(null);
    if (typeof onSelectFeature === "function") {
      onSelectFeature(null);
    }
  }

  function rebuildLayers({ autoFit = true } = {}) {
    featureRegistry.clear();
    selectedKey = null;
    const allBounds = L.latLngBounds([]);

    layerDefs.forEach((def) => {
      const group = layerGroups.get(def.key);
      group.clearLayers();
      if (map.hasLayer(group)) {
        map.removeLayer(group);
      }

      const fc = currentLayersData[def.key];
      if (!fc || !Array.isArray(fc.features) || fc.features.length === 0) {
        return;
      }

      let featIdx = 0;
      const deferredDecorations = [];
      const geoJsonLayer = L.geoJSON(fc, {
        pane: def.pane,
        style: (feature) => def.getStyle(feature),
        onEachFeature: (feature, leafletLayer) => {
          const idx = featIdx++;
          const fid = String(def.getFeatureId(feature, idx) ?? `f_${idx}`);
          const selType = def.selectionType || def.key;
          const regKey = `${selType}::${fid}`;

          featureRegistry.set(regKey, {
            leafletLayer,
            def,
            feature,
            selectionType: selType,
            id: fid,
          });

          if (def.getHoverTooltip) {
            const tip = def.getHoverTooltip(feature);
            if (tip) {
              leafletLayer.bindTooltip(tip, {
                sticky: true,
                direction: "top",
                className: "tm-map-tooltip",
              });
            }
          }

          if (def.getPermanentLabel) {
            const labelHtml = def.getPermanentLabel(feature);
            if (labelHtml && leafletLayer.getBounds) {
              const center = leafletLayer.getBounds().getCenter();
              const labelMarker = L.marker(center, {
                pane: "mapLabelsPane",
                interactive: false,
                icon: L.divIcon({
                  className: `tm-map-pill tm-pill-${selType}`,
                  html: `<span>${labelHtml}</span>`,
                  iconSize: [0, 0],
                }),
              });
              group.addLayer(labelMarker);
            }
          }

          const handleSelect = () => {
            selectFeature(selType, fid, { panTo: false });
          };

          leafletLayer.on("click", (ev) => {
            L.DomEvent.stopPropagation(ev);
            handleSelect();
          });

          if (typeof def.decorateFeature === "function") {
            const dec = def.decorateFeature(L, feature, group, def.pane, handleSelect);
            if (dec) deferredDecorations.push(dec);
          }
        },
      });

      group.addLayer(geoJsonLayer);
      const b = geoJsonLayer.getBounds();
      if (b && b.isValid()) {
        allBounds.extend(b);
      }

      if (visibility[def.key] !== false) {
        group.addTo(map);
        deferredDecorations.forEach((dec) => {
          (dec.back || []).forEach((l) => typeof l.bringToBack === "function" && l.bringToBack());
          (dec.front || []).forEach((l) => typeof l.bringToFront === "function" && l.bringToFront());
        });
      }
    });

    combinedBounds = allBounds.isValid() ? allBounds : null;
    updateInspectorDom(null);

    if (autoFit && combinedBounds) {
      fitToData();
    }
  }

  function checkSyntheticBoxGeometries(layersObj) {
    let polyCount = 0;
    let fiveVertexBoxCount = 0;
    Object.values(layersObj || {}).forEach((fc) => {
      (fc?.features || []).forEach((f) => {
        if (f?.geometry?.type === "Polygon" && Array.isArray(f.geometry.coordinates?.[0])) {
          polyCount += 1;
          if (f.geometry.coordinates[0].length === 5) {
            fiveVertexBoxCount += 1;
          }
        }
      });
    });
    if (polyCount > 0 && fiveVertexBoxCount === polyCount && typeof console !== "undefined") {
      // TODO(scenario-geometries): Swap synthetic `box(...)` fixtures in `run_karnataka_scenario.py` /
      // `run_feature3_demo.py` for real cadastral/WDPA/Bharatlas/OSM parcel polygons + real S2 scenes.
      console.info(
        `[TerraLedger mapRenderer] Rendering exact GeoJSON ring coordinates via L.geoJSON (${polyCount} polygons). ` +
          "Note: all polygons in this cached scenario fixture are 5-vertex synthetic rectangles generated by " +
          "the backend scenario script (e.g. run_karnataka_scenario.py box() helpers), not a frontend bounding-box " +
          "approximation. Supplying real cadastral/WDPA/OSM parcel boundaries or running a real Sentinel-2 GeoTIFF " +
          "will render organic multi-vertex boundaries aligned with basemap roads and water features."
      );
    }
  }

  function setGeoJsonLayers(layersObj = {}, meta = {}) {
    currentLayersData = layersObj || {};
    checkSyntheticBoxGeometries(currentLayersData);
    if (crsReadoutEl) {
      const outCrs = meta.outputCrs || "EPSG:4326";
      const nativeCrs = meta.nativeCrs;
      crsReadoutEl.textContent =
        nativeCrs && nativeCrs !== outCrs
          ? `CRS: ${outCrs} (native ${nativeCrs})`
          : `CRS: ${outCrs}`;
    }
    rebuildLayers({ autoFit: meta.autoFit !== false });
  }

  function setLayerVisible(layerKey, isVisible) {
    visibility[layerKey] = Boolean(isVisible);
    const group = layerGroups.get(layerKey);
    if (!group) return;
    if (visibility[layerKey]) {
      if (!map.hasLayer(group)) group.addTo(map);
    } else if (map.hasLayer(group)) {
      map.removeLayer(group);
    }
  }

  function fitToData() {
    if (combinedBounds && combinedBounds.isValid()) {
      map.fitBounds(combinedBounds, {
        padding: [32, 32],
        maxZoom: 18,
        animate: true,
      });
    } else {
      map.setView([14.014, 76.854], 14);
    }
  }

  // Initialize default offline-safe basemap and initial view
  setBasemap(activeBasemapId);
  map.setView([14.014, 76.854], 14);
  updateInspectorDom(null);

  return {
    isReady: () => true,
    getLeafletMap: () => map,
    setGeoJsonLayers,
    setLayerVisible,
    setBasemap,
    selectFeature,
    clearSelection,
    zoomIn: () => map.zoomIn(),
    zoomOut: () => map.zoomOut(),
    fitToData,
  };
}

// ============================================================================
// Module 1 (/v1/classify) Shared Layer Config & Inspector Renderer
// ============================================================================
export const CLASSIFY_LAYER_DEFS = [
  {
    key: "classified_polygons",
    selectionType: "classified_polygon",
    pane: "classifyPolygonsPane",
    zIndex: 340,
    getFeatureId: (feature, idx) =>
      feature?.properties?.polygon_id || `lc_poly_${idx + 1}`,
    getStyle: (feature) => {
      const cls = String(
        feature?.properties?.class || feature?.properties?.class_name || ""
      ).toLowerCase();
      const col = LAND_COVER_PALETTE[cls] || "#6B7C6E";
      return {
        fillColor: col,
        fillOpacity: cls === "forest" ? 0.36 : 0.30,
        color: col,
        opacity: 0.85,
        weight: 1.6,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getSelectedStyle: (feature) => {
      const cls = String(
        feature?.properties?.class || feature?.properties?.class_name || ""
      ).toLowerCase();
      return {
        fillColor: LAND_COVER_PALETTE[cls] || "#6B7C6E",
        fillOpacity: 0.52,
        color: "#FFFFFF",
        opacity: 1.0,
        weight: 3.6,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getPermanentLabel: (feature) => {
      const p = feature?.properties || {};
      const cls = p.class || p.class_name;
      const area = Number(p.area_ha ?? 0);
      if (!cls || area < 1.2) return null;
      return `${escapeHtml(cls)} &middot; ${area.toFixed(1)} ha`;
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      const cls = p.class || p.class_name || "unknown";
      return `<strong>${escapeHtml(p.polygon_id || "Polygon")}</strong> &middot; ${escapeHtml(
        cls
      )}<br/>Area: ${Number(p.area_ha ?? 0).toFixed(2)} ha &middot; Conf: ${(
        Number(p.mean_confidence ?? 0) * 100
      ).toFixed(1)}%`;
    },
  },
];

export function renderClassifyInspectorHtml(selection) {
  if (!selection || !selection.feature) {
    return {
      title: "Polygon Inspector",
      html: `
        <div class="inspector-placeholder">
          Click any classified land-cover polygon on the map or select a row in the table below to inspect its class, area (ha), confidence, scene IDs, and model provenance.
        </div>
      `,
    };
  }
  const p = selection.feature.properties || {};
  const cls = p.class || p.class_name || "unknown";
  const scenes = Array.isArray(p.source_scene_ids)
    ? p.source_scene_ids.join(", ")
    : String(p.source_scene_ids || "N/A");
  return {
    title: `${p.polygon_id || "Polygon"} · ${cls}`,
    html: `
      <div class="kv-list">
        <span class="k">Class</span><span class="v"><strong>${escapeHtml(cls)}</strong> (ID ${escapeHtml(p.class_id ?? "—")})</span>
        <span class="k">Confidence</span><span class="v">${(Number(p.mean_confidence ?? 0) * 100).toFixed(1)}% &nbsp; ${formatStatusBadge(p.confidence_tier || (p.is_fallback ? "soft_flag" : "pass"))}</span>
        <span class="k">Area</span><span class="v"><strong>${Number(p.area_ha ?? 0).toFixed(2)} ha</strong> (${Number(p.area_m2 ?? 0).toFixed(0)} m²)</span>
        <span class="k">Scheme</span><span class="v">${escapeHtml(p.scheme || "N/A")}</span>
        <span class="k">Acquired</span><span class="v">${escapeHtml(p.acquisition_date || "N/A")}</span>
        <span class="k">Scene IDs</span><span class="v mono">${escapeHtml(scenes)}</span>
        <span class="k">Model</span><span class="v mono">${escapeHtml(p.model_version || "N/A")}</span>
        <span class="k">Source</span><span class="v">${escapeHtml(p.prediction_source || "N/A")}</span>
      </div>
    `,
  };
}

// ============================================================================
// Module 2 (/v1/change) Shared Layer Config & Inspector Renderer
// ============================================================================
export const CHANGE_CATEGORY_COLORS = {
  deforestation_or_mining: "#EF4444",
  forest_to_builtup: "#DC2626",
  wetland_encroachment: "#E11D48",
  forest_to_cropland: "#F97316",
  plantation_clearing: "#FB923C",
  plantation_to_builtup: "#F97316",
  lake_or_wetland_shrinkage: "#EC4899",
  wetland_to_cropland: "#F472B6",
  peri_urban_conversion: "#FACC15",
  cropland_degradation_or_fallow: "#EAB308",
  campa_afforestation_gain: "#22C55E",
  campa_plantation_gain: "#4ADE80",
  agroforestry_regrowth: "#10B981",
};

function getChangePolygonColor(props = {}) {
  const cat = String(props.change_category || "").toLowerCase();
  if (CHANGE_CATEGORY_COLORS[cat]) return CHANGE_CATEGORY_COLORS[cat];
  const sev = String(props.severity || "").toLowerCase();
  if (sev === "critical") return "#EF4444";
  if (sev === "high") return "#F97316";
  if (sev === "pass") return "#22C55E";
  return "#FACC15";
}

export const CHANGE_LAYER_DEFS = [
  {
    key: "before_land_cover",
    selectionType: "before_land_cover",
    pane: "changeBeforePane",
    zIndex: 345,
    defaultVisible: false,
    getFeatureId: (feature, idx) =>
      `before_${feature?.properties?.polygon_id || idx}`,
    getStyle: (feature) => {
      const cls = String(
        feature?.properties?.class || feature?.properties?.class_name || ""
      ).toLowerCase();
      const col = LAND_COVER_PALETTE[cls] || "#6B7C6E";
      return {
        fillColor: col,
        fillOpacity: 0.30,
        color: col,
        opacity: 0.75,
        weight: 1.2,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      return `<strong>Before (${escapeHtml(p.acquisition_date || "T0")}):</strong> ${escapeHtml(
        p.class || p.class_name || "unknown"
      )} (${Number(p.area_ha ?? 0).toFixed(2)} ha)`;
    },
  },
  {
    key: "after_land_cover",
    selectionType: "after_land_cover",
    pane: "changeAfterPane",
    zIndex: 355,
    defaultVisible: false,
    getFeatureId: (feature, idx) =>
      `after_${feature?.properties?.polygon_id || idx}`,
    getStyle: (feature) => {
      const cls = String(
        feature?.properties?.class || feature?.properties?.class_name || ""
      ).toLowerCase();
      const col = LAND_COVER_PALETTE[cls] || "#6B7C6E";
      return {
        fillColor: col,
        fillOpacity: 0.30,
        color: col,
        opacity: 0.75,
        weight: 1.2,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      return `<strong>After (${escapeHtml(p.acquisition_date || "Tk")}):</strong> ${escapeHtml(
        p.class || p.class_name || "unknown"
      )} (${Number(p.area_ha ?? 0).toFixed(2)} ha)`;
    },
  },
  {
    key: "aoi_boundary",
    selectionType: "aoi_boundary",
    pane: "changeBoundaryPane",
    zIndex: 410,
    defaultVisible: true,
    getFeatureId: (_, idx) => `aoi_${idx}`,
    getStyle: () => ({
      color: "#FDE047",
      weight: 2.0,
      dashArray: "7 5",
      fillOpacity: 0.0,
    }),
    getHoverTooltip: (feature) =>
      `<strong>AOI Boundary</strong> (${Number(feature?.properties?.area_ha ?? 0).toFixed(1)} ha)`,
  },
  {
    key: "change_polygons",
    selectionType: "change_polygon",
    pane: "changePolygonsPane",
    zIndex: 465,
    defaultVisible: true,
    getFeatureId: (feature, idx) =>
      feature?.properties?.change_id || `chg_${idx + 1}`,
    getStyle: (feature) => {
      const col = getChangePolygonColor(feature?.properties);
      return {
        color: col,
        opacity: 0.96,
        fillColor: col,
        fillOpacity: 0.28,
        weight: 2.8,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getSelectedStyle: (feature) => {
      const col = getChangePolygonColor(feature?.properties);
      return {
        color: "#FFFFFF",
        opacity: 1.0,
        fillColor: col,
        fillOpacity: 0.48,
        weight: 4.2,
        lineJoin: "round",
        smoothFactor: 0,
      };
    },
    getPermanentLabel: (feature) => {
      const p = feature?.properties || {};
      if (!p.from_class || !p.to_class) return null;
      return `${escapeHtml(p.from_class)} &rarr; ${escapeHtml(p.to_class)} (${Number(
        p.area_ha ?? 0
      ).toFixed(1)} ha)`;
    },
    getHoverTooltip: (feature) => {
      const p = feature?.properties || {};
      return `<strong>${escapeHtml(p.change_id || "Change")}:</strong> ${escapeHtml(
        p.from_class
      )} &rarr; ${escapeHtml(p.to_class)}<br/>Area: ${Number(p.area_ha ?? 0).toFixed(
        2
      )} ha &middot; ${escapeHtml(p.persistence_status || "")}`;
    },
  },
];

export function renderChangeInspectorHtml(selection) {
  if (!selection || !selection.feature) {
    return {
      title: "Transition Inspector",
      html: `
        <div class="inspector-placeholder">
          Click any flagged change polygon on the map or select a row in the Significant Transitions table below to inspect its class shift, area (ha), confidence, and multi-observation persistence status.
        </div>
      `,
    };
  }
  const { layer, feature } = selection;
  const p = feature.properties || {};

  if (layer === "change_polygon") {
    const persBadge = p.is_persistent
      ? formatStatusBadge("pass")
      : formatStatusBadge("soft_flag");
    return {
      title: `${p.change_id || "Change"} · ${p.from_class} → ${p.to_class}`,
      html: `
        <div class="kv-list">
          <span class="k">Transition</span><span class="v"><strong>${escapeHtml(p.from_class)} &rarr; ${escapeHtml(p.to_class)}</strong></span>
          <span class="k">Category</span><span class="v">${escapeHtml(String(p.change_category || "").replace(/_/g, " "))}</span>
          <span class="k">Severity</span><span class="v">${formatStatusBadge(p.severity)}</span>
          <span class="k">Area</span><span class="v"><strong>${Number(p.area_ha ?? 0).toFixed(2)} ha</strong> (${Number(p.area_m2 ?? 0).toFixed(0)} m²)</span>
          <span class="k">Confidence</span><span class="v">${(Number(p.mean_confidence ?? 0) * 100).toFixed(1)}%</span>
          <span class="k">Window</span><span class="v">${escapeHtml(p.before_date)} &rarr; ${escapeHtml(p.after_date)}</span>
          <span class="k">Persistence</span><span class="v">${persBadge} ${escapeHtml(p.persistence_status)} (${escapeHtml(p.confirming_observations)}/${escapeHtml(p.post_observations_evaluated)} post obs)</span>
        </div>
      `,
    };
  }

  return renderClassifyInspectorHtml(selection);
}

if (typeof window !== "undefined") {
  window.createGeoJsonMapRenderer = createGeoJsonMapRenderer;
}
