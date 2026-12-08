/**
 * Reusable "Connected Modules & Teammate Integration Hooks" UI Component.
 *
 * Teammates building separate feature frontends (Land Cover Classification,
 * Multi-Date Change Detection, Water & Wetland Monitoring, Provenance & CAMPA)
 * can import `renderModuleStatusPanel` and pass their own `activeModuleId` and
 * module list from `GET /v1/modules` without duplicating markup or logic.
 *
 * Usage:
 *   import { renderModuleStatusPanel } from "./components/moduleStatusPanel.js";
 *   renderModuleStatusPanel(containerEl, modulesArray, {
 *     activeModuleId: "feasibility",
 *     onSelectModule: (mod) => { ... }
 *   });
 */

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function renderModuleStatusPanel(container, modules = [], options = {}) {
  if (!container) return;

  const { activeModuleId = null, onSelectModule = null } = options;

  if (!Array.isArray(modules) || modules.length === 0) {
    container.innerHTML = `<div class="inline-status">No platform modules reported.</div>`;
    return;
  }

  container.innerHTML = `
    <div class="module-status-list">
      ${modules
        .map((mod) => {
          const isConnected = Boolean(mod.connected);
          const isActive = activeModuleId && mod.id === activeModuleId;
          const isClickable = isConnected && Boolean(mod.url || mod.prefix || onSelectModule);
          const dotClass = isConnected ? "connected" : "standby";
          const pillText = isConnected ? "Connected" : "Standby";

          return `
            <div
              class="module-status-item ${isClickable ? "is-clickable" : ""} ${isActive ? "is-active" : ""}"
              data-module-id="${escapeHtml(mod.id)}"
              title="${escapeHtml(mod.description || mod.prefix || "")}"
            >
              <div class="module-status-info">
                <span class="module-dot ${dotClass}"></span>
                <div class="module-name-wrap">
                  <span class="module-title">${escapeHtml(mod.name)}</span>
                  <span class="module-prefix">${escapeHtml(mod.prefix || "")}</span>
                </div>
              </div>
              <span class="module-pill ${dotClass}">${pillText}</span>
            </div>
          `;
        })
        .join("")}
    </div>
  `;

  container.querySelectorAll(".module-status-item.is-clickable").forEach((row) => {
    row.addEventListener("click", () => {
      const modId = row.getAttribute("data-module-id");
      const mod = modules.find((m) => String(m.id) === modId);
      if (!mod) return;
      if (typeof onSelectModule === "function") {
        onSelectModule(mod);
      } else if (mod.url) {
        window.location.href = mod.url;
      }
    });
  });
}

// Expose on window as well so non-module scripts can reuse it directly
if (typeof window !== "undefined") {
  window.renderModuleStatusPanel = renderModuleStatusPanel;
}
