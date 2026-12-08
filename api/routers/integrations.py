"""Teammate module discovery, dynamic registration, and Main Hub home-page hooks.

Endpoints
---------
GET  /v1/modules                 List Feature 3 + planned/registered teammate modules
POST /v1/integrations/register   Register or update a teammate feature module at runtime
GET  /v1/integrations/home       Read the configured Main Hub / home-page redirect URL
POST /v1/integrations/home       Set or update the Main Hub / home-page redirect URL
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, FastAPI
from pydantic import BaseModel, Field


class ModuleRegistrationRequest(BaseModel):
    """Payload for ``POST /v1/integrations/register``."""

    id: str = Field(..., description="Unique module identifier (e.g. 'classification', 'change_detection', 'custom').")
    name: str = Field(..., description="Human-readable module title.")
    prefix: str = Field(..., description="API prefix or route (e.g. '/v1/classify').")
    url: str | None = Field(default=None, description="Optional UI/redirect URL for the module.")
    endpoints: list[str] = Field(default_factory=list, description="List of exposed endpoints.")
    description: str = Field(default="", description="Short description of the module.")
    connected: bool = Field(default=True, description="Whether the module is currently connected.")


class HomePageConfigRequest(BaseModel):
    """Payload for ``POST /v1/integrations/home``."""

    home_url: str = Field(default="", description="Main Hub / home page URL or route (e.g. 'http://localhost:3000/' or '/hub').")
    label: str = Field(default="Back to Main Hub", description="Optional button label shown in the Feature 3 header.")


@dataclass
class IntegrationRegistry:
    """In-memory registry for Main Hub URL and dynamically registered teammate modules."""

    home_url: str = field(default_factory=lambda: os.environ.get("HOME_PAGE_URL", "").strip())
    home_label: str = "Back to Main Hub"
    registered_modules: dict[str, dict[str, Any]] = field(default_factory=dict)

    def build_modules_list(self, registered_paths: set[str]) -> list[dict[str, Any]]:
        """Combine Feature 3, active/planned modules, and dynamically registered modules."""
        classify_connected = any(p.startswith("/v1/classify") for p in registered_paths)
        change_connected = any(p.startswith("/v1/change") for p in registered_paths)
        builtins: list[dict[str, Any]] = [
            {
                "id": "feasibility",
                "name": "Feature 3: Site Feasibility",
                "connected": True,
                "prefix": "/v1/feasibility",
                "url": "/",
                "endpoints": [
                    "GET /v1/feasibility/demo",
                    "GET /v1/feasibility/real-samples",
                    "POST /v1/feasibility/corridor",
                ],
                "description": "Telecom RF attenuation, transmission corridor encroachment, and solar site screening.",
            },
            {
                "id": "classification",
                "name": "Land Cover Classification",
                "connected": classify_connected,
                "prefix": "/v1/classify",
                "url": "/classify" if classify_connected else None,
                "endpoints": (
                    ["GET /v1/classify/demo", "POST /v1/classify"]
                    if classify_connected
                    else []
                ),
                "description": (
                    "Sentinel-2 land cover classification (ps4 & full 6-class schemes) with 0.5 ha MMU filtering and Douglas-Peucker vectorization."
                    if classify_connected
                    else "Teammate hook: mount an APIRouter with prefix '/v1/classify' or register via POST /v1/integrations/register."
                ),
            },
            {
                "id": "change_detection",
                "name": "Multi-Date Change Detection",
                "connected": change_connected,
                "prefix": "/v1/change",
                "url": "/change" if change_connected else None,
                "endpoints": (
                    ["GET /v1/change/demo", "POST /v1/change"]
                    if change_connected
                    else []
                ),
                "description": (
                    "Multi-date land cover transition matrix, significant change polygons, and multi-observation persistence filtering."
                    if change_connected
                    else "Teammate hook: mount an APIRouter with prefix '/v1/change' or register via POST /v1/integrations/register."
                ),
            },
            {
                "id": "water_audit",
                "name": "Water & Wetland Monitoring",
                "connected": any(p.startswith("/v1/water") for p in registered_paths),
                "prefix": "/v1/water",
                "url": None,
                "endpoints": [],
                "description": "Teammate hook: mount an APIRouter with prefix '/v1/water' or register via POST /v1/integrations/register.",
            },
            {
                "id": "provenance_audit",
                "name": "Provenance & CAMPA Audit",
                "connected": any(p.startswith("/v1/provenance") or p.startswith("/v1/campa") for p in registered_paths),
                "prefix": "/v1/provenance",
                "url": None,
                "endpoints": [],
                "description": "Teammate hook: mount an APIRouter with prefix '/v1/provenance' or '/v1/campa'.",
            },
        ]

        by_id = {m["id"]: m for m in builtins}
        for mod_id, entry in self.registered_modules.items():
            if mod_id in by_id:
                by_id[mod_id] = {**by_id[mod_id], **entry}
            else:
                by_id[mod_id] = dict(entry)
        return list(by_id.values())


def create_integrations_router(
    application: FastAPI,
    registry: IntegrationRegistry,
) -> APIRouter:
    """Create the ``/v1/modules`` and ``/v1/integrations/*`` router."""
    router = APIRouter(tags=["Integrations & Main Hub"])

    @router.get("/v1/modules")
    def list_modules() -> dict[str, Any]:
        """Module discovery hook for Feature 3 and teammate APIRouters."""
        registered_paths = set(application.openapi().get("paths", {}).keys())
        return {
            "home_url": registry.home_url or None,
            "home_label": registry.home_label,
            "modules": registry.build_modules_list(registered_paths),
        }

    @router.post("/v1/integrations/register")
    def register_module(req: ModuleRegistrationRequest) -> dict[str, Any]:
        """Dynamically register or update a teammate feature module."""
        entry = req.model_dump()
        registry.registered_modules[req.id] = entry
        registered_paths = set(application.openapi().get("paths", {}).keys())
        return {
            "status": "registered",
            "module": entry,
            "modules": registry.build_modules_list(registered_paths),
        }

    @router.get("/v1/integrations/home")
    def get_home_config() -> dict[str, Any]:
        """Return the configured Main Hub / home-page redirect target."""
        return {
            "home_url": registry.home_url or None,
            "label": registry.home_label,
            "configured": bool(registry.home_url),
        }

    @router.post("/v1/integrations/home")
    def set_home_config(req: HomePageConfigRequest) -> dict[str, Any]:
        """Configure the Main Hub / home-page redirect URL for the viewer header."""
        registry.home_url = req.home_url.strip()
        registry.home_label = req.label.strip() or "Back to Main Hub"
        return {
            "home_url": registry.home_url or None,
            "label": registry.home_label,
            "configured": bool(registry.home_url),
        }

    return router
