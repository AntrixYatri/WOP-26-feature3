"""Modular FastAPI routers for Feature 3 and teammate integrations.

Teammates can add their own router modules here (e.g. ``classify.py``,
``change.py``, ``water.py``, ``provenance.py``) and mount them via
``create_app(extra_routers=[...])`` in ``api/app.py``.
"""

from .integrations import IntegrationRegistry, create_integrations_router

__all__ = ["IntegrationRegistry", "create_integrations_router"]
