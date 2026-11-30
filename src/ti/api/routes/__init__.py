"""HTTP API routes by area: one file — one ``router = APIRouter(...)``.

Wiring is one line in :data:`ROUTE_MODULES` (file name without ``.py``). A module may
also declare ``EXCEPTION_HANDLERS: dict[type[Exception], handler]`` — app.py
registers them itself — and ``STARTUP(app, service)``, called after the service starts
(it must not block startup: long work goes to a background thread). Shared dependencies (keys, service, stores) live in ``ti.api.deps``.
"""

from __future__ import annotations

ROUTE_MODULES: tuple[str, ...] = (
    "health",
    "mode",
    "datasets",
    "training",
    "models",
    "decision_config",
    "decisions",
    "monitoring",
    "read",
    "watchlist",
    "sources_bank",
    "audit",
    "status",
    "settings",  # last: the /v1/settings/{section_id} catalogue must not intercept the routes above
)
