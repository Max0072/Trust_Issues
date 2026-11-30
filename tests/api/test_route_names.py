"""Linter for the core's HTTP route names and the order of routes under /v1/settings/.

Rules: everything is under /v1/ (except /healthz and /readyz); static segments are lowercase words joined
by hyphens, no underscores; the first segment after /v1 is a track (training | serving) or a shared group;
a track's second segment comes from the approved list of its groups; datasets are laid out the same in both
tracks. The settings catalogue ``/v1/settings/{section_id}`` must not intercept the settings sections' own
routes.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.routing import Match

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig

from .conftest import ADMIN_KEY, DATA, DATA_KEY, IBAN_KEY

CONTOUR_GROUPS = {
    "training": {"datasets", "runs", "models", "harvests"},
    "serving": {"datasets", "sources", "decisions", "payments", "labels", "watchlist", "mule-alerts",
                "accounts", "subjects"},
}
"""Data tracks: training and serving. The purpose sets the address."""
COMMON = {"monitoring", "settings", "audit", "status"}
"""Shared groups, without a track prefix."""
TOP_LEVEL = set(CONTOUR_GROUPS) | COMMON
OLD_TOP_LEVEL = ("datasets", "labels", "training-runs", "models", "decisions", "payments", "watchlist",
                 "mule-alerts", "accounts", "subjects", "sources")
"""The core's old addresses from before the track split: removed entirely, no aliases."""
SEGMENT = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
PARAM = re.compile(r"^\{[a-z_][a-z0-9_]*(:[a-z]+)?\}$")


def _app():
    # without running lifespan: routers are only assembled, no data is read
    return create_app(Settings(data_root=Path("/nonexistent-ti-route-lint"), iban_hash_key=IBAN_KEY),
                      AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))


def _walk(routes: list) -> list:  # type: ignore[type-arg]
    """Routes in order, including included routers (FastAPI ≥ 0.16x wraps them in
    _IncludedRouter with ``original_router``), like ``route_paths`` in tests/test_assembly.py."""
    out = []
    for r in routes:
        inner = getattr(r, "original_router", None)
        sub = list(getattr(inner, "routes", []) or ([] if isinstance(r, APIRoute) else getattr(r, "routes", []) or []))
        if isinstance(r, APIRoute):
            out.append(r)
        out += _walk(sub)
    return out


def _routes() -> list[APIRoute]:
    return _walk(list(_app().routes))


def test_core_routes_follow_naming_rules() -> None:
    routes = _routes()
    paths = {r.path for r in routes}
    assert {"/healthz", "/readyz", "/v1/serving/decisions", "/v1/settings/mode", "/v1/audit"} <= paths  # full walk
    bad: list[str] = []
    for r in routes:
        if r.path in ("/healthz", "/readyz"):
            continue
        if not r.path.startswith("/v1/"):
            bad.append(f"{r.path}: not under /v1/")
            continue
        segs = r.path[len("/v1/"):].split("/")
        if segs[0] not in TOP_LEVEL:
            bad.append(f"{r.path}: first segment {segs[0]!r} is not in the approved list")
        elif segs[0] in CONTOUR_GROUPS:
            if len(segs) < 2 or segs[1] not in CONTOUR_GROUPS[segs[0]]:
                bad.append(f"{r.path}: group {segs[1:2]} is not in the list for contour {segs[0]}")
            elif not any(t.startswith(f"{segs[0]}-") for t in r.tags):
                bad.append(f"{r.path}: OpenAPI tag {r.tags} without contour prefix {segs[0]}-")
        for s in segs:
            if not (PARAM.match(s) or SEGMENT.match(s)):
                bad.append(f"{r.path}: segment {s!r} (lowercase words separated by hyphens)")
    assert not bad, "\n".join(bad)


def test_datasets_same_shape_in_both_contours() -> None:
    """The same routes and path parameter names for training and serving datasets."""
    shape = {c: {(m, r.path.removeprefix(f"/v1/{c}/datasets")) for r in _routes() for m in r.methods
                 if r.path.startswith(f"/v1/{c}/datasets")} for c in CONTOUR_GROUPS}
    assert shape["training"] == shape["serving"]
    assert {p for _, p in shape["training"]} == {"", "/{upload_id}", "/{upload_id}/files/{entity}",
                                                  "/{upload_id}/commit"}


@pytest.mark.parametrize("group", OLD_TOP_LEVEL)
def test_old_addresses_are_gone(group: str) -> None:
    left = [r.path for r in _routes() if r.path.startswith(f"/v1/{group}")]
    assert not left, left


def test_old_addresses_answer_404(client: TestClient) -> None:
    for method, path in (("POST", "/v1/datasets"), ("GET", "/v1/datasets"), ("POST", "/v1/decisions"),
                         ("GET", "/v1/training-runs"), ("GET", "/v1/models"), ("POST", "/v1/labels"),
                         ("GET", "/v1/watchlist"), ("POST", "/v1/payments/p1/outcome"),
                         ("POST", "/v1/sources/bank/datasets"), ("GET", "/v1/mule-alerts")):
        assert client.request(method, path, headers=DATA).status_code == 404, (method, path)


def _first_match(method: str, path: str) -> APIRoute:
    scope = {"type": "http", "method": method, "path": path, "root_path": ""}
    for r in _routes():  # in inclusion order: the first match serves the request
        if r.matches(scope)[0] == Match.FULL:
            return r
    raise AssertionError(f"no route for {method} {path}")


@pytest.mark.parametrize(("method", "path", "module"), [
    ("GET", "/v1/settings/mode", "ti.api.routes.mode"),
    ("PUT", "/v1/settings/mode", "ti.api.routes.mode"),
    ("GET", "/v1/settings/decision-config", "ti.api.routes.decision_config"),
    ("PUT", "/v1/settings/decision-config", "ti.api.routes.decision_config"),
    ("PATCH", "/v1/settings/decision-config", "ti.api.routes.decision_config"),
    ("GET", "/v1/settings/retraining-policy", "ti.api.routes.monitoring"),
    ("PUT", "/v1/settings/retraining-policy", "ti.api.routes.monitoring"),
    ("GET", "/v1/settings/help", "ti.api.routes.settings"),
    ("GET", "/v1/settings/budgets", "ti.api.routes.settings"),
])
def test_settings_catalog_does_not_shadow_routes(method: str, path: str, module: str) -> None:
    r = _first_match(method, path)
    assert r.endpoint.__module__ == module, f"{method} {path} → {r.endpoint.__module__}.{r.endpoint.__name__}"
    if path != "/v1/settings/budgets":
        assert "{" not in r.path, f"{method} {path} captured by template {r.path}"


def test_get_settings_mode_is_mode_route(client: TestClient) -> None:
    body = client.get("/v1/settings/mode", headers=DATA).json()
    assert body["mode"] in ("SHADOW", "LIVE") and "live_allowed" in body


def test_get_settings_decision_config_is_config_route(client: TestClient) -> None:
    r = client.get("/v1/settings/decision-config", headers=DATA)
    # without a released model: a 404 from the config route, not the catalogue's "no such section"
    assert r.status_code == 404 and "sections" not in r.json()
    assert "decision config" in r.json()["message"]


def test_get_settings_retraining_policy_is_policy_route(client: TestClient) -> None:
    body = client.get("/v1/settings/retraining-policy", headers=DATA).json()
    assert "min_new_labels" in body and "sections" not in body


def test_get_settings_help_is_help_route(client: TestClient) -> None:
    body = client.get("/v1/settings/help", headers=DATA).json()
    assert "routes" in body and "scenarios" in body


def test_settings_router_is_last_and_audit_included() -> None:
    """Previously ``audit`` was included after ``settings`` (or was not in the list): the catalogue could
    intercept the route, and the path could miss the linter."""
    from ti.api.routes import ROUTE_MODULES

    assert ROUTE_MODULES[-1] == "settings" and "audit" in ROUTE_MODULES
    assert _first_match("GET", "/v1/audit").endpoint.__module__ == "ti.api.routes.audit"
    assert _first_match("GET", "/readyz").endpoint.__module__ == "ti.api.routes.health"
