"""The assembly layer imports; commands and entry points are in place; there is no generator in the CLI."""

from __future__ import annotations

import inspect

from typer.testing import CliRunner

import ti.api.pipeline as pipeline
from ti.api import app, create_app
from ti.cli import app as cli_app


def route_paths(app) -> set[str]:  # noqa: ANN001
    """Route paths, including mounted routers (FastAPI >= 0.16x wraps them in _IncludedRouter)."""
    out: set[str] = set()
    stack = list(app.routes)
    while stack:
        r = stack.pop()
        if getattr(r, "path", None):
            out.add(r.path)
        inner = getattr(r, "original_router", None)
        stack += list(getattr(inner, "routes", []) or getattr(r, "routes", []) or [])
    return out


def test_app_importable() -> None:
    assert app.title == "Trust Issues" and callable(create_app)
    routes = route_paths(app)
    for path in ("/healthz", "/v1/training/datasets", "/v1/training/datasets/{upload_id}/files/{entity}", "/v1/training/datasets/{upload_id}/commit",
                 "/v1/serving/labels", "/v1/training/runs", "/v1/training/runs/{run_id}", "/v1/training/models",
                 "/v1/training/models/{version}/approve", "/v1/training/models/{version}/promote", "/v1/training/models/{version}/rollback",
                 "/v1/settings/decision-config", "/v1/settings/decision-config/simulate", "/v1/serving/decisions", "/v1/serving/decisions/{decision_id}/answers",
                 "/v1/monitoring", "/v1/monitoring/timeseries", "/v1/settings/mode", "/v1/settings/retraining-policy",
                 "/v1/serving/datasets", "/v1/serving/datasets/{upload_id}/files/{entity}", "/v1/serving/datasets/{upload_id}/commit"):
        assert path in routes, path


def test_cli_commands_registered() -> None:
    out = CliRunner().invoke(cli_app, ["--help"]).output
    for cmd in ("datasets", "features", "train", "models", "thresholds", "decide", "monitor", "bootstrap",
                "serve", "contracts"):
        assert cmd in out
    for gone in ("generate", "demo"):
        assert f" {gone} " not in out
    plain = {"NO_COLOR": "1", "TERM": "dumb", "FORCE_COLOR": None}  # help output is compared as text
    assert "--force" in CliRunner(env=plain).invoke(cli_app, ["models", "approve", "--help"]).output


def test_pipeline_entrypoints_exist() -> None:
    for name in ("run_commit", "run_features", "run_training", "run_fit_thresholds", "run_control_cases",
                 "run_approve", "run_promote", "run_rollback", "run_monitor", "run_bootstrap", "run_simulate",
                 "run_put_decision_config", "upload_create", "upload_put", "upload_commit", "current_dataset_id"):
        assert inspect.isfunction(getattr(pipeline, name))
    for gone in ("run_generate", "demo_bootstrap"):
        assert not hasattr(pipeline, gone)
    assert hasattr(pipeline.DecisionEngine, "from_registry") and hasattr(pipeline.DecisionEngine, "load")
