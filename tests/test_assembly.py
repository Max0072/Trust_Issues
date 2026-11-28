"""Слой сборки импортируется и /healthz отвечает (цепочки модулей проверяет фаза 3)."""

from __future__ import annotations

import inspect

from fastapi.testclient import TestClient
from typer.testing import CliRunner

import ti.api.pipeline as pipeline
from ti.api import app
from ti.cli import app as cli_app


def test_healthz() -> None:
    r = TestClient(app).get("/healthz")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_cli_commands_registered() -> None:
    out = CliRunner().invoke(cli_app, ["--help"]).output
    for cmd in ("generate", "datasets", "features", "train", "models", "thresholds", "decide", "monitor", "demo",
                "serve", "contracts"):
        assert cmd in out


def test_pipeline_entrypoints_exist() -> None:
    for name in ("run_generate", "run_commit", "run_features", "run_training", "run_fit_thresholds",
                 "run_control_cases", "run_approve", "run_promote", "run_rollback", "run_monitor", "demo_bootstrap"):
        assert inspect.isfunction(getattr(pipeline, name))
    assert hasattr(pipeline.DecisionEngine, "from_registry")
