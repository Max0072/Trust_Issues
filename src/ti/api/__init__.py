"""HTTP API: the FastAPI application that assembles the modules into one process.

The BUILD.md routes ("HTTP API") live in ti.api.app on top of the ti.api.pipeline functions (the
same chains the CLI uses). Process state (keys, decision engine, background training) lives in
ti.api.service. Run: ``uvicorn ti.api:app``; settings and keys are read from the environment
at startup.
"""

from __future__ import annotations

from ti.api.app import create_app

app = create_app()

__all__ = ["app", "create_app"]
