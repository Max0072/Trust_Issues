"""Линтер имён HTTP-маршрутов guard: всё под /v1/ (кроме /healthz), строчные слова через дефис,
первый сегмент после /v1 — из утверждённого списка."""

from __future__ import annotations

import re

from fastapi.routing import APIRoute

from guard.api import create_app

TOP_LEVEL = {"payments", "cases", "operator-log"}
SEGMENT = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
PARAM = re.compile(r"^\{[a-z_][a-z0-9_]*(:[a-z]+)?\}$")


def test_guard_routes_follow_naming_rules() -> None:
    routes = [r for r in create_app().routes if isinstance(r, APIRoute)]  # без lifespan: окружение не читается
    assert routes
    bad: list[str] = []
    for r in routes:
        if r.path == "/healthz":
            continue
        if not r.path.startswith("/v1/"):
            bad.append(f"{r.path}: not under /v1/")
            continue
        segs = r.path[len("/v1/"):].split("/")
        if segs[0] not in TOP_LEVEL:
            bad.append(f"{r.path}: first segment {segs[0]!r} is not in the approved list")
        for s in segs:
            if not (PARAM.match(s) or SEGMENT.match(s)):
                bad.append(f"{r.path}: segment {s!r} (lowercase words separated by hyphens)")
    assert not bad, "\n".join(bad)
