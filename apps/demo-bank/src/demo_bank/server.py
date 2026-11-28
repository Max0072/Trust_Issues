"""Demo bank server: serves the static UI and proxies /api/* to guard.

Keys never reach the browser: the proxy picks the guard key by route
(/payments* -> bank key, /cases* and /operator-log -> operator key) and drops
any X-API-Key the browser sent. With DEMO_FAKE=1 a built-in fake guard answers
instead (see demo_bank.fake).
"""

from __future__ import annotations

import json
import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from demo_bank.fake import FakeGuard

log = logging.getLogger("demo_bank")

STATIC = Path(__file__).parent / "static"

PERSONAS: list[dict[str, str]] = [
    {"key": "maria", "name": "Maria", "note": "78, retired", "customer_id": "cust_maria",
     "account_id": "acc_maria_cur", "device_id": "dev_maria_phone", "balance": "52,340.18"},
    {"key": "andreas", "name": "Andreas", "note": "41, runs a small business", "customer_id": "cust_andreas",
     "account_id": "acc_andreas_biz", "device_id": "dev_andreas_phone", "balance": "18,905.40"},
    {"key": "student", "name": "Alex", "note": "20, student", "customer_id": "cust_student_mule",
     "account_id": "acc_student_mule", "device_id": "dev_student_phone", "balance": "1,212.07"},
]

# Route -> which key. Anything else under /api is not forwarded.
_BANK = re.compile(r"^payments(/[A-Za-z0-9_.:-]{1,128}(/(answers|confirm|cancel|review-request))?)?$")
_OPERATOR = re.compile(r"^(cases(/[A-Za-z0-9_.:-]{1,128}(/(assign|resolve))?)?|operator-log)$")
_FORWARD_HEADERS = ("content-type", "accept", "x-operator")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


@dataclass
class Settings:
    guard_url: str = "http://localhost:8080"
    bank_key: str | None = None
    operator_key: str | None = None
    fake: bool = False
    timeout_s: float = 10.0
    fake_cooling_off_s: int = 90

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            guard_url=os.environ.get("DEMO_GUARD_URL", "http://localhost:8080").rstrip("/"),
            bank_key=os.environ.get("DEMO_GUARD_BANK_KEY") or None,
            operator_key=os.environ.get("DEMO_GUARD_OPERATOR_KEY") or None,
            fake=os.environ.get("DEMO_FAKE", "") in ("1", "true", "yes"),
            timeout_s=float(os.environ.get("DEMO_GUARD_TIMEOUT_S", "10")),
            fake_cooling_off_s=int(os.environ.get("DEMO_FAKE_COOLING_OFF_S", "90")),
        )


def route_key(path: str, settings: Settings) -> tuple[str, str | None] | None:
    """('bank'|'operator'|'public', key) for a guard path, or None if not allowed."""
    if path == "healthz":
        return "public", None
    if _BANK.match(path):
        return "bank", settings.bank_key
    if _OPERATOR.match(path):
        return "operator", settings.operator_key
    return None


def _mask_iban(iban: str) -> str:
    s = re.sub(r"\s+", "", iban or "").upper()
    return f"{s[:4]} •••• {s[-4:]}" if len(s) > 8 else "••••"


def create_app(settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    fake = FakeGuard(cooling_off_s=settings.fake_cooling_off_s) if settings.fake else None
    client = None if fake else httpx.AsyncClient(base_url=settings.guard_url, timeout=settings.timeout_s,
                                                 transport=transport)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if client is not None:
            await client.aclose()

    app = FastAPI(title="Trust Issues demo bank", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    # Bank-side memory of what the client typed (the bank app knows its own payments).
    # Only a masked IBAN is kept. Used for the operator card; lost on restart.
    sent: dict[str, dict[str, Any]] = {}
    app.state.fake = fake
    app.state.sent = sent

    @app.get("/demo/config")
    def config() -> dict[str, Any]:
        return {"fake": fake is not None, "personas": PERSONAS}

    @app.get("/demo/payments/{payment_id}")
    def bank_side(payment_id: str) -> Response:
        info = sent.get(payment_id)
        if info is None:
            return JSONResponse(status_code=404, content={"error": "not_found", "message": "unknown payment"})
        return JSONResponse(info)

    def remember(body: bytes) -> None:
        try:
            data = json.loads(body)
            pid = str(data.get("payment_id", ""))
            if not _ID.match(pid):
                return
            persona = next((p["name"] for p in PERSONAS if p["customer_id"] == data.get("customer_id")), None)
            sent[pid] = {
                "payment_id": pid, "customer_id": data.get("customer_id"), "customer_name": persona,
                "amount": data.get("amount"), "currency": data.get("currency"),
                "creditor_name": data.get("creditor_name"), "creditor_iban_masked": _mask_iban(data.get("creditor_iban", "")),
                "remittance_info": data.get("remittance_info"), "payment_type": data.get("payment_type"),
                "requested_at": data.get("requested_at"),
            }
            if len(sent) > 1000:
                sent.pop(next(iter(sent)))
        except Exception:  # noqa: BLE001 — memory is best-effort, never blocks the payment
            pass

    @app.api_route("/api/{path:path}", methods=["GET", "POST"])
    async def proxy(path: str, request: Request) -> Response:
        rk = route_key(path, settings)
        if rk is None:
            return JSONResponse(status_code=404, content={"error": "not_found", "message": "no such route"})
        scope, key = rk
        body = await request.body()
        if request.method == "POST" and path == "payments":
            remember(body)
        if fake is not None:
            status, content = fake.handle(request.method, path, dict(request.query_params), body,
                                          operator=request.headers.get("x-operator"),
                                          scenario=request.headers.get("x-demo-scenario"))
            return JSONResponse(status_code=status, content=content)
        assert client is not None
        headers = {h: request.headers[h] for h in _FORWARD_HEADERS if h in request.headers}
        if key:
            headers["x-api-key"] = key
        try:
            r = await client.request(request.method, "/" + path, params=request.query_params, content=body or None,
                                     headers=headers)
        except httpx.HTTPError as e:
            log.warning("guard unavailable on %s %s: %s", request.method, path, type(e).__name__)
            return JSONResponse(status_code=502, content={"error": "guard_unavailable", "message": "guard did not answer"})
        out_headers = {"content-type": r.headers.get("content-type", "application/json")}
        return Response(content=r.content, status_code=r.status_code, headers=out_headers)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    s = Settings.from_env()
    if not s.fake and not (s.bank_key and s.operator_key):
        log.warning("DEMO_GUARD_BANK_KEY / DEMO_GUARD_OPERATOR_KEY not set: guard must run without auth")
    uvicorn.run(create_app(s), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="info")

