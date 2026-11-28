"""Demo bank server: serves the static UI, proxies guard for two screens, executes passed payments.

Two proxies, one per screen, each forwarding only its own guard routes:

* client screen — ``/api/bank/<guard path>``: guard's bank routes (``/v1/payments*``), bank key;
* operator screen — ``/api/operator/<guard path>``: guard's operator routes (``/v1/cases*``,
  ``/v1/operator-log``, ``GET /v1/payments/unscreened`` — payments that passed without screening while
  the core was down), operator key. ``POST /v1/cases`` (creating arbitrary alerts) is not
  forwarded. ``X-Operator`` is not taken from the browser: it is ``DEMO_OPERATOR_NAME``.

Keys never reach the browser; any ``X-API-Key`` the browser sent is dropped. With DEMO_FAKE=1 a
built-in fake guard answers instead (see demo_bank.fake).

The bank part (demo_bank.bank): when a guard answer says the payment passes, the server executes it
in the Bank of Cyprus sandbox (or simulates execution when BOC_* is not set) and adds ``execution``
to the answer. ``GET /bank/boc/callback`` is where the bank returns the client after consent;
``GET /bank/payments/{id}/execution`` is the execution status for the client screen.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Query, Request, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from demo_bank.bank import BankExecutor, boc_env_from
from demo_bank.fake import FakeGuard

log = logging.getLogger("demo_bank")

STATIC = Path(__file__).parent / "static"

# Demo customers: customer, account and device ids, names, ages, balances and IBAN last 4 as in the separate demo
# dataset (datalab/data/upload/demo-personas, loaded into the core as SERVING history), so the core sees their history
# (a device it has never seen is a "new device"). The client screen shows only name, account_name, iban_last4 and
# balance; the ids go into the request to guard. "note" describes the persona on the presenter's demo controls.
PERSONAS: list[dict[str, str]] = [
    {"key": "maria", "name": "Maria", "full_name": "Maria Georgiou", "note": "78, retired",
     "customer_id": "demo_maria", "account_id": "demo_acc_maria_cur", "device_id": "demo_dev_maria",
     "balance": "53,946.08", "account_name": "Current account", "iban_last4": "0003"},
    {"key": "andreas", "name": "Andreas", "full_name": "Andreas Constantinou", "note": "41, runs a small business",
     "customer_id": "demo_andreas", "account_id": "demo_acc_andreas_biz", "device_id": "demo_dev_andreas",
     "balance": "55,763.59", "account_name": "Business account", "iban_last4": "0002"},
    {"key": "alex", "name": "Alex", "full_name": "Alex Ioannou", "note": "20, student",
     "customer_id": "demo_alex", "account_id": "demo_acc_alex", "device_id": "demo_dev_alex",
     "balance": "1,200.10", "account_name": "Current account", "iban_last4": "0005"},
]

# Screen -> which guard routes. Anything else is not forwarded.
_BANK = re.compile(r"^v1/payments(/[A-Za-z0-9_.:-]{1,128}(/(answers|confirm|cancel|review-request))?)?$")
_OPERATOR = re.compile(r"^v1/(cases(/[A-Za-z0-9_.:-]{1,128}(/(assign|resolve))?)?|operator-log)$")
_OPERATOR_PAYMENTS = "v1/payments/unscreened"
"""Operator read route under /v1/payments: not a bank route (it is no payment id)."""
_PAYMENT_ID = re.compile(r"^v1/payments/([A-Za-z0-9_.:-]{1,128})(/|$)")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_FORWARD_HEADERS = ("content-type", "accept")
SCREENS = ("bank", "operator")


@dataclass
class Settings:
    guard_url: str = "http://localhost:8080"
    bank_key: str | None = None
    operator_key: str | None = None
    fake: bool = False
    timeout_s: float = 10.0
    fake_cooling_off_s: int = 90
    fake_mode: str = "LIVE"
    operator_name: str = "demo.operator"
    """Sent to guard as ``X-Operator`` for every operator action (the browser cannot pick it)."""
    boc_env: dict[str, str] = field(default_factory=dict)
    """BOC_* for executing passed payments in the sandbox; empty → execution is simulated."""

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            guard_url=os.environ.get("DEMO_GUARD_URL", "http://localhost:8080").rstrip("/"),
            bank_key=os.environ.get("DEMO_GUARD_BANK_KEY") or None,
            operator_key=os.environ.get("DEMO_GUARD_OPERATOR_KEY") or None,
            fake=os.environ.get("DEMO_FAKE", "") in ("1", "true", "yes"),
            timeout_s=float(os.environ.get("DEMO_GUARD_TIMEOUT_S", "10")),
            fake_cooling_off_s=int(os.environ.get("DEMO_FAKE_COOLING_OFF_S", "90")),
            fake_mode=(os.environ.get("DEMO_FAKE_MODE", "") or "LIVE").upper(),
            operator_name=(os.environ.get("DEMO_OPERATOR_NAME", "") or "demo.operator").strip()[:100],
            boc_env=boc_env_from(),
        )


def route_key(screen: str, method: str, path: str, settings: Settings) -> str | None:
    """Guard key for this screen's route, '' for a route without a key, None if not allowed."""
    if path == "healthz":
        return ""
    if screen == "bank" and _BANK.match(path) and path != _OPERATOR_PAYMENTS:
        return settings.bank_key or ""
    if screen == "operator" and path == _OPERATOR_PAYMENTS:
        return (settings.operator_key or "") if method == "GET" else None
    if screen == "operator" and _OPERATOR.match(path):
        if method == "POST" and path == "v1/cases":
            return None  # creating arbitrary alerts is not for a demo screen
        return settings.operator_key or ""
    return None


def _json(content: bytes) -> Any:
    try:
        return json.loads(content) if content else None
    except ValueError:
        return None


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:32rem;margin:4rem auto;padding:0 1rem;color:#222}}
h1{{font-size:1.5rem}} .ok{{color:#176b2c}} .fail{{color:#a12020}} p{{line-height:1.5}}</style></head>
<body><h1 class="{cls}">{title}</h1><p>{text}</p>
<p><a href="/#client">Back to the bank app</a> — or close this tab.</p></body></html>"""


def _page(ok: bool, text: str, status: int = 200) -> HTMLResponse:
    title = "Payment executed" if ok else "Payment not executed"
    return HTMLResponse(
        _PAGE.format(title=title, cls="ok" if ok else "fail", text=html.escape(text)),
        status_code=status,
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )


def create_app(settings: Settings | None = None, transport: httpx.AsyncBaseTransport | None = None,
               boc_transport: Any = None) -> FastAPI:
    settings = settings or Settings.from_env()
    fake = FakeGuard(cooling_off_s=settings.fake_cooling_off_s, mode=settings.fake_mode) if settings.fake else None
    client = None if fake else httpx.AsyncClient(base_url=settings.guard_url, timeout=settings.timeout_s,
                                                 transport=transport)
    bank = BankExecutor(settings.boc_env, boc_transport)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if client is not None:
            await client.aclose()

    app = FastAPI(title="Trust Issues demo bank", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.fake = fake
    app.state.bank = bank

    @app.get("/demo/config")
    def config() -> dict[str, Any]:
        return {"fake": fake is not None, "personas": PERSONAS, "operator": settings.operator_name,
                "bank_sandbox": bank.configured}

    async def _guard(screen: str, method: str, path: str, request: Request, body: bytes) -> tuple[int, bytes, str]:
        if fake is not None:
            status, content = fake.handle(method, path, dict(request.query_params), body,
                                          operator=settings.operator_name if screen == "operator" else None,
                                          scenario=request.headers.get("x-demo-scenario"))
            return status, json.dumps(content).encode(), "application/json"
        assert client is not None
        headers = {h: request.headers[h] for h in _FORWARD_HEADERS if h in request.headers}
        key = route_key(screen, method, path, settings)
        if key:
            headers["x-api-key"] = key
        if screen == "operator":
            headers["x-operator"] = settings.operator_name
        r = await client.request(method, "/" + path, params=request.query_params, content=body or None,
                                 headers=headers)
        return r.status_code, r.content, r.headers.get("content-type", "application/json")

    async def _execute_if_passes(data: Any) -> Any:
        """Guard says ``passes`` → start execution once; add ``execution`` to the payment view."""
        view = data.get("payment") if isinstance(data, dict) and isinstance(data.get("payment"), dict) else data
        if not isinstance(view, dict) or not isinstance(view.get("payment_id"), str):
            return data
        pid = view["payment_id"]
        if view.get("passes") is True:
            execution = await asyncio.to_thread(bank.on_passes, pid)
        else:
            execution = bank.get(pid)
        if execution is not None:
            view["execution"] = execution
        return data

    async def proxy(screen: str, path: str, request: Request) -> Response:
        if route_key(screen, request.method, path, settings) is None:
            return JSONResponse(status_code=404, content={"error": "not_found", "message": "no such route"})
        body = await request.body()
        try:
            status, content, ctype = await _guard(screen, request.method, path, request, body)
        except httpx.HTTPError as e:
            log.warning("guard unavailable on %s %s: %s", request.method, path, type(e).__name__)
            return JSONResponse(status_code=502, content={"error": "guard_unavailable", "message": "guard did not answer"})
        if screen == "bank" and status == 200 and path.startswith("v1/payments"):
            if request.method == "POST" and path == "v1/payments":
                bank.remember(_json(body), request.client.host if request.client else "")
            data = _json(content)
            if data is not None:
                data = await _execute_if_passes(data)
                return JSONResponse(status_code=status, content=data)
        return Response(content=content, status_code=status, headers={"content-type": ctype})

    @app.get("/api/healthz")
    async def health(request: Request) -> Response:
        return await proxy("bank", "healthz", request)

    @app.api_route("/api/{screen}/{path:path}", methods=["GET", "POST"])
    async def screen_proxy(screen: str, path: str, request: Request) -> Response:
        if screen not in SCREENS:
            return JSONResponse(status_code=404, content={"error": "not_found", "message": "no such route"})
        return await proxy(screen, path, request)

    # --- the bank's own routes ------------------------------------------------
    @app.get("/bank/payments/{payment_id}/execution")
    def execution(payment_id: str) -> JSONResponse:
        ex = bank.get(payment_id) if _ID.match(payment_id) else None
        if ex is None:
            return JSONResponse(status_code=404, content={"error": "not_found", "message": "no execution"})
        return JSONResponse(content=ex, headers={"cache-control": "no-store"})

    @app.get("/bank/boc/callback", response_class=HTMLResponse)
    async def boc_callback(
        state: str | None = Query(None, max_length=200),
        code: str | None = Query(None, max_length=4000),
        error: str | None = Query(None, max_length=200),
    ) -> HTMLResponse:
        """Return from the bank's consent page. Protection: one-time ``state`` with a short TTL."""
        status, ex, text = await asyncio.to_thread(bank.callback, state, code, error)
        return _page(bool(ex and ex["status"] == "EXECUTED"), text, status)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"cache-control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    return app


def main() -> None:
    import uvicorn

    from demo_bank.bank import CALLBACK_PATH, missing_env

    logging.basicConfig(level=logging.INFO)
    s = Settings.from_env()
    if not s.fake and not (s.bank_key and s.operator_key):
        log.warning("DEMO_GUARD_BANK_KEY / DEMO_GUARD_OPERATOR_KEY not set: guard must run without auth")
    missing = missing_env(s.boc_env)
    if missing:
        log.info("BoC sandbox not configured (%s): payment execution is simulated", ", ".join(missing))
    elif not s.boc_env["BOC_REDIRECT_URI"].rstrip("/").endswith(CALLBACK_PATH):
        log.warning("BOC_REDIRECT_URI must end with %s (this service's callback): consent returns will not arrive",
                    CALLBACK_PATH)
    uvicorn.run(create_app(s), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), log_level="info")
