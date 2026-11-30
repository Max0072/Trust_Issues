"""Source "bank database": initialising customer history (serving track) from the bank database.

The bank owns the customer data; the service pulls its export (``ti.sources.bank``) and keeps
a derived working copy — a SERVING dataset version. First initialisation from the bank database, then serving.

* ``POST /v1/serving/sources/bank/datasets`` (data key) — pull the bank export → a new SERVING
  upload → commit (synchronous). If the content fingerprint matches the already loaded SERVING version
  of this source → ``UNCHANGED``, no new version (the files are not even downloaded). Data rejected
  by validation → 422 with the report, as for commit.
* ``GET /v1/serving/sources/bank`` (read key) — whether the source is configured and the result of the last initialisation.

At core startup: if the source is configured (``TI_BANK_URL``, ``TI_BANK_KEY``) and there are no SERVING versions → initialisation
runs by itself, in the background. While it runs, ``/readyz`` responds 503 ("customer history not loaded yet"); ``/v1/status``
and ``/healthz`` show its progress. Bank unavailable → the core keeps working, the FAILED result is visible here;
retry with this POST or ``ti sources bank init``.

Fake transport for tests: ``app.state.bank_transport``.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

from ti import datasets
from ti.api import commits, pipeline
from ti.api.deps import ApiError, DataSvc, ReadSvc
from ti.api.pipeline import Settings
from ti.contracts import ENTITY_SPECS, DatasetPurpose, ValidationReport, paths
from ti.sources import bank

log = logging.getLogger("ti.api.sources.bank")

router = APIRouter(tags=["serving-sources-bank"])

SOURCE_PREFIX = pipeline.BANK_SOURCE_PREFIX
"""``source`` of a SERVING version from the bank database: ``bank:<content fingerprint>``. A new version from the bank replaces
the previous one in customer history (``pipeline.serving_bases``); versions from other sources (BoC) remain."""
NOT_LOADED = "customer history not loaded yet: initialising from the bank database"

# initialisation results
RUNNING, COMMITTED, UNCHANGED, FAILED = "RUNNING", "COMMITTED", "UNCHANGED", "FAILED"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def source_of(fp: str) -> str:
    return SOURCE_PREFIX + fp


def loaded_version(s: Settings, fp: str) -> str | None:
    """The current version from the bank database (the latest ``bank:``), if it has this content fingerprint. An earlier
    version with the same fingerprint has already been replaced by another export, so it must be loaded again."""
    loaded = _bank_versions(s)
    return loaded[-1].dataset_id if loaded and loaded[-1].source == source_of(fp) else None


def _bank_versions(s: Settings) -> list:
    return [m for m in datasets.base_datasets(paths.datasets_root(s.data_root), [DatasetPurpose.SERVING])
            if (m.source or "").startswith(SOURCE_PREFIX)]


Commit = Callable[[str, str], ValidationReport]
"""(upload_id, source) → commit report; validation rejection → DatasetRejected."""


def init_from_bank(s: Settings, client: bank.BankClient, commit: Commit | None = None) -> dict[str, Any]:
    """Pull the bank database → SERVING upload → commit. Shared by the API, service startup and the CLI."""
    m = client.manifest()
    existing = loaded_version(s, m.fingerprint)
    if existing is not None:
        log.info("bank database unchanged (fingerprint %s…): version %s", m.fingerprint[:12], existing)
        return {"status": UNCHANGED, "dataset_id": existing, "fingerprint": m.fingerprint, "rows": m.rows}
    commit = commit or (lambda up, src: pipeline.upload_commit(up, s, source=src))
    root = paths.uploads_root(s.data_root)
    root.mkdir(parents=True, exist_ok=True)
    upload_id = pipeline.upload_create(s, DatasetPurpose.SERVING)
    with tempfile.TemporaryDirectory(prefix=".bank_", dir=root) as tmp:
        files, skipped = bank.download(client, m, Path(tmp),
                                       accept=lambda e: e in ENTITY_SPECS or e == "control_cases")
        if "customers" not in files:
            raise bank.BankResponseError("bank export has no customers.parquet")
        for entity, path in files.items():
            pipeline.upload_put(upload_id, entity, path, s, fmt=None if entity == "control_cases" else "parquet")
    report = commit(upload_id, source_of(m.fingerprint))
    log.info("customer history loaded from the bank database: %s (upload %s)", report.dataset_id, upload_id)
    return {"status": COMMITTED, "dataset_id": report.dataset_id, "upload_id": upload_id,
            "fingerprint": m.fingerprint, "rows": {e: r.rows for e, r in report.entities.items()},
            "skipped_files": skipped}


# ---------------------------------------------------------------------------
# Source state within the process
# ---------------------------------------------------------------------------


@dataclass
class BankInit:
    lock: threading.Lock = field(default_factory=threading.Lock)
    status: str | None = None
    trigger: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self.status == RUNNING

    def view(self) -> dict[str, Any]:
        r = self.result or {}
        return {"status": self.status, "trigger": self.trigger, "started_at": _iso(self.started_at),
                "finished_at": _iso(self.finished_at), "dataset_id": r.get("dataset_id"),
                "fingerprint": r.get("fingerprint"), "rows": r.get("rows"), "error": self.error}


def _iso(t: datetime | None) -> str | None:
    return t.isoformat().replace("+00:00", "Z") if t else None


_STATE_LOCK = threading.Lock()


def state(app: FastAPI) -> BankInit:
    st = getattr(app.state, "bank_init", None)
    if st is None:
        with _STATE_LOCK:
            st = getattr(app.state, "bank_init", None)
            if st is None:
                st = BankInit()
                app.state.bank_init = st
    return st


def _settings() -> bank.BankSettings:
    cfg = bank.BankSettings.from_env()
    if cfg is None:
        raise bank.BankConfigError(f"bank database not configured: set {bank.ENV_URL} and {bank.ENV_KEY}")
    return cfg


def _run(app: FastAPI, svc: Any, trigger: str) -> dict[str, Any]:
    """One initialisation (the caller has already set RUNNING and holds the right to run)."""
    st = state(app)
    try:
        client = bank.BankClient(_settings(), getattr(app.state, "bank_transport", None))
        res = init_from_bank(svc.settings, client, commit=lambda up, src: commits.commit(
            up, svc.settings, source=src, wait=True, on_committed=svc.after_commit))  # type: ignore[return-value]
    except Exception as exc:
        st.status, st.finished_at = FAILED, _now()
        st.error = _error_text(exc)
        log.warning("initialisation from the bank database (%s) failed: %s", trigger, st.error)
        raise
    st.status, st.finished_at, st.result, st.error = res["status"], _now(), res, None
    return res


def _begin(st: BankInit, trigger: str) -> None:
    with st.lock:
        if st.running:
            raise ApiError(409, "bank_init_busy", "initialisation from the bank database already running")
        st.status, st.trigger, st.started_at, st.finished_at, st.error = RUNNING, trigger, _now(), None, None


def _error_text(exc: Exception) -> str:
    if isinstance(exc, (bank.BankError, ApiError)):
        return str(exc)
    if isinstance(exc, datasets.DatasetRejected):
        return "bank data rejected by commit checks"
    return f"{type(exc).__name__}"


STARTUP_ATTEMPTS = 6
STARTUP_RETRY_DELAY_S = 15.0


def on_startup(app: FastAPI, svc: Any) -> None:
    """Source configured and customer history empty → initialisation in the background (startup does not wait for the bank)."""
    try:
        cfg = bank.BankSettings.from_env()
    except bank.BankConfigError as exc:
        log.warning("bank database: %s", exc)
        return
    if cfg is None:
        return
    if pipeline.serving_dataset_ids(svc.settings):
        log.info("bank database configured and customer history already present: no initialisation needed at startup")
        return
    st = state(app)
    _begin(st, "startup")

    def work() -> None:
        # The bank may come up later than the core (shared deployment, cold start): network and HTTP errors are retried,
        # everything else (rejected data, configuration) is not. _run records the result of each attempt.
        for attempt in range(1, STARTUP_ATTEMPTS + 1):
            try:
                _run(app, svc, "startup")
                return
            except (bank.BankNetworkError, bank.BankHTTPError):
                if attempt == STARTUP_ATTEMPTS:
                    return
                time.sleep(STARTUP_RETRY_DELAY_S)
                with st.lock:
                    st.status, st.finished_at = RUNNING, None
            except Exception:  # noqa: BLE001 — the result is already recorded; the core keeps working
                return

    st.thread = threading.Thread(target=work, name="bank-init", daemon=True)
    st.thread.start()


STARTUP = on_startup


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@router.post("/v1/serving/sources/bank/datasets", status_code=201)
def bank_dataset(request: Request, svc: DataSvc) -> JSONResponse:
    """Pull the bank database → SERVING version of customer history (synchronous). ``UNCHANGED`` (200): the same export
    is already loaded, no new version; ``COMMITTED`` (201): a new version."""
    st = state(request.app)
    _begin(st, "api")
    res = _run(request.app, svc, "api")
    return JSONResponse(status_code=201 if res["status"] == COMMITTED else 200, content=res)


@router.get("/v1/serving/sources/bank")
def bank_source(request: Request, svc: ReadSvc) -> dict[str, Any]:
    """Whether the source is configured, whether customer history is loaded, and the result of the last initialisation in this process."""
    try:
        cfg = bank.BankSettings.from_env()
        configured, problem = cfg is not None, None
    except bank.BankConfigError as exc:
        configured, problem = False, str(exc)
    loaded = _bank_versions(svc.settings)
    return {"configured": configured, "problem": problem,
            "history_loaded": bool(pipeline.serving_dataset_ids(svc.settings)),
            "last_version": None if not loaded else {"dataset_id": loaded[-1].dataset_id,
                                                     "created_at": _iso(loaded[-1].created_at),
                                                     "fingerprint": loaded[-1].source[len(SOURCE_PREFIX):]},
            "init": state(request.app).view()}


def _bank_status(exc: bank.BankError) -> tuple[int, str]:
    if isinstance(exc, bank.BankConfigError):
        return 503, "source_not_configured"
    if isinstance(exc, bank.BankNetworkError):
        return 504, "source_unavailable"
    return 502, "source_error"


async def _bank_error(_: Request, exc: Exception) -> JSONResponse:
    status, error = _bank_status(exc)  # type: ignore[arg-type]
    return JSONResponse({"error": error, "message": str(exc)}, status_code=status)


EXCEPTION_HANDLERS = {bank.BankError: _bank_error}
