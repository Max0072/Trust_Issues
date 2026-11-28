"""Источник Bank of Cyprus (песочница PSD2): выгрузка счетов и выписок в датасет.

* ``POST /v1/serving/sources/boc/datasets`` (ключ данных) — счета и выписки → новая загрузка истории
  контура работы (SERVING: справочник для решений, в обучение не идёт; источники пишут только в
  контур работы). Commit — ``POST /v1/serving/datasets/{upload_id}/commit``. В загрузке все
  сущности: accounts и transactions из песочницы, клиент подписки в customers, остальные пустые.

Ядро только решает и платежи не исполняет: живой платёж в песочнице BoC (initiate, согласие
клиента, execute) проводит приложение банка после того, как guard пропустил платёж
(``apps/demo-bank``, адаптер ``ti.sources.boc``).

Без ``BOC_CLIENT_ID`` / ``BOC_CLIENT_SECRET`` / ``BOC_SUBSCRIPTION_ID`` маршрут отвечает 503.
В ответы и журнал процесса не попадают секреты, токены и IBAN.
Подставной транспорт для тестов — ``app.state.boc_transport``.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from ti.api import pipeline
from ti.api.deps import ApiError, DataSvc
from ti.api.service import Service
from ti.contracts import (
    Channel,
    CustomerType,
    DatasetPurpose,
    EmploymentStatus,
    IncomeBand,
    KycRiskRating,
    ProtectionMode,
    paths,
)
from ti.sources import boc

log = logging.getLogger("ti.api.sources.boc")

router = APIRouter(tags=["serving-sources-boc"])

ENV_SUBSCRIPTION_ID = "BOC_SUBSCRIPTION_ID"
ENV_REDIRECT_URI = "BOC_REDIRECT_URI"


# ---------------------------------------------------------------------------
# Настройки и клиент
# ---------------------------------------------------------------------------


def missing_env(env: Mapping[str, str], *, payments: bool = False) -> list[str]:
    """Каких переменных не хватает. ``payments=True`` добавляет ``BOC_REDIRECT_URI`` — нужен только
    тому, кто исполняет платежи (приложению банка), не ядру."""
    need = ["BOC_CLIENT_ID", "BOC_CLIENT_SECRET", ENV_SUBSCRIPTION_ID]
    if payments:
        need.append(ENV_REDIRECT_URI)
    return [n for n in need if not (env.get(n) or "").strip()]


def subscription_id(env: Mapping[str, str] | None = None) -> str:
    e = os.environ if env is None else env
    sub = (e.get(ENV_SUBSCRIPTION_ID) or "").strip()
    if not sub:
        raise boc.BocConfigError(f"не задана переменная окружения: {ENV_SUBSCRIPTION_ID}")
    return sub


@dataclass
class _BocState:
    lock: threading.Lock
    client: boc.BocClient | None = None
    client_key: tuple[str, ...] = ()


_STATE_LOCK = threading.Lock()


def _state(request: Request) -> _BocState:
    st = getattr(request.app.state, "boc", None)
    if st is None:
        with _STATE_LOCK:
            st = getattr(request.app.state, "boc", None)
            if st is None:
                st = _BocState(lock=threading.Lock())
                request.app.state.boc = st
    return st


def _transport(request: Request) -> boc.Transport | None:
    return getattr(request.app.state, "boc_transport", None)


def _client(request: Request) -> tuple[boc.BocClient, str]:
    """Клиент BoC процесса (токен приложения кешируется) и id подписки; без настроек — 503."""
    env = os.environ
    missing = missing_env(env)
    if missing:
        raise ApiError(503, "source_not_configured",
                       f"BoC не настроен: задайте переменные окружения {', '.join(missing)}")
    settings = boc.BocSettings.from_env(env)
    key = (settings.client_id, settings.base_url, str(id(_transport(request))))
    st = _state(request)
    with st.lock:
        if st.client is None or st.client_key != key:
            st.client = boc.BocClient(settings, _transport(request))
            st.client_key = key
        return st.client, subscription_id(env)


# ---------------------------------------------------------------------------
# Маршруты
# ---------------------------------------------------------------------------


class BocCustomerBody(BaseModel):
    """Профиль клиента для ``customers`` (в песочнице профиля нет); не заданное — по умолчанию."""

    model_config = ConfigDict(extra="forbid")

    customer_type: CustomerType = CustomerType.RETAIL
    age: int = Field(default=40, ge=0, le=130)
    residency_country: str = Field(default="CY", min_length=2, max_length=2)
    kyc_risk_rating: KycRiskRating = KycRiskRating.LOW
    employment_status: EmploymentStatus = EmploymentStatus.EMPLOYED
    income_band_monthly_eur: IncomeBand = IncomeBand.B_2500_5000
    primary_channel: Channel = Channel.WEB
    protection_mode: ProtectionMode = ProtectionMode.STANDARD
    display_name: str | None = None

    def profile(self) -> boc.CustomerProfile:
        return boc.CustomerProfile(**{k: (v.value if hasattr(v, "value") else v) for k, v in self.model_dump().items()})


class BocDatasetBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: date | None = None
    end: date | None = None
    max_count: int | None = Field(default=1000, ge=1, le=10_000)
    customer_id: str | None = Field(default=None, min_length=1)
    """Клиент счетов без сопоставления; пусто — ``boc_<хеш подписки>``."""
    customer_ids: dict[str, str] = Field(default_factory=dict)
    """``account_id`` BoC → ``customer_id`` банка (в песочнице его нет)."""
    customer: BocCustomerBody = Field(default_factory=BocCustomerBody)


@router.post("/v1/serving/sources/boc/datasets", status_code=201)
def boc_dataset(request: Request, svc: DataSvc, body: BocDatasetBody | None = None) -> dict[str, Any]:
    """Счета и выписки песочницы → файлы новой загрузки контура работы (SERVING). Commit — отдельно."""
    b = body or BocDatasetBody()
    client, sub = _client(request)
    tables = boc.fetch_upload(client, sub, start=b.start, end=b.end, max_count=b.max_count,
                              customer_ids=b.customer_ids or None, default_customer_id=b.customer_id,
                              profile=b.customer.profile())
    out = put_tables(svc, tables.all(), writer=lambda d: boc.write_upload(tables, d))
    out["skipped"] = dict(tables.skipped)  # проводки без обязательных полей: причина → число
    return out


def put_tables(svc: Service, tables: Mapping[str, Any], *, writer) -> dict[str, Any]:
    """Записать файлы во временный каталог и положить их в новую загрузку контура работы (SERVING);
    ответ — id, назначение и число строк."""
    s = svc.settings
    root = paths.uploads_root(s.data_root)
    root.mkdir(parents=True, exist_ok=True)
    upload_id = pipeline.upload_create(s, DatasetPurpose.SERVING)
    with tempfile.TemporaryDirectory(prefix=".source_", dir=root) as tmp:
        written: Mapping[str, Path] = writer(Path(tmp))
        for entity, path in written.items():
            pipeline.upload_put(upload_id, entity, path, s, fmt="parquet")
    return {
        "upload_id": upload_id,
        "status": "OPEN",
        "purpose": DatasetPurpose.SERVING.value,
        "rows": {k: int(t.num_rows) for k, t in tables.items()},
        "next": f"POST /v1/serving/datasets/{upload_id}/commit",
    }


# ---------------------------------------------------------------------------
# Ошибки адаптера → ответы
# ---------------------------------------------------------------------------


def _boc_status(exc: boc.BocError) -> tuple[int, str]:
    if isinstance(exc, boc.BocConfigError):
        return 503, "source_not_configured"
    if isinstance(exc, boc.BocNetworkError):
        return 504, "source_unavailable"
    return 502, "source_error"


async def _boc_error(_: Request, exc: Exception) -> JSONResponse:
    status, error = _boc_status(exc)  # type: ignore[arg-type]
    # тексты ошибок адаптера уже очищены от секретов, токенов и IBAN
    return JSONResponse({"error": error, "message": str(exc)}, status_code=status)


EXCEPTION_HANDLERS = {boc.BocError: _boc_error}
