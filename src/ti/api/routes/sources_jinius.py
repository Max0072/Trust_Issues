"""Источник Jinius (B2B-платежи поставщикам): проверка ремиттанса решением ядра и выгрузка истории.

* ``POST /v1/sources/jinius/remittances/screen`` — файл ремиттанса (JSON) или список строк →
  ``screen(...)`` с функцией решения ядра → построчный результат и итог по файлу
  (``SEND_ALL`` / ``SEND_WITHOUT_STOPPED`` / ``STOP_FILE``). Ничего не отправляет.
* ``POST /v1/sources/jinius/datasets`` — история отправленных платежей → новая загрузка (payees, payments);
  назначение SERVING по умолчанию (история для решений: известные поставщики; меток нет — в обучение
  не идёт), ``purpose`` в теле. Commit проходит вместе с остальными сущностями клиента (customers, accounts…).

Ядро только решает: отправку файла в Jinius по итогу проверки делает приложение банка.

Все — ключ данных. Без ``JINIUS_CLIENT_ID`` / ``JINIUS_CLIENT_SECRET`` маршруты, которым нужен API
Jinius (история, выгрузка), отвечают 503; проверка без истории (``use_history=false``)
работает и без них. В ответах IBAN только замаскированы. Подставной транспорт — ``app.state.jinius_transport``.

У строки B2B-файла нет устройства и сессии клиента, а запрос решения ядра их требует: передаются
служебные значения канала (:data:`BATCH_DEVICE_ID`, сессия ``jinius:<remittanceAdviceId>``), если
вызывающий не прислал свои.
"""

from __future__ import annotations

import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ti.api import pipeline
from ti.api.deps import ApiError, DataSvc
from ti.api.pipeline import dump
from ti.contracts import Channel, DatasetPurpose, Decision, PaymentRequest, SessionInfo, paths
from ti.sources import jinius

log = logging.getLogger("ti.api.sources.jinius")

router = APIRouter(tags=["sources-jinius"])

BATCH_DEVICE_ID = "channel:jinius-batch"
"""Служебный device_id канала B2B-файлов: не устройство клиента. В devices его нет → признаки
устройства пустые (NaN), как у неизвестного устройства."""


# ---------------------------------------------------------------------------
# Общее для API и CLI
# ---------------------------------------------------------------------------


def missing_env(env: Mapping[str, str] | None = None) -> list[str]:
    e = os.environ if env is None else env
    return [n for n in (jinius.ENV_CLIENT_ID, jinius.ENV_CLIENT_SECRET) if not (e.get(n) or "").strip()]


def make_client(transport: jinius.Transport | None = None,
                env: Mapping[str, str] | None = None) -> jinius.JiniusClient:
    missing = missing_env(env)
    if missing:
        raise jinius.JiniusConfigError(f"Jinius не настроен: задайте переменные окружения {', '.join(missing)}")
    return jinius.JiniusClient(jinius.JiniusSettings.from_env(env), transport)


def batch_session(session_id: str, at: datetime) -> SessionInfo:
    """Служебная сессия канала: у файла нет входа клиента. ``login_at`` — момент проверки файла,
    ``payee_added_in_session=False`` (получателей в файле не заводят); прочие поля — неизвестно (None)."""
    return SessionInfo(session_id=session_id, login_at=at, payee_added_in_session=False)


class ScreenOptions(BaseModel):
    """Что нужно запросу решения, но чего нет в файле: клиент банка, его счёт, канал."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    debtor_account_id: str | None = None
    debtor_account_ids: dict[str, str] = Field(default_factory=dict)
    """``debtorDetails.accountNumber`` → ``account_id`` банка."""
    channel: Channel = Channel.WEB
    """Канал, через который банк получил файл (в контракте нет API/BATCH)."""
    device_id: str | None = None
    """Своё значение вместо служебного :data:`BATCH_DEVICE_ID`."""
    session: SessionInfo | None = None
    """Своя сессия (например, сессия сотрудника, загрузившего файл) вместо служебной."""
    use_history: bool = True
    """Проверять по истории отправленных платежей Jinius (нужен API Jinius)."""


def screen_context(opts: ScreenOptions, advice_id: str | None, now: datetime) -> jinius.ScreenContext:
    session = opts.session or batch_session(f"jinius:{advice_id or 'lines'}", now)
    return jinius.ScreenContext(
        customer_id=opts.customer_id,
        device_id=opts.device_id or BATCH_DEVICE_ID,
        session=session,
        debtor_account_id=opts.debtor_account_id,
        debtor_account_ids=dict(opts.debtor_account_ids),
        channel=opts.channel,
        requested_at=now,
    )


def _errors_without_input(exc: ValidationError) -> list[dict[str, Any]]:
    # без "input": в нём открытые IBAN и реквизиты поставщика
    return [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")}
            for e in exc.errors()]


def parse_file(data: Mapping[str, Any] | bytes | str) -> jinius.RemittanceFile:
    """Разобрать файл ремиттанса; ошибка → ValueError без значений полей."""
    try:
        return jinius.parse_remittance(dict(data) if isinstance(data, Mapping) else data)
    except ValidationError as exc:
        raise ValueError("файл ремиттанса не соответствует формату: "
                         + "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                                     for e in _errors_without_input(exc))) from None


def run_screen(
    file_or_lines: jinius.RemittanceFile | list[jinius.RemittanceLine],
    header: jinius.GroupHeader | None,
    opts: ScreenOptions,
    decide: Callable[[PaymentRequest], Decision],
    client: jinius.JiniusClient | None,
) -> jinius.ScreeningResult:
    now = datetime.now(timezone.utc)
    if isinstance(file_or_lines, jinius.RemittanceFile):
        header = header or file_or_lines.header
    history = jinius.SupplierHistory(client.sent_payments()) if (opts.use_history and client) else None
    ctx = screen_context(opts, header.remittance_advice_id if header else None, now)
    return jinius.screen(file_or_lines, decide, context=ctx, history=history, header=header)


def screening_dump(result: jinius.ScreeningResult) -> dict[str, Any]:
    out = dump(result)
    out["summary"] = result.summary
    return out


# ---------------------------------------------------------------------------
# Тела запросов
# ---------------------------------------------------------------------------


class ScreenBody(ScreenOptions):
    file: dict[str, Any] | None = None
    """Файл ремиттанса Jinius целиком (JSON: ``groupHeader`` и список строк)."""
    lines: list[dict[str, Any]] | None = None
    """Или только строки (формат строки файла); шапка — ``header`` (необязательна)."""
    header: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _one_source(self) -> "ScreenBody":
        if (self.file is None) == (self.lines is None):
            raise ValueError("нужен ровно один из file, lines")
        if self.lines is not None and not self.lines:
            raise ValueError("lines: пустой список")
        return self


class JiniusDatasetBody(BaseModel):
    """Чего нет в истории Jinius, но требует контракт загрузки (ExportContext адаптера)."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    debtor_account_id: str = Field(min_length=1)
    account_ids: dict[str, str] = Field(default_factory=dict)
    """``fromAccountId`` Jinius → ``account_id`` банка."""
    own_ibans: list[str] = Field(default_factory=list)
    """Собственные счета клиента (``payees.is_own_account``); в ответ не попадают."""
    channel: Channel = Channel.WEB
    device_id: str | None = None
    session_id: str | None = None
    batch_no: str | None = None
    """Только платежи одного файла (параметр ``batchNo`` Jinius)."""
    purpose: DatasetPurpose = DatasetPurpose.SERVING
    """Назначение загрузки: SERVING (по умолчанию) — история для решений; TRAINING — в обучение."""


def export_context(body: JiniusDatasetBody) -> jinius.ExportContext:
    return jinius.ExportContext(
        customer_id=body.customer_id,
        debtor_account_id=body.debtor_account_id,
        device_id=body.device_id or BATCH_DEVICE_ID,
        session_id=body.session_id or "jinius:history",
        account_ids=dict(body.account_ids),
        own_ibans=frozenset(body.own_ibans),
        channel=body.channel,
    )


# ---------------------------------------------------------------------------
# Маршруты
# ---------------------------------------------------------------------------


def _client(request: Request, *, required: bool) -> jinius.JiniusClient | None:
    missing = missing_env()
    if missing:
        if not required:
            return None
        raise ApiError(503, "source_not_configured",
                       f"Jinius не настроен: задайте переменные окружения {', '.join(missing)}")
    return make_client(getattr(request.app.state, "jinius_transport", None))


def _inputs(body: ScreenBody) -> tuple[jinius.RemittanceFile | list[jinius.RemittanceLine], jinius.GroupHeader | None]:
    try:
        header = jinius.GroupHeader.model_validate(body.header) if body.header is not None else None
        if body.file is not None:
            return parse_file(body.file), header
        return [jinius.RemittanceLine.model_validate(x) for x in body.lines or []], header
    except ValidationError as exc:
        raise ApiError(422, "validation_error", "строки ремиттанса не соответствуют формату",
                       errors=_errors_without_input(exc)) from None


@router.post("/v1/sources/jinius/remittances/screen")
def jinius_screen(body: ScreenBody, request: Request, svc: DataSvc) -> dict[str, Any]:
    """Проверка файла или строк до отправки: решение ядра по каждой строке и итог по файлу."""
    items, header = _inputs(body)
    client = _client(request, required=body.use_history)
    result = run_screen(items, header, body, svc.engine.decide, client)
    return screening_dump(result)


@router.post("/v1/sources/jinius/datasets", status_code=201)
def jinius_dataset(body: JiniusDatasetBody, request: Request, svc: DataSvc) -> dict[str, Any]:
    """История отправленных платежей → файлы новой загрузки (payees, payments). Commit — отдельно."""
    client = _client(request, required=True)
    assert client is not None
    params = {"batchNo": body.batch_no} if body.batch_no else {}
    export = jinius.history_to_upload(client.sent_payments(**params), export_context(body))
    s = svc.settings
    root = paths.uploads_root(s.data_root)
    root.mkdir(parents=True, exist_ok=True)
    upload_id = pipeline.upload_create(s, body.purpose)
    with tempfile.TemporaryDirectory(prefix=".source_", dir=root) as tmp:
        for entity, path in export.write(Path(tmp)).items():
            pipeline.upload_put(upload_id, entity, path, s, fmt="parquet")
    return {
        "upload_id": upload_id,
        "status": "OPEN",
        "purpose": body.purpose.value,
        "rows": {"payees": len(export.payees), "payments": len(export.payments)},
        "skipped": {"pending": export.skipped_pending, "non_eur": export.skipped_non_eur,
                    "no_time": export.skipped_no_time},
        "missing_bic": export.missing_bic,
        "next": f"POST /v1/datasets/{upload_id}/commit",
    }


# ---------------------------------------------------------------------------
# Ошибки адаптера → ответы
# ---------------------------------------------------------------------------


async def _config_error(_: Request, exc: Exception) -> JSONResponse:
    return JSONResponse({"error": "source_not_configured", "message": str(exc)}, status_code=503)


async def _api_error(_: Request, exc: Exception) -> JSONResponse:
    # detail Jinius уже очищен адаптером (IBAN замаскированы, токены убраны)
    return JSONResponse({"error": "source_error", "message": str(exc),
                         "upstream_status": getattr(exc, "status", None)}, status_code=502)


EXCEPTION_HANDLERS = {jinius.JiniusConfigError: _config_error, jinius.JiniusError: _api_error}
