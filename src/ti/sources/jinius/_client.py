"""Клиент API Jinius (docs/jinius.md): токен, ремиттансы, история отправленных платежей, статусы.

Сеть — через ``Transport`` (по умолчанию urllib), в тестах подставляется фальшивый.
Настройки — из переменных окружения; файл ``.env`` не читается. Токен, секрет и IBAN в логи
и тексты ошибок не попадают.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol

from ti.sources.jinius._history import SentPayment, parse_sent_payments
from ti.sources.jinius._redact import redact
from ti.sources.jinius._remittance import RemittanceFile

log = logging.getLogger("ti.sources.jinius")

ENV_BASE_URL = "JINIUS_BASE_URL"
ENV_CLIENT_ID = "JINIUS_CLIENT_ID"
ENV_CLIENT_SECRET = "JINIUS_CLIENT_SECRET"
DEFAULT_BASE_URL = "https://api.integration.platform.cy"
TOKEN_REFRESH_MARGIN_S = 30.0
"""Токен живёт 300 секунд; обновляем заранее, чтобы не получить 401 посреди пачки запросов."""


class JiniusConfigError(RuntimeError):
    """Нет нужных переменных окружения (в тексте только имена переменных)."""


class JiniusError(RuntimeError):
    """Ошибка API Jinius. ``detail`` — поле ``Detail`` ответа, IBAN замаскированы."""

    def __init__(self, status: int, detail: str, path: str) -> None:
        self.status = status
        self.detail = redact(detail)
        self.path = path
        super().__init__(f"Jinius {path}: HTTP {status}: {self.detail}")


@dataclass(frozen=True)
class JiniusSettings:
    base_url: str
    client_id: str
    client_secret: str = field(repr=False)
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "JiniusSettings":
        env = os.environ if environ is None else environ
        missing = [k for k in (ENV_CLIENT_ID, ENV_CLIENT_SECRET) if not env.get(k)]
        if missing:
            raise JiniusConfigError(f"не заданы переменные окружения: {', '.join(missing)}")
        return cls(
            base_url=env.get(ENV_BASE_URL) or DEFAULT_BASE_URL,
            client_id=env[ENV_CLIENT_ID],
            client_secret=env[ENV_CLIENT_SECRET],
        )

    @property
    def root(self) -> str:
        """Адрес без ``/v3`` (там лежит ``/oauth/token``)."""
        b = self.base_url.rstrip("/")
        return b[:-3] if b.endswith("/v3") else b


@dataclass
class HttpResponse:
    status: int
    body: bytes
    headers: Mapping[str, str] = field(default_factory=dict)

    def json(self) -> Any:
        if not self.body.strip():
            return None
        return json.loads(self.body)


class Transport(Protocol):
    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float,
    ) -> HttpResponse: ...


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float,
) -> HttpResponse:
    req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 — адрес из настроек
            return HttpResponse(r.status, r.read(), dict(r.headers))
    except urllib.error.HTTPError as e:
        return HttpResponse(e.code, e.read() or b"", dict(e.headers or {}))


def _multipart(fields: Mapping[str, str], files: Mapping[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "ti-" + uuid.uuid4().hex
    out = bytearray()
    for name, value in fields.items():
        out += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode()
    for name, (filename, content, ctype) in files.items():
        out += (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        out += content + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"


def _detail(resp: HttpResponse) -> str:
    try:
        data = resp.json()
    except ValueError:
        return resp.body[:200].decode("utf-8", "replace")
    if isinstance(data, dict):
        for k in ("Detail", "detail", "error_description", "error", "message"):
            if data.get(k):
                return str(data[k])
    return "" if data is None else str(data)[:200]


def _unwrap_list(data: Any) -> list[Any]:
    if data is None:
        return []
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("items", "data", "payments", "results", "value", "records", "processingIds"):
            if isinstance(data.get(k), list):
                return data[k]
    return [data]


class JiniusClient:
    def __init__(
        self,
        settings: JiniusSettings,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._s = settings
        self._t: Transport = transport or urllib_transport
        self._clock = clock
        self._token: str | None = None
        self._token_expires: float = 0.0

    @classmethod
    def from_env(cls, transport: Transport | None = None) -> "JiniusClient":
        return cls(JiniusSettings.from_env(), transport)

    # --- авторизация ------------------------------------------------------

    def token(self, *, force: bool = False) -> str:
        if not force and self._token and self._clock() < self._token_expires - TOKEN_REFRESH_MARGIN_S:
            return self._token
        body = urllib.parse.urlencode({
            "grant_type": "client_credentials",
            "client_id": self._s.client_id,
            "client_secret": self._s.client_secret,
        }).encode()
        resp = self._t("POST", f"{self._s.root}/oauth/token",
                       {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
                       body, self._s.timeout_s)
        log.info("jinius POST /oauth/token -> %s", resp.status)
        if resp.status != 200:
            raise JiniusError(resp.status, _detail(resp), "/oauth/token")
        data = resp.json() or {}
        tok = data.get("access_token")
        if not tok:
            raise JiniusError(resp.status, "в ответе нет access_token", "/oauth/token")
        self._token = str(tok)
        self._token_expires = self._clock() + float(data.get("expires_in") or 300)
        return self._token

    # --- общий запрос -----------------------------------------------------

    def _request(
        self, method: str, path: str, *, params: Mapping[str, Any] | None = None,
        body: bytes | None = None, content_type: str | None = None, empty_404: bool = False,
    ) -> Any:
        query = {k: v for k, v in (params or {}).items() if v is not None}
        url = f"{self._s.root}/v3{path}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        for attempt in (1, 2):
            headers = {"Authorization": f"Bearer {self.token(force=attempt == 2)}", "Accept": "application/json"}
            if content_type:
                headers["Content-Type"] = content_type
            resp = self._t(method, url, headers, body, self._s.timeout_s)
            log.info("jinius %s %s -> %s", method, redact(path), resp.status)
            if resp.status == 401 and attempt == 1:
                continue
            break
        if empty_404 and resp.status == 404:
            # Пустые списки ремиттансов Jinius отдаёт как 404 (docs/jinius.md, «Проверено»).
            return None
        if resp.status >= 400:
            raise JiniusError(resp.status, _detail(resp), redact(path))
        return resp.json()

    # --- ремиттансы -------------------------------------------------------

    def _file_form(self, file: RemittanceFile | bytes, extra: Mapping[str, str]) -> tuple[bytes, str]:
        content = file.to_json_bytes() if isinstance(file, RemittanceFile) else file
        return _multipart(extra, {"file": ("remittance.json", content, "application/json")})

    def validate_remittance(self, file: RemittanceFile | bytes) -> dict[str, Any]:
        """``POST /remittances/filevalidation``: проверки Jinius без отправки на оплату."""
        body, ctype = self._file_form(file, {})
        return self._request("POST", "/remittances/filevalidation", body=body, content_type=ctype) or {}

    def submit_remittance(
        self, file: RemittanceFile | bytes, *, execution_method: str | None = None,
        group_company_code: str | None = None,
    ) -> str:
        """``POST /remittances``: отправить файл. Возвращает ``processingStatusId``.

        Отправлять только после :func:`ti.sources.jinius.screen` (или файл из ``without_stopped``)."""
        fields: dict[str, str] = {}
        if execution_method:
            fields["RemittanceExecutionMethod"] = execution_method
        if group_company_code:
            fields["GroupCompanyCode"] = group_company_code
        body, ctype = self._file_form(file, fields)
        data = self._request("POST", "/remittances", body=body, content_type=ctype)
        if isinstance(data, dict):
            pid = data.get("processingStatusId") or data.get("processingId")
            if pid:
                return str(pid)
        if isinstance(data, (str, int)):
            return str(data)
        raise JiniusError(202, "в ответе нет processingStatusId", "/remittances")

    def remittance_status(self, processing_id: str) -> dict[str, Any]:
        """``GET /remittances/{processingId}``: статус файла и общий статус платежей."""
        return self._request("GET", f"/remittances/{urllib.parse.quote(processing_id, safe='')}") or {}

    def processing_ids(self) -> list[Any]:
        return _unwrap_list(self._request("GET", "/remittances/processingIds", empty_404=True))

    def payment(self, payment_reference_id: str) -> dict[str, Any]:
        """``GET /remittances/payments/{paymentReferenceId}``: один платёж и его статус."""
        q = urllib.parse.quote(payment_reference_id, safe="")
        return self._request("GET", f"/remittances/payments/{q}") or {}

    def sent_payments_raw(self, **params: Any) -> list[dict[str, Any]]:
        """``GET /remittances/sent/payments``; параметры (``batchNo`` и др.) передаются как есть."""
        return [x for x in _unwrap_list(self._request("GET", "/remittances/sent/payments",
                                                      params=params, empty_404=True)) if isinstance(x, dict)]

    def sent_payments(self, **params: Any) -> list[SentPayment]:
        """История отправленных платежей, разобранная в :class:`SentPayment`."""
        return parse_sent_payments(self.sent_payments_raw(**params))
