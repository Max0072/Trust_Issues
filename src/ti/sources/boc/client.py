"""HTTP-клиент песочницы Bank of Cyprus (PSD2): порядок вызовов из docs/boc-sandbox.md.

Транспорт подменяемый (``Transport``): по умолчанию urllib, в тестах — подставной.
В логи попадает только имя операции, статус и время; адреса с ``client_secret`` в
параметрах, токены, IBAN и номера счетов — нет.
"""

from __future__ import annotations

import json
import logging
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Mapping, Protocol

from ti.sources.boc.errors import (
    BocConfigError,
    BocHTTPError,
    BocNetworkError,
    BocResponseError,
    redact,
)

log = logging.getLogger("ti.sources.boc")

DEFAULT_BASE_URL = "https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/psd2"
DEFAULT_REDIRECT_URI = "http://localhost:8000/v1/boc/callback"
DEFAULT_TPP_ID = "singpaymentdata"
DEFAULT_APP_NAME = "Trust Issues"
DEFAULT_ORIGIN_USER_ID = "trustissues"


# ---------------------------------------------------------------------------
# Настройки
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BocSettings:
    client_id: str = field(repr=False)
    client_secret: str = field(repr=False)
    base_url: str = DEFAULT_BASE_URL
    redirect_uri: str = DEFAULT_REDIRECT_URI
    timeout_s: float = 20.0
    tpp_id: str = DEFAULT_TPP_ID
    app_name: str = DEFAULT_APP_NAME
    origin_user_id: str = DEFAULT_ORIGIN_USER_ID

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "BocSettings":
        """``BOC_CLIENT_ID``, ``BOC_CLIENT_SECRET`` (обязательны), ``BOC_BASE_URL``,
        ``BOC_REDIRECT_URI``, ``BOC_TIMEOUT_S``. Файл ``.env`` не читается."""
        e = os.environ if env is None else env
        cid = (e.get("BOC_CLIENT_ID") or "").strip()
        secret = (e.get("BOC_CLIENT_SECRET") or "").strip()
        missing = [n for n, v in (("BOC_CLIENT_ID", cid), ("BOC_CLIENT_SECRET", secret)) if not v]
        if missing:
            raise BocConfigError(f"не заданы переменные окружения: {', '.join(missing)}")
        timeout_raw = (e.get("BOC_TIMEOUT_S") or "").strip()
        try:
            timeout = float(timeout_raw) if timeout_raw else 20.0
        except ValueError:
            raise BocConfigError("BOC_TIMEOUT_S должно быть числом секунд") from None
        if timeout <= 0:
            raise BocConfigError("BOC_TIMEOUT_S должно быть больше нуля")
        return cls(
            client_id=cid,
            client_secret=secret,
            base_url=((e.get("BOC_BASE_URL") or "").strip() or DEFAULT_BASE_URL).rstrip("/"),
            redirect_uri=(e.get("BOC_REDIRECT_URI") or "").strip() or DEFAULT_REDIRECT_URI,
            timeout_s=timeout,
        )

    @property
    def sign_url(self) -> str:
        """Подпись тела платежа (только песочница): ``…/sb/jwssignverifyapi/sign``."""
        base = self.base_url.rstrip("/")
        root = base[: -len("/psd2")] if base.endswith("/psd2") else base
        return f"{root}/jwssignverifyapi/sign"


# ---------------------------------------------------------------------------
# Транспорт
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes


class Transport(Protocol):
    def __call__(
        self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
    ) -> Response: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float
) -> Response:
    req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            return Response(resp.status, resp.read())
    except urllib.error.HTTPError as exc:
        try:
            data = exc.read()
        except Exception:  # noqa: BLE001
            data = b""
        return Response(exc.code, data)
    except (TimeoutError, socket.timeout) as exc:
        raise BocNetworkError(f"банк не ответил за {timeout:g} с") from exc
    except urllib.error.URLError as exc:
        reason = exc.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise BocNetworkError(f"банк не ответил за {timeout:g} с") from None
        raise BocNetworkError(f"сеть недоступна: {type(reason).__name__}") from None
    except OSError as exc:
        raise BocNetworkError(f"сеть недоступна: {type(exc).__name__}") from None


# ---------------------------------------------------------------------------
# Клиент
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CustomerContext:
    """Четыре заголовка о клиенте, обязательные при инициации платежа."""

    device: str
    ip: str
    session_id: str
    login_timestamp: int | None = None  # unix-время входа; None — сейчас


def _fmt_date(d: date) -> str:
    return d.strftime("%d/%m/%Y")


def _error_fields(data: Any) -> tuple[str | None, str]:
    """Код и текст ошибки из тела ответа банка (формат разный у разных API)."""
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return None, ""
    inner = data.get("error")
    if isinstance(inner, dict):
        data = {**data, **inner}
    code = data.get("code") or data.get("errorCode") or data.get("httpCode")
    msg = (
        data.get("description")
        or data.get("message")
        or data.get("moreInformation")
        or data.get("error_description")
        or data.get("httpMessage")
        or (inner if isinstance(inner, str) else "")
    )
    return (str(code) if code is not None else None), str(msg or "")


class BocClient:
    """Вызовы песочницы BoC. Токен приложения кешируется до истечения срока."""

    def __init__(
        self,
        settings: BocSettings,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self._transport: Transport = transport or urllib_transport
        self._clock = clock
        self._app_token: str | None = None
        self._app_token_exp: float = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, transport: Transport | None = None) -> "BocClient":
        return cls(BocSettings.from_env(env), transport)

    # -- общее ---------------------------------------------------------------

    def _secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.settings.client_secret, self.settings.client_id, self._app_token) if s)

    def _auth_query(self, extra: Mapping[str, str] | None = None) -> str:
        q = {"client_id": self.settings.client_id, "client_secret": self.settings.client_secret}
        if extra:
            q.update(extra)
        return urllib.parse.urlencode(q)

    def _headers(self, token: str | None, subscription_id: str | None = None) -> dict[str, str]:
        h = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "app_name": self.settings.app_name,
            "tppid": self.settings.tpp_id,
            "originUserId": self.settings.origin_user_id,
            "timeStamp": str(int(self._clock())),
            "journeyId": str(uuid.uuid4()),
        }
        if token:
            h["Authorization"] = f"Bearer {token}"
        if subscription_id:
            h["subscriptionId"] = subscription_id
        return h

    def _send(
        self,
        route: str,
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        ok: tuple[int, ...] = (200, 201),
    ) -> Response:
        t0 = time.monotonic()
        try:
            resp = self._transport(method, url, headers, body, self.settings.timeout_s)
        except BocNetworkError as exc:
            log.warning("boc %s: network error (%s)", route, type(exc).__name__)
            raise BocNetworkError(f"BoC {route}: {exc}") from None
        ms = int((time.monotonic() - t0) * 1000)
        log.info("boc %s -> %s (%d ms)", route, resp.status, ms)
        if resp.status not in ok:
            code, msg = _error_fields(_loads_or_none(resp.body))
            msg = redact(msg, self._secrets())[:200]
            raise BocHTTPError(route, resp.status, code, msg)
        return resp

    def _json(self, route: str, resp: Response, *, allow_empty: bool = False) -> Any:
        if not resp.body.strip():
            if allow_empty:
                return None
            raise BocResponseError(f"BoC {route}: пустой ответ")
        data = _loads_or_none(resp.body)
        if data is None:
            raise BocResponseError(f"BoC {route}: ответ не JSON")
        return data

    def _call(
        self,
        route: str,
        method: str,
        path: str,
        *,
        token: str | None,
        subscription_id: str | None = None,
        query: Mapping[str, str] | None = None,
        body: Any = None,
        extra_headers: Mapping[str, str] | None = None,
        ok: tuple[int, ...] = (200, 201),
        allow_empty: bool = False,
    ) -> Any:
        url = f"{self.settings.base_url}{path}?{self._auth_query(query)}"
        headers = self._headers(token, subscription_id)
        if extra_headers:
            headers.update(extra_headers)
        raw = json.dumps(body).encode() if body is not None else None
        resp = self._send(route, method, url, headers, raw, ok)
        return self._json(route, resp, allow_empty=allow_empty)

    # -- токены и согласие ----------------------------------------------------

    def _token(self, route: str, form: Mapping[str, str]) -> dict[str, Any]:
        data = urllib.parse.urlencode(
            {"client_id": self.settings.client_id, "client_secret": self.settings.client_secret, **form}
        ).encode()
        resp = self._send(
            route,
            "POST",
            f"{self.settings.base_url}/oauth2/token",
            {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
            data,
            ok=(200,),
        )
        payload = self._json(route, resp)
        if not isinstance(payload, dict) or not payload.get("access_token"):
            raise BocResponseError(f"BoC {route}: в ответе нет access_token")
        return payload

    def app_token(self, *, refresh: bool = False) -> str:
        """Токен приложения (client_credentials, ``TPPOAuth2Security``). Живёт час."""
        now = self._clock()
        if not refresh and self._app_token and now < self._app_token_exp:
            return self._app_token
        payload = self._token(
            "oauth2.app_token", {"grant_type": "client_credentials", "scope": "TPPOAuth2Security"}
        )
        self._app_token = str(payload["access_token"])
        try:
            ttl = float(payload.get("expires_in") or 3600)
        except (TypeError, ValueError):
            ttl = 3600.0
        self._app_token_exp = now + max(ttl - 60.0, 0.0)
        return self._app_token

    def exchange_code(self, code: str) -> str:
        """Код из ``redirect_uri?code=…`` → токен клиента (``UserOAuth2Security``)."""
        if not code:
            raise BocConfigError("пустой код согласия")
        payload = self._token(
            "oauth2.user_token",
            {
                "grant_type": "authorization_code",
                "code": code,
                "scope": "UserOAuth2Security",
                "redirect_uri": self.settings.redirect_uri,
            },
        )
        return str(payload["access_token"])

    def consent_url(self, *, payment_id: str | None = None, subscription_id: str | None = None) -> str:
        """Ссылка на страницу согласия клиента. ``redirect_uri`` — без URL-кодирования:
        с кодированным банк возвращает ``error=badstate``."""
        if (payment_id is None) == (subscription_id is None):
            raise ValueError("нужен ровно один из payment_id, subscription_id")
        target = (
            f"paymentid={urllib.parse.quote(payment_id, safe='')}"
            if payment_id is not None
            else f"subscriptionid={urllib.parse.quote(subscription_id or '', safe='')}"
        )
        return (
            f"{self.settings.base_url}/oauth2/authorize?response_type=code"
            f"&redirect_uri={self.settings.redirect_uri}"
            f"&scope=UserOAuth2Security"
            f"&client_id={urllib.parse.quote(self.settings.client_id, safe='')}"
            f"&{target}"
        )

    # -- счета ----------------------------------------------------------------

    def list_accounts(self, subscription_id: str) -> list[dict[str, Any]]:
        data = self._call("accounts.list", "GET", "/v1/accounts", token=self.app_token(), subscription_id=subscription_id)
        if not isinstance(data, list):
            raise BocResponseError("BoC accounts.list: ожидался список счетов")
        return [a for a in data if isinstance(a, dict)]

    def get_account(self, subscription_id: str, account_id: str) -> dict[str, Any]:
        data = self._call(
            "accounts.get",
            "GET",
            f"/v1/accounts/{urllib.parse.quote(account_id, safe='')}",
            token=self.app_token(),
            subscription_id=subscription_id,
        )
        if isinstance(data, list) and data and isinstance(data[0], dict):
            data = data[0]
        if not isinstance(data, dict):
            raise BocResponseError("BoC accounts.get: ожидался объект счёта")
        return data

    def get_statement(
        self,
        subscription_id: str,
        account_id: str,
        *,
        start: date | None = None,
        end: date | None = None,
        max_count: int | None = None,
    ) -> dict[str, Any]:
        q: dict[str, str] = {}
        if start:
            q["startDate"] = _fmt_date(start)
        if end:
            q["endDate"] = _fmt_date(end)
        if max_count is not None:
            q["maxCount"] = str(int(max_count))
        data = self._call(
            "accounts.statement",
            "GET",
            f"/v1/accounts/{urllib.parse.quote(account_id, safe='')}/statement",
            token=self.app_token(),
            subscription_id=subscription_id,
            query=q,
        )
        if isinstance(data, list) and data and isinstance(data[0], dict):
            data = data[0]
        if not isinstance(data, dict):
            raise BocResponseError("BoC accounts.statement: ожидался объект выписки")
        return data

    # -- платежи --------------------------------------------------------------

    def check_funds(self, subscription_id: str, body: Mapping[str, Any]) -> bool:
        """``POST /v1/payments/fundAvailability``: True — денег хватает (200, пустое тело),
        False — банк ответил 400 с кодом ``011``. Прочие ошибки — исключение."""
        try:
            self._call(
                "payments.fund_availability",
                "POST",
                "/v1/payments/fundAvailability",
                token=self.app_token(),
                subscription_id=subscription_id,
                body=dict(body),
                ok=(200, 201, 204),
                allow_empty=True,
            )
        except BocHTTPError as exc:
            if exc.status == 400 and exc.code == "011":
                return False
            raise
        return True

    def sign(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Подписать тело платежа (только песочница). Заголовков ровно два."""
        url = f"{self.settings.sign_url}?{self._auth_query()}"
        resp = self._send(
            "jws.sign",
            "POST",
            url,
            {"Content-Type": "application/json", "tppId": self.settings.tpp_id},
            json.dumps(dict(body)).encode(),
            ok=(200,),
        )
        data = self._json("jws.sign", resp)
        if not isinstance(data, dict) or "payload" not in data or "signatures" not in data:
            raise BocResponseError("BoC jws.sign: в ответе нет payload/signatures")
        return data

    def initiate_payment(
        self, subscription_id: str, signed_body: Mapping[str, Any], customer: CustomerContext
    ) -> dict[str, Any]:
        login_ts = customer.login_timestamp if customer.login_timestamp is not None else int(self._clock())
        data = self._call(
            "payments.initiate",
            "POST",
            "/v1/payments/initiate",
            token=self.app_token(),
            subscription_id=subscription_id,
            body=dict(signed_body),
            extra_headers={
                "customerDevice": customer.device,
                "customerIP": customer.ip,
                "customerSessionId": customer.session_id,
                "loginTimeStamp": str(login_ts),
            },
        )
        if not isinstance(data, dict):
            raise BocResponseError("BoC payments.initiate: ожидался объект")
        return data

    def execute_payment(self, user_token: str, subscription_id: str, payment_id: str) -> dict[str, Any]:
        """Исполнение — только токеном клиента (после согласия)."""
        data = self._call(
            "payments.execute",
            "POST",
            f"/v1/payments/{urllib.parse.quote(payment_id, safe='')}/execute",
            token=user_token,
            subscription_id=subscription_id,
            body={},
        )
        if not isinstance(data, dict):
            raise BocResponseError("BoC payments.execute: ожидался объект")
        return data

    def payment_status(self, subscription_id: str, payment_id: str) -> dict[str, Any]:
        data = self._call(
            "payments.status",
            "GET",
            f"/v1/payments/{urllib.parse.quote(payment_id, safe='')}/status",
            token=self.app_token(),
            subscription_id=subscription_id,
        )
        if isinstance(data, list) and data and isinstance(data[0], dict):
            data = data[0]
        if not isinstance(data, dict):
            raise BocResponseError("BoC payments.status: ожидался объект")
        return data


def _loads_or_none(body: bytes) -> Any:
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
