"""guard.core_client — единственное место, где вызывается HTTP API ядра.

POST /v1/serving/decisions, /v1/serving/decisions/{id}/answers, /v1/serving/payments/{id}/outcome, /v1/serving/labels, /v1/serving/watchlist;
GET /v1/settings/decision-config — запасной путь для вопросов сценария и срока ответа, если их нет в ответе
решения. Ключ ядра — X-API-Key (GUARD_CORE_KEY).
Сеть, таймаут, 5xx → CoreUnavailable с причиной (``core_timeout``, ``core_not_ready`` для 503 ``not_ready``,
иначе ``core_unavailable``); 4xx → CoreRejected с сообщением ядра. Тела запросов в логи не пишутся.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Sequence

import httpx
from pydantic import ValidationError

from guard.contracts import (
    Action,
    ChallengeAnswer,
    ChallengeInfo,
    ClientQuestion,
    CoreDecision,
    CoreRejected,
    CoreUnavailable,
    Decision,
    DecisionMode,
    FlowId,
    LabelRow,
    OutcomeKind,
    PaymentAction,
    PaymentRequest,
    WatchlistEntry,
)

log = logging.getLogger("guard.core_client")

_EXPIRES_KEYS = ("expires_after_minutes", "expires_after")
_ACTION_FIELDS = frozenset(Action.model_fields)
_EXTRA_FIELDS = frozenset({"questions", "expires_after_minutes", "expires_after", "expires_at", "can_confirm_from",
                           "confirm_from", "creditor_country", "creditor_iban_last4"})
"""Разбираются guard сам (терпимо к форме), в строгую валидацию Decision не идут."""


def _questions(raw: Any) -> list[ClientQuestion] | None:
    """Вопросы из ответа ядра: ``options`` — коды, либо ``answers`` = [{code, alarming}] как в
    конфигурации решений. Пометка «тревожный» отбрасывается. Не список — None."""
    if not isinstance(raw, list):
        return None
    out = []
    for q in raw:
        try:
            if "options" in q:
                options = [str(o["code"]) if isinstance(o, dict) else str(o) for o in q["options"]]
            else:
                options = [str(o["code"]) for o in q.get("answers", [])]
            out.append(ClientQuestion(question_id=q["question_id"], text=q.get("text", ""),
                                      options=[o.lstrip("!") for o in options]))
        except (KeyError, TypeError, AttributeError, ValidationError):
            continue
    return out


def _when(raw: Any) -> datetime | None:
    if not isinstance(raw, str):
        return None
    try:
        t = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo is not None else None


def _extra(data: dict[str, Any], action: dict[str, Any], *keys: str) -> Any:
    """Поле сверх контракта: сначала в корне ответа, затем в ``action``."""
    for src in (data, action):
        for k in keys:
            if src.get(k) is not None:
                return src[k]
    return None


def parse_decision(data: dict[str, Any]) -> CoreDecision:
    """Ответ ядра → CoreDecision. Поля сверх контракта Decision (applied_action, вопросы, сроки,
    страна и последние 4 символа IBAN) берутся отдельно, так что новое ядро читается и старым
    контрактом, и наоборот."""
    action = data.get("action") if isinstance(data.get("action"), dict) else {}
    known = {k: v for k, v in data.items() if k in Decision.model_fields and k not in _EXTRA_FIELDS}
    if action:
        known["action"] = {k: v for k, v in action.items() if k in _ACTION_FIELDS}
    try:
        raw_applied = data.get("applied_action")
        applied = PaymentAction(raw_applied) if raw_applied is not None else None
        decision = Decision.model_validate(known)
    except (ValidationError, ValueError) as e:
        raise CoreUnavailable(f"ядро вернуло ответ не по контракту Decision: {e.__class__.__name__}") from None
    if applied is None:
        # До появления applied_action: SHADOW — платёж проходит (BUILD-2), иначе применяем decision
        applied = PaymentAction.ALLOW if decision.mode == DecisionMode.SHADOW else decision.decision
    expires = _extra(data, action, *_EXPIRES_KEYS)
    country = _extra(data, {}, "creditor_country")
    last4 = _extra(data, {}, "creditor_iban_last4")
    return CoreDecision(
        decision=decision, applied_action=applied, applied_action_from_core="applied_action" in data,
        expires_after_minutes=expires if isinstance(expires, int) and not isinstance(expires, bool) else None,
        questions=_questions(_extra(data, action, "questions")),
        expires_at=_when(_extra(data, action, "expires_at")),
        can_confirm_from=_when(_extra(data, action, "can_confirm_from", "confirm_from")),
        creditor_country=country.upper() if isinstance(country, str) and len(country) == 2 else None,
        creditor_iban_last4=last4[-4:].upper() if isinstance(last4, str) and len(last4) >= 4 else None,
    )


class HttpCoreClient:
    """Клиент ядра поверх httpx.Client. ``client`` можно передать готовым (тест, ASGI в процессе)."""

    def __init__(self, base_url: str, api_key: str | None, timeout_s: float = 5.0,
                 client: httpx.Client | None = None) -> None:
        headers = {"X-API-Key": api_key} if api_key else {}
        if client is None:
            client = httpx.Client(base_url=base_url, timeout=timeout_s, headers=headers)
        else:
            client.headers.update(headers)
        self._http = client
        self.base_url = base_url

    def close(self) -> None:
        self._http.close()

    # --- транспорт -----------------------------------------------------------
    def _call(self, method: str, path: str, body: Any = None) -> httpx.Response:
        try:
            r = self._http.request(method, path, json=body)
        except httpx.TimeoutException:
            log.warning("ядро: таймаут %s %s", method, path)
            raise CoreUnavailable(f"ядро не ответило вовремя ({method} {path})", "core_timeout") from None
        except httpx.HTTPError as e:
            log.warning("ядро недоступно: %s %s (%s)", method, path, e.__class__.__name__)
            raise CoreUnavailable(f"ядро недоступно ({method} {path}): {e.__class__.__name__}") from None
        if r.status_code >= 500:
            log.warning("ядро: %s на %s %s", r.status_code, method, path)
            if r.status_code == 503 and self._error_code(r) == "not_ready":
                raise CoreUnavailable(f"ядро не готово принимать решения ({method} {path}): {self._message(r)}",
                                      "core_not_ready")
            raise CoreUnavailable(f"ядро ответило {r.status_code} ({method} {path})")
        if r.status_code >= 400:
            raise CoreRejected(f"ядро отклонило {method} {path}: {self._message(r)}", r.status_code)
        return r

    @staticmethod
    def _error_code(r: httpx.Response) -> str | None:
        try:
            data = r.json()
        except ValueError:
            return None
        return str(data.get("error")) if isinstance(data, dict) and data.get("error") is not None else None

    @staticmethod
    def _message(r: httpx.Response) -> str:
        try:
            data = r.json()
        except ValueError:
            return f"HTTP {r.status_code}"
        if isinstance(data, dict):
            return str(data.get("message") or data.get("detail") or data.get("error") or f"HTTP {r.status_code}")
        return f"HTTP {r.status_code}"

    def probe_ready(self, timeout_s: float = 0.5) -> tuple[str, str]:
        """Короткая проба GET /readyz ядра (без ключа): ``("ok", "")``, ``("core_not_ready", …)`` при 503,
        ``("core_timeout", …)`` или ``("core_unavailable", …)``. Нет /readyz (404) — GET /healthz: 200 — ok."""
        try:
            r = self._http.get("/readyz", timeout=timeout_s)
            if r.status_code == 404:
                r = self._http.get("/healthz", timeout=timeout_s)
        except httpx.TimeoutException:
            return "core_timeout", f"ядро не ответило на пробу за {timeout_s:g} с"
        except httpx.HTTPError as e:
            return "core_unavailable", f"ядро недоступно (проба): {e.__class__.__name__}"
        if r.status_code == 200:
            return "ok", ""
        if r.status_code == 503:
            return "core_not_ready", f"ядро не готово принимать решения: {self._message(r)}"
        return "core_unavailable", f"проба ядра: HTTP {r.status_code}"

    # --- маршруты ядра ---------------------------------------------------------
    def decide(self, request: PaymentRequest) -> CoreDecision:
        r = self._call("POST", "/v1/serving/decisions", request.model_dump(mode="json"))
        return parse_decision(r.json())

    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> CoreDecision:
        body = {"answers": [a.model_dump(mode="json") for a in answers]}
        r = self._call("POST", f"/v1/serving/decisions/{decision_id}/answers", body)
        return parse_decision(r.json())

    def report_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> None:
        self._call("POST", f"/v1/serving/payments/{payment_id}/outcome",
                   {"outcome": outcome, "occurred_at": occurred_at.isoformat()})

    def send_label(self, label: LabelRow) -> None:
        self._call("POST", "/v1/serving/labels", {"labels": [label.model_dump(mode="json")]})

    def add_watchlist(self, entry: WatchlistEntry) -> None:
        """Ядро принимает ровно один субъект: ``payment_id`` важнее ``decision_id`` (тот уходит, только
        если ``payment_id`` нет), счёт — ``account_id``."""
        body = entry.model_dump(mode="json", exclude_none=True)
        if "payment_id" in body:
            body.pop("decision_id", None)
        self._call("POST", "/v1/serving/watchlist", body)

    def demo_reset(self) -> dict[str, Any]:
        """Сброс демо-истории ядра (``POST /v1/demo/reset``; в ядре — только при TI_DEMO_RESET_ENABLED=1)."""
        return self._call("POST", "/v1/demo/reset").json()

    def challenge_info(self, flow_id: FlowId) -> ChallengeInfo | None:
        """Вопросы сценария из GET /v1/settings/decision-config. Нет конфигурации (ядро без моделей) или ядро
        недоступно — None: показать вопросы guard не может, срок берётся из настройки."""
        try:
            cfg = self._call("GET", "/v1/settings/decision-config").json()
        except (CoreUnavailable, CoreRejected, ValueError):
            return None
        challenge = cfg.get("challenge") if isinstance(cfg, dict) else None
        if not isinstance(challenge, dict):
            return None
        raw = (challenge.get("flows") or {}).get(flow_id.value) or []
        questions = []
        for q in raw:
            try:
                questions.append(ClientQuestion(question_id=q["question_id"], text=q["text"],
                                                options=[o["code"] for o in q.get("answers", [])]))
            except (KeyError, TypeError, ValidationError):
                continue
        ttl = challenge.get("expires_after_minutes")
        return ChallengeInfo(flow_id=flow_id, questions=questions,
                             expires_after_minutes=ttl if isinstance(ttl, int) else None)
