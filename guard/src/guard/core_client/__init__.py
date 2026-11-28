"""guard.core_client — единственное место, где вызывается HTTP API ядра.

POST /v1/decision, /v1/decision/{id}/answers, /v1/payments/{id}/outcome, /v1/labels, /v1/watchlist;
GET /v1/decision-config (вопросы сценария и срок ответа). Ключ ядра — X-API-Key (GUARD_CORE_KEY).
Таймаут → CoreUnavailable; 4xx → CoreRejected с сообщением ядра. Тела запросов в логи не пишутся.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Sequence

import httpx
from pydantic import ValidationError

from guard.contracts import (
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


def parse_decision(data: dict[str, Any]) -> CoreDecision:
    """Ответ ядра → CoreDecision. Поля сверх контракта Decision (applied_action, срок) берутся
    отдельно, так что новое ядро читается и старым контрактом, и наоборот."""
    known = {k: v for k, v in data.items() if k in Decision.model_fields}
    try:
        decision = Decision.model_validate(known)
        raw_applied = data.get("applied_action")
        applied = PaymentAction(raw_applied) if raw_applied is not None else None
    except (ValidationError, ValueError) as e:
        raise CoreUnavailable(f"ядро вернуло ответ не по контракту Decision: {e.__class__.__name__}") from None
    if applied is None:
        # До появления applied_action: SHADOW — платёж проходит (BUILD-2), иначе применяем decision
        applied = PaymentAction.ALLOW if decision.mode == DecisionMode.SHADOW else decision.decision
    expires = next((data[k] for k in _EXPIRES_KEYS if isinstance(data.get(k), int)), None)
    return CoreDecision(decision=decision, applied_action=applied,
                        applied_action_from_core="applied_action" in data, expires_after_minutes=expires)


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
            raise CoreUnavailable(f"ядро не ответило вовремя ({method} {path})") from None
        except httpx.HTTPError as e:
            log.warning("ядро недоступно: %s %s (%s)", method, path, e.__class__.__name__)
            raise CoreUnavailable(f"ядро недоступно ({method} {path}): {e.__class__.__name__}") from None
        if r.status_code >= 500:
            log.warning("ядро: %s на %s %s", r.status_code, method, path)
            raise CoreUnavailable(f"ядро ответило {r.status_code} ({method} {path})")
        if r.status_code >= 400:
            raise CoreRejected(f"ядро отклонило {method} {path}: {self._message(r)}", r.status_code)
        return r

    @staticmethod
    def _message(r: httpx.Response) -> str:
        try:
            data = r.json()
        except ValueError:
            return f"HTTP {r.status_code}"
        if isinstance(data, dict):
            return str(data.get("message") or data.get("detail") or data.get("error") or f"HTTP {r.status_code}")
        return f"HTTP {r.status_code}"

    # --- маршруты ядра ---------------------------------------------------------
    def decide(self, request: PaymentRequest) -> CoreDecision:
        r = self._call("POST", "/v1/decision", request.model_dump(mode="json"))
        return parse_decision(r.json())

    def answer(self, decision_id: str, answers: Sequence[ChallengeAnswer]) -> CoreDecision:
        body = {"answers": [a.model_dump(mode="json") for a in answers]}
        r = self._call("POST", f"/v1/decision/{decision_id}/answers", body)
        return parse_decision(r.json())

    def report_outcome(self, payment_id: str, outcome: OutcomeKind, occurred_at: datetime) -> None:
        self._call("POST", f"/v1/payments/{payment_id}/outcome",
                   {"outcome": outcome, "occurred_at": occurred_at.isoformat()})

    def send_label(self, label: LabelRow) -> None:
        self._call("POST", "/v1/labels", {"labels": [label.model_dump(mode="json")]})

    def add_watchlist(self, entry: WatchlistEntry) -> None:
        self._call("POST", "/v1/watchlist", entry.model_dump(mode="json", exclude_none=True))

    def challenge_info(self, flow_id: FlowId) -> ChallengeInfo | None:
        """Вопросы сценария из GET /v1/decision-config. Нет конфигурации (ядро без моделей) или ядро
        недоступно — None: показать вопросы guard не может, срок берётся из настройки."""
        try:
            cfg = self._call("GET", "/v1/decision-config").json()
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
