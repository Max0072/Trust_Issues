"""guard.core_client — the only place that calls the core's HTTP API.

POST /v1/serving/decisions, /v1/serving/decisions/{id}/answers, /v1/serving/payments/{id}/outcome, /v1/serving/labels, /v1/serving/watchlist;
GET /v1/settings/decision-config — fallback for the scenario questions and answer deadline when the decision
response lacks them. Core key: X-API-Key (GUARD_CORE_KEY).
Network, timeout, 5xx → CoreUnavailable with a reason (``core_timeout``, ``core_not_ready`` for 503 ``not_ready``,
otherwise ``core_unavailable``); 4xx → CoreRejected with the core's message. Request bodies are never logged.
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
"""guard parses these itself (tolerant of shape); they do not go through strict Decision validation."""


def _questions(raw: Any) -> list[ClientQuestion] | None:
    """Questions from the core response: ``options`` as codes, or ``answers`` = [{code, alarming}] as in the
    decision config. The "alarming" flag is dropped. Not a list → None."""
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
    """A field beyond the contract: first at the response root, then in ``action``."""
    for src in (data, action):
        for k in keys:
            if src.get(k) is not None:
                return src[k]
    return None


def parse_decision(data: dict[str, Any]) -> CoreDecision:
    """Core response → CoreDecision. Fields beyond the Decision contract (applied_action, questions, deadlines,
    country and last 4 IBAN characters) are read separately, so a newer core is readable with the older
    contract, and vice versa."""
    action = data.get("action") if isinstance(data.get("action"), dict) else {}
    known = {k: v for k, v in data.items() if k in Decision.model_fields and k not in _EXTRA_FIELDS}
    if action:
        known["action"] = {k: v for k, v in action.items() if k in _ACTION_FIELDS}
    try:
        raw_applied = data.get("applied_action")
        applied = PaymentAction(raw_applied) if raw_applied is not None else None
        decision = Decision.model_validate(known)
    except (ValidationError, ValueError) as e:
        raise CoreUnavailable(f"core returned a response that does not match the Decision contract: {e.__class__.__name__}") from None
    if applied is None:
        # Before applied_action existed: SHADOW means the payment passes (BUILD-2), otherwise apply decision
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
    """Core client on top of httpx.Client. ``client`` may be passed ready-made (tests, in-process ASGI)."""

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

    # --- transport -----------------------------------------------------------
    def _call(self, method: str, path: str, body: Any = None) -> httpx.Response:
        try:
            r = self._http.request(method, path, json=body)
        except httpx.TimeoutException:
            log.warning("core: timeout %s %s", method, path)
            raise CoreUnavailable(f"core did not respond in time ({method} {path})", "core_timeout") from None
        except httpx.HTTPError as e:
            log.warning("core unavailable: %s %s (%s)", method, path, e.__class__.__name__)
            raise CoreUnavailable(f"core unavailable ({method} {path}): {e.__class__.__name__}") from None
        if r.status_code >= 500:
            log.warning("core: %s on %s %s", r.status_code, method, path)
            if r.status_code == 503 and self._error_code(r) == "not_ready":
                raise CoreUnavailable(f"core is not ready to make decisions ({method} {path}): {self._message(r)}",
                                      "core_not_ready")
            raise CoreUnavailable(f"core responded {r.status_code} ({method} {path})")
        if r.status_code >= 400:
            raise CoreRejected(f"core rejected {method} {path}: {self._message(r)}", r.status_code)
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
        """Quick probe of the core's GET /readyz (no key): ``("ok", "")``, ``("core_not_ready", …)`` on 503,
        ``("core_timeout", …)`` or ``("core_unavailable", …)``. No /readyz (404) → GET /healthz: 200 means ok."""
        try:
            r = self._http.get("/readyz", timeout=timeout_s)
            if r.status_code == 404:
                r = self._http.get("/healthz", timeout=timeout_s)
        except httpx.TimeoutException:
            return "core_timeout", f"core did not answer the probe within {timeout_s:g} s"
        except httpx.HTTPError as e:
            return "core_unavailable", f"core unavailable (probe): {e.__class__.__name__}"
        if r.status_code == 200:
            return "ok", ""
        if r.status_code == 503:
            return "core_not_ready", f"core is not ready to make decisions: {self._message(r)}"
        return "core_unavailable", f"core probe: HTTP {r.status_code}"

    # --- core routes -----------------------------------------------------------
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
        """The core accepts exactly one subject: ``payment_id`` wins over ``decision_id`` (the latter is sent only
        when there is no ``payment_id``); an account is ``account_id``."""
        body = entry.model_dump(mode="json", exclude_none=True)
        if "payment_id" in body:
            body.pop("decision_id", None)
        self._call("POST", "/v1/serving/watchlist", body)

    def challenge_info(self, flow_id: FlowId) -> ChallengeInfo | None:
        """Scenario questions from GET /v1/settings/decision-config. No config (core has no models) or core
        unavailable → None: guard cannot show questions, and the deadline comes from settings."""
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
