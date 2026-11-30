"""End-to-end scenarios through the guard API (bank and operator keys) plus checks in the core API.

Started by e2e/run.sh, which brings up the core and the guard and passes addresses and keys through
the environment. Standard library only (urllib), no pytest.

Environment:
  E2E_CORE_URL, E2E_GUARD_URL — service addresses;
  E2E_READ_KEY, E2E_DATA_KEY, E2E_ADMIN_KEY — core keys;
  E2E_BANK_KEY, E2E_OPERATOR_KEY — guard keys (bank routes, operator routes);
  E2E_CORE_PGID — the core's process group (the "core stopped" scenario kills it: guard in
                  GUARD_FAIL_MODE=open lets a new payment through unscreened, leaves held ones alone);
  E2E_FIXTURE — path to the sample's control_cases.json;
  E2E_RESULTS — where to write the JSON results (optional).

Exit code: 0 — all scenarios PASS, 1 — there is a FAIL.
"""

from __future__ import annotations

import copy
import json
import os
import signal
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

CORE = os.environ["E2E_CORE_URL"].rstrip("/")
GUARD = os.environ["E2E_GUARD_URL"].rstrip("/")
READ_KEY = os.environ["E2E_READ_KEY"]
DATA_KEY = os.environ["E2E_DATA_KEY"]
ADMIN_KEY = os.environ["E2E_ADMIN_KEY"]
BANK_KEY = os.environ["E2E_BANK_KEY"]
OPERATOR_KEY = os.environ["E2E_OPERATOR_KEY"]
OPERATOR = "e2e.operator"
CORE_PGID = int(os.environ.get("E2E_CORE_PGID", "0") or 0)
FIXTURE = os.environ["E2E_FIXTURE"]
RUN = uuid.uuid4().hex[:6]
TIMEOUT_S = 60.0

STOPPING = ("CHALLENGE", "COOLING_OFF", "HOLD")
RANK = {"ALLOW": 0, "WARN": 1, "CHALLENGE": 2, "COOLING_OFF": 3, "HOLD": 4}


class Fail(Exception):
    """A check failed: the message goes into the table."""


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class Resp:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self.raw = body
        try:
            self.json: Any = json.loads(body) if body else None
        except ValueError:
            self.json = None

    def brief(self, n: int = 300) -> str:
        text = self.raw.decode("utf-8", "replace")
        return f"HTTP {self.status}: {text[:n]}"


def http(method: str, url: str, body: Any = None, headers: dict[str, str] | None = None,
         timeout: float = TIMEOUT_S) -> Resp:
    data = None
    hdrs = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode()
        hdrs["Content-Type"] = "application/json"
    hdrs.update(headers or {})
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return Resp(r.status, r.read())
    except urllib.error.HTTPError as e:
        return Resp(e.code, e.read())


def bank(method: str, path: str, body: Any = None) -> Resp:
    """guard, bank routes (/v1/payments*), bank key."""
    return http(method, GUARD + path, body, {"X-API-Key": BANK_KEY})


def operator(method: str, path: str, body: Any = None) -> Resp:
    """guard, operator routes (/v1/cases*, /v1/payments/unscreened), operator key and X-Operator."""
    return http(method, GUARD + path, body, {"X-API-Key": OPERATOR_KEY, "X-Operator": OPERATOR})


def core(method: str, path: str, key: str, body: Any = None, params: dict[str, Any] | None = None) -> Resp:
    url = CORE + path
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    return http(method, url, body, {"X-API-Key": key, "X-Actor": "e2e"})


def ok(r: Resp, what: str, *codes: int) -> Any:
    codes = codes or (200,)
    if r.status not in codes:
        raise Fail(f"{what}: expected {'/'.join(map(str, codes))}, got {r.brief()}")
    if r.json is None and r.raw:
        raise Fail(f"{what}: response is not JSON: {r.brief()}")
    return r.json


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


# ---------------------------------------------------------------------------
# Payment requests
# ---------------------------------------------------------------------------


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def maria_template() -> dict[str, Any]:
    with open(FIXTURE, encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    for c in cases:
        if c["request"].get("customer_id") == "cust_maria" and c["request"]["payment_id"] == "cc_maria":
            return c["request"]
    raise Fail("control_cases.json has no control case for Despina (payment_id cc_maria)")


def request(base: dict[str, Any], payment_id: str, **over: Any) -> dict[str, Any]:
    """Copy of the request with a new payment_id and the time set to "now" (guard pauses are counted
    from the current time, otherwise a pause on a sample request could already have expired). The
    session gets the same login shift."""
    req = copy.deepcopy(base)
    session_over = over.pop("session", {})
    now = datetime.now(timezone.utc).replace(microsecond=0)
    req.update(over)
    req["payment_id"] = payment_id
    req["requested_at"] = _iso(now)
    req["mode"] = "LIVE"
    s = dict(req.get("session") or {})
    s["session_id"] = f"ses_{payment_id}"
    s["login_at"] = _iso(now - timedelta(minutes=3))
    s.update(session_over)
    req["session"] = s
    return req


def pid(name: str) -> str:
    return f"e2e_{name}_{RUN}"


def pay(req: dict[str, Any]) -> Resp:
    return bank("POST", "/v1/payments", req)


def view_of(data: Any) -> dict[str, Any]:
    if isinstance(data, dict) and isinstance(data.get("payment"), dict):
        return data["payment"]
    if not isinstance(data, dict):
        raise Fail(f"payment response is not an object: {data!r}"[:300])
    return data


def short(v: dict[str, Any]) -> str:
    codes = ",".join(str(r.get("code")) for r in (v.get("show") or {}).get("reasons") or [])
    return (f"decision={v.get('decision')} applied={v.get('applied_action')} status={v.get('status')} "
            f"mode={v.get('mode')} passes={v.get('passes')}" + (f" reasons=[{codes}]" if codes else ""))


def cases_for(payment_id: str, status: str | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    offset = 0
    while True:
        q = {"offset": offset, "limit": 200}
        if status:
            q["status"] = status
        page = ok(operator("GET", "/v1/cases?" + urllib.parse.urlencode(q)), "GET cases")
        items = page.get("items") or []
        out += [c for c in items if c.get("payment_id") == payment_id]
        offset += len(items)
        total = page.get("total")
        if not items or (isinstance(total, int) and offset >= total) or len(items) < 200:
            return out


def open_cases(payment_id: str) -> list[dict[str, Any]]:
    return [c for c in cases_for(payment_id) if c.get("status") != "RESOLVED"]


def resolve(case_id: str, decision: str, comment: str) -> dict[str, Any]:
    ok(operator("POST", f"/v1/cases/{case_id}/assign", {}), f"assign {case_id}")
    return ok(operator("POST", f"/v1/cases/{case_id}/resolve",
                   {"decision": decision, "comment": comment}), f"resolve {case_id} {decision}")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

STATE: dict[str, Any] = {}


def s_honest() -> str:
    """Honest payment to a familiar payee: Despina, 55 EUR to a pharmacy from her own history, own device."""
    req = request(maria_template(), pid("honest"), amount=55.0,
                  creditor_iban="CY31002001280000000000000110", creditor_name="Pharmacy Kyriakou",
                  payment_type="SEPA_CT", device_id="dev_maria",
                  session={"payee_added_in_session": False, "iban_pasted": False, "on_active_call": None})
    v = view_of(ok(pay(req), "POST payments (honest)"))
    note = short(v)
    if v.get("applied_action") == "WARN" and not v.get("passes"):
        v = view_of(ok(bank("POST", f"/v1/payments/{req['payment_id']}/confirm"), "confirm WARN"))
        note += f" → confirm → status={v.get('status')}"
    expect(v.get("applied_action") in ("ALLOW", "WARN"), f"payment stopped: {note}")
    expect(v.get("passes") is True, f"payment does not go through: {note}")
    return note


def alarming_answers(v: dict[str, Any]) -> list[dict[str, Any]]:
    """Answers to the payment's questions: the alarming option where there is one (per the core's
    decision config — the customer does not see the flag), otherwise the first. Answers only raise the decision."""
    cfg = ok(core("GET", "/v1/settings/decision-config", READ_KEY), "GET /v1/settings/decision-config")
    ch = cfg.get("challenge") or {}
    show = v.get("show") or {}
    flow = show.get("flow_id") or ch.get("default_flow")
    alarm = {q.get("question_id"): [o.get("code") for o in q.get("answers") or [] if o.get("alarming")]
             for q in (ch.get("flows") or {}).get(flow) or []}
    questions = show.get("questions") or []
    expect(bool(questions), f"CHALLENGE without questions: {short(v)}")
    now = _iso(datetime.now(timezone.utc))
    return [{"question_id": q["question_id"], "value": (alarm.get(q["question_id"]) or q["options"])[0],
             "answered_at": now} for q in questions]


def s_maria() -> str:
    """Despina's control case → stopped (any stopping action) → driven to HOLD from its actual
    state → operator fraud_confirmed → label and watchlist in the core.

    CHALLENGE — alarming answers (raise to HOLD, case ALARMING_ANSWER); COOLING_OFF — "expedite"
    (case REVIEW_REQUEST) → operator hold; HOLD — "expedite" is rejected (409), the case is already queued."""
    req = request(maria_template(), pid("maria"))
    STATE["maria_req"] = req
    p = req["payment_id"]
    v = view_of(ok(pay(req), "POST payments (Despina)"))
    notes = [short(v)]
    expect(v.get("applied_action") in STOPPING, f"expected a stopping action: {notes[0]}")

    def stopped(v: dict[str, Any], when: str) -> None:
        expect(v.get("passes") is False, f"{when}: stopped payment goes through: {short(v)}")

    stopped(v, "after decision")
    for _ in range(4):  # CHALLENGE → HOLD or COOLING_OFF → HOLD; there are never more steps
        act = v.get("applied_action")
        if act == "HOLD":
            break
        if act == "CHALLENGE":
            expect(v.get("can_answer") is True, f"CHALLENGE, but answers are not accepted: {short(v)}")
            answers = alarming_answers(v)
            v = view_of(ok(bank("POST", f"/v1/payments/{p}/answers", {"answers": answers}), "answers"))
            stopped(v, "after answers")
            expect(RANK.get(v.get("applied_action"), -1) >= RANK["CHALLENGE"], f"answers lowered the decision: {short(v)}")
            notes.append(f"alarming answers ({','.join(a['value'] for a in answers)}) → {v.get('applied_action')}")
        elif act == "COOLING_OFF":
            data = ok(bank("POST", f"/v1/payments/{p}/review-request"), "review-request")
            review_id = data.get("case_id")
            expect(bool(review_id), f"review-request without case_id: {data!r}")
            kinds = {c["case_id"]: c.get("kind") for c in open_cases(p)}
            expect(kinds.get(review_id) == "REVIEW_REQUEST", f"case {review_id} is not REVIEW_REQUEST in the queue: {kinds}")
            r1 = resolve(review_id, "hold", "e2e: hold until review")
            expect((r1.get("case") or {}).get("status") == "RESOLVED", f"hold case not resolved: {r1.get('case')!r}"[:300])
            v = view_of(ok(bank("GET", f"/v1/payments/{p}"), "GET payment after hold"))
            stopped(v, "after hold")
            notes.append(f"speed up → case {review_id} REVIEW_REQUEST → hold → {v.get('applied_action')}")
        else:
            raise Fail(f"unexpected state: {short(v)}")
    expect(v.get("applied_action") == "HOLD", f"payment did not reach HOLD: {short(v)}")

    rr = bank("POST", f"/v1/payments/{p}/review-request")
    expect(rr.status == 409, f"review-request in HOLD: expected 409, {rr.brief(200)}")
    queue = [c for c in open_cases(p) if c.get("kind") in ("PAYMENT_HOLD", "ALARMING_ANSWER")]
    expect(bool(queue), f"payment in HOLD, but no operator case in the queue: {[c.get('kind') for c in cases_for(p)]}")
    fraud_case = queue[0]["case_id"]
    notes.append(f"HOLD: speed up → 409, case {fraud_case} {queue[0].get('kind')}")
    r2 = resolve(fraud_case, "fraud_confirmed", "e2e: fraud confirmed")
    sent = r2.get("sent") or {}
    expect(sent.get("label") == "FRAUD", f"FRAUD label not sent to core: sent={sent!r} undelivered={r2.get('undelivered')!r}")
    expect(sent.get("watchlist") is True, f"watchlist not sent to core: sent={sent!r} undelivered={r2.get('undelivered')!r}")
    v = view_of(ok(bank("GET", f"/v1/payments/{p}"), "GET payment after fraud_confirmed"))
    expect(v.get("status") == "REJECTED" and v.get("passes") is False, f"after fraud_confirmed: {short(v)}")
    notes.append(f"fraud_confirmed ({fraud_case}) → {v.get('status')}, label=FRAUD")
    STATE["fraud_case"] = fraud_case

    # Core: the watchlist entry for this case
    wl = ok(core("GET", "/v1/serving/watchlist", READ_KEY), "GET /v1/serving/watchlist")
    entries = [e for e in wl.get("items") or [] if e.get("case_id") == fraud_case and e.get("active", True)]
    expect(bool(entries), f"watchlist has no active entry for case {fraud_case}: "
                          f"{[(e.get('case_id'), e.get('subject_type')) for e in wl.get('items') or []]}")
    notes.append(f"watchlist {entries[0].get('entry_id')} ({entries[0].get('subject_type')})")

    # Core: audit and chain
    actions: dict[str, int] = {}
    cursor = None
    for _ in range(100):
        page = ok(core("GET", "/v1/audit", ADMIN_KEY, params={"cursor": cursor}), "GET /v1/audit")
        for e in page.get("items") or []:
            actions[e.get("action")] = actions.get(e.get("action"), 0) + 1
        cursor = page.get("next_cursor")
        if not cursor:
            break
    missing = [a for a in ("decision", "mode", "watchlist") if a not in actions]
    expect(not missing, f"audit has no events {missing}; present: {actions}")
    ver = ok(core("GET", "/v1/audit/verify", ADMIN_KEY), "GET /v1/audit/verify")
    expect(ver.get("ok") is True, f"audit chain is broken: {ver!r}"[:300])
    notes.append(f"audit {sum(actions.values())} events ({', '.join(f'{k}:{n}' for k, n in sorted(actions.items()))}), "
                 f"verify ok checked={ver.get('checked')}")
    return "; ".join(notes)


def s_watchlist_repeat() -> str:
    """Same payee, different customer (Andreas, own device, no session signals) → HOLD by watchlist."""
    base = STATE.get("maria_req") or request(maria_template(), "x")
    req = request(base, pid("wl_repeat"), customer_id="cust_andreas", debtor_account_id="acc_andreas_biz",
                  amount=2000.0, payment_type="SEPA_CT", device_id="dev_andreas",
                  session={"payee_added_in_session": True, "iban_pasted": False, "on_active_call": None})
    v = view_of(ok(pay(req), "POST payments (repeat to the watchlisted recipient)"))
    note = short(v)
    expect(v.get("applied_action") == "HOLD", f"expected HOLD by watchlist: {note}")
    expect(v.get("passes") is False, f"payment goes through: {note}")
    codes = [str(r.get("code")) for r in (v.get("show") or {}).get("reasons") or []]
    hint = "" if any("WATCHLIST" in c.upper() for c in codes) else " (no WATCHLIST code among reasons)"
    return note + hint


def s_shadow() -> str:
    """SHADOW: the same risky payment → high decision, applied_action ALLOW, goes through, no state."""
    r = core("PUT", "/v1/settings/mode", ADMIN_KEY, {"mode": "SHADOW", "reason": "e2e: shadow"})
    ok(r, "PUT /v1/settings/mode SHADOW")
    m = ok(core("GET", "/v1/settings/mode", READ_KEY), "GET /v1/settings/mode")
    expect(m.get("mode") == "SHADOW", f"mode is not SHADOW: {m!r}"[:300])
    req = request(STATE.get("maria_req") or maria_template(), pid("shadow"))
    v = view_of(ok(pay(req), "POST payments (SHADOW)"))
    note = short(v)
    expect(v.get("decision") in STOPPING, f"core decision is not high: {note}")
    expect(v.get("applied_action") == "ALLOW", f"applied_action is not ALLOW: {note}")
    expect(v.get("mode") == "SHADOW", f"mode is not SHADOW: {note}")
    expect(v.get("passes") is True, f"payment does not go through: {note}")
    expect(v.get("status") == "ALLOWED", f"guard created a stop state: {note}")
    expect(not cases_for(req["payment_id"]), "in SHADOW the payment got a case")
    g = bank("GET", f"/v1/payments/{req['payment_id']}")
    expect(g.status == 404, f"guard stores state for an ALLOW payment: {g.brief(200)}")
    rec = ok(core("GET", "/v1/serving/decisions", READ_KEY, params={"payment_id": req["payment_id"]}), "GET /v1/serving/decisions")
    items = rec.get("items") or []
    expect(bool(items), "core journal has no decision for the SHADOW payment")
    d = items[0].get("decision") or {}  # journal entry: the decision is in the nested decision
    expect(d.get("mode") == "SHADOW" and d.get("applied_action") == "ALLOW",
           f"core journal: mode={d.get('mode')} applied={d.get('applied_action')}")
    return f"{note}; journal: mode=SHADOW applied=ALLOW"


def s_reads() -> str:
    """Core read routes with the read key."""
    out = []
    d = ok(core("GET", "/v1/serving/decisions", READ_KEY, params={"limit": 50}), "GET /v1/serving/decisions")
    expect(len(d.get("items") or []) > 0, "GET /v1/serving/decisions: empty")
    out.append(f"decisions={len(d['items'])}")
    ts = ok(core("GET", "/v1/monitoring/timeseries", READ_KEY), "GET /v1/monitoring/timeseries")
    out.append(f"timeseries: {sorted(ts)[:6] if isinstance(ts, dict) else type(ts).__name__}")
    st = ok(core("GET", "/v1/settings", READ_KEY), "GET /v1/settings")
    expect(bool(st), "GET /v1/settings: empty response")
    out.append(f"settings: {sorted(st)[:6] if isinstance(st, dict) else type(st).__name__}")
    return "; ".join(out)


DOWN_STATES = ("core_unavailable", "core_not_ready", "core_timeout")


def s_core_down() -> str:
    """Core stopped → guard (GUARD_FAIL_MODE=open) does not block the bank: a new payment goes through
    unscreened (PASSED_UNSCREENED), the counter in guard's /healthz grows, the operator sees it
    in the "passed unscreened" list, no case. A previously held payment does not go through while
    the core is down: answers — 503, confirmation — 409, state and deadlines unchanged."""
    expect(CORE_PGID > 0, "E2E_CORE_PGID not set: no way to stop core")
    notes: list[str] = []

    # The held payment — while the core is alive (the previous scenario left SHADOW on)
    ok(core("PUT", "/v1/settings/mode", ADMIN_KEY, {"mode": "LIVE", "reason": "e2e: back to LIVE"}),
       "PUT /v1/settings/mode LIVE")
    stopped_req = request(maria_template(), pid("core_down_stopped"))
    sv = view_of(ok(pay(stopped_req), "POST payments (before stopping core)"))
    expect(sv.get("applied_action") in STOPPING and sv.get("passes") is False,
           f"Despina's payment must be stopped: {short(sv)}")
    sp = stopped_req["payment_id"]
    hz0 = ok(http("GET", GUARD + "/healthz"), "GET guard /healthz before stop")
    n0 = int(hz0.get("unscreened_since_start") or 0)

    try:
        os.killpg(CORE_PGID, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            urllib.request.urlopen(CORE + "/healthz", timeout=1)
        except Exception:  # noqa: BLE001 — any missing answer = core is down
            break
        time.sleep(0.3)
    else:
        raise Fail("core did not stop within 20 s")

    # New payment: goes through unscreened
    req = request(maria_template(), pid("core_down"), amount=55.0,
                  creditor_iban="CY31002001280000000000000110", creditor_name="Pharmacy Kyriakou",
                  payment_type="SEPA_CT", device_id="dev_maria",
                  session={"payee_added_in_session": False, "iban_pasted": False, "on_active_call": None})
    t0 = time.time()
    v = view_of(ok(pay(req), "POST payments with core stopped"))
    took = time.time() - t0
    expect(v.get("status") == "PASSED_UNSCREENED", f"expected PASSED_UNSCREENED: {short(v)}")
    expect(v.get("passes") is True, f"payment did not go through without core: {short(v)}")
    expect(v.get("unscreened_reason") in DOWN_STATES, f"unscreened_reason: {v.get('unscreened_reason')!r}")
    expect(v.get("decision") is None and v.get("decision_id") is None, f"core decision without core: {short(v)}")
    notes.append(f"new payment → {v.get('status')} ({v.get('unscreened_reason')}) in {took:.1f} s")

    hz = ok(http("GET", GUARD + "/healthz"), "GET guard /healthz after stop")
    expect(int(hz.get("unscreened_since_start") or 0) == n0 + 1,
           f"unscreened counter: was {n0}, now {hz.get('unscreened_since_start')!r}")
    expect((hz.get("core_link") or {}).get("state") in DOWN_STATES, f"core_link: {hz.get('core_link')!r}")
    listed = ok(operator("GET", "/v1/payments/unscreened?limit=200"), "GET unscreened")
    item = next((i for i in listed.get("items") or [] if i.get("payment_id") == req["payment_id"]), None)
    expect(item is not None, "unscreened payment missing from the operator list")
    expect(item.get("outcome_not_sent") and item.get("undelivered") is not True,
           f"outcome must not be sent to core (core never saw the payment): {item!r}"[:300])
    expect(not cases_for(req["payment_id"]), "payment passed unscreened created a case")
    notes.append(f"healthz: unscreened {n0}→{hz.get('unscreened_since_start')}, core_link={hz['core_link']['state']}; "
                 f"in the operator list, no outcome sent to core, no case")

    # Previously held payment: does not go through
    if sv.get("can_answer"):
        qs = (sv.get("show") or {}).get("questions") or []
        answers = [{"question_id": q["question_id"], "value": q["options"][0],
                    "answered_at": _iso(datetime.now(timezone.utc))} for q in qs]
        ra = bank("POST", f"/v1/payments/{sp}/answers", {"answers": answers})
        expect(ra.status == 503, f"answers with core stopped: expected 503, {ra.brief(200)}")
    rc = bank("POST", f"/v1/payments/{sp}/confirm")
    expect(rc.status == 409, f"confirming a stopped payment without core: expected 409, {rc.brief(200)}")
    again = view_of(ok(pay(stopped_req), "repeat POST of the stopped payment"))
    now_v = view_of(ok(bank("GET", f"/v1/payments/{sp}"), "GET the stopped payment"))
    for w in (again, now_v):
        expect(w.get("passes") is False and w.get("status") == sv.get("status"),
               f"stopped payment changed without core: was {short(sv)}, now {short(w)}")
    notes.append(f"stopped ({sv.get('status')}): answers 503 / confirm {rc.status}, remained {now_v.get('status')}")
    return "; ".join(notes)


SCENARIOS: list[tuple[str, Callable[[], str]]] = [
    ("honest payment to a usual recipient", s_honest),
    ("Despina: stop → up to HOLD → fraud_confirmed", s_maria),
    ("another customer → same recipient (watchlist)", s_watchlist_repeat),
    ("SHADOW: risky payment goes through", s_shadow),
    ("reads: decisions, timeseries, settings", s_reads),
    ("core stopped", s_core_down),  # last: the core is gone after this
]


def main() -> int:
    results: list[dict[str, str]] = []
    for name, fn in SCENARIOS:
        t0 = time.time()
        try:
            detail, status = fn(), "PASS"
        except Fail as e:
            detail, status = str(e), "FAIL"
        except Exception as e:  # noqa: BLE001 — an unexpected scenario error is also a FAIL
            detail, status = f"{type(e).__name__}: {e}", "FAIL"
            traceback.print_exc(file=sys.stderr)
        results.append({"scenario": name, "status": status, "detail": detail, "seconds": f"{time.time() - t0:.1f}"})
        print(f"[{status}] {name}: {detail}", file=sys.stderr, flush=True)

    out = os.environ.get("E2E_RESULTS")
    if out:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return 0 if all(r["status"] == "PASS" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
