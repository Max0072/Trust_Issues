"""Сквозные сценарии Trust Issues через HTTP демо-банка (как браузер) + проверки в ядре.

Запускается из e2e/run.sh, который поднимает ядро, guard и demo-bank и передаёт адреса и ключи
через окружение. Только стандартная библиотека (urllib), без pytest.

Окружение:
  E2E_CORE_URL, E2E_GUARD_URL, E2E_DEMO_URL — адреса сервисов;
  E2E_READ_KEY, E2E_DATA_KEY, E2E_ADMIN_KEY — ключи ядра;
  E2E_CORE_PGID — группа процессов ядра (сценарий «ядро остановлено» её гасит: guard в режиме
                  GUARD_FAIL_MODE=open пропускает новый платёж без проверки, остановленные не трогает);
  E2E_FIXTURE — путь к control_cases.json образца;
  E2E_RESULTS — куда записать результаты JSON (необязательно).

Код выхода: 0 — все сценарии PASS, 1 — есть FAIL.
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
DEMO = os.environ["E2E_DEMO_URL"].rstrip("/")
READ_KEY = os.environ["E2E_READ_KEY"]
DATA_KEY = os.environ["E2E_DATA_KEY"]
ADMIN_KEY = os.environ["E2E_ADMIN_KEY"]
CORE_PGID = int(os.environ.get("E2E_CORE_PGID", "0") or 0)
FIXTURE = os.environ["E2E_FIXTURE"]
RUN = uuid.uuid4().hex[:6]
TIMEOUT_S = 60.0

STOPPING = ("CHALLENGE", "COOLING_OFF", "HOLD")
RANK = {"ALLOW": 0, "WARN": 1, "CHALLENGE": 2, "COOLING_OFF": 3, "HOLD": 4}


class Fail(Exception):
    """Проверка не прошла: сообщение идёт в таблицу."""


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


def demo(method: str, path: str, body: Any = None) -> Resp:
    """Как браузер: только /api/... демо-банка, без ключей."""
    return http(method, DEMO + path, body)


def core(method: str, path: str, key: str, body: Any = None, params: dict[str, Any] | None = None) -> Resp:
    url = CORE + path
    if params:
        url += "?" + urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
    return http(method, url, body, {"X-API-Key": key, "X-Actor": "e2e"})


def ok(r: Resp, what: str, *codes: int) -> Any:
    codes = codes or (200,)
    if r.status not in codes:
        raise Fail(f"{what}: ожидался {'/'.join(map(str, codes))}, получен {r.brief()}")
    if r.json is None and r.raw:
        raise Fail(f"{what}: ответ не JSON: {r.brief()}")
    return r.json


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise Fail(msg)


# ---------------------------------------------------------------------------
# Запросы платежей
# ---------------------------------------------------------------------------


def _iso(t: datetime) -> str:
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def maria_template() -> dict[str, Any]:
    with open(FIXTURE, encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    for c in cases:
        if c["request"].get("customer_id") == "cust_maria" and c["request"]["payment_id"] == "cc_maria":
            return c["request"]
    raise Fail("в control_cases.json нет контрольного случая Деспины (payment_id cc_maria)")


def request(base: dict[str, Any], payment_id: str, **over: Any) -> dict[str, Any]:
    """Копия запроса с новым payment_id и временем «сейчас» (паузы guard считаются от текущего времени,
    иначе пауза по запросу из образца могла бы уже истечь). Сессия — с тем же сдвигом входа."""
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
    return demo("POST", "/api/bank/v1/payments", req)


def view_of(data: Any) -> dict[str, Any]:
    if isinstance(data, dict) and isinstance(data.get("payment"), dict):
        return data["payment"]
    if not isinstance(data, dict):
        raise Fail(f"ответ по платежу не объект: {data!r}"[:300])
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
        page = ok(demo("GET", "/api/operator/v1/cases?" + urllib.parse.urlencode(q)), "GET cases")
        items = page.get("items") or []
        out += [c for c in items if c.get("payment_id") == payment_id]
        offset += len(items)
        total = page.get("total")
        if not items or (isinstance(total, int) and offset >= total) or len(items) < 200:
            return out


def open_cases(payment_id: str) -> list[dict[str, Any]]:
    return [c for c in cases_for(payment_id) if c.get("status") != "RESOLVED"]


def resolve(case_id: str, decision: str, comment: str) -> dict[str, Any]:
    ok(demo("POST", f"/api/operator/v1/cases/{case_id}/assign", {}), f"assign {case_id}")
    return ok(demo("POST", f"/api/operator/v1/cases/{case_id}/resolve",
                   {"decision": decision, "comment": comment}), f"resolve {case_id} {decision}")


# ---------------------------------------------------------------------------
# Сценарии
# ---------------------------------------------------------------------------

STATE: dict[str, Any] = {}


def s_bank_init() -> str:
    """Пустой сервис → инициализация из базы банка → платежи. Ядро стартовало с пустой историей клиентов
    (bootstrap --no-serving) и само забрало выгрузку demo-bank (TI_BANK_URL); банк видит, когда её забрали.
    Повтор с теми же данными — UNCHANGED, без новой версии. Затем платёж по шаблону «Usual payment» из данных
    клиента банка проходит."""
    notes: list[str] = []
    src = ok(core("GET", "/v1/serving/sources/bank", READ_KEY), "GET /v1/serving/sources/bank")
    init = src.get("init") or {}
    expect(src.get("configured") is True, f"источник банка не настроен: {src!r}"[:300])
    expect(init.get("trigger") == "startup" and init.get("status") == "COMMITTED",
           f"инициализация при старте: {init!r}"[:300])
    expect(src.get("history_loaded") is True, "история клиентов не загружена")
    dataset_id, fp = init.get("dataset_id"), init.get("fingerprint")
    notes.append(f"при старте: {init['status']} {dataset_id}, клиентов {(init.get('rows') or {}).get('customers')}")

    st = ok(core("GET", "/v1/status", READ_KEY), "GET /v1/status")
    serving = (st.get("datasets") or {}).get("SERVING") or []
    expect(serving == [dataset_id], f"SERVING-версии: {serving}, ожидалась одна {dataset_id}")
    expect((st.get("history") or {}).get("customers", 0) > 0, f"история движка пуста: {st.get('history')!r}")

    sync = ok(demo("GET", "/demo/sync"), "GET /demo/sync")
    total = ok(demo("GET", "/demo/config"), "GET /demo/config").get("customers_total")
    expect(sync.get("loaded_at") and sync.get("fingerprint") == fp and sync.get("customers") == total,
           f"банк не видит, что сервис забрал выгрузку: {sync!r} (клиентов {total})"[:300])
    notes.append(f"банк: Service loaded {sync['customers']} customers")

    again = ok(core("POST", "/v1/serving/sources/bank/datasets", DATA_KEY), "POST /v1/serving/sources/bank/datasets")
    expect(again.get("status") == "UNCHANGED" and again.get("dataset_id") == dataset_id, f"повтор: {again!r}"[:300])
    st2 = ok(core("GET", "/v1/status", READ_KEY), "GET /v1/status")
    expect((st2.get("datasets") or {}).get("SERVING") == serving, "повтор с теми же данными создал версию")
    notes.append("повтор → UNCHANGED, версий не прибавилось")

    # платёж по шаблону из данных клиента банка
    cid = ok(demo("GET", "/demo/config"), "GET /demo/config").get("default_customer")
    prof = ok(demo("GET", f"/demo/customers/{cid}"), f"GET /demo/customers/{cid}")
    tpl = next((x for x in prof.get("templates") or [] if x.get("key") == "usual"), None)
    expect(bool(tpl and tpl.get("available")), f"шаблон usual недоступен у {cid}: {tpl!r}"[:300])
    f = tpl["form"]
    now = datetime.now(timezone.utc).replace(microsecond=0)
    p = pid("bank_usual")
    req = {"payment_id": p, "customer_id": cid, "debtor_account_id": prof["account"]["account_id"],
           "amount": f["amount"], "currency": "EUR", "creditor_iban": f["iban"], "creditor_name": f["name"],
           "remittance_info": f["ref"] or None, "payment_type": f["type"], "vop_result": f["vop"],
           "vop_overridden": False, "channel": "MOBILE", "device_id": prof["device_id"],
           "session": {"session_id": f"ses_{p}", "login_at": _iso(now - timedelta(minutes=3)),
                       "payee_added_in_session": False, "iban_pasted": False, "on_active_call": False},
           "requested_at": _iso(now), "mode": "LIVE"}
    v = view_of(ok(pay(req), "POST payments (usual из данных банка)"))
    note = short(v)
    if v.get("applied_action") == "WARN" and not v.get("passes"):
        v = view_of(ok(demo("POST", f"/api/bank/v1/payments/{p}/confirm"), "confirm WARN"))
        note += f" → confirm → status={v.get('status')}"
    expect(v.get("passes") is True, f"обычный платёж клиента банка не проходит: {note}")
    notes.append(f"{cid} → {f['name']} {f['amount']}: {note}")
    return "; ".join(notes)


def s_honest() -> str:
    """Честный платёж привычному получателю: Деспина, 55 EUR аптеке из своей истории, своё устройство."""
    req = request(maria_template(), pid("honest"), amount=55.0,
                  creditor_iban="CY31002001280000000000000110", creditor_name="Pharmacy Kyriakou",
                  payment_type="SEPA_CT", device_id="dev_maria",
                  session={"payee_added_in_session": False, "iban_pasted": False, "on_active_call": None})
    v = view_of(ok(pay(req), "POST payments (честный)"))
    note = short(v)
    if v.get("applied_action") == "WARN" and not v.get("passes"):
        v = view_of(ok(demo("POST", f"/api/bank/v1/payments/{req['payment_id']}/confirm"), "confirm WARN"))
        note += f" → confirm → status={v.get('status')}"
    expect(v.get("applied_action") in ("ALLOW", "WARN"), f"платёж остановлен: {note}")
    expect(v.get("passes") is True, f"платёж не проходит: {note}")
    ex = v.get("execution") or {}
    expect(ex.get("status") == "SIMULATED", f"исполнение банка не SIMULATED: {ex!r} ({note})")
    return f"{note} execution={ex.get('status')}"


def alarming_answers(v: dict[str, Any]) -> list[dict[str, Any]]:
    """Ответы на вопросы платежа: тревожный вариант, где он есть (по конфигурации решений ядра —
    клиенту пометка не видна), иначе первый. Ответы только повышают решение."""
    cfg = ok(core("GET", "/v1/settings/decision-config", READ_KEY), "GET /v1/settings/decision-config")
    ch = cfg.get("challenge") or {}
    show = v.get("show") or {}
    flow = show.get("flow_id") or ch.get("default_flow")
    alarm = {q.get("question_id"): [o.get("code") for o in q.get("answers") or [] if o.get("alarming")]
             for q in (ch.get("flows") or {}).get(flow) or []}
    questions = show.get("questions") or []
    expect(bool(questions), f"CHALLENGE без вопросов: {short(v)}")
    now = _iso(datetime.now(timezone.utc))
    return [{"question_id": q["question_id"], "value": (alarm.get(q["question_id"]) or q["options"])[0],
             "answered_at": now} for q in questions]


def s_maria() -> str:
    """Контрольный случай Деспины → остановлен (любое останавливающее действие) → по фактическому
    состоянию до HOLD → оператор fraud_confirmed → метка и watchlist в ядре.

    CHALLENGE — тревожные ответы (повышают до HOLD, кейс ALARMING_ANSWER); COOLING_OFF — «ускорить»
    (кейс REVIEW_REQUEST) → оператор hold; HOLD — «ускорить» отклоняется (409), кейс уже в очереди."""
    req = request(maria_template(), pid("maria"))
    STATE["maria_req"] = req
    p = req["payment_id"]
    v = view_of(ok(pay(req), "POST payments (Деспина)"))
    notes = [short(v)]
    expect(v.get("applied_action") in STOPPING, f"ожидалось останавливающее действие: {notes[0]}")

    def stopped(v: dict[str, Any], when: str) -> None:
        expect(v.get("passes") is False, f"{when}: остановленный платёж проходит: {short(v)}")
        expect("execution" not in v, f"{when}: банк начал исполнение: {v.get('execution')!r}")

    stopped(v, "после решения")
    for _ in range(4):  # CHALLENGE → HOLD или COOLING_OFF → HOLD; больше шагов не бывает
        act = v.get("applied_action")
        if act == "HOLD":
            break
        if act == "CHALLENGE":
            expect(v.get("can_answer") is True, f"CHALLENGE, но ответы не принимаются: {short(v)}")
            answers = alarming_answers(v)
            v = view_of(ok(demo("POST", f"/api/bank/v1/payments/{p}/answers", {"answers": answers}), "answers"))
            stopped(v, "после ответов")
            expect(RANK.get(v.get("applied_action"), -1) >= RANK["CHALLENGE"], f"ответы понизили решение: {short(v)}")
            notes.append(f"тревожные ответы ({','.join(a['value'] for a in answers)}) → {v.get('applied_action')}")
        elif act == "COOLING_OFF":
            data = ok(demo("POST", f"/api/bank/v1/payments/{p}/review-request"), "review-request")
            review_id = data.get("case_id")
            expect(bool(review_id), f"review-request без case_id: {data!r}")
            kinds = {c["case_id"]: c.get("kind") for c in open_cases(p)}
            expect(kinds.get(review_id) == "REVIEW_REQUEST", f"кейс {review_id} не REVIEW_REQUEST в очереди: {kinds}")
            r1 = resolve(review_id, "hold", "e2e: задержать до проверки")
            expect((r1.get("case") or {}).get("status") == "RESOLVED", f"кейс hold не решён: {r1.get('case')!r}"[:300])
            v = view_of(ok(demo("GET", f"/api/bank/v1/payments/{p}"), "GET payment после hold"))
            stopped(v, "после hold")
            notes.append(f"ускорить → кейс {review_id} REVIEW_REQUEST → hold → {v.get('applied_action')}")
        else:
            raise Fail(f"неожиданное состояние: {short(v)}")
    expect(v.get("applied_action") == "HOLD", f"платёж не дошёл до HOLD: {short(v)}")

    rr = demo("POST", f"/api/bank/v1/payments/{p}/review-request")
    expect(rr.status == 409, f"review-request в HOLD: ожидался 409, {rr.brief(200)}")
    queue = [c for c in open_cases(p) if c.get("kind") in ("PAYMENT_HOLD", "ALARMING_ANSWER")]
    expect(bool(queue), f"платёж в HOLD, но кейса оператора в очереди нет: {[c.get('kind') for c in cases_for(p)]}")
    fraud_case = queue[0]["case_id"]
    notes.append(f"HOLD: ускорить → 409, кейс {fraud_case} {queue[0].get('kind')}")
    r2 = resolve(fraud_case, "fraud_confirmed", "e2e: мошенничество подтверждено")
    sent = r2.get("sent") or {}
    expect(sent.get("label") == "FRAUD", f"метка FRAUD не ушла в ядро: sent={sent!r} undelivered={r2.get('undelivered')!r}")
    expect(sent.get("watchlist") is True, f"watchlist не ушёл в ядро: sent={sent!r} undelivered={r2.get('undelivered')!r}")
    v = view_of(ok(demo("GET", f"/api/bank/v1/payments/{p}"), "GET payment после fraud_confirmed"))
    expect(v.get("status") == "REJECTED" and v.get("passes") is False, f"после fraud_confirmed: {short(v)}")
    notes.append(f"fraud_confirmed ({fraud_case}) → {v.get('status')}, label=FRAUD")
    STATE["fraud_case"] = fraud_case

    # Ядро: запись watchlist по этому кейсу
    wl = ok(core("GET", "/v1/serving/watchlist", READ_KEY), "GET /v1/serving/watchlist")
    entries = [e for e in wl.get("items") or [] if e.get("case_id") == fraud_case and e.get("active", True)]
    expect(bool(entries), f"в watchlist нет активной записи по кейсу {fraud_case}: "
                          f"{[(e.get('case_id'), e.get('subject_type')) for e in wl.get('items') or []]}")
    notes.append(f"watchlist {entries[0].get('entry_id')} ({entries[0].get('subject_type')})")

    # Ядро: аудит и цепочка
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
    expect(not missing, f"в аудите нет событий {missing}; есть {actions}")
    ver = ok(core("GET", "/v1/audit/verify", ADMIN_KEY), "GET /v1/audit/verify")
    expect(ver.get("ok") is True, f"цепочка аудита повреждена: {ver!r}"[:300])
    notes.append(f"audit {sum(actions.values())} событий ({', '.join(f'{k}:{n}' for k, n in sorted(actions.items()))}), "
                 f"verify ok checked={ver.get('checked')}")
    return "; ".join(notes)


def s_watchlist_repeat() -> str:
    """Тот же получатель, другой клиент (Андреас, своё устройство, без сигналов сессии) → HOLD по watchlist."""
    base = STATE.get("maria_req") or request(maria_template(), "x")
    req = request(base, pid("wl_repeat"), customer_id="cust_andreas", debtor_account_id="acc_andreas_biz",
                  amount=2000.0, payment_type="SEPA_CT", device_id="dev_andreas",
                  session={"payee_added_in_session": True, "iban_pasted": False, "on_active_call": None})
    v = view_of(ok(pay(req), "POST payments (повтор на получателя из watchlist)"))
    note = short(v)
    expect(v.get("applied_action") == "HOLD", f"ожидался HOLD по watchlist: {note}")
    expect(v.get("passes") is False, f"платёж проходит: {note}")
    codes = [str(r.get("code")) for r in (v.get("show") or {}).get("reasons") or []]
    hint = "" if any("WATCHLIST" in c.upper() for c in codes) else " (кода WATCHLIST среди причин нет)"
    return note + hint


def s_shadow() -> str:
    """SHADOW: тот же рискованный платёж → decision высокий, applied_action ALLOW, проходит, без состояния."""
    r = core("PUT", "/v1/settings/mode", ADMIN_KEY, {"mode": "SHADOW", "reason": "e2e: тень"})
    ok(r, "PUT /v1/settings/mode SHADOW")
    m = ok(core("GET", "/v1/settings/mode", READ_KEY), "GET /v1/settings/mode")
    expect(m.get("mode") == "SHADOW", f"режим не SHADOW: {m!r}"[:300])
    req = request(STATE.get("maria_req") or maria_template(), pid("shadow"))
    v = view_of(ok(pay(req), "POST payments (SHADOW)"))
    note = short(v)
    expect(v.get("decision") in STOPPING, f"решение ядра не высокое: {note}")
    expect(v.get("applied_action") == "ALLOW", f"applied_action не ALLOW: {note}")
    expect(v.get("mode") == "SHADOW", f"mode не SHADOW: {note}")
    expect(v.get("passes") is True, f"платёж не проходит: {note}")
    expect(v.get("status") == "ALLOWED", f"guard завёл состояние остановки: {note}")
    expect(not cases_for(req["payment_id"]), "в SHADOW у платежа появился кейс")
    g = demo("GET", f"/api/bank/v1/payments/{req['payment_id']}")
    expect(g.status == 404, f"guard хранит состояние ALLOW-платежа: {g.brief(200)}")
    rec = ok(core("GET", "/v1/serving/decisions", READ_KEY, params={"payment_id": req["payment_id"]}), "GET /v1/serving/decisions")
    items = rec.get("items") or []
    expect(bool(items), "в журнале ядра нет решения SHADOW-платежа")
    d = items[0].get("decision") or {}  # запись журнала: решение — во вложенном decision
    expect(d.get("mode") == "SHADOW" and d.get("applied_action") == "ALLOW",
           f"журнал ядра: mode={d.get('mode')} applied={d.get('applied_action')}")
    ex = (v.get("execution") or {}).get("status")
    return f"{note} execution={ex}; журнал: mode=SHADOW applied=ALLOW"


def s_reads() -> str:
    """Маршруты чтения ядра ключом чтения."""
    out = []
    d = ok(core("GET", "/v1/serving/decisions", READ_KEY, params={"limit": 50}), "GET /v1/serving/decisions")
    expect(len(d.get("items") or []) > 0, "GET /v1/serving/decisions: пусто")
    out.append(f"decisions={len(d['items'])}")
    ts = ok(core("GET", "/v1/monitoring/timeseries", READ_KEY), "GET /v1/monitoring/timeseries")
    out.append(f"timeseries: {sorted(ts)[:6] if isinstance(ts, dict) else type(ts).__name__}")
    st = ok(core("GET", "/v1/settings", READ_KEY), "GET /v1/settings")
    expect(bool(st), "GET /v1/settings: пустой ответ")
    out.append(f"settings: {sorted(st)[:6] if isinstance(st, dict) else type(st).__name__}")
    return "; ".join(out)


DOWN_STATES = ("core_unavailable", "core_not_ready", "core_timeout")


def s_core_down() -> str:
    """Ядро остановлено → guard (GUARD_FAIL_MODE=open) не останавливает банк: новый платёж проходит без
    проверки (PASSED_UNSCREENED), банк его исполняет, счётчик в /healthz guard растёт, оператор видит его
    в списке «пропущено без проверки», кейса нет. Ранее остановленный платёж при остановленном ядре
    не проходит: ответы — 503, подтверждение — 409, состояние и сроки прежние."""
    expect(CORE_PGID > 0, "E2E_CORE_PGID не задан: нечем остановить ядро")
    notes: list[str] = []

    # Остановленный платёж — пока ядро живо (предыдущий сценарий оставил SHADOW)
    ok(core("PUT", "/v1/settings/mode", ADMIN_KEY, {"mode": "LIVE", "reason": "e2e: обратно в LIVE"}),
       "PUT /v1/settings/mode LIVE")
    stopped_req = request(maria_template(), pid("core_down_stopped"))
    sv = view_of(ok(pay(stopped_req), "POST payments (до остановки ядра)"))
    expect(sv.get("applied_action") in STOPPING and sv.get("passes") is False,
           f"платёж Деспины должен быть остановлен: {short(sv)}")
    sp = stopped_req["payment_id"]
    hz0 = ok(demo("GET", "/api/healthz"), "GET /api/healthz до остановки")
    n0 = int(hz0.get("unscreened_since_start") or 0)

    try:
        os.killpg(CORE_PGID, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.time() + 20
    while time.time() < deadline:
        try:
            urllib.request.urlopen(CORE + "/healthz", timeout=1)
        except Exception:  # noqa: BLE001 — любое отсутствие ответа = ядро лежит
            break
        time.sleep(0.3)
    else:
        raise Fail("ядро не остановилось за 20 с")

    # Новый платёж: проходит без проверки и исполняется банком
    req = request(maria_template(), pid("core_down"), amount=55.0,
                  creditor_iban="CY31002001280000000000000110", creditor_name="Pharmacy Kyriakou",
                  payment_type="SEPA_CT", device_id="dev_maria",
                  session={"payee_added_in_session": False, "iban_pasted": False, "on_active_call": None})
    t0 = time.time()
    v = view_of(ok(pay(req), "POST payments при остановленном ядре"))
    took = time.time() - t0
    expect(v.get("status") == "PASSED_UNSCREENED", f"ожидался PASSED_UNSCREENED: {short(v)}")
    expect(v.get("passes") is True, f"платёж не прошёл без ядра: {short(v)}")
    expect(v.get("unscreened_reason") in DOWN_STATES, f"unscreened_reason: {v.get('unscreened_reason')!r}")
    expect(v.get("decision") is None and v.get("decision_id") is None, f"решение ядра без ядра: {short(v)}")
    ex = (v.get("execution") or {}).get("status")
    expect(ex == "SIMULATED", f"банк не исполнил пропущенный платёж: execution={v.get('execution')!r}")
    exr = http("GET", f"{DEMO}/bank/payments/{req['payment_id']}/execution")
    expect(exr.status == 200 and (exr.json or {}).get("status") == "SIMULATED", f"исполнение: {exr.brief(200)}")
    notes.append(f"новый платёж → {v.get('status')} ({v.get('unscreened_reason')}) за {took:.1f} с, execution={ex}")

    hz = ok(demo("GET", "/api/healthz"), "GET /api/healthz после остановки")
    expect(int(hz.get("unscreened_since_start") or 0) == n0 + 1,
           f"счётчик пропущенных: было {n0}, стало {hz.get('unscreened_since_start')!r}")
    expect((hz.get("core_link") or {}).get("state") in DOWN_STATES, f"core_link: {hz.get('core_link')!r}")
    listed = ok(demo("GET", "/api/operator/v1/payments/unscreened?limit=200"), "GET unscreened")
    item = next((i for i in listed.get("items") or [] if i.get("payment_id") == req["payment_id"]), None)
    expect(item is not None, "пропущенного платежа нет в списке оператора")
    expect(item.get("outcome_not_sent") and item.get("undelivered") is not True,
           f"исход ядру не должен отправляться (ядро платёж не видело): {item!r}"[:300])
    expect(not cases_for(req["payment_id"]), "пропущенный без проверки платёж создал кейс")
    notes.append(f"healthz: unscreened {n0}→{hz.get('unscreened_since_start')}, core_link={hz['core_link']['state']}; "
                 f"в списке оператора, исход ядру не отправляется, кейса нет")

    # Ранее остановленный платёж: не проходит
    if sv.get("can_answer"):
        qs = (sv.get("show") or {}).get("questions") or []
        answers = [{"question_id": q["question_id"], "value": q["options"][0],
                    "answered_at": _iso(datetime.now(timezone.utc))} for q in qs]
        ra = demo("POST", f"/api/bank/v1/payments/{sp}/answers", {"answers": answers})
        expect(ra.status == 503, f"ответы при остановленном ядре: ожидался 503, {ra.brief(200)}")
    rc = demo("POST", f"/api/bank/v1/payments/{sp}/confirm")
    expect(rc.status == 409, f"подтверждение остановленного платежа без ядра: ожидался 409, {rc.brief(200)}")
    again = view_of(ok(pay(stopped_req), "повтор POST остановленного платежа"))
    now_v = view_of(ok(demo("GET", f"/api/bank/v1/payments/{sp}"), "GET остановленного платежа"))
    for w in (again, now_v):
        expect(w.get("passes") is False and w.get("status") == sv.get("status"),
               f"остановленный платёж изменился без ядра: было {short(sv)}, стало {short(w)}")
        expect("execution" not in w, f"банк начал исполнение остановленного платежа: {w.get('execution')!r}")
    expect(http("GET", f"{DEMO}/bank/payments/{sp}/execution").status == 404, "у остановленного платежа есть исполнение")
    notes.append(f"остановленный ({sv.get('status')}): ответы 503 / confirm {rc.status}, остался {now_v.get('status')}")
    return "; ".join(notes)


SCENARIOS: list[tuple[str, Callable[[], str]]] = [
    ("пустой сервис → инициализация из базы банка → платёж", s_bank_init),  # первым: сервис стартовал пустым
    ("честный платёж привычному получателю", s_honest),
    ("Деспина: остановка → до HOLD → fraud_confirmed", s_maria),
    ("другой клиент → тот же получатель (watchlist)", s_watchlist_repeat),
    ("SHADOW: рискованный платёж проходит", s_shadow),
    ("чтение: decisions, timeseries, settings", s_reads),
    ("ядро остановлено", s_core_down),  # последним: дальше ядра нет
]


def main() -> int:
    results: list[dict[str, str]] = []
    for name, fn in SCENARIOS:
        t0 = time.time()
        try:
            detail, status = fn(), "PASS"
        except Fail as e:
            detail, status = str(e), "FAIL"
        except Exception as e:  # noqa: BLE001 — неожиданная ошибка сценария тоже FAIL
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
