"""Second-wave review findings: on the old code every test failed.

SHADOW and the online history, subject erasure (resumption, decisions do not wait, watchlist after erasure),
configuration PUT (checks and conditional write), service mode TTL, key and source in the watchlist
audit, training run author, outcomes without models, supplier hashes in events.
"""

from __future__ import annotations

import threading
import time
from datetime import timedelta
from typing import Any, Iterator

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient

from ti import audit
from ti.api import create_app, pipeline
from ti.api.pipeline import DecisionEngine, Settings
from ti.api.service import AuthConfig
from ti.contracts import DecisionMode, PaymentAction, PaymentRequest, paths, read_decision_log

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, IBAN_KEY, control_requests

MARIA = "maria_safe_account"  # CHALLENGE on the sample (stopped)
CUSTOMER = "cust_maria"


def req(case: str = MARIA, **upd: object) -> dict:
    return {**control_requests()[case], **upd}


@pytest.fixture
def c(released: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(released, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))) as client:
        yield client


def _events(c: TestClient, action: str) -> list[dict[str, Any]]:
    r = c.get("/v1/audit", headers=ADMIN, params={"limit": 1000, "event": action})
    assert r.status_code == 200, r.text
    return r.json()["items"]


# --- 1. SHADOW: online history by applied_action ------------------------------------------


def test_shadow_stopped_payment_enters_history_as_allow(released: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """In SHADOW the bank executes the payment at once; the online history used to get ``decision`` (CHALLENGE)
    and treat the payment as stopped — velocity and «new payee» features diverged from offline."""
    eng = DecisionEngine.load(released, log_decisions=False)
    eng.service_mode = lambda: DecisionMode.SHADOW
    seen: list[Any] = []
    orig = eng.store.record_decision

    def spy(request: PaymentRequest, decision: Any) -> None:
        seen.append(decision)
        orig(request, decision)

    monkeypatch.setattr(eng.store, "record_decision", spy)
    rec = eng.decide_record(PaymentRequest.model_validate(req(payment_id="pay_shadow_hist")))
    assert rec.decision.decision != PaymentAction.ALLOW and rec.decision.applied_action == PaymentAction.ALLOW
    assert seen[-1].decision == PaymentAction.ALLOW  # the history holds what was applied


def test_shadow_outcome_known_at_is_requested_at(released: Settings, monkeypatch: pytest.MonkeyPatch,
                                                 tmp_path: Any) -> None:
    """Outcome of a payment stopped only «on paper» (SHADOW): known_at = requested_at, as for ALLOW."""
    eng = DecisionEngine.load(released, log_decisions=False)
    eng.service_mode = lambda: DecisionMode.SHADOW
    rec = eng.decide_record(PaymentRequest.model_validate(req(payment_id="pay_shadow_out")))
    got: dict[str, Any] = {}

    def capture(events_dir: Any, request: Any, outcome: Any, *, known_at: Any, **_: Any) -> None:
        got["known_at"] = known_at

    monkeypatch.setattr(pipeline, "write_outcome_events", capture)
    later = rec.request.requested_at + timedelta(hours=5)
    eng.record_outcome("pay_shadow_out", "EXECUTED", later, events_dir=tmp_path / "ev",
                       outcomes=pipeline.OutcomeLog(tmp_path / "ev"))
    assert got["known_at"] == rec.request.requested_at


def test_applied_decision() -> None:
    d = pipeline.applied_decision
    from ti.contracts import Decision

    base = Decision.model_validate({"decision_id": "dec_1", "payment_id": "p", "decision": "HOLD", "risk_score": 0.9,
                                    "action": {"type": "HOLD"}, "model_version": "m", "mode": "SHADOW"})
    assert d(base).decision == PaymentAction.ALLOW
    live = base.model_copy(update={"mode": DecisionMode.LIVE, "applied_action": PaymentAction.HOLD})
    assert d(live) is live


# --- 2. outcome without models -------------------------------------------------------------


def test_outcome_recorded_without_models(c: TestClient, released: Settings) -> None:
    """Models failed to load — the outcome is still written to events (previously 503 / lost outcome)."""
    d = c.post("/v1/serving/decisions", json=req("andreas_usual_supplier", payment_id="pay_out_nm"), headers=DATA).json()
    svc = c.app.state.service  # type: ignore[attr-defined]
    svc._set_not_ready(pipeline.NotReady(pipeline.NotReady.LOAD_FAILED, "test"), svc._loaded_key)
    assert d["payment_id"] == "pay_out_nm"
    at = req("andreas_usual_supplier")["requested_at"]
    r = c.post("/v1/serving/payments/pay_out_nm/outcome", json={"outcome": "EXECUTED", "occurred_at": at}, headers=DATA)
    assert r.status_code == 200, r.text
    assert r.json()["history"] == "unchanged"  # no online store — events only
    assert list((paths.events_dir(released.data_root) / "payments").glob("*.parquet"))


def test_outcome_events_have_supplier_hashes(tmp_path: Any) -> None:
    """The order row in events lost supplier_id_hash / supplier_name_hash: offline supplier_* features
    did not see the supplier that online saw."""
    from ti.contracts import PaymentOutcome, redact_payment_request

    r = PaymentRequest.model_validate(req("andreas_usual_supplier", supplier_tin="CY10000000X"))
    pipeline.write_outcome_events(tmp_path, r, PaymentOutcome.EXECUTED, known_at=r.requested_at,
                                  amount_eur=float(r.amount), iban_hash_key=IBAN_KEY)
    files = sorted((tmp_path / "payments").glob("*.parquet"))
    row = pq.read_table(files[-1]).to_pylist()[0]
    exp = redact_payment_request(r, IBAN_KEY)
    assert row["supplier_id_hash"] == exp.supplier_id_hash and row["supplier_id_hash"]
    assert row["supplier_name_hash"] == exp.supplier_name_hash


# --- 3–5. subject erasure ------------------------------------------------------------------


def _wrap_features(monkeypatch: pytest.MonkeyPatch, before: Any) -> None:
    orig = pipeline._eraser_features

    def wrapped(s: Settings) -> Any:
        e = orig(s)

        def erase(ctx: Any) -> Any:
            if not ctx.dry_run:  # plan (dry_run) runs before the list is saved; failure midway through the changes
                before()
            return e.erase(ctx)

        return audit.Eraser(owner=e.owner, erase=erase)

    monkeypatch.setattr(pipeline, "_eraser_features", wrapped)


def test_erase_resumes_with_saved_ids(c: TestClient, released: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Failure midway: the datasets are already anonymized, the customer's identifiers can no longer be found
    there. Before, a retry searched for them again and left the customer in features/log; now — the saved list
    and the same erasure_id; on completion the record is removed, the audit has the plan and the result."""
    c.post("/v1/serving/decisions", json=req(payment_id="pay_before_erase"), headers=DATA)
    calls = {"n": 0}

    def fail_once() -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("disk full")

    _wrap_features(monkeypatch, fail_once)
    svc = c.app.state.service  # type: ignore[attr-defined]
    with pytest.raises(OSError):
        svc.erase_subject(CUSTOMER, actor="dpo")
    subj = audit.Pseudonymizer(IBAN_KEY)(CUSTOMER)
    pending = svc.storage.state.get(pipeline.ERASE_PENDING_KEY)
    assert subj in pending and pending[subj]["ids"]
    eid = pending[subj]["erasure_id"]

    rep = svc.erase_subject(CUSTOMER, actor="dpo")
    assert rep.resumed and rep.erasure_id == eid
    assert subj not in (svc.storage.state.get(pipeline.ERASE_PENDING_KEY) or {})
    assert c.get("/v1/serving/decisions", headers=DATA, params={"customer_id": CUSTOMER}).json()["items"] == []
    phases = [(e["detail"]["phase"], e["detail"]["resumed"]) for e in _events(c, "erase")]
    assert phases == [("plan", False), ("plan", True), ("done", True)]
    hist = svc.storage.state.get(pipeline.ERASURES_KEY)[subj]
    assert [h["erasure_id"] for h in hist] == [eid]  # no duplicates


def test_decisions_do_not_wait_for_erase(c: TestClient, released: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """Erasure used to hold the decision lock for the whole file rewrite. A decision made
    during the erasure is cleaned out of the log at the end."""
    started, release = threading.Event(), threading.Event()

    def hold() -> None:
        started.set()
        assert release.wait(60)

    _wrap_features(monkeypatch, hold)
    svc = c.app.state.service  # type: ignore[attr-defined]
    out: list[Any] = []
    th = threading.Thread(target=lambda: out.append(svc.erase_subject(CUSTOMER, actor="dpo")), daemon=True)
    th.start()
    try:
        assert started.wait(60)
        res: list[Any] = []
        t2 = threading.Thread(target=lambda: res.append(
            svc.engine.decide_record(PaymentRequest.model_validate(req(payment_id="pay_during_erase")))), daemon=True)
        t2.start()
        t2.join(30)
        assert res, "decision waited for the erasure to finish"
    finally:
        release.set()
        th.join(120)
    assert out and out[0].changed
    log = read_decision_log(paths.decision_log_dir(released.data_root))
    assert not any(r.request.customer_id == CUSTOMER for r in log)


def test_watchlist_survives_erase(c: TestClient) -> None:
    """Erasing a customer anonymized the subject_id of the watchlist entry — the entry stopped firing,
    and re-adding it created a duplicate."""
    acc = req()["debtor_account_id"]
    r = c.post("/v1/serving/watchlist", json={"account_id": acc, "source": "GUARD_OPERATOR"}, headers=DATA)
    assert r.status_code == 201, r.text
    entry_id = r.json()["entry"]["entry_id"]
    assert c.post(f"/v1/serving/subjects/{CUSTOMER}/erase", headers=ADMIN).status_code == 200
    again = c.post("/v1/serving/watchlist", json={"account_id": acc, "source": "GUARD_OPERATOR"}, headers=DATA)
    assert again.status_code == 200 and again.json()["created"] is False
    assert again.json()["entry"]["entry_id"] == entry_id
    svc = c.app.state.service  # type: ignore[attr-defined]
    assert svc.watchlist.index().match(iban_hash=None, account_id=acc) is not None


def test_watchlist_index_matches_by_alias() -> None:
    from datetime import datetime, timezone

    from ti import watchlist as wl
    from ti.contracts import WatchlistEntry

    alias = audit.Pseudonymizer(IBAN_KEY)
    e = WatchlistEntry(entry_id="wl_1", subject_type="ACCOUNT", subject_id=alias("acc_1"), source="x",
                       created_at=datetime(2026, 11, 1, tzinfo=timezone.utc), created_by="t")
    assert wl.WatchlistIndex([e]).match(iban_hash=None, account_id="acc_1") is None
    assert wl.WatchlistIndex([e], alias=alias).match(iban_hash=None, account_id="acc_1") is e


# --- 6. watchlist audit: key and source; key role on all routes ----------------------------------


def test_watchlist_audit_records_key_and_source(c: TestClient) -> None:
    r = c.post("/v1/serving/watchlist", json={"account_id": "acc_wl_key", "source": "GUARD_OPERATOR"},
               headers={**ADMIN, "X-Actor": "bob"})
    assert r.status_code == 201, r.text
    ev = [e for e in _events(c, "watchlist") if e["detail"]["op"] == "add"][-1]
    assert ev["detail"]["key"] == "admin" and ev["detail"]["source"] == "GUARD_OPERATOR"


def test_caller_role_is_key_scope(c: TestClient) -> None:
    """The role in the audit is the scope of the request key (previously the route level: an admin key on a data
    route was recorded as data)."""
    r = c.post("/v1/serving/labels", json={"labels": [
        {"subject_type": "ACCOUNT", "subject_id": "acc_student_mule", "label": "MULE", "source": "ANALYST",
         "event_time": "2026-11-18T00:00:00Z", "known_at": "2026-11-28T10:00:00Z"}]},
        headers={**ADMIN, "X-Actor": "carol"})
    assert r.status_code == 201, r.text
    assert _events(c, "labels")[-1]["actor"] == "admin:carol"


# --- 9. configuration PUT -------------------------------------------------------------------


def test_put_config_runs_same_checks_as_patch(c: TestClient) -> None:
    cfg = c.get("/v1/settings/decision-config", headers=ADMIN).json()
    bad = {**cfg, "segments": [dict(s) for s in cfg["segments"]]}
    seg = dict(bad["segments"][0])
    b = dict(seg["budgets"])
    b["cooling_off_or_above"] = b["challenge_or_above"] + 0.05
    seg["budgets"] = b
    bad["segments"][0] = seg
    r = c.put("/v1/settings/decision-config", json=bad, headers=ADMIN)
    assert r.status_code == 422 and r.json()["error"] == "invalid_setting"
    assert any("budgets.cooling_off_or_above" in e["path"] for e in r.json()["errors"])
    assert c.get("/v1/settings/decision-config", headers=ADMIN).json()["version"] == cfg["version"]


def test_put_config_base_version_conflict(c: TestClient) -> None:
    cfg = c.get("/v1/settings/decision-config", headers=ADMIN).json()
    first = c.put("/v1/settings/decision-config", json=cfg, params={"base_version": cfg["version"]}, headers=ADMIN)
    assert first.status_code == 200, first.text
    stale = c.put("/v1/settings/decision-config", json=cfg, params={"base_version": cfg["version"]}, headers=ADMIN)
    assert stale.status_code == 409 and stale.json()["error"] == "version_conflict"
    assert stale.json()["active_version"] == first.json()["config"]["version"]


def test_config_conditional_write_inside_registry_transaction(released: Settings,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """Another process changed the active version between the pre-check and the write → ConfigVersionConflict
    (checked inside the registry transaction), not a silent overwrite of someone else's edit."""
    from ti import registry

    cfg = pipeline.active_decision_config(released)
    assert cfg is not None
    old_rel = registry.active_release(pipeline.storage(released).registry)
    other = pipeline.run_put_decision_config(cfg, released, actor="other")  # «another process»
    monkeypatch.setattr(registry, "active_release", lambda reg: old_rel)  # the pre-check sees the previous version
    with pytest.raises(pipeline.ConfigVersionConflict):
        pipeline.run_put_decision_config(cfg, released, actor="me", base_version=cfg.version)
    assert pipeline.storage(released).registry.load().active_decision_config == other.version


# --- 11. service mode: short TTL -------------------------------------------------------------


def test_service_mode_follows_storage_after_ttl(c: TestClient, released: Settings) -> None:
    """A mode changed by another instance used to stay unseen until restart."""
    svc = c.app.state.service  # type: ignore[attr-defined]
    assert svc.mode.mode == DecisionMode.LIVE
    pipeline.set_service_mode(released, DecisionMode.SHADOW, actor="admin:other", reason="another instance")
    assert svc.mode.mode == DecisionMode.LIVE  # within the TTL — from memory
    svc._mode_at = time.monotonic() - svc.MODE_TTL_S - 1
    assert svc.mode.mode == DecisionMode.SHADOW
    d = c.post("/v1/serving/decisions", json=req(payment_id="pay_after_ttl"), headers=DATA).json()
    assert d["mode"] == "SHADOW" and d["applied_action"] == "ALLOW"


# --- training run: number and author --------------------------------------------------------


def test_training_run_number_not_overwritten(released: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    """A number taken by another process between next_id and the write used to be overwritten."""
    from ti.contracts import TrainingRun, TrainingRunStatus

    st = pipeline.storage(released).training_runs
    taken = st.next_id()
    real_next = st.next_id
    calls = {"n": 0}

    def racy_next() -> str:
        calls["n"] += 1
        if calls["n"] == 1:  # while the service was thinking, the CLI took this number
            st.create(TrainingRun(run_id=taken, status=TrainingRunStatus.RUNNING, dataset_id="ds_cli",
                                  created_at=pipeline._now()))
            return taken
        return real_next()

    monkeypatch.setattr(st, "next_id", racy_next)
    run = pipeline.new_training_run("ds_0001", released, trigger="monitoring")
    assert run.run_id != taken and st.get(taken).dataset_id == "ds_cli"
    ev = [e for e in pipeline.storage(released).audit.list(limit=1000).items if e.action == "training_run"]
    assert ev[-1].subject == run.run_id and ev[-1].detail["trigger"] == "monitoring"
