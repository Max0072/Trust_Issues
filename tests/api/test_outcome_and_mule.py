"""Model 3 score recomputation on day rollover, and POST /v1/serving/payments/{payment_id}/outcome.

Time is injected (DecisionEngine.clock); the background recomputation is awaited via wait_mule_refresh.
"""

from __future__ import annotations

import math
import shutil
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ti import features
from ti.api import create_app, pipeline
from ti.api.pipeline import DecisionEngine, Settings
from ti.api.service import AuthConfig
from ti.contracts import PaymentRequest, paths

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, control_requests

MARIA = "maria_safe_account"  # with the `stops` settings: CHALLENGE (stopped)
ANDREAS = "andreas_usual_supplier"  # with the `stops` settings: WARN (in history at once)


@pytest.fixture
def fx(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


def _req(case: str, *, payment_id: str | None = None, at: datetime | None = None) -> PaymentRequest:
    body = control_requests()[case]
    if payment_id is not None:
        body = {**body, "payment_id": payment_id}
    if at is not None:
        body = {**body, "requested_at": at.isoformat()}
    return PaymentRequest.model_validate(body)


# ---------------------------------------------------------------------------
# 1. Model 3 scores are recomputed on day rollover
# ---------------------------------------------------------------------------


@pytest.fixture
def engine(fx: Settings) -> DecisionEngine:
    e = DecisionEngine.load(fx, log_decisions=False)
    assert e.status.models is not None and e.status.mule_scores_as_of is not None
    return e


def test_mule_scores_refresh_on_new_day_without_blocking(engine: DecisionEngine,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """A day after loading, model 3 scores fall out of the 24 h window: without recomputation
    sender_mule_score = NaN forever. Now the first decision of a new day starts a background recomputation,
    decisions do not wait for it, and a second recomputation is not started concurrently."""
    grid0 = engine.status.mule_scores_as_of
    assert grid0 is not None
    next_day = grid0 + timedelta(days=1)
    calls: list[datetime] = []
    release = threading.Event()

    def fake(dataset_dir: Path, runner: object, grid: datetime) -> dict[str, float]:
        calls.append(grid)
        assert release.wait(30)
        return {"acc_maria_cur": 0.77}

    monkeypatch.setattr(pipeline, "_compute_mule_scores", fake)
    engine.clock = lambda: next_day + timedelta(hours=1)

    r1 = engine.decide_record(_req(MARIA, payment_id="pmt_day2_a", at=next_day + timedelta(hours=1)))
    assert math.isnan(r1.features["sender_mule_score"])  # old score outside the window, new one not ready yet
    r2 = engine.decide_record(_req(MARIA, payment_id="pmt_day2_b", at=next_day + timedelta(hours=1, minutes=5)))
    assert r2.decision_id != r1.decision_id
    assert calls == [next_day]  # one recomputation, decisions did not wait for it
    release.set()
    engine.wait_mule_refresh(30)
    assert engine.status.mule_scores_as_of == next_day
    r3 = engine.decide_record(_req(MARIA, payment_id="pmt_day2_c", at=next_day + timedelta(hours=2)))
    assert r3.features["sender_mule_score"] == pytest.approx(0.77)
    engine.decide_record(_req(MARIA, payment_id="pmt_day2_d", at=next_day + timedelta(hours=3)))
    assert calls == [next_day]  # same day: not recomputed again


def test_old_scores_serve_until_refresh_while_in_window(engine: DecisionEngine,
                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """While recomputation runs, the previous scores apply if the payment is still within their 24 h window."""
    grid0 = engine.status.mule_scores_as_of
    assert grid0 is not None
    old = engine.store.mule_score_at("acc_maria_cur", grid0 + timedelta(hours=23))
    assert old is not None
    release = threading.Event()
    monkeypatch.setattr(pipeline, "_compute_mule_scores",
                        lambda d, r, g: release.wait(30) and {"acc_maria_cur": 0.5})
    engine.clock = lambda: grid0 + timedelta(days=1, minutes=1)
    rec = engine.decide_record(_req(MARIA, payment_id="pmt_late_evening", at=grid0 + timedelta(hours=23)))
    assert rec.features["sender_mule_score"] == pytest.approx(old)
    release.set()
    engine.wait_mule_refresh(30)


def test_failed_refresh_keeps_deciding_and_backs_off(engine: DecisionEngine,
                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    grid0 = engine.status.mule_scores_as_of
    assert grid0 is not None
    calls: list[datetime] = []

    def broken(d: Path, r: object, g: datetime) -> dict[str, float]:
        calls.append(g)
        raise RuntimeError("out of memory")

    monkeypatch.setattr(pipeline, "_compute_mule_scores", broken)
    now = [grid0 + timedelta(days=1, hours=1)]
    engine.clock = lambda: now[0]
    engine.decide_record(_req(MARIA, payment_id="pmt_f1", at=now[0]))
    engine.wait_mule_refresh(30)
    engine.decide_record(_req(MARIA, payment_id="pmt_f2", at=now[0]))
    engine.wait_mule_refresh(30)
    assert len(calls) == 1 and engine.status.mule_scores_as_of == grid0
    now[0] += timedelta(seconds=DecisionEngine.MULE_RETRY_SECONDS + 1)
    engine.decide_record(_req(MARIA, payment_id="pmt_f3", at=now[0]))
    engine.wait_mule_refresh(30)
    assert len(calls) == 2


def test_real_refresh_scores_accounts_on_next_grid(engine: DecisionEngine) -> None:
    """No stubs: the fixture model 3 scores accounts at the new midnight."""
    grid0 = engine.status.mule_scores_as_of
    assert grid0 is not None
    next_day = grid0 + timedelta(days=1)
    engine.clock = lambda: next_day + timedelta(minutes=10)
    engine.decide_record(_req(ANDREAS, payment_id="pmt_real_refresh", at=next_day + timedelta(minutes=10)))
    engine.wait_mule_refresh(120)
    assert engine.status.mule_scores_as_of == next_day
    assert engine.store.mule_score_at("acc_maria_cur", next_day + timedelta(hours=1)) is not None


# ---------------------------------------------------------------------------
# 2. Payment order outcome
# ---------------------------------------------------------------------------


def _app(s: Settings) -> TestClient:
    return TestClient(create_app(s, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY)))


def _score(s: Settings, case: str) -> float:
    """Fixture model score on a control case, on a separate copy of the data (no log, no traces)."""
    return DecisionEngine.load(s, log_decisions=False).decide(_req(case)).risk_score


@pytest.fixture
def stops(fx: Settings, tmp_path: Path) -> Settings:
    """Settings derived from the fixture's actual scores and amounts: Maria's payment is stopped (CHALLENGE),
    Andreas's is WARN (in history at once). The score order of the tiny fixture model is random, so the two
    payments are separated not by the score threshold but by the materiality threshold: both are above the
    CHALLENGE threshold, Andreas's amount is below the materiality threshold (no higher than WARN), Maria's
    is above. This tests the outcome lifecycle, not model quality: the settings change is applied despite
    the fixture's control cases (force)."""
    probe = Settings(data_root=tmp_path / "probe", iban_hash_key=IBAN_KEY)
    shutil.copytree(fx.data_root, probe.data_root)
    maria, andreas = _score(probe, MARIA), _score(probe, ANDREAS)
    m_req, a_req = _req(MARIA), _req(ANDREAS)
    assert m_req.currency == a_req.currency == "EUR"  # materiality threshold is in EUR
    m_amount, a_amount = m_req.amount, a_req.amount
    assert a_amount < m_amount and min(maria, andreas) > 0
    low = min(maria, andreas)
    th = [{"min": low / 2, "action": "CHALLENGE"}, {"min": low / 4, "action": "WARN"}, {"min": 0, "action": "ALLOW"}]
    with _app(fx) as c:
        r = c.patch("/v1/settings/decision-config", headers=ADMIN, json={
            "comment": "thresholds and materiality for the sample",
            "changes": [{"path": "segments[*].thresholds", "value": th},
                        {"path": "segments[*].materiality_min_amount_eur", "value": (a_amount + m_amount) / 2}],
            "force": True, "reason": "outcome lifecycle test, not sample model quality"})
        assert r.status_code == 200, r.text
    return fx


@pytest.fixture
def client(stops: Settings) -> Iterator[TestClient]:
    with _app(stops) as c:
        yield c


def _features_without_mule(f: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in f.items()
            if k not in ("payee_mule_score", "sender_mule_score")}


def _offline_store(s: Settings, as_of: datetime):  # type: ignore[no-untyped-def]
    """Online store rebuilt from the engine's history (SERVING + serving outcomes; what offline sees).
    The training dataset contains no serving outcomes: nothing flows from serving into training."""
    ds = pipeline.serving_dataset_id(s)
    assert ds is not None
    return features.build_online_store(paths.dataset_dir(ds, s.data_root), iban_hash_key=s.iban_hash_key, as_of=as_of)


def _events(s: Settings) -> list[Path]:
    return sorted((paths.events_dir(s.data_root)).rglob("*.parquet"))


def test_outcome_executed_enters_history_like_offline(client: TestClient, fx: Settings) -> None:
    body = control_requests()[MARIA]
    d = client.post("/v1/serving/decisions", json=body, headers=DATA).json()
    assert d["decision"] == "CHALLENGE"
    t0 = datetime.fromisoformat(body["requested_at"].replace("Z", "+00:00"))
    executed = t0 + timedelta(minutes=30)
    later = _req(MARIA, payment_id="pmt_next", at=t0 + timedelta(hours=2))
    mid = _req(MARIA, payment_id="pmt_mid", at=t0 + timedelta(minutes=10))
    store = client.app.state.service.engine.store
    before_later = store.snapshot(later).features
    before_mid = store.snapshot(mid).features

    r = client.post(f"/v1/serving/payments/{body['payment_id']}/outcome",
                    json={"outcome": "EXECUTED", "occurred_at": executed.isoformat()}, headers=DATA)
    assert r.status_code == 200, r.text
    assert r.json()["history"] == "added" and r.json()["repeated"] is False
    after_later = store.snapshot(later).features
    assert after_later["n_payments_180d"] == before_later["n_payments_180d"] + 1
    assert after_later["payee_prior_payments_60d"] == before_later["payee_prior_payments_60d"] + 1
    # offline (current dataset with the outcome record) sees the same as online, both before and after execution
    assert _features_without_mule(_offline_store(fx, later.requested_at).snapshot(later).features) == \
        _features_without_mule(after_later)
    assert _features_without_mule(_offline_store(fx, mid.requested_at).snapshot(mid).features) == \
        _features_without_mule(before_mid)
    assert not any(b"CY" in f.read_bytes() and body["creditor_iban"].encode() in f.read_bytes() for f in _events(fx))

    # idempotent: same outcome writes nothing; a different one gives 409
    n_files = len(_events(fx))
    again = client.post(f"/v1/serving/payments/{body['payment_id']}/outcome",
                        json={"outcome": "EXECUTED", "occurred_at": executed.isoformat()}, headers=DATA)
    assert again.status_code == 200 and again.json()["repeated"] is True
    assert len(_events(fx)) == n_files
    assert store.snapshot(later).features["n_payments_180d"] == after_later["n_payments_180d"]
    other = client.post(f"/v1/serving/payments/{body['payment_id']}/outcome",
                        json={"outcome": "CANCELLED", "occurred_at": executed.isoformat()}, headers=DATA)
    assert other.status_code == 409 and other.json()["error"] == "outcome_conflict"


def test_outcome_cancelled_keeps_stopped_payment_out(client: TestClient, fx: Settings) -> None:
    body = control_requests()[MARIA]
    assert client.post("/v1/serving/decisions", json=body, headers=DATA).json()["decision"] == "CHALLENGE"
    store = client.app.state.service.engine.store
    assert body["payment_id"] in store.pending_payments()
    t0 = datetime.fromisoformat(body["requested_at"].replace("Z", "+00:00"))
    later = _req(MARIA, payment_id="pmt_next", at=t0 + timedelta(hours=2))
    before = store.snapshot(later).features
    r = client.post(f"/v1/serving/payments/{body['payment_id']}/outcome",
                    json={"outcome": "CANCELLED", "occurred_at": (t0 + timedelta(minutes=3)).isoformat()},
                    headers=DATA)
    assert r.status_code == 200 and r.json()["history"] == "unchanged"
    assert body["payment_id"] not in store.pending_payments()
    assert store.snapshot(later).features["n_payments_180d"] == before["n_payments_180d"]
    assert _features_without_mule(_offline_store(fx, later.requested_at).snapshot(later).features) == \
        _features_without_mule(before)


def test_outcome_rejected_removes_allowed_payment(client: TestClient, fx: Settings) -> None:
    """WARN entered history at once; REJECTED removes it: offline, unexecuted outcomes are not visible."""
    body = control_requests()[ANDREAS]
    assert client.post("/v1/serving/decisions", json=body, headers=DATA).json()["decision"] == "WARN"
    store = client.app.state.service.engine.store
    t0 = datetime.fromisoformat(body["requested_at"].replace("Z", "+00:00"))
    later = _req(ANDREAS, payment_id="pmt_next_andreas", at=t0 + timedelta(hours=2))
    with_it = store.snapshot(later).features
    r = client.post(f"/v1/serving/payments/{body['payment_id']}/outcome",
                    json={"outcome": "REJECTED", "occurred_at": (t0 + timedelta(minutes=1)).isoformat()},
                    headers=DATA)
    assert r.status_code == 200 and r.json()["history"] == "removed"
    without = store.snapshot(later).features
    assert without["n_payments_180d"] == with_it["n_payments_180d"] - 1
    assert _features_without_mule(_offline_store(fx, later.requested_at).snapshot(later).features) == \
        _features_without_mule(without)


def test_outcome_after_restart_and_errors(stops: Settings) -> None:
    fx = stops
    """The pending state does not survive a restart, but the outcome still puts the payment in history
    (request from the log)."""
    body = control_requests()[MARIA]
    with _app(fx) as c:
        assert c.post("/v1/serving/decisions", json=body, headers=DATA).json()["decision"] == "CHALLENGE"
    t0 = datetime.fromisoformat(body["requested_at"].replace("Z", "+00:00"))
    with _app(fx) as c:
        store = c.app.state.service.engine.store
        assert body["payment_id"] not in store.pending_payments()
        later = _req(MARIA, payment_id="pmt_next", at=t0 + timedelta(hours=2))
        before = store.snapshot(later).features["n_payments_180d"]
        r = c.post(f"/v1/serving/payments/{body['payment_id']}/outcome",
                   json={"outcome": "EXECUTED", "occurred_at": (t0 + timedelta(minutes=30)).isoformat()},
                   headers=DATA)
        assert r.status_code == 200 and r.json()["history"] == "added"
        assert store.snapshot(later).features["n_payments_180d"] == before + 1
        # no decision → 404; time before the request → 400; no key → 401; unknown outcome → 422
        ok_body = {"outcome": "EXECUTED", "occurred_at": t0.isoformat()}
        assert c.post("/v1/serving/payments/pmt_unknown/outcome", json=ok_body, headers=DATA).status_code == 404
        early = {"outcome": "EXECUTED", "occurred_at": (t0 - timedelta(hours=1)).isoformat()}
        assert c.post(f"/v1/serving/payments/{_req(ANDREAS).payment_id}/outcome", json=early).status_code == 401
        c.post("/v1/serving/decisions", json=control_requests()[ANDREAS], headers=DATA)
        assert c.post(f"/v1/serving/payments/{_req(ANDREAS).payment_id}/outcome", json=early,
                      headers=DATA).status_code == 400
        assert c.post(f"/v1/serving/payments/{body['payment_id']}/outcome", json={"outcome": "HELD", "occurred_at":
                      t0.isoformat()}, headers=DATA).status_code == 422
