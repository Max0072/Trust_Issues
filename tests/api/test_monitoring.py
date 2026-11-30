"""GET/POST /v1/monitoring*, retraining policy: check frequency, auto-start, "training already running"."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.routes import monitoring as R
from ti.api.service import AuthConfig, TrainingBusy
from ti.contracts import TrainingRun, TrainingRunStatus
from ti.monitoring import POLICY_KEY, STATE_KEY

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}
AUTH = AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY)


@pytest.fixture
def client(tmp_path: Path):
    s = Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY)
    with TestClient(create_app(s, AUTH)) as c:
        yield c


class FakeTraining:
    """Stubs Service.start_training: counts calls, can report "already running"."""

    def __init__(self, svc: Any) -> None:
        self.svc, self.calls, self.busy = svc, 0, False

    def __call__(self, dataset_id: str | None, params: Any, *, trigger: str | None = None) -> TrainingRun:
        self.trigger = trigger
        if self.busy:
            raise TrainingBusy("training already running: tr_0099")
        self.calls += 1
        run = TrainingRun(run_id=f"tr_{self.calls:04d}", status=TrainingRunStatus.QUEUED, dataset_id="ds_0001",
                          created_at=datetime.now(timezone.utc))
        self.svc.storage.training_runs.save(run)
        return run


@pytest.fixture
def fake(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> FakeTraining:
    """Release and check inputs are stubbed: labels are as many as the test says."""
    svc = client.app.state.service
    f = FakeTraining(svc)
    monkeypatch.setattr(svc, "start_training", f)
    f.new_labels = 0  # type: ignore[attr-defined]

    def inputs(svc_: Any, policy: Any, now: datetime, last_trigger: Any) -> dict[str, Any]:
        from ti.contracts import LabelRow, LabelSource, SubjectType

        since = now - timedelta(days=1)
        lt = R._parse_dt((last_trigger or {}).get("at"))
        if lt is not None and lt > since:
            since = lt
        labels = [LabelRow(subject_type=SubjectType.PAYMENT, subject_id=f"pmt_{i}", label="FRAUD",
                           event_time=now - timedelta(hours=2), known_at=now - timedelta(minutes=1) + timedelta(microseconds=i),
                           source=LabelSource.CUSTOMER_COMPLAINT) for i in range(f.new_labels)]  # type: ignore[attr-defined]
        # "new labels" are labels of the training scope (TRAINING versions after since); the test supplies them
        fresh = [r for r in labels if r.known_at > since]
        return {"champion": "fraud-0001", "records": [], "reference": None, "labels": labels,
                "training_labels": fresh, "new_labels_since": since}

    monkeypatch.setattr(R, "gather_inputs", inputs)
    return f


def _set_policy(c: TestClient, **kw: Any) -> dict:
    r = c.put("/v1/settings/retraining-policy", json=kw, headers=ADMIN)
    assert r.status_code == 200, r.text
    return r.json()


def _age_last_check(c: TestClient, minutes: int) -> None:
    st = c.app.state.service.storage.state
    state = st.get(STATE_KEY)
    state["last_check_at"] = (datetime.fromisoformat(state["last_check_at"]) - timedelta(minutes=minutes)).isoformat()
    st.set(STATE_KEY, state)


def test_policy_get_put_and_auth(client: TestClient) -> None:
    p = client.get("/v1/settings/retraining-policy", headers=READ).json()
    assert p["min_new_labels"] == 200 and p["check_interval_minutes"] == 60 and p["enabled"] is True
    assert client.put("/v1/settings/retraining-policy", json={"min_new_labels": 5}, headers=DATA).status_code == 403
    assert client.put("/v1/settings/retraining-policy", json={"min_new_labels": 5}, headers=READ).status_code == 403
    p2 = _set_policy(client, min_new_labels=5)
    assert p2["min_new_labels"] == 5 and p2["max_feature_psi"] == p["max_feature_psi"]  # the rest is not reset
    r = client.put("/v1/settings/retraining-policy", json={"min_new_labels": 0}, headers=ADMIN)
    assert r.status_code == 422 and r.json()["error"] == "bad_policy"
    assert client.put("/v1/settings/retraining-policy", json={"nope": 1}, headers=ADMIN).status_code == 422
    assert client.get("/v1/settings/retraining-policy", headers=DATA).json()["min_new_labels"] == 5
    assert client.post("/v1/monitoring/check", headers=DATA).status_code == 403


def test_stored_old_policy_with_calibration_fields_reads(client: TestClient) -> None:
    """A policy saved with the removed fresh-label check fields still reads: the values of the
    other fields are kept, the removed fields are dropped."""
    st = client.app.state.service.storage.state
    st.set(POLICY_KEY, {"min_new_labels": 7, "max_calibration_error": 0.05, "min_calibration_labels": 30,
                        "calibration_window_days": 14})
    p = client.get("/v1/settings/retraining-policy", headers=READ).json()
    assert p["min_new_labels"] == 7 and "max_calibration_error" not in p and "calibration_window_days" not in p
    p2 = _set_policy(client, max_feature_psi=0.3)
    assert p2["min_new_labels"] == 7 and "min_calibration_labels" not in p2
    assert "max_calibration_error" not in st.get(POLICY_KEY)


def test_no_release_keeps_old_fields(client: TestClient) -> None:
    m = client.get("/v1/monitoring", headers=READ).json()
    assert "decisions_total" in m and "risk_score_histogram" in m  # the previous summary is in place
    assert m["drift"] is None and "readiness" in m
    assert m["retrain"]["checked_now"] is False and m["retrain"]["last_check"] is None
    r = client.post("/v1/monitoring/check", headers=ADMIN).json()
    assert r["retrain"]["checked_now"] is True
    assert "CHAMPION" in r["retrain"]["last_check"]["skipped"]
    assert r["retrain"]["last_check"]["triggered"] is False


def test_get_with_read_key_runs_and_writes_nothing(client: TestClient, fake: FakeTraining) -> None:
    """GET /v1/monitoring with a read key used to start a check (state write, training)."""
    _set_policy(client, min_new_labels=1)
    fake.new_labels = 5  # type: ignore[attr-defined]
    st = client.app.state.service.storage.state
    before = st.get(STATE_KEY)
    for _ in range(3):
        m = client.get("/v1/monitoring", headers=READ).json()
        assert m["retrain"]["checked_now"] is False
    assert fake.calls == 0 and st.get(STATE_KEY) == before


def test_check_after_decision_in_background_as_system(client: TestClient, fake: FakeTraining) -> None:
    """Check on decisions: no more often than the interval, in a background thread, auto-start as system:monitoring."""
    from ti import audit

    svc = client.app.state.service
    _set_policy(client, min_new_labels=1, check_interval_minutes=30)
    fake.new_labels = 1  # type: ignore[attr-defined]
    seen: list[Any] = []
    orig = fake.__call__

    def spy(dataset_id: Any, params: Any, *, trigger: str | None = None) -> TrainingRun:
        seen.append(audit.CALLER.get())
        return orig(dataset_id, params, trigger=trigger)

    svc.start_training = spy  # type: ignore[method-assign]
    import time

    R._next_probe.pop(id(svc), None)
    t0 = time.monotonic() + 10_000
    th = R.schedule_check(svc, now=t0)
    assert th is not None
    th.join(10)
    assert fake.calls == 1 and fake.trigger == "monitoring"  # type: ignore[attr-defined]
    assert seen[0].role == "system" and seen[0].name == "monitoring"
    assert svc.storage.state.get(STATE_KEY)["last_trigger"]["by"] == "system"
    # no more often than PROBE_SECONDS and than the policy interval
    assert R.schedule_check(svc, now=t0 + 1) is None
    assert R.schedule_check(svc, now=t0 + R.PROBE_SECONDS + 1) is None  # the 30 min interval has not passed
    _age_last_check(client, 31)
    th = R.schedule_check(svc, now=t0 + 2 * R.PROBE_SECONDS + 2)
    assert th is not None
    th.join(10)


def test_failed_auto_run_retried_after_a_day(client: TestClient) -> None:
    """A failed drift auto-start used to block retries forever (or start on every check)."""
    svc = client.app.state.service
    now = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
    run = TrainingRun(run_id="tr_0042", status=TrainingRunStatus.FAILED, dataset_id="ds_0001", created_at=now)
    svc.storage.training_runs.save(run)
    lt = {"champion": "fraud-0001", "run_id": "tr_0042", "at": (now - timedelta(hours=1)).isoformat()}
    assert R._quality_allowed(svc, lt, "fraud-0001", now) is False
    lt["at"] = (now - R.FAILED_RETRY - timedelta(minutes=1)).isoformat()
    assert R._quality_allowed(svc, lt, "fraud-0001", now) is True
    svc.storage.training_runs.save(run.model_copy(update={"status": TrainingRunStatus.SUCCEEDED}))
    assert R._quality_allowed(svc, lt, "fraud-0001", now) is False  # candidate awaits approval


def test_trigger_and_no_trigger(client: TestClient, fake: FakeTraining) -> None:
    _set_policy(client, min_new_labels=3)
    fake.new_labels = 2  # type: ignore[attr-defined]
    m = client.post("/v1/monitoring/check", headers=ADMIN).json()
    assert m["retrain"]["last_check"]["reasons"] == [] and fake.calls == 0
    assert m["drift"]["new_labels"] == 2

    fake.new_labels = 3  # type: ignore[attr-defined]
    r = client.post("/v1/monitoring/check", headers=ADMIN).json()
    chk = r["retrain"]["last_check"]
    assert chk["triggered"] is True and chk["run_id"] == "tr_0001" and chk["forced"] is True
    assert "new labels 3" in chk["reasons"][0]
    lt = r["retrain"]["last_trigger"]
    assert lt["run_id"] == "tr_0001" and lt["champion"] == "fraud-0001" and lt["reasons"] == chk["reasons"]
    state = client.app.state.service.storage.state.get(STATE_KEY)
    assert [t["run_id"] for t in state["triggers"]] == ["tr_0001"]
    assert fake.calls == 1

    # after a start, labels are counted again from the start time: the same 3 labels are no longer new
    r = client.post("/v1/monitoring/check", headers=ADMIN).json()
    assert r["retrain"]["last_check"]["triggered"] is False and fake.calls == 1


def test_rate_limit(client: TestClient, fake: FakeTraining) -> None:
    _set_policy(client, min_new_labels=1, check_interval_minutes=30)
    fake.new_labels = 1  # type: ignore[attr-defined]
    svc = client.app.state.service
    assert R._maybe_check(svc, forced=False) is True and fake.calls == 1
    assert R._maybe_check(svc, forced=False) is False and fake.calls == 1
    _age_last_check(client, 29)
    assert R._maybe_check(svc, forced=False) is False
    _age_last_check(client, 2)
    assert R._maybe_check(svc, forced=False) is True
    # a forced check ignores the interval
    assert client.post("/v1/monitoring/check", headers=ADMIN).json()["retrain"]["checked_now"] is True


def test_training_already_running(client: TestClient, fake: FakeTraining, monkeypatch: pytest.MonkeyPatch) -> None:
    _set_policy(client, min_new_labels=1)
    fake.new_labels = 1  # type: ignore[attr-defined]
    fake.busy = True
    chk = client.post("/v1/monitoring/check", headers=ADMIN).json()["retrain"]["last_check"]
    assert chk["triggered"] is False and "training already running" in chk["skipped"] and chk["reasons"]
    assert fake.calls == 0
    # training runs in this process: start_training is not even called
    svc = client.app.state.service
    monkeypatch.setattr(type(svc), "training_active", property(lambda self: True))
    fake.busy = False
    chk = client.post("/v1/monitoring/check", headers=ADMIN).json()["retrain"]["last_check"]
    assert "training already running" in chk["skipped"] and fake.calls == 0
    # a check is already running for another request: POST → 409, GET without a check
    assert R._check_lock.acquire(blocking=False)
    try:
        r = client.post("/v1/monitoring/check", headers=ADMIN)
        assert r.status_code == 409 and r.json()["error"] == "monitoring_busy"
        _age_last_check(client, 120)
        assert R._maybe_check(svc, forced=False) is False  # the background check skips
    finally:
        R._check_lock.release()


def test_disabled_policy_does_not_train(client: TestClient, fake: FakeTraining) -> None:
    _set_policy(client, min_new_labels=1, enabled=False)
    fake.new_labels = 5  # type: ignore[attr-defined]
    chk = client.post("/v1/monitoring/check", headers=ADMIN).json()["retrain"]["last_check"]
    assert chk["reasons"] and chk["triggered"] is False and "enabled=false" in chk["skipped"] and fake.calls == 0


def test_real_inputs_on_fixture_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixture release: the fraud-0001 training feature table against the fixture log."""
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    s = Settings(data_root=root, iban_hash_key=IBAN_KEY)
    with TestClient(create_app(s, AUTH)) as c:
        svc = c.app.state.service
        now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
        policy = R.read_policy(svc)
        calls: list[Any] = []
        monkeypatch.setattr(svc, "start_training", lambda *a, **k: calls.append(a))
        chk = R.run_check(svc, forced=True, now=now)
        rep = svc.storage.state.get(STATE_KEY)["last_report"]
        assert rep["model_version"] == "fraud-0001" and rep["source"] == "features"
        assert rep["reference_feature_table"] == "ft_0004" and rep["missing_journal_fields"] == []
        assert rep["recent_decisions"] > 0 and rep["features"]
        assert rep["drift_evaluated"] is False  # 6 decisions < 50
        assert chk.reasons == [] and calls == []
        assert policy.min_new_labels == 200
        m = c.get("/v1/monitoring", headers=READ).json()
        assert m["decisions_total"] == 6 and m["drift"]["model_version"] == "fraud-0001"
