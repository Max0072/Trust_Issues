"""The "bank database" source: the core fetches the bank export → a SERVING version of customer history. No network."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Iterator, Mapping

import pytest
from fastapi.testclient import TestClient

from ti import datasets
from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.routes.sources_bank import NOT_LOADED
from ti.api.service import AuthConfig
from ti.contracts import DatasetPurpose, paths
from ti.sources import bank

from .conftest import ADMIN_KEY, DATA, DATA_KEY, UPLOAD

URL = "http://bank.test"
KEY = "bank-export-key"


class FakeBank:
    """A bank export over the ti.sources.bank protocol: the files of the sample directory."""

    def __init__(self, src: Path = UPLOAD) -> None:
        self.files = {f.name: f.read_bytes() for f in sorted(src.glob("*.parquet"))}
        self.files["control_cases.json"] = (src / "control_cases.json").read_bytes()
        self.calls: list[str] = []
        self.down = False
        self.gate: threading.Event | None = None
        self.tamper: str | None = None

    def manifest(self) -> dict:
        files = [{"name": n, "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)} for n, b in self.files.items()]
        return {"fingerprint": bank.fingerprint({f["name"]: f["sha256"] for f in files}), "files": files}

    def __call__(self, url: str, headers: Mapping[str, str], timeout: float) -> bank.Response:
        path = url[len(URL):]
        self.calls.append(path)
        if self.gate is not None:
            self.gate.wait(10)
        if self.down:
            raise bank.BankNetworkError("bank did not respond (ConnectionRefusedError)")
        if headers.get("X-API-Key") != KEY:
            return bank.Response(401, b"{}")
        if path == bank.MANIFEST_PATH:
            return bank.Response(200, json.dumps(self.manifest()).encode())
        name = path[len(bank.FILES_PATH):]
        if name in self.files:
            body = self.files[name]
            return bank.Response(200, body + b"x" if name == self.tamper else body)
        return bank.Response(404, b"{}")

    def downloads(self) -> int:
        return sum(p.startswith(bank.FILES_PATH) for p in self.calls)


@pytest.fixture
def bank_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bank.ENV_URL, URL)
    monkeypatch.setenv(bank.ENV_KEY, KEY)


def _app(settings: Settings, fake: FakeBank | None):
    app = create_app(settings, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))
    app.state.bank_transport = fake
    return app


@pytest.fixture
def fake() -> FakeBank:
    return FakeBank()


@pytest.fixture
def bank_client(settings: Settings, fake: FakeBank) -> Iterator[TestClient]:
    """Service without a source at startup (TI_BANK_URL not set), with a fake bank transport."""
    with TestClient(_app(settings, fake)) as c:
        yield c


def _serving(s: Settings) -> list:
    return datasets.base_datasets(paths.datasets_root(s.data_root), [DatasetPurpose.SERVING])


def _wait(c: TestClient) -> None:
    st = c.app.state.bank_init
    if st.thread is not None:
        st.thread.join(30)


def test_not_configured_answers_503(bank_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(bank.ENV_URL, raising=False)
    r = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert r.status_code == 503 and bank.ENV_URL in r.json()["message"]
    g = bank_client.get("/v1/serving/sources/bank", headers=DATA).json()
    assert g["configured"] is False and g["history_loaded"] is False
    monkeypatch.setenv(bank.ENV_URL, URL)  # a URL without a key also counts as not configured
    assert bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA).status_code == 503


def test_init_commits_serving_and_repeat_is_unchanged(bank_client: TestClient, bank_env: None, fake: FakeBank,
                                                      settings: Settings) -> None:
    r = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["status"] == "COMMITTED" and body["rows"]["customers"] == 24
    assert body["fingerprint"] == fake.manifest()["fingerprint"]
    vs = _serving(settings)
    assert [m.source for m in vs] == [f"bank:{body['fingerprint']}"]
    assert vs[0].control_cases_file  # the control cases arrived with the set
    assert not datasets.base_datasets(paths.datasets_root(settings.data_root), [DatasetPurpose.TRAINING])
    n = fake.downloads()

    again = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert again.status_code == 200 and again.json()["status"] == "UNCHANGED"
    assert again.json()["dataset_id"] == body["dataset_id"]
    assert len(_serving(settings)) == 1 and fake.downloads() == n  # no new version and no download

    st = bank_client.get("/v1/serving/sources/bank", headers=DATA).json()
    assert st["configured"] and st["history_loaded"] and st["last_version"]["dataset_id"] == body["dataset_id"]
    assert st["init"]["status"] == "UNCHANGED"
    status = bank_client.get("/v1/status", headers=DATA).json()
    assert status["history_loaded"] is True and status["history_init"]["status"] == "UNCHANGED"

    fake.files["customers.parquet"] = (UPLOAD / "customers.parquet").read_bytes()  # same content
    assert bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA).json()["status"] == "UNCHANGED"


def test_file_not_matching_manifest_commits_nothing(bank_client: TestClient, bank_env: None, fake: FakeBank,
                                                    settings: Settings) -> None:
    fake.tamper = "accounts.parquet"
    r = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert r.status_code == 502 and "sha256" in r.json()["message"]
    assert _serving(settings) == []
    assert bank_client.get("/v1/serving/sources/bank", headers=DATA).json()["init"]["status"] == "FAILED"


def test_wrong_key_and_bank_down(bank_client: TestClient, bank_env: None, fake: FakeBank,
                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(bank.ENV_KEY, "wrong")
    r = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert r.status_code == 502 and "401" in r.json()["message"] and "wrong" not in r.text
    monkeypatch.setenv(bank.ENV_KEY, KEY)
    fake.down = True
    assert bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA).status_code == 504
    assert bank_client.get("/healthz").status_code == 200


def test_needs_data_key(bank_client: TestClient, bank_env: None) -> None:
    assert bank_client.post("/v1/serving/sources/bank/datasets").status_code == 401
    assert bank_client.get("/v1/serving/sources/bank").status_code == 401


def test_startup_initialises_empty_history_and_readyz_says_so(settings: Settings, bank_env: None,
                                                               fake: FakeBank) -> None:
    fake.gate = threading.Event()
    with TestClient(_app(settings, fake)) as c:
        r = c.get("/readyz")
        assert r.status_code == 503 and r.json()["reason"] == NOT_LOADED
        assert c.get("/healthz").json()["history_init"]["status"] == "RUNNING"
        assert c.get("/v1/status", headers=DATA).json()["history_loaded"] is False
        assert c.post("/v1/serving/sources/bank/datasets", headers=DATA).status_code == 409  # already running
        fake.gate.set()
        _wait(c)
        st = c.get("/v1/serving/sources/bank", headers=DATA).json()
        assert st["init"]["status"] == "COMMITTED" and st["init"]["trigger"] == "startup"
        assert c.get("/v1/status", headers=DATA).json()["history_loaded"] is True
        r = c.get("/readyz")  # no models: not ready, but no longer because of history
        assert r.status_code == 503 and r.json()["reason"] != NOT_LOADED
    assert len(_serving(settings)) == 1


def test_startup_with_bank_down_keeps_core_alive_and_retry_works(settings: Settings, bank_env: None,
                                                                 fake: FakeBank, monkeypatch) -> None:
    from ti.api.routes import sources_bank
    monkeypatch.setattr(sources_bank, "STARTUP_ATTEMPTS", 2)
    monkeypatch.setattr(sources_bank, "STARTUP_RETRY_DELAY_S", 0.05)
    fake.down = True
    with TestClient(_app(settings, fake)) as c:
        _wait(c)
        assert c.get("/healthz").status_code == 200
        st = c.get("/v1/serving/sources/bank", headers=DATA).json()
        assert st["init"]["status"] == "FAILED" and st["init"]["error"] and st["history_loaded"] is False
        assert c.get("/readyz").json()["reason"] != NOT_LOADED
        fake.down = False
        assert c.post("/v1/serving/sources/bank/datasets", headers=DATA).status_code == 201


def test_startup_skips_when_history_exists(settings: Settings, bank_env: None, fake: FakeBank) -> None:
    from ti.api import pipeline

    pipeline.run_commit(UPLOAD, settings, source="test", purpose=DatasetPurpose.SERVING)
    with TestClient(_app(settings, fake)) as c:
        assert fake.calls == []
        assert c.get("/v1/serving/sources/bank", headers=DATA).json()["init"]["status"] is None


def test_ready_core_reloads_engine_on_bank_history(ready_client: TestClient, bank_env: None, released: Settings) -> None:
    ready_client.app.state.bank_transport = FakeBank()
    before = ready_client.get("/v1/status", headers=DATA).json()["serving_datasets_loaded"]
    r = ready_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert r.status_code in (200, 201), r.text
    if r.json()["status"] == "COMMITTED":
        after = ready_client.get("/v1/status", headers=DATA).json()["serving_datasets_loaded"]
        assert r.json()["dataset_id"] in after and after != before


def _smaller_bank(dst: Path) -> int:
    """Another bank export: the same sample without unlabelled payments (and their decisions).
    Returns its payment count."""
    import shutil

    import pandas as pd

    shutil.copytree(UPLOAD, dst)
    labelled = set(pd.read_parquet(UPLOAD / "labels.parquet")["subject_id"])
    pm = pd.read_parquet(UPLOAD / "payments.parquet")
    pm = pm[pm["payment_id"].isin(labelled)]
    pm.to_parquet(dst / "payments.parquet", index=False)
    dec = pd.read_parquet(UPLOAD / "decisions.parquet")
    dec[dec["payment_id"].isin(set(pm["payment_id"]))].to_parquet(dst / "decisions.parquet", index=False)
    return len(pm)


def _history_payments(s: Settings) -> set[str]:
    import pyarrow.parquet as pq

    from ti.api import pipeline
    from ti.contracts import dataset_entity_path

    ds = pipeline.serving_dataset_id(s)
    assert ds is not None
    return set(pq.read_table(dataset_entity_path(paths.dataset_dir(ds, s.data_root), "payments"))
               .column("payment_id").to_pylist())


def test_new_bank_export_replaces_the_previous_one_and_keeps_other_sources(
        bank_client: TestClient, bank_env: None, fake: FakeBank, settings: Settings, tmp_path: Path) -> None:
    """Re-initialising with another set replaces the bank history (does not add to the old one); a version
    from another source (BoC, an upload through the API) stays; going back to the old set loads it again."""
    from ti.api import pipeline

    a = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA).json()
    all_payments = _history_payments(settings)
    assert len(all_payments) == 37

    other = pipeline.run_commit(UPLOAD, settings, source="api:boc-like", purpose=DatasetPurpose.SERVING)
    n_small = _smaller_bank(tmp_path / "b")
    fb = FakeBank(tmp_path / "b")
    bank_client.app.state.bank_transport = fb
    b = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert b.status_code == 201 and b.json()["status"] == "COMMITTED"
    assert pipeline.serving_dataset_ids(settings) == [other.dataset_id, b.json()["dataset_id"]]  # A replaced
    assert len(_serving(settings)) == 3  # versions are not deleted, A just takes no part

    # history is built from the "BoC-like" version and set B, without A
    merged = datasets.current_dataset(paths.datasets_root(settings.data_root), purposes=(DatasetPurpose.SERVING,),
                                      replacing_sources=pipeline.REPLACING_SERVING_SOURCES)
    assert merged is not None and merged.source is not None
    assert set(merged.source.split(";")[0][len("merge:"):].split(",")) == {other.dataset_id, b.json()["dataset_id"]}
    assert n_small < 37

    st = bank_client.get("/v1/serving/sources/bank", headers=DATA).json()
    assert st["last_version"]["dataset_id"] == b.json()["dataset_id"]

    # back to set A: it was loaded before but replaced, so it is loaded again, not UNCHANGED
    bank_client.app.state.bank_transport = fake
    again = bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert again.status_code == 201 and again.json()["status"] == "COMMITTED"
    assert again.json()["dataset_id"] != a["dataset_id"]
    assert pipeline.serving_dataset_ids(settings) == [other.dataset_id, again.json()["dataset_id"]]


def test_bank_history_without_other_sources_is_exactly_the_new_export(
        bank_client: TestClient, bank_env: None, settings: Settings, tmp_path: Path) -> None:
    """Bank database only: after the second set the history holds exactly its payments, the old ones are not counted."""
    bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA)
    assert len(_history_payments(settings)) == 37
    n_small = _smaller_bank(tmp_path / "b")
    bank_client.app.state.bank_transport = FakeBank(tmp_path / "b")
    assert bank_client.post("/v1/serving/sources/bank/datasets", headers=DATA).status_code == 201
    assert len(_history_payments(settings)) == n_small


def test_startup_retries_until_the_bank_answers(settings: Settings, bank_env: None, fake: FakeBank, monkeypatch) -> None:
    """The bank came up after the core: the startup initialisation retries and completes on its own."""
    from ti.api.routes import sources_bank
    monkeypatch.setattr(sources_bank, "STARTUP_RETRY_DELAY_S", 0.3)
    fake.down = True
    with TestClient(_app(settings, fake)) as c:
        fake.down = False
        import time
        for _ in range(100):
            st = c.get("/v1/serving/sources/bank", headers=DATA).json()
            if st["init"]["status"] == "COMMITTED":
                break
            time.sleep(0.2)
        assert st["init"]["status"] == "COMMITTED" and st["history_loaded"] is True
