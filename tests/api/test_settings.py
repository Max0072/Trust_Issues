"""GET /v1/settings*, PATCH /v1/settings/decision-config (dry_run), version history and rollback on sample release 0001."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from ti.api import create_app
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import paths

from .conftest import ADMIN, ADMIN_KEY, DATA, DATA_KEY, FIX, IBAN_KEY, control_requests

READ_KEY = "test-read-key"
READ = {"X-API-Key": READ_KEY}
AUTH = AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY, read_key=READ_KEY)
MAT = "segments[retail_payment].materiality_min_amount_eur"


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def client(released: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(released, AUTH)) as c:
        yield c


def _configs(s: Settings) -> list[str]:
    return sorted(p.name for p in paths.decision_config_path("dc-0001", s.data_root).parent.glob("*.json"))


def _patch(c: TestClient, changes: list[dict], *, comment: str = "test", dry: bool = False, headers=ADMIN):
    return c.patch("/v1/settings/decision-config" + ("?dry_run=true" if dry else ""),
                   json={"comment": comment, "changes": changes}, headers=headers)


def test_catalog_read_key_and_sections(client: TestClient) -> None:
    r = client.get("/v1/settings", headers=READ)
    assert r.status_code == 200
    cat = r.json()
    assert cat["config_version"] == "dc-0001"
    ids = [s["id"] for s in cat["sections"]]
    # the mode section is "service-mode": the id "mode" clashed with the route GET /v1/settings/mode
    assert ids[:2] == ["service-mode", "budgets"] and "retrain" in ids
    by = {e["path"]: e for s in cat["sections"] for e in s["settings"]}
    assert by[MAT]["current"] == 1000.0 and by[MAT]["change"]["method"] == "PATCH"
    assert by["service.mode"]["current"] == "LIVE"
    assert by["retrain.min_new_labels"]["change"]["route"] == "/v1/settings/retraining-policy"
    sm = client.get("/v1/settings/service-mode", headers=READ).json()
    assert sm["id"] == "service-mode" and any(e["path"] == "service.mode" for e in sm["settings"])
    assert "live_allowed" in client.get("/v1/settings/mode", headers=READ).json()  # the mode route is not shadowed
    sec = client.get("/v1/settings/watchlist", headers=READ).json()
    assert sec["id"] == "watchlist" and {e["path"] for e in sec["settings"]} == {
        "watchlist.action", "watchlist.established_payee_action"}
    assert client.get("/v1/settings/nope", headers=READ).status_code == 404
    h = client.get("/v1/settings/help", headers=READ).json()
    assert h["scenarios"] and h["order"]
    assert client.get("/v1/settings").status_code == 401


CYRILLIC = re.compile("[а-яА-ЯёЁ]")


def _texts_only(o):
    """Catalogue response without setting values: customer question texts (default/current) are data, not labels."""
    if isinstance(o, dict):
        return {k: _texts_only(v) for k, v in o.items() if k not in ("default", "current")}
    if isinstance(o, list):
        return [_texts_only(v) for v in o]
    return o


def test_catalog_and_help_english_only(client: TestClient) -> None:
    for route in ("/v1/settings", "/v1/settings/help"):
        r = client.get(route, headers=READ)
        assert r.status_code == 200
        found = CYRILLIC.findall(json.dumps(_texts_only(r.json()), ensure_ascii=False))
        assert not found, f"{route}: Cyrillic in response: {''.join(found)[:80]}"


def test_catalog_without_release(tmp_path: Path) -> None:
    s = Settings(data_root=tmp_path / "data", iban_hash_key=IBAN_KEY)
    with TestClient(create_app(s, AUTH)) as c:
        cat = c.get("/v1/settings", headers=READ).json()
        assert cat["config_version"] is None
        by = {e["path"]: e for sec in cat["sections"] for e in sec["settings"]}
        assert by[MAT]["current"] is None and by[MAT]["default"] == 1000.0
        assert by["service.mode"]["current"] == "SHADOW"
        r = _patch(c, [{"path": MAT, "value": 1500}])
        assert r.status_code == 409 and r.json()["error"] == "no_active_config"


def test_patch_one_field_new_version(client: TestClient, released: Settings) -> None:
    old = client.get("/v1/settings/decision-config", headers=READ).json()
    r = _patch(client, [{"path": MAT, "value": 1500}], comment="less friction on small amounts")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["version"] == "dc-0002" and body["changes"] == [{"path": MAT, "before": 1000.0, "after": 1500.0}]
    new = client.get("/v1/settings/decision-config", headers=READ).json()
    assert new["version"] == "dc-0002" and new["based_on"] == "dc-0001"
    for k in ("version", "created_at", "based_on", "fit_report"):
        old.pop(k), new.pop(k)
    seg = next(s for s in new["segments"] if s["name"] == "retail_payment")
    seg["materiality_min_amount_eur"] = 1000.0
    assert new == old
    assert _configs(released) == ["dc-0001.json", "dc-0002.json"]
    hist = client.get("/v1/settings/decision-config/versions", headers=READ).json()
    top = hist["items"][0]
    assert hist["active"] == "dc-0002"
    assert top["comment"] == "less friction on small amounts" and top["key"] == "admin" and top["source"] == "patch"
    assert top["changes"] == body["changes"] and top["manual_thresholds"] is False


def test_bad_value_422_with_path_and_range(client: TestClient, released: Settings) -> None:
    r = _patch(client, [{"path": "segments[retail_payment].budgets.challenge_or_above", "value": 3}])
    assert r.status_code == 422
    err = r.json()["errors"][0]
    assert err["path"] == "segments[retail_payment].budgets.challenge_or_above"
    assert err["allowed"] == {"min": 0, "max": 1}
    assert _configs(released) == ["dc-0001.json"]
    assert _patch(client, [{"path": MAT, "value": 1}], comment="").status_code == 422


def test_dry_run_writes_nothing(client: TestClient, released: Settings) -> None:
    r = _patch(client, [{"path": "segments[*].budgets.cooling_off_or_above", "value": 0.005}], dry=True, comment="")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["dry_run"] is True and body["refit_segments"]
    assert any(c["path"].endswith(".budgets.cooling_off_or_above") for c in body["changes"])
    sim = body["simulation"]
    assert set(sim["before"]["segments"]) == set(sim["after"]["segments"])
    assert sum(sim["before"]["total"].values()) == sum(sim["after"]["total"].values()) > 0
    assert _configs(released) == ["dc-0001.json"]
    assert client.get("/v1/settings/decision-config", headers=READ).json()["version"] == "dc-0001"
    assert client.get("/v1/settings/decision-config/versions", headers=READ).json()["total"] == 1


def test_manual_thresholds_flagged(client: TestClient) -> None:
    r = _patch(client, [{"path": "segments[sme_payment].thresholds",
                         "value": [{"min": 0.5, "action": "HOLD"}, {"min": 0, "action": "ALLOW"}]}])
    assert r.status_code == 200, r.text
    assert r.json()["manual_thresholds"] is True
    assert client.get("/v1/settings/decision-config/versions", headers=READ).json()["items"][0]["manual_thresholds"] is True


def _decide_full(c: TestClient, pid: str) -> dict:
    req = {**control_requests()["andreas_usual_supplier"], "payment_id": pid}
    r = c.post("/v1/serving/decisions", json=req, headers=DATA)
    assert r.status_code == 200, r.text
    return r.json()


def _decide(c: TestClient, pid: str) -> str:
    return _decide_full(c, pid)["decision"]


def test_rollback_restores_previous_behaviour(client: TestClient) -> None:
    first = _decide_full(client, "pmt_settings_1")
    # the decision on dc-0001 depends on the score of the sample's tiny model; all that matters is that it is not
    # HOLD, otherwise the tightening below changes nothing and the rollback is not visible
    assert first["decision"] != "HOLD"
    # the HOLD threshold is below the actual score (raw probability of the sample model), not a hard-coded number
    hold_min = round(first["risk_score"] / 2, 6)
    assert hold_min > 0
    r = _patch(client, [{"path": "segments[*].materiality_min_amount_eur", "value": 0},
                        {"path": "segments[*].thresholds",
                         "value": [{"min": hold_min, "action": "HOLD"}, {"min": 0, "action": "ALLOW"}]}],
               comment="stricter")
    assert r.status_code == 200, r.text
    assert _decide(client, "pmt_settings_2") == "HOLD"
    # on dc-0002 (HOLD everywhere) Maria and the IBAN swap pass, on dc-0001 they do not: rollback is a control-case
    # regression
    r = client.post("/v1/settings/decision-config/versions/dc-0001/activate", json={"comment": "rollback"}, headers=ADMIN)
    assert r.status_code == 409 and r.json()["error"] == "control_cases_failed", r.text
    r = client.post("/v1/settings/decision-config/versions/dc-0001/activate",
                    json={"comment": "rollback", "force": True, "reason": "restore previous behaviour"}, headers=ADMIN)
    assert r.status_code == 200, r.text
    assert r.json()["previous"] == "dc-0002" and r.json()["active"] == "dc-0001"
    assert _decide(client, "pmt_settings_3") == first["decision"]
    hist = client.get("/v1/settings/decision-config/versions", headers=READ).json()
    assert hist["active"] == "dc-0001" and hist["activations"][0]["comment"] == "rollback"
    assert client.post("/v1/settings/decision-config/versions/dc-0099/activate", json={"comment": "x"},
                       headers=ADMIN).status_code == 404


def test_read_and_data_keys_cannot_change(client: TestClient, released: Settings) -> None:
    for h in (READ, DATA):
        assert _patch(client, [{"path": MAT, "value": 1500}], headers=h).status_code == 403
        assert _patch(client, [{"path": MAT, "value": 1500}], headers=h, dry=True).status_code == 403
        assert client.post("/v1/settings/decision-config/versions/dc-0001/activate", json={"comment": "x"},
                           headers=h).status_code == 403
    assert _configs(released) == ["dc-0001.json"]


def test_put_still_works_and_is_recorded(client: TestClient) -> None:
    cfg = client.get("/v1/settings/decision-config", headers=READ).json()
    cfg["holdout_share"] = 0.02
    r = client.put("/v1/settings/decision-config", json=cfg, headers=ADMIN)
    assert r.status_code == 200
    top = client.get("/v1/settings/decision-config/versions", headers=READ).json()["items"][0]
    assert top["source"] == "put" and top["changes"] == [{"path": "holdout_share", "before": 0.01, "after": 0.02}]
    assert client.post("/v1/settings/decision-config/simulate", headers=ADMIN).status_code == 200


def test_unreported_fraud_share_in_catalog_and_patch_refits(client: TestClient) -> None:
    """The unreported-fraud adjustment is edited via PATCH and, like budgets, recomputes thresholds;
    the source note does not trigger a recompute."""
    path = "segments[retail_payment].budgets.expected_unreported_fraud_share"
    src = "segments[retail_payment].budgets.expected_unreported_fraud_source"
    cat = client.get("/v1/settings", headers=READ).json()
    flat = {s["path"]: s for sec in cat["sections"] for s in sec["settings"]}
    assert flat[path]["allowed"] == {"min": 0, "max": 1} and flat[path]["unit"] == "share"
    assert flat[path]["current"] == 0.0 and src in flat
    r = _patch(client, [{"path": path, "value": 0.00937}, {"path": src, "value": "holdout estimate"}], dry=True)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["refit_segments"] == ["retail_payment"]
    seg = next(s for s in body["config"]["fit_report"]["segments"] if s["segment"] == "retail_payment")
    assert seg["budget"]["expected_unreported_fraud_share"] == 0.00937
    assert seg["budget"]["effective_cooling_off_or_above"] == pytest.approx(
        seg["budget"]["cooling_off_or_above"] + 0.00937)
    assert body["simulation"]["after"]["segments"]["retail_payment"]["budget"]["expected_unreported_fraud_share"] \
        == 0.00937
    r = _patch(client, [{"path": src, "value": "2026 study"}], dry=True)
    assert r.status_code == 200, r.text
    assert r.json()["refit_segments"] == []
    assert _patch(client, [{"path": path, "value": 1.5}], dry=True).status_code == 422
