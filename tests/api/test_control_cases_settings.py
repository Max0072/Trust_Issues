"""Control cases are tied to the active decision settings.

- the threshold draft created by training inherits the active settings (the
  expected_unreported_fraud_share allowance, threshold_fit floors and minimums, ...): only thresholds are
  fitted; control cases are evaluated on it and the result records the settings version; on approve a stale
  draft is rebuilt from the active settings;
- PUT / PATCH / activate run the control cases on the new config with the CHAMPION: a case
  that passed and stops passing → 409 control_cases_failed; force + reason goes through and
  is written to the audit; dry_run shows the result; with no models or no cases the check is skipped.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from ti import registry
from ti.api import config_guard, create_app, pipeline
from ti.api.pipeline import Settings
from ti.api.service import AuthConfig
from ti.contracts import TrainingParams, paths, read_training_report

from .conftest import ADMIN, ADMIN_KEY, DATA_KEY, FIX, IBAN_KEY

FAST = TrainingParams(iterations=30, depth=4, learning_rate=0.2)
MARIA = "maria_safe_account"
SHARE = "segments[retail_payment].budgets.expected_unreported_fraud_share"
# On the small fixture the segments are below the fitting minimums: a human allows fitting on the segment's
# own payments and sets the allowance for unreported fraud (a budget change → thresholds are refitted);
# with this Maria gets COOLING_OFF (with the fixture's dc-0001 thresholds, WARN).
FIT_SMALL = [{"path": "threshold_fit.min_segment_payments", "value": 0},
             {"path": "threshold_fit.min_segment_fraud", "value": 0},
             {"path": SHARE, "value": 0.01}]
BREAK = [{"path": "threshold_fit.min_cooling_off_score", "value": 0.3}, {"path": SHARE, "value": 0.02}]
"""The pause threshold floor is above Maria's score: thresholds are refitted and she gets CHALLENGE; the case is
broken by settings, not by the model."""


@pytest.fixture
def released(tmp_path: Path) -> Settings:
    root = tmp_path / "data"
    shutil.copytree(FIX / "data", root)
    return Settings(data_root=root, iban_hash_key=IBAN_KEY)


@pytest.fixture
def client(released: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(released, AuthConfig(data_key=DATA_KEY, admin_key=ADMIN_KEY))) as c:
        yield c


def _patch(c: TestClient, changes: list[dict], *, dry: bool = False, **extra: Any):  # type: ignore[no-untyped-def]
    return c.patch("/v1/settings/decision-config" + ("?dry_run=true" if dry else ""),
                   json={"comment": "test", "changes": changes, **extra}, headers=ADMIN)


def _case(body: dict, case_id: str = MARIA) -> dict:
    return next(c for c in body["cases"] if c["case_id"] == case_id)


def _active(s: Settings) -> str | None:
    return registry.active_release(pipeline._reg(s)).decision_config_version


# ---------------------------------------------------------------------------
# Training and approve
# ---------------------------------------------------------------------------


def test_training_draft_inherits_active_settings_and_case_passes(client: TestClient, released: Settings) -> None:
    r = _patch(client, FIT_SMALL)
    assert r.status_code == 200, r.text
    assert r.json()["control_cases"]["regressions"] == []
    active = pipeline.active_decision_config(released)
    assert active is not None and active.version == "dc-0002"

    run = pipeline.run_training("ds_0001", released, params=FAST)
    draft = pipeline.storage(released).decision_configs.get(run.decision_config_version)
    assert draft.based_on == active.version
    seg = {s.name: s for s in draft.segments}
    assert seg["retail_payment"].budgets.expected_unreported_fraud_share == 0.01  # the human-set allowance
    assert draft.threshold_fit == active.threshold_fit
    assert [s.materiality_min_amount_eur for s in draft.segments] == \
        [s.materiality_min_amount_eur for s in active.segments]
    assert draft.models.fraud == run.models["fraud"] and draft.status.value == "DRAFT"

    rep = read_training_report(paths.model_package_dir(run.models["fraud"], released.data_root))
    maria = next(c for c in rep.control_cases if c.case_id == MARIA)
    assert maria.passed, maria.detail
    assert maria.decision_config_version == draft.version and f"settings {draft.version}" in maria.detail
    assert maria.segment == "retail_payment" and maria.threshold is not None
    assert f"control_case:{MARIA}" not in rep.blocking_failures


def _maria_score_after_training(released: Settings, tmp_path: Path) -> float:
    """Maria's score from the model that training on the fixture will produce, computed on a separate copy of the
    data (training is deterministic)."""
    probe = Settings(data_root=tmp_path / "probe", iban_hash_key=IBAN_KEY)
    shutil.copytree(released.data_root, probe.data_root)
    run = pipeline.run_training("ds_0001", probe, params=FAST)
    rep = read_training_report(paths.model_package_dir(run.models["fraud"], probe.data_root))
    return next(c for c in rep.control_cases if c.case_id == MARIA).risk_score


def test_approve_rebuilds_stale_draft_from_active_settings(client: TestClient, released: Settings,
                                                           tmp_path: Path) -> None:
    """Training on settings where Maria does not pass, then a human edits the active settings:
    approve rebuilds the draft from them, and the case no longer needs force.

    The settings at training time are chosen from Maria's actual score under the new model (not from
    the chance of a tiny fixture): the active settings' pause threshold is strictly above her score. The
    fixture's segments are below the fitting minimums, so the training draft takes the active thresholds as is."""
    score = _maria_score_after_training(released, tmp_path)
    cool = round(score + 0.01, 6)
    assert cool < 1.0, score
    challenge = round(min(0.12, cool / 2), 6)
    ladder = [{"min": round((cool + 1) / 2, 6), "action": "HOLD"}, {"min": cool, "action": "COOLING_OFF"},
              {"min": challenge, "action": "CHALLENGE"}, {"min": round(challenge / 2, 6), "action": "WARN"},
              {"min": 0, "action": "ALLOW"}]
    # on the fixture's active model this may break other cases; not what this test checks
    assert _patch(client, [{"path": "segments[*].thresholds", "value": ladder}], force=True,
                  reason="settings at training time").status_code == 200

    run = pipeline.run_training("ds_0001", released, params=FAST)
    fraud = run.models["fraud"]
    pkg = paths.model_package_dir(fraud, released.data_root)
    rep0 = read_training_report(pkg)
    maria0 = next(c for c in rep0.control_cases if c.case_id == MARIA)
    assert maria0.risk_score == pytest.approx(score)
    assert f"control_case:{MARIA}" in rep0.blocking_failures

    assert maria0.decision != "COOLING_OFF" and maria0.threshold == pytest.approx(cool)

    # a human allows fitting on the small fixture and sets the allowance: thresholds are fitted again
    assert _patch(client, FIT_SMALL, force=True, reason="other sample cases").status_code == 200
    active = _active(released)
    entry = pipeline.run_approve(fraud, released, actor="t", force=True, reason="other sample checks")
    rep = read_training_report(pkg)
    draft = pipeline.storage(released).decision_configs.get(rep.decision_config_version)
    assert draft.based_on == active and draft.version != run.decision_config_version
    assert f"control_case:{MARIA}" not in entry.forced_approval
    assert f"control_case:{MARIA}" not in rep.blocking_failures
    # all three models of the run are on the new draft; a repeated approve does not recreate the draft
    for v in run.models.values():
        assert read_training_report(paths.model_package_dir(v, released.data_root)).decision_config_version \
            == draft.version
    assert pipeline.refresh_release_draft(run.models["mule"], released) is None


# ---------------------------------------------------------------------------
# PATCH / PUT / activate
# ---------------------------------------------------------------------------


def test_patch_breaking_case_rejected_dry_run_shows_force_audited(client: TestClient, released: Settings) -> None:
    assert _patch(client, FIT_SMALL).status_code == 200  # dc-0002: Maria passes
    good = _active(released)

    dry = _patch(client, BREAK, dry=True)
    assert dry.status_code == 200, dry.text
    cc = dry.json()["control_cases"]
    assert cc["status"] == "failed" and MARIA in cc["regressions"] and cc["base_version"] == good
    m = _case(cc)
    assert (m["passed"], m["passed_before"]) == (False, True) and m["decision"] != "COOLING_OFF"
    assert m["risk_score"] > 0 and m["threshold"] is not None and m["segment"] == "retail_payment"
    assert m["decision_config_version"] == config_guard.PROPOSED
    assert _active(released) == good

    r = _patch(client, BREAK)
    assert r.status_code == 409, r.text
    body = r.json()
    assert body["error"] == "control_cases_failed" and MARIA in body["message"]
    assert "risk_score=" in body["message"] and MARIA in body["control_cases"]["regressions"]
    assert _active(released) == good  # nothing was written

    assert _patch(client, BREAK, force=True).status_code == 422  # force without reason
    r = _patch(client, BREAK, force=True, reason="committee decision: large amounts without pauses")
    assert r.status_code == 200, r.text
    cc = r.json()["control_cases"]
    assert cc["status"] == "forced" and cc["config_version"] == r.json()["version"]
    assert _case(cc)["decision_config_version"] == r.json()["version"]
    forced = r.json()["version"]

    ev = registry.load_state(pipeline._reg(released)).history[-1]
    assert ev.action == "set_config" and ev.version == forced
    assert ev.detail.startswith(f"from {good};") and "FORCED control_cases: " + MARIA in ev.detail
    audit = client.get("/v1/audit", headers=ADMIN, params={"event": "config", "subject": forced}).json()["items"]
    assert audit and "committee decision" in audit[-1]["detail"]["detail"]

    # rolling back to a version where Maria passes needs no force; the audit records it as a rollback
    r = client.post(f"/v1/settings/decision-config/versions/{good}/activate", json={"comment": "restore"},
                    headers=ADMIN)
    assert r.status_code == 200, r.text
    assert r.json()["control_cases"]["status"] == "passed" and _active(released) == good
    assert client.get("/v1/audit", headers=ADMIN, params={"event": "config_rollback", "subject": good}).json()["items"]
    # and back again is a regression: 409; dry_run changes nothing
    url = f"/v1/settings/decision-config/versions/{forced}/activate"
    assert client.post(url, json={"comment": "x"}, headers=ADMIN).status_code == 409
    r = client.post(url + "?dry_run=true", json={"comment": "x"}, headers=ADMIN)
    assert r.status_code == 200 and r.json()["control_cases"]["regressions"] == [MARIA]
    assert _active(released) == good


def test_put_breaking_case_rejected_then_forced(client: TestClient, released: Settings) -> None:
    assert _patch(client, FIT_SMALL).status_code == 200
    cfg = client.get("/v1/settings/decision-config", headers=ADMIN).json()
    for seg in cfg["segments"]:  # pause only from 0.9
        seg["thresholds"] = [{"min": 0.95, "action": "HOLD"}, {"min": 0.9, "action": "COOLING_OFF"},
                             {"min": 0, "action": "ALLOW"}]
    r = client.put("/v1/settings/decision-config", json=cfg, headers=ADMIN)
    assert r.status_code == 409 and r.json()["error"] == "control_cases_failed", r.text
    r = client.put("/v1/settings/decision-config?dry_run=true", json=cfg, headers=ADMIN)
    assert r.status_code == 200 and MARIA in r.json()["control_cases"]["regressions"]
    r = client.put("/v1/settings/decision-config", json=cfg, headers=ADMIN,
                   params={"force": "true", "reason": "PUT check"})
    assert r.status_code == 200, r.text
    assert r.json()["control_cases"]["status"] == "forced"


def test_case_failing_before_does_not_block(client: TestClient) -> None:
    """On the fixture's dc-0001 thresholds the cases already fail: an edit does not break them, so it is not blocked."""
    r = _patch(client, BREAK)
    assert r.status_code == 200, r.text
    cc = r.json()["control_cases"]
    assert cc["status"] == "passed" and cc["regressions"] == [] and MARIA in cc["still_failing"]
    assert cc["warnings"]


def test_skipped_without_control_cases(client: TestClient, released: Settings) -> None:
    assert _patch(client, FIT_SMALL).status_code == 200
    for d in (paths.datasets_root(released.data_root)).iterdir():
        (d / "control_cases.json").unlink(missing_ok=True)
    r = _patch(client, BREAK)
    assert r.status_code == 200, r.text
    cc = r.json()["control_cases"]
    assert cc["status"] == "skipped" and cc["cases"] == [] and cc["warnings"]


def test_skipped_without_models(tmp_path: Path, released: Settings) -> None:
    empty = Settings(data_root=tmp_path / "empty", iban_hash_key=IBAN_KEY)
    cfg = pipeline.active_decision_config(released)
    assert cfg is not None
    res = config_guard.check(empty, cfg)
    assert res["status"] == "skipped" and res["models"] is None and "CHAMPION" in res["warnings"][0]
    assert config_guard.enforce(res, force=False, reason="") == ""
