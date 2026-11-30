"""Контрольные случаи завязаны на действующие настройки решений.

- черновик порогов, который создаёт обучение, наследует действующие настройки (надбавка
  expected_unreported_fraud_share, полы и минимумы threshold_fit, ...) — подбираются только пороги;
  контрольные случаи считаются на нём, в результате — версия настроек; при approve устаревший
  черновик строится заново от действующих настроек;
- PUT / PATCH / activate прогоняют контрольные случаи на новой конфигурации с CHAMPION: случай,
  который проходил и перестаёт проходить, → 409 control_cases_failed; force + reason — проходит и
  пишется в аудит; dry_run показывает результат; без моделей или без случаев — пропуск.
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
# На маленьком образце сегменты меньше минимумов подбора: человек разрешает подбор на своих платежах
# сегмента и задаёт надбавку на незаявленное мошенничество (смена бюджета → пороги пересчитываются) —
# с этим Мария получает COOLING_OFF (с порогами dc-0001 образца — WARN).
FIT_SMALL = [{"path": "threshold_fit.min_segment_payments", "value": 0},
             {"path": "threshold_fit.min_segment_fraud", "value": 0},
             {"path": SHARE, "value": 0.01}]
BREAK = [{"path": "threshold_fit.min_cooling_off_score", "value": 0.3}, {"path": SHARE, "value": 0.02}]
"""Пол порога паузы выше оценки Марии: пороги пересчитываются, она получает CHALLENGE — случай ломается
настройками, а не моделью."""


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
                   json={"comment": "тест", "changes": changes, **extra}, headers=ADMIN)


def _case(body: dict, case_id: str = MARIA) -> dict:
    return next(c for c in body["cases"] if c["case_id"] == case_id)


def _active(s: Settings) -> str | None:
    return registry.active_release(pipeline._reg(s)).decision_config_version


# ---------------------------------------------------------------------------
# Обучение и approve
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
    assert seg["retail_payment"].budgets.expected_unreported_fraud_share == 0.01  # надбавка человека
    assert draft.threshold_fit == active.threshold_fit
    assert [s.materiality_min_amount_eur for s in draft.segments] == \
        [s.materiality_min_amount_eur for s in active.segments]
    assert draft.models.fraud == run.models["fraud"] and draft.status.value == "DRAFT"

    rep = read_training_report(paths.model_package_dir(run.models["fraud"], released.data_root))
    maria = next(c for c in rep.control_cases if c.case_id == MARIA)
    assert maria.passed, maria.detail
    assert maria.decision_config_version == draft.version and f"настройки {draft.version}" in maria.detail
    assert maria.segment == "retail_payment" and maria.threshold is not None
    assert f"control_case:{MARIA}" not in rep.blocking_failures


def _maria_score_after_training(released: Settings, tmp_path: Path) -> float:
    """Оценка Марии моделью, которую даст обучение на образце, — на отдельной копии данных (обучение
    детерминировано)."""
    probe = Settings(data_root=tmp_path / "probe", iban_hash_key=IBAN_KEY)
    shutil.copytree(released.data_root, probe.data_root)
    run = pipeline.run_training("ds_0001", probe, params=FAST)
    rep = read_training_report(paths.model_package_dir(run.models["fraud"], probe.data_root))
    return next(c for c in rep.control_cases if c.case_id == MARIA).risk_score


def test_approve_rebuilds_stale_draft_from_active_settings(client: TestClient, released: Settings,
                                                           tmp_path: Path) -> None:
    """Обучение на настройках, где Мария не проходит, потом человек правит действующие настройки:
    approve строит черновик заново от них, и случай уже не требует force.

    Настройки на момент обучения выбираются по фактической оценке Марии новой моделью (а не по
    случайности крошечного образца): порог паузы действующих настроек строго выше её оценки. Сегменты
    образца меньше минимумов подбора — черновик обучения берёт пороги действующих настроек как есть."""
    score = _maria_score_after_training(released, tmp_path)
    cool = round(score + 0.01, 6)
    assert cool < 1.0, score
    challenge = round(min(0.12, cool / 2), 6)
    ladder = [{"min": round((cool + 1) / 2, 6), "action": "HOLD"}, {"min": cool, "action": "COOLING_OFF"},
              {"min": challenge, "action": "CHALLENGE"}, {"min": round(challenge / 2, 6), "action": "WARN"},
              {"min": 0, "action": "ALLOW"}]
    # на действующей модели образца это может ломать другие случаи — не предмет теста
    assert _patch(client, [{"path": "segments[*].thresholds", "value": ladder}], force=True,
                  reason="настройки на момент обучения").status_code == 200

    run = pipeline.run_training("ds_0001", released, params=FAST)
    fraud = run.models["fraud"]
    pkg = paths.model_package_dir(fraud, released.data_root)
    rep0 = read_training_report(pkg)
    maria0 = next(c for c in rep0.control_cases if c.case_id == MARIA)
    assert maria0.risk_score == pytest.approx(score)
    assert f"control_case:{MARIA}" in rep0.blocking_failures

    assert maria0.decision != "COOLING_OFF" and maria0.threshold == pytest.approx(cool)

    # человек разрешает подбор на малом образце и задаёт надбавку: пороги подбираются заново
    assert _patch(client, FIT_SMALL, force=True, reason="прочие случаи образца").status_code == 200
    active = _active(released)
    entry = pipeline.run_approve(fraud, released, actor="t", force=True, reason="прочие проверки образца")
    rep = read_training_report(pkg)
    draft = pipeline.storage(released).decision_configs.get(rep.decision_config_version)
    assert draft.based_on == active and draft.version != run.decision_config_version
    assert f"control_case:{MARIA}" not in entry.forced_approval
    assert f"control_case:{MARIA}" not in rep.blocking_failures
    # все три модели запуска — на новом черновике; повтор approve черновик не пересоздаёт
    for v in run.models.values():
        assert read_training_report(paths.model_package_dir(v, released.data_root)).decision_config_version \
            == draft.version
    assert pipeline.refresh_release_draft(run.models["mule"], released) is None


# ---------------------------------------------------------------------------
# PATCH / PUT / activate
# ---------------------------------------------------------------------------


def test_patch_breaking_case_rejected_dry_run_shows_force_audited(client: TestClient, released: Settings) -> None:
    assert _patch(client, FIT_SMALL).status_code == 200  # dc-0002: Мария проходит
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
    assert _active(released) == good  # ничего не записано

    assert _patch(client, BREAK, force=True).status_code == 422  # force без reason
    r = _patch(client, BREAK, force=True, reason="решение комитета: крупные — без пауз")
    assert r.status_code == 200, r.text
    cc = r.json()["control_cases"]
    assert cc["status"] == "forced" and cc["config_version"] == r.json()["version"]
    assert _case(cc)["decision_config_version"] == r.json()["version"]
    forced = r.json()["version"]

    ev = registry.load_state(pipeline._reg(released)).history[-1]
    assert ev.action == "set_config" and ev.version == forced
    assert ev.detail.startswith(f"from {good};") and "FORCED control_cases: " + MARIA in ev.detail
    audit = client.get("/v1/audit", headers=ADMIN, params={"event": "config", "subject": forced}).json()["items"]
    assert audit and "решение комитета" in audit[-1]["detail"]["detail"]

    # откат на версию, где Мария проходит, — без force; это откат и в аудите
    r = client.post(f"/v1/settings/decision-config/versions/{good}/activate", json={"comment": "вернуть"},
                    headers=ADMIN)
    assert r.status_code == 200, r.text
    assert r.json()["control_cases"]["status"] == "passed" and _active(released) == good
    assert client.get("/v1/audit", headers=ADMIN, params={"event": "config_rollback", "subject": good}).json()["items"]
    # и обратно — регрессия: 409; dry_run ничего не меняет
    url = f"/v1/settings/decision-config/versions/{forced}/activate"
    assert client.post(url, json={"comment": "x"}, headers=ADMIN).status_code == 409
    r = client.post(url + "?dry_run=true", json={"comment": "x"}, headers=ADMIN)
    assert r.status_code == 200 and r.json()["control_cases"]["regressions"] == [MARIA]
    assert _active(released) == good


def test_put_breaking_case_rejected_then_forced(client: TestClient, released: Settings) -> None:
    assert _patch(client, FIT_SMALL).status_code == 200
    cfg = client.get("/v1/settings/decision-config", headers=ADMIN).json()
    for seg in cfg["segments"]:  # пауза только с 0.9
        seg["thresholds"] = [{"min": 0.95, "action": "HOLD"}, {"min": 0.9, "action": "COOLING_OFF"},
                             {"min": 0, "action": "ALLOW"}]
    r = client.put("/v1/settings/decision-config", json=cfg, headers=ADMIN)
    assert r.status_code == 409 and r.json()["error"] == "control_cases_failed", r.text
    r = client.put("/v1/settings/decision-config?dry_run=true", json=cfg, headers=ADMIN)
    assert r.status_code == 200 and MARIA in r.json()["control_cases"]["regressions"]
    r = client.put("/v1/settings/decision-config", json=cfg, headers=ADMIN,
                   params={"force": "true", "reason": "проверка PUT"})
    assert r.status_code == 200, r.text
    assert r.json()["control_cases"]["status"] == "forced"


def test_case_failing_before_does_not_block(client: TestClient) -> None:
    """На порогах dc-0001 образца случаи не проходят и сейчас: правка их не ломает — не блокируется."""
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
