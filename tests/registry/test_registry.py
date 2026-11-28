"""Реестр моделей на образцах tests/fixtures/data/{registry,models}."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ti import registry as R
from ti.contracts import (
    REGISTRY_SCHEMA_VERSION,
    CheckResult,
    ContractMismatch,
    ControlCaseResult,
    ModelName,
    ModelStatus,
    ModelVersions,
    PaymentAction,
    RegistryState,
    read_training_report,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    shutil.copytree(FIX / "models", data / "models")
    return data


@pytest.fixture()
def reg(root: Path) -> Path:
    return root / "registry" / "registry.json"


def make_package(root: Path, version: str, run: str = "tr_0002") -> Path:
    """Копия пакета образца под другой версией (manifest и report переписаны)."""
    name = version.rsplit("-", 1)[0]
    src = FIX / "models" / f"{name}-0001"
    dst = root / "models" / version
    shutil.copytree(src, dst)
    for f in ("manifest.json", "report.json"):
        raw = json.loads((dst / f).read_text())
        if f == "manifest.json":
            raw["version"] = version
            raw["training_run_id"] = run
        else:
            raw["model_version"] = version
        (dst / f).write_text(json.dumps(raw))
    return dst


def report(root: Path, version: str):
    return read_training_report(root / "models" / version)


def register_all(reg: Path, root: Path, versions: list[str]) -> None:
    for v in versions:
        R.register(reg, root / "models" / v, data_root=root, actor="test")


def release(reg: Path, root: Path, version: str, config: str | None = None) -> None:
    R.approve(reg, version, report(root, version), actor="alice")
    if config is not None:
        R.attach_decision_config(reg, version, config)
    R.promote(reg, version, actor="alice")


def test_load_state_missing_and_fixture(tmp_path: Path) -> None:
    assert R.load_state(tmp_path / "nope.json") == RegistryState()
    state = R.load_state(FIX / "registry" / "registry.json")
    assert {e.status for e in state.entries} == {ModelStatus.CHAMPION}
    assert R.active_release(FIX / "registry" / "registry.json").models == ModelVersions(
        fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001"
    )
    assert R.active_release(FIX / "registry" / "registry.json").decision_config_version == "dc-0001"
    assert R.release_versions(FIX / "registry" / "registry.json", "tr_0001").fraud == "fraud-0001"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": "2.0", "entries": []}))
    with pytest.raises(ContractMismatch):
        R.load_state(bad)


def test_next_model_version(reg: Path, root: Path, tmp_path: Path) -> None:
    assert R.next_model_version(reg, tmp_path / "empty", ModelName.FRAUD) == "fraud-0001"
    assert R.next_model_version(reg, root / "models", ModelName.FRAUD) == "fraud-0002"
    assert R.next_model_version(reg, root / "models", ModelName.SCAM_TYPE) == "scam_type-0002"
    make_package(root, "mule-0007")
    assert R.next_model_version(reg, root / "models", ModelName.MULE) == "mule-0008"
    # реестр тоже учитывается, даже если папки нет
    fixture_reg = FIX / "registry" / "registry.json"
    assert R.next_model_version(fixture_reg, tmp_path / "empty", ModelName.FRAUD) == "fraud-0002"


def test_register(reg: Path, root: Path) -> None:
    entry = R.register(reg, root / "models" / "fraud-0001", data_root=root, actor="trainer")
    assert entry.status == ModelStatus.CANDIDATE and entry.package_dir == "models/fraud-0001"
    assert entry.training_run_id == "tr_0001" and entry.feature_set_version == "fs-1.0"
    assert R.get_entry(reg, "fraud-0001") == entry
    with pytest.raises(R.RegistryError):
        R.register(reg, root / "models" / "fraud-0001", data_root=root)
    with pytest.raises(R.RegistryError):
        R.get_entry(reg, "fraud-0099")
    state = R.load_state(reg)
    assert [(h.action, h.version, h.actor) for h in state.history] == [("register", "fraud-0001", "trainer")]


def test_approve_rules(reg: Path, root: Path) -> None:
    register_all(reg, root, ["fraud-0001", "mule-0001"])
    rep = report(root, "fraud-0001")
    with pytest.raises(R.RegistryError):
        R.approve(reg, "fraud-0001", report(root, "mule-0001"), actor="a")  # чужой отчёт
    blocked = rep.model_copy(update={"checks": [CheckResult(check_id="log_loss_not_worse", passed=False, blocking=True)]})
    with pytest.raises(R.RegistryError, match="log_loss_not_worse"):
        R.approve(reg, "fraud-0001", blocked, actor="a")
    failed_case = rep.model_copy(update={"control_cases": [
        ControlCaseResult(case_id="maria", passed=False, decision=PaymentAction.WARN, risk_score=0.1)
    ]})
    with pytest.raises(R.RegistryError, match="control_case:maria"):
        R.approve(reg, "fraud-0001", failed_case, actor="a")
    # неблокирующий провал не мешает
    soft = rep.model_copy(update={"checks": [CheckResult(check_id="dominant_feature", passed=False, blocking=False)]})
    assert R.get_entry(reg, "fraud-0001").status == ModelStatus.CANDIDATE
    assert R.approve(reg, "fraud-0001", soft, actor="a").status == ModelStatus.CHALLENGER
    with pytest.raises(R.RegistryError):
        R.approve(reg, "fraud-0001", rep, actor="a")  # уже CHALLENGER
    with pytest.raises(R.RegistryError):
        R.promote(reg, "mule-0001", actor="a")  # ещё CANDIDATE


def test_full_release_promote_and_rollback(reg: Path, root: Path) -> None:
    v1 = ["mule-0001", "fraud-0001", "scam_type-0001"]
    register_all(reg, root, v1)
    assert R.active_release(reg).models is None
    R.approve(reg, "fraud-0001", report(root, "fraud-0001"), actor="a")
    with pytest.raises(R.RegistryError, match="конфигурация"):
        R.promote(reg, "fraud-0001", actor="a")  # fraud без конфигурации решений не выпускается
    assert R.get_entry(reg, "fraud-0001").status == ModelStatus.CHALLENGER
    for v in v1:
        R.attach_decision_config(reg, v, "dc-0001")
        if R.get_entry(reg, v).status == ModelStatus.CANDIDATE:
            R.approve(reg, v, report(root, v), actor="alice")
        R.promote(reg, v, actor="alice")
    rel = R.active_release(reg)
    assert rel.models == ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
    assert rel.decision_config_version == "dc-0001"

    for v in ("fraud-0002", "fraud-0003"):
        make_package(root, v)
        register_all(reg, root, [v])
    release(reg, root, "fraud-0002", "dc-0002")
    assert R.get_entry(reg, "fraud-0001").status == ModelStatus.RETIRED
    assert R.champion(reg, ModelName.FRAUD).version == "fraud-0002"
    assert R.active_release(reg).decision_config_version == "dc-0002"
    release(reg, root, "fraud-0003", "dc-0003")
    assert R.active_release(reg).decision_config_version == "dc-0003"

    back = R.rollback(reg, ModelName.FRAUD, actor="bob")
    assert back.version == "fraud-0002" and back.status == ModelStatus.CHAMPION
    assert R.get_entry(reg, "fraud-0003").status == ModelStatus.RETIRED
    assert R.active_release(reg).decision_config_version == "dc-0002"
    # второй откат идёт дальше назад, а не обратно на снятую fraud-0003
    back = R.rollback(reg, ModelName.FRAUD, actor="bob")
    assert back.version == "fraud-0001" and R.active_release(reg).decision_config_version == "dc-0001"
    with pytest.raises(R.RegistryError):
        R.rollback(reg, ModelName.FRAUD, actor="bob")
    with pytest.raises(R.RegistryError):
        R.rollback(reg, ModelName.MULE, actor="bob")  # прежней версии нет

    champions = [e.version for e in R.load_state(reg).entries if e.status == ModelStatus.CHAMPION]
    assert sorted(champions) == ["fraud-0001", "mule-0001", "scam_type-0001"]
    actions = [h.action for h in R.load_state(reg).history]
    assert {"register", "approve", "promote", "retire", "rollback", "attach_config"} <= set(actions)
    assert all(h.actor for h in R.load_state(reg).history)


def test_non_fraud_promote_keeps_active_config(reg: Path, root: Path) -> None:
    make_package(root, "mule-0002")
    register_all(reg, root, ["mule-0001", "fraud-0001", "mule-0002"])
    release(reg, root, "fraud-0001", "dc-0001")
    release(reg, root, "mule-0001")  # без конфигурации: для mule не требуется
    release(reg, root, "mule-0002", "dc-0005")
    assert R.active_release(reg).decision_config_version == "dc-0001"
    assert R.get_entry(reg, "mule-0001").status == ModelStatus.RETIRED


def test_list_models_and_release_versions(reg: Path, root: Path) -> None:
    for v in ("fraud-0002", "scam_type-0002", "mule-0002"):
        make_package(root, v, run="tr_0002")
    register_all(reg, root, ["mule-0001", "fraud-0001", "scam_type-0001", "mule-0002", "fraud-0002", "scam_type-0002"])
    assert [e.version for e in R.list_models(reg, ModelName.FRAUD)] == ["fraud-0002", "fraud-0001"]
    assert len(R.list_models(reg)) == 6
    assert R.list_models(reg)[0].version.endswith("0002")
    assert R.release_versions(reg, "tr_0002") == ModelVersions(
        fraud="fraud-0002", scam_type="scam_type-0002", mule="mule-0002"
    )
    assert R.release_versions(reg, "tr_0001").mule == "mule-0001"
    with pytest.raises(R.RegistryError):
        R.release_versions(reg, "tr_0404")


def test_atomic_write_and_failed_transaction(reg: Path, root: Path) -> None:
    register_all(reg, root, ["fraud-0001"])
    before = reg.read_text()
    with pytest.raises(R.RegistryError):
        R.promote(reg, "fraud-0001", actor="a")  # CANDIDATE → нельзя
    assert reg.read_text() == before  # отказ не меняет файл
    assert [p.name for p in reg.parent.iterdir()] == ["registry.json"]  # временных файлов нет
    raw = json.loads(before)
    assert raw["schema_version"] == REGISTRY_SCHEMA_VERSION and raw["entries"][0]["version"] == "fraud-0001"


def test_force_approve_is_recorded(reg: Path, root: Path) -> None:
    register_all(reg, root, ["fraud-0001"])
    rep = report(root, "fraud-0001")
    failed = rep.model_copy(update={
        "checks": [CheckResult(check_id="calibration", passed=False, blocking=True)],
        "control_cases": [ControlCaseResult(case_id="maria", passed=False, decision=PaymentAction.WARN, risk_score=0.1,
                                            threshold=0.31)],
    })
    with pytest.raises(R.RegistryError, match="force"):
        R.approve(reg, "fraud-0001", failed, actor="a")
    entry = R.approve(reg, "fraud-0001", failed, actor="bob", force=True, reason="демо")
    assert entry.status == ModelStatus.CHALLENGER
    assert entry.forced_approval == ["calibration", "control_case:maria"]
    ev = [h for h in R.load_state(reg).history if h.action == "approve"][-1]
    assert ev.actor == "bob" and ev.detail == "FORCED: calibration, control_case:maria; демо"
    assert R.get_entry(reg, "fraud-0001").forced_approval == entry.forced_approval


def test_force_without_failures_is_plain_approve(reg: Path, root: Path) -> None:
    register_all(reg, root, ["mule-0001"])
    rep = report(root, "mule-0001").model_copy(update={"checks": [], "control_cases": []})
    entry = R.approve(reg, "mule-0001", rep, actor="a", force=True)
    assert entry.forced_approval == []
    assert [h for h in R.load_state(reg).history if h.action == "approve"][-1].detail == ""


def test_set_active_decision_config(reg: Path, root: Path) -> None:
    with pytest.raises(R.RegistryError):
        R.set_active_decision_config(reg, "dc-0002", actor="a")  # нет CHAMPION fraud
    register_all(reg, root, ["fraud-0001"])
    rep = report(root, "fraud-0001").model_copy(update={"checks": [], "control_cases": []})
    R.approve(reg, "fraud-0001", rep, actor="a")
    R.attach_decision_config(reg, "fraud-0001", "dc-0001")
    R.promote(reg, "fraud-0001", actor="a")
    state = R.set_active_decision_config(reg, "dc-0002", actor="carol")
    assert state.active_decision_config == "dc-0002"
    assert R.load_state(reg).history[-1].action == "set_config"
    assert R.active_release(reg).decision_config_version == "dc-0002"
