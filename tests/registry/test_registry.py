"""Model registry on the fixtures tests/fixtures/data/{registry,models}."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ti import registry as R
from ti.contracts import (
    FEATURE_SET_VERSION,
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
    """Copy of a fixture package under another version (manifest and report rewritten)."""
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
    # the registry counts too, even if the folder is missing
    fixture_reg = FIX / "registry" / "registry.json"
    assert R.next_model_version(fixture_reg, tmp_path / "empty", ModelName.FRAUD) == "fraud-0002"


def test_register(reg: Path, root: Path) -> None:
    entry = R.register(reg, root / "models" / "fraud-0001", data_root=root, actor="trainer")
    assert entry.status == ModelStatus.CANDIDATE and entry.package_dir == "models/fraud-0001"
    assert entry.training_run_id == "tr_0001" and entry.feature_set_version == FEATURE_SET_VERSION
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
        R.approve(reg, "fraud-0001", report(root, "mule-0001"), actor="a")  # someone else's report
    blocked = rep.model_copy(update={"checks": [CheckResult(check_id="log_loss_not_worse", passed=False, blocking=True)]})
    with pytest.raises(R.RegistryError, match="log_loss_not_worse"):
        R.approve(reg, "fraud-0001", blocked, actor="a")
    failed_case = rep.model_copy(update={"control_cases": [
        ControlCaseResult(case_id="maria", passed=False, decision=PaymentAction.WARN, risk_score=0.1)
    ]})
    with pytest.raises(R.RegistryError, match="control_case:maria"):
        R.approve(reg, "fraud-0001", failed_case, actor="a")
    # a non-blocking failure does not get in the way
    soft = rep.model_copy(update={"checks": [CheckResult(check_id="dominant_feature", passed=False, blocking=False)]})
    assert R.get_entry(reg, "fraud-0001").status == ModelStatus.CANDIDATE
    assert R.approve(reg, "fraud-0001", soft, actor="a").status == ModelStatus.CHALLENGER
    with pytest.raises(R.RegistryError):
        R.approve(reg, "fraud-0001", rep, actor="a")  # already CHALLENGER
    with pytest.raises(R.RegistryError):
        R.promote(reg, "mule-0001", actor="a")  # still CANDIDATE


RELEASE_NAMES = ("mule", "fraud", "scam_type")


def make_release(reg: Path, root: Path, n: int, config: str, *, approve: bool = True) -> list[str]:
    """Three packages of one run tr_000n, registered, with a config, approved."""
    run = f"tr_{n:04d}"
    versions = [f"{name}-{n:04d}" for name in RELEASE_NAMES]
    for v in versions:
        if n != 1:
            make_package(root, v, run=run)
    register_all(reg, root, versions)
    for v in versions:
        R.attach_decision_config(reg, v, config)
        if approve:
            R.approve(reg, v, report(root, v), actor="alice")
    return versions


def champions(reg: Path) -> ModelVersions | None:
    return R.active_release(reg).models


def test_full_release_promote_and_rollback(reg: Path, root: Path) -> None:
    v1 = ["mule-0001", "fraud-0001", "scam_type-0001"]
    register_all(reg, root, v1)
    assert R.active_release(reg).models is None
    for v in v1:
        R.approve(reg, v, report(root, v), actor="a")
    with pytest.raises(R.RegistryError, match="decision configuration"):
        R.promote(reg, "fraud-0001", actor="a")  # fraud is not released without a decision config
    assert R.get_entry(reg, "fraud-0001").status == ModelStatus.CHALLENGER
    for v in v1:
        R.attach_decision_config(reg, v, "dc-0001")
    R.promote(reg, "mule-0001", actor="alice")  # any version of the release promotes all three
    rel = R.active_release(reg)
    assert rel.models == ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
    assert rel.decision_config_version == "dc-0001"
    before = reg.read_text()
    R.promote(reg, "fraud-0001", actor="alice")  # release already live: no changes
    assert reg.read_text() == before

    make_release(reg, root, 2, "dc-0002")
    make_release(reg, root, 3, "dc-0003")
    R.promote(reg, "fraud-0002", actor="alice")
    assert champions(reg) == ModelVersions(fraud="fraud-0002", scam_type="scam_type-0002", mule="mule-0002")
    assert {R.get_entry(reg, v).status for v in v1} == {ModelStatus.RETIRED}
    assert R.active_release(reg).decision_config_version == "dc-0002"
    R.promote(reg, "scam_type-0003", actor="alice")
    assert champions(reg) == ModelVersions(fraud="fraud-0003", scam_type="scam_type-0003", mule="mule-0003")
    assert R.active_release(reg).decision_config_version == "dc-0003"

    back = R.rollback(reg, ModelName.FRAUD, actor="bob")
    assert back.version == "fraud-0002" and back.status == ModelStatus.CHAMPION
    assert champions(reg) == ModelVersions(fraud="fraud-0002", scam_type="scam_type-0002", mule="mule-0002")
    assert {R.get_entry(reg, f"{n}-0003").status for n in RELEASE_NAMES} == {ModelStatus.RETIRED}
    assert R.active_release(reg).decision_config_version == "dc-0002"
    # the second rollback goes further back, not forward to the withdrawn release 0003
    back = R.rollback(reg, ModelName.MULE, actor="bob")
    assert back.version == "mule-0001"
    assert champions(reg) == ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
    assert R.active_release(reg).decision_config_version == "dc-0001"
    with pytest.raises(R.RegistryError):
        R.rollback(reg, ModelName.FRAUD, actor="bob")

    champs = [e.version for e in R.load_state(reg).entries if e.status == ModelStatus.CHAMPION]
    assert sorted(champs) == ["fraud-0001", "mule-0001", "scam_type-0001"]
    actions = [h.action for h in R.load_state(reg).history]
    assert {"register", "approve", "promote", "retire", "rollback", "attach_config"} <= set(actions)
    assert all(h.actor for h in R.load_state(reg).history)


def test_rollback_one_model_keeps_release_consistent(reg: Path, root: Path) -> None:
    """Review decision #1: `ti models rollback fraud` after two releases left scam_type and mule
    from the new release and the config from the old one (ContractMismatch on load)."""
    make_release(reg, root, 1, "dc-0001")
    R.promote(reg, "fraud-0001", actor="a")
    make_release(reg, root, 2, "dc-0002")
    R.promote(reg, "fraud-0002", actor="a")
    R.rollback(reg, ModelName.FRAUD, actor="a")
    rel = R.active_release(reg)
    assert rel.models == ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
    assert rel.decision_config_version == "dc-0001"


def test_promote_refuses_partial_release(reg: Path, root: Path) -> None:
    """Review api #1: promoting one model of a release must not leave mixed versions."""
    make_release(reg, root, 1, "dc-0001")
    R.promote(reg, "fraud-0001", actor="a")
    versions = make_release(reg, root, 2, "dc-0002", approve=False)
    R.approve(reg, "mule-0002", report(root, "mule-0002"), actor="a")  # only mule is approved
    before = reg.read_text()
    with pytest.raises(R.RegistryError, match="not approved"):
        R.promote(reg, "mule-0002", actor="a")
    assert reg.read_text() == before
    assert champions(reg) == ModelVersions(fraud="fraud-0001", scam_type="scam_type-0001", mule="mule-0001")
    assert versions == ["mule-0002", "fraud-0002", "scam_type-0002"]


def test_check_hook_cancels_transaction(reg: Path, root: Path) -> None:
    make_release(reg, root, 1, "dc-0001")
    R.promote(reg, "fraud-0001", actor="a")
    make_release(reg, root, 2, "dc-0002")
    seen = []

    def refuse(rel):  # type: ignore[no-untyped-def]
        seen.append(rel)
        raise RuntimeError("does not load")

    before = reg.read_text()
    with pytest.raises(RuntimeError):
        R.promote(reg, "fraud-0002", actor="a", check=refuse)
    assert seen[0].models.fraud == "fraud-0002" and seen[0].decision_config_version == "dc-0002"
    assert reg.read_text() == before
    R.promote(reg, "fraud-0002", actor="a")
    with pytest.raises(RuntimeError):
        R.rollback(reg, ModelName.FRAUD, actor="a", check=refuse)
    assert champions(reg).fraud == "fraud-0002"


_REGISTER_MANY = """
import json, shutil, sys
from pathlib import Path
from ti import registry as R

reg, root, start, count = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
for i in range(start, start + count):
    v = f"mule-{i:04d}"
    dst = root / "models" / v
    shutil.copytree(root / "models" / "mule-0001", dst)
    raw = json.loads((dst / "manifest.json").read_text())
    raw["version"] = v
    (dst / "manifest.json").write_text(json.dumps(raw))
    R.register(reg, dst, data_root=root, actor=f"p{start}")
"""


def test_concurrent_processes_do_not_lose_writes(reg: Path, root: Path) -> None:
    """Review decision #4: 2 processes × 20 register calls lost entries (the lock was only per-thread)."""
    import subprocess
    import sys

    procs = [
        subprocess.Popen([sys.executable, "-c", _REGISTER_MANY, str(reg), str(root), str(start), "20"])
        for start in (100, 200)
    ]
    assert [pr.wait(120) for pr in procs] == [0, 0]
    state = R.load_state(reg)
    assert len(state.entries) == 40
    assert sum(1 for h in state.history if h.action == "register") == 40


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
        R.promote(reg, "fraud-0001", actor="a")  # CANDIDATE → not allowed
    assert reg.read_text() == before  # a refusal does not change the file
    names = sorted(p.name for p in reg.parent.iterdir())
    assert names == ["registry.json", "registry.json.lock"]  # no temporary files (only the lock file)
    raw = json.loads(before)
    assert raw["schema_version"] == REGISTRY_SCHEMA_VERSION and raw["entries"][0]["version"] == "fraud-0001"


def test_force_approve_is_recorded(reg: Path, root: Path) -> None:
    register_all(reg, root, ["fraud-0001"])
    rep = report(root, "fraud-0001")
    failed = rep.model_copy(update={
        "checks": [CheckResult(check_id="log_loss_not_worse", passed=False, blocking=True)],
        "control_cases": [ControlCaseResult(case_id="maria", passed=False, decision=PaymentAction.WARN, risk_score=0.1,
                                            threshold=0.31)],
    })
    with pytest.raises(R.RegistryError, match="force"):
        R.approve(reg, "fraud-0001", failed, actor="a")
    entry = R.approve(reg, "fraud-0001", failed, actor="bob", force=True, reason="demo")
    assert entry.status == ModelStatus.CHALLENGER
    assert entry.forced_approval == ["log_loss_not_worse", "control_case:maria"]
    ev = [h for h in R.load_state(reg).history if h.action == "approve"][-1]
    assert ev.actor == "bob" and ev.detail == "FORCED: log_loss_not_worse, control_case:maria; demo"
    assert R.get_entry(reg, "fraud-0001").forced_approval == entry.forced_approval


def test_force_without_failures_is_plain_approve(reg: Path, root: Path) -> None:
    register_all(reg, root, ["mule-0001"])
    rep = report(root, "mule-0001").model_copy(update={"checks": [], "control_cases": []})
    entry = R.approve(reg, "mule-0001", rep, actor="a", force=True)
    assert entry.forced_approval == []
    assert [h for h in R.load_state(reg).history if h.action == "approve"][-1].detail == ""


def test_set_active_decision_config(reg: Path, root: Path) -> None:
    with pytest.raises(R.RegistryError):
        R.set_active_decision_config(reg, "dc-0002", actor="a")  # no fraud CHAMPION
    make_release(reg, root, 1, "dc-0001")
    R.promote(reg, "fraud-0001", actor="a")
    state = R.set_active_decision_config(reg, "dc-0002", actor="carol")
    assert state.active_decision_config == "dc-0002"
    assert R.load_state(reg).history[-1].action == "set_config"
    assert R.active_release(reg).decision_config_version == "dc-0002"
