"""`ti bootstrap` on the sample upload directory, then `ti decide`; too little data gives a clear error."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from ti.api.pipeline import DecisionEngine, Settings
from ti.cli import app
from ti.contracts import DatasetPurpose, paths, read_control_cases, read_training_report
from ti.datasets import list_datasets
from ti.registry import active_release, load_state

pytestmark = pytest.mark.slow

FIX = Path(__file__).resolve().parents[1] / "fixtures"
UPLOAD = FIX / "upload"
KEY = json.loads((FIX / "fixture_info.json").read_text())["iban_hash_key"]


def _env(root: Path) -> dict[str, str]:
    return {"TI_DATA_DIR": str(root), "TI_IBAN_HASH_KEY": KEY}


def _json(output: str):
    return json.loads(output[output.index("{"):output.rindex("}") + 1])


def test_bootstrap_blocked_without_force(tmp_path: Path) -> None:
    root = tmp_path / "data"
    r = CliRunner().invoke(app, ["bootstrap", str(UPLOAD)], env=_env(root))
    assert r.exit_code == 2, r.output
    res = _json(r.stdout)
    assert res["promoted"] is False and "approve refused" in res["stopped"] and "--force" in res["stopped"]
    assert active_release(paths.registry_path(root)).models is None
    assert all(not a["approved"] for a in res["approvals"])
    # control cases: score, threshold and outcome for each
    assert {c["case_id"] for c in res["control_cases"]} == {"maria_safe_account", "andreas_usual_supplier",
                                                             "andreas_new_iban"}
    for c in res["control_cases"]:
        assert isinstance(c["risk_score"], float) and c["threshold"] is not None and isinstance(c["passed"], bool)


def test_bootstrap_force_then_decide(tmp_path: Path) -> None:
    root = tmp_path / "data"
    runner = CliRunner()
    r = runner.invoke(app, ["bootstrap", str(UPLOAD), "--force", "--actor", "tester"], env=_env(root))
    assert r.exit_code == 0, r.output
    res = _json(r.stdout)
    assert res["promoted"] is True and res["stopped"] is None
    for step in ("commit", "train", "train.features", "train.mule", "train.mule_oof", "train.fraud",
                 "train.scam_type", "train.thresholds", "train.control_cases", "total"):
        assert step in res["timings_s"]
    rel = active_release(paths.registry_path(root))
    assert rel.models is not None and rel.decision_config_version == res["run"]["decision_config_version"]

    # the directory is uploaded to both tracks: TRAINING for training, SERVING for the decision engine history
    assert "commit_serving" in res["timings_s"]
    purposes = {m.dataset_id: m.purpose for m in list_datasets(paths.datasets_root(root))}
    assert purposes[res["dataset_id"]] == DatasetPurpose.TRAINING
    assert purposes[res["serving_dataset_id"]] == DatasetPurpose.SERVING
    assert "both contours" in r.stderr and res["serving_dataset_id"] in r.stderr
    # control cases are computed on the directory's history, none is skipped
    assert {c["case_id"] for c in res["control_cases"]} == {"maria_safe_account", "andreas_usual_supplier",
                                                             "andreas_new_iban"}
    assert not any("skipped" in w for w in res["run"]["warnings"])
    # decisions for the directory's customers use their history
    s = Settings(data_root=root, iban_hash_key=KEY.encode())
    engine = DecisionEngine.from_registry(s)
    assert engine.status.history_empty is False and engine.status.history_customers > 0
    for case in read_control_cases(UPLOAD / "control_cases.json").cases:
        assert "customer" not in engine.store.snapshot(case.request).missing, case.case_id

    # the forced approval is recorded in the registry
    state = load_state(paths.registry_path(root))
    for e in state.entries:
        rep = read_training_report(paths.model_package_dir(e.version, root))
        assert e.forced_approval == rep.blocking_failures
    approves = [h for h in state.history if h.action == "approve"]
    assert len(approves) == 3 and all(h.actor == "tester" for h in approves)
    by_version = {e.version: e for e in state.entries}
    assert all(h.detail.startswith("FORCED") == bool(by_version[h.version].forced_approval) for h in approves)

    # a decision with reasons from the command line
    req = read_control_cases(UPLOAD / "control_cases.json").cases[0].request
    req_file = tmp_path / "req.json"
    req_file.write_text(req.model_dump_json(), encoding="utf-8")
    r = runner.invoke(app, ["decide", "--request", str(req_file)], env=_env(root))
    assert r.exit_code == 0, r.output
    d = _json(r.stdout)
    assert d["payment_id"] == req.payment_id and d["reasons"] and "degraded" not in d
    assert d["model_version"] == f"{rel.models.fraud}+{rel.models.scam_type}+{rel.models.mule}@{rel.decision_config_version}"

    r = runner.invoke(app, ["monitor"], env=_env(root))
    assert r.exit_code == 0 and _json(r.stdout)["decisions_total"] == 1


def test_decide_without_models_is_refused(tmp_path: Path) -> None:
    """No released models means no decision (there is no rules-only mode any more): exit code 1, reason in stderr."""
    req = read_control_cases(UPLOAD / "control_cases.json").cases[1].request
    req_file = tmp_path / "req.json"
    req_file.write_text(req.model_dump_json(), encoding="utf-8")
    r = CliRunner().invoke(app, ["decide", "--request", str(req_file)], env=_env(tmp_path / "data"))
    assert r.exit_code == 1 and r.stdout.strip() == ""
    assert "decisions are not being made" in r.stderr


def test_train_with_one_class_fails_clearly(tmp_path: Path) -> None:
    """No account labels → model 3 cannot be trained: the run is FAILED with a clear reason, no traceback."""
    src = tmp_path / "upload"
    shutil.copytree(UPLOAD, src)
    lab = pd.read_parquet(src / "labels.parquet")
    lab[lab.subject_type != "ACCOUNT"].to_parquet(src / "labels.parquet", index=False)
    root = tmp_path / "data"
    r = CliRunner().invoke(app, ["bootstrap", str(src)], env=_env(root))
    assert r.exit_code == 1
    assert "TrainingDataError" in r.stderr and "Traceback" not in r.output
    run = json.loads((root / "training_runs" / "tr_0001.json").read_text())
    assert run["status"] == "FAILED" and "need at least two" in run["error"]
    assert any("not enough labeled data" in w for w in run["warnings"])


def test_commit_rejected_prints_report(tmp_path: Path) -> None:
    src = tmp_path / "upload"
    shutil.copytree(UPLOAD, src)
    cust = pd.read_parquet(src / "customers.parquet")
    pd.concat([cust, cust.iloc[:1]]).to_parquet(src / "customers.parquet", index=False)  # duplicate key
    r = CliRunner().invoke(app, ["datasets", "commit", str(src), "--purpose", "training"], env=_env(tmp_path / "data"))
    assert r.exit_code == 1 and "REJECTED" in r.stdout and "rejected" in r.stderr


def test_bootstrap_rerun_is_idempotent(tmp_path: Path) -> None:
    """A repeat in the same TI_DATA_DIR (as the stop message suggests: "repeat with --force") used to create a second
    copy of the history (ds_0003, ds_0004 and the union ds_0005). Now the versions are the same; a release on them
    already exists, so nothing is done."""
    root = tmp_path / "data"
    runner = CliRunner()
    first = runner.invoke(app, ["bootstrap", str(UPLOAD)], env=_env(root))
    assert first.exit_code == 2, first.output
    r1 = _json(first.stdout)
    again = runner.invoke(app, ["bootstrap", str(UPLOAD), "--force"], env=_env(root))
    assert again.exit_code == 0, again.output
    r2 = _json(again.stdout)
    assert (r2["dataset_id"], r2["serving_dataset_id"]) == (r1["dataset_id"], r1["serving_dataset_id"])
    assert sorted(r2["reused"]) == sorted([r1["dataset_id"], r1["serving_dataset_id"]])
    assert r2["promoted"] is True and r2["already_bootstrapped"] is False  # there was no release: training did happen
    assert "already uploaded" in again.stderr
    assert r2["service_mode"] == "SHADOW" and "SHADOW" in again.stderr
    ids = [m.dataset_id for m in list_datasets(paths.datasets_root(root))]
    assert ids == [r1["dataset_id"], r1["serving_dataset_id"]]

    third = runner.invoke(app, ["bootstrap", str(UPLOAD)], env=_env(root))
    assert third.exit_code == 0, third.output
    r3 = _json(third.stdout)
    assert r3["already_bootstrapped"] is True and r3["run"] is None and r3["release"]["models"] is not None
    assert "did nothing" in third.stderr
    assert [m.dataset_id for m in list_datasets(paths.datasets_root(root))] == ids
