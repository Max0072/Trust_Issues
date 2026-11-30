"""Contracts: reading/writing samples of the six artifacts and rejecting incompatible versions."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import ti.contracts as c
from ti.contracts.schema_export import export_json_schemas

FIX = Path(__file__).parent / "fixtures"
DATA = FIX / "data"
UPLOAD = FIX / "upload"
INFO = json.loads((FIX / "fixture_info.json").read_text(encoding="utf-8"))
DS = DATA / "datasets" / INFO["dataset_id"]
VERSIONS = c.ModelVersions(**INFO["models"])
CFG_PATH = c.paths.decision_config_path(INFO["decision_config"], DATA)
REPO = Path(__file__).resolve().parents[1]


# --- versions --------------------------------------------------------------


def test_schema_version_rules() -> None:
    c.check_schema_version("1.0", "1.0", "x")
    c.check_schema_version("1.0", "1.3", "x")  # an older minor is readable
    for bad in ("1.1", "2.0", "0.9", None, "abc"):
        with pytest.raises(c.ContractMismatch):
            c.check_schema_version(bad, "1.0", "x")


def test_feature_set_version_rule() -> None:
    c.check_feature_set_version(c.FEATURE_SET_VERSION, c.FEATURE_SET_VERSION, "x")
    with pytest.raises(c.ContractMismatch):
        c.check_feature_set_version("fs-0.9", c.FEATURE_SET_VERSION, "x")


# --- 1. dataset version ----------------------------------------------------


def test_dataset_fixture_reads() -> None:
    m = c.read_dataset_manifest(DS)
    assert m.report.ok and m.iban_key_fingerprint == c.iban_key_fingerprint(INFO["iban_hash_key"].encode())
    for entity in c.ENTITY_NAMES:
        t = c.read_dataset_entity(DS, entity)
        assert t.num_rows == m.entities[entity].rows > 0
        assert "event_time" in t.column_names and "known_at" in t.column_names
    tx = c.read_dataset_entity(DS, "transactions")
    assert "counterparty_iban" not in tx.column_names and "counterparty_iban_hash" in tx.column_names
    cases = c.read_control_cases(DS / c.CONTROL_CASES_FILE)
    assert {k.case_id for k in cases.cases} == {"maria_safe_account", "andreas_usual_supplier", "andreas_new_iban"}


def test_upload_fixture_is_consistent() -> None:
    """The upload sample must pass the commit error checks: keys, references, known_at >= event_time."""
    tables = {e: c.read_entity(UPLOAD / f"{e}.parquet", e, stored=False).to_pandas() for e in c.ENTITY_NAMES}
    for e, df in tables.items():
        spec = c.ENTITY_SPECS[e]
        assert not df.duplicated(list(spec.key)).any(), e
        assert (df["known_at"] >= df["event_time"]).all(), e
        for col in spec.columns:
            if not col.nullable and col.name in df:
                assert df[col.name].notna().all(), f"{e}.{col.name}"
            if col.enum and col.name in df:
                assert set(df[col.name].dropna()) <= set(col.enum), f"{e}.{col.name}"
        for col, (ref_e, ref_col) in spec.references.items():
            assert set(df[col].dropna()) <= set(tables[ref_e][ref_col]), f"{e}.{col} → {ref_e}"
    lab = tables["labels"]
    pay_ids, acc_ids = set(tables["payments"].payment_id), set(tables["accounts"].account_id)
    assert set(lab[lab.subject_type == "PAYMENT"].subject_id) <= pay_ids
    assert set(lab[lab.subject_type == "ACCOUNT"].subject_id) <= acc_ids
    assert set(lab.label) <= set(c.LABEL_VALUES)


def test_dataset_manifest_roundtrip_and_version_mismatch(tmp_path: Path) -> None:
    m = c.read_dataset_manifest(DS)
    c.write_dataset_manifest(tmp_path, m)
    assert c.read_dataset_manifest(tmp_path) == m
    _bump(tmp_path / c.MANIFEST_FILE, "2.0")
    with pytest.raises(c.ContractMismatch):
        c.read_dataset_manifest(tmp_path)


def test_entity_schema_enforced(tmp_path: Path) -> None:
    t = c.read_entity(UPLOAD / "customers.parquet", "customers", stored=False)
    with pytest.raises(c.ContractMismatch):
        c.conform_table(t.drop_columns(["age"]), "customers", stored=False)
    with pytest.raises(c.ContractMismatch):
        c.conform_table(t.append_column("surprise", pa.array([1] * t.num_rows)), "customers", stored=False)
    # An optional column may be omitted
    c.write_entity(tmp_path / "c.parquet", t.drop_columns(["digital_since"]), "customers", stored=False)
    # the upload form of accounts is not valid as stored (it has iban, not iban_hash)
    with pytest.raises(c.ContractMismatch):
        c.conform_table(c.read_entity(UPLOAD / "accounts.parquet", "accounts", stored=False), "accounts", stored=True)


def test_iban_helpers() -> None:
    key = b"k"
    assert c.hash_iban("cy17 0020 0128", key) == c.hash_iban("CY1700200128", key)
    assert c.hash_iban("CY1700200128", key) != c.hash_iban("CY1700200128", b"other")
    assert c.iban_bank_code("CY17002001280000001200527600") == "CY:002"
    assert c.iban_country("LT121000011101001000") == "LT"


# --- 2. feature table ------------------------------------------------------


@pytest.mark.parametrize("table_id", list(INFO["feature_tables"].values()))
def test_feature_tables_read(table_id: str) -> None:
    m, df = c.read_feature_table(DATA / "features" / table_id, c.FEATURE_SET_VERSION)
    assert len(df) == m.rows > 0
    assert m.feature_columns == c.feature_names(m.subject)
    assert m.key_columns == list(c.KEY_COLUMNS_BY_SUBJECT[m.subject])
    assert m.point_in_time_violations == 0
    for spec in c.FEATURES_BY_SUBJECT[m.subject]:
        if spec.categorical:
            assert df[spec.name].dropna().map(type).eq(str).all()
        else:
            assert pd.api.types.is_float_dtype(df[spec.name]), spec.name
    if m.subject == c.SubjectType.PAYMENT:
        assert m.fact_columns == c.fact_columns()
        facts = c.payment_facts_from_row(df.iloc[0])
        assert isinstance(facts, c.PaymentFacts)


def test_feature_table_write_checks(tmp_path: Path) -> None:
    m, df = c.read_feature_table(DATA / "features" / INFO["feature_tables"]["accounts"])
    out = tmp_path / "ft"
    c.write_feature_table(out, df, m)
    m2, df2 = c.read_feature_table(out, c.FEATURE_SET_VERSION)
    assert m2 == m and df2.shape == df.shape
    with pytest.raises(c.ContractMismatch):
        c.write_feature_table(tmp_path / "bad", df.drop(columns=["age"]), m)
    with pytest.raises(c.ContractMismatch):
        c.read_feature_table(out, "fs-9.9")
    _bump(out / c.MANIFEST_FILE, "2.0")
    with pytest.raises(c.ContractMismatch):
        c.read_feature_table(out)


def test_mule_scores_present_in_scored_tables() -> None:
    m, df = c.read_feature_table(DATA / "features" / INFO["feature_tables"]["accounts_scored"])
    assert m.extra_columns == [*c.ACCOUNT_SIGNAL_COLUMNS, c.MULE_SCORE_COLUMN] and df[c.MULE_SCORE_COLUMN].between(0, 1).all()
    m, df = c.read_feature_table(DATA / "features" / INFO["feature_tables"]["payments_with_mule"])
    assert m.mule_scores_from and df["sender_mule_score"].notna().any()


# --- 3. model package ------------------------------------------------------


@pytest.mark.parametrize("version", list(INFO["models"].values()))
def test_model_packages_load(version: str) -> None:
    from catboost import CatBoostClassifier

    pkg = c.paths.model_package_dir(version, DATA)
    m = c.read_model_manifest(pkg, c.FEATURE_SET_VERSION)
    rep = c.read_training_report(pkg)
    assert m.version == rep.model_version == version and m.training_run_id == INFO["training_run"]
    assert rep.blocking_failures == []
    assert sorted(f.name for f in pkg.iterdir()) == sorted([c.MANIFEST_FILE, c.MODEL_FILE, c.REPORT_FILE])
    model = CatBoostClassifier()
    model.load_model(str(c.model_file_path(pkg)))
    _, df = c.read_feature_table(DATA / "features" / m.feature_table_id)
    x = df[m.features].head(3).copy()
    for col in m.categorical_features:
        x[col] = x[col].astype(object).where(x[col].notna(), m.cat_missing_token).astype(str)
    proba = model.predict_proba(x)
    assert proba.shape == (3, len(m.classes))


def test_model_package_incompatibility(tmp_path: Path) -> None:
    src = c.paths.model_package_dir(VERSIONS.fraud, DATA)
    pkg = tmp_path / "pkg"
    shutil.copytree(src, pkg)
    with pytest.raises(c.ContractMismatch):
        c.read_model_manifest(pkg, "fs-0.1")
    raw = json.loads((pkg / c.MANIFEST_FILE).read_text())
    raw["schema_version"] = "3.0"
    (pkg / c.MANIFEST_FILE).write_text(json.dumps(raw))
    with pytest.raises(c.ContractMismatch):
        c.read_model_manifest(pkg)
    # a package of the old 1.x version is an incompatibility error, not a silent read
    raw["schema_version"] = "1.1"
    (pkg / c.MANIFEST_FILE).write_text(json.dumps(raw))
    with pytest.raises(c.ContractMismatch, match="MAJOR"):
        c.read_model_manifest(pkg)
    shutil.copytree(src, tmp_path / "pkg2")
    (tmp_path / "pkg2" / c.MODEL_FILE).unlink()
    with pytest.raises(c.ContractMismatch):
        c.read_model_manifest(tmp_path / "pkg2")


# --- 4. decision configuration ---------------------------------------------


def test_decision_config_roundtrip_and_models_check(tmp_path: Path) -> None:
    cfg = c.read_decision_config(CFG_PATH, VERSIONS)
    assert [s.name for s in cfg.segments] == ["retail_enhanced", "sme_payment", "retail_payment"]
    assert cfg.challenge.answers_can_lower is False
    p = tmp_path / "dc.json"
    c.write_decision_config(p, cfg)
    assert c.read_decision_config(p) == cfg
    with pytest.raises(c.ContractMismatch):
        c.read_decision_config(p, VERSIONS.model_copy(update={"fraud": "fraud-9999"}))
    _bump(p, "2.0")
    with pytest.raises(c.ContractMismatch):
        c.read_decision_config(p)


def test_segment_thresholds_validated() -> None:
    cfg = c.read_decision_config(CFG_PATH)
    raw = cfg.segments[0].model_dump()
    raw["thresholds"] = [{"min": 0.1, "action": "WARN"}, {"min": 0.5, "action": "HOLD"}]
    with pytest.raises(ValueError):
        c.SegmentPolicy.model_validate(raw)


# --- 5. decision log -------------------------------------------------------


def test_decision_log_roundtrip(tmp_path: Path) -> None:
    records = c.read_decision_log(c.paths.decision_log_dir(DATA))
    assert len(records) >= 5
    r = records[0]
    assert r.decision.model_version == c.format_model_version(VERSIONS, INFO["decision_config"])
    assert r.feature_set_version == c.FEATURE_SET_VERSION
    nan_rec = r.model_copy(update={"features": {**r.features, "amount_x_p95": math.nan}})
    assert c.append_decision_records(tmp_path, records + [nan_rec]) == len(records) + 1
    back = c.read_decision_log(tmp_path)
    assert back[:-1] == records
    assert back[-1].features["amount_x_p95"] is None  # NaN is written as null
    f = next(tmp_path.glob("*.jsonl"))
    lines = f.read_text().splitlines()
    raw = json.loads(lines[0])
    raw["schema_version"] = "2.0"
    f.write_text("\n".join([json.dumps(raw), *lines[1:]]) + "\n")
    with pytest.raises(c.ContractMismatch):
        c.read_decision_log(tmp_path)


def test_decision_api_models() -> None:
    req = c.PaymentRequest.model_validate(c.read_control_cases(UPLOAD / c.CONTROL_CASES_FILE).cases[0].request.model_dump())
    again = c.PaymentRequest.model_validate_json(req.model_dump_json())
    assert again == req
    cases = c.read_control_cases(DS / c.CONTROL_CASES_FILE)
    stored = cases.cases[0].request  # in the dataset version — with the hash
    assert stored.creditor_iban is None and stored.creditor_iban_hash.startswith("ih_")
    assert c.LoggedPaymentRequest.model_validate_json(stored.model_dump_json()) == stored
    extra = json.loads(req.model_dump_json()) | {"unknown_bank_field": 1}
    c.PaymentRequest.model_validate(extra)  # the bank's extra fields are ignored
    dec = c.read_decision_log(c.paths.decision_log_dir(DATA))[0].decision
    with pytest.raises(ValueError):
        c.Decision.model_validate(dec.model_dump() | {"risk_score": 1.5})
    assert cases.cases[0].check(c.PaymentAction.HOLD) and not cases.cases[0].check(c.PaymentAction.CHALLENGE)


# --- 6. labels -------------------------------------------------------------


def test_labels_roundtrip_and_effective(tmp_path: Path) -> None:
    rows = c.read_labels(DS / c.LABELS_FILE)
    store = c.read_labels(c.paths.labels_dir(DATA))
    assert rows and store
    p = tmp_path / "l.parquet"
    assert c.write_labels(p, rows) == len(rows)
    assert c.read_labels(p) == rows
    eff = c.effective_labels(rows + store)
    assert eff[(c.SubjectType.PAYMENT, "pmt_0001")].label == "FRAUD"  # the late complaint replaced HONEST
    early = c.effective_labels(rows + store, cutoff=pd.Timestamp("2026-11-01", tz="UTC").to_pydatetime())
    assert early[(c.SubjectType.PAYMENT, "pmt_0001")].label == "HONEST"
    with pytest.raises(ValueError):
        c.LabelRow.model_validate(rows[0].model_dump() | {"label": "MULE"})  # an account label on a payment
    t = pq.read_table(p)
    pq.write_table(t.replace_schema_metadata({b"ti_schema_version": b"2.0"}), p)
    with pytest.raises(c.ContractMismatch):
        c.read_labels(p)


# --- feature registry, reasons, enums, JSON Schema -------------------------


def test_feature_registry() -> None:
    for subject, specs in c.FEATURES_BY_SUBJECT.items():
        names = [f.name for f in specs]
        assert len(names) == len(set(names)), subject
        assert "inbound_high_risk_count" not in names
        for f in specs:
            assert f.categorical == (f.kind == c.FeatureKind.CATEGORY)
            assert f.reason_code is None or f.reason_code in c.REASON_CATALOG
    assert set(c.MULE_DERIVED_PAYMENT_FEATURES) <= set(c.feature_names(c.SubjectType.PAYMENT))
    assert not set(c.FACT_PREFIX + n for n in c.PaymentFacts.model_fields) & set(c.feature_names(c.SubjectType.PAYMENT))


def test_reason_texts() -> None:
    assert c.render_reason_text("AMOUNT_X_P95", {"amount_x_p95": 171.2}) == "This amount is 171 times your usual"
    assert c.render_reason_text("AMOUNT_X_P95", {"amount_x_p95": math.nan}) == "This amount is much higher than you usually pay"
    # decision review #3: "This amount is 0 times your usual", fractional multiples were rounded to an integer
    assert c.render_reason_text("AMOUNT_X_P95", {"amount_x_p95": 0.5}) == "This amount is within your usual range"
    assert c.render_reason_text("AMOUNT_X_P95", {"amount_x_p95": 1.5}) == "This amount is 1.5 times your usual"
    assert c.render_reason_text("AMOUNT_X_P95", {"amount_x_p95": 2.0}) == "This amount is 2 times your usual"
    assert c.render_reason_text("AMOUNT_X_P95", {"amount_x_p95": 22}) == "This amount is 22 times your usual"
    for code in c.ReasonCode:
        assert c.render_reason_text(code)


def test_action_order() -> None:
    A = c.PaymentAction
    assert [a.rank for a in A] == [0, 1, 2, 3, 4]
    assert A.max(A.WARN, A.HOLD, A.ALLOW) == A.HOLD and A.min(A.WARN, A.CHALLENGE) == A.WARN
    assert A.COOLING_OFF.at_least(A.CHALLENGE) and not A.WARN.at_least(A.CHALLENGE)
    assert c.AccountAction.FREEZE_AND_REPORT.rank > c.AccountAction.MONITOR.rank


def test_json_schemas_up_to_date(tmp_path: Path) -> None:
    written = export_json_schemas(tmp_path)
    committed = REPO / "contracts" / "schemas"
    for p in written:
        assert (committed / p.name).read_text(encoding="utf-8") == p.read_text(encoding="utf-8"), (
            f"{p.name} is outdated: run `uv run ti contracts export`"
        )
    stale = sorted({f.name for f in committed.glob("*.json")} - {p.name for p in written})
    assert not stale, f"stale schemas in contracts/schemas (no longer exported): {stale}"


def _bump(path: Path, version: str) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["schema_version"] = version
    path.write_text(json.dumps(raw), encoding="utf-8")
