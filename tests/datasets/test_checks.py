"""Checks at commit: errors reject the upload, warnings go into the report."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ti import datasets
from ti.contracts import DatasetStatus, ValidationReport

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
KEY = json.loads((FIXTURES / "fixture_info.json").read_text(encoding="utf-8"))["iban_hash_key"].encode()
NOW = datetime(2026, 11, 27, 6, 0, tzinfo=timezone.utc)


def _set(path: Path, name: str, fn) -> None:  # type: ignore[no-untyped-def]
    """Replace column name with the values fn(list), keeping the same type."""
    t = pq.read_table(path)
    idx = t.column_names.index(name)
    f = t.schema.field(name)
    vals = fn(t.column(name).to_pylist())
    t = t.set_column(idx, pa.field(name, f.type, nullable=True), pa.array(vals, type=f.type))
    pq.write_table(t, path)


def _drop(path: Path, name: str) -> None:
    t = pq.read_table(path)
    pq.write_table(t.drop([name]), path)


def _commit(src: Path, roots: dict[str, Path], **kw) -> ValidationReport:
    return datasets.commit_directory(src, roots["uploads"], roots["datasets"], iban_hash_key=KEY, **kw)


def _rejected(src: Path, roots: dict[str, Path]) -> ValidationReport:
    with pytest.raises(datasets.DatasetRejected) as exc:
        _commit(src, roots)
    rep = exc.value.report
    assert rep.status == DatasetStatus.REJECTED and rep.dataset_id is None and not rep.ok
    assert not roots["datasets"].exists() or not any(roots["datasets"].iterdir())
    return rep


def _issues(rep: ValidationReport, entity: str, kind: str = "errors") -> dict[tuple[str, str | None], object]:
    return {(i.check, i.field): i for i in getattr(rep.entities[entity], kind)}


def test_missing_required_column(src: Path, roots: dict[str, Path]) -> None:
    _drop(src / "accounts.parquet", "balance")
    rep = _rejected(src, roots)
    issue = _issues(rep, "accounts")[("schema", "balance")]
    assert "float64" in issue.expected


def test_wrong_type_reports_field_and_expected_type(src: Path, roots: dict[str, Path]) -> None:
    t = pq.read_table(src / "customers.parquet")
    ages = [str(a) for a in t.column("age").to_pylist()]
    ages[0] = "seventy"
    t = t.set_column(t.column_names.index("age"), "age", pa.array(ages, pa.string()))
    pq.write_table(t, src / "customers.parquet")
    rep = _rejected(src, roots)
    issue = _issues(rep, "customers")[("schema", "age")]
    assert issue.expected == "int64" and issue.count == 1 and issue.examples == ["seventy"]


def test_bad_enum_value(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "payments.parquet", "channel", lambda v: ["TELEPATHY"] + v[1:])
    rep = _rejected(src, roots)
    issue = _issues(rep, "payments")[("schema", "channel")]
    assert issue.examples == ["TELEPATHY"] and issue.expected.startswith("one of")


def test_required_field_empty(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "payments.parquet", "amount_eur", lambda v: [None, None] + v[2:])
    rep = _rejected(src, roots)
    assert _issues(rep, "payments")[("required", "amount_eur")].count == 2


def test_duplicate_keys(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "customers.parquet", "customer_id", lambda v: [v[1]] + v[1:])
    rep = _rejected(src, roots)
    issue = _issues(rep, "customers")[("duplicate_key", "customer_id")]
    assert issue.count == 1


def test_dangling_reference(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "payments.parquet", "debtor_account_id", lambda v: ["acc_ghost"] + v[1:])
    _set(src / "labels.parquet", "subject_id", lambda v: ["pmt_ghost"] + v[1:])
    rep = _rejected(src, roots)
    issue = _issues(rep, "payments")[("reference", "debtor_account_id")]
    assert issue.examples == ["acc_ghost"] and issue.expected == "accounts.account_id"
    assert _issues(rep, "labels")[("reference", "subject_id")].examples == ["pmt_ghost"]


def test_known_at_before_event_time(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "transactions.parquet", "known_at", lambda v: [v[0] - timedelta(days=1)] + v[1:])
    rep = _rejected(src, roots)
    assert _issues(rep, "transactions")[("known_at_before_event_time", "known_at")].count == 1


def test_label_value_must_match_subject_type(src: Path, roots: dict[str, Path]) -> None:
    t = pq.read_table(src / "labels.parquet")
    st = t.column("subject_type").to_pylist()
    i = st.index("PAYMENT")
    _set(src / "labels.parquet", "label", lambda v: v[:i] + ["MULE"] + v[i + 1:])
    rep = _rejected(src, roots)
    assert ("schema", "label") in _issues(rep, "labels")


def test_invalid_iban_not_echoed(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "payments.parquet", "creditor_iban", lambda v: ["not-an-iban"] + v[1:])
    rep = _rejected(src, roots)
    issue = _issues(rep, "payments")[("schema", "creditor_iban")]
    assert issue.expected == "IBAN" and "not-an-iban" not in rep.model_dump_json()


def test_missing_required_entity(src: Path, roots: dict[str, Path]) -> None:
    (src / "sessions.parquet").unlink()
    rep = _rejected(src, roots)
    assert rep.entities["sessions"].errors[0].check == "required"


def test_rejected_report_is_kept_in_upload(src: Path, roots: dict[str, Path]) -> None:
    _drop(src / "accounts.parquet", "balance")
    _rejected(src, roots)
    up = next(roots["uploads"].iterdir())
    assert json.loads((up / "report.json").read_text())["status"] == "REJECTED"


# ---------------------------------------------------------------------------
# warnings
# ---------------------------------------------------------------------------


def test_warnings_do_not_block(src: Path, roots: dict[str, Path]) -> None:
    _set(src / "payments.parquet", "amount", lambda v: [-5.0, 0.0] + v[2:])
    future = datetime(2027, 6, 1, tzinfo=timezone.utc)
    _set(src / "devices.parquet", "first_seen_at", lambda v: [future] + v[1:])
    (src / "decisions.parquet").unlink()
    _drop(src / "customers.parquet", "previous_fraud_victim")
    rep = _commit(src, roots)
    assert rep.ok and rep.dataset_id == "ds_0001"
    w = _issues(rep, "payments", "warnings")
    assert w[("out_of_range", "amount")].count == 2
    assert w[("null_share", "creditor_bic")].value == 1.0
    assert w[("null_share", "creditor_bic")].threshold == 0.10
    assert _issues(rep, "devices", "warnings")[("out_of_range", "first_seen_at")].count == 1
    assert rep.missing_entities == ["decisions"]
    assert "customers.previous_fraud_victim" in rep.missing_optional_fields
    # days without data
    assert rep.period.gaps and ("gap_days", None) in _issues(rep, "transactions", "warnings")
    # few labels: share per target label
    labels_w = {i.label: i for i in rep.entities["labels"].warnings if i.check == "label_share"}
    assert set(labels_w) == {"FRAUD", "HONEST", "MULE", "NOT_MULE"}
    assert labels_w["FRAUD"].value == round(8 / 37, 4)


def test_unknown_column_dropped_with_warning(src: Path, roots: dict[str, Path]) -> None:
    t = pq.read_table(src / "customers.parquet")
    pq.write_table(t.append_column("shoe_size", pa.array([42] * t.num_rows)), src / "customers.parquet")
    rep = _commit(src, roots)
    assert ("schema", "shoe_size") in _issues(rep, "customers", "warnings")
    out = pq.read_table(roots["datasets"] / rep.dataset_id / "customers.parquet")
    assert "shoe_size" not in out.column_names
