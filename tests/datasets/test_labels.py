"""Labels: the POST /v1/serving/labels store, replacement, maturation; the current dataset and events."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ti import datasets
from ti.contracts import (
    LabelRow,
    LabelSource,
    SubjectType,
    effective_labels,
    hash_iban,
    read_dataset_entity,
    read_dataset_manifest,
    read_labels,
)
from ti.contracts.enums import PaymentLabel

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
UPLOAD = FIXTURES / "upload"
LABEL_STORE = FIXTURES / "data" / "labels"
KEY = json.loads((FIXTURES / "fixture_info.json").read_text(encoding="utf-8"))["iban_hash_key"].encode()
NOW = datetime(2026, 11, 27, 6, 0, tzinfo=timezone.utc)
UTC = timezone.utc


def _commit(src: Path, roots: dict[str, Path], **kw):  # type: ignore[no-untyped-def]
    up = datasets.create_upload(roots["uploads"])
    for f in src.glob("*.parquet"):
        datasets.put_entity_file(roots["uploads"] / up, f.stem, f)
    if (src / "control_cases.json").exists():
        datasets.put_control_cases(roots["uploads"] / up, src / "control_cases.json")
    kw.setdefault("now", NOW)
    return datasets.commit_upload(roots["uploads"] / up, roots["datasets"], iban_hash_key=KEY, **kw)


def _labels(roots: dict[str, Path], ds_id: str) -> list[LabelRow]:
    return read_labels(roots["datasets"] / ds_id / "labels.parquet")


def _payments() -> list[dict]:
    return pq.read_table(UPLOAD / "payments.parquet").to_pylist()


def _upload_labels() -> list[dict]:
    return pq.read_table(UPLOAD / "labels.parquet").to_pylist()


def _unlabelled_payment() -> dict:
    labelled = {r["subject_id"] for r in _upload_labels() if r["subject_type"] == "PAYMENT"}
    return next(p for p in sorted(_payments(), key=lambda p: p["event_time"]) if p["payment_id"] not in labelled)


# ---------------------------------------------------------------------------
# Label store
# ---------------------------------------------------------------------------


def test_append_labels_adds_new_files_only(roots: dict[str, Path]) -> None:
    t = datetime(2026, 10, 1, tzinfo=UTC)
    r1 = LabelRow(subject_type=SubjectType.PAYMENT, subject_id="pmt_0003", label="FRAUD", event_time=t,
                  known_at=t + timedelta(days=2), source=LabelSource.ANALYST)
    p1 = datasets.append_labels(roots["labels"], [r1])
    before = p1.read_bytes()
    r2 = r1.model_copy(update={"label": "FALSE_CLAIM", "known_at": t + timedelta(days=9)})
    p2 = datasets.append_labels(roots["labels"], [r2])
    assert (p1.name, p2.name) == ("labels_0001.parquet", "labels_0002.parquet")
    assert p1.read_bytes() == before
    assert read_labels(roots["labels"]) == [r1, r2]
    # replacement: the row with the latest known_at applies; as of an earlier date, the previous one
    eff = effective_labels(read_labels(roots["labels"]))
    assert eff[(SubjectType.PAYMENT, "pmt_0003")].label == "FALSE_CLAIM"
    assert effective_labels(read_labels(roots["labels"]), t + timedelta(days=3))[
        (SubjectType.PAYMENT, "pmt_0003")].label == "FRAUD"
    with pytest.raises(ValueError):
        datasets.append_labels(roots["labels"], [])


def test_commit_includes_label_store(roots: dict[str, Path]) -> None:
    shutil.copytree(LABEL_STORE, roots["labels"])
    rep = _commit(UPLOAD, roots, labels_store_dir=roots["labels"],
                  now=datetime(2026, 11, 28, 12, tzinfo=UTC))
    rows = _labels(roots, rep.dataset_id)
    assert len(rows) == 31 + 2
    eff = effective_labels(rows)
    # a late complaint replaced HONEST after maturation
    assert eff[(SubjectType.PAYMENT, "pmt_0001")].label == "FRAUD"
    assert eff[(SubjectType.PAYMENT, "pmt_0001")].source == LabelSource.CUSTOMER_COMPLAINT
    assert eff[(SubjectType.ACCOUNT, "acc_student_mule")].label == "MULE"
    assert rep.entities["labels"].rows == 33


def test_store_label_for_unknown_subject_is_warned_and_skipped(roots: dict[str, Path]) -> None:
    t = datetime(2026, 10, 1, tzinfo=UTC)
    datasets.append_labels(roots["labels"], [
        LabelRow(subject_type=SubjectType.PAYMENT, subject_id="pmt_elsewhere", label="FRAUD", event_time=t,
                 known_at=t, source=LabelSource.ANALYST)])
    rep = _commit(UPLOAD, roots, labels_store_dir=roots["labels"])
    assert rep.ok
    w = [i for i in rep.entities["labels"].warnings if i.check == "reference"]
    assert w and w[0].examples == ["PAYMENT:pmt_elsewhere"]
    assert all(r.subject_id != "pmt_elsewhere" for r in _labels(roots, rep.dataset_id))


# ---------------------------------------------------------------------------
# Maturation
# ---------------------------------------------------------------------------


def test_maturation_rules(roots: dict[str, Path]) -> None:
    rep = _commit(UPLOAD, roots)
    rows = _labels(roots, rep.dataset_id)
    matured = {r.subject_id: r for r in rows if r.source == LabelSource.MATURATION}
    labelled = {r["subject_id"] for r in _upload_labels() if r["subject_type"] == "PAYMENT"}
    end = rep.period.to
    for p in _payments():
        ripe = p["event_time"] + timedelta(days=30)
        if p["payment_id"] in labelled:
            continue
        if ripe <= end and p["outcome"] not in ("CANCELLED_BY_CUSTOMER", "REJECTED"):
            r = matured[p["payment_id"]]
            assert r.label == PaymentLabel.HONEST and r.known_at == ripe and r.event_time == p["event_time"]
        else:
            assert p["payment_id"] not in matured  # younger than the window → stays UNKNOWN (no row)


def test_maturation_window_parameter(roots: dict[str, Path]) -> None:
    short = _commit(UPLOAD, roots, maturation_days=7)
    long_ = _commit(UPLOAD, roots, maturation_days=365)
    n_short = sum(r.source == LabelSource.MATURATION for r in _labels(roots, short.dataset_id))
    n_long = sum(r.source == LabelSource.MATURATION for r in _labels(roots, long_.dataset_id))
    assert n_short > 14 and n_long == 1  # 1 is the MATURATION row sent by the source


def test_cancelled_payment_does_not_mature(src: Path, roots: dict[str, Path]) -> None:
    p = _unlabelled_payment()
    t = pq.read_table(src / "payments.parquet")
    outcomes = ["CANCELLED_BY_CUSTOMER" if pid == p["payment_id"] else o
                for pid, o in zip(t.column("payment_id").to_pylist(), t.column("outcome").to_pylist())]
    t = t.set_column(t.column_names.index("outcome"), "outcome", pa.array(outcomes, pa.string()))
    pq.write_table(t, src / "payments.parquet")
    rep = _commit(src, roots)
    assert all(r.subject_id != p["payment_id"] for r in _labels(roots, rep.dataset_id))


def test_late_label_replaces_honest_backdated_label_blocks_it(roots: dict[str, Path]) -> None:
    late, back = sorted(
        (p for p in _payments() if p["payment_id"] not in {r["subject_id"] for r in _upload_labels()}),
        key=lambda p: p["event_time"])[:2]
    datasets.append_labels(roots["labels"], [
        # complaint after 45 days: HONEST after maturation stays in history, FRAUD applies afterwards
        LabelRow(subject_type=SubjectType.PAYMENT, subject_id=late["payment_id"], label="FRAUD",
                 event_time=late["event_time"], known_at=late["event_time"] + timedelta(days=45),
                 source=LabelSource.CUSTOMER_COMPLAINT),
        # a label known within the window: HONEST is not set
        LabelRow(subject_type=SubjectType.PAYMENT, subject_id=back["payment_id"], label="DISPUTE",
                 event_time=back["event_time"], known_at=back["event_time"] + timedelta(days=5),
                 source=LabelSource.ANALYST),
    ])
    rep = _commit(UPLOAD, roots, labels_store_dir=roots["labels"])
    rows = _labels(roots, rep.dataset_id)
    late_rows = sorted((r for r in rows if r.subject_id == late["payment_id"]), key=lambda r: r.known_at)
    assert [r.label for r in late_rows] == ["HONEST", "FRAUD"]
    cutoff_mid = late["event_time"] + timedelta(days=40)
    assert effective_labels(rows, cutoff_mid)[(SubjectType.PAYMENT, late["payment_id"])].label == "HONEST"
    assert effective_labels(rows)[(SubjectType.PAYMENT, late["payment_id"])].label == "FRAUD"
    assert [r.label for r in rows if r.subject_id == back["payment_id"]] == ["DISPUTE"]


# ---------------------------------------------------------------------------
# Current dataset and events
# ---------------------------------------------------------------------------


def test_current_dataset_single_version_is_itself(roots: dict[str, Path]) -> None:
    assert datasets.current_dataset(roots["datasets"]) is None
    rep = _commit(UPLOAD, roots)
    m = datasets.current_dataset(roots["datasets"], labels_store_dir=roots["labels"],
                                 events_store_dir=roots["events"])
    assert m is not None and m.dataset_id == rep.dataset_id
    assert len(datasets.list_datasets(roots["datasets"])) == 1


def test_current_dataset_merges_labels_and_events(roots: dict[str, Path]) -> None:
    _commit(UPLOAD, roots)
    shutil.copytree(LABEL_STORE, roots["labels"])
    # event: a new payment by Maria + an updated row of an existing payment + an orphan
    pays = pq.read_table(UPLOAD / "payments.parquet")
    first = pays.slice(0, 1).to_pylist()[0]
    later = first["known_at"] + timedelta(days=60)
    new = dict(first, payment_id="pmt_event_1", event_time=later, requested_at=later, known_at=later)
    upd = dict(first, outcome="HELD", known_at=first["known_at"] + timedelta(hours=1))
    orphan = dict(first, payment_id="pmt_orphan", customer_id="cust_ghost")
    batch = pa.Table.from_pylist([new, upd, orphan], schema=pays.schema)
    path = Path(roots["events"]) / "_batch.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(batch, path)
    ev = datasets.append_events(roots["events"], "payments", path, iban_hash_key=KEY, now=NOW)
    assert ev.name == "events_0001.parquet" and ev.parent.name == "payments"
    assert "creditor_iban" not in pq.read_schema(ev).names

    m = datasets.current_dataset(roots["datasets"], labels_store_dir=roots["labels"],
                                 events_store_dir=roots["events"], now=datetime(2026, 12, 30, tzinfo=UTC))
    assert m is not None and m.dataset_id == "ds_0002" and m.source.startswith("merge:ds_0001")
    d = roots["datasets"] / m.dataset_id
    p = read_dataset_entity(d, "payments").to_pylist()
    ids = [r["payment_id"] for r in p]
    assert "pmt_event_1" in ids and "pmt_orphan" not in ids and len(ids) == 38
    assert next(r for r in p if r["payment_id"] == first["payment_id"])["outcome"] == "HELD"
    assert next(r for r in p if r["payment_id"] == "pmt_event_1")["creditor_iban_hash"] == hash_iban(
        first["creditor_iban"], KEY)
    assert [i.check for i in m.report.entities["payments"].warnings if i.check == "reference"] == ["reference"]
    eff = effective_labels(read_labels(d / "labels.parquet"))
    assert eff[(SubjectType.PAYMENT, "pmt_0001")].label == "FRAUD"
    assert eff[(SubjectType.ACCOUNT, "acc_student_mule")].label == "MULE"
    assert read_dataset_manifest(d).control_cases_file == "control_cases.json"
    # inputs unchanged: same version
    again = datasets.current_dataset(roots["datasets"], labels_store_dir=roots["labels"],
                                     events_store_dir=roots["events"])
    assert again.dataset_id == m.dataset_id
    # new label: new version, the old one is unchanged
    datasets.append_labels(roots["labels"], [LabelRow(
        subject_type=SubjectType.PAYMENT, subject_id="pmt_event_1", label="FRAUD", event_time=later,
        known_at=later + timedelta(days=1), source=LabelSource.ANALYST)])
    third = datasets.current_dataset(roots["datasets"], labels_store_dir=roots["labels"],
                                     events_store_dir=roots["events"])
    assert third.dataset_id == "ds_0003"
    assert effective_labels(read_labels(roots["datasets"] / "ds_0003" / "labels.parquet"))[
        (SubjectType.PAYMENT, "pmt_event_1")].label == "FRAUD"


def test_current_dataset_unions_versions(src: Path, roots: dict[str, Path]) -> None:
    _commit(UPLOAD, roots)
    # second version: same entities, one customer updated (later known_at)
    t = pq.read_table(src / "customers.parquet")
    known = t.column("known_at").to_pylist()
    t = t.set_column(t.column_names.index("known_at"), "known_at",
                     pa.array([known[0] + timedelta(days=1)] + known[1:], t.schema.field("known_at").type))
    pq.write_table(t, src / "customers.parquet")
    _commit(src, roots)
    m = datasets.current_dataset(roots["datasets"])
    assert m.dataset_id == "ds_0003" and m.entities["customers"].rows == 24
    first_id = t.column("customer_id").to_pylist()[0]
    cust = {c["customer_id"]: c for c in read_dataset_entity(roots["datasets"] / m.dataset_id, "customers").to_pylist()}
    assert cust[first_id]["known_at"] == known[0] + timedelta(days=1)
    assert m.entities["labels"].rows == 31


def test_append_events_rejects_bad_batch(roots: dict[str, Path], tmp_path: Path) -> None:
    pays = pq.read_table(UPLOAD / "payments.parquet")
    bad = pays.slice(0, 2).drop(["amount_eur"])
    f = tmp_path / "bad.parquet"
    pq.write_table(bad, f)
    with pytest.raises(datasets.DatasetRejected):
        datasets.append_events(roots["events"], "payments", f, iban_hash_key=KEY)
    with pytest.raises(ValueError):
        datasets.append_events(roots["events"], "labels", f, iban_hash_key=KEY)
    assert not (roots["events"] / "payments").exists() or not any((roots["events"] / "payments").iterdir())


def test_label_files_applied_in_numeric_order(roots: dict[str, Path]) -> None:
    """API review #7: labels_10000 sorted before labels_9999, so a FRAUD correction with the same
    known_at lost to the old HONEST label."""
    from ti.contracts import write_labels

    pay = _unlabelled_payment()
    t = pay["event_time"]
    known = t + timedelta(days=3)
    base = dict(subject_type=SubjectType.PAYMENT, subject_id=pay["payment_id"], event_time=t, known_at=known,
                source=LabelSource.ANALYST)
    roots["labels"].mkdir(parents=True, exist_ok=True)
    write_labels(roots["labels"] / "labels_9999.parquet", [LabelRow(label="HONEST", **base)])
    write_labels(roots["labels"] / "labels_10000.parquet", [LabelRow(label="FRAUD", **base)])
    assert [r.label for r in read_labels(roots["labels"])] == ["HONEST", "FRAUD"]
    rep = _commit(UPLOAD, roots, labels_store_dir=roots["labels"])
    eff = effective_labels(_labels(roots, rep.dataset_id))
    assert eff[(SubjectType.PAYMENT, pay["payment_id"])].label == "FRAUD"
    # a new file after 10000 gets the next number
    assert datasets.append_labels(roots["labels"], [LabelRow(label="FRAUD", **base)]).name == "labels_10001.parquet"
