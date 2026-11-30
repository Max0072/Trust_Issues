"""Upload intake and commit: equivalence to the ds_0001 sample, IBAN, CSV, versions."""

from __future__ import annotations

import io
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ti import datasets
from ti.contracts import (
    ENTITY_NAMES,
    IBAN_COLUMNS,
    DatasetStatus,
    hash_iban,
    iban_key_fingerprint,
    read_control_cases,
    read_dataset_entity,
    read_dataset_manifest,
    read_labels,
)
from ti.contracts.paths import dataset_dir

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
UPLOAD = FIXTURES / "upload"
DS_0001 = FIXTURES / "data" / "datasets" / "ds_0001"
KEY = json.loads((FIXTURES / "fixture_info.json").read_text(encoding="utf-8"))["iban_hash_key"].encode()
NOW = datetime(2026, 11, 27, 6, 0, tzinfo=timezone.utc)


def read(path: Path) -> pa.Table:
    return pq.read_table(path)


def _commit(src: Path, roots: dict[str, Path], **kw) -> datasets.ValidationReport:
    up = datasets.create_upload(roots["uploads"])
    for entity in ENTITY_NAMES:
        f = src / f"{entity}.parquet"
        if f.exists():
            datasets.put_entity_file(roots["uploads"] / up, entity, f)
    if (src / "control_cases.json").exists():
        datasets.put_control_cases(roots["uploads"] / up, src / "control_cases.json")
    return datasets.commit_upload(roots["uploads"] / up, roots["datasets"], iban_hash_key=KEY, now=NOW, **kw)


def _label_set(rows) -> set[str]:
    return {r.model_dump_json() for r in rows}


def test_commit_fixture_matches_ds_0001(roots: dict[str, Path]) -> None:
    rep = _commit(UPLOAD, roots, source="fixture")
    assert rep.status == DatasetStatus.COMMITTED and rep.ok
    assert rep.dataset_id == "ds_0001" and rep.version == 1
    assert rep.upload_id == "up_0001"
    assert all(not r.errors for r in rep.entities.values())

    out = roots["datasets"] / "ds_0001"
    got = read_dataset_manifest(out)
    want = read_dataset_manifest(DS_0001)
    assert got.iban_key_fingerprint == want.iban_key_fingerprint == iban_key_fingerprint(KEY)
    assert got.period.from_ == want.period.from_ and got.period.to == want.period.to
    assert got.report == rep
    assert set(got.entities) == set(want.entities)
    for entity, ef in want.entities.items():
        assert got.entities[entity].columns == ef.columns, entity
        assert got.entities[entity].rows == ef.rows, entity
        if entity == "labels":
            continue
        assert read_dataset_entity(out, entity).equals(read_dataset_entity(DS_0001, entity)), entity
    # labels with maturation match as a set of rows
    assert _label_set(read_labels(out / "labels.parquet")) == _label_set(read_labels(DS_0001 / "labels.parquet"))
    assert got.control_cases_file == "control_cases.json"
    assert read_control_cases(out / "control_cases.json") == read_control_cases(DS_0001 / "control_cases.json")


def test_no_open_iban_in_dataset(roots: dict[str, Path]) -> None:
    rep = _commit(UPLOAD, roots)
    out = dataset_dir(rep.dataset_id, roots["datasets"].parent)
    for entity, mapping in IBAN_COLUMNS.items():
        raw_tab = read(UPLOAD / f"{entity}.parquet")
        stored = pq.read_table(out / f"{entity}.parquet")
        for raw, (h, country, bank) in mapping.items():
            assert raw not in stored.column_names
            expected = [hash_iban(v, KEY) for v in raw_tab.column(raw).to_pylist()]
            assert stored.column(h).to_pylist() == expected
            if country:
                assert stored.column(country).to_pylist()[0] == raw_tab.column(raw).to_pylist()[0][:2]
            if bank:
                assert all(":" in v for v in stored.column(bank).to_pylist())
    # no plain IBAN anywhere in the bytes of the version's files
    some_iban = read(UPLOAD / "payments.parquet").column("creditor_iban").to_pylist()[0]
    for f in out.glob("*"):
        assert some_iban.encode() not in f.read_bytes()


def test_csv_upload_equals_parquet(tmp_path: Path, roots: dict[str, Path]) -> None:
    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    for entity in ENTITY_NAMES:
        df = pq.read_table(UPLOAD / f"{entity}.parquet").to_pandas()
        for c in df.columns:
            if isinstance(df[c].dtype, pd.DatetimeTZDtype):
                df[c] = df[c].map(lambda v: None if pd.isna(v) else v.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
        (csv_dir / f"{entity}.csv").write_text(df.to_csv(index=False), encoding="utf-8")
    (csv_dir / "control_cases.json").write_bytes((UPLOAD / "control_cases.json").read_bytes())

    rep = datasets.commit_directory(csv_dir, roots["uploads"], roots["datasets"], iban_hash_key=KEY)
    assert rep.ok, rep
    ref = _commit(UPLOAD, roots)
    a, b = roots["datasets"] / rep.dataset_id, roots["datasets"] / ref.dataset_id
    for entity in ENTITY_NAMES:
        if entity == "labels":
            assert _label_set(read_labels(a / "labels.parquet")) == _label_set(read_labels(b / "labels.parquet"))
        else:
            assert read_dataset_entity(a, entity).equals(read_dataset_entity(b, entity)), entity


def test_put_entity_file_bytes_and_format(roots: dict[str, Path]) -> None:
    up = roots["uploads"] / datasets.create_upload(roots["uploads"])
    p = datasets.put_entity_file(up, "customers", (UPLOAD / "customers.parquet").read_bytes())
    assert p == up / "customers.parquet" and pq.read_table(p).num_rows == 24
    csv = pq.read_table(UPLOAD / "devices.parquet").to_pandas().to_csv(index=False).encode()
    p = datasets.put_entity_file(up, "devices", csv, fmt="csv")
    assert pq.read_table(p).num_rows == 26
    with pytest.raises(ValueError):
        datasets.put_entity_file(up, "unknown_entity", csv, fmt="csv")
    with pytest.raises(ValueError):
        datasets.put_entity_file(up, "devices", Path("x.txt"))
    with pytest.raises(ValueError):
        datasets.put_control_cases(up, b'{"schema_version": "1.0"}')


def test_create_upload_ids(roots: dict[str, Path]) -> None:
    assert datasets.create_upload(roots["uploads"]) == "up_0001"
    assert datasets.create_upload(roots["uploads"]) == "up_0002"
    assert (roots["uploads"] / "up_0002").is_dir()


def test_versions_immutable_and_listed(roots: dict[str, Path]) -> None:
    assert datasets.list_datasets(roots["datasets"]) == []
    assert datasets.latest_dataset(roots["datasets"]) is None
    r1 = _commit(UPLOAD, roots)
    before = {f.name: f.read_bytes() for f in (roots["datasets"] / r1.dataset_id).iterdir()}
    assert _commit(UPLOAD, roots).dataset_id == r1.dataset_id  # same content, same version
    r2 = _commit(UPLOAD, roots, maturation_days=7)  # different commit parameters, different version content
    assert (r1.dataset_id, r2.dataset_id) == ("ds_0001", "ds_0002")
    after = {f.name: f.read_bytes() for f in (roots["datasets"] / r1.dataset_id).iterdir()}
    assert before == after
    assert [m.dataset_id for m in datasets.list_datasets(roots["datasets"])] == ["ds_0001", "ds_0002"]
    assert datasets.latest_dataset(roots["datasets"]).version == 2
    assert not [p for p in roots["datasets"].iterdir() if p.name.startswith(".")]


def test_commit_is_idempotent_and_upload_closed(roots: dict[str, Path]) -> None:
    up = roots["uploads"] / datasets.create_upload(roots["uploads"])
    for entity in ENTITY_NAMES:
        datasets.put_entity_file(up, entity, UPLOAD / f"{entity}.parquet")
    r1 = datasets.commit_upload(up, roots["datasets"], iban_hash_key=KEY, now=NOW)
    r2 = datasets.commit_upload(up, roots["datasets"], iban_hash_key=KEY, now=NOW)
    assert r1 == r2 and len(datasets.list_datasets(roots["datasets"])) == 1
    with pytest.raises(ValueError):
        datasets.put_entity_file(up, "customers", UPLOAD / "customers.parquet")
    # control_cases not sent, so the version has none
    assert read_dataset_manifest(roots["datasets"] / r1.dataset_id).control_cases_file is None


def test_validate_upload_writes_nothing(roots: dict[str, Path]) -> None:
    up = roots["uploads"] / datasets.create_upload(roots["uploads"])
    for entity in ENTITY_NAMES:
        datasets.put_entity_file(up, entity, UPLOAD / f"{entity}.parquet")
    rep = datasets.validate_upload(up, iban_hash_key=KEY)
    assert rep.ok and rep.dataset_id is None
    assert not roots["datasets"].exists()
    assert sorted(p.name for p in up.iterdir()) == sorted(f"{e}.parquet" for e in ENTITY_NAMES)


def test_prehashed_iban_accepted(src: Path, roots: dict[str, Path]) -> None:
    """The source sent an already hashed IBAN (stored form): accepted as is."""
    df = pq.read_table(src / "payees.parquet").to_pandas()
    df["iban_hash"] = df.pop("iban").map(lambda v: hash_iban(v, KEY))
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    (src / "payees.parquet").write_bytes(buf.getvalue())
    rep = _commit(src, roots)
    assert rep.ok
    t = read_dataset_entity(roots["datasets"] / rep.dataset_id, "payees")
    assert t.column("iban_hash").to_pylist() == df["iban_hash"].tolist()
    assert t.column("bank_code").null_count == t.num_rows  # the bank code cannot be recovered from the hash


def test_upload_has_no_open_iban_after_commit(roots: dict[str, Path]) -> None:
    """API review #3: after commit, plain IBANs stayed in data/uploads/<up>/."""
    rep = _commit(UPLOAD, roots)
    up = roots["uploads"] / rep.upload_id
    assert sorted(p.name for p in up.iterdir()) == ["report.json"]
    ibans = [v.encode() for v in read(UPLOAD / "payments.parquet").column("creditor_iban").to_pylist()]
    for f in roots["uploads"].rglob("*"):
        if f.is_file():
            assert not any(i in f.read_bytes() for i in ibans)
    # a repeated commit of the same upload gives the same version, even though the files are gone
    again = datasets.commit_upload(up, roots["datasets"], iban_hash_key=KEY, now=NOW)
    assert again.dataset_id == rep.dataset_id
    # a rejected upload keeps its files (they can be fixed)
    up2 = roots["uploads"] / datasets.create_upload(roots["uploads"])
    datasets.put_entity_file(up2, "customers", b"customer_id,customer_type\ncust_x,ALIEN\n", fmt="csv")
    with pytest.raises(datasets.DatasetRejected):
        datasets.commit_upload(up2, roots["datasets"], iban_hash_key=KEY, now=NOW)
    assert (up2 / "customers.parquet").exists()


# --- plain IBANs in the dataset version and in the fixtures -----------------------------

IBAN_LIKE = re.compile(rb"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]){11,30}(?![A-Za-z0-9])")


def _iban_like_strings(root: Path) -> dict[str, list[str]]:
    """IBAN-like strings in all files of the directory: Parquet by the values of string
    columns, everything else by the file's bytes."""
    found: dict[str, list[str]] = {}
    for f in sorted(root.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix == ".parquet":
            t = pq.read_table(f)
            values = [str(v).encode() for name in t.column_names if pa.types.is_string(t.schema.field(name).type)
                      for v in t.column(name).to_pylist() if v is not None]
        else:
            values = [f.read_bytes()]
        hits = [m.decode("latin-1") for v in values for m in IBAN_LIKE.findall(v)]
        if hits:
            found[str(f.relative_to(root))] = hits[:3]
    return found


def test_regex_finds_open_iban() -> None:
    """The check itself catches IBANs: the sample's upload form contains them."""
    assert "control_cases.json" in _iban_like_strings(UPLOAD)
    assert "payments.parquet" in _iban_like_strings(UPLOAD)


def test_fixture_data_has_no_open_iban() -> None:
    """The fixtures in tests/fixtures/data (dataset version, decision log, models...) contain no plain IBANs.
    Previously: control_cases.json of version ds_0001 and the log decisions/2026-11-26.jsonl."""
    assert _iban_like_strings(FIXTURES / "data") == {}


def test_fresh_dataset_version_has_no_open_iban(roots: dict[str, Path]) -> None:
    """Committing an upload and building the current dataset (merge with labels) leave no plain IBANs;
    control cases are stored hashed with the same key and can still be read."""
    rep = _commit(UPLOAD, roots)
    ds = roots["datasets"] / rep.dataset_id
    datasets.append_labels(roots["labels"], read_labels(DS_0001 / "labels.parquet")[:1])
    merged = datasets.current_dataset(roots["datasets"], labels_store_dir=roots["labels"], iban_hash_key=KEY)
    assert merged is not None and merged.dataset_id != rep.dataset_id
    assert _iban_like_strings(roots["datasets"]) == {}
    upload_cases = {c.case_id: c.request for c in read_control_cases(UPLOAD / "control_cases.json").cases}
    for d in (ds, roots["datasets"] / merged.dataset_id):
        for case in read_control_cases(d / "control_cases.json").cases:
            req = case.request
            assert req.creditor_iban is None
            assert req.creditor_iban_hash == hash_iban(upload_cases[case.case_id].creditor_iban, KEY)
            assert req.creditor_country and req.creditor_bank_code
