"""Upload contract: supplier details (hashed at commit) and optional B2B fields."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ti import datasets
from ti.contracts import (
    DatasetStatus,
    LoggedPaymentRequest,
    PaymentRequest,
    SessionInfo,
    ValidationReport,
    hash_supplier_key,
    normalize_supplier_id,
    normalize_supplier_name,
    read_dataset_entity,
    redact_payment_request,
    stored_spec,
    supplier_hashes,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
KEY = json.loads((FIXTURES / "fixture_info.json").read_text(encoding="utf-8"))["iban_hash_key"].encode()


def _commit(src: Path, roots: dict[str, Path]) -> ValidationReport:
    return datasets.commit_directory(src, roots["uploads"], roots["datasets"], iban_hash_key=KEY)


def _edit(path: Path, fn) -> None:  # type: ignore[no-untyped-def]
    pq.write_table(fn(pq.read_table(path)), path)


def _nulls(table: pa.Table, name: str) -> pa.Table:
    i = table.column_names.index(name)
    return table.set_column(i, pa.field(name, pa.string(), nullable=True), pa.nulls(table.num_rows, pa.string()))


def _warnings(rep: ValidationReport, entity: str, check: str) -> set[str]:
    return {w.field for w in rep.entities[entity].warnings if w.check == check}


# --- normalisation and hash ---------------------------------------------------


def test_normalization() -> None:
    assert normalize_supplier_id(" cy-1003 5612 l ") == "CY10035612L"
    assert normalize_supplier_id("  - ") is None
    assert normalize_supplier_name("Olive Supplies Ltd.") == normalize_supplier_name("OLIVE  supplies") == "olivesupplies"
    assert normalize_supplier_name("Ltd") is None and normalize_supplier_name(None) is None


def test_supplier_hashes_first_nonempty_id() -> None:
    by_vat = supplier_hashes(None, "CY 1004 7733 K", "HE 123", "Limassol Packaging", KEY)
    assert by_vat[0] == hash_supplier_key("id", "CY10047733K", KEY) and by_vat[0].startswith("sk_")
    assert supplier_hashes("", "  ", "HE 123", "X", KEY)[0] == hash_supplier_key("id", "HE123", KEY)
    no_id = supplier_hashes(None, None, None, "Nicosia Logistics Ltd", KEY)
    assert no_id[0] is None and no_id[1] == hash_supplier_key("name", "nicosialogistics", KEY)
    # same bank key - same hash; another key - another hash
    assert supplier_hashes("1", None, None, None, b"other")[0] != supplier_hashes("1", None, None, None, KEY)[0]


def test_stored_spec_has_hashes_not_raw_ids() -> None:
    for entity in ("payees", "payments"):
        names = stored_spec(entity).column_names
        assert {"supplier_id_hash", "supplier_name_hash"} <= set(names)
        assert not {"supplier_tin", "supplier_vat", "supplier_reg_no"} & set(names)
        assert not stored_spec(entity).column("supplier_id_hash").required
    assert "supplier_name_hash" in stored_spec("transactions").column_names


def test_redact_request_hashes_supplier_ids() -> None:
    from datetime import datetime, timezone

    t = datetime(2026, 11, 27, 12, tzinfo=timezone.utc)
    req = PaymentRequest(
        payment_id="p1", customer_id="c1", debtor_account_id="a1", amount=10.0, currency="EUR",
        creditor_iban="CY17002001280000001200527600", creditor_name="Olive Supplies Ltd",
        payment_type="SEPA_CT", vop_result="MATCH", vop_overridden=False, channel="MOBILE", device_id="d1",
        session=SessionInfo(session_id="s1", login_at=t, payee_added_in_session=False), requested_at=t,
        supplier_tin="CY-10035612L",
    )
    logged = redact_payment_request(req, KEY)
    assert isinstance(logged, LoggedPaymentRequest)
    assert logged.supplier_tin is None and logged.creditor_iban is None
    assert logged.supplier_id_hash == hash_supplier_key("id", "CY10035612L", KEY)
    assert logged.supplier_name_hash == hash_supplier_key("name", "olivesupplies", KEY)
    assert redact_payment_request(logged, KEY) == logged


# --- commit ------------------------------------------------------------------


def test_commit_hashes_supplier_ids(src: Path, roots: dict[str, Path]) -> None:
    rep = _commit(src, roots)
    assert rep.status == DatasetStatus.COMMITTED
    out = roots["datasets"] / rep.dataset_id
    payees = read_dataset_entity(out, "payees").to_pandas().set_index("payee_id")
    assert "supplier_tin" not in payees.columns
    assert payees.loc["pay_andreas_sup0", "supplier_id_hash"] == hash_supplier_key("id", "CY10035612L", KEY)
    assert payees.loc["pay_andreas_sup1", "supplier_id_hash"] == hash_supplier_key("id", "CY10047733K", KEY)
    assert pd.isna(payees.loc["pay_andreas_sup2", "supplier_id_hash"])
    assert payees.loc["pay_andreas_sup2", "supplier_name_hash"] == hash_supplier_key("name", "nicosialogistics", KEY)
    tx = read_dataset_entity(out, "transactions").to_pandas()
    assert tx["supplier_name_hash"].notna().all()


def test_stored_form_without_hashes_gets_name_hash(roots: dict[str, Path], tmp_path: Path) -> None:
    """A payees file in stored form without supplier hashes: the name hash is computed at commit."""
    ds = FIXTURES / "data" / "datasets" / "ds_0001"
    src = tmp_path / "stored_src"
    shutil.copytree(FIXTURES / "upload", src)
    stored = pq.read_table(ds / "payees.parquet").drop(["supplier_id_hash", "supplier_name_hash"])
    pq.write_table(stored, src / "payees.parquet")
    rep = _commit(src, roots)
    assert rep.status == DatasetStatus.COMMITTED, rep.entities["payees"].errors
    assert "payees.supplier_id_hash" not in rep.missing_optional_fields
    payees = read_dataset_entity(roots["datasets"] / rep.dataset_id, "payees").to_pandas().set_index("payee_id")
    assert payees.loc["pay_andreas_sup0", "supplier_name_hash"] == hash_supplier_key("name", "olivesupplies", KEY)
    assert "supplier_id_hash" not in payees.columns or payees["supplier_id_hash"].isna().all()


def test_b2b_columns_absent_are_warnings(src: Path, roots: dict[str, Path]) -> None:
    """No payments.device_id / session_id or payees.bank_bic -> the upload is accepted, with warnings
    (NaN features are checked by tests/features/test_supplier.py)."""
    _edit(src / "payments.parquet", lambda t: t.drop(["device_id", "session_id"]))
    _edit(src / "payees.parquet", lambda t: t.drop(["bank_bic"]))
    rep = _commit(src, roots)
    assert rep.status == DatasetStatus.COMMITTED, {e: r.errors for e, r in rep.entities.items() if r.errors}
    assert {"device_id", "session_id"} <= _warnings(rep, "payments", "missing_optional_field")
    assert "bank_bic" in _warnings(rep, "payees", "missing_optional_field")
    assert {"payments.device_id", "payments.session_id", "payees.bank_bic"} <= set(rep.missing_optional_fields)
    payments = read_dataset_entity(roots["datasets"] / rep.dataset_id, "payments")
    assert "device_id" not in payments.column_names and "session_id" not in payments.column_names


def test_b2b_null_values_do_not_break_references(src: Path, roots: dict[str, Path]) -> None:
    """Empty session_id / device_id in rows: referential integrity does not fail, null_share is a warning."""
    _edit(src / "payments.parquet", lambda t: _nulls(_nulls(t, "session_id"), "device_id"))
    rep = _commit(src, roots)
    assert rep.status == DatasetStatus.COMMITTED
    assert not [e for e in rep.entities["payments"].errors if e.check == "reference"]
    assert {"session_id", "device_id"} <= _warnings(rep, "payments", "null_share")
