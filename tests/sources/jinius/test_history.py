"""История Jinius → файлы загрузки payees/payments по контракту; сквозной сценарий подмены IBAN."""

from __future__ import annotations

from datetime import datetime, timezone

import pyarrow.parquet as pq

from ti.contracts import read_entity
from ti.sources.jinius import (
    CheckCode,
    ExportContext,
    FileVerdict,
    SupplierHistory,
    history_to_upload,
    parse_remittance,
    parse_sent_payments,
    screen,
)

AS_OF = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
CTX = ExportContext(customer_id="C-SME-1", debtor_account_id="A-SME-1", device_id="dev-1", session_id="s-1",
                    account_ids={"351012345671": "A-SME-1"})


def _payments(J):
    return parse_sent_payments([
        J.sent("P1", J.IBAN_OLD, 400, created="2026-09-01T09:00:00Z", paid_on="2026-09-01T10:00:00Z"),
        J.sent("P2", J.IBAN_OLD, 450, created="2026-10-01T09:00:00Z", paid_on="2026-10-01T10:00:00Z"),
        J.sent("P3", J.IBAN_NEW, 10, status="Failed", created="2026-10-02T09:00:00Z"),
        J.sent("P4", J.IBAN_NEW, 10, status="RejectedByUser", created="2026-10-03T09:00:00Z"),
        J.sent("P5", J.IBAN_OTHER, 10, status="PendingApproval", created="2026-11-27T09:00:00Z"),
    ])


def test_history_to_upload_rows(J):
    exp = history_to_upload(_payments(J), CTX, as_of=AS_OF)
    assert exp.skipped_pending == 1
    by_id = {r["payment_id"]: r for r in exp.payments}
    assert set(by_id) == {"jinius:P1", "jinius:P2", "jinius:P3", "jinius:P4"}
    assert by_id["jinius:P1"]["outcome"] == "EXECUTED"
    assert by_id["jinius:P3"]["outcome"] == "REJECTED"
    assert by_id["jinius:P4"]["outcome"] == "CANCELLED_BY_CUSTOMER"
    assert by_id["jinius:P1"]["debtor_account_id"] == "A-SME-1"
    assert all(r["known_at"] >= r["event_time"] for r in exp.payments + exp.payees)

    payees = {r["iban"]: r for r in exp.payees}
    assert set(payees) == {J.IBAN_OLD, J.IBAN_NEW}
    old, new = payees[J.IBAN_OLD], payees[J.IBAN_NEW]
    assert old["payments_count"] == 2 and old["total_paid_eur"] == 850.0
    assert old["first_paid_at"] == datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
    assert new["payments_count"] == 0 and new["first_paid_at"] is None
    assert old["bank_bic"] == "BCYPCY2N" and new["bank_bic"] == "HEBACY2N"
    assert J.IBAN_OLD not in old["payee_id"]


def test_upload_files_conform_to_contract(J, tmp_path):
    exp = history_to_upload(_payments(J), CTX, as_of=AS_OF)
    paths = exp.write(tmp_path)
    payees = read_entity(paths["payees"], "payees", stored=False)
    payments = read_entity(paths["payments"], "payments", stored=False)
    assert payees.num_rows == 2 and payments.num_rows == 4
    assert pq.read_table(paths["payments"]).column("vop_result").to_pylist() == ["NOT_AVAILABLE"] * 4


def test_empty_history_writes_empty_files(tmp_path):
    paths = history_to_upload([], CTX, as_of=AS_OF).write(tmp_path)
    assert read_entity(paths["payees"], "payees", stored=False).num_rows == 0


def test_end_to_end_client_history_catches_iban_swap(client, transport, J, decide, context):
    """История из API → SupplierHistory → проверка файла, где у привычного поставщика новый IBAN."""
    transport.routes[("GET", "/v3/remittances/sent/payments")] = (200, [
        J.sent("P1", J.IBAN_OLD, 400), J.sent("P2", J.IBAN_OLD, 450)])
    history = SupplierHistory(client.sent_payments())
    f = parse_remittance(J.remittance([J.line("NEW-1", J.IBAN_NEW, 430)]))
    res = screen(f, decide, context=context, history=history)
    assert res.verdict == FileVerdict.STOP_FILE
    assert CheckCode.SUPPLIER_IBAN_CHANGED in {c.code for c in res.lines[0].checks}
