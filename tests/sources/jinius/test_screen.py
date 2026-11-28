"""screen(): решение ядра по строке, проверки истории «поставщик ↔ IBAN», итог по файлу."""

from __future__ import annotations

import logging

from ti.contracts import PaymentAction, PaymentRequest
from ti.sources.jinius import (
    CheckCode,
    FileVerdict,
    JiniusPaymentRequest,
    SupplierHistory,
    parse_remittance,
    parse_sent_payments,
    screen,
    without_stopped,
)


def _history(J, *items):
    return SupplierHistory(parse_sent_payments(items))


def _codes(v):
    return {c.code for c in v.checks}


def test_same_supplier_new_iban_is_stopped(J, decide, context, caplog):
    """Главный сценарий: привычный поставщик, тот же TIN/VAT, но IBAN новый → строка остановлена."""
    history = _history(J, J.sent("OLD-1", J.IBAN_OLD, 400), J.sent("OLD-2", J.IBAN_OLD, 450))
    f = parse_remittance(J.remittance([
        J.line("R-1", J.IBAN_OLD, 420),                       # привычный IBAN
        J.line("R-2", J.IBAN_NEW, 9800, name="Supplier Ltd"),  # подмена IBAN
    ]))
    with caplog.at_level(logging.DEBUG, logger="ti.sources.jinius"):
        res = screen(f, decide, context=context, history=history)

    ok, bad = res.lines
    assert ok.sendable and not any(c.blocking for c in ok.checks)
    assert not bad.sendable
    assert CheckCode.SUPPLIER_IBAN_CHANGED in _codes(bad)
    assert CheckCode.AMOUNT_ABOVE_SUPPLIER_MAX in _codes(bad)
    assert res.verdict == FileVerdict.SEND_WITHOUT_STOPPED
    assert res.sendable_lines == [0] and res.stopped_lines == [1]
    # ядро получило признаки SME
    req = decide.requests[1]
    assert isinstance(req, JiniusPaymentRequest) and isinstance(req, PaymentRequest)
    assert req.supplier_known is True and req.iban_known_for_supplier is False
    assert req.supplier_known_ibans == 1 and req.supplier_paid_count == 2
    assert req.supplier_vat == "23807060A" and req.invoices[0].supplier_invoice_number == "INV-R-2"
    assert req.payment_id == "jinius:R-2" and req.debtor_account_id == "A-SME-1"
    assert decide.requests[0].iban_known_for_supplier is True
    # открытый IBAN — ни в тексте проверок, ни в логах
    text = " ".join(c.text for c in bad.checks) + caplog.text + res.model_dump_json()
    assert J.IBAN_NEW not in text and J.IBAN_OLD not in text
    assert bad.creditor_iban_masked.startswith(J.IBAN_NEW[:4]) and "…" in bad.creditor_iban_masked


def test_new_iban_detected_by_name_when_ids_missing_in_history(J, decide, context):
    history = _history(J, J.sent("OLD-1", J.IBAN_OLD, tin="", vat="", reg=""))
    res = screen([J.line("R-1", J.IBAN_NEW)], decide, context=context, history=history)
    v = res.lines[0]
    changed = [c for c in v.checks if c.code == CheckCode.SUPPLIER_IBAN_CHANGED]
    assert changed and "по имени" in changed[0].text
    assert res.verdict == FileVerdict.STOP_FILE  # единственная строка остановлена


def test_failed_payments_do_not_make_iban_trusted(J, decide, context):
    """Failed/RejectedByUser не делают IBAN «привычным»."""
    history = _history(J, J.sent("OLD-1", J.IBAN_OLD), J.sent("OLD-2", J.IBAN_NEW, status="Failed"))
    res = screen([J.line("R-1", J.IBAN_NEW)], decide, context=context, history=history)
    assert CheckCode.SUPPLIER_IBAN_CHANGED in _codes(res.lines[0])


def test_usual_supplier_send_all(J, decide, context):
    history = _history(J, J.sent("OLD-1", J.IBAN_OLD))
    res = screen(parse_remittance(J.remittance([J.line("R-1", J.IBAN_OLD), J.line("R-2", J.IBAN_OLD, 100)])),
                 decide, context=context, history=history)
    assert res.verdict == FileVerdict.SEND_ALL
    assert all(v.decision == PaymentAction.ALLOW for v in res.lines)


def test_without_history_new_supplier_goes_to_core(J, decide, context):
    res = screen([J.line("R-1", J.IBAN_NEW)], decide, context=context)
    assert res.verdict == FileVerdict.SEND_ALL
    assert decide.requests[0].supplier_known is None


def test_core_decision_stops_line_and_hold_stops_file(J, decide, context):
    f = parse_remittance(J.remittance([J.line("R-1", J.IBAN_OLD), J.line("R-2", J.IBAN_OLD),
                                       J.line("R-3", J.IBAN_OLD)]))
    decide.actions = {"R-2": PaymentAction.CHALLENGE, "R-3": PaymentAction.WARN}
    res = screen(f, decide, context=context)
    assert res.verdict == FileVerdict.SEND_WITHOUT_STOPPED and res.stopped_lines == [1]
    assert res.lines[2].sendable  # WARN можно отправить
    assert "CHALLENGE" in res.lines[1].stop_reasons[0]

    decide.actions = {"R-2": PaymentAction.HOLD}
    res = screen(f, decide, context=context)
    assert res.verdict == FileVerdict.STOP_FILE
    assert CheckCode.HOLD_IN_FILE in {c.code for c in res.file_checks}


def test_decide_failure_stops_line_not_screen(J, decide, context):
    decide.fail = {"R-2"}
    res = screen([J.line("R-1", J.IBAN_OLD), J.line("R-2", J.IBAN_OLD)], decide, context=context)
    assert res.lines[1].decision is None and CheckCode.DECISION_UNAVAILABLE in _codes(res.lines[1])
    assert res.verdict == FileVerdict.SEND_WITHOUT_STOPPED


def test_line_checks(J, decide, context):
    history = _history(J, J.sent("OLD-1", J.IBAN_OLD), J.sent("USED", J.IBAN_OTHER, name="Other Co",
                                                                 tin="999", vat="888", reg="777"))
    bad_iban = J.IBAN_OLD[:-1] + ("0" if J.IBAN_OLD[-1] != "0" else "1")
    lines = [
        J.line("R-1", bad_iban),
        J.line("R-2", J.IBAN_OLD, tin=None, vat=None),
        J.line("R-3", J.IBAN_OLD), J.line("R-3", J.IBAN_OLD),
        J.line("USED", J.IBAN_OLD),
        J.line("R-5", J.IBAN_OLD, creditor_name="John Smith"),
        J.line("R-6", J.IBAN_OLD, 500, invoices=[{"supplierInvoiceNumber": "X", "amount": 300, "discount": 0}]),
        J.line("R-7", J.IBAN_OLD, invoices=[]),
        J.line("R-8", J.IBAN_OTHER),
        J.line("R-9", J.IBAN_OLD, vat="DIFFERENT1"),
    ]
    res = screen(lines, decide, context=context, history=history)
    c = [_codes(v) for v in res.lines]
    assert CheckCode.INVALID_IBAN in c[0]
    assert CheckCode.SUPPLIER_IDS_INSUFFICIENT in c[1]
    assert CheckCode.DUPLICATE_REFERENCE in c[2] and CheckCode.DUPLICATE_REFERENCE in c[3]
    assert CheckCode.REFERENCE_ALREADY_SENT in c[4]
    assert CheckCode.CREDITOR_NAME_MISMATCH in c[5] and res.lines[5].sendable
    assert CheckCode.INVOICE_TOTAL_MISMATCH in c[6] and res.lines[6].sendable
    assert CheckCode.NO_INVOICES in c[7] and res.lines[7].sendable
    assert {CheckCode.SUPPLIER_IBAN_CHANGED, CheckCode.IBAN_OF_OTHER_SUPPLIER} <= c[8]
    assert CheckCode.SUPPLIER_IDS_CONFLICT in c[9] and res.lines[9].sendable
    assert res.stopped_lines == [0, 1, 2, 3, 4, 8]
    assert res.verdict == FileVerdict.SEND_WITHOUT_STOPPED


def test_name_with_legal_form_matches(J, decide, context):
    res = screen([J.line("R-1", J.IBAN_OLD, name="Supplier Ltd", creditor_name="SUPPLIER LIMITED")],
                 decide, context=context)
    assert CheckCode.CREDITOR_NAME_MISMATCH not in _codes(res.lines[0])


def test_header_checks_stop_file(J, decide, context):
    f = parse_remittance(J.remittance([J.line("R-1", J.IBAN_OLD, 100)], totalAmount=90.0))
    res = screen(f, decide, context=context)
    assert res.verdict == FileVerdict.STOP_FILE
    assert CheckCode.HEADER_TOTAL_MISMATCH in {c.code for c in res.file_checks}

    f = parse_remittance(J.remittance([J.line("R-1", J.IBAN_OLD)], numberOfPayments=2, executionDate="2026-11-01"))
    codes = {c.code for c in screen(f, decide, context=context).file_checks}
    assert {CheckCode.HEADER_COUNT_MISMATCH, CheckCode.EXECUTION_DATE_PAST} <= codes


def test_without_stopped_rebuilds_header_and_keeps_fields(J, decide, context):
    history = _history(J, J.sent("OLD-1", J.IBAN_OLD))
    raw = J.remittance([J.line("R-1", J.IBAN_OLD, 100), J.line("R-2", J.IBAN_NEW, 200),
                        J.line("R-3", J.IBAN_OLD, 50)])
    raw["groupHeader"]["customField"] = "keep-me"
    f = parse_remittance(raw)
    res = screen(f, decide, context=context, history=history)
    out = without_stopped(f, res)
    assert [x.reference for x in out.lines] == ["R-1", "R-3"]
    assert out.raw["groupHeader"]["numberOfPayments"] == 2
    assert out.raw["groupHeader"]["totalAmount"] == 150.0
    assert out.raw["groupHeader"]["customField"] == "keep-me"
    assert screen(out, decide, context=context, history=history).verdict == FileVerdict.SEND_ALL
