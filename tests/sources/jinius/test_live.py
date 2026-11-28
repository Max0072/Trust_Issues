"""Настоящий Jinius. Не запускается по умолчанию: нужен TI_JINIUS_LIVE=1 и ключи в окружении.

Только чтение и filevalidation: файл на оплату не отправляется.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timezone

import pytest

from ti.sources.jinius import JiniusClient, build_remittance

pytestmark = [
    pytest.mark.jinius_live,
    pytest.mark.skipif(os.environ.get("TI_JINIUS_LIVE") != "1", reason="живой Jinius: TI_JINIUS_LIVE=1"),
]


def test_live_token_history_and_validation():
    client = JiniusClient.from_env()
    assert client.token()
    history = client.sent_payments()
    assert isinstance(history, list)
    stamp = datetime.now(timezone.utc).strftime("%m%d%H%M%S")
    f = build_remittance(
        {"remittanceAdviceId": f"TI-LIVE-{stamp}", "creationDateTime": datetime.now(timezone.utc),
         "executionDate": date.today()},
        [{"paymentDetails": {"debtorDetails": {"accountNumber": "351012345671"},
                             "creditorDetails": {"iban": "CY17002001280000001200527600",
                                                 "creditorName": "Supplier Ltd"},
                             "amount": 1.0, "currency": "EUR", "paymentReference": f"TIL{stamp}"},
          "supplier": {"taxIdentificationNumber": "11207060A", "vatNumber": "23807060A",
                       "companyName": "Supplier Ltd"}}],
    )
    assert client.validate_remittance(f)
