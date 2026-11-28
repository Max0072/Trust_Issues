"""Адаптер Jinius (B2B-платежи поставщикам, ремиттансы). docs/jinius.md.

* :class:`JiniusClient` — API: токен, проверка и отправка ремиттанса, статусы, история платежей.
  Настройки — ``JINIUS_BASE_URL``, ``JINIUS_CLIENT_ID``, ``JINIUS_CLIENT_SECRET`` из окружения.
* :func:`screen` — проверка файла до отправки: по строке решение ядра (функция передаётся
  аргументом) и проверки истории «поставщик ↔ IBAN»; итог по файлу.
* :func:`history_to_upload` — история отправленных платежей → файлы загрузки ``payees``, ``payments``.

Импортирует только ``ti.contracts`` и себя.
"""

from ti.sources.jinius._client import (
    ENV_BASE_URL,
    ENV_CLIENT_ID,
    ENV_CLIENT_SECRET,
    HttpResponse,
    JiniusClient,
    JiniusConfigError,
    JiniusError,
    JiniusSettings,
    Transport,
    urllib_transport,
)
from ti.sources.jinius._history import (
    OUTCOME_BY_STATUS,
    ExportContext,
    JiniusPaymentStatus,
    SentPayment,
    SupplierHistory,
    UploadExport,
    bic_for_iban,
    history_to_upload,
    parse_sent_payment,
    parse_sent_payments,
    payment_id_for_reference,
)
from ti.sources.jinius._redact import mask_iban, redact
from ti.sources.jinius._remittance import (
    GroupHeader,
    RemittanceFile,
    RemittanceLine,
    build_remittance,
    iban_is_valid,
    parse_remittance,
)
from ti.sources.jinius._screen import (
    Check,
    CheckCode,
    DecideFn,
    FileVerdict,
    JiniusPaymentRequest,
    LineVerdict,
    ScreenContext,
    ScreeningResult,
    screen,
    without_stopped,
)

__all__ = [n for n in dir() if not n.startswith("_")]
