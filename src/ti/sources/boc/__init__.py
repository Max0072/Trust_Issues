"""Адаптер песочницы Bank of Cyprus (PSD2): клиент API, выгрузка счетов и выписок в файлы
загрузки, сценарий живого платежа. Импортирует только ``ti.contracts`` и себя.

Порядок вызовов и особенности песочницы — docs/boc-sandbox.md, docs/boc-endpoints.md.
"""

from ti.sources.boc.client import (
    DEFAULT_BASE_URL,
    DEFAULT_REDIRECT_URI,
    BocClient,
    BocSettings,
    CustomerContext,
    Response,
    Transport,
    urllib_transport,
)
from ti.sources.boc.errors import (
    BocConfigError,
    BocError,
    BocHTTPError,
    BocNetworkError,
    BocResponseError,
)
from ti.sources.boc.mapping import (
    CustomerProfile,
    UploadTables,
    fetch_upload,
    subscription_customer_id,
    to_upload,
    write_upload,
)
from ti.sources.boc.payment import (
    ExecutedPayment,
    InitiatedPayment,
    PaymentOrder,
    PaymentStatus,
    check_funds,
    execute,
    initiate,
    status,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_REDIRECT_URI",
    "BocClient",
    "BocConfigError",
    "BocError",
    "BocHTTPError",
    "BocNetworkError",
    "BocResponseError",
    "BocSettings",
    "CustomerContext",
    "CustomerProfile",
    "ExecutedPayment",
    "InitiatedPayment",
    "PaymentOrder",
    "PaymentStatus",
    "Response",
    "Transport",
    "UploadTables",
    "check_funds",
    "execute",
    "fetch_upload",
    "initiate",
    "status",
    "subscription_customer_id",
    "to_upload",
    "urllib_transport",
    "write_upload",
]
