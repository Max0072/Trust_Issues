"""``ti.audit`` — аудит действий сервиса и удаление данных по запросу субъекта.

Импортирует только ``ti.contracts``. Хранилищ сам не открывает:

- журнал (:class:`AuditLog`) пишет в ``AuditStore``, который передаёт слой сборки
  (``svc.storage.audit``); каждая запись содержит хеш предыдущей, :meth:`AuditLog.verify` проверяет цепочку;
- обёртки хранилищ (:class:`AuditedRegistryStore` и др.) получают хранилище и функцию записи;
- удаление (:func:`erase_subject`) получает от слоя сборки список :class:`Eraser` — по одному
  на владельца данных — и чистые функции обезличивания (:class:`Scrubber`).

В аудит не идут персональные данные и открытые IBAN: решение — только decision_id и действие,
субъект удаления — необратимый псевдоним.
"""

from ti.audit._erase import (
    ErasureContext,
    ErasureReport,
    Eraser,
    OwnerResult,
    discover_ids,
    erase_subject,
)
from ti.audit._log import (
    ACTION_ROLE,
    CALLER,
    AuditLog,
    AuditUnavailable,
    Caller,
    VerifyProblem,
    VerifyResult,
    actor_string,
    build_event,
    caller,
    event_hash,
)
from ti.audit._proxy import (
    AuditedDecisionLog,
    AuditedRegistryStore,
    AuditedStateStore,
    AuditedWatchlistStore,
    decision_detail,
    registry_audit_action,
)
from ti.audit._scrub import (
    CATEGORIES,
    OWNED_CATEGORIES,
    OWNER_COLUMNS,
    PSEUDONYM_PREFIX,
    REPLACE_ONLY_CATEGORIES,
    Pseudonymizer,
    Scrubber,
    SubjectIds,
)

EVENTS = (
    "decision", "upload", "commit", "labels", "training_run", "register", "approve", "promote", "retire",
    "rollback", "attach_config", "config", "config_rollback", "mode", "watchlist", "retraining_policy", "erase",
    "readiness", "monitoring_check",
)
"""События аудита."""

__all__ = [
    "ACTION_ROLE", "CALLER", "CATEGORIES", "EVENTS", "OWNED_CATEGORIES", "OWNER_COLUMNS", "PSEUDONYM_PREFIX",
    "REPLACE_ONLY_CATEGORIES", "AuditLog", "AuditUnavailable", "AuditedDecisionLog", "AuditedRegistryStore",
    "AuditedStateStore", "AuditedWatchlistStore", "Caller", "ErasureContext", "ErasureReport", "Eraser",
    "OwnerResult", "Pseudonymizer", "Scrubber", "SubjectIds", "VerifyProblem", "VerifyResult", "actor_string",
    "build_event", "caller", "decision_detail", "discover_ids", "erase_subject", "event_hash",
    "registry_audit_action",
]
