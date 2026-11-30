"""``ti.audit`` — audit of service actions and data erasure at the data subject's request.

Imports only ``ti.contracts``. Opens no storage by itself:

- the log (:class:`AuditLog`) writes to an ``AuditStore`` passed in by the assembly layer
  (``svc.storage.audit``); each entry holds the hash of the previous one, :meth:`AuditLog.verify`
  checks the chain;
- store wrappers (:class:`AuditedRegistryStore` etc.) receive the store and a write function;
- erasure (:func:`erase_subject`) receives from the assembly layer a list of :class:`Eraser` — one
  per data owner — and pure pseudonymization functions (:class:`Scrubber`).

No personal data or plain IBANs go into the audit: a decision is only decision_id and the action,
the erasure subject is an irreversible pseudonym.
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
"""Audit events."""

__all__ = [
    "ACTION_ROLE", "CALLER", "CATEGORIES", "EVENTS", "OWNED_CATEGORIES", "OWNER_COLUMNS", "PSEUDONYM_PREFIX",
    "REPLACE_ONLY_CATEGORIES", "AuditLog", "AuditUnavailable", "AuditedDecisionLog", "AuditedRegistryStore",
    "AuditedStateStore", "AuditedWatchlistStore", "Caller", "ErasureContext", "ErasureReport", "Eraser",
    "OwnerResult", "Pseudonymizer", "Scrubber", "SubjectIds", "VerifyProblem", "VerifyResult", "actor_string",
    "build_event", "caller", "decision_detail", "discover_ids", "erase_subject", "event_hash",
    "registry_audit_action",
]
