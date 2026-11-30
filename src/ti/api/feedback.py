"""Feedback rules: what a payment from serving teaches the model (used by ``ti datasets export-serving``).

Serving produces three kinds of evidence about a payment: the decision (and whether it was in the holdout),
the outcome reported by the bank (EXECUTED / CANCELLED_BY_CUSTOMER / REJECTED) and labels (operator verdicts
and customer complaints, ``POST /v1/serving/labels``). The rules below turn them into exactly one label per
payment, as known at ``as_of``:

* ``fraud`` — the effective label is FRAUD or PROBABLE_FRAUD (operator, AML or customer complaint): kept as is.
  An operator who rejected a payment as fraud sends REJECTED + a FRAUD label: it is FRAUD.
* ``other_label`` — another fraud-family label (ATO, DISPUTE, FALSE_CLAIM, FRAUD_OTHER) or an explicit
  UNKNOWN: kept as is (model 1 trains only on FRAUD / HONEST, so these rows do not train it).
* ``released_matured`` — the operator released the payment as genuine (HONEST), it then EXECUTED and the
  maturation period passed with no complaint: HONEST, known_at = the later of the verdict and maturity.
* ``matured`` — the payment executed (outcome EXECUTED, or no outcome while the service let it through
  or never decided on it), no label and the maturation period passed: HONEST (source MATURATION).
* excluded (UNKNOWN, source SERVING_EXPORT, known_at = requested_at — it blocks maturation at commit):
  ``immature`` (executed, maturation period not over at as_of), ``stopped_pending`` (stopped by the service,
  no outcome yet), ``released_not_executed`` (HONEST verdict but the payment did not execute),
  ``rejected_unconfirmed`` (REJECTED without a fraud label: the bank may reject for other reasons),
  ``cancelled`` (cancelled by the customer without any warning from the service),
  ``cancelled_after_warning`` (cancelled after WARN / CHALLENGE / COOLING_OFF / HOLD, policy EXCLUDE).
* ``cancelled_after_warning_probable`` — the same cancellation with policy PROBABLE_FRAUD: PROBABLE_FRAUD
  (source SERVING_EXPORT), which model 1 uses only with ``include_probable_fraud``.

A label known after ``as_of`` does not exist yet; neither does an outcome reported after it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, Sequence

from ti.contracts import CancelledAfterWarning, LabelRow, LabelSource, PaymentAction, PaymentLabel, PaymentOutcome, SubjectType

PASSED_ACTIONS = frozenset({PaymentAction.ALLOW, PaymentAction.WARN})
"""Actions after which the payment goes ahead without a reported outcome (as the service's history assumes)."""
WARNING_ACTIONS = frozenset({PaymentAction.WARN, PaymentAction.CHALLENGE, PaymentAction.COOLING_OFF,
                             PaymentAction.HOLD})
"""A cancellation after one of these is evidence of a scam the warning worked on — or of friction."""
FRAUD_LABELS = frozenset({PaymentLabel.FRAUD.value, PaymentLabel.PROBABLE_FRAUD.value})
VERDICT_SOURCES = frozenset({LabelSource.ANALYST, LabelSource.AML, LabelSource.CUSTOMER_COMPLAINT})


EXCLUDED_RULES = ("immature", "stopped_pending", "released_not_executed", "rejected_unconfirmed", "cancelled",
                  "cancelled_after_warning")


@dataclass(frozen=True)
class ServedPayment:
    """What serving knows about one payment."""

    payment_id: str
    requested_at: datetime
    outcome: str | None = None
    """PaymentOutcome value as reported (None — nothing reported by as_of)."""
    applied_action: PaymentAction | None = None
    """What the bank applied after the service's decision (None — the service did not decide on it)."""
    holdout: bool = False


@dataclass
class Harvest:
    labels: list[LabelRow]
    """One payment label per payment of ``payments`` plus all account labels."""
    rules: dict[str, str]
    """payment_id → rule that labelled it."""

    def counts(self) -> dict[str, int]:
        return dict(sorted(Counter(self.rules.values()).items()))


def _effective(labels: Iterable[LabelRow], as_of: datetime) -> dict[str, LabelRow]:
    """Latest payment label known at ``as_of`` (maturation rows are ignored: maturity is decided here)."""
    best: dict[str, LabelRow] = {}
    for r in labels:
        if r.subject_type != SubjectType.PAYMENT or r.source == LabelSource.MATURATION or r.known_at > as_of:
            continue
        cur = best.get(r.subject_id)
        if cur is None or r.known_at >= cur.known_at:
            best[r.subject_id] = r
    return best


def harvest_labels(
    payments: Sequence[ServedPayment],
    labels: Sequence[LabelRow],
    *,
    as_of: datetime,
    maturation_days: int,
    cancelled_after_warning: CancelledAfterWarning | str = CancelledAfterWarning.EXCLUDE,
) -> Harvest:
    """Apply the feedback rules (module docstring) to every payment; account labels pass through."""
    policy = CancelledAfterWarning(cancelled_after_warning)
    window = timedelta(days=maturation_days)
    eff = _effective(labels, as_of)
    accounts = {(r.subject_id, r.known_at): r for r in labels
                if r.subject_type == SubjectType.ACCOUNT and r.known_at <= as_of}
    out: list[LabelRow] = list(accounts.values())
    rules: dict[str, str] = {}

    for p in payments:
        t = p.requested_at
        lab = eff.get(p.payment_id)

        def emit(rule: str, label: str, source: LabelSource, known_at: datetime, *, keep: LabelRow | None = None,
                 p: ServedPayment = p, t: datetime = t) -> None:
            rules[p.payment_id] = rule
            if keep is not None:
                out.append(keep)
                return
            out.append(LabelRow(subject_type=SubjectType.PAYMENT, subject_id=p.payment_id, label=label,
                                scam_type=lab.scam_type if lab is not None and label in FRAUD_LABELS else None,
                                case_id=lab.case_id if lab is not None else None,
                                event_time=t, known_at=max(known_at, t), source=source))

        def exclude(rule: str) -> None:
            emit(rule, PaymentLabel.UNKNOWN.value, LabelSource.SERVING_EXPORT, t)

        if lab is not None and lab.label in FRAUD_LABELS:
            emit("fraud", lab.label, lab.source, lab.known_at, keep=lab)
            continue
        if lab is not None and lab.label != PaymentLabel.HONEST.value:
            emit("other_label", lab.label, lab.source, lab.known_at, keep=lab)
            continue

        outcome = p.outcome
        executed = outcome == PaymentOutcome.EXECUTED.value or (
            outcome is None and (p.applied_action is None or p.applied_action in PASSED_ACTIONS))
        if outcome == PaymentOutcome.REJECTED.value:
            exclude("released_not_executed" if lab is not None else "rejected_unconfirmed")
            continue
        if outcome == PaymentOutcome.CANCELLED_BY_CUSTOMER.value:
            if lab is not None:
                exclude("released_not_executed")
            elif p.applied_action in WARNING_ACTIONS:
                if policy == CancelledAfterWarning.PROBABLE_FRAUD:
                    emit("cancelled_after_warning_probable", PaymentLabel.PROBABLE_FRAUD.value,
                         LabelSource.SERVING_EXPORT, t)
                else:
                    exclude("cancelled_after_warning")
            else:
                exclude("cancelled")
            continue
        if not executed:  # stopped by the service, nothing reported yet (or HELD)
            exclude("released_not_executed" if lab is not None else "stopped_pending")
            continue
        ripe = t + window
        if ripe > as_of:
            exclude("immature")
            continue
        if lab is not None:  # HONEST verdict, executed, matured with no complaint
            emit("released_matured", PaymentLabel.HONEST.value, lab.source, max(lab.known_at, ripe))
        else:
            emit("matured", PaymentLabel.HONEST.value, LabelSource.MATURATION, ripe)
    return Harvest(labels=out, rules=rules)


__all__ = ["CancelledAfterWarning", "EXCLUDED_RULES", "Harvest", "ServedPayment", "harvest_labels"]
