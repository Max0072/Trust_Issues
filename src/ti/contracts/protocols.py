"""Interfaces through which the assembly layer connects modules: the decision path and progress
callbacks for long operations (training, dataset commit).

Implementations live in the modules (models.CatBoostModelRunner, features.InMemoryOnlineStore),
while decision, mule, cli and api know only these protocols.
"""

from __future__ import annotations

from datetime import datetime
from typing import Mapping, Protocol, Sequence, runtime_checkable

import pandas as pd

from ti.contracts.artifacts import LabelRow
from ti.contracts.decision_api import Decision, FeatureVector, OnlineSnapshot, PaymentRequest, Prediction
from ti.contracts.enums import ModelName, ModelTask
from ti.contracts.service import CommitProgress


@runtime_checkable
class ModelRunner(Protocol):
    """A loaded model package. A pure function of the feature vector: no network and no database."""

    name: ModelName
    version: str
    task: ModelTask
    feature_set_version: str
    features: list[str]
    classes: list[str]

    def predict(self, x: FeatureVector) -> Prediction:
        """The model probability (raw CatBoost output) and the top three reasons (TreeSHAP → reason codes)."""
        ...

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Batch scoring without reasons. The index is preserved.

        BINARY: a single ``probability`` column. MULTICLASS: ``proba_<class>`` per class and ``top_class``.
        """
        ...


@runtime_checkable
class OnlineStore(Protocol):
    """Online features for /v1/serving/decisions. In v1 they live in process memory; later Redis behind the same interface."""

    feature_set_version: str

    def snapshot(self, request: PaymentRequest) -> OnlineSnapshot:
        """Features and payment facts as of request.requested_at (only known_at <= requested_at)."""
        ...

    def record_decision(self, request: PaymentRequest, decision: Decision) -> None:
        """Update the state after a decision (the payment order enters the payee/customer history)."""
        ...

    def confirm_execution(
        self, payment_id: str, executed_at: datetime | None = None, request: PaymentRequest | None = None
    ) -> bool:
        """A stopped payment was executed: it enters the history with known_at = executed_at.
        ``request`` is the request from the log, if the pending entry did not survive a restart. False: already in the history."""
        ...

    def cancel_payment(self, payment_id: str) -> bool:
        """The payment was not executed: drop the pending entry or remove it from the history. False: it was neither pending nor in the history."""
        ...

    def load_mule_scores(self, scores: Mapping[str, float], as_of: datetime | None = None) -> None:
        """account_id → mule_score (output of mule.score_accounts) as of the account snapshot ``as_of``.

        Source of payee/sender_mule_score: the maximum of the account's scores with as_of in (t − 24 h, t].
        """
        ...

    def add_labels(self, labels: Sequence[LabelRow]) -> None:
        """New labels: watchlist (MULE), reported_fraud, etc. Only those with known_at <= the current request time."""
        ...


# ---------------------------------------------------------------------------
# Progress of long operations: the module reports, the assembly layer writes to storage
# ---------------------------------------------------------------------------


@runtime_checkable
class FitProgressCallback(Protocol):
    """CatBoost iterations (ti.training). Called from the training thread after every iteration, so it
    must be cheap (writes to storage are rate-limited on the assembly layer side).
    An exception inside the call does not interrupt training."""

    def __call__(self, phase: str, iteration: int, iterations: int) -> None:
        """``phase``: fit | oof k/n | without:<feature>; ``iteration`` starts at 1, ``iterations`` is the upper bound."""
        ...


@runtime_checkable
class CommitProgressCallback(Protocol):
    """Upload validation progress (ti.datasets). An exception inside the call does not interrupt the commit."""

    def __call__(self, progress: CommitProgress) -> None: ...
