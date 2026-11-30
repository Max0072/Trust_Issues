"""What the catalog knows about settings beyond the contract: section, units, edit limits,
link to models, how to change and when it takes effect. Decision-configuration setting texts live
only in the field ``description`` of the contract (ti.contracts.artifacts); here — texts of
sections and of settings outside DecisionConfig."""

from __future__ import annotations

from typing import Any

PATCH_ROUTE = {"method": "PATCH", "route": "/v1/settings/decision-config", "key": "admin"}
MODE_ROUTE = {"method": "PUT", "route": "/v1/settings/mode", "key": "admin"}
RETRAIN_ROUTE = {"method": "PUT", "route": "/v1/settings/retraining-policy", "key": "admin"}


MODE_SECTION = "service-mode"
"""Catalog section "service mode" (GET /v1/settings/service-mode; the mode itself is changed via
PUT /v1/settings/mode).
Not ``mode``: GET /v1/settings/mode is the mode route, and the catalog section does not coincide
with it."""

SECTIONS: list[dict[str, Any]] = [
    {"id": MODE_SECTION, "title": "Service mode",
     "summary": "Testing (SHADOW) or live (LIVE): whether the bank applies decisions."},
    {"id": "budgets", "title": "Friction budgets",
     "summary": "How many payments not reported as fraud in each segment may be interrupted: accepted friction "
                "plus the expected unreported fraud share. Thresholds are fitted from these budgets."},
    {"id": "segments", "title": "Segments and thresholds",
     "summary": "Payment groups and the 'risk score → action' ladder of each."},
    {"id": "materiality", "title": "Materiality and exceptions",
     "summary": "Small payments are capped at WARN unless an exception applies; own-account transfers."},
    {"id": "watchlist", "title": "Watchlist",
     "summary": "Payments to payees on the list of confirmed mules and external lists."},
    {"id": "challenge", "title": "Customer questions",
     "summary": "Question flows, alarming answers, answer deadline. Answers can only raise the decision."},
    {"id": "pause", "title": "Pause",
     "summary": "How long a paused payment waits and when to notify the trusted contact."},
    {"id": "accounts", "title": "Mule accounts (model 3)",
     "summary": "Account alert thresholds and analyst capacity."},
    {"id": "holdout", "title": "Holdout",
     "summary": "Share of payments without model intervention, for unbiased labels."},
    {"id": "retrain", "title": "Retraining policy",
     "summary": "When the service starts training by itself; a new model still waits for human approval."},
    {"id": "service", "title": "Internal (read-only)",
     "summary": "Version, models, fit report: set by the service, not by editing."},
]
SECTION_IDS = [s["id"] for s in SECTIONS]

FIELD_SECTION: dict[str, str] = {
    "DecisionConfig.mode": MODE_SECTION,
    "Budgets.challenge_or_above": "budgets",
    "Budgets.cooling_off_or_above": "budgets",
    "Budgets.hold_cases_per_day": "budgets",
    "Budgets.expected_unreported_fraud_share": "budgets",
    "Budgets.expected_unreported_fraud_source": "budgets",
    "ThresholdFitPolicy.min_challenge_score": "budgets",
    "ThresholdFitPolicy.min_cooling_off_score": "budgets",
    "ThresholdFitPolicy.min_hold_score": "budgets",
    "ThresholdFitPolicy.min_segment_payments": "budgets",
    "ThresholdFitPolicy.min_segment_fraud": "budgets",
    "SegmentPolicy.name": "segments",
    "SegmentMatch.customer_types": "segments",
    "SegmentMatch.protection_modes": "segments",
    "SegmentPolicy.thresholds": "segments",
    "SegmentPolicy.materiality_min_amount_eur": "materiality",
    "MaterialityExceptions.institution_types": "materiality",
    "MaterialityExceptions.foreign_payee": "materiality",
    "MaterialityExceptions.payee_mule_score_min": "materiality",
    "DecisionConfig.own_account_action": "materiality",
    "WatchlistRule.action": "watchlist",
    "WatchlistRule.established_payee_action": "watchlist",
    "ChallengePolicy.answers_can_lower": "challenge",
    "ChallengePolicy.expires_after_minutes": "challenge",
    "ChallengePolicy.alarming_answer_action": "challenge",
    "ChallengePolicy.flows": "challenge",
    "ChallengePolicy.scam_type_flows": "challenge",
    "ChallengePolicy.default_flow": "challenge",
    "SegmentPolicy.cooling_off_hours": "pause",
    "SegmentPolicy.notify_trusted_contact_from": "pause",
    "AccountPolicy.thresholds": "accounts",
    "AccountPolicy.alerts_per_day": "accounts",
    "AccountPolicy.dismissed_suppress_days": "accounts",
    "DecisionConfig.holdout_share": "holdout",
    "DecisionConfig.schema_version": "service",
    "DecisionConfig.version": "service",
    "DecisionConfig.created_at": "service",
    "DecisionConfig.status": "service",
    "DecisionConfig.models": "service",
    "DecisionConfig.based_on": "service",
    "DecisionConfig.fit_report": "service",
}

GROUP_SECTION: dict[str, str] = {
    "DecisionConfig.segments": "segments",
    "SegmentPolicy.match": "segments",
    "SegmentPolicy.budgets": "budgets",
    "DecisionConfig.threshold_fit": "budgets",
    "DecisionConfig.materiality_exceptions": "materiality",
    "DecisionConfig.watchlist": "watchlist",
    "DecisionConfig.challenge": "challenge",
    "DecisionConfig.account_policy": "accounts",
}
"""Container fields: their description is the description of a settings group in the section."""

READ_ONLY = {
    "SegmentPolicy.name", "ChallengePolicy.answers_can_lower",
    "DecisionConfig.schema_version", "DecisionConfig.version", "DecisionConfig.created_at",
    "DecisionConfig.status", "DecisionConfig.models", "DecisionConfig.based_on", "DecisionConfig.fit_report",
}
VOLATILE = {
    "DecisionConfig.schema_version", "DecisionConfig.version", "DecisionConfig.created_at",
    "DecisionConfig.status", "DecisionConfig.based_on", "DecisionConfig.fit_report",
}
"""Excluded from version diffs: the service sets them on every new version."""

UNITS: dict[str, str] = {
    "Budgets.challenge_or_above": "share",
    "Budgets.cooling_off_or_above": "share",
    "Budgets.hold_cases_per_day": "cases_per_day",
    "Budgets.expected_unreported_fraud_share": "share",
    "ThresholdFitPolicy.min_challenge_score": "score",
    "ThresholdFitPolicy.min_cooling_off_score": "score",
    "ThresholdFitPolicy.min_hold_score": "score",
    "Threshold.min": "score",
    "AccountThreshold.min": "score",
    "SegmentPolicy.thresholds": "score",
    "AccountPolicy.thresholds": "score",
    "SegmentPolicy.materiality_min_amount_eur": "EUR",
    "MaterialityExceptions.payee_mule_score_min": "score",
    "SegmentPolicy.cooling_off_hours": "hours",
    "ChallengePolicy.expires_after_minutes": "minutes",
    "AccountPolicy.alerts_per_day": "alerts_per_day",
    "AccountPolicy.dismissed_suppress_days": "days",
    "DecisionConfig.holdout_share": "share",
}

UNIT_GLOSSARY: dict[str, str] = {
    "share": "fraction 0 to 1: 0.02 = 2 %",
    "score": "model score 0 to 1 (probability)",
    "EUR": "euros",
    "hours": "hours",
    "minutes": "minutes",
    "days": "days",
    "cases_per_day": "cases per day",
    "alerts_per_day": "alerts per day",
    "decisions": "decisions",
    "labels": "labels",
    "psi": "population stability index (PSI); about 0.1 is a small shift, 0.25 and above a large one",
}

LIMITS: dict[str, dict[str, float]] = {
    "Budgets.hold_cases_per_day": {"max": 100_000},
    "SegmentPolicy.materiality_min_amount_eur": {"min": 0, "max": 10_000_000},
    "SegmentPolicy.cooling_off_hours": {"min": 1, "max": 720},
    "MaterialityExceptions.payee_mule_score_min": {"min": 0, "max": 1},
    "ChallengePolicy.expires_after_minutes": {"min": 1, "max": 1440},
    "AccountPolicy.alerts_per_day": {"min": 0, "max": 100_000},
    "AccountPolicy.dismissed_suppress_days": {"min": 0, "max": 365},
}
"""API edit limits beyond the contract (safe values)."""

MODEL_DEPENDENCY: dict[str, str] = {
    "Budgets.challenge_or_above": "fraud",
    "Budgets.cooling_off_or_above": "fraud",
    "Budgets.hold_cases_per_day": "fraud",
    "Budgets.expected_unreported_fraud_share": "fraud",
    "SegmentPolicy.thresholds": "fraud",
    "ThresholdFitPolicy.min_challenge_score": "fraud",
    "ThresholdFitPolicy.min_cooling_off_score": "fraud",
    "ThresholdFitPolicy.min_hold_score": "fraud",
    "Threshold.min": "fraud",
    "Threshold.action": "fraud",
    "ChallengePolicy.scam_type_flows": "scam_type",
    "MaterialityExceptions.payee_mule_score_min": "mule",
    "AccountPolicy.thresholds": "mule",
    "AccountThreshold.min": "mule",
    "AccountThreshold.action": "mule",
    "AccountPolicy.alerts_per_day": "mule",
    "AccountPolicy.dismissed_suppress_days": "mule",
    "DecisionConfig.models": "fraud+scam_type+mule",
    "DecisionConfig.fit_report": "fraud",
}

_NOW = "Immediately: a new config version is created, the engine reloads, next payments use it."
APPLIES: dict[str, str] = {
    "Budgets": "Immediately: segment thresholds are refitted from budgets on the fraud model history "
               "(as `ti thresholds fit`), and a new version is created.",
    "Budgets.expected_unreported_fraud_source": "Immediately: a new config version; a note only, thresholds unchanged.",
    "SegmentPolicy.thresholds": "Immediately; the version is flagged as manual. The next model release refits "
                                "thresholds from budgets again.",
    "SegmentPolicy.cooling_off_hours": "Immediately for new decisions; payments already paused keep their deadline "
                                       "in guard.",
    "ChallengePolicy.expires_after_minutes": "Immediately for new questions; open ones keep their deadline.",
    "ThresholdFitPolicy": "At the next threshold fit (model release or budget change); current thresholds stay "
                          "as they are.",
    "AccountPolicy": "At the next account rescoring (day change or reload).",
}
DEFAULT_APPLIES = _NOW
READ_ONLY_APPLIES = "Read-only: set by the service (model release, new version)."


# --- settings outside DecisionConfig -----------------------------------------------------

SERVICE_MODE = {
    "title": "Service mode",
    "description": (
        "SHADOW (testing): decisions are computed and logged, the bank applies ALLOW. LIVE: the bank applies "
        "the decision. A new install starts in SHADOW; LIVE needs released models loaded (without them no "
        "decisions are made at all: 503 not_ready)."),
    "applies": "Immediately, for next payments.",
}

RETRAIN_TEXTS: dict[str, dict[str, str]] = {
    "enabled": {"title": "Auto training", "description": (
        "On: the service starts training when a condition fires. Off: the check is only recorded. A new model "
        "always waits for human approval.")},
    "min_new_labels": {"title": "New labels to trigger", "description": (
        "Number of new labels since the last training that triggers training (1 or more). Lower means more "
        "frequent training; higher means less frequent.")},
    "max_feature_psi": {"title": "Feature drift tolerance", "description": (
        "Training is triggered if the PSI of any feature exceeds this value (above 0). Lower is more sensitive "
        "to changes in the data; higher tolerates more drift.")},
    "max_score_psi": {"title": "Score drift tolerance", "description": (
        "Training is triggered if the PSI of fraud model scores between the recent and the previous window "
        "exceeds this value (above 0). Lower is more sensitive; higher tolerates more drift.")},
    "min_drift_decisions": {"title": "Min decisions for drift", "description": (
        "Minimum decisions in the window (1 or more) for drift to be assessed; with fewer, drift is not "
        "checked. Higher avoids false alarms on little data.")},
    "check_interval_minutes": {"title": "Check interval", "description": (
        "Minutes (1 or more): the check runs at most once per interval, on GET /v1/monitoring; "
        "POST /v1/monitoring/check forces it.")},
    "window_days": {"title": "Drift window", "description": (
        "Days (1–365) of recent decisions used for the drift checks. Longer is more stable; shorter reacts "
        "faster.")},
    "cancelled_after_warning": {"title": "Cancelled after a warning", "description": (
        "How the serving export labels a payment the customer cancelled after a warning or pause, with no "
        "confirmed fraud: EXCLUDE (default) leaves it out of training; PROBABLE_FRAUD exports it as probable "
        "fraud, which model 1 uses only with include_probable_fraud. A cancellation is evidence, not proof.")},
}
RETRAIN_UNITS = {
    "min_new_labels": "labels", "max_feature_psi": "psi", "max_score_psi": "psi",
    "min_drift_decisions": "decisions", "check_interval_minutes": "minutes", "window_days": "days",
}
RETRAIN_APPLIES = "At the next monitoring check (cancelled_after_warning: at the next serving export)."
RETRAIN_COMING = "Will appear with the retraining policy route (ti.monitoring)."
