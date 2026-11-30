"""Short help on the decision layer: order, what works without models (everything except decisions),
typical scenarios."""

from __future__ import annotations

from typing import Any

from ti.settings._meta import UNIT_GLOSSARY

ORDER = [
    "Own-account transfer → own_account_action (usually ALLOW); the model is not called.",
    "Thresholds: the payment's segment and its 'risk score → action' ladder (fitted from budgets).",
    "Materiality cap: below the segment's materiality floor the decision is at most WARN, unless an exception "
    "applies (crypto/EMI, foreign payee, suspicious payee).",
    "Watchlist: payee on the list → the stricter of the decision and the watchlist action (milder for "
    "established payees).",
    "Holdout: for these payments only own-account and watchlist rules apply; the model decision is only logged.",
    "Customer answers can only raise the decision: an alarming answer → alarming_answer_action (usually HOLD).",
]

WITHOUT_MODELS = {
    "works": [
        "data uploads and labels (POST /v1/training/datasets, /v1/serving/datasets, /v1/serving/labels), payment outcomes",
        "training, approval and model release",
        "settings catalog, SHADOW service mode (LIVE only with models loaded), retraining policy",
        "reads (decision log, watchlist, alerts, monitoring), audit",
    ],
    "needs_models": [
        "payment decisions and answers (POST /v1/serving/decisions, …/answers): without loaded models they return "
        "503 not_ready and nothing is logged",
        "budgets and thresholds: fraud model",
        "question flow by scam type: scam_type model",
        "mule thresholds and the mule_score exception: mule model",
    ],
    "note": "There are no decisions without models: until released models are loaded (no CHAMPION, the package "
            "failed to load, incompatible version) /readyz returns 503 and /healthz returns 200 with ready=false "
            "and a reason. Editing the config (PATCH/PUT) needs a release: thresholds are tied to model versions.",
}

SCENARIOS: list[dict[str, Any]] = [
    {"id": "fewer_pauses", "title": "I want fewer pauses",
     "steps": "Lower the pause budget (thresholds are refitted automatically), shorten the pause, or raise the "
              "materiality floor. Check with dry_run=true first.",
     "settings": ["segments[*].budgets.cooling_off_or_above", "segments[*].cooling_off_hours",
                  "segments[*].materiality_min_amount_eur"]},
    {"id": "fewer_questions", "title": "I want fewer customer questions",
     "steps": "Lower the segment's challenge budget.",
     "settings": ["segments[*].budgets.challenge_or_above"]},
    {"id": "stricter_new_payees", "title": "I want to be stricter with new payees",
     "steps": "There is no separate 'new payee' setting: payee novelty is a fraud model feature and already "
              "raises the score. To be stricter: raise the challenge budget (more questions at the same score), "
              "lower the materiality floor (new payees often get small test amounts), or lower the mule_score "
              "exception.",
     "settings": ["segments[*].budgets.challenge_or_above", "segments[*].materiality_min_amount_eur",
                  "materiality_exceptions.payee_mule_score_min"]},
    {"id": "analysts_overloaded", "title": "Analysts are overloaded",
     "steps": "Lower HOLD cases per day and mule alerts per day.",
     "settings": ["segments[*].budgets.hold_cases_per_day", "account_policy.alerts_per_day"]},
    {"id": "stricter_crypto", "title": "I want to be stricter on crypto and EMI",
     "steps": "Make sure these institution types are in the list of institutions without cap.",
     "settings": ["materiality_exceptions.institution_types"]},
    {"id": "better_labels", "title": "I need unbiased labels to evaluate the model",
     "steps": "Raise the holdout share (usually 0.01–0.05).",
     "settings": ["holdout_share"]},
    {"id": "try_safely", "title": "I want to try a change without risk",
     "steps": "PATCH with dry_run=true shows the diff and a simulation on history; SHADOW mode computes "
              "decisions without applying them.",
     "settings": ["service.mode", "mode"]},
    {"id": "undo", "title": "I want to undo a change",
     "steps": "GET /v1/settings/decision-config/versions lists the history; "
              "POST /v1/settings/decision-config/versions/{version}/activate restores a previous version.",
     "settings": []},
]

PATCH_FORMAT = {
    "route": "PATCH /v1/settings/decision-config[?dry_run=true]",
    "key": "admin",
    "body": {"comment": "why the change is made (required)",
             "changes": [{"path": "segments[retail_payment].materiality_min_amount_eur", "value": 1500}],
             "base_version": "optional: the dc-NNNN version the change is based on (otherwise 409)",
             "actor": "optional: who makes the change (or the X-Actor header)"},
    "description": (
        "A list of {path, value} changes using catalog paths; segments[*] means every segment. The value replaces "
        "the setting as a whole (lists and dicts too). All changes are validated together: an error returns 422 "
        "with {path, message, allowed}. The result is a new version dc-NNNN; old versions stay unchanged. Budget "
        "changes refit the segment thresholds; manual threshold edits are flagged. dry_run=true saves nothing and "
        "returns the diff and a simulation on history."),
}


def help_text() -> dict[str, Any]:
    return {
        "order": ORDER,
        "without_models": WITHOUT_MODELS,
        "scenarios": SCENARIOS,
        "units": UNIT_GLOSSARY,
        "patch": PATCH_FORMAT,
        "routes": {
            "catalog": "GET /v1/settings (read)",
            "section": "GET /v1/settings/{section} (read)",
            "edit": "PATCH /v1/settings/decision-config (admin)",
            "versions": "GET /v1/settings/decision-config/versions (read)",
            "activate": "POST /v1/settings/decision-config/versions/{version}/activate (admin)",
            "mode": "PUT /v1/settings/mode (admin)",
            "retrain_policy": "PUT /v1/settings/retraining-policy (admin)",
        },
    }
