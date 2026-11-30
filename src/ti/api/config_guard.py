"""Control cases before a change of the decision settings (PUT/PATCH ``/v1/settings/decision-config``,
``POST .../versions/{version}/activate``).

The new configuration is run on the control cases of all dataset versions with the live models
(CHAMPION) on the engine history (SERVING), using the same :func:`ti.api.pipeline.run_control_cases` as
training; the live configuration is run too, for comparison.

The rule is **regression**: a change is rejected (409 ``control_cases_failed``) if a case that passes on
the live configuration fails on the new one. A case that already fails now does not block the change
(otherwise an edit that fixes it piece by piece would also need force); it is shown in
``still_failing``. Rolling back to a version where the cases pass needs no force.

To push a change through despite a regression: ``force: true`` and a non-empty ``reason``; the registry
and audit event (``config`` / ``config_rollback``) gets detail ``FORCED control_cases: <cases>; <reason>``.
No CHAMPION, no control cases, or none of the cases' clients found in the history: the check is
skipped (``status=skipped``) with a warning.
"""

from __future__ import annotations

import logging
from typing import Any

from ti import registry
from ti.api import pipeline
from ti.api.deps import ApiError
from ti.contracts import ControlCaseResult, DecisionConfig

log = logging.getLogger("ti.api.config_guard")

RULE = "regression: blocks a case that passes on the active configuration and fails on the new one"
PROPOSED = "proposed"
"""Version of the new configuration shown in the results while it is not yet written (PUT/PATCH)."""


def _case_view(r: ControlCaseResult, before: ControlCaseResult | None) -> dict[str, Any]:
    return {
        "case_id": r.case_id,
        "passed": r.passed,
        "passed_before": before.passed if before is not None else None,
        "decision": r.decision.value,
        "decision_before": before.decision.value if before is not None else None,
        "expect_at_least": r.expect_at_least.value if r.expect_at_least else None,
        "expect_at_most": r.expect_at_most.value if r.expect_at_most else None,
        "risk_score": r.risk_score,
        "threshold": r.threshold,
        "threshold_before": before.threshold if before is not None else None,
        "threshold_action": r.threshold_action.value if r.threshold_action else None,
        "segment": r.segment,
        "decision_config_version": r.decision_config_version,
        "detail": r.detail,
    }


def check(s: pipeline.Settings, new: DecisionConfig, *, label: str | None = None) -> dict[str, Any]:
    """Control cases on ``new`` (version in the results: ``label`` or ``new.version``) and on the
    live configuration with the CHAMPION models. Writes nothing (the decision journal included)."""
    rel = registry.active_release(pipeline._reg(s))
    active = pipeline.active_decision_config(s)
    out: dict[str, Any] = {"status": "skipped", "rule": RULE, "config_version": label or new.version,
                           "base_version": active.version if active is not None else None,
                           "models": rel.models.as_dict() if rel.models is not None else None,
                           "cases": [], "regressions": [], "still_failing": [], "warnings": []}
    if rel.models is None:
        out["warnings"].append("no CHAMPION for all three models: control cases not checked")
        return out
    if not pipeline.control_case_sets(s):
        out["warnings"].append("no control cases in any dataset version: check skipped")
        return out
    cand = new.model_copy(update={"version": label}) if label else new
    skipped: list[str] = []
    after = pipeline.run_control_cases(None, rel.models, cand, s, skipped=skipped)  # type: ignore[arg-type]
    out["warnings"] += skipped
    if not after:
        out["warnings"].append("no control case evaluated (customers not in engine history): "
                               "check skipped")
        return out
    before: dict[str, ControlCaseResult] = {}
    if active is not None and active.version != cand.version:
        before = {r.case_id: r for r in pipeline.run_control_cases(None, rel.models, active, s)}  # type: ignore[arg-type]
    elif active is not None:
        before = {r.case_id: r for r in after}
    out["cases"] = [_case_view(r, before.get(r.case_id)) for r in after]
    out["regressions"] = [r.case_id for r in after if not r.passed and r.case_id in before
                          and before[r.case_id].passed]
    out["still_failing"] = [r.case_id for r in after if not r.passed and r.case_id not in out["regressions"]]
    out["status"] = "failed" if out["regressions"] else "passed"
    if out["still_failing"]:
        out["warnings"].append("also failing on the active configuration (do not block the change): "
                               + ", ".join(out["still_failing"]))
    return out


def enforce(result: dict[str, Any], *, force: bool, reason: str) -> str:
    """Regression without ``force`` → ApiError 409 ``control_cases_failed`` listing the cases.
    ``force`` without ``reason`` → 422. Returns the detail for the registry/audit event ("" = not forced)."""
    if force and not reason.strip():
        raise ApiError(422, "invalid_setting", "force requires reason: why change despite the control cases",
                       errors=[{"path": "reason", "message": "required with force", "allowed": None}])
    bad = result["regressions"]
    if not bad:
        return ""
    if not force:
        failed = [c for c in result["cases"] if c["case_id"] in bad]
        lines = "; ".join(
            f"{c['case_id']}: {c['decision']} (was {c['decision_before']}), risk_score={c['risk_score']:.4f}, "
            f"threshold {c['threshold'] if c['threshold'] is None else round(c['threshold'], 4)}, segment {c['segment']}"
            for c in failed)
        raise ApiError(409, "control_cases_failed",
                       f"after the change these control cases fail that pass now: {lines}. "
                       "To proceed despite them: force=true and reason (written to audit)",
                       control_cases=result)
    result["status"] = "forced"
    detail = f"FORCED control_cases: {', '.join(bad)}; {reason.strip()}"
    log.warning("decision configuration changed despite control cases: %s", detail)
    return detail


def relabel(result: dict[str, Any], version: str) -> dict[str, Any]:
    """After writing: ``proposed`` → the assigned version."""
    if result.get("config_version") == PROPOSED:
        result["config_version"] = version
        for c in result["cases"]:
            if c["decision_config_version"] == PROPOSED:
                c["decision_config_version"] = version
                c["detail"] = c["detail"].replace(f"settings {PROPOSED}", f"settings {version}")
    return result
