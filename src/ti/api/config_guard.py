"""Контрольные случаи перед сменой настроек решений (PUT/PATCH ``/v1/settings/decision-config``,
``POST .../versions/{version}/activate``).

Новая конфигурация прогоняется на контрольных случаях всех версий датасета с действующими моделями
(CHAMPION) на истории движка (SERVING) — тем же :func:`ti.api.pipeline.run_control_cases`, что при обучении;
для сравнения — и действующая конфигурация.

Правило — **регрессия**: смена отклоняется (409 ``control_cases_failed``), если случай, который на
действующей конфигурации проходит, на новой не проходит. Случай, который не проходит и сейчас, смену не
блокирует (иначе правка, которая его чинит по частям, тоже требовала бы force), он показывается в
``still_failing``. Откат на версию, где случаи проходят, force не требует.

Провести смену вопреки регрессии — ``force: true`` и непустая ``reason``: в событии реестра и аудита
(``config`` / ``config_rollback``) detail ``FORCED control_cases: <случаи>; <reason>``.
Нет CHAMPION, нет контрольных случаев или ни один клиент случаев не найден в истории — проверка
пропускается (``status=skipped``) с предупреждением.
"""

from __future__ import annotations

import logging
from typing import Any

from ti import registry
from ti.api import pipeline
from ti.api.deps import ApiError
from ti.contracts import ControlCaseResult, DecisionConfig

log = logging.getLogger("ti.api.config_guard")

RULE = "regression: блокирует случай, который проходит на действующей конфигурации и не проходит на новой"
PROPOSED = "proposed"
"""Версия новой конфигурации в результатах, пока она не записана (PUT/PATCH)."""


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
    """Контрольные случаи на ``new`` (версия в результатах — ``label`` или ``new.version``) и на
    действующей конфигурации с моделями CHAMPION. Ничего не пишет (журнал решений тоже)."""
    rel = registry.active_release(pipeline._reg(s))
    active = pipeline.active_decision_config(s)
    out: dict[str, Any] = {"status": "skipped", "rule": RULE, "config_version": label or new.version,
                           "base_version": active.version if active is not None else None,
                           "models": rel.models.as_dict() if rel.models is not None else None,
                           "cases": [], "regressions": [], "still_failing": [], "warnings": []}
    if rel.models is None:
        out["warnings"].append("нет CHAMPION всех трёх моделей: контрольные случаи не проверялись")
        return out
    if not pipeline.control_case_sets(s):
        out["warnings"].append("контрольных случаев нет ни в одной версии датасета: проверка пропущена")
        return out
    cand = new.model_copy(update={"version": label}) if label else new
    skipped: list[str] = []
    after = pipeline.run_control_cases(None, rel.models, cand, s, skipped=skipped)  # type: ignore[arg-type]
    out["warnings"] += skipped
    if not after:
        out["warnings"].append("ни один контрольный случай не посчитан (клиентов нет в истории движка): "
                               "проверка пропущена")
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
        out["warnings"].append("не проходят и на действующей конфигурации (смену не блокируют): "
                               + ", ".join(out["still_failing"]))
    return out


def enforce(result: dict[str, Any], *, force: bool, reason: str) -> str:
    """Регрессия без ``force`` → ApiError 409 ``control_cases_failed`` с перечнем случаев.
    ``force`` без ``reason`` → 422. Возвращает detail для события реестра/аудита ("" — не принудительно)."""
    if force and not reason.strip():
        raise ApiError(422, "invalid_setting", "force требует reason: зачем менять вопреки контрольным случаям",
                       errors=[{"path": "reason", "message": "обязательное поле при force", "allowed": None}])
    bad = result["regressions"]
    if not bad:
        return ""
    if not force:
        failed = [c for c in result["cases"] if c["case_id"] in bad]
        lines = "; ".join(
            f"{c['case_id']}: {c['decision']} (было {c['decision_before']}), risk_score={c['risk_score']:.4f}, "
            f"порог {c['threshold'] if c['threshold'] is None else round(c['threshold'], 4)}, сегмент {c['segment']}"
            for c in failed)
        raise ApiError(409, "control_cases_failed",
                       f"после смены не проходят контрольные случаи, которые проходят сейчас: {lines}. "
                       "Провести вопреки им — force=true и reason (пишется в аудит)",
                       control_cases=result)
    result["status"] = "forced"
    detail = f"FORCED control_cases: {', '.join(bad)}; {reason.strip()}"
    log.warning("конфигурация решений меняется вопреки контрольным случаям: %s", detail)
    return detail


def relabel(result: dict[str, Any], version: str) -> dict[str, Any]:
    """После записи: ``proposed`` → выданная версия."""
    if result.get("config_version") == PROPOSED:
        result["config_version"] = version
        for c in result["cases"]:
            if c["decision_config_version"] == PROPOSED:
                c["decision_config_version"] = version
                c["detail"] = c["detail"].replace(f"настройки {PROPOSED}", f"настройки {version}")
    return result
