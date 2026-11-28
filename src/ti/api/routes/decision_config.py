"""Конфигурация решений: активная, новая версия, симуляция, частичная правка, история и откат.

- ``GET /v1/settings/decision-config`` (чтение) — активная конфигурация.
- ``PUT /v1/settings/decision-config[?base_version=dc-NNNN]`` (администратор) — новая версия целиком: те же
  проверки, что у PATCH (контракт, пределы каталога, согласованность — 422 со списком ошибок), та же
  блокировка и сверка ``base_version`` (не активна → 409).
- ``POST /v1/settings/decision-config/simulate`` (администратор) — симуляция на истории модели fraud.
- ``PATCH /v1/settings/decision-config[?dry_run=true]`` (администратор) — правка списком ``{path, value}`` по путям
  каталога ``GET /v1/settings``; тело ``{"comment", "changes", "base_version"?, "actor"?}``. Каждое изменение
  проверяется контрактом и пределами каталога (ошибка → 422 со списком ``{path, message, allowed}``).
  Результат — новая версия dc-NNNN (прежние не меняются), движок перезагружается. Изменённые бюджеты →
  пороги этих сегментов пересчитываются тем же ``decision.fit_thresholds``, что ``ti thresholds fit``;
  прямая правка порогов разрешена и помечается в версии как ручная. ``dry_run=true`` — ничего не пишет,
  возвращает разницу «было → стало» и симуляцию (число платежей по действиям до и после).
- ``GET /v1/settings/decision-config/versions`` (чтение) — история: кто, когда, комментарий, разница с основой.
- ``POST /v1/settings/decision-config/versions/{version}/activate[?dry_run=true]`` (администратор) — сделать прежнюю
  версию активной.

Перед любой сменой активной версии (PUT, PATCH, activate) — контрольные случаи на новой конфигурации с
CHAMPION (:mod:`ti.api.config_guard`): случай, который проходит сейчас и перестаёт проходить, → 409
``control_cases_failed`` со списком; провести вопреки — ``force: true`` + ``reason`` (в аудит). Результат —
поле ``control_cases`` ответа (и при ``dry_run``).

Кто/зачем/ручная ли правка — в состоянии сервиса (ключи :data:`HISTORY_KEY`, :data:`ACTIVATIONS_KEY`):
у DecisionConfig таких полей нет, а версия конфигурации неизменяема.
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Header, Query
from pydantic import BaseModel, ConfigDict, Field

from ti import decision, registry, settings
from ti.api import config_guard, pipeline
from ti.api.deps import AdminSvc, ApiError, ReadSvc, actor, check_id
from ti.api.pipeline import dump
from ti.api.service import Service
from ti.contracts import DecisionConfig, ModelVersions, check_config_models, paths, read_model_manifest

log = logging.getLogger("ti.api.decision_config")
router = APIRouter(tags=["decision-config"])

HISTORY_KEY = "decision_config.history"
"""Состояние сервиса: версия → {source, actor, key, at, comment, manual_thresholds, refit_segments, requested}."""
ACTIVATIONS_KEY = "decision_config.activations"
"""Состояние сервиса: список активаций (новые первыми): {version, previous, at, actor, comment}."""
ACTIVATIONS_KEEP = 200
DC_VERSION = re.compile(r"^dc-\d{4,}$")
_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _remember(svc: Service, version: str, **meta: Any) -> None:
    hist = dict(svc.storage.state.get(HISTORY_KEY) or {})
    hist[version] = {"version": version, "key": "admin", "at": _now().isoformat(), **meta}
    svc.storage.state.set(HISTORY_KEY, hist)


@router.get("/v1/settings/decision-config")
def get_config(svc: ReadSvc) -> dict[str, Any]:
    cfg = pipeline.active_decision_config(svc.settings)
    if cfg is None:
        raise ApiError(404, "not_found", "активной конфигурации решений нет (нет выпущенной модели)")
    return dump(cfg)


def _version_conflict(base: str | None, active: str | None) -> ApiError:
    return ApiError(409, "version_conflict", f"правка считалась от {base}, активна {active}", active_version=active)


@router.put("/v1/settings/decision-config")
def put_config(cfg: DecisionConfig, svc: AdminSvc,
               base_version: Annotated[str | None, Query(description="Версия, от которой считалась правка; "
                                                                     "не активна → 409.")] = None,
               dry_run: Annotated[bool, Query(description="Только контрольные случаи, ничего не пишет.")] = False,
               force: Annotated[bool, Query(description="Вопреки контрольным случаям (нужна reason).")] = False,
               reason: Annotated[str, Query(max_length=2000)] = "",
               x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    who = actor(x_actor)
    with _lock:
        before = pipeline.active_decision_config(svc.settings)
        active_v = before.version if before is not None else None
        if base_version is not None and base_version != active_v:
            raise _version_conflict(base_version, active_v)
        try:
            settings.check_config(cfg, before)
        except settings.SettingsError as exc:
            raise ApiError(422, "invalid_setting", str(exc), errors=exc.errors) from None
        rel = registry.active_release(svc.storage.registry)
        if rel.models is not None:
            check_config_models(cfg, rel.models)
        guard = config_guard.check(svc.settings, cfg, label=config_guard.PROPOSED)
        if dry_run:
            return {"dry_run": True, "base_version": active_v, "control_cases": guard, "config": dump(cfg)}
        forced = config_guard.enforce(guard, force=force, reason=reason)
        try:
            new = pipeline.run_put_decision_config(cfg, svc.settings, actor=who, base_version=active_v,
                                                   audit_detail=forced)
        except pipeline.ConfigVersionConflict as exc:  # другой процесс сменил активную версию
            raise _version_conflict(exc.expected, exc.active) from None
        manual = any(c["path"].endswith(".thresholds") for c in settings.diff(before, new))
        _remember(svc, new.version, source="put", actor=who, based_on=new.based_on, comment="",
                  manual_thresholds=manual, refit_segments=[], forced=forced or None)
    svc.reload(f"decision-config {new.version}")
    return {"config": dump(new), "control_cases": config_guard.relabel(guard, new.version),
            "engine": svc.status_view()}


@router.post("/v1/settings/decision-config/simulate")
def simulate(svc: AdminSvc, cfg: DecisionConfig | None = None) -> dict[str, Any]:
    return dump(pipeline.run_simulate(cfg, svc.settings))


# ---------------------------------------------------------------------------
# PATCH: частичная правка
# ---------------------------------------------------------------------------


class PatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment: str = Field("", max_length=2000, description="Зачем меняем; обязательно, кроме dry_run.")
    changes: list[settings.Change] = Field(min_length=1, max_length=200)
    base_version: str | None = Field(None, description="Версия, от которой считалась правка; не активна → 409.")
    actor: str | None = None
    force: bool = Field(False, description="Провести вопреки контрольным случаям (409 control_cases_failed); "
                                           "нужна reason, пишется в аудит.")
    reason: str = Field("", max_length=2000, description="Зачем вопреки контрольным случаям; обязательно при force.")


def fraud_history(svc: Service, models: ModelVersions) -> tuple[Path, pd.DataFrame]:
    """Таблица признаков обучения модели fraud и её оценки — история для подбора и симуляции."""
    root = svc.settings.data_root
    pkg = paths.model_package_dir(models.fraud, root)
    table_dir = paths.feature_table_dir(read_model_manifest(pkg).feature_table_id, root)
    return table_dir, pipeline.models_score(pipeline.models_load(pkg), table_dir)


def _sim_view(sims: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    total: dict[str, int] = {}
    for s in sims:
        counts = {a.value: n for a, n in s.action_counts.items()}
        for a, n in counts.items():
            total[a] = total.get(a, 0) + n
        out[s.segment] = {
            "payments": s.payments, "honest_payments": s.honest_payments, "fraud_payments": s.fraud_payments,
            "action_counts": counts,
            "challenge_or_above_share": s.challenge_or_above_share,
            "cooling_off_or_above_share": s.cooling_off_or_above_share,
            "hold_per_day": s.hold_per_day, "saved_eur": s.saved_eur,
            "budget": s.budget.model_dump(mode="json") if s.budget is not None else None,
        }
    return {"segments": out, "total": total}


def simulation(history: tuple[Path, pd.DataFrame], before: DecisionConfig, after: DecisionConfig) -> dict[str, Any]:
    """Сколько платежей истории получит каждое действие до и после правки."""
    b = _sim_view(decision.simulate_detailed(*history, before))
    a = _sim_view(decision.simulate_detailed(*history, after))

    def delta(x: dict[str, int], y: dict[str, int]) -> dict[str, int]:
        return {k: y.get(k, 0) - x.get(k, 0) for k in sorted(set(x) | set(y))}

    return {
        "before": b, "after": a,
        "delta": {
            "segments": {seg: delta(b["segments"].get(seg, {}).get("action_counts", {}), v["action_counts"])
                         for seg, v in a["segments"].items()},
            "total": delta(b["total"], a["total"]),
        },
    }


@router.patch("/v1/settings/decision-config")
def patch_config(body: PatchBody, svc: AdminSvc, dry_run: Annotated[bool, Query()] = False,
                 x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    if not dry_run and not body.comment.strip():
        raise ApiError(422, "invalid_setting", "нужен comment: зачем меняем",
                       errors=[{"path": "comment", "message": "обязательное поле", "allowed": None}])
    who = actor(body.actor or x_actor)
    with _lock:
        rel = registry.active_release(svc.storage.registry)
        active = pipeline.active_decision_config(svc.settings)
        if active is None or rel.models is None:
            raise ApiError(409, "no_active_config",
                           "нет активной конфигурации решений (нет выпуска моделей): править нечего; "
                           "каталог умолчаний — GET /v1/settings")
        if body.base_version is not None and body.base_version != active.version:
            raise _version_conflict(body.base_version, active.version)
        try:
            res = settings.apply_changes(active, body.changes)
        except settings.SettingsError as exc:
            raise ApiError(422, "invalid_setting", str(exc), errors=exc.errors) from None
        new = res.config
        history = None
        history_error = None
        try:
            history = fraud_history(svc, rel.models)
        except Exception as exc:  # noqa: BLE001 - без истории правка возможна, но без пересчёта и симуляции
            history_error = f"{type(exc).__name__}: {exc}"
        if res.budget_segments:
            if history is None:
                raise ApiError(409, "no_history",
                               f"бюджеты изменены, но пересчитать пороги не на чем: {history_error}")
            fitted = decision.fit_thresholds(*history, new, models=new.models, version=new.version)
            new = settings.with_thresholds(new, fitted, res.budget_segments)
        if history is not None:
            new = new.model_copy(update={"fit_report": decision.simulate(*history, new)})
        out: dict[str, Any] = {
            "dry_run": dry_run,
            "base_version": active.version,
            "changes": settings.diff(active, new),
            "refit_segments": res.budget_segments,
            "manual_thresholds": res.manual_thresholds,
            "warnings": list(new.fit_report.warnings) if new.fit_report is not None and history is not None else [],
        }
        if history_error:
            out["history_error"] = history_error
        guard = config_guard.check(svc.settings, new, label=config_guard.PROPOSED)
        out["control_cases"] = guard
        if dry_run:
            out["simulation"] = simulation(history, active, new) if history is not None else None
            out["config"] = dump(new)
            return out
        forced = config_guard.enforce(guard, force=body.force, reason=body.reason)
        try:  # условная запись: на нескольких процессах активная версия могла смениться
            saved = pipeline.run_put_decision_config(new, svc.settings, actor=who, base_version=active.version,
                                                     audit_detail=forced)
        except pipeline.ConfigVersionConflict as exc:
            raise _version_conflict(exc.expected, exc.active) from None
        _remember(svc, saved.version, source="patch", actor=who, based_on=active.version, comment=body.comment,
                  manual_thresholds=res.manual_thresholds, refit_segments=res.budget_segments,
                  requested=[c.model_dump(mode="json") for c in body.changes], forced=forced or None)
        config_guard.relabel(guard, saved.version)
    log.info("конфигурация решений %s → %s (%s): %s", active.version, saved.version, who, body.comment)
    svc.reload(f"decision-config patch {saved.version}")
    return {**out, "version": saved.version, "config": dump(saved), "engine": svc.status_view()}


# ---------------------------------------------------------------------------
# История и откат
# ---------------------------------------------------------------------------


@router.get("/v1/settings/decision-config/versions")
def list_versions(svc: ReadSvc, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> dict[str, Any]:
    """Версии, новые первыми: кто (ключ), когда, комментарий, разница с версией-основой."""
    store = svc.storage.decision_configs
    meta = svc.storage.state.get(HISTORY_KEY) or {}
    active = registry.active_release(svc.storage.registry).decision_config_version
    known = store.versions()
    items = []
    for v in list(reversed(known))[:limit]:
        cfg = store.get(v)
        m = meta.get(v) or {}
        base_v = m.get("based_on") or cfg.based_on
        base = store.get(base_v) if base_v in known and base_v != v else None
        items.append({
            "version": v,
            "created_at": cfg.created_at.isoformat(),
            "active": v == active,
            "based_on": base_v,
            "models": cfg.models.as_dict(),
            "source": m.get("source") or ("fit" if cfg.fit_report is not None else None),
            "actor": m.get("actor"),
            "key": m.get("key"),
            "comment": m.get("comment"),
            "manual_thresholds": m.get("manual_thresholds", False),
            "refit_segments": m.get("refit_segments", []),
            "changes": settings.diff(base, cfg),
        })
    return {"active": active, "total": len(known), "items": items,
            "activations": list(svc.storage.state.get(ACTIVATIONS_KEY) or [])[:limit]}


class ActivateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment: str = Field(min_length=1, max_length=2000, description="Зачем возвращаем эту версию.")
    actor: str | None = None
    force: bool = Field(False, description="Вопреки контрольным случаям (409 control_cases_failed); нужна reason.")
    reason: str = Field("", max_length=2000, description="Зачем вопреки контрольным случаям; обязательно при force.")


@router.post("/v1/settings/decision-config/versions/{version}/activate")
def activate_version(version: str, body: ActivateBody, svc: AdminSvc,
                     dry_run: Annotated[bool, Query(description="Только контрольные случаи, ничего не пишет.")] = False,
                     x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    """Сделать версию активной (откат). Версия должна быть рассчитана на текущие CHAMPION (иначе 409).
    Перед сменой — контрольные случаи (ti.api.config_guard): регрессия → 409 без ``force``."""
    check_id(version, DC_VERSION, "version")
    who = actor(body.actor or x_actor)
    with _lock:
        cfg = svc.storage.decision_configs.get(version)
        rel = registry.active_release(svc.storage.registry)
        if rel.models is None:
            raise registry.RegistryError("нет CHAMPION: конфигурацию не к чему привязать")
        check_config_models(cfg, rel.models)
        previous = rel.decision_config_version
        guard, forced = None, ""
        if previous != version:
            guard = config_guard.check(svc.settings, cfg)
            if dry_run:
                return {"dry_run": True, "active": previous, "version": version, "control_cases": guard,
                        "config": dump(cfg)}
            forced = config_guard.enforce(guard, force=body.force, reason=body.reason)
            registry.set_active_decision_config(svc.storage.registry, version, actor=who, detail=forced)
        elif dry_run:
            return {"dry_run": True, "active": previous, "version": version, "control_cases": None,
                    "config": dump(cfg)}
        acts = list(svc.storage.state.get(ACTIVATIONS_KEY) or [])
        acts.insert(0, {"version": version, "previous": previous, "at": _now().isoformat(), "actor": who,
                        "key": "admin", "comment": body.comment, "forced": forced or None})
        svc.storage.state.set(ACTIVATIONS_KEY, acts[:ACTIVATIONS_KEEP])
    log.info("конфигурация решений: активна %s (была %s), %s: %s", version, previous, who, body.comment)
    svc.reload(f"decision-config activate {version}")
    return {"active": version, "previous": previous, "changed": previous != version, "config": dump(cfg),
            "control_cases": guard, "engine": svc.status_view()}
