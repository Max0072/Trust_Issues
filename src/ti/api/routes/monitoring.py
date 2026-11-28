"""Мониторинг: сводка, дрейф и политика автозапуска обучения.

- ``GET /v1/monitoring`` (чтение) — прежняя сводка ``MonitoringSummary`` плюс поля ``drift``
  (отчёт последней проверки) и ``retrain`` (политика, последняя проверка, последний автозапуск).
  Проверка политики выполняется здесь же, не чаще ``check_interval_minutes``.
- ``POST /v1/monitoring/check`` (администратор) — проверка сейчас, без учёта интервала.
- ``GET /v1/monitoring/policy`` (чтение), ``PUT /v1/monitoring/policy`` (администратор; поля тела
  заменяют текущие, остальные остаются).

Сработала политика → ``Service.start_training`` (как ``POST /v1/training-runs``) на актуальном
датасете; новая модель остаётся кандидатом. Одновременно — одна проверка на процесс и одно обучение.
Причина запуска — в состоянии сервиса (``monitoring.state``: ``last_trigger``, ``triggers``).
Фоновых потоков и планировщика нет.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, Body
from pydantic import ValidationError

from ti import monitoring, registry
from ti.api import pipeline
from ti.api.deps import AdminSvc, ApiError, ReadSvc
from ti.api.pipeline import dump
from ti.api.service import Service, TrainingBusy
from ti.contracts import (
    DecisionLogQuery,
    LabelRow,
    TrainingRunStatus,
    paths,
    read_feature_table,
    read_labels,
    read_model_manifest,
)
from ti.monitoring import POLICY_KEY, STATE_KEY, RetrainCheck, RetrainPolicy

log = logging.getLogger("ti.api.monitoring")
router = APIRouter(tags=["monitoring"])

TRIGGER_HISTORY = 20
_check_lock = threading.Lock()
_ref_cache: dict[str, pd.DataFrame] = {}
"""feature_table_id → таблица признаков обучения (одна последняя; таблицы неизменяемы)."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def read_policy(svc: Service) -> RetrainPolicy:
    raw = svc.storage.state.get(POLICY_KEY)
    if raw is None:
        return RetrainPolicy()
    try:
        return RetrainPolicy.model_validate(raw)
    except ValidationError:
        log.warning("политика переобучения в состоянии сервиса не читается: берутся значения по умолчанию")
        return RetrainPolicy()


def _state(svc: Service) -> dict[str, Any]:
    raw = svc.storage.state.get(STATE_KEY)
    return dict(raw) if isinstance(raw, dict) else {}


def _parse_dt(v: Any) -> datetime | None:
    return datetime.fromisoformat(v) if isinstance(v, str) else None


def _reference(table_id: str, feature_set_version: str, root: Any) -> pd.DataFrame | None:
    if table_id in _ref_cache:
        return _ref_cache[table_id]
    d = paths.feature_table_dir(table_id, root)
    if not d.exists():
        return None
    _, df = read_feature_table(d, feature_set_version)
    _ref_cache.clear()
    _ref_cache[table_id] = df
    return df


def _labels(svc: Service, dataset_id: str | None) -> list[LabelRow]:
    root = svc.settings.data_root
    out: list[LabelRow] = []
    if dataset_id is not None:
        p = paths.dataset_dir(dataset_id, root) / "labels.parquet"
        if p.exists():
            out += read_labels(p)
    if paths.labels_dir(root).exists():
        out += read_labels(paths.labels_dir(root))
    return out


def gather_inputs(svc: Service, policy: RetrainPolicy, now: datetime, last_trigger: dict[str, Any] | None) -> dict[str, Any] | None:
    """Входы проверки из хранилищ сервиса; нет выпуска → None. Ключи ``champion`` и
    ``trained_at`` — для политики, остальное — аргументы ``monitoring.drift_report``."""
    rel = registry.active_release(svc.storage.registry)
    if rel.models is None:
        return None
    root = svc.settings.data_root
    manifest = read_model_manifest(paths.model_package_dir(rel.models.fraud, root))
    cfg = svc.storage.decision_configs.get(rel.decision_config_version) if rel.decision_config_version else None
    records = []
    cursor: str | None = None
    query = DecisionLogQuery(since=now - policy.lookback())
    while True:
        page = svc.storage.decisions.query(query, cursor=cursor, limit=1000)
        records += page.items
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    since = manifest.trained_at
    lt_at = _parse_dt((last_trigger or {}).get("at"))
    if lt_at is not None and lt_at > since:
        since = lt_at
    return {
        "champion": rel.models.fraud,
        "records": records,
        "reference": _reference(manifest.feature_table_id, manifest.feature_set_version, root),
        "features": manifest.features,
        "categorical": manifest.categorical_features,
        "feature_set_version": manifest.feature_set_version,
        "model_version": manifest.version,
        "reference_feature_table": manifest.feature_table_id,
        "labels": _labels(svc, manifest.dataset_id),
        "config": cfg,
        "new_labels_since": since,
    }


def _quality_allowed(svc: Service, last_trigger: dict[str, Any] | None, champion: str) -> bool:
    """Дрейф и калибровка запускают обучение один раз на выпуск: если уже был автозапуск при этом
    же CHAMPION и он не упал — повторно по ним не запускаем (кандидат ждёт одобрения)."""
    if not last_trigger or last_trigger.get("champion") != champion:
        return True
    run_id = last_trigger.get("run_id")
    try:
        return svc.storage.training_runs.get(run_id).status == TrainingRunStatus.FAILED
    except Exception:  # noqa: BLE001 - запуска нет в хранилище → считаем, что не состоялся
        return True


def run_check(svc: Service, *, forced: bool, now: datetime | None = None) -> RetrainCheck:
    """Одна проверка: отчёт, политика, при срабатывании — запуск обучения. Пишет состояние."""
    now = now or _now()
    policy = read_policy(svc)
    state = _state(svc)
    last_trigger = state.get("last_trigger")
    check = RetrainCheck(checked_at=now, forced=forced)
    report = None
    inputs = gather_inputs(svc, policy, now, last_trigger)
    if inputs is None:
        check.skipped = "нет выпущенной модели (CHAMPION): сравнивать не с чем"
    else:
        champion = inputs.pop("champion")
        report = monitoring.drift_report(**inputs, policy=policy, now=now)
        check.reasons = monitoring.retrain_reasons(report, policy, quality=_quality_allowed(svc, last_trigger, champion))
        if check.reasons:
            if not policy.enabled:
                check.skipped = "автозапуск выключен политикой (enabled=false)"
            elif svc.training_active:
                check.skipped = f"уже идёт обучение {svc.training_run_id}"
            else:
                try:
                    run = svc.start_training(None, None)
                except TrainingBusy as exc:
                    check.skipped = str(exc)
                except FileNotFoundError as exc:
                    check.skipped = str(exc)
                else:
                    check.triggered, check.run_id = True, run.run_id
                    trigger = {"at": now.isoformat(), "run_id": run.run_id, "champion": champion,
                               "reasons": check.reasons, "forced": forced}
                    state["last_trigger"] = trigger
                    state["triggers"] = ([trigger] + list(state.get("triggers") or []))[:TRIGGER_HISTORY]
                    log.info("мониторинг запустил обучение %s: %s", run.run_id, "; ".join(check.reasons))
    state["last_check_at"] = now.isoformat()
    state["last_check"] = check.model_dump(mode="json")
    state["last_report"] = report.model_dump(mode="json") if report is not None else None
    svc.storage.state.set(STATE_KEY, state)
    return check


def _retrain_block(svc: Service, policy: RetrainPolicy, checked_now: bool) -> dict[str, Any]:
    state = _state(svc)
    last_at = _parse_dt(state.get("last_check_at"))
    return {
        "policy": policy.model_dump(mode="json"),
        "checked_now": checked_now,
        "last_check": state.get("last_check"),
        "next_check_after": (last_at + timedelta(minutes=policy.check_interval_minutes)).isoformat()
        if last_at else None,
        "last_trigger": state.get("last_trigger"),
        "training_active": svc.training_active,
        "training_run_id": svc.training_run_id,
    }


def _maybe_check(svc: Service, *, forced: bool) -> bool:
    """Проверка, если пора (или forced). Идёт другая проверка: GET — пропускает, POST — 409."""
    now = _now()
    if not forced and not monitoring.due(_parse_dt(_state(svc).get("last_check_at")), read_policy(svc), now):
        return False
    if not _check_lock.acquire(blocking=False):
        if forced:
            raise ApiError(409, "monitoring_busy", "проверка мониторинга уже выполняется")
        return False
    try:
        # пока ждали, проверку могли уже сделать
        if not forced and not monitoring.due(_parse_dt(_state(svc).get("last_check_at")), read_policy(svc), now):
            return False
        run_check(svc, forced=forced, now=now)
        return True
    finally:
        _check_lock.release()


@router.get("/v1/monitoring")
def get_monitoring(svc: ReadSvc) -> dict[str, Any]:
    out = dump(pipeline.run_monitor(svc.settings))
    checked = _maybe_check(svc, forced=False)
    out["drift"] = _state(svc).get("last_report")
    out["retrain"] = _retrain_block(svc, read_policy(svc), checked)
    return out


@router.post("/v1/monitoring/check")
def post_check(svc: AdminSvc) -> dict[str, Any]:
    _maybe_check(svc, forced=True)
    return {"drift": _state(svc).get("last_report"), "retrain": _retrain_block(svc, read_policy(svc), True)}


@router.get("/v1/monitoring/policy")
def get_policy(svc: ReadSvc) -> dict[str, Any]:
    return read_policy(svc).model_dump(mode="json")


@router.put("/v1/monitoring/policy")
def put_policy(svc: AdminSvc, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    merged = {**read_policy(svc).model_dump(mode="json"), **body}
    try:
        policy = RetrainPolicy.model_validate(merged)
    except ValidationError as exc:
        raise ApiError(422, "bad_policy", "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    svc.storage.state.set(POLICY_KEY, policy.model_dump(mode="json"))
    log.info("политика переобучения изменена: %s", policy.model_dump(mode="json"))
    return policy.model_dump(mode="json")
