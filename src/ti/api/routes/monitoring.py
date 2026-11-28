"""Мониторинг: сводка, дрейф и политика автозапуска обучения.

- ``GET /v1/monitoring`` (чтение) — прежняя сводка ``MonitoringSummary`` плюс поля ``drift``
  (отчёт последней проверки), ``retrain`` (политика, последняя проверка, последний автозапуск) и
  ``readiness`` (принимаются ли решения). Только читает: ничего не запускает и не пишет.
- ``POST /v1/monitoring/check`` (администратор) — проверка сейчас, без учёта интервала.
- При решениях (``POST /v1/serving/decisions``) — проверка, если с прошлой прошло ``check_interval_minutes``:
  в фоновом потоке, ответ на решение её не ждёт (:func:`schedule_check`). В аудите такой запуск
  обучения — от ``system:monitoring``.
- ``GET /v1/settings/retraining-policy`` (чтение), ``PUT /v1/settings/retraining-policy`` (администратор; поля тела
  заменяют текущие, остальные остаются).

Сработала политика → ``Service.start_training`` (как ``POST /v1/training/runs``) на актуальном
датасете контура обучения (только TRAINING-версии); новая модель остаётся кандидатом. «Новые метки» —
только метки TRAINING-версий, загруженных после обучения выпуска; метки и исходы из работы обучение не
запускают и в него не попадают. Дрейф по журналу решений — наблюдение за работой: он может запустить
обучение, но данные обучения — всё равно только TRAINING-версии. Одновременно — одна проверка на процесс и одно обучение.
Причина запуска — в состоянии сервиса (``monitoring.state``: ``last_trigger``, ``triggers``).
Планировщика нет: проверку запускают решения (фоновый поток) и POST /v1/monitoring/check.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, Body
from pydantic import ValidationError

from ti import audit, datasets, monitoring, registry
from ti.api import pipeline
from ti.api.deps import AdminSvc, ApiError, ReadSvc
from ti.api.pipeline import dump
from ti.api.service import Service, TrainingBusy
from ti.contracts import (
    DatasetPurpose,
    DecisionLogQuery,
    LabelRow,
    NotFound,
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
FAILED_RETRY = timedelta(hours=24)
"""Автозапуск по дрейфу упал → следующий по тем же причинам не раньше чем через столько."""
PROBE_SECONDS = 60.0
"""Решения проверяют «пора ли» (чтение состояния сервиса) не чаще чем раз в столько секунд на процесс."""
_check_lock = threading.Lock()
_probe_lock = threading.Lock()
_next_probe: dict[int, float] = {}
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


def _label_key(r: LabelRow) -> tuple[Any, ...]:
    return (r.subject_type, r.subject_id, r.label, r.known_at)


def new_training_labels(svc: Service, since: datetime, model_dataset_id: str | None) -> list[LabelRow]:
    """Новые метки контура обучения: метки TRAINING-версий, загруженных после ``since``, которых нет в
    датасете обучения выпуска. Метки работы (хранилище POST /v1/serving/labels, решения оператора) и SERVING-версии
    сюда не входят: из работы в обучение автоматически ничего не идёт."""
    root = svc.settings.data_root
    known: set[tuple[Any, ...]] = set()
    if model_dataset_id is not None:
        p = paths.dataset_dir(model_dataset_id, root) / "labels.parquet"
        if p.exists():
            known = {_label_key(r) for r in read_labels(p)}
    out: list[LabelRow] = []
    for m in datasets.base_datasets(paths.datasets_root(root), [DatasetPurpose.TRAINING]):
        p = paths.dataset_dir(m.dataset_id, root) / "labels.parquet"
        if m.created_at > since and "labels" in m.entities and p.exists():
            out += [r for r in read_labels(p) if _label_key(r) not in known]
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
        "training_labels": new_training_labels(svc, since, manifest.dataset_id),
        "config": cfg,
        "new_labels_since": since,
    }


def clear_reference_cache() -> None:
    """После удаления субъекта: таблица признаков обучения в памяти могла содержать его строки."""
    _ref_cache.clear()


def _quality_allowed(svc: Service, last_trigger: dict[str, Any] | None, champion: str,
                     now: datetime | None = None) -> bool:
    """Дрейф запускает обучение один раз на выпуск: если уже был автозапуск при этом
    же CHAMPION и он не упал — повторно по нему не запускаем (кандидат ждёт одобрения). Упал —
    повтор не раньше :data:`FAILED_RETRY` после него (иначе запуск падал бы на каждой проверке)."""
    if not last_trigger or last_trigger.get("champion") != champion:
        return True
    run_id = last_trigger.get("run_id")
    if not run_id:
        return True
    try:
        failed = pipeline.read_training_run(run_id, svc.settings).status == TrainingRunStatus.FAILED
    except NotFound:  # запуска нет в хранилище → не состоялся
        return True
    except Exception as exc:  # noqa: BLE001 - не прочитали: что с запуском, не известно — не запускаем
        log.warning("запуск %s последнего автозапуска не прочитан (%s): дрейф качества не запускает обучение",
                    run_id, type(exc).__name__)
        return False
    if not failed:
        return False
    at = _parse_dt(last_trigger.get("at"))
    return at is None or (now or _now()) - at >= FAILED_RETRY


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
        check.reasons = monitoring.retrain_reasons(report, policy,
                                                   quality=_quality_allowed(svc, last_trigger, champion, now))
        if check.reasons:
            if not policy.enabled:
                check.skipped = "автозапуск выключен политикой (enabled=false)"
            elif svc.training_active:
                check.skipped = f"уже идёт обучение {svc.training_run_id}"
            else:
                try:
                    run = svc.start_training(None, None, trigger="monitoring")
                except TrainingBusy as exc:
                    check.skipped = str(exc)
                except FileNotFoundError as exc:
                    check.skipped = str(exc)
                else:
                    check.triggered, check.run_id = True, run.run_id
                    by = audit.CALLER.get()
                    trigger = {"at": now.isoformat(), "run_id": run.run_id, "champion": champion,
                               "reasons": check.reasons, "forced": forced,
                               "by": by.role if by is not None else "system"}
                    state["last_trigger"] = trigger
                    state["triggers"] = ([trigger] + list(state.get("triggers") or []))[:TRIGGER_HISTORY]
                    log.info("мониторинг запустил обучение %s: %s", run.run_id, "; ".join(check.reasons))
    state["last_check_at"] = now.isoformat()
    state["last_check"] = check.model_dump(mode="json")
    state["last_report"] = report.model_dump(mode="json") if report is not None else None
    svc.storage.state.set(STATE_KEY, state)
    return check


def _last_report(svc: Service) -> dict[str, Any] | None:
    report = _state(svc).get("last_report")
    if isinstance(report, dict) and "calibration" in report:
        # отчёт, сохранённый до удаления проверки на свежих метках: блок отбрасывается
        report = {k: v for k, v in report.items() if k != "calibration"}
    return report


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


def _background_check(svc: Service) -> None:
    with audit.caller("system", "monitoring"):  # автозапуск: в аудите — system, не ключ запроса
        try:
            _maybe_check(svc, forced=False)
        except Exception:  # noqa: BLE001 - проверка не влияет на решения
            log.exception("фоновая проверка мониторинга не выполнена")


def schedule_check(svc: Service, *, now: float | None = None) -> threading.Thread | None:
    """После решения: если пора (интервал политики), проверка в фоновом потоке. Сама «пора ли» читает
    состояние сервиса не чаще :data:`PROBE_SECONDS`; идёт проверка — ничего. Возвращает поток (тесты)."""
    t = time.monotonic() if now is None else now
    with _probe_lock:
        if t < _next_probe.get(id(svc), 0.0):
            return None
        _next_probe[id(svc)] = t + PROBE_SECONDS
    if _check_lock.locked():
        return None
    try:
        if not monitoring.due(_parse_dt(_state(svc).get("last_check_at")), read_policy(svc), _now()):
            return None
    except Exception:  # noqa: BLE001 - состояние не читается: решение важнее
        log.exception("мониторинг: состояние не прочитано")
        return None
    th = threading.Thread(target=_background_check, args=(svc,), name="monitoring-check", daemon=True)
    th.start()
    return th


@router.get("/v1/monitoring")
def get_monitoring(svc: ReadSvc) -> dict[str, Any]:
    """Сводка, отчёт последней проверки, политика и готовность. Только читает (ключ чтения ничего не
    запускает): проверка — ``POST /v1/monitoring/check`` и при решениях."""
    out = dump(pipeline.run_monitor(svc.settings))
    out["drift"] = _last_report(svc)
    out["retrain"] = _retrain_block(svc, read_policy(svc), False)
    out["readiness"] = svc.storage.state.get(pipeline.READINESS_KEY)
    return out


@router.post("/v1/monitoring/check")
def post_check(svc: AdminSvc) -> dict[str, Any]:
    _maybe_check(svc, forced=True)
    return {"drift": _last_report(svc), "retrain": _retrain_block(svc, read_policy(svc), True)}


@router.get("/v1/settings/retraining-policy")
def get_policy(svc: ReadSvc) -> dict[str, Any]:
    return read_policy(svc).model_dump(mode="json")


@router.put("/v1/settings/retraining-policy")
def put_policy(svc: AdminSvc, body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    merged = {**read_policy(svc).model_dump(mode="json"), **body}
    try:
        policy = RetrainPolicy.model_validate(merged)
    except ValidationError as exc:
        raise ApiError(422, "bad_policy", "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    svc.storage.state.set(POLICY_KEY, policy.model_dump(mode="json"))
    log.info("политика переобучения изменена: %s", policy.model_dump(mode="json"))
    return policy.model_dump(mode="json")
