"""GET /v1/status — сводка для дашборда: что выполняется, режим, готовность моделей, последние итоги.

Только чтение (ключ чтения): ничего не запускает. Единственная запись — запуск обучения без живого владельца
(процесс остановился в QUEUED/RUNNING) переписывается FAILED, как при старте сервиса (ti.api.progress).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Request

from ti import datasets, registry
from ti.api import commits, pipeline, progress
from ti.api.deps import ReadSvc
from ti.api.pipeline import dump
from ti.contracts import DatasetPurpose, ModelName, TrainingRun, TrainingRunStatus, paths

router = APIRouter(tags=["status"])

SCAN_RUNS = 200
"""Сколько последних запусков обучения просматривается в поисках идущего и последнего завершённого."""
ACTIVE = {TrainingRunStatus.QUEUED, TrainingRunStatus.RUNNING}


def _run_view(run: TrainingRun, *, with_progress: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "run_id": run.run_id, "status": run.status.value, "dataset_id": run.dataset_id,
        "created_at": run.created_at, "started_at": run.started_at, "finished_at": run.finished_at,
    }
    if with_progress:
        out["progress"] = run.progress
    else:
        out.update(models={k.value: v for k, v in run.models.items()},
                   decision_config_version=run.decision_config_version,
                   control_cases_passed=run.control_cases_passed, failed_step=run.failed_step,
                   error=run.error, warnings=len(run.warnings))
    return dump(out)


def _runs(svc: ReadSvc) -> tuple[list[TrainingRun], TrainingRun | None]:
    store = svc.storage.training_runs
    active: list[TrainingRun] = []
    last: TrainingRun | None = None
    cursor, seen = None, 0
    while seen < SCAN_RUNS:
        page = store.page(descending=True, cursor=cursor, limit=50)
        for r in page.items:
            r = progress.resolve_run(store, r)  # оборванный (владельца нет) → FAILED
            if r.status in ACTIVE:
                active.append(r)
            elif last is None:
                last = r
        seen += len(page.items)
        if page.next_cursor is None or last is not None:
            break
        cursor = page.next_cursor
    return active, last


def _history_init(request: Request) -> dict[str, Any] | None:
    st = getattr(request.app.state, "bank_init", None)
    return st.view() if st is not None and st.status else None


@router.get("/v1/status")
def status(request: Request, svc: ReadSvc) -> dict[str, Any]:
    """Что идёт сейчас (commit датасетов, обучение с шагом и ходом), режим сервиса, готовность моделей
    (ready/reason, версии CHAMPION), последний завершённый запуск обучения, последний датасет, версии по
    контурам (``datasets``: TRAINING / SERVING) и история движка (``history``: пуста ли, клиентов и счетов);
    ``history_loaded`` — есть ли SERVING-версии, ``history_init`` — инициализация из базы банка в этом процессе
    (``RUNNING`` — история клиентов ещё не загружена)."""
    s = svc.settings
    active, last = _runs(svc)
    engine = svc.status_view()
    champions = {n.value: (e.version if (e := registry.champion(svc.storage.registry, n)) else None)
                 for n in ModelName}
    rel = registry.active_release(svc.storage.registry)
    ds = datasets.latest_dataset(paths.datasets_root(s.data_root))
    bases = datasets.base_datasets(paths.datasets_root(s.data_root))
    mode = svc.mode
    return dump({
        "generated_at": datetime.now(timezone.utc),
        "running": {
            "commits": [{"upload_id": c.upload_id, "started_at": c.started_at, "updated_at": c.updated_at,
                         "progress": c.progress} for c in commits.running_commits(s)],
            "training": [_run_view(r, with_progress=True) for r in active],
        },
        "service_mode": {"mode": mode.mode.value, "changed_at": mode.changed_at, "changed_by": mode.changed_by,
                         "notice": pipeline.mode_notice(mode)},
        "models": {
            "ready": bool(engine.get("ready")),
            "reason": None if engine.get("ready") else engine.get("reason"),
            "champions": champions,
            "decision_config_version": rel.decision_config_version,
        },
        "last_training_run": _run_view(last, with_progress=False) if last is not None else None,
        "last_dataset": None if ds is None else {
            "dataset_id": ds.dataset_id, "created_at": ds.created_at, "source": ds.source, "purpose": ds.purpose.value,
            "rows": {e: f.rows for e, f in ds.entities.items()}, "period": ds.period.model_dump(mode="json", by_alias=True),
        },
        "datasets": {  # загруженные версии по контурам (без собранных merge:)
            p.value: [m.dataset_id for m in bases if m.purpose == p] for p in DatasetPurpose
        },
        "serving_datasets_loaded": engine.get("serving_datasets", []),
        "history_loaded": bool(bases and any(m.purpose == DatasetPurpose.SERVING for m in bases)),
        "history_init": _history_init(request),
        "history": None if not engine.get("ready") else {  # история движка решений (только SERVING)
            "empty": bool(engine.get("history_empty", True)),
            "dataset_id": engine.get("dataset_id"),
            "customers": int(engine.get("history_customers", 0)),
            "accounts": int(engine.get("history_accounts", 0)),
        },
    })
