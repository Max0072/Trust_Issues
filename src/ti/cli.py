"""Команды `ti ...` (BUILD.md, «Команды»). Слой сборки: тела вызывают ti.api.pipeline и модули.

Ошибки (данные отклонены, обучение невозможно, реестр отказал) печатаются одной строкой
в stderr без трассировки; код выхода 1. `ti bootstrap`, остановленный на approve, — код 2.
"""

from __future__ import annotations

import functools
import getpass
import json
import logging
import os
from enum import StrEnum
from pathlib import Path
from typing import Callable, TypeVar

import typer
from pydantic import BaseModel, ValidationError

from ti.contracts import ModelName, PaymentRequest, SubjectType, paths

app = typer.Typer(help="Trust Issues: данные → обучение → решения.", no_args_is_help=True)
datasets_app = typer.Typer(help="Версии датасета.", no_args_is_help=True)
features_app = typer.Typer(help="Таблицы признаков.", no_args_is_help=True)
models_app = typer.Typer(help="Реестр моделей.", no_args_is_help=True)
thresholds_app = typer.Typer(help="Пороги слоя решений.", no_args_is_help=True)
contracts_app = typer.Typer(help="Контракты и JSON Schema.", no_args_is_help=True)
storage_app = typer.Typer(help="Хранилища сервиса (файлы или Postgres).", no_args_is_help=True)
for sub, name in (
    (storage_app, "storage"),
    (datasets_app, "datasets"),
    (features_app, "features"),
    (models_app, "models"),
    (thresholds_app, "thresholds"),
    (contracts_app, "contracts"),
):
    app.add_typer(sub, name=name)

DEFAULT_SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "contracts" / "schemas"
F = TypeVar("F", bound=Callable[..., object])


class FeatureSubject(StrEnum):
    payments = "payments"
    accounts = "accounts"


def _settings():
    from ti.api.pipeline import Settings

    return Settings.from_env()


def _print(obj: object) -> None:
    from ti.api.pipeline import dump

    if isinstance(obj, BaseModel):
        typer.echo(obj.model_dump_json(indent=2, by_alias=True))
    else:
        typer.echo(json.dumps(dump(obj), ensure_ascii=False, indent=2, default=str))


def _actor(actor: str | None) -> str:
    return actor or os.environ.get("USER") or getpass.getuser()


def _errors(fn: F) -> F:
    """Известные ошибки → одна строка в stderr и код 1, без трассировки."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from ti.datasets import DatasetRejected
        from ti.registry import RegistryError
        from ti.contracts.versions import ContractMismatch
        from ti.training import TrainingDataError

        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort):
            raise
        except DatasetRejected as exc:
            _print(exc.report)
            typer.echo("Ошибка: данные отклонены проверками (см. отчёт выше)", err=True)
            raise typer.Exit(code=1)
        except (RegistryError, ContractMismatch, TrainingDataError, ValueError, FileNotFoundError,
                RuntimeError, ValidationError) as exc:
            typer.echo(f"Ошибка: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(code=1)

    return wrapper  # type: ignore[return-value]


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Подробный журнал процесса")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


# --- datasets / features ----------------------------------------------------


@datasets_app.command("commit")
@_errors
def datasets_commit(src_dir: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    """Проверка → версия датасета; печатает id и отчёт."""
    from ti.api.pipeline import run_commit

    _print(run_commit(src_dir, _settings()))


@datasets_app.command("list")
def datasets_list() -> None:
    """Версии датасета."""
    from ti import datasets

    _print(datasets.list_datasets(paths.datasets_root(_settings().data_root)))


@features_app.command("build")
@_errors
def features_build(
    dataset: str = typer.Option(..., "--dataset"),
    for_: FeatureSubject = typer.Option(..., "--for"),
) -> None:
    """Таблица признаков платежей или счетов."""
    from ti.api.pipeline import run_features

    subject = SubjectType.PAYMENT if for_ == FeatureSubject.payments else SubjectType.ACCOUNT
    _print(run_features(dataset, subject, _settings()))


# --- train / models / thresholds -------------------------------------------


@app.command()
def train(dataset: str = typer.Option(..., "--dataset")) -> None:
    """3 → 1 → 2, отчёт, черновик порогов, контрольные случаи."""
    from ti.api.pipeline import read_training_run, run_training

    s = _settings()
    try:
        _print(run_training(dataset, s))
    except Exception as exc:  # noqa: BLE001 - статус запуска уже записан
        from ti.api.pipeline import storage

        runs = storage(s).training_runs.list()
        if runs:
            _print(read_training_run(runs[-1].run_id, s))
        typer.echo(f"Ошибка: обучение не выполнено: {type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(code=1)


@models_app.command("list")
def models_list() -> None:
    from ti import registry
    from ti.api.pipeline import storage

    _print(registry.list_models(storage(_settings()).registry))


@models_app.command("approve")
@_errors
def models_approve(
    version: str,
    actor: str | None = typer.Option(None, "--actor"),
    force: bool = typer.Option(False, "--force", help="Одобрить вопреки блокирующим провалам (пишется в реестр)"),
    reason: str = typer.Option("", "--reason", help="Почему одобрено (в историю реестра)"),
) -> None:
    """CANDIDATE → CHALLENGER (если проверки и контрольные случаи пройдены, иначе только с --force)."""
    from ti.api.pipeline import run_approve

    _print(run_approve(version, _settings(), actor=_actor(actor), force=force, reason=reason))


@models_app.command("promote")
@_errors
def models_promote(version: str, actor: str | None = typer.Option(None, "--actor")) -> None:
    """Выпуск (три модели запуска + пороги) CHALLENGER → CHAMPION целиком. Если выпуск не
    загружается в полном режиме — отказ, реестр не меняется (как HTTP 409)."""
    from ti.api.pipeline import run_promote

    change = run_promote(version, _settings(), actor=_actor(actor))
    _print({"entry": change.entry, "engine": change.engine.status if change.engine else None,
            "changed": change.engine is not None})


@models_app.command("rollback")
@_errors
def models_rollback(name: ModelName, actor: str | None = typer.Option(None, "--actor")) -> None:
    """Вернуть прежний выпуск целиком (три модели + пороги); проверка полного режима — как у promote."""
    from ti.api.pipeline import run_rollback

    change = run_rollback(name, _settings(), actor=_actor(actor))
    _print({"entry": change.entry, "engine": change.engine.status if change.engine else None, "changed": True})


@thresholds_app.command("fit")
@_errors
def thresholds_fit(model: str = typer.Option(..., "--model", help="Версия модели fraud, например fraud-0001")) -> None:
    """Пороги из бюджетов → черновик конфигурации решений."""
    from ti.api.pipeline import run_fit_thresholds

    _print(run_fit_thresholds(model, _settings()))


# --- decide / monitor / bootstrap ------------------------------------------


@app.command()
@_errors
def decide(request: Path = typer.Option(..., "--request", exists=True, dir_okay=False)) -> None:
    """Решение по PaymentRequest из JSON-файла (текущий выпуск; без него — режим деградации)."""
    from ti.api.pipeline import DecisionEngine

    req = PaymentRequest.model_validate_json(request.read_text(encoding="utf-8"))
    engine = DecisionEngine.load(_settings())
    if engine.degraded:
        typer.echo(f"Внимание: режим деградации — {engine.status.degraded_reason}", err=True)
    _print(engine.decide(req))


@app.command()
def monitor() -> None:
    """Сводка по журналу решений и меткам."""
    from ti.api.pipeline import run_monitor

    _print(run_monitor(_settings()))


@app.command()
@_errors
def bootstrap(
    src_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Каталог с файлами загрузки"),
    force: bool = typer.Option(False, "--force", help="Одобрить вопреки блокирующим провалам (пишется в реестр)"),
    actor: str | None = typer.Option(None, "--actor"),
) -> None:
    """commit → признаки → обучение 3 → 1 → 2 → пороги → контрольные случаи → approve → promote."""
    from ti.api.pipeline import run_bootstrap

    res = run_bootstrap(src_dir, _settings(), actor=_actor(actor), force=force)
    _print(res)
    if res.stopped:
        typer.echo(f"Остановлено: {res.stopped}", err=True)
        raise typer.Exit(code=2)


@app.command()
def serve(host: str = typer.Option("127.0.0.1", "--host"), port: int = typer.Option(8000, "--port")) -> None:
    """uvicorn ti.api:app"""
    import uvicorn

    uvicorn.run("ti.api:app", host=host, port=port)


@storage_app.command("migrate")
@_errors
def storage_migrate() -> None:
    """Схема Postgres (миграции) и перенос файловых данных из TI_DATA_DIR в TI_DATABASE_URL.
    Повторяемо: переносится только то, чего в базе ещё нет."""
    from ti.storage import copy_storage, open_files, open_postgres

    s = _settings()
    if not s.database_url:
        typer.echo("Ошибка: не задан TI_DATABASE_URL — переносить некуда", err=True)
        raise typer.Exit(code=1)
    dst = open_postgres(s.database_url)
    try:
        _print({"from": str(s.data_root), "to": "postgres", "copied": copy_storage(open_files(s.data_root), dst)})
    finally:
        dst.close()


@contracts_app.command("export")
def contracts_export(out: Path = typer.Option(DEFAULT_SCHEMAS_DIR, "--out")) -> None:
    """Пересоздать contracts/schemas/*.json из pydantic-моделей."""
    from ti.contracts.schema_export import export_json_schemas

    for p in export_json_schemas(out):
        typer.echo(str(p))


if __name__ == "__main__":  # pragma: no cover
    app()
