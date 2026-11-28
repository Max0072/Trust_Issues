"""Команды `ti ...` (BUILD.md, «Команды»). Слой сборки: тела вызывают ti.api.pipeline и модули."""

from __future__ import annotations

import getpass
import json
from enum import StrEnum
from pathlib import Path

import typer
from pydantic import BaseModel

from ti.contracts import ModelName, PaymentRequest, SubjectType, paths

app = typer.Typer(help="Trust Issues: данные → обучение → решения.", no_args_is_help=True)
datasets_app = typer.Typer(help="Версии датасета.", no_args_is_help=True)
features_app = typer.Typer(help="Таблицы признаков.", no_args_is_help=True)
models_app = typer.Typer(help="Реестр моделей.", no_args_is_help=True)
thresholds_app = typer.Typer(help="Пороги слоя решений.", no_args_is_help=True)
demo_app = typer.Typer(help="Демо.", no_args_is_help=True)
contracts_app = typer.Typer(help="Контракты и JSON Schema.", no_args_is_help=True)
for sub, name in (
    (datasets_app, "datasets"),
    (features_app, "features"),
    (models_app, "models"),
    (thresholds_app, "thresholds"),
    (demo_app, "demo"),
    (contracts_app, "contracts"),
):
    app.add_typer(sub, name=name)

DEFAULT_SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "contracts" / "schemas"


class FeatureSubject(StrEnum):
    payments = "payments"
    accounts = "accounts"


def _settings():
    from ti.api.pipeline import Settings

    return Settings.from_env()


def _print(obj: object) -> None:
    if isinstance(obj, BaseModel):
        typer.echo(obj.model_dump_json(indent=2, by_alias=True))
    elif isinstance(obj, list) and all(isinstance(o, BaseModel) for o in obj):
        typer.echo(json.dumps([o.model_dump(mode="json", by_alias=True) for o in obj], ensure_ascii=False, indent=2))
    else:
        typer.echo(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _actor(actor: str | None) -> str:
    return actor or getpass.getuser()


# --- generate / datasets / features ----------------------------------------


@app.command()
def generate(
    out: Path = typer.Option(..., "--out", help="Папка для файлов сущностей"),
    customers: int = typer.Option(2000, "--customers"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Синтетика в формате контракта загрузки."""
    from ti.api.pipeline import run_generate

    _print(run_generate(out, customers=customers, seed=seed))


@datasets_app.command("commit")
def datasets_commit(src_dir: Path = typer.Argument(..., exists=True, file_okay=False)) -> None:
    """Проверка → версия датасета; печатает id и отчёт."""
    from ti.api.pipeline import run_commit
    from ti.datasets import DatasetRejected

    try:
        _print(run_commit(src_dir, _settings()))
    except DatasetRejected as exc:
        _print(exc.report)
        raise typer.Exit(code=1)


@datasets_app.command("list")
def datasets_list() -> None:
    """Версии датасета."""
    from ti import datasets

    _print(datasets.list_datasets(paths.datasets_root(_settings().data_root)))


@features_app.command("build")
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
    from ti.api.pipeline import run_training

    _print(run_training(dataset, _settings()))


@models_app.command("list")
def models_list() -> None:
    from ti import registry

    _print(registry.list_models(_settings().registry))


@models_app.command("approve")
def models_approve(version: str, actor: str | None = typer.Option(None, "--actor")) -> None:
    """CANDIDATE → CHALLENGER (если проверки и контрольные случаи пройдены)."""
    from ti.api.pipeline import run_approve

    _print(run_approve(version, _settings(), actor=_actor(actor)))


@models_app.command("promote")
def models_promote(version: str, actor: str | None = typer.Option(None, "--actor")) -> None:
    """CHALLENGER → CHAMPION вместе с порогами."""
    from ti.api.pipeline import run_promote

    _print(run_promote(version, _settings(), actor=_actor(actor)))


@models_app.command("rollback")
def models_rollback(name: ModelName, actor: str | None = typer.Option(None, "--actor")) -> None:
    """Вернуть прошлую пару «модель + пороги»."""
    from ti.api.pipeline import run_rollback

    _print(run_rollback(name, _settings(), actor=_actor(actor)))


@thresholds_app.command("fit")
def thresholds_fit(model: str = typer.Option(..., "--model", help="Версия модели fraud, например fraud-0001")) -> None:
    """Пороги из бюджетов → черновик конфигурации решений."""
    from ti.api.pipeline import run_fit_thresholds

    _print(run_fit_thresholds(model, _settings()))


# --- decide / monitor -------------------------------------------------------


@app.command()
def decide(request: Path = typer.Option(..., "--request", exists=True, dir_okay=False)) -> None:
    """Решение по PaymentRequest из JSON-файла (текущий выпуск из реестра)."""
    from ti.api.pipeline import DecisionEngine

    req = PaymentRequest.model_validate_json(request.read_text(encoding="utf-8"))
    _print(DecisionEngine.from_registry(_settings()).decide(req))


@app.command()
def monitor() -> None:
    """Сводка по журналу решений и меткам."""
    from ti.api.pipeline import run_monitor

    _print(run_monitor(_settings()))


# --- demo / serve / contracts ----------------------------------------------


@demo_app.command("bootstrap")
def demo_bootstrap(
    customers: int = typer.Option(2000, "--customers"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """generate → commit → train → approve → promote одной командой."""
    from ti.api.pipeline import demo_bootstrap as run

    _print(run(_settings(), customers=customers, seed=seed))


@app.command()
def serve(host: str = typer.Option("127.0.0.1", "--host"), port: int = typer.Option(8000, "--port")) -> None:
    """uvicorn ti.api:app"""
    import uvicorn

    uvicorn.run("ti.api:app", host=host, port=port)


@contracts_app.command("export")
def contracts_export(out: Path = typer.Option(DEFAULT_SCHEMAS_DIR, "--out")) -> None:
    """Пересоздать contracts/schemas/*.json из pydantic-моделей."""
    from ti.contracts.schema_export import export_json_schemas

    for p in export_json_schemas(out):
        typer.echo(str(p))


if __name__ == "__main__":  # pragma: no cover
    app()
