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
sources_app = typer.Typer(help="Внешние источники: Bank of Cyprus, Jinius, база банка.", no_args_is_help=True)
boc_app = typer.Typer(help="Песочница Bank of Cyprus (BOC_*).", no_args_is_help=True)
jinius_app = typer.Typer(help="Jinius, B2B-платежи поставщикам (JINIUS_*).", no_args_is_help=True)
sources_app.add_typer(boc_app, name="boc")
sources_app.add_typer(jinius_app, name="jinius")
bank_app = typer.Typer(help="База банка: история клиентов контура работы (TI_BANK_URL, TI_BANK_KEY).",
                       no_args_is_help=True)
sources_app.add_typer(bank_app, name="bank")
for sub, name in (
    (sources_app, "sources"),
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
        from ti.api.pipeline import NotReady

        try:
            return fn(*args, **kwargs)
        except (typer.Exit, typer.Abort):
            raise
        except NotReady as exc:  # нет загруженных моделей выпуска: решений нет
            typer.echo(f"Ошибка: решения не принимаются — {exc}", err=True)
            raise typer.Exit(code=1)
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
def datasets_commit(
    src_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    purpose: str = typer.Option(..., "--purpose",
                                help="Контур, обязательно: training (обучение, пороги, мониторинг) "
                                     "или serving (история движка решений)"),
) -> None:
    """Проверка → версия датасета контура --purpose; печатает id и отчёт."""
    from ti.api.pipeline import run_commit
    from ti.contracts import DatasetPurpose

    try:
        p = DatasetPurpose(purpose.upper())
    except ValueError:
        raise typer.BadParameter("training или serving", param_hint="--purpose") from None
    _print(run_commit(src_dir, _settings(), purpose=p))


@datasets_app.command("list")
def datasets_list() -> None:
    """Версии датасета."""
    from ti import datasets

    _print(datasets.list_datasets(paths.datasets_root(_settings().data_root)))


@datasets_app.command("export-serving")
@_errors
def datasets_export_serving(out_dir: Path = typer.Argument(..., file_okay=False)) -> None:
    """История работы (SERVING + метки и события работы) → каталог в форме загрузки. Из работы в
    обучение автоматически ничего не идёт: проверьте каталог и зафиксируйте его `ti datasets commit <каталог> --purpose training`."""
    from ti.api.serving_export import export_serving

    _print(export_serving(_settings(), out_dir))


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
    загружается — отказ, реестр не меняется (как HTTP 409)."""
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


@models_app.command("score")
@_errors
def models_score(
    model: str = typer.Option(..., "--model", help="Версия модели, например mule-0003"),
    features: str = typer.Option(..., "--features", help="id таблицы признаков (ft_NNNN) или путь к её папке"),
    out: Path = typer.Option(..., "--out", dir_okay=False, help="Parquet: ключ, момент, оценка"),
) -> None:
    """Оценить моделью таблицу признаков (в том числе другого датасета); есть метки — метрики."""
    from ti import models as runner_mod
    from ti import training
    from ti.contracts import AS_OF_COLUMN, ContractMismatch, read_feature_table_manifest

    s = _settings()
    pkg = paths.model_package_dir(model, s.data_root)
    as_path = Path(features)
    table_dir = as_path if as_path.is_dir() else paths.feature_table_dir(features, s.data_root)
    if not table_dir.is_dir():
        raise FileNotFoundError(f"таблица признаков не найдена: {features}")
    runner = runner_mod.load_model(pkg)  # пакет: feature_set_version == текущий набор признаков
    table = read_feature_table_manifest(table_dir, expected_feature_set_version=runner.feature_set_version)
    want = SubjectType.ACCOUNT if runner.name == ModelName.MULE else SubjectType.PAYMENT
    if table.subject != want:
        raise ContractMismatch(f"{model}: нужна таблица {want}, а {table.feature_table_id} — {table.subject}")
    if runner.name == ModelName.FRAUD and table.mule_scores_from is None:
        typer.echo("Внимание: в таблице нет mule_score (attach_mule_scores не выполнялся) — "
                   "payee_mule_score и sender_mule_score пусты", err=True)

    scored = runner_mod.score_feature_table(runner, table_dir)
    key = table.key_columns[0]
    score_cols = ["probability"] if "probability" in scored.columns else [
        c for c in scored.columns if c.startswith("proba_") or c == "top_class"
    ]
    frame = scored[[key, AS_OF_COLUMN, *score_cols]].rename(columns={"probability": "score"})
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)

    metrics, n_rows, notes = training.evaluate_scores(table_dir, runner.name, scored)
    _print({
        "model": model, "feature_table_id": table.feature_table_id, "dataset_id": table.dataset_id,
        "rows_scored": len(frame), "out": str(out), "rows_with_target": n_rows,
        "metrics": metrics.model_dump(mode="json") if metrics else None, "notes": notes,
    })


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
    """Решение по PaymentRequest из JSON-файла (текущий выпуск). Модели не загружены — ошибка, код 1."""
    from ti.api.pipeline import DecisionEngine

    req = PaymentRequest.model_validate_json(request.read_text(encoding="utf-8"))
    engine = DecisionEngine.load(_settings())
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
    serving: bool = typer.Option(True, "--serving/--no-serving",
                                 help="Загрузить каталог и в контур работы (историю клиентов). --no-serving — "
                                      "только обучение: история придёт из базы банка (`ti sources bank init`)"),
) -> None:
    """commit каталога дважды (TRAINING и SERVING) → признаки → обучение 3 → 1 → 2 → пороги →
    контрольные случаи → approve → promote."""
    from ti.api.pipeline import run_bootstrap

    res = run_bootstrap(src_dir, _settings(), actor=_actor(actor), force=force, serving=serving)
    _print(res)
    if serving:
        typer.echo(f"Каталог загружен в оба контура: {res.dataset_id} — TRAINING (обучение, пороги, мониторинг), "
                   f"{res.serving_dataset_id} — SERVING (история движка решений).", err=True)
    else:
        typer.echo(f"Каталог загружен только в контур обучения: {res.dataset_id}. История клиентов пуста — "
                   "загрузите её из базы банка (`ti sources bank init`) или `ti datasets commit --purpose serving`.",
                   err=True)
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
    s.validate()  # без TI_IBAN_HASH_KEY открытые IBAN старого журнала не захешировать тем же ключом
    dst = open_postgres(s.database_url)
    try:
        # старые записи журнала с открытым IBAN хешируются ключом сервиса до записи в базу
        copied = copy_storage(open_files(s.data_root), dst, iban_hash_key=s.iban_hash_key)
        _print({"from": str(s.data_root), "to": "postgres", "copied": copied})
        if isinstance(copied.get("audit"), str):
            typer.echo(f"Внимание: аудит из файлов не перенесён ({copied['audit']}). Переносите данные до "
                       "первого запуска сервиса на Postgres: цепочку хешей нельзя дописать в начало.", err=True)
    finally:
        dst.close()


# --- sources ------------------------------------------------------------------


def _source_errors(fn: F) -> F:
    """Ошибки адаптеров (тексты уже без секретов и IBAN) → одна строка в stderr, код 1."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from ti.sources.bank import BankError
        from ti.sources.boc import BocError

        try:
            return fn(*args, **kwargs)
        except (BocError, BankError) as exc:
            typer.echo(f"Ошибка: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(code=1)

    return wrapper  # type: ignore[return-value]


@boc_app.command("export")
@_errors
@_source_errors
def sources_boc_export(
    out_dir: Path = typer.Argument(..., file_okay=False, help="Каталог для accounts.parquet и transactions.parquet"),
    start: str | None = typer.Option(None, "--start", help="Начало выписок, YYYY-MM-DD"),
    end: str | None = typer.Option(None, "--end", help="Конец выписок, YYYY-MM-DD"),
    max_count: int = typer.Option(1000, "--max-count", help="Предел операций в выписке счёта"),
) -> None:
    """Счета и выписки песочницы BoC → файлы загрузки истории (дальше `ti datasets commit <dir> --purpose serving`)."""
    from datetime import date

    from ti.api.routes.sources_boc import missing_env, subscription_id
    from ti.sources import boc

    missing = missing_env(os.environ, payments=False)
    if missing:
        raise RuntimeError(f"BoC не настроен: задайте переменные окружения {', '.join(missing)}")
    client = boc.BocClient.from_env()
    tables = boc.fetch_upload(client, subscription_id(), start=date.fromisoformat(start) if start else None,
                              end=date.fromisoformat(end) if end else None, max_count=max_count)
    written = boc.write_upload(tables, out_dir)
    _print({"files": {k: str(v) for k, v in written.items()},
            "rows": {k: t.num_rows for k, t in tables.all().items()}})


@jinius_app.command("screen")
@_errors
def sources_jinius_screen(
    file: Path = typer.Argument(..., exists=True, dir_okay=False, help="Файл ремиттанса Jinius (JSON)"),
    customer: str = typer.Option(..., "--customer", help="customer_id клиента банка, чей это файл"),
    debtor_account: str | None = typer.Option(None, "--debtor-account", help="account_id счёта списания"),
    no_history: bool = typer.Option(False, "--no-history", help="Не проверять по истории Jinius (без JINIUS_*)"),
) -> None:
    """Проверить файл решением ядра (текущий выпуск) и историей поставщиков; ничего не отправляет.
    Код выхода 2 — итог STOP_FILE."""
    from ti.api.pipeline import DecisionEngine
    from ti.api.routes.sources_jinius import ScreenOptions, make_client, parse_file, run_screen, screening_dump

    rem = parse_file(file.read_bytes())
    opts = ScreenOptions(customer_id=customer, debtor_account_id=debtor_account, use_history=not no_history)
    client = make_client() if opts.use_history else None
    engine = DecisionEngine.load(_settings())  # модели не загружены → NotReady, код 1
    result = run_screen(rem, None, opts, engine.decide, client)
    _print(screening_dump(result))
    if result.verdict.value == "STOP_FILE":
        raise typer.Exit(code=2)


@jinius_app.command("export")
@_errors
def sources_jinius_export(
    out_dir: Path = typer.Argument(..., file_okay=False, help="Каталог для payees.parquet и payments.parquet"),
    customer: str = typer.Option(..., "--customer", help="customer_id клиента банка"),
    debtor_account: str = typer.Option(..., "--debtor-account", help="account_id счёта списания"),
    batch_no: str | None = typer.Option(None, "--batch-no", help="Только платежи одного файла"),
) -> None:
    """История отправленных платежей Jinius → файлы загрузки (дальше `ti datasets commit <dir> --purpose serving`)."""
    from ti.api.routes.sources_jinius import JiniusDatasetBody, export_context, make_client
    from ti.sources import jinius

    body = JiniusDatasetBody(customer_id=customer, debtor_account_id=debtor_account, batch_no=batch_no)
    client = make_client()
    export = jinius.history_to_upload(client.sent_payments(**({"batchNo": batch_no} if batch_no else {})),
                                      export_context(body))
    written = export.write(out_dir)
    _print({"files": {k: str(v) for k, v in written.items()},
            "rows": {"payees": len(export.payees), "payments": len(export.payments)},
            "skipped": {"pending": export.skipped_pending, "non_eur": export.skipped_non_eur,
                        "no_time": export.skipped_no_time}})


@bank_app.command("init")
@_errors
@_source_errors
def sources_bank_init() -> None:
    """Забрать базу банка (TI_BANK_URL, ключ TI_BANK_KEY) → загрузка SERVING → commit. Та же выгрузка уже
    загружена — UNCHANGED, новой версии нет. Работающий сервис подхватит новую версию сам (сверка выпуска)."""
    from ti.api.routes.sources_bank import _settings as bank_settings
    from ti.api.routes.sources_bank import init_from_bank
    from ti.sources import bank

    _print(init_from_bank(_settings(), bank.BankClient(bank_settings())))


@contracts_app.command("export")
def contracts_export(out: Path = typer.Option(DEFAULT_SCHEMAS_DIR, "--out")) -> None:
    """Пересоздать contracts/schemas/*.json из pydantic-моделей."""
    from ti.contracts.schema_export import export_json_schemas

    for p in export_json_schemas(out):
        typer.echo(str(p))


if __name__ == "__main__":  # pragma: no cover
    app()
