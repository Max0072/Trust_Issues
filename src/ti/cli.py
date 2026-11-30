"""The `ti ...` commands (BUILD.md, "Commands"). Assembly layer: bodies call ti.api.pipeline and modules.

Errors (data rejected, training impossible, registry refused) are printed as one line
to stderr without a traceback; exit code 1. `ti bootstrap` stopped at approve exits with code 2.
"""

from __future__ import annotations

import functools
import getpass
import json
import logging
import os
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Callable, TypeVar

import typer
from pydantic import BaseModel, ValidationError

from ti.contracts import ModelName, PaymentRequest, SubjectType, paths

app = typer.Typer(help="Trust Issues: data → training → decisions.", no_args_is_help=True)
datasets_app = typer.Typer(help="Dataset versions.", no_args_is_help=True)
features_app = typer.Typer(help="Feature tables.", no_args_is_help=True)
models_app = typer.Typer(help="Model registry.", no_args_is_help=True)
thresholds_app = typer.Typer(help="Decision layer thresholds.", no_args_is_help=True)
contracts_app = typer.Typer(help="Contracts and JSON Schema.", no_args_is_help=True)
storage_app = typer.Typer(help="Service stores (files or Postgres).", no_args_is_help=True)
sources_app = typer.Typer(help="External sources: bank database export.", no_args_is_help=True)
bank_app = typer.Typer(help="Bank database: serving customer history (TI_BANK_URL, TI_BANK_KEY).",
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
    """Known errors → one line to stderr and code 1, no traceback."""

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
        except NotReady as exc:  # no release models loaded: no decisions
            typer.echo(f"Error: decisions are not being made — {exc}", err=True)
            raise typer.Exit(code=1)
        except DatasetRejected as exc:
            _print(exc.report)
            typer.echo("Error: data rejected by checks (see report above)", err=True)
            raise typer.Exit(code=1)
        except (RegistryError, ContractMismatch, TrainingDataError, ValueError, FileNotFoundError,
                RuntimeError, ValidationError) as exc:
            typer.echo(f"Error: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(code=1)

    return wrapper  # type: ignore[return-value]


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose process log")) -> None:
    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


# --- datasets / features ----------------------------------------------------


@datasets_app.command("commit")
@_errors
def datasets_commit(
    src_dir: Path = typer.Argument(..., exists=True, file_okay=False),
    purpose: str = typer.Option(..., "--purpose",
                                help="Contour, required: training (training, thresholds, monitoring) "
                                     "or serving (decision engine history)"),
) -> None:
    """Check → dataset version in the --purpose contour; prints the id and the report."""
    from ti.api.pipeline import run_commit
    from ti.contracts import DatasetPurpose

    try:
        p = DatasetPurpose(purpose.upper())
    except ValueError:
        raise typer.BadParameter("training or serving", param_hint="--purpose") from None
    _print(run_commit(src_dir, _settings(), purpose=p))


@datasets_app.command("list")
def datasets_list() -> None:
    """Dataset versions."""
    from ti import datasets

    _print(datasets.list_datasets(paths.datasets_root(_settings().data_root)))


@datasets_app.command("export-serving")
@_errors
def datasets_export_serving(
    out_dir: Path = typer.Argument(..., file_okay=False),
    as_of: datetime | None = typer.Option(None, "--as-of", help="Moment the labels are taken at (default: now)."),
    maturation_days: int | None = typer.Option(None, "--maturation-days", min=1,
                                               help="Maturation period in days (default: 30, as in training)."),
    cancelled_after_warning: str | None = typer.Option(
        None, "--cancelled-after-warning",
        help="EXCLUDE | PROBABLE_FRAUD (default: the retraining policy's cancelled_after_warning)."),
) -> None:
    """Serving history (SERVING + serving labels, outcomes, decisions) → upload directory labelled by the
    feedback rules, with the holdout mark. Nothing reaches training automatically: review the directory
    (harvest_report.json) and commit it: `ti datasets commit <dir> --purpose training`."""
    from ti.api.serving_export import export_serving

    _print(export_serving(_settings(), out_dir, as_of=as_of, maturation_days=maturation_days,
                          cancelled_after_warning=cancelled_after_warning))


@features_app.command("build")
@_errors
def features_build(
    dataset: str = typer.Option(..., "--dataset"),
    for_: FeatureSubject = typer.Option(..., "--for"),
) -> None:
    """Feature table for payments or accounts."""
    from ti.api.pipeline import run_features

    subject = SubjectType.PAYMENT if for_ == FeatureSubject.payments else SubjectType.ACCOUNT
    _print(run_features(dataset, subject, _settings()))


# --- train / models / thresholds -------------------------------------------


@app.command()
def train(dataset: str = typer.Option(..., "--dataset")) -> None:
    """3 → 1 → 2, report, draft thresholds, control cases."""
    from ti.api.pipeline import read_training_run, run_training

    s = _settings()
    try:
        _print(run_training(dataset, s))
    except Exception as exc:  # noqa: BLE001 - run status already written
        from ti.api.pipeline import storage

        runs = storage(s).training_runs.list()
        if runs:
            _print(read_training_run(runs[-1].run_id, s))
        typer.echo(f"Error: training failed: {type(exc).__name__}: {exc}", err=True)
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
    force: bool = typer.Option(False, "--force", help="Approve despite blocking failures (written to the registry)"),
    reason: str = typer.Option("", "--reason", help="Why approved (goes to registry history)"),
) -> None:
    """CANDIDATE → CHALLENGER (if checks and control cases pass; otherwise only with --force)."""
    from ti.api.pipeline import run_approve

    _print(run_approve(version, _settings(), actor=_actor(actor), force=force, reason=reason))


@models_app.command("promote")
@_errors
def models_promote(version: str, actor: str | None = typer.Option(None, "--actor")) -> None:
    """Release (the run's three models + thresholds) CHALLENGER → CHAMPION as a whole. If the release
    does not load, it is refused and the registry is unchanged (like HTTP 409)."""
    from ti.api.pipeline import run_promote

    change = run_promote(version, _settings(), actor=_actor(actor))
    _print({"entry": change.entry, "engine": change.engine.status if change.engine else None,
            "changed": change.engine is not None})


@models_app.command("rollback")
@_errors
def models_rollback(name: ModelName, actor: str | None = typer.Option(None, "--actor")) -> None:
    """Restore the previous release as a whole (three models + thresholds); full-mode check as in promote."""
    from ti.api.pipeline import run_rollback

    change = run_rollback(name, _settings(), actor=_actor(actor))
    _print({"entry": change.entry, "engine": change.engine.status if change.engine else None, "changed": True})


@models_app.command("score")
@_errors
def models_score(
    model: str = typer.Option(..., "--model", help="Model version, e.g. mule-0003"),
    features: str = typer.Option(..., "--features", help="feature table id (ft_NNNN) or path to its folder"),
    out: Path = typer.Option(..., "--out", dir_okay=False, help="Parquet: key, timestamp, score"),
) -> None:
    """Score a feature table with a model (including another dataset's); with labels, also metrics."""
    from ti import models as runner_mod
    from ti import training
    from ti.contracts import AS_OF_COLUMN, ContractMismatch, read_feature_table_manifest

    s = _settings()
    pkg = paths.model_package_dir(model, s.data_root)
    as_path = Path(features)
    table_dir = as_path if as_path.is_dir() else paths.feature_table_dir(features, s.data_root)
    if not table_dir.is_dir():
        raise FileNotFoundError(f"feature table not found: {features}")
    runner = runner_mod.load_model(pkg)  # package: feature_set_version == the current feature set
    table = read_feature_table_manifest(table_dir, expected_feature_set_version=runner.feature_set_version)
    want = SubjectType.ACCOUNT if runner.name == ModelName.MULE else SubjectType.PAYMENT
    if table.subject != want:
        raise ContractMismatch(f"{model}: needs a {want} table, but {table.feature_table_id} is {table.subject}")
    if runner.name == ModelName.FRAUD and table.mule_scores_from is None:
        typer.echo("Warning: the table has no mule_score (attach_mule_scores was not run); "
                   "payee_mule_score and sender_mule_score are empty", err=True)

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
def thresholds_fit(model: str = typer.Option(..., "--model", help="fraud model version, e.g. fraud-0001")) -> None:
    """Thresholds from budgets → draft decision configuration."""
    from ti.api.pipeline import run_fit_thresholds

    _print(run_fit_thresholds(model, _settings()))


# --- decide / monitor / bootstrap ------------------------------------------


@app.command()
@_errors
def decide(request: Path = typer.Option(..., "--request", exists=True, dir_okay=False)) -> None:
    """Decision for a PaymentRequest from a JSON file (current release). Models not loaded: error, exit code 1."""
    from ti.api.pipeline import DecisionEngine

    req = PaymentRequest.model_validate_json(request.read_text(encoding="utf-8"))
    engine = DecisionEngine.load(_settings())
    _print(engine.decide(req))


@app.command()
def monitor() -> None:
    """Summary of the decision journal and labels."""
    from ti.api.pipeline import run_monitor

    _print(run_monitor(_settings()))


@app.command()
@_errors
def bootstrap(
    src_dir: Path = typer.Argument(..., exists=True, file_okay=False, help="Directory with upload files"),
    force: bool = typer.Option(False, "--force", help="Approve despite blocking failures (written to the registry)"),
    actor: str | None = typer.Option(None, "--actor"),
    serving: bool = typer.Option(True, "--serving/--no-serving",
                                 help="Also load the directory into the serving contour (customer history). --no-serving: "
                                      "training only; history will come from the bank database (`ti sources bank init`)"),
) -> None:
    """Commit the directory twice (TRAINING and SERVING) → features → training 3 → 1 → 2 → thresholds →
    control cases → approve → promote."""
    from ti.api.pipeline import run_bootstrap

    res = run_bootstrap(src_dir, _settings(), actor=_actor(actor), force=force, serving=serving)
    _print(res)
    if serving:
        typer.echo(f"Directory loaded into both contours: {res.dataset_id} is TRAINING (training, thresholds, monitoring), "
                   f"{res.serving_dataset_id} is SERVING (decision engine history).", err=True)
    else:
        typer.echo(f"Directory loaded into the training contour only: {res.dataset_id}. Customer history is empty; "
                   "load it from the bank database (`ti sources bank init`) or `ti datasets commit --purpose serving`.",
                   err=True)
    for note in res.notes:
        typer.echo(note, err=True)
    if res.stopped:
        typer.echo(f"Stopped: {res.stopped}", err=True)
        raise typer.Exit(code=2)
    from ti.api.pipeline import mode_notice

    if res.service_mode is not None and (notice := mode_notice(res.service_mode)) is not None:
        typer.echo(notice, err=True)


@app.command()
def serve(host: str = typer.Option("127.0.0.1", "--host"), port: int = typer.Option(8000, "--port")) -> None:
    """uvicorn ti.api:app"""
    import uvicorn

    uvicorn.run("ti.api:app", host=host, port=port)


@storage_app.command("migrate")
@_errors
def storage_migrate() -> None:
    """Postgres schema (migrations) and transfer of file data from TI_DATA_DIR to TI_DATABASE_URL.
    Repeatable: only what is not yet in the database is transferred."""
    from ti.storage import copy_storage, open_files, open_postgres

    s = _settings()
    if not s.database_url:
        typer.echo("Error: TI_DATABASE_URL is not set; nowhere to migrate to", err=True)
        raise typer.Exit(code=1)
    s.validate()  # without TI_IBAN_HASH_KEY the old journal's plain IBANs cannot be hashed with the same key
    dst = open_postgres(s.database_url)
    try:
        # old journal records with a plain IBAN are hashed with the service key before going into the database
        copied = copy_storage(open_files(s.data_root), dst, iban_hash_key=s.iban_hash_key)
        _print({"from": str(s.data_root), "to": "postgres", "copied": copied})
        if isinstance(copied.get("audit"), str):
            typer.echo(f"Warning: audit from files was not migrated ({copied['audit']}). Migrate data before "
                       "the first service start on Postgres: the hash chain cannot be prepended to.", err=True)
    finally:
        dst.close()


# --- sources ------------------------------------------------------------------


def _source_errors(fn: F) -> F:
    """Adapter errors (texts already free of secrets and IBANs) → one line to stderr, code 1."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        from ti.sources.bank import BankError

        try:
            return fn(*args, **kwargs)
        except BankError as exc:
            typer.echo(f"Error: {type(exc).__name__}: {exc}", err=True)
            raise typer.Exit(code=1)

    return wrapper  # type: ignore[return-value]


@bank_app.command("init")
@_errors
@_source_errors
def sources_bank_init() -> None:
    """Fetch the bank database (TI_BANK_URL, key TI_BANK_KEY) → SERVING upload → commit. If the same export is
    already loaded: UNCHANGED, no new version. A running service picks up the new version itself (release check)."""
    from ti.api.routes.sources_bank import _settings as bank_settings
    from ti.api.routes.sources_bank import init_from_bank
    from ti.sources import bank

    _print(init_from_bank(_settings(), bank.BankClient(bank_settings())))


@contracts_app.command("export")
def contracts_export(out: Path = typer.Option(DEFAULT_SCHEMAS_DIR, "--out")) -> None:
    """Regenerate contracts/schemas/*.json from the pydantic models."""
    from ti.contracts.schema_export import export_json_schemas

    for p in export_json_schemas(out):
        typer.echo(str(p))


if __name__ == "__main__":  # pragma: no cover
    app()
