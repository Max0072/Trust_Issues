"""Генерация contracts/schemas/*.json из pydantic-моделей (`ti contracts export`)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from ti.contracts import artifacts as A
from ti.contracts import service as S
from ti.contracts.decision_api import Decision, PaymentRequest
from ti.contracts.entities import entity_specs_as_dict
from ti.contracts.features import ACCOUNT_FEATURES, FEATURE_SET_VERSION, PAYMENT_FEATURES
from ti.contracts.reasons import REASON_CATALOG
from ti.contracts.versions import ARTIFACT_SCHEMA_VERSIONS

# Файл → модель. Шесть артефактов + вход/выход /v1/decision + служебные.
SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "dataset_manifest.json": A.DatasetManifest,
    "validation_report.json": A.ValidationReport,
    "control_cases.json": A.ControlCaseSet,
    "feature_table_manifest.json": A.FeatureTableManifest,
    "model_package_manifest.json": A.ModelPackageManifest,
    "model_calibrator.json": A.Calibrator,
    "model_report.json": A.TrainingReport,
    "decision_config.json": A.DecisionConfig,
    "decision_record.json": A.DecisionRecord,
    "label_batch.json": A.LabelBatch,
    "payment_request.json": PaymentRequest,
    "decision.json": Decision,
    "registry_state.json": S.RegistryState,
    "training_run.json": S.TrainingRun,
    "mule_alert.json": S.MuleAlert,
    "monitoring_summary.json": S.MonitoringSummary,
}


def _dump(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def export_json_schemas(out_dir: Path) -> list[Path]:
    """Пересоздать все схемы в ``out_dir``. Возвращает список записанных файлов."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for fname, model in SCHEMA_MODELS.items():
        schema = model.model_json_schema(by_alias=True, mode="serialization")
        p = out_dir / fname
        _dump(p, schema)
        written.append(p)
    extras = {
        "entities_upload.json": {"form": "upload", "entities": entity_specs_as_dict(stored=False)},
        "entities_stored.json": {"form": "stored", "entities": entity_specs_as_dict(stored=True)},
        "feature_registry.json": {
            "feature_set_version": FEATURE_SET_VERSION,
            "payment": [f.model_dump(mode="json") for f in PAYMENT_FEATURES],
            "account": [f.model_dump(mode="json") for f in ACCOUNT_FEATURES],
        },
        "reason_codes.json": {code.value: t.model_dump(mode="json") for code, t in REASON_CATALOG.items()},
        "versions.json": {"artifacts": ARTIFACT_SCHEMA_VERSIONS, "feature_set_version": FEATURE_SET_VERSION},
    }
    for fname, obj in extras.items():
        p = out_dir / fname
        _dump(p, obj)
        written.append(p)
    return written
