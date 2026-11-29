"""Сквозной прогон стенда через процесс сервиса: механика и формат отчёта, не качество.

train = образец; test = образец, образец без платежей, образец без меток счетов.
TI_DATA_DIR прогонов — в datalab/data/runs/evalrun-test-*, удаляются после теста.
"""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

import pandas as pd
import pytest

from datalab.evalrun import run_eval

DATALAB = Path(__file__).resolve().parents[2]
FIXTURE = DATALAB.parent / "tests" / "fixtures" / "upload"


def _copy(dst: Path) -> Path:
    shutil.copytree(FIXTURE, dst)
    return dst


def _no_payments(dst: Path) -> Path:
    """Только счета и проводки: платежи, сессии, решения пустые; метки — только счетов."""
    d = _copy(dst)
    (d / "control_cases.json").unlink()
    for e in ("payments", "sessions", "decisions"):
        df = pd.read_parquet(d / f"{e}.parquet")
        df.iloc[0:0].to_parquet(d / f"{e}.parquet", index=False)
    lab = pd.read_parquet(d / "labels.parquet")
    lab[lab["subject_type"] == "ACCOUNT"].to_parquet(d / "labels.parquet", index=False)
    return d


def _no_account_labels(dst: Path) -> Path:
    d = _copy(dst)
    lab = pd.read_parquet(d / "labels.parquet")
    lab[lab["subject_type"] != "ACCOUNT"].to_parquet(d / "labels.parquet", index=False)
    return d


@pytest.fixture()
def work() -> Path:
    w = DATALAB / "data" / "runs" / f"evalrun-test-{uuid.uuid4().hex[:8]}"
    yield w
    shutil.rmtree(w, ignore_errors=True)


def test_run_eval_end_to_end(work: Path, tmp_path: Path) -> None:
    nopay = _no_payments(tmp_path / "nopay")
    nolab = _no_account_labels(tmp_path / "noacclab")
    out = work / "out"
    rep = run_eval(FIXTURE, {"fixture": FIXTURE, "nopay": nopay, "noacclab": nolab}, out, work_dir=work)

    # файлы отчёта
    js = json.loads((out / "report.json").read_text(encoding="utf-8"))
    md = (out / "report.md").read_text(encoding="utf-8")
    assert js["summary"] and set(js["tests"]) == {"fixture", "nopay", "noacclab"}
    assert "## Сводка: train vs test" in md and "## Тест: nopay" in md

    # обучение: образец останавливается на approve → принудительный выпуск помечен
    tr = rep["train"]
    assert tr["forced"] is True and tr["blocking_failures"]
    assert "**ВНИМАНИЕ" in md
    assert set(tr["models"]) == {"mule", "fraud", "scam_type"}

    # образец: все платежи прошли через /v1/decision, журнал совпал с ответами, скорер совпал с сервисом
    fx = rep["tests"]["fixture"]
    assert fx["same_as_train"] is True and "error" not in fx
    rp = fx["replay"]
    assert rp["requests"] == rp["answered"] == rp["journal_records"] == 37 and rp["errors"] == 0
    assert rp["response_vs_journal_mismatch"] == 0 and rp["degraded_decisions"] == 0
    assert fx["scorer_check"]["max_abs_diff"] < 1e-9
    fm = fx["fraud_model"]["labels"]
    assert fm["n"] == fx["labels"]["classes"]["fraud"] + fx["labels"]["classes"]["honest"] - fm["excluded_without_score"]
    dl = fx["decision_layer"]["labels"]
    assert sum(dl["all_payments"]["counts"].values()) == 37
    assert dl["fraud"]["payments"] == fx["labels"]["classes"]["fraud"]
    assert fx["mule_model"]["account_level"]["n"] > 0
    pay = pd.read_parquet(fx["payments_file"])
    assert len(pay) == 37 and pay["decision"].notna().all()

    # без платежей: разделы платежей — «нет данных», модель 3 посчитана
    npy = rep["tests"]["nopay"]
    assert "error" not in npy, npy.get("error")
    for k in ("fraud_model", "decision_layer", "scam_type_model"):
        assert npy[k]["status"] == "нет данных"
    assert npy["mule_model"]["labels"]["MULE"] >= 1 and npy["mule_model"]["account_level"]["n"] > 0

    # без меток счетов: метрики модели 3 — «нет данных», рекомендации есть; платежи посчитаны
    nl = rep["tests"]["noacclab"]
    assert "error" not in nl, nl.get("error")
    ml = nl["mule_model"]
    # MULE может быть выведен сервисом из меток FRAUD; если меток нет совсем — «нет данных»
    if ml["labels"]["MULE"] + ml["labels"]["NOT_MULE"] == 0:
        assert ml["snapshot_level"]["status"] == "нет данных"
    assert ml["recommended_actions"]["by_label"]
    assert nl["replay"]["answered"] == 37
