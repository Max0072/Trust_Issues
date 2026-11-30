"""Стенд оценки: обучить сервис на одном наборе и измерить его на других, которых он не видел.

Что делает ``run_eval`` (и ``python -m datalab.evalrun``):

1. **Обучение.** Отдельный ``TI_DATA_DIR`` (``<work>/train``): ``ti bootstrap <train>``. Если
   approve остановлен блокирующими проверками (код 2), провалы записываются в отчёт, а модели
   одобряются ``ti models approve --force`` и выпускаются ``ti models promote`` — отчёт помечает
   это как принудительный выпуск.
2. **Тестовый набор** — свой ``TI_DATA_DIR`` (``<work>/test-<имя>``): в него копируется только
   выпуск (реестр, пакеты моделей, конфигурации решений), данные train не копируются;
   ``ti datasets commit <test>`` делает тестовый набор единственной версией датасета.
   Переобучения нет.

   *Платежи — поток ``POST /v1/serving/decisions``* (ближе всего к живой работе). Поднимается
   ``ti serve``; по каждому платежу набора в порядке ``requested_at`` отправляется
   ``PaymentRequest`` (платёж + его сессия из ``sessions``). Ответы и журнал решений
   (``decisions/*.jsonl``: признаки, оценки моделей 1 и 2, holdout) — источник всех метрик
   модели 1, модели 2 и слоя решений. Признаки онлайн-хранилища считаются на момент
   ``requested_at`` (в SQL сервиса строка видна при ``known_at <= t``) только по истории
   тестового набора; метки получателя (watchlist) — тоже на момент платежа.

   Чем это отличается от живого потока:
   - хранилище сразу содержит весь набор, а не наполняется событиями по ходу (видимость
     ограничивает ``known_at``, поэтому будущего признаки не видят);
   - ``payee_mule_score`` / ``sender_mule_score`` сервис считает **один раз при старте** по
     снимку счетов на текущее время часов (как живой сервис после перезапуска). Для
     исторического набора это не момент платежа: снимок позже платежа (утечка будущего) и
     окна «24/48 ч» относительно сегодняшнего дня. Поэтому модель 1 дополнительно
     пересчитывается тем же пакетом с mule_score на момент платежа (максимум оценок
     модели 3 по снимкам счёта в (t − 24 ч, t], как при обучении) — раздел ``fraud_model_pit_mule``;
     слой решений на этих оценках не перезапускается;
   - ответы клиента на вопросы, таймеры паузы и разбор аналитиком не симулируются: метрики
     считаются по первому решению.

   *Счета — таблица признаков + пакет модели 3.* ``ti features build --for accounts``
   (ежедневные снимки на полночь, на момент снимка) и оценка пакетом ``mule-NNNN`` из выпуска
   (``model.cbm`` + ``calibrator.json`` по контракту). Маршрута «оценить счета другого набора»
   в сервисе нет, поэтому оценка — по артефакту пакета; совпадение со скорером сервиса
   проверяется на модели 1 (``scorer_check``: пересчёт risk_score по признакам из журнала).
3. **Отчёт** ``report.json`` + ``report.md``: модель 1, слой решений, модель 2, модель 3 и
   сводка «train vs test». Метки — действующая строка (самый поздний ``known_at``) из
   ``labels`` версии тестового датасета (вместе с созреванием HONEST, которое делает
   сервис); ``transactions.fraud_label`` — второй вариант, если он связан с платежами.
   Нет платежей / меток / счетов — раздел «нет данных», а не падение.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ti.contracts import (
    AccountPolicy,
    DecisionRecord,
    ScamType,
    paths,
    read_decision_config,
    read_decision_log,
    read_training_report,
)

from datalab.evalrun import _data as D
from datalab.evalrun import _metrics as M
from datalab.evalrun._report import render_markdown, summary_rows
from datalab.evalrun._scoring import PackageScorer, score_account_table
from datalab.evalrun._service import ServiceError, Ti, copy_release, replay, serve

DATALAB_ROOT = Path(__file__).resolve().parents[3]
log = logging.getLogger("datalab.evalrun")


def default_work_dir(out: Path) -> Path:
    """Рабочая папка по умолчанию: новая временная (``$TMPDIR/ti-evalrun-<имя out>-*``). Прогоны — это
    полные TI_DATA_DIR сервиса (сотни МБ); в репозитории им не место."""
    return Path(tempfile.mkdtemp(prefix=f"ti-evalrun-{Path(out).name}-"))
NO_DATA = "no data"
ALERT_BUDGETS = (0.001, 0.01)


def _nodata(reason: str) -> dict[str, Any]:
    return {"status": NO_DATA, "reason": reason}


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, (datetime, pd.Timestamp)):
        return o.isoformat()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _clean(o: Any) -> Any:
    """NaN/inf → None по всему дереву (JSON без NaN)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


# ---------------------------------------------------------------------------
# Шаг 1: обучение
# ---------------------------------------------------------------------------


def train_release(train_dir: Path, ti: Ti) -> dict[str, Any]:
    """bootstrap → (при остановке) approve --force + promote. Итог: версии, провалы, метрики обучения."""
    rc, res, err = ti.run("bootstrap", str(train_dir), ok=(0, 2))
    if not isinstance(res, dict) or not res.get("run"):
        raise ServiceError(f"ti bootstrap returned no result: {err.strip()[-1000:]}")
    models: dict[str, str] = dict(res["run"]["models"])
    blocking = {a["version"]: a["blocking_failures"] for a in res.get("approvals", []) if a.get("blocking_failures")}
    forced = rc == 2
    if forced:
        for name in ("mule", "fraud", "scam_type"):
            ti.run("models", "approve", models[name], "--force", "--reason", "datalab.evalrun: evaluation despite failures")
        for name in ("mule", "fraud", "scam_type"):
            ti.run("models", "promote", models[name])
    reg = json.loads((ti.data_dir / "registry" / "registry.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "dataset_id": res.get("dataset_id"),
        "models": models,
        "decision_config_version": reg.get("active_decision_config"),
        "forced": forced,
        "stopped": res.get("stopped"),
        "blocking_failures": blocking,
        "warnings": res["run"].get("warnings", []),
        "control_cases": res.get("control_cases", []),
        "timings_s": res.get("timings_s", {}),
        "training_reports": {},
    }
    for name, v in models.items():
        rep = read_training_report(paths.model_package_dir(v, ti.data_dir))
        out["training_reports"][name] = {
            "splits": {k: s.model_dump(mode="json", by_alias=True) for k, s in rep.splits.items()},
            "metrics": {k: m.model_dump(mode="json") for k, m in rep.metrics.items()},
            "checks_failed": [c.check_id for c in rep.checks if not c.passed],
        }
    if out["decision_config_version"]:
        cfg = read_decision_config(paths.decision_config_path(out["decision_config_version"], ti.data_dir))
        out["threshold_fit"] = cfg.fit_report.model_dump(mode="json") if cfg.fit_report else None
    return out


# ---------------------------------------------------------------------------
# Шаг 2: тестовый набор
# ---------------------------------------------------------------------------


def _records_frame(records: list[DecisionRecord]) -> pd.DataFrame:
    rows = []
    for r in records:
        if r.event_type.value != "DECISION":
            continue
        rows.append({
            "payment_id": r.payment_id,
            "customer_id": r.request.customer_id,
            "debtor_account_id": r.request.debtor_account_id,
            "payee_account_id": r.facts.payee_account_id,
            "requested_at": pd.Timestamp(r.request.requested_at).tz_convert("UTC"),
            "decision": r.decision.decision.value,
            "model_action": r.model_action.value if r.model_action else None,
            "holdout": r.holdout,
            "override": r.decision.override.value if r.decision.override else None,
            "segment": r.segment,
            "risk": r.fraud.probability if r.fraud is not None else None,
            "scam_pred": r.scam_type.top_class if r.scam_type is not None else None,
            "amount_eur": r.facts.amount_eur,
            "degraded": r.degraded,
            "features": r.features,
        })
    df = pd.DataFrame(rows)
    # Повтор платежа в журнале (не должен быть) — берём последнее решение.
    return df.drop_duplicates("payment_id", keep="last") if not df.empty else df


def _pit_mule(df: pd.DataFrame, snaps: pd.DataFrame, col: str) -> pd.Series:
    """mule_score счёта ``col`` на момент платежа: последний снимок в (t − 24 ч, t] (снимки — полночь, так что он один)."""
    left = df[["payment_id", col, "requested_at"]].rename(columns={col: "account_id"}).copy()
    left["requested_at"] = left["requested_at"].astype("datetime64[us, UTC]")
    has = left["account_id"].notna()
    out = pd.Series(np.nan, index=df.index)
    if not has.any() or snaps.empty:
        return out
    l2 = left[has].sort_values("requested_at")
    r = snaps[["account_id", "as_of", "mule_score"]].copy()
    r["as_of"] = pd.to_datetime(r["as_of"], utc=True).astype("datetime64[us, UTC]")
    r = r.sort_values("as_of")
    m = pd.merge_asof(l2, r, left_on="requested_at", right_on="as_of", by="account_id",
                      direction="backward", tolerance=pd.Timedelta(hours=24))
    m.loc[m["as_of"] <= m["requested_at"] - pd.Timedelta(hours=24), "mule_score"] = np.nan
    out.loc[l2.index] = m["mule_score"].to_numpy()
    return out


def _fraud_eval(sub: pd.DataFrame, cls_col: str, risk_col: str) -> dict[str, Any]:
    ev = sub[sub[cls_col].isin(["fraud", "honest"]) & sub[risk_col].notna()]
    if ev.empty:
        return _nodata("no payments with a FRAUD/HONEST label and a model 1 score")
    res = M.binary_metrics((ev[cls_col] == "fraud").astype(int).to_numpy(), ev[risk_col].astype(float).to_numpy())
    res["excluded_without_score"] = int((sub[cls_col].isin(["fraud", "honest"]) & sub[risk_col].isna()).sum())
    return res


def _scam_eval(sub: pd.DataFrame, cls_col: str, scheme_col: str) -> dict[str, Any]:
    classes = [s.value for s in ScamType]
    ev = sub[(sub[cls_col] == "fraud") & sub[scheme_col].isin(classes) & sub["scam_pred"].notna()]
    if ev.empty:
        return _nodata("no fraud payments with a known scheme type and a model 2 score")
    return M.multiclass_metrics(ev[scheme_col].tolist(), ev["scam_pred"].tolist(), classes)


def _decision_eval(sub: pd.DataFrame, cls_col: str, scheme_col: str, case_col: str) -> dict[str, Any]:
    if not sub[cls_col].isin(["fraud", "honest"]).any():
        return {**_nodata("no payments with a FRAUD/HONEST label"), "all_payments": M.action_shares(sub["decision"])}
    frame = sub.rename(columns={cls_col: "cls_", scheme_col: "scheme_", case_col: "case_"})[
        ["payment_id", "customer_id", "requested_at", "decision", "amount_eur", "cls_", "scheme_", "case_",
         "vulnerable", "customer_type"]
    ].rename(columns={"cls_": "cls", "scheme_": "scheme", "case_": "case_id"})
    out = M.decision_metrics(frame)
    hold = sub[sub["holdout"]]
    out["holdout"] = {"payments": int(len(hold)), "fraud_payments": int((hold[cls_col] == "fraud").sum())}
    return out


def eval_payments(test_dir: Path, ti: Ti, dataset_dir: Path, snaps: pd.DataFrame | None,
                  fraud_pkg: Path, eval_from: datetime | None) -> dict[str, Any]:
    """Поток /v1/serving/decisions по платежам набора → модель 1, модель 2, слой решений."""
    requests, skipped = D.build_requests(test_dir, eval_from)
    if not requests:
        reason = "no payments in the dataset" if not skipped else f"no payments to build a request from: {skipped}"
        nd = _nodata(reason)
        return {"replay": {"requests": 0, "skipped": skipped}, "fraud_model": nd, "decision_layer": nd,
                "scam_type_model": nd, "fraud_model_pit_mule": nd, "truth": nd}

    with serve(ti) as (client, health):
        if not (health.get("ready") is True or health.get("mode") == "full"):  # c33c13b: ready вместо mode
            nd = _nodata(f"service not ready: {health.get('reason') or health.get('degraded_reason')}")
            return {"replay": {"requests": len(requests), "health": health}, "fraud_model": nd,
                    "decision_layer": nd, "scam_type_model": nd, "fraud_model_pit_mule": nd}
        rep = replay(client, requests)
    log_dir = paths.decision_log_dir(ti.data_dir)
    recs = read_decision_log(log_dir) if log_dir.exists() else []
    df = _records_frame(recs)
    replay_info = {
        "requests": len(requests), "skipped": skipped, "answered": len(rep["responses"]), "errors": len(rep["errors"]),
        "error_examples": rep["errors"][:5], "seconds": rep["seconds"], "per_second": rep["per_second"],
        "latency_ms_p50": rep["latency_ms_p50"], "latency_ms_p99": rep["latency_ms_p99"],
        "startup_seconds": health.get("startup_seconds"), "dataset_id_in_service": health.get("dataset_id"),
        "models": health.get("models"), "decision_config_version": health.get("decision_config_version"),
        "journal_records": int(len(df)),
        "degraded_decisions": int(df["degraded"].sum()) if not df.empty else 0,
    }
    if df.empty:
        nd = _nodata("decision journal is empty")
        return {"replay": replay_info, "fraud_model": nd, "decision_layer": nd, "scam_type_model": nd,
                "fraud_model_pit_mule": nd}
    # Сверка: ответ HTTP и журнал — одно и то же решение.
    journal = dict(zip(df["payment_id"], df["decision"]))
    replay_info["response_vs_journal_mismatch"] = sum(
        1 for pid, body in rep["responses"].items() if journal.get(pid) != body.get("decision"))

    # Метки, правда, атрибуты клиентов
    labels = D.payment_label_frame(D.dataset_labels(dataset_dir))
    df = df.merge(labels, on="payment_id", how="left")
    df["cls"] = df["cls"].fillna("unknown")
    cust = D.customer_attributes(test_dir)
    df = df.merge(cust, on="customer_id", how="left")
    truth = D.truth_frame(test_dir)
    label_counts = {str(k): int(v) for k, v in df["cls"].value_counts().items()}
    sources = {str(k): int(v) for k, v in df["label_source"].value_counts().items()}

    out: dict[str, Any] = {"replay": replay_info,
                           "labels": {"source": "dataset version labels (current row, with maturity)",
                                      "classes": label_counts, "label_sources": sources}}
    out["fraud_model"] = {"labels": _fraud_eval(df, "cls", "risk")}
    out["scam_type_model"] = {"labels": _scam_eval(df, "cls", "scheme")}
    out["decision_layer"] = {"labels": _decision_eval(df, "cls", "scheme", "case_id")}
    if truth is not None:
        df = df.merge(truth, on="payment_id", how="left")
        df["truth_cls"] = df["truth_cls"].fillna("unknown")
        # Вывод дропов по меткам — не жертва и в правде.
        df.loc[df["cls"] == "mule_withdrawal", "truth_cls"] = "mule_withdrawal"
        df["truth_case"] = df["case_id"].where(df["case_id"].notna(),
                                               df["customer_id"].astype(str) + ":" + df["truth_scheme"].fillna(""))
        both = df[df["cls"].isin(["fraud", "honest"]) & df["truth_cls"].isin(["fraud", "honest"])]
        out["truth"] = {"source": "transactions.fraud_label via payments.transaction_id",
                        "classes": {str(k): int(v) for k, v in df["truth_cls"].value_counts().items()},
                        "disagree_with_labels": int((both["cls"] != both["truth_cls"]).sum()),
                        "linked_payments": int(df["truth_label"].notna().sum())}
        out["fraud_model"]["truth"] = _fraud_eval(df, "truth_cls", "risk")
        out["scam_type_model"]["truth"] = _scam_eval(df, "truth_cls", "truth_scheme")
        out["decision_layer"]["truth"] = _decision_eval(df, "truth_cls", "truth_scheme", "truth_case")
    else:
        out["truth"] = _nodata("no transactions.fraud_label linked to payments (payments.transaction_id)")

    # Сверка скорера с сервисом и модель 1 с mule_score на момент платежа
    scorer = PackageScorer(fraud_pkg)
    scored = df[df["risk"].notna()]
    if not scored.empty:
        feats = pd.DataFrame(list(scored["features"]), index=scored.index)
        mine = scorer.score(feats)
        out["scorer_check"] = {"rows": int(len(scored)),
                               "max_abs_diff": float(np.max(np.abs(mine - scored["risk"].to_numpy(float))))}
        if snaps is not None and not snaps.empty:
            payee = _pit_mule(scored, snaps, "payee_account_id")
            sender = _pit_mule(scored, snaps, "debtor_account_id")
            logged_p = pd.to_numeric(feats.get("payee_mule_score"), errors="coerce")
            logged_s = pd.to_numeric(feats.get("sender_mule_score"), errors="coerce")

            def differs(a: pd.Series, b: pd.Series) -> int:
                return int(((a - b).abs() > 1e-9).sum() + (a.isna() != b.isna()).sum())

            feats_pit = feats.copy()
            feats_pit["payee_mule_score"] = payee.to_numpy()
            feats_pit["sender_mule_score"] = sender.to_numpy()
            df.loc[scored.index, "risk_pit"] = scorer.score(feats_pit)
            out["fraud_model_pit_mule"] = {
                "payee_mule_score_differs": differs(logged_p, payee),
                "sender_mule_score_differs": differs(logged_s, sender),
                "labels": _fraud_eval(df, "cls", "risk_pit"),
            }
            if truth is not None:
                out["fraud_model_pit_mule"]["truth"] = _fraud_eval(df, "truth_cls", "risk_pit")
        else:
            out["fraud_model_pit_mule"] = _nodata("no account snapshots for mule_score at payment time")
    else:
        out["scorer_check"] = _nodata("no payment was scored by model 1")
        out["fraud_model_pit_mule"] = _nodata("no payment was scored by model 1")
    keep = ["payment_id", "customer_id", "requested_at", "decision", "model_action", "holdout", "override",
            "segment", "risk", "risk_pit", "scam_pred", "amount_eur", "label", "cls", "scheme", "case_id",
            "truth_label", "truth_cls", "vulnerable", "customer_type"]
    out["_payments"] = df[[c for c in keep if c in df.columns]]
    return out


def eval_accounts(ti: Ti, dataset_id: str, mule_pkg: Path, policy: AccountPolicy) -> tuple[dict[str, Any], pd.DataFrame | None]:
    """Таблица признаков счетов набора → модель 3: снимки, счета, алерты на бюджет, рекомендации."""
    t0 = time.perf_counter()
    man = ti.features(dataset_id, "accounts")
    if not man or not man.get("rows"):
        return _nodata("no accounts in the dataset"), None
    table_dir = paths.feature_table_dir(man["feature_table_id"], ti.data_dir)
    scorer = PackageScorer(mule_pkg)
    snaps = score_account_table(table_dir, scorer, ["account_id", "as_of", "label", "label_derived", "label_known_at"])
    snaps["as_of"] = pd.to_datetime(snaps["as_of"], utc=True)
    out: dict[str, Any] = {"feature_table_id": man["feature_table_id"], "snapshots": int(len(snaps)),
                           "accounts": int(snaps["account_id"].nunique()),
                           "seconds_scoring": round(time.perf_counter() - t0, 3)}
    lab = snaps["label"].astype(object)
    labelled = snaps[lab.isin(["MULE", "NOT_MULE"])]
    acc_lab = labelled.drop_duplicates("account_id")
    out["labels"] = {
        "source": "label from the service feature table (current account label at end of data, plus those derived from FRAUD)",
        "MULE": int((acc_lab["label"] == "MULE").sum()), "NOT_MULE": int((acc_lab["label"] == "NOT_MULE").sum()),
        "MULE_derived": int(((acc_lab["label"] == "MULE") & acc_lab["label_derived"].astype(bool)).sum()),
        "unlabelled_accounts": int(out["accounts"] - len(acc_lab)),
    }
    if labelled.empty:
        out["snapshot_level"] = out["account_level"] = _nodata("no MULE/NOT_MULE account labels")
    else:
        out["snapshot_level"] = M.binary_metrics((labelled["label"] == "MULE").astype(int).to_numpy(),
                                                 labelled["mule_score"].to_numpy(float))
        # Счёт: максимум оценки по снимкам до того, как банк узнал метку.
        known = pd.to_datetime(labelled["label_known_at"], utc=True)
        before = labelled[known.isna() | (labelled["as_of"] < known)]
        acc = before.groupby("account_id").agg(score=("mule_score", "max"), label=("label", "first"))
        out["account_level"] = {"score": "max mule_score over snapshots with as_of < label_known_at",
                                "excluded_no_snapshot_before_label": int(len(acc_lab) - len(acc)),
                                **M.binary_metrics((acc["label"] == "MULE").astype(int).to_numpy(), acc["score"].to_numpy(float))}
        pos = acc.loc[acc["label"] == "MULE", "score"].to_numpy(float)
        neg = acc.loc[acc["label"] == "NOT_MULE", "score"].to_numpy(float)
        out["account_level"]["alerts"] = [M.alert_recall(pos, neg, b) for b in ALERT_BUDGETS]
    # Рекомендации сервиса на конец периода (последний снимок) по account_policy выпуска.
    last = snaps.sort_values("as_of").drop_duplicates("account_id", keep="last")
    ladder = sorted(policy.thresholds, key=lambda t: t.min, reverse=True)

    def action(s: float) -> str:
        for t in ladder:
            if s >= t.min:
                return t.action.value
        return "NONE"

    acts = last["mule_score"].map(action)
    grp = last["label"].astype(object).where(last["label"].isin(["MULE", "NOT_MULE"]), "unlabelled")
    out["recommended_actions"] = {
        "as_of": last["as_of"].max().isoformat() if len(last) else None,
        "policy": [{"min": t.min, "action": t.action.value} for t in ladder],
        "by_label": {str(g): {str(a): int(n) for a, n in s.value_counts().items()} for g, s in acts.groupby(grp)},
    }
    return out, snaps


def evaluate_test(name: str, test_dir: Path, train_data_dir: Path, work: Path, release: dict[str, Any],
                  eval_from: datetime | None) -> dict[str, Any]:
    eval_dir = work / f"test-{name}"
    copy_release(train_data_dir, eval_dir)
    ti = Ti(eval_dir)
    t0 = time.perf_counter()
    out: dict[str, Any] = {"upload_dir": str(test_dir), "data_dir": str(eval_dir)}
    try:
        rep = ti.commit(test_dir)
    except ServiceError as exc:
        out["error"] = f"commit failed: {exc}"
        return out
    ds = rep["dataset_id"]
    out["dataset_id"] = ds
    out["dataset_warnings"] = sum(len(e.get("warnings", [])) for e in rep.get("entities", {}).values())
    out["entities"] = {k: e.get("rows") for k, e in rep.get("entities", {}).items()}
    dataset_dir = paths.dataset_dir(ds, eval_dir)
    models = release["models"]
    cfg = read_decision_config(paths.decision_config_path(release["decision_config_version"], eval_dir))
    snaps = None
    try:
        out["mule_model"], snaps = eval_accounts(ti, ds, paths.model_package_dir(models["mule"], eval_dir), cfg.account_policy)
    except ServiceError as exc:
        out["mule_model"] = _nodata(f"account feature table not built: {exc}")
    pay = eval_payments(test_dir, ti, dataset_dir, snaps, paths.model_package_dir(models["fraud"], eval_dir), eval_from)
    out["_payments"] = pay.pop("_payments", None)
    out.update(pay)
    out["commands"] = ti.log
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


# ---------------------------------------------------------------------------
# Вход
# ---------------------------------------------------------------------------


def run_eval(
    train: Path,
    tests: Mapping[str, Path],
    out: Path,
    *,
    work_dir: Path | None = None,
    eval_from: datetime | None = None,
) -> dict[str, Any]:
    """Обучить сервис на ``train`` и оценить на каждом ``tests[name]``; отчёт в ``out``.

    ``work_dir`` — где лежат TI_DATA_DIR прогонов (по умолчанию — новая временная папка
    ``$TMPDIR/ti-evalrun-*``, не внутри репозитория; путь — в ``report["work_dir"]``);
    ``eval_from`` — оценивать только платежи с ``requested_at >= eval_from`` (окно оценки).
    """
    train, out = Path(train).resolve(), Path(out).resolve()
    work = Path(work_dir).resolve() if work_dir else default_work_dir(out)
    work.mkdir(parents=True, exist_ok=True)
    log.info("evalrun: working TI_DATA_DIRs in %s", work)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    train_ti = Ti(work / "train")
    if train_ti.data_dir.exists():
        import shutil

        shutil.rmtree(train_ti.data_dir)
    train_ti.data_dir.mkdir(parents=True)
    release = train_release(train, train_ti)
    release.update(upload_dir=str(train), data_dir=str(train_ti.data_dir), commands=list(train_ti.log))

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": (__doc__ or "").strip(),
        "eval_from": eval_from.isoformat() if eval_from else None,
        "work_dir": str(work),
        "train": release,
        "tests": {},
    }
    for name, tdir in tests.items():
        tdir = Path(tdir).resolve()
        try:
            res = evaluate_test(name, tdir, train_ti.data_dir, work, release, eval_from)
        except Exception as exc:  # noqa: BLE001 - один набор не должен ронять весь отчёт
            res = {"upload_dir": str(tdir), "error": f"{type(exc).__name__}: {exc}"}
        res["same_as_train"] = tdir == train
        pay = res.pop("_payments", None)
        if isinstance(pay, pd.DataFrame) and not pay.empty:
            p = out / f"payments-{name}.parquet"
            pay.to_parquet(p, index=False)
            res["payments_file"] = str(p)
        report["tests"][name] = res
    report["summary"] = summary_rows(report)
    report["seconds_total"] = round(time.perf_counter() - t0, 3)
    report = _clean(json.loads(json.dumps(report, default=_json_default, ensure_ascii=False)))
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    return report


__all__ = ["run_eval", "train_release", "evaluate_test"]
