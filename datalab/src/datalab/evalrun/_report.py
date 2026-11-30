"""Сводка «train vs test» и report.md из report.json."""

from __future__ import annotations

from typing import Any, Callable

NO_DATA = "нет данных"


def _get(d: Any, *path: str) -> Any:
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _train_split(rep: dict[str, Any] | None) -> str | None:
    """Часть обучения для сравнения: test (последняя по времени), иначе valid."""
    if not rep:
        return None
    for s in ("test", "valid"):
        if _get(rep, "splits", s, "rows") and s in rep.get("metrics", {}):
            return s
    return None


def _train_metric(release: dict[str, Any], model: str, key: str) -> Any:
    rep = _get(release, "training_reports", model)
    s = _train_split(rep)
    if s is None:
        return None
    m = rep["metrics"][s]
    if key == "base_rate":
        return _get(m, "extra", "positive_rate")
    return m.get(key)


def _fit_share(release: dict[str, Any], key: str) -> Any:
    """Доля честных с действием по отчёту подбора порогов (in-sample train), взвешенно по сегментам."""
    segs = _get(release, "threshold_fit", "segments") or []
    n = sum(s.get("honest_payments") or 0 for s in segs)
    if not n:
        return None
    return sum((s.get(key) or 0) * (s.get("honest_payments") or 0) for s in segs) / n


# (раздел, метрика, train-значение, путь в test)
_ROWS: list[tuple[str, str, Callable[[dict[str, Any]], Any], tuple[str, ...]]] = [
    ("модель 1", "PR-AUC", lambda r: _train_metric(r, "fraud", "pr_auc"), ("fraud_model", "labels", "pr_auc")),
    ("модель 1", "ROC-AUC", lambda r: _train_metric(r, "fraud", "roc_auc"), ("fraud_model", "labels", "roc_auc")),
    ("модель 1", "log loss", lambda r: _train_metric(r, "fraud", "log_loss"), ("fraud_model", "labels", "log_loss")),
    ("модель 1", "Brier", lambda r: _train_metric(r, "fraud", "brier"), ("fraud_model", "labels", "brier")),
    ("модель 1", "ECE", lambda r: None, ("fraud_model", "labels", "ece")),
    ("модель 1", "базовая доля", lambda r: _train_metric(r, "fraud", "base_rate"), ("fraud_model", "labels", "base_rate")),
    ("модель 1", "PR-AUC, mule на момент платежа", lambda r: None, ("fraud_model_pit_mule", "labels", "pr_auc")),
    ("модель 2", "точность", lambda r: _train_metric(r, "scam_type", "accuracy"), ("scam_type_model", "labels", "accuracy")),
    ("модель 3", "PR-AUC (снимки)", lambda r: _train_metric(r, "mule", "pr_auc"), ("mule_model", "snapshot_level", "pr_auc")),
    ("модель 3", "log loss (снимки)", lambda r: _train_metric(r, "mule", "log_loss"), ("mule_model", "snapshot_level", "log_loss")),
    ("модель 3", "Brier (снимки)", lambda r: _train_metric(r, "mule", "brier"), ("mule_model", "snapshot_level", "brier")),
    ("модель 3", "базовая доля (снимки)", lambda r: _train_metric(r, "mule", "base_rate"), ("mule_model", "snapshot_level", "base_rate")),
    ("модель 3", "PR-AUC (счета)", lambda r: None, ("mule_model", "account_level", "pr_auc")),
    ("модель 3", "ROC-AUC (счета)", lambda r: None, ("mule_model", "account_level", "roc_auc")),
    ("решения", "recall по сумме (≥COOLING_OFF)", lambda r: None, ("decision_layer", "labels", "fraud", "recall_amount")),
    ("решения", "recall по случаям", lambda r: None, ("decision_layer", "labels", "fraud", "recall_cases")),
    ("решения", "честные: вмешательство (≥CHALLENGE)", lambda r: _fit_share(r, "challenge_or_above_share"),
     ("decision_layer", "labels", "honest", "intervention_share")),
    ("решения", "честные: пауза (≥COOLING_OFF)", lambda r: _fit_share(r, "cooling_off_or_above_share"),
     ("decision_layer", "labels", "honest", "pause_share")),
    ("решения", "честные клиенты с вмешательством", lambda r: None,
     ("decision_layer", "labels", "honest", "customers_intervention_share")),
]


def summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Сводная таблица: значение train (отчёт обучения: часть test/valid; трение — подбор порогов) и каждого test с разрывом."""
    rel = report["train"]
    out = []
    for section, metric, train_fn, path in _ROWS:
        tv = train_fn(rel)
        row: dict[str, Any] = {"section": section, "metric": metric, "train": tv, "tests": {}}
        for name, t in report["tests"].items():
            v = _get(t, *path)
            v = v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
            row["tests"][name] = {"value": v, "gap": (v - tv) if (v is not None and isinstance(tv, (int, float))) else None}
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _fmt(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 1000 else f"{v:,.0f}".replace(",", " ")
    return str(v)


def _table(head: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def _nd(block: Any) -> str | None:
    if not isinstance(block, dict):
        return f"_{NO_DATA}_"
    if block.get("status") == NO_DATA:
        return f"_{NO_DATA}: {block.get('reason')}_"
    return None


def _binary(title: str, b: Any) -> list[str]:
    out = [f"**{title}**", ""]
    nd = _nd(b)
    if nd:
        return out + [nd, ""]
    out.append(_table(["n", "положительных", "базовая доля", "PR-AUC", "ROC-AUC", "log loss", "Brier", "ECE"],
                      [[b["n"], b["positives"], b["base_rate"], b["pr_auc"], b["roc_auc"], b["log_loss"], b["brier"], b["ece"]]]))
    if b.get("calibration"):
        out += ["", "Калибровка (корзины по оценке):", "",
                _table(["корзина", "n", "положительных", "средняя оценка", "доля положительных"],
                       [[f"{c['bin_lo']:.1f}–{c['bin_hi']:.1f}", c["count"], c["positives"], c["mean_predicted"],
                         c["fraction_positive"]] for c in b["calibration"]])]
    return out + [""]


def _fraud_rows(blocks: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name, f in blocks.items():
        if _nd(f):
            rows.append([name, f.get("payments", 0), None, None, None, None, None, None, None])
            continue
        rows.append([name, f["payments"], f["amount_eur"], f["recall_amount"], f["challenge_amount_share"],
                     f["recall_payments"], f["cases"], f["recall_cases"], f["challenge_cases_share"]])
    return rows


def _honest_rows(blocks: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for name, h in blocks.items():
        if _nd(h):
            rows.append([name, 0, None, None, None, None, None])
            continue
        rows.append([name, h["payments"], h["intervention_share"], h["pause_share"], h["warn_share"], h["customers"],
                     h["customers_intervention_share"]])
    return rows


def _decisions(title: str, d: Any) -> list[str]:
    out = [f"**{title}**", ""]
    if isinstance(d, dict) and "all_payments" in d:
        a = d["all_payments"]
        out += ["Доля действий по всем решениям:", "",
                _table(["n", *a["counts"].keys()], [[a["n"], *[a["shares"][k] for k in a["counts"]]]]), ""]
    nd = _nd(d)
    if nd:
        return out + [nd, ""]
    out += ["Действия по классам меток:", "",
            _table(["класс", "ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD"],
                   [[c, *[v.get(k, 0) for k in ("ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD")]] for c, v in d["by_class"].items()]),
            "", "Мошенничество (защищён = COOLING_OFF и выше; CHALLENGE — отдельно, не засчитывается):", "",
            _table(["срез", "платежей", "сумма EUR", "recall по сумме", "CHALLENGE по сумме", "recall по платежам",
                    "случаев", "recall по случаям", "CHALLENGE по случаям"],
                   _fraud_rows({"всего": d["fraud"], "уязвимые (70+/ENHANCED)": d["fraud_vulnerable"],
                                **{f"схема {k}": v for k, v in d["fraud_by_scheme"].items()}})),
            "", "Честные (вмешательство = CHALLENGE и выше, пауза = COOLING_OFF и выше):", "",
            _table(["срез", "платежей", "вмешательство", "пауза", "WARN", "клиентов", "клиентов с вмешательством"],
                   _honest_rows({"всего": d["honest"], "уязвимые (70+/ENHANCED)": d["honest_vulnerable"],
                                 **{f"тип {k}": v for k, v in d["honest_by_customer_type"].items()}})),
            "", f"Holdout: {d['holdout']['payments']} платежей (мошеннических {d['holdout']['fraud_payments']}) — "
                "по ним действуют только жёсткие правила, они входят в метрики как ответил сервис.", ""]
    return out


def _scam(title: str, s: Any) -> list[str]:
    out = [f"**{title}**", ""]
    nd = _nd(s)
    if nd:
        return out + [nd, ""]
    cols = s["classes"]
    out += [f"Точность: {_fmt(s['accuracy'])} (n = {s['n']}). Матрица ошибок (строки — правда, столбцы — модель):", "",
            _table(["правда \\ модель", *cols], [[r, *[s["confusion"][r].get(c, 0) for c in cols]] for r in s["confusion"]]), ""]
    return out


def _mule(m: Any) -> list[str]:
    out = ["### Модель 3 (дропы)", ""]
    nd = _nd(m)
    if nd:
        return out + [nd, ""]
    lab = m["labels"]
    out += [f"Счетов {m['accounts']}, снимков {m['snapshots']} (таблица {m['feature_table_id']}). Метки: MULE {lab['MULE']} "
            f"(из них выведенных {lab['MULE_derived']}), NOT_MULE {lab['NOT_MULE']}, без метки {lab['unlabelled_accounts']}.", ""]
    out += _binary("По снимкам (как в отчёте обучения)", m["snapshot_level"])
    acc = m["account_level"]
    out += _binary("По счетам (max оценки до того, как стала известна метка)", acc)
    if not _nd(acc):
        out += ["Алерты на бюджет честных счетов:", "",
                _table(["бюджет", "порог", "recall дропов", "поймано", "дропов", "доля честных с алертом", "честных"],
                       [[a["budget"], a["threshold"], a["recall"], a["alerted_pos"], a["n_pos"], a["alerted_neg_share"], a["n_neg"]]
                        for a in acc["alerts"]]), ""]
    ra = m["recommended_actions"]
    acts = ["NONE", *[p["action"] for p in reversed(ra["policy"])]]
    out += [f"Рекомендованные действия на конец периода ({ra['as_of']}; лестница выпуска: "
            + ", ".join(f"{p['action']} ≥ {p['min']}" for p in ra["policy"]) + "):", "",
            _table(["метка", *acts], [[g, *[v.get(a, 0) for a in acts]] for g, v in ra["by_label"].items()]), ""]
    return out


def render_markdown(r: dict[str, Any]) -> str:
    t = r["train"]
    L: list[str] = ["# Оценка Trust Issues на отложенных наборах", "", f"Создан: {r['created_at']}", ""]
    L += ["## Обучение", "", f"Набор: `{t['upload_dir']}` → датасет {t['dataset_id']}, модели "
          + ", ".join(f"{k} = {v}" for k, v in t["models"].items()) + f", конфигурация решений {t['decision_config_version']}.", ""]
    if t["forced"]:
        L += ["**ВНИМАНИЕ: approve был остановлен блокирующими проверками; модели выпущены принудительно "
              "(`ti models approve --force`), чтобы провести оценку.**", ""]
        L += [f"- {v}: {', '.join(f)}" for v, f in t["blocking_failures"].items()] + [""]
    if t.get("control_cases"):
        L += ["Контрольные случаи: " + ", ".join(f"{c['case_id']} → {c['decision']} ({'ок' if c['passed'] else 'провал'})"
                                                  for c in t["control_cases"]), ""]
    L += ["## Что измеряется", "", "```", r["method"], "```", ""]

    names = list(r["tests"])
    L += ["## Сводка: train vs test", "",
          "train — метрики отчёта обучения на последней по времени части (test, иначе valid); трение честных — "
          "отчёт подбора порогов (in-sample). Разрыв = test − train.", ""]
    head = ["раздел", "метрика", "train", *[x for n in names for x in (n, f"{n} − train")]]
    rows = [[s["section"], s["metric"], s["train"], *[x for n in names for x in (s["tests"][n]["value"], s["tests"][n]["gap"])]]
            for s in r["summary"]]
    L += [_table(head, rows), ""]

    for name, x in r["tests"].items():
        L += [f"## Тест: {name}", "", f"Набор: `{x.get('upload_dir')}`" + (" (**тот же, что train: in-sample**)" if x.get("same_as_train") else ""), ""]
        if x.get("error"):
            L += [f"**Ошибка:** {x['error']}", ""]
            continue
        L += [f"Датасет {x['dataset_id']}, строк: " + ", ".join(f"{k} {v}" for k, v in (x.get("entities") or {}).items())
              + f"; предупреждений проверки: {x.get('dataset_warnings')}. Время: {_fmt(x.get('seconds'))} с.", ""]
        rp = x.get("replay") or {}
        if rp.get("requests"):
            L += [f"Поток /v1/serving/decisions: запросов {rp['requests']}, ответов {rp.get('answered')}, ошибок {rp.get('errors')}, "
                  f"пропущено при сборке {rp.get('skipped')}; {_fmt(rp.get('seconds'))} с ({_fmt(rp.get('per_second'))}/с), "
                  f"latency p50/p99 {rp.get('latency_ms_p50')}/{rp.get('latency_ms_p99')} мс, старт сервиса "
                  f"{_fmt(rp.get('startup_seconds'))} с; решений с degraded {rp.get('degraded_decisions')}; "
                  f"расхождений ответ/журнал {rp.get('response_vs_journal_mismatch')}.", ""]
        if isinstance(x.get("labels"), dict):
            L += [f"Метки платежей: {x['labels']['classes']} (источники: {x['labels']['label_sources']}).", ""]
        tr = x.get("truth")
        L += [(f"Синтетическая правда: {tr['classes']}, связано платежей {tr['linked_payments']}, расходится с метками "
               f"{tr['disagree_with_labels']}." if not _nd(tr) else f"Синтетическая правда: {_nd(tr)}"), ""]
        sc = x.get("scorer_check")
        if isinstance(sc, dict) and "max_abs_diff" in sc:
            L += [f"Сверка скорера стенда с сервисом (risk_score по признакам журнала): max |Δ| = {sc['max_abs_diff']:.2e} "
                  f"на {sc['rows']} платежах.", ""]
        L += ["### Модель 1 (фрод)", ""]
        fm = x.get("fraud_model")
        if _nd(fm):
            L += [_nd(fm), ""]
        else:
            L += _binary("По меткам", fm.get("labels"))
            if "truth" in fm:
                L += _binary("По синтетической правде", fm["truth"])
        pit = x.get("fraud_model_pit_mule")
        L += ["Модель 1 с mule_score на момент платежа (пересчёт пакетом; слой решений не перезапускался):", ""]
        if _nd(pit):
            L += [_nd(pit), ""]
        else:
            L += [f"mule_score получателя отличается от журнала у {pit['payee_mule_score_differs']} платежей, "
                  f"отправителя — у {pit['sender_mule_score_differs']}.", ""]
            L += _binary("По меткам", pit["labels"])
        L += ["### Слой решений", ""]
        dl = x.get("decision_layer")
        if _nd(dl):
            L += [_nd(dl), ""]
        else:
            L += _decisions("По меткам", dl.get("labels"))
            if "truth" in dl:
                L += _decisions("По синтетической правде", dl["truth"])
        L += ["### Модель 2 (тип схемы)", ""]
        sm = x.get("scam_type_model")
        if _nd(sm):
            L += [_nd(sm), ""]
        else:
            L += _scam("По меткам", sm.get("labels"))
            if "truth" in sm:
                L += _scam("По синтетической правде", sm["truth"])
        L += _mule(x.get("mule_model"))
    L += [f"Всего: {_fmt(r.get('seconds_total'))} с.", ""]
    return "\n".join(L)
