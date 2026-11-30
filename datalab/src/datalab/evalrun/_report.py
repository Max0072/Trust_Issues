"""The "train vs test" summary and report.md built from report.json."""

from __future__ import annotations

from typing import Any, Callable

NO_DATA = "no data"


def _get(d: Any, *path: str) -> Any:
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def _train_split(rep: dict[str, Any] | None) -> str | None:
    """The training split used for comparison: test (the latest in time), otherwise valid."""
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
    """Share of honest payments acted on, per the threshold-tuning report (in-sample train), weighted by segment."""
    segs = _get(release, "threshold_fit", "segments") or []
    n = sum(s.get("honest_payments") or 0 for s in segs)
    if not n:
        return None
    return sum((s.get(key) or 0) * (s.get("honest_payments") or 0) for s in segs) / n


# (section, metric, train value, path in test)
_ROWS: list[tuple[str, str, Callable[[dict[str, Any]], Any], tuple[str, ...]]] = [
    ("model 1", "PR-AUC", lambda r: _train_metric(r, "fraud", "pr_auc"), ("fraud_model", "labels", "pr_auc")),
    ("model 1", "ROC-AUC", lambda r: _train_metric(r, "fraud", "roc_auc"), ("fraud_model", "labels", "roc_auc")),
    ("model 1", "log loss", lambda r: _train_metric(r, "fraud", "log_loss"), ("fraud_model", "labels", "log_loss")),
    ("model 1", "Brier", lambda r: _train_metric(r, "fraud", "brier"), ("fraud_model", "labels", "brier")),
    ("model 1", "ECE", lambda r: None, ("fraud_model", "labels", "ece")),
    ("model 1", "base rate", lambda r: _train_metric(r, "fraud", "base_rate"), ("fraud_model", "labels", "base_rate")),
    ("model 1", "PR-AUC, mule at payment time", lambda r: None, ("fraud_model_pit_mule", "labels", "pr_auc")),
    ("model 2", "accuracy", lambda r: _train_metric(r, "scam_type", "accuracy"), ("scam_type_model", "labels", "accuracy")),
    ("model 3", "PR-AUC (snapshots)", lambda r: _train_metric(r, "mule", "pr_auc"), ("mule_model", "snapshot_level", "pr_auc")),
    ("model 3", "log loss (snapshots)", lambda r: _train_metric(r, "mule", "log_loss"), ("mule_model", "snapshot_level", "log_loss")),
    ("model 3", "Brier (snapshots)", lambda r: _train_metric(r, "mule", "brier"), ("mule_model", "snapshot_level", "brier")),
    ("model 3", "base rate (snapshots)", lambda r: _train_metric(r, "mule", "base_rate"), ("mule_model", "snapshot_level", "base_rate")),
    ("model 3", "PR-AUC (accounts)", lambda r: None, ("mule_model", "account_level", "pr_auc")),
    ("model 3", "ROC-AUC (accounts)", lambda r: None, ("mule_model", "account_level", "roc_auc")),
    ("decisions", "amount recall (≥COOLING_OFF)", lambda r: None, ("decision_layer", "labels", "fraud", "recall_amount")),
    ("decisions", "case recall", lambda r: None, ("decision_layer", "labels", "fraud", "recall_cases")),
    ("decisions", "honest: intervention (≥CHALLENGE)", lambda r: _fit_share(r, "challenge_or_above_share"),
     ("decision_layer", "labels", "honest", "intervention_share")),
    ("decisions", "honest: pause (≥COOLING_OFF)", lambda r: _fit_share(r, "cooling_off_or_above_share"),
     ("decision_layer", "labels", "honest", "pause_share")),
    ("decisions", "honest customers with intervention", lambda r: None,
     ("decision_layer", "labels", "honest", "customers_intervention_share")),
]


def summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Summary table: the train value (training report: test/valid split; friction from threshold tuning) and each test
    with its gap."""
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
        return "yes" if v else "no"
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
    out.append(_table(["n", "positives", "base rate", "PR-AUC", "ROC-AUC", "log loss", "Brier", "ECE"],
                      [[b["n"], b["positives"], b["base_rate"], b["pr_auc"], b["roc_auc"], b["log_loss"], b["brier"], b["ece"]]]))
    if b.get("calibration"):
        out += ["", "Calibration (bins by score):", "",
                _table(["bin", "n", "positives", "mean score", "positive share"],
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
        out += ["Action shares across all decisions:", "",
                _table(["n", *a["counts"].keys()], [[a["n"], *[a["shares"][k] for k in a["counts"]]]]), ""]
    nd = _nd(d)
    if nd:
        return out + [nd, ""]
    out += ["Actions by label class:", "",
            _table(["class", "ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD"],
                   [[c, *[v.get(k, 0) for k in ("ALLOW", "WARN", "CHALLENGE", "COOLING_OFF", "HOLD")]] for c, v in d["by_class"].items()]),
            "", "Fraud (protected = COOLING_OFF and above; CHALLENGE shown separately, not counted):", "",
            _table(["slice", "payments", "amount EUR", "amount recall", "CHALLENGE by amount", "payment recall",
                    "cases", "case recall", "CHALLENGE by cases"],
                   _fraud_rows({"total": d["fraud"], "vulnerable (70+/ENHANCED)": d["fraud_vulnerable"],
                                **{f"scheme {k}": v for k, v in d["fraud_by_scheme"].items()}})),
            "", "Honest (intervention = CHALLENGE and above, pause = COOLING_OFF and above):", "",
            _table(["slice", "payments", "intervention", "pause", "WARN", "customers", "customers with intervention"],
                   _honest_rows({"total": d["honest"], "vulnerable (70+/ENHANCED)": d["honest_vulnerable"],
                                 **{f"type {k}": v for k, v in d["honest_by_customer_type"].items()}})),
            "", f"Holdout: {d['holdout']['payments']} payments ({d['holdout']['fraud_payments']} fraud) — "
                "only hard rules act on them; they enter the metrics as the service answered.", ""]
    return out


def _scam(title: str, s: Any) -> list[str]:
    out = [f"**{title}**", ""]
    nd = _nd(s)
    if nd:
        return out + [nd, ""]
    cols = s["classes"]
    out += [f"Accuracy: {_fmt(s['accuracy'])} (n = {s['n']}). Confusion matrix (rows: truth, columns: model):", "",
            _table(["truth \\ model", *cols], [[r, *[s["confusion"][r].get(c, 0) for c in cols]] for r in s["confusion"]]), ""]
    return out


def _mule(m: Any) -> list[str]:
    out = ["### Model 3 (mules)", ""]
    nd = _nd(m)
    if nd:
        return out + [nd, ""]
    lab = m["labels"]
    out += [f"Accounts {m['accounts']}, snapshots {m['snapshots']} (table {m['feature_table_id']}). Labels: MULE {lab['MULE']} "
            f"(derived {lab['MULE_derived']}), NOT_MULE {lab['NOT_MULE']}, unlabelled {lab['unlabelled_accounts']}.", ""]
    out += _binary("By snapshots (as in the training report)", m["snapshot_level"])
    acc = m["account_level"]
    out += _binary("By accounts (max score before the label became known)", acc)
    if not _nd(acc):
        out += ["Alerts at an honest-account budget:", "",
                _table(["budget", "threshold", "mule recall", "caught", "mules", "honest share alerted", "honest"],
                       [[a["budget"], a["threshold"], a["recall"], a["alerted_pos"], a["n_pos"], a["alerted_neg_share"], a["n_neg"]]
                        for a in acc["alerts"]]), ""]
    ra = m["recommended_actions"]
    acts = ["NONE", *[p["action"] for p in reversed(ra["policy"])]]
    out += [f"Recommended actions at end of period ({ra['as_of']}; release ladder: "
            + ", ".join(f"{p['action']} ≥ {p['min']}" for p in ra["policy"]) + "):", "",
            _table(["label", *acts], [[g, *[v.get(a, 0) for a in acts]] for g, v in ra["by_label"].items()]), ""]
    return out


def render_markdown(r: dict[str, Any]) -> str:
    t = r["train"]
    L: list[str] = ["# Trust Issues evaluation on held-out datasets", "", f"Created: {r['created_at']}", ""]
    L += ["## Training", "", f"Dataset: `{t['upload_dir']}` → dataset {t['dataset_id']}, models "
          + ", ".join(f"{k} = {v}" for k, v in t["models"].items()) + f", decision config {t['decision_config_version']}.", ""]
    if t["forced"]:
        L += ["**WARNING: approve was stopped by blocking checks; the models were released forcibly "
              "(`ti models approve --force`) to run the evaluation.**", ""]
        L += [f"- {v}: {', '.join(f)}" for v, f in t["blocking_failures"].items()] + [""]
    if t.get("control_cases"):
        L += ["Control cases: " + ", ".join(f"{c['case_id']} → {c['decision']} ({'ok' if c['passed'] else 'failed'})"
                                                  for c in t["control_cases"]), ""]
    L += ["## What is measured", "", "```", r["method"], "```", ""]

    names = list(r["tests"])
    L += ["## Summary: train vs test", "",
          "train: training report metrics on the latest time split (test, otherwise valid); honest friction: "
          "threshold-fit report (in-sample). Gap = test − train.", ""]
    head = ["section", "metric", "train", *[x for n in names for x in (n, f"{n} − train")]]
    rows = [[s["section"], s["metric"], s["train"], *[x for n in names for x in (s["tests"][n]["value"], s["tests"][n]["gap"])]]
            for s in r["summary"]]
    L += [_table(head, rows), ""]

    for name, x in r["tests"].items():
        L += [f"## Test: {name}", "", f"Dataset: `{x.get('upload_dir')}`" + (" (**same as train: in-sample**)" if x.get("same_as_train") else ""), ""]
        if x.get("error"):
            L += [f"**Error:** {x['error']}", ""]
            continue
        L += [f"Dataset {x['dataset_id']}, rows: " + ", ".join(f"{k} {v}" for k, v in (x.get("entities") or {}).items())
              + f"; check warnings: {x.get('dataset_warnings')}. Time: {_fmt(x.get('seconds'))} s.", ""]
        rp = x.get("replay") or {}
        if rp.get("requests"):
            L += [f"Stream /v1/serving/decisions: requests {rp['requests']}, answered {rp.get('answered')}, errors {rp.get('errors')}, "
                  f"skipped while building {rp.get('skipped')}; {_fmt(rp.get('seconds'))} s ({_fmt(rp.get('per_second'))}/s), "
                  f"latency p50/p99 {rp.get('latency_ms_p50')}/{rp.get('latency_ms_p99')} ms, service startup "
                  f"{_fmt(rp.get('startup_seconds'))} s; degraded decisions {rp.get('degraded_decisions')}; "
                  f"response/journal mismatches {rp.get('response_vs_journal_mismatch')}.", ""]
        if isinstance(x.get("labels"), dict):
            L += [f"Payment labels: {x['labels']['classes']} (sources: {x['labels']['label_sources']}).", ""]
        tr = x.get("truth")
        L += [(f"Synthetic truth: {tr['classes']}, linked payments {tr['linked_payments']}, disagrees with labels "
               f"{tr['disagree_with_labels']}." if not _nd(tr) else f"Synthetic truth: {_nd(tr)}"), ""]
        sc = x.get("scorer_check")
        if isinstance(sc, dict) and "max_abs_diff" in sc:
            L += [f"Bench scorer vs service check (risk_score from journal features): max |Δ| = {sc['max_abs_diff']:.2e} "
                  f"over {sc['rows']} payments.", ""]
        L += ["### Model 1 (fraud)", ""]
        fm = x.get("fraud_model")
        if _nd(fm):
            L += [_nd(fm), ""]
        else:
            L += _binary("By labels", fm.get("labels"))
            if "truth" in fm:
                L += _binary("By synthetic truth", fm["truth"])
        pit = x.get("fraud_model_pit_mule")
        L += ["Model 1 with mule_score at payment time (batch rescoring; the decision layer was not re-run):", ""]
        if _nd(pit):
            L += [_nd(pit), ""]
        else:
            L += [f"Recipient mule_score differs from the journal for {pit['payee_mule_score_differs']} payments, "
                  f"sender's for {pit['sender_mule_score_differs']}.", ""]
            L += _binary("By labels", pit["labels"])
        L += ["### Decision layer", ""]
        dl = x.get("decision_layer")
        if _nd(dl):
            L += [_nd(dl), ""]
        else:
            L += _decisions("By labels", dl.get("labels"))
            if "truth" in dl:
                L += _decisions("By synthetic truth", dl["truth"])
        L += ["### Model 2 (scheme type)", ""]
        sm = x.get("scam_type_model")
        if _nd(sm):
            L += [_nd(sm), ""]
        else:
            L += _scam("By labels", sm.get("labels"))
            if "truth" in sm:
                L += _scam("By synthetic truth", sm["truth"])
        L += _mule(x.get("mule_model"))
    L += [f"Total: {_fmt(r.get('seconds_total'))} s.", ""]
    return "\n".join(L)
