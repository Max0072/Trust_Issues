"""`ti datasets export-serving <dir>` and ``POST /v1/training/harvests``: serving history → a
training upload, labelled by the feedback rules.

Nothing goes from serving into training automatically. To let serving data (SERVING versions, labels from
``POST /v1/serving/labels`` and operator verdicts, outcomes and payments from the event store, decisions from
the decision log) reach training, a person exports it with this step, reviews it and commits it as an ordinary
TRAINING version (``ti datasets commit <dir> --purpose training``, or the commit route of the upload the API
route creates). The new model then goes through training, checks, control cases and human approval as usual.

What the export does on top of copying the serving history:

* **labels by rule** (``ti.api.feedback``): exactly one label per payment as known at ``as_of`` — FRAUD from a
  verdict or complaint, HONEST only after maturity (or an operator release that executed and matured), and
  UNKNOWN (source SERVING_EXPORT) for payments kept out of training: immature, stopped with no outcome,
  rejected without a fraud label, cancelled. UNKNOWN blocks the maturation that commit would otherwise add.
  Maturation rows of the serving history are not exported: maturity is decided here;
* **holdout mark**: ``payments.holdout`` and ``payments.holdout_share`` from the decision log, so training can
  weight the unbiased sample (``TrainingParams.holdout_weight_cap``);
* **decided payments with no row** in the serving history (no outcome reported and not in a bank upload) are
  added from the decision log when their customer and account are in the history.

Files are in stored form (IBANs already hashed with this deployment's key); commit accepts it.
``harvest_report.json`` (rule counts, settings) sits next to the entity files for the reviewer; commit ignores it.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from ti.api.feedback import EXCLUDED_RULES, ServedPayment, harvest_labels
from ti.contracts import (
    CONTROL_CASES_FILE,
    CancelledAfterWarning,
    DecisionRecord,
    PaymentAction,
    TrainingParams,
    arrow_schema,
    paths,
    read_dataset_entity,
    read_dataset_manifest,
    write_entity,
    write_labels,
)

if TYPE_CHECKING:
    from ti.api.pipeline import Settings

HARVEST_REPORT_FILE = "harvest_report.json"


class ServingExport(BaseModel):
    serving_dataset_id: str
    """Собранная история работы (SERVING-версии + хранилища меток и событий), из которой выгружено."""
    out_dir: str
    rows: dict[str, int] = Field(default_factory=dict)
    as_of: datetime
    """Labels and outcomes known after this moment are not used; maturity is measured against it."""
    maturation_days: int
    cancelled_after_warning: CancelledAfterWarning
    rules: dict[str, int] = Field(default_factory=dict)
    """Payments per feedback rule (ti.api.feedback)."""
    labels: dict[str, int] = Field(default_factory=dict)
    """Payments per exported label (UNKNOWN — kept out of training)."""
    trainable: int = 0
    """Payments with FRAUD or HONEST: the rows model 1 can learn from."""
    holdout: int = 0
    """Payments marked as holdout (the unbiased sample)."""
    added_from_decision_log: int = 0
    skipped_unknown_customer: int = 0
    """Decided payments not exported: their customer or account is not in the serving history."""
    next_step: str = ""


def _decisions(s: Settings) -> dict[str, DecisionRecord]:
    """payment_id → final record (after challenge answers) of the latest decision on that payment."""
    from ti.api import pipeline
    from ti.monitoring import final_records

    records: list[DecisionRecord] = []
    cursor: str | None = None
    while True:
        page = pipeline.storage(s).decisions.query(cursor=cursor, limit=1000)
        records += page.items
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    out: dict[str, DecisionRecord] = {}
    for r in final_records(records):
        prev = out.get(r.payment_id)
        if prev is None or r.created_at >= prev.created_at:
            out[r.payment_id] = r
    return out


def _holdout_shares(s: Settings, recs: dict[str, DecisionRecord]) -> dict[str, float | None]:
    from ti.api import pipeline

    shares: dict[str, float | None] = {}
    for r in recs.values():
        v = r.decision_config_version
        if v is None or v in shares:
            continue
        try:
            shares[v] = float(pipeline.storage(s).decision_configs.get(v).holdout_share)
        except Exception:  # noqa: BLE001 - нет конфигурации: доля неизвестна, вес не назначается
            shares[v] = None
    return shares


def _ids(table: pa.Table | None, col: str) -> set[str]:
    if table is None or col not in table.column_names:
        return set()
    return {v for v in table.column(col).to_pylist() if v is not None}


def _concat(base: pa.Table | None, rows: list[dict[str, Any]], entity: str) -> pa.Table | None:
    if not rows:
        return base
    schema = base.schema if base is not None else arrow_schema(entity, stored=True)
    extra = pa.Table.from_pylist([{f.name: r.get(f.name) for f in schema} for r in rows], schema=schema)
    return extra if base is None else pa.concat_tables([base, extra])


def _aware(t: datetime) -> datetime:
    return t.replace(tzinfo=timezone.utc) if t.tzinfo is None else t.astimezone(timezone.utc)


def export_serving(
    s: Settings,
    out_dir: Path,
    *,
    as_of: datetime | None = None,
    maturation_days: int | None = None,
    cancelled_after_warning: CancelledAfterWarning | str | None = None,
) -> ServingExport:
    """Current serving history (``pipeline.serving_dataset_id``) → ``out_dir`` in the upload format, labelled
    by the feedback rules. ``as_of`` — now by default; ``maturation_days`` — TrainingParams default (30);
    ``cancelled_after_warning`` — the retraining policy's setting by default."""
    from ti.api import pipeline
    from ti.monitoring import POLICY_KEY, RetrainPolicy

    ds = pipeline.serving_dataset_id(s)
    if ds is None:
        raise FileNotFoundError("no serving history: no SERVING versions uploaded")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"directory {out} is not empty")
    as_of = _aware(as_of) if as_of is not None else datetime.now(timezone.utc)
    window = maturation_days if maturation_days is not None else TrainingParams().maturation_days
    if cancelled_after_warning is None:
        raw = pipeline.storage(s).state.get(POLICY_KEY)
        try:
            cancelled_after_warning = RetrainPolicy.model_validate(raw or {}).cancelled_after_warning
        except Exception:  # noqa: BLE001 - политика не читается: значение по умолчанию
            cancelled_after_warning = CancelledAfterWarning.EXCLUDE
    policy = CancelledAfterWarning(cancelled_after_warning)

    src = paths.dataset_dir(ds, s.data_root)
    m = read_dataset_manifest(src)
    tables: dict[str, pa.Table] = {e: read_dataset_entity(src, e) for e in m.entities if e != "labels"}

    # Decided payments with no row in the history (no outcome reported, not in a bank upload).
    recs = _decisions(s)
    payments = tables.get("payments")
    have = _ids(payments, "payment_id")
    customers, accounts = _ids(tables.get("customers"), "customer_id"), _ids(tables.get("accounts"), "account_id")
    sessions_have = _ids(tables.get("sessions"), "session_id")
    new_pay: list[dict[str, Any]] = []
    new_ses: list[dict[str, Any]] = []
    skipped = 0
    for pid, r in recs.items():
        if pid in have:
            continue
        req = r.request
        if req.customer_id not in customers or req.debtor_account_id not in accounts:
            skipped += 1
            continue
        ses, pay = pipeline.payment_event_rows(req, None, known_at=req.requested_at,
                                               amount_eur=r.facts.amount_eur if r.facts is not None else None,
                                               iban_hash_key=s.iban_hash_key)
        new_pay.append(pay)
        if ses["session_id"] not in sessions_have:
            new_ses.append(ses)
            sessions_have.add(ses["session_id"])
    payments = _concat(payments, new_pay, "payments")
    if new_ses:
        tables["sessions"] = _concat(tables.get("sessions"), new_ses, "sessions")  # type: ignore[assignment]
    if payments is None:
        raise FileNotFoundError("no payments in serving history")

    # Holdout mark from the decision log.
    shares = _holdout_shares(s, recs)
    ids = payments.column("payment_id").to_pylist()
    hold = [recs[p].holdout if p in recs else None for p in ids]
    share = [shares.get(recs[p].decision_config_version or "") if p in recs else None for p in ids]
    for col, vals, typ in (("holdout", hold, pa.bool_()), ("holdout_share", share, pa.float64())):
        arr = pa.array(vals, type=typ)
        if col in payments.column_names:
            payments = payments.set_column(payments.column_names.index(col), col, arr)
        else:
            payments = payments.append_column(col, arr)
    tables["payments"] = payments

    # Labels by rule.
    served: list[ServedPayment] = []
    cols = payments.column_names
    for pid, t, outcome, known in zip(ids, payments.column("event_time").to_pylist(),
                                      payments.column("outcome").to_pylist() if "outcome" in cols else [None] * len(ids),
                                      payments.column("known_at").to_pylist()):
        if pid is None or t is None:
            continue
        if outcome is not None and known is not None and _aware(known) > as_of:
            outcome = None  # reported after as_of: not known yet
        r = recs.get(pid)
        served.append(ServedPayment(
            payment_id=pid, requested_at=_aware(t), outcome=outcome,
            applied_action=PaymentAction(r.decision.applied_action) if r is not None else None,
            holdout=bool(r.holdout) if r is not None else False))
    labels = [x for x in pipeline.all_labels(s, ds)]
    harvest = harvest_labels(served, labels, as_of=as_of, maturation_days=window, cancelled_after_warning=policy)

    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, int] = {}
    for entity, table in tables.items():
        rows[entity] = write_entity(out / f"{entity}.parquet", table, entity, stored=True)
    rows["labels"] = write_labels(out / "labels.parquet", harvest.labels)
    if m.control_cases_file and (src / m.control_cases_file).exists():
        shutil.copyfile(src / m.control_cases_file, out / CONTROL_CASES_FILE)

    by_label = Counter(r.label for r in harvest.labels if r.subject_type.value == "PAYMENT")
    result = ServingExport(
        serving_dataset_id=ds, out_dir=str(out), rows=rows, as_of=as_of, maturation_days=window,
        cancelled_after_warning=policy, rules=harvest.counts(), labels=dict(sorted(by_label.items())),
        trainable=by_label.get("FRAUD", 0) + by_label.get("HONEST", 0),
        holdout=sum(1 for h in hold if h), added_from_decision_log=len(new_pay), skipped_unknown_customer=skipped,
        next_step=f"review the directory, then: ti datasets commit {out} --purpose training",
    )
    report = {**result.model_dump(mode="json"), "excluded_rules": list(EXCLUDED_RULES),
              "rules_doc": "ti.api.feedback (docs/spec/data-spec.md, 'Feedback from serving')"}
    (out / HARVEST_REPORT_FILE).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def export_to_upload(s: Settings, **kw: Any) -> tuple[str, ServingExport]:
    """The export as a new TRAINING upload (``POST /v1/training/harvests``): the files are put
    into the upload, nothing is committed. Returns (upload_id, export summary)."""
    from ti.api import pipeline
    from ti.contracts import DatasetPurpose

    tmp_root = paths.uploads_root(s.data_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".harvest_", dir=tmp_root) as tmp:
        exp = export_serving(s, Path(tmp) / "out", **kw)
        upload_id = pipeline.upload_create(s, DatasetPurpose.TRAINING)
        out = Path(exp.out_dir)
        for f in sorted(out.glob("*.parquet")):
            pipeline.upload_put(upload_id, f.stem, f, s, fmt="parquet")
        if (out / CONTROL_CASES_FILE).exists():
            pipeline.upload_put(upload_id, "control_cases", out / CONTROL_CASES_FILE, s)
        updir = paths.upload_dir(upload_id, s.data_root)
        shutil.copyfile(out / HARVEST_REPORT_FILE, updir / HARVEST_REPORT_FILE)
    exp = exp.model_copy(update={"out_dir": f"upload:{upload_id}",
                                 "next_step": f"review, then POST /v1/training/datasets/{upload_id}/commit"})
    return upload_id, exp


__all__ = ["HARVEST_REPORT_FILE", "ServingExport", "export_serving", "export_to_upload"]
