"""Проверки при commit (data-spec.md, «Проверки при commit»).

error: схема и типы, обязательные поля, ссылки, дубликаты ключей, known_at < event_time.
warning: доля пропусков, значения вне диапазона, дни без данных, мало меток.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Iterable, Sequence

import pyarrow as pa
import pyarrow.compute as pc

from ti.contracts import (
    ENTITY_NAMES,
    ENTITY_SPECS,
    IBAN_COLUMNS,
    SUPPLIER_COLUMNS,
    CheckIssue,
    ColumnType,
    EntityReport,
    EntitySpec,
    LabelRow,
    Period,
    effective_labels,
    stored_spec,
)
from ti.contracts.enums import (
    AccountLabel,
    LabelSource,
    PaymentLabel,
    PaymentOutcome,
    SubjectType,
)
from ti.contracts.entities import arrow_type
from ti.datasets._io import HASH_RE, IBAN_RE, coerce

UTC = timezone.utc

NULL_SHARE_THRESHOLD = 0.10
"""Доля пропусков по полю, выше которой — warning."""
MIN_LABEL_COUNT = 30
"""Меньше строк с меткой-целью — warning label_share."""
TARGET_LABELS: dict[SubjectType, tuple[str, ...]] = {
    SubjectType.PAYMENT: (PaymentLabel.FRAUD.value, PaymentLabel.HONEST.value),
    SubjectType.ACCOUNT: (AccountLabel.MULE.value, AccountLabel.NOT_MULE.value),
}
AMOUNT_FIELDS: dict[str, tuple[str, ...]] = {
    "payments": ("amount", "amount_eur"),
    "transactions": ("amount", "amount_eur"),
}
OPTIONAL_FEATURE_FIELDS: dict[str, dict[str, str]] = {
    "payments": {
        "device_id": "device features (device_*, call_detection_available) will be NaN",
        "session_id": "session features (minutes_since_login, on_active_call, etc.) will be NaN",
    },
    "payees": {"bank_bic": "recipient BIC is not used by features; bank type comes from the bank code in the IBAN"},
}
"""Необязательные поля (B2B-выгрузки часто без них): нет колонки → warning missing_optional_field,
а не ошибка; пропуски в колонке → обычный null_share."""
SERVICE_ONLY_FIELDS: dict[str, tuple[str, ...]] = {"payments": ("holdout", "holdout_share")}
"""Columns written only by ``ti datasets export-serving``: a bank upload without them is the normal case, so
they are not listed in missing_optional_fields."""
ACTIVITY_ENTITIES: tuple[str, ...] = ("transactions", "payments", "sessions")
"""Потоки событий: по ним считаются начало периода и дни без данных."""
NOT_MATURING_OUTCOMES = {PaymentOutcome.CANCELLED_BY_CUSTOMER.value, PaymentOutcome.REJECTED.value}
"""Отменённый без объяснения платёж остаётся UNKNOWN (data-spec.md, «Метки»): HONEST не ставится."""
EXAMPLES = 5
LABEL_SUBJECT_REF: dict[str, tuple[str, str]] = {
    SubjectType.PAYMENT.value: ("payments", "payment_id"),
    SubjectType.ACCOUNT.value: ("accounts", "account_id"),
}

UPLOAD_FORM = "upload"
STORED_FORM = "stored"


# ---------------------------------------------------------------------------
# Вспомогательное
# ---------------------------------------------------------------------------


def _key_strings(table: pa.Table, cols: Sequence[str]) -> list[str | None]:
    """Ключ строки строкой ``a|b``; None, если какая-то часть ключа пустая."""
    columns = [table.column(c).to_pylist() for c in cols]
    out: list[str | None] = []
    for parts in zip(*columns):
        if any(p is None for p in parts):
            out.append(None)
        else:
            out.append("|".join(p.isoformat() if isinstance(p, (datetime, date)) else str(p) for p in parts))
    return out


def _first(values: Iterable[str], limit: int = EXAMPLES) -> list[str]:
    out: list[str] = []
    for v in values:
        if v not in out:
            out.append(v)
        if len(out) >= limit:
            break
    return out


def _type_name(ctype: ColumnType) -> str:
    return {
        ColumnType.STRING: "string",
        ColumnType.INT: "int64",
        ColumnType.FLOAT: "float64",
        ColumnType.BOOL: "bool",
        ColumnType.DATETIME: "timestamp[us, tz=UTC]",
        ColumnType.DATE: "date",
        ColumnType.JSON: "string (JSON)",
    }[ctype]


def as_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


# ---------------------------------------------------------------------------
# Проверки одной сущности
# ---------------------------------------------------------------------------


@dataclass
class EntityCheck:
    entity: str
    form: str
    """upload — IBAN открытым текстом; stored — уже хеширован источником."""
    spec: EntitySpec
    table: pa.Table
    """Приведённые к контракту колонки (порядок спецификации, без неизвестных)."""
    report: EntityReport
    missing_optional: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.report.errors


def detect_form(entity: str, columns: Iterable[str]) -> str:
    """Форма файла: открытый IBAN (upload) или уже хешированный (stored)."""
    mapping = IBAN_COLUMNS.get(entity)
    if not mapping:
        return UPLOAD_FORM
    names = set(columns)
    if any(raw in names for raw in mapping):
        return UPLOAD_FORM
    if all(h in names for h, _, _ in mapping.values()):
        return STORED_FORM
    return UPLOAD_FORM


def check_entity(entity: str, table: pa.Table, *, now: datetime) -> EntityCheck:
    """Проверки уровня одной сущности (без ссылок на другие сущности)."""
    form = detect_form(entity, table.column_names)
    spec = stored_spec(entity) if form == STORED_FORM else ENTITY_SPECS[entity]
    errors: list[CheckIssue] = []
    warnings: list[CheckIssue] = []
    missing_optional: list[str] = []
    n = table.num_rows
    names = set(table.column_names)

    for unknown in [c for c in table.column_names if c not in set(spec.column_names)]:
        warnings.append(CheckIssue(check="schema", field=unknown, expected="column not in the contract, skipped"))

    derived_stored: set[str] = set()
    supplier_hash_cols: set[str] = set()
    if form == STORED_FORM:
        for _, country, bank in IBAN_COLUMNS[entity].values():
            derived_stored |= {c for c in (country, bank) if c}
        sup = SUPPLIER_COLUMNS.get(entity)
        if sup is not None:
            # Хеши поставщика в stored-форме можно не присылать: хеш имени считается при записи
            # версии (to_stored), реквизиты без открытых значений не восстановить.
            supplier_hash_cols = {c for c in (sup.id_hash, sup.name_hash) if c}

    arrays: dict[str, pa.Array] = {}
    for col in spec.columns:
        if col.name not in names:
            if col.name in supplier_hash_cols:
                continue
            if col.name in OPTIONAL_FEATURE_FIELDS.get(entity, {}):
                warnings.append(CheckIssue(check="missing_optional_field", field=col.name,
                                           expected=OPTIONAL_FEATURE_FIELDS[entity][col.name]))
            if col.name in derived_stored:
                # Производные от IBAN нельзя восстановить из хеша: пусто.
                arrays[col.name] = pa.nulls(n, arrow_type(col.type))
                continue
            if col.required:
                errors.append(CheckIssue(check="schema", field=col.name, expected=f"required column {_type_name(col.type)}"))
            elif col.name not in SERVICE_ONLY_FIELDS.get(entity, ()):
                missing_optional.append(f"{entity}.{col.name}")
            continue
        c = coerce(table.column(col.name), col.type)
        if c.bad:
            errors.append(CheckIssue(check="schema", field=col.name, expected=_type_name(col.type), count=c.bad,
                                     examples=c.bad_examples))
        arr = c.array
        if col.enum is not None and len(arr):
            allowed = pa.array(col.enum, type=pa.string())
            bad_mask = pc.and_(pc.is_valid(arr), pc.invert(pc.is_in(arr, value_set=allowed)))
            bad_n = pc.sum(bad_mask).as_py() or 0
            if bad_n:
                bad_vals = [str(v) for v in pc.filter(arr, bad_mask).to_pylist()]
                errors.append(CheckIssue(check="schema", field=col.name, count=bad_n, examples=_first(bad_vals),
                                         expected="one of: " + ", ".join(col.enum)))
                arr = pc.if_else(bad_mask, pa.scalar(None, pa.string()), arr)
        nulls_in_source = table.column(col.name).null_count
        if not col.nullable and nulls_in_source:
            errors.append(CheckIssue(check="required", field=col.name, count=nulls_in_source))
        arrays[col.name] = arr

    present = [c.name for c in spec.columns if c.name in arrays]
    coerced = pa.table({c: arrays[c] for c in present})

    # Значения IBAN / хеша
    mapping = IBAN_COLUMNS.get(entity, {})
    key_strs = _key_strings(coerced, spec.key) if all(k in coerced.column_names for k in spec.key) else [None] * n
    for raw, (hash_col, _, _) in mapping.items():
        col_name = raw if form == UPLOAD_FORM else hash_col
        if col_name not in coerced.column_names:
            continue
        bad_keys: list[str] = []
        bad_n = 0
        for i, v in enumerate(coerced.column(col_name).to_pylist()):
            if v is None:
                continue
            ok = bool(HASH_RE.match(v)) if form == STORED_FORM else bool(
                HASH_RE.match(v) or IBAN_RE.match("".join(v.split()).upper())
            )
            if not ok:
                bad_n += 1
                bad_keys.append(key_strs[i] or f"row {i}")
        if bad_n:
            # Значения IBAN в отчёт не пишем: в примерах — ключи строк.
            errors.append(CheckIssue(check="schema", field=col_name, count=bad_n, examples=_first(bad_keys),
                                     expected="IBAN" if form == UPLOAD_FORM else "ih_ + 32 hex"))

    # Метка по subject_type
    if entity == "labels" and {"subject_type", "label"} <= set(coerced.column_names):
        allowed = {
            SubjectType.PAYMENT.value: {e.value for e in PaymentLabel},
            SubjectType.ACCOUNT.value: {e.value for e in AccountLabel},
        }
        bad = [
            f"{st}:{lab}"
            for st, lab in zip(coerced.column("subject_type").to_pylist(), coerced.column("label").to_pylist())
            if st in allowed and lab is not None and lab not in allowed[st]
        ]
        if bad:
            errors.append(CheckIssue(check="schema", field="label", count=len(bad), examples=_first(bad),
                                     expected="PaymentLabel for PAYMENT, AccountLabel for ACCOUNT"))

    # Дубликаты ключей
    if all(k in coerced.column_names for k in spec.key):
        counts = Counter(k for k in key_strs if k is not None)
        dups = [k for k, c in counts.items() if c > 1]
        if dups:
            errors.append(CheckIssue(check="duplicate_key", field=",".join(spec.key), count=len(dups),
                                     examples=_first(dups)))

    # known_at >= event_time
    if {"event_time", "known_at"} <= set(coerced.column_names) and n:
        viol = pc.fill_null(pc.less(coerced.column("known_at"), coerced.column("event_time")), False)
        viol_n = pc.sum(viol).as_py() or 0
        if viol_n:
            mask = viol.to_pylist() if isinstance(viol, pa.Array) else viol.combine_chunks().to_pylist()
            ex = [key_strs[i] or f"row {i}" for i, m in enumerate(mask) if m]
            errors.append(CheckIssue(check="known_at_before_event_time", field="known_at", count=viol_n,
                                     examples=_first(ex)))

    # Warning: доля пропусков
    if n:
        for c in coerced.column_names:
            share = table.column(c).null_count / n if c in names else 1.0
            if c in derived_stored and c not in names:
                continue
            if share > NULL_SHARE_THRESHOLD:
                warnings.append(CheckIssue(check="null_share", field=c, value=round(share, 4),
                                           threshold=NULL_SHARE_THRESHOLD))

    # Warning: вне диапазона
    for f in AMOUNT_FIELDS.get(entity, ()):
        if f in coerced.column_names:
            cnt = pc.sum(pc.fill_null(pc.less_equal(coerced.column(f), 0.0), False)).as_py() or 0
            if cnt:
                warnings.append(CheckIssue(check="out_of_range", field=f, count=cnt, expected="> 0"))
    for col in spec.columns:
        if col.name not in coerced.column_names or col.type not in (ColumnType.DATETIME, ColumnType.DATE):
            continue
        limit = pa.scalar(now, pa.timestamp("us", tz="UTC")) if col.type == ColumnType.DATETIME else pa.scalar(
            now.date(), pa.date32()
        )
        cnt = pc.sum(pc.fill_null(pc.greater(coerced.column(col.name), limit), False)).as_py() or 0
        if cnt:
            warnings.append(CheckIssue(check="out_of_range", field=col.name, count=cnt,
                                       expected=f"<= {now.isoformat()} (date in the future)"))

    return EntityCheck(entity=entity, form=form, spec=spec, table=coerced,
                       report=EntityReport(rows=n, errors=errors, warnings=warnings),
                       missing_optional=missing_optional)


# ---------------------------------------------------------------------------
# Ссылки
# ---------------------------------------------------------------------------


def key_set(table: pa.Table | None, col: str) -> set[str]:
    if table is None or col not in table.column_names:
        return set()
    return {v for v in table.column(col).to_pylist() if v is not None}


def reference_violations(
    entity: str, table: pa.Table, parents: dict[str, pa.Table | None]
) -> list[tuple[str, str, list[int]]]:
    """Нарушения ссылок: (колонка, ожидаемая пара entity.col, индексы строк)."""
    out: list[tuple[str, str, list[int]]] = []
    spec = ENTITY_SPECS[entity]
    for col, (ref_entity, ref_col) in spec.references.items():
        if col not in table.column_names:
            continue
        valid = key_set(parents.get(ref_entity), ref_col)
        bad = [i for i, v in enumerate(table.column(col).to_pylist()) if v is not None and v not in valid]
        if bad:
            out.append((col, f"{ref_entity}.{ref_col}", bad))
    if entity == "labels" and {"subject_type", "subject_id"} <= set(table.column_names):
        sets = {st: key_set(parents.get(e), c) for st, (e, c) in LABEL_SUBJECT_REF.items()}
        bad = [
            i
            for i, (st, sid) in enumerate(zip(table.column("subject_type").to_pylist(),
                                              table.column("subject_id").to_pylist()))
            if st in sets and sid is not None and sid not in sets[st]
        ]
        if bad:
            out.append(("subject_id", "payments.payment_id | accounts.account_id", bad))
    return out


def reference_issue(table: pa.Table, col: str, expected: str, rows: list[int]) -> CheckIssue:
    values = table.column(col).to_pylist()
    return CheckIssue(check="reference", field=col, expected=expected, count=len(rows),
                      examples=_first(str(values[i]) for i in rows))


# ---------------------------------------------------------------------------
# Период, дни без данных
# ---------------------------------------------------------------------------


def _col_minmax(table: pa.Table | None, col: str) -> tuple[datetime | None, datetime | None]:
    if table is None or col not in table.column_names or table.num_rows == 0:
        return None, None
    mm = pc.min_max(table.column(col)).as_py()
    return mm["min"], mm["max"]


def compute_period(
    tables: dict[str, pa.Table | None], *, now: datetime, exclude: Iterable[str] = ()
) -> Period:
    """Период данных.

    from — начало дня самого раннего event_time в потоках событий (transactions, payments,
    sessions; если их нет — во всех сущностях). to — самый поздний known_at во всех сущностях
    (не позже now): на этот момент сервис знает данные, от него считается созревание.
    gaps — дни внутри периода без событий в потоках.
    """
    exclude = set(exclude)
    usable = {e: t for e, t in tables.items() if t is not None and e not in exclude}
    starts = [_col_minmax(usable.get(e), "event_time")[0] for e in ACTIVITY_ENTITIES]
    starts = [s for s in starts if s is not None]
    if not starts:
        starts = [s for s in (_col_minmax(t, "event_time")[0] for t in usable.values()) if s is not None]
    ends = [e for e in (_col_minmax(t, "known_at")[1] for t in usable.values()) if e is not None]
    if not starts or not ends:
        return Period()
    start = as_utc(min(starts))
    start = datetime(start.year, start.month, start.day, tzinfo=UTC)
    end = min(as_utc(max(ends)), now)
    if end < start:
        end = start
    days: set[date] = set()
    for e in ACTIVITY_ENTITIES:
        t = usable.get(e)
        if t is not None and "event_time" in t.column_names:
            days |= {v.date() for v in t.column("event_time").to_pylist() if v is not None}
    gaps: list[str] = []
    if days:
        d = start.date()
        while d <= end.date():
            if d not in days:
                gaps.append(d.isoformat())
            d += timedelta(days=1)
    return Period(**{"from": start, "to": end, "gaps": gaps})


def gap_issue(period: Period) -> CheckIssue | None:
    if not period.gaps:
        return None
    return CheckIssue(check="gap_days", count=len(period.gaps), examples=period.gaps[:10])


# ---------------------------------------------------------------------------
# Метки: созревание, доли
# ---------------------------------------------------------------------------


def labels_from_table(table: pa.Table) -> list[LabelRow]:
    cols = set(table.column_names)
    out: list[LabelRow] = []
    for rec in table.to_pylist():
        out.append(LabelRow.model_validate({
            "subject_type": rec["subject_type"],
            "subject_id": rec["subject_id"],
            "label": rec["label"],
            "scam_type": rec.get("scam_type") if "scam_type" in cols else None,
            "case_id": rec.get("case_id") if "case_id" in cols else None,
            "event_time": rec["event_time"],
            "known_at": rec["known_at"],
            "source": rec["source"],
        }))
    return out


def label_key(r: LabelRow) -> tuple[str, str, datetime]:
    return (r.subject_type.value, r.subject_id, r.known_at)


def merge_label_rows(*groups: Sequence[LabelRow]) -> tuple[list[LabelRow], int]:
    """Объединить метки по ключу (subject_type, subject_id, known_at).

    Точные повторы схлопываются; при конфликте одного ключа остаётся строка из более поздней
    группы. Возвращает строки и число конфликтов.
    """
    by_key: dict[tuple[str, str, datetime], LabelRow] = {}
    conflicts = 0
    for g in groups:
        for r in g:
            k = label_key(r)
            if k in by_key and by_key[k] != r:
                conflicts += 1
            by_key[k] = r
    return list(by_key.values()), conflicts


def mature_labels(
    labels: Sequence[LabelRow],
    payments: pa.Table | None,
    *,
    period_to: datetime | None,
    maturation_days: int,
) -> list[LabelRow]:
    """Созревание: HONEST с source=MATURATION, known_at = event_time + окно.

    Платёж получает HONEST, если ``event_time + окно <= period_to``, он не отменён
    (CANCELLED_BY_CUSTOMER / REJECTED остаются UNKNOWN) и до конца окна по нему не было
    ни одной метки. Метка, пришедшая позже окна (жалоба через 45 дней), не отменяет
    HONEST, а заменяет его с более поздним known_at — так обучение на прошлую дату
    видит то, что было известно тогда.

    Уже существующие строки MATURATION, которым предшествует другая метка того же
    платежа, отбрасываются (метка задним числом через POST /v1/serving/labels).
    """
    if payments is None or period_to is None:
        return list(labels)
    window = timedelta(days=maturation_days)
    other_first: dict[str, datetime] = {}
    for r in labels:
        if r.subject_type == SubjectType.PAYMENT and r.source != LabelSource.MATURATION:
            cur = other_first.get(r.subject_id)
            if cur is None or r.known_at < cur:
                other_first[r.subject_id] = r.known_at
    kept: list[LabelRow] = []
    matured: set[str] = set()
    for r in labels:
        if r.subject_type == SubjectType.PAYMENT and r.source == LabelSource.MATURATION:
            first = other_first.get(r.subject_id)
            if first is not None and first <= r.known_at:
                continue
            matured.add(r.subject_id)
        kept.append(r)

    cols = payments.column_names
    ids = payments.column("payment_id").to_pylist()
    times = payments.column("event_time").to_pylist()
    outcomes = payments.column("outcome").to_pylist() if "outcome" in cols else [None] * len(ids)
    for pid, t, outcome in zip(ids, times, outcomes):
        if pid is None or t is None or pid in matured or outcome in NOT_MATURING_OUTCOMES:
            continue
        ripe = t + window
        if ripe > period_to:
            continue
        first = other_first.get(pid)
        if first is not None and first <= ripe:
            continue
        kept.append(LabelRow(subject_type=SubjectType.PAYMENT, subject_id=pid, label=PaymentLabel.HONEST.value,
                             event_time=t, known_at=ripe, source=LabelSource.MATURATION))
        matured.add(pid)
    return kept


def label_share_issues(
    labels: Sequence[LabelRow], subjects: dict[SubjectType, int], cutoff: datetime | None
) -> list[CheckIssue]:
    """«Мало меток»: доля действующих меток-целей среди субъектов, если их меньше MIN_LABEL_COUNT."""
    eff = effective_labels(labels, cutoff)
    counts: Counter[tuple[SubjectType, str]] = Counter((k[0], r.label) for k, r in eff.items())
    out: list[CheckIssue] = []
    for st, targets in TARGET_LABELS.items():
        total = subjects.get(st, 0)
        if not total:
            continue
        for lab in targets:
            cnt = counts.get((st, lab), 0)
            if cnt < MIN_LABEL_COUNT:
                out.append(CheckIssue(check="label_share", label=lab, value=round(cnt / total, 4), count=cnt,
                                      expected=f">= {MIN_LABEL_COUNT} rows ({st.value})"))
    return out


def all_entities() -> tuple[str, ...]:
    return ENTITY_NAMES
