"""Онлайн-хранилище признаков в памяти процесса.

Снимок считается тем же SQL, что и офлайн-таблица (:mod:`ti.features.sql`), но по срезу
данных: клиент запроса, его счета и проводки, получатель (по iban_hash), устройство, метки
счёта получателя. Срез выбирается по индексам «значение ключа → номера строк», поэтому
время снимка не растёт с размером датасета.
"""

from __future__ import annotations

import logging
import math
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from ti.contracts import (
    FEATURE_SET_VERSION,
    ContractMismatch,
    Decision,
    LabelRow,
    OnlineSnapshot,
    OnlineStore,
    PaymentAction,
    PaymentRequest,
    SubjectType,
    arrow_schema,
    hash_iban,
    iban_bank_code,
    iban_country,
    iban_key_fingerprint,
    read_dataset_manifest,
    supplier_hashes,
)
from ti.features import point
from ti.features import sql as S
from ti.features.definitions import MULE_SCORE_WINDOW_HOURS
from ti.features.engine import Flags, compute_payment_records, register_all, row_to_facts, row_to_vector
from ti.features.frames import FEATURE_ENTITIES, complete_entity, connect, empty_entity, filter_known, load_entities, to_utc

_TS = pa.timestamp("us", tz="UTC")
log = logging.getLogger(__name__)

# Решения, при которых платёж уходит сразу: только он входит в историю клиента и получателя
# без подтверждения исполнения (офлайн неисполненные исходы тоже исключены — EXCLUDED_OUTCOMES).
RECORD_IMMEDIATELY: frozenset[PaymentAction] = frozenset({PaymentAction.ALLOW, PaymentAction.WARN})
_MULE_WINDOW = timedelta(hours=MULE_SCORE_WINDOW_HOURS)

_Q_SCHEMA = pa.schema(
    [
        ("payment_id", pa.string()),
        ("customer_id", pa.string()),
        ("debtor_account_id", pa.string()),
        ("amount", pa.float64()),
        ("currency", pa.string()),
        ("amount_eur", pa.float64()),
        ("iban", pa.string()),
        ("payee_country", pa.string()),
        ("payee_bank_code", pa.string()),
        ("creditor_name", pa.string()),
        ("remittance_info", pa.string()),
        ("payment_type", pa.string()),
        ("vop_result", pa.string()),
        ("vop_overridden", pa.bool_()),
        ("channel", pa.string()),
        ("device_id", pa.string()),
        ("session_id", pa.string()),
        ("t", _TS),
        ("bank_fraud_score", pa.float64()),
        ("sup_id", pa.string()),
        ("sup_name", pa.string()),
    ]
)
assert tuple(_Q_SCHEMA.names) == S.PAYMENT_QUERY_COLUMNS


def _index(table: pa.Table, key: str) -> dict[str, np.ndarray]:
    if table.num_rows == 0:
        return {}
    frame = pd.DataFrame({"k": np.asarray(table.column(key).to_pylist(), dtype=object)})
    return dict(frame.groupby("k", dropna=True, sort=False).indices)


class _IndexedTable:
    """Arrow-таблица с индексами по нескольким ключам и дописыванием строк."""

    _COMPACT_AT = 5000

    _COMBINE_AT = 32
    """Сколько кусков держит хвост дописанных строк до склейки (take по многим кускам медленнее)."""

    def __init__(self, table: pa.Table, keys: Sequence[str]) -> None:
        self.schema = table.schema
        self.keys = tuple(keys)
        self._set_base(table)
        self._delta: pa.Table = table.schema.empty_table()
        self._delta_idx: dict[str, dict[str, list[int]]] = {k: {} for k in self.keys}

    def _set_base(self, table: pa.Table) -> None:
        self._base = table.combine_chunks() if table.num_rows else table
        self._base_idx = {k: _index(self._base, k) for k in self.keys}

    @property
    def num_rows(self) -> int:
        return self._base.num_rows + self._delta.num_rows

    def append(self, rows: pa.Table) -> None:
        if rows.num_rows == 0:
            return
        rows = rows.select(self.schema.names).cast(self.schema)
        offset = self._delta.num_rows
        self._delta = pa.concat_tables([self._delta, rows])
        if self._delta.num_rows >= self._COMPACT_AT:
            self._set_base(pa.concat_tables([self._base, self._delta]))
            self._delta = self.schema.empty_table()
            self._delta_idx = {k: {} for k in self.keys}
            return
        if self._delta.column(0).num_chunks > self._COMBINE_AT:
            self._delta = self._delta.combine_chunks()
        for k in self.keys:  # индекс хвоста дописывается, а не строится заново
            idx = self._delta_idx[k]
            for i, v in enumerate(rows.column(k).to_pylist()):
                if v is not None:
                    idx.setdefault(v, []).append(offset + i)

    def select(self, **criteria: Iterable[str | None]) -> pa.Table:
        """Строки, у которых значение хотя бы одного ключа входит в переданный набор."""
        parts = []
        for table, idx in ((self._base, self._base_idx), (self._delta, self._delta_idx)):
            pos: set[int] = set()
            for key, values in criteria.items():
                index = idx[key]
                for v in values:
                    if v is not None and v in index:
                        found = index[v]
                        pos.update(found.tolist() if isinstance(found, np.ndarray) else found)
            if pos:
                parts.append(table.take(pa.array(sorted(pos), pa.int64())))
        if not parts:
            return self.schema.empty_table()
        return pa.concat_tables(parts) if len(parts) > 1 else parts[0]

    def column_values(self, column: str) -> set:
        out = set(self._base.column(column).to_pylist())
        out.update(self._delta.column(column).to_pylist())
        return out


_INDEX_KEYS: dict[str, tuple[str, ...]] = {
    "customers": ("customer_id",),
    "accounts": ("customer_id", "iban_hash", "account_id"),
    "devices": ("device_id",),
    "payees": ("customer_id", "iban_hash"),
    "transactions": ("account_id",),
    "labels": ("subject_id",),
}


class InMemoryOnlineStore:
    """Реализация ti.contracts.OnlineStore в памяти процесса.

    Строится из версии датасета (все строки с known_at <= as_of), затем обновляется
    каждым решением (record_decision), метками (add_labels) и оценками модели 3
    (load_mule_scores). Хранит профили клиентов, статистику получателей (по iban_hash),
    устройства, сессии, watchlist (iban_hash счетов с действующей меткой MULE).

    mule_score хранится историей ``account_id → [(as_of, score)]``; в снимок идёт максимум оценок
    с as_of в (t − 24 ч, t] — то же правило, что у attach_mule_scores офлайн.

    record_decision пишет в историю сразу только ALLOW / WARN; CHALLENGE, COOLING_OFF, HOLD ждут
    confirm_execution(payment_id, executed_at) (платёж исполнен; known_at = executed_at) или
    cancel_payment(payment_id) (отменён / отклонён: снимается ожидание или платёж исключается из истории).

    Входящий creditor_iban хешируется тем же ключом, что и при commit
    (сверка через DatasetManifest.iban_key_fingerprint, иначе ContractMismatch).
    Признаки snapshot() должны совпадать с build_feature_table на том же моменте.

    Снимок считается :func:`ti.features.point.payment_record` (тот же расчёт, что SQL, на Python:
    SQL в DuckDB стоит ~100 мс на запрос); срез, который тот не считает, — SQL
    (:attr:`sql_fallbacks`). ``snapshot_engine = "sql"`` — всегда SQL.

    Методы сериализуются собственной блокировкой (одно соединение DuckDB на хранилище не
    используется из двух потоков сразу); слой сборки и так вызывает их под своей.
    """

    snapshot_engine: str = "auto"
    """``"auto"`` — Python, при ``Unsupported`` — SQL; ``"sql"`` — только SQL; ``"python"`` — только Python."""

    feature_set_version: str

    def __init__(self) -> None:
        self.feature_set_version = FEATURE_SET_VERSION
        self._iban_key: bytes = b""
        self._flags = Flags()
        self._tables: dict[str, _IndexedTable] = {
            name: _IndexedTable(complete_entity(empty_entity(name), name), keys) for name, keys in _INDEX_KEYS.items()
        }
        self._out_all = _IndexedTable(self._empty_out_all(), ("customer_id", "iban", "account_id"))
        self._bank_payees: _IndexedTable = _IndexedTable(self._tables["payees"].schema.empty_table(), ("bank_code",))
        """Для типа по банку получателя: по строке payees на (bank_code, institution_type) — с
        наименьшим known_at. Результат шага на любой момент t зависит только от них."""
        self._recorded: set[str] = set()
        self._pending: dict[str, PaymentRequest] = {}
        self._withdrawn: set[str] = set()
        """Платежи из истории с неисполненным исходом: строки out_all с этим ref_id не видны."""
        self._mule: dict[str, list[tuple[datetime, float]]] = {}
        self._fx: dict[str, float] = {}
        self._clock: datetime | None = None
        self._lock = threading.RLock()
        self.sql_fallbacks = 0
        """Сколько снимков посчитано SQL, потому что point.payment_record их не считает."""
        self._empty_payments = complete_entity(empty_entity("payments"), "payments")
        # Онлайн-запрос маленький: один поток быстрее (нет ожидания планировщика потоков).
        self._con = connect(threads=1)

    # ------------------------------------------------------------------ загрузка
    def _empty_out_all(self) -> pa.Table:
        con = connect()
        try:
            for name in FEATURE_ENTITIES:
                con.register(name, complete_entity(empty_entity(name), name))
            return con.sql(S.out_all_sql()).to_arrow_table()
        finally:
            con.close()

    def _load(
        self,
        tables: Mapping[str, pa.Table],
        out_all: pa.Table,
        *,
        flags: Flags,
        iban_hash_key: bytes,
        clock: datetime | None,
    ) -> None:
        self._iban_key = iban_hash_key
        self._flags = flags
        for name, keys in _INDEX_KEYS.items():
            self._tables[name] = _IndexedTable(tables[name], keys)
        self._bank_payees = _IndexedTable(_earliest_per_bank_type(tables["payees"]), ("bank_code",))
        self._out_all = _IndexedTable(out_all, ("customer_id", "iban", "account_id"))
        self._recorded = {r for r, s in zip(out_all.column("ref_id").to_pylist(), out_all.column("src").to_pylist()) if s == "pmt"}
        self._fx = _fx_rates(tables["payments"], tables["transactions"])
        self._clock = clock

    # ------------------------------------------------------------------ протокол
    def snapshot(self, request: PaymentRequest) -> OnlineSnapshot:
        with self._lock:
            return self._snapshot(request)

    def snapshot_record(self, request: PaymentRequest, engine: str | None = None) -> dict:
        """Строка признаков снимка (как строка SQL) без изменения состояния, кроме часов хранилища.

        ``engine``: ``"python"`` — :mod:`ti.features.point` (``Unsupported``, если срез ему не
        по силам), ``"sql"`` — :func:`ti.features.sql.payment_features_sql` в DuckDB, ``None`` —
        :attr:`snapshot_engine`. Для тестов паритета двух расчётов."""
        with self._lock:
            return self._record(request, engine or self.snapshot_engine)

    def _record(self, request: PaymentRequest, engine: str) -> dict:
        t = to_utc(request.requested_at)
        self._tick(t)
        iban, country, bank = self._payee(request)
        amount_eur, _ = self._to_eur(request.amount, request.currency)
        tables = self._slice(request, iban, bank)
        out_all = self._out_all.select(customer_id=[request.customer_id], iban=[iban])
        if self._withdrawn and out_all.num_rows:
            keep = pc.invert(pc.is_in(out_all.column("ref_id"), value_set=pa.array(sorted(self._withdrawn), pa.string())))
            out_all = out_all.filter(keep)
        q = self._query_dict(request, iban, country, bank, amount_eur, t, self._supplier(request))
        session = self._session_dict(request)

        if engine != "sql":
            try:
                rows = {name: table.to_pylist() for name, table in tables.items()}
                rows["sessions"] = [session]
                return point.payment_record(
                    q, rows, out_all.to_pylist(),
                    has_remittance=self._flags.has_remittance, has_trusted_contact=self._flags.has_trusted_contact,
                )
            except point.Unsupported as exc:
                if engine == "python":
                    raise
                self.sql_fallbacks += 1
                log.debug("снимок %s считается SQL: %s", request.payment_id, exc)

        tables["sessions"] = complete_entity(pa.Table.from_pylist([session], schema=arrow_schema("sessions", stored=True)),
                                             "sessions")
        tables["payments"] = self._empty_payments
        con = self._con
        register_all(con, tables)
        con.register("out_all", out_all)
        return compute_payment_records(con, pa.Table.from_pylist([q], schema=_Q_SCHEMA), self._flags)[0]

    def _snapshot(self, request: PaymentRequest) -> OnlineSnapshot:
        t = to_utc(request.requested_at)
        _, fx_missing = self._to_eur(request.amount, request.currency)
        row = self._record(request, self.snapshot_engine)

        features = row_to_vector(row, SubjectType.PAYMENT)
        payee_account_id = row.get("payee_account_id")
        payee_score = self.mule_score_at(payee_account_id, t) if payee_account_id else None
        sender_score = self.mule_score_at(request.debtor_account_id, t)
        features["payee_mule_score"] = float(payee_score) if payee_score is not None else math.nan
        features["sender_mule_score"] = float(sender_score) if sender_score is not None else math.nan
        row["fact_payee_mule_score"] = float(payee_score) if payee_score is not None else None
        facts = row_to_facts(row)

        missing = [
            name
            for name, flag in (
                ("customer", "_has_customer"),
                ("debtor_account", "_has_account"),
                ("device", "_has_device"),
            )
            if not bool(row[flag])
        ]
        if fx_missing:
            missing.append("fx_rate")
        return OnlineSnapshot(
            payment_id=request.payment_id,
            feature_set_version=self.feature_set_version,
            features=features,
            facts=facts,
            missing=missing,
        )

    def record_decision(self, request: PaymentRequest, decision: Decision) -> None:
        """После решения: ALLOW / WARN — поручение сразу входит в историю клиента и получателя
        (known_at = requested_at); CHALLENGE / COOLING_OFF / HOLD — ждёт confirm_execution."""
        with self._lock:
            self._record_decision(request, decision)

    def _record_decision(self, request: PaymentRequest, decision: Decision) -> None:
        if request.payment_id in self._recorded:
            return
        if PaymentAction(decision.decision) not in RECORD_IMMEDIATELY:
            self._pending[request.payment_id] = request
            self._tick(to_utc(request.requested_at))
            return
        self._pending.pop(request.payment_id, None)
        self._append_payment(request)

    def confirm_execution(
        self,
        payment_id: str,
        executed_at: datetime | None = None,
        request: PaymentRequest | None = None,
    ) -> bool:
        """Платёж, остановленный решением, исполнен: он входит в историю клиента и получателя.

        ``executed_at`` — когда об исполнении узнали (known_at строки; по умолчанию requested_at):
        так же его видит офлайн-расчёт по записи исхода в хранилище событий. ``request`` — запрос
        на случай, если ожидание не пережило перезагрузку хранилища (из журнала, можно с хешем IBAN).
        False — платёж уже в истории или о нём ничего не известно.
        """
        with self._lock:
            return self._confirm_execution(payment_id, executed_at, request)

    def _confirm_execution(
        self, payment_id: str, executed_at: datetime | None, request: PaymentRequest | None
    ) -> bool:
        pending = self._pending.pop(payment_id, None)
        request = pending if pending is not None else request
        if request is None or payment_id in self._recorded:
            return False
        self._append_payment(request, known_at=executed_at)
        return True

    def cancel_payment(self, payment_id: str) -> bool:
        """Платёж не исполнен (отменён, отклонён): ожидание снимается; если он уже был в истории
        (ALLOW / WARN), он из неё исключается — офлайн такие исходы не входят в историю
        (EXCLUDED_OUTCOMES). False — платёж не ожидал и не был в истории."""
        with self._lock:
            return self._cancel_payment(payment_id)

    def _cancel_payment(self, payment_id: str) -> bool:
        was_pending = self._pending.pop(payment_id, None) is not None
        if payment_id in self._recorded and payment_id not in self._withdrawn:
            self._withdrawn.add(payment_id)
            return True
        return was_pending

    def is_recorded(self, payment_id: str) -> bool:
        """Платёж уже входит в историю клиента и получателя."""
        return payment_id in self._recorded

    def pending_payments(self) -> list[str]:
        """payment_id остановленных платежей, которые ждут подтверждения исполнения."""
        return list(self._pending)

    def _append_payment(self, request: PaymentRequest, *, known_at: datetime | None = None) -> None:
        t = to_utc(request.requested_at)
        known = max(to_utc(known_at), t) if known_at is not None else t
        self._tick(known)
        iban, country, bank = self._payee(request)
        amount_eur, _ = self._to_eur(request.amount, request.currency)
        payment = self._payment_dict(request, iban, country, bank, amount_eur, t, known, self._supplier(request))
        # out_all_sql по одному поручению без проводок — одна строка из него самого
        # (tests/features/test_point.py сверяет с SQL)
        rows = point.payment_out_row(payment)
        self._out_all.append(pa.Table.from_pylist(rows, schema=self._out_all.schema))
        self._recorded.add(request.payment_id)

    def load_mule_scores(self, scores: Mapping[str, float], as_of: datetime | None = None) -> None:
        """Оценки модели 3 по снимку счетов на ``as_of`` (по умолчанию — текущий момент хранилища).

        Слой сборки передаёт момент сетки снимков (``mule_grid_moment``), на который считалась
        таблица счетов. Оценка видна снимкам платежей с t в [as_of, as_of + 24 ч).
        """
        with self._lock:
            if as_of is None:
                as_of = self._clock if self._clock is not None else datetime.now(timezone.utc)
            moment = to_utc(as_of)
            for account_id, score in scores.items():
                if score is None or (isinstance(score, float) and math.isnan(score)):
                    continue
                history = self._mule.setdefault(str(account_id), [])
                history[:] = [(m, v) for m, v in history if m != moment]
                history.append((moment, float(score)))
                history.sort(key=lambda mv: mv[0])

    def drop_mule_scores_before(self, t: datetime) -> int:
        """Удалить оценки с as_of < t (в снимки после t + 24 ч они уже не попадут). Число удалённых."""
        t = to_utc(t)
        n = 0
        with self._lock:
            for account_id in list(self._mule):
                history = self._mule[account_id]
                kept = [(m, v) for m, v in history if m >= t]
                n += len(history) - len(kept)
                if kept:
                    history[:] = kept
                else:
                    del self._mule[account_id]
        return n

    def mule_scores_as_of(self) -> datetime | None:
        """Самый поздний момент загруженных оценок модели 3 (None — оценок нет)."""
        latest = [h[-1][0] for h in self._mule.values() if h]
        return max(latest) if latest else None

    def mule_score_at(self, account_id: str | None, t: datetime) -> float | None:
        """Максимум оценок счёта с as_of в (t − 24 ч, t]; нет таких — None."""
        if account_id is None:
            return None
        t = to_utc(t)
        values = [v for m, v in self._mule.get(str(account_id), ()) if t - _MULE_WINDOW < m <= t]
        return max(values) if values else None

    def add_labels(self, labels: Sequence[LabelRow]) -> None:
        if not labels:
            return
        rows = [
            {
                "subject_type": r.subject_type.value,
                "subject_id": r.subject_id,
                "label": r.label,
                "scam_type": r.scam_type.value if r.scam_type else None,
                "case_id": r.case_id,
                "source": r.source.value,
                "event_time": to_utc(r.event_time),
                "known_at": to_utc(r.known_at),
            }
            for r in labels
        ]
        with self._lock:
            schema = self._tables["labels"].schema
            self._tables["labels"].append(pa.Table.from_pylist(rows, schema=schema))

    # ------------------------------------------------------------------ внутреннее
    def _tick(self, t: datetime) -> None:
        if self._clock is None or t > self._clock:
            self._clock = t

    def _payee(self, request: PaymentRequest) -> tuple[str, str | None, str | None]:
        """(iban_hash, страна, код банка) получателя. Запрос из журнала или контрольного случая
        (LoggedPaymentRequest) несёт хеш вместо открытого IBAN — он берётся как есть."""
        if request.creditor_iban:
            return (hash_iban(request.creditor_iban, self._iban_key), iban_country(request.creditor_iban),
                    iban_bank_code(request.creditor_iban))
        iban_hash = getattr(request, "creditor_iban_hash", None)
        if not iban_hash:
            raise ValueError(f"{request.payment_id}: нет ни creditor_iban, ни creditor_iban_hash")
        return iban_hash, getattr(request, "creditor_country", None), getattr(request, "creditor_bank_code", None)

    def _supplier(self, request: PaymentRequest) -> tuple[str | None, str | None]:
        """(supplier_id_hash, supplier_name_hash) запроса — так же, как при commit.

        Открытые реквизиты хешируются ключом хранилища; запрос из журнала или контрольного случая
        (LoggedPaymentRequest) несёт готовые хеши. Рег. номер в запросе адаптера Jinius называется
        ``supplier_registration_number``."""
        reg_no = request.supplier_reg_no or getattr(request, "supplier_registration_number", None)
        id_hash, name_hash = supplier_hashes(
            request.supplier_tin, request.supplier_vat, reg_no, request.creditor_name, self._iban_key
        )
        return (id_hash or getattr(request, "supplier_id_hash", None),
                name_hash or getattr(request, "supplier_name_hash", None))

    def _to_eur(self, amount: float, currency: str) -> tuple[float, bool]:
        cur = currency.upper()
        if cur == "EUR":
            return float(amount), False
        rate = self._fx.get(cur)
        if rate is None:
            return float(amount), True
        return float(amount) * rate, False

    def _payees_slice(self, customer_id: str, iban: str, bank: str | None) -> pa.Table:
        """Строки payees клиента и IBAN плюс представители банка получателя (без повторов)."""
        main = self._tables["payees"].select(customer_id=[customer_id], iban_hash=[iban])
        if bank is None:
            return main
        reps = self._bank_payees.select(bank_code=[bank])
        if reps.num_rows == 0:
            return main
        dup = pc.or_kleene(pc.equal(reps.column("customer_id"), customer_id),
                           pc.equal(reps.column("iban_hash"), iban))
        reps = reps.filter(pc.invert(pc.fill_null(dup, False)))
        return pa.concat_tables([main, reps]) if reps.num_rows else main

    def _slice(self, request: PaymentRequest, iban: str, bank: str | None = None) -> dict[str, pa.Table]:
        acc = self._tables["accounts"]
        accounts = acc.select(
            customer_id=[request.customer_id], account_id=[request.debtor_account_id], iban_hash=[iban]
        )
        ids = accounts.column("account_id").to_pylist()
        cust_ids = accounts.column("customer_id").to_pylist()
        hashes = accounts.column("iban_hash").to_pylist()
        own_accounts = [a for a, c in zip(ids, cust_ids) if c == request.customer_id]
        payee_accounts = [a for a, h in zip(ids, hashes) if h == iban]
        return {  # sessions (из запроса) и payments (пусто) добавляет расчёт SQL
            "customers": self._tables["customers"].select(customer_id=[request.customer_id]),
            "accounts": accounts,
            "devices": self._tables["devices"].select(device_id=[request.device_id]),
            "payees": self._payees_slice(request.customer_id, iban, bank),
            "transactions": self._tables["transactions"].select(
                account_id=list({*own_accounts, request.debtor_account_id})
            ),
            "labels": self._tables["labels"].select(subject_id=payee_accounts),
        }

    @staticmethod
    def _session_dict(request: PaymentRequest) -> dict:
        s = request.session
        t = to_utc(request.requested_at)
        row = {
            "session_id": s.session_id,
            "customer_id": request.customer_id,
            "device_id": request.device_id,
            "login_at": to_utc(s.login_at),
            "payee_added_in_session": s.payee_added_in_session,
            "iban_pasted": s.iban_pasted,
            "limit_changed_in_session": s.limit_changed_in_session,
            "password_reset_last_7d": s.password_reset_last_7d,
            "on_active_call": s.on_active_call,
            "remote_access_active": s.remote_access_active,
            "screen_sharing_active": s.screen_sharing_active,
            "ip_country": s.ip_country,
            "vpn_or_proxy": s.vpn_or_proxy,
            "session_duration_s": s.session_duration_s,
            "amount_pasted": s.amount_pasted,
            "event_time": to_utc(s.login_at),
            "known_at": t,
        }
        return row

    @staticmethod
    def _query_dict(
        request: PaymentRequest,
        iban: str,
        country: str | None,
        bank: str | None,
        amount_eur: float,
        t: datetime,
        supplier: tuple[str | None, str | None],
    ) -> dict:
        row = {
            "payment_id": request.payment_id,
            "customer_id": request.customer_id,
            "debtor_account_id": request.debtor_account_id,
            "amount": float(request.amount),
            "currency": request.currency,
            "amount_eur": amount_eur,
            "iban": iban,
            "payee_country": country,
            "payee_bank_code": bank,
            "creditor_name": request.creditor_name,
            "remittance_info": request.remittance_info,
            "payment_type": request.payment_type.value,
            "vop_result": request.vop_result.value,
            "vop_overridden": request.vop_overridden,
            "channel": request.channel.value,
            "device_id": request.device_id,
            "session_id": request.session.session_id,
            "t": t,
            "bank_fraud_score": request.bank_fraud_score,
            "sup_id": supplier[0],
            "sup_name": supplier[1],
        }
        return row

    @staticmethod
    def _payment_dict(
        request: PaymentRequest,
        iban: str,
        country: str | None,
        bank: str | None,
        amount_eur: float,
        t: datetime,
        known_at: datetime,
        supplier: tuple[str | None, str | None],
    ) -> dict:
        row = {
            "payment_id": request.payment_id,
            "customer_id": request.customer_id,
            "debtor_account_id": request.debtor_account_id,
            "amount": float(request.amount),
            "currency": request.currency,
            "amount_eur": amount_eur,
            "creditor_iban_hash": iban,
            "creditor_country": country,
            "creditor_bank_code": bank,
            "creditor_name": request.creditor_name,
            "creditor_bic": request.creditor_bic,
            "remittance_info": request.remittance_info,
            "payment_type": request.payment_type.value,
            "vop_result": request.vop_result.value,
            "vop_overridden": request.vop_overridden,
            "channel": request.channel.value,
            "device_id": request.device_id,
            "session_id": request.session.session_id,
            "requested_at": t,
            "mode": request.mode.value if request.mode else None,
            "bank_fraud_score": request.bank_fraud_score,
            # В историю попадают только ушедшие платежи (ALLOW / WARN сразу, остановленные — после
            # confirm_execution): для признаков поставщика это исполненный платёж.
            "outcome": "EXECUTED",
            "transaction_id": None,
            "supplier_id_hash": supplier[0],
            "supplier_name_hash": supplier[1],
            "event_time": t,
            "known_at": known_at,
        }
        return row


def _earliest_per_bank_type(payees: pa.Table) -> pa.Table:
    """Строки payees с наименьшим known_at на каждую пару (bank_code, institution_type)."""
    if payees.num_rows == 0:
        return payees
    frame = pd.DataFrame({
        "b": np.asarray(payees.column("bank_code").to_pylist(), dtype=object),
        "it": np.asarray(payees.column("institution_type").to_pylist(), dtype=object),
        "k": payees.column("known_at").to_pandas(),
    })
    frame = frame[frame["b"].notna() & frame["k"].notna()]
    if frame.empty:
        return payees.schema.empty_table()
    pos = frame.groupby(["b", "it"], dropna=False, sort=False)["k"].idxmin()
    return payees.take(pa.array(sorted(int(i) for i in pos), pa.int64()))


def _fx_rates(payments: pa.Table, transactions: pa.Table) -> dict[str, float]:
    """Курс валюта → EUR по последней (по known_at) операции в этой валюте."""
    frames = []
    for table in (payments, transactions):
        if table.num_rows:
            frames.append(table.select(["currency", "amount", "amount_eur", "known_at"]).to_pandas())
    if not frames:
        return {}
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["currency"].astype(str).str.upper() != "EUR") & (df["amount"] > 0) & df["amount_eur"].notna()]
    if df.empty:
        return {}
    df = df.sort_values("known_at")
    last = df.groupby(df["currency"].astype(str).str.upper()).tail(1)
    return {str(c).upper(): float(e / a) for c, a, e in zip(last["currency"], last["amount"], last["amount_eur"])}


def build_online_store(
    dataset_dir: Path,
    *,
    iban_hash_key: bytes,
    as_of: datetime | None = None,
) -> OnlineStore:
    """Построить онлайн-хранилище из версии датасета на момент ``as_of`` (None — конец данных).

    Сессия запроса берётся из PaymentRequest.session; устройство — из devices по
    (request.device_id, customer_id); нет записи → признаки устройства NaN, snapshot.missing непуст.
    """
    dataset_dir = Path(dataset_dir)
    manifest = read_dataset_manifest(dataset_dir)
    fingerprint = iban_key_fingerprint(iban_hash_key)
    if fingerprint != manifest.iban_key_fingerprint:
        raise ContractMismatch(
            f"dataset {manifest.dataset_id}: IBAN хешированы другим ключом "
            f"(отпечаток {manifest.iban_key_fingerprint}, передан {fingerprint})"
        )
    tables, present = load_entities(dataset_dir)
    tables = {name: filter_known(table, as_of, name) for name, table in tables.items()}
    con = connect()
    try:
        register_all(con, tables)
        out_all = con.sql(S.out_all_sql()).to_arrow_table()
    finally:
        con.close()
    flags = Flags.from_present(present)
    # В онлайне назначение платежа всегда приходит полем запроса (null = пустое).
    flags = Flags(
        has_remittance=True,
        has_trusted_contact=flags.has_trusted_contact,
        has_tx_remittance=flags.has_tx_remittance,
    )
    store = InMemoryOnlineStore()
    store._load(
        tables,
        out_all,
        flags=flags,
        iban_hash_key=iban_hash_key,
        clock=to_utc(as_of) if as_of is not None else (to_utc(manifest.period.to) if manifest.period.to else None),
    )
    return store


def empty_online_store(*, iban_hash_key: bytes, as_of: datetime | None = None) -> OnlineStore:
    """Онлайн-хранилище без истории (движок без SERVING-версий): каждый клиент — без истории,
    признаки истории — как для нового клиента (snapshot.missing непуст)."""
    store = InMemoryOnlineStore()
    tables = {name: complete_entity(empty_entity(name), name) for name in FEATURE_ENTITIES}
    store._load(
        tables,
        store._empty_out_all(),
        flags=Flags(has_remittance=True),
        iban_hash_key=iban_hash_key,
        clock=to_utc(as_of) if as_of is not None else None,
    )
    return store
