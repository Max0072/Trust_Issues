"""Схемы сущностей контракта загрузки (data-spec.md, «Контракт загрузки данных»).

Две формы одной сущности:

* **upload** — файл, который присылает источник (банк, генератор): IBAN открытым текстом;
* **stored** — то, что лежит в версии датасета после ``commit``: вместо IBAN —
  ``*_hash`` (HMAC ключом банка) и производные ``*_country`` / ``*_bank_code``,
  открытого IBAN нет.

Во всех файлах обязательны ``event_time`` и ``known_at`` (UTC, ``known_at >= event_time``).
``required`` — колонка обязана присутствовать в файле; ``nullable`` — допустим пропуск.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import asdict, dataclass, field, replace
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.parquet as pq

from ti.contracts import enums as E
from ti.contracts.versions import ContractMismatch


class ColumnType(StrEnum):
    STRING = "string"
    INT = "int"
    FLOAT = "float"  # decimal из спецификации хранится как float64
    BOOL = "bool"
    DATETIME = "datetime"  # timestamp[us, tz=UTC]
    DATE = "date"  # date32
    JSON = "json"  # строка с JSON


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    type: ColumnType
    required: bool
    nullable: bool
    enum: tuple[str, ...] | None = None
    description: str = ""


@dataclass(frozen=True)
class EntitySpec:
    name: str
    key: tuple[str, ...]
    columns: tuple[ColumnSpec, ...]
    description: str = ""
    # Обязательна ли сама сущность в загрузке (decisions — нет).
    entity_required: bool = True
    # Ссылки: колонка -> (сущность, колонка). Проверяются при commit (error).
    references: dict[str, tuple[str, str]] = field(default_factory=dict)

    def column(self, name: str) -> ColumnSpec:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name}: no column {name}")

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    @property
    def required_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.required]


def _vals(enum_cls: type[StrEnum]) -> tuple[str, ...]:
    return tuple(e.value for e in enum_cls)


def _c(
    name: str,
    type_: ColumnType,
    required: bool = True,
    nullable: bool | None = None,
    enum: type[StrEnum] | None = None,
    description: str = "",
) -> ColumnSpec:
    return ColumnSpec(
        name=name,
        type=type_,
        required=required,
        nullable=(not required) if nullable is None else nullable,
        enum=_vals(enum) if enum else None,
        description=description,
    )


S, I, F, B, DT, D, J = (
    ColumnType.STRING,
    ColumnType.INT,
    ColumnType.FLOAT,
    ColumnType.BOOL,
    ColumnType.DATETIME,
    ColumnType.DATE,
    ColumnType.JSON,
)

_SERVICE = (
    _c("event_time", DT, description="When the event happened (UTC)"),
    _c("known_at", DT, description="When the bank learned of it and could use it (UTC), >= event_time"),
)

# Реквизиты поставщика (payees, payments). При commit → supplier_id_hash (см. SUPPLIER_COLUMNS).
_SUPPLIER_IDS = (
    _c("supplier_tin", S, required=False, description="Supplier TIN; on commit → supplier_id_hash"),
    _c("supplier_vat", S, required=False, description="Supplier VAT number; on commit → supplier_id_hash"),
    _c("supplier_reg_no", S, required=False,
       description="Company registration number; on commit → supplier_id_hash"),
)

# ---------------------------------------------------------------------------
# Upload-схемы. Порядок колонок = порядок в спецификации.
# ---------------------------------------------------------------------------

CUSTOMERS = EntitySpec(
    name="customers",
    key=("customer_id",),
    description="Customer — customer and KYC. event_time = start of relationship / KYC change.",
    columns=(
        _c("customer_id", S),
        _c("customer_type", S, enum=E.CustomerType),
        _c("age", I, description="Full years (or midpoint of a 5-year band)"),
        _c("customer_since", D),
        _c("residency_country", S, description="ISO 3166 alpha-2"),
        _c("kyc_risk_rating", S, enum=E.KycRiskRating),
        _c("employment_status", S, enum=E.EmploymentStatus),
        _c("income_band_monthly_eur", S, enum=E.IncomeBand),
        _c("primary_channel", S, enum=E.Channel),
        _c("digital_since", D, required=False),
        _c("self_declared_vulnerability", B, required=False),
        _c("protection_mode", S, enum=E.ProtectionMode),
        _c("trusted_contact_id", S, required=False),
        _c("previous_fraud_victim", B, required=False),
        _c("display_name", S),
        *_SERVICE,
    ),
)

ACCOUNTS = EntitySpec(
    name="accounts",
    key=("account_id",),
    description="Account — customer account at BoC. balance — balance at known_at. event_time = opened_at.",
    references={"customer_id": ("customers", "customer_id")},
    columns=(
        _c("account_id", S),
        _c("customer_id", S),
        _c("iban", S, nullable=True,
           description="Plain IBAN; replaced with iban_hash on commit. Empty — the account has no IBAN "
                       "(card account CARD): the account is not matched to transaction counterparties (1.3)"),
        _c("account_type", S, enum=E.AccountType),
        _c("currency", S, description="ISO 4217"),
        _c("balance", F),
        _c("opened_at", D),
        _c("daily_limit", F, required=False),
        _c("limit_changed_at", DT, required=False),
        *_SERVICE,
    ),
)

DEVICES = EntitySpec(
    name="devices",
    # Одно устройство может быть у нескольких клиентов (общие устройства дропов),
    # поэтому ключ — пара device_id + customer_id (DeviceLink из data-spec.md).
    key=("device_id", "customer_id"),
    description="Device / DeviceLink. event_time = first_seen_at.",
    references={"customer_id": ("customers", "customer_id")},
    columns=(
        _c("device_id", S, description="Fingerprint hash"),
        _c("customer_id", S),
        _c("first_seen_at", DT),
        _c("platform", S, enum=E.Platform),
        _c("is_trusted", B),
        _c("remote_access_detected", B, required=False),
        _c("ip_hash", S, required=False, description="DeviceLink.ip_hash"),
        *_SERVICE,
    ),
)

SESSIONS = EntitySpec(
    name="sessions",
    key=("session_id",),
    description="Session. customer_id and device_id added in the file for linking. event_time = login_at.",
    references={"customer_id": ("customers", "customer_id")},
    columns=(
        _c("session_id", S),
        _c("customer_id", S, description="Added to Session to link it to the customer"),
        _c("device_id", S, required=False),
        _c("login_at", DT),
        _c("payee_added_in_session", B),
        _c("iban_pasted", B, required=False),
        _c("limit_changed_in_session", B, required=False),
        _c("password_reset_last_7d", B, required=False),
        _c("on_active_call", B, required=False, description="null = unknown, not false"),
        _c("remote_access_active", B, required=False),
        _c("screen_sharing_active", B, required=False),
        _c("ip_country", S, required=False),
        _c("vpn_or_proxy", B, required=False),
        _c("session_duration_s", I, required=False),
        _c("amount_pasted", B, required=False),
        *_SERVICE,
    ),
)

PAYEES = EntitySpec(
    name="payees",
    key=("payee_id",),
    description=(
        "Payee — customer–IBAN pair. first_paid_at/payments_count/total_paid_eur — snapshot at known_at; "
        "point-in-time features are computed from transactions, not from these fields. event_time = created_at."
    ),
    references={"customer_id": ("customers", "customer_id")},
    columns=(
        _c("payee_id", S),
        _c("customer_id", S),
        _c("iban", S, description="Plain IBAN; on commit → iban_hash"),
        _c("name", S),
        _c("bank_bic", S, required=False, description="Optional (B2B exports often lack BIC)"),
        _c("bank_country", S, description="ISO 3166, from IBAN"),
        _c("institution_type", S, enum=E.InstitutionType),
        _c("first_paid_at", DT, required=True, nullable=True, description="null = new recipient"),
        _c("payments_count", I),
        _c("total_paid_eur", F),
        _c("is_own_account", B),
        _c("created_at", DT, required=False, description="When the recipient was added"),
        _c("name_type", S, required=False, enum=E.PayeeNameType),
        *_SUPPLIER_IDS,
        *_SERVICE,
    ),
)

TRANSACTIONS = EntitySpec(
    name="transactions",
    key=("transaction_id",),
    description="Transaction — booked transactions. event_time = booking_datetime.",
    references={"account_id": ("accounts", "account_id")},
    columns=(
        _c("transaction_id", S),
        _c("account_id", S),
        _c("booking_datetime", DT),
        _c("direction", S, enum=E.Direction),
        _c("amount", F, description="In transaction currency"),
        _c("currency", S),
        _c("amount_eur", F, description="Amount in EUR (format: EUR plus the original amount and currency)"),
        _c("counterparty_iban", S, nullable=True,
           description="On commit → counterparty_iban_hash. Empty — counterparty unknown (statement without "
                       "account details, as in the BoC sandbox): the transaction is not linked to any recipient or "
                       "sender and is not merged with other empty ones (1.3)"),
        _c("counterparty_name", S, nullable=True, description="Empty — counterparty name unknown (1.3)"),
        _c("payment_type", S, nullable=True, enum=E.PaymentType,
           description="Empty — type unknown: neither CARD nor a transfer; the transaction is not part of the "
                       "customer's transfer history (1.3)"),
        _c("category", S, required=False, enum=E.TransactionCategory),
        _c("channel", S, required=False, enum=E.Channel),
        _c("remittance_info", S, required=False),
        _c("fraud_label", S, required=False, enum=E.FraudLabel, description="Synthetic only"),
        _c("device_id", S, required=False),
        _c("balance_after", F, nullable=True,
           description="Balance after the transaction. Empty — unknown (statement without balance, or it cannot be "
                       "derived correctly, as in the BoC sandbox): balance features for such a transaction are NaN (1.4)"),
        *_SERVICE,
    ),
)

PAYMENTS = EntitySpec(
    name="payments",
    key=("payment_id",),
    description=(
        "PaymentRequest, flattened: a session_id reference instead of the session object. "
        "Payment orders, including cancelled ones. event_time = requested_at."
    ),
    references={
        "customer_id": ("customers", "customer_id"),
        "debtor_account_id": ("accounts", "account_id"),
        "session_id": ("sessions", "session_id"),
    },
    columns=(
        _c("payment_id", S),
        _c("customer_id", S),
        _c("debtor_account_id", S),
        _c("amount", F),
        _c("currency", S),
        _c("amount_eur", F),
        _c("creditor_iban", S, description="On commit → creditor_iban_hash"),
        _c("creditor_name", S),
        _c("creditor_bic", S, required=False),
        _c("remittance_info", S, required=False),
        _c("payment_type", S, enum=E.PaymentType),
        _c("vop_result", S, enum=E.VopResult),
        _c("vop_overridden", B),
        _c("channel", S, enum=E.Channel),
        _c("device_id", S, required=False, description="Optional (B2B): missing → device features NaN"),
        _c("session_id", S, required=False, description="Optional (B2B): missing → session features NaN"),
        _c("requested_at", DT),
        _c("mode", S, required=False, enum=E.DecisionMode),
        _c("bank_fraud_score", F, required=False),
        _c("outcome", S, required=False, enum=E.PaymentOutcome),
        _c("transaction_id", S, required=False, description="Booked transaction, if the payment was executed"),
        _c("holdout", B, required=False,
           description="Service column (export-serving): the payment was in the holdout — let through regardless "
                       "of the score. Not a feature; training may weight these rows."),
        _c("holdout_share", F, required=False,
           description="Service column (export-serving): holdout_share of the decision config that decided it."),
        *_SUPPLIER_IDS,
        *_SERVICE,
    ),
)

DECISIONS = EntitySpec(
    name="decisions",
    key=("decision_id",),
    entity_required=False,
    description="Past decisions (optional; not used by the models). event_time = decision time.",
    references={"payment_id": ("payments", "payment_id")},
    columns=(
        _c("decision_id", S),
        _c("payment_id", S),
        _c("decision", S, enum=E.PaymentAction),
        _c("risk_score", F),
        _c("scam_type_guess", S, required=False, enum=E.ScamTypeGuess),
        _c("action_type", S, required=False, enum=E.PaymentAction),
        _c("flow_id", S, required=False, enum=E.FlowId),
        _c("reasons", J, required=False, description="JSON [{code, weight, text}]"),
        _c("model_version", S),
        _c("mode", S, enum=E.DecisionMode),
        _c("latency_ms", I, required=False),
        *_SERVICE,
    ),
)

LABELS = EntitySpec(
    name="labels",
    key=("subject_type", "subject_id", "known_at"),
    description="Labels (data-spec.md, \"Labels\"). The row with the latest known_at is in effect.",
    columns=(
        _c("subject_type", S, enum=E.SubjectType),
        _c("subject_id", S),
        _c(
            "label",
            S,
            description="PaymentLabel for PAYMENT, AccountLabel for ACCOUNT",
        ),
        _c("scam_type", S, required=False, enum=E.ScamType),
        _c("case_id", S, required=False),
        _c("source", S, enum=E.LabelSource),
        *_SERVICE,
    ),
)
# label — объединение двух перечислений; проверка по subject_type делается в datasets.
LABEL_VALUES: tuple[str, ...] = _vals(E.PaymentLabel) + _vals(E.AccountLabel)

ENTITY_SPECS: dict[str, EntitySpec] = {
    s.name: s
    for s in (CUSTOMERS, ACCOUNTS, DEVICES, SESSIONS, PAYEES, TRANSACTIONS, PAYMENTS, DECISIONS, LABELS)
}
ENTITY_NAMES: tuple[str, ...] = tuple(ENTITY_SPECS)

# ---------------------------------------------------------------------------
# IBAN: хеширование при приёме и производные колонки
# ---------------------------------------------------------------------------

# entity -> raw колонка -> (hash, country | None, bank_code | None)
IBAN_COLUMNS: dict[str, dict[str, tuple[str, str | None, str | None]]] = {
    "accounts": {"iban": ("iban_hash", None, None)},
    "payees": {"iban": ("iban_hash", None, "bank_code")},
    "transactions": {
        "counterparty_iban": (
            "counterparty_iban_hash",
            "counterparty_country",
            "counterparty_bank_code",
        )
    },
    "payments": {"creditor_iban": ("creditor_iban_hash", "creditor_country", "creditor_bank_code")},
}

# Длина кода банка в начале BBAN по стране; по умолчанию 4.
_IBAN_BANK_CODE_LEN: dict[str, int] = {
    "CY": 3, "GR": 3, "DE": 8, "AT": 5, "LT": 5, "LV": 4, "EE": 2, "GB": 4, "IE": 4,
    "NL": 4, "FR": 5, "ES": 4, "IT": 6, "PT": 4, "BE": 3, "LU": 3, "MT": 4, "BG": 4,
}


def normalize_iban(iban: str) -> str:
    return "".join(iban.split()).upper()


def hash_iban(iban: str, key: bytes) -> str:
    """HMAC-SHA256 нормализованного IBAN ключом банка. Формат: ``ih_`` + 32 hex."""
    digest = hmac.new(key, normalize_iban(iban).encode(), hashlib.sha256).hexdigest()
    return "ih_" + digest[:32]


def iban_key_fingerprint(key: bytes) -> str:
    """Отпечаток ключа (не сам ключ): сверка, что датасет и онлайн-хранилище хешируют одинаково."""
    return hashlib.sha256(b"ti-iban-key:" + key).hexdigest()[:16]


def iban_country(iban: str) -> str:
    return normalize_iban(iban)[:2]


def iban_bank_code(iban: str) -> str:
    """Код банка из IBAN: страна + первые N символов BBAN (``CY:002``)."""
    n = normalize_iban(iban)
    country = n[:2]
    length = _IBAN_BANK_CODE_LEN.get(country, 4)
    return f"{country}:{n[4 : 4 + length]}"


# ---------------------------------------------------------------------------
# Поставщик: ключ для признаков модели 1 (supplier_*)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SupplierColumns:
    """Откуда в сущности берутся реквизиты поставщика и куда пишутся их хеши (stored-форма)."""

    id_columns: tuple[str, ...]
    """Колонки реквизитов в порядке приоритета (первый непустой — ключ)."""
    name_column: str
    """Имя получателя: запасной ключ, если реквизитов нет."""
    id_hash: str | None
    name_hash: str


SUPPLIER_ID_FIELDS: tuple[str, ...] = ("supplier_tin", "supplier_vat", "supplier_reg_no")
SUPPLIER_ID_HASH = "supplier_id_hash"
SUPPLIER_NAME_HASH = "supplier_name_hash"

SUPPLIER_COLUMNS: dict[str, SupplierColumns] = {
    "payees": SupplierColumns(SUPPLIER_ID_FIELDS, "name", SUPPLIER_ID_HASH, SUPPLIER_NAME_HASH),
    "payments": SupplierColumns(SUPPLIER_ID_FIELDS, "creditor_name", SUPPLIER_ID_HASH, SUPPLIER_NAME_HASH),
    "transactions": SupplierColumns((), "counterparty_name", None, SUPPLIER_NAME_HASH),
}

# Правовая форма в имени поставщика: не часть ключа («Olive Supplies Ltd» = «OLIVE SUPPLIES»).
_LEGAL_FORMS: frozenset[str] = frozenset({
    "ltd", "limited", "llc", "plc", "inc", "co", "company", "corp", "corporation", "sa", "ag", "gmbh",
    "bv", "srl", "llp", "lp", "oy", "ab", "as", "nv", "spa", "sarl", "λτδ", "εταιρεια", "εταιρία", "ооо",
})


def normalize_supplier_id(value: object) -> str | None:
    """Реквизит без пробелов, пунктуации и регистра (``CY 1234-5678 X`` → ``CY12345678X``)."""
    if value is None:
        return None
    s = re.sub(r"[\W_]", "", str(value)).upper()
    return s or None


def normalize_supplier_name(name: object) -> str | None:
    """Имя без правовой формы, регистра, пунктуации и пробелов (``Olive Supplies Ltd.`` → ``olivesupplies``)."""
    if name is None:
        return None
    words = re.findall(r"\w+", str(name).lower())
    s = "".join(w for w in words if w not in _LEGAL_FORMS)
    return s or None


def supplier_id(*values: object) -> str | None:
    """Первый непустой нормализованный реквизит (TIN, VAT, рег. номер — в этом порядке)."""
    for v in values:
        n = normalize_supplier_id(v)
        if n:
            return n
    return None


def hash_supplier_key(kind: str, value: str, key: bytes) -> str:
    """HMAC-SHA256 ключом банка, как :func:`hash_iban`. ``kind`` — ``id`` или ``name``.
    Формат: ``sk_`` + 32 hex."""
    digest = hmac.new(key, f"supplier-{kind}:{value}".encode(), hashlib.sha256).hexdigest()
    return "sk_" + digest[:32]


def supplier_hashes(
    tin: object, vat: object, reg_no: object, name: object, key: bytes
) -> tuple[str | None, str | None]:
    """(supplier_id_hash, supplier_name_hash) по реквизитам и имени; None — нет данных.

    Ключ поставщика для признаков — ``supplier_id_hash``, если он есть, иначе ``supplier_name_hash``
    (см. ti.features: при сравнении двух событий реквизиты сравниваются, когда они есть у обоих)."""
    sid = supplier_id(tin, vat, reg_no)
    sname = normalize_supplier_name(name)
    return (
        hash_supplier_key("id", sid, key) if sid else None,
        hash_supplier_key("name", sname, key) if sname else None,
    )


def stored_spec(entity: str) -> EntitySpec:
    """Схема сущности в версии датасета: IBAN-колонки заменены хешем и производными,
    реквизиты поставщика — хешами ``supplier_id_hash`` / ``supplier_name_hash`` (необязательные)."""
    spec = ENTITY_SPECS[entity]
    mapping = IBAN_COLUMNS.get(entity, {})
    sup = SUPPLIER_COLUMNS.get(entity)
    if not mapping and sup is None:
        return spec
    cols: list[ColumnSpec] = []
    for c in spec.columns:
        if sup is not None and c.name in sup.id_columns:
            continue
        if sup is not None and c.name == "event_time":
            if sup.id_hash:
                cols.append(_c(sup.id_hash, S, required=False,
                               description="HMAC of the first non-empty supplier identifier (TIN, VAT, reg. number)"))
            cols.append(_c(sup.name_hash, S, required=False,
                           description=f"HMAC of normalized {sup.name_column} (without legal form)"))
        if c.name not in mapping:
            cols.append(c)
            continue
        hash_col, country_col, bank_col = mapping[c.name]
        cols.append(replace(c, name=hash_col, description=f"HMAC of {c.name}"))
        if country_col:
            cols.append(_c(country_col, S, required=True, nullable=True, description=f"Country from {c.name}"))
        if bank_col:
            cols.append(_c(bank_col, S, required=True, nullable=True, description=f"Bank code from {c.name}"))
    return replace(spec, columns=tuple(cols))


# ---------------------------------------------------------------------------
# Arrow-схемы и запись/чтение файлов сущностей
# ---------------------------------------------------------------------------

_ARROW: dict[ColumnType, pa.DataType] = {
    ColumnType.STRING: pa.string(),
    ColumnType.INT: pa.int64(),
    ColumnType.FLOAT: pa.float64(),
    ColumnType.BOOL: pa.bool_(),
    ColumnType.DATETIME: pa.timestamp("us", tz="UTC"),
    ColumnType.DATE: pa.date32(),
    ColumnType.JSON: pa.string(),
}


def arrow_type(t: ColumnType) -> pa.DataType:
    return _ARROW[t]


def arrow_schema(entity: str, stored: bool = True, columns: Iterable[str] | None = None) -> pa.Schema:
    """Arrow-схема сущности. ``columns`` — подмножество (необязательные колонки можно не присылать)."""
    spec = stored_spec(entity) if stored else ENTITY_SPECS[entity]
    wanted = set(columns) if columns is not None else None
    return pa.schema(
        [
            pa.field(c.name, arrow_type(c.type), nullable=c.nullable)
            for c in spec.columns
            if wanted is None or c.name in wanted
        ]
    )


def conform_table(table: pa.Table, entity: str, stored: bool = True) -> pa.Table:
    """Привести таблицу к схеме сущности: проверить колонки, привести типы, упорядочить.

    Бросает ContractMismatch, если нет обязательной колонки или есть неизвестная.
    Необязательные отсутствующие колонки не добавляются.
    """
    spec = stored_spec(entity) if stored else ENTITY_SPECS[entity]
    names = set(table.column_names)
    missing = [c for c in spec.required_columns if c not in names]
    unknown = sorted(names - set(spec.column_names))
    if missing or unknown:
        raise ContractMismatch(
            f"{entity}: missing required columns {missing}, unknown columns {unknown}"
        )
    present = [c for c in spec.column_names if c in names]
    schema = arrow_schema(entity, stored, present)
    return table.select(present).cast(schema)


def write_entity(path: Path, data: Any, entity: str, stored: bool = True) -> int:
    """Записать сущность в Parquet по схеме контракта. ``data`` — pa.Table или pandas.DataFrame.

    Возвращает число строк.
    """
    table = data if isinstance(data, pa.Table) else pa.Table.from_pandas(data, preserve_index=False)
    table = conform_table(table, entity, stored)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return table.num_rows


def read_entity(path: Path, entity: str, stored: bool = True) -> pa.Table:
    """Прочитать Parquet сущности и проверить его по схеме контракта."""
    return conform_table(pq.read_table(path), entity, stored)


def entity_specs_as_dict(stored: bool = False) -> dict[str, Any]:
    """Все схемы сущностей в виде JSON-совместимого словаря (для contracts/schemas)."""
    out: dict[str, Any] = {}
    for name in ENTITY_NAMES:
        spec = stored_spec(name) if stored else ENTITY_SPECS[name]
        d = asdict(spec)
        d["references"] = {k: list(v) for k, v in spec.references.items()}
        out[name] = d
    return out
