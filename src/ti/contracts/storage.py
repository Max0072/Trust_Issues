"""Интерфейсы хранилищ (без реализации): состояние сервиса, реестр, конфигурации решений,
журнал решений, запуски обучения, watchlist, аудит.

Реализации — пакет ``ti.storage`` (``files``: формат файлов в TI_DATA_DIR прежний;
``postgres``: psycopg 3). Модуль получает нужное хранилище аргументом от слоя сборки и не
знает, какая реализация за ним. Датасеты, таблицы признаков и пакеты моделей остаются
файлами в TI_DATA_DIR и сюда не входят.

Общие правила:
- нет записи → :class:`NotFound` (подкласс FileNotFoundError: HTTP 404);
- запись с уже занятым ключом или нарушение условия (цепочка аудита) → :class:`StorageConflict`;
- постраничная выдача: ``limit`` записей и ``next_cursor`` (None — страниц больше нет);
  курсор непрозрачен, передаётся обратно как есть и действует только в той же реализации.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime
from typing import Any, Generic, Literal, Protocol, Sequence, TypeVar, runtime_checkable

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from ti.contracts.artifacts import DecisionConfig, DecisionRecord
from ti.contracts.enums import DecisionEventType, DecisionMode, PaymentAction
from ti.contracts.service import RegistryState, TrainingRun

T = TypeVar("T")

DEFAULT_PAGE_LIMIT = 100
MAX_PAGE_LIMIT = 1000


class NotFound(FileNotFoundError):
    """Записи нет."""


class StorageConflict(Exception):
    """Ключ уже занят или нарушено условие записи (например, prev_hash аудита не совпал с последним)."""


class Page(BaseModel, Generic[T]):
    """Страница выборки: записи и курсор следующей страницы (None — это последняя)."""

    items: list[T]
    next_cursor: str | None = None


# ---------------------------------------------------------------------------
# Состояние сервиса
# ---------------------------------------------------------------------------

SERVICE_MODE_KEY = "service_mode"
"""Ключ состояния: режим сервиса (:class:`ServiceModeState`)."""


class ServiceModeState(BaseModel):
    """Значение ключа ``service_mode``: режим SHADOW/LIVE, кто и когда поменял."""

    model_config = ConfigDict(extra="forbid")

    mode: DecisionMode
    changed_at: AwareDatetime
    changed_by: str
    reason: str = ""


@runtime_checkable
class ServiceStateStore(Protocol):
    """Ключ → JSON-значение (dict, list, str, число, bool). Переживает перезапуск."""

    def get(self, key: str) -> Any | None:
        """Значение ключа; нет → None."""
        ...

    def set(self, key: str, value: Any) -> None:
        """Записать значение (заменяет прежнее)."""
        ...

    def delete(self, key: str) -> bool:
        """Удалить ключ; False — его не было."""
        ...

    def items(self) -> dict[str, Any]:
        """Все ключи и значения."""
        ...


# ---------------------------------------------------------------------------
# Реестр моделей
# ---------------------------------------------------------------------------


@runtime_checkable
class RegistryStore(Protocol):
    """Состояние реестра (RegistryState) целиком. Логику статусов ведёт модуль registry."""

    def load(self) -> RegistryState:
        """Текущее состояние; пусто → RegistryState()."""
        ...

    def transaction(self) -> AbstractContextManager[RegistryState]:
        """Прочитать → изменить → записать атомарно: ``with store.transaction() as state: ...``.

        Изменённое ``state`` сохраняется целиком при выходе без исключения; при исключении
        хранилище не меняется. Одновременные транзакции (потоки, процессы) выполняются по
        очереди. Повторный вход в том же потоке — та же транзакция (вложенный вызов не
        сохраняет отдельно)."""
        ...


# ---------------------------------------------------------------------------
# Версии конфигурации решений
# ---------------------------------------------------------------------------


@runtime_checkable
class DecisionConfigStore(Protocol):
    """Неизменяемые версии DecisionConfig (``dc-NNNN``)."""

    def next_version(self) -> str:
        """Следующий свободный ``dc-NNNN`` (больше любого сохранённого)."""
        ...

    def add(self, config: DecisionConfig) -> None:
        """Сохранить новую версию; версия уже есть → StorageConflict."""
        ...

    def get(self, version: str) -> DecisionConfig:
        """Версия; нет → NotFound. Проверяет schema_version (ContractMismatch)."""
        ...

    def versions(self) -> list[str]:
        """Все версии по возрастанию номера."""
        ...


# ---------------------------------------------------------------------------
# Журнал решений
# ---------------------------------------------------------------------------


class DecisionLogQuery(BaseModel):
    """Фильтры выборки журнала. Все условия — через И; None — без условия.

    Порядок записей: по дню ``created_at`` (UTC), внутри дня — по порядку добавления
    (так лежат файлы ``decisions/<YYYY-MM-DD>.jsonl``); ``descending`` — обратный.
    """

    model_config = ConfigDict(extra="forbid")

    since: AwareDatetime | None = None
    """created_at >= since."""
    until: AwareDatetime | None = None
    """created_at < until."""
    event_type: DecisionEventType | None = None
    decision: PaymentAction | None = None
    """Decision.decision (что решил сервис)."""
    applied_action: PaymentAction | None = None
    mode: DecisionMode | None = None
    customer_id: str | None = None
    payment_id: str | None = None
    segment: str | None = None
    degraded: bool | None = None
    descending: bool = False


@runtime_checkable
class DecisionLogStore(Protocol):
    """Журнал решений (append-only). Запись — DecisionRecord; на одно решение может быть
    несколько записей (DECISION, затем CHALLENGE_ANSWERED)."""

    def append(self, records: Sequence[DecisionRecord]) -> int:
        """Дописать записи; возвращает число записанных."""
        ...

    def get(self, decision_id: str) -> DecisionRecord | None:
        """Последняя запись решения (с учётом ответов на вопросы); нет → None."""
        ...

    def by_payment(self, payment_id: str) -> DecisionRecord | None:
        """Последняя запись первого решения по платежу; нет → None."""
        ...

    def query(
        self, query: DecisionLogQuery | None = None, *, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[DecisionRecord]:
        """Страница записей по фильтрам (порядок — см. DecisionLogQuery). limit ≤ MAX_PAGE_LIMIT."""
        ...


# ---------------------------------------------------------------------------
# Запуски обучения
# ---------------------------------------------------------------------------


@runtime_checkable
class TrainingRunStore(Protocol):
    """TrainingRun по ``run_id`` (``tr_NNNN``); запуск обновляется по ходу обучения."""

    def next_id(self) -> str:
        """Следующий свободный ``tr_NNNN``."""
        ...

    def save(self, run: TrainingRun) -> None:
        """Записать (создать или заменить) запуск."""
        ...

    def create(self, run: TrainingRun) -> None:
        """Новый запуск; ``run_id`` уже занят (другой процесс взял тот же номер) → StorageConflict.
        Проверка и запись атомарны."""
        ...

    def get(self, run_id: str) -> TrainingRun:
        """Запуск; нет → NotFound."""
        ...

    def list(self) -> list[TrainingRun]:
        """Все запуски по возрастанию номера."""
        ...

    def page(
        self, *, descending: bool = True, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[TrainingRun]:
        """Страница запусков по номеру: ``descending`` — новые сначала. limit ≤ MAX_PAGE_LIMIT."""
        ...


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------

WatchlistSubject = Literal["IBAN_HASH", "ACCOUNT"]


class WatchlistEntry(BaseModel):
    """Запись watchlist: хеш IBAN (``hash_iban``) или счёт BoC; для сборных счетов бирж и
    EMI — связка «IBAN + reference». Открытого IBAN здесь нет."""

    model_config = ConfigDict(extra="forbid")

    entry_id: str
    subject_type: WatchlistSubject
    subject_id: str
    """``ih_…`` для IBAN_HASH, account_id для ACCOUNT."""
    reference: str | None = None
    """Reference платежа для сборного счёта (иначе None)."""
    source: str
    """Откуда запись: operator, mule_alert, external и т. п."""
    note: str | None = None
    created_at: AwareDatetime
    created_by: str
    removed_at: AwareDatetime | None = None
    removed_by: str | None = None


@runtime_checkable
class WatchlistStore(Protocol):
    """Хранилище записей watchlist. Логику (кто и когда вносит) ведёт модуль watchlist."""

    def add(self, entry: WatchlistEntry) -> None:
        """Новая запись; entry_id занят → StorageConflict."""
        ...

    def get(self, entry_id: str) -> WatchlistEntry:
        """Запись (в том числе снятая); нет → NotFound."""
        ...

    def remove(self, entry_id: str, *, at: datetime, by: str) -> WatchlistEntry:
        """Снять запись (removed_at, removed_by); нет → NotFound; уже снята — без изменений."""
        ...

    def list(
        self, *, include_removed: bool = False, cursor: str | None = None, limit: int = DEFAULT_PAGE_LIMIT
    ) -> Page[WatchlistEntry]:
        """Записи в порядке добавления."""
        ...


# ---------------------------------------------------------------------------
# Аудит
# ---------------------------------------------------------------------------


class AuditEvent(BaseModel):
    """Запись аудита. Хеши считает модуль аудита; хранилище только проверяет, что
    ``prev_hash`` равен ``hash`` последней записи (цепочка не рвётся)."""

    model_config = ConfigDict(extra="forbid")

    event_id: str
    at: AwareDatetime
    actor: str
    action: str
    """decision, upload, commit, training_run, approve, promote, rollback, config, mode, watchlist, erase …"""
    subject: str | None = None
    detail: dict[str, Any] = Field(default_factory=dict)
    """Без персональных данных."""
    prev_hash: str | None = None
    hash: str


@runtime_checkable
class AuditStore(Protocol):
    """Журнал аудита: только добавление."""

    def append(self, event: AuditEvent) -> None:
        """Дописать; ``event.prev_hash`` ≠ hash последней записи (или не None при пустом
        журнале) → StorageConflict. Проверка и запись атомарны."""
        ...

    def last(self) -> AuditEvent | None:
        """Последняя запись; пусто → None."""
        ...

    def list(
        self,
        *,
        since: datetime | None = None,
        until: datetime | None = None,
        cursor: str | None = None,
        limit: int = DEFAULT_PAGE_LIMIT,
    ) -> Page[AuditEvent]:
        """Записи в порядке добавления; since/until — по ``at`` (since <= at < until)."""
        ...
