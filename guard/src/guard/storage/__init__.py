"""guard.storage — хранилище guard за протоколом guard.contracts.GuardStore.

Сейчас одна реализация — файлы в GUARD_DATA_DIR (``FileStore``). Postgres добавляется
отдельным классом с тем же протоколом; остальные пакеты не меняются.
"""

from guard.storage.files import FileStore

__all__ = ["FileStore"]
