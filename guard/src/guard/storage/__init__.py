"""guard.storage — guard's store behind the guard.contracts.GuardStore protocol.

Currently one implementation — files in GUARD_DATA_DIR (``FileStore``). Postgres will be added as
a separate class with the same protocol; the other packages do not change.
"""

from guard.storage.files import FileStore

__all__ = ["FileStore"]
