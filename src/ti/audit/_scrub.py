"""Deletion and pseudonymization of the subject in data handed over by an owner: Arrow tables, JSON,
strings. Opens no storage — the owner reads and writes its own files."""

from __future__ import annotations

import hashlib
import hmac
import re
from typing import Any, Iterable

import pyarrow as pa
import pyarrow.compute as pc
from pydantic import BaseModel, Field

OWNED_CATEGORIES = ("customers", "accounts", "payments", "sessions", "payees", "transactions")
"""Identifiers the subject owns: a row with such a value in an owner column is deleted."""
REPLACE_ONLY_CATEGORIES = ("devices", "iban_hashes")
"""Identifiers that appear in other people's rows (a device used only by this customer, the IBAN hash
of their account as the payee of someone else's payment): replaced by a pseudonym, the row stays."""
CATEGORIES = OWNED_CATEGORIES + REPLACE_ONLY_CATEGORIES

OWNER_COLUMNS = frozenset({
    "customer_id", "account_id", "debtor_account_id", "payment_id", "session_id", "payee_id",
    "transaction_id", "subject_id",
})
"""Columns (and JSON keys) whose value determines whose row it is."""

PSEUDONYM_PREFIX = "anon_"


class SubjectIds(BaseModel):
    """The subject's identifiers by category (:data:`CATEGORIES`). Values never go into responses or
    the audit — only :meth:`counts`."""

    customer_id: str
    ids: dict[str, set[str]] = Field(default_factory=dict)

    def model_post_init(self, _: Any) -> None:
        self.ids.setdefault("customers", set()).add(self.customer_id)

    def add(self, category: str, values: Iterable[str | None]) -> int:
        if category not in CATEGORIES:
            raise ValueError(f"unknown identifier category: {category}")
        bucket = self.ids.setdefault(category, set())
        before = len(bucket)
        bucket.update(v for v in values if isinstance(v, str) and v)
        return len(bucket) - before

    def get(self, category: str) -> set[str]:
        return set(self.ids.get(category, set()))

    @property
    def owned(self) -> set[str]:
        return set().union(*(self.ids.get(c, set()) for c in OWNED_CATEGORIES))

    @property
    def all(self) -> set[str]:
        return set().union(*(self.ids.get(c, set()) for c in CATEGORIES))

    def counts(self) -> dict[str, int]:
        return {c: len(self.ids.get(c, set())) for c in CATEGORIES if self.ids.get(c)}


class Pseudonymizer:
    """Irreversible pseudonym: HMAC-SHA256 with the service's secret key. The same identifier → the
    same pseudonym (a repeated erasure changes nothing, links inside pseudonymized records are
    preserved)."""

    def __init__(self, key: bytes) -> None:
        self._key = b"ti-erase\x00" + key

    def __call__(self, value: str) -> str:
        return PSEUDONYM_PREFIX + hmac.new(self._key, value.encode(), hashlib.sha256).hexdigest()[:24]

    def __repr__(self) -> str:  # the key never reaches logs
        return "Pseudonymizer(***)"


_RE2_SPECIAL = set("\\.^$|?*+()[]{}-")


def _re2_escape(s: str) -> str:
    return "".join("\\" + ch if ch in _RE2_SPECIAL else ch for ch in s)


def _is_str(t: pa.DataType) -> bool:
    return pa.types.is_string(t) or pa.types.is_large_string(t)


def _is_dict_str(t: pa.DataType) -> bool:
    return pa.types.is_dictionary(t) and _is_str(t.value_type)


class Scrubber:
    """Replacement of the subject's identifiers with pseudonyms (whole word: ``acc_1`` does not touch
    ``acc_10``) and deletion of rows the subject owns."""

    def __init__(self, ids: SubjectIds, pseudonymize: Pseudonymizer) -> None:
        self.owned = ids.owned
        self.mapping = {v: pseudonymize(v) for v in ids.all}
        keys = sorted(self.mapping, key=len, reverse=True)
        self._re = (re.compile(r"(?<![A-Za-z0-9_])(?:" + "|".join(map(re.escape, keys)) + r")(?![A-Za-z0-9_])")
                    if keys else None)
        # prefilter for Arrow (RE2): no word boundaries, only "is the substring present"
        self._prefilter = "|".join(_re2_escape(k) for k in keys) if keys else None

    # --- strings ----------------------------------------------------------------
    def text(self, s: str) -> tuple[str, int]:
        if self._re is None or not s:
            return s, 0
        return self._re.subn(lambda m: self.mapping[m.group(0)], s)

    def mentions(self, s: str) -> bool:
        return self._re is not None and self._re.search(s) is not None

    # --- JSON -----------------------------------------------------------------
    def belongs(self, obj: Any) -> bool:
        """The JSON object belongs to the subject: it has (at any depth) an owner key with the subject's value."""
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in OWNER_COLUMNS and isinstance(v, str) and v in self.owned:
                    return True
                if isinstance(v, (dict, list)) and self.belongs(v):
                    return True
        elif isinstance(obj, list):
            return any(self.belongs(v) for v in obj)
        return False

    def json(self, obj: Any, *, drop_owned: bool = False) -> tuple[Any, int, int]:
        """(new object, list items deleted, values replaced). ``drop_owned`` — list items belonging
        to the subject (e.g. a control case with their request) are deleted."""
        deleted = replaced = 0

        def walk(x: Any) -> Any:
            nonlocal deleted, replaced
            if isinstance(x, str):
                s, n = self.text(x)
                replaced += n
                return s
            if isinstance(x, dict):
                out = {}
                for k, v in x.items():
                    nk, n = self.text(k) if isinstance(k, str) else (k, 0)
                    replaced += n
                    out[nk] = walk(v)
                return out
            if isinstance(x, list):
                out_l = []
                for v in x:
                    if drop_owned and isinstance(v, dict) and self.belongs(v):
                        deleted += 1
                        continue
                    out_l.append(walk(v))
                return out_l
            return x

        return walk(obj), deleted, replaced

    # --- Arrow tables ---------------------------------------------------------
    def table(self, t: pa.Table, *, drop_owned: bool = True) -> tuple[pa.Table, int, int]:
        """(new table, rows deleted, values replaced). The schema and its metadata are preserved."""
        if not self.mapping or t.num_rows == 0:
            return t, 0, 0
        deleted = 0
        if drop_owned and self.owned:
            mask = None
            for name in t.column_names:
                if name not in OWNER_COLUMNS:
                    continue
                col = t.column(name)
                if _is_dict_str(col.type):
                    col = col.cast(pa.string())
                if not _is_str(col.type):
                    continue
                m = pc.fill_null(pc.is_in(col, value_set=pa.array(sorted(self.owned), type=col.type)), False)
                mask = m if mask is None else pc.or_(mask, m)
            if mask is not None:
                deleted = int(pc.sum(mask.cast(pa.int64())).as_py() or 0)
                if deleted:
                    t = t.filter(pc.invert(mask))
        replaced = 0
        cols = list(t.columns)
        changed = False
        for i, f in enumerate(t.schema):
            if not (_is_str(f.type) or _is_dict_str(f.type)) or t.num_rows == 0:
                continue
            col = t.column(i) if _is_str(f.type) else t.column(i).cast(pa.string())
            assert self._prefilter is not None
            hit = pc.fill_null(pc.match_substring_regex(col, self._prefilter), False)
            if not pc.any(hit).as_py():
                continue
            new: list[str | None] = []
            for v in col.to_pylist():
                if v is None:
                    new.append(None)
                    continue
                s, n = self.text(v)
                replaced += n
                new.append(s)
            arr = pa.array(new, type=f.type if _is_str(f.type) else pa.string())
            if not _is_str(f.type):
                arr = arr.dictionary_encode().cast(f.type)
            cols[i] = pa.chunked_array([arr], type=f.type)
            changed = True
        if changed:
            t = pa.Table.from_arrays(cols, schema=t.schema)
        return t, deleted, replaced
