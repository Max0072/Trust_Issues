"""Reading upload files (Parquet/CSV) and coercing columns to the contract types."""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ti.contracts.entities import ColumnType, arrow_type

Fmt = Literal["parquet", "csv"]

PARQUET_MAGIC = b"PAR1"
HASH_RE = re.compile(r"^ih_[0-9a-f]{32}$")
IBAN_RE = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z0-9]{8,30}$")

_TRUE = {"true", "t", "1", "yes", "y"}
_FALSE = {"false", "f", "0", "no", "n"}


# ---------------------------------------------------------------------------
# Reading the source
# ---------------------------------------------------------------------------


def detect_format(source: Path | bytes, fmt: Fmt | None) -> Fmt:
    if fmt is not None:
        if fmt not in ("parquet", "csv"):
            raise ValueError(f"unknown format {fmt!r}: parquet or csv required")
        return fmt
    if isinstance(source, (bytes, bytearray)):
        return "parquet" if bytes(source[:4]) == PARQUET_MAGIC else "csv"
    suffix = Path(source).suffix.lower()
    if suffix in (".parquet", ".pq"):
        return "parquet"
    if suffix == ".csv":
        return "csv"
    raise ValueError(f"cannot determine the format of {Path(source).name}: specify fmt (parquet or csv)")


def read_source(source: Path | bytes, fmt: Fmt) -> pa.Table:
    """Read a file into an Arrow table. CSV is read entirely as strings (empty → null)."""
    data = bytes(source) if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    try:
        if fmt == "parquet":
            return pq.read_table(io.BytesIO(data))
        text = data.decode("utf-8-sig")
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""])
        arrays = [
            pa.array([None if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in df[c]],
                     type=pa.string())
            for c in df.columns
        ]
        return pa.Table.from_arrays(arrays, names=[str(c) for c in df.columns])
    except UnicodeDecodeError as exc:
        raise ValueError(f"CSV is not UTF-8: {exc}") from exc
    except (pa.ArrowException, OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError(f"file cannot be read as {fmt}: {exc}") from exc


def atomic_write_new(final: Path, write) -> bool:  # type: ignore[no-untyped-def]
    """Write a file via a temporary file and a hard link: an existing file is never overwritten.

    ``write(tmp_path)`` writes the content. Returns False if ``final`` already exists.
    """
    final.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=final.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write(tmp)
        try:
            os.link(tmp, final)
        except FileExistsError:
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Type coercion
# ---------------------------------------------------------------------------


@dataclass
class Coerced:
    array: pa.Array
    bad: int = 0
    """How many non-empty values could not be coerced (became null)."""
    bad_examples: list[str] = field(default_factory=list)


def _examples(values: list[object], limit: int = 5) -> list[str]:
    out: list[str] = []
    for v in values:
        s = str(v)
        if s not in out:
            out.append(s[:60])
        if len(out) >= limit:
            break
    return out


def _all_bad(arr: pa.Array, target: pa.DataType) -> Coerced:
    vals = [v for v in arr.to_pylist() if v is not None]
    return Coerced(pa.nulls(len(arr), target), bad=len(vals), bad_examples=_examples(vals))


def _from_series(original: pa.Array, parsed: pd.Series, target: pa.DataType) -> Coerced:
    """parsed is the parse result (NaN/NaT/None where parsing failed)."""
    orig_null = np.asarray(original.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    new_null = np.asarray(parsed.isna().to_numpy(), dtype=bool)
    bad_mask = new_null & ~orig_null
    bad_vals = [v for v, b in zip(original.to_pylist(), bad_mask) if b]
    values = [None if n else v for v, n in zip(parsed.tolist(), new_null)]
    return Coerced(pa.array(values, type=target), bad=int(bad_mask.sum()), bad_examples=_examples(bad_vals))


def coerce(col: pa.ChunkedArray | pa.Array, ctype: ColumnType) -> Coerced:
    """Coerce a column to the contract type. Unusable values → null and the ``bad`` counter."""
    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    if pa.types.is_dictionary(arr.type):
        arr = arr.dictionary_decode()
    target = arrow_type(ctype)
    t = arr.type
    if pa.types.is_null(t):
        return Coerced(pa.nulls(len(arr), target))
    is_str = pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_string_view(t)

    if ctype in (ColumnType.STRING, ColumnType.JSON):
        if not is_str:
            return _all_bad(arr, target)
        out = arr.cast(pa.string())
        if ctype == ColumnType.JSON:
            bad_vals = []
            vals = out.to_pylist()
            keep: list[str | None] = []
            for v in vals:
                if v is None:
                    keep.append(None)
                    continue
                try:
                    json.loads(v)
                    keep.append(v)
                except ValueError:
                    bad_vals.append(v)
                    keep.append(None)
            return Coerced(pa.array(keep, type=pa.string()), bad=len(bad_vals), bad_examples=_examples(bad_vals))
        return Coerced(out)

    if ctype == ColumnType.INT:
        if pa.types.is_integer(t):
            return Coerced(arr.cast(pa.int64()))
        if pa.types.is_floating(t) or pa.types.is_decimal(t) or is_str:
            s = pd.to_numeric(pd.Series(arr.to_pylist(), dtype=object), errors="coerce").astype("float64")
            s = s.where(np.isfinite(s) & (np.floor(s) == s))
            parsed = pd.Series([None if pd.isna(v) else int(v) for v in s], dtype=object)
            return _from_series(arr, parsed, target)
        return _all_bad(arr, target)

    if ctype == ColumnType.FLOAT:
        if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_decimal(t):
            return Coerced(arr.cast(pa.float64()))
        if is_str:
            s = pd.to_numeric(pd.Series(arr.to_pylist(), dtype=object), errors="coerce").astype("float64")
            return _from_series(arr, s, target)
        return _all_bad(arr, target)

    if ctype == ColumnType.BOOL:
        if pa.types.is_boolean(t):
            return Coerced(arr)
        if pa.types.is_integer(t) or is_str:
            def parse(v: object) -> bool | None:
                if v is None:
                    return None
                s = str(v).strip().lower()
                if s in _TRUE:
                    return True
                if s in _FALSE:
                    return False
                return None

            parsed = pd.Series([parse(v) for v in arr.to_pylist()], dtype=object)
            return _from_series(arr, parsed, target)
        return _all_bad(arr, target)

    if ctype == ColumnType.DATETIME:
        if pa.types.is_timestamp(t):
            if t.tz is None:
                arr = pc.assume_timezone(arr, "UTC")
            opts = pc.CastOptions(target, allow_time_truncate=True)
            return Coerced(pc.cast(arr, options=opts))
        if is_str:
            s = pd.to_datetime(pd.Series(arr.to_pylist(), dtype=object), utc=True, format="ISO8601", errors="coerce")
            parsed = pd.Series([None if pd.isna(v) else v.to_pydatetime() for v in s], dtype=object)
            return _from_series(arr, parsed, target)
        return _all_bad(arr, target)

    if ctype == ColumnType.DATE:
        if pa.types.is_date(t):
            return Coerced(arr.cast(pa.date32()))
        if pa.types.is_timestamp(t) or is_str:
            raw = arr.to_pylist()
            if is_str:
                s = pd.to_datetime(pd.Series(raw, dtype=object), format="ISO8601", errors="coerce", utc=True)
            else:
                s = pd.to_datetime(pd.Series(raw, dtype=object), errors="coerce", utc=True)
            midnight = s.isna() | ((s.dt.hour == 0) & (s.dt.minute == 0) & (s.dt.second == 0))
            s = s.where(midnight)
            parsed = pd.Series([None if pd.isna(v) else v.date() for v in s], dtype=object)
            return _from_series(arr, parsed, target)
        return _all_bad(arr, target)

    raise AssertionError(f"unknown type {ctype}")  # pragma: no cover
