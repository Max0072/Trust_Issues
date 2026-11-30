"""Shared helpers for features tests: sample paths, a dataset copy, a PaymentRequest from the sample."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import pytest

from ti.contracts import (
    PaymentRequest,
    SessionInfo,
    dataset_entity_path,
    read_dataset_entity,
    write_entity,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DATASET = FIXTURES / "data" / "datasets" / "ds_0001"
FEATURES = FIXTURES / "data" / "features"
UPLOAD = FIXTURES / "upload"
INFO = json.loads((FIXTURES / "fixture_info.json").read_text(encoding="utf-8"))
IBAN_KEY: bytes = INFO["iban_hash_key"].encode()


def _clean(v: Any) -> Any:
    if v is None or v is pd.NA:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):
        return v.item()
    return v


def request_from_upload(payment_id: str) -> PaymentRequest:
    """PaymentRequest of a sample payment: the plain IBAN from the upload form, the session from sessions."""
    pays = pd.read_parquet(UPLOAD / "payments.parquet").set_index("payment_id")
    sessions = pd.read_parquet(UPLOAD / "sessions.parquet").set_index("session_id")
    r = pays.loc[payment_id]
    s = sessions.loc[r["session_id"]]
    session = {k: _clean(s[k]) for k in SessionInfo.model_fields if k in s.index}
    session["session_id"] = r["session_id"]
    body = {
        k: _clean(r[k])
        for k in PaymentRequest.model_fields
        if k in r.index and k not in ("payment_id", "session")
    }
    return PaymentRequest(payment_id=payment_id, session=session, **body)


def all_payment_ids() -> list[str]:
    return pd.read_parquet(UPLOAD / "payments.parquet")["payment_id"].tolist()


def same_value(a: Any, b: Any) -> bool:
    a, b = _clean(a), _clean(b)
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


@pytest.fixture
def dataset_copy(tmp_path: Path) -> Callable[..., Path]:
    """A copy of ds_0001 in tmp_path; ``edit(entity, fn)`` changes an entity (DataFrame -> DataFrame)."""

    def make(edits: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] | None = None, name: str = "ds") -> Path:
        dst = tmp_path / name
        shutil.copytree(DATASET, dst)
        for entity, fn in (edits or {}).items():
            df = read_dataset_entity(dst, entity).to_pandas()
            write_entity(dataset_entity_path(dst, entity), fn(df), entity, stored=True)
        return dst

    return make


def ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")
