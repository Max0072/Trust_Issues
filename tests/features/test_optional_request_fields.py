"""Необязательные сигналы запроса можно не присылать: vop_result, vop_overridden, device_id."""

from __future__ import annotations

from ti.contracts import PaymentRequest, VopResult

from .test_point import _base_requests, assert_same, store  # noqa: F401 - фикстура store


def _minimal(req: PaymentRequest) -> PaymentRequest:
    raw = req.model_dump(mode="json")
    for k in ("vop_result", "vop_overridden", "device_id"):
        raw.pop(k, None)
    return type(req).model_validate(raw)


def test_defaults() -> None:
    req = _minimal(_base_requests()[0])
    assert req.vop_result == VopResult.NOT_AVAILABLE and req.vop_overridden is False and req.device_id is None


def test_python_equals_sql_without_optional_signals(store) -> None:  # type: ignore[no-untyped-def]  # noqa: F811
    for req in _base_requests()[:40]:
        assert_same(store, _minimal(req), allow_fallback=True)
    snap = store.snapshot(_minimal(_base_requests()[0]))
    assert "device" in snap.missing
