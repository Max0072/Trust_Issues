"""SHAP-вклады → коды причин из справочника ti.contracts."""

from __future__ import annotations

import math
from typing import Mapping

from ti.contracts import (
    CAT_MISSING,
    FEATURES_BY_SUBJECT,
    FeatureVector,
    Reason,
    ReasonCode,
    SubjectType,
    render_reason_text,
)


def _value_missing(v: object) -> bool:
    if v is None or (isinstance(v, str) and v == CAT_MISSING):
        return True
    try:
        return isinstance(v, (int, float)) and math.isnan(float(v))
    except (TypeError, ValueError):
        return False


def _ratio_below_one(features: FeatureVector | None) -> bool:
    v = features.get("amount_x_p95") if features is not None else None
    return isinstance(v, (int, float)) and not _value_missing(v) and float(v) < 1.0


def contributions_to_reasons(
    contributions: Mapping[str, float],
    subject: SubjectType,
    features: FeatureVector | None = None,
    *,
    top_k: int = 3,
) -> list[Reason]:
    code_by_feature = {f.name: f.reason_code for f in FEATURES_BY_SUBJECT[SubjectType(subject)]}
    order = {code: i for i, code in enumerate(ReasonCode)}
    sums: dict[ReasonCode, float] = {}
    for name, value in contributions.items():
        code = code_by_feature.get(name)
        if code is None or value is None:
            continue
        v = float(value)
        if math.isnan(v):
            continue
        if features is not None and name in features and _value_missing(features[name]):
            continue  # значение неизвестно: вклад пропуска — не сигнал, причиной не становится
        sums[code] = sums.get(code, 0.0) + v
    if _ratio_below_one(features):
        sums.pop(ReasonCode.AMOUNT_X_P95, None)  # сумма не больше обычной — такой причины нет
    positive = [(code, s) for code, s in sums.items() if s > 0]
    positive.sort(key=lambda t: (-t[1], order[t[0]]))
    return [
        Reason(code=code, weight=round(s, 2), text=render_reason_text(code, features))
        for code, s in positive[: max(top_k, 0)]
    ]
