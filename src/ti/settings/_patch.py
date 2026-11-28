"""Правка конфигурации решений списком ``{path, value}``: проверка пути, пределов и контракта."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ti.contracts import DecisionConfig
from ti.settings import _meta as M
from ti.settings._catalog import Leaf, editable_leaves, flatten, type_info, walk
from ti.settings._paths import MISSING, PathError, get_path, loc_to_path, parse_path, set_path


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Путь из каталога (GET /v1/settings), например "
                                  "segments[retail_payment].materiality_min_amount_eur; segments[*] — все сегменты.")
    value: Any = Field(description="Новое значение целиком (для списков и словарей — весь список/словарь).")


class SettingsError(Exception):
    """Правка не прошла проверку: ``errors`` — [{path, message, allowed, value}] (HTTP 422)."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        super().__init__("; ".join(f"{e['path']}: {e['message']}" for e in errors))
        self.errors = errors


@dataclass
class PatchResult:
    config: DecisionConfig
    """Новая конфигурация (версия и даты — прежние; новую версию выдаёт слой сборки)."""
    paths: list[str] = field(default_factory=list)
    """Изменённые пути (segments[*] раскрыт по сегментам)."""
    budget_segments: list[str] = field(default_factory=list)
    """Сегменты, где менялись бюджеты, а пороги — нет: пороги надо пересчитать."""
    threshold_segments: list[str] = field(default_factory=list)
    """Сегменты с ручной правкой порогов."""

    @property
    def manual_thresholds(self) -> bool:
        return bool(self.threshold_segments)


_NOTE = ".expected_unreported_fraud_source"
"""Пометка в бюджетах, не влияющая на подбор: её правка пороги не пересчитывает."""


def _expand(path: str, config: DecisionConfig) -> list[str]:
    if path.startswith("segments[*]"):
        return [f"segments[{s.name}]{path[len('segments[*]'):]}" for s in config.segments]
    return [path]


def _err(path: str, message: str, leaf: Leaf | None, value: Any = None) -> dict[str, Any]:
    allowed = type_info(leaf.info, leaf.key)[1] if leaf is not None else None
    return {"path": path, "message": message, "allowed": allowed, "unit": M.UNITS.get(leaf.key) if leaf else None,
            "value": value}


def _check_value(path: str, leaf: Leaf, value: Any) -> str | None:
    kind, allowed, nullable = type_info(leaf.info, leaf.key)
    if value is None:
        return None if nullable else "значение обязательно (null нельзя)"
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "нужно число"
        if kind == "integer" and isinstance(value, float) and not value.is_integer():
            return "нужно целое число"
        if "min" in allowed and value < allowed["min"]:
            return f"меньше допустимого минимума {allowed['min']}"
        if "max" in allowed and value > allowed["max"]:
            return f"больше допустимого максимума {allowed['max']}"
    elif kind == "boolean" and not isinstance(value, bool):
        return "нужно true или false"
    elif kind == "enum" and value not in allowed.get("values", []):
        return f"недопустимое значение; допустимы: {allowed.get('values')}"
    elif kind == "enum_list":
        if not isinstance(value, list):
            return "нужен список"
        bad = [v for v in value if v not in allowed.get("values", [])]
        if bad:
            return f"недопустимые значения {bad}; допустимы: {allowed.get('values')}"
    return None


def _cross_checks(cfg: DecisionConfig, touched: list[str], leaves: dict[str, Leaf]) -> list[dict[str, Any]]:
    """Согласованность, которую контракт не проверяет: только для затронутых мест."""
    errors: list[dict[str, Any]] = []
    for seg in cfg.segments:
        pre = f"segments[{seg.name}]"
        if any(p.startswith(pre + ".budgets") for p in touched):
            b = seg.budgets
            if b.cooling_off_or_above > b.challenge_or_above:
                p = f"{pre}.budgets.cooling_off_or_above"
                errors.append(_err(p, f"бюджет пауз ({b.cooling_off_or_above}) не может быть больше бюджета вопросов "
                                      f"({b.challenge_or_above}): пауза входит в «вопросы и строже»",
                                   leaves.get(p), b.cooling_off_or_above))
        p = f"{pre}.thresholds"
        if p in touched:
            ranks = [t.action.rank for t in seg.thresholds]
            if any(a < b for a, b in zip(ranks, ranks[1:])):
                errors.append(_err(p, "действие на более высокой ступени должно быть не мягче, чем на нижней",
                                   leaves.get(p), [t.model_dump(mode="json") for t in seg.thresholds]))
    p = "account_policy.thresholds"
    if p in touched:
        mins = [t.min for t in cfg.account_policy.thresholds]
        if mins != sorted(mins, reverse=True):
            errors.append(_err(p, "границы должны идти по убыванию min", leaves.get(p), mins))
    if any(p.startswith("challenge.") for p in touched):
        ch = cfg.challenge
        if ch.default_flow not in ch.flows:
            p = "challenge.default_flow"
            errors.append(_err(p, f"сценария {ch.default_flow.value} нет в challenge.flows", leaves.get(p),
                               ch.default_flow.value))
        missing = sorted({f.value for f in ch.scam_type_flows.values() if f not in ch.flows})
        if missing:
            p = "challenge.scam_type_flows"
            errors.append(_err(p, f"сценариев {missing} нет в challenge.flows", leaves.get(p), missing))
    return errors


def apply_changes(config: DecisionConfig, changes: list[Change]) -> PatchResult:
    """Применить изменения к копии ``config``. Любая ошибка → SettingsError со всеми ошибками сразу."""
    if not changes:
        raise SettingsError([{"path": "changes", "message": "нет изменений", "allowed": None, "unit": None,
                              "value": None}])
    leaves = editable_leaves(config)
    data = copy.deepcopy(config.model_dump(mode="json", by_alias=True))
    errors: list[dict[str, Any]] = []
    touched: list[str] = []
    for ch in changes:
        try:
            parse_path(ch.path)
        except PathError as exc:
            errors.append(_err(ch.path, str(exc), None, ch.value))
            continue
        for path in _expand(ch.path, config):
            leaf = leaves.get(path)
            if leaf is None:
                why = ("только чтение" if path in _all_paths(config) else
                       "нет такой настройки; список путей — GET /v1/settings")
                errors.append(_err(path, why, None, ch.value))
                continue
            if (msg := _check_value(path, leaf, ch.value)) is not None:
                errors.append(_err(path, msg, leaf, ch.value))
                continue
            set_path(data, parse_path(path), copy.deepcopy(ch.value))
            if path not in touched:
                touched.append(path)
    if errors:
        raise SettingsError(errors)
    try:
        new = DecisionConfig.model_validate(data)
    except ValidationError as exc:
        out = []
        for e in exc.errors():
            p = loc_to_path(tuple(e.get("loc", ())), data)
            near = next((t for t in touched if t.startswith(p) or p.startswith(t)), None)
            out.append(_err(near or p, f"{e.get('msg', '')} ({p})" if near and near != p else e.get("msg", ""),
                            leaves.get(near) if near else None, e.get("input")))
        raise SettingsError(out) from None
    if errors := _cross_checks(new, touched, leaves):
        raise SettingsError(errors)
    thr = [s.name for s in new.segments if f"segments[{s.name}].thresholds" in touched]
    bud = [s.name for s in new.segments
           if s.name not in thr and any(p.startswith(f"segments[{s.name}].budgets.") and not p.endswith(_NOTE)
                                        for p in touched)]
    return PatchResult(config=new, paths=touched, budget_segments=bud, threshold_segments=thr)


def check_config(config: DecisionConfig, base: DecisionConfig | None = None) -> list[str]:
    """Проверки PATCH для конфигурации целиком (PUT /v1/settings/decision-config): пределы каталога и
    согласованность — для настроек, отличающихся от ``base`` (нет ``base`` — для всех). Ошибка →
    SettingsError со всеми ошибками сразу. Возвращает проверенные пути."""
    leaves = editable_leaves(config)
    data = config.model_dump(mode="json", by_alias=True)
    if base is None:
        touched = list(leaves)
    else:
        names = [s.name for s in config.segments]
        before, after = flatten(base, names), flatten(config, names)
        touched = [p for p in leaves if before.get(p, MISSING) != after.get(p, MISSING)]
    errors: list[dict[str, Any]] = []
    for path in touched:
        value = get_path(data, parse_path(path))
        if value is MISSING:
            continue
        if (msg := _check_value(path, leaves[path], value)) is not None:
            errors.append(_err(path, msg, leaves[path], value))
    errors += _cross_checks(config, touched, leaves)
    if errors:
        raise SettingsError(errors)
    return touched


def _all_paths(config: DecisionConfig) -> list[str]:
    return [lf.path for lf in walk([s.name for s in config.segments]) if not lf.group]


def with_thresholds(config: DecisionConfig, fitted: DecisionConfig, segments: list[str]) -> DecisionConfig:
    """``config`` с порогами из ``fitted`` для перечисленных сегментов (остальные — как были)."""
    by_name = {s.name: s for s in fitted.segments}
    segs = [s.model_copy(update={"thresholds": by_name[s.name].thresholds}) if s.name in segments and s.name in by_name
            else s for s in config.segments]
    return DecisionConfig.model_validate({**config.model_dump(mode="json", by_alias=True),
                                          "segments": [s.model_dump(mode="json") for s in segs]})

