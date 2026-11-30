"""Editing the decision configuration by a list of ``{path, value}``: path, limit and contract
checks."""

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

    path: str = Field(description="Path from the catalogue (GET /v1/settings), e.g. "
                                  "segments[retail_payment].materiality_min_amount_eur; segments[*] means all segments.")
    value: Any = Field(description="Whole new value (for lists and dicts, the entire list/dict).")


class SettingsError(Exception):
    """The edit failed validation: ``errors`` — [{path, message, allowed, value}] (HTTP 422)."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        super().__init__("; ".join(f"{e['path']}: {e['message']}" for e in errors))
        self.errors = errors


@dataclass
class PatchResult:
    config: DecisionConfig
    """The new configuration (version and dates unchanged; the assembly layer issues the new
    version)."""
    paths: list[str] = field(default_factory=list)
    """Changed paths (segments[*] expanded per segment)."""
    budget_segments: list[str] = field(default_factory=list)
    """Segments where budgets changed but thresholds did not: the thresholds must be refitted."""
    threshold_segments: list[str] = field(default_factory=list)
    """Segments with manually edited thresholds."""

    @property
    def manual_thresholds(self) -> bool:
        return bool(self.threshold_segments)


_NOTE = ".expected_unreported_fraud_source"
"""A budgets annotation that does not affect fitting: editing it does not refit thresholds."""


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
        return None if nullable else "value required (null not allowed)"
    if kind in ("integer", "number"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return "number required"
        if kind == "integer" and isinstance(value, float) and not value.is_integer():
            return "integer required"
        if "min" in allowed and value < allowed["min"]:
            return f"below the allowed minimum {allowed['min']}"
        if "max" in allowed and value > allowed["max"]:
            return f"above the allowed maximum {allowed['max']}"
    elif kind == "boolean" and not isinstance(value, bool):
        return "true or false required"
    elif kind == "enum" and value not in allowed.get("values", []):
        return f"invalid value; allowed: {allowed.get('values')}"
    elif kind == "enum_list":
        if not isinstance(value, list):
            return "list required"
        bad = [v for v in value if v not in allowed.get("values", [])]
        if bad:
            return f"invalid values {bad}; allowed: {allowed.get('values')}"
    return None


def _cross_checks(cfg: DecisionConfig, touched: list[str], leaves: dict[str, Leaf]) -> list[dict[str, Any]]:
    """Consistency the contract does not check: only for the affected places."""
    errors: list[dict[str, Any]] = []
    for seg in cfg.segments:
        pre = f"segments[{seg.name}]"
        if any(p.startswith(pre + ".budgets") for p in touched):
            b = seg.budgets
            if b.cooling_off_or_above > b.challenge_or_above:
                p = f"{pre}.budgets.cooling_off_or_above"
                errors.append(_err(p, f"cooling-off budget ({b.cooling_off_or_above}) cannot exceed the challenge budget "
                                      f"({b.challenge_or_above}): cooling-off is part of 'challenge or stricter'",
                                   leaves.get(p), b.cooling_off_or_above))
        p = f"{pre}.thresholds"
        if p in touched:
            ranks = [t.action.rank for t in seg.thresholds]
            if any(a < b for a, b in zip(ranks, ranks[1:])):
                errors.append(_err(p, "an action at a higher tier must be no softer than at a lower tier",
                                   leaves.get(p), [t.model_dump(mode="json") for t in seg.thresholds]))
    p = "account_policy.thresholds"
    if p in touched:
        mins = [t.min for t in cfg.account_policy.thresholds]
        if mins != sorted(mins, reverse=True):
            errors.append(_err(p, "bounds must be in descending order of min", leaves.get(p), mins))
    if any(p.startswith("challenge.") for p in touched):
        ch = cfg.challenge
        if ch.default_flow not in ch.flows:
            p = "challenge.default_flow"
            errors.append(_err(p, f"flow {ch.default_flow.value} is not in challenge.flows", leaves.get(p),
                               ch.default_flow.value))
        missing = sorted({f.value for f in ch.scam_type_flows.values() if f not in ch.flows})
        if missing:
            p = "challenge.scam_type_flows"
            errors.append(_err(p, f"flows {missing} are not in challenge.flows", leaves.get(p), missing))
    return errors


def apply_changes(config: DecisionConfig, changes: list[Change]) -> PatchResult:
    """Apply the changes to a copy of ``config``. Any error → SettingsError with all errors
    at once."""
    if not changes:
        raise SettingsError([{"path": "changes", "message": "no changes", "allowed": None, "unit": None,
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
                why = ("read-only" if path in _all_paths(config) else
                       "no such setting; list of paths: GET /v1/settings")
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
    """PATCH checks for a whole configuration (PUT /v1/settings/decision-config): catalog limits and
    consistency — for settings that differ from ``base`` (no ``base`` — for all). Error →
    SettingsError with all errors at once. Returns the checked paths."""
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
    """``config`` with thresholds from ``fitted`` for the listed segments (the rest unchanged)."""
    by_name = {s.name: s for s in fitted.segments}
    segs = [s.model_copy(update={"thresholds": by_name[s.name].thresholds}) if s.name in segments and s.name in by_name
            else s for s in config.segments]
    return DecisionConfig.model_validate({**config.model_dump(mode="json", by_alias=True),
                                          "segments": [s.model_dump(mode="json") for s in segs]})

