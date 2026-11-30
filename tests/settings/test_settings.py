"""ti.settings on the sample configuration: field descriptions, catalogue completeness, edits and their checks."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

from ti import settings
from ti.contracts import DecisionConfig, ModelVersions, read_decision_config
from ti.contracts import artifacts as A
from ti.settings import Change, SettingsError

CYRILLIC = re.compile("[а-яА-ЯёЁ]")


def _texts_only(o):
    """Catalogue response without setting values: customer question texts (default/current) are data, not labels."""
    if isinstance(o, dict):
        return {k: _texts_only(v) for k, v in o.items() if k not in ("default", "current")}
    if isinstance(o, list):
        return [_texts_only(v) for v in o]
    return o

FIX = Path(__file__).resolve().parents[1] / "fixtures"
SETTING_TYPES: list[type[BaseModel]] = [
    A.DecisionConfig, A.SegmentPolicy, A.SegmentMatch, A.Budgets, A.Threshold, A.MaterialityExceptions,
    A.WatchlistRule, A.ChallengePolicy, A.Question, A.AnswerOption, A.AccountPolicy, A.AccountThreshold,
]
"""DecisionConfig and all nested settings types (ModelVersions and ThresholdFitReport are internal as a whole)."""


@pytest.fixture
def cfg() -> DecisionConfig:
    return read_decision_config(FIX / "data" / "config" / "decision" / "dc-0001.json")


def _defaults() -> DecisionConfig:
    from ti.decision import default_config  # the test is not a module: it builds the default config for the catalogue

    return default_config(ModelVersions(fraud="none", scam_type="none", mule="none"), version="dc-0000")


def _all_fields(cat: dict) -> set[str]:
    seen: set[str] = set()
    for s in cat["sections"]:
        seen |= {g["field"] for g in s["groups"]}
        for e in s["settings"]:
            seen.add(e["field"])
            seen |= {i["field"] for i in e.get("item_fields", [])}
    return seen


@pytest.mark.parametrize("model", SETTING_TYPES, ids=lambda m: m.__name__)
def test_every_field_has_english_description(model: type[BaseModel]) -> None:
    for name, fi in model.model_fields.items():
        parsed = settings.split_description(fi.description)
        assert parsed is not None, f"{model.__name__}.{name}: no «Title — text» description"
        title, desc = parsed
        assert title and desc, f"{model.__name__}.{name}"
        assert not CYRILLIC.search(fi.description or "") and "[en]" not in (fi.description or ""), (
            f"{model.__name__}.{name}")


def test_catalog_covers_every_field(cfg: DecisionConfig) -> None:
    cat = settings.catalog(cfg, _defaults(), service_mode="LIVE")
    expected = {f"{m.__name__}.{n}" for m in SETTING_TYPES for n in m.model_fields}
    assert expected - _all_fields(cat) == set()
    assert [s["id"] for s in cat["sections"]] == settings.SECTION_IDS
    paths = {e["path"] for s in cat["sections"] for e in s["settings"]}
    for seg in cfg.segments:
        assert f"segments[{seg.name}].materiality_min_amount_eur" in paths
    for s in cat["sections"]:
        for e in s["settings"]:
            assert isinstance(e["title"], str) and isinstance(e["description"], str)
            assert e["title"] and e["description"]
            assert e["type"] and "default" in e and "current" in e and "applies" in e
            assert (e["change"] is not None) == e["editable"]


def test_catalog_and_help_english_only(cfg: DecisionConfig) -> None:
    for name, obj in (("catalog", settings.catalog(cfg, _defaults(), service_mode="LIVE")),
                      ("catalog/no-retrain", settings.catalog(None, _defaults())),
                      ("help", settings.help_text())):
        found = CYRILLIC.findall(json.dumps(_texts_only(obj), ensure_ascii=False, default=str))
        assert not found, f"{name}: {''.join(found)[:80]}"


def test_catalog_values_ranges_and_model_dependency(cfg: DecisionConfig) -> None:
    cat = settings.catalog(cfg, _defaults())
    by = {e["path"]: e for s in cat["sections"] for e in s["settings"]}
    e = by["segments[retail_payment].budgets.challenge_or_above"]
    assert e["allowed"] == {"min": 0, "max": 1} and e["unit"] == "share" and e["depends_on_models"]
    assert e["current"] == cfg.segments[2].budgets.challenge_or_above
    w = by["watchlist.action"]
    assert not w["depends_on_models"] and "HOLD" in w["allowed"]["values"] and w["default"] == "HOLD"
    assert by["segments[sme_payment].materiality_min_amount_eur"]["default"] == 5000.0
    assert by["version"]["editable"] is False
    assert by["service.mode"]["change"]["route"] == "/v1/settings/mode"


def test_catalog_without_config_shows_defaults() -> None:
    cat = settings.catalog(None, _defaults())
    assert cat["config_version"] is None and not cat["config_active"]
    entries = [e for s in cat["sections"] for e in s["settings"] if e["path"] != "service.mode"]
    assert entries and all(e["current"] is None for e in entries)
    assert next(s for s in cat["sections"] if s["id"] == "retrain")["status"] == "coming"


def test_patch_changes_exactly_one_field(cfg: DecisionConfig) -> None:
    res = settings.apply_changes(cfg, [Change(path="segments[retail_payment].materiality_min_amount_eur", value=1500)])
    assert settings.diff(cfg, res.config) == [
        {"path": "segments[retail_payment].materiality_min_amount_eur", "before": 1000.0, "after": 1500.0}]
    a = cfg.model_dump(mode="json")
    b = res.config.model_dump(mode="json")
    b["segments"][2]["materiality_min_amount_eur"] = 1000.0
    assert a == b
    assert not res.manual_thresholds and res.budget_segments == []


def test_patch_wildcard_and_budget_flags(cfg: DecisionConfig) -> None:
    res = settings.apply_changes(cfg, [Change(path="segments[*].budgets.cooling_off_or_above", value=0.005),
                                       Change(path="segments[sme_payment].thresholds",
                                              value=[{"min": 0.5, "action": "HOLD"}, {"min": 0, "action": "ALLOW"}])])
    assert {s.budgets.cooling_off_or_above for s in res.config.segments} == {0.005}
    assert res.threshold_segments == ["sme_payment"] and res.manual_thresholds
    assert res.budget_segments == ["retail_enhanced", "retail_payment"]


@pytest.mark.parametrize(("path", "value", "where"), [
    ("holdout_share", 1.5, {"min": 0, "max": 1}),
    ("segments[retail_payment].cooling_off_hours", 10_000, {"min": 1, "max": 720}),
    ("segments[retail_payment].cooling_off_hours", "a lot", {"min": 1, "max": 720}),
    ("watchlist.action", "BLOCK", None),
])
def test_bad_value_reports_path_and_allowed(cfg: DecisionConfig, path: str, value: object, where: dict | None) -> None:
    with pytest.raises(SettingsError) as ei:
        settings.apply_changes(cfg, [Change(path=path, value=value)])
    err = ei.value.errors[0]
    assert err["path"] == path
    if where is not None:
        assert err["allowed"] == where
    else:
        assert "HOLD" in err["allowed"]["values"]


def test_contract_and_consistency_errors(cfg: DecisionConfig) -> None:
    cases = [
        ("segments[retail_payment].thresholds", [{"min": 0.2, "action": "HOLD"}, {"min": 0.5, "action": "WARN"},
                                                 {"min": 0, "action": "ALLOW"}]),
        ("segments[retail_payment].thresholds", [{"min": 0.5, "action": "WARN"}, {"min": 0, "action": "HOLD"}]),
        ("segments[retail_payment].budgets.cooling_off_or_above", 0.5),
        ("challenge.default_flow", "no_such_flow"),
        ("version", "dc-9999"),
        ("segments[nope].cooling_off_hours", 5),
        ("segments[retail_payment].thresholds[0].min", 0.3),
    ]
    for path, value in cases:
        with pytest.raises(SettingsError) as ei:
            settings.apply_changes(cfg, [Change(path=path, value=value)])
        assert ei.value.errors and ei.value.errors[0]["path"].startswith(path.split("[0]")[0]), (path, ei.value.errors)


def test_patch_does_not_touch_input(cfg: DecisionConfig) -> None:
    before = cfg.model_dump(mode="json")
    settings.apply_changes(cfg, [Change(path="holdout_share", value=0.05)])
    assert cfg.model_dump(mode="json") == before


def test_help_scenarios_point_to_catalog_paths(cfg: DecisionConfig) -> None:
    cat = settings.catalog(cfg, _defaults())
    patterns = {e["pattern"] for s in cat["sections"] for e in s["settings"]}
    h = settings.help_text()
    assert len(h["order"]) == 6
    for sc in h["scenarios"]:
        for p in sc["settings"]:
            assert p in patterns, (sc["id"], p)
