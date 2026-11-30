"""Service settings: the catalog (what exists, what it does, how to change it) and safe editing
of the decision configuration.

Decision-configuration setting texts are the ``description`` of contract fields
(ti.contracts.artifacts), in the form ``"<Title> — <text>"``, English only. The module stores and
reads nothing: configurations, the mode and the retraining policy are passed in by the assembly layer.

- :func:`catalog` / :func:`section` — the catalog for ``GET /v1/settings``;
- :func:`help_text` — the help for ``GET /v1/settings/help``;
- :func:`apply_changes` — editing by a list of :class:`Change`
  (``PATCH /v1/settings/decision-config``);
- :func:`check_config` — the same checks for a whole configuration
  (``PUT /v1/settings/decision-config``);
- :func:`diff` — the difference between two versions by catalog paths.

Imports only ti.contracts.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from ti.contracts import DecisionConfig, ServiceModeState
from ti.settings import _meta as M
from ti.settings._catalog import config_sections, diff, flatten, split_description, type_info, walk
from ti.settings._help import help_text
from ti.settings._patch import Change, PatchResult, SettingsError, apply_changes, check_config, with_thresholds
from ti.settings._paths import PathError, parse_path

__all__ = [
    "Change", "PatchResult", "PathError", "SECTION_IDS", "SettingsError", "apply_changes", "catalog", "check_config",
    "diff",
    "flatten", "help_text", "parse_path", "section", "split_description", "walk", "with_thresholds",
]

SECTION_IDS = M.SECTION_IDS


def _mode_entry(service_mode: str | None) -> dict[str, Any]:
    fi = ServiceModeState.model_fields["mode"]
    kind, allowed, _ = type_info(fi, "ServiceModeState.mode")
    return {
        "path": "service.mode", "pattern": "service.mode", "field": "ServiceModeState.mode",
        "title": M.SERVICE_MODE["title"], "description": M.SERVICE_MODE["description"],
        "type": kind, "unit": None, "allowed": allowed, "nullable": False,
        "default": "SHADOW", "current": service_mode,
        "depends_on_models": True, "model": "fraud+scam_type+mule (LIVE)",
        "editable": True, "change": {**M.MODE_ROUTE, "body": {"mode": "SHADOW | LIVE", "reason": "…"}},
        "applies": {"immediately": True, "note": M.SERVICE_MODE["applies"]},
    }


def _retrain_entries(model: type[BaseModel], current: BaseModel | None) -> list[dict[str, Any]]:
    out = []
    cur = current.model_dump(mode="json") if current is not None else {}
    for name, fi in model.model_fields.items():
        key = f"{model.__name__}.{name}"
        kind, allowed, nullable = type_info(fi, key)
        texts = M.RETRAIN_TEXTS.get(name)
        parsed = split_description(fi.description)
        title, desc = ((texts["title"], texts["description"]) if texts else parsed if parsed
                       else (name, fi.description or ""))
        default = None if fi.is_required() else fi.get_default(call_default_factory=True)
        out.append({
            "path": f"retrain.{name}", "pattern": f"retrain.{name}", "field": key,
            "title": title, "description": desc, "type": kind, "unit": M.RETRAIN_UNITS.get(name),
            "allowed": allowed, "nullable": nullable, "default": default, "current": cur.get(name),
            "depends_on_models": False, "model": None, "editable": True,
            "change": {**M.RETRAIN_ROUTE, "body": {name: "<value>"}},
            "applies": {"immediately": False, "note": M.RETRAIN_APPLIES},
        })
    return out


def catalog(
    current: DecisionConfig | None,
    defaults: DecisionConfig,
    *,
    service_mode: str | None = None,
    retrain: tuple[type[BaseModel], BaseModel | None] | None = None,
) -> dict[str, Any]:
    """Catalog of all settings by section.

    ``current`` — the active configuration (None — not released: "current" is empty, defaults from
    ``defaults``);
    ``defaults`` — the starting configuration (decision.default_config); 
    ``service_mode`` — service mode;
    ``retrain`` — (retraining policy class, current value); None — the section is "coming later".
    """
    by_section = config_sections(current, defaults)
    sections = []
    for meta in M.SECTIONS:
        sid = meta["id"]
        s: dict[str, Any] = {**meta, "status": "available", "groups": by_section[sid]["groups"],
                             "settings": list(by_section[sid]["settings"])}
        if sid == M.MODE_SECTION:
            s["settings"].insert(0, _mode_entry(service_mode))
        if sid == "retrain":
            if retrain is None:
                s.update(status="coming", note=M.RETRAIN_COMING)
            else:
                s["settings"] = _retrain_entries(*retrain)
        sections.append(s)
    return {
        "config_version": current.version if current is not None else None,
        "config_active": current is not None,
        "models": current.models.as_dict() if current is not None else None,
        "segments": [sg.name for sg in (current or defaults).segments],
        "patch": help_text()["patch"],
        "help": "/v1/settings/help",
        "sections": sections,
    }


def section(cat: dict[str, Any], section_id: str) -> dict[str, Any] | None:
    for s in cat["sections"]:
        if s["id"] == section_id:
            return {"config_version": cat["config_version"], "config_active": cat["config_active"], **s}
    return None
