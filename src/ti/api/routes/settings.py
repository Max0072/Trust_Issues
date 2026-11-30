"""Settings catalogue: GET /v1/settings, /v1/settings/help, /v1/settings/{section} (read key).

What exists, what it does, units, range, default, current value, how to change it. Texts come from the
``description`` of contract fields (ti.settings). Without a released configuration: defaults, current is empty.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from ti import decision, settings
from ti.api import pipeline
from ti.api.deps import ApiError, ReadSvc
from ti.api.service import Service
from ti.contracts import DecisionConfig, ModelVersions

log = logging.getLogger("ti.api.settings")
router = APIRouter(tags=["settings"])


DEFAULTS_VERSION = "defaults"
"""Version of the catalogue defaults template: not a decision configuration (never written to disk, no decisions use it)."""


def default_config() -> DecisionConfig:
    """The starting configuration ``decision.default_config``, used only as the source of catalogue defaults."""
    placeholder = ModelVersions(fraud="-", scam_type="-", mule="-")
    return decision.default_config(placeholder, version=DEFAULTS_VERSION)


def _retrain(svc: Service) -> tuple[type[BaseModel], BaseModel | None] | None:
    try:
        from ti.monitoring import POLICY_KEY, RetrainPolicy
    except ImportError:  # the policy route does not exist yet → the section is shown as "coming"
        return None
    raw = svc.storage.state.get(POLICY_KEY)
    try:
        return RetrainPolicy, (RetrainPolicy.model_validate(raw) if raw is not None else RetrainPolicy())
    except Exception:  # noqa: BLE001 - unreadable policy: show the defaults
        return RetrainPolicy, RetrainPolicy()


def build_catalog(svc: Service) -> dict[str, Any]:
    current = None
    try:
        current = pipeline.active_decision_config(svc.settings)
    except Exception as exc:  # noqa: BLE001 - the catalogue responds even without a configuration
        log.warning("active config is unreadable: %s", exc)
    return settings.catalog(current, default_config(), service_mode=svc.mode.mode.value, retrain=_retrain(svc))


@router.get("/v1/settings")
def get_settings(svc: ReadSvc) -> dict[str, Any]:
    """All settings, by section."""
    return build_catalog(svc)


@router.get("/v1/settings/help")
def get_help(_: ReadSvc) -> dict[str, Any]:
    """Order of the decision layer, what works without models (everything except decisions), typical scenarios."""
    return settings.help_text()


@router.get("/v1/settings/{section_id}")
def get_section(section_id: str, svc: ReadSvc) -> dict[str, Any]:
    out = settings.section(build_catalog(svc), section_id)
    if out is None:
        raise ApiError(404, "not_found", f"no section {section_id!r}", sections=settings.SECTION_IDS)
    return out
