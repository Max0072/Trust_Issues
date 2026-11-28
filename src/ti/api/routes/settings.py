"""Каталог настроек: GET /v1/settings, /v1/settings/help, /v1/settings/{section} (ключ чтения).

Что есть, что делает, единицы, диапазон, умолчание, текущее значение, как менять. Тексты — из
``description`` полей контрактов (ti.settings). Без выпущенной конфигурации — умолчания, текущее пусто.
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


def default_config() -> DecisionConfig:
    none = ModelVersions(fraud=pipeline.NO_MODEL, scam_type=pipeline.NO_MODEL, mule=pipeline.NO_MODEL)
    return decision.default_config(none, version=pipeline.RULES_ONLY_CONFIG_VERSION)


def _retrain(svc: Service) -> tuple[type[BaseModel], BaseModel | None] | None:
    try:
        from ti.monitoring import POLICY_KEY, RetrainPolicy
    except ImportError:  # маршрута политики ещё нет → раздел «появится»
        return None
    raw = svc.storage.state.get(POLICY_KEY)
    try:
        return RetrainPolicy, (RetrainPolicy.model_validate(raw) if raw is not None else RetrainPolicy())
    except Exception:  # noqa: BLE001 - нечитаемая политика: показываем умолчания
        return RetrainPolicy, RetrainPolicy()


def build_catalog(svc: Service) -> dict[str, Any]:
    current = None
    try:
        current = pipeline.active_decision_config(svc.settings)
    except Exception as exc:  # noqa: BLE001 - каталог отвечает и без конфигурации
        log.warning("активная конфигурация не читается: %s", exc)
    return settings.catalog(current, default_config(), service_mode=svc.mode.mode.value, retrain=_retrain(svc))


@router.get("/v1/settings")
def get_settings(svc: ReadSvc) -> dict[str, Any]:
    """Все настройки по разделам."""
    return build_catalog(svc)


@router.get("/v1/settings/help")
def get_help(_: ReadSvc) -> dict[str, Any]:
    """Порядок слоя решений, что работает без моделей, типовые сценарии со ссылками на настройки."""
    return settings.help_text()


@router.get("/v1/settings/{section_id}")
def get_section(section_id: str, svc: ReadSvc) -> dict[str, Any]:
    out = settings.section(build_catalog(svc), section_id)
    if out is None:
        raise ApiError(404, "not_found", f"нет раздела {section_id!r}", sections=settings.SECTION_IDS)
    return out
