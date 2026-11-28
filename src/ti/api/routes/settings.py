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


DEFAULTS_VERSION = "defaults"
"""Версия шаблона умолчаний каталога: не конфигурация решений (на диск не пишется, решений по ней нет)."""


def default_config() -> DecisionConfig:
    """Стартовая конфигурация ``decision.default_config`` — только как источник умолчаний каталога."""
    placeholder = ModelVersions(fraud="-", scam_type="-", mule="-")
    return decision.default_config(placeholder, version=DEFAULTS_VERSION)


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
    """Порядок слоя решений, что работает без моделей (всё, кроме решений), типовые сценарии."""
    return settings.help_text()


@router.get("/v1/settings/{section_id}")
def get_section(section_id: str, svc: ReadSvc) -> dict[str, Any]:
    out = settings.section(build_catalog(svc), section_id)
    if out is None:
        raise ApiError(404, "not_found", f"нет раздела {section_id!r}", sections=settings.SECTION_IDS)
    return out
