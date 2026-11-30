"""Decision configuration: active config, new version, simulation, partial edit, history and rollback.

- ``GET /v1/settings/decision-config`` (read) — the active configuration.
- ``PUT /v1/settings/decision-config[?base_version=dc-NNNN]`` (admin) — a whole new version: the same
  checks as PATCH (contract, catalogue limits, consistency — 422 with a list of errors), the same
  locking and ``base_version`` check (not active → 409).
- ``POST /v1/settings/decision-config/simulate`` (admin) — simulation on the fraud model history.
- ``PATCH /v1/settings/decision-config[?dry_run=true]`` (admin) — edit by a list of ``{path, value}`` using paths
  from the ``GET /v1/settings`` catalogue; body ``{"comment", "changes", "base_version"?, "actor"?}``. Each change
  is checked against the contract and catalogue limits (error → 422 with a list of ``{path, message, allowed}``).
  The result is a new version dc-NNNN (earlier ones do not change), and the engine is reloaded. Changed budgets →
  thresholds of those segments are refitted with the same ``decision.fit_thresholds`` as ``ti thresholds fit``;
  editing thresholds directly is allowed and is marked as manual in the version. ``dry_run=true`` writes nothing
  and returns the "before → after" diff and a simulation (number of payments per action before and after).
- ``GET /v1/settings/decision-config/versions`` (read) — history: who, when, comment, diff against the base.
- ``POST /v1/settings/decision-config/versions/{version}/activate[?dry_run=true]`` (admin) — make an earlier
  version active.

Before any change of the active version (PUT, PATCH, activate), the control cases are run on the new configuration with
CHAMPION (:mod:`ti.api.config_guard`): a case that passes now and stops passing → 409
``control_cases_failed`` with the list; to proceed anyway — ``force: true`` + ``reason`` (goes to the audit). The result is
the ``control_cases`` field of the response (also with ``dry_run``).

Who/why/whether the edit is manual is kept in the service state (keys :data:`HISTORY_KEY`, :data:`ACTIVATIONS_KEY`):
DecisionConfig has no such fields, and a configuration version is immutable.
"""

from __future__ import annotations

import logging
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Header, Query
from pydantic import BaseModel, ConfigDict, Field

from ti import decision, registry, settings
from ti.api import config_guard, pipeline
from ti.api.deps import AdminSvc, ApiError, ReadSvc, actor, check_id
from ti.api.pipeline import dump
from ti.api.service import Service
from ti.contracts import DecisionConfig, ModelVersions, check_config_models, paths, read_model_manifest

log = logging.getLogger("ti.api.decision_config")
router = APIRouter(tags=["decision-config"])

HISTORY_KEY = "decision_config.history"
"""Service state: version → {source, actor, key, at, comment, manual_thresholds, refit_segments, requested}."""
ACTIVATIONS_KEY = "decision_config.activations"
"""Service state: list of activations (newest first): {version, previous, at, actor, comment}."""
ACTIVATIONS_KEEP = 200
DC_VERSION = re.compile(r"^dc-\d{4,}$")
_lock = threading.Lock()


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _remember(svc: Service, version: str, **meta: Any) -> None:
    hist = dict(svc.storage.state.get(HISTORY_KEY) or {})
    hist[version] = {"version": version, "key": "admin", "at": _now().isoformat(), **meta}
    svc.storage.state.set(HISTORY_KEY, hist)


@router.get("/v1/settings/decision-config")
def get_config(svc: ReadSvc) -> dict[str, Any]:
    cfg = pipeline.active_decision_config(svc.settings)
    if cfg is None:
        raise ApiError(404, "not_found", "no active decision config (no released model)")
    return dump(cfg)


def _version_conflict(base: str | None, active: str | None) -> ApiError:
    return ApiError(409, "version_conflict", f"edit was based on {base}, active is {active}", active_version=active)


@router.put("/v1/settings/decision-config")
def put_config(cfg: DecisionConfig, svc: AdminSvc,
               base_version: Annotated[str | None, Query(description="Version the edit was based on; "
                                                                     "not active → 409.")] = None,
               dry_run: Annotated[bool, Query(description="Control cases only; writes nothing.")] = False,
               force: Annotated[bool, Query(description="Override control cases (requires reason).")] = False,
               reason: Annotated[str, Query(max_length=2000)] = "",
               x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    who = actor(x_actor)
    with _lock:
        before = pipeline.active_decision_config(svc.settings)
        active_v = before.version if before is not None else None
        if base_version is not None and base_version != active_v:
            raise _version_conflict(base_version, active_v)
        try:
            settings.check_config(cfg, before)
        except settings.SettingsError as exc:
            raise ApiError(422, "invalid_setting", str(exc), errors=exc.errors) from None
        rel = registry.active_release(svc.storage.registry)
        if rel.models is not None:
            check_config_models(cfg, rel.models)
        guard = config_guard.check(svc.settings, cfg, label=config_guard.PROPOSED)
        if dry_run:
            return {"dry_run": True, "base_version": active_v, "control_cases": guard, "config": dump(cfg)}
        forced = config_guard.enforce(guard, force=force, reason=reason)
        try:
            new = pipeline.run_put_decision_config(cfg, svc.settings, actor=who, base_version=active_v,
                                                   audit_detail=forced)
        except pipeline.ConfigVersionConflict as exc:  # another process changed the active version
            raise _version_conflict(exc.expected, exc.active) from None
        manual = any(c["path"].endswith(".thresholds") for c in settings.diff(before, new))
        _remember(svc, new.version, source="put", actor=who, based_on=new.based_on, comment="",
                  manual_thresholds=manual, refit_segments=[], forced=forced or None)
    svc.reload(f"decision-config {new.version}")
    return {"config": dump(new), "control_cases": config_guard.relabel(guard, new.version),
            "engine": svc.status_view()}


@router.post("/v1/settings/decision-config/simulate")
def simulate(svc: AdminSvc, cfg: DecisionConfig | None = None) -> dict[str, Any]:
    return dump(pipeline.run_simulate(cfg, svc.settings))


# ---------------------------------------------------------------------------
# PATCH: partial edit
# ---------------------------------------------------------------------------


class PatchBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment: str = Field("", max_length=2000, description="Why the change; required except with dry_run.")
    changes: list[settings.Change] = Field(min_length=1, max_length=200)
    base_version: str | None = Field(None, description="Version the edit was based on; not active → 409.")
    actor: str | None = None
    force: bool = Field(False, description="Apply despite control cases (409 control_cases_failed); "
                                           "requires reason, written to the audit.")
    reason: str = Field("", max_length=2000, description="Why override the control cases; required with force.")


def fraud_history(svc: Service, models: ModelVersions) -> tuple[Path, pd.DataFrame]:
    """Training feature table of the fraud model and its scores: the history used for fitting and simulation."""
    root = svc.settings.data_root
    pkg = paths.model_package_dir(models.fraud, root)
    table_dir = paths.feature_table_dir(read_model_manifest(pkg).feature_table_id, root)
    return table_dir, pipeline.models_score(pipeline.models_load(pkg), table_dir)


def _sim_view(sims: list[Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    total: dict[str, int] = {}
    for s in sims:
        counts = {a.value: n for a, n in s.action_counts.items()}
        for a, n in counts.items():
            total[a] = total.get(a, 0) + n
        out[s.segment] = {
            "payments": s.payments, "honest_payments": s.honest_payments, "fraud_payments": s.fraud_payments,
            "action_counts": counts,
            "challenge_or_above_share": s.challenge_or_above_share,
            "cooling_off_or_above_share": s.cooling_off_or_above_share,
            "hold_per_day": s.hold_per_day, "saved_eur": s.saved_eur,
            "budget": s.budget.model_dump(mode="json") if s.budget is not None else None,
        }
    return {"segments": out, "total": total}


def simulation(history: tuple[Path, pd.DataFrame], before: DecisionConfig, after: DecisionConfig) -> dict[str, Any]:
    """How many history payments get each action before and after the edit."""
    b = _sim_view(decision.simulate_detailed(*history, before))
    a = _sim_view(decision.simulate_detailed(*history, after))

    def delta(x: dict[str, int], y: dict[str, int]) -> dict[str, int]:
        return {k: y.get(k, 0) - x.get(k, 0) for k in sorted(set(x) | set(y))}

    return {
        "before": b, "after": a,
        "delta": {
            "segments": {seg: delta(b["segments"].get(seg, {}).get("action_counts", {}), v["action_counts"])
                         for seg, v in a["segments"].items()},
            "total": delta(b["total"], a["total"]),
        },
    }


@router.patch("/v1/settings/decision-config")
def patch_config(body: PatchBody, svc: AdminSvc, dry_run: Annotated[bool, Query()] = False,
                 x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    if not dry_run and not body.comment.strip():
        raise ApiError(422, "invalid_setting", "comment required: why the change",
                       errors=[{"path": "comment", "message": "required field", "allowed": None}])
    who = actor(body.actor or x_actor)
    with _lock:
        rel = registry.active_release(svc.storage.registry)
        active = pipeline.active_decision_config(svc.settings)
        if active is None or rel.models is None:
            raise ApiError(409, "no_active_config",
                           "no active decision config (no model released): nothing to edit; "
                           "defaults catalogue: GET /v1/settings")
        if body.base_version is not None and body.base_version != active.version:
            raise _version_conflict(body.base_version, active.version)
        try:
            res = settings.apply_changes(active, body.changes)
        except settings.SettingsError as exc:
            raise ApiError(422, "invalid_setting", str(exc), errors=exc.errors) from None
        new = res.config
        history = None
        history_error = None
        try:
            history = fraud_history(svc, rel.models)
        except Exception as exc:  # noqa: BLE001 - without history the edit is possible, but without refit and simulation
            history_error = f"{type(exc).__name__}: {exc}"
        if res.budget_segments:
            if history is None:
                raise ApiError(409, "no_history",
                               f"budgets changed, but there is nothing to recompute thresholds on: {history_error}")
            fitted = decision.fit_thresholds(*history, new, models=new.models, version=new.version)
            new = settings.with_thresholds(new, fitted, res.budget_segments)
        if history is not None:
            new = new.model_copy(update={"fit_report": decision.simulate(*history, new)})
        out: dict[str, Any] = {
            "dry_run": dry_run,
            "base_version": active.version,
            "changes": settings.diff(active, new),
            "refit_segments": res.budget_segments,
            "manual_thresholds": res.manual_thresholds,
            "warnings": list(new.fit_report.warnings) if new.fit_report is not None and history is not None else [],
        }
        if history_error:
            out["history_error"] = history_error
        guard = config_guard.check(svc.settings, new, label=config_guard.PROPOSED)
        out["control_cases"] = guard
        if dry_run:
            out["simulation"] = simulation(history, active, new) if history is not None else None
            out["config"] = dump(new)
            return out
        forced = config_guard.enforce(guard, force=body.force, reason=body.reason)
        try:  # conditional write: with several processes the active version may have changed
            saved = pipeline.run_put_decision_config(new, svc.settings, actor=who, base_version=active.version,
                                                     audit_detail=forced)
        except pipeline.ConfigVersionConflict as exc:
            raise _version_conflict(exc.expected, exc.active) from None
        _remember(svc, saved.version, source="patch", actor=who, based_on=active.version, comment=body.comment,
                  manual_thresholds=res.manual_thresholds, refit_segments=res.budget_segments,
                  requested=[c.model_dump(mode="json") for c in body.changes], forced=forced or None)
        config_guard.relabel(guard, saved.version)
    log.info("decision config %s → %s (%s): %s", active.version, saved.version, who, body.comment)
    svc.reload(f"decision-config patch {saved.version}")
    return {**out, "version": saved.version, "config": dump(saved), "engine": svc.status_view()}


# ---------------------------------------------------------------------------
# History and rollback
# ---------------------------------------------------------------------------


@router.get("/v1/settings/decision-config/versions")
def list_versions(svc: ReadSvc, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> dict[str, Any]:
    """Versions, newest first: who (key), when, comment, diff against the base version."""
    store = svc.storage.decision_configs
    meta = svc.storage.state.get(HISTORY_KEY) or {}
    active = registry.active_release(svc.storage.registry).decision_config_version
    known = store.versions()
    items = []
    for v in list(reversed(known))[:limit]:
        cfg = store.get(v)
        m = meta.get(v) or {}
        base_v = m.get("based_on") or cfg.based_on
        base = store.get(base_v) if base_v in known and base_v != v else None
        items.append({
            "version": v,
            "created_at": cfg.created_at.isoformat(),
            "active": v == active,
            "based_on": base_v,
            "models": cfg.models.as_dict(),
            "source": m.get("source") or ("fit" if cfg.fit_report is not None else None),
            "actor": m.get("actor"),
            "key": m.get("key"),
            "comment": m.get("comment"),
            "manual_thresholds": m.get("manual_thresholds", False),
            "refit_segments": m.get("refit_segments", []),
            "changes": settings.diff(base, cfg),
        })
    return {"active": active, "total": len(known), "items": items,
            "activations": list(svc.storage.state.get(ACTIVATIONS_KEY) or [])[:limit]}


class ActivateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment: str = Field(min_length=1, max_length=2000, description="Why roll back to this version.")
    actor: str | None = None
    force: bool = Field(False, description="Override control cases (409 control_cases_failed); requires reason.")
    reason: str = Field("", max_length=2000, description="Why override the control cases; required with force.")


@router.post("/v1/settings/decision-config/versions/{version}/activate")
def activate_version(version: str, body: ActivateBody, svc: AdminSvc,
                     dry_run: Annotated[bool, Query(description="Control cases only; writes nothing.")] = False,
                     x_actor: Annotated[str | None, Header(alias="X-Actor")] = None) -> dict[str, Any]:
    """Make a version active (rollback). The version must have been fitted for the current CHAMPION models (otherwise 409).
    Before the switch, control cases are run (ti.api.config_guard): a regression → 409 without ``force``."""
    check_id(version, DC_VERSION, "version")
    who = actor(body.actor or x_actor)
    with _lock:
        cfg = svc.storage.decision_configs.get(version)
        rel = registry.active_release(svc.storage.registry)
        if rel.models is None:
            raise registry.RegistryError("no CHAMPION: nothing to bind the config to")
        check_config_models(cfg, rel.models)
        previous = rel.decision_config_version
        guard, forced = None, ""
        if previous != version:
            guard = config_guard.check(svc.settings, cfg)
            if dry_run:
                return {"dry_run": True, "active": previous, "version": version, "control_cases": guard,
                        "config": dump(cfg)}
            forced = config_guard.enforce(guard, force=body.force, reason=body.reason)
            registry.set_active_decision_config(svc.storage.registry, version, actor=who, detail=forced)
        elif dry_run:
            return {"dry_run": True, "active": previous, "version": version, "control_cases": None,
                    "config": dump(cfg)}
        acts = list(svc.storage.state.get(ACTIVATIONS_KEY) or [])
        acts.insert(0, {"version": version, "previous": previous, "at": _now().isoformat(), "actor": who,
                        "key": "admin", "comment": body.comment, "forced": forced or None})
        svc.storage.state.set(ACTIVATIONS_KEY, acts[:ACTIVATIONS_KEEP])
    log.info("decision config: active %s (was %s), %s: %s", version, previous, who, body.comment)
    svc.reload(f"decision-config activate {version}")
    return {"active": version, "previous": previous, "changed": previous != version, "config": dump(cfg),
            "control_cases": guard, "engine": svc.status_view()}
