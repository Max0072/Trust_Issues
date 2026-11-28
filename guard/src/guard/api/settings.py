"""Настройки guard из окружения. Ключи не логируются."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from guard.contracts import FailMode, LifecyclePolicy


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    try:
        return int(raw) if raw else default
    except ValueError:
        raise RuntimeError(f"{name}: ожидалось целое число") from None


@dataclass(frozen=True)
class GuardSettings:
    data_dir: Path = Path("./guard-data")
    core_url: str = "http://localhost:8000"
    core_key: str | None = field(default=None, repr=False)
    core_timeout_s: float = 2.0
    """Таймаут одного вызова ядра: банк не ждёт дольше; нет ответа — как ядро недоступно."""
    fail_mode: FailMode = FailMode.OPEN
    """Решения ядра нет: open — платёж пропускается без проверки (PASSED_UNSCREENED), closed — 503."""
    bank_key: str | None = field(default=None, repr=False)
    operator_key: str | None = field(default=None, repr=False)
    allow_no_auth: bool = False
    policy: LifecyclePolicy = field(default_factory=LifecyclePolicy)

    @classmethod
    def from_env(cls) -> "GuardSettings":
        try:
            timeout = float(os.environ.get("GUARD_CORE_TIMEOUT_S", "") or 2.0)
        except ValueError:
            raise RuntimeError("GUARD_CORE_TIMEOUT_S: ожидалось число секунд") from None
        raw_mode = (os.environ.get("GUARD_FAIL_MODE", "") or "open").strip().lower()
        try:
            fail_mode = FailMode(raw_mode)
        except ValueError:
            raise RuntimeError("GUARD_FAIL_MODE: ожидалось open или closed") from None
        return cls(
            data_dir=Path(os.environ.get("GUARD_DATA_DIR", "") or "./guard-data"),
            core_url=os.environ.get("GUARD_CORE_URL", "") or "http://localhost:8000",
            core_key=os.environ.get("GUARD_CORE_KEY") or None,
            core_timeout_s=timeout,
            fail_mode=fail_mode,
            bank_key=os.environ.get("GUARD_BANK_KEY") or None,
            operator_key=os.environ.get("GUARD_OPERATOR_KEY") or None,
            allow_no_auth=os.environ.get("GUARD_ALLOW_NO_AUTH", "") == "1",
            policy=LifecyclePolicy(
                challenge_ttl_min=_int("GUARD_CHALLENGE_TTL_MIN", 30),
                default_cooling_off_hours=_int("GUARD_COOLING_OFF_DEFAULT_H", 24),
                confirm_window_hours=_int("GUARD_CONFIRM_WINDOW_H", 48),
            ),
        )

    @property
    def auth_enabled(self) -> bool:
        return bool(self.bank_key or self.operator_key)

    def validate(self) -> None:
        if not self.core_timeout_s > 0:
            raise RuntimeError("GUARD_CORE_TIMEOUT_S: нужно число секунд больше нуля")
        if not self.auth_enabled and not self.allow_no_auth:
            raise RuntimeError("не заданы GUARD_BANK_KEY / GUARD_OPERATOR_KEY: без авторизации guard "
                               "стартует только с GUARD_ALLOW_NO_AUTH=1")
        if self.auth_enabled and not (self.bank_key and self.operator_key):
            raise RuntimeError("нужны оба ключа: GUARD_BANK_KEY и GUARD_OPERATOR_KEY")
        if self.bank_key and self.operator_key and self.bank_key == self.operator_key:
            raise RuntimeError("GUARD_BANK_KEY и GUARD_OPERATOR_KEY совпадают: ключ банка открыл бы маршруты "
                               "оператора; задайте разные ключи")
