"""Ошибки адаптера BoC. Тексты не содержат секретов, токенов, IBAN и номеров счетов."""

from __future__ import annotations

import re

# IBAN (две буквы, две цифры, 10–30 символов), длинные числа (номера счетов) и токены.
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]){10,30}\b", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d{8,}")
_BEARER_RE = re.compile(r"(?i)bearer\s+\S+")


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Убрать из текста секреты, IBAN, номера счетов и токены."""
    out = text
    for s in secrets:
        if s:
            out = out.replace(s, "***")
    out = _BEARER_RE.sub("Bearer ***", out)
    out = _IBAN_RE.sub("<iban>", out)
    out = _DIGITS_RE.sub("<num>", out)
    return out


class BocError(Exception):
    """Базовая ошибка адаптера BoC."""


class BocConfigError(BocError):
    """Не заданы или неверны настройки (переменные окружения)."""


class BocNetworkError(BocError):
    """Сеть недоступна или банк не ответил за отведённое время."""


class BocHTTPError(BocError):
    """Банк ответил ошибкой. ``route`` — имя операции, без адреса и параметров."""

    def __init__(self, route: str, status: int, code: str | None, message: str) -> None:
        self.route = route
        self.status = status
        self.code = code
        self.message = message
        tail = f" code={code}" if code else ""
        super().__init__(f"BoC {route}: HTTP {status}{tail}: {message}" if message else f"BoC {route}: HTTP {status}{tail}")


class BocResponseError(BocError):
    """Ответ банка не в ожидаемом формате."""
