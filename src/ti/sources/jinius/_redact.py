"""Маскирование IBAN и секретов для логов и сообщений об ошибках."""

from __future__ import annotations

import re

_IBAN_RE = re.compile(r"\b([A-Z]{2}\d{2})(?:\s?[A-Z0-9]){8,30}\b")
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+")
_SECRET_KV_RE = re.compile(r"(?i)((?:client_secret|access_token|password)[\"']?\s*[:=]\s*[\"']?)[^\s&\"',}]+")


def mask_iban(iban: str | None) -> str:
    """``CY17002001280000001200527600`` → ``CY17…7600``. Пустое → ``""``."""
    if not iban:
        return ""
    s = "".join(iban.split()).upper()
    if len(s) <= 8:
        return s[:2] + "…"
    return f"{s[:4]}…{s[-4:]}"


def redact(text: str) -> str:
    """Убрать из текста IBAN, bearer-токены и значения секретов."""
    text = _BEARER_RE.sub(r"\1***", text)
    text = _SECRET_KV_RE.sub(r"\1***", text)
    return _IBAN_RE.sub(lambda m: mask_iban(m.group(0)), text)
