"""Источник «база банка»: ядро забирает выгрузку клиентской базы банка для истории контура работы.

Банк — владелец данных; сервис держит производную рабочую копию (SERVING). Направление — сервис
забирает, банк не толкает (как BoC: ядро само ходит за счетами и выписками).

Протокол выгрузки банка (только чтение, ключ в ``X-API-Key``):

* ``GET <TI_BANK_URL>/bank/export/manifest`` →
  ``{"fingerprint": "<sha256>", "files": [{"name": "customers.parquet", "sha256": "…", "bytes": n,
  "rows": n}, …]}`` — файлы в формате загрузки ядра (``<сущность>.parquet`` и ``control_cases.json``);
  ``fingerprint`` — отпечаток содержимого всей выгрузки;
* ``GET <TI_BANK_URL>/bank/export/files/<name>`` — байты файла; сверяются с ``sha256`` манифеста.

Транспорт подменяемый (``Transport``): по умолчанию urllib, в тестах — подставной. В тексты ошибок и
журнал не попадают ключ, IBAN и содержимое файлов.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

log = logging.getLogger("ti.sources.bank")

ENV_URL = "TI_BANK_URL"
ENV_KEY = "TI_BANK_KEY"
ENV_TIMEOUT = "TI_BANK_TIMEOUT_S"
MANIFEST_PATH = "/bank/export/manifest"
FILES_PATH = "/bank/export/files/"
CONTROL_CASES = "control_cases.json"
MAX_FILE_BYTES = 512 * 1024 * 1024
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}\.(parquet|json)$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class BankError(Exception):
    """Базовая ошибка источника банка."""


class BankConfigError(BankError):
    """Не заданы или неверны TI_BANK_*."""


class BankNetworkError(BankError):
    """Банк недоступен или не ответил вовремя."""


class BankHTTPError(BankError):
    def __init__(self, what: str, status: int) -> None:
        super().__init__(f"банк: {what}: HTTP {status}")
        self.status = status


class BankResponseError(BankError):
    """Ответ банка не в ожидаемом формате (или файл не совпал с манифестом)."""


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes


Transport = Callable[[str, Mapping[str, str], float], Response]
"""(url, headers, timeout_s) → ответ. Только GET."""


@dataclass(frozen=True)
class BankSettings:
    url: str
    key: str = field(repr=False)
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "BankSettings | None":
        """``TI_BANK_URL`` не задан → None (источник не настроен). Без ``TI_BANK_KEY`` — ошибка настройки."""
        e = os.environ if env is None else env
        url = (e.get(ENV_URL) or "").strip().rstrip("/")
        if not url:
            return None
        if not url.startswith(("http://", "https://")):
            raise BankConfigError(f"{ENV_URL} должен начинаться с http:// или https://")
        key = (e.get(ENV_KEY) or "").strip()
        if not key:
            raise BankConfigError(f"задан {ENV_URL}, но не задан {ENV_KEY} (ключ выгрузки банка)")
        raw = (e.get(ENV_TIMEOUT) or "").strip()
        try:
            timeout = float(raw) if raw else 30.0
        except ValueError:
            raise BankConfigError(f"{ENV_TIMEOUT} должно быть числом секунд") from None
        if timeout <= 0:
            raise BankConfigError(f"{ENV_TIMEOUT} должно быть больше нуля")
        return cls(url=url, key=key, timeout_s=timeout)


def _urllib(url: str, headers: Mapping[str, str], timeout: float) -> Response:
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 — адрес из настроек сервиса
            return Response(r.status, r.read(MAX_FILE_BYTES + 1))
    except urllib.error.HTTPError as e:
        return Response(e.code, e.read(64 * 1024))
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
        raise BankNetworkError(f"банк не ответил ({type(e).__name__})") from None


@dataclass(frozen=True)
class ExportFile:
    name: str
    sha256: str
    bytes: int | None = None
    rows: int | None = None


@dataclass(frozen=True)
class Manifest:
    fingerprint: str
    files: tuple[ExportFile, ...]

    @property
    def rows(self) -> dict[str, int]:
        return {f.name.rsplit(".", 1)[0]: f.rows for f in self.files if f.rows is not None}


class BankClient:
    def __init__(self, settings: BankSettings, transport: Transport | None = None) -> None:
        self.settings = settings
        self.transport = transport or _urllib

    def _get(self, path: str, what: str) -> bytes:
        r = self.transport(self.settings.url + path, {"X-API-Key": self.settings.key, "Accept": "*/*"},
                           self.settings.timeout_s)
        if r.status != 200:
            raise BankHTTPError(what, r.status)
        return r.body

    def manifest(self) -> Manifest:
        raw = self._get(MANIFEST_PATH, "манифест выгрузки")
        try:
            data = json.loads(raw)
            fp = str(data["fingerprint"])
            files = tuple(ExportFile(name=str(f["name"]), sha256=str(f["sha256"]),
                                     bytes=_opt_int(f.get("bytes")), rows=_opt_int(f.get("rows")))
                          for f in data["files"])
        except (ValueError, KeyError, TypeError):
            raise BankResponseError("манифест выгрузки банка не в ожидаемом формате") from None
        if not _SHA.match(fp):
            raise BankResponseError("отпечаток выгрузки банка не sha256")
        for f in files:
            if not _NAME.match(f.name) or not _SHA.match(f.sha256):
                raise BankResponseError("в манифесте банка недопустимое имя файла или sha256")
        if len({f.name for f in files}) != len(files):
            raise BankResponseError("в манифесте банка повторяются файлы")
        return Manifest(fp, files)

    def file(self, f: ExportFile) -> bytes:
        body = self._get(FILES_PATH + urllib.parse.quote(f.name), f"файл {f.name}")
        if len(body) > MAX_FILE_BYTES:
            raise BankResponseError(f"файл {f.name} больше {MAX_FILE_BYTES // (1024 * 1024)} МБ")
        if hashlib.sha256(body).hexdigest() != f.sha256:
            raise BankResponseError(f"файл {f.name} не совпал с манифестом (sha256): выгрузка менялась на ходу")
        return body


def _opt_int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def fingerprint(files: Mapping[str, str]) -> str:
    """Отпечаток выгрузки: sha256 по парам «имя → sha256 файла» (порядок не важен). Банк и ядро считают одинаково."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f"{name}\0{files[name]}\n".encode())
    return h.hexdigest()


def download(client: BankClient, manifest: Manifest, out_dir: Path,
             accept: Callable[[str], bool] = lambda _: True) -> tuple[dict[str, Path], list[str]]:
    """Скачать файлы манифеста, которые ``accept`` (по имени сущности), в ``out_dir``.
    → (сущность → файл, пропущенные имена). Отпечаток манифеста сверяется с файлами."""
    if fingerprint({f.name: f.sha256 for f in manifest.files}) != manifest.fingerprint:
        raise BankResponseError("отпечаток выгрузки не совпал со списком файлов манифеста")
    out_dir.mkdir(parents=True, exist_ok=True)
    got: dict[str, Path] = {}
    skipped: list[str] = []
    for f in manifest.files:
        entity = "control_cases" if f.name == CONTROL_CASES else f.name.rsplit(".", 1)[0]
        if (f.name.endswith(".json") and f.name != CONTROL_CASES) or not accept(entity):
            skipped.append(f.name)
            continue
        path = out_dir / f.name
        path.write_bytes(client.file(f))
        got[entity] = path
    log.info("выгрузка банка получена: %d файлов, пропущено %d", len(got), len(skipped))
    return got, skipped


__all__ = [
    "BankClient", "BankConfigError", "BankError", "BankHTTPError", "BankNetworkError", "BankResponseError",
    "BankSettings", "CONTROL_CASES", "ENV_KEY", "ENV_URL", "ExportFile", "FILES_PATH", "MANIFEST_PATH", "Manifest",
    "Response", "Transport", "download", "fingerprint",
]
