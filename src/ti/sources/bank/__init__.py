"""Source "bank database": the core pulls an export of the bank's customer base for the serving
history.

The bank owns the data; the service keeps a derived working copy (SERVING). Direction: the service
pulls, the bank does not push (like BoC: the core itself fetches accounts and statements).

Bank export protocol (read-only, key in ``X-API-Key``):

* ``GET <TI_BANK_URL>/bank/export/manifest`` →
  ``{"fingerprint": "<sha256>", "files": [{"name": "customers.parquet", "sha256": "…", "bytes": n,
  "rows": n}, …]}`` — files in the core upload format (``<entity>.parquet`` and ``control_cases.json``);
  ``fingerprint`` is a fingerprint of the whole export's content;
* ``GET <TI_BANK_URL>/bank/export/files/<name>`` — the file's bytes; checked against the manifest's
  ``sha256``.

The transport is pluggable (``Transport``): urllib by default, a fake in tests. The key, IBANs and
file contents never get into error texts or the log.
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
    """Base error of the bank source."""


class BankConfigError(BankError):
    """TI_BANK_* are not set or invalid."""


class BankNetworkError(BankError):
    """The bank is unavailable or did not respond in time."""


class BankHTTPError(BankError):
    def __init__(self, what: str, status: int) -> None:
        super().__init__(f"bank: {what}: HTTP {status}")
        self.status = status


class BankResponseError(BankError):
    """The bank's response is not in the expected format (or a file did not match the manifest)."""


@dataclass(frozen=True)
class Response:
    status: int
    body: bytes


Transport = Callable[[str, Mapping[str, str], float], Response]
"""(url, headers, timeout_s) → response. GET only."""


@dataclass(frozen=True)
class BankSettings:
    url: str
    key: str = field(repr=False)
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "BankSettings | None":
        """``TI_BANK_URL`` not set → None (source not configured). Without ``TI_BANK_KEY``: a configuration error."""
        e = os.environ if env is None else env
        url = (e.get(ENV_URL) or "").strip().rstrip("/")
        if not url:
            return None
        if not url.startswith(("http://", "https://")):
            raise BankConfigError(f"{ENV_URL} must start with http:// or https://")
        key = (e.get(ENV_KEY) or "").strip()
        if not key:
            raise BankConfigError(f"{ENV_URL} is set but {ENV_KEY} is not (bank export key)")
        raw = (e.get(ENV_TIMEOUT) or "").strip()
        try:
            timeout = float(raw) if raw else 30.0
        except ValueError:
            raise BankConfigError(f"{ENV_TIMEOUT} must be a number of seconds") from None
        if timeout <= 0:
            raise BankConfigError(f"{ENV_TIMEOUT} must be greater than zero")
        return cls(url=url, key=key, timeout_s=timeout)


def _urllib(url: str, headers: Mapping[str, str], timeout: float) -> Response:
    req = urllib.request.Request(url, headers=dict(headers), method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 — URL from the service settings
            return Response(r.status, r.read(MAX_FILE_BYTES + 1))
    except urllib.error.HTTPError as e:
        return Response(e.code, e.read(64 * 1024))
    except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as e:
        raise BankNetworkError(f"bank did not respond ({type(e).__name__})") from None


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
        raw = self._get(MANIFEST_PATH, "export manifest")
        try:
            data = json.loads(raw)
            fp = str(data["fingerprint"])
            files = tuple(ExportFile(name=str(f["name"]), sha256=str(f["sha256"]),
                                     bytes=_opt_int(f.get("bytes")), rows=_opt_int(f.get("rows")))
                          for f in data["files"])
        except (ValueError, KeyError, TypeError):
            raise BankResponseError("bank export manifest has an unexpected format") from None
        if not _SHA.match(fp):
            raise BankResponseError("bank export fingerprint is not sha256")
        for f in files:
            if not _NAME.match(f.name) or not _SHA.match(f.sha256):
                raise BankResponseError("bank manifest has an invalid file name or sha256")
        if len({f.name for f in files}) != len(files):
            raise BankResponseError("bank manifest has duplicate files")
        return Manifest(fp, files)

    def file(self, f: ExportFile) -> bytes:
        body = self._get(FILES_PATH + urllib.parse.quote(f.name), f"file {f.name}")
        if len(body) > MAX_FILE_BYTES:
            raise BankResponseError(f"file {f.name} exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB")
        if hashlib.sha256(body).hexdigest() != f.sha256:
            raise BankResponseError(f"file {f.name} does not match the manifest (sha256): the export changed mid-transfer")
        return body


def _opt_int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def fingerprint(files: Mapping[str, str]) -> str:
    """Export fingerprint: sha256 over "name → file sha256" pairs (order-independent). Bank and core compute it alike."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f"{name}\0{files[name]}\n".encode())
    return h.hexdigest()


def download(client: BankClient, manifest: Manifest, out_dir: Path,
             accept: Callable[[str], bool] = lambda _: True) -> tuple[dict[str, Path], list[str]]:
    """Download the manifest files that ``accept`` (by entity name) into ``out_dir``.
    → (entity → file, skipped names). The manifest fingerprint is checked against the files."""
    if fingerprint({f.name: f.sha256 for f in manifest.files}) != manifest.fingerprint:
        raise BankResponseError("export fingerprint does not match the manifest file list")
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
    log.info("bank export received: %d files, %d skipped", len(got), len(skipped))
    return got, skipped


__all__ = [
    "BankClient", "BankConfigError", "BankError", "BankHTTPError", "BankNetworkError", "BankResponseError",
    "BankSettings", "CONTROL_CASES", "ENV_KEY", "ENV_URL", "ExportFile", "FILES_PATH", "MANIFEST_PATH", "Manifest",
    "Response", "Transport", "download", "fingerprint",
]
