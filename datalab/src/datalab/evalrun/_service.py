"""The service as a process: `uv run --project <root> ti ...` and `ti serve` on a free port.

Service modules are not imported; we read only what it writes to TI_DATA_DIR.
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

# src/datalab/evalrun/_service.py → repository root
REPO_ROOT = Path(__file__).resolve().parents[4]
IBAN_KEY = "datalab-dev-key"


class ServiceError(RuntimeError):
    """A service command failed (the text is stderr)."""


@dataclass
class Ti:
    """One TI_DATA_DIR and the service commands run over it."""

    data_dir: Path
    project: Path = field(default_factory=lambda: Path(os.environ.get("DATALAB_TI_PROJECT", REPO_ROOT)))
    log: list[dict[str, Any]] = field(default_factory=list)

    def env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if not k.startswith("TI_") or k.startswith("TI_DUCKDB_")}
        env.update(TI_DATA_DIR=str(self.data_dir), TI_IBAN_HASH_KEY=IBAN_KEY, TI_ALLOW_NO_AUTH="1")
        env.pop("VIRTUAL_ENV", None)  # uv --project picks the root environment itself
        return env

    def cmd(self, *args: str) -> list[str]:
        return ["uv", "run", "--quiet", "--project", str(self.project), "ti", *args]

    def run(self, *args: str, ok: Sequence[int] = (0,), timeout: float | None = None) -> tuple[int, Any, str]:
        """Run `ti <args>`; parse stdout as JSON (if possible). Returns (code, json|text, stderr)."""
        t0 = time.perf_counter()
        p = subprocess.run(self.cmd(*args), env=self.env(), capture_output=True, text=True, timeout=timeout)
        dt = round(time.perf_counter() - t0, 3)
        self.log.append({"cmd": "ti " + " ".join(args), "rc": p.returncode, "seconds": dt})
        try:
            out: Any = json.loads(p.stdout) if p.stdout.strip() else None
        except json.JSONDecodeError:
            out = p.stdout
        if p.returncode not in ok:
            raise ServiceError(f"ti {' '.join(args)} → exit code {p.returncode}: {p.stderr.strip()[-2000:]}")
        return p.returncode, out, p.stderr

    # --- steps --------------------------------------------------------------
    def commit(self, upload_dir: Path, purpose: str = "serving") -> dict[str, Any]:
        """The test set becomes the decision engine's customer history (the serving circuit, SERVING)."""
        _, rep, _ = self.run("datasets", "commit", str(upload_dir), "--purpose", purpose)
        return rep

    def features(self, dataset_id: str, subject: str) -> dict[str, Any]:
        _, man, _ = self.run("features", "build", "--dataset", dataset_id, "--for", subject)
        return man


def copy_release(train_dir: Path, eval_dir: Path) -> None:
    """The training release (registry, model packages, decision configs) → a new TI_DATA_DIR without train data.

    Train datasets, features, labels and journal are not copied: the service's online store in
    eval_dir is built from the test set only.
    """
    if eval_dir.exists():
        shutil.rmtree(eval_dir)
    eval_dir.mkdir(parents=True)
    for sub in ("registry", "models", "config", "training_runs"):
        src = train_dir / sub
        if src.exists():
            shutil.copytree(src, eval_dir / sub, ignore=shutil.ignore_patterns("*.lock"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Client:
    """HTTP to ti serve: a single keep-alive connection."""

    def __init__(self, port: int, timeout: float = 120.0) -> None:
        self.port, self.timeout = port, timeout
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)

    def request(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        for attempt in (0, 1):
            try:
                self.conn.request(method, path, body=data, headers=headers)
                r = self.conn.getresponse()
                raw = r.read()
                try:
                    return r.status, json.loads(raw) if raw else None
                except json.JSONDecodeError:
                    return r.status, raw.decode(errors="replace")
            except (http.client.HTTPException, ConnectionError, OSError):
                self.conn.close()
                self.conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def close(self) -> None:
        self.conn.close()


@contextmanager
def serve(ti: Ti, *, start_timeout: float = 1800.0) -> Iterator[tuple[Client, dict[str, Any]]]:
    """`ti serve` on a free port; waits for /healthz with status=ok. Returns (client, healthz)."""
    port = _free_port()
    log_path = ti.data_dir.parent / f"{ti.data_dir.name}.serve.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(ti.cmd("serve", "--port", str(port)), env=ti.env(), stdout=logf, stderr=subprocess.STDOUT)
        client = Client(port)
        t0 = time.perf_counter()
        try:
            health: dict[str, Any] | None = None
            while time.perf_counter() - t0 < start_timeout:
                if proc.poll() is not None:
                    raise ServiceError(f"ti serve exited with code {proc.returncode}; log: {log_path}")
                try:
                    code, h = client.request("GET", "/healthz")
                    if code == 200 and isinstance(h, dict) and h.get("status") == "ok":
                        health = h
                        break
                except OSError:
                    pass
                time.sleep(0.5)
            if health is None:
                raise ServiceError(f"ti serve did not start within {start_timeout} s; log: {log_path}")
            health["startup_seconds"] = round(time.perf_counter() - t0, 3)
            ti.log.append({"cmd": f"ti serve --port {port}", "rc": None, "seconds": health["startup_seconds"]})
            yield client, health
        finally:
            client.close()
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


def replay(client: Client, requests: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """POST /v1/serving/decisions for each request in order; responses and errors."""
    t0 = time.perf_counter()
    ok: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    for req in requests:
        code, body = client.request("POST", "/v1/serving/decisions", req)
        if code == 200 and isinstance(body, dict):
            ok[req["payment_id"]] = body
        else:
            errors.append({"payment_id": req["payment_id"], "status": code, "body": str(body)[:500]})
    dt = time.perf_counter() - t0
    lat = sorted(int(b.get("latency_ms", 0)) for b in ok.values())
    return {
        "responses": ok,
        "errors": errors,
        "seconds": round(dt, 3),
        "per_second": round(len(requests) / dt, 2) if dt > 0 else None,
        "latency_ms_p50": lat[len(lat) // 2] if lat else None,
        "latency_ms_p99": lat[min(len(lat) - 1, int(0.99 * len(lat)))] if lat else None,
    }
