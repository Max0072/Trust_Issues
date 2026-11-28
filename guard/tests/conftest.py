"""Фикстуры тестов guard."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from guard.api import GuardSettings, Runtime, create_app
from guard.storage import FileStore
from helpers import BANK_KEY, OP_KEY, FakeClock, FakeCore


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def core() -> FakeCore:
    return FakeCore()


@pytest.fixture
def store(tmp_path: Path) -> FileStore:
    return FileStore(tmp_path / "guard")


@pytest.fixture
def client(store: FileStore, core: FakeCore, clock: FakeClock) -> Iterator[TestClient]:
    settings = GuardSettings(data_dir=store.root, bank_key=BANK_KEY, operator_key=OP_KEY)
    app = create_app(Runtime(settings=settings, store=store, core=core, clock=clock))
    with TestClient(app) as c:
        yield c
