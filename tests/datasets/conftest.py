from __future__ import annotations

import shutil
from pathlib import Path

import pytest

UPLOAD = Path(__file__).resolve().parents[1] / "fixtures" / "upload"


@pytest.fixture
def src(tmp_path: Path) -> Path:
    """A copy of the sample upload that the test may corrupt."""
    d = tmp_path / "src"
    shutil.copytree(UPLOAD, d)
    return d


@pytest.fixture
def roots(tmp_path: Path) -> dict[str, Path]:
    return {
        "uploads": tmp_path / "data" / "uploads",
        "datasets": tmp_path / "data" / "datasets",
        "labels": tmp_path / "data" / "labels",
        "events": tmp_path / "data" / "events",
    }
