"""evalrun's working TI_DATA_DIR directories are in a temporary folder by default, not in datalab/data."""

from __future__ import annotations

import tempfile
from pathlib import Path

from datalab.evalrun import DATALAB_ROOT, default_work_dir


def test_default_work_dir_is_a_fresh_temp_dir(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    a, b = default_work_dir(Path("/x/eval-out")), default_work_dir(Path("/x/eval-out"))
    assert a != b and a.is_dir() and b.is_dir()
    assert a.parent == tmp_path and a.name.startswith("ti-evalrun-eval-out-")
    assert DATALAB_ROOT not in a.parents
