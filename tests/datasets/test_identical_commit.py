"""A commit of the same content as the latest version of the track gives that version, not a second copy."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from ti.contracts import DatasetPurpose
from ti.datasets import commit_directory, list_datasets

FIX = Path(__file__).resolve().parents[1] / "fixtures"
UPLOAD = FIX / "upload"
KEY = json.loads((FIX / "fixture_info.json").read_text())["iban_hash_key"].encode()


def _commit(tmp: Path, src: Path, purpose: DatasetPurpose = DatasetPurpose.TRAINING, key: bytes = KEY) -> str:
    rep = commit_directory(src, tmp / "uploads", tmp / "datasets", iban_hash_key=key, purpose=purpose)
    assert rep.dataset_id is not None
    return rep.dataset_id


def test_identical_commit_returns_latest_version(tmp_path: Path) -> None:
    a = _commit(tmp_path, UPLOAD)
    assert _commit(tmp_path, UPLOAD) == a
    assert _commit(tmp_path, UPLOAD, DatasetPurpose.SERVING) != a  # another track - its own version
    assert _commit(tmp_path, UPLOAD, key=b"other-key") != a  # another IBAN key - other hashes
    assert len(list_datasets(tmp_path / "datasets")) == 3
    assert list_datasets(tmp_path / "datasets")[0].content_sha256


def test_older_content_after_another_is_a_new_version(tmp_path: Path) -> None:
    """A, B, A: the latest version is B, so A becomes new again (for ``bank:`` sources the latest
    export is in effect)."""
    b_dir = tmp_path / "b"
    shutil.copytree(UPLOAD, b_dir)
    lab = pd.read_parquet(b_dir / "labels.parquet")
    lab.iloc[:-1].to_parquet(b_dir / "labels.parquet", index=False)
    a1 = _commit(tmp_path, UPLOAD)
    b = _commit(tmp_path, b_dir)
    a2 = _commit(tmp_path, UPLOAD)
    assert len({a1, b, a2}) == 3


def test_same_files_from_another_source_are_another_version(tmp_path: Path) -> None:
    def commit(source: str) -> str:
        rep = commit_directory(UPLOAD, tmp_path / "uploads", tmp_path / "datasets", iban_hash_key=KEY,
                               purpose=DatasetPurpose.SERVING, source=source)
        return rep.dataset_id

    bank = commit("bank:export")
    assert commit("api:upload") != bank
    assert commit("api:upload") == commit("api:upload")
