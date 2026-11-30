"""Commit progress (CommitProgressCallback) and upload files for the status of GET /v1/training/datasets/{upload_id}."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from ti import datasets
from ti.contracts import CONTROL_CASES_FILE, CommitProgress, DatasetStatus

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
KEY = json.loads((FIXTURES / "fixture_info.json").read_text(encoding="utf-8"))["iban_hash_key"].encode()
NOW = datetime(2026, 11, 28, 12, tzinfo=timezone.utc)


def _upload(src: Path, roots: dict[str, Path]) -> Path:
    up = roots["uploads"] / datasets.create_upload(roots["uploads"])
    for f in sorted(src.glob("*.parquet")):
        datasets.put_entity_file(up, f.stem, f)
    datasets.put_control_cases(up, src / CONTROL_CASES_FILE)
    return up


def test_upload_files_and_progress(src: Path, roots: dict[str, Path]) -> None:
    up = _upload(src, roots)
    files = datasets.upload_files(up)
    entities = sorted(f.stem for f in src.glob("*.parquet"))
    assert sorted(k for k in files if k != "control_cases") == entities
    for e in entities:
        assert files[e].rows == pq.ParquetFile(src / f"{e}.parquet").metadata.num_rows and files[e].bytes > 0
    assert files["control_cases"].rows and files["control_cases"].rows > 0
    assert datasets.read_upload_report(up) is None

    seen: list[CommitProgress] = []
    rep = datasets.commit_upload(up, roots["datasets"], iban_hash_key=KEY, now=NOW, progress=seen.append)
    assert rep.status == DatasetStatus.COMMITTED
    ents = [p for p in seen if p.phase == "entities"]
    assert [p.entity for p in ents] == [e for e in datasets._store.ENTITY_NAMES if e in entities]
    assert all(p.entities_total == len(entities) for p in seen)
    assert [p.entities_done for p in ents] == list(range(len(entities)))
    rows = [p.rows_done for p in ents]
    assert rows == sorted(rows) and rows[0] == 0
    phases = [p.phase for p in seen]
    assert phases.index("references") > phases.index("entities") and phases[-1] == "write"
    last = seen[-1]
    assert last.entities_done == len(entities) and last.rows_done == sum(files[e].rows or 0 for e in entities)
    # after commit there are no files in the upload; the files are in the dataset version
    assert datasets.upload_files(up) == {}
    assert datasets.read_upload_report(up) == rep
    ds_files = datasets.dataset_files(roots["datasets"] / rep.dataset_id)
    assert set(entities) <= set(ds_files) and ds_files["payments"].rows == files["payments"].rows


def test_rejected_report_is_readable_and_broken_callback_ignored(src: Path, roots: dict[str, Path]) -> None:
    up = roots["uploads"] / datasets.create_upload(roots["uploads"])
    datasets.put_entity_file(up, "customers", b"customer_id,customer_type\ncust_x,ALIEN\n", fmt="csv")

    def boom(_: CommitProgress) -> None:
        raise RuntimeError("callback broken")

    with pytest.raises(datasets.DatasetRejected):
        datasets.commit_upload(up, roots["datasets"], iban_hash_key=KEY, now=NOW, progress=boom)
    rep = datasets.read_upload_report(up)
    assert rep is not None and rep.status == DatasetStatus.REJECTED
