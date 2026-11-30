"""Index of the file-based decision log: a miss and a lookup without reading the whole log."""

from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path

import pytest

from ti.contracts import DecisionEventType, paths
from ti.storage.files import FileDecisionLog

from tests.storage.test_contract import _rec, fixture_records


@pytest.fixture
def base():  # noqa: ANN201
    return fixture_records()[0]


def _spy_scans(log: FileDecisionLog, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []
    orig = log._scan

    def scan(name: str, ino: int, start: int) -> None:
        calls.append((name, start))
        orig(name, ino, start)

    monkeypatch.setattr(log, "_scan", scan)
    return calls


def test_new_payment_lookup_reads_nothing(tmp_path: Path, base, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """A new payment_id (the usual case on every decision) does not read the log: previously it read the whole log."""
    log = FileDecisionLog(tmp_path)
    log.append([_rec(base, i) for i in range(300)])
    assert log.by_payment("pmt_000") is not None  # the index is built
    calls = _spy_scans(log, monkeypatch)
    reads: list[Path] = []
    orig_read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: reads.append(self) or orig_read(self, *a, **k))
    for i in range(300, 400):
        assert log.by_payment(f"pmt_{i:03d}") is None
        log.append([_rec(base, i)])
    assert calls == [] and reads == []
    assert log.by_payment("pmt_399").decision_id == "dec_399"
    assert log.get("dec_150").payment_id == "pmt_150"


def test_other_process_appends_are_read_incrementally(tmp_path: Path, base, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    mine, other = FileDecisionLog(tmp_path), FileDecisionLog(tmp_path)
    mine.append([_rec(base, i) for i in range(5)])
    assert mine.by_payment("pmt_004") is not None
    calls = _spy_scans(mine, monkeypatch)
    other.append([_rec(base, 5)])  # another process (CLI) appended to the same day file
    assert mine.by_payment("pmt_005").decision_id == "dec_005"
    [(name, start)] = calls
    assert start > 0  # only the tail was read
    other.append([_rec(base, 6, day=1)])  # and a new day file
    assert mine.by_payment("pmt_006").decision_id == "dec_006"


def test_latest_record_of_a_decision(tmp_path: Path, base) -> None:  # noqa: ANN001
    log = FileDecisionLog(tmp_path)
    first = _rec(base, 1)
    log.append([first, _rec(base, 2)])
    answered = first.model_copy(update={"event_type": DecisionEventType.CHALLENGE_ANSWERED,
                                        "created_at": first.created_at + timedelta(days=1)})
    FileDecisionLog(tmp_path).append([answered])  # into the next day's file, by another instance
    assert log.get("dec_001").event_type == "CHALLENGE_ANSWERED"
    assert log.by_payment("pmt_001").event_type == "CHALLENGE_ANSWERED"


def test_rewritten_file_rebuilds_index(tmp_path: Path, base) -> None:  # noqa: ANN001
    """Erasing a subject rewrites the file by atomic replacement: offsets of the previous index become invalid."""
    log = FileDecisionLog(tmp_path)
    log.append([_rec(base, i) for i in range(3)])
    assert log.get("dec_002") is not None
    f = next(paths.decision_log_dir(tmp_path).glob("*.jsonl"))
    lines = f.read_text(encoding="utf-8").splitlines()
    tmp = f.with_suffix(".tmp")
    tmp.write_text("\n".join([lines[2]]) + "\n", encoding="utf-8")  # only dec_002 is left, at a different offset
    os.replace(tmp, f)
    assert log.by_payment("pmt_000") is None
    assert log.get("dec_002").payment_id == "pmt_002"


def test_torn_tail_is_indexed_once_complete(tmp_path: Path, base) -> None:  # noqa: ANN001
    log = FileDecisionLog(tmp_path)
    log.append([_rec(base, 0)])
    assert log.by_payment("pmt_000") is not None
    f = next(paths.decision_log_dir(tmp_path).glob("*.jsonl"))
    line = _rec(base, 1).model_dump_json(by_alias=True)
    with f.open("a", encoding="utf-8") as fh:  # another process is writing: the line is not finished yet
        fh.write(line[:40])
    assert log.by_payment("pmt_001") is None
    with f.open("a", encoding="utf-8") as fh:
        fh.write(line[40:] + "\n")
    assert log.by_payment("pmt_001").decision_id == "dec_001"
