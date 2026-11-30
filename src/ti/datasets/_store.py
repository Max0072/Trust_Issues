"""Uploads, commit, label and event stores, dataset versions."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from ti.contracts import (
    CONTROL_CASES_FILE,
    ENTITY_NAMES,
    ENTITY_SPECS,
    IBAN_COLUMNS,
    SUPPLIER_COLUMNS,
    LABELS_FILE,
    MANIFEST_FILE,
    arrow_schema,
    CheckIssue,
    CommitProgress,
    CommitProgressCallback,
    ContractMismatch,
    DatasetManifest,
    DatasetPurpose,
    DatasetStatus,
    EntityFile,
    EntityReport,
    LabelRow,
    SubjectType,
    UploadedFile,
    ValidationReport,
    dataset_entity_path,
    hash_iban,
    iban_bank_code,
    iban_country,
    iban_key_fingerprint,
    normalize_iban,
    supplier_hashes,
    read_control_cases,
    read_dataset_entity,
    read_dataset_manifest,
    read_entity,
    read_json,
    read_labels,
    redact_control_cases,
    stored_spec,
    write_control_cases,
    write_dataset_manifest,
    write_entity,
    write_json,
    write_labels,
)
from ti.contracts.paths import ID_PREFIXES, next_id, sort_numbered
from ti.contracts.versions import DATASET_SCHEMA_VERSION
from ti.datasets import _checks as C
from ti.datasets._io import HASH_RE, Fmt, atomic_write_new, detect_format, read_source

UTC = timezone.utc
log = logging.getLogger("ti.datasets")
DS_PREFIX = ID_PREFIXES["dataset"]
UP_PREFIX = ID_PREFIXES["upload"]
LABELS_PREFIX = "labels_"
EVENTS_PREFIX = "events_"
UPLOAD_REPORT_FILE = "report.json"
UPLOAD_PURPOSE_FILE = "purpose.json"
"""Purpose of the upload (contour endpoint: POST /v1/training/datasets or
/v1/serving/datasets); stays in the upload after commit."""
MERGE_SOURCE_PREFIX = "merge:"
_META_FINGERPRINT = b"ti_iban_key_fingerprint"
_META_ENTITY = b"ti_entity"


class DatasetRejected(Exception):
    """The upload was rejected by an error-level check. The report is in ``report``."""

    def __init__(self, report: ValidationReport) -> None:
        super().__init__(f"upload rejected: {report.upload_id}")
        self.report = report


def _now(now: datetime | None) -> datetime:
    return C.as_utc(now) if now is not None else datetime.now(UTC)


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------


def create_upload(uploads_root: Path, purpose: DatasetPurpose | str = DatasetPurpose.TRAINING) -> str:
    uploads_root = Path(uploads_root)
    uploads_root.mkdir(parents=True, exist_ok=True)
    purpose = DatasetPurpose(purpose)
    for _ in range(1000):
        upload_id = next_id(uploads_root, UP_PREFIX)
        try:
            (uploads_root / upload_id).mkdir()
        except FileExistsError:
            continue
        # no file means TRAINING (as for uploads made before purposes existed)
        if purpose != DatasetPurpose.TRAINING:
            (uploads_root / upload_id / UPLOAD_PURPOSE_FILE).write_text(
                json.dumps({"purpose": purpose.value}), encoding="utf-8")
        return upload_id
    raise RuntimeError("could not allocate upload_id")  # pragma: no cover


def upload_purpose(upload_dir: Path) -> DatasetPurpose:
    """Purpose of the upload; no file (upload created before purposes existed) means TRAINING."""
    path = Path(upload_dir) / UPLOAD_PURPOSE_FILE
    if not path.is_file():
        return DatasetPurpose.TRAINING
    return DatasetPurpose(json.loads(path.read_text(encoding="utf-8"))["purpose"])


def _committed_report(upload_dir: Path) -> ValidationReport | None:
    path = upload_dir / UPLOAD_REPORT_FILE
    if not path.exists():
        return None
    rep = read_json(path, ValidationReport, DATASET_SCHEMA_VERSION, "validation_report")
    return rep if rep.status == DatasetStatus.COMMITTED and rep.dataset_id else None


def _ensure_open(upload_dir: Path) -> None:
    if not upload_dir.is_dir():
        raise FileNotFoundError(f"no upload {upload_dir.name}")
    if _committed_report(upload_dir) is not None:
        raise ValueError(f"upload {upload_dir.name} already committed")


def put_entity_file(upload_dir: Path, entity: str, source: Path | bytes, *, fmt: Fmt | None = None) -> Path:
    upload_dir = Path(upload_dir)
    if entity not in ENTITY_SPECS:
        raise ValueError(f"unknown entity {entity!r}; allowed: {', '.join(ENTITY_NAMES)}")
    _ensure_open(upload_dir)
    table = read_source(source, detect_format(source, fmt))
    dest = upload_dir / f"{entity}.parquet"
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=upload_dir)
    os.close(fd)
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, dest)
    finally:
        Path(tmp).unlink(missing_ok=True)
    return dest


def put_control_cases(upload_dir: Path, source: Path | bytes) -> Path:
    upload_dir = Path(upload_dir)
    _ensure_open(upload_dir)
    data = bytes(source) if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=upload_dir)
    os.close(fd)
    try:
        Path(tmp).write_bytes(data)
        try:
            cases = read_control_cases(Path(tmp))
        except (ValueError, ContractMismatch) as exc:
            raise ValueError(f"control_cases.json does not match the contract: {exc}") from exc
    finally:
        Path(tmp).unlink(missing_ok=True)
    dest = upload_dir / CONTROL_CASES_FILE
    write_control_cases(dest, cases)
    return dest


# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------


@dataclass
class CheckedUpload:
    report: ValidationReport
    checks: dict[str, C.EntityCheck] = field(default_factory=dict)
    labels: list[LabelRow] = field(default_factory=list)
    """Final labels of the version: upload + store + maturation (only if there are no errors)."""
    has_control_cases: bool = False

    @property
    def ok(self) -> bool:
        return self.report.status == DatasetStatus.COMMITTED


def _run_checks(
    upload_dir: Path,
    *,
    store_labels: Sequence[LabelRow],
    now: datetime,
    maturation_days: int,
    progress: CommitProgressCallback | None = None,
) -> CheckedUpload:
    upload_dir = Path(upload_dir)
    entities: dict[str, EntityReport] = {}
    missing_entities: list[str] = []
    missing_optional: list[str] = []
    checks: dict[str, C.EntityCheck] = {}
    present = [e for e in ENTITY_NAMES if (upload_dir / f"{e}.parquet").exists()]
    tell = _Teller(progress, len(present))

    for entity in ENTITY_NAMES:
        path = upload_dir / f"{entity}.parquet"
        spec = ENTITY_SPECS[entity]
        if path.exists():
            tell("entities", entity)
        if not path.exists():
            if spec.entity_required:
                entities[entity] = EntityReport(rows=0, errors=[CheckIssue(check="required", expected="entity file")])
            else:
                missing_entities.append(entity)
            continue
        try:
            table = pq.read_table(path)
        except (pa.ArrowException, OSError) as exc:
            entities[entity] = EntityReport(rows=0, errors=[CheckIssue(check="schema", expected=f"Parquet: {exc}")])
            tell.done(0)
            continue
        chk = C.check_entity(entity, table, now=now)
        checks[entity] = chk
        entities[entity] = chk.report
        missing_optional += chk.missing_optional
        tell.done(table.num_rows)

    tables: dict[str, pa.Table | None] = {e: c.table for e, c in checks.items()}

    # References
    tell("references")
    for entity, chk in checks.items():
        for col, expected, rows in C.reference_violations(entity, chk.table, tables):
            chk.report.errors.append(C.reference_issue(chk.table, col, expected, rows))

    period = C.compute_period(tables, now=now)
    gap = C.gap_issue(period)
    if gap is not None:
        host = next((e for e in C.ACTIVITY_ENTITIES if e in checks), None)
        if host:
            checks[host].report.warnings.append(gap)

    has_errors = any(r.errors for r in entities.values())
    labels: list[LabelRow] = []
    if not has_errors and "labels" in checks:
        tell("labels")
        lab_chk = checks["labels"]
        upload_labels = C.labels_from_table(lab_chk.table)
        # Store labels (POST /v1/serving/labels): references are checked here;
        # foreign subjects stay out of this version.
        valid = {st: C.key_set(tables.get(e), c) for st, (e, c) in C.LABEL_SUBJECT_REF.items()}
        own = [r for r in store_labels if r.subject_id in valid.get(r.subject_type.value, set())]
        foreign = [r for r in store_labels if r.subject_id not in valid.get(r.subject_type.value, set())]
        if foreign:
            lab_chk.report.warnings.append(CheckIssue(
                check="reference", field="subject_id", count=len(foreign),
                expected="store labels whose subject is not in the upload were left out of the version",
                examples=C._first(f"{r.subject_type.value}:{r.subject_id}" for r in foreign)))
        future = [r for r in own if r.known_at > now]
        if future:
            lab_chk.report.warnings.append(CheckIssue(check="out_of_range", field="known_at", count=len(future),
                                                      expected="store labels with known_at in the future"))
        merged, conflicts = C.merge_label_rows(upload_labels, own)
        if conflicts:
            lab_chk.report.warnings.append(CheckIssue(
                check="duplicate_key", field="subject_type,subject_id,known_at", count=conflicts,
                expected="a store label replaced the upload row with the same key"))
        labels = C.mature_labels(merged, tables.get("payments"), period_to=period.to, maturation_days=maturation_days)
        lab_chk.report.rows = len(labels)
        subjects = {
            SubjectType.PAYMENT: tables["payments"].num_rows if tables.get("payments") is not None else 0,
            SubjectType.ACCOUNT: tables["accounts"].num_rows if tables.get("accounts") is not None else 0,
        }
        lab_chk.report.warnings += C.label_share_issues(labels, subjects, period.to)

    status = DatasetStatus.REJECTED if has_errors else DatasetStatus.COMMITTED
    report = ValidationReport(
        dataset_id=None, upload_id=upload_dir.name, status=status,
        entities={e: entities[e] for e in ENTITY_NAMES if e in entities},
        missing_entities=missing_entities, missing_optional_fields=missing_optional, period=period,
    )
    return CheckedUpload(report=report, checks=checks, labels=labels,
                         has_control_cases=(upload_dir / CONTROL_CASES_FILE).exists())


class _Teller:
    """Validation progress → ``progress`` (if set). A callback failure does not abort validation."""

    def __init__(self, progress: CommitProgressCallback | None, total: int) -> None:
        self.progress, self.total, self.done_n, self.rows, self.broken = progress, total, 0, 0, False
        self.entity: str | None = None

    def __call__(self, phase: Literal["entities", "references", "labels", "write"], entity: str | None = None) -> None:
        self.entity = entity
        if self.progress is None or self.broken:
            return
        try:
            self.progress(CommitProgress(phase=phase, entity=entity, entities_done=self.done_n,
                                         entities_total=self.total, rows_done=self.rows))
        except Exception:  # noqa: BLE001 - progress is display-only
            self.broken = True

    def done(self, rows: int) -> None:
        self.done_n += 1
        self.rows += int(rows)


def _store_labels(labels_store_dir: Path | None) -> list[LabelRow]:
    if labels_store_dir is None or not Path(labels_store_dir).is_dir():
        return []
    files = sort_numbered(Path(labels_store_dir).glob(f"{LABELS_PREFIX}*.parquet"))
    out: list[LabelRow] = []
    for f in files:
        out += read_labels(f)
    return out


def validate_upload(upload_dir: Path, *, iban_hash_key: bytes) -> ValidationReport:
    """Validation without writing. status=COMMITTED means "will pass commit" (dataset_id=None)."""
    del iban_hash_key  # hashing does not affect checks; the key is needed only at commit
    return _run_checks(Path(upload_dir), store_labels=[], now=_now(None), maturation_days=30).report


# ---------------------------------------------------------------------------
# IBAN hashing: upload form → stored form
# ---------------------------------------------------------------------------


def _hash_one(v: str | None, key: bytes) -> tuple[str | None, str | None, str | None]:
    """IBAN → (hash, country, bank code). An already hashed value passes as is, without derived."""
    if v is None:
        return None, None, None
    if HASH_RE.match(v):
        return v, None, None
    n = normalize_iban(v)
    return hash_iban(n, key), iban_country(n), iban_bank_code(n)


def _supplier_columns(table: pa.Table, entity: str, iban_hash_key: bytes, have: set[str]) -> dict[str, pa.Array]:
    """Hashes of the supplier identifier and name (SUPPLIER_COLUMNS) not yet present in ``have``.

    Upload form: from supplier_tin / supplier_vat / supplier_reg_no and the name. Stored form
    without hashes: the name is present in stored form, so its hash is computed; identifiers
    cannot be recovered, so they are empty."""
    sup = SUPPLIER_COLUMNS.get(entity)
    if sup is None:
        return {}
    n = table.num_rows

    def values(col: str) -> list:
        return table.column(col).to_pylist() if col in table.column_names else [None] * n

    ids = [values(c) for c in sup.id_columns]
    names = values(sup.name_column)
    out: dict[str, pa.Array] = {}
    id_hashes: list[str | None] = []
    name_hashes: list[str | None] = []
    for i in range(n):
        parts = [col[i] for col in ids] + [None] * (3 - len(ids))
        h_id, h_name = supplier_hashes(parts[0], parts[1], parts[2], names[i], iban_hash_key)
        id_hashes.append(h_id)
        name_hashes.append(h_name)
    if sup.id_hash and sup.id_hash not in have and any(c in table.column_names for c in sup.id_columns):
        out[sup.id_hash] = pa.array(id_hashes, pa.string())
    if sup.name_hash not in have and sup.name_column in table.column_names:
        out[sup.name_hash] = pa.array(name_hashes, pa.string())
    return out


def to_stored(chk: C.EntityCheck, iban_hash_key: bytes) -> pa.Table:
    """Coerced entity table → stored form (IBAN → hash + derived columns; supplier identifiers and
    name → supplier_id_hash / supplier_name_hash)."""
    entity = chk.entity
    table = chk.table
    mapping = IBAN_COLUMNS.get(entity, {}) if chk.form != C.STORED_FORM else {}
    if not mapping and entity not in SUPPLIER_COLUMNS:
        return table
    cols: dict[str, pa.Array] = {}
    for name in stored_spec(entity).column_names:
        if name in table.column_names:
            cols[name] = table.column(name).combine_chunks()
    cols.update(_supplier_columns(table, entity, iban_hash_key, set(cols)))
    for raw, (hash_col, country_col, bank_col) in mapping.items():
        if raw not in table.column_names:
            continue
        hashes: list[str | None] = []
        countries: list[str | None] = []
        banks: list[str | None] = []
        for v in table.column(raw).to_pylist():
            h, c, b = _hash_one(v, iban_hash_key)
            hashes.append(h)
            countries.append(c)
            banks.append(b)
        cols[hash_col] = pa.array(hashes, pa.string())
        if country_col:
            cols[country_col] = pa.array(countries, pa.string())
        if bank_col:
            cols[bank_col] = pa.array(banks, pa.string())
    order = [c for c in stored_spec(entity).column_names if c in cols]
    return pa.table({c: cols[c] for c in order})


# ---------------------------------------------------------------------------
# Writing a version
# ---------------------------------------------------------------------------


def _write_version(
    datasets_root: Path,
    *,
    tables: dict[str, pa.Table],
    labels: list[LabelRow] | None,
    report: ValidationReport,
    created_at: datetime,
    source: str | None,
    fingerprint: str,
    control_cases_src: Path | None,
    iban_hash_key: bytes | None = None,
    purpose: DatasetPurpose = DatasetPurpose.TRAINING,
    content_sha256: str | None = None,
) -> ValidationReport:
    """Write the version into a temporary folder and atomically rename it to ds_NNNN.

    Control cases are written without plaintext IBANs (hashed with ``iban_hash_key``, the same key
    as the version's entities). ``None``: requests are copied as is (the key did not match the
    fingerprint)."""
    datasets_root = Path(datasets_root)
    datasets_root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp_ds_", dir=datasets_root))
    try:
        files: dict[str, EntityFile] = {}
        for entity in ENTITY_NAMES:
            if entity == "labels" or entity not in tables:
                continue
            rows = write_entity(dataset_entity_path(tmp, entity), tables[entity], entity, stored=True)
            files[entity] = EntityFile(file=f"{entity}.parquet", rows=rows, columns=tables[entity].column_names)
        if labels is not None:
            n = write_labels(tmp / LABELS_FILE, labels)
            cols = pq.read_schema(tmp / LABELS_FILE).names
            files["labels"] = EntityFile(file=LABELS_FILE, rows=n, columns=cols)
        cc_file = None
        if control_cases_src is not None and control_cases_src.exists():
            cases = read_control_cases(control_cases_src)
            if iban_hash_key is not None:
                cases = redact_control_cases(cases, iban_hash_key)
            write_control_cases(tmp / CONTROL_CASES_FILE, cases)
            cc_file = CONTROL_CASES_FILE
        for _ in range(1000):
            dataset_id = next_id(datasets_root, DS_PREFIX)
            version = int(dataset_id[len(DS_PREFIX):])
            final_report = report.model_copy(update={"dataset_id": dataset_id, "version": version,
                                                     "status": DatasetStatus.COMMITTED})
            manifest = DatasetManifest(
                dataset_id=dataset_id, version=version, created_at=created_at, source=source, entities=files,
                period=final_report.period, report=final_report, iban_key_fingerprint=fingerprint,
                control_cases_file=cc_file, purpose=purpose, content_sha256=content_sha256,
            )
            write_dataset_manifest(tmp, manifest)
            target = datasets_root / dataset_id
            if target.exists():
                continue
            try:
                os.rename(tmp, target)
            except OSError:
                if target.exists():
                    continue
                raise
            return final_report
        raise RuntimeError("could not allocate dataset_id")  # pragma: no cover
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def commit_upload(
    upload_dir: Path,
    datasets_root: Path,
    *,
    iban_hash_key: bytes,
    labels_store_dir: Path | None = None,
    source: str | None = None,
    maturation_days: int = 30,
    now: datetime | None = None,
    progress: CommitProgressCallback | None = None,
    purpose: DatasetPurpose | str | None = None,
) -> ValidationReport:
    upload_dir = Path(upload_dir)
    if not upload_dir.is_dir():
        raise FileNotFoundError(f"no upload {upload_dir}")
    done = _committed_report(upload_dir)
    if done is not None:
        return done  # repeated commit of the same upload returns the same version
    purpose_ = DatasetPurpose(purpose) if purpose is not None else upload_purpose(upload_dir)
    digest = content_digest(upload_dir, purpose_, iban_hash_key, maturation_days=maturation_days,
                            labels_store_dir=labels_store_dir)
    same = identical_latest(Path(datasets_root), purpose_, digest, source)
    if same is not None:  # same content as the contour's latest version: no second copy of history needed
        log.warning("commit: content matches the latest %s version %s — no new version created",
                    purpose_.value, same.dataset_id)
        write_json(upload_dir / UPLOAD_REPORT_FILE, same.report)
        _purge_upload_files(upload_dir)
        return same.report
    now_ = _now(now)
    checked = _run_checks(upload_dir, store_labels=_store_labels(labels_store_dir), now=now_,
                          maturation_days=maturation_days, progress=progress)
    if not checked.ok:
        write_json(upload_dir / UPLOAD_REPORT_FILE, checked.report)
        raise DatasetRejected(checked.report)
    if progress is not None:
        n = len(checked.checks)
        rows = sum(c.table.num_rows for c in checked.checks.values() if c.table is not None)
        try:
            progress(CommitProgress(phase="write", entities_done=n, entities_total=n, rows_done=rows))
        except Exception:  # noqa: BLE001
            pass
    tables = {e: to_stored(chk, iban_hash_key) for e, chk in checked.checks.items() if e != "labels"}
    report = _write_version(
        Path(datasets_root), tables=tables, labels=checked.labels, report=checked.report, created_at=now_,
        source=source, fingerprint=iban_key_fingerprint(iban_hash_key),
        control_cases_src=upload_dir / CONTROL_CASES_FILE if checked.has_control_cases else None,
        iban_hash_key=iban_hash_key, purpose=purpose_, content_sha256=digest,
    )
    write_json(upload_dir / UPLOAD_REPORT_FILE, report)
    _purge_upload_files(upload_dir)
    return report


def content_digest(upload_dir: Path, purpose: DatasetPurpose, iban_hash_key: bytes, *,
                   maturation_days: int = 30, labels_store_dir: Path | None = None) -> str:
    """SHA-256 of everything the version content depends on: entity and control case files (bytes as
    received), purpose, IBAN key fingerprint (same content under another key gives other hashes),
    label maturation window and the label store files mixed in during validation."""
    h = hashlib.sha256()
    h.update(f"{DatasetPurpose(purpose).value}\0{iban_key_fingerprint(iban_hash_key)}\0{maturation_days}\0".encode())
    if labels_store_dir is not None and Path(labels_store_dir).is_dir():
        for f in sort_numbered(Path(labels_store_dir).glob(f"{LABELS_PREFIX}*.parquet")):
            h.update(f"labels:{f.name}\0{f.stat().st_size}\0".encode())
    names = [f"{e}.{ext}" for e in ENTITY_NAMES for ext in ("parquet", "csv")] + [CONTROL_CASES_FILE]
    for name in names:
        p = Path(upload_dir) / name
        if not p.is_file():
            continue
        h.update(f"{name}\0{p.stat().st_size}\0".encode())
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def identical_latest(datasets_root: Path, purpose: DatasetPurpose, digest: str,
                     source: str | None) -> DatasetManifest | None:
    """The contour's latest uploaded version if it has the same content and ``source`` (else None).

    Only the latest: for sources where the latest version is in effect (``bank:``), re-sending an
    older export after another one must make it effective again, so it is a new version. And only
    the same source: the same files from another source are another version (the bank's export is
    replaced by the next one, a version from another source is not)."""
    bases = base_datasets(datasets_root, [purpose])
    if bases and bases[-1].content_sha256 == digest and bases[-1].source == source:
        return bases[-1]
    return None


def read_upload_report(upload_dir: Path) -> ValidationReport | None:
    """The upload's report.json (COMMITTED or REJECTED), or None if no commit has finished."""
    path = Path(upload_dir) / UPLOAD_REPORT_FILE
    if not path.exists():
        return None
    return read_json(path, ValidationReport, DATASET_SCHEMA_VERSION, "validation_report")


def _parquet_rows(path: Path) -> int | None:
    try:
        return int(pq.ParquetFile(path).metadata.num_rows)
    except (pa.ArrowException, OSError):
        return None


def upload_files(upload_dir: Path) -> dict[str, UploadedFile]:
    """Entity files of the upload: size and row count (from Parquet metadata, no data read)."""
    upload_dir = Path(upload_dir)
    out: dict[str, UploadedFile] = {}
    if not upload_dir.is_dir():
        raise FileNotFoundError(f"no upload {upload_dir.name}")
    for entity in ENTITY_NAMES:
        p = upload_dir / f"{entity}.parquet"
        if p.is_file():
            out[entity] = UploadedFile(file=p.name, bytes=p.stat().st_size, rows=_parquet_rows(p))
    cc = upload_dir / CONTROL_CASES_FILE
    if cc.is_file():
        try:
            n: int | None = len(read_control_cases(cc).cases)
        except (ValueError, ContractMismatch, OSError):
            n = None
        out["control_cases"] = UploadedFile(file=cc.name, bytes=cc.stat().st_size, rows=n)
    return out


def dataset_files(dataset_dir: Path) -> dict[str, UploadedFile]:
    """Files of a dataset version: size and row count from manifest.json."""
    dataset_dir = Path(dataset_dir)
    m = read_dataset_manifest(dataset_dir)
    out = {e: UploadedFile(file=f.file, bytes=(dataset_dir / f.file).stat().st_size if (dataset_dir / f.file).exists()
                           else 0, rows=f.rows) for e, f in m.entities.items()}
    if m.control_cases_file and (dataset_dir / m.control_cases_file).exists():
        out["control_cases"] = UploadedFile(file=m.control_cases_file,
                                            bytes=(dataset_dir / m.control_cases_file).stat().st_size)
    return out


def _purge_upload_files(upload_dir: Path) -> None:
    """After a successful commit only report.json remains in the upload: entity files and
    control_cases.json contain plaintext IBANs, and the dataset version is already written
    (hashed)."""
    for f in upload_dir.iterdir():
        if f.name in (UPLOAD_REPORT_FILE, UPLOAD_PURPOSE_FILE):
            continue
        if f.is_dir():
            shutil.rmtree(f, ignore_errors=True)
        else:
            f.unlink(missing_ok=True)


def commit_directory(
    src_dir: Path,
    uploads_root: Path,
    datasets_root: Path,
    *,
    iban_hash_key: bytes,
    labels_store_dir: Path | None = None,
    source: str | None = None,
    purpose: DatasetPurpose | str = DatasetPurpose.TRAINING,
) -> ValidationReport:
    src_dir = Path(src_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"no folder {src_dir}")
    upload_id = create_upload(Path(uploads_root), purpose)
    upload_dir = Path(uploads_root) / upload_id
    for entity in ENTITY_NAMES:
        for ext in ("parquet", "csv"):  # Parquet takes precedence over CSV
            f = src_dir / f"{entity}.{ext}"
            if f.exists():
                put_entity_file(upload_dir, entity, f)
                break
    if (src_dir / CONTROL_CASES_FILE).exists():
        put_control_cases(upload_dir, src_dir / CONTROL_CASES_FILE)
    return commit_upload(upload_dir, Path(datasets_root), iban_hash_key=iban_hash_key,
                         labels_store_dir=labels_store_dir, source=source)


# ---------------------------------------------------------------------------
# Label store (POST /v1/serving/labels) and event store (POST /v1/events)
# ---------------------------------------------------------------------------


def _append_numbered(directory: Path, prefix: str, write) -> Path:  # type: ignore[no-untyped-def]
    directory.mkdir(parents=True, exist_ok=True)
    for _ in range(1000):
        path = directory / (next_id(directory, prefix, ".parquet") + ".parquet")
        if atomic_write_new(path, write):
            return path
    raise RuntimeError(f"could not allocate a file name in {directory}")  # pragma: no cover


def append_labels(labels_store_dir: Path, rows: Sequence[LabelRow]) -> Path:
    rows = [r if isinstance(r, LabelRow) else LabelRow.model_validate(r) for r in rows]
    if not rows:
        raise ValueError("empty label batch")
    return _append_numbered(Path(labels_store_dir), LABELS_PREFIX, lambda p: write_labels(p, rows))


def append_events(
    events_store_dir: Path,
    entity: str,
    source: Path | bytes,
    *,
    iban_hash_key: bytes,
    fmt: Fmt | None = None,
    now: datetime | None = None,
) -> Path:
    """POST /v1/events: append a batch of entity rows to the raw event store.

    The batch goes through single-entity checks (schema and types, required fields, duplicate
    keys, known_at ≥ event_time); on error raises :class:`DatasetRejected`. References
    are checked when the current dataset is built (:func:`current_dataset`). IBANs are hashed
    with ``iban_hash_key`` before writing. The file is
    ``<events_store_dir>/<entity>/events_NNNN.parquet`` in stored form; old files are never changed.
    Labels are not written here; use :func:`append_labels` for them.
    """
    if entity not in ENTITY_SPECS or entity == "labels":
        raise ValueError(f"entity {entity!r} is not accepted by the event stream")
    table = read_source(source, detect_format(source, fmt))
    chk = C.check_entity(entity, table, now=_now(now))
    if chk.report.errors:
        raise DatasetRejected(ValidationReport(dataset_id=None, status=DatasetStatus.REJECTED,
                                               entities={entity: chk.report},
                                               missing_optional_fields=chk.missing_optional))
    stored = to_stored(chk, iban_hash_key)
    fingerprint = iban_key_fingerprint(iban_hash_key)

    def write(p: Path) -> None:
        write_entity(p, stored, entity, stored=True)
        t = pq.read_table(p)
        meta = dict(t.schema.metadata or {})
        meta[_META_FINGERPRINT] = fingerprint.encode()
        meta[_META_ENTITY] = entity.encode()
        pq.write_table(t.replace_schema_metadata(meta), p)

    return _append_numbered(Path(events_store_dir) / entity, EVENTS_PREFIX, write)


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------


def list_datasets(datasets_root: Path) -> list[DatasetManifest]:
    root = Path(datasets_root)
    if not root.is_dir():
        return []
    out = [
        read_dataset_manifest(d)
        for d in root.iterdir()
        if d.is_dir() and d.name.startswith(DS_PREFIX) and (d / MANIFEST_FILE).exists()
    ]
    return sorted(out, key=lambda m: m.version)


def latest_dataset(datasets_root: Path) -> DatasetManifest | None:
    items = list_datasets(datasets_root)
    return items[-1] if items else None


def base_datasets(datasets_root: Path, purposes: Sequence[DatasetPurpose | str] | None = None) -> list[DatasetManifest]:
    """Uploaded versions (no built ``merge:`` ones), by ascending version; ``purposes`` filters."""
    want = {DatasetPurpose(p) for p in purposes} if purposes is not None else None
    return [m for m in list_datasets(datasets_root) if not _is_merge(m) and (want is None or m.purpose in want)]


# ---------------------------------------------------------------------------
# Current dataset: merge of versions + appended labels and events
# ---------------------------------------------------------------------------


def _is_merge(m: DatasetManifest) -> bool:
    return bool(m.source and m.source.startswith(MERGE_SOURCE_PREFIX))


def latest_per_source(bases: Sequence[DatasetManifest], replacing: Sequence[str] = ()) -> list[DatasetManifest]:
    """Versions that take part in the merge: for each ``source`` prefix in ``replacing``, only the
    latest version with that prefix (each next one fully replaces the previous: e.g. the bank's base
    ``bank:``); all other versions are kept. Order is preserved."""
    drop: set[str] = set()
    for prefix in replacing:
        same = [m for m in bases if (m.source or "").startswith(prefix)]
        drop |= {m.dataset_id for m in same[:-1]}
    return [m for m in bases if m.dataset_id not in drop]


def _unify(tables: list[pa.Table], entity: str) -> pa.Table:
    """Concatenate stored-form tables with different sets of optional columns."""
    present = set().union(*(t.column_names for t in tables))
    schema = pa.schema([f for f in arrow_schema(entity, stored=True) if f.name in present])
    fixed = []
    for t in tables:
        cols = [t.column(f.name).cast(f.type) if f.name in t.column_names else pa.nulls(t.num_rows, f.type)
                for f in schema]
        fixed.append(pa.Table.from_arrays(cols, schema=schema))
    return pa.concat_tables(fixed)


def _dedupe_latest(table: pa.Table, key: Sequence[str]) -> pa.Table:
    """Per key, keep the row with the latest known_at (on a tie, the later one in order)."""
    keys = C._key_strings(table, key)
    known = table.column("known_at").to_pylist()
    best: dict[str, int] = {}
    for i, k in enumerate(keys):
        if k is None:
            continue
        j = best.get(k)
        if j is None or (known[i] is not None and (known[j] is None or known[i] >= known[j])):
            best[k] = i
    return table.take(pa.array(sorted(best.values()), pa.int64()))


_REF_ORDER = ("customers", "accounts", "devices", "sessions", "payees", "transactions", "payments", "decisions")


def _events_files(events_store_dir: Path | None) -> dict[str, list[Path]]:
    if events_store_dir is None or not Path(events_store_dir).is_dir():
        return {}
    out: dict[str, list[Path]] = {}
    for entity in ENTITY_NAMES:
        d = Path(events_store_dir) / entity
        if d.is_dir():
            files = sort_numbered(d.glob(f"{EVENTS_PREFIX}*.parquet"))
            if files:
                out[entity] = files
    return out


def _signature(bases: list[DatasetManifest], label_files: list[Path], events: dict[str, list[Path]],
               maturation_days: int) -> str:
    h = hashlib.sha256()
    payload = {
        "bases": [m.dataset_id for m in bases],
        "labels": [p.name for p in label_files],
        "events": {e: [p.name for p in fs] for e, fs in events.items()},
        "maturation_days": maturation_days,
    }
    h.update(json.dumps(payload, sort_keys=True).encode())
    return h.hexdigest()[:16]


def current_dataset(
    datasets_root: Path,
    *,
    labels_store_dir: Path | None = None,
    events_store_dir: Path | None = None,
    maturation_days: int = 30,
    now: datetime | None = None,
    iban_hash_key: bytes | None = None,
    purposes: Sequence[DatasetPurpose | str] = (DatasetPurpose.TRAINING,),
    replacing_sources: Sequence[str] = (),
) -> DatasetManifest | None:
    """The "current dataset" for feature computation.

    ``purposes`` selects which contour to merge: TRAINING by default (training, thresholds,
    monitoring); (SERVING,) is the decision engine history. Contours are independent: the same
    ids in TRAINING and SERVING are allowed and do not affect each other. A built version with a
    SERVING part gets purpose=SERVING (it must not be trained on).

    Merges all committed versions of the selected purposes (except those already built by this
    function), labels from ``labels_store_dir`` and events from ``events_store_dir``. The result
    is an ordinary immutable version ``ds_NNNN`` (source ``merge:...``) in ``datasets_root``: its
    folder can be passed to ``features`` like any other version. If the inputs have not changed
    since the last call, the already built version is returned; if there is one version and
    nothing appended, that version itself is returned.

    Merge rules: per entity key the row with the latest known_at wins;
    rows referencing a missing subject are dropped (warning reference); labels
    are merged by key (subject_type, subject_id, known_at), maturation is recomputed
    as of the end of the merged period. Returns None if there are no versions.
    ``iban_hash_key`` (if its fingerprint matches the versions): hash plaintext IBANs
    in control cases of old versions (schema 1.0).
    ``replacing_sources``: ``source`` prefixes for which only the latest version is in effect
    (:func:`latest_per_source`): a new export from the same source replaces the previous one instead
    of being appended to it.
    """
    datasets_root = Path(datasets_root)
    now_ = _now(now)
    all_versions = list_datasets(datasets_root)
    want = {DatasetPurpose(p) for p in purposes}
    bases = latest_per_source([m for m in all_versions if not _is_merge(m) and m.purpose in want], replacing_sources)
    if not bases:
        return None
    purpose = (DatasetPurpose.SERVING if any(m.purpose == DatasetPurpose.SERVING for m in bases)
               else DatasetPurpose.TRAINING)
    label_files = (sort_numbered(Path(labels_store_dir).glob(f"{LABELS_PREFIX}*.parquet"))
                   if labels_store_dir is not None and Path(labels_store_dir).is_dir() else [])
    events = _events_files(events_store_dir)
    if len(bases) == 1 and not label_files and not events:
        return bases[0]
    sig = _signature(bases, label_files, events, maturation_days)
    source = f"{MERGE_SOURCE_PREFIX}{','.join(m.dataset_id for m in bases)};sig={sig}"
    for m in reversed(all_versions):
        if m.source == source:
            return m

    fingerprints = {m.iban_key_fingerprint for m in bases}
    for files in events.values():
        for f in files:
            fp = (pq.read_schema(f).metadata or {}).get(_META_FINGERPRINT)
            fingerprints.add(fp.decode() if fp else "?")
    if len(fingerprints) != 1:
        raise ContractMismatch(f"versions and events hashed with different IBAN keys: {sorted(fingerprints)}")
    fingerprint = fingerprints.pop()

    # Entities
    reports: dict[str, EntityReport] = {}
    tables: dict[str, pa.Table] = {}
    for entity in _REF_ORDER:
        parts: list[pa.Table] = []
        for m in bases:
            if entity in m.entities:
                parts.append(read_dataset_entity(datasets_root / m.dataset_id, entity))
        parts += [read_entity(f, entity, stored=True) for f in events.get(entity, [])]
        if not parts:
            continue
        t = _dedupe_latest(_unify(parts, entity), ENTITY_SPECS[entity].key)
        warnings: list[CheckIssue] = []
        bad_rows: set[int] = set()
        for col, expected, rows in C.reference_violations(entity, t, tables):
            warnings.append(C.reference_issue(t, col, expected, rows))
            bad_rows |= set(rows)
        if bad_rows:
            t = t.take(pa.array([i for i in range(t.num_rows) if i not in bad_rows], pa.int64()))
        tables[entity] = t
        reports[entity] = EntityReport(rows=t.num_rows, warnings=warnings)

    period = C.compute_period(tables, now=now_)
    gap = C.gap_issue(period)
    host = next((e for e in C.ACTIVITY_ENTITIES if e in reports), None)
    if gap is not None and host:
        reports[host].warnings.append(gap)

    # Labels
    groups: list[list[LabelRow]] = []
    for m in bases:
        p = datasets_root / m.dataset_id / LABELS_FILE
        if "labels" in m.entities and p.exists():
            groups.append(read_labels(p))
    groups.append(_store_labels(labels_store_dir) if label_files else [])
    merged, _ = C.merge_label_rows(*groups)
    valid = {st: C.key_set(tables.get(e), c) for st, (e, c) in C.LABEL_SUBJECT_REF.items()}
    orphan = [r for r in merged if r.subject_id not in valid.get(r.subject_type.value, set())]
    merged = [r for r in merged if r.subject_id in valid.get(r.subject_type.value, set())]
    labels = C.mature_labels(merged, tables.get("payments"), period_to=period.to, maturation_days=maturation_days)
    lab_warn: list[CheckIssue] = []
    if orphan:
        lab_warn.append(CheckIssue(check="reference", field="subject_id", count=len(orphan),
                                   expected="payments.payment_id | accounts.account_id",
                                   examples=C._first(f"{r.subject_type.value}:{r.subject_id}" for r in orphan)))
    subjects = {SubjectType.PAYMENT: tables["payments"].num_rows if "payments" in tables else 0,
                SubjectType.ACCOUNT: tables["accounts"].num_rows if "accounts" in tables else 0}
    lab_warn += C.label_share_issues(labels, subjects, period.to)
    reports["labels"] = EntityReport(rows=len(labels), warnings=lab_warn)

    cc_src = None
    for m in reversed(bases):
        if m.control_cases_file:
            cc_src = datasets_root / m.dataset_id / m.control_cases_file
            break
    present = {e for e in tables} | {"labels"}
    missing_entities = [e for e in ENTITY_NAMES if e not in present and not ENTITY_SPECS[e].entity_required]
    report = ValidationReport(dataset_id=None, status=DatasetStatus.COMMITTED,
                              entities={e: reports[e] for e in ENTITY_NAMES if e in reports},
                              missing_entities=missing_entities, period=period)
    _write_version(datasets_root, tables=tables, labels=labels, report=report, created_at=now_, source=source,
                   fingerprint=fingerprint, control_cases_src=cc_src,
                   iban_hash_key=iban_hash_key if iban_hash_key is not None
                   and iban_key_fingerprint(iban_hash_key) == fingerprint else None, purpose=purpose)
    for m in reversed(list_datasets(datasets_root)):
        if m.source == source:
            return m
    raise RuntimeError("built version not found")  # pragma: no cover


