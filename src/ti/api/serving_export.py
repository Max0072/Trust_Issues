"""`ti datasets export-serving <каталог>`: история работы → каталог в форме загрузки.

Из работы в обучение автоматически ничего не идёт. Чтобы данные работы (SERVING-версии, метки
POST /v1/serving/labels и решений оператора, исходы и платежи из POST /v1/events) попали в обучение, человек
выгружает их этой командой, проверяет каталог и фиксирует обычной командой
``ti datasets commit <каталог> --purpose training``.

Файлы — в stored-форме (IBAN уже хешированы ключом этого развёртывания); проверка загрузки её
принимает. Метки созревания (source=MATURATION) не выгружаются: commit пересчитывает их сам.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from ti.contracts import (
    CONTROL_CASES_FILE,
    LABELS_FILE,
    LabelSource,
    paths,
    read_dataset_manifest,
    read_labels,
    write_labels,
)

if TYPE_CHECKING:
    from ti.api.pipeline import Settings


class ServingExport(BaseModel):
    serving_dataset_id: str
    """Собранная история работы (SERVING-версии + хранилища меток и событий), из которой выгружено."""
    out_dir: str
    rows: dict[str, int] = Field(default_factory=dict)
    next_step: str


def export_serving(s: Settings, out_dir: Path) -> ServingExport:
    """Текущая история работы (``pipeline.serving_dataset_id``) → ``out_dir`` в форме загрузки."""
    from ti.api import pipeline

    ds = pipeline.serving_dataset_id(s)
    if ds is None:
        raise FileNotFoundError("истории работы нет: SERVING-версий не загружено")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"каталог {out} не пуст")
    out.mkdir(parents=True, exist_ok=True)
    src = paths.dataset_dir(ds, s.data_root)
    m = read_dataset_manifest(src)
    rows: dict[str, int] = {}
    for entity, f in m.entities.items():
        if entity == "labels":
            continue
        shutil.copyfile(src / f.file, out / f"{entity}.parquet")
        rows[entity] = f.rows
    if (src / LABELS_FILE).exists():
        labels = [r for r in read_labels(src / LABELS_FILE) if r.source != LabelSource.MATURATION]
        if labels:
            rows["labels"] = write_labels(out / "labels.parquet", labels)
    if m.control_cases_file and (src / m.control_cases_file).exists():
        shutil.copyfile(src / m.control_cases_file, out / CONTROL_CASES_FILE)
    return ServingExport(serving_dataset_id=ds, out_dir=str(out), rows=rows,
                         next_step=f"проверьте каталог, затем: ti datasets commit {out} --purpose training")
