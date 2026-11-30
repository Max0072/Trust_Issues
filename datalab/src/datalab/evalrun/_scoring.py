"""Batch scoring of a feature table with a service model package (model.cbm, package 2.0 without a calibrator).

The service has no command/route "score another dataset's feature table with model N"
(`models.score_feature_table` exists only inside the process). So the package is read as an
artifact: features and categorical ones come from manifest.json, the score is the raw probability. Agreement with
the service's execution is checked against risk_score from the decision journal (`self_check`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostClassifier, Pool

from ti.contracts import (
    CAT_MISSING,
    ModelTask,
    model_file_path,
    read_model_manifest,
)


class PackageScorer:
    """Binary service model package → probability of class 1."""

    def __init__(self, package_dir: Path) -> None:
        self.manifest = read_model_manifest(Path(package_dir))
        if self.manifest.task != ModelTask.BINARY:
            raise ValueError(f"{self.manifest.version}: expected a binary model")
        self.model = CatBoostClassifier()
        self.model.load_model(str(model_file_path(Path(package_dir))))
        self.features = list(self.manifest.features)
        self.cats = set(self.manifest.categorical_features)
        self.missing = self.manifest.cat_missing_token or CAT_MISSING
        self.version = self.manifest.version

    def frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """CatBoost input as in the service: categories are strings (missing → CAT_MISSING), numbers are float64/NaN."""
        cols: dict[str, pd.Series] = {}
        for f in self.features:
            if f not in df.columns:
                cols[f] = pd.Series(self.missing if f in self.cats else np.nan, index=df.index,
                                    dtype=object if f in self.cats else "float64")
            elif f in self.cats:
                o = df[f].astype(object)
                cols[f] = o.where(pd.notna(o), self.missing).astype(str)
            else:
                cols[f] = pd.to_numeric(df[f].astype(object).where(df[f].notna(), np.nan), errors="coerce").astype("float64")
        return pd.DataFrame(cols, index=df.index, columns=self.features)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0)
        x = self.frame(df)
        idx = [i for i, f in enumerate(self.features) if f in self.cats]
        raw = np.asarray(self.model.predict_proba(Pool(x, cat_features=idx)), float)[:, 1]
        return np.clip(raw, 0.0, 1.0)  # package 2.0: no calibration, score = raw probability


def iter_table(table_dir: Path, columns: list[str], batch_rows: int = 500_000) -> Iterator[pd.DataFrame]:
    """The service's feature table (data.parquet) in chunks and only the needed columns, for large sets."""
    f = pq.ParquetFile(Path(table_dir) / "data.parquet")
    have = set(f.schema_arrow.names)
    cols = [c for c in dict.fromkeys(columns) if c in have]
    for batch in f.iter_batches(batch_size=batch_rows, columns=cols):
        yield batch.to_pandas()


def score_account_table(table_dir: Path, scorer: PackageScorer, keep: list[str]) -> pd.DataFrame:
    """Model 3 scores over all snapshots of the accounts table: ``keep`` + mule_score."""
    parts = []
    for chunk in iter_table(table_dir, [*keep, *scorer.features]):
        out = chunk[[c for c in keep if c in chunk.columns]].copy()
        out["mule_score"] = scorer.score(chunk)
        parts.append(out)
    if not parts:
        return pd.DataFrame(columns=[*keep, "mule_score"])
    return pd.concat(parts, ignore_index=True)
