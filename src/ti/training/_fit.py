"""Обучение CatBoost и предсказание сырых вероятностей."""

from __future__ import annotations

import io
import logging
import re
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from ti.contracts import TrainingParams

log = logging.getLogger("ti.training")

MAX_ITERATIONS = 2000
"""Верхняя граница итераций: обучение на сотнях тысяч строк должно занимать минуты."""
EARLY_STOPPING_ROUNDS = 50


@dataclass
class Fitted:
    model: CatBoostClassifier
    params: dict[str, Any]
    best_iteration: int
    features: list[str]
    categorical: list[str]


def catboost_params(params: TrainingParams, *, multiclass: bool, classes: list[str] | None = None) -> dict[str, Any]:
    p: dict[str, Any] = {
        "iterations": int(min(max(params.iterations, 1), MAX_ITERATIONS)),
        "depth": int(params.depth),
        "learning_rate": float(params.learning_rate),
        "random_seed": int(params.seed),
        "loss_function": "MultiClass" if multiclass else "Logloss",
        "max_ctr_complexity": 2,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": -1,
    }
    if multiclass:
        p["class_names"] = list(classes or [])
    return p


IterationCallback = Callable[[int, int], None]
"""(итерация с 1, верхняя граница итераций)."""


class _Iterations:
    """Callback CatBoost: после каждой итерации — ``on_iteration(i, n)``. Дёшево (одно сравнение и вызов);
    сбой внутри не прерывает обучение."""

    def __init__(self, on_iteration: IterationCallback, total: int) -> None:
        self.on_iteration, self.total, self.broken = on_iteration, total, False

    def after_iteration(self, info: Any) -> bool:
        if not self.broken:
            try:
                self.on_iteration(int(info.iteration), self.total)
            except Exception:  # noqa: BLE001 - ход обучения только для показа
                self.broken = True
        return True


def pool(x: pd.DataFrame, categorical: list[str], y: pd.Series | np.ndarray | None = None,
         weight: np.ndarray | None = None) -> Pool:
    cats = set(categorical)
    idx = [i for i, c in enumerate(x.columns) if c in cats]
    return Pool(x, label=None if y is None else np.asarray(y), cat_features=idx,
                weight=None if weight is None else np.asarray(weight, dtype=float))


def fit(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_valid: pd.DataFrame | None,
    y_valid: pd.Series | None,
    categorical: list[str],
    params: TrainingParams,
    *,
    multiclass: bool,
    classes: list[str] | None = None,
    iterations: int | None = None,
    on_iteration: IterationCallback | None = None,
    w_train: np.ndarray | None = None,
    w_valid: np.ndarray | None = None,
) -> Fitted:
    """Обучить CatBoost. Есть valid — early stopping по valid и лучшая итерация.
    ``on_iteration(i, n)`` — после каждой итерации (ход обучения). ``w_train`` / ``w_valid`` — веса строк
    (None — все 1, как раньше)."""
    cb = catboost_params(params, multiclass=multiclass, classes=classes)
    if iterations is not None:
        cb["iterations"] = int(max(1, iterations))
    cats = [c for c in categorical if c in x_train.columns]
    train_pool = pool(x_train, cats, y_train, w_train)
    use_eval = x_valid is not None and y_valid is not None and len(x_valid) > 0 and iterations is None
    fit_kwargs: dict[str, Any] = {}
    if use_eval:
        assert x_valid is not None and y_valid is not None
        fit_kwargs = {
            "eval_set": pool(x_valid, cats, y_valid, w_valid),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "use_best_model": True,
        }
    if on_iteration is not None:
        fit_kwargs["callbacks"] = [_Iterations(on_iteration, int(cb["iterations"]))]
    model = CatBoostClassifier(**cb)
    err = io.StringIO()
    model.fit(train_pool, log_cerr=err, **fit_kwargs)
    _relay_catboost_stderr(err.getvalue())
    best = model.get_best_iteration() if use_eval else None
    best_it = int(best) if best is not None else int(model.tree_count_ or cb["iterations"]) - 1
    used = {k: v for k, v in cb.items()}
    used["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS if use_eval else None
    used["best_iteration"] = best_it
    used["tree_count"] = int(model.tree_count_ or 0)
    return Fitted(model=model, params=used, best_iteration=best_it, features=list(x_train.columns), categorical=cats)


_ABSENT_CLASSES_RE = re.compile(r"^Found only \d+ unique classes in the data, but have defined \d+ classes")
"""Ожидаемое сообщение CatBoost, когда части схем мошенничества нет в train: это не ошибка данных —
обучение пишет своё пояснение (заметка отчёта «классов нет в train»), а модель даёт таким классам
вероятность 0."""


def _relay_catboost_stderr(text: str) -> None:
    """Сообщения CatBoost в stderr — в журнал ``ti.training``; ожидаемое про отсутствующие классы — только debug."""
    for line in text.splitlines():
        if not line.strip():
            continue
        if _ABSENT_CLASSES_RE.match(line):
            log.debug("catboost: %s", line)
        else:
            log.warning("catboost: %s", line)


def raw_proba(f: Fitted, x: pd.DataFrame, *, multiclass: bool) -> np.ndarray:
    """BINARY → P(1) shape (n,); MULTICLASS → shape (n, k) в порядке classes модели."""
    if len(x) == 0:
        return np.zeros((0, len(f.model.classes_))) if multiclass else np.zeros(0)
    proba = np.asarray(f.model.predict_proba(pool(x, f.categorical)), dtype=float)
    return proba if multiclass else proba[:, 1]
