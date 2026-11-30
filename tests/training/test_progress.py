"""Training progress: the CatBoost iteration callback (ti.contracts.FitProgressCallback)."""

from __future__ import annotations

from pathlib import Path

from ti import training
from ti.contracts import FitProgressCallback, TrainingParams

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "data"
FT_ACCOUNTS = FIXTURES / "features" / "ft_0002"
FT_PAYMENTS = FIXTURES / "features" / "ft_0004"
FAST = TrainingParams(iterations=40, depth=4, learning_rate=0.2)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, int]] = []

    def __call__(self, phase: str, iteration: int, iterations: int) -> None:
        self.calls.append((phase, iteration, iterations))


def test_fit_reports_iterations(tmp_path: Path) -> None:
    rec = Recorder()
    assert isinstance(rec, FitProgressCallback)
    training.train_mule(FT_ACCOUNTS, tmp_path / "mule-0002", version="mule-0002", params=FAST, progress=rec)
    fit = [c for c in rec.calls if c[0] == "fit"]
    assert fit and fit[0][1] == 1 and all(n == 40 for _, _, n in fit)
    its = [i for _, i, _ in fit]
    assert its == sorted(its) and its[-1] <= 40


def test_fraud_reports_fit_and_leakage_refits(tmp_path: Path) -> None:
    rec = Recorder()
    training.train_fraud(FT_PAYMENTS, tmp_path / "fraud-0002", version="fraud-0002", params=FAST, progress=rec)
    phases = {p for p, _, _ in rec.calls}
    assert "fit" in phases
    assert all(p == "fit" or p.startswith("without:") for p in phases)


def test_oof_reports_folds(tmp_path: Path) -> None:
    rec = Recorder()
    training.mule_oof_scores(FT_ACCOUNTS, tmp_path, params=FAST, progress=rec)
    assert all(p.startswith("oof ") for p, _, _ in rec.calls)


def test_broken_callback_does_not_stop_training(tmp_path: Path) -> None:
    def boom(phase: str, iteration: int, iterations: int) -> None:
        raise RuntimeError("callback broken")

    m = training.train_mule(FT_ACCOUNTS, tmp_path / "mule-0002", version="mule-0002", params=FAST, progress=boom)
    assert m.version == "mule-0002"
