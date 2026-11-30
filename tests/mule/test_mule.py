"""Account scoring and alerts on the ft_0002 / ft_0003 samples and account_policy from dc-0001.

Model 3 is a local fake implementing the ModelRunner protocol (ti.models is not imported).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ti import mule as M
from ti.contracts import (
    FEATURE_SET_VERSION,
    AccountAction as AA,
    AccountPolicy,
    ContractMismatch,
    FeatureVector,
    LabelRow,
    LabelSource,
    ModelName,
    ModelRunner,
    ModelTask,
    MuleAlert,
    MuleAlertStatus,
    Prediction,
    Reason,
    ReasonCode,
    SubjectType,
    read_decision_config,
    read_feature_table,
    read_feature_table_manifest,
    write_feature_table,
)

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "data"
NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)


class FakeMuleRunner:
    """Score = the one given for the account (0.1 by default). The account is taken from the hidden feature by index."""

    name = ModelName.MULE
    version = "mule-0001"
    task = ModelTask.BINARY
    classes = ["0", "1"]

    def __init__(self, features: list[str], by_account: dict[str, float] | None = None,
                 accounts: pd.Series | None = None, feature_set_version: str = FEATURE_SET_VERSION) -> None:
        self.features = list(features)
        self.feature_set_version = feature_set_version
        self.by_account = by_account or {}
        self.accounts = accounts
        self.predict_calls: list[FeatureVector] = []

    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        assert list(df.columns) == self.features
        ids = self.accounts.loc[df.index] if self.accounts is not None else pd.Series([""] * len(df), index=df.index)
        return pd.DataFrame({"probability": [self.by_account.get(a, 0.1) for a in ids]}, index=df.index)

    def predict(self, x: FeatureVector) -> Prediction:
        self.predict_calls.append(x)
        return Prediction(
            model_name=ModelName.MULE, model_version=self.version, probability=0.9,
            reasons=[Reason(code=ReasonCode.PASSTHROUGH_FLOW, weight=0.4, text="t"),
                     Reason(code=ReasonCode.NEW_ACCOUNT, weight=0.2, text="t")],
        )


@pytest.fixture()
def policy() -> AccountPolicy:
    return read_decision_config(FIX / "config" / "decision" / "dc-0001.json").account_policy


def runner_for(table: Path, scores: dict[str, float] | None = None, **kw) -> FakeMuleRunner:
    m, df = read_feature_table(table)
    return FakeMuleRunner(m.feature_columns, scores, df["account_id"], **kw)


def test_runner_is_protocol() -> None:
    assert isinstance(runner_for(FIX / "features" / "ft_0002"), ModelRunner)


# ---------------------------------------------------------------------------
# score_accounts / latest_scores
# ---------------------------------------------------------------------------


def test_score_accounts(tmp_path: Path) -> None:
    src = FIX / "features" / "ft_0002"
    runner = runner_for(src, {"acc_r01": 0.66})
    m = M.score_accounts(src, runner, tmp_path)
    assert m.feature_table_id == "ft_0001"  # first id in an empty out_root
    assert m.extra_columns == ["reported_fraud_count", "mule_score"] and m.derived_from == "ft_0002" and m.mule_scores_from == "mule-0001"
    ref = read_feature_table_manifest(FIX / "features" / "ft_0003")
    assert m.columns == ref.columns  # same shape as the reference scored table
    m2, df = read_feature_table(tmp_path / m.feature_table_id, expected_feature_set_version=FEATURE_SET_VERSION)
    assert m2.rows == len(df) == 52
    assert set(df.loc[df["account_id"] == "acc_r01", "mule_score"]) == {0.66}
    # an account with an active MULE label gets 1.0
    mule_rows = df[df["label"] == "MULE"]
    assert len(mule_rows) > 0 and (mule_rows["mule_score"] == 1.0).all()
    other = df[(df["label"] != "MULE") & (df["account_id"] != "acc_r01")]
    assert (other["mule_score"] == 0.1).all()


def test_score_already_scored_table(tmp_path: Path) -> None:
    src = FIX / "features" / "ft_0003"
    m = M.score_accounts(src, runner_for(src), tmp_path)
    assert m.extra_columns == ["reported_fraud_count", "mule_score"] and m.derived_from == "ft_0003"
    assert M.score_accounts(src, runner_for(src), tmp_path).feature_table_id == "ft_0002"


def test_score_accounts_version_mismatch(tmp_path: Path) -> None:
    src = FIX / "features" / "ft_0002"
    with pytest.raises(ContractMismatch):
        M.score_accounts(src, runner_for(src, feature_set_version="fs-9.9"), tmp_path)
    with pytest.raises(ContractMismatch):
        M.score_accounts(FIX / "features" / "ft_0004", runner_for(src), tmp_path)  # payment table


def test_latest_scores() -> None:
    scores = M.latest_scores(FIX / "features" / "ft_0003")
    _, df = read_feature_table(FIX / "features" / "ft_0003")
    assert set(scores) == set(df["account_id"])
    last = df.sort_values("as_of").groupby("account_id").tail(1).set_index("account_id")["mule_score"]
    assert scores == pytest.approx(last.to_dict())
    assert scores["acc_r14"] == 0.95 and scores["acc_student_mule"] == 0.0641
    with pytest.raises(ContractMismatch):
        M.latest_scores(FIX / "features" / "ft_0002")  # no mule_score


@pytest.mark.parametrize(
    "score,action",
    [(1.0, AA.FREEZE_AND_REPORT), (0.9, AA.FREEZE_AND_REPORT), (0.89, AA.RESTRICT_OUTBOUND),
     (0.75, AA.RESTRICT_OUTBOUND), (0.6, AA.HOLD_INBOUND), (0.5, AA.HOLD_INBOUND), (0.3, AA.MONITOR),
     (0.29, None), (0.0, None), (float("nan"), None)],
)
def test_recommend_action(policy: AccountPolicy, score: float, action: AA | None) -> None:
    assert M.recommend_action(score, policy) == action


# ---------------------------------------------------------------------------
# Alerts
# ---------------------------------------------------------------------------

SCORES = {"acc_r01": 0.95, "acc_r02": 0.8, "acc_r03": 0.55, "acc_r04": 0.35, "acc_r05": 0.2}


@pytest.fixture()
def scored(tmp_path: Path) -> Path:
    """Scored table: ft_0002 without MULE labels, scores from SCORES."""
    src = FIX / "features" / "ft_0002"
    m, df = read_feature_table(src)
    df["label"] = None
    # the sample's features are random; the "new complaint / shared device" features are fixed
    df["reported_fraud_count"] = 0.0
    df["shared_device_clients"] = 0.0
    clean = tmp_path / "src"
    m = m.model_copy(update={"feature_table_id": "ft_0050"})
    write_feature_table(clean / "ft_0050", df[m.columns], m)
    out = M.score_accounts(clean / "ft_0050", runner_for(clean / "ft_0050", SCORES), tmp_path / "scored")
    return tmp_path / "scored" / out.feature_table_id


def alerts(scored: Path, policy: AccountPolicy, **kw) -> list[MuleAlert]:
    return M.build_alerts(scored, policy, model=runner_for(scored), now=kw.pop("now", NOW), **kw)


def test_build_alerts_ladder(scored: Path, policy: AccountPolicy) -> None:
    runner = runner_for(scored)
    out = M.build_alerts(scored, policy, model=runner, now=NOW)
    assert [(a.account_id, a.recommended_action) for a in out] == [
        ("acc_r01", AA.FREEZE_AND_REPORT), ("acc_r02", AA.RESTRICT_OUTBOUND), ("acc_r03", AA.HOLD_INBOUND),
    ]  # MONITOR (acc_r04): no alert; by descending mule_score
    a = out[0]
    assert a.status == MuleAlertStatus.OPEN and a.mule_score == 0.95 and a.model_version == "mule-0001"
    assert [r.code for r in a.reasons] == [ReasonCode.PASSTHROUGH_FLOW, ReasonCode.NEW_ACCOUNT]
    assert a.created_at == NOW and a.alert_id.startswith("ma_") and len({x.alert_id for x in out}) == 3
    assert len(runner.predict_calls) == 3 and set(runner.predict_calls[0]) == set(runner.features)
    x = runner.predict_calls[0]
    assert x["customer_type"] is None or isinstance(x["customer_type"], str)
    assert isinstance(x["account_age_days"], float)


def test_no_duplicate_open_alerts_and_daily_limit(scored: Path, policy: AccountPolicy) -> None:
    first = alerts(scored, policy)
    assert alerts(scored, policy, existing=first) == []
    limited = policy.model_copy(update={"alerts_per_day": 2})
    out = alerts(scored, limited)
    assert [a.account_id for a in out] == ["acc_r01", "acc_r02"]  # the highest scores
    # the daily limit counts alerts already created today
    assert [a.account_id for a in alerts(scored, limited, existing=out[:1])] == ["acc_r02"]
    # the next day the limit is available again; acc_r02 is already open
    tomorrow = alerts(scored, limited, existing=out, now=NOW + timedelta(days=1))
    assert [a.account_id for a in tomorrow] == ["acc_r03"]


def test_dismissed_alert_suppresses_for_30_days(scored: Path, policy: AccountPolicy) -> None:
    first = alerts(scored, policy)
    dismissed = [a.model_copy(update={"status": MuleAlertStatus.DISMISSED}) if a.account_id == "acc_r01" else a
                 for a in first]
    soon = alerts(scored, policy, existing=dismissed, now=NOW + timedelta(days=29))
    assert "acc_r01" not in {a.account_id for a in soon}
    later = alerts(scored, policy, existing=dismissed, now=NOW + timedelta(days=31))
    assert "acc_r01" in {a.account_id for a in later}


def test_not_mule_label_suppresses_and_mule_label_skips(scored: Path, policy: AccountPolicy) -> None:
    labels = [
        LabelRow(subject_type=SubjectType.ACCOUNT, subject_id="acc_r02", label="NOT_MULE",
                 event_time=NOW - timedelta(days=5), known_at=NOW - timedelta(days=3), source=LabelSource.ANALYST),
        LabelRow(subject_type=SubjectType.ACCOUNT, subject_id="acc_r01", label="MULE",
                 event_time=NOW - timedelta(days=5), known_at=NOW - timedelta(days=1), source=LabelSource.AML),
        # a label from the future does not apply
        LabelRow(subject_type=SubjectType.ACCOUNT, subject_id="acc_r03", label="NOT_MULE",
                 event_time=NOW, known_at=NOW + timedelta(days=1), source=LabelSource.ANALYST),
    ]
    assert [a.account_id for a in alerts(scored, policy, labels=labels)] == ["acc_r03"]


def test_new_complaint_lifts_suppression(tmp_path: Path, scored: Path, policy: AccountPolicy) -> None:
    m, df = read_feature_table(scored)
    last_as_of = pd.to_datetime(df["as_of"], utc=True).max()
    dismissed_at = last_as_of - timedelta(hours=1)
    # after the dismissal on acc_r01 a new complaint came in: reported_fraud_count grew in the latest snapshot
    df.loc[(df["account_id"] == "acc_r01") & (pd.to_datetime(df["as_of"], utc=True) == last_as_of),
           "reported_fraud_count"] = 1.0
    m = m.model_copy(update={"feature_table_id": "ft_0099"})
    write_feature_table(tmp_path / "ft_0099", df[m.columns], m)
    label = LabelRow(subject_type=SubjectType.ACCOUNT, subject_id="acc_r01", label="NOT_MULE",
                     event_time=dismissed_at, known_at=dismissed_at, source=LabelSource.ANALYST)
    label2 = label.model_copy(update={"subject_id": "acc_r02"})
    out = alerts(tmp_path / "ft_0099", policy, labels=[label, label2])
    ids = {a.account_id for a in out}
    assert "acc_r01" in ids and "acc_r02" not in ids


def test_alerts_file_roundtrip(tmp_path: Path, scored: Path, policy: AccountPolicy) -> None:
    path = tmp_path / "mule" / "alerts.jsonl"
    assert M.read_alerts(path) == []
    out = alerts(scored, policy)
    assert M.append_alerts(path, out) == 3
    assert M.append_alerts(path, out[:1]) == 1
    back = M.read_alerts(path)
    assert back[:3] == out and len(back) == 4
