"""Building requests from the upload form, the ground truth, a report with "no data" sections."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

from ti.contracts import PaymentRequest

from datalab.evalrun import _data as D
from datalab.evalrun._report import render_markdown, summary_rows

FIXTURE = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "upload"


def test_requests_from_fixture_are_valid_and_ordered() -> None:
    reqs, skipped = D.build_requests(FIXTURE)
    pay = pd.read_parquet(FIXTURE / "payments.parquet")
    assert len(reqs) == len(pay) and skipped == {}
    times = [PaymentRequest.model_validate(r).requested_at for r in reqs]
    assert times == sorted(times)
    # the session is filled in from sessions by session_id
    ses = pd.read_parquet(FIXTURE / "sessions.parquet").set_index("session_id")
    r0 = reqs[0]
    assert r0["session"]["session_id"] in ses.index
    assert r0["session"]["payee_added_in_session"] == bool(ses.loc[r0["session"]["session_id"], "payee_added_in_session"])


def test_requests_skip_missing_session_and_window(tmp_path: Path) -> None:
    d = tmp_path / "up"
    shutil.copytree(FIXTURE, d)
    ses = pd.read_parquet(d / "sessions.parquet")
    ses.iloc[1:].to_parquet(d / "sessions.parquet", index=False)
    reqs, skipped = D.build_requests(d)
    assert skipped == {"no_session": 1} and len(reqs) == 36
    pay = pd.read_parquet(d / "payments.parquet")
    cut = pay["requested_at"].sort_values().iloc[20]
    reqs2, sk2 = D.build_requests(d, cut.to_pydatetime())
    assert sk2["before_eval_from"] == 20 and all(r["requested_at"] >= cut.isoformat() for r in reqs2)


def test_no_payments_gives_empty(tmp_path: Path) -> None:
    assert D.build_requests(tmp_path) == ([], {})
    assert D.truth_frame(tmp_path) is None


def test_truth_frame(tmp_path: Path) -> None:
    d = tmp_path / "up"
    shutil.copytree(FIXTURE, d)
    assert D.truth_frame(d) is None  # in the sample, payments are not linked to postings
    pay = pd.read_parquet(d / "payments.parquet")
    tx = pd.read_parquet(d / "transactions.parquet")
    pay.loc[0, "transaction_id"] = tx.loc[0, "transaction_id"]
    pay.loc[1, "transaction_id"] = tx.loc[1, "transaction_id"]
    tx.loc[1, "fraud_label"] = "FRAUD_ROMANCE"
    pay.to_parquet(d / "payments.parquet", index=False)
    tx.to_parquet(d / "transactions.parquet", index=False)
    t = D.truth_frame(d).set_index("payment_id")
    assert t.loc[pay.loc[0, "payment_id"], "truth_cls"] == "honest"
    assert t.loc[pay.loc[1, "payment_id"], "truth_cls"] == "fraud"
    assert t.loc[pay.loc[1, "payment_id"], "truth_scheme"] == "ROMANCE"


def test_customer_attributes_vulnerable() -> None:
    c = D.customer_attributes(FIXTURE).set_index("customer_id")
    raw = pd.read_parquet(FIXTURE / "customers.parquet").set_index("customer_id")
    for cid, row in raw.iterrows():
        assert c.loc[cid, "vulnerable"] == bool(row["age"] >= 70 or row["protection_mode"] == "ENHANCED")


def test_report_renders_no_data_sections() -> None:
    nd = {"status": "no data", "reason": "no payments in the dataset"}
    report = {
        "created_at": "2026-11-28T00:00:00Z",
        "method": "method",
        "train": {"upload_dir": "x", "dataset_id": "ds_0001", "models": {"fraud": "fraud-0001"},
                  "decision_config_version": "dc-0001", "forced": True, "blocking_failures": {"fraud-0001": ["calibration"]},
                  "training_reports": {}, "threshold_fit": None},
        "tests": {"empty": {"upload_dir": "y", "dataset_id": "ds_0001", "entities": {}, "replay": {"requests": 0},
                            "fraud_model": nd, "decision_layer": nd, "scam_type_model": nd,
                            "fraud_model_pit_mule": nd, "mule_model": {"status": "no data", "reason": "no accounts in the dataset"}},
                  "broken": {"upload_dir": "z", "error": "commit failed"}},
    }
    report["summary"] = summary_rows(report)
    md = render_markdown(report)
    assert "**WARNING" in md and "calibration" in md
    assert md.count("no data: no payments in the dataset") >= 3
    assert "no data: no accounts in the dataset" in md and "commit failed" in md
    assert all(r["tests"]["empty"]["value"] is None for r in report["summary"])
