"""The AMLworld adapter on a mini sample in the source CSV format."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from datalab.amlworld import convert, make_iban
from ti.contracts.entities import ENTITY_NAMES, iban_bank_code, read_entity

HEADER = "Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering\n"
ROWS = [
    # bank 10 is ours (the most accounts), 20 and 30 are external
    "2022/09/01 00:10,010,A1,010,A1,100.00,Euro,100.00,Euro,Reinvestment,0",  # to itself: dropped
    "2022/09/01 08:00,020,V1,010,M1,5000.00,Euro,5000.00,Euro,ACH,1",  # victim → mule
    "2022/09/01 09:00,020,V2,010,M1,3000.00,US Dollar,3000.00,US Dollar,Wire,1",
    "2022/09/01 10:00,010,M1,030,X1,7500.00,Euro,7500.00,Euro,ACH,1",  # mule cashes out
    "2022/09/02 12:00,010,A1,010,A2,250.00,Euro,250.00,Euro,ACH,0",  # between own accounts
    "2022/09/02 13:00,010,A2,020,V1,40.00,Euro,40.00,Euro,Cash,0",
    "2022/09/03 09:30,010,A3,030,X1,10.00,UK Pound,10.00,UK Pound,Credit Card,0",
]
ACCOUNTS = (
    "Bank Name,Bank ID,Account Number,Entity ID,Entity Name\n"
    "Bank Ten,10,A1,E1,Sole Proprietorship #1\n"
    "Bank Ten,10,A2,E1,Sole Proprietorship #1\n"
    "Bank Ten,10,M1,E2,Individual #2\n"
    "Bank Ten,10,A3,E3,Corporation #3\n"
)


@pytest.fixture()
def converted(tmp_path: Path) -> tuple[Path, dict]:
    trans = tmp_path / "trans.csv"
    trans.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")
    accounts = tmp_path / "accounts.csv"
    accounts.write_text(ACCOUNTS, encoding="utf-8")
    out = tmp_path / "upload"
    return out, convert(trans, out, accounts_csv=accounts, home_banks="top:1")


def test_all_entities_conform_to_upload_contract(converted: tuple[Path, dict]) -> None:
    out, report = converted
    for entity in ENTITY_NAMES:
        if entity == "decisions":
            continue
        assert read_entity(out / f"{entity}.parquet", entity, stored=False).num_rows == report["rows"][entity]
    assert json.loads((out / "adapter_report.json").read_text())["home_bank_ids"] == ["10"]


def test_transactions_and_balances(converted: tuple[Path, dict]) -> None:
    out, report = converted
    tx = read_entity(out / "transactions.parquet", "transactions", stored=False).to_pandas()
    assert report["source_rows"]["self_transfers_dropped"] == 1
    assert len(tx) == 7  # 6 postings; the one between own accounts gives two rows
    assert (tx["balance_after"] >= 0).all()
    assert (tx["known_at"] >= tx["event_time"]).all()

    m1 = tx[tx["account_id"] == "acc_10_M1"].sort_values("booking_datetime")
    assert m1["direction"].tolist() == ["CREDIT", "CREDIT", "DEBIT"]
    assert m1["balance_after"].tolist() == [5000.0, 8000.0, 500.0]
    assert m1["payment_type"].tolist() == ["SEPA_CT", "SWIFT", "SEPA_CT"]

    internal = tx[tx["transaction_id"].isin(["tx_5_d", "tx_5_c"])]
    assert set(internal["payment_type"]) == {"INTERNAL"}
    cash = tx[tx["transaction_id"] == "tx_6_d"].iloc[0]
    assert cash["category"] == "CASH_WITHDRAWAL"
    assert tx[tx["transaction_id"] == "tx_7_d"].iloc[0]["amount_eur"] == pytest.approx(11.5)


def test_accounts_customers_labels(converted: tuple[Path, dict]) -> None:
    out, report = converted
    accounts = read_entity(out / "accounts.parquet", "accounts", stored=False).to_pandas()
    customers = read_entity(out / "customers.parquet", "customers", stored=False).to_pandas()
    labels = read_entity(out / "labels.parquet", "labels", stored=False).to_pandas()

    assert sorted(accounts["account_id"]) == ["acc_10_A1", "acc_10_A2", "acc_10_A3", "acc_10_M1"]
    assert all(iban_bank_code(i) == "CY:002" for i in accounts["iban"])
    assert set(accounts["customer_id"]) == set(customers["customer_id"]) == {"cust_E1", "cust_E2", "cust_E3"}
    assert customers.set_index("customer_id")["customer_type"].to_dict() == {
        "cust_E1": "SME", "cust_E2": "RETAIL", "cust_E3": "CORPORATE",
    }

    by = labels.set_index("subject_id")
    assert by["label"].to_dict() == {
        "acc_10_A1": "NOT_MULE", "acc_10_A2": "NOT_MULE", "acc_10_A3": "NOT_MULE", "acc_10_M1": "MULE",
    }
    assert report["labels"] == {"MULE": 1, "NOT_MULE": 3, "accounts_in_laundering_any_side": 1, "unlabelled": 0}
    # the label becomes known only label_delay_days after the scheme's last posting
    assert (by.loc["acc_10_M1", "known_at"] - by.loc["acc_10_M1", "event_time"]).days == 14
    assert (labels["known_at"] > accounts["known_at"].max()).all()


def test_iban_is_valid_and_deterministic() -> None:
    for bank, acct, home in [("10", "A1", True), ("20", "V1", False), ("3208", "8000EBD30", False)]:
        iban = make_iban(bank, acct, home)
        assert iban == make_iban(bank, acct, home)
        rearranged = iban[4:] + iban[:4]
        assert int("".join(str(int(ch, 36)) for ch in rearranged)) % 97 == 1
    assert not make_iban("20", "V1", False).startswith("CY") or iban_bank_code(make_iban("20", "V1", False)) != "CY:002"
