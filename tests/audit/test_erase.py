"""ti.audit: pseudonymisation (tables, JSON, strings) and erase order: plan, audit before changes, idempotency."""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pytest

from ti import audit

KEY = b"test-key"


def scrubber(**cats: list[str]) -> audit.Scrubber:
    ids = audit.SubjectIds(customer_id="cust_1")
    for cat, values in cats.items():
        ids.add(cat, values)
    return audit.Scrubber(ids, audit.Pseudonymizer(KEY))


def test_pseudonym_is_stable_and_irreversible() -> None:
    p = audit.Pseudonymizer(KEY)
    assert p("cust_1") == p("cust_1") != p("cust_2")
    assert p("cust_1").startswith(audit.PSEUDONYM_PREFIX) and "cust_1" not in p("cust_1")
    assert audit.Pseudonymizer(b"other")("cust_1") != p("cust_1")
    assert "test-key" not in repr(p)


def test_table_drops_owned_rows_and_replaces_mentions() -> None:
    sc = scrubber(accounts=["acc_1"], devices=["dev_1"])
    t = pa.table({
        "customer_id": ["cust_1", "cust_2", "cust_3", None],
        "account_id": ["acc_9", "acc_10", "acc_1", "acc_2"],
        "payee_account_id": ["x", "acc_1", "acc_10", None],
        "device_id": pa.array(["dev_1", "dev_1", "dev_2", None]).dictionary_encode(),
        "note": ["", "payment to acc_1.", None, "acc_1x"],
        "n": [1, 2, 3, 4],
    }).replace_schema_metadata({"k": "v"})
    out, deleted, replaced = sc.table(t)
    assert deleted == 2  # cust_1 and the account row acc_1
    rows = out.to_pylist()
    assert [r["n"] for r in rows] == [2, 4]
    p = audit.Pseudonymizer(KEY)
    assert rows[0]["payee_account_id"] == p("acc_1") and rows[0]["device_id"] == p("dev_1")
    assert rows[0]["note"] == f"payment to {p('acc_1')}." and rows[1]["note"] == "acc_1x"  # whole word only
    assert rows[0]["account_id"] == "acc_10"
    assert replaced == 3 and out.schema == t.schema and out.schema.metadata == {b"k": b"v"}


def test_table_without_drop_only_replaces() -> None:
    sc = scrubber()
    t = pa.table({"customer_id": ["cust_1", "cust_2"]})
    out, deleted, replaced = sc.table(t, drop_owned=False)
    assert deleted == 0 and replaced == 1 and out.num_rows == 2 and "cust_1" not in str(out.to_pylist())


def test_json_drops_owned_elements() -> None:
    sc = scrubber(payments=["pay_1"])
    doc = {"as_of": "x", "cases": [
        {"case_id": "a", "request": {"payment_id": "pay_1", "customer_id": "cust_1"}},
        {"case_id": "b", "request": {"payment_id": "pay_2", "customer_id": "cust_2"}, "note": "see pay_1"},
    ]}
    out, deleted, replaced = sc.json(doc, drop_owned=True)
    assert deleted == 1 and [c["case_id"] for c in out["cases"]] == ["b"]
    assert "pay_1" not in str(out) and replaced == 1
    same, d2, r2 = sc.json(doc)
    assert d2 == 0 and len(same["cases"]) == 2 and "cust_1" not in str(same)
    assert sc.belongs({"x": [{"subject_id": "pay_1"}]}) and not sc.belongs({"note": "pay_1"})


def test_subject_ids_counts_without_values() -> None:
    ids = audit.SubjectIds(customer_id="cust_1")
    assert ids.add("accounts", ["a", "a", None, ""]) == 1
    assert ids.counts() == {"customers": 1, "accounts": 1}
    assert ids.owned == {"cust_1", "a"}
    with pytest.raises(ValueError):
        ids.add("names", ["x"])


# --- erase order -------------------------------------------------------------------------


class Owner:
    """The data owner in memory: customer rows and account references."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = [
            {"customer_id": "cust_1", "account_id": "acc_1"},
            {"customer_id": "cust_2", "account_id": "acc_2", "note": "transfer to acc_1"},
        ]

    def eraser(self) -> audit.Eraser:
        def discover(ids: audit.SubjectIds) -> dict[str, set[str]]:
            return {"accounts": {r["account_id"] for r in self.rows if r["customer_id"] == ids.customer_id}}

        def erase(ctx: audit.ErasureContext) -> audit.OwnerResult:
            res = audit.OwnerResult(owner="mem")
            new = []
            for r in self.rows:
                if ctx.scrub.belongs(r):
                    res.rows_deleted += 1
                    continue
                r2, _, n = ctx.scrub.json(r)
                res.values_pseudonymized += n
                new.append(r2)
            if res.changed:
                res.files = 1
                res.affected["datasets"] = ["ds_0001"]
            if not ctx.dry_run:
                self.rows = new
            return res

        return audit.Eraser(owner="mem", erase=erase, discover=discover)


def test_dry_run_changes_nothing_and_shows_plan() -> None:
    o = Owner()
    before = [dict(r) for r in o.rows]
    recorded: list[Any] = []
    rep = audit.erase_subject("cust_1", [o.eraser()], pseudonymize=audit.Pseudonymizer(KEY), dry_run=True,
                              record=recorded.append)
    assert rep.dry_run and rep.erasure_id is None and rep.changed and not recorded
    assert o.rows == before
    assert rep.identifiers == {"customers": 1, "accounts": 1}
    assert rep.owners[0].rows_deleted == 1 and rep.owners[0].values_pseudonymized == 1
    assert rep.affected == {"datasets": ["ds_0001"]}


def test_audit_written_before_changes_and_failure_aborts() -> None:
    o = Owner()
    seen: list[list[dict[str, Any]]] = []

    def record(plan: audit.ErasureReport) -> None:
        seen.append([dict(r) for r in o.rows])  # at write time the data is not yet changed
        assert plan.erasure_id and not plan.dry_run and "cust_1" not in str(plan.summary())

    rep = audit.erase_subject("cust_1", [o.eraser()], pseudonymize=audit.Pseudonymizer(KEY), record=record)
    assert len(seen) == 1 and len(seen[0]) == 2
    assert rep.changed and rep.erasure_id and len(o.rows) == 1 and "acc_1" not in str(o.rows)

    o2 = Owner()

    def failing(_: audit.ErasureReport) -> None:
        raise audit.AuditUnavailable("no audit")

    with pytest.raises(audit.AuditUnavailable):
        audit.erase_subject("cust_1", [o2.eraser()], pseudonymize=audit.Pseudonymizer(KEY), record=failing)
    assert len(o2.rows) == 2


def test_repeat_is_idempotent() -> None:
    o = Owner()
    history: dict[str, list[str]] = {}
    recorded: list[audit.ErasureReport] = []
    p = audit.Pseudonymizer(KEY)

    def run() -> audit.ErasureReport:
        rep = audit.erase_subject("cust_1", [o.eraser()], pseudonymize=p, record=recorded.append,
                                  previous=lambda s: history.get(s, []))
        if not rep.already_erased:
            history.setdefault(rep.subject, []).append(rep.erasure_id or "")
        return rep

    first = run()
    rows_after = [dict(r) for r in o.rows]
    again = run()
    assert again.already_erased and not again.changed and again.erasure_id == first.erasure_id
    assert o.rows == rows_after and len(recorded) == 1
    assert first.subject == again.subject == p("cust_1")
