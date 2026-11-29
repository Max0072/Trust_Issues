"""One-off: rename the demo persona Maria Georgiou (demo_maria) to Despina Georgiou (demo_despina).

Rewrites every file in ``src/demo_bank/bankdata`` in place:
  * identifiers of this customer that contain ``maria`` (customer, accounts, device, payees, …) → ``despina``;
  * the name "Maria Georgiou" → "Despina Georgiou" only where it is her: her customer row, her own payees,
    and payees/creditors/counterparties whose IBAN is one of her accounts. Other people named Maria stay;
  * control_cases.json: the same identifiers, case/payment ids with ``maria``, «Мария» in descriptions.
Column types, row/column order and parquet compression are kept; row counts do not change.

Run once:  .venv/bin/python apps/demo-bank/scripts/rename_persona.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[1] / "src" / "demo_bank" / "bankdata"
OLD_CUST, NEW_CUST = "demo_maria", "demo_despina"
OLD_NAME, NEW_NAME = "Maria Georgiou", "Despina Georgiou"
# (table, name column, IBAN column) — where a name stands next to the IBAN it belongs to
NAME_BY_IBAN = {"payees": ("name", "iban"), "payments": ("creditor_name", "creditor_iban"),
                "transactions": ("counterparty_name", "counterparty_iban")}


def is_id(col: str) -> bool:
    return col.endswith("_id")


def new_id(v: str | None) -> str | None:
    return v.replace("maria", "despina") if isinstance(v, str) and "maria" in v else v


def load() -> dict[str, tuple[pa.Table, str]]:
    out = {}
    for f in sorted(DATA.glob("*.parquet")):
        md = pq.ParquetFile(f).metadata
        codecs = {md.row_group(r).column(i).compression for r in range(md.num_row_groups) for i in range(md.num_columns)}
        assert len(codecs) <= 1 and md.num_row_groups <= 1, (f.name, codecs, md.num_row_groups)
        out[f.stem] = (pq.read_table(f), (codecs.pop() if codecs else "SNAPPY").lower())
    return out


def her_ids(tables: dict[str, tuple[pa.Table, str]]) -> set[str]:
    """Every identifier on a row that belongs to demo_maria (by customer_id)."""
    ids = {OLD_CUST}
    for t, _ in tables.values():
        if "customer_id" not in t.column_names:
            continue
        rows = [r for r in t.to_pylist() if r["customer_id"] == OLD_CUST]
        ids |= {r[c] for r in rows for c in t.column_names if is_id(c) and isinstance(r[c], str)}
    return ids


def main() -> int:
    tables = load()
    mine = her_ids(tables)
    acc = tables["accounts"][0].to_pylist()
    her_ibans = {r["iban"] for r in acc if r["customer_id"] == OLD_CUST}
    if not her_ibans:
        print("demo_maria not found — already renamed?")
        return 0
    stray = set()
    report = {}
    for stem, (t, codec) in tables.items():
        rows = t.to_pylist()
        cols = {c: t[c].to_pylist() for c in t.column_names}
        changed = 0
        for c, vals in cols.items():
            if not pa.types.is_string(t.schema.field(c).type) and not pa.types.is_large_string(t.schema.field(c).type):
                continue
            if is_id(c):
                for i, v in enumerate(vals):
                    if isinstance(v, str) and "maria" in v:
                        if v not in mine:
                            stray.add((stem, c, v))
                        vals[i] = new_id(v)
                        changed += 1
        if stem == "customers":
            for i, r in enumerate(rows):
                if r["customer_id"] == OLD_CUST and r["display_name"] == OLD_NAME:
                    cols["display_name"][i] = NEW_NAME
                    changed += 1
        if stem in NAME_BY_IBAN:
            nc, ic = NAME_BY_IBAN[stem]
            for i, r in enumerate(rows):
                own = stem == "payees" and r["customer_id"] == OLD_CUST and r["is_own_account"]
                if r[nc] == OLD_NAME and (r[ic] in her_ibans or own):
                    cols[nc][i] = NEW_NAME
                    changed += 1
        report[stem] = changed
        if changed:
            arrays = [pa.array(cols[c], type=t.schema.field(c).type) for c in t.column_names]
            new = pa.Table.from_arrays(arrays, schema=t.schema)
            assert new.num_rows == t.num_rows and new.schema.equals(t.schema, check_metadata=True)
            pq.write_table(new, DATA / f"{stem}.parquet", compression=codec)
    if stray:
        print("identifiers with 'maria' that are not hers (renamed anyway, check!):", sorted(stray))

    cc = DATA / "control_cases.json"
    text = cc.read_text(encoding="utf-8")
    new_text = re.sub(r'"([^"]*maria[^"]*)"', lambda m: f'"{m.group(1).replace("maria", "despina")}"', text)
    new_text = new_text.replace("Марии", "Деспины").replace("Марию", "Деспину").replace("Марией", "Деспиной") \
        .replace("Мария", "Деспина")
    report["control_cases.json"] = sum(1 for a, b in zip(text.splitlines(), new_text.splitlines()) if a != b)
    json.loads(new_text)
    cc.write_text(new_text, encoding="utf-8")
    print("changed cells/lines:", report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
