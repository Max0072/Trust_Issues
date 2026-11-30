# datalab — test data for Trust Issues

A separate uv project for producing and checking data for the service: a synthetic data generator,
the calibration facts behind it, an adapter for a public dataset and an evaluation bench. Every
output that goes to the service is a directory in the upload format (`<entity>.parquet` plus
`control_cases.json`) that `ti bootstrap` or `ti datasets commit` accepts.

## Generate → bootstrap → evaluate

Verified on a laptop; outputs go to temporary directories.

```sh
cd datalab && uv sync

# 1. Generate a synthetic bank: 1,500 customers in about 3 s (500 for a held-out set: about 2 s)
uv run python -m datalab.synth --out /tmp/ti-world --customers 1500 --seed 7
uv run python -m datalab.synth --out /tmp/ti-world-test --customers 500 --seed 8

# 2. Load it into the service, train, approve, promote (from the repository root): about 47 s
cd .. && export TI_DATA_DIR=$(mktemp -d) TI_IBAN_HASH_KEY=change-me-local-key
uv run ti bootstrap /tmp/ti-world

# 3. Evaluate: train on one set, replay the last two weeks of another through the decision API
cd datalab && uv run python -m datalab.evalrun --train /tmp/ti-world \
    --test heldout=/tmp/ti-world-test --out /tmp/ti-eval --work /tmp/ti-eval-work \
    --eval-from 2026-11-13T00:00:00+00:00
```

Step 3 is self-contained: it bootstraps its own service in `--work` (default: a new temporary
directory `$TMPDIR/ti-evalrun-<out>-*`, printed at start and recorded as `work_dir` in the report), copies only the release into a fresh data directory per test
set, replays every payment of the test set in time order and writes `report.json` and `report.md`
to `--out`. If approval fails on the training set, the bench approves with `--force` and marks the
report as a forced release. The run above took 106 s: 1,798 payments replayed, 0 errors, decision
latency p50 14 ms / p99 23 ms.

Replaying a whole test set takes a few minutes: on the 500-customer set (26,206 payments) the
service holds about 40 requests per second from start to end (it used to fall from about 13 to
about 2 after 10,000 requests, when every request re-read the whole decision log). One practical
limit remains: honest labels are
assigned only after a maturity period, so a window at the very end of the data contains only fraud
labels: in the run above the fraud-model metrics are empty, while the decision-layer, scam-type and
mule sections are filled.

`datalab.synth` options: `--customers N` (default 2000), `--seed S`, `--profile` (`base`,
`shift_schemes` — scheme mix and fraudster behaviour shifted, `shift_demography` — older and more
foreign customers), `--params <json>` to override single parameters. The generator also writes
`generator_report.json`: row counts, how the world compares with the calibration facts, and which
numbers are deliberately inflated (the fraud rate is about 250 times the EEA rate, so that the
models get enough positive examples).

## Packages

| Package | Input | Output |
| --- | --- | --- |
| `synth` | parameters (`synth/params.py`, each number tagged with its source) | upload directory: customers, accounts, devices, sessions, payees, payments, transactions, labels, control cases |
| `evalrun` | a training upload directory and one or more test directories | `report.json`, `report.md`: fraud, scam-type and mule model metrics, decision-layer outcomes, latency |
| `amlworld` | IBM "Transactions for Anti Money Laundering" CSVs (CDLA-Sharing-1.0, downloaded separately) | upload directory for the mule model, plus `adapter_report.json` listing what the source lacks |
| `mule_baseline` | an upload directory | a stand-alone mule model and its metrics: a check that the data carries signal, not a service model package |

The world `synth` builds: retail and SME customers by persona (pensioners, employees,
self-employed, students, business owners), honest activity (salaries, card spending, bills, rent,
transfers to friends), six scam schemes (safe account, investment, romance, invoice, purchase,
other) whose signals also appear separately in honest behaviour, and mule accounts that receive
victims' money and move it on. Fraud labels arrive after a complaint delay (its distribution is an
assumption) and some fraud is never reported. Some payments go to a payee with no record in
`payees` (IBAN typed or pasted, payee not saved; then every payment to that payee goes without a
record). The shares are assumptions, not backed by data: 30% of honest new payees
(`Honest.no_payee_record_new`), 15% of established honest payees
(`Honest.no_payee_record_established`) and 30% of scam payees (`Fraud.no_payee_record_share`, equal
to the honest new-payee share so that a missing record alone does not mark fraud).
Three fixed personas (`ti.contracts.DEMO_PERSONAS`) are always present because the control cases
used for model approval refer to them.

## Calibration

`calibration/findings.json` holds one fact per record, each with its source, date and reliability;
`calibration/SOURCES.md` summarises them. Main sources: Eurostat (age, citizenship,
employment, internet banking use), CYSTAT earnings, Central Bank of Cyprus payment and fraud
statistics, the EBA/ECB fraud reports, UK Finance and PSR APP-fraud data, FCA, Cifas and RUSI on
mule accounts. Gaps (for example, complaint delays or the share of payments sent despite a
name-check warning) are listed there too; the generator marks the numbers that are assumptions.

## Rules

1. Only `ti.contracts` is imported from the service (checked by `tests/test_isolation.py`).
2. Each step is its own package under `src/datalab/`; packages do not import each other and
   exchange files only.
3. Anything a step hands to the service is a directory in the upload format.
4. Downloaded and generated data lives in `datalab/data/` and is not committed.

Tests: `uv run pytest -q -p no:warnings`.
