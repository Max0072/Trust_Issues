# Trust Issues

An anti-fraud decision service for bank transfers (authorised push payment fraud and mule accounts)
with an HTTP API: you load payment history, it trains its models, and it returns a decision with
reasons for every payment.

## What you get

- **Five actions with reasons.** `ALLOW`, `WARN` (confirm a warning), `CHALLENGE` (answer questions),
  `COOLING_OFF` (paused for a set time) or `HOLD` (waits for an operator), with reason codes and texts.
- **Three CatBoost models.** *fraud* — probability that the payment is made under a fraudster's
  influence; *scam type* — the likely scheme (safe account, investment, romance, invoice, purchase,
  other); *mule* — probability that an account is a mule. The mule score feeds the fraud model and
  drives account-level recommendations (monitor, hold inbound, restrict outbound, freeze and report).
- **A configurable decision layer.** Thresholds come from friction budgets on honest payments per
  segment; fixed rules on top: own-account transfers pass, small payments get at most a warning
  (with exceptions), a watchlisted payee means `HOLD`.
- **Scam-specific questions.** The scam type picks the question flow; answers can only raise the action.
- **Watchlist.** Payees confirmed as fraud receivers; the next payment to them from any customer is held.
- **Retraining with human approval.** A retraining policy can start training on new labelled
  training data or detected drift. New models stay candidates until checks and control cases pass
  and a person approves; a release (three models and thresholds) is promoted or rolled back whole.
  Operator outcomes become labels and watchlist entries but do not feed training by themselves.
- **A feedback loop that does not poison the model.** One deliberate step (`ti datasets export-serving`
  or `POST /v1/training/harvests`) turns serving history into a training upload with explicit label
  rules: fraud from operator verdicts and complaints, honest only after a maturity period (or an
  operator release that executed and matured), and everything else (immature, stopped, rejected
  without a fraud label, cancelled after a warning) kept out of training. Holdout payments, the
  unbiased sample, are marked and weighted in training. A person reviews and commits it as
  `TRAINING`; the new model still goes through checks, control cases and approval.
- **Settings API with dry run.** Budgets, segments, questions, pause length and mode (`LIVE`/`SHADOW`)
  change via the API; `PATCH /v1/settings/decision-config?dry_run=true` previews the effect.
- **Hash-chained audit log.** Decisions, settings, releases and watchlist changes; `GET /v1/audit/verify`.

## Quick start

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.12. Use a fresh `TI_DATA_DIR` per bootstrap.

### (a) The bundled sample: mechanics only

`tests/fixtures/upload` has a few dozen rows: it shows the mechanics, not model quality.

```sh
uv sync
export TI_DATA_DIR=$(mktemp -d) TI_IBAN_HASH_KEY=ti-fixture-iban-key   # key the sample was hashed with
uv run ti bootstrap tests/fixtures/upload    # about 8 s; exits with code 2, see below
```

Two control cases fail on this sample, so it stops before approval: `Остановлено: approve запрещён:
блокирующие провалы — mule-0001: control_case:maria_safe_account, ...`. In a fresh directory
`--force` approves anyway (recorded in the registry); re-running `ti bootstrap` with `--force` in
the same directory also works: an identical dataset is not committed twice. Interactive API docs
are at http://127.0.0.1:8000/docs (calls from them still need a key; `TI_API_DOCS=0` turns them off).
Without keys (development only):

```sh
export TI_DATA_DIR=$(mktemp -d)
uv run ti bootstrap tests/fixtures/upload --force
TI_ALLOW_NO_AUTH=1 uv run ti serve
```

### (b) Generated data via datalab

`datalab/` generates a synthetic bank in the upload format (all entities plus control cases):

```sh
(cd datalab && uv sync && uv run python -m datalab.synth --out /tmp/ti-world --customers 1500 --seed 7)
export TI_DATA_DIR=$(mktemp -d) TI_IBAN_HASH_KEY=change-me-local-key
uv run ti bootstrap /tmp/ti-world      # passes approval without --force
export TI_READ_KEY=read-key TI_DATA_KEY=data-key TI_ADMIN_KEY=admin-key
uv run ti serve
```

Result: 1,500 customers, 74,958 payments, 270,774 transactions, 627 labels. On a laptop: generation
3 s, bootstrap 47 s (training 33 s), all three control cases passed, service ready in about 5 s.

An ordinary payment from a generated customer to a payee they have paid 22 times:

```sh
curl -s -X POST http://127.0.0.1:8000/v1/serving/decisions -H "X-API-Key: data-key" \
  -H "Content-Type: application/json" -d '{"payment_id": "pay_demo_0001",
  "customer_id": "cust_867390372681", "debtor_account_id": "acc_8ce3e6121534", "amount": 113.03,
  "currency": "EUR", "creditor_iban": "CY37005000000000465819574896", "creditor_name": "Epic",
  "payment_type": "SEPA_CT", "vop_result": "MATCH", "vop_overridden": false, "channel": "MOBILE",
  "device_id": "dev_7d0d1f7fcda7", "requested_at": "2026-11-30T10:02:00Z", "session": {"session_id":
  "ses_0001", "login_at": "2026-11-30T10:00:00Z", "payee_added_in_session": false,
  "iban_pasted": false, "on_active_call": false}}'
```

```json
{"decision": "ALLOW", "risk_score": 0.000108, "scam_type_guess": "PURCHASE",
 "reasons": [{"code": "REPEAT_GROWING_PAYEE", "weight": 0.79}, {"code": "NEW_DEVICE_24H", "weight": 0.01}],
 "mode": "SHADOW", "applied_action": "ALLOW", "latency_ms": 89}
```

Same customer, EUR 9,500 by SEPA Instant to a payee added in this session (IBAN pasted, name check
`NO_MATCH` overridden) during a phone call:

```json
{"decision": "HOLD", "risk_score": 0.535, "scam_type_guess": "SAFE_ACCOUNT",
 "reasons": [{"code": "NEW_PAYEE", "weight": 3.01, "text": "Новый получатель"},
             {"code": "AMOUNT_X_P95", "weight": 1.36, "text": "Сумма в 27 раз больше обычной"},
             {"code": "ON_ACTIVE_CALL", "weight": 0.36, "text": "Перевод во время телефонного звонка"}],
 "action": {"type": "HOLD", "flow_id": "safe_account_scam", "cooling_off_hours": 24},
 "mode": "SHADOW", "applied_action": "ALLOW", "applied_action_note": "Режим SHADOW: решение HOLD только
 записано в журнал, применять — applied_action ALLOW. …", "latency_ms": 11}
```

A new service starts in `SHADOW` mode: `decision` is computed and logged, `applied_action` is
`ALLOW`, and while they differ the response says so in `applied_action_note`; `ti bootstrap` and
`ti serve` print the same warning, `/healthz` (with a key) and `/v1/status` carry it as
`mode_notice` / `service_mode.notice`. `PUT /v1/settings/mode` (admin key) switches to `LIVE`.
`vop_result`, `vop_overridden` and `device_id` may be omitted from the request. Reason texts are in
Russian; a stopped payment always has at least one reason (`UNUSUAL_COMBINATION` when no specific
one applies).
Evaluation on held-out data: [datalab/README.md](datalab/README.md). The core together with the
reference integration (`guard/`) through their APIs: `e2e/run.sh` (about 20 s, [e2e/README.md](e2e/README.md)).

## API overview

Keys go in `X-API-Key`: read (`TI_READ_KEY`), data (`TI_DATA_KEY`), admin (`TI_ADMIN_KEY`).

| Group | Endpoints | Key |
| --- | --- | --- |
| Health | `GET /healthz`, `GET /readyz` | none |
| Datasets | `POST`, `GET /v1/{training,serving}/datasets`; `PUT .../{upload_id}/files/{entity}`; `POST .../{upload_id}/commit`; `GET .../{upload_id}` | data (read for GET) |
| Labels | `POST /v1/serving/labels` | data |
| Bank export source | `POST /v1/serving/sources/bank/datasets`, `GET /v1/serving/sources/bank` | data / read |
| Decisions | `POST /v1/serving/decisions`, `POST /v1/serving/decisions/{decision_id}/answers`, `POST /v1/serving/payments/{payment_id}/outcome`; `GET /v1/serving/decisions[/{decision_id}]` | data / read |
| Watchlist | `POST`, `GET /v1/serving/watchlist`, `DELETE /v1/serving/watchlist/{entry_id}` | data / read / admin |
| Accounts | `GET /v1/serving/mule-alerts`, `GET /v1/serving/accounts/{account_id}/graph` | read |
| Training | `POST`, `GET /v1/training/runs`, `GET /v1/training/runs/{run_id}` | admin / read |
| Models | `GET /v1/training/models`, `GET .../{version}/report`, `POST .../{version}/approve`, `.../promote`, `.../rollback` | read / admin |
| Settings | `GET /v1/settings`, `/v1/settings/help`, `/v1/settings/{section_id}`; `GET`, `PUT /v1/settings/mode`; `GET`, `PUT`, `PATCH /v1/settings/decision-config`, `POST .../simulate`, `GET .../versions`, `POST .../versions/{version}/activate`; `GET`, `PUT /v1/settings/retraining-policy` | read / admin |
| Monitoring | `GET /v1/monitoring`, `GET /v1/monitoring/timeseries`, `POST /v1/monitoring/check`, `GET /v1/status` | read / admin |
| Audit and erasure | `GET /v1/audit`, `GET /v1/audit/verify`, `POST /v1/serving/subjects/{customer_id}/erase` | admin |

The reference integration in `guard/` has its own API for the bank (`/v1/payments*`) and for
operators (`/v1/cases*`, `/v1/operator-log`): see [guard/README.md](guard/README.md).

## Using your own data

An upload is one Parquet or CSV file per entity — `customers`, `accounts`, `devices`, `sessions`,
`payees`, `transactions`, `payments`, `labels` (required), `decisions` (optional) — plus
`control_cases.json`: payments with an expected action that every new release must pass. Schemas:
`contracts/schemas/` (`entities_upload.json`, `control_cases.json`, `payment_request.json`); field
meanings: [docs/spec/data-spec.md](docs/spec/data-spec.md). IBANs are hashed with `TI_IBAN_HASH_KEY`.
A payment does not need a `payees` record: whether the customer knows the payee comes from their
payment history, and `payments.device_id` / `transactions.device_id` feed device age.

Data goes into one of two contours: `training` (model training, thresholds, monitoring) and
`serving` (the customer history the decision engine reads):

1. **Commit**: `ti datasets commit <dir> --purpose training|serving`, or `POST /v1/{contour}/datasets`
   → `PUT` files → `POST .../commit`. Failed checks return a report and store nothing.
2. **Train**: `ti train --dataset <id>` or `POST /v1/training/runs` — mule → fraud → scam type,
   thresholds, control cases.
3. **Approve**: `ti models approve <version>` or `POST /v1/training/models/{version}/approve`;
   refused while checks or control cases fail, unless forced (recorded in the registry).
4. **Promote**: `ti models promote <version>` or `POST .../promote`; reloaded without a restart.

`ti bootstrap <dir>` does all four for one directory, committing it to both contours.

## How a decision is made

```mermaid
flowchart LR
    R[Payment request<br/>+ session] --> F[Features<br/>customer, payee, session, history]
    M[Mule model<br/>payee and sender accounts] --> F
    F --> FR[Fraud model<br/>risk score]
    F --> ST[Scam type model]
    FR --> D[Decision layer<br/>thresholds per segment + rules]
    ST --> D
    W[(Watchlist)] --> D
    D --> A[Action + reasons<br/>+ question flow]
```

Features come from the request and the history as of the payment time. The mule model scores the
payee and sender accounts, the fraud model gives the risk score, the scam type model picks the
question flow; the decision layer applies segment thresholds and fixed rules. Reasons are the top
feature contributions.

## Reference integration: guard

The service is the core `ti` (`src/ti`): it decides. Acting on the decision belongs to whoever
integrates it: the bank's own payment system holds the payment, shows the customer the questions,
runs the operator queue and reports the outcome back.

`guard/` is a working example of that bank-side part, to copy from or replace with your own:

- keeps the state and deadlines of a stopped payment (pause, questions, waiting for an operator);
- passes the customer's answers to the core and applies the result;
- keeps operator cases and an operator log, and sends verdicts back to the core as labels,
  payment outcomes and watchlist entries;
- shows one way to behave when the core is unavailable: pass payments as unscreened and list them
  (`GUARD_FAIL_MODE=open`, default) or refuse them.

It talks to the core only over HTTP and imports nothing from it except the contract types.
`e2e/run.sh` runs the core and the guard together and shows the whole integration.

## Configuration

| Variable | Meaning |
| --- | --- |
| `TI_READ_KEY`, `TI_DATA_KEY`, `TI_ADMIN_KEY` | API keys for read, data and admin routes. Without any of them the service refuses to start unless `TI_ALLOW_NO_AUTH=1` |
| `TI_DATA_DIR` | Data root: datasets, features, model packages, registry, decision log (default `./data`) |
| `TI_IBAN_HASH_KEY` | HMAC key for IBAN pseudonymisation; must stay the same for the life of the data. Empty only with `TI_ALLOW_EMPTY_IBAN_KEY=1` |
| `TI_DATABASE_URL` | Optional PostgreSQL for the registry, decision configs, decision log, training runs, watchlist, service state and audit; datasets and models stay in `TI_DATA_DIR` |
| `TI_MAX_UPLOAD_MB` | Maximum size of one uploaded file (default 200) |
| `TI_BANK_URL`, `TI_BANK_KEY` | Optional: pull the customer history from a bank export endpoint (a manifest plus files in the upload format) when the serving contour is empty |

Variables of the reference integration (`GUARD_CORE_URL`, `GUARD_CORE_KEY`, `GUARD_BANK_KEY`, `GUARD_OPERATOR_KEY`,
`GUARD_FAIL_MODE`, ...) are in [guard/README.md](guard/README.md). Each service has a Dockerfile
(`Dockerfile`, `guard/Dockerfile`; build context is the repository root).

## Results

Measured with the evaluation bench in `datalab/`: train on one synthetic dataset, then replay
held-out datasets the service has not seen through the decision API, one payment at a time.
Numbers below were measured on the first build (feature set before fs-1.3), on the
same-distribution test set.

| Measure (first build) | Result |
| --- | --- |
| Scam money stopped by `COOLING_OFF` or `HOLD` | 88.5% (41 fraud payments, EUR 130,095) |
| Honest payments interrupted (`CHALLENGE` or stronger) | 1.0% of 5,902 |
| Honest payments paused (`COOLING_OFF` or stronger) | 0.3% |
| Decision latency, p50 / p99 | 18 ms / 46 ms (about 6,300 requests, 0 errors) |
| Scam money stopped, schemes not seen in training | 60.7% (59 fraud payments) |

How to read this:

- The data is synthetic, generated by `datalab/` and calibrated on public Cyprus and EU statistics
  (sources in [datalab/calibration/SOURCES.md](datalab/calibration/SOURCES.md)). It is not bank data.
- The test set has 41 fraud payments, so the estimate is wide.
- It was measured on an earlier build of the models than the final one, and those models were
  approved with `--force` for the evaluation.
- The service is weaker on scam schemes it was not trained on: 60.7% of scam money stopped instead
  of 88.5%.

### Payee familiarity (fs-1.3), before and after

Same data in both arms: training on 4,000 customers, two test sets of 1,500 customers each;
"dense" has 10 times the scam rate of "realistic". A is before the change, B is after.

| | Realistic A | Realistic B | Dense A | Dense B |
|---|---|---|---|---|
| Scam money stopped (pause/hold) | 61.8% | 61.8% | 88.9% | 88.0% |
| Honest payments CHALLENGE or stronger | 0.71% | 0.58% | 1.05% | 0.89% |
| Honest payments WARN or stronger | 1.87% | 1.49% | 2.77% | 2.25% |
| Fraud model PR-AUC on replay | 0.757 | 0.790 | 0.759 | 0.795 |
| Honest repeat payments, no payee record: WARN or stronger | 2.27% | 0.34% | 3.60% | 1.31% |
| Honest repeat payments, with payee record: WARN or stronger | 0.44% | 0.38% | 0.58% | 0.48% |

What changed: whether the customer knows the payee now comes from their payment history, not from
whether a payee record exists, so repeat payments to an unsaved IBAN stop looking new. Caveats: the
realistic set has 32 scams and the dense one 212, so the realistic 61.8% rests on 32 scams; the
data is synthetic.

## Repository map

| Folder | Contents |
| --- | --- |
| `src/ti` | Core service: contracts, datasets, features, training, models, decision layer, mule model, watchlist, registry, monitoring, audit, HTTP API and CLI |
| `guard` | Reference integration (the bank-side part): payment state, questions, cooling-off, operator cases |
| `contracts` | JSON schemas of the upload format, artifacts and API |
| `datalab` | Synthetic data generator, calibration sources, dataset adapters, evaluation bench |
| `e2e` | End-to-end script: the core and the reference integration through their APIs |
| `tests` | Core tests and the small sample dataset (`tests/fixtures`) |
| `docs` | Detailed reference, module contracts and specifications |

## Tech stack

- Python 3.12, uv; FastAPI, Uvicorn, Pydantic v2, Typer (CLI); CatBoost, scikit-learn, pandas, NumPy
- DuckDB and Apache Arrow / Parquet for datasets and features; PostgreSQL optional (psycopg); pytest

## Status and limitations

- It started as a three-day solo hackathon project; it is a working prototype, not a production
  system. The hackathon version, with a demo bank and sandbox adapters, is kept under the git tag
  `hackathon-final`.
- The models have been trained on synthetic data only.
- Error messages and reason texts are in Russian. Detailed documentation:
  [docs/REFERENCE.md](docs/REFERENCE.md), [docs/MODULES.md](docs/MODULES.md), [docs/spec/](docs/spec/).

## License

[Creative Commons Attribution-ShareAlike 4.0 International](LICENSE) (CC BY-SA 4.0).
