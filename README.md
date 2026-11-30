# Trust Issues

An anti-fraud service for bank transfers that catches payments a customer is tricked into making
(authorised push payment fraud) and the mule accounts that receive the money.

![Trust Issues demo bank: customer screen and operator screen](docs/img/hero.png)

## The problem

Banks are good at stopping payments made with stolen credentials: the device, the location or the
login gives the fraudster away. In authorised push payment fraud there is no fraudster at the
controls. The real customer, on their own phone, sends the money after a convincing call, message or
advert, so to the bank the payment looks legitimate. Catching it means looking at the payment, the
payee and the circumstances together, and talking to the customer before the money leaves.

## What it does

- **One decision per payment.** Every outgoing transfer gets one of five actions, with reasons in
  plain language that are shown to the customer and the operator:
  - `ALLOW` — the payment goes through;
  - `WARN` — goes through after the customer confirms a warning;
  - `CHALLENGE` — the customer answers a few questions first;
  - `COOLING_OFF` — the payment is paused for a set time;
  - `HOLD` — the payment waits for an operator.
- **Three CatBoost models.**
  - *fraud* — how likely it is that this payment is being made under a fraudster's influence;
  - *scam type* — which scheme it most likely is (safe account, investment, romance, invoice,
    purchase, other), which picks the questions to ask;
  - *mule* — how likely it is that an account is a mule; its score feeds the fraud model and drives
    account-level actions (monitor, hold inbound, restrict outbound, freeze and report).
- **A decision layer that is configured, not trained.** Thresholds come from friction budgets on
  honest payments, per customer segment. Fixed rules sit on top: own-account transfers are allowed,
  payments under a materiality limit get at most a warning (with exceptions such as crypto
  providers, foreign payees or a likely mule payee), a payee on the watchlist means `HOLD`.
  The customer's answers can only raise the action, never lower it.
- **Scam-specific questions.** A suspected safe-account scam gets different questions from a
  suspected investment or romance scam. An alarming answer sends the payment to an operator.
- **Operator workplace.** Paused and held payments become cases in a queue. The operator takes a
  case, sees the reasons and the customer's answers, and releases the payment or confirms fraud.
- **Protection for the next customer.** Confirmed fraud rejects the payment, labels it, and puts the
  payee's account on a watchlist. The next payment from any customer to that account is held, even
  when nothing else about it looks unusual.
- **Feedback, retraining and promotion.** Operator verdicts go back to the core as labels and
  watchlist entries. A retraining policy starts training when enough new labelled data has been
  uploaded or when drift is detected. The new models stay a candidate: they pass checks and control
  cases, a person approves them, and the release (three models and their thresholds) is promoted or
  rolled back as a whole.
- **Settings API with dry run.** Budgets, segments, questions, pause length, watchlist and mode
  (`LIVE` or `SHADOW`) are changed through the API. `PATCH /v1/settings/decision-config?dry_run=true`
  shows the effect of a change without applying it.
- **Tamper-evident audit log.** Decisions, setting changes, releases and watchlist changes are
  written to a hash-chained log; `GET /v1/audit/verify` recomputes the chain and reports the first
  damaged entry.

## Demo walkthrough

The demo bank has a built-in walkthrough: press **Play demo** in the presenter panel. It sends real
requests through the system in five steps and takes about a minute.

**1. Usual payment.** A usual payment to a payee the customer knows goes through without friction.

![Step 1: usual payment](docs/img/step1-usual-payment.png)

**2. "Safe account" call.** A large transfer to a brand-new payee during a phone call: the service
pauses it, and no money leaves.

![Step 2: payment paused](docs/img/step2-paused.png)

**3. Questions.** The customer answers as the caller posing as the bank told them to, and the
payment goes to the fraud team.

![Step 3: questions to the customer](docs/img/step3-questions.png)

**4. Operator decision.** The operator confirms fraud: the payment is rejected and the payee's
account goes on the watchlist.

![Step 4: operator decision](docs/img/step4-operator.png)

**5. Another customer.** Another customer pays the same account, with nothing unusual about the
payment, and is protected at once.

![Step 5: the next customer is protected](docs/img/step5-next-customer.png)

## Architecture

```mermaid
flowchart LR
    subgraph bank["demo-bank (apps/demo-bank)"]
        C[Customer screen]
        O[Operator screen]
    end
    subgraph guard["guard (guard/)"]
        G[Payment state, pauses,<br/>questions, cases]
    end
    subgraph core["core ti (src/ti)"]
        D[Decision engine<br/>features + 3 models + rules]
        W[(Watchlist, labels,<br/>decision log, audit)]
        T[Training, thresholds,<br/>registry, monitoring]
    end
    DS[(Datasets:<br/>bank export, uploads)]

    C -- payment --> G
    G -- payment + session --> D
    D -- action + reasons --> G
    G -- allow / warn / ask / pause / hold --> C
    G -- cases --> O
    O -- verdict --> G
    G -- outcome --> W
    W --> D
    DS --> T
    T -- approved release --> D
```

| Service | Path | Role |
| --- | --- | --- |
| core `ti` | `src/ti` | Datasets, features, training, the decision API, settings, registry, monitoring, audit |
| guard | `guard/` | Applies the decision: holds the payment, asks the questions, keeps operator cases, sends outcomes back to the core |
| demo bank | `apps/demo-bank` | A small bank with its own customer base: customer and operator screens, presenter panel; the core loads its customer history at start |

The core never calls the bank directly; the guard depends only on the core's contracts
(`ti.contracts`). If the core is down, the guard can pass payments as unscreened (`GUARD_FAIL_MODE=open`)
and reports them. Details: [docs/MODULES.md](docs/MODULES.md),
[docs/spec/system-design.md](docs/spec/system-design.md) (in Russian).

## Run it locally

Prerequisites: [uv](https://docs.astral.sh/uv/), Python 3.12 (`requires-python = ">=3.12,<3.13"`),
`python3` and `curl` for the end-to-end script. PostgreSQL is optional; by default the core stores
everything in files under its data directory.

**The whole system, end to end:**

```sh
e2e/run.sh
```

Starts the demo bank, trains the core on the small sample in `tests/fixtures/upload`, starts the core
and the guard on free ports with generated keys, runs the scenarios (honest payment, scam call,
operator verdict, watchlist, shadow mode, core outage), prints a pass/fail table and cleans up.

**The demo bank screens only:**

```sh
cd apps/demo-bank && uv sync && DEMO_FAKE=1 uv run demo-bank
```

Opens the customer and operator screens at http://localhost:8000 with a built-in fake guard instead
of the real services. Good for looking at the interface; the watchlist step needs the real services.

**The core on its own:**

```sh
uv sync
export TI_IBAN_HASH_KEY=ti-fixture-iban-key   # HMAC key for IBANs; this value matches the sample
export TI_DATA_KEY=... TI_ADMIN_KEY=...       # API keys (or TI_ALLOW_NO_AUTH=1 for development)
uv run ti bootstrap tests/fixtures/upload     # load data, train the three models, check, approve, promote
uv run ti serve                               # http://127.0.0.1:8000
```

On the sample (a few dozen rows) some control cases are expected to fail, so `bootstrap` stops
before approval with exit code 2 and explains why; `--force` approves anyway and records that in the
registry. The full API, CLI and settings are described in [docs/README.ru.md](docs/README.ru.md).

## Results

Measured with the evaluation bench in `datalab/`: train on one synthetic dataset, then replay
held-out datasets the service has not seen through the decision API, one payment at a time.
Numbers below are from the same-distribution test set.

| Measure | Result |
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

## Repository map

| Folder | Contents |
| --- | --- |
| `src/ti` | Core service: contracts, datasets, features, training, models, decision layer, mule model, watchlist, registry, monitoring, audit, HTTP API and CLI |
| `guard` | Guard service: payment state, questions, cooling-off, operator cases |
| `apps/demo-bank` | Demo bank: customer and operator screens, presenter panel and Play walkthrough, Bank of Cyprus sandbox adapter |
| `contracts` | JSON schemas of the artifacts and API |
| `datalab` | Synthetic data generator, calibration sources, dataset adapters, evaluation bench |
| `e2e` | End-to-end script across the three services |
| `tests` | Core tests and the small sample dataset (`tests/fixtures`) |
| `docs` | Detailed documentation (in Russian), specifications, architecture page |

## Tech stack

- Python 3.12, uv; FastAPI, Uvicorn, Pydantic v2, Typer (CLI), httpx
- CatBoost, scikit-learn, pandas, NumPy
- DuckDB and Apache Arrow / Parquet for datasets and features
- PostgreSQL (optional, via psycopg) for the registry, decision log and service state
- Plain JavaScript for the demo bank screens; pytest; a Dockerfile per service

## Status and limitations

- A hackathon project, built solo in three days for a bank fintech hackathon. It is a working
  prototype, not a production system.
- The models are trained on synthetic data only.
- Bank integration goes through the Bank of Cyprus PSD2 sandbox; payment execution is simulated.
  The hosted demo is switched off; the demo runs locally.
- Detailed documentation is in Russian: [docs/README.ru.md](docs/README.ru.md),
  [docs/MODULES.md](docs/MODULES.md), [docs/spec/](docs/spec/).

## License

[Creative Commons Attribution-ShareAlike 4.0 International](LICENSE) (CC BY-SA 4.0).
