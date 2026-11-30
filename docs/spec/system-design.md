# Trust Issues — system design

Nov 27, 2026 · @Max

Trust Issues is one risk engine with two contours: protecting the sender before a payment and finding mule accounts among payees. Entity fields are described in [data-spec.md](data-spec.md); this document describes how the system is built.

The document describes the target design. Each section notes what is built in the current version; components and mechanisms marked "not in the current version" exist only in the design. The current version is two services:

- **the core `ti`** — one FastAPI process: data upload, features, training of three models, the registry, the payment decision, thresholds, the service mode SHADOW / LIVE, the watchlist, account scoring and mule alerts, monitoring, audit. The core decides and learns, but talks neither to the customer nor to the operator;
- **`guard`** — the reference integration (the bank-side part): it applies the core's decision (`applied_action`). It keeps a stopped payment and its deadlines, passes the customer's answers to the questions, accepts a "speed up the pause" request, keeps the case queue and operator decisions, and returns the outcome to the core as a label, a payment outcome and a watchlist entry. It talks to the core only over the core's HTTP API and in one direction: guard calls the core, the core does not know about guard. An integrator copies guard or replaces it with their own payment system.

## Design principles

**The main split is between the fast decision path (tens of milliseconds, no heavy computation) and everything else, which runs asynchronously.** A bank payment never waits for anything except reading precomputed features and simple arithmetic.

1. **Two paths.** Synchronous: request → read features → models → decision layer → response. Asynchronous: account rescoring, mule detection, model training, monitoring, the log; in the target design also events, the graph, LLM explanations and notifications (not in the current version).
2. **One engine, two contours.** Sender protection and mule detection use the same abstractions: Feature, Model, Decision Policy, Action, Case. Only the subject of scoring changes: a payment or an account.
3. **A canonical model at the input.** Any source (a bank export, the synthetic data generator in `datalab/`, dataset adapters) is brought to one upload format and goes through `POST /v1/training/datasets` (or `POST /v1/serving/datasets`). The core does not know where the data came from. A common event format and an Ingest API for a stream, including ISO 20022, are not in the current version; the generator inside the core is deferred (a stub), synthetic data comes from `datalab/`.
4. **A feature is defined once.** The online snapshot for a decision and the feature table for training are computed by the same SQL (DuckDB) over rows with `known_at` no later than the payment time, including the rule "maximum `mule_score` over 24 hours". Automatic reconciliation of online snapshots against recomputation from history at every training run is not in the current version.
5. **The model scores, the rules decide.** Models give a probability from the data: the raw CatBoost output without a separate calibration step. Business decisions (friction budgets, the materiality floor, the watchlist) are applied after the model and are not learned.
6. **Models learn on the bank's data through the API.** The bank uploads history and labels; the service computes features, trains, checks and prepares a report itself. A model goes into use only after human approval and promotion; the service can stay in SHADOW until decisions have been checked.
7. **Configuration is data, not code.** Budgets, thresholds, question flows and segments are stored as versions; the fraud team changes them through the API (`/v1/settings/…`) without a code release, checks a change by simulation on history (`dry_run`) and can roll back to a previous version.
8. **Explainability by default.** Every decision returns the top three reasons: feature contributions from TreeSHAP translated into reason codes from the catalogue. An LLM would only retell the reasons for an analyst and never stand in the decision path (the Explainer is not in the current version; `analyst_summary` is empty).
9. **The core decides, the integration applies, the bank executes.** The core returns a decision; the stopped payment, questions, pause and operator cases are kept by guard (or the bank's own replacement for it); money is moved by the bank's payment system. Account restrictions (holding, freezing) are carried out by the bank on an analyst's decision.
10. **Safe by default for the bank.** Fail-open, SHADOW mode by default for a new installation, idempotency by `payment_id`, deployment inside the bank's infrastructure, a single tenant.
11. **Everything is verifiable.** Every decision is stored with its feature snapshot, model versions and configuration version, so it can be reproduced a year later for a regulator.

## Architecture

[embedded content: architecture · components around the event bus]

The highlighted path is the only thing a payment waits for: hub → Gateway → Decision Service, which reads precomputed features from the Feature Store. Above the bus are the online part and data preparation, below it investigation and governance; they all exchange events and may lag behind without delaying payments.

The diagram shows the target design. The current version has no event bus and no Gateway: the payment path is the bank's application → guard (`POST /v1/payments`) → the core (`POST /v1/serving/decisions`), which reads features from an online store in process memory. The core's background work (daily account rescoring, training, monitoring checks) runs in threads of the same process and does not delay decisions.

## Components

**The system is divided into six planes; each component has one responsibility and its own storage.** Components communicate only through an API or events on the bus, without shared tables. The "Current version" column says what represents the component now.

| Plane | Component | Responsible for | Sync path | Current version |
| --- | --- | --- | --- | --- |
| Input | **Gateway** | mTLS, authentication of bank systems, rate limit, timeouts | yes | not in the current version; access by `X-API-Key` keys |
| Input | **Ingestion Adapters** | Converting ISO 20022, KYC and device events and bank exports to canonical events | no | the bank export source in the core (`ti.sources.bank`: `POST /v1/serving/sources/bank/datasets`, a new upload in the serving contour); dataset adapters (`amlworld`) live outside the core in `datalab/`; ISO 20022, KYC and devices are not in the current version |
| Decision | **Decision Service** | Orchestration: gather features, call models, apply the decision layer, return a response, publish an event. Stateless | yes | the core `ti`, `POST /v1/serving/decisions`; instead of an event, a record in the decision log |
| Decision | **Model Runtime** | Models 1 and 2 from the registry in process memory: fraud probability, scam type, top three reasons by TreeSHAP. A library, not a service | yes | `ti.models` |
| Decision | **Decision Layer** | From probability to action: threshold settings (budgets → thresholds, segments, question flows, pause) and fact-based rules (own account, watchlist, materiality cap), customer answers. Not learned. A library | yes | `ti.decision` |
| Decision | **Online Feature Store** | Precomputed features by key (`customer_id`, `iban_hash`, `device_id`), read in 1–2 ms | yes (read) | in the core's process memory, built from the engine history (SERVING versions only; none means an empty history) at startup, after promote and after a commit of a SERVING version, updated by decisions and outcomes (ALLOW and WARN enter the history at once; a payment stopped with CHALLENGE or stronger only after its execution is confirmed, so it makes neither the payee nor the device familiar before that); Redis is not in the current version |
| Data | **Event Bus** | Canonical events, ordering by key, replay | no | not in the current version |
| Data | **Feature Pipeline** | Computes CustomerProfile, PayeeStats, device features from the stream; writes to the online and offline store | no | no stream: point-in-time feature tables are computed by `ti.features` (DuckDB over Parquet) |
| Data | **Graph Service** | Graph of transfers and links (shared devices), chains and clusters | no | not in the current version; an account's neighbourhood (senders, payees, shared devices) is `GET /v1/serving/accounts/{account_id}/graph` over the engine history (SERVING) |
| Data | Dataset Service | Accepting batches and a stream, quality checks, a raw store with event\_time and known\_at, immutable dataset versions, labels | no | `ti.datasets`: uploads, checks, versions, labels; no event stream |
| Investigation | **Mule Detector** | Computes features of the bank's own accounts, calls model 3, writes `mule_score` and creates a MuleAlert | no | `ti.mule`: daily account scoring, alerts at `GET /v1/serving/mule-alerts` |
| Investigation | Watchlist | Confirmed mules (IBAN hashes). Written by the Case Service, read by the Decision Service and by the bank for checks during fail-open | yes (read) | `ti.watchlist`, `/v1/serving/watchlist`; written by guard on a case outcome or by an administrator |
| Investigation | **Case Service** | One queue of cases (payment or account), statuses, assignment, final labelling | no | `guard.cases` |
| Investigation | **Analyst Console** | UI: queue, case card, graph, metrics, datasets, models with reports, decision configuration editor | no | not in the current version; guard exposes the operator API (queue and case card) without a UI |
| Investigation | **Explainer** | LLM description of a case from reason codes and anonymised evidence, without names and IBANs; a model inside the bank's perimeter or an approved provider | no | not in the current version |
| Intervention | **Intervention Service** | Question flows (Challenge), cooling-off timers, accepting customer answers | no | `guard.lifecycle` and `guard.support`: deadlines without timers, answers go to the core |
| Intervention | **Notification Service** | Trusted contacts (SMS, push, Telegram), webhooks to bank systems | no | not in the current version: the core only recommends `notify_trusted_contact`, guard notifies nobody |
| Intervention | **Client SDK** | Ready-made screens for the bank's application: warning, questions, pause, trusted contact | no | not in the current version; guard returns what to show the customer through its API |
| Governance | **Config Service** | Versions of the decision configuration (budgets, thresholds, rules, flows); simulation on history; publishing to the Decision Service; LIVE/SHADOW modes | no (in-memory cache) | the core's `/v1/settings/…`: settings catalogue, `decision-config` with versions, simulation and rollback, `mode` |
| Governance | **Model Registry** | Model versions with reports; statuses CANDIDATE → CHALLENGER → CHAMPION; human approval, rollback | no | `ti.registry` |
| Governance | Training Service | Automatic training: point-in-time features, training models 3 → 1 → 2, automatic checks, report, draft thresholds | no | `ti.training`, a background thread of the core |
| Governance | **Audit Log** | Append-only log with a hash chain, export for a regulator | no | `ti.audit`: `GET /v1/audit`, `GET /v1/audit/verify` |
| Governance | **Evaluation** | Backtest and shadow-mode evaluation: euros saved at equal friction, effect of a new model or configuration before it is switched on | no | the training report and configuration simulation; the evaluation bench in `datalab/` (`datalab.evalrun`) replays held-out data through the decision API; backtest on the bank's history and shadow-mode evaluation inside the service are not in the current version |
| Governance | Monitoring | Drift of features and scores; label delay; a signal to retrain | no | `ti.monitoring`, `GET /v1/monitoring` |

## Unification

**The whole system stands on six shared abstractions: `Event`, `Feature`, `Model`, `Decision Policy`, `Action`, `Case`.** A new fraud type means new features, labelled examples and retraining, not a new service. A new data source means a new adapter; the core does not change.

### 1. Event — the canonical envelope

Not in the current version: there is no bus and no event envelope. Data arrives in uploads in the upload format, labels through `POST /v1/serving/labels`, payment outcomes through `POST /v1/serving/payments/{payment_id}/outcome`; the core appends outcomes as payment rows to `data/events/`, and they become part of the decision engine history (not of training). The target format is below.

One envelope for all events (modelled on CloudEvents). The partition key is `subject_key`, so that events of one customer or account are processed in order.

```json
{
  "event_id": "uuid",
  "type": "transaction.booked",
  "schema_version": 1,
  "source": "adapter.bank-ais",
  "subject_key": "customer:C-1042",
  "occurred_at": "2026-11-27T10:15:00Z",
  "known_at": "2026-11-27T10:15:02Z",
  "data": { "...": "fields from the data specification" }
}
```

`occurred_at` is when the event happened, `known_at` is when the bank learned about it. Features at any moment are computed only from events with `known_at` no later than that moment, so training on history sees the same as a decision would have seen on that day. Upload rows in the current version work the same way: each has `event_time` and `known_at`.

Types: `customer.updated`, `account.event`, `device.seen`, `transaction.booked`, `payment.requested`, `decision.made`, `challenge.answered`, `case.resolved`, `mule_alert.raised`.

### 2. Feature — defined once

Each feature is described in the feature registry (`ti.contracts.features`): name, type (number, yes / no, category), group, reason code and description. The set has one version, `feature_set_version` (currently `fs-1.3`); the model package and the feature table name it, and on a mismatch the model is not loaded. The computation is one SQL (DuckDB) for the feature table on history and for the online snapshot of a decision.

The target form of a feature definition with a key and a window, which a stream would execute (not in the current version):

```python
@feature(key="customer_id", window="180d", version=2)
def out_amount_p95_eur(txs: Stream[Transaction]) -> float:
    return percentile(txs.debits().amount_eur, 95)
```

### 3. Model — three models over features

Risk is scored by three CatBoost models. Each receives a feature vector from the snapshot at decision time and returns a probability: the raw CatBoost output (Logloss → P(1), MultiClass → softmax), without a separate calibration step; thresholds are fitted from budgets and depend only on the order of scores. The full feature list, the rules for features and the labelling are in [models-and-features.md](models-and-features.md).

| Model | Subject | What it predicts | Where the result goes |
| --- | --- | --- | --- |
| 1 (fraud) | Payment | Probability that the payment is made under a fraudster's influence | Into the decision layer; `risk_score` of the response |
| 2 (scam type) | Payment | Scheme type given fraud: SAFE\_ACCOUNT, INVESTMENT, ROMANCE, INVOICE, PURCHASE, OTHER | Choice of the question flow; `scam_type_guess` (UNKNOWN when model 2 was not called) |
| 3 (mule) | Account at the bank | Probability that the account is a mule | `mule_score`; features `payee_mule_score` and `sender_mule_score` of model 1; account action thresholds |

```python
class ModelRunner(Protocol):          # ti.contracts.protocols
    name: ModelName                    # fraud, scam_type, mule
    version: str                       # version from the model registry: fraud-0003
    task: ModelTask                    # BINARY or MULTICLASS
    feature_set_version: str           # fs-1.3
    features: list[str]                # which features it reads
    classes: list[str]
    def predict(self, x: FeatureVector) -> Prediction: ...
    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame: ...   # batch scoring without reasons

class Prediction(BaseModel):           # ti.contracts.decision_api
    model_name: ModelName
    model_version: str
    probability: float                         # P(1) or the probability of the most likely class
    class_probabilities: dict[str, float] | None   # distribution over classes (model 2)
    top_class: str | None
    reasons: list[Reason]                      # top three contributions by TreeSHAP
```

A model does not go to the network or a database: it is a pure function of the feature vector, so it is easy to test and replay on history. A model package (schema 2.1) is `model.cbm`, `manifest.json` and `report.json`. A missing value arrives as NaN, not 0. The watchlist, the customer's answers to questions, our past decisions and identifiers do not go into the model.

**Explanation.** TreeSHAP gives the contribution of each feature to a specific decision. Contributions are summed per reason code, and the three largest positive ones are returned as reason codes from the catalogue: feature `amount_x_p95` → code `AMOUNT_X_P95`. The codes and their link to features are defined in the models document and in the feature registry (`FeatureSpec.reason_code`). A code is returned only if its fact holds (`FACTS` in `ti.models._reasons`), so a decision above ALLOW can have an empty reasons list.

### 4. Decision Policy — from probability to action

The decision layer turns a probability into an action. It is not learned: these are the bank's business rules, stored as versions of the decision configuration and changed through the API. It has two parts:

- **threshold settings** — friction budgets from which thresholds are fitted, segments, question flows and the pause; they work on the model 1 score;
- **fact-based rules** — three rules on payment facts (`PaymentFacts`) that the model does not see: own account, watchlist, materiality cap.

Order of application:

1. Own account: a transfer to the customer's own account gets ALLOW immediately; models are not called.
2. The segment thresholds split the probability into ALLOW, WARN, CHALLENGE, COOLING\_OFF and HOLD.
3. Materiality cap: for an amount below 1,000 EUR (RETAIL) or 5,000 EUR (SME) the decision is at most WARN, with exceptions: the payee is at a crypto exchange or an EMI, the payee is foreign, or the payee's `payee_mule_score` is at or above the threshold (0.5).
4. Watchlist: a payee on the watchlist gives HOLD at any amount. An established internal payee (an account at the bank that the customer paid before the first label or alert) with an amount below the materiality floor gives COOLING\_OFF. The result is the stricter of the decision from steps 2–3 and the rule.
5. Customer answers to questions can only raise the decision.

**Thresholds come from budgets.** The bank sets what share of a segment's honest payments may be questioned, what share may be paused and how many cases per day analysts review. The service sorts the model's scores on history and finds thresholds that fit the budgets; the WARN threshold is half of the lowest assigned stopping threshold (normally CHALLENGE). Each fitted threshold has a lower floor (`threshold_fit`: CHALLENGE 0.02, COOLING\_OFF 0.05, HOLD 0.5 by default), so that near-zero scores do not pick random payments; a segment with fewer than 500 payments or fewer than 5 FRAUD-labelled payments in the history window uses thresholds fitted on all segments of the same customer type. The intervention share is counted on final decisions, after the fact-based rules: own account, materiality cap, watchlist. An unreachable budget appears in the fit report as a warning. Each model version has its own score scale, so thresholds are tied to the model version and refitted when it changes.

Without released models (CHAMPION) there are no decisions: `POST /v1/serving/decisions` and `/answers` return 503 `not_ready` and write nothing to the log. There is no "fact-based rules only" mode.

The decision configuration is one document with segments (`ti.contracts.DecisionConfig`, stored as JSON); below is the same in YAML, with one segment shown in full. Question texts are the strings the service returns to the customer; service messages are currently in Russian, so they are quoted as they are:

```yaml
version: dc-0014
status: PUBLISHED                # DRAFT — draft thresholds for a new model
mode: LIVE                       # SHADOW here, in the service mode or in the request → the decision is not applied
models: { fraud: fraud-0007, scam_type: scam_type-0007, mule: mule-0007 }   # thresholds apply only with these versions
holdout_share: 0.01              # share of payments where only own account and watchlist apply; the model decision is only logged
segments:                        # the first matching segment wins
  - name: retail_payment
    match: { customer_types: [RETAIL], protection_modes: [STANDARD] }
    budgets:                     # set by the bank; numbers here are an example
      challenge_or_above: 0.020  # share of the segment's honest payments with questions or stricter
      cooling_off_or_above: 0.010   # share of honest payments paused or stricter
      hold_cases_per_day: 40     # analyst capacity
      expected_unreported_fraud_share: 0.0   # added to both budgets when thresholds are fitted
    thresholds:                  # computed by the service from budgets; a manual edit is flagged
      - { min: 0.62, action: HOLD }
      - { min: 0.31, action: COOLING_OFF }
      - { min: 0.12, action: CHALLENGE }
      - { min: 0.04, action: WARN }
      - { min: 0.00, action: ALLOW }
    materiality_min_amount_eur: 1000   # below: decision at most WARN
    cooling_off_hours: 24
    notify_trusted_contact_from: COOLING_OFF
  - name: retail_enhanced        # …
  - name: sme_payment            # …
own_account_action: ALLOW
materiality_exceptions:          # the materiality cap does not apply
  institution_types: [CRYPTO_VASP, EMI]
  foreign_payee: true
  payee_mule_score_min: 0.5
watchlist:
  action: HOLD                   # at any amount; risk_score does not change
  established_payee_action: COOLING_OFF   # established internal payee, amount below the materiality floor
challenge:
  answers_can_lower: false       # answers only raise the decision
  expires_after_minutes: 30      # CHALLENGE only: no answer → the payment is cancelled
  alarming_answer_action: HOLD
  scam_type_flows: { SAFE_ACCOUNT: safe_account_scam, INVESTMENT: investment_scam, ROMANCE: romance_scam,
                     INVOICE: invoice_change, PURCHASE: general_scam, OTHER: general_scam }
  default_flow: general_scam
  flows:                         # closed list; an answer with ! is alarming: decision HOLD
    safe_account_scam:
      - { id: called_by, text: "Did someone call you and ask you to transfer money?", answers: ["no", "!bank_police_support", "other_person"] }
      - { id: purpose, text: "What is this transfer for?", answers: ["purchase", "family", "!safe_or_new_account", "other"] }
      - { id: helper, text: "Is someone helping you with this transfer?", answers: ["no", "relative", "!remote_access"] }
    investment_scam:
      - { id: purpose, text: "What is this transfer for?", answers: [own_account, purchase, "!promised_income_or_recovery", other] }
      - { id: helper, text: "Is someone helping you with this transfer?", answers: ["no", "relative", "!remote_access"] }
    romance_scam:
      - { id: met_payee, text: "Have you met the recipient in person?", answers: ["yes", "!online_only"] }
      - { id: purpose, text: "What is this transfer for?", answers: [family, purchase, "!promised_income_or_recovery", other] }
    invoice_change:
      - { id: details_source, text: "Where did you get these payment details?", answers: [contract_or_known, "!new_details_by_message"] }
    general_scam:
      - { id: called_by, text: "Did someone call you and ask you to transfer money?", answers: ["no", "!bank_police_support", "other_person"] }
      - { id: purpose, text: "What is this transfer for?", answers: [purchase, family, "!safe_or_new_account", "!promised_income_or_recovery", other] }
account_policy:                  # accounts at the bank, model 3
  thresholds:
    - { min: 0.90, action: FREEZE_AND_REPORT }
    - { min: 0.75, action: RESTRICT_OUTBOUND }
    - { min: 0.50, action: HOLD_INBOUND }
    - { min: 0.30, action: MONITOR }
  alerts_per_day: 20             # analyst capacity for accounts
  dismissed_suppress_days: 30    # after NOT_MULE at most MONITOR
threshold_fit:                   # floors and minimum segment size for the threshold fit
  min_challenge_score: 0.02
  min_cooling_off_score: 0.05
  min_hold_score: 0.5
  min_segment_payments: 500
  min_segment_fraud: 5
```

The question texts in English: "Did someone call you and ask you to transfer money?", "What is this transfer for?", "Is someone helping you with this transfer?", "Have you met the payee in person?", "Where did you get these payment details?".

Every configuration field is described in the settings catalogue `GET /v1/settings` (title and explanation in English, type, units, allowed values, default, current value). A change is `PATCH /v1/settings/decision-config` by catalogue paths (`segments[retail_payment].budgets.challenge_or_above`): changed budgets refit the thresholds by themselves, `dry_run=true` shows the difference and a simulation without writing; each change is a new version, rollback is `POST /v1/settings/decision-config/versions/{version}/activate`.

Segments differ only in configuration; all of them use the same model. Defaults from `ti.decision` (`_defaults.py`):

| Segment | For whom | Differences from retail\_payment |
| --- | --- | --- |
| retail\_enhanced | RETAIL, protection\_mode = ENHANCED | Higher budgets (challenge 0.04, pause 0.02), 10 HOLD cases per day, pause 48 hours |
| sme\_payment | SME, CORPORATE (any protection mode) | Its own budgets (challenge 0.02, pause 0.01, 10 HOLD cases per day), materiality floor 5,000 EUR |

**Holdout.** A stopped payment does not show whether it was fraudulent, so labels on model decisions are biased. For a share `holdout_share` (chosen deterministically by `payment_id`) only own account and watchlist apply, and the model decision is written to the log (`model_action`) and not executed. These payments give unbiased labels for training and evaluation.

**Control cases.** The bank sends a list of payments with an expected decision (`control_cases.json` in the upload). A new model is checked on them together with the draft thresholds, that is, after the thresholds are fitted. The draft inherits the active settings (segments, budgets, the `expected_unreported_fraud_share` adjustment, the `threshold_fit` floors, materiality, pauses, question flows); only thresholds are fitted anew; without active settings (first training) the defaults are used. If the active settings changed after training, approve rebuilds the draft from them and re-evaluates the cases. In the generated data (`datalab`) and the bundled sample there are three cases: Despina (persona `maria`, customer `cust_maria`; `maria_safe_account`) gets at least COOLING\_OFF; Andreas (RETAIL, self-employed) pays a usual supplier and gets ALLOW (`andreas_usual_supplier`); a changed IBAN for Andreas from 1,000 EUR gets at least CHALLENGE (`andreas_new_iban`). While at least one case fails, a model can be approved only with `force`; this is recorded in the registry (`forced_approval`). The report shows the decision, the model score, the threshold of the required level, the segment and the settings version, so it is visible whose fault it is: the model's or the settings'. A settings change (`PUT`/`PATCH /v1/settings/decision-config`, `activate` of a version) also runs the cases, on the new settings with the active models: if a case that passed stops passing, the change is refused (409 `control_cases_failed`); it can go through only with `force` and `reason`, which is written to the audit log. Cases that fail already do not block a change. With no models or no cases the check is skipped with a warning.

The account policy (`account_policy`) works the same way: `mule_score` thresholds set an action from the catalogue below, `alerts_per_day` limits the number of alerts per day. In the current version account thresholds are set by configuration and are not fitted from analyst capacity.

### 5. Action — one action catalogue

| Action | Subject | Who executes | Creates a Case |
| --- | --- | --- | --- |
| `ALLOW` | payment | bank | no |
| `WARN` | payment | guard (warning, customer confirmation) + the bank's application | no |
| `CHALLENGE` | payment | guard (questions, answers to the core) + the bank's application | if an answer is alarming (`ALARMING_ANSWER`) |
| `COOLING_OFF` | payment | guard (pause, questions, "speed up the pause" request) + bank (deferred sending); trusted contact is not in the current version | if the customer asks for a review (`REVIEW_REQUEST`) or an answer is alarming |
| `HOLD` | payment | guard (case `PAYMENT_HOLD`) + operator | yes |
| `NOTIFY_TRUSTED_CONTACT` | payment (additional) | Notification Service — not in the current version; the core returns the flag `action.notify_trusted_contact` | no |
| `MONITOR` | account | Mule Detector: observation, no effect on payments | no |
| `HOLD_INBOUND` | account | bank | yes |
| `RESTRICT_OUTBOUND` | account | bank on an analyst's decision | yes |
| `FREEZE_AND_REPORT` | account | bank on an analyst's decision | yes |

Levels are cumulative: COOLING\_OFF includes the CHALLENGE questions and notifying the trusted contact, HOLD includes all of that plus an analyst's decision. Questions by themselves do not protect: a fraudster coaches the victim on the answers. So answers only raise the decision, and the real protection at high risk is time and a second person. In the current version an account action is a recommendation in an alert (`GET /v1/serving/mule-alerts`); guard opens a case for it when the alert is passed to guard (`POST /v1/cases`, `kind: MULE_ALERT`).

### 6. Case — one queue for people

Everything that needs a person becomes a `Case`. In the current version cases are kept by guard: kinds `PAYMENT_HOLD` (payment in HOLD), `ALARMING_ANSWER` (the core raised the decision after answers), `REVIEW_REQUEST` (a paused customer asks for a review), `MULE_ALERT` (a mule alert from the core); the subject is PAYMENT or ACCOUNT, and a case has an assignee (`assignee`), a status (OPEN, IN\_PROGRESS, RESOLVED) and an operator decision. The operator decision goes to the core as a label (`POST /v1/serving/labels`) and, if needed, a watchlist entry: `fraud_confirmed` → FRAUD and the payee on the watchlist, `honest_confirmed` → HONEST, `mule_confirmed` → MULE and the account on the watchlist, `not_mule` → NOT\_MULE; `release`, `keep`, `hold` set no labels. Labels are the only source of labelling for training and metrics. Linking a victim's case with the mule account's case (`linked_cases`) is not in the current version.

**Reason catalogue.** A reason code (`AMOUNT_X_P95`) is linked to a text template (`ti.contracts.reasons`); templates are in English (for example `NEW_PAYEE` → "First payment to this recipient"). The core's text goes into the decision response, the log and guard's case card; an interface can choose its own text by code. Templates in other languages (e.g. Greek) and a shared catalogue for the SDK, the console and the Explainer are not in the current version.

**The scam type chooses the question flow.** The type is predicted by model 2; the most likely class is taken:

| Model 2 class | flow\_id |
| --- | --- |
| SAFE\_ACCOUNT | safe\_account\_scam |
| INVESTMENT | investment\_scam |
| ROMANCE | romance\_scam |
| INVOICE | invoice\_change |
| PURCHASE, OTHER | general\_scam: general questions about the purpose of the transfer |

When model 2 gives no class, `default_flow` (`general_scam`) is used.

## Payment decision flow

[embedded content: decision flow · 6 participants, case CHALLENGE → HOLD]

Despina's payment gets `COOLING_OFF`: the transfer is deferred and the application asks questions. She answers that she was called "from the bank", and the decision is raised to `HOLD`. In the current version the bank's application sends the answers to guard (`POST /v1/payments/{payment_id}/answers`), guard passes them to the core (`POST /v1/serving/decisions/{decision_id}/answers`), the core returns the raised decision, and guard opens an `ALARMING_ANSWER` case; there are no webhooks to the bank, and the application reads the payment state from guard. Dashed lines are asynchronous steps that do not affect response time.

Latency budget of `/v1/serving/decisions` (targets of the target design, p99):

| Step | Budget |
| --- | --- |
| Gateway: mTLS, validation | 5 ms |
| Reading features (one batch query to Redis) | 5 ms |
| Models 1 and 2 in memory and TreeSHAP | 15 ms |
| Decision layer and response assembly | 2 ms |
| Publishing an event (without waiting for acknowledgement) | 1 ms |
| Margin for network and tails | 72 ms |
| **Total** | **100 ms** |

In the current version there is no Gateway, no Redis and no event publishing: features are read from process memory, and instead of an event the decision is written to the decision log (a failure to write the decision's audit record does not fail the decision). An event buffer (outbox) is not in the current version.

## Payment lifecycle

Every stopped payment ends in one final state, every wait has a deadline (except HOLD), and the bank never has to guess whether to send a payment. In the current version the lifecycle is kept by guard according to the `applied_action` of the core's response. There are no timers: guard records "can confirm from" (`confirm_from`) and "valid until" (`expires_at`) and computes the state on access; expired deadlines are fixed by the next access to the payment or by `POST /v1/payments/expire-due`, which an external scheduler calls. Final webhooks `payment.release` / `payment.cancel` do not exist (not in the current version): the bank's application reads `GET /v1/payments/{payment_id}` from guard, and guard reports the outcome to the core itself (`POST /v1/serving/payments/{payment_id}/outcome`).

| applied\_action | State in guard | How it ends | Deadline |
| --- | --- | --- | --- |
| ALLOW | `ALLOWED` (not stored) | The payment goes through | — |
| WARN | `WARNED` | The customer sees a warning and confirms; the payment is sent | no confirmation within `GUARD_CONFIRM_WINDOW_H` (48 h) → `EXPIRED` |
| CHALLENGE | `AWAITING_ANSWERS` → `READY_TO_CONFIRM` | Calm answers: the customer confirms; alarming answers: HOLD; the customer can cancel | `expires_after_minutes` (30 min; if the core sends none, `GUARD_CHALLENGE_TTL_MIN`, 30) without an answer → `EXPIRED` (cancellation) |
| COOLING\_OFF | `COOLING_OFF` → `READY_TO_CONFIRM` | Questions; confirmation not earlier than `can_confirm_from` (decision time + `cooling_off_hours`; if the core sends none, `GUARD_COOLING_OFF_DEFAULT_H`, 24); the customer can cancel or ask for a review | after the pause ends, another `GUARD_CONFIRM_WINDOW_H` to confirm, then `EXPIRED` |
| HOLD | `HOLD` | A case for the operator: `release`, `keep`, `hold`, `fraud_confirmed` (payment rejected), `honest_confirmed` | no deadline |

Final states in guard: `CONFIRMED` (outcome EXECUTED), `CANCELLED` (outcome CANCELLED), `EXPIRED` (outcome CANCELLED), `REJECTED` (outcome REJECTED). A stopped payment enters the history of the customer and the payee in the core only after an EXECUTED outcome. A payment that guard let through without a core decision has the state `PASSED_UNSCREENED` (see fail-open in Non-functional requirements).

- The final mode is SHADOW if SHADOW is set in the service mode, in the decision configuration or in the request. The response always contains `decision` (what the service decided) and `applied_action` (what to apply): in SHADOW `applied_action = ALLOW`, the decision is logged with `mode: SHADOW`, guard creates no state and the payment goes through. In LIVE `applied_action = decision`. The service mode is `GET/PUT /v1/settings/mode`; a new installation starts in SHADOW, and switching to LIVE without released and loaded models is not possible (409).
- A watchlist HOLD comes with the computed risk\_score and the field `override: PAYEE_ON_WATCHLIST`. Charts are built on the decision, not the score. The exception is an established internal payee: an account at the bank that the sender paid at least once before the first MULE label or alert on that account, with an amount below the segment's materiality floor. Then the decision is COOLING\_OFF (`override: WATCHLIST_ESTABLISHED_PAYEE`), not HOLD: friends and family of a student mule keep sending him small amounts, while his account is frozen by the bank by then and the money goes no further. For an entry added to the watchlist through `POST /v1/serving/watchlist` the payee's history is unknown, and it always gives HOLD. In one evaluation run without this exception there were 4 to 26 such honest HOLDs depending on the seed; in the next run the rule "3 payments, the first within 90 days before the watchlist entry" did not fire on new mule accounts and left 10–24 honest HOLDs. The watchlist rule only raises: result = max(decision from thresholds and the cap, watchlist action). The exception softens only the rule itself, and a computed HOLD stays HOLD.
- A trusted contact with the APPROVE\_ABOVE\_THRESHOLD right can answer before the end of cooling-off; with no answer the payment goes as with NOTIFY\_ONLY (not in the current version).
- Questions and answers are a closed list in the decision configuration for each scam type. An answer is alarming if the customer chooses: "called from the bank, police or support"; "asked to transfer to a safe or new account"; "promised income or recovery of lost money"; "the payee is an acquaintance from the internet, we never met in person"; "the supplier sent new details by email or messenger"; "someone is helping me through remote access". An alarming answer moves the payment to HOLD (`override: CUSTOMER_ANSWER`). Questions and answer codes are in the challenge.flows block, alarming ones are marked "!"; the decision response (`questions`) carries no "alarming" mark: only the core knows it.
- **Speed up the pause.** An honest customer on pause can ask for a review (`POST /v1/payments/{payment_id}/review-request` in guard). The request removes nothing by itself; it creates a `REVIEW_REQUEST` case; the operator contacts the customer and decides `release` (can confirm immediately), `keep` (pause until the deadline) or `hold`. Fraudsters teach victims to call support and insist, so there is no automatic lifting of the pause; `release` does not count as a HONEST label.

* Repeating `POST /v1/serving/decisions` with the same `payment_id` returns the stored decision and does not write a second log record, including after a restart. guard answers 409 to the same `payment_id` with a different body.
* No data about the customer (profile, device and so on): their features reach the model as NaN; the model was trained on data with gaps and gives a score from the rest; in the log this is visible in `DecisionRecord.degraded` and the snapshot's `missing` list. The response has no `degraded` field. Without released models or on a model error during a request there is no decision: 503 `not_ready`, nothing is written to the log.

SEPA Instant: the decision arrives before the bank accepts the order. After acceptance the bank has 10 seconds to execute, and the payment can no longer be held. So at CHALLENGE and above the bank does not accept the order as instant: after confirmation it is sent again or as an ordinary SEPA transfer. How a given bank handles deferred instant payments today has to be clarified with that bank.

## Mule detection flow and feedback

**Mule detection runs entirely asynchronously and reuses the same engine as the payment decision; its result affects the next payments immediately.**

An account is scored by model 3. The inputs are account features: account age, new senders, share and speed of outflow, outflow to crypto exchanges and cash, complaints, shared devices, distance to known mules in the graph. The full list is in [models-and-features.md](models-and-features.md). The output is `mule_score`: the probability that the account is a mule (raw CatBoost output). Only accounts at the bank itself are scored.

`mule_score` thresholds are set by `account_policy` in the decision configuration (fitting to analyst capacity, as for payments, is not in the current version):

| Action | Meaning |
| --- | --- |
| MONITOR | Observation only: no alert and no effect on payments |
| HOLD\_INBOUND | Incoming transfers are held, an alert is created |
| RESTRICT\_OUTBOUND | The analyst restricts outgoing payments |
| FREEZE\_AND\_REPORT | The analyst freezes the account and reports to AML |

Rules around model 3:

- **The order counts as outflow, not the booking.** An outgoing payment of a mule itself goes through `/v1/serving/decisions` and usually gets a pause. In the target design the Mule Detector sees it at decision time (event `decision.made`); in the current version the order enters the account features (pass-through, outflow to new payees) at the next account scoring, except orders cancelled by the customer, so a pause in the first contour does not hide the transit from the second.
- **Honest businesses must be in training.** A business also has many new senders and payouts from a small balance. The model tells it apart from a mule only if such accounts are in the data with the NOT\_MULE label.
- **An analyst's dismissal suppresses alerts.** If an analyst dismissed an alert (label NOT\_MULE), the account does not go above MONITOR for `dismissed_suppress_days` (30) days unless there is a new complaint or a shared device. Resetting the stored 24-hour maximum of `mule_score` on dismissal is not in the current version. The dismissal itself does not go into model 3's features: the NOT\_MULE label is class 0 of its target.
- **Unrelated customers** for the shared-device feature are not co-owners of an account and not trusted contacts of each other.
- **MONITOR does not affect payments.** A low `mule_score` reaches model 1 as an ordinary feature value and by itself does not change decisions.

Target flow (steps 1–2 and the webhooks of steps 6–7 are not in the current version):

1. An incoming transfer to an account at the bank arrives as `transaction.booked` (`direction: CREDIT`).
2. The Feature Pipeline updates the payee's PayeeStats (senders over 48 h, pass-through), the Graph Service adds an edge to the graph of transfers and device links.
3. For every booking and every outgoing order on the account (`decision.made`, even if the payment is paused or in HOLD) the Mule Detector gathers account features, calls model 3 and applies the account thresholds. Once an hour the same scoring runs in batch over all active accounts, for graph features that are expensive to compute per event. **In the current version** accounts are scored in batch once a day: a snapshot of account features at midnight UTC, the score is valid for a day; the first decision of a new day starts a rescoring in the background, and decisions do not wait for it (until it finishes, the previous scores are used while they are valid, otherwise NaN).
4. The result is written back to the online store as the account's `mule_score`. From this moment all transfers to this account get it as model 1's feature `payee_mule_score`: this is how the two contours are linked. The snapshot gets the maximum of the account's scores over the last 24 hours, so the decision does not depend on the minute of the payment.
5. For an action above `MONITOR` a MuleAlert is created (no more than `alerts_per_day` per day, no duplicate open alerts per account); alerts are read through `GET /v1/serving/mule-alerts`. guard opens a case for an alert (`POST /v1/cases`, `kind: MULE_ALERT`). Links to victims' cases, the Explainer description and the graph in the console are not in the current version.
6. The operator confirms (`mule_confirmed`) or dismisses (`not_mule`) the alert; guard sends the core a MULE or NOT\_MULE label and, on confirmation, the account to the watchlist. The account is restricted by the bank's system; there is no `account.action_requested` webhook.
7. The case label reaches the core through `POST /v1/serving/labels` and goes to the label store: it updates the payee's complaint counter `reported_fraud_count` (a service column for suppressing mule alerts, not a model feature), the engine history and quality monitoring use it, and in the future PSR data sharing will too. It reaches training only if a person moves it (`ti datasets export-serving` → review → commit TRAINING). The `case.resolved` event is not in the current version.

An account's mule\_score reaches model 1 twice: as the feature payee\_mule\_score in transfers to this account and as the feature sender\_mule\_score in its own outgoing payments. So a mule's cash-out also goes through the decision ladder. The watchlist is kept by the core (`ti.watchlist`): an entry is added by guard on a case outcome (`fraud_confirmed` — the payment's payee, `mule_confirmed` — the account) or by an administrator (`POST /v1/serving/watchlist`, removal — `DELETE /v1/serving/watchlist/{entry_id}`); the watchlist rule also fires for an account at the bank with an active MULE label. An entry is an account at the bank, an IBAN hash or an "IBAN + reference" pair; a plain IBAN is hashed on intake and not stored. Erasing a data subject does not break the watchlist: an entry with a pseudonymised identifier keeps firing. IBANs from PSR data sharing are loaded there too (not in the current version). Model 3 does not score accounts at other banks: we have no history for them and no actions on them are possible. For them payee\_mule\_score is empty, and the watchlist protects. Complaints about an external IBAN go to the Case Service, and after an analyst confirms, the IBAN goes to the watchlist. Confirmation is an analyst's decision on a victim's case: on a payment in HOLD or on pause, or on a complaint. Pooled accounts of crypto exchanges and EMIs (institution\_type CRYPTO\_VASP or EMI) are not added to the watchlist by IBAN: otherwise every honest customer of the exchange would get HOLD. For them a watchlist entry is an "IBAN + reference" pair (the fraudster's account identifier inside the exchange). The watchlist does not go into the model: it is built from labels, and the model would learn the labels themselves.

Feedback works both ways: a confirmed payment case raises the payee's risk, and a confirmed mule protects all subsequent senders.

Labels arrive late and are biased. A customer's fraud complaint arrives days or weeks later as a label through `POST /v1/serving/labels` (the payment outcome — executed, cancelled, rejected — separately, through `/v1/serving/payments/{payment_id}/outcome`), so in production Evaluation counts recall only on payments older than 30 days (Evaluation is not in the current version). In a backtest on synthetic data labels are known immediately, and recall is counted on all decisions in the evaluation window. Held payments do not reach the payee, and only the analyst knows their outcome. Honest labels for thresholds come from shadow mode: in it all payments go through.

Unbiased labels in live mode come from the holdout: a small share of payments for which only own account and watchlist apply. All labels, from complaints, analysts and AML, arrive through `POST /v1/serving/labels` with a `known_at` time; they become training input only after a person moves them into a TRAINING version.

## Data and training

**The bank uploads data through the API, the service trains the models itself, a person approves the release.** The service is installed inside the bank's perimeter on any server and serves one tenant. All sources write through one entry, the upload format: a bank export, the `datalab` synthetic data generator and dataset adapters (the generator inside the core is deferred). So synthetic data goes the same way as real data.

```text
bank export · datalab (synthetic generator, dataset adapters)
        │  files (Parquet/CSV) /v1/training/datasets and /v1/serving/datasets · labels /v1/serving/labels · outcomes /v1/serving/payments/{payment_id}/outcome
        ▼
Dataset Service: checks → raw store (append-only, event_time + known_at)
        ▼
Point-in-time feature builder (one code for decisions and for training)
        ├──► feature snapshots ──► /v1/serving/decisions ──► decision log ──┐
        ▼                                                                    │
Training Service: model 3 → 1 → 2 → checks → report                          │
        ▼                                                                    │
Model Registry: CANDIDATE → CHALLENGER → CHAMPION, rollback                  │
        ▼                                                                    │
settings /v1/settings: budgets → thresholds, simulation, versions            │
        ▲                                                                    │
        └────── labels and watchlist from guard (case outcomes) ◄────────────┘
```

### Data upload

History is uploaded in files to the address of its contour (`/v1/training/datasets` for training, `/v1/serving/datasets` for serving; below `…/datasets`): create an upload (`POST …/datasets`), put one file per entity (`PUT …/datasets/{upload_id}/files/{entity}`, Parquet or CSV; `control_cases` goes the same way), commit (`POST …/datasets/{upload_id}/commit`). On commit the service checks the data, issues a report and creates an immutable dataset version. Labels go through `POST /v1/serving/labels`, payment outcomes through `POST /v1/serving/payments/{payment_id}/outcome`; an HTTP entry for an event stream is not in the current version. The engine history for the online store is the SERVING versions plus labels plus payment outcomes; the current training dataset is TRAINING versions only. An error in the schema, keys or time rejects the upload (422 with a report); gaps, holes in the period and missing labels appear in the report as warnings. An optional field can be omitted: the feature will be NaN. The upload format, the checks and the label format are described in [data-spec.md](data-spec.md).

**Two independent data contours.** A dataset version has a purpose (`purpose`); it is set by the upload address, and the request has no such parameter (the field is present in responses and in the manifest): `TRAINING` (`/v1/training/datasets`; a manifest without the field is also TRAINING) is used only for training, threshold fitting, monitoring and automatic retraining; `SERVING` (`/v1/serving/datasets`) is used only as the decision engine history: online features, known payees and devices, the account graph, model 3 scores for these accounts (computed by the released model when the engine is built). The contours do not see each other: training and thresholds take the union of TRAINING versions, the engine takes the union of SERVING versions. The same `customer_id`/`account_id` in both contours are allowed; the same data for both is uploaded twice (`ti bootstrap` makes two commits). Without SERVING versions the service is ready, the history is empty, and decisions are as for customers without history. A commit of a SERVING version rebuilds the engine without retraining or restarting. Control cases are taken from all versions and evaluated on the SERVING history; a case whose customer is not in it is skipped with a warning.

In production, training data comes from the bank's internal systems. The serving history can also be pulled from the bank: `POST /v1/serving/sources/bank/datasets` (or `ti sources bank init`) fetches the bank's export (`TI_BANK_URL`, `TI_BANK_KEY`, timeout `TI_BANK_TIMEOUT_S`) into a new upload in the serving contour and commits it; the same export again gives `UNCHANGED` without a new version. The bank exposes the export read-only: `GET <TI_BANK_URL>/bank/export/manifest` (a content fingerprint and a list of files in the upload format with their `sha256`) and `GET <TI_BANK_URL>/bank/export/files/<name>` (file bytes, checked against the manifest). At startup with an empty serving history and a configured source, the core runs this by itself in the background (`/readyz` returns 503 until it finishes).

### Point-in-time features

The bank's historical data has no feature snapshots of ours, so the service reconstructs them from the raw history. For each payment only rows with `known_at` no later than the decision time are taken. A complaint that arrived a week later does not enter the features of that week's payments. The computation is the same code that builds snapshots for `/v1/serving/decisions`.

### Automatic training pipeline

1. Start: manually through `POST /v1/training/runs` (one training run at a time, in a background thread) or automatically by the monitoring retraining policy: a set number of new labels has accumulated in TRAINING versions uploaded after the release was trained, or feature (score) drift is above tolerance; training in any case runs only on TRAINING versions.
2. The dataset version is fixed.
3. Features are computed as of each event.
4. The sample is split by time into train, valid and test (for model 3, by account, so that one account does not land in two parts). Payments younger than the label maturation window are excluded.
5. Models are trained in the order 3 → 1 → 2. The model 3 score used to train model 1 is computed out-of-fold by time: each period is scored by a model 3 trained only on earlier periods.
6. CatBoost is trained (Logloss / MultiClass); the score is the raw probability, with no separate calibration.
7. Automatic checks: log loss and PR-AUC not worse than the current model, no features from the future, no account overlap between parts (model 3), a suspiciously strong feature, a rerun without the scores `payee_mule_score`, `sender_mule_score`, `bank_fraud_score`. Reconciliation of online snapshots against recomputation from history is not in the current version.
8. Draft thresholds for the new model are built from the budgets of the active settings (all human settings are inherited, only thresholds are fitted). Control cases are checked on the model with this draft.
9. The report is assembled: metrics, a reference "predicted versus actual" curve and ECE on test (they affect nothing), feature importance, comparison with the current model, euros saved at equal friction.
10. A person approves the model and the draft thresholds.

Details of the checks and the training order are in [models-and-features.md](models-and-features.md).

### Model registry and release

| Status | Meaning | How it gets there |
| --- | --- | --- |
| CANDIDATE | Trained, waiting for approval | Result of training |
| CHALLENGER | Approved, does not affect decisions; scoring live payments next to the working model is not in the current version | `POST /v1/training/models/{version}/approve` |
| CHAMPION | Makes decisions | `POST /v1/training/models/{version}/promote` |
| RETIRED | The previous working version, kept for rollback and audit | Change of the working version |

A release is whole: the three models of one training run and their decision configuration, in one registry transaction (promoting any version of the release promotes all three). The core swaps models and thresholds in memory at once, without a restart; if the new release fails to load, the registry does not change, the previous models keep working, and the request gets 409. `POST /v1/training/models/{version}/rollback` (a model name or any of its versions) restores the previous "models + thresholds" release. Every approval, promotion and rollback is written to the audit log with the name of who did it; an approval despite failures (`force`) is recorded in the registry.

### Decision configuration and simulation

Budgets, the materiality floor, fact-based rules and question flows change separately from training: `PATCH /v1/settings/decision-config` by settings catalogue paths or `PUT /v1/settings/decision-config` as a whole. A new version for the current models is active immediately; before writing, `PATCH …?dry_run=true` and `POST /v1/settings/decision-config/simulate` run it on history and show thresholds, euros saved, intervention share and analyst load. Without a release a change is not available: thresholds are tied to model versions. A version can be checked without applying it in SHADOW service mode; version history is `GET /v1/settings/decision-config/versions`, rollback is `POST /v1/settings/decision-config/versions/{version}/activate`.

### Monitoring and retraining

`GET /v1/monitoring` returns a summary of the decision log, feature drift (PSI: the release's training table against features of recent decisions), score distribution drift, the share of each decision against its budget, label delay and service readiness; `GET /v1/monitoring/timeseries` returns decisions by action, euros saved and friction by day or hour. A check runs no more often than `check_interval_minutes` (default 60) in the background on decisions, or through `POST /v1/monitoring/check`. The retraining policy is `GET/PUT /v1/settings/retraining-policy`: when it fires (new labels in the training contour or drift beyond tolerance) the core starts training on TRAINING versions; the new model stays a candidate and waits for human approval. Labels and outcomes from serving do not count for the automatic start. Retraining is a human decision on checked data: nothing goes from serving to training automatically. Quality monitoring of the active model (`GET /v1/monitoring`, `monitoring.summarize`) compares log decisions with serving labels and the release's training dataset; it is observation, and no data is passed to training. Moving serving data into training is done only by a person: `ti datasets export-serving <dir>` exports the current serving history (SERVING versions + labels from `POST /v1/serving/labels` and operator decisions + outcomes and payments from `data/events/`) in upload form (stored form, IBANs already hashed; maturation labels are not exported), the person reviews the directory and commits it to the training contour: `ti datasets commit <dir> --purpose training`. If the intervention share has drifted from the budget, thresholds can be refitted without retraining the model (changing budgets refits thresholds).

### Data erasure and access

Erasure of a customer's data on a data subject request (GDPR) is `POST /v1/serving/subjects/{customer_id}/erase` (`dry_run=true` gives only the plan): the customer's rows are removed from the raw store and dataset versions, requests in the decision log are pseudonymised, the online store forgets the customer, the affected dataset versions get a mark in the manifest, and models trained on them get a "needs retraining" mark; the erasure record goes to the audit log with an irreversible pseudonym instead of the identifier. A repeat is idempotent. Access is three `X-API-Key` keys in ascending order of rights: read (`TI_READ_KEY`, dashboards), data (`TI_DATA_KEY`: upload, labels, decisions; guard uses it) and admin (`TI_ADMIN_KEY`: training, approval and promotion, settings, audit, erasure); a higher key can do everything a lower one can. The data key cannot approve or promote a model. Role-based access to AML labels is not in the current version.

## API and events

**Externally there are three classes of interfaces: synchronous REST for decisions, an event stream from the bank and webhooks back to the bank.** All contracts are described in OpenAPI 3.1 and AsyncAPI, event schemas in a versioned schema registry. In the current version there is only REST: the contracts are pydantic models in `ti.contracts` (JSON Schema: `ti contracts export` → `contracts/schemas/`); the event stream, AsyncAPI and webhooks are not in the current version. Route names are uniform: collections in the plural, all settings under `/v1/settings/`, the `/v1` prefix in both services. In the core, addresses are split by data contour: the training contour is `/v1/training/…` (datasets, runs, models), the serving contour is `/v1/serving/…` (datasets, sources, decisions, payments, labels, watchlist, mule-alerts, accounts, subjects); shared ones are `/v1/settings/…`, `/v1/monitoring/…`, `/v1/audit…`, `/v1/status`, `/healthz`, `/readyz`. The data purpose is set by the address: requests have no `purpose` parameter. Former addresses are removed entirely (404); there are no aliases. guard's own API (`/v1/payments…`, `/v1/cases…`) did not change.

The core `ti` (key in brackets: read < data < admin):

| Interface | Who calls | Purpose |
| --- | --- | --- |
| `GET /healthz`, `GET /readyz` | Load balancer, monitoring | `/healthz` is always 200: `status`, `ready`, `reason` (with a key: versions, dataset, mode, storage); `/readyz` is 200 when decisions are accepted, otherwise 503 |
| `GET /v1/status` (read) | Dashboard | What is running now (dataset commits, training with its step and progress), service mode, model readiness, the last finished training run, the last dataset, versions per contour, the engine history and bank history initialisation |
| `POST /v1/serving/decisions` (data) | guard | Payment decision: `decision` and `applied_action`; idempotent by `payment_id`; without released models, 503 `not_ready` |
| `POST /v1/serving/decisions/{decision_id}/answers` (data) | guard | Customer answers to questions; they only raise the decision, an alarming answer → `HOLD` |
| `POST /v1/serving/payments/{payment_id}/outcome` (data) | guard | Payment outcome: `EXECUTED`, `CANCELLED`, `REJECTED` and time; idempotent, a different outcome gives 409 |
| `GET /v1/serving/decisions`, `GET /v1/serving/decisions/{decision_id}` (read) | Operator tools, dashboard | Decision log with filters and pagination |
| `GET /v1/serving/mule-alerts` (read) | Operator tools, dashboard | Mule account alerts |
| `GET /v1/serving/accounts/{account_id}/graph` (read) | Operator tools | Account neighbourhood: senders, payees, shared devices |
| `GET /v1/serving/watchlist` (read), `POST /v1/serving/watchlist` (data), `DELETE /v1/serving/watchlist/{entry_id}` (admin) | guard, administrator | Watchlist: confirmed mules and fraudulent IBANs |
| `POST /v1/{training\|serving}/datasets`, `PUT …/datasets/{upload_id}/files/{entity}`, `POST …/datasets/{upload_id}/commit` (data), `GET …/datasets`, `GET …/datasets/{upload_id}` (read) | Bank, `datalab` | Uploading history in files to the training or serving contour; commit checks the data and creates an immutable dataset version of the contour with a report |
| `POST /v1/serving/labels` (data) | Bank, guard | Labels on payments and accounts with a known\_at time |
| `POST /v1/serving/sources/bank/datasets` (data), `GET /v1/serving/sources/bank` (read) | The core at startup, fraud team | Customer history from the bank's database: the core fetches the bank's export (`TI_BANK_URL`, `TI_BANK_KEY`) → SERVING upload → commit; the same export gives `UNCHANGED`, without a new version. At startup with an empty history it runs by itself in the background (`/readyz` returns 503 until it finishes) |
| `POST /v1/training/runs` (admin), `GET /v1/training/runs`, `GET /v1/training/runs/{run_id}` (read) | Fraud team, monitoring | Start training on a dataset version; status, checks and report |
| `GET /v1/training/models` (read), `GET /v1/training/models/{version}/report` (read), `POST /v1/training/models/{version}/approve` \| `promote`, `POST /v1/training/models/{version}/rollback` (admin) | Senior fraud analyst | Model registry: approval (the model becomes CHALLENGER), whole release, rollback |
| `GET /v1/settings`, `GET /v1/settings/help`, `GET /v1/settings/{section_id}` (read) | Fraud team | Catalogue of all settings by section, help on the decision layer |
| `GET/PUT /v1/settings/mode` (read / admin) | Fraud team | Service mode SHADOW / LIVE |
| `GET/PUT/PATCH /v1/settings/decision-config`, `POST …/simulate`, `GET …/versions`, `POST …/versions/{version}/activate` (GET read; PUT, PATCH, simulate, activate admin) | Fraud team | Budgets, thresholds, fact-based rules and flows: read, change with `dry_run`, run on history, version history and rollback |
| `GET/PUT /v1/settings/retraining-policy` (read / admin) | Fraud team | Retraining policy |
| `GET /v1/monitoring`, `GET /v1/monitoring/timeseries` (read), `POST /v1/monitoring/check` (admin) | Dashboard, fraud team | Summary, drift of features and scores, label delay, time series |
| `GET /v1/audit`, `GET /v1/audit/verify` (admin) | Compliance | Audit log with filters; hash chain verification |
| `POST /v1/serving/subjects/{customer_id}/erase` (admin) | DPO | Erasure of a customer's data on a data subject request |

guard (bank key or operator key):

| Interface | Who calls | Purpose |
| --- | --- | --- |
| `POST /v1/payments` | The bank's application | Body as for `POST /v1/serving/decisions`: the core's decision, the payment state, what to show the customer |
| `GET /v1/payments/{payment_id}`, `POST /v1/payments/{payment_id}/answers` \| `confirm` \| `cancel` \| `review-request` | The bank's application | State, answers to questions, confirmation, cancellation, "speed up the pause" request |
| `POST /v1/payments/expire-due` | Scheduler (cron) | Fix expired deadlines and send the outcomes to the core |
| `GET /v1/payments/unscreened` | Operator | Payments let through without a core decision (fail-open) |
| `GET /v1/cases`, `GET /v1/cases/{case_id}`, `POST /v1/cases`, `POST /v1/cases/{case_id}/assign` \| `resolve` | Operator | Case queue, case card, mule alert, assignment, decision |
| `GET /v1/operator-log` | Operator, compliance | Log of operator actions |
| `GET /healthz` | Monitoring | State and mode of the core as guard saw it |

The bank owns the customer data. The core fetches a copy of it from the bank's export (`GET /bank/export/manifest`, `GET /bank/export/files/{name}`, with its own read-only key). The bank does not call the core for this; guard takes no part in the data transfer.

Target interfaces (not in the current version): `PUT /v1/customers/{id}/trusted-contact` (assign a trusted contact, `ENHANCED` mode), `POST /v1/trusted-contacts/responses` (a trusted contact's response from a bot or SMS gateway), an HTTP entry to the event bus for adapters and banks without Kafka, export of the log for a regulator for a period.

Bus topics (not in the current version; partition key in brackets):

| Topic | Writes | Reads |
| --- | --- | --- |
| `events.customer` (`customer_id`) | Adapters | Feature Pipeline |
| `events.transaction` (`account_id`) | Adapters | Feature Pipeline, Graph Service |
| `events.device` (`device_id`) | Adapters | Feature Pipeline, Graph Service |
| `decisions` (`payment_id`) | Decision Service | Audit Log, Case Service, Explainer, Evaluation |
| `interventions` (`decision_id`) | Intervention, Notification | Audit Log, Case Service |
| `mule_alerts` (`account_id`) | Mule Detector | Case Service, Audit Log |
| `cases` (`case_id`) | Case Service | Audit Log, Feature Pipeline (labelling), Evaluation |
| platform (dataset\_id or model version): dataset.committed, training.finished, model.promoted, decision\_config.published | Dataset Service, Training Service, Model Registry, Config Service | Decision Service and Mule Detector (model and threshold change), Monitoring, Audit Log |
| `*.dlq` | All consumers | On-call engineer; messages that could not be processed |

Webhooks to the bank (not in the current version; HMAC signature, retry with exponential backoff): `decision.escalated` (a person or a trusted contact raised the decision), `cooling_off.expired` (can send), `account.action_requested` (restrict or freeze an account), `case.resolved`.

Final payment webhooks: `payment.release` (can send) and `payment.cancel` (cancel and inform the customer). `cooling_off.expired` is a special case of `payment.release`. In the current version they are replaced by the payment state in guard (`GET /v1/payments/{payment_id}`).

Versioning: in the path (`/v1`) for REST and `schema_version` in artifacts (in the target design also in events); within a MAJOR version fields are only added.

## Stores and data ownership

**Each data set has one owner-writer; the others read through its API or events.**

| Store | Technology (current version → production) | Owner | Data | Retention |
| --- | --- | --- | --- | --- |
| Online Feature Store | Core process memory → Redis (not in the current version) | the core (`ti.features`; model 3 scores are loaded by the assembly layer) | Customer, payee and device features, `mule_score` of accounts | current state |
| Offline Store | Parquet files in `TI_DATA_DIR` → ClickHouse or the bank's warehouse | `ti.features`, `ti.training` | Point-in-time feature tables for training and threshold fitting | by bank policy |
| Raw Store | Parquet in `TI_DATA_DIR` → the bank's object storage | `ti.datasets` | Dataset versions, the label store, payment outcomes (`data/events/`), check reports; with event\_time and known\_at | by bank policy |
| Event Bus | Redpanda → the bank's Kafka (not in the current version) | Adapters and services that write topics | Canonical events | 7–30 days |
| Graph Store | NetworkX in memory → Neo4j or similar (not in the current version) | Graph Service | Transfer edges, links through devices | 180 days |
| Core store | files in `TI_DATA_DIR` or PostgreSQL (`TI_DATABASE_URL`, migrations at startup; transfer with `ti storage migrate`) | the core | Model registry, decision configuration versions, decision log, training runs, service state (mode, retraining policy), watchlist, audit | all versions; the log by bank policy |
| guard store | files in `GUARD_DATA_DIR` (one process); PostgreSQL is not in the current version | guard | Stopped payments, cases, operator action log | by bank policy |
| Model Store | Versioned folders in `TI_DATA_DIR` → the bank's object storage | `ti.training`, `ti.registry` | Model packages (`model.cbm`, `manifest.json`, `report.json`): training report, dataset version and feature list of each version | all versions |
| Audit Store | the core store, append-only, hash chain → WORM storage | `ti.audit` | Audit events: decisions, uploads, labels, training, approval, promotion, rollback, configuration, mode, watchlist, retraining policy, erasure, readiness | as required by the regulator (to be clarified) |

Datasets, feature tables and model packages always live as files in `TI_DATA_DIR`, whatever store is chosen.

Personal data: features, the decision log and the graph hold only `iban_hash` (HMAC with the bank's key) and derived values (country, bank code). A plain IBAN exists only in upload files and is replaced by a hash after commit; the audit log has no personal data and no plain IBANs (a decision is a `decision_id` and an action, an erasure subject is a pseudonym). guard stores the payee name for the operator's case card and the last 4 characters of the IBAN if the core returned them.

## Non-functional requirements

**The main requirement: the Trust Issues service must never stop or slow down the bank's payments.** The numbers below are production targets, not measurements.

| Area | Requirement | How it is achieved |
| --- | --- | --- |
| Latency | p99 ≤ 100 ms on `/v1/serving/decisions`, target p50 ≤ 20 ms | Only reading precomputed features; models and configuration in memory; no LLM or graph calls |
| Fault tolerance | Fail-open on the bank's side | The bank sets a timeout and on an error follows its old rules. guard by default (`GUARD_FAIL_MODE=open`) lets a new payment through without screening if there is no core decision (unavailable, timeout `GUARD_CORE_TIMEOUT_S` — 5 s, shorter than the bank's timeout on the guard call, 5xx, 503 `not_ready`): `PASSED_UNSCREENED` with `unscreened_reason`, a record and guard's log, a counter in `/healthz`, the operator list `GET /v1/payments/unscreened`; payments already stopped stay stopped; core 4xx (request or key error) are not let through; `closed` gives the previous behaviour, 503. The bank can fetch the list of confirmed mules in advance (`GET /v1/serving/watchlist`) and check it locally, so even if the service fails a transfer to a known mule does not go out (the bank-side check is not in the current version). If part of the customer data is missing, the core answers from the other features (NaN); without released models or on a model error the core makes no decisions (503 `not_ready`), and guard in open mode lets the payment through without screening and marks it |
| Availability | 99.95% for the Decision Service | At least 3 replicas, two zones, Redis replication; asynchronous services may lag without affecting payments. In the current version the core is one process; on several replicas over a shared Postgres the release, mode and watchlist are re-read every 15 s, but the decision memory and locks are per process |
| Load | Peak of several hundred decisions per second (estimate for a mid-size bank, to be confirmed) | Horizontal scaling (target design) |
| Feature freshness | Stream delay < 5 s, alert at > 60 s | Consumer lag metric; decisions are marked `features_stale` (not in the current version: there is no stream, the online store is updated by decisions and outcomes) |
| Security | Zero trust inside the perimeter | mTLS between services, encryption at rest, secrets in the bank's Vault, RBAC in the console (not in the current version). Now: three core keys (read, data, admin), bank and operator keys in guard; without keys the service starts only with `TI_ALLOW_NO_AUTH=1`; `/docs` is closed when keys are set |
| Privacy | GDPR, minimisation | Hashes instead of IBANs, no plain IBANs in logs and audit, data subject erasure, consent for `ENHANCED` and a trusted contact |
| Deployment | On-prem or the bank's private cloud (DORA) | Container images (the core and guard each have a Dockerfile); a Helm chart is not in the current version |
| Rollout | No risk to customers | A new installation starts in SHADOW, switching to LIVE is `PUT /v1/settings/mode`; a new model goes out only after approval and promotion, the configuration is checked with `dry_run` and simulation; rollback of a release or a configuration version with one command. SHADOW per segment and CHALLENGER on live payments are not in the current version |
| Observability | Metrics, traces, logs | OpenTelemetry (not in the current version); now `GET /v1/monitoring` and `/v1/monitoring/timeseries`: the share of each decision against budget, score distribution, feature drift, label delay, readiness |
| Reproducibility | Any decision can be repeated | The log holds the snapshot of features and facts + versions of the models and the decision configuration; each model records the dataset version it was trained on |
| Training | Does not interfere with decisions | A background thread of the core, one training run at a time (a separate worker in the target design); a model enters the decision path only after approval and promotion and is swapped in memory without a restart |

## Repository structure and stack

**One monorepo: a shared core in `packages/` (pure logic without network or databases), thin services in `services/`, interfaces in `apps/`.** A service only connects the core to input and output, so the same logic works in production, in a backtest and in tests.

The current layout is simpler:

```text
Trust_Issues/
├─ contracts/schemas/         # JSON Schema of artifacts (generated from ti.contracts: ti contracts export)
├─ src/ti/                    # the core: one package, isolated modules
│  ├─ contracts/              # pydantic models of artifacts, the API and store protocols; shared import for all
│  ├─ sources/                # bank/ (bank export source); generator/ is a stub
│  ├─ datasets/ features/ training/ models/ decision/ registry/ mule/
│  ├─ watchlist/ monitoring/ audit/ settings/ storage/   # storage: files or Postgres
│  ├─ api/                    # assembly layer: pipeline.py, service.py, routes/<area>.py
│  └─ cli.py                  # ti … commands
├─ guard/                     # reference integration: its own uv project, imports only ti.contracts from the core
├─ datalab/                   # its own uv project: synthetic data generator, calibration, dataset adapters, evaluation bench
├─ tests/                     # module tests on samples in tests/fixtures/, end-to-end over HTTP
├─ e2e/                       # end-to-end scenario: the core and guard through their APIs
├─ docs/                      # detailed documentation and specifications
└─ Dockerfile
```

Isolation rule: a core module imports only `ti.contracts` and its own package; only `ti.api` and `ti.cli` connect modules. `tests/test_isolation.py` checks this.

Target layout (not in the current version):

```text
trust-issues/
├─ contracts/                 # the single source of contracts
│  ├─ openapi.yaml
│  ├─ asyncapi.yaml
│  └─ schemas/                # JSON Schema of events, entities and upload files
├─ packages/                  # the core, no I/O
│  ├─ domain/                 # models from contracts (generated)
│  ├─ features/               # feature registry and definitions, point-in-time computation
│  ├─ models/                 # wrapper over boosting, TreeSHAP → reason codes
│  ├─ decision/               # decision layer: thresholds, materiality, watchlist, threshold fitting
│  ├─ actions/                # action catalogue
│  └─ reasons/                # reason catalogue and text templates
├─ services/                  # thin wrappers over the core
│  ├─ gateway/
│  ├─ decision/               # FastAPI: /v1/serving/decisions
│  ├─ datasets/               # /v1/training/datasets, /v1/serving/datasets, /v1/serving/labels, event stream entry, checks, raw store
│  ├─ ingestion/              # adapters: iso20022/, bank exports → write to datasets
│  ├─ feature_pipeline/       # topic consumers → Redis + offline
│  ├─ training/               # training worker: sample, 3 → 1 → 2, checks, report
│  ├─ registry/               # /v1/training/models: statuses, approval, rollback
│  ├─ monitoring/             # drift, label delay
│  ├─ graph/
│  ├─ mule_detector/
│  ├─ cases/
│  ├─ intervention/
│  ├─ notification/           # webhooks, SMS, Telegram
│  ├─ explainer/
│  ├─ config/                 # /v1/settings/decision-config, simulation
│  ├─ audit/
│  └─ evaluation/             # backtest on the offline store
├─ apps/
│  ├─ console/                # Analyst Console (React)
│  └─ sdk-web/                # screens for the bank's application
├─ config/decision/           # starting decision configuration (YAML)
├─ data/generator/            # synthetic generator with a fixed seed; writes through /v1/training/datasets and /v1/serving/datasets
├─ deploy/
│  ├─ docker-compose.yml
│  └─ helm/
└─ tests/                     # contract, scenario ("Despina", "Andreas"), load tests
```

Dependency rules: `services/*` depend on `packages/*` but not on each other; `packages/*` import nothing from services and do no I/O. This can be checked with an import linter.

### Isolated modules

Each module below works and is tested without the others. Modules exchange only artifacts with a schema version and do not read other modules' stores or code. So a fix inside a module does not touch its neighbours as long as its input and output do not change.

| Module | Input | Output | Run separately |
| --- | --- | --- | --- |
| Sources: bank export (`sources`); the in-core generator is deferred (synthetic data comes from `datalab/`) | The bank's export endpoint | Files in the upload format, committed as a SERVING version | `ti sources bank init` |
| Upload (`datasets`) | Files, labels, payment outcomes | Dataset version and check report | `ti datasets commit` |
| Features (`features`) | Dataset version, a list of "subject + moment" | Feature table with `feature_set_version` | `ti features build` |
| Training (`training`) | Feature table and labels | Model package: `model.cbm`, `manifest.json` with the feature list, `report.json` | `ti train` |
| Model execution (`models`) | Model package and feature vector | Probability and three reasons | `ti models score` |
| Decision layer (`decision`) | Model scores, payment facts, decision configuration | Decision; when fitting, thresholds from budgets | `ti decide`, `ti thresholds fit` |
| Registry (`registry`) | Model packages, approval commands | The current release | `ti models list \| approve \| promote \| rollback` |
| Mules (`mule`) | Account feature table, model 3 package | `mule_score` column, alerts | through the API (`GET /v1/serving/mule-alerts`) |
| Watchlist, audit, settings (`watchlist`, `audit`, `settings`) | Stores from the assembly layer | Watchlist entries, audit log, settings catalogue and configuration changes | through the API |
| After the decision: intervention, cases (`guard`) | The core's decision response | Labels by the `/v1/serving/labels` contract, outcomes, watchlist | separate service |
| Monitoring | Decision log and labels | Summary, drift | `ti monitor` |
| Interfaces: console and Explainer are not in the current version | Only the HTTP API of guard | — | — |

Rules that keep isolation:

- **Six artifacts at the boundaries.** Dataset version, feature table, model package, decision configuration, decision log, labels. Each has a schema in `contracts/` (in the current version a pydantic model in `ti.contracts`) and a version number; currently the model package is schema 2.1, the decision log 1.5, the decision configuration 1.2, the dataset 1.4.
- **Compatibility is checked at load time.** A model package names its `feature_set_version`, the decision configuration names model versions. On a mismatch the module refuses to start rather than computing silently.
- **Artifact samples live in `tests/fixtures/`.** A small dataset, a feature table, a model package and a decision log. Each module's tests work on samples and do not start neighbours.
- **Model 1 does not know about model 3.** For it `mule_score` is an ordinary column of the feature table. Likewise the decision layer does not know which algorithm produced the score.
- **A change inside a module does not change the contract.** Changing an artifact schema is a separate action: a new schema version, updated samples and both modules at the boundary.
- **Assembly is a separate layer.** Now the core modules are connected in one FastAPI process (`ti.api`); in the target design, in separate services. The module code is the same either way.

| Layer | Stack | Why |
| --- | --- | --- |
| Core and services | Python 3.12, FastAPI, Pydantic v2, uv | Fast to write, ML libraries available; enough for tens of ms |
| Models | CatBoost, TreeSHAP | Models are light and stay in memory |
| Stream | Redpanda + aiokafka (not in the current version) | Kafka-compatible, one container |
| Stores | Parquet, DuckDB, files or PostgreSQL (psycopg 3, no ORM); Redis is not in the current version | Standard for bank infrastructure; DuckDB computes point-in-time features directly over Parquet |
| Graph | NetworkX (not in the current version) | Simplest to start with |
| UI | None in the current version; React + Vite and Cytoscape.js for the console (not in the current version) | A clear mule graph |
| LLM | A model approved by the bank (not in the current version) | Only for the Explainer, asynchronously |

## Current version and target product

**The current version builds the core, the decision path and the full training cycle for real; the rest are simplified versions of the same components with the same contracts.** The core is assembled into one process (a modular monolith): modules are connected as routers of one FastAPI application, training runs in a background thread, there is no bus. Raw data lives in Parquet on disk, point-in-time features are computed by DuckDB, online features are in process memory, the registry, configuration, decision log, watchlist and audit are files or Postgres, model packages are versioned folders. Applying decisions is the reference integration guard, a second service with its own store; the bank's application talks only to guard. Access is by three core API keys: read, data, admin. Splitting into services is a question of deployment, not code.

The full cycle: upload data → train → review the report and checks → approve and promote → see that decisions changed. There is no synthetic data generator in the core (deferred): the mechanics can be checked on the small sample `tests/fixtures/upload/`, where model quality is not checked; for realistic volumes the generator in `datalab/` produces data in the upload format.

| Component | In the current version | In the target product |
| --- | --- | --- |
| Core (features, models, decision layer) | Complete | The same |
| Decision Service | Complete; `/docs` is closed when keys are set | The same, HA |
| Ingestion | Bank export source (`ti.sources.bank`); synthetic generator and dataset adapters in `datalab/`; in-core generator deferred | Exports and a stream from bank systems, ISO 20022, the bank's Kafka |
| Event Bus | None; payment outcomes through `POST /v1/serving/payments/{payment_id}/outcome` | The bank's Kafka |
| Feature Pipeline | Online store in memory: built at startup, updated by decisions and outcomes | Scalable stream |
| Graph + Mule Detector | Account neighbourhood from the dataset (without NetworkX), daily account scoring, alerts | Graph database, stream + batch |
| Case Service + Console | guard: queue, case card, assignment, takeover; operator API without a UI | Console with graph and metrics, roles, SLA |
| Intervention + SDK | guard: states, deadlines, questions, "speed up the pause" request; the bank's application shows the screens | Web + iOS + Android SDK |
| Notification | None | Telegram bot for the trusted contact, SMS, push, webhooks |
| Explainer | None | A model approved by the bank |
| Config Service | `/v1/settings/…`: catalogue, change with `dry_run`, simulation, versions and rollback, SHADOW / LIVE mode | Editor in the console |
| Audit Log | Log with a hash chain, chain verification | WORM, export for a regulator |
| Evaluation | Training report and configuration simulation; the `datalab` evaluation bench on synthetic data | Backtest on the bank's history, comparison of models and configurations |
| Dataset Service | Parquet/CSV upload, `/v1/serving/labels`, checks with a report, versions on disk, data subject erasure | The bank's object storage, streaming intake |
| Training Service | Background thread: DuckDB, CatBoost, checks, report; started manually or by monitoring | Separate service |
| Model Registry | Files or Postgres, approval, whole release and rollback with the admin key, audit of releases | Roles, CHALLENGER on the bank's stream |
| Monitoring | Summary, drift of features and scores, label delay, time series, automatic training start | Alerts |
| Gateway | None | Yes |

Open decisions:

- [ ] On the bank's data, decide how many days to wait for a complaint before a HONEST label and how to treat PROBABLE\_FRAUD.
- [ ] Which session data (active call, remote access) can the bank actually provide from its application?
- [ ] Python or Go/Java for the Decision Service in production: decide after a load test; the core stays the specification either way.
- [ ] Retention of the log and the export format for a regulator: to be clarified with the bank's compliance.

* [ ] Friction budgets, analyst capacity and holdout size: the values are set by the bank.
* [ ] How many new labels start automatic training, and what tolerances apply to automatic checks and drift (starting values are in the retraining policy).
* [ ] Whether the bank has an internal fraud and AML dataset and in what form it can be uploaded.

Quality on synthetic data shows only that the cycle works and that the model agrees with the generator's assumptions. It says nothing about quality on real fraud. Models, budgets and thresholds are chosen on the bank's data: first training on its history, then shadow mode.
