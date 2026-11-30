# Modules and contracts of the core

This document describes how the core `ti` (`src/ti`) is split into modules: what each module owns,
what it may import, its public interface, and how the assembly layer connects them. It is written for
a reader of the code. Specifications are in [`docs/spec/`](spec/); running the service, the CLI and
the API are in [`docs/REFERENCE.md`](REFERENCE.md). If this document and the code of `ti.contracts`
disagree, the contracts code is authoritative.

Docstrings and service messages in the code are currently in Russian.

## General rules

1. **Imports.** A module imports only `ti.contracts` and its own package (plus third-party libraries
   from `pyproject.toml`). `tests/test_isolation.py` checks this; it discovers the packages under
   `src/ti/*` by itself. The assembly layer (`ti.cli`, `ti.api`, including `ti/api/pipeline.py`) is
   the only place where modules meet.
2. **Contracts.** Everything shared between modules is defined in `ti.contracts`
   (`src/ti/contracts/**`) and exported as JSON Schema to `contracts/schemas/**`. The tests
   `tests/test_contracts.py` and `tests/test_isolation.py` and the samples in `tests/fixtures/**`
   pin them down. A module may define its own classes and files inside its package.
3. **Public interface.** The signatures exported from `src/ti/<module>/__init__.py` are the contract
   with the assembly layer: names, parameters, types and return values. The implementation may be
   spread over the package's files; `__init__.py` re-exports the names. The docstring of each public
   function is its specification.
4. **Tests.** `tests/<module>/test_*.py`, on the samples in `tests/fixtures/` (or on data created in
   `tmp_path`), without running neighbouring modules. `uv run pytest` runs the whole suite.
5. **Storage.** A module writes only to its own folders (table below) and only to paths passed to it
   as arguments. Modules do not read `TI_DATA_DIR` or other environment variables: the assembly layer
   reads them (`ti.api.pipeline.Settings.from_env`).
6. **Compatibility.** Artifacts are read only through the `ti.contracts` functions (`read_*`), which
   check `schema_version`. A model package and a feature table are matched by
   `feature_set_version`; a decision config is matched to model versions by `check_config_models`.
   On a mismatch the result is `ContractMismatch`, never a silent computation.

### Shared conventions

| Topic | Rule | Where in the code |
| --- | --- | --- |
| Time | UTC, aware `datetime`; in Parquet `timestamp[us, tz=UTC]` | `ti.contracts.entities` |
| Missing value | number/bool: `NaN`, category: `None`; "unknown" ≠ "no" | `ti.contracts.features` |
| Boolean features | float64 `0.0 / 1.0 / NaN` | `FeatureKind.BOOL` |
| Categories for CatBoost | `None` → `CAT_MISSING` (`"__NA__"`), strings | training, models |
| IBAN | a dataset holds only `hash_iban(iban, key)` (`ih_` + 32 hex) and the derived `*_country`, `*_bank_code` (`iban_bank_code` → `CY:002`). The key is the argument `iban_hash_key: bytes`; its fingerprint is in `DatasetManifest.iban_key_fingerprint` | `ti.contracts.entities` |
| Identifiers | `ds_NNNN`, `up_NNNN`, `ft_NNNN`, `dc-NNNN`, `tr_NNNN`, models `<name>-NNNN` (`fraud-0003`); `paths.next_id(parent, prefix, suffix)` | `ti.contracts.paths` |
| Version in the response | `Decision.model_version = format_model_version(models, config_version)` → `fraud-0003+scam_type-0003+mule-0003@dc-0007` | `ti.contracts.decision_api` |
| Order of actions | `PaymentAction.rank`, `.at_least()`, `PaymentAction.max(...)`; the same for `AccountAction` | `ti.contracts.enums` |
| Personas | `DEMO_PERSONAS` (`cust_maria`, `cust_andreas`, `cust_student_mule` and their accounts), `MARIA_SAVINGS_ACCOUNT_ID`; the control cases refer to them | `ti.contracts.service` |
| Label at a moment | `effective_labels(rows, cutoff)`: the row with the latest `known_at` | `ti.contracts.artifacts` |
| Reason text | `render_reason_text(code, features)` | `ti.contracts.reasons` |

## Six artifacts

| Artifact | Model | Files | Written by | Read by |
| --- | --- | --- | --- | --- |
| Dataset version | `DatasetManifest` (+ `ValidationReport`), entities by `stored_spec(entity)` | `data/datasets/<ds>/{manifest.json, <entity>.parquet, labels.parquet, control_cases.json}` | datasets | features, assembly layer |
| Feature table | `FeatureTableManifest` | `data/features/<ft>/{manifest.json, data.parquet}` | features, training (`mule_oof_scores`), mule (`score_accounts`) | training, models, decision, mule |
| Model package | `ModelPackageManifest`, `TrainingReport` | `data/models/<name>-NNNN/{model.cbm, manifest.json, report.json}` | training (the assembly layer adds only `control_cases` and `decision_config_version` to `report.json`) | models, registry (report), assembly layer |
| Decision config | `DecisionConfig` | `data/config/decision/<dc>.json` | assembly layer (result of `decision.fit_thresholds` / `default_config`) | decision, mule (`account_policy`), monitoring |
| Decision log | `DecisionRecord` | `data/decisions/<YYYY-MM-DD>.jsonl` | assembly layer (result of `decision.decide`) | monitoring |
| Labels | `LabelRow` | the `labels` entity in a dataset; store `data/labels/labels_NNNN.parquet` | the upload source, datasets | features, monitoring, mule |

Upload entities are defined by `ENTITY_SPECS` (upload form, IBAN in clear text) and
`stored_spec(entity)` (the form inside a dataset). The differences from the tables in
[`data-spec.md`](spec/data-spec.md) are listed in "Upload contract compared with data-spec.md" below.

With `TI_DATABASE_URL` set, the registry, decision configs, decision log and training runs live in
Postgres instead of these files (see `ti.storage`).

## Assembly chain

The code is in `src/ti/api/pipeline.py`. Modules see only their arguments.

```
ti bootstrap <upload directory> [--force]             # = run_bootstrap
datasets.commit_directory(src_dir, …, TRAINING)       → ValidationReport (ds_NNNN, training)
datasets.commit_directory(src_dir, …, SERVING)        → ValidationReport (ds_NNNN, decision engine history)
features.build_feature_table(ds, ACCOUNT, …)          → account ft
features.build_feature_table(ds, PAYMENT, …)          → payment ft (payee/sender_mule_score = NaN)
registry.next_model_version(…, MULE)
training.train_mule(account ft, models/mule-N, …)     → model 3 package;  registry.register
training.mule_oof_scores(account ft, …)               → account ft + mule_score (out-of-fold by time)
features.attach_mule_scores(payment ft, oof ft, …)    → payment ft with mule
training.train_fraud(ft with mule, models/fraud-N, …) → model 1 package;  registry.register
training.train_scam_type(ft with mule, …)             → model 2 package;  registry.register
models.load_model(fraud) + models.score_feature_table(ft with mule)  → payment_id, probability
decision.fit_thresholds(ft with mule, scores, base_config, models=…, version=dc-N) → DecisionConfig (DRAFT)
  # base_config = the active config (everything a person sets is inherited; only thresholds are fitted);
  # if there is no active config (first training): decision.default_config
registry.attach_decision_config(each version, dc-N)
run_control_cases: DecisionEngine.build(as_of = ControlCaseSet.as_of) → decision.check_control_case(case, record, cfg)
  → results (decision, score, threshold, segment, decision_config_version; package schema 2.1) in report.json
  of all three packages; TrainingRun.warnings, timings_s
pipeline.refresh_release_draft (in run_approve): if the active config changed after training →
  a new draft from it (run_fit_thresholds) and the control cases recomputed in the three model reports
registry.approve(version, report[, force]) → registry.promote(version, check=…)
  # promote/rollback act on the whole release: three models of one run + their dc-N, in one registry transaction;
  # check builds the release's DecisionEngine before writing: if it fails → ReleaseNotLoadable (HTTP 409, CLI exit code 1)
  # blocking failures (checks, control cases) → refused; force → ModelEntry.forced_approval + history FORCED

DecisionEngine.load (service start, after promote/rollback/PUT config):
  release exists → from_registry: history = pipeline.serving_dataset_id = datasets.current_dataset(
    purposes=(SERVING,)) (SERVING versions only + labels + data/events); no SERVING versions (or another
    IBAN key) → empty history (features.empty_online_store: decisions as for customers without history);
    training/thresholds/monitoring use pipeline.current_dataset_id (TRAINING only). The contours are independent.
    A new SERVING version (commit through the API → Service.after_commit at once; CLI → reconciliation every 15 s)
    rebuilds the engine without retraining
  no release, or it does not load → NotReady (NO_RELEASE / LOAD_FAILED): no engine, decisions and /answers →
    HTTP 503 not_ready, nothing in the log; the rest of the service works. There is no "rules only" mode.
    Service reconciles the release with the registry every 15 s (changed by another instance → rebuild in the background);
    if loading failed, it retries at most once every 5 min; readiness → state service.readiness + audit event readiness
DecisionEngine.build / from_registry:
  features.build_online_store(ds, iban_hash_key, as_of)
  grid = features.mule_grid_moment(as_of or now)                       # midnight UTC
  features.build_feature_table(ds, ACCOUNT, tmp, as_of=grid) → mule.score_accounts(…, mule_runner) → mule.latest_scores
  store.load_mule_scores(scores, as_of=grid)        # a score is valid for t in [grid, grid + 24 h)
DecisionEngine.decide(request):
  if mule_grid_moment(clock()) is newer than the loaded grid → recompute model 3 scores in a background thread
    (one at a time; decisions do not wait; until done, the previous scores while in their window, otherwise NaN;
    on error, retry no sooner than 10 minutes later)
  repeated payment_id → the earlier record (DecisionMemory), no log write
  snapshot = store.snapshot(request)
  fraud, scam = runners[...].predict(snapshot.features)    # not called if facts.is_own_account
    # model error → NotReady(MODEL_FAILED) → 503, no log write (never a silent ALLOW by rules)
  record = decision.decide(request, snapshot, fraud, scam, config)
  record = redact_decision_record(record, key)               # no clear IBAN in the log
  append_decision_records(log_dir, [record]); store.record_decision(request, applied_decision(decision))
    # the history follows applied_action: ALLOW / WARN and everything in SHADOW enter the history at once (as ALLOW);
    # CHALLENGE / COOLING_OFF / HOLD in LIVE wait for the outcome
DecisionEngine.record_outcome(payment_id, EXECUTED | CANCELLED | REJECTED, occurred_at):
  datasets.append_events(data/events, sessions + payments)  # payment-order row with outcome, stored form
    # known_at by applied_action: ALLOW / WARN and SHADOW → requested_at; stopped payments → occurred_at
    # models not loaded → the outcome is written only to the events (there is no online store)
  EXECUTED → store.confirm_execution(payment_id, executed_at=known_at, request=…)
  CANCELLED / REJECTED → store.cancel_payment(payment_id)   # offline these outcomes are excluded (EXCLUDED_OUTCOMES)
  the same outcome again → writes nothing; a different outcome → OutcomeConflict (409)

run_monitor: read_decision_log + read_labels → monitoring.summarize(records, labels, config)
```

## Modules

### sources/generator: placeholder

`ti.sources.generator.generate` is a stub that raises `NotImplementedError`; there is no
`ti generate` command. Data enters the core only through uploads (`ti bootstrap <dir>`,
`POST /v1/training/datasets` and `/v1/serving/datasets`). Synthetic data in the upload format is
produced by [`datalab/`](../datalab/README.md); the mechanics are tested on the sample in
`tests/fixtures/`. `paths.generated_root` and `GenerationSummary` remain in the contracts.

- **Signature:** `generate(out_dir: Path, *, customers: int = 2000, seed: int = 42, history_days: int = 180, eval_days: int = 45, eval_end: datetime = EVAL_END_DEFAULT) -> GenerationSummary`.
- **Intended output:** a deterministic dataset in the upload form following `data-spec.md`
  ("Synthetic dataset": personas, scenarios, false positives, invariants), labels and three control
  cases; `out_dir/<entity>.parquet` for customers, accounts, devices, sessions, payees, transactions,
  payments, labels via `write_entity(..., stored=False)`; `out_dir/control_cases.json` via
  `write_control_cases`. HONEST labels are not written (datasets does the maturation).
- **Personas the control cases rely on** (any generator, including `datalab`, must provide them):
  ids from `DEMO_PERSONAS`. The student mule's account is opened 9 days before Despina's payment
  (`cust_maria`), with only 2 small inbound payments (≤ €300) before it and no device change.
  Despina has exactly 5 payees in 180 days (3 utilities + 2 pharmacies, ≤ €300) and savings of
  €50–60k on `MARIA_SAVINGS_ACCOUNT_ID`. Andreas is `customer_type=RETAIL`, `SELF_EMPLOYED` (as in
  data-spec.md), with regular suppliers. The "new IBAN" control case has an amount of €1,000 or more
  (the RETAIL materiality threshold). `PaymentRequest` in the cases must refer to existing
  `customer_id`, `debtor_account_id`, `device_id`.
- **Files:** `src/ti/sources/generator/**`, `tests/generator/**`.

### datasets: intake, checks, versions

- **Owns:** uploads per contour (`POST /v1/training/datasets` | `/v1/serving/datasets`,
  `PUT …/files/{entity}`, `POST …/commit`), all checks from `data-spec.md` ("Checks at commit"), IBAN
  hashing, label maturation, the label store behind `POST /v1/serving/labels`, immutable dataset
  versions.
- **Public interface:**
  - `create_upload(uploads_root: Path, purpose=TRAINING) -> str` (SERVING → `purpose.json` in the upload), `upload_purpose(upload_dir) -> DatasetPurpose`
  - `put_entity_file(upload_dir: Path, entity: str, source: Path | bytes, *, fmt: Literal["parquet", "csv"] | None = None) -> Path`
  - `put_control_cases(upload_dir: Path, source: Path | bytes) -> Path`
  - `validate_upload(upload_dir: Path, *, iban_hash_key: bytes) -> ValidationReport`. Dataset schema 1.4: `transactions.counterparty_iban`/`counterparty_name`/`payment_type`, `accounts.iban` and (since 1.4) `transactions.balance_after` (and their hashes in the stored form) are required columns whose values may be empty in both contours (warning `null_share`); `AccountType.CARD`. In features, an empty counterparty joins with nothing and an empty `payment_type` is not a transfer (`features.sql.out_all_sql`)
  - `commit_upload(upload_dir: Path, datasets_root: Path, *, iban_hash_key: bytes, labels_store_dir: Path | None = None, source: str | None = None, maturation_days: int = 30, now: datetime | None = None, progress: CommitProgressCallback | None = None, purpose: DatasetPurpose | None = None) -> ValidationReport`. On error it raises `DatasetRejected(report)`. `progress` receives `CommitProgress` (phase, entity, entities and rows done). `purpose` (None means: from the upload) → `DatasetManifest.purpose`. The contours are independent: the same `customer_id`/`account_id` may be in TRAINING and SERVING; a repeat within one contour is an update
  - `upload_files(upload_dir)`, `dataset_files(dataset_dir) -> dict[str, UploadedFile]` (size, rows), `read_upload_report(upload_dir) -> ValidationReport | None`
  - `commit_directory(src_dir: Path, uploads_root: Path, datasets_root: Path, *, iban_hash_key: bytes, labels_store_dir: Path | None = None, source: str | None = None, purpose: DatasetPurpose = TRAINING) -> ValidationReport`
  - `append_labels(labels_store_dir: Path, rows: Sequence[LabelRow]) -> Path`
  - `list_datasets(datasets_root: Path) -> list[DatasetManifest]`, `latest_dataset(datasets_root: Path) -> DatasetManifest | None`, `base_datasets(datasets_root, purposes=None)` (uploaded versions without `merge:`), `latest_per_source`
  - `append_events(...)`: the event stream
  - `current_dataset(..., purposes=(TRAINING,))`: the "current dataset". The versions of the selected purposes [+ labels + events, if passed] → an ordinary version `ds_NNNN` with source `merge:…`; with a SERVING part it has purpose=SERVING and cannot be trained on. `pipeline.current_dataset_id` (training) uses only TRAINING versions, without the label and event stores; `pipeline.serving_dataset_id` (engine history) uses SERVING + both stores. A commit through the pipeline does not mix stored labels into the version
  - class `DatasetRejected(Exception)` with the field `report`
- **Serving data and training.** Retraining is a human decision on reviewed data: nothing flows
  from serving to training automatically. The transfer path is `ti datasets export-serving <dir>`
  or `POST /v1/training/harvests` (`ti.api.serving_export`: history + holdout mark; labels by the
  feedback rules of `ti.api.feedback`) → review → `ti datasets commit <dir>`. Automatic training
  counts "new labels" only in TRAINING versions committed after the release was trained
  (`routes/monitoring.new_training_labels`); harvested labels count once committed.
- **Reads:** upload files (upload form), `data/labels/*.parquet`.
- **Writes:** `data/uploads/<up>/` (after a successful commit only `report.json`), `data/datasets/<ds>/`
  (stored form, `labels.parquet` via `write_labels`, `control_cases.json` without clear IBAN via
  `redact_control_cases` with the version's key, `manifest.json`), `data/labels/labels_NNNN.parquet`,
  `data/events/<entity>/events_NNNN.parquet` (`append_events`; the assembly layer writes payment
  outcomes here).
- **Samples:** `tests/fixtures/upload/` is a valid upload; its commit with the key from
  `fixture_info.json` gives data equivalent to `tests/fixtures/data/datasets/ds_0001/` (same columns
  and entity rows; labels with maturation).
- **Files:** `src/ti/datasets/**`, `tests/datasets/**`.

### features: point-in-time features and online snapshots

- **Owns:** computing every feature in the registry (`PAYMENT_FEATURES`, `ACCOUNT_FEATURES`, defined
  in `src/ti/features/definitions.py`) and the facts `PaymentFacts` strictly by `known_at <= as_of`
  (DuckDB over Parquet); the service columns of the account table `ACCOUNT_SIGNAL_COLUMNS`
  (`reported_fraud_count` in `extra_columns`: not a model feature, since fs-1.2); joining labels;
  filling `mule_score`; the in-memory `OnlineStore` with the same computation.
- **Public interface:**
  - `build_feature_table(dataset_dir: Path, subject: SubjectType, out_root: Path, *, as_of: datetime | None = None, with_labels: bool = True) -> FeatureTableManifest`
  - `attach_mule_scores(payment_table_dir: Path, scored_account_table_dir: Path, out_root: Path) -> FeatureTableManifest`
  - `build_online_store(dataset_dir: Path, *, iban_hash_key: bytes, as_of: datetime | None = None) -> OnlineStore`, `empty_online_store(...)`
  - `mule_grid_moment(t)`: the midnight UTC grid for mule scores
  - class `InMemoryOnlineStore`: implementation of the `ti.contracts.OnlineStore` protocol (`snapshot`, `record_decision`, `confirm_execution`, `cancel_payment`, `load_mule_scores`, `add_labels`, attribute `feature_set_version`); beyond the protocol: `pending_payments`, `mule_score_at`, `drop_mule_scores_before`. A request may come with a clear `creditor_iban` or with `creditor_iban_hash` and derived fields (`LoggedPaymentRequest`: the log, control cases of a dataset version)
  - `RECORD_IMMEDIATELY`
- **Payment order and transaction pair** (`payments.transaction_id`) enters the history as one row:
  the side that became known first (on equal `known_at`, the payment order). `dormant_then_active`
  takes the account's previous transaction only among those visible at the snapshot moment
  (`tests/features/test_late_known_leaks.py` covers both points).
- **Payee and device familiarity (fs-1.3)** come from the payment history, not from the payee or
  device record: `payee_is_new` = no earlier accepted payment to the IBAN and no payee record older
  than `PAYEE_RECORD_ESTABLISHED_DAYS` (7); `payee_prior_payments_180d`,
  `days_since_first_payment_to_payee` count accepted payments only (`EXCLUDED_OUTCOMES`: cancelled
  and rejected never make a payee familiar). `device_age_hours` is from the earliest of
  `Device.first_seen_at` and the customer's earlier payments or bookings from the device
  (`payments.device_id`, `transactions.device_id`). Online, ALLOW / WARN enter the history at once;
  CHALLENGE or stronger only after `confirm_execution` (`tests/features/test_payee_familiarity.py`,
  including offline/online parity).
- **Reads:** a dataset version; the scored account table (for `attach_mule_scores`).
- **Writes:** `<out_root>/<ft_NNNN>/` via `write_feature_table`.
- **Table columns:** PAYMENT = `PAYMENT_KEY_COLUMNS` + `fact_columns()` + `feature_names(PAYMENT)` +
  `PAYMENT_LABEL_COLUMNS`; ACCOUNT = `ACCOUNT_KEY_COLUMNS` + `feature_names(ACCOUNT)` +
  `ACCOUNT_LABEL_COLUMNS`. Without labels (`with_labels=False`) `label_columns=[]`. Fact rows come from
  `payment_facts_to_row`.
- **Facts:** `payee_on_watchlist`: the payee IBAN (an account at the bank) has an active MULE label
  at the payment time; `payee_established`: the customer paid this IBAN before its first MULE
  label or alert; `is_own_account`: the payee is an account of the same customer (or
  `Payee.is_own_account`).
- **Features absent from the data** (`contact_change_days`, `hops_to_known_mule` when the graph
  query is absent, SDK fields) are NaN. Payee aggregates from the file (`payments_count` and the like)
  are a snapshot; point-in-time features do not use them and compute from `transactions`/`payments`.
- **Samples:** `ds_0001`, tables `ft_0001`…`ft_0004` are the reference shape (feature values in the
  samples are random; check only the schema against them).
- **Files:** `src/ti/features/**`, `tests/features/**`.

### training: training 3 → 1 → 2

- **Owns:** time-based split, CatBoost, automatic checks, `report.json`; out-of-fold `mule_score`
  for model 1.
- **Public interface:**
  - `train_mule(account_table_dir: Path, package_dir: Path, *, version: str, training_run_id: str | None = None, params: TrainingParams | None = None, champion_package_dir: Path | None = None) -> ModelPackageManifest`
  - `mule_oof_scores(account_table_dir: Path, out_root: Path, *, params: TrainingParams | None = None) -> FeatureTableManifest`
  - `train_fraud(payment_table_dir: Path, package_dir: Path, *, version: str, training_run_id: str | None = None, params: TrainingParams | None = None, champion_package_dir: Path | None = None) -> ModelPackageManifest`
  - `train_scam_type(...)`: the same signature as `train_fraud`
  - all four take an optional `progress: FitProgressCallback` (CatBoost iterations "N of M", phases `fit`, `oof k/n`, `without:<feature>`); the module does not record progress itself
  - `evaluate_scores`, `TrainingDataError`
- **Reads:** feature tables; the current CHAMPION package (`champion_package_dir`) for comparison.
- **Writes:** the whole model package (`write_model_manifest`, `write_training_report`, `model.cbm`
  at `model_file_path`); the scored account table in `<out_root>/<ft_NNNN>/`.
- **Targets:** model 3: `label` MULE=1 / NOT_MULE=0; model 1: FRAUD=1, HONEST=0 (PROBABLE_FRAUD
  according to `params.include_probable_fraud`); model 2: FRAUD with `scam_type`, the classes are all
  `ScamType` values.
- **Score:** the raw CatBoost probability (`predict_proba`: Logloss → P(1), MultiClass → softmax);
  there is no separate post-processing step. `report.reliability_curve` and `reliability_error` (ECE
  on test) are informational, not a check.
- **Little data.** A class missing from part of the split, an empty validation set, or missing
  classes for model 2: training proceeds, and the reasons go to `report.json.notes` and
  `TrainingRun.warnings`. If a model has only one class in all the data, it cannot be trained: the run
  is `FAILED` with `TrainingDataError` and the reason text.
- **Samples:** `ft_0002` (accounts), `ft_0004` (payments with mule); the ready packages
  `models/*-0001` are the reference shape.
- **Files:** `src/ti/training/**`, `tests/training/**`.

### models: execution

- **Owns:** loading a package, `predict` (raw CatBoost probability; binary P(1) capped at
  1 − 1e-6), TreeSHAP → three reasons, batch scoring of a table. A package with another MAJOR schema
  version (1.x) → `ContractMismatch`.
- **Public interface:**
  - `load_model(package_dir: Path, *, expected_feature_set_version: str = FEATURE_SET_VERSION) -> ModelRunner`
  - `score_feature_table(model: ModelRunner, table_dir: Path) -> pd.DataFrame`: `key_columns` + `probability` (BINARY) or `proba_<class>` + `top_class` (MULTICLASS)
  - `contributions_to_reasons(contributions: Mapping[str, float], subject: SubjectType, features: FeatureVector | None = None, *, top_k: int = 3) -> list[Reason]`:
    a code is kept only if its fact holds (`FACTS`; for example NEW\_DEVICE\_24H needs
    `device_age_hours` < 24, `device_is_trusted` no longer triggers it); an empty value counts only
    where `INFORMATIVE_MISSING` allows it (empty `minutes_since_payee_added` or
    `days_since_first_payment_to_payee` with `payee_is_new` = 1 → NEW\_PAYEE). The list can be empty
    even when the action is above ALLOW.
  - class `CatBoostModelRunner`: implementation of the `ti.contracts.ModelRunner` protocol
- **Reads:** a model package, a feature table.
- **Writes:** nothing.
- **Samples:** `models/mule-0001`, `fraud-0001`, `scam_type-0001` (real CatBoost files) and
  `ft_0002`, `ft_0004`.
- **Files:** `src/ti/models/**`, `tests/models/**`.

### decision: the decision layer

- **Owns:** rules and thresholds (the order is in the package docstring), holdout, question flows,
  customer answers, fitting thresholds from budgets, simulation, checking control cases, the starting
  config. Threshold fitting: the base is payments without a complaint (`HONEST`); the effective
  budget for CHALLENGE+ / COOLING_OFF+ is the budget + `budgets.expected_unreported_fraud_share`,
  capped at 1; HOLD has no adjustment; lower bounds come from `threshold_fit`; small segments use a
  shared fit; the report is `ThresholdFitSegment.levels` / `threshold_source` / `budget`.
- **Public interface:**
  - `default_config(models: ModelVersions, *, version: str, created_at: datetime | None = None) -> DecisionConfig`
  - `select_segment(config: DecisionConfig, facts: PaymentFacts) -> SegmentPolicy`
  - `threshold_action(segment: SegmentPolicy, risk_score: float) -> PaymentAction`
  - `is_holdout(payment_id: str, holdout_share: float) -> bool`
  - `decide(request: PaymentRequest, snapshot: OnlineSnapshot, fraud: Prediction | None, scam_type: Prediction | None, config: DecisionConfig, *, decision_id: str | None = None, now: datetime | None = None) -> DecisionRecord`
  - `apply_challenge_answers(record: DecisionRecord, answers: Sequence[ChallengeAnswer], config: DecisionConfig, *, now: datetime | None = None) -> DecisionRecord`
  - `fit_thresholds(payment_table_dir: Path, fraud_scores: pd.DataFrame, base_config: DecisionConfig, *, models: ModelVersions, version: str, now: datetime | None = None) -> DecisionConfig`
  - `simulate(payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig) -> ThresholdFitReport`; also `simulate_detailed` (before/after per segment, used by settings dry runs)
  - `check_control_case(case: ControlCase, record: DecisionRecord, config: DecisionConfig | None = None) -> ControlCaseResult`; with `config` it fills `threshold`
  - `log_decision`
- **Reads:** the payment feature table (columns `fact_*`, `label`, `as_of`), the config (as an object).
- **Writes:** nothing (returns objects; the assembly layer writes to disk).
- **Samples:** `config/decision/dc-0001.json` (reference config and question flows from the system
  design), `decisions/*.jsonl` (reference `DecisionRecord`), `ft_0004`.
- **Files:** `src/ti/decision/**`, `tests/decision/**`.

### registry: the model registry

- **Owns:** the registry state (`data/registry/registry.json` or Postgres), the statuses
  CANDIDATE → CHALLENGER → CHAMPION → RETIRED, the link "model + draft thresholds", rollback, the
  action history.
- **Public interface** (every function accepts `registry_path: Path | RegistryStore`; class
  `registry.Registry`; the assembly layer passes `storage(s).registry`):
  - `load_state(registry_path) -> RegistryState`, `save_state`
  - `next_model_version(registry_path, models_root: Path, name: ModelName) -> str`
  - `register(registry_path, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry`
  - `attach_decision_config(registry_path, version: str, decision_config_version: str, *, actor: str = "system") -> ModelEntry`
  - `list_models(registry_path, name: ModelName | None = None) -> list[ModelEntry]`
  - `get_entry(registry_path, version: str) -> ModelEntry`
  - `approve(registry_path, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = "") -> ModelEntry`
  - `set_active_decision_config(registry_path, decision_config_version: str, *, actor: str) -> RegistryState`
  - `champion(registry_path, name: ModelName) -> ModelEntry | None`
  - `promote(registry_path, version: str, *, actor: str, check=None) -> ModelEntry`: the whole release, i.e. the three models of the run of `version` and their config; `check(ActiveRelease)` is called before writing, and an exception cancels the transaction
  - `rollback(registry_path, name: ModelName, *, actor: str, check=None) -> ModelEntry`: rolls the whole release back to the previous one
  - `active_release(registry_path) -> ActiveRelease`
  - `release_versions(registry_path, training_run_id: str) -> ModelVersions`
  - class `RegistryError(Exception)`
- **Reads:** the package's `manifest.json` (at register), `TrainingReport` (as an argument).
- **Writes:** only the registry state (`registry.json` via `write_json`, format `RegistryState`, or
  the `RegistryStore`).
- **Samples:** `registry/registry.json` (three CHAMPIONs, `dc-0001` active), packages `models/*-0001`.
- **Files:** `src/ti/registry/**`, `tests/registry/**`.

### mule: account scoring and alerts

- **Owns:** `mule_score` over the account table, the `AccountAction` ladder, analyst alerts with
  repeat suppression. After a dismissal, suppression is lifted by a rise in `reported_fraud_count` (a
  service column, not a feature) or in `shared_device_clients`.
- **Public interface:**
  - `score_accounts(account_table_dir: Path, model: ModelRunner, out_root: Path) -> FeatureTableManifest`
  - `latest_scores(scored_table_dir: Path) -> dict[str, float]`
  - `recommend_action(mule_score: float, policy: AccountPolicy) -> AccountAction | None`
  - `build_alerts(scored_table_dir: Path, policy: AccountPolicy, *, model: ModelRunner, existing: Sequence[MuleAlert] = (), labels: Sequence[LabelRow] = (), now: datetime | None = None) -> list[MuleAlert]`
  - `read_alerts(path: Path) -> list[MuleAlert]`, `append_alerts(path: Path, alerts: Sequence[MuleAlert]) -> int`
  - `last_dismissal`
- **Reads:** the account feature table; model 3 as a `ModelRunner` object (tests use their own simple
  fake implementing the protocol; the module does not import `ti.models`).
- **Writes:** the scored account table in `<out_root>/<ft_NNNN>/`; `data/mule/alerts.jsonl` (path as
  an argument).
- **Alerts in the running service.** The live engine builds alerts at every account scoring
  (`pipeline.run_mule_alerts` → `mule/alerts.jsonl`); labels come from the engine history (SERVING) +
  the label store. NOT_MULE on an account suppresses alerts for `dismissed_suppress_days` (30): "no
  higher than MONITOR". In `GET /v1/serving/mule-alerts` an OPEN alert with a label after it is shown
  as DISMISSED (NOT_MULE) / CONFIRMED (MULE).
- **Samples:** `ft_0002`, `ft_0003` (reference scored table), `account_policy` in `dc-0001.json`.
- **Files:** `src/ti/mule/**`, `tests/mule/**`.

### monitoring: summary, drift and retraining triggers

- **Owns:** the summary over the decision log and labels; drift and the automatic training trigger.
- **Public interface:**
  - `summarize(records: Sequence[DecisionRecord], labels: Sequence[LabelRow] = (), config: DecisionConfig | None = None, *, now: datetime | None = None) -> MonitoringSummary`; also `final_records`, `label_delay_days`
  - `drift_report(records, reference, *, features, categorical, feature_set_version, labels, config, policy, new_labels_since, now) -> DriftReport`: feature PSI (the training table of the fraud release against `DecisionRecord.features` of recent decisions); scores (window against the previous window); label delay; action shares against the budget; without feature vectors, request fields and `missing_journal_fields`
  - `retrain_reasons(report, policy, quality=True)`, `due(last_check_at, policy, now)`, `count_new_labels`, `psi_numeric` / `psi_categorical` / `psi_from_counts`
  - types `RetrainPolicy`, `RetrainCheck`, `DriftReport`, `FeatureDrift`, `ScoreDrift`, `ActionShares`, `SegmentShare`
- **Reads:** objects (the assembly layer reads the log and labels with the contract functions).
- **Writes:** nothing. Service state keys `monitoring.retrain_policy`, `monitoring.state` are written
  by the routes.
- **Routes** (`src/ti/api/routes/monitoring.py`): `GET /v1/monitoring` (summary + `drift`, `retrain`;
  the check runs no more often than `check_interval_minutes`), `POST /v1/monitoring/check` (admin,
  forced), `GET`/`PUT /v1/settings/retraining-policy` (PUT is admin; fields of the body replace the
  current ones). A trigger → `Service.start_training(None, None)`. Drift starts training once per
  CHAMPION (unless that run is FAILED); labels are counted from the moment the release was trained
  or from the previous automatic start.
- **Samples:** `decisions/*.jsonl`, `datasets/ds_0001/labels.parquet`, `labels/`, `dc-0001.json`.
- **Files:** `src/ti/monitoring/**`, `tests/monitoring/**`.

### audit: audit log and subject erasure

- **Owns:** the hash-chained audit log (`AuditLog`: write, filtered query, `verify`); storage
  wrappers that write audit records on change (`AuditedRegistryStore`, `AuditedWatchlistStore`,
  `AuditedStateStore`, `AuditedDecisionLog`); subject erasure (`erase_subject`: collecting
  identifiers, a plan for `dry_run`, an audit record, execution by data owners via `Eraser`);
  pseudonymisation (`Pseudonymizer`, `Scrubber`).
- **Reads / writes:** only what the assembly layer passes: the `AuditStore` (`svc.storage.audit`),
  stores for the wrappers, the list of `Eraser`s. It opens no storage by itself.
- **Rules:** the audit log contains no personal data and no clear IBANs (a decision is its
  `decision_id` and action; an erased subject is an irreversible pseudonym). A failed audit write for
  an administrative action refuses the action (`AuditUnavailable` → 503 `audit_unavailable`); a
  failed audit write for a decision does not fail the decision. Events are listed in
  `ti.audit.EVENTS`.
- **Routes** (`src/ti/api/routes/audit.py`, admin key): `GET /v1/audit` (filters `event`, `subject`,
  `actor`, `since`, `until`; `cursor`/`limit`), `GET /v1/audit/verify` (hash chain, first damaged
  record), `POST /v1/serving/subjects/{customer_id}/erase[?dry_run=true]` (erase a customer; repeating
  is idempotent; models trained on the affected data are marked "needs retraining" in the service
  state).
- **Files:** `src/ti/audit/**`, `tests/audit/**`.

### storage: `ti.contracts.storage` and `ti.storage`

- **Protocols** (no implementation) in `ti.contracts`: `ServiceStateStore` (key → JSON),
  `RegistryStore` (`load`, `transaction`: the whole RegistryState, atomically; a nested call joins the
  same transaction), `DecisionConfigStore` (`next_version`, `add`, `get`, `versions`),
  `DecisionLogStore` (`append`, `get(decision_id)`, `by_payment(payment_id)`,
  `query(DecisionLogQuery, cursor, limit) → Page`), `TrainingRunStore` (+ `page(descending, cursor,
  limit)`), `WatchlistStore` (+ the model `WatchlistEntry`), `AuditStore` (+ `AuditEvent`; append
  only; the store checks that `prev_hash` = `hash` of the last record; the audit module computes the
  hashes). Errors: `NotFound` (a subclass of FileNotFoundError → HTTP 404), `StorageConflict` (→ 409).
  A page is `Page[T]` (`items`, `next_cursor`).
- **`ti.storage`** (imports only `ti.contracts`): `open_storage(data_root, database_url)` → `Storage`
  (fields `state`, `registry`, `decision_configs`, `decisions`, `training_runs`, `watchlist`, `audit`,
  `kind`); also `open_files`, `open_postgres`. `files` uses the file layout (`registry/registry.json`,
  `config/decision/*.json`, `decisions/<day>.jsonl`, `training_runs/*.json`,
  `state/service_state.json`, `watchlist/entries.json`, `audit/audit.jsonl`). `postgres` uses
  psycopg 3, a pool, and migrations `postgres.MIGRATIONS` applied on open (append only), no ORM.
  `copy_storage(src, dst)` moves data (`ti storage migrate`) and is repeatable.
- **Selection** is done by the assembly layer: `Settings.database_url` (`TI_DATABASE_URL`) →
  `pipeline.storage(s)` (one set per process). Datasets, feature tables and model packages stay files
  in `TI_DATA_DIR`. The assembly layer writes configs, the decision log and training runs through
  the stores.
- **Tests:** `tests/storage/test_contract.py`, one suite for both implementations; Postgres runs
  when `TI_TEST_DATABASE_URL` is set.

### watchlist

- **Owns** (imports only `ti.contracts`): `WatchlistAdd`, the body of `POST /v1/serving/watchlist`,
  with exactly one of `account_id` | `iban` (hashed on receipt, not stored) | `iban_hash` |
  `payment_id` | `decision_id` (the payee IBAN hash is taken from the decision log), plus `reference`,
  `source`, `reason`, `case_id`, `added_at`.
- **Public interface:** `add(store, body, …)` is idempotent: `entry_id` is derived from (subject,
  reference); an active entry → the existing one (`created=False`); a removed entry can be added
  again (new id). `reason` and `case_id` are kept in `WatchlistEntry.note` (`case_id_of`).
  `WatchlistIndex.match` matches an account at the bank, an IBAN hash, or "IBAN + reference"
  (reference is searched in `remittance_info`). `WatchlistCache` is the per-process index
  (`Service.watchlist`, reset after a write, TTL 15 s). Also `remove`, `iter_entries`,
  `resolve_subject`, `normalize_reference`, `AddResult`, `Alias`, `WatchlistError`.
- **The watchlist rule:** after the feature snapshot, `DecisionEngine` sets
  `facts.payee_on_watchlist` from the store entries (`pipeline.apply_watchlist`; a MULE label in the
  online store works as before). How long the payee has been known is unknown for a store entry →
  `payee_established=False` (HOLD). Offline (threshold fitting, simulation) store entries are not seen.
- **Routes:** `GET /v1/serving/watchlist` (read), `POST /v1/serving/watchlist` (data key, used by
  guard, or admin), `DELETE /v1/serving/watchlist/{entry_id}` (admin).
- **Files:** `src/ti/watchlist/**`, `tests/watchlist/**`.

### settings: the settings API

- Setting texts are the `description` of the fields of `DecisionConfig` and nested types
  (`ti.contracts.artifacts`), in the format `"<title> — <explanation>\n[en] <title> — <text>"`
  (`settings.split_description`). `tests/settings/test_settings.py` checks that every field has a
  description and that the catalogue covers all fields.
- **`ti.settings`** (imports only `ti.contracts`, stores nothing): `catalog(current, defaults, *,
  service_mode, retrain)` with sections `SECTION_IDS`. Each setting has `path`
  (`segments[retail_payment].budgets.challenge_or_above`), `pattern` (`segments[*]…`),
  `title`/`description` {ru, en}, `type`, `unit`, `allowed` (contract + limits `_meta.LIMITS`),
  `default`, `current`, `depends_on_models`/`model`, `editable`, `change` (method, route, key),
  `applies`. Also `help_text()`; `apply_changes(config, [Change(path, value)]) -> PatchResult`
  (`SettingsError.errors` = `{path, message, allowed, unit, value}`; consistency: the pause budget ≤
  the question budget, the threshold ladder does not soften upwards, question flows exist);
  `diff(before, after)`; `with_thresholds(config, fitted, segments)`; `section`, `check_config`,
  `flatten`, `parse_path`, `walk`.
- **`PATCH /v1/settings/decision-config`** (admin): body `{comment, changes: [{path, value}],
  base_version?, actor?}`; `segments[*]` means all segments. Budgets (including
  `budgets.expected_unreported_fraud_share`; except the marker `expected_unreported_fraud_source`) →
  thresholds of those segments from `decision.fit_thresholds` (as `ti thresholds fit`); manual
  thresholds are marked `manual_thresholds`; the `fit_report` of the new version comes from
  `decision.simulate`; writing goes through `pipeline.run_put_decision_config`. `dry_run=true`
  returns `changes` and `simulation` (`decision.simulate_detailed` before/after, `delta`) and writes
  nothing.
- **Version metadata** (who, why, whether manual) is in the service state:
  `decision_config.history` (version → metadata), `decision_config.activations` (rollbacks).
  `GET /v1/settings/decision-config/versions`, `POST …/versions/{v}/activate`
  (`registry.set_active_decision_config`; the version's models must match the CHAMPION, otherwise 409).
- **`ti.api.config_guard`** checks control cases before PUT / PATCH / activate:
  `check(settings, new_cfg, label=…)` runs `pipeline.run_control_cases` on the new and on the active
  config with the CHAMPION (SERVING history, no log write). The rule is about regressions: a case that
  passes now and fails with the new config → `enforce` → 409 `control_cases_failed` (field
  `control_cases`: cases with decision, risk_score, threshold, segment, before/after version).
  `force` + `reason` → detail `FORCED control_cases: …; reason` in the registry event `set_config`
  and in the audit log (`config` / `config_rollback`). No CHAMPION or no cases → `status=skipped`.
  The responses of PUT/PATCH/activate (and their `dry_run`) carry `control_cases`.
- **Files:** `src/ti/settings/**`, `tests/settings/**`.

### sources/bank: the bank base source

`src/ti/sources/bank` + `src/ti/api/routes/sources_bank.py`. The bank owns customer data; the core
pulls its export (`GET <TI_BANK_URL>/bank/export/manifest` and `/bank/export/files/{name}`, key
`TI_BANK_KEY`, sha256 of every file and a fingerprint of the whole export) → SERVING upload → commit
(`source = bank:<fingerprint>`). `POST /v1/serving/sources/bank/datasets` (data key; if the same
export is already loaded, `UNCHANGED` and no new version), `GET /v1/serving/sources/bank` (read),
`ti sources bank init`. At start, if the source is configured and there are no SERVING versions,
initialisation runs in the background (the `STARTUP` hook of the route module); while it runs,
`/readyz` returns 503 "customer history not loaded yet" and `history_init` appears in `/healthz` and
`/v1/status`. A bank failure does not bring the core down; retry on request.
`ti bootstrap --no-serving` loads only the training contour (the history then comes from the bank).

### api and cli: the assembly layer

- `src/ti/cli.py`: all commands (see [REFERENCE.md](REFERENCE.md#cli)); their bodies call
  `ti.api.pipeline`. Known errors print one line to stderr and exit with code 1; `ti bootstrap`
  stopped at approve exits with code 2.
- `src/ti/api/pipeline.py`: the chains above. `Settings`, `run_commit`, `upload_create/put/commit`,
  `run_append_labels`, `current_dataset_id` (TRAINING), `serving_dataset_id` (SERVING only, the
  decision history; None means empty), `history_customers`, `control_case_sets` (cases from all
  versions; `run_control_cases` evaluates them on the SERVING history; a case whose customer is not
  in the history is skipped with a warning), `run_training`, `run_fit_thresholds`,
  `run_control_cases`, `run_approve(force)`, `run_promote`, `run_rollback`,
  `run_put_decision_config`, `run_simulate`, `run_monitor`, `run_bootstrap`, `run_mule_alerts`,
  `apply_watchlist`, `current_service_mode`, `set_service_mode`, `DecisionMemory` (decisions by
  `decision_id`/`payment_id`, one per process, restored from the log), `OutcomeLog` (recorded
  outcomes), `NotReady`, `DecisionEngine` (`load`, `from_registry`, `from_release`, `build`,
  `decide`, `answer`, `record_outcome`, `clock`, `wait_mule_refresh`).
- `src/ti/api/progress.py`: progress of long operations. `RunProgress` (steps `TrainingStep`,
  iterations and ETA of a training run, written at most every 2 s), `CommitTracker` and the commit
  state `DatasetCommitState` in the service state (key `dataset_commit:<upload_id>`, heartbeat; a
  COMMITTING upload of a stopped process → FAILED), `short_error` (an error without IBANs or
  secrets). `src/ti/api/commits.py`: committing an upload in the background or synchronously
  (`wait`), `upload_status`, `sweep` at start.
- `src/ti/api/service.py`: `AuthConfig` (X-API-Key, `hmac.compare_digest`), `Service` (the current
  engine or `NotReady`, reload, reconciliation of the release with the registry and of the service
  mode with a 15 s TTL, background training one at a time, subject erasure with a short lock only
  around swapping the engine).
- `src/ti/api/app.py`: `create_app(settings=None, auth=None)` mounts the route modules from
  `src/ti/api/routes/`; `ti.api.app` = `create_app()` (the environment is read at start).
  `GET /healthz` always returns 200: without a key `status`, `ready`, `reason`; details
  (`reason_detail`, versions, dataset, `mule_scores_as_of`) with any key. `GET /readyz` returns
  200/503. `/docs` and `/openapi.json` are disabled when keys are set.
- `src/ti/api/entrypoint.py`: container start. Checks that `TI_DATA_DIR` is writable (if not, exit
  code 78); when started as root, `chown` and drop privileges to `TI_RUN_AS`.
- `src/ti/api/serving_export.py`: `ti datasets export-serving` and `POST /v1/training/harvests`.
- `src/ti/api/feedback.py`: feedback rules (pure): served payment + outcome + labels → one training label.
- **Environment variables** read by the assembly layer: `TI_BANK_URL`, `TI_BANK_KEY`,
  `TI_BANK_TIMEOUT_S` (bank base), `TI_READ_KEY`, `TI_DATABASE_URL`, `TI_DATA_DIR` (data root),
  `TI_IBAN_HASH_KEY` (HMAC key for IBANs; empty → the service does not start),
  `TI_ALLOW_EMPTY_IBAN_KEY` (`1` allows an empty key, development only), `TI_DATA_KEY`,
  `TI_ADMIN_KEY`, `TI_ALLOW_NO_AUTH`, `TI_MAX_UPLOAD_MB` (upload file limit, default 200; larger →
  413), `TI_RUN_AS` (entrypoint user, default `ti`), `TI_SINGLE_INSTANCE` (`1`: a single service
  process; `sweep` at start marks active training runs and commits of another owner FAILED at once;
  off by default), `PORT`.

#### Keys

`TI_READ_KEY` < `TI_DATA_KEY` < `TI_ADMIN_KEY` (a higher key can do everything a lower one can).
Dependencies in `ti.api.deps`: `require_read`, `require_data`, `require_admin` and the annotations
`ReadSvc`, `DataSvc`, `AdminSvc`. Reads are GET routes, except those that return secrets or require
admin.

#### Route modules

Routes are grouped by area, one file per area:

1. A file `src/ti/api/routes/<area>.py` with `router = APIRouter(tags=[...])`. It may also declare
   `EXCEPTION_HANDLERS = {MyError: async_handler}` (app.py registers them) and
   `STARTUP(app, service)`, called after the service starts (it must not block the start; long work
   goes to a background thread).
2. One line, the file name, in `ROUTE_MODULES` in `src/ti/api/routes/__init__.py`. The current list:
   `health`, `mode`, `datasets`, `training`, `models`, `decision_config`, `decisions`, `monitoring`,
   `read`, `watchlist`, `sources_bank`, `audit`, `status`, `settings` (last, so that the catalogue
   route `/v1/settings/{section_id}` does not shadow the routes above). `app.py` needs no change.
3. Dependencies come from `ti.api.deps`: `svc: ReadSvc | DataSvc | AdminSvc` (`Service`); stores
   are `svc.storage.<name>` (for example `svc.storage.watchlist`, `svc.storage.audit`,
   `svc.storage.decisions`), settings are `svc.settings`, the engine is `svc.engine`;
   `ApiError(status, error, message)` for a response with a status code; `check_id`, `actor`. A
   module (`ti.watchlist`, `ti.audit`, …) receives its store as an argument from the router or from
   `pipeline` and does not open `ti.storage` itself.
4. A new package `ti.<module>` is picked up by the isolation rule automatically
   (`tests/test_isolation.py` discovers the packages `src/ti/*`).
5. Tests: `tests/api/test_<area>.py` (fixtures in `tests/api/conftest.py`).

#### Read routes

`routes/read.py` and `routes/watchlist.py`, read key: `GET /v1/serving/decisions` (filters
`DecisionLogQuery`, newest first, `cursor`/`limit`, features with `include_features=true`),
`GET /v1/serving/decisions/{id}`, `GET /v1/serving/mule-alerts`, `GET /v1/serving/accounts/{id}/graph`
(senders, receivers and shared devices from the decision engine history, SERVING only; `limit` per
list), `GET /v1/training/models/{version}/report`, `GET /v1/monitoring/timeseries` (`bucket=day|hour`;
`stopped`, `saved_eur` = stopped payments with a FRAUD/PROBABLE_FRAUD label, `would_save_eur` = by
`decision`, `friction_rate`), `GET /v1/serving/watchlist`.

#### Decision response fields for the bank side

`Decision` has optional fields (decision log 1.3 records remain readable): `questions`
(`ClientQuestion`: text and option codes, without an "alarming" marker) and
`expires_after_minutes` / `expires_at` for CHALLENGE; `can_confirm_from` for COOLING_OFF (the
decision time + `action.cooling_off_hours`). After answers that raise the decision, these fields are
recomputed from the time of the answer.

#### Service mode and `applied_action`

- State: key `SERVICE_MODE_KEY` (`ServiceModeState`: mode, changed_at, changed_by, reason). No key →
  a new installation is `SHADOW`; if a release is already active, `LIVE` (the earlier behaviour).
  `pipeline.current_service_mode`, `set_service_mode` (LIVE with `live_blockers` → `ModeConflict`,
  HTTP 409), `Service.mode` / `Service.set_mode`. Mode changes are recorded in the audit log.
- The effective decision mode is SHADOW if SHADOW is set in the service mode, in
  `DecisionConfig.mode` or in `PaymentRequest.mode` (`DecisionEngine.service_mode`, set by Service).
  `Decision.applied_action` (decision log 1.3): SHADOW → ALLOW, LIVE → `decision`. Records of version
  1.2 are readable; the field is derived from `mode` (`applied_action_for`, `with_mode`).

## Progress of data and model operations

- `TrainingRun.progress` (run schema 1.2): `step` (`TrainingStep` in the order of `run_training`:
  ACCOUNT_FEATURES → PAYMENT_FEATURES → MULE → MULE_SCORES → FRAUD → SCAM_TYPE → THRESHOLDS →
  CONTROL_CASES → REPORT), `step_number` of `steps_total`, `step_started_at`, `steps_done` (step,
  start, end, `duration_s`), `fit` (phase, `iteration` of `iterations`), `eta_seconds`: only during
  CatBoost training steps (`MODEL_TRAINING_STEPS`), from the iteration speed of the current
  training, up to the iteration limit; otherwise null. FAILED gives `failed_step` and a short `error`.
- Routes (read key): `GET /v1/training/runs` (newest first, `cursor`/`limit`),
  `GET /v1/{training|serving}/datasets/{upload_id}` (`DatasetUploadStatus`: UPLOADING / COMMITTING /
  COMMITTED / FAILED, files, check progress, result), `GET /v1/status` (what is running, mode,
  readiness and CHAMPION, last run and dataset with `purpose`, `datasets` per contour TRAINING /
  SERVING, `history`: whether the engine history is empty, and how many customers and accounts it
  has). `POST /v1/{training|serving}/datasets/{upload_id}/commit` returns 202 and runs in the
  background; `?wait=true` gives the synchronous response; if already running → 409 `commit_busy`.
  The CLI (`ti datasets commit --purpose training|serving`, `ti bootstrap`) is synchronous and
  bypasses the commit state (the result is in `report.json`).

## Samples (`tests/fixtures/`)

Built by `uv run python tests/fixtures/build_fixtures.py`; the result is committed.
`fixture_info.json` holds the HMAC key of the samples (`ti-fixture-iban-key`, not a secret),
identifiers and row counts.

| Path | What |
| --- | --- |
| `upload/*.parquet`, `upload/control_cases.json` | an upload in the upload form, 9 entities (24 customers, 37 payments, 71 transactions, …), personas Despina, Andreas (RETAIL), the student mule; `ti bootstrap tests/fixtures/upload` runs on it end to end |
| `data/datasets/ds_0001/` | a dataset version: stored form, `labels.parquet` with maturation, `control_cases.json` (schema 1.1, requests with the IBAN hash), `manifest.json`: an old manifest without `purpose` (= TRAINING) |
| `data/datasets/ds_0002/` | the same data with `purpose=SERVING` (decision engine history; a copy of ds_0001 without new random numbers) |
| `data/features/ft_0001` / `ft_0002` / `ft_0003` / `ft_0004` | payments without mule / accounts / accounts + `mule_score` / payments with mule |
| `data/models/{mule,fraud,scam_type}-0001/` | real CatBoost packages (a few dozen rows, only so that they load) |
| `data/config/decision/dc-0001.json` | a decision config with three segments and question flows |
| `data/decisions/2026-11-26.jsonl` | 6 decision log records (COOLING_OFF, HOLD, materiality, own account, …), requests without clear IBAN |
| `data/labels/labels_0001.parquet` | label store (a late FRAUD complaint, MULE on the student) |
| `data/registry/registry.json`, `data/training_runs/tr_0001.json` | registry and a training run |

Clear IBANs exist only in `upload/` (upload form); `data/` has none
(`tests/datasets/test_commit.py::test_fixture_data_has_no_open_iban`). Feature values in the sample
tables are random; they check shape and loading, not quality. Control case decisions are not
guaranteed on the sample models. `model.cbm` changes byte by byte when rebuilt (CatBoost writes
metadata); the other files are deterministic.

The control cases of the sample: `andreas_new_iban` is EUR 12,000 (the same amount as the usual
payment, only the IBAN differs) with the expectation "at least CHALLENGE"; `andreas_usual_supplier`
expects "at most ALLOW".

## Upload contract compared with data-spec.md

1. **Upload and stored form.** The source sends clear IBANs (`accounts.iban`, `payees.iban`,
   `transactions.counterparty_iban`, `payments.creditor_iban`); at commit they are replaced by
   `*_hash` and the derived `counterparty_country`/`counterparty_bank_code`,
   `creditor_country`/`creditor_bank_code`, `payees.bank_code`. In data-spec, Payee has `iban_hash`
   directly, but the data source does not know the key, so the service does the hashing.
2. **payments** is a flat PaymentRequest: instead of the `session` object, a `session_id` reference;
   added `amount_eur` (required), `outcome`, `transaction_id` (optional). **transactions** has an
   added `amount_eur` (required: "amounts in EUR plus the original").
3. **sessions** has added `customer_id` (required) and `device_id`; the ML fields
   (`screen_sharing_active`, `ip_country`, `vpn_or_proxy`, `session_duration_s`, `amount_pasted`) are
   optional.
4. **devices** is keyed by `device_id + customer_id` (DeviceLink: one device may belong to several
   customers); added `ip_hash`.
5. **decisions** stores `reasons` as a JSON string, and `action_type`/`flow_id` instead of the
   `action` object.
6. **AccountEvent** is not part of the upload contract (it is not among the 9 files), so
   `contact_change_days` is always NaN.
7. **Andreas is RETAIL, `SELF_EMPLOYED`**, as in data-spec.md; the materiality threshold is
   EUR 1,000.
8. **The feature `amount_eur` is named `amount_eur_log`** (the value is `log1p`);
   `remittance_keywords` is a category `INVESTMENT / SAFE_ACCOUNT / COLLATERAL / TAX / NONE`;
   `inflow_remittance_keywords` (model 3) is the share of inbound payments with keywords (a number).
   `income_band` is `IncomeBand.rank` (0–3); the upper bound for `5000+` is taken as €10,000.
9. **Payment facts** (`PaymentFacts`) are separate from features: they do not go into the model;
   they are stored in the payment table as `fact_*` columns and in `OnlineSnapshot.facts`.
10. **Labels in the feature table** are the raw effective label (`label`, `scam_type`), not the
    target; training builds the target. An account label may be derived (`label_derived`).
11. **Control cases** are the file `control_cases.json` next to the upload entities (the data source
    writes it; the bank may send its own); it is copied into the dataset version.

## Contract versions

Contracts evolve by adding fields in MINOR versions; older files remain readable.

- `ControlCaseResult.threshold`: the segment's risk_score threshold at the boundary of the
  expectation (model package 1.1).
- `Decision` has no degraded-mode field: there are no decisions without models (decision log 1.5;
  the field is dropped when reading older records). `DecisionRecord.degraded` means "part of the
  customer data is missing" (`OnlineSnapshot.missing` is not empty).
- `ModelEntry.forced_approval`: the blocking failures a version was approved with through force
  (registry 1.1).
- `TrainingRun.warnings`, `TrainingRun.timings_s`: readable warnings and step times (training run
  1.1).
- `ControlCase.request` is a `LoggedPaymentRequest` (a clear `creditor_iban` is optional; it has
  `creditor_iban_hash`, `creditor_country`, `creditor_bank_code`); control cases 1.1, files of 1.0
  are readable; `redact_control_cases(cases, key)`. The decision log and the control cases of a
  dataset version contain no clear IBAN: the hash uses the same key as the version's entities;
  `datasets.current_dataset(..., iban_hash_key=…)` also hashes the control cases of old 1.0 versions.
- `OnlineStore` protocol: `confirm_execution(payment_id, executed_at=None, request=None)`,
  `cancel_payment(payment_id)`; `paths.events_dir`.
- **Payment outcome:** `POST /v1/serving/payments/{payment_id}/outcome` (data key), body
  `{"outcome": "EXECUTED" | "CANCELLED" | "REJECTED", "occurred_at": …}`. A payment-order row with
  `outcome` (`CANCELLED` → `CANCELLED_BY_CUSTOMER`) is written to `data/events/` and enters the engine
  history (`serving_dataset_id`), so an offline rebuild of the history sees the same as online;
  outcomes do not enter the training dataset.
- **Model 3 scores** are recomputed when the day changes (see "Assembly chain");
  `EngineStatus.mule_scores_as_of` is in `/healthz` with a key.
- `.gitignore` uses `/data/` (not `data/`), so that `tests/fixtures/data/` is tracked.

## Known limitations (several service instances)

With one instance none of the following applies. With several replicas over a shared Postgres:

- **Decision memory** (`DecisionMemory`) is per process. A repeated `payment_id` on another replica
  finds the record in the log (idempotency holds), but answers to questions that arrive at another
  replica between writing and reading the log see the log, not the memory.
- **Automatic training started by monitoring** uses an in-process check lock; two replicas in the
  same interval may both check. A second start is refused only if training is already running in the
  same process. The run number is taken by a conditional write (`TrainingRunStore.create`), so runs do
  not overwrite each other, but two candidates are possible.
- **Subject erasure and data upload:** `_ERASE_LOCK` works within one process; a commit or labels on
  another replica during an erasure do not wait. Erasure is resumable (identifiers in
  `audit.erase_pending`); repeating it after such a commit cleans the new version.
- **Payment outcomes during an erasure** are written to `data/events` without waiting for the
  erasure; on another replica the outcome of a customer being erased at that moment may reach the
  events after the `datasets` owner has been processed (repeating the erasure cleans it).
- **Release reconciliation:** another instance sees promote/rollback within 15 s
  (`Service.RELEASE_TTL_S`), the service mode within 15 s (`MODE_TTL_S`), the watchlist within 15 s
  (cache TTL).
- **Dataset commit:** exclusivity (409) is checked in-process by the commit state; a simultaneous
  commit of the same upload on two replicas in the same fraction of a second is not excluded. Another
  process's COMMITTING is considered interrupted after 120 s without a heartbeat (on the same host,
  at once, by pid).
- **`ti storage migrate`** moves the audit log only into an empty Postgres log: run it before the
  first start of the service on Postgres.
