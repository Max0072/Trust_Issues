# Trust Issues: reference

The detailed reference for the core service `ti`: running it, the CLI, the API, settings, storage
and authentication. For an overview and a quick start, see [README.md](../README.md).

Trust Issues is an anti-fraud service for bank transfers. It detects APP fraud (a fraudster talks the
customer into sending money) and mule accounts. The service trains itself on the bank's data (three
CatBoost models) and answers every payment with an action, `ALLOW` / `WARN` / `CHALLENGE` /
`COOLING_OFF` / `HOLD`, with reasons.

| Service | Where | What it does |
| --- | --- | --- |
| core `ti` | `src/ti` | data, training, decisions (`/v1/training/…`, `/v1/serving/…`, `/v1/settings/…`) |
| guard | [`guard/`](../guard/README.md) | reference implementation of the bank-side part: applies the decision (pause, customer questions, operator cases) and sends the outcome back to the core |

- Model 3 (`mule`): P(account is a mule). Its score feeds model 1.
- Model 1 (`fraud`): P(the payment is made under a fraudster's influence).
- Model 2 (`scam_type`): the scam scheme. It picks the question flow for the customer.
- The decision layer is not trained. It consists of **threshold settings** (thresholds derived from
  friction budgets on payments without a fraud complaint, segments, question flows, pause) and
  **rules on facts** (own account → ALLOW; materiality cap RETAIL EUR 1,000, SME EUR 5,000;
  watchlist → HOLD). The customer's answers can only raise the decision.

Quick start for the whole integration:

```sh
e2e/run.sh      # core → guard → scenarios through the guard and core APIs (needs uv, python3, curl)
```

Documentation: [`docs/MODULES.md`](MODULES.md) (modules and contracts), [`docs/spec/`](spec/)
(specifications), [`e2e/README.md`](../e2e/README.md) (end-to-end scenarios). The small sample in
`tests/fixtures/upload/` checks the mechanics, not model quality.

Service messages (error messages, reason texts, CLI help) are currently in Russian. Where this
document quotes them, they are quoted as the service outputs them.

## Running the core locally

```sh
uv sync
export TI_DATA_DIR=./data                # data root (default ./data)
export TI_IBAN_HASH_KEY=...              # HMAC key for IBANs; for the sample: ti-fixture-iban-key
export TI_DATA_KEY=... TI_ADMIN_KEY=...  # X-API-Key keys (TI_READ_KEY is read-only, for dashboards)
# export TI_DATABASE_URL=postgresql://... # optional: registry, logs and state in Postgres
uv run ti serve                          # http://127.0.0.1:8000, uvicorn ti.api:app
```

Without keys the service starts only with `TI_ALLOW_NO_AUTH=1` (for development).
With an empty `TI_IBAN_HASH_KEY` the service does not start; for development, set
`TI_ALLOW_EMPTY_IBAN_KEY=1`.

Without data and models the service still starts and works (data upload, training, release,
settings, reads, audit), but it makes no decisions: `POST /v1/serving/decisions` and `/answers`
return 503 `{"error": "not_ready", "reason": "..."}` and write nothing to the log. `/healthz` always
returns 200 with `ready` and a reason. `GET /readyz` returns 200 when decisions are being made and
503 otherwise. There is no "rules only" mode.

Everything in one command, without HTTP:

```sh
uv run ti bootstrap tests/fixtures/upload          # commit TRAINING + SERVING → training → control cases → approve → promote
uv run ti decide --request request.json
```

On the sample some checks (for example, a control case) are expected to fail (the data is a few
dozen rows), so `ti bootstrap` stops before approve with exit code 2 and explains why. The first
training computes thresholds from the default settings. Later trainings compute them from the
active settings (budgets, the `expected_unreported_fraud_share` margin, the `threshold_fit` floors
and so on are inherited; only the thresholds are refitted), so after tuning the control cases pass
without force.
`--force` approves despite failures. This is recorded in the registry (`forced_approval` and an
`approve` event with `FORCED: ...`).

`ti bootstrap --no-serving` commits the directory to the training contour only; the customer
history then comes from the bank export (`ti sources bank init`).

## Data and training through the API

The data key is `$DK`, the admin key is `$AK`, the address is `$URL`.

```sh
# 1. Upload to the training contour: create an upload, put entity files (Parquet or CSV), commit a version
UP=$(curl -s -X POST $URL/v1/training/datasets -H "X-API-Key: $DK" | jq -r .upload_id)
for f in tests/fixtures/upload/*.parquet; do
  e=$(basename $f .parquet)
  curl -s -X PUT $URL/v1/training/datasets/$UP/files/$e -H "X-API-Key: $DK" --data-binary @$f
done
curl -s -X PUT $URL/v1/training/datasets/$UP/files/control_cases -H "X-API-Key: $DK" \
  --data-binary @tests/fixtures/upload/control_cases.json
# CSV: -H "Content-Type: text/csv" or ?format=csv
curl -s -X POST $URL/v1/training/datasets/$UP/commit -H "X-API-Key: $DK"       # 202: checks run in the background
curl -s $URL/v1/training/datasets/$UP -H "X-API-Key: $DK"                       # COMMITTING (entity, progress) → COMMITTED: dataset_id, report
# synchronous: POST …/commit?wait=true → 200 and the check report (422 on refusal)

# 2. Training in the background (3 → 1 → 2, thresholds from budgets, control cases)
RUN=$(curl -s -X POST $URL/v1/training/runs -H "X-API-Key: $AK" \
  -H "Content-Type: application/json" -d '{"dataset_id":"ds_0001"}' | jq -r .run_id)
curl -s $URL/v1/training/runs/$RUN -H "X-API-Key: $DK"                # QUEUED → RUNNING → SUCCEEDED|FAILED; progress: step, iterations, eta
curl -s $URL/v1/status -H "X-API-Key: $DK"                             # summary: what is running, mode, models, latest results

# 3. Approve the three models of the run (force only deliberately; it is recorded in the registry) and release
for v in mule-0001 fraud-0001 scam_type-0001; do
  curl -s -X POST $URL/v1/training/models/$v/approve -H "X-API-Key: $AK" \
    -H "Content-Type: application/json" -d '{"force": true, "reason": "sample"}'
done
curl -s -X POST $URL/v1/training/models/fraud-0001/promote -H "X-API-Key: $AK"   # whole release: all three models
curl -s $URL/healthz                                                  # {"status": "ok", "ready": true, "reason": null}
curl -s $URL/readyz                                                   # 200 {"ready": true}; without models: 503
curl -s $URL/healthz -H "X-API-Key: $DK"                              # + model versions, dataset, mule_scores_as_of
```

### Two independent data contours: TRAINING and SERVING

A dataset version is either `TRAINING` (training, threshold fitting, monitoring, automatic
retraining) or `SERVING` (only the decision engine's history: online features, known payees,
devices, the account graph, model 3 scores for these accounts). The contours do not see each other:
training does not take SERVING rows, and the decision engine does not take TRAINING rows. The same
`customer_id`/`account_id` may appear in both contours. A repeated id within one contour is an
update (the row with the later `known_at` wins).
There is no third purpose: to use the same data in both contours, upload it twice.
The address sets the purpose: the training contour is `/v1/training/…`, the serving contour is
`/v1/serving/…`. Requests have no `purpose` parameter (responses and the manifest have the field).
Addressing an upload of one contour under the other contour's path returns 404.

**Retraining is a human decision on reviewed data; nothing flows from serving to training automatically.**
Labels (`POST /v1/serving/labels`, operator decisions) and payment outcomes go only into the engine's
history and into quality monitoring. Training, thresholds and the "new labels" count of automatic
retraining use only TRAINING versions.
To move serving data into training (the feedback loop):

```bash
ti datasets export-serving ./reviewed   # serving history → upload directory labelled by the feedback rules
# review the directory: harvest_report.json (payments per rule), labels.parquet, payments.holdout
ti datasets commit ./reviewed --purpose training   # commit to the training contour
```

Through the API: `POST /v1/training/harvests` (admin key; body optional:
`{"as_of", "maturation_days", "cancelled_after_warning"}`) does the same export into a new TRAINING
upload and returns its `upload_id`, the rule counts and `commit_url`; nothing is committed until a
person calls `POST /v1/training/datasets/{upload_id}/commit`. No serving history → 404.

The export writes exactly one label per payment, as known at `as_of` (default now; labels and
outcomes reported later do not exist yet):

| Rule | Label | When |
| --- | --- | --- |
| `fraud` | FRAUD / PROBABLE_FRAUD (as sent) | operator or AML verdict, or customer complaint; an operator who rejects as fraud sends `REJECTED` + FRAUD |
| `released_matured` | HONEST (source of the verdict) | operator released the payment as genuine, it `EXECUTED` and the maturity period passed with no complaint |
| `matured` | HONEST (MATURATION) | the payment executed (`EXECUTED`, or no outcome after `ALLOW`/`WARN` or without a decision) and the maturity period (default 30 days, `--maturation-days`) passed with no label |
| `immature` | UNKNOWN | executed but the maturity period is not over: excluded, not honest |
| `stopped_pending` | UNKNOWN | stopped (`CHALLENGE`/`COOLING_OFF`/`HOLD`) and no outcome yet |
| `released_not_executed` | UNKNOWN | HONEST verdict, but the payment was not executed |
| `rejected_unconfirmed` | UNKNOWN | `REJECTED` without a fraud label (the bank may reject for other reasons) |
| `cancelled` | UNKNOWN | cancelled by the customer without any warning |
| `cancelled_after_warning` | UNKNOWN, or PROBABLE_FRAUD | cancelled after `WARN`/`CHALLENGE`/`COOLING_OFF`/`HOLD` with no confirmed fraud. Evidence, not proof: excluded by default; the retraining policy's `cancelled_after_warning: PROBABLE_FRAUD` (or `--cancelled-after-warning`) exports PROBABLE_FRAUD, which model 1 uses only with `include_probable_fraud` |
| `other_label` | as sent | ATO, DISPUTE, FALSE_CLAIM, FRAUD_OTHER or UNKNOWN from an operator (model 1 does not train on them) |

UNKNOWN rows carry source `SERVING_EXPORT` and `known_at = requested_at`: they stop commit from
maturing the payment into HONEST later, also when versions are merged. A later fraud label (an
operator confirms a cancelled payment) replaces them. Account labels pass through. Decided payments
with no row in the history (no outcome reported) are added from the decision log when their customer
and account are known. Each payment also gets `payments.holdout` and `payments.holdout_share` from
its decision: holdout payments were let through regardless of the score, so they are the sample the
service's own decisions did not shape. Model 1 weights them `min(1 / holdout_share, 20)`
(`TrainingParams.holdout_weight_cap`; 0 turns weighting off); without the column training is
unchanged. Once committed, harvested labels are labels of a TRAINING version and count toward the
retraining policy's `min_new_labels`.

`ti bootstrap <dir>` does exactly this: two commits (TRAINING and SERVING), so right after it the
service decides for the directory's customers using their history. Without SERVING versions the
service is ready (if models are released), but the history is empty: decisions are made as for
customers without history (`/v1/status` → `history.empty`).

```sh
# directory $SRV: <entity>.parquet|csv in the upload format (labels.parquet is required, may be empty)
# and, if needed, control_cases.json
UP=$(curl -s -X POST $URL/v1/serving/datasets -H "X-API-Key: $DK" | jq -r .upload_id)
for f in $SRV/*.parquet; do
  curl -s -X PUT $URL/v1/serving/datasets/$UP/files/$(basename $f .parquet) -H "X-API-Key: $DK" --data-binary @$f
done
[ -f $SRV/control_cases.json ] && curl -s -X PUT $URL/v1/serving/datasets/$UP/files/control_cases \
  -H "X-API-Key: $DK" --data-binary @$SRV/control_cases.json
curl -s -X POST "$URL/v1/serving/datasets/$UP/commit?wait=true" -H "X-API-Key: $DK"   # 200 and report; 422 on refusal
curl -s $URL/v1/status -H "X-API-Key: $DK" | jq '.datasets, .history'

# or the CLI (on the service machine, same TI_DATA_DIR and TI_IBAN_HASH_KEY):
ti datasets commit $SRV --purpose serving    # history for decisions
ti datasets commit $DIR --purpose training   # training data
# a running service picks up the SERVING version when it reconciles the release (≤ 15 s, on the next request, rebuilt in the background)
```

Committing a SERVING version through the API rebuilds the engine before the status becomes
`COMMITTED`: no retraining or restart is needed. Training on a SERVING version is not allowed (400).

Customer history can also be pulled from a bank export. With `TI_BANK_URL`/`TI_BANK_KEY` set, a core
that starts without SERVING versions pulls the export itself (`GET <TI_BANK_URL>/bank/export/manifest`
and `/bank/export/files/<name>`; the protocol is in `src/ti/sources/bank`; until it finishes,
`/readyz` returns 503). To repeat it: `POST /v1/serving/sources/bank/datasets` or `ti sources bank init`.

Control cases are taken from `control_cases.json` of all versions and are evaluated on the engine's
history (SERVING). A case whose customer is not in that history is skipped with a warning during
training and approve.

After promote, rollback and `PUT /v1/settings/decision-config` the service reloads models and
thresholds without a restart. Model 3 (mule) scores are valid for one day from their midnight UTC:
the first decision of a new day starts their recomputation in the background, and decisions do not
wait for it (until it finishes, the previous scores are used if still valid; otherwise there is no
score).

Promote and rollback change the release as a whole: the three models of one training run and their
decision config, in one registry transaction (promoting any version of the release releases all
three). If the new release does not load in full mode, the registry does not change, the running
models stay, and the request gets 409 with the reason (`ti models promote|rollback` exits with code 1).
Repeating `POST /v1/serving/decisions` with the same `payment_id` returns the earlier decision and
does not write a second log record (also after a restart).

## Payment outcome

A stopped payment (`CHALLENGE`, `COOLING_OFF`, `HOLD`) enters the customer's and the payee's
history only when the bank reports that it was executed:

```sh
curl -s -X POST $URL/v1/serving/payments/cc_maria/outcome -H "X-API-Key: $DK" \
  -H "Content-Type: application/json" -d '{"outcome": "EXECUTED", "occurred_at": "2026-11-27T15:00:00Z"}'
# {"payment_id": "cc_maria", "decision_id": "dec_…", "decision": "CHALLENGE", "outcome": "EXECUTED",
#  "occurred_at": "2026-11-27T15:00:00Z", "history": "added", "repeated": false}
```

`CANCELLED` and `REJECTED` clear the pending state (and remove an `ALLOW`/`WARN` payment that has
already entered the history). The outcome is appended to `data/events/` as a payment-order row and
enters the decision engine's history (it reaches training only after a person moves it,
`ti datasets export-serving`, where it decides the payment's label: see the feedback rules above). Repeating the same outcome changes nothing (`"repeated": true`). A
different outcome for the same payment returns 409. If there is no decision for the payment, 404.

## Service mode: SHADOW and LIVE

One switch between testing and live operation. A new installation starts in `SHADOW`. An
installation where a release was already active before the switch existed gets `LIVE` on its first
start (the previous behaviour). The mode is kept in the service state and survives restarts.

```sh
curl -s $URL/v1/settings/mode -H "X-API-Key: $DK"                      # mode, who changed it and when, whether LIVE is allowed
curl -s -X PUT $URL/v1/settings/mode -H "X-API-Key: $AK" -H "Content-Type: application/json" \
  -d '{"mode": "LIVE", "reason": "go-live"}'                    # no CHAMPION or models not loaded → 409 with the reason
```

The effective decision mode is `SHADOW` if `SHADOW` is set in the service mode, in the decision
config or in the request (`PaymentRequest.mode`). The response of `/v1/serving/decisions` (and
`/answers`) contains `decision`, what the service decided, and `applied_action`, what the bank should
apply: always `ALLOW` in `SHADOW`, equal to `decision` in `LIVE`. Both fields and `mode` are written
to the decision log.

## Example: `/v1/serving/decisions`

Request (`PaymentRequest`; the format is in [`docs/spec/data-spec.md`](spec/data-spec.md); this is the
control case `cc_maria` from the sample):

```sh
curl -s -X POST $URL/v1/serving/decisions -H "X-API-Key: $DK" -H "Content-Type: application/json" -d '{
  "payment_id": "cc_maria", "customer_id": "cust_maria", "debtor_account_id": "acc_maria_cur",
  "amount": 48000.0, "currency": "EUR",
  "creditor_iban": "CY14002001280000000000000004", "creditor_name": "Student Mule",
  "payment_type": "SEPA_INSTANT", "vop_result": "MATCH", "vop_overridden": false,
  "channel": "MOBILE", "device_id": "dev_maria_new",
  "session": {"session_id": "ses_cc_maria", "login_at": "2026-11-27T14:02:00Z",
              "payee_added_in_session": true, "iban_pasted": true, "on_active_call": true},
  "requested_at": "2026-11-27T14:05:00Z", "mode": "LIVE"
}'
```

Response after training on the sample (reason texts are service messages, currently in Russian:
"Amount 600 times the usual", "New payee", "Transfer during a phone call"):

```json
{
  "decision_id": "dec_641d239a13604fc3",
  "payment_id": "cc_maria",
  "decision": "HOLD",
  "risk_score": 0.6282515686487952,
  "reasons": [
    {
      "code": "AMOUNT_X_P95",
      "weight": 0.99,
      "text": "Сумма в 600 раз больше обычной"
    },
    {
      "code": "NEW_PAYEE",
      "weight": 0.71,
      "text": "Новый получатель"
    },
    {
      "code": "ON_ACTIVE_CALL",
      "weight": 0.28,
      "text": "Перевод во время телефонного звонка"
    }
  ],
  "scam_type_guess": "SAFE_ACCOUNT",
  "action": {
    "type": "HOLD",
    "flow_id": "safe_account_scam",
    "cooling_off_hours": 24,
    "notify_trusted_contact": true
  },
  "override": null,
  "analyst_summary": null,
  "model_version": "fraud-0001+scam_type-0001+mule-0001@dc-0001",
  "mode": "LIVE",
  "latency_ms": 52,
  "applied_action": "HOLD"
}
```

A reason is returned only if the fact behind it holds (for example `NEW_PAYEE` only when the
customer has no earlier accepted payment to the IBAN and no payee record older than 7 days;
`NEW_DEVICE_24H` only for a device under 24 hours old). When the decision is above `ALLOW` and no
specific reason holds (the risk comes from many small contributions), `reasons` has the generic
`UNUSUAL_COMBINATION` ("Сочетание деталей этого платежа необычно для клиента", weight 0.0), so a
stopped payment always has an explanation; with any specific reason it is not added.

`applied_action` is what the bank applies: in `SHADOW` it is always `ALLOW` while `decision` is
only logged, and the response then carries `applied_action_note` saying so (absent when they are
equal). `latency_ms` is the whole time of the request in the engine, including the duplicate check,
the decision log and audit write and the history update. `vop_result` (default `NOT_AVAILABLE`),
`vop_overridden` (default `false`) and `device_id` may be omitted.

The same request on a service without released models returns 503, and nothing is written to the
log (the message means "no released models (CHAMPION)"):

```json
{"error": "not_ready", "message": "нет выпущенных моделей (CHAMPION): …", "reason": "нет выпущенных моделей (CHAMPION)"}
```

If the service is in `LIVE` and the models did not load after a restart (broken package,
incompatible version), the mode stays `LIVE`, decisions return 503, and a `readiness` event goes to
the audit log and to `GET /v1/monitoring` (`readiness`). A model error on a single request also
returns 503 (`reason`: the model did not respond).

A core without models makes no decisions, but this does not stop the bank's payments: the guard in
`GUARD_FAIL_MODE=open` mode (the default) lets such a payment through unscreened
(`PASSED_UNSCREENED`, `unscreened_reason: core_not_ready`) and records it. See
[`guard/README.md`](../guard/README.md), "Core unavailable".

## CLI

```
ti datasets commit <dir> --purpose training|serving  # checks → dataset version of the contour (required), prints the id and report
ti datasets list
ti datasets export-serving <dir> [--as-of T] [--maturation-days N] [--cancelled-after-warning EXCLUDE|PROBABLE_FRAUD]
                                            # serving history → upload directory labelled by the feedback rules, for review and a TRAINING commit
ti features build --dataset <id> --for payments|accounts
ti train --dataset <id>                     # 3 → 1 → 2, report, draft thresholds, control cases
ti models list | approve <version> [--force] [--reason ...] | promote <version> | rollback <name>
ti models score --model <version> --features <ft_id|path> --out <file.parquet>   # score a feature table: key, time, score
ti thresholds fit --model <fraud-version>   # thresholds from budgets
ti decide --request <file.json>             # a decision from the command line
ti monitor                                  # summary of the decision log
ti bootstrap <dir> [--force] [--no-serving] # commit twice (TRAINING and SERVING) → train → approve → promote
ti serve [--host] [--port]                  # uvicorn ti.api:app
ti contracts export                         # JSON Schema of the contracts → contracts/schemas/
ti sources bank init                        # pull the bank's base (TI_BANK_URL, TI_BANK_KEY) → SERVING version
ti storage migrate                          # Postgres schema + move TI_DATA_DIR files into TI_DATABASE_URL (repeatable)
```

`approve`, `promote`, `rollback` and `bootstrap` also take `--actor`.

## API routes

| Route | Key | What it does |
| --- | --- | --- |
| `GET /healthz` | — | always 200: `status`, `ready` (whether decisions are being made), `reason`; with any key also `reason_detail`, model and config versions, dataset, `mule_scores_as_of`, `service_mode` (SHADOW/LIVE), `storage` |
| `GET /readyz` | — | 200 `{"ready": true}`: decisions are being made; 503 `{"ready": false, "error": "not_ready", "reason"}`: they are not |
| `GET /v1/settings/mode` | read | service mode SHADOW/LIVE, `live_allowed`, `live_blockers` |
| `PUT /v1/settings/mode` | admin | change the mode (`{"mode": "LIVE", "reason": "..."}`); LIVE without CHAMPION or without loaded models → 409 |
| `POST /v1/training/datasets`, `POST /v1/serving/datasets` | data | create an upload in the contour → `upload_id` (`purpose` in the response: TRAINING or SERVING); all later `…/datasets/{upload_id}…` calls go to the same contour's path; an upload of the other contour → 404 |
| `GET /v1/training/datasets`, `GET /v1/serving/datasets` | read | dataset versions of the contour (with `purpose`) |
| `POST /v1/serving/sources/bank/datasets` | data | pull the bank base export (`TI_BANK_URL`) → SERVING version, synchronously; same fingerprint → `UNCHANGED`; failed checks → 422 |
| `GET /v1/serving/sources/bank` | read | whether the "bank base" source is configured and the result of the last initialisation |
| `PUT /v1/{training\|serving}/datasets/{upload_id}/files/{entity}` | data | an entity file (Parquet/CSV) or `control_cases` |
| `POST /v1/{training\|serving}/datasets/{upload_id}/commit` | data | 202: checks → dataset version in the background, result at `GET /v1/{training\|serving}/datasets/{upload_id}`; `?wait=true` is synchronous: 200 and the report (422 with the report on refusal); a commit of this upload already running → 409 `commit_busy` |
| `POST /v1/training/harvests` | admin | feedback loop: serving history → a new TRAINING upload labelled by the feedback rules, with the holdout mark and `harvest_report.json`; returns `upload_id`, rule counts, `commit_url`; nothing is committed; no serving history → 404 |
| `GET /v1/{training\|serving}/datasets/{upload_id}` | read | upload state `UPLOADING` / `COMMITTING` / `COMMITTED` / `FAILED`; `files` per entity (`bytes`, `rows`); in COMMITTING, `progress` (`phase`, `entity`, `entities_done` of `entities_total`, `rows_done`); the result is `dataset_id` and `report`, or `error`. If the process died during the checks, the upload becomes `FAILED` with a reason after the next start; `purpose` of the upload |
| `POST /v1/serving/labels` | data | labels in a batch (`{"labels": [...]}`) |
| `POST /v1/serving/decisions` | data | decision on a payment (`decision` and `applied_action`) |
| `POST /v1/serving/decisions/{decision_id}/answers` | data | the customer's answers to the questions (can only raise the decision) |
| `POST /v1/serving/payments/{payment_id}/outcome` | data | payment outcome: `EXECUTED` / `CANCELLED` / `REJECTED` and `occurred_at` (idempotent) |
| `GET /v1/serving/decisions`, `GET /v1/serving/decisions/{decision_id}` | read | decision log: list and one decision |
| `POST /v1/serving/watchlist` | data | add a payee to the watchlist |
| `GET /v1/serving/watchlist` | read | watchlist entries |
| `DELETE /v1/serving/watchlist/{entry_id}` | admin | remove a watchlist entry |
| `GET /v1/serving/mule-alerts` | read | accounts flagged by model 3 with recommendations |
| `GET /v1/serving/accounts/{account_id}/graph` | read | money-flow graph around an account |
| `GET /v1/training/runs` | read | training runs, newest first; paginated (`cursor`, `limit`, `next_cursor`) |
| `GET /v1/training/runs/{run_id}` | read | training status and `progress`: step (`step`, `step_number` of `steps_total`, `step_started_at`), completed steps with durations (`steps_done`), CatBoost iterations (`fit`: `iteration` of `iterations`) and `eta_seconds` (only during model training steps, otherwise null); FAILED gives `failed_step` and a short `error` |
| `GET /v1/status` | read | summary: what is running (`running.commits`, `running.training` with step and progress), service mode, model readiness (`ready`, `reason`, CHAMPION), last finished training run, last dataset (with `purpose`), versions per contour (`datasets.TRAINING` / `datasets.SERVING`), engine history (`history`: `empty`, `dataset_id`, `customers`, `accounts`); read-only |
| `GET /v1/training/models` | read | registry and current release |
| `GET /v1/training/models/{version}/report` | read | training report of a model version |
| `GET /v1/settings/decision-config` | read | active decision config |
| `GET /v1/monitoring` | read | decision log summary, drift from the last check, policy, readiness; read-only |
| `GET /v1/monitoring/timeseries` | read | decision log metrics over time |
| `POST /v1/monitoring/check` | admin | run the drift and retraining check now |
| `GET /v1/settings/retraining-policy` | read | retraining policy |
| `PUT /v1/settings/retraining-policy` | admin | change the retraining policy (also `cancelled_after_warning`: `EXCLUDE` or `PROBABLE_FRAUD`, the feedback rule for cancellations after a warning) |
| `POST /v1/training/runs` | admin | start training in the background (one at a time) |
| `POST /v1/training/models/{version}/approve` | admin | CANDIDATE → CHALLENGER; `{"force": true}` approves despite failures |
| `POST /v1/training/models/{version}/promote` | admin | the whole release (the three models of run `version` + their config) → CHAMPION, reload; does not load → 409, registry unchanged |
| `POST /v1/training/models/{version}/rollback` | admin | roll the whole release back to the previous one (`version` is a model name such as `fraud` or any of its versions such as `fraud-0003`); does not load → 409 |
| `PUT /v1/settings/decision-config[?dry_run=true&force=true&reason=…]` | admin | new config version for the current models, active immediately; control cases as for PATCH |
| `POST /v1/settings/decision-config/simulate` | admin | run a config against the history |
| `GET /v1/settings` | read | catalogue of all settings by section: what each does (Russian/English), type, units, range, default, current value, how to change it |
| `GET /v1/settings/{section}` | read | one section of the catalogue (`mode`, `budgets`, `segments`, `materiality`, `watchlist`, `challenge`, `pause`, `accounts`, `holdout`, `retrain`, `service`) |
| `GET /v1/settings/help` | read | order of the decision layer, what works without models, typical scenarios |
| `PATCH /v1/settings/decision-config[?dry_run=true]` | admin | edit `{"comment", "changes": [{"path", "value"}]}` by catalogue paths → new version; budgets (and `budgets.expected_unreported_fraud_share`) recompute thresholds; `dry_run` returns the diff, simulation and control cases without writing. A case that passed and stops passing under the new settings → 409 `control_cases_failed` (case, decision, risk_score, threshold); to override, `"force": true` + `"reason"` (goes to the audit log) |
| `GET /v1/settings/decision-config/versions` | read | version history: who, when, comment, diff |
| `POST /v1/settings/decision-config/versions/{version}/activate[?dry_run=true]` | admin | roll back to an earlier version (`{"comment": "..."}`); control cases as for PATCH (`force`, `reason` in the body); rolling back to a version where the cases pass needs no force |
| `GET /v1/audit` | admin | audit log: filters `event`, `subject`, `actor`, `since`, `until`; paginated (`cursor`, `limit`, `next_cursor`) |
| `GET /v1/audit/verify` | admin | check the hash chain of the audit log: `ok`, how many records were checked, the first damaged record |
| `POST /v1/serving/subjects/{customer_id}/erase[?dry_run=true]` | admin | erase a customer on request: rows are removed from raw storage and dataset versions, requests in the decision log are anonymised, the online store forgets the customer; repeating is idempotent; `dry_run` returns only the plan |

### Audit

Audit (`ti.audit`): every changing action (decision, upload and commit, labels, training, approval,
release, rollback, config, mode, watchlist, retraining policy, erasure) is written to a log with the
hash of the previous record. The log contains no personal data and no clear IBANs: a decision is
only its `decision_id` and action, an erased subject is an irreversible pseudonym. If writing the
audit record of an administrative action fails, the action is refused (503 `audit_unavailable`).

### Authentication and errors

The key goes in the `X-API-Key` header. Permissions in increasing order: read (`TI_READ_KEY`) <
data (`TI_DATA_KEY`) < admin (`TI_ADMIN_KEY`); a higher key allows everything a lower one does.
Errors are JSON `{"error": "...", "message": "..."}` without stack traces.

`/healthz` without a key returns only `status`, `ready` and `reason`; versions, dataset and the
loading error text need any key. `/docs`, `/redoc` and `/openapi.json` describe the API (no data;
every call still needs its key) and are on by default; `TI_API_DOCS=0` turns them off. An
upload file larger than `TI_MAX_UPLOAD_MB` → 413. The decision log and the `control_cases.json` of a
dataset version contain no clear IBAN (only the hash with the same key and derived values), and after
commit only `report.json` remains in `data/uploads/<upload_id>/`.

## Environment variables

| Name | Purpose |
| --- | --- |
| `TI_DATA_DIR` | data root: datasets, features, models, registry, log (default `./data`, `/data` in the image) |
| `TI_IBAN_HASH_KEY` | HMAC key for IBANs; must match the key the data was committed with |
| `TI_READ_KEY` | X-API-Key for read routes only (dashboards) |
| `TI_DATA_KEY` | X-API-Key for data upload and `/v1/serving/decisions` (and reads) |
| `TI_ADMIN_KEY` | X-API-Key for training, model approval and configuration |
| `TI_BANK_URL`, `TI_BANK_KEY` | address of the bank base export and its key: on a start with empty customer history the core pulls the base itself as a SERVING version (`/v1/serving/sources/bank`, `ti sources bank init`) |
| `TI_BANK_TIMEOUT_S` | timeout of one call to the bank export, seconds (default 30) |
| `TI_ALLOW_NO_AUTH` | `1`: allow starting without keys (development only) |
| `TI_API_DOCS` | `0`: switch off the interactive API docs (`/docs`, `/redoc`, `/openapi.json`; on by default) |
| `TI_ALLOW_EMPTY_IBAN_KEY` | `1`: allow starting with an empty `TI_IBAN_HASH_KEY` (development only) |
| `TI_MAX_UPLOAD_MB` | size limit of one upload file, MB (default 200; larger → 413) |
| `TI_DATABASE_URL` | Postgres for the registry, decision configs, decision log, training runs, service state, watchlist and audit (schema migrations at start); if unset, files in `TI_DATA_DIR`. Datasets, features and model packages are always in `TI_DATA_DIR` |
| `TI_SINGLE_INSTANCE` | `1`: the service is always a single process (one container, one worker). At start, training runs and dataset commits left active by the previous process are marked FAILED at once (without waiting for the 120 s heartbeat after a container is recreated). Off by default; do not enable with several replicas |
| `TI_RUN_AS` | the user the entrypoint drops privileges to when started as root (default `ti`) |
| `PORT` | uvicorn port in the container (default 8000) |

## Docker

```sh
docker build -t trust-issues .
docker run --rm -p 8000:8000 -v ti-data:/data \
  -e TI_DATA_KEY -e TI_ADMIN_KEY -e TI_IBAN_HASH_KEY trust-issues
```

The image contains no data or models: they live in the `/data` volume.

The `/data` volume is often owned by root. By default the container runs as `ti`: if `/data` is not
writable, the entrypoint logs the reason and exits with code 78. If the container is started as
root, the entrypoint runs `chown` on the volume and drops privileges to `ti` before starting uvicorn.

## Tests

```sh
uv run pytest -q                 # everything (including the full cycle over HTTP and ti bootstrap)
uv run pytest -q -m "not slow"   # fast tests only
# storage tests on Postgres (skipped otherwise), for example on a temporary database in Docker:
docker run -d --rm --name ti-pg -e POSTGRES_USER=ti -e POSTGRES_PASSWORD=ti -e POSTGRES_DB=ti_test -p 55432:5432 postgres:16-alpine
TI_TEST_DATABASE_URL=postgresql://ti:ti@localhost:55432/ti_test uv run pytest -q
```

CI (`.github/workflows/tests.yml`) runs on every push and pull request: `uv sync`, all tests, with
Postgres as a service and `TI_TEST_DATABASE_URL`.
