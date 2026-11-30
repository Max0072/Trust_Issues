# guard: reference implementation of the bank-side part

This is a reference implementation of the bank-side part, to copy from or replace. It is not part of
the service: it is an example of the half that the integrator (the bank) writes on its own side. The
core (`ti`) decides; guard applies `applied_action`. It keeps a stopped payment and its deadlines, the
customer questions, the "speed up the pause" request, the case queue and operator decisions, and it
sends the result back to the core as a label, a payment outcome and a watchlist entry. It talks to
the core only through the core's HTTP API, in one direction. From the core it imports only the
`ti.contracts` types.

Customer data does not enter guard and does not pass through it: the core gets customer history by a
dataset upload or pulls the bank export directly (`/v1/serving/sources/bank`). guard sees only
payment requests.

Messages that the core returns (reason texts, error messages) are currently in Russian; guard passes
them through as they are.

## Running

```
cd guard
uv sync
GUARD_ALLOW_NO_AUTH=1 GUARD_CORE_URL=http://localhost:8000 uv run guard serve   # or: uv run uvicorn guard.api:app
uv run pytest -p no:warnings
```

Docker (the build context is the repository root): `docker build -f guard/Dockerfile .`

## Variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `GUARD_DATA_DIR` | `./guard-data` | storage files (payments, cases, operator log) |
| `GUARD_CORE_URL` | `http://localhost:8000` | core address |
| `GUARD_CORE_KEY` | — | core data key (`TI_DATA_KEY`) |
| `GUARD_CORE_TIMEOUT_S` | `5` | timeout of one core call (seconds): the bank does not wait longer for a decision; no answer means the core is unavailable. Must be less than the bank's timeout for its call to guard |
| `GUARD_FAIL_MODE` | `open` | what to do with a new payment when there is no core decision: `open` lets it through unscreened (`PASSED_UNSCREENED`), `closed` answers 503 `core_unavailable` (the payment does not go through) |
| `GUARD_BANK_KEY` | — | `X-API-Key` of the bank routes |
| `GUARD_OPERATOR_KEY` | — | `X-API-Key` of the operator routes (+ the `X-Operator` header); must differ from the bank key, otherwise guard does not start |
| `GUARD_ALLOW_NO_AUTH` | — | `1`: start without keys (development) |
| `GUARD_CHALLENGE_TTL_MIN` | `30` | deadline for answering questions, if the core does not give one |
| `GUARD_COOLING_OFF_DEFAULT_H` | `24` | pause length, if the core did not send `cooling_off_hours` |
| `GUARD_CONFIRM_WINDOW_H` | `48` | how long to wait for confirmation after the pause ends and after WARN (final deadline) |
| `PORT` | `8080` | port of `guard serve` |

## Routes

Bank (`X-API-Key: $GUARD_BANK_KEY`):

- `POST /v1/payments`: the body is the same as for the core's `POST /v1/serving/decisions`; returns
  the decision, the state and what to show the customer. A repeat with the same `payment_id` and the
  same body returns the same state; with a different body, 409 (guard stores an HMAC fingerprint of
  the body keyed with `GUARD_BANK_KEY`; after a key change, repeating an old payment also gives 409).
  No core decision → see "Core unavailable" (by default the payment goes through unscreened). The
  `payment_id` values `unscreened` and `expire-due` are taken by routes (400).
- `GET /v1/payments/{id}`, `POST /v1/payments/{id}/answers`, `/confirm`, `/cancel`, `/review-request`.

Operator (`X-API-Key: $GUARD_OPERATOR_KEY`, `X-Operator: <name>`):

- `GET /v1/cases?status=&kind=&assignee=&offset=&limit=`, `GET /v1/cases/{id}`
- `POST /v1/cases`: a mule alert from the core: `{"kind": "MULE_ALERT", "alert": <MuleAlert>}`
- `POST /v1/cases/{id}/assign` `{"assignee": "..."}`, `POST /v1/cases/{id}/resolve`
  `{"decision": "...", "comment": "...", "takeover": false}`.
  A case can be resolved by its assignee (`assignee`); a case without an assignee by any operator;
  someone else's case only with `takeover: true` (otherwise 403 `not_assignee`). A takeover is
  written to the log (`action: takeover`) and to `resolution.takeover_from`. Response:
  `{"case", "payment", "sent": {"label", "watchlist"}, "undelivered": [{"what", "message"}]}`.
- `POST /v1/payments/expire-due`: records expired deadlines, closes their cases, creates missing HOLD
  cases and resends undelivered outcomes. Response `{"expired", "reported", "rejected", "pending",
  "cases_opened"}` (lists of `payment_id`). There are no background threads: call it on a schedule
  from outside (cron).
- `GET /v1/payments/unscreened?offset=&limit=`: payments let through unscreened, newest first:
  `{"items": [{payment_id, customer_id, debtor_account_id, amount, currency, creditor_name, requested_at,
  passed_at, unscreened_reason, core_error, outcome_reported, outcome_error, undelivered}], "total",
  "offset", "limit", "since_start", "undelivered"}`. No clear IBAN.
- `GET /v1/operator-log`: the action log (append only): `create`, `assign`, `resolve`, `takeover`,
  `expire_due`; on behalf of `guard`: `close` (case closed: payment cancelled or expired),
  `core_rejected` (the core rejected an outcome or a watchlist entry; the record has `payment_id`) and
  `unscreened` (a payment let through unscreened: reason, amount, customer).

`GET /healthz` without a key: `{"status", "core_mode", "core_mode_at", "fail_mode", "core_link",
"unscreened_since_start"}`. `core_mode` is the mode (`SHADOW`/`LIVE`) of the last core decision guard
saw (`null` before the first decision). `core_link` is `{"state", "at", "since"}` from the last core
call and from a short probe of the core's `GET /readyz` that `/healthz` itself makes (timeout 0.5 s,
at most once every 3 s, does not block storage or payments): `unknown` (no calls and no probe yet),
`ok`, `core_unavailable`, `core_not_ready`, `core_timeout`. So an operator banner appears and clears
within a few seconds after the core goes down, comes up or releases models, even without payments.
`unscreened_since_start` is how many payments were let through unscreened since start. All of this
is kept in process memory.

## Core unavailable (fail-open)

Design choice: the anti-fraud layer does not stop the bank's payments when it is itself unavailable.
If no core decision could be obtained for a new payment, in `GUARD_FAIL_MODE=open` mode (the default)
`POST /v1/payments` answers 200: `status: PASSED_UNSCREENED`, `passes: true`,
`decision`/`decision_id`/`applied_action`/`mode` are `null`, and `unscreened_reason` is:

| What happened to the core | `unscreened_reason` |
| --- | --- |
| no connection, 5xx, response that breaks the contract | `core_unavailable` |
| 503 `not_ready` (a core without released models makes no decisions) | `core_not_ready` |
| no answer within `GUARD_CORE_TIMEOUT_S` | `core_timeout` |

Not let through: a 4xx from the core (bad request, 401/403 because of the key, i.e. a configuration
error) → 422 `core_rejected`; `closed` mode → 503 `core_unavailable`.

A payment let through is stored (`unscreened/<payment_id>.json`: customer, account, amount, payee
name, time, reason; no clear IBAN), written to the log (`unscreened`), and creates no case. A repeat
with the same `payment_id` returns the same result (the core is not asked again);
`GET /v1/payments/{id}` returns the same view; `confirm`/`cancel`/`answers`/`review-request` return
409. Outcome `EXECUTED`:

- `core_unavailable`, `core_not_ready`: the core never saw this payment, so no outcome is sent to it:
  `outcome_not_sent: "not sent: core never saw this payment"` (not an error, not `undelivered`);
- `core_timeout`: the core may have decided, so the outcome is sent later (not in the same request:
  the bank has already waited). While the core is unavailable: `undelivered: [{"what": "outcome"}]`,
  with a retry when the payment is accessed or on `POST /v1/payments/expire-due`. A 404 means the
  core has no decision: `outcome_not_sent: "not sent: core has no decision for this payment"`, no
  retry and no `core_rejected`. Another 4xx: `outcome_error` and `core_rejected` in the log, no
  retry. `expire-due` lists such payments in `not_sent`.

A core outage does not weaken payments that are already stopped: WARN, CHALLENGE, COOLING_OFF and
HOLD stay in their state with their deadlines; `answers` while the core is unavailable → 503 (the
state does not change); confirming before the deadline → 409; repeating `POST /v1/payments` returns
the stored state, not a pass.

## What to show the customer (`show` in `/v1/payments` responses)

- `reasons: [{code, text}]`: the code from the core's catalogue and the core's text as is; the user
  interface chooses the language by code.
- `questions: [{question_id, text, options}]`: `options` are answer codes; there is no "alarming"
  marker.
- `confirm_from`, `expires_at`.

Questions, `expires_at` and `can_confirm_from` come from the core's decision response; if they are
absent, questions and the deadline come from `GET /v1/settings/decision-config`, and the pause and
the final deadline from the guard settings.

## Case card (`GET /v1/cases/{id}`)

`{"case": Case, "payment": PaymentView | null, "card": PaymentCard | null}`. `case` has `amount`,
`currency`, `core_decision`, `reasons` (code, weight, text), `sent` (what has already been delivered
to the core). `card` (for payment cases): amount, currency, payee name, country and `•••• 1234` (only
if the core returned `creditor_country` / `creditor_iban_last4`), the core decision and the applied
action, mode, reasons, questions and the customer's answers, `history`: payment events (`opened`,
`answered`, `raised_by_answers`, `operator_release|hold|reject`, `confirmed`, `cancelled`,
`expired`) with the state after each event, `notify_trusted_contact` (the core's recommendation;
guard notifies nobody). `summary` is for people only; do not parse it.

## Payment states

| `applied_action` | State | What happens next |
| --- | --- | --- |
| ALLOW | `ALLOWED` (not stored) | the payment goes through |
| — (no core decision, `GUARD_FAIL_MODE=open`) | `PASSED_UNSCREENED` | the payment goes through unscreened; no case; visible to the operator in `GET /v1/payments/unscreened` |
| WARN | `WARNED` | a warning; can be confirmed at once; without confirmation until `GUARD_CONFIRM_WINDOW_H` → `EXPIRED` |
| CHALLENGE | `AWAITING_ANSWERS` → `READY_TO_CONFIRM` | no answer by the deadline → `EXPIRED` (cancellation) |
| COOLING_OFF | `COOLING_OFF` → `READY_TO_CONFIRM` | cannot be confirmed before the deadline (409); after the final deadline → `EXPIRED` |
| HOLD | `HOLD` | waits for an operator, no deadline |

Final states: `CONFIRMED` (outcome EXECUTED), `CANCELLED`, `EXPIRED` (CANCELLED), `REJECTED`
(REJECTED). Deadlines are not tracked by timers: expiry is recorded on the next access to the payment
or by a call to `POST /v1/payments/expire-due`, and the outcome goes to the core at that moment (if
the core is unavailable, it is retried on the next access or call). If the core rejected the outcome
(4xx, for example 409 "a different outcome is already recorded"), the payment is not marked as
delivered: `outcome_reported: false`, `outcome_error` in the response, `outcome_rejected` in the
card, a `core_rejected` record in the log; there is no automatic retry. Cancellation by the customer
and expiry close the payment's open cases (`resolution.auto: true`, operator `guard`).

## Cases and operator decisions

| Case | Source | Decisions |
| --- | --- | --- |
| `PAYMENT_HOLD` | payment in HOLD | `release`, `keep`, `hold`, `fraud_confirmed`, `honest_confirmed` |
| `ALARMING_ANSWER` | the core raised the decision after the answers | the same |
| `REVIEW_REQUEST` | a customer on pause asks for a review (a repeat gives the same case) | `release`, `keep`, `hold` |
| `MULE_ALERT` | `POST /v1/cases` | `mule_confirmed`, `not_mule` |

Labels sent to the core: `fraud_confirmed` → FRAUD (payment rejected) + the payee into
`POST /v1/serving/watchlist` by `payment_id`; `honest_confirmed` → HONEST; `mule_confirmed` → MULE +
`POST /v1/serving/watchlist` by `account_id`; `not_mule` → NOT_MULE. `release` sets no label. The
watchlist body: `payment_id` or `account_id` (exactly one subject, as the core requires), `source`,
`reason`, `case_id`, `added_at`.

Retry after a failure: each delivery (label, watchlist) is marked in the case (`case.sent`) right
after it succeeds, so repeating the same decision sends only what did not arrive. Repeating with a
different decision after a partial delivery → 409. If the label went through but the core rejected
the watchlist entry (4xx), the case is still resolved: the rejection goes to
`case.sent.watchlist_rejected`, to `undelivered` in the response and to the log (`core_rejected`).

A case remembers the payment's applied action at the time it was opened (`case.payment_action`). If
the payment has since moved to another action (for example, an alarming answer set HOLD while a
"speed up the pause" request was pending), `release`/`hold`/a label on this case → 409 with an
explanation; it can be closed with `keep`.

A payment in HOLD is always in the queue: if after a decision (`hold`, `keep`) it has no open
`PAYMENT_HOLD` or `ALARMING_ANSWER` case left, guard opens a new `PAYMENT_HOLD`.

## Storage

The file storage is designed for **one** guard process: `transaction()` is an in-process lock, with
no rollback; several instances over one folder will race and produce duplicate `case_id`s. Several
instances need a Postgres implementation of `GuardStore` with a real transaction.

Without rollback, the order of writes is chosen so that a failure in the middle is fixed by a retry:
- a payment is written before its case, with the case number reserved in advance in `case_ids`: a
  failure between the writes leaves a payment referring to a case that does not exist yet (never a
  case without a payment); the next access to the payment or `expire-due` creates the case with that
  number;
- `resolve`: core → decision pinned in the case (`sent.decision`) → payment (history event with
  `case_id`) → a new HOLD case, if needed → log → case `RESOLVED`. A repeat of the same decision sees
  by `case_id` in the payment history that it was already applied and finishes the rest; a different
  decision → 409.

guard's storage, log and logs contain no clear IBAN: they hold the core's response, identifiers and
the payee name (for the operator card).
