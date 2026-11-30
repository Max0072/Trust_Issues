# e2e — end-to-end check of the core and the guard

```sh
e2e/run.sh            # from any directory; needs uv, python3, curl
```

What it does:

1. Creates a temporary data directory (`mktemp -d`), generates the API keys and picks free ports.
2. **Core**: `ti bootstrap tests/fixtures/upload --force` with `TI_IBAN_HASH_KEY=ti-fixture-iban-key`
   (the key the sample was hashed with). The sample goes into both contours (training and customer
   history); `--force` approves the release although some control cases fail on a sample this small.
   Then `ti serve` with read, data and admin keys; waits for `GET /readyz` = 200 and switches the
   mode to `LIVE`.
3. **Guard** (`guard serve`) pointed at that core, with the core data key, its own bank and operator
   keys and `GUARD_FAIL_MODE=open`.
4. Runs `e2e/scenarios.py` (stdlib `urllib`, no pytest): payments go through the guard bank routes
   (`/v1/payments*`), cases through the guard operator routes (`/v1/cases*`, `X-Operator` header);
   checks on the core side are direct calls to its API.
5. Prints a table "scenario | result | details" and exits with 1 on any FAIL. Services are stopped by
   process group and the temporary directory is removed. Logs: `e2e/.logs/{bootstrap,core,guard}.log`.

| Scenario | What is checked |
| --- | --- |
| honest payment | 55 EUR to a pharmacy from the customer's own history, own device → `passes: true` (WARN is confirmed first) |
| scam call → hold → operator verdict | the sample control case `cc_maria` (new `payment_id`, time = now) → a stopping action; then to `HOLD` by the actual state: `CHALLENGE` — alarming answers (options from `GET /v1/settings/decision-config`) → `HOLD`, case `ALARMING_ANSWER`; `COOLING_OFF` — review request → case `REVIEW_REQUEST` → operator `hold`. In `HOLD` a review request → 409. Operator `fraud_confirmed` → `sent.label = FRAUD`, `sent.watchlist = true`, payment `REJECTED`; active watchlist entry in the core with the case id; audit has `decision`, `mode`, `watchlist`; `GET /v1/audit/verify` → `ok: true` |
| watchlist | another customer, 2,000 EUR to the same payee → `applied_action = HOLD` |
| shadow mode | `PUT /v1/settings/mode` SHADOW, the same risky payment → `decision` is CHALLENGE/COOLING_OFF/HOLD, `applied_action = ALLOW`, `status = ALLOWED`, no case, guard keeps no state (`GET /v1/payments/{id}` → 404); the core log has `mode = SHADOW`, `applied_action = ALLOW` |
| reads | `GET /v1/serving/decisions`, `/v1/monitoring/timeseries`, `/v1/settings` with the read key → 200 |
| core outage | a stopped payment is created first; the core is stopped. With `GUARD_FAIL_MODE=open` a new payment → `PASSED_UNSCREENED`, `passes: true`, `unscreened_reason` in `core_unavailable`/`core_not_ready`/`core_timeout`; guard `/healthz`: `unscreened_since_start` +1; the payment is listed in `GET /v1/payments/unscreened`, no case. The earlier stopped payment does not pass: answers → 503, confirm → 409, the state is unchanged |

`E2E_READY_TIMEOUT_S` (default 180) — how long to wait for each service to become ready (the first
`uv run` may install dependencies).
