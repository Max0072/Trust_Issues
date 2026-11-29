# e2e — сквозная проверка всей системы

```sh
e2e/run.sh            # из любого каталога; нужны uv, python3, curl
```

Что делает:

1. Временный каталог данных (`mktemp -d`), ключи генерируются на месте, порты — свободные.
2. **demo-bank** — первым: его база — каталог образца (`DEMO_BANK_DATA=tests/fixtures/upload`), выгрузка для
   ядра с ключом `DEMO_EXPORT_KEY`; `BOC_*` сброшены, исполнение имитируется (`bank_sandbox: false`). Готовность —
   `GET /demo/config` (guard ещё нет).
3. **Ядро**: `ti bootstrap tests/fixtures/upload --force --no-serving` (только обучение,
   `TI_IBAN_HASH_KEY=ti-fixture-iban-key`), `ti serve` с ключами и `TI_BANK_URL`/`TI_BANK_KEY` на demo-bank:
   история клиентов пуста → ядро само забирает базу банка; ожидание `GET /readyz` = 200 (до конца
   инициализации — 503), `PUT /v1/settings/mode` → `LIVE`.
4. **guard** (`guard serve`) — на это ядро, ключ ядра = ключ данных, свои ключи банка и оператора,
   `GUARD_FAIL_MODE=open`; demo-bank уже смотрит на его адрес.
5. Сценарии `e2e/scenarios.py` (stdlib `urllib`, без pytest) — через `/api/bank/…` и `/api/operator/…`
   демо-банка, как браузер; проверки в ядре — прямыми запросами к его API.
6. Таблица «сценарий | итог | что получено», код выхода 1 при любом FAIL. Процессы гасятся по группам
   (trap), временный каталог удаляется. Логи: `e2e/.logs/{bootstrap,core,guard,demo-bank}.log`.

| Сценарий | Что проверяется |
| --- | --- |
| инициализация из базы банка | первым: `GET /v1/serving/sources/bank` — `init` `COMMITTED` при старте, `history_loaded`; в `/v1/status` одна SERVING-версия, история не пуста; `GET /demo/sync` банка — `loaded_at`, число клиентов и отпечаток те же; повтор `POST /v1/serving/sources/bank/datasets` → `UNCHANGED`, версий не прибавилось; платёж по шаблону «Usual payment» клиента банка проходит |
| честный платёж | Деспина, 55 EUR аптеке из своей истории, своё устройство → `passes: true` (WARN — после `confirm`), `execution.status = SIMULATED` |
| Деспина | контрольный случай `cc_maria` (новый `payment_id`, время — сейчас) → любое останавливающее действие (зависит от модели), исполнения нет; дальше по фактическому состоянию до HOLD: `CHALLENGE` — тревожные ответы (варианты из `GET /v1/settings/decision-config`, только повышают) → HOLD, кейс `ALARMING_ANSWER`; `COOLING_OFF` — «ускорить» → кейс `REVIEW_REQUEST` → оператор `hold`; в HOLD «ускорить» → 409, кейс оператора в очереди; `fraud_confirmed` → `sent.label = FRAUD`, `sent.watchlist = true`, платёж `REJECTED`; `GET /v1/serving/watchlist` — активная запись с `case_id` кейса; `GET /v1/audit` — события `decision`, `mode`, `watchlist`; `GET /v1/audit/verify` → `ok: true` |
| watchlist | Андреас, 2 000 EUR тому же получателю → `applied_action = HOLD` |
| SHADOW | `PUT /v1/settings/mode` SHADOW, тот же платёж Деспины → `decision` ∈ CHALLENGE/COOLING_OFF/HOLD, `applied_action = ALLOW`, `mode = SHADOW`, `status = ALLOWED`, кейсов нет, `GET /v1/payments/{id}` в guard — 404; в журнале ядра `mode = SHADOW`, `applied_action = ALLOW` |
| чтение | `GET /v1/serving/decisions`, `/v1/monitoring/timeseries`, `/v1/settings` ключом чтения → 200 |
| ядро остановлено | до остановки — платёж Деспины остановлен; ядро гасится (последним). guard в режиме `GUARD_FAIL_MODE=open`: новый платёж → 200, `status = PASSED_UNSCREENED`, `passes: true`, `unscreened_reason` из `core_unavailable`/`core_not_ready`/`core_timeout`, решения нет, `execution.status = SIMULATED`; `/healthz` guard: `unscreened_since_start` +1, `core_link.state` — недоступно; в `GET /v1/payments/unscreened` с `undelivered: true`, кейса нет. Ранее остановленный платёж не проходит: ответы → 503, `confirm` → 409, повтор `POST` и `GET` — то же состояние, `passes: false`, исполнения нет |

Переменные: `E2E_READY_TIMEOUT_S` (по умолчанию 180) — сколько ждать готовности каждого сервиса
(первый `uv run` может ставить зависимости).
