# guard — образец стороны банка: применение решений ядра

Это не часть сервиса, а пример той половины, которую интегратор (банк) пишет у себя: её можно взять
за основу или заменить своей. Ядро (`ti`) решает;
guard применяет `applied_action`: ведёт остановленный платёж и его сроки, вопросы клиенту,
запрос «ускорить паузу», очередь кейсов и решения оператора, а итог возвращает в ядро меткой,
исходом платежа и записью watchlist. Связь только по HTTP API ядра, в одну сторону.
Из ядра импортируются только типы `ti.contracts`.

Данные клиентов в guard не попадают и через него не идут: историю клиентов ядро получает загрузкой
датасета или забирает выгрузку банка напрямую (`/v1/serving/sources/bank`). guard видит только запросы платежей.

## Запуск

```
cd guard
uv sync
GUARD_ALLOW_NO_AUTH=1 GUARD_CORE_URL=http://localhost:8000 uv run guard serve   # или: uv run uvicorn guard.api:app
uv run pytest -p no:warnings
```

Docker (контекст — корень репозитория): `docker build -f guard/Dockerfile .`

## Переменные

| Переменная | По умолчанию | Смысл |
| --- | --- | --- |
| `GUARD_DATA_DIR` | `./guard-data` | файлы хранилища (платежи, кейсы, журнал оператора) |
| `GUARD_CORE_URL` | `http://localhost:8000` | адрес ядра |
| `GUARD_CORE_KEY` | — | ключ данных ядра (`TI_DATA_KEY`) |
| `GUARD_CORE_TIMEOUT_S` | `5` | таймаут одного вызова ядра (секунды): дольше банк не ждёт решения — нет ответа, значит ядро недоступно. Должен быть меньше таймаута банка на вызов guard |
| `GUARD_FAIL_MODE` | `open` | что делать с новым платежом, если решения ядра нет: `open` — пропустить без проверки (`PASSED_UNSCREENED`), `closed` — ответить 503 `core_unavailable` (платёж не проходит) |
| `GUARD_BANK_KEY` | — | `X-API-Key` маршрутов банка |
| `GUARD_OPERATOR_KEY` | — | `X-API-Key` маршрутов оператора (+ заголовок `X-Operator`); должен отличаться от ключа банка, иначе guard не стартует |
| `GUARD_ALLOW_NO_AUTH` | — | `1` — старт без ключей (разработка) |
| `GUARD_CHALLENGE_TTL_MIN` | `30` | срок ответа на вопросы, если его нет у ядра |
| `GUARD_COOLING_OFF_DEFAULT_H` | `24` | пауза, если ядро не прислало `cooling_off_hours` |
| `GUARD_CONFIRM_WINDOW_H` | `48` | сколько ждать подтверждения после конца паузы и после WARN (крайний срок) |
| `PORT` | `8080` | порт `guard serve` |

## Маршруты

Банк (`X-API-Key: $GUARD_BANK_KEY`):

- `POST /v1/payments` — тело как у `POST /v1/serving/decisions` ядра; решение, состояние и что показать клиенту. Повтор с тем же `payment_id` и тем же телом — то же состояние; с другим телом — 409 (guard хранит HMAC-отпечаток тела, ключ — `GUARD_BANK_KEY`; после смены ключа повтор старого платежа тоже даст 409). Решения ядра нет → см. «Ядро недоступно» (по умолчанию платёж проходит без проверки). `payment_id` `unscreened` и `expire-due` заняты маршрутами (400).
- `GET /v1/payments/{id}`, `POST /v1/payments/{id}/answers`, `/confirm`, `/cancel`, `/review-request`.

Оператор (`X-API-Key: $GUARD_OPERATOR_KEY`, `X-Operator: <имя>`):

- `GET /v1/cases?status=&kind=&assignee=&offset=&limit=`, `GET /v1/cases/{id}`
- `POST /v1/cases` — алерт ядра по дропу: `{"kind": "MULE_ALERT", "alert": <MuleAlert>}`
- `POST /v1/cases/{id}/assign` `{"assignee": "..."}`, `POST /v1/cases/{id}/resolve` `{"decision": "...", "comment": "...", "takeover": false}`.
  Решить кейс может его исполнитель (`assignee`); кейс без исполнителя — любой оператор; чужой — только
  с `takeover: true` (иначе 403 `not_assignee`), перехват пишется в журнал (`action: takeover`) и в
  `resolution.takeover_from`. Ответ: `{"case", "payment", "sent": {"label", "watchlist"}, "undelivered": [{"what", "message"}]}`.
- `POST /v1/payments/expire-due` — зафиксировать истёкшие сроки, закрыть их кейсы, создать недостающие
  кейсы HOLD и дослать недоставленные исходы. Ответ `{"expired", "reported", "rejected", "pending",
  "cases_opened"}` (списки `payment_id`). Фоновых потоков нет: вызывать по расписанию снаружи (cron).
- `GET /v1/payments/unscreened?offset=&limit=` — платежи, пропущенные без проверки, новые первыми:
  `{"items": [{payment_id, customer_id, debtor_account_id, amount, currency, creditor_name, requested_at,
  passed_at, unscreened_reason, core_error, outcome_reported, outcome_error, undelivered}], "total",
  "offset", "limit", "since_start", "undelivered"}`. Открытого IBAN нет.
- `GET /v1/operator-log` — журнал действий (только добавление): `create`, `assign`, `resolve`, `takeover`,
  `expire_due`; от имени `guard` — `close` (кейс закрыт: платёж отменён или истёк), `core_rejected`
  (ядро отклонило исход или запись watchlist; у записи есть `payment_id`) и `unscreened` (платёж пропущен
  без проверки: причина, сумма, клиент).

`GET /healthz` — без ключа: `{"status", "core_mode", "core_mode_at", "fail_mode", "core_link",
"unscreened_since_start"}`. `core_mode` — режим (`SHADOW`/`LIVE`) последнего решения ядра, которое видел
guard (до первого решения — `null`); `core_link` — `{"state", "at", "since"}` по последнему вызову ядра и
по короткой пробе `GET /readyz` ядра, которую делает сам `/healthz` (таймаут 0,5 с, не чаще раза в 3 с,
хранилище и платежи не блокирует): `unknown` (ни вызовов, ни пробы ещё не было), `ok`, `core_unavailable`,
`core_not_ready`, `core_timeout`. Поэтому баннер оператора появляется и снимается в пределах нескольких
секунд после падения, подъёма или выпуска моделей ядра, даже без платежей;
`unscreened_since_start` — сколько платежей пропущено без проверки с момента старта. Всё — в памяти процесса.

## Ядро недоступно (fail-open)

Решение владельца: антифрод не останавливает платежи банка, когда сам недоступен. Если по новому
платежу решения ядра получить не удалось, в режиме `GUARD_FAIL_MODE=open` (по умолчанию) `POST /v1/payments`
отвечает 200: `status: PASSED_UNSCREENED`, `passes: true`, `decision`/`decision_id`/`applied_action`/`mode` —
`null`, `unscreened_reason`:

| Что с ядром | `unscreened_reason` |
| --- | --- |
| нет соединения, 5xx, ответ не по контракту | `core_unavailable` |
| 503 `not_ready` (ядро без выпущенных моделей решений не принимает) | `core_not_ready` |
| нет ответа за `GUARD_CORE_TIMEOUT_S` | `core_timeout` |

Не пропускаются: 4xx от ядра (неверный запрос, 401/403 из-за ключа — ошибка настройки) → 422
`core_rejected`, как раньше; режим `closed` → 503 `core_unavailable`.

Пропущенный платёж сохраняется (`unscreened/<payment_id>.json`: клиент, счёт, сумма, имя получателя, время,
причина — без открытого IBAN), пишется в журнал (`unscreened`), кейса не создаёт. Повтор с тем же
`payment_id` отдаёт то же (ядро не спрашивается снова); `GET /v1/payments/{id}` — тот же вид;
`confirm`/`cancel`/`answers`/`review-request` — 409. Исход `EXECUTED`:

- `core_unavailable`, `core_not_ready` — ядро этого платежа не видело, исход ему не шлётся вовсе:
  `outcome_not_sent: "not sent: core never saw this payment"` (не ошибка, не `undelivered`);
- `core_timeout` — ядро могло успеть решить, исход шлётся позже (не в том же запросе — банк уже ждал):
  пока ядро недоступно — `undelivered: [{"what": "outcome"}]` и повтор при обращении к платежу или
  `POST /v1/payments/expire-due`; 404 — у ядра решения нет: `outcome_not_sent: "not sent: core has no
  decision for this payment"`, без повтора и без `core_rejected`; другой 4xx — `outcome_error` и
  `core_rejected` в журнале, без повтора. `expire-due` перечисляет такие платежи в `not_sent`.

Уже остановленные платежи отказ ядра не ослабляет: WARN, CHALLENGE, COOLING_OFF и HOLD остаются в своём
состоянии со своими сроками; `answers` при недоступном ядре — 503 (состояние не меняется), подтвердить
раньше срока — 409, повтор `POST /v1/payments` отдаёт сохранённое состояние, а не пропуск.

## Что показать клиенту (`show` в ответах `/v1/payments`)

- `reasons: [{code, text}]` — код из справочника ядра и текст ядра как есть; язык интерфейс выбирает по коду.
- `questions: [{question_id, text, options}]` — `options` — коды ответов; пометки «тревожный» нет.
- `confirm_from`, `expires_at`.

Вопросы, `expires_at` и `can_confirm_from` берутся из ответа решения ядра; если их там нет —
вопросы и срок из `GET /v1/settings/decision-config`, пауза и крайний срок — из настроек guard.

## Карточка кейса (`GET /v1/cases/{id}`)

`{"case": Case, "payment": PaymentView | null, "card": PaymentCard | null}`. В `case` — `amount`,
`currency`, `core_decision`, `reasons` (код, вес, текст), `sent` (что уже доставлено в ядро).
`card` (для кейсов по платежу): сумма, валюта, имя получателя, страна и `•••• 1234` (только если ядро
вернуло `creditor_country` / `creditor_iban_last4`), решение ядра и применяемое действие, режим,
причины, вопросы и ответы клиента, `history` — события платежа (`opened`, `answered`,
`raised_by_answers`, `operator_release|hold|reject`, `confirmed`, `cancelled`, `expired`) с состоянием
после события, `notify_trusted_contact` (рекомендация ядра; guard никого не уведомляет). `summary` —
только для людей, разбирать его не нужно.

## Состояния платежа

| `applied_action` | Состояние | Что дальше |
| --- | --- | --- |
| ALLOW | `ALLOWED` (не хранится) | платёж проходит |
| — (решения ядра нет, `GUARD_FAIL_MODE=open`) | `PASSED_UNSCREENED` | платёж проходит без проверки; кейса нет, виден оператору в `GET /v1/payments/unscreened` |
| WARN | `WARNED` | предупреждение; подтвердить можно сразу; без подтверждения до `GUARD_CONFIRM_WINDOW_H` → `EXPIRED` |
| CHALLENGE | `AWAITING_ANSWERS` → `READY_TO_CONFIRM` | без ответа до срока → `EXPIRED` (отмена) |
| COOLING_OFF | `COOLING_OFF` → `READY_TO_CONFIRM` | подтвердить раньше срока нельзя (409); после крайнего срока → `EXPIRED` |
| HOLD | `HOLD` | ждёт оператора, срока нет |

Итоговые: `CONFIRMED` (исход EXECUTED), `CANCELLED`, `EXPIRED` (CANCELLED), `REJECTED` (REJECTED).
Сроки не отслеживаются таймерами: истечение фиксируется при следующем обращении к платежу или
вызовом `POST /v1/payments/expire-due`, тогда же исход уходит в ядро (ядро недоступно — повтор при
следующем обращении или вызове). Если ядро отклонило исход (4xx, например 409 «уже записан другой
исход»), платёж не помечается доставленным: `outcome_reported: false`, `outcome_error` в ответе,
`outcome_rejected` в карточке, запись `core_rejected` в журнале; автоматического повтора нет.
Отмена клиентом и истечение закрывают открытые кейсы платежа (`resolution.auto: true`, оператор `guard`).

## Кейсы и решения оператора

| Кейс | Источник | Решения |
| --- | --- | --- |
| `PAYMENT_HOLD` | платёж в HOLD | `release`, `keep`, `hold`, `fraud_confirmed`, `honest_confirmed` |
| `ALARMING_ANSWER` | ядро подняло решение после ответов | те же |
| `REVIEW_REQUEST` | клиент на паузе просит проверку (повтор — тот же кейс) | `release`, `keep`, `hold` |
| `MULE_ALERT` | `POST /v1/cases` | `mule_confirmed`, `not_mule` |

Метки в ядро: `fraud_confirmed` → FRAUD (платёж отклонён) + получатель в `POST /v1/serving/watchlist` по
`payment_id`, `honest_confirmed` → HONEST, `mule_confirmed` → MULE + `POST /v1/serving/watchlist` по `account_id`,
`not_mule` → NOT_MULE. `release` метку не ставит. Тело watchlist: `payment_id` или `account_id` (ровно
один субъект, как требует ядро), `source`, `reason`, `case_id`, `added_at`.

Повтор после сбоя: каждая доставка (метка, watchlist) отмечается в кейсе (`case.sent`) сразу после
успеха, так что повтор того же решения шлёт только недошедшее. Повтор с другим решением после
частичной доставки — 409. Если метка ушла, а запись watchlist ядро отклонило (4xx), кейс всё равно
решается: отказ — в `case.sent.watchlist_rejected`, в `undelivered` ответа и в журнале (`core_rejected`).

Кейс помнит применяемое действие платежа на момент открытия (`case.payment_action`). Если с тех пор
платёж перешёл в другое действие (например, тревожный ответ поставил HOLD, пока висел запрос
«ускорить паузу»), `release`/`hold`/метка по этому кейсу — 409 с объяснением; закрыть его можно `keep`.

Платёж в HOLD всегда в очереди: если после решения (`hold`, `keep`) у него не осталось открытого кейса
`PAYMENT_HOLD` или `ALARMING_ANSWER`, guard открывает новый `PAYMENT_HOLD`.

## Хранилище

Файловое хранилище рассчитано на **один процесс** guard: `transaction()` — блокировка внутри процесса,
отката нет; несколько экземпляров над одной папкой дадут гонки и одинаковые `case_id`. Для нескольких
экземпляров нужна реализация `GuardStore` на Postgres с настоящей транзакцией.

Без отката порядок записей выбран так, чтобы сбой посередине чинился повтором:
- платёж пишется раньше своего кейса, номер кейса заранее в `case_ids`: сбой между записями даёт
  платёж со ссылкой на ещё не созданный кейс (не кейс без платежа); следующее обращение к платежу или
  `expire-due` создаёт кейс с этим номером;
- `resolve`: ядро → решение закреплено в кейсе (`sent.decision`) → платёж (событие истории с `case_id`)
  → новый кейс HOLD, если нужен → журнал → кейс `RESOLVED`. Повтор того же решения видит по `case_id`
  в истории платежа, что оно уже применено, и доделывает остальное; другое решение — 409.

В хранилище, журнале и логах guard нет открытого IBAN: хранятся ответ ядра, идентификаторы и имя
получателя (для карточки оператора).
