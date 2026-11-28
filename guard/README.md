# guard — применение решений ядра

Второй сервис Trust Issues (`docs/BUILD-2.md`, «Граница двух сервисов»). Ядро (`ti`) решает;
guard применяет `applied_action`: ведёт остановленный платёж и его сроки, вопросы клиенту,
запрос «ускорить паузу», очередь кейсов и решения оператора, а итог возвращает в ядро меткой,
исходом платежа и записью watchlist. Связь только по HTTP API ядра, в одну сторону.
Из ядра импортируются только типы `ti.contracts`.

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
| `GUARD_CORE_TIMEOUT_S` | `5` | таймаут вызова ядра |
| `GUARD_BANK_KEY` | — | `X-API-Key` маршрутов банка |
| `GUARD_OPERATOR_KEY` | — | `X-API-Key` маршрутов оператора (+ заголовок `X-Operator`) |
| `GUARD_ALLOW_NO_AUTH` | — | `1` — старт без ключей (разработка) |
| `GUARD_CHALLENGE_TTL_MIN` | `30` | срок ответа на вопросы, если его нет у ядра |
| `GUARD_COOLING_OFF_DEFAULT_H` | `24` | пауза, если ядро не прислало `cooling_off_hours` |
| `GUARD_CONFIRM_WINDOW_H` | `48` | сколько ждать подтверждения после конца паузы (крайний срок) |
| `PORT` | `8080` | порт `guard serve` |

## Маршруты

Банк (`X-API-Key: $GUARD_BANK_KEY`):

- `POST /payments` — тело как у `POST /v1/decision` ядра; решение, состояние и что показать клиенту. Повтор с тем же `payment_id` — то же состояние. Ядро недоступно → 503.
- `GET /payments/{id}`, `POST /payments/{id}/answers`, `/confirm`, `/cancel`, `/review-request`.

Оператор (`X-API-Key: $GUARD_OPERATOR_KEY`, `X-Operator: <имя>`):

- `GET /cases?status=&kind=&assignee=&offset=&limit=`, `GET /cases/{id}`
- `POST /cases` — алерт ядра по дропу: `{"kind": "MULE_ALERT", "alert": <MuleAlert>}`
- `POST /cases/{id}/assign` `{"assignee": "..."}`, `POST /cases/{id}/resolve` `{"decision": "...", "comment": "..."}`
- `GET /operator-log` — журнал действий оператора (только добавление).

`GET /healthz` — без ключа: `{"status", "core_mode", "core_mode_at"}`, где `core_mode` — режим
(`SHADOW`/`LIVE`) последнего решения ядра, которое видел guard (в памяти процесса; до первого решения — `null`).

## Что показать клиенту (`show` в ответах `/payments`)

- `reasons: [{code, text}]` — код из справочника ядра и текст ядра как есть; язык интерфейс выбирает по коду.
- `questions: [{question_id, text, options}]` — `options` — коды ответов; пометки «тревожный» нет.
- `confirm_from`, `expires_at`.

Вопросы, `expires_at` и `can_confirm_from` берутся из ответа решения ядра; если их там нет —
вопросы и срок из `GET /v1/decision-config`, пауза и крайний срок — из настроек guard.

## Карточка кейса (`GET /cases/{id}`)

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
| WARN | `WARNED` | предупреждение; подтвердить можно сразу |
| CHALLENGE | `AWAITING_ANSWERS` → `READY_TO_CONFIRM` | без ответа до срока → `EXPIRED` (отмена) |
| COOLING_OFF | `COOLING_OFF` → `READY_TO_CONFIRM` | подтвердить раньше срока нельзя (409); после крайнего срока → `EXPIRED` |
| HOLD | `HOLD` | ждёт оператора, срока нет |

Итоговые: `CONFIRMED` (исход EXECUTED), `CANCELLED`, `EXPIRED` (CANCELLED), `REJECTED` (REJECTED).
Сроки не отслеживаются таймерами: истечение фиксируется при следующем обращении к платежу,
тогда же исход уходит в ядро (если ядро было недоступно — повтор при следующем обращении).

## Кейсы и решения оператора

| Кейс | Источник | Решения |
| --- | --- | --- |
| `PAYMENT_HOLD` | платёж в HOLD | `release`, `keep`, `hold`, `fraud_confirmed`, `honest_confirmed` |
| `ALARMING_ANSWER` | ядро подняло решение после ответов | те же |
| `REVIEW_REQUEST` | клиент на паузе просит проверку (повтор — тот же кейс) | `release`, `keep`, `hold` |
| `MULE_ALERT` | `POST /cases` | `mule_confirmed`, `not_mule` |

Метки в ядро: `fraud_confirmed` → FRAUD (платёж отклонён) + получатель в `POST /v1/watchlist` по
`payment_id`, `honest_confirmed` → HONEST, `mule_confirmed` → MULE + `POST /v1/watchlist` по `account_id`,
`not_mule` → NOT_MULE. `release` метку не ставит. Тело watchlist: `payment_id` или `account_id` (ровно
один субъект, как требует ядро), `source`, `reason`, `case_id`, `added_at`.

Повтор после сбоя: каждая доставка (метка, watchlist) отмечается в кейсе (`case.sent`) сразу после
успеха, так что повтор того же решения шлёт только недошедшее. Повтор с другим решением после
частичной доставки — 409.
`hold` по кейсу переводит платёж в HOLD и открывает кейс `PAYMENT_HOLD`.

В хранилище, журнале и логах guard нет открытого IBAN: хранятся ответ ядра, идентификаторы и имя
получателя (для карточки оператора).
