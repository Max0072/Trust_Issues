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

`GET /healthz` — без ключа.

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

Метки в ядро: `fraud_confirmed` → FRAUD (платёж отклонён), `honest_confirmed` → HONEST,
`mule_confirmed` → MULE + `POST /v1/watchlist`, `not_mule` → NOT_MULE. `release` метку не ставит.
`hold` по кейсу переводит платёж в HOLD и открывает кейс `PAYMENT_HOLD`.

В хранилище, журнале и логах guard нет открытого IBAN: хранятся ответ ядра и идентификаторы.
