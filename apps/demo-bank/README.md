# demo-bank — демо-интерфейс поверх guard

Экран клиента (мобильное банковское приложение) и экран оператора (очередь кейсов). Работает
только с HTTP API сервиса `guard` (`guard/README.md`); ядро напрямую не вызывает.

Статика без сборки (`src/demo_bank/static/`: `index.html`, `app.js`, `i18n.js`, `style.css`) и
маленький сервер на FastAPI, который отдаёт статику и проксирует `/api/*` в guard. Ключи guard
подставляет сервер по маршруту, в браузер они не попадают:

| Браузер | guard | Ключ |
| --- | --- | --- |
| `/api/payments`, `/api/payments/{id}[/answers\|/confirm\|/cancel\|/review-request]` | то же без `/api` | `DEMO_GUARD_BANK_KEY` |
| `/api/cases[/{id}[/assign\|/resolve]]`, `/api/operator-log` | то же | `DEMO_GUARD_OPERATOR_KEY` (+ `X-Operator` из браузера) |
| `/api/healthz` | `/healthz` | — |
| всё остальное под `/api` | не проксируется (404) | |

`X-API-Key` из браузера отбрасывается. Если guard не отвечает — 502 `guard_unavailable`.

## Запуск

```
cd apps/demo-bank
uv sync
DEMO_FAKE=1 uv run demo-bank                 # без guard: http://localhost:8000
DEMO_GUARD_URL=http://localhost:8080 DEMO_GUARD_BANK_KEY=… DEMO_GUARD_OPERATOR_KEY=… uv run demo-bank
uv run pytest -p no:warnings
```

Docker (контекст — эта папка): `docker build -t demo-bank apps/demo-bank && docker run -p 8000:8000 -e DEMO_FAKE=1 demo-bank`.

## Переменные

| Переменная | По умолчанию | Смысл |
| --- | --- | --- |
| `DEMO_GUARD_URL` | `http://localhost:8080` | адрес guard |
| `DEMO_GUARD_BANK_KEY` | — | ключ маршрутов банка guard (`GUARD_BANK_KEY`) |
| `DEMO_GUARD_OPERATOR_KEY` | — | ключ маршрутов оператора guard (`GUARD_OPERATOR_KEY`) |
| `DEMO_GUARD_TIMEOUT_S` | `10` | таймаут вызова guard |
| `DEMO_FAKE` | — | `1` — встроенный поддельный guard в памяти, без сети |
| `DEMO_FAKE_COOLING_OFF_S` | `90` | длина паузы в fake-режиме (секунды, чтобы отсчёт доходил до конца на демо) |
| `DEMO_FAKE_MODE` | `LIVE` | `SHADOW` — fake ведёт себя как ядро в теневом режиме: решение считается, платёж проходит |
| `PORT` | `8000` | порт сервера |

## Fake-режим

`DEMO_FAKE=1`: сервер сам отвечает теми же маршрутами и формами, что guard. Решение — по сумме
(< 500 ALLOW, < 2 000 WARN, < 10 000 CHALLENGE, < 30 000 COOLING_OFF, иначе HOLD) или по выбору
«Fake guard decision» в «Demo: session signals» (заголовок `X-Demo-Scenario`, в настоящий guard
не уходит). Кейсы: HOLD → `PAYMENT_HOLD`, тревожный ответ → `ALARMING_ANSWER`, «ускорить паузу»
→ `REVIEW_REQUEST`; при старте в очереди один `MULE_ALERT`. Формы ответов — как у guard
(`show.reasons` с кодами, `GET /cases/{id}` с `card`). Fake играет и ядро, поэтому в карточке есть
страна и `•••• 1234` получателя — guard покажет их, только если их вернёт ядро.
Состояние в памяти, теряется при перезапуске.

## Сценарий демо

Откройте `http://localhost:8000/#both` — клиент слева, оператор справа (или две вкладки `#client` и `#operator`).

1. **Rent** (Andreas, 450 €) → «Money sent». Ядро пропустило, guard ничего не хранит.
2. **Concert tickets** (850 €) → предупреждение с причинами → «Send anyway» или «Cancel».
3. **Supplier invoice** (4 200 €) → вопросы. Честные ответы → «You can send it now». Ответ
   «Yes — the bank, police or support» → платёж на удержании, у оператора кейс «Alarming answer».
4. **Investment** (Maria, 15 000 €) → пауза с обратным отсчётом. «Contact support to speed this up»
   → у оператора кейс «Speed-up request» с приоритетом. Оператор: «Take case» → «Release» с
   комментарием → у клиента «You can send it now». Пауза сама не снимается: без оператора — только по таймеру.
5. **“Safe account” call** (Maria, 48 000 €, звонок) → «On hold until the bank checks it».
   Оператор: «Fraud — reject payment, payee to watchlist» → у клиента «Transfer stopped»; метка FRAUD и
   запись watchlist по `payment_id` уходят в ядро (через guard), что ушло — в уведомлении оператору.
6. Внизу экрана оператора — журнал действий; в карточке — ответы клиента, история платежа и журнал по кейсу.
7. `DEMO_FAKE=1 DEMO_FAKE_MODE=SHADOW` → в шапке «Core: SHADOW» и плашка «Shadow mode: decisions are
   logged, payments pass»; рискованные платежи проходят, у клиента видно, что решило бы ядро.

## Что показывается и откуда

- Статус клиента — опрос `GET /payments/{id}` раз в 3 с; отсчёт паузы считается в браузере от `show.confirm_from`.
- Причины: guard отдаёт `{code, text}` клиенту и `{code, weight, text}` оператору. `i18n.js` переводит
  по коду; неизвестный код — текст ядра как есть. Вопросы — по `question_id`, варианты — по коду.
- Карточка оператора — только из `GET /cases/{id}`: `case` (сумма, валюта, решение ядра, причины) и
  `card` (получатель без IBAN, ответы клиента, история платежа). `summary` не разбирается.
- Режим ядра в шапке — `core_mode` из `GET /healthz` guard (режим последнего решения) и `mode` из
  ответов по платежу; в `SHADOW` — заметная плашка.
- Интерфейс не обещает действий, которых система не делает: никого не уведомляет и не звонит.
  Если ядро советует связаться с доверенным лицом (`card.notify_trusted_contact`), оператор видит
  подсказку «Nobody has been notified automatically».
