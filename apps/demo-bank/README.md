# demo-bank — демо-банк поверх guard

Экран клиента (мобильное банковское приложение), экран оператора (очередь кейсов) и бэкенд банка,
который исполняет платёж в песочнице Bank of Cyprus после того, как guard его пропустил.
Решения берутся только из HTTP API `guard` (`guard/README.md`); сервис ядра demo-bank не вызывает.

Разделение ответственности: ядро только решает, guard применяет решение (паузы, вопросы, кейсы),
деньги двигает банк — здесь это `demo_bank.bank` с адаптером `ti.sources.boc` из ядра (зависимость
по пути `../..`, как guard подключает ядро ради `ti.contracts`).

Статика без сборки (`src/demo_bank/static/`: `index.html`, `app.js`, `i18n.js`, `style.css`) и
сервер на FastAPI. У каждого экрана свой прокси к guard, ключи guard подставляет сервер, в браузер
они не попадают:

| Браузер | guard | Ключ |
| --- | --- | --- |
| экран клиента: `/api/bank/v1/payments`, `/api/bank/v1/payments/{id}[/answers\|/confirm\|/cancel\|/review-request]` | то же без `/api/bank` | `DEMO_GUARD_BANK_KEY` |
| экран оператора: `GET /api/operator/v1/cases`, `/api/operator/v1/cases/{id}[/assign\|/resolve]`, `/api/operator/v1/operator-log`, `GET /api/operator/v1/payments/unscreened` | то же без `/api/operator` | `DEMO_GUARD_OPERATOR_KEY` + `X-Operator: $DEMO_OPERATOR_NAME` |
| `/api/healthz` | `/healthz` | — |
| всё остальное под `/api` (в том числе `POST /api/operator/v1/cases`, операторские пути через `/api/bank` и наоборот) | не проксируется (404) | |

`X-API-Key` и `X-Operator` из браузера отбрасываются: имя оператора — настройка сервера. Создавать
алерты (`POST /v1/cases`) через демо нельзя. Если guard не отвечает — 502 `guard_unavailable`.

Ядро недоступно — не ошибка для клиента: guard (`GUARD_FAIL_MODE=open`) отвечает `PASSED_UNSCREENED`,
`passes: true`, банк исполняет платёж, клиент видит обычный успешный перевод. Экран «Service unavailable»
— только если не отвечает сам guard или он отклонил запрос (5xx, например 503 в режиме `closed`).

Демо открыто без пароля: экран оператора доступен любому, кто знает адрес. Закрыто только очевидное
(подмена имени оператора, создание произвольных алертов, операторские маршруты с экрана клиента).

## Исполнение платежа в банке

Маршруты самого банка (не guard):

| Маршрут | Что делает |
| --- | --- |
| `GET /bank/payments/{payment_id}/execution` | статус исполнения для экрана клиента |
| `GET /bank/boc/callback?state=…&code=…` | сюда BoC возвращает клиента после согласия |

1. Браузер отправляет запрос решения через `/api/bank/v1/payments`. Сервер запоминает поручение из
   тела запроса (данные банка, только в памяти процесса).
2. Как только ответ guard по этому платежу говорит `passes: true` (ALLOW сразу, в том числе в SHADOW,
   или CONFIRMED после подтверждения клиентом), сервер один раз запускает исполнение и добавляет в
   ответ поле `execution`:
   * BoC настроен → `initiate` в песочнице, `execution.consent_url` — ссылка согласия с одноразовым
     `state` (живёт 10 минут). Экран клиента открывает её в новой вкладке и сам опрашивает статус;
   * `BOC_*` не заданы → в банк ничего не уходит, экран пишет «Executed (simulated — bank sandbox not configured)».
3. Возврат `GET /bank/boc/callback`: `state` проверяется и сгорает; `code` → `execute` →
   `EXECUTED` (с номером банка) или `FAILED`; отказ в согласии → `NOT_AUTHORISED`; истёкший `state` → `EXPIRED`.

Статусы `execution.status`: `SIMULATED`, `AWAITING_CONSENT`, `EXECUTED`, `FAILED`, `NOT_AUTHORISED`,
`EXPIRED`, `UNCONFIRMED`. В ответах и журнале нет секретов, токенов и IBAN.

Сбои BoC: любой сбой инициации (таймаут, ошибка, странный ответ) → `FAILED`, ссылки согласия нет. Таймаут
одного вызова BoC в демо — 8 с (`BOC_TIMEOUT_S`), инициация — три вызова, так что телефон ждёт не дольше
~25 с. Отказ банка при `execute` или сбой обмена кода → `FAILED`. Таймаут или непонятный ответ `execute` →
один запрос статуса: `COMPLETED` → `EXECUTED`, иначе `UNCONFIRMED` («проверьте выписку», без «деньги не ушли»).
Если банк вернул клиента без `state` и ждёт ровно одно согласие — возврат относится к нему; при двух и
более — отказ. `BOC_CREDITOR_ACCOUNT_ID` (необязательно) — отправлять все платежи демо на один счёт
песочницы (например `351012345673`) вместо IBAN из формы.

Исход исполнения в guard не сообщается: у guard нет маршрута банка для этого. guard сам сообщает ядру
EXECUTED при CONFIRMED, а по ALLOW состояния не хранит.

В песочнице `BOC_REDIRECT_URI` должен совпадать с адресом возврата, записанным в приложении BoC
(`http://localhost:8000/bank/boc/callback` при локальном запуске). Счёт плательщика —
`BOC_DEBTOR_ACCOUNT_ID` (счёт песочницы; у персонажей демо счета выдуманные). Получатель — IBAN из
формы, банк получателя — `BOC_CREDITOR_BANK_ID` (по умолчанию BIC BoC), так что в песочнице
надёжнее всего пресет **Usual supplier** (кипрский IBAN).

## Запуск

```
cd apps/demo-bank
uv sync
DEMO_FAKE=1 uv run demo-bank                 # без guard: http://localhost:8000
DEMO_GUARD_URL=http://localhost:8080 DEMO_GUARD_BANK_KEY=… DEMO_GUARD_OPERATOR_KEY=… uv run demo-bank
# + исполнение в песочнице BoC:
BOC_CLIENT_ID=… BOC_CLIENT_SECRET=… BOC_SUBSCRIPTION_ID=… BOC_DEBTOR_ACCOUNT_ID=… \
  BOC_REDIRECT_URI=http://localhost:8000/bank/boc/callback DEMO_FAKE=1 uv run demo-bank
uv run pytest -p no:warnings
```

`uv sync` ставит и ядро (`ti`) как зависимость по пути — ради адаптера `ti.sources.boc`.

Docker (контекст — корень репозитория, в образ копируются корневой `pyproject.toml`, `docs/BUILD.md` и
`src/ti`, как в `guard/Dockerfile`): `docker build -f apps/demo-bank/Dockerfile -t demo-bank . && docker run -p 8000:8000 -e DEMO_FAKE=1 demo-bank`.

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
| `DEMO_OPERATOR_NAME` | `demo.operator` | имя оператора для guard (`X-Operator`); из браузера не берётся |
| `BOC_CLIENT_ID`, `BOC_CLIENT_SECRET`, `BOC_SUBSCRIPTION_ID` | — | приложение и подписка песочницы BoC |
| `BOC_REDIRECT_URI` | — | адрес возврата после согласия: `<адрес demo-bank>/bank/boc/callback` |
| `BOC_DEBTOR_ACCOUNT_ID` | — | счёт песочницы, с которого исполняются платежи |
| `BOC_BASE_URL`, `BOC_TIMEOUT_S`, `BOC_CREDITOR_BANK_ID` | адаптер / BIC BoC | необязательные |
| `PORT` | `8000` | порт сервера |

Пять обязательных `BOC_*` заданы все — исполнение в песочнице; не хватает хоть одной — исполнение
имитируется и экран так и пишет.

## Fake-режим

`DEMO_FAKE=1`: сервер сам отвечает теми же маршрутами и формами, что guard. Решение — по сумме
(< 500 ALLOW, < 2 000 WARN, < 10 000 CHALLENGE, < 30 000 COOLING_OFF, иначе HOLD) или по выбору
«Fake guard decision» в «Demo: session signals» (заголовок `X-Demo-Scenario`, в настоящий guard
не уходит). Сценарий из «Demo controls» сам выставляет ожидаемый исход ядра (Rent и Usual supplier — ALLOW,
Supplier invoice — CHALLENGE, Concert tickets — WARN, Investment — COOLING_OFF, “Safe account” — HOLD); «Core down» — ядро не отвечает, платёж проходит без проверки (`PASSED_UNSCREENED`),
счётчик и `core_link` в `/healthz`, список `GET /v1/payments/unscreened`. После `hold`/`keep` по платежу в HOLD, если других открытых кейсов по нему нет,
заводится новый `PAYMENT_HOLD` — платёж не выпадает из очереди. Кейсы: HOLD → `PAYMENT_HOLD`, тревожный ответ → `ALARMING_ANSWER`, «ускорить паузу»
→ `REVIEW_REQUEST`; при старте в очереди один `MULE_ALERT`. Формы ответов — как у guard
(`show.reasons` с кодами, `GET /v1/cases/{id}` с `card`). Fake играет и ядро, поэтому в карточке есть
страна и `•••• 1234` получателя — guard покажет их, только если их вернёт ядро.
Состояние в памяти, теряется при перезапуске.

## Сценарий демо

Откройте `http://localhost:8000/#both` — клиент слева, оператор справа (или две вкладки `#client` и `#operator`).

Персоны и получатели — из отдельного демо-датасета `datalab/data/upload/demo-personas` (Maria
`demo_maria`, Andreas `demo_andreas`, Alex `demo_alex`; в ядро он загружается как SERVING-история, его
`control_cases.json` — те же сценарии). Порядок карточек в «Demo controls»:

1. **Rent** (Andreas, 450 € Elena Georgiou, которой он платил 8 раз) → «Transfer approved».
2. **Usual supplier** (Andreas, 12 000 € привычному поставщику) → «Transfer approved» и статус исполнения в банке: ссылка «Approve in the
   bank» (BoC настроен) или «Executed (simulated — bank sandbox not configured)». Ядро пропустило, guard
   ничего не хранит, платёж исполняет банк.
3. **Supplier invoice** (тот же поставщик, 12 000 €, новый IBAN, VoP «close match») → вопросы. Честные ответы → «You can send it now». Ответ
   «Yes — the bank, police or support» → платёж на удержании, у оператора кейс «Alarming answer».
4. **Concert tickets** (Alex, 850 €) → предупреждение с причинами → «Send anyway» или «Cancel».
5. **Investment** (Maria, 15 000 €) → пауза с обратным отсчётом. «Contact support to speed this up»
   → у оператора кейс «Speed-up request» с приоритетом. Оператор: «Take case» → «Release» с
   комментарием → у клиента «You can send it now». Пауза сама не снимается: без оператора — только по таймеру.
6. **“Safe account” call** (Maria, 48 000 € со своего текущего счёта на счёт Alex Ioannou, внутренний перевод, звонок) → «On hold until the bank checks it».
   Оператор: «Fraud — reject payment, payee to watchlist» → у клиента «Transfer stopped»; метка FRAUD и
   запись watchlist по `payment_id` уходят в ядро (через guard), что ушло — в уведомлении оператору.
7. Внизу экрана оператора — журнал действий; в карточке — ответы клиента, история платежа и журнал по кейсу.
8. «Fake guard decision» → «Core down» (или настоящий guard при остановленном ядре) → у клиента обычный
   «Transfer approved» и исполнение; в «Demo controls» в «Last transfer» — «passed without screening»;
   у оператора красная плашка «Fraud checks unavailable — payments pass unscreened» со счётчиком и внизу
   список «Passed without screening» (кейсов нет).
9. `DEMO_FAKE=1 DEMO_FAKE_MODE=SHADOW` → в шапке «Core: SHADOW» и плашка «Shadow mode: decisions are
   logged, payments pass»; рискованные платежи проходят, у клиента видно, что решило бы ядро.

## Что показывается и откуда

- Статус клиента — опрос `GET /v1/payments/{id}` раз в 3 с; отсчёт паузы считается в браузере от `show.confirm_from`.
  После `passes: true` — опрос `GET /bank/payments/{id}/execution`, пока банк ждёт согласия клиента.
- Причины: guard отдаёт `{code, text}` клиенту и `{code, weight, text}` оператору. `i18n.js` переводит
  по коду; неизвестный код — текст ядра как есть. Вопросы — по `question_id`, варианты — по коду.
- Карточка оператора — только из `GET /v1/cases/{id}`: `case` (сумма, валюта, решение ядра, причины) и
  `card` (получатель без IBAN, ответы клиента, история платежа). `summary` не разбирается.
- Режим ядра в шапке — `core_mode` из `GET /healthz` guard (режим последнего решения) и `mode` из
  ответов по платежу; в `SHADOW` — заметная плашка.
- Плашка «Fraud checks unavailable» в консоли оператора — `core_link.state` и `unscreened_since_start` из
  `GET /healthz` guard; список и бейдж «Unscreened: N» — `GET /v1/payments/unscreened` (`total`).
- Интерфейс не обещает действий, которых система не делает: никого не уведомляет и не звонит.
  Если ядро советует связаться с доверенным лицом (`card.notify_trusted_contact`), оператор видит
  подсказку «Nobody has been notified automatically».
