# demo-bank — демо-банк поверх guard

Экран клиента (мобильное банковское приложение), экран оператора (очередь кейсов) и бэкенд банка,
который исполняет платёж в песочнице Bank of Cyprus после того, как guard его пропустил.
Решения берутся только из HTTP API `guard` (`guard/README.md`); сервис ядра demo-bank не вызывает.

## База банка

Банк — владелец данных клиентов. У демо-банка своя база: папка датасета в формате загрузки ядра
(`customers`, `accounts`, `payees`, `payments`, `transactions`, `devices`, `sessions`, `labels` в Parquet и
`control_cases.json`). Путь — `DEMO_BANK_DATA`; по умолчанию — небольшая база внутри пакета
`src/demo_bank/bankdata/` (копия `datalab/data/upload/demo-clients-53`: 53 клиента — три персоны
`demo_despina`/`demo_andreas`/`demo_alex` и 50 клиентов из синтетического мира; попадает в Docker-образ). Читается
pandas/pyarrow, которые и так ставятся с ядром. Другие люди — другая папка, без правок кода.

В коде демо-банка нет ни клиентов, ни получателей, ни готовых платежей — всё выводится из базы
(`demo_bank.bankdb`):

| Маршрут | Что отдаёт |
| --- | --- |
| `GET /demo/customers?q=&offset=&limit=` | клиенты постранично (до 100), закреплённые (`DEMO_PINNED_CUSTOMERS`) первыми; поиск по имени, id, занятости, `retail`/`sme`: `customer_id`, имя, возраст, занятость, сегмент (`customer_type`), баланс основного счёта, число получателей (без своих счетов), `pinned` |
| `GET /demo/customers/{customer_id}` | клиент как его знает банк: основной счёт (тот, с которого он платит чаще всего), баланс, устройство, `payer` (медиана и p95 его платежей другим, платежей в месяц, основной канал, платформа доверенного устройства), `quick_amounts`, получатели (IBAN, страна, BIC, сколько раз платил, когда и сколько в последний раз, обычная сумма), шаблоны сценариев |
| `GET /demo/new-payee?country=&kind=person\|company\|crypto` | новый случайный получатель: правдоподобное имя и валидный IBAN страны (длина, контрольные цифры mod 97), которого нет в базе банка и который ещё не выдавался; 422 с причиной, если не из чего сделать |
| `GET /demo/sync` | когда сервис последний раз забрал выгрузку: `loaded_at`, `customers`, `fingerprint` (в fake — `skipped`) |
| `GET /bank/export/manifest`, `GET /bank/export/files/{name}` | выгрузка базы для сервиса: файлы как есть, sha256 каждого и отпечаток всей выгрузки; только чтение, `X-API-Key: $DEMO_EXPORT_KEY` (не задан — 503, выгрузка выключена) |

Баланс — последний `balance_after` по счёту в `transactions`, иначе поле `balance` счёта; нет ни того,
ни другого — экран показывает «—» и проверку «не хватает денег» не делает.

**Инициализация сервиса из базы банка.** Сервис забирает, банк не толкает: ядро с `TI_BANK_URL` (адрес
demo-bank) и `TI_BANK_KEY` (= `DEMO_EXPORT_KEY`) при старте с пустой историей клиентов само скачивает
выгрузку и фиксирует её как SERVING-версию (`/v1/serving/sources/bank`, `ti sources bank init`). Когда
сервис забрал все файлы выгрузки, банк это запоминает, и в Demo controls видно «Service loaded N customers ·
HH:MM» (иначе — «Service has not connected yet»). Демо-банк к ядру сам не ходит; guard в передаче данных
не участвует. Повторная инициализация другим набором **заменяет** историю из банка: в истории клиентов участвует
только последняя версия с `source` `bank:…` (`pipeline.serving_bases`), прежние не удаляются, но не складываются
с новой (id персон не задваиваются); SERVING-версии других источников (BoC, загрузки через API) остаются.

**Шаблоны сценариев** применяются к выбранному клиенту и заполняются из его данных (суммы — не больше
баланса; шаблон, который нечем заполнить, серый, с причиной):

| Шаблон | Получатель | Сумма | Сигналы |
| --- | --- | --- | --- |
| Usual payment | самый частый получатель клиента | медиана его платежей этому получателю | — |
| Same payee, new bank details | имя самого частого получателя, другой (валидный) IBAN той же страны | та же | IBAN pasted, VoP close match |
| New payee, purchase | получатель, которому клиент не платил (сохранённый в банке, иначе любой из базы банка) | медиана его обычных платежей | — |
| Investment | криптоплощадка (`institution_type` CRYPTO_VASP) среди получателей банка, которой он не платил | доля баланса: 30 %, но не меньше трёх обычных сумм и не больше 60 % | — |
| “Safe account” call | самый новый счёт другого клиента банка, которому он не платил (внутренний перевод) | ~90 % баланса, округлённо вниз | on a phone call, IBAN pasted |

«Known payee · paid N times» / «New payee» считается по получателям выбранного клиента для IBAN, который
сейчас в форме (и при ручном вводе, и при смене клиента). «Payee added just now» по умолчанию включён для
получателя, которому клиент не платил, и выключен для известного; ведущий может переключить его вручную.
Поле «To» подсказывает реальных получателей клиента; выбор имени подставляет IBAN. Всё остаётся
редактируемым после шаблона.

**Меню клиентов и свободные платежи.** В Demo controls (пульт ведущего, справа от телефона; в узком окне
сворачивается) — все клиенты банка с поиском, три персоны закреплены сверху; выбор сразу переключает телефон.
Под списком — карточка «кто это» из `payer`: обычная сумма (медиана, p95), платежей в месяц (число платежей
другим / месяцы между первым и последним `requested_at`), канал (`payments.channel`, самый частый) и платформа
устройства (`devices.platform` доверенного устройства). Пустые значения не показываются.

В телефоне под «To» — **Recent**: три последних получателя (по `last_paid_at`; страна из IBAN, BIC из
`payees.bank_bic` или `payments.creditor_bic`, последняя сумма и когда); тап подставляет имя и IBAN. **All payees** —
полный список с поиском. Ручной ввод остаётся. Под суммой — быстрые кнопки из `quick_amounts`: **Usual** (медиана),
**Large** (p95 × 3, округлено вниз), **Almost all** (90 % баланса, округлено вниз); проверка баланса остаётся.

**New payee** (пульт): страна (CY, LT, GR, DE, GB, MT, EE, BG) и тип. Person/company — раскладка IBAN (код банка
и длина) копируется с IBAN обычного банка этой страны из базы банка, цифры счёта случайные, контрольные
пересчитываются; если в базе нет банка страны (сейчас LT, MT, EE) — распространённый код банка страны
(`BANK_FALLBACK`). Crypto / payment app — код банка (`ti.contracts.entities.iban_bank_code`) берётся с IBAN
получателя, которого база банка относит к `CRYPTO_INSTITUTIONS` ядра (CRYPTO_VASP, EMI): сейчас есть для LT, MT, EE;
для CY, GR, DE, GB, BG такого кода нет — кнопка неактивна с причиной. Ядро определяет `institution_type` по самому
IBAN в истории (таблица payees), а не по коду банка, поэтому для нового, никому не известного IBAN оно увидит
UNKNOWN; fake ведёт себя так же. Генерация включает «Payee added just now».

**Лента сеанса** (пульт, «This session»): каждая попытка — клиент → получатель, сумма, решение ядра и статус;
обновляется по опросу, хранится в `sessionStorage` вкладки.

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
надёжнее всего шаблон **Usual payment** (кипрский IBAN получателя).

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
| `DEMO_BANK_DATA` | `src/demo_bank/bankdata` | папка базы банка (формат загрузки ядра) |
| `DEMO_PINNED_CUSTOMERS` | `demo_despina,demo_andreas,demo_alex` | клиенты, закреплённые сверху в меню (id через запятую; отсутствующие в базе пропускаются) |
| `DEMO_EXPORT_KEY` | — | ключ выгрузки базы для сервиса (ядру — `TI_BANK_KEY`); не задан — выгрузка выключена |
| `BOC_CLIENT_ID`, `BOC_CLIENT_SECRET`, `BOC_SUBSCRIPTION_ID` | — | приложение и подписка песочницы BoC |
| `BOC_REDIRECT_URI` | — | адрес возврата после согласия: `<адрес demo-bank>/bank/boc/callback` |
| `BOC_DEBTOR_ACCOUNT_ID` | — | счёт песочницы, с которого исполняются платежи |
| `BOC_BASE_URL`, `BOC_TIMEOUT_S`, `BOC_CREDITOR_BANK_ID` | адаптер / BIC BoC | необязательные |
| `PORT` | `8000` | порт сервера |

Пять обязательных `BOC_*` заданы все — исполнение в песочнице; не хватает хоть одной — исполнение
имитируется и экран так и пишет.

## Fake-режим

`DEMO_FAKE=1`: сервер сам отвечает теми же маршрутами и формами, что guard, на той же базе банка;
синхронизации с сервисом нет (в Demo controls — «sync skipped»). Решение — по правилам над тем, что банк знает
о платеже (`fake.by_rules`): звонок или удалённый доступ → HOLD; криптоплощадка или назначение про инвестиции
→ COOLING_OFF; имя получателя, которому клиент платил, но новый IBAN → CHALLENGE; получатель, которому он не
платил → WARN; известный получатель → ALLOW. Так шаблоны дают ожидаемый исход без поля «ожидание» в самих
шаблонах. Клиент не из базы банка — по сумме (< 500 ALLOW, < 2 000 WARN, < 10 000 CHALLENGE, < 30 000
COOLING_OFF, иначе HOLD). «Force the decision (fake guard)» в «Advanced» (заголовок `X-Demo-Scenario`, в
настоящий guard не уходит) перекрывает правила; «Core down» — ядро не отвечает, платёж проходит без проверки
(`PASSED_UNSCREENED`), счётчик и `core_link` в `/healthz`, список `GET /v1/payments/unscreened`. После
`hold`/`keep` по платежу в HOLD, если других открытых кейсов по нему нет, заводится новый `PAYMENT_HOLD`.
Кейсы: HOLD → `PAYMENT_HOLD`, тревожный ответ → `ALARMING_ANSWER`, «ускорить паузу» → `REVIEW_REQUEST`; при
старте в очереди один `MULE_ALERT` по самому новому счёту базы банка. Формы ответов — как у guard
(`show.reasons` с кодами, `GET /v1/cases/{id}` с `card`). Fake играет и ядро, поэтому в карточке есть страна и
`•••• 1234` получателя. Состояние в памяти, теряется при перезапуске.

## Сценарий демо

Откройте `http://localhost:8000/#both` — клиент слева, оператор справа (или две вкладки `#client` и `#operator`).
В Demo controls выберите клиента (все клиенты базы банка, поиск, персоны сверху), затем шаблон — или
заполните форму сами: получатель из Recent / All payees / New payee, сумма вручную или быстрой кнопкой. Например:
Despina → 100 € аптеке из Recent (ALLOW), затем New payee · LT · Person и 15 000 € (fake: WARN).
Для базы по умолчанию (Despina, Andreas, Alex):

1. **Usual payment** у Andreas (его поставщик Kition Olive Supplies Ltd, ~12 000 €) → «Transfer approved» и
   исполнение в банке. У Alex тот же шаблон — его собственный частый получатель; Kition для Alex — «New payee».
2. **Same payee, new bank details** → вопросы. Честные ответы → «You can send it now»; «Yes — the bank, police
   or support» → удержание, у оператора кейс «Alarming answer».
3. **New payee, purchase** → предупреждение с причинами → «Send anyway» или «Cancel».
4. **Investment** (Despina: ~16 000 € криптоплощадке) → пауза с обратным отсчётом; «Contact support to speed this
   up» → кейс «Speed-up request»; оператор «Release» → «You can send it now».
5. **“Safe account” call** (Despina: 48 000 € на свежий счёт Alex, звонок) → «We're reviewing this transfer».
   Оператор «Fraud — reject payment, payee to watchlist» → «This transfer was not completed»; метка FRAUD и запись watchlist
   уходят в ядро через guard.
6. Внизу экрана оператора — журнал действий; в карточке — ответы клиента, история платежа и журнал по кейсу.
7. «Force the decision» → «Core down» (или настоящий guard при остановленном ядре) → у клиента обычный
   «Transfer approved»; у оператора плашка «Fraud checks unavailable — payments pass unscreened».
8. `DEMO_FAKE=1 DEMO_FAKE_MODE=SHADOW` → «Core: SHADOW» и плашка «Shadow mode: decisions are logged, payments
   pass».

Что решит настоящее ядро, зависит от моделей и истории клиента; выше — ожидаемое на базе по умолчанию.
`?demo_customer=<customer_id>` в адресе выбирает клиента.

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
