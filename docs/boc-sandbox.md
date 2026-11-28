# Песочница BoC (PSD2): рабочий порядок вызовов

Проверено вручную 27.11.2026. Официальная инструкция банка:
<https://developer.bankofcyprus.com/docs/how-to-test-our-apis>. Ниже то, что реально
сработало, включая детали, которых в ней нет.

## Что нужно

- Аккаунт на <https://sandbox.bankofcyprus.com> и приложение, подписанное на
  **PSD2-AISP-PISP-Product** и **B2B-APIs-Product**. Без подписки на продукт любой запрос
  отвечает `401 client_id unauthorized`.
- В `.env`: `BOC_CLIENT_ID`, `BOC_CLIENT_SECRET`, `BOC_BASE_URL`.
- Адрес возврата, записанный в приложении: `http://localhost:8000/v1/boc/callback`
  (и такой же путь на домене Railway).

```bash
set -a; . ./.env; set +a
B=$BOC_BASE_URL   # https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/psd2
Q="client_id=$BOC_CLIENT_ID&client_secret=$BOC_CLIENT_SECRET"
```

Общие заголовки почти всех вызовов:

```bash
hdr() { echo -H "Authorization: Bearer $1" -H "Content-Type: application/json" \
  -H "app_name: Trust Issues" -H "tppid: singpaymentdata" -H "originUserId: trustissues" \
  -H "timeStamp: $(date +%s)" -H "journeyId: $(uuidgen)"; }
```

## 1. Токен приложения

```bash
APP_TOKEN=$(curl -s -X POST "$B/oauth2/token" \
  --data-urlencode grant_type=client_credentials \
  --data-urlencode "client_id=$BOC_CLIENT_ID" \
  --data-urlencode "client_secret=$BOC_CLIENT_SECRET" \
  --data-urlencode scope=TPPOAuth2Security | jq -r .access_token)
```

Живёт час.

## 2. Создать подписку

```bash
curl -s -X POST "$B/v1/subscriptions?$Q" $(hdr "$APP_TOKEN") -d '{
  "accounts": {"transactionHistory": true, "balance": true, "details": true, "checkFundsAvailability": true},
  "payments": {"limit": 99999999, "currency": "EUR", "amount": 999999999}
}'
```

В ответе `subscriptionId` и статус `PENDING`.

## 3. Согласие клиента (браузер)

```text
$B/oauth2/authorize?response_type=code&redirect_uri=http://localhost:8000/v1/boc/callback&scope=UserOAuth2Security&client_id=<BOC_CLIENT_ID>&subscriptionid=<subscriptionId>
```

- **`redirect_uri` передаётся как есть, без URL-кодирования.** С `http%3A%2F%2F…` банк
  после согласия возвращает `?error=badstate` вместо кода.
- Тестовый клиент: логин `999999`, код `112233`.
- Отметить счета, **Submit**, в поле OTP ввести что угодно (оно не проверяется), **Confirm**.
- Браузер уходит на `redirect_uri?code=…`. Подписка становится `INPROGRESS`.
- Согласие по подписке даётся один раз. Если код потерялся, подписка остаётся в
  `INPROGRESS` навсегда: надо создать новую.

## 4. Обменять код на токен клиента

```bash
USER_TOKEN=$(curl -s -X POST "$B/oauth2/token" \
  --data-urlencode grant_type=authorization_code \
  --data-urlencode "client_id=$BOC_CLIENT_ID" \
  --data-urlencode "client_secret=$BOC_CLIENT_SECRET" \
  --data-urlencode "code=$CODE" \
  --data-urlencode scope=UserOAuth2Security \
  --data-urlencode redirect_uri=http://localhost:8000/v1/boc/callback | jq -r .access_token)
```

**`redirect_uri` в этом запросе обязателен**, без него `400` (в инструкции банка его нет).

## 5. Активировать подписку

```bash
SUB=<subscriptionId>
BODY=$(curl -s "$B/v1/subscriptions/$SUB?$Q" $(hdr "$USER_TOKEN") \
  | jq '.[0] | {selectedAccounts, accounts, payments}')
curl -s -X PATCH "$B/v1/subscriptions/$SUB?$Q" $(hdr "$USER_TOKEN") -d "$BODY"
```

В ответе статус `ACTV`. Этот шаг делается **токеном клиента**: с токеном приложения `403`.

## 6. Счета и выписки

Здесь наоборот: **токен приложения** плюс заголовок `subscriptionId`. С токеном клиента `403`.

```bash
curl -s "$B/v1/accounts?$Q" $(hdr "$APP_TOKEN") -H "subscriptionId: $SUB"
curl -s "$B/v1/accounts/351012345671?$Q" $(hdr "$APP_TOKEN") -H "subscriptionId: $SUB"   # детали и баланс
curl -s "$B/v1/accounts/351012345671/statement?$Q&startDate=01/01/2015&endDate=27/11/2026&maxCount=1000" \
  $(hdr "$APP_TOKEN") -H "subscriptionId: $SUB"
```

Даты в формате `DD/MM/YYYY`.

## Что лежит в песочнице

| Счёт | Владелец | Тип |
| --- | --- | --- |
| 351012345671 | Andreas Michael | Current (баланс €50 000) |
| 351092345672 | Demetris Kosta | Card |
| 351012345673 | George Andreou | Savings |
| 351012345674 | Christos Savva | 30d Notice |
| 351012345675 | Andreas Michael | Loan |
| 351092345676 | Demetris Kosta | Fixed Deposit |

- По 9–11 операций на счёт, все за февраль–май 2020.
- Все операции входящие (`CREDIT`), тип `PAYMENT`.
- Поля операции: `id`, `dcInd`, `transactionAmount`, `description`, `postingDate`,
  `valueDate`, `transactionType`. Контрагента, его IBAN и канала нет.

Вывод: профили клиентов, получатели и фрод строятся на синтетике. Из живого API берём
список счетов, баланс и сам платёж.

## Загрузка в ядро: история, не обучение

`POST /v1/serving/sources/boc/datasets` (ключ данных) выгружает счета и выписки подписки в новую
загрузку с назначением **SERVING**: это справочник истории клиентов для решений (признаки,
получатели, остатки), в обучение, пороги и мониторинг она не идёт. Источники пишут только в контур
работы: параметра `purpose` нет, commit — по адресу контура работы (он же в поле `next` ответа).

В загрузке все сущности, которые требует commit:

- `accounts`, `transactions` — из песочницы. `opened_at` — дата первой проводки счёта (без
  проводок — дата выгрузки), `balance_after` — обратным счётом от текущего остатка.
- `customers` — по строке на клиента. Счёт без сопоставления (`customer_ids`) получает клиента
  `customer_id` из тела или, по умолчанию, `boc_<хеш подписки>`. Профиля в песочнице нет:
  нейтральные значения, свои — в `customer` (`age`, `kyc_risk_rating`, `protection_mode`, ...).
- `devices`, `sessions`, `payees`, `payments`, `labels` — пустые.

```bash
curl -s -X POST "$TI/v1/serving/sources/boc/datasets" -H "X-API-Key: $TI_DATA_KEY" \
  -H "Content-Type: application/json" -d '{"customer_id": "cust_boc_demo"}'
curl -s -X POST "$TI/v1/serving/datasets/<upload_id>/commit?wait=true" -H "X-API-Key: $TI_DATA_KEY"
```

**Commit проходит** (схема датасета 1.3). Полей, которых в песочнице нет, контракт ждёт как колонки, но
допускает пустыми: у проводок `transactions.counterparty_iban`, `counterparty_name`, `payment_type`, у
карточного счёта без IBAN — `accounts.iban` (тип счёта `CARD`, он есть в перечислении). Значения не
выдумываются: общий фиктивный контрагент исказил бы признаки получателей и мулов. Пропуски видны в отчёте
commit предупреждением `null_share` (доля пустых по колонке). Как их понимают признаки:

- пустой контрагент ни с чем не соединяется: разные проводки без реквизитов не становятся «одним
  отправителем» или «одним получателем» (граф счёта `GET /v1/serving/accounts/{id}/graph` их не показывает);
- пустой тип платежа — неизвестный, не карта и не «зарубежный»: в историю переводов клиента (профиль сумм,
  число получателей) такая проводка не входит; остаток (`balance_after`) и входящие суммы учитываются;
- счёт `CARD` без IBAN — обычный счёт клиента (остаток, проводки), но с контрагентами не сопоставляется.

После commit движок решений пересобирается на новой истории; решения по клиенту выгрузки считаются сразу
(платёж — после момента выгрузки: данные известны с `known_at` выгрузки).

## 7. Платёж

Проверено платежом €1,23 со счёта `351012345671` на `351012345673`.

**Подпись** (только в песочнице; в проде приложение подписывает своим сертификатом).
Заголовков ровно два: с лишними (в том числе вторым `tppid`) ответ `500`.

```bash
curl -s -X POST "https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/jwssignverifyapi/sign?$Q" \
  -H "Content-Type: application/json" -H "tppId: singpaymentdata" -d '{
  "debtor":   {"bankId": "", "accountId": "351012345671"},
  "creditor": {"bankId": "BCYPCY2N", "accountId": "351012345673"},
  "transactionAmount": {"amount": 1.23, "currency": "EUR"},
  "paymentDetails": "Trust Issues test"
}' > signed.json      # {"payload": "...", "signatures": [...]}
```

**Инициация**: токен приложения, заголовок `subscriptionId` и четыре заголовка о клиенте.

```bash
curl -s -X POST "$B/v1/payments/initiate?$Q" $(hdr "$APP_TOKEN") -H "subscriptionId: $SUB" \
  -H "customerDevice: laptop" -H "customerIP: 10.0.0.1" \
  -H "customerSessionId: 1232545908" -H "loginTimeStamp: $(date +%s)" -d @signed.json
```

Ответ `201`: `payment.paymentId`, `payment.charges`, `authCodeNeeded: true`.

**Согласие клиента**: та же ссылка, что в шаге 3, но вместо `subscriptionid` параметр
`paymentid=<paymentId>`. `redirect_uri` так же без кодирования.

**Исполнение**: код обменять на токен клиента (шаг 4), затем:

```bash
curl -s -X POST "$B/v1/payments/$PAYMENT_ID/execute?$Q" $(hdr "$USER_TOKEN") \
  -H "subscriptionId: $SUB" -d '{}'
```

Ответ: `{"code": "CPLT", ..., "refNumber": "..."}`.

**Чтение платежей** (токен приложения + `subscriptionId`):

- `GET /v1/payments/{paymentId}`: платёж целиком, с `debtor` и `creditor`.
- `GET /v1/payments/{paymentId}/status`: статус (`COMPLETED`) и списанная сумма.
- `GET /v1/payments/accounts/{accountId}`: все платежи со счёта.

**Что меняется после платежа:**

- В выписке плательщика появляется `DEBIT`, в выписке получателя `CREDIT`, с нашим
  `paymentDetails` в `description` и сегодняшней датой.
- Баланс не меняется: на обоих счетах осталось €50 000.
- Контрагента в выписке по-прежнему нет, но он есть в `GET /v1/payments/accounts/{accountId}`.

Итог: свои операции в песочницу добавлять можно, но по одной, с согласием в браузере на
каждую и только сегодняшней датой. Для истории и профилей это не годится, для демо
(«платёж после `ALLOW` действительно ушёл в банк») годится.

## Остальные эндпоинты

Полная карта всех операций песочницы с ответами: [boc-endpoints.md](boc-endpoints.md).

## Не проверено

- Исполнение файловых платежей (`massPaymentsXML`, `groupPayments/initiate`): создаются
  в `PENDING`, дальше не проверяли.
- Какой `userId` принимает `customer-information`: сейчас 404 на любой (см. карту эндпоинтов).
- Проверки получателя (VoP), SEPA Instant и API Jinius в каталоге песочницы нет.
