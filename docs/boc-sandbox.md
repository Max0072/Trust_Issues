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

## Не проверено

- Инициация платежа: подпись через `jws_sign_verify_api`, `POST /v1/payments/initiate`,
  согласие в браузере, `POST /v1/payments/{id}/execute`.
- Продукт `psd2-customer-information-product`.
- Проверки получателя (VoP), SEPA Instant и API Jinius в каталоге песочницы нет.
