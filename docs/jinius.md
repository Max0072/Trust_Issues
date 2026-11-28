# Jinius: тестовая среда и API

Собрано 28.11.2026 из шести гайдов организаторов, `swagger_07_10_2026.json` и коллекции
Postman. Раздел «Проверено» ниже — результаты живых запросов.

## Доступ

- Портал: <https://b2b.integration.platform.cy>. API: `https://api.integration.platform.cy`.
- Наша компания: `TRUST ISSUES HACKATHON TEST LTD`, тариф Enterprise, одобрена.
  Реквизиты: регистрационный номер `HE774163`, TIN и VAT `99900172X`.
- Гайд 1 прямо разрешает случайные данные при регистрации: важен только настоящий email.
  Документы — любые файлы, IBAN — любой с верной контрольной суммой, перевод €1 не нужен.
- Ключи: Settings → Developer → Create. В `.env`: `JINIUS_CLIENT_ID`, `JINIUS_CLIENT_SECRET`,
  `JINIUS_BASE_URL`.

## Авторизация

```bash
curl -s -X POST "$JINIUS_BASE_URL/oauth/token" \
  --data-urlencode grant_type=client_credentials \
  --data-urlencode "client_id=$JINIUS_CLIENT_ID" \
  --data-urlencode "client_secret=$JINIUS_CLIENT_SECRET"
```

В ответе `access_token` (JWT) и срок жизни в секундах. Дальше во всех запросах
`Authorization: Bearer <token>`. Ошибки приходят как `{"StatusCode", "Detail"}`.

## Настройка платежей (после одобрения)

Settings → Payments. Все платежи в тестовой среде — мок.

- **Get Paid:** добавить счёт. IBAN определяет, чем закончится платёж на него:

| IBAN получателя | Итог платежа |
| --- | --- |
| `CY44002000000000000000000000` | остаётся в ожидании |
| `CY21002001950000357001234567` | отклонён |
| `CY30002000011111111111111111` | отклонён, «Declined (by user)» |
| `CY78002022220000002222222222` | отклонён с описанием ошибки |
| любой другой | исполнен |

- **Pay Others with 1bank:** Company UserID — любые 8 цифр, затем Authorize Connection.
  Вход в мок 1bank: `999999` / `112233`, OTP `123456`. Это та же песочница BoC: в примерах
  Jinius счёт плательщика `351012345671`.

## Эндпоинты (все под `/v3`)

| Группа | Что есть |
| --- | --- |
| Remittance | `POST /remittances`, `POST /remittances/filevalidation`, `GET /remittances/{processingId}`, `GET /remittances/sent/payments`, `GET /remittances/received/payments`, `GET /remittances/payments/{paymentReferenceId}`, `GET /remittances/processingIds`, `GET /remittances/invoices`, `GET /remittances/received/payments/invoices` |
| Invoice | создать, получить, списки `payable` / `receivable`, `approve`, `reject`, `void`, вложения, оплата через 1bank (`POST /invoices/{id}/payments`), ручная оплата и её подтверждение |
| CreditNotes | создать, одобрить, аннулировать, списки, вложения |
| LegalEntities | `GET /legalEntities/exists`, `GET /legalEntities` (поиск по VAT, TIN, регистрационному номеру) |
| Payments | `POST /payments/setAsPaid`, `GET /payments/{id}` |
| Marketplace | заказы, накладные, курьер. Нам не нужно |

## Ремиттанс: пакетная оплата поставщиков

Покупатель загружает файл с платежами поставщикам, Jinius создаёт платежи в 1bank, покупатель
подтверждает их в банке, поставщик получает письмо с отчётом.

- `POST /v3/remittances`: `multipart/form-data`, поле `file` (JSON или XML pain.001.001.03),
  необязательные `RemittanceExecutionMethod` (`Group` / `Mass`) и `GroupCompanyCode`.
  Ответ: `processingStatusId`.
- `POST /v3/remittances/filevalidation`: те же проверки без отправки на оплату. Ответ:
  `ValidationSuccessful` или `ValidationFailed` со списком ошибок.
- `GET /v3/remittances/{processingId}`: статус файла и общий статус платежей.

Строка файла (JSON):

```json
{
  "paymentDetails": {
    "debtorDetails": {"accountNumber": "351012345671"},
    "creditorDetails": {"iban": "CY17002001280000001200527600", "creditorName": "Supplier Ltd"},
    "amount": 415.00, "currency": "EUR", "paymentReference": "C65411110"
  },
  "supplier": {
    "taxIdentificationNumber": "11207060A", "vatNumber": "23807060A",
    "companyRegistrationNumber": "A807061", "companyName": "Supplier Ltd",
    "email": "sample@sampleemail.com"
  },
  "invoices": [{"buyerReferenceNumber": "A048356", "supplierInvoiceNumber": "CK342550",
                "amount": 150.00, "currency": "EUR", "discount": 0, "issueDate": "2021-07-16"}]
}
```

Шапка файла: `groupHeader` с `remittanceAdviceId` (уникален), `creationDateTime`,
`executionDate` (сегодня или позже), `numberOfPayments`, `totalAmount`.

Статусы:

- Файл: `Processing` → `ValidationSuccessful` → `Submitted`, либо `ValidationFailed` / `Failed`.
- Платежи в целом: `Unspecified`, `Pending`, `Failed`, `Completed`.
- Один платёж: `PendingApproval`, `Paid`, `Failed`, `RejectedByUser`,
  `DocumentValidationFailed`, `Expired`.

Ограничения: до 2000 платежей и 20 МБ на файл. Из трёх реквизитов поставщика (TIN, VAT,
регистрационный номер) нужны минимум два. `paymentReference` уникален во всех файлах.

## Проверено 28.11.2026

- **Токен:** 200, живёт всего 300 секунд. Секрет длиной 86 символов: поле на странице узкое,
  копировать через Cmd+A, иначе он обрезается и токен отвечает 401 `unauthorized_client`.
- **`GET /v3/legalEntities`:** нужны минимум два реквизита из трёх, с одним ответ 400. Нашу
  компанию находит; неизвестную пару — 404 `Could not find a legal entity`.
- **Пустые списки:** счета отвечают 200 с пустым массивом, а ремиттансы — **404 с тем же
  пустым телом**. Это не ошибка, а «ничего нет».
- **`filevalidation`:** корректный файл — `ValidationSuccessful`. Неверный IBAN —
  `ValidationFailed`, ошибка `InvalidField` с названием поставщика. Несовпадение `totalAmount`
  с суммой строк в том же файле не отмечено.
- **`POST /v3/remittances`:** 202 и `processingStatusId`. Через 8 секунд файл `Submitted`,
  метод исполнения `Mass`, платёж `PendingApproval`.
- **Подтверждать платёж не нужно:** мок сам переводит его из `PendingApproval` в итоговый
  статус за 20–60 секунд. Платёж на обычный IBAN стал `Paid` через 25 секунд, появились
  `paidOn` и `bankTransactionNumber`, общий статус файла — `Completed`.
- **Специальные IBAN работают как в гайде** (файл `TI1128103015`, четыре платежа):

| IBAN получателя | Статус платежа |
| --- | --- |
| `CY44002000000000000000000000` | остаётся `PendingApproval` |
| `CY21002001950000357001234567` | `Failed` |
| `CY30002000011111111111111111` | `RejectedByUser` |
| `CY78002022220000002222222222` | `Failed` |

  Причина отказа в ответе API не приходит: только статус. Пока хоть один платёж в ожидании,
  общий статус файла остаётся `Pending`.
- **Поставщик может не существовать в Jinius:** файл с выдуманными TIN/VAT принят.
- **История платежей:** `GET /v3/remittances/sent/payments?batchNo=…` отдаёт `toAccountIban`,
  `toBeneficiaryName`, реквизиты поставщика, `fromAccountId`, сумму и статус. Этого хватает,
  чтобы сравнивать IBAN нового платежа с прошлыми платежами тому же поставщику.
- **Дата исполнения:** файл отправлен в субботу 28.11, `actualExecutionDate` — понедельник 30.11.
- **Вебхуки:** в Settings → Developer есть «Create Callback URLs» (до трёх адресов, у каждого
  поля Callback URL и Secret Key). Описания нет ни в Technical Guide, ни в swagger, ни в
  справке `help.jinius.com.cy`: какие события и в каком формате приходят, неизвестно.
  Не регистрировали. Статусы получаем опросом `GET /v3/remittances/{processingId}`.

Что осталось в среде: ремиттанс `TI1128101921` (платёж €2, `Paid`) и `TI1128103015`
(четыре платежа на €1–4: два `Failed`, один `RejectedByUser`, один навсегда `PendingApproval`).

## Что это даёт Trust Issues

- **Сценарий «подмена реквизитов в счёте» (BEC).** Файл ремиттанса содержит поставщика (TIN,
  VAT, название) и IBAN, на который уходят деньги. Trust Issues проверяет файл до отправки:
  новый IBAN у известного поставщика, IBAN не совпадает с прошлыми платежами, название
  получателя не совпадает с поставщиком.
- **Сверка с платформой.** `GET /legalEntities` говорит, зарегистрирован ли поставщик в Jinius;
  `GET /remittances/sent/payments` даёт историю: на какие IBAN этому поставщику платили раньше.
- **Место в потоке.** Наша проверка встаёт перед `POST /remittances`, рядом с
  `filevalidation`: Jinius проверяет формат, мы — риск.
- **Демо.** Мок-IBAN дают управляемый исход платежа; плательщик — тот же песочный счёт BoC.
