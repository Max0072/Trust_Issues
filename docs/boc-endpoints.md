# Песочница BoC: карта эндпоинтов

Все операции из каталога песочницы, прогнанные 27.11.2026 с приложением Trust Issues.
Порядок авторизации и точные команды: [boc-sandbox.md](boc-sandbox.md).
Полные спецификации (OpenAPI) скачиваются со страниц API на
<https://sandbox.bankofcyprus.com/product>, кнопка «Download OpenAPI document».

База: `https://sandbox-apis.bankofcyprus.com/df-boc-org-sb/sb/psd2`. Везде, где не сказано
иное, нужен токен приложения, заголовок `subscriptionId` и общие заголовки
(`journeyId`, `timeStamp`, `tppId`, `originUserId`).

## Главное

- **Без браузера работает всё, кроме исполнения обычного платежа и согласия на подписку.**
- **Групповой платёж B2B исполняется без согласия клиента** и сразу попадает в выписку
  плательщика. Массовый тоже попадает в выписку, но остаётся в статусе `PDNG`.
- **Тело любого запроса, создающего платёж, должно быть подписано** через
  `jwssignverifyapi/sign` (`{"payload", "signatures"}`). Обычный JSON даёт `500 Internal Error`.
- **Баланс в `/balance` статичный (€50 000), а проверка средств считает по-настоящему:**
  после платежа на €1,23 `fundAvailability` пропускает максимум €49 998.
- **Дата операции в выписке всегда сегодняшняя**, даже если `executionDate` в прошлом.
- **Банк не проверяет получателя:** несуществующий счёт BoC, чужое имя, иностранный IBAN
  принимаются на этапе инициации одинаково.
- **Платёж на несуществующий счёт BoC исполняется.** `execute` вернул `CPLT`, статус
  `COMPLETED`, в выписке плательщика появился `DEBIT`, доступный остаток уменьшился.
  Возврата нет. Это поведение песочницы, а не настоящего банка.
- **Платёж на иностранный IBAN тоже исполняется** (€2 на `DE89…3000`, DEUTDEFF): `CPLT`,
  `COMPLETED`, `DEBIT` на €2 в выписке. Комиссия `Transfer_charges: 10` в выписке не списана.
- **Данные песочницы изолированы по приложению:** в выписках всех шести счетов только наши
  операции, чужих нет.

## Сервисные

| Вызов | Результат |
| --- | --- |
| `POST /oauth2/token` (client_credentials, `TPPOAuth2Security`) | 200, токен на час |
| `POST /oauth2/token` (authorization_code, `UserOAuth2Security`) | 200, нужен `redirect_uri` |
| `GET /oauth2/authorize` | 302 на страницу входа банка |
| `GET /v1/subscription/healthCheck`, `/v1/accnts/healthCheck`, `/v1/payment/healthCheck`, `/v1/groupAndMassPayments/healthCheck`, `/v1/customers/healthCheck`, `/v1/customer-info/healthCheck` | 200 `metric_Status 200`, авторизация не нужна |
| `POST …/jwssignverifyapi/sign` | 200. Заголовки только `Content-Type` и один `tppId: singpaymentdata` |
| `POST …/jwssignverifyapi/verify` | 200, возвращает исходный JSON из подписанного тела |

## Подписки (PSD2_Subscription_API)

| Вызов | Результат |
| --- | --- |
| `POST /v1/subscriptions` | 201, `PENDING`. `subscriptionId` в заголовке не нужен |
| `GET /v1/subscriptions/{id}` | 200, массив из одной подписки. Работает токеном приложения |
| `GET /v1/subscriptions/accounts/{accountId}` | 200, все наши подписки, где есть этот счёт |
| `PATCH /v1/subscriptions/{id}` | 200 `ACTV` только с токеном клиента; с токеном приложения 403 |
| `DELETE /v1/subscriptions/{id}` | 200, пустое тело; статус становится `REVOKED` |

Статусы: `PENDING` → `INPROGRESS` (клиент согласился) → `ACTV` → `REVOKED`.

## Счета (PSD2_Accounts_API)

| Вызов | Результат |
| --- | --- |
| `GET /v1/accounts` | 200, шесть счетов. Без `subscriptionId`: 400 `Mandatory Field subscriptionId Missing` |
| `GET /v1/accounts/{id}` | 200, детали и `balances` |
| `GET /v1/accounts/{id}/balance` | 200, всегда €50 000 `AVAILABLE` и `CURRENT` |
| `GET /v1/accounts/{id}/statement` | 200. `startDate`, `endDate` (`DD/MM/YYYY`) и `maxCount` работают, все необязательны |
| Счёт не из подписки или несуществующий | 400 `AccountID Doesnt Match this Subscription` |

## Клиенты

| Вызов | Результат |
| --- | --- |
| `GET /v1/customers?maxCount=N` (Customer API, B2B) | 200, список `{clientBusinessId, customerName}`: CLW123 Andreas Michael, CLW124 George Andereou, CLW125… Savva. Только имена и идентификаторы |
| `GET /v1/customer-information/{userId}` (PSD2-CustomerAccountInfo) | 404 с пустым телом на любой `userId` (см. ниже) |

`customer-information` по спецификации отдаёт то, что нам нужно для KYC: `dateOfBirth`,
адреса, документы, телефоны, признак PEP. Получить данные не удалось. Что проверено:

- Без подписки приложения на `psd2-customer-information-product`: 401 `Not registered to plan`.
- Подписке на счета нужен блок `customerInformation` в теле `POST /v1/subscriptions`
  (`address`, `identification`, `pepinformation`, `personalInformation`, `telephone`,
  `reviewInformation`), иначе он пустой. Подписка с этим блоком:
  `Subid000001-1795803654232`, статус `ACTV`.
- С неактивной подпиской: 400 `Status Not Active`. С токеном клиента: 403.
- С активной подпиской и токеном приложения: 404 с пустым телом для `999999`, `CLW123`,
  номеров счетов и произвольных строк.

- Перебор 261 варианта `userId` (числа 0–130, 999990–1000000, `CLW100`–`CLW140`, номера
  счетов, IBAN, имена, типовые логины): все 404 с пустым телом.

Похоже, шлюз пускает запрос, а данных клиентов в песочнице нет, либо `userId` имеет формат,
которого мы не знаем. Вопрос к менторам BoC: какой `userId` передавать в песочнице.

## Платежи (PSD2-Payments-API)

| Вызов | Результат |
| --- | --- |
| `POST /v1/payments/initiate` | 201, `paymentId`, статус `PENDING`. Нужны `customerIP`, `customerSessionId`, `customerDevice`, `loginTimeStamp` |
| `POST /v1/payments/{id}/execute` | 200 `CPLT` только с токеном клиента (согласие в браузере); с токеном приложения 403 |
| `GET /v1/payments/{id}` | 200, платёж целиком с `debtor`, `creditor` (включая `name`), датами и `transType` |
| `GET /v1/payments/{id}/status` | 200, `PENDING` или `COMPLETED` |
| `GET /v1/payments/accounts/{accountId}` | 200, платежи со счёта (только где он плательщик). `startDate`/`endDate` расширяют окно: без них платёж с будущей датой не виден |
| `DELETE /v1/payments/{id}` | 400 `Payment status is incorrect` для `PENDING`: отменить неисполненный платёж нельзя |
| `GET /v1/payments/{id}/funds-confirmation` | 400 `Payment status is incorrect` и для `PENDING`, и для `COMPLETED` |
| `POST /v1/payments/fundAvailability` | 200 с пустым телом, если денег хватает; 400 код `011`, если нет |
| `GET /v1/payments/utilityBillCompanies` | 200, справочник: CYTA (18), Cablenet (1), EPIC (21) и др. |
| `POST /v1/payments/standingOrder/initiate` | 201, статус `PDNG`, `transType: STANDING_ORDER`. Тело подписанное |
| `POST /v1/payments/massPaymentsXML` | 200, `paymentId`, `numberOfPayments`, статус `PENDING`, `transType: MASS_PAYMENT`. Подписанное тело `{"uploadedFile": {"fileName", "fileData"}}`, где `fileData` — файл pain.001.001.03 в base64. Файл не в формате XML тоже принимается, но `numberOfPayments: 0` |
| `POST /v1/payments/groupPayments/initiate` | 201, `paymentId`, статус `PENDING`, `transType: PAYROLL`. Подписанное тело `{"uploadedFile": {"fileName", "fileData"}, "total": {"amount", "currency"}, "companyCode", "type"}`. Содержимое файла не проверяется |
| `POST /v1/payments/{id}/authorize`, `POST /v1/payments`, `GET /dev/psd2/v1/bank/branches` | 404 `No resources match requested URI`: в песочнице таких маршрутов нет. Они из старой коллекции Postman организаторов (`PSD2-PROD-SAMPLES`) |

Исполнить обычный платёж без браузера нельзя: `execute` с токеном приложения даёт 403,
а `authorize` из старой коллекции не существует.

Варианты инициации (все на €2, не исполнялись):

| Что отправили | Ответ |
| --- | --- |
| Счёт BoC из песочницы | 201 |
| Тот же счёт с чужим именем получателя | 201, имя сохраняется как есть |
| Несуществующий счёт BoC | 201 |
| Иностранный IBAN с BIC | 201 |
| SWIFT в США | 201 |
| Оплата счёта CYTA (`utilityCompany`, `billNumber`) | 201, `transType: UTILITY_PAYMENT`, без комиссии |
| `executionDate` в будущем | 201, дата сохраняется |
| `executionDate` в прошлом | 400 код `008` `Execution date must not be before today` |
| Сумма больше доступного остатка | 400 код `011` |
| Плательщик не из подписки | 400 код `033` |

Комиссия у обычных платежей всегда `Transfer_charges: 10`.

## Платежи B2B (B2B-Payments-API)

| Вызов | Результат |
| --- | --- |
| `POST /v1/payments/groupPayments` | 200 `CPLT` сразу, **без согласия клиента**. Тело подписанное |
| `GET /v1/payments/groupPayments?filename=&endToEndId=` | 200, пакет целиком с получателями |
| `POST /v1/massPayments` | 200, пустое тело. Каждая строка получает свой `paymentId` и статус `PDNG`. Дата в прошлом принимается |
| `GET /v1/massPayments?filename=` или `?endToEndId=` | 200, строки пакета со статусами |
| `DELETE /v1/b2bPayments/{paymentId}` | 200, строка массового платежа становится невалидной |
| `GET /v1/utilityBillCompanies` | 200, тот же справочник |

Что появляется в выписке после B2B-платежей:

- У плательщика: по строке на каждую строку массового платежа и одна строка на весь
  групповой (сумма пакета). В строках только `id`, сумма и даты: нет `dcInd`,
  `description` и `transactionType`.
- У получателей: ничего.
- Дата сегодняшняя, даже у строки с `executionDate` двухмесячной давности.
- Платежи B2B не видны через `GET /v1/payments/{id}`.

## Что это даёт Trust Issues

- **Живой платёж для демо:** `initiate` → согласие → `execute`, виден в выписках обеих сторон.
- **Проверка получателя (VoP) остаётся моком:** банк принимает любое имя и любой счёт.
- **Сигнал «доля баланса»:** брать не из `/balance`, а из `fundAvailability` или считать самим.
- **Свои операции пачкой:** через B2B можно без браузера, но строки пустые и датированы
  сегодняшним днём. Для истории и профилей это не подходит, синтетика остаётся в нашей базе.
- **KYC из банка:** в спецификации есть (`customer-information`), но песочница данных не
  отдаёт. Возраст и остальной KYC пока берём из синтетики.
- **Jinius:** отдельного API нет; ближайшее к нему — групповые и массовые платежи B2B.

## Что осталось в песочнице после прогона

Счёт `351012345671`: три исполненных платежа (€1,23, €2 на несуществующий счёт BoC, €2 на иностранный IBAN), десять `PENDING` (не отменяются, включая два файловых),
строки массовых (€1,11, €2,22, €3,33) и группового (€9) платежей в выписке. Подписка
`Subid000001-1795801775748` отозвана, ещё три висят в `INPROGRESS`.
