# Trust Issues

Антифрод для банковских переводов: ловит APP-фрод (мошенник уговорил клиента перевести деньги) и
счета-дропы. Сервис сам обучается на данных банка (три модели CatBoost) и на каждый платёж отвечает
действием `ALLOW` / `WARN` / `CHALLENGE` / `COOLING_OFF` / `HOLD` с причинами.

**Демо:** развёрнутый стенд выключен; демо запускается локально (см. «Быстрый старт» ниже) — экран
клиента банка и пульт ведущего (Demo controls): выбор любого из 53 клиентов базы банка и шаблона сценария.

| Сервис | Где | Что делает |
| --- | --- | --- |
| ядро `ti` | `src/ti` | данные, обучение, решения (`/v1/training/…`, `/v1/serving/…`, `/v1/settings/…`) |
| guard | [`guard/`](../guard/README.md) | применяет решение: пауза, вопросы клиенту, кейсы оператора; итог — обратно в ядро |
| demo-bank | [`apps/demo-bank/`](../apps/demo-bank/README.md) | демо-банк со своей базой клиентов; ядро забирает её при старте (`TI_BANK_URL`) |

- Модель 3 (`mule`) — P(счёт — дроп); её оценка идёт в модель 1.
- Модель 1 (`fraud`) — P(платёж сделан под влиянием мошенника).
- Модель 2 (`scam_type`) — тип схемы; выбирает сценарий вопросов клиенту.
- Слой решений не обучается: **настройки порогов** (пороги из бюджетов трения по платежам без жалобы,
  сегменты, сценарии вопросов, пауза) и **правила на фактах** (свой счёт → ALLOW; потолок
  существенности RETAIL 1 000 EUR, SME 5 000 EUR; watchlist → HOLD); ответы клиента только повышают решение.

Быстрый старт:

```sh
e2e/run.sh                                            # вся система локально: demo-bank → ядро → guard → сценарии (нужны uv, python3, curl)
cd apps/demo-bank && uv sync && DEMO_FAKE=1 uv run demo-bank   # только экран демо-банка без guard, http://localhost:8000
```

Документация: [`docs/MODULES.md`](MODULES.md) (модули и контракты), [`docs/spec/`](spec/)
(спецификации), [`e2e/README.md`](../e2e/README.md) (сквозные сценарии); история сборки —
[`docs/BUILD.md`](BUILD.md), [`docs/BUILD-2.md`](BUILD-2.md). Маленький образец
`tests/fixtures/upload/` проверяет механику, а не качество моделей.

## Запуск ядра локально

```sh
uv sync
export TI_DATA_DIR=./data                # корень данных (по умолчанию ./data)
export TI_IBAN_HASH_KEY=...              # ключ HMAC для IBAN; для образца — ti-fixture-iban-key
export TI_DATA_KEY=... TI_ADMIN_KEY=...  # ключи X-API-Key (TI_READ_KEY — только чтение, для дашбордов)
# export TI_DATABASE_URL=postgresql://... # необязательно: реестр, журнал и состояние в Postgres
uv run ti serve                          # http://127.0.0.1:8000, uvicorn ti.api:app
```

Без ключей сервис стартует только с `TI_ALLOW_NO_AUTH=1` (для разработки).
С пустым `TI_IBAN_HASH_KEY` сервис не стартует; для разработки — `TI_ALLOW_EMPTY_IBAN_KEY=1`.

Без данных и моделей сервис тоже стартует и работает (загрузка данных, обучение, выпуск, настройки,
чтение, аудит), но решений не принимает: `POST /v1/serving/decisions` и `/answers` отвечают 503
`{"error": "not_ready", "reason": "..."}` и ничего не пишут в журнал. `/healthz` всегда 200 с
`ready` и причиной, `GET /readyz` — 200, когда решения принимаются, иначе 503. Режима «только
правила» нет.

Всё одной командой, без HTTP:

```sh
uv run ti bootstrap tests/fixtures/upload          # commit TRAINING + SERVING → обучение → контрольные случаи → approve → promote
uv run ti decide --request request.json
```

На образце часть проверок (например, контрольный случай) ожидаемо не проходит (данных — десятки строк),
поэтому `ti bootstrap` останавливается перед approve с кодом 2 и объясняет почему. Первое обучение
считает пороги от настроек по умолчанию; следующие — от действующих настроек (бюджеты, надбавка
`expected_unreported_fraud_share`, полы `threshold_fit` и т. д. наследуются, подбираются только пороги),
поэтому после настройки контрольные случаи проходят без force.
`--force` одобряет вопреки провалам; это записывается в реестр (`forced_approval` и событие
`approve` с `FORCED: ...`).

## Данные и обучение через API

Ключ данных — `$DK`, ключ администратора — `$AK`, адрес — `$URL`.

```sh
# 1. Загрузка в контур обучения: создать, положить файлы сущностей (Parquet или CSV), зафиксировать версию
UP=$(curl -s -X POST $URL/v1/training/datasets -H "X-API-Key: $DK" | jq -r .upload_id)
for f in tests/fixtures/upload/*.parquet; do
  e=$(basename $f .parquet)
  curl -s -X PUT $URL/v1/training/datasets/$UP/files/$e -H "X-API-Key: $DK" --data-binary @$f
done
curl -s -X PUT $URL/v1/training/datasets/$UP/files/control_cases -H "X-API-Key: $DK" \
  --data-binary @tests/fixtures/upload/control_cases.json
# CSV: -H "Content-Type: text/csv" или ?format=csv
curl -s -X POST $URL/v1/training/datasets/$UP/commit -H "X-API-Key: $DK"       # 202: проверка в фоне
curl -s $URL/v1/training/datasets/$UP -H "X-API-Key: $DK"                       # COMMITTING (сущность, пройдено) → COMMITTED: dataset_id, отчёт
# синхронно, как раньше: POST …/commit?wait=true → 200 и отчёт проверки (422 при отказе)

# 2. Обучение в фоне (3 → 1 → 2, пороги из бюджетов, контрольные случаи)
RUN=$(curl -s -X POST $URL/v1/training/runs -H "X-API-Key: $AK" \
  -H "Content-Type: application/json" -d '{"dataset_id":"ds_0001"}' | jq -r .run_id)
curl -s $URL/v1/training/runs/$RUN -H "X-API-Key: $DK"                # QUEUED → RUNNING → SUCCEEDED|FAILED; progress: шаг, итерации, eta
curl -s $URL/v1/status -H "X-API-Key: $DK"                             # сводка: что идёт, режим, модели, последние итоги

# 3. Одобрить три модели запуска (force — только осознанно, пишется в реестр) и выпустить
for v in mule-0001 fraud-0001 scam_type-0001; do
  curl -s -X POST $URL/v1/training/models/$v/approve -H "X-API-Key: $AK" \
    -H "Content-Type: application/json" -d '{"force": true, "reason": "образец"}'
done
curl -s -X POST $URL/v1/training/models/fraud-0001/promote -H "X-API-Key: $AK"   # выпуск целиком: все три модели
curl -s $URL/healthz                                                  # {"status": "ok", "ready": true, "reason": null}
curl -s $URL/readyz                                                   # 200 {"ready": true}; без моделей — 503
curl -s $URL/healthz -H "X-API-Key: $DK"                              # + версии моделей, датасет, mule_scores_as_of
```

### Два независимых контура данных: TRAINING и SERVING

Версия датасета бывает `TRAINING` (обучение, подбор порогов, мониторинг,
автопереобучение) или `SERVING` (только история движка решений: онлайн-признаки, известные получатели,
устройства, граф счетов, оценки модели 3 для этих счетов). Контуры друг друга не видят: обучение не берёт
SERVING-строки, движок решений не берёт TRAINING-строки. Одинаковые `customer_id`/`account_id` в двух
контурах допустимы; повтор id внутри контура — обновление (действует строка с более поздним `known_at`).
Третьего назначения нет: чтобы одни и те же данные работали в обоих контурах, их загружают дважды.
Назначение задаёт адрес: контур обучения — `/v1/training/…`, контур работы — `/v1/serving/…`; параметра
`purpose` в запросах нет (в ответах и манифесте поле есть). Загрузка одного контура по адресу другого — 404.

**Переобучение — решение человека на проверенных данных; из работы в обучение автоматически ничего не идёт.**
Метки (`POST /v1/serving/labels`, решения оператора) и исходы платежей попадают только в историю движка и в
мониторинг качества; обучение, пороги и счёт «новых меток» автопереобучения берут только TRAINING-версии.
Перенести данные работы в обучение:

```bash
ti datasets export-serving ./reviewed   # история работы с метками и исходами → каталог в форме загрузки
# проверить каталог (удалить/исправить строки и метки)
ti datasets commit ./reviewed --purpose training   # зафиксировать в контуре обучения
```

`ti bootstrap <каталог>` так и делает — две фиксации (TRAINING и SERVING), поэтому после него сервис сразу
решает по клиентам каталога на их истории. Без SERVING-версий сервис готов (если выпущены модели), но
история пуста: решения считаются как для клиентов без истории (`/v1/status` → `history.empty`).

```sh
# каталог $SRV: <entity>.parquet|csv в upload-форме (labels.parquet обязателен, может быть пустым)
# и, если нужно, control_cases.json
UP=$(curl -s -X POST $URL/v1/serving/datasets -H "X-API-Key: $DK" | jq -r .upload_id)
for f in $SRV/*.parquet; do
  curl -s -X PUT $URL/v1/serving/datasets/$UP/files/$(basename $f .parquet) -H "X-API-Key: $DK" --data-binary @$f
done
[ -f $SRV/control_cases.json ] && curl -s -X PUT $URL/v1/serving/datasets/$UP/files/control_cases \
  -H "X-API-Key: $DK" --data-binary @$SRV/control_cases.json
curl -s -X POST "$URL/v1/serving/datasets/$UP/commit?wait=true" -H "X-API-Key: $DK"   # 200 и отчёт; 422 — отказ
curl -s $URL/v1/status -H "X-API-Key: $DK" | jq '.datasets, .history'

# или CLI (на машине сервиса, тот же TI_DATA_DIR и TI_IBAN_HASH_KEY):
ti datasets commit $SRV --purpose serving    # история для решений
ti datasets commit $DIR --purpose training   # обучающие данные
# работающий сервис подхватит SERVING-версию при сверке выпуска (≤ 15 с, на ближайшем запросе, пересборка в фоне)
```

Commit SERVING-версии через API пересобирает движок до статуса `COMMITTED`: переобучение и перезапуск не
нужны. Обучаться на SERVING-версии нельзя — 400.

Обычный путь в демо: история клиентов — из базы банка. Ядро с `TI_BANK_URL`/`TI_BANK_KEY` при старте без
SERVING-версий само забирает выгрузку банка (до конца — `/readyz` 503); повтор — `POST
/v1/serving/sources/bank/datasets` или `ti sources bank init`. Подробнее — `apps/demo-bank/README.md`.

Адаптеры источников пишут только в контур работы (SERVING-загрузки; параметра `purpose` нет, commit —
`POST /v1/serving/datasets/{upload_id}/commit`, адрес — в поле `next` ответа): `POST
/v1/serving/sources/boc/datasets` — счета и выписки песочницы BoC с клиентом подписки и пустыми прочими
сущностями (commit проходит: контрагент, тип платежа и IBAN карточного счёта, которых в песочнице нет,
остаются пустыми — схема датасета 1.4, предупреждение `null_share`; см. [docs/boc-sandbox.md](boc-sandbox.md)); `POST /v1/serving/sources/jinius/datasets` — история платежей
поставщикам.

Контрольные случаи берутся из `control_cases.json` всех версий и считаются на истории движка (SERVING);
случай, чьего клиента в этой истории нет, при обучении и approve пропускается с предупреждением.

После promote, rollback и `PUT /v1/settings/decision-config` сервис перезагружает модели и пороги без
рестарта. Оценки модели 3 (дроп) действуют сутки от своей полуночи UTC: первое решение новых суток
запускает их пересчёт в фоне, решения его не ждут (до конца пересчёта — прежние оценки, если они
ещё действуют, иначе оценки нет).

promote и rollback меняют выпуск целиком: три модели одного запуска обучения и их конфигурацию
решений, одной транзакцией реестра (promote любой версии выпуска выводит все три). Если новый
выпуск не загружается в полном режиме, реестр не меняется, работающие модели остаются, а запрос
получает 409 с причиной (`ti models promote|rollback` — код 1). Повтор `POST /v1/serving/decisions` с тем же
`payment_id` возвращает прежнее решение и не пишет вторую запись журнала (и после рестарта).

## Исход платежа

Остановленный платёж (`CHALLENGE`, `COOLING_OFF`, `HOLD`) входит в историю клиента и получателя,
только когда банк сообщит, что он исполнен:

```sh
curl -s -X POST $URL/v1/serving/payments/cc_maria/outcome -H "X-API-Key: $DK" \
  -H "Content-Type: application/json" -d '{"outcome": "EXECUTED", "occurred_at": "2026-11-27T15:00:00Z"}'
# {"payment_id": "cc_maria", "decision_id": "dec_…", "decision": "CHALLENGE", "outcome": "EXECUTED",
#  "occurred_at": "2026-11-27T15:00:00Z", "history": "added", "repeated": false}
```

`CANCELLED` и `REJECTED` снимают ожидание (а платёж `ALLOW`/`WARN`, уже вошедший в историю,
исключают). Исход дописывается в `data/events/` строкой поручения и входит в историю движка решений
(в обучение — только после переноса человеком, `ti datasets export-serving`). Повтор того же исхода ничего не меняет
(`"repeated": true`), другой исход для того же платежа — 409, решения по платежу нет — 404.

## Режим сервиса: SHADOW и LIVE

Один переключатель «тестирование / бой». Новая установка стартует в `SHADOW`; установка, где
выпуск уже действовал до появления переключателя, при первом старте получает `LIVE` (прежнее
поведение). Режим хранится в состоянии сервиса и переживает перезапуск.

```sh
curl -s $URL/v1/settings/mode -H "X-API-Key: $DK"                      # режим, кто и когда менял, можно ли в LIVE
curl -s -X PUT $URL/v1/settings/mode -H "X-API-Key: $AK" -H "Content-Type: application/json" \
  -d '{"mode": "LIVE", "reason": "запуск"}'                    # без CHAMPION или модели не загружены → 409 с причиной
```

Итоговый режим решения — `SHADOW`, если `SHADOW` указан в режиме сервиса, в конфигурации решений
или в запросе (`PaymentRequest.mode`). Ответ `/v1/serving/decisions` (и `/answers`) содержит `decision` —
что решил сервис, и `applied_action` — что применить банку: в `SHADOW` всегда `ALLOW`, в `LIVE`
равен `decision`. В журнал решений пишутся оба поля и `mode`.

## Пример `/v1/serving/decisions`

Запрос (`PaymentRequest`, формат — `docs/spec/data-spec.md`; это контрольный случай Деспины из
образца):

```sh
curl -s -X POST $URL/v1/serving/decisions -H "X-API-Key: $DK" -H "Content-Type: application/json" -d '{
  "payment_id": "cc_maria", "customer_id": "cust_maria", "debtor_account_id": "acc_maria_cur",
  "amount": 48000.0, "currency": "EUR",
  "creditor_iban": "CY14002001280000000000000004", "creditor_name": "Student Mule",
  "payment_type": "SEPA_INSTANT", "vop_result": "MATCH", "vop_overridden": false,
  "channel": "MOBILE", "device_id": "dev_maria_new",
  "session": {"session_id": "ses_cc_maria", "login_at": "2026-11-27T14:02:00Z",
              "payee_added_in_session": true, "iban_pasted": true, "on_active_call": true},
  "requested_at": "2026-11-27T14:05:00Z", "mode": "LIVE"
}'
```

Ответ после обучения на образце:

```json
{
  "decision_id": "dec_641d239a13604fc3",
  "payment_id": "cc_maria",
  "decision": "HOLD",
  "risk_score": 0.6282515686487952,
  "reasons": [
    {
      "code": "AMOUNT_X_P95",
      "weight": 0.99,
      "text": "Сумма в 600 раз больше обычной"
    },
    {
      "code": "NEW_PAYEE",
      "weight": 0.71,
      "text": "Новый получатель"
    },
    {
      "code": "ON_ACTIVE_CALL",
      "weight": 0.28,
      "text": "Перевод во время телефонного звонка"
    }
  ],
  "scam_type_guess": "SAFE_ACCOUNT",
  "action": {
    "type": "HOLD",
    "flow_id": "safe_account_scam",
    "cooling_off_hours": 24,
    "notify_trusted_contact": true
  },
  "override": null,
  "analyst_summary": null,
  "model_version": "fraud-0001+scam_type-0001+mule-0001@dc-0001",
  "mode": "LIVE",
  "latency_ms": 52,
  "applied_action": "HOLD"
}
```

Тот же запрос на сервисе без выпущенных моделей — 503, в журнал ничего не пишется:

```json
{"error": "not_ready", "message": "нет выпущенных моделей (CHAMPION): …", "reason": "нет выпущенных моделей (CHAMPION)"}
```

Сервис в `LIVE`, а модели после перезапуска не загрузились (битый пакет, несовместимая версия) —
режим остаётся `LIVE`, решения отвечают 503, событие `readiness` — в аудите и в `GET /v1/monitoring`
(`readiness`). Ошибка модели на конкретном запросе — тоже 503 (`reason`: модель не ответила).

Ядро без моделей решений не принимает, но платежи банка это не останавливает: guard в режиме
`GUARD_FAIL_MODE=open` (по умолчанию) пропускает такой платёж без проверки (`PASSED_UNSCREENED`,
`unscreened_reason: core_not_ready`) и отмечает это — см. `guard/README.md`, «Ядро недоступно».

## Команды

```
ti datasets commit <dir> --purpose training|serving  # проверка → версия датасета контура (обязательно), печатает id и отчёт
ti datasets list
ti datasets export-serving <dir>            # история работы (+ метки и исходы) → каталог загрузки для проверки и commit TRAINING
ti features build --dataset <id> --for payments|accounts
ti train --dataset <id>                     # 3 → 1 → 2, отчёт, черновик порогов, контрольные случаи
ti models list | approve <version> [--force] [--reason ...] | promote <version> | rollback <name>
ti thresholds fit --model <fraud-version>   # пороги из бюджетов
ti decide --request <file.json>             # решение из командной строки
ti monitor                                  # сводка по журналу решений
ti bootstrap <dir> [--force]                # commit дважды (TRAINING и SERVING) → train → approve → promote
ti serve [--host] [--port]                  # uvicorn ti.api:app
ti contracts export                         # JSON Schema контрактов → contracts/schemas/
ti sources bank init                        # забрать базу банка (TI_BANK_URL, TI_BANK_KEY) → SERVING-версия
ti storage migrate                          # схема Postgres + перенос файлов TI_DATA_DIR в TI_DATABASE_URL (повторяемо)
```

## Маршруты

| Маршрут | Ключ | Что делает |
| --- | --- | --- |
| `GET /healthz` | — | всегда 200: `status`, `ready` (принимаются ли решения), `reason`; с любым ключом — ещё `reason_detail`, версии моделей и конфигурации, датасет, `mule_scores_as_of`, `service_mode` (SHADOW/LIVE), `storage` |
| `GET /readyz` | — | 200 `{"ready": true}` — решения принимаются; 503 `{"ready": false, "error": "not_ready", "reason"}` — нет |
| `GET /v1/settings/mode` | чтение | режим сервиса SHADOW/LIVE, `live_allowed`, `live_blockers` |
| `PUT /v1/settings/mode` | админ | сменить режим (`{"mode": "LIVE", "reason": "..."}`); LIVE без CHAMPION или без загруженных моделей → 409 |
| `POST /v1/training/datasets`, `POST /v1/serving/datasets` | данные | создать загрузку контура → `upload_id` (`purpose` в ответе: TRAINING или SERVING); дальше все `…/datasets/{upload_id}…` — по адресу того же контура, загрузка другого контура — 404 |
| `GET /v1/training/datasets`, `GET /v1/serving/datasets` | чтение | версии датасета контура (с `purpose`) |
| `POST /v1/serving/sources/bank/datasets` | данные | забрать выгрузку базы банка (`TI_BANK_URL`) → SERVING-версия, синхронно; тот же отпечаток — `UNCHANGED`; отказ проверок — 422 |
| `GET /v1/serving/sources/bank` | чтение | настроен ли источник «база банка» и итог последней инициализации |
| `POST /v1/serving/sources/boc/datasets` | данные | счета и выписки песочницы BoC → новая загрузка контура работы (SERVING; `next` — адрес commit); без `BOC_*` — 503 |
| `POST /v1/serving/sources/jinius/datasets` | данные | история платежей Jinius → новая загрузка контура работы (payees, payments; SERVING) |
| `POST /v1/serving/sources/jinius/remittances/screen` | данные | проверка строк файла оплаты поставщикам решением ядра; ничего не отправляет |
| `PUT /v1/{training\|serving}/datasets/{upload_id}/files/{entity}` | данные | файл сущности (Parquet/CSV) или `control_cases` |
| `POST /v1/{training\|serving}/datasets/{upload_id}/commit` | данные | 202: проверка → версия датасета в фоне, итог — `GET /v1/{training\|serving}/datasets/{upload_id}`; `?wait=true` — синхронно: 200 и отчёт (422 с отчётом при отказе); commit этой загрузки уже идёт → 409 `commit_busy` |
| `GET /v1/{training\|serving}/datasets/{upload_id}` | чтение | состояние загрузки `UPLOADING` / `COMMITTING` / `COMMITTED` / `FAILED`; `files` по сущностям (`bytes`, `rows`); в COMMITTING — `progress` (`phase`, `entity`, `entities_done` из `entities_total`, `rows_done`); итог — `dataset_id` и `report` или `error`. Процесс упал во время проверки → после старта `FAILED` с причиной; `purpose` загрузки |
| `POST /v1/serving/labels` | данные | метки пакетом (`{"labels": [...]}`) |
| `POST /v1/serving/decisions` | данные | решение по платежу (`decision` и `applied_action`) |
| `POST /v1/serving/decisions/{decision_id}/answers` | данные | ответы клиента на вопросы (только повышают решение) |
| `POST /v1/serving/payments/{payment_id}/outcome` | данные | исход платежа: `EXECUTED` / `CANCELLED` / `REJECTED` и `occurred_at` (идемпотентно) |
| `GET /v1/training/runs` | чтение | запуски обучения, новые сверху; постранично (`cursor`, `limit`, `next_cursor`) |
| `GET /v1/training/runs/{run_id}` | чтение | статус обучения и `progress`: шаг (`step`, `step_number` из `steps_total`, `step_started_at`), пройденные шаги с длительностью (`steps_done`), итерации CatBoost (`fit`: `iteration` из `iterations`) и `eta_seconds` (только на шагах обучения моделей, иначе null); FAILED — `failed_step` и краткий `error` |
| `GET /v1/status` | чтение | сводка: что идёт (`running.commits`, `running.training` с шагом и ходом), режим сервиса, готовность моделей (`ready`, `reason`, CHAMPION), последний завершённый запуск обучения, последний датасет (с `purpose`), версии по контурам (`datasets.TRAINING` / `datasets.SERVING`), история движка (`history`: `empty`, `dataset_id`, `customers`, `accounts`); только читает |
| `GET /v1/training/models` | чтение | реестр и текущий выпуск |
| `GET /v1/settings/decision-config` | чтение | активная конфигурация решений |
| `GET /v1/monitoring` | чтение | сводка по журналу решений, дрейф последней проверки, политика, готовность; только читает |
| `POST /v1/training/runs` | админ | запустить обучение в фоне (одно за раз) |
| `POST /v1/training/models/{version}/approve` | админ | CANDIDATE → CHALLENGER; `{"force": true}` — вопреки провалам |
| `POST /v1/training/models/{version}/promote` | админ | выпуск целиком (три модели запуска `version` + их конфигурация) → CHAMPION, перезагрузка; не загружается → 409, реестр не меняется |
| `POST /v1/training/models/{name}/rollback` | админ | откат выпуска целиком к прежнему (`name` — имя модели или любая её версия); не загружается → 409 |
| `PUT /v1/settings/decision-config[?dry_run=true&force=true&reason=…]` | админ | новая версия конфигурации для текущих моделей, сразу активна; контрольные случаи — как у PATCH |
| `POST /v1/settings/decision-config/simulate` | админ | прогон конфигурации на истории |
| `GET /v1/settings` | чтение | каталог всех настроек по разделам: что делает (рус/англ), тип, единицы, диапазон, умолчание, текущее значение, как менять |
| `GET /v1/settings/{section}` | чтение | один раздел каталога (`mode`, `budgets`, `segments`, `materiality`, `watchlist`, `challenge`, `pause`, `accounts`, `holdout`, `retrain`, `service`) |
| `GET /v1/settings/help` | чтение | порядок слоя решений, что работает без моделей, типовые сценарии |
| `PATCH /v1/settings/decision-config[?dry_run=true]` | админ | правка `{"comment", "changes": [{"path", "value"}]}` по путям каталога → новая версия; бюджеты (и `budgets.expected_unreported_fraud_share`) пересчитывают пороги; `dry_run` — разница, симуляция и контрольные случаи без записи. Случай, который проходил и перестаёт проходить на новых настройках, → 409 `control_cases_failed` (случай, решение, risk_score, порог); вопреки — `"force": true` + `"reason"` (в аудит) |
| `GET /v1/settings/decision-config/versions` | чтение | история версий: кто, когда, комментарий, разница |
| `POST /v1/settings/decision-config/versions/{version}/activate[?dry_run=true]` | админ | откат на прежнюю версию (`{"comment": "..."}`); контрольные случаи — как у PATCH (`force`, `reason` в теле); откат на версию, где случаи проходят, force не требует |
| `GET /v1/audit` | админ | журнал аудита: фильтры `event`, `subject`, `actor`, `since`, `until`; постранично (`cursor`, `limit`, `next_cursor`) |
| `GET /v1/audit/verify` | админ | проверка цепочки хешей журнала аудита: `ok`, сколько проверено, первая повреждённая запись |
| `POST /v1/serving/subjects/{customer_id}/erase[?dry_run=true]` | админ | удаление клиента по запросу: строки — из сырого хранилища и версий датасета, запросы в журнале решений обезличиваются, онлайн-хранилище забывает клиента; повтор идемпотентен; `dry_run` — только план |

Аудит (`ti.audit`): каждое изменяющее действие (решение, загрузка и commit, метки, обучение, одобрение,
выпуск, откат, конфигурация, режим, watchlist, политика переобучения, удаление) пишется в журнал с
хешем предыдущей записи. Персональных данных и открытых IBAN в журнале нет: решение — только
`decision_id` и действие, субъект удаления — необратимый псевдоним. Сбой записи аудита
административного действия отклоняет действие (503 `audit_unavailable`).

Ключ передаётся заголовком `X-API-Key`. Права по возрастанию: чтение (`TI_READ_KEY`) <
данные (`TI_DATA_KEY`) < администратор (`TI_ADMIN_KEY`); старший ключ разрешает всё, что младший. Ошибки — JSON `{"error": "...", "message": "..."}` без трассировок.

`/healthz` без ключа отвечает только `status`, `ready` и `reason`; версии, датасет и текст ошибки
загрузки — с любым ключом. `/docs` и `/openapi.json` при включённых ключах отключены. Файл загрузки больше
`TI_MAX_UPLOAD_MB` → 413. В журнале решений и в `control_cases.json` версии датасета нет открытого
IBAN (хеш тем же ключом и производные), а после commit в `data/uploads/<upload_id>/` остаётся только
`report.json`.

## Переменные окружения

| Имя | Назначение |
| --- | --- |
| `TI_DATA_DIR` | корень данных: датасеты, признаки, модели, реестр, журнал (по умолчанию `./data`, в образе `/data`) |
| `TI_IBAN_HASH_KEY` | ключ HMAC для IBAN; должен совпадать с ключом, которым зафиксированы данные |
| `TI_READ_KEY` | ключ X-API-Key только для маршрутов чтения (дашборды) |
| `TI_DATA_KEY` | ключ X-API-Key для загрузки данных и `/v1/serving/decisions` (и чтения) |
| `TI_ADMIN_KEY` | ключ X-API-Key для обучения, одобрения моделей и конфигурации |
| `TI_BANK_URL`, `TI_BANK_KEY` | адрес выгрузки базы банка и ключ к ней: при старте с пустой историей клиентов ядро само забирает базу как SERVING-версию (`/v1/serving/sources/bank`, `ti sources bank init`) |
| `TI_ALLOW_NO_AUTH` | `1` — разрешить старт без ключей (только для разработки) |
| `TI_ALLOW_EMPTY_IBAN_KEY` | `1` — разрешить старт с пустым `TI_IBAN_HASH_KEY` (только для разработки) |
| `TI_MAX_UPLOAD_MB` | предел размера одного файла загрузки, МБ (по умолчанию 200; больше → 413) |
| `TI_DATABASE_URL` | Postgres для реестра, конфигураций решений, журнала решений, запусков обучения, состояния сервиса, watchlist и аудита (миграции схемы при старте); не задан — файлы в `TI_DATA_DIR`. Датасеты, признаки и пакеты моделей всегда в `TI_DATA_DIR` |
| `TI_SINGLE_INSTANCE` | `1` — сервис всегда один процесс (один контейнер, один воркер): при старте запуски обучения и commit датасетов, оставшиеся активными от прежнего процесса, сразу помечаются FAILED (без ожидания 120 с пульса после пересоздания контейнера). По умолчанию выключено; с несколькими репликами не включать |
| `TI_RUN_AS` | пользователь, до которого entrypoint понижает права при запуске от root (по умолчанию `ti`) |
| `PORT` | порт uvicorn в контейнере (Railway задаёт сам) |

## Docker

```sh
docker build -t trust-issues .
docker run --rm -p 8000:8000 -v ti-data:/data \
  -e TI_DATA_KEY -e TI_ADMIN_KEY -e TI_IBAN_HASH_KEY trust-issues
```

В образе нет данных и моделей: они в томе `/data`.

Том `/data` часто принадлежит root. Контейнер по умолчанию работает от `ti`: если `/data`
недоступен для записи, entrypoint пишет причину в лог и выходит с кодом 78. Если контейнер
запущен от root (на Railway это настраивается), entrypoint делает `chown` тома и понижает права
до `ti` перед запуском uvicorn.

## Тесты

```sh
uv run pytest -q                 # всё (включая полный цикл через HTTP и ti bootstrap)
uv run pytest -q -m "not slow"   # быстрые
# тесты хранилищ на Postgres (иначе пропускаются), например на временной базе в Docker:
docker run -d --rm --name ti-pg -e POSTGRES_USER=ti -e POSTGRES_PASSWORD=ti -e POSTGRES_DB=ti_test -p 55432:5432 postgres:16-alpine
TI_TEST_DATABASE_URL=postgresql://ti:ti@localhost:55432/ti_test uv run pytest -q
```

CI (`.github/workflows/tests.yml`) на каждый push и pull request: `uv sync`, все тесты, Postgres
сервисом и `TI_TEST_DATABASE_URL`.
