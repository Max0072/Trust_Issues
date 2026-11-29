# Модули первой версии: контракты и зоны ответственности

Документ для исполнителей фазы 2 (обновлён в фазе 3: сборка, HTTP API, изменения контрактов — раздел «Решения фазы 3» в конце). Каждый исполнитель пишет один модуль, в своём пакете, и не может договориться с соседями. Всё общее зафиксировано в `ti.contracts`; здесь — что делает каждый модуль, какие функции он обязан реализовать и какие файлы ему принадлежат.

Задание — `docs/BUILD.md`, спецификации — `docs/spec/`. Если документ и код `ti.contracts` расходятся, прав код контрактов.

## Общие правила

1. **Импорты.** Модуль импортирует только `ti.contracts` и свой пакет (плюс сторонние библиотеки из `pyproject.toml`). Проверяет `tests/test_isolation.py`. Слой сборки (`ti.cli`, `ti.api`, в том числе `ti/api/pipeline.py`) — единственное место, где модули встречаются.
2. **Контракты не меняются в фазе 2.** Файлы `src/ti/contracts/**`, `contracts/schemas/**`, `tests/fixtures/**`, `tests/test_contracts.py`, `tests/test_isolation.py` принадлежат фазе 1. Если контракта не хватает — не обходите его, а опишите проблему в отчёте. Новые поля внутри своего пакета (свои классы, свои файлы) — можно.
3. **Публичные функции.** Сигнатуры в `src/ti/<модуль>/__init__.py` — контракт со слоем сборки: имена, параметры, типы и возвращаемые значения не менять. Реализацию можно разнести по файлам пакета; `__init__.py` должен продолжать экспортировать эти имена. Докстринг каждой функции — её спецификация.
4. **Тесты.** `tests/<модуль>/test_*.py`, только на образцах из `tests/fixtures/` (или на данных, созданных в `tmp_path`). Соседние модули не запускать. `uv run pytest` должен проходить целиком.
5. **Хранилища.** Модуль пишет только в свои папки (таблица ниже) и только в те пути, которые ему передали аргументом. `TI_DATA_DIR` и другие переменные окружения модули не читают: их читает слой сборки (`ti.api.pipeline.Settings.from_env`).
6. **Совместимость.** Читать артефакты только функциями `ti.contracts` (`read_*`): они проверяют `schema_version`. Пакет модели и таблица признаков сверяются по `feature_set_version`, конфигурация решений — по версиям моделей (`check_config_models`). При несовпадении — `ContractMismatch`, не тихий расчёт.

### Соглашения, общие для всех

| Тема | Правило | Где в коде |
| --- | --- | --- |
| Время | UTC, aware `datetime`; в Parquet `timestamp[us, tz=UTC]` | `ti.contracts.entities` |
| Пропуск | number/bool — `NaN`, category — `None`; «неизвестно» ≠ «нет» | `ti.contracts.features` |
| bool-признаки | float64 `0.0 / 1.0 / NaN` | `FeatureKind.BOOL` |
| Категории для CatBoost | `None` → `CAT_MISSING` (`"__NA__"`), строки | training, models |
| IBAN | в датасете только `hash_iban(iban, key)` (`ih_` + 32 hex) и производные `*_country`, `*_bank_code` (`iban_bank_code` → `CY:002`). Ключ — аргумент `iban_hash_key: bytes`, отпечаток в `DatasetManifest.iban_key_fingerprint` | `ti.contracts.entities` |
| Идентификаторы | `ds_NNNN`, `up_NNNN`, `ft_NNNN`, `dc-NNNN`, `tr_NNNN`, модели `<name>-NNNN` (`fraud-0003`); `paths.next_id(parent, prefix, suffix)` | `ti.contracts.paths` |
| Версия в ответе | `Decision.model_version = format_model_version(models, config_version)` → `fraud-0003+scam_type-0003+mule-0003@dc-0007` | `ti.contracts.decision_api` |
| Порядок действий | `PaymentAction.rank`, `.at_least()`, `PaymentAction.max(...)`; так же `AccountAction` | `ti.contracts.enums` |
| Демо-персонажи | `DEMO_PERSONAS` (`cust_maria`, `cust_andreas`, `cust_student_mule` и их счета), `MARIA_SAVINGS_ACCOUNT_ID` | `ti.contracts.service` |
| Метка на момент | `effective_labels(rows, cutoff)` — строка с самым поздним `known_at` | `ti.contracts.artifacts` |
| Текст причины | `render_reason_text(code, features)` | `ti.contracts.reasons` |

## Шесть артефактов

| Артефакт | Модель | Файлы | Пишет | Читают |
| --- | --- | --- | --- | --- |
| Версия датасета | `DatasetManifest` (+ `ValidationReport`), сущности по `stored_spec(entity)` | `data/datasets/<ds>/{manifest.json, <entity>.parquet, labels.parquet, control_cases.json}` | datasets | features, слой сборки |
| Таблица признаков | `FeatureTableManifest` | `data/features/<ft>/{manifest.json, data.parquet}` | features, training (`mule_oof_scores`), mule (`score_accounts`) | training, models, decision, mule |
| Пакет модели | `ModelPackageManifest`, `TrainingReport` | `data/models/<name>-NNNN/{model.cbm, manifest.json, report.json}` | training (слой сборки дописывает в `report.json` только `control_cases` и `decision_config_version`) | models, registry (report), слой сборки |
| Конфигурация решений | `DecisionConfig` | `data/config/decision/<dc>.json` | слой сборки (результат `decision.fit_thresholds` / `default_config`) | decision, mule (`account_policy`), monitoring |
| Журнал решений | `DecisionRecord` | `data/decisions/<YYYY-MM-DD>.jsonl` | слой сборки (результат `decision.decide`) | monitoring |
| Метки | `LabelRow` | сущность `labels` в датасете; хранилище `data/labels/labels_NNNN.parquet` | generator (в загрузке), datasets | features, monitoring, mule |

Сущности загрузки — `ENTITY_SPECS` (upload-форма, IBAN открытым текстом) и `stored_spec(entity)` (форма в датасете). Отличия от таблиц `data-spec.md`, принятые в фазе 1, перечислены в конце документа.

## Цепочка сборки

Код — `src/ti/api/pipeline.py`. Модули видят только свои аргументы.

```
ti bootstrap <каталог загрузки> [--force]             # = run_bootstrap; генератора нет (отложен)
datasets.commit_directory(src_dir, …, TRAINING)       → ValidationReport (ds_NNNN, обучение)
datasets.commit_directory(src_dir, …, SERVING)        → ValidationReport (ds_NNNN, история движка решений)
features.build_feature_table(ds, ACCOUNT, …)          → ft счетов
features.build_feature_table(ds, PAYMENT, …)          → ft платежей (payee/sender_mule_score = NaN)
registry.next_model_version(…, MULE)
training.train_mule(ft счетов, models/mule-N, …)      → пакет модели 3;  registry.register
training.mule_oof_scores(ft счетов, …)                → ft счетов + mule_score (out-of-fold по времени)
features.attach_mule_scores(ft платежей, ft oof, …)   → ft платежей с mule
training.train_fraud(ft с mule, models/fraud-N, …)    → пакет модели 1;  registry.register
training.train_scam_type(ft с mule, …)                → пакет модели 2;  registry.register
models.load_model(fraud) + models.score_feature_table(ft с mule)  → payment_id, probability
decision.fit_thresholds(ft с mule, scores, base_config, models=…, version=dc-N) → DecisionConfig (DRAFT)
  # base_config = действующая конфигурация (всё, что задаёт человек, наследуется; подбираются только пороги);
  # действующей нет (первое обучение) — decision.default_config
registry.attach_decision_config(каждая версия, dc-N)
run_control_cases: DecisionEngine.build(as_of = ControlCaseSet.as_of) → decision.check_control_case(case, record, cfg)
  → результаты (решение, оценка, порог, сегмент, decision_config_version — схема пакета 2.1) в report.json
  всех трёх пакетов; TrainingRun.warnings, timings_s
pipeline.refresh_release_draft (в run_approve): действующая конфигурация сменилась после обучения →
  новый черновик от неё (run_fit_thresholds) и пересчёт контрольных случаев в отчётах трёх моделей
registry.approve(version, report[, force]) → registry.promote(version, check=…)
  # promote/rollback — выпуск целиком: три модели одного запуска + их dc-N, одной транзакцией реестра;
  # check собирает DecisionEngine выпуска до записи: не собрался → ReleaseNotLoadable (HTTP 409, CLI код 1)
  # блокирующие провалы (проверки, контрольные случаи) → отказ; force → ModelEntry.forced_approval + history FORCED

DecisionEngine.load (старт сервиса, после promote/rollback/PUT конфигурации):
  есть выпуск → from_registry: история = pipeline.serving_dataset_id = datasets.current_dataset(
    purposes=(SERVING,)) (только SERVING-версии + метки + data/events); SERVING-версий нет (или другой ключ
    IBAN) → пустая история (features.empty_online_store: решения как для клиентов без истории);
    обучение/пороги/мониторинг — pipeline.current_dataset_id (только TRAINING). Контуры независимы. Новая SERVING-версия
    (commit через API → Service.after_commit сразу; CLI → сверка раз в 15 с) пересобирает движок без переобучения
  нет выпуска или он не грузится → NotReady (NO_RELEASE / LOAD_FAILED): движка нет, решения и /answers —
    HTTP 503 not_ready, ничего в журнал; остальной сервис работает. Режима «только правила» нет.
    Service сверяет выпуск в реестре раз в 15 с (сменил другой экземпляр → пересборка в фоне);
    не загрузился — повтор не чаще раза в 5 мин; готовность — state service.readiness + аудит readiness
DecisionEngine.build / from_registry:
  features.build_online_store(ds, iban_hash_key, as_of)
  grid = features.mule_grid_moment(as_of or сейчас)                     # полночь UTC
  features.build_feature_table(ds, ACCOUNT, tmp, as_of=grid) → mule.score_accounts(…, mule_runner) → mule.latest_scores
  store.load_mule_scores(scores, as_of=grid)        # оценка действует для t в [grid, grid + 24 ч)
DecisionEngine.decide(request):
  если mule_grid_moment(clock()) новее загруженной сетки → пересчёт оценок модели 3 в фоновом потоке
    (один одновременно; решения не ждут; до конца пересчёта — прежние оценки, пока в окне, иначе NaN;
    ошибка → повтор не раньше чем через 10 минут)
  повтор payment_id → прежняя запись (DecisionMemory), журнал не пишется
  snapshot = store.snapshot(request)
  fraud, scam = runners[...].predict(snapshot.features)    # не вызываются, если facts.is_own_account
    # ошибка модели → NotReady(MODEL_FAILED) → 503, журнал не пишется (не тихий ALLOW по правилам)
  record = decision.decide(request, snapshot, fraud, scam, config)
  record = redact_decision_record(record, key)               # в журнале нет открытого IBAN
  append_decision_records(log_dir, [record]); store.record_decision(request, applied_decision(decision))
    # история следует applied_action: ALLOW / WARN и всё в SHADOW — сразу в истории (как ALLOW);
    # CHALLENGE / COOLING_OFF / HOLD в LIVE — ждут исхода
DecisionEngine.record_outcome(payment_id, EXECUTED | CANCELLED | REJECTED, occurred_at):
  datasets.append_events(data/events, sessions + payments)  # строка поручения с outcome, stored-форма
    # known_at по applied_action: ALLOW / WARN и SHADOW — requested_at, остановленные — occurred_at
    # модели не загружены → исход пишется только в события (онлайн-хранилища нет)
  EXECUTED → store.confirm_execution(payment_id, executed_at=known_at, request=…)
  CANCELLED / REJECTED → store.cancel_payment(payment_id)   # офлайн такие исходы исключены (EXCLUDED_OUTCOMES)
  повтор того же исхода — ничего не пишет; другой исход → OutcomeConflict (409)

run_monitor: read_decision_log + read_labels → monitoring.summarize(records, labels, config)
```

## Модули

### sources/generator — синтетика (ОТЛОЖЕНО)

> Генератор отложен решением владельца: в этой версии `ti.sources.generator.generate` — заглушка
> (`NotImplementedError`), команд `ti generate` и `ti demo bootstrap` нет. Данные приходят только через
> загрузку (`ti bootstrap <каталог>`, `POST /v1/training/datasets` и `/v1/serving/datasets`); механика проверяется на образце
> `tests/fixtures/`. Ниже — задание на будущее.

- **Отвечает за:** детерминированный датасет в upload-форме по `data-spec.md` («Синтетический датасет»: персоны, сценарии, ложные срабатывания, инварианты), метки, три контрольных случая.
- **Функции:**
  - `generate(out_dir: Path, *, customers: int = 2000, seed: int = 42, history_days: int = 180, eval_days: int = 45, eval_end: datetime = EVAL_END_DEFAULT) -> GenerationSummary`
- **Пишет:** `out_dir/<entity>.parquet` для customers, accounts, devices, sessions, payees, transactions, payments, labels через `write_entity(..., stored=False)`; `out_dir/control_cases.json` через `write_control_cases`. Метки HONEST не пишет (созревание делает datasets).
- **Читает:** ничего.
- **Обязательно для демо:** персонажи с id из `DEMO_PERSONAS`; у студента-дропа счёт открыт за 9 дней до платежа Деспины, до него только 2 мелких входящих (≤ €300), нет смены устройства; у Деспины ровно 5 получателей за 180 дней (3 коммунальные + 2 аптеки, ≤ €300), сбережения €50–60 тыс. на `MARIA_SAVINGS_ACCOUNT_ID`; Андреас — `customer_type=RETAIL`, `SELF_EMPLOYED` (как в data-spec.md), постоянные поставщики. Контрольный случай «новый IBAN» — сумма от €1 000 (порог существенности RETAIL; см. «Решения фазы 3»). `PaymentRequest` в случаях должен ссылаться на существующие `customer_id`, `debtor_account_id`, `device_id`.
- **Файлы:** `src/ti/sources/generator/**`, `tests/generator/**`.

### datasets — приём, проверки, версии

- **Отвечает за:** загрузки по контурам (`POST /v1/training/datasets` | `/v1/serving/datasets`, `PUT …/files/{entity}`, `POST …/commit`), все проверки из `data-spec.md` («Проверки при commit»), хеширование IBAN, созревание меток, хранилище меток `POST /v1/serving/labels`, неизменяемые версии датасета.
- **Функции:**
  - `create_upload(uploads_root: Path) -> str`
  - `put_entity_file(upload_dir: Path, entity: str, source: Path | bytes, *, fmt: Literal["parquet", "csv"] | None = None) -> Path`
  - `put_control_cases(upload_dir: Path, source: Path | bytes) -> Path`
  - `validate_upload(upload_dir: Path, *, iban_hash_key: bytes) -> ValidationReport` — схема датасета 1.4: `transactions.counterparty_iban`/`counterparty_name`/`payment_type`, `accounts.iban` и (с 1.4) `transactions.balance_after` (и их хеши в stored-форме) — колонки обязательны, значения могут быть пустыми в обоих контурах (предупреждение `null_share`); `AccountType.CARD`. Признаки: пустой контрагент ни с чем не соединяется, пустой `payment_type` — не перевод (`features.sql.out_all_sql`)
  - `create_upload(uploads_root, purpose=TRAINING)` (SERVING → `purpose.json` в загрузке), `upload_purpose(upload_dir) -> DatasetPurpose`
  - `commit_upload(upload_dir: Path, datasets_root: Path, *, iban_hash_key: bytes, labels_store_dir: Path | None = None, source: str | None = None, maturation_days: int = 30, now: datetime | None = None, progress: CommitProgressCallback | None = None, purpose: DatasetPurpose | None = None) -> ValidationReport` — при error бросает `DatasetRejected(report)`; `progress` получает `CommitProgress` (фаза, сущность, пройдено сущностей и строк); `purpose` (None — из загрузки) → `DatasetManifest.purpose`; контуры независимы: одинаковые `customer_id`/`account_id` в TRAINING и SERVING допустимы, повтор внутри контура — обновление
  - `upload_files(upload_dir)`, `dataset_files(dataset_dir) -> dict[str, UploadedFile]` (размер, строки), `read_upload_report(upload_dir) -> ValidationReport | None`
  - `commit_directory(src_dir: Path, uploads_root: Path, datasets_root: Path, *, iban_hash_key: bytes, labels_store_dir: Path | None = None, source: str | None = None, purpose: DatasetPurpose = TRAINING) -> ValidationReport`
  - `append_labels(labels_store_dir: Path, rows: Sequence[LabelRow]) -> Path`
  - `list_datasets(datasets_root: Path) -> list[DatasetManifest]`, `latest_dataset(datasets_root: Path) -> DatasetManifest | None`, `base_datasets(datasets_root, purposes=None)` — загруженные версии без `merge:`
  - класс `DatasetRejected(Exception)` с полем `report`
  - сверх списка (фаза 2): `append_events(...)` — поток событий, `current_dataset(..., purposes=(TRAINING,))` — «актуальный датасет» (версии выбранных назначений [+ метки + события, если переданы] → обычная версия `ds_NNNN` с source `merge:…`; с SERVING-частью — purpose=SERVING, обучаться на ней нельзя). `pipeline.current_dataset_id` (обучение) — только TRAINING-версии, без хранилищ меток и событий; `pipeline.serving_dataset_id` (история движка) — SERVING + оба хранилища; commit через pipeline метки хранилища в версию не подмешивает. Переобучение — решение человека на проверенных данных: из работы в обучение автоматически ничего не идёт. Перенос — `ti datasets export-serving <каталог>` (`ti.api.serving_export`) → проверка → `ti datasets commit <каталог>`. Автозапуск обучения считает «новые метки» только по TRAINING-версиям после обучения выпуска (`routes/monitoring.new_training_labels`)
- **Читает:** файлы загрузки (upload-форма), `data/labels/*.parquet`.
- **Пишет:** `data/uploads/<up>/` (после успешного commit — только `report.json`), `data/datasets/<ds>/` (stored-форма, `labels.parquet` через `write_labels`, `control_cases.json` без открытого IBAN — `redact_control_cases` ключом версии, `manifest.json`), `data/labels/labels_NNNN.parquet`, `data/events/<entity>/events_NNNN.parquet` (`append_events`; слой сборки пишет сюда исходы поручений).
- **Образцы:** `tests/fixtures/upload/` — валидная загрузка; её commit ключом из `fixture_info.json` должен дать данные, эквивалентные `tests/fixtures/data/datasets/ds_0001/` (тот же состав колонок и строк сущностей; метки с созреванием).
- **Файлы:** `src/ti/datasets/**`, `tests/datasets/**`.

### features — признаки на момент события и онлайн-снимки

- **Отвечает за:** расчёт всех признаков реестра (`PAYMENT_FEATURES`, `ACCOUNT_FEATURES`) и фактов `PaymentFacts` строго по `known_at <= as_of` (DuckDB по Parquet); служебных колонок таблицы счетов `ACCOUNT_SIGNAL_COLUMNS` (`reported_fraud_count` в `extra_columns`: не признак модели, с fs-1.2); присоединение меток; подстановку `mule_score`; `OnlineStore` в памяти с тем же расчётом.
- **Функции:**
  - `build_feature_table(dataset_dir: Path, subject: SubjectType, out_root: Path, *, as_of: datetime | None = None, with_labels: bool = True) -> FeatureTableManifest`
  - `attach_mule_scores(payment_table_dir: Path, scored_account_table_dir: Path, out_root: Path) -> FeatureTableManifest`
  - `build_online_store(dataset_dir: Path, *, iban_hash_key: bytes, as_of: datetime | None = None) -> OnlineStore`
  - класс `InMemoryOnlineStore` — реализация протокола `ti.contracts.OnlineStore` (`snapshot`, `record_decision`, `confirm_execution`, `cancel_payment`, `load_mule_scores`, `add_labels`, атрибут `feature_set_version`); сверх протокола — `pending_payments`, `mule_score_at`, `drop_mule_scores_before`. Запрос может прийти с открытым `creditor_iban` или с `creditor_iban_hash` и производными (`LoggedPaymentRequest`: журнал, контрольные случаи версии датасета).
- **Пара «поручение — проводка»** (`payments.transaction_id`) входит в историю одной строкой: той стороной, о которой узнали раньше (при равных `known_at` — поручением). `dormant_then_active` берёт предыдущую проводку счёта только среди видимых на момент снимка.
- **Читает:** версию датасета; оценённую таблицу счетов (для `attach_mule_scores`).
- **Пишет:** `<out_root>/<ft_NNNN>/` через `write_feature_table`.
- **Колонки таблиц:** PAYMENT — `PAYMENT_KEY_COLUMNS` + `fact_columns()` + `feature_names(PAYMENT)` + `PAYMENT_LABEL_COLUMNS`; ACCOUNT — `ACCOUNT_KEY_COLUMNS` + `feature_names(ACCOUNT)` + `ACCOUNT_LABEL_COLUMNS`. Без меток (`with_labels=False`) `label_columns=[]`. Строки факта — `payment_facts_to_row`.
- **Факты:** `payee_on_watchlist` — у IBAN получателя (счёт BoC) действующая метка MULE на момент платежа; `payee_established` — клиент платил этому IBAN до первой метки MULE/алерта по нему; `is_own_account` — получатель — счёт того же клиента (или `Payee.is_own_account`).
- **Признаков нет в данных** (`contact_change_days`, `hops_to_known_mule` при отсутствии запроса графа, SDK-поля) — NaN. Payee-агрегаты из файла (`payments_count` и т. п.) — снимок, для признаков на момент события их не использовать: считать из `transactions`/`payments`.
- **Образцы:** `ds_0001`, таблицы `ft_0001`…`ft_0004` — эталон формы (значения признаков в образцах случайные, по ним проверять только схему).
- **Файлы:** `src/ti/features/**`, `tests/features/**`.

### training — обучение 3 → 1 → 2

- **Отвечает за:** разбиение по времени, CatBoost, автопроверки, `report.json`; out-of-fold `mule_score` для модели 1.
- **Функции:**
  - `train_mule(account_table_dir: Path, package_dir: Path, *, version: str, training_run_id: str | None = None, params: TrainingParams | None = None, champion_package_dir: Path | None = None) -> ModelPackageManifest`
  - `mule_oof_scores(account_table_dir: Path, out_root: Path, *, params: TrainingParams | None = None) -> FeatureTableManifest`
  - `train_fraud(payment_table_dir: Path, package_dir: Path, *, version: str, training_run_id: str | None = None, params: TrainingParams | None = None, champion_package_dir: Path | None = None) -> ModelPackageManifest`
  - `train_scam_type(...)` — та же сигнатура, что `train_fraud`
  - у всех четырёх — необязательный `progress: FitProgressCallback` (итерации CatBoost «N из M», фазы `fit`, `oof k/n`, `without:<признак>`); модуль сам ход не пишет
- **Читает:** таблицы признаков; пакет текущего CHAMPION (`champion_package_dir`) для сравнения.
- **Пишет:** пакет модели целиком (`write_model_manifest`, `write_training_report`, `model.cbm` по `model_file_path`); оценённую таблицу счетов в `<out_root>/<ft_NNNN>/`.
- **Цели:** модель 3 — `label` MULE=1 / NOT_MULE=0; модель 1 — FRAUD=1, HONEST=0 (PROBABLE_FRAUD — по `params.include_probable_fraud`); модель 2 — FRAUD со `scam_type`, классы — все `ScamType`.
- **Оценка:** сырая вероятность CatBoost (`predict_proba`: Logloss → P(1), MultiClass → softmax); отдельного шага пост-обработки нет. `report.reliability_curve` и `reliability_error` (ECE на test) — справка, не проверка.
- **Образцы:** `ft_0002` (счета), `ft_0004` (платежи с mule); готовые пакеты `models/*-0001` — эталон формы.
- **Файлы:** `src/ti/training/**`, `tests/training/**`.

### models — исполнение

- **Отвечает за:** загрузку пакета, `predict` (сырая вероятность CatBoost; бинарная P(1) не выше 1 − 1e-6), TreeSHAP → три причины, пакетную оценку таблицы. Пакет другой MAJOR-версии схемы (1.x) — `ContractMismatch`.
- **Функции:**
  - `load_model(package_dir: Path, *, expected_feature_set_version: str = FEATURE_SET_VERSION) -> ModelRunner`
  - `score_feature_table(model: ModelRunner, table_dir: Path) -> pd.DataFrame` — `key_columns` + `probability` (BINARY) или `proba_<class>` + `top_class` (MULTICLASS)
  - `contributions_to_reasons(contributions: Mapping[str, float], subject: SubjectType, features: FeatureVector | None = None, *, top_k: int = 3) -> list[Reason]`
  - класс `CatBoostModelRunner` — реализация протокола `ti.contracts.ModelRunner`
- **Читает:** пакет модели, таблицу признаков.
- **Пишет:** ничего.
- **Образцы:** `models/mule-0001`, `fraud-0001`, `scam_type-0001` (настоящие CatBoost-файлы) и `ft_0002`, `ft_0004`.
- **Файлы:** `src/ti/models/**`, `tests/models/**`.

### decision — слой решений

- **Отвечает за:** правила и пороги (порядок — докстринг пакета), holdout, сценарии вопросов, ответы клиента, подбор порогов из бюджетов (база — платежи без жалобы, `HONEST`; эффективный бюджет CHALLENGE+/COOLING_OFF+ = бюджет + `budgets.expected_unreported_fraud_share`, не больше 1, HOLD без поправки; нижние границы `threshold_fit`, малые сегменты — общий подбор; отчёт `ThresholdFitSegment.levels`/`threshold_source`/`budget`), симуляцию, проверку контрольных случаев, стартовую конфигурацию.
- **Функции:**
  - `default_config(models: ModelVersions, *, version: str, created_at: datetime | None = None) -> DecisionConfig`
  - `select_segment(config: DecisionConfig, facts: PaymentFacts) -> SegmentPolicy`
  - `threshold_action(segment: SegmentPolicy, risk_score: float) -> PaymentAction`
  - `is_holdout(payment_id: str, holdout_share: float) -> bool`
  - `decide(request: PaymentRequest, snapshot: OnlineSnapshot, fraud: Prediction | None, scam_type: Prediction | None, config: DecisionConfig, *, decision_id: str | None = None, now: datetime | None = None) -> DecisionRecord`
  - `apply_challenge_answers(record: DecisionRecord, answers: Sequence[ChallengeAnswer], config: DecisionConfig, *, now: datetime | None = None) -> DecisionRecord`
  - `fit_thresholds(payment_table_dir: Path, fraud_scores: pd.DataFrame, base_config: DecisionConfig, *, models: ModelVersions, version: str, now: datetime | None = None) -> DecisionConfig`
  - `simulate(payment_table_dir: Path, fraud_scores: pd.DataFrame, config: DecisionConfig) -> ThresholdFitReport`
  - `check_control_case(case: ControlCase, record: DecisionRecord, config: DecisionConfig | None = None) -> ControlCaseResult` — с `config` заполняет `threshold`
- **Читает:** таблицу признаков платежей (колонки `fact_*`, `label`, `as_of`), конфигурацию (объектом).
- **Пишет:** ничего (возвращает объекты; на диск пишет слой сборки).
- **Образцы:** `config/decision/dc-0001.json` (эталон конфигурации и сценариев вопросов из системного дизайна), `decisions/*.jsonl` (эталон `DecisionRecord`), `ft_0004`.
- **Файлы:** `src/ti/decision/**`, `tests/decision/**`.

### registry — реестр моделей

- **Отвечает за:** `data/registry/registry.json`, статусы CANDIDATE → CHALLENGER → CHAMPION → RETIRED, связку «модель + черновик порогов», откат, журнал действий.
- **Функции:**
  - `load_state(registry_path: Path) -> RegistryState`
  - `next_model_version(registry_path: Path, models_root: Path, name: ModelName) -> str`
  - `register(registry_path: Path, package_dir: Path, *, data_root: Path, actor: str = "system") -> ModelEntry`
  - `attach_decision_config(registry_path: Path, version: str, decision_config_version: str, *, actor: str = "system") -> ModelEntry`
  - `list_models(registry_path: Path, name: ModelName | None = None) -> list[ModelEntry]`
  - `get_entry(registry_path: Path, version: str) -> ModelEntry`
  - `approve(registry_path: Path, version: str, report: TrainingReport, *, actor: str, force: bool = False, reason: str = "") -> ModelEntry`
  - `set_active_decision_config(registry_path: Path, decision_config_version: str, *, actor: str) -> RegistryState` (фаза 3)
  - `champion(registry_path: Path, name: ModelName) -> ModelEntry | None`
  - `promote(registry_path: Path, version: str, *, actor: str, check=None) -> ModelEntry` — выпуск целиком: три модели запуска `version` и их конфигурация; `check(ActiveRelease)` вызывается до записи, исключение отменяет транзакцию
  - `rollback(registry_path: Path, name: ModelName, *, actor: str, check=None) -> ModelEntry` — откат выпуска целиком к прежнему
  - `active_release(registry_path: Path) -> ActiveRelease`
  - `release_versions(registry_path: Path, training_run_id: str) -> ModelVersions`
  - класс `RegistryError(Exception)`
- **Читает:** `manifest.json` пакета (при register), `TrainingReport` (аргументом).
- **Пишет:** только `registry.json` (через `write_json`, формат `RegistryState`).
- **Образцы:** `registry/registry.json` (три CHAMPION, активна `dc-0001`), пакеты `models/*-0001`.
- **Файлы:** `src/ti/registry/**`, `tests/registry/**`.

### mule — оценка счетов и алерты

- **Отвечает за:** `mule_score` по таблице счетов, лестницу `AccountAction`, алерты для аналитика с подавлением повторов (подавление после отказа снимает рост `reported_fraud_count` — служебной колонки, не признака — или `shared_device_clients`).
- **Функции:**
  - `score_accounts(account_table_dir: Path, model: ModelRunner, out_root: Path) -> FeatureTableManifest`
  - `latest_scores(scored_table_dir: Path) -> dict[str, float]`
  - `recommend_action(mule_score: float, policy: AccountPolicy) -> AccountAction | None`
  - `build_alerts(scored_table_dir: Path, policy: AccountPolicy, *, model: ModelRunner, existing: Sequence[MuleAlert] = (), labels: Sequence[LabelRow] = (), now: datetime | None = None) -> list[MuleAlert]`
  - `read_alerts(path: Path) -> list[MuleAlert]`, `append_alerts(path: Path, alerts: Sequence[MuleAlert]) -> int`
- **Читает:** таблицу признаков счетов; модель 3 — объектом `ModelRunner` (в тестах — свой простой фейк, реализующий протокол; `ti.models` не импортировать).
- **Пишет:** оценённую таблицу счетов в `<out_root>/<ft_NNNN>/`; `data/mule/alerts.jsonl` (путь аргументом).
- **Образцы:** `ft_0002`, `ft_0003` (эталон оценённой таблицы), `account_policy` в `dc-0001.json`.
- **Файлы:** `src/ti/mule/**`, `tests/mule/**`.

### monitoring — сводка

- **Отвечает за:** одну сводку по журналу решений и меткам.
- **Функции:**
  - `summarize(records: Sequence[DecisionRecord], labels: Sequence[LabelRow] = (), config: DecisionConfig | None = None, *, now: datetime | None = None) -> MonitoringSummary`
- **Читает:** объекты (журнал и метки читает слой сборки функциями контрактов).
- **Пишет:** ничего.
- **Образцы:** `decisions/*.jsonl`, `datasets/ds_0001/labels.parquet`, `labels/`, `dc-0001.json`.
- **Файлы:** `src/ti/monitoring/**`, `tests/monitoring/**`.
- **Шаг 1 второй волны (дрейф и автозапуск обучения):** `drift_report(records, reference, *, features, categorical, feature_set_version, labels, config, policy, new_labels_since, now) -> DriftReport` (PSI признаков: таблица обучения fraud-выпуска против `DecisionRecord.features` недавних решений; оценки — окно против предыдущего окна; задержка меток; доли действий против бюджета; без векторов признаков — поля запроса и `missing_journal_fields`), `retrain_reasons(report, policy, quality=True)`, `due(last_check_at, policy, now)`, `count_new_labels`, `psi_numeric` / `psi_categorical` / `psi_from_counts`, `RetrainPolicy`, `RetrainCheck`. Ключи состояния сервиса `monitoring.retrain_policy`, `monitoring.state`. Маршруты — `src/ti/api/routes/monitoring.py`: `GET /v1/monitoring` (прежняя сводка + `drift`, `retrain`; проверка не чаще `check_interval_minutes`), `POST /v1/monitoring/check` (администратор, принудительно), `GET`/`PUT /v1/settings/retraining-policy` (PUT — администратор, поля тела заменяют текущие). Срабатывание → `Service.start_training(None, None)`; дрейф запускает обучение один раз на CHAMPION (пока тот запуск не FAILED), метки считаются от момента обучения выпуска или прошлого автозапуска.

### audit — аудит и удаление по запросу субъекта

- **Отвечает за:** журнал аудита с цепочкой хешей (`AuditLog`: запись, выборка с фильтрами, `verify`), обёртки хранилищ, которые пишут аудит при изменении (`AuditedRegistryStore`, `AuditedWatchlistStore`, `AuditedStateStore`, `AuditedDecisionLog`), удаление субъекта (`erase_subject`: сбор идентификаторов, план при `dry_run`, запись в аудит, исполнение по владельцам данных — `Eraser`), обезличивание (`Pseudonymizer`, `Scrubber`).
- **Читает / пишет:** только то, что передал слой сборки: `AuditStore` (`svc.storage.audit`), хранилища для обёрток, список `Eraser`. Хранилищ сам не открывает.
- **Правила:** в аудите нет персональных данных и открытых IBAN (решение — `decision_id` и действие, субъект удаления — необратимый псевдоним); сбой аудита административного действия отклоняет действие (`AuditUnavailable` → 503 `audit_unavailable`), сбой аудита решения решение не роняет. События — `ti.audit.EVENTS`.
- **Маршруты** (`src/ti/api/routes/audit.py`, ключ администратора): `GET /v1/audit` (фильтры `event`, `subject`, `actor`, `since`, `until`; `cursor`/`limit`), `GET /v1/audit/verify` (цепочка хешей, первая повреждённая запись), `POST /v1/serving/subjects/{customer_id}/erase[?dry_run=true]` (удаление клиента; повтор идемпотентен; модели, обученные на затронутых данных, помечаются «требует переобучения» в состоянии сервиса).
- **Файлы:** `src/ti/audit/**`, `tests/audit/**`.

### api и cli — слой сборки (фаза 3)

- `src/ti/cli.py` — все команды BUILD.md, тела вызывают `ti.api.pipeline`. Известные ошибки — одна строка в stderr, код 1; `ti bootstrap`, остановленный на approve, — код 2.
- `src/ti/api/pipeline.py` — цепочки выше: `Settings`, `run_commit`, `upload_create/put/commit`, `run_append_labels`, `current_dataset_id` (TRAINING), `serving_dataset_id` (только SERVING, история решений; None — пустая), `history_customers`, `control_case_sets` (случаи всех версий; `run_control_cases` считает их на SERVING-истории, случай без клиента в истории — пропуск с предупреждением), `run_training`, `run_fit_thresholds`, `run_control_cases`, `run_approve(force)`, `run_promote`, `run_rollback`, `run_put_decision_config`, `run_simulate`, `run_monitor`, `run_bootstrap`, `DecisionMemory` (решения по `decision_id`/`payment_id`, одна на процесс, восстанавливается из журнала), `OutcomeLog` (записанные исходы), `NotReady`, `DecisionEngine` (`load`, `from_registry`, `from_release`, `build`, `decide`, `answer`, `record_outcome`, `clock`, `wait_mule_refresh`).
- `src/ti/api/progress.py` — ход долгих операций: `RunProgress` (шаги `TrainingStep`, итерации и ETA запуска обучения, запись не чаще 2 с), `CommitTracker` и состояние фиксации `DatasetCommitState` в состоянии сервиса (ключ `dataset_commit:<upload_id>`, пульс; COMMITTING остановившегося процесса → FAILED), `short_error` (ошибка без IBAN и секретов). `src/ti/api/commits.py` — commit загрузки в фоне или синхронно (`wait`), `upload_status`, `sweep` при старте.
- `src/ti/api/service.py` — `AuthConfig` (X-API-Key, `hmac.compare_digest`), `Service` (текущий движок или `NotReady`, перезагрузка, сверка выпуска с реестром и режим сервиса с TTL 15 с, фоновое обучение — одно за раз, удаление субъекта с короткой блокировкой только на подмену движка).
- `src/ti/api/app.py` — `create_app(settings=None, auth=None)` (с шага 0 второй волны маршруты — в `src/ti/api/routes/`, см. «Шаг 0»): маршруты BUILD.md + `GET /v1/training/datasets`, `GET /v1/serving/datasets`, `POST /v1/serving/decisions/{decision_id}/answers`, `POST /v1/serving/payments/{payment_id}/outcome`; `ti.api.app` = `create_app()` (окружение читается при старте). `GET /healthz` всегда 200: без ключа — `status`, `ready`, `reason`; подробности (`reason_detail`, версии, датасет, `mule_scores_as_of`) — с любым ключом; `GET /readyz` — 200/503; `/docs` и `/openapi.json` при включённых ключах отключены.
- `src/ti/api/entrypoint.py` — запуск в контейнере: проверка записи в `TI_DATA_DIR` (нет — код 78), при запуске от root — `chown` и понижение прав до `TI_RUN_AS`.
- `src/ti/sources/bank` + `src/ti/api/routes/sources_bank.py` — источник «база банка»: банк владеет данными клиентов, ядро забирает его выгрузку (`GET <TI_BANK_URL>/bank/export/manifest` и `/bank/export/files/{name}`, ключ `TI_BANK_KEY`, sha256 каждого файла и отпечаток всей выгрузки) → загрузка SERVING → commit (`source = bank:<отпечаток>`). `POST /v1/serving/sources/bank/datasets` (данные; та же выгрузка уже загружена — `UNCHANGED`, новой версии нет), `GET /v1/serving/sources/bank` (чтение), `ti sources bank init`. При старте: источник настроен и SERVING-версий нет → инициализация в фоне (хук `STARTUP` модуля маршрутов); пока идёт — `/readyz` 503 «история клиентов ещё не загружена», `history_init` в `/healthz` и `/v1/status`; сбой банка ядро не роняет, повтор — по запросу. `ti bootstrap --no-serving` — только контур обучения (история придёт из банка).
- Демо-банк (`apps/demo-bank`) берёт клиентов, счета, балансы, получателей и шаблоны сценариев из своей базы (`DEMO_BANK_DATA`, по умолчанию `apps/demo-bank/src/demo_bank/bankdata` — 53 клиента, копия `demo-clients-53`) и отдаёт её ядру этой выгрузкой (`DEMO_EXPORT_KEY`); в коде демо-банка клиентов нет.
- Переменные окружения: `TI_BANK_URL`, `TI_BANK_KEY`, `TI_BANK_TIMEOUT_S` (база банка), `TI_READ_KEY`, `TI_DATABASE_URL` (шаг 0 второй волны), `TI_DATA_DIR` (корень данных), `TI_IBAN_HASH_KEY` (ключ HMAC для IBAN; пустой — сервис не стартует), `TI_ALLOW_EMPTY_IBAN_KEY` (`1` — разрешить пустой ключ, только для разработки), `TI_DATA_KEY`, `TI_ADMIN_KEY`, `TI_ALLOW_NO_AUTH`, `TI_MAX_UPLOAD_MB` (предел файла загрузки, по умолчанию 200; больше → 413), `TI_RUN_AS` (пользователь entrypoint, по умолчанию `ti`), `TI_SINGLE_INSTANCE` (`1` — один процесс сервиса: sweep при старте сразу помечает FAILED активные запуски обучения и commit чужого владельца; по умолчанию выключено), `PORT`.

## Образцы (`tests/fixtures/`)

Строятся `uv run python tests/fixtures/build_fixtures.py`, результат закоммичен. `fixture_info.json` — ключ HMAC образцов (`ti-fixture-iban-key`, не секрет), идентификаторы и число строк.

| Путь | Что |
| --- | --- |
| `upload/*.parquet`, `upload/control_cases.json` | загрузка в upload-форме, 9 сущностей (24 клиента, 37 платежей, 71 проводка, …), персонажи Деспина, Андреас (RETAIL), студент-дроп; `ti bootstrap tests/fixtures/upload` проходит на нём целиком |
| `data/datasets/ds_0001/` | версия датасета: stored-форма, `labels.parquet` с созреванием, `control_cases.json` (схема 1.1, запросы с хешем IBAN), `manifest.json` — старый манифест без `purpose` (= TRAINING) |
| `data/datasets/ds_0002/` | те же данные с `purpose=SERVING` (история движка решений; копия ds_0001 без новых случайных чисел) |
| `data/features/ft_0001` / `ft_0002` / `ft_0003` / `ft_0004` | платежи без mule / счета / счета + `mule_score` / платежи с mule |
| `data/models/{mule,fraud,scam_type}-0001/` | настоящие CatBoost-пакеты (десятки строк, только чтобы загружались) |
| `data/config/decision/dc-0001.json` | конфигурация решений с тремя сегментами и сценариями вопросов |
| `data/decisions/2026-11-26.jsonl` | 6 записей журнала (COOLING_OFF, HOLD, существенность, свой счёт, …), запросы без открытого IBAN |
| `data/labels/labels_0001.parquet` | хранилище меток (поздняя жалоба FRAUD, MULE на студента) |
| `data/registry/registry.json`, `data/training_runs/tr_0001.json` | реестр и запуск обучения |

Открытые IBAN есть только в `upload/` (upload-форма); в `data/` их нет (`tests/datasets/test_commit.py::test_fixture_data_has_no_open_iban`). Значения признаков в таблицах образцов случайные; по ним проверяют форму и загрузку, а не качество. Решения контрольных случаев на моделях образцов не гарантированы. `model.cbm` при перестройке меняется побайтно (CatBoost пишет метаданные), остальные файлы детерминированы.

## Решения фазы 1 (отличия от таблиц data-spec.md)

1. **Upload и stored.** Источник присылает открытый IBAN (`accounts.iban`, `payees.iban`, `transactions.counterparty_iban`, `payments.creditor_iban`); при commit он заменяется на `*_hash` и производные `counterparty_country`/`counterparty_bank_code`, `creditor_country`/`creditor_bank_code`, `payees.bank_code`. В data-spec у Payee сразу `iban_hash`, но генератор и банк не знают ключа — поэтому хеширует сервис.
2. **payments** — плоский PaymentRequest: вместо объекта `session` ссылка `session_id`; добавлены `amount_eur` (обяз.), `outcome`, `transaction_id` (необяз.). **transactions** — добавлен `amount_eur` (обяз.: «суммы в EUR плюс исходные»).
3. **sessions** — добавлены `customer_id` (обяз.) и `device_id`; поля для ML (`screen_sharing_active`, `ip_country`, `vpn_or_proxy`, `session_duration_s`, `amount_pasted`) необязательны.
4. **devices** — ключ `device_id + customer_id` (DeviceLink: одно устройство у нескольких клиентов), добавлен `ip_hash`.
5. **decisions** — `reasons` хранится строкой JSON, `action_type`/`flow_id` вместо объекта `action`.
6. **AccountEvent** не входит в контракт загрузки (его нет в списке 9 файлов), поэтому `contact_change_days` в v1 всегда NaN.
7. ~~Андреас — SME~~ — отменено в фазе 3: Андреас RETAIL (самозанятый), как в data-spec.md и BUILD.md; см. «Решения фазы 3».
8. **Признак `amount_eur` назван `amount_eur_log`** (значение — `log1p`), `remittance_keywords` — категория `INVESTMENT / SAFE_ACCOUNT / COLLATERAL / TAX / NONE`, `inflow_remittance_keywords` (модель 3) — доля входящих с ключевыми словами (число). `income_band` — `IncomeBand.rank` (0–3); верхняя граница для `5000+` условно €10 000.
9. **Факты платежа** (`PaymentFacts`) отделены от признаков: в модель не идут, лежат в таблице платежей колонками `fact_*` и в `OnlineSnapshot.facts`.
10. **Метки в таблице признаков** — сырая действующая метка (`label`, `scam_type`), а не цель; цель строит training. Для счёта метка может быть выведенной (`label_derived`).
11. **Контрольные случаи** — файл `control_cases.json` рядом с сущностями загрузки (его пишет генератор; банк может прислать свой), копируется в версию датасета.

## Решения фазы 3 (сборка)

1. **Андреас — RETAIL, `SELF_EMPLOYED`.** Порог существенности 1 000 EUR. Контрольный случай `andreas_new_iban` в образце — 12 000 EUR (та же сумма, что у привычного платежа, отличается только IBAN), ожидание «не ниже CHALLENGE»; `andreas_usual_supplier` — «не выше ALLOW».
2. **Контракты (только добавленные поля, MINOR-версии):**
   - `ControlCaseResult.threshold` — порог risk_score сегмента на границе ожидания (модель пакета 1.1);
   - `Decision.degraded` — режим деградации в ответе `/v1/serving/decisions` (журнал решений 1.1); **удалён во второй волне** (журнал 1.5: решений без моделей нет, при чтении старых записей поле отбрасывается). `DecisionRecord.degraded` остался и значит «нет части данных о клиенте» (`OnlineSnapshot.missing` непуст); `OnlineSnapshot.degraded` удалён;
   - `ModelEntry.forced_approval` — блокирующие провалы, с которыми версию одобрили через force (реестр 1.1);
   - `TrainingRun.warnings`, `TrainingRun.timings_s` — понятные предупреждения и время шагов (запуск обучения 1.1).
3. **Сигнатуры:** `registry.approve(..., force=False, reason="")`, `registry.set_active_decision_config(...)`, `decision.check_control_case(case, record, config=None)`.
4. **Генератор и `ti demo bootstrap` удалены из CLI и слоя сборки;** `paths.generated_root` и `GenerationSummary` остаются в контрактах для будущего генератора.
5. **Мало данных.** Нет класса в части разбиения, пустой valid, нет классов модели 2 — обучение идёт, причины в `report.json.notes` и `TrainingRun.warnings`. Если во всех данных у модели один класс, обучить её нельзя: запуск `FAILED` с `TrainingDataError` и текстом причины.
6. **`.gitignore`:** правило `data/` заменено на `/data/` — прежнее скрывало `tests/fixtures/data/` (образцы не попадали в git).

## Решения фазы 4 (доработки после ревью)

1. **Контракты (только добавленные поля, MINOR-версии):**
   - `ControlCase.request` — `LoggedPaymentRequest` (открытый `creditor_iban` необязателен, есть `creditor_iban_hash`, `creditor_country`, `creditor_bank_code`); контрольные случаи 1.0 → 1.1, файлы 1.0 читаются. `redact_control_cases(cases, key)`;
   - протокол `OnlineStore`: `confirm_execution(payment_id, executed_at=None, request=None)`, `cancel_payment(payment_id)`; `paths.events_dir`.
2. **Журнал решений и контрольные случаи версии датасета без открытого IBAN.** Хеш — тем же ключом, что сущности версии; `datasets.current_dataset(..., iban_hash_key=…)` хеширует и контрольные случаи старых версий 1.0.
3. **Исход поручения** — `POST /v1/serving/payments/{payment_id}/outcome` (ключ данных), тело `{"outcome": "EXECUTED" | "CANCELLED" | "REJECTED", "occurred_at": …}`. Строка поручения с `outcome` (`CANCELLED` → `CANCELLED_BY_CUSTOMER`) пишется в `data/events/` и входит в историю движка (`serving_dataset_id`), поэтому офлайн-пересборка истории видит то же, что онлайн; в обучающий датасет исходы не входят.
4. **Оценки модели 3 пересчитываются при смене суток** (см. «Цепочка сборки»); `EngineStatus.mule_scores_as_of` — в `/healthz` с ключом.
5. **Утечки из будущего в признаках счёта и истории** (`dormant_then_active`, пара «поручение — проводка») исправлены, тесты — `tests/features/test_late_known_leaks.py`.

## Шаг 0 второй волны (`docs/BUILD-2.md`): основа

### Хранилища: `ti.contracts.storage` + `ti.storage`

- Протоколы (без реализации) в `ti.contracts`: `ServiceStateStore` (ключ → JSON), `RegistryStore`
  (`load`, `transaction` — RegistryState целиком, атомарно, вложенный вызов — та же транзакция),
  `DecisionConfigStore` (`next_version`, `add`, `get`, `versions`), `DecisionLogStore` (`append`, `get(decision_id)`,
  `by_payment(payment_id)`, `query(DecisionLogQuery, cursor, limit) → Page`), `TrainingRunStore` (+ `page(descending, cursor, limit)`),
  `WatchlistStore` (+ модель `WatchlistEntry`), `AuditStore` (+ `AuditEvent`; только добавление, хранилище
  проверяет `prev_hash` = `hash` последней записи, хеши считает модуль аудита). Ошибки: `NotFound`
  (подкласс FileNotFoundError → HTTP 404), `StorageConflict` (→ 409). Страница — `Page[T]` (`items`, `next_cursor`).
- `ti.storage` — модуль (импортирует только `ti.contracts`): `open_storage(data_root, database_url)` → `Storage`
  (поля `state`, `registry`, `decision_configs`, `decisions`, `training_runs`, `watchlist`, `audit`, `kind`).
  `files` — прежний формат файлов (`registry/registry.json`, `config/decision/*.json`, `decisions/<день>.jsonl`,
  `training_runs/*.json`) плюс новые `state/service_state.json`, `watchlist/entries.json`, `audit/audit.jsonl`.
  `postgres` — psycopg 3, пул, миграции `postgres.MIGRATIONS` при открытии (только дописывать в конец),
  без ORM. `copy_storage(src, dst)` — перенос (`ti storage migrate`), повторяемый.
- Выбор — слой сборки: `Settings.database_url` (`TI_DATABASE_URL`) → `pipeline.storage(s)` (один набор на процесс).
  Датасеты, таблицы признаков и пакеты моделей остаются файлами в `TI_DATA_DIR`.
- `registry`: каждая функция принимает `registry_path: Path | RegistryStore` (`registry.Registry`); слой сборки
  передаёт `storage(s).registry`. Конфигурации, журнал решений и запуски обучения пишет слой сборки через хранилища.
- Тесты: `tests/storage/test_contract.py` — один набор на обе реализации; Postgres — при `TI_TEST_DATABASE_URL`.

### Режим сервиса и `applied_action`

- Состояние: ключ `SERVICE_MODE_KEY` (`ServiceModeState`: mode, changed_at, changed_by, reason).
  Нет ключа → новая установка `SHADOW`; есть действующий выпуск — `LIVE` (прежнее поведение). `pipeline.current_service_mode`,
  `set_service_mode` (LIVE при `live_blockers` → `ModeConflict`, HTTP 409), `Service.mode` / `Service.set_mode`.
- Итоговый режим решения — SHADOW, если он в режиме сервиса, `DecisionConfig.mode` или `PaymentRequest.mode`
  (`DecisionEngine.service_mode`, подставляет Service). `Decision.applied_action` (журнал решений 1.3):
  SHADOW → ALLOW, LIVE → `decision`; записи 1.2 читаются, поле выводится из `mode` (`applied_action_for`, `with_mode`).
- Смена режима пока только в журнале процесса; запись в аудит — модуль `ti.audit` (шаг 1).

### Ключи

`TI_READ_KEY` < `TI_DATA_KEY` < `TI_ADMIN_KEY` (старший может всё, что младший). Зависимости в `ti.api.deps`:
`require_read`, `require_data`, `require_admin` и аннотации `ReadSvc`, `DataSvc`, `AdminSvc`. Чтение — GET, кроме
отдающих секреты и требующих администратора.

### Маршруты по областям: как добавить роутер (шаг 1)

1. Файл `src/ti/api/routes/<область>.py` с `router = APIRouter(tags=[...])` (и, если нужно,
   `EXCEPTION_HANDLERS = {МояОшибка: async_handler}` — app.py зарегистрирует их сам).
2. Одна строка — имя файла — в `ROUTE_MODULES` в `src/ti/api/routes/__init__.py`. `app.py` не править.
3. Зависимости — из `ti.api.deps`: `svc: ReadSvc | DataSvc | AdminSvc` (`Service`); хранилища —
   `svc.storage.<имя>` (например, `svc.storage.watchlist`, `svc.storage.audit`, `svc.storage.decisions`),
   настройки — `svc.settings`, движок — `svc.engine`; `ApiError(status, error, message)` для ответа с кодом,
   `check_id`, `actor`. Модуль (`ti.watchlist`, `ti.audit` …) получает хранилище аргументом из роутера или
   `pipeline`, сам `ti.storage` не открывает.
4. Новый пакет `ti.<модуль>` правило изоляции подхватит само (`tests/test_isolation.py` находит пакеты `src/ti/*`): правок не нужно.
5. Тесты — `tests/api/test_<область>.py` (фикстуры `tests/api/conftest.py`).


## Шаг 1 второй волны: чтение для дашборда и watchlist

- `ti.watchlist` (импортирует только `ti.contracts`): `WatchlistAdd` — тело `POST /v1/serving/watchlist`, ровно один из
  `account_id` | `iban` (хешируется при приёме, не хранится) | `iban_hash` | `payment_id` | `decision_id` (хеш IBAN
  получателя — из журнала решений), плюс `reference`, `source`, `reason`, `case_id`, `added_at`. `add(store, body, …)` —
  идемпотентно: `entry_id` выводится из (субъект, reference); действующая запись → прежняя (`created=False`), снятую можно
  внести снова (новый id). `reason` и `case_id` лежат в `WatchlistEntry.note` (`case_id_of`). `WatchlistIndex.match` —
  счёт BoC, хеш IBAN, «IBAN + reference» (reference ищется в `remittance_info`); `WatchlistCache` — индекс процесса
  (`Service.watchlist`, сброс после записи, TTL 15 с).
- Правило watchlist: `DecisionEngine` после снимка признаков ставит `facts.payee_on_watchlist` по записям хранилища
  (`pipeline.apply_watchlist`; метка MULE онлайн-хранилища действует как прежде). Давность получателя для записи
  хранилища неизвестна → `payee_established=False` (HOLD). Офлайн (подбор порогов, симуляция) записи хранилища не видит.
- Алерты по дропам строит живой движок при каждой оценке счетов (`pipeline.run_mule_alerts` → `mule/alerts.jsonl`),
  метки — история движка (SERVING) + хранилище меток. NOT_MULE по счёту подавляет алерты на `dismissed_suppress_days` (30) —
  «не выше MONITOR». В `GET /v1/serving/mule-alerts` статус OPEN с меткой после алерта → DISMISSED (NOT_MULE) / CONFIRMED (MULE).
- Маршруты (`routes/read.py`, `routes/watchlist.py`, ключ чтения): `GET /v1/serving/decisions` (фильтры `DecisionLogQuery`,
  новые сначала, `cursor`/`limit`, признаки — `include_features=true`), `GET /v1/serving/decisions/{id}`, `GET /v1/serving/mule-alerts`,
  `GET /v1/serving/accounts/{id}/graph` (отправители, получатели, общие устройства по истории движка решений — только SERVING; `limit` на список),
  `GET /v1/training/models/{version}/report`, `GET /v1/monitoring/timeseries` (`bucket=day|hour`; `stopped`, `saved_eur` — остановленные
  с меткой FRAUD/PROBABLE_FRAUD, `would_save_eur` — по `decision`, `friction_rate`), `GET /v1/serving/watchlist`.
  `POST /v1/serving/watchlist` — ключ данных (guard) или администратора, `DELETE /v1/serving/watchlist/{id}` — администратор.
- `Decision` (необязательные поля, журнал 1.3 читается): `questions` (`ClientQuestion`: текст и коды вариантов, без
  пометки «тревожный») и `expires_after_minutes` / `expires_at` — при CHALLENGE; `can_confirm_from` — при COOLING_OFF
  (момент решения + `action.cooling_off_hours`). После ответов, повысивших решение, поля пересчитываются от момента ответа.

## Шаг 1 второй волны: API настроек (`ti.settings`, `routes/settings.py`, `routes/decision_config.py`)

- Тексты настроек — `description` полей `DecisionConfig` и вложенных типов (`ti.contracts.artifacts`), формат
  `"<название> — <объяснение>\n[en] <title> — <text>"` (`settings.split_description`). Тест
  `tests/settings/test_settings.py` проверяет описание у каждого поля и что каталог покрывает все поля.
- `ti.settings` (импортирует только `ti.contracts`, ничего не хранит): `catalog(current, defaults, *, service_mode,
  retrain)` — разделы `SECTION_IDS`, у настройки `path` (`segments[retail_payment].budgets.challenge_or_above`),
  `pattern` (`segments[*]…`), `title`/`description` {ru, en}, `type`, `unit`, `allowed` (контракт + пределы
  `_meta.LIMITS`), `default`, `current`, `depends_on_models`/`model`, `editable`, `change` (метод, маршрут, ключ),
  `applies`; `help_text()`; `apply_changes(config, [Change(path, value)]) -> PatchResult` (`SettingsError.errors` —
  `{path, message, allowed, unit, value}`; согласованность: бюджет пауз ≤ бюджета вопросов, лестница порогов не мягчает
  вверх, сценарии вопросов существуют); `diff(before, after)`; `with_thresholds(config, fitted, segments)`.
- `PATCH /v1/settings/decision-config` (админ): тело `{comment, changes: [{path, value}], base_version?, actor?}`, `segments[*]`
  — все сегменты; бюджеты (включая `budgets.expected_unreported_fraud_share`; кроме пометки `expected_unreported_fraud_source`)
  → пороги этих сегментов из `decision.fit_thresholds` (как `ti thresholds fit`), ручные пороги
  помечаются `manual_thresholds`; `fit_report` новой версии — `decision.simulate`; запись — `pipeline.run_put_decision_config`.
  `dry_run=true` — `changes`, `simulation` (`decision.simulate_detailed` до/после, `delta`), ничего не пишет.
- Кто/зачем/ручная ли версия — в состоянии сервиса: `decision_config.history` (версия → метаданные),
  `decision_config.activations` (откаты). `GET /v1/settings/decision-config/versions`, `POST …/versions/{v}/activate`
  (`registry.set_active_decision_config`, модели версии должны совпасть с CHAMPION, иначе 409).
- `ti.api.config_guard` — контрольные случаи перед PUT / PATCH / activate: `check(settings, new_cfg, label=…)`
  прогоняет `pipeline.run_control_cases` на новой и на действующей конфигурации с CHAMPION (история SERVING,
  журнал не пишется); правило — регрессия: случай, который проходит сейчас и не проходит на новой, →
  `enforce` → 409 `control_cases_failed` (поле `control_cases`: случаи с решением, risk_score, порогом,
  сегментом, версией «до/после»); `force` + `reason` → detail `FORCED control_cases: …; reason` в событии
  реестра `set_config` и в аудите (`config` / `config_rollback`); нет CHAMPION или случаев — `status=skipped`.
  Ответы PUT/PATCH/activate (и их `dry_run`) несут `control_cases`.


## Ход работы с данными и моделями

- `TrainingRun.progress` (схема запуска 1.2): `step` (`TrainingStep` по порядку `run_training`: ACCOUNT_FEATURES → PAYMENT_FEATURES → MULE → MULE_SCORES → FRAUD → SCAM_TYPE → THRESHOLDS → CONTROL_CASES → REPORT), `step_number` из `steps_total`, `step_started_at`, `steps_done` (шаг, начало, конец, `duration_s`), `fit` (фаза, `iteration` из `iterations`), `eta_seconds` — только на шагах обучения CatBoost (`MODEL_TRAINING_STEPS`), по скорости итераций текущего обучения, до верхней границы итераций; иначе null. FAILED — `failed_step` и краткий `error`.
- Маршруты (ключ чтения): `GET /v1/training/runs` (новые сверху, `cursor`/`limit`), `GET /v1/{training|serving}/datasets/{upload_id}` (`DatasetUploadStatus`: UPLOADING / COMMITTING / COMMITTED / FAILED, файлы, ход проверки, итог), `GET /v1/status` (что идёт, режим, готовность и CHAMPION, последний запуск и датасет с `purpose`, `datasets` по контурам TRAINING / SERVING, `history` — пуста ли история движка, клиентов и счетов в ней). `POST /v1/{training|serving}/datasets/{upload_id}/commit` — 202 и фон; `?wait=true` — прежний синхронный ответ; идёт → 409 `commit_busy`. CLI (`ti datasets commit --purpose training|serving`, `ti bootstrap`) — синхронно, мимо состояния фиксации (итог виден по `report.json`).

## Известные ограничения (несколько экземпляров сервиса)

Один экземпляр — всё ниже не проявляется. На нескольких репликах над общим Postgres:

- **Память решений** (`DecisionMemory`) — своя у каждого процесса; повтор `payment_id` на другой реплике находит запись в журнале (идемпотентность есть), но ответы на вопросы, пришедшие на другую реплику за время между записью и чтением журнала, видят журнал, а не память.
- **Автозапуск обучения мониторингом** — блокировка проверки в процессе; две реплики в одном интервале могут обе проверить. Второй запуск отклоняется только если обучение уже идёт в этом же процессе; номер запуска занимается условной записью (`TrainingRunStore.create`), так что запуски не затирают друг друга, но два кандидата возможны.
- **Удаление субъекта и загрузка данных** — `_ERASE_LOCK` действует в процессе: commit или метки на другой реплике во время удаления не ждут. Удаление возобновляемо (идентификаторы в `audit.erase_pending`), повтор после такого commit дочищает новую версию.
- **Исходы поручений во время удаления** — пишутся в `data/events` без ожидания удаления; на другой реплике исход клиента, удаляемого в этот момент, может попасть в события после прохода владельца `datasets` (повтор удаления дочищает).
- **Сверка выпуска** — другой экземпляр видит promote/rollback не позже чем через 15 с (`Service.RELEASE_TTL_S`), режим сервиса — через 15 с (`MODE_TTL_S`), watchlist — через 15 с (TTL кэша).
- **Commit датасета** — исключительность (409) проверяется в процессе по состоянию фиксации; одновременный commit одной загрузки на двух репликах в одну и ту же долю секунды не исключён. Чужой COMMITTING считается прерванным после 120 с без пульса (на том же хосте — сразу, по pid).
- **`ti storage migrate`** переносит аудит только в пустой журнал Postgres: запускать до первого старта сервиса на Postgres.
