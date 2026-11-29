# datalab — данные отдельно от сервиса

Внешние датасеты, их перевод в контракт загрузки, адаптация под Кипр и тестовые наборы.
Свой проект uv, своё окружение, свои тесты. Файлы сервиса (`src/ti`, `tests`, `contracts`) отсюда не меняются.

## Правила изоляции

1. Из сервиса импортируется только `ti.contracts`. Проверяет `tests/test_isolation.py`.
2. Каждый шаг — отдельный пакет в `src/datalab/`. Пакеты друг друга не импортируют и общаются только файлами.
3. Выход любого шага, который идёт в сервис, — папка в upload-форме контракта (`<entity>.parquet`), её принимает `ti datasets commit`.
4. Всё скачанное и сгенерированное лежит в `datalab/data/` и в git не попадает.

| Пакет | Вход | Выход |
| --- | --- | --- |
| `amlworld` | CSV IBM AMLworld (`data/external/amlworld/`) | `data/upload/amlworld-<вариант>/` в upload-форме + `adapter_report.json` |
| `mule_baseline` | папка в upload-форме | `data/models/<имя>/` — `features.parquet`, `model.cbm`, `report.json`. Оценка сигнала, не пакет модели сервиса |

## Запуск

```
cd datalab
uv sync
uv run pytest
uv run python -m datalab.amlworld --trans data/external/amlworld/HI-Small_Trans.csv \
    --accounts data/external/amlworld/HI-Small_accounts.csv --out data/upload/amlworld-hi-small
```
