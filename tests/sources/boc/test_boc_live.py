"""Настоящая песочница BoC: только чтение (токен, счета, выписка → таблицы загрузки).

Запуск: ``uv run pytest -m boc_live tests/sources/boc``. Нужны в окружении
``BOC_CLIENT_ID``, ``BOC_CLIENT_SECRET`` и ``BOC_SUBSCRIPTION_ID`` (активная подписка);
без них тест пропускается.
"""

from __future__ import annotations

import os

import pytest

from ti.sources import boc

REQUIRED = ("BOC_CLIENT_ID", "BOC_CLIENT_SECRET", "BOC_SUBSCRIPTION_ID")


@pytest.mark.boc_live
@pytest.mark.skipif(
    not all(os.environ.get(n) for n in REQUIRED),
    reason="нет BOC_CLIENT_ID / BOC_CLIENT_SECRET / BOC_SUBSCRIPTION_ID в окружении",
)
def test_live_sandbox_read_only() -> None:
    client = boc.BocClient.from_env()
    sub = os.environ["BOC_SUBSCRIPTION_ID"]
    tables = boc.fetch_upload(client, sub, max_count=50)
    assert tables.accounts.num_rows > 0
    assert tables.accounts.column("account_id").null_count == 0
