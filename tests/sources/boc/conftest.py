"""Маркер живой песочницы BoC (регистрируется здесь, корневой pyproject не меняется)."""

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "boc_live: вызывает настоящую песочницу BoC; пропуск без BOC_* в окружении"
    )
