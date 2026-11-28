"""guard.api — слой сборки. ``uvicorn guard.api:app`` или ``guard serve``."""

from guard.api.app import GuardService, Runtime, create_app
from guard.api.settings import GuardSettings

app = create_app()

__all__ = ["GuardService", "GuardSettings", "Runtime", "app", "create_app"]
