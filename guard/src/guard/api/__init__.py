"""guard.api — the assembly layer. ``uvicorn guard.api:app`` or ``guard serve``."""

from guard.api.app import GuardService, Runtime, create_app
from guard.api.settings import GuardSettings

app = create_app()

__all__ = ["GuardService", "GuardSettings", "Runtime", "app", "create_app"]
