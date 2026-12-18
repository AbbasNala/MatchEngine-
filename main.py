"""Root ASGI entrypoint so `uvicorn main:app --reload` works directly."""

from app.main import app

__all__ = ["app"]
