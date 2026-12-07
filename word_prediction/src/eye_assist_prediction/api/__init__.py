"""Thin FastAPI REST adapter around the independent `WordPredictor` engine."""

from .app import app, create_app

__all__ = ["app", "create_app"]
