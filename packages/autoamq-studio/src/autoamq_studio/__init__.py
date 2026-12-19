"""AutoAMQ Studio — Interactive FastAPI/WebSocket server and React Web UI."""

from __future__ import annotations

from autoamq_studio.server.app import create_app

__version__ = "1.0.0"

__all__ = ["__version__", "create_app"]
