"""FastAPI + WebSocket backend for AutoAMQ Studio Live GPU mode."""

from __future__ import annotations

from autoamq_studio.server.app import create_app
from autoamq_studio.server.jobs import SearchJobManager

__all__ = ["SearchJobManager", "create_app"]
