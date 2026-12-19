"""FastAPI application factory for AutoAMQ Studio Live Server with lifespan cleanup."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from autoamq.studio.server.jobs import SearchJobManager
from autoamq.studio.server.routes import create_router

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

_MISSING_UI_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>AutoAMQ Studio API</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 680px; margin: 48px auto; line-height: 1.6;">
  <h1>AutoAMQ Studio API Server</h1>
  <p>The Python REST/WebSocket API is running at <code>/api/*</code> (OpenAPI docs at <a href="/docs">/docs</a>).</p>
  <p>Static Web UI assets (<code>web/dist</code>) are not bundled in this build. Use the API directly or build the optional frontend bundle.</p>
</body>
</html>
"""


def _resolve_cors_origins() -> list[str]:
    raw = os.environ.get("AUTOAMQ_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def _default_static_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "web" / "dist"


def create_app(static_dir: Path | None = None) -> FastAPI:
    """Create and configure the AutoAMQ Studio FastAPI application."""
    resolved_static = Path(static_dir) if static_dir is not None else _default_static_dir()
    job_manager = SearchJobManager()

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await job_manager.shutdown()

    app = FastAPI(
        title="AutoAMQ Studio API",
        version="2.0.0",
        description="Interactive Live GPU mixed-precision quantization visualization, search, and export server.",
        lifespan=_lifespan,
    )

    cors_origins = _resolve_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials="*" not in cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.job_manager = job_manager
    app.include_router(create_router(job_manager=job_manager), prefix="/api")

    if resolved_static.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_static), html=True), name="studio-web")
    else:
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def _missing_ui_fallback() -> HTMLResponse:
            return HTMLResponse(content=_MISSING_UI_HTML, status_code=200)

    return app
