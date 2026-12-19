"""FastAPI application factory for AutoAMQ Studio."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from autoamq_studio.server.jobs import SearchJobManager
from autoamq_studio.server.routes import create_router

DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def _resolve_cors_origins() -> list[str]:
    raw = os.environ.get("AUTOAMQ_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)


def _default_recipes_dir() -> Path:
    repo_recipes = Path(__file__).resolve().parents[5] / "recipes"
    if repo_recipes.is_dir():
        return repo_recipes
    return Path.cwd() / "recipes"


def _default_static_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "web" / "dist"


def create_app(
    recipes_dir: Path | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the AutoAMQ Studio FastAPI application."""
    resolved_recipes = Path(recipes_dir) if recipes_dir is not None else _default_recipes_dir()
    resolved_static = Path(static_dir) if static_dir is not None else _default_static_dir()

    app = FastAPI(
        title="AutoAMQ Studio API",
        version="1.0.0",
        description="Interactive mixed-precision quantization visualization, search, and export server.",
    )

    cors_origins = _resolve_cors_origins()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials="*" not in cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    job_manager = SearchJobManager()
    app.state.job_manager = job_manager
    app.state.recipes_dir = resolved_recipes

    router = create_router(recipes_dir=resolved_recipes, job_manager=job_manager)
    app.include_router(router, prefix="/api")

    if resolved_static.is_dir():
        app.mount("/", StaticFiles(directory=str(resolved_static), html=True), name="studio-web")

    return app
