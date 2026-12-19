"""CLI entry point for running the AutoAMQ Studio server."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from autoamq_studio.server.app import create_app


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for `autoamq-studio`."""
    parser = argparse.ArgumentParser(description="Run the AutoAMQ Studio FastAPI + WebSocket server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8420, help="Bind port (default: 8420)")
    parser.add_argument("--recipes-dir", type=Path, default=None, help="Directory of *.amq.json recipes")
    parser.add_argument("--static-dir", type=Path, default=None, help="Built web/dist directory to serve")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Start Uvicorn serving the AutoAMQ Studio FastAPI app."""
    args = parse_args(argv)
    app = create_app(recipes_dir=args.recipes_dir, static_dir=args.static_dir)
    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
