"""Entrypoint for ``python -m src.api`` launching Uvicorn."""

from __future__ import annotations

import argparse

import uvicorn

from .app import create_app


def main(argv: list[str] | None = None) -> int:
    """Parse host/port flags and start the FastAPI ASGI server."""
    parser = argparse.ArgumentParser(prog="python -m src.api", description="Run Developer Agent API server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (defaults to 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (defaults to 8080).")
    args = parser.parse_args(argv)
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
