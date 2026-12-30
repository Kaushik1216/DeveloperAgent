"""FastAPI application factory, lifespan management, and static frontend mounting."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.jobs.catalog import TaskCatalogService
from src.jobs.executor import JobManager
from src.jobs.remote_service import RemoteJobService

from .llm_service import RemoteLLMService
from .routes import jobs as jobs_routes
from .routes import llm as llm_routes
from .routes import tasks as tasks_routes


def create_app(
    *,
    job_manager: JobManager | None = None,
    remote_job_service: RemoteJobService | None = None,
    catalog: TaskCatalogService | None = None,
    llm_service: RemoteLLMService | None = None,
    frontend_dist_dir: str | Path = "frontend/dist",
) -> FastAPI:
    """Construct the FastAPI backend with injected services and clean lifespan cleanup.

    Exists to enable both production serving and isolated FastAPI TestClient testing.
    """
    resolved_catalog = catalog if catalog is not None else TaskCatalogService()
    resolved_manager = job_manager if job_manager is not None else JobManager(catalog=resolved_catalog)
    resolved_remote = (
        remote_job_service
        if remote_job_service is not None
        else RemoteJobService(
            store=resolved_manager.store,
            catalog=resolved_catalog,
            event_bus=resolved_manager.event_bus,
        )
    )
    resolved_llm = llm_service if llm_service is not None else RemoteLLMService()

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Release worker threads and managed SSH tunnels cleanly on server shutdown."""
        app.state.catalog = resolved_catalog
        app.state.job_manager = resolved_manager
        app.state.remote_job_service = resolved_remote
        app.state.llm_service = resolved_llm
        try:
            yield
        finally:
            resolved_remote.shutdown()
            resolved_manager.shutdown()
            resolved_llm.shutdown()

    app = FastAPI(
        title="Developer Agent Portal API",
        version="1.0.0",
        lifespan=_lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        """Lightweight liveness check for frontend connection probing."""
        return {"status": "ok"}

    app.include_router(tasks_routes.router)
    app.include_router(jobs_routes.router)
    app.include_router(llm_routes.router)

    dist_path = Path(frontend_dist_dir)
    # Serve production React bundle at '/' when built, keeping API routes above it.
    if dist_path.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="frontend")

    return app
