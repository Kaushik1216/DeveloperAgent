"""FastAPI dependency providers resolved from ``app.state``."""

from __future__ import annotations

from fastapi import Request

from src.jobs.catalog import TaskCatalogService
from src.jobs.executor import JobManager

from .llm_service import RemoteLLMService


def get_catalog(request: Request) -> TaskCatalogService:
    """Return the shared ``TaskCatalogService`` attached to FastAPI app state."""
    return request.app.state.catalog


def get_job_manager(request: Request) -> JobManager:
    """Return the shared ``JobManager`` attached to FastAPI app state."""
    return request.app.state.job_manager


def get_llm_service(request: Request) -> RemoteLLMService:
    """Return the shared ``RemoteLLMService`` attached to FastAPI app state."""
    return request.app.state.llm_service
