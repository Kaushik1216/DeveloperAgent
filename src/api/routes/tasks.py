"""Task catalog API endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from src.jobs.catalog import TaskCatalogService

from ..dependencies import get_catalog

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("")
def list_tasks(
    q: str | None = None,
    repo: str | None = None,
    catalog: TaskCatalogService = Depends(get_catalog),
) -> dict[str, object]:
    """List mapped tasks with optional search query and repository filter."""
    items = catalog.list_tasks(query=q, repo=repo)
    repos = sorted({item.repo for item in catalog.list_tasks()})
    return {
        "total": len(items),
        "repos": repos,
        "items": [item.to_dict() for item in items],
    }


@router.get("/{task_key}")
def get_task(
    task_key: str,
    catalog: TaskCatalogService = Depends(get_catalog),
) -> dict[str, object]:
    """Return detailed metadata for a single ``task_N`` or ``instance_id``."""
    item = catalog.get_task(task_key)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_key}' not found in catalog.")
    return item.to_dict()
