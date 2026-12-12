"""Task catalog API endpoints."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query

from src.jobs.catalog import TaskCatalogService

from ..dependencies import get_catalog
from ..schemas import WorkspaceValidationResponse

router = APIRouter(prefix="/api/tasks", tags=["tasks"])


@router.get("")
def list_tasks(
    q: str | None = None,
    repo: str | None = None,
    catalog: TaskCatalogService = Depends(get_catalog),
) -> dict[str, object]:
    """List mapped tasks with optional search query and repository filter."""
    items = catalog.list_tasks(query=q, repo=repo)
    repos = catalog.list_repos()
    return {
        "total": len(items),
        "repos": repos,
        "items": [item.to_dict() for item in items],
    }


@router.get("/validate-workspace", response_model=WorkspaceValidationResponse)
def validate_workspace(path: str = Query(..., min_length=1)) -> WorkspaceValidationResponse:
    """Validate whether a local workspace path exists, is a directory, and has git metadata."""
    raw = path.strip()
    if not raw:
        return WorkspaceValidationResponse(
            exists=False,
            is_dir=False,
            is_git_repo=False,
            message="Workspace path is empty.",
        )
    candidate = Path(raw).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        return WorkspaceValidationResponse(
            exists=False,
            is_dir=False,
            is_git_repo=False,
            message=f"Invalid path: {exc}",
        )
    if not resolved.exists():
        return WorkspaceValidationResponse(
            exists=False,
            is_dir=False,
            is_git_repo=False,
            resolved_path=str(resolved),
            message="Path does not exist on disk.",
        )
    if not resolved.is_dir():
        return WorkspaceValidationResponse(
            exists=True,
            is_dir=False,
            is_git_repo=False,
            resolved_path=str(resolved),
            message="Path exists, but is a file rather than a directory.",
        )

    is_git = (resolved / ".git").exists()
    branch = ""
    if is_git:
        try:
            proc = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(resolved),
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if proc.returncode == 0:
                branch = proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            branch = ""
    msg = (
        f"Valid directory · git repo{f' ({branch})' if branch else ''}"
        if is_git
        else "Valid directory (not a git repository)"
    )
    return WorkspaceValidationResponse(
        exists=True,
        is_dir=True,
        is_git_repo=is_git,
        git_branch=branch,
        resolved_path=str(resolved),
        message=msg,
    )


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
