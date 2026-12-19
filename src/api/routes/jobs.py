"""Job lifecycle, disk step inspection, and live SSE observability endpoints."""

from __future__ import annotations

import asyncio
import json
import queue
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse

from src.jobs.executor import JobManager
from src.jobs.models import JobStatus, JobTaskInput

from ..dependencies import get_job_manager
from ..schemas import CreateJobRequest, RerunJobRequest

router = APIRouter(prefix="/api/jobs", tags=["jobs"])


@router.post("", status_code=201)
def create_job(
    body: CreateJobRequest,
    manager: JobManager = Depends(get_job_manager),
) -> dict[str, object]:
    """Create a disk-backed job folder with task subfolders and start agent execution."""
    task_inputs = [
        JobTaskInput(
            task_key=t.task_key,
            instance_id=t.instance_id,
            repo=t.repo,
            problem_statement=t.problem_statement,
            workspace_path=t.workspace_path,
        )
        for t in body.tasks
    ]
    manifest = manager.create_and_start_job(
        name=body.name or f"Job ({len(task_inputs)} task{'s' if len(task_inputs) != 1 else ''})",
        task_inputs=task_inputs,
        max_steps=body.max_steps,
        mode=body.mode,
        max_tool_calls_per_step=body.max_tool_calls_per_step,
        parallel_read_tools=body.parallel_read_tools,
        max_context_tokens=body.max_context_tokens,
        max_output_tokens=body.max_output_tokens,
        temperature=body.temperature,
        enable_thinking=body.enable_thinking,
        shell_timeout_s=body.shell_timeout_s,
        extra_system_instructions=body.extra_system_instructions,
        use_tunnel=body.use_tunnel,
        verify_tests=body.verify_tests,
    )
    return manifest.to_dict()


@router.get("")
def list_jobs(manager: JobManager = Depends(get_job_manager)) -> dict[str, object]:
    """List all jobs persisted under ``jobs/`` newest-first."""
    jobs = manager.store.list_jobs()
    return {
        "jobs_root": str(manager.store.jobs_root),
        "total": len(jobs),
        "items": [j.to_dict() for j in jobs],
    }


@router.get("/{job_id}")
def get_job(job_id: str, manager: JobManager = Depends(get_job_manager)) -> dict[str, object]:
    """Return full job manifest and task run summaries from disk."""
    try:
        manifest = manager.store.load_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return manifest.to_dict()


@router.post("/{job_id}/stop")
def stop_job(job_id: str, manager: JobManager = Depends(get_job_manager)) -> dict[str, object]:
    """Stop an active job (or mark a stale RUNNING/QUEUED job as CANCELLED)."""
    try:
        manifest = manager.cancel_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return manifest.to_dict()


@router.post("/{job_id}/rerun", status_code=201)
def rerun_job(
    job_id: str,
    body: RerunJobRequest | None = None,
    manager: JobManager = Depends(get_job_manager),
) -> dict[str, object]:
    """Clone and rerun all tasks or only failed tasks from an existing job."""
    failed_only = body.failed_only if body is not None else False
    try:
        manifest = manager.rerun_job(job_id, failed_only=failed_only)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return manifest.to_dict()


@router.get("/{job_id}/tasks/{task_folder}/patch")
def download_task_patch(
    job_id: str,
    task_folder: str,
    manager: JobManager = Depends(get_job_manager),
) -> PlainTextResponse:
    """Download the generated ``patch.diff`` for one task folder."""
    try:
        tdir = manager.store.task_dir(job_id, task_folder)
        manifest = manager.store.load_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    patch_file = tdir / "patch.diff"
    content = ""
    if patch_file.is_file():
        content = patch_file.read_text(encoding="utf-8", errors="replace")
    else:
        matched = next((t for t in manifest.tasks if t.task_folder == task_folder), None)
        if matched is None:
            raise HTTPException(status_code=404, detail=f"Task folder '{task_folder}' not found.")
        content = matched.generated_patch
    headers = {"Content-Disposition": f'attachment; filename="{task_folder}.patch.diff"'}
    return PlainTextResponse(content=content, headers=headers)


@router.delete("/{job_id}")
def delete_job(job_id: str, manager: JobManager = Depends(get_job_manager)) -> dict[str, object]:
    """Delete a completed/failed job folder and all its trace data from disk."""
    try:
        manifest = manager.store.load_job(job_id)
        jdir = manager.store.job_dir(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None and not jdir.exists():
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if manifest is not None and manifest.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
        raise HTTPException(status_code=409, detail=f"Cannot delete active job '{job_id}' while {manifest.status.value}.")
    deleted = manager.store.delete_job(job_id)
    return {"ok": deleted, "job_id": job_id}


@router.get("/{job_id}/tasks/{task_folder}/steps")
def list_task_steps(
    job_id: str,
    task_folder: str,
    manager: JobManager = Depends(get_job_manager),
) -> dict[str, object]:
    """Read all persisted ``step_*.json`` observability files for one task folder."""
    try:
        steps = manager.store.list_steps(job_id, task_folder)
        tdir = manager.store.task_dir(job_id, task_folder)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "job_id": job_id,
        "task_folder": task_folder,
        "task_dir": str(tdir),
        "total": len(steps),
        "items": steps,
    }


@router.get("/{job_id}/tasks/{task_folder}/steps/{step_index}")
def get_task_step(
    job_id: str,
    task_folder: str,
    step_index: int,
    manager: JobManager = Depends(get_job_manager),
) -> dict[str, object]:
    """Return the exact ``step_XXXX.json`` payload from disk for a single step."""
    try:
        step = manager.store.load_step(job_id, task_folder, step_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if step is None:
        raise HTTPException(
            status_code=404,
            detail=f"Step {step_index} not found in '{job_id}/{task_folder}'.",
        )
    return step


@router.get("/{job_id}/stream")
async def stream_job_events(
    job_id: str,
    manager: JobManager = Depends(get_job_manager),
) -> StreamingResponse:
    """Stream live SSE step, task_status, and job_status events for a running job."""
    try:
        manifest = manager.store.load_job(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")

    sub_q = manager.event_bus.subscribe(job_id)

    async def _event_generator() -> AsyncIterator[str]:
        try:
            # Emit initial snapshot immediately so newly attached UIs sync state.
            yield f"event: job_status\ndata: {json.dumps(manifest.to_dict())}\n\n"
            while True:
                try:
                    msg = await asyncio.to_thread(sub_q.get, True, 1.0)
                    yield f"event: {msg['event']}\ndata: {json.dumps(msg['data'])}\n\n"
                except queue.Empty:
                    yield "event: ping\ndata: {}\n\n"
        finally:
            manager.event_bus.unsubscribe(job_id, sub_q)

    return StreamingResponse(_event_generator(), media_type="text/event-stream")
