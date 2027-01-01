"""Filesystem persistence store for job folders, task folders, and per-step JSONs."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from .models import JobManifest, TaskRunRecord

_SAFE_SEGMENT_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_WINDOWS_RETRYABLE_WINERRORS = {5, 32}


def atomic_write_text(
    target: Path,
    content: str,
    *,
    newline: str | None = None,
    max_attempts: int = 10,
) -> None:
    """Atomically write ``content`` to ``target`` with retries for Windows/OneDrive locks.

    Uses a unique temp filename per write so concurrent writers never collide on ``*.tmp``,
    and retries ``os.replace`` on transient ``WinError 5``/``32`` locking conflicts.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".{target.name}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        with tmp.open("w", encoding="utf-8", newline=newline) as fh:
            fh.write(content)
        delay = 0.02
        for attempt in range(max_attempts):
            try:
                os.replace(tmp, target)
                return
            except PermissionError:
                if attempt == max_attempts - 1:
                    break
                time.sleep(delay)
                delay = min(delay * 2, 0.25)
            except OSError as exc:
                if getattr(exc, "winerror", None) not in _WINDOWS_RETRYABLE_WINERRORS or attempt == max_attempts - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.25)
        # Last-resort direct write avoids killing a live worker on persistent OneDrive locks.
        with target.open("w", encoding="utf-8", newline=newline) as fh:
            fh.write(content)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def sanitize_segment(raw: str) -> str:
    """Convert arbitrary task/job names into safe single-segment directory names.

    Exists to prevent path traversal or invalid Windows filename characters in ``jobs/``.
    """
    cleaned = _SAFE_SEGMENT_RE.sub("_", raw.strip()).strip("._")
    return cleaned or "item"


class JobDiskStore:
    """Manages on-disk ``jobs/<job_id>/<task_folder>/step_XXXX.json`` persistence.

    Exists as the single source of truth for reading and writing job/task/step artifacts.
    """

    def __init__(self, jobs_root: str | Path = "jobs") -> None:
        """Initialize the root ``jobs/`` directory on disk."""
        self.jobs_root = Path(jobs_root).resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)

    def _safe_child(self, base: Path, segment: str) -> Path:
        """Resolve ``segment`` strictly inside ``base`` and reject path traversal."""
        if not segment or "/" in segment or "\\" in segment or segment in {".", ".."}:
            raise ValueError(f"Invalid path segment: {segment!r}")
        resolved = (base / segment).resolve()
        try:
            resolved.relative_to(base.resolve())
        except ValueError as exc:
            raise ValueError(f"Segment '{segment}' escapes '{base}'.") from exc
        return resolved

    def job_dir(self, job_id: str) -> Path:
        """Return path to ``jobs/<job_id>/`` after path-confinement validation."""
        return self._safe_child(self.jobs_root, job_id)

    def task_dir(self, job_id: str, task_folder: str) -> Path:
        """Return path to ``jobs/<job_id>/<task_folder>/`` after confinement validation."""
        return self._safe_child(self.job_dir(job_id), task_folder)

    def create_job_layout(self, manifest: JobManifest) -> Path:
        """Create ``jobs/<job_id>/`` and each ``<task_folder>/`` with initial JSON manifests.

        Exists so disk directories and JSON manifests exist immediately upon job creation.
        """
        jdir = self.job_dir(manifest.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        for task in manifest.tasks:
            tdir = self.task_dir(manifest.job_id, task.task_folder)
            tdir.mkdir(parents=True, exist_ok=True)
            self.save_task(manifest.job_id, task)
        self.save_job(manifest)
        return jdir

    def save_job(self, manifest: JobManifest) -> None:
        """Atomically persist ``jobs/<job_id>/job.json``."""
        jdir = self.job_dir(manifest.job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        self._atomic_write_json(jdir / "job.json", manifest.to_dict())

    def save_task(self, job_id: str, task: TaskRunRecord) -> None:
        """Atomically persist ``jobs/<job_id>/<task_folder>/task.json``."""
        tdir = self.task_dir(job_id, task.task_folder)
        tdir.mkdir(parents=True, exist_ok=True)
        self._atomic_write_json(tdir / "task.json", task.to_dict())

    def save_patch(self, job_id: str, task_folder: str, patch_text: str) -> Path:
        """Atomically persist ``jobs/<job_id>/<task_folder>/patch.diff``."""
        tdir = self.task_dir(job_id, task_folder)
        tdir.mkdir(parents=True, exist_ok=True)
        normalized = patch_text.replace("\r\n", "\n")
        if normalized and not normalized.endswith("\n"):
            normalized += "\n"
        target = tdir / "patch.diff"
        atomic_write_text(target, normalized, newline="\n")
        return target

    def clear_task_artifacts(self, job_id: str, task_folder: str) -> None:
        """Remove stale trace/diff/test artifacts inside ``task_folder`` before a resumed run."""
        tdir = self.task_dir(job_id, task_folder)
        if not tdir.is_dir():
            return
        for pattern in ("step_*.json", "raw_trajectory.jsonl", "patch.diff", "baseline_tests.json", "post_tests.json"):
            for fp in tdir.glob(pattern):
                try:
                    fp.unlink()
                except OSError:
                    pass

    def load_job(self, job_id: str) -> JobManifest | None:
        """Load ``JobManifest`` from disk, returning ``None`` if absent."""
        jfile = self.job_dir(job_id) / "job.json"
        if not jfile.is_file():
            return None
        return JobManifest.from_dict(json.loads(jfile.read_text(encoding="utf-8")))

    def delete_job(self, job_id: str) -> bool:
        """Delete ``jobs/<job_id>/`` and all nested task/step files from disk."""
        jdir = self.job_dir(job_id)
        if not jdir.exists():
            return False
        shutil.rmtree(jdir)
        return True

    def list_jobs(self) -> list[JobManifest]:
        """List all persisted jobs sorted newest-first by ``created_at``."""
        manifests: list[JobManifest] = []
        for entry in self.jobs_root.iterdir():
            if not entry.is_dir():
                continue
            jfile = entry / "job.json"
            if not jfile.is_file():
                continue
            try:
                manifests.append(JobManifest.from_dict(json.loads(jfile.read_text(encoding="utf-8"))))
            except (OSError, ValueError, KeyError):
                # Skip corrupt/partial external folders without breaking the jobs view.
                continue
        manifests.sort(key=lambda m: m.created_at, reverse=True)
        return manifests

    def list_steps(self, job_id: str, task_folder: str) -> list[dict[str, Any]]:
        """Read all ``step_*.json`` files inside ``jobs/<job_id>/<task_folder>/`` in order.

        Exists so both running and historical jobs show step traces directly from disk.
        """
        tdir = self.task_dir(job_id, task_folder)
        if not tdir.is_dir():
            return []
        step_files = sorted(tdir.glob("step_*.json"))
        steps: list[dict[str, Any]] = []
        for sf in step_files:
            try:
                steps.append(json.loads(sf.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
        return steps

    def load_step(self, job_id: str, task_folder: str, step_index: int) -> dict[str, Any] | None:
        """Load one specific ``step_XXXX.json`` file from disk, or ``None`` if missing."""
        tdir = self.task_dir(job_id, task_folder)
        step_file = tdir / f"step_{step_index:04d}.json"
        if not step_file.is_file():
            return None
        return json.loads(step_file.read_text(encoding="utf-8"))

    @staticmethod
    def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
        """Write JSON to a unique temp file and atomically replace ``target``."""
        atomic_write_text(target, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
