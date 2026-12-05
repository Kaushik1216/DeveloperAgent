"""Observability sink protocols, atomic disk JSON step writer, and live pub/sub bus."""

from __future__ import annotations

import json
import os
import queue
import threading
from pathlib import Path
from typing import Any, Protocol

from .models import StepTraceEvent


class StepTraceSink(Protocol):
    """Dependency-inverted interface for consuming per-step observability traces.

    Exists so ReactAgent emits deep traces without depending on disk storage or FastAPI.
    """

    def emit_step(self, event: StepTraceEvent) -> None:
        """Persist or publish one completed step trace event."""


class DiskStepTraceSink:
    """Writes each step trace atomically to ``step_XXXX.json`` inside a task directory.

    Exists to guarantee crash-safe, inspectable JSON files on disk for every step taken.
    """

    def __init__(self, task_dir: str | Path) -> None:
        """Create ``task_dir`` if missing and bind atomic JSON step persistence to it."""
        self.task_dir = Path(task_dir).resolve()
        self.task_dir.mkdir(parents=True, exist_ok=True)

    def step_path(self, step_index: int) -> Path:
        """Return canonical zero-padded JSON filename for ``step_index``."""
        return self.task_dir / f"step_{step_index:04d}.json"

    def emit_step(self, event: StepTraceEvent) -> None:
        """Atomically write ``event`` as formatted JSON into ``step_XXXX.json``."""
        target = self.step_path(event.step_index)
        tmp_path = target.with_suffix(".json.tmp")
        payload = json.dumps(event.to_dict(), indent=2, ensure_ascii=False)
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        # Atomic rename prevents FastAPI readers from observing half-written JSON files.
        os.replace(tmp_path, target)


class LiveEventBus:
    """Thread-safe pub/sub event bus fanning live job/step updates to SSE subscribers.

    Exists so FastAPI SSE streams receive step events immediately as worker threads emit them.
    """

    def __init__(self) -> None:
        """Initialize subscriber registry protected by a re-entrant lock."""
        self._lock = threading.Lock()
        self._subscribers: dict[str, list[queue.Queue[dict[str, Any]]]] = {}

    def subscribe(self, job_id: str) -> queue.Queue[dict[str, Any]]:
        """Register a bounded subscriber queue for ``job_id`` live events."""
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, q: queue.Queue[dict[str, Any]]) -> None:
        """Remove subscriber queue cleanly when an SSE client disconnects."""
        with self._lock:
            subs = self._subscribers.get(job_id)
            # Clean up empty job subscriber lists to prevent unbounded memory growth.
            if not subs:
                return
            if q in subs:
                subs.remove(q)
            if not subs:
                self._subscribers.pop(job_id, None)

    def publish(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        """Broadcast an event dict to all active subscribers for ``job_id`` without blocking."""
        message = {"event": event_type, "data": payload}
        with self._lock:
            targets = list(self._subscribers.get(job_id, ()))
        for q in targets:
            try:
                q.put_nowait(message)
            except queue.Full:
                # Drop oldest buffered event for slow consumers rather than stalling agent execution.
                try:
                    q.get_nowait()
                    q.put_nowait(message)
                except queue.Empty:
                    pass


class EventBusStepSink:
    """Adapts ``LiveEventBus`` to the ``StepTraceSink`` protocol for a specific job."""

    def __init__(self, bus: LiveEventBus, job_id: str) -> None:
        """Bind sink to ``bus`` and ``job_id``."""
        self._bus = bus
        self._job_id = job_id

    def emit_step(self, event: StepTraceEvent) -> None:
        """Publish a compact step notification (plus full step payload) onto the live bus."""
        self._bus.publish(self._job_id, "step", event.to_dict())


class CompositeTraceSink:
    """Fans out every ``StepTraceEvent`` across multiple downstream ``StepTraceSink``s.

    Exists so a single agent run writes step JSONs to disk and streams live updates simultaneously.
    """

    def __init__(self, sinks: list[StepTraceSink]) -> None:
        """Store ordered list of downstream sinks."""
        self._sinks = list(sinks)

    def emit_step(self, event: StepTraceEvent) -> None:
        """Forward ``event`` to every registered sink in order."""
        for sink in self._sinks:
            sink.emit_step(event)
