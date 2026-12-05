"""Append-only raw trajectory store preserving 100% of tool outputs."""

from __future__ import annotations

import json
from pathlib import Path

from .models import TurnRecord


class TrajectoryStore:
    """Append-only store for raw agent turns, optionally mirrored to a JSONL file.

    Prompt-view eviction and compaction never modify records stored here,
    guaranteeing full post-hoc inspection and evaluation replay.
    """

    def __init__(self, jsonl_path: str | Path | None = None) -> None:
        """Initialize the in-memory turn list and optional JSONL disk log."""
        self._records: list[TurnRecord] = []
        self._jsonl_path: Path | None = Path(jsonl_path) if jsonl_path is not None else None
        # Create parent directories upfront so per-step appends never fail later.
        if self._jsonl_path is not None:
            self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def jsonl_path(self) -> Path | None:
        """Return the configured append-only JSONL path, if any."""
        return self._jsonl_path

    def append(self, record: TurnRecord) -> None:
        """Append ``record`` to memory and flush one JSONL line to disk if configured.

        Exists so full raw tool outputs survive even when prompt views evict old turns.
        """
        self._records.append(record)
        # Flush immediately per step so crashes or timeouts still preserve partial traces.
        if self._jsonl_path is not None:
            line = json.dumps(record.to_dict(), ensure_ascii=False)
            with self._jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    def all_records(self) -> tuple[TurnRecord, ...]:
        """Return an immutable snapshot tuple of all raw turn records."""
        return tuple(self._records)

    def __len__(self) -> int:
        """Return total number of recorded raw turns."""
        return len(self._records)
