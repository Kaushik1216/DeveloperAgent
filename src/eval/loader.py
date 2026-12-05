"""Dataset loader for ``eval-data/dataset/tasks.jsonl`` manifests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .models import EvalTask


def build_task_id_mapping(instance_ids: Sequence[str], *, prefix: str = "task_") -> dict[str, str]:
    """Map ordered ``instance_id`` values to sequential standard IDs (``task_1``, ``task_2``, ...).

    Exists to provide stable human-friendly indices alongside repository instance IDs.
    """
    mapping: dict[str, str] = {}
    seen: set[str] = set()
    for idx, raw_id in enumerate(instance_ids, start=1):
        instance_id = raw_id.strip()
        # Reject blank or duplicate IDs so every task_N key maps unambiguously.
        if not instance_id:
            raise ValueError(f"Empty instance_id at position {idx}.")
        if instance_id in seen:
            raise ValueError(f"Duplicate instance_id '{instance_id}' encountered at position {idx}.")
        seen.add(instance_id)
        mapping[f"{prefix}{idx}"] = instance_id
    return mapping


def save_task_id_mapping(
    instance_ids: Sequence[str],
    output_path: str | Path,
    *,
    prefix: str = "task_",
) -> Path:
    """Build and write a ``task_N -> instance_id`` JSON mapping file."""
    mapping = build_task_id_mapping(instance_ids, prefix=prefix)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(mapping, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_tasks(
    jsonl_path: str | Path,
    *,
    repo_filter: str | None = None,
    instance_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[EvalTask]:
    """Load and optionally filter benchmark tasks from a JSONL manifest.

    Exists to stream tasks.jsonl cleanly and support repo/ID/limit slices during eval.
    """
    path = Path(jsonl_path)
    # Fail fast with a clear file error before iterating when manifest is missing.
    if not path.is_file():
        raise FileNotFoundError(f"Task manifest not found: {path}")

    tasks: list[EvalTask] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            # Skip blank lines in JSONL manifests cleanly.
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            task = EvalTask.from_dict(row)
            # Apply optional repo and instance_id allowlist filters before appending.
            if repo_filter and task.repo != repo_filter:
                continue
            if instance_ids is not None and task.instance_id not in instance_ids:
                continue
            tasks.append(task)
            # Stop reading once the caller's task limit is reached.
            if limit is not None and len(tasks) >= limit:
                break
    return tasks
