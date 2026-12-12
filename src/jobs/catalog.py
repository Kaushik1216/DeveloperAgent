"""Task catalog service uniting ``eval-data/task_id_map.json`` with optional local dataset."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from src.eval.loader import load_tasks
from src.eval.models import EvalTask

from .models import CatalogTask

_REPO_PREFIX_MAP: dict[str, str] = {
    "fastapi": "fastapi/fastapi",
    "requests": "psf/requests",
    "rich": "Textualize/rich",
    "httpx": "encode/httpx",
}


def infer_repo_from_instance_id(instance_id: str) -> str:
    """Infer canonical ``org/repo`` slug from an ``instance_id`` prefix.

    Exists so task cards display repository tags even before local dataset download.
    """
    prefix = instance_id.split("_", 1)[0].lower()
    return _REPO_PREFIX_MAP.get(prefix, prefix or "custom")


class TaskCatalogService:
    """Provides searchable catalog access over mapped tasks and optional local SWE specs."""

    def __init__(
        self,
        *,
        task_id_map_path: str | Path = "eval-data/task_id_map.json",
        tasks_jsonl_path: str | Path = "eval-data/dataset/tasks.jsonl",
        snapshots_dir: str | Path = "eval-data/dataset/snapshots",
    ) -> None:
        """Configure paths to task ID map, optional local tasks.jsonl, and snapshots dir."""
        self.task_id_map_path = Path(task_id_map_path)
        self.tasks_jsonl_path = Path(tasks_jsonl_path)
        self.snapshots_dir = Path(snapshots_dir)
        self._cache_lock = threading.Lock()
        self._id_map_cache: tuple[tuple[int, int] | None, dict[str, str]] | None = None
        self._eval_tasks_cache: tuple[tuple[int, int] | None, dict[str, EvalTask]] | None = None

    @staticmethod
    def _file_sig(path: Path) -> tuple[int, int] | None:
        """Return (mtime_ns, size) if ``path`` is a file, else None."""
        try:
            st = path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _load_id_map(self) -> dict[str, str]:
        """Read ``task_N -> instance_id`` mapping from disk with mtime/size caching."""
        sig = self._file_sig(self.task_id_map_path)
        if sig is None:
            return {}
        with self._cache_lock:
            if self._id_map_cache is not None and self._id_map_cache[0] == sig:
                return self._id_map_cache[1]
        data = json.loads(self.task_id_map_path.read_text(encoding="utf-8"))
        parsed = {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        with self._cache_lock:
            self._id_map_cache = (sig, parsed)
        return parsed

    def _load_eval_tasks_by_id(self) -> dict[str, EvalTask]:
        """Load full EvalTask specs keyed by ``instance_id`` with mtime/size caching."""
        sig = self._file_sig(self.tasks_jsonl_path)
        if sig is None:
            return {}
        with self._cache_lock:
            if self._eval_tasks_cache is not None and self._eval_tasks_cache[0] == sig:
                return self._eval_tasks_cache[1]
        parsed = {task.instance_id: task for task in load_tasks(self.tasks_jsonl_path)}
        with self._cache_lock:
            self._eval_tasks_cache = (sig, parsed)
        return parsed

    def _has_snapshot(self, repo: str, instance_id: str | None = None) -> bool:
        """Return True if a local ``.tgz`` archive or git snapshot directory exists for the task."""
        if not self.snapshots_dir.is_dir():
            return False
        if instance_id:
            for ext in (".tgz", ".tar.gz"):
                if (self.snapshots_dir / f"{instance_id}{ext}").is_file():
                    return True
        candidates = (
            self.snapshots_dir / repo.replace("/", "__"),
            self.snapshots_dir / repo.replace("/", "_"),
            self.snapshots_dir / repo,
            self.snapshots_dir / repo.split("/")[-1],
        )
        return any(c.is_dir() for c in candidates)

    def list_tasks(
        self,
        *,
        query: str | None = None,
        repo: str | None = None,
    ) -> list[CatalogTask]:
        """Return ordered ``CatalogTask`` items filtered by optional search query and repo.

        Exists to power the frontend task selector and search bar.
        """
        id_map = self._load_id_map()
        by_instance = self._load_eval_tasks_by_id()
        q = (query or "").strip().lower()
        repo_q = (repo or "").strip().lower()

        items: list[CatalogTask] = []
        for task_key, instance_id in id_map.items():
            eval_task = by_instance.get(instance_id)
            resolved_repo = eval_task.repo if eval_task else infer_repo_from_instance_id(instance_id)
            # Apply repo filter case-insensitively on either full slug or short repo name.
            if repo_q and repo_q not in resolved_repo.lower():
                continue
            # Apply free-text search across task_key, instance_id, repo, and problem_statement.
            if q:
                haystack = " ".join(
                    [
                        task_key,
                        instance_id,
                        resolved_repo,
                        eval_task.problem_statement if eval_task else "",
                    ]
                ).lower()
                if q not in haystack:
                    continue
            items.append(
                CatalogTask(
                    task_key=task_key,
                    instance_id=instance_id,
                    repo=resolved_repo,
                    base_commit=eval_task.base_commit if eval_task else "",
                    problem_statement=eval_task.problem_statement if eval_task else "",
                    created_at=eval_task.created_at if eval_task else "",
                    has_local_spec=eval_task is not None,
                    has_local_snapshot=self._has_snapshot(resolved_repo, instance_id),
                )
            )
        return items

    def list_repos(self) -> list[str]:
        """Return sorted unique repository slugs present in the catalog."""
        id_map = self._load_id_map()
        by_instance = self._load_eval_tasks_by_id()
        repos = {
            (by_instance[iid].repo if iid in by_instance else infer_repo_from_instance_id(iid))
            for iid in id_map.values()
        }
        return sorted(repos)

    def get_task(self, task_key_or_instance_id: str) -> CatalogTask | None:
        """Resolve a single ``CatalogTask`` by either ``task_N`` key or ``instance_id`` in O(1)."""
        id_map = self._load_id_map()
        by_instance = self._load_eval_tasks_by_id()
        task_key: str | None = None
        instance_id: str | None = None
        if task_key_or_instance_id in id_map:
            task_key = task_key_or_instance_id
            instance_id = id_map[task_key]
        else:
            for k, v in id_map.items():
                if v == task_key_or_instance_id:
                    task_key = k
                    instance_id = v
                    break
        if task_key is None or instance_id is None:
            return None
        eval_task = by_instance.get(instance_id)
        resolved_repo = eval_task.repo if eval_task else infer_repo_from_instance_id(instance_id)
        return CatalogTask(
            task_key=task_key,
            instance_id=instance_id,
            repo=resolved_repo,
            base_commit=eval_task.base_commit if eval_task else "",
            problem_statement=eval_task.problem_statement if eval_task else "",
            created_at=eval_task.created_at if eval_task else "",
            has_local_spec=eval_task is not None,
            has_local_snapshot=self._has_snapshot(resolved_repo, instance_id),
        )

    def get_eval_task(self, instance_id: str) -> EvalTask | None:
        """Return the full local ``EvalTask`` for ``instance_id`` if ``tasks.jsonl`` is present."""
        return self._load_eval_tasks_by_id().get(instance_id)
