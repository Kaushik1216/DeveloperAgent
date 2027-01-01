"""Standalone detached CLI runner executed on the remote server for a single job.

Reads a persisted ``jobs/<job_id>/job.json`` manifest, records the remote harness git commit,
runs every task via ``JobManager`` inside remote Docker sandboxes (using the remote LLM endpoint),
and writes all ``task.json``, ``step_XXXX.json``, ``patch.diff``, and final ``job.json`` directly
to ``jobs/<job_id>/`` so the local portal can fetch and inspect traces anytime.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from src.jobs.catalog import TaskCatalogService
from src.jobs.executor import JobManager, reset_incomplete_tasks_for_resume
from src.jobs.git_info import capture_agent_git_metadata
from src.jobs.models import JobManifest, JobStatus, JobTaskInput, TaskRunStatus
from src.jobs.storage import JobDiskStore
from src.llm import LLMConfig, RemoteLLMClient, load_dotenv


def _watch_cancel_file(
    cancel_file: Path,
    cancel_ev: threading.Event,
    manager: JobManager,
    job_id: str,
    stop_watcher: threading.Event,
) -> None:
    """Poll for ``jobs/<job_id>/.cancel`` created by remote stop requests."""
    while not stop_watcher.is_set():
        if cancel_file.is_file():
            cancel_ev.set()
            manager.cancel_job(job_id)
            return
        time.sleep(0.5)


def _configure_llm_env(manifest: JobManifest) -> None:
    """Apply remote job model/endpoint overrides before constructing ``RemoteLLMClient``."""
    load_dotenv()
    if manifest.model_name.strip():
        os.environ["LLM_MODEL"] = manifest.model_name.strip()
        os.environ["VLLM_SERVED_MODEL_NAME"] = manifest.model_name.strip()
    if manifest.max_context_tokens is not None:
        os.environ["LLM_MAX_CONTEXT_TOKENS"] = str(manifest.max_context_tokens)
    if manifest.max_output_tokens is not None:
        os.environ["LLM_MAX_OUTPUT_TOKENS"] = str(manifest.max_output_tokens)
    if manifest.temperature is not None:
        os.environ["LLM_TEMPERATURE"] = str(manifest.temperature)
    if manifest.enable_thinking is not None:
        os.environ["LLM_ENABLE_THINKING"] = "true" if manifest.enable_thinking else "false"
    # On the remote server, vLLM is local so connect directly without SSH tunnel.
    if not os.getenv("LLM_BASE_URL", "").strip():
        host = os.getenv("VLLM_HOST", "127.0.0.1").strip()
        port = os.getenv("VLLM_PORT", "8002").strip()
        os.environ["LLM_BASE_URL"] = f"http://{host}:{port}/v1"


def main(argv: list[str] | None = None) -> int:
    """Execute one persisted remote job synchronously in the current detached process."""
    parser = argparse.ArgumentParser(description="Execute a Developer Agent job on the remote host.")
    parser.add_argument("--job-id", required=True, help="Job ID already persisted under --jobs-root.")
    parser.add_argument("--jobs-root", default="jobs", help="Root directory containing job folders.")
    parser.add_argument(
        "--task-id-map",
        default="eval-data/task_id_map.json",
        help="Path to task_id_map.json.",
    )
    parser.add_argument(
        "--tasks-jsonl",
        default="eval-data/dataset/tasks.jsonl",
        help="Path to dataset tasks.jsonl.",
    )
    parser.add_argument(
        "--snapshots-dir",
        default="eval-data/dataset/snapshots",
        help="Path to dataset snapshots directory.",
    )
    parser.add_argument(
        "--base-url",
        default="",
        help="Optional explicit OpenAI-compatible base URL (overrides LLM_BASE_URL).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Optional explicit model ID override (overrides job manifest and LLM_MODEL).",
    )
    parser.add_argument(
        "--backend",
        choices=("docker", "venv"),
        default="",
        help="Execution backend: 'docker' (isolated containers) or 'venv' (shared host Python env + git diff verify).",
    )
    parser.add_argument(
        "--sandbox-python",
        default="",
        help="Shared Python executable to use when --backend=venv (prepends its bin/ dir to PATH).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing job in-place: keep COMPLETED tasks and restart incomplete ones.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env")

    store = JobDiskStore(args.jobs_root)
    manifest = store.load_job(args.job_id)
    if manifest is None:
        print(f"ERROR: job manifest not found for '{args.job_id}' under '{store.jobs_root}'", file=sys.stderr)
        return 2

    if args.model.strip():
        manifest.model_name = args.model.strip()
    if args.backend.strip():
        manifest.execution_backend = args.backend.strip()
    if args.base_url.strip():
        os.environ["LLM_BASE_URL"] = args.base_url.strip()

    # Prefer fast RAM-backed /dev/shm (when >=5 GiB free) to avoid slow NFS git reset/pytest timeouts,
    # falling back to /bhallukah scratch so nothing writes to a full root partition (/).
    chosen_tmp: Path | None = None
    try:
        shm_path = Path("/dev/shm")
        if shm_path.is_dir() and os.access(shm_path, os.W_OK):
            import shutil

            if shutil.disk_usage(shm_path).free >= 5 * 1024**3:
                user_tag = os.getenv("USER", "agent")
                chosen_tmp = shm_path / f"devagent_tmp_{user_tag}"
    except OSError:
        chosen_tmp = None
    if chosen_tmp is None:
        scratch_base = Path("/bhallukah/b23029/b21145/tmp")
        if scratch_base.parent.is_dir():
            chosen_tmp = scratch_base
    if chosen_tmp is not None:
        chosen_tmp.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TMPDIR", str(chosen_tmp))
        os.environ.setdefault("TEMP", str(chosen_tmp))
        os.environ.setdefault("TMP", str(chosen_tmp))

    # In shared-env venv mode, put the shared Python env's bin/ on PATH so run_shell + pytest share it.
    if manifest.execution_backend == "venv":
        sandbox_py = (
            args.sandbox_python.strip()
            or os.getenv("REMOTE_SANDBOX_PYTHON", "").strip()
            or (
                str(repo_root / ".venv_sandbox" / "bin" / "python")
                if (repo_root / ".venv_sandbox" / "bin" / "python").is_file()
                else sys.executable
            )
        )
        os.environ["REMOTE_SANDBOX_PYTHON"] = sandbox_py
        py_bin_dir = str(Path(sandbox_py).parent)
        cur_path = os.environ.get("PATH", "")
        if py_bin_dir and py_bin_dir not in cur_path.split(os.pathsep):
            os.environ["PATH"] = f"{py_bin_dir}{os.pathsep}{cur_path}" if cur_path else py_bin_dir

    _configure_llm_env(manifest)

    git_meta = capture_agent_git_metadata(repo_root)
    manifest.execution_target = "remote"
    manifest.agent_commit = git_meta.commit
    manifest.agent_branch = git_meta.branch
    manifest.agent_dirty = git_meta.dirty
    manifest.remote_pid = os.getpid()
    manifest.remote_job_dir = str(store.job_dir(args.job_id))
    manifest.use_tunnel = False
    if not manifest.model_name:
        manifest.model_name = os.getenv("LLM_MODEL", "")
    jdir = store.job_dir(args.job_id)
    pid_file = jdir / "remote.pid"
    cancel_file = jdir / ".cancel"
    if args.resume:
        # Remove stale .cancel flag from previous manual stop before starting the cancel watcher.
        if cancel_file.exists():
            try:
                cancel_file.unlink()
            except OSError:
                pass
        reset_incomplete_tasks_for_resume(store, manifest)
    manifest.status = JobStatus.QUEUED
    manifest.finished_at = None
    store.save_job(manifest)
    pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")

    catalog = TaskCatalogService(
        task_id_map_path=args.task_id_map,
        tasks_jsonl_path=args.tasks_jsonl,
        snapshots_dir=args.snapshots_dir,
    )

    def _client_factory() -> RemoteLLMClient:
        cfg = LLMConfig.from_env(repo_root / ".env")
        if args.base_url.strip():
            cfg.base_url = args.base_url.strip()
        if manifest.model_name.strip():
            cfg.model = manifest.model_name.strip()
        return RemoteLLMClient(cfg)

    manager = JobManager(store=store, catalog=catalog, client_factory=_client_factory, max_workers=1)
    cancel_ev = threading.Event()
    with manager._state_lock:
        manager._cancel_events[args.job_id] = cancel_ev

    stop_watcher = threading.Event()
    watcher = threading.Thread(
        target=_watch_cancel_file,
        args=(cancel_file, cancel_ev, manager, args.job_id, stop_watcher),
        daemon=True,
    )
    watcher.start()

    def _handle_sig(_signum: int, _frame: object) -> None:
        cancel_ev.set()
        manager.cancel_job(args.job_id)

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    task_inputs = [
        JobTaskInput(
            task_key=t.task_key,
            instance_id=t.instance_id,
            repo=t.repo,
            problem_statement=t.problem_statement,
            workspace_path=t.workspace_path,
        )
        for t in manifest.tasks
    ]

    try:
        manager._run_job(args.job_id, task_inputs, resume=args.resume)
    except Exception as exc:
        fresh = store.load_job(args.job_id)
        if fresh is not None:
            now = datetime.now(timezone.utc).isoformat()
            for t in fresh.tasks:
                if t.status in {TaskRunStatus.PENDING, TaskRunStatus.RUNNING}:
                    t.status = TaskRunStatus.FAILED
                    t.agent_status = "ERROR"
                    t.failure_reason = f"{type(exc).__name__}: {exc}"
                    t.finished_at = now
                    store.save_task(args.job_id, t)
            fresh.status = JobStatus.FAILED
            fresh.finished_at = now
            store.save_job(fresh)
        print(f"ERROR: remote_runner failed for '{args.job_id}': {exc}", file=sys.stderr)
        return 1
    finally:
        stop_watcher.set()
        watcher.join(timeout=2.0)
        manager.shutdown()

    final_manifest = store.load_job(args.job_id)
    if final_manifest is None:
        return 1
    return 0 if final_manifest.status == JobStatus.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
