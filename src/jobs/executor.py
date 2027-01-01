"""Background job runner orchestrating task folders, agent execution, and live events."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Protocol

logger = logging.getLogger(__name__)

from src.agent.loop import AgentConfig, LLMClientProtocol, ReactAgent
from src.agent.state import AgentStatus
from src.eval.sandbox import TaskWorkspaceManager
from src.llm import LLMConfig, RemoteLLMClient, SSHTunnel, TunnelConfig
from src.observability.sink import (
    CompositeTraceSink,
    DiskStepTraceSink,
    EventBusStepSink,
    LiveEventBus,
)
from src.prompt.builder import PromptConfig
from src.tools.factory import create_default_registry

from .catalog import TaskCatalogService
from .git_info import capture_agent_git_metadata
from .models import (
    JobManifest,
    JobStatus,
    JobTaskInput,
    TaskRunRecord,
    TaskRunStatus,
)
from .storage import JobDiskStore, sanitize_segment


class ManagedLLMClient(LLMClientProtocol, Protocol):
    """Protocol for LLM clients supporting optional context-manager close."""

    def close(self) -> None:
        """Release underlying HTTP resources."""


def _default_client_factory() -> RemoteLLMClient:
    """Create a fresh ``RemoteLLMClient`` configured from current ``.env`` settings."""
    return RemoteLLMClient(LLMConfig.from_env())


_LLM_UNAVAILABLE_MARKERS = (
    "remotellmunavailableerror",
    "tunnelerror",
    "connecterror",
    "readtimeout",
    "connecttimeout",
    "connection refused",
    "connection reset",
    "unreachable",
    "health check failed",
    "ssh tunnel",
    "exhausted",
    "failed to establish a new connection",
    "name or service not known",
    "llm call failed",
)


def is_llm_unavailable_reason(reason: str | None) -> bool:
    """Return True when an error reason indicates the LLM endpoint/tunnel is unavailable.

    Excludes context-overflow and parse-error failures so only connectivity/availability
    issues auto-pause the job for later resume.
    """
    if not reason:
        return False
    low = reason.lower()
    if "context overflow" in low or "context_overflow" in low or "after compaction" in low:
        return False
    if "parse error" in low or "parse_error" in low:
        return False
    return any(marker in low for marker in _LLM_UNAVAILABLE_MARKERS)


def reset_incomplete_tasks_for_resume(
    store: JobDiskStore,
    manifest: JobManifest,
) -> int:
    """Reset non-COMPLETED tasks to PENDING and clear their stale artifacts in-place.

    Leaves already-COMPLETED tasks and their trace files completely untouched.
    Returns the number of tasks reset for execution.
    """
    reset_count = 0
    for task_rec in manifest.tasks:
        if task_rec.status == TaskRunStatus.COMPLETED:
            continue
        store.clear_task_artifacts(manifest.job_id, task_rec.task_folder)
        task_rec.status = TaskRunStatus.PENDING
        task_rec.agent_status = "PENDING"
        task_rec.steps_count = 0
        task_rec.token_totals = {}
        task_rec.final_answer = ""
        task_rec.failure_reason = None
        task_rec.generated_patch = ""
        task_rec.verification = None
        task_rec.test_observability = None
        task_rec.started_at = None
        task_rec.finished_at = None
        store.save_task(manifest.job_id, task_rec)
        reset_count += 1
    return reset_count


def _capture_local_git_diff(workspace: Path) -> str:
    """Capture tracked/staged working-tree diff in a local git repo without mutating its index."""
    if not (workspace / ".git").exists():
        return ""
    try:
        has_head = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", "HEAD"],
            cwd=str(workspace),
            capture_output=True,
            timeout=10.0,
            check=False,
        ).returncode == 0
        args = ["git", "diff", "--binary", "HEAD"] if has_head else ["git", "diff", "--binary"]
        proc = subprocess.run(
            args,
            cwd=str(workspace),
            capture_output=True,
            timeout=30.0,
            check=False,
        )
        return proc.stdout.decode("utf-8", errors="replace") if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


class JobManager:
    """Creates disk-backed jobs and executes tasks asynchronously with full step tracing.

    Exists to decouple FastAPI request handlers from long-running ReAct agent threads.
    """

    def __init__(
        self,
        *,
        store: JobDiskStore | None = None,
        catalog: TaskCatalogService | None = None,
        event_bus: LiveEventBus | None = None,
        client_factory: Callable[[], LLMClientProtocol] | None = None,
        workspace_manager_factory: Callable[[Path], TaskWorkspaceManager] | None = None,
        max_workers: int = 2,
    ) -> None:
        """Wire disk store, task catalog, live SSE bus, and worker thread pool."""
        self.store = store if store is not None else JobDiskStore()
        self.catalog = catalog if catalog is not None else TaskCatalogService()
        self.event_bus = event_bus if event_bus is not None else LiveEventBus()
        self._client_factory = client_factory if client_factory is not None else _default_client_factory
        self._workspace_manager_factory = workspace_manager_factory
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="devagent-job")
        self._state_lock = threading.Lock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_clients: dict[str, LLMClientProtocol] = {}

    def _make_workspace_manager(
        self,
        *,
        use_docker: bool = True,
        sandbox_python: str | None = None,
    ) -> TaskWorkspaceManager:
        """Build a ``TaskWorkspaceManager`` via injected factory or default class."""
        if self._workspace_manager_factory is not None:
            return self._workspace_manager_factory(self.catalog.snapshots_dir)
        if not use_docker and sandbox_python:
            return TaskWorkspaceManager(
                self.catalog.snapshots_dir,
                use_docker=False,
                python_executable=sandbox_python,
            )
        return TaskWorkspaceManager(self.catalog.snapshots_dir, use_docker=use_docker)

    def shutdown(self) -> None:
        """Shut down the background worker pool cleanly during server teardown."""
        self._executor.shutdown(wait=False, cancel_futures=False)

    def create_and_start_job(
        self,
        *,
        name: str,
        task_inputs: list[JobTaskInput],
        max_steps: int = 25,
        mode: str = "native",
        max_tool_calls_per_step: int = 8,
        parallel_read_tools: bool = True,
        max_context_tokens: int | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        shell_timeout_s: int = 30,
        max_verification_nudges: int = 3,
        verification_gate_min_remaining_steps: int = 1,
        extra_system_instructions: str = "",
        use_tunnel: bool = False,
        verify_tests: bool = True,
        execution_backend: str = "docker",
        agent_framework: str = "zero_framework",
        model_name: str = "",
    ) -> JobManifest:
        """Persist a new job folder + task subfolders on disk and schedule execution.

        Exists so the caller receives a valid ``job_id`` and folder layout immediately.
        """
        if not task_inputs:
            raise ValueError("At least one task must be provided to create a job.")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        job_id = f"job-{stamp}-{uuid.uuid4().hex[:6]}"

        task_records: list[TaskRunRecord] = []
        used_folders: set[str] = set()
        for idx, item in enumerate(task_inputs, start=1):
            cat = self.catalog.get_task(item.task_key) if item.task_key else None
            instance_id = item.instance_id or (cat.instance_id if cat else item.task_key)
            repo = item.repo or (cat.repo if cat else "custom")
            prompt_text = item.problem_statement or (cat.problem_statement if cat else "")

            # Build deterministic unique folder name per task inside jobs/<job_id>/.
            base_folder = sanitize_segment(
                f"{item.task_key}__{instance_id}" if item.task_key and instance_id and item.task_key != instance_id
                else (item.task_key or instance_id or f"task_{idx}")
            )
            folder = base_folder
            if folder in used_folders:
                folder = f"{base_folder}_{idx}"
            used_folders.add(folder)

            task_records.append(
                TaskRunRecord(
                    task_folder=folder,
                    task_key=item.task_key or folder,
                    instance_id=instance_id or folder,
                    repo=repo,
                    problem_statement=prompt_text,
                    workspace_path=item.workspace_path,
                )
            )

        git_meta = capture_agent_git_metadata()
        resolved_model = model_name.strip() or os.getenv("LLM_MODEL", "").strip()
        manifest = JobManifest(
            job_id=job_id,
            name=name.strip() or job_id,
            status=JobStatus.QUEUED,
            max_steps=max_steps,
            mode=mode,
            max_tool_calls_per_step=max(1, min(int(max_tool_calls_per_step), 16)),
            parallel_read_tools=bool(parallel_read_tools),
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            shell_timeout_s=shell_timeout_s,
            max_verification_nudges=max(0, min(int(max_verification_nudges), 20)),
            verification_gate_min_remaining_steps=max(
                0, min(int(verification_gate_min_remaining_steps), 20)
            ),
            extra_system_instructions=extra_system_instructions,
            use_tunnel=use_tunnel,
            verify_tests=verify_tests,
            execution_target="local",
            execution_backend="venv" if execution_backend == "venv" else "docker",
            agent_framework="langchain" if agent_framework == "langchain" else "zero_framework",
            agent_commit=git_meta.commit,
            agent_branch=git_meta.branch,
            agent_dirty=git_meta.dirty,
            requested_git_ref=git_meta.branch or "",
            model_name=resolved_model,
            tasks=task_records,
        )
        self.store.create_job_layout(manifest)
        with self._state_lock:
            self._cancel_events[manifest.job_id] = threading.Event()
        fut = self._executor.submit(self._run_job, manifest.job_id, task_inputs)
        fut.add_done_callback(lambda f, jid=manifest.job_id: self._log_worker_failure(jid, f))
        return manifest

    @staticmethod
    def _log_worker_failure(job_id: str, future: Future[None]) -> None:
        """Log any uncaught exception raised inside a background job worker thread."""
        if future.cancelled():
            return
        exc = future.exception()
        if exc is not None:
            logger.exception("Background worker crashed for job '%s'", job_id, exc_info=exc)

    def rerun_job(self, job_id: str, *, failed_only: bool = False) -> JobManifest | None:
        """Clone an existing job's settings and tasks (or only failed tasks) into a new job."""
        source = self.store.load_job(job_id)
        if source is None:
            return None
        selected = (
            [t for t in source.tasks if t.status == TaskRunStatus.FAILED]
            if failed_only
            else list(source.tasks)
        )
        if not selected:
            raise ValueError(
                f"Job '{job_id}' has no failed tasks to retry."
                if failed_only
                else f"Job '{job_id}' has no tasks to rerun."
            )
        task_inputs = [
            JobTaskInput(
                task_key=t.task_key,
                instance_id=t.instance_id,
                repo=t.repo,
                problem_statement=t.problem_statement,
                workspace_path=t.workspace_path,
            )
            for t in selected
        ]
        suffix = "retry failed" if failed_only else "rerun"
        return self.create_and_start_job(
            name=f"{source.name} ({suffix})",
            task_inputs=task_inputs,
            max_steps=source.max_steps,
            mode=source.mode,
            max_tool_calls_per_step=source.max_tool_calls_per_step,
            parallel_read_tools=source.parallel_read_tools,
            max_context_tokens=source.max_context_tokens,
            max_output_tokens=source.max_output_tokens,
            temperature=source.temperature,
            enable_thinking=source.enable_thinking,
            shell_timeout_s=source.shell_timeout_s,
            max_verification_nudges=source.max_verification_nudges,
            verification_gate_min_remaining_steps=source.verification_gate_min_remaining_steps,
            extra_system_instructions=source.extra_system_instructions,
            use_tunnel=source.use_tunnel,
            verify_tests=source.verify_tests,
            execution_backend=source.execution_backend,
            agent_framework=source.agent_framework,
            model_name=source.model_name,
        )

    def resume_job(self, job_id: str) -> JobManifest | None:
        """Resume and restart incomplete tasks inside the exact same ``job_id`` folder.

        Preserves already-COMPLETED tasks untouched, clears stale artifacts for incomplete
        tasks, resets them to PENDING, and re-schedules execution on this same job.
        """
        manifest = self.store.load_job(job_id)
        if manifest is None:
            return None
        if manifest.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            raise RuntimeError(f"Job '{job_id}' is already active ({manifest.status.value}).")

        reset_count = reset_incomplete_tasks_for_resume(self.store, manifest)
        if reset_count == 0:
            raise ValueError(f"Job '{job_id}' has no incomplete tasks to resume.")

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
        manifest.status = JobStatus.QUEUED
        manifest.finished_at = None
        self.store.save_job(manifest)
        self.event_bus.publish(job_id, "job_status", manifest.to_dict())

        with self._state_lock:
            self._cancel_events[manifest.job_id] = threading.Event()
        fut = self._executor.submit(self._run_job, manifest.job_id, task_inputs, True)
        fut.add_done_callback(lambda f, jid=manifest.job_id: self._log_worker_failure(jid, f))
        return manifest

    def cancel_job(self, job_id: str) -> JobManifest | None:
        """Request immediate stop for an active job, or mark a stale RUNNING/QUEUED job cancelled."""
        manifest = self.store.load_job(job_id)
        if manifest is None:
            return None

        with self._state_lock:
            cancel_ev = self._cancel_events.get(job_id)
            active_client = self._active_clients.get(job_id)

        if cancel_ev is not None:
            cancel_ev.set()
        if active_client is not None:
            close_fn = getattr(active_client, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

        if manifest.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            now = datetime.now(timezone.utc).isoformat()
            for task_rec in manifest.tasks:
                if task_rec.status in {TaskRunStatus.PENDING, TaskRunStatus.RUNNING}:
                    task_rec.status = TaskRunStatus.FAILED
                    task_rec.agent_status = "CANCELLED"
                    task_rec.failure_reason = "Stopped by user."
                    task_rec.finished_at = now
                    self.store.save_task(job_id, task_rec)
                    self.event_bus.publish(job_id, "task_status", task_rec.to_dict())
            manifest.status = JobStatus.CANCELLED
            manifest.finished_at = now
            self.store.save_job(manifest)
            self.event_bus.publish(job_id, "job_status", manifest.to_dict())

        return manifest

    def _run_job(self, job_id: str, task_inputs: list[JobTaskInput], resume: bool = False) -> None:
        """Execute tasks in ``job_id`` sequentially; auto-pause if the LLM becomes unavailable."""
        manifest = self.store.load_job(job_id)
        if manifest is None:
            return

        with self._state_lock:
            cancel_ev = self._cancel_events.setdefault(job_id, threading.Event())

        if cancel_ev.is_set():
            return

        manifest.status = JobStatus.RUNNING
        if not resume or not manifest.started_at:
            manifest.started_at = datetime.now(timezone.utc).isoformat()
        manifest.finished_at = None
        self.store.save_job(manifest)
        self.event_bus.publish(job_id, "job_status", manifest.to_dict())

        llm_mode = os.getenv("LLM_MODE", "remote_vllm").strip().lower()
        tunnel_ctx = (
            SSHTunnel(TunnelConfig.from_env(verify_vllm_health=True))
            if manifest.use_tunnel and llm_mode != "openai_compatible"
            else nullcontext()
        )

        any_failed = False
        any_succeeded = False
        paused_due_to_llm = False

        try:
            with tunnel_ctx:
                client = self._client_factory()
                with self._state_lock:
                    self._active_clients[job_id] = client
                try:
                    # Probe endpoint health upfront when the client supports health_check().
                    health_fn = getattr(client, "health_check", None)
                    if callable(health_fn):
                        health_fn()

                    for task_rec, task_input in zip(manifest.tasks, task_inputs):
                        if cancel_ev.is_set():
                            break
                        if resume and task_rec.status == TaskRunStatus.COMPLETED:
                            any_succeeded = True
                            continue
                        ok = self._run_single_task(
                            manifest,
                            task_rec,
                            task_input,
                            client,
                            cancel_event=cancel_ev,
                        )
                        if ok:
                            any_succeeded = True
                        else:
                            # Auto-stop remaining tasks if the LLM endpoint became unavailable.
                            if not cancel_ev.is_set() and is_llm_unavailable_reason(task_rec.failure_reason):
                                paused_due_to_llm = True
                                if task_rec.agent_status != "PAUSED":
                                    task_rec.agent_status = "PAUSED"
                                if not (task_rec.failure_reason or "").startswith("LLM unavailable"):
                                    task_rec.failure_reason = (
                                        f"LLM unavailable — paused for resume: {task_rec.failure_reason}"
                                    )
                                self.store.save_task(job_id, task_rec)
                                self.event_bus.publish(job_id, "task_status", task_rec.to_dict())
                                self.store.save_job(manifest)
                                break
                            any_failed = True
                        if not cancel_ev.is_set():
                            self.store.save_job(manifest)
                finally:
                    with self._state_lock:
                        self._active_clients.pop(job_id, None)
                    close_fn = getattr(client, "close", None)
                    if callable(close_fn):
                        close_fn()
        except Exception as exc:
            # Auto-pause job without failing unstarted tasks if tunnel/LLM endpoint is unavailable.
            err_text = f"{type(exc).__name__}: {exc}"
            if cancel_ev.is_set():
                pass
            elif is_llm_unavailable_reason(err_text) or manifest.use_tunnel:
                paused_due_to_llm = True
                for task_rec in manifest.tasks:
                    if task_rec.status == TaskRunStatus.RUNNING:
                        task_rec.status = TaskRunStatus.FAILED
                        task_rec.agent_status = "PAUSED"
                        task_rec.failure_reason = f"LLM unavailable — paused for resume: {err_text}"
                        task_rec.finished_at = datetime.now(timezone.utc).isoformat()
                        self.store.save_task(job_id, task_rec)
                        self.event_bus.publish(job_id, "task_status", task_rec.to_dict())
                manifest.sync_error = None
            else:
                any_failed = True
                for task_rec in manifest.tasks:
                    if task_rec.status in {TaskRunStatus.PENDING, TaskRunStatus.RUNNING}:
                        task_rec.status = TaskRunStatus.FAILED
                        task_rec.agent_status = "ERROR"
                        task_rec.failure_reason = err_text
                        task_rec.finished_at = datetime.now(timezone.utc).isoformat()
                        self.store.save_task(job_id, task_rec)

        if cancel_ev.is_set():
            now = datetime.now(timezone.utc).isoformat()
            for task_rec in manifest.tasks:
                if task_rec.status in {TaskRunStatus.PENDING, TaskRunStatus.RUNNING}:
                    task_rec.status = TaskRunStatus.FAILED
                    task_rec.agent_status = "CANCELLED"
                    task_rec.failure_reason = "Stopped by user."
                    task_rec.finished_at = now
                    self.store.save_task(job_id, task_rec)
            manifest.status = JobStatus.CANCELLED
        elif paused_due_to_llm:
            manifest.status = JobStatus.PAUSED
        elif any_failed and any_succeeded:
            manifest.status = JobStatus.PARTIAL_FAILED
        elif any_failed:
            manifest.status = JobStatus.FAILED
        else:
            manifest.status = JobStatus.COMPLETED
        manifest.finished_at = datetime.now(timezone.utc).isoformat()
        self.store.save_job(manifest)
        self.event_bus.publish(job_id, "job_status", manifest.to_dict())
        with self._state_lock:
            self._cancel_events.pop(job_id, None)

    def _build_agent_config(
        self,
        manifest: JobManifest,
        llm_client: LLMClientProtocol,
        *,
        use_docker: bool = True,
        test_artifacts_dir: Path | None = None,
    ) -> AgentConfig:
        """Resolve per-job token, temperature, thinking, and prompt overrides onto ``AgentConfig``."""
        prompt_mode = "text_react" if manifest.mode == "text_react" else "native"
        llm_cfg = getattr(llm_client, "config", None)
        max_ctx = (
            manifest.max_context_tokens
            if manifest.max_context_tokens is not None
            else getattr(llm_cfg, "max_context_tokens", 32_768)
        )
        max_out = (
            manifest.max_output_tokens
            if manifest.max_output_tokens is not None
            else getattr(llm_cfg, "max_output_tokens", 4_096)
        )
        if llm_cfg is not None:
            if manifest.max_context_tokens is not None and hasattr(llm_cfg, "max_context_tokens"):
                llm_cfg.max_context_tokens = max_ctx
            if manifest.max_output_tokens is not None and hasattr(llm_cfg, "max_output_tokens"):
                llm_cfg.max_output_tokens = max_out
            if manifest.temperature is not None and hasattr(llm_cfg, "temperature"):
                llm_cfg.temperature = manifest.temperature
            if manifest.enable_thinking is not None and hasattr(llm_cfg, "enable_thinking"):
                llm_cfg.enable_thinking = manifest.enable_thinking

        import sys

        sandbox_py = (
            os.getenv("REMOTE_SANDBOX_PYTHON", "").strip()
            if (not use_docker and manifest.execution_backend == "venv")
            else ""
        )
        full_test_python = sandbox_py or sys.executable
        full_test_cmd = (
            'python3 -B -m pytest -q --tb=line --no-header --continue-on-collection-errors '
            '--ignore=tests/benchmarks -o addopts=""'
            if use_docker
            else f'"{full_test_python}" -B -m pytest -q --tb=line --no-header --continue-on-collection-errors '
            '--ignore=tests/benchmarks -o addopts=""'
        )
        return AgentConfig(
            max_steps=manifest.max_steps,
            max_tool_calls_per_step=max(1, min(int(manifest.max_tool_calls_per_step), 16)),
            parallel_read_tools=bool(manifest.parallel_read_tools),
            require_verification_before_finish=True,
            max_verification_nudges=max(0, min(int(manifest.max_verification_nudges), 20)),
            verification_gate_min_remaining_steps=max(
                0, min(int(manifest.verification_gate_min_remaining_steps), 20)
            ),
            run_baseline_before_loop=True,
            run_full_test_suite_on_finish=True,
            max_full_suite_retries=3,
            full_test_command=full_test_cmd,
            full_test_timeout_s=120,
            test_artifacts_dir=test_artifacts_dir,
            prompt=PromptConfig(
                mode=prompt_mode,
                max_context_tokens=max_ctx,
                max_output_tokens=max_out,
                extra_system_instructions=manifest.extra_system_instructions,
            ),
        )

    @staticmethod
    def _build_agent(
        *,
        manifest: JobManifest,
        llm_client: LLMClientProtocol,
        registry: object,
        workspace_root: Path,
        agent_cfg: AgentConfig,
        composite_sink: CompositeTraceSink,
        prompt_builder: object | None = None,
    ) -> object:
        """Instantiate either ``LangChainReactAgent`` or zero-framework ``ReactAgent``."""
        if manifest.agent_framework == "langchain":
            from src.agent.langchain import LangChainReactAgent

            return LangChainReactAgent(
                llm_client=llm_client,
                registry=registry,  # type: ignore[arg-type]
                workspace_root=workspace_root,
                config=agent_cfg,
                prompt_builder=prompt_builder,  # type: ignore[arg-type]
                trace_sink=composite_sink,
            )
        return ReactAgent(
            llm_client=llm_client,
            registry=registry,  # type: ignore[arg-type]
            workspace_root=workspace_root,
            config=agent_cfg,
            prompt_builder=prompt_builder,  # type: ignore[arg-type]
            trace_sink=composite_sink,
        )

    def _run_local_workspace_task(
        self,
        *,
        manifest: JobManifest,
        task_rec: TaskRunRecord,
        workspace_path: str,
        llm_client: LLMClientProtocol,
        agent_cfg: AgentConfig,
        composite_sink: CompositeTraceSink,
        tdir: Path,
        cancel_event: threading.Event | None,
    ) -> bool:
        """Execute one task directly on a user-supplied local repository directory."""
        workspace = Path(workspace_path).resolve()
        if not workspace.is_dir():
            raise FileNotFoundError(f"Workspace directory not found: {workspace}")
        if not task_rec.problem_statement.strip():
            raise ValueError("problem_statement is required for custom workspace tasks.")

        registry = create_default_registry(workspace, shell_timeout_s=manifest.shell_timeout_s)
        agent = self._build_agent(
            manifest=manifest,
            llm_client=llm_client,
            registry=registry,
            workspace_root=workspace,
            agent_cfg=agent_cfg,
            composite_sink=composite_sink,
        )
        state = agent.run(
            task_rec.problem_statement,
            task_id=task_rec.instance_id,
            job_id=manifest.job_id,
            trajectory_path=tdir / "raw_trajectory.jsonl",
            cancel_event=cancel_event,
        )
        task_rec.generated_patch = _capture_local_git_diff(workspace)
        if task_rec.generated_patch:
            self.store.save_patch(manifest.job_id, task_rec.task_folder, task_rec.generated_patch)
        self._apply_agent_state(manifest.job_id, task_rec, state)
        return state.status == AgentStatus.COMPLETED

    def _run_docker_benchmark_task(
        self,
        *,
        manifest: JobManifest,
        task_rec: TaskRunRecord,
        llm_client: LLMClientProtocol,
        agent_cfg: AgentConfig,
        composite_sink: CompositeTraceSink,
        tdir: Path,
        cancel_event: threading.Event | None,
    ) -> bool:
        """Execute one SWE benchmark task inside an isolated Docker container and optionally verify."""
        eval_task = self.catalog.get_eval_task(task_rec.instance_id)
        if eval_task is None:
            raise FileNotFoundError(
                f"Full task specification for '{task_rec.instance_id}' not found locally at "
                f"'{self.catalog.tasks_jsonl_path}'. Supply a custom workspace_path + prompt "
                "or download dataset/tasks.jsonl + snapshots."
            )

        ws_mgr = self._make_workspace_manager()
        with ws_mgr.open_docker_workspace(eval_task) as container_id:
            from src.prompt.builder import PromptBuilder

            env_snapshot = ws_mgr.build_docker_environment_snapshot(
                container_id,
                eval_task.repo.split("/")[-1],
            )
            registry = create_default_registry(
                Path("/workspace"),
                shell_timeout_s=manifest.shell_timeout_s,
                docker_container=container_id,
            )
            prompt_builder = PromptBuilder(
                registry=registry,
                env_snapshot=env_snapshot,
                config=agent_cfg.prompt,
            )
            agent = self._build_agent(
                manifest=manifest,
                llm_client=llm_client,
                registry=registry,
                workspace_root=Path("/workspace"),
                agent_cfg=agent_cfg,
                prompt_builder=prompt_builder,
                composite_sink=composite_sink,
            )
            state = agent.run(
                eval_task.problem_statement,
                task_id=eval_task.instance_id,
                job_id=manifest.job_id,
                trajectory_path=tdir / "raw_trajectory.jsonl",
                cancel_event=cancel_event,
            )
            task_rec.generated_patch = ws_mgr.capture_docker_git_diff(container_id)
            cap_pkgs = getattr(ws_mgr, "capture_docker_new_packages", None)
            extra_packages = cap_pkgs(container_id) if callable(cap_pkgs) else []
            self.store.save_patch(manifest.job_id, task_rec.task_folder, task_rec.generated_patch)

        if manifest.verify_tests:
            from src.tools.formatting import cap_head_tail_output

            verification = (
                ws_mgr.verify_patch(eval_task, task_rec.generated_patch, extra_packages=extra_packages)
                if extra_packages
                else ws_mgr.verify_patch(eval_task, task_rec.generated_patch)
            )
            capped_out, _ = cap_head_tail_output(
                verification.output,
                4000,
                label="pytest output",
            )
            task_rec.verification = {
                "passed": verification.passed,
                "patch_applied": verification.patch_applied,
                "test_patch_applied": verification.test_patch_applied,
                "exit_code": verification.exit_code,
                "error": verification.error,
                "output": capped_out,
            }

        self._apply_agent_state(manifest.job_id, task_rec, state)
        if task_rec.verification is not None:
            passed = bool(task_rec.verification["passed"])
            task_rec.status = TaskRunStatus.COMPLETED if passed else TaskRunStatus.FAILED
            if not passed and not task_rec.failure_reason:
                task_rec.failure_reason = task_rec.verification.get("error") or "Verification failed."
            self.store.save_task(manifest.job_id, task_rec)
            self.event_bus.publish(manifest.job_id, "task_status", task_rec.to_dict())
            return passed
        return state.status == AgentStatus.COMPLETED

    def _run_venv_benchmark_task(
        self,
        *,
        manifest: JobManifest,
        task_rec: TaskRunRecord,
        llm_client: LLMClientProtocol,
        agent_cfg: AgentConfig,
        composite_sink: CompositeTraceSink,
        tdir: Path,
        cancel_event: threading.Event | None,
    ) -> bool:
        """Execute one benchmark task using the shared host Python env and git-diff cross-verification."""
        eval_task = self.catalog.get_eval_task(task_rec.instance_id)
        if eval_task is None:
            raise FileNotFoundError(
                f"Full task specification for '{task_rec.instance_id}' not found locally at "
                f"'{self.catalog.tasks_jsonl_path}'. Supply a custom workspace_path + prompt "
                "or ensure dataset/tasks.jsonl + snapshots are present."
            )

        sandbox_py = os.getenv("REMOTE_SANDBOX_PYTHON", "").strip() or None
        ws_mgr = self._make_workspace_manager(use_docker=False, sandbox_python=sandbox_py)
        with ws_mgr.open_task_workspace(eval_task) as workspace:
            registry = create_default_registry(
                workspace,
                shell_timeout_s=manifest.shell_timeout_s,
            )
            agent = self._build_agent(
                manifest=manifest,
                llm_client=llm_client,
                registry=registry,
                workspace_root=workspace,
                agent_cfg=agent_cfg,
                composite_sink=composite_sink,
            )
            state = agent.run(
                eval_task.problem_statement,
                task_id=eval_task.instance_id,
                job_id=manifest.job_id,
                trajectory_path=tdir / "raw_trajectory.jsonl",
                cancel_event=cancel_event,
            )
            task_rec.generated_patch = ws_mgr.capture_git_diff(workspace)
            self.store.save_patch(manifest.job_id, task_rec.task_folder, task_rec.generated_patch)

        if manifest.verify_tests:
            from src.tools.formatting import cap_head_tail_output

            verification = ws_mgr.verify_patch(eval_task, task_rec.generated_patch)
            capped_out, _ = cap_head_tail_output(
                verification.output,
                4000,
                label="pytest output",
            )
            task_rec.verification = {
                "passed": verification.passed,
                "patch_applied": verification.patch_applied,
                "test_patch_applied": verification.test_patch_applied,
                "exit_code": verification.exit_code,
                "error": verification.error,
                "output": capped_out,
            }

        self._apply_agent_state(manifest.job_id, task_rec, state)
        if task_rec.verification is not None:
            passed = bool(task_rec.verification["passed"])
            task_rec.status = TaskRunStatus.COMPLETED if passed else TaskRunStatus.FAILED
            if not passed and not task_rec.failure_reason:
                task_rec.failure_reason = task_rec.verification.get("error") or "Verification failed."
            self.store.save_task(manifest.job_id, task_rec)
            self.event_bus.publish(manifest.job_id, "task_status", task_rec.to_dict())
            return passed
        return state.status == AgentStatus.COMPLETED

    def _run_single_task(
        self,
        manifest: JobManifest,
        task_rec: TaskRunRecord,
        task_input: JobTaskInput,
        llm_client: LLMClientProtocol,
        *,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        """Execute one task in either a user-supplied workspace or isolated benchmark snapshot."""
        task_rec.status = TaskRunStatus.RUNNING
        task_rec.started_at = datetime.now(timezone.utc).isoformat()
        self.store.save_task(manifest.job_id, task_rec)
        self.event_bus.publish(manifest.job_id, "task_status", task_rec.to_dict())

        tdir = self.store.task_dir(manifest.job_id, task_rec.task_folder)
        disk_sink = DiskStepTraceSink(tdir)
        live_sink = EventBusStepSink(self.event_bus, manifest.job_id)
        composite_sink = CompositeTraceSink([disk_sink, live_sink])
        use_docker = (not bool(task_input.workspace_path)) and (manifest.execution_backend != "venv")
        agent_cfg = self._build_agent_config(
            manifest,
            llm_client,
            use_docker=use_docker,
            test_artifacts_dir=tdir,
        )

        try:
            if task_input.workspace_path:
                return self._run_local_workspace_task(
                    manifest=manifest,
                    task_rec=task_rec,
                    workspace_path=task_input.workspace_path,
                    llm_client=llm_client,
                    agent_cfg=agent_cfg,
                    composite_sink=composite_sink,
                    tdir=tdir,
                    cancel_event=cancel_event,
                )
            if manifest.execution_backend == "venv":
                return self._run_venv_benchmark_task(
                    manifest=manifest,
                    task_rec=task_rec,
                    llm_client=llm_client,
                    agent_cfg=agent_cfg,
                    composite_sink=composite_sink,
                    tdir=tdir,
                    cancel_event=cancel_event,
                )
            return self._run_docker_benchmark_task(
                manifest=manifest,
                task_rec=task_rec,
                llm_client=llm_client,
                agent_cfg=agent_cfg,
                composite_sink=composite_sink,
                tdir=tdir,
                cancel_event=cancel_event,
            )
        except Exception as exc:
            task_rec.status = TaskRunStatus.FAILED
            task_rec.agent_status = "ERROR"
            task_rec.failure_reason = f"{type(exc).__name__}: {exc}"
            task_rec.finished_at = datetime.now(timezone.utc).isoformat()
            self.store.save_task(manifest.job_id, task_rec)
            self.event_bus.publish(manifest.job_id, "task_status", task_rec.to_dict())
            return False

    def _apply_agent_state(self, job_id: str, task_rec: TaskRunRecord, state: object) -> None:
        """Copy terminal ``AgentState`` fields onto ``TaskRunRecord`` and save ``task.json``."""
        from src.agent.state import AgentState

        assert isinstance(state, AgentState)
        task_rec.agent_status = state.status.value
        task_rec.steps_count = state.step_index
        task_rec.token_totals = state.token_totals.to_dict()
        task_rec.final_answer = state.final_answer
        task_rec.failure_reason = state.failure_reason
        if state.test_observability is not None:
            task_rec.test_observability = state.test_observability
        task_rec.status = (
            TaskRunStatus.COMPLETED
            if state.status == AgentStatus.COMPLETED
            else TaskRunStatus.FAILED
        )
        task_rec.finished_at = datetime.now(timezone.utc).isoformat()
        self.store.save_task(job_id, task_rec)
        self.event_bus.publish(job_id, "task_status", task_rec.to_dict())
