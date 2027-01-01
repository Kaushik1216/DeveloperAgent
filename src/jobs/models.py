"""Typed data models for job manifests, task runs, and task catalog entries."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class JobStatus(str, Enum):
    """Lifecycle states for a multi-task agent execution job."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"
    PARTIAL_FAILED = "PARTIAL_FAILED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class TaskRunStatus(str, Enum):
    """Execution status of a single task folder inside a job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class CatalogTask:
    """Catalog descriptor pairing a standard ``task_N`` key with dataset metadata.

    Exists so the frontend task picker works cleanly even when full snapshots live remotely.
    """

    task_key: str
    instance_id: str
    repo: str
    base_commit: str = ""
    problem_statement: str = ""
    created_at: str = ""
    has_local_spec: bool = False
    has_local_snapshot: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize catalog entry to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class JobTaskInput:
    """Specification for one task queued inside a new job."""

    task_key: str
    instance_id: str = ""
    repo: str = ""
    problem_statement: str = ""
    workspace_path: str | None = None


@dataclass
class TaskRunRecord:
    """Persistent state of one task folder inside ``jobs/<job_id>/<task_folder>/task.json``."""

    task_folder: str
    task_key: str
    instance_id: str
    repo: str
    problem_statement: str
    workspace_path: str | None = None
    status: TaskRunStatus = TaskRunStatus.PENDING
    agent_status: str = "PENDING"
    steps_count: int = 0
    token_totals: dict[str, Any] = field(default_factory=dict)
    final_answer: str = ""
    failure_reason: str | None = None
    generated_patch: str = ""
    verification: dict[str, Any] | None = None
    test_observability: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize task run record to JSON-compatible dict."""
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskRunRecord:
        """Reconstruct a ``TaskRunRecord`` from persisted JSON."""
        return cls(
            task_folder=str(data["task_folder"]),
            task_key=str(data["task_key"]),
            instance_id=str(data.get("instance_id", "")),
            repo=str(data.get("repo", "")),
            problem_statement=str(data.get("problem_statement", "")),
            workspace_path=data.get("workspace_path"),
            status=TaskRunStatus(data.get("status", TaskRunStatus.PENDING.value)),
            agent_status=str(data.get("agent_status", "PENDING")),
            steps_count=int(data.get("steps_count", 0)),
            token_totals=dict(data.get("token_totals") or {}),
            final_answer=str(data.get("final_answer", "")),
            failure_reason=data.get("failure_reason"),
            generated_patch=str(data.get("generated_patch", "")),
            verification=data.get("verification"),
            test_observability=data.get("test_observability"),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
        )


@dataclass
class JobManifest:
    """Top-level manifest persisted at ``jobs/<job_id>/job.json``."""

    job_id: str
    name: str
    status: JobStatus = JobStatus.QUEUED
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    started_at: str | None = None
    finished_at: str | None = None
    max_steps: int = 25
    mode: str = "native"
    max_tool_calls_per_step: int = 8
    parallel_read_tools: bool = True
    max_context_tokens: int | None = None
    max_output_tokens: int | None = None
    temperature: float | None = None
    enable_thinking: bool | None = None
    shell_timeout_s: int = 30
    max_verification_nudges: int = 3
    verification_gate_min_remaining_steps: int = 1
    extra_system_instructions: str = ""
    use_tunnel: bool = False
    verify_tests: bool = True
    # Execution target & git provenance
    execution_target: str = "local"
    execution_backend: str = "docker"
    agent_framework: str = "zero_framework"
    agent_commit: str = ""
    agent_branch: str = ""
    agent_dirty: bool | None = None
    requested_git_ref: str = ""
    model_name: str = ""
    # Remote execution & trace sync metadata
    remote_host: str = ""
    remote_project_dir: str = ""
    remote_job_dir: str = ""
    remote_pid: int | None = None
    sync_status: str = ""
    sync_error: str | None = None
    last_synced_at: str | None = None
    auto_sync_traces: bool = False
    tasks: list[TaskRunRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize job manifest and nested task records to JSON-compatible dict."""
        return {
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status.value,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "max_steps": self.max_steps,
            "mode": self.mode,
            "max_tool_calls_per_step": self.max_tool_calls_per_step,
            "parallel_read_tools": self.parallel_read_tools,
            "max_context_tokens": self.max_context_tokens,
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "enable_thinking": self.enable_thinking,
            "shell_timeout_s": self.shell_timeout_s,
            "max_verification_nudges": self.max_verification_nudges,
            "verification_gate_min_remaining_steps": self.verification_gate_min_remaining_steps,
            "extra_system_instructions": self.extra_system_instructions,
            "use_tunnel": self.use_tunnel,
            "verify_tests": self.verify_tests,
            "execution_target": self.execution_target,
            "execution_backend": self.execution_backend,
            "agent_framework": self.agent_framework,
            "agent_commit": self.agent_commit,
            "agent_branch": self.agent_branch,
            "agent_dirty": self.agent_dirty,
            "requested_git_ref": self.requested_git_ref,
            "model_name": self.model_name,
            "remote_host": self.remote_host,
            "remote_project_dir": self.remote_project_dir,
            "remote_job_dir": self.remote_job_dir,
            "remote_pid": self.remote_pid,
            "sync_status": self.sync_status,
            "sync_error": self.sync_error,
            "last_synced_at": self.last_synced_at,
            "auto_sync_traces": self.auto_sync_traces,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobManifest:
        """Reconstruct a ``JobManifest`` from persisted ``job.json``."""
        return cls(
            job_id=str(data["job_id"]),
            name=str(data.get("name", data["job_id"])),
            status=JobStatus(data.get("status", JobStatus.QUEUED.value)),
            created_at=str(data.get("created_at", "")),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            max_steps=int(data.get("max_steps", 25)),
            mode=str(data.get("mode", "native")),
            max_tool_calls_per_step=int(data.get("max_tool_calls_per_step", 8)),
            parallel_read_tools=bool(data.get("parallel_read_tools", True)),
            max_context_tokens=(
                int(data["max_context_tokens"])
                if data.get("max_context_tokens") is not None
                else None
            ),
            max_output_tokens=(
                int(data["max_output_tokens"])
                if data.get("max_output_tokens") is not None
                else None
            ),
            temperature=(
                float(data["temperature"])
                if data.get("temperature") is not None
                else None
            ),
            enable_thinking=(
                bool(data["enable_thinking"])
                if data.get("enable_thinking") is not None
                else None
            ),
            shell_timeout_s=int(data.get("shell_timeout_s", 30)),
            max_verification_nudges=int(data.get("max_verification_nudges", 3)),
            verification_gate_min_remaining_steps=int(
                data.get("verification_gate_min_remaining_steps", 1)
            ),
            extra_system_instructions=str(data.get("extra_system_instructions") or ""),
            use_tunnel=bool(data.get("use_tunnel", False)),
            verify_tests=bool(data.get("verify_tests", True)),
            execution_target=str(data.get("execution_target") or "local"),
            execution_backend=str(data.get("execution_backend") or "docker"),
            agent_framework=(
                "langchain" if data.get("agent_framework") == "langchain" else "zero_framework"
            ),
            agent_commit=str(data.get("agent_commit") or ""),
            agent_branch=str(data.get("agent_branch") or ""),
            agent_dirty=(
                bool(data["agent_dirty"])
                if data.get("agent_dirty") is not None
                else None
            ),
            requested_git_ref=str(data.get("requested_git_ref") or ""),
            model_name=str(data.get("model_name") or ""),
            remote_host=str(data.get("remote_host") or ""),
            remote_project_dir=str(data.get("remote_project_dir") or ""),
            remote_job_dir=str(data.get("remote_job_dir") or ""),
            remote_pid=(
                int(data["remote_pid"])
                if data.get("remote_pid") is not None
                else None
            ),
            sync_status=str(data.get("sync_status") or ""),
            sync_error=data.get("sync_error"),
            last_synced_at=data.get("last_synced_at"),
            auto_sync_traces=bool(data.get("auto_sync_traces", False)),
            tasks=[TaskRunRecord.from_dict(t) for t in (data.get("tasks") or [])],
        )
