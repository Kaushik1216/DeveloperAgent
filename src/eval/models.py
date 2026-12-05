"""Typed evaluation task, result, summary, and failure taxonomy models."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FailureCategory(str, Enum):
    """Canonical failure taxonomy for Developer Agent benchmark evaluation."""

    NONE = "none"
    PARSE_ERROR = "parse_error"
    CONTEXT_OVERFLOW = "context_overflow"
    LOOP_STALL = "loop_stall"
    WRONG_EDIT = "wrong_edit"
    TEST_FAILURE = "test_failure"
    REMOTE_LLM_TIMEOUT = "remote_llm_timeout"
    MAX_STEPS = "max_steps"
    SETUP_ERROR = "setup_error"


@dataclass(frozen=True)
class EvalTask:
    """Single SWE benchmark task parsed from ``tasks.jsonl``."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str = ""
    patch: str = ""
    test_patch: str = ""
    created_at: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalTask:
        """Construct an ``EvalTask`` from a parsed JSONL row with strict key checks.

        Exists so malformed dataset rows fail immediately at load time instead of mid-run.
        """
        for required_key in ("instance_id", "repo", "base_commit", "problem_statement"):
            # Require the four core SWE fields needed to isolate and run a task.
            if not data.get(required_key):
                raise ValueError(f"Task row missing required field '{required_key}'")
        return cls(
            instance_id=str(data["instance_id"]),
            repo=str(data["repo"]),
            base_commit=str(data["base_commit"]),
            problem_statement=str(data["problem_statement"]),
            hints_text=str(data.get("hints_text") or ""),
            patch=str(data.get("patch") or ""),
            test_patch=str(data.get("test_patch") or ""),
            created_at=str(data.get("created_at") or ""),
        )


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of applying agent patch + ground-truth test_patch and running pytest."""

    passed: bool
    patch_applied: bool
    test_patch_applied: bool
    exit_code: int | None
    output: str
    error: str | None = None


@dataclass
class TaskResult:
    """Complete evaluation outcome and telemetry for one benchmark task."""

    instance_id: str
    repo: str
    passed: bool
    agent_status: str
    failure_category: FailureCategory
    steps_taken: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    avg_ttft_ms: float | None
    wall_time_s: float
    generated_patch: str = ""
    verification_output: str = ""
    failure_detail: str | None = None
    trajectory_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this task result (without huge patch blobs) for summary.json."""
        return {
            "instance_id": self.instance_id,
            "repo": self.repo,
            "passed": self.passed,
            "agent_status": self.agent_status,
            "failure_category": self.failure_category.value,
            "steps_taken": self.steps_taken,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_ttft_ms": round(self.avg_ttft_ms, 2) if self.avg_ttft_ms is not None else None,
            "wall_time_s": round(self.wall_time_s, 3),
            "generated_patch_bytes": len(self.generated_patch.encode("utf-8")),
            "failure_detail": self.failure_detail,
            "trajectory_file": self.trajectory_file,
        }


@dataclass
class EvalSummary:
    """Aggregate benchmark metrics across all evaluated tasks."""

    run_id: str
    total_tasks: int
    passed_tasks: int
    pass_rate: float
    avg_steps_all: float
    avg_steps_passed: float | None
    avg_steps_failed: float | None
    p95_steps: int
    total_prompt_tokens: int
    total_completion_tokens: int
    avg_ttft_ms: float | None
    avg_wall_time_s: float
    failure_breakdown: dict[str, int] = field(default_factory=dict)
    results: list[TaskResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize aggregate benchmark metrics and per-task rows to JSON."""
        return {
            "run_id": self.run_id,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "pass_rate": round(self.pass_rate, 4),
            "avg_steps_all": round(self.avg_steps_all, 2),
            "avg_steps_passed": (
                round(self.avg_steps_passed, 2) if self.avg_steps_passed is not None else None
            ),
            "avg_steps_failed": (
                round(self.avg_steps_failed, 2) if self.avg_steps_failed is not None else None
            ),
            "p95_steps": self.p95_steps,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "avg_ttft_ms": round(self.avg_ttft_ms, 2) if self.avg_ttft_ms is not None else None,
            "avg_wall_time_s": round(self.avg_wall_time_s, 3),
            "failure_breakdown": dict(self.failure_breakdown),
            "results": [r.to_dict() for r in self.results],
        }
