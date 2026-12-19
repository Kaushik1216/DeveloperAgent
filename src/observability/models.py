"""Typed observability trace models capturing full per-step agent internals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class PromptTrace:
    """Exact LLM prompt payload and budget telemetry sent for one step.

    Exists so operators can inspect every message, tool schema, and compaction count.
    """

    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] | None = None
    estimated_tokens: int = 0
    input_budget: int = 0
    compactions_triggered: int = 0
    within_budget: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Serialize prompt trace to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class MemoryTrace:
    """Snapshot of the three-tier memory state before or after a step executes.

    Exists so debugging shows pinned facts, active rolling turns, and compacted history.
    """

    working_memory_text: str = ""
    active_turns: list[dict[str, Any]] = field(default_factory=list)
    total_raw_turns: int = 0
    compacted_turn_count: int = 0
    modified_files: list[str] = field(default_factory=list)
    inspected_files: list[str] = field(default_factory=list)
    recent_failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize memory trace to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LLMResponseTrace:
    """Raw model output, reasoning trace, tool calls, and latency metrics for one turn.

    Exists to surface thinking tokens, TTFT, and token usage per step in the portal.
    """

    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    latency_ms: float = 0.0
    ttft_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize LLM response trace to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ToolExecutionTrace:
    """Single tool dispatch record including loop-guard check and raw execution output.

    Exists so each tool call's arguments, output, error, and timing are inspectable.
    """

    tool_name: str
    tool_call_id: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    output: str = ""
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0
    loop_decision: str = "ok"
    loop_nudge: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize tool execution trace to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class StepTraceEvent:
    """Complete per-step observability record persisted as ``step_XXXX.json`` on disk.

    Exists to unify prompt, memory before/after, LLM response, and tool executions per step.
    """

    job_id: str
    task_id: str
    step_index: int
    action_kind: str
    status: str
    prompt: PromptTrace
    memory_before: MemoryTrace
    memory_after: MemoryTrace
    llm_response: LLMResponseTrace
    tool_executions: list[ToolExecutionTrace] = field(default_factory=list)
    execution_mode: str = "single"
    batch_duration_ms: float = 0.0
    parse_error: str | None = None
    token_totals: dict[str, Any] = field(default_factory=dict)
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete step trace into a JSON-compatible dictionary."""
        return {
            "job_id": self.job_id,
            "task_id": self.task_id,
            "step_index": self.step_index,
            "timestamp_utc": self.timestamp_utc,
            "action_kind": self.action_kind,
            "status": self.status,
            "execution_mode": self.execution_mode,
            "batch_duration_ms": self.batch_duration_ms,
            "parse_error": self.parse_error,
            "token_totals": dict(self.token_totals),
            "prompt": self.prompt.to_dict(),
            "memory_before": self.memory_before.to_dict(),
            "memory_after": self.memory_after.to_dict(),
            "llm_response": self.llm_response.to_dict(),
            "tool_executions": [t.to_dict() for t in self.tool_executions],
        }
