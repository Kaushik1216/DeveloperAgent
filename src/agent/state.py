"""Typed agent state, step records, token telemetry, and JSONL serialization."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class AgentStatus(str, Enum):
    """Terminal or active lifecycle state of the ReAct agent."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    MAX_STEPS = "MAX_STEPS"
    STALLED = "STALLED"
    ERROR = "ERROR"
    CANCELLED = "CANCELLED"


@dataclass
class TokenTotals:
    """Cumulative token and latency metrics across an agent trajectory."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    ttft_ms_samples: list[float] = field(default_factory=list)

    def add_turn(
        self,
        usage: dict[str, Any] | None,
        latency_ms: float,
        ttft_ms: float | None = None,
    ) -> None:
        """Accumulate usage and latency metrics from a single LLM response.

        Exists to track total token spend and TTFT across multi-step trajectories.
        """
        u = usage or {}
        prompt = int(u.get("prompt_tokens", 0) or 0)
        completion = int(u.get("completion_tokens", 0) or 0)
        details = u.get("completion_tokens_details") or {}
        reasoning = int(details.get("reasoning_tokens", 0) or 0) if isinstance(details, dict) else 0
        total = int(u.get("total_tokens", prompt + completion) or 0)
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.reasoning_tokens += reasoning
        self.total_tokens += total
        self.total_latency_ms += float(latency_ms)
        # Only record TTFT when streaming/response produced a valid first-token timestamp.
        if ttft_ms is not None:
            self.ttft_ms_samples.append(float(ttft_ms))

    @property
    def avg_ttft_ms(self) -> float | None:
        """Return average time-to-first-token in milliseconds, if recorded."""
        # Return None instead of dividing by zero when no TTFT samples exist.
        if not self.ttft_ms_samples:
            return None
        return sum(self.ttft_ms_samples) / len(self.ttft_ms_samples)

    def to_dict(self) -> dict[str, Any]:
        """Serialize token totals to JSON-compatible dict for telemetry reports."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "avg_ttft_ms": round(self.avg_ttft_ms, 2) if self.avg_ttft_ms is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TokenTotals:
        """Reconstruct ``TokenTotals`` from a serialized state dictionary."""
        return cls(
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            total_tokens=int(data.get("total_tokens", 0)),
            total_latency_ms=float(data.get("total_latency_ms", 0.0)),
        )


@dataclass
class StepRecord:
    """Single recorded step in the ReAct execution trajectory."""

    step_index: int
    action_kind: str
    assistant_content: str = ""
    reasoning_content: str | None = None
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    tool_call_id: str = ""
    observation: str = ""
    tool_success: bool = True
    parse_error: str | None = None
    loop_nudge: str | None = None
    estimated_prompt_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    ttft_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this step to a JSON-compatible dict for trajectory replay."""
        return {
            "step_index": self.step_index,
            "action_kind": self.action_kind,
            "assistant_content": self.assistant_content,
            "reasoning_content": self.reasoning_content,
            "tool_name": self.tool_name,
            "tool_arguments": self.tool_arguments,
            "tool_call_id": self.tool_call_id,
            "observation": self.observation,
            "tool_success": self.tool_success,
            "parse_error": self.parse_error,
            "loop_nudge": self.loop_nudge,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": round(self.latency_ms, 2),
            "ttft_ms": round(self.ttft_ms, 2) if self.ttft_ms is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepRecord:
        """Reconstruct a ``StepRecord`` from a dictionary."""
        return cls(
            step_index=int(data["step_index"]),
            action_kind=str(data["action_kind"]),
            assistant_content=str(data.get("assistant_content", "")),
            reasoning_content=data.get("reasoning_content"),
            tool_name=data.get("tool_name"),
            tool_arguments=dict(data.get("tool_arguments") or {}),
            tool_call_id=str(data.get("tool_call_id", "")),
            observation=str(data.get("observation", "")),
            tool_success=bool(data.get("tool_success", True)),
            parse_error=data.get("parse_error"),
            loop_nudge=data.get("loop_nudge"),
            estimated_prompt_tokens=int(data.get("estimated_prompt_tokens", 0)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            latency_ms=float(data.get("latency_ms", 0.0)),
            ttft_ms=data.get("ttft_ms"),
        )


@dataclass
class AgentState:
    """Explicit serializable state machine for one agent execution run."""

    task_id: str
    user_prompt: str
    max_steps: int = 30
    step_index: int = 0
    consecutive_parse_errors: int = 0
    action_history_hashes: list[str] = field(default_factory=list)
    token_totals: TokenTotals = field(default_factory=TokenTotals)
    status: AgentStatus = AgentStatus.RUNNING
    final_answer: str = ""
    failure_reason: str | None = None
    steps: list[StepRecord] = field(default_factory=list)
    test_observability: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize full agent state and step history to a dictionary."""
        return {
            "task_id": self.task_id,
            "user_prompt": self.user_prompt,
            "max_steps": self.max_steps,
            "step_index": self.step_index,
            "consecutive_parse_errors": self.consecutive_parse_errors,
            "action_history_hashes": list(self.action_history_hashes),
            "token_totals": self.token_totals.to_dict(),
            "status": self.status.value,
            "final_answer": self.final_answer,
            "failure_reason": self.failure_reason,
            "steps": [step.to_dict() for step in self.steps],
            "test_observability": self.test_observability,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentState:
        """Reconstruct ``AgentState`` from a serialized dictionary."""
        return cls(
            task_id=str(data["task_id"]),
            user_prompt=str(data["user_prompt"]),
            max_steps=int(data.get("max_steps", 30)),
            step_index=int(data.get("step_index", 0)),
            consecutive_parse_errors=int(data.get("consecutive_parse_errors", 0)),
            action_history_hashes=list(data.get("action_history_hashes") or []),
            token_totals=TokenTotals.from_dict(data.get("token_totals") or {}),
            status=AgentStatus(data.get("status", AgentStatus.RUNNING.value)),
            final_answer=str(data.get("final_answer", "")),
            failure_reason=data.get("failure_reason"),
            steps=[StepRecord.from_dict(s) for s in (data.get("steps") or [])],
            test_observability=data.get("test_observability"),
        )

    def to_jsonl(self) -> str:
        """Serialize summary metadata plus one JSON line per step for trajectory replay.

        Exists so runs can be inspected and replayed step-by-step offline.
        """
        header = {
            "record_type": "state_summary",
            "task_id": self.task_id,
            "user_prompt": self.user_prompt,
            "max_steps": self.max_steps,
            "step_index": self.step_index,
            "status": self.status.value,
            "final_answer": self.final_answer,
            "failure_reason": self.failure_reason,
            "token_totals": self.token_totals.to_dict(),
        }
        lines = [json.dumps(header, ensure_ascii=False)]
        for step in self.steps:
            payload = {"record_type": "step", **step.to_dict()}
            lines.append(json.dumps(payload, ensure_ascii=False))
        return "\n".join(lines) + "\n"

    def save_jsonl(self, path: str | Path) -> Path:
        """Write JSONL trajectory replay artifact to ``path``."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_jsonl(), encoding="utf-8")
        return target
