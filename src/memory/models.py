"""Typed data models and configuration for the three-tier memory subsystem."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MemoryConfig:
    """Configuration controlling observation truncation and three-tier compaction.

    Attributes:
        rolling_window_turns: Number of most recent turns kept at full fidelity in Tier 2.
        min_rolling_turns: Lower bound when shrinking Tier 2 under severe budget pressure.
        max_observation_lines: Line cap applied to a single tool observation in prompt view.
        max_observation_bytes: Byte cap applied to a single tool observation in prompt view.
        head_lines_ratio: Fraction of ``max_observation_lines`` allocated to the head slice.
        evict_stale_reads: Replace superseded ``read_file`` observations after file edits.
        max_pinned_failures: Maximum recent failure snippets retained in Tier 1.
    """

    rolling_window_turns: int = 24
    min_rolling_turns: int = 2
    max_observation_lines: int = 160
    max_observation_bytes: int = 12_000
    head_lines_ratio: float = 0.45
    evict_stale_reads: bool = True
    max_pinned_failures: int = 5


@dataclass
class TurnRecord:
    """Immutable-semantics record of one ReAct turn stored in the raw trajectory.

    Attributes:
        step_index: 1-based step counter.
        assistant_content: Visible assistant message text (if any).
        reasoning_content: Model thinking/reasoning trace (stored raw, excluded from prompt replay).
        tool_call_id: Native tool-call ID (if applicable).
        tool_name: Tool invoked in this turn (or ``None`` for non-tool turns).
        tool_arguments: Validated or raw argument dict for the tool call.
        raw_observation: Full, untruncated observation text persisted for audit/eval.
        tool_success: Whether tool execution succeeded.
        metadata: Tool result metadata (``path``, ``exit_code``, ``modified``, etc.).
        is_parse_feedback: True when this turn represents a parser self-correction nudge.
    """

    step_index: int
    assistant_content: str = ""
    reasoning_content: str | None = None
    tool_call_id: str = ""
    tool_name: str | None = None
    tool_arguments: dict[str, Any] = field(default_factory=dict)
    raw_observation: str = ""
    tool_success: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)
    is_parse_feedback: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this raw turn to a JSON-compatible dictionary for JSONL audit logs."""
        return {
            "step_index": self.step_index,
            "assistant_content": self.assistant_content,
            "reasoning_content": self.reasoning_content,
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "tool_arguments": self.tool_arguments,
            "raw_observation": self.raw_observation,
            "tool_success": self.tool_success,
            "metadata": self.metadata,
            "is_parse_feedback": self.is_parse_feedback,
        }


@dataclass
class PinnedFacts:
    """Tier 1 memory: high-signal facts that are never evicted across the run.

    Attributes:
        task_prompt: Original task specification given to the agent.
        modified_files: Unique repository-relative paths edited or written, in order.
        inspected_files: Unique repository-relative paths read, in order.
        recent_failures: Concise recent error/test-failure summaries.
        notes: Optional verified constraints or user/agent notes.
    """

    task_prompt: str
    modified_files: list[str] = field(default_factory=list)
    inspected_files: list[str] = field(default_factory=list)
    recent_failures: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def add_modified_file(self, path: str) -> None:
        """Record a modified file path once so Tier 1 always remembers edited targets."""
        # Deduplicate while preserving insertion order so working memory stays compact.
        if path and path not in self.modified_files:
            self.modified_files.append(path)

    def add_inspected_file(self, path: str) -> None:
        """Record a read file path once so the agent avoids redundant re-discovery."""
        # Skip empty strings and already-recorded paths.
        if path and path not in self.inspected_files:
            self.inspected_files.append(path)

    def add_failure(self, summary: str, *, max_items: int = 5) -> None:
        """Append a concise failure note, keeping only the latest ``max_items``.

        Exists so key error context survives even after older turns are compacted.
        """
        cleaned = summary.strip()
        # Ignore blank failure messages.
        if not cleaned:
            return
        # Move duplicate failure summaries to the end so recency ordering stays accurate.
        if cleaned in self.recent_failures:
            self.recent_failures.remove(cleaned)
        self.recent_failures.append(cleaned)
        # Drop oldest failures beyond max_items to keep Tier 1 bounded.
        if len(self.recent_failures) > max_items:
            del self.recent_failures[:-max_items]

    def render(self) -> str:
        """Render Tier 1 pinned facts into a compact working-memory block for prompts."""
        lines: list[str] = ["Pinned Facts:"]
        lines.append(
            f"- Modified files: {', '.join(self.modified_files) if self.modified_files else '(none yet)'}"
        )
        lines.append(
            f"- Inspected files: {', '.join(self.inspected_files[-12:]) if self.inspected_files else '(none yet)'}"
        )
        # Emit failure and note sections only when non-empty to save prompt tokens.
        if self.recent_failures:
            lines.append("- Recent errors/failures:")
            for item in self.recent_failures:
                lines.append(f"  * {item}")
        if self.notes:
            lines.append("- Verified constraints:")
            for note in self.notes:
                lines.append(f"  * {note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class ProjectedTurn:
    """Prompt-view projection of a single turn after truncation/eviction."""

    step_index: int
    assistant_content: str
    tool_call_id: str
    tool_name: str | None
    tool_arguments: dict[str, Any]
    observation: str
    evicted: bool = False
    is_parse_feedback: bool = False


@dataclass(frozen=True)
class MemorySnapshot:
    """Bounded prompt view produced by ``MemoryManager`` for ``PromptBuilder``."""

    working_memory_text: str
    active_turns: tuple[ProjectedTurn, ...]
    total_raw_turns: int
    compacted_turn_count: int
