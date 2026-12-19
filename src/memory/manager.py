"""Three-tier Memory Manager with stale-read eviction and budget compaction."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from .models import (
    MemoryConfig,
    MemorySnapshot,
    PinnedFacts,
    ProjectedTurn,
    TurnRecord,
)
from .store import TrajectoryStore
from .truncator import ObservationTruncator


class CompactionSummarizer(Protocol):
    """Protocol for optional LLM-backed summarization of evicted history turns."""

    def summarize(self, turns: list[TurnRecord], existing_summary: str) -> str:
        """Summarize older ``turns`` incrementally into concise factual notes."""


class MemoryManager:
    """Manages raw trajectory persistence and bounded three-tier prompt projection.

    Tiers:
        1. **Pinned Facts:** Task prompt, modified/inspected files, recent failures.
        2. **Rolling Turn Buffer:** Recent ``K`` turns with head+tail truncated observations.
        3. **Compacted History:** Deterministic 1-line summaries (or optional LLM
           summary) of turns older than the rolling window, plus stale read eviction.
    """

    def __init__(
        self,
        task_prompt: str,
        config: MemoryConfig | None = None,
        *,
        trajectory_path: str | Path | None = None,
        summarizer: CompactionSummarizer | None = None,
    ) -> None:
        """Initialize raw store, Tier 1 pinned facts, truncator, and optional summarizer."""
        self.config = config if config is not None else MemoryConfig()
        self.store = TrajectoryStore(trajectory_path)
        self.pinned = PinnedFacts(task_prompt=task_prompt)
        self.truncator = ObservationTruncator(
            max_lines=self.config.max_observation_lines,
            max_bytes=self.config.max_observation_bytes,
            head_lines_ratio=self.config.head_lines_ratio,
        )
        self._summarizer = summarizer
        self._effective_window: int = self.config.rolling_window_turns
        self._llm_compacted_upto: int = 0
        self._llm_summary: str = ""
        self._latest_edit_step_by_file: dict[str, int] = {}

    @property
    def effective_window(self) -> int:
        """Current rolling window size (may shrink during budget compaction)."""
        return self._effective_window

    def record_turn(self, turn: TurnRecord) -> None:
        """Persist ``turn`` to the raw store and update Tier 1 pinned facts & edit index.

        Exists as the single write entrypoint keeping raw audit logs and prompt facts in sync.
        """
        self.store.append(turn)
        self._update_pinned_facts(turn)

    def _update_pinned_facts(self, turn: TurnRecord) -> None:
        """Extract inspected/edited file paths and failure notes from a completed turn.

        Exists so Tier 1 retains key repository state even after Tier 2 turns evict.
        """
        meta = turn.metadata or {}
        rel_path = meta.get("path") if isinstance(meta.get("path"), str) else None
        # Fall back to tool argument 'path' if tool metadata did not include a normalized path.
        if not rel_path and isinstance(turn.tool_arguments, dict):
            arg_path = turn.tool_arguments.get("path")
            if isinstance(arg_path, str):
                rel_path = arg_path

        # Track inspected files for successful reads.
        if turn.tool_name == "read_file" and turn.tool_success and rel_path:
            self.pinned.add_inspected_file(rel_path)

        # Track modified files and latest edit step so earlier reads can be marked stale.
        if turn.tool_name in {"edit_file", "write_file"} and turn.tool_success and rel_path:
            self.pinned.add_modified_file(rel_path)
            self._latest_edit_step_by_file[rel_path] = turn.step_index

        # Pin first error line from failed tool or parse-feedback turns into Tier 1.
        if not turn.tool_success:
            first_err = self._extract_first_line(turn.raw_observation)
            label = f"Step {turn.step_index} ({turn.tool_name or 'parse'}): {first_err}"
            self.pinned.add_failure(label, max_items=self.config.max_pinned_failures)

    def build_snapshot(self) -> MemorySnapshot:
        """Project current memory into Tier 1/3 working text and Tier 2 active turns.

        Exists so PromptBuilder consumes a bounded view without mutating raw history.
        """
        records = self.store.all_records()
        total = len(records)
        # Return empty active turns on step 0 before any tool interaction occurs.
        if total == 0:
            return MemorySnapshot(
                working_memory_text=self.pinned.render(),
                active_turns=(),
                total_raw_turns=0,
                compacted_turn_count=0,
            )

        window = max(0, min(self._effective_window, total))
        split_idx = total - window
        # Keep multi-tool steps intact by advancing split_idx past any step straddling the boundary.
        while 0 < split_idx < total and records[split_idx].step_index == records[split_idx - 1].step_index:
            split_idx += 1
        older = list(records[:split_idx])
        recent = list(records[split_idx:])

        working_sections = [self.pinned.render()]
        # Include Tier 3 compacted summary only when turns have aged out of Tier 2.
        if older:
            working_sections.append(self._render_compacted_history(older))

        projected_recent = tuple(self._project_turn(t) for t in recent)
        return MemorySnapshot(
            working_memory_text="\n\n".join(working_sections),
            active_turns=projected_recent,
            total_raw_turns=total,
            compacted_turn_count=len(older),
        )

    def compact_one_step(self) -> bool:
        """Reduce prompt footprint by shrinking Tier 2 window or running optional summarizer.

        Exists so PromptBuilder and ContextOverflow recovery can shed tokens iteratively.
        """
        records = self.store.all_records()
        # First shrink the Tier 2 rolling window toward min_rolling_turns (fast, zero LLM cost).
        if self._effective_window > self.config.min_rolling_turns and len(records) > self.config.min_rolling_turns:
            self._effective_window = max(
                self.config.min_rolling_turns,
                self._effective_window - max(1, self._effective_window // 2),
            )
            return True

        split_idx = max(0, len(records) - self._effective_window)
        # Next invoke optional LLM summarizer on un-summarized older turns if configured.
        if self._summarizer is not None and split_idx > self._llm_compacted_upto:
            to_summarize = list(records[self._llm_compacted_upto : split_idx])
            summary = self._summarizer.summarize(to_summarize, self._llm_summary).strip()
            if summary:
                self._llm_summary = summary
                self._llm_compacted_upto = split_idx
                return True

        # Last resort: shrink Tier 2 down to 1 turn when even min_rolling_turns exceeds budget.
        if self._effective_window > 1 and len(records) > 1:
            self._effective_window = 1
            return True

        return False

    def _project_turn(self, turn: TurnRecord) -> ProjectedTurn:
        """Convert a raw TurnRecord into a prompt-safe ProjectedTurn (stub or truncated).

        Exists to replace stale reads and clamp oversized observations in Tier 2.
        """
        # Replace outdated file dumps with a 1-line stub if the file was modified later.
        if self._is_stale_read(turn):
            rel = self._resolve_turn_path(turn) or "file"
            stub = f"[evicted stale read of {rel}; re-read if needed]"
            return ProjectedTurn(
                step_index=turn.step_index,
                assistant_content=turn.assistant_content,
                tool_call_id=turn.tool_call_id,
                tool_name=turn.tool_name,
                tool_arguments=turn.tool_arguments,
                observation=stub,
                evicted=True,
                is_parse_feedback=turn.is_parse_feedback,
            )

        truncated_obs = self.truncator.truncate(turn.raw_observation)
        return ProjectedTurn(
            step_index=turn.step_index,
            assistant_content=turn.assistant_content,
            tool_call_id=turn.tool_call_id,
            tool_name=turn.tool_name,
            tool_arguments=turn.tool_arguments,
            observation=truncated_obs,
            evicted=False,
            is_parse_feedback=turn.is_parse_feedback,
        )

    def _is_stale_read(self, turn: TurnRecord) -> bool:
        """Return True when a successful read_file precedes a later edit to the same file."""
        # Respect config flag and only evict successful read_file turns.
        if not self.config.evict_stale_reads:
            return False
        if turn.tool_name != "read_file" or not turn.tool_success:
            return False
        rel = self._resolve_turn_path(turn)
        if not rel:
            return False
        edit_step = self._latest_edit_step_by_file.get(rel)
        return edit_step is not None and turn.step_index < edit_step

    @staticmethod
    def _resolve_turn_path(turn: TurnRecord) -> str | None:
        """Extract normalized file path from turn metadata or arguments."""
        # Prefer tool metadata's canonical relative path before falling back to raw arguments.
        if turn.metadata and isinstance(turn.metadata.get("path"), str):
            return turn.metadata["path"]
        if isinstance(turn.tool_arguments, dict):
            path = turn.tool_arguments.get("path")
            if isinstance(path, str):
                return path
        return None

    def _render_compacted_history(self, older: list[TurnRecord]) -> str:
        """Render Tier 3 history combining optional LLM summary and 1-line turn stubs."""
        lines: list[str] = ["Compacted History (older steps):"]
        # Prepend cached LLM summary when older steps were summarized, then list newer tail stubs.
        if self._llm_summary and self._llm_compacted_upto > 0:
            lines.append(f"Summary (steps 1-{self._llm_compacted_upto}): {self._llm_summary}")
            remaining = [t for t in older if t.step_index > self._llm_compacted_upto]
        else:
            remaining = older

        for turn in remaining:
            lines.append(self._summarize_turn_deterministic(turn))
        return "\n".join(lines)

    def _summarize_turn_deterministic(self, turn: TurnRecord) -> str:
        """Compress an aged-out turn into one factual bullet preserving target and status.

        Exists so older steps remain traceable without consuming full observation tokens.
        """
        status = "OK" if turn.tool_success else "ERR"
        # Summarize parser feedback or plain turns without tool names separately.
        if turn.is_parse_feedback or not turn.tool_name:
            snippet = self._extract_first_line(turn.raw_observation, max_len=100)
            return f"- Step {turn.step_index} [feedback/{status}]: {snippet}"

        target = self._format_turn_target(turn)
        # Preserve the first error line on failed tool calls so root causes stay visible.
        if not turn.tool_success:
            err = self._extract_first_line(turn.raw_observation, max_len=100)
            return f"- Step {turn.step_index} [{turn.tool_name} {target} -> {status}]: {err}"

        extra = ""
        meta = turn.metadata if isinstance(turn.metadata, dict) else {}
        # Include concise outcome summaries so compacted history preserves what each tool actually found.
        if turn.tool_name == "run_shell":
            parts: list[str] = []
            code = meta.get("exit_code")
            if code is not None:
                parts.append(f"exit_code={code}")
            body_lines = [
                ln.strip()
                for ln in turn.raw_observation.splitlines()
                if ln.strip() and not ln.strip().startswith("exit_code=")
            ]
            if not body_lines:
                parts.append("empty output")
            elif len(body_lines) == 1:
                snippet = body_lines[0][:60] + ("..." if len(body_lines[0]) > 60 else "")
                parts.append(f"{snippet!r}")
            else:
                parts.append(f"{len(body_lines)} lines")
            if parts:
                extra = f" ({', '.join(parts)})"
        elif turn.tool_name == "search_code":
            matches = meta.get("matches")
            if matches == 0 or "No matches found" in turn.raw_observation:
                extra = " (0 matches)"
            elif isinstance(matches, int):
                trunc_note = ", truncated" if meta.get("truncated") else ""
                extra = f" ({matches} matches{trunc_note})"
        elif turn.tool_name == "read_file":
            start = meta.get("start_line")
            end = meta.get("end_line")
            total = meta.get("total_lines")
            if start is not None and end is not None and total is not None:
                extra = f" (lines {start}-{end}/{total})"
        elif turn.tool_name == "list_dir":
            count = meta.get("count")
            if isinstance(count, int):
                trunc_note = ", truncated" if meta.get("truncated") else ""
                extra = f" ({count} entries{trunc_note})"
        return f"- Step {turn.step_index} [{turn.tool_name} {target} -> {status}{extra}]"

    @staticmethod
    def _format_turn_target(turn: TurnRecord) -> str:
        """Extract the concise primary target (search pattern+path, command, or file path)."""
        args = turn.tool_arguments or {}
        # Check search pattern before path because search_code provides both pattern and path.
        if "pattern" in args:
            pat = repr(str(args["pattern"])[:40])
            scope = str(args.get("path", "."))
            glob_arg = args.get("glob")
            glob_suffix = f" glob={glob_arg!r}" if glob_arg else ""
            return f"{pat} in {scope}{glob_suffix}"
        if "path" in args:
            path = str(args["path"])
            if "start_line" in args and "end_line" in args and args["end_line"] is not None:
                return f"{path}:{args['start_line']}-{args['end_line']}"
            return path
        if "command" in args:
            cmd = str(args["command"]).replace("\n", " ").strip()
            return repr(cmd[:60] + ("..." if len(cmd) > 60 else ""))
        return ""

    @staticmethod
    def _extract_first_line(text: str, max_len: int = 120) -> str:
        """Return the first non-empty line of ``text`` clamped to ``max_len`` characters."""
        for line in text.splitlines():
            stripped = line.strip()
            # Return the first meaningful line encountered.
            if stripped:
                return stripped[:max_len] + ("..." if len(stripped) > max_len else "")
        return "(empty)"
