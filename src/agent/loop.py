"""Core ReAct execution engine (Think -> Parse -> Guard -> Act -> Observe)."""

from __future__ import annotations

import inspect
import re
import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from src.memory.manager import MemoryManager
from src.memory.models import MemoryConfig, TurnRecord
from src.observability.models import (
    LLMResponseTrace,
    MemoryTrace,
    PromptTrace,
    StepTraceEvent,
    ToolExecutionTrace,
)
from src.observability.sink import StepTraceSink
from src.prompt.builder import BuiltPrompt, PromptBuilder, PromptConfig
from src.prompt.snapshot import EnvironmentSnapshotBuilder
from src.tools.registry import ToolRegistry

from .guard import LoopDecision, LoopDetector, LoopGuardConfig
from .parser import ActionKind, ActionParser, LLMResponseLike, ParsedAction
from .state import AgentState, AgentStatus, StepRecord


class LLMClientProtocol(Protocol):
    """Dependency-inverted interface satisfied by ``RemoteLLMClient`` and test doubles."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
    ) -> LLMResponseLike:
        """Execute one chat completion turn and return a normalized response."""


@dataclass(frozen=True)
class AgentConfig:
    """Configuration parameters for ``ReactAgent`` execution bounds."""

    max_steps: int = 30
    max_consecutive_parse_errors: int = 3
    max_tool_calls_per_step: int = 8
    parallel_read_tools: bool = True
    require_verification_before_finish: bool = False
    max_verification_nudges: int = 3
    verification_gate_min_remaining_steps: int = 1
    run_baseline_before_loop: bool = False
    run_full_test_suite_on_finish: bool = False
    max_full_suite_retries: int = 3
    full_test_command: str | None = None
    full_test_timeout_s: int = 120
    test_artifacts_dir: str | Path | None = None
    loop_guard: LoopGuardConfig = field(default_factory=LoopGuardConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)


_TEST_CMD_RE = re.compile(r"\b(?:pytest|unittest|tox|nox|python3?)\b", re.IGNORECASE)
_PYTEST_OR_RUNNER_RE = re.compile(r"\b(?:pytest|unittest|tox|nox)\b", re.IGNORECASE)
_PYTEST_SUMMARY_LINE_RE = re.compile(r"^(FAILED|ERROR)\s+(\S+)", re.MULTILINE)
_PYTEST_COUNT_LINE_RE = re.compile(r"\b(?:\d+\s+(?:passed|failed|error|errors|skipped|xfailed))\b", re.IGNORECASE)
_PYTEST_COUNT_ITEM_RE = re.compile(r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)", re.IGNORECASE)
_RM_CMD_RE = re.compile(r"\brm\s+(?:-[a-zA-Z]+\s+)*(.+)")
_PY_REMOVE_RE = re.compile(r"(?:os\.remove|os\.unlink)\(\s*['\"]([^'\"]+)['\"]\s*\)")


def _extract_pytest_failures(output: str) -> set[str]:
    """Extract unique failing/erroring pytest node IDs from ``short test summary info``."""
    marker = "short test summary info"
    section = output.split(marker, 1)[1] if marker in output else output
    return {f"{m.group(1)} {m.group(2)}" for m in _PYTEST_SUMMARY_LINE_RE.finditer(section)}


def _parse_pytest_counts(summary_line: str) -> dict[str, int]:
    """Parse structured test counts from pytest's summary line."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0, "xpassed": 0}
    for num, label in _PYTEST_COUNT_ITEM_RE.findall(summary_line or ""):
        key = label.lower()
        if key == "error":
            key = "errors"
        if key in counts:
            counts[key] = int(num)
    return counts


def _build_test_report(
    *,
    phase: str,
    command: str,
    exit_code: int | None,
    timed_out: bool,
    duration_ms: float,
    output: str,
) -> dict[str, Any]:
    """Construct a structured, JSON-serializable baseline/post test suite report."""
    summary = _extract_pytest_counts_line(output) or (
        f"timed out" if timed_out else f"exit_code={exit_code}"
    )
    counts = _parse_pytest_counts(summary)
    all_bad = sorted(_extract_pytest_failures(output))
    failed_tests = [x[7:] for x in all_bad if x.startswith("FAILED ")]
    error_tests = [x[6:] for x in all_bad if x.startswith("ERROR ")]
    return {
        "phase": phase,
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_ms": round(duration_ms, 2),
        "summary": summary,
        "counts": counts,
        "failed_count": len(failed_tests),
        "error_count": len(error_tests),
        "total_not_passed": len(all_bad),
        "failed_tests": failed_tests,
        "error_tests": error_tests,
        "not_passed_entries": all_bad,
        "output_tail": output[-8000:],
    }


def _build_test_observability(
    baseline: dict[str, Any] | None,
    post: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute before/after/regression/fixed observability payload for ``task.json``."""
    base_set = set(baseline.get("not_passed_entries") or []) if baseline else set()
    post_set = set(post.get("not_passed_entries") or []) if post else set()

    def _compact(rep: dict[str, Any] | None) -> dict[str, Any] | None:
        if rep is None:
            return None
        return {
            "summary": rep["summary"],
            "counts": rep["counts"],
            "failed_count": rep["failed_count"],
            "error_count": rep["error_count"],
            "total_not_passed": rep["total_not_passed"],
            "duration_ms": rep["duration_ms"],
            "exit_code": rep["exit_code"],
            "failed_tests": rep["failed_tests"],
            "error_tests": rep["error_tests"],
        }

    diff: dict[str, Any] | None = None
    if baseline is not None and post is not None:
        new_regs = sorted(post_set - base_set)
        still_failing = sorted(post_set & base_set)
        fixed = sorted(base_set - post_set)
        diff = {
            "new_regressions_count": len(new_regs),
            "new_regressions": new_regs,
            "still_failing_count": len(still_failing),
            "still_failing": still_failing,
            "fixed_count": len(fixed),
            "fixed_tests": fixed,
            "delta_not_passed": len(post_set) - len(base_set),
        }

    return {
        "baseline": _compact(baseline),
        "post": _compact(post),
        "diff": diff,
        "artifacts": {
            "baseline_file": "baseline_tests.json" if baseline is not None else None,
            "post_file": "post_tests.json" if post is not None else None,
        },
    }


def _extract_pytest_counts_line(output: str) -> str:
    """Return the final pytest counts summary line (e.g. '30 failed, 2531 passed ...')."""
    for line in reversed(output.splitlines()):
        stripped = line.strip().strip("=").strip()
        if stripped and _PYTEST_COUNT_LINE_RE.search(stripped):
            return stripped
    return ""


def _build_regression_excerpt(output: str, regressions: list[str], *, max_chars: int = 4500) -> str:
    """Extract concise failure details matching ``regressions`` plus pytest summary tail."""
    lines = output.splitlines()
    picked: list[str] = []
    reg_nodes = [r.split(" ", 1)[1] if " " in r else r for r in regressions[:25]]
    reg_files = [n.split("::", 1)[0] for n in reg_nodes]
    for ln in lines:
        if any(node in ln for node in reg_nodes) or any(f in ln for f in reg_files):
            picked.append(ln)
            if len(picked) >= 60:
                break
    parts: list[str] = []
    if regressions:
        shown = "\n".join(f"  - {r}" for r in regressions[:40])
        more = f"\n  ... (+{len(regressions) - 40} more)" if len(regressions) > 40 else ""
        parts.append(f"New regressions ({len(regressions)}):\n{shown}{more}")
    if picked:
        parts.append("Matching failure lines:\n" + "\n".join(picked))
    counts = _extract_pytest_counts_line(output)
    if counts:
        parts.append(f"Summary: {counts}")
    body = "\n\n".join(parts) if parts else output[-max_chars:]
    return body[:max_chars]


def _norm_rel_path(raw: str) -> str:
    """Normalize a workspace-relative path for consistent set membership checks."""
    return raw.replace("\\", "/").lstrip("./").rstrip("/")


def _is_verification_command(command: str) -> bool:
    """Return True when a shell command runs pytest/python tests or checks."""
    return bool(_TEST_CMD_RE.search(command or ""))


def _is_root_scratch_test_file(rel_path: str) -> bool:
    """Identify ad-hoc root-level scratch scripts like ``test_foo.py``."""
    norm = _norm_rel_path(rel_path)
    if "/" in norm or not norm.endswith(".py"):
        return False
    return norm.startswith("test_") or norm.endswith("_test.py")


def _command_targets_existing_tests(command: str, created_files: set[str]) -> bool:
    """Return True when ``command`` runs at least one pre-existing repo test target.

    Prevents the agent from satisfying the Verification Gate solely by writing and
    passing its own new test file or an inline ``python3 -c`` snippet.
    """
    cmd = (command or "").strip()
    if not cmd:
        return False
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return False

    # Reject inline snippets such as `python3 -c "..."`.
    if "-c" in tokens and any(t.lower().endswith(("python", "python3", "python.exe")) for t in tokens[:3]):
        return False

    # Split shell compound commands and evaluate if any segment runs existing tests.
    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in {"&&", "||", ";", "|"}:
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)

    norm_created = {_norm_rel_path(p) for p in created_files}

    for seg in segments:
        if not seg:
            continue
        seg_str = " ".join(seg)
        if not _PYTEST_OR_RUNNER_RE.search(seg_str):
            # Allow standalone `python test_existing.py` only when the file was not created by the agent.
            for tok in seg[1:]:
                if tok.startswith("-"):
                    continue
                target = _norm_rel_path(tok.split("::", 1)[0])
                base = target.rsplit("/", 1)[-1]
                if target.endswith(".py") and (
                    base.startswith("test_") or base.endswith("_test.py") or target.startswith("tests/")
                ):
                    if target not in norm_created:
                        return True
            continue

        # Locate runner token (`pytest`, `tox`, `nox`, or `unittest`).
        runner_idx = -1
        runner_name = ""
        for i, tok in enumerate(seg):
            low = tok.lower().rsplit("/", 1)[-1]
            if low in {"pytest", "pytest.exe", "tox", "nox", "unittest"}:
                runner_idx = i
                runner_name = low
                break
        if runner_name in {"tox", "nox"}:
            return True

        # Extract positional test targets after runner token (skip flags and flag values).
        skip_next = False
        targets: list[str] = []
        for tok in seg[runner_idx + 1 :]:
            if skip_next:
                skip_next = False
                continue
            if tok in {"-k", "-m", "-W", "-p", "-o", "-c", "--maxfail", "--ignore", "--deselect", "--rootdir", "--timeout"}:
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            if tok == "discover":
                continue
            targets.append(_norm_rel_path(tok.split("::", 1)[0]))

        # Unscoped `pytest` / `pytest -q` runs the pre-existing test suite.
        if not targets:
            return True

        if any(t not in norm_created for t in targets):
            return True

    return False


def _is_context_overflow_error(exc: Exception) -> bool:
    """Identify context-overflow exceptions without hard-coupling src/agent to src/llm."""
    return type(exc).__name__ == "ContextOverflowError" or "context overflow" in str(exc).lower()


class ReactAgent:
    """Zero-framework Think -> Act -> Observe developer agent state machine.

    Orchestrates ``PromptBuilder``, ``LLMClientProtocol``, ``ActionParser``,
    ``LoopDetector``, ``ToolRegistry``, and ``MemoryManager`` with deterministic
    budgets and full trajectory capture.
    """

    def __init__(
        self,
        *,
        llm_client: LLMClientProtocol,
        registry: ToolRegistry,
        workspace_root: str | Path,
        config: AgentConfig | None = None,
        prompt_builder: PromptBuilder | None = None,
        on_step: Callable[[StepRecord], None] | None = None,
        trace_sink: StepTraceSink | None = None,
    ) -> None:
        """Wire dependencies into ReactAgent, building an initial PromptBuilder if omitted.

        Exists to support dependency injection for both production CLI/eval and mock tests.
        """
        self.llm_client = llm_client
        self.registry = registry
        self.workspace_root = Path(workspace_root).resolve()
        self.config = config if config is not None else AgentConfig()
        self.parser = ActionParser(self.registry)
        self.loop_detector = LoopDetector(self.config.loop_guard)
        self.on_step = on_step
        self.trace_sink = trace_sink
        self._action_hash_targets: dict[str, tuple[str, str | None]] = {}
        self._last_edit_step = 0
        self._last_test_pass_step = 0
        self._last_existing_test_pass_step = 0
        self._last_test_fail_step = 0
        self._created_files: set[str] = set()
        self._created_scratch_files: set[str] = set()
        self._verification_nudges_used = 0
        self._baseline_captured = False
        self._baseline_failed_tests: set[str] = set()
        self._baseline_summary: str = ""
        self._baseline_report: dict[str, Any] | None = None
        self._post_report: dict[str, Any] | None = None
        self._full_suite_retries_used = 0
        self._last_full_suite_pass_step = 0
        # Detect whether the injected LLM client accepts optional parallel_tool_calls without breaking mocks.
        sig_params = inspect.signature(self.llm_client.chat).parameters
        self._supports_parallel_tool_calls = "parallel_tool_calls" in sig_params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
        )

        # Reuse injected PromptBuilder (e.g. custom TokenEstimator) or build default from repo snapshot.
        if prompt_builder is not None:
            self.prompt_builder = prompt_builder
        else:
            snapshot = EnvironmentSnapshotBuilder().build(self.workspace_root)
            self.prompt_builder = PromptBuilder(
                registry=self.registry,
                env_snapshot=snapshot,
                config=self.config.prompt,
            )

    def run(
        self,
        task_prompt: str,
        *,
        task_id: str = "adhoc-task",
        job_id: str = "adhoc-job",
        trajectory_path: str | Path | None = None,
        memory: MemoryManager | None = None,
        trace_sink: StepTraceSink | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AgentState:
        """Execute the Think -> Parse -> Guard -> Act -> Observe loop until terminal state.

        Exists as the main state-machine driver enforcing step, parse, and stall bounds.
        """
        active_sink = trace_sink if trace_sink is not None else self.trace_sink
        self._action_hash_targets = {}
        self._last_edit_step = 0
        self._last_test_pass_step = 0
        self._last_existing_test_pass_step = 0
        self._last_test_fail_step = 0
        self._created_files = set()
        self._created_scratch_files = set()
        self._verification_nudges_used = 0
        self._baseline_captured = False
        self._baseline_failed_tests = set()
        self._baseline_summary = ""
        self._baseline_report = None
        self._post_report = None
        self._full_suite_retries_used = 0
        self._last_full_suite_pass_step = 0
        state = AgentState(
            task_id=task_id,
            user_prompt=task_prompt,
            max_steps=self.config.max_steps,
        )
        # Use caller-provided MemoryManager or create one backed by optional JSONL path.
        mem = (
            memory
            if memory is not None
            else MemoryManager(
                task_prompt=task_prompt,
                config=self.config.memory,
                trajectory_path=trajectory_path,
            )
        )
        # Explicitly run the complete repository test suite before the agent loop starts when enabled.
        if self.config.run_baseline_before_loop and not self._baseline_captured:
            self._capture_baseline_test_suite(mem=mem, state=state)

        while state.status == AgentStatus.RUNNING:
            if cancel_event is not None and cancel_event.is_set():
                state.status = AgentStatus.CANCELLED
                state.failure_reason = "Stopped by user."
                break
            # Enforce hard upper step bound to cap remote GPU inference time and cost.
            if state.step_index >= state.max_steps:
                state.status = AgentStatus.MAX_STEPS
                state.failure_reason = f"Reached max_steps limit ({state.max_steps})."
                break

            built = self.prompt_builder.build(
                task_prompt=task_prompt,
                memory=mem,
                step_index=state.step_index,
                max_steps=state.max_steps,
            )

            # Capture memory snapshot only when observability sink is attached.
            mem_before = self._capture_memory_trace(mem) if active_sink is not None else None

            response, effective_built, llm_err = self._call_llm_with_overflow_recovery(
                built,
                task_prompt=task_prompt,
                memory=mem,
                step_index=state.step_index,
                max_steps=state.max_steps,
            )
            if cancel_event is not None and cancel_event.is_set():
                state.status = AgentStatus.CANCELLED
                state.failure_reason = "Stopped by user."
                break
            # Halt cleanly as ERROR if remote LLM failed or remained over context after compaction.
            if llm_err is not None:
                state.status = AgentStatus.ERROR
                state.failure_reason = llm_err
                # Emit an observability error step so failed LLM calls remain visible in UI/disk.
                if active_sink is not None and mem_before is not None:
                    mem_after = self._capture_memory_trace(mem)
                    active_sink.emit_step(
                        StepTraceEvent(
                            job_id=job_id,
                            task_id=task_id,
                            step_index=state.step_index + 1,
                            action_kind="llm_error",
                            status=state.status.value,
                            prompt=self._capture_prompt_trace(effective_built),
                            memory_before=mem_before,
                            memory_after=mem_after,
                            llm_response=LLMResponseTrace(),
                            parse_error=llm_err,
                            token_totals=state.token_totals.to_dict(),
                        )
                    )
                break
            assert response is not None

            state.step_index += 1
            state.token_totals.add_turn(response.usage, response.latency_ms, response.ttft_ms)

            parsed = self.parser.parse(response)
            tool_traces, execution_mode, batch_duration_ms = self._handle_parsed_action(
                state=state,
                mem=mem,
                parsed=parsed,
                response=response,
                estimated_prompt_tokens=effective_built.estimated_tokens,
            )
            # Emit full step observability snapshot when sink is configured.
            if active_sink is not None and mem_before is not None:
                mem_after = self._capture_memory_trace(mem)
                if state.status == AgentStatus.STALLED:
                    emitted_kind = "stall"
                elif parsed.kind == ActionKind.FINAL_ANSWER and state.status == AgentStatus.RUNNING:
                    emitted_kind = (
                        "full_test_suite"
                        if any(t.tool_name == "full_test_suite" for t in tool_traces)
                        else "verification_gate"
                    )
                else:
                    emitted_kind = parsed.kind.value
                active_sink.emit_step(
                    StepTraceEvent(
                        job_id=job_id,
                        task_id=task_id,
                        step_index=state.step_index,
                        action_kind=emitted_kind,
                        status=state.status.value,
                        execution_mode=execution_mode,
                        batch_duration_ms=batch_duration_ms,
                        prompt=self._capture_prompt_trace(effective_built),
                        memory_before=mem_before,
                        memory_after=mem_after,
                        llm_response=self._capture_llm_response_trace(response),
                        tool_executions=tool_traces,
                        parse_error=parsed.error_message if parsed.kind == ActionKind.PARSE_ERROR else None,
                        token_totals=state.token_totals.to_dict(),
                    )
                )

        return state

    def _call_llm_with_overflow_recovery(
        self,
        built: BuiltPrompt,
        *,
        task_prompt: str,
        memory: MemoryManager,
        step_index: int,
        max_steps: int,
    ) -> tuple[LLMResponseLike | None, BuiltPrompt, str | None]:
        """Call the LLM and retry iteratively with tighter compaction on ContextOverflowError.

        Exists as a safety net when dense code/grep outputs push BPE tokens above heuristic budgets.
        """
        current = built
        max_overflow_retries = 4
        chat_kwargs: dict[str, Any] = {}
        if self._supports_parallel_tool_calls and current.tools:
            chat_kwargs["parallel_tool_calls"] = self.config.max_tool_calls_per_step > 1
        for attempt in range(max_overflow_retries + 1):
            try:
                resp = self.llm_client.chat(messages=current.messages, tools=current.tools, **chat_kwargs)
                return resp, current, None
            except Exception as exc:
                # Compact progressively across multiple rounds if one halving step still overflows.
                if _is_context_overflow_error(exc) and attempt < max_overflow_retries and memory.compact_one_step():
                    current = self.prompt_builder.build(
                        task_prompt=task_prompt,
                        memory=memory,
                        step_index=step_index,
                        max_steps=max_steps,
                    )
                    continue
                if attempt > 0 and _is_context_overflow_error(exc):
                    return None, current, f"LLM call failed after compaction: {type(exc).__name__}: {exc}"
                return None, current, f"LLM call failed: {type(exc).__name__}: {exc}"
        return None, current, "LLM call failed after overflow recovery retries."

    def _is_read_only_call(self, tool_name: str) -> bool:
        """Return True when ``tool_name`` is registered as strictly read-only and non-mutating."""
        tool = self.registry.get(tool_name)
        return tool is not None and tool.spec.is_read_only and not tool.spec.is_mutating

    def _handle_parsed_action(
        self,
        *,
        state: AgentState,
        mem: MemoryManager,
        parsed: ParsedAction,
        response: LLMResponseLike,
        estimated_prompt_tokens: int,
    ) -> tuple[list[ToolExecutionTrace], str, float]:
        """Apply parsed final answer, parse-error feedback, or guarded multi-tool execution.

        Exists to isolate state-transition branching and parallel read batching from the outer loop.
        """
        usage = response.usage or {}
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)
        tool_traces: list[ToolExecutionTrace] = []

        # Final answer completes the run only after verification gate passes (when enabled).
        if parsed.kind == ActionKind.FINAL_ANSWER:
            nudge_reason = self._check_verification_gate(state)
            if nudge_reason is not None:
                self._verification_nudges_used += 1
                mem.record_turn(
                    TurnRecord(
                        step_index=state.step_index,
                        assistant_content=parsed.final_answer,
                        reasoning_content=response.reasoning_content,
                        raw_observation=nudge_reason,
                        tool_success=False,
                        is_parse_feedback=True,
                    )
                )
                step = StepRecord(
                    step_index=state.step_index,
                    action_kind=ActionKind.PARSE_ERROR.value,
                    assistant_content=parsed.final_answer,
                    reasoning_content=response.reasoning_content,
                    observation=nudge_reason,
                    tool_success=False,
                    parse_error=nudge_reason,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    latency_ms=response.latency_ms,
                    ttft_ms=response.ttft_ms,
                )
                state.steps.append(step)
                self._emit_step(step)
                return tool_traces, "single", 0.0

            # Explicit post-task full-repository regression test suite with self-correction loop.
            suite_trace, suite_feedback = self._maybe_run_full_suite_gate(state)
            if suite_trace is not None:
                tool_traces.append(suite_trace)
            if suite_feedback is not None:
                self._full_suite_retries_used += 1
                mem.record_turn(
                    TurnRecord(
                        step_index=state.step_index,
                        assistant_content=parsed.final_answer,
                        reasoning_content=response.reasoning_content,
                        raw_observation=suite_feedback,
                        tool_success=False,
                        is_parse_feedback=True,
                    )
                )
                step = StepRecord(
                    step_index=state.step_index,
                    action_kind="full_test_suite",
                    assistant_content=parsed.final_answer,
                    reasoning_content=response.reasoning_content,
                    observation=suite_feedback,
                    tool_success=False,
                    parse_error=suite_feedback[:300],
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    latency_ms=response.latency_ms,
                    ttft_ms=response.ttft_ms,
                )
                state.steps.append(step)
                self._emit_step(step)
                return tool_traces, "single", suite_trace.duration_ms if suite_trace else 0.0

            mem.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=parsed.final_answer,
                    reasoning_content=response.reasoning_content,
                    tool_name=None,
                    tool_success=True,
                )
            )
            step = StepRecord(
                step_index=state.step_index,
                action_kind=ActionKind.FINAL_ANSWER.value,
                assistant_content=parsed.final_answer,
                reasoning_content=response.reasoning_content,
                estimated_prompt_tokens=estimated_prompt_tokens,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=response.latency_ms,
                ttft_ms=response.ttft_ms,
            )
            state.steps.append(step)
            self._emit_step(step)
            state.status = AgentStatus.COMPLETED
            state.final_answer = parsed.final_answer
            return tool_traces, "single", 0.0

        # Feed malformed-output diagnostics back to memory up to max_consecutive_parse_errors.
        if parsed.kind == ActionKind.PARSE_ERROR:
            state.consecutive_parse_errors += 1
            mem.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=parsed.assistant_content,
                    reasoning_content=response.reasoning_content,
                    raw_observation=parsed.error_message,
                    tool_success=False,
                    is_parse_feedback=True,
                )
            )
            step = StepRecord(
                step_index=state.step_index,
                action_kind=ActionKind.PARSE_ERROR.value,
                assistant_content=parsed.assistant_content,
                reasoning_content=response.reasoning_content,
                observation=parsed.error_message,
                tool_success=False,
                parse_error=parsed.error_message,
                estimated_prompt_tokens=estimated_prompt_tokens,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=response.latency_ms,
                ttft_ms=response.ttft_ms,
            )
            state.steps.append(step)
            self._emit_step(step)
            # Abort if the model repeatedly fails syntax/schema formatting without recovering.
            if state.consecutive_parse_errors >= self.config.max_consecutive_parse_errors:
                state.status = AgentStatus.ERROR
                state.failure_reason = (
                    f"Aborted after {state.consecutive_parse_errors} consecutive parse errors: "
                    f"{parsed.error_message}"
                )
            return tool_traces, "single", 0.0

        # Reset parse-error counter as soon as the model emits valid tool call(s).
        state.consecutive_parse_errors = 0
        limit = max(1, int(self.config.max_tool_calls_per_step))
        allowed_calls = parsed.tool_calls[:limit]
        overflow_calls = parsed.tool_calls[limit:]

        # Check LoopDetector sequentially across the batch before dispatching any tool calls.
        guarded_calls = []
        for call in allowed_calls:
            guard = self.loop_detector.check_and_record(
                state.action_history_hashes,
                call.name,
                call.arguments,
            )
            arg_path = call.arguments.get("path") if isinstance(call.arguments, dict) else None
            self._action_hash_targets[guard.action_hash] = (
                call.name,
                arg_path if isinstance(arg_path, str) else None,
            )
            if guard.decision == LoopDecision.STALL:
                step = StepRecord(
                    step_index=state.step_index,
                    action_kind="stall",
                    assistant_content=parsed.assistant_content,
                    reasoning_content=response.reasoning_content,
                    tool_name=call.name,
                    tool_arguments=call.arguments,
                    tool_call_id=call.id,
                    observation=guard.message,
                    tool_success=False,
                    loop_nudge=guard.message,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    latency_ms=response.latency_ms,
                    ttft_ms=response.ttft_ms,
                )
                state.steps.append(step)
                self._emit_step(step)
                tool_traces.append(
                    ToolExecutionTrace(
                        tool_name=call.name,
                        tool_call_id=call.id,
                        arguments=dict(call.arguments),
                        success=False,
                        output="",
                        error=guard.message,
                        loop_decision=guard.decision.value,
                        loop_nudge=guard.message,
                    )
                )
                state.status = AgentStatus.STALLED
                state.failure_reason = guard.message
                return tool_traces, "single", 0.0
            guarded_calls.append((call, guard))

        # Execute multi-call read-only batches concurrently; keep mutating/mixed batches sequential.
        can_parallel = (
            self.config.parallel_read_tools
            and len(guarded_calls) > 1
            and all(self._is_read_only_call(c.name) for c, _ in guarded_calls)
        )
        if len(guarded_calls) <= 1:
            execution_mode = "single"
        elif can_parallel:
            execution_mode = "parallel"
        else:
            execution_mode = "sequential"

        t0 = time.perf_counter()
        if can_parallel:
            with ThreadPoolExecutor(max_workers=len(guarded_calls)) as pool:
                futures = [pool.submit(self.registry.dispatch, c.name, c.arguments) for c, _ in guarded_calls]
                results = [fut.result() for fut in futures]
        else:
            results = []
            for call, _ in guarded_calls:
                # Snapshot unmodified baseline test failures right before the first repo edit.
                if (
                    self.config.run_full_test_suite_on_finish
                    and not self._baseline_captured
                    and call.name in {"edit_file", "write_file"}
                ):
                    target_arg = call.arguments.get("path") if isinstance(call.arguments, dict) else None
                    if isinstance(target_arg, str) and not _is_root_scratch_test_file(target_arg):
                        self._capture_baseline_test_suite()
                res = self.registry.dispatch(call.name, call.arguments)
                # Reset loop history only for the edited file and shell commands so unrelated repeat reads stay guarded.
                if res.success and call.name in {"edit_file", "write_file"}:
                    edited_path = (
                        res.metadata.get("path")
                        if isinstance(res.metadata, dict) and isinstance(res.metadata.get("path"), str)
                        else (call.arguments.get("path") if isinstance(call.arguments, dict) else None)
                    )
                    if edited_path:
                        norm_edited = _norm_rel_path(edited_path)
                        if call.name == "write_file" and (res.output or "").startswith("Created '"):
                            self._created_files.add(norm_edited)
                        if _is_root_scratch_test_file(norm_edited):
                            if call.name == "write_file":
                                self._created_scratch_files.add(norm_edited)
                        elif norm_edited not in self._created_files or not (
                            norm_edited.startswith("tests/")
                            or norm_edited.rsplit("/", 1)[-1].startswith("test_")
                        ):
                            self._last_edit_step = state.step_index
                    state.action_history_hashes[:] = [
                        h
                        for h in state.action_history_hashes
                        if self._action_hash_targets.get(h, ("", None))[0] != "run_shell"
                        and (
                            edited_path is None
                            or self._action_hash_targets.get(h, ("", None))[1] != edited_path
                        )
                    ]
                elif call.name == "run_shell" and isinstance(call.arguments, dict):
                    cmd_str = str(call.arguments.get("command") or "")
                    if res.success:
                        rm_match = _RM_CMD_RE.search(cmd_str)
                        if rm_match:
                            for tok in rm_match.group(1).split():
                                cleaned = _norm_rel_path(tok.strip("'\";&|"))
                                self._created_scratch_files.discard(cleaned)
                        for py_rm in _PY_REMOVE_RE.finditer(cmd_str):
                            self._created_scratch_files.discard(_norm_rel_path(py_rm.group(1)))
                    if _is_verification_command(cmd_str):
                        if res.success:
                            self._last_test_pass_step = state.step_index
                            if _command_targets_existing_tests(cmd_str, self._created_files):
                                self._last_existing_test_pass_step = state.step_index
                        else:
                            self._last_test_fail_step = state.step_index
                results.append(res)

        batch_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Record all executed calls in original order; attach assistant_content only to the first turn.
        for idx, ((call, guard), tool_result) in enumerate(zip(guarded_calls, results)):
            obs_text = tool_result.to_observation_text()
            nudge_text: str | None = None
            if guard.decision == LoopDecision.NUDGE:
                nudge_text = guard.message
                obs_text = f"{obs_text}\n\n{nudge_text}"

            turn_assistant_text = parsed.assistant_content if idx == 0 else ""
            mem.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=turn_assistant_text,
                    reasoning_content=response.reasoning_content if idx == 0 else None,
                    tool_call_id=call.id,
                    tool_name=call.name,
                    tool_arguments=call.arguments,
                    raw_observation=obs_text,
                    tool_success=tool_result.success,
                    metadata=dict(tool_result.metadata),
                )
            )
            step = StepRecord(
                step_index=state.step_index,
                action_kind=ActionKind.TOOL_CALLS.value,
                assistant_content=turn_assistant_text,
                reasoning_content=response.reasoning_content if idx == 0 else None,
                tool_name=call.name,
                tool_arguments=call.arguments,
                tool_call_id=call.id,
                observation=obs_text,
                tool_success=tool_result.success,
                loop_nudge=nudge_text,
                estimated_prompt_tokens=estimated_prompt_tokens,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=response.latency_ms,
                ttft_ms=response.ttft_ms,
            )
            state.steps.append(step)
            self._emit_step(step)
            tool_traces.append(
                ToolExecutionTrace(
                    tool_name=call.name,
                    tool_call_id=call.id,
                    arguments=dict(call.arguments),
                    success=tool_result.success,
                    output=tool_result.output,
                    error=tool_result.error,
                    metadata=dict(tool_result.metadata),
                    duration_ms=tool_result.duration_ms,
                    loop_decision=guard.decision.value,
                    loop_nudge=nudge_text,
                )
            )

        # Record explicit skipped-call observations for overflow calls so every tool_call_id stays matched.
        for call in overflow_calls:
            skip_msg = (
                f"Skipped: exceeded max_tool_calls_per_step ({limit}). "
                "Issue this tool call in the next step."
            )
            mem.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content="",
                    tool_call_id=call.id,
                    tool_name=call.name,
                    tool_arguments=call.arguments,
                    raw_observation=f"ERROR: {skip_msg}",
                    tool_success=False,
                    metadata={"skipped": True},
                )
            )
            tool_traces.append(
                ToolExecutionTrace(
                    tool_name=call.name,
                    tool_call_id=call.id,
                    arguments=dict(call.arguments),
                    success=False,
                    output="",
                    error=skip_msg,
                    metadata={"skipped": True},
                    duration_ms=0.0,
                    loop_decision="skipped",
                )
            )

        return tool_traces, execution_mode, batch_duration_ms

    @staticmethod
    def _capture_prompt_trace(built: BuiltPrompt) -> PromptTrace:
        """Snapshot BuiltPrompt into an immutable PromptTrace for observability."""
        return PromptTrace(
            messages=list(built.messages),
            tools=list(built.tools) if built.tools is not None else None,
            estimated_tokens=built.estimated_tokens,
            input_budget=built.input_budget,
            compactions_triggered=built.compactions_triggered,
            within_budget=built.within_budget,
        )

    @staticmethod
    def _capture_memory_trace(mem: MemoryManager) -> MemoryTrace:
        """Snapshot MemoryManager's 3-tier view and pinned facts for observability."""
        snap = mem.build_snapshot()
        return MemoryTrace(
            working_memory_text=snap.working_memory_text,
            active_turns=[
                {
                    "step_index": t.step_index,
                    "tool_name": t.tool_name,
                    "tool_arguments": dict(t.tool_arguments),
                    "observation": t.observation,
                    "evicted": t.evicted,
                    "is_parse_feedback": t.is_parse_feedback,
                }
                for t in snap.active_turns
            ],
            total_raw_turns=snap.total_raw_turns,
            compacted_turn_count=snap.compacted_turn_count,
            modified_files=list(mem.pinned.modified_files),
            inspected_files=list(mem.pinned.inspected_files),
            recent_failures=list(mem.pinned.recent_failures),
        )

    @staticmethod
    def _capture_llm_response_trace(response: LLMResponseLike) -> LLMResponseTrace:
        """Normalize an LLMResponseLike into a JSON-serializable LLMResponseTrace."""
        return LLMResponseTrace(
            content=response.content,
            reasoning_content=response.reasoning_content,
            tool_calls=[
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments_raw": tc.arguments_raw,
                    "arguments": tc.arguments,
                    "parse_error": tc.parse_error,
                }
                for tc in (response.tool_calls or [])
            ],
            finish_reason=response.finish_reason,
            usage=dict(response.usage or {}),
            latency_ms=response.latency_ms,
            ttft_ms=response.ttft_ms,
        )

    def _check_verification_gate(self, state: AgentState) -> str | None:
        """Return a corrective feedback message if the agent tries to conclude unverified."""
        if not self.config.require_verification_before_finish:
            return None
        if self._verification_nudges_used >= max(0, int(self.config.max_verification_nudges)):
            return None
        if (state.max_steps - state.step_index) <= max(0, int(self.config.verification_gate_min_remaining_steps)):
            return None

        issues: list[str] = []
        if self._last_edit_step > 0 and self._last_existing_test_pass_step < self._last_edit_step:
            if self._last_test_fail_step > self._last_test_pass_step:
                issues.append(
                    f"your last test/check at step {self._last_test_fail_step} FAILED and "
                    f"no passing run has occurred since your edit at step {self._last_edit_step}"
                )
            elif self._last_test_pass_step >= self._last_edit_step:
                issues.append(
                    f"after your edit at step {self._last_edit_step}, you only passed newly created "
                    "or inline test(s)—no pre-existing repository test file has passed yet "
                    "(run relevant existing test(s) under tests/ with pytest)"
                )
            else:
                issues.append(
                    f"you modified repository files (last edit at step {self._last_edit_step}) "
                    "without running a passing test/check afterward"
                )
        elif self._last_test_fail_step > self._last_test_pass_step:
            issues.append(
                f"your last test/check at step {self._last_test_fail_step} FAILED "
                "and has not been re-run to pass"
            )
        if self._created_scratch_files:
            names = ", ".join(sorted(self._created_scratch_files))
            issues.append(f"temporary scratch script(s) remain uncleaned: {names}")

        if not issues:
            return None
        detail = "; ".join(issues)
        return (
            f"Verification Gate: Cannot conclude yet because {detail}. "
            "Run relevant existing repository tests via pytest in run_shell, fix any failures "
            "until they pass, remove any temporary scratch scripts, and only then provide your final answer."
        )

    def _resolve_full_test_command(self) -> str:
        """Return the configured full-repository pytest command."""
        if self.config.full_test_command:
            return self.config.full_test_command
        return (
            "python3 -B -m pytest -q --tb=line --no-header --continue-on-collection-errors "
            '--ignore=tests/benchmarks -o addopts=""'
        )

    def _exec_full_suite_command(self) -> tuple[int | None, str, bool, float]:
        """Run the full-repository test suite via ``run_shell`` respecting ``full_test_timeout_s``."""
        shell_tool = self.registry.get("run_shell")
        if shell_tool is None:
            return None, "run_shell tool unavailable.", False, 0.0
        cmd = self._resolve_full_test_command()
        timeout_s = max(10, int(self.config.full_test_timeout_s))
        t0 = time.perf_counter()
        # Use container executor directly when present so harness timeout isn't capped to LLM shell_timeout_s.
        executor = getattr(shell_tool, "_executor", None)
        if executor is not None and callable(getattr(executor, "exec_shell", None)):
            rc, out, err, timed_out = executor.exec_shell(cmd, timeout_s=float(timeout_s))
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            combined = "\n".join(p for p in ((out or "").strip(), (err or "").strip()) if p)
            return rc, combined, bool(timed_out), duration_ms

        # Local workspace fallback via RunShellTool with temporary timeout override.
        orig_max = getattr(shell_tool, "_max_timeout_s", None)
        if orig_max is not None and orig_max < timeout_s:
            setattr(shell_tool, "_max_timeout_s", timeout_s)
        try:
            res = shell_tool.execute(command=cmd, timeout_s=timeout_s)
        finally:
            if orig_max is not None and orig_max < timeout_s:
                setattr(shell_tool, "_max_timeout_s", orig_max)
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        meta = res.metadata if isinstance(res.metadata, dict) else {}
        rc = meta.get("exit_code")
        timed_out = bool(meta.get("timed_out", False))
        return rc, res.output or (res.error or ""), timed_out, duration_ms

    def _dump_test_report(self, filename: str, payload: dict[str, Any]) -> None:
        """Persist a baseline/post test suite JSON report to ``config.test_artifacts_dir``."""
        if not self.config.test_artifacts_dir:
            return
        try:
            import json as _json
            from src.jobs.storage import atomic_write_text

            target = Path(self.config.test_artifacts_dir) / filename
            atomic_write_text(target, _json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _capture_baseline_test_suite(
        self,
        *,
        mem: MemoryManager | None = None,
        state: AgentState | None = None,
    ) -> None:
        """Run and dump pre-existing failing/erroring test node IDs before the agent modifies code."""
        self._baseline_captured = True
        if self.registry.get("run_shell") is None:
            return
        cmd = self._resolve_full_test_command()
        rc, output, timed_out, duration_ms = self._exec_full_suite_command()
        report = _build_test_report(
            phase="baseline",
            command=cmd,
            exit_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            output=output,
        )
        self._baseline_report = report
        self._baseline_failed_tests = set(report["not_passed_entries"])
        self._baseline_summary = report["summary"]
        self._dump_test_report("baseline_tests.json", report)
        if state is not None:
            state.test_observability = _build_test_observability(self._baseline_report, self._post_report)
        if mem is not None:
            sample = ", ".join(report["not_passed_entries"][:8])
            more = f" (+{report['total_not_passed'] - 8} more)" if report["total_not_passed"] > 8 else ""
            note = (
                f"Baseline test suite (pre-agent): {report['summary']} "
                f"({report['failed_count']} failed, {report['error_count']} errors dumped to baseline_tests.json)"
            )
            if sample:
                note += f". Sample pre-existing failures: {sample}{more}."
            if note not in mem.pinned.notes:
                mem.pinned.notes.append(note)

    def _maybe_run_full_suite_gate(
        self,
        state: AgentState,
    ) -> tuple[ToolExecutionTrace | None, str | None]:
        """Execute full-repo tests on task completion and return feedback if regressions exist."""
        if not self.config.run_full_test_suite_on_finish:
            return None, None
        if self._last_edit_step == 0:
            return None, None
        if self._last_full_suite_pass_step >= self._last_edit_step:
            return None, None
        if self._full_suite_retries_used >= self.config.max_full_suite_retries:
            return None, None
        if (state.max_steps - state.step_index) <= 1:
            return None, None
        if self.registry.get("run_shell") is None:
            return None, None

        cmd = self._resolve_full_test_command()
        rc, output, timed_out, duration_ms = self._exec_full_suite_command()
        post_report = _build_test_report(
            phase="post",
            command=cmd,
            exit_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            output=output,
        )
        self._post_report = post_report
        obs = _build_test_observability(self._baseline_report, self._post_report)
        state.test_observability = obs
        post_dump = dict(post_report)
        if obs["diff"] is not None:
            post_dump["diff"] = obs["diff"]
        self._dump_test_report("post_tests.json", post_dump)

        counts = post_report["summary"]
        current_failures = set(post_report["not_passed_entries"])
        regressions = sorted(current_failures - self._baseline_failed_tests)
        still_failing = sorted(current_failures & self._baseline_failed_tests)
        fixed = sorted(self._baseline_failed_tests - current_failures)

        # Exit code 5 means no tests collected; treat as passing (nothing to regress).
        if not timed_out and rc in (0, 5):
            self._last_full_suite_pass_step = state.step_index
            trace = ToolExecutionTrace(
                tool_name="full_test_suite",
                tool_call_id=f"full_suite_step_{state.step_index}",
                arguments={"command": cmd},
                success=True,
                output=f"PASS ({counts}; fixed={len(fixed)}, still_failing={len(still_failing)})",
                metadata={
                    "exit_code": rc,
                    "regressions": 0,
                    "still_failing": len(still_failing),
                    "fixed": len(fixed),
                    "baseline": self._baseline_summary,
                },
                duration_ms=duration_ms,
                loop_decision="ok",
            )
            return trace, None

        crashed = timed_out or (rc not in (0, 1, 5) and not current_failures)

        if not crashed and not regressions and self._baseline_captured:
            # All failures match pre-existing baseline failures; zero regressions introduced.
            self._last_full_suite_pass_step = state.step_index
            trace = ToolExecutionTrace(
                tool_name="full_test_suite",
                tool_call_id=f"full_suite_step_{state.step_index}",
                arguments={"command": cmd},
                success=True,
                output=(
                    f"PASS — 0 new regressions ({counts}; "
                    f"baseline={self._baseline_summary}; "
                    f"still_failing={len(still_failing)}, fixed={len(fixed)})"
                ),
                metadata={
                    "exit_code": rc,
                    "regressions": 0,
                    "baseline_failures": len(self._baseline_failed_tests),
                    "still_failing": len(still_failing),
                    "fixed": len(fixed),
                },
                duration_ms=duration_ms,
                loop_decision="ok",
            )
            return trace, None

        attempt = self._full_suite_retries_used + 1
        max_attempts = self.config.max_full_suite_retries
        if timed_out:
            detail = f"Command timed out after {self.config.full_test_timeout_s}s.\n{output[-2500:]}"
        elif crashed:
            detail = f"Test runner crashed (exit_code={rc}).\n{output[-3500:]}"
        else:
            detail = _build_regression_excerpt(output, regressions)

        trace = ToolExecutionTrace(
            tool_name="full_test_suite",
            tool_call_id=f"full_suite_step_{state.step_index}",
            arguments={"command": cmd},
            success=False,
            output=detail,
            error=f"Full-repository test suite failed (exit_code={rc}, regressions={len(regressions)})",
            metadata={
                "exit_code": rc,
                "regressions": len(regressions),
                "timed_out": timed_out,
                "attempt": attempt,
            },
            duration_ms=duration_ms,
            loop_decision="ok",
        )
        feedback = (
            f"[Auto Full-Repository Test Suite FAILED — attempt {attempt}/{max_attempts}, exit_code={rc}]\n"
            f"Command: {cmd}\n\n"
            f"{detail}\n\n"
            "Fix the root cause of the failing test(s) above in the source code "
            "(do NOT delete, skip, or weaken existing tests to make them pass), "
            "then conclude again so the full repository test suite can be re-verified."
        )
        return trace, feedback

    def _emit_step(self, step: StepRecord) -> None:
        """Forward completed StepRecord to optional live telemetry callback."""
        if self.on_step is not None:
            self.on_step(step)
