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
    loop_guard: LoopGuardConfig = field(default_factory=LoopGuardConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)


_TEST_CMD_RE = re.compile(r"\b(?:pytest|unittest|tox|nox|python3?)\b", re.IGNORECASE)
_PYTEST_OR_RUNNER_RE = re.compile(r"\b(?:pytest|unittest|tox|nox)\b", re.IGNORECASE)
_RM_CMD_RE = re.compile(r"\brm\s+(?:-[a-zA-Z]+\s+)*(.+)")
_PY_REMOVE_RE = re.compile(r"(?:os\.remove|os\.unlink)\(\s*['\"]([^'\"]+)['\"]\s*\)")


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
                active_sink.emit_step(
                    StepTraceEvent(
                        job_id=job_id,
                        task_id=task_id,
                        step_index=state.step_index,
                        action_kind=parsed.kind.value if state.status != AgentStatus.STALLED else "stall",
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
        if self._verification_nudges_used >= self.config.max_verification_nudges:
            return None
        if (state.max_steps - state.step_index) <= 1:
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

    def _emit_step(self, step: StepRecord) -> None:
        """Forward completed StepRecord to optional live telemetry callback."""
        if self.on_step is not None:
            self.on_step(step)
