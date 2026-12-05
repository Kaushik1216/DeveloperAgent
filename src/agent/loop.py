"""Core ReAct execution engine (Think -> Parse -> Guard -> Act -> Observe)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from src.memory.manager import MemoryManager
from src.memory.models import MemoryConfig, TurnRecord
from src.prompt.builder import PromptBuilder, PromptConfig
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
    loop_guard: LoopGuardConfig = field(default_factory=LoopGuardConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)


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
        trajectory_path: str | Path | None = None,
        memory: MemoryManager | None = None,
    ) -> AgentState:
        """Execute the Think -> Parse -> Guard -> Act -> Observe loop until terminal state.

        Exists as the main state-machine driver enforcing step, parse, and stall bounds.
        """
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

            response, llm_err = self._call_llm_with_overflow_recovery(
                built.messages,
                built.tools,
                task_prompt=task_prompt,
                memory=mem,
                step_index=state.step_index,
                max_steps=state.max_steps,
            )
            # Halt cleanly as ERROR if remote LLM failed or remained over context after compaction.
            if llm_err is not None:
                state.status = AgentStatus.ERROR
                state.failure_reason = llm_err
                break
            assert response is not None

            state.step_index += 1
            state.token_totals.add_turn(response.usage, response.latency_ms, response.ttft_ms)

            parsed = self.parser.parse(response)
            self._handle_parsed_action(
                state=state,
                mem=mem,
                parsed=parsed,
                response=response,
                estimated_prompt_tokens=built.estimated_tokens,
            )

        return state

    def _call_llm_with_overflow_recovery(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        task_prompt: str,
        memory: MemoryManager,
        step_index: int,
        max_steps: int,
    ) -> tuple[LLMResponseLike | None, str | None]:
        """Call the LLM and retry once after emergency compaction on ContextOverflowError.

        Exists as a safety net when actual server BPE tokens slightly exceed heuristic estimates.
        """
        try:
            resp = self.llm_client.chat(messages=messages, tools=tools)
            return resp, None
        except Exception as exc:
            # Trigger emergency memory compaction once if the server reports max_model_len overflow.
            if _is_context_overflow_error(exc) and memory.compact_one_step():
                rebuilt = self.prompt_builder.build(
                    task_prompt=task_prompt,
                    memory=memory,
                    step_index=step_index,
                    max_steps=max_steps,
                )
                try:
                    resp = self.llm_client.chat(messages=rebuilt.messages, tools=rebuilt.tools)
                    return resp, None
                except Exception as retry_exc:
                    return None, f"LLM call failed after compaction: {type(retry_exc).__name__}: {retry_exc}"
            return None, f"LLM call failed: {type(exc).__name__}: {exc}"

    def _handle_parsed_action(
        self,
        *,
        state: AgentState,
        mem: MemoryManager,
        parsed: ParsedAction,
        response: LLMResponseLike,
        estimated_prompt_tokens: int,
    ) -> None:
        """Apply parsed final answer, parse-error feedback, or guarded tool execution to state.

        Exists to isolate state-transition branching from the outer ReAct loop.
        """
        usage = response.usage or {}
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)

        # Final answer completes the run cleanly without executing any further tools.
        if parsed.kind == ActionKind.FINAL_ANSWER:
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
            return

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
            return

        # Reset parse-error counter as soon as the model emits valid tool call(s).
        state.consecutive_parse_errors = 0
        for call in parsed.tool_calls:
            guard = self.loop_detector.check_and_record(
                state.action_history_hashes,
                call.name,
                call.arguments,
            )
            # Abort immediately as STALLED if repeat/oscillation threshold was crossed.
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
                state.status = AgentStatus.STALLED
                state.failure_reason = guard.message
                return

            tool_result = self.registry.dispatch(call.name, call.arguments)
            obs_text = tool_result.to_observation_text()
            nudge_text: str | None = None
            # Append loop-guard guidance onto the observation when repeats reach nudge threshold.
            if guard.decision == LoopDecision.NUDGE:
                nudge_text = guard.message
                obs_text = f"{obs_text}\n\n{nudge_text}"

            mem.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=parsed.assistant_content,
                    reasoning_content=response.reasoning_content,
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
                assistant_content=parsed.assistant_content,
                reasoning_content=response.reasoning_content,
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

    def _emit_step(self, step: StepRecord) -> None:
        """Forward completed StepRecord to optional live telemetry callback."""
        if self.on_step is not None:
            self.on_step(step)
