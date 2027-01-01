"""LangGraph StateGraph-powered ReAct agent with full feature parity."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, TypedDict

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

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
from .langchain_callbacks import StepMetricsCallbackHandler
from .langchain_models import (
    LLMClientChatModel,
    NormalizedLLMResponse,
    ai_message_to_llm_response,
    ensure_chat_model,
)
from .langchain_prompts import LangChainPromptAdapter, openai_messages_to_langchain
from .langchain_tools import DeveloperLangChainTool, registry_to_langchain_tools
from .parser import ActionKind, ActionParser, LLMResponseLike, ParsedAction
from .state import AgentState, AgentStatus, StepRecord
from .verification import (
    build_regression_excerpt,
    build_test_observability,
    build_test_report,
    command_targets_existing_tests,
    extract_removed_paths,
    is_context_overflow_error,
    is_root_scratch_test_file,
    is_verification_command,
    norm_rel_path,
)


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
    """Configuration parameters for ``LangChainReactAgent`` / ``ReactAgent`` execution bounds."""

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


class GraphState(TypedDict, total=False):
    """Typed state dictionary flowing through the LangGraph ReAct ``StateGraph``."""

    status: str
    route: str
    step_index: int
    built_prompt: BuiltPrompt | None
    lc_messages: list[Any]
    memory_before: MemoryTrace | None
    ai_message: AIMessage | None
    llm_response: NormalizedLLMResponse | None
    llm_error: str | None
    parsed_action: ParsedAction | None


@dataclass
class _RunContext:
    """Mutable per-run context passed via LangGraph ``RunnableConfig['configurable']``."""

    task_prompt: str
    task_id: str
    job_id: str
    state: AgentState
    memory: MemoryManager
    active_sink: StepTraceSink | None
    cancel_event: threading.Event | None
    metrics_cb: StepMetricsCallbackHandler
    action_hash_targets: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    last_edit_step: int = 0
    last_test_pass_step: int = 0
    last_existing_test_pass_step: int = 0
    last_test_fail_step: int = 0
    created_files: set[str] = field(default_factory=set)
    created_scratch_files: set[str] = field(default_factory=set)
    verification_nudges_used: int = 0
    baseline_captured: bool = False
    baseline_failed_tests: set[str] = field(default_factory=set)
    baseline_summary: str = ""
    baseline_report: dict[str, Any] | None = None
    post_report: dict[str, Any] | None = None
    full_suite_retries_used: int = 0
    last_full_suite_pass_step: int = 0


class LangChainReactAgent:
    """Complete software-engineering ReAct agent built on LangChain & LangGraph.

    Implements an explicit LangGraph ``StateGraph`` orchestrating:
      - LangChain ``BaseChatModel`` (native ``ChatOpenAI`` or ``LLMClientChatModel`` adapter)
      - LangChain ``BaseTool`` wrappers for all local & Docker sandbox tools
      - 5-layer KV-cache prefix-stable ``PromptBuilder`` -> LangChain ``BaseMessage`` bridge
      - 3-tier ``MemoryManager`` with stale-read eviction & progressive overflow compaction
      - Dual-mode ``ActionParser`` (native ``tool_calls[]`` + XML ``<tool_call>`` + fenced JSON)
      - Concurrent read-only tool batching & ``max_tool_calls_per_step`` overflow handling
      - ``LoopDetector`` (consecutive, 2-step oscillation, sliding-window, per-file reset)
      - Verification Gate & baseline/post full-repository pytest regression hook
      - Full ``StepTraceEvent`` observability & LangChain ``BaseCallbackHandler`` telemetry
    """

    framework: str = "langchain"

    def __init__(
        self,
        *,
        llm_client: LLMClientProtocol | BaseChatModel | None = None,
        chat_model: BaseChatModel | None = None,
        registry: ToolRegistry,
        workspace_root: str | Path,
        config: AgentConfig | None = None,
        prompt_builder: PromptBuilder | None = None,
        on_step: Callable[[StepRecord], None] | None = None,
        trace_sink: StepTraceSink | None = None,
        callbacks: list[BaseCallbackHandler] | None = None,
    ) -> None:
        if chat_model is None and llm_client is None:
            raise ValueError("Either 'chat_model' or 'llm_client' must be provided.")

        self.registry = registry
        self.workspace_root = Path(workspace_root).resolve()
        self.config = config if config is not None else AgentConfig()
        self.parser = ActionParser(self.registry)
        self.loop_detector = LoopDetector(self.config.loop_guard)
        self.on_step = on_step
        self.trace_sink = trace_sink
        self.extra_callbacks: list[BaseCallbackHandler] = list(callbacks or [])

        # Accept either a native LangChain BaseChatModel or any legacy LLMClientProtocol.
        source_model = chat_model if chat_model is not None else llm_client
        self.chat_model: BaseChatModel = ensure_chat_model(source_model)
        self.llm_client: Any = (
            self.chat_model.llm_client
            if isinstance(self.chat_model, LLMClientChatModel)
            else self.chat_model
        )

        # Wrap every tool in ToolRegistry as a LangChain BaseTool.
        self.langchain_tools: list[DeveloperLangChainTool] = registry_to_langchain_tools(self.registry)
        self._tool_map: dict[str, DeveloperLangChainTool] = {
            t.name: t for t in self.langchain_tools
        }

        if prompt_builder is not None:
            self.prompt_builder = prompt_builder
        else:
            snapshot = EnvironmentSnapshotBuilder().build(self.workspace_root)
            self.prompt_builder = PromptBuilder(
                registry=self.registry,
                env_snapshot=snapshot,
                config=self.config.prompt,
            )
        self.prompt_adapter = LangChainPromptAdapter(self.prompt_builder)

        # Compile the LangGraph StateGraph once; per-run state travels in RunnableConfig.
        self.graph = self._compile_graph()

    def _compile_graph(self) -> Any:
        """Build and compile the LangGraph ``StateGraph`` for the ReAct execution loop."""
        workflow: StateGraph = StateGraph(GraphState)
        workflow.add_node("baseline", self._node_baseline)
        workflow.add_node("build_prompt", self._node_build_prompt)
        workflow.add_node("llm", self._node_llm)
        workflow.add_node("parse", self._node_parse)
        workflow.add_node("final_answer", self._node_final_answer)
        workflow.add_node("parse_error", self._node_parse_error)
        workflow.add_node("tools", self._node_tools)

        workflow.add_conditional_edges(
            START,
            self._route_entry,
            {"baseline": "baseline", "build_prompt": "build_prompt"},
        )
        workflow.add_edge("baseline", "build_prompt")
        workflow.add_conditional_edges(
            "build_prompt",
            self._route_from_state,
            {"continue": "llm", "end": END},
        )
        workflow.add_conditional_edges(
            "llm",
            self._route_from_state,
            {"continue": "parse", "end": END},
        )
        workflow.add_conditional_edges(
            "parse",
            self._route_from_state,
            {
                "final_answer": "final_answer",
                "parse_error": "parse_error",
                "tools": "tools",
                "end": END,
            },
        )
        workflow.add_conditional_edges(
            "final_answer",
            self._route_from_state,
            {"continue": "build_prompt", "end": END},
        )
        workflow.add_conditional_edges(
            "parse_error",
            self._route_from_state,
            {"continue": "build_prompt", "end": END},
        )
        workflow.add_conditional_edges(
            "tools",
            self._route_from_state,
            {"continue": "build_prompt", "end": END},
        )
        return workflow.compile()

    def _route_entry(self, state: GraphState) -> str:
        return "baseline" if self.config.run_baseline_before_loop else "build_prompt"

    @staticmethod
    def _route_from_state(state: GraphState) -> str:
        return str(state.get("route") or "end")

    @staticmethod
    def _get_ctx(config: RunnableConfig) -> _RunContext:
        return config["configurable"]["run_ctx"]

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
        """Execute the LangGraph ReAct state machine until a terminal ``AgentStatus``."""
        active_sink = trace_sink if trace_sink is not None else self.trace_sink
        state = AgentState(
            task_id=task_id,
            user_prompt=task_prompt,
            max_steps=self.config.max_steps,
        )
        mem = (
            memory
            if memory is not None
            else MemoryManager(
                task_prompt=task_prompt,
                config=self.config.memory,
                trajectory_path=trajectory_path,
            )
        )
        metrics_cb = StepMetricsCallbackHandler()
        ctx = _RunContext(
            task_prompt=task_prompt,
            task_id=task_id,
            job_id=job_id,
            state=state,
            memory=mem,
            active_sink=active_sink,
            cancel_event=cancel_event,
            metrics_cb=metrics_cb,
        )

        # Ensure LangGraph recursion limit comfortably exceeds max_steps * nodes_per_step.
        recursion_limit = max(120, self.config.max_steps * 8 + 24)
        callbacks: list[BaseCallbackHandler] = [metrics_cb, *self.extra_callbacks]
        self.graph.invoke(
            {"status": AgentStatus.RUNNING.value, "step_index": 0},
            config={
                "recursion_limit": recursion_limit,
                "callbacks": callbacks,
                "configurable": {"run_ctx": ctx},
            },
        )
        return state

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------

    def _node_baseline(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        ctx = self._get_ctx(config)
        if not ctx.baseline_captured:
            self._capture_baseline_test_suite(ctx, mem=ctx.memory, state=ctx.state)
        return {"route": "build_prompt"}

    def _node_build_prompt(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        ctx = self._get_ctx(config)
        state = ctx.state

        if ctx.cancel_event is not None and ctx.cancel_event.is_set():
            state.status = AgentStatus.CANCELLED
            state.failure_reason = "Stopped by user."
            return {"status": state.status.value, "route": "end"}

        if state.step_index >= state.max_steps:
            state.status = AgentStatus.MAX_STEPS
            state.failure_reason = f"Reached max_steps limit ({state.max_steps})."
            return {"status": state.status.value, "route": "end"}

        adapted = self.prompt_adapter.build(
            task_prompt=ctx.task_prompt,
            memory=ctx.memory,
            step_index=state.step_index,
            max_steps=state.max_steps,
        )
        mem_before = self._capture_memory_trace(ctx.memory) if ctx.active_sink is not None else None
        return {
            "status": state.status.value,
            "route": "continue",
            "step_index": state.step_index,
            "built_prompt": adapted.built_prompt,
            "lc_messages": adapted.lc_messages,
            "memory_before": mem_before,
            "llm_error": None,
            "ai_message": None,
            "llm_response": None,
            "parsed_action": None,
        }

    def _node_llm(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        ctx = self._get_ctx(config)
        state = ctx.state
        built: BuiltPrompt = gs["built_prompt"]  # type: ignore[assignment]
        lc_messages = gs.get("lc_messages") or []
        mem_before = gs.get("memory_before")

        ai_msg, resp, effective_built, llm_err = self._invoke_chat_model_with_overflow_recovery(
            ctx=ctx,
            built=built,
            lc_messages=lc_messages,
            config=config,
        )
        if ctx.cancel_event is not None and ctx.cancel_event.is_set():
            state.status = AgentStatus.CANCELLED
            state.failure_reason = "Stopped by user."
            return {"status": state.status.value, "route": "end"}

        if llm_err is not None:
            state.status = AgentStatus.ERROR
            state.failure_reason = llm_err
            if ctx.active_sink is not None and mem_before is not None:
                mem_after = self._capture_memory_trace(ctx.memory)
                ctx.active_sink.emit_step(
                    StepTraceEvent(
                        job_id=ctx.job_id,
                        task_id=ctx.task_id,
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
            return {
                "status": state.status.value,
                "route": "end",
                "built_prompt": effective_built,
                "llm_error": llm_err,
            }

        assert resp is not None
        state.step_index += 1
        state.token_totals.add_turn(resp.usage, resp.latency_ms, resp.ttft_ms)
        return {
            "status": state.status.value,
            "route": "continue",
            "step_index": state.step_index,
            "built_prompt": effective_built,
            "ai_message": ai_msg,
            "llm_response": resp,
        }

    def _node_parse(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        resp: NormalizedLLMResponse = gs["llm_response"]  # type: ignore[assignment]
        parsed = self.parser.parse(resp)
        if parsed.kind == ActionKind.FINAL_ANSWER:
            return {"parsed_action": parsed, "route": "final_answer"}
        if parsed.kind == ActionKind.PARSE_ERROR:
            return {"parsed_action": parsed, "route": "parse_error"}
        return {"parsed_action": parsed, "route": "tools"}

    def _node_final_answer(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        ctx = self._get_ctx(config)
        state = ctx.state
        parsed: ParsedAction = gs["parsed_action"]  # type: ignore[assignment]
        resp: NormalizedLLMResponse = gs["llm_response"]  # type: ignore[assignment]
        effective_built: BuiltPrompt = gs["built_prompt"]  # type: ignore[assignment]
        mem_before = gs.get("memory_before")

        usage = resp.usage or {}
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)
        tool_traces: list[ToolExecutionTrace] = []
        batch_duration_ms = 0.0

        nudge_reason = self._check_verification_gate(ctx)
        if nudge_reason is not None:
            ctx.verification_nudges_used += 1
            ctx.memory.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=parsed.final_answer,
                    reasoning_content=resp.reasoning_content,
                    raw_observation=nudge_reason,
                    tool_success=False,
                    is_parse_feedback=True,
                )
            )
            step = StepRecord(
                step_index=state.step_index,
                action_kind=ActionKind.PARSE_ERROR.value,
                assistant_content=parsed.final_answer,
                reasoning_content=resp.reasoning_content,
                observation=nudge_reason,
                tool_success=False,
                parse_error=nudge_reason,
                estimated_prompt_tokens=effective_built.estimated_tokens,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=resp.latency_ms,
                ttft_ms=resp.ttft_ms,
            )
            state.steps.append(step)
            self._emit_step(step)
            self._emit_trace(
                ctx=ctx,
                emitted_kind="verification_gate",
                execution_mode="single",
                batch_duration_ms=0.0,
                effective_built=effective_built,
                mem_before=mem_before,
                resp=resp,
                tool_traces=tool_traces,
                parse_error=None,
            )
            return {"status": state.status.value, "route": "continue"}

        suite_trace, suite_feedback = self._maybe_run_full_suite_gate(ctx)
        if suite_trace is not None:
            tool_traces.append(suite_trace)
        if suite_feedback is not None:
            ctx.full_suite_retries_used += 1
            batch_duration_ms = suite_trace.duration_ms if suite_trace else 0.0
            ctx.memory.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=parsed.final_answer,
                    reasoning_content=resp.reasoning_content,
                    raw_observation=suite_feedback,
                    tool_success=False,
                    is_parse_feedback=True,
                )
            )
            step = StepRecord(
                step_index=state.step_index,
                action_kind="full_test_suite",
                assistant_content=parsed.final_answer,
                reasoning_content=resp.reasoning_content,
                observation=suite_feedback,
                tool_success=False,
                parse_error=suite_feedback[:300],
                estimated_prompt_tokens=effective_built.estimated_tokens,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=resp.latency_ms,
                ttft_ms=resp.ttft_ms,
            )
            state.steps.append(step)
            self._emit_step(step)
            self._emit_trace(
                ctx=ctx,
                emitted_kind="full_test_suite",
                execution_mode="single",
                batch_duration_ms=batch_duration_ms,
                effective_built=effective_built,
                mem_before=mem_before,
                resp=resp,
                tool_traces=tool_traces,
                parse_error=None,
            )
            return {"status": state.status.value, "route": "continue"}

        ctx.memory.record_turn(
            TurnRecord(
                step_index=state.step_index,
                assistant_content=parsed.final_answer,
                reasoning_content=resp.reasoning_content,
                tool_name=None,
                tool_success=True,
            )
        )
        step = StepRecord(
            step_index=state.step_index,
            action_kind=ActionKind.FINAL_ANSWER.value,
            assistant_content=parsed.final_answer,
            reasoning_content=resp.reasoning_content,
            estimated_prompt_tokens=effective_built.estimated_tokens,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            latency_ms=resp.latency_ms,
            ttft_ms=resp.ttft_ms,
        )
        state.steps.append(step)
        self._emit_step(step)
        state.status = AgentStatus.COMPLETED
        state.final_answer = parsed.final_answer
        self._emit_trace(
            ctx=ctx,
            emitted_kind=ActionKind.FINAL_ANSWER.value,
            execution_mode="single",
            batch_duration_ms=0.0,
            effective_built=effective_built,
            mem_before=mem_before,
            resp=resp,
            tool_traces=tool_traces,
            parse_error=None,
        )
        return {"status": state.status.value, "route": "end"}

    def _node_parse_error(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        ctx = self._get_ctx(config)
        state = ctx.state
        parsed: ParsedAction = gs["parsed_action"]  # type: ignore[assignment]
        resp: NormalizedLLMResponse = gs["llm_response"]  # type: ignore[assignment]
        effective_built: BuiltPrompt = gs["built_prompt"]  # type: ignore[assignment]
        mem_before = gs.get("memory_before")

        usage = resp.usage or {}
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)

        state.consecutive_parse_errors += 1
        ctx.memory.record_turn(
            TurnRecord(
                step_index=state.step_index,
                assistant_content=parsed.assistant_content,
                reasoning_content=resp.reasoning_content,
                raw_observation=parsed.error_message,
                tool_success=False,
                is_parse_feedback=True,
            )
        )
        step = StepRecord(
            step_index=state.step_index,
            action_kind=ActionKind.PARSE_ERROR.value,
            assistant_content=parsed.assistant_content,
            reasoning_content=resp.reasoning_content,
            observation=parsed.error_message,
            tool_success=False,
            parse_error=parsed.error_message,
            estimated_prompt_tokens=effective_built.estimated_tokens,
            prompt_tokens=prompt_tok,
            completion_tokens=comp_tok,
            latency_ms=resp.latency_ms,
            ttft_ms=resp.ttft_ms,
        )
        state.steps.append(step)
        self._emit_step(step)
        if state.consecutive_parse_errors >= self.config.max_consecutive_parse_errors:
            state.status = AgentStatus.ERROR
            state.failure_reason = (
                f"Aborted after {state.consecutive_parse_errors} consecutive parse errors: "
                f"{parsed.error_message}"
            )
            route = "end"
        else:
            route = "continue"

        self._emit_trace(
            ctx=ctx,
            emitted_kind=ActionKind.PARSE_ERROR.value,
            execution_mode="single",
            batch_duration_ms=0.0,
            effective_built=effective_built,
            mem_before=mem_before,
            resp=resp,
            tool_traces=[],
            parse_error=parsed.error_message,
        )
        return {"status": state.status.value, "route": route}

    def _node_tools(self, gs: GraphState, config: RunnableConfig) -> GraphState:
        ctx = self._get_ctx(config)
        state = ctx.state
        parsed: ParsedAction = gs["parsed_action"]  # type: ignore[assignment]
        resp: NormalizedLLMResponse = gs["llm_response"]  # type: ignore[assignment]
        effective_built: BuiltPrompt = gs["built_prompt"]  # type: ignore[assignment]
        mem_before = gs.get("memory_before")

        usage = resp.usage or {}
        prompt_tok = int(usage.get("prompt_tokens", 0) or 0)
        comp_tok = int(usage.get("completion_tokens", 0) or 0)
        tool_traces: list[ToolExecutionTrace] = []

        state.consecutive_parse_errors = 0
        limit = max(1, int(self.config.max_tool_calls_per_step))
        allowed_calls = parsed.tool_calls[:limit]
        overflow_calls = parsed.tool_calls[limit:]

        guarded_calls = []
        for call in allowed_calls:
            guard = self.loop_detector.check_and_record(
                state.action_history_hashes,
                call.name,
                call.arguments,
            )
            arg_path = call.arguments.get("path") if isinstance(call.arguments, dict) else None
            ctx.action_hash_targets[guard.action_hash] = (
                call.name,
                arg_path if isinstance(arg_path, str) else None,
            )
            if guard.decision == LoopDecision.STALL:
                step = StepRecord(
                    step_index=state.step_index,
                    action_kind="stall",
                    assistant_content=parsed.assistant_content,
                    reasoning_content=resp.reasoning_content,
                    tool_name=call.name,
                    tool_arguments=call.arguments,
                    tool_call_id=call.id,
                    observation=guard.message,
                    tool_success=False,
                    loop_nudge=guard.message,
                    estimated_prompt_tokens=effective_built.estimated_tokens,
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    latency_ms=resp.latency_ms,
                    ttft_ms=resp.ttft_ms,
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
                self._emit_trace(
                    ctx=ctx,
                    emitted_kind="stall",
                    execution_mode="single",
                    batch_duration_ms=0.0,
                    effective_built=effective_built,
                    mem_before=mem_before,
                    resp=resp,
                    tool_traces=tool_traces,
                    parse_error=None,
                )
                return {"status": state.status.value, "route": "end"}
            guarded_calls.append((call, guard))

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
                futures = [
                    pool.submit(self._dispatch_langchain_tool, c.name, c.arguments)
                    for c, _ in guarded_calls
                ]
                results = [fut.result() for fut in futures]
        else:
            results = []
            for call, _ in guarded_calls:
                if (
                    self.config.run_full_test_suite_on_finish
                    and not ctx.baseline_captured
                    and call.name in {"edit_file", "write_file"}
                ):
                    target_arg = call.arguments.get("path") if isinstance(call.arguments, dict) else None
                    if isinstance(target_arg, str) and not is_root_scratch_test_file(target_arg):
                        self._capture_baseline_test_suite(ctx)
                res = self._dispatch_langchain_tool(call.name, call.arguments)
                self._update_post_tool_tracking(ctx, call.name, call.arguments, res)
                results.append(res)

        batch_duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        for idx, ((call, guard), tool_result) in enumerate(zip(guarded_calls, results)):
            obs_text = tool_result.to_observation_text()
            nudge_text: str | None = None
            if guard.decision == LoopDecision.NUDGE:
                nudge_text = guard.message
                obs_text = f"{obs_text}\n\n{nudge_text}"

            turn_assistant_text = parsed.assistant_content if idx == 0 else ""
            ctx.memory.record_turn(
                TurnRecord(
                    step_index=state.step_index,
                    assistant_content=turn_assistant_text,
                    reasoning_content=resp.reasoning_content if idx == 0 else None,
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
                reasoning_content=resp.reasoning_content if idx == 0 else None,
                tool_name=call.name,
                tool_arguments=call.arguments,
                tool_call_id=call.id,
                observation=obs_text,
                tool_success=tool_result.success,
                loop_nudge=nudge_text,
                estimated_prompt_tokens=effective_built.estimated_tokens,
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                latency_ms=resp.latency_ms,
                ttft_ms=resp.ttft_ms,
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

        for call in overflow_calls:
            skip_msg = (
                f"Skipped: exceeded max_tool_calls_per_step ({limit}). "
                "Issue this tool call in the next step."
            )
            ctx.memory.record_turn(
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

        self._emit_trace(
            ctx=ctx,
            emitted_kind=ActionKind.TOOL_CALLS.value,
            execution_mode=execution_mode,
            batch_duration_ms=batch_duration_ms,
            effective_built=effective_built,
            mem_before=mem_before,
            resp=resp,
            tool_traces=tool_traces,
            parse_error=None,
        )
        return {"status": state.status.value, "route": "continue"}

    # ------------------------------------------------------------------
    # LLM & Tool Helpers
    # ------------------------------------------------------------------

    def _invoke_chat_model_with_overflow_recovery(
        self,
        *,
        ctx: _RunContext,
        built: BuiltPrompt,
        lc_messages: list[Any],
        config: RunnableConfig,
    ) -> tuple[AIMessage | None, NormalizedLLMResponse | None, BuiltPrompt, str | None]:
        """Invoke LangChain ``BaseChatModel`` with progressive compaction on context overflow."""
        current_built = built
        current_msgs = lc_messages
        max_overflow_retries = 4
        allow_parallel = self.config.max_tool_calls_per_step > 1
        callbacks = config.get("callbacks")

        for attempt in range(max_overflow_retries + 1):
            ctx.metrics_cb.reset()
            t0 = time.perf_counter()
            try:
                if current_built.tools is not None and self.langchain_tools:
                    bind_kwargs: dict[str, Any] = {}
                    if allow_parallel is not None:
                        bind_kwargs["parallel_tool_calls"] = allow_parallel
                    runnable = self.chat_model.bind_tools(self.langchain_tools, **bind_kwargs)
                else:
                    runnable = self.chat_model

                ai_msg = runnable.invoke(
                    current_msgs,
                    config={"callbacks": callbacks} if callbacks else None,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if not isinstance(ai_msg, AIMessage):
                    ai_msg = AIMessage(content=str(ai_msg))
                resp = ai_message_to_llm_response(
                    ai_msg,
                    fallback_latency_ms=ctx.metrics_cb.last_latency_ms or elapsed_ms,
                    fallback_ttft_ms=ctx.metrics_cb.last_ttft_ms,
                )
                return ai_msg, resp, current_built, None
            except Exception as exc:
                if (
                    is_context_overflow_error(exc)
                    and attempt < max_overflow_retries
                    and ctx.memory.compact_one_step()
                ):
                    current_built = self.prompt_builder.build(
                        task_prompt=ctx.task_prompt,
                        memory=ctx.memory,
                        step_index=ctx.state.step_index,
                        max_steps=ctx.state.max_steps,
                    )
                    current_msgs = openai_messages_to_langchain(current_built.messages)
                    continue
                if attempt > 0 and is_context_overflow_error(exc):
                    return (
                        None,
                        None,
                        current_built,
                        f"LLM call failed after compaction: {type(exc).__name__}: {exc}",
                    )
                return (
                    None,
                    None,
                    current_built,
                    f"LLM call failed: {type(exc).__name__}: {exc}",
                )
        return None, None, current_built, "LLM call failed after overflow recovery retries."

    def _is_read_only_call(self, tool_name: str) -> bool:
        tool = self._tool_map.get(tool_name)
        return tool is not None and tool.is_read_only

    def _dispatch_langchain_tool(self, tool_name: str, arguments: dict[str, Any]):
        """Execute a tool via its LangChain ``DeveloperLangChainTool`` wrapper."""
        lc_tool = self._tool_map.get(tool_name)
        if lc_tool is not None:
            return lc_tool.dispatch_raw(arguments)
        return self.registry.dispatch(tool_name, arguments)

    def _update_post_tool_tracking(
        self,
        ctx: _RunContext,
        tool_name: str,
        arguments: dict[str, Any] | None,
        res: Any,
    ) -> None:
        """Update edit/test/scratch trackers and selective loop-history resets."""
        state = ctx.state
        if res.success and tool_name in {"edit_file", "write_file"}:
            edited_path = (
                res.metadata.get("path")
                if isinstance(res.metadata, dict) and isinstance(res.metadata.get("path"), str)
                else (arguments.get("path") if isinstance(arguments, dict) else None)
            )
            if edited_path:
                norm_edited = norm_rel_path(edited_path)
                if tool_name == "write_file" and (res.output or "").startswith("Created '"):
                    ctx.created_files.add(norm_edited)
                if is_root_scratch_test_file(norm_edited):
                    if tool_name == "write_file":
                        ctx.created_scratch_files.add(norm_edited)
                elif norm_edited not in ctx.created_files or not (
                    norm_edited.startswith("tests/")
                    or norm_edited.rsplit("/", 1)[-1].startswith("test_")
                ):
                    ctx.last_edit_step = state.step_index
            state.action_history_hashes[:] = [
                h
                for h in state.action_history_hashes
                if ctx.action_hash_targets.get(h, ("", None))[0] != "run_shell"
                and (
                    edited_path is None
                    or ctx.action_hash_targets.get(h, ("", None))[1] != edited_path
                )
            ]
        elif tool_name == "run_shell" and isinstance(arguments, dict):
            cmd_str = str(arguments.get("command") or "")
            if res.success:
                for removed in extract_removed_paths(cmd_str):
                    ctx.created_scratch_files.discard(removed)
            if is_verification_command(cmd_str):
                if res.success:
                    ctx.last_test_pass_step = state.step_index
                    if command_targets_existing_tests(cmd_str, ctx.created_files):
                        ctx.last_existing_test_pass_step = state.step_index
                else:
                    ctx.last_test_fail_step = state.step_index

    # ------------------------------------------------------------------
    # Verification Gate & Full-Suite Regression Hook
    # ------------------------------------------------------------------

    def _check_verification_gate(self, ctx: _RunContext) -> str | None:
        state = ctx.state
        if not self.config.require_verification_before_finish:
            return None
        if ctx.verification_nudges_used >= max(0, int(self.config.max_verification_nudges)):
            return None
        if (state.max_steps - state.step_index) <= max(
            0, int(self.config.verification_gate_min_remaining_steps)
        ):
            return None

        issues: list[str] = []
        if ctx.last_edit_step > 0 and ctx.last_existing_test_pass_step < ctx.last_edit_step:
            if ctx.last_test_fail_step > ctx.last_test_pass_step:
                issues.append(
                    f"your last test/check at step {ctx.last_test_fail_step} FAILED and "
                    f"no passing run has occurred since your edit at step {ctx.last_edit_step}"
                )
            elif ctx.last_test_pass_step >= ctx.last_edit_step:
                issues.append(
                    f"after your edit at step {ctx.last_edit_step}, you only passed newly created "
                    "or inline test(s)—no pre-existing repository test file has passed yet "
                    "(run relevant existing test(s) under tests/ with pytest)"
                )
            else:
                issues.append(
                    f"you modified repository files (last edit at step {ctx.last_edit_step}) "
                    "without running a passing test/check afterward"
                )
        elif ctx.last_test_fail_step > ctx.last_test_pass_step:
            issues.append(
                f"your last test/check at step {ctx.last_test_fail_step} FAILED "
                "and has not been re-run to pass"
            )
        if ctx.created_scratch_files:
            names = ", ".join(sorted(ctx.created_scratch_files))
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
        if self.config.full_test_command:
            return self.config.full_test_command
        return (
            "python3 -B -m pytest -q --tb=line --no-header --continue-on-collection-errors "
            '--ignore=tests/benchmarks -o addopts=""'
        )

    def _exec_full_suite_command(self) -> tuple[int | None, str, bool, float]:
        shell_tool = self.registry.get("run_shell")
        if shell_tool is None:
            return None, "run_shell tool unavailable.", False, 0.0
        cmd = self._resolve_full_test_command()
        timeout_s = max(10, int(self.config.full_test_timeout_s))
        t0 = time.perf_counter()
        executor = getattr(shell_tool, "_executor", None)
        if executor is not None and callable(getattr(executor, "exec_shell", None)):
            rc, out, err, timed_out = executor.exec_shell(cmd, timeout_s=float(timeout_s))
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            combined = "\n".join(p for p in ((out or "").strip(), (err or "").strip()) if p)
            return rc, combined, bool(timed_out), duration_ms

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
        ctx: _RunContext,
        *,
        mem: MemoryManager | None = None,
        state: AgentState | None = None,
    ) -> None:
        ctx.baseline_captured = True
        if self.registry.get("run_shell") is None:
            return
        cmd = self._resolve_full_test_command()
        rc, output, timed_out, duration_ms = self._exec_full_suite_command()
        report = build_test_report(
            phase="baseline",
            command=cmd,
            exit_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            output=output,
        )
        ctx.baseline_report = report
        ctx.baseline_failed_tests = set(report["not_passed_entries"])
        ctx.baseline_summary = report["summary"]
        self._dump_test_report("baseline_tests.json", report)
        if state is not None:
            state.test_observability = build_test_observability(ctx.baseline_report, ctx.post_report)
        if mem is not None:
            sample = ", ".join(report["not_passed_entries"][:8])
            more = (
                f" (+{report['total_not_passed'] - 8} more)"
                if report["total_not_passed"] > 8
                else ""
            )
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
        ctx: _RunContext,
    ) -> tuple[ToolExecutionTrace | None, str | None]:
        state = ctx.state
        if not self.config.run_full_test_suite_on_finish:
            return None, None
        if ctx.last_edit_step == 0:
            return None, None
        if ctx.last_full_suite_pass_step >= ctx.last_edit_step:
            return None, None
        if ctx.full_suite_retries_used >= self.config.max_full_suite_retries:
            return None, None
        if (state.max_steps - state.step_index) <= 1:
            return None, None
        if self.registry.get("run_shell") is None:
            return None, None

        cmd = self._resolve_full_test_command()
        rc, output, timed_out, duration_ms = self._exec_full_suite_command()
        post_report = build_test_report(
            phase="post",
            command=cmd,
            exit_code=rc,
            timed_out=timed_out,
            duration_ms=duration_ms,
            output=output,
        )
        ctx.post_report = post_report
        obs = build_test_observability(ctx.baseline_report, ctx.post_report)
        state.test_observability = obs
        post_dump = dict(post_report)
        if obs["diff"] is not None:
            post_dump["diff"] = obs["diff"]
        self._dump_test_report("post_tests.json", post_dump)

        counts = post_report["summary"]
        current_failures = set(post_report["not_passed_entries"])
        regressions = sorted(current_failures - ctx.baseline_failed_tests)
        still_failing = sorted(current_failures & ctx.baseline_failed_tests)
        fixed = sorted(ctx.baseline_failed_tests - current_failures)

        if not timed_out and rc in (0, 5):
            ctx.last_full_suite_pass_step = state.step_index
            return (
                ToolExecutionTrace(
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
                        "baseline": ctx.baseline_summary,
                    },
                    duration_ms=duration_ms,
                    loop_decision="ok",
                ),
                None,
            )

        crashed = timed_out or (rc not in (0, 1, 5) and not current_failures)
        if not crashed and not regressions and ctx.baseline_captured:
            ctx.last_full_suite_pass_step = state.step_index
            return (
                ToolExecutionTrace(
                    tool_name="full_test_suite",
                    tool_call_id=f"full_suite_step_{state.step_index}",
                    arguments={"command": cmd},
                    success=True,
                    output=(
                        f"PASS — 0 new regressions ({counts}; "
                        f"baseline={ctx.baseline_summary}; "
                        f"still_failing={len(still_failing)}, fixed={len(fixed)})"
                    ),
                    metadata={
                        "exit_code": rc,
                        "regressions": 0,
                        "baseline_failures": len(ctx.baseline_failed_tests),
                        "still_failing": len(still_failing),
                        "fixed": len(fixed),
                    },
                    duration_ms=duration_ms,
                    loop_decision="ok",
                ),
                None,
            )

        attempt = ctx.full_suite_retries_used + 1
        max_attempts = self.config.max_full_suite_retries
        if timed_out:
            detail = f"Command timed out after {self.config.full_test_timeout_s}s.\n{output[-2500:]}"
        elif crashed:
            detail = f"Test runner crashed (exit_code={rc}).\n{output[-3500:]}"
        else:
            detail = build_regression_excerpt(output, regressions)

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

    # ------------------------------------------------------------------
    # Observability Serialization
    # ------------------------------------------------------------------

    @staticmethod
    def _capture_prompt_trace(built: BuiltPrompt) -> PromptTrace:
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

    def _emit_trace(
        self,
        *,
        ctx: _RunContext,
        emitted_kind: str,
        execution_mode: str,
        batch_duration_ms: float,
        effective_built: BuiltPrompt,
        mem_before: MemoryTrace | None,
        resp: NormalizedLLMResponse,
        tool_traces: list[ToolExecutionTrace],
        parse_error: str | None,
    ) -> None:
        if ctx.active_sink is None or mem_before is None:
            return
        mem_after = self._capture_memory_trace(ctx.memory)
        ctx.active_sink.emit_step(
            StepTraceEvent(
                job_id=ctx.job_id,
                task_id=ctx.task_id,
                step_index=ctx.state.step_index,
                action_kind=emitted_kind,
                status=ctx.state.status.value,
                execution_mode=execution_mode,
                batch_duration_ms=batch_duration_ms,
                prompt=self._capture_prompt_trace(effective_built),
                memory_before=mem_before,
                memory_after=mem_after,
                llm_response=self._capture_llm_response_trace(resp),
                tool_executions=tool_traces,
                parse_error=parse_error,
                token_totals=ctx.state.token_totals.to_dict(),
            )
        )

    def _emit_step(self, step: StepRecord) -> None:
        if self.on_step is not None:
            self.on_step(step)
