"""Unit and integration tests for the LangChain & LangGraph agent architecture."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from src.agent import (
    AgentConfig,
    AgentStatus,
    DeveloperLangChainTool,
    LLMClientChatModel,
    LangChainReactAgent,
    LoopGuardConfig,
    ReactAgent,
    StepMetricsCallbackHandler,
    ai_message_to_llm_response,
    create_chat_openai_model,
    ensure_chat_model,
    langchain_messages_to_openai,
    openai_messages_to_langchain,
    registry_to_langchain_tools,
    tool_result_to_message,
)
from src.agent.cli import _build_parser as build_agent_cli_parser
from src.eval.cli import _build_parser as build_eval_cli_parser
from src.observability import CompositeTraceSink, DiskStepTraceSink, EventBusStepSink, LiveEventBus
from src.prompt import PromptConfig
from src.tools import create_default_registry


class ScriptedBaseChatModel(BaseChatModel):
    """Pure LangChain ``BaseChatModel`` test double (does not implement LLMClientProtocol)."""

    responses: list[AIMessage] = Field(default_factory=list)
    recorded_messages: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)
    bound_kwargs: dict[str, Any] = Field(default_factory=dict)

    @property
    def _llm_type(self) -> str:
        return "scripted-lc-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self.bound_tools = list(tools)
        self.bound_kwargs = dict(kwargs)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_messages.append(list(messages))
        msg = self.responses.pop(0)
        return ChatResult(generations=[ChatGeneration(message=msg)])


@dataclass
class FakeRawToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class FakeRawResponse:
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[FakeRawToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, Any] = field(
        default_factory=lambda: {
            "prompt_tokens": 30,
            "completion_tokens": 10,
            "total_tokens": 40,
            "completion_tokens_details": {"reasoning_tokens": 4},
        }
    )
    latency_ms: float = 11.0
    ttft_ms: float | None = 3.0


class FakeLegacyLLMClient:
    def __init__(self, responses: list[FakeRawResponse]) -> None:
        self._queue = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
        parallel_tool_calls: bool | None = None,
    ) -> FakeRawResponse:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "parallel_tool_calls": parallel_tool_calls,
            }
        )
        return self._queue.pop(0)


def test_registry_to_langchain_tools_preserves_schemas_and_dispatch(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("line1\nline2\n", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    lc_tools = registry_to_langchain_tools(registry)
    assert len(lc_tools) == 6
    assert all(isinstance(t, DeveloperLangChainTool) for t in lc_tools)

    by_name = {t.name: t for t in lc_tools}
    assert by_name["read_file"].is_read_only is True
    assert by_name["read_file"].is_mutating is False
    assert by_name["edit_file"].is_mutating is True
    assert by_name["run_shell"].is_mutating is True

    # OpenAI schema matches original ToolSpec export identically.
    assert by_name["read_file"].to_openai_schema() == registry.get("read_file").spec.to_openai_schema()

    # Dispatch returns structured ToolResult and converts cleanly to ToolMessage with artifact.
    result = by_name["read_file"].dispatch_raw({"path": "hello.txt"})
    assert result.success is True
    assert "line1" in result.output
    tool_msg = tool_result_to_message(result, tool_call_id="tc_1")
    assert isinstance(tool_msg, ToolMessage)
    assert tool_msg.tool_call_id == "tc_1"
    assert tool_msg.artifact == result

    # Path escape never raises; becomes structured error ToolResult.
    escaped = by_name["read_file"].dispatch_raw({"path": "../outside.txt"})
    assert escaped.success is False
    assert escaped.error


def test_message_conversion_roundtrips_multi_tool_steps() -> None:
    raw_messages = [
        {"role": "system", "content": "System prompt"},
        {"role": "user", "content": "Inspect files"},
        {
            "role": "assistant",
            "content": "Checking both.",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "x = 1"},
        {"role": "tool", "tool_call_id": "c2", "name": "list_dir", "content": "a.py"},
    ]
    lc_msgs = openai_messages_to_langchain(raw_messages)
    assert isinstance(lc_msgs[0], SystemMessage)
    assert isinstance(lc_msgs[1], HumanMessage)
    assert isinstance(lc_msgs[2], AIMessage)
    assert [tc["id"] for tc in lc_msgs[2].tool_calls] == ["c1", "c2"]
    assert isinstance(lc_msgs[3], ToolMessage)
    assert isinstance(lc_msgs[4], ToolMessage)

    roundtrip = langchain_messages_to_openai(lc_msgs)
    assert roundtrip[0] == raw_messages[0]
    assert roundtrip[1] == raw_messages[1]
    assert roundtrip[2]["role"] == "assistant"
    assert [tc["id"] for tc in roundtrip[2]["tool_calls"]] == ["c1", "c2"]
    assert roundtrip[3] == raw_messages[3]
    assert roundtrip[4] == raw_messages[4]


def test_llm_client_chat_model_adapter_preserves_metadata_and_invalid_calls(tmp_path: Path) -> None:
    legacy = FakeLegacyLLMClient(
        [
            FakeRawResponse(
                content="",
                reasoning_content="thinking hard",
                tool_calls=[
                    FakeRawToolCall(
                        id="bad_1",
                        name="read_file",
                        arguments_raw="{broken",
                        arguments=None,
                        parse_error="Expecting property name",
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    model = ensure_chat_model(legacy)
    assert isinstance(model, LLMClientChatModel)

    tools = registry_to_langchain_tools(create_default_registry(tmp_path))
    bound = model.bind_tools(tools, parallel_tool_calls=True)
    ai_msg = bound.invoke([HumanMessage(content="Read a file")])

    assert isinstance(ai_msg, AIMessage)
    assert len(ai_msg.invalid_tool_calls) == 1
    assert ai_msg.additional_kwargs["reasoning_content"] == "thinking hard"
    assert legacy.calls[0]["parallel_tool_calls"] is True
    assert len(legacy.calls[0]["tools"]) == 6

    normalized = ai_message_to_llm_response(ai_msg)
    assert normalized.reasoning_content == "thinking hard"
    assert normalized.tool_calls[0].parse_error == "Expecting property name"
    assert normalized.usage["completion_tokens_details"]["reasoning_tokens"] == 4
    assert normalized.ttft_ms == 3.0


def test_native_langchain_base_chat_model_runs_langgraph_react_agent(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    target = workspace / "calc.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (workspace / "tests").mkdir()
    (workspace / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    py = sys.executable
    chat_model = ScriptedBaseChatModel(
        responses=[
            AIMessage(
                content="Reading calc.py and directory.",
                tool_calls=[
                    {"id": "r1", "name": "read_file", "args": {"path": "calc.py"}, "type": "tool_call"},
                    {"id": "r2", "name": "list_dir", "args": {"path": "."}, "type": "tool_call"},
                ],
                usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                additional_kwargs={"reasoning_content": "Inspect first"},
                response_metadata={"finish_reason": "tool_calls"},
            ),
            AIMessage(
                content="Fixing bug.",
                tool_calls=[
                    {
                        "id": "e1",
                        "name": "edit_file",
                        "args": {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"},
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 140, "output_tokens": 25, "total_tokens": 165},
                response_metadata={"finish_reason": "tool_calls"},
            ),
            AIMessage(
                content="Running existing tests.",
                tool_calls=[
                    {
                        "id": "s1",
                        "name": "run_shell",
                        "args": {"command": f'"{py}" -m pytest tests/test_calc.py -q'},
                        "type": "tool_call",
                    }
                ],
                usage_metadata={"input_tokens": 160, "output_tokens": 15, "total_tokens": 175},
                response_metadata={"finish_reason": "tool_calls"},
            ),
            AIMessage(
                content="Fixed add() and verified tests pass.",
                usage_metadata={"input_tokens": 180, "output_tokens": 12, "total_tokens": 192},
                response_metadata={"finish_reason": "stop"},
            ),
        ]
    )

    seen_callbacks: list[str] = []

    class CustomCallback(BaseCallbackHandler):
        def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
            seen_callbacks.append("llm_start")

    task_dir = tmp_path / "jobs" / "job-lc" / "task-1"
    bus = LiveEventBus()
    agent = LangChainReactAgent(
        chat_model=chat_model,
        registry=create_default_registry(workspace),
        workspace_root=workspace,
        config=AgentConfig(
            max_steps=10,
            require_verification_before_finish=True,
            prompt=PromptConfig(mode="native", max_context_tokens=16384),
        ),
        trace_sink=CompositeTraceSink([DiskStepTraceSink(task_dir), EventBusStepSink(bus, job_id="job-lc")]),
        callbacks=[CustomCallback()],
    )

    # Confirm compiled LangGraph graph contains all expected state-machine nodes.
    node_names = set(agent.graph.get_graph().nodes.keys())
    assert {"baseline", "build_prompt", "llm", "parse", "final_answer", "parse_error", "tools"} <= node_names

    state = agent.run("Fix add() in calc.py", task_id="task-1", job_id="job-lc")
    assert state.status == AgentStatus.COMPLETED
    assert state.step_index == 4
    assert "return a + b" in target.read_text(encoding="utf-8")
    assert state.token_totals.total_tokens == 120 + 165 + 175 + 192
    assert len(seen_callbacks) == 4
    assert chat_model.bound_kwargs.get("parallel_tool_calls") is True

    step1 = json.loads((task_dir / "step_0001.json").read_text(encoding="utf-8"))
    assert step1["execution_mode"] == "parallel"
    assert step1["llm_response"]["reasoning_content"] == "Inspect first"
    assert [t["tool_name"] for t in step1["tool_executions"]] == ["read_file", "list_dir"]


def test_zero_framework_and_langchain_subpackages_coexist_and_cli_flags_work(tmp_path: Path) -> None:
    from src.agent.langchain import LangChainReactAgent as LcAgent
    from src.agent.zero_framework import ZeroFrameworkReactAgent

    assert LcAgent is LangChainReactAgent
    assert ReactAgent is ZeroFrameworkReactAgent
    assert ReactAgent.framework == "zero_framework"
    assert LangChainReactAgent.framework == "langchain"

    model = ScriptedBaseChatModel(
        responses=[AIMessage(content="Done.", response_metadata={"finish_reason": "stop"})]
    )
    lc_agent = LangChainReactAgent(
        chat_model=model,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=3, loop_guard=LoopGuardConfig()),
    )
    assert lc_agent.run("Say done").status == AgentStatus.COMPLETED

    # Verify CLI parsers expose --framework and --provider cleanly.
    agent_args = build_agent_cli_parser().parse_args(
        [
            "--workspace",
            str(tmp_path),
            "--task",
            "hi",
            "--framework",
            "langchain",
            "--provider",
            "langchain_openai",
        ]
    )
    assert agent_args.framework == "langchain"
    assert agent_args.provider == "langchain_openai"
    eval_args = build_eval_cli_parser().parse_args(
        ["--framework", "langchain", "--provider", "langchain_openai"]
    )
    assert eval_args.framework == "langchain"
    assert eval_args.provider == "langchain_openai"


def test_create_chat_openai_model_constructs_without_network() -> None:
    llm = create_chat_openai_model(
        base_url="http://127.0.0.1:8002/v1",
        api_key="test-key",
        model="test-model",
        temperature=0.0,
        max_tokens=2048,
        enable_thinking=True,
    )
    assert isinstance(llm, BaseChatModel)
    assert llm.model_name == "test-model"


def test_step_metrics_callback_handler_records_errors_and_tools() -> None:
    cb = StepMetricsCallbackHandler()
    cb.on_tool_end("ok", run_id=None, name="read_file")  # type: ignore[arg-type]
    cb.on_llm_error(RuntimeError("boom"), run_id=None)  # type: ignore[arg-type]
    assert cb.tool_events == [{"event": "end", "name": "read_file"}]
    assert cb.llm_errors == ["RuntimeError: boom"]


def test_api_create_job_supports_agent_framework_selection_and_rerun(tmp_path: Path) -> None:
    import time

    from fastapi.testclient import TestClient

    from src.api import RemoteLLMService, create_app
    from src.jobs import JobDiskStore, JobManager, TaskCatalogService

    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "hello.py").write_text("x = 1\n", encoding="utf-8")

    def _client_factory() -> FakeLegacyLLMClient:
        return FakeLegacyLLMClient([FakeRawResponse(content="Checked with LangChain.")])

    store = JobDiskStore(tmp_path / "jobs")
    catalog = TaskCatalogService(
        task_id_map_path=tmp_path / "map.json",
        tasks_jsonl_path=tmp_path / "tasks.jsonl",
        snapshots_dir=tmp_path / "snaps",
    )
    manager = JobManager(
        store=store,
        catalog=catalog,
        event_bus=LiveEventBus(),
        client_factory=_client_factory,
        max_workers=1,
    )
    app = create_app(
        job_manager=manager,
        catalog=catalog,
        llm_service=RemoteLLMService(dotenv_path=tmp_path / ".env"),
        frontend_dist_dir=tmp_path / "no_dist",
    )

    with TestClient(app) as client:
        res = client.post(
            "/api/jobs",
            json={
                "name": "LangChain Job UI Test",
                "max_steps": 5,
                "mode": "native",
                "agent_framework": "langchain",
                "verify_tests": False,
                "tasks": [
                    {
                        "task_key": "lc_1",
                        "problem_statement": "Say ok",
                        "workspace_path": str(workspace),
                    }
                ],
            },
        )
        assert res.status_code == 201
        created = res.json()
        assert created["agent_framework"] == "langchain"
        job_id = created["job_id"]

        deadline = time.monotonic() + 15.0
        detail: dict[str, Any] = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/jobs/{job_id}").json()
            if detail["status"] in {"COMPLETED", "FAILED", "PARTIAL_FAILED"}:
                break
            time.sleep(0.1)

        assert detail["status"] == "COMPLETED"
        assert detail["tasks"][0]["final_answer"] == "Checked with LangChain."

        rerun_res = client.post(f"/api/jobs/{job_id}/rerun", json={"failed_only": False})
        assert rerun_res.status_code == 201
        assert rerun_res.json()["agent_framework"] == "langchain"

