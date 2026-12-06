"""Deterministic unit tests for ReAct loop, state machine, parser, and loop guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.agent import (
    ActionKind,
    ActionParser,
    AgentConfig,
    AgentState,
    AgentStatus,
    LoopDecision,
    LoopDetector,
    LoopGuardConfig,
    ReactAgent,
)
from src.llm import ContextOverflowError
from src.prompt import PromptConfig
from src.tools import create_default_registry


@dataclass
class FakeToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class FakeResponse:
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[FakeToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}
    )
    latency_ms: float = 12.0
    ttft_ms: float | None = 4.0


class ScriptedLLM:
    def __init__(self, responses: list[FakeResponse | Exception]) -> None:
        self._queue = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
    ) -> FakeResponse:
        self.calls.append(messages)
        item = self._queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_agent_state_serialization_roundtrip(tmp_path: Path) -> None:
    state = AgentState(task_id="t1", user_prompt="fix bug", max_steps=10, step_index=1)
    state.status = AgentStatus.COMPLETED
    state.final_answer = "Done."
    out_file = state.save_jsonl(tmp_path / "state.jsonl")
    assert out_file.is_file()
    reloaded = AgentState.from_dict(state.to_dict())
    assert reloaded.task_id == "t1"
    assert reloaded.status == AgentStatus.COMPLETED
    assert reloaded.final_answer == "Done."


def test_action_parser_handles_native_text_and_errors(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    parser = ActionParser(reg)

    native_ok = parser.parse(
        FakeResponse(
            tool_calls=[FakeToolCall("c1", "list_dir", '{"path":"."}', {"path": "."})]
        )
    )
    assert native_ok.kind == ActionKind.TOOL_CALLS
    assert native_ok.tool_calls[0].name == "list_dir"

    text_ok = parser.parse(
        FakeResponse(content='Thought\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>')
    )
    assert text_ok.kind == ActionKind.TOOL_CALLS
    assert text_ok.tool_calls[0].arguments == {"path": "a.py", "start_line": 1, "end_line": None}

    bad_json = parser.parse(FakeResponse(content="<tool_call>{broken json}</tool_call>"))
    assert bad_json.kind == ActionKind.PARSE_ERROR

    unknown = parser.parse(
        FakeResponse(tool_calls=[FakeToolCall("c2", "no_such_tool", "{}", {})])
    )
    assert unknown.kind == ActionKind.PARSE_ERROR

    final = parser.parse(FakeResponse(content="All tests pass."))
    assert final.kind == ActionKind.FINAL_ANSWER


def test_loop_detector_nudges_and_stalls() -> None:
    detector = LoopDetector(LoopGuardConfig(repeat_nudge_threshold=2, repeat_stall_threshold=3))
    hist: list[str] = []

    d1 = detector.check_and_record(hist, "read_file", {"path": "a.py"})
    d2 = detector.check_and_record(hist, "read_file", {"path": "a.py"})
    d3 = detector.check_and_record(hist, "read_file", {"path": "a.py"})
    assert d1.decision == LoopDecision.OK
    assert d2.decision == LoopDecision.NUDGE
    assert d3.decision == LoopDecision.STALL


def test_loop_detector_detects_alternating_cycle() -> None:
    detector = LoopDetector(LoopGuardConfig(repeat_nudge_threshold=2, repeat_stall_threshold=4, cycle_stall_repeats=3))
    hist: list[str] = []
    decisions = []
    for i in range(6):
        name = "read_file" if i % 2 == 0 else "list_dir"
        args = {"path": "a.py"} if i % 2 == 0 else {"path": "."}
        decisions.append(detector.check_and_record(hist, name, args).decision)
    assert decisions[:-1] == [LoopDecision.OK] * 5
    assert decisions[-1] == LoopDecision.STALL


def test_loop_detector_catches_non_consecutive_window_repeats() -> None:
    detector = LoopDetector(
        LoopGuardConfig(
            window_size=12,
            window_repeat_nudge_threshold=3,
            window_repeat_stall_threshold=4,
        )
    )
    hist: list[str] = []
    # Interleave 3 distinct calls before repeating a.py across non-adjacent turns.
    assert detector.check_and_record(hist, "read_file", {"path": "a.py"}).decision == LoopDecision.OK
    assert detector.check_and_record(hist, "list_dir", {"path": "src"}).decision == LoopDecision.OK
    assert detector.check_and_record(hist, "read_file", {"path": "b.py"}).decision == LoopDecision.OK
    assert detector.check_and_record(hist, "read_file", {"path": "a.py"}).decision == LoopDecision.OK
    assert detector.check_and_record(hist, "list_dir", {"path": "tests"}).decision == LoopDecision.OK
    d_nudge = detector.check_and_record(hist, "read_file", {"path": "a.py"})
    assert d_nudge.decision == LoopDecision.NUDGE
    d_stall = detector.check_and_record(hist, "read_file", {"path": "a.py"})
    assert d_stall.decision == LoopDecision.STALL


def test_react_agent_happy_path_inspect_edit_verify(tmp_path: Path) -> None:
    target = tmp_path / "math_utils.py"
    target.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")

    llm = ScriptedLLM(
        [
            FakeResponse(
                tool_calls=[
                    FakeToolCall("c1", "read_file", '{"path": "math_utils.py"}', {"path": "math_utils.py"})
                ]
            ),
            FakeResponse(
                tool_calls=[
                    FakeToolCall(
                        "c2",
                        "edit_file",
                        "{}",
                        {"path": "math_utils.py", "old_str": "return a - b", "new_str": "return a + b"},
                    )
                ]
            ),
            FakeResponse(content="Fixed add() to use a + b."),
        ]
    )

    agent = ReactAgent(
        llm_client=llm,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=10),
    )
    state = agent.run("Fix add() in math_utils.py", trajectory_path=tmp_path / "traj.jsonl")
    assert state.status == AgentStatus.COMPLETED
    assert state.step_index == 3
    assert "return a + b" in target.read_text(encoding="utf-8")
    assert state.token_totals.total_tokens == 195
    assert (tmp_path / "traj.jsonl").is_file()


def test_react_agent_recovers_from_parse_error_and_tool_error(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    llm = ScriptedLLM(
        [
            FakeResponse(content="<tool_call>{bad}</tool_call>"),
            FakeResponse(
                tool_calls=[
                    FakeToolCall("c1", "edit_file", "{}", {"path": "a.py", "old_str": "nope", "new_str": "y"})
                ]
            ),
            FakeResponse(
                tool_calls=[
                    FakeToolCall("c2", "edit_file", "{}", {"path": "a.py", "old_str": "x = 1", "new_str": "x = 2"})
                ]
            ),
            FakeResponse(content="Updated x to 2."),
        ]
    )

    agent = ReactAgent(
        llm_client=llm,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
    )
    state = agent.run("Set x to 2")
    assert state.status == AgentStatus.COMPLETED
    assert state.consecutive_parse_errors == 0
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 2\n"


def test_react_agent_halts_on_stall_and_max_steps(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    repeat_call = FakeToolCall("c", "read_file", "{}", {"path": "a.py"})
    llm_stall = ScriptedLLM([FakeResponse(tool_calls=[repeat_call]) for _ in range(4)])

    agent_stall = ReactAgent(
        llm_client=llm_stall,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(
            max_steps=10,
            loop_guard=LoopGuardConfig(repeat_nudge_threshold=2, repeat_stall_threshold=3),
        ),
    )
    stalled = agent_stall.run("Inspect")
    assert stalled.status == AgentStatus.STALLED
    assert stalled.step_index == 3

    llm_max = ScriptedLLM(
        [
            FakeResponse(tool_calls=[FakeToolCall("1", "list_dir", "{}", {"path": "."})]),
            FakeResponse(tool_calls=[FakeToolCall("2", "read_file", "{}", {"path": "a.py"})]),
        ]
    )
    agent_max = ReactAgent(
        llm_client=llm_max,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=2),
    )
    maxed = agent_max.run("Inspect forever")
    assert maxed.status == AgentStatus.MAX_STEPS
    assert maxed.step_index == 2


def test_react_agent_recovers_from_context_overflow(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    llm = ScriptedLLM(
        [
            FakeResponse(tool_calls=[FakeToolCall("1", "read_file", "{}", {"path": "a.py"})]),
            FakeResponse(tool_calls=[FakeToolCall("2", "list_dir", "{}", {"path": "."})]),
            FakeResponse(tool_calls=[FakeToolCall("3", "read_file", "{}", {"path": "a.py"})]),
            ContextOverflowError("max_model_len exceeded"),
            FakeResponse(content="Recovered after emergency compaction."),
        ]
    )
    agent = ReactAgent(
        llm_client=llm,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=10, prompt=PromptConfig(mode="text_react")),
    )
    state = agent.run("Do task")
    assert state.status == AgentStatus.COMPLETED
    assert "Recovered" in state.final_answer


def test_react_agent_recovers_across_multiple_overflow_compactions(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    llm = ScriptedLLM(
        [
            FakeResponse(tool_calls=[FakeToolCall("1", "read_file", "{}", {"path": "a.py"})]),
            FakeResponse(tool_calls=[FakeToolCall("2", "list_dir", "{}", {"path": "."})]),
            FakeResponse(tool_calls=[FakeToolCall("3", "read_file", "{}", {"path": "a.py", "start_line": 1, "end_line": 1})]),
            ContextOverflowError("max_model_len exceeded round 1"),
            ContextOverflowError("max_model_len exceeded round 2"),
            FakeResponse(content="Recovered after progressive compaction."),
        ]
    )
    agent = ReactAgent(
        llm_client=llm,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=10, prompt=PromptConfig(mode="text_react")),
    )
    state = agent.run("Do task")
    assert state.status == AgentStatus.COMPLETED
    assert "Recovered after progressive compaction." in state.final_answer
