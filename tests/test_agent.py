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
    d_warn = detector.check_and_record(hist, "read_file", {"path": "a.py"})
    assert d_warn.decision == LoopDecision.NUDGE
    assert "4 times" in d_warn.message
    assert "Loop Guard Warning" in d_warn.message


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


def test_action_parser_parses_multiple_text_and_fenced_tool_calls(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    parser = ActionParser(reg)

    text_multi = parser.parse(
        FakeResponse(
            content=(
                "Inspecting both files.\n"
                '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>\n'
                '<tool_call>{"name": "list_dir", "arguments": {"path": "."}}</tool_call>'
            )
        )
    )
    assert text_multi.kind == ActionKind.TOOL_CALLS
    assert [c.name for c in text_multi.tool_calls] == ["read_file", "list_dir"]

    fenced_multi = parser.parse(
        FakeResponse(
            content=(
                '```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```\n'
                '```json\n{"name": "list_dir", "arguments": {"path": "."}}\n```'
            )
        )
    )
    assert fenced_multi.kind == ActionKind.TOOL_CALLS
    assert [c.name for c in fenced_multi.tool_calls] == ["read_file", "list_dir"]


def test_react_agent_executes_multiple_read_tools_in_parallel_and_groups_prompt(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("ALPHA = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("BETA = 2\n", encoding="utf-8")

    emitted: list[Any] = []

    class CaptureSink:
        def emit_step(self, event: Any) -> None:
            emitted.append(event)

    llm = ScriptedLLM(
        [
            FakeResponse(
                content="Reading both files and directory.",
                tool_calls=[
                    FakeToolCall("c1", "read_file", "{}", {"path": "a.py"}),
                    FakeToolCall("c2", "read_file", "{}", {"path": "b.py"}),
                    FakeToolCall("c3", "list_dir", "{}", {"path": "."}),
                ],
                finish_reason="tool_calls",
            ),
            FakeResponse(content="Read a.py, b.py, and repo root."),
        ]
    )
    agent = ReactAgent(
        llm_client=llm,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=5, max_tool_calls_per_step=8, parallel_read_tools=True),
        trace_sink=CaptureSink(),
    )
    state = agent.run("Inspect a.py, b.py, and root")
    assert state.status == AgentStatus.COMPLETED
    assert state.step_index == 2
    assert emitted[0].execution_mode == "parallel"
    assert [t.tool_name for t in emitted[0].tool_executions] == ["read_file", "read_file", "list_dir"]
    assert all(t.success for t in emitted[0].tool_executions)

    # Step 2's outbound prompt must group all 3 calls into ONE assistant message + 3 tool replies.
    step2_msgs = llm.calls[1]
    assistant_tool_msgs = [m for m in step2_msgs if m.get("role") == "assistant" and m.get("tool_calls")]
    assert len(assistant_tool_msgs) == 1
    assert [tc["id"] for tc in assistant_tool_msgs[0]["tool_calls"]] == ["c1", "c2", "c3"]
    tool_replies = [m for m in step2_msgs if m.get("role") == "tool"]
    assert [m["tool_call_id"] for m in tool_replies] == ["c1", "c2", "c3"]


def test_react_agent_runs_mixed_batch_sequentially_and_caps_overflow(tmp_path: Path) -> None:
    emitted: list[Any] = []

    class CaptureSink:
        def emit_step(self, event: Any) -> None:
            emitted.append(event)

    llm = ScriptedLLM(
        [
            FakeResponse(
                tool_calls=[
                    FakeToolCall("w1", "write_file", "{}", {"path": "out.txt", "content": "hello\n", "overwrite": True}),
                    FakeToolCall("r1", "read_file", "{}", {"path": "out.txt"}),
                    FakeToolCall("l1", "list_dir", "{}", {"path": "."}),
                ],
                finish_reason="tool_calls",
            ),
            FakeResponse(content="Done writing and reading."),
        ]
    )
    agent = ReactAgent(
        llm_client=llm,
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=5, max_tool_calls_per_step=2, parallel_read_tools=True),
        trace_sink=CaptureSink(),
    )
    state = agent.run("Write and read out.txt")
    assert state.status == AgentStatus.COMPLETED
    assert emitted[0].execution_mode == "sequential"
    execs = emitted[0].tool_executions
    assert len(execs) == 3
    assert execs[0].success is True
    assert execs[1].success is True and "hello" in execs[1].output
    assert execs[2].success is False and execs[2].loop_decision == "skipped"


def test_react_agent_forwards_parallel_tool_calls_flag(tmp_path: Path) -> None:
    seen_flags: list[bool | None] = []

    class FlagAwareLLM:
        def chat(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            tool_choice: str = "auto",
            stop: list[str] | None = None,
            parallel_tool_calls: bool | None = None,
        ) -> FakeResponse:
            seen_flags.append(parallel_tool_calls)
            return FakeResponse(content="Done.")

    ReactAgent(
        llm_client=FlagAwareLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=3, max_tool_calls_per_step=8),
    ).run("Hi")
    ReactAgent(
        llm_client=FlagAwareLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=3, max_tool_calls_per_step=1),
    ).run("Hi")
    assert seen_flags == [True, False]


def test_react_agent_records_final_answer_and_reasoning_tokens(tmp_path: Path) -> None:
    import json

    class ReasoningLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeResponse:
            return FakeResponse(
                content="All done.",
                reasoning_content="Checked carefully.",
                usage={
                    "prompt_tokens": 20,
                    "completion_tokens": 15,
                    "total_tokens": 35,
                    "completion_tokens_details": {"reasoning_tokens": 11},
                },
            )

    traj_path = tmp_path / "raw_trajectory.jsonl"
    state = ReactAgent(
        llm_client=ReasoningLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=3),
    ).run("Finish", trajectory_path=traj_path)

    assert state.status == AgentStatus.COMPLETED
    assert state.token_totals.reasoning_tokens == 11
    assert state.token_totals.to_dict()["reasoning_tokens"] == 11
    rows = [json.loads(line) for line in traj_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["assistant_content"] == "All done."
    assert rows[0]["reasoning_content"] == "Checked carefully."


def test_loop_guard_preserves_unrelated_reads_across_edits(tmp_path: Path) -> None:
    (tmp_path / "target.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "scratch.py").write_text("y = 1\n", encoding="utf-8")

    # Sequence: read target, edit scratch (unrelated), read target, edit scratch, read target -> must nudge!
    actions = [
        [FakeToolCall("c1", "read_file", "{}", {"path": "target.py"})],
        [FakeToolCall("c2", "edit_file", "{}", {"path": "scratch.py", "old_str": "y = 1", "new_str": "y = 2"})],
        [FakeToolCall("c3", "read_file", "{}", {"path": "target.py"})],
        [FakeToolCall("c4", "edit_file", "{}", {"path": "scratch.py", "old_str": "y = 2", "new_str": "y = 3"})],
        [FakeToolCall("c5", "read_file", "{}", {"path": "target.py"})],
    ]
    idx = 0

    class ScriptedLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeResponse:
            nonlocal idx
            if idx < len(actions):
                tcs = actions[idx]
                idx += 1
                return FakeResponse(tool_calls=tcs)
            return FakeResponse(content="Done.")

    state = ReactAgent(
        llm_client=ScriptedLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(max_steps=10),
    ).run("Test")
    assert state.status == AgentStatus.COMPLETED
    assert any(s.loop_nudge for s in state.steps if s.tool_name == "read_file")


def test_action_parser_reports_length_truncation_specifically(tmp_path: Path) -> None:
    parser = ActionParser(create_default_registry(tmp_path))
    parsed = parser.parse(FakeResponse(content="", finish_reason="length"))
    assert parsed.kind == ActionKind.PARSE_ERROR
    assert "finish_reason=length" in parsed.error_message


def test_verification_gate_blocks_premature_finish_until_existing_tests_pass(
    tmp_path: Path,
) -> None:
    import sys

    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_existing.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    py = sys.executable
    actions = [
        FakeResponse(tool_calls=[FakeToolCall("c1", "edit_file", "{}", {"path": "app.py", "old_str": "x = 1", "new_str": "x = 2"})]),
        FakeResponse(tool_calls=[FakeToolCall("c2", "write_file", "{}", {"path": "test_tmp.py", "content": "print('ok')\n"})]),
        FakeResponse(tool_calls=[FakeToolCall("c2b", "write_file", "{}", {"path": "tests/test_self.py", "content": "def test_s():\n    assert True\n"})]),
        # Premature finish #1: no passing test run and scratch script remains.
        FakeResponse(content="All done!"),
        # Run only the newly created test file — must NOT satisfy the gate!
        FakeResponse(tool_calls=[FakeToolCall("c3", "run_shell", "{}", {"command": f'"{py}" -m pytest tests/test_self.py -q'})]),
        FakeResponse(tool_calls=[FakeToolCall("c3b", "run_shell", "{}", {"command": f'"{py}" -c "import os; os.remove(\'test_tmp.py\')"' if sys.platform == "win32" else "rm test_tmp.py"})]),
        # Premature finish #2: only self-written test passed, no existing repo test passed.
        FakeResponse(content="Passed my new test!"),
        # Now run a pre-existing repo test file -> passes gate!
        FakeResponse(tool_calls=[FakeToolCall("c4", "run_shell", "{}", {"command": f'"{py}" -m pytest tests/test_existing.py -q'})]),
        FakeResponse(content="Verified against existing tests and cleaned."),
    ]
    idx = 0

    class GateLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeResponse:
            nonlocal idx
            resp = actions[min(idx, len(actions) - 1)]
            idx += 1
            return resp

    state = ReactAgent(
        llm_client=GateLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(
            max_steps=14,
            require_verification_before_finish=True,
            max_verification_nudges=3,
        ),
    ).run("Update app.py")
    assert state.status == AgentStatus.COMPLETED
    gate_msgs = [s.observation for s in state.steps if "Verification Gate:" in (s.observation or "")]
    assert len(gate_msgs) == 2
    assert "without running a passing test/check" in gate_msgs[0]
    assert "test_tmp.py" in gate_msgs[0]
    assert "only passed newly created or inline test(s)" in gate_msgs[1]


def test_full_repo_test_suite_hook_catches_regression_and_lets_agent_self_correct(
    tmp_path: Path,
) -> None:
    import sys

    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    # Pre-existing unrelated baseline failure must NOT block completion.
    (tmp_path / "tests" / "test_legacy_fail.py").write_text(
        "def test_old_broken():\n    assert False\n",
        encoding="utf-8",
    )

    actions = [
        # Step 1: introduce a regression (a - b instead of a + b).
        FakeResponse(
            tool_calls=[
                FakeToolCall("c1", "edit_file", "{}", {"path": "calc.py", "old_str": "return a + b", "new_str": "return a - b"})
            ]
        ),
        # Step 2: try to finish with broken code -> full-suite hook catches test_add regression!
        FakeResponse(content="Done!"),
        # Step 3: agent self-corrects calc.py after reading failure feedback.
        FakeResponse(
            tool_calls=[
                FakeToolCall("c2", "edit_file", "{}", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"})
            ]
        ),
        # Step 4: conclude again -> full-suite hook re-runs, 0 new regressions -> COMPLETED!
        FakeResponse(content="Fixed the regression and verified."),
    ]
    idx = 0

    class SelfCorrectLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeResponse:
            nonlocal idx
            resp = actions[min(idx, len(actions) - 1)]
            idx += 1
            return resp

    full_cmd = f'"{sys.executable}" -B -m pytest -q --tb=line --no-header --continue-on-collection-errors'
    state = ReactAgent(
        llm_client=SelfCorrectLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(
            max_steps=10,
            run_full_test_suite_on_finish=True,
            max_full_suite_retries=3,
            full_test_command=full_cmd,
            full_test_timeout_s=30,
        ),
    ).run("Update calc.py")

    assert state.status == AgentStatus.COMPLETED
    suite_steps = [s for s in state.steps if s.action_kind == "full_test_suite"]
    assert len(suite_steps) == 1
    assert "tests/test_calc.py::test_add" in suite_steps[0].observation
    # Pre-existing legacy failure must NOT be flagged as a new regression.
    assert "test_old_broken" not in suite_steps[0].observation
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_baseline_runs_before_loop_dumps_json_and_tracks_observability(tmp_path: Path) -> None:
    import json
    import sys

    ws = tmp_path / "repo"
    artifacts = tmp_path / "artifacts"
    ws.mkdir()
    (ws / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (ws / "tests").mkdir()
    (ws / "tests" / "test_calc.py").write_text(
        "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    (ws / "tests" / "test_legacy_fail.py").write_text(
        "def test_old_broken():\n    assert False\n",
        encoding="utf-8",
    )

    baseline_existed_before_first_llm_call = False
    actions = [
        FakeResponse(
            tool_calls=[
                FakeToolCall("c1", "edit_file", "{}", {"path": "calc.py", "old_str": "return a + b", "new_str": "return a + b  # ok"})
            ]
        ),
        FakeResponse(content="Done!"),
    ]
    idx = 0

    class ObservingLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeResponse:
            nonlocal idx, baseline_existed_before_first_llm_call
            if idx == 0:
                baseline_existed_before_first_llm_call = (artifacts / "baseline_tests.json").is_file()
            resp = actions[min(idx, len(actions) - 1)]
            idx += 1
            return resp

    full_cmd = f'"{sys.executable}" -B -m pytest -q --tb=line --no-header --continue-on-collection-errors'
    state = ReactAgent(
        llm_client=ObservingLLM(),
        registry=create_default_registry(ws),
        workspace_root=ws,
        config=AgentConfig(
            max_steps=6,
            run_baseline_before_loop=True,
            run_full_test_suite_on_finish=True,
            full_test_command=full_cmd,
            full_test_timeout_s=30,
            test_artifacts_dir=artifacts,
        ),
    ).run("Touch calc.py")

    assert state.status == AgentStatus.COMPLETED
    assert baseline_existed_before_first_llm_call is True
    base_json = json.loads((artifacts / "baseline_tests.json").read_text(encoding="utf-8"))
    post_json = json.loads((artifacts / "post_tests.json").read_text(encoding="utf-8"))
    assert base_json["failed_count"] == 1
    assert base_json["failed_tests"] == ["tests/test_legacy_fail.py::test_old_broken"]
    assert post_json["diff"]["new_regressions_count"] == 0
    assert post_json["diff"]["still_failing_count"] == 1
    assert state.test_observability is not None
    assert state.test_observability["baseline"]["counts"]["passed"] == 1
    assert state.test_observability["post"]["counts"]["passed"] == 1
    assert state.test_observability["diff"]["fixed_count"] == 0


def test_verification_gate_respects_custom_nudges_and_min_remaining_steps(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("X = 1\n", encoding="utf-8")

    # 1) Custom max_verification_nudges=1 blocks once then allows finish on the second attempt.
    actions_nudges = [
        FakeResponse(
            tool_calls=[
                FakeToolCall("e1", "edit_file", "{}", {"path": "app.py", "old_str": "X = 1", "new_str": "X = 2"})
            ]
        ),
        FakeResponse(content="First finish attempt"),
        FakeResponse(content="Second finish attempt"),
    ]
    idx = 0

    class NudgeLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeResponse:
            nonlocal idx
            r = actions_nudges[min(idx, len(actions_nudges) - 1)]
            idx += 1
            return r

    state = ReactAgent(
        llm_client=NudgeLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(
            max_steps=10,
            require_verification_before_finish=True,
            max_verification_nudges=1,
            verification_gate_min_remaining_steps=0,
        ),
    ).run("Edit app.py")
    assert state.status == AgentStatus.COMPLETED
    gate_msgs = [s.observation for s in state.steps if "Verification Gate:" in (s.observation or "")]
    assert len(gate_msgs) == 1

    # 2) Custom verification_gate_min_remaining_steps=3 bypasses gate when max_steps - step_index <= 3.
    (tmp_path / "app.py").write_text("X = 1\n", encoding="utf-8")
    idx = 0
    state_budget = ReactAgent(
        llm_client=NudgeLLM(),
        registry=create_default_registry(tmp_path),
        workspace_root=tmp_path,
        config=AgentConfig(
            max_steps=5,
            require_verification_before_finish=True,
            max_verification_nudges=5,
            verification_gate_min_remaining_steps=3,
        ),
    ).run("Edit app.py")
    assert state_budget.status == AgentStatus.COMPLETED
    gate_msgs_budget = [s.observation for s in state_budget.steps if "Verification Gate:" in (s.observation or "")]
    assert len(gate_msgs_budget) == 0
