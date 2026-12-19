"""Unit tests for prompt assembly, schema serialization, snapshot, and token budgeting."""

from __future__ import annotations

from pathlib import Path

from src.memory import MemoryConfig, MemoryManager, TurnRecord
from src.prompt import (
    EnvironmentSnapshotBuilder,
    PromptBuilder,
    PromptConfig,
    ToolSchemaSerializer,
)
from src.tools import create_default_registry


def test_environment_snapshot_respects_ignore_and_depth(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "deep").mkdir()
    (tmp_path / "src" / "deep" / "too_deep.py").write_text("x=1", encoding="utf-8")
    (tmp_path / "README.md").write_text("hi", encoding="utf-8")

    snap = EnvironmentSnapshotBuilder(max_depth=2).build(tmp_path)
    rendered = snap.render()
    assert ".git" not in rendered
    assert "src/" in rendered
    assert "deep/" in rendered
    assert "too_deep.py" not in rendered
    assert "README.md" in rendered


def test_environment_snapshot_bfs_preserves_top_level_dirs(tmp_path: Path) -> None:
    (tmp_path / "docs_src").mkdir()
    for i in range(20):
        (tmp_path / "docs_src" / f"ex_{i:02d}").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\n", encoding="utf-8")

    # Small max_entries cap should still keep top-level siblings visible via BFS collection.
    snap = EnvironmentSnapshotBuilder(max_depth=2, max_entries=8).build(tmp_path)
    rendered = snap.render()
    assert "Shell:" in rendered
    assert "docs_src/" in rendered
    assert "scripts/" in rendered
    assert "pyproject.toml" in rendered


def test_tool_schema_serializer_supports_openai_and_text_react(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    openai_tools = ToolSchemaSerializer.to_openai_tools(reg)
    text_docs = ToolSchemaSerializer.to_text_react_docs(reg)

    assert len(openai_tools) == 6
    assert "read_file" in text_docs
    assert "edit_file" in text_docs


def test_prompt_builder_layering_prefix_stability_and_epilogue(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    snap = EnvironmentSnapshotBuilder().build(tmp_path)
    builder = PromptBuilder(
        registry=reg,
        env_snapshot=snap,
        config=PromptConfig(mode="native", epilogue_warning_threshold=3),
    )
    mem = MemoryManager("Fix bug")

    built_early = builder.build(task_prompt="Fix bug", memory=mem, step_index=0, max_steps=10)
    assert built_early.messages[0]["role"] == "system"
    assert built_early.messages[1]["role"] == "user"
    assert built_early.tools is not None
    assert not any("Budget Notice" in m["content"] for m in built_early.messages)

    mem.record_turn(
        TurnRecord(
            step_index=1,
            tool_call_id="call_1",
            tool_name="list_dir",
            tool_arguments={"path": "."},
            raw_observation="app.py",
            tool_success=True,
        )
    )
    built_late = builder.build(task_prompt="Fix bug", memory=mem, step_index=8, max_steps=10)
    # System role must ONLY appear at index 0 for chat-template compatibility.
    system_indices = [i for i, m in enumerate(built_late.messages) if m["role"] == "system"]
    assert system_indices == [0]
    # Prefix messages 0 and 1 remain identical for KV-cache reuse.
    assert built_late.messages[0] == built_early.messages[0]
    assert built_late.messages[1] == built_early.messages[1]
    assert any("Budget Notice" in m["content"] for m in built_late.messages)


def test_prompt_builder_triggers_memory_compaction_on_budget_overflow(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    snap = EnvironmentSnapshotBuilder().build(tmp_path)
    cfg = PromptConfig(
        mode="text_react",
        max_context_tokens=3328,
        max_output_tokens=512,
        budget_safety_reserve=256,
    )
    builder = PromptBuilder(registry=reg, env_snapshot=snap, config=cfg)
    mem = MemoryManager(
        "Fix bug",
        config=MemoryConfig(rolling_window_turns=6, min_rolling_turns=2),
    )

    for step in range(1, 7):
        mem.record_turn(
            TurnRecord(
                step_index=step,
                tool_name="read_file",
                tool_arguments={"path": f"file_{step}.py"},
                raw_observation=("x = 1234567890\n" * 40),
                tool_success=True,
            )
        )

    built = builder.build(task_prompt="Fix bug", memory=mem, step_index=6, max_steps=20)
    assert built.compactions_triggered >= 1
    assert built.estimated_tokens <= built.input_budget
    assert built.within_budget is True


def test_prompt_builder_places_working_memory_at_tail_for_kv_cache_stability(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    snap = EnvironmentSnapshotBuilder().build(tmp_path)
    builder = PromptBuilder(registry=reg, env_snapshot=snap, config=PromptConfig(mode="native"))
    mem = MemoryManager("Fix bug")

    mem.record_turn(
        TurnRecord(
            step_index=1,
            tool_call_id="c1",
            tool_name="list_dir",
            tool_arguments={"path": "."},
            raw_observation="app.py",
            tool_success=True,
        )
    )
    b1 = builder.build(task_prompt="Fix bug", memory=mem, step_index=1, max_steps=20)
    assert "[Working Memory]" in b1.messages[-1]["content"]

    mem.record_turn(
        TurnRecord(
            step_index=2,
            tool_call_id="c2",
            tool_name="read_file",
            tool_arguments={"path": "app.py"},
            raw_observation="1| x = 1",
            tool_success=True,
            metadata={"path": "app.py"},
        )
    )
    b2 = builder.build(task_prompt="Fix bug", memory=mem, step_index=2, max_steps=20)
    # Turn 1 messages (indices 0..3) stay byte-identical even though Working Memory changed.
    assert b2.messages[:4] == b1.messages[:4]
    assert "[Working Memory]" in b2.messages[-1]["content"]
