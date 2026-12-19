"""Unit tests for three-tier memory manager, truncator, and trajectory store."""

from __future__ import annotations

import json
from pathlib import Path

from src.memory import (
    MemoryConfig,
    MemoryManager,
    ObservationTruncator,
    TrajectoryStore,
    TurnRecord,
)


def test_observation_truncator_preserves_head_and_tail() -> None:
    lines = [f"line {i}" for i in range(1, 51)]
    raw = "\n".join(lines)
    truncator = ObservationTruncator(max_lines=10, max_bytes=10_000, head_lines_ratio=0.4)
    out = truncator.truncate(raw)

    assert "line 1" in out
    assert "line 4" in out
    assert "line 50" in out
    assert "omitted 40 lines" in out


def test_observation_truncator_clamps_long_byte_lines() -> None:
    raw = "A" * 1000 + "\n" + "Z" * 1000
    truncator = ObservationTruncator(max_lines=20, max_bytes=400, head_lines_ratio=0.5)
    out = truncator.truncate(raw)
    assert len(out.encode("utf-8")) <= 420
    assert out.startswith("A")
    assert out.endswith("Z")
    assert "omitted" in out


def test_trajectory_store_persists_full_raw_output_append_only(tmp_path: Path) -> None:
    traj_file = tmp_path / "traj.jsonl"
    store = TrajectoryStore(traj_file)
    huge = "\n".join(f"row_{i}" for i in range(300))
    store.append(
        TurnRecord(
            step_index=1,
            tool_name="run_shell",
            tool_arguments={"command": "pytest"},
            raw_observation=huge,
            tool_success=False,
        )
    )
    lines = traj_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["raw_observation"] == huge


def test_memory_manager_evicts_stale_reads_and_compacts(tmp_path: Path) -> None:
    traj_file = tmp_path / "run.jsonl"
    cfg = MemoryConfig(rolling_window_turns=4, min_rolling_turns=2)
    mem = MemoryManager("Fix bug in foo.py", config=cfg, trajectory_path=traj_file)

    mem.record_turn(
        TurnRecord(
            step_index=1,
            tool_name="read_file",
            tool_arguments={"path": "foo.py"},
            raw_observation="1| def f(): return 1\n" * 20,
            tool_success=True,
            metadata={"path": "foo.py"},
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=2,
            tool_name="edit_file",
            tool_arguments={"path": "foo.py", "old_str": "1", "new_str": "2"},
            raw_observation="Edited 'foo.py'.",
            tool_success=True,
            metadata={"path": "foo.py", "modified": True},
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=3,
            tool_name="run_shell",
            tool_arguments={"command": "pytest"},
            raw_observation="FAILED tests/test_foo.py::test_x\n1 failed",
            tool_success=False,
            metadata={"exit_code": 1},
        )
    )

    snap = mem.build_snapshot()
    assert "foo.py" in mem.pinned.modified_files
    assert "foo.py" in mem.pinned.inspected_files
    assert len(mem.pinned.recent_failures) == 1
    assert snap.active_turns[0].evicted is True
    assert snap.active_turns[0].observation == "[evicted stale read of foo.py; re-read if needed]"

    # Add 3 more steps so total=6 > rolling_window_turns=4 -> Tier 3 compacted history activates
    for step in (4, 5, 6):
        mem.record_turn(
            TurnRecord(
                step_index=step,
                tool_name="list_dir",
                tool_arguments={"path": "."},
                raw_observation="foo.py",
                tool_success=True,
            )
        )

    snap2 = mem.build_snapshot()
    assert snap2.compacted_turn_count == 2
    assert len(snap2.active_turns) == 4
    assert "Compacted History" in snap2.working_memory_text

    assert mem.compact_one_step() is True
    snap3 = mem.build_snapshot()
    assert len(snap3.active_turns) == 2


def test_memory_manager_uses_optional_summarizer_fallback() -> None:
    class FakeSummarizer:
        def __init__(self) -> None:
            self.calls = 0

        def summarize(self, turns: list[TurnRecord], existing_summary: str) -> str:
            self.calls += 1
            return f"Summarized {len(turns)} turns cleanly."

    summarizer = FakeSummarizer()
    cfg = MemoryConfig(rolling_window_turns=2, min_rolling_turns=2)
    mem = MemoryManager("Task", config=cfg, summarizer=summarizer)
    for step in range(1, 6):
        mem.record_turn(
            TurnRecord(
                step_index=step,
                tool_name="list_dir",
                tool_arguments={"path": "."},
                raw_observation="dir",
                tool_success=True,
            )
        )

    assert mem.compact_one_step() is True
    assert summarizer.calls == 1
    snap = mem.build_snapshot()
    assert "Summarized 3 turns cleanly." in snap.working_memory_text


def test_memory_defaults_retain_turns_and_preserve_search_pattern() -> None:
    # Default Tier-2 rolling window stays >= 20 turns so early file reads stay visible under spare budget.
    default_cfg = MemoryConfig()
    assert default_cfg.rolling_window_turns >= 20

    mem = MemoryManager("Fix bug", config=MemoryConfig(rolling_window_turns=1, min_rolling_turns=1))
    mem.record_turn(
        TurnRecord(
            step_index=1,
            tool_name="search_code",
            tool_arguments={"pattern": "release", "path": "scripts", "glob": "*.py"},
            raw_observation="No matches",
            tool_success=True,
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=2,
            tool_name="list_dir",
            tool_arguments={"path": "."},
            raw_observation="scripts/",
            tool_success=True,
        )
    )
    snap = mem.build_snapshot()
    assert "'release' in scripts glob='*.py'" in snap.working_memory_text


def test_memory_keeps_multi_tool_step_atomic_during_compaction() -> None:
    cfg = MemoryConfig(rolling_window_turns=3, min_rolling_turns=1)
    mem = MemoryManager("Task", config=cfg)
    for call_id in ("c1", "c2"):
        mem.record_turn(
            TurnRecord(
                step_index=1,
                tool_call_id=call_id,
                tool_name="read_file",
                tool_arguments={"path": f"{call_id}.py"},
                raw_observation="ok",
                tool_success=True,
            )
        )
    for call_id in ("c3", "c4"):
        mem.record_turn(
            TurnRecord(
                step_index=2,
                tool_call_id=call_id,
                tool_name="read_file",
                tool_arguments={"path": f"{call_id}.py"},
                raw_observation="ok",
                tool_success=True,
            )
        )

    # Window=3 gives raw split_idx=1 (inside step 1), so boundary must advance past step 1.
    snap = mem.build_snapshot()
    assert snap.compacted_turn_count == 2
    assert [t.step_index for t in snap.active_turns] == [2, 2]


def test_memory_compacted_history_preserves_outcome_summaries() -> None:
    from src.tools.filesystem import ReadFileTool

    # Default truncator caps must be >= ReadFileTool caps so reads aren't silently gutted mid-file.
    default_cfg = MemoryConfig()
    assert default_cfg.max_observation_lines >= 220
    assert default_cfg.max_observation_bytes >= 20_000
    assert default_cfg.rolling_window_turns >= 60

    mem = MemoryManager("Task", config=MemoryConfig(rolling_window_turns=1, min_rolling_turns=1))
    mem.record_turn(
        TurnRecord(
            step_index=1,
            tool_name="run_shell",
            tool_arguments={"command": "find . -name '*.rs'"},
            raw_observation="exit_code=0",
            tool_success=True,
            metadata={"exit_code": 0},
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=2,
            tool_name="search_code",
            tool_arguments={"pattern": "rust", "path": "."},
            raw_observation="No matches found for /rust/ in '.'.",
            tool_success=True,
            metadata={"matches": 0, "truncated": False},
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=3,
            tool_name="read_file",
            tool_arguments={"path": "app.py", "start_line": 10, "end_line": 40},
            raw_observation="10| x = 1",
            tool_success=True,
            metadata={"path": "app.py", "start_line": 10, "end_line": 40, "total_lines": 100},
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=4,
            tool_name="list_dir",
            tool_arguments={"path": "."},
            raw_observation="app.py",
            tool_success=True,
            metadata={"count": 12, "truncated": True},
        )
    )
    mem.record_turn(
        TurnRecord(
            step_index=5,
            tool_name="edit_file",
            tool_arguments={"path": "app.py"},
            raw_observation="Edited 'app.py'.",
            tool_success=True,
            metadata={"path": "app.py", "modified": True},
        )
    )
    snap = mem.build_snapshot()
    assert "empty output" in snap.working_memory_text
    assert "0 matches" in snap.working_memory_text
    assert "lines 10-40/100" in snap.working_memory_text
    assert "12 entries, truncated" in snap.working_memory_text
    assert ReadFileTool.__init__.__defaults__ is not None
