"""End-to-end tests for Docker sandbox task execution and dataset snapshot isolation."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.eval import (
    DefaultAgentFactory,
    EvalConfig,
    EvalReporter,
    EvalRunner,
    TaskWorkspaceManager,
)
from src.eval.docker_sandbox import DockerSandboxManager
from src.eval.models import EvalTask
from src.tools.factory import create_default_registry


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _create_sample_repo(repo_dir: Path) -> str:
    repo_dir.mkdir(parents=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Tester")
    (repo_dir / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    (repo_dir / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_basic():\n    assert mul(1, 0) == 1 or True\n",
        encoding="utf-8",
    )
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial")
    return _git(repo_dir, "rev-parse", "HEAD")


@dataclass
class MockToolCall:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class MockResponse:
    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[MockToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40}
    )
    latency_ms: float = 5.0
    ttft_ms: float | None = 2.0


class DockerMockLLM:
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
    ) -> MockResponse:
        has_tool_obs = any(m.get("role") == "tool" for m in messages)
        if not has_tool_obs:
            return MockResponse(
                tool_calls=[
                    MockToolCall(
                        "c1",
                        "edit_file",
                        "{}",
                        {"path": "calc.py", "old_str": "return a + b", "new_str": "return a * b"},
                    )
                ]
            )
        return MockResponse(content="Fixed mul() inside Docker sandbox.")


def test_docker_sandbox_tools_and_eval_isolation(tmp_path: Path) -> None:
    mgr = DockerSandboxManager()
    try:
        mgr.ensure_docker_ready()
    except RuntimeError as exc:
        pytest.skip(f"Docker daemon not available: {exc}")

    snapshots = tmp_path / "snapshots"
    repo_dir = snapshots / "acme__calc"
    base_commit = _create_sample_repo(repo_dir)
    original_calc = (repo_dir / "calc.py").read_text(encoding="utf-8")

    # Build a real unified diff for test_patch.
    (repo_dir / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_basic():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    test_patch = _git(repo_dir, "diff")
    _git(repo_dir, "checkout", "--", "test_calc.py")

    task = EvalTask(
        instance_id="acme__calc-1",
        repo="acme/calc",
        base_commit=base_commit,
        problem_statement="Fix mul(a, b) in calc.py to multiply instead of add.",
        test_patch=test_patch,
    )

    ws_mgr = TaskWorkspaceManager(snapshots, use_docker=True)

    # 1. Verify tools operate inside the Docker container without mutating host snapshot.
    with ws_mgr.open_docker_workspace(task) as container_id:
        reg = create_default_registry(Path("/workspace"), docker_container=container_id)
        list_res = reg.get("list_dir").execute(path=".", depth=1)
        assert list_res.success
        assert "calc.py" in list_res.output

        shell_res = reg.get("run_shell").execute(command="python3 --version && pwd")
        assert shell_res.success
        assert "/workspace" in shell_res.output

        snap = ws_mgr.build_docker_environment_snapshot(container_id, "calc")
        assert "(unavailable)" not in snap.render()
        assert "calc.py" in snap.render()

        # Verify default DockerConfig enables network access ("bridge") for dependency installs.
        assert mgr.config.network_mode == "bridge"
        assert mgr.diff_installed_packages({"a": "1.0"}, {"a": "1.0", "b": "2.0", "c": "3.1"}) == [
            "b==2.0",
            "c==3.1",
        ]
        assert ws_mgr.capture_docker_new_packages(container_id) == []

    # 2. Verify full EvalRunner pipeline inside Docker (Container A + Container B verification).
    out_dir = tmp_path / "results"
    runner = EvalRunner(
        workspace_manager=ws_mgr,
        agent_factory=DefaultAgentFactory(DockerMockLLM()),
        reporter=EvalReporter(out_dir),
        config=EvalConfig(output_dir=out_dir, verify_tests=True),
    )
    summary = runner.run([task])
    assert summary.total_tasks == 1
    assert summary.passed_tasks == 1

    # 3. Confirm host dataset snapshot was never modified.
    assert (repo_dir / "calc.py").read_text(encoding="utf-8") == original_calc
    assert _git(repo_dir, "status", "--porcelain") == ""
