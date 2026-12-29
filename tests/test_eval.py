"""Integration tests for the Evaluation Harness (loader, git sandbox, runner, reporter)."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.eval import (
    DefaultAgentFactory,
    EvalConfig,
    EvalReporter,
    EvalRunner,
    FailureCategory,
    TaskWorkspaceManager,
    build_task_id_mapping,
    load_tasks,
    save_task_id_mapping,
)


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


class MultiTaskMockLLM:
    """Scripts per-task behaviors based on the task prompt."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
    ) -> MockResponse:
        task_msg = messages[1]["content"]
        has_tool_obs = any(m.get("role") == "tool" for m in messages)
        if "PASS_TASK" in task_msg and not has_tool_obs:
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
        if "PASS_TASK" in task_msg and has_tool_obs:
            return MockResponse(content="Fixed mul() in calc.py.")

        # FAIL_TASK does not fix the bug -> verification test fails
        return MockResponse(content="Unable to fix.")


def test_eval_harness_end_to_end_with_git_snapshot(tmp_path: Path) -> None:
    snapshots = tmp_path / "snapshots"
    repo_dir = snapshots / "acme__calc"
    base_commit = _create_sample_repo(repo_dir)

    test_patch = (
        "diff --git a/test_calc.py b/test_calc.py\n"
        "index 0000000..1111111 100644\n"
        "--- a/test_calc.py\n"
        "+++ b/test_calc.py\n"
        "@@ -1,4 +1,4 @@\n"
        " from calc import mul\n"
        " \n"
        " def test_basic():\n"
        "-    assert mul(1, 0) == 1 or True\n"
        "+    assert mul(3, 4) == 12\n"
    )
    # Build an exact unified diff for test_patch using git diff on a temp copy
    # so line hashes/hunks apply cleanly across git versions.
    tmp_patch_repo = tmp_path / "patch_gen"
    _git(tmp_path, "clone", str(repo_dir), str(tmp_patch_repo))
    (tmp_patch_repo / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_basic():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    test_patch = _git(tmp_patch_repo, "diff") + "\n"

    tasks_file = tmp_path / "tasks.jsonl"
    tasks_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "instance_id": "acme__calc-1",
                        "repo": "acme/calc",
                        "base_commit": base_commit,
                        "problem_statement": "PASS_TASK: Fix mul(a, b) so it multiplies.",
                        "test_patch": test_patch,
                    }
                ),
                json.dumps(
                    {
                        "instance_id": "acme__calc-2",
                        "repo": "acme/calc",
                        "base_commit": base_commit,
                        "problem_statement": "FAIL_TASK: Fix mul(a, b) so it multiplies.",
                        "test_patch": test_patch,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    tasks = load_tasks(tasks_file)
    assert len(tasks) == 2

    out_dir = tmp_path / "results"
    ws_mgr = TaskWorkspaceManager(
        snapshots,
        test_command=f'"{sys.executable}" -m pytest -q',
        test_timeout_s=30,
    )
    reporter = EvalReporter(out_dir)
    runner = EvalRunner(
        workspace_manager=ws_mgr,
        agent_factory=DefaultAgentFactory(MultiTaskMockLLM()),
        reporter=reporter,
        config=EvalConfig(run_id="test-run", output_dir=out_dir, verify_tests=True),
    )

    summary = runner.run(tasks)
    assert summary.total_tasks == 2
    assert summary.passed_tasks == 1
    assert summary.pass_rate == 0.5
    assert summary.failure_breakdown == {FailureCategory.TEST_FAILURE.value: 1}
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.html").is_file()
    assert (out_dir / "trajectories" / "acme__calc-1.jsonl").is_file()
    assert (out_dir / "trajectories" / "acme__calc-2.jsonl").is_file()

    # Source snapshot must remain completely untouched
    assert "return a + b" in (repo_dir / "calc.py").read_text(encoding="utf-8")


def test_task_id_mapping_assigns_standard_ids_and_writes_json(tmp_path: Path) -> None:
    mapping = build_task_id_mapping(["fastapi__fastapi-10", "psf__requests-22"])
    assert mapping == {
        "task_1": "fastapi__fastapi-10",
        "task_2": "psf__requests-22",
    }

    out = save_task_id_mapping(
        ["fastapi__fastapi-10", "psf__requests-22"],
        tmp_path / "task_id_map.json",
    )
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded == mapping


def test_extract_missing_modules_catches_import_and_optional_assertions() -> None:
    from src.eval.sandbox import _extract_missing_modules

    sample = (
        "ModuleNotFoundError: No module named 'inline_snapshot'\n"
        "AssertionError: ujson must be installed to use UJSONResponse\n"
        "AssertionError: orjson must be installed to use ORJSONResponse\n"
    )
    assert _extract_missing_modules(sample) == ["inline_snapshot", "ujson", "orjson"]


def test_verify_patch_docker_installs_all_missing_modules_and_extra_packages(tmp_path: Path) -> None:
    from src.eval.models import EvalTask

    snap = tmp_path / "acme__demo"
    snap.mkdir()

    class FakeDockerManager:
        def __init__(self) -> None:
            self.installed_batches: list[list[str]] = []
            self.exec_calls = 0
            self.stopped: list[str] = []
            self._missing_seq = [
                "mod_one",
                "mod_two",
                "mod_three",
                "mod_four",
                "mod_five",
                "mod_six",
            ]

        def start_container(self, name_prefix: str = "devagent_verify") -> str:
            return "cid-verify"

        def copy_snapshot_to_container(self, container_id: str, source: Path, base_commit: str) -> None:
            pass

        def apply_patch_in_container(self, container_id: str, patch_text: str) -> tuple[bool, str]:
            return True, ""

        def setup_container_environment(
            self, container_id: str, repo_slug: str, *, configure_pytest: bool = True
        ) -> None:
            pass

        def install_packages_in_container(
            self, container_id: str, packages: list[str], *, timeout_s: int = 180
        ) -> tuple[bool, str]:
            self.installed_batches.append(list(packages))
            # Simulate one bad package failing the bulk extra_packages install while others succeed individually.
            if len(packages) > 1 and "badpkg==0.1" in packages:
                return False, "resolution error"
            if packages == ["badpkg==0.1"]:
                return False, "not found"
            return True, "ok"

        def exec_in_container(
            self,
            container_id: str,
            command: str,
            *,
            timeout_s: int = 120,
            env: dict[str, str] | None = None,
        ) -> tuple[int, str, str]:
            idx = self.exec_calls
            self.exec_calls += 1
            if idx < len(self._missing_seq):
                return 2, f"ModuleNotFoundError: No module named '{self._missing_seq[idx]}'", ""
            return 0, "1 passed", ""

        def stop_container(self, container_id: str) -> None:
            self.stopped.append(container_id)

    fake = FakeDockerManager()
    ws_mgr = TaskWorkspaceManager(tmp_path, use_docker=True, docker_manager=fake)  # type: ignore[arg-type]
    task = EvalTask(
        instance_id="acme__demo-1",
        repo="acme/demo",
        base_commit="HEAD",
        problem_statement="demo",
        test_patch="",
    )
    extra = ["pkg1==1.0", "badpkg==0.1", "pkg2==2.0", "pkg3==3.0", "pkg4==4.0", "pkg5==5.0"]
    res = ws_mgr.verify_patch(task, "", extra_packages=extra)

    assert res.passed is True
    assert res.exit_code == 0
    # Bulk attempt failed, so each extra package was retried individually.
    assert fake.installed_batches[0] == extra
    for pkg in extra:
        assert [pkg] in fake.installed_batches
    # All 6 sequential missing modules were auto-installed (exceeding the old cap of 4).
    for mod in fake._missing_seq:
        assert [mod.replace("_", "-")] in fake.installed_batches
    assert fake.exec_calls == 7
    assert fake.stopped == ["cid-verify"]
