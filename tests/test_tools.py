"""Unit tests for sandboxed developer tools, path confinement, and registry."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from src.tools import (
    EditFileTool,
    ListDirTool,
    PathEscapeError,
    ReadFileTool,
    RunShellTool,
    SearchCodeTool,
    ToolRegistry,
    WorkspaceSandbox,
    WriteFileTool,
    create_default_registry,
)


def test_sandbox_rejects_traversal_and_outside_paths(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "a.py").write_text("x = 1\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    sandbox = WorkspaceSandbox(ws)
    assert sandbox.resolve_path("a.py", must_exist=True) == (ws / "a.py").resolve()

    with pytest.raises(PathEscapeError):
        sandbox.resolve_path("../secret.txt")
    with pytest.raises(PathEscapeError):
        sandbox.resolve_path(str(outside))
    with pytest.raises(PathEscapeError):
        sandbox.resolve_path(".", allow_root=False)


def test_sandbox_rejects_symlink_escape_when_supported(tmp_path: Path) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    link = ws / "escape_link.txt"
    try:
        os.symlink(outside, link)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host")

    sandbox = WorkspaceSandbox(ws)
    with pytest.raises(PathEscapeError):
        sandbox.resolve_path("escape_link.txt")


def test_sandbox_rejects_symlink_escape_via_realpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ws = tmp_path / "repo"
    ws.mkdir()
    link = ws / "sneaky_link.py"
    link.write_text("placeholder", encoding="utf-8")
    outside = tmp_path / "outside.py"

    sandbox = WorkspaceSandbox(ws)
    real_realpath = os.path.realpath

    def fake_realpath(p: object) -> str:
        if Path(str(p)) == link:
            return str(outside)
        return real_realpath(p)  # type: ignore[arg-type]

    monkeypatch.setattr(os.path, "realpath", fake_realpath)
    with pytest.raises(PathEscapeError):
        sandbox.resolve_path("sneaky_link.py")


def test_registry_schema_and_validation_catches_bool_for_int(tmp_path: Path) -> None:
    reg = create_default_registry(tmp_path)
    schemas = reg.to_openai_schemas()
    names = {s["function"]["name"] for s in schemas}
    assert {"list_dir", "search_code", "read_file", "edit_file", "write_file", "run_shell"} == names

    missing = reg.dispatch("read_file", {})
    assert not missing.success
    assert "Missing required parameter 'path'" in (missing.error or "")

    bad_type = reg.dispatch("read_file", {"path": "x.py", "start_line": True})
    assert not bad_type.success
    assert "expected integer" in (bad_type.error or "")

    unknown_arg = reg.dispatch("read_file", {"path": "x.py", "bogus": 1})
    assert not unknown_arg.success
    assert "Unknown parameter" in (unknown_arg.error or "")

    unknown_tool = reg.dispatch("nonexistent_tool", {})
    assert not unknown_tool.success
    assert "Unknown tool" in (unknown_tool.error or "")


def test_list_dir_and_read_file(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("ignored", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02\x03")

    sandbox = WorkspaceSandbox(tmp_path)
    list_res = ListDirTool(sandbox).execute(path=".", depth=2)
    assert list_res.success
    assert ".git" not in list_res.output
    assert "pkg/" in list_res.output
    assert "mod.py" in list_res.output

    read_res = ReadFileTool(sandbox).execute(path="pkg/mod.py", start_line=2, end_line=3)
    assert read_res.success
    assert "2| line2" in read_res.output
    assert "3| line3" in read_res.output
    assert "1| line1" not in read_res.output

    bin_res = ReadFileTool(sandbox).execute(path="bin.dat")
    assert not bin_res.success
    assert "binary" in (bin_res.error or "").lower()


def test_edit_file_unique_mismatch_and_ambiguous(tmp_path: Path) -> None:
    target = tmp_path / "calc.py"
    target.write_text("def a():\n    return 1\n\ndef b():\n    return 1\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(tmp_path)
    editor = EditFileTool(sandbox)

    ambiguous = editor.execute(path="calc.py", old_str="    return 1", new_str="    return 2")
    assert not ambiguous.success
    assert "matched 2 times" in (ambiguous.error or "")
    assert "2, 5" in (ambiguous.error or "")

    missing = editor.execute(path="calc.py", old_str="def c():\n    return 1", new_str="x")
    assert not missing.success
    assert "not found" in (missing.error or "")

    ok = editor.execute(
        path="calc.py",
        old_str="def b():\n    return 1",
        new_str="def b():\n    return 42",
    )
    assert ok.success
    assert "-    return 1" in ok.output
    assert "+    return 42" in ok.output
    assert "return 42" in target.read_text(encoding="utf-8")


def test_write_file_creates_parents_and_respects_overwrite(tmp_path: Path) -> None:
    sandbox = WorkspaceSandbox(tmp_path)
    writer = WriteFileTool(sandbox)

    r1 = writer.execute(path="sub/dir/hello.py", content="print('hi')\n")
    assert r1.success
    assert (tmp_path / "sub" / "dir" / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"

    r2 = writer.execute(path="sub/dir/hello.py", content="other", overwrite=False)
    assert not r2.success
    assert "overwrite=false" in (r2.error or "")


def test_search_code_python_fallback_and_caps(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("needle_secret", encoding="utf-8")
    (tmp_path / "a.py").write_text("alpha\nneedle_one\nneedle_two\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("needle_txt\n", encoding="utf-8")

    sandbox = WorkspaceSandbox(tmp_path)
    searcher = SearchCodeTool(sandbox, use_ripgrep=False)

    res = searcher.execute(pattern="needle_.*", glob="*.py", max_results=1)
    assert res.success
    assert "a.py:2:needle_one" in res.output
    assert "capped at 1" in res.output
    assert ".git" not in res.output

    bad_re = searcher.execute(pattern="[unclosed")
    assert not bad_re.success
    assert "Invalid regular expression" in (bad_re.error or "")

    # Ensure stringified "null"/"none" globs from LLM tool calls do not match literal filenames.
    null_glob_res = searcher.execute(pattern="needle_one", glob="null")
    assert null_glob_res.success
    assert "a.py:2:needle_one" in null_glob_res.output

    spec_validated = searcher.spec.validate_arguments({"pattern": "needle_one", "glob": "null"})
    assert spec_validated["glob"] is None


def test_run_shell_success_env_and_timeout(tmp_path: Path) -> None:
    sandbox = WorkspaceSandbox(tmp_path)
    shell = RunShellTool(sandbox, default_timeout_s=5)

    cmd = f'"{sys.executable}" -c "import os; print(os.environ.get(\'CI\'), os.environ.get(\'PAGER\'))"'
    res = shell.execute(command=cmd)
    assert res.success
    assert "true cat" in res.output
    assert res.metadata["exit_code"] == 0

    fail_res = shell.execute(command=f'"{sys.executable}" -c "import sys; sys.exit(3)"')
    assert not fail_res.success
    assert fail_res.metadata["exit_code"] == 3

    timeout_res = shell.execute(
        command=f'"{sys.executable}" -c "import time; time.sleep(10)"',
        timeout_s=1,
    )
    assert not timeout_res.success
    assert timeout_res.metadata["timed_out"] is True
    assert "timed out" in (timeout_res.error or "").lower()


def test_docker_run_shell_preserves_tail_on_truncation() -> None:
    from src.tools.docker_tools import DockerRunShellTool

    class FakeContainerExec:
        def exec_python(self, script: str, payload: dict[str, object], *, timeout_s: float = 30.0):
            return True, "", "", {}

        def exec_shell(self, command: str, *, timeout_s: float = 30.0):
            head = "HEAD_" + ("a" * 300)
            tail = "FAILED test_important_assertion"
            return 1, f"{head}\n{'m' * 600}\n{tail}", "", False

    tool = DockerRunShellTool("fake-cid", max_output_bytes=400, executor=FakeContainerExec())
    res = tool.execute("pytest")
    assert not res.success
    assert "HEAD_" in res.output
    assert "FAILED test_important_assertion" in res.output
    assert "truncated" in res.output


def test_search_code_prioritizes_source_over_docs_and_list_dir_uses_bfs(tmp_path: Path) -> None:
    (tmp_path / "docs" / "de").mkdir(parents=True)
    (tmp_path / "docs" / "de" / "guide.md").write_text("TargetSymbol\n" * 5, encoding="utf-8")
    (tmp_path / "docs" / "en").mkdir(parents=True)
    (tmp_path / "docs" / "en" / "guide.md").write_text("TargetSymbol\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text("class TargetSymbol:\n    pass\n", encoding="utf-8")

    sandbox = WorkspaceSandbox(tmp_path)
    searcher = SearchCodeTool(sandbox, use_ripgrep=False)
    res = searcher.execute(pattern="TargetSymbol", max_results=2)
    assert res.success
    lines = res.output.splitlines()
    assert lines[0].startswith("pkg/core.py:")
    assert lines[1].startswith("docs/en/guide.md:")

    # BFS list_dir should preserve top-level siblings even with a tiny entry cap.
    (tmp_path / "docs_src").mkdir()
    for i in range(15):
        (tmp_path / "docs_src" / f"ex_{i:02d}").mkdir()
    list_res = ListDirTool(sandbox, max_entries=6).execute(path=".", depth=2)
    assert list_res.success
    assert "docs/" in list_res.output
    assert "docs_src/" in list_res.output
    assert "pkg/" in list_res.output

    reg = create_default_registry(tmp_path, shell_timeout_s=30)
    shell_tool = reg.get("run_shell")
    assert shell_tool._max_timeout_s == 60  # type: ignore[attr-defined]


def test_edit_file_warns_on_python_syntax_error(tmp_path: Path) -> None:
    target = tmp_path / "broken.py"
    target.write_text("def f():\n    return 1\n", encoding="utf-8")
    res = EditFileTool(WorkspaceSandbox(tmp_path)).execute(
        path="broken.py",
        old_str="return 1",
        new_str="return (1",
    )
    assert res.success
    assert res.metadata["syntax_error"] is True
    assert "WARNING: SyntaxError" in res.output


def test_edit_file_blankline_fallback_and_line_numbered_mismatch_hint(tmp_path: Path) -> None:
    target = tmp_path / "script.py"
    target.write_text(
        "def main():\n"
        "    a = 1\n"
        "\n"
        "    b = 2\n"
        "\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    editor = EditFileTool(WorkspaceSandbox(tmp_path))

    # Wrong indentation must NOT auto-match and MUST return actual file lines with numbers.
    wrong_indent = editor.execute(
        path="script.py",
        old_str="    def main():\n        a = 1\n        return a + b",
        new_str="    def main():\n        return 0",
    )
    assert not wrong_indent.success
    assert "Actual file lines" in (wrong_indent.error or "")
    assert "1| def main():" in (wrong_indent.error or "")

    # Exact code & indentation ignoring blank lines MUST uniquely match (like task_1).
    ok_nb = editor.execute(
        path="script.py",
        old_str="def main():\n    a = 1\n    b = 2\n    return a + b",
        new_str="def main():\n    return 3",
    )
    assert ok_nb.success
    assert ok_nb.metadata["match_mode"] == "blankline_insensitive"
    assert target.read_text(encoding="utf-8") == "def main():\n    return 3\n"

    # Ambiguous blank-line matches (0 exact, 2 blank-line-insensitive) must be rejected safely.
    dup = tmp_path / "dup.py"
    dup.write_text("x = 1\n\ny = 2\n\nx = 1\n\n\ny = 2\n", encoding="utf-8")
    ambig = editor.execute(
        path="dup.py",
        old_str="x = 1\ny = 2",
        new_str="z = 3",
    )
    assert not ambig.success


def test_workspace_manager_python_executable_preserves_scoped_pytest(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    from src.eval.sandbox import TaskWorkspaceManager
    from src.jobs.executor import JobManager
    from src.jobs.models import JobManifest

    mgr = TaskWorkspaceManager(tmp_path, use_docker=False, python_executable="/opt/sandbox/bin/python")
    scoped = mgr._build_scoped_test_command("+++ b/tests/test_target.py\n")
    assert "/opt/sandbox/bin/python" in scoped
    assert '"tests/test_target.py"' in scoped

    monkeypatch.setenv("REMOTE_SANDBOX_PYTHON", "/opt/sandbox/bin/python")  # type: ignore[attr-defined]
    manifest = JobManifest(job_id="j1", name="n", execution_backend="venv")
    cfg = JobManager()._build_agent_config(manifest, llm_client=object(), use_docker=False)  # type: ignore[arg-type]
    assert "/opt/sandbox/bin/python" in (cfg.full_test_command or "")


