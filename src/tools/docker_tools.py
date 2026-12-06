"""Docker-backed implementations of the default developer tools executing inside ``/workspace``."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from .filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from .sandbox import DEFAULT_IGNORE_DIRS
from .schema import BaseTool, ToolResult, ToolSpec
from .search import SearchCodeTool
from .shell import RunShellTool


def _docker_exec_python(
    container_id: str,
    script: str,
    payload: dict[str, Any],
    *,
    timeout_s: float = 30.0,
) -> tuple[bool, str, str]:
    """Run an inline Python helper inside ``container_id`` passing ``payload`` as JSON on stdin."""
    stdin_bytes = json.dumps(payload).encode("utf-8")
    try:
        raw = subprocess.run(
            ["docker", "exec", "-i", "-w", "/workspace", container_id, "python3", "-c", script],
            input=stdin_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "", f"Docker tool execution timed out after {timeout_s}s."

    stdout = raw.stdout.decode("utf-8", errors="replace")
    stderr = raw.stderr.decode("utf-8", errors="replace")
    if raw.returncode != 0:
        return False, stdout, stderr.strip() or stdout.strip() or f"Exited with {raw.returncode}"

    try:
        res = json.loads(stdout)
        return bool(res.get("ok", False)), str(res.get("output", "")), str(res.get("error", ""))
    except json.JSONDecodeError:
        return False, stdout, stderr.strip() or "Invalid JSON output from container tool helper."


_PATH_RESOLVE_PREAMBLE = """
import json, pathlib, sys
ROOT = pathlib.Path('/workspace').resolve()
IGNORE = {'.git','.hg','.svn','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.tox','.nox','.venv','venv','node_modules','dist','build','.eggs'}
def resolve_safe(raw_path, must_exist=False, allow_root=True):
    s = str(raw_path or '.').strip() or '.'
    p = pathlib.Path(s)
    if not p.is_absolute():
        p = ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError:
        raise ValueError(f"Path '{raw_path}' escapes workspace root '/workspace'.")
    if not allow_root and resolved == ROOT:
        raise ValueError(f"Path '{raw_path}' resolves to workspace root, which is not allowed.")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path not found in workspace: {resolved.relative_to(ROOT)}")
    return resolved
def rel(p):
    r = p.relative_to(ROOT)
    return '.' if str(r) == '.' else str(r).replace('\\\\', '/')
"""


class DockerListDirTool(BaseTool):
    """List directory contents inside the Docker container's ``/workspace``."""

    def __init__(self, container_id: str, max_entries: int = 200) -> None:
        self._container_id = container_id
        self._max_entries = max_entries

    @property
    def spec(self) -> ToolSpec:
        return ListDirTool._SPEC

    def execute(self, path: str = ".", depth: int = 2) -> ToolResult:
        script = _PATH_RESOLVE_PREAMBLE + """
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=True)
    if not target.is_dir():
        print(json.dumps({'ok': False, 'output': '', 'error': f"Path '{rel(target)}' is a file, not a directory. Use read_file instead."}))
        sys.exit(0)
    clamped_depth = max(1, min(int(req['depth']), 5))
    max_entries = int(req['max_entries'])
    lines = []
    truncated = False
    def walk(cur, d, prefix):
        global truncated
        if truncated or d > clamped_depth:
            return
        try:
            children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            lines.append(f"{prefix}[unreadable: {exc}]")
            return
        for child in children:
            if child.name in IGNORE:
                continue
            if len(lines) >= max_entries:
                truncated = True
                return
            is_d = child.is_dir()
            lines.append(f"{prefix}{child.name}{'/' if is_d else ''}")
            if is_d and d < clamped_depth:
                walk(child, d + 1, prefix + '  ')
    walk(target, 1, '')
    body = '\\n'.join(lines) if lines else '(empty directory)'
    if truncated:
        body += f"\\n... [truncated after {max_entries} entries]"
    out = f"Directory: {rel(target)} (depth={clamped_depth})\\n{body}"
    print(json.dumps({'ok': True, 'output': out, 'error': ''}))
except Exception as exc:
    print(json.dumps({'ok': False, 'output': '', 'error': str(exc)}))
"""
        ok, out, err = _docker_exec_python(
            self._container_id,
            script,
            {"path": path, "depth": depth, "max_entries": self._max_entries},
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None)


class DockerReadFileTool(BaseTool):
    """Read file slices inside the Docker container's ``/workspace``."""

    def __init__(self, container_id: str, max_lines: int = 250) -> None:
        self._container_id = container_id
        self._max_lines = max_lines

    @property
    def spec(self) -> ToolSpec:
        return ReadFileTool._SPEC

    def execute(self, path: str, start_line: int = 1, end_line: int | None = None) -> ToolResult:
        script = _PATH_RESOLVE_PREAMBLE + """
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=True, allow_root=False)
    if target.is_dir():
        print(json.dumps({'ok': False, 'output': '', 'error': f"Path '{rel(target)}' is a directory. Use list_dir instead."}))
        sys.exit(0)
    raw = target.read_bytes()
    if b'\\x00' in raw[:8192]:
        print(json.dumps({'ok': False, 'output': '', 'error': f"Cannot read binary file '{rel(target)}'."}))
        sys.exit(0)
    text = raw.decode('utf-8', errors='replace')
    lines = text.splitlines()
    total = len(lines)
    start = max(1, int(req['start_line']))
    max_lines = int(req['max_lines'])
    end = total if req['end_line'] is None else min(total, int(req['end_line']))
    if end - start + 1 > max_lines:
        end = start + max_lines - 1
    if total == 0:
        out = f"File: {rel(target)} (empty)"
    else:
        numbered = [f"{i}: {lines[i-1]}" for i in range(start, min(end, total) + 1)]
        out = f"File: {rel(target)} (lines {start}-{min(end, total)} of {total})\\n" + '\\n'.join(numbered)
    print(json.dumps({'ok': True, 'output': out, 'error': ''}))
except Exception as exc:
    print(json.dumps({'ok': False, 'output': '', 'error': str(exc)}))
"""
        ok, out, err = _docker_exec_python(
            self._container_id,
            script,
            {"path": path, "start_line": start_line, "end_line": end_line, "max_lines": self._max_lines},
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None)


class DockerEditFileTool(BaseTool):
    """Exact search-and-replace editing inside the Docker container's ``/workspace``."""

    def __init__(self, container_id: str) -> None:
        self._container_id = container_id

    @property
    def spec(self) -> ToolSpec:
        return EditFileTool._SPEC

    def execute(
        self,
        path: str,
        old_str: str,
        new_str: str,
        expected_occurrences: int = 1,
    ) -> ToolResult:
        script = _PATH_RESOLVE_PREAMBLE + """
import difflib
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=True, allow_root=False)
    if target.is_dir():
        print(json.dumps({'ok': False, 'output': '', 'error': f"Path '{rel(target)}' is a directory."}))
        sys.exit(0)
    raw = target.read_bytes()
    if b'\\x00' in raw[:8192]:
        print(json.dumps({'ok': False, 'output': '', 'error': f"Cannot edit binary file '{rel(target)}'."}))
        sys.exit(0)
    content = raw.decode('utf-8', errors='replace')
    old_s = req['old_str']
    new_s = req['new_str']
    expected = int(req['expected_occurrences'])
    count = content.count(old_s)
    if count == 0:
        print(json.dumps({'ok': False, 'output': '', 'error': f"old_str not found in '{rel(target)}'."}))
        sys.exit(0)
    if expected > 0 and count != expected:
        print(json.dumps({'ok': False, 'output': '', 'error': f"Found {count} occurrences of old_str in '{rel(target)}', expected {expected}."}))
        sys.exit(0)
    updated = content.replace(old_s, new_s, expected if expected > 0 else -1)
    target.write_text(updated, encoding='utf-8')
    diff = ''.join(difflib.unified_diff(
        content.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{rel(target)}",
        tofile=f"b/{rel(target)}",
    ))
    out = f"Edited {rel(target)} ({count} replacement(s)).\\n{diff}".strip()
    print(json.dumps({'ok': True, 'output': out, 'error': ''}))
except Exception as exc:
    print(json.dumps({'ok': False, 'output': '', 'error': str(exc)}))
"""
        ok, out, err = _docker_exec_python(
            self._container_id,
            script,
            {
                "path": path,
                "old_str": old_str,
                "new_str": new_str,
                "expected_occurrences": expected_occurrences,
            },
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None)


class DockerWriteFileTool(BaseTool):
    """Create or overwrite files inside the Docker container's ``/workspace``."""

    def __init__(self, container_id: str) -> None:
        self._container_id = container_id

    @property
    def spec(self) -> ToolSpec:
        return WriteFileTool._SPEC

    def execute(self, path: str, content: str, overwrite: bool = True) -> ToolResult:
        script = _PATH_RESOLVE_PREAMBLE + """
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=False, allow_root=False)
    if target.exists() and target.is_dir():
        print(json.dumps({'ok': False, 'output': '', 'error': f"Path '{rel(target)}' is a directory."}))
        sys.exit(0)
    if target.exists() and not req['overwrite']:
        print(json.dumps({'ok': False, 'output': '', 'error': f"File '{rel(target)}' already exists and overwrite=False."}))
        sys.exit(0)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req['content'], encoding='utf-8')
    n_lines = len(req['content'].splitlines())
    print(json.dumps({'ok': True, 'output': f"Wrote {rel(target)} ({n_lines} lines).", 'error': ''}))
except Exception as exc:
    print(json.dumps({'ok': False, 'output': '', 'error': str(exc)}))
"""
        ok, out, err = _docker_exec_python(
            self._container_id,
            script,
            {"path": path, "content": content, "overwrite": overwrite},
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None)


class DockerSearchCodeTool(BaseTool):
    """Regex code search inside the Docker container's ``/workspace``."""

    def __init__(
        self,
        container_id: str,
        default_max_results: int = 50,
        max_line_chars: int = 240,
    ) -> None:
        self._container_id = container_id
        self._default_max_results = default_max_results
        self._max_line_chars = max_line_chars

    @property
    def spec(self) -> ToolSpec:
        return SearchCodeTool._SPEC

    def execute(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int | None = None,
    ) -> ToolResult:
        if not pattern:
            return ToolResult(tool_name=self.spec.name, success=False, output="", error="pattern must be non-empty.")

        script = _PATH_RESOLVE_PREAMBLE + """
import fnmatch, os, re
req = json.loads(sys.stdin.read())
try:
    compiled = re.compile(req['pattern'])
except re.error as exc:
    print(json.dumps({'ok': False, 'output': '', 'error': f"Invalid regular expression '{req['pattern']}': {exc}"}))
    sys.exit(0)
try:
    target = resolve_safe(req['path'], must_exist=True)
    cap = max(1, min(int(req['max_results']), 200))
    max_chars = int(req['max_line_chars'])
    glob_pat = req['glob']
    hits = []
    truncated = False
    def scan_file(fpath):
        global truncated
        rel_p = rel(fpath)
        if glob_pat and not (fnmatch.fnmatch(fpath.name, glob_pat) or fnmatch.fnmatch(rel_p, glob_pat)):
            return
        try:
            raw = fpath.read_bytes()
            if b'\\x00' in raw[:8192]:
                return
            text = raw.decode('utf-8', errors='replace')
        except OSError:
            return
        for idx, line in enumerate(text.splitlines(), start=1):
            if compiled.search(line):
                snippet = line[:max_chars] + ('...' if len(line) > max_chars else '')
                hits.append(f"{rel_p}:{idx}: {snippet}")
                if len(hits) >= cap:
                    truncated = True
                    return
    if target.is_file():
        scan_file(target)
    else:
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE)
            for fn in sorted(filenames):
                if truncated:
                    break
                scan_file(pathlib.Path(dirpath) / fn)
            if truncated:
                break
    if not hits:
        print(json.dumps({'ok': True, 'output': 'No matches found.', 'error': ''}))
    else:
        out = '\\n'.join(hits)
        if truncated:
            out += f"\\n... [truncated at {cap} matches]"
        print(json.dumps({'ok': True, 'output': out, 'error': ''}))
except Exception as exc:
    print(json.dumps({'ok': False, 'output': '', 'error': str(exc)}))
"""
        cap = max(1, min(int(max_results or self._default_max_results), 200))
        ok, out, err = _docker_exec_python(
            self._container_id,
            script,
            {
                "pattern": pattern,
                "path": path,
                "glob": glob,
                "max_results": cap,
                "max_line_chars": self._max_line_chars,
            },
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None)


class DockerRunShellTool(BaseTool):
    """Execute shell commands inside the Docker container's ``/workspace``."""

    def __init__(
        self,
        container_id: str,
        default_timeout_s: int = 30,
        max_timeout_s: int = 300,
        max_output_bytes: int = 24_000,
    ) -> None:
        self._container_id = container_id
        self._default_timeout_s = default_timeout_s
        self._max_timeout_s = max_timeout_s
        self._max_output_bytes = max_output_bytes

    @property
    def spec(self) -> ToolSpec:
        return RunShellTool._SPEC

    def execute(self, command: str, timeout_s: int | None = None) -> ToolResult:
        if not command or not command.strip():
            return ToolResult(tool_name=self.spec.name, success=False, output="", error="command must be non-empty.")

        effective_timeout = max(
            1,
            min(int(timeout_s if timeout_s is not None else self._default_timeout_s), self._max_timeout_s),
        )
        args = [
            "docker",
            "exec",
            "-w",
            "/workspace",
            "-e",
            "CI=true",
            "-e",
            "GIT_TERMINAL_PROMPT=0",
            "-e",
            "PAGER=cat",
            "-e",
            "TERM=dumb",
            "-e",
            "PYTHONUNBUFFERED=1",
            self._container_id,
            "sh",
            "-c",
            command,
        ]
        try:
            raw = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=float(effective_timeout),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial = ""
            if isinstance(exc.stdout, bytes):
                partial = exc.stdout.decode("utf-8", errors="replace")
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output=partial[: self._max_output_bytes],
                error=f"Command timed out after {effective_timeout}s inside Docker sandbox.",
            )

        out = raw.stdout.decode("utf-8", errors="replace")
        err = raw.stderr.decode("utf-8", errors="replace")
        combined = "\n".join(part for part in (out.strip(), err.strip()) if part)
        if len(combined.encode("utf-8")) > self._max_output_bytes:
            combined = combined[: self._max_output_bytes] + "\n... [output truncated]"

        if raw.returncode != 0:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output=combined,
                error=f"Command exited with code {raw.returncode}",
            )
        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=combined or "(command succeeded with no output)",
        )
