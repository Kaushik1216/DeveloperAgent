"""Docker-backed implementations of the default developer tools executing inside ``/workspace``."""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any, Protocol

from .filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from .formatting import cap_head_tail_output
from .sandbox import DEFAULT_IGNORE_DIRS
from .schema import BaseTool, ToolResult, ToolSpec
from .search import SearchCodeTool
from .shell import RunShellTool


class ContainerExecutor(Protocol):
    """Dependency-inverted interface for running helpers and shell commands in a container."""

    def exec_python(
        self,
        script: str,
        payload: dict[str, Any],
        *,
        timeout_s: float = 30.0,
    ) -> tuple[bool, str, str, dict[str, Any]]:
        """Run a JSON-returning Python helper inside the container."""

    def exec_shell(
        self,
        command: str,
        *,
        timeout_s: float = 30.0,
    ) -> tuple[int | None, str, str, bool]:
        """Run a non-interactive shell command, returning (exit_code, stdout, stderr, timed_out)."""


class DockerCLIExecutor:
    """Default ``ContainerExecutor`` invoking ``docker exec`` against a running container."""

    def __init__(self, container_id: str, workspace_dir: str = "/workspace") -> None:
        self.container_id = container_id
        self.workspace_dir = workspace_dir

    def exec_python(
        self,
        script: str,
        payload: dict[str, Any],
        *,
        timeout_s: float = 30.0,
    ) -> tuple[bool, str, str, dict[str, Any]]:
        """Execute an inline Python helper inside ``container_id`` passing JSON on stdin."""
        stdin_bytes = json.dumps(payload).encode("utf-8")
        try:
            raw = subprocess.run(
                ["docker", "exec", "-i", "-w", self.workspace_dir, self.container_id, "python3", "-c", script],
                input=stdin_bytes,
                capture_output=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "", f"Docker tool execution timed out after {timeout_s}s.", {}

        stdout = raw.stdout.decode("utf-8", errors="replace")
        stderr = raw.stderr.decode("utf-8", errors="replace")
        if raw.returncode != 0:
            return False, stdout, stderr.strip() or stdout.strip() or f"Exited with {raw.returncode}", {}

        try:
            res = json.loads(stdout)
            meta = res.get("metadata") if isinstance(res.get("metadata"), dict) else {}
            return bool(res.get("ok", False)), str(res.get("output", "")), str(res.get("error", "")), meta
        except json.JSONDecodeError:
            return False, stdout, stderr.strip() or "Invalid JSON output from container tool helper.", {}

    def exec_shell(
        self,
        command: str,
        *,
        timeout_s: float = 30.0,
    ) -> tuple[int | None, str, str, bool]:
        """Execute ``sh -c command`` non-interactively inside the container."""
        eff_timeout = max(1, int(timeout_s))
        args = [
            "docker",
            "exec",
            "-w",
            self.workspace_dir,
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
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "PYTEST_ADDOPTS=-p no:anyio -W ignore::DeprecationWarning -W ignore::UserWarning -W ignore::pytest.PytestUnknownMarkWarning",
            self.container_id,
            "timeout",
            "-k",
            "5",
            str(eff_timeout),
            "sh",
            "-c",
            command,
        ]
        try:
            raw = subprocess.run(
                args,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=float(eff_timeout + 10),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else ""
            partial_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else ""
            return None, partial_out, partial_err, True

        stdout = raw.stdout.decode("utf-8", errors="replace")
        stderr = raw.stderr.decode("utf-8", errors="replace")
        if raw.returncode == 124:
            return None, stdout, stderr, True
        return raw.returncode, stdout, stderr, False


_IGNORE_LITERAL = repr(sorted(DEFAULT_IGNORE_DIRS))

_PATH_RESOLVE_PREAMBLE = f"""
import json, pathlib, sys
ROOT = pathlib.Path('/workspace').resolve()
IGNORE = set({_IGNORE_LITERAL})
def resolve_safe(raw_path, must_exist=False, allow_root=True):
    s = str(raw_path or '.').strip() or '.'
    p = pathlib.Path(s)
    if not p.is_absolute():
        p = ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(ROOT)
    except ValueError:
        raise ValueError(f"Path '{{raw_path}}' escapes workspace root '/workspace'.")
    if not allow_root and resolved == ROOT:
        raise ValueError(f"Path '{{raw_path}}' resolves to workspace root, which is not allowed.")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path not found in workspace: {{resolved.relative_to(ROOT)}}")
    return resolved
def rel(p):
    r = p.relative_to(ROOT)
    return '.' if str(r) == '.' else str(r).replace('\\\\', '/')
def emit(ok, output='', error='', metadata=None):
    print(json.dumps({{'ok': ok, 'output': output, 'error': error, 'metadata': metadata or {{}}}}))
"""


class DockerListDirTool(BaseTool):
    """List directory contents inside the Docker container's ``/workspace``."""

    def __init__(
        self,
        container_id: str,
        max_entries: int = 200,
        *,
        executor: ContainerExecutor | None = None,
    ) -> None:
        self._container_id = container_id
        self._max_entries = max_entries
        self._executor: ContainerExecutor = executor or DockerCLIExecutor(container_id)

    @property
    def spec(self) -> ToolSpec:
        return ListDirTool._SPEC

    def execute(self, path: str = ".", depth: int = 2) -> ToolResult:
        script = _PATH_RESOLVE_PREAMBLE + """
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=True)
    if not target.is_dir():
        emit(False, error=f"Path '{rel(target)}' is a file, not a directory. Use read_file instead.")
        sys.exit(0)
    clamped_depth = max(1, min(int(req['depth']), 5))
    max_entries = int(req['max_entries'])
    selected = set()
    truncated = False
    level_dirs = [target]
    for depth_i in range(1, clamped_depth + 1):
        next_dirs = []
        for cur in level_dirs:
            try:
                children = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except OSError:
                continue
            for child in children:
                if child.name in IGNORE:
                    continue
                if len(selected) >= max_entries:
                    truncated = True
                    break
                selected.add(child)
                if child.is_dir() and depth_i < clamped_depth:
                    next_dirs.append(child)
            if truncated:
                break
        if truncated or not next_dirs:
            break
        level_dirs = next_dirs
    lines = []
    def render(cur, prefix):
        try:
            children = sorted((p for p in cur.iterdir() if p in selected), key=lambda p: (not p.is_dir(), p.name.lower()))
        except OSError as exc:
            lines.append(f"{prefix}[unreadable: {exc}]")
            return
        for child in children:
            is_d = child.is_dir()
            lines.append(f"{prefix}{child.name}{'/' if is_d else ''}")
            if is_d:
                render(child, prefix + '  ')
    render(target, '')
    body = '\\n'.join(lines) if lines else '(empty directory)'
    if truncated:
        body += f"\\n... [truncated after {max_entries} entries]"
    rel_root = rel(target)
    out = f"Directory: {rel_root} (depth={clamped_depth})\\n{body}"
    emit(True, output=out, metadata={'path': rel_root, 'count': len(lines), 'truncated': truncated})
except Exception as exc:
    emit(False, error=str(exc))
"""
        ok, out, err, meta = self._executor.exec_python(
            script,
            {"path": path, "depth": depth, "max_entries": self._max_entries},
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None, metadata=meta)


class DockerReadFileTool(BaseTool):
    """Read line-numbered slices inside the Docker container's ``/workspace`` matching local ReadFileTool."""

    def __init__(
        self,
        container_id: str,
        max_lines: int = 220,
        max_bytes: int = 20_000,
        *,
        executor: ContainerExecutor | None = None,
    ) -> None:
        self._container_id = container_id
        self._max_lines = max_lines
        self._max_bytes = max_bytes
        self._executor: ContainerExecutor = executor or DockerCLIExecutor(container_id)

    @property
    def spec(self) -> ToolSpec:
        return ReadFileTool._SPEC

    def execute(self, path: str, start_line: int = 1, end_line: int | None = None) -> ToolResult:
        script = _PATH_RESOLVE_PREAMBLE + """
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=True, allow_root=False)
    rel_p = rel(target)
    if target.is_dir():
        emit(False, error=f"Path '{rel_p}' is a directory, not a file. Use list_dir instead.")
        sys.exit(0)
    raw = target.read_bytes()
    if b'\\x00' in raw[:8192]:
        emit(False, error=f"File '{rel_p}' appears to be binary ({len(raw)} bytes) and cannot be read as text.")
        sys.exit(0)
    text = raw.decode('utf-8', errors='replace')
    lines = text.splitlines()
    total = len(lines)
    start = int(req['start_line'])
    if start < 1:
        emit(False, error=f"start_line must be >= 1, got {start}.")
        sys.exit(0)
    if total == 0:
        emit(True, output=f"File: {rel_p} (0 lines, empty)", metadata={'path': rel_p, 'total_lines': 0, 'start_line': 1, 'end_line': 0})
        sys.exit(0)
    if start > total:
        emit(False, error=f"start_line ({start}) exceeds file length ({total} lines) for '{rel_p}'.")
        sys.exit(0)
    max_lines = int(req['max_lines'])
    max_bytes = int(req['max_bytes'])
    req_end = start + max_lines - 1 if req['end_line'] is None else int(req['end_line'])
    if req_end < start:
        emit(False, error=f"end_line ({req_end}) must be >= start_line ({start}).")
        sys.exit(0)
    eff_end = min(req_end, start + max_lines - 1, total)
    width = len(str(eff_end))
    formatted = []
    used_bytes = 0
    byte_capped = False
    actual_end = start - 1
    for i in range(start, eff_end + 1):
        rendered = f"{i:>{width}}| {lines[i-1]}"
        rbytes = len(rendered.encode('utf-8')) + 1
        if formatted and used_bytes + rbytes > max_bytes:
            byte_capped = True
            break
        formatted.append(rendered)
        used_bytes += rbytes
        actual_end = i
    notes = []
    if byte_capped:
        notes.append(f"output capped at {max_bytes} bytes")
    if actual_end < total:
        notes.append(f"more lines remain ({actual_end + 1}-{total})")
    footer = f"\\n... [{'; '.join(notes)}]" if notes else ''
    out = f"File: {rel_p} (lines {start}-{actual_end} of {total})\\n" + '\\n'.join(formatted) + footer
    emit(True, output=out, metadata={'path': rel_p, 'start_line': start, 'end_line': actual_end, 'total_lines': total, 'truncated': byte_capped or actual_end < total})
except Exception as exc:
    emit(False, error=str(exc))
"""
        ok, out, err, meta = self._executor.exec_python(
            script,
            {
                "path": path,
                "start_line": start_line,
                "end_line": end_line,
                "max_lines": self._max_lines,
                "max_bytes": self._max_bytes,
            },
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None, metadata=meta)


class DockerEditFileTool(BaseTool):
    """Exact search-and-replace editing inside Docker with CRLF preservation and mismatch hints."""

    def __init__(
        self,
        container_id: str,
        *,
        executor: ContainerExecutor | None = None,
    ) -> None:
        self._container_id = container_id
        self._executor: ContainerExecutor = executor or DockerCLIExecutor(container_id)

    @property
    def spec(self) -> ToolSpec:
        return EditFileTool._SPEC

    def execute(self, path: str, old_str: str, new_str: str) -> ToolResult:
        if not old_str:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error="old_str must be non-empty. Use write_file to create or overwrite a whole file.",
            )
        if old_str == new_str:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error="old_str and new_str are identical; no edit needed.",
            )

        script = _PATH_RESOLVE_PREAMBLE + """
import difflib
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=True, allow_root=False)
    rel_p = rel(target)
    if target.is_dir():
        emit(False, error=f"Path '{rel_p}' is a directory, not a file.")
        sys.exit(0)
    raw = target.read_bytes()
    if b'\\x00' in raw[:8192]:
        emit(False, error=f"File '{rel_p}' appears to be binary and cannot be edited with edit_file.")
        sys.exit(0)
    original = raw.decode('utf-8', errors='replace')
    uses_crlf = '\\r\\n' in original
    norm_orig = original.replace('\\r\\n', '\\n') if uses_crlf else original
    norm_old = req['old_str'].replace('\\r\\n', '\\n')
    norm_new = req['new_str'].replace('\\r\\n', '\\n')
    count = norm_orig.count(norm_old)
    match_mode = 'exact'
    fallback_span = None
    if count == 0:
        needle_nb = [ln.rstrip() for ln in norm_old.splitlines() if ln.strip()]
        if len(needle_nb) >= 2:
            orig_lines = norm_orig.splitlines(keepends=True)
            offsets = []
            pos_o = 0
            nb_entries = []
            for idx_o, raw_ln in enumerate(orig_lines):
                offsets.append(pos_o)
                pos_o += len(raw_ln)
                sr = raw_ln.rstrip('\\r\\n').rstrip()
                if sr.strip():
                    nb_entries.append((idx_o, sr))
            m_nb = len(needle_nb)
            found_spans = []
            for i_nb in range(len(nb_entries) - m_nb + 1):
                if all(nb_entries[i_nb + j_nb][1] == needle_nb[j_nb] for j_nb in range(m_nb)):
                    s_li = nb_entries[i_nb][0]
                    e_li = nb_entries[i_nb + m_nb - 1][0]
                    sc = offsets[s_li]
                    ec = offsets[e_li] + len(orig_lines[e_li])
                    if not norm_old.endswith('\\n') and orig_lines[e_li].endswith('\\n'):
                        ec -= 1
                    found_spans.append((sc, ec))
                    if len(found_spans) > 1:
                        break
            if len(found_spans) == 1:
                fallback_span = found_spans[0]
                count = 1
                match_mode = 'blankline_insensitive'
    if count == 0:
        first_non_empty = next((ln.strip() for ln in norm_old.splitlines() if ln.strip()), '')
        hint = ''
        if first_non_empty:
            flines = norm_orig.splitlines()
            cands = [i + 1 for i, ln in enumerate(flines) if first_non_empty in ln]
            if cands:
                shown = ', '.join(str(n) for n in cands[:5])
                anchor = cands[0]
                st = max(1, anchor - 1)
                en = min(len(flines), st + 11)
                w = len(str(en))
                snip = '\\n'.join(f"{ln_no:>{w}}| {flines[ln_no - 1]}" for ln_no in range(st, en + 1))
                hint = f" Hint: '{first_non_empty[:60]}' appears near line(s) {shown}.\\nActual file lines {st}-{en}:\\n{snip}"
        emit(False, error=f"old_str not found in '{rel_p}'. Make sure indentation, whitespace, and context match the file exactly.{hint}", metadata={'path': rel_p, 'match_count': 0})
        sys.exit(0)
    if count > 1:
        line_nums = []
        pos = 0
        while True:
            idx = norm_orig.find(norm_old, pos)
            if idx == -1:
                break
            line_nums.append(norm_orig.count('\\n', 0, idx) + 1)
            pos = idx + max(1, len(norm_old))
        lines_str = ', '.join(str(n) for n in line_nums[:10])
        emit(False, error=f"old_str matched {count} times in '{rel_p}' (starting at lines: {lines_str}). Include more surrounding context lines so old_str matches uniquely.", metadata={'path': rel_p, 'match_count': count, 'match_lines': line_nums})
        sys.exit(0)
    if fallback_span is not None:
        sc, ec = fallback_span
        updated_norm = norm_orig[:sc] + norm_new + norm_orig[ec:]
    else:
        updated_norm = norm_orig.replace(norm_old, norm_new, 1)
    final_text = updated_norm.replace('\\n', '\\r\\n') if uses_crlf else updated_norm
    target.write_bytes(final_text.encode('utf-8'))
    diff = ''.join(difflib.unified_diff(
        norm_orig.splitlines(keepends=True),
        updated_norm.splitlines(keepends=True),
        fromfile=f"a/{rel_p}",
        tofile=f"b/{rel_p}",
        n=3,
    )).rstrip()
    syntax_note = ''
    if rel_p.endswith('.py'):
        import ast
        try:
            ast.parse(updated_norm, filename=rel_p)
        except SyntaxError as exc:
            syntax_note = f"\\nWARNING: SyntaxError in '{rel_p}' at line {exc.lineno}: {exc.msg}. Fix it immediately."
    mode_note = " (matched ignoring blank-line/trailing-space differences)" if match_mode != 'exact' else ''
    emit(True, output=f"Edited '{rel_p}'{mode_note}.\\n{diff}{syntax_note}", metadata={'path': rel_p, 'match_count': 1, 'match_mode': match_mode, 'modified': True, 'syntax_error': bool(syntax_note)})
except Exception as exc:
    emit(False, error=str(exc))
"""
        ok, out, err, meta = self._executor.exec_python(
            script,
            {"path": path, "old_str": old_str, "new_str": new_str},
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None, metadata=meta)


class DockerWriteFileTool(BaseTool):
    """Create or overwrite files inside the Docker container's ``/workspace``."""

    def __init__(
        self,
        container_id: str,
        max_bytes: int = 256_000,
        *,
        executor: ContainerExecutor | None = None,
    ) -> None:
        self._container_id = container_id
        self._max_bytes = max_bytes
        self._executor: ContainerExecutor = executor or DockerCLIExecutor(container_id)

    @property
    def spec(self) -> ToolSpec:
        return WriteFileTool._SPEC

    def execute(self, path: str, content: str, overwrite: bool = True) -> ToolResult:
        encoded = content.encode("utf-8")
        if len(encoded) > self._max_bytes:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Content size ({len(encoded)} bytes) exceeds max allowed ({self._max_bytes} bytes).",
            )
        script = _PATH_RESOLVE_PREAMBLE + """
req = json.loads(sys.stdin.read())
try:
    target = resolve_safe(req['path'], must_exist=False, allow_root=False)
    rel_p = rel(target)
    if target.exists() and target.is_dir():
        emit(False, error=f"Path '{rel_p}' is an existing directory.")
        sys.exit(0)
    if target.exists() and not req['overwrite']:
        emit(False, error=f"File '{rel_p}' already exists and overwrite=false.")
        sys.exit(0)
    existed = target.exists()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(req['content'], encoding='utf-8')
    n_lines = len(req['content'].splitlines())
    n_bytes = len(req['content'].encode('utf-8'))
    action = 'Overwrote' if existed else 'Created'
    emit(True, output=f"{action} '{rel_p}' ({n_lines} lines, {n_bytes} bytes).", metadata={'path': rel_p, 'lines': n_lines, 'bytes': n_bytes, 'modified': True})
except Exception as exc:
    emit(False, error=str(exc))
"""
        ok, out, err, meta = self._executor.exec_python(
            script,
            {"path": path, "content": content, "overwrite": overwrite},
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None, metadata=meta)


class DockerSearchCodeTool(BaseTool):
    """Regex code search inside the Docker container's ``/workspace``."""

    def __init__(
        self,
        container_id: str,
        default_max_results: int = 50,
        max_line_chars: int = 240,
        *,
        executor: ContainerExecutor | None = None,
    ) -> None:
        self._container_id = container_id
        self._default_max_results = default_max_results
        self._max_line_chars = max_line_chars
        self._executor: ContainerExecutor = executor or DockerCLIExecutor(container_id)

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

        clean_glob = (
            None
            if glob is None or glob.strip().lower() in {"", "null", "none"}
            else glob.strip()
        )
        script = _PATH_RESOLVE_PREAMBLE + """
import fnmatch, os, re
req = json.loads(sys.stdin.read())
try:
    compiled = re.compile(req['pattern'])
except re.error as exc:
    emit(False, error=f"Invalid regular expression '{req['pattern']}': {exc}")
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
                snippet = line[:max_chars - 3] + '...' if len(line) > max_chars else line
                hits.append(f"{rel_p}:{idx}:{snippet}")
                if len(hits) >= cap:
                    truncated = True
                    return
    if target.is_file():
        scan_file(target)
    else:
        rel_target = rel(target)
        def path_priority(rel_p):
            # Prioritize source code over docs/, and English docs over translations.
            parts = rel_p.split('/')
            if parts[0] in {'docs', 'docs_src'}:
                if len(parts) >= 2 and parts[0] == 'docs' and parts[1] == 'en':
                    return (1, rel_p)
                return (2, rel_p)
            return (0, rel_p)
        candidates = []
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORE)
            for fn in sorted(filenames):
                fp = pathlib.Path(dirpath) / fn
                candidates.append((path_priority(rel(fp)), fp))
        if rel_target == '.':
            candidates.sort(key=lambda item: item[0])
        for _, fp in candidates:
            if truncated:
                break
            scan_file(fp)
    if not hits:
        emit(True, output=f"No matches found for /{req['pattern']}/ in '{rel(target)}'.", metadata={'matches': 0, 'truncated': False})
    else:
        out = '\\n'.join(hits)
        if truncated:
            out += f"\\n... [results capped at {cap} matches]"
        emit(True, output=out, metadata={'matches': len(hits), 'truncated': truncated})
except Exception as exc:
    emit(False, error=str(exc))
"""
        cap = max(1, min(int(max_results or self._default_max_results), 200))
        ok, out, err, meta = self._executor.exec_python(
            script,
            {
                "pattern": pattern,
                "path": path,
                "glob": clean_glob,
                "max_results": cap,
                "max_line_chars": self._max_line_chars,
            },
        )
        return ToolResult(tool_name=self.spec.name, success=ok, output=out, error=err or None, metadata=meta)


class DockerRunShellTool(BaseTool):
    """Execute shell commands inside the Docker container's ``/workspace``."""

    def __init__(
        self,
        container_id: str,
        default_timeout_s: int = 30,
        max_timeout_s: int = 300,
        max_output_bytes: int = 24_000,
        *,
        executor: ContainerExecutor | None = None,
    ) -> None:
        self._container_id = container_id
        self._default_timeout_s = default_timeout_s
        self._max_timeout_s = max_timeout_s
        self._max_output_bytes = max_output_bytes
        self._executor: ContainerExecutor = executor or DockerCLIExecutor(container_id)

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
        t0 = time.perf_counter()
        returncode, out, err, timed_out = self._executor.exec_shell(
            command,
            timeout_s=float(effective_timeout),
        )
        duration_ms = (time.perf_counter() - t0) * 1000.0
        combined_raw = "\n".join(part for part in (out.strip(), err.strip()) if part)
        capped, was_truncated = cap_head_tail_output(
            combined_raw,
            self._max_output_bytes,
            label="Docker shell output",
        )

        if timed_out:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output=capped,
                error=f"Command timed out after {effective_timeout}s inside Docker sandbox.",
                metadata={
                    "command": command,
                    "timed_out": True,
                    "exit_code": None,
                    "truncated": was_truncated,
                },
                duration_ms=duration_ms,
            )

        exit_code = returncode if returncode is not None else -1
        header = f"exit_code={exit_code}"
        combined = f"{header}\n{capped}" if capped else header
        return ToolResult(
            tool_name=self.spec.name,
            success=(exit_code == 0),
            output=combined,
            error=None if exit_code == 0 else f"Command exited with code {exit_code}.",
            metadata={
                "command": command,
                "timed_out": False,
                "exit_code": exit_code,
                "truncated": was_truncated,
            },
            duration_ms=duration_ms,
        )
