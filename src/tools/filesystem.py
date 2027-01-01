"""Sandboxed filesystem tools: ``list_dir``, ``read_file``, ``edit_file``, and ``write_file``."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from .formatting import (
    build_edit_mismatch_hint,
    find_match_lines,
    find_unique_blankline_insensitive_span,
    format_line_numbered_slice,
)
from .sandbox import WorkspaceSandbox
from .schema import BaseTool, ToolParameter, ToolResult, ToolSpec


def _is_binary_bytes(raw: bytes) -> bool:
    """Return True if raw file bytes contain NULs indicating a binary file.

    Exists so read_file and edit_file fail cleanly instead of corrupting binary assets.
    """
    return b"\x00" in raw[:8192]


class ListDirTool(BaseTool):
    """List directory entries inside the sandboxed workspace up to a bounded depth."""

    _SPEC = ToolSpec(
        name="list_dir",
        description=(
            "List files and subdirectories inside the repository up to a bounded depth, "
            "automatically ignoring .git, __pycache__, .venv, and node_modules."
        ),
        parameters=(
            ToolParameter(
                name="path",
                param_type="string",
                description="Relative directory path inside workspace (defaults to '.').",
                required=False,
                default=".",
            ),
            ToolParameter(
                name="depth",
                param_type="integer",
                description="Maximum traversal depth (1-5, defaults to 2).",
                required=False,
                default=2,
            ),
        ),
        is_mutating=False,
        is_read_only=True,
    )

    def __init__(self, sandbox: WorkspaceSandbox, max_entries: int = 200) -> None:
        """Bind list_dir to a confined sandbox and an entry cap for prompt safety."""
        self._sandbox = sandbox
        self._max_entries = max_entries

    @property
    def spec(self) -> ToolSpec:
        """Return the declarative ToolSpec for list_dir."""
        return self._SPEC

    def execute(self, path: str = ".", depth: int = 2) -> ToolResult:
        """List directory contents bounded by depth and max_entries.

        Exists so the agent can explore repository layout without flooding context.
        """
        target = self._sandbox.resolve_path(path, must_exist=True)
        # Redirect model to read_file if it mistakenly passed a file path to list_dir.
        if not target.is_dir():
            rel = self._sandbox.relative_path(target)
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Path '{rel}' is a file, not a directory. Use read_file instead.",
            )

        clamped_depth = max(1, min(int(depth), 5))
        selected: set[Path] = set()
        truncated = False
        level_dirs: list[Path] = [target]

        # Collect entries level-by-level (BFS) so large subtrees never hide sibling entries.
        for depth_i in range(1, clamped_depth + 1):
            next_dirs: list[Path] = []
            for current in level_dirs:
                try:
                    children = sorted(
                        current.iterdir(),
                        key=lambda p: (not p.is_dir(), p.name.lower()),
                    )
                except OSError:
                    continue
                for child in children:
                    if self._sandbox.is_ignored(child):
                        continue
                    if len(selected) >= self._max_entries:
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

        lines: list[str] = []

        def _render(current: Path, prefix: str) -> None:
            """Render BFS-selected entries in standard indented hierarchy order."""
            try:
                children = sorted(
                    (p for p in current.iterdir() if p in selected),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError as exc:
                lines.append(f"{prefix}[unreadable: {exc}]")
                return
            for child in children:
                is_dir = child.is_dir()
                suffix = "/" if is_dir else ""
                lines.append(f"{prefix}{child.name}{suffix}")
                if is_dir:
                    _render(child, prefix + "  ")

        _render(target, "")
        rel_root = self._sandbox.relative_path(target)
        header = f"Directory: {rel_root} (depth={clamped_depth})"
        body = "\n".join(lines) if lines else "(empty directory)"
        # Append explicit truncation notice so the agent knows listing is partial.
        if truncated:
            body += f"\n... [truncated after {self._max_entries} entries]"

        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=f"{header}\n{body}",
            metadata={"path": rel_root, "count": len(lines), "truncated": truncated},
        )


class ReadFileTool(BaseTool):
    """Read line-numbered slices of a workspace file within line and byte caps."""

    _SPEC = ToolSpec(
        name="read_file",
        description=(
            "Read a file inside the repository with 1-based line numbers. "
            "Use start_line and end_line to inspect specific sections of large files."
        ),
        parameters=(
            ToolParameter(
                name="path",
                param_type="string",
                description="Relative path to the file inside the repository.",
                required=True,
            ),
            ToolParameter(
                name="start_line",
                param_type="integer",
                description="1-based start line (inclusive, defaults to 1).",
                required=False,
                default=1,
            ),
            ToolParameter(
                name="end_line",
                param_type="integer",
                description="1-based end line (inclusive, defaults to start_line + 199).",
                required=False,
                default=None,
            ),
        ),
        is_mutating=False,
        is_read_only=True,
    )

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        max_lines: int = 220,
        max_bytes: int = 20_000,
    ) -> None:
        """Configure sandbox and per-call line/byte output caps for read_file."""
        self._sandbox = sandbox
        self._max_lines = max_lines
        self._max_bytes = max_bytes

    @property
    def spec(self) -> ToolSpec:
        """Return the declarative ToolSpec for read_file."""
        return self._SPEC

    def execute(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> ToolResult:
        """Read a line-numbered slice from ``path`` inside the workspace.

        Exists to provide exact line numbers for edit_file while protecting context budget.
        """
        target = self._sandbox.resolve_path(path, must_exist=True, allow_root=False)
        rel = self._sandbox.relative_path(target)
        # Guide model to list_dir when it passes a directory path.
        if target.is_dir():
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Path '{rel}' is a directory, not a file. Use list_dir instead.",
            )

        raw = target.read_bytes()
        # Reject binary blobs before UTF-8 decoding to avoid unreadable garbage tokens.
        if _is_binary_bytes(raw):
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"File '{rel}' appears to be binary ({len(raw)} bytes) and cannot be read as text.",
            )

        text = raw.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        ok, output, err, metadata = format_line_numbered_slice(
            all_lines,
            rel_path=rel,
            start_line=start_line,
            end_line=end_line,
            max_lines=self._max_lines,
            max_bytes=self._max_bytes,
        )
        return ToolResult(
            tool_name=self.spec.name,
            success=ok,
            output=output,
            error=err,
            metadata=metadata,
        )


class EditFileTool(BaseTool):
    """Apply an exact, uniquely matched text replacement to an existing file."""

    _SPEC = ToolSpec(
        name="edit_file",
        description=(
            "Edit an existing file by replacing an exact unique occurrence of old_str with new_str. "
            "Include enough surrounding context lines so old_str matches exactly once."
        ),
        parameters=(
            ToolParameter(
                name="path",
                param_type="string",
                description="Relative path to the existing file inside the repository.",
                required=True,
            ),
            ToolParameter(
                name="old_str",
                param_type="string",
                description="Exact non-empty substring to replace (must occur exactly once).",
                required=True,
            ),
            ToolParameter(
                name="new_str",
                param_type="string",
                description="Replacement text (may be empty string to delete old_str).",
                required=True,
            ),
        ),
        is_mutating=True,
        is_read_only=False,
    )

    def __init__(self, sandbox: WorkspaceSandbox) -> None:
        """Bind edit_file to the workspace sandbox."""
        self._sandbox = sandbox

    @property
    def spec(self) -> ToolSpec:
        """Return the declarative ToolSpec for edit_file."""
        return self._SPEC

    def execute(self, path: str, old_str: str, new_str: str) -> ToolResult:
        """Replace a unique ``old_str`` occurrence with ``new_str`` and return a unified diff.

        Exists to force unambiguous, surgical code edits with clear mismatch feedback.
        """
        target = self._sandbox.resolve_path(path, must_exist=True, allow_root=False)
        rel = self._sandbox.relative_path(target)
        # Reject directories, empty match targets, and no-op replacements early.
        if target.is_dir():
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Path '{rel}' is a directory, not a file.",
            )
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

        raw = target.read_bytes()
        # Refuse editing binary files to prevent file corruption.
        if _is_binary_bytes(raw):
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"File '{rel}' appears to be binary and cannot be edited with edit_file.",
            )

        original = raw.decode("utf-8", errors="replace")
        # Normalize CRLF during matching so LF snippets still edit Windows CRLF files cleanly.
        uses_crlf = "\r\n" in original
        normalized_original = original.replace("\r\n", "\n") if uses_crlf else original
        normalized_old = old_str.replace("\r\n", "\n")
        normalized_new = new_str.replace("\r\n", "\n")

        count = normalized_original.count(normalized_old)
        match_mode = "exact"
        fallback_span: tuple[int, int] | None = None
        # When exact match misses, allow a safe unique blank-line/trailing-space fallback
        # (indentation and every non-blank line must still match verbatim).
        if count == 0:
            fallback_span = find_unique_blankline_insensitive_span(
                normalized_original, normalized_old
            )
            if fallback_span is not None:
                count = 1
                match_mode = "blankline_insensitive"
            else:
                hint = self._build_mismatch_hint(normalized_original, normalized_old)
                return ToolResult(
                    tool_name=self.spec.name,
                    success=False,
                    output="",
                    error=(
                        f"old_str not found in '{rel}'. Make sure indentation, whitespace, and "
                        f"context match the file exactly.{hint}"
                    ),
                    metadata={"path": rel, "match_count": 0},
                )

        # On ambiguous matches, report line numbers so the model adds surrounding context.
        if count > 1:
            line_nums = self._find_match_lines(normalized_original, normalized_old)
            lines_str = ", ".join(str(n) for n in line_nums[:10])
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=(
                    f"old_str matched {count} times in '{rel}' (starting at lines: {lines_str}). "
                    "Include more surrounding context lines so old_str matches uniquely."
                ),
                metadata={"path": rel, "match_count": count, "match_lines": line_nums},
            )

        if fallback_span is not None:
            start_char, end_char = fallback_span
            updated_normalized = (
                normalized_original[:start_char]
                + normalized_new
                + normalized_original[end_char:]
            )
        else:
            updated_normalized = normalized_original.replace(normalized_old, normalized_new, 1)
        # Preserve original CRLF line endings if the file used them.
        final_text = updated_normalized.replace("\n", "\r\n") if uses_crlf else updated_normalized
        target.write_bytes(final_text.encode("utf-8"))

        diff_lines = list(
            difflib.unified_diff(
                normalized_original.splitlines(keepends=True),
                updated_normalized.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
                n=3,
            )
        )
        diff_text = "".join(diff_lines).rstrip()
        syntax_note = ""
        if rel.endswith(".py"):
            import ast

            try:
                ast.parse(updated_normalized, filename=rel)
            except SyntaxError as exc:
                syntax_note = f"\nWARNING: SyntaxError in '{rel}' at line {exc.lineno}: {exc.msg}. Fix it immediately."
        mode_note = (
            " (matched ignoring blank-line/trailing-space differences)"
            if match_mode != "exact"
            else ""
        )
        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=f"Edited '{rel}'{mode_note}.\n{diff_text}{syntax_note}",
            metadata={
                "path": rel,
                "match_count": 1,
                "match_mode": match_mode,
                "modified": True,
                "syntax_error": bool(syntax_note),
            },
        )

    @staticmethod
    def _find_match_lines(text: str, needle: str) -> list[int]:
        """Locate 1-based start lines of every occurrence of ``needle`` in ``text``."""
        return find_match_lines(text, needle)

    @staticmethod
    def _build_mismatch_hint(text: str, needle: str) -> str:
        """Suggest line numbers matching the first non-empty line of a failed ``old_str``."""
        return build_edit_mismatch_hint(text, needle)


class WriteFileTool(BaseTool):
    """Create or overwrite a text file inside the sandboxed workspace."""

    _SPEC = ToolSpec(
        name="write_file",
        description=(
            "Create a new file or overwrite an existing file inside the repository. "
            "Automatically creates missing parent directories inside the workspace."
        ),
        parameters=(
            ToolParameter(
                name="path",
                param_type="string",
                description="Relative path to the file inside the repository.",
                required=True,
            ),
            ToolParameter(
                name="content",
                param_type="string",
                description="Full text content to write to the file.",
                required=True,
            ),
            ToolParameter(
                name="overwrite",
                param_type="boolean",
                description="Whether to overwrite if the file already exists (defaults to true).",
                required=False,
                default=True,
            ),
        ),
        is_mutating=True,
        is_read_only=False,
    )

    def __init__(self, sandbox: WorkspaceSandbox, max_bytes: int = 256_000) -> None:
        """Bind write_file to the workspace sandbox with a maximum payload byte limit."""
        self._sandbox = sandbox
        self._max_bytes = max_bytes

    @property
    def spec(self) -> ToolSpec:
        """Return the declarative ToolSpec for write_file."""
        return self._SPEC

    def execute(self, path: str, content: str, overwrite: bool = True) -> ToolResult:
        """Write ``content`` to ``path`` inside the workspace safely.

        Exists to allow creating new files or writing whole-file replacements within bounds.
        """
        target = self._sandbox.resolve_path(path, must_exist=False, allow_root=False)
        rel = self._sandbox.relative_path(target)
        # Refuse overwriting a directory or an existing file when overwrite=False.
        if target.exists() and target.is_dir():
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Path '{rel}' is an existing directory.",
            )
        if target.exists() and not overwrite:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"File '{rel}' already exists and overwrite=false.",
            )

        encoded = content.encode("utf-8")
        # Enforce max file size cap to prevent accidental multi-megabyte writes.
        if len(encoded) > self._max_bytes:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Content size ({len(encoded)} bytes) exceeds max allowed ({self._max_bytes} bytes).",
            )

        existed = target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        # Re-verify confinement after creating parent dirs in case of unexpected link resolution.
        self._sandbox.resolve_path(rel, must_exist=False, allow_root=False)
        target.write_bytes(encoded)
        line_count = len(content.splitlines())
        action = "Overwrote" if existed else "Created"
        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=f"{action} '{rel}' ({line_count} lines, {len(encoded)} bytes).",
            metadata={"path": rel, "lines": line_count, "bytes": len(encoded), "modified": True},
        )
