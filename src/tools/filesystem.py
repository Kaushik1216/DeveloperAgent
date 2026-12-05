"""Sandboxed filesystem tools: ``list_dir``, ``read_file``, ``edit_file``, and ``write_file``."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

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
        lines: list[str] = []
        truncated = False

        def _walk(current: Path, current_depth: int, prefix: str) -> None:
            """Recursively emit sorted tree lines until max depth or entry cap."""
            nonlocal truncated
            # Stop descending once entry budget is exhausted or depth exceeds limit.
            if truncated or current_depth > clamped_depth:
                return
            try:
                children = sorted(
                    current.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError as exc:
                lines.append(f"{prefix}[unreadable: {exc}]")
                return

            for child in children:
                # Skip VCS, cache, and virtualenv dirs to keep output high-signal.
                if self._sandbox.is_ignored(child):
                    continue
                # Stop collecting entries once max_entries is reached and flag truncation.
                if len(lines) >= self._max_entries:
                    truncated = True
                    return
                is_dir = child.is_dir()
                suffix = "/" if is_dir else ""
                lines.append(f"{prefix}{child.name}{suffix}")
                # Recurse into subdirectories when remaining depth allows.
                if is_dir and current_depth < clamped_depth:
                    _walk(child, current_depth + 1, prefix + "  ")

        _walk(target, 1, "")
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
        max_lines: int = 250,
        max_bytes: int = 24_000,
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
        total_lines = len(all_lines)

        # Enforce 1-based line indexing so reported line numbers match editor conventions.
        if start_line < 1:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"start_line must be >= 1, got {start_line}.",
            )

        # Return explicit empty-file notice instead of failing start_line > total_lines.
        if total_lines == 0:
            return ToolResult(
                tool_name=self.spec.name,
                success=True,
                output=f"File: {rel} (0 lines, empty)",
                metadata={"path": rel, "total_lines": 0, "start_line": 1, "end_line": 0},
            )

        # Report file length when start_line overshoots EOF so model can re-request valid range.
        if start_line > total_lines:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"start_line ({start_line}) exceeds file length ({total_lines} lines) for '{rel}'.",
            )

        requested_end = end_line if end_line is not None else start_line + self._max_lines - 1
        # Reject inverted ranges cleanly.
        if requested_end < start_line:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"end_line ({requested_end}) must be >= start_line ({start_line}).",
            )

        effective_end = min(requested_end, start_line + self._max_lines - 1, total_lines)
        width = len(str(effective_end))
        formatted_lines: list[str] = []
        used_bytes = 0
        byte_capped = False
        actual_end = start_line - 1

        for idx in range(start_line, effective_end + 1):
            line_text = all_lines[idx - 1]
            rendered = f"{idx:>{width}}| {line_text}"
            rendered_bytes = len(rendered.encode("utf-8")) + 1
            # Stop before exceeding byte cap (always keeping at least the first requested line).
            if formatted_lines and used_bytes + rendered_bytes > self._max_bytes:
                byte_capped = True
                break
            formatted_lines.append(rendered)
            used_bytes += rendered_bytes
            actual_end = idx

        header = f"File: {rel} (lines {start_line}-{actual_end} of {total_lines})"
        notes: list[str] = []
        # Tell the model if output was cut by byte cap or if trailing lines remain unread.
        if byte_capped:
            notes.append(f"output capped at {self._max_bytes} bytes")
        if actual_end < total_lines:
            notes.append(f"more lines remain ({actual_end + 1}-{total_lines})")
        footer = f"\n... [{'; '.join(notes)}]" if notes else ""

        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=f"{header}\n" + "\n".join(formatted_lines) + footer,
            metadata={
                "path": rel,
                "start_line": start_line,
                "end_line": actual_end,
                "total_lines": total_lines,
                "truncated": byte_capped or actual_end < total_lines,
            },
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
        # On zero matches, return nearest candidate lines so the model can re-read accurately.
        if count == 0:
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
        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=f"Edited '{rel}'.\n{diff_text}",
            metadata={"path": rel, "match_count": 1, "modified": True},
        )

    @staticmethod
    def _find_match_lines(text: str, needle: str) -> list[int]:
        """Locate 1-based start lines of every occurrence of ``needle`` in ``text``.

        Exists to tell the model exactly where ambiguous matches appear.
        """
        lines: list[int] = []
        pos = 0
        while True:
            idx = text.find(needle, pos)
            # Stop once no further occurrences exist.
            if idx == -1:
                break
            line_no = text.count("\n", 0, idx) + 1
            lines.append(line_no)
            pos = idx + max(1, len(needle))
        return lines

    @staticmethod
    def _build_mismatch_hint(text: str, needle: str) -> str:
        """Suggest line numbers matching the first non-empty line of a failed ``old_str``.

        Exists to cut down repeated edit retries when indentation or context slightly differs.
        """
        first_non_empty = next((ln.strip() for ln in needle.splitlines() if ln.strip()), "")
        # Skip hint generation when needle contains only whitespace.
        if not first_non_empty:
            return ""
        candidate_lines = [
            i + 1
            for i, line in enumerate(text.splitlines())
            if first_non_empty in line
        ]
        # Return up to 5 candidate line numbers if the anchor snippet appears in the file.
        if candidate_lines:
            shown = ", ".join(str(n) for n in candidate_lines[:5])
            return f" Hint: '{first_non_empty[:60]}' appears near line(s) {shown}; re-read those lines first."
        return ""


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
