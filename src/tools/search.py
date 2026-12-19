"""Sandboxed code search tool (``search_code``) with ripgrep + pure-Python fallback."""

from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .sandbox import WorkspaceSandbox
from .schema import BaseTool, ToolParameter, ToolResult, ToolSpec


class SearchCodeTool(BaseTool):
    """Search repository text files using regex or literal pattern matching."""

    _SPEC = ToolSpec(
        name="search_code",
        description=(
            "Search code in the repository using a regular expression pattern. "
            "Returns matching file:line:snippet lines capped at max_results."
        ),
        parameters=(
            ToolParameter(
                name="pattern",
                param_type="string",
                description="Non-empty regex pattern to search for.",
                required=True,
            ),
            ToolParameter(
                name="path",
                param_type="string",
                description="Relative file or directory path to search within (defaults to '.').",
                required=False,
                default=".",
            ),
            ToolParameter(
                name="glob",
                param_type="string",
                description="Optional filename glob filter (e.g. '*.py' or 'tests/*.py').",
                required=False,
                default=None,
            ),
            ToolParameter(
                name="max_results",
                param_type="integer",
                description="Maximum number of matching lines to return (1-200, defaults to 50).",
                required=False,
                default=50,
            ),
        ),
        is_mutating=False,
        is_read_only=True,
    )

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        default_max_results: int = 50,
        max_line_chars: int = 240,
        use_ripgrep: bool = True,
    ) -> None:
        """Configure sandbox, result caps, and optional ripgrep binary detection.

        Exists so search_code uses fast rg when available and falls back to Python regex.
        """
        self._sandbox = sandbox
        self._default_max_results = default_max_results
        self._max_line_chars = max_line_chars
        self._rg_bin = shutil.which("rg") if use_ripgrep else None

    @property
    def spec(self) -> ToolSpec:
        """Return the declarative ToolSpec for search_code."""
        return self._SPEC

    def execute(
        self,
        pattern: str,
        path: str = ".",
        glob: str | None = None,
        max_results: int | None = None,
    ) -> ToolResult:
        """Search non-ignored files under ``path`` for regex ``pattern``.

        Exists so the agent can locate symbol definitions and call sites quickly.
        """
        # Reject empty patterns and invalid regexes with clear diagnostics before walking files.
        if not pattern:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error="pattern must be non-empty.",
            )
        try:
            compiled = re.compile(pattern)
        except re.error as exc:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error=f"Invalid regular expression '{pattern}': {exc}",
            )

        target = self._sandbox.resolve_path(path, must_exist=True)
        cap = max(1, min(int(max_results or self._default_max_results), 200))
        # Guard direct execute() callers against empty or stringified null globs.
        clean_glob = (
            None
            if glob is None or glob.strip().lower() in {"", "null", "none"}
            else glob.strip()
        )

        # Prefer ripgrep for large repos, falling back to pure Python when absent.
        hits, truncated = (
            self._search_with_rg(pattern, target, clean_glob, cap)
            if self._rg_bin is not None
            else self._search_python(compiled, target, clean_glob, cap)
        )

        # Return a clear non-error message when zero lines matched.
        if not hits:
            rel = self._sandbox.relative_path(target)
            return ToolResult(
                tool_name=self.spec.name,
                success=True,
                output=f"No matches found for /{pattern}/ in '{rel}'.",
                metadata={"matches": 0, "truncated": False},
            )

        body = "\n".join(hits)
        # Notify the agent when hits were capped so it narrows path or glob if needed.
        if truncated:
            body += f"\n... [results capped at {cap} matches]"
        return ToolResult(
            tool_name=self.spec.name,
            success=True,
            output=body,
            metadata={"matches": len(hits), "truncated": truncated},
        )

    def _search_with_rg(
        self,
        pattern: str,
        target: Path,
        glob: str | None,
        cap: int,
    ) -> tuple[list[str], bool]:
        """Run ripgrep with POSIX path separators and fall back to Python on error.

        Exists for speed on large repositories while preserving uniform output formatting.
        """
        assert self._rg_bin is not None
        cmd = [
            self._rg_bin,
            "--line-number",
            "--no-heading",
            "--color",
            "never",
            "--path-separator",
            "/",
        ]
        for ignored in sorted(self._sandbox.ignore_dirs):
            cmd.extend(["--glob", f"!{ignored}"])
        # Apply optional glob filter only when caller specifies one.
        if glob:
            cmd.extend(["--glob", glob])
        cmd.extend(["-e", pattern, str(target)])

        try:
            proc = subprocess.run(
                cmd,
                cwd=str(self._sandbox.root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return self._search_python(re.compile(pattern), target, glob, cap)

        # rg returns 0 (matches), 1 (no matches), or 2+ (error -> fall back to Python regex).
        if proc.returncode not in (0, 1):
            return self._search_python(re.compile(pattern), target, glob, cap)

        hits: list[str] = []
        for line in proc.stdout.splitlines():
            if not line.strip():
                continue
            normalized = self._normalize_rg_line(line)
            if normalized is None:
                continue
            hits.append(normalized)
        # Prioritize source code over docs/ and English docs over translations when searching repo root.
        if self._sandbox.relative_path(target) == ".":
            hits.sort(key=lambda h: self._path_priority(h.split(":", 1)[0]))
        truncated = len(hits) > cap
        return hits[:cap], truncated

    def _normalize_rg_line(self, line: str) -> str | None:
        """Convert ripgrep's ``path:line:snippet`` output into workspace-relative POSIX form.

        Exists to handle Windows drive letters (C:/...) and clamp ultra-long lines.
        """
        parts = line.split(":", 2)
        if len(parts) < 3:
            return None
        file_part, line_no, snippet = parts[0], parts[1], parts[2]
        # Rejoin Windows drive prefix (e.g., 'C' + '/repo/a.py') split by ':' above.
        if len(file_part) == 1 and line_no.startswith("/"):
            sub = snippet.split(":", 1)
            if len(sub) < 2:
                return None
            file_part = f"{file_part}:{line_no}"
            line_no, snippet = sub[0], sub[1]
        try:
            resolved = Path(file_part).resolve()
            rel = self._sandbox.relative_path(resolved)
        except Exception:
            rel = file_part.replace("\\", "/")
        # Truncate long minified/single-line matches to protect context tokens.
        if len(snippet) > self._max_line_chars:
            snippet = snippet[: self._max_line_chars - 3] + "..."
        return f"{rel}:{line_no}:{snippet}"

    def _search_python(
        self,
        compiled: re.Pattern[str],
        target: Path,
        glob: str | None,
        cap: int,
    ) -> tuple[list[str], bool]:
        """Pure-Python regex search fallback skipping ignored dirs and binary files.

        Exists so search_code always works identically even when rg is not installed.
        """
        hits: list[str] = []
        truncated = False

        for file_path in self._iter_candidate_files(target, glob):
            try:
                raw = file_path.read_bytes()
            except OSError:
                continue
            # Skip binary files containing NUL bytes to avoid noisy decode artifacts.
            if b"\x00" in raw[:8192]:
                continue
            text = raw.decode("utf-8", errors="replace")
            rel = self._sandbox.relative_path(file_path)
            for line_no, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    # Stop immediately once max_results hits are collected.
                    if len(hits) >= cap:
                        return hits, True
                    snippet = line.rstrip("\r\n")
                    if len(snippet) > self._max_line_chars:
                        snippet = snippet[: self._max_line_chars - 3] + "..."
                    hits.append(f"{rel}:{line_no}:{snippet}")
        return hits, truncated

    def _iter_candidate_files(self, target: Path, glob: str | None) -> list[Path]:
        """Collect sorted non-ignored files matching optional ``glob`` under ``target``."""
        # Handle single-file search targets directly without walking parent dirs.
        if target.is_file():
            return [target] if self._matches_glob(target, glob) else []

        results: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(target):
            # Prune ignored directories in-place so os.walk does not descend into .git/.venv.
            dirnames[:] = sorted(
                d for d in dirnames if d not in self._sandbox.ignore_dirs
            )
            for fname in sorted(filenames):
                fpath = Path(dirpath) / fname
                if self._sandbox.is_ignored(fpath):
                    continue
                if self._matches_glob(fpath, glob):
                    results.append(fpath)
        if self._sandbox.relative_path(target) == ".":
            results.sort(key=lambda p: self._path_priority(self._sandbox.relative_path(p)))
        return results

    @staticmethod
    def _path_priority(rel_path: str) -> tuple[int, str]:
        """Prioritize source code over docs/ and English docs over translations."""
        parts = rel_path.replace("\\", "/").split("/")
        if parts[0] in {"docs", "docs_src"}:
            if len(parts) >= 2 and parts[0] == "docs" and parts[1] == "en":
                return (1, rel_path)
            return (2, rel_path)
        return (0, rel_path)

    def _matches_glob(self, path: Path, glob: str | None) -> bool:
        """Match filename or workspace-relative path against an optional glob pattern."""
        if not glob:
            return True
        rel = self._sandbox.relative_path(path)
        return fnmatch.fnmatch(path.name, glob) or fnmatch.fnmatch(rel, glob)
