"""Workspace path confinement and ignore rules for filesystem/search tools.

This module enforces strict sandbox boundaries so no tool can read, write,
or traverse outside the target repository root, including via ``..`` segments
or symbolic links.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "node_modules",
        "dist",
        "build",
        ".eggs",
        ".pdm-build",
    }
)


class PathEscapeError(ValueError):
    """Raised when a requested path resolves outside the workspace sandbox root."""


class WorkspaceSandbox:
    """Enforces canonical path confinement within a workspace root directory.

    Attributes:
        root: Canonicalized absolute path to the workspace root directory.
        ignore_dirs: Directory names excluded from listings and searches by default.
    """

    def __init__(
        self,
        root: str | Path,
        ignore_dirs: frozenset[str] = DEFAULT_IGNORE_DIRS,
    ) -> None:
        """Initialize a sandbox rooted at ``root`` to enforce repository confinement.

        Exists so all filesystem and search tools share one canonical boundary.
        """
        resolved_root = Path(root).resolve()
        # Reject missing or file roots immediately rather than failing later during tool calls.
        if not resolved_root.exists() or not resolved_root.is_dir():
            raise ValueError(f"Workspace root does not exist or is not a directory: {root}")
        self.root: Path = resolved_root
        self.ignore_dirs: frozenset[str] = ignore_dirs

    def resolve_path(
        self,
        raw_path: str | Path,
        *,
        must_exist: bool = False,
        allow_root: bool = True,
    ) -> Path:
        """Resolve ``raw_path`` inside ``self.root`` and reject traversal or symlink escapes.

        Exists to block ``..`` climbs and symlinks pointing outside the repository root.
        """
        raw_str = str(raw_path).strip()
        # Map empty path strings to workspace root so default '.' browsing works uniformly.
        if not raw_str:
            raw_str = "."

        candidate = Path(raw_str)
        # Anchor relative paths to workspace root instead of process cwd.
        if not candidate.is_absolute():
            candidate = self.root / candidate

        # Resolve symlinks along existing ancestors even when the leaf file is not created yet.
        resolved = self._resolve_with_missing_tail(candidate)

        # Block any resolved path outside the canonical repository root.
        if not self._is_within_root(resolved):
            raise PathEscapeError(
                f"Path '{raw_path}' escapes workspace root '{self.root}'."
            )

        # Prevent file operations (read/edit/write) from targeting the root directory itself.
        if not allow_root and resolved == self.root:
            raise PathEscapeError(
                f"Path '{raw_path}' resolves to workspace root, which is not allowed for this operation."
            )

        # Surface missing files early when caller expects an existing path.
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"Path not found in workspace: {self.relative_path(resolved)}")

        return resolved

    def _resolve_with_missing_tail(self, candidate: Path) -> Path:
        """Resolve symlinks along existing ancestors when target leaves do not exist yet.

        Exists so write_file still catches symlinked parent dirs that escape the workspace.
        """
        # Use direct realpath when the target (or dangling symlink) already exists.
        if candidate.exists() or candidate.is_symlink():
            return Path(os.path.realpath(candidate))

        parts_to_append: list[str] = []
        probe = candidate
        while not probe.exists() and not probe.is_symlink():
            parent = probe.parent
            # Stop climbing if we reach filesystem root without finding an existing directory.
            if parent == probe:
                break
            parts_to_append.append(probe.name)
            probe = parent

        resolved_base = Path(os.path.realpath(probe))
        for part in reversed(parts_to_append):
            # Collapse '.' and '..' segments lexically on top of the resolved ancestor.
            if part in ("", "."):
                continue
            if part == "..":
                resolved_base = resolved_base.parent
            else:
                resolved_base = resolved_base / part
        return Path(os.path.abspath(resolved_base))

    def _is_within_root(self, target: Path) -> bool:
        """Return True when ``target`` equals or is inside ``self.root``."""
        try:
            target.relative_to(self.root)
            return True
        except ValueError:
            return False

    def relative_path(self, path: Path) -> str:
        """Return a POSIX-style relative path so logs and memory stay OS-independent."""
        rel = path.relative_to(self.root)
        text = rel.as_posix()
        return text if text else "."

    def is_ignored(self, path: Path) -> bool:
        """Return True if any path segment is in ``ignore_dirs`` (.git, .venv, etc.).

        Exists to keep listings and code searches fast and free of build/VCS noise.
        """
        try:
            rel_parts = path.relative_to(self.root).parts
        except ValueError:
            rel_parts = path.parts
        return any(part in self.ignore_dirs for part in rel_parts)
