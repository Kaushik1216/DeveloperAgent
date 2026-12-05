"""Fast, ignore-aware workspace environment snapshot builder."""

from __future__ import annotations

import platform
import sys
from dataclasses import dataclass
from pathlib import Path

from src.tools.sandbox import DEFAULT_IGNORE_DIRS


@dataclass(frozen=True)
class EnvironmentSnapshot:
    """Immutable per-task environment context injected into Layer 2 of the prompt."""

    os_name: str
    python_version: str
    workspace_name: str
    tree_text: str

    def render(self) -> str:
        """Format the environment snapshot as a concise Layer 2 prompt block."""
        return (
            "Environment Snapshot:\n"
            f"- OS: {self.os_name}\n"
            f"- Python: {self.python_version}\n"
            f"- Workspace: {self.workspace_name}\n"
            f"- Repository Tree (depth<=2):\n{self.tree_text}"
        )


class EnvironmentSnapshotBuilder:
    """Builds a bounded ``EnvironmentSnapshot`` in <50ms while respecting ignore dirs."""

    def __init__(
        self,
        ignore_dirs: frozenset[str] = DEFAULT_IGNORE_DIRS,
        max_depth: int = 2,
        max_entries: int = 80,
    ) -> None:
        """Configure depth, entry cap, and ignored directories for tree scanning."""
        self.ignore_dirs = ignore_dirs
        self.max_depth = max_depth
        self.max_entries = max_entries

    def build(self, workspace_root: str | Path) -> EnvironmentSnapshot:
        """Inspect ``workspace_root`` once at task start to populate Layer 2 context.

        Exists to save initial discovery tool calls by giving OS, Python, and top-level layout.
        """
        root = Path(workspace_root).resolve()
        os_name = f"{platform.system()} {platform.release()}".strip()
        py_ver = sys.version.split()[0]
        tree_text = self._build_tree(root)
        return EnvironmentSnapshot(
            os_name=os_name,
            python_version=py_ver,
            workspace_name=root.name or str(root),
            tree_text=tree_text,
        )

    def _build_tree(self, root: Path) -> str:
        """Render a sorted, ignore-filtered directory tree capped at ``max_entries``."""
        lines: list[str] = []
        truncated = False

        def _walk(current: Path, depth: int, indent: str) -> None:
            """Recursively collect tree entries up to ``self.max_depth``."""
            nonlocal truncated
            # Stop descending when capped, past max_depth, or non-directory.
            if truncated or depth > self.max_depth or not current.is_dir():
                return
            try:
                entries = sorted(
                    current.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError:
                return

            for entry in entries:
                # Skip .git, __pycache__, .venv, and build artifacts.
                if entry.name in self.ignore_dirs:
                    continue
                # Bound initial snapshot size so large monorepos do not bloat Layer 2.
                if len(lines) >= self.max_entries:
                    truncated = True
                    return
                is_dir = entry.is_dir()
                lines.append(f"{indent}{entry.name}{'/' if is_dir else ''}")
                # Descend into subdirectories within depth budget.
                if is_dir and depth < self.max_depth:
                    _walk(entry, depth + 1, indent + "  ")

        _walk(root, 1, "  ")
        # Return explicit placeholder for empty workspaces.
        if not lines:
            return "  (empty)"
        if truncated:
            lines.append(f"  ... [truncated at {self.max_entries} entries]")
        return "\n".join(lines)
