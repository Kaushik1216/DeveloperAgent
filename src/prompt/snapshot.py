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
        shell_hint = (
            "Windows cmd.exe (use dir, type, where, or python -c; avoid Unix-only commands like ls)"
            if self.os_name.lower().startswith("windows")
            else "POSIX sh"
        )
        return (
            "Environment Snapshot:\n"
            f"- OS: {self.os_name}\n"
            f"- Shell: {shell_hint}\n"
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
        """Render a breadth-first capped, ignore-filtered directory tree up to ``max_depth``."""
        selected: set[Path] = set()
        truncated = False
        level_dirs: list[Path] = [root]

        # Collect entries level-by-level (BFS) so one large directory never hides sibling top-level dirs.
        for depth in range(1, self.max_depth + 1):
            next_dirs: list[Path] = []
            for parent in level_dirs:
                try:
                    entries = sorted(
                        parent.iterdir(),
                        key=lambda p: (not p.is_dir(), p.name.lower()),
                    )
                except OSError:
                    continue

                for entry in entries:
                    if entry.name in self.ignore_dirs:
                        continue
                    if len(selected) >= self.max_entries:
                        truncated = True
                        break
                    selected.add(entry)
                    if entry.is_dir() and depth < self.max_depth:
                        next_dirs.append(entry)
                if truncated:
                    break
            if truncated or not next_dirs:
                break
            level_dirs = next_dirs

        # Render the BFS-selected paths in standard indented hierarchy order.
        lines: list[str] = []

        def _render_selected(current: Path, indent: str) -> None:
            try:
                entries = sorted(
                    (p for p in current.iterdir() if p in selected),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError:
                return
            for entry in entries:
                is_dir = entry.is_dir()
                lines.append(f"{indent}{entry.name}{'/' if is_dir else ''}")
                if is_dir:
                    _render_selected(entry, indent + "  ")

        _render_selected(root, "  ")
        # Return explicit placeholder for empty workspaces.
        if not lines:
            return "  (empty)"
        if truncated:
            lines.append(f"  ... [truncated at {self.max_entries} entries]")
        return "\n".join(lines)
