"""Factory helpers for assembling the default developer toolset."""

from __future__ import annotations

from pathlib import Path

from .filesystem import EditFileTool, ListDirTool, ReadFileTool, WriteFileTool
from .registry import ToolRegistry
from .sandbox import WorkspaceSandbox
from .search import SearchCodeTool
from .shell import RunShellTool


def create_default_registry(
    workspace_root: str | Path,
    *,
    allow_shell: bool = True,
    shell_timeout_s: int = 30,
) -> ToolRegistry:
    """Assemble the default sandboxed ToolRegistry for a workspace root.

    Exists as a single composition root wiring one shared WorkspaceSandbox across tools.
    """
    sandbox = WorkspaceSandbox(workspace_root)
    registry = ToolRegistry()
    registry.register(ListDirTool(sandbox))
    registry.register(SearchCodeTool(sandbox))
    registry.register(ReadFileTool(sandbox))
    registry.register(EditFileTool(sandbox))
    registry.register(WriteFileTool(sandbox))
    # Omit run_shell when caller requests strict read-only/no-exec mode.
    if allow_shell:
        registry.register(RunShellTool(sandbox, default_timeout_s=shell_timeout_s))
    return registry
