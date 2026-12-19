"""Factory helpers for assembling the default developer toolset."""

from __future__ import annotations

from pathlib import Path

from .docker_tools import (
    DockerEditFileTool,
    DockerListDirTool,
    DockerReadFileTool,
    DockerRunShellTool,
    DockerSearchCodeTool,
    DockerWriteFileTool,
)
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
    docker_container: str | None = None,
) -> ToolRegistry:
    """Assemble the default sandboxed ToolRegistry for a workspace root or Docker container.

    Exists as a single composition root wiring one shared sandbox across tools.
    """
    registry = ToolRegistry()
    max_shell_timeout = max(shell_timeout_s, min(shell_timeout_s * 2, 120))
    if docker_container is not None:
        registry.register(DockerListDirTool(docker_container))
        registry.register(DockerSearchCodeTool(docker_container))
        registry.register(DockerReadFileTool(docker_container))
        registry.register(DockerEditFileTool(docker_container))
        registry.register(DockerWriteFileTool(docker_container))
        if allow_shell:
            registry.register(
                DockerRunShellTool(
                    docker_container,
                    default_timeout_s=shell_timeout_s,
                    max_timeout_s=max_shell_timeout,
                )
            )
        return registry

    sandbox = WorkspaceSandbox(workspace_root)
    registry.register(ListDirTool(sandbox))
    registry.register(SearchCodeTool(sandbox))
    registry.register(ReadFileTool(sandbox))
    registry.register(EditFileTool(sandbox))
    registry.register(WriteFileTool(sandbox))
    # Omit run_shell when caller requests strict read-only/no-exec mode.
    if allow_shell:
        registry.register(
            RunShellTool(
                sandbox,
                default_timeout_s=shell_timeout_s,
                max_timeout_s=max_shell_timeout,
            )
        )
    return registry
