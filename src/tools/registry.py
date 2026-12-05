"""Central Tool Registry for registration, validation, and safe dispatch."""

from __future__ import annotations

import time
from typing import Any

from .sandbox import PathEscapeError
from .schema import BaseTool, ToolResult, ToolSpec, ToolValidationError


class ToolRegistry:
    """Central registry mapping tool names to ``BaseTool`` implementations.

    Acts as the single source of truth for both prompt schema generation and
    runtime argument validation / execution dispatch.
    """

    def __init__(self) -> None:
        """Initialize an empty tool registry mapping tool names to handlers."""
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance under its declared ``spec.name``.

        Exists to enforce unique tool names at wiring time (OCP composition point).
        """
        name = tool.spec.name
        # Reject duplicate tool names so prompt schemas and dispatch never collide.
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool

    def get(self, name: str) -> BaseTool | None:
        """Return the registered tool for ``name``, or ``None`` if not found."""
        return self._tools.get(name)

    def has_tool(self, name: str) -> bool:
        """Return True if ``name`` is registered."""
        return name in self._tools

    def list_tools(self) -> list[BaseTool]:
        """Return registered tools in deterministic registration order."""
        return list(self._tools.values())

    def list_specs(self) -> list[ToolSpec]:
        """Return ``ToolSpec`` descriptors for prompt serialization."""
        return [tool.spec for tool in self._tools.values()]

    def to_openai_schemas(self) -> list[dict[str, Any]]:
        """Export all registered tools as OpenAI function-calling schemas."""
        return [tool.spec.to_openai_schema() for tool in self._tools.values()]

    def dispatch(self, name: str, arguments: dict[str, Any] | None) -> ToolResult:
        """Validate ``arguments`` and invoke the named tool without raising exceptions.

        Exists so unknown tools, bad types, or path escapes become recoverable observations.
        """
        t0 = time.perf_counter()
        tool = self._tools.get(name)
        # Return available tool names when the model hallucinates an unknown tool.
        if tool is None:
            available = ", ".join(sorted(self._tools.keys())) or "(none)"
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=f"Unknown tool '{name}'. Available tools: {available}.",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            validated = tool.spec.validate_arguments(arguments)
        except ToolValidationError as exc:
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=str(exc),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        try:
            result = tool.execute(**validated)
        except PathEscapeError as exc:
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=str(exc),
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as exc:  # pragma: no cover - defensive boundary
            return ToolResult(
                tool_name=name,
                success=False,
                output="",
                error=f"Unhandled error in tool '{name}': {type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - t0) * 1000.0,
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Backfill dispatch duration when the tool implementation did not measure its own timing.
        if result.duration_ms == 0.0:
            return ToolResult(
                tool_name=result.tool_name,
                success=result.success,
                output=result.output,
                error=result.error,
                metadata=result.metadata,
                duration_ms=elapsed_ms,
            )
        return result
