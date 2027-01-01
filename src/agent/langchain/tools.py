"""LangChain BaseTool adapters for the repository's local and Docker ToolRegistry."""

from __future__ import annotations

from typing import Any, Literal, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool as LangChainBaseTool
from pydantic import BaseModel, ConfigDict, Field, create_model

from src.tools.registry import ToolRegistry
from src.tools.schema import ToolParameter, ToolResult, ToolSpec

_JSON_TYPE_MAP: dict[str, type[Any]] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
}


def _parameter_field(param: ToolParameter) -> tuple[Any, Any]:
    """Build a Pydantic field ``(annotation, FieldInfo)`` from a ``ToolParameter``."""
    if param.enum:
        annotation: Any = Literal.__getitem__(tuple(param.enum))
    else:
        annotation = _JSON_TYPE_MAP.get(param.param_type, Any)

    if param.required:
        return annotation, Field(..., description=param.description)
    return Optional[annotation], Field(default=param.default, description=param.description)


def build_args_schema_from_spec(spec: ToolSpec) -> type[BaseModel]:
    """Dynamically construct a Pydantic ``args_schema`` model matching ``ToolSpec``."""
    fields: dict[str, Any] = {
        param.name: _parameter_field(param) for param in spec.parameters
    }
    safe_name = "".join(part.capitalize() for part in spec.name.split("_")) or "Tool"
    return create_model(
        f"{safe_name}Args",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


class DeveloperLangChainTool(LangChainBaseTool):
    """LangChain ``BaseTool`` wrapping a sandboxed ``src.tools.schema.BaseTool`` via ``ToolRegistry``.

    Preserves exact ``ToolSpec`` schemas, read-only/mutating flags, and non-raising
    ``ToolResult`` dispatch semantics (including path-escape guards and timing).
    """

    name: str
    description: str
    args_schema: type[BaseModel]
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"
    registry: ToolRegistry = Field(exclude=True)
    tool_spec: ToolSpec = Field(exclude=True)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def is_read_only(self) -> bool:
        """Return True when the wrapped tool has zero side effects."""
        return self.tool_spec.is_read_only and not self.tool_spec.is_mutating

    @property
    def is_mutating(self) -> bool:
        """Return True when the wrapped tool modifies workspace state or runs shell commands."""
        return self.tool_spec.is_mutating

    def dispatch_raw(self, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Execute via ``ToolRegistry.dispatch`` and return the structured ``ToolResult``."""
        return self.registry.dispatch(self.name, arguments or {})

    def _run(self, **kwargs: Any) -> tuple[str, ToolResult]:
        """Run the underlying repository tool and return ``(observation_text, ToolResult)``."""
        result = self.registry.dispatch(self.name, kwargs)
        return result.to_observation_text(), result

    def to_openai_schema(self) -> dict[str, Any]:
        """Export the exact OpenAI function-calling schema expected by prompt/observability."""
        return self.tool_spec.to_openai_schema()


def registry_to_langchain_tools(registry: ToolRegistry) -> list[DeveloperLangChainTool]:
    """Wrap every registered tool (local or Docker) in ``registry`` as a LangChain tool."""
    tools: list[DeveloperLangChainTool] = []
    for tool in registry.list_tools():
        spec = tool.spec
        tools.append(
            DeveloperLangChainTool(
                name=spec.name,
                description=spec.description,
                args_schema=build_args_schema_from_spec(spec),
                registry=registry,
                tool_spec=spec,
            )
        )
    return tools


def tool_result_to_message(
    result: ToolResult,
    *,
    tool_call_id: str,
    observation_text: str | None = None,
) -> ToolMessage:
    """Convert a ``ToolResult`` into a LangChain ``ToolMessage`` preserving artifact metadata."""
    content = observation_text if observation_text is not None else result.to_observation_text()
    return ToolMessage(
        content=content,
        tool_call_id=tool_call_id,
        name=result.tool_name,
        status="success" if result.success else "error",
        artifact=result,
    )
