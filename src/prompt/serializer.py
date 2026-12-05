"""Single-source-of-truth tool schema serialization for OpenAI and text ReAct modes."""

from __future__ import annotations

import json
from typing import Any

from src.tools.registry import ToolRegistry
from src.tools.schema import ToolSpec


class ToolSchemaSerializer:
    """Serialize ``ToolRegistry`` metadata into model-facing schema representations."""

    @staticmethod
    def to_openai_tools(registry: ToolRegistry) -> list[dict[str, Any]]:
        """Export OpenAI-compatible ``tools`` schemas from ``registry`` as a single source of truth."""
        return registry.to_openai_schemas()

    @staticmethod
    def to_text_react_docs(registry: ToolRegistry) -> str:
        """Render human/LLM-readable tool specs for non-native text ReAct mode.

        Exists so models without native tool-calling parsers still see exact parameter contracts.
        """
        specs = registry.list_specs()
        # Handle empty registries gracefully rather than returning an incomplete header.
        if not specs:
            return "Available Tools: (none)"
        lines = ["Available Tools:"]
        for spec in specs:
            lines.append(ToolSchemaSerializer._format_spec(spec))
        return "\n".join(lines)

    @staticmethod
    def _format_spec(spec: ToolSpec) -> str:
        """Format one ToolSpec and its parameters into concise bulleted text."""
        params_desc: list[str] = []
        for param in spec.parameters:
            # Show explicit defaults on optional fields so the model knows what can be omitted.
            req_tag = "required" if param.required else f"optional, default={json.dumps(param.default)}"
            params_desc.append(
                f"    - {param.name} ({param.param_type}, {req_tag}): {param.description}"
            )
        joined_params = "\n".join(params_desc) if params_desc else "    (no parameters)"
        return f"- {spec.name}: {spec.description}\n  Parameters:\n{joined_params}"
