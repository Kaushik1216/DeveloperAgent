"""Tool metadata, argument schema validation, and base tool interface.

Provides a single source of truth for tool definitions used both by the
``ToolRegistry`` (runtime validation & dispatch) and the ``PromptBuilder``
(OpenAI JSON schema & text ReAct serialization).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ToolValidationError(ValueError):
    """Raised when tool call arguments fail schema or type validation."""


@dataclass(frozen=True)
class ToolParameter:
    """Declarative specification for a single tool input parameter.

    Attributes:
        name: Parameter identifier exposed to the model.
        param_type: JSON Schema primitive type (``string``, ``integer``, ``number``,
            ``boolean``, ``array``, or ``object``).
        description: Concise explanation of semantics and constraints.
        required: Whether the caller must supply this parameter.
        default: Default value injected during validation when optional and omitted.
        enum: Optional tuple of allowed values.
    """

    name: str
    param_type: str
    description: str
    required: bool = True
    default: Any = None
    enum: tuple[Any, ...] | None = None

    def to_json_schema(self) -> dict[str, Any]:
        """Serialize this parameter into an OpenAI JSON Schema property object.

        Exists so tool parameter metadata is defined once for both prompts and runtime checks.
        """
        schema: dict[str, Any] = {
            "type": self.param_type,
            "description": self.description,
        }
        # Include enum constraint only when parameter values are restricted.
        if self.enum is not None:
            schema["enum"] = list(self.enum)
        # Advertise defaults only for optional parameters with non-None defaults.
        if not self.required and self.default is not None:
            schema["default"] = self.default
        return schema


@dataclass(frozen=True)
class ToolSpec:
    """Declarative contract for a developer tool.

    Attributes:
        name: Unique tool identifier (e.g. ``read_file``).
        description: Clear description of what the tool does and when to use it.
        parameters: Ordered tuple of parameter specifications.
        is_mutating: True if the tool modifies workspace files or executes arbitrary commands.
        is_read_only: True if the tool has zero side effects on workspace state.
    """

    name: str
    description: str
    parameters: tuple[ToolParameter, ...] = ()
    is_mutating: bool = False
    is_read_only: bool = True

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize this tool specification into OpenAI function-calling schema."""
        properties: dict[str, Any] = {}
        required: list[str] = []
        for param in self.parameters:
            properties[param.name] = param.to_json_schema()
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                    "additionalProperties": False,
                },
            },
        }

    def validate_arguments(self, arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Validate and normalize raw tool arguments against this specification.

        Exists to return clear schema errors to the LLM before running any tool logic.
        """
        # Treat None as empty arguments for parameterless or all-optional tools.
        if arguments is None:
            raw: dict[str, Any] = {}
        elif not isinstance(arguments, dict):
            raise ToolValidationError(
                f"Tool '{self.name}' arguments must be a JSON object, got {type(arguments).__name__}."
            )
        else:
            raw = dict(arguments)

        param_map = {p.name: p for p in self.parameters}
        unknown = sorted(set(raw.keys()) - set(param_map.keys()))
        # Reject unknown keys so misspelled model arguments trigger immediate self-correction.
        if unknown:
            raise ToolValidationError(
                f"Unknown parameter(s) for '{self.name}': {', '.join(unknown)}. "
                f"Allowed parameters: {', '.join(param_map.keys()) or '(none)'}."
            )

        validated: dict[str, Any] = {}
        for param in self.parameters:
            # Treat None and stringified null/none sentinels as omitted for nullable optional params.
            raw_val = raw.get(param.name)
            is_null_sentinel = (
                not param.required
                and param.default is None
                and isinstance(raw_val, str)
                and raw_val.strip().lower() in {"null", "none", ""}
            )
            if param.name not in raw or raw_val is None or is_null_sentinel:
                if param.required:
                    raise ToolValidationError(
                        f"Missing required parameter '{param.name}' ({param.param_type}) for tool '{self.name}'."
                    )
                validated[param.name] = param.default
                continue

            value = raw_val
            self._check_type(param, value)
            # Enforce discrete allowed choices when enum is configured.
            if param.enum is not None and value not in param.enum:
                raise ToolValidationError(
                    f"Parameter '{param.name}' for '{self.name}' must be one of {list(param.enum)}, got {value!r}."
                )
            validated[param.name] = value

        return validated

    def _check_type(self, param: ToolParameter, value: Any) -> None:
        """Verify runtime Python type matches the declared JSON Schema type.

        Exists because Python treats bool as a subclass of int unless explicitly guarded.
        """
        expected = param.param_type
        ok = False
        # Dispatch type check per JSON Schema primitive; guard bool against int/number.
        if expected == "string":
            ok = isinstance(value, str)
        elif expected == "integer":
            ok = isinstance(value, int) and not isinstance(value, bool)
        elif expected == "number":
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        elif expected == "boolean":
            ok = isinstance(value, bool)
        elif expected == "array":
            ok = isinstance(value, list)
        elif expected == "object":
            ok = isinstance(value, dict)
        else:
            ok = True

        # Raise structured ToolValidationError with expected vs actual type for model feedback.
        if not ok:
            raise ToolValidationError(
                f"Parameter '{param.name}' for '{self.name}' expected {expected}, "
                f"got {type(value).__name__} ({value!r})."
            )


@dataclass(frozen=True)
class ToolResult:
    """Structured result emitted by executing a tool.

    Attributes:
        tool_name: Name of the tool that produced this result.
        success: Whether execution succeeded without validation or runtime error.
        output: Primary stdout/content returned by the tool.
        error: Actionable diagnostic message when ``success`` is False.
        metadata: Structured facts (e.g., ``path``, ``exit_code``, ``truncated``)
            consumed by MemoryManager and telemetry.
        duration_ms: Wall-clock execution time in milliseconds.
    """

    tool_name: str
    success: bool
    output: str
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    duration_ms: float = 0.0

    def to_observation_text(self) -> str:
        """Render this result into a deterministic observation string for the LLM.

        Exists to ensure empty outputs and failures still communicate clear status.
        """
        # Return output directly on success, or '(ok)' if tool produced no text.
        if self.success:
            return self.output if self.output else "(ok)"
        # Combine error header with partial output (e.g. stderr/stdout from failed tests).
        if self.output:
            return f"ERROR: {self.error or 'Tool execution failed.'}\n{self.output}"
        return f"ERROR: {self.error or 'Tool execution failed.'}"


class BaseTool(ABC):
    """Abstract base class for all sandboxed developer tools."""

    @property
    @abstractmethod
    def spec(self) -> ToolSpec:
        """Return the declarative ``ToolSpec`` for this tool."""

    @abstractmethod
    def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool with pre-validated keyword arguments."""
