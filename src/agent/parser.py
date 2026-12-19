"""Dual-mode action parser normalizing native tool calls and text ReAct outputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, Sequence

from src.tools.registry import ToolRegistry
from src.tools.schema import ToolValidationError


class RawToolCallLike(Protocol):
    """Structural protocol matching ``src.llm.client.RawToolCall``."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None
    parse_error: str | None


class LLMResponseLike(Protocol):
    """Structural protocol matching ``src.llm.client.LLMResponse``."""

    content: str
    reasoning_content: str | None
    tool_calls: Sequence[RawToolCallLike]
    finish_reason: str
    usage: dict[str, int]
    latency_ms: float
    ttft_ms: float | None


class ActionKind(str, Enum):
    """Normalized outcome of parsing a single model turn."""

    TOOL_CALLS = "tool_calls"
    FINAL_ANSWER = "final_answer"
    PARSE_ERROR = "parse_error"


@dataclass(frozen=True)
class ParsedToolCall:
    """Validated tool invocation extracted from model output."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ParsedAction:
    """Normalized result produced by ``ActionParser``."""

    kind: ActionKind
    tool_calls: tuple[ParsedToolCall, ...] = ()
    final_answer: str = ""
    error_message: str = ""
    assistant_content: str = ""


class ActionParser:
    """Normalize native ``tool_calls[]`` or text ``<tool_call>`` / JSON blocks.

    All parsing and argument-schema validation errors are converted into
    ``ActionKind.PARSE_ERROR`` with precise corrective instructions so the
    agent never crashes on malformed LLM output.
    """

    _TOOL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
    _FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

    def __init__(self, registry: ToolRegistry) -> None:
        """Bind ActionParser to ``registry`` for tool-name and schema validation."""
        self._registry = registry

    def parse(self, response: LLMResponseLike) -> ParsedAction:
        """Parse and validate an ``LLMResponseLike`` across native, tag, and text modes.

        Exists so malformed model outputs turn into PARSE_ERROR nudges instead of crashes.
        """
        content = (response.content or "").strip()

        # Prefer structured OpenAI tool_calls[] when the server parsed native tool tokens.
        if response.tool_calls:
            return self._parse_native_calls(response.tool_calls, content)

        # Fall back to XML <tool_call> tag parsing for text-ReAct or unparsed outputs.
        if "<tool_call" in content.lower():
            return self._parse_text_tag(content)

        # Try extracting a fenced JSON tool-call block if the model skipped <tool_call> tags.
        fenced = self._try_extract_fenced_tool_call(content)
        if fenced is not None:
            return fenced

        # Reject completely empty model responses with tailored guidance on length truncation.
        if not content:
            if getattr(response, "finish_reason", "") == "length":
                return ParsedAction(
                    kind=ActionKind.PARSE_ERROR,
                    error_message=(
                        "Output truncated at max_tokens (finish_reason=length) before emitting a "
                        "tool call or final answer. Keep your reasoning brief and directly invoke "
                        "the next tool or provide a concise final answer."
                    ),
                )
            return ParsedAction(
                kind=ActionKind.PARSE_ERROR,
                error_message=(
                    "Empty response received from model. Either invoke a tool or provide a "
                    "concise final answer summarizing your verified changes."
                ),
            )

        return ParsedAction(
            kind=ActionKind.FINAL_ANSWER,
            final_answer=content,
            assistant_content=content,
        )

    def _parse_native_calls(
        self,
        raw_calls: Sequence[RawToolCallLike],
        content: str,
    ) -> ParsedAction:
        """Validate native ``tool_calls[]`` items against ``self._registry``."""
        validated: list[ParsedToolCall] = []
        for idx, tc in enumerate(raw_calls):
            # Surface client-level JSON argument decode failures as self-correction prompts.
            if tc.parse_error:
                return ParsedAction(
                    kind=ActionKind.PARSE_ERROR,
                    assistant_content=content,
                    error_message=(
                        f"Malformed JSON arguments for tool '{tc.name}': {tc.parse_error}. "
                        "Re-emit the tool call with valid JSON object arguments."
                    ),
                )
            checked, err = self._validate_tool(tc.name, tc.arguments)
            # Abort the whole turn on the first invalid tool call so the model fixes it cleanly.
            if err is not None:
                return ParsedAction(
                    kind=ActionKind.PARSE_ERROR,
                    assistant_content=content,
                    error_message=err,
                )
            assert checked is not None
            validated.append(
                ParsedToolCall(
                    id=tc.id or f"call_{idx}",
                    name=tc.name,
                    arguments=checked,
                )
            )
        return ParsedAction(
            kind=ActionKind.TOOL_CALLS,
            tool_calls=tuple(validated),
            assistant_content=content,
        )

    def _parse_text_tag(self, content: str) -> ParsedAction:
        """Extract and validate JSON payloads inside ``<tool_call>...</tool_call>`` tags.

        Exists to recover cleanly when a model emits incomplete or malformed XML tags.
        """
        matches = self._TOOL_TAG_RE.findall(content)
        # Detect unclosed '<tool_call' fragments so they do not pass as final_answer.
        if not matches:
            return ParsedAction(
                kind=ActionKind.PARSE_ERROR,
                assistant_content=content,
                error_message=(
                    "Detected incomplete <tool_call> tag. Format tool calls strictly as: "
                    '<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>'
                ),
            )

        validated: list[ParsedToolCall] = []
        for idx, raw_block in enumerate(matches):
            parsed, err = self._parse_json_tool_payload(raw_block, call_id=f"text_call_{idx}")
            # Return exact JSON or schema error to let the model fix the tag next turn.
            if err is not None:
                return ParsedAction(
                    kind=ActionKind.PARSE_ERROR,
                    assistant_content=content,
                    error_message=err,
                )
            assert parsed is not None
            validated.append(parsed)

        stripped_thought = self._TOOL_TAG_RE.sub("", content).strip()
        return ParsedAction(
            kind=ActionKind.TOOL_CALLS,
            tool_calls=tuple(validated),
            assistant_content=stripped_thought,
        )

    def _try_extract_fenced_tool_call(self, content: str) -> ParsedAction | None:
        """Detect one or more fenced JSON blocks containing a ``name`` key as fallback tool calls.

        Exists so models that wrap single or batched tool JSON in markdown fences still execute tools.
        """
        matches = list(self._FENCED_JSON_RE.finditer(content))
        # Ignore plain prose responses without fenced JSON.
        if not matches:
            return None

        validated: list[ParsedToolCall] = []
        matched_spans: list[tuple[int, int]] = []
        for idx, match in enumerate(matches):
            candidate_raw = match.group(1)
            try:
                obj = json.loads(candidate_raw)
            except json.JSONDecodeError:
                continue
            # Treat fenced JSON without a 'name' key as illustrative prose, not a tool call.
            if not isinstance(obj, dict) or "name" not in obj:
                continue

            parsed, err = self._parse_json_tool_payload(candidate_raw, call_id=f"fenced_call_{idx}")
            # Return parse feedback when a fenced tool call has invalid arguments.
            if err is not None:
                return ParsedAction(
                    kind=ActionKind.PARSE_ERROR,
                    assistant_content=content,
                    error_message=err,
                )
            assert parsed is not None
            validated.append(parsed)
            matched_spans.append(match.span())

        if not validated:
            return None

        # Remove only the matched tool-call fences while keeping any surrounding prose.
        parts: list[str] = []
        cursor = 0
        for start, end in matched_spans:
            parts.append(content[cursor:start])
            cursor = end
        parts.append(content[cursor:])
        cleaned = "".join(parts).strip()
        return ParsedAction(
            kind=ActionKind.TOOL_CALLS,
            tool_calls=tuple(validated),
            assistant_content=cleaned,
        )

    def _parse_json_tool_payload(
        self,
        raw_json: str,
        *,
        call_id: str,
    ) -> tuple[ParsedToolCall | None, str | None]:
        """Decode one JSON tool-call object and validate its name and arguments."""
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            return None, (
                f"Invalid JSON inside tool call: {exc}. "
                'Expected {"name": "<tool>", "arguments": {...}}.'
            )
        # Require a JSON object so lists or scalars fail with clear syntax guidance.
        if not isinstance(payload, dict):
            return None, "Tool call JSON must be an object with 'name' and 'arguments' keys."

        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            return None, "Tool call JSON missing non-empty string field 'name'."

        raw_args = payload.get("arguments", {})
        # Decode stringified JSON arguments occasionally emitted inside text <tool_call> tags.
        if isinstance(raw_args, str):
            try:
                raw_args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return None, f"Tool '{name}' arguments string is invalid JSON: {exc}"
        if not isinstance(raw_args, dict):
            return None, f"Tool '{name}' field 'arguments' must be a JSON object."

        checked, err = self._validate_tool(name.strip(), raw_args)
        if err is not None:
            return None, err
        assert checked is not None
        return ParsedToolCall(id=call_id, name=name.strip(), arguments=checked), None

    def _validate_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        """Look up ``name`` in registry and validate ``arguments`` against its ToolSpec."""
        tool = self._registry.get(name)
        # List valid tool names when the model calls an unregistered tool.
        if tool is None:
            available = ", ".join(sorted(t.spec.name for t in self._registry.list_tools()))
            return None, f"Unknown tool '{name}'. Available tools: {available}."
        try:
            validated = tool.spec.validate_arguments(arguments)
        except ToolValidationError as exc:
            return None, f"Invalid arguments for '{name}': {exc}"
        return validated, None
