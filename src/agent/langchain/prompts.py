"""Bridge between the 5-layer KV-cache-stable PromptBuilder and LangChain messages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.memory.manager import MemoryManager
from src.prompt.builder import BuiltPrompt, PromptBuilder


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    """Safely convert OpenAI JSON-string or dict tool arguments into a dictionary."""
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            loaded = json.loads(raw_args)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
    return {}


def openai_messages_to_langchain(messages: list[dict[str, Any]]) -> list[BaseMessage]:
    """Convert OpenAI-format prompt dicts into typed LangChain ``BaseMessage`` objects.

    Preserves exact ordering, ``tool_calls`` IDs/names/args, and ``tool_call_id``
    links so remote KV-cache prefixes remain byte-identical across steps.
    """
    converted: list[BaseMessage] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if role == "system":
            converted.append(SystemMessage(content=str(content or "")))
        elif role == "assistant":
            raw_tcs = msg.get("tool_calls") or []
            lc_tcs: list[dict[str, Any]] = []
            for idx, tc in enumerate(raw_tcs):
                fn = tc.get("function") or {}
                lc_tcs.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "name": str(fn.get("name") or tc.get("name") or ""),
                        "args": _parse_tool_args(fn.get("arguments", tc.get("args", {}))),
                        "type": "tool_call",
                    }
                )
            converted.append(
                AIMessage(
                    content=str(content or ""),
                    tool_calls=lc_tcs,
                )
            )
        elif role == "tool":
            converted.append(
                ToolMessage(
                    content=str(content or ""),
                    tool_call_id=str(msg.get("tool_call_id") or ""),
                    name=str(msg.get("name") or ""),
                )
            )
        else:
            converted.append(HumanMessage(content=str(content or "")))
    return converted


def langchain_messages_to_openai(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain ``BaseMessage`` objects back to OpenAI-compatible message dicts."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            out.append({"role": "system", "content": _stringify_content(msg.content)})
        elif isinstance(msg, HumanMessage):
            out.append({"role": "user", "content": _stringify_content(msg.content)})
        elif isinstance(msg, AIMessage):
            payload: dict[str, Any] = {
                "role": "assistant",
                "content": _stringify_content(msg.content),
            }
            if msg.tool_calls:
                payload["tool_calls"] = [
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {
                            "name": str(tc.get("name") or ""),
                            "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                    for idx, tc in enumerate(msg.tool_calls)
                ]
            out.append(payload)
        elif isinstance(msg, ToolMessage):
            item: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": str(msg.tool_call_id),
                "content": _stringify_content(msg.content),
            }
            if msg.name:
                item["name"] = msg.name
            out.append(item)
        else:
            out.append({"role": "user", "content": _stringify_content(msg.content)})
    return out


def _stringify_content(content: Any) -> str:
    """Normalize LangChain message content (string or content-block list) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


@dataclass(frozen=True)
class BuiltLangChainPrompt:
    """Dual representation of a built prompt (LangChain messages + raw PromptTrace source)."""

    lc_messages: list[BaseMessage]
    built_prompt: BuiltPrompt


class LangChainPromptAdapter:
    """Wraps ``PromptBuilder`` to emit LangChain ``BaseMessage`` payloads without drift."""

    def __init__(self, prompt_builder: PromptBuilder) -> None:
        self.prompt_builder = prompt_builder

    def build(
        self,
        *,
        task_prompt: str,
        memory: MemoryManager,
        step_index: int,
        max_steps: int,
    ) -> BuiltLangChainPrompt:
        """Build a budgeted 5-layer prompt and convert it to LangChain messages."""
        built = self.prompt_builder.build(
            task_prompt=task_prompt,
            memory=memory,
            step_index=step_index,
            max_steps=max_steps,
        )
        return BuiltLangChainPrompt(
            lc_messages=openai_messages_to_langchain(built.messages),
            built_prompt=built,
        )
