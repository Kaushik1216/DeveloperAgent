"""Token estimation protocols and conservative pre-flight budget helpers."""

from __future__ import annotations

import json
import math
from typing import Any, Protocol


class TokenEstimator(Protocol):
    """Protocol for estimating prompt token counts before LLM dispatch."""

    def estimate_text(self, text: str) -> int:
        """Estimate token count for a single string."""

    def estimate_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """Estimate total prompt tokens across chat messages and tool schemas."""


class CharHeuristicTokenEstimator:
    """Conservative zero-dependency BPE proxy (1.15x chars / 3.5 + per-message framing)."""

    def __init__(
        self,
        chars_per_token: float = 3.5,
        safety_multiplier: float = 1.15,
        per_message_overhead: int = 8,
    ) -> None:
        """Configure conservative character-to-token heuristics without external tokenizers.

        Exists so pre-flight context budgeting works offline and zero-dependency.
        """
        self.chars_per_token = chars_per_token
        self.safety_multiplier = safety_multiplier
        self.per_message_overhead = per_message_overhead

    def estimate_text(self, text: str) -> int:
        """Estimate token count for ``text`` with a conservative safety multiplier."""
        # Empty strings consume zero content tokens.
        if not text:
            return 0
        raw = (len(text) / self.chars_per_token) * self.safety_multiplier
        return max(1, math.ceil(raw))

    def estimate_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> int:
        """Estimate total tokens across chat messages, tool calls, and tool schemas.

        Exists so PromptBuilder triggers compaction before vLLM rejects an oversized payload.
        """
        total = 4  # reply priming overhead
        for msg in messages:
            total += self.per_message_overhead
            content = msg.get("content")
            # Estimate string content directly or serialize structured content blocks.
            if isinstance(content, str):
                total += self.estimate_text(content)
            elif content is not None:
                total += self.estimate_text(json.dumps(content, ensure_ascii=False))

            tool_calls = msg.get("tool_calls")
            # Count assistant tool_calls JSON because vLLM serializes them into the prompt.
            if tool_calls:
                total += self.estimate_text(json.dumps(tool_calls, ensure_ascii=False))

            name = msg.get("name")
            # Include tool name tokens on role='tool' observation messages.
            if isinstance(name, str):
                total += self.estimate_text(name)

        # Include JSON schema definitions because vLLM injects them into the system template.
        if tools:
            total += self.estimate_text(json.dumps(tools, ensure_ascii=False))

        return total
