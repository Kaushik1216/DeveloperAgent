"""Developer Agent implementations: zero-framework and LangChain/LangGraph."""

from __future__ import annotations

from typing import Any

from .config import AgentConfig, LLMClientProtocol
from .guard import LoopCheckResult, LoopDecision, LoopDetector, LoopGuardConfig, hash_tool_call
from .parser import ActionKind, ActionParser, LLMResponseLike, ParsedAction, ParsedToolCall
from .state import AgentState, AgentStatus, StepRecord, TokenTotals
from .zero_framework import ReactAgent, ZeroFrameworkReactAgent

_LANGCHAIN_EXPORTS = {
    "BuiltLangChainPrompt",
    "DeveloperLangChainTool",
    "GraphState",
    "LLMClientChatModel",
    "LangChainPromptAdapter",
    "LangChainReactAgent",
    "NormalizedLLMResponse",
    "NormalizedToolCall",
    "StepMetricsCallbackHandler",
    "ai_message_to_llm_response",
    "build_args_schema_from_spec",
    "create_chat_openai_model",
    "ensure_chat_model",
    "langchain_messages_to_openai",
    "openai_messages_to_langchain",
    "registry_to_langchain_tools",
    "tool_result_to_message",
}


def __getattr__(name: str) -> Any:
    """Lazily import LangChain/LangGraph exports so zero-framework users need no extra deps."""
    if name in _LANGCHAIN_EXPORTS:
        from . import langchain as _lc

        return getattr(_lc, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ActionKind",
    "ActionParser",
    "AgentConfig",
    "AgentState",
    "AgentStatus",
    "LLMClientProtocol",
    "LLMResponseLike",
    "LoopCheckResult",
    "LoopDecision",
    "LoopDetector",
    "LoopGuardConfig",
    "ParsedAction",
    "ParsedToolCall",
    "ReactAgent",
    "StepRecord",
    "TokenTotals",
    "ZeroFrameworkReactAgent",
    "hash_tool_call",
    *sorted(_LANGCHAIN_EXPORTS),
]
