"""LangChain & LangGraph ReAct execution loop, adapters, state machine, parser, and loop guard."""

from .guard import LoopCheckResult, LoopDecision, LoopDetector, LoopGuardConfig, hash_tool_call
from .langchain_agent import AgentConfig, GraphState, LangChainReactAgent, LLMClientProtocol
from .langchain_callbacks import StepMetricsCallbackHandler
from .langchain_models import (
    LLMClientChatModel,
    NormalizedLLMResponse,
    NormalizedToolCall,
    ai_message_to_llm_response,
    create_chat_openai_model,
    ensure_chat_model,
)
from .langchain_prompts import (
    BuiltLangChainPrompt,
    LangChainPromptAdapter,
    langchain_messages_to_openai,
    openai_messages_to_langchain,
)
from .langchain_tools import (
    DeveloperLangChainTool,
    build_args_schema_from_spec,
    registry_to_langchain_tools,
    tool_result_to_message,
)
from .loop import ReactAgent
from .parser import ActionKind, ActionParser, LLMResponseLike, ParsedAction, ParsedToolCall
from .state import AgentState, AgentStatus, StepRecord, TokenTotals

__all__ = [
    "ActionKind",
    "ActionParser",
    "AgentConfig",
    "AgentState",
    "AgentStatus",
    "BuiltLangChainPrompt",
    "DeveloperLangChainTool",
    "GraphState",
    "LLMClientChatModel",
    "LLMClientProtocol",
    "LLMResponseLike",
    "LangChainPromptAdapter",
    "LangChainReactAgent",
    "LoopCheckResult",
    "LoopDecision",
    "LoopDetector",
    "LoopGuardConfig",
    "NormalizedLLMResponse",
    "NormalizedToolCall",
    "ParsedAction",
    "ParsedToolCall",
    "ReactAgent",
    "StepMetricsCallbackHandler",
    "StepRecord",
    "TokenTotals",
    "ai_message_to_llm_response",
    "build_args_schema_from_spec",
    "create_chat_openai_model",
    "ensure_chat_model",
    "hash_tool_call",
    "langchain_messages_to_openai",
    "openai_messages_to_langchain",
    "registry_to_langchain_tools",
    "tool_result_to_message",
]
