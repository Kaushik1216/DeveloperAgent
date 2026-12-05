"""Zero-framework ReAct execution loop, state machine, parser, and loop guard."""

from .guard import LoopCheckResult, LoopDecision, LoopDetector, LoopGuardConfig, hash_tool_call
from .loop import AgentConfig, LLMClientProtocol, ReactAgent
from .parser import ActionKind, ActionParser, LLMResponseLike, ParsedAction, ParsedToolCall
from .state import AgentState, AgentStatus, StepRecord, TokenTotals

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
    "hash_tool_call",
]
