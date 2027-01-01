"""Core ReAct execution engine backed by LangChain & LangGraph ``StateGraph``."""

from __future__ import annotations

from .langchain_agent import AgentConfig, LangChainReactAgent, LLMClientProtocol
from .verification import (
    build_regression_excerpt as _build_regression_excerpt,
    build_test_observability as _build_test_observability,
    build_test_report as _build_test_report,
    command_targets_existing_tests as _command_targets_existing_tests,
    extract_pytest_counts_line as _extract_pytest_counts_line,
    extract_pytest_failures as _extract_pytest_failures,
    is_context_overflow_error as _is_context_overflow_error,
    is_root_scratch_test_file as _is_root_scratch_test_file,
    is_verification_command as _is_verification_command,
    norm_rel_path as _norm_rel_path,
    parse_pytest_counts as _parse_pytest_counts,
)


class ReactAgent(LangChainReactAgent):
    """Backwards-compatible ReAct agent alias powered by ``LangChainReactAgent`` (LangGraph).

    Accepts either a native LangChain ``BaseChatModel`` (via ``chat_model=`` or ``llm_client=``)
    or any ``LLMClientProtocol`` implementation (such as ``RemoteLLMClient`` or test doubles).
    """


__all__ = [
    "AgentConfig",
    "LLMClientProtocol",
    "LangChainReactAgent",
    "ReactAgent",
    "_build_regression_excerpt",
    "_build_test_observability",
    "_build_test_report",
    "_command_targets_existing_tests",
    "_extract_pytest_counts_line",
    "_extract_pytest_failures",
    "_is_context_overflow_error",
    "_is_root_scratch_test_file",
    "_is_verification_command",
    "_norm_rel_path",
    "_parse_pytest_counts",
]
