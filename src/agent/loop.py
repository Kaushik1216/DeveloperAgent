"""Backwards-compatible top-level shim for the zero-framework ``ReactAgent``."""

from __future__ import annotations

from .config import AgentConfig, LLMClientProtocol
from .zero_framework.loop import (
    ReactAgent,
    ZeroFrameworkReactAgent,
    _build_regression_excerpt,
    _build_test_observability,
    _build_test_report,
    _command_targets_existing_tests,
    _extract_pytest_counts_line,
    _extract_pytest_failures,
    _is_context_overflow_error,
    _is_root_scratch_test_file,
    _is_verification_command,
    _norm_rel_path,
    _parse_pytest_counts,
)

__all__ = [
    "AgentConfig",
    "LLMClientProtocol",
    "ReactAgent",
    "ZeroFrameworkReactAgent",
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
