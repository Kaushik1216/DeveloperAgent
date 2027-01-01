"""Shared agent configuration and dependency-inverted LLM client protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.memory.models import MemoryConfig
from src.prompt.builder import PromptConfig

from .guard import LoopGuardConfig
from .parser import LLMResponseLike


class LLMClientProtocol(Protocol):
    """Dependency-inverted interface satisfied by ``RemoteLLMClient`` and test doubles."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
    ) -> LLMResponseLike:
        """Execute one chat completion turn and return a normalized response."""


@dataclass(frozen=True)
class AgentConfig:
    """Configuration parameters shared by zero-framework and LangChain agents."""

    max_steps: int = 30
    max_consecutive_parse_errors: int = 3
    max_tool_calls_per_step: int = 8
    parallel_read_tools: bool = True
    require_verification_before_finish: bool = False
    max_verification_nudges: int = 3
    verification_gate_min_remaining_steps: int = 1
    run_baseline_before_loop: bool = False
    run_full_test_suite_on_finish: bool = False
    max_full_suite_retries: int = 3
    full_test_command: str | None = None
    full_test_timeout_s: int = 120
    test_artifacts_dir: str | Path | None = None
    loop_guard: LoopGuardConfig = field(default_factory=LoopGuardConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
