"""LangChain callback handler capturing LLM latency, TTFT, and tool timing telemetry."""

from __future__ import annotations

import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class StepMetricsCallbackHandler(BaseCallbackHandler):
    """Lightweight LangChain ``BaseCallbackHandler`` recording per-turn timing and TTFT."""

    def __init__(self) -> None:
        super().__init__()
        self.reset()

    def reset(self) -> None:
        """Clear recorded metrics before a new LLM step executes."""
        self._llm_start_times: dict[UUID, float] = {}
        self.last_latency_ms: float | None = None
        self.last_ttft_ms: float | None = None
        self.tool_events: list[dict[str, Any]] = []
        self.llm_errors: list[str] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        self._llm_start_times[run_id] = time.perf_counter()

    def on_llm_new_token(self, token: str, *, run_id: UUID, **kwargs: Any) -> None:
        if self.last_ttft_ms is None and run_id in self._llm_start_times:
            self.last_ttft_ms = (time.perf_counter() - self._llm_start_times[run_id]) * 1000.0

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        start = self._llm_start_times.pop(run_id, None)
        if start is not None:
            self.last_latency_ms = (time.perf_counter() - start) * 1000.0

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        self._llm_start_times.pop(run_id, None)
        self.llm_errors.append(f"{type(error).__name__}: {error}")

    def on_tool_end(self, output: Any, *, run_id: UUID, name: str | None = None, **kwargs: Any) -> None:
        self.tool_events.append({"event": "end", "name": name or ""})

    def on_tool_error(self, error: BaseException, *, run_id: UUID, name: str | None = None, **kwargs: Any) -> None:
        self.tool_events.append({"event": "error", "name": name or "", "error": str(error)})
