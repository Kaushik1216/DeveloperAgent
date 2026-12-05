"""Five-layer Prompt Builder with KV-cache prefix stability and token budget guard."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal

from src.memory.manager import MemoryManager
from src.memory.models import ProjectedTurn
from src.tools.registry import ToolRegistry

from .serializer import ToolSchemaSerializer
from .snapshot import EnvironmentSnapshot
from .templates import build_system_prompt
from .tokenizer import CharHeuristicTokenEstimator, TokenEstimator

PromptMode = Literal["native", "text_react"]


@dataclass(frozen=True)
class PromptConfig:
    """Configuration for prompt assembly and pre-flight context budgeting.

    Attributes:
        mode: ``"native"`` for OpenAI ``tools[]`` calling or ``"text_react"`` for XML-tagged tool calls.
        max_context_tokens: Remote model's ``max_model_len``.
        max_output_tokens: Output completion reserve subtracted from total context.
        budget_safety_reserve: Additional buffer to prevent boundary HTTP 400 overflows.
        epilogue_warning_threshold: Show remaining-steps warning when ``max_steps - step_index <= threshold``.
        extra_system_instructions: Optional domain/task-specific instructions appended to Layer 1.
    """

    mode: PromptMode = "native"
    max_context_tokens: int = 32_768
    max_output_tokens: int = 4_096
    budget_safety_reserve: int = 512
    epilogue_warning_threshold: int = 3
    extra_system_instructions: str = ""

    @property
    def input_token_budget(self) -> int:
        """Compute maximum prompt tokens allowed after reserving completion and safety margin."""
        return max(
            1024,
            self.max_context_tokens - self.max_output_tokens - self.budget_safety_reserve,
        )


@dataclass(frozen=True)
class BuiltPrompt:
    """Assembled LLM payload ready for ``RemoteLLMClient.chat``."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    estimated_tokens: int
    input_budget: int
    compactions_triggered: int
    within_budget: bool


class PromptBuilder:
    """Assembles the 5-layer prompt while enforcing pre-flight token budgets.

    Layers (ordered for maximum remote KV-cache prefix reuse):
        1. **Static System Prefix:** Immutable role, discipline, and tool contracts.
        2. **Environment Snapshot + Task:** Immutable per-task OS/repo tree + issue prompt.
        3. **Working Memory Block:** Tier 1 Pinned Facts + Tier 3 Compacted History.
        4. **Active Trajectory:** Tier 2 Rolling Turn Buffer (Thought/Action/Observation).
        5. **Step Epilogue (Optional):** Remaining-step nudge near ``max_steps``.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        env_snapshot: EnvironmentSnapshot,
        config: PromptConfig | None = None,
        token_estimator: TokenEstimator | None = None,
    ) -> None:
        """Pre-compute the immutable Layer 1 prefix and tool payload for this run.

        Exists so system instructions and tool schemas stay byte-stable across turns.
        """
        self.registry = registry
        self.env_snapshot = env_snapshot
        self.config = config if config is not None else PromptConfig()
        self.estimator: TokenEstimator = (
            token_estimator if token_estimator is not None else CharHeuristicTokenEstimator()
        )

        # Select native tools[] vs text <tool_call> instructions once based on PromptMode.
        self._is_text_react = self.config.mode == "text_react"
        tool_docs = ToolSchemaSerializer.to_text_react_docs(self.registry) if self._is_text_react else ""
        self._system_prompt = build_system_prompt(
            tool_docs_block=tool_docs,
            text_react_mode=self._is_text_react,
            extra_instructions=self.config.extra_system_instructions,
        )
        self._openai_tools = (
            None if self._is_text_react else ToolSchemaSerializer.to_openai_tools(self.registry)
        )

    def build(
        self,
        *,
        task_prompt: str,
        memory: MemoryManager,
        step_index: int,
        max_steps: int,
    ) -> BuiltPrompt:
        """Assemble messages and iteratively compact memory until within token budget.

        Exists as the pre-flight guard preventing ContextOverflowError before HTTP dispatch.
        """
        budget = self.config.input_token_budget
        compactions = 0

        while True:
            messages = self._assemble_messages(
                task_prompt=task_prompt,
                memory=memory,
                step_index=step_index,
                max_steps=max_steps,
            )
            estimated = self.estimator.estimate_messages(messages, self._openai_tools)
            # Dispatch immediately once estimated prompt size fits inside input_token_budget.
            if estimated <= budget:
                return BuiltPrompt(
                    messages=messages,
                    tools=self._openai_tools,
                    estimated_tokens=estimated,
                    input_budget=budget,
                    compactions_triggered=compactions,
                    within_budget=True,
                )
            # Stop compacting if memory reached its minimum footprint; let caller decide.
            if not memory.compact_one_step():
                return BuiltPrompt(
                    messages=messages,
                    tools=self._openai_tools,
                    estimated_tokens=estimated,
                    input_budget=budget,
                    compactions_triggered=compactions,
                    within_budget=False,
                )
            compactions += 1

    def _assemble_messages(
        self,
        *,
        task_prompt: str,
        memory: MemoryManager,
        step_index: int,
        max_steps: int,
    ) -> list[dict[str, Any]]:
        """Compose the 5 ordered prompt layers from current memory snapshot and step index."""
        snapshot = memory.build_snapshot()
        messages: list[dict[str, Any]] = [
            # Layer 1: Static System Prefix (only index 0 uses role='system').
            {"role": "system", "content": self._system_prompt},
            # Layer 2: Environment Snapshot + Immutable Task Prompt.
            {
                "role": "user",
                "content": (
                    f"{self.env_snapshot.render()}\n\n"
                    f"Task:\n{task_prompt.strip()}"
                ),
            },
        ]

        # Emit Layer 3 Working Memory as role='user' so templates rejecting mid-chat system roles work.
        if snapshot.total_raw_turns > 0:
            messages.append(
                {
                    "role": "user",
                    "content": f"[Working Memory]\n{snapshot.working_memory_text}",
                }
            )

        # Layer 4: Active Trajectory (Tier 2 Rolling Turn Buffer).
        for turn in snapshot.active_turns:
            messages.extend(self._format_turn_messages(turn))

        # Inject Layer 5 epilogue warning only near max_steps so the agent wraps up cleanly.
        remaining = max_steps - step_index
        if remaining <= self.config.epilogue_warning_threshold:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"[Budget Notice: You have {max(0, remaining)} step(s) remaining out of "
                        f"{max_steps}. Prioritize verifying your edits and concluding with a final answer.]"
                    ),
                }
            )

        return messages

    def _format_turn_messages(self, turn: ProjectedTurn) -> list[dict[str, Any]]:
        """Render one ``ProjectedTurn`` into OpenAI or text-ReAct chat messages.

        Exists to keep memory storage protocol-agnostic across native and text modes.
        """
        # Render parser self-correction feedback or tool-less turns as plain assistant/user pairs.
        if turn.is_parse_feedback or not turn.tool_name:
            msgs: list[dict[str, Any]] = []
            if turn.assistant_content:
                msgs.append({"role": "assistant", "content": turn.assistant_content})
            msgs.append({"role": "user", "content": f"Feedback:\n{turn.observation}"})
            return msgs

        # Format <tool_call> tags + Observation user messages when in text_react mode.
        if self._is_text_react:
            call_json = json.dumps(
                {"name": turn.tool_name, "arguments": turn.tool_arguments},
                ensure_ascii=False,
            )
            assistant_text = (
                f"{turn.assistant_content}\n<tool_call>{call_json}</tool_call>".strip()
                if turn.assistant_content
                else f"<tool_call>{call_json}</tool_call>"
            )
            return [
                {"role": "assistant", "content": assistant_text},
                {"role": "user", "content": f"Observation ({turn.tool_name}):\n{turn.observation}"},
            ]

        call_id = turn.tool_call_id or f"call_step_{turn.step_index}"
        return [
            {
                "role": "assistant",
                "content": turn.assistant_content or "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": turn.tool_name,
                            "arguments": json.dumps(turn.tool_arguments, ensure_ascii=False),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": turn.tool_name,
                "content": turn.observation,
            },
        ]
