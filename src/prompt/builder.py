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

        # Layer 4: Active Trajectory (Tier 2 Rolling Turn Buffer, grouped by step_index).
        # Placed before mutable Working Memory so prior turns keep a byte-stable KV-cache prefix.
        for group in self._group_turns_by_step(snapshot.active_turns):
            messages.extend(self._format_turn_group_messages(group))

        # Emit Layer 3 Working Memory as role='user' at the tail so mutating facts/summaries
        # never invalidate the KV cache for earlier active trajectory messages.
        if snapshot.total_raw_turns > 0:
            messages.append(
                {
                    "role": "user",
                    "content": f"[Working Memory]\n{snapshot.working_memory_text}",
                }
            )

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

    @staticmethod
    def _group_turns_by_step(turns: tuple[ProjectedTurn, ...] | list[ProjectedTurn]) -> list[list[ProjectedTurn]]:
        """Group consecutive tool turns sharing the same ``step_index`` into one LLM turn.

        Exists so OpenAI/vLLM receives a single assistant message with all emitted tool_calls[]
        followed immediately by matching role='tool' responses.
        """
        groups: list[list[ProjectedTurn]] = []
        for turn in turns:
            is_tool = not turn.is_parse_feedback and bool(turn.tool_name)
            if (
                groups
                and is_tool
                and not groups[-1][0].is_parse_feedback
                and bool(groups[-1][0].tool_name)
                and groups[-1][0].step_index == turn.step_index
            ):
                groups[-1].append(turn)
            else:
                groups.append([turn])
        return groups

    def _format_turn_group_messages(self, group: list[ProjectedTurn]) -> list[dict[str, Any]]:
        """Render one single- or multi-tool step group into OpenAI or text-ReAct messages."""
        first = group[0]
        # Render parser self-correction feedback or tool-less turns as plain assistant/user pairs.
        if first.is_parse_feedback or not first.tool_name:
            msgs: list[dict[str, Any]] = []
            if first.assistant_content:
                msgs.append({"role": "assistant", "content": first.assistant_content})
            msgs.append({"role": "user", "content": f"Feedback:\n{first.observation}"})
            return msgs

        # Format multiple <tool_call> blocks + combined Observations when in text_react mode.
        if self._is_text_react:
            call_blocks = [
                f"<tool_call>{json.dumps({'name': t.tool_name, 'arguments': t.tool_arguments}, ensure_ascii=False)}</tool_call>"
                for t in group
            ]
            joined_calls = "\n".join(call_blocks)
            assistant_text = (
                f"{first.assistant_content}\n{joined_calls}".strip()
                if first.assistant_content
                else joined_calls
            )
            obs_blocks = [f"Observation ({t.tool_name}):\n{t.observation}" for t in group]
            return [
                {"role": "assistant", "content": assistant_text},
                {"role": "user", "content": "\n\n".join(obs_blocks)},
            ]

        tool_calls_payload: list[dict[str, Any]] = []
        tool_messages: list[dict[str, Any]] = []
        for idx, t in enumerate(group):
            call_id = t.tool_call_id or f"call_step_{t.step_index}_{idx}"
            tool_calls_payload.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": t.tool_name,
                        "arguments": json.dumps(t.tool_arguments, ensure_ascii=False),
                    },
                }
            )
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": t.tool_name,
                    "content": t.observation,
                }
            )
        return [
            {
                "role": "assistant",
                "content": first.assistant_content or "",
                "tool_calls": tool_calls_payload,
            },
            *tool_messages,
        ]

    def _format_turn_messages(self, turn: ProjectedTurn) -> list[dict[str, Any]]:
        """Render one ``ProjectedTurn`` into OpenAI or text-ReAct chat messages."""
        return self._format_turn_group_messages([turn])
