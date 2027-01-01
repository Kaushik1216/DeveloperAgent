"""Repeat-action and oscillation loop detector for the ReAct loop."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any


class LoopDecision(str, Enum):
    """Action recommendation emitted by ``LoopDetector``."""

    OK = "ok"
    NUDGE = "nudge"
    STALL = "stall"


@dataclass(frozen=True)
class LoopGuardConfig:
    """Thresholds controlling repeat-action warnings and stall termination.

    Attributes:
        repeat_nudge_threshold: Consecutive identical calls before injecting a nudge.
        repeat_stall_threshold: Consecutive identical calls before halting as ``STALLED``.
        cycle_stall_repeats: Alternating 2-step cycle repetitions (e.g. A,B,A,B,A,B) before stall.
    """

    repeat_nudge_threshold: int = 2
    repeat_stall_threshold: int = 4
    cycle_stall_repeats: int = 3
    window_size: int = 16
    window_repeat_nudge_threshold: int = 3
    window_repeat_stall_threshold: int = 5


@dataclass(frozen=True)
class LoopCheckResult:
    """Outcome of checking a candidate tool call against recent action history."""

    decision: LoopDecision
    action_hash: str
    consecutive_repeats: int
    message: str = ""


def hash_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Compute a deterministic short hash for ``(name, canonical_arguments)``.

    Exists so identical tool calls with differently ordered JSON keys hash identically.
    """
    canonical = json.dumps({"name": name, "arguments": arguments}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


class LoopDetector:
    """Detects consecutive identical tool calls and short oscillation cycles."""

    def __init__(self, config: LoopGuardConfig | None = None) -> None:
        """Initialize the loop guard with repeat and cycle thresholds."""
        self.config = config if config is not None else LoopGuardConfig()

    def check_and_record(
        self,
        history_hashes: list[str],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> LoopCheckResult:
        """Record the action hash and decide whether to allow, nudge, or halt as STALLED.

        Exists to break infinite tool-call loops before wasting step/token budgets.
        """
        action_hash = hash_tool_call(tool_name, arguments)
        history_hashes.append(action_hash)

        consecutive = 0
        # Count trailing identical hashes backward from the latest call.
        for h in reversed(history_hashes):
            if h == action_hash:
                consecutive += 1
            else:
                break

        # Halt as STALLED once consecutive identical calls reach repeat_stall_threshold.
        if consecutive >= self.config.repeat_stall_threshold:
            return LoopCheckResult(
                decision=LoopDecision.STALL,
                action_hash=action_hash,
                consecutive_repeats=consecutive,
                message=(
                    f"Agent stalled: repeated identical call '{tool_name}' "
                    f"{consecutive} consecutive times without progress."
                ),
            )

        # Halt as STALLED if the agent oscillates between two calls (A, B, A, B, ...).
        if self._has_alternating_cycle(history_hashes):
            return LoopCheckResult(
                decision=LoopDecision.STALL,
                action_hash=action_hash,
                consecutive_repeats=consecutive,
                message=(
                    "Agent stalled: trapped in a repeating 2-step tool-call oscillation cycle."
                ),
            )

        # Emit a strong nudge (instead of hard-stalling) once total repeats in the sliding window
        # reach window_repeat_stall_threshold so the model can still recover and pivot strategy.
        recent_window = history_hashes[-self.config.window_size :]
        window_count = sum(1 for h in recent_window if h == action_hash)
        if window_count >= self.config.window_repeat_stall_threshold:
            return LoopCheckResult(
                decision=LoopDecision.NUDGE,
                action_hash=action_hash,
                consecutive_repeats=consecutive,
                message=(
                    f"[Loop Guard Warning: You have repeated identical call '{tool_name}' {window_count} times "
                    f"within the last {len(recent_window)} actions without workspace edits. "
                    "Stop repeating this call—apply your edit with edit_file/write_file, inspect a different "
                    "file or symbol, or run tests to make progress.]"
                ),
            )

        # Inject a warning nudge before hard-stalling so the model can pivot strategy.
        if consecutive >= self.config.repeat_nudge_threshold:
            return LoopCheckResult(
                decision=LoopDecision.NUDGE,
                action_hash=action_hash,
                consecutive_repeats=consecutive,
                message=(
                    f"[Loop Guard Notice: You have called '{tool_name}' with identical arguments "
                    f"{consecutive} times in a row. Change strategy—inspect a different file/range, "
                    "search for another symbol, or run tests instead of repeating the same call.]"
                ),
            )

        # Detect non-consecutive re-read/search loops spread across the trailing window.
        if window_count >= self.config.window_repeat_nudge_threshold and not self._is_two_step_prefix(
            history_hashes
        ):
            return LoopCheckResult(
                decision=LoopDecision.NUDGE,
                action_hash=action_hash,
                consecutive_repeats=consecutive,
                message=(
                    f"[Loop Guard Notice: You have already run '{tool_name}' with these exact arguments "
                    f"{window_count} times recently without editing files. Do not re-read unchanged files—"
                    "implement your changes with edit_file/write_file or inspect a different target.]"
                ),
            )

        return LoopCheckResult(
            decision=LoopDecision.OK,
            action_hash=action_hash,
            consecutive_repeats=consecutive,
        )

    @staticmethod
    def _is_two_step_prefix(history: list[str]) -> bool:
        """Return True when trailing history matches an active A-B-A-B-A alternation."""
        return len(history) >= 5 and history[-1] == history[-3] == history[-5] and history[-1] != history[-2]

    def _has_alternating_cycle(self, history: list[str]) -> bool:
        """Detect A-B-A-B alternating oscillation across ``cycle_stall_repeats`` pairs.

        Exists because models sometimes alternate between two tools without progressing.
        """
        needed = self.config.cycle_stall_repeats * 2
        # Need at least 2 * cycle_stall_repeats items to verify a repeating pair.
        if len(history) < needed:
            return False
        tail = history[-needed:]
        a, b = tail[0], tail[1]
        # Skip when a == b since that is handled by the consecutive-repeat check.
        if a == b:
            return False
        return all(tail[i] == (a if i % 2 == 0 else b) for i in range(needed))
