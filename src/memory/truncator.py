"""Deterministic head+tail observation truncator for large tool outputs."""

from __future__ import annotations


class ObservationTruncator:
    """Truncate single tool observations by line and byte limits.

    Preserves the beginning (context/headers) and tail (stack traces, pytest
    summaries, exit codes) while replacing the middle with an explicit marker.
    """

    def __init__(
        self,
        max_lines: int = 160,
        max_bytes: int = 12_000,
        head_lines_ratio: float = 0.45,
    ) -> None:
        """Validate and store head+tail line/byte caps for single observations.

        Exists so individual huge tool outputs cannot exhaust the model context window.
        """
        # Reject degenerate caps that cannot accommodate a head+marker+tail split.
        if max_lines < 4:
            raise ValueError("max_lines must be >= 4")
        if max_bytes < 256:
            raise ValueError("max_bytes must be >= 256")
        if not 0.1 <= head_lines_ratio <= 0.9:
            raise ValueError("head_lines_ratio must be between 0.1 and 0.9")
        self.max_lines = max_lines
        self.max_bytes = max_bytes
        self.head_lines_ratio = head_lines_ratio

    def truncate(self, text: str) -> str:
        """Return ``text`` clamped by ``max_lines`` and ``max_bytes`` keeping head and tail.

        Exists to keep file headers at the top and tracebacks/test summaries at the tail.
        """
        # Short-circuit empty strings cleanly.
        if not text:
            return text

        lines = text.splitlines()
        raw_bytes = len(text.encode("utf-8"))
        # Skip truncation altogether when both line and byte budgets are satisfied.
        if len(lines) <= self.max_lines and raw_bytes <= self.max_bytes:
            return text

        # Split by line count first when line count exceeds max_lines.
        if len(lines) > self.max_lines:
            head_count = max(2, int(self.max_lines * self.head_lines_ratio))
            tail_count = max(2, self.max_lines - head_count)
            omitted_lines = len(lines) - head_count - tail_count
            head_part = "\n".join(lines[:head_count])
            tail_part = "\n".join(lines[-tail_count:])
            omitted_bytes = max(
                0,
                raw_bytes - len(head_part.encode("utf-8")) - len(tail_part.encode("utf-8")),
            )
            marker = f"... [omitted {omitted_lines} lines / {omitted_bytes} bytes] ..."
            candidate = f"{head_part}\n{marker}\n{tail_part}"
        else:
            candidate = text

        encoded = candidate.encode("utf-8")
        # Return immediately if line-splitting already brought bytes within max_bytes.
        if len(encoded) <= self.max_bytes:
            return candidate

        # Clamp by UTF-8 bytes when very long single lines blow the byte budget.
        marker_reserve = 80
        usable = max(128, self.max_bytes - marker_reserve)
        head_b = int(usable * self.head_lines_ratio)
        tail_b = usable - head_b
        head_str = encoded[:head_b].decode("utf-8", errors="ignore").rstrip("\n")
        tail_str = encoded[-tail_b:].decode("utf-8", errors="ignore").lstrip("\n")
        omitted_b = max(0, len(encoded) - head_b - tail_b)
        return f"{head_str}\n... [omitted {omitted_b} bytes] ...\n{tail_str}"
