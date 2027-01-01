"""Shared deterministic formatting, truncation, and edit-diagnostic helpers for tools."""

from __future__ import annotations

from typing import Any


def cap_head_tail_output(
    text: str,
    max_bytes: int,
    *,
    label: str = "output",
) -> tuple[str, bool]:
    """Clamp oversized text using a 1/3 head + 2/3 tail split to preserve error tails.

    Exists so both local and Docker shell tools retain tracebacks and test summaries.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, False
    head_budget = max_bytes // 3
    tail_budget = max_bytes - head_budget
    head = encoded[:head_budget].decode("utf-8", errors="ignore")
    tail = encoded[-tail_budget:].decode("utf-8", errors="ignore")
    omitted = len(encoded) - head_budget - tail_budget
    return f"{head}\n... [truncated {omitted} bytes from {label}] ...\n{tail}", True


def find_match_lines(text: str, needle: str) -> list[int]:
    """Locate 1-based start lines of every occurrence of ``needle`` in ``text``."""
    lines: list[int] = []
    pos = 0
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        lines.append(text.count("\n", 0, idx) + 1)
        pos = idx + max(1, len(needle))
    return lines


def find_unique_blankline_insensitive_span(
    text: str,
    needle: str,
) -> tuple[int, int] | None:
    """Locate a unique char span matching ``needle`` ignoring blank lines & trailing spaces.

    Requires at least 2 non-blank lines and preserves exact leading indentation and code
    tokens so it never silently rewrites mismatched logic or wrong-indent blocks.
    Returns ``None`` when there are 0 matches or >1 ambiguous matches.
    """
    needle_non_blank = [ln.rstrip() for ln in needle.splitlines() if ln.strip()]
    if len(needle_non_blank) < 2:
        return None

    orig_lines = text.splitlines(keepends=True)
    # Build character start offsets and stripped non-blank index.
    offsets: list[int] = []
    pos = 0
    non_blank_entries: list[tuple[int, str]] = []
    for idx, raw_ln in enumerate(orig_lines):
        offsets.append(pos)
        pos += len(raw_ln)
        stripped_right = raw_ln.rstrip("\r\n").rstrip()
        if stripped_right.strip():
            non_blank_entries.append((idx, stripped_right))

    m = len(needle_non_blank)
    matches: list[tuple[int, int]] = []
    for i in range(len(non_blank_entries) - m + 1):
        if all(non_blank_entries[i + j][1] == needle_non_blank[j] for j in range(m)):
            start_line_idx = non_blank_entries[i][0]
            end_line_idx = non_blank_entries[i + m - 1][0]
            start_char = offsets[start_line_idx]
            end_char = offsets[end_line_idx] + len(orig_lines[end_line_idx])
            if not needle.endswith("\n") and orig_lines[end_line_idx].endswith("\n"):
                end_char -= 1
            matches.append((start_char, end_char))
            if len(matches) > 1:
                return None

    return matches[0] if len(matches) == 1 else None


def build_edit_mismatch_hint(text: str, needle: str, *, max_snippet_lines: int = 12) -> str:
    """Suggest line numbers and an exact line-numbered snippet near a failed ``old_str``."""
    first_non_empty = next((ln.strip() for ln in needle.splitlines() if ln.strip()), "")
    if not first_non_empty:
        return ""
    file_lines = text.splitlines()
    candidate_lines = [
        i + 1
        for i, line in enumerate(file_lines)
        if first_non_empty in line
    ]
    if not candidate_lines:
        return ""
    shown = ", ".join(str(n) for n in candidate_lines[:5])
    hint = f" Hint: '{first_non_empty[:60]}' appears near line(s) {shown}."
    anchor = candidate_lines[0]
    start = max(1, anchor - 1)
    end = min(len(file_lines), start + max_snippet_lines - 1)
    width = len(str(end))
    snippet = "\n".join(f"{ln_no:>{width}}| {file_lines[ln_no - 1]}" for ln_no in range(start, end + 1))
    return f"{hint}\nActual file lines {start}-{end}:\n{snippet}"


def format_line_numbered_slice(
    all_lines: list[str],
    *,
    rel_path: str,
    start_line: int,
    end_line: int | None,
    max_lines: int,
    max_bytes: int,
) -> tuple[bool, str, str | None, dict[str, Any]]:
    """Render a bounded 1-based line-numbered slice with byte and line caps."""
    total_lines = len(all_lines)
    if start_line < 1:
        return False, "", f"start_line must be >= 1, got {start_line}.", {}

    if total_lines == 0:
        return (
            True,
            f"File: {rel_path} (0 lines, empty)",
            None,
            {"path": rel_path, "total_lines": 0, "start_line": 1, "end_line": 0},
        )

    if start_line > total_lines:
        return (
            False,
            "",
            f"start_line ({start_line}) exceeds file length ({total_lines} lines) for '{rel_path}'.",
            {},
        )

    requested_end = end_line if end_line is not None else start_line + max_lines - 1
    if requested_end < start_line:
        return (
            False,
            "",
            f"end_line ({requested_end}) must be >= start_line ({start_line}).",
            {},
        )

    effective_end = min(requested_end, start_line + max_lines - 1, total_lines)
    width = len(str(effective_end))
    formatted_lines: list[str] = []
    used_bytes = 0
    byte_capped = False
    actual_end = start_line - 1

    for idx in range(start_line, effective_end + 1):
        rendered = f"{idx:>{width}}| {all_lines[idx - 1]}"
        rendered_bytes = len(rendered.encode("utf-8")) + 1
        if formatted_lines and used_bytes + rendered_bytes > max_bytes:
            byte_capped = True
            break
        formatted_lines.append(rendered)
        used_bytes += rendered_bytes
        actual_end = idx

    header = f"File: {rel_path} (lines {start_line}-{actual_end} of {total_lines})"
    notes: list[str] = []
    if byte_capped:
        notes.append(f"output capped at {max_bytes} bytes")
    if actual_end < total_lines:
        notes.append(f"more lines remain ({actual_end + 1}-{total_lines})")
    footer = f"\n... [{'; '.join(notes)}]" if notes else ""

    metadata = {
        "path": rel_path,
        "start_line": start_line,
        "end_line": actual_end,
        "total_lines": total_lines,
        "truncated": byte_capped or actual_end < total_lines,
    }
    return True, f"{header}\n" + "\n".join(formatted_lines) + footer, None, metadata
