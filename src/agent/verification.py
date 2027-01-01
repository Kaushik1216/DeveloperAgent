"""Verification gate and pytest baseline/post test-suite analysis helpers."""

from __future__ import annotations

import re
import shlex
from typing import Any

_TEST_CMD_RE = re.compile(r"\b(?:pytest|unittest|tox|nox|python3?)\b", re.IGNORECASE)
_PYTEST_OR_RUNNER_RE = re.compile(r"\b(?:pytest|unittest|tox|nox)\b", re.IGNORECASE)
_PYTEST_SUMMARY_LINE_RE = re.compile(r"^(FAILED|ERROR)\s+(\S+)", re.MULTILINE)
_PYTEST_COUNT_LINE_RE = re.compile(
    r"\b(?:\d+\s+(?:passed|failed|error|errors|skipped|xfailed))\b",
    re.IGNORECASE,
)
_PYTEST_COUNT_ITEM_RE = re.compile(
    r"(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed)",
    re.IGNORECASE,
)
_RM_CMD_RE = re.compile(r"\brm\s+(?:-[a-zA-Z]+\s+)*(.+)")
_PY_REMOVE_RE = re.compile(r"(?:os\.remove|os\.unlink)\(\s*['\"]([^'\"]+)['\"]\s*\)")


def extract_pytest_failures(output: str) -> set[str]:
    """Extract unique failing/erroring pytest node IDs from ``short test summary info``."""
    marker = "short test summary info"
    section = output.split(marker, 1)[1] if marker in output else output
    return {f"{m.group(1)} {m.group(2)}" for m in _PYTEST_SUMMARY_LINE_RE.finditer(section)}


def parse_pytest_counts(summary_line: str) -> dict[str, int]:
    """Parse structured test counts from pytest's summary line."""
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0, "xfailed": 0, "xpassed": 0}
    for num, label in _PYTEST_COUNT_ITEM_RE.findall(summary_line or ""):
        key = label.lower()
        if key == "error":
            key = "errors"
        if key in counts:
            counts[key] = int(num)
    return counts


def extract_pytest_counts_line(output: str) -> str:
    """Return the final pytest counts summary line (e.g. '30 failed, 2531 passed ...')."""
    for line in reversed(output.splitlines()):
        stripped = line.strip().strip("=").strip()
        if stripped and _PYTEST_COUNT_LINE_RE.search(stripped):
            return stripped
    return ""


def build_test_report(
    *,
    phase: str,
    command: str,
    exit_code: int | None,
    timed_out: bool,
    duration_ms: float,
    output: str,
) -> dict[str, Any]:
    """Construct a structured, JSON-serializable baseline/post test suite report."""
    summary = extract_pytest_counts_line(output) or (
        "timed out" if timed_out else f"exit_code={exit_code}"
    )
    counts = parse_pytest_counts(summary)
    all_bad = sorted(extract_pytest_failures(output))
    failed_tests = [x[7:] for x in all_bad if x.startswith("FAILED ")]
    error_tests = [x[6:] for x in all_bad if x.startswith("ERROR ")]
    return {
        "phase": phase,
        "command": command,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "duration_ms": round(duration_ms, 2),
        "summary": summary,
        "counts": counts,
        "failed_count": len(failed_tests),
        "error_count": len(error_tests),
        "total_not_passed": len(all_bad),
        "failed_tests": failed_tests,
        "error_tests": error_tests,
        "not_passed_entries": all_bad,
        "output_tail": output[-8000:],
    }


def build_test_observability(
    baseline: dict[str, Any] | None,
    post: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute before/after/regression/fixed observability payload for ``task.json``."""
    base_set = set(baseline.get("not_passed_entries") or []) if baseline else set()
    post_set = set(post.get("not_passed_entries") or []) if post else set()

    def _compact(rep: dict[str, Any] | None) -> dict[str, Any] | None:
        if rep is None:
            return None
        return {
            "summary": rep["summary"],
            "counts": rep["counts"],
            "failed_count": rep["failed_count"],
            "error_count": rep["error_count"],
            "total_not_passed": rep["total_not_passed"],
            "duration_ms": rep["duration_ms"],
            "exit_code": rep["exit_code"],
            "failed_tests": rep["failed_tests"],
            "error_tests": rep["error_tests"],
        }

    diff: dict[str, Any] | None = None
    if baseline is not None and post is not None:
        new_regs = sorted(post_set - base_set)
        still_failing = sorted(post_set & base_set)
        fixed = sorted(base_set - post_set)
        diff = {
            "new_regressions_count": len(new_regs),
            "new_regressions": new_regs,
            "still_failing_count": len(still_failing),
            "still_failing": still_failing,
            "fixed_count": len(fixed),
            "fixed_tests": fixed,
            "delta_not_passed": len(post_set) - len(base_set),
        }

    return {
        "baseline": _compact(baseline),
        "post": _compact(post),
        "diff": diff,
        "artifacts": {
            "baseline_file": "baseline_tests.json" if baseline is not None else None,
            "post_file": "post_tests.json" if post is not None else None,
        },
    }


def build_regression_excerpt(
    output: str,
    regressions: list[str],
    *,
    max_chars: int = 4500,
) -> str:
    """Extract concise failure details matching ``regressions`` plus pytest summary tail."""
    lines = output.splitlines()
    picked: list[str] = []
    reg_nodes = [r.split(" ", 1)[1] if " " in r else r for r in regressions[:25]]
    reg_files = [n.split("::", 1)[0] for n in reg_nodes]
    for ln in lines:
        if any(node in ln for node in reg_nodes) or any(f in ln for f in reg_files):
            picked.append(ln)
            if len(picked) >= 60:
                break
    parts: list[str] = []
    if regressions:
        shown = "\n".join(f"  - {r}" for r in regressions[:40])
        more = f"\n  ... (+{len(regressions) - 40} more)" if len(regressions) > 40 else ""
        parts.append(f"New regressions ({len(regressions)}):\n{shown}{more}")
    if picked:
        parts.append("Matching failure lines:\n" + "\n".join(picked))
    counts = extract_pytest_counts_line(output)
    if counts:
        parts.append(f"Summary: {counts}")
    body = "\n\n".join(parts) if parts else output[-max_chars:]
    return body[:max_chars]


def norm_rel_path(raw: str) -> str:
    """Normalize a workspace-relative path for consistent set membership checks."""
    return raw.replace("\\", "/").lstrip("./").rstrip("/")


def is_verification_command(command: str) -> bool:
    """Return True when a shell command runs pytest/python tests or checks."""
    return bool(_TEST_CMD_RE.search(command or ""))


def is_root_scratch_test_file(rel_path: str) -> bool:
    """Identify ad-hoc root-level scratch scripts like ``test_foo.py``."""
    norm = norm_rel_path(rel_path)
    if "/" in norm or not norm.endswith(".py"):
        return False
    return norm.startswith("test_") or norm.endswith("_test.py")


def extract_removed_paths(command: str) -> list[str]:
    """Extract relative paths removed by shell ``rm`` or inline Python ``os.remove``."""
    removed: list[str] = []
    rm_match = _RM_CMD_RE.search(command or "")
    if rm_match:
        for tok in rm_match.group(1).split():
            cleaned = norm_rel_path(tok.strip("'\";&|"))
            if cleaned:
                removed.append(cleaned)
    for py_rm in _PY_REMOVE_RE.finditer(command or ""):
        cleaned = norm_rel_path(py_rm.group(1))
        if cleaned:
            removed.append(cleaned)
    return removed


def command_targets_existing_tests(command: str, created_files: set[str]) -> bool:
    """Return True when ``command`` runs at least one pre-existing repo test target.

    Prevents the agent from satisfying the Verification Gate solely by writing and
    passing its own new test file or an inline ``python3 -c`` snippet.
    """
    cmd = (command or "").strip()
    if not cmd:
        return False
    try:
        tokens = shlex.split(cmd)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return False

    if "-c" in tokens and any(
        t.lower().endswith(("python", "python3", "python.exe")) for t in tokens[:3]
    ):
        return False

    segments: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in {"&&", "||", ";", "|"}:
            if cur:
                segments.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        segments.append(cur)

    norm_created = {norm_rel_path(p) for p in created_files}

    for seg in segments:
        if not seg:
            continue
        seg_str = " ".join(seg)
        if not _PYTEST_OR_RUNNER_RE.search(seg_str):
            for tok in seg[1:]:
                if tok.startswith("-"):
                    continue
                target = norm_rel_path(tok.split("::", 1)[0])
                base = target.rsplit("/", 1)[-1]
                if target.endswith(".py") and (
                    base.startswith("test_")
                    or base.endswith("_test.py")
                    or target.startswith("tests/")
                ):
                    if target not in norm_created:
                        return True
            continue

        runner_idx = -1
        runner_name = ""
        for i, tok in enumerate(seg):
            low = tok.lower().rsplit("/", 1)[-1]
            if low in {"pytest", "pytest.exe", "tox", "nox", "unittest"}:
                runner_idx = i
                runner_name = low
                break
        if runner_name in {"tox", "nox"}:
            return True

        skip_next = False
        targets: list[str] = []
        for tok in seg[runner_idx + 1 :]:
            if skip_next:
                skip_next = False
                continue
            if tok in {
                "-k",
                "-m",
                "-W",
                "-p",
                "-o",
                "-c",
                "--maxfail",
                "--ignore",
                "--deselect",
                "--rootdir",
                "--timeout",
            }:
                skip_next = True
                continue
            if tok.startswith("-"):
                continue
            if tok == "discover":
                continue
            targets.append(norm_rel_path(tok.split("::", 1)[0]))

        if not targets:
            return True

        if any(t not in norm_created for t in targets):
            return True

    return False


def is_context_overflow_error(exc: Exception) -> bool:
    """Identify context-overflow exceptions without hard-coupling ``src/agent`` to ``src/llm``."""
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "contextoverflow" in name
        or "context_length_exceeded" in msg
        or "context overflow" in msg
        or "maximum context length" in msg
    )
