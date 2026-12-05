"""Timeout-guarded shell execution tool (``run_shell``) with process-tree cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from typing import Any

from .sandbox import WorkspaceSandbox
from .schema import BaseTool, ToolParameter, ToolResult, ToolSpec


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Terminate a timed-out subprocess and all of its child processes.

    Exists so shell timeouts never leave orphan test runners or background workers alive.
    """
    # Skip cleanup if the process already exited before termination ran.
    if proc.poll() is not None:
        return
    # Use taskkill /T on Windows and killpg on POSIX to kill child processes too.
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=3.0)
    except subprocess.TimeoutExpired:
        proc.kill()


class RunShellTool(BaseTool):
    """Execute non-interactive shell commands inside the workspace root."""

    _SPEC = ToolSpec(
        name="run_shell",
        description=(
            "Run a shell command inside the repository root (e.g., pytest, git diff, linters). "
            "Runs non-interactively with strict timeout enforcement and output caps."
        ),
        parameters=(
            ToolParameter(
                name="command",
                param_type="string",
                description="Shell command to execute in the workspace root.",
                required=True,
            ),
            ToolParameter(
                name="timeout_s",
                param_type="integer",
                description="Timeout in seconds (1-300, defaults to 30).",
                required=False,
                default=30,
            ),
        ),
        is_mutating=True,
        is_read_only=False,
    )

    def __init__(
        self,
        sandbox: WorkspaceSandbox,
        default_timeout_s: int = 30,
        max_timeout_s: int = 300,
        max_output_bytes: int = 24_000,
    ) -> None:
        """Bind run_shell to workspace cwd with timeout and output byte limits."""
        self._sandbox = sandbox
        self._default_timeout_s = default_timeout_s
        self._max_timeout_s = max_timeout_s
        self._max_output_bytes = max_output_bytes

    @property
    def spec(self) -> ToolSpec:
        """Return the declarative ToolSpec for run_shell."""
        return self._SPEC

    def execute(self, command: str, timeout_s: int | None = None) -> ToolResult:
        """Execute ``command`` in ``self._sandbox.root`` with process-tree timeout cleanup.

        Exists so the agent can run pytest, linters, and git checks safely without hangs.
        """
        # Reject empty or whitespace-only commands immediately.
        if not command or not command.strip():
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output="",
                error="command must be non-empty.",
            )

        effective_timeout = max(
            1,
            min(int(timeout_s if timeout_s is not None else self._default_timeout_s), self._max_timeout_s),
        )
        env = dict(os.environ)
        # Force non-interactive mode so git/pagers/CLI tools fail instead of blocking on stdin.
        env.update(
            {
                "CI": "true",
                "GIT_TERMINAL_PROMPT": "0",
                "PAGER": "cat",
                "TERM": "dumb",
                "PYTHONUNBUFFERED": "1",
            }
        )

        popen_kwargs: dict[str, Any] = {
            "shell": True,
            "cwd": str(self._sandbox.root),
            "env": env,
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
        }
        # Start a new process group/session so timeout cleanup kills the entire tree.
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        t0 = time.perf_counter()
        proc = subprocess.Popen(command, **popen_kwargs)
        timed_out = False
        raw_output = b""
        try:
            raw_output, _ = proc.communicate(timeout=effective_timeout)
        except subprocess.TimeoutExpired as exc:
            timed_out = True
            partial = exc.output if isinstance(exc.output, bytes) else b""
            _terminate_process_tree(proc)
            raw_output = partial
        duration_ms = (time.perf_counter() - t0) * 1000.0

        text = raw_output.decode("utf-8", errors="replace").strip()
        text, was_truncated = self._cap_output(text)

        # Report timeout failure along with any partial stdout captured before killing.
        if timed_out:
            return ToolResult(
                tool_name=self.spec.name,
                success=False,
                output=text,
                error=f"Command timed out after {effective_timeout}s and process tree was terminated.",
                metadata={
                    "command": command,
                    "timed_out": True,
                    "exit_code": None,
                    "truncated": was_truncated,
                },
                duration_ms=duration_ms,
            )

        exit_code = proc.returncode if proc.returncode is not None else -1
        header = f"exit_code={exit_code}"
        combined = f"{header}\n{text}" if text else header
        return ToolResult(
            tool_name=self.spec.name,
            success=(exit_code == 0),
            output=combined,
            error=None if exit_code == 0 else f"Command exited with code {exit_code}.",
            metadata={
                "command": command,
                "timed_out": False,
                "exit_code": exit_code,
                "truncated": was_truncated,
            },
            duration_ms=duration_ms,
        )

    def _cap_output(self, text: str) -> tuple[str, bool]:
        """Clamp oversized shell logs using a head+tail split to preserve error tails.

        Exists because test/build failures print summaries and tracebacks at the end.
        """
        encoded = text.encode("utf-8")
        if len(encoded) <= self._max_output_bytes:
            return text, False
        head_budget = self._max_output_bytes // 3
        tail_budget = self._max_output_bytes - head_budget
        head = encoded[:head_budget].decode("utf-8", errors="ignore")
        tail = encoded[-tail_budget:].decode("utf-8", errors="ignore")
        omitted = len(encoded) - head_budget - tail_budget
        return f"{head}\n... [truncated {omitted} bytes from shell output] ...\n{tail}", True
