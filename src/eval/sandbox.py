"""Isolated per-task workspace setup, patch capture, verification, and teardown."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .models import EvalTask, VerificationResult


def _force_remove_readonly(func: object, path: str, exc_info: object) -> None:
    """Clear read-only attributes so shutil.rmtree deletes .git pack files on Windows.

    Exists because git marks pack/index files read-only, causing cleanup PermissionError.
    """
    try:
        os.chmod(path, stat.S_IWRITE)
        # Re-invoke the failed unlink/rmdir operation after clearing read-only bit.
        if callable(func):
            func(path)
    except OSError:
        pass


def _safe_rmtree(path: Path) -> None:
    """Remove temporary workspace directory if it exists, handling read-only git files."""
    if path.exists():
        shutil.rmtree(path, onerror=_force_remove_readonly)


def _run_git(cwd: Path, args: list[str], *, check: bool = True, input_text: str | None = None) -> subprocess.CompletedProcess[str]:
    """Execute a git subcommand inside ``cwd`` with UTF-8 decoding and optional stdin patch.

    Exists to centralize git subprocess flags and error formatting for workspace ops.
    """
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60.0,
        check=False,
    )
    # Raise a clear diagnostic error only when caller requests strict return-code checking.
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (code={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


class TaskWorkspaceManager:
    """Manages isolated git copies for Agent Phase execution and Verification Phase testing."""

    def __init__(
        self,
        snapshots_dir: str | Path,
        *,
        test_command: str | None = None,
        test_timeout_s: int = 120,
    ) -> None:
        """Configure snapshot root, verification command, and test timeout."""
        self.snapshots_dir = Path(snapshots_dir).resolve()
        self.test_command = test_command or f'"{sys.executable}" -m pytest'
        self.test_timeout_s = test_timeout_s

    def resolve_snapshot_path(self, repo_slug: str) -> Path:
        """Locate the local snapshot directory for ``repo_slug`` across naming conventions.

        Exists because snapshots may be stored as ``org__repo``, ``org_repo``, or ``repo``.
        """
        candidates = [
            self.snapshots_dir / repo_slug.replace("/", "__"),
            self.snapshots_dir / repo_slug.replace("/", "_"),
            self.snapshots_dir / repo_slug,
            self.snapshots_dir / repo_slug.split("/")[-1],
        ]
        for cand in candidates:
            # Return the first matching directory layout present under snapshots_dir.
            if cand.exists() and cand.is_dir():
                return cand
        raise FileNotFoundError(
            f"No snapshot found for repo '{repo_slug}' under '{self.snapshots_dir}'."
        )

    @contextmanager
    def open_task_workspace(self, task: EvalTask) -> Iterator[Path]:
        """Yield a clean, isolated repo directory checked out at ``task.base_commit``.

        Exists so agent edits never leak across tasks or mutate the source snapshot.
        """
        source = self.resolve_snapshot_path(task.repo)
        temp_root = Path(tempfile.mkdtemp(prefix="devagent_task_"))
        workspace = temp_root / "repo"
        try:
            self._prepare_clean_copy(source, workspace, task.base_commit)
            yield workspace
        finally:
            # Always clean up the temporary clone even if the agent raises an exception.
            _safe_rmtree(temp_root)

    def capture_git_diff(self, workspace: Path) -> str:
        """Capture all modified and newly created files as a unified git diff.

        Exists because write_file creates untracked files that plain ``git diff`` would miss.
        """
        # Return empty diff when workspace is not a git repository.
        if not (workspace / ".git").exists():
            return ""
        # Stage intent-to-add on untracked files so newly written files appear in git diff.
        _run_git(workspace, ["add", "-N", "."], check=False)
        proc = _run_git(workspace, ["diff", "--binary"], check=False)
        return proc.stdout

    def verify_patch(self, task: EvalTask, agent_patch: str) -> VerificationResult:
        """Apply ``agent_patch`` + ``task.test_patch`` to a fresh copy and run pytest.

        Exists to verify fixes hermetically without trusting any test edits made by the agent.
        """
        source = self.resolve_snapshot_path(task.repo)
        temp_root = Path(tempfile.mkdtemp(prefix="devagent_verify_"))
        verify_dir = temp_root / "repo"
        try:
            self._prepare_clean_copy(source, verify_dir, task.base_commit)

            # Apply agent patch only if non-empty; empty patch skips straight to test_patch.
            if agent_patch.strip():
                apply_agent = _run_git(
                    verify_dir,
                    ["apply", "--whitespace=nowarn", "-"],
                    check=False,
                    input_text=agent_patch,
                )
                # Record WRONG_EDIT failure if the captured diff does not apply cleanly.
                if apply_agent.returncode != 0:
                    return VerificationResult(
                        passed=False,
                        patch_applied=False,
                        test_patch_applied=False,
                        exit_code=None,
                        output=apply_agent.stderr or apply_agent.stdout,
                        error=f"Agent patch failed to apply cleanly: {apply_agent.stderr.strip()}",
                    )

            # Apply ground-truth evaluation test_patch when present in the task manifest.
            if task.test_patch.strip():
                apply_test = _run_git(
                    verify_dir,
                    ["apply", "--whitespace=nowarn", "-"],
                    check=False,
                    input_text=task.test_patch,
                )
                if apply_test.returncode != 0:
                    return VerificationResult(
                        passed=False,
                        patch_applied=True,
                        test_patch_applied=False,
                        exit_code=None,
                        output=apply_test.stderr or apply_test.stdout,
                        error=f"Ground-truth test_patch failed to apply: {apply_test.stderr.strip()}",
                    )

            env = dict(os.environ)
            env.update({"CI": "true", "GIT_TERMINAL_PROMPT": "0", "PAGER": "cat"})
            try:
                test_proc = subprocess.run(
                    self.test_command,
                    shell=True,
                    cwd=str(verify_dir),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.test_timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                partial = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
                return VerificationResult(
                    passed=False,
                    patch_applied=True,
                    test_patch_applied=True,
                    exit_code=None,
                    output=partial,
                    error=f"Verification tests timed out after {self.test_timeout_s}s.",
                )

            combined_out = (test_proc.stdout + "\n" + test_proc.stderr).strip()
            return VerificationResult(
                passed=(test_proc.returncode == 0),
                patch_applied=True,
                test_patch_applied=True,
                exit_code=test_proc.returncode,
                output=combined_out,
                error=None if test_proc.returncode == 0 else f"pytest exited with {test_proc.returncode}",
            )
        finally:
            _safe_rmtree(temp_root)

    def _prepare_clean_copy(self, source: Path, dest: Path, base_commit: str) -> None:
        """Copy snapshot directory to ``dest`` and reset git state to ``base_commit``."""
        shutil.copytree(source, dest, symlinks=True)
        # Hard-reset and clean untracked files when checking out a specific base SHA.
        if (dest / ".git").exists() and base_commit and base_commit != "HEAD":
            _run_git(dest, ["reset", "--hard", base_commit], check=True)
            _run_git(dest, ["clean", "-fd"], check=True)
