"""Lightweight local git metadata capture for recording exact agent commit per job."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AgentGitMetadata:
    """Git commit state of the developer agent harness when a job executes."""

    commit: str = ""
    branch: str = ""
    dirty: bool | None = None


def capture_agent_git_metadata(repo_dir: str | Path | None = None) -> AgentGitMetadata:
    """Inspect HEAD SHA, branch name, and dirty state of ``repo_dir``.

    Never raises when git is unavailable or ``repo_dir`` is not a git repository.
    """
    cwd = Path(repo_dir).resolve() if repo_dir is not None else Path(__file__).resolve().parents[2]
    if not (cwd / ".git").exists():
        return AgentGitMetadata()

    def _git(*args: str) -> subprocess.CompletedProcess[str] | None:
        try:
            return subprocess.run(
                ["git", *args],
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10.0,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None

    commit_proc = _git("rev-parse", "HEAD")
    commit = commit_proc.stdout.strip() if commit_proc and commit_proc.returncode == 0 else ""

    branch_proc = _git("rev-parse", "--abbrev-ref", "HEAD")
    branch = branch_proc.stdout.strip() if branch_proc and branch_proc.returncode == 0 else ""

    status_proc = _git("status", "--porcelain")
    dirty: bool | None = None
    if status_proc and status_proc.returncode == 0:
        dirty = bool(status_proc.stdout.strip())

    return AgentGitMetadata(commit=commit, branch=branch, dirty=dirty)
