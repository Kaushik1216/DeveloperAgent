"""Isolated per-task workspace setup, patch capture, verification, and teardown."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from src.prompt.snapshot import EnvironmentSnapshot

from .docker_sandbox import DockerConfig, DockerSandboxManager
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


def _run_git(
    cwd: Path,
    args: list[str],
    *,
    check: bool = True,
    input_text: str | None = None,
    timeout_s: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    """Execute a git subcommand inside ``cwd`` with UTF-8 decoding and optional stdin patch.

    Exists to centralize git subprocess flags, preserve LF line endings on Windows stdin, and format errors.
    """
    stdin_bytes: bytes | None = None
    if input_text is not None:
        normalized = input_text.replace("\r\n", "\n")
        if normalized and not normalized.endswith("\n"):
            normalized += "\n"
        stdin_bytes = normalized.encode("utf-8")

    raw_proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        input=stdin_bytes,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    proc = subprocess.CompletedProcess(
        args=raw_proc.args,
        returncode=raw_proc.returncode,
        stdout=raw_proc.stdout.decode("utf-8", errors="replace"),
        stderr=raw_proc.stderr.decode("utf-8", errors="replace"),
    )
    # Raise a clear diagnostic error only when caller requests strict return-code checking.
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (code={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc


def _extract_test_files(test_patch: str) -> list[str]:
    """Extract test file paths modified or created by ``test_patch`` unified diffs.

    Exists so default pytest verification runs only the task's target test files.
    """
    strict_files: list[str] = []
    dir_fallback_files: list[str] = []
    for line in test_patch.splitlines():
        if not line.startswith("+++ b/"):
            continue
        rel = line[6:].strip()
        if not rel.endswith(".py"):
            continue
        p = Path(rel)
        name = p.name
        if (name.startswith("test_") or name.endswith("_test.py")) and rel not in strict_files:
            strict_files.append(rel)
        elif (
            name != "conftest.py"
            and any(part in {"tests", "test"} for part in p.parts[:-1])
            and rel not in dir_fallback_files
        ):
            dir_fallback_files.append(rel)
    return strict_files or dir_fallback_files


_MISSING_MODULE_RE = re.compile(r"ModuleNotFoundError:\s+No module named ['\"]([a-zA-Z0-9_.-]+)['\"]")
_MISSING_OPT_ASSERT_RE = re.compile(
    r"AssertionError:\s+([a-zA-Z0-9_.-]+)\s+must be installed",
    re.IGNORECASE,
)
_LOCAL_GIT_EXCLUDE_RULES = (
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    "*.egg-info/",
    ".pdm-build/",
    "build/",
    "dist/",
    ".coverage",
)


def _extract_missing_modules(output: str) -> list[str]:
    """Extract unique missing module names from import errors or optional-dep assertions."""
    found: list[str] = []
    for match in _MISSING_MODULE_RE.finditer(output):
        top = match.group(1).split(".", 1)[0].strip()
        if top and top not in found:
            found.append(top)
    for match in _MISSING_OPT_ASSERT_RE.finditer(output):
        pkg = match.group(1).strip().lower()
        if pkg and pkg not in found:
            found.append(pkg)
    return found


class TaskWorkspaceManager:
    """Manages isolated git copies for Agent Phase execution and Verification Phase testing."""

    def __init__(
        self,
        snapshots_dir: str | Path,
        *,
        test_command: str | None = None,
        python_executable: str | None = None,
        test_timeout_s: int = 120,
        use_docker: bool = False,
        docker_config: DockerConfig | None = None,
        docker_manager: DockerSandboxManager | None = None,
    ) -> None:
        """Configure snapshot root, verification command, test timeout, and optional Docker sandbox."""
        self.snapshots_dir = Path(snapshots_dir).resolve()
        self._has_custom_test_command = test_command is not None
        py_exe = (python_executable or "").strip() or sys.executable
        self.test_command = test_command or (
            "python3 -m pytest" if use_docker else f'"{py_exe}" -m pytest'
        )
        self.test_timeout_s = test_timeout_s
        self.use_docker = use_docker
        self.docker_manager = (
            docker_manager
            if docker_manager is not None
            else (DockerSandboxManager(docker_config) if use_docker else None)
        )
        self._container_baseline_pkgs: dict[str, dict[str, str]] = {}

    def _build_scoped_test_command(self, test_patch: str) -> str:
        """Scope default pytest command to files modified in ``test_patch`` when available."""
        cmd = self.test_command
        if not self._has_custom_test_command:
            target_files = _extract_test_files(test_patch)
            if target_files:
                quoted = " ".join(f'"{f}"' for f in target_files)
                cmd = f"{cmd} {quoted}"
        return cmd

    @staticmethod
    def _build_verification_result(
        *,
        exit_code: int | None,
        output: str,
        timed_out: bool = False,
        timeout_s: int = 120,
    ) -> VerificationResult:
        """Construct a canonical ``VerificationResult`` from test execution outcome."""
        if timed_out:
            return VerificationResult(
                passed=False,
                patch_applied=True,
                test_patch_applied=True,
                exit_code=None,
                output=output,
                error=f"Verification tests timed out after {timeout_s}s.",
            )
        return VerificationResult(
            passed=(exit_code == 0),
            patch_applied=True,
            test_patch_applied=True,
            exit_code=exit_code,
            output=output,
            error=None if exit_code == 0 else f"pytest exited with {exit_code}",
        )

    def resolve_snapshot_path(self, repo_slug: str, instance_id: str | None = None) -> Path:
        """Locate the local snapshot (``.tgz`` archive or directory) for a task.

        Exists because snapshots may be stored as ``<instance_id>.tgz`` or ``org__repo`` directories.
        """
        if instance_id:
            for ext in (".tgz", ".tar.gz"):
                archive = self.snapshots_dir / f"{instance_id}{ext}"
                if archive.is_file():
                    return archive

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
            f"No snapshot found for repo '{repo_slug}' (instance_id={instance_id}) under '{self.snapshots_dir}'."
        )

    @contextmanager
    def open_task_workspace(self, task: EvalTask) -> Iterator[Path]:
        """Yield a clean, isolated repo directory checked out at ``task.base_commit``.

        Exists so agent edits never leak across tasks or mutate the source snapshot.
        """
        source = self.resolve_snapshot_path(task.repo, instance_id=task.instance_id)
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

    @contextmanager
    def open_docker_workspace(self, task: EvalTask) -> Iterator[str]:
        """Start a Docker sandbox, copy the dataset snapshot into ``/workspace``, and yield container ID.

        Guarantees the host dataset snapshot is never modified during task execution.
        """
        if self.docker_manager is None:
            raise RuntimeError("TaskWorkspaceManager was initialized with use_docker=False.")
        source = self.resolve_snapshot_path(task.repo, instance_id=task.instance_id)
        container_id = self.docker_manager.start_container(name_prefix="devagent_task")
        try:
            self.docker_manager.copy_snapshot_to_container(container_id, source, task.base_commit)
            self.docker_manager.setup_container_environment(
                container_id,
                task.repo,
                configure_pytest=False,
            )
            self._container_baseline_pkgs[container_id] = self.docker_manager.snapshot_installed_packages(
                container_id
            )
            yield container_id
        finally:
            self._container_baseline_pkgs.pop(container_id, None)
            self.docker_manager.stop_container(container_id)

    def capture_docker_new_packages(self, container_id: str) -> list[str]:
        """Return ``pkg==version`` list newly installed inside the agent container since setup."""
        if self.docker_manager is None:
            raise RuntimeError("TaskWorkspaceManager was initialized with use_docker=False.")
        baseline = self._container_baseline_pkgs.get(container_id)
        if baseline is None:
            return []
        current = self.docker_manager.snapshot_installed_packages(container_id)
        return self.docker_manager.diff_installed_packages(baseline, current)

    def capture_docker_git_diff(self, container_id: str) -> str:
        """Capture all modified and newly created files inside a Docker sandbox as a unified diff."""
        if self.docker_manager is None:
            raise RuntimeError("TaskWorkspaceManager was initialized with use_docker=False.")
        return self.docker_manager.capture_git_diff(container_id)

    def build_docker_environment_snapshot(
        self,
        container_id: str,
        workspace_name: str,
    ) -> EnvironmentSnapshot:
        """Inspect OS, Python version, and repo tree inside the Docker sandbox."""
        if self.docker_manager is None:
            raise RuntimeError("TaskWorkspaceManager was initialized with use_docker=False.")
        return self.docker_manager.build_environment_snapshot(container_id, workspace_name)

    def verify_patch(
        self,
        task: EvalTask,
        agent_patch: str,
        *,
        extra_packages: list[str] | None = None,
    ) -> VerificationResult:
        """Apply ``agent_patch`` + ``task.test_patch`` to a fresh copy and run pytest.

        Exists to verify fixes hermetically without trusting any test edits made by the agent.
        """
        if self.use_docker:
            return self._verify_patch_docker(task, agent_patch, extra_packages=extra_packages)

        source = self.resolve_snapshot_path(task.repo, instance_id=task.instance_id)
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

            cmd = self._build_scoped_test_command(task.test_patch)

            env = dict(os.environ)
            py_paths = [str(verify_dir)]
            if (verify_dir / "src").is_dir():
                py_paths.append(str(verify_dir / "src"))
            if env.get("PYTHONPATH"):
                py_paths.append(env["PYTHONPATH"])
            env.update(
                {
                    "CI": "true",
                    "GIT_TERMINAL_PROMPT": "0",
                    "PAGER": "cat",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": os.pathsep.join(py_paths),
                }
            )
            try:
                test_proc = subprocess.run(
                    cmd,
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
                return self._build_verification_result(
                    exit_code=None,
                    output=partial,
                    timed_out=True,
                    timeout_s=self.test_timeout_s,
                )

            combined_out = (test_proc.stdout + "\n" + test_proc.stderr).strip()
            return self._build_verification_result(
                exit_code=test_proc.returncode,
                output=combined_out,
            )
        finally:
            _safe_rmtree(temp_root)

    def _verify_patch_docker(
        self,
        task: EvalTask,
        agent_patch: str,
        *,
        extra_packages: list[str] | None = None,
    ) -> VerificationResult:
        """Verify ``agent_patch`` + ``task.test_patch`` inside a fresh Docker container."""
        assert self.docker_manager is not None
        source = self.resolve_snapshot_path(task.repo, instance_id=task.instance_id)
        container_id = self.docker_manager.start_container(name_prefix="devagent_verify")
        try:
            self.docker_manager.copy_snapshot_to_container(container_id, source, task.base_commit)

            if agent_patch.strip():
                ok, msg = self.docker_manager.apply_patch_in_container(container_id, agent_patch)
                if not ok:
                    return VerificationResult(
                        passed=False,
                        patch_applied=False,
                        test_patch_applied=False,
                        exit_code=None,
                        output=msg,
                        error=f"Agent patch failed to apply cleanly: {msg}",
                    )

            if task.test_patch.strip():
                ok, msg = self.docker_manager.apply_patch_in_container(container_id, task.test_patch)
                if not ok:
                    return VerificationResult(
                        passed=False,
                        patch_applied=True,
                        test_patch_applied=False,
                        exit_code=None,
                        output=msg,
                        error=f"Ground-truth test_patch failed to apply: {msg}",
                    )

            self.docker_manager.setup_container_environment(
                container_id,
                task.repo,
                configure_pytest=True,
            )
            if extra_packages:
                pkgs = list(extra_packages)
                ok_bulk, _ = self.docker_manager.install_packages_in_container(container_id, pkgs)
                if not ok_bulk and len(pkgs) > 1:
                    for pkg in pkgs:
                        self.docker_manager.install_packages_in_container(container_id, [pkg])

            cmd = self._build_scoped_test_command(task.test_patch)
            attempted_mods: set[str] = set()
            code, out, err = 0, "", ""
            # Keep retrying until pytest stops surfacing new resolvable missing modules (no fixed retry cap).
            while True:
                code, out, err = self.docker_manager.exec_in_container(
                    container_id,
                    cmd,
                    timeout_s=self.test_timeout_s,
                    env={"CI": "true", "GIT_TERMINAL_PROMPT": "0", "PAGER": "cat"},
                )
                combined_out = (out + "\n" + err).strip()
                # Auto-install missing test-only modules (e.g. inline_snapshot) or optional deps (ujson/orjson) and retry pytest.
                if code not in (1, 2):
                    break
                missing = [m for m in _extract_missing_modules(combined_out) if m not in attempted_mods]
                if not missing:
                    break
                attempted_mods.update(missing)
                ok_inst = False
                for mod in missing:
                    inst_ok, _ = self.docker_manager.install_packages_in_container(
                        container_id,
                        [mod.replace("_", "-")],
                        timeout_s=120,
                    )
                    if inst_ok:
                        ok_inst = True
                if not ok_inst:
                    break

            combined_out = (out + "\n" + err).strip()
            return self._build_verification_result(
                exit_code=None if code == 124 else code,
                output=combined_out,
                timed_out=(code == 124),
                timeout_s=self.test_timeout_s,
            )
        finally:
            self.docker_manager.stop_container(container_id)

    def _prepare_clean_copy(self, source: Path, dest: Path, base_commit: str) -> None:
        """Copy or extract snapshot to ``dest`` and reset git state to ``base_commit`` or ``HEAD``."""
        if source.is_file() and source.name.endswith((".tgz", ".tar.gz")):
            dest.mkdir(parents=True, exist_ok=True)
            with tarfile.open(source, "r:gz") as tf:
                tf.extractall(dest, filter="data")
        else:
            shutil.copytree(source, dest, symlinks=True)
        if not (dest / ".git").exists():
            return
        # Ignore POSIX executable-bit diffs when tarball snapshots are extracted on Windows.
        _run_git(dest, ["config", "core.filemode", "false"], check=False)
        # Keep pytest/build cache artifacts out of git diff in non-Docker runs.
        exc_file = dest / ".git" / "info" / "exclude"
        try:
            exc_file.parent.mkdir(parents=True, exist_ok=True)
            existing = exc_file.read_text(encoding="utf-8", errors="replace").splitlines() if exc_file.exists() else []
            missing = [r for r in _LOCAL_GIT_EXCLUDE_RULES if r not in existing]
            if missing:
                with exc_file.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + "\n".join(missing) + "\n")
        except OSError:
            pass
        target_ref = "HEAD"
        if base_commit and base_commit != "HEAD":
            probe = _run_git(dest, ["rev-parse", "--verify", "--quiet", f"{base_commit}^{{commit}}"], check=False)
            # Fall back to snapshot HEAD/export_ref when shallow archives omit the upstream base SHA.
            if probe.returncode == 0:
                target_ref = base_commit
        _run_git(dest, ["reset", "--hard", target_ref], check=True, timeout_s=300.0)
        _run_git(dest, ["clean", "-fd"], check=True, timeout_s=300.0)
