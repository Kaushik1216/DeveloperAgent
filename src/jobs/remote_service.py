"""Remote server job launcher, discovery, Docker setup, and fault-tolerant trace sync."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.llm.env import load_dotenv
from src.observability.sink import LiveEventBus

from .catalog import TaskCatalogService
from .models import (
    JobManifest,
    JobStatus,
    JobTaskInput,
    TaskRunRecord,
    TaskRunStatus,
)
from .storage import JobDiskStore, sanitize_segment

logger = logging.getLogger(__name__)

_SAFE_GIT_REF_RE = re.compile(r"^[a-zA-Z0-9._/~^-]+$")
_SAFE_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
DEFAULT_REPO_URL = "https://github.com/Kaushik1216/DeveloperAgent.git"

SSHCommandRunner = Callable[[list[str], float, bytes | None], subprocess.CompletedProcess[bytes]]


@dataclass(frozen=True)
class RemoteServerConfig:
    """SSH and repository configuration for executing jobs on the remote server."""

    host: str = ""
    user: str = ""
    project_dir: str = ""
    python_bin: str = ""
    repo_url: str = DEFAULT_REPO_URL
    vllm_host: str = "127.0.0.1"
    vllm_port: int = 8002
    connect_timeout_s: int = 10

    @classmethod
    def from_env(cls, dotenv_path: str | Path | None = None) -> RemoteServerConfig:
        """Load remote server configuration from ``.env`` / process environment."""
        load_dotenv(dotenv_path)
        host = os.getenv("REMOTE_SSH_HOST", "").strip()
        user = os.getenv("REMOTE_SSH_USER", "").strip()
        project_dir = os.getenv("REMOTE_PROJECT_DIR", "").strip().rstrip("/")
        explicit_py = os.getenv("REMOTE_PYTHON_BIN", "").strip()
        python_bin = explicit_py or (f"{project_dir}/.venv/bin/python" if project_dir else "python3")
        repo_url = os.getenv("REMOTE_GIT_REPO_URL", DEFAULT_REPO_URL).strip() or DEFAULT_REPO_URL
        vllm_host = os.getenv("VLLM_HOST", "127.0.0.1").strip() or "127.0.0.1"
        try:
            vllm_port = int(os.getenv("VLLM_PORT", "8002"))
        except ValueError:
            vllm_port = 8002
        return cls(
            host=host,
            user=user,
            project_dir=project_dir,
            python_bin=python_bin,
            repo_url=repo_url,
            vllm_host=vllm_host,
            vllm_port=vllm_port,
        )

    @property
    def target(self) -> str:
        """Return ``user@host`` target string."""
        return f"{self.user}@{self.host}" if self.user and self.host else ""

    def validate(self) -> str | None:
        """Return a clear error message if required remote SSH config is missing."""
        if not self.host or not self.user:
            return "REMOTE_SSH_HOST and REMOTE_SSH_USER must be configured in .env."
        if not self.project_dir:
            return "REMOTE_PROJECT_DIR must be configured in .env."
        return None


@dataclass
class RemoteSyncResult:
    """Outcome of fetching remote job trace files into the local ``jobs/`` directory."""

    ok: bool
    job_id: str
    message: str = ""
    error: str | None = None
    synced_files: int = 0
    synced_steps: int = 0
    last_synced_at: str | None = None
    job: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "job_id": self.job_id,
            "message": self.message,
            "error": self.error,
            "synced_files": self.synced_files,
            "synced_steps": self.synced_steps,
            "last_synced_at": self.last_synced_at,
            "job": self.job,
        }


@dataclass
class RemoteJobSummary:
    """Summary of one job discovered on the remote server paired with local sync state."""

    job_id: str
    name: str
    status: str
    created_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    agent_commit: str = ""
    agent_branch: str = ""
    requested_git_ref: str = ""
    model_name: str = ""
    tasks_count: int = 0
    remote_steps_count: int = 0
    remote_job_dir: str = ""
    exists_locally: bool = False
    local_status: str = ""
    local_steps_count: int = 0
    sync_status: str = ""
    sync_error: str | None = None
    last_synced_at: str | None = None
    auto_sync_traces: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "name": self.name,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "agent_commit": self.agent_commit,
            "agent_branch": self.agent_branch,
            "requested_git_ref": self.requested_git_ref,
            "model_name": self.model_name,
            "tasks_count": self.tasks_count,
            "remote_steps_count": self.remote_steps_count,
            "remote_job_dir": self.remote_job_dir,
            "exists_locally": self.exists_locally,
            "local_status": self.local_status,
            "local_steps_count": self.local_steps_count,
            "sync_status": self.sync_status,
            "sync_error": self.sync_error,
            "last_synced_at": self.last_synced_at,
            "auto_sync_traces": self.auto_sync_traces,
        }


def _default_ssh_runner(
    cmd: list[str],
    timeout_s: float,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Execute SSH command returning raw stdout/stderr bytes (safe for tar streams)."""
    return subprocess.run(
        cmd,
        input=input_bytes,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )


def _validate_git_ref(git_ref: str) -> str:
    """Validate and normalize a git branch or commit SHA for safe remote shell use."""
    ref = (git_ref or "main").strip() or "main"
    if not _SAFE_GIT_REF_RE.fullmatch(ref) or ref.startswith("-"):
        raise ValueError(
            f"Invalid git ref/commit '{git_ref}'. Only letters, digits, '.', '_', '/', '~', '^', '-' are allowed."
        )
    return ref


def _validate_job_id(job_id: str) -> str:
    """Reject empty or path-traversal job IDs."""
    jid = (job_id or "").strip()
    if not jid or not _SAFE_JOB_ID_RE.fullmatch(jid) or jid in {".", ".."}:
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return jid


def _safe_extract_tar(archive_bytes: bytes, dest_dir: Path) -> list[Path]:
    """Safely extract a gzip tar archive into ``dest_dir``, preventing path traversal."""
    extracted: list[Path] = []
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            # Reject symlinks, hardlinks, device nodes, or escaping paths.
            if member.issym() or member.islnk() or member.isdev():
                continue
            member_path = (dest_resolved / member.name).resolve()
            try:
                member_path.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Refusing unsafe tar member path: {member.name!r}") from exc
            if member.isdir():
                member_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                member_path.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src:
                    member_path.write_bytes(src.read())
                extracted.append(member_path)
    return extracted


def _count_steps_in_dir(jdir: Path) -> int:
    """Count persisted ``step_*.json`` files across all task subfolders of ``jdir``."""
    if not jdir.is_dir():
        return 0
    return sum(1 for _ in jdir.glob("*/step_*.json"))


class RemoteJobService:
    """Orchestrates remote agent jobs, git syncing, Docker bootstrap, and trace fetching."""

    def __init__(
        self,
        *,
        store: JobDiskStore,
        catalog: TaskCatalogService,
        event_bus: LiveEventBus,
        config_provider: Callable[[], RemoteServerConfig] | None = None,
        ssh_runner: SSHCommandRunner | None = None,
        auto_sync_interval_s: float = 5.0,
        start_poller: bool = True,
    ) -> None:
        self.store = store
        self.catalog = catalog
        self.event_bus = event_bus
        self._config_provider = config_provider or RemoteServerConfig.from_env
        self._ssh_runner = ssh_runner or _default_ssh_runner
        self._auto_sync_interval_s = max(1.0, float(auto_sync_interval_s))
        self._sync_locks_guard = threading.Lock()
        self._sync_locks: dict[str, threading.Lock] = {}
        self._backoff_until: dict[str, float] = {}
        self._backoff_failures: dict[str, int] = {}
        self._stop_event = threading.Event()
        self._poller_thread: threading.Thread | None = None
        if start_poller:
            self._poller_thread = threading.Thread(
                target=self._auto_sync_loop,
                name="devagent-remote-sync",
                daemon=True,
            )
            self._poller_thread.start()

    def shutdown(self) -> None:
        """Stop the background auto-sync poller cleanly."""
        self._stop_event.set()
        if self._poller_thread is not None:
            self._poller_thread.join(timeout=2.0)

    def _get_sync_lock(self, job_id: str) -> threading.Lock:
        with self._sync_locks_guard:
            lock = self._sync_locks.get(job_id)
            if lock is None:
                lock = threading.Lock()
                self._sync_locks[job_id] = lock
            return lock

    def _build_ssh_cmd(self, cfg: RemoteServerConfig, remote_cmd: str) -> list[str]:
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={max(1, int(cfg.connect_timeout_s))}",
            cfg.target,
            remote_cmd,
        ]

    def _run_ssh(
        self,
        cfg: RemoteServerConfig,
        remote_cmd: str,
        *,
        timeout_s: float = 30.0,
        input_bytes: bytes | None = None,
    ) -> subprocess.CompletedProcess[bytes]:
        return self._ssh_runner(self._build_ssh_cmd(cfg, remote_cmd), timeout_s, input_bytes)

    def _decode(self, data: bytes | str) -> str:
        if isinstance(data, bytes):
            return data.decode("utf-8", errors="replace")
        return data

    def _auto_sync_loop(self) -> None:
        """Periodically sync traces for active remote jobs with ``auto_sync_traces=True``."""
        while not self._stop_event.wait(self._auto_sync_interval_s):
            try:
                jobs = self.store.list_jobs()
            except Exception:
                continue
            now_m = time.monotonic()
            for job in jobs:
                if self._stop_event.is_set():
                    return
                if job.execution_target != "remote" or not job.auto_sync_traces:
                    continue
                if job.status not in {JobStatus.QUEUED, JobStatus.RUNNING}:
                    continue
                if now_m < self._backoff_until.get(job.job_id, 0.0):
                    continue
                res = self.sync_job_traces(job.job_id)
                if res.ok:
                    self._backoff_failures.pop(job.job_id, None)
                    self._backoff_until.pop(job.job_id, None)
                else:
                    fails = self._backoff_failures.get(job.job_id, 0) + 1
                    self._backoff_failures[job.job_id] = fails
                    delay = min(60.0, self._auto_sync_interval_s * (2 ** min(fails, 4)))
                    self._backoff_until[job.job_id] = time.monotonic() + delay

    def setup_remote_docker(self, *, rebuild: bool = False) -> dict[str, Any]:
        """Verify Docker and build ``devagent-sandbox:latest`` on the remote server."""
        cfg = self._config_provider()
        err = cfg.validate()
        if err:
            return {"ok": False, "message": err, "stdout": "", "stderr": err}
        flag = " --rebuild" if rebuild else ""
        cmd = f"cd {shlex.quote(cfg.project_dir)} && bash scripts/setup_remote_docker.sh{flag}"
        try:
            proc = self._run_ssh(cfg, cmd, timeout_s=600.0)
        except Exception as exc:
            msg = f"Remote Docker setup SSH error: {exc}"
            return {"ok": False, "message": msg, "stdout": "", "stderr": str(exc)}
        out = self._decode(proc.stdout).strip()
        stderr = self._decode(proc.stderr).strip()
        ok = proc.returncode == 0
        return {
            "ok": ok,
            "message": out.splitlines()[-1] if ok and out else (stderr or out or f"Exited with {proc.returncode}"),
            "stdout": out,
            "stderr": stderr,
        }

    def setup_remote_venv(self, *, rebuild: bool = False) -> dict[str, Any]:
        """Create/verify the single shared non-Docker sandbox Python venv on the remote server."""
        cfg = self._config_provider()
        err = cfg.validate()
        if err:
            return {"ok": False, "message": err, "stdout": "", "stderr": err}
        flag = " --rebuild" if rebuild else ""
        cmd = f"cd {shlex.quote(cfg.project_dir)} && bash scripts/setup_remote_venv.sh{flag}"
        try:
            proc = self._run_ssh(cfg, cmd, timeout_s=600.0)
        except Exception as exc:
            msg = f"Remote shared env setup SSH error: {exc}"
            return {"ok": False, "message": msg, "stdout": "", "stderr": str(exc)}
        out = self._decode(proc.stdout).strip()
        stderr = self._decode(proc.stderr).strip()
        ok = proc.returncode == 0
        return {
            "ok": ok,
            "message": out.splitlines()[-1] if ok and out else (stderr or out or f"Exited with {proc.returncode}"),
            "stdout": out,
            "stderr": stderr,
        }

    def launch_remote_job(
        self,
        *,
        name: str,
        task_inputs: list[JobTaskInput],
        max_steps: int = 25,
        mode: str = "native",
        max_tool_calls_per_step: int = 8,
        parallel_read_tools: bool = True,
        max_context_tokens: int | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
        shell_timeout_s: int = 30,
        max_verification_nudges: int = 3,
        verification_gate_min_remaining_steps: int = 1,
        extra_system_instructions: str = "",
        verify_tests: bool = True,
        execution_backend: str = "venv",
        agent_framework: str = "zero_framework",
        git_ref: str = "main",
        model_name: str = "",
        auto_sync_traces: bool = True,
    ) -> JobManifest:
        """Create local job placeholder and kick off remote git sync + Docker + runner launch."""
        if not task_inputs:
            raise ValueError("At least one task must be provided to create a job.")
        clean_ref = _validate_git_ref(git_ref)
        cfg = self._config_provider()
        cfg_err = cfg.validate()
        if cfg_err:
            raise ValueError(cfg_err)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        job_id = f"job-{stamp}-{uuid.uuid4().hex[:6]}"
        task_records: list[TaskRunRecord] = []
        used_folders: set[str] = set()
        for idx, item in enumerate(task_inputs, start=1):
            cat = self.catalog.get_task(item.task_key) if item.task_key else None
            instance_id = item.instance_id or (cat.instance_id if cat else item.task_key)
            repo = item.repo or (cat.repo if cat else "custom")
            prompt_text = item.problem_statement or (cat.problem_statement if cat else "")
            base_folder = sanitize_segment(
                f"{item.task_key}__{instance_id}"
                if item.task_key and instance_id and item.task_key != instance_id
                else (item.task_key or instance_id or f"task_{idx}")
            )
            folder = base_folder
            if folder in used_folders:
                folder = f"{base_folder}_{idx}"
            used_folders.add(folder)
            task_records.append(
                TaskRunRecord(
                    task_folder=folder,
                    task_key=item.task_key or folder,
                    instance_id=instance_id or folder,
                    repo=repo,
                    problem_statement=prompt_text,
                    workspace_path=item.workspace_path,
                )
            )

        resolved_model = model_name.strip() or os.getenv("LLM_MODEL", "").strip()
        remote_job_dir = f"{cfg.project_dir}/jobs/{job_id}"
        manifest = JobManifest(
            job_id=job_id,
            name=name.strip() or job_id,
            status=JobStatus.QUEUED,
            max_steps=max_steps,
            mode=mode,
            max_tool_calls_per_step=max(1, min(int(max_tool_calls_per_step), 16)),
            parallel_read_tools=bool(parallel_read_tools),
            max_context_tokens=max_context_tokens,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            enable_thinking=enable_thinking,
            shell_timeout_s=shell_timeout_s,
            max_verification_nudges=max(0, min(int(max_verification_nudges), 20)),
            verification_gate_min_remaining_steps=max(
                0, min(int(verification_gate_min_remaining_steps), 20)
            ),
            extra_system_instructions=extra_system_instructions,
            use_tunnel=False,
            verify_tests=verify_tests,
            execution_target="remote",
            execution_backend="docker" if execution_backend == "docker" else "venv",
            agent_framework="langchain" if agent_framework == "langchain" else "zero_framework",
            requested_git_ref=clean_ref,
            model_name=resolved_model,
            remote_host=cfg.target,
            remote_project_dir=cfg.project_dir,
            remote_job_dir=remote_job_dir,
            sync_status="syncing",
            sync_error=None,
            auto_sync_traces=bool(auto_sync_traces),
            tasks=task_records,
        )
        self.store.create_job_layout(manifest)
        self.event_bus.publish(job_id, "job_status", manifest.to_dict())

        thread = threading.Thread(
            target=self._bootstrap_and_launch,
            args=(job_id, cfg, clean_ref, resolved_model),
            name=f"devagent-remote-launch-{job_id}",
            daemon=True,
        )
        thread.start()
        return manifest

    def _bootstrap_and_launch(
        self,
        job_id: str,
        cfg: RemoteServerConfig,
        git_ref: str,
        model_name: str,
    ) -> None:
        """Sync remote git repo, ensure Docker image, upload manifest, and start detached runner."""
        manifest = self.store.load_job(job_id)
        if manifest is None:
            return
        try:
            # 1. Sync remote git repo to latest origin/main (default) or requested commit/branch.
            proj_q = shlex.quote(cfg.project_dir)
            ref_q = shlex.quote(git_ref)
            repo_q = shlex.quote(cfg.repo_url)
            if git_ref == "main":
                checkout_block = (
                    "git fetch origin main\n"
                    "git checkout -B main origin/main\n"
                )
            else:
                checkout_block = (
                    "git fetch --all --tags\n"
                    f"if git rev-parse --verify --quiet {ref_q}^{{commit}} >/dev/null 2>&1; then\n"
                    f"  git checkout --detach {ref_q}\n"
                    f"elif git rev-parse --verify --quiet origin/{ref_q}^{{commit}} >/dev/null 2>&1; then\n"
                    f"  git checkout --detach origin/{ref_q}\n"
                    "else\n"
                    f"  echo \"ERROR: git ref '{git_ref}' not found in remote repository\" >&2\n"
                    "  exit 1\n"
                    "fi\n"
                )

            sync_cmd = (
                "set -euo pipefail\n"
                f"cd {proj_q}\n"
                "if [ ! -d .git ]; then\n"
                "  git init -b main\n"
                f"  git remote add origin {repo_q}\n"
                "fi\n"
                f"{checkout_block}"
                "echo __COMMIT__=$(git rev-parse HEAD)\n"
                "echo __BRANCH__=$(git rev-parse --abbrev-ref HEAD)\n"
                "DIRTY=false; if [ -n \"$(git status --porcelain)\" ]; then DIRTY=true; fi\n"
                "echo __DIRTY__=$DIRTY\n"
            )
            sync_proc = self._run_ssh(cfg, sync_cmd, timeout_s=120.0)
            sync_out = self._decode(sync_proc.stdout)
            sync_err = self._decode(sync_proc.stderr)
            if sync_proc.returncode != 0:
                raise RuntimeError(f"Remote git sync failed: {(sync_err or sync_out).strip()[:500]}")

            commit = ""
            branch = ""
            dirty: bool | None = None
            for line in sync_out.splitlines():
                if line.startswith("__COMMIT__="):
                    commit = line.split("=", 1)[1].strip()
                elif line.startswith("__BRANCH__="):
                    branch = line.split("=", 1)[1].strip()
                elif line.startswith("__DIRTY__="):
                    dirty = line.split("=", 1)[1].strip().lower() == "true"

            manifest.agent_commit = commit
            manifest.agent_branch = branch
            manifest.agent_dirty = dirty
            self.store.save_job(manifest)

            # 2. Prepare remote job folder and upload initial job.json + task.json files.
            manifest_payload = manifest.to_dict()
            manifest_payload["status"] = JobStatus.QUEUED.value
            manifest_payload["sync_status"] = ""
            manifest_payload["sync_error"] = None
            remote_job_dir = f"{cfg.project_dir}/jobs/{job_id}"
            upload_script = (
                "set -euo pipefail\n"
                f"mkdir -p {shlex.quote(remote_job_dir)}\n"
                f"cat > {shlex.quote(remote_job_dir + '/job.json')}\n"
            )
            up_proc = self._run_ssh(
                cfg,
                upload_script,
                timeout_s=30.0,
                input_bytes=(json.dumps(manifest_payload, indent=2) + "\n").encode("utf-8"),
            )
            if up_proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to upload job manifest: {self._decode(up_proc.stderr or up_proc.stdout).strip()[:400]}"
                )

            # 3. Ensure requested remote backend is ready (shared Python venv or Docker image).
            if manifest.execution_backend == "venv":
                setup_cmd = f"cd {proj_q} && bash scripts/setup_remote_venv.sh"
                setup_label = "Remote shared Python env setup"
            else:
                setup_cmd = f"cd {proj_q} && bash scripts/setup_remote_docker.sh"
                setup_label = "Remote Docker setup"
            env_proc = self._run_ssh(cfg, setup_cmd, timeout_s=600.0)
            if env_proc.returncode != 0:
                raise RuntimeError(
                    f"{setup_label} failed: {self._decode(env_proc.stderr or env_proc.stdout).strip()[:500]}"
                )

            # 4. Launch detached remote_runner process on the remote server.
            py_q = shlex.quote(cfg.python_bin)
            jid_q = shlex.quote(job_id)
            jobs_root_q = shlex.quote(f"{cfg.project_dir}/jobs")
            base_url = f"http://{cfg.vllm_host}:{cfg.vllm_port}/v1"
            model_arg = f" --model {shlex.quote(model_name)}" if model_name else ""
            backend_arg = f" --backend {shlex.quote(manifest.execution_backend)}"
            sandbox_py_arg = (
                f" --sandbox-python {shlex.quote(cfg.project_dir + '/.venv_sandbox/bin/python')}"
                if manifest.execution_backend == "venv"
                else ""
            )
            launch_cmd = (
                "set -euo pipefail\n"
                f"cd {proj_q}\n"
                f"nohup {py_q} -m src.jobs.remote_runner --job-id {jid_q} --jobs-root {jobs_root_q}"
                f" --base-url {shlex.quote(base_url)}{model_arg}{backend_arg}{sandbox_py_arg}"
                f" > {shlex.quote(remote_job_dir + '/runner.log')} 2>&1 < /dev/null &\n"
                "RPID=$!\n"
                f"echo \"$RPID\" > {shlex.quote(remote_job_dir + '/remote.pid')}\n"
                "echo \"__PID__=$RPID\"\n"
            )
            lp_proc = self._run_ssh(cfg, launch_cmd, timeout_s=30.0)
            lp_out = self._decode(lp_proc.stdout)
            lp_err = self._decode(lp_proc.stderr)
            if lp_proc.returncode != 0:
                raise RuntimeError(f"Failed to start remote runner: {(lp_err or lp_out).strip()[:500]}")

            rpid: int | None = None
            for line in lp_out.splitlines():
                if line.startswith("__PID__="):
                    try:
                        rpid = int(line.split("=", 1)[1].strip())
                    except ValueError:
                        rpid = None

            fresh = self.store.load_job(job_id) or manifest
            fresh.status = JobStatus.RUNNING
            fresh.started_at = fresh.started_at or datetime.now(timezone.utc).isoformat()
            fresh.remote_pid = rpid
            fresh.agent_commit = commit
            fresh.agent_branch = branch
            fresh.agent_dirty = dirty
            fresh.sync_status = "synced"
            fresh.sync_error = None
            fresh.last_synced_at = datetime.now(timezone.utc).isoformat()
            self.store.save_job(fresh)
            self.event_bus.publish(job_id, "job_status", fresh.to_dict())
        except Exception as exc:
            logger.exception("Remote job launch failed for '%s'", job_id)
            now = datetime.now(timezone.utc).isoformat()
            fresh = self.store.load_job(job_id) or manifest
            fresh.status = JobStatus.FAILED
            fresh.finished_at = now
            fresh.sync_status = "error"
            fresh.sync_error = str(exc)
            for t in fresh.tasks:
                if t.status in {TaskRunStatus.PENDING, TaskRunStatus.RUNNING}:
                    t.status = TaskRunStatus.FAILED
                    t.agent_status = "ERROR"
                    t.failure_reason = str(exc)
                    t.finished_at = now
                    self.store.save_task(job_id, t)
            self.store.save_job(fresh)
            self.event_bus.publish(job_id, "job_status", fresh.to_dict())

    def list_remote_jobs(self) -> dict[str, Any]:
        """Discover all jobs persisted under ``<REMOTE_PROJECT_DIR>/jobs/`` over SSH."""
        cfg = self._config_provider()
        err = cfg.validate()
        if err:
            return {"ok": False, "error": err, "remote_host": cfg.target, "items": []}

        py_script = (
            "import json, pathlib\n"
            f"root = pathlib.Path({cfg.project_dir + '/jobs'!r})\n"
            "items = []\n"
            "if root.is_dir():\n"
            "    for entry in sorted(root.iterdir()):\n"
            "        jf = entry / 'job.json'\n"
            "        if not jf.is_file():\n"
            "            continue\n"
            "        try:\n"
            "            data = json.loads(jf.read_text(encoding='utf-8'))\n"
            "            steps = sum(1 for _ in entry.glob('*/step_*.json'))\n"
            "            items.append({\n"
            "                'job_id': data.get('job_id', entry.name),\n"
            "                'name': data.get('name', entry.name),\n"
            "                'status': data.get('status', 'UNKNOWN'),\n"
            "                'created_at': data.get('created_at', ''),\n"
            "                'started_at': data.get('started_at'),\n"
            "                'finished_at': data.get('finished_at'),\n"
            "                'agent_commit': data.get('agent_commit', ''),\n"
            "                'agent_branch': data.get('agent_branch', ''),\n"
            "                'requested_git_ref': data.get('requested_git_ref', ''),\n"
            "                'model_name': data.get('model_name', ''),\n"
            "                'tasks_count': len(data.get('tasks') or []),\n"
            "                'remote_steps_count': steps,\n"
            "                'remote_job_dir': str(entry),\n"
            "            })\n"
            "        except Exception:\n"
            "            continue\n"
            "items.sort(key=lambda x: x.get('created_at', ''), reverse=True)\n"
            "print(json.dumps(items))\n"
        )
        cmd = f"{shlex.quote(cfg.python_bin)} -"
        try:
            proc = self._run_ssh(cfg, cmd, timeout_s=20.0, input_bytes=py_script.encode("utf-8"))
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Failed to reach remote server ({cfg.target}): {exc}",
                "remote_host": cfg.target,
                "items": [],
            }

        if proc.returncode != 0:
            detail = self._decode(proc.stderr or proc.stdout).strip() or f"SSH exited with {proc.returncode}"
            return {
                "ok": False,
                "error": f"Remote job scan failed: {detail[:400]}",
                "remote_host": cfg.target,
                "items": [],
            }

        try:
            raw_items = json.loads(self._decode(proc.stdout).strip() or "[]")
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "error": f"Malformed remote job list JSON: {exc}",
                "remote_host": cfg.target,
                "items": [],
            }

        summaries: list[dict[str, Any]] = []
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            jid = str(raw.get("job_id", ""))
            local = None
            try:
                local = self.store.load_job(jid) if jid else None
            except ValueError:
                local = None
            local_steps = _count_steps_in_dir(self.store.job_dir(jid)) if local is not None else 0
            summaries.append(
                RemoteJobSummary(
                    job_id=jid,
                    name=str(raw.get("name", jid)),
                    status=str(raw.get("status", "UNKNOWN")),
                    created_at=str(raw.get("created_at", "")),
                    started_at=raw.get("started_at"),
                    finished_at=raw.get("finished_at"),
                    agent_commit=str(raw.get("agent_commit", "")),
                    agent_branch=str(raw.get("agent_branch", "")),
                    requested_git_ref=str(raw.get("requested_git_ref", "")),
                    model_name=str(raw.get("model_name", "")),
                    tasks_count=int(raw.get("tasks_count", 0)),
                    remote_steps_count=int(raw.get("remote_steps_count", 0)),
                    remote_job_dir=str(raw.get("remote_job_dir", "")),
                    exists_locally=local is not None,
                    local_status=local.status.value if local is not None else "",
                    local_steps_count=local_steps,
                    sync_status=local.sync_status if local is not None else "",
                    sync_error=local.sync_error if local is not None else None,
                    last_synced_at=local.last_synced_at if local is not None else None,
                    auto_sync_traces=local.auto_sync_traces if local is not None else False,
                ).to_dict()
            )
        return {"ok": True, "error": None, "remote_host": cfg.target, "items": summaries}

    def sync_job_traces(self, job_id: str) -> RemoteSyncResult:
        """Fetch all trace files for ``job_id`` from the remote server without clobbering local cache on error."""
        jid = _validate_job_id(job_id)
        cfg = self._config_provider()
        cfg_err = cfg.validate()
        lock = self._get_sync_lock(jid)
        with lock:
            existing_local = self.store.load_job(jid)
            existing_steps = _count_steps_in_dir(self.store.job_dir(jid)) if existing_local else 0
            if cfg_err:
                return self._record_sync_failure(jid, existing_local, existing_steps, cfg_err)

            remote_jobs_root = f"{cfg.project_dir}/jobs"
            remote_job_dir = f"{remote_jobs_root}/{jid}"
            tar_cmd = (
                f"if [ ! -d {shlex.quote(remote_job_dir)} ]; then "
                f"echo 'Remote job directory not found: {remote_job_dir}' >&2; exit 44; fi; "
                f"tar -C {shlex.quote(remote_jobs_root)} -czf - "
                "--exclude='*.tmp' --exclude='.cancel' "
                f"{shlex.quote(jid)}"
            )
            try:
                proc = self._run_ssh(cfg, tar_cmd, timeout_s=90.0)
            except Exception as exc:
                return self._record_sync_failure(
                    jid,
                    existing_local,
                    existing_steps,
                    f"Remote trace sync failed (SSH error): {exc}",
                )

            if proc.returncode != 0:
                detail = self._decode(proc.stderr or proc.stdout).strip() or f"SSH exited with {proc.returncode}"
                return self._record_sync_failure(
                    jid,
                    existing_local,
                    existing_steps,
                    f"Remote trace sync failed: {detail[:400]}",
                )

            if not proc.stdout:
                return self._record_sync_failure(
                    jid,
                    existing_local,
                    existing_steps,
                    "Remote trace sync returned an empty archive.",
                )

            # Extract into an isolated staging dir first so partial/corrupt transfers never damage local traces.
            temp_root = Path(tempfile.mkdtemp(prefix=f"devagent_sync_{jid}_"))
            try:
                _safe_extract_tar(proc.stdout, temp_root)
                staged_jdir = temp_root / jid
                if not staged_jdir.is_dir():
                    raise ValueError(f"Synced archive did not contain expected folder '{jid}/'.")

                staged_job_file = staged_jdir / "job.json"
                if not staged_job_file.is_file():
                    raise ValueError("Synced archive is missing job.json.")
                remote_data = json.loads(staged_job_file.read_text(encoding="utf-8"))
                remote_manifest = JobManifest.from_dict(remote_data)

                target_jdir = self.store.job_dir(jid)
                target_jdir.mkdir(parents=True, exist_ok=True)

                synced_files = 0
                prev_steps_set = {
                    str(p.relative_to(target_jdir)) for p in target_jdir.glob("*/step_*.json")
                }
                new_step_files: list[Path] = []

                for src in staged_jdir.rglob("*"):
                    if not src.is_file():
                        continue
                    rel = src.relative_to(staged_jdir)
                    if rel.as_posix() == "job.json":
                        continue
                    dst = target_jdir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
                    synced_files += 1
                    if rel.name.startswith("step_") and rel.name.endswith(".json") and str(rel) not in prev_steps_set:
                        new_step_files.append(dst)

                now_iso = datetime.now(timezone.utc).isoformat()
                remote_manifest.execution_target = "remote"
                remote_manifest.remote_host = cfg.target
                remote_manifest.remote_project_dir = cfg.project_dir
                remote_manifest.remote_job_dir = remote_job_dir
                remote_manifest.sync_status = "synced"
                remote_manifest.sync_error = None
                remote_manifest.last_synced_at = now_iso
                if existing_local is not None:
                    remote_manifest.auto_sync_traces = existing_local.auto_sync_traces
                    if not remote_manifest.requested_git_ref:
                        remote_manifest.requested_git_ref = existing_local.requested_git_ref
                    if not remote_manifest.agent_commit:
                        remote_manifest.agent_commit = existing_local.agent_commit
                    if not remote_manifest.agent_branch:
                        remote_manifest.agent_branch = existing_local.agent_branch
                    if remote_manifest.agent_dirty is None:
                        remote_manifest.agent_dirty = existing_local.agent_dirty
                    if not remote_manifest.model_name:
                        remote_manifest.model_name = existing_local.model_name

                # Overlay per-task task.json files onto job.json so mid-run RUNNING/FAILED/steps updates show live.
                merged_tasks: list[TaskRunRecord] = []
                for trec in remote_manifest.tasks:
                    tf = target_jdir / trec.task_folder / "task.json"
                    if tf.is_file():
                        try:
                            merged_tasks.append(TaskRunRecord.from_dict(json.loads(tf.read_text(encoding="utf-8"))))
                            continue
                        except (OSError, ValueError, KeyError):
                            pass
                    merged_tasks.append(trec)
                remote_manifest.tasks = merged_tasks

                self.store.save_job(remote_manifest)
                synced_files += 1
                total_steps = _count_steps_in_dir(target_jdir)

                # Emit newly fetched steps so live Step Observability viewers update immediately.
                for step_path in sorted(new_step_files):
                    try:
                        step_payload = json.loads(step_path.read_text(encoding="utf-8"))
                        self.event_bus.publish(jid, "step", step_payload)
                    except (OSError, json.JSONDecodeError):
                        continue
                self.event_bus.publish(jid, "job_status", remote_manifest.to_dict())

                return RemoteSyncResult(
                    ok=True,
                    job_id=jid,
                    message=f"Synced {synced_files} file(s), {total_steps} step(s) from {cfg.target}.",
                    error=None,
                    synced_files=synced_files,
                    synced_steps=total_steps,
                    last_synced_at=now_iso,
                    job=remote_manifest.to_dict(),
                )
            except Exception as exc:
                return self._record_sync_failure(
                    jid,
                    existing_local,
                    existing_steps,
                    f"Remote trace extraction failed: {exc}",
                )
            finally:
                shutil.rmtree(temp_root, ignore_errors=True)

    def _record_sync_failure(
        self,
        job_id: str,
        existing_local: JobManifest | None,
        existing_steps: int,
        error_msg: str,
    ) -> RemoteSyncResult:
        """Persist sync error state without deleting or corrupting existing local traces."""
        logger.warning("Remote trace sync error for '%s': %s", job_id, error_msg)
        last_synced = existing_local.last_synced_at if existing_local else None
        if existing_local is not None:
            existing_local.sync_status = "stale" if existing_steps > 0 else "error"
            existing_local.sync_error = error_msg
            try:
                self.store.save_job(existing_local)
                self.event_bus.publish(job_id, "job_status", existing_local.to_dict())
            except OSError:
                pass
        return RemoteSyncResult(
            ok=False,
            job_id=job_id,
            message=error_msg,
            error=error_msg,
            synced_files=0,
            synced_steps=existing_steps,
            last_synced_at=last_synced,
            job=existing_local.to_dict() if existing_local is not None else None,
        )

    def sync_all_remote_jobs(self) -> dict[str, Any]:
        """Discover and fetch traces for every job on the remote server with per-job error isolation."""
        listing = self.list_remote_jobs()
        if not listing.get("ok"):
            return {
                "ok": False,
                "error": listing.get("error"),
                "synced": 0,
                "failed": 0,
                "results": [],
            }
        results: list[dict[str, Any]] = []
        synced = 0
        failed = 0
        for item in listing.get("items", []):
            jid = str(item.get("job_id", ""))
            if not jid:
                continue
            res = self.sync_job_traces(jid)
            results.append(res.to_dict())
            if res.ok:
                synced += 1
            else:
                failed += 1
        return {
            "ok": failed == 0,
            "error": None if failed == 0 else f"{failed} job(s) failed to sync.",
            "synced": synced,
            "failed": failed,
            "results": results,
        }

    def set_auto_sync(self, job_id: str, enabled: bool) -> JobManifest | None:
        """Enable or disable periodic live trace syncing for a remote job."""
        jid = _validate_job_id(job_id)
        manifest = self.store.load_job(jid)
        if manifest is None:
            return None
        manifest.auto_sync_traces = bool(enabled)
        if not enabled:
            self._backoff_failures.pop(jid, None)
            self._backoff_until.pop(jid, None)
        self.store.save_job(manifest)
        self.event_bus.publish(jid, "job_status", manifest.to_dict())
        return manifest

    def stop_remote_job(self, job_id: str) -> JobManifest | None:
        """Request stop on a running remote job via ``.cancel`` file and SIGTERM."""
        jid = _validate_job_id(job_id)
        manifest = self.store.load_job(jid)
        if manifest is None:
            return None
        cfg = self._config_provider()
        cfg_err = cfg.validate()
        if cfg_err:
            manifest.sync_error = cfg_err
            self.store.save_job(manifest)
            return manifest

        remote_job_dir = f"{cfg.project_dir}/jobs/{jid}"
        stop_cmd = (
            f"if [ -d {shlex.quote(remote_job_dir)} ]; then "
            f"touch {shlex.quote(remote_job_dir + '/.cancel')}; "
            f"if [ -f {shlex.quote(remote_job_dir + '/remote.pid')} ]; then "
            f"RPID=$(cat {shlex.quote(remote_job_dir + '/remote.pid')} 2>/dev/null || true); "
            "[ -n \"$RPID\" ] && kill -TERM \"$RPID\" 2>/dev/null || true; "
            "fi; fi"
        )
        try:
            proc = self._run_ssh(cfg, stop_cmd, timeout_s=15.0)
            if proc.returncode != 0:
                manifest.sync_error = f"Remote stop warning: {self._decode(proc.stderr or proc.stdout).strip()[:300]}"
        except Exception as exc:
            manifest.sync_error = f"Remote stop SSH error: {exc}"

        now = datetime.now(timezone.utc).isoformat()
        for t in manifest.tasks:
            if t.status in {TaskRunStatus.PENDING, TaskRunStatus.RUNNING}:
                t.status = TaskRunStatus.FAILED
                t.agent_status = "CANCELLED"
                t.failure_reason = "Stop requested from local portal."
                t.finished_at = now
                self.store.save_task(jid, t)
        manifest.status = JobStatus.CANCELLED
        manifest.finished_at = now
        self.store.save_job(manifest)
        self.event_bus.publish(jid, "job_status", manifest.to_dict())
        return manifest

    def resume_remote_job(self, job_id: str) -> JobManifest | None:
        """Resume incomplete tasks of an existing remote job inside the same ``job_id`` folder."""
        jid = _validate_job_id(job_id)
        manifest = self.store.load_job(jid)
        if manifest is None:
            return None
        if manifest.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
            raise RuntimeError(f"Job '{jid}' is already active ({manifest.status.value}).")

        cfg = self._config_provider()
        cfg_err = cfg.validate()
        if cfg_err:
            raise ValueError(cfg_err)

        from .executor import reset_incomplete_tasks_for_resume

        reset_count = reset_incomplete_tasks_for_resume(self.store, manifest)
        if reset_count == 0:
            raise ValueError(f"Job '{jid}' has no incomplete tasks to resume.")

        manifest.status = JobStatus.QUEUED
        manifest.finished_at = None
        manifest.sync_status = "syncing"
        manifest.sync_error = None
        self.store.save_job(manifest)
        self.event_bus.publish(jid, "job_status", manifest.to_dict())

        thread = threading.Thread(
            target=self._resume_remote_worker,
            args=(jid, cfg),
            name=f"devagent-remote-resume-{jid}",
            daemon=True,
        )
        thread.start()
        return manifest

    def _resume_remote_worker(self, job_id: str, cfg: RemoteExecConfig) -> None:
        """Clear stale remote ``.cancel`` file and relaunch ``remote_runner --resume``."""
        manifest = self.store.load_job(job_id)
        if manifest is None:
            return
        try:
            remote_job_dir = f"{cfg.project_dir}/jobs/{job_id}"
            proj_q = shlex.quote(cfg.project_dir)
            py_q = shlex.quote(cfg.python_bin)
            jid_q = shlex.quote(job_id)
            jobs_root_q = shlex.quote(f"{cfg.project_dir}/jobs")
            base_url = f"http://{cfg.vllm_host}:{cfg.vllm_port}/v1"
            model_arg = f" --model {shlex.quote(manifest.model_name)}" if manifest.model_name else ""
            backend_arg = f" --backend {shlex.quote(manifest.execution_backend)}"
            sandbox_py_arg = (
                f" --sandbox-python {shlex.quote(cfg.project_dir + '/.venv_sandbox/bin/python')}"
                if manifest.execution_backend == "venv"
                else ""
            )
            launch_cmd = (
                "set -euo pipefail\n"
                f"cd {proj_q}\n"
                f"test -f {shlex.quote(remote_job_dir + '/job.json')}\n"
                f"rm -f {shlex.quote(remote_job_dir + '/.cancel')}\n"
                f"nohup {py_q} -m src.jobs.remote_runner --job-id {jid_q} --jobs-root {jobs_root_q}"
                f" --base-url {shlex.quote(base_url)}{model_arg}{backend_arg}{sandbox_py_arg} --resume"
                f" >> {shlex.quote(remote_job_dir + '/runner.log')} 2>&1 < /dev/null &\n"
                "RPID=$!\n"
                f"echo \"$RPID\" > {shlex.quote(remote_job_dir + '/remote.pid')}\n"
                "echo \"__PID__=$RPID\"\n"
            )
            proc = self._run_ssh(cfg, launch_cmd, timeout_s=30.0)
            out = self._decode(proc.stdout)
            err = self._decode(proc.stderr)
            if proc.returncode != 0:
                raise RuntimeError(f"Failed to resume remote runner: {(err or out).strip()[:500]}")

            rpid: int | None = None
            for line in out.splitlines():
                if line.startswith("__PID__="):
                    try:
                        rpid = int(line.split("=", 1)[1].strip())
                    except ValueError:
                        rpid = None

            fresh = self.store.load_job(job_id) or manifest
            fresh.status = JobStatus.RUNNING
            fresh.remote_pid = rpid
            fresh.sync_status = "synced"
            fresh.sync_error = None
            fresh.last_synced_at = datetime.now(timezone.utc).isoformat()
            self.store.save_job(fresh)
            self.event_bus.publish(job_id, "job_status", fresh.to_dict())
        except Exception as exc:
            logger.exception("Remote job resume failed for '%s'", job_id)
            fresh = self.store.load_job(job_id) or manifest
            fresh.status = JobStatus.PAUSED
            fresh.sync_status = "error"
            fresh.sync_error = str(exc)
            fresh.finished_at = datetime.now(timezone.utc).isoformat()
            self.store.save_job(fresh)
            self.event_bus.publish(job_id, "job_status", fresh.to_dict())
