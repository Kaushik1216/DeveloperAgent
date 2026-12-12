"""Docker sandbox lifecycle manager for isolated competition-compatible task execution."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from src.prompt.snapshot import EnvironmentSnapshot

_SAFE_GIT_REF_RE = re.compile(r"^[a-zA-Z0-9._/~^-]+$")


@dataclass(frozen=True)
class DockerConfig:
    """Configuration for competition Docker sandbox containers."""

    image: str = "devagent-sandbox:latest"
    dockerfile_path: Path = Path("docker/Dockerfile.sandbox")
    docker_context_dir: Path = Path("docker")
    memory_limit: str = "4g"
    cpus: str = "2"
    container_workspace: str = "/workspace"
    auto_start_docker_desktop: bool = True
    startup_timeout_s: int = 45


def _run_docker(
    args: list[str],
    *,
    timeout_s: float = 60.0,
    check: bool = True,
    input_bytes: bytes | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a docker CLI command with UTF-8 decoding."""
    try:
        raw = subprocess.run(
            ["docker", *args],
            input=input_bytes,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        if check:
            raise RuntimeError(f"docker {' '.join(args)} timed out after {timeout_s}s") from exc
        return subprocess.CompletedProcess(
            args=["docker", *args],
            returncode=124,
            stdout="",
            stderr=f"docker {' '.join(args)} timed out after {timeout_s}s",
        )
    proc = subprocess.CompletedProcess(
        args=raw.args,
        returncode=raw.returncode,
        stdout=raw.stdout.decode("utf-8", errors="replace"),
        stderr=raw.stderr.decode("utf-8", errors="replace"),
    )
    if check and proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        raise RuntimeError(f"docker {' '.join(args)} failed (code={proc.returncode}): {detail}")
    return proc


def _find_docker_desktop_exe() -> Path | None:
    """Locate Docker Desktop executable on Windows if installed."""
    if os.name != "nt":
        return None
    candidates = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "DockerDesktop" / "Docker Desktop.exe",
        Path(r"C:\Program Files\Docker\Docker\Docker Desktop.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class DockerSandboxManager:
    """Manages Docker daemon readiness, image availability, and per-task containers."""

    def __init__(self, config: DockerConfig | None = None) -> None:
        self.config = config if config is not None else DockerConfig()

    def ensure_docker_ready(self) -> None:
        """Verify Docker daemon is reachable, auto-starting Docker Desktop on Windows if needed."""
        probe = _run_docker(["info", "--format", "{{.ServerVersion}}"], timeout_s=10.0, check=False)
        if probe.returncode == 0:
            return

        if self.config.auto_start_docker_desktop and os.name == "nt":
            exe = _find_docker_desktop_exe()
            if exe is not None:
                subprocess.Popen(
                    [str(exe)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
                )
                deadline = time.monotonic() + self.config.startup_timeout_s
                while time.monotonic() < deadline:
                    time.sleep(2.0)
                    retry = _run_docker(
                        ["info", "--format", "{{.ServerVersion}}"],
                        timeout_s=10.0,
                        check=False,
                    )
                    if retry.returncode == 0:
                        return

        raise RuntimeError(
            "Docker daemon is not running or unreachable. "
            f"Details: {probe.stderr.strip() or probe.stdout.strip()}"
        )

    def ensure_image(self) -> None:
        """Ensure the sandbox Docker image exists locally, building it if missing."""
        inspect = _run_docker(["image", "inspect", self.config.image], timeout_s=15.0, check=False)
        if inspect.returncode == 0:
            return

        dockerfile = Path(self.config.dockerfile_path)
        context_dir = Path(self.config.docker_context_dir)
        if not dockerfile.is_file():
            raise FileNotFoundError(f"Sandbox Dockerfile not found: {dockerfile}")

        _run_docker(
            [
                "build",
                "-t",
                self.config.image,
                "-f",
                str(dockerfile),
                str(context_dir),
            ],
            timeout_s=600.0,
            check=True,
        )

    def start_container(self, name_prefix: str = "devagent_sbx") -> str:
        """Ensure Docker is up and start a detached sandbox container."""
        self.ensure_docker_ready()
        self.ensure_image()

        container_name = f"{name_prefix}_{uuid.uuid4().hex[:10]}"
        proc = _run_docker(
            [
                "run",
                "-d",
                "--rm",
                "--name",
                container_name,
                "--memory",
                self.config.memory_limit,
                "--cpus",
                self.config.cpus,
                "-w",
                self.config.container_workspace,
                self.config.image,
                "sleep",
                "infinity",
            ],
            timeout_s=30.0,
            check=True,
        )
        container_id = proc.stdout.strip() or container_name
        return container_id

    def copy_snapshot_to_container(
        self,
        container_id: str,
        snapshot_path: Path,
        base_commit: str,
    ) -> None:
        """Copy ``snapshot_path`` (directory or ``.tgz`` archive) into ``/workspace`` without mutating source."""
        source = Path(snapshot_path).resolve()
        if source.is_file() and source.name.endswith((".tgz", ".tar.gz")):
            _run_docker(
                ["cp", str(source), f"{container_id}:/tmp/snapshot.tgz"],
                timeout_s=180.0,
                check=True,
            )
            code, out, err = self.exec_in_container(
                container_id,
                "tar --no-same-owner -xzf /tmp/snapshot.tgz -C /workspace && rm -f /tmp/snapshot.tgz",
                timeout_s=180,
            )
            if code != 0:
                raise RuntimeError(f"Failed to extract snapshot archive in container: {err or out}")
        elif source.is_dir():
            # Copy contents of snapshot_dir into /workspace inside the container.
            _run_docker(
                ["cp", f"{source}/.", f"{container_id}:{self.config.container_workspace}"],
                timeout_s=120.0,
                check=True,
            )
        else:
            raise FileNotFoundError(f"Snapshot path not found or unsupported: {source}")

        # Validate base_commit before interpolating into a container shell script.
        safe_commit = base_commit.strip()
        if safe_commit and not _SAFE_GIT_REF_RE.fullmatch(safe_commit):
            raise ValueError(f"Invalid git ref for base_commit: {base_commit!r}")

        # Normalize git state at base_commit (or HEAD fallback) inside the container.
        setup_script = (
            "set -e\n"
            "git config --global --add safe.directory /workspace\n"
            "if [ -d .git ]; then\n"
            "  git config core.filemode false || true\n"
            "  TARGET_REF='HEAD'\n"
            f"  if [ -n '{safe_commit}' ] && [ '{safe_commit}' != 'HEAD' ]; then\n"
            f"    if git rev-parse --verify --quiet '{safe_commit}^{{commit}}' >/dev/null 2>&1; then\n"
            f"      TARGET_REF='{safe_commit}'\n"
            "    fi\n"
            "  fi\n"
            "  git reset --hard \"$TARGET_REF\"\n"
            "  git clean -fd\n"
            "fi\n"
        )
        code, out, err = self.exec_in_container(container_id, setup_script, timeout_s=60)
        if code != 0:
            raise RuntimeError(f"Failed to initialize git workspace in container: {err or out}")

    def exec_in_container(
        self,
        container_id: str,
        command: str,
        *,
        timeout_s: int = 30,
        env: dict[str, str] | None = None,
        input_bytes: bytes | None = None,
    ) -> tuple[int, str, str]:
        """Execute ``command`` inside ``container_id:/workspace`` with timeout enforcement."""
        args: list[str] = ["exec"]
        if input_bytes is not None:
            args.append("-i")
        args.extend(["-w", self.config.container_workspace])
        if env:
            for k, v in env.items():
                args.extend(["-e", f"{k}={v}"])
        args.extend([container_id, "sh", "-c", command])

        try:
            raw = subprocess.run(
                ["docker", *args],
                input=input_bytes,
                capture_output=True,
                timeout=float(timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            partial_out = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            partial_err = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            return 124, partial_out, f"Command timed out after {timeout_s}s. {partial_err}".strip()

        return (
            raw.returncode,
            raw.stdout.decode("utf-8", errors="replace"),
            raw.stderr.decode("utf-8", errors="replace"),
        )

    def capture_git_diff(self, container_id: str) -> str:
        """Capture all modified and newly created files inside the container as a unified diff."""
        code, out, _ = self.exec_in_container(
            container_id,
            "if [ -d .git ]; then git add -N . && git diff --binary; fi",
            timeout_s=60,
        )
        return out if code == 0 else ""

    def apply_patch_in_container(self, container_id: str, patch_text: str) -> tuple[bool, str]:
        """Apply a unified diff patch inside the container's ``/workspace``."""
        normalized = patch_text.replace("\r\n", "\n")
        if normalized and not normalized.endswith("\n"):
            normalized += "\n"
        code, out, err = self.exec_in_container(
            container_id,
            "git apply --whitespace=nowarn -",
            timeout_s=60,
            input_bytes=normalized.encode("utf-8"),
        )
        return (code == 0), (err.strip() or out.strip())

    def build_environment_snapshot(
        self,
        container_id: str,
        workspace_name: str,
        *,
        max_depth: int = 2,
        max_entries: int = 80,
    ) -> EnvironmentSnapshot:
        """Inspect OS, Python version, and repo tree inside the Docker container."""
        py_script = (
            "import json, pathlib, platform, sys; "
            "ignore = {'.git','.hg','.svn','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.tox','.nox','.venv','venv','node_modules','dist','build','.eggs'}; "
            "root = pathlib.Path('/workspace'); "
            "lines = []; trunc = False; "
            "def walk(cur, d, ind):\n"
            "  global trunc\n"
            f"  if trunc or d > {max_depth} or not cur.is_dir(): return\n"
            "  entries = sorted(cur.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))\n"
            "  for e in entries:\n"
            "    if e.name in ignore: continue\n"
            f"    if len(lines) >= {max_entries}: trunc = True; return\n"
            "    is_d = e.is_dir()\n"
            "    lines.append(f\"{ind}{e.name}{'/' if is_d else ''}\")\n"
            f"    if is_d and d < {max_depth}: walk(e, d+1, ind+'  ')\n"
            "walk(root, 1, '  ')\n"
            "tree = '\\n'.join(lines) if lines else '  (empty)'\n"
            "if trunc: tree += '\\n  ... (truncated)'\n"
            "print(json.dumps({'os': f'{platform.system()} {platform.release()}'.strip(), 'py': sys.version.split()[0], 'tree': tree}))"
        )
        code, out, _ = self.exec_in_container(
            container_id,
            f"python3 -c {json.dumps(py_script)}",
            timeout_s=15,
        )
        if code == 0 and out.strip():
            try:
                data = json.loads(out.strip())
                return EnvironmentSnapshot(
                    os_name=data.get("os", "Linux"),
                    python_version=data.get("py", "3.13"),
                    workspace_name=workspace_name,
                    tree_text=data.get("tree", "  (empty)"),
                )
            except json.JSONDecodeError:
                pass

        return EnvironmentSnapshot(
            os_name="Linux (Docker)",
            python_version="3.13",
            workspace_name=workspace_name,
            tree_text="  (unavailable)",
        )

    def stop_container(self, container_id: str) -> None:
        """Force-remove a sandbox container, ignoring errors if already stopped."""
        _run_docker(["rm", "-f", container_id], timeout_s=20.0, check=False)
