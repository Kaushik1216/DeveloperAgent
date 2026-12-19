"""Docker sandbox lifecycle manager for isolated competition-compatible task execution."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from src.prompt.snapshot import EnvironmentSnapshot

logger = logging.getLogger(__name__)
_SAFE_GIT_REF_RE = re.compile(r"^[a-zA-Z0-9._/~^-]+$")
_DEFAULT_GIT_EXCLUDE_RULES = (
    "__pycache__/",
    "*.pyc",
    ".pytest_cache/",
    "*.egg-info/",
    ".pdm-build/",
    "build/",
    "dist/",
    ".coverage",
)


@dataclass(frozen=True)
class DockerConfig:
    """Configuration for competition Docker sandbox containers."""

    image: str = "devagent-sandbox:latest"
    dockerfile_path: Path = Path("docker/Dockerfile.sandbox")
    docker_context_dir: Path = Path("docker")
    memory_limit: str = "4g"
    cpus: str = "2"
    container_workspace: str = "/workspace"
    network_mode: str = "bridge"
    wheels_dir: Path | None = Path("eval-data/dataset/wheels")
    setup_script_path: Path | None = Path("eval-data/dataset/sandbox/setup.py")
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
        run_args = [
            "run",
            "-d",
            "--rm",
            "--name",
            container_name,
            "--memory",
            self.config.memory_limit,
            "--cpus",
            self.config.cpus,
        ]
        if self.config.network_mode:
            run_args.extend(["--network", self.config.network_mode])
        if self.config.wheels_dir is not None:
            wheels_path = Path(self.config.wheels_dir).resolve()
            if wheels_path.is_dir():
                run_args.extend(["-v", f"{wheels_path}:/wheels:ro"])
        run_args.extend(
            [
                "-w",
                self.config.container_workspace,
                self.config.image,
                "sleep",
                "infinity",
            ]
        )
        proc = _run_docker(run_args, timeout_s=30.0, check=True)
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

    def setup_container_environment(
        self,
        container_id: str,
        repo_slug: str = "",
        *,
        configure_pytest: bool = True,
        timeout_s: int = 180,
    ) -> None:
        """Install offline wheels, editable package, and git exclude rules inside ``container_id``.

        Runs ``eval-data/dataset/sandbox/setup.py`` helpers when available, with ABI-aware
        per-wheel fallback so one missing transitive wheel (e.g. ``h11``) never blocks all
        other dependencies. When ``configure_pytest=False`` (agent phase), skips mutating
        ``pytest.ini`` / ``conftest.py`` so ``git diff`` stays clean.
        """
        setup_path = Path(self.config.setup_script_path) if self.config.setup_script_path else None
        if setup_path is not None and setup_path.is_file():
            _run_docker(
                ["cp", str(setup_path.resolve()), f"{container_id}:/tmp/swe_setup.py"],
                timeout_s=30.0,
                check=True,
            )
            wrapper = (
                "import importlib.util, pathlib, subprocess, sys\n"
                "from importlib import metadata\n"
                "spec = importlib.util.spec_from_file_location('swe_setup', '/tmp/swe_setup.py')\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(mod)\n"
                f"ws = pathlib.Path({self.config.container_workspace!r})\n"
                "mod.setup_git_exclude(ws)\n"
                f"extra_excludes = {list(_DEFAULT_GIT_EXCLUDE_RULES)!r}\n"
                "exc_file = ws / '.git' / 'info' / 'exclude'\n"
                "if (ws / '.git').is_dir():\n"
                "    exc_file.parent.mkdir(parents=True, exist_ok=True)\n"
                "    cur = exc_file.read_text(encoding='utf-8', errors='replace') if exc_file.exists() else ''\n"
                "    missing = [r for r in extra_excludes if r not in cur.splitlines()]\n"
                "    if missing:\n"
                "        with open(exc_file, 'a', encoding='utf-8') as fh:\n"
                "            fh.write('\\n' + '\\n'.join(missing) + '\\n')\n"
                "mod.install_editable_package(ws)\n"
                "wheels_dir = mod.WHEELS_DIR\n"
                "if wheels_dir.is_dir():\n"
                "    py_tag = f'cp{sys.version_info.major}{sys.version_info.minor}'\n"
                "    grouped = {}\n"
                "    for fn in sorted(p.name for p in wheels_dir.glob('*.whl')):\n"
                "        info = mod.parse_wheel_filename(fn)\n"
                "        if info is None:\n"
                "            continue\n"
                "        # Skip incompatible CPython ABI wheels (e.g. cp312 on Python 3.13).\n"
                "        if info['pyver'].startswith('cp') and info['pyver'] != py_tag and 'abi3' not in info['abi']:\n"
                "            continue\n"
                "        grouped.setdefault(info['normalized'], []).append(info)\n"
                "    available = {}\n"
                "    for norm, cands in grouped.items():\n"
                "        cands.sort(key=lambda c: (mod.parse_semver_for_sort(c['version']), 1 if 'py3' in c['pyver'] or 'py2.py3' in c['pyver'] else 0, c['filename']), reverse=True)\n"
                "        available[norm] = cands[0]['filename']\n"
                "    installed = {mod.normalize_pkg_name(d.metadata['Name']) for d in metadata.distributions() if d.metadata.get('Name')}\n"
                "    all_deps = []\n"
                "    pp = ws / 'pyproject.toml'\n"
                "    if pp.exists():\n"
                "        all_deps.extend(mod.collect_from_pyproject(pp))\n"
                "    all_deps.extend(mod.collect_from_requirements_files(ws))\n"
                "    to_install = []\n"
                "    seen = set()\n"
                "    for dep in all_deps:\n"
                "        norm = mod.normalize_pkg_name(dep)\n"
                "        if norm in available and norm not in installed and norm not in seen:\n"
                "            seen.add(norm)\n"
                "            to_install.append(str(wheels_dir / available[norm]))\n"
                "    if to_install:\n"
                "        base = [sys.executable, '-m', 'pip', 'install', '--no-index', f'--find-links={wheels_dir}', '--no-build-isolation']\n"
                "        res = subprocess.run([*base, *to_install], capture_output=True, text=True, check=False)\n"
                "        if res.returncode != 0:\n"
                "            # Fall back to per-wheel install so one missing transitive wheel (e.g. h11) cannot abort all others.\n"
                "            for whl in to_install:\n"
                "                r1 = subprocess.run([*base, whl], capture_output=True, text=True, check=False)\n"
                "                if r1.returncode != 0:\n"
                "                    r2 = subprocess.run([*base, '--no-deps', whl], capture_output=True, text=True, check=False)\n"
                "                    if r2.returncode != 0:\n"
                "                        print(f'WARN: failed to install {whl}: {r2.stderr.strip()[:200]}', file=sys.stderr)\n"
                "                    else:\n"
                "                        print(f'NOTICE: installed {pathlib.Path(whl).name} with --no-deps (missing transitive wheel)', file=sys.stderr)\n"
                f"if {bool(configure_pytest)!r}:\n"
                f"    mod.execute_fast_path(ws, repo={repo_slug!r})\n"
            )
            code, out, err = self.exec_in_container(
                container_id,
                "python3 -; status=$?; rm -f /tmp/swe_setup.py; exit $status",
                timeout_s=timeout_s,
                input_bytes=wrapper.encode("utf-8"),
            )
            if code != 0 or err.strip():
                logger.warning(
                    "Container environment setup (code=%s) for %s: %s",
                    code,
                    repo_slug,
                    (err or out).strip()[:500],
                )
            return

        # Fallback when dataset setup.py is absent: ensure .git/info/exclude ignores build/cache junk.
        exclude_lines = "\\n".join(_DEFAULT_GIT_EXCLUDE_RULES)
        fallback_script = (
            "if [ -d .git ]; then\n"
            "  mkdir -p .git/info\n"
            "  touch .git/info/exclude\n"
            f"  printf '{exclude_lines}\\n' | while IFS= read -r rule; do\n"
            "    grep -qxF \"$rule\" .git/info/exclude || printf '%s\\n' \"$rule\" >> .git/info/exclude\n"
            "  done\n"
            "fi\n"
        )
        self.exec_in_container(container_id, fallback_script, timeout_s=30)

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
        eff_timeout = max(1, int(timeout_s))
        # Wrap with container-side GNU timeout so orphaned processes are killed when time expires.
        args.extend([container_id, "timeout", "-k", "5", str(eff_timeout), "sh", "-c", command])

        try:
            raw = subprocess.run(
                ["docker", *args],
                input=input_bytes,
                capture_output=True,
                timeout=float(eff_timeout + 10),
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
            return 124, partial_out, f"Command timed out after {eff_timeout}s. {partial_err}".strip()

        out_str = raw.stdout.decode("utf-8", errors="replace")
        err_str = raw.stderr.decode("utf-8", errors="replace")
        if raw.returncode == 124:
            err_str = f"Command timed out after {eff_timeout}s. {err_str}".strip()
        return raw.returncode, out_str, err_str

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

    def snapshot_installed_packages(self, container_id: str) -> dict[str, str]:
        """Return ``{normalized_name: version}`` for non-editable packages installed in ``container_id``."""
        script = (
            "import json, re\n"
            "from importlib import metadata\n"
            "pkgs = {}\n"
            "for dist in metadata.distributions():\n"
            "    name = dist.metadata.get('Name')\n"
            "    if not name:\n"
            "        continue\n"
            "    try:\n"
            "        direct = dist.read_text('direct_url.json')\n"
            "        if direct and '\"/workspace\"' in direct:\n"
            "            continue\n"
            "        if direct and '\"editable\": true' in direct.lower():\n"
            "            continue\n"
            "    except Exception:\n"
            "        pass\n"
            "    norm = re.sub(r'[-_.]+', '-', name).lower()\n"
            "    pkgs[norm] = dist.version\n"
            "print(json.dumps(pkgs))\n"
        )
        code, out, err = self.exec_in_container(
            container_id,
            "python3 -",
            timeout_s=30,
            input_bytes=script.encode("utf-8"),
        )
        if code != 0 or not out.strip():
            logger.warning("Failed to snapshot installed packages (code=%s): %s", code, (err or out).strip()[:300])
            return {}
        try:
            data = json.loads(out.strip())
            return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}

    @staticmethod
    def diff_installed_packages(before: dict[str, str], after: dict[str, str]) -> list[str]:
        """Return ``name==version`` specs for packages newly installed or upgraded in execution."""
        changed: list[str] = []
        for name in sorted(after):
            ver = after[name]
            if before.get(name) != ver:
                changed.append(f"{name}=={ver}")
        return changed

    def install_packages_in_container(
        self,
        container_id: str,
        packages: list[str],
        *,
        timeout_s: int = 180,
    ) -> tuple[bool, str]:
        """Install Python packages in ``container_id`` using ``/wheels`` cache + PyPI fallback."""
        cleaned = [p.strip() for p in packages if p and p.strip()]
        if not cleaned:
            return True, ""
        # Use /wheels as find-links when mounted so cached wheels install quickly, allowing PyPI fallback.
        cmd_parts = [
            "python3 -m pip install --no-input --prefer-binary",
            "$([ -d /wheels ] && echo '--find-links=/wheels')",
            *[json.dumps(p) for p in cleaned],
        ]
        code, out, err = self.exec_in_container(
            container_id,
            " ".join(cmd_parts),
            timeout_s=timeout_s,
        )
        if code != 0:
            logger.warning("pip install failed (code=%s) for %s: %s", code, cleaned, (err or out).strip()[:400])
            return False, (err or out).strip()
        return True, (out or "").strip()

    def build_environment_snapshot(
        self,
        container_id: str,
        workspace_name: str,
        *,
        max_depth: int = 2,
        max_entries: int = 80,
    ) -> EnvironmentSnapshot:
        """Inspect OS, Python version, and BFS repo tree inside the Docker container."""
        py_script = (
            "import json, pathlib, platform, sys\n"
            "ignore = {'.git','.hg','.svn','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache',"
            "'.tox','.nox','.venv','venv','node_modules','dist','build','.eggs','.pdm-build'}\n"
            "root = pathlib.Path('/workspace')\n"
            f"max_depth = {int(max_depth)}\n"
            f"max_entries = {int(max_entries)}\n"
            "selected = set()\n"
            "trunc = False\n"
            "level_dirs = [root]\n"
            "for depth in range(1, max_depth + 1):\n"
            "    next_dirs = []\n"
            "    for parent in level_dirs:\n"
            "        try:\n"
            "            entries = sorted(parent.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))\n"
            "        except OSError:\n"
            "            continue\n"
            "        for e in entries:\n"
            "            if e.name in ignore:\n"
            "                continue\n"
            "            if len(selected) >= max_entries:\n"
            "                trunc = True\n"
            "                break\n"
            "            selected.add(e)\n"
            "            if e.is_dir() and depth < max_depth:\n"
            "                next_dirs.append(e)\n"
            "        if trunc:\n"
            "            break\n"
            "    if trunc or not next_dirs:\n"
            "        break\n"
            "    level_dirs = next_dirs\n"
            "lines = []\n"
            "def render(cur, ind):\n"
            "    try:\n"
            "        entries = sorted((p for p in cur.iterdir() if p in selected), key=lambda p: (not p.is_dir(), p.name.lower()))\n"
            "    except OSError:\n"
            "        return\n"
            "    for e in entries:\n"
            "        is_d = e.is_dir()\n"
            "        lines.append(f\"{ind}{e.name}{'/' if is_d else ''}\")\n"
            "        if is_d:\n"
            "            render(e, ind + '  ')\n"
            "render(root, '  ')\n"
            "tree = '\\n'.join(lines) if lines else '  (empty)'\n"
            "if trunc:\n"
            "    tree += f'\\n  ... [truncated at {max_entries} entries]'\n"
            "print(json.dumps({'os': f'{platform.system()} {platform.release()}'.strip(), 'py': sys.version.split()[0], 'tree': tree}))\n"
        )
        code, out, err = self.exec_in_container(
            container_id,
            "python3 -",
            timeout_s=15,
            input_bytes=py_script.encode("utf-8"),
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
            except json.JSONDecodeError as exc:
                logger.warning("Failed to decode Docker environment snapshot JSON: %s", exc)
        else:
            logger.warning(
                "Docker environment snapshot command failed (code=%s): %s",
                code,
                (err or out).strip()[:500],
            )

        return EnvironmentSnapshot(
            os_name="Linux (Docker)",
            python_version="3.13",
            workspace_name=workspace_name,
            tree_text="  (unavailable)",
        )

    def stop_container(self, container_id: str) -> None:
        """Force-remove a sandbox container, ignoring errors if already stopped."""
        _run_docker(["rm", "-f", container_id], timeout_s=20.0, check=False)
