"""Remote LLM configuration, SSH tunnel lifecycle, and remote vLLM control service."""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from src.llm import LLMConfig, RemoteLLMClient, SSHTunnel, TunnelConfig, is_port_open, load_dotenv

from .schemas import (
    GPUInfo,
    LLMConfigDTO,
    LLMStatusResponse,
    ModelLoadingProgress,
    RemoteControlResult,
)

CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]


def _default_ssh_runner(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    """Execute a non-interactive SSH subprocess with UTF-8 output capture."""
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )


class RemoteLLMService:
    """Manages ``.env`` LLM/vLLM configuration, local SSH tunnel, and remote vLLM scripts.

    Exists to isolate SSH/vLLM operational details behind clean REST-friendly methods.
    """

    _ENV_KEY_MAP: tuple[tuple[str, str], ...] = (
        ("LLM_MODE", "llm_mode"),
        ("LLM_BASE_URL", "llm_base_url"),
        ("LLM_MODEL", "llm_model"),
        ("LLM_API_KEY", "llm_api_key"),
        ("LLM_MAX_CONTEXT_TOKENS", "llm_max_context_tokens"),
        ("LLM_MAX_OUTPUT_TOKENS", "llm_max_output_tokens"),
        ("LLM_TEMPERATURE", "llm_temperature"),
        ("LLM_ENABLE_THINKING", "llm_enable_thinking"),
        ("VLLM_HOST", "vllm_host"),
        ("VLLM_PORT", "vllm_port"),
        ("VLLM_SERVED_MODEL_NAME", "vllm_served_model_name"),
        ("VLLM_MAX_MODEL_LEN", "vllm_max_model_len"),
        ("VLLM_GPU_MEMORY_UTILIZATION", "vllm_gpu_memory_utilization"),
        ("VLLM_GPU_ID", "vllm_gpu_id"),
        ("VLLM_TMUX_SESSION", "vllm_tmux_session"),
        ("VLLM_IDLE_TIMEOUT_SECONDS", "vllm_idle_timeout_seconds"),
        ("REMOTE_SSH_HOST", "remote_ssh_host"),
        ("REMOTE_SSH_USER", "remote_ssh_user"),
        ("REMOTE_PROJECT_DIR", "remote_project_dir"),
        ("REMOTE_CONDA_BIN", "remote_conda_bin"),
        ("REMOTE_MODEL_PATH", "remote_model_path"),
        ("REMOTE_LOG_DIR", "remote_log_dir"),
        ("TUNNEL_LOCAL_PORT", "tunnel_local_port"),
        ("TUNNEL_REMOTE_PORT", "tunnel_remote_port"),
    )

    def __init__(
        self,
        *,
        dotenv_path: str | Path | None = None,
        ssh_runner: CommandRunner | None = None,
    ) -> None:
        """Bind service to target ``.env`` path and optional mockable SSH command runner."""
        self.dotenv_path = (
            Path(dotenv_path)
            if dotenv_path is not None
            else Path(__file__).resolve().parents[2] / ".env"
        )
        self._ssh_runner: CommandRunner = ssh_runner if ssh_runner is not None else _default_ssh_runner
        self._tunnel: SSHTunnel | None = None
        self._lock = threading.Lock()
        self._last_probe: tuple[bool | None, str, list[GPUInfo], str, float] | None = None

    def shutdown(self) -> None:
        """Stop any active managed SSH tunnel cleanly when the FastAPI app shuts down."""
        if self._tunnel is not None:
            self._tunnel.stop()
            self._tunnel = None

    def get_config(self) -> LLMConfigDTO:
        """Load current ``.env`` and environment settings into ``LLMConfigDTO``."""
        load_dotenv(self.dotenv_path)
        raw_mode = os.getenv("LLM_MODE", "remote_vllm").strip().lower()
        llm_mode = "openai_compatible" if raw_mode == "openai_compatible" else "remote_vllm"
        return LLMConfigDTO(
            llm_mode=llm_mode,
            llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8002/v1"),
            llm_model=os.getenv("LLM_MODEL", "gemma-4-31b-it-qat-w4a16-ct"),
            llm_api_key=os.getenv("LLM_API_KEY", "none"),
            llm_max_context_tokens=int(os.getenv("LLM_MAX_CONTEXT_TOKENS", "32768")),
            llm_max_output_tokens=int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "4096")),
            llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
            llm_enable_thinking=os.getenv("LLM_ENABLE_THINKING", "true").lower() in {"1", "true", "yes"},
            vllm_host=os.getenv("VLLM_HOST", "127.0.0.1"),
            vllm_port=int(os.getenv("VLLM_PORT", "8002")),
            vllm_served_model_name=os.getenv("VLLM_SERVED_MODEL_NAME", "gemma-4-31b-it-qat-w4a16-ct"),
            vllm_max_model_len=int(os.getenv("VLLM_MAX_MODEL_LEN", "32768")),
            vllm_gpu_memory_utilization=float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.85")),
            vllm_gpu_id=os.getenv("VLLM_GPU_ID", ""),
            vllm_tmux_session=os.getenv("VLLM_TMUX_SESSION", "vllm_gemma4_31b"),
            vllm_idle_timeout_seconds=int(os.getenv("VLLM_IDLE_TIMEOUT_SECONDS", "7200")),
            remote_ssh_host=os.getenv("REMOTE_SSH_HOST", ""),
            remote_ssh_user=os.getenv("REMOTE_SSH_USER", ""),
            remote_project_dir=os.getenv("REMOTE_PROJECT_DIR", ""),
            remote_conda_bin=os.getenv("REMOTE_CONDA_BIN", ""),
            remote_model_path=os.getenv("REMOTE_MODEL_PATH", ""),
            remote_log_dir=os.getenv("REMOTE_LOG_DIR", ""),
            tunnel_local_port=int(os.getenv("TUNNEL_LOCAL_PORT", os.getenv("VLLM_PORT", "8002"))),
            tunnel_remote_port=int(os.getenv("TUNNEL_REMOTE_PORT", os.getenv("VLLM_PORT", "8002"))),
        )

    def update_config(self, cfg: LLMConfigDTO) -> LLMConfigDTO:
        """Persist updated config values into ``.env`` and live ``os.environ``.

        Exists so UI edits immediately apply to subsequent agent jobs and tunnel launches.
        """
        updates: dict[str, str] = {}
        for env_key, attr_name in self._ENV_KEY_MAP:
            val = getattr(cfg, attr_name)
            if isinstance(val, bool):
                updates[env_key] = "true" if val else "false"
            else:
                updates[env_key] = str(val)

        self._write_dotenv_updates(updates)
        for key, val in updates.items():
            os.environ[key] = val
        return self.get_config()

    def _write_dotenv_updates(self, updates: dict[str, str]) -> None:
        """Update existing keys in ``.env`` while preserving comments and formatting."""
        self.dotenv_path.parent.mkdir(parents=True, exist_ok=True)
        existing_lines = (
            self.dotenv_path.read_text(encoding="utf-8").splitlines()
            if self.dotenv_path.is_file()
            else []
        )
        remaining = dict(updates)
        new_lines: list[str] = []

        for raw in existing_lines:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                new_lines.append(raw)
                continue
            key, _ = stripped.split("=", 1)
            key = key.strip()
            if key in remaining:
                new_lines.append(f"{key}={remaining.pop(key)}")
            else:
                new_lines.append(raw)

        for key, val in remaining.items():
            new_lines.append(f"{key}={val}")

        self.dotenv_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    def get_status(self, *, probe_remote_ssh: bool = False) -> LLMStatusResponse:
        """Check local port, ``/v1/models`` health, and optionally remote tmux/GPU status."""
        cfg = self.get_config()
        is_openai_compat = cfg.llm_mode == "openai_compatible"
        bind_host = os.getenv("TUNNEL_BIND_HOST", "127.0.0.1")
        port_open = False if is_openai_compat else is_port_open(bind_host, cfg.tunnel_local_port, timeout_s=0.3)
        tunnel_running = False if is_openai_compat else (self._tunnel.is_running() if self._tunnel is not None else False)
        tunnel_url = cfg.llm_base_url if is_openai_compat else f"http://{bind_host}:{cfg.tunnel_local_port}/v1"

        llm_reachable = False
        served_models: list[str] = []
        error: str | None = None

        # Avoid waiting on HTTP timeouts when remote_vllm targets a closed local tunnel port.
        parsed_url = urlparse(cfg.llm_base_url)
        targets_local_tunnel = (
            not is_openai_compat
            and parsed_url.hostname in {"127.0.0.1", "localhost", bind_host}
            and (parsed_url.port or 80) == cfg.tunnel_local_port
        )
        if targets_local_tunnel and not port_open:
            error = "SSH tunnel port is closed — start the SSH tunnel first."
        else:
            try:
                with RemoteLLMClient(
                    LLMConfig(
                        llm_mode=cfg.llm_mode,
                        base_url=cfg.llm_base_url,
                        api_key=cfg.llm_api_key,
                        model=cfg.llm_model,
                        connect_timeout_s=1.5,
                        read_timeout_s=2.5,
                        max_retries=0,
                    )
                ) as client:
                    served_models = client.health_check()
                    llm_reachable = True
            except Exception as exc:
                error = str(exc)

        remote_tmux: bool | None = None
        gpu_summary = ""
        gpus: list[GPUInfo] = []
        last_probe_age_s: float | None = None
        loading_progress: ModelLoadingProgress | None = None

        if not is_openai_compat:
            if probe_remote_ssh:
                remote_tmux, gpu_summary, log_text, ssh_err = self._probe_remote_host(cfg)
                gpus = _parse_gpu_summary(gpu_summary)
                if ssh_err and not error:
                    error = ssh_err
                if ssh_err is None:
                    with self._lock:
                        self._last_probe = (remote_tmux, gpu_summary, gpus, log_text, time.monotonic())
                    last_probe_age_s = 0.0
                loading_progress = _parse_vllm_log_progress(
                    log_text,
                    tmux_active=remote_tmux,
                    llm_reachable=llm_reachable,
                )
            else:
                with self._lock:
                    cached = self._last_probe
                if cached is not None:
                    remote_tmux, gpu_summary, gpus, cached_log, probed_at = cached
                    last_probe_age_s = round(max(0.0, time.monotonic() - probed_at), 1)
                    loading_progress = _parse_vllm_log_progress(
                        cached_log,
                        tmux_active=remote_tmux,
                        llm_reachable=llm_reachable,
                    )
                elif llm_reachable:
                    loading_progress = ModelLoadingProgress(
                        stage="ready",
                        label="Model is ready for inference",
                        percent=100,
                        detail=", ".join(served_models) if served_models else "Endpoint reachable",
                    )

        return LLMStatusResponse(
            llm_mode=cfg.llm_mode,
            llm_base_url=cfg.llm_base_url,
            tunnel_managed=False if is_openai_compat else self._tunnel is not None,
            tunnel_running=False if is_openai_compat else (tunnel_running or port_open),
            tunnel_url=tunnel_url,
            local_port_open=port_open,
            llm_reachable=llm_reachable,
            served_models=served_models,
            remote_tmux_active=remote_tmux,
            gpu_summary=gpu_summary,
            gpus=gpus,
            last_probe_age_s=last_probe_age_s,
            loading_progress=loading_progress,
            error=error,
        )

    def start_tunnel(self) -> RemoteControlResult:
        """Start (or reuse) the local SSH port-forward tunnel to the remote vLLM server."""
        cfg = self.get_config()
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user:
            return RemoteControlResult(
                ok=False,
                action="start_tunnel",
                message="REMOTE_SSH_HOST and REMOTE_SSH_USER must be configured first.",
            )
        if self._tunnel is not None and self._tunnel.is_running():
            return RemoteControlResult(
                ok=True,
                action="start_tunnel",
                message=f"SSH tunnel already active at {self._tunnel.base_url}",
            )

        t_cfg = TunnelConfig(
            remote_host=cfg.remote_ssh_host,
            remote_user=cfg.remote_ssh_user,
            local_port=cfg.tunnel_local_port,
            remote_port=cfg.tunnel_remote_port,
            verify_vllm_health=False,
        )
        tunnel = SSHTunnel(t_cfg)
        try:
            tunnel.start()
        except Exception as exc:
            return RemoteControlResult(
                ok=False,
                action="start_tunnel",
                message=f"Failed to open SSH tunnel: {exc}",
                stderr=str(exc),
            )
        self._tunnel = tunnel
        return RemoteControlResult(
            ok=True,
            action="start_tunnel",
            message=f"SSH tunnel active at {tunnel.base_url}",
        )

    def stop_tunnel(self) -> RemoteControlResult:
        """Stop the managed SSH tunnel if running."""
        if self._tunnel is None:
            return RemoteControlResult(
                ok=True,
                action="stop_tunnel",
                message="No managed SSH tunnel is active.",
            )
        self._tunnel.stop()
        self._tunnel = None
        return RemoteControlResult(
            ok=True,
            action="stop_tunnel",
            message="Managed SSH tunnel stopped.",
        )

    def start_remote_vllm(self, gpu_id: str | None = None) -> RemoteControlResult:
        """Start remote vLLM inside tmux via ``scripts/start_vllm_31b.sh`` over SSH."""
        cfg = self.get_config()
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user or not cfg.remote_project_dir:
            return RemoteControlResult(
                ok=False,
                action="start_remote_vllm",
                message="REMOTE_SSH_HOST, REMOTE_SSH_USER, and REMOTE_PROJECT_DIR must be configured.",
            )
        proj = cfg.remote_project_dir.rstrip("/")
        gpu_arg = f" {gpu_id.strip()}" if gpu_id and gpu_id.strip() else ""
        remote_cmd = f"cd {proj!r} && bash scripts/start_vllm_31b.sh{gpu_arg}"
        res = self._run_ssh_action("start_remote_vllm", cfg, remote_cmd, timeout_s=30.0)
        if res.ok:
            with self._lock:
                prev_gpu = self._last_probe[1] if self._last_probe else ""
                prev_gpus = self._last_probe[2] if self._last_probe else []
                self._last_probe = (True, prev_gpu, prev_gpus, "", time.monotonic())
        return res

    def stop_remote_vllm(self) -> RemoteControlResult:
        """Stop remote vLLM tmux session via ``scripts/stop_vllm_31b.sh`` over SSH."""
        cfg = self.get_config()
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user or not cfg.remote_project_dir:
            return RemoteControlResult(
                ok=False,
                action="stop_remote_vllm",
                message="REMOTE_SSH_HOST, REMOTE_SSH_USER, and REMOTE_PROJECT_DIR must be configured.",
            )
        proj = cfg.remote_project_dir.rstrip("/")
        remote_cmd = f"cd {proj!r} && bash scripts/stop_vllm_31b.sh"
        res = self._run_ssh_action("stop_remote_vllm", cfg, remote_cmd, timeout_s=20.0)
        if res.ok:
            with self._lock:
                prev_gpu = self._last_probe[1] if self._last_probe else ""
                prev_gpus = self._last_probe[2] if self._last_probe else []
                self._last_probe = (False, prev_gpu, prev_gpus, "", time.monotonic())
        return res

    def _run_ssh_action(
        self,
        action: str,
        cfg: LLMConfigDTO,
        remote_cmd: str,
        *,
        timeout_s: float,
    ) -> RemoteControlResult:
        """Execute a remote shell command via non-interactive SSH."""
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            f"{cfg.remote_ssh_user}@{cfg.remote_ssh_host}",
            remote_cmd,
        ]
        try:
            proc = self._ssh_runner(cmd, timeout_s)
        except Exception as exc:
            return RemoteControlResult(
                ok=False,
                action=action,
                message=f"SSH execution failed: {exc}",
                stderr=str(exc),
            )
        ok = proc.returncode == 0
        msg = (
            proc.stdout.strip() or f"{action} succeeded."
            if ok
            else (proc.stderr.strip() or proc.stdout.strip() or f"SSH exited with {proc.returncode}")
        )
        return RemoteControlResult(
            ok=ok,
            action=action,
            message=msg,
            stdout=proc.stdout.strip(),
            stderr=proc.stderr.strip(),
        )

    def _probe_remote_host(self, cfg: LLMConfigDTO) -> tuple[bool | None, str, str, str | None]:
        """Query remote tmux session existence, nvidia-smi stats, and vLLM log tail over SSH."""
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user:
            return None, "", "", "Remote SSH host/user not configured."

        log_dir = cfg.remote_log_dir.strip().rstrip("/")
        if not log_dir and cfg.remote_project_dir.strip():
            log_dir = f"{cfg.remote_project_dir.strip().rstrip('/')}/logs"
        log_file = f"{log_dir}/vllm_server.log" if log_dir else ""

        log_snippet = (
            f"echo __LOG_START__; if [ -f {log_file!r} ]; then tail -c 16384 {log_file!r} | tr '\\r' '\\n' | tail -n 80; fi"
            if log_file
            else "echo __LOG_START__"
        )
        probe_cmd = (
            f"tmux has-session -t {cfg.vllm_tmux_session!r} 2>/dev/null && echo TMUX_UP || echo TMUX_DOWN; "
            "echo __GPU_START__; "
            "nvidia-smi --query-gpu=index,memory.used,memory.total,memory.free,utilization.gpu --format=csv,noheader 2>/dev/null || true; "
            f"{log_snippet}"
        )
        res = self._run_ssh_action("probe_remote", cfg, probe_cmd, timeout_s=10.0)
        if not res.ok:
            return None, "", "", res.message
        lines = res.stdout.splitlines()
        tmux_up = lines[0].strip() == "TMUX_UP" if lines else False

        # Support both marker-delimited output and simple legacy mock output in tests.
        if "__GPU_START__" in lines:
            gpu_idx = lines.index("__GPU_START__")
            log_idx = lines.index("__LOG_START__") if "__LOG_START__" in lines else len(lines)
            gpu_text = "\n".join(lines[gpu_idx + 1 : log_idx]).strip()
            log_text = "\n".join(lines[log_idx + 1 :]).strip() if log_idx < len(lines) else ""
        else:
            gpu_text = "\n".join(lines[1:]).strip()
            log_text = ""

        return tmux_up, gpu_text, log_text, None


_SHARD_PROGRESS_RE = re.compile(
    r"Loading\s+(?:safetensors|pt|bin)\s+checkpoint\s+shards:\s*(\d+)%.*?(\d+)\s*/\s*(\d+)(?:\s*\[[^<\]]*<([^,\]]+))?",
    re.IGNORECASE,
)
_CUDA_GRAPH_RE = re.compile(
    r"Capturing\s+CUDA\s+graphs[^:]*:\s*(\d+)%.*?(\d+)\s*/\s*(\d+)(?:\s*\[[^<\]]*<([^,\]]+))?",
    re.IGNORECASE,
)


def _format_log_tail(log_text: str, max_lines: int = 18) -> str:
    """Keep the most recent non-empty log lines while collapsing repeated tqdm progress frames."""
    raw_lines = [line.rstrip() for line in log_text.splitlines() if line.strip()]
    collapsed: list[str] = []
    for line in raw_lines:
        is_tqdm = "%|" in line or "it/s]" in line or "s/it]" in line
        if is_tqdm and collapsed and ("%|" in collapsed[-1] or "it/s]" in collapsed[-1] or "s/it]" in collapsed[-1]):
            collapsed[-1] = line
        else:
            collapsed.append(line)
    return "\n".join(collapsed[-max_lines:])


def _parse_vllm_log_progress(
    log_text: str,
    *,
    tmux_active: bool | None,
    llm_reachable: bool,
) -> ModelLoadingProgress:
    """Derive a structured loading stage, percentage, and remaining info from ``vllm_server.log``."""
    tail = _format_log_tail(log_text)

    if llm_reachable:
        return ModelLoadingProgress(
            stage="ready",
            label="Model is ready for inference",
            percent=100,
            detail="vLLM HTTP server is responding on /v1/models",
            log_tail=tail,
        )

    if not log_text.strip():
        if tmux_active:
            return ModelLoadingProgress(
                stage="starting",
                label="Starting vLLM process…",
                percent=5,
                detail="Waiting for vLLM startup log output",
                log_tail="",
            )
        return ModelLoadingProgress(
            stage="idle",
            label="vLLM server is stopped",
            percent=0,
            detail="Click Start vLLM to launch remote inference",
            log_tail="",
        )

    lines = [ln.strip() for ln in log_text.splitlines() if ln.strip()]

    # Detect fatal errors when tmux exited or a traceback/OOM occurred.
    error_line = ""
    for ln in reversed(lines):
        if any(tok in ln for tok in ("OutOfMemoryError", "CUDA out of memory", "RuntimeError:", "ValueError:", "FileNotFoundError:", "ERROR ")):
            error_line = ln
            break
    if tmux_active is False:
        if error_line or any("Traceback" in ln for ln in lines):
            return ModelLoadingProgress(
                stage="error",
                label="vLLM failed during startup",
                percent=None,
                detail=error_line or "Process exited — inspect log tail below",
                log_tail=tail,
            )
        watchdog_line = next((ln for ln in reversed(lines) if "[watchdog] Idle for" in ln), "")
        if watchdog_line:
            return ModelLoadingProgress(
                stage="idle",
                label="vLLM auto-stopped after idle timeout",
                percent=0,
                detail=watchdog_line,
                log_tail=tail,
            )
        return ModelLoadingProgress(
            stage="idle",
            label="vLLM server is stopped",
            percent=0,
            detail="Click Start vLLM to launch remote inference",
            log_tail=tail,
        )

    # Check if uvicorn finished startup but tunnel/endpoint isn't reachable yet.
    if any("Application startup complete" in ln or "Uvicorn running on" in ln for ln in lines):
        return ModelLoadingProgress(
            stage="cuda_graphs",
            label="Startup complete — waiting for /v1/models",
            percent=98,
            detail="vLLM server bound port; verifying tunnel connectivity",
            log_tail=tail,
        )

    # Check latest CUDA graph capture progress.
    for ln in reversed(lines):
        m_graph = _CUDA_GRAPH_RE.search(ln)
        if m_graph:
            pct = min(100, max(0, int(m_graph.group(1))))
            done, total = int(m_graph.group(2)), int(m_graph.group(3))
            eta_raw = (m_graph.group(4) or "").strip()
            eta = "" if not eta_raw or "?" in eta_raw or eta_raw == "00:00" else f"~{eta_raw} left"
            overall = 82 + int(pct * 0.15)
            return ModelLoadingProgress(
                stage="cuda_graphs",
                label="Capturing CUDA graphs…",
                percent=overall,
                detail=f"{pct}% ({done}/{total} graphs captured, {max(0, total - done)} remaining)",
                eta=eta,
                log_tail=tail,
            )

    if any("Graph capturing finished" in ln for ln in lines):
        return ModelLoadingProgress(
            stage="cuda_graphs",
            label="Finalizing API server…",
            percent=97,
            detail="CUDA graph capture finished",
            log_tail=tail,
        )
    if any("Capturing CUDA graphs" in ln for ln in lines):
        return ModelLoadingProgress(
            stage="cuda_graphs",
            label="Capturing CUDA graphs…",
            percent=84,
            detail="Optimizing inference execution graphs",
            log_tail=tail,
        )

    # Check KV cache / memory profiling stage.
    if any(
        tok in ln
        for ln in lines
        for tok in ("Available KV cache memory", "GPU KV cache size", "Maximum concurrency", "Memory profiling takes")
    ):
        kv_detail = next(
            (ln for ln in reversed(lines) if "Available KV cache memory" in ln or "GPU KV cache size" in ln),
            "Allocating KV cache memory on GPU",
        )
        return ModelLoadingProgress(
            stage="kv_cache",
            label="Profiling memory & allocating KV cache…",
            percent=80,
            detail=kv_detail,
            log_tail=tail,
        )

    # Check checkpoint shard loading progress.
    for ln in reversed(lines):
        m_shard = _SHARD_PROGRESS_RE.search(ln)
        if m_shard:
            pct = min(100, max(0, int(m_shard.group(1))))
            done, total = int(m_shard.group(2)), int(m_shard.group(3))
            eta_raw = (m_shard.group(4) or "").strip()
            eta = "" if not eta_raw or "?" in eta_raw or eta_raw == "00:00" else f"~{eta_raw} left"
            overall = 10 + int(pct * 0.65)
            return ModelLoadingProgress(
                stage="loading_weights",
                label="Loading model weights into GPU VRAM…",
                percent=overall,
                detail=f"{pct}% · {done}/{total} shards loaded ({max(0, total - done)} remaining)",
                eta=eta,
                log_tail=tail,
            )

    if any("Starting to load model" in ln or "Loading weights" in ln for ln in lines):
        return ModelLoadingProgress(
            stage="loading_weights",
            label="Preparing to load model weights…",
            percent=10,
            detail="Opening model checkpoint shards",
            log_tail=tail,
        )

    return ModelLoadingProgress(
        stage="starting",
        label="Initializing vLLM engine…",
        percent=6,
        detail=lines[-1][:140] if lines else "Booting vLLM worker",
        log_tail=tail,
    )


def _parse_int_field(raw: str) -> int:
    """Extract leading integer from nvidia-smi fields like '18084 MiB' or '45 %'."""
    m = re.search(r"-?\d+", raw)
    return int(m.group(0)) if m else 0


def _parse_gpu_summary(gpu_text: str) -> list[GPUInfo]:
    """Parse 4-column or 5-column ``nvidia-smi --format=csv,noheader`` lines into ``GPUInfo`` rows."""
    gpus: list[GPUInfo] = []
    for raw_line in gpu_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5:
            gpus.append(
                GPUInfo(
                    index=_parse_int_field(parts[0]),
                    memory_used_mib=_parse_int_field(parts[1]),
                    memory_total_mib=_parse_int_field(parts[2]),
                    memory_free_mib=_parse_int_field(parts[3]),
                    utilization_pct=_parse_int_field(parts[4]),
                )
            )
        elif len(parts) == 4:
            used = _parse_int_field(parts[1])
            free = _parse_int_field(parts[2])
            gpus.append(
                GPUInfo(
                    index=_parse_int_field(parts[0]),
                    memory_used_mib=used,
                    memory_total_mib=used + free,
                    memory_free_mib=free,
                    utilization_pct=_parse_int_field(parts[3]),
                )
            )
    return gpus
