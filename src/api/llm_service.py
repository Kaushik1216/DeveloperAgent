"""Remote LLM configuration, SSH tunnel lifecycle, and remote vLLM control service."""

from __future__ import annotations

import os
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Protocol
from urllib.parse import urlparse

from src.llm import LLMConfig, RemoteLLMClient, SSHTunnel, TunnelConfig, is_port_open

from .config_store import DotenvConfigStore
from .schemas import (
    GPUInfo,
    LLMConfigDTO,
    LLMStatusResponse,
    ModelLoadingProgress,
    RemoteControlResult,
    RemoteModelPreset,
)
from .vllm_log_parser import (
    format_log_tail as _format_log_tail,
    parse_gpu_summary as _parse_gpu_summary,
    parse_vllm_log_progress as _parse_vllm_log_progress,
)

CommandRunner = Callable[[list[str], float], subprocess.CompletedProcess[str]]

REMOTE_MODEL_PRESETS: tuple[RemoteModelPreset, ...] = (
    RemoteModelPreset(
        model_id="gemma-4-31b-it-qat-w4a16-ct",
        label="Gemma 4 31B QAT (W4A16)",
        script="scripts/start_vllm_31b.sh",
        model_path="/bhallukah/b23029/b21145/models/google-gemma-4-31B-it-qat-w4a16-ct",
        tmux_session="vllm_gemma4_31b",
        default_max_model_len=32768,
        context_options=[16384, 32768, 65536, 131072],
    ),
    RemoteModelPreset(
        model_id="qwen4-35b-a3b-awq-w4a16",
        label="Qwen 4 35B-A3B AWQ (W4A16)",
        script="scripts/start_vllm_qwen4.sh",
        model_path="/bhallukah/b23029/b21145/models/Qwen4-35B-A3B-AWQ-W4A16",
        tmux_session="vllm_qwen4_35b",
        default_max_model_len=65536,
        context_options=[16384, 32768, 65536, 131072, 262144],
    ),
    RemoteModelPreset(
        model_id="qwen3-8b-awq",
        label="Qwen 3 8B AWQ (Low VRAM · 128K)",
        script="scripts/start_vllm_qwen3_8b.sh",
        model_path="/bhallukah/b23029/b21145/models/Qwen3-8B-AWQ",
        tmux_session="vllm_qwen3_8b",
        default_max_model_len=131072,
        context_options=[16384, 32768, 65536, 131072],
    ),
)

_PRESETS_BY_ID: dict[str, RemoteModelPreset] = {p.model_id: p for p in REMOTE_MODEL_PRESETS}


class EndpointHealthProbe(Protocol):
    """Dependency-inverted interface for probing an OpenAI-compatible ``/models`` endpoint."""

    def list_models(self, cfg: LLMConfigDTO) -> list[str]:
        """Return served model IDs or raise an exception when unreachable."""


class _DefaultEndpointHealthProbe:
    """Default ``EndpointHealthProbe`` backed by ``RemoteLLMClient.health_check``."""

    def list_models(self, cfg: LLMConfigDTO) -> list[str]:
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
            return client.health_check()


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
    """Facade coordinating ``.env`` LLM config, SSH tunnel, health checks, and remote vLLM.

    Delegates config persistence to ``DotenvConfigStore``, endpoint health probing to
    ``EndpointHealthProbe``, and log/GPU parsing to ``vllm_log_parser``.
    """

    def __init__(
        self,
        *,
        dotenv_path: str | Path | None = None,
        ssh_runner: CommandRunner | None = None,
        config_store: DotenvConfigStore | None = None,
        health_probe: EndpointHealthProbe | None = None,
    ) -> None:
        """Bind service to target ``.env`` path and optional mockable dependencies."""
        resolved_dotenv = (
            Path(dotenv_path)
            if dotenv_path is not None
            else Path(__file__).resolve().parents[2] / ".env"
        )
        self.dotenv_path = resolved_dotenv
        self._config_store = config_store if config_store is not None else DotenvConfigStore(resolved_dotenv)
        self._health_probe: EndpointHealthProbe = (
            health_probe if health_probe is not None else _DefaultEndpointHealthProbe()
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

    def list_remote_model_presets(self) -> list[RemoteModelPreset]:
        """Return known remote vLLM model profiles mapped to server launch scripts."""
        return [preset.model_copy(deep=True) for preset in REMOTE_MODEL_PRESETS]

    def get_config(self) -> LLMConfigDTO:
        """Load current ``.env`` and environment settings into ``LLMConfigDTO``."""
        return self._config_store.load()

    def update_config(self, cfg: LLMConfigDTO) -> LLMConfigDTO:
        """Persist updated config values into ``.env`` and live ``os.environ``."""
        return self._config_store.save(cfg)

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
                served_models = self._health_probe.list_models(cfg)
                llm_reachable = True
            except Exception as exc:
                error = str(exc)

        remote_tmux: bool | None = None
        gpu_summary = ""
        gpus: list[GPUInfo] = []
        last_probe_age_s: float | None = None
        loading_progress: ModelLoadingProgress | None = None

        if not is_openai_compat:
            remote_tmux, gpu_summary, gpus, last_probe_age_s, loading_progress, ssh_err = (
                self._resolve_remote_telemetry(
                    cfg,
                    probe_remote_ssh=probe_remote_ssh,
                    llm_reachable=llm_reachable,
                    served_models=served_models,
                )
            )
            if ssh_err and not error:
                error = ssh_err

        return LLMStatusResponse(
            llm_mode=cfg.llm_mode,
            llm_base_url=cfg.llm_base_url,
            tunnel_managed=False if is_openai_compat else self._tunnel is not None,
            tunnel_running=False if is_openai_compat else port_open,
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

    def _resolve_remote_telemetry(
        self,
        cfg: LLMConfigDTO,
        *,
        probe_remote_ssh: bool,
        llm_reachable: bool,
        served_models: list[str],
    ) -> tuple[bool | None, str, list[GPUInfo], float | None, ModelLoadingProgress | None, str | None]:
        """Probe remote host over SSH or serve cached GPU/tmux/loading state."""
        if probe_remote_ssh:
            remote_tmux, gpu_summary, log_text, ssh_err = self._probe_remote_host(cfg)
            gpus = _parse_gpu_summary(gpu_summary)
            last_probe_age_s: float | None = None
            if ssh_err is None:
                with self._lock:
                    self._last_probe = (remote_tmux, gpu_summary, gpus, log_text, time.monotonic())
                last_probe_age_s = 0.0
            loading_progress = _parse_vllm_log_progress(
                log_text,
                tmux_active=remote_tmux,
                llm_reachable=llm_reachable,
            )
            return remote_tmux, gpu_summary, gpus, last_probe_age_s, loading_progress, ssh_err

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
            return remote_tmux, gpu_summary, gpus, last_probe_age_s, loading_progress, None

        if llm_reachable:
            loading_progress = ModelLoadingProgress(
                stage="ready",
                label="Model is ready for inference",
                percent=100,
                detail=", ".join(served_models) if served_models else "Endpoint reachable",
            )
            return None, "", [], None, loading_progress, None

        return None, "", [], None, None, None

    def start_tunnel(self) -> RemoteControlResult:
        """Start (or reuse) the local SSH port-forward tunnel to the remote vLLM server."""
        cfg = self.get_config()
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user:
            return RemoteControlResult(
                ok=False,
                action="start_tunnel",
                message="REMOTE_SSH_HOST and REMOTE_SSH_USER must be configured first.",
            )
        bind_host = os.getenv("TUNNEL_BIND_HOST", "127.0.0.1")
        if self._tunnel is not None and self._tunnel.is_running():
            if is_port_open(bind_host, cfg.tunnel_local_port, timeout_s=0.3):
                return RemoteControlResult(
                    ok=True,
                    action="start_tunnel",
                    message=f"SSH tunnel already active at {self._tunnel.base_url}",
                )
            # Clean up a stuck ssh.exe process whose forwarded local port stopped accepting TCP.
            self._tunnel.stop()
            self._tunnel = None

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

    def start_remote_vllm(
        self,
        gpu_id: str | None = None,
        model_id: str | None = None,
        max_model_len: int | None = None,
    ) -> RemoteControlResult:
        """Start remote vLLM inside tmux using the script matching the selected model ID."""
        cfg = self.get_config()
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user or not cfg.remote_project_dir:
            return RemoteControlResult(
                ok=False,
                action="start_remote_vllm",
                message="REMOTE_SSH_HOST, REMOTE_SSH_USER, and REMOTE_PROJECT_DIR must be configured.",
            )

        selected_model = (model_id or cfg.vllm_served_model_name or cfg.llm_model).strip()
        profile = _PRESETS_BY_ID.get(selected_model)
        effective_max_len = int(max_model_len) if max_model_len is not None else int(cfg.vllm_max_model_len)

        if profile is not None:
            script = profile.script
            served_name = profile.model_id
            model_path = profile.model_path
            tmux_session = profile.tmux_session
        else:
            script = "scripts/start_vllm_31b.sh"
            served_name = selected_model
            model_path = cfg.remote_model_path
            tmux_session = cfg.vllm_tmux_session

        # Persist explicit UI overrides (or profile alignment) so probes, stops, and jobs stay in sync.
        if model_id is not None or max_model_len is not None:
            updates: dict[str, object] = {
                "vllm_max_model_len": effective_max_len,
            }
            if max_model_len is not None:
                updates["llm_max_context_tokens"] = effective_max_len
            if model_id is not None:
                updates["llm_model"] = served_name
                updates["vllm_served_model_name"] = served_name
                updates["vllm_tmux_session"] = tmux_session
                if profile is not None:
                    updates["remote_model_path"] = model_path
            cfg = self.update_config(cfg.model_copy(update=updates))

        proj = cfg.remote_project_dir.rstrip("/")
        gpu_trimmed = gpu_id.strip() if gpu_id else ""
        gpu_arg = f" {shlex.quote(gpu_trimmed)}" if gpu_trimmed else ""
        env_parts = [
            f"VLLM_HOST={shlex.quote(cfg.vllm_host)}",
            f"VLLM_PORT={int(cfg.vllm_port)}",
            f"VLLM_SERVED_MODEL_NAME={shlex.quote(served_name)}",
            f"VLLM_MAX_MODEL_LEN={effective_max_len}",
            f"VLLM_GPU_MEMORY_UTILIZATION={cfg.vllm_gpu_memory_utilization}",
            f"VLLM_TMUX_SESSION={shlex.quote(tmux_session)}",
            f"VLLM_IDLE_TIMEOUT_SECONDS={int(cfg.vllm_idle_timeout_seconds)}",
        ]
        if model_path:
            env_parts.append(f"VLLM_MODEL_PATH={shlex.quote(model_path)}")
            env_parts.append(f"REMOTE_MODEL_PATH={shlex.quote(model_path)}")
        env_exports = " ".join(env_parts)

        stop_other_cmds: list[str] = []
        if profile is not None:
            for other in REMOTE_MODEL_PRESETS:
                if other.tmux_session != tmux_session:
                    stop_other_cmds.append(
                        f"(VLLM_TMUX_SESSION={shlex.quote(other.tmux_session)} bash scripts/stop_vllm_31b.sh >/dev/null 2>&1 || true)"
                    )
        pre_step = " && ".join(stop_other_cmds) + " && " if stop_other_cmds else ""
        remote_cmd = f"cd {shlex.quote(proj)} && {pre_step}{env_exports} bash {shlex.quote(script)}{gpu_arg}"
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
        remote_cmd = f"cd {proj!r} && VLLM_TMUX_SESSION={cfg.vllm_tmux_session!r} bash scripts/stop_vllm_31b.sh"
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
            f"echo __LOG_START__; if [ -f {log_file!r} ]; then tail -c 32768 {log_file!r} | tr '\\r' '\\n' | tail -n 160; fi"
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

        if "__GPU_START__" in lines:
            gpu_idx = lines.index("__GPU_START__")
            log_idx = lines.index("__LOG_START__") if "__LOG_START__" in lines else len(lines)
            gpu_text = "\n".join(lines[gpu_idx + 1 : log_idx]).strip()
            log_text = "\n".join(lines[log_idx + 1 :]).strip() if log_idx < len(lines) else ""
        else:
            gpu_text = "\n".join(lines[1:]).strip()
            log_text = ""

        return tmux_up, gpu_text, log_text, None


__all__ = [
    "CommandRunner",
    "EndpointHealthProbe",
    "REMOTE_MODEL_PRESETS",
    "RemoteLLMService",
    "_format_log_tail",
    "_parse_gpu_summary",
    "_parse_vllm_log_progress",
]
