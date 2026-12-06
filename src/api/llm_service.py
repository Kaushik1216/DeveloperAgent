"""Remote LLM configuration, SSH tunnel lifecycle, and remote vLLM control service."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Callable

from src.llm import LLMConfig, RemoteLLMClient, SSHTunnel, TunnelConfig, is_port_open, load_dotenv

from .schemas import LLMConfigDTO, LLMStatusResponse, RemoteControlResult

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
        port_open = False if is_openai_compat else is_port_open(bind_host, cfg.tunnel_local_port, timeout_s=0.4)
        tunnel_running = False if is_openai_compat else (self._tunnel.is_running() if self._tunnel is not None else False)
        tunnel_url = cfg.llm_base_url if is_openai_compat else f"http://{bind_host}:{cfg.tunnel_local_port}/v1"

        llm_reachable = False
        served_models: list[str] = []
        error: str | None = None

        try:
            with RemoteLLMClient(
                LLMConfig(
                    llm_mode=cfg.llm_mode,
                    base_url=cfg.llm_base_url,
                    api_key=cfg.llm_api_key,
                    model=cfg.llm_model,
                    connect_timeout_s=2.0,
                    read_timeout_s=3.0,
                    max_retries=0,
                )
            ) as client:
                served_models = client.health_check()
                llm_reachable = True
        except Exception as exc:
            error = str(exc)

        remote_tmux: bool | None = None
        gpu_summary = ""
        if probe_remote_ssh and not is_openai_compat:
            remote_tmux, gpu_summary, ssh_err = self._probe_remote_host(cfg)
            if ssh_err and not error:
                error = ssh_err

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
        return self._run_ssh_action("start_remote_vllm", cfg, remote_cmd, timeout_s=30.0)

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
        return self._run_ssh_action("stop_remote_vllm", cfg, remote_cmd, timeout_s=20.0)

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

    def _probe_remote_host(self, cfg: LLMConfigDTO) -> tuple[bool | None, str, str | None]:
        """Query remote tmux session existence and nvidia-smi VRAM stats over SSH."""
        if not cfg.remote_ssh_host or not cfg.remote_ssh_user:
            return None, "", "Remote SSH host/user not configured."
        probe_cmd = (
            f"tmux has-session -t {cfg.vllm_tmux_session!r} 2>/dev/null && echo TMUX_UP || echo TMUX_DOWN; "
            "nvidia-smi --query-gpu=index,memory.used,memory.free,utilization.gpu --format=csv,noheader 2>/dev/null || true"
        )
        res = self._run_ssh_action("probe_remote", cfg, probe_cmd, timeout_s=10.0)
        if not res.ok:
            return None, "", res.message
        lines = res.stdout.splitlines()
        tmux_up = lines[0].strip() == "TMUX_UP" if lines else False
        gpu_text = "\n".join(lines[1:]).strip()
        return tmux_up, gpu_text, None
