"""Declarative ``.env`` configuration reader/writer for ``LLMConfigDTO``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.llm import load_dotenv

from .schemas import LLMConfigDTO


@dataclass(frozen=True)
class _EnvFieldSpec:
    """Single source of truth mapping an environment key to an ``LLMConfigDTO`` attribute."""

    env_key: str
    attr_name: str
    default: Any
    parser: Callable[[str], Any]
    fallback_env_key: str | None = None


def _parse_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes"}


def _parse_mode(raw: str) -> str:
    return "openai_compatible" if raw.strip().lower() == "openai_compatible" else "remote_vllm"


_ENV_FIELD_SPECS: tuple[_EnvFieldSpec, ...] = (
    _EnvFieldSpec("LLM_MODE", "llm_mode", "remote_vllm", _parse_mode),
    _EnvFieldSpec("LLM_BASE_URL", "llm_base_url", "http://127.0.0.1:8002/v1", str),
    _EnvFieldSpec("LLM_MODEL", "llm_model", "gemma-4-31b-it-qat-w4a16-ct", str),
    _EnvFieldSpec("LLM_API_KEY", "llm_api_key", "none", str),
    _EnvFieldSpec("LLM_MAX_CONTEXT_TOKENS", "llm_max_context_tokens", 32768, int),
    _EnvFieldSpec("LLM_MAX_OUTPUT_TOKENS", "llm_max_output_tokens", 4096, int),
    _EnvFieldSpec("LLM_TEMPERATURE", "llm_temperature", 0.0, float),
    _EnvFieldSpec("LLM_ENABLE_THINKING", "llm_enable_thinking", True, _parse_bool),
    _EnvFieldSpec("VLLM_HOST", "vllm_host", "127.0.0.1", str),
    _EnvFieldSpec("VLLM_PORT", "vllm_port", 8002, int),
    _EnvFieldSpec("VLLM_SERVED_MODEL_NAME", "vllm_served_model_name", "gemma-4-31b-it-qat-w4a16-ct", str),
    _EnvFieldSpec("VLLM_MAX_MODEL_LEN", "vllm_max_model_len", 32768, int),
    _EnvFieldSpec("VLLM_GPU_MEMORY_UTILIZATION", "vllm_gpu_memory_utilization", 0.85, float),
    _EnvFieldSpec("VLLM_GPU_ID", "vllm_gpu_id", "", str),
    _EnvFieldSpec("VLLM_TMUX_SESSION", "vllm_tmux_session", "vllm_gemma4_31b", str),
    _EnvFieldSpec("VLLM_IDLE_TIMEOUT_SECONDS", "vllm_idle_timeout_seconds", 7200, int),
    _EnvFieldSpec("REMOTE_SSH_HOST", "remote_ssh_host", "", str),
    _EnvFieldSpec("REMOTE_SSH_USER", "remote_ssh_user", "", str),
    _EnvFieldSpec("REMOTE_PROJECT_DIR", "remote_project_dir", "", str),
    _EnvFieldSpec("REMOTE_CONDA_BIN", "remote_conda_bin", "", str),
    _EnvFieldSpec("REMOTE_MODEL_PATH", "remote_model_path", "", str),
    _EnvFieldSpec("REMOTE_LOG_DIR", "remote_log_dir", "", str),
    _EnvFieldSpec("TUNNEL_LOCAL_PORT", "tunnel_local_port", 8002, int, fallback_env_key="VLLM_PORT"),
    _EnvFieldSpec("TUNNEL_REMOTE_PORT", "tunnel_remote_port", 8002, int, fallback_env_key="VLLM_PORT"),
)


class DotenvConfigStore:
    """Reads and persists ``LLMConfigDTO`` fields in a ``.env`` file while preserving comments."""

    def __init__(self, dotenv_path: Path) -> None:
        self.dotenv_path = dotenv_path

    def load(self) -> LLMConfigDTO:
        """Load current ``.env`` and process environment settings into ``LLMConfigDTO``."""
        load_dotenv(self.dotenv_path)
        kwargs: dict[str, Any] = {}
        for spec in _ENV_FIELD_SPECS:
            raw = os.getenv(spec.env_key)
            if raw is None and spec.fallback_env_key is not None:
                raw = os.getenv(spec.fallback_env_key)
            if raw is None:
                kwargs[spec.attr_name] = spec.default
            else:
                try:
                    kwargs[spec.attr_name] = spec.parser(raw)
                except ValueError:
                    kwargs[spec.attr_name] = spec.default
        return LLMConfigDTO(**kwargs)

    def save(self, cfg: LLMConfigDTO) -> LLMConfigDTO:
        """Persist ``cfg`` into ``.env`` and update ``os.environ`` immediately."""
        updates: dict[str, str] = {}
        for spec in _ENV_FIELD_SPECS:
            val = getattr(cfg, spec.attr_name)
            updates[spec.env_key] = ("true" if val else "false") if isinstance(val, bool) else str(val)

        self._write_dotenv_updates(updates)
        for key, val in updates.items():
            os.environ[key] = val
        return self.load()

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
