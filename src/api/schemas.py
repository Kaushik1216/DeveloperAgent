"""Pydantic request and response schemas for the Developer Agent FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class TaskSelectionItem(BaseModel):
    """Single task entry selected from the catalog or defined as a custom workspace task."""

    task_key: str = Field(..., min_length=1, description="Standard task key (e.g. task_1) or custom ID.")
    instance_id: str = Field(default="", description="Canonical dataset instance_id.")
    repo: str = Field(default="", description="Repository slug.")
    problem_statement: str = Field(default="", description="Optional problem prompt override.")
    workspace_path: str | None = Field(
        default=None,
        description="Optional local repository path to run the agent directly on.",
    )


class CreateJobRequest(BaseModel):
    """Request body for creating and launching a disk-backed agent job."""

    name: str = Field(default="", description="Human-readable job label.")
    tasks: list[TaskSelectionItem] = Field(..., min_length=1)
    max_steps: int = Field(default=25, ge=1, le=100)
    mode: Literal["native", "text_react"] = "native"
    max_tool_calls_per_step: int = Field(
        default=8,
        ge=1,
        le=16,
        description="Maximum tool calls executed within a single agent step (1 = single-tool mode).",
    )
    parallel_read_tools: bool = Field(
        default=True,
        description="Run multiple read-only tool calls in the same step concurrently.",
    )
    max_context_tokens: int | None = Field(
        default=None,
        ge=1024,
        le=262144,
        description="Optional per-job context length override (e.g. 32768, 65536, 131072).",
    )
    max_output_tokens: int | None = Field(
        default=None,
        ge=128,
        le=65536,
        description="Optional per-job max completion/output tokens override (e.g. 4096, 8192, 16384).",
    )
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional per-job sampling temperature override.",
    )
    enable_thinking: bool | None = Field(
        default=None,
        description="Optional per-job reasoning/thinking toggle override.",
    )
    shell_timeout_s: int = Field(
        default=30,
        ge=5,
        le=300,
        description="Default timeout in seconds for run_shell tool commands.",
    )
    max_verification_nudges: int = Field(
        default=3,
        ge=0,
        le=20,
        description="Maximum times the Verification Gate blocks premature completion before allowing finish.",
    )
    verification_gate_min_remaining_steps: int = Field(
        default=1,
        ge=0,
        le=20,
        description="Allow Verification Gate bypass when remaining steps <= this threshold.",
    )
    extra_system_instructions: str = Field(
        default="",
        max_length=4000,
        description="Optional additional domain/task instructions appended to Layer 1 system prompt.",
    )
    use_tunnel: bool = False
    verify_tests: bool = True
    execution_target: Literal["local", "remote"] = "local"
    execution_backend: Literal["docker", "venv"] = Field(
        default="docker",
        description="Sandbox backend: 'docker' (isolated containers) or 'venv' (shared host Python env + git diff verify).",
    )
    agent_framework: Literal["zero_framework", "langchain"] = Field(
        default="zero_framework",
        description="Agent runtime: 'zero_framework' (pure Python) or 'langchain' (LangChain + LangGraph).",
    )
    git_ref: str = Field(
        default="main",
        max_length=128,
        description="Branch or commit SHA to sync on remote server (defaults to latest origin/main).",
    )
    model_name: str = Field(
        default="",
        max_length=200,
        description="Optional model ID override recorded on the job (and passed to remote runner).",
    )
    auto_sync_traces: bool = Field(
        default=True,
        description="For remote jobs, periodically fetch trace files into local jobs/ while running.",
    )


class AutoSyncRequest(BaseModel):
    """Toggle background live trace syncing for a remote job."""

    enabled: bool


class RemoteDockerSetupRequest(BaseModel):
    """Options for setting up/building the sandbox Docker image on the remote server."""

    rebuild: bool = False


class RerunJobRequest(BaseModel):
    """Request body for cloning and rerunning a previous job."""

    failed_only: bool = Field(
        default=False,
        description="When true, only tasks with FAILED status are rerun.",
    )


class WorkspaceValidationResponse(BaseModel):
    """Result of validating a user-supplied local workspace path."""

    exists: bool
    is_dir: bool
    is_git_repo: bool
    git_branch: str = ""
    resolved_path: str = ""
    message: str = ""


class LLMConfigDTO(BaseModel):
    """Editable remote LLM, vLLM serving, and SSH tunnel configuration.

    Two modes are supported:
    - ``remote_vllm``: full SSH tunnel + remote vLLM tmux lifecycle (original behavior)
    - ``openai_compatible``: direct OpenAI-compatible API endpoint (base URL + API key only)
    """

    llm_mode: Literal["remote_vllm", "openai_compatible"] = "remote_vllm"
    llm_base_url: str = "http://127.0.0.1:8002/v1"
    llm_model: str = "gemma-4-31b-it-qat-w4a16-ct"
    llm_api_key: str = "none"
    llm_max_context_tokens: int = Field(default=32768, ge=1024, le=262144)
    llm_max_output_tokens: int = Field(default=4096, ge=128, le=65536)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_enable_thinking: bool = True

    # Remote vLLM / SSH fields (used only when llm_mode == "remote_vllm")
    vllm_host: str = "127.0.0.1"
    vllm_port: int = Field(default=8002, ge=1, le=65535)
    vllm_served_model_name: str = "gemma-4-31b-it-qat-w4a16-ct"
    vllm_max_model_len: int = Field(default=32768, ge=1024, le=262144)
    vllm_gpu_memory_utilization: float = Field(default=0.85, ge=0.1, le=0.98)
    vllm_gpu_id: str = ""
    vllm_tmux_session: str = "vllm_gemma4_31b"
    vllm_idle_timeout_seconds: int = Field(default=7200, ge=0, le=86400)

    remote_ssh_host: str = ""
    remote_ssh_user: str = ""
    remote_project_dir: str = ""
    remote_conda_bin: str = ""
    remote_model_path: str = ""
    remote_log_dir: str = ""
    tunnel_local_port: int = Field(default=8002, ge=1, le=65535)
    tunnel_remote_port: int = Field(default=8002, ge=1, le=65535)


class RemoteModelPreset(BaseModel):
    """Supported remote vLLM model profile mapped to a server launch script."""

    model_id: str
    label: str
    script: str
    model_path: str
    tmux_session: str
    default_max_model_len: int = 32768
    context_options: list[int] = Field(default_factory=lambda: [16384, 32768, 65536, 131072])


class RemoteVLLMStartRequest(BaseModel):
    """Optional overrides when starting remote vLLM inference from the UI."""

    gpu_id: str | None = Field(default=None, description="Optional GPU index (auto-picks idlest if empty).")
    model_id: str | None = Field(
        default=None,
        description="Optional model ID override; routes to the matching server launch script.",
    )
    max_model_len: int | None = Field(
        default=None,
        ge=1024,
        le=262144,
        description="Optional context length (max-model-len) override passed to the server script.",
    )


class RemoteControlResult(BaseModel):
    """Outcome of a tunnel or remote vLLM lifecycle command."""

    ok: bool
    action: str
    message: str
    stdout: str = ""
    stderr: str = ""


class ModelLoadingProgress(BaseModel):
    """Parsed startup and weight-loading progress from the remote vLLM server log."""

    stage: Literal[
        "idle",
        "starting",
        "loading_weights",
        "kv_cache",
        "cuda_graphs",
        "ready",
        "error",
    ] = "idle"
    label: str = ""
    percent: int | None = None
    detail: str = ""
    eta: str = ""
    log_tail: str = ""


class GPUInfo(BaseModel):
    """Structured GPU memory and utilization row parsed from ``nvidia-smi``."""

    index: int
    memory_used_mib: int
    memory_total_mib: int
    memory_free_mib: int
    utilization_pct: int


class LLMStatusResponse(BaseModel):
    """Live health and connectivity status for local tunnel and remote vLLM."""

    llm_mode: Literal["remote_vllm", "openai_compatible"] = "remote_vllm"
    llm_base_url: str = ""
    tunnel_managed: bool
    tunnel_running: bool
    tunnel_url: str
    local_port_open: bool
    llm_reachable: bool
    served_models: list[str] = Field(default_factory=list)
    remote_tmux_active: bool | None = None
    gpu_summary: str = ""
    gpus: list[GPUInfo] = Field(default_factory=list)
    last_probe_age_s: float | None = None
    loading_progress: ModelLoadingProgress | None = None
    error: str | None = None
