"""Remote LLM configuration, SSH tunnel, and remote vLLM lifecycle endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..dependencies import get_llm_service
from ..llm_service import RemoteLLMService
from ..schemas import (
    LLMConfigDTO,
    LLMStatusResponse,
    RemoteControlResult,
    RemoteVLLMStartRequest,
)

router = APIRouter(prefix="/api/llm", tags=["llm"])


@router.get("/config", response_model=LLMConfigDTO)
def get_llm_config(service: RemoteLLMService = Depends(get_llm_service)) -> LLMConfigDTO:
    """Return current LLM, vLLM, and SSH tunnel configuration from ``.env``."""
    return service.get_config()


@router.put("/config", response_model=LLMConfigDTO)
def update_llm_config(
    body: LLMConfigDTO,
    service: RemoteLLMService = Depends(get_llm_service),
) -> LLMConfigDTO:
    """Save updated LLM/vLLM/SSH settings to ``.env`` and live environment."""
    return service.update_config(body)


@router.get("/status", response_model=LLMStatusResponse)
def get_llm_status(
    probe_remote: bool = False,
    service: RemoteLLMService = Depends(get_llm_service),
) -> LLMStatusResponse:
    """Check tunnel state, local port, ``/v1/models``, and optional remote GPU/tmux."""
    return service.get_status(probe_remote_ssh=probe_remote)


@router.post("/tunnel/start", response_model=RemoteControlResult)
def start_tunnel(service: RemoteLLMService = Depends(get_llm_service)) -> RemoteControlResult:
    """Open local SSH port-forward to remote vLLM."""
    return service.start_tunnel()


@router.post("/tunnel/stop", response_model=RemoteControlResult)
def stop_tunnel(service: RemoteLLMService = Depends(get_llm_service)) -> RemoteControlResult:
    """Stop managed local SSH port-forward."""
    return service.stop_tunnel()


@router.post("/remote/start", response_model=RemoteControlResult)
def start_remote_vllm(
    body: RemoteVLLMStartRequest | None = None,
    service: RemoteLLMService = Depends(get_llm_service),
) -> RemoteControlResult:
    """Start remote vLLM server inside tmux over SSH."""
    gpu_id = body.gpu_id if body is not None else None
    return service.start_remote_vllm(gpu_id=gpu_id)


@router.post("/remote/stop", response_model=RemoteControlResult)
def stop_remote_vllm(service: RemoteLLMService = Depends(get_llm_service)) -> RemoteControlResult:
    """Stop remote vLLM tmux session over SSH and release GPU VRAM."""
    return service.stop_remote_vllm()
