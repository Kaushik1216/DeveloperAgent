"""Pure parsers for remote vLLM server logs and ``nvidia-smi`` GPU summaries."""

from __future__ import annotations

import re

from .schemas import GPUInfo, ModelLoadingProgress

_SHARD_PROGRESS_RE = re.compile(
    r"Loading\s+(?:safetensors|pt|bin)\s+checkpoint\s+shards:\s*(\d+)%.*?(\d+)\s*/\s*(\d+)(?:\s*\[[^<\]]*<([^,\]]+))?",
    re.IGNORECASE,
)
_CUDA_GRAPH_RE = re.compile(
    r"Capturing\s+CUDA\s+graphs[^:]*:\s*(\d+)%.*?(\d+)\s*/\s*(\d+)(?:\s*\[[^<\]]*<([^,\]]+))?",
    re.IGNORECASE,
)


def format_log_tail(log_text: str, max_lines: int = 18) -> str:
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


def parse_vllm_log_progress(
    log_text: str,
    *,
    tmux_active: bool | None,
    llm_reachable: bool,
) -> ModelLoadingProgress:
    """Derive a structured loading stage, percentage, and remaining info from ``vllm_server.log``."""
    tail = format_log_tail(log_text)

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

    error_line = ""
    for ln in reversed(lines):
        if any(
            tok in ln
            for tok in (
                "OutOfMemoryError",
                "CUDA out of memory",
                "RuntimeError:",
                "ValueError:",
                "FileNotFoundError:",
                "ERROR ",
            )
        ):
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

    if any("Application startup complete" in ln or "Uvicorn running on" in ln for ln in lines):
        return ModelLoadingProgress(
            stage="cuda_graphs",
            label="Startup complete — waiting for /v1/models",
            percent=98,
            detail="vLLM server bound port; verifying tunnel connectivity",
            log_tail=tail,
        )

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


def parse_gpu_summary(gpu_text: str) -> list[GPUInfo]:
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
