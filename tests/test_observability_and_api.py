"""Integration and unit tests for step observability, disk job persistence, and FastAPI portal."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from src.agent import AgentConfig, AgentStatus, ReactAgent
from src.api import RemoteLLMService, create_app
from src.api.llm_service import _parse_vllm_log_progress
from src.jobs import JobDiskStore, JobManager, JobStatus, TaskCatalogService
from src.llm import LLMConfig, RemoteLLMClient
from src.observability import (
    CompositeTraceSink,
    DiskStepTraceSink,
    EventBusStepSink,
    LiveEventBus,
)
from src.prompt import PromptConfig
from src.tools import create_default_registry


@dataclass
class FakeToolCall:
    """Minimal tool-call object matching the LLM client response contract."""

    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class FakeLLMResponse:
    """Minimal chat completion object returned by scripted test doubles."""

    content: str = ""
    reasoning_content: str | None = None
    tool_calls: list[FakeToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(
        default_factory=lambda: {"prompt_tokens": 42, "completion_tokens": 12, "total_tokens": 54}
    )
    latency_ms: float = 15.0
    ttft_ms: float | None = 5.0


class ScriptedLLM:
    """Deterministic LLM client test double yielding queued responses."""

    def __init__(self, responses: list[FakeLLMResponse]) -> None:
        self._queue = list(responses)
        self.calls: list[list[dict[str, Any]]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        stop: list[str] | None = None,
    ) -> FakeLLMResponse:
        # Capture every outbound prompt to assert against recorded traces when needed.
        self.calls.append(messages)
        return self._queue.pop(0)


def _sample_two_step_llm() -> ScriptedLLM:
    """Build a two-step LLM script: read README.md, then return final answer."""
    return ScriptedLLM(
        [
            FakeLLMResponse(
                reasoning_content="Inspect README.md first to verify contents.",
                tool_calls=[
                    FakeToolCall(
                        id="call_1",
                        name="read_file",
                        arguments_raw='{"path": "README.md"}',
                        arguments={"path": "README.md"},
                    )
                ],
                finish_reason="tool_calls",
            ),
            FakeLLMResponse(
                reasoning_content="File inspection is complete; summarize cleanly.",
                content="Checked README.md and verified project note.",
                finish_reason="stop",
            ),
        ]
    )


def test_react_agent_emits_full_step_trace_to_disk_and_bus(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Sample Project\nhello\n", encoding="utf-8")

    task_dir = tmp_path / "jobs" / "job-1" / "task-alpha"
    disk_sink = DiskStepTraceSink(task_dir)
    bus = LiveEventBus()
    bus_sink = EventBusStepSink(bus, job_id="job-1")
    subscriber = bus.subscribe("job-1")

    agent = ReactAgent(
        llm_client=_sample_two_step_llm(),
        registry=create_default_registry(workspace),
        workspace_root=workspace,
        config=AgentConfig(max_steps=5, prompt=PromptConfig(max_context_tokens=4096)),
        trace_sink=CompositeTraceSink([disk_sink, bus_sink]),
    )
    state = agent.run("Inspect README.md", task_id="task-alpha", job_id="job-1")

    assert state.status == AgentStatus.COMPLETED
    step1_path = task_dir / "step_0001.json"
    step2_path = task_dir / "step_0002.json"
    assert step1_path.is_file()
    assert step2_path.is_file()

    step1 = json.loads(step1_path.read_text(encoding="utf-8"))
    assert step1["job_id"] == "job-1"
    assert step1["task_id"] == "task-alpha"
    assert step1["step_index"] == 1
    assert step1["action_kind"] == "tool_calls"
    assert step1["prompt"]["messages"]
    assert step1["prompt"]["tools"]
    assert step1["memory_before"]["total_raw_turns"] == 0
    assert step1["memory_after"]["total_raw_turns"] > step1["memory_before"]["total_raw_turns"]
    assert step1["llm_response"]["reasoning_content"] == "Inspect README.md first to verify contents."
    assert len(step1["tool_executions"]) == 1
    assert step1["tool_executions"][0]["tool_name"] == "read_file"
    assert "Sample Project" in step1["tool_executions"][0]["output"]

    # Confirm SSE subscribers received both step events on the live bus.
    events = []
    while not subscriber.empty():
        events.append(subscriber.get_nowait())
    assert [ev["event"] for ev in events] == ["step", "step"]
    bus.unsubscribe("job-1", subscriber)


def test_task_catalog_loads_task_id_map(tmp_path: Path) -> None:
    map_path = tmp_path / "task_id_map.json"
    map_path.write_text(
        json.dumps({"task_1": "fastapi_15661", "task_2": "rich_3061"}),
        encoding="utf-8",
    )
    catalog = TaskCatalogService(
        task_id_map_path=map_path,
        tasks_jsonl_path=tmp_path / "missing_tasks.jsonl",
        snapshots_dir=tmp_path / "missing_snapshots",
    )
    items = catalog.list_tasks()
    assert [item.task_key for item in items] == ["task_1", "task_2"]
    assert items[0].instance_id == "fastapi_15661"
    assert items[0].repo == "fastapi/fastapi"
    assert items[0].has_local_snapshot is False
    assert len(catalog.list_tasks(repo="rich")) == 1


def test_fastapi_tasks_jobs_steps_and_llm_endpoints(tmp_path: Path, monkeypatch: Any) -> None:
    # Isolate env mutations from load_dotenv() inside RemoteLLMService during tests.
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:18999/v1")
    monkeypatch.setenv("TUNNEL_LOCAL_PORT", "18999")
    workspace = tmp_path / "sample_repo"
    workspace.mkdir()
    (workspace / "README.md").write_text("# Demo\nPortal verification\n", encoding="utf-8")

    map_path = tmp_path / "task_id_map.json"
    map_path.write_text(json.dumps({"task_1": "fastapi_15661"}), encoding="utf-8")

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "\n".join(
            [
                "LLM_BASE_URL=http://127.0.0.1:18999/v1",
                "LLM_MODEL=gemma-4-31b-it-qat-w4a16-ct",
                "TUNNEL_LOCAL_PORT=18999",
                "REMOTE_SSH_HOST=example.cluster",
                "REMOTE_SSH_USER=devuser",
                "REMOTE_PROJECT_DIR=/remote/developeragent",
                "VLLM_TMUX_SESSION=vllm_gemma4_31b",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    ssh_commands: list[list[str]] = []

    def fake_ssh_runner(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        ssh_commands.append(cmd)
        remote_cmd = cmd[-1]
        if "tmux has-session" in remote_cmd:
            return subprocess.CompletedProcess(
                cmd, 0, stdout="TMUX_UP\n0, 1024 MiB, 45000 MiB, 10%\n", stderr=""
            )
        if "start_vllm_31b.sh" in remote_cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="started tmux session\n", stderr="")
        if "stop_vllm_31b.sh" in remote_cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="stopped tmux session\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    store = JobDiskStore(tmp_path / "jobs")
    catalog = TaskCatalogService(
        task_id_map_path=map_path,
        tasks_jsonl_path=tmp_path / "tasks.jsonl",
        snapshots_dir=tmp_path / "snapshots",
    )
    bus = LiveEventBus()
    manager = JobManager(
        store=store,
        catalog=catalog,
        event_bus=bus,
        client_factory=_sample_two_step_llm,
        max_workers=1,
    )
    llm_service = RemoteLLMService(dotenv_path=dotenv_path, ssh_runner=fake_ssh_runner)
    app = create_app(
        job_manager=manager,
        catalog=catalog,
        llm_service=llm_service,
        frontend_dist_dir=tmp_path / "no_dist",
    )

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}

        tasks_res = client.get("/api/tasks")
        assert tasks_res.status_code == 200
        assert tasks_res.json()["total"] == 1

        create_res = client.post(
            "/api/jobs",
            json={
                "name": "Portal test job",
                "max_steps": 5,
                "mode": "native",
                "max_tool_calls_per_step": 6,
                "parallel_read_tools": False,
                "max_context_tokens": 131072,
                "max_output_tokens": 8192,
                "max_verification_nudges": 5,
                "verification_gate_min_remaining_steps": 2,
                "use_tunnel": False,
                "verify_tests": False,
                "tasks": [
                    {
                        "task_key": "custom_readme",
                        "problem_statement": "Inspect README.md",
                        "workspace_path": str(workspace),
                    }
                ],
            },
        )
        assert create_res.status_code == 201
        created = create_res.json()
        job_id = created["job_id"]
        task_folder = created["tasks"][0]["task_folder"]

        # Poll briefly until background thread finishes executing the two scripted steps.
        deadline = time.monotonic() + 5.0
        detail: dict[str, Any] = created
        while time.monotonic() < deadline:
            poll = client.get(f"/api/jobs/{job_id}")
            assert poll.status_code == 200
            detail = poll.json()
            if detail["status"] in {
                JobStatus.COMPLETED.value,
                JobStatus.FAILED.value,
                JobStatus.PARTIAL_FAILED.value,
            }:
                break
            time.sleep(0.05)

        assert detail["status"] == JobStatus.COMPLETED.value, detail
        assert detail["max_tool_calls_per_step"] == 6
        assert detail["parallel_read_tools"] is False
        assert detail["max_context_tokens"] == 131072
        assert detail["max_output_tokens"] == 8192
        assert detail["max_verification_nudges"] == 5
        assert detail["verification_gate_min_remaining_steps"] == 2
        assert detail["tasks"][0]["steps_count"] == 2
        assert (tmp_path / "jobs" / job_id / "job.json").is_file()
        assert (tmp_path / "jobs" / job_id / task_folder / "task.json").is_file()
        assert (tmp_path / "jobs" / job_id / task_folder / "step_0001.json").is_file()

        jobs_list = client.get("/api/jobs").json()
        assert jobs_list["total"] == 1

        steps_res = client.get(f"/api/jobs/{job_id}/tasks/{task_folder}/steps")
        assert steps_res.status_code == 200
        steps_payload = steps_res.json()
        assert steps_payload["total"] == 2
        assert steps_payload["items"][0]["tool_executions"][0]["tool_name"] == "read_file"

        step1_detail = client.get(f"/api/jobs/{job_id}/tasks/{task_folder}/steps/1").json()
        assert step1_detail["execution_mode"] == "single"
        assert "batch_duration_ms" in step1_detail
        assert step1_detail["prompt"]["messages"]
        assert step1_detail["memory_before"]["total_raw_turns"] == 0
        assert step1_detail["memory_after"]["total_raw_turns"] > 0
        assert step1_detail["tool_executions"][0]["tool_name"] == "read_file"

        # Verify remote LLM config round-trip on isolated dotenv file.
        cfg = client.get("/api/llm/config").json()
        assert cfg["remote_ssh_host"] == "example.cluster"
        cfg["llm_temperature"] = 0.25
        cfg["vllm_gpu_id"] = "0"
        cfg["vllm_max_model_len"] = 65536
        save_res = client.put("/api/llm/config", json=cfg)
        assert save_res.status_code == 200
        assert save_res.json()["llm_temperature"] == 0.25
        assert save_res.json()["vllm_max_model_len"] == 65536
        assert "LLM_TEMPERATURE=0.25" in dotenv_path.read_text(encoding="utf-8")

        status_res = client.get("/api/llm/status?probe_remote=true").json()
        assert status_res["remote_tmux_active"] is True
        assert "45000 MiB" in status_res["gpu_summary"]

        start_res = client.post("/api/llm/remote/start", json={"gpu_id": "0"}).json()
        assert start_res["ok"] is True
        assert any("start_vllm_31b.sh 0" in cmd[-1] for cmd in ssh_commands)
        assert any("VLLM_MAX_MODEL_LEN=65536" in cmd[-1] for cmd in ssh_commands)

        stop_res = client.post("/api/llm/remote/stop").json()
        assert stop_res["ok"] is True
        assert any("stop_vllm_31b.sh" in cmd[-1] for cmd in ssh_commands)

        # Verify model presets endpoint and dynamic script/context routing for Qwen4 vs Gemma4.
        presets_res = client.get("/api/llm/presets")
        assert presets_res.status_code == 200
        preset_ids = [p["model_id"] for p in presets_res.json()]
        assert "gemma-4-31b-it-qat-w4a16-ct" in preset_ids
        assert "qwen4-35b-a3b-awq-w4a16" in preset_ids

        ssh_commands.clear()
        qwen_start = client.post(
            "/api/llm/remote/start",
            json={"gpu_id": "0", "model_id": "qwen4-35b-a3b-awq-w4a16", "max_model_len": 131072},
        )
        assert qwen_start.status_code == 200
        assert qwen_start.json()["ok"] is True
        assert any("scripts/start_vllm_qwen4.sh 0" in cmd[-1] for cmd in ssh_commands)
        assert any("VLLM_MAX_MODEL_LEN=131072" in cmd[-1] for cmd in ssh_commands)
        assert any("VLLM_TMUX_SESSION=vllm_gemma4_31b" in cmd[-1] and "stop_vllm_31b.sh" in cmd[-1] for cmd in ssh_commands)
        updated_cfg = client.get("/api/llm/config").json()
        assert updated_cfg["llm_model"] == "qwen4-35b-a3b-awq-w4a16"
        assert updated_cfg["vllm_tmux_session"] == "vllm_qwen4_35b"
        assert updated_cfg["vllm_max_model_len"] == 131072
        assert updated_cfg["llm_max_context_tokens"] == 131072

        ssh_commands.clear()
        gemma_start = client.post(
            "/api/llm/remote/start",
            json={"model_id": "gemma-4-31b-it-qat-w4a16-ct", "max_model_len": 32768},
        )
        assert gemma_start.status_code == 200
        assert gemma_start.json()["ok"] is True
        assert any("scripts/start_vllm_31b.sh" in cmd[-1] for cmd in ssh_commands)
        assert any("VLLM_MAX_MODEL_LEN=32768" in cmd[-1] for cmd in ssh_commands)
        assert any("VLLM_TMUX_SESSION=vllm_qwen4_35b" in cmd[-1] and "stop_vllm_31b.sh" in cmd[-1] for cmd in ssh_commands)

        # Verify DELETE /api/jobs/{job_id} removes the job folder and traces from disk.
        del_res = client.delete(f"/api/jobs/{job_id}")
        assert del_res.status_code == 200
        assert del_res.json() == {"ok": True, "job_id": job_id}
        assert not (tmp_path / "jobs" / job_id).exists()
        assert client.get("/api/jobs").json()["total"] == 0
        assert client.delete(f"/api/jobs/{job_id}").status_code == 404

        # Verify POST /api/jobs/{job_id}/stop cancels a stale RUNNING job on disk so it can be deleted.
        stale_manifest = {
            "job_id": "job-stale-running",
            "name": "Stale job",
            "status": "RUNNING",
            "created_at": "2026-12-12T00:00:00+00:00",
            "started_at": "2026-12-12T00:00:01+00:00",
            "finished_at": None,
            "max_steps": 10,
            "mode": "native",
            "use_tunnel": False,
            "verify_tests": False,
            "tasks": [
                {
                    "task_folder": "t1",
                    "task_key": "t1",
                    "instance_id": "t1",
                    "repo": "custom",
                    "problem_statement": "hi",
                    "status": "PENDING",
                    "agent_status": "PENDING",
                    "steps_count": 0,
                    "token_totals": {},
                    "final_answer": "",
                    "failure_reason": None,
                    "generated_patch": "",
                    "verification": None,
                    "started_at": None,
                    "finished_at": None,
                }
            ],
        }
        (tmp_path / "jobs" / "job-stale-running").mkdir(parents=True)
        (tmp_path / "jobs" / "job-stale-running" / "job.json").write_text(
            json.dumps(stale_manifest), encoding="utf-8"
        )
        stop_job_res = client.post("/api/jobs/job-stale-running/stop")
        assert stop_job_res.status_code == 200
        assert stop_job_res.json()["status"] == "CANCELLED"
        assert stop_job_res.json()["tasks"][0]["agent_status"] == "CANCELLED"
        assert client.delete("/api/jobs/job-stale-running").status_code == 200


def test_openai_compatible_mode_persistence_status_and_payload(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_MODE", "remote_vllm")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:18999/v1")
    monkeypatch.setenv("LLM_API_KEY", "none")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o")

    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "LLM_BASE_URL=http://127.0.0.1:18999/v1\nLLM_MODEL=gpt-4o\n",
        encoding="utf-8",
    )

    ssh_calls: list[list[str]] = []

    def fail_if_ssh_called(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        ssh_calls.append(cmd)
        raise AssertionError("SSH should not be invoked in openai_compatible mode")

    llm_service = RemoteLLMService(dotenv_path=dotenv_path, ssh_runner=fail_if_ssh_called)
    app = create_app(llm_service=llm_service, frontend_dist_dir=tmp_path / "no_dist")

    with TestClient(app) as client:
        cfg = client.get("/api/llm/config").json()
        assert cfg["llm_mode"] == "remote_vllm"

        cfg["llm_mode"] = "openai_compatible"
        cfg["llm_base_url"] = "https://api.example.com/v1"
        cfg["llm_api_key"] = "sk-test-123"
        cfg["llm_model"] = "gpt-4o"

        saved = client.put("/api/llm/config", json=cfg)
        assert saved.status_code == 200
        saved_json = saved.json()
        assert saved_json["llm_mode"] == "openai_compatible"
        assert saved_json["llm_api_key"] == "sk-test-123"
        assert saved_json["llm_base_url"] == "https://api.example.com/v1"

        # Confirm persisted in .env and preserved on subsequent GET.
        env_text = dotenv_path.read_text(encoding="utf-8")
        assert "LLM_MODE=openai_compatible" in env_text
        assert "LLM_API_KEY=sk-test-123" in env_text
        assert client.get("/api/llm/config").json()["llm_mode"] == "openai_compatible"

        # Status check in openai_compatible mode skips SSH probing and reports configured base URL.
        status_res = client.get("/api/llm/status?probe_remote=true")
        assert status_res.status_code == 200
        status_json = status_res.json()
        assert status_json["llm_mode"] == "openai_compatible"
        assert status_json["llm_base_url"] == "https://api.example.com/v1"
        assert status_json["tunnel_running"] is False
        assert ssh_calls == []

    # Verify RemoteLLMClient omits vLLM-specific chat_template_kwargs in openai_compatible mode.
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    transport = httpx.MockTransport(handler)
    with RemoteLLMClient(
        LLMConfig(
            llm_mode="openai_compatible",
            base_url="https://api.example.com/v1",
            api_key="sk-test-123",
            model="gpt-4o",
            stream=False,
        ),
        transport=transport,
    ) as compat_client:
        compat_client.chat([{"role": "user", "content": "hi"}])

    with RemoteLLMClient(
        LLMConfig(
            llm_mode="remote_vllm",
            base_url="http://127.0.0.1:8002/v1",
            api_key="none",
            model="gemma-4-31b-it-qat-w4a16-ct",
            stream=False,
        ),
        transport=transport,
    ) as vllm_client:
        vllm_client.chat([{"role": "user", "content": "hi"}])

    assert "chat_template_kwargs" not in captured_payloads[0]
    assert "chat_template_kwargs" in captured_payloads[1]


def test_vllm_log_progress_parsing_and_remote_probe(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LLM_MODE", "remote_vllm")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:18999/v1")
    monkeypatch.setenv("TUNNEL_LOCAL_PORT", "18999")

    shard_log = (
        "INFO Starting to load model...\n"
        "Loading safetensors checkpoint shards:  50% Completed | 5/10 [00:20<00:20,  4.00s/it]\n"
    )
    p_shard = _parse_vllm_log_progress(shard_log, tmux_active=True, llm_reachable=False)
    assert p_shard.stage == "loading_weights"
    assert p_shard.percent == 42  # 10 + int(50 * 0.65)
    assert "5/10 shards loaded" in p_shard.detail
    assert "5 remaining" in p_shard.detail
    assert "00:20" in p_shard.eta

    kv_log = shard_log + "INFO Available KV cache memory: 12.40 GiB\n"
    p_kv = _parse_vllm_log_progress(kv_log, tmux_active=True, llm_reachable=False)
    assert p_kv.stage == "kv_cache"
    assert p_kv.percent == 80

    graph_log = kv_log + "Capturing CUDA graphs (mixed prefill-decode, PIECEWISE):  60% Completed | 6/10 [00:06<00:04, 1.00s/it]\n"
    p_graph = _parse_vllm_log_progress(graph_log, tmux_active=True, llm_reachable=False)
    assert p_graph.stage == "cuda_graphs"
    assert p_graph.percent == 91
    assert "6/10 graphs captured" in p_graph.detail

    err_log = "torch.OutOfMemoryError: CUDA out of memory.\n"
    p_err = _parse_vllm_log_progress(err_log, tmux_active=False, llm_reachable=False)
    assert p_err.stage == "error"
    assert "OutOfMemoryError" in p_err.detail

    p_ready = _parse_vllm_log_progress(graph_log, tmux_active=True, llm_reachable=True)
    assert p_ready.stage == "ready"
    assert p_ready.percent == 100

    watchdog_log = "[watchdog] Idle for 7205s (>= 7200s) without inference calls. Auto-stopping 'vllm_gemma4_31b'.\n"
    p_wd = _parse_vllm_log_progress(watchdog_log, tmux_active=False, llm_reachable=False)
    assert p_wd.stage == "idle"
    assert "auto-stopped" in p_wd.label.lower()
    assert "7205s" in p_wd.detail

    # Verify RemoteLLMService._probe_remote_host parses __GPU_START__ and __LOG_START__ markers.
    dotenv_path = tmp_path / ".env"
    dotenv_path.write_text(
        "LLM_BASE_URL=http://127.0.0.1:18999/v1\n"
        "TUNNEL_LOCAL_PORT=18999\n"
        "REMOTE_SSH_HOST=example.cluster\n"
        "REMOTE_SSH_USER=devuser\n"
        "REMOTE_PROJECT_DIR=/remote/developeragent\n",
        encoding="utf-8",
    )

    def marker_ssh_runner(cmd: list[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=(
                "TMUX_UP\n"
                "__GPU_START__\n"
                "7, 24000 MiB, 21000 MiB, 12%\n"
                "__LOG_START__\n"
                "Loading safetensors checkpoint shards:  50% Completed | 5/10 [00:20<00:20,  4.00s/it]\n"
            ),
            stderr="",
        )

    service = RemoteLLMService(dotenv_path=dotenv_path, ssh_runner=marker_ssh_runner)
    status = service.get_status(probe_remote_ssh=True)
    assert status.remote_tmux_active is True
    assert "24000 MiB" in status.gpu_summary
    assert len(status.gpus) == 1
    assert status.gpus[0].index == 7
    assert status.gpus[0].memory_used_mib == 24000
    assert status.gpus[0].memory_free_mib == 21000
    assert status.gpus[0].memory_total_mib == 45000
    assert status.gpus[0].utilization_pct == 12
    assert status.loading_progress is not None
    assert status.loading_progress.stage == "loading_weights"
    assert "5/10 shards loaded" in status.loading_progress.detail

    # Subsequent non-probing poll preserves cached remote probe instead of wiping to UNKNOWN.
    cached_status = service.get_status(probe_remote_ssh=False)
    assert cached_status.remote_tmux_active is True
    assert len(cached_status.gpus) == 1
    assert cached_status.loading_progress is not None
    assert cached_status.loading_progress.stage == "loading_weights"
    assert cached_status.error == "SSH tunnel port is closed — start the SSH tunnel first."

    # Stale "Application startup complete" log when tmux is dead must report stopped (idle), not 98% loading.
    stale_log = "INFO Application startup complete.\n"
    p_stale = _parse_vllm_log_progress(stale_log, tmux_active=False, llm_reachable=False)
    assert p_stale.stage == "idle"
    assert p_stale.percent == 0


def test_job_disk_store_save_patch_normalizes_and_confines(tmp_path: Path) -> None:
    store = JobDiskStore(tmp_path / "jobs")
    patch_path = store.save_patch("job-1", "task-alpha", "diff --git a/a.py b/a.py\r\n+print(1)")
    assert patch_path == (tmp_path / "jobs" / "job-1" / "task-alpha" / "patch.diff").resolve()
    assert patch_path.read_bytes() == b"diff --git a/a.py b/a.py\n+print(1)\n"

    empty_path = store.save_patch("job-1", "task-beta", "")
    assert empty_path.read_text(encoding="utf-8") == ""


def test_job_manager_mode_b_persists_patch_diff_and_json_fields(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from contextlib import contextmanager
    import src.jobs.executor as executor_mod
    from src.eval.models import VerificationResult
    from src.jobs.models import JobTaskInput
    from src.prompt.snapshot import EnvironmentSnapshot

    tasks_jsonl = tmp_path / "tasks.jsonl"
    tasks_jsonl.write_text(
        json.dumps(
            {
                "instance_id": "acme__demo-1",
                "repo": "acme/demo",
                "base_commit": "abc123",
                "problem_statement": "Fix demo bug.",
                "test_patch": "diff --git a/test_demo.py b/test_demo.py\n",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    map_path = tmp_path / "task_id_map.json"
    map_path.write_text(json.dumps({"task_1": "acme__demo-1"}), encoding="utf-8")

    fake_diff = "diff --git a/demo.py b/demo.py\n--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"

    class FakeWorkspaceMgr:
        def __init__(self, snapshots_dir: Path, use_docker: bool = True) -> None:
            assert use_docker is True

        @contextmanager
        def open_docker_workspace(self, eval_task: Any) -> Any:
            yield "fake-container-1"

        def build_docker_environment_snapshot(
            self, container_id: str, workspace_name: str
        ) -> EnvironmentSnapshot:
            return EnvironmentSnapshot(
                os_name="Linux",
                python_version="3.13.0",
                workspace_name=workspace_name,
                tree_text="  demo.py",
            )

        def capture_docker_git_diff(self, container_id: str) -> str:
            return fake_diff

        def verify_patch(self, eval_task: Any, agent_patch: str) -> VerificationResult:
            assert agent_patch == fake_diff
            return VerificationResult(
                passed=True,
                patch_applied=True,
                test_patch_applied=True,
                exit_code=0,
                output="1 passed",
            )

    monkeypatch.setattr(executor_mod, "TaskWorkspaceManager", FakeWorkspaceMgr)
    monkeypatch.setattr(
        executor_mod,
        "create_default_registry",
        lambda workspace, **kwargs: create_default_registry(tmp_path),
    )

    store = JobDiskStore(tmp_path / "jobs")
    catalog = TaskCatalogService(
        task_id_map_path=map_path,
        tasks_jsonl_path=tasks_jsonl,
        snapshots_dir=tmp_path / "snapshots",
    )
    manager = JobManager(
        store=store,
        catalog=catalog,
        client_factory=lambda: ScriptedLLM(
            [FakeLLMResponse(content="Fixed demo.py", finish_reason="stop")]
        ),
        max_workers=1,
    )
    manifest = manager.create_and_start_job(
        name="Patch diff test",
        task_inputs=[JobTaskInput(task_key="task_1")],
        max_steps=3,
        verify_tests=True,
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        loaded = store.load_job(manifest.job_id)
        if loaded is not None and loaded.status in {JobStatus.COMPLETED, JobStatus.FAILED}:
            break
        time.sleep(0.05)

    loaded = store.load_job(manifest.job_id)
    assert loaded is not None
    assert loaded.status == JobStatus.COMPLETED, loaded.tasks[0].failure_reason
    task_folder = loaded.tasks[0].task_folder
    tdir = store.task_dir(manifest.job_id, task_folder)

    patch_file = tdir / "patch.diff"
    assert patch_file.is_file()
    assert patch_file.read_text(encoding="utf-8") == fake_diff

    task_json = json.loads((tdir / "task.json").read_text(encoding="utf-8"))
    assert task_json["generated_patch"] == fake_diff
    job_json = json.loads((store.job_dir(manifest.job_id) / "job.json").read_text(encoding="utf-8"))
    assert job_json["tasks"][0]["generated_patch"] == fake_diff


def test_workspace_validation_patch_download_and_job_rerun_endpoints(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:18999/v1")
    workspace = tmp_path / "repo"
    workspace.mkdir()
    subprocess.run(["git", "init"], cwd=str(workspace), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(workspace), capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(workspace), capture_output=True, check=True)
    (workspace / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(workspace), capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(workspace), capture_output=True, check=True)
    # Create an unstaged edit so Mode A captures git diff cleanly.
    (workspace / "app.py").write_text("x = 2\n", encoding="utf-8")

    store = JobDiskStore(tmp_path / "jobs")
    catalog = TaskCatalogService(
        task_id_map_path=tmp_path / "missing_map.json",
        tasks_jsonl_path=tmp_path / "missing_tasks.jsonl",
        snapshots_dir=tmp_path / "missing_snaps",
    )
    manager = JobManager(
        store=store,
        catalog=catalog,
        client_factory=lambda: ScriptedLLM(
            [
                FakeLLMResponse(content="Done", finish_reason="stop"),
                FakeLLMResponse(content="Rerun done", finish_reason="stop"),
            ]
        ),
        max_workers=1,
    )
    app = create_app(
        job_manager=manager,
        catalog=catalog,
        llm_service=RemoteLLMService(dotenv_path=tmp_path / ".env"),
        frontend_dist_dir=tmp_path / "no_dist",
    )

    with TestClient(app) as client:
        val_ok = client.get("/api/tasks/validate-workspace", params={"path": str(workspace)}).json()
        assert val_ok["exists"] is True
        assert val_ok["is_dir"] is True
        assert val_ok["is_git_repo"] is True

        val_missing = client.get(
            "/api/tasks/validate-workspace",
            params={"path": str(tmp_path / "nope")},
        ).json()
        assert val_missing["exists"] is False

        create_res = client.post(
            "/api/jobs",
            json={
                "name": "Mode A diff job",
                "max_steps": 3,
                "shell_timeout_s": 45,
                "extra_system_instructions": "Be concise.",
                "tasks": [
                    {
                        "task_key": "local_1",
                        "problem_statement": "Check app.py",
                        "workspace_path": str(workspace),
                    }
                ],
            },
        )
        assert create_res.status_code == 201
        job_id = create_res.json()["job_id"]
        task_folder = create_res.json()["tasks"][0]["task_folder"]

        deadline = time.monotonic() + 5.0
        detail: dict[str, Any] = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/jobs/{job_id}").json()
            if detail["status"] in {"COMPLETED", "FAILED"}:
                break
            time.sleep(0.05)

        assert detail["status"] == "COMPLETED"
        assert detail["shell_timeout_s"] == 45
        assert detail["extra_system_instructions"] == "Be concise."
        assert "+x = 2" in detail["tasks"][0]["generated_patch"]

        patch_res = client.get(f"/api/jobs/{job_id}/tasks/{task_folder}/patch")
        assert patch_res.status_code == 200
        assert "+x = 2" in patch_res.text

        rerun_res = client.post(f"/api/jobs/{job_id}/rerun", json={"failed_only": False})
        assert rerun_res.status_code == 201
        rerun_id = rerun_res.json()["job_id"]
        assert rerun_id != job_id
        assert "(rerun)" in rerun_res.json()["name"]
        # Wait for rerun background task to finish before TestClient teardown.
        deadline2 = time.monotonic() + 5.0
        while time.monotonic() < deadline2:
            r_detail = client.get(f"/api/jobs/{rerun_id}").json()
            if r_detail["status"] in {"COMPLETED", "FAILED"}:
                break
            time.sleep(0.05)


def test_atomic_write_text_retries_permission_error_and_cleans_tmp(
    tmp_path: Path, monkeypatch: Any
) -> None:
    import os as _os
    from src.jobs.storage import atomic_write_text

    target = tmp_path / "job.json"
    target.write_text('{"status":"QUEUED"}', encoding="utf-8")
    real_replace = _os.replace
    attempts = 0

    def flaky_replace(src: Any, dst: Any) -> None:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError("simulated OneDrive lock")
        real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", flaky_replace)
    atomic_write_text(target, '{"status":"RUNNING"}\n')
    assert attempts == 3
    assert target.read_text(encoding="utf-8") == '{"status":"RUNNING"}\n'
    assert not list(tmp_path.glob("*.tmp"))


def test_is_llm_unavailable_reason_classification() -> None:
    from src.jobs.executor import is_llm_unavailable_reason

    assert is_llm_unavailable_reason("LLM call failed: RemoteLLMUnavailableError: Exhausted 4 attempts")
    assert is_llm_unavailable_reason("TunnelError: SSH tunnel exited early")
    assert is_llm_unavailable_reason("ConnectError: connection refused")
    assert not is_llm_unavailable_reason("LLM call failed after compaction: ContextOverflowError: max_model_len")
    assert not is_llm_unavailable_reason("Aborted after 3 consecutive parse errors: invalid JSON")
    assert not is_llm_unavailable_reason("pytest exited with 1")


def test_job_auto_pauses_on_llm_unavailable_and_resumes_same_job(tmp_path: Path) -> None:
    from src.llm import RemoteLLMUnavailableError

    workspace = tmp_path / "repo"
    workspace.mkdir()
    (workspace / "a.txt").write_text("hello\n", encoding="utf-8")

    # Phase 1: Task 1 succeeds, Task 2 hits RemoteLLMUnavailableError -> Task 3 stays PENDING, job PAUSED.
    phase = {"online": False}
    call_counter = {"n": 0}

    class FlakyEndpointLLM:
        def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> FakeLLMResponse:
            call_counter["n"] += 1
            if not phase["online"] and call_counter["n"] >= 2:
                raise RemoteLLMUnavailableError("Health check failed: connection refused")
            return FakeLLMResponse(content=f"Completed call {call_counter['n']}")

    store = JobDiskStore(tmp_path / "jobs")
    catalog = TaskCatalogService(
        task_id_map_path=tmp_path / "task_id_map.json",
        tasks_jsonl_path=tmp_path / "tasks.jsonl",
        snapshots_dir=tmp_path / "snapshots",
    )
    manager = JobManager(
        store=store,
        catalog=catalog,
        event_bus=LiveEventBus(),
        client_factory=FlakyEndpointLLM,
        max_workers=1,
    )
    app = create_app(
        job_manager=manager,
        catalog=catalog,
        llm_service=RemoteLLMService(dotenv_path=tmp_path / ".env"),
        frontend_dist_dir=tmp_path / "no_dist",
    )

    with TestClient(app) as client:
        create_res = client.post(
            "/api/jobs",
            json={
                "name": "Pause and resume test",
                "max_steps": 5,
                "mode": "native",
                "verify_tests": False,
                "tasks": [
                    {"task_key": "t1", "problem_statement": "First", "workspace_path": str(workspace)},
                    {"task_key": "t2", "problem_statement": "Second", "workspace_path": str(workspace)},
                    {"task_key": "t3", "problem_statement": "Third", "workspace_path": str(workspace)},
                ],
            },
        )
        assert create_res.status_code == 201
        job_id = create_res.json()["job_id"]
        t1_folder = create_res.json()["tasks"][0]["task_folder"]
        t2_folder = create_res.json()["tasks"][1]["task_folder"]

        deadline = time.monotonic() + 5.0
        detail: dict[str, Any] = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/jobs/{job_id}").json()
            if detail["status"] in {"PAUSED", "FAILED", "COMPLETED", "PARTIAL_FAILED"}:
                break
            time.sleep(0.05)

        assert detail["status"] == "PAUSED", detail
        assert detail["tasks"][0]["status"] == "COMPLETED"
        assert detail["tasks"][1]["status"] == "FAILED"
        assert detail["tasks"][1]["agent_status"] == "PAUSED"
        assert "LLM unavailable" in (detail["tasks"][1]["failure_reason"] or "")
        # Task 3 must NOT have started once the LLM became unavailable.
        assert detail["tasks"][2]["status"] == "PENDING"
        assert detail["tasks"][2]["steps_count"] == 0

        t1_step1_before = (tmp_path / "jobs" / job_id / t1_folder / "step_0001.json").read_text(encoding="utf-8")
        # Stale error step inside task 2 must be wiped when resuming task 2 in-place.
        assert (tmp_path / "jobs" / job_id / t2_folder / "step_0001.json").is_file()

        # Phase 2: bring LLM back online and resume the exact same job_id.
        phase["online"] = True
        resume_res = client.post(f"/api/jobs/{job_id}/resume")
        assert resume_res.status_code == 200
        assert resume_res.json()["job_id"] == job_id

        deadline2 = time.monotonic() + 5.0
        resumed_detail: dict[str, Any] = {}
        while time.monotonic() < deadline2:
            resumed_detail = client.get(f"/api/jobs/{job_id}").json()
            if resumed_detail["status"] in {"COMPLETED", "FAILED", "PAUSED", "PARTIAL_FAILED"}:
                break
            time.sleep(0.05)

        assert resumed_detail["status"] == "COMPLETED", resumed_detail
        assert all(t["status"] == "COMPLETED" for t in resumed_detail["tasks"])
        # Task 1 step trace must remain completely untouched (not re-executed).
        t1_step1_after = (tmp_path / "jobs" / job_id / t1_folder / "step_0001.json").read_text(encoding="utf-8")
        assert t1_step1_after == t1_step1_before
        # Resuming an already-completed job returns 400 (no incomplete tasks).
        already_done = client.post(f"/api/jobs/{job_id}/resume")
        assert already_done.status_code == 400
        # Total LLM calls: 1 (t1) + 1 failed (t2) + 1 resumed (t2) + 1 (t3) = 4.
        assert call_counter["n"] == 4


