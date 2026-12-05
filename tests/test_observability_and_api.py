"""Integration and unit tests for step observability, disk job persistence, and FastAPI portal."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.agent import AgentConfig, AgentStatus, ReactAgent
from src.api import RemoteLLMService, create_app
from src.jobs import JobDiskStore, JobManager, JobStatus, TaskCatalogService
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
        assert step1_detail["prompt"]["messages"]
        assert step1_detail["memory_before"]["total_raw_turns"] == 0
        assert step1_detail["memory_after"]["total_raw_turns"] > 0
        assert step1_detail["tool_executions"][0]["tool_name"] == "read_file"

        # Verify remote LLM config round-trip on isolated dotenv file.
        cfg = client.get("/api/llm/config").json()
        assert cfg["remote_ssh_host"] == "example.cluster"
        cfg["llm_temperature"] = 0.25
        cfg["vllm_gpu_id"] = "0"
        save_res = client.put("/api/llm/config", json=cfg)
        assert save_res.status_code == 200
        assert save_res.json()["llm_temperature"] == 0.25
        assert "LLM_TEMPERATURE=0.25" in dotenv_path.read_text(encoding="utf-8")

        status_res = client.get("/api/llm/status?probe_remote=true").json()
        assert status_res["remote_tmux_active"] is True
        assert "45000 MiB" in status_res["gpu_summary"]

        start_res = client.post("/api/llm/remote/start", json={"gpu_id": "0"}).json()
        assert start_res["ok"] is True
        assert any("start_vllm_31b.sh 0" in cmd[-1] for cmd in ssh_commands)

        stop_res = client.post("/api/llm/remote/stop").json()
        assert stop_res["ok"] is True
        assert any("stop_vllm_31b.sh" in cmd[-1] for cmd in ssh_commands)
