"""Unit tests for remote job launch, git commit provenance, trace sync, and error handling."""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.jobs.catalog import TaskCatalogService
from src.jobs.executor import JobManager
from src.jobs.git_info import capture_agent_git_metadata
from src.jobs.models import JobManifest, JobStatus, JobTaskInput, TaskRunRecord, TaskRunStatus
from src.jobs.remote_service import RemoteJobService, RemoteServerConfig
from src.jobs.storage import JobDiskStore
from src.observability.sink import LiveEventBus


def _make_tar_gz(job_id: str, files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_path, content in files.items():
            raw = content.encode("utf-8")
            info = tarfile.TarInfo(name=f"{job_id}/{rel_path}")
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    return buf.getvalue()


def _cfg() -> RemoteServerConfig:
    return RemoteServerConfig(
        host="10.0.0.5",
        user="tester",
        project_dir="/scratch/devagent",
        python_bin="/scratch/devagent/.venv/bin/python",
    )


def test_capture_agent_git_metadata_reads_current_repo() -> None:
    meta = capture_agent_git_metadata()
    assert len(meta.commit) == 40
    assert meta.branch != ""
    assert meta.dirty is not None


def test_remote_job_launch_syncs_main_and_records_commit(tmp_path: Path) -> None:
    store = JobDiskStore(tmp_path / "jobs")
    bus = LiveEventBus()
    catalog = TaskCatalogService(
        task_id_map_path=tmp_path / "missing_map.json",
        tasks_jsonl_path=tmp_path / "missing_tasks.jsonl",
        snapshots_dir=tmp_path / "missing_snaps",
    )
    commands_seen: list[str] = []

    def fake_ssh(cmd: list[str], timeout_s: float, input_bytes: bytes | None) -> subprocess.CompletedProcess[bytes]:
        remote_cmd = cmd[-1]
        commands_seen.append(remote_cmd)
        if "git fetch origin main" in remote_cmd:
            out = (
                "__COMMIT__=1111111111111111111111111111111111111111\n"
                "__BRANCH__=main\n"
                "__DIRTY__=false\n"
            )
            return subprocess.CompletedProcess(cmd, 0, out.encode("utf-8"), b"")
        if "setup_remote_docker.sh" in remote_cmd or "setup_remote_venv.sh" in remote_cmd:
            return subprocess.CompletedProcess(cmd, 0, b"Ready", b"")
        if "remote_runner" in remote_cmd:
            return subprocess.CompletedProcess(cmd, 0, b"__PID__=4242\n", b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    svc = RemoteJobService(
        store=store,
        catalog=catalog,
        event_bus=bus,
        config_provider=_cfg,
        ssh_runner=fake_ssh,
        start_poller=False,
    )
    manifest = svc.launch_remote_job(
        name="Remote Qwen Test",
        task_inputs=[JobTaskInput(task_key="task_1", instance_id="fastapi_15661", repo="fastapi/fastapi")],
        git_ref="main",
        model_name="qwen4-35b-a3b-awq-w4a16",
        auto_sync_traces=True,
    )
    assert manifest.execution_target == "remote"
    assert manifest.execution_backend == "venv"
    assert manifest.requested_git_ref == "main"
    assert manifest.model_name == "qwen4-35b-a3b-awq-w4a16"
    assert manifest.auto_sync_traces is True

    # Wait briefly for background bootstrap thread to finish.
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        loaded = store.load_job(manifest.job_id)
        if loaded and loaded.status == JobStatus.RUNNING:
            break
        time.sleep(0.05)

    loaded = store.load_job(manifest.job_id)
    assert loaded is not None
    assert loaded.status == JobStatus.RUNNING
    assert loaded.agent_commit == "1111111111111111111111111111111111111111"
    assert loaded.agent_branch == "main"
    assert loaded.agent_dirty is False
    assert loaded.remote_pid == 4242
    assert any("git fetch origin main" in c and "git checkout -B main origin/main" in c for c in commands_seen)
    assert any("setup_remote_venv.sh" in c for c in commands_seen)
    assert any("--backend venv" in c and "--sandbox-python" in c for c in commands_seen)
    assert any("--model qwen4-35b-a3b-awq-w4a16" in c for c in commands_seen)


def test_remote_job_rejects_unsafe_git_ref(tmp_path: Path) -> None:
    svc = RemoteJobService(
        store=JobDiskStore(tmp_path / "jobs"),
        catalog=TaskCatalogService(
            task_id_map_path=tmp_path / "missing.json",
            tasks_jsonl_path=tmp_path / "missing.jsonl",
            snapshots_dir=tmp_path / "missing",
        ),
        event_bus=LiveEventBus(),
        config_provider=_cfg,
        start_poller=False,
    )
    with pytest.raises(ValueError, match="Invalid git ref"):
        svc.launch_remote_job(
            name="Bad ref",
            task_inputs=[JobTaskInput(task_key="task_1")],
            git_ref="main; rm -rf /",
        )


def test_remote_trace_sync_preserves_local_traces_on_error(tmp_path: Path) -> None:
    store = JobDiskStore(tmp_path / "jobs")
    bus = LiveEventBus()
    catalog = TaskCatalogService(
        task_id_map_path=tmp_path / "missing.json",
        tasks_jsonl_path=tmp_path / "missing.jsonl",
        snapshots_dir=tmp_path / "missing",
    )
    job_id = "job-20261230-120000-abc123"
    tdir = store.task_dir(job_id, "task_1__fastapi_15661")
    tdir.mkdir(parents=True, exist_ok=True)

    remote_manifest = JobManifest(
        job_id=job_id,
        name="Remote Job",
        status=JobStatus.RUNNING,
        execution_target="remote",
        agent_commit="abcdef0123456789abcdef0123456789abcdef01",
        agent_branch="main",
        model_name="qwen4-35b-a3b-awq-w4a16",
        tasks=[
            TaskRunRecord(
                task_folder="task_1__fastapi_15661",
                task_key="task_1",
                instance_id="fastapi_15661",
                repo="fastapi/fastapi",
                problem_statement="Fix bug",
                status=TaskRunStatus.RUNNING,
                steps_count=1,
            )
        ],
    )
    archive = _make_tar_gz(
        job_id,
        {
            "job.json": json.dumps(remote_manifest.to_dict()),
            "task_1__fastapi_15661/task.json": json.dumps(remote_manifest.tasks[0].to_dict()),
            "task_1__fastapi_15661/step_0001.json": json.dumps({"step_index": 1, "action_kind": "tool_calls"}),
        },
    )

    fail_mode = {"fail": False}

    def fake_ssh(cmd: list[str], timeout_s: float, input_bytes: bytes | None) -> subprocess.CompletedProcess[bytes]:
        if fail_mode["fail"]:
            return subprocess.CompletedProcess(cmd, 255, b"", b"ssh: connect to host timed out")
        return subprocess.CompletedProcess(cmd, 0, archive, b"")

    svc = RemoteJobService(
        store=store,
        catalog=catalog,
        event_bus=bus,
        config_provider=_cfg,
        ssh_runner=fake_ssh,
        start_poller=False,
    )

    # First sync succeeds and imports remote traces locally.
    ok_res = svc.sync_job_traces(job_id)
    assert ok_res.ok is True
    assert ok_res.synced_steps == 1
    assert store.load_step(job_id, "task_1__fastapi_15661", 1) == {
        "step_index": 1,
        "action_kind": "tool_calls",
    }

    # Enable auto-sync flag locally and simulate VPN drop during next sync.
    svc.set_auto_sync(job_id, True)
    fail_mode["fail"] = True
    err_res = svc.sync_job_traces(job_id)
    assert err_res.ok is False
    assert "timed out" in (err_res.error or "")
    # Existing local step trace must remain completely intact!
    assert err_res.synced_steps == 1
    assert store.load_step(job_id, "task_1__fastapi_15661", 1) is not None
    after_err = store.load_job(job_id)
    assert after_err is not None
    assert after_err.sync_status == "stale"
    assert after_err.auto_sync_traces is True
    assert "timed out" in (after_err.sync_error or "")

    # Recovery sync clears error and preserves local auto_sync_traces flag.
    fail_mode["fail"] = False
    rec_res = svc.sync_job_traces(job_id)
    assert rec_res.ok is True
    recovered = store.load_job(job_id)
    assert recovered is not None
    assert recovered.sync_status == "synced"
    assert recovered.sync_error is None
    assert recovered.auto_sync_traces is True


def test_remote_jobs_api_endpoints(tmp_path: Path) -> None:
    store = JobDiskStore(tmp_path / "jobs")
    bus = LiveEventBus()
    catalog = TaskCatalogService(
        task_id_map_path=tmp_path / "missing.json",
        tasks_jsonl_path=tmp_path / "missing.jsonl",
        snapshots_dir=tmp_path / "missing",
    )
    manager = JobManager(store=store, catalog=catalog, event_bus=bus)

    def fake_ssh(cmd: list[str], timeout_s: float, input_bytes: bytes | None) -> subprocess.CompletedProcess[bytes]:
        rcmd = cmd[-1]
        if rcmd.endswith(" -"):
            items: list[dict[str, Any]] = [
                {
                    "job_id": "job-remote-1",
                    "name": "Remote Scan Job",
                    "status": "COMPLETED",
                    "created_at": "2026-12-30T10:00:00+00:00",
                    "agent_commit": "2222222222222222222222222222222222222222",
                    "model_name": "qwen4-35b-a3b-awq-w4a16",
                    "tasks_count": 1,
                    "remote_steps_count": 5,
                    "remote_job_dir": "/scratch/devagent/jobs/job-remote-1",
                }
            ]
            return subprocess.CompletedProcess(cmd, 0, json.dumps(items).encode("utf-8"), b"")
        if "tar -C" in rcmd:
            return subprocess.CompletedProcess(cmd, 255, b"", b"connection reset")
        if "setup_remote_docker.sh" in rcmd:
            return subprocess.CompletedProcess(cmd, 0, b"Docker ready", b"")
        if "setup_remote_venv.sh" in rcmd:
            return subprocess.CompletedProcess(cmd, 0, b"Ready: .venv_sandbox/bin/python", b"")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    remote_svc = RemoteJobService(
        store=store,
        catalog=catalog,
        event_bus=bus,
        config_provider=_cfg,
        ssh_runner=fake_ssh,
        start_poller=False,
    )
    app = create_app(
        job_manager=manager,
        remote_job_service=remote_svc,
        catalog=catalog,
        frontend_dist_dir=tmp_path / "no_dist",
    )
    with TestClient(app) as client:
        listed = client.get("/api/jobs/remote/list").json()
        assert listed["ok"] is True
        assert listed["items"][0]["job_id"] == "job-remote-1"
        assert listed["items"][0]["exists_locally"] is False

        sync_fail = client.post("/api/jobs/job-remote-1/sync").json()
        assert sync_fail["ok"] is False
        assert "connection reset" in sync_fail["error"]

        docker_res = client.post("/api/jobs/remote/setup-docker", json={"rebuild": False}).json()
        assert docker_res["ok"] is True

        venv_res = client.post("/api/jobs/remote/setup-venv", json={"rebuild": False}).json()
        assert venv_res["ok"] is True


def test_job_manager_venv_backend_cross_verifies_with_git_diff(tmp_path: Path) -> None:
    from dataclasses import dataclass, field

    snapshots = tmp_path / "snapshots"
    repo_dir = snapshots / "acme__calc"
    repo_dir.mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Tester"], cwd=str(repo_dir), check=True)
    (repo_dir / "calc.py").write_text("def mul(a, b):\n    return a + b\n", encoding="utf-8")
    (repo_dir / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_basic():\n    assert mul(1, 0) == 1\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    base_commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(repo_dir), check=True, capture_output=True, text=True
    ).stdout.strip()

    # Build ground-truth test_patch cleanly.
    (repo_dir / "test_calc.py").write_text(
        "from calc import mul\n\ndef test_basic():\n    assert mul(3, 4) == 12\n",
        encoding="utf-8",
    )
    test_patch = subprocess.run(
        ["git", "diff"], cwd=str(repo_dir), check=True, capture_output=True, text=True
    ).stdout
    subprocess.run(["git", "checkout", "--", "test_calc.py"], cwd=str(repo_dir), check=True)

    tasks_jsonl = tmp_path / "tasks.jsonl"
    tasks_jsonl.write_text(
        json.dumps(
            {
                "instance_id": "acme__calc-1",
                "repo": "acme/calc",
                "base_commit": base_commit,
                "problem_statement": "Fix mul(a, b) to multiply.",
                "test_patch": test_patch,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    id_map = tmp_path / "task_id_map.json"
    id_map.write_text(json.dumps({"task_1": "acme__calc-1"}), encoding="utf-8")

    @dataclass
    class FakeCall:
        id: str
        name: str
        arguments_raw: str
        arguments: dict[str, Any] | None = None
        parse_error: str | None = None

    @dataclass
    class FakeResp:
        content: str = ""
        reasoning_content: str | None = None
        tool_calls: list[FakeCall] = field(default_factory=list)
        finish_reason: str = "stop"
        usage: dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
        latency_ms: float = 1.0
        ttft_ms: float | None = 1.0

    class EditLLM:
        def chat(self, messages: list[dict[str, Any]], **_: Any) -> FakeResp:
            if not any(m.get("role") == "tool" for m in messages):
                return FakeResp(
                    tool_calls=[
                        FakeCall(
                            "c1",
                            "edit_file",
                            "{}",
                            {"path": "calc.py", "old_str": "return a + b", "new_str": "return a * b"},
                        )
                    ]
                )
            return FakeResp(content="Fixed mul().")

    store = JobDiskStore(tmp_path / "jobs")
    catalog = TaskCatalogService(
        task_id_map_path=id_map,
        tasks_jsonl_path=tasks_jsonl,
        snapshots_dir=snapshots,
    )
    mgr = JobManager(store=store, catalog=catalog, client_factory=EditLLM)
    manifest = mgr.create_and_start_job(
        name="Venv Shared Test",
        task_inputs=[JobTaskInput(task_key="task_1")],
        execution_backend="venv",
        verify_tests=True,
    )
    deadline = time.monotonic() + 15.0
    final_job = None
    while time.monotonic() < deadline:
        loaded = store.load_job(manifest.job_id)
        if loaded and loaded.status in {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.PARTIAL_FAILED}:
            final_job = loaded
            break
        time.sleep(0.1)

    mgr.shutdown()
    assert final_job is not None
    assert final_job.execution_backend == "venv"
    assert final_job.status == JobStatus.COMPLETED
    task = final_job.tasks[0]
    assert task.verification is not None
    assert task.verification["passed"] is True
    assert "return a * b" in task.generated_patch
    assert "__pycache__" not in task.generated_patch
    assert ".pytest_cache" not in task.generated_patch
    # Original snapshot must stay untouched.
    assert "return a + b" in (repo_dir / "calc.py").read_text(encoding="utf-8")
