"""Disk-backed job management, task catalog, and background execution."""

from .catalog import TaskCatalogService, infer_repo_from_instance_id
from .executor import JobManager
from .git_info import AgentGitMetadata, capture_agent_git_metadata
from .models import (
    CatalogTask,
    JobManifest,
    JobStatus,
    JobTaskInput,
    TaskRunRecord,
    TaskRunStatus,
)
from .remote_service import RemoteJobService, RemoteServerConfig, RemoteSyncResult
from .storage import JobDiskStore, sanitize_segment

__all__ = [
    "AgentGitMetadata",
    "CatalogTask",
    "JobDiskStore",
    "JobManager",
    "JobManifest",
    "JobStatus",
    "JobTaskInput",
    "RemoteJobService",
    "RemoteServerConfig",
    "RemoteSyncResult",
    "TaskCatalogService",
    "TaskRunRecord",
    "TaskRunStatus",
    "capture_agent_git_metadata",
    "infer_repo_from_instance_id",
    "sanitize_segment",
]
