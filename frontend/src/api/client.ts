import type {
  CatalogTask,
  CreateJobPayload,
  JobManifest,
  LLMConfigDTO,
  LLMStatusResponse,
  RemoteControlResult,
  RemoteDockerSetupResponse,
  RemoteJobsListResponse,
  RemoteModelPreset,
  RemoteSyncAllResponse,
  RemoteSyncResult,
  StepTraceEvent,
  WorkspaceValidationResponse,
} from "../types/api";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`HTTP ${resp.status}: ${text}`);
  }
  return (await resp.json()) as T;
}

export const apiClient = {
  listTasks(params?: { q?: string; repo?: string }): Promise<{
    total: number;
    repos: string[];
    items: CatalogTask[];
  }> {
    const qs = new URLSearchParams();
    if (params?.q) qs.set("q", params.q);
    if (params?.repo) qs.set("repo", params.repo);
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    return requestJson(`/api/tasks${suffix}`);
  },

  validateWorkspace(path: string): Promise<WorkspaceValidationResponse> {
    return requestJson(`/api/tasks/validate-workspace?path=${encodeURIComponent(path)}`);
  },

  createJob(payload: CreateJobPayload): Promise<JobManifest> {
    return requestJson("/api/jobs", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  listJobs(): Promise<{ jobs_root: string; total: number; items: JobManifest[] }> {
    return requestJson("/api/jobs");
  },

  getJob(jobId: string): Promise<JobManifest> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`);
  },

  stopJob(jobId: string): Promise<JobManifest> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/stop`, {
      method: "POST",
    });
  },

  resumeJob(jobId: string): Promise<JobManifest> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/resume`, {
      method: "POST",
    });
  },

  rerunJob(jobId: string, failedOnly = false): Promise<JobManifest> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/rerun`, {
      method: "POST",
      body: JSON.stringify({ failed_only: failedOnly }),
    });
  },

  listRemoteJobs(): Promise<RemoteJobsListResponse> {
    return requestJson("/api/jobs/remote/list");
  },

  syncJobTraces(jobId: string): Promise<RemoteSyncResult> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/sync`, {
      method: "POST",
    });
  },

  syncAllRemoteJobs(): Promise<RemoteSyncAllResponse> {
    return requestJson("/api/jobs/remote/sync-all", {
      method: "POST",
    });
  },

  setJobAutoSync(jobId: string, enabled: boolean): Promise<JobManifest> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/auto-sync`, {
      method: "POST",
      body: JSON.stringify({ enabled }),
    });
  },

  setupRemoteDocker(rebuild = false): Promise<RemoteDockerSetupResponse> {
    return requestJson("/api/jobs/remote/setup-docker", {
      method: "POST",
      body: JSON.stringify({ rebuild }),
    });
  },

  setupRemoteVenv(rebuild = false): Promise<RemoteDockerSetupResponse> {
    return requestJson("/api/jobs/remote/setup-venv", {
      method: "POST",
      body: JSON.stringify({ rebuild }),
    });
  },

  getPatchDownloadUrl(jobId: string, taskFolder: string): string {
    return `/api/jobs/${encodeURIComponent(jobId)}/tasks/${encodeURIComponent(taskFolder)}/patch`;
  },

  deleteJob(jobId: string): Promise<{ ok: boolean; job_id: string }> {
    return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
    });
  },

  listTaskSteps(
    jobId: string,
    taskFolder: string
  ): Promise<{ job_id: string; task_folder: string; task_dir: string; total: number; items: StepTraceEvent[] }> {
    return requestJson(
      `/api/jobs/${encodeURIComponent(jobId)}/tasks/${encodeURIComponent(taskFolder)}/steps`
    );
  },

  getLLMConfig(): Promise<LLMConfigDTO> {
    return requestJson("/api/llm/config");
  },

  updateLLMConfig(cfg: LLMConfigDTO): Promise<LLMConfigDTO> {
    return requestJson("/api/llm/config", {
      method: "PUT",
      body: JSON.stringify(cfg),
    });
  },

  getLLMStatus(probeRemote = false): Promise<LLMStatusResponse> {
    return requestJson(`/api/llm/status?probe_remote=${probeRemote ? "true" : "false"}`);
  },

  startTunnel(): Promise<RemoteControlResult> {
    return requestJson("/api/llm/tunnel/start", { method: "POST" });
  },

  stopTunnel(): Promise<RemoteControlResult> {
    return requestJson("/api/llm/tunnel/stop", { method: "POST" });
  },

  getRemoteModelPresets(): Promise<RemoteModelPreset[]> {
    return requestJson("/api/llm/presets");
  },

  startRemoteVLLM(
    gpuId?: string,
    opts?: { modelId?: string; maxModelLen?: number }
  ): Promise<RemoteControlResult> {
    return requestJson("/api/llm/remote/start", {
      method: "POST",
      body: JSON.stringify({
        gpu_id: gpuId || null,
        model_id: opts?.modelId || null,
        max_model_len: opts?.maxModelLen ?? null,
      }),
    });
  },

  stopRemoteVLLM(): Promise<RemoteControlResult> {
    return requestJson("/api/llm/remote/stop", { method: "POST" });
  },
};

export function subscribeJobStream(
  jobId: string,
  handlers: {
    onStep?: (step: StepTraceEvent) => void;
    onJobStatus?: (job: JobManifest) => void;
    onTaskStatus?: (task: unknown) => void;
    onError?: () => void;
  }
): () => void {
  const es = new EventSource(`/api/jobs/${encodeURIComponent(jobId)}/stream`);
  es.addEventListener("step", (ev) => {
    try {
      handlers.onStep?.(JSON.parse((ev as MessageEvent).data) as StepTraceEvent);
    } catch {
      /* ignore malformed frame */
    }
  });
  es.addEventListener("job_status", (ev) => {
    try {
      handlers.onJobStatus?.(JSON.parse((ev as MessageEvent).data) as JobManifest);
    } catch {
      /* ignore */
    }
  });
  es.addEventListener("task_status", (ev) => {
    try {
      handlers.onTaskStatus?.(JSON.parse((ev as MessageEvent).data));
    } catch {
      /* ignore */
    }
  });
  es.onerror = () => {
    handlers.onError?.();
  };
  return () => es.close();
}
