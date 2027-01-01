import React, { useMemo, useState } from "react";
import { apiClient } from "../api/client";
import { CopyButton } from "../components/CopyButton";
import { PatchDiffViewer } from "../components/PatchDiffViewer";
import { StatusBadge } from "../components/StatusBadge";
import type { JobManifest, RemoteJobSummary } from "../types/api";

interface JobsViewProps {
  jobs: JobManifest[];
  jobsRoot: string;
  selectedDetailJobId: string | null;
  onSelectDetailJob: (jobId: string | null) => void;
  onRefresh: () => void;
  onJobCreated: (job: JobManifest) => void;
  onJobUpdated: (job: JobManifest) => void;
  onJobDeleted: (jobId: string) => void;
  onInspectTask: (jobId: string, taskFolder: string) => void;
}

type StatusFilter = "ALL" | "ACTIVE" | "PAUSED" | "COMPLETED" | "FAILED" | "CANCELLED";
type TargetFilter = "ALL" | "LOCAL" | "REMOTE";

function shortCommit(sha?: string): string {
  return sha ? sha.slice(0, 7) : "";
}

function syncBadgeColor(status?: string): string {
  if (status === "synced") return "var(--emerald)";
  if (status === "syncing") return "var(--accent)";
  if (status === "stale") return "var(--amber)";
  if (status === "error") return "var(--rose)";
  return "var(--text-muted)";
}

function formatTokenCap(val: number | null | undefined, envFallback?: number): string {
  const n = val ?? envFallback;
  if (!n) return "env";
  const label = n >= 1024 && n % 1024 === 0 ? `${n / 1024}K` : String(n);
  return val == null ? `env(${label})` : label;
}

function formatDuration(startIso: string | null, endIso: string | null): string | null {
  if (!startIso) return null;
  const startMs = Date.parse(startIso);
  if (Number.isNaN(startMs)) return null;
  const endMs = endIso ? Date.parse(endIso) : Date.now();
  if (Number.isNaN(endMs) || endMs < startMs) return null;
  const sec = Math.round((endMs - startMs) / 1000);
  if (sec < 60) return `${sec}s`;
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return `${mins}m ${rem}s`;
}

function canResumeJob(job: JobManifest): boolean {
  if (!["PAUSED", "CANCELLED", "FAILED", "PARTIAL_FAILED"].includes(job.status)) {
    return false;
  }
  return job.tasks.some((t) => t.status !== "COMPLETED");
}

function summarizeJob(job: JobManifest) {
  let completed = 0;
  let failed = 0;
  let running = 0;
  let pending = 0;
  let totalSteps = 0;
  let totalTokens = 0;

  for (const t of job.tasks) {
    if (t.status === "COMPLETED") completed += 1;
    else if (t.status === "FAILED") failed += 1;
    else if (t.status === "RUNNING") running += 1;
    else pending += 1;
    totalSteps += t.steps_count || 0;
    totalTokens += t.token_totals?.total_tokens || 0;
  }

  return { completed, failed, running, pending, totalSteps, totalTokens };
}

export const JobsView: React.FC<JobsViewProps> = ({
  jobs,
  jobsRoot,
  selectedDetailJobId,
  onSelectDetailJob,
  onRefresh,
  onJobCreated,
  onJobUpdated,
  onJobDeleted,
  onInspectTask,
}) => {
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState<StatusFilter>("ALL");
  const [targetFilter, setTargetFilter] = useState<TargetFilter>("ALL");
  const [stoppingJobId, setStoppingJobId] = useState<string | null>(null);
  const [resumingJobId, setResumingJobId] = useState<string | null>(null);
  const [rerunningJobId, setRerunningJobId] = useState<string | null>(null);
  const [deletingJobId, setDeletingJobId] = useState<string | null>(null);
  const [syncingJobId, setSyncingJobId] = useState<string | null>(null);
  const [syncingAll, setSyncingAll] = useState(false);
  const [scanningRemote, setScanningRemote] = useState(false);
  const [remoteScanResult, setRemoteScanResult] = useState<{
    open: boolean;
    ok: boolean;
    host: string;
    error: string | null;
    items: RemoteJobSummary[];
  } | null>(null);
  const [confirmDeleteJob, setConfirmDeleteJob] = useState<JobManifest | null>(null);
  const [expandedTaskOutputs, setExpandedTaskOutputs] = useState<Record<string, boolean>>({});
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);

  const filteredJobs = useMemo(() => {
    const q = search.trim().toLowerCase();
    return jobs.filter((job) => {
      const isRemote = job.execution_target === "remote";
      if (targetFilter === "LOCAL" && isRemote) return false;
      if (targetFilter === "REMOTE" && !isRemote) return false;
      if (statusFilter === "ACTIVE" && job.status !== "RUNNING" && job.status !== "QUEUED") {
        return false;
      }
      if (statusFilter === "PAUSED" && job.status !== "PAUSED") return false;
      if (statusFilter === "COMPLETED" && job.status !== "COMPLETED") return false;
      if (
        statusFilter === "FAILED" &&
        job.status !== "FAILED" &&
        job.status !== "PARTIAL_FAILED"
      ) {
        return false;
      }
      if (statusFilter === "CANCELLED" && job.status !== "CANCELLED") return false;
      if (!q) return true;
      const haystack = [
        job.job_id,
        job.name,
        job.agent_commit || "",
        job.model_name || "",
        job.agent_framework || "zero_framework",
        job.execution_target || "local",
        ...job.tasks.flatMap((t) => [t.task_key, t.instance_id, t.repo]),
      ]
        .join(" ")
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [jobs, search, statusFilter, targetFilter]);

  const handleSyncJob = async (jobId: string) => {
    setSyncingJobId(jobId);
    setActionError(null);
    setActionNotice(null);
    try {
      const res = await apiClient.syncJobTraces(jobId);
      if (res.job) {
        onJobUpdated(res.job);
      }
      if (res.ok) {
        setActionNotice(res.message || `Synced traces for ${jobId}.`);
        onRefresh();
      } else {
        setActionError(res.error || `Failed to sync traces for ${jobId}.`);
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSyncingJobId(null);
    }
  };

  const handleToggleAutoSync = async (job: JobManifest) => {
    setActionError(null);
    try {
      const updated = await apiClient.setJobAutoSync(job.job_id, !job.auto_sync_traces);
      onJobUpdated(updated);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleScanRemote = async () => {
    setScanningRemote(true);
    setActionError(null);
    try {
      const res = await apiClient.listRemoteJobs();
      setRemoteScanResult({
        open: true,
        ok: res.ok,
        host: res.remote_host,
        error: res.error,
        items: res.items,
      });
    } catch (err) {
      setRemoteScanResult({
        open: true,
        ok: false,
        host: "",
        error: err instanceof Error ? err.message : String(err),
        items: [],
      });
    } finally {
      setScanningRemote(false);
    }
  };

  const handleSyncAllRemote = async () => {
    setSyncingAll(true);
    setActionError(null);
    setActionNotice(null);
    try {
      const res = await apiClient.syncAllRemoteJobs();
      onRefresh();
      if (res.ok) {
        setActionNotice(`Synced ${res.synced} remote job(s) into local jobs/.`);
      } else {
        setActionError(
          res.error || `Synced ${res.synced}, failed ${res.failed} remote job(s).`
        );
      }
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setSyncingAll(false);
    }
  };

  const handleStopJob = async (jobId: string) => {
    setStoppingJobId(jobId);
    setActionError(null);
    try {
      const updated = await apiClient.stopJob(jobId);
      onJobUpdated(updated);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setStoppingJobId(null);
    }
  };

  const handleResumeJob = async (jobId: string) => {
    setResumingJobId(jobId);
    setActionError(null);
    setActionNotice(null);
    try {
      const updated = await apiClient.resumeJob(jobId);
      onJobUpdated(updated);
      const incomplete = updated.tasks.filter((t) => t.status !== "COMPLETED").length;
      setActionNotice(
        `Resumed job ${jobId} in-place (${incomplete} incomplete task(s) queued; completed tasks kept).`
      );
      onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setResumingJobId(null);
    }
  };

  const handleRerunJob = async (jobId: string, failedOnly: boolean) => {
    setRerunningJobId(jobId);
    setActionError(null);
    try {
      const created = await apiClient.rerunJob(jobId, failedOnly);
      onJobCreated(created);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    } finally {
      setRerunningJobId(null);
    }
  };

  const handleConfirmDelete = async () => {
    if (!confirmDeleteJob) return;
    const jobId = confirmDeleteJob.job_id;
    setDeletingJobId(jobId);
    setActionError(null);
    try {
      await apiClient.deleteJob(jobId);
      setConfirmDeleteJob(null);
      onJobDeleted(jobId);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
      setConfirmDeleteJob(null);
    } finally {
      setDeletingJobId(null);
    }
  };

  const confirmModal = confirmDeleteJob ? (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="confirm-delete-title"
      onClick={() => {
        if (!deletingJobId) setConfirmDeleteJob(null);
      }}
    >
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <h3 id="confirm-delete-title" style={{ margin: "0 0 0.5rem", fontSize: "1.08rem" }}>
          Delete Job &amp; Local Data?
        </h3>
        <p style={{ margin: "0 0 0.65rem", fontSize: "0.86rem", color: "var(--text-muted)", lineHeight: 1.45 }}>
          This will permanently delete <strong>{confirmDeleteJob.name}</strong> and all trace files inside{" "}
          <code className="mono">jobs/{confirmDeleteJob.job_id}/</code> from disk.
        </p>
        <div className="row-gap" style={{ justifyContent: "flex-end", marginTop: "1rem" }}>
          <button
            type="button"
            className="btn"
            disabled={Boolean(deletingJobId)}
            onClick={() => setConfirmDeleteJob(null)}
          >
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-danger"
            disabled={Boolean(deletingJobId)}
            onClick={() => void handleConfirmDelete()}
          >
            {deletingJobId ? "Deleting…" : "OK"}
          </button>
        </div>
      </div>
    </div>
  ) : null;

  const detailJob = selectedDetailJobId
    ? jobs.find((j) => j.job_id === selectedDetailJobId) ?? null
    : null;

  if (detailJob) {
    const stats = summarizeJob(detailJob);
    const total = detailJob.tasks.length;
    const doneCount = stats.completed + stats.failed;
    const progressPct = total > 0 ? Math.round((doneCount / total) * 100) : 0;
    const duration = formatDuration(detailJob.started_at, detailJob.finished_at);

    return (
      <div>
        <div className="page-header">
          <div>
            <div className="row-gap" style={{ marginBottom: "0.35rem" }}>
              <button
                type="button"
                className="btn"
                onClick={() => onSelectDetailJob(null)}
              >
                &larr; Back to Jobs
              </button>
              <span className="mono" style={{ fontSize: "0.78rem", color: "var(--text-muted)" }}>
                jobs/{detailJob.job_id}/
              </span>
            </div>
            <div className="row-gap">
              <h1 className="page-title" style={{ margin: 0 }}>{detailJob.name}</h1>
              <StatusBadge status={detailJob.status} />
              <span
                className="badge"
                style={{
                  border: "1px solid var(--glass-border)",
                  color: detailJob.execution_target === "remote" ? "var(--accent)" : "var(--emerald)",
                }}
              >
                {detailJob.execution_target === "remote" ? "REMOTE" : "LOCAL"}
              </span>
              {detailJob.execution_backend && (
                <span className="nav-pill mono">backend: {detailJob.execution_backend}</span>
              )}
              <span
                className="nav-pill mono"
                style={{
                  color:
                    detailJob.agent_framework === "langchain" ? "var(--accent)" : undefined,
                }}
              >
                agent: {detailJob.agent_framework || "zero_framework"}
              </span>
              {detailJob.agent_commit && (
                <span className="nav-pill mono" title={`agent commit: ${detailJob.agent_commit}`}>
                  commit: {shortCommit(detailJob.agent_commit)}
                  {detailJob.agent_dirty ? "*" : ""}
                </span>
              )}
              {detailJob.model_name && (
                <span className="nav-pill mono">{detailJob.model_name}</span>
              )}
              {detailJob.execution_target === "remote" && detailJob.sync_status && (
                <span
                  className="nav-pill mono"
                  style={{ color: syncBadgeColor(detailJob.sync_status) }}
                >
                  sync: {detailJob.sync_status}
                </span>
              )}
            </div>
            <p className="page-subtitle" style={{ marginTop: "0.3rem" }}>
              mode={detailJob.mode} &middot; max_steps={detailJob.max_steps} &middot; max_ctx=
              {formatTokenCap(detailJob.max_context_tokens)} &middot; max_out=
              {formatTokenCap(detailJob.max_output_tokens)} &middot; verify_tests=
              {detailJob.verify_tests ? "on" : "off"}
              {detailJob.requested_git_ref ? ` · ref=${detailJob.requested_git_ref}` : ""}
              {detailJob.remote_host ? ` · host=${detailJob.remote_host}` : ""}
              {detailJob.last_synced_at
                ? ` · synced=${new Date(detailJob.last_synced_at).toLocaleTimeString()}`
                : ""}
              {duration ? ` · duration=${duration}` : ""} &middot;{" "}
              {new Date(detailJob.created_at).toLocaleString()}
            </p>
          </div>
          <div className="row-gap" style={{ flexWrap: "wrap" }}>
            {detailJob.execution_target === "remote" && (
              <>
                <button
                  type="button"
                  className="btn"
                  disabled={syncingJobId === detailJob.job_id}
                  onClick={() => void handleSyncJob(detailJob.job_id)}
                >
                  {syncingJobId === detailJob.job_id ? "Syncing…" : "Fetch / Sync Traces"}
                </button>
                <button
                  type="button"
                  className={`pill-btn ${detailJob.auto_sync_traces ? "active" : ""}`}
                  onClick={() => void handleToggleAutoSync(detailJob)}
                >
                  Auto-sync: {detailJob.auto_sync_traces ? "ON" : "OFF"}
                </button>
              </>
            )}
            <button type="button" className="btn" onClick={onRefresh}>
              Refresh
            </button>
            {canResumeJob(detailJob) && (
              <button
                type="button"
                className="btn btn-primary"
                disabled={resumingJobId === detailJob.job_id}
                title="Resume and restart incomplete tasks in this exact same job"
                onClick={() => void handleResumeJob(detailJob.job_id)}
              >
                {resumingJobId === detailJob.job_id ? "Resuming…" : "Resume Job"}
              </button>
            )}
            <button
              type="button"
              className="btn"
              disabled={rerunningJobId === detailJob.job_id}
              onClick={() => void handleRerunJob(detailJob.job_id, false)}
            >
              {rerunningJobId === detailJob.job_id ? "Launching…" : "Rerun All"}
            </button>
            {stats.failed > 0 && (
              <button
                type="button"
                className="btn btn-primary"
                disabled={rerunningJobId === detailJob.job_id}
                onClick={() => void handleRerunJob(detailJob.job_id, true)}
              >
                Retry {stats.failed} Failed
              </button>
            )}
            {(detailJob.status === "RUNNING" || detailJob.status === "QUEUED") && (
              <button
                type="button"
                className="btn btn-danger"
                disabled={stoppingJobId === detailJob.job_id}
                onClick={() => void handleStopJob(detailJob.job_id)}
              >
                {stoppingJobId === detailJob.job_id ? "Stopping…" : "Stop Job"}
              </button>
            )}
            <button
              type="button"
              className="btn btn-danger"
              disabled={
                deletingJobId === detailJob.job_id ||
                detailJob.status === "RUNNING" ||
                detailJob.status === "QUEUED"
              }
              onClick={() => setConfirmDeleteJob(detailJob)}
            >
              {deletingJobId === detailJob.job_id ? "Deleting…" : "Delete Job"}
            </button>
          </div>
        </div>

        {actionError && (
          <div className="alert-banner" style={{ borderColor: "rgba(251,113,133,0.45)", color: "#fda4af" }}>
            {actionError}
          </div>
        )}
        {actionNotice && (
          <div className="alert-banner" style={{ borderColor: "rgba(52,211,153,0.45)", color: "#6ee7b7" }}>
            {actionNotice}
          </div>
        )}
        {detailJob.execution_target === "remote" && detailJob.sync_error && (
          <div
            className="alert-banner row-between"
            style={{ borderColor: "rgba(251,191,36,0.45)", color: "#fde68a" }}
          >
            <span>
              <strong>Remote Sync Warning:</strong> {detailJob.sync_error}{" "}
              (previously fetched local traces remain available below).
            </span>
            <button
              type="button"
              className="pill-btn"
              disabled={syncingJobId === detailJob.job_id}
              onClick={() => void handleSyncJob(detailJob.job_id)}
            >
              Retry Sync
            </button>
          </div>
        )}

        <div className="glass-card" style={{ marginBottom: "1rem" }}>
          <div className="row-between">
            <div className="row-gap" style={{ flexWrap: "wrap" }}>
              <span className="nav-pill">{detailJob.tasks.length} task(s)</span>
              {stats.completed > 0 && (
                <span className="nav-pill" style={{ color: "var(--emerald)" }}>
                  {stats.completed} completed
                </span>
              )}
              {stats.running > 0 && (
                <span className="nav-pill" style={{ color: "var(--accent)" }}>
                  {stats.running} running
                </span>
              )}
              {stats.pending > 0 && (
                <span className="nav-pill" style={{ color: "var(--amber)" }}>
                  {stats.pending} pending
                </span>
              )}
              {stats.failed > 0 && (
                <span className="nav-pill" style={{ color: "var(--rose)" }}>
                  {stats.failed} failed
                </span>
              )}
              <span className="nav-pill">{stats.totalSteps} total steps</span>
              {stats.totalTokens > 0 && (
                <span className="nav-pill">{stats.totalTokens.toLocaleString()} total tok</span>
              )}
            </div>
            <span className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
              {detailJob.finished_at
                ? `Finished ${new Date(detailJob.finished_at).toLocaleString()}`
                : detailJob.started_at
                  ? `Started ${new Date(detailJob.started_at).toLocaleString()}`
                  : "Queued"}
            </span>
          </div>
          {total > 1 && (
            <div className="progress-track" style={{ marginTop: "0.65rem" }} title={`${progressPct}% tasks finished`}>
              <div
                className={`progress-fill ${stats.failed === 0 && doneCount === total ? "ready" : ""}`}
                style={{ width: `${progressPct}%` }}
              />
            </div>
          )}
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem" }}>
          {detailJob.tasks.map((task) => {
            const taskDur = formatDuration(task.started_at, task.finished_at);
            const showOut = Boolean(expandedTaskOutputs[task.task_folder]);
            const hasExtraDetails = Boolean(task.final_answer || task.verification?.output);
            return (
              <div key={task.task_folder} className="glass-card">
                <div className="row-between">
                  <div style={{ minWidth: 0, flex: 1, paddingRight: "1rem" }}>
                    <div className="row-gap" style={{ flexWrap: "wrap" }}>
                      <span className="mono" style={{ color: "var(--accent)", fontWeight: 700 }}>
                        {task.task_key}
                      </span>
                      <span className="mono" style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                        {task.instance_id}
                      </span>
                      {task.repo && (
                        <span className="nav-pill mono" style={{ fontSize: "0.72rem" }}>
                          {task.repo}
                        </span>
                      )}
                      <StatusBadge status={task.status} />
                      <span className="nav-pill">{task.steps_count} steps</span>
                      {taskDur && <span className="nav-pill">{taskDur}</span>}
                      {task.token_totals?.total_tokens ? (
                        <span className="nav-pill">{task.token_totals.total_tokens.toLocaleString()} tok</span>
                      ) : null}
                      {task.verification ? (
                        <span
                          className="nav-pill"
                          style={{ color: task.verification.passed ? "var(--emerald)" : "var(--rose)" }}
                        >
                          tests: {task.verification.passed ? "passed" : "failed"}
                        </span>
                      ) : null}
                    </div>
                    <div className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)", marginTop: "0.28rem" }}>
                      folder: jobs/{detailJob.job_id}/{task.task_folder}/
                    </div>
                    {task.failure_reason && (
                      <div style={{ fontSize: "0.78rem", color: "var(--rose)", marginTop: "0.3rem", wordBreak: "break-word" }}>
                        {task.failure_reason}
                      </div>
                    )}
                  </div>

                  <div className="row-gap">
                    {hasExtraDetails && (
                      <button
                        type="button"
                        className="pill-btn"
                        onClick={() =>
                          setExpandedTaskOutputs((prev) => ({
                            ...prev,
                            [task.task_folder]: !prev[task.task_folder],
                          }))
                        }
                      >
                        {showOut ? "Hide Answer & Tests" : "Answer & Tests"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => onInspectTask(detailJob.job_id, task.task_folder)}
                    >
                      Inspect Steps &rarr;
                    </button>
                  </div>
                </div>

                {showOut && (
                  <div style={{ marginTop: "0.75rem", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
                    {task.final_answer && (
                      <div className="glass-subcard">
                        <div className="row-between" style={{ marginBottom: "0.3rem" }}>
                          <span className="field-label" style={{ marginBottom: 0 }}>Agent Final Answer</span>
                          <CopyButton text={task.final_answer} />
                        </div>
                        <pre className="code-block" style={{ maxHeight: "240px" }}>
                          {task.final_answer}
                        </pre>
                      </div>
                    )}
                    {task.verification?.output && (
                      <div className="glass-subcard">
                        <div className="row-between" style={{ marginBottom: "0.3rem" }}>
                          <span
                            className="field-label"
                            style={{
                              marginBottom: 0,
                              color: task.verification.passed ? "var(--emerald)" : "var(--rose)",
                            }}
                          >
                            Pytest Verification Output (exit_code={task.verification.exit_code ?? "n/a"})
                          </span>
                          <CopyButton text={task.verification.output} />
                        </div>
                        <pre className="code-block" style={{ maxHeight: "260px" }}>
                          {task.verification.output}
                        </pre>
                      </div>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {detailJob.tasks.map((task, idx) => (
          <PatchDiffViewer
            key={`diff-${task.task_folder}`}
            patch={task.generated_patch}
            taskStatus={task.status}
            taskLabel={`${task.task_key} · ${task.instance_id}`}
            failureReason={task.failure_reason}
            downloadUrl={
              task.generated_patch.trim()
                ? apiClient.getPatchDownloadUrl(detailJob.job_id, task.task_folder)
                : undefined
            }
            defaultExpanded={idx === 0 || detailJob.tasks.length === 1}
          />
        ))}
        {confirmModal}
      </div>
    );
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Jobs &amp; Disk Folders</h1>
          <p className="page-subtitle">
            Each job writes a folder on disk (<code>{jobsRoot || "jobs/"}</code>) with per-task subfolders and{" "}
            <code>step_XXXX.json</code> traces.
          </p>
        </div>
        <div className="row-gap">
          <button
            type="button"
            className="btn"
            disabled={scanningRemote}
            onClick={() => void handleScanRemote()}
          >
            {scanningRemote ? "Scanning Remote…" : "Scan Remote Jobs"}
          </button>
          <button
            type="button"
            className="btn"
            disabled={syncingAll}
            onClick={() => void handleSyncAllRemote()}
          >
            {syncingAll ? "Syncing All…" : "Sync All Remote"}
          </button>
          <button type="button" className="btn" onClick={onRefresh}>
            Refresh Jobs
          </button>
        </div>
      </div>

      {actionError && (
        <div className="alert-banner" style={{ borderColor: "rgba(251,113,133,0.45)", color: "#fda4af" }}>
          {actionError}
        </div>
      )}
      {actionNotice && (
        <div className="alert-banner" style={{ borderColor: "rgba(52,211,153,0.45)", color: "#6ee7b7" }}>
          {actionNotice}
        </div>
      )}

      {remoteScanResult?.open && (
        <div className="glass-card" style={{ marginBottom: "1rem" }}>
          <div className="row-between" style={{ marginBottom: "0.55rem" }}>
            <strong>
              Remote Server Jobs{" "}
              {remoteScanResult.host ? (
                <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                  ({remoteScanResult.host})
                </span>
              ) : null}
            </strong>
            <button
              type="button"
              className="pill-btn"
              onClick={() => setRemoteScanResult(null)}
            >
              Close
            </button>
          </div>
          {!remoteScanResult.ok ? (
            <div style={{ fontSize: "0.82rem", color: "var(--rose)" }}>
              Could not list remote jobs: {remoteScanResult.error}
            </div>
          ) : remoteScanResult.items.length === 0 ? (
            <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
              No jobs found on the remote server yet.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
              {remoteScanResult.items.map((rj) => (
                <div key={rj.job_id} className="glass-subcard row-between">
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="row-gap" style={{ flexWrap: "wrap" }}>
                      <strong className="mono">{rj.name}</strong>
                      <StatusBadge status={rj.status} />
                      <span className="nav-pill mono">{rj.remote_steps_count} remote steps</span>
                      {rj.exists_locally ? (
                        <span className="nav-pill mono" style={{ color: "var(--emerald)" }}>
                          local: {rj.local_steps_count} steps
                        </span>
                      ) : (
                        <span className="nav-pill mono" style={{ color: "var(--amber)" }}>
                          not fetched yet
                        </span>
                      )}
                      {rj.agent_commit && (
                        <span className="nav-pill mono">commit: {shortCommit(rj.agent_commit)}</span>
                      )}
                      {rj.model_name && <span className="nav-pill mono">{rj.model_name}</span>}
                    </div>
                    <div className="mono" style={{ fontSize: "0.73rem", color: "var(--text-muted)", marginTop: "0.2rem" }}>
                      {rj.remote_job_dir}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={syncingJobId === rj.job_id}
                    onClick={() => void handleSyncJob(rj.job_id)}
                  >
                    {syncingJobId === rj.job_id
                      ? "Fetching…"
                      : rj.exists_locally
                        ? "Sync Traces"
                        : "Import & Fetch"}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {jobs.length > 0 && (
        <div className="glass-card" style={{ marginBottom: "1rem" }}>
          <div className="row-between" style={{ flexWrap: "wrap", gap: "0.55rem" }}>
            <div style={{ flex: "1 1 260px" }}>
              <input
                className="input-glass"
                placeholder="Search jobs by name, job_id, commit, model, task, or repo..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <div className="row-gap" style={{ flexWrap: "wrap" }}>
              {(["ALL", "LOCAL", "REMOTE"] as TargetFilter[]).map((tf) => (
                <button
                  key={tf}
                  type="button"
                  className={`pill-btn ${targetFilter === tf ? "active" : ""}`}
                  onClick={() => setTargetFilter(tf)}
                >
                  {tf}
                </button>
              ))}
              <span style={{ color: "var(--glass-border)" }}>|</span>
              {(["ALL", "ACTIVE", "PAUSED", "COMPLETED", "FAILED", "CANCELLED"] as StatusFilter[]).map((st) => (
                <button
                  key={st}
                  type="button"
                  className={`pill-btn ${statusFilter === st ? "active" : ""}`}
                  onClick={() => setStatusFilter(st)}
                >
                  {st}
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {jobs.length === 0 ? (
        <div className="glass-card">
          <div style={{ color: "var(--text-muted)" }}>
            No jobs found on disk yet. Select tasks in <strong>Tasks &amp; Job Builder</strong> to launch one.
          </div>
        </div>
      ) : filteredJobs.length === 0 ? (
        <div className="glass-card">
          <div style={{ color: "var(--text-muted)" }}>
            No jobs match the current search or status filter.
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
          {filteredJobs.map((job) => {
            const stats = summarizeJob(job);
            const dur = formatDuration(job.started_at, job.finished_at);
            return (
              <div key={job.job_id} className="glass-card row-between">
                <div style={{ minWidth: 0, flex: 1, paddingRight: "1rem" }}>
                  <div className="row-gap" style={{ flexWrap: "wrap" }}>
                    <strong style={{ fontSize: "1.04rem" }}>{job.name}</strong>
                    <StatusBadge status={job.status} />
                    <span
                      className="badge"
                      style={{
                        border: "1px solid var(--glass-border)",
                        color: job.execution_target === "remote" ? "var(--accent)" : "var(--emerald)",
                      }}
                    >
                      {job.execution_target === "remote" ? "REMOTE" : "LOCAL"}
                    </span>
                    {job.execution_backend === "venv" && (
                      <span className="nav-pill mono">venv</span>
                    )}
                    {job.agent_framework === "langchain" && (
                      <span className="nav-pill mono" style={{ color: "var(--accent)" }}>
                        langchain
                      </span>
                    )}
                    {job.agent_commit && (
                      <span className="nav-pill mono" title={`agent commit: ${job.agent_commit}`}>
                        commit: {shortCommit(job.agent_commit)}
                        {job.agent_dirty ? "*" : ""}
                      </span>
                    )}
                    {job.model_name && (
                      <span className="nav-pill mono">{job.model_name}</span>
                    )}
                    {job.execution_target === "remote" && job.sync_status && (
                      <span
                        className="nav-pill mono"
                        style={{ color: syncBadgeColor(job.sync_status) }}
                      >
                        sync: {job.sync_status}
                      </span>
                    )}
                    <span className="nav-pill">{job.tasks.length} task(s)</span>
                    {stats.completed > 0 && (
                      <span className="nav-pill" style={{ color: "var(--emerald)" }}>
                        {stats.completed} passed
                      </span>
                    )}
                    {stats.running > 0 && (
                      <span className="nav-pill" style={{ color: "var(--accent)" }}>
                        {stats.running} running
                      </span>
                    )}
                    {stats.failed > 0 && (
                      <span className="nav-pill" style={{ color: "var(--rose)" }}>
                        {stats.failed} failed
                      </span>
                    )}
                    <span className="nav-pill">{stats.totalSteps} steps</span>
                    {dur && <span className="nav-pill">{dur}</span>}
                    {stats.totalTokens > 0 && (
                      <span className="nav-pill">{stats.totalTokens.toLocaleString()} tok</span>
                    )}
                  </div>
                  {job.execution_target === "remote" && job.sync_error && (
                    <div style={{ fontSize: "0.76rem", color: "var(--amber)", marginTop: "0.28rem" }}>
                      Sync warning: {job.sync_error}
                    </div>
                  )}
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: "0.3rem" }}>
                    jobs/{job.job_id}/ &middot; mode={job.mode} &middot; max_steps={job.max_steps} &middot; max_ctx=
                    {formatTokenCap(job.max_context_tokens)} &middot; max_out=
                    {formatTokenCap(job.max_output_tokens)} &middot;{" "}
                    {new Date(job.created_at).toLocaleString()}
                  </div>
                </div>

                <div className="row-gap" style={{ flexWrap: "wrap" }}>
                  {job.execution_target === "remote" && (
                    <button
                      type="button"
                      className="btn"
                      disabled={syncingJobId === job.job_id}
                      title="Fetch latest traces from remote server into local jobs/"
                      onClick={() => void handleSyncJob(job.job_id)}
                    >
                      {syncingJobId === job.job_id ? "Syncing…" : "Sync Traces"}
                    </button>
                  )}
                  {(job.status === "RUNNING" || job.status === "QUEUED") && (
                    <button
                      type="button"
                      className="btn btn-danger"
                      disabled={stoppingJobId === job.job_id}
                      title="Stop running or queued job"
                      onClick={() => void handleStopJob(job.job_id)}
                    >
                      {stoppingJobId === job.job_id ? "Stopping…" : "Stop"}
                    </button>
                  )}
                  {canResumeJob(job) && (
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={resumingJobId === job.job_id}
                      title="Resume and restart incomplete tasks inside this same job folder"
                      onClick={() => void handleResumeJob(job.job_id)}
                    >
                      {resumingJobId === job.job_id ? "Resuming…" : "Resume"}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn"
                    disabled={rerunningJobId === job.job_id}
                    title="Clone and rerun this job"
                    onClick={() => void handleRerunJob(job.job_id, false)}
                  >
                    {rerunningJobId === job.job_id ? "Launching…" : "Rerun"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-danger"
                    disabled={
                      deletingJobId === job.job_id ||
                      job.status === "RUNNING" ||
                      job.status === "QUEUED"
                    }
                    title={
                      job.status === "RUNNING" || job.status === "QUEUED"
                        ? "Stop the job before deleting"
                        : "Delete job and all disk data"
                    }
                    onClick={() => setConfirmDeleteJob(job)}
                  >
                    {deletingJobId === job.job_id ? "Deleting…" : "Delete"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => onSelectDetailJob(job.job_id)}
                  >
                    See Job &rarr;
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
      {confirmModal}
    </div>
  );
};
