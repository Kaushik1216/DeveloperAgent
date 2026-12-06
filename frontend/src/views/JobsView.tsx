import React from "react";
import { StatusBadge } from "../components/StatusBadge";
import type { JobManifest } from "../types/api";

interface JobsViewProps {
  jobs: JobManifest[];
  jobsRoot: string;
  selectedDetailJobId: string | null;
  onSelectDetailJob: (jobId: string | null) => void;
  onRefresh: () => void;
  onInspectTask: (jobId: string, taskFolder: string) => void;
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
  onInspectTask,
}) => {
  const detailJob = selectedDetailJobId
    ? jobs.find((j) => j.job_id === selectedDetailJobId) ?? null
    : null;

  if (detailJob) {
    const stats = summarizeJob(detailJob);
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
            </div>
            <p className="page-subtitle" style={{ marginTop: "0.3rem" }}>
              mode={detailJob.mode} &middot; max_steps={detailJob.max_steps} &middot; verify_tests=
              {detailJob.verify_tests ? "on" : "off"} &middot;{" "}
              {new Date(detailJob.created_at).toLocaleString()}
            </p>
          </div>
          <button type="button" className="btn" onClick={onRefresh}>
            Refresh Job
          </button>
        </div>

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
                <span className="nav-pill">{stats.totalTokens} total tok</span>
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
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem" }}>
          {detailJob.tasks.map((task) => (
            <div key={task.task_folder} className="glass-card row-between">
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
                  {task.token_totals?.total_tokens ? (
                    <span className="nav-pill">{task.token_totals.total_tokens} tok</span>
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

              <button
                type="button"
                className="btn btn-primary"
                onClick={() => onInspectTask(detailJob.job_id, task.task_folder)}
              >
                Inspect Steps &rarr;
              </button>
            </div>
          ))}
        </div>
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
        <button type="button" className="btn" onClick={onRefresh}>
          Refresh Jobs
        </button>
      </div>

      {jobs.length === 0 ? (
        <div className="glass-card">
          <div style={{ color: "var(--text-muted)" }}>
            No jobs found on disk yet. Select tasks in <strong>Tasks &amp; Job Builder</strong> to launch one.
          </div>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
          {jobs.map((job) => {
            const stats = summarizeJob(job);
            return (
              <div key={job.job_id} className="glass-card row-between">
                <div style={{ minWidth: 0, flex: 1, paddingRight: "1rem" }}>
                  <div className="row-gap" style={{ flexWrap: "wrap" }}>
                    <strong style={{ fontSize: "1.04rem" }}>{job.name}</strong>
                    <StatusBadge status={job.status} />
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
                    {stats.totalTokens > 0 && (
                      <span className="nav-pill">{stats.totalTokens} tok</span>
                    )}
                  </div>
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: "0.3rem" }}>
                    jobs/{job.job_id}/ &middot; mode={job.mode} &middot; max_steps={job.max_steps} &middot;{" "}
                    {new Date(job.created_at).toLocaleString()}
                  </div>
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => onSelectDetailJob(job.job_id)}
                >
                  See Job &rarr;
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
