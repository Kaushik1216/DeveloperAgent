import React from "react";
import { StatusBadge } from "../components/StatusBadge";
import type { JobManifest } from "../types/api";

interface JobsViewProps {
  jobs: JobManifest[];
  jobsRoot: string;
  onRefresh: () => void;
  onInspectTask: (jobId: string, taskFolder: string) => void;
}

export const JobsView: React.FC<JobsViewProps> = ({
  jobs,
  jobsRoot,
  onRefresh,
  onInspectTask,
}) => {
  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Jobs &amp; Disk Folders</h1>
          <p className="page-subtitle">
            Each job writes a folder on disk (<code>{jobsRoot || "jobs/"}</code>) with per-task subfolders and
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
        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          {jobs.map((job) => (
            <div key={job.job_id} className="glass-card">
              <div className="row-between" style={{ marginBottom: "0.75rem" }}>
                <div>
                  <div className="row-gap">
                    <strong style={{ fontSize: "1.02rem" }}>{job.name}</strong>
                    <StatusBadge status={job.status} />
                  </div>
                  <div className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: "0.2rem" }}>
                    jobs/{job.job_id}/ &middot; mode={job.mode} &middot; max_steps={job.max_steps} &middot;{" "}
                    {new Date(job.created_at).toLocaleString()}
                  </div>
                </div>
                <span className="nav-pill">{job.tasks.length} task folder(s)</span>
              </div>

              <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
                {job.tasks.map((task) => (
                  <div key={task.task_folder} className="glass-subcard row-between">
                    <div>
                      <div className="row-gap">
                        <span className="mono" style={{ color: "var(--accent)", fontWeight: 700 }}>
                          {task.task_key}
                        </span>
                        <span className="mono" style={{ fontSize: "0.8rem" }}>
                          {task.instance_id}
                        </span>
                        <StatusBadge status={task.status} />
                        <span className="nav-pill">{task.steps_count} steps</span>
                        {task.token_totals?.total_tokens ? (
                          <span className="nav-pill">{task.token_totals.total_tokens} tok</span>
                        ) : null}
                      </div>
                      <div className="mono" style={{ fontSize: "0.74rem", color: "var(--text-muted)", marginTop: "0.2rem" }}>
                        folder: jobs/{job.job_id}/{task.task_folder}/
                      </div>
                      {task.failure_reason && (
                        <div style={{ fontSize: "0.78rem", color: "var(--rose)", marginTop: "0.25rem" }}>
                          {task.failure_reason}
                        </div>
                      )}
                    </div>

                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => onInspectTask(job.job_id, task.task_folder)}
                    >
                      Inspect Steps &rarr;
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
