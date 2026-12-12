import React, { useCallback, useEffect, useState } from "react";
import { apiClient } from "./api/client";
import { Sidebar } from "./components/Sidebar";
import type { CatalogTask, JobManifest, LLMStatusResponse, ViewKey } from "./types/api";
import { JobsView } from "./views/JobsView";
import { ObservabilityView } from "./views/ObservabilityView";
import { RemoteLLMView } from "./views/RemoteLLMView";
import { TaskLauncherView } from "./views/TaskLauncherView";

export const App: React.FC = () => {
  const [activeView, setActiveView] = useState<ViewKey>("tasks");
  const [tasks, setTasks] = useState<CatalogTask[]>([]);
  const [repos, setRepos] = useState<string[]>([]);
  const [jobs, setJobs] = useState<JobManifest[]>([]);
  const [jobsRoot, setJobsRoot] = useState<string>("jobs/");
  const [selectedJobId, setSelectedJobId] = useState<string>("");
  const [selectedTaskFolder, setSelectedTaskFolder] = useState<string>("");
  const [detailJobId, setDetailJobId] = useState<string | null>(null);
  const [llmStatus, setLlmStatus] = useState<LLMStatusResponse | null>(null);

  const refreshJobs = useCallback(async () => {
    try {
      const res = await apiClient.listJobs();
      setJobs(res.items);
      setJobsRoot(res.jobs_root);
    } catch {
      /* backend might still be starting */
    }
  }, []);

  const refreshLLMStatus = useCallback(async (probeRemote = false): Promise<LLMStatusResponse | null> => {
    try {
      const res = await apiClient.getLLMStatus(probeRemote);
      setLlmStatus(res);
      return res;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => {
    apiClient
      .listTasks()
      .then((res) => {
        setTasks(res.items);
        setRepos(res.repos);
      })
      .catch(() => {});
    refreshJobs();
    refreshLLMStatus(false);

    const jobTimer = setInterval(refreshJobs, 4000);
    return () => {
      clearInterval(jobTimer);
    };
  }, [refreshJobs, refreshLLMStatus]);

  useEffect(() => {
    // Pause background non-probing poll while on the LLM view so RemoteLLMView owns status polling cleanly.
    if (activeView === "llm") return;
    const llmTimer = setInterval(() => {
      void refreshLLMStatus(false);
    }, 12000);
    return () => clearInterval(llmTimer);
  }, [activeView, refreshLLMStatus]);

  const runningJobs = jobs.filter((j) => j.status === "RUNNING" || j.status === "QUEUED").length;

  return (
    <div className="app-shell">
      <Sidebar
        activeView={activeView}
        onSelectView={(view) => {
          if (view === "jobs") {
            setDetailJobId(null);
          }
          setActiveView(view);
        }}
        taskCount={tasks.length}
        jobCount={jobs.length}
        runningJobs={runningJobs}
        llmStatus={llmStatus}
      />

      <main className="main-stage">
        {activeView === "tasks" && (
          <TaskLauncherView
            tasks={tasks}
            repos={repos}
            llmStatus={llmStatus}
            onOpenLLMConfig={() => setActiveView("llm")}
            onJobCreated={(job) => {
              setJobs((prev) => [job, ...prev]);
              setSelectedJobId(job.job_id);
              setSelectedTaskFolder(job.tasks[0]?.task_folder ?? "");
              setActiveView("observability");
            }}
          />
        )}

        {activeView === "jobs" && (
          <JobsView
            jobs={jobs}
            jobsRoot={jobsRoot}
            selectedDetailJobId={detailJobId}
            onSelectDetailJob={setDetailJobId}
            onRefresh={refreshJobs}
            onJobCreated={(job) => {
              setJobs((prev) => [job, ...prev]);
              setSelectedJobId(job.job_id);
              setSelectedTaskFolder(job.tasks[0]?.task_folder ?? "");
              setActiveView("observability");
            }}
            onJobUpdated={(updated) => {
              setJobs((prev) => prev.map((j) => (j.job_id === updated.job_id ? updated : j)));
            }}
            onJobDeleted={(deletedId) => {
              setJobs((prev) => prev.filter((j) => j.job_id !== deletedId));
              if (detailJobId === deletedId) setDetailJobId(null);
              if (selectedJobId === deletedId) {
                setSelectedJobId("");
                setSelectedTaskFolder("");
              }
            }}
            onInspectTask={(jobId, taskFolder) => {
              setSelectedJobId(jobId);
              setSelectedTaskFolder(taskFolder);
              setActiveView("observability");
            }}
          />
        )}

        {activeView === "observability" && (
          <ObservabilityView
            jobs={jobs}
            selectedJobId={selectedJobId}
            selectedTaskFolder={selectedTaskFolder}
            onChangeSelection={(jobId, taskFolder) => {
              setSelectedJobId(jobId);
              setSelectedTaskFolder(taskFolder);
            }}
          />
        )}

        {activeView === "llm" && (
          <RemoteLLMView status={llmStatus} onStatusRefresh={refreshLLMStatus} />
        )}
      </main>
    </div>
  );
};
