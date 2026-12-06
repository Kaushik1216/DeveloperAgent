import React, { useMemo, useState } from "react";
import { apiClient } from "../api/client";
import type { CatalogTask, JobManifest, LLMMode, TaskSelectionItem } from "../types/api";

interface TaskLauncherViewProps {
  tasks: CatalogTask[];
  repos: string[];
  llmMode?: LLMMode;
  onJobCreated: (job: JobManifest) => void;
}

export const TaskLauncherView: React.FC<TaskLauncherViewProps> = ({
  tasks,
  repos,
  llmMode = "remote_vllm",
  onJobCreated,
}) => {
  const [search, setSearch] = useState("");
  const [repoFilter, setRepoFilter] = useState<string>("");
  const [selectedKeys, setSelectedKeys] = useState<string[]>([]);
  const [customTasks, setCustomTasks] = useState<TaskSelectionItem[]>([]);

  // Custom local workspace task inputs
  const [customKey, setCustomKey] = useState("custom_1");
  const [customWorkspace, setCustomWorkspace] = useState("");
  const [customPrompt, setCustomPrompt] = useState("");

  // Job launch config
  const [jobName, setJobName] = useState("");
  const [maxSteps, setMaxSteps] = useState(25);
  const [mode, setMode] = useState<"native" | "text_react">("native");
  const [useTunnel, setUseTunnel] = useState(false);
  const [verifyTests, setVerifyTests] = useState(true);
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const filteredTasks = useMemo(() => {
    const q = search.trim().toLowerCase();
    return tasks.filter((t) => {
      if (repoFilter && t.repo !== repoFilter) return false;
      if (!q) return true;
      return (
        t.task_key.toLowerCase().includes(q) ||
        t.instance_id.toLowerCase().includes(q) ||
        t.repo.toLowerCase().includes(q) ||
        t.problem_statement.toLowerCase().includes(q)
      );
    });
  }, [tasks, search, repoFilter]);

  const toggleSelect = (taskKey: string) => {
    setSelectedKeys((prev) =>
      prev.includes(taskKey) ? prev.filter((k) => k !== taskKey) : [...prev, taskKey]
    );
  };

  const addCustomTask = () => {
    if (!customWorkspace.trim() || !customPrompt.trim()) {
      setError("Custom task requires both a local workspace path and a problem prompt.");
      return;
    }
    setError(null);
    const key = customKey.trim() || `custom_${customTasks.length + 1}`;
    setCustomTasks((prev) => [
      ...prev,
      {
        task_key: key,
        instance_id: key,
        repo: "local-workspace",
        workspace_path: customWorkspace.trim(),
        problem_statement: customPrompt.trim(),
      },
    ]);
    setCustomKey(`custom_${customTasks.length + 2}`);
    setCustomPrompt("");
  };

  const handleLaunch = async () => {
    const selectedCatalogItems: TaskSelectionItem[] = selectedKeys.map((key) => {
      const found = tasks.find((t) => t.task_key === key);
      return {
        task_key: key,
        instance_id: found?.instance_id ?? key,
        repo: found?.repo ?? "",
      };
    });
    const allTasks = [...selectedCatalogItems, ...customTasks];
    if (allTasks.length === 0) {
      setError("Select at least one benchmark task or add a custom workspace task.");
      return;
    }

    setLaunching(true);
    setError(null);
    try {
      const created = await apiClient.createJob({
        name: jobName.trim() || `Run ${allTasks.map((t) => t.task_key).slice(0, 3).join(", ")}`,
        tasks: allTasks,
        max_steps: maxSteps,
        mode,
        use_tunnel: llmMode === "openai_compatible" ? false : useTunnel,
        verify_tests: verifyTests,
      });
      setSelectedKeys([]);
      setCustomTasks([]);
      onJobCreated(created);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunching(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Tasks &amp; Job Builder</h1>
          <p className="page-subtitle">
            Pick mapped benchmark tasks (<code>task_1</code>&ndash;<code>task_{tasks.length}</code>) or add a local
            workspace task, then launch a disk-backed agent job.
          </p>
        </div>
        <div className="row-gap">
          <span className="badge badge-run">
            {selectedKeys.length + customTasks.length} selected
          </span>
        </div>
      </div>

      {error && (
        <div className="alert-banner" style={{ borderColor: "rgba(251,113,133,0.45)", color: "#fda4af" }}>
          {error}
        </div>
      )}

      <div className="grid-2">
        <div className="glass-card">
          <div className="row-between" style={{ marginBottom: "0.75rem" }}>
            <strong>Task Catalog ({filteredTasks.length})</strong>
            <div className="row-gap">
              <button
                type="button"
                className="pill-btn"
                onClick={() => setSelectedKeys(filteredTasks.slice(0, 10).map((t) => t.task_key))}
              >
                Select First 10
              </button>
              <button type="button" className="pill-btn" onClick={() => setSelectedKeys([])}>
                Clear
              </button>
            </div>
          </div>

          <div style={{ marginBottom: "0.7rem" }}>
            <input
              className="input-glass"
              placeholder="Search by task_key (e.g. task_1), instance_id (fastapi_15661), or repo..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </div>

          <div className="row-gap" style={{ marginBottom: "0.85rem" }}>
            <button
              type="button"
              className={`pill-btn ${repoFilter === "" ? "active" : ""}`}
              onClick={() => setRepoFilter("")}
            >
              All Repos
            </button>
            {repos.map((r) => (
              <button
                key={r}
                type="button"
                className={`pill-btn ${repoFilter === r ? "active" : ""}`}
                onClick={() => setRepoFilter(r)}
              >
                {r}
              </button>
            ))}
          </div>

          <div className="task-list-scroll">
            {filteredTasks.map((t) => {
              const isSelected = selectedKeys.includes(t.task_key);
              return (
                <div
                  key={t.task_key}
                  className={`task-row ${isSelected ? "selected" : ""}`}
                  onClick={() => toggleSelect(t.task_key)}
                >
                  <div className="row-gap">
                    <input
                      type="checkbox"
                      checked={isSelected}
                      onChange={() => toggleSelect(t.task_key)}
                      onClick={(e) => e.stopPropagation()}
                    />
                    <div>
                      <div className="row-gap">
                        <span className="mono" style={{ fontWeight: 700, color: "var(--accent)" }}>
                          {t.task_key}
                        </span>
                        <span className="mono" style={{ fontSize: "0.82rem" }}>
                          {t.instance_id}
                        </span>
                      </div>
                      {t.problem_statement && (
                        <div style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginTop: "0.18rem" }}>
                          {t.problem_statement.slice(0, 110)}
                          {t.problem_statement.length > 110 ? "..." : ""}
                        </div>
                      )}
                    </div>
                  </div>
                  <div className="row-gap">
                    <span className="nav-pill">{t.repo}</span>
                    {t.has_local_snapshot && <span className="badge badge-ok">LOCAL</span>}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
          <div className="glass-card">
            <strong style={{ display: "block", marginBottom: "0.75rem" }}>
              Add Custom Local Workspace Task
            </strong>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
              <div>
                <label className="field-label">Task Key</label>
                <input
                  className="input-glass mono"
                  value={customKey}
                  onChange={(e) => setCustomKey(e.target.value)}
                  placeholder="custom_1"
                />
              </div>
              <div>
                <label className="field-label">Local Workspace Path</label>
                <input
                  className="input-glass mono"
                  value={customWorkspace}
                  onChange={(e) => setCustomWorkspace(e.target.value)}
                  placeholder="C:\path\to\repo"
                />
              </div>
              <div>
                <label className="field-label">Problem Statement / Task Prompt</label>
                <textarea
                  className="textarea-glass"
                  value={customPrompt}
                  onChange={(e) => setCustomPrompt(e.target.value)}
                  placeholder="Describe the bug fix or feature and ask the agent to run pytest..."
                />
              </div>
              <button type="button" className="btn" onClick={addCustomTask}>
                + Add Custom Task to Queue
              </button>
            </div>

            {customTasks.length > 0 && (
              <div style={{ marginTop: "0.75rem", display: "flex", flexDirection: "column", gap: "0.4rem" }}>
                {customTasks.map((ct, i) => (
                  <div key={`${ct.task_key}-${i}`} className="glass-subcard row-between">
                    <div>
                      <span className="mono" style={{ color: "var(--emerald)", fontWeight: 700 }}>
                        {ct.task_key}
                      </span>{" "}
                      <span className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                        {ct.workspace_path}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="pill-btn"
                      onClick={() => setCustomTasks((prev) => prev.filter((_, idx) => idx !== i))}
                    >
                      Remove
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="glass-card">
            <strong style={{ display: "block", marginBottom: "0.75rem" }}>Job Execution Settings</strong>
            <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
              <div>
                <label className="field-label">Job Name</label>
                <input
                  className="input-glass"
                  value={jobName}
                  onChange={(e) => setJobName(e.target.value)}
                  placeholder="Optional friendly job label"
                />
              </div>
              <div className="form-grid">
                <div>
                  <label className="field-label">Max ReAct Steps</label>
                  <input
                    type="number"
                    min={1}
                    max={100}
                    className="input-glass mono"
                    value={maxSteps}
                    onChange={(e) => setMaxSteps(Number(e.target.value) || 25)}
                  />
                </div>
                <div>
                  <label className="field-label">Prompt Mode</label>
                  <select
                    className="select-glass"
                    value={mode}
                    onChange={(e) => setMode(e.target.value as "native" | "text_react")}
                  >
                    <option value="native">native (tools[])</option>
                    <option value="text_react">text_react (&lt;tool_call&gt;)</option>
                  </select>
                </div>
              </div>

              {llmMode === "openai_compatible" ? (
                <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  OpenAI-compatible API mode active — jobs connect directly to <code>LLM_BASE_URL</code> without an SSH tunnel.
                </div>
              ) : (
                <label className="row-gap" style={{ fontSize: "0.84rem", cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={useTunnel}
                    onChange={(e) => setUseTunnel(e.target.checked)}
                  />
                  <span>Open SSH tunnel automatically during job execution</span>
                </label>
              )}

              <label className="row-gap" style={{ fontSize: "0.84rem", cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={verifyTests}
                  onChange={(e) => setVerifyTests(e.target.checked)}
                />
                <span>Run ground-truth pytest verification (for benchmark snapshots)</span>
              </label>

              <button
                type="button"
                className="btn btn-primary"
                disabled={launching || selectedKeys.length + customTasks.length === 0}
                onClick={handleLaunch}
              >
                {launching
                  ? "Creating Disk Folder & Launching..."
                  : `Create & Run Job (${selectedKeys.length + customTasks.length} Task${
                      selectedKeys.length + customTasks.length === 1 ? "" : "s"
                    })`}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
