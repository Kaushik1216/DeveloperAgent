import React, { useEffect, useMemo, useState } from "react";
import { apiClient } from "../api/client";
import { CopyButton } from "../components/CopyButton";
import type {
  CatalogTask,
  JobManifest,
  LLMConfigDTO,
  LLMStatusResponse,
  RemoteModelPreset,
  TaskSelectionItem,
  WorkspaceValidationResponse,
} from "../types/api";

interface TaskLauncherViewProps {
  tasks: CatalogTask[];
  repos: string[];
  llmStatus: LLMStatusResponse | null;
  onOpenLLMConfig: () => void;
  onJobCreated: (job: JobManifest) => void;
}

const PROMPT_TEMPLATES: Array<{ label: string; text: string }> = [
  {
    label: "Fix failing tests",
    text: "Run pytest to identify the failing test(s), inspect the relevant source files, fix the root cause with minimal edits, and re-run pytest to verify all tests pass.",
  },
  {
    label: "Debug & patch bug",
    text: "Investigate the reported issue in the repository, locate the responsible module, apply a minimal fix, and run existing tests plus a regression check.",
  },
  {
    label: "Add unit tests",
    text: "Inspect the target module, identify untested edge cases, add clean unit tests following existing test conventions, and verify they pass with pytest.",
  },
];

export const TaskLauncherView: React.FC<TaskLauncherViewProps> = ({
  tasks,
  repos,
  llmStatus,
  onOpenLLMConfig,
  onJobCreated,
}) => {
  const llmMode = llmStatus?.llm_mode ?? "remote_vllm";
  const [search, setSearch] = useState("");
  const [repoFilter, setRepoFilter] = useState<string>("");
  const [localOnly, setLocalOnly] = useState(false);
  const [selectedKeys, setSelectedKeys] = useState<string[]>([]);
  const [customTasks, setCustomTasks] = useState<TaskSelectionItem[]>([]);
  const [previewTask, setPreviewTask] = useState<CatalogTask | null>(null);

  // Custom local workspace task inputs
  const [customKey, setCustomKey] = useState("custom_1");
  const [customWorkspace, setCustomWorkspace] = useState("");
  const [customPrompt, setCustomPrompt] = useState("");
  const [wsValidation, setWsValidation] = useState<WorkspaceValidationResponse | null>(null);
  const [validatingWs, setValidatingWs] = useState(false);

  // Job launch config
  const [jobName, setJobName] = useState("");
  const [maxSteps, setMaxSteps] = useState(25);
  const [mode, setMode] = useState<"native" | "text_react">("native");
  const [maxToolCallsPerStep, setMaxToolCallsPerStep] = useState(8);
  const [parallelReadTools, setParallelReadTools] = useState(true);
  const [maxContextTokens, setMaxContextTokens] = useState<number | null>(null);
  const [maxOutputTokens, setMaxOutputTokens] = useState<number | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [temperatureOverride, setTemperatureOverride] = useState<string>("");
  const [thinkingOverride, setThinkingOverride] = useState<"default" | "true" | "false">("default");
  const [shellTimeoutS, setShellTimeoutS] = useState<number>(30);
  const [maxVerificationNudges, setMaxVerificationNudges] = useState<number>(3);
  const [verificationGateMinRemaining, setVerificationGateMinRemaining] = useState<number>(1);
  const [extraInstructions, setExtraInstructions] = useState<string>("");
  const [envConfig, setEnvConfig] = useState<LLMConfigDTO | null>(null);
  const [modelPresets, setModelPresets] = useState<RemoteModelPreset[]>([]);
  const [selectedModelName, setSelectedModelName] = useState<string>("");
  const [executionTarget, setExecutionTarget] = useState<"local" | "remote">("local");
  const [executionBackend, setExecutionBackend] = useState<"docker" | "venv">("docker");
  const [agentFramework, setAgentFramework] = useState<"zero_framework" | "langchain">(
    "zero_framework"
  );
  const [gitRefMode, setGitRefMode] = useState<"main" | "custom">("main");
  const [customGitRef, setCustomGitRef] = useState<string>("");
  const [autoSyncTraces, setAutoSyncTraces] = useState<boolean>(true);
  const [dockerSetupState, setDockerSetupState] = useState<{
    running: boolean;
    ok?: boolean;
    message?: string;
  }>({ running: false });
  const [useTunnel, setUseTunnel] = useState(false);
  const [verifyTests, setVerifyTests] = useState(true);
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    apiClient
      .getLLMConfig()
      .then((cfg) => {
        setEnvConfig(cfg);
        setSelectedModelName((prev) => prev || cfg.llm_model || "");
      })
      .catch(() => {
        /* ignore if backend unavailable */
      });
    apiClient
      .getRemoteModelPresets()
      .then(setModelPresets)
      .catch(() => {
        /* ignore */
      });
  }, []);

  const envContextDefault = envConfig?.llm_max_context_tokens ?? 32768;
  const envOutputDefault = envConfig?.llm_max_output_tokens ?? 4096;
  const effectiveContext = maxContextTokens ?? envContextDefault;
  const effectiveOutput = maxOutputTokens ?? envOutputDefault;
  const effectivePromptBudget = Math.max(1024, effectiveContext - effectiveOutput - 512);

  const filteredTasks = useMemo(() => {
    const q = search.trim().toLowerCase();
    return tasks.filter((t) => {
      if (repoFilter && t.repo !== repoFilter) return false;
      if (localOnly && !t.has_local_snapshot) return false;
      if (!q) return true;
      return (
        t.task_key.toLowerCase().includes(q) ||
        t.instance_id.toLowerCase().includes(q) ||
        t.repo.toLowerCase().includes(q) ||
        t.problem_statement.toLowerCase().includes(q)
      );
    });
  }, [tasks, search, repoFilter, localOnly]);

  const localReadyCount = useMemo(
    () => tasks.filter((t) => t.has_local_snapshot).length,
    [tasks]
  );

  const toggleSelect = (taskKey: string) => {
    setSelectedKeys((prev) =>
      prev.includes(taskKey) ? prev.filter((k) => k !== taskKey) : [...prev, taskKey]
    );
  };

  const handleValidateWorkspace = async () => {
    if (!customWorkspace.trim()) return;
    setValidatingWs(true);
    try {
      const res = await apiClient.validateWorkspace(customWorkspace.trim());
      setWsValidation(res);
    } catch (err) {
      setWsValidation({
        exists: false,
        is_dir: false,
        is_git_repo: false,
        git_branch: "",
        resolved_path: customWorkspace.trim(),
        message: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setValidatingWs(false);
    }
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

    const parsedTemp =
      temperatureOverride.trim() !== "" && Number.isFinite(Number(temperatureOverride))
        ? Number(temperatureOverride)
        : null;

    const resolvedGitRef =
      executionTarget === "remote"
        ? gitRefMode === "custom" && customGitRef.trim()
          ? customGitRef.trim()
          : "main"
        : "main";

    setLaunching(true);
    setError(null);
    try {
      const created = await apiClient.createJob({
        name: jobName.trim() || `Run ${allTasks.map((t) => t.task_key).slice(0, 3).join(", ")}`,
        tasks: allTasks,
        max_steps: maxSteps,
        mode,
        max_tool_calls_per_step: maxToolCallsPerStep,
        parallel_read_tools: parallelReadTools,
        max_context_tokens: maxContextTokens,
        max_output_tokens: maxOutputTokens,
        temperature: parsedTemp,
        enable_thinking:
          thinkingOverride === "default" ? null : thinkingOverride === "true",
        shell_timeout_s: shellTimeoutS,
        max_verification_nudges: maxVerificationNudges,
        verification_gate_min_remaining_steps: verificationGateMinRemaining,
        extra_system_instructions: extraInstructions.trim(),
        use_tunnel: executionTarget === "remote" || llmMode === "openai_compatible" ? false : useTunnel,
        verify_tests: verifyTests,
        execution_target: executionTarget,
        execution_backend: executionBackend,
        agent_framework: agentFramework,
        git_ref: resolvedGitRef,
        model_name: selectedModelName.trim(),
        auto_sync_traces: executionTarget === "remote" ? autoSyncTraces : false,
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

  const handleSetupRemoteEnv = async () => {
    setDockerSetupState({ running: true });
    try {
      const res =
        executionBackend === "venv"
          ? await apiClient.setupRemoteVenv(false)
          : await apiClient.setupRemoteDocker(false);
      setDockerSetupState({ running: false, ok: res.ok, message: res.message });
    } catch (err) {
      setDockerSetupState({
        running: false,
        ok: false,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const totalSelected = selectedKeys.length + customTasks.length;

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
          <span className="badge badge-run">{totalSelected} selected</span>
        </div>
      </div>

      {llmStatus && !llmStatus.llm_reachable && (
        <div
          className="alert-banner row-between"
          style={{ borderColor: "rgba(251,191,36,0.45)", color: "#fde68a" }}
        >
          <span>
            LLM endpoint is currently <strong>OFFLINE</strong>
            {llmStatus.error ? ` (${llmStatus.error})` : ""}.{" "}
            {llmMode === "remote_vllm" && !useTunnel
              ? "Start tunnel / vLLM or enable auto-tunnel below before running."
              : "Check your LLM provider settings before launching."}
          </span>
          <button type="button" className="pill-btn" onClick={onOpenLLMConfig}>
            Open LLM &amp; Config &rarr;
          </button>
        </div>
      )}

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
                First 10
              </button>
              <button
                type="button"
                className="pill-btn"
                onClick={() =>
                  setSelectedKeys((prev) =>
                    Array.from(new Set([...prev, ...filteredTasks.map((t) => t.task_key)]))
                  )
                }
              >
                Select All ({filteredTasks.length})
              </button>
              <button type="button" className="pill-btn" onClick={() => setSelectedKeys([])}>
                Clear
              </button>
            </div>
          </div>

          <div style={{ marginBottom: "0.7rem" }}>
            <input
              className="input-glass"
              placeholder="Search by task_key (e.g. task_1), instance_id (fastapi_15661), repo, or problem text..."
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
            {localReadyCount > 0 && (
              <button
                type="button"
                className={`pill-btn ${localOnly ? "active" : ""}`}
                onClick={() => setLocalOnly((v) => !v)}
              >
                Local Ready ({localReadyCount})
              </button>
            )}
          </div>

          <div className="task-list-scroll">
            {filteredTasks.length === 0 ? (
              <div style={{ color: "var(--text-muted)", fontSize: "0.84rem", padding: "0.6rem" }}>
                No catalog tasks match the current search/filter.
              </div>
            ) : (
              filteredTasks.map((t) => {
                const isSelected = selectedKeys.includes(t.task_key);
                return (
                  <div
                    key={t.task_key}
                    className={`task-row ${isSelected ? "selected" : ""}`}
                    onClick={() => toggleSelect(t.task_key)}
                  >
                    <div className="row-gap" style={{ minWidth: 0, flex: 1 }}>
                      <input
                        type="checkbox"
                        checked={isSelected}
                        onChange={() => toggleSelect(t.task_key)}
                        onClick={(e) => e.stopPropagation()}
                      />
                      <div style={{ minWidth: 0 }}>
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
                    <div className="row-gap" style={{ flexShrink: 0 }}>
                      <span className="nav-pill">{t.repo}</span>
                      {t.has_local_snapshot && <span className="badge badge-ok">LOCAL</span>}
                      <button
                        type="button"
                        className="pill-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          setPreviewTask(t);
                        }}
                      >
                        Details
                      </button>
                    </div>
                  </div>
                );
              })
            )}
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
                <div className="row-gap" style={{ flexWrap: "nowrap" }}>
                  <input
                    className="input-glass mono"
                    value={customWorkspace}
                    onChange={(e) => {
                      setCustomWorkspace(e.target.value);
                      setWsValidation(null);
                    }}
                    placeholder="C:\path\to\repo"
                  />
                  <button
                    type="button"
                    className="pill-btn"
                    style={{ whiteSpace: "nowrap" }}
                    disabled={validatingWs || !customWorkspace.trim()}
                    onClick={() => void handleValidateWorkspace()}
                  >
                    {validatingWs ? "Checking…" : "Validate"}
                  </button>
                </div>
                {wsValidation && (
                  <div
                    style={{
                      marginTop: "0.35rem",
                      fontSize: "0.76rem",
                      color: wsValidation.is_dir ? "var(--emerald)" : "var(--rose)",
                    }}
                  >
                    {wsValidation.is_dir ? "✓" : "✗"} {wsValidation.message}
                  </div>
                )}
              </div>
              <div>
                <div className="row-between" style={{ marginBottom: "0.3rem" }}>
                  <label className="field-label" style={{ marginBottom: 0 }}>
                    Problem Statement / Task Prompt
                  </label>
                  <div className="row-gap">
                    {PROMPT_TEMPLATES.map((tpl) => (
                      <button
                        key={tpl.label}
                        type="button"
                        className="pill-btn"
                        style={{ fontSize: "0.7rem", padding: "0.2rem 0.5rem" }}
                        onClick={() => setCustomPrompt(tpl.text)}
                      >
                        {tpl.label}
                      </button>
                    ))}
                  </div>
                </div>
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
                    <div style={{ minWidth: 0 }}>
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
                <label className="field-label">Execution Target</label>
                <div className="row-gap" style={{ flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className={`pill-btn ${executionTarget === "local" ? "active" : ""}`}
                    onClick={() => {
                      setExecutionTarget("local");
                      setExecutionBackend("docker");
                    }}
                  >
                    Local (This Computer)
                  </button>
                  <button
                    type="button"
                    className={`pill-btn ${executionTarget === "remote" ? "active" : ""}`}
                    onClick={() => {
                      setExecutionTarget("remote");
                      setExecutionBackend("venv");
                    }}
                  >
                    Remote Server (SSH)
                  </button>
                </div>
              </div>

              <div>
                <label className="field-label">
                  Agent Framework{" "}
                  <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                    ({agentFramework === "langchain" ? "src/agent/langchain" : "src/agent/zero_framework"})
                  </span>
                </label>
                <div className="row-gap" style={{ flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className={`pill-btn ${agentFramework === "zero_framework" ? "active" : ""}`}
                    onClick={() => setAgentFramework("zero_framework")}
                  >
                    Zero-Framework (Pure Python)
                  </button>
                  <button
                    type="button"
                    className={`pill-btn ${agentFramework === "langchain" ? "active" : ""}`}
                    onClick={() => setAgentFramework("langchain")}
                  >
                    LangChain + LangGraph
                  </button>
                </div>
                <div style={{ fontSize: "0.73rem", color: "var(--text-muted)", marginTop: "0.28rem" }}>
                  {agentFramework === "langchain"
                    ? "Runs LangChainReactAgent on a compiled LangGraph StateGraph with LangChain BaseTool & BaseChatModel adapters."
                    : "Runs the pure-Python ReactAgent loop with zero external agent framework dependencies."}
                </div>
              </div>

              {modelPresets.length > 0 && (
                <div>
                  <label className="field-label">
                    Model{" "}
                    <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                      ({selectedModelName || envConfig?.llm_model || "env default"})
                    </span>
                  </label>
                  <div className="row-gap" style={{ flexWrap: "wrap" }}>
                    {modelPresets.map((preset) => (
                      <button
                        key={preset.model_id}
                        type="button"
                        className={`pill-btn ${selectedModelName === preset.model_id ? "active" : ""}`}
                        onClick={() => {
                          setSelectedModelName(preset.model_id);
                          setMaxContextTokens((prev) => prev ?? preset.default_max_model_len);
                        }}
                      >
                        {preset.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {executionTarget === "remote" && (
                <div className="glass-subcard" style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
                  <div className="row-between" style={{ flexWrap: "wrap", gap: "0.5rem" }}>
                    <span className="field-label" style={{ marginBottom: 0 }}>
                      Remote Backend &amp; Git Sync
                    </span>
                    <button
                      type="button"
                      className="pill-btn"
                      disabled={dockerSetupState.running}
                      onClick={() => void handleSetupRemoteEnv()}
                    >
                      {dockerSetupState.running
                        ? "Checking Remote Env…"
                        : executionBackend === "venv"
                          ? "Setup / Check Shared Env"
                          : "Setup / Check Remote Docker"}
                    </button>
                  </div>
                  <div className="row-gap" style={{ flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className={`pill-btn ${executionBackend === "venv" ? "active" : ""}`}
                      onClick={() => {
                        setExecutionBackend("venv");
                        setDockerSetupState({ running: false });
                      }}
                    >
                      Shared Python Env (no Docker)
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${executionBackend === "docker" ? "active" : ""}`}
                      onClick={() => {
                        setExecutionBackend("docker");
                        setDockerSetupState({ running: false });
                      }}
                    >
                      Docker Sandbox
                    </button>
                  </div>
                  {dockerSetupState.message && (
                    <div
                      style={{
                        fontSize: "0.75rem",
                        color: dockerSetupState.ok ? "var(--emerald)" : "var(--rose)",
                        wordBreak: "break-word",
                      }}
                    >
                      {dockerSetupState.ok ? "✓" : "✗"} {dockerSetupState.message}
                    </div>
                  )}
                  <div className="row-gap" style={{ flexWrap: "wrap" }}>
                    <button
                      type="button"
                      className={`pill-btn ${gitRefMode === "main" ? "active" : ""}`}
                      onClick={() => setGitRefMode("main")}
                    >
                      Latest origin/main (default)
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${gitRefMode === "custom" ? "active" : ""}`}
                      onClick={() => setGitRefMode("custom")}
                    >
                      Specific Commit / Branch
                    </button>
                  </div>
                  {gitRefMode === "custom" && (
                    <input
                      className="input-glass mono"
                      placeholder="e.g. 3be1f7d or full SHA or branch name"
                      value={customGitRef}
                      onChange={(e) => setCustomGitRef(e.target.value)}
                    />
                  )}
                  <label className="row-gap" style={{ fontSize: "0.8rem", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={autoSyncTraces}
                      onChange={(e) => setAutoSyncTraces(e.target.checked)}
                    />
                    <span>Auto-fetch traces into local portal while remote job is running</span>
                  </label>
                  <div style={{ fontSize: "0.73rem", color: "var(--text-muted)" }}>
                    Remote target:{" "}
                    <code className="mono">
                      {envConfig?.remote_ssh_user && envConfig?.remote_ssh_host
                        ? `${envConfig.remote_ssh_user}@${envConfig.remote_ssh_host}`
                        : "(set REMOTE_SSH_USER / REMOTE_SSH_HOST in .env)"}
                    </code>{" "}
                    &middot;{" "}
                    {executionBackend === "venv"
                      ? "reuses one shared Python env across tasks and cross-verifies via git diff in a clean temp copy."
                      : "runs each task and verification in isolated Docker containers."}{" "}
                    Stores exact <code>agent_commit</code> in <code>job.json</code>.
                  </div>
                </div>
              )}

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
                  <div className="row-gap" style={{ marginBottom: "0.4rem" }}>
                    {[15, 25, 40, 60].map((s) => (
                      <button
                        key={s}
                        type="button"
                        className={`pill-btn ${maxSteps === s ? "active" : ""}`}
                        onClick={() => setMaxSteps(s)}
                      >
                        {s}
                      </button>
                    ))}
                  </div>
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

              <div className="form-grid">
                <div>
                  <label className="field-label">
                    Max Tools / Step{" "}
                    <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                      ({maxToolCallsPerStep === 1 ? "single-tool" : `up to ${maxToolCallsPerStep}`})
                    </span>
                  </label>
                  <div className="row-gap" style={{ marginBottom: "0.4rem" }}>
                    {[1, 4, 8, 12].map((n) => (
                      <button
                        key={n}
                        type="button"
                        className={`pill-btn ${maxToolCallsPerStep === n ? "active" : ""}`}
                        onClick={() => setMaxToolCallsPerStep(n)}
                      >
                        {n}
                      </button>
                    ))}
                  </div>
                  <input
                    type="number"
                    min={1}
                    max={16}
                    className="input-glass mono"
                    value={maxToolCallsPerStep}
                    onChange={(e) =>
                      setMaxToolCallsPerStep(Math.max(1, Math.min(16, Number(e.target.value) || 1)))
                    }
                  />
                </div>
                <div style={{ display: "flex", alignItems: "flex-end", paddingBottom: "0.45rem" }}>
                  <label className="row-gap" style={{ fontSize: "0.84rem", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={parallelReadTools}
                      disabled={maxToolCallsPerStep <= 1}
                      onChange={(e) => setParallelReadTools(e.target.checked)}
                    />
                    <span>Run multiple read-only tools in parallel</span>
                  </label>
                </div>
              </div>

              {envConfig && (
                <div className="glass-subcard" style={{ fontSize: "0.78rem" }}>
                  <div className="row-between" style={{ marginBottom: "0.35rem" }}>
                    <span className="field-label" style={{ marginBottom: 0 }}>
                      Active <code>.env</code> Defaults
                    </span>
                    <span className="mono" style={{ color: "var(--accent)" }}>
                      {envConfig.llm_model}
                    </span>
                  </div>
                  <div className="row-gap" style={{ color: "var(--text-muted)", flexWrap: "wrap" }}>
                    <span>
                      ctx: <strong className="mono">{envConfig.llm_max_context_tokens.toLocaleString()}</strong>
                    </span>
                    <span>&middot;</span>
                    <span>
                      out: <strong className="mono">{envConfig.llm_max_output_tokens.toLocaleString()}</strong>
                    </span>
                    <span>&middot;</span>
                    <span>
                      temp: <strong className="mono">{envConfig.llm_temperature}</strong>
                    </span>
                    <span>&middot;</span>
                    <span>
                      thinking: <strong className="mono">{envConfig.llm_enable_thinking ? "on" : "off"}</strong>
                    </span>
                  </div>
                  <div
                    className="mono"
                    style={{ marginTop: "0.25rem", fontSize: "0.72rem", color: "var(--text-muted)", wordBreak: "break-all" }}
                  >
                    {envConfig.llm_base_url}
                  </div>
                </div>
              )}

              <div>
                <label className="field-label">
                  Context Length{" "}
                  <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                    {maxContextTokens
                      ? `(${maxContextTokens.toLocaleString()} tokens)`
                      : `(from .env: ${envContextDefault.toLocaleString()})`}
                  </span>
                </label>
                <div className="row-gap">
                  {[
                    { label: "Default (.env)", value: null },
                    { label: "16K", value: 16384 },
                    { label: "32K", value: 32768 },
                    { label: "64K", value: 65536 },
                    { label: "128K", value: 131072 },
                    { label: "256K", value: 262144 },
                  ].map((opt) => (
                    <button
                      key={opt.label}
                      type="button"
                      className={`pill-btn ${maxContextTokens === opt.value ? "active" : ""}`}
                      onClick={() => setMaxContextTokens(opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <label className="field-label">
                  Max Output Tokens{" "}
                  <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                    {maxOutputTokens
                      ? `(${maxOutputTokens.toLocaleString()} tokens)`
                      : `(from .env: ${envOutputDefault.toLocaleString()})`}
                  </span>
                </label>
                <div className="row-gap">
                  {[
                    { label: "Default (.env)", value: null },
                    { label: "4K", value: 4096 },
                    { label: "8K", value: 8192 },
                    { label: "16K", value: 16384 },
                    { label: "32K", value: 32768 },
                  ].map((opt) => (
                    <button
                      key={opt.label}
                      type="button"
                      className={`pill-btn ${maxOutputTokens === opt.value ? "active" : ""}`}
                      onClick={() => setMaxOutputTokens(opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <div style={{ marginTop: "0.35rem", fontSize: "0.74rem", color: "var(--text-muted)" }}>
                  Effective prompt budget:{" "}
                  <span className="mono" style={{ color: "var(--emerald)" }}>
                    {effectivePromptBudget.toLocaleString()} tokens
                  </span>{" "}
                  ({effectiveContext.toLocaleString()} &minus; {effectiveOutput.toLocaleString()} &minus; 512)
                </div>
              </div>

              <div>
                <button
                  type="button"
                  className="pill-btn"
                  onClick={() => setShowAdvanced((v) => !v)}
                >
                  {showAdvanced ? "Hide Advanced Options ▲" : "Show Advanced Options (Temp, Timeout, Verification Gate) ▼"}
                </button>
                {showAdvanced && (
                  <div className="glass-subcard" style={{ marginTop: "0.6rem", display: "flex", flexDirection: "column", gap: "0.65rem" }}>
                    <div className="form-grid">
                      <div>
                        <label className="field-label">Temperature Override (blank = .env)</label>
                        <input
                          type="number"
                          step="0.1"
                          min={0}
                          max={2}
                          className="input-glass mono"
                          placeholder={String(envConfig?.llm_temperature ?? 0)}
                          value={temperatureOverride}
                          onChange={(e) => setTemperatureOverride(e.target.value)}
                        />
                      </div>
                      <div>
                        <label className="field-label">Shell Tool Timeout (sec)</label>
                        <input
                          type="number"
                          min={5}
                          max={300}
                          className="input-glass mono"
                          value={shellTimeoutS}
                          onChange={(e) => setShellTimeoutS(Math.max(5, Math.min(300, Number(e.target.value) || 30)))}
                        />
                      </div>
                      <div>
                        <label className="field-label">Max Verification Nudges</label>
                        <input
                          type="number"
                          min={0}
                          max={20}
                          className="input-glass mono"
                          value={maxVerificationNudges}
                          onChange={(e) =>
                            setMaxVerificationNudges(Math.max(0, Math.min(20, Number.isNaN(Number(e.target.value)) ? 3 : Number(e.target.value))))
                          }
                        />
                      </div>
                      <div>
                        <label className="field-label">Gate Min Remaining Steps</label>
                        <input
                          type="number"
                          min={0}
                          max={20}
                          className="input-glass mono"
                          value={verificationGateMinRemaining}
                          onChange={(e) =>
                            setVerificationGateMinRemaining(
                              Math.max(0, Math.min(20, Number.isNaN(Number(e.target.value)) ? 1 : Number(e.target.value)))
                            )
                          }
                        />
                        <div style={{ marginTop: "0.25rem", fontSize: "0.7rem", color: "var(--text-muted)" }}>
                          Bypass gate when <code>max_steps - step_index &lt;= N</code>
                        </div>
                      </div>
                      {llmMode === "remote_vllm" && (
                        <div>
                          <label className="field-label">Enable Thinking Override</label>
                          <select
                            className="select-glass mono"
                            value={thinkingOverride}
                            onChange={(e) =>
                              setThinkingOverride(e.target.value as "default" | "true" | "false")
                            }
                          >
                            <option value="default">Default (.env)</option>
                            <option value="true">Force On (true)</option>
                            <option value="false">Force Off (false)</option>
                          </select>
                        </div>
                      )}
                    </div>
                    <div>
                      <label className="field-label">Extra System Instructions (optional)</label>
                      <textarea
                        className="textarea-glass"
                        style={{ minHeight: "68px" }}
                        value={extraInstructions}
                        onChange={(e) => setExtraInstructions(e.target.value)}
                        placeholder="e.g. Always run `pytest -q tests/` before concluding. Keep edits minimal."
                      />
                    </div>
                  </div>
                )}
              </div>

              {executionTarget === "remote" ? (
                <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                  Remote execution connects directly to the remote vLLM server — no local SSH tunnel needed during execution.
                </div>
              ) : llmMode === "openai_compatible" ? (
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
                disabled={launching || totalSelected === 0}
                onClick={handleLaunch}
              >
                {launching
                  ? executionTarget === "remote"
                    ? "Syncing Git & Launching on Remote..."
                    : "Creating Disk Folder & Launching..."
                  : executionTarget === "remote"
                    ? `Launch on Remote (${totalSelected} Task${totalSelected === 1 ? "" : "s"})`
                    : `Create & Run Job (${totalSelected} Task${totalSelected === 1 ? "" : "s"})`}
              </button>
            </div>
          </div>
        </div>
      </div>

      {previewTask && (
        <div
          className="modal-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={() => setPreviewTask(null)}
        >
          <div
            className="modal-card"
            style={{ maxWidth: "700px" }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="row-between" style={{ marginBottom: "0.65rem" }}>
              <div className="row-gap">
                <span className="mono" style={{ fontWeight: 700, color: "var(--accent)" }}>
                  {previewTask.task_key}
                </span>
                <span className="mono" style={{ fontWeight: 600 }}>
                  {previewTask.instance_id}
                </span>
                <span className="nav-pill">{previewTask.repo}</span>
              </div>
              <button type="button" className="pill-btn" onClick={() => setPreviewTask(null)}>
                Close
              </button>
            </div>
            <div className="row-gap" style={{ fontSize: "0.78rem", color: "var(--text-muted)", marginBottom: "0.75rem" }}>
              <span>base_commit: <code className="mono">{previewTask.base_commit || "HEAD"}</code></span>
              <span>&middot;</span>
              <span>spec: {previewTask.has_local_spec ? "local" : "remote-only"}</span>
              <span>&middot;</span>
              <span>snapshot: {previewTask.has_local_snapshot ? "local" : "not downloaded"}</span>
            </div>
            <div className="row-between" style={{ marginBottom: "0.3rem" }}>
              <span className="field-label" style={{ marginBottom: 0 }}>Problem Statement</span>
              <CopyButton text={previewTask.problem_statement} />
            </div>
            <pre className="code-block" style={{ maxHeight: "340px" }}>
              {previewTask.problem_statement || "(No local problem_statement — exists only in remote tasks.jsonl)"}
            </pre>
            <div className="row-gap" style={{ justifyContent: "flex-end", marginTop: "0.9rem" }}>
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => {
                  toggleSelect(previewTask.task_key);
                  setPreviewTask(null);
                }}
              >
                {selectedKeys.includes(previewTask.task_key) ? "Remove from Selection" : "Select Task"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
