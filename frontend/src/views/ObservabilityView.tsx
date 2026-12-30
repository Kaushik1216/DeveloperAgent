import React, { useEffect, useMemo, useRef, useState } from "react";
import { apiClient, subscribeJobStream } from "../api/client";
import { CopyButton } from "../components/CopyButton";
import { PatchDiffViewer } from "../components/PatchDiffViewer";
import { StatusBadge } from "../components/StatusBadge";
import type { JobManifest, StepTraceEvent } from "../types/api";

interface ObservabilityViewProps {
  jobs: JobManifest[];
  selectedJobId: string;
  selectedTaskFolder: string;
  onChangeSelection: (jobId: string, taskFolder: string) => void;
}

type InspectorTab = "tools" | "prompt" | "exact_prompt" | "memory" | "llm" | "raw";
type ExactPromptFormat = "combined" | "combined_with_tools" | "payload_json";
type StepFilter = "all" | "errors" | "mutating";

function formatCombinedPrompt(
  messages: Array<Record<string, unknown>>,
  tools: Array<Record<string, unknown>> | null,
  includeTools: boolean
): string {
  const sections: string[] = messages.map((msg, idx) => {
    const role = String(msg.role ?? "unknown").toUpperCase();
    const metaParts: string[] = [];
    if (typeof msg.name === "string" && msg.name) {
      metaParts.push(`name=${msg.name}`);
    }
    if (typeof msg.tool_call_id === "string" && msg.tool_call_id) {
      metaParts.push(`tool_call_id=${msg.tool_call_id}`);
    }
    const metaSuffix = metaParts.length > 0 ? ` (${metaParts.join(", ")})` : "";
    const header = `=== [${idx + 1}] ${role}${metaSuffix} ===`;

    const parts: string[] = [];
    if (typeof msg.content === "string") {
      if (msg.content.length > 0) parts.push(msg.content);
    } else if (msg.content !== undefined && msg.content !== null) {
      parts.push(JSON.stringify(msg.content, null, 2));
    }

    if (Array.isArray(msg.tool_calls) && msg.tool_calls.length > 0) {
      parts.push(`[tool_calls]\n${JSON.stringify(msg.tool_calls, null, 2)}`);
    }

    const body = parts.length > 0 ? parts.join("\n\n") : "(empty)";
    return `${header}\n${body}`;
  });

  if (includeTools && tools && tools.length > 0) {
    sections.push(`=== TOOL SCHEMAS (${tools.length}) ===\n${JSON.stringify(tools, null, 2)}`);
  }

  return sections.join("\n\n");
}

export const ObservabilityView: React.FC<ObservabilityViewProps> = ({
  jobs,
  selectedJobId,
  selectedTaskFolder,
  onChangeSelection,
}) => {
  const [steps, setSteps] = useState<StepTraceEvent[]>([]);
  const [taskDir, setTaskDir] = useState<string>("");
  const [selectedStepIdx, setSelectedStepIdx] = useState<number>(1);
  const [autoFollow, setAutoFollow] = useState<boolean>(true);
  const [stepFilter, setStepFilter] = useState<StepFilter>("all");
  const [showTaskSummary, setShowTaskSummary] = useState<boolean>(false);
  const [expandedMsgs, setExpandedMsgs] = useState<Record<number, boolean>>({});
  const [tab, setTab] = useState<InspectorTab>("tools");
  const [exactPromptFormat, setExactPromptFormat] = useState<ExactPromptFormat>("combined");
  const [liveConnected, setLiveConnected] = useState(false);
  const [syncingRemote, setSyncingRemote] = useState(false);
  const [remoteSyncMsg, setRemoteSyncMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const autoFollowRef = useRef(autoFollow);
  autoFollowRef.current = autoFollow;

  const activeJob = useMemo(
    () => jobs.find((j) => j.job_id === selectedJobId) ?? jobs[0] ?? null,
    [jobs, selectedJobId]
  );

  const activeTask = useMemo(() => {
    if (!activeJob) return null;
    return (
      activeJob.tasks.find((t) => t.task_folder === selectedTaskFolder) ??
      activeJob.tasks[0] ??
      null
    );
  }, [activeJob, selectedTaskFolder]);

  // Reset per-task UI state when switching tasks.
  useEffect(() => {
    setAutoFollow(true);
    setExpandedMsgs({});
    setRemoteSyncMsg(null);
  }, [activeJob?.job_id, activeTask?.task_folder]);

  // Load persisted step_*.json files from disk whenever job or task changes.
  useEffect(() => {
    if (!activeJob || !activeTask) {
      setSteps([]);
      return;
    }
    let cancelled = false;
    const load = async () => {
      try {
        const res = await apiClient.listTaskSteps(activeJob.job_id, activeTask.task_folder);
        if (cancelled) return;
        setSteps(res.items);
        setTaskDir(res.task_dir);
        if (res.items.length > 0) {
          const latestIdx = res.items[res.items.length - 1].step_index;
          setSelectedStepIdx((prev) => {
            if (autoFollowRef.current) return latestIdx;
            return res.items.some((s) => s.step_index === prev) ? prev : latestIdx;
          });
        }
      } catch {
        /* ignore transient poll error */
      }
    };
    load();
    const timer =
      activeJob.status === "RUNNING" || activeJob.status === "QUEUED"
        ? setInterval(load, 2500)
        : null;
    return () => {
      cancelled = true;
      if (timer) clearInterval(timer);
    };
  }, [activeJob?.job_id, activeJob?.status, activeTask?.task_folder]);

  // Subscribe to SSE live step stream only while the job is actively queued or running.
  useEffect(() => {
    if (!activeJob || !activeTask) return;
    if (activeJob.status !== "RUNNING" && activeJob.status !== "QUEUED") {
      setLiveConnected(false);
      return;
    }
    setLiveConnected(true);
    const unsub = subscribeJobStream(activeJob.job_id, {
      onStep: (ev) => {
        if (ev.task_id !== activeTask.instance_id && ev.task_id !== activeTask.task_key) return;
        setSteps((prev) => {
          const exists = prev.some((p) => p.step_index === ev.step_index);
          return exists
            ? prev.map((p) => (p.step_index === ev.step_index ? ev : p))
            : [...prev, ev].sort((a, b) => a.step_index - b.step_index);
        });
        if (autoFollowRef.current) {
          setSelectedStepIdx(ev.step_index);
        }
      },
      onError: () => setLiveConnected(false),
    });
    return () => {
      setLiveConnected(false);
      unsub();
    };
  }, [activeJob?.job_id, activeJob?.status, activeTask?.task_folder]);

  const filteredSteps = useMemo(() => {
    if (stepFilter === "errors") {
      return steps.filter(
        (s) => Boolean(s.parse_error) || s.tool_executions.some((t) => !t.success)
      );
    }
    if (stepFilter === "mutating") {
      return steps.filter((s) =>
        s.tool_executions.some((t) =>
          ["edit_file", "write_file", "run_shell"].includes(t.tool_name)
        )
      );
    }
    return steps;
  }, [steps, stepFilter]);

  const currentStep = useMemo(
    () =>
      filteredSteps.find((s) => s.step_index === selectedStepIdx) ??
      steps.find((s) => s.step_index === selectedStepIdx) ??
      filteredSteps[filteredSteps.length - 1] ??
      steps[steps.length - 1] ??
      null,
    [steps, filteredSteps, selectedStepIdx]
  );

  const currentStepPos = useMemo(
    () => (currentStep ? filteredSteps.findIndex((s) => s.step_index === currentStep.step_index) : -1),
    [filteredSteps, currentStep]
  );

  const hasPromptTools = Boolean(currentStep?.prompt.tools && currentStep.prompt.tools.length > 0);
  const effectiveExactPromptFormat: ExactPromptFormat =
    exactPromptFormat === "combined_with_tools" && !hasPromptTools ? "combined" : exactPromptFormat;

  const exactPromptText = useMemo(() => {
    if (!currentStep) return "";
    const { messages, tools } = currentStep.prompt;
    if (effectiveExactPromptFormat === "payload_json") {
      const payload = tools && tools.length > 0 ? { messages, tools } : { messages };
      return JSON.stringify(payload, null, 2);
    }
    return formatCombinedPrompt(messages, tools, effectiveExactPromptFormat === "combined_with_tools");
  }, [currentStep, effectiveExactPromptFormat]);

  const handleSyncRemoteNow = async () => {
    if (!activeJob) return;
    setSyncingRemote(true);
    setRemoteSyncMsg(null);
    try {
      const res = await apiClient.syncJobTraces(activeJob.job_id);
      if (res.ok) {
        setRemoteSyncMsg({ ok: true, text: res.message || "Traces synced." });
        if (activeTask) {
          const loaded = await apiClient.listTaskSteps(activeJob.job_id, activeTask.task_folder);
          setSteps(loaded.items);
          setTaskDir(loaded.task_dir);
        }
      } else {
        setRemoteSyncMsg({ ok: false, text: res.error || "Sync failed." });
      }
    } catch (err) {
      setRemoteSyncMsg({
        ok: false,
        text: err instanceof Error ? err.message : String(err),
      });
    } finally {
      setSyncingRemote(false);
    }
  };

  const handleToggleRemoteAutoSync = async () => {
    if (!activeJob) return;
    try {
      const updated = await apiClient.setJobAutoSync(activeJob.job_id, !activeJob.auto_sync_traces);
      setRemoteSyncMsg({
        ok: true,
        text: `Auto-sync turned ${updated.auto_sync_traces ? "ON" : "OFF"} for ${updated.job_id}.`,
      });
    } catch (err) {
      setRemoteSyncMsg({
        ok: false,
        text: err instanceof Error ? err.message : String(err),
      });
    }
  };

  if (!activeJob) {
    return (
      <div className="glass-card">
        <h2 style={{ marginTop: 0 }}>Step Observability</h2>
        <p style={{ color: "var(--text-muted)" }}>
          No jobs available yet. Launch a job from <strong>Tasks &amp; Job Builder</strong> to inspect live tool
          calls, memory snapshots, prompts, and JSON step files.
        </p>
      </div>
    );
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Step Observability</h1>
          <p className="page-subtitle">
            Live &amp; persisted JSON trace viewer (<code>{taskDir || `jobs/${activeJob.job_id}/...`}</code>)
          </p>
        </div>
        <div className="row-gap" style={{ flexWrap: "wrap" }}>
          <StatusBadge status={activeJob.status} />
          <span
            className="badge"
            style={{
              border: "1px solid var(--glass-border)",
              color: activeJob.execution_target === "remote" ? "var(--accent)" : "var(--emerald)",
            }}
          >
            {activeJob.execution_target === "remote" ? "REMOTE" : "LOCAL"}
          </span>
          {activeJob.agent_commit && (
            <span className="nav-pill mono" title={`agent commit: ${activeJob.agent_commit}`}>
              commit: {activeJob.agent_commit.slice(0, 7)}
              {activeJob.agent_dirty ? "*" : ""}
            </span>
          )}
          {activeJob.model_name && (
            <span className="nav-pill mono">{activeJob.model_name}</span>
          )}
          {activeJob.execution_target === "remote" && (
            <>
              <button
                type="button"
                className="pill-btn"
                disabled={syncingRemote}
                onClick={() => void handleSyncRemoteNow()}
              >
                {syncingRemote ? "Syncing…" : "Sync Remote Traces"}
              </button>
              <button
                type="button"
                className={`pill-btn ${activeJob.auto_sync_traces ? "active" : ""}`}
                onClick={() => void handleToggleRemoteAutoSync()}
              >
                Auto-sync: {activeJob.auto_sync_traces ? "ON" : "OFF"}
              </button>
            </>
          )}
          {liveConnected && (activeJob.status === "RUNNING" || activeJob.status === "QUEUED") ? (
            <span className="nav-pill" style={{ color: "var(--emerald)" }}>● SSE Live</span>
          ) : null}
          <button
            type="button"
            className={`pill-btn ${autoFollow ? "active" : ""}`}
            onClick={() => {
              setAutoFollow((v) => {
                const next = !v;
                if (next && steps.length > 0) {
                  setSelectedStepIdx(steps[steps.length - 1].step_index);
                }
                return next;
              });
            }}
            title="Automatically jump to newest step as it arrives"
          >
            Auto-follow: {autoFollow ? "ON" : "OFF"}
          </button>
          <span className="nav-pill">{steps.length} step JSON(s)</span>
        </div>
      </div>

      {activeJob.execution_target === "remote" && (activeJob.sync_error || remoteSyncMsg) && (
        <div
          className="alert-banner row-between"
          style={{
            borderColor:
              activeJob.sync_error || (remoteSyncMsg && !remoteSyncMsg.ok)
                ? "rgba(251,191,36,0.45)"
                : "rgba(52,211,153,0.45)",
            color:
              activeJob.sync_error || (remoteSyncMsg && !remoteSyncMsg.ok)
                ? "#fde68a"
                : "#6ee7b7",
          }}
        >
          <span>
            {remoteSyncMsg
              ? remoteSyncMsg.text
              : `Remote sync warning: ${activeJob.sync_error} (cached local steps remain viewable).`}
          </span>
          {activeJob.last_synced_at && (
            <span className="mono" style={{ fontSize: "0.73rem" }}>
              last synced: {new Date(activeJob.last_synced_at).toLocaleTimeString()}
            </span>
          )}
        </div>
      )}

      <div className="glass-card" style={{ marginBottom: "1rem" }}>
        <div className="form-grid">
          <div>
            <label className="field-label">Job</label>
            <select
              className="select-glass mono"
              value={activeJob.job_id}
              onChange={(e) => {
                const nextJob = jobs.find((j) => j.job_id === e.target.value);
                onChangeSelection(e.target.value, nextJob?.tasks[0]?.task_folder ?? "");
              }}
            >
              {jobs.map((j) => (
                <option key={j.job_id} value={j.job_id}>
                  {j.name} ({j.status})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="field-label">Task Folder</label>
            <select
              className="select-glass mono"
              value={activeTask?.task_folder ?? ""}
              onChange={(e) => onChangeSelection(activeJob.job_id, e.target.value)}
            >
              {activeJob.tasks.map((t) => (
                <option key={t.task_folder} value={t.task_folder}>
                  {t.task_folder} ({t.status}, {t.steps_count} steps)
                </option>
              ))}
            </select>
          </div>
        </div>

        {activeTask && (
          <div style={{ marginTop: "0.75rem", paddingTop: "0.65rem", borderTop: "1px solid var(--glass-border)" }}>
            <div className="row-between">
              <div className="row-gap" style={{ flexWrap: "wrap" }}>
                <StatusBadge status={activeTask.status} />
                <span className="nav-pill">agent: {activeTask.agent_status}</span>
                {activeTask.token_totals?.total_tokens ? (
                  <span className="nav-pill">
                    {activeTask.token_totals.total_tokens.toLocaleString()} total tok
                  </span>
                ) : null}
                {activeTask.verification && (
                  <span
                    className="nav-pill"
                    style={{ color: activeTask.verification.passed ? "var(--emerald)" : "var(--rose)" }}
                  >
                    tests: {activeTask.verification.passed ? "passed" : "failed"}
                  </span>
                )}
              </div>
              <button
                type="button"
                className="pill-btn"
                onClick={() => setShowTaskSummary((v) => !v)}
              >
                {showTaskSummary ? "Hide Task Outcome & Prompt ▲" : "Show Task Outcome & Prompt ▼"}
              </button>
            </div>
            {activeTask.failure_reason && (
              <div style={{ marginTop: "0.4rem", fontSize: "0.8rem", color: "var(--rose)" }}>
                {activeTask.failure_reason}
              </div>
            )}
            {showTaskSummary && (
              <div style={{ marginTop: "0.7rem", display: "flex", flexDirection: "column", gap: "0.6rem" }}>
                <div className="glass-subcard">
                  <div className="row-between">
                    <span className="field-label" style={{ marginBottom: 0 }}>Problem Statement</span>
                    <CopyButton text={activeTask.problem_statement} />
                  </div>
                  <pre className="code-block" style={{ maxHeight: "200px" }}>
                    {activeTask.problem_statement || "(none)"}
                  </pre>
                </div>
                {activeTask.final_answer && (
                  <div className="glass-subcard">
                    <div className="row-between">
                      <span className="field-label" style={{ marginBottom: 0 }}>Final Answer</span>
                      <CopyButton text={activeTask.final_answer} />
                    </div>
                    <pre className="code-block" style={{ maxHeight: "200px" }}>
                      {activeTask.final_answer}
                    </pre>
                  </div>
                )}
                {activeTask.verification?.output && (
                  <div className="glass-subcard">
                    <div className="row-between">
                      <span
                        className="field-label"
                        style={{
                          marginBottom: 0,
                          color: activeTask.verification.passed ? "var(--emerald)" : "var(--rose)",
                        }}
                      >
                        Verification Test Output (exit_code={activeTask.verification.exit_code ?? "n/a"})
                      </span>
                      <CopyButton text={activeTask.verification.output} />
                    </div>
                    <pre className="code-block" style={{ maxHeight: "220px" }}>
                      {activeTask.verification.output}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <div className="obs-layout">
        <div className="glass-card">
          <div className="row-between" style={{ marginBottom: "0.55rem" }}>
            <strong>Steps ({filteredSteps.length})</strong>
            <div className="row-gap">
              {(
                [
                  ["all", "All"],
                  ["errors", "Errors"],
                  ["mutating", "Edits/Shell"],
                ] as Array<[StepFilter, string]>
              ).map(([fk, flabel]) => (
                <button
                  key={fk}
                  type="button"
                  className={`pill-btn ${stepFilter === fk ? "active" : ""}`}
                  style={{ fontSize: "0.7rem", padding: "0.2rem 0.5rem" }}
                  onClick={() => setStepFilter(fk)}
                >
                  {flabel}
                </button>
              ))}
            </div>
          </div>
          {steps.length === 0 ? (
            <div style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>
              Waiting for step_0001.json...
            </div>
          ) : filteredSteps.length === 0 ? (
            <div style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>
              No steps match this filter.
            </div>
          ) : (
            <div className="task-list-scroll">
              {filteredSteps.map((s) => {
                const uniqueTools = Array.from(new Set(s.tool_executions.map((t) => t.tool_name)));
                const toolSummary = uniqueTools.length > 0 ? uniqueTools.join(", ") : s.action_kind;
                const callCount = s.tool_executions.length;
                const execMode = s.execution_mode ?? (callCount > 1 ? "sequential" : "single");
                const isSel = currentStep?.step_index === s.step_index;
                return (
                  <div
                    key={s.step_index}
                    className={`task-row ${isSel ? "selected" : ""}`}
                    onClick={() => {
                      setAutoFollow(false);
                      setSelectedStepIdx(s.step_index);
                    }}
                  >
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div className="row-gap" style={{ flexWrap: "wrap" }}>
                        <span className="mono" style={{ fontWeight: 700, color: "var(--accent)" }}>
                          step_{String(s.step_index).padStart(4, "0")}.json
                        </span>
                        {callCount > 1 && (
                          <span
                            className="nav-pill mono"
                            style={{
                              fontSize: "0.68rem",
                              padding: "0.1rem 0.42rem",
                              color: execMode === "parallel" ? "var(--emerald)" : "var(--amber)",
                            }}
                          >
                            {callCount} tools &middot; {execMode}
                          </span>
                        )}
                      </div>
                      <div
                        className="mono"
                        style={{
                          fontSize: "0.75rem",
                          color: "var(--text-muted)",
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={toolSummary}
                      >
                        {toolSummary} &middot; {Math.round(s.llm_response.latency_ms)}ms
                      </div>
                    </div>
                    <StatusBadge
                      status={
                        s.parse_error || s.tool_executions.some((t) => !t.success)
                          ? "ERROR"
                          : s.status
                      }
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="glass-card">
          {!currentStep ? (
            <div style={{ color: "var(--text-muted)" }}>Select a step on the left to inspect details.</div>
          ) : (
            <>
              <div className="row-between" style={{ marginBottom: "0.8rem" }}>
                <div className="row-gap">
                  <button
                    type="button"
                    className="pill-btn"
                    disabled={currentStepPos <= 0}
                    onClick={() => {
                      setAutoFollow(false);
                      setSelectedStepIdx(filteredSteps[currentStepPos - 1].step_index);
                    }}
                  >
                    &larr; Prev
                  </button>
                  <strong className="mono">
                    Step {currentStep.step_index} ({currentStep.action_kind})
                  </strong>
                  <button
                    type="button"
                    className="pill-btn"
                    disabled={currentStepPos < 0 || currentStepPos >= filteredSteps.length - 1}
                    onClick={() => {
                      setAutoFollow(false);
                      setSelectedStepIdx(filteredSteps[currentStepPos + 1].step_index);
                    }}
                  >
                    Next &rarr;
                  </button>
                  <StatusBadge status={currentStep.status} />
                  {currentStep.tool_executions.length > 1 && (
                    <span
                      className="nav-pill mono"
                      style={{
                        color:
                          currentStep.execution_mode === "parallel"
                            ? "var(--emerald)"
                            : "var(--amber)",
                      }}
                    >
                      {currentStep.tool_executions.length} tools &middot;{" "}
                      {currentStep.execution_mode || "sequential"}
                      {currentStep.batch_duration_ms
                        ? ` (${Math.round(currentStep.batch_duration_ms)}ms wall)`
                        : ""}
                    </span>
                  )}
                </div>
                <div className="row-gap">
                  <span className="nav-pill">
                    est: {currentStep.prompt.estimated_tokens} / {currentStep.prompt.input_budget} tok
                  </span>
                  <span className="nav-pill">
                    compactions: {currentStep.prompt.compactions_triggered}
                  </span>
                  {currentStep.llm_response.ttft_ms !== null && (
                    <span className="nav-pill">
                      TTFT: {Math.round(currentStep.llm_response.ttft_ms)}ms
                    </span>
                  )}
                </div>
              </div>

              <div className="tab-bar">
                {(
                  [
                    ["tools", `Tool Calls (${currentStep.tool_executions.length})`],
                    ["prompt", `Prompt to LLM (${currentStep.prompt.messages.length} msgs)`],
                    ["exact_prompt", "Exact Prompt String"],
                    ["memory", "Memory Snapshot"],
                    ["llm", "LLM Response & Thinking"],
                    ["raw", "Raw Step JSON"],
                  ] as Array<[InspectorTab, string]>
                ).map(([k, label]) => (
                  <button
                    key={k}
                    type="button"
                    className={`pill-btn ${tab === k ? "active" : ""}`}
                    onClick={() => setTab(k)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {tab === "tools" && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
                  {currentStep.parse_error && (
                    <div className="alert-banner" style={{ borderColor: "rgba(251,113,133,0.5)", color: "#fda4af" }}>
                      <strong>Parse Error:</strong> {currentStep.parse_error}
                    </div>
                  )}
                  {currentStep.tool_executions.length === 0 ? (
                    <div style={{ color: "var(--text-muted)", fontSize: "0.88rem" }}>
                      No tool calls executed on this step (action_kind: {currentStep.action_kind}).
                    </div>
                  ) : (
                    <>
                      {currentStep.tool_executions.length > 1 && (
                        <div className="glass-subcard row-between" style={{ padding: "0.55rem 0.85rem" }}>
                          <div className="row-gap" style={{ flexWrap: "wrap", fontSize: "0.82rem" }}>
                            <strong>Batch Summary:</strong>
                            <span className="nav-pill mono">
                              {currentStep.tool_executions.filter((t) => t.success).length}/
                              {currentStep.tool_executions.length} succeeded
                            </span>
                            <span
                              className="nav-pill mono"
                              style={{
                                color:
                                  currentStep.execution_mode === "parallel"
                                    ? "var(--emerald)"
                                    : "var(--amber)",
                              }}
                            >
                              mode: {currentStep.execution_mode || "sequential"}
                            </span>
                            {currentStep.batch_duration_ms !== undefined &&
                              currentStep.batch_duration_ms > 0 && (
                                <span className="nav-pill mono">
                                  wall: {currentStep.batch_duration_ms.toFixed(1)} ms
                                </span>
                              )}
                            <span className="nav-pill mono">
                              sum:{" "}
                              {currentStep.tool_executions
                                .reduce((acc, t) => acc + t.duration_ms, 0)
                                .toFixed(1)}{" "}
                              ms
                            </span>
                          </div>
                        </div>
                      )}
                      {currentStep.tool_executions.map((tx, idx) => (
                        <div key={`${tx.tool_call_id}-${idx}`} className="glass-subcard">
                          <div className="row-between">
                            <div className="row-gap">
                              {currentStep.tool_executions.length > 1 && (
                                <span className="badge badge-run mono">#{idx + 1}</span>
                              )}
                              <span className="mono" style={{ fontWeight: 700, color: "var(--accent)" }}>
                                {tx.tool_name}
                              </span>
                              <StatusBadge status={tx.success ? "OK" : "ERROR"} />
                              <span className="nav-pill">guard: {tx.loop_decision}</span>
                              <span className="nav-pill">{tx.duration_ms.toFixed(1)} ms</span>
                            </div>
                            <span className="mono" style={{ fontSize: "0.74rem", color: "var(--text-muted)" }}>
                              {tx.tool_call_id}
                            </span>
                          </div>
                          {tx.loop_nudge && (
                            <div style={{ marginTop: "0.5rem", fontSize: "0.8rem", color: "var(--amber)" }}>
                              {tx.loop_nudge}
                            </div>
                          )}
                          <div style={{ marginTop: "0.6rem" }}>
                            <div className="row-between">
                              <span className="field-label" style={{ marginBottom: 0 }}>Arguments</span>
                              <CopyButton text={JSON.stringify(tx.arguments, null, 2)} />
                            </div>
                            <pre className="code-block">{JSON.stringify(tx.arguments, null, 2)}</pre>
                          </div>
                          {tx.error && (
                            <div style={{ marginTop: "0.6rem" }}>
                              <span className="field-label" style={{ color: "var(--rose)" }}>
                                Error
                              </span>
                              <pre className="code-block">{tx.error}</pre>
                            </div>
                          )}
                          <div style={{ marginTop: "0.6rem" }}>
                            <div className="row-between">
                              <span className="field-label" style={{ marginBottom: 0 }}>Tool Output</span>
                              <CopyButton text={tx.output || ""} />
                            </div>
                            <pre className="code-block">{tx.output || "(empty)"}</pre>
                          </div>
                        </div>
                      ))}
                    </>
                  )}
                </div>
              )}

              {tab === "prompt" && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem" }}>
                  {currentStep.prompt.messages.map((msg, i) => {
                    const toolCallsArr = Array.isArray(msg.tool_calls)
                      ? (msg.tool_calls as Array<Record<string, unknown>>)
                      : [];
                    const rawContent = typeof msg.content === "string" ? msg.content : "";
                    const text =
                      rawContent && toolCallsArr.length === 0
                        ? rawContent
                        : JSON.stringify(msg, null, 2);
                    const isLong = text.length > 600 && i < 2;
                    const isOpen = expandedMsgs[i] ?? !isLong;
                    return (
                      <div key={i} className="glass-subcard">
                        <div className="row-between">
                          <div className="row-gap" style={{ flexWrap: "wrap" }}>
                            <span className="badge badge-run">{String(msg.role ?? "unknown")}</span>
                            {typeof msg.name === "string" && (
                              <span className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                                tool: {msg.name}
                              </span>
                            )}
                            {typeof msg.tool_call_id === "string" && (
                              <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                                id: {msg.tool_call_id}
                              </span>
                            )}
                            {toolCallsArr.length > 0 && (
                              <span className="nav-pill mono" style={{ fontSize: "0.72rem", color: "var(--accent)" }}>
                                {toolCallsArr.length} tool_call{toolCallsArr.length === 1 ? "" : "s"}
                              </span>
                            )}
                            <span className="mono" style={{ fontSize: "0.72rem", color: "var(--text-muted)" }}>
                              {text.length.toLocaleString()} chars
                            </span>
                          </div>
                          <div className="row-gap">
                            {isLong && (
                              <button
                                type="button"
                                className="pill-btn"
                                onClick={() =>
                                  setExpandedMsgs((prev) => ({ ...prev, [i]: !isOpen }))
                                }
                              >
                                {isOpen ? "Collapse" : "Expand"}
                              </button>
                            )}
                            <CopyButton text={text} />
                          </div>
                        </div>
                        {toolCallsArr.length > 0 ? (
                          <div style={{ marginTop: "0.5rem", display: "flex", flexDirection: "column", gap: "0.45rem" }}>
                            {rawContent && (
                              <pre className="code-block">{rawContent}</pre>
                            )}
                            {toolCallsArr.map((tc, tci) => {
                              const fn = (tc.function ?? {}) as Record<string, unknown>;
                              return (
                                <div key={String(tc.id ?? tci)} style={{ paddingLeft: "0.6rem", borderLeft: "2px solid var(--accent)" }}>
                                  <div className="row-gap" style={{ fontSize: "0.76rem" }}>
                                    <span className="mono" style={{ fontWeight: 700, color: "var(--accent)" }}>
                                      {String(fn.name ?? "tool")}
                                    </span>
                                    {typeof tc.id === "string" && (
                                      <span className="mono" style={{ color: "var(--text-muted)" }}>
                                        ({tc.id})
                                      </span>
                                    )}
                                  </div>
                                  <pre className="code-block" style={{ marginTop: "0.25rem", maxHeight: "140px" }}>
                                    {String(fn.arguments ?? "{}")}
                                  </pre>
                                </div>
                              );
                            })}
                          </div>
                        ) : isOpen ? (
                          <pre className="code-block">{text}</pre>
                        ) : (
                          <pre className="code-block" style={{ maxHeight: "90px", opacity: 0.75 }}>
                            {text.slice(0, 220)}…
                          </pre>
                        )}
                      </div>
                    );
                  })}
                  {currentStep.prompt.tools && (
                    <div className="glass-subcard">
                      <div className="row-between">
                        <span className="field-label" style={{ marginBottom: 0 }}>
                          Attached Tool Schemas ({currentStep.prompt.tools.length})
                        </span>
                        <CopyButton text={JSON.stringify(currentStep.prompt.tools, null, 2)} />
                      </div>
                      <pre className="code-block">
                        {JSON.stringify(currentStep.prompt.tools, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              )}

              {tab === "exact_prompt" && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem" }}>
                  <div className="glass-subcard">
                    <div className="row-between" style={{ flexWrap: "wrap", gap: "0.5rem" }}>
                      <div className="row-gap" style={{ flexWrap: "wrap" }}>
                        {(
                          [
                            ["combined", "Combined String"],
                            ...(currentStep.prompt.tools && currentStep.prompt.tools.length > 0
                              ? [["combined_with_tools", `Combined + Tools (${currentStep.prompt.tools.length})`]]
                              : []),
                            ["payload_json", "Payload JSON"],
                          ] as Array<[ExactPromptFormat, string]>
                        ).map(([fk, flabel]) => (
                          <button
                            key={fk}
                            type="button"
                            className={`pill-btn ${effectiveExactPromptFormat === fk ? "active" : ""}`}
                            onClick={() => setExactPromptFormat(fk)}
                          >
                            {flabel}
                          </button>
                        ))}
                      </div>
                      <div className="row-gap" style={{ flexWrap: "wrap" }}>
                        <span className="nav-pill mono">
                          {currentStep.prompt.messages.length} msgs
                        </span>
                        <span className="nav-pill mono">
                          {exactPromptText.length.toLocaleString()} chars
                        </span>
                        <span className="nav-pill mono">
                          est: {currentStep.prompt.estimated_tokens} tok
                        </span>
                        <CopyButton text={exactPromptText} label="Copy Prompt" />
                      </div>
                    </div>
                    <div style={{ marginTop: "0.45rem", fontSize: "0.76rem", color: "var(--text-muted)" }}>
                      Full combined prompt sent for step {currentStep.step_index} from{" "}
                      <code>step_{String(currentStep.step_index).padStart(4, "0")}.json</code>{" "}
                      (<code>prompt.messages</code>
                      {effectiveExactPromptFormat !== "combined" && hasPromptTools
                        ? " + prompt.tools"
                        : ""}
                      ; model-specific chat template tokens are applied server-side by the LLM endpoint).
                    </div>
                    <pre className="code-block" style={{ maxHeight: "65vh" }}>
                      {exactPromptText || "(empty)"}
                    </pre>
                  </div>
                </div>
              )}

              {tab === "memory" && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
                  <div className="grid-cards" style={{ marginBottom: 0 }}>
                    <div className="glass-subcard">
                      <div className="field-label">Raw Turns (Before &rarr; After)</div>
                      <div className="mono" style={{ fontSize: "1.1rem", fontWeight: 700 }}>
                        {currentStep.memory_before.total_raw_turns} &rarr;{" "}
                        {currentStep.memory_after.total_raw_turns}
                      </div>
                    </div>
                    <div className="glass-subcard">
                      <div className="field-label">Compacted History Turns</div>
                      <div className="mono" style={{ fontSize: "1.1rem", fontWeight: 700 }}>
                        {currentStep.memory_after.compacted_turn_count}
                      </div>
                    </div>
                    <div className="glass-subcard">
                      <div className="field-label">Modified Files (Pinned Tier 1)</div>
                      <div className="mono" style={{ fontSize: "0.84rem", color: "var(--emerald)" }}>
                        {currentStep.memory_after.modified_files.join(", ") || "(none yet)"}
                      </div>
                    </div>
                  </div>
                  <div className="glass-subcard">
                    <div className="row-between">
                      <span className="field-label" style={{ marginBottom: 0 }}>
                        Working Memory Block (Tier 1 + Tier 3 Sent to Prompt)
                      </span>
                      <CopyButton text={currentStep.memory_before.working_memory_text || ""} />
                    </div>
                    <pre className="code-block">
                      {currentStep.memory_before.working_memory_text || "(empty)"}
                    </pre>
                  </div>
                  <div className="glass-subcard">
                    <span className="field-label">
                      Tier 2 Active Rolling Buffer After Step ({currentStep.memory_after.active_turns.length} tool turns across{" "}
                      {new Set(currentStep.memory_after.active_turns.map((t) => t.step_index)).size} step(s))
                    </span>
                    <pre className="code-block">
                      {JSON.stringify(currentStep.memory_after.active_turns, null, 2)}
                    </pre>
                  </div>
                </div>
              )}

              {tab === "llm" && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.85rem" }}>
                  <div className="row-gap">
                    <span className="nav-pill">finish: {currentStep.llm_response.finish_reason}</span>
                    <span className="nav-pill">
                      latency: {currentStep.llm_response.latency_ms.toFixed(0)} ms
                    </span>
                    <span className="nav-pill">
                      usage: {JSON.stringify(currentStep.llm_response.usage)}
                    </span>
                  </div>
                  {currentStep.llm_response.reasoning_content && (
                    <div className="glass-subcard">
                      <div className="row-between">
                        <span className="field-label" style={{ marginBottom: 0 }}>Reasoning / Thinking Content</span>
                        <CopyButton text={currentStep.llm_response.reasoning_content} />
                      </div>
                      <pre className="code-block">{currentStep.llm_response.reasoning_content}</pre>
                    </div>
                  )}
                  <div className="glass-subcard">
                    <div className="row-between">
                      <span className="field-label" style={{ marginBottom: 0 }}>Visible Assistant Content</span>
                      <CopyButton text={currentStep.llm_response.content || ""} />
                    </div>
                    <pre className="code-block">
                      {currentStep.llm_response.content || "(empty — native tool_calls emitted)"}
                    </pre>
                  </div>
                  {currentStep.llm_response.tool_calls.length > 0 && (
                    <div className="glass-subcard">
                      <span className="field-label">Raw Tool Calls</span>
                      <pre className="code-block">
                        {JSON.stringify(currentStep.llm_response.tool_calls, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              )}

              {tab === "raw" && (
                <div>
                  <div className="row-between">
                    <span className="field-label" style={{ marginBottom: 0 }}>
                      Persisted JSON (step_{String(currentStep.step_index).padStart(4, "0")}.json)
                    </span>
                    <CopyButton text={JSON.stringify(currentStep, null, 2)} label="Copy JSON" />
                  </div>
                  <pre className="code-block">{JSON.stringify(currentStep, null, 2)}</pre>
                </div>
              )}
            </>
          )}
        </div>
      </div>

      {activeTask && (
        <PatchDiffViewer
          patch={activeTask.generated_patch}
          taskStatus={activeTask.status}
          taskLabel={`${activeTask.task_key} · ${activeTask.instance_id}`}
          failureReason={activeTask.failure_reason}
          downloadUrl={
            activeTask.generated_patch.trim()
              ? apiClient.getPatchDownloadUrl(activeJob.job_id, activeTask.task_folder)
              : undefined
          }
          defaultExpanded={true}
        />
      )}
    </div>
  );
};
