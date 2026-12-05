import React, { useEffect, useMemo, useState } from "react";
import { apiClient, subscribeJobStream } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { JobManifest, StepTraceEvent } from "../types/api";

interface ObservabilityViewProps {
  jobs: JobManifest[];
  selectedJobId: string;
  selectedTaskFolder: string;
  onChangeSelection: (jobId: string, taskFolder: string) => void;
}

type InspectorTab = "tools" | "prompt" | "memory" | "llm" | "raw";

export const ObservabilityView: React.FC<ObservabilityViewProps> = ({
  jobs,
  selectedJobId,
  selectedTaskFolder,
  onChangeSelection,
}) => {
  const [steps, setSteps] = useState<StepTraceEvent[]>([]);
  const [taskDir, setTaskDir] = useState<string>("");
  const [selectedStepIdx, setSelectedStepIdx] = useState<number>(1);
  const [tab, setTab] = useState<InspectorTab>("tools");
  const [liveConnected, setLiveConnected] = useState(false);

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
          setSelectedStepIdx((prev) =>
            res.items.some((s) => s.step_index === prev)
              ? prev
              : res.items[res.items.length - 1].step_index
          );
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
          const next = exists
            ? prev.map((p) => (p.step_index === ev.step_index ? ev : p))
            : [...prev, ev].sort((a, b) => a.step_index - b.step_index);
          return next;
        });
        setSelectedStepIdx(ev.step_index);
      },
      onError: () => setLiveConnected(false),
    });
    return () => {
      setLiveConnected(false);
      unsub();
    };
  }, [activeJob?.job_id, activeJob?.status, activeTask?.task_folder]);

  const currentStep = useMemo(
    () => steps.find((s) => s.step_index === selectedStepIdx) ?? steps[steps.length - 1] ?? null,
    [steps, selectedStepIdx]
  );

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
        <div className="row-gap">
          <StatusBadge status={activeJob.status} />
          {liveConnected && (activeJob.status === "RUNNING" || activeJob.status === "QUEUED") ? (
            <span className="nav-pill">SSE Live</span>
          ) : null}
          <span className="nav-pill">{steps.length} step JSON(s)</span>
        </div>
      </div>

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
      </div>

      <div className="obs-layout">
        <div className="glass-card">
          <strong style={{ display: "block", marginBottom: "0.7rem" }}>
            Execution Steps ({steps.length})
          </strong>
          {steps.length === 0 ? (
            <div style={{ fontSize: "0.84rem", color: "var(--text-muted)" }}>
              Waiting for step_0001.json...
            </div>
          ) : (
            <div className="task-list-scroll">
              {steps.map((s) => {
                const primaryTool = s.tool_executions[0]?.tool_name;
                const isSel = currentStep?.step_index === s.step_index;
                return (
                  <div
                    key={s.step_index}
                    className={`task-row ${isSel ? "selected" : ""}`}
                    onClick={() => setSelectedStepIdx(s.step_index)}
                  >
                    <div>
                      <div className="row-gap">
                        <span className="mono" style={{ fontWeight: 700, color: "var(--accent)" }}>
                          step_{String(s.step_index).padStart(4, "0")}.json
                        </span>
                      </div>
                      <div className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                        {primaryTool || s.action_kind} &middot; {Math.round(s.llm_response.latency_ms)}ms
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
                  <strong className="mono">
                    Step {currentStep.step_index} ({currentStep.action_kind})
                  </strong>
                  <StatusBadge status={currentStep.status} />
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
                    currentStep.tool_executions.map((tx, idx) => (
                      <div key={`${tx.tool_call_id}-${idx}`} className="glass-subcard">
                        <div className="row-between">
                          <div className="row-gap">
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
                          <span className="field-label">Arguments</span>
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
                          <span className="field-label">Tool Output</span>
                          <pre className="code-block">{tx.output || "(empty)"}</pre>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              )}

              {tab === "prompt" && (
                <div style={{ display: "flex", flexDirection: "column", gap: "0.7rem" }}>
                  {currentStep.prompt.messages.map((msg, i) => (
                    <div key={i} className="glass-subcard">
                      <div className="row-between">
                        <span className="badge badge-run">{String(msg.role ?? "unknown")}</span>
                        {typeof msg.name === "string" && (
                          <span className="mono" style={{ fontSize: "0.76rem", color: "var(--text-muted)" }}>
                            tool: {msg.name}
                          </span>
                        )}
                      </div>
                      <pre className="code-block">
                        {typeof msg.content === "string" && msg.content
                          ? msg.content
                          : JSON.stringify(msg, null, 2)}
                      </pre>
                    </div>
                  ))}
                  {currentStep.prompt.tools && (
                    <div className="glass-subcard">
                      <span className="field-label">
                        Attached Tool Schemas ({currentStep.prompt.tools.length})
                      </span>
                      <pre className="code-block">
                        {JSON.stringify(currentStep.prompt.tools, null, 2)}
                      </pre>
                    </div>
                  )}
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
                    <span className="field-label">Working Memory Block (Tier 1 + Tier 3 Sent to Prompt)</span>
                    <pre className="code-block">
                      {currentStep.memory_before.working_memory_text || "(empty)"}
                    </pre>
                  </div>
                  <div className="glass-subcard">
                    <span className="field-label">
                      Tier 2 Active Rolling Buffer After Step ({currentStep.memory_after.active_turns.length} turns)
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
                      <span className="field-label">Reasoning / Thinking Content</span>
                      <pre className="code-block">{currentStep.llm_response.reasoning_content}</pre>
                    </div>
                  )}
                  <div className="glass-subcard">
                    <span className="field-label">Visible Assistant Content</span>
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
                  <span className="field-label">
                    Persisted JSON (step_{String(currentStep.step_index).padStart(4, "0")}.json)
                  </span>
                  <pre className="code-block">{JSON.stringify(currentStep, null, 2)}</pre>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
