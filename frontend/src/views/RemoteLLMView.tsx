import React, { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { LLMConfigDTO, LLMMode, LLMStatusResponse } from "../types/api";

interface RemoteLLMViewProps {
  status: LLMStatusResponse | null;
  onStatusRefresh: (probeRemote?: boolean) => Promise<LLMStatusResponse | null>;
}

type ActionKey =
  | "check_health"
  | "probe_remote"
  | "start_tunnel"
  | "stop_tunnel"
  | "start_vllm"
  | "stop_vllm"
  | "save";

interface ActionState {
  running: boolean;
  result: { ok: boolean; text: string } | null;
}

const INITIAL_ACTIONS: Record<ActionKey, ActionState> = {
  check_health: { running: false, result: null },
  probe_remote: { running: false, result: null },
  start_tunnel: { running: false, result: null },
  stop_tunnel: { running: false, result: null },
  start_vllm: { running: false, result: null },
  stop_vllm: { running: false, result: null },
  save: { running: false, result: null },
};

const STAGE_ORDER: Record<string, number> = {
  idle: 0,
  starting: 1,
  loading_weights: 2,
  kv_cache: 3,
  cuda_graphs: 3,
  ready: 4,
  error: 1,
};

export const RemoteLLMView: React.FC<RemoteLLMViewProps> = ({ status, onStatusRefresh }) => {
  const [config, setConfig] = useState<LLMConfigDTO | null>(null);
  const [savedConfig, setSavedConfig] = useState<LLMConfigDTO | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [showApiKey, setShowApiKey] = useState(false);
  const [showLogTail, setShowLogTail] = useState(false);
  const [monitorEnabled, setMonitorEnabled] = useState(false);
  const [gpuOverride, setGpuOverride] = useState("");
  const [actionStates, setActionStates] = useState<Record<ActionKey, ActionState>>(INITIAL_ACTIONS);

  const pollInFlightRef = useRef(false);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const isAnyBusy = Object.values(actionStates).some((s) => s.running);
  const isDirty =
    config !== null &&
    savedConfig !== null &&
    JSON.stringify(config) !== JSON.stringify(savedConfig);

  const refreshSafe = useCallback(
    async (probeRemote: boolean): Promise<LLMStatusResponse | null> => {
      if (pollInFlightRef.current) return null;
      pollInFlightRef.current = true;
      try {
        return await onStatusRefresh(probeRemote);
      } finally {
        pollInFlightRef.current = false;
      }
    },
    [onStatusRefresh]
  );

  useEffect(() => {
    setLoadingConfig(true);
    setLoadError(null);
    apiClient
      .getLLMConfig()
      .then((cfg) => {
        if (!mountedRef.current) return;
        const normalized: LLMConfigDTO = {
          ...cfg,
          llm_mode: cfg.llm_mode || "remote_vllm",
        };
        setConfig(normalized);
        setSavedConfig(normalized);
        setGpuOverride(normalized.vllm_gpu_id || "");
        void refreshSafe(normalized.llm_mode === "remote_vllm");
      })
      .catch((err) => {
        if (!mountedRef.current) return;
        setLoadError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        if (mountedRef.current) setLoadingConfig(false);
      });
  }, [refreshSafe]);

  const runAction = useCallback(
    async (
      key: ActionKey,
      fn: () => Promise<{ ok: boolean; message: string }>,
      refreshMode: "none" | "health" | "probe" = "none"
    ) => {
      setActionStates((prev) => ({
        ...prev,
        [key]: { running: true, result: null },
      }));
      try {
        const res = await fn();
        if (!mountedRef.current) return;
        setActionStates((prev) => ({
          ...prev,
          [key]: { running: false, result: { ok: res.ok, text: res.message } },
        }));
        if (refreshMode === "probe") {
          await refreshSafe(true);
        } else if (refreshMode === "health") {
          await refreshSafe(false);
        }
      } catch (err) {
        if (!mountedRef.current) return;
        setActionStates((prev) => ({
          ...prev,
          [key]: {
            running: false,
            result: {
              ok: false,
              text: err instanceof Error ? err.message : String(err),
            },
          },
        }));
      }
    },
    [refreshSafe]
  );

  const handleCheckHealth = useCallback(async () => {
    await runAction("check_health", async () => {
      const latest = await refreshSafe(false);
      if (!latest) {
        return { ok: true, message: "Status refresh already in progress" };
      }
      if (latest.llm_reachable) {
        const models = latest.served_models.length
          ? ` (${latest.served_models.slice(0, 3).join(", ")}${latest.served_models.length > 3 ? "…" : ""})`
          : "";
        return { ok: true, message: `Model is ready for inference${models}` };
      }
      return { ok: false, message: latest.error || "Endpoint not reachable" };
    });
  }, [refreshSafe, runAction]);

  const handleProbeRemote = useCallback(async () => {
    await runAction("probe_remote", async () => {
      const latest = await refreshSafe(true);
      if (!latest) {
        return { ok: true, message: "Probe already in progress" };
      }
      if (latest.remote_tmux_active === null) {
        return { ok: false, message: latest.error || "Remote SSH probe failed" };
      }
      const gpuCount = latest.gpus?.length ?? 0;
      return {
        ok: true,
        message: `tmux ${latest.remote_tmux_active ? "ACTIVE" : "OFFLINE"}${
          gpuCount > 0 ? ` · ${gpuCount} GPUs detected` : ""
        }`,
      };
    });
  }, [refreshSafe, runAction]);

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!config) return;
    await runAction("save", async () => {
      const saved = await apiClient.updateLLMConfig(config);
      const normalized: LLMConfigDTO = {
        ...saved,
        llm_mode: saved.llm_mode || "remote_vllm",
      };
      setConfig(normalized);
      setSavedConfig(normalized);
      setGpuOverride(normalized.vllm_gpu_id || "");
      const latest = await refreshSafe(normalized.llm_mode === "remote_vllm");
      if (latest?.llm_reachable) {
        return { ok: true, message: "Configuration saved to .env and endpoint is reachable." };
      }
      return {
        ok: true,
        message:
          normalized.llm_mode === "openai_compatible"
            ? "Saved OpenAI-compatible settings to .env."
            : "Saved Remote vLLM & SSH settings to .env.",
      };
    });
  };

  const activeMode: LLMMode = config?.llm_mode || "remote_vllm";
  const progress = status?.loading_progress ?? null;
  const tmuxActive = status?.remote_tmux_active === true;
  const isModelLoading =
    activeMode === "remote_vllm" &&
    !status?.llm_reachable &&
    (tmuxActive || actionStates.start_vllm.running);

  // Automatically enable non-overlapping sequential monitoring when remote vLLM is starting/loading.
  useEffect(() => {
    if (activeMode !== "remote_vllm") {
      setMonitorEnabled(false);
      return;
    }
    if (status?.llm_reachable || progress?.stage === "error" || status?.remote_tmux_active === false) {
      setMonitorEnabled(false);
      if (progress?.stage === "error") {
        setShowLogTail(true);
      }
      return;
    }
    if (tmuxActive && !status?.llm_reachable) {
      setMonitorEnabled(true);
    }
  }, [activeMode, status?.llm_reachable, status?.remote_tmux_active, tmuxActive, progress?.stage]);

  // Sequential setTimeout loop (never piles up concurrent SSH probes).
  useEffect(() => {
    if (!monitorEnabled || activeMode !== "remote_vllm") return;
    let cancelled = false;
    let timerId: ReturnType<typeof setTimeout> | null = null;

    const tick = async () => {
      await refreshSafe(true);
      if (!cancelled) {
        timerId = setTimeout(() => {
          void tick();
        }, 4500);
      }
    };

    timerId = setTimeout(() => {
      void tick();
    }, 4500);

    return () => {
      cancelled = true;
      if (timerId !== null) clearTimeout(timerId);
    };
  }, [monitorEnabled, activeMode, refreshSafe]);

  const handleModeChange = (mode: LLMMode) => {
    if (!config || config.llm_mode === mode) return;
    setConfig({ ...config, llm_mode: mode });
    // Clear transient action banners so stale remote/health messages don't bleed across modes.
    setActionStates(INITIAL_ACTIONS);
  };

  const btnLabel = (key: ActionKey, idle: string, busyText: string) => {
    const st = actionStates[key];
    if (st.running) {
      return (
        <>
          <span className="spinner" /> {busyText}
        </>
      );
    }
    return idle;
  };

  const resultBox = (key: ActionKey) => {
    const st = actionStates[key];
    if (!st.result) return null;
    const color = st.result.ok ? "rgba(52,211,153,0.22)" : "rgba(251,113,133,0.24)";
    const textColor = st.result.ok ? "#a7f3d0" : "#fda4af";
    const icon = st.result.ok ? "✓" : "✗";
    return (
      <div
        className="result-box"
        style={{
          borderColor: color,
          color: textColor,
          marginTop: "0.6rem",
          padding: "0.55rem 0.75rem",
          borderRadius: "8px",
          border: "1px dashed",
          fontSize: "0.8rem",
          background: "rgba(0,0,0,0.28)",
        }}
      >
        <span style={{ marginRight: "0.4rem", fontWeight: "bold" }}>{icon}</span>
        {st.result.text}
      </div>
    );
  };

  const stageStepClass = (stepNum: number) => {
    if (status?.llm_reachable) return "stage-step done";
    if (progress?.stage === "error") {
      return stepNum === 1 ? "stage-step error" : "stage-step";
    }
    if (!tmuxActive && !actionStates.start_vllm.running) return "stage-step";
    const cur = STAGE_ORDER[progress?.stage || "starting"] ?? 1;
    if (stepNum < cur) return "stage-step done";
    if (stepNum === cur) return "stage-step active";
    return "stage-step";
  };

  const idleMinutes = Math.round((config?.vllm_idle_timeout_seconds ?? 7200) / 60);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">LLM Provider &amp; Config</h1>
          <p className="page-subtitle">
            {activeMode === "openai_compatible" ? (
              <>
                Connect directly to any OpenAI-compatible API endpoint (Base URL + API Key) stored in{" "}
                <code>.env</code>. No SSH tunnel or remote vLLM required.
              </>
            ) : (
              <>
                Manage the SSH tunnel, remote GPU vLLM lifecycle, live weight loading progress, and{" "}
                <code>.env</code> settings.
              </>
            )}
          </p>
        </div>
        <div className="row-gap">
          <button
            type="button"
            className="btn btn-outline"
            disabled={isAnyBusy}
            onClick={handleCheckHealth}
          >
            {btnLabel("check_health", "Check Endpoint", "Checking…")}
          </button>
          {activeMode === "remote_vllm" && (
            <button
              type="button"
              className="btn btn-outline"
              disabled={isAnyBusy}
              onClick={handleProbeRemote}
            >
              {btnLabel("probe_remote", "Probe Remote GPU & Logs", "Probing…")}
            </button>
          )}
        </div>
      </div>

      {(actionStates.check_health.result || actionStates.probe_remote.result) && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem", marginBottom: "1rem" }}>
          {resultBox("check_health")}
          {activeMode === "remote_vllm" && resultBox("probe_remote")}
        </div>
      )}

      {loadError && (
        <div className="alert-banner" style={{ borderColor: "rgba(251,113,133,0.45)", color: "#fda4af" }}>
          Failed to load LLM configuration from backend: {loadError}
        </div>
      )}

      {loadingConfig && !config && (
        <div className="glass-card" style={{ marginBottom: "1rem" }}>
          Loading LLM configuration…
        </div>
      )}

      {config && (
        <div className="glass-card" style={{ marginBottom: "1.15rem" }}>
          <div className="row-between">
            <div>
              <span className="field-label" style={{ marginBottom: "0.2rem" }}>
                LLM Provider Mode
              </span>
              <div style={{ fontSize: "0.82rem", color: "var(--text-muted)" }}>
                {activeMode === "openai_compatible"
                  ? "Direct OpenAI-compatible REST endpoint (OpenAI, OpenRouter, Gemini, Groq, Ollama, LM Studio, etc.)"
                  : "Managed remote vLLM server over SSH tunnel + tmux session"}
              </div>
            </div>
            <div className="row-gap">
              <button
                type="button"
                className={`pill-btn ${activeMode === "remote_vllm" ? "active" : ""}`}
                onClick={() => handleModeChange("remote_vllm")}
              >
                Remote vLLM (SSH + tmux)
              </button>
              <button
                type="button"
                className={`pill-btn ${activeMode === "openai_compatible" ? "active" : ""}`}
                onClick={() => handleModeChange("openai_compatible")}
              >
                OpenAI-Compatible API
              </button>
            </div>
          </div>
          {isDirty && (
            <div style={{ marginTop: "0.65rem", fontSize: "0.78rem", color: "var(--amber)" }}>
              Unsaved changes — click <strong>Save &amp; Test</strong> below to persist to{" "}
              <code>.env</code> and apply.
            </div>
          )}
        </div>
      )}

      {config && activeMode === "remote_vllm" && (
        <>
          <div className="grid-2-equal">
            {/* Step 1: SSH Tunnel */}
            <div className="glass-card">
              <div className="row-between">
                <span className="field-label" style={{ marginBottom: 0 }}>
                  1. SSH Port-Forward Tunnel
                </span>
                <StatusBadge status={status?.tunnel_running ? "ACTIVE" : "OFFLINE"} />
              </div>
              <div className="mono" style={{ fontSize: "0.84rem", marginTop: "0.5rem" }}>
                {status?.tunnel_url || `http://127.0.0.1:${config.tunnel_local_port}/v1`}
              </div>
              <div style={{ marginTop: "0.3rem", fontSize: "0.78rem", color: "var(--text-muted)" }}>
                Local port {config.tunnel_local_port}:{" "}
                <strong>{status?.local_port_open ? "Open" : "Closed"}</strong>
                {config.remote_ssh_host ? ` → ${config.remote_ssh_user}@${config.remote_ssh_host}` : ""}
              </div>
              <div className="row-gap" style={{ marginTop: "0.85rem" }}>
                <button
                  type="button"
                  className="btn btn-success"
                  disabled={isAnyBusy}
                  onClick={() =>
                    runAction("start_tunnel", () => apiClient.startTunnel(), "health")
                  }
                >
                  {btnLabel("start_tunnel", "Start Tunnel", "Starting…")}
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={isAnyBusy}
                  onClick={() =>
                    runAction("stop_tunnel", () => apiClient.stopTunnel(), "health")
                  }
                >
                  {btnLabel("stop_tunnel", "Stop Tunnel", "Stopping…")}
                </button>
              </div>
              {resultBox("start_tunnel")}
              {resultBox("stop_tunnel")}
            </div>

            {/* Step 2: Remote vLLM Process */}
            <div className="glass-card">
              <div className="row-between">
                <span className="field-label" style={{ marginBottom: 0 }}>
                  2. Remote vLLM Server ({config.vllm_tmux_session || "tmux"})
                </span>
                <StatusBadge
                  status={
                    status?.remote_tmux_active === null || status?.remote_tmux_active === undefined
                      ? "UNKNOWN"
                      : status.remote_tmux_active
                      ? "ACTIVE"
                      : "OFFLINE"
                  }
                />
              </div>
              <div style={{ marginTop: "0.45rem", fontSize: "0.78rem", color: "var(--text-muted)" }}>
                Idle auto-stop:{" "}
                <strong>
                  {(config.vllm_idle_timeout_seconds ?? 7200) > 0
                    ? `${idleMinutes} min after load`
                    : "disabled"}
                </strong>
                {status?.last_probe_age_s !== null && status?.last_probe_age_s !== undefined
                  ? ` · probed ${status.last_probe_age_s}s ago`
                  : ""}
              </div>
              <div className="row-gap" style={{ marginTop: "0.85rem" }}>
                <input
                  className="input-glass mono"
                  style={{ width: "145px" }}
                  placeholder="GPU ID (auto)"
                  value={gpuOverride}
                  onChange={(e) => setGpuOverride(e.target.value)}
                  title="Optional GPU index (leave empty to auto-pick GPU with most free VRAM)"
                />
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={isAnyBusy}
                  onClick={() =>
                    runAction(
                      "start_vllm",
                      async () => {
                        const res = await apiClient.startRemoteVLLM(gpuOverride);
                        if (res.ok) setMonitorEnabled(true);
                        return res;
                      },
                      "probe"
                    )
                  }
                >
                  {btnLabel("start_vllm", "Start vLLM", "Starting vLLM…")}
                </button>
                <button
                  type="button"
                  className="btn btn-danger"
                  disabled={isAnyBusy}
                  onClick={() =>
                    runAction(
                      "stop_vllm",
                      async () => {
                        setMonitorEnabled(false);
                        return await apiClient.stopRemoteVLLM();
                      },
                      "probe"
                    )
                  }
                >
                  {btnLabel("stop_vllm", "Stop vLLM", "Stopping…")}
                </button>
              </div>
              {resultBox("start_vllm")}
              {resultBox("stop_vllm")}
            </div>
          </div>

          {/* Step 3: Full-width Model Loading Progress, Readiness & GPU Table */}
          <div className="glass-card" style={{ marginBottom: "1.15rem" }}>
            <div className="row-between">
              <div>
                <span className="field-label" style={{ marginBottom: "0.15rem" }}>
                  3. Model Loading &amp; Inference Readiness (/v1/models)
                </span>
                <div
                  className="mono"
                  style={{
                    fontSize: "0.84rem",
                    color: status?.llm_reachable
                      ? "var(--emerald)"
                      : progress?.stage === "error"
                      ? "var(--rose)"
                      : isModelLoading
                      ? "var(--amber)"
                      : "var(--text)",
                  }}
                >
                  {status?.llm_reachable
                    ? `Model is ready for inference${
                        status.served_models?.length ? `: ${status.served_models.join(", ")}` : ""
                      }`
                    : progress?.label ||
                      (isModelLoading
                        ? "Starting remote vLLM — waiting for model weights to load…"
                        : "Model is not running / not ready for inference.")}
                </div>
              </div>
              <div className="row-gap">
                {tmuxActive && !status?.llm_reachable && (
                  <button
                    type="button"
                    className="pill-btn"
                    onClick={() => setMonitorEnabled((prev) => !prev)}
                  >
                    {monitorEnabled ? "Pause Live Monitor" : "Resume Live Monitor"}
                  </button>
                )}
                <span
                  className={`badge ${
                    status?.llm_reachable
                      ? "badge-ok"
                      : progress?.stage === "error"
                      ? "badge-err"
                      : isModelLoading
                      ? "badge-warn"
                      : "badge-err"
                  }`}
                >
                  {status?.llm_reachable
                    ? "READY FOR INFERENCE"
                    : progress?.stage === "error"
                    ? "LOAD FAILED"
                    : isModelLoading
                    ? progress?.percent !== null && progress?.percent !== undefined
                      ? `LOADING · ${progress.percent}%`
                      : "MODEL LOADING"
                    : "NOT READY"}
                </span>
              </div>
            </div>

            <div className="stage-pipeline">
              <div className={stageStepClass(1)}>1. Engine Init</div>
              <div className={stageStepClass(2)}>2. Load Weights</div>
              <div className={stageStepClass(3)}>3. KV Cache &amp; Graphs</div>
              <div className={stageStepClass(4)}>4. Ready</div>
            </div>

            {(isModelLoading || status?.llm_reachable || progress?.stage === "error") && (
              <div className="progress-track" aria-label="Model loading progress">
                <div
                  className={`progress-fill ${
                    status?.llm_reachable
                      ? "ready"
                      : progress?.stage === "error"
                      ? "error"
                      : ""
                  }`}
                  style={{
                    width: `${
                      status?.llm_reachable
                        ? 100
                        : progress?.percent ?? (isModelLoading ? 8 : 0)
                    }%`,
                  }}
                />
              </div>
            )}

            <div className="row-between" style={{ marginTop: "0.5rem", fontSize: "0.78rem", color: "var(--text-muted)" }}>
              <div>
                {progress?.detail ? (
                  <>
                    <span>{progress.detail}</span>
                    {progress.eta ? (
                      <span className="mono" style={{ color: "var(--amber)", marginLeft: "0.45rem" }}>
                        ({progress.eta})
                      </span>
                    ) : null}
                  </>
                ) : !status?.llm_reachable && status?.error ? (
                  <span>Endpoint status: {status.error}</span>
                ) : (
                  <span>Click Start Tunnel and Start vLLM above to begin serving.</span>
                )}
              </div>
              {monitorEnabled && !status?.llm_reachable && (
                <span style={{ color: "var(--accent)", fontSize: "0.74rem" }}>
                  ● Auto-probing remote log &amp; GPUs every 4.5s
                </span>
              )}
            </div>

            {!status?.llm_reachable && status?.error && progress?.detail && (
              <div style={{ marginTop: "0.3rem", fontSize: "0.75rem", color: "var(--text-muted)" }}>
                Endpoint probe: <span className="mono">{status.error}</span>
              </div>
            )}

            {status?.gpus && status.gpus.length > 0 && (
              <div className="gpu-table-wrap">
                <table className="gpu-table">
                  <thead>
                    <tr>
                      <th>GPU</th>
                      <th>VRAM Used</th>
                      <th>VRAM Free</th>
                      <th>Utilization</th>
                      <th>Select</th>
                    </tr>
                  </thead>
                  <tbody>
                    {status.gpus.map((g) => (
                      <tr key={g.index}>
                        <td>GPU {g.index}</td>
                        <td>
                          {g.memory_used_mib} / {g.memory_total_mib} MiB
                        </td>
                        <td style={{ color: g.memory_free_mib >= 42000 ? "var(--emerald)" : "var(--text-muted)" }}>
                          {g.memory_free_mib} MiB
                        </td>
                        <td>{g.utilization_pct}%</td>
                        <td>
                          <button
                            type="button"
                            className={`pill-btn ${gpuOverride === String(g.index) ? "active" : ""}`}
                            onClick={() => setGpuOverride(String(g.index))}
                          >
                            {gpuOverride === String(g.index) ? "Selected" : "Use"}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            {progress?.log_tail && (
              <div style={{ marginTop: "0.75rem" }}>
                <button
                  type="button"
                  className="pill-btn"
                  onClick={() => setShowLogTail((prev) => !prev)}
                >
                  {showLogTail ? "Hide vllm_server.log" : "Show vllm_server.log"}
                </button>
                {showLogTail && (
                  <pre className="code-block" style={{ marginTop: "0.5rem", maxHeight: "260px", fontSize: "0.74rem" }}>
                    {progress.log_tail}
                  </pre>
                )}
              </div>
            )}
          </div>
        </>
      )}

      {config && activeMode === "openai_compatible" && (
        <div className="glass-card" style={{ marginBottom: "1.15rem" }}>
          <div className="row-between">
            <span className="field-label" style={{ marginBottom: 0 }}>
              OpenAI-Compatible Endpoint (/models)
            </span>
            <span className={`badge ${status?.llm_reachable ? "badge-ok" : "badge-err"}`}>
              {status?.llm_reachable ? "READY FOR INFERENCE" : "NOT READY"}
            </span>
          </div>
          <div
            className="mono"
            style={{
              fontSize: "0.84rem",
              marginTop: "0.45rem",
              color: status?.llm_reachable ? "var(--emerald)" : "var(--rose)",
            }}
          >
            {status?.llm_reachable
              ? `Model is ready for inference${
                  status.served_models?.length ? `: ${status.served_models.join(", ")}` : ""
                }`
              : status?.error || "Model is not ready for inference"}
          </div>
          <div style={{ marginTop: "0.35rem", fontSize: "0.78rem", color: "var(--text-muted)" }}>
            Active saved endpoint:{" "}
            <span className="mono">
              {status?.llm_base_url || status?.tunnel_url || config.llm_base_url || "(not set)"}
            </span>
          </div>
        </div>
      )}

      {config && (
        <form className="glass-card" onSubmit={handleSaveConfig}>
          <div className="row-between" style={{ marginBottom: "1rem" }}>
            <div>
              <strong>
                {activeMode === "openai_compatible"
                  ? "OpenAI-Compatible API Configuration (.env)"
                  : "Runtime & .env Configuration"}
              </strong>
              <div style={{ fontSize: "0.76rem", color: "var(--text-muted)", marginTop: "0.15rem" }}>
                Changes are persisted to <code>.env</code> and applied immediately to new jobs.
              </div>
            </div>
            <button type="submit" className="btn btn-primary" disabled={isAnyBusy}>
              {btnLabel("save", "Save & Test", "Saving…")}
            </button>
          </div>
          {resultBox("save")}

          <div className="form-grid" style={{ marginTop: "0.85rem" }}>
            <div>
              <label className="field-label">Base URL (LLM_BASE_URL)</label>
              <input
                className="input-glass mono"
                placeholder={
                  activeMode === "openai_compatible"
                    ? "https://api.openai.com/v1"
                    : "http://127.0.0.1:8002/v1"
                }
                value={config.llm_base_url}
                onChange={(e) => setConfig({ ...config, llm_base_url: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">API Key (LLM_API_KEY)</label>
              <div className="row-gap" style={{ flexWrap: "nowrap" }}>
                <input
                  type={showApiKey ? "text" : "password"}
                  className="input-glass mono"
                  placeholder={activeMode === "openai_compatible" ? "sk-..." : "none"}
                  value={config.llm_api_key}
                  onChange={(e) => setConfig({ ...config, llm_api_key: e.target.value })}
                />
                <button
                  type="button"
                  className="pill-btn"
                  style={{ whiteSpace: "nowrap" }}
                  onClick={() => setShowApiKey((prev) => !prev)}
                >
                  {showApiKey ? "Hide" : "Show"}
                </button>
              </div>
            </div>
            <div>
              <label className="field-label">Model ID (LLM_MODEL)</label>
              <input
                className="input-glass mono"
                placeholder={
                  activeMode === "openai_compatible"
                    ? "gpt-4o / deepseek-chat / ..."
                    : "gemma-4-31b-it-qat-w4a16-ct"
                }
                value={config.llm_model}
                onChange={(e) => setConfig({ ...config, llm_model: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">Max Context Tokens</label>
              <input
                type="number"
                className="input-glass mono"
                value={config.llm_max_context_tokens}
                onChange={(e) =>
                  setConfig({ ...config, llm_max_context_tokens: Number(e.target.value) || 32768 })
                }
              />
            </div>
            <div>
              <label className="field-label">Max Output Tokens</label>
              <input
                type="number"
                className="input-glass mono"
                value={config.llm_max_output_tokens}
                onChange={(e) =>
                  setConfig({ ...config, llm_max_output_tokens: Number(e.target.value) || 4096 })
                }
              />
            </div>
            <div>
              <label className="field-label">Temperature</label>
              <input
                type="number"
                step="0.1"
                min={0}
                max={2}
                className="input-glass mono"
                value={config.llm_temperature}
                onChange={(e) => {
                  const parsed = Number(e.target.value);
                  setConfig({
                    ...config,
                    llm_temperature: Number.isFinite(parsed) ? parsed : 0,
                  });
                }}
              />
            </div>

            {activeMode === "remote_vllm" && (
              <>
                <div>
                  <label className="field-label">Enable Thinking (vLLM)</label>
                  <select
                    className="select-glass mono"
                    value={config.llm_enable_thinking ? "true" : "false"}
                    onChange={(e) =>
                      setConfig({ ...config, llm_enable_thinking: e.target.value === "true" })
                    }
                  >
                    <option value="true">true</option>
                    <option value="false">false</option>
                  </select>
                </div>
                <div>
                  <label className="field-label">SSH Host (REMOTE_SSH_HOST)</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_ssh_host}
                    onChange={(e) => setConfig({ ...config, remote_ssh_host: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">SSH User (REMOTE_SSH_USER)</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_ssh_user}
                    onChange={(e) => setConfig({ ...config, remote_ssh_user: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">Remote Project Dir</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_project_dir}
                    onChange={(e) => setConfig({ ...config, remote_project_dir: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">Remote Model Path</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_model_path}
                    onChange={(e) => setConfig({ ...config, remote_model_path: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">Default GPU ID (VLLM_GPU_ID)</label>
                  <input
                    className="input-glass mono"
                    placeholder="auto (most free VRAM)"
                    value={config.vllm_gpu_id}
                    onChange={(e) => setConfig({ ...config, vllm_gpu_id: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">Tunnel Local Port</label>
                  <input
                    type="number"
                    className="input-glass mono"
                    value={config.tunnel_local_port}
                    onChange={(e) =>
                      setConfig({ ...config, tunnel_local_port: Number(e.target.value) || 8002 })
                    }
                  />
                </div>
                <div>
                  <label className="field-label">Tunnel Remote Port</label>
                  <input
                    type="number"
                    className="input-glass mono"
                    value={config.tunnel_remote_port}
                    onChange={(e) =>
                      setConfig({ ...config, tunnel_remote_port: Number(e.target.value) || 8002 })
                    }
                  />
                </div>
                <div>
                  <label className="field-label">GPU Memory Utilization</label>
                  <input
                    type="number"
                    step="0.05"
                    className="input-glass mono"
                    value={config.vllm_gpu_memory_utilization}
                    onChange={(e) =>
                      setConfig({
                        ...config,
                        vllm_gpu_memory_utilization: Number(e.target.value) || 0.85,
                      })
                    }
                  />
                </div>
                <div>
                  <label className="field-label">tmux Session Name</label>
                  <input
                    className="input-glass mono"
                    value={config.vllm_tmux_session}
                    onChange={(e) => setConfig({ ...config, vllm_tmux_session: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">Idle Auto-Stop (sec, 7200 = 2h)</label>
                  <input
                    type="number"
                    min={0}
                    max={86400}
                    className="input-glass mono"
                    value={config.vllm_idle_timeout_seconds ?? 7200}
                    onChange={(e) => {
                      const parsed = Number(e.target.value);
                      setConfig({
                        ...config,
                        vllm_idle_timeout_seconds:
                          Number.isFinite(parsed) && parsed >= 0 ? parsed : 7200,
                      });
                    }}
                  />
                </div>
              </>
            )}
          </div>
        </form>
      )}
    </div>
  );
};
