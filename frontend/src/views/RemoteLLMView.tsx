import React, { useCallback, useEffect, useState } from "react";
import { apiClient } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { LLMConfigDTO, LLMMode, LLMStatusResponse } from "../types/api";

interface RemoteLLMViewProps {
  status: LLMStatusResponse | null;
  onStatusRefresh: (probeRemote?: boolean) => Promise<void>;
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

export const RemoteLLMView: React.FC<RemoteLLMViewProps> = ({ status, onStatusRefresh }) => {
  const [config, setConfig] = useState<LLMConfigDTO | null>(null);
  const [savedConfig, setSavedConfig] = useState<LLMConfigDTO | null>(null);
  const [loadingConfig, setLoadingConfig] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [showApiKey, setShowApiKey] = useState(false);
  const [gpuOverride, setGpuOverride] = useState("");
  const [actionStates, setActionStates] = useState<Record<ActionKey, ActionState>>({
    check_health: { running: false, result: null },
    probe_remote: { running: false, result: null },
    start_tunnel: { running: false, result: null },
    stop_tunnel: { running: false, result: null },
    start_vllm: { running: false, result: null },
    stop_vllm: { running: false, result: null },
    save: { running: false, result: null },
  });

  const isAnyBusy = Object.values(actionStates).some((s) => s.running);
  const isDirty =
    config !== null &&
    savedConfig !== null &&
    JSON.stringify(config) !== JSON.stringify(savedConfig);

  useEffect(() => {
    setLoadingConfig(true);
    setLoadError(null);
    apiClient
      .getLLMConfig()
      .then((cfg) => {
        const normalized: LLMConfigDTO = {
          ...cfg,
          llm_mode: cfg.llm_mode || "remote_vllm",
        };
        setConfig(normalized);
        setSavedConfig(normalized);
      })
      .catch((err) => {
        setLoadError(err instanceof Error ? err.message : String(err));
      })
      .finally(() => {
        setLoadingConfig(false);
      });
  }, []);

  const runAction = useCallback(
    async (
      key: ActionKey,
      fn: () => Promise<{ ok: boolean; message: string }>,
      refreshAfter = false
    ) => {
      setActionStates((prev) => ({ ...prev, [key]: { running: true, result: null } }));
      try {
        const res = await fn();
        setActionStates((prev) => ({
          ...prev,
          [key]: { running: false, result: { ok: res.ok, text: res.message } },
        }));
        if (refreshAfter) {
          await onStatusRefresh(false);
        }
      } catch (err) {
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
    [onStatusRefresh]
  );

  const handleCheckHealth = useCallback(async () => {
    await runAction("check_health", async () => {
      const latest = await apiClient.getLLMStatus(false);
      await onStatusRefresh(false);
      if (latest.llm_reachable) {
        const modelsText = latest.served_models.length
          ? ` (${latest.served_models.slice(0, 3).join(", ")}${latest.served_models.length > 3 ? "…" : ""})`
          : "";
        return { ok: true, message: `Endpoint reachable${modelsText}` };
      }
      return {
        ok: false,
        message: latest.error || "Endpoint not reachable",
      };
    });
  }, [onStatusRefresh, runAction]);

  const handleProbeRemote = useCallback(async () => {
    await runAction("probe_remote", async () => {
      await onStatusRefresh(true);
      return { ok: true, message: "Remote probe completed" };
    });
  }, [onStatusRefresh, runAction]);

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!config) return;
    await runAction(
      "save",
      async () => {
        const saved = await apiClient.updateLLMConfig(config);
        const normalized: LLMConfigDTO = {
          ...saved,
          llm_mode: saved.llm_mode || "remote_vllm",
        };
        setConfig(normalized);
        setSavedConfig(normalized);
        return {
          ok: true,
          message:
            normalized.llm_mode === "openai_compatible"
              ? "Saved OpenAI-compatible LLM settings to .env."
              : "Saved LLM, vLLM, and SSH tunnel settings to .env.",
        };
      },
      true
    );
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
    const color = st.result.ok
      ? "rgba(52,211,153,0.15)"
      : "rgba(251,113,133,0.15)";
    const textColor = st.result.ok ? "#a7f3d0" : "#fda4af";
    const icon = st.result.ok ? "✓" : "✗";
    return (
      <div
        className="result-box"
        style={{
          borderColor: color,
          color: textColor,
          marginTop: "0.5rem",
          padding: "0.55rem 0.75rem",
          borderRadius: "6px",
          border: "1px dashed",
          fontSize: "0.82rem",
          background: "rgba(0,0,0,0.25)",
        }}
      >
        <span style={{ marginRight: "0.4rem", fontWeight: "bold" }}>{icon}</span>
        {st.result.text}
      </div>
    );
  };

  const activeMode: LLMMode = config?.llm_mode || "remote_vllm";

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
                Control SSH port-forwarding, start/stop remote vLLM inference, and edit{" "}
                <code>.env</code> model parameters.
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
            {btnLabel("check_health", "Check Health", "Checking…")}
          </button>
          {activeMode === "remote_vllm" && (
            <>
              <button
                type="button"
                className="btn btn-outline"
                disabled={isAnyBusy}
                onClick={handleProbeRemote}
              >
                {btnLabel("probe_remote", "Probe Remote GPU & tmux", "Probing…")}
              </button>
              {resultBox("probe_remote")}
            </>
          )}
          {resultBox("check_health")}
        </div>
      </div>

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
              <span className="field-label" style={{ marginBottom: "0.25rem" }}>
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
                onClick={() => setConfig({ ...config, llm_mode: "remote_vllm" })}
              >
                Remote vLLM (SSH + tmux)
              </button>
              <button
                type="button"
                className={`pill-btn ${activeMode === "openai_compatible" ? "active" : ""}`}
                onClick={() => setConfig({ ...config, llm_mode: "openai_compatible" })}
              >
                OpenAI-Compatible API
              </button>
            </div>
          </div>
          {isDirty && (
            <div style={{ marginTop: "0.65rem", fontSize: "0.78rem", color: "var(--amber)" }}>
              Unsaved configuration changes — click <strong>Save Configuration</strong> below to persist to{" "}
              <code>.env</code> and refresh status.
            </div>
          )}
        </div>
      )}

      {config && activeMode === "remote_vllm" && (
        <div className="grid-cards">
          <div className="glass-card">
            <div className="row-between">
              <span className="field-label">SSH Tunnel</span>
              <StatusBadge status={status?.tunnel_running ? "ACTIVE" : "OFFLINE"} />
            </div>
            <div className="mono" style={{ fontSize: "0.84rem", marginTop: "0.4rem" }}>
              {status?.tunnel_url || "http://127.0.0.1:8002/v1"}
            </div>
            <div style={{ marginTop: "0.35rem", fontSize: "0.78rem", color: "var(--text-muted)" }}>
              Local port: {status?.local_port_open ? "open" : "closed"}
              {status?.error && ` · ${status.error}`}
            </div>
            <div className="row-gap" style={{ marginTop: "0.85rem" }}>
              <button
                type="button"
                className="btn btn-success"
                disabled={isAnyBusy}
                onClick={() =>
                  runAction("start_tunnel", () => apiClient.startTunnel(), true)
                }
              >
                {btnLabel("start_tunnel", "Start Tunnel", "Starting tunnel…")}
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={isAnyBusy}
                onClick={() => runAction("stop_tunnel", () => apiClient.stopTunnel(), true)}
              >
                {btnLabel("stop_tunnel", "Stop Tunnel", "Stopping…")}
              </button>
              {resultBox("start_tunnel")}
              {resultBox("stop_tunnel")}
            </div>
          </div>

          <div className="glass-card">
            <div className="row-between">
              <span className="field-label">vLLM Endpoint (/v1/models)</span>
              <StatusBadge status={status?.llm_reachable ? "REACHABLE" : "OFFLINE"} />
            </div>
            <div className="mono" style={{ fontSize: "0.82rem", marginTop: "0.4rem", color: "var(--accent)" }}>
              {status?.served_models?.length
                ? status.served_models.join(", ")
                : status?.error || "Not reachable"}
            </div>
          </div>

          <div className="glass-card">
            <div className="row-between">
              <span className="field-label">Remote vLLM Server (tmux)</span>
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
            <div className="row-gap" style={{ marginTop: "0.55rem" }}>
              <input
                className="input-glass mono"
                style={{ width: "110px" }}
                placeholder="GPU ID (auto)"
                value={gpuOverride}
                onChange={(e) => setGpuOverride(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-primary"
                disabled={isAnyBusy}
                onClick={() =>
                  runAction("start_vllm", () => apiClient.startRemoteVLLM(gpuOverride), true)
                }
              >
                {btnLabel("start_vllm", "Start vLLM", "Starting vLLM…")}
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={isAnyBusy}
                onClick={() => runAction("stop_vllm", () => apiClient.stopRemoteVLLM(), true)}
              >
                {btnLabel("stop_vllm", "Stop vLLM", "Stopping…")}
              </button>
              {resultBox("start_vllm")}
              {resultBox("stop_vllm")}
              {status?.gpu_summary && (
                <div style={{ marginTop: "0.65rem" }}>
                  <div className="field-label" style={{ fontSize: "0.78rem", marginBottom: "0.35rem" }}>
                    GPU Summary (nvidia-smi)
                  </div>
                  <pre className="code-block" style={{ margin: 0, fontSize: "0.78rem" }}>
                    {status.gpu_summary}
                  </pre>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {config && activeMode === "openai_compatible" && (
        <div className="glass-card" style={{ marginBottom: "1.15rem" }}>
          <div className="row-between">
            <span className="field-label">OpenAI-Compatible Endpoint (/models)</span>
            <StatusBadge status={status?.llm_reachable ? "REACHABLE" : "OFFLINE"} />
          </div>
          <div className="mono" style={{ fontSize: "0.82rem", marginTop: "0.4rem", color: "var(--accent)" }}>
            {status?.served_models?.length
              ? status.served_models.join(", ")
              : status?.llm_reachable
              ? "Connected"
              : status?.error || "Not reachable"}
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
            <strong>
              {activeMode === "openai_compatible"
                ? "OpenAI-Compatible API Configuration (.env)"
                : "Runtime & .env Configuration"}
            </strong>
            <button type="submit" className="btn btn-primary" disabled={isAnyBusy}>
              {btnLabel("save", "Save Configuration", "Saving…")}
            </button>
          </div>
          {resultBox("save")}

          <div className="form-grid" style={{ marginTop: "0.75rem" }}>
            <div>
              <label className="field-label">LLM_BASE_URL</label>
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
              <label className="field-label">LLM_API_KEY</label>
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
              <label className="field-label">LLM_MODEL</label>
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
              <label className="field-label">LLM_MAX_CONTEXT_TOKENS</label>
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
              <label className="field-label">LLM_MAX_OUTPUT_TOKENS</label>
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
              <label className="field-label">LLM_TEMPERATURE</label>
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
                  <label className="field-label">LLM_ENABLE_THINKING</label>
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
                  <label className="field-label">REMOTE_SSH_HOST</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_ssh_host}
                    onChange={(e) => setConfig({ ...config, remote_ssh_host: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">REMOTE_SSH_USER</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_ssh_user}
                    onChange={(e) => setConfig({ ...config, remote_ssh_user: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">REMOTE_PROJECT_DIR</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_project_dir}
                    onChange={(e) => setConfig({ ...config, remote_project_dir: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">REMOTE_MODEL_PATH</label>
                  <input
                    className="input-glass mono"
                    value={config.remote_model_path}
                    onChange={(e) => setConfig({ ...config, remote_model_path: e.target.value })}
                  />
                </div>
                <div>
                  <label className="field-label">TUNNEL_LOCAL_PORT</label>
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
                  <label className="field-label">TUNNEL_REMOTE_PORT</label>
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
                  <label className="field-label">VLLM_GPU_MEMORY_UTILIZATION</label>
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
                  <label className="field-label">VLLM_TMUX_SESSION</label>
                  <input
                    className="input-glass mono"
                    value={config.vllm_tmux_session}
                    onChange={(e) => setConfig({ ...config, vllm_tmux_session: e.target.value })}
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
