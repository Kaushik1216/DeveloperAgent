import React, { useCallback, useEffect, useRef, useState } from "react";
import { apiClient } from "../api/client";
import { LLMConfigForm } from "../components/llm/LLMConfigForm";
import { ModelReadinessPanel } from "../components/llm/ModelReadinessPanel";
import {
  INITIAL_ACTIONS,
  renderActionResult,
  renderBtnLabel,
  type ActionKey,
  type ActionState,
} from "../components/llm/shared";
import { StatusBadge } from "../components/StatusBadge";
import type { LLMConfigDTO, LLMMode, LLMStatusResponse } from "../types/api";

interface RemoteLLMViewProps {
  status: LLMStatusResponse | null;
  onStatusRefresh: (probeRemote?: boolean) => Promise<LLMStatusResponse | null>;
}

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
    setActionStates(INITIAL_ACTIONS);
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
            {renderBtnLabel(actionStates.check_health, "Check Endpoint", "Checking…")}
          </button>
          {activeMode === "remote_vllm" && (
            <button
              type="button"
              className="btn btn-outline"
              disabled={isAnyBusy}
              onClick={handleProbeRemote}
            >
              {renderBtnLabel(actionStates.probe_remote, "Probe Remote GPU & Logs", "Probing…")}
            </button>
          )}
        </div>
      </div>

      {(actionStates.check_health.result || actionStates.probe_remote.result) && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.4rem", marginBottom: "1rem" }}>
          {renderActionResult(actionStates.check_health)}
          {activeMode === "remote_vllm" && renderActionResult(actionStates.probe_remote)}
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
        <div className="grid-2-equal">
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
                onClick={() => runAction("start_tunnel", () => apiClient.startTunnel(), "health")}
              >
                {renderBtnLabel(actionStates.start_tunnel, "Start Tunnel", "Starting…")}
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={isAnyBusy}
                onClick={() => runAction("stop_tunnel", () => apiClient.stopTunnel(), "health")}
              >
                {renderBtnLabel(actionStates.stop_tunnel, "Stop Tunnel", "Stopping…")}
              </button>
            </div>
            {renderActionResult(actionStates.start_tunnel)}
            {renderActionResult(actionStates.stop_tunnel)}
          </div>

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
                {renderBtnLabel(actionStates.start_vllm, "Start vLLM", "Starting vLLM…")}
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
                {renderBtnLabel(actionStates.stop_vllm, "Stop vLLM", "Stopping…")}
              </button>
            </div>
            {renderActionResult(actionStates.start_vllm)}
            {renderActionResult(actionStates.stop_vllm)}
          </div>
        </div>
      )}

      {config && (
        <ModelReadinessPanel
          activeMode={activeMode}
          config={config}
          status={status}
          isStartingVllm={actionStates.start_vllm.running}
          monitorEnabled={monitorEnabled}
          onToggleMonitor={() => setMonitorEnabled((prev) => !prev)}
          showLogTail={showLogTail}
          onToggleLogTail={() => setShowLogTail((prev) => !prev)}
          gpuOverride={gpuOverride}
          onSelectGpu={setGpuOverride}
          onSelectModel={(modelId) => setConfig({ ...config, llm_model: modelId })}
        />
      )}

      {config && (
        <LLMConfigForm
          config={config}
          activeMode={activeMode}
          isDirty={isDirty}
          isBusy={isAnyBusy}
          showApiKey={showApiKey}
          saveState={actionStates.save}
          onToggleShowApiKey={() => setShowApiKey((prev) => !prev)}
          onChange={setConfig}
          onReset={() => {
            if (savedConfig) setConfig(savedConfig);
          }}
          onSubmit={handleSaveConfig}
        />
      )}
    </div>
  );
};
