import React, { useEffect, useState } from "react";
import { apiClient } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { LLMConfigDTO, LLMStatusResponse } from "../types/api";

interface RemoteLLMViewProps {
  status: LLMStatusResponse | null;
  onStatusRefresh: (probeRemote?: boolean) => Promise<void>;
}

export const RemoteLLMView: React.FC<RemoteLLMViewProps> = ({ status, onStatusRefresh }) => {
  const [config, setConfig] = useState<LLMConfigDTO | null>(null);
  const [gpuOverride, setGpuOverride] = useState("");
  const [busy, setBusy] = useState<string | null>(null);
  const [banner, setBanner] = useState<{ ok: boolean; text: string } | null>(null);

  useEffect(() => {
    apiClient
      .getLLMConfig()
      .then(setConfig)
      .catch((err) => setBanner({ ok: false, text: String(err) }));
  }, []);

  const runAction = async (label: string, fn: () => Promise<{ ok: boolean; message: string }>) => {
    setBusy(label);
    setBanner(null);
    try {
      const res = await fn();
      setBanner({ ok: res.ok, text: res.message });
      await onStatusRefresh(false);
    } catch (err) {
      setBanner({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(null);
    }
  };

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!config) return;
    setBusy("save");
    setBanner(null);
    try {
      const saved = await apiClient.updateLLMConfig(config);
      setConfig(saved);
      setBanner({ ok: true, text: "Saved LLM, vLLM, and SSH tunnel settings to .env." });
      await onStatusRefresh(false);
    } catch (err) {
      setBanner({ ok: false, text: err instanceof Error ? err.message : String(err) });
    } finally {
      setBusy(null);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Remote LLM Inference &amp; Config</h1>
          <p className="page-subtitle">
            Control SSH port-forwarding, start/stop remote vLLM inference, and edit <code>.env</code> model parameters.
          </p>
        </div>
        <div className="row-gap">
          <button
            type="button"
            className="btn"
            disabled={busy !== null}
            onClick={() => onStatusRefresh(false)}
          >
            Check Health
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy !== null}
            onClick={() => onStatusRefresh(true)}
          >
            Probe Remote GPU &amp; tmux
          </button>
        </div>
      </div>

      {banner && (
        <div
          className="alert-banner"
          style={{
            borderColor: banner.ok ? "rgba(52,211,153,0.45)" : "rgba(251,113,133,0.45)",
            color: banner.ok ? "#a7f3d0" : "#fda4af",
          }}
        >
          {banner.text}
        </div>
      )}

      <div className="grid-cards">
        <div className="glass-card">
          <div className="row-between">
            <span className="field-label">SSH Tunnel</span>
            <StatusBadge status={status?.tunnel_running ? "ACTIVE" : "OFFLINE"} />
          </div>
          <div className="mono" style={{ fontSize: "0.84rem", marginTop: "0.4rem" }}>
            {status?.tunnel_url || "http://127.0.0.1:8002/v1"}
          </div>
          <div className="row-gap" style={{ marginTop: "0.85rem" }}>
            <button
              type="button"
              className="btn btn-success"
              disabled={busy !== null}
              onClick={() => runAction("start_tunnel", () => apiClient.startTunnel())}
            >
              {busy === "start_tunnel" ? "Starting..." : "Start Tunnel"}
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={busy !== null}
              onClick={() => runAction("stop_tunnel", () => apiClient.stopTunnel())}
            >
              Stop Tunnel
            </button>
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
              disabled={busy !== null}
              onClick={() => runAction("start_vllm", () => apiClient.startRemoteVLLM(gpuOverride))}
            >
              {busy === "start_vllm" ? "Starting..." : "Start vLLM"}
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={busy !== null}
              onClick={() => runAction("stop_vllm", () => apiClient.stopRemoteVLLM())}
            >
              Stop vLLM
            </button>
          </div>
          {status?.gpu_summary && (
            <pre className="code-block" style={{ marginTop: "0.65rem" }}>
              {status.gpu_summary}
            </pre>
          )}
        </div>
      </div>

      {config && (
        <form className="glass-card" onSubmit={handleSaveConfig}>
          <div className="row-between" style={{ marginBottom: "1rem" }}>
            <strong>Runtime &amp; .env Configuration</strong>
            <button type="submit" className="btn btn-primary" disabled={busy !== null}>
              {busy === "save" ? "Saving..." : "Save Configuration"}
            </button>
          </div>

          <div className="form-grid">
            <div>
              <label className="field-label">LLM_BASE_URL</label>
              <input
                className="input-glass mono"
                value={config.llm_base_url}
                onChange={(e) => setConfig({ ...config, llm_base_url: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">LLM_MODEL</label>
              <input
                className="input-glass mono"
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
                className="input-glass mono"
                value={config.llm_temperature}
                onChange={(e) =>
                  setConfig({ ...config, llm_temperature: Number(e.target.value) || 0 })
                }
              />
            </div>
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
          </div>
        </form>
      )}
    </div>
  );
};
