import React from "react";
import type { LLMConfigDTO, LLMMode, LLMStatusResponse } from "../../types/api";

const STAGE_ORDER: Record<string, number> = {
  idle: 0,
  starting: 1,
  loading_weights: 2,
  kv_cache: 3,
  cuda_graphs: 3,
  ready: 4,
  error: 1,
};

interface ModelReadinessPanelProps {
  activeMode: LLMMode;
  config: LLMConfigDTO;
  status: LLMStatusResponse | null;
  isStartingVllm: boolean;
  monitorEnabled: boolean;
  onToggleMonitor: () => void;
  showLogTail: boolean;
  onToggleLogTail: () => void;
  gpuOverride: string;
  onSelectGpu: (gpuIdx: string) => void;
  onSelectModel?: (modelId: string) => void;
}

export const ModelReadinessPanel: React.FC<ModelReadinessPanelProps> = ({
  activeMode,
  config,
  status,
  isStartingVllm,
  monitorEnabled,
  onToggleMonitor,
  showLogTail,
  onToggleLogTail,
  gpuOverride,
  onSelectGpu,
  onSelectModel,
}) => {
  const progress = status?.loading_progress ?? null;
  const tmuxActive = status?.remote_tmux_active === true;
  const isModelLoading =
    activeMode === "remote_vllm" &&
    !status?.llm_reachable &&
    (tmuxActive || isStartingVllm);

  const stageStepClass = (stepNum: number) => {
    if (status?.llm_reachable) return "stage-step done";
    if (progress?.stage === "error") {
      return stepNum === 1 ? "stage-step error" : "stage-step";
    }
    if (!tmuxActive && !isStartingVllm) return "stage-step";
    const cur = STAGE_ORDER[progress?.stage || "starting"] ?? 1;
    if (stepNum < cur) return "stage-step done";
    if (stepNum === cur) return "stage-step active";
    return "stage-step";
  };

  if (activeMode === "openai_compatible") {
    return (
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
                status.served_models?.length ? `: ${status.served_models.slice(0, 5).join(", ")}${status.served_models.length > 5 ? "…" : ""}` : ""
              }`
            : status?.error || "Model is not ready for inference"}
        </div>
        <div style={{ marginTop: "0.35rem", fontSize: "0.78rem", color: "var(--text-muted)" }}>
          Active saved endpoint:{" "}
          <span className="mono">
            {status?.llm_base_url || status?.tunnel_url || config.llm_base_url || "(not set)"}
          </span>
        </div>
        {status?.served_models && status.served_models.length > 0 && onSelectModel && (
          <div style={{ marginTop: "0.65rem" }}>
            <span className="field-label">Served Models (click to fill Model ID)</span>
            <div className="row-gap">
              {status.served_models.slice(0, 12).map((m) => (
                <button
                  key={m}
                  type="button"
                  className={`pill-btn mono ${config.llm_model === m ? "active" : ""}`}
                  onClick={() => onSelectModel(m)}
                >
                  {m}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    );
  }

  return (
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
            <button type="button" className="pill-btn" onClick={onToggleMonitor}>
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
                status?.llm_reachable ? 100 : progress?.percent ?? (isModelLoading ? 8 : 0)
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
                      onClick={() => onSelectGpu(String(g.index))}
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
          <button type="button" className="pill-btn" onClick={onToggleLogTail}>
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
  );
};
