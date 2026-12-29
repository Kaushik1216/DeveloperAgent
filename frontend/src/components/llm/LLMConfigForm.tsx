import React from "react";
import type { LLMConfigDTO, LLMMode, RemoteModelPreset } from "../../types/api";
import { renderActionResult, renderBtnLabel, type ActionState } from "./shared";

const OPENAI_COMPAT_PRESETS: Array<{
  label: string;
  baseUrl: string;
  model: string;
}> = [
  { label: "OpenAI", baseUrl: "https://api.openai.com/v1", model: "gpt-4o" },
  { label: "OpenRouter", baseUrl: "https://openrouter.ai/api/v1", model: "google/gemini-2.5-pro" },
  {
    label: "Gemini (OpenAI API)",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    model: "gemini-2.5-pro",
  },
  { label: "DeepSeek", baseUrl: "https://api.deepseek.com/v1", model: "deepseek-chat" },
  { label: "Ollama (Local)", baseUrl: "http://127.0.0.1:11434/v1", model: "qwen2.5-coder:32b" },
  { label: "LM Studio (Local)", baseUrl: "http://127.0.0.1:1234/v1", model: "local-model" },
];

interface LLMConfigFormProps {
  config: LLMConfigDTO;
  activeMode: LLMMode;
  isDirty: boolean;
  isBusy: boolean;
  showApiKey: boolean;
  saveState: ActionState;
  modelPresets?: RemoteModelPreset[];
  onSelectModelPreset?: (modelId: string) => void;
  onToggleShowApiKey: () => void;
  onChange: (next: LLMConfigDTO) => void;
  onReset: () => void;
  onSubmit: (e: React.FormEvent) => void;
}

export const LLMConfigForm: React.FC<LLMConfigFormProps> = ({
  config,
  activeMode,
  isDirty,
  isBusy,
  showApiKey,
  saveState,
  modelPresets = [],
  onSelectModelPreset,
  onToggleShowApiKey,
  onChange,
  onReset,
  onSubmit,
}) => {
  return (
    <form className="glass-card" onSubmit={onSubmit}>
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
        <div className="row-gap">
          {isDirty && (
            <button type="button" className="btn" disabled={isBusy} onClick={onReset}>
              Reset Changes
            </button>
          )}
          <button type="submit" className="btn btn-primary" disabled={isBusy}>
            {renderBtnLabel(saveState, "Save & Test", "Saving…")}
          </button>
        </div>
      </div>
      {renderActionResult(saveState)}

      {activeMode === "openai_compatible" && (
        <div style={{ marginTop: "0.75rem", marginBottom: "0.25rem" }}>
          <span className="field-label">Quick Provider Presets</span>
          <div className="row-gap">
            {OPENAI_COMPAT_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                className={`pill-btn ${config.llm_base_url === preset.baseUrl ? "active" : ""}`}
                onClick={() =>
                  onChange({
                    ...config,
                    llm_base_url: preset.baseUrl,
                    llm_model: preset.model,
                  })
                }
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>
      )}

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
            onChange={(e) => onChange({ ...config, llm_base_url: e.target.value })}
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
              onChange={(e) => onChange({ ...config, llm_api_key: e.target.value })}
            />
            <button
              type="button"
              className="pill-btn"
              style={{ whiteSpace: "nowrap" }}
              onClick={onToggleShowApiKey}
            >
              {showApiKey ? "Hide" : "Show"}
            </button>
          </div>
        </div>
        <div>
          <label className="field-label">Model ID (LLM_MODEL)</label>
          {activeMode === "remote_vllm" && modelPresets.length > 0 && (
            <div className="row-gap" style={{ marginBottom: "0.45rem" }}>
              {modelPresets.map((preset) => (
                <button
                  key={preset.model_id}
                  type="button"
                  className={`pill-btn ${config.llm_model === preset.model_id ? "active" : ""}`}
                  title={`Script: ${preset.script}`}
                  onClick={() => {
                    if (onSelectModelPreset) {
                      onSelectModelPreset(preset.model_id);
                    } else {
                      onChange({
                        ...config,
                        llm_model: preset.model_id,
                        vllm_served_model_name: preset.model_id,
                        vllm_tmux_session: preset.tmux_session,
                        remote_model_path: preset.model_path,
                      });
                    }
                  }}
                >
                  {preset.label}
                </button>
              ))}
            </div>
          )}
          <input
            className="input-glass mono"
            placeholder={
              activeMode === "openai_compatible"
                ? "gpt-4o / deepseek-chat / ..."
                : "gemma-4-31b-it-qat-w4a16-ct"
            }
            value={config.llm_model}
            onChange={(e) =>
              onChange({
                ...config,
                llm_model: e.target.value,
                ...(activeMode === "remote_vllm"
                  ? { vllm_served_model_name: e.target.value }
                  : {}),
              })
            }
          />
        </div>
        <div>
          <label className="field-label">
            Max Context Length (LLM_MAX_CONTEXT_TOKENS){" "}
            <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
              ({config.llm_max_context_tokens.toLocaleString()})
            </span>
          </label>
          <div className="row-gap" style={{ marginBottom: "0.45rem" }}>
            {[
              { label: "16K", value: 16384 },
              { label: "32K", value: 32768 },
              { label: "64K", value: 65536 },
              { label: "128K", value: 131072 },
              { label: "256K", value: 262144 },
            ].map((opt) => (
              <button
                key={opt.label}
                type="button"
                className={`pill-btn ${config.llm_max_context_tokens === opt.value ? "active" : ""}`}
                onClick={() =>
                  onChange({
                    ...config,
                    llm_max_context_tokens: opt.value,
                    ...(activeMode === "remote_vllm" ? { vllm_max_model_len: opt.value } : {}),
                  })
                }
              >
                {opt.label}
              </button>
            ))}
          </div>
          <input
            type="number"
            className="input-glass mono"
            value={config.llm_max_context_tokens}
            onChange={(e) =>
              onChange({ ...config, llm_max_context_tokens: Number(e.target.value) || 32768 })
            }
          />
        </div>
        <div>
          <label className="field-label">
            Max Output Tokens (LLM_MAX_OUTPUT_TOKENS){" "}
            <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
              ({config.llm_max_output_tokens.toLocaleString()})
            </span>
          </label>
          <div className="row-gap" style={{ marginBottom: "0.45rem" }}>
            {[
              { label: "4K", value: 4096 },
              { label: "8K", value: 8192 },
              { label: "16K", value: 16384 },
              { label: "32K", value: 32768 },
            ].map((opt) => (
              <button
                key={opt.label}
                type="button"
                className={`pill-btn ${config.llm_max_output_tokens === opt.value ? "active" : ""}`}
                onClick={() => onChange({ ...config, llm_max_output_tokens: opt.value })}
              >
                {opt.label}
              </button>
            ))}
          </div>
          <input
            type="number"
            className="input-glass mono"
            value={config.llm_max_output_tokens}
            onChange={(e) =>
              onChange({ ...config, llm_max_output_tokens: Number(e.target.value) || 4096 })
            }
          />
          <div style={{ marginTop: "0.3rem", fontSize: "0.72rem", color: "var(--text-muted)" }}>
            Effective prompt budget:{" "}
            <span className="mono" style={{ color: "var(--emerald)" }}>
              {Math.max(
                1024,
                config.llm_max_context_tokens - config.llm_max_output_tokens - 512
              ).toLocaleString()}{" "}
              tokens
            </span>
          </div>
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
              onChange({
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
                  onChange({ ...config, llm_enable_thinking: e.target.value === "true" })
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
                onChange={(e) => onChange({ ...config, remote_ssh_host: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">SSH User (REMOTE_SSH_USER)</label>
              <input
                className="input-glass mono"
                value={config.remote_ssh_user}
                onChange={(e) => onChange({ ...config, remote_ssh_user: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">Remote Project Dir</label>
              <input
                className="input-glass mono"
                value={config.remote_project_dir}
                onChange={(e) => onChange({ ...config, remote_project_dir: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">Remote Model Path</label>
              <input
                className="input-glass mono"
                value={config.remote_model_path}
                onChange={(e) => onChange({ ...config, remote_model_path: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">Default GPU ID (VLLM_GPU_ID)</label>
              <input
                className="input-glass mono"
                placeholder="auto (most free VRAM)"
                value={config.vllm_gpu_id}
                onChange={(e) => onChange({ ...config, vllm_gpu_id: e.target.value })}
              />
            </div>
            <div>
              <label className="field-label">Tunnel Local Port</label>
              <input
                type="number"
                className="input-glass mono"
                value={config.tunnel_local_port}
                onChange={(e) =>
                  onChange({ ...config, tunnel_local_port: Number(e.target.value) || 8002 })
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
                  onChange({ ...config, tunnel_remote_port: Number(e.target.value) || 8002 })
                }
              />
            </div>
            <div>
              <label className="field-label">
                Remote vLLM Max Len (VLLM_MAX_MODEL_LEN){" "}
                <span className="mono" style={{ color: "var(--accent)", fontWeight: 500 }}>
                  ({config.vllm_max_model_len.toLocaleString()})
                </span>
              </label>
              <div className="row-gap" style={{ marginBottom: "0.45rem" }}>
                {[
                  { label: "16K", value: 16384 },
                  { label: "32K", value: 32768 },
                  { label: "64K", value: 65536 },
                  { label: "128K", value: 131072 },
                  { label: "256K", value: 262144 },
                ].map((opt) => (
                  <button
                    key={opt.label}
                    type="button"
                    className={`pill-btn ${config.vllm_max_model_len === opt.value ? "active" : ""}`}
                    onClick={() => onChange({ ...config, vllm_max_model_len: opt.value })}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
              <input
                type="number"
                className="input-glass mono"
                value={config.vllm_max_model_len}
                onChange={(e) =>
                  onChange({
                    ...config,
                    vllm_max_model_len: Number(e.target.value) || 32768,
                  })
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
                  onChange({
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
                onChange={(e) => onChange({ ...config, vllm_tmux_session: e.target.value })}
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
                  onChange({
                    ...config,
                    vllm_idle_timeout_seconds: Number.isFinite(parsed) && parsed >= 0 ? parsed : 7200,
                  });
                }}
              />
            </div>
          </>
        )}
      </div>
    </form>
  );
};
