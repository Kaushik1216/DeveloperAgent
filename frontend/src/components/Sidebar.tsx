import React from "react";
import type { LLMStatusResponse, ViewKey } from "../types/api";
import { StatusBadge } from "./StatusBadge";

interface SidebarProps {
  activeView: ViewKey;
  onSelectView: (view: ViewKey) => void;
  taskCount: number;
  jobCount: number;
  runningJobs: number;
  llmStatus: LLMStatusResponse | null;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeView,
  onSelectView,
  taskCount,
  jobCount,
  runningJobs,
  llmStatus,
}) => {
  const navItems: Array<{ key: ViewKey; label: string; pill?: string }> = [
    { key: "tasks", label: "Tasks & Job Builder", pill: String(taskCount) },
    {
      key: "jobs",
      label: "Jobs & Disk Folders",
      pill: runningJobs > 0 ? `${runningJobs} live` : String(jobCount),
    },
    { key: "observability", label: "Step Observability" },
    { key: "llm", label: "LLM & Config" },
  ];

  return (
    <aside className="glass-sidebar">
      <div>
        <div className="brand-box">
          <div className="brand-title">
            <span className="brand-dot" />
            <span>Developer Agent</span>
          </div>
          <div className="brand-sub">Zero-Framework Control &amp; Observability</div>
        </div>

        <nav className="nav-stack" aria-label="Portal Navigation">
          {navItems.map((item) => (
            <button
              key={item.key}
              type="button"
              className={`nav-btn ${activeView === item.key ? "active" : ""}`}
              onClick={() => onSelectView(item.key)}
            >
              <span>{item.label}</span>
              {item.pill !== undefined && <span className="nav-pill">{item.pill}</span>}
            </button>
          ))}
        </nav>
      </div>

      <div
        className="sidebar-footer"
        role="button"
        tabIndex={0}
        onClick={() => onSelectView("llm")}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") onSelectView("llm");
        }}
        style={{ cursor: "pointer" }}
        title="Click to open LLM & Config"
      >
        <div className="row-between">
          <span className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
            LLM Mode
          </span>
          <span className="badge badge-run">
            {llmStatus?.llm_mode === "openai_compatible" ? "OPENAI-COMPAT" : "REMOTE vLLM"}
          </span>
        </div>
        <div className="row-between">
          <span className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
            LLM Endpoint
          </span>
          <StatusBadge status={llmStatus?.llm_reachable ? "REACHABLE" : "OFFLINE"} />
        </div>
        {llmStatus?.llm_mode !== "openai_compatible" && (
          <div className="row-between">
            <span className="mono" style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
              SSH Tunnel
            </span>
            <StatusBadge status={llmStatus?.tunnel_running ? "ACTIVE" : "OFFLINE"} />
          </div>
        )}
        {llmStatus?.served_models?.length ? (
          <div className="mono" style={{ fontSize: "0.72rem", color: "var(--accent)", wordBreak: "break-all" }}>
            {llmStatus.served_models[0]}
          </div>
        ) : null}
      </div>
    </aside>
  );
};
