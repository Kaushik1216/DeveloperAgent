import React from "react";

export type ActionKey =
  | "check_health"
  | "probe_remote"
  | "start_tunnel"
  | "stop_tunnel"
  | "start_vllm"
  | "stop_vllm"
  | "save";

export interface ActionState {
  running: boolean;
  result: { ok: boolean; text: string } | null;
}

export const INITIAL_ACTIONS: Record<ActionKey, ActionState> = {
  check_health: { running: false, result: null },
  probe_remote: { running: false, result: null },
  start_tunnel: { running: false, result: null },
  stop_tunnel: { running: false, result: null },
  start_vllm: { running: false, result: null },
  stop_vllm: { running: false, result: null },
  save: { running: false, result: null },
};

export function renderBtnLabel(
  st: ActionState,
  idle: string,
  busyText: string
): React.ReactNode {
  if (st.running) {
    return (
      <>
        <span className="spinner" /> {busyText}
      </>
    );
  }
  return idle;
}

export function renderActionResult(st: ActionState): React.ReactNode {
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
}
