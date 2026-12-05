import React from "react";

export const StatusBadge: React.FC<{ status: string }> = ({ status }) => {
  const upper = status.toUpperCase();
  let cls = "badge-warn";
  if (["COMPLETED", "OK", "REACHABLE", "ACTIVE"].includes(upper)) {
    cls = "badge-ok";
  } else if (["RUNNING", "QUEUED", "TOOL_CALLS", "FINAL_ANSWER"].includes(upper)) {
    cls = "badge-run";
  } else if (["FAILED", "ERROR", "STALLED", "MAX_STEPS", "PARSE_ERROR", "OFFLINE"].includes(upper)) {
    cls = "badge-err";
  }
  return <span className={`badge ${cls}`}>{upper}</span>;
};
