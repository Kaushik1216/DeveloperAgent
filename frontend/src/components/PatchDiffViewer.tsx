import React, { useMemo, useState } from "react";
import type { TaskRunRecord } from "../types/api";
import {
  buildSideBySideRows,
  parseUnifiedDiff,
  type DiffChangeType,
  type DiffFileChange,
} from "../utils/diffParser";

interface PatchDiffViewerProps {
  patch: string;
  taskStatus: TaskRunRecord["status"];
  taskLabel?: string;
  failureReason?: string | null;
  downloadUrl?: string;
  defaultExpanded?: boolean;
}

type DiffViewMode = "split" | "unified" | "raw";

function changeBadgeClass(changeType: DiffChangeType): string {
  switch (changeType) {
    case "added":
      return "badge badge-ok";
    case "deleted":
      return "badge badge-err";
    case "renamed":
      return "badge badge-warn";
    default:
      return "badge badge-run";
  }
}

export const PatchDiffViewer: React.FC<PatchDiffViewerProps> = ({
  patch,
  taskStatus,
  taskLabel,
  failureReason,
  downloadUrl,
  defaultExpanded = true,
}) => {
  const [viewMode, setViewMode] = useState<DiffViewMode>("split");
  const [expanded, setExpanded] = useState<boolean>(defaultExpanded);
  const [copied, setCopied] = useState<boolean>(false);

  const trimmedPatch = (patch || "").trim();
  const files: DiffFileChange[] = useMemo(
    () => (trimmedPatch ? parseUnifiedDiff(trimmedPatch) : []),
    [trimmedPatch]
  );

  const totals = useMemo(
    () =>
      files.reduce(
        (acc, f) => ({
          additions: acc.additions + f.additions,
          deletions: acc.deletions + f.deletions,
        }),
        { additions: 0, deletions: 0 }
      ),
    [files]
  );

  const isInFlight = taskStatus === "RUNNING" || taskStatus === "PENDING";

  const handleCopy = async () => {
    if (!trimmedPatch) return;
    try {
      await navigator.clipboard.writeText(patch);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      /* clipboard may be blocked in non-HTTPS contexts */
    }
  };

  return (
    <div className="glass-card" style={{ marginTop: "1rem" }}>
      <div className="row-between" style={{ marginBottom: expanded ? "0.85rem" : 0 }}>
        <div className="row-gap" style={{ flexWrap: "wrap" }}>
          <strong style={{ fontSize: "1.02rem" }}>Final Created Diff</strong>
          {taskLabel && (
            <span className="mono" style={{ fontSize: "0.78rem", color: "var(--accent)" }}>
              {taskLabel}
            </span>
          )}
          {isInFlight ? (
            <span className="badge badge-run">PENDING</span>
          ) : !trimmedPatch ? (
            <span className="badge badge-warn">NO PATCH CREATED</span>
          ) : (
            <>
              <span className="nav-pill">
                {files.length} file{files.length === 1 ? "" : "s"} changed
              </span>
              <span className="nav-pill mono" style={{ color: "var(--emerald)" }}>
                +{totals.additions}
              </span>
              <span className="nav-pill mono" style={{ color: "var(--rose)" }}>
                -{totals.deletions}
              </span>
            </>
          )}
        </div>

        <div className="row-gap">
          {trimmedPatch && expanded && (
            <>
              <button
                type="button"
                className={`pill-btn ${viewMode === "split" ? "active" : ""}`}
                onClick={() => setViewMode("split")}
              >
                Before / After
              </button>
              <button
                type="button"
                className={`pill-btn ${viewMode === "unified" ? "active" : ""}`}
                onClick={() => setViewMode("unified")}
              >
                Unified
              </button>
              <button
                type="button"
                className={`pill-btn ${viewMode === "raw" ? "active" : ""}`}
                onClick={() => setViewMode("raw")}
              >
                Raw Diff
              </button>
              <button type="button" className="pill-btn" onClick={handleCopy}>
                {copied ? "Copied!" : "Copy Patch"}
              </button>
              {downloadUrl && (
                <a className="pill-btn" href={downloadUrl} download style={{ textDecoration: "none" }}>
                  Download .diff
                </a>
              )}
            </>
          )}
          <button
            type="button"
            className="pill-btn"
            onClick={() => setExpanded((v) => !v)}
          >
            {expanded ? "Collapse" : "Expand"}
          </button>
        </div>
      </div>

      {!expanded ? null : isInFlight ? (
        <div className="diff-empty-box">
          Task is currently <strong>{taskStatus}</strong>. The final created diff (<code>patch.diff</code>)
          will appear here automatically once agent execution completes.
        </div>
      ) : !trimmedPatch ? (
        <div className="diff-empty-box">
          <div>
            <strong>No patch was created by the agent</strong> (0 files modified or added in the sandbox).
          </div>
          {failureReason && (
            <div style={{ marginTop: "0.35rem", color: "var(--rose)", fontSize: "0.8rem" }}>
              Reason: {failureReason}
            </div>
          )}
        </div>
      ) : viewMode === "raw" ? (
        <pre className="code-block" style={{ maxHeight: "560px" }}>
          {patch}
        </pre>
      ) : files.length === 0 ? (
        <div>
          <div className="diff-empty-box" style={{ marginBottom: "0.6rem" }}>
            Patch text was recorded, but no standard file hunks were parsed. Showing raw diff below:
          </div>
          <pre className="code-block">{patch}</pre>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
          {files.map((file, fIdx) => (
            <div key={`${file.displayPath}-${fIdx}`} className="diff-file-card">
              <div className="diff-file-header">
                <div className="row-gap">
                  <span className={changeBadgeClass(file.changeType)}>
                    {file.changeType.toUpperCase()}
                  </span>
                  <span className="mono" style={{ fontSize: "0.84rem", fontWeight: 600 }}>
                    {file.changeType === "renamed" && file.oldPath !== file.newPath
                      ? `${file.oldPath} -> ${file.newPath}`
                      : file.displayPath}
                  </span>
                </div>
                <div className="row-gap mono" style={{ fontSize: "0.75rem" }}>
                  <span style={{ color: "var(--emerald)" }}>+{file.additions}</span>
                  <span style={{ color: "var(--rose)" }}>-{file.deletions}</span>
                </div>
              </div>

              {file.isBinary ? (
                <div className="diff-empty-box" style={{ margin: "0.65rem" }}>
                  Binary file changed — text preview unavailable.
                </div>
              ) : file.hunks.length === 0 ? (
                <div className="diff-empty-box" style={{ margin: "0.65rem" }}>
                  File metadata changed without line hunks (e.g. empty file or mode/rename change).
                </div>
              ) : viewMode === "split" ? (
                <div className="diff-table-wrap">
                  <table className="diff-table diff-split-table">
                    <thead>
                      <tr>
                        <th className="diff-ln-col">#</th>
                        <th>Previously (Before)</th>
                        <th className="diff-ln-col">#</th>
                        <th>After Agent Execution</th>
                      </tr>
                    </thead>
                    <tbody>
                      {file.changeType === "added" && (
                        <tr className="diff-meta-row">
                          <td className="diff-ln" />
                          <td className="diff-meta-cell">
                            (File did not exist before agent execution)
                          </td>
                          <td className="diff-ln" />
                          <td className="diff-meta-cell" style={{ color: "var(--emerald)" }}>
                            Created new file: {file.displayPath}
                          </td>
                        </tr>
                      )}
                      {file.changeType === "deleted" && (
                        <tr className="diff-meta-row">
                          <td className="diff-ln" />
                          <td className="diff-meta-cell" style={{ color: "var(--rose)" }}>
                            Existed before agent execution: {file.oldPath}
                          </td>
                          <td className="diff-ln" />
                          <td className="diff-meta-cell">(File deleted by agent)</td>
                        </tr>
                      )}
                      {file.hunks.map((hunk, hIdx) => {
                        const rows = buildSideBySideRows(hunk);
                        return (
                          <React.Fragment key={hIdx}>
                            <tr className="diff-hunk-row">
                              <td colSpan={4} className="mono">
                                {hunk.header}
                              </td>
                            </tr>
                            {rows.map((row, rIdx) => (
                              <tr key={rIdx}>
                                <td
                                  className={`diff-ln ${
                                    row.left?.kind === "del"
                                      ? "diff-cell-del"
                                      : row.left === null
                                        ? "diff-cell-empty"
                                        : ""
                                  }`}
                                >
                                  {row.left?.lineNo ?? ""}
                                </td>
                                <td
                                  className={`diff-code ${
                                    row.left?.kind === "del"
                                      ? "diff-cell-del"
                                      : row.left?.kind === "meta"
                                        ? "diff-meta-cell"
                                        : row.left === null
                                          ? "diff-cell-empty"
                                          : ""
                                  }`}
                                >
                                  {row.left ? (
                                    <span>
                                      {row.left.kind === "del" ? "- " : "  "}
                                      {row.left.text}
                                    </span>
                                  ) : (
                                    ""
                                  )}
                                </td>
                                <td
                                  className={`diff-ln ${
                                    row.right?.kind === "add"
                                      ? "diff-cell-add"
                                      : row.right === null
                                        ? "diff-cell-empty"
                                        : ""
                                  }`}
                                >
                                  {row.right?.lineNo ?? ""}
                                </td>
                                <td
                                  className={`diff-code ${
                                    row.right?.kind === "add"
                                      ? "diff-cell-add"
                                      : row.right?.kind === "meta"
                                        ? "diff-meta-cell"
                                        : row.right === null
                                          ? "diff-cell-empty"
                                          : ""
                                  }`}
                                >
                                  {row.right ? (
                                    <span>
                                      {row.right.kind === "add" ? "+ " : "  "}
                                      {row.right.text}
                                    </span>
                                  ) : (
                                    ""
                                  )}
                                </td>
                              </tr>
                            ))}
                          </React.Fragment>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <div className="diff-table-wrap">
                  <table className="diff-table">
                    <thead>
                      <tr>
                        <th className="diff-ln-col">Old</th>
                        <th className="diff-ln-col">New</th>
                        <th>Unified Diff</th>
                      </tr>
                    </thead>
                    <tbody>
                      {file.hunks.map((hunk, hIdx) => (
                        <React.Fragment key={hIdx}>
                          <tr className="diff-hunk-row">
                            <td colSpan={3} className="mono">
                              {hunk.header}
                            </td>
                          </tr>
                          {hunk.lines.map((line, lIdx) => {
                            const cls =
                              line.kind === "add"
                                ? "diff-cell-add"
                                : line.kind === "del"
                                  ? "diff-cell-del"
                                  : line.kind === "meta"
                                    ? "diff-meta-cell"
                                    : "";
                            const prefix =
                              line.kind === "add"
                                ? "+ "
                                : line.kind === "del"
                                  ? "- "
                                  : "  ";
                            return (
                              <tr key={lIdx}>
                                <td className={`diff-ln ${cls}`}>{line.oldLineNo ?? ""}</td>
                                <td className={`diff-ln ${cls}`}>{line.newLineNo ?? ""}</td>
                                <td className={`diff-code ${cls}`}>
                                  {prefix}
                                  {line.text}
                                </td>
                              </tr>
                            );
                          })}
                        </React.Fragment>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
