export type DiffChangeType = "modified" | "added" | "deleted" | "renamed";

export type DiffLineKind = "context" | "add" | "del" | "meta";

export interface DiffLine {
  kind: DiffLineKind;
  oldLineNo: number | null;
  newLineNo: number | null;
  text: string;
}

export interface DiffHunk {
  header: string;
  oldStart: number;
  oldCount: number;
  newStart: number;
  newCount: number;
  lines: DiffLine[];
}

export interface DiffFileChange {
  oldPath: string;
  newPath: string;
  displayPath: string;
  changeType: DiffChangeType;
  isBinary: boolean;
  additions: number;
  deletions: number;
  hunks: DiffHunk[];
}

export interface SideBySideCell {
  lineNo: number | null;
  text: string;
  kind: "context" | "add" | "del" | "meta";
}

export interface SideBySideRow {
  left: SideBySideCell | null;
  right: SideBySideCell | null;
}

const HUNK_RE = /^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@(.*)$/;

function stripGitPrefix(rawPath: string): string {
  const trimmed = rawPath.trim();
  if (trimmed === "/dev/null") return "/dev/null";
  if (trimmed.startsWith("a/") || trimmed.startsWith("b/")) {
    return trimmed.slice(2);
  }
  return trimmed;
}

/**
 * Parse a unified git diff string into per-file change blocks with hunks and line numbers.
 */
export function parseUnifiedDiff(patchText: string): DiffFileChange[] {
  const normalized = patchText.replace(/\r\n/g, "\n").trim();
  if (!normalized) return [];

  const rawLines = normalized.split("\n");
  const files: DiffFileChange[] = [];
  let current: DiffFileChange | null = null;
  let currentHunk: DiffHunk | null = null;
  let oldLine = 0;
  let newLine = 0;

  const finalizeHunk = () => {
    if (current && currentHunk) {
      current.hunks.push(currentHunk);
      currentHunk = null;
    }
  };

  const finalizeFile = () => {
    finalizeHunk();
    if (current) {
      if (!current.displayPath) {
        current.displayPath =
          current.newPath !== "/dev/null" ? current.newPath : current.oldPath;
      }
      files.push(current);
      current = null;
    }
  };

  const ensureFile = (oldPath = "", newPath = ""): DiffFileChange => {
    if (!current) {
      current = {
        oldPath,
        newPath,
        displayPath: newPath !== "/dev/null" ? newPath : oldPath,
        changeType: "modified",
        isBinary: false,
        additions: 0,
        deletions: 0,
        hunks: [],
      };
    }
    return current;
  };

  for (const line of rawLines) {
    if (line.startsWith("diff --git ")) {
      finalizeFile();
      const match = /^diff --git\s+a\/(.+?)\s+b\/(.+)$/.exec(line);
      const oldP = match ? match[1] : "";
      const newP = match ? match[2] : "";
      current = {
        oldPath: oldP,
        newPath: newP,
        displayPath: newP || oldP,
        changeType: "modified",
        isBinary: false,
        additions: 0,
        deletions: 0,
        hunks: [],
      };
      continue;
    }

    if (line.startsWith("new file mode ")) {
      ensureFile().changeType = "added";
      continue;
    }
    if (line.startsWith("deleted file mode ")) {
      ensureFile().changeType = "deleted";
      continue;
    }
    if (line.startsWith("rename from ")) {
      const file = ensureFile();
      file.changeType = "renamed";
      file.oldPath = line.slice("rename from ".length).trim();
      continue;
    }
    if (line.startsWith("rename to ")) {
      const file = ensureFile();
      file.changeType = "renamed";
      file.newPath = line.slice("rename to ".length).trim();
      file.displayPath = file.newPath;
      continue;
    }
    if (line.startsWith("GIT binary patch") || (line.startsWith("Binary files ") && line.endsWith(" differ"))) {
      ensureFile().isBinary = true;
      continue;
    }

    if (line.startsWith("--- ") && !currentHunk) {
      const rawOld = line.slice(4);
      const cleanOld = stripGitPrefix(rawOld);
      const file = ensureFile(cleanOld, "");
      file.oldPath = cleanOld;
      if (cleanOld === "/dev/null") {
        file.changeType = "added";
      }
      continue;
    }

    if (line.startsWith("+++ ") && !currentHunk) {
      const rawNew = line.slice(4);
      const cleanNew = stripGitPrefix(rawNew);
      const file = ensureFile("", cleanNew);
      file.newPath = cleanNew;
      if (cleanNew === "/dev/null") {
        file.changeType = "deleted";
        file.displayPath = file.oldPath;
      } else {
        file.displayPath = cleanNew;
      }
      continue;
    }

    const hunkMatch = HUNK_RE.exec(line);
    if (hunkMatch) {
      finalizeHunk();
      ensureFile();
      const oStart = Number.parseInt(hunkMatch[1], 10);
      const oCount = hunkMatch[2] ? Number.parseInt(hunkMatch[2], 10) : 1;
      const nStart = Number.parseInt(hunkMatch[3], 10);
      const nCount = hunkMatch[4] ? Number.parseInt(hunkMatch[4], 10) : 1;
      oldLine = oStart;
      newLine = nStart;
      currentHunk = {
        header: line,
        oldStart: oStart,
        oldCount: oCount,
        newStart: nStart,
        newCount: nCount,
        lines: [],
      };
      continue;
    }

    if (!currentHunk) {
      // Skip git metadata headers like `index ...`, `similarity index ...`.
      continue;
    }

    if (line.startsWith("+")) {
      const file = ensureFile();
      file.additions += 1;
      currentHunk.lines.push({
        kind: "add",
        oldLineNo: null,
        newLineNo: newLine,
        text: line.slice(1),
      });
      newLine += 1;
    } else if (line.startsWith("-")) {
      const file = ensureFile();
      file.deletions += 1;
      currentHunk.lines.push({
        kind: "del",
        oldLineNo: oldLine,
        newLineNo: null,
        text: line.slice(1),
      });
      oldLine += 1;
    } else if (line.startsWith("\\")) {
      currentHunk.lines.push({
        kind: "meta",
        oldLineNo: null,
        newLineNo: null,
        text: line,
      });
    } else {
      const text = line.startsWith(" ") ? line.slice(1) : line;
      currentHunk.lines.push({
        kind: "context",
        oldLineNo: oldLine,
        newLineNo: newLine,
        text,
      });
      oldLine += 1;
      newLine += 1;
    }
  }

  finalizeFile();
  return files;
}

/**
 * Align consecutive deletions and additions inside a hunk into Before (left) vs After (right) rows.
 */
export function buildSideBySideRows(hunk: DiffHunk): SideBySideRow[] {
  const rows: SideBySideRow[] = [];
  const dels: DiffLine[] = [];
  const adds: DiffLine[] = [];

  const flushChanges = () => {
    const maxLen = Math.max(dels.length, adds.length);
    for (let i = 0; i < maxLen; i += 1) {
      const d = dels[i];
      const a = adds[i];
      rows.push({
        left: d ? { lineNo: d.oldLineNo, text: d.text, kind: "del" } : null,
        right: a ? { lineNo: a.newLineNo, text: a.text, kind: "add" } : null,
      });
    }
    dels.length = 0;
    adds.length = 0;
  };

  for (const line of hunk.lines) {
    if (line.kind === "del") {
      dels.push(line);
    } else if (line.kind === "add") {
      adds.push(line);
    } else if (line.kind === "meta") {
      flushChanges();
      rows.push({
        left: { lineNo: null, text: line.text, kind: "meta" },
        right: { lineNo: null, text: line.text, kind: "meta" },
      });
    } else {
      flushChanges();
      rows.push({
        left: { lineNo: line.oldLineNo, text: line.text, kind: "context" },
        right: { lineNo: line.newLineNo, text: line.text, kind: "context" },
      });
    }
  }
  flushChanges();
  return rows;
}
