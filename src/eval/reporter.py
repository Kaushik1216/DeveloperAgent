"""Trajectory JSONL logger and summary JSON / HTML report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path

from src.agent.state import AgentState

from .models import EvalSummary, EvalTask, TaskResult, VerificationResult


class EvalReporter:
    """Persists per-task JSONL trajectories, ``summary.json``, and ``report.html``."""

    def __init__(self, output_dir: str | Path) -> None:
        """Create output and trajectories directories for an evaluation run."""
        self.output_dir = Path(output_dir).resolve()
        self.trajectories_dir = self.output_dir / "trajectories"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.trajectories_dir.mkdir(parents=True, exist_ok=True)

    def write_task_trajectory(
        self,
        *,
        task: EvalTask,
        state: AgentState,
        result: TaskResult,
        verification: VerificationResult | None = None,
    ) -> Path:
        """Write a self-contained JSONL trajectory file for one evaluated task.

        Exists for post-mortem debugging of per-step prompts, tool calls, and test failures.
        """
        # Sanitize instance_id into a cross-platform safe filename.
        safe_id = "".join(c if c.isalnum() or c in "-_." else "_" for c in task.instance_id)
        out_path = self.trajectories_dir / f"{safe_id}.jsonl"

        records: list[dict[str, object]] = [
            {
                "record_type": "task_meta",
                "instance_id": task.instance_id,
                "repo": task.repo,
                "base_commit": task.base_commit,
                "problem_statement": task.problem_statement,
            },
            *[
                {"record_type": "step", **step.to_dict()}
                for step in state.steps
            ],
            {
                "record_type": "outcome",
                "result": result.to_dict(),
                "generated_patch": result.generated_patch,
                "verification": (
                    {
                        "passed": verification.passed,
                        "patch_applied": verification.patch_applied,
                        "test_patch_applied": verification.test_patch_applied,
                        "exit_code": verification.exit_code,
                        "error": verification.error,
                        "output": verification.output[-4000:],
                    }
                    if verification is not None
                    else None
                ),
            },
        ]

        with out_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return out_path

    def write_summary(self, summary: EvalSummary) -> tuple[Path, Path]:
        """Write machine-readable ``summary.json`` and human-readable ``report.html``."""
        json_path = self.output_dir / "summary.json"
        json_path.write_text(
            json.dumps(summary.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        html_path = self.output_dir / "report.html"
        html_path.write_text(self._render_html(summary), encoding="utf-8")
        return json_path, html_path

    def _render_html(self, summary: EvalSummary) -> str:
        """Render a self-contained dark-theme HTML dashboard from ``EvalSummary``."""
        breakdown_rows = "".join(
            f"<tr><td><code>{html.escape(k)}</code></td><td>{v}</td></tr>"
            for k, v in sorted(summary.failure_breakdown.items())
        ) or "<tr><td colspan='2'>No failures recorded</td></tr>"

        task_rows = "".join(
            "<tr>"
            f"<td><code>{html.escape(r.instance_id)}</code></td>"
            f"<td><code>{html.escape(r.repo)}</code></td>"
            f"<td><span class='badge {'pass' if r.passed else 'fail'}'>{'PASS' if r.passed else 'FAIL'}</span></td>"
            f"<td><code>{html.escape(r.failure_category.value)}</code></td>"
            f"<td>{r.steps_taken}</td>"
            f"<td>{r.total_tokens}</td>"
            f"<td>{r.wall_time_s:.2f}s</td>"
            "</tr>"
            for r in summary.results
        )

        avg_ttft = f"{summary.avg_ttft_ms:.1f} ms" if summary.avg_ttft_ms is not None else "n/a"
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Evaluation Report — {html.escape(summary.run_id)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 2rem; }}
    h1, h2 {{ color: #f8fafc; }}
    .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 1rem; margin: 1.5rem 0; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 1rem; }}
    .label {{ font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; }}
    .value {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; background: #1e293b; }}
    th, td {{ text-align: left; padding: 0.65rem 0.75rem; border-bottom: 1px solid #334155; }}
    th {{ background: #0b1220; color: #94a3b8; font-size: 0.85rem; }}
    .badge {{ padding: 0.2rem 0.5rem; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
    .pass {{ background: #064e3b; color: #6ee7b7; }}
    .fail {{ background: #7f1d1d; color: #fca5a5; }}
    code {{ color: #93c5fd; }}
  </style>
</head>
<body>
  <h1>Developer Agent Evaluation Report: {html.escape(summary.run_id)}</h1>
  <div class="cards">
    <div class="card"><div class="label">Pass@1 Rate</div><div class="value">{summary.pass_rate * 100:.1f}% ({summary.passed_tasks}/{summary.total_tasks})</div></div>
    <div class="card"><div class="label">Avg Steps (p95)</div><div class="value">{summary.avg_steps_all:.1f} ({summary.p95_steps})</div></div>
    <div class="card"><div class="label">Total Tokens</div><div class="value">{summary.total_prompt_tokens + summary.total_completion_tokens:,}</div></div>
    <div class="card"><div class="label">Avg TTFT</div><div class="value">{avg_ttft}</div></div>
    <div class="card"><div class="label">Avg Wall Time</div><div class="value">{summary.avg_wall_time_s:.2f}s</div></div>
  </div>
  <h2>Failure Taxonomy</h2>
  <table><thead><tr><th>Category</th><th>Count</th></tr></thead><tbody>{breakdown_rows}</tbody></table>
  <h2>Per-Task Results</h2>
  <table>
    <thead><tr><th>Instance ID</th><th>Repo</th><th>Status</th><th>Failure Category</th><th>Steps</th><th>Tokens</th><th>Wall Time</th></tr></thead>
    <tbody>{task_rows}</tbody>
  </table>
</body>
</html>
"""
