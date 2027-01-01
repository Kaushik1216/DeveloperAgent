"""CLI entrypoint for running the Developer Agent evaluation harness."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from src.agent.config import AgentConfig
from src.llm import LLMConfig, RemoteLLMClient, SSHTunnel, TunnelConfig
from src.prompt.builder import PromptConfig

from .loader import load_tasks
from .reporter import EvalReporter
from .runner import DefaultAgentFactory, EvalConfig, EvalRunner
from .sandbox import TaskWorkspaceManager


def _build_parser() -> argparse.ArgumentParser:
    """Define CLI flags for running benchmark evaluation suites."""
    parser = argparse.ArgumentParser(
        prog="python -m src.eval",
        description="Run the Developer Agent evaluation harness over a tasks.jsonl manifest.",
    )
    parser.add_argument(
        "--tasks",
        default="eval-data/dataset/tasks.jsonl",
        help="Path to tasks.jsonl manifest.",
    )
    parser.add_argument(
        "--snapshots",
        default="eval-data/dataset/snapshots",
        help="Directory containing repository snapshots.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/latest",
        help="Directory for trajectories, summary.json, and report.html.",
    )
    parser.add_argument("--repo", default=None, help="Filter tasks by repository slug.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of tasks to evaluate.")
    parser.add_argument("--max-steps", type=int, default=30, help="Maximum ReAct steps per task.")
    parser.add_argument(
        "--framework",
        choices=("zero_framework", "langchain"),
        default="zero_framework",
        help="Agent implementation: 'zero_framework' (pure Python) or 'langchain' (LangChain + LangGraph).",
    )
    parser.add_argument(
        "--provider",
        choices=("remote_client", "langchain_openai"),
        default="remote_client",
        help="LLM transport (used when --framework=langchain).",
    )
    parser.add_argument("--tunnel", action="store_true", help="Open SSH tunnel to remote LLM.")
    parser.add_argument("--no-verify", action="store_true", help="Skip ground-truth pytest verification.")
    parser.add_argument("--no-docker", action="store_true", help="Run tasks directly on host instead of Docker sandbox.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Load filtered tasks, wire tunnel/client/runner, and write benchmark reports."""
    args = _build_parser().parse_args(argv)
    tasks = load_tasks(args.tasks, repo_filter=args.repo, limit=args.limit)
    llm_cfg = LLMConfig.from_env()

    agent_cfg = AgentConfig(
        max_steps=args.max_steps,
        prompt=PromptConfig(
            max_context_tokens=llm_cfg.max_context_tokens,
            max_output_tokens=llm_cfg.max_output_tokens,
        ),
    )

    ws_mgr = TaskWorkspaceManager(args.snapshots, use_docker=not args.no_docker)
    reporter = EvalReporter(args.output_dir)
    eval_cfg = EvalConfig(output_dir=Path(args.output_dir), verify_tests=not args.no_verify)
    tunnel_ctx = (
        SSHTunnel(TunnelConfig.from_env(verify_vllm_health=True))
        if args.tunnel
        else nullcontext()
    )

    with tunnel_ctx:
        if args.framework == "langchain" and args.provider == "langchain_openai":
            from src.agent.langchain import create_chat_openai_model

            chat_model = create_chat_openai_model(
                base_url=llm_cfg.base_url,
                api_key=llm_cfg.api_key,
                model=llm_cfg.model,
                temperature=llm_cfg.temperature,
                max_tokens=llm_cfg.max_output_tokens,
                enable_thinking=getattr(llm_cfg, "enable_thinking", None),
            )
            runner = EvalRunner(
                workspace_manager=ws_mgr,
                agent_factory=DefaultAgentFactory(chat_model, agent_cfg, framework="langchain"),
                reporter=reporter,
                config=eval_cfg,
            )
            summary = runner.run(tasks)
        else:
            with RemoteLLMClient(llm_cfg) as client:
                runner = EvalRunner(
                    workspace_manager=ws_mgr,
                    agent_factory=DefaultAgentFactory(client, agent_cfg, framework=args.framework),
                    reporter=reporter,
                    config=eval_cfg,
                )
                summary = runner.run(tasks)

    print(
        f"Completed {summary.total_tasks} tasks: "
        f"passed={summary.passed_tasks} ({summary.pass_rate * 100:.1f}%)"
    )
    print(f"Report written to: {Path(args.output_dir) / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
