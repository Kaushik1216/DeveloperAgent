"""Single-task CLI entrypoint for running the LangChain/LangGraph Developer Agent."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

from src.llm import LLMConfig, RemoteLLMClient, SSHTunnel, TunnelConfig
from src.prompt.builder import PromptConfig, PromptMode
from src.tools.factory import create_default_registry

from .langchain_agent import AgentConfig, LangChainReactAgent
from .langchain_models import create_chat_openai_model
from .state import AgentStatus, StepRecord


def _build_parser() -> argparse.ArgumentParser:
    """Define CLI flags for single-task interactive/scripted agent runs."""
    parser = argparse.ArgumentParser(
        prog="python -m src.agent",
        description="Run the LangChain + LangGraph Developer Agent on a workspace task.",
    )
    parser.add_argument("--workspace", required=True, help="Target repository directory path.")
    parser.add_argument("--task", required=True, help="Problem statement / task instruction.")
    parser.add_argument("--task-id", default="cli-task", help="Identifier for trajectory logs.")
    parser.add_argument("--max-steps", type=int, default=30, help="Maximum ReAct steps.")
    parser.add_argument(
        "--mode",
        choices=("native", "text_react"),
        default="native",
        help="Tool-calling protocol mode.",
    )
    parser.add_argument(
        "--provider",
        choices=("remote_client", "langchain_openai"),
        default="remote_client",
        help=(
            "Model transport: 'remote_client' wraps RemoteLLMClient in LLMClientChatModel "
            "(supports runaway-thinking cutoff); 'langchain_openai' uses native ChatOpenAI."
        ),
    )
    parser.add_argument(
        "--tunnel",
        action="store_true",
        help="Automatically open an SSH tunnel to the remote vLLM server using .env.",
    )
    parser.add_argument(
        "--trajectory-out",
        default=None,
        help="Optional JSONL path to write full raw trajectory & replay steps.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Wire tunnel, LangChain chat model, tool registry, and LangChainReactAgent."""
    args = _build_parser().parse_args(argv)
    workspace = Path(args.workspace).resolve()
    llm_cfg = LLMConfig.from_env()

    prompt_mode: PromptMode = args.mode
    agent_cfg = AgentConfig(
        max_steps=args.max_steps,
        prompt=PromptConfig(
            mode=prompt_mode,
            max_context_tokens=llm_cfg.max_context_tokens,
            max_output_tokens=llm_cfg.max_output_tokens,
        ),
    )

    registry = create_default_registry(workspace)
    tunnel_ctx = (
        SSHTunnel(TunnelConfig.from_env(verify_vllm_health=True))
        if args.tunnel
        else nullcontext()
    )

    def _print_step(step: StepRecord) -> None:
        tag = step.tool_name or step.action_kind
        print(
            f"[step {step.step_index}/{args.max_steps}] {tag} "
            f"ok={step.tool_success} latency={step.latency_ms:.0f}ms",
            flush=True,
        )

    with tunnel_ctx:
        if args.provider == "langchain_openai":
            chat_model = create_chat_openai_model(
                base_url=llm_cfg.base_url,
                api_key=llm_cfg.api_key,
                model=llm_cfg.model,
                temperature=llm_cfg.temperature,
                max_tokens=llm_cfg.max_output_tokens,
                enable_thinking=getattr(llm_cfg, "enable_thinking", None),
            )
            agent = LangChainReactAgent(
                chat_model=chat_model,
                registry=registry,
                workspace_root=workspace,
                config=agent_cfg,
                on_step=_print_step,
            )
            state = agent.run(
                args.task,
                task_id=args.task_id,
                trajectory_path=args.trajectory_out,
            )
        else:
            with RemoteLLMClient(llm_cfg) as client:
                agent = LangChainReactAgent(
                    llm_client=client,
                    registry=registry,
                    workspace_root=workspace,
                    config=agent_cfg,
                    on_step=_print_step,
                )
                state = agent.run(
                    args.task,
                    task_id=args.task_id,
                    trajectory_path=args.trajectory_out,
                )

    if args.trajectory_out:
        replay_path = Path(args.trajectory_out).with_suffix(".state.jsonl")
        state.save_jsonl(replay_path)

    print(f"\nStatus: {state.status.value} (steps={state.step_index}, framework=langchain/langgraph)")
    print(f"Tokens: {state.token_totals.to_dict()}")
    if state.final_answer:
        print(f"\nFinal Answer:\n{state.final_answer}")
    if state.failure_reason:
        print(f"\nFailure Reason: {state.failure_reason}")
    return 0 if state.status == AgentStatus.COMPLETED else 1


if __name__ == "__main__":
    raise SystemExit(main())
