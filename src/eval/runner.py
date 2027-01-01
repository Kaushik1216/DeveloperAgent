"""Evaluation runner orchestrating task isolation, agent execution, verification, and scoring."""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from src.agent.loop import AgentConfig, LLMClientProtocol, ReactAgent
from src.agent.state import AgentState, AgentStatus
from src.prompt.builder import PromptBuilder
from src.prompt.snapshot import EnvironmentSnapshot
from src.tools.factory import create_default_registry

from .models import EvalSummary, EvalTask, FailureCategory, TaskResult, VerificationResult
from .reporter import EvalReporter
from .sandbox import TaskWorkspaceManager


class AgentFactory(Protocol):
    """Factory protocol decoupling ``EvalRunner`` from concrete agent construction."""

    def build_agent(self, workspace: Path) -> ReactAgent:
        """Create a ``ReactAgent`` bound to the isolated ``workspace`` directory."""


class DefaultAgentFactory:
    """Default ``AgentFactory`` wiring ``create_default_registry`` and ``ReactAgent``."""

    def __init__(
        self,
        llm_client: LLMClientProtocol,
        agent_config: AgentConfig | None = None,
        shell_timeout_s: int = 30,
        framework: str = "zero_framework",
    ) -> None:
        """Store shared LLM client, per-task agent bounds, and agent framework choice."""
        self.llm_client = llm_client
        self.agent_config = agent_config if agent_config is not None else AgentConfig()
        self.shell_timeout_s = shell_timeout_s
        self.framework = framework

    def build_agent(
        self,
        workspace: Path,
        *,
        docker_container: str | None = None,
        env_snapshot: EnvironmentSnapshot | None = None,
    ) -> ReactAgent:
        """Instantiate a fresh zero-framework or LangChain agent bound to ``workspace`` or Docker."""
        registry = create_default_registry(
            workspace,
            shell_timeout_s=self.shell_timeout_s,
            docker_container=docker_container,
        )
        prompt_builder = (
            PromptBuilder(
                registry=registry,
                env_snapshot=env_snapshot,
                config=self.agent_config.prompt,
            )
            if env_snapshot is not None
            else None
        )
        if self.framework == "langchain":
            from src.agent.langchain import LangChainReactAgent

            return LangChainReactAgent(  # type: ignore[return-value]
                llm_client=self.llm_client,
                registry=registry,
                workspace_root=workspace,
                config=self.agent_config,
                prompt_builder=prompt_builder,
            )
        return ReactAgent(
            llm_client=self.llm_client,
            registry=registry,
            workspace_root=workspace,
            config=self.agent_config,
            prompt_builder=prompt_builder,
        )


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for a benchmark evaluation run."""

    run_id: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("eval-%Y%m%d-%H%M%S")
    )
    output_dir: Path = Path("results")
    verify_tests: bool = True


def classify_failure(
    *,
    state: AgentState | None,
    verification: VerificationResult | None,
    setup_error: str | None = None,
) -> FailureCategory:
    """Map agent status and verification outcome to a canonical ``FailureCategory``.

    Exists to power failure-taxonomy breakdowns for benchmark iteration.
    """
    # Prioritize workspace/git setup errors before checking agent state.
    if setup_error is not None:
        return FailureCategory.SETUP_ERROR

    assert state is not None
    # Passing ground-truth tests overrides any non-fatal intermediate warnings.
    if verification is not None and verification.passed:
        return FailureCategory.NONE

    # Map explicit terminal loop states before inspecting patch/test outcomes.
    if state.status == AgentStatus.STALLED:
        return FailureCategory.LOOP_STALL
    if state.status == AgentStatus.MAX_STEPS:
        return FailureCategory.MAX_STEPS
    if state.status == AgentStatus.ERROR:
        reason = (state.failure_reason or "").lower()
        # Distinguish context overflow, network/vLLM timeouts, and syntax parse failures.
        if "context_overflow" in reason or "context overflow" in reason:
            return FailureCategory.CONTEXT_OVERFLOW
        if "timeout" in reason or "timed out" in reason or "unavailable" in reason:
            return FailureCategory.REMOTE_LLM_TIMEOUT
        if "parse" in reason:
            return FailureCategory.PARSE_ERROR
        return FailureCategory.PARSE_ERROR

    # Differentiate corrupt/unapplicable diffs from valid patches that fail unit tests.
    if verification is not None:
        if not verification.patch_applied:
            return FailureCategory.WRONG_EDIT
        if not verification.passed:
            return FailureCategory.TEST_FAILURE

    # Treat completed runs without verification (--no-verify) as passed.
    if state.status == AgentStatus.COMPLETED and verification is None:
        return FailureCategory.NONE
    return FailureCategory.TEST_FAILURE


class EvalRunner:
    """Executes benchmark tasks end-to-end and aggregates telemetry metrics."""

    def __init__(
        self,
        *,
        workspace_manager: TaskWorkspaceManager,
        agent_factory: AgentFactory,
        reporter: EvalReporter,
        config: EvalConfig | None = None,
    ) -> None:
        """Inject workspace manager, agent factory, and reporter (DIP composition)."""
        self.workspace_manager = workspace_manager
        self.agent_factory = agent_factory
        self.reporter = reporter
        self.config = config if config is not None else EvalConfig()

    def run(self, tasks: list[EvalTask]) -> EvalSummary:
        """Run all ``tasks`` in isolated workspaces and write final summary reports."""
        results: list[TaskResult] = []
        for task in tasks:
            results.append(self._run_single_task(task))

        summary = self._aggregate_summary(results)
        self.reporter.write_summary(summary)
        return summary

    def _run_single_task(self, task: EvalTask) -> TaskResult:
        """Execute one task in a clean repo copy, verify its diff, and persist trajectory.

        Exists to keep failures or workspace issues isolated to a single TaskResult.
        """
        t0 = time.perf_counter()
        state: AgentState | None = None
        verification: VerificationResult | None = None
        generated_patch = ""
        extra_packages: list[str] = []

        try:
            if self.workspace_manager.use_docker:
                with self.workspace_manager.open_docker_workspace(task) as container_id:
                    env_snapshot = self.workspace_manager.build_docker_environment_snapshot(
                        container_id,
                        task.repo.split("/")[-1],
                    )
                    agent = self.agent_factory.build_agent(
                        Path("/workspace"),
                        docker_container=container_id,
                        env_snapshot=env_snapshot,
                    )
                    state = agent.run(task.problem_statement, task_id=task.instance_id)
                    generated_patch = self.workspace_manager.capture_docker_git_diff(container_id)
                    cap_pkgs = getattr(self.workspace_manager, "capture_docker_new_packages", None)
                    extra_packages = cap_pkgs(container_id) if callable(cap_pkgs) else []
            else:
                with self.workspace_manager.open_task_workspace(task) as workspace:
                    agent = self.agent_factory.build_agent(workspace)
                    # Strict eval: expose ONLY task.problem_statement (never patch/test_patch/hints).
                    state = agent.run(task.problem_statement, task_id=task.instance_id)
                    generated_patch = self.workspace_manager.capture_git_diff(workspace)
        except Exception as exc:
            wall_s = time.perf_counter() - t0
            return TaskResult(
                instance_id=task.instance_id,
                repo=task.repo,
                passed=False,
                agent_status="SETUP_ERROR",
                failure_category=FailureCategory.SETUP_ERROR,
                steps_taken=0,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                avg_ttft_ms=None,
                wall_time_s=wall_s,
                failure_detail=f"{type(exc).__name__}: {exc}",
            )

        # Run ground-truth test_patch + pytest in a second clean workspace unless skipped.
        if self.config.verify_tests:
            verification = (
                self.workspace_manager.verify_patch(task, generated_patch, extra_packages=extra_packages)
                if extra_packages
                else self.workspace_manager.verify_patch(task, generated_patch)
            )

        wall_s = time.perf_counter() - t0
        passed = verification.passed if verification is not None else (state.status == AgentStatus.COMPLETED)
        category = classify_failure(state=state, verification=verification)

        detail = state.failure_reason
        # Fall back to verification error text when agent completed normally but tests failed.
        if not detail and verification is not None and not verification.passed:
            detail = verification.error

        result = TaskResult(
            instance_id=task.instance_id,
            repo=task.repo,
            passed=passed,
            agent_status=state.status.value,
            failure_category=category,
            steps_taken=state.step_index,
            prompt_tokens=state.token_totals.prompt_tokens,
            completion_tokens=state.token_totals.completion_tokens,
            total_tokens=state.token_totals.total_tokens,
            avg_ttft_ms=state.token_totals.avg_ttft_ms,
            wall_time_s=wall_s,
            generated_patch=generated_patch,
            verification_output=verification.output if verification is not None else "",
            failure_detail=detail,
        )
        traj_path = self.reporter.write_task_trajectory(
            task=task,
            state=state,
            result=result,
            verification=verification,
        )
        result.trajectory_file = str(traj_path)
        return result

    def _aggregate_summary(self, results: list[TaskResult]) -> EvalSummary:
        """Compute Pass@1, step p95, token sums, TTFT, and failure taxonomy counts."""
        total = len(results)
        passed_rows = [r for r in results if r.passed]
        failed_rows = [r for r in results if not r.passed]
        steps_sorted = sorted(r.steps_taken for r in results)

        p95 = 0
        # Compute 95th-percentile step count when at least one task was evaluated.
        if steps_sorted:
            idx = min(len(steps_sorted) - 1, max(0, math.ceil(0.95 * len(steps_sorted)) - 1))
            p95 = steps_sorted[idx]

        ttft_values = [r.avg_ttft_ms for r in results if r.avg_ttft_ms is not None]
        breakdown = Counter(
            r.failure_category.value for r in results if r.failure_category != FailureCategory.NONE
        )

        return EvalSummary(
            run_id=self.config.run_id,
            total_tasks=total,
            passed_tasks=len(passed_rows),
            pass_rate=(len(passed_rows) / total) if total else 0.0,
            avg_steps_all=(sum(r.steps_taken for r in results) / total) if total else 0.0,
            avg_steps_passed=(
                sum(r.steps_taken for r in passed_rows) / len(passed_rows) if passed_rows else None
            ),
            avg_steps_failed=(
                sum(r.steps_taken for r in failed_rows) / len(failed_rows) if failed_rows else None
            ),
            p95_steps=p95,
            total_prompt_tokens=sum(r.prompt_tokens for r in results),
            total_completion_tokens=sum(r.completion_tokens for r in results),
            avg_ttft_ms=(sum(ttft_values) / len(ttft_values)) if ttft_values else None,
            avg_wall_time_s=(sum(r.wall_time_s for r in results) / total) if total else 0.0,
            failure_breakdown=dict(breakdown),
            results=results,
        )
