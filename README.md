# Developer Agent

> **Two Agent Implementations on `main`:** Both agent architectures now live side by side inside `src/agent/`:
> - **`src/agent/zero_framework/`** — pure-Python, zero-framework ReAct agent (default, no LangChain required at runtime)
> - **`src/agent/langchain/`** — complete **LangChain + LangGraph** ReAct agent with full feature parity (also preserved as a standalone [`langchain`](https://github.com/Kaushik1216/DeveloperAgent/tree/langchain) branch)

Software engineering agent supporting both a zero-framework pure-Python runtime and a **LangChain + LangGraph** (`StateGraph`) runtime, paired with a React 19 + TypeScript + Vite web portal. Structured around an acyclic Low-Level Design (LLD) DAG and strict SOLID protocol boundaries.

## Architecture & LLD Principles

### Package Dependency DAG (Acyclic)

```
src/observability/ ◄───────────────────────────────────────────────────────────────────┐
(StepTraceEvent, StepTraceSink, DiskStepTraceSink, LiveEventBus, CompositeTraceSink)   │
       ▲                                                                               │
       │ (Protocol / DIP)                                                              │
src/tools/   ──►  src/memory/  ──►  src/prompt/  ──►  src/agent/  ──►  src/eval/       │
(WorkspaceSandbox, (3-Tier Memory,   (KV-Stable 5L,    (ReAct Loop,     (TaskRunner,   │
 DockerTools,       Truncator,        BFS Snapshot,     Multi-Tool,      Docker A/B,    │
 Registry, AST)     JSONL Store)      BPE Budgeter)     Verify Gate)     Reporter)      │
                                                           ▲                  ▲         │
                                                           │ (Protocol / DIP) │         │
                                                      src/llm/ ◄──── src/jobs/ ◄──── src/api/ ◄──── frontend/
                                                      (HTTP/SSE,     (JobManager,    (FastAPI REST  (React 19 Glass UI,
                                                       Tunnel,        JobDiskStore,   + SSE Stream,  4 Views, Diff Viewer,
                                                       Repetition)    TaskCatalog)    LLMService)    SSE Live Traces)
```

### Key Capabilities

- **Multi-Tool Execution & Parallel Read Batching:** Parses single or batched tool calls in native `tool_calls[]`, XML `<tool_call>` tags, and fenced JSON blocks. Executes read-only batches concurrently via `ThreadPoolExecutor` while keeping mutating/mixed batches strictly sequential.
- **KV-Cache Prefix-Stable Prompts:** `PromptBuilder` orders messages as `L1 (System) → L2 (BFS Snapshot + Task) → L4 (Active Trajectory grouped by step_index) → L3 (Working Memory at tail) → L5 (Epilogue)` so earlier turns stay byte-identical across steps.
- **Three-Tier Memory & Atomic Compaction:** Append-only raw `TrajectoryStore` (JSONL), 60-turn rolling buffer with 260-line / 24 KB head+tail clamping, stale-read eviction, atomic multi-tool step splitting, outcome-preserving Tier 3 summaries, and optional `CompactionSummarizer`.
- **Verification Gate & Baseline-Aware Full-Suite Hook:** Blocks premature completion until pre-existing repo tests pass after edits and root scratch scripts are cleaned up. Supports running full-repository pytest before turn 1 (`baseline_tests.json`) and on finish (`post_tests.json`), bouncing only new regressions back to the agent.
- **Loop & Runaway-Thinking Guards:** `LoopDetector` enforces consecutive, 2-step oscillation, and sliding-window thresholds with per-file selective reset after edits. `RemoteLLMClient` cuts off degenerate reasoning repetition loops in SSE streams early.
- **Two-Container Docker Sandbox:** Copies immutable snapshots (never bind-mounted) into `python:3.13-slim` containers with bridge internet, read-only `/wheels`, ABI-aware wheel fallback, `PYTEST_ADDOPTS` parity, and exec→verify installed-package sync.
- **Deep Observability & Windows/OneDrive Resilience:** Persists `step_XXXX.json`, `patch.diff`, `baseline_tests.json`, and `post_tests.json` via unique-temp `atomic_write_text()` with WinError 5/32 retries, and streams live updates over SSE (`LiveEventBus`).

### SOLID Design Mapping

- **Single Responsibility (SRP):** `WorkspaceSandbox`, `ToolSpec`, `ObservationTruncator`, `TrajectoryStore`, `ActionParser`, `LoopDetector`, `DotenvConfigStore`, `vllm_log_parser`.
- **Open/Closed (OCP):** Add new tools by subclassing `BaseTool` and registering into `ToolRegistry`; prompt schema export, validation, and ReAct dispatch adapt automatically.
- **Liskov Substitution (LSP):** Local and Docker tools share identical `_SPEC` schemas and uniform `execute(**kwargs) -> ToolResult` contracts without raising out of `dispatch()`.
- **Interface Segregation & DIP:** Orchestrators depend on minimal `Protocol`s (`LLMClientProtocol`, `LLMResponseLike`, `TokenEstimator`, `CompactionSummarizer`, `ContainerExecutor`, `AgentFactory`, `StepTraceSink`, `EndpointHealthProbe`).

## Directory Layout

| Path | Responsibility |
| --- | --- |
| `src/llm/` | Direct HTTP/SSE client (`RemoteLLMClient` supporting `remote_vllm` & `openai_compatible`), runaway-thinking cutoff, `.env` loader, and `SSHTunnel` *(local/gitignored)* |
| `src/tools/` | `WorkspaceSandbox`, `ToolRegistry`, `formatting.py`, `factory.py`, 6 local + 6 Docker tools (`list_dir`, `search_code`, `read_file`, `edit_file`, `write_file`, `run_shell`) |
| `src/memory/` | Three-tier `MemoryManager`, `PinnedFacts`, `ObservationTruncator` (260L / 24 KB), `TrajectoryStore` |
| `src/prompt/` | KV-cache-stable `PromptBuilder`, `ToolSchemaSerializer`, BFS `EnvironmentSnapshotBuilder`, `CharHeuristicTokenEstimator` (1.18×) |
| `src/agent/` | Shared `config.py` (`AgentConfig`, `LLMClientProtocol`), `state.py`, `guard.py`, `parser.py`, `verification.py`, backwards-compat `loop.py`, and CLI (`python -m src.agent --framework zero_framework\|langchain`) |
| `src/agent/zero_framework/` | Pure-Python, zero-framework ReAct agent (`ReactAgent` / `ZeroFrameworkReactAgent`) |
| `src/agent/langchain/` | LangChain + LangGraph `StateGraph` agent (`LangChainReactAgent`), `LLMClientChatModel`, `ChatOpenAI` factory, `DeveloperLangChainTool` wrappers, `LangChainPromptAdapter`, and `StepMetricsCallbackHandler` |
| `src/eval/` | `load_tasks`, `TaskWorkspaceManager`, `DockerSandboxManager`, `EvalRunner`, `EvalReporter`, CLI (`python -m src.eval`) |
| `src/observability/` | `StepTraceEvent` sub-models, `StepTraceSink`, `DiskStepTraceSink`, `LiveEventBus`, `EventBusStepSink`, `CompositeTraceSink` |
| `src/jobs/` | `TaskCatalogService` (mtime-cached), `JobDiskStore` + Windows-safe `atomic_write_text`, async `JobManager` (Mode A/B, cancel, rerun) |
| `src/api/` | FastAPI backend (`create_app`), 19 REST + SSE routes (`/api/health`, `/api/tasks`, `/api/jobs`, `/api/llm`), `DotenvConfigStore`, `RemoteLLMService`, `vllm_log_parser` |
| `docker/` | `Dockerfile.sandbox`, `Dockerfile.public`, Python 3.13 compatibility shims (`imp.py`, `telnetlib.py`) |
| `frontend/` | React 19 + TypeScript + Vite 6 glassmorphism web portal (`TaskLauncherView`, `JobsView`, `ObservabilityView`, `RemoteLLMView`, `PatchDiffViewer`) |
| `tests/` | 73 collected tests across 9 suites (`test_agent.py`, `test_tools.py`, `test_memory.py`, `test_prompt.py`, `test_eval.py`, `test_docker_sandbox.py`, `test_observability_and_api.py`, `test_llm_client.py`, `test_tunnel.py`) |
| `docs/` & `plan/` | Detailed component architecture docs (`docs/index.html`) and build tracker (`plan/index.html`) |

## Detailed Documentation

Open [`docs/index.html`](docs/index.html) in a browser for full subsystem documentation:

- [Architecture Overview](docs/index.html)
- [ReAct Loop & State](docs/react-loop.html)
- [Prompt Builder](docs/prompt-builder.html)
- [Memory Management](docs/memory-management.html)
- [Tools & Sandbox](docs/tools-execution.html)
- [Evaluation Harness](docs/evaluation-harness.html)
- [Docker Sandbox](docs/docker-sandbox.html)
- [Observability & Jobs](docs/observability-and-jobs.html)
- [FastAPI & Web Portal](docs/api-and-portal.html)

## Quickstart

### Run All Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### Launch Web Portal (FastAPI + React Glass UI)

1. **Install dependencies and build the frontend bundle (first time, or after editing `frontend/`):**

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   npm --prefix frontend install
   npm --prefix frontend run build
   ```

2. **Start the portal server (serves both FastAPI `/api/*` and the built React UI):**

   ```powershell
   .\.venv\Scripts\python.exe -m src.api --host 127.0.0.1 --port 8080
   ```

   Open `http://127.0.0.1:8080` in your browser.

3. **Frontend development mode with hot reload (optional, two terminals):**

   ```powershell
   # Terminal 1: FastAPI backend on port 8080
   .\.venv\Scripts\python.exe -m src.api

   # Terminal 2: Vite dev server on http://127.0.0.1:5173 (proxies /api -> :8080)
   npm --prefix frontend run dev
   ```

4. **Connecting an LLM & Running Tasks in the Portal:**
   - Open **LLM & Config** in the sidebar to choose `remote_vllm` (SSH tunnel + vLLM lifecycle controls with live weight-loading/GPU telemetry) or `openai_compatible` (direct base URL + API key).
   - Select catalog tasks (Mode B: Docker sandbox A/B) or add a custom local workspace task (Mode A) in **Tasks & Job Builder** to launch jobs with live SSE traces in **Step Observability** and diff review in **Jobs & Disk Folders**.

### Run Single-Task Agent CLI

```powershell
.\.venv\Scripts\python.exe -m src.agent `
  --workspace C:\path\to\repo `
  --task "Fix the off-by-one bug in parser.py and run pytest." `
  --max-steps 25 `
  --tunnel
```

### Run Evaluation Harness CLI

```powershell
.\.venv\Scripts\python.exe -m src.eval `
  --tasks eval-data/dataset/tasks.jsonl `
  --snapshots eval-data/dataset/snapshots `
  --output-dir results/baseline `
  --tunnel
```
