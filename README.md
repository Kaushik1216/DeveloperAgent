# Developer Agent

Zero-framework, low-level software engineering agent built in pure Python (`httpx` + stdlib only), structured around strict Low-Level Design (LLD) and SOLID boundaries.

## Architecture & LLD Principles

### Package Dependency DAG (Acyclic)

```
src/observability/ ◄─────────────────────────────────────────────────────────┐
(StepTraceSink, DiskStepTraceSink, LiveEventBus)                             │
       ▲                                                                     │
       │ (Protocol / DIP)                                                    │
src/tools/   ──►  src/memory/  ──►  src/prompt/  ──►  src/agent/  ──►  src/eval/
(Sandbox,         (3-Tier Memory,   (5-Layer Prompt,  (ReAct Loop,     (Task Runner,
 Registry,         Truncator,        Serializer,       Parser, Guard,   Git Verification,
 File/Shell)       JSONL Store)      Budgeter)         State, CLI)      Reporter, CLI)
                                                           ▲                  ▲
                                                           │ (Protocol / DIP) │
                                                      src/llm/ ◄──── src/jobs/ ◄──── src/api/ ◄──── frontend/
                                                                     (JobManager,    (FastAPI REST   (React Glass UI,
                                                                      DiskStore,      + SSE Streams,  Sidebar Views,
                                                                      TaskCatalog)    LLM Service)    Step Inspector)
```

### SOLID Design Mapping

- **Single Responsibility (SRP):**
  - `WorkspaceSandbox` (`src/tools/sandbox.py`): canonical path confinement and symlink escape blocking.
  - `ToolSpec` (`src/tools/schema.py`): parameter schema definition and strict runtime type validation.
  - `ObservationTruncator` (`src/memory/truncator.py`): deterministic head+tail line and byte clamping.
  - `TrajectoryStore` (`src/memory/store.py`): append-only raw JSONL persistence untouched by prompt compaction.
  - `ActionParser` (`src/agent/parser.py`): native `tool_calls[]` and `<tool_call>` text ReAct normalization.
  - `LoopDetector` (`src/agent/guard.py`): consecutive duplicate and 2-step oscillation cycle detection.
- **Open/Closed (OCP):** Add new tools by subclassing `BaseTool` and registering into `ToolRegistry`; prompt schema serialization, validation, and ReAct dispatch adapt automatically.
- **Liskov Substitution (LSP):** Every tool implements `BaseTool.spec` and `BaseTool.execute(...) -> ToolResult`.
- **Interface Segregation & Dependency Inversion (ISP / DIP):**
  - `ReactAgent` depends on `LLMClientProtocol` and `StepTraceSink` (satisfied by `DiskStepTraceSink`, `EventBusStepSink`, and `CompositeTraceSink`).
  - `PromptBuilder` depends on `TokenEstimator` (`CharHeuristicTokenEstimator` default).
  - `MemoryManager` accepts an optional `CompactionSummarizer` protocol.
  - `EvalRunner` depends on `AgentFactory` (`DefaultAgentFactory` default).
  - `JobManager` isolates disk persistence (`JobDiskStore`), catalog resolution (`TaskCatalogService`), and live SSE broadcasting (`LiveEventBus`) from FastAPI route handlers.

## Directory Layout

| Path | Responsibility |
| --- | --- |
| `src/llm/` | Direct HTTP/SSE client (`RemoteLLMClient`) and SSH port-forward manager (`SSHTunnel`) |
| `src/tools/` | `WorkspaceSandbox`, `ToolRegistry`, `list_dir`, `search_code`, `read_file`, `edit_file`, `write_file`, `run_shell` |
| `src/memory/` | Three-tier `MemoryManager`, `PinnedFacts`, `ObservationTruncator`, `TrajectoryStore` |
| `src/prompt/` | 5-layer KV-cache stable `PromptBuilder`, `ToolSchemaSerializer`, `EnvironmentSnapshotBuilder`, `CharHeuristicTokenEstimator` |
| `src/agent/` | `ReactAgent`, `AgentState`, `ActionParser`, `LoopDetector`, CLI (`python -m src.agent`) |
| `src/eval/` | `load_tasks`, `TaskWorkspaceManager`, `EvalRunner`, `EvalReporter`, CLI (`python -m src.eval`) |
| `src/observability/` | Per-step trace models (`StepTraceEvent`, `PromptTrace`, `MemoryTrace`, `LLMResponseTrace`, `ToolExecutionTrace`), `StepTraceSink` protocol, `DiskStepTraceSink`, and `LiveEventBus` |
| `src/jobs/` | `TaskCatalogService`, `JobDiskStore` (`jobs/<job_id>/<task_folder>/step_XXXX.json`), and async `JobManager` |
| `src/api/` | FastAPI backend (`create_app`), REST + SSE endpoints for tasks, jobs, steps, and `RemoteLLMService` |
| `frontend/` | React + TypeScript + Vite glassmorphism web portal (Tasks & Job Builder, Jobs & Disk Folders, Step Observability, Remote LLM Control) |
| `tests/` | Unit & integration tests (`test_tools.py`, `test_memory.py`, `test_prompt.py`, `test_agent.py`, `test_eval.py`, `test_observability_and_api.py`, `test_llm_client.py`, `test_tunnel.py`) |
| `docs/` & `plan/` | Component architecture portal and build tracker |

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
   .\.venv\Scripts\python.exe -m src.api
   ```

   Open `http://127.0.0.1:8080` in your browser. Use `--host` and `--port` to override the defaults:

   ```powershell
   .\.venv\Scripts\python.exe -m src.api --host 127.0.0.1 --port 8080
   ```

3. **Frontend development mode with hot reload (optional, two terminals):**

   ```powershell
   # Terminal 1: FastAPI backend on port 8080
   .\.venv\Scripts\python.exe -m src.api

   # Terminal 2: Vite dev server on http://127.0.0.1:5173 (proxies /api -> :8080)
   npm --prefix frontend run dev
   ```

4. **Connecting Remote vLLM & Running Tasks in the Portal:**
   - Connect your VPN so `REMOTE_SSH_HOST` (configured in `.env`) is reachable.
   - Open **Remote LLM & Config** in the sidebar to start/stop the remote vLLM server (`Start vLLM` / `Stop vLLM`) and local SSH port-forward (`Start Tunnel` / `Stop Tunnel`).
   - Select tasks in **Tasks & Job Builder** to launch jobs; live traces and persisted JSONs (`jobs/<job_id>/<task_folder>/step_XXXX.json`) appear in **Step Observability** and **Jobs & Disk Folders**.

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
