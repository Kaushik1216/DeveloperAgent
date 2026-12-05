# Developer Agent

Zero-framework, low-level software engineering agent built in pure Python (`httpx` + stdlib only), structured around strict Low-Level Design (LLD) and SOLID boundaries.

## Architecture & LLD Principles

### Package Dependency DAG (Acyclic)

```
src/tools/   ──►  src/memory/  ──►  src/prompt/  ──►  src/agent/  ──►  src/eval/
(Sandbox,         (3-Tier Memory,   (5-Layer Prompt,  (ReAct Loop,     (Task Runner,
 Registry,         Truncator,        Serializer,       Parser, Guard,   Git Verification,
 File/Shell)       JSONL Store)      Budgeter)         State, CLI)      Reporter, CLI)
                                                           ▲
                                                           │ (Protocol / DIP)
                                                      src/llm/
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
  - `ReactAgent` depends on `LLMClientProtocol` (satisfied by `RemoteLLMClient` and test doubles).
  - `PromptBuilder` depends on `TokenEstimator` (`CharHeuristicTokenEstimator` default).
  - `MemoryManager` accepts an optional `CompactionSummarizer` protocol.
  - `EvalRunner` depends on `AgentFactory` (`DefaultAgentFactory` default).

## Directory Layout

| Path | Responsibility |
| --- | --- |
| `src/llm/` | Direct HTTP/SSE client (`RemoteLLMClient`) and SSH port-forward manager (`SSHTunnel`) |
| `src/tools/` | `WorkspaceSandbox`, `ToolRegistry`, `list_dir`, `search_code`, `read_file`, `edit_file`, `write_file`, `run_shell` |
| `src/memory/` | Three-tier `MemoryManager`, `PinnedFacts`, `ObservationTruncator`, `TrajectoryStore` |
| `src/prompt/` | 5-layer KV-cache stable `PromptBuilder`, `ToolSchemaSerializer`, `EnvironmentSnapshotBuilder`, `CharHeuristicTokenEstimator` |
| `src/agent/` | `ReactAgent`, `AgentState`, `ActionParser`, `LoopDetector`, CLI (`python -m src.agent`) |
| `src/eval/` | `load_tasks`, `TaskWorkspaceManager`, `EvalRunner`, `EvalReporter`, CLI (`python -m src.eval`) |
| `tests/` | Unit & integration tests (`test_tools.py`, `test_memory.py`, `test_prompt.py`, `test_agent.py`, `test_eval.py`, `test_llm_client.py`, `test_tunnel.py`) |
| `docs/` & `plan/` | Component architecture portal and build tracker |

## Quickstart

### Run All Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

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
