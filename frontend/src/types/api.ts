export type ViewKey = "tasks" | "jobs" | "observability" | "llm";

export interface CatalogTask {
  task_key: string;
  instance_id: string;
  repo: string;
  base_commit: string;
  problem_statement: string;
  created_at: string;
  has_local_spec: boolean;
  has_local_snapshot: boolean;
}

export interface TaskSelectionItem {
  task_key: string;
  instance_id?: string;
  repo?: string;
  problem_statement?: string;
  workspace_path?: string | null;
}

export interface CreateJobPayload {
  name: string;
  tasks: TaskSelectionItem[];
  max_steps: number;
  mode: "native" | "text_react";
  max_tool_calls_per_step?: number;
  parallel_read_tools?: boolean;
  max_context_tokens?: number | null;
  max_output_tokens?: number | null;
  temperature?: number | null;
  enable_thinking?: boolean | null;
  shell_timeout_s?: number;
  max_verification_nudges?: number;
  verification_gate_min_remaining_steps?: number;
  extra_system_instructions?: string;
  use_tunnel: boolean;
  verify_tests: boolean;
  execution_target?: "local" | "remote";
  execution_backend?: "docker" | "venv";
  agent_framework?: "zero_framework" | "langchain";
  git_ref?: string;
  model_name?: string;
  auto_sync_traces?: boolean;
}

export interface RemoteJobSummary {
  job_id: string;
  name: string;
  status: string;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  agent_commit: string;
  agent_branch: string;
  requested_git_ref: string;
  model_name: string;
  tasks_count: number;
  remote_steps_count: number;
  remote_job_dir: string;
  exists_locally: boolean;
  local_status: string;
  local_steps_count: number;
  sync_status: string;
  sync_error: string | null;
  last_synced_at: string | null;
  auto_sync_traces: boolean;
}

export interface RemoteJobsListResponse {
  ok: boolean;
  error: string | null;
  remote_host: string;
  items: RemoteJobSummary[];
}

export interface RemoteSyncResult {
  ok: boolean;
  job_id: string;
  message: string;
  error: string | null;
  synced_files: number;
  synced_steps: number;
  last_synced_at: string | null;
  job: JobManifest | null;
}

export interface RemoteSyncAllResponse {
  ok: boolean;
  error: string | null;
  synced: number;
  failed: number;
  results: RemoteSyncResult[];
}

export interface RemoteDockerSetupResponse {
  ok: boolean;
  message: string;
  stdout: string;
  stderr: string;
}

export interface WorkspaceValidationResponse {
  exists: boolean;
  is_dir: boolean;
  is_git_repo: boolean;
  git_branch: string;
  resolved_path: string;
  message: string;
}

export interface TaskRunRecord {
  task_folder: string;
  task_key: string;
  instance_id: string;
  repo: string;
  problem_statement: string;
  workspace_path?: string | null;
  status: "PENDING" | "RUNNING" | "COMPLETED" | "FAILED";
  agent_status: string;
  steps_count: number;
  token_totals: {
    prompt_tokens?: number;
    completion_tokens?: number;
    total_tokens?: number;
    total_latency_ms?: number;
    avg_ttft_ms?: number | null;
  };
  final_answer: string;
  failure_reason: string | null;
  generated_patch: string;
  verification: {
    passed: boolean;
    patch_applied: boolean;
    test_patch_applied: boolean;
    exit_code: number | null;
    error: string | null;
    output: string;
  } | null;
  started_at: string | null;
  finished_at: string | null;
}

export interface JobManifest {
  job_id: string;
  name: string;
  status: "QUEUED" | "RUNNING" | "PAUSED" | "COMPLETED" | "PARTIAL_FAILED" | "FAILED" | "CANCELLED";
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  max_steps: number;
  mode: string;
  max_tool_calls_per_step?: number;
  parallel_read_tools?: boolean;
  max_context_tokens?: number | null;
  max_output_tokens?: number | null;
  temperature?: number | null;
  enable_thinking?: boolean | null;
  shell_timeout_s?: number;
  max_verification_nudges?: number;
  verification_gate_min_remaining_steps?: number;
  extra_system_instructions?: string;
  use_tunnel: boolean;
  verify_tests: boolean;
  execution_target?: "local" | "remote" | string;
  execution_backend?: "docker" | "venv" | string;
  agent_framework?: "zero_framework" | "langchain" | string;
  agent_commit?: string;
  agent_branch?: string;
  agent_dirty?: boolean | null;
  requested_git_ref?: string;
  model_name?: string;
  remote_host?: string;
  remote_project_dir?: string;
  remote_job_dir?: string;
  remote_pid?: number | null;
  sync_status?: string;
  sync_error?: string | null;
  last_synced_at?: string | null;
  auto_sync_traces?: boolean;
  tasks: TaskRunRecord[];
}

export interface PromptTrace {
  messages: Array<Record<string, unknown>>;
  tools: Array<Record<string, unknown>> | null;
  estimated_tokens: number;
  input_budget: number;
  compactions_triggered: number;
  within_budget: boolean;
}

export interface MemoryTrace {
  working_memory_text: string;
  active_turns: Array<{
    step_index: number;
    tool_name: string | null;
    tool_arguments: Record<string, unknown>;
    observation: string;
    evicted: boolean;
    is_parse_feedback: boolean;
  }>;
  total_raw_turns: number;
  compacted_turn_count: number;
  modified_files: string[];
  inspected_files: string[];
  recent_failures: string[];
}

export interface LLMResponseTrace {
  content: string;
  reasoning_content: string | null;
  tool_calls: Array<{
    id: string;
    name: string;
    arguments_raw: string;
    arguments: Record<string, unknown> | null;
    parse_error: string | null;
  }>;
  finish_reason: string;
  usage: Record<string, number>;
  latency_ms: number;
  ttft_ms: number | null;
}

export interface ToolExecutionTrace {
  tool_name: string;
  tool_call_id: string;
  arguments: Record<string, unknown>;
  success: boolean;
  output: string;
  error: string | null;
  metadata: Record<string, unknown>;
  duration_ms: number;
  loop_decision: string;
  loop_nudge: string | null;
}

export interface StepTraceEvent {
  job_id: string;
  task_id: string;
  step_index: number;
  timestamp_utc: string;
  action_kind: string;
  status: string;
  execution_mode?: "single" | "parallel" | "sequential" | string;
  batch_duration_ms?: number;
  parse_error: string | null;
  token_totals: Record<string, unknown>;
  prompt: PromptTrace;
  memory_before: MemoryTrace;
  memory_after: MemoryTrace;
  llm_response: LLMResponseTrace;
  tool_executions: ToolExecutionTrace[];
}

export type LLMMode = "remote_vllm" | "openai_compatible";

export interface LLMConfigDTO {
  llm_mode: LLMMode;
  llm_base_url: string;
  llm_model: string;
  llm_api_key: string;
  llm_max_context_tokens: number;
  llm_max_output_tokens: number;
  llm_temperature: number;
  llm_enable_thinking: boolean;
  // Remote vLLM / SSH fields (used only when llm_mode === "remote_vllm")
  vllm_host: string;
  vllm_port: number;
  vllm_served_model_name: string;
  vllm_max_model_len: number;
  vllm_gpu_memory_utilization: number;
  vllm_gpu_id: string;
  vllm_tmux_session: string;
  vllm_idle_timeout_seconds?: number;
  remote_ssh_host: string;
  remote_ssh_user: string;
  remote_project_dir: string;
  remote_conda_bin: string;
  remote_model_path: string;
  remote_log_dir: string;
  tunnel_local_port: number;
  tunnel_remote_port: number;
}

export type LoadingStage =
  | "idle"
  | "starting"
  | "loading_weights"
  | "kv_cache"
  | "cuda_graphs"
  | "ready"
  | "error";

export interface ModelLoadingProgress {
  stage: LoadingStage;
  label: string;
  percent: number | null;
  detail: string;
  eta: string;
  log_tail: string;
}

export interface GPUInfo {
  index: number;
  memory_used_mib: number;
  memory_total_mib: number;
  memory_free_mib: number;
  utilization_pct: number;
}

export interface LLMStatusResponse {
  llm_mode?: LLMMode;
  llm_base_url?: string;
  tunnel_managed: boolean;
  tunnel_running: boolean;
  tunnel_url: string;
  local_port_open: boolean;
  llm_reachable: boolean;
  served_models: string[];
  remote_tmux_active: boolean | null;
  gpu_summary: string;
  gpus?: GPUInfo[];
  last_probe_age_s?: number | null;
  loading_progress?: ModelLoadingProgress | null;
  error: string | null;
}

export interface RemoteModelPreset {
  model_id: string;
  label: string;
  script: string;
  model_path: string;
  tmux_session: string;
  default_max_model_len: number;
  context_options: number[];
}

export interface RemoteControlResult {
  ok: boolean;
  action: string;
  message: string;
  stdout: string;
  stderr: string;
}
