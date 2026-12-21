/**
 * Response shapes for every bridge endpoint the console reads.
 *
 * Source of truth: `serve/handler*.py`, `serve/notes_api.py`, `serve/api/lora.py`
 * and `serve/api/skills.py`; the mock engine on `:8091` pinned the verified heads
 * (2026-12-21). Verified fields are exact; nested parts the console does not read
 * yet stay `unknown` rather than guessed. No `any` at this boundary.
 */

/* ---------- envelope ---------- */

/** Error bodies the handler answers: `{"error": {"message"}}` (most routes) or `{"error": "text"}` (chat tools). */
export interface ApiErrorBody {
  error?: { type?: string; message?: string } | string
}

/* ---------- /metrics ---------- */

export interface MetricsEngineInfo {
  model?: string | null
  max_context?: number | null
  spill?: unknown
  expert_total?: number | null
  kv?: string | null
  /** Speculative decoding window (the Scheduler's Engine policy box). */
  spec?: number | null
  mtp_max?: number | null
  /** Suffix-lookup minimum; 0/false reports "Off". */
  lookup?: number | boolean | null
  preempted?: number | null
  preemptions?: number | null
  /** Engine RAM expert complement, MiB (the Memory Detail's Host memory box). */
  ram_experts_mib?: number | null
  /** Configured conversation-cache budget, MiB. */
  conversation_cache_mib?: number | null
}

/** One queued waiter as /metrics.live.queue reports it (the Scheduler's queue table). */
export interface QueueRow {
  api?: string | null
  model?: string | null
  prompt_tokens?: number | null
  waited_s?: number | null
  [key: string]: unknown
}

/** The expert cube's residency sample: one home-tier index per sampled expert + recent lookup weights. */
export interface ExpertsMap {
  /** Home tier per sampled expert (0 Local VRAM, 1 Other GPU VRAM, 2 Host RAM, 3 SSD). */
  tier?: number[]
  total?: number
  /** Recent lookup weight per sampled expert (drives cell brightness). */
  recent?: number[]
}

export interface MetricsSlotCounts {
  total?: number
  active?: number
  queue_depth?: number
}

export interface MetricsLive {
  state?: string | null
  prompt_tokens?: number | null
  generated?: number | null
  elapsed_s?: number | null
  tok_s?: number | null
  phase?: string | null
  prefill_tok_s_mean?: number | null
  load?: { kind?: string; percent?: number | null } | null
  queued?: number | null
  slots?: MetricsSlotCounts | null
  queue?: QueueRow[] | null
  kv?: { used_tokens?: number | null; capacity_tokens?: number | null } | null
  preempted?: number | null
}

/** One finished request as `/metrics.requests` reports it (the Overview error card reads `finish`/`time`/`id`/`path`/`model`). */
export interface MetricsRequest {
  id?: string
  path?: string | null
  model?: string | null
  api?: string | null
  finish?: string | null
  time?: number | null
  decode_tok_s?: number | null
  output_tokens?: number | null
  n_ctx?: number | null
  reasoning_effort?: string | null
  vision_route?: string | null
  vision_encode_ms?: number | null
  error?: string | null
  [key: string]: unknown
}

export interface GpuReading {
  index?: number
  mem_used?: number | null
  mem_total?: number | null
  /** Per-source VRAM split (experts, kv, ...); the KPI row sums `experts` + `kv`. */
  vram_parts?: Record<string, number> | null
  util?: number | null
  power?: number | null
  power_limit?: number | null
  temp?: number | null
  pcie_gen?: number | null
  pcie_width?: number | null
  /** Expert slots resident on this card (the Memory Detail's per-GPU box). */
  expert_slots?: number | null
  [key: string]: unknown
}

export interface MetricsHardware {
  gpus?: GpuReading[] | null
  cpu?: number | null
  ram_used?: number | null
  ram_total?: number | null
  disk_read_mb?: number | null
  [key: string]: unknown
}

export interface HardwareStaticGpu {
  index?: number
  name?: string
  bus?: string
}

export interface MetricsHardwareStatic {
  gpus?: HardwareStaticGpu[]
  cpu_name?: string
  cores?: number
  threads?: number
  driver?: string
  cuda?: string
}

export interface MetricsHistoryGpu {
  index?: number
  util?: (number | null)[]
  power?: (number | null)[]
  temp?: (number | null)[]
  mem_used?: (number | null)[]
  pcie_rx_mb?: (number | null)[]
  pcie_tx_mb?: (number | null)[]
}

export interface MetricsHistory {
  tok_s?: (number | null)[]
  prefill_tok_s_mean?: (number | null)[]
  slot_tok_s?: (number | null)[]
  gpus?: MetricsHistoryGpu[]
}

export interface MetricsTotals {
  since?: number
  requests?: number
  prompt?: number
  reused?: number
  written?: number
  prompt_ms?: number
  decode_ms?: number
  cost_input_per_million?: number
  cost_output_per_million?: number
  cost_cache_write_per_million?: number
  cost_cache_hit_per_million?: number
  cost_usd?: number
}

/** One row of `/v1/models` (and `/metrics.models`): the served models with their alias metadata. */
export interface ModelEntry {
  id: string
  object?: string
  created?: number
  owned_by?: string
  source?: string
  status?: { value?: string } | null
  asleep?: boolean
  meta?: { n_ctx?: number } | null
  architecture?: { input_modalities?: string[]; output_modalities?: string[] } | null
  reasoning?: { supported_efforts?: string[]; default_effort?: string } | null
  basalt?: { gpus?: number; gpu_ids?: number[] } | null
  context_length?: number | null
  /** Adapters an alias carries (the header's LoRA chips read these); absent on a plain alias. */
  adapters?: string[] | null
  looped?: boolean | null
  [key: string]: unknown
}

/** One best-record row (best.decode / best.prefill). */
export interface BestRecord {
  id?: string
  tok_s?: number | null
  output_tokens?: number | null
  read_tokens?: number | null
  time?: number | null
  [key: string]: unknown
}

/** The conversation cache as /metrics.conversation reports it. */
export interface ConversationCache {
  parked?: number | null
  bytes?: number | null
  evictions?: number | null
  refused?: number | null
  restored?: number | null
  restored_ms?: number | null
  [key: string]: unknown
}

export interface Metrics {
  engine: MetricsEngineInfo
  live: MetricsLive
  requests: MetricsRequest[]
  best: Record<string, unknown>
  /** The expert cube's sampled experts (Task 3 narrows the renderer side). */
  experts_map: ExpertsMap | null
  gaps: { engine_start?: number; [key: string]: unknown } | null
  started?: number
  totals?: MetricsTotals
  /** This worker's best eligible decode/prompt-read records (the Speed footer chips). */
  best?: { decode?: BestRecord; prefill?: BestRecord } | null
  /** The parked-conversation cache figures (the Slots KPI chip + Memory Detail box). */
  conversation?: ConversationCache | null
  hardware?: MetricsHardware | null
  hardware_static?: MetricsHardwareStatic | null
  history?: MetricsHistory | null
  models?: ModelEntry[]
  swap?: unknown | null
  startup?: { state?: string; total?: number; checked?: number; failed?: unknown[] } | null
  /** The physical K/V cell pool, when the engine reports one — never folded into logical slot context. */
  kv_pool?: { used_cells?: number; free_cells?: number; total_cells?: number } | null
  /** The server's image routing policy (e.g. `auto`), for the Scheduler's Engine policy box. */
  vision_policy?: string | null
}

/* ---------- /slots ---------- */

/** One scheduler slot row (logical context, not the physical KV pool). */
export interface SlotRow {
  id?: number
  n_ctx?: number
  is_processing?: boolean
  state?: string | null
  api?: string | null
  model?: string | null
  tok_s?: number | null
  generated?: number | null
  max_tokens?: number | null
  prompt_tokens?: number | null
  prefill_done?: number | null
  reused?: number | null
  ttft_s?: number | null
  draft_len?: number | null
  ctx_used?: number | null
  drafts_offered?: number | null
  drafts_accepted?: number | null
  started?: number | null
  path?: string | null
  prompt_ms?: number | null
  accept_pos?: unknown
  accept_hist?: unknown
  hit?: unknown
  /** The last dispatched native command for this slot's decode (GEN/SGEN/BGEN). */
  decode_mode?: string | null
  /** Zero-based native slot index (the decode_mode tooltip carries it). */
  native_slot?: number | null
  request_id?: string | null
  /** Image encoding route + the encoder's own time (not request wall time). */
  vision_route?: string | null
  vision_encode_ms?: number | null
  reasoning_effort?: string | null
  [key: string]: unknown
}

/* ---------- /health ---------- */

export interface Health {
  status?: string
  max_context?: number
  model?: string | null
  images?: boolean
  api_key?: boolean
  loaded?: boolean
  loading?: boolean
  service?: string
  percent?: number | null
  swap?: unknown | null
  /** `--health-loading 503` shape: progress 0..1 + a human message. */
  progress?: number | null
  message?: string | null
  startup?: unknown
  [key: string]: unknown
}

/* ---------- /v1/models ---------- */

export interface ModelsResponse {
  object?: string
  data?: ModelEntry[]
  models?: ModelEntry[]
}

/* ---------- /props ---------- */

export interface Props {
  default_generation_settings?: { n_ctx?: number; params?: Record<string, unknown> }
  total_slots?: number
  model_alias?: string
  chat_template?: string
  model_path?: string
  build_info?: string
  /** The server's own extensions beyond the OpenAI families (version, ...). */
  basalt?: Record<string, unknown>
  [key: string]: unknown
}

/* ---------- /api/monitor ---------- */

/** One request record as the monitor's gather() reports it. */
export interface MonitorRequestRecord {
  id?: string
  path?: string | null
  model?: string | null
  state?: string
  started_at?: number | null
  wallclock_s?: number | null
  http_status?: number | null
  ok?: boolean
  status?: string | null
  timings?: { prompt_ms?: number | null; predicted_per_second?: number | null; [key: string]: unknown } | null
  usage?: {
    prompt_tokens?: number | null
    completion_tokens?: number | null
    completion_tokens_details?: { reasoning_tokens?: number | null } | null
    [key: string]: unknown
  } | null
  json?: unknown
  [key: string]: unknown
}

export interface MonitorResponse {
  requests?: MonitorRequestRecord[]
  in_flight?: number
  capacity?: number
}

/* ---------- /api/logs ---------- */

export interface LogLine {
  id: number
  t: number
  src?: string
  /** "info" | "warn" | "err" — rows carry a text label as well as the colour. */
  lvl?: string
  msg?: string
  [key: string]: unknown
}

export interface LogsResponse {
  lines: LogLine[]
  last: number
}

/* ---------- notes (/notes/*) ---------- */

export interface NotesStamp {
  stamp?: string | number
  dream_active?: boolean
}

export interface NoteSummary {
  id?: string
  category?: string
  title?: string
  kind?: string
  text?: string
  updated?: number | null
  deleted?: boolean
  hits?: number
  [key: string]: unknown
}

export interface NotesListResponse {
  total?: number
  notes?: NoteSummary[]
}

export interface NotesOverview {
  stamp?: unknown
  stats?: Record<string, unknown>
  dream?: unknown
  global?: { rev?: number; tokens?: number; cap?: number; [key: string]: unknown } | null
  [key: string]: unknown
}

/** One note with its revisions (the reader/editor pane). */
export interface NoteDetail {
  id?: string
  category?: string
  title?: string
  kind?: string
  text?: string
  updated?: number | null
  deleted?: boolean
  revs?: unknown[]
  [key: string]: unknown
}

export interface NotesInbox {
  [key: string]: unknown
}

export interface NotesBatchResult {
  [key: string]: unknown
}

/* ---------- LoRA (/v1/lora*) ---------- */

export interface LoraOperation {
  steps?: unknown[]
  state?: string
  [key: string]: unknown
}

export interface LoraAdapterRow {
  id?: string
  about?: string | null
  status?: string
  aliases?: string[]
  looped?: boolean
  vram?: number | null
  last_used?: number | null
  revision?: string | null
  rank?: number | null
  update?: { available?: boolean; [key: string]: unknown } | null
  [key: string]: unknown
}

/** GET /v1/lora — the adapter library plus any operation the server is running. */
export interface LoraListResponse {
  adapters?: LoraAdapterRow[]
  operation?: LoraOperation | null
  engine_up?: boolean
  checked_at?: number | null
  [key: string]: unknown
}

/** POST /v1/lora/check and /v1/lora/add answer 202 with an operation to poll. */
export interface LoraOperationResponse {
  operation?: LoraOperation | null
  [key: string]: unknown
}

export interface LoraAliasRow {
  name?: string
  display?: string | null
  status?: string
  adapters?: unknown[]
  weights?: Record<string, number>
  protected?: boolean
  looped?: boolean
  instructions?: string | null
  skills?: unknown[]
  [key: string]: unknown
}

/** GET /v1/lora/aliases — the alias registry plus the rank cap and arena metadata. */
export interface LoraAliasesResponse {
  aliases?: LoraAliasRow[]
  r_cap?: number
  arena?: unknown[]
  [key: string]: unknown
}

/** POST /v1/lora/aliases/validate — errors, warnings and the packed-rank summary. */
export interface AliasValidation {
  ok?: boolean
  errors?: string[]
  warnings?: string[]
  [key: string]: unknown
}

/* ---------- skills (/v1/skills*) ---------- */

export interface SkillEntry {
  id?: string
  name?: string
  description?: string
  source?: unknown
  files?: unknown[]
  [key: string]: unknown
}

export interface SkillsResponse {
  root?: string
  skills?: SkillEntry[]
  [key: string]: unknown
}

/* ---------- chat (/v1/chat/completions) ---------- */

export type ChatRole = "system" | "user" | "assistant" | "tool"

export interface ChatMessage {
  role: ChatRole
  content?: string | unknown
  name?: string
  tool_call_id?: string
  [key: string]: unknown
}

export interface ChatCompletionRequest {
  model?: string
  messages: ChatMessage[]
  stream?: boolean
  tools?: unknown[]
  tool_choice?: string
  temperature?: number
  reasoning_effort?: string
  max_tokens?: number
  [key: string]: unknown
}

/** One parsed server-sent event; `data` is kept as text (the AI SDK / md layer parses it). */
export interface SseEvent {
  event?: string
  data: string
}

/**
 * The chat stream handle: the raw response, an ordered event iterator and a close
 * that cancels the body reader. Ends at `data: [DONE]` (not yielded) or body close.
 */
export interface ChatStream {
  response: Response
  read(): AsyncGenerator<SseEvent, void, void>
  close(): void
}
