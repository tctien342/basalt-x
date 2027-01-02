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
  expert_slots?: number | null
  expert_slots_primary?: number | null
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
  /** The server's own work, by its job's name: it waits for the user, not the other way round. */
  background?: string | null
  /** Why it stands still (background work only): paused by the user, for a request, or until nothing else runs. */
  paused?: "hand" | "request" | "busy" | null
  [key: string]: unknown
}

/** The expert cube's residency sample: one home-tier index per sampled expert + recent lookup weights. */
export interface ExpertsMap {
  /** Home tier per sampled expert (0 Local VRAM, 1 Other GPU VRAM, 2 Host RAM, 3 SSD). */
  tier?: number[]
  total?: number
  /** Lookups of each sampled expert in the last second. */
  routed?: number[]
  /** Recent lookup weight per sampled expert (drives cell brightness). */
  recent?: number[]
}

export interface MetricsSlotCounts {
  total?: number
  active?: number
  queue_depth?: number
  /** How many of them are kept for the engine's own decisions. */
  system?: number
  /** The server's own work that stands still without a slot. Nobody waits behind it. */
  aside?: number
  /** How many of these the user paused: they are not in the queue. */
  paused?: number
}

export interface MetricsLive {
  state?: string | null
  prompt_tokens?: number | null
  generated?: number | null
  elapsed_s?: number | null
  tok_s?: number | null
  phase?: string | null
  prefill_tok_s_mean?: number | null
  /** `kind`: weights or wake; only the first knows how far it is, and how many GiB are in place. */
  load?: { kind?: string; percent?: number | null; gib?: number | null } | null
  queued?: number | null
  slots?: MetricsSlotCounts | null
  queue?: QueueRow[] | null
  kv?: { used_tokens?: number | null; capacity_tokens?: number | null } | null
  preempted?: number | null
  /** Search vectors that are made while nobody asks: no request, and no slot. Null: none to make. Not sent by an older server. */
  indexing?: Indexing | null
}
/** `done` of `total` passages of a knowledge source have their vector. `per_s`: the pace of the last calls; `waits`: why it rests now; `layers`: up to which layer the engine computes for it, and how many there are. */
export interface Indexing { source: string; name: string; done: number; total: number; per_s: number | null; waits: string | null; layers?: [number, number] | null }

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
  /** The quality mode it ran in; null for an engine without modes. */
  quality_mode?: string | null
  /** Settings the engine could not follow in this reply. Absent from older servers. */
  left_out?: string[] | null
  /** The passes of a looped reply; null for a plain one. */
  loop?: number | null
  /** The experts it ran with, as the engine counted them last; null with the whole model and its own number a word. Absent from older servers. */
  experts?: SlotExperts | null
  vision_route?: string | null
  vision_encode_ms?: number | null
  error?: string | null
  [key: string]: unknown
}

export interface GpuReading {
  index?: number
  mem_used?: number | null
  mem_total?: number | null
  /** VRAM by what holds it, in bytes: experts, kv, model, draft, lora, other. */
  vram_parts?: Record<string, number> | null
  util?: number | null
  power?: number | null
  power_limit?: number | null
  temp?: number | null
  /** What holds the clocks down, in words; empty for nothing. */
  throttle?: string | null
  pcie_gen?: number | null
  pcie_width?: number | null
  /** Expert slots resident on this card (the Memory Detail's per-GPU box). */
  expert_slots?: number | null
  [key: string]: unknown
}

/** What is hot or slowed by it, beside the cards. `throttled`: the part of the last 30 s; null when it cannot be counted. */
export type GuardMode = "auto" | "own" | "off"
/** A device as the guard sees it (`/v1/engine/guard`): `hold` the temperature it is held below (null: not held), `auto` what the guard would choose, `alarm` the
 * device's own limit, `learnt` where it was seen to throttle, `rest` the time the engine rests for it, in percent of the time it works. */
export interface GuardDevice {
  id: string; kind: "gpu" | "cpu" | "ram" | "ssd"; index: number; temp: number | null; alarm: number | null; learnt: number | null; throttled: number
  mode: GuardMode; auto: number | null; hold: number | null; rest: number
}
export interface GuardResponse { devices: GuardDevice[]; refused: string; least: number }

export interface Thermals {
  ram: { cpu: number; channel: number; temp: number | null; throttled: number | null }[]
  cpu: { cpu: number; temp: number | null; throttled: number | null }[]
  ssd: { temp: number; limit: number | null }[]
  ram_errors: number | null
}

export interface MetricsHardware {
  thermals?: Thermals | null
  /** The device guard; null on a server without one. */
  guard?: GuardDevice[] | null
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
  slot_tok_s?: (number | null)[][]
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
  reasoning?: { supported_efforts?: string[]; default_effort?: string | null; /** What an alias's modes can be on this model, lowest first. */ levels?: string[]; /** An alias with modes of its own: `supported_efforts` are all it has. */ own_modes?: boolean } | null
  basalt?: { gpus?: number; gpu_ids?: number[] } | null
  context_length?: number | null
  /** Adapters an alias carries (the header's LoRA chips read these); absent on a plain alias. */
  adapters?: string[] | null
  looped?: boolean | null
  /** The avatar that was picked for an alias (`lib/avatar.ts`); absent when it follows from the name. */
  avatar?: string
  /** It edits files in the chat's /tmp on the server and sends them, while it thinks. */
  working_folder?: boolean
  /** It does so for a request with `working_folder: true`, whatever the alias says. */
  working_folder_on_request?: boolean
  /** The most calls of the server's own tools in one reply, when its alias has a number for it. */
  max_tool_calls?: number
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

/** The thin 2-bit copies of experts in RAM (`q2-cache-gib`). The last five and `loaded` are totals since the engine started. */
export interface ExpertCopies {
  held: number
  /** Places there are now, and how many are wanted: they differ while the size changes. */
  room: number
  target: number
  /** All experts of the model. */
  experts: number
  /** What one copy takes. */
  bytes: number
  linked: number
  /** Being read from the disk now. */
  loading: number
  loaded: number
  /** While writing: experts found on no card, those of them a copy was allowed to serve, and those one did serve. */
  missed: number
  allowed: number
  used: number
  /** The same for short prompts read in performance mode, where a copy may serve every miss. */
  read_missed: number
  read_used: number
}

export interface Sandbox { id: string; tool: string; ran: number; running: boolean; busy: boolean; idle_s: number; started: number | null }

export interface Metrics {
  engine: MetricsEngineInfo
  live: MetricsLive
  requests: MetricsRequest[]
  /** The expert cube's sampled experts (Task 3 narrows the renderer side). */
  experts_map: ExpertsMap | null
  /** The rows of the n-gram table held in RAM, and the share of those asked for lately that the SSD had to read. An engine that does not count them: null. */
  table_rows?: { held: number; room: number; bytes: number; ssd_share: number | null } | null
  /** Null or absent: an engine without copies. */
  expert_copies?: ExpertCopies | null
  /** The conversations in which the engine ran tools of its own in the last five minutes. `started`: when the request began that goes on in it. */
  sandboxes?: Sandbox[]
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
/** Which experts a slot at work may pick, and how many a token uses. Absent: all of them, ten a token. */
export interface SlotExperts {
  name?: string
  /** Chosen from the prompt, once it is read. */
  auto?: boolean
  /** How many of a layer's experts it may pick, now. */
  kept: number
  of: number
  /** The bounds between which `kept` moves while it writes. */
  least?: number
  most?: number
  /** How many experts one token uses, when that follows the token: the bounds, and the mean lately. */
  k?: { least: number; most: number; mean?: number | null } | null
}
export interface SlotRow {
  /** Worked out here: the last picture of an idle slot's last request, for a while (`app/recall.ts`). */
  last?: SlotRow
  experts?: SlotExperts | null
  /** The LoRA adapters it runs with. */
  loras?: string[] | null
  /** What leads the thinking of the request that runs in it (`Led` in features/thinking/domain.ts). Absent from older servers. */
  thinking_template?: unknown
  /** The thinking mode it runs in, when there is more to say than its effort (`RanIn` in features/thinking/modes.ts). */
  thinking_mode?: unknown
  /** The engine's own tool that runs now, how many calls with it, and for how long: the slot waits for it. Absent from older servers. */
  tool?: { name: string; calls: number; s: number } | null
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
  /** The server's own work in it, by its job's name; a request of the user takes the slot when it needs one. */
  background?: string | null
  /** Kept for the engine's own decisions: no conversation runs there. */
  system?: boolean
  /** The server's own work, standing still while a request of the owner runs. Absent from servers that do not say it. */
  held?: boolean
  request_id?: string | null
  /** Image encoding route + the encoder's own time (not request wall time). */
  vision_route?: string | null
  vision_encode_ms?: number | null
  reasoning_effort?: string | null
  /** The quality mode it ran in; null for an engine without modes. */
  quality_mode?: string | null
  /** Settings the engine could not follow in this reply. Absent from older servers. */
  left_out?: string[] | null
  /** The passes of a looped reply; null for a plain one. */
  loop?: number | null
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
  /** The server's own work that stands still now, and why (as QueueRow). */
  paused?: string | null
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

/** A private batch: tools that the engine ran inside the thinking. `at_s` after the request began; `ms` null while it runs; `from`, `to`: where its text stands in the thinking. */
export interface PrivateCall { tool: string; args: string; ok?: boolean; result?: string; cut?: number; /** No call: the reply waited here for the end of this job, which an earlier call began. */ job?: string }
/** What the server did with the old part of a conversation for this reply (an alias with context size Infinity); tokens before and after. */
export interface ContextFold { state: "plan" | "folding" | "ready" | "swapped" | "sync"; before?: number | null; after?: number | null; nodes?: number; levels?: number }
/** Where the loop guard stepped in, for the console's chat: it closed the thinking there, ended the reply, or took back the last call, of which only parts had come. */
export type LoopGuarded = "thinking" | "answer" | "repeat" | "call"
export interface ContextLoad { pins: number; facts: number; flow: number; tail: number; out: number; total: number }
/** A piece of older work: messages `lo` to `hi`, folded so many times. */
export interface ContextNode { id: string | number; level: number; status: "verified" | "claimed" | "failed" | "open" | "paused"; title: string; tokens: number; lo: number; hi: number }
/** GET /v1/context/<conversation>. */
export interface ContextView { budget: ContextLoad; used: ContextLoad; nodes: ContextNode[]; archived: number }
export interface PrivateStep { at_s: number; ms: number | null; from: number | null; to: number | null; calls: PrivateCall[]; /** Behind its results the page's reminder stands (features/chat/todo.ts). Only the chat has it. */ reminded?: true; /** No tool: here the user said this while the reply ran (features/chat/steer.ts). Only the chat has it. */ user?: string[] }

/** The client that sent a request (serve/clients.py): what its headers or its text say. `kind`: harness, web, sdk, console (this page), own (the server itself) or unknown. */
export interface Who { id: string; name: string; kind: string; version?: string; /** In a list's `whos`: it is no known client and stands with the others of that kind. */ other?: boolean; /** It said only its library: "words", known by a request that only this client writes, or "hand", named by the owner. */ how?: "words" | "hand" }
/** Where a request came from whose client says only its library: `key` names it to the server, `place` says it to people ("this machine"). */
export interface Origin { key: string; place: string }
/** A conversation: `own` and `client` count tool calls, `now` is the private tool that runs. */
export interface Session { id: string; title: string; models: string[]; first: number; last: number; requests: number; failed: number; busy_s: number; out: number; own: number; client: number; running: number; now?: string; tail?: string; /** Absent from older servers. */ who?: Who; from?: Origin | null }
export interface SessionTurn extends MonitorRequestRecord {
  id: string; model: string; path: string; state: string; started_at: number; finished_at?: number | null
  first_token_s?: number | null; wrote_s?: number | null; error?: { message?: string } | null
  /** What came since the model's last turn, and how many messages stand before it. */
  fresh: { role: string; text: string; cut?: number; id?: string }[]; before: number
  steps: PrivateStep[]; reasoning?: string; output?: string; tool_calls?: MonitorToolCall[]
}
export interface SessionsResponse {
  sessions: Session[]; /** The server keeps them at all. */ kept: boolean; days: number; more: boolean
  /** How many there are of each client, aliases and state ("running", "failed" or ""), and the clients by name. */
  groups?: { who: string; models: string[]; state: string; count: number }[]; whos?: Who[]
}

export interface MonitorResponse {
  requests?: MonitorRequestRecord[]
  in_flight?: number
  /** A server without a log on disk: so many of each kind in memory. */
  capacity?: number
  /** With one: how long they are kept, whether older ones fit the filters, and how many there are in all. */
  days?: number
  more?: boolean
  groups?: { kind: string; model: string; state: string; who?: string; count: number }[]
  whos?: Who[]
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

/** One frame of /api/logs/stream: new lines since \, the resume cursor, the buffer instance. */
export interface LogStreamFrame {
  lines?: LogLine[]
  next?: number
  instance_id?: string | number
  dropped?: boolean
  reset?: boolean
}

/** One tool call the request made (name + raw arguments, an id to cite). */
export interface MonitorToolCall {
  name?: string
  arguments?: string
  id?: string
}

/** One offered tool and its parsed parameters (the reader's Tools view). */
export interface MonitorToolDef {
  name?: string
  description?: string
  params?: { name?: string; type?: string; required?: boolean; description?: string }[]
}

/* ---------- notes (/notes/*) ---------- */

/** GET /notes/stamp — the write watermark and whether a dream run is in flight. */
export interface NotesStamp {
  stamp?: number
  dream_active?: boolean
}

/** A note's closest same-category neighbour (serve/notes.py `_near`), when one exists. */
export interface NoteNear {
  id?: string
  title?: string
  score?: number
}

/** One revision row (serve/notes.py `_rev`); `before`/`after` hold the changed fields. */
export interface NoteRevision {
  rev?: number
  op?: string
  before?: Record<string, unknown> | null
  after?: Record<string, unknown> | null
  at?: number | null
  source?: string
  batch?: string
  /** Batch-revision rows only: the note's display id, null for category describes. */
  note_id?: string | null
}

/** A listing row (serve/notes.py `_row`) — shared by /notes/list and /notes/note. */
export interface NoteSummary {
  /** Display id like "mistakes#7". */
  id?: string
  /** The note number (the route id). */
  note?: number
  category?: string
  title?: string | null
  kind?: string | null
  text?: string
  created?: number | null
  updated?: number | null
  hits?: number
  /** Deletion timestamp, null while live. */
  deleted?: number | null
  replaced_by?: string | null
  revs?: number
  near?: NoteNear | null
  /** 0-3 topic slugs. */
  tags?: string[]
  /** A global preference only: the owner's answer, "ask" while there is none to this text. */
  preference?: "follow" | "data" | "ask" | null
  /** Search rows only (/notes/list?q=): the hybrid score. */
  score?: number
}

export interface NotesListResponse {
  total?: number
  notes?: NoteSummary[]
  /** Echoed by the search branch only. */
  query?: string
}

/** POST /notes/search (serve/note_search.py). `plain`: why it is only what the ordinary search finds. */
/** One row made from a note: what a question that names `name` is answered with. */
export interface FactFields { name: string; names: string[]; relation: string; words: string[]; answer: string }
export interface NoteFact extends FactFields {
  id: number
  note: string
  title: string
  /** "ui": the owner wrote it. */
  by: string
  updated: number
  /** Other rows that say something else of the same thing; none of them is used. */
  clash: number[]
}
export interface NoteFacts {
  total: number
  clashes: number
  /** Notes that were not read for facts yet. */
  waiting: number
  /** Whether they are being read. */
  reading: boolean
  facts: NoteFact[]
  /** {relation: what it says} */
  relations: Record<string, string>
}

export interface NoteSearch {
  notes: NoteSummary[]
  searched: string
  by: string | null
  plain: string | null
  rounds: { queries: string[]; category: string; kind: string; tag: string; found: string[] }[]
  seconds: number
}

export interface NoteAround { id: string; category: string; title: string; kind: string; score: number }

/** One note plus its revision history (GET /notes/note). */
export interface NoteDetail extends NoteSummary {
  /** The live notes closest in meaning, closest first; the score is for their order and distance. Empty without a vector. */
  around?: NoteAround[]
  /** The alias of the agent that wrote it. */
  alias?: string | null
  history?: NoteRevision[]
}

/** A per-category count row (serve/notes.py `stats`). */
export interface NoteCategoryStat {
  slug?: string
  about?: string
  /** Other slugs that mean this project. */
  aliases?: string[]
  /** global and general: not projects. */
  reserved?: boolean
  live?: number
  deleted?: number
}

export interface NotesStats {
  live?: number
  deleted?: number
  categories?: NoteCategoryStat[]
  global_tokens?: number
  global_cap?: number
  global_target?: number
  bytes?: number
  inbox?: { processing?: number; rejected?: number }
}

/** GET /notes/overview `dream` (serve/dream.py `state`). */
export interface DreamState {
  active?: boolean
  run?: string | null
  step?: string | null
  started?: number | null
  window?: string | null
  tz?: string | null
  idle_min?: number | null
  last_night?: string | null
  /** The store it is at while it runs: "" the shared one. */
  space?: string | null
}

/** One note store: the shared one has no name, the others are those of aliases with notes of their own. */
export interface NotesSpace { name: string; live: number; aliases: string[] }

export interface NotesOverview {
  /** Absent on a server that keeps one store. */
  spaces?: NotesSpace[]
  stamp?: number
  /** Most used first, live notes. */
  tags?: { tag: string; notes: number }[]
  /** Live notes per kind. */
  kinds?: Record<string, number>
  stats?: NotesStats
  dream?: DreamState | null
  /** Global preferences waiting for the owner's answer. */
  asked?: NoteSummary[]
  global?: { rev?: number; tokens?: number; cap?: number; target?: number } | null
}

/** GET /notes/global — the global block and its cap/target/placement. */
export interface NotesGlobal {
  rev?: number
  text?: string
  tokens?: number
  cap?: number
  target?: number
  placement?: string
}

/** One inbox row (serve/notes.py `inbox_listing`). */
export interface InboxItem {
  id?: string
  category?: string
  title?: string | null
  text?: string
  kind?: string | null
  replaces?: string | null
  alias?: string | null
  conv?: string | null
  created?: number | null
  status?: string
  note?: string | null
  reason?: string | null
  revised?: Record<string, unknown> | null
  tags?: string[]
  batch?: string | null
  tries?: number
  tried?: number | null
  at?: number | null
}

export interface NotesInboxListing {
  total?: number
  items?: InboxItem[]
}

/** One dream step row (serve/dream.py step dicts). */
export interface DreamStep {
  name?: string
  status?: string
  why?: string | null
  calls?: number
  tokens_in?: number
  tokens_out?: number
  ms?: number
  applied?: Record<string, number>
  refused?: Record<string, number>
}

/** One dream run summary (serve/dream.py `history`). */
export interface DreamRun {
  run?: string
  done?: string[]
  skipped?: string[]
  applied?: Record<string, number>
  refused?: Record<string, number>
  cancelled?: boolean
  steps?: DreamStep[] | null
  calls?: number
  tokens_in?: number
  tokens_out?: number
  nothing?: string | null
  /** Categories where nothing had changed since their last tidy. */
  left_alone?: number
  notes_before?: number
  notes_after?: number
  global_before?: number
  global_after?: number
  seconds?: number
  undone?: boolean
}

export interface DreamLogResponse {
  runs?: DreamRun[]
}

/** GET /notes/batch — one batch's revisions, oldest first. */
export interface NotesBatch {
  revs?: NoteRevision[]
  undone?: boolean
}

/**
 * One write's answer (serve/notes_api.py `_written`): the ui batch id plus its
 * result (`result`) or one result per op (`results`, /notes/edit). A refused op
 * carries `error`; /notes/create's result carries the new note's `id`.
 */
export interface NotesBatchResult {
  batch?: string
  result?: { id?: string; status?: string; note?: string; error?: string; [key: string]: unknown }
  results?: Array<{ id?: string; status?: string; note?: string; error?: string; [key: string]: unknown }>
  /** /notes/undo: how many revisions were reverted. */
  reverted?: number
  /** /notes/dream/run: 202 started, 409 skipped (with `skipped`). */
  started?: boolean
  skipped?: string
  /** /notes/dream/cancel. */
  cancelled?: boolean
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
  looped?: boolean | number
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
  quality_mode?: string
  expert_prior?: string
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

/* ---------- engine settings changed while it runs (/v1/engine/settings) ---------- */

export type SettingValue = number | boolean | string

export interface EngineSetting {
  key: string
  group: string
  label: string
  help: string
  type: "int" | "float" | "bool" | "choice"
  /** What runs now. */
  value: SettingValue
  /** The value of serve.json, or the flag's own. */
  default: SettingValue
  min?: number | null
  max?: number | null
  step?: number | null
  unit?: string | null
  choices?: (string | number)[] | null
  source?: "engine" | "bridge"
  /** false: shown for information, needs a restart. */
  hot: boolean
  changed: boolean
  note?: string | null
  /** Of the loop guard: how often it closed the thinking, ended a reply or dropped a call of the engine's own tools since the server's start. */
  did?: { thinking: number; answers: number; calls: number }
}

export interface EngineSettingsResponse {
  settings: EngineSetting[]
  overrides_path?: string
  /** The engine's part is what it said so many seconds ago: it was too busy to answer. Absent while it is of now. */
  as_of_s?: number
}

/** GET /v1/engine/experts: where every routed expert is. `home` and `heat` are base64, layers x experts bytes, row by row. */
/** One cache of the engine or the server (serve/caches.py). */
export interface CacheRow {
  key: string
  place: "vram" | "ram" | "ssd"
  bytes: number
  /** The most it may take; 0: no limit of its own. */
  room: number
  entries?: number
  most?: number
  hits?: number
  asked?: number
  /** Seconds since the entry unused longest was used, and since it began to fill. */
  oldest_s?: number
  filling_s?: number
  note?: string
  reset: boolean
  /** Why it cannot be emptied now. */
  why?: string
}
export interface CachesResponse {
  engine: "up" | "busy" | "asleep" | "unloaded" | "unknown"
  caches: CacheRow[]
  places: Partial<Record<CacheRow["place"], { total: number; used: number }>>
  /** The engine's part is what it said so many seconds ago: it was too busy to answer. Absent while it is of now. */
  as_of_s?: number
}

export interface ExpertsResponse {
  layers: number
  experts: number
  seq: number
  /** 0 card 0, 1 card 1, 2 CPU, 4 not in RAM. */
  home: string
  /** 0 unused in the window, 1..255 log scale of recent routed uses. */
  heat: string
  counts: Record<string, number>
  window_s: number
  /** The engine's part is what it said so many seconds ago: it was too busy to answer. Absent while it is of now. */
  as_of_s?: number
}

/** One lane of the machine in a mean window: ms at work and ms waiting for another; the rest it is idle. */
export interface ProfileLane { id: string; name: string; busy: number; wait: number; /** SSD: reads and MiB of the n-gram table. */ reads?: number; mib?: number; /** SSD: MiB of 2-bit copies read in the background, without a span. */ copies_mib?: number }
/** `path`: one of the steps that follow one another and add up to the window; the others run beside them. */
export interface ProfileStage { id: string; lane: string; ms: number; path?: boolean }
export interface ProfileLayer { mixer: number; router: number; shared: number; experts0: number; wait: number; experts1: number; cpu: number; kind: string }
/** Lane, stage, layer (-1: none), start ms, end ms. */
export type ProfileSpan = [lane: string, stage: string, layer: number, from: number, to: number]
export interface ProfileSample { ms: number; rows: number; tokens: number; spans: ProfileSpan[] }
/** Means of one window (all rows computed together); `tokens` is what it wrote: the model's own and the drafts it kept. */
export interface ProfileResult {
  /** Seconds, the end of the last window. */
  at: number
  model: string; expert_mode?: string | null; adapters?: string[]
  windows: number; rows: number; tokens: number; ms: number
  /** Drafts tried a window. */
  drafted?: number
  lanes: ProfileLane[]; stages: ProfileStage[]; layers: ProfileLayer[]
  /** The stage `wait`, by the lane that came last. */
  wait_for?: Record<string, number>
  /** Windows by their number of rows (1 + drafts). */
  by_rows?: { rows: number; windows: number; ms: number; tokens: number }[]
  sample?: ProfileSample | null
}
/** GET /v1/engine/profile. */
export interface ProfileResponse { available: boolean; why?: string; state?: "off" | "waiting" | "running"; want?: number; done?: number; result?: ProfileResult | null; /** As in EngineSettingsResponse. */ as_of_s?: number }
