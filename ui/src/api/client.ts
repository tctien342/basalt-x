/**
 * The console's typed API client: one same-origin fetch wrapper behind every
 * bridge endpoint (plan Task 2).
 *
 * - Same-origin root-relative URLs (endpoints.ts); `baseUrl` overrides for tests.
 * - `Authorization: Bearer <key>` whenever the session holds an API key
 *   (sessionStorage `basalt.key`, verbatim vanilla key).
 * - `cache: "no-store"` on every request, as every vanilla poll sets it.
 * - `?model=` where the handler reads it (`/metrics` names a model for
 *   multi-model routing; no vanilla tab sends it today, the handler contract does).
 * - Every failure is an `ApiError{status, message}` mapped from the handler's
 *   `{"error": {"message"}}` / `{"error": "text"}` bodies.
 */

import type {
  AliasValidation,
  ChatCompletionRequest,
  ChatStream,
  ContextView,
  Health,
  LoraAliasesResponse,
  LoraAliasRow,
  LoraListResponse,
  LoraOperationResponse,
  LogsResponse,
  Metrics,
  ModelEntry,
  MonitorRequestRecord,
  MonitorResponse,
  Session,
  SessionsResponse,
  SessionTurn,
  FactFields,
  NoteDetail,
  NoteFacts,
  DreamLogResponse,
  EngineSettingsResponse,
  GuardMode,
  GuardResponse,
  CachesResponse,
  ExpertsResponse,
  NotesBatch,
  NotesBatchResult,
  NotesGlobal,
  NotesInboxListing,
  NoteSearch,
  NotesListResponse,
  NotesOverview,
  NotesStamp,
  ProfileResponse,
  Props,
  SettingValue,
  SkillsResponse,
  SlotRow,
  SseEvent,
  Who,
} from "./types"
import { url } from "./endpoints"

export class ApiError extends Error {
  readonly status: number
  /** The parsed response body (the handler's `{"error": …}` envelopes, or a write result). */
  readonly data: unknown

  constructor(status: number, message: string, data: unknown = null) {
    super(message)
    this.name = "ApiError"
    this.status = status
    this.data = data
  }
}

export interface NotesApi {
  list(query?: { limit?: number; offset?: number; category?: string; q?: string; deleted?: boolean; sort?: string; kind?: string; tag?: string }): Promise<NotesListResponse>
  get(id: string): Promise<NoteDetail>
  overview(): Promise<NotesOverview>
  stamp(): Promise<NotesStamp>
  global(): Promise<NotesGlobal>
  batch(id: string): Promise<NotesBatch>
  inbox(query?: { limit?: number; offset?: number }): Promise<NotesInboxListing>
  create(body: Record<string, unknown>): Promise<NotesBatchResult>
  edit(body: Record<string, unknown>): Promise<NotesBatchResult>
  delete(body: Record<string, unknown>): Promise<NotesBatchResult>
  restore(body: Record<string, unknown>): Promise<NotesBatchResult>
  revert(body: Record<string, unknown>): Promise<NotesBatchResult>
  undo(body: { batch?: string }): Promise<NotesBatchResult>
  /** POST /notes/decide: the owner's answer to a global preference. */
  decide(body: { id?: string; follow: boolean }): Promise<NotesBatchResult>
  /** POST /notes/project {category, about?, aliases?}. */
  project(body: Record<string, unknown>): Promise<NotesBatchResult>
  /** The notes for a question in plain words; writes nothing. */
  search(body: { question: string }): Promise<NoteSearch>
  /** The short rows made from the notes (serve/facts.py), those that contradict each other first. */
  facts(query?: { note?: string; q?: string; limit?: number; offset?: number }): Promise<NoteFacts>
  factEdit(body: { id: number } & Partial<FactFields>): Promise<unknown>
  factDelete(id: number): Promise<unknown>
  factRestore(id: number): Promise<unknown>
  /** Have the notes read that were not yet. */
  factsRead(): Promise<unknown>
  inboxRestore(body: Record<string, unknown>): Promise<NotesBatchResult>
  inboxDismiss(body: Record<string, unknown>): Promise<NotesBatchResult>
  dream: {
    log(query?: { limit?: number }): Promise<DreamLogResponse>
    run(body?: Record<string, unknown>): Promise<NotesBatchResult>
    cancel(): Promise<NotesBatchResult>
  }
}

export interface ApiClientOptions {
  /** Prefix for every request; the default "" keeps URLs same-origin relative. */
  baseUrl?: string
  /** Where the console's API key lives; the default reads sessionStorage `basalt.key`. */
  getKey?: () => string
  /** fetch implementation; tests inject one. */
  fetchImpl?: typeof globalThis.fetch
}

export interface Api {
  /** GET /metrics — `model` names one service for multi-model routing (?model=). */
  metrics(query?: { model?: string }): Promise<Metrics>
  /** GET /slots — logical scheduler slot rows. */
  slots(): Promise<SlotRow[]>
  /** GET /api/logs?after=&limit= — server log lines after `after`, plus the newest id. */
  logs(query?: { after?: number; limit?: number }): Promise<LogsResponse>
  /** GET /health. */
  health(): Promise<Health>
  /** GET /v1/models — the served models in both OpenAI list shapes. */
  models(): Promise<{ object?: string; data?: ModelEntry[]; models?: ModelEntry[] }>
  /** GET /props — the server's own description (llama.cpp shape + the basalt block). */
  props(): Promise<Props>
  /** GET /api/monitor — the request monitor's list (newest first). */
  monitor(query?: { limit?: number; kind?: string; model?: string; state?: string; who?: string; find?: string; /** Those that began earlier. */ before?: number }): Promise<MonitorResponse>
  /** GET /api/monitor?id= — one request's detail; null when it left the kept list. */
  monitorDetail(id: string): Promise<MonitorRequestRecord | null>
  /** The same without the request itself, its two texts from these offsets on. An older server sends the whole record. */
  monitorMore(id: string, output: number, reasoning: number, steps?: number): Promise<MonitorRequestRecord | null>
  /** GET /api/monitor/clients — those a request can be named as by hand. */
  clients(): Promise<{ clients: Who[] }>
  /** GET /api/monitor?sessions= — the conversations, the latest first. */
  sessions(query?: { limit?: number; who?: string; model?: string; state?: string; find?: string; /** Those whose last request ended earlier. */ before?: number }): Promise<SessionsResponse>
  /** GET /api/monitor?session= — one conversation with its newest requests, or those between two times. */
  session(id: string, query?: { after?: number; before?: number }): Promise<{ session: Session; turns: SessionTurn[]; more: boolean }>
  /** GET /api/logs/stream — the server log SSE; `after` resumes past a line id. */
  logsStream(query?: { after?: number; instance?: string | number }, signal?: AbortSignal): Promise<ChatStream>

  /** The shared notes; `in` gives those of a namespace. */
  notes: NotesApi & { in(space: string): NotesApi }

  lora: {
    /** GET /v1/lora — adapters + any running operation; of another model (`others` of the aliases) with its id. */
    list(model?: string): Promise<LoraListResponse>
    /** POST /v1/lora/check — 202 with the check operation. */
    check(): Promise<LoraOperationResponse>
    /** POST /v1/lora/add — 202 with the add operation (repo+id required by the
     *  form; the handler reads the optional fields itself). */
    add(body: Partial<Record<"repo" | "id" | "revision" | "subfolder" | "file" | "alias", string>> & { strength?: number; bits?: number }): Promise<LoraOperationResponse>
    /** POST /v1/lora/<id>/(update|load|unload|set|remove). `set` answers {id, strength, about, aliases}, or with other bits an operation, as the rest do. */
    adapter(id: string, verb: "update" | "load" | "unload" | "set" | "remove", body?: Record<string, unknown>): Promise<LoraOperationResponse>
    /** What a new chat of the alias reads before the first message, block by block. */
    prompt(name: string): Promise<{ blocks: { name: string; text: string; tokens: number }[] }>
    /** GET /v1/lora/aliases. */
    aliases(): Promise<LoraAliasesResponse>
    /** POST /v1/lora/aliases/validate — `creating` checks a new name as a create. Here and in the writes below `model` is the one the alias belongs to; without it, the one in use. */
    validate(body: Record<string, unknown> & { creating?: boolean }): Promise<AliasValidation>
    /** POST /v1/lora/aliases — create. */
    createAlias(body: Record<string, unknown>): Promise<{ alias?: LoraAliasRow }>
    /** POST /v1/lora/aliases/<name> — update. */
    updateAlias(name: string, body: Record<string, unknown>): Promise<{ alias?: LoraAliasRow }>
    /** POST /v1/lora/aliases/<name>/delete. */
    deleteAlias(name: string, model?: string): Promise<NotesBatchResult>
    /** POST /v1/lora/aliases/<name>/(activate|deactivate) — whether the model in use serves an alias of `model` too. */
    setActive(name: string, model: string, on: boolean): Promise<unknown>
    /** POST /v1/lora/aliases/test-prompts. */
    testPrompts(body: Record<string, unknown> & { n?: number }): Promise<unknown>
    /** POST /v1/lora/describe — 202 with the queued ids. */
    describe(body: { id?: string }): Promise<unknown>
    /** GET /v1/lora/auto — {job} or {job: null}. */
    auto(): Promise<unknown>
    startAuto(body: { description: string }): Promise<unknown>
    dismissAuto(): Promise<unknown>
  }

  skills: {
    list(): Promise<SkillsResponse>
    get(id: string): Promise<unknown>
    add(body: Record<string, unknown>): Promise<unknown>
    search(query: { q: string; limit?: number }): Promise<unknown>
    update(id: string, body: Record<string, unknown>): Promise<unknown>
    remove(id: string): Promise<unknown>
    /** A new skill of one's own, with all its files. */
    make(body: Record<string, unknown>): Promise<unknown>
    /** All of it, with the `rev` it was made from; 409 with {skill} when that is not the newest. */
    save(id: string, body: Record<string, unknown>): Promise<unknown>
    copy(id: string): Promise<unknown>
    /** One command with the files as they are sent; nothing is saved, and an abort ends the run too. */
    try(body: Record<string, unknown>, signal?: AbortSignal): Promise<unknown>
    tokens(body: Record<string, unknown>, signal?: AbortSignal): Promise<unknown>
  }

  control: {
    /** POST /v1/load — every control names its model. */
    load(model: string): Promise<unknown>
    unload(model: string): Promise<unknown>
    sleep(model?: string): Promise<unknown>
    wake(model?: string): Promise<unknown>
    pricing(body: Record<string, unknown>): Promise<unknown>
    totalsReset(): Promise<unknown>
    cacheClear(): Promise<unknown>
    /** GET /v1/caches: what each cache holds; 404 from an older server. */
    caches(): Promise<CachesResponse>
    /** POST {key}: empties one; 409 says why it cannot be now. */
    cacheReset(key: string): Promise<{ key: string; freed: number }>
    trace(body?: Record<string, unknown>): Promise<unknown>
    vram(body: Record<string, unknown>): Promise<unknown>
    answerNow(body?: Record<string, unknown>): Promise<unknown>
    monitorClear(): Promise<unknown>
    /** Which client asks from there (`from.key` of a request); null takes it back. A name of one's own begins with "name:". */
    nameClient(key: string, client: string | null): Promise<unknown>
    /** GET /v1/engine/settings; a server without it answers 404. */
    settings(): Promise<EngineSettingsResponse>
    /** GET /v1/engine/guard: the device guard; 404 from an older server. */
    guard(): Promise<GuardResponse>
    setGuard(set: Record<string, { mode: GuardMode; hold?: number; forget?: boolean }>): Promise<GuardResponse>
    /** POST /v1/engine/settings {set}: all checked first; `null` is the default. 400 answers {errors: {key: reason}}. */
    setSettings(set: Record<string, SettingValue | null>): Promise<EngineSettingsResponse>
    /** GET /v1/engine/experts; 404 from an older server or a model without experts. */
    experts(): Promise<ExpertsResponse>
    /** GET /v1/engine/profile: where the time of a window goes; 404 from an older server. */
    profile(): Promise<ProfileResponse>
    /** Measures the next so many windows and ends by itself; 0 stops it. 409 when it cannot now. */
    /** `windows`: the most to measure; 0 ends a measurement, which gives what it has. */
    setProfile(windows: number): Promise<ProfileResponse>
    /** GET /v1/engine/secrets: only whether each secret is set, never its value; 404 from an older server. */
    secrets(): Promise<unknown>
    /** POST {name: value}; `null` removes it. */
    setSecret(set: Record<string, string | null>): Promise<unknown>
    /** Tries one at its service. */
    checkSecrets(name: string): Promise<unknown>
  }

  packs: {
    /** GET /v1/ple/packs; 404 from an engine that takes none. */
    list(): Promise<unknown>
    shared(alias: string): Promise<unknown>
    add(body: { link: string; name?: string }): Promise<unknown>
    remove(id: string): Promise<unknown>
    version(id: string, version: string | number): Promise<unknown>
    edit(id: string, body: Record<string, unknown>): Promise<unknown>
    /** All packs of an alias; answers when the engine has the new set. */
    setAlias(alias: string, packs: { id: string; on: boolean; strength?: number }[]): Promise<unknown>
  }

  /** The closeness test of an alias's speed settings; 404 from an older server. */
  aliasCheck: {
    state(): Promise<unknown>
    /** `quick`: both paths together only, against the original kept from an earlier test. */
    start(alias: string, settings: Record<string, unknown>, quick?: boolean): Promise<unknown>
    cancel(): Promise<unknown>
  }
  /** The model in use and the others; 404 from an older server. */
  modelChoice: {
    state(): Promise<unknown>
    /** Changes the model; the one in use takes a waiting change back. `fetch`: its file is fetched first when it is not on the disk. */
    set(model: string, fetch?: boolean): Promise<unknown>
    /** Ends the fetch and deletes what there is of the file. */
    discard(): Promise<unknown>
  }
  /** Past runs of the benchmark; 404 from an older server. */
  benchmarks: {
    list(): Promise<unknown>
    save(run: Record<string, unknown>): Promise<unknown>
    remove(id: number): Promise<unknown>
  }
  /** Comparisons, run and kept by the server; the shapes are in features/compare/wire.ts. */
  comparisons: {
    list(query?: { limit?: number; before?: string; q?: string }): Promise<unknown>
    start(asked: object): Promise<unknown>
    /** One with all its answers. 404 when it is not there. */
    one(id: string): Promise<unknown>
    /** What happens to one, live: a snapshot first, then what is new. 404 when it is not there. */
    events(id: string, signal: AbortSignal): Promise<ChatStream>
    /** 409 when it cannot be done now. */
    act(id: string, verb: "pause" | "resume" | "stop"): Promise<unknown>
    /** What runs and what waits; with `verb` all of it. */
    queue(verb?: "pause" | "resume" | "skip"): Promise<unknown>
    move(id: string, to: "first" | "up" | "down" | "last"): Promise<unknown>
    /** One of the files that go with its prompt. */
    file(id: string, k: number): Promise<Blob>
    set(id: string, body: { title?: string }): Promise<unknown>
    /** One alias more, asked as the others were. 404 from a server that cannot do it yet, too. */
    extend(id: string, alias: { model: string; effort?: string }): Promise<unknown>
    /** What all of them do while another request runs; with `change` it is changed, and what is left out stays. */
    setting(change?: object): Promise<unknown>
    remove(id: string): Promise<unknown>
    answer(id: string, n: number, verb: "stop" | "again" | "mend", body?: { said: string }): Promise<unknown>
  }
  /** Backgrounds for the shared picture; the shapes are in features/picture/own.ts. */
  grounds: {
    list(): Promise<unknown>
    get(id: string): Promise<unknown>
    version(id: string, n: number): Promise<unknown>
    write(asked: { prompt: string; alias: string | null; name?: string; tries?: number }): Promise<unknown>
    /** Who writes those that name nobody, and how often a fault is mended; `alias` is the same value as in `helper`. */
    setting(body: { alias?: string | null; tries?: number }): Promise<unknown>
    /** 409 when it cannot be done now. */
    act(id: string, verb: "change" | "mend" | "save" | "back" | "seen" | "stop" | "delete", body?: object): Promise<unknown>
  }
  helper: {
    /** GET /v1/helper; 404 from an older server. */
    state(): Promise<unknown>
    /** {helper?, jobs?}: what is left out stays. */
    save(body: Record<string, unknown>): Promise<unknown>
    /** What an endpoint offers, and one small task for it; it need not be saved. */
    look(body: Record<string, unknown>): Promise<unknown>
    try(body: Record<string, unknown>): Promise<unknown>
  }

  webSearch: {
    /** GET /v1/web; 404 from an older server. */
    state(): Promise<unknown>
    /** Tests every source behind the address, then keeps it; a token left out is the one kept for this address, `url: null` removes both. */
    save(body: { url: string | null; token?: string }): Promise<unknown>
    test(): Promise<unknown>
  }

  tools: {
    /** GET /v1/tools; 404 from an older server. */
    list(): Promise<unknown>
    /** PUT: a built-in tool's two switches, or the whole of an own one with the `rev` it was made from (none: a new one). 409 with {tool} when that is not the newest. */
    save(name: string, body: Record<string, unknown>): Promise<unknown>
    remove(name: string): Promise<unknown>
    history(name: string): Promise<unknown>
    /** A version again, also of a deleted tool. */
    restore(name: string, rev: number): Promise<unknown>
    /** What a tool keeps between its runs ("shared": all of them together); a long value only when it is asked for by its key. */
    state(name: string, key?: string): Promise<unknown>
    /** Answers like `state`. */
    setState(name: string, body: { set?: Record<string, unknown>; remove?: string[]; clear?: true }): Promise<unknown>
    /** The owner's environment variables, a hidden one without its value; `name`: that one with it. */
    env(name?: string): Promise<unknown>
    /** Both answer like `env()`. What is not said of a known one stays. */
    setEnv(body: { name: string; value?: string; hidden?: boolean; about?: string }): Promise<unknown>
    dropEnv(name: string): Promise<unknown>
    /** Where files for a user go that an answer cannot hold. */
    storage(): Promise<unknown>
    /** Tried before it is kept; {endpoint: null} forgets it. */
    setStorage(body: Record<string, unknown>): Promise<unknown>
    testStorage(): Promise<unknown>
    /** The bytes of a file in the storage, by the link a reply has, or in the sandbox folder of a chat (`linkTo`, features/chat/folder.ts); of no other address. */
    storedFile(link: string, signal?: AbortSignal): Promise<Response>
    /** A page of a stored PDF as a picture (a data: address), from 1. */
    storedPage(link: string, page: number, signal?: AbortSignal): Promise<{ pages: number; image: string }>
    /** The text of a stored Word, Excel or PowerPoint file. */
    storedText(link: string, signal?: AbortSignal): Promise<{ text: string; cut: boolean }>
    /** Runs code that need not be saved; an abort ends the run too. */
    try(body: Record<string, unknown>, signal?: AbortSignal): Promise<unknown>
    runs(query?: { name?: string; limit?: number }): Promise<unknown>
  }

  /** The sandbox folder of a chat (serve/api/folder.py); the shapes are in features/chat/folder.ts. Its files are read by `tools.storedFile` and its like. */
  folder: {
    state(chat: string, model: string): Promise<unknown>
    list(chat: string, path: string): Promise<unknown>
    /** Nothing is written over: a name that is taken gets a number. */
    upload(chat: string, path: string, file: File): Promise<{ path: string; name: string; size: number }>
  }

  /** The Chat templates view of Prompting; the shapes are in features/templates/domain.ts. */
  chatTemplates: {
    /** GET /v1/chat-templates; 404 from an older server. */
    list(): Promise<unknown>
    get(id: string): Promise<unknown>
    version(id: string, rev: number): Promise<unknown>
    /** PUT with the `rev` it was made from, null for a new one; 409 with {template} when that is not the newest, with {checks} when an alias uses it and a check stops it. */
    save(id: string, body: Record<string, unknown>): Promise<unknown>
    /** 409 with {used_by} while an alias uses it. */
    remove(id: string): Promise<unknown>
    check(source: string, signal?: AbortSignal): Promise<unknown>
    render(body: Record<string, unknown>, signal?: AbortSignal): Promise<unknown>
    words(): Promise<unknown>
    samples(): Promise<unknown>
    docs(): Promise<unknown>
  }
  thinking: {
    /** GET /v1/thinking/templates; 404 from an older server. */
    list(): Promise<unknown>
    /** PUT the whole template without its name. 400 answers {error: {message, field}}. */
    save(name: string, body: object): Promise<unknown>
    /** 409 with `used_by` while an alias uses it. */
    remove(name: string): Promise<unknown>
    /** Which of `templates`, or of those of `alias`, the engine would pick for `message`; no reply is made. */
    pick(body: { message: string; templates?: string[]; alias?: string }, signal?: AbortSignal): Promise<unknown>
  }

  knowledge: {
    /** GET /v1/knowledge; 404 from a server without it. */
    overview(): Promise<unknown>
    source(id: string): Promise<unknown>
    page(id: string, sha: string): Promise<unknown>
    /** Libraries of a name, or the links of one library's own documentation; nothing is kept. */
    find(of: { name: string } | { library: string }): Promise<unknown>
    /** What a link holds; nothing is kept. */
    look(link: string, dataset?: Record<string, unknown>): Promise<unknown>
    create(body: Record<string, unknown>): Promise<unknown>
    /** edit, check, stop, delete, remove, write, fact. */
    act(id: string, verb: string, body?: Record<string, unknown>): Promise<unknown>
    /** 100 facts of one state, from the `start`th. */
    facts(id: string, state: string, start: number): Promise<unknown>
    upload(id: string, file: File): Promise<unknown>
    /** The passages for a question, best first; without `sources` from all of them. */
    search(body: { query: string; sources?: string[]; limit?: number }, signal?: AbortSignal): Promise<unknown>
    /** One passage, with `around` others of its page on each side. */
    passage(id: string, around: number): Promise<unknown>
  }

  scripts: {
    /** The draft of a source, a job or a dataset ({for, source | job | repo, config, split}). */
    read(place: Record<string, string | undefined>): Promise<unknown>
    /** 409 with {draft} when somebody else wrote since `version`. */
    write(body: Record<string, unknown>): Promise<unknown>
    /** The draft over some rows; nothing is prepared or kept but the try. */
    try(body: Record<string, unknown>): Promise<unknown>
    /** A block of the script in use runs again. */
    again(body: Record<string, unknown>): Promise<unknown>
    /** The ready-made blocks and the flows kept under a name, for {for: "pack" | "lora", at?}; the next two answer with the same. */
    ready(place: { for: string; at?: string }): Promise<unknown>
    saveFlow(body: Record<string, unknown>): Promise<unknown>
    dropFlow(body: Record<string, unknown>): Promise<unknown>
  }

  train: {
    /** GET /v1/train; 404 from a server without training. */
    overview(): Promise<unknown>
    job(id: string): Promise<unknown>
    defaults(): Promise<unknown>
    create(body: Record<string, unknown>): Promise<unknown>
    /** edit, start, pause, resume, stop, queue, unqueue, duplicate, delete, data, testset. */
    act(id: string, verb: string, body?: Record<string, unknown>): Promise<unknown>
    report(id: string, v: number): Promise<unknown>
    version(id: string, v: number, verb: "publish" | "rollback" | "delete" | "withdraw" | "compare", body?: object): Promise<unknown>
    queue(body: Record<string, unknown>): Promise<unknown>
    inspect(body: Record<string, unknown>): Promise<unknown>
    /** The file as the raw body. */
    upload(id: string, file: File): Promise<unknown>
  }

  /** GET /v1/context/<id>: 404 when nothing of it is folded. */
  context(id: string): Promise<ContextView>

  chat: {
    /** POST /v1/chat/completions (non-streamed). */
    completions(body: ChatCompletionRequest, signal?: AbortSignal): Promise<unknown>
    /** POST /v1/chat/completions with `stream: true` — the SSE reader handle. `name`: the client's own name for the request. */
    stream(body: ChatCompletionRequest, signal?: AbortSignal, name?: string): Promise<ChatStream>
  }
}

/* ---------- plumbing ---------- */

function sessionKey(): string {
  try {
    return sessionStorage.getItem("basalt.key") ?? ""
  } catch {
    return "" // private mode / no storage
  }
}

function errorMessage(data: unknown, status: number): string {
  const error = (data as { error?: unknown } | null)?.error
  if (typeof error === "string" && error) return error
  const message = error && typeof error === "object" ? (error as { message?: unknown }).message : undefined
  return (typeof message === "string" && message) || `HTTP ${status}`
}

/** Parse one SSE block into an event; comment-only and empty blocks yield null. */
function parseSseBlock(block: string): SseEvent | null {
  let event: string | undefined
  const data: string[] = []
  for (const line of block.split("\n")) {
    if (!line || line.startsWith(":")) continue
    const colon = line.indexOf(":")
    const field = colon < 0 ? line : line.slice(0, colon)
    let value = colon < 0 ? "" : line.slice(colon + 1)
    if (value.startsWith(" ")) value = value.slice(1)
    if (field === "event") event = value
    else if (field === "data") data.push(value)
  }
  if (data.length === 0 && event === undefined) return null
  return { ...(event === undefined ? {} : { event }), data: data.join("\n") }
}

/** Wrap a fetch Response body as the chat stream handle: events in arrival order, `[DONE]` ends it. */
function sseStream(response: Response): ChatStream {
  const body = response.body
  if (!body) {
    return { response, read: async function* () {}, close: () => {} }
  }
  const reader = body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  let done = false

  async function* read(): AsyncGenerator<SseEvent, void, void> {
    try {
      while (!done) {
        const { value, done: streamDone } = await reader.read()
        if (streamDone) {
          done = true
          break
        }
        buffer += decoder.decode(value, { stream: true }).replaceAll("\r\n", "\n")
        let gap = buffer.indexOf("\n\n")
        while (gap >= 0) {
          const block = buffer.slice(0, gap)
          buffer = buffer.slice(gap + 2)
          const parsed = parseSseBlock(block)
          if (parsed) {
            if (parsed.data === "[DONE]") {
              done = true
              return
            }
            yield parsed
          }
          gap = buffer.indexOf("\n\n")
        }
      }
      const tail = parseSseBlock(buffer) // a final block without its blank line
      if (tail && tail.data !== "[DONE]") yield tail
    } finally {
      done = true
    }
  }

  return {
    response,
    read,
    close: () => {
      done = true
      void reader.cancel().catch(() => {})
    },
  }
}

export function createApi(options: ApiClientOptions = {}): Api {
  const base = options.baseUrl ?? ""
  const getKey = options.getKey ?? sessionKey
  const doFetch = options.fetchImpl ?? ((input: string, init: RequestInit) => globalThis.fetch(input, init))

  interface Init { method?: "GET" | "POST" | "PUT" | "DELETE"; body?: unknown; file?: Blob; signal?: AbortSignal; accept?: string }
  function send(path: string, init: Init): Promise<Response> {
    const headers: Record<string, string> = {}
    const key = getKey()
    if (key) headers.Authorization = `Bearer ${key}`
    if (init.accept) headers.Accept = init.accept
    if (init.body !== undefined) headers["Content-Type"] = "application/json"
    if (init.file) headers["Content-Type"] = "application/octet-stream"
    return doFetch(base + path, {
      method: init.method ?? "GET",
      cache: "no-store",
      headers,
      body: init.file ?? (init.body === undefined ? undefined : JSON.stringify(init.body)),
      signal: init.signal,
    })
  }

  async function request<T>(path: string, init: Init = {}): Promise<T> {
    const response = await send(path, init)
    let data: unknown = null
    try {
      data = await response.json()
    } catch {
      /* no JSON body */
    }
    if (!response.ok) throw new ApiError(response.status, errorMessage(data, response.status), data)
    return data as T
  }

  /** The request for a stored file: it lies in the storage, or in the folder of a chat. */
  const stored = (as: "file" | "page" | "text", link: string, more: object, signal?: AbortSignal): [string, Init] => {
    const [, chat, path] = /^folder:([^:]+):(.*)$/s.exec(link) ?? []
    return [chat ? url.folder.of(chat, as) : url.tools.stored(as), { method: "POST", body: { ...(chat ? { path } : { link }), ...more }, signal }]
  }

  async function events(path: string, signal?: AbortSignal): Promise<ChatStream> {
    const response = await send(path, { signal, accept: "text/event-stream" })
    if (!response.ok) {
      let data: unknown = null
      try {
        data = await response.json()
      } catch {
        /* no JSON body */
      }
      throw new ApiError(response.status, errorMessage(data, response.status), data)
    }
    return sseStream(response)
  }

  const get = <T>(path: string) => request<T>(path)
  /** POST with the vanilla convention: no body given still sends `{}` (control routes read a body). */
  const post = <T>(path: string, body?: unknown) => request<T>(path, { method: "POST", body: body ?? {} })

  const notesIn = (space: string): NotesApi => {
    const read = <T>(path: string) => get<T>(space ? `${path}${path.includes("?") ? "&" : "?"}space=${encodeURIComponent(space)}` : path)
    const write = <T>(path: string, body?: object) => post<T>(path, space ? { ...body, space } : body)
    return {
      list: (query) => read<NotesListResponse>(url.notes.list(query)),
      get: (id) => read<NoteDetail>(url.notes.note(id)),
      overview: () => read<NotesOverview>(url.notes.overview()),
      stamp: () => read<NotesStamp>(url.notes.stamp()),
      global: () => read<NotesGlobal>(url.notes.global()),
      batch: (id) => read<NotesBatch>(url.notes.batch(id)),
      inbox: (query) => read<NotesInboxListing>(url.notes.inbox(query)),
      create: (body) => write<NotesBatchResult>(url.notes.create(), body),
      edit: (body) => write<NotesBatchResult>(url.notes.edit(), body),
      delete: (body) => write<NotesBatchResult>(url.notes.delete(), body),
      restore: (body) => write<NotesBatchResult>(url.notes.restore(), body),
      revert: (body) => write<NotesBatchResult>(url.notes.revert(), body),
      undo: (body) => write<NotesBatchResult>(url.notes.undo(), body),
      decide: (body) => write<NotesBatchResult>(url.notes.decide(), body),
      project: (body) => write<NotesBatchResult>(url.notes.project(), body),
      search: (body) => write<NoteSearch>(url.notes.search(), body),
      facts: (query) => read<NoteFacts>(url.notes.facts(query)),
      factEdit: (body) => write(url.notes.fact("edit"), body),
      factDelete: (id) => write(url.notes.fact("delete"), { id }),
      factRestore: (id) => write(url.notes.fact("restore"), { id }),
      factsRead: () => write(url.notes.fact("read"), {}),
      inboxRestore: (body) => write<NotesBatchResult>(url.notes.inboxRestore(), body),
      inboxDismiss: (body) => write<NotesBatchResult>(url.notes.inboxDismiss(), body),
      dream: {
        log: (query) => read<DreamLogResponse>(url.notes.dreamLog(query)),
        run: (body) => write<NotesBatchResult>(url.notes.dreamRun(), body),
        cancel: () => write<NotesBatchResult>(url.notes.dreamCancel()),
      },
    }
  }

  return {
    metrics: (query) => get<Metrics>(url.metrics(query)),
    slots: () => get<SlotRow[]>(url.slots()),
    logs: (query) => get<LogsResponse>(url.logs(query)),
    health: () => get<Health>(url.health()),
    models: () => get(url.models()),
    props: () => get<Props>(url.props()),
    monitor: (query) => get<MonitorResponse>(url.monitor(query)),
    monitorDetail: (id) => get<MonitorRequestRecord | null>(url.monitor({ id })),
    monitorMore: (id, output, reasoning, steps) => get<MonitorRequestRecord | null>(url.monitor({ id, output, reasoning, steps })),
    clients: () => get<{ clients: Who[] }>(url.clients()),
    sessions: (query) => get<SessionsResponse>(url.sessions(query)),
    session: (id, query) => get<{ session: Session; turns: SessionTurn[]; more: boolean }>(url.session(id, query)),
    logsStream: (query, signal) => events(url.logsStream(query), signal),

    notes: { ...notesIn(""), in: notesIn },

    context: (id) => get<ContextView>(url.context(id)),

    lora: {
      list: (model) => get<LoraListResponse>(url.lora.list(model)),
      check: () => post<LoraOperationResponse>(url.lora.check()),
      add: (body) => post<LoraOperationResponse>(url.lora.add(), body),
      adapter: (id, verb, body) => post<LoraOperationResponse>(url.lora.adapter(id, verb), body),
      prompt: (name) => get<{ blocks: { name: string; text: string; tokens: number }[] }>(url.lora.prompt(name)),
      aliases: () => get<LoraAliasesResponse>(url.lora.aliases()),
      validate: (body) => post<AliasValidation>(url.lora.aliasValidate(), body),
      createAlias: (body) => post<{ alias?: LoraAliasRow }>(url.lora.alias(), body),
      updateAlias: (name, body) => post<{ alias?: LoraAliasRow }>(url.lora.alias(name), body),
      deleteAlias: (name, model) => post<NotesBatchResult>(url.lora.aliasDelete(name), model === undefined ? undefined : { model }),
      setActive: (name, model, on) => post(url.lora.aliasActive(name, on), { model }),
      testPrompts: (body) => post(url.lora.aliasTestPrompts(), body),
      describe: (body) => post(url.lora.describe(), body),
      auto: () => get(url.lora.auto()),
      startAuto: (body) => post(url.lora.auto(), body),
      dismissAuto: () => post(url.lora.autoDismiss()),
    },

    skills: {
      list: () => get<SkillsResponse>(url.skills.list()),
      get: (id) => get(url.skills.skill(id)),
      add: (body) => post(url.skills.list(), body),
      search: (query) => get(url.skills.search(query)),
      update: (id, body) => post(url.skills.update(id), body),
      remove: (id) => post(url.skills.remove(id)),
      make: (body) => post(url.skills.make(), body),
      save: (id, body) => post(url.skills.save(id), body),
      copy: (id) => post(url.skills.copy(id)),
      try: (body, signal) => request(url.skills.try(), { method: "POST", body, signal }),
      tokens: (body, signal) => request(url.skills.tokens(), { method: "POST", body, signal }),
    },

    control: {
      load: (model) => post(url.control.load(), { model }),
      unload: (model) => post(url.control.unload(), { model }),
      sleep: (model) => post(url.control.sleep(), model === undefined ? {} : { model }),
      wake: (model) => post(url.control.wake(), model === undefined ? {} : { model }),
      pricing: (body) => post(url.control.pricing(), body),
      totalsReset: () => post(url.control.totalsReset()),
      cacheClear: () => post(url.control.cacheClear()),
      caches: () => get<CachesResponse>(url.control.caches()),
      cacheReset: (key) => post<{ key: string; freed: number }>(url.control.cacheReset(), { key }),
      trace: (body) => post(url.control.trace(), body),
      vram: (body) => post(url.control.vram(), body),
      answerNow: (body) => post(url.control.answerNow(), body),
      monitorClear: () => post(url.control.monitorClear()),
      nameClient: (key, client) => post(url.control.nameClient(), { key, client }),
      settings: () => get<EngineSettingsResponse>(url.control.settings()),
      guard: () => get<GuardResponse>(url.control.guard()),
      setGuard: (set) => post<GuardResponse>(url.control.guard(), { set }),
      setSettings: (set) => post<EngineSettingsResponse>(url.control.settings(), { set }),
      experts: () => get<ExpertsResponse>(url.control.experts()),
      profile: () => get<ProfileResponse>(url.control.profile()),
      setProfile: (windows) => post<ProfileResponse>(url.control.profile(), { windows }),
      secrets: () => get(url.control.secrets()),
      setSecret: (set) => post(url.control.secrets(), set),
      checkSecrets: (name) => post(url.control.secretsCheck(), { name }),
    },

    packs: {
      list: () => get(url.packs.list()),
      shared: (alias) => get(url.packs.shared(alias)),
      add: (body) => post(url.packs.add(), body),
      remove: (id) => post(url.packs.remove(), { id }),
      version: (id, version) => post(url.packs.version(), { id, version }),
      edit: (id, body) => post(url.packs.edit(), { id, ...body }),
      setAlias: (alias, packs) => post(url.packs.setAlias(), { alias, packs }),
    },

    helper: {
      state: () => get(url.helper()),
      save: (body) => post(url.helper(), body),
      look: (body) => post(url.helper("look"), body),
      try: (body) => post(url.helper("try"), body),
    },

    aliasCheck: {
      state: () => get(url.aliasCheck()),
      start: (alias, settings, quick = false) => post(url.aliasCheck(), { alias, settings, ...(quick ? { quick } : {}) }),
      cancel: () => post(url.aliasCheck("cancel"), {}),
    },

    modelChoice: {
      state: () => get(url.modelChoice()),
      set: (model, fetch) => post(url.modelChoice(), { model, ...(fetch ? { fetch } : {}) }),
      discard: () => post(url.modelChoice(), { discard: true }),
    },

    benchmarks: {
      list: () => get(url.benchmarks()),
      save: (run) => post(url.benchmarks(), run),
      remove: (id) => post(url.benchmarks(id), {}),
    },
    comparisons: {
      list: (query) => get(url.comparisons.list(query)),
      start: (asked) => post(url.comparisons.list(), asked),
      one: (id) => get(url.comparisons.one(id)),
      events: (id, signal) => events(url.comparisons.one(id, "events"), signal),
      act: (id, verb) => post(url.comparisons.one(id, verb), {}),
      queue: (verb) => (verb ? post(url.comparisons.queue(verb), {}) : get(url.comparisons.queue())),
      move: (id, to) => post(url.comparisons.one(id, "move"), { to }),
      file: async (id, k) => {
        const response = await send(url.comparisons.file(id, k), {})
        if (!response.ok) throw new ApiError(response.status, "The file did not come.")
        return response.blob()
      },
      set: (id, body) => post(url.comparisons.one(id, "set"), body),
      extend: (id, alias) => post(url.comparisons.one(id, "aliases"), alias),
      setting: (change) => (change ? post(url.comparisons.setting(), change) : get(url.comparisons.setting())),
      remove: (id) => post(url.comparisons.one(id, "delete"), {}),
      answer: (id, n, verb, body) => post(url.comparisons.answer(id, n, verb), body ?? {}),
    },
    grounds: {
      list: () => get(url.grounds.list()),
      get: (id) => get(url.grounds.one(id)),
      version: (id, n) => get(url.grounds.version(id, n)),
      write: (asked) => post(url.grounds.list(), asked),
      setting: (body) => post(url.grounds.setting(), body),
      act: (id, verb, body = {}) => post(url.grounds.one(id, verb), body),
    },

    webSearch: {
      state: () => get(url.web()),
      save: (body) => post(url.web(), body),
      test: () => post(url.web("test")),
    },

    tools: {
      list: () => get(url.tools.list()),
      save: (name, body) => request(url.tools.one(name), { method: "PUT", body }),
      // with a body, as the server takes a change only as JSON
      remove: (name) => request(url.tools.one(name), { method: "DELETE", body: {} }),
      history: (name) => get(url.tools.history(name)),
      restore: (name, rev) => post(url.tools.restore(name), { rev }),
      state: (name, key) => get(url.tools.state(name, key)),
      setState: (name, body) => request(url.tools.state(name), { method: "PUT", body }),
      env: (name) => get(url.tools.env(name)),
      setEnv: (body) => request(url.tools.env(), { method: "PUT", body }),
      storage: () => get(url.tools.storage()),
      setStorage: (body) => post(url.tools.storage(), body),
      storedFile: async (link, signal) => {
        const response = await send(...stored("file", link, {}, signal))
        if (!response.ok) throw new ApiError(response.status, errorMessage(await response.json().catch(() => null), response.status))
        return response
      },
      storedPage: (link, page, signal) => request(...stored("page", link, { page }, signal)),
      storedText: (link, signal) => request(...stored("text", link, {}, signal)),
      testStorage: () => post(url.tools.testStorage(), {}),
      dropEnv: (name) => request(url.tools.env(), { method: "DELETE", body: { name } }),
      try: (body, signal) => request(url.tools.try(), { method: "POST", body, signal }),
      runs: (query) => get(url.tools.runs(query)),
    },

    folder: {
      state: (chat, model) => get(url.folder.state(chat, model)),
      list: (chat, path) => get(url.folder.list(chat, path)),
      upload: (chat, path, file) => request(url.folder.upload(chat, path, file.name), { method: "POST", file }),
    },

    thinking: {
      list: () => get(url.thinking()),
      save: (name, body) => request(url.thinking(name), { method: "PUT", body }),
      remove: (name) => request(url.thinking(name), { method: "DELETE", body: {} }),
      pick: (body, signal) => request(url.thinkingPick(), { method: "POST", body, signal }),
    },

    chatTemplates: {
      list: () => get(url.chatTemplates.all()),
      get: (id) => get(url.chatTemplates.one(id)),
      version: (id, rev) => get(url.chatTemplates.version(id, rev)),
      save: (id, body) => request(url.chatTemplates.one(id), { method: "PUT", body }),
      remove: (id) => request(url.chatTemplates.one(id), { method: "DELETE", body: {} }),
      check: (source, signal) => request(url.chatTemplates.check(), { method: "POST", body: { source }, signal }),
      render: (body, signal) => request(url.chatTemplates.render(), { method: "POST", body, signal }),
      words: () => get(url.chatTemplates.words()),
      samples: () => get(url.chatTemplates.samples()),
      docs: () => get(url.chatTemplates.docs()),
    },

    knowledge: {
      overview: () => get(url.knowledge.overview()),
      source: (id) => get(url.knowledge.source(id)),
      page: (id, sha) => get(url.knowledge.page(id, sha)),
      find: (of) => post(url.knowledge.find(), of),
      look: (link, dataset) => post(url.knowledge.look(), { link, ...(dataset ? { dataset } : {}) }),
      create: (body) => post(url.knowledge.sources(), body),
      act: (id, verb, body) => post(url.knowledge.act(id, verb), body),
      facts: (id, state, start) => get(url.knowledge.facts(id, state, start)),
      upload: (id, file) => request(url.knowledge.upload(id, file.name), { method: "POST", file }),
      search: (body, signal) => request(url.knowledge.search(), { method: "POST", body, signal }),
      passage: (id, around) => get(url.knowledge.passage(id, around)),
    },

    scripts: {
      read: (place) => get(url.scripts.draft(place)),
      write: (body) => post(url.scripts.draft(), body),
      try: (body) => post(url.scripts.try(), body),
      again: (body) => post(url.scripts.again(), body),
      ready: (place) => get(url.scripts.ready(place)),
      saveFlow: (body) => post(url.scripts.flows(), body),
      dropFlow: (body) => post(url.scripts.dropFlow(), body),
    },

    train: {
      overview: () => get(url.train.overview()),
      job: (id) => get(url.train.job(id)),
      defaults: () => get(url.train.defaults()),
      create: (body) => post(url.train.jobs(), body),
      act: (id, verb, body) => post(url.train.act(id, verb), body),
      report: (id, v) => get(url.train.report(id, v)),
      version: (id, v, verb, body) => post(url.train.version(id, v, verb), body),
      queue: (body) => post(url.train.queue(), body),
      inspect: (body) => post(url.train.inspect(), body),
      upload: (id, file) => request(url.train.upload(id, file.name), { method: "POST", file }),
    },

    chat: {
      completions: (body, signal) =>
        request<unknown>(url.chat.completions(), { method: "POST", body: { ...body, stream: false }, signal }),
      stream: async (body, signal, name) => {
        const headers: Record<string, string> = { "Content-Type": "application/json", Accept: "text/event-stream", ...(name ? { "x-client-request-id": name } : {}) }
        const key = getKey()
        if (key) headers.Authorization = `Bearer ${key}`
        const response = await doFetch(base + url.chat.completions(), {
          method: "POST",
          cache: "no-store",
          headers,
          body: JSON.stringify({ ...body, stream: true }),
          signal,
        })
        if (!response.ok) {
          let data: unknown = null
          try {
            data = await response.json()
          } catch {
            /* no JSON body */
          }
          throw new ApiError(response.status, errorMessage(data, response.status), data)
        }
        return sseStream(response)
      },
    },
  }
}

/** The console's client: same-origin, keyed by the session's `basalt.key`. */
export const api: Api = createApi()
