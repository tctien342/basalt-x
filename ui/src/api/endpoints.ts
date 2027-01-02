/**
 * URL builders for every bridge route the console reads (serve/handler*.py,
 * serve/notes_api.py, serve/api/lora.py, serve/api/skills.py). Pure functions —
 * the client tests pin the exact URL shape of each family, so a route change
 * lands here and nowhere else.
 *
 * The vanilla console fetches relative paths ("metrics", "api/logs?...") which
 * resolve against the page root; the SPA keeps the same targets as root-absolute
 * paths (the handler serves pages and API from one root).
 */

export type QueryValue = string | number | boolean | undefined | null

/** Append `?a=b&c=d`, skipping undefined/null/"" and encoding like the vanilla URLSearchParams use. */
export function withQuery(path: string, query: Record<string, QueryValue> = {}): string {
  const qs = new URLSearchParams()
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null || value === "") continue
    qs.set(key, String(value))
  }
  const suffix = qs.toString()
  return suffix ? `${path}?${suffix}` : path
}

export const url = {
  metrics: (query: { model?: string } = {}) => withQuery("/metrics", { model: query.model }),
  slots: () => "/slots",
  logs: (query: { after?: number; limit?: number } = {}) => withQuery("/api/logs", { after: query.after, limit: query.limit }),
  health: () => "/health",
  models: () => "/v1/models",
  props: () => "/props",
  monitor: (query: { id?: string | number; output?: number; reasoning?: number; steps?: number; limit?: number; kind?: string; model?: string; state?: string; who?: string; find?: string; before?: number } = {}) => withQuery("/api/monitor", query),
  sessions: (query: { limit?: number; who?: string; model?: string; state?: string; find?: string; before?: number } = {}) => withQuery("/api/monitor", { sessions: 1, ...query }),
  session: (session: string, query: { after?: number; before?: number } = {}) => withQuery("/api/monitor", { session, ...query }),
  monitorClear: () => "/api/monitor/clear",
  clients: () => "/api/monitor/clients",
  stateStream: () => "/api/state/stream",
  logsStream: (query: { after?: number; instance?: string | number } = {}) =>
    withQuery("/api/logs/stream", query),

  notes: {
    list: (query: { limit?: number; offset?: number; category?: string; q?: string; deleted?: boolean; sort?: string; kind?: string; tag?: string } = {}) =>
      withQuery("/notes/list", {
        limit: query.limit,
        offset: query.offset,
        category: query.category,
        q: query.q,
        deleted: query.deleted === undefined ? undefined : query.deleted ? "1" : undefined,
        sort: query.sort,
        kind: query.kind,
        tag: query.tag,
      }),
    note: (id: string) => withQuery("/notes/note", { id }),
    overview: () => "/notes/overview",
    stamp: () => "/notes/stamp",
    global: () => "/notes/global",
    batch: (id: string) => withQuery("/notes/batch", { id }),
    inbox: (query: { limit?: number; offset?: number } = {}) =>
      withQuery("/notes/inbox", { limit: query.limit, offset: query.offset }),
    create: () => "/notes/create",
    edit: () => "/notes/edit",
    delete: () => "/notes/delete",
    restore: () => "/notes/restore",
    revert: () => "/notes/revert",
    undo: () => "/notes/undo",
    decide: () => "/notes/decide",
    project: () => "/notes/project",
    search: () => "/notes/search",
    inboxRestore: () => "/notes/inbox/restore",
    inboxDismiss: () => "/notes/inbox/dismiss",
    facts: (query: { note?: string; q?: string; limit?: number; offset?: number } = {}) => withQuery("/notes/facts", { note: query.note, q: query.q || undefined, limit: query.limit, offset: query.offset }),
    fact: (what: "edit" | "delete" | "restore" | "read") => `/notes/facts/${what}`,
    dreamLog: (query: { limit?: number } = {}) => withQuery("/notes/dream/log", { limit: query.limit }),
    dreamRun: () => "/notes/dream/run",
    dreamCancel: () => "/notes/dream/cancel",
  },

  lora: {
    list: (model?: string) => withQuery("/v1/lora", { model }),
    check: () => "/v1/lora/check",
    add: () => "/v1/lora/add",
    /** POST per adapter op: `/v1/lora/<id>/(update|load|unload|set|remove)` (serve/api/lora.py ADAPTER). */
    adapter: (id: string, verb: "update" | "load" | "unload" | "set" | "remove") => `/v1/lora/${encodeURIComponent(id)}/${verb}`,
    aliases: () => "/v1/lora/aliases",
    prompt: (name: string) => `/v1/lora/aliases/${encodeURIComponent(name)}/prompt`,
    aliasValidate: () => "/v1/lora/aliases/validate",
    aliasTestPrompts: () => "/v1/lora/aliases/test-prompts",
    /** POST to create (no name) or update: `/v1/lora/aliases[/<name>]`. */
    alias: (name?: string) => (name === undefined ? "/v1/lora/aliases" : `/v1/lora/aliases/${encodeURIComponent(name)}`),
    aliasDelete: (name: string) => `/v1/lora/aliases/${encodeURIComponent(name)}/delete`,
    /** POST {model}: an alias of that model is served by the one in use too, or no longer. */
    aliasActive: (name: string, on: boolean) => `/v1/lora/aliases/${encodeURIComponent(name)}/${on ? "activate" : "deactivate"}`,
    /** POST {id?}: the base model writes about texts from model cards. */
    describe: () => "/v1/lora/describe",
    /** GET the "Auto generate" job; POST {description} starts one. */
    auto: () => "/v1/lora/auto",
    autoDismiss: () => "/v1/lora/auto/dismiss",
  },

  skills: {
    list: () => "/v1/skills",
    skill: (id: string) => `/v1/skills/${encodeURIComponent(id)}`,
    search: (query: { q: string; limit?: number }) => withQuery("/v1/skills/search", { q: query.q, limit: query.limit }),
    update: (id: string) => `/v1/skills/${encodeURIComponent(id)}/update`,
    remove: (id: string) => `/v1/skills/${encodeURIComponent(id)}/delete`,
    make: () => "/v1/skills/own",
    save: (id: string) => `/v1/skills/${encodeURIComponent(id)}/save`,
    copy: (id: string) => `/v1/skills/${encodeURIComponent(id)}/copy`,
    try: () => "/v1/skills/try",
    tokens: () => "/v1/skills/tokens",
  },

  control: {
    load: () => "/v1/load",
    unload: () => "/v1/unload",
    sleep: () => "/sleep",
    wake: () => "/wake",
    pricing: () => "/api/pricing",
    totalsReset: () => "/api/totals-reset",
    cacheClear: () => "/v1/cache/clear",
    caches: () => "/v1/caches",
    cacheReset: () => "/v1/caches/reset",
    monitorClear: () => "/api/monitor/clear",
    nameClient: () => "/api/monitor/clients",
    trace: () => "/v1/trace",
    vram: () => "/v1/vram",
    answerNow: () => "/v1/answer_now",
    settings: () => "/v1/engine/settings",
    guard: () => "/v1/engine/guard",
    experts: () => "/v1/engine/experts",
    profile: () => "/v1/engine/profile",
    secrets: () => "/v1/engine/secrets",
    secretsCheck: () => "/v1/engine/secrets/check",
  },

  /** Knowledge packs in the engine (serve/engine/ple_packs.py). */
  packs: {
    list: () => "/v1/ple/packs",
    shared: (alias: string) => withQuery("/v1/ple/shared", { alias }),
    add: () => "/v1/ple/packs/import",
    remove: () => "/v1/ple/packs/remove",
    version: () => "/v1/ple/packs/version",
    edit: () => "/v1/ple/packs/edit",
    setAlias: () => "/v1/ple/aliases/set",
  },

  /** The helper model and who does which small job (serve/helper.py). */
  helper: (verb: "" | "look" | "try" = "") => `/v1/helper${verb && `/${verb}`}`,
  /** The web tools of the chat's agent and their search address (serve/web_tools.py). */
  web: (verb: "" | "test" | "search" | "fetch" = "") => `/v1/web${verb && `/${verb}`}`,

  /** The server's own tools, `internal_*`: which there are, those made here, and their runs. */
  tools: {
    list: () => "/v1/tools",
    one: (name: string) => `/v1/tools/${encodeURIComponent(name)}`,
    history: (name: string) => `/v1/tools/${encodeURIComponent(name)}/history`,
    restore: (name: string) => `/v1/tools/${encodeURIComponent(name)}/restore`,
    /** What a tool keeps between its runs; "shared": what all of them keep together. */
    env: (name?: string) => withQuery("/v1/tools/env", { name }),
    storage: () => "/v1/tools/storage",
    testStorage: () => "/v1/tools/storage/test",
    stored: (as: "file" | "page" | "text") => `/v1/tools/storage/${as}`,
    state: (name: string, key?: string) => withQuery(`/v1/tools/${encodeURIComponent(name)}/state`, { key }),
    try: () => "/v1/tools/try",
    runs: (query: { name?: string; limit?: number } = {}) => withQuery("/v1/tools/runs", { name: query.name, limit: query.limit }),
  },

  /** Outlines that lead the thinking of a reply (serve/thinking_templates.py). */
  thinking: (name?: string) => `/v1/thinking/templates${name === undefined ? "" : `/${encodeURIComponent(name)}`}`,

  thinkingPick: () => "/v1/thinking/pick",

  /** The templates that make the prompt out of a conversation (serve/chat_templates.py). */
  chatTemplates: {
    all: () => "/v1/chat-templates",
    one: (id: string) => `/v1/chat-templates/${encodeURIComponent(id)}`,
    version: (id: string, rev: number) => `/v1/chat-templates/${encodeURIComponent(id)}/versions/${rev}`,
    check: () => "/v1/chat-templates/check",
    render: () => "/v1/chat-templates/render",
    words: () => "/v1/chat-templates/words",
    samples: () => "/v1/chat-templates/samples",
    docs: () => "/v1/chat-templates/docs",
  },

  /** Documentation and files the server keeps up to date (serve/knowledge). */
  knowledge: {
    overview: () => "/v1/knowledge",
    find: () => "/v1/knowledge/find",
    look: () => "/v1/knowledge/look",
    sources: () => "/v1/knowledge/sources",
    source: (id: string) => `/v1/knowledge/sources/${encodeURIComponent(id)}`,
    act: (id: string, verb: string) => `/v1/knowledge/sources/${encodeURIComponent(id)}/${verb}`,
    page: (id: string, sha: string) => withQuery(`/v1/knowledge/sources/${encodeURIComponent(id)}/page`, { sha }),
    facts: (id: string, state: string, start: number) => withQuery(`/v1/knowledge/sources/${encodeURIComponent(id)}/facts`, { state, start: start || undefined }),
    upload: (id: string, name: string) => withQuery(`/v1/knowledge/sources/${encodeURIComponent(id)}/upload`, { name }),
    search: () => "/v1/knowledge/search",
    passage: (id: string, around: number) => withQuery("/v1/knowledge/passage", { id, around }),
  },

  /** The owner's script that prepares rows, its draft and its tries (serve/prepare.py). */
  scripts: {
    draft: (place?: Record<string, string | undefined>) => (place ? withQuery("/v1/scripts", place) : "/v1/scripts"),
    try: () => "/v1/scripts/try",
    again: () => "/v1/scripts/again",
    ready: (place: { for: string; at?: string }) => withQuery("/v1/scripts/ready", { for: place.for, at: place.at }),
    flows: () => "/v1/scripts/flows",
    dropFlow: () => "/v1/scripts/flows/delete",
  },

  /** LoRA training on this machine (serve/train). */
  train: {
    overview: () => "/v1/train",
    defaults: () => "/v1/train/defaults",
    queue: () => "/v1/train/queue",
    inspect: () => "/v1/train/data/inspect",
    search: () => "/v1/train/data/search",
    planSet: () => "/v1/train/sets/plan",
    sets: () => "/v1/train/sets",
    jobs: () => "/v1/train/jobs",
    job: (id: string) => `/v1/train/jobs/${encodeURIComponent(id)}`,
    act: (id: string, verb: string) => `/v1/train/jobs/${encodeURIComponent(id)}/${verb}`,
    upload: (id: string, name: string) => withQuery(`/v1/train/jobs/${encodeURIComponent(id)}/upload`, { name }),
    report: (id: string, v: number) => withQuery(`/v1/train/jobs/${encodeURIComponent(id)}/report`, { v }),
    version: (id: string, v: number, verb: string) => `/v1/train/jobs/${encodeURIComponent(id)}/versions/${v}/${verb}`,
  },

  /** The console's conversations, kept by the server (serve/chats.py). */
  chats: {
    list: () => "/v1/chats",
    one: (id: string) => `/v1/chats/${encodeURIComponent(id)}`,
    /** Its end only, to show it at once. */
    last: (id: string) => `/v1/chats/${encodeURIComponent(id)}/last`,
    remove: (id: string) => `/v1/chats/${encodeURIComponent(id)}/delete`,
  },

  /** The sandbox folder of a conversation; `id` as in `chats`. */
  folder: {
    state: (id: string, model: string) => withQuery(`/v1/folder/${encodeURIComponent(id)}`, { model }),
    list: (id: string, path: string) => withQuery(`/v1/folder/${encodeURIComponent(id)}/list`, { path }),
    upload: (id: string, path: string, name: string) => withQuery(`/v1/folder/${encodeURIComponent(id)}/upload`, { path, name }),
    of: (id: string, as: "file" | "page" | "text") => `/v1/folder/${encodeURIComponent(id)}/${as}`,
  },

  /** What the model has of a conversation under context size Infinity; `id` as in `chats`. */
  context: (id: string) => `/v1/context/${encodeURIComponent(id)}`,

  /** The closeness test of an alias's speed settings (serve/alias_check.py). */
  aliasCheck: (verb?: "cancel") => (verb ? `/v1/alias-check/${verb}` : "/v1/alias-check"),

  /** The model in use and the change to another one (serve/model_choice.py). */
  modelChoice: () => "/v1/model-choice",
  /** Past runs of the benchmark (serve/benchmarks.py). */
  benchmarks: (id?: number) => (id === undefined ? "/v1/benchmarks" : `/v1/benchmarks/${id}/delete`),

  /** The comparisons that the server runs and keeps (serve/comparisons.py). */
  comparisons: {
    list: (query: { ids?: string; limit?: number; before?: string; q?: string } = {}) => withQuery("/v1/comparisons", query),
    queue: (verb?: "pause" | "resume" | "skip") => `/v1/comparisons/queue${verb ? `/${verb}` : ""}`,
    /** What all of them do while another request runs. */
    setting: () => "/v1/comparisons/setting",
    file: (id: string, k: number) => `/v1/comparisons/${encodeURIComponent(id)}/files/${k}`,
    one: (id: string, verb?: "events" | "pause" | "resume" | "stop" | "move" | "set" | "delete" | "aliases") => `/v1/comparisons/${encodeURIComponent(id)}${verb ? `/${verb}` : ""}`,
    answer: (id: string, n: number, verb: "stop" | "again" | "mend") => `/v1/comparisons/${encodeURIComponent(id)}/answers/${n}/${verb}`,
  },

  /** Backgrounds for the shared picture that a model writes (serve/grounds). */
  grounds: {
    list: () => "/v1/grounds",
    setting: () => "/v1/grounds/setting",
    one: (id: string, verb?: "change" | "mend" | "save" | "back" | "seen" | "stop" | "delete") => `/v1/grounds/${encodeURIComponent(id)}${verb ? `/${verb}` : ""}`,
    version: (id: string, n: number) => `/v1/grounds/${encodeURIComponent(id)}/versions/${n}`,
  },

  chat: {
    completions: () => "/v1/chat/completions",
    /** A message for a reply that runs. */
    steer: () => "/v1/responses/steer",
  },
} as const