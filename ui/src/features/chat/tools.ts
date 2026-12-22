// The chat's tool registry (port of serve/web/chat.js TOOLS + RUN): the
// console's client-side tools over the bridge's own endpoints. Model-facing
// schemas stay verbatim so the wire body matches the vanilla console; results
// are trimmed (cut/fit, RESULT_MAX) and reach the model as JSON text.
// change_setting and delete_alias gate on an Approve card — nothing is sent
// until the user clicks Approve; Reject tells the model "declined by user".
import { getSessionKey } from "@/lib/storage"
import { t } from "@/lib/strings"

const RESULT_MAX = 6000
const TEST_DEFAULT_TOKENS = 512
const TEST_MAX_TOKENS = 2048

/* ---- tool wire schemas (vanilla TOOLS, verbatim) ---- */

export interface ToolSpec {
  name: string
  description: string
  parameters: { type: "object"; properties: Record<string, unknown>; required?: string[] }
}

const S = (d: string) => ({ type: "string", description: d })
const fn = (
  name: string,
  description: string,
  properties: Record<string, unknown> = {},
  required: string[] = [],
): ToolSpec => ({ name, description, parameters: { type: "object", properties, required } })

const SECTIONS: Record<string, string> = {
  health: "/health",
  metrics: "/metrics",
  slots: "/slots",
  status: "/status",
  models: "/v1/models",
  notes: "/notes/overview",
}
const PRICES = ["cost_input_per_million", "cost_output_per_million", "cost_cache_write_per_million", "cost_cache_hit_per_million"]
const none = () => ({})
const ID = S("note id, like mistakes#12")
const ALIAS_PROPS: Record<string, unknown> = {
  name: S("alias name: letters, digits, -, _ or ."),
  adapters: { type: "array", items: { type: "string" }, description: "ordered adapter ids" },
  weights: {
    type: "object",
    additionalProperties: { type: "number", minimum: 0, maximum: 4 },
    description:
      "per-adapter factor in [0, 4] (default 1.0; only non-1.0 stored; stem defaults to 0.5); keys must be the alias's lora " +
      "adapters (a ucen adapter has no weight); above 1.5 warns it may degrade output; 0 turns the adapter off; send {} to clear",
  },
  display: S("short display name"),
  purpose: S("what the alias is for"),
  about: S("what the model should know about it"),
  instructions: S(
    "alias instructions: free text (max 8000 chars) injected into the system prompt on every request to this alias; empty string clears",
  ),
  skills: {
    type: "array",
    description: "attached skill ids, or {id, force:true} objects (force injects SKILL.md on every request); send [] to clear",
    items: { anyOf: [{ type: "string" }, { type: "object", properties: { id: { type: "string" }, force: { type: "boolean" } }, required: ["id"] }] },
  },
  status: { type: "string", enum: ["live", "testing"], description: "testing is hidden from /v1/models" },
}

const SETTINGS_KEYS = {
  vram_reserve: 1,
  pricing: 1,
  totals_reset: 1,
  sleep: 1,
  wake: 1,
  unload: 1,
  load: 1,
  monitor_clear: 1,
  dream_run: 1,
  dream_cancel: 1,
} as const
type SettingName = keyof typeof SETTINGS_KEYS

type Validator = (v: unknown) => unknown
interface SettingSpec {
  path: string
  parse: Validator
}

const SETTINGS: Record<SettingName, SettingSpec> = {
  vram_reserve: {
    path: "/v1/vram",
    parse: (v) => {
      if (v != null && !(Number.isInteger(v) && (v as number) >= 0))
        throw new Error("value: whole MiB (0 or more), or null for the start's reserve")
      return { reserve_mib: v ?? null }
    },
  },
  pricing: {
    path: "/api/pricing",
    parse: (v) => {
      const ks = isObj(v) ? Object.keys(v) : []
      const badValue = ks.some((k) => {
        const val = (v as Record<string, unknown>)[k]
        return !PRICES.includes(k) || (val !== null && !(Number.isFinite(val) && (val as number) >= 0))
      })
      if (!ks.length || badValue) throw new Error("value: an object with some of " + PRICES.join(", ") + " (a number >= 0 or null)")
      return v
    },
  },
  totals_reset: { path: "/api/totals-reset", parse: none },
  sleep: { path: "/sleep", parse: none },
  wake: { path: "/wake", parse: none },
  unload: { path: "/unload", parse: none },
  load: { path: "/load", parse: none },
  monitor_clear: { path: "/api/monitor/clear", parse: none },
  dream_run: { path: "/notes/dream/run", parse: none },
  dream_cancel: { path: "/notes/dream/cancel", parse: none },
}

export const TOOL_SPECS: ToolSpec[] = [
  fn("get_stats", "Read-only engine state. No section: a compact summary of health, metrics, slots and notes.", {
    section: { type: "string", enum: Object.keys(SECTIONS) },
  }),
  fn("notes_list", "List notes newest first (max 20), or search them with query.", {
    category: S("category slug"),
    query: S("search text"),
    deleted: { type: "boolean", description: "list deleted notes" },
  }),
  fn("note_read", "Read one note with its history.", { id: ID }, ["id"]),
  fn("note_create", "Create a note.", { category: S("category slug"), title: S("short title"), text: S("the note"), kind: S("note kind") }, [
    "category",
    "text",
  ]),
  fn("note_edit", "Edit a note; category moves it.", { id: ID, title: S("new title"), text: S("new text"), kind: S("new kind"), category: S("move to this category") }, ["id"]),
  fn("note_delete", "Soft-delete a note.", { id: ID, why: S("reason") }, ["id"]),
  fn("note_restore", "Restore a deleted note.", { id: ID }, ["id"]),
  fn(
    "change_setting",
    "Ask the user to approve a runtime change. Settings: vram_reserve (value: MiB or null), pricing (value: {cost_input_per_million, " +
      "cost_output_per_million, cost_cache_write_per_million, cost_cache_hit_per_million}), totals_reset, sleep, wake, unload, load, monitor_clear, " +
      "dream_run, dream_cancel.",
    { setting: { type: "string", enum: Object.keys(SETTINGS_KEYS) }, value: { description: "only for vram_reserve and pricing" } },
    ["setting"],
  ),
  fn("list_adapters", "List the LoRA library's adapters: id, about, targets, rank, status. Read-only."),
  fn(
    "list_aliases",
    "List the registry's model aliases: name, adapters, weights, status, hidden, served, protected; the base alias and rank cap. Read-only.",
  ),
  fn(
    "validate_alias",
    "Validate an alias spec (adapters, optional per-adapter weights in [0, 4]) without saving it: returns ok, errors, warnings and packed_rank.",
    ALIAS_PROPS,
    ["name", "adapters"],
  ),
  fn(
    "create_alias",
    "Validate and create a model alias with its adapter weights at once: returns the alias or the validation errors.",
    ALIAS_PROPS,
    ["name", "adapters"],
  ),
  fn(
    "update_alias",
    "Change an existing alias at once (adapters, weights {adapter: number}, metadata): returns the alias or the errors; weights {} clears them.",
    ALIAS_PROPS,
    ["name"],
  ),
  fn("delete_alias", "Delete an alias after the user confirms in the UI; a declined confirmation returns declined by user.", { name: ALIAS_PROPS.name }, ["name"]),
  fn("test_alias", "Run one prompt against an alias (non-streamed, temperature 0, thinking off) and return the reply text.", {
    name: ALIAS_PROPS.name,
    prompt: S("the prompt"),
    max_tokens: { type: "integer", minimum: 1, maximum: 2048, description: "reply token bound, default 512" },
    compare_base: { type: "boolean", description: "also run the base alias and return both replies" },
  }, ["name", "prompt"]),
  fn("suggest_test_prompts", "Ask the base model for short test prompts for an alias name or a draft stack.", {
    name: ALIAS_PROPS.name,
    adapters: ALIAS_PROPS.adapters,
    display: ALIAS_PROPS.display,
    purpose: ALIAS_PROPS.purpose,
    about: ALIAS_PROPS.about,
  }),
  fn("list_skills", "List the skills library: id, name, description, pack, files, bytes, update available. Read-only."),
  fn(
    "add_skill",
    "Add a skill (or a pack of skills) to the library from a skills.sh URL, a GitHub URL or an npx skills add command. " +
      'A repo with several skills answers choices: call again with pick (a list of names or "all").',
    {
      source: S("skills.sh URL, GitHub repo URL or npx skills add command"),
      skill: S("optional skill name"),
      pick: { description: 'list of skill names from choices, or "all"' },
    },
    ["source"],
  ),
  fn(
    "search_skills",
    "Search skills.sh for skills (third-party results). Each row has id, source, skill, name, installs, url and supported (false for a non-GitHub source).",
    { query: S("search text"), limit: { type: "integer", minimum: 1, maximum: 20, description: "results, default 10" } },
    ["query"],
  ),
]

/** The OpenAI wire tools body (vanilla `tools:` in the completions request). */
export function toolWire(): Array<{ type: "function"; function: { name: string; description: string; parameters: unknown } }> {
  return TOOL_SPECS.map((spec) => ({
    type: "function" as const,
    function: { name: spec.name, description: spec.description, parameters: spec.parameters },
  }))
}

/* ---- approvals: nothing is sent until the user clicks Approve ---- */

export interface PendingApproval {
  toolCallId: string
  /** The prompt shown on the card (vanilla ask() prompt). */
  prompt: string
  /** "POST <path>" line the card shows. */
  path: string
  body: unknown
}

const pending = new Map<string, PendingApproval & { resolve(yes: boolean): void }>()
let snapshot: PendingApproval[] = []
const listeners = new Set<() => void>()

function bump(): void {
  snapshot = [...pending.values()].map(({ toolCallId, prompt, path, body }) => ({ toolCallId, prompt, path, body }))
  for (const fn of listeners) fn()
}

export function subscribeApprovals(fn: () => void): () => void {
  listeners.add(fn)
  return () => listeners.delete(fn)
}
export function pendingApprovals(): PendingApproval[] {
  return snapshot
}
export function approvalCount(): number {
  return pending.size
}
/** The Approve/Reject buttons resolve the waiting tool (vanilla decide()). */
export function decideApproval(toolCallId: string, yes: boolean): void {
  const entry = pending.get(toolCallId)
  if (!entry) return
  pending.delete(toolCallId)
  bump()
  entry.resolve(yes)
}
/** Stop / New chat tell every waiting tool no (vanilla decide(false)). */
export function clearApprovals(): void {
  if (!pending.size) return
  const entries = [...pending.values()]
  pending.clear()
  bump()
  for (const entry of entries) entry.resolve(false)
}

function ask(toolCallId: string, path: string, body: unknown, prompt?: string): Promise<boolean> {
  return new Promise((resolve) => {
    pending.set(toolCallId, { toolCallId, prompt: prompt ?? "Approve change?", path, body, resolve })
    bump()
  })
}

/* ---- http (the vanilla tool-layer contract: {ok, status, data}, never throws) ---- */

interface RawResponse {
  ok: boolean
  status: number
  data: unknown
}

async function http(path: string, body?: unknown): Promise<RawResponse> {
  const headers: Record<string, string> = {}
  const key = getSessionKey()
  if (key) headers.Authorization = "Bearer " + key
  const r =
    body === undefined
      ? await fetch(path, { cache: "no-store", headers })
      : await fetch(path, { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body) })
  let data: unknown = null
  try {
    data = await r.json()
  } catch {
    /* no JSON body */
  }
  return { ok: r.ok, status: r.status, data }
}

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v)

const bad = (r: RawResponse): Record<string, unknown> => ({
  http: r.status,
  ...(isObj(r.data) ? r.data : {}),
  ...(r.status === 401 ? { hint: "unauthorized: the user must enter the API key" } : {}),
})

function errText(d: unknown): string {
  if (!isObj(d)) return ""
  const error = d.error
  if (typeof error === "string") return error
  if (isObj(error) && typeof error.message === "string") return error.message
  return ""
}

/* ---- result trimming (vanilla cut/fit) ---- */

function cut(v: unknown, d = 0): unknown {
  if (typeof v === "string") return v.length > 200 ? v.slice(0, 200) + "…" : v
  if (typeof v === "number") return Math.round(v * 100) / 100
  if (!v || typeof v !== "object") return v
  if (d > 4) return "…"
  if (Array.isArray(v)) return v.length > 8 ? [...v.slice(0, 8).map((x) => cut(x, d + 1)), `…+${v.length - 8} more`] : v.map((x) => cut(x, d + 1))
  return Object.fromEntries(Object.entries(v as Record<string, unknown>).map(([k, x]) => [k, cut(x, d + 1)]))
}

/** Drop the biggest top-level fields until it fits. */
function fit(o: Record<string, unknown>, max = RESULT_MAX): Record<string, unknown> {
  let out: Record<string, unknown> = { ...o }
  while (JSON.stringify(out).length > max) {
    const big = Object.keys(out).sort((a, b) => JSON.stringify(out[b]).length - JSON.stringify(out[a]).length)[0]
    if (big === undefined) break
    out[big] = "(omitted: too large)"
  }
  return out
}

async function part(path: string, pick?: string[]): Promise<Record<string, unknown>> {
  try {
    const r = await http(path)
    if (!r.ok) return bad(r)
    const d = isObj(r.data) ? r.data : {}
    return pick ? Object.fromEntries(pick.filter((k) => k in d).map((k) => [k, d[k]])) : d
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) }
  }
}

/* ---- the tools (vanilla RUN) ---- */

async function getStats(a: Record<string, unknown>): Promise<unknown> {
  const sec = a.section
  if (sec !== undefined && !SECTIONS[String(sec)]) return { error: "section must be one of " + Object.keys(SECTIONS).join(", ") }
  const metrics = async (): Promise<Record<string, unknown>> => {
    const m = await part("/metrics", ["live", "engine", "kv_pool", "hardware", "best", "totals"])
    if (isObj(m.live)) {
      const live = { ...(m.live as Record<string, unknown>) }
      delete live.queue
      delete live.load
      m.live = live
    }
    return m
  }
  if (typeof sec === "string") {
    const v = cut(await (sec === "metrics" ? metrics() : part(SECTIONS[sec])))
    return fit(isObj(v) ? v : { slots: v })
  }
  const [health, m, slots, notes] = await Promise.all([part("/health"), metrics(), part("/slots"), part("/notes/overview")])
  return fit(cut({ health, metrics: m, slots, notes }) as Record<string, unknown>)
}

const slim = (n: Record<string, unknown>) => ({
  id: n.id,
  category: n.category,
  title: n.title,
  kind: n.kind,
  text: String(n.text ?? "").slice(0, 300),
  updated: n.updated,
  deleted: n.deleted,
})

async function notesList(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  const q = new URLSearchParams({ limit: "20" })
  if (a.category) q.set("category", String(a.category))
  if (a.query) q.set("q", String(a.query))
  if (a.deleted) q.set("deleted", "1")
  const r = await http("/notes/list?" + q.toString())
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const notes = Array.isArray(d.notes) ? d.notes : []
  return { total: d.total, notes: notes.map((n) => slim(isObj(n) ? n : {})) }
}

async function noteRead(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  const r = await http("/notes/note?id=" + encodeURIComponent(String(a.id ?? "")))
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const history = Array.isArray(d.history) ? d.history : []
  return { ...d, history: history.slice(0, 8) }
}

const keep = (a: Record<string, unknown>, ks: string[]) =>
  Object.fromEntries(ks.filter((k) => a[k] !== undefined).map((k) => [k, a[k]]))

const write = (path: string, ks: string[]) => async (a: Record<string, unknown>): Promise<Record<string, unknown>> => {
  const r = await http(path, keep(a, ks))
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const result = isObj(d.result) ? d.result : undefined
  const results = Array.isArray(d.results) ? d.results : []
  const id = (result && result.id) || (results[0] && isObj(results[0]) ? results[0].id : undefined) || a.id
  return { id, ...d }
}

/* ---- aliases: the Aliases tab's API, validated by the server ---- */

const ALIAS_KEYS = ["name", "adapters", "weights", "display", "purpose", "about", "instructions", "skills", "status"]
const aliasSpec = (a: Record<string, unknown>) =>
  Object.fromEntries(ALIAS_KEYS.filter((k) => a[k] !== undefined).map((k) => [k, a[k]]))
const aliasPath = (n: string) => "/v1/lora/aliases/" + encodeURIComponent(n)

async function validateSpec(spec: Record<string, unknown>, creating?: boolean): Promise<Record<string, unknown>> {
  const r = await http("/v1/lora/aliases/validate", { ...spec, ...(creating === undefined ? {} : { creating }) })
  return r.ok ? (isObj(r.data) ? r.data : {}) : bad(r)
}

async function listAdapters(): Promise<Record<string, unknown>> {
  const r = await http("/v1/lora")
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const adapters = Array.isArray(d.adapters) ? d.adapters : []
  return {
    adapters: adapters.map((x) => {
      const o = isObj(x) ? x : {}
      return { id: o.id, about: o.about, targets: o.targets, rank: o.rank, status: o.status }
    }),
  }
}

async function listAliases(): Promise<Record<string, unknown>> {
  const r = await http("/v1/lora/aliases")
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const aliases = Array.isArray(d.aliases) ? d.aliases : []
  return {
    base: d.base,
    r_cap: d.r_cap,
    aliases: aliases.map((x) => {
      const o = isObj(x) ? x : {}
      return {
        name: o.name,
        adapters: o.adapters || [],
        weights: o.weights || {},
        status: o.status,
        hidden: !!o.hidden,
        served: !!o.served,
        prefill: o.prefill,
        looped: !!o.looped,
        protected: o.protected || "",
        instructions: o.instructions || "",
        skills: o.skills || [],
      }
    }),
  }
}

/** An existing name is checked as an edit, a new one as a create. */
async function validateAlias(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  const spec = aliasSpec(a)
  const lr = await http("/v1/lora/aliases")
  if (!lr.ok) return bad(lr)
  const d = isObj(lr.data) ? lr.data : {}
  const aliases = Array.isArray(d.aliases) ? d.aliases : []
  const creating = !aliases.some((x) => isObj(x) && x.name === spec.name)
  return validateSpec(spec, creating)
}

async function createAlias(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  const spec = aliasSpec(a)
  const v = await validateSpec(spec, true)
  if (typeof v.http === "number" || v.ok === false) return v
  const r = await http("/v1/lora/aliases", spec)
  return r.ok ? { ok: true, ...(isObj(r.data) ? r.data : {}) } : bad(r)
}

async function updateAlias(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  if (typeof a.name !== "string" || !a.name) return { error: "name is required" }
  const { name, ...spec } = aliasSpec(a)
  const r = await http(aliasPath(String(name)), spec)
  return r.ok ? { ok: true, ...(isObj(r.data) ? r.data : {}) } : bad(r)
}

async function deleteAlias(a: Record<string, unknown>, toolCallId: string): Promise<Record<string, unknown>> {
  if (typeof a.name !== "string" || !a.name) return { error: "name is required" }
  const path = aliasPath(a.name) + "/delete"
  const prompt = t("chat.deleteAlias", { name: a.name })
  if (!(await ask(toolCallId, path, {}, prompt))) return { declined: true, message: "declined by user" }
  const r = await http(path, {})
  return r.ok ? { ok: true, ...(isObj(r.data) ? r.data : {}) } : bad(r)
}

async function oneReply(model: string, prompt: string, maxTokens: number): Promise<Record<string, unknown>> {
  const r = await http("/v1/chat/completions", {
    model,
    stream: false,
    temperature: 0,
    max_tokens: maxTokens,
    reasoning_effort: "none",
    messages: [{ role: "user", content: prompt }],
  })
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const choices = Array.isArray(d.choices) ? d.choices : []
  const ch = isObj(choices[0]) ? choices[0] : {}
  const m = isObj(ch.message) ? ch.message : isObj(ch.delta) ? ch.delta : undefined
  if (!m) return { error: "the response has no reply message" }
  return { text: typeof m.content === "string" ? m.content : "", finish_reason: ch.finish_reason ?? null }
}

async function testAlias(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  if (typeof a.name !== "string" || !a.name) return { error: "name is required" }
  if (typeof a.prompt !== "string" || !a.prompt.trim()) return { error: "prompt is required" }
  const max = a.max_tokens === undefined ? TEST_DEFAULT_TOKENS : (a.max_tokens as number)
  if (!Number.isInteger(max) || max < 1) return { error: `max_tokens: a whole number from 1 to ${TEST_MAX_TOKENS}` }
  const mt = Math.min(TEST_MAX_TOKENS, max)
  if (!a.compare_base) {
    const r = await oneReply(a.name, a.prompt, mt)
    return r.error || typeof r.http === "number" ? r : { alias: a.name, ...r }
  }
  const lr = await http("/v1/lora/aliases")
  if (!lr.ok) return bad(lr)
  const d = isObj(lr.data) ? lr.data : {}
  const base = d.base
  if (!base) return { error: "the registry has no base alias to compare with" }
  const [here, there] = await Promise.all([oneReply(a.name, a.prompt, mt), oneReply(String(base), a.prompt, mt)])
  return { alias: { alias: a.name, ...here }, base: { alias: String(base), ...there } }
}

async function suggestTestPrompts(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  const spec = aliasSpec(a)
  if (!spec.name && spec.adapters === undefined) return { error: "send name or adapters of the draft alias" }
  const r = await http("/v1/lora/aliases/test-prompts", { ...spec, n: 5 })
  return r.ok ? (isObj(r.data) ? r.data : {}) : bad(r)
}

/* ---- skills library tools ---- */

async function listSkills(): Promise<Record<string, unknown>> {
  const r = await http("/v1/skills")
  if (!r.ok) return bad(r)
  const d = isObj(r.data) ? r.data : {}
  const skills = Array.isArray(d.skills) ? d.skills : []
  return {
    skills: skills.map((x) => {
      const o = isObj(x) ? x : {}
      return {
        id: o.id,
        name: o.name,
        description: o.description || "",
        pack: o.pack || "",
        files: Array.isArray(o.files) ? o.files.length : 0,
        bytes: o.bytes || 0,
        update: !!(isObj(o.update) && o.update.available),
        users: o.users || [],
      }
    }),
  }
}

async function addSkill(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  if (typeof a.source !== "string" || !a.source.trim()) return { error: "source is required" }
  const body: Record<string, unknown> = { source: a.source }
  if (typeof a.skill === "string" && a.skill.trim()) body.skill = a.skill.trim()
  if (a.pick !== undefined) body.pick = a.pick
  const r = await http("/v1/skills", body)
  return r.ok ? (isObj(r.data) ? r.data : {}) : bad(r)
}

async function searchSkills(a: Record<string, unknown>): Promise<Record<string, unknown>> {
  if (typeof a.query !== "string" || !a.query.trim()) return { error: "query is required" }
  const q = new URLSearchParams({ q: a.query })
  if (a.limit !== undefined) q.set("limit", String(a.limit))
  const r = await http("/v1/skills/search?" + q.toString())
  return r.ok ? (isObj(r.data) ? r.data : {}) : bad(r)
}

/* ---- change_setting: approve before anything is sent (SETTINGS above) ---- */

async function changeSetting(a: Record<string, unknown>, toolCallId: string): Promise<Record<string, unknown>> {
  const name = typeof a.setting === "string" ? (a.setting as SettingName) : undefined
  const s = name ? SETTINGS[name] : undefined
  if (!s) return { error: "setting must be one of " + Object.keys(SETTINGS).join(", ") }
  let body: unknown
  try {
    body = s.parse(a.value)
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) }
  }
  if (!(await ask(toolCallId, s.path, body))) return { rejected: true }
  const r = await http(s.path, body)
  return { ok: r.ok, http: r.status, ...(isObj(r.data) ? r.data : {}) }
}

/* ---- the registry ---- */

type Runner = (a: Record<string, unknown>, toolCallId: string) => Promise<unknown>

const RUN: Record<string, Runner> = {
  get_stats: (a) => getStats(a),
  notes_list: (a) => notesList(a),
  note_read: (a) => noteRead(a),
  note_create: write("/notes/create", ["category", "title", "text", "kind"]),
  note_edit: write("/notes/edit", ["id", "title", "text", "kind", "category"]),
  note_delete: write("/notes/delete", ["id", "why"]),
  note_restore: write("/notes/restore", ["id"]),
  change_setting: (a, id) => changeSetting(a, id),
  list_adapters: () => listAdapters(),
  list_aliases: () => listAliases(),
  validate_alias: (a) => validateAlias(a),
  create_alias: (a) => createAlias(a),
  update_alias: (a) => updateAlias(a),
  delete_alias: (a, id) => deleteAlias(a, id),
  test_alias: (a) => testAlias(a),
  suggest_test_prompts: (a) => suggestTestPrompts(a),
  list_skills: () => listSkills(),
  add_skill: (a) => addSkill(a),
  search_skills: (a) => searchSkills(a),
}

/** Run one tool call (vanilla runTool): unknown name / bad arguments are tool errors, never throws. */
export async function runTool(name: string, input: unknown, toolCallId: string): Promise<unknown> {
  const run = RUN[name]
  if (!run) return { error: "unknown tool " + name }
  if (!input || typeof input !== "object" || Array.isArray(input)) return { error: "arguments must be a JSON object" }
  try {
    return await run(input as Record<string, unknown>, toolCallId)
  } catch (e) {
    return { error: e instanceof Error ? e.message : String(e) }
  }
}

/** The tool message content: JSON text, capped at RESULT_MAX (vanilla content()). */
export function toolContent(result: unknown): string {
  const s = JSON.stringify(result) ?? "null"
  return s.length > RESULT_MAX ? JSON.stringify({ truncated: true, text: s.slice(0, RESULT_MAX) }) : s
}

export { errText }
