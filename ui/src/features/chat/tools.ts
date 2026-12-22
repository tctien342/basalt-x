// The chat's tools: what the model is told it can call, and what each call does (port of serve/web/chat.js).
import { int } from "@/lib/format"
import { getSessionKey } from "@/lib/storage"

export type Obj = Record<string, unknown>
/** A change that waits for the user: the sentence on the card and the exact request behind it. */
export interface Change { what: string; path: string; body: unknown }
export interface ToolContext { signal?: AbortSignal; approve(change: Change): Promise<boolean> }

const RESULT_MAX = 6000, TEST_DEFAULT_TOKENS = 512, TEST_MAX_TOKENS = 2048
const SECTIONS: Record<string, string> = { health: "/health", metrics: "/metrics", slots: "/slots", status: "/status", models: "/v1/models", notes: "/notes/overview" }
const PRICES = ["cost_input_per_million", "cost_output_per_million", "cost_cache_write_per_million", "cost_cache_hit_per_million"]

export const isObj = (v: unknown): v is Obj => !!v && typeof v === "object" && !Array.isArray(v)
const obj = (v: unknown): Obj => (isObj(v) ? v : {})
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : [])

/* ---- settings the model may ask to change: only existing endpoints, each value checked before the card ---- */

interface Setting { path: string; body(value: unknown): Obj; what(body: Obj): string }
const fixedSetting = (path: string, what: string): Setting => ({ path, body: () => ({}), what: () => what })

export const SETTINGS: Record<string, Setting> = {
  vram_reserve: {
    path: "/v1/vram",
    body: (v) => {
      if (v != null && !(Number.isInteger(v) && (v as number) >= 0)) throw new Error("value: whole MiB (0 or more), or null for the start's reserve")
      return { reserve_mib: v ?? null }
    },
    what: (b) => (b.reserve_mib === null ? "Set the VRAM reserve back to the value the engine started with." : `Set the VRAM reserve to ${int(b.reserve_mib)} MiB.`),
  },
  pricing: {
    path: "/api/pricing",
    body: (v) => {
      const keys = isObj(v) ? Object.keys(v) : []
      if (!keys.length || keys.some((k) => { const x = obj(v)[k]; return !PRICES.includes(k) || (x !== null && !(Number.isFinite(x) && (x as number) >= 0)) }))
        throw new Error("value: an object with some of " + PRICES.join(", ") + " (a number >= 0 or null)")
      return v as Obj
    },
    what: (b) => `Change the prices behind the cost figures: ${Object.entries(b).map(([k, v]) => `${k.slice(5, -12).replace("_", " ")} ${v === null ? "cleared" : `${String(v)} per million tokens`}`).join(", ")}.`,
  },
  totals_reset: fixedSetting("/api/totals-reset", "Reset the running totals to zero. This cannot be undone."),
  sleep: fixedSetting("/sleep", "Put the engine to sleep. It wakes on the next request."),
  wake: fixedSetting("/wake", "Wake the engine."),
  unload: fixedSetting("/unload", "Unload the model from the graphics cards."),
  load: fixedSetting("/load", "Load the model."),
  monitor_clear: fixedSetting("/api/monitor/clear", "Clear the list of past requests. This cannot be undone."),
  dream_run: fixedSetting("/notes/dream/run", "Start a notes clean-up run (a dream) now."),
  dream_cancel: fixedSetting("/notes/dream/cancel", "Cancel the notes clean-up run."),
}
/** Settings with a plain way back. */
export const INVERSE: Record<string, string> = { sleep: "wake", wake: "sleep", load: "unload", unload: "load" }

/* ---- what the model sees ---- */

const S = (description: string) => ({ type: "string", description })
const fn = (name: string, description: string, properties: Obj = {}, required: string[] = []) =>
  ({ type: "function" as const, function: { name, description, parameters: { type: "object", properties, required } } })
const ID = S("note id, like quizlm#12")
const CATEGORY = S("global (the owner's rules, shown in every conversation), general (lessons for several projects) or a project slug")
const KIND = { type: "string", enum: ["pref", "fact", "decision", "mistake"] }
const TAGS = { type: "array", items: { type: "string" }, maxItems: 3, description: "0-3 lowercase topic slugs such as testing or git; never a kind or the project's name" }
const ALIAS: Obj = {
  name: S("alias name: letters, digits, -, _ or ."),
  adapters: { type: "array", items: { type: "string" }, description: "ordered adapter ids" },
  weights: {
    type: "object", additionalProperties: { type: "number", minimum: 0, maximum: 4 },
    description: "per-adapter factor in [0, 4] (default 1.0; only non-1.0 stored; stem defaults to 0.5); keys must be the alias's lora " +
      "adapters (a ucen adapter has no weight); above 1.5 warns it may degrade output; 0 turns the adapter off; send {} to clear",
  },
  display: S("short display name"), purpose: S("what the alias is for"), about: S("what the model should know about it"),
  instructions: S("alias instructions: free text (max 8000 chars) injected into the system prompt on every request to this alias; empty string clears"),
  skills: {
    type: "array", description: "attached skill ids, or {id, force:true} objects (force injects SKILL.md on every request); send [] to clear",
    items: { anyOf: [{ type: "string" }, { type: "object", properties: { id: { type: "string" }, force: { type: "boolean" } }, required: ["id"] }] },
  },
  status: { type: "string", enum: ["live", "testing"], description: "testing is hidden from /v1/models" },
}

export const TOOLS = [
  fn("get_stats", "Read-only engine state. No section: a compact summary of health, metrics, slots and notes.", { section: { type: "string", enum: Object.keys(SECTIONS) } }),
  fn("notes_list", "List notes newest first (max 20), or search them with query.", { category: CATEGORY, query: S("search text"), kind: KIND, tag: S("only notes with this topic tag"), deleted: { type: "boolean", description: "list deleted notes" } }),
  fn("note_read", "Read one note with its history.", { id: ID }, ["id"]),
  fn("note_create", "Create a note.", { category: CATEGORY, title: S("short title"), text: S("the note"), kind: KIND, tags: TAGS }, ["category", "text"]),
  fn("note_edit", "Edit a note; category moves it.", { id: ID, title: S("new title"), text: S("new text"), kind: KIND, category: CATEGORY, tags: { ...TAGS, description: `${TAGS.description}; [] clears` } }, ["id"]),
  fn("note_delete", "Soft-delete a note.", { id: ID, why: S("reason") }, ["id"]),
  fn("note_restore", "Restore a deleted note.", { id: ID }, ["id"]),
  fn("change_setting", "Ask the user to approve a runtime change. Settings: vram_reserve (value: MiB or null), pricing (value: {cost_input_per_million, " +
    "cost_output_per_million, cost_cache_write_per_million, cost_cache_hit_per_million}), totals_reset, sleep, wake, unload, load, monitor_clear, " +
    "dream_run, dream_cancel.", { setting: { type: "string", enum: Object.keys(SETTINGS) }, value: { description: "only for vram_reserve and pricing" } }, ["setting"]),
  fn("list_adapters", "List the LoRA library's adapters: id, about, targets, rank, status. Read-only."),
  fn("list_aliases", "List the registry's model aliases: name, adapters, weights, status, hidden, served, protected; the base alias and rank cap. Read-only."),
  fn("validate_alias", "Validate an alias spec (adapters, optional per-adapter weights in [0, 4]) without saving it: returns ok, errors, warnings and packed_rank.", ALIAS, ["name", "adapters"]),
  fn("create_alias", "Validate and create a model alias with its adapter weights at once: returns the alias or the validation errors.", ALIAS, ["name", "adapters"]),
  fn("update_alias", "Change an existing alias at once (adapters, weights {adapter: number}, metadata): returns the alias or the errors; weights {} clears them.", ALIAS, ["name"]),
  fn("delete_alias", "Delete an alias after the user confirms in the UI; a declined confirmation returns declined by user.", { name: ALIAS.name }, ["name"]),
  fn("test_alias", "Run one prompt against an alias (non-streamed, temperature 0, thinking off) and return the reply text.", {
    name: ALIAS.name, prompt: S("the prompt"),
    max_tokens: { type: "integer", minimum: 1, maximum: 2048, description: "reply token bound, default 512" },
    compare_base: { type: "boolean", description: "also run the base alias and return both replies" },
  }, ["name", "prompt"]),
  fn("suggest_test_prompts", "Ask the base model for short test prompts for an alias name or a draft stack.", { name: ALIAS.name, adapters: ALIAS.adapters, display: ALIAS.display, purpose: ALIAS.purpose, about: ALIAS.about }),
  fn("list_skills", "List the skills library: id, name, description, pack, files, bytes, update available. Read-only."),
  fn("add_skill", "Add a skill (or a pack of skills) to the library from a skills.sh URL, a GitHub URL or an npx skills add command. " +
    'A repo with several skills answers choices: call again with pick (a list of names or "all").', {
    source: S("skills.sh URL, GitHub repo URL or npx skills add command"), skill: S("optional skill name"), pick: { description: 'list of skill names from choices, or "all"' },
  }, ["source"]),
  fn("search_skills", "Search skills.sh for skills (third-party results). Each row has id, source, skill, name, installs, url and supported (false for a non-GitHub source).", {
    query: S("search text"), limit: { type: "integer", minimum: 1, maximum: 20, description: "results, default 10" },
  }, ["query"]),
]

/* ---- http: a refusal is a result the model reads, not an exception ---- */

interface Reply { ok: boolean; status: number; data: unknown }

export async function http(path: string, body?: unknown, signal?: AbortSignal): Promise<Reply> {
  const key = getSessionKey(), headers: Record<string, string> = key ? { Authorization: `Bearer ${key}` } : {}
  const r = await fetch(path, body === undefined ? { cache: "no-store", headers, signal }
    : { method: "POST", headers: { ...headers, "Content-Type": "application/json" }, body: JSON.stringify(body), signal })
  let data: unknown = null
  try { data = await r.json() } catch { /* no JSON body */ }
  return { ok: r.ok, status: r.status, data }
}

const bad = (r: Reply): Obj => ({ http: r.status, ...obj(r.data), ...(r.status === 401 ? { hint: "unauthorized: the user must enter the API key" } : {}) })

/** The message of an error body, in either of the bridge's two shapes. */
export function errText(data: unknown): string {
  const e = obj(data).error
  if (typeof e === "string") return e
  const message = obj(e).message
  return typeof message === "string" ? message : ""
}

/* ---- trimming ---- */

function cut(v: unknown, depth = 0): unknown {
  if (typeof v === "string") return v.length > 200 ? v.slice(0, 200) + "…" : v
  if (typeof v === "number") return Math.round(v * 100) / 100
  if (!v || typeof v !== "object") return v
  if (depth > 4) return "…"
  if (Array.isArray(v)) return v.length > 8 ? [...v.slice(0, 8).map((x) => cut(x, depth + 1)), `…+${v.length - 8} more`] : v.map((x) => cut(x, depth + 1))
  return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, cut(x, depth + 1)]))
}

/** Drops the biggest top-level fields until the result fits. */
function fit(o: Obj, max = RESULT_MAX): Obj {
  const out = { ...o }
  while (JSON.stringify(out).length > max) {
    const big = Object.keys(out).sort((a, b) => JSON.stringify(out[b]).length - JSON.stringify(out[a]).length)[0]
    if (big === undefined || out[big] === "(omitted: too large)") break
    out[big] = "(omitted: too large)"
  }
  return out
}

/** The text of the tool message. */
export function toolContent(result: unknown): string {
  const s = JSON.stringify(result) ?? "null"
  return s.length > RESULT_MAX ? JSON.stringify({ truncated: true, text: s.slice(0, RESULT_MAX) }) : s
}

/* ---- the tools ---- */

type Run = (a: Obj, ctx: ToolContext) => Promise<unknown>

async function part(path: string, signal?: AbortSignal, pick?: string[]): Promise<Obj> {
  try {
    const r = await http(path, undefined, signal)
    if (!r.ok) return bad(r)
    return pick ? Object.fromEntries(pick.filter((k) => k in obj(r.data)).map((k) => [k, obj(r.data)[k]])) : (r.data as Obj) ?? {}
  } catch (e) {
    return { error: (e as Error).name === "AbortError" ? "stopped" : (e as Error).message }
  }
}

const getStats: Run = async (a, { signal }) => {
  const section = a.section
  if (section !== undefined && !Object.hasOwn(SECTIONS, String(section))) return { error: "section must be one of " + Object.keys(SECTIONS).join(", ") }
  const metrics = async () => {
    const m = await part("/metrics", signal, ["live", "engine", "kv_pool", "hardware", "best", "totals"])
    if (isObj(m.live)) { const { queue: _queue, load: _load, ...live } = m.live; m.live = live }
    return m
  }
  if (section !== undefined) {
    const v = cut(await (section === "metrics" ? metrics() : part(SECTIONS[String(section)], signal)))
    return fit(Array.isArray(v) ? { slots: v } : obj(v))
  }
  const [health, m, slots, notes] = await Promise.all([part("/health", signal), metrics(), part("/slots", signal), part("/notes/overview", signal)])
  return fit(obj(cut({ health, metrics: m, slots, notes })))
}

const slim = (v: unknown) => {
  const n = obj(v)
  return { id: n.id, category: n.category, title: n.title, kind: n.kind, tags: n.tags, text: String(n.text ?? "").slice(0, 300), updated: n.updated, deleted: n.deleted }
}

const notesList: Run = async (a, { signal }) => {
  const q = new URLSearchParams({ limit: "20" })
  if (a.category) q.set("category", String(a.category))
  if (a.query) q.set("q", String(a.query))
  if (a.kind) q.set("kind", String(a.kind))
  if (a.tag) q.set("tag", String(a.tag))
  if (a.deleted) q.set("deleted", "1")
  const r = await http(`/notes/list?${q}`, undefined, signal)
  return r.ok ? { total: obj(r.data).total, notes: list(obj(r.data).notes).map(slim) } : bad(r)
}

const noteRead: Run = async (a, { signal }) => {
  const r = await http(`/notes/note?id=${encodeURIComponent(String(a.id ?? ""))}`, undefined, signal)
  return r.ok ? { ...obj(r.data), history: list(obj(r.data).history).slice(0, 8) } : bad(r)
}

const keep = (a: Obj, keys: string[]) => Object.fromEntries(keys.filter((k) => a[k] !== undefined).map((k) => [k, a[k]]))

const noteWrite = (path: string, keys: string[]): Run => async (a, { signal }) => {
  const r = await http(path, keep(a, keys), signal)
  if (!r.ok) return bad(r)
  const d = obj(r.data)
  return { id: obj(d.result).id || obj(list(d.results)[0]).id || a.id, ...d }
}

/* aliases: the Aliases tab's API; the server's validation decides */

const aliasSpec = (a: Obj) => keep(a, Object.keys(ALIAS))
const aliasPath = (name: string) => `/v1/lora/aliases/${encodeURIComponent(name)}`
const named = (a: Obj): a is Obj & { name: string } => typeof a.name === "string" && !!a.name

async function validateSpec(spec: Obj, creating: boolean, signal?: AbortSignal): Promise<Obj> {
  const r = await http("/v1/lora/aliases/validate", { ...spec, creating }, signal)
  return r.ok ? obj(r.data) : bad(r)
}

const listAdapters: Run = async (_a, { signal }) => {
  const r = await http("/v1/lora", undefined, signal)
  if (!r.ok) return bad(r)
  return { adapters: list(obj(r.data).adapters).map((v) => { const x = obj(v); return { id: x.id, about: x.about, targets: x.targets, rank: x.rank, status: x.status } }) }
}

const listAliases: Run = async (_a, { signal }) => {
  const r = await http("/v1/lora/aliases", undefined, signal)
  if (!r.ok) return bad(r)
  const d = obj(r.data)
  return {
    base: d.base, r_cap: d.r_cap,
    aliases: list(d.aliases).map((v) => {
      const x = obj(v)
      return { name: x.name, adapters: x.adapters || [], weights: x.weights || {}, status: x.status, hidden: !!x.hidden, served: !!x.served,
        prefill: x.prefill, looped: !!x.looped, protected: x.protected || "", instructions: x.instructions || "", skills: x.skills || [] }
    }),
  }
}

/** An existing name is checked as an edit, a new one as a create. */
const validateAlias: Run = async (a, { signal }) => {
  const spec = aliasSpec(a), r = await http("/v1/lora/aliases", undefined, signal)
  if (!r.ok) return bad(r)
  return validateSpec(spec, !list(obj(r.data).aliases).some((x) => obj(x).name === spec.name), signal)
}

const createAlias: Run = async (a, { signal }) => {
  const spec = aliasSpec(a), v = await validateSpec(spec, true, signal)
  if (v.http || !v.ok) return v
  const r = await http("/v1/lora/aliases", spec, signal)
  return r.ok ? { ok: true, ...obj(r.data) } : bad(r)
}

const updateAlias: Run = async (a, { signal }) => {
  if (!named(a)) return { error: "name is required" }
  const { name: _name, ...spec } = aliasSpec(a)
  const r = await http(aliasPath(a.name), spec, signal)
  return r.ok ? { ok: true, ...obj(r.data) } : bad(r)
}

const deleteAlias: Run = async (a, { signal, approve }) => {
  if (!named(a)) return { error: "name is required" }
  const path = `${aliasPath(a.name)}/delete`
  const what = `Delete alias ${a.name}. Requests that name it will stop working until another model alias is chosen.`
  if (!(await approve({ what, path, body: {} }))) return { declined: true, message: "declined by user" }
  const r = await http(path, {}, signal)
  return r.ok ? { ok: true, ...obj(r.data) } : bad(r)
}

async function oneReply(model: string, prompt: string, max_tokens: number, signal?: AbortSignal): Promise<Obj> {
  const r = await http("/v1/chat/completions", { model, stream: false, temperature: 0, max_tokens, reasoning_effort: "none", messages: [{ role: "user", content: prompt }] }, signal)
  if (!r.ok) return bad(r)
  const choice = obj(list(obj(r.data).choices)[0]), m = choice.message ?? choice.delta
  if (!isObj(m)) return { error: "the response has no reply message" }
  return { text: typeof m.content === "string" ? m.content : "", finish_reason: choice.finish_reason ?? null }
}

const testAlias: Run = async (a, { signal }) => {
  if (!named(a)) return { error: "name is required" }
  if (typeof a.prompt !== "string" || !a.prompt.trim()) return { error: "prompt is required" }
  const asked = a.max_tokens === undefined ? TEST_DEFAULT_TOKENS : (a.max_tokens as number)
  if (!Number.isInteger(asked) || asked < 1) return { error: `max_tokens: a whole number from 1 to ${TEST_MAX_TOKENS}` }
  const max = Math.min(TEST_MAX_TOKENS, asked)
  if (!a.compare_base) {
    const r = await oneReply(a.name, a.prompt, max, signal)
    return r.error || r.http ? r : { alias: a.name, ...r }
  }
  const registry = await http("/v1/lora/aliases", undefined, signal)
  if (!registry.ok) return bad(registry)
  const base = obj(registry.data).base
  if (!base) return { error: "the registry has no base alias to compare with" }
  const [here, there] = await Promise.all([oneReply(a.name, a.prompt, max, signal), oneReply(String(base), a.prompt, max, signal)])
  return { alias: { alias: a.name, ...here }, base: { alias: base, ...there } }
}

const suggestTestPrompts: Run = async (a, { signal }) => {
  const spec = aliasSpec(a)
  if (!spec.name && spec.adapters === undefined) return { error: "send name or adapters of the draft alias" }
  const r = await http("/v1/lora/aliases/test-prompts", { ...spec, n: 5 }, signal)
  return r.ok ? obj(r.data) : bad(r)
}

const listSkills: Run = async (_a, { signal }) => {
  const r = await http("/v1/skills", undefined, signal)
  if (!r.ok) return bad(r)
  return {
    skills: list(obj(r.data).skills).map((v) => {
      const x = obj(v)
      return { id: x.id, name: x.name, description: x.description || "", pack: x.pack || "", files: list(x.files).length, bytes: x.bytes || 0, update: !!obj(x.update).available, users: x.users || [] }
    }),
  }
}

const addSkill: Run = async (a, { signal }) => {
  if (typeof a.source !== "string" || !a.source.trim()) return { error: "source is required" }
  const body: Obj = { source: a.source }
  if (typeof a.skill === "string" && a.skill.trim()) body.skill = a.skill.trim()
  if (a.pick !== undefined) body.pick = a.pick
  const r = await http("/v1/skills", body, signal)
  return r.ok ? obj(r.data) : bad(r)
}

const searchSkills: Run = async (a, { signal }) => {
  if (typeof a.query !== "string" || !a.query.trim()) return { error: "query is required" }
  const q = new URLSearchParams({ q: a.query })
  if (a.limit !== undefined) q.set("limit", String(a.limit))
  const r = await http(`/v1/skills/search?${q}`, undefined, signal)
  return r.ok ? obj(r.data) : bad(r)
}

const changeSetting: Run = async (a, { signal, approve }) => {
  const setting = Object.hasOwn(SETTINGS, String(a.setting)) ? SETTINGS[String(a.setting)] : undefined
  if (!setting) return { error: "setting must be one of " + Object.keys(SETTINGS).join(", ") }
  let body: Obj
  try { body = setting.body(a.value) } catch (e) { return { error: (e as Error).message } }
  if (!(await approve({ what: setting.what(body), path: setting.path, body }))) return { rejected: true }
  const r = await http(setting.path, body, signal)
  return { ok: r.ok, http: r.status, ...obj(r.data) }
}

const RUN: Record<string, Run> = {
  get_stats: getStats, notes_list: notesList, note_read: noteRead,
  note_create: noteWrite("/notes/create", ["category", "title", "text", "kind", "tags"]),
  note_edit: noteWrite("/notes/edit", ["id", "title", "text", "kind", "category", "tags"]),
  note_delete: noteWrite("/notes/delete", ["id", "why"]),
  note_restore: noteWrite("/notes/restore", ["id"]),
  change_setting: changeSetting,
  list_adapters: listAdapters, list_aliases: listAliases, validate_alias: validateAlias, create_alias: createAlias,
  update_alias: updateAlias, delete_alias: deleteAlias, test_alias: testAlias, suggest_test_prompts: suggestTestPrompts,
  list_skills: listSkills, add_skill: addSkill, search_skills: searchSkills,
}

/** Runs one call. Every outcome, errors included, is the result the model reads. */
export async function runTool(name: string, raw: string, ctx: ToolContext): Promise<unknown> {
  let args: unknown
  try { args = raw.trim() ? JSON.parse(raw) : {} } catch { return { error: "arguments are not valid JSON" } }
  if (!isObj(args)) return { error: "arguments must be a JSON object" }
  if (!Object.hasOwn(RUN, name)) return { error: `unknown tool ${name}` }
  if (ctx.signal?.aborted) return { error: "stopped" }
  try {
    return await RUN[name](args, ctx)
  } catch (e) {
    return { error: (e as Error).name === "AbortError" ? "stopped" : (e as Error).message }
  }
}
