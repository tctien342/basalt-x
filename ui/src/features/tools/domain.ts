/** The server's own tools (`internal_*`), which it runs while a reply is written. Types and rules of the page, without React. */
import { diffLines, type Line } from "@/features/script/domain"

export type Kind = "sandbox" | "net" | "system"
export const ASYNC = { name: "Async", about: "For slow work, such as making a picture. A call that takes more than a few seconds becomes a job: the model goes on at once and gets the result when it is done. If the reply is over by then, the chat stays open and shows that the job runs." }
export type ParamType = "string" | "integer" | "number" | "boolean"
export interface Param { name: string; type: ParamType; about: string; required: boolean; choices: (string | number)[] | null }
export interface LastRun { at: number; ok: boolean; ms: number }
export interface Tool extends Partial<Record<Limit, number | null>> {
  name: string; label: string; about: string; kind: "builtin" | Kind
  available: boolean; /** Why it is not available. */ why: string | null
  /** Off: no alias has it. */ enabled: boolean
  /** What an alias that says nothing gets. */ default: boolean
  /** Where it is on now. */ aliases: string[]
  /** Sends text to a server outside the local network. */ leaves: boolean
  /* own tools only */
  description?: string; params?: Param[]; code?: string; rev?: number; updated?: number; last?: LastRun | null
  shared?: Shared; /** What it keeps between runs. */ state?: Held
  /** The variables it gets (Environment.tsx); the built-in working folder has some too. */ env?: string[]
  /** A slow call becomes a job that goes on beside the reply (serve/tool_jobs.py). */ async?: boolean
}
/** What a tool may do with the state that all tools share. */
export type Shared = "none" | "read" | "write"
export const SHARED: Record<Shared, { name: string; about: string }> = {
  none: { name: "Not used", about: "The tool has only its own state." },
  read: { name: "Reads it", about: "run() finds it in shared, a dict. A run that changes it fails." },
  write: { name: "Reads and changes it", about: "What run() puts into shared, every tool that uses it finds there." },
}
/** Where the shared state stands among the states of the tools: /v1/tools/shared/state, and /tools/shared on the page. */
export const ALL = "shared"
export interface Held { keys: number; bytes: number }
/** `cut`: too long to come along; it is asked for alone. */
export interface Entry { key: string; bytes: number; at: number; cut?: boolean; value?: unknown }
export interface StateData { entries: Entry[]; bytes: number; max_bytes: number }
/** What a try would have changed; a long value is the beginning of its JSON, with … behind it. */
export interface Kept { set: Record<string, unknown>; gone: string[] }
/** Whether tools of kind "system" can run, and as whom. */
export interface SystemState { ready: boolean; why: string | null; user: string; /** Why the sandbox with network cannot run, null when it can. */ net?: string | null }
/** Why code of this kind cannot run here, or "". */
export const whyNot = (kind: Kind | "none", s: SystemState): string => (kind === "system" && !s.ready ? s.why ?? "the server does not say why" : kind === "net" ? s.net ?? "" : "")
/** What a tool may set for its runs; null: no limit, as it is by default. `usual`: what holds instead where there is always one. */
export const LIMITS = {
  timeout_s: { name: "Time", unit: "seconds", short: "s", least: 1, whole: true },
  memory_mib: { name: "Memory", unit: "MiB", short: "MiB", least: 64, whole: true },
  cpus: { name: "Processors", unit: "threads", short: "threads", least: 0.1, whole: false },
  state_mib: { name: "State", unit: "MiB", short: "MiB of state", least: 1, whole: true, usual: 10 },
} as const
export type Limit = keyof typeof LIMITS
export const usual = (k: Limit): number | null => (k === "state_mib" ? LIMITS[k].usual : null)
const LIMIT_KEYS = Object.keys(LIMITS) as Limit[]
/** The most that the server lets a tool set. */
export type Limits = Partial<Record<Limit, number>>
export interface ToolsData { available: boolean; tools: Tool[]; limits?: Limits; system: SystemState; shared?: Held }
/** An earlier state of an own tool. `deleted`: the tool was taken away with this one. */
export interface Version extends Pick<Tool, "label" | "description" | "params" | "code" | "shared" | "env" | "async" | Limit> { rev: number; at: number; deleted?: boolean; kind: Kind }
export interface Tried { ok: boolean; result: unknown; stdout: string | null; error: string | null; line: number | null; ms: number; state?: Kept | null; shared?: Kept | null }
export interface Run { at: number; name: string; alias: string | null; args: Record<string, unknown>; ok: boolean; ms: number; result: string | null; error: string | null }

/** The built-in one whose commands get variables too. */
export const WORKSPACE = "workspace"
export const PREFIX = "internal_", OWN_MAX = 32, PARAMS_MAX = 12, LABEL_MAX = 60, DESCRIPTION_MAX = 1500
export const isOwn = (t: Tool): boolean => t.kind !== "builtin"
/** An alias has this one exactly when it has knowledge to look up in, so it has no switch. */
export const isByKnowledge = (t: Pick<Tool, "name">): boolean => t.name === "internal_search_knowledge"

export const KINDS: Record<Kind, { name: string; reach: (user: string) => string }> = {
  sandbox: { name: "Sandbox", reach: () => "Python on its own: no network and none of the machine's files." },
  net: { name: "Sandbox with network", reach: () => "None of the machine's files, but the internet and the local network." },
  system: { name: "System command line", reach: (user) => `Runs on the machine as the user ${user}: its programs, the network and every file that user may read.` },
}
/** Said wherever the sandbox with network is chosen. */
export const NET_WARNING = "It can reach the local network too: the router, other machines, and this server's own services, the engine without a key among them. What it reads on the web may talk the model into using that."
/** Said wherever a System tool is made. */
export const systemWarning = (user: string): string => `Anyone who can open this page can run commands on this machine as the low-privilege user ${user}.`
export const isKind = (x: unknown): x is Kind => typeof x === "string" && Object.hasOwn(KINDS, x)
export const HOW = "run() gets what the model filled in, by name. What it returns is the result; print() goes to the log. What it puts into state, a dict, it finds there the next time."
/** What the code finds where it runs, for the person and, longer, for the assistant. */
export const FINDS: Record<Kind, string> = {
  sandbox: "Has numpy, sympy and mpmath.",
  net: "sh(cmd) runs a command and gives out, err and code. It finds requests, numpy, fetch (a web page as text), curl, git, jq, node, bun and uv. Only /tmp can be written, and it is empty again the next time.",
  system: "sh(cmd) runs a command and gives out, err and code. It finds fetch (a web page as text), curl, git, jq, rg, ffmpeg, node, bun and uv.",
}
export const FINDS_ALL: Record<Kind, string> = {
  sandbox: "Python with its standard library, numpy, sympy and mpmath. No network, no files, no sh().",
  net: "Python with its standard library, numpy, sympy, mpmath, requests, httpx, bs4, lxml, trafilatura and yaml, the internet and the local network, none of the machine's files (only an empty /tmp that goes with the run), and sh(cmd, timeout=None) as in system. Programs: fetch URL (a web page as Markdown), curl, git, jq, rg, ffmpeg, node, npm, npx, bun, bunx, uv, uvx, and python.",
  system: "Python with its standard library and requests, httpx, bs4, lxml, trafilatura and yaml, the network, and sh(cmd, timeout=None): cmd is a list (use one whenever a parameter goes into it) or a line for bash; it returns an object with out, err and code and does not raise when a command fails, so check code. " +
    "Programs: fetch URL (a web page as Markdown; --raw for the page itself), curl, wget, git, jq, rg, ffmpeg, node, npm, npx, bun, bunx, uv, uvx, and python.",
}

/** How state works, for the assistant. */
export const STATE_HOW = "In run(), state is a dict of this tool's own and shared a dict of all tools together; shared is there only when the tool's field shared is read or write, and with read a run that changes it fails. Keys are texts, values JSON. Read with state.get(key), and change it in place, also inside a value. " +
  "Changes are kept only when the run ends well; of two runs at once, the later one wins, key by key. State stays over new versions and restarts. It is right for a cache, for what was seen last, and for counters; use the tool's own unless another tool needs the same. " +
  "It is one for all aliases and chats, so nothing that belongs to one chat or person goes in, and no password or key: whoever opens the page reads it. Take old entries out, it holds only so much (state_mib). A try starts with a copy and keeps nothing."

/* ---- the editor ---- */

/** A parameter while it is typed. `id` keeps its row, `choices` is the text of the field. */
export interface ParamDraft extends Omit<Param, "choices"> { id: number; choices: string }
/** `name` without the prefix. */
export interface ToolDraft { name: string; label: string; description: string; kind: Kind; params: ParamDraft[]; /** As typed; empty: none. */ limits: Record<Limit, string>; shared: Shared; /** The variables it gets, by name. */ env: string[]; async: boolean; code: string }

const eachLimit = <T,>(f: (k: Limit) => T) => Object.fromEntries(LIMIT_KEYS.map((k) => [k, f(k)])) as Record<Limit, T>
/** What is sent; a text that is no number stays one, for the server to refuse. */
export const limitsOf = (d: ToolDraft) => eachLimit((k) => { const text = d.limits[k].trim(); return !text ? usual(k) : Number.isFinite(Number(text)) ? Number(text) : text })
/** "30 s, 512 MiB", or "none". */
export const limitsText = (d: ToolDraft): string => LIMIT_KEYS.filter((k) => d.limits[k].trim()).map((k) => `${d.limits[k].trim()} ${LIMITS[k].short}`).join(", ") || "none"

let ids = 0
export const paramDraft = (p: Partial<Param> = {}): ParamDraft => ({ id: ++ids, name: p.name ?? "", type: p.type ?? "string", about: p.about ?? "", required: p.required ?? true, choices: (p.choices ?? []).join(", ") })
export const draftOf = (t?: Partial<Tool> | Version): ToolDraft => ({
  name: t && "name" in t && t.name ? t.name.replace(PREFIX, "") : "", label: t && "name" in t && t.label === t.name ? "" : t?.label ?? "", description: t?.description ?? "", kind: t?.kind && t.kind !== "builtin" ? t.kind : "sandbox",
  params: (t?.params ?? []).map(paramDraft), limits: eachLimit((k) => (t?.[k] === usual(k) ? "" : String(t?.[k] ?? ""))), shared: t?.shared ?? "none", env: t?.env ?? [], async: t?.async ?? false, code: t?.code ?? 'def run():\n    return "Hello"\n',
})
const typed = (type: ParamType, text: string): string | number => (type === "integer" || type === "number" ? Number(text) : text)
export const paramsOf = (d: ToolDraft): Param[] => d.params.map(({ id: _, choices, ...p }) => {
  const list = p.type === "boolean" ? [] : choices.split(",").map((c) => c.trim()).filter(Boolean)
  return { ...p, name: p.name.trim(), about: p.about.trim(), choices: list.length ? list.map((c) => typed(p.type, c)) : null }
})
/** What a save sends: the whole tool. `was`: the entry it was made from, whose switches stay. */
export const bodyOf = (d: ToolDraft, was?: Tool | null) => ({
  name: PREFIX + d.name.trim(), label: d.label.trim(), about: was?.about ?? "", kind: d.kind, description: d.description.trim(), params: paramsOf(d), code: d.code, shared: d.shared, env: d.env, async: d.async, ...limitsOf(d),
  enabled: was?.enabled ?? true, default: was?.default ?? false, ...(was?.rev === undefined ? {} : { rev: was.rev }),
})
/** What a try sends beside the arguments. `saved`: the tool whose state it begins with; none: an empty one. */
export const tryBody = (d: ToolDraft, saved?: Tool | null) => ({ ...(saved ? { name: saved.name } : {}), kind: d.kind, code: d.code, params: paramsOf(d), shared: d.shared, env: d.env, ...limitsOf(d) })
/** The code goes to the shared state, and the tool does not say so. */
export const lacksShared = (d: ToolDraft): boolean => d.shared === "none" && /\bshared\s*[[.]|\bin\s+shared\b/.test(d.code.replace(/#.*/g, ""))
export const LACKS_SHARED = "The code uses shared, which the tool does not have so far."
export const sameDraft = (a: ToolDraft, b: ToolDraft): boolean => JSON.stringify(bodyOf(a)) === JSON.stringify(bodyOf(b))
/** What the two switches of the list send. */
export const switchBody = (t: Tool, to: Partial<Pick<Tool, "enabled" | "default">>): Record<string, unknown> => ({ ...(isOwn(t) ? bodyOf(draftOf(t), t) : { enabled: t.enabled, default: t.default }), ...to })

export type Place = "name" | "description" | "code" | Limit | `param ${number}`
const PYTHON = new Set("and as assert async await break class continue def del elif else except finally for from global if import in is lambda nonlocal not or pass raise return try while with yield".split(" "))
/** Names a call has for itself. */
const RESERVED = ["id", "tool", "args"]
/** What is wrong with a draft, by its field, as the server sees it too (`serve/system_tools.py`). `taken`: the names of the other tools. */
export function problems(d: ToolDraft, taken: readonly string[], limits: Limits = {}): Partial<Record<Place, string>> {
  const out: Partial<Record<Place, string>> = {}, name = d.name.trim(), seen = new Set<string>()
  if (!/^[a-z][a-z0-9_]{1,30}$/.test(name)) out.name = "2 to 31 small letters, digits and _, with a letter first."
  else if (taken.includes(PREFIX + name) || taken.includes(name)) out.name = "There is a tool with this name already."
  if (!d.description.trim()) out.description = "The model needs to know what the tool does and when to use it."
  else if (d.description.trim().length > DESCRIPTION_MAX) out.description = `At most ${DESCRIPTION_MAX.toLocaleString("en")} characters.`
  for (const k of LIMIT_KEYS) {
    const text = d.limits[k].trim(), { least, whole } = LIMITS[k], most = limits[k]
    if (text && !((whole ? /^\d+$/ : /^\d*\.?\d+$/).test(text) && Number(text) >= least && Number(text) <= (most ?? Infinity))) out[k] = `${whole ? "A whole number" : "A number"} from ${least}${most ? ` to ${most.toLocaleString("en")}` : ""}, or empty.`
  }
  if (!/^def run\b/m.test(d.code)) out.code = "The code needs a function named run."
  for (const p of d.params) {
    const n = p.name.trim(), choices = p.choices.split(",").map((c) => c.trim()).filter(Boolean)
    const why = !/^[a-z_][a-z0-9_]{0,31}$/.test(n) ? "Small letters, digits and _, at most 32." : PYTHON.has(n) || RESERVED.includes(n) ? `Python or the server uses the name ${n} itself.` : seen.has(n) ? "There is a parameter with this name already."
      : p.type !== "boolean" && choices.some((c) => !fits(p.type, c)) ? `Each choice must be ${WANTS[p.type]}.` : ""
    seen.add(n)
    if (why) out[`param ${p.id}`] = why
  }
  return out
}

/* ---- the form that tries a tool ---- */

export const WANTS: Record<ParamType, string> = { string: "a text", integer: "a whole number", number: "a number", boolean: "yes or no" }
const fits = (type: ParamType, text: string): boolean => (type === "integer" ? /^[+-]?\d+$/.test(text) : type === "number" ? Number.isFinite(Number(text)) : true)
/** The arguments as they were typed, by the name of the parameter. An empty field of an optional one is left out. */
export function argsOf(params: readonly Param[], values: Record<string, string>): { args: Record<string, unknown>; errors: Record<string, string> } {
  const args: Record<string, unknown> = {}, errors: Record<string, string> = {}
  for (const p of params) {
    const text = values[p.name] ?? "", value = p.type === "string" ? text : text.trim()
    if (!value) { if (p.required) errors[p.name] = "Needed" ; continue }
    if (!fits(p.type, value)) errors[p.name] = `Must be ${WANTS[p.type]}`
    else args[p.name] = p.type === "boolean" ? value === "true" : typed(p.type, value)
  }
  return { args, errors }
}
/** Arguments back into the fields of the form. */
export const valuesOf = (args: Record<string, unknown>): Record<string, string> => Object.fromEntries(Object.entries(args).map(([k, v]) => [k, typeof v === "string" ? v : JSON.stringify(v)]))
export const resultText = (v: unknown): string => (typeof v === "string" ? v : v === null || v === undefined ? "" : JSON.stringify(v, null, 2))
/** The line of the code an error names. */
export const lineAt = (code: string, line: number | null): string => (line ? code.split("\n")[line - 1]?.trim() ?? "" : "")

/* ---- as the model has it ---- */

/** The line of a tool in the instructions of an alias that has it, as the server writes it (`serve/tool_prompt.py`). */
export function promptLine(d: ToolDraft): string {
  const said = paramsOf(d).map((p) => `${p.name}: ${p.type}${p.choices ? ` (${p.choices.join(", ")})` : ""}${p.required ? "" : ", optional"}${p.about ? `, ${p.about.replace(/\s+/g, " ")}` : ""}`).join("; ")
  return `- ${PREFIX}${d.name.trim()} (${said || "no args"}): ${d.description.trim()}`
}
/** A call as the model writes it, with what stands in the form of the try. */
export function exampleCall(d: ToolDraft, values: Record<string, string>): string {
  const params = paramsOf(d), { args } = argsOf(params, values)
  return JSON.stringify({ id: "a", tool: PREFIX + d.name.trim(), args: Object.fromEntries(params.filter((p) => p.name && (p.required || args[p.name] !== undefined)).map((p) => [p.name, args[p.name] ?? "…"])) })
}

/* ---- a draft that the assistant is still writing ---- */

/** The object in a JSON text that is not all there yet; null when nothing can be read of it. */
export function soFar(json: string): Record<string, unknown> | null {
  const open: string[] = []
  let inText = false
  for (let i = 0; i < json.length; i++) {
    const c = json[i]
    if (inText) { if (c === "\\") i++; else if (c === '"') inText = false }
    else if (c === '"') inText = true
    else if (c === "{" || c === "[") open.unshift(c === "{" ? "}" : "]")
    else if (c === "}" || c === "]") open.shift()
  }
  const end = open.join(""), text = json.replace(/\\(u[\da-f]{0,3})?$/i, "")
  // as it is, with the text closed, or without the name whose value has not begun
  for (const t of [text + end, `${text}"${end}`, text.replace(/,?\s*("[^"]*"?\s*:?\s*)?$/, "") + end]) {
    try { const got: unknown = JSON.parse(t); return got && typeof got === "object" && !Array.isArray(got) ? got as Record<string, unknown> : null } catch { /* the next one */ }
  }
  return null
}
export const isShared = (v: unknown): v is Shared => typeof v === "string" && Object.hasOwn(SHARED, v)
/** The draft with as much of a `tool_write` as has come. */
export function coming(d: ToolDraft, a: Record<string, unknown>): ToolDraft {
  const text = (k: string, was: string) => (typeof a[k] === "string" ? a[k] : was)
  const params = Array.isArray(a.params) ? (a.params as Partial<Param>[]).filter((p) => typeof p?.name === "string") : null
  return {
    ...d, name: text("name", d.name).replace(PREFIX, ""), label: text("label", d.label), description: text("description", d.description), code: text("code", ""), kind: isKind(a.kind) ? a.kind : d.kind, shared: isShared(a.shared) ? a.shared : d.shared,
    params: params?.map((p, i) => ({ ...paramDraft(), name: String(p.name), about: String(p.about ?? ""), required: p.required !== false, type: p.type && Object.hasOwn(WANTS, p.type) ? p.type : "string", choices: Array.isArray(p.choices) ? p.choices.join(", ") : "", id: -1 - i })) ?? d.params,
  }
}

/* ---- what differs between two states of a tool ---- */

const paramText = (p: Param) => `${p.name}: ${p.type}${p.required ? "" : ", optional"}${p.choices ? `, one of ${p.choices.join(", ")}` : ""}${p.about ? ` (${p.about})` : ""}`
export interface Difference { label: string; lines: Line[] }
/** Field by field, with the lines that went and came. */
export function differences(from: ToolDraft, to: ToolDraft): Difference[] {
  const text = (d: ToolDraft): [string, string][] => [["Display name", d.label.trim()], ["Kind", KINDS[d.kind].name], ["Description", d.description.trim()], ["Parameters", paramsOf(d).map(paramText).join("\n")], ["Shared state", SHARED[d.shared].name], ["Limits", limitsText(d)], [ASYNC.name, d.async ? "on" : "off"], ["Code", d.code]]
  const b = text(to)
  // an empty text is no line that went or came
  return text(from).flatMap(([label, was], i) => { const now = b[i][1]; return was === now ? [] : [{ label, lines: diffLines(was, now).filter((l) => !(l.mark === "-" && !was) && !(l.mark === "+" && !now)) }] })
}

/* ---- what tools keep ---- */

/** A line for each key that a try would have changed. */
export const keptText = (k: Kept | null | undefined): string => (k ? [...Object.entries(k.set).map(([key, v]) => `${key}: ${typeof v === "string" && v.endsWith("…") ? v : JSON.stringify(v)}`), ...k.gone.map((key) => `${key}: removed`)].join("\n") : "")
/** Python counts further than JavaScript: a longer whole number would come back rounded. */
export const isExact = (v: unknown): boolean => (typeof v === "number" ? !Number.isInteger(v) || Number.isSafeInteger(v) : v && typeof v === "object" ? Object.values(v).every(isExact) : true)
/** A value as it was typed, or what is wrong with it. */
export function jsonOf(text: string): { value: unknown } | { why: string } {
  let value: unknown
  try { value = JSON.parse(text) } catch { return { why: 'This is not JSON. A text stands in quotes: "like this".' } }
  return isExact(value) ? { value } : { why: "This page cannot save a whole number that long exactly. Put it in quotes, as a text." }
}
export const KEY_MAX = 200

/* ---- runs ---- */

/** A key that stays a run's own while newer ones come in on top: several may start in one moment. */
export const runKeys = (runs: readonly Run[]): string[] => {
  const seen = new Map<string, number>(), out: string[] = []
  for (let i = runs.length - 1; i >= 0; i--) { const id = `${runs[i].at} ${runs[i].name}`, n = seen.get(id) ?? 0; seen.set(id, n + 1); out[i] = `${id} ${n}` }
  return out
}
/** A list of texts that the server keeps as JSON text, as it does with all but numbers; what it cut short is no JSON any more and stays as it is. */
function listed(v: string): string[] | null {
  if (!v.startsWith("[")) return null
  try { const got: unknown = JSON.parse(v); return Array.isArray(got) && got.length && got.every((x) => typeof x === "string") ? got : null } catch { return null }
}
/** A value a model filled in; a list of texts as it reads, not as JSON. */
export const argText = (v: unknown): string => (typeof v === "string" ? ((l) => (l ? argText(l) : v))(listed(v)) : Array.isArray(v) && v.length && v.every((x) => typeof x === "string") ? v.map((x) => `“${x}”`).join(", ") : JSON.stringify(v))
export const argsText = (args: Record<string, unknown>): string => Object.entries(args).map(([k, v]) => `${k}: ${argText(v)}`).join(", ")

/* ---- on one alias ---- */

/** The alias's own word on a tool, only where it differs from the default. */
export type AliasTools = Record<string, boolean>
export const isOn = (t: Tool, own: AliasTools): boolean => t.available && t.enabled && (own[t.name] ?? t.default)
export const isChanged = (t: Tool, own: AliasTools): boolean => own[t.name] !== undefined && own[t.name] !== t.default
export function withTool(own: AliasTools, t: Tool, on: boolean): AliasTools {
  const { [t.name]: _, ...rest } = own
  return on === t.default ? rest : { ...rest, [t.name]: on }
}
