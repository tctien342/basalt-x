/** The server's own tools (`internal_*`), which it runs while a reply is written. Types and rules of the page, without React. */
import { diffLines, type Line } from "@/features/script/domain"

export type Kind = "sandbox" | "system"
export type ParamType = "string" | "integer" | "number" | "boolean"
export interface Param { name: string; type: ParamType; about: string; required: boolean; choices: (string | number)[] | null }
export interface LastRun { at: number; ok: boolean; ms: number }
export interface Tool {
  name: string; label: string; about: string; kind: "builtin" | Kind
  available: boolean; /** Why it is not available. */ why: string | null
  /** Off: no alias has it. */ enabled: boolean
  /** What an alias that says nothing gets. */ default: boolean
  /** Where it is on now. */ aliases: string[]
  /** Sends text to a server outside the local network. */ leaves: boolean
  /* own tools only */
  description?: string; params?: Param[]; code?: string; timeout_s?: number; rev?: number; updated?: number; last?: LastRun | null
}
/** Whether tools of kind "system" can run, and as whom. */
export interface SystemState { ready: boolean; why: string | null; user: string }
/** The longest run the server allows, in seconds; the sandbox may have a shorter one. */
export interface Limits { timeout_s?: number; sandbox_timeout_s?: number | null }
export interface ToolsData { available: boolean; tools: Tool[]; limits?: Limits; system: SystemState }
/** An earlier state of an own tool. `deleted`: the tool was taken away with this one. */
export interface Version extends Pick<Tool, "label" | "description" | "params" | "code" | "timeout_s"> { rev: number; at: number; deleted?: boolean; kind: Kind }
export interface Tried { ok: boolean; result: unknown; stdout: string | null; error: string | null; line: number | null; ms: number }
export interface Run { at: number; name: string; alias: string | null; args: Record<string, unknown>; ok: boolean; ms: number; result: string | null; error: string | null }

export const PREFIX = "internal_", OWN_MAX = 32, PARAMS_MAX = 12, LABEL_MAX = 60, DESCRIPTION_MAX = 1500
export const isOwn = (t: Tool): boolean => t.kind !== "builtin"

export const KINDS: Record<Kind, { name: string; reach: (user: string) => string }> = {
  sandbox: { name: "Sandbox", reach: () => "Python on its own: no network and none of the machine's files." },
  system: { name: "System command line", reach: (user) => `Runs on the machine as the user ${user}: its programs, the network and every file that user may read.` },
}
/** Said wherever a System tool is made. */
export const systemWarning = (user: string): string => `Anyone who can open this page can run commands on this machine as the low-privilege user ${user}.`
export const HOW: Record<Kind, string> = {
  sandbox: "run() gets the parameters by their names. What it returns, a text or anything JSON can hold, is the result; print() goes to the log.",
  system: "run() gets the parameters by their names. What it returns, a text or anything JSON can hold, is the result; print() goes to the log. sh(cmd, timeout=10) runs a command, given as a list or as a line for bash, and returns an object with out, err and code.",
}

/* ---- the editor ---- */

/** A parameter while it is typed. `id` keeps its row, `choices` is the text of the field. */
export interface ParamDraft extends Omit<Param, "choices"> { id: number; choices: string }
/** `name` without the prefix. */
export interface ToolDraft { name: string; label: string; description: string; kind: Kind; params: ParamDraft[]; timeout: string; code: string }

let ids = 0
export const paramDraft = (p: Partial<Param> = {}): ParamDraft => ({ id: ++ids, name: p.name ?? "", type: p.type ?? "string", about: p.about ?? "", required: p.required ?? true, choices: (p.choices ?? []).join(", ") })
export const draftOf = (t?: Partial<Tool> | Version): ToolDraft => ({
  name: t && "name" in t && t.name ? t.name.replace(PREFIX, "") : "", label: t && "name" in t && t.label === t.name ? "" : t?.label ?? "", description: t?.description ?? "", kind: t?.kind === "system" ? "system" : "sandbox",
  params: (t?.params ?? []).map(paramDraft), timeout: String(t?.timeout_s ?? 15), code: t?.code ?? 'def run():\n    return "Hello"\n',
})
const typed = (type: ParamType, text: string): string | number => (type === "integer" || type === "number" ? Number(text) : text)
export const paramsOf = (d: ToolDraft): Param[] => d.params.map(({ id: _, choices, ...p }) => {
  const list = p.type === "boolean" ? [] : choices.split(",").map((c) => c.trim()).filter(Boolean)
  return { ...p, name: p.name.trim(), about: p.about.trim(), choices: list.length ? list.map((c) => typed(p.type, c)) : null }
})
/** What a save sends: the whole tool. `was`: the entry it was made from, whose switches stay. */
export const bodyOf = (d: ToolDraft, was?: Tool | null) => ({
  name: PREFIX + d.name.trim(), label: d.label.trim(), about: was?.about ?? "", kind: d.kind, description: d.description.trim(), params: paramsOf(d), code: d.code, timeout_s: Number(d.timeout),
  enabled: was?.enabled ?? true, default: was?.default ?? false, ...(was?.rev === undefined ? {} : { rev: was.rev }),
})
export const sameDraft = (a: ToolDraft, b: ToolDraft): boolean => JSON.stringify(bodyOf(a)) === JSON.stringify(bodyOf(b))
/** What the two switches of the list send. */
export const switchBody = (t: Tool, to: Partial<Pick<Tool, "enabled" | "default">>): Record<string, unknown> => ({ ...(isOwn(t) ? bodyOf(draftOf(t), t) : { enabled: t.enabled, default: t.default }), ...to })

export type Place = "name" | "description" | "timeout" | "code" | `param ${number}`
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
  const most = (d.kind === "sandbox" ? limits.sandbox_timeout_s : null) ?? limits.timeout_s ?? Infinity, seconds = Number(d.timeout)
  if (!/^\d+$/.test(d.timeout) || !seconds || seconds > most) out.timeout = Number.isFinite(most) ? `Whole seconds, 1 to ${most}.` : "Whole seconds, 1 or more."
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

const WANTS: Record<ParamType, string> = { string: "a text", integer: "a whole number", number: "a number", boolean: "yes or no" }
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

/* ---- what differs between two states of a tool ---- */

const paramText = (p: Param) => `${p.name}: ${p.type}${p.required ? "" : ", optional"}${p.choices ? `, one of ${p.choices.join(", ")}` : ""}${p.about ? ` (${p.about})` : ""}`
export interface Difference { label: string; lines: Line[] }
/** Field by field, with the lines that went and came. */
export function differences(from: ToolDraft, to: ToolDraft): Difference[] {
  const text = (d: ToolDraft): [string, string][] => [["Display name", d.label.trim()], ["Kind", KINDS[d.kind].name], ["Description", d.description.trim()], ["Parameters", paramsOf(d).map(paramText).join("\n")], ["Time limit", `${d.timeout} s`], ["Code", d.code]]
  const b = text(to)
  // an empty text is no line that went or came
  return text(from).flatMap(([label, was], i) => { const now = b[i][1]; return was === now ? [] : [{ label, lines: diffLines(was, now).filter((l) => !(l.mark === "-" && !was) && !(l.mark === "+" && !now)) }] })
}

/* ---- runs ---- */

/** A key that stays a run's own while newer ones come in on top: several may start in one moment. */
export const runKeys = (runs: readonly Run[]): string[] => {
  const seen = new Map<string, number>(), out: string[] = []
  for (let i = runs.length - 1; i >= 0; i--) { const id = `${runs[i].at} ${runs[i].name}`, n = seen.get(id) ?? 0; seen.set(id, n + 1); out[i] = `${id} ${n}` }
  return out
}
export const argsText = (args: Record<string, unknown>): string => Object.entries(args).map(([k, v]) => `${k}: ${typeof v === "string" ? v : JSON.stringify(v)}`).join(", ")

/* ---- on one alias ---- */

/** The alias's own word on a tool, only where it differs from the default. */
export type AliasTools = Record<string, boolean>
export const isOn = (t: Tool, own: AliasTools): boolean => t.available && t.enabled && (own[t.name] ?? t.default)
export const isChanged = (t: Tool, own: AliasTools): boolean => own[t.name] !== undefined && own[t.name] !== t.default
export function withTool(own: AliasTools, t: Tool, on: boolean): AliasTools {
  const { [t.name]: _, ...rest } = own
  return on === t.default ? rest : { ...rest, [t.name]: on }
}
