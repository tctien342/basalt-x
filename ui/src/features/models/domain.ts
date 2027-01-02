/** Aliases, adapters and skills as the page reads and writes them. No React here. */
import { ApiError } from "@/api/client"
import type { Limit } from "@/components/ui/failure"
import { looksOf, type Look, type Named } from "@/lib/avatar"
import { finder, type Texts } from "@/lib/find"
import { familyStem, isNum } from "@/lib/format"
import type { Auto } from "@/features/thinking/modes"
import type { AliasTools } from "@/features/tools/domain"
import { contextWords, type Context, type ContextChoices } from "./context"

export const errorText = (e: unknown): string => (e instanceof Error ? e.message : String(e))
export const isMissing = (e: unknown): boolean => e instanceof ApiError && e.status === 404

/* ---- what the server sends (serve/engine/lora_library.py, serve/api/skills.py) ---- */

export interface AliasRow {
  name: string
  adapters: string[]
  /** The weights the alias names itself; `effective` also has the adapters' defaults. */
  weights: Record<string, number>
  effective?: Record<string, number>
  display: string
  purpose: string
  about: string
  instructions: string
  skills: (string | { id: string; force?: boolean })[]
  /** False when its requests get neither the owner's preferences nor the saved notes. */
  notes?: boolean
  /** The notes it has for itself and the other aliases with the same name; empty for the shared ones. */
  note_space?: string
  /** The avatar that was picked for it (`lib/avatar.ts`), empty when it follows from the name; absent on an older server. */
  avatar?: string
  /** The sources it looks things up in; absent on an older server. */
  knowledge?: string[]
  /** The server's tools it has other than by default; absent on an older server. */
  tools?: AliasTools
  status: string
  /** Left out of the model list. */
  hidden?: boolean
  /** false, true (the passes of the setting `loop-depth`) or the passes it names (2 or 3). */
  looped: boolean | number
  routing_mode: string
  served: boolean
  /** Sampling a request of this alias uses when it names none. */
  defaults?: Defaults
  /** Set on an alias "Auto generate" made. */
  generated?: { at: string; why: string; request: string } | null
  /** Why it cannot be changed, or null. */
  protected: string | null
  /** Why its chat template is not used now and the original is, when that is so. */
  chat_template_problem?: string | null
  /* only on an alias that is, or was, active for more than one model */
  /** The model it was made for. */
  home?: string
  /** The models it is active for, its home first. */
  models?: string[]
  /** The engine settings among `defaults` that the engine in use does not have. */
  lacks?: string[]
  /** What else the model does not have: it stays in the alias and is not served. `order` names all its adapters. */
  kept?: { order: string[]; adapters: string[]; weights: Record<string, number>; packs?: string[] }
}
export interface Model { id: string; title: string }
/** A model that is not in use, with its aliases, except those that are active for the one in use. */
export interface OtherModel extends Model { base: string | null; aliases: AliasRow[]; /** Its registry could not be read. */ error?: string }
export interface AliasesData { /** The model in use, and the others; absent on a server that has one. */ model?: Model; others?: OtherModel[]; aliases: AliasRow[]; base: string | null; r_cap?: number; arena?: { dev: number; total_mib: number; free_mib?: number | null }[]; /** The engine has quality modes. */ modes?: boolean; /** The engine has 2-bit copies of the experts (`missed_q2`, `prompt_mode`). */ missed_q2?: boolean; /** how many times the model's file holds its repeated layers, a model that has some */ layer_runs?: number; /** A chat can change its thinking level without being read again (an alias's `thinking_switch`). */ thinking_switch?: boolean; /** The parts of the model an alias can be held to (serve/expert_modes.py). */ expert_modes?: ExpertModeRow[]; /** What the engine can do for an alias's context size; absent on an older server. */ context_choices?: ContextChoices; /** The engine's loop guard now; absent on an older server. */ loop_guard?: LoopGuardMode; /** The passes an alias can name (`min` to `most`), those the engine runs with and those of the setting; absent without a loop file. */ loop?: { min: number; most: number; runs: number; default: number } }
/** The bounds of `auto-<least>-<most>`, whose number of experts follows the reply (serve/expert_modes.py); null for any other mode. */
export function keepBounds(mode: string): [number, number] | null {
  const m = /^auto-(\d{3})-(\d{3})$/.exec(mode)
  return m ? [Number(m[1]), Number(m[2])] : null
}
/** The row of the server's list that a mode belongs to: every pair of bounds shares one. */
export const modeRow = (modes: ExpertModeRow[] | undefined, mode: string) => modes?.find((m) => m.id === mode || (keepBounds(mode) && keepBounds(m.id)))
/** Which tokens may use the 2-bit copy of an expert that no card holds and that weighs little. */
export type MissedQ2 = "off" | "drafts" | "all"
/** How far an expert on a card is preferred (`expert_prior`; serve/engine/flags.py). */
export type Prior = "off" | "light" | "medium" | "strong"
/** What an alias sets for the requests that say nothing; `thinking_template` may be a list, `thinking_modes` is one, `auto_thinking` and `context` are objects. */
export type Defaults = Record<string, number | string | string[] | Auto | Context>
/** An alias's defaults that the form has a control for. */
export const MODEL_DEFAULTS = ["context", "quality_mode", "expert_mode", "expert_reads", "adaptive_k", "expert_prior", "missed_q2", "prompt_mode", "layer_runs", "thinking_template", "thinking_switch", "thinking_modes", "auto_thinking", "reasoning_effort", "max_tool_calls", "loop_guard", "chat_template"]
/** What the engine does with a reply that repeats itself, from the least to the most (Engine, Settings, Loop guard). An alias can only lower it. */
export const LOOP_GUARD = { off: "Off", observe: "Watch only", full: "Full" } as const
export type LoopGuardMode = keyof typeof LOOP_GUARD
const GUARD_ORDER = Object.keys(LOOP_GUARD)
/** The mode an alias's replies run in: its own, or the engine's where that is lower. */
export const guardOf = (own: LoopGuardMode | undefined, engine: LoopGuardMode): LoopGuardMode => (own && GUARD_ORDER.indexOf(own) < GUARD_ORDER.indexOf(engine) ? own : engine)
/** Calls of the server's own tools in one reply (serve/mini_batch.py MAX_BATCHES). */
export const TOOL_CALLS = 16
export interface ExpertModeRow { id: string; name: string; about: string; source: string; kept: number; of: number; fewest: number; most: number }

export interface Adapter {
  id: string
  status: string
  kind: string
  about: string
  source: { type?: string | null; repo?: string | null; subfolder?: string; job?: string; version?: number }
  targets: string
  /** `targets` in words: "attention, GDN; 48 layers; rank 16". */
  changes?: string
  engine_bytes: number | null
  revision: string
  rank: number | null
  license?: string
  /** What an alias uses when it names no weight; null for ucen. */
  strength?: number | null
  seated?: boolean
  /** How its tables are stored on the cards (16 or 8); null for ucen. */
  bits?: number | null
  /** Whether that can be changed. */
  bits_choice?: boolean
  /** What the converter says 8-bit loses (relative), once it was converted. */
  q8_error?: { median: number; max: number; bytes16?: number; bytes8?: number } | null
  /** Why the last change of bits failed. */
  bits_error?: string | null
  /** The other choice's table size; an estimate until it was converted once. */
  table_bytes_other?: number | null
  engine: { state: string; vram_bytes: number | null; table_bytes: number | null; pinned: boolean; last_used: number | null }
  /** The aliases that repeated themselves since the server started, at the strength they have now. */ loops?: { alias: string; replies: number; loops: number }[]
  aliases: string[]
  update: { available: boolean; latest: string | null; error: string | null }
}
export interface Operation { id: number; kind: string; adapter: string; state: string; step: string; steps: string[]; error: string | null; finished: string | null }
export interface AdaptersData {
  adapters: Adapter[]; operation: Operation | null; engine_up: boolean; checked_at: string | null; seats?: { total: number | null; used: number | null }
  /** Ids whose about text is being written; null or absent: this server writes none. */
  describing?: string[] | null
  describe_errors?: Record<string, string>
}

/** The "Auto generate" job (serve/engine/lora_writer.py). */
export interface AutoJob {
  id: string; state: "running" | "done" | "failed"; step: string; steps: string[]; error: string | null; description: string
  alias: string | null; why: string; warnings: string[]; tests: { prompt: string; reply: string }[]
}
export const MAX_DESCRIPTION = 2000
export const MAX_ABOUT = 500

export interface Skill {
  id: string
  name?: string
  description?: string
  /** `own`: made or copied here, so it can be changed. */
  source?: { commit?: string; url?: string; own?: boolean }
  /** Own skills: the version, where the scripts run and their limits (null: none). */
  rev?: number
  run?: "none" | "sandbox" | "net" | "system"
  timeout_s?: number | null
  memory_mib?: number | null
  cpus?: number | null
  /** A slow command becomes a job (features/tools/domain.ts, ASYNC). */
  async?: boolean
  files?: { path: string; size: number }[]
  pack?: string
  bytes?: number
  skill_md_bytes?: number
  /** Of SKILL.md: what "Always load" adds to every request. */
  tokens?: number | null
  sub_skills?: unknown[]
  update?: { available?: boolean; checked_at?: string | null; error?: string | null; limit?: Limit }
  users?: string[]
}
/** `kinds`: why a way of running cannot be used here, null when it can; `user`: whom "system" runs as. */
export interface SkillsData { skills: Skill[]; kinds?: { sandbox: string | null; net?: string | null; system: string | null }; user?: string }

/* ---- the alias list ---- */

export interface Group { title: string; rows: AliasRow[] }

const served = (a: AliasRow) => a.status === "live" || a.status === "testing"

/** By what the operator can do with them; inside a group the registry's order stays. */
export function groupAliases(rows: AliasRow[]): { groups: Group[]; off: AliasRow[] } {
  const on = rows.filter(served), own = on.filter((a) => !a.protected)
  const groups = [
    { title: "Mixes", rows: own.filter((a) => a.routing_mode !== "harness" && a.routing_mode !== "specialist") },
    { title: "Coding agents", rows: own.filter((a) => a.routing_mode === "harness") },
    { title: "Specialists", rows: own.filter((a) => a.routing_mode === "specialist") },
    { title: "Built in, cannot be changed", rows: on.filter((a) => a.protected) },
  ].filter((g) => g.rows.length)
  return { groups, off: rows.filter((a) => !served(a)) }
}

/** The aliases in the order of the model list, which has only the first ones of these, so that an alias looks the same there (`modelLooks` in the chat). */
export function inListOrder(data: Pick<AliasesData, "aliases" | "base">): AliasRow[] {
  const place = (a: AliasRow) => (a.name === data.base ? 0 : a.status === "live" && a.served && !a.hidden ? 1 : 2)
  return [0, 1, 2].flatMap((p) => data.aliases.filter((a) => place(a) === p))
}
export const aliasLooks = (data: AliasesData): Map<string, Look> => looksOf(inListOrder(data))
/** The same rows with a draft in them: a new alias stands at the end. */
export function withDraft(data: AliasesData, d: Pick<Draft, "name" | "avatar">): Named[] {
  const rows: Named[] = inListOrder(data), mine = { name: d.name.trim(), avatar: d.avatar }
  return rows.some((r) => r.name === mine.name) ? rows.map((r) => (r.name === mine.name ? mine : r)) : [...rows, mine]
}

export function matches(a: AliasRow, query: string): boolean {
  return finder(query)([a.name, a.display, a.purpose, a.about, ...a.adapters, ...a.skills.map((s) => (typeof s === "string" ? s : s.id))])
}

/** "qwen4-35b-" of the base "qwen4-35b-base": repeated on nearly every id, so it is shown quietly. */
export function splitName(name: string, base: string | null | undefined): [string, string] {
  const stem = familyStem(base)
  return stem && name.startsWith(stem) && name.length > stem.length ? [stem, name.slice(stem.length)] : ["", name]
}

/** The display name when it says more than the model's own name with a suffix. */
export function ownDisplay(a: AliasRow, rows: AliasRow[], base: string | null | undefined): string {
  const family = rows.find((r) => r.name === base)?.display
  return !a.display || a.display === a.name || (family && a.display.startsWith(family)) ? "" : a.display
}

export function protectedSentence(reason: string): string {
  return `This is ${reason.startsWith("the ") || reason.startsWith("a ") ? reason : `a ${reason}`}, so it cannot be changed or deleted.`
}

/* ---- aliases of several models ---- */

/** Two models may have an alias of one name, so the address of another model's names the model. */
export const aliasPath = (name: string, model?: string): string => `/models/aliases/${encodeURIComponent(name)}${model ? `?model=${encodeURIComponent(model)}` : ""}`
/** Alias `name` of model `home` (of any, without it), and under `away` its model when that one is not in use and the alias is not active for the one that is. */
export function findAlias(data: AliasesData, name: string, home?: string): { row?: AliasRow; away?: OtherModel } {
  const own = data.aliases.find((a) => a.name === name && (!home || !data.model || (a.home ?? data.model.id) === home))
  if (own) return { row: own }
  const away = data.others?.find((o) => (!home || o.id === home) && o.aliases.some((a) => a.name === name))
  return { row: away?.aliases.find((a) => a.name === name), away }
}
/** What the form reads for an alias of a model that is not in use: that model's aliases, and nothing of what only its engine could say. */
export const awayData = (data: AliasesData, other: OtherModel): AliasesData =>
  ({ model: data.model, others: data.others, aliases: other.aliases, base: other.base, r_cap: data.r_cap, thinking_switch: true, loop_guard: data.loop_guard ?? "full" })
export const modelTitle = (data: AliasesData, id: string | undefined): string => [data.model, ...(data.others ?? [])].find((m) => m?.id === id)?.title ?? id ?? ""
export const inWords = (names: readonly string[]): string => (names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names.at(-1)}` : names[0] ?? "")

/** The settings that depend on the engine in use, as the form calls them. */
const ENGINE_SETTINGS: Record<string, [string, (v: never) => string]> = {
  context: ["Context size", (v: Context) => contextWords(v)],
  expert_mode: ["Experts", (v: string) => { const b = keepBounds(v); return b ? `${b[0]} to ${b[1]}, chosen for each message` : v }],
  expert_reads: ["Read the prompt with all experts", () => "On"],
  adaptive_k: ["Experts for each word", (v: string | number) => (typeof v === "string" ? v.charAt(0).toUpperCase() + v.slice(1) : `As needed, at most ${v}`)],
  quality_mode: ["Quality mode", (v: string) => v.charAt(0).toUpperCase() + v.slice(1)],
  expert_prior: ["Prefer experts on the cards", (v: string) => v.charAt(0).toUpperCase() + v.slice(1)],
  missed_q2: ["2-bit copies while writing", (v: string) => (v === "all" ? "All tokens" : v === "drafts" ? "Drafted tokens only" : "Off")],
  prompt_mode: ["2-bit copies while reading a prompt", (v: string) => (v === "performance" ? "On" : "Off")],
  layer_runs: ["Passes of the model's loop", (v: number) => String(v)],
}
export interface Setting { label: string; value: string }
/** Those of them that an alias names, in words; with `only`, of these. */
export const engineSettings = (defaults: Defaults, looped: boolean | number, only?: readonly string[]): Setting[] => [
  ...Object.entries(ENGINE_SETTINGS).flatMap(([key, [label, say]]) => (defaults[key] === undefined || (only && !only.includes(key)) ? [] : [{ label, value: say(defaults[key] as never) }])),
  ...(looped ? [{ label: "Also serve a looped form", value: typeof looped === "number" ? `${looped} passes` : "On" }] : []),
]

/* ---- the alias form ---- */

export const MAX_INSTRUCTIONS = 8000
export const MAX_WEIGHT = 4
/** The server refuses more SKILL.md text than this in "always load". */
export const MAX_FORCED_BYTES = 48 * 1024

/** Each adapter's default strength, as far as the library has been read. */
export const defaultStrengths = (adapters: Adapter[] | undefined): Record<string, number> =>
  Object.fromEntries((adapters ?? []).flatMap((a) => (isNum(a.strength) ? [[a.id, a.strength]] : [])))
/** What an alias row runs an adapter at, when that is worth showing: not 1, or said by the alias itself. */
export function shownWeight(a: AliasRow, id: string): number | undefined {
  const w = a.effective?.[id] ?? a.weights[id]
  return w !== undefined && (w !== 1 || a.weights[id] !== undefined) ? w : undefined
}
export const clampWeight = (v: number): number => (Number.isFinite(v) ? Math.min(MAX_WEIGHT, Math.max(0, Math.round(v * 1000) / 1000)) : 1)
export const weightText = (w: number): string => String(Number(w.toFixed(3)))

export interface AttachedSkill { id: string; force: boolean }
export interface Draft {
  name: string; display: string; purpose: string; about: string; instructions: string
  status: "live" | "testing"; looped: boolean | number; notes: boolean
  adapters: string[]; weights: Record<string, number>; skills: AttachedSkill[]
  /** What a request that names none gets: sampling, effort and the quality mode. */
  defaults: Defaults
  /** Undefined until there is something to say: an older server does not know the field. */
  tools?: AliasTools
  /** Likewise. */
  note_space?: string
  /** Likewise. */
  avatar?: string
  /** Likewise. The packs are not here: they are saved apart (`/v1/ple`). */
  knowledge?: string[]
}

export function draftOf(a?: AliasRow): Draft {
  return {
    name: a?.name ?? "", display: a?.display ?? "", purpose: a?.purpose ?? "", about: a?.about ?? "", instructions: a?.instructions ?? "",
    status: a?.status === "testing" ? "testing" : "live", looped: a?.looped || false, notes: a?.notes !== false,
    adapters: [...(a?.kept?.order ?? a?.adapters ?? [])], weights: { ...a?.kept?.weights, ...a?.weights }, defaults: { ...(a?.defaults ?? {}) },
    skills: (a?.skills ?? []).map((s) => (typeof s === "string" ? { id: s, force: false } : { id: s.id, force: s.force === true })),
    ...(a?.tools ? { tools: a.tools } : {}), ...(a?.note_space !== undefined ? { note_space: a.note_space } : {}), ...(a?.avatar !== undefined ? { avatar: a.avatar } : {}), ...(a?.knowledge ? { knowledge: [...a.knowledge] } : {}),
  }
}

/** The name, with a number behind it when it is taken. */
function free(name: string, taken: readonly string[]): string {
  for (let i = 2, one = name; ; one = `${name}${i++}`) if (!taken.includes(one)) return one
}
/** A new alias starting from another one, without what the model in use does not have. */
export const copyOf = (a: AliasRow, taken: readonly string[]): Draft => ({ ...draftOf({ ...a, kept: undefined, defaults: Object.fromEntries(Object.entries(a.defaults ?? {}).filter(([k]) => !a.lacks?.includes(k))) }), name: free(`${a.name}-copy`, taken), display: "", status: "live", ...(a.avatar !== undefined ? { avatar: "" } : {}) })
/** The page of a new alias that starts with one adapter in it. */
export const newAliasWith = (adapter: string): string => `/models/aliases/new?adapter=${encodeURIComponent(adapter)}`
/** That start: named after the adapter, and in testing as long as the adapter is. */
export const draftWith = (adapter: string, data: AliasesData, adapters: readonly Adapter[] | undefined): Draft => ({
  ...draftOf(), name: free(familyStem(data.base) + adapter, data.aliases.map((a) => a.name)), adapters: [adapter],
  status: adapters?.find((a) => a.id === adapter)?.status === "testing" ? "testing" : "live",
})

/** What a save sends: trimmed text, strengths only where they differ from the adapter's default ({} clears them). An adapter
 *  whose default is not known keeps what the draft names. */
export function draftBody(d: Draft, defaults: Record<string, number> = {}) {
  const weights: Record<string, number> = {}
  for (const id of d.adapters) if (isNum(d.weights[id]) && d.weights[id] !== defaults[id]) weights[id] = d.weights[id]
  return {
    name: d.name.trim(), display: d.display.trim(), purpose: d.purpose.trim(), about: d.about.trim(), instructions: d.instructions.trim(),
    status: d.status, looped: d.status === "live" && d.looped, notes: d.notes, ...(d.note_space !== undefined ? { note_space: d.note_space.trim().toLowerCase() } : {}), ...(d.avatar !== undefined ? { avatar: d.avatar } : {}),
    adapters: d.adapters, weights, defaults: d.defaults,
    skills: d.skills.map((s) => (s.force ? { id: s.id, force: true } : s.id)),
    ...(d.knowledge ? { knowledge: [...d.knowledge].sort() } : {}),
    // in one order, so that a switch turned there and back is no change
    ...(d.tools ? { tools: Object.fromEntries(Object.entries(d.tools).sort(([a], [b]) => (a < b ? -1 : 1))) } : {}),
  }
}
export const sameDraft = (a: Draft, b: Draft, defaults?: Record<string, number>): boolean => JSON.stringify(draftBody(a, defaults)) === JSON.stringify(draftBody(b, defaults))

export type Section = "basics" | "model" | "context" | "adapters" | "instructions" | "skills" | "knowledge" | "notes" | "tools" | "other"

/** Where in the form a server message belongs. */
export function sectionOf(message: string): Section {
  if (/^(name|display|purpose|about|status|avatar)\b/.test(message)) return "basics"
  if (/^(defaults\.)?max_tool_calls\b/.test(message)) return "tools"
  if (/^(defaults\.)?context\b/.test(message)) return "context"
  if (/^(looped|defaults|quality_mode|expert_mode|expert_reads|adaptive_k|expert_prior|missed_q2|prompt_mode|layer_runs|thinking_template|thinking_switch|thinking_modes|auto_thinking|reasoning_effort|loop_guard|chat_template)\b/.test(message)) return "model"
  if (/^(notes|note_space)\b/.test(message)) return "notes"
  if (/^(adapter|weights|at most one|packed rank|the stack|the engine reports no LoRA arena)/.test(message)) return "adapters"
  if (message.startsWith("instructions")) return "instructions"
  if (message.startsWith("skills")) return "skills"
  if (message.startsWith("knowledge")) return "knowledge"
  if (message.startsWith("tools")) return "tools"
  return "other"
}

const FIELDS: Record<Exclude<Section, "other">, readonly string[]> = {
  basics: ["name", "display", "purpose", "about", "status", "avatar"], model: ["defaults", "looped"], context: ["context"], adapters: ["adapters", "weights"],
  instructions: ["instructions"], skills: ["skills"], knowledge: ["knowledge"], notes: ["notes", "note_space"], tools: ["tools", "max_tool_calls"],
}
/** The parts of the form that a save would change. */
export function changedSections(a: Draft, b: Draft, defaults?: Record<string, number>): Set<Section> {
  // one of the defaults is set among the tools, one in a part of its own
  const parts = (d: Draft): Record<string, unknown> => { const body = draftBody(d, defaults) as Record<string, unknown>, { max_tool_calls, context, ...rest } = (body.defaults ?? {}) as Defaults; return { ...body, defaults: rest, max_tool_calls, context } }
  const x = parts(a), y = parts(b)
  return new Set((Object.keys(FIELDS) as (keyof typeof FIELDS)[]).filter((k) => FIELDS[k].some((f) => JSON.stringify(x[f]) !== JSON.stringify(y[f]))))
}

/** What this form can tell before the server does. */
export function localChecks(d: Draft, isNew: boolean): string[] {
  const name = d.name.trim()
  if (!isNew || !name) return []
  if (name === "new") return ['name: "new" is the address of this form; pick another']
  return /^[A-Za-z0-9._-]+$/.test(name) ? [] : ['name: letters, digits, "-", "_" or "."']
}

/* ---- adapters ---- */

export const inUse = (a: Adapter): boolean => a.status === "live" || a.status === "testing"
/** Those of an alias's adapters that are still marked testing. */
export const testingAmong = (ids: readonly string[], adapters: readonly Adapter[] | undefined): string[] =>
  ids.filter((id) => adapters?.some((a) => a.id === id && a.kind === "lora" && a.status === "testing"))
/** An adapter's own testing aliases: they name no other lora adapter, so making one live publishes nothing else. */
export const ownTestingAliases = (id: string, aliases: readonly AliasRow[] | undefined, adapters: readonly Adapter[] | undefined): string[] =>
  (aliases ?? []).filter((x) => x.status === "testing" && x.adapters.includes(id) && x.adapters.every((o) => o === id || !adapters?.some((a) => a.id === o && a.kind === "lora"))).map((x) => x.name)
/** What to offer when adapters are marked live: their own testing aliases, ticked where an adapter has exactly one. */
export function liveOffers(ids: readonly string[], aliases: readonly AliasRow[] | undefined, adapters: readonly Adapter[] | undefined): { names: string[]; picked: string[] } {
  const own = ids.map((id) => ownTestingAliases(id, aliases, adapters))
  return { names: [...new Set(own.flat())], picked: [...new Set(own.filter((x) => x.length === 1).flat())] }
}
/** Served lora adapters that lack a description. */
export const undescribed = (adapters: readonly Adapter[]): Adapter[] => adapters.filter((a) => a.kind === "lora" && inUse(a) && !a.about)
/** An adapter is offered through its aliases: hidden while it has some and none of them is live. (The registry's own status stays
 *  "testing" from the day it was added.) */
export const isHidden = (a: Adapter, aliases: readonly AliasRow[] | undefined): boolean => {
  const mine = aliases?.filter((x) => a.aliases.includes(x.name)) ?? []
  return mine.length > 0 && !mine.some((x) => x.status === "live")
}
export const tableBytes = (a: Adapter): number | null => a.engine_bytes ?? a.engine.table_bytes
export type Bits = "16" | "8"
export const bitsOf = (a: Adapter): Bits => (a.bits === 8 ? "8" : "16")
/** What the tables take on card 0, which holds all of them, at each choice. Exact once the adapter was converted; before that the
 *  size it does not have is estimated: a value goes from 2 bytes to 1, and each block of 32 inputs and each output row gets a scale.
 *  (The engine's own table_bytes counts both cards, so it is not comparable.) Null when it cannot be changed or is unknown. */
export function bitsSizes(a: Adapter): { 16: number; 8: number; exact: boolean } | null {
  const q = a.q8_error, now = a.engine_bytes
  if (!a.bits_choice) return null
  if (q?.bytes16 && q.bytes8) return { 16: q.bytes16, 8: q.bytes8, exact: true }
  if (!now || !a.rank) return null
  const part = 0.52 + 1 / a.rank
  return bitsOf(a) === "8" ? { 16: now / part, 8: now, exact: false } : { 16: now, 8: now * part, exact: false }
}
/** What the loaded adapters take of the memory set aside on card 0, which holds all their tables. `over`: they take more, from the experts' places. */
export function roomOf(adapters: readonly Adapter[], arena: AliasesData["arena"]): { parts: { id: string; bytes: number }[]; total: number; free: number; over: number } | null {
  const card = arena?.find((a) => a.dev === 0)
  if (!card) return null
  const parts = adapters.flatMap((a) => (a.kind === "lora" && a.engine.state === "loaded" && tableBytes(a) ? [{ id: a.id, bytes: tableBytes(a)! }] : [])).sort((a, b) => b.bytes - a.bytes)
  const total = card.total_mib * 1048576, used = parts.reduce((n, p) => n + p.bytes, 0), free = typeof card.free_mib === "number" ? card.free_mib * 1048576 : Math.max(0, total - used)
  return { parts, total, free, over: Math.max(0, used - total) }
}
export const percentText = (v: number): string => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)} %`
export const shortRev = (rev: string | null | undefined): string => (rev ? rev.slice(0, 8) : "–")

/** "k_proj×10, lm_head×1" as the parts of the model it changes. */
export function targetsSummary(targets: string): string {
  if (!targets) return ""
  if (targets === "residual direction") return "residual direction"
  const t = targets.toLowerCase()
  const parts = [
    [/(^|[ ,])experts\./, "routed experts"], [/shared_expert/, "shared experts"], [/(q|k|v|o)_proj|in_proj|out_proj|q\/k\/v\/o/, "attention"], [/lm_head/, "output head"],
  ] as const
  return parts.filter(([re]) => re.test(t)).map(([, word]) => word).join(", ") || targets
}

export interface AdapterState { word: string; tone: "neutral" | "ok" | "warn" | "err" }

export function adapterState(a: Adapter): AdapterState {
  if (!inUse(a)) return { word: a.status === "rejected" ? "Rejected" : a.status === "planned" ? "Planned" : "Removed", tone: a.status === "rejected" ? "err" : "neutral" }
  if (a.kind !== "lora") return { word: "Built in", tone: "neutral" }
  switch (a.engine.state) {
    case "loaded": return { word: "On the card", tone: "ok" }
    case "unloaded": return { word: "Ready to load", tone: "neutral" }
    case "retired":
    case "retiring": return { word: "Retired", tone: "warn" }
    case "no seat": return { word: "No seat yet", tone: "neutral" }
    case "absent": return { word: "Not in the engine", tone: "warn" }
    default: return { word: "Not served", tone: "neutral" }
  }
}

export const isRunning = (op: Operation | null | undefined): boolean => op?.state === "running"
export const canLoad = (a: Adapter): boolean => a.kind === "lora" && inUse(a) && a.engine.state === "unloaded"
export const canUnload = (a: Adapter): boolean => a.kind === "lora" && inUse(a) && a.engine.state === "loaded" && !a.engine.pinned
export const hasUpdate = (a: Adapter): boolean => a.kind === "lora" && inUse(a) && !!a.update.available
export const canRemove = (a: Adapter): boolean => a.kind === "lora" && !a.engine.pinned

export function seatsLine(seats: AdaptersData["seats"]): string {
  return isNum(seats?.used) && isNum(seats?.total) ? `${seats.used} of ${seats.total} seats used` : ""
}

export function operationTitle(op: Operation): string {
  return op.kind === "check" ? "Checking for updates" : op.kind === "update" ? `Updating ${op.adapter}` : op.kind === "add" ? `Adding ${op.adapter}`
    : op.kind === "remove" ? `Removing ${op.adapter}` : op.kind === "convert" ? `Converting ${op.adapter}` : `${op.kind} ${op.adapter}`
}

/** The running operation, a failed one, or one that ended in the last quarter of an hour. */
export function showOperation(op: Operation | null | undefined, now = Date.now()): boolean {
  if (!op) return false
  return op.state !== "done" || now - Date.parse(op.finished ?? "") < 15 * 60_000
}

export interface AddFields { repo: string; id: string; strength: string; bits: string; revision: string; subfolder: string; file: string; alias: string }
export const NO_ADD: AddFields = { repo: "", id: "", strength: "", bits: "", revision: "", subfolder: "", file: "", alias: "" }

const filled = (f: AddFields): Partial<AddFields> => Object.fromEntries(Object.entries(f).map(([k, v]) => [k, v.trim()]).filter(([, v]) => v))
export const addBody = (f: AddFields) => {
  const { strength, bits, ...rest } = filled(f)
  return { ...rest, ...(strength ? { strength: Number(strength) } : {}), ...(bits === "8" ? { bits: 8 } : {}) }
}

/** The server's own rules (lora_library.add), so a typo is said beside its field. */
export function addErrors(f: AddFields, ids: readonly string[], aliases: readonly string[]): Partial<Record<keyof AddFields, string>> {
  const e: Partial<Record<keyof AddFields, string>> = {}, b = filled(f)
  if (b.strength && !(Number(b.strength) >= 0 && Number(b.strength) <= MAX_WEIGHT)) e.strength = `A number from 0 to ${MAX_WEIGHT}.`
  if (b.repo && !/^[\w.-]+\/[\w.-]+$/.test(b.repo)) e.repo = "Written as owner/name, as on Hugging Face."
  if (b.id && !/^[\w-]+$/.test(b.id)) e.id = "Letters, digits, - and _ only."
  else if (b.id && ids.includes(b.id)) e.id = "There is an adapter with this id already."
  if (b.revision && !/^[0-9a-f]{40}$/.test(b.revision)) e.revision = "The full 40-character commit, or empty."
  if (b.file && (b.file.includes("/") || !b.file.endsWith(".gguf"))) e.file = "A .gguf file name, without folders."
  if (b.alias && aliases.includes(b.alias)) e.alias = "This alias name is taken."
  return e
}

/* ---- skills ---- */

export function packs(skills: Skill[]): { pack: string; rows: Skill[] }[] {
  const by = new Map<string, Skill[]>()
  for (const s of skills) by.set(s.pack ?? "", [...(by.get(s.pack ?? "") ?? []), s])
  return [...by].map(([pack, rows]) => ({ pack, rows: rows.sort((a, b) => (a.name || a.id).localeCompare(b.name || b.id)) }))
}

/** Where a skill comes from, as one can pick it: "own", or the repository. */
export const originOf = (s: Skill): string => (s.source?.own ? "own" : s.pack ?? "")
export const skillTexts = (s: Skill): Texts => [s.name, s.id, s.description, s.pack, s.source?.url, s.source?.own && "yours", ...(s.users ?? [])]

export function skillState(s: Skill): { word: string; tone: "neutral" | "warn" | "err" } {
  const u = s.update ?? {}
  if (u.limit) return { word: "Update check waits", tone: "warn" }
  if (u.error) return { word: "Update check failed", tone: "err" }
  if (u.available) return { word: "Update available", tone: "warn" }
  return { word: u.checked_at ? "Up to date" : "Not checked yet", tone: "neutral" }
}

export interface SkillChoice { name: string; description?: string; path?: string }
/** Skills of one repo can share a name; then the folder says which one is meant. */
export function pickNames(choices: SkillChoice[], checked: readonly number[]): string[] {
  const count = (name: string) => choices.filter((c) => c.name === name).length
  return checked.map((i) => choices[i]).map((c) => (count(c.name) > 1 && c.path ? c.path : c.name))
}
