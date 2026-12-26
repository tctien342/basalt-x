/** Knowledge packs as the engine's bridge serves them (/v1/ple, serve/engine/ple_packs.py), and what is said of them. No React. */
import { MEMORISED, originText as madeText, type Origin } from "@/features/train/domain"
import { int, isNum, percent } from "@/lib/format"
import { count } from "./domain"

export interface PackVersion { version: string | number; digest: string; rows: number; tests?: Record<string, unknown> | null; added_at?: number | string }
export interface Pack {
  name?: string; about?: string; status: "live" | "testing"; strength?: number; version: string | number; digest: string; rows: number; bytes: number
  origin?: { type: string; repo?: string; revision?: string; file?: string; source?: string; version?: number; job?: string; /** The dataset its source was made from. */ dataset?: { repo: string; revision?: string | null; origin?: Origin | null } }
  licence?: string | null; languages?: string[]; facts?: number; tests?: Record<string, unknown> | null; table_checked?: boolean; versions?: PackVersion[]
  state?: string; error?: string | null; used_by?: { alias: string; on: boolean }[]; hit?: number | null
}
export interface AliasPack { id: string; on: boolean; strength?: number }
export interface PacksData { packs: Record<string, Pack>; aliases: Record<string, AliasPack[]>; operation?: { state: string; error?: string | null } | null }
export interface Shared { rows: number; shared: number; pairs: { a: string; b: string; rows: number; stronger: string | null }[] }

export const MAX_STRENGTH = 2
export const usual = (p: Pick<Pack, "strength">): number => p.strength ?? 1
export const packName = (packs: Record<string, Pack>, id: string): string => packs[id]?.name || id

/** Every pack with its place on `alias`: the alias's own order, then the others, off. */
export function rowsOf(data: PacksData, alias: string): Required<AliasPack>[] {
  const own = (data.aliases[alias] ?? []).filter((p) => p.id in data.packs)
  return [...own, ...Object.keys(data.packs).filter((id) => !own.some((p) => p.id === id)).map((id) => ({ id, on: false }) as AliasPack)]
    .map((p) => ({ id: p.id, on: p.on, strength: p.strength ?? usual(data.packs[p.id]) }))
}

/** What is sent for an alias after one change: a pack that was never on it stays out, a strength equal to the pack's default is left to it. */
export function changed(data: PacksData, alias: string, id: string, to: { on?: boolean; strength?: number }): AliasPack[] {
  const had = new Set((data.aliases[alias] ?? []).map((p) => p.id))
  return rowsOf(data, alias).filter((p) => p.id === id || had.has(p.id)).map((p) => {
    const next = p.id === id ? { ...p, ...to } : p
    return { id: next.id, on: next.on, ...(next.strength !== usual(data.packs[next.id]) ? { strength: next.strength } : {}) }
  })
}

/** Changes to the packs of an alias that are not saved yet, by the pack. */
export type PackEdits = Record<string, { on?: boolean; strength?: number }>
/** One more change; what is as it was saved is none. */
export function edited(data: PacksData, alias: string, edits: PackEdits, id: string, to: PackEdits[string]): PackEdits {
  const { [id]: was, ...rest } = edits, now = rowsOf(data, alias).find((p) => p.id === id), next = { ...was, ...to }
  if (next.on === now?.on) delete next.on
  if (next.strength === now?.strength) delete next.strength
  return Object.keys(next).length ? { ...rest, [id]: next } : rest
}
/** The packs of the alias with these changes: what is sent for it. */
export const withEdits = (data: PacksData, alias: string, edits: PackEdits): AliasPack[] =>
  Object.entries(edits).filter(([id]) => id in data.packs).reduce<PacksData>((d, [id, to]) => ({ ...d, aliases: { ...d.aliases, [alias]: changed(d, alias, id, to) } }), data).aliases[alias] ?? []

/** Two packs that write the same rows, in words. */
export function sharedText(pair: Shared["pairs"][number], packs: Record<string, Pack>): string {
  const a = packName(packs, pair.a), b = packName(packs, pair.b), what = `${a} and ${b} change ${count(pair.rows, "row")} in common`
  return pair.stronger ? `${what}; ${packName(packs, pair.stronger)} is stronger there` : `${what}, both as strongly`
}

/** The aliases it is switched on for. */
export const onFor = (p: Pack): string[] => (p.used_by ?? []).filter((u) => u.on).map((u) => u.alias)
/** The pack that was made from a source, with its id. */
export const packFrom = (packs: Record<string, Pack> | undefined, source: string): [string, Pack] | undefined => Object.entries(packs ?? {}).find(([id, p]) => p.origin?.source === source || (id === source && p.origin?.type === "trained"))
export const hitText = (p: Pack): string => percent(p.hit)

export function originText(p: Pack): string {
  const o = p.origin
  if (!o) return "Not stated"
  if (o.type === "hf") return `${o.repo ?? "Hugging Face"}${o.revision ? `, commit ${o.revision.slice(0, 8)}` : ""}`
  if (o.type === "trained") return `Trained here${o.version ? ` from version ${int(o.version)} of its source` : ""}${o.dataset ? `: ${o.dataset.repo}${o.dataset.revision ? ` at ${o.dataset.revision.slice(0, 8)}` : ""}, ${madeText(o.dataset.origin)}` : ""}`
  return o.file ? `Uploaded: ${o.file}` : "Uploaded"
}

const list = (v: unknown): string[] => (Array.isArray(v) ? v.map(String) : [])
/** The names that a pack trained here did not learn. */
export const missedOf = (tests: Record<string, unknown> | null | undefined): string[] => list(tests?.missed)
export const learntText = (tests: Record<string, unknown> | null | undefined): string => (isNum(tests?.learnt) && isNum(tests?.all) ? `${int(tests.learnt)} of ${count(tests.all, "name")} memorised` : "")

/** The test results of a version, a line each. Of a pack trained here: which names it memorised, by the trainer's own measure; another file's are shown as they are. */
export const testLines = (tests: Record<string, unknown> | null | undefined): string[] => learntText(tests)
  ? [learntText(tests), MEMORISED, ...(missedOf(tests).length ? [`Not memorised: ${missedOf(tests).join(", ")}`] : []), ...(list(tests?.weak).length ? [`Short names, found less reliably: ${list(tests?.weak).join(", ")}`] : [])]
  : Object.entries(tests ?? {}).map(([k, v]) => `${k.replaceAll("_", " ")}: ${v !== null && typeof v === "object" ? JSON.stringify(v) : String(v)}`)
