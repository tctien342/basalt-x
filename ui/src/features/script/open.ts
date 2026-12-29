/** What is open on the Knowledge, Training and Tools pages, for the chat beside it: which script goes with it, and the fields that the chat may change on it; or the tool in the editor.
 * The page registers itself while it is there; a change is made by the page, marked, and taken back the same way. */
import { useEffect, useLayoutEffect, useRef, useSyncExternalStore } from "react"

import type { OwnSkill, SkillDraft, SkillTried } from "@/features/models/skillDraft"
import type { SystemState, Tool, ToolDraft, Tried } from "@/features/tools/domain"
import type { Draft as ThinkingDraft } from "@/features/thinking/domain"
import type { Place } from "./domain"

export type Value = string | number | null
export type Values = Record<string, Value>
/** `choices`: only these; `optional`: or null for none. */
export interface OpenField { label: string; value: Value; choices?: string[]; optional?: boolean; min?: number; max?: number }
/** The editor of a tool of the server's (features/tools). `saved`: the entry it was made from; `waits`: a change of the chat's that the user has not taken yet. */
export interface OpenTool {
  draft: ToolDraft; saved: Tool | null; system: SystemState; waits: boolean; /** Of the code as it stands. */ tried: (Tried & { args?: Record<string, unknown> }) | null
  /** Puts a changed draft into the editor, marked. */ change(to: ToolDraft): void
  /** The arguments of a `tool_write` while they are written, not all there yet; null: it is over. */ arriving?(json: string | null): void
  /** The next two show on the page what the chat did with a draft. */ showTry(of: ToolDraft, args: Record<string, unknown>, got: Tried): void; showSaved(of: ToolDraft, tool: Tool): void
}
/** The skill in the Skill studio (features/models). `taken`: the names of the others; `kinds`: why a way of running cannot be used here. */
export interface OpenSkill {
  draft: SkillDraft; saved: OwnSkill | null; taken: string[]; kinds?: Partial<Record<string, string | null>>; user: string; waits: boolean; /** Of the text as it stands. */ tried: { command: string; got: SkillTried } | null
  change(to: SkillDraft): void; showTry(of: SkillDraft, command: string, got: SkillTried): void; showSaved(of: SkillDraft, now: OwnSkill): void
}
/** The template in the editor of the Thinking studio. `change` puts a draft there, marked; nothing is saved by it. */
export interface OpenThinking { draft: ThinkingDraft; saved: boolean; problems: string[]; change(to: ThinkingDraft): void }
/** `name`: what it is, in plain words. `change` makes the change on the page and throws why not; `showScript` opens the editor. */
export interface OpenPage { /** None for a tool. */ place?: Place; tool?: OpenTool; skill?: OpenSkill; thinking?: OpenThinking; name: string; fields?: Record<string, OpenField>; change?(values: Values): Promise<void>; showScript?(): void }
export interface Moved { key: string; label: string; from: Value; to: Value }
/** What the chat changed on the server: the script of a place, or a training job. */
export interface Changed { place?: Place; job?: string }

let page: { get(): OpenPage } | null = null, moved: Moved[] = []
const subscribers = new Set<() => void>(), listeners = new Set<(c: Changed) => void>()
const emit = () => { for (const f of subscribers) f() }
const setMoved = (next: Moved[]) => { moved = next; emit() }
const subscribe = (f: () => void) => { subscribers.add(f); return () => { subscribers.delete(f) } }

export const openPage = (): OpenPage | null => page?.get() ?? null
/** Registers `now` while the component is there and `now` is not null. */
export function useOpenPage(now: OpenPage | null) {
  const latest = useRef(now), on = !!now
  useLayoutEffect(() => { latest.current = now })
  useEffect(() => {
    if (!on) return
    const mine = { get: () => latest.current! }
    page = mine
    setMoved([])
    return () => { if (page === mine) { page = null; setMoved([]) } }
  }, [on])
  useChanged((c) => { if (c.place && latest.current?.place && samePlace(c.place, latest.current.place)) latest.current.showScript?.() })
}

const PLACE = ["for", "at", "source", "job", "repo", "config", "split"] as const
export const samePlace = (a: Place, b: Place): boolean => PLACE.every((k) => (a[k] || "") === (b[k] || ""))

export const changed = (c: Changed) => { for (const f of [...listeners]) f(c) }
export function useChanged(f: (c: Changed) => void) {
  const latest = useRef(f)
  useLayoutEffect(() => { latest.current = f })
  useEffect(() => {
    const mine = (c: Changed) => latest.current(c)
    listeners.add(mine)
    return () => { listeners.delete(mine) }
  }, [])
}

const wrong = (f: OpenField, v: unknown): string => {
  if (f.choices) return (v === null && f.optional) || (typeof v === "string" && f.choices.includes(v)) ? "" : `one of ${f.choices.join(", ")}${f.optional ? ", or null" : ""}`
  if (f.min !== undefined || f.max !== undefined) return (v === null && f.optional) || (Number.isInteger(v) && (v as number) >= (f.min ?? 0) && (v as number) <= (f.max ?? Infinity)) ? "" : `a whole number from ${f.min ?? 0}${f.max === undefined ? "" : ` to ${f.max}`}${f.optional ? ", or null" : ""}`
  return typeof v === "string" ? "" : "a text"
}
/** Changes fields of the open page, marked until the user takes the change or undoes it. Throws what is wrong, and then nothing was changed. */
export async function changeFields(values: Record<string, unknown>): Promise<Moved[]> {
  const now = openPage(), fields = now?.fields ?? {}
  if (!now?.change || !Object.keys(fields).length) throw new Error("no dialog with fields to change is open on the user's page")
  for (const [k, v] of Object.entries(values)) {
    if (!Object.hasOwn(fields, k)) throw new Error(`${k}: no such field; there are ${Object.keys(fields).join(", ")}`)
    const why = wrong(fields[k], v)
    if (why) throw new Error(`${k}: ${why}`)
  }
  const moves = Object.entries(values as Values).map(([key, to]) => ({ key, label: fields[key].label, from: fields[key].value, to })).filter((m) => m.from !== m.to)
  if (!moves.length) return []
  await now.change(Object.fromEntries(moves.map((m) => [m.key, m.to])))
  setMoved([...moved.filter((m) => !moves.some((x) => x.key === m.key)), ...moves.map((m) => ({ ...m, from: moved.find((x) => x.key === m.key)?.from ?? m.from }))])
  return moves
}
/** The changes that wait for the user, without those that were changed by hand since. */
export function useMoved(fields: Record<string, OpenField>) {
  const all = useSyncExternalStore(subscribe, () => moved)
  return all.filter((m) => fields[m.key] && fields[m.key].value === m.to && m.from !== m.to)
}
export const keepMoved = () => setMoved([])
export async function undoMoved(those: Moved[]) {
  await openPage()?.change?.(Object.fromEntries(those.map((m) => [m.key, m.from])))
  setMoved([])
}
